//! What the integrators and their adjoints ask of a time-dependent problem (design decision 13).

use crate::model::Part;
use oxpetsc_core::{RealScalar, Result, Scalar};
use oxpetsc_mat::CsrMat;
use oxpetsc_snes::{Snes, SnesInfo};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

/// The implicit stage `m(x) shift (x - z) - terms(x) = 0` of the selected terms.
#[derive(Clone, Copy, Debug)]
pub struct Stage<'v, T: Scalar> {
    /// The terms treated implicitly.
    pub part: Part,
    /// The coefficient of `x` in the stage's time derivative `shift (x - z)`.
    pub shift: f64,
    /// The stage's known part, in the problem's layout.
    pub z: &'v Vector<T>,
}

/// A function of the state that an integrator evaluates.
#[derive(Clone, Copy, Debug)]
pub enum Fun<'v, T: Scalar> {
    /// The slope `m^{-1} terms(x)` of the selected terms, zero for algebraic components.
    Slope(Part),
    /// The residual of an implicit stage.
    Stage(Stage<'v, T>),
}

/// Tangents for second derivatives, in the innermost dual number: of the parameters, and of a
/// stage's `z`.
#[derive(Clone, Copy, Debug)]
pub struct Tangent<'v, T: Scalar> {
    /// The tangent of each parameter.
    pub dp: &'v [f64],
    /// The tangent of `z`, for a stage.
    pub dz: Option<&'v Vector<T>>,
}

/// A time-dependent problem `m(u) u' = stiff(t, u, p) + nonstiff(t, u, p)` as [`Ts`](crate::Ts)
/// uses it: evaluations, stage solves, and the derivatives of its tangents and adjoints.
///
/// A discretization binds its models to this trait: [`GridOde`](crate::GridOde) on grids, and
/// `FeOde` in oxpetsc-fe on meshes. The trait is public only with the `unstable-problem`
/// feature until the bindings have settled it (design decision 13). Every method is
/// collective, and vectors have the problem's layout.
///
/// # Errors
///
/// The methods return the errors of the problem's evaluations and solvers, which end the run.
#[allow(clippy::missing_errors_doc)]
pub trait TimeProblem<T: RealScalar> {
    /// The layout of the state.
    fn layout(&self) -> &Arc<Layout>;

    /// The number of parameters.
    fn num_params(&self) -> usize;

    /// Whether second-order products (Hessian-vector products) work on states in device memory.
    /// Problems that return `false` take host states only.
    fn second_order_on_device(&self) -> bool {
        false
    }

    /// Whether some equation is algebraic (zero mass) at `u`.
    fn has_algebraic(&mut self, t: f64, u: &Vector<T>) -> Result<bool>;

    /// `out = f(t, x)`.
    fn eval(&mut self, t: f64, f: Fun<'_, T>, x: &Vector<T>, out: &mut Vector<T>) -> Result<()>;

    /// `out = d/deps f(t, x + eps dx)`, with the parameters and a stage's `z` moving along
    /// their tangents.
    fn tangent_eval(
        &mut self,
        t: f64,
        f: Fun<'_, T>,
        tan: Tangent<'_, T>,
        x: &Vector<T>,
        dx: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()>;

    /// Solves the stage with `snes`, starting from `x`.
    fn solve_stage(
        &mut self,
        snes: &mut Snes<T>,
        t: f64,
        stage: Stage<'_, T>,
        x: &mut Vector<T>,
    ) -> Result<SnesInfo>;

    /// The stage's Jacobian at `x`, for tangent solves.
    fn jacobian(&mut self, t: f64, stage: Stage<'_, T>, x: &Vector<T>) -> Result<&CsrMat<T>>;

    /// The transpose of the stage's Jacobian at `x`, for adjoint solves.
    fn transposed_jacobian(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        x: &Vector<T>,
    ) -> Result<&CsrMat<T>>;

    /// `J^T` of the stage at `x` and `(dJ/deps)^T` along the tangents `dx` and `tan`.
    fn dual_transposed_jacobians(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        tan: Tangent<'_, T>,
        x: &Vector<T>,
        dx: &Vector<T>,
    ) -> Result<(&CsrMat<T>, &CsrMat<T>)>;

    /// `mu += alpha (dG/dp)^T w` for the stage residual `G` at `x`.
    fn stage_param_add(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        x: &Vector<T>,
        alpha: f64,
        w: &Vector<T>,
        mu: &mut [f64],
    ) -> Result<()>;

    /// `mu.0 += alpha (dG/dp)^T w.0` and its derivative along the tangents `dx` and `tan`,
    /// `mu.1 += alpha d/deps (dG/dp)^T w`, where `w.1` is the tangent of `w.0`.
    #[allow(clippy::too_many_arguments)]
    fn stage_param_dual(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        tan: Tangent<'_, T>,
        x: &Vector<T>,
        dx: &Vector<T>,
        alpha: f64,
        w: (&Vector<T>, &Vector<T>),
        mu: (&mut [f64], &mut [f64]),
    ) -> Result<()>;

    /// `out = m(x)^T w`, the mass at `x` transposed.
    fn mass_transposed(
        &mut self,
        t: f64,
        x: &Vector<T>,
        w: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()>;

    /// `out = (dm/deps)^T w` along the tangents `dx` of `x` and `dp` of the parameters.
    fn mass_transposed_tangent(
        &mut self,
        t: f64,
        x: &Vector<T>,
        dx: &Vector<T>,
        dp: &[f64],
        w: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()>;

    /// The adjoint of the slope `k(x)` of `part` for the cotangents `w[c]`: `xbar[c] = J^T
    /// w[c]` where `w[c]` is given, if `xbar` is, and `mu[c] += (dk/dp)^T w[c]` if `mu` is not
    /// empty.
    fn slope_adjoint(
        &mut self,
        t: f64,
        part: Part,
        x: &Vector<T>,
        w: &[Option<&Vector<T>>],
        xbar: Option<&mut [Vector<T>]>,
        mu: &mut [Vec<f64>],
    ) -> Result<()>;

    /// [`slope_adjoint`](TimeProblem::slope_adjoint) and its derivative along the tangents
    /// `dx` and `dp`, where `wd[c]` is the tangent of `w[c]` (zero if absent): `xbar.1[c] =
    /// d/deps J^T w[c]` and `mu.1[c] += d/deps (dk/dp)^T w[c]`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn slope_adjoint_dual(
        &mut self,
        t: f64,
        part: Part,
        dp: &[f64],
        x: &Vector<T>,
        dx: &Vector<T>,
        w: &[Option<&Vector<T>>],
        wd: &[Option<&Vector<T>>],
        xbar: Option<(&mut [Vector<T>], &mut [Vector<T>])>,
        mu: Option<(&mut [Vec<f64>], &mut [Vec<f64>])>,
    ) -> Result<()>;
}

/// Costs of the kind `I` on a [`TimeProblem`]: `J_c = phi_c(u(T), p) + ∫ r_c(t, u, p) dt`,
/// where each discretization sums or integrates its own kind of cost over space. Public with
/// the `unstable-problem` feature.
///
/// With `terminal`, the methods use `phi` in place of `r`.
///
/// # Errors
///
/// The methods return the errors of the costs' evaluations, which end the sweep.
#[allow(clippy::missing_errors_doc)]
pub trait TimeCost<T: RealScalar, I: ?Sized>: TimeProblem<T> {
    /// The number of costs.
    fn costs(&self, cost: &I) -> usize;

    /// Whether the costs have integrands and terminal terms.
    fn parts(&self, cost: &I) -> (bool, bool);

    /// `value[c] += w r_c(t, x)`.
    fn cost_add(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        w: f64,
        value: &mut [f64],
    ) -> Result<()>;

    /// `grads[c] = d r_c(t, x) / dx`.
    fn cost_gradients(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        grads: &mut [Vector<T>],
    ) -> Result<()>;

    /// `mu[c] += w d r_c(t, x) / dp`.
    fn cost_param_add(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        w: f64,
        mu: &mut [Vec<f64>],
    ) -> Result<()>;

    /// The gradients and their derivatives along the tangents `dx` and `dp`.
    #[allow(clippy::too_many_arguments)]
    fn cost_gradients_dual(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        dx: &Vector<T>,
        dp: &[f64],
        grads: (&mut [Vector<T>], &mut [Vector<T>]),
    ) -> Result<()>;

    /// `mu.0[c] += w d r_c / dp` and `mu.1[c] += w d/deps d r_c / dp` along the tangents.
    #[allow(clippy::too_many_arguments)]
    fn cost_param_dual(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        dx: &Vector<T>,
        dp: &[f64],
        w: f64,
        mu: (&mut [Vec<f64>], &mut [Vec<f64>]),
    ) -> Result<()>;
}
