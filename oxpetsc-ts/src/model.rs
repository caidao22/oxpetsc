//! Time-dependent models: one function, written once over the scalar type.

use oxpetsc_core::Scalar;
use oxpetsc_dm::Patch;

/// A time-dependent problem `m(u) u' = stiff(t, u, p) + nonstiff(t, u, p)` given point by point
/// on a grid, written once for every scalar type.
///
/// At each point, [`Model::eval`] fills the labeled terms of [`Terms`]. Explicit methods use both
/// terms, implicit methods treat both implicitly, and IMEX methods treat `stiff` implicitly and
/// `nonstiff` explicitly, so moving a term between the two is the only change between them. The
/// mass `m` is diagonal and defaults to 1; `m = 0` marks an algebraic equation.
///
/// The integrators derive every derivative from this one function with dual numbers: the
/// Jacobians of implicit stages, the transposed products and parameter derivatives of the
/// adjoint. It replaces PETSc's `IFunction`, `IJacobian`, `RHSFunction`, `RHSJacobian`, and their
/// parameter variants.
///
/// A system of a few unknowns is a grid of one point with that many values per point; see
/// [`Ts::system_grid`](crate::Ts::system_grid).
///
/// # Examples
///
/// The van der Pol oscillator, with its stiff term marked for IMEX methods.
///
/// ```
/// use oxpetsc_core::Scalar;
/// use oxpetsc_dm::Patch;
/// use oxpetsc_ts::{Model, Params, Terms};
///
/// struct VanDerPol;
/// impl Model<2> for VanDerPol {
///     fn eval<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
///         let [y, z] = *u.center();
///         let mu = p.global(0);
///         eq.nonstiff = [z, S::zero()];
///         eq.stiff = [S::zero(), mu * ((S::one() - y * y) * z - y)];
///     }
/// }
/// ```
pub trait Model<const D: usize> {
    /// Fills the terms at the point of `u` at time `t`, with parameters `p`.
    ///
    /// Mark the implementation `#[inline]` on large grids: a call per point is up to 2.5 times
    /// slower, mostly from reading the terms back through memory.
    fn eval<S: Scalar>(&self, t: f64, u: &Patch<S, D>, p: &Params<S>, eq: &mut Terms<S, D>);

    /// The floating-point operations of one evaluation, for `-log_view`.
    fn flops(&self) -> f64 {
        0.0
    }
}

/// Costs `J_c = sum over points of phi_c(u(T), p) + ∫ sum over points of r_c(t, u, p) dt`,
/// given point by point and written once over the scalar type, as a [`Model`] is.
///
/// [`Recording::adjoint_with_cost`](crate::Recording::adjoint_with_cost) computes the costs, with
/// the integrals by the integrator's own quadrature, `h sum of b_i r(t_i, Y_i)` over its stages,
/// and their gradients; [`Recording::hessian_product_with_cost`](crate::Recording::hessian_product_with_cost)
/// adds Hessian-vector products. Every derivative comes from dual numbers. A cost at one point or
/// in a region reads the point's position from the patch.
///
/// # Examples
///
/// `(y(T) - 1)^2 + ∫ max(0, y - 1)^2 dt` for the first value of a system.
///
/// ```
/// use oxpetsc_core::{RealScalar, Scalar};
/// use oxpetsc_dm::Patch;
/// use oxpetsc_ts::{Cost, Params};
///
/// struct Excess;
/// impl Cost<2> for Excess {
///     fn costs(&self) -> usize {
///         1
///     }
///     fn integrand<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, _p: &Params<S>, r: &mut [S]) {
///         let d = u.center()[0] - S::one();
///         if d.re().to_f64() > 0.0 {
///             r[0] = d * d;
///         }
///     }
///     fn terminal<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, _p: &Params<S>, phi: &mut [S]) {
///         let d = u.center()[0] - S::one();
///         phi[0] = d * d;
///     }
/// }
/// ```
pub trait Cost<const D: usize> {
    /// Whether the costs have integrands; `false` skips their work.
    const INTEGRAND: bool = true;
    /// Whether the costs have terminal terms; `false` skips their work.
    const TERMINAL: bool = true;

    /// The number of costs.
    fn costs(&self) -> usize;

    /// Adds the integrands at the point of `u` at time `t` to `r`, one value per cost, zero on
    /// entry. None by default.
    fn integrand<S: Scalar>(&self, _t: f64, _u: &Patch<S, D>, _p: &Params<S>, _r: &mut [S]) {}

    /// Adds the terminal terms at the point of `u` at the final time `t` to `phi`, one value per
    /// cost, zero on entry. None by default.
    fn terminal<S: Scalar>(&self, _t: f64, _u: &Patch<S, D>, _p: &Params<S>, _phi: &mut [S]) {}
}

/// The terminal terms of a cost as the integrands of another, for the code of integrands.
pub(crate) struct TerminalOf<'a, C>(pub(crate) &'a C);

impl<C: Cost<D>, const D: usize> Cost<D> for TerminalOf<'_, C> {
    const INTEGRAND: bool = C::TERMINAL;
    const TERMINAL: bool = false;

    fn costs(&self) -> usize {
        self.0.costs()
    }

    #[inline(always)]
    fn integrand<S: Scalar>(&self, t: f64, u: &Patch<S, D>, p: &Params<S>, r: &mut [S]) {
        self.0.terminal(t, u, p, r);
    }
}

/// The labeled terms of `m(u) u' = stiff + nonstiff` at one point.
#[derive(Clone, Copy, Debug)]
pub struct Terms<S, const D: usize> {
    /// The term implicit in IMEX methods.
    pub stiff: [S; D],
    /// The term explicit in IMEX methods.
    pub nonstiff: [S; D],
    /// The diagonal of the mass, 1 by default. A zero marks an algebraic equation.
    pub mass: [S; D],
}

impl<S: Scalar, const D: usize> Terms<S, D> {
    /// Zero terms and unit mass.
    pub fn new() -> Self {
        Terms {
            stiff: [S::zero(); D],
            nonstiff: [S::zero(); D],
            mass: [S::one(); D],
        }
    }
}

impl<S: Scalar, const D: usize> Default for Terms<S, D> {
    fn default() -> Self {
        Self::new()
    }
}

/// The parameters of a model, in the model's scalar type.
///
/// In M3 the parameters are a few values replicated on every process. Derivatives with respect
/// to them come from dual numbers, one pass per parameter.
#[derive(Clone, Copy, Debug)]
pub struct Params<'a, S> {
    values: &'a [f64],
    seed: Option<(usize, S)>,
    // Tangents of all parameters, in the innermost dual number.
    tangent: Option<&'a [f64]>,
}

impl<'a, S: Scalar> Params<'a, S> {
    /// Parameters with the given values and no derivatives.
    pub fn new(values: &'a [f64]) -> Self {
        Params {
            values,
            seed: None,
            tangent: None,
        }
    }

    /// Parameters with `value` in place of parameter `i`, for example a dual number seeded with
    /// a derivative.
    pub fn with_seed(values: &'a [f64], i: usize, value: S) -> Self {
        Params {
            values,
            seed: Some((i, value)),
            tangent: None,
        }
    }

    /// The same parameters with tangents `dp` in the innermost dual number, for second
    /// derivatives.
    pub fn with_tangent(mut self, dp: &'a [f64]) -> Self {
        self.tangent = Some(dp);
        self
    }

    /// The same parameters in a wider scalar type, with the seed mapped by `f`, such as
    /// `Dual::constant` for a derivative in a further variable.
    pub fn lift<U: Scalar>(&self, f: impl Fn(S) -> U) -> Params<'a, U> {
        Params {
            values: self.values,
            seed: self.seed.map(|(k, v)| (k, f(v))),
            tangent: self.tangent,
        }
    }

    /// Replicated parameter `i`. Panics if there is no such parameter.
    #[inline(always)]
    pub fn global(&self, i: usize) -> S {
        match (self.seed, self.tangent) {
            (Some((k, v)), _) if k == i => v,
            (_, Some(dp)) => S::from_tangent(self.values[i], dp[i]),
            _ => S::from_f64(self.values[i]),
        }
    }

    /// The number of replicated parameters.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether there are no parameters.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// Which terms an evaluation uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// `stiff + nonstiff`.
    Full,
    /// `stiff` only.
    Stiff,
    /// `nonstiff` only.
    Nonstiff,
}

impl Part {
    /// The selected terms at a point.
    #[inline(always)]
    pub(crate) fn of<S: Scalar, const D: usize>(self, eq: &Terms<S, D>) -> [S; D] {
        match self {
            Part::Full => std::array::from_fn(|c| eq.stiff[c] + eq.nonstiff[c]),
            Part::Stiff => eq.stiff,
            Part::Nonstiff => eq.nonstiff,
        }
    }
}
