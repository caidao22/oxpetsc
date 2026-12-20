//! Finite element models in PETSc's `f0`/`f1` form.

use oxpetsc_core::Scalar;
use oxpetsc_ts::Params;

/// The solution at a quadrature point, as a [`FeModel`] sees it.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct QuadPoint<S, const C: usize, const D: usize> {
    /// The components of the solution.
    pub u: [S; C],
    /// The gradient of each component: `grad[c][d]` is the derivative of `u[c]` along `x_d`.
    pub grad: [[S; D]; C],
    /// The position.
    pub x: [S; D],
}

/// The solution at a quadrature point of a boundary facet, as [`FeModel::boundary`] sees it.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct FacetPoint<S, const C: usize, const D: usize> {
    /// The components of the solution.
    pub u: [S; C],
    /// The gradient of each component: `grad[c][d]` is the derivative of `u[c]` along `x_d`.
    pub grad: [[S; D]; C],
    /// The position.
    pub x: [S; D],
    /// The outward unit normal.
    pub n: [S; D],
}

/// The integrands at a quadrature point: the residual is the sum over cells of the integral of
/// `f0 . v + f1 : grad v` for every test function `v`.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Integrands<S, const C: usize, const D: usize> {
    /// The term against the test function, one value per component.
    pub f0: [S; C],
    /// The term against the test function's gradient: `f1[c][d]` multiplies `dv_c / dx_d`.
    pub f1: [[S; D]; C],
}

impl<S: Scalar, const C: usize, const D: usize> Integrands<S, C, D> {
    /// Zero integrands.
    pub fn new() -> Self {
        Integrands {
            f0: [S::zero(); C],
            f1: [[S::zero(); D]; C],
        }
    }
}

impl<S: Scalar, const C: usize, const D: usize> Default for Integrands<S, C, D> {
    fn default() -> Self {
        Self::new()
    }
}

/// A problem in weak form with `C` components in `D` dimensions, written once over the scalar
/// type (design decision 11): the residual is the integral of `f0(u, grad u, x) . v + f1(u, grad
/// u, x) : grad v` over the mesh, as in PETSc's `PetscDSSetResidual`.
///
/// Every derivative comes from dual numbers at the quadrature points, so there is no `g0` to
/// `g3`. Dirichlet values on the groups a [`Space`](crate::Space) constrains come from
/// [`FeModel::dirichlet`], and natural boundary terms on the groups it names from
/// [`FeModel::boundary`].
///
/// # Examples
///
/// Poisson's equation `lap u = 2 d` in any dimension `d`, with `u = |x|^2` on the constrained
/// groups, so the solution is `|x|^2`.
///
/// ```
/// use oxpetsc_core::Scalar;
/// use oxpetsc_fe::{FeModel, Integrands, QuadPoint};
///
/// struct Poisson;
/// impl<const D: usize> FeModel<1, D> for Poisson {
///     fn eval<S: Scalar>(&self, p: &QuadPoint<S, 1, D>, r: &mut Integrands<S, 1, D>) {
///         r.f0 = [S::from_f64(2.0 * D as f64)];
///         r.f1 = p.grad;
///     }
///     fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; D]) -> [S; 1] {
///         [x.iter().map(|&xi| xi * xi).sum()]
///     }
/// }
/// ```
pub trait FeModel<const C: usize, const D: usize> {
    /// Fills the integrands at the quadrature point `p`. `r` is zero on entry.
    fn eval<S: Scalar>(&self, p: &QuadPoint<S, C, D>, r: &mut Integrands<S, C, D>);

    /// Fills the integrands whose Jacobian is the matrix the preconditioner is built from, such
    /// as a pressure mass matrix in place of the zero block of Stokes flow, and returns `true`;
    /// or returns `false` (the default) to build the preconditioner from the Jacobian. The
    /// answer cannot depend on the point. The boundary terms are the Jacobian's.
    fn eval_preconditioner<S: Scalar>(
        &self,
        p: &QuadPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) -> bool {
        let _ = (p, r);
        false
    }

    /// The solution at a node at position `x` of the constrained group `group`. Zero by default.
    fn dirichlet<S: Scalar>(&self, group: &str, x: &[S; D]) -> [S; C] {
        let _ = (group, x);
        [S::zero(); C]
    }

    /// Fills the integrands of the natural boundary group `group` at the facet point `p`: the
    /// boundary integral of `f0 . v + f1 : grad v`, such as `f0 = -t` for a traction `t`. `r`
    /// is zero on entry. Nothing by default.
    fn boundary<S: Scalar>(
        &self,
        group: &str,
        p: &FacetPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) {
        let _ = (group, p, r);
    }

    /// The floating-point operations of one call of [`FeModel::eval`], for `-log_view`.
    fn flops(&self) -> f64 {
        0.0
    }
}

/// The labeled terms of `M(u) u' = stiff + nonstiff` at a quadrature point, each in weak form:
/// the integral of `stiff.f0 . v + stiff.f1 : grad v`, and the mass term `mass_c u'_c v_c`.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct FeTerms<S, const C: usize, const D: usize> {
    /// The term implicit in IMEX methods.
    pub stiff: Integrands<S, C, D>,
    /// The term explicit in IMEX methods.
    pub nonstiff: Integrands<S, C, D>,
    /// The coefficient of each component's time derivative, 1 by default. Unused on facets.
    pub mass: [S; C],
}

impl<S: Scalar, const C: usize, const D: usize> FeTerms<S, C, D> {
    /// Zero terms and unit mass.
    pub fn new() -> Self {
        FeTerms {
            stiff: Integrands::new(),
            nonstiff: Integrands::new(),
            mass: [S::one(); C],
        }
    }
}

impl<S: Scalar, const C: usize, const D: usize> Default for FeTerms<S, C, D> {
    fn default() -> Self {
        Self::new()
    }
}

/// A time-dependent problem in weak form with `C` components in `D` dimensions, `M(u) u' =
/// stiff(t, u, p) + nonstiff(t, u, p)`, written once over the scalar type: the finite element
/// form of the grid [`Model`](oxpetsc_ts::Model), which [`FeOde`](crate::FeOde) binds to a
/// space for [`Ts`](oxpetsc_ts::Ts).
///
/// At each quadrature point, [`FeTimeModel::eval`] fills the terms as integrands against the
/// test functions and their gradients, and the mass coefficient of each component, so the mass
/// matrix couples neighbors. Explicit, implicit, and IMEX methods run from the one model, and
/// every derivative, including those of adjoints and Hessian products, comes from dual numbers.
///
/// # Examples
///
/// The heat equation `u' = lap u + f` with the solution `u = d t + |x|^2` in `d` dimensions, as
/// in PETSc's TS ex45: `f = -d`, and Dirichlet values from the solution.
///
/// ```
/// use oxpetsc_core::Scalar;
/// use oxpetsc_fe::{FeTerms, FeTimeModel, QuadPoint};
/// use oxpetsc_ts::Params;
///
/// struct Heat;
/// impl<const D: usize> FeTimeModel<1, D> for Heat {
///     fn eval<S: Scalar>(&self, _t: f64, p: &QuadPoint<S, 1, D>, _: &Params<S>, eq: &mut FeTerms<S, 1, D>) {
///         eq.stiff.f0 = [S::from_f64(-(D as f64))];
///         eq.stiff.f1 = [p.grad[0].map(|g| -g)];
///     }
///     fn dirichlet<S: Scalar>(&self, _: &str, t: S, x: &[S; D], _: &Params<S>) -> [S; 1] {
///         [S::from_f64(D as f64) * t + x.iter().map(|&xi| xi * xi).sum()]
///     }
/// }
/// ```
pub trait FeTimeModel<const C: usize, const D: usize> {
    /// Fills the terms at the quadrature point `p` at time `t`, with parameters `params`.
    fn eval<S: Scalar>(
        &self,
        t: f64,
        p: &QuadPoint<S, C, D>,
        params: &Params<S>,
        eq: &mut FeTerms<S, C, D>,
    );

    /// The solution at a node at position `x` of the constrained group `group` at time `t`. The
    /// time is a scalar so that dual numbers give the values' time derivative. Zero by default.
    fn dirichlet<S: Scalar>(&self, group: &str, t: S, x: &[S; D], params: &Params<S>) -> [S; C] {
        let _ = (group, t, x, params);
        [S::zero(); C]
    }

    /// Fills the terms of the natural boundary group `group` at the facet point `p`, such as
    /// `stiff.f0 = -g` for an outward flux `g`; the mass is unused. Nothing by default.
    fn boundary<S: Scalar>(
        &self,
        group: &str,
        t: f64,
        p: &FacetPoint<S, C, D>,
        params: &Params<S>,
        eq: &mut FeTerms<S, C, D>,
    ) {
        let _ = (group, t, p, params, eq);
    }

    /// The floating-point operations of one call of [`FeTimeModel::eval`], for `-log_view`.
    fn flops(&self) -> f64 {
        0.0
    }
}

/// Costs `J_c = ∫ phi_c(u(T), p) dx + ∫∫ r_c(t, u, p) dx dt` over the mesh, written once over
/// the scalar type, for [`Recording::adjoint_with_cost`](oxpetsc_ts::Recording::adjoint_with_cost)
/// on an [`FeOde`](crate::FeOde), as a [`Cost`](oxpetsc_ts::Cost) is on a grid.
///
/// The integrands see the solution and its gradient at quadrature points, with Dirichlet values
/// where constrained.
pub trait FeCost<const C: usize, const D: usize> {
    /// Whether the costs have integrands; `false` skips their work.
    const INTEGRAND: bool = true;
    /// Whether the costs have terminal terms; `false` skips their work.
    const TERMINAL: bool = true;

    /// The number of costs.
    fn costs(&self) -> usize;

    /// Adds the integrands `r_c` at the quadrature point `p` at time `t` to `r`, zero on entry.
    /// None by default.
    fn integrand<S: Scalar>(
        &self,
        t: f64,
        p: &QuadPoint<S, C, D>,
        params: &Params<S>,
        r: &mut [S],
    ) {
        let _ = (t, p, params, r);
    }

    /// Adds the terminal integrands `phi_c` at the quadrature point `p` at the final time `t` to
    /// `phi`, zero on entry. None by default.
    fn terminal<S: Scalar>(
        &self,
        t: f64,
        p: &QuadPoint<S, C, D>,
        params: &Params<S>,
        phi: &mut [S],
    ) {
        let _ = (t, p, params, phi);
    }
}
