//! Time-dependent finite element models.

use super::{FacetPoint, Integrands, QuadPoint};
use crate::{Params, Scalar};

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
/// form of oxpetsc-ts's grid `Model`, which oxpetsc-fe's `FeOde` binds to a space for `Ts`.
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
/// use oxpetsc_kernel::{Params, Scalar};
/// use oxpetsc_kernel::fe::{FeTerms, FeTimeModel, QuadPoint};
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
