//! Finite element models in PETSc's `f0`/`f1` form, which also build for GPUs (decision 34 in
//! `docs/design.md`). oxpetsc-fe re-exports them.

use crate::Scalar;

#[doc(hidden)]
pub mod cell;
#[doc(hidden)]
pub mod cost;
#[doc(hidden)]
pub mod device;
mod time;

pub use cost::FeCost;
pub use time::{FeTerms, FeTimeModel};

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

impl<S, const C: usize, const D: usize> QuadPoint<S, C, D> {
    #[doc(hidden)]
    pub const fn new(u: [S; C], grad: [[S; D]; C], x: [S; D]) -> Self {
        QuadPoint { u, grad, x }
    }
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

impl<S, const C: usize, const D: usize> FacetPoint<S, C, D> {
    #[doc(hidden)]
    pub const fn new(u: [S; C], grad: [[S; D]; C], x: [S; D], n: [S; D]) -> Self {
        FacetPoint { u, grad, x, n }
    }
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
/// `g3`. Dirichlet values on the groups a space constrains come from
/// [`FeModel::dirichlet`], and natural boundary terms on the groups it names from
/// [`FeModel::boundary`].
///
/// # Examples
///
/// Poisson's equation `lap u = 2 d` in any dimension `d`, with `u = |x|^2` on the constrained
/// groups, so the solution is `|x|^2`.
///
/// ```
/// use oxpetsc_kernel::Scalar;
/// use oxpetsc_kernel::fe::{FeModel, Integrands, QuadPoint};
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
