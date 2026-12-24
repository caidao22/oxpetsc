//! Finite element models in PETSc's `f0`/`f1` form.

use oxpetsc_core::Scalar;
use oxpetsc_ts::Params;

pub use oxpetsc_kernel::fe::{FacetPoint, FeModel, FeTerms, FeTimeModel, Integrands, QuadPoint};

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
