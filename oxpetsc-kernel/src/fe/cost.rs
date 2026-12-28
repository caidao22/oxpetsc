//! Costs of finite element models, and their device forms.

use super::device::{Form, params_of};
use super::{FacetPoint, Integrands, QuadPoint};
use crate::{Dual, Params, RealScalar, Scalar};

/// Costs `J_c = ∫ phi_c(u(T), p) dx + ∫∫ r_c(t, u, p) dx dt` over the mesh, written once over
/// the scalar type, for `Recording::adjoint_with_cost`
/// on an `FeOde`, as a `Cost` is on a grid.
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

/// The gradient of cost `comp` (integrand or terminal) as the integrands of a [`Form`]:
/// `f0` and `f1` are its derivatives with respect to the solution and its gradient at the
/// point, found by dual numbers.
#[doc(hidden)]
pub struct CostForm<'a, I> {
    pub cost: &'a I,
    pub t: f64,
    pub params: &'a [f64],
    /// The parameters' tangents, if any.
    pub dp: &'a [f64],
    /// The parameter seeded in the outermost dual number, if any (`np` or more for none).
    pub seed: usize,
    /// `2 * comp + terminal`.
    pub sel: u32,
}

impl<I> CostForm<'_, I> {
    #[inline(always)]
    fn lanes<S: RealScalar, const C: usize, const D: usize, const L: usize>(
        &self,
        p: &QuadPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) where
        I: FeCost<C, D>,
    {
        let pl = params_of::<S>(self.params, self.dp, self.seed).lift(Dual::<S, L>::constant);
        let qp = QuadPoint::new(
            core::array::from_fn(|k| Dual::<S, L>::variable(p.u[k], k)),
            core::array::from_fn(|k| {
                core::array::from_fn(|d| Dual::variable(p.grad[k][d], C + k * D + d))
            }),
            p.x.map(Dual::constant),
        );
        let mut out = [Dual::<S, L>::constant(S::zero()); 8];
        let (comp, terminal) = ((self.sel / 2) as usize, self.sel % 2 == 1);
        let out = &mut out[..self.cost.costs().min(8)];
        match terminal {
            true => self.cost.terminal(self.t, &qp, &pl, out),
            false => self.cost.integrand(self.t, &qp, &pl, out),
        }
        let dv = out[comp].derivatives();
        for a in 0..C {
            r.f0[a] = dv[a];
            for d in 0..D {
                r.f1[a][d] = dv[C + a * D + d];
            }
        }
    }
}

impl<I: FeCost<C, D>, const C: usize, const D: usize> Form<C, D> for CostForm<'_, I> {
    const RATE: bool = false;

    #[inline(always)]
    fn eval<S: RealScalar>(&self, p: &QuadPoint<S, C, D>, _: &[S; C], r: &mut Integrands<S, C, D>) {
        match (C * (1 + D)).next_multiple_of(4) {
            4 => self.lanes::<S, C, D, 4>(p, r),
            8 => self.lanes::<S, C, D, 8>(p, r),
            12 => self.lanes::<S, C, D, 12>(p, r),
            16 => self.lanes::<S, C, D, 16>(p, r),
            _ => {}
        }
    }

    #[inline(always)]
    fn eval_preconditioner<S: Scalar>(
        &self,
        _: &QuadPoint<S, C, D>,
        _: &mut Integrands<S, C, D>,
    ) -> bool {
        false
    }

    #[inline(always)]
    fn boundary<S: Scalar>(&self, _: &str, _: &FacetPoint<S, C, D>, _: &mut Integrands<S, C, D>) {}
}
