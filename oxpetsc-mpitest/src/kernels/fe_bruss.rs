//! A diffusive Brusselator with parameters `p = [a, b]`, for the finite
//! element time stepping checks. The build script also compiles this file for GPUs, so it uses
//! only the items of `oxpetsc-kernel`.

use oxpetsc::{FeCost, FeTerms, FeTimeModel, Params, QuadPoint, Scalar};

#[repr(C)]
pub struct FeBruss;

impl FeTimeModel<2, 2> for FeBruss {
    fn eval<S: Scalar>(
        &self,
        _t: f64,
        q: &QuadPoint<S, 2, 2>,
        p: &Params<S>,
        eq: &mut FeTerms<S, 2, 2>,
    ) {
        let c = S::from_f64;
        let [u, v] = q.u;
        let (a, b) = (p.global(0), p.global(1));
        let k0 = c(0.05) * (S::one() + u * u);
        eq.stiff.f1 = [q.grad[0].map(|g| -k0 * g), q.grad[1].map(|g| -c(0.05) * g)];
        eq.nonstiff.f0 = [a - (b + S::one()) * u + u * u * v, b * u - u * u * v];
        eq.mass = [S::one() + c(0.5) * u * u, c(2.0)];
    }

    fn dirichlet<S: Scalar>(&self, _: &str, t: S, x: &[S; 2], _: &Params<S>) -> [S; 2] {
        let c = S::from_f64;
        [S::one() + c(0.1) * t + c(0.1) * x[1], c(3.0) + t.sin()]
    }
}

/// `∫∫ u v + a v^2 / 100 dx dt`.
#[repr(C)]
pub struct FeObjective;

impl FeCost<2, 2> for FeObjective {
    const TERMINAL: bool = false;

    fn costs(&self) -> usize {
        1
    }

    fn integrand<S: Scalar>(&self, _t: f64, q: &QuadPoint<S, 2, 2>, p: &Params<S>, r: &mut [S]) {
        let [u, v] = q.u;
        r[0] = u * v + S::from_f64(0.01) * p.global(0) * v * v;
    }
}
