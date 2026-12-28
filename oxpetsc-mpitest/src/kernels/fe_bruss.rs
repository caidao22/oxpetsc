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

/// Two costs with integrands and terminal terms: `∫∫ u v + a v^2 / 100 dx dt` and
/// `∫∫ b u^2 / 10 dx dt`, plus `∫ u^2 / 2 dx` and `∫ a v dx` at the end.
#[repr(C)]
pub struct FeObjective;

impl FeCost<2, 2> for FeObjective {
    fn costs(&self) -> usize {
        2
    }

    fn integrand<S: Scalar>(&self, _t: f64, q: &QuadPoint<S, 2, 2>, p: &Params<S>, r: &mut [S]) {
        let [u, v] = q.u;
        r[0] = u * v + S::from_f64(0.01) * p.global(0) * v * v;
        r[1] = S::from_f64(0.1) * p.global(1) * u * u;
    }

    fn terminal<S: Scalar>(&self, _t: f64, q: &QuadPoint<S, 2, 2>, p: &Params<S>, r: &mut [S]) {
        let [u, v] = q.u;
        r[0] = S::from_f64(0.5) * u * u;
        r[1] = p.global(0) * v;
    }
}

/// [`FeBruss`] with Dirichlet values that depend on `a`: the device runs the model's loops but
/// the cost and second-order passes fall back to the host.
#[repr(C)]
pub struct FeBrussP;

impl FeTimeModel<2, 2> for FeBrussP {
    fn eval<S: Scalar>(
        &self,
        t: f64,
        q: &QuadPoint<S, 2, 2>,
        p: &Params<S>,
        eq: &mut FeTerms<S, 2, 2>,
    ) {
        FeBruss.eval(t, q, p, eq);
    }

    fn dirichlet<S: Scalar>(&self, g: &str, t: S, x: &[S; 2], p: &Params<S>) -> [S; 2] {
        let [u, v] = FeBruss.dirichlet(g, t, x, p);
        [u + S::from_f64(0.05) * p.global(0), v]
    }
}
