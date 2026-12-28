//! The Brusselator of ts-check and gpu-ts-check, which the build script also compiles for GPUs.

use oxpetsc::{Cost, Model, Params, Patch, Scalar, Terms};

/// The number of grid points.
pub const N: i64 = 16;

/// The Brusselator with diffusion and the mass `[1 + u^2 / 2, 2]`, `p = [a, b]`.
#[repr(C)]
pub struct Brusselator {
    pub diffusion: f64,
}

impl Model<2> for Brusselator {
    fn eval<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
        let c = S::from_f64;
        let [u, v] = x[0];
        let (w, e) = (x[-1], x[1]);
        let s = c(self.diffusion);
        eq.stiff = [
            (w[0] - c(2.0) * u + e[0]) * s,
            (w[1] - c(2.0) * v + e[1]) * s,
        ];
        let (a, b) = (p.global(0), p.global(1));
        eq.nonstiff = [a - (b + S::one()) * u + u * u * v, b * u - u * u * v];
        eq.mass = [S::one() + c(0.5) * u * u, c(2.0)];
    }
}

impl Brusselator {
    /// The model of the checks.
    pub fn new() -> Self {
        Brusselator {
            diffusion: 0.02 * (N * N) as f64,
        }
    }
}

/// `b u_11(T)^2 + ∫ sum of u_i u_{i+1} + a v_i^2 dt`.
#[repr(C)]
#[allow(dead_code)] // ts-check includes this file and does not use it
pub struct Objective;

impl Cost<2> for Objective {
    fn costs(&self) -> usize {
        1
    }

    fn integrand<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, p: &Params<S>, r: &mut [S]) {
        let [u, v] = x[0];
        r[0] = u * x[1][0] + p.global(0) * v * v;
    }

    fn terminal<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, p: &Params<S>, phi: &mut [S]) {
        if x.i() == 11 {
            phi[0] = p.global(1) * x[0][0] * x[0][0];
        }
    }
}
