//! The Gray-Scott reaction-diffusion model of ex5adj.

use oxpetsc::{Model, Params, Patch, Scalar, Terms};

/// The Gray-Scott equations at one point, for any scalar type. The build script also compiles
/// this file for GPUs (`oxpetsc_build::ode_models`), so it uses only the items of
/// `oxpetsc-kernel` and holds plain data.
#[repr(C)]
pub struct GrayScott {
    sx: f64,
    sy: f64,
}

impl GrayScott {
    /// The inverse squared grid spacings.
    pub fn new(sx: f64, sy: f64) -> Self {
        GrayScott { sx, sy }
    }
}

const D1: f64 = 8.0e-5;
const D2: f64 = 4.0e-5;
const GAMMA: f64 = 0.024;
const KAPPA: f64 = 0.06;

impl Model<2> for GrayScott {
    #[inline]
    fn eval<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, _p: &Params<S>, eq: &mut Terms<S, 2>) {
        let c = S::from_f64;
        let (sx, sy, two) = (c(self.sx), c(self.sy), c(2.0));
        let [uc, vc] = x[(0, 0)];
        let (w, e, s, n) = (x[(-1, 0)], x[(1, 0)], x[(0, -1)], x[(0, 1)]);
        let uxx = (-two * uc + w[0] + e[0]) * sx;
        let uyy = (-two * uc + s[0] + n[0]) * sy;
        let vxx = (-two * vc + w[1] + e[1]) * sx;
        let vyy = (-two * vc + s[1] + n[1]) * sy;
        eq.stiff = [c(D1) * (uxx + uyy), c(D2) * (vxx + vyy)];
        let uvv = uc * vc * vc;
        eq.nonstiff = [
            -uvv + c(GAMMA) * (S::one() - uc),
            uvv - c(GAMMA + KAPPA) * vc,
        ];
    }

    fn flops(&self) -> f64 {
        16.0
    }
}
