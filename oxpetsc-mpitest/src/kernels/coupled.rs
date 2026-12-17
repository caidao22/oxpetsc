//! Pointwise functions for gpu-check, which the build script also compiles for GPUs.

use oxpetsc::{Patch, PointFunction, Scalar};

/// Couples both values of every stencil point nonlinearly, on box or star stencils of any width,
/// periodic or not.
#[repr(C)]
pub struct Coupled {
    pub width: i64,
    pub star: u32,
    pub periodic: u32,
    pub scale: f64,
}

impl PointFunction<2> for Coupled {
    fn eval<S: Scalar>(&self, x: &Patch<S, 2>) -> [S; 2] {
        let s = self.width;
        let [u0, u1] = x[(0, 0)];
        let (mut f0, mut f1) = (u0 * u1, (u1 * u1 + S::one()).sqrt());
        for dj in -s..=s {
            for di in -s..=s {
                let q = [x.i() + di, x.j() + dj];
                let inside = self.periodic != 0
                    || (0..x.mx()).contains(&q[0]) && (0..x.my()).contains(&q[1]);
                let star = di == 0 || dj == 0;
                if (di, dj) == (0, 0) || !inside || (self.star != 0 && !star) {
                    continue;
                }
                let [n0, n1] = x[(di, dj)];
                let w = S::from_f64(self.scale + 0.3 * di as f64 + 0.2 * dj as f64);
                f0 += w * n0 * u1;
                f1 -= n1 * n0 / w;
            }
        }
        [f0, f1]
    }
}

/// A nonlinear 7-point operator in 3-D.
#[repr(C)]
pub struct Bratu3 {
    pub lambda: f64,
}

impl PointFunction<1> for Bratu3 {
    fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
        let [u] = x[(0, 0, 0)];
        let (i, j, k) = (x.i(), x.j(), x.k());
        if i == 0 || j == 0 || k == 0 || i == x.mx() - 1 || j == x.my() - 1 || k == x.mz() - 1 {
            return [u];
        }
        let mut f = S::from_f64(6.0) * u - S::from_f64(self.lambda) * u * u;
        for o in [
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
            (0, 0, -1),
            (0, 0, 1),
        ] {
            f -= x[o][0];
        }
        [f]
    }
}
