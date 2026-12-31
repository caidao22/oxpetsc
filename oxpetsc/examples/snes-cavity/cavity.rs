//! The driven cavity's residual at one point. The build script also compiles this file for
//! GPUs (`oxpetsc_build::point_functions`), so it uses only the items of `oxpetsc-kernel`.

use oxpetsc::{Patch, PointFunction, Scalar};

const U: usize = 0;
const V: usize = 1;
const OMEGA: usize = 2;
const TEMP: usize = 3;

/// The residual at one point, for any scalar type. The difference formulas are scaled by the cell
/// area `hx * hy`, so the coefficients are of order one. The spacing comes from the patch, so
/// the same function gives the coarse grids' Jacobians for multigrid. On a GPU, the struct is
/// copied to device memory, so it holds plain data.
#[repr(C)]
pub struct Cavity {
    lid: f64,
    heated: f64,
    half_grashof: f64,
    prandtl: f64,
}

impl Cavity {
    /// The residual for lid velocity `lid`, Prandtl number `prandtl`, and Grashof number
    /// `grashof`.
    pub fn new(lid: f64, prandtl: f64, grashof: f64) -> Self {
        Cavity {
            lid,
            heated: if grashof > 0.0 { 1.0 } else { 0.0 },
            half_grashof: 0.5 * grashof,
            prandtl,
        }
    }
}

impl PointFunction<4> for Cavity {
    #[inline(always)]
    fn eval<T: Scalar>(&self, x: &Patch<T, 4>) -> [T; 4] {
        let c = T::from_f64;
        let (i, j) = (x.i(), x.j());
        let (mx, my) = (x.mx(), x.my());
        let (dhx, dhy) = ((mx - 1) as f64, (my - 1) as f64);
        let (hx, hy) = (1.0 / dhx, 1.0 / dhy);
        let [dhx, dhy, hx, hy, hxdhy, hydhx] = [dhx, dhy, hx, hy, hx * dhy, hy * dhx].map(c);
        let q = x[(0, 0)];
        // The x edges come last in PETSc, so they win at the corners.
        if i == 0 {
            let e = x[(1, 0)];
            return [q[U], q[V], q[OMEGA] - (e[V] - q[V]) * dhx, q[TEMP]];
        }
        if i == mx - 1 {
            let w = x[(-1, 0)];
            let t = q[TEMP] - c(self.heated);
            return [q[U], q[V], q[OMEGA] - (q[V] - w[V]) * dhx, t];
        }
        if j == 0 {
            let n = x[(0, 1)];
            return [
                q[U],
                q[V],
                q[OMEGA] + (n[U] - q[U]) * dhy,
                q[TEMP] - n[TEMP],
            ];
        }
        if j == my - 1 {
            let s = x[(0, -1)];
            let u = q[U] - c(self.lid);
            return [u, q[V], q[OMEGA] + (q[U] - s[U]) * dhy, q[TEMP] - s[TEMP]];
        }

        let (two, half) = (c(2.0), c(0.5));
        let (w, e, s, n) = (x[(-1, 0)], x[(1, 0)], x[(0, -1)], x[(0, 1)]);
        // Convective coefficients for upwinding.
        let vx = q[U];
        let avx = T::from_real(vx.abs());
        let (vxp, vxm) = (half * (vx + avx), half * (vx - avx));
        let vy = q[V];
        let avy = T::from_real(vy.abs());
        let (vyp, vym) = (half * (vy + avy), half * (vy - avy));
        let lap = |k: usize| {
            let u = q[k];
            (two * u - w[k] - e[k]) * hydhx + (two * u - s[k] - n[k]) * hxdhy
        };
        let fu = lap(U) - half * (n[OMEGA] - s[OMEGA]) * hx;
        let fv = lap(V) + half * (e[OMEGA] - w[OMEGA]) * hy;
        let u = q[OMEGA];
        let fomega = lap(OMEGA)
            + (vxp * (u - w[OMEGA]) + vxm * (e[OMEGA] - u)) * hy
            + (vyp * (u - s[OMEGA]) + vym * (n[OMEGA] - u)) * hx
            - c(self.half_grashof) * (e[TEMP] - w[TEMP]) * hy;
        let u = q[TEMP];
        let ftemp = lap(TEMP)
            + c(self.prandtl)
                * ((vxp * (u - w[TEMP]) + vxm * (e[TEMP] - u)) * hy
                    + (vyp * (u - s[TEMP]) + vym * (n[TEMP] - u)) * hx);
        [fu, fv, fomega, ftemp]
    }

    fn flops(&self) -> f64 {
        84.0
    }
}
