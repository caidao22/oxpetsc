//! Stokes flow at one quadrature point. The build script also compiles this file for GPUs
//! (`oxpetsc_build::fe_models`), so it uses only the items of `oxpetsc-kernel`.

use core::f64::consts::PI;
use oxpetsc::{FeModel, Integrands, QuadPoint, Scalar};

#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
pub enum Solution {
    /// `u = ((d-1) x^2 + sum_c x_c^2, 2x^2 - 2x x_c)`, `p = sum_d x_d - d/2`.
    Quadratic,
    /// `u = ((d-1) sin(pi x) + sum_c sin(pi x_c), -pi cos(pi x) x_c)`, `p = sum_d sin(2 pi x_d)`.
    Trig,
}

/// The model. On a GPU it is copied to device memory, so it holds plain data.
#[repr(C)]
pub struct Stokes {
    pub sol: Solution,
    pub mu: f64,
    pub pre: bool,
}

impl Stokes {
    /// The velocity, then the pressure, `C = D + 1`.
    pub fn exact<S: Scalar, const C: usize, const D: usize>(&self, x: &[S; D]) -> [S; C] {
        let mut u = [S::zero(); C];
        let dm1 = S::from_f64((D - 1) as f64);
        let two = S::from_f64(2.0);
        match self.sol {
            Solution::Quadratic => {
                u[0] = dm1 * x[0] * x[0];
                for c in 1..D {
                    u[0] += x[c] * x[c];
                    u[c] = two * x[0] * x[0] - two * x[0] * x[c];
                }
                u[D] = x.iter().fold(S::zero(), |a, &v| a + v) - S::from_f64(0.5 * D as f64);
            }
            Solution::Trig => {
                let pi = S::from_f64(PI);
                u[0] = dm1 * (pi * x[0]).sin();
                for c in 1..D {
                    u[0] += (pi * x[c]).sin();
                    u[c] = -pi * (pi * x[0]).cos() * x[c];
                }
                let two_pi = S::from_f64(2.0 * PI);
                u[D] = x.iter().fold(S::zero(), |a, &v| a + (two_pi * v).sin());
            }
        }
        u
    }

    /// `mu (grad u + grad u^T)`, the viscous stress.
    fn viscous<S: Scalar, const C: usize, const D: usize>(
        &self,
        p: &QuadPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) {
        let mu = S::from_f64(self.mu);
        for c in 0..D {
            for d in 0..D {
                r.f1[c][d] = mu * (p.grad[c][d] + p.grad[d][c]);
            }
        }
    }
}

/// The components are the velocity and then the pressure, `C = D + 1`.
impl<const C: usize, const D: usize> FeModel<C, D> for Stokes {
    fn eval<S: Scalar>(&self, p: &QuadPoint<S, C, D>, r: &mut Integrands<S, C, D>) {
        self.viscous(p, r);
        for (c, row) in r.f1.iter_mut().enumerate().take(D) {
            row[c] -= p.u[D];
        }
        let mu = S::from_f64(self.mu);
        let dm1 = S::from_f64((D - 1) as f64);
        match self.sol {
            Solution::Quadratic => {
                let four = S::from_f64(4.0);
                r.f0[0] = dm1 * four * mu - S::one();
                for v in r.f0.iter_mut().take(D).skip(1) {
                    *v = four * mu - S::one();
                }
            }
            Solution::Trig => {
                let pi = S::from_f64(PI);
                let two_pi = S::from_f64(2.0 * PI);
                let x = p.x;
                r.f0[0] = -two_pi * (two_pi * x[0]).cos() - dm1 * mu * pi * pi * (pi * x[0]).sin();
                for c in 1..D {
                    r.f0[0] -= mu * pi * pi * (pi * x[c]).sin();
                    r.f0[c] = -two_pi * (two_pi * x[c]).cos()
                        + mu * pi * pi * pi * (pi * x[0]).cos() * x[c];
                }
            }
        }
        r.f0[D] = S::zero();
        for (d, g) in p.grad.iter().enumerate().take(D) {
            r.f0[D] -= g[d];
        }
    }

    fn eval_preconditioner<S: Scalar>(
        &self,
        p: &QuadPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) -> bool {
        self.viscous(p, r);
        r.f0[D] = p.u[D] / S::from_f64(self.mu);
        self.pre
    }

    fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; D]) -> [S; C] {
        self.exact(x)
    }
}
