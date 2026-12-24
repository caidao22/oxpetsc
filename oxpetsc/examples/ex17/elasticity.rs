//! Linear elasticity at one quadrature point. The build script also compiles this file for
//! GPUs (`oxpetsc_build::fe_models`), so it uses only the items of `oxpetsc-kernel`.

use core::f64::consts::PI;
use oxpetsc::{FacetPoint, FeModel, Integrands, QuadPoint, Scalar};

/// The problem and its exact solution.
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
pub enum Solution {
    VlapQuad,
    ElasQuad,
    VlapTrig,
    ElasTrig,
    AxialDisp,
    UniformStrain,
    MassQuad,
}

/// The model. On a GPU it is copied to device memory, so it holds plain data.
#[repr(C)]
pub struct Elasticity {
    pub sol: Solution,
    pub mu: f64,
    pub lambda: f64,
    pub n: f64,
}

impl Elasticity {
    /// The exact solution at `x`.
    pub fn exact<S: Scalar, const D: usize>(&self, x: &[S; D]) -> [S; D] {
        let (mu, lambda, n) = (self.mu, self.lambda, self.n);
        let two = S::from_f64(2.0);
        let mut u = [S::zero(); D];
        match self.sol {
            Solution::VlapQuad | Solution::ElasQuad | Solution::MassQuad => {
                u[0] = x[0] * x[0];
                for i in 1..D {
                    u[i] = x[i] * x[i] - two * x[i - 1] * x[i];
                }
            }
            Solution::VlapTrig | Solution::ElasTrig => {
                let two_pi = S::from_f64(2.0 * PI);
                u[0] = (two_pi * x[0]).sin();
                for i in 1..D {
                    u[i] = (two_pi * x[i]).sin() - two * x[i - 1] * x[i];
                }
            }
            Solution::AxialDisp => {
                let s = 4.0 * mu * (lambda + mu);
                u[0] = S::from_f64(-(lambda + 2.0 * mu) / s * n) * x[0];
                u[1] = S::from_f64(lambda / s * n) * x[1];
            }
            Solution::UniformStrain => {
                u[0] = S::from_f64(0.1) * x[0] + S::from_f64(0.3) * x[1];
                u[1] = S::from_f64(0.3) * x[0] + S::from_f64(0.25) * x[1];
            }
        }
        u
    }
}

impl<const D: usize> FeModel<D, D> for Elasticity {
    fn eval<S: Scalar>(&self, p: &QuadPoint<S, D, D>, r: &mut Integrands<S, D, D>) {
        let (mu, lambda) = (S::from_f64(self.mu), S::from_f64(self.lambda));
        let g = &p.grad;
        let two_pi = S::from_f64(2.0 * PI);
        let fact = S::from_f64(4.0 * PI * PI);
        match self.sol {
            Solution::VlapQuad | Solution::VlapTrig => r.f1 = *g,
            Solution::MassQuad => {
                let e = self.exact(&p.x);
                r.f0 = core::array::from_fn(|c| p.u[c] - e[c]);
            }
            _ => {
                let div = (0..D).fold(S::zero(), |a, d| a + g[d][d]);
                r.f1 = core::array::from_fn(|c| {
                    core::array::from_fn(|d| {
                        let s = mu * (g[c][d] + g[d][c]);
                        if c == d { s + lambda * div } else { s }
                    })
                });
            }
        }
        for d in 0..D {
            let last = d == D - 1;
            r.f0[d] += match self.sol {
                Solution::VlapQuad => S::from_f64(2.0),
                Solution::ElasQuad if last => S::from_f64(2.0) * lambda + S::from_f64(4.0) * mu,
                Solution::ElasQuad => S::from_f64(2.0) * mu,
                Solution::VlapTrig => -fact * (two_pi * p.x[d]).sin(),
                Solution::ElasTrig => {
                    let s = -(S::from_f64(2.0) * mu + lambda) * fact * (two_pi * p.x[d]).sin();
                    if last {
                        s
                    } else {
                        s - S::from_f64(2.0) * (mu + lambda)
                    }
                }
                _ => S::zero(),
            };
        }
    }

    fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; D]) -> [S; D] {
        self.exact(x)
    }

    fn boundary<S: Scalar>(
        &self,
        _group: &str,
        _p: &FacetPoint<S, D, D>,
        r: &mut Integrands<S, D, D>,
    ) {
        // The traction -N e_x on the right side.
        r.f0[0] = S::from_f64(self.n);
    }
}
