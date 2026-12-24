//! Poisson's equation at one quadrature point. The build script also compiles this file for
//! GPUs (`oxpetsc_build::fe_models`), so it uses only the items of `oxpetsc-kernel`.

use oxpetsc::{FeModel, Integrands, QuadPoint, Scalar};

/// The coefficient and the exact solution.
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
pub enum Coefficient {
    /// `nu = 1`, `u = |x|^2`, `f = 4`.
    None,
    /// `nu = x + y`, `u = x^2 + y^2`, `f = 6 (x + y)`.
    Analytic,
    /// `nu = |grad u|^2 / 2` (the 4-Laplacian), `u = x^2 + y^2`, `f = 16 (x^2 + y^2)`.
    Nonlinear,
    /// `nu = 1` and a steep ball `u = tanh(500 (0.15^2 - |x - 1/2|^2)) + 1`.
    Ball,
}

/// The model. On a GPU it is copied to device memory, so it holds plain data.
#[repr(C)]
pub struct Poisson(pub Coefficient);

const ALPHA: f64 = 500.0;
const RADIUS2: f64 = 0.15 * 0.15;

/// `tanh(xi)` from the exponential.
fn tanh<S: Scalar>(xi: S) -> S {
    let e = (S::from_f64(2.0) * xi).exp();
    (e - S::one()) / (e + S::one())
}

impl Poisson {
    /// The exact solution at `x`.
    pub fn exact<S: Scalar, const D: usize>(&self, x: &[S; D]) -> S {
        let r2 = x.iter().fold(S::zero(), |a, &v| a + v * v);
        // As in C's ex12, every problem but the ball takes 2/3 |x|^2 in 3-D.
        match self.0 {
            Coefficient::Ball => {
                let half = S::from_f64(0.5);
                let r2 = x
                    .iter()
                    .fold(S::zero(), |a, &v| a + (v - half) * (v - half));
                tanh(S::from_f64(ALPHA) * (S::from_f64(RADIUS2) - r2)) + S::one()
            }
            _ if D == 3 => S::from_f64(2.0) * r2 / S::from_f64(3.0),
            _ => r2,
        }
    }
}

impl<const D: usize> FeModel<1, D> for Poisson {
    fn eval<S: Scalar>(&self, p: &QuadPoint<S, 1, D>, r: &mut Integrands<S, 1, D>) {
        let g = p.grad[0];
        match self.0 {
            Coefficient::None => {
                r.f0 = [S::from_f64(4.0)];
                r.f1 = [g];
            }
            Coefficient::Analytic => {
                let nu = p.x[0] + p.x[1];
                r.f0 = [S::from_f64(6.0) * nu];
                r.f1 = [g.map(|gd| nu * gd)];
            }
            Coefficient::Nonlinear => {
                let nu = g.iter().fold(S::zero(), |a, &gd| a + gd * gd);
                r.f0 = [S::from_f64(16.0) * (p.x[0] * p.x[0] + p.x[1] * p.x[1])];
                r.f1 = [g.map(|gd| S::from_f64(0.5) * nu * gd)];
            }
            Coefficient::Ball => {
                let half = S::from_f64(0.5);
                let r2 =
                    p.x.iter()
                        .fold(S::zero(), |a, &x| a + (x - half) * (x - half));
                let alpha = S::from_f64(ALPHA);
                let t = tanh(alpha * (S::from_f64(RADIUS2) - r2));
                let sech2 = S::one() - t * t;
                let c = S::from_f64(-2.0 * D as f64 * ALPHA)
                    - S::from_f64(8.0) * alpha * alpha * r2 * t;
                r.f0 = [c * sech2];
                r.f1 = [g];
            }
        }
    }

    fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; D]) -> [S; 1] {
        [self.exact(x)]
    }
}
