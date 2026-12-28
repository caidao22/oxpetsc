//! The heat equation at one quadrature point. The build script also compiles this file for GPUs
//! (`oxpetsc_build::fe_time_models`), so it uses only the items of `oxpetsc-kernel`.

use core::f64::consts::PI;
use oxpetsc::{FeTerms, FeTimeModel, Params, QuadPoint, Scalar};

/// The exact solution.
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
pub enum Solution {
    QuadraticLinear,
    QuadraticTrig,
    TrigLinear,
    TrigTrig,
}

/// The model. On a GPU it is copied to device memory, so it holds plain data.
#[repr(C)]
pub struct Heat {
    pub sol: Solution,
}

impl Heat {
    /// The exact solution at time `t` and position `x`.
    pub fn exact<S: Scalar>(&self, t: S, x: &[S]) -> S {
        let d = S::from_f64(x.len() as f64);
        let pi = S::from_f64(PI);
        let quad = x.iter().fold(S::zero(), |a, &xi| a + xi * xi);
        let trig = x.iter().fold(S::zero(), |a, &xi| a + (pi * xi).cos());
        match self.sol {
            Solution::QuadraticLinear => d * t + quad,
            Solution::QuadraticTrig => d * t.cos() + quad,
            Solution::TrigLinear => d * pi * pi * t + trig,
            Solution::TrigTrig => pi * pi * t.cos() + trig,
        }
    }
}

impl<const D: usize> FeTimeModel<1, D> for Heat {
    fn eval<S: Scalar>(
        &self,
        t: f64,
        p: &QuadPoint<S, 1, D>,
        _: &Params<S>,
        eq: &mut FeTerms<S, 1, D>,
    ) {
        let d = S::from_f64(D as f64);
        let pi2 = S::from_f64(PI * PI);
        let sin = S::from_f64(t).sin();
        let cos =
            p.x.iter()
                .fold(S::zero(), |a, &xi| a + (S::from_f64(PI) * xi).cos());
        eq.stiff.f0[0] = match self.sol {
            Solution::QuadraticLinear => -d,
            Solution::QuadraticTrig => -d * (sin + S::from_f64(2.0)),
            Solution::TrigLinear => pi2 * (d - cos),
            Solution::TrigTrig => pi2 * (cos - sin),
        };
        eq.stiff.f1[0] = p.grad[0].map(|g| -g);
    }

    fn dirichlet<S: Scalar>(&self, _: &str, t: S, x: &[S; D], _: &Params<S>) -> [S; 1] {
        [self.exact(t, x)]
    }

    fn flops(&self) -> f64 {
        4.0 * D as f64
    }
}
