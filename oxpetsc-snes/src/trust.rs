//! Trust-region Newton (PETSc's `SNESNEWTONTR`, with the Newton step cut to the radius).

use crate::linesearch::{LineSearchReason, Outcome, Problem, Vectors};
use oxpetsc_core::{Prefixed, RealScalar, Result, Scalar, ensure};
use oxpetsc_vec::{NormType, Vector};

/// The radius of the trust region. The settings are fixed: a step is accepted when it achieves
/// a thousandth of the predicted reduction, the radius shrinks to a quarter below a quarter,
/// and doubles when a cut step achieves three quarters.
#[derive(Clone, Debug)]
pub(crate) struct TrustRegion {
    delta0: Option<f64>,
    delta: f64,
    delta_min: f64,
}

/// Why a trust-region step failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Failure {
    /// The radius fell below its minimum.
    Radius,
    /// The function limit was reached.
    FunctionCount,
}

const ACCEPT: f64 = 0.001;
const SHRINK_BELOW: f64 = 0.25;
const GROW_ABOVE: f64 = 0.75;

impl TrustRegion {
    pub fn new() -> Self {
        TrustRegion {
            delta0: None,
            delta: f64::NAN,
            delta_min: 0.0,
        }
    }

    /// Starts a solve: the radius is set by the first step unless `-snes_tr_delta0` gives it.
    pub fn reset(&mut self) {
        self.delta = self.delta0.unwrap_or(f64::NAN);
    }

    pub fn read(&mut self, o: &Prefixed<'_>) -> Result<()> {
        o.section("Trust region (newtontr)");
        self.delta0 = o.read_optional(
            "snes_tr_delta0",
            "length of the first Newton step",
            "initial radius",
        )?;
        if let Some(d) = self.delta0 {
            ensure!(d > 0.0, ArgWrong, "-snes_tr_delta0 must be positive");
        }
        self.delta = self.delta0.unwrap_or(f64::NAN);
        Ok(())
    }

    /// Takes the Newton step `y` cut to the radius, shrinking the radius until the step reduces
    /// `||F||^2 / 2` as the Gauss-Newton model predicts. `jy` gets `J y`. On success `x` and `f`
    /// hold the new point.
    pub fn step<T: Scalar>(
        &mut self,
        p: &mut Problem<'_, '_, T>,
        v: Vectors<T>,
        jy: &mut Vector<T>,
        fnorm: f64,
    ) -> Result<std::result::Result<Outcome, Failure>> {
        let Vectors { x, f, y, w, g } = v;
        let ynorm = y.norm(NormType::Two)?.to_f64();
        if self.delta.is_nan() {
            // The first step is the full Newton step; the radius is then scale free.
            self.delta = ynorm;
        }
        self.delta_min = 1e-12 * self.delta0.unwrap_or(ynorm.max(f64::MIN_POSITIVE));
        p.jac.apply(y, jy)?;
        // The model of 0.5 |F - s J y|^2 has the terms F . J y and |J y|^2.
        let fjy = f.dot(jy)?.re().to_f64();
        let jj = jy.norm(NormType::Two)?.to_f64().powi(2);
        let fk = 0.5 * fnorm * fnorm;
        loop {
            let truncated = ynorm > self.delta;
            let s = if truncated { self.delta / ynorm } else { 1.0 };
            let predicted = s * fjy - 0.5 * s * s * jj;
            if p.nfuncs.get() >= p.max_funcs {
                return Ok(Err(Failure::FunctionCount));
            }
            w.waxpy(T::from_f64(-s), y, x)?;
            p.func.call(w, g)?;
            let gnorm = g.norm(NormType::Two)?.to_f64();
            let fk1 = 0.5 * gnorm * gnorm;
            let rho = if !fk1.is_finite() || predicted <= 0.0 {
                ACCEPT
            } else {
                (fk - fk1) / predicted
            };
            if rho < SHRINK_BELOW {
                self.delta *= 0.25;
            } else if rho > GROW_ABOVE && truncated {
                self.delta *= 2.0;
            }
            if rho > ACCEPT {
                x.copy_from(w)?;
                f.copy_from(g)?;
                return Ok(Ok(Outcome {
                    reason: LineSearchReason::Succeeded,
                    xnorm: x.norm(NormType::Two)?.to_f64(),
                    fnorm: gnorm,
                    ynorm: s * ynorm,
                }));
            }
            if self.delta < self.delta_min {
                return Ok(Err(Failure::Radius));
            }
        }
    }
}
