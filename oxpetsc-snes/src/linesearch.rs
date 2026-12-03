//! Line searches for Newton's method (PETSc's `SNESLineSearch`).

use crate::mffd::Residual;
use oxpetsc_core::{Comm, Prefixed, RealScalar, Result, Scalar, cfmt, ensure};
use oxpetsc_mat::Operator;
use oxpetsc_vec::{NormType, Vector};
use std::cell::Cell;

/// The line search types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineSearchType {
    /// Backtracking with polynomial interpolation until `||F||^2 / 2` decreases enough.
    Bt,
    /// The full step, scaled by the damping factor.
    Basic,
}

oxpetsc_core::option_choices!(LineSearchType {
    "bt" => LineSearchType::Bt,
    "basic" => LineSearchType::Basic,
    "none" => LineSearchType::Basic,
});

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LineSearchReason {
    Succeeded,
    FailedReduct,
    FailedNanOrInf,
    FailedFunctionCount,
}

/// The result of a line search: on success, `x` and `f` hold the new point and its function.
pub(crate) struct Outcome {
    pub reason: LineSearchReason,
    pub xnorm: f64,
    pub fnorm: f64,
    pub ynorm: f64,
}

/// What a line search needs from the solver.
pub(crate) struct Problem<'a, 'f, T: Scalar> {
    pub func: &'a Residual<'f, T>,
    pub nfuncs: &'a Cell<usize>,
    pub max_funcs: usize,
    pub stol: f64,
    pub jac: &'a dyn Operator<T>,
    pub comm: &'a Comm,
}

/// The point `x` with function `f`, the step `y`, and work vectors `w` and `g`.
pub(crate) struct Vectors<'a, T: Scalar> {
    pub x: &'a mut Vector<T>,
    pub f: &'a mut Vector<T>,
    pub y: &'a Vector<T>,
    pub w: &'a mut Vector<T>,
    pub g: &'a mut Vector<T>,
}

/// Line search settings.
#[derive(Clone, Debug)]
pub(crate) struct LineSearch {
    kind: LineSearchType,
    order: usize,
    alpha: f64,
    minlambda: f64,
    max_it: usize,
    damping: f64,
    monitor: bool,
}

impl Default for LineSearch {
    fn default() -> Self {
        LineSearch {
            kind: LineSearchType::Bt,
            order: 3,
            alpha: 1e-4,
            minlambda: 1e-12,
            max_it: 40,
            damping: 1.0,
            monitor: false,
        }
    }
}

const ORDER_NAMES: [&str; 3] = ["Linear", "Quadratic", "Cubic"];

impl LineSearch {
    pub fn kind(&self) -> LineSearchType {
        self.kind
    }

    pub fn set_from_options(&mut self, o: &Prefixed) -> Result<()> {
        o.section("Line search (SNESLineSearch)");
        self.kind = o.read("snes_linesearch_type", self.kind, "line search")?;
        self.order = o.read(
            "snes_linesearch_order",
            self.order,
            "order of the bt interpolation: 1, 2, or 3",
        )?;
        ensure!(
            (1..=3).contains(&self.order),
            Options,
            "-snes_linesearch_order must be 1, 2, or 3"
        );
        self.alpha = o.read(
            "snes_linesearch_alpha",
            self.alpha,
            "fraction of the predicted decrease that bt requires",
        )?;
        let minlambda = "smallest step bt tries";
        self.minlambda = o.read("snes_linesearch_minlambda", self.minlambda, minlambda)?;
        let max_it = "maximum number of bt step reductions";
        self.max_it = o.read("snes_linesearch_max_it", self.max_it, max_it)?;
        let damping = "the first step, or the step of basic";
        self.damping = o.read("snes_linesearch_damping", self.damping, damping)?;
        let monitor = "print the steps of the line search";
        self.monitor = o.read("snes_linesearch_monitor", self.monitor, monitor)?;
        Ok(())
    }

    pub fn apply<T: Scalar>(
        &self,
        p: &mut Problem<'_, '_, T>,
        v: Vectors<T>,
        fnorm: f64,
    ) -> Result<Outcome> {
        match self.kind {
            LineSearchType::Bt => self.bt(p, v, fnorm),
            LineSearchType::Basic => self.basic(p, v),
        }
    }

    fn say(&self, p: &Problem<'_, '_, impl Scalar>, message: std::fmt::Arguments) {
        if self.monitor && p.comm.rank() == 0 {
            println!("      Line search: {message}");
        }
    }

    /// `w = x - lambda y` and `g = F(w)`. Returns `||g||`, or `None` at the function limit.
    fn trial<T: Scalar>(
        p: &mut Problem<'_, '_, T>,
        v: &mut Vectors<T>,
        lambda: f64,
    ) -> Result<Option<f64>> {
        v.w.waxpy(T::from_f64(-lambda), v.y, v.x)?;
        if p.nfuncs.get() >= p.max_funcs {
            return Ok(None);
        }
        p.func.call(v.w, v.g)?;
        Ok(Some(v.g.norm(NormType::Two)?.to_f64()))
    }

    /// PETSc's `basic` line search: the damped full step.
    fn basic<T: Scalar>(&self, p: &mut Problem<'_, '_, T>, v: Vectors<T>) -> Result<Outcome> {
        v.w.waxpy(T::from_f64(-self.damping), v.y, v.x)?;
        p.func.call(v.w, v.f)?;
        let fnorm = v.f.norm(NormType::Two)?.to_f64();
        let ynorm = v.y.norm(NormType::Two)?.to_f64();
        let xnorm = v.w.norm(NormType::Two)?.to_f64();
        v.x.copy_from(v.w)?;
        Ok(Outcome {
            reason: LineSearchReason::Succeeded,
            xnorm,
            fnorm,
            ynorm,
        })
    }

    /// PETSc's `bt` line search without an objective function.
    fn bt<T: Scalar>(
        &self,
        p: &mut Problem<'_, '_, T>,
        mut v: Vectors<T>,
        fnorm: f64,
    ) -> Result<Outcome> {
        let ynorm = v.y.norm(NormType::Two)?.to_f64();
        let xnorm = v.x.norm(NormType::Two)?.to_f64();
        let fail = |reason| {
            Ok(Outcome {
                reason,
                xnorm,
                fnorm,
                ynorm,
            })
        };
        if ynorm == 0.0 {
            self.say(p, format_args!("Initial direction and size is 0"));
            return fail(LineSearchReason::FailedReduct);
        }
        let f0 = 0.5 * fnorm * fnorm;
        p.jac.apply(v.y, v.w)?;
        let mut initslope = v.f.dot(v.w)?.re().to_f64();
        if initslope > 0.0 {
            initslope = -initslope;
        }
        if initslope == 0.0 {
            initslope = -1.0;
        }
        let alpha = self.alpha;
        let mut lambda = self.damping;
        let (mut gnorm, mut g);
        loop {
            let Some(n) = Self::trial(p, &mut v, lambda)? else {
                return fail(LineSearchReason::FailedFunctionCount);
            };
            gnorm = n;
            g = 0.5 * gnorm * gnorm;
            if g.is_finite() {
                break;
            }
            self.say(
                p,
                format_args!(
                    "objective function at lambdas = {} is infinity or NaN, cutting lambda",
                    cfmt::fmt_g_point(lambda)
                ),
            );
            if lambda <= self.minlambda {
                return fail(LineSearchReason::FailedNanOrInf);
            }
            lambda *= 0.5;
        }
        if g <= f0 + lambda * alpha * initslope {
            self.say(
                p,
                format_args!(
                    "Using full step: fnorm {} gnorm {}",
                    cfmt::fmt_e(fnorm, 12),
                    cfmt::fmt_e(gnorm, 12)
                ),
            );
        } else {
            if p.stol * xnorm > ynorm {
                self.say(
                    p,
                    format_args!(
                        "Ended due to ynorm < stol*xnorm ({} < {}).",
                        cfmt::fmt_e(ynorm, 12),
                        cfmt::fmt_e(p.stol * xnorm, 12)
                    ),
                );
                return fail(LineSearchReason::Succeeded);
            }
            let clip = |t: f64, l: f64| t.min(0.5 * l).max(0.1 * l);
            let mut lambdaprev = lambda;
            let mut gprev = g;
            if self.order > 1 {
                let t = -initslope * lambda * lambda / (2.0 * (g - f0 - lambda * initslope));
                lambda = clip(t, lambda);
                let Some(n) = Self::trial(p, &mut v, lambda)? else {
                    return fail(LineSearchReason::FailedFunctionCount);
                };
                gnorm = n;
                g = 0.5 * gnorm * gnorm;
                if !g.is_finite() {
                    return fail(LineSearchReason::FailedNanOrInf);
                }
                self.say(
                    p,
                    format_args!("gnorm after quadratic fit {}", cfmt::fmt_e(gnorm, 12)),
                );
            }
            if self.order > 1 && g <= f0 + lambda * alpha * initslope {
                self.say(
                    p,
                    format_args!(
                        "Quadratically determined step, lambda={}",
                        cfmt::fmt_e(lambda, 16)
                    ),
                );
            } else {
                let name = ORDER_NAMES[self.order - 1];
                for count in 0..self.max_it {
                    if lambda <= self.minlambda {
                        self.say(
                            p,
                            format_args!("unable to find good step length! After {count} tries "),
                        );
                        return fail(LineSearchReason::FailedReduct);
                    }
                    let t = match self.order {
                        3 => {
                            let t1 = g - f0 - lambda * initslope;
                            let t2 = gprev - f0 - lambdaprev * initslope;
                            let (l2, p2) = (lambda * lambda, lambdaprev * lambdaprev);
                            let a = (t1 / l2 - t2 / p2) / (lambda - lambdaprev);
                            let b =
                                (-lambdaprev * t1 / l2 + lambda * t2 / p2) / (lambda - lambdaprev);
                            let d = (b * b - 3.0 * a * initslope).max(0.0);
                            if a == 0.0 {
                                -initslope / (2.0 * b)
                            } else {
                                (-b + d.sqrt()) / (3.0 * a)
                            }
                        }
                        2 => -initslope * lambda * lambda / (2.0 * (g - f0 - lambda * initslope)),
                        _ => 0.5 * lambda,
                    };
                    lambdaprev = lambda;
                    gprev = g;
                    lambda = clip(t, lambda);
                    let Some(n) = Self::trial(p, &mut v, lambda)? else {
                        return fail(LineSearchReason::FailedFunctionCount);
                    };
                    gnorm = n;
                    g = 0.5 * gnorm * gnorm;
                    if !g.is_finite() {
                        return fail(LineSearchReason::FailedNanOrInf);
                    }
                    if g <= f0 + lambda * alpha * initslope {
                        self.say(
                            p,
                            format_args!(
                                "{name} step, current gnorm {} lambda={}",
                                cfmt::fmt_e(gnorm, 12),
                                cfmt::fmt_e(lambda, 16)
                            ),
                        );
                        break;
                    }
                    self.say(
                        p,
                        format_args!(
                            "{name} step no good, shrinking lambda, current gnorm {} lambda={}",
                            cfmt::fmt_e(gnorm, 12),
                            cfmt::fmt_e(lambda, 16)
                        ),
                    );
                }
            }
        }
        v.x.copy_from(v.w)?;
        v.f.copy_from(v.g)?;
        Ok(Outcome {
            reason: LineSearchReason::Succeeded,
            xnorm: v.x.norm(NormType::Two)?.to_f64(),
            fnorm: gnorm,
            ynorm,
        })
    }
}
