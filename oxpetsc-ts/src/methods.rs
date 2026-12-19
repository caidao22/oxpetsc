//! The integrators, each written once as recorded operations.

use crate::model::Part;
use crate::tableau::{ArkTableau, DirkTableau, RkTableau};
use crate::tape::{Method, Slot, Step, StepContext};
use crate::ts::SspType;
use oxpetsc_core::{RealScalar, Result, bail, ensure};
use std::sync::Arc;

/// A diagonally implicit Runge-Kutta method from a tableau (PETSc's `TSDIRK`), for models
/// with any diagonal mass. Backward Euler and Crank-Nicolson are two of its tableaux.
#[derive(Clone, Debug)]
pub(crate) struct Dirk {
    pub(crate) tab: Arc<DirkTableau>,
}

impl<T: RealScalar> Method<T> for Dirk {
    fn name(&self) -> String {
        format!("dirk {}", self.tab.name)
    }

    fn has_error_estimate(&self) -> bool {
        self.tab.bembed.is_some()
    }

    fn step(&mut self, cx: &mut StepContext<'_, T>, t: f64, h: f64) -> Result<Option<Step>> {
        let tab = &*self.tab;
        let s = tab.stages();
        let u = cx.input();
        let last = tab.stiffly_accurate();
        let estimate = tab.bembed.is_some() && cx.wants_estimate();
        let mut y: Vec<Slot> = Vec::with_capacity(s);
        let mut k: Vec<Slot> = Vec::with_capacity(s);
        for i in 0..s {
            let ti = t + h * tab.c[i];
            let mut terms = vec![(1.0, u)];
            terms.extend((0..i).map(|j| (h * tab.a[i * s + j], k[j])));
            let z = cx.lin(&terms)?;
            let aii = tab.a[i * s + i];
            if aii == 0.0 {
                // The explicit first stage: the slope at u.
                y.push(z);
                k.push(cx.slope(ti, z, Part::Full)?);
            } else {
                // m(Y) (Y - Z) / (a_ii h) - f(Y) = 0, and the slope (Y - Z) / (a_ii h).
                let shift = (1.0 / aii) / h;
                let guess = if i > 0 { y[i - 1] } else { u };
                let Some(yi) = cx.newton(ti, Part::Full, shift, z, guess)? else {
                    return Ok(None);
                };
                y.push(yi);
                // A stiffly accurate method needs the last slope only for the estimate.
                if i + 1 < s || !last || estimate {
                    k.push(cx.lin(&[(-shift, z), (shift, yi)])?);
                }
            }
        }
        let output = if last {
            y[s - 1]
        } else {
            let mut terms = vec![(1.0, u)];
            terms.extend((0..s).map(|j| (h * tab.b[j], k[j])));
            cx.lin(&terms)?
        };
        let error = match &tab.bembed {
            Some(e) if estimate => {
                let d: Vec<_> = (0..s).map(|j| (h * (e[j] - tab.b[j]), k[j])).collect();
                Some(cx.error_estimate(output, &d)?)
            }
            _ => None,
        };
        let quadrature = nodes(&tab.b, &tab.c, &y, t, h);
        Ok(Some(Step {
            output,
            error,
            order: tab.order,
            keep: Vec::new(),
            quadrature,
        }))
    }
}

/// An explicit Runge-Kutta method from a tableau (PETSc's `TSRK`).
#[derive(Clone, Debug)]
pub(crate) struct Rk {
    pub(crate) tab: Arc<RkTableau>,
}

impl<T: RealScalar> Method<T> for Rk {
    fn name(&self) -> String {
        format!("rk {}", self.tab.name)
    }

    fn has_error_estimate(&self) -> bool {
        self.tab.bembed.is_some()
    }

    fn step(&mut self, cx: &mut StepContext<'_, T>, t: f64, h: f64) -> Result<Option<Step>> {
        let tab = &*self.tab;
        let s = tab.stages();
        let u = cx.input();
        let mut k: Vec<Slot> = Vec::with_capacity(s);
        let mut y: Vec<Slot> = Vec::with_capacity(s);
        for i in 0..s {
            let mut terms = vec![(1.0, u)];
            terms.extend((0..i).map(|j| (h * tab.a[i * s + j], k[j])));
            y.push(cx.lin(&terms)?);
            k.push(cx.slope(t + h * tab.c[i], y[i], Part::Full)?);
        }
        let mut terms = vec![(1.0, u)];
        terms.extend((0..s).map(|j| (h * tab.b[j], k[j])));
        let output = cx.lin(&terms)?;
        let error = match &tab.bembed {
            Some(e) if cx.wants_estimate() => {
                let d: Vec<_> = (0..s).map(|j| (h * (e[j] - tab.b[j]), k[j])).collect();
                Some(cx.error_estimate(output, &d)?)
            }
            _ => None,
        };
        let quadrature = nodes(&tab.b, &tab.c, &y, t, h);
        Ok(Some(Step {
            output,
            error,
            order: tab.order,
            keep: Vec::new(),
            quadrature,
        }))
    }
}

/// An additive Runge-Kutta method from a tableau pair (PETSc's `TSARKIMEX`, which needs unit
/// mass): the stiff term implicit, the nonstiff term explicit. Slopes include the mass, so any
/// nonzero mass works.
#[derive(Clone, Debug)]
pub(crate) struct Arkimex {
    pub(crate) tab: Arc<ArkTableau>,
}

impl<T: RealScalar> Method<T> for Arkimex {
    fn name(&self) -> String {
        format!("arkimex {}", self.tab.name)
    }

    fn has_error_estimate(&self) -> bool {
        self.tab.bembed.is_some()
    }

    fn step(&mut self, cx: &mut StepContext<'_, T>, t: f64, h: f64) -> Result<Option<Step>> {
        let tab = &*self.tab;
        let s = tab.stages();
        let u = cx.input();
        let mut y: Vec<Slot> = Vec::with_capacity(s);
        let mut fi: Vec<Slot> = Vec::with_capacity(s);
        let mut fe: Vec<Slot> = Vec::with_capacity(s);
        for i in 0..s {
            let ti = t + h * tab.ct[i];
            let mut terms = vec![(1.0, u)];
            terms.extend((0..i).map(|j| (h * tab.at[i * s + j], fi[j])));
            terms.extend((0..i).map(|j| (h * tab.a[i * s + j], fe[j])));
            let z = cx.lin(&terms)?;
            let att = tab.at[i * s + i];
            if att == 0.0 {
                if i > 0 {
                    bail!(
                        Unsupported,
                        "ARKIMEX {}: explicit stages other than the first are not supported",
                        tab.name
                    );
                }
                y.push(z);
                fi.push(cx.slope(ti, z, Part::Stiff)?);
            } else {
                // PETSc's shift scoeff / h, with scoeff = 1 / at_ii.
                let shift = (1.0 / att) / h;
                let guess = if i > 0 { y[i - 1] } else { u };
                let Some(yi) = cx.newton(ti, Part::Stiff, shift, z, guess)? else {
                    return Ok(None);
                };
                y.push(yi);
                fi.push(cx.lin(&[(-shift, z), (shift, yi)])?);
            }
            fe.push(cx.slope(t + h * tab.c[i], y[i], Part::Nonstiff)?);
        }
        let mut terms = vec![(1.0, u)];
        terms.extend((0..s).map(|j| (h * tab.bt[j], fi[j])));
        terms.extend((0..s).map(|j| (h * tab.b[j], fe[j])));
        let output = cx.lin(&terms)?;
        let error = match &tab.bembed {
            Some((et, e)) if cx.wants_estimate() => {
                let mut d: Vec<_> = (0..s).map(|j| (h * (et[j] - tab.bt[j]), fi[j])).collect();
                d.extend((0..s).map(|j| (h * (e[j] - tab.b[j]), fe[j])));
                Some(cx.error_estimate(output, &d)?)
            }
            _ => None,
        };
        // Integral costs take the implicit tableau's weights and times.
        let quadrature = nodes(&tab.bt, &tab.ct, &y, t, h);
        Ok(Some(Step {
            output,
            error,
            order: tab.order,
            keep: Vec::new(),
            quadrature,
        }))
    }
}

/// The strong stability preserving Runge-Kutta methods of PETSc's `TSSSP`, in its low-storage
/// forms: `rks2` (order 2, any number of stages), `rks3` (order 3, a square number of stages),
/// and `rk104` (order 4, ten stages).
#[derive(Clone, Debug)]
pub(crate) struct Ssp {
    pub(crate) kind: SspType,
    pub(crate) stages: usize,
}

impl<T: RealScalar> Method<T> for Ssp {
    fn name(&self) -> String {
        format!("ssp {:?} with {} stages", self.kind, self.stages)
    }

    fn has_error_estimate(&self) -> bool {
        false
    }

    fn step(&mut self, cx: &mut StepContext<'_, T>, t: f64, h: f64) -> Result<Option<Step>> {
        let u = cx.input();
        // Each stage's slope input, time, and weight in the step's sum of slopes.
        let mut nodes = Vec::new();
        let mut stage = |cx: &mut StepContext<'_, T>, c: f64, w: Slot, b: f64| {
            nodes.push((h * b, t + c * h, w));
            cx.slope(t + c * h, w, Part::Full)
        };
        let (output, order) = match self.kind {
            SspType::Rks2 => {
                let s = self.stages;
                ensure!(s >= 2, ArgWrong, "rks2 needs at least 2 stages, not {s}");
                let r = s as f64 - 1.0;
                let mut w = u;
                for i in 0..s - 1 {
                    let f = stage(cx, i as f64 / r, w, 1.0 / s as f64)?;
                    w = cx.lin(&[(1.0, w), (h / r, f)])?;
                }
                let f = stage(cx, 1.0, w, 1.0 / s as f64)?;
                let s = s as f64;
                (cx.lin(&[((s - 1.0) / s, w), (h / s, f), (1.0 / s, u)])?, 2)
            }
            SspType::Rks3 => {
                let s = self.stages;
                let n = ((s as f64).sqrt() + 0.001) as usize;
                ensure!(
                    n * n == s && n >= 2,
                    ArgWrong,
                    "rks3 needs a square number of stages, at least 4, not {s}"
                );
                let (r, nf) = ((s - n) as f64, n as f64);
                let c = |i: usize| {
                    if i < n * (n + 1) / 2 {
                        i as f64 / r
                    } else {
                        (i - n) as f64 / r
                    }
                };
                // Weights: the stages folded into the special stage count (n-1)/(2n-1).
                let (first, special) = ((n - 1) * (n - 2) / 2, n * (n + 1) / 2 - 1);
                let fold = (nf - 1.0) / (2.0 * nf - 1.0);
                let b = |i: usize| {
                    if (first..=special).contains(&i) {
                        fold / r
                    } else {
                        1.0 / r
                    }
                };
                let mut w = u;
                let mut w1 = u;
                for i in 0..s {
                    if i == first {
                        w1 = w;
                    }
                    let f = stage(cx, c(i), w, b(i))?;
                    w = if i == special {
                        let a = nf / (2.0 * nf - 1.0);
                        cx.lin(&[
                            (a, w1),
                            ((nf - 1.0) * h / (r * (2.0 * nf - 1.0)), f),
                            (fold, w),
                        ])?
                    } else {
                        cx.lin(&[(1.0, w), (h / r, f)])?
                    };
                }
                (w, 3)
            }
            SspType::Rk104 => {
                let c = [0.0, 1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0].map(|x| x / 6.0);
                let mut w = u;
                for &ci in &c[..5] {
                    let f = stage(cx, ci, w, 0.1)?;
                    w = cx.lin(&[(1.0, w), (h / 6.0, f)])?;
                }
                let w1 = cx.lin(&[(1.0 / 25.0, u), (9.0 / 25.0, w)])?;
                w = cx.lin(&[(15.0, w1), (-5.0, w)])?;
                for &ci in &c[5..] {
                    let f = stage(cx, ci, w, 0.1)?;
                    w = cx.lin(&[(1.0, w), (h / 6.0, f)])?;
                }
                let f = stage(cx, 1.0, w, 0.1)?;
                (cx.lin(&[(3.0 / 5.0, w), (h / 10.0, f), (1.0, w1)])?, 4)
            }
        };
        Ok(Some(Step {
            output,
            error: None,
            order,
            keep: Vec::new(),
            quadrature: nodes,
        }))
    }
}

/// The quadrature nodes `(h b_i, t + c_i h, Y_i)` of the stages with nonzero weights.
fn nodes(b: &[f64], c: &[f64], y: &[Slot], t: f64, h: f64) -> Vec<(f64, f64, Slot)> {
    (0..b.len())
        .filter(|&i| b[i] != 0.0)
        .map(|i| (h * b[i], t + c[i] * h, y[i]))
        .collect()
}

/// How a BDF run starts before it has the past states of its order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BdfStart {
    /// PETSc's: a backward Euler half step, then BDF2, with the order raised by one per step.
    Half,
    /// DIRK steps (`es324sal`, order 3) until the history has the order's states.
    Dirk,
}

/// Variable-step BDF of order 1 to 6 (PETSc's `TSBDF`), for models with any diagonal mass,
/// including algebraic equations. The coefficients come from the Lagrange polynomial through the
/// actual times of the new and past states, so step changes need no interpolation.
#[derive(Clone, Debug)]
pub(crate) struct Bdf {
    pub(crate) order: usize,
    pub(crate) start: BdfStart,
    pub(crate) extrapolate: bool,
    pub(crate) dirk: Dirk,
}

/// The Lagrange basis on the times `ts` at `t`.
fn lagrange(ts: &[f64], t: f64) -> Vec<f64> {
    (0..ts.len())
        .map(|k| {
            (0..ts.len())
                .filter(|&j| j != k)
                .fold(1.0, |l, j| l * (t - ts[j]) / (ts[k] - ts[j]))
        })
        .collect()
}

/// The derivatives of the Lagrange basis on the times `ts` at `t`, as PETSc's
/// `LagrangeBasisDers()`.
fn lagrange_ders(ts: &[f64], t: f64) -> Vec<f64> {
    let n = ts.len();
    (0..n)
        .map(|k| {
            let mut d = 0.0;
            for j in (0..n).filter(|&j| j != k) {
                let mut l = 1.0 / (ts[k] - ts[j]);
                for i in (0..n).filter(|&i| i != j && i != k) {
                    l *= (t - ts[i]) / (ts[k] - ts[i]);
                }
                d += l;
            }
            d
        })
        .collect()
}

/// The integrals over `[a, b]` of the Lagrange basis on the times `ts`, by Gauss-Legendre with 4
/// points, exact for the degrees up to 6 of BDF.
fn lagrange_integrals(ts: &[f64], a: f64, b: f64) -> Vec<f64> {
    let (x0, x1) = (0.339_981_043_584_856_3, 0.861_136_311_594_052_6);
    let (w0, w1) = (0.652_145_154_862_546_1, 0.347_854_845_137_453_9);
    let (m, r) = ((a + b) / 2.0, (b - a) / 2.0);
    let mut out = vec![0.0; ts.len()];
    for (x, w) in [(-x1, w1), (-x0, w0), (x0, w0), (x1, w1)] {
        for (o, l) in out.iter_mut().zip(lagrange(ts, m + r * x)) {
            *o += r * w * l;
        }
    }
    out
}

impl<T: RealScalar> Method<T> for Bdf {
    fn name(&self) -> String {
        format!("bdf {}", self.order)
    }

    fn has_error_estimate(&self) -> bool {
        true
    }

    fn step(&mut self, cx: &mut StepContext<'_, T>, t: f64, h: f64) -> Result<Option<Step>> {
        let mut window = cx.history().to_vec();
        let order = self.order;
        let mut half = None;
        if window.len() < order && self.start == BdfStart::Dirk {
            let Some(mut step) = self.dirk.step(cx, t, h)? else {
                return Ok(None);
            };
            step.keep = window;
            return Ok(Some(step));
        }
        if window.len() == 1 && order > 1 {
            // PETSc's restart: backward Euler to t + h/2 gives a second past state.
            let th = t + h / 2.0;
            let u = window[0].1;
            let a = lagrange_ders(&[th, t], th);
            let z = cx.lin(&[(-a[1] / a[0], u)])?;
            let Some(x) = cx.newton(th, Part::Full, a[0], z, u)? else {
                return Ok(None);
            };
            window.push((th, x));
            half = Some(x);
        }
        let n = window.len();
        let k = n.min(order);
        let tn = t + h;
        let times: Vec<f64> = std::iter::once(tn)
            .chain(window.iter().map(|w| w.0))
            .collect();
        let slot = |i: usize| window[i - 1].1;
        // The initial guess: the past states extrapolated, one order lower after a rejection.
        let guess = if self.extrapolate {
            let m = (k + 1 - usize::from(cx.is_retry())).min(n);
            let l = lagrange(&times[1..=m], tn);
            cx.lin(&(1..=m).map(|i| (l[i - 1], slot(i))).collect::<Vec<_>>())?
        } else {
            match half {
                Some(x) if !cx.is_retry() => x,
                _ => window[0].1,
            }
        };
        // x' = a_0 x + sum of a_i x_i, so m(x) a_0 (x - z) = f(x) with z = -sum of a_i x_i / a_0.
        let a = lagrange_ders(&times[..=k], tn);
        let terms: Vec<_> = (1..=k).map(|i| (-a[i] / a[0], slot(i))).collect();
        let z = cx.lin(&terms)?;
        let Some(x) = cx.newton(tn, Part::Full, a[0], z, guess)? else {
            return Ok(None);
        };
        // PETSc's estimate: the difference of the derivative formulas of orders k_e and k_e + 1.
        let ke = k.min(n - 1);
        let error = if cx.wants_estimate() && ke > 0 {
            let lo = lagrange_ders(&times[..=ke], tn);
            let hi = lagrange_ders(&times[..ke + 2], tn);
            let alpha = |i: usize| (lo.get(i).copied().unwrap_or(0.0) - hi[i]) / lo[0];
            let mut d = vec![(alpha(0), x)];
            d.extend((1..ke + 2).map(|i| (alpha(i), slot(i))));
            Some(cx.error_estimate(x, &d)?)
        } else {
            None
        };
        // Integral costs: the integral of the interpolating polynomial over the step.
        let w = lagrange_integrals(&times[..=k], t, tn);
        let mut quadrature = vec![(w[0], tn, x)];
        quadrature.extend(
            (1..=k)
                .map(|i| (w[i], times[i], slot(i)))
                .filter(|q| q.0 != 0.0),
        );
        window.truncate(order);
        Ok(Some(Step {
            output: x,
            error,
            order: ke + 1,
            keep: window,
            quadrature,
        }))
    }
}
