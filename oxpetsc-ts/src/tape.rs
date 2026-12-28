//! The record of one time step: its vector operations, replayed in reverse for the adjoint.

use crate::model::Part;
use oxpetsc_core::{Device, MemSpace, RealScalar, Result};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

/// A vector in the record of one step. Each operation writes a new slot, so every value a step
/// computes stays available to its adjoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot(pub(crate) usize);

/// One recorded operation.
#[derive(Clone, Debug)]
pub(crate) enum Op {
    /// `out = sum of alpha x`.
    Lin {
        out: usize,
        terms: Vec<(f64, usize)>,
    },
    /// `out = m^{-1} terms(t, input)` of the selected terms.
    Eval {
        out: usize,
        t: f64,
        input: usize,
        part: Part,
    },
    /// `out` solves `m(x) shift (x - z) - terms(t, x) = 0`.
    Newton {
        out: usize,
        t: f64,
        z: usize,
        shift: f64,
        part: Part,
    },
}

impl Op {
    fn out(&self) -> usize {
        match *self {
            Op::Lin { out, .. } | Op::Eval { out, .. } | Op::Newton { out, .. } => out,
        }
    }

    /// The slots whose values the adjoint of this operation reads.
    fn reads(&self, mut f: impl FnMut(usize)) {
        match *self {
            Op::Lin { .. } => {}
            Op::Eval { input, .. } => f(input),
            Op::Newton { out, z, .. } => {
                f(out);
                f(z);
            }
        }
    }

    /// Calls `f` with every input slot.
    fn inputs(&self, mut f: impl FnMut(usize)) {
        match self {
            Op::Lin { terms, .. } => terms.iter().for_each(|&(_, s)| f(s)),
            Op::Eval { input, .. } => f(*input),
            Op::Newton { z, .. } => f(*z),
        }
    }
}

/// The operations and values of one step. Slots `0..inputs` are the state at the start of the
/// step and the past states of a multistep method, most recent first. After [`Tape::compact`]
/// only the values the adjoint reads, the output, and the kept past states remain.
#[derive(Debug)]
pub(crate) struct Tape<T: RealScalar> {
    pub(crate) ops: Vec<Op>,
    pub(crate) slots: Vec<Option<Vector<T>>>,
    pub(crate) inputs: usize,
    pub(crate) output: usize,
    /// The past states kept after the output for the next step, with their times.
    pub(crate) history: Vec<(f64, usize)>,
    /// The step's quadrature nodes for integral costs: weight, time, and stage slot.
    pub(crate) quadrature: Vec<(f64, f64, usize)>,
}

impl<T: RealScalar> Tape<T> {
    /// The value of a slot that is kept.
    pub(crate) fn value(&self, s: usize) -> &Vector<T> {
        self.slots[s].as_ref().expect("the tape keeps this slot")
    }

    /// The state at the end of the step.
    pub(crate) fn output(&self) -> &Vector<T> {
        self.value(self.output)
    }

    /// Drops the values the adjoint does not read, except the output.
    pub(crate) fn compact(&mut self, pool: &mut Vec<Vector<T>>) {
        let mut keep = vec![false; self.slots.len()];
        keep[self.output] = true;
        for &(_, s) in &self.history {
            keep[s] = true;
        }
        for &(_, _, s) in &self.quadrature {
            keep[s] = true;
        }
        for op in &self.ops {
            op.reads(|s| keep[s] = true);
        }
        for (s, k) in self.slots.iter_mut().zip(keep) {
            if !k {
                if let Some(v) = s.take() {
                    pool.push(v);
                }
            }
        }
    }

    /// The number of vectors kept.
    pub(crate) fn units(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Whether each slot depends on the input states, so needs an adjoint value.
    pub(crate) fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.slots.len()];
        live[..self.inputs].fill(true);
        for op in &self.ops {
            let mut l = false;
            op.inputs(|s| l |= live[s]);
            live[op.out()] = l;
        }
        live
    }

    /// Returns the vectors to `pool`.
    pub(crate) fn recycle(self, pool: &mut Vec<Vector<T>>) {
        pool.extend(self.slots.into_iter().flatten());
    }
}

/// What the model and solvers do for a step, without their types.
pub(crate) trait Ops<T: RealScalar> {
    /// `out = m^{-1} terms(t, x)` of the selected terms.
    fn slope(&mut self, t: f64, part: Part, x: &Vector<T>, out: &mut Vector<T>) -> Result<()>;
    /// Solves the stage equation starting from `x`; false if Newton's method fails.
    fn newton(
        &mut self,
        t: f64,
        part: Part,
        shift: f64,
        z: &Vector<T>,
        x: &mut Vector<T>,
    ) -> Result<bool>;
    /// The weighted error norm of PETSc's `TSErrorWeightedNorm()` between `u` and `y`.
    fn error_norm(&self, u: &Vector<T>, y: &Vector<T>) -> Result<f64>;
}

/// Records the operations of one step while computing them. Integrators take steps through it
/// (see [`Method`]), so their adjoints need no code of their own.
pub struct StepContext<'c, T: RealScalar> {
    ops: &'c mut dyn Ops<T>,
    pool: &'c mut Vec<Vector<T>>,
    tape: Tape<T>,
    history: Vec<(f64, Slot)>,
    estimate: bool,
    retry: bool,
}

impl<'c, T: RealScalar> StepContext<'c, T> {
    pub(crate) fn new(
        ops: &'c mut dyn Ops<T>,
        pool: &'c mut Vec<Vector<T>>,
        window: &Window<T>,
        estimate: bool,
        retry: bool,
    ) -> Result<Self> {
        let mut slots = Vec::with_capacity(window.len());
        let mut history = Vec::with_capacity(window.len());
        for (k, (t, x)) in window.entries().enumerate() {
            let mut v = take(pool, x);
            v.copy_from(x)?;
            slots.push(Some(v));
            history.push((t, Slot(k)));
        }
        Ok(StepContext {
            ops,
            pool,
            tape: Tape {
                ops: Vec::new(),
                inputs: slots.len(),
                slots,
                output: 0,
                history: Vec::new(),
                quadrature: Vec::new(),
            },
            history,
            estimate,
            retry,
        })
    }

    /// A new slot.
    fn push(&mut self) -> usize {
        let v = take(self.pool, self.tape.value(0));
        self.tape.slots.push(Some(v));
        self.tape.slots.len() - 1
    }

    /// The state at the start of the step.
    pub fn input(&self) -> Slot {
        Slot(0)
    }

    /// The state at the start of the step and the past states kept by earlier steps
    /// ([`Step::keep`]), most recent first, with their times.
    pub fn history(&self) -> &[(f64, Slot)] {
        &self.history
    }

    /// Whether an earlier attempt at this step was rejected.
    pub fn is_retry(&self) -> bool {
        self.retry
    }

    /// The value of a slot.
    #[cfg_attr(not(feature = "unstable-method"), allow(dead_code))]
    pub fn value(&self, s: Slot) -> &Vector<T> {
        self.tape.value(s.0)
    }

    /// Whether the step should return an error estimate, for an adaptive controller.
    pub fn wants_estimate(&self) -> bool {
        self.estimate
    }

    /// A linear combination `sum of alpha x`; zero with no terms. Terms with zero coefficients
    /// are skipped, and a single term with coefficient 1 is the slot itself.
    ///
    /// # Errors
    ///
    /// Errors of the vector operations.
    pub fn lin(&mut self, terms: &[(f64, Slot)]) -> Result<Slot> {
        let terms: Vec<(f64, usize)> = terms
            .iter()
            .filter(|t| t.0 != 0.0)
            .map(|&(a, s)| (a, s.0))
            .collect();
        if let [(a, s)] = terms[..] {
            if a == 1.0 {
                return Ok(Slot(s));
            }
        }
        let out = self.push();
        let (head, rest) = self.tape.slots.split_at_mut(out);
        let y = rest[0].as_mut().expect("just pushed");
        combine(y, |s| head[s].as_ref().expect("kept"), &terms)?;
        self.tape.ops.push(Op::Lin { out, terms });
        Ok(Slot(out))
    }

    /// Evaluates the slope `m^{-1} terms(t, x)` of the selected terms, zero for algebraic
    /// components.
    ///
    /// # Errors
    ///
    /// Errors of the model evaluation.
    pub fn slope(&mut self, t: f64, x: Slot, part: Part) -> Result<Slot> {
        let out = self.push();
        let (head, rest) = self.tape.slots.split_at_mut(out);
        let y = rest[0].as_mut().expect("just pushed");
        self.ops
            .slope(t, part, head[x.0].as_ref().expect("kept"), y)?;
        self.tape.ops.push(Op::Eval {
            out,
            t,
            input: x.0,
            part,
        });
        Ok(Slot(out))
    }

    /// Solves the implicit stage `m(x) shift (x - z) - terms(t, x) = 0` by Newton's method from
    /// the guess. Returns `None` if the solve fails, and the step should be rejected.
    ///
    /// # Errors
    ///
    /// Errors of the model evaluation and the solvers, other than failure to converge.
    pub fn newton(
        &mut self,
        t: f64,
        part: Part,
        shift: f64,
        z: Slot,
        guess: Slot,
    ) -> Result<Option<Slot>> {
        let out = self.push();
        let (head, rest) = self.tape.slots.split_at_mut(out);
        let x = rest[0].as_mut().expect("just pushed");
        let get = |s: usize| head[s].as_ref().expect("kept");
        x.copy_from(get(guess.0))?;
        let ok = self.ops.newton(t, part, shift, get(z.0), x)?;
        if !ok {
            return Ok(None);
        }
        self.tape.ops.push(Op::Newton {
            out,
            t,
            z: z.0,
            shift,
            part,
        });
        Ok(Some(Slot(out)))
    }

    /// The weighted error norm between `u` and `u + sum of alpha x`, as PETSc's adaptive
    /// controllers compute it from an embedded method. Not recorded.
    ///
    /// # Errors
    ///
    /// Errors of the vector operations and reductions.
    pub fn error_estimate(&mut self, u: Slot, terms: &[(f64, Slot)]) -> Result<f64> {
        let mut y = take(self.pool, self.tape.value(0));
        let mut all = vec![(1.0, u.0)];
        all.extend(terms.iter().filter(|t| t.0 != 0.0).map(|&(a, s)| (a, s.0)));
        let slots = &self.tape.slots;
        combine(&mut y, |s| slots[s].as_ref().expect("kept"), &all)?;
        let norm = self.ops.error_norm(self.tape.value(u.0), &y);
        self.pool.push(y);
        norm
    }

    /// Ends the step with `output` as the new state.
    pub(crate) fn finish(mut self, step: Step) -> Tape<T> {
        self.tape.output = step.output.0;
        self.tape.history = step.keep.iter().map(|&(t, s)| (t, s.0)).collect();
        self.tape.quadrature = step
            .quadrature
            .iter()
            .map(|&(w, t, s)| (w, t, s.0))
            .collect();
        self.tape
    }

    /// Discards a rejected step.
    pub(crate) fn discard(self) {
        self.tape.recycle(self.pool);
    }
}

/// The state at the start of a step and the past states a multistep method keeps, with times.
#[derive(Debug)]
pub(crate) struct Window<T: RealScalar> {
    pub(crate) t: f64,
    pub(crate) u: Vector<T>,
    pub(crate) past: Vec<(f64, Vector<T>)>,
}

impl<T: RealScalar> Window<T> {
    pub(crate) fn len(&self) -> usize {
        1 + self.past.len()
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = (f64, &Vector<T>)> {
        std::iter::once((self.t, &self.u)).chain(self.past.iter().map(|(t, v)| (*t, v)))
    }

    /// A copy from the pool.
    pub(crate) fn copy(&self, pool: &mut Vec<Vector<T>>) -> Result<Self> {
        let mut u = take(pool, &self.u);
        u.copy_from(&self.u)?;
        let mut past = Vec::with_capacity(self.past.len());
        for (t, x) in &self.past {
            let mut v = take(pool, x);
            v.copy_from(x)?;
            past.push((*t, v));
        }
        Ok(Window { t: self.t, u, past })
    }

    /// The window after a step: its output at time `t` and the past states it keeps.
    pub(crate) fn after(tape: &Tape<T>, t: f64, pool: &mut Vec<Vector<T>>) -> Result<Self> {
        let x = tape.output();
        let mut u = take(pool, x);
        u.copy_from(x)?;
        let mut past = Vec::with_capacity(tape.history.len());
        for &(tp, s) in &tape.history {
            let mut v = take(pool, x);
            v.copy_from(tape.value(s))?;
            past.push((tp, v));
        }
        Ok(Window { t, u, past })
    }

    pub(crate) fn recycle(self, pool: &mut Vec<Vector<T>>) {
        pool.push(self.u);
        pool.extend(self.past.into_iter().map(|(_, v)| v));
    }
}

/// Takes a vector with the layout of `like` from the pool.
pub(crate) fn take<T: RealScalar>(pool: &mut Vec<Vector<T>>, like: &Vector<T>) -> Vector<T> {
    match pool.iter().rposition(|v| v.layout().same(like.layout())) {
        Some(i) => pool.swap_remove(i),
        None => like.duplicate(),
    }
}

/// `y = sum of alpha x`: a copy of the first term when its coefficient is 1, as PETSc forms
/// stages with `VecCopy()` and `VecMAXPY()`, then one multiple update for the rest.
fn combine<'v, T: RealScalar + 'v>(
    y: &mut Vector<T>,
    get: impl Fn(usize) -> &'v Vector<T>,
    terms: &[(f64, usize)],
) -> Result<()> {
    let rest = match terms.first() {
        None => {
            y.set(T::zero());
            return Ok(());
        }
        Some(&(1.0, s)) => {
            y.copy_from(get(s))?;
            &terms[1..]
        }
        Some(_) => {
            y.set(T::zero());
            terms
        }
    };
    if !rest.is_empty() {
        let alphas: Vec<T> = rest.iter().map(|&(a, _)| T::from_f64(a)).collect();
        let xs: Vec<&Vector<T>> = rest.iter().map(|&(_, s)| get(s)).collect();
        y.maxpy(&alphas, &xs)?;
    }
    Ok(())
}

/// The result of a step.
#[derive(Clone, Debug)]
pub struct Step {
    /// The new state.
    pub output: Slot,
    /// The weighted error norm of an embedded method, if requested and available.
    pub error: Option<f64>,
    /// The order the step controller uses with `error`.
    pub order: usize,
    /// The past states a multistep method keeps for the next step, after the new state, most
    /// recent first, with their times; empty for one-step methods.
    pub keep: Vec<(f64, Slot)>,
    /// The quadrature of integral costs over the step, `h sum of b_i r(t_i, Y_i)`, as
    /// (`h b_i`, `t_i`, `Y_i`), with the weights of the method's own order.
    pub quadrature: Vec<(f64, f64, Slot)>,
}

/// A time integrator, written once from recorded operations. Its discrete adjoint comes from
/// the record, with no code of its own (design decision 10).
///
/// A multistep method reads its past states from [`StepContext::history`] and keeps them with
/// [`Step::keep`]; the runner carries them between steps, through checkpoints and adjoints. The
/// interface is public with the `unstable-method` feature.
pub trait Method<T: RealScalar> {
    /// The name, for errors and output.
    fn name(&self) -> String;
    /// Whether [`Step::error`] can be computed.
    fn has_error_estimate(&self) -> bool;
    /// Takes a step of size `dt` from time `t`. Returns `None` if a stage solve failed.
    ///
    /// # Errors
    ///
    /// Errors of the operations.
    fn step(&mut self, cx: &mut StepContext<'_, T>, t: f64, dt: f64) -> Result<Option<Step>>;
}

/// Moves checkpoint vectors between the device and the host: checkpoints live in host memory,
/// and the adjoint copies what it reads back to the device.
#[derive(Default)]
pub(crate) struct Offload {
    /// Device layouts and the host layouts of their copies.
    pairs: Vec<(Arc<Layout>, Arc<Layout>)>,
}

impl Offload {
    /// Whether any vector has gone to the host.
    pub(crate) fn active(&self) -> bool {
        !self.pairs.is_empty()
    }

    /// Whether `v` is a host copy made here.
    pub(crate) fn holds<T: RealScalar>(&self, v: &Vector<T>) -> bool {
        self.pairs.iter().any(|(_, h)| Arc::ptr_eq(h, v.layout()))
    }

    /// The host copy of `v`; a vector in host memory stays as it is. `v` goes to the pool.
    pub(crate) fn down<T: RealScalar>(
        &mut self,
        v: Vector<T>,
        pool: &mut Vec<Vector<T>>,
    ) -> Result<Vector<T>> {
        let l = v.layout();
        if l.space() == MemSpace::Host {
            return Ok(v);
        }
        let host = match self.pairs.iter().find(|(d, _)| Arc::ptr_eq(d, l)) {
            Some((_, h)) => h.clone(),
            None => {
                let comm = l.comm().with_device(Device::host());
                let h = Layout::from_local(&comm, l.local_size())?;
                self.pairs.push((l.clone(), h.clone()));
                h
            }
        };
        let h = Vector::from_vec(&host, v.host_view().to_vec())?;
        pool.push(v);
        Ok(h)
    }

    /// The device copy of `h`, from the pool; a vector that was never offloaded is copied.
    pub(crate) fn up<T: RealScalar>(
        &self,
        h: &Vector<T>,
        pool: &mut Vec<Vector<T>>,
    ) -> Result<Vector<T>> {
        let Some((dl, _)) = self
            .pairs
            .iter()
            .find(|(_, hl)| Arc::ptr_eq(hl, h.layout()))
        else {
            let mut v = take(pool, h);
            v.copy_from(h)?;
            return Ok(v);
        };
        let mut d = match pool.iter().rposition(|v| Arc::ptr_eq(v.layout(), dl)) {
            Some(i) => pool.swap_remove(i),
            None => Vector::new(dl),
        };
        d.copy_from_host(h.as_slice())?;
        Ok(d)
    }

    pub(crate) fn down_tape<T: RealScalar>(
        &mut self,
        mut tape: Tape<T>,
        pool: &mut Vec<Vector<T>>,
    ) -> Result<Tape<T>> {
        for s in tape.slots.iter_mut() {
            if let Some(v) = s.take() {
                *s = Some(self.down(v, pool)?);
            }
        }
        Ok(tape)
    }

    pub(crate) fn down_window<T: RealScalar>(
        &mut self,
        w: Window<T>,
        pool: &mut Vec<Vector<T>>,
    ) -> Result<Window<T>> {
        let mut past = Vec::with_capacity(w.past.len());
        for (t, v) in w.past {
            past.push((t, self.down(v, pool)?));
        }
        Ok(Window {
            t: w.t,
            u: self.down(w.u, pool)?,
            past,
        })
    }

    /// The tape on the device, its host vectors dropped.
    pub(crate) fn up_tape<T: RealScalar>(
        &self,
        mut tape: Tape<T>,
        pool: &mut Vec<Vector<T>>,
    ) -> Result<Tape<T>> {
        for s in tape.slots.iter_mut() {
            if let Some(h) = s.take() {
                *s = Some(if self.holds(&h) {
                    self.up(&h, pool)?
                } else {
                    h
                });
            }
        }
        Ok(tape)
    }

    /// A copy of the host tape on the device; the tape stays.
    pub(crate) fn up_tape_ref<T: RealScalar>(
        &self,
        tape: &Tape<T>,
        pool: &mut Vec<Vector<T>>,
    ) -> Result<Tape<T>> {
        let mut slots = Vec::with_capacity(tape.slots.len());
        for s in &tape.slots {
            slots.push(match s {
                Some(h) if self.holds(h) => Some(self.up(h, pool)?),
                Some(h) => {
                    let mut v = take(pool, h);
                    v.copy_from(h)?;
                    Some(v)
                }
                None => None,
            });
        }
        Ok(Tape {
            ops: tape.ops.clone(),
            slots,
            inputs: tape.inputs,
            output: tape.output,
            history: tape.history.clone(),
            quadrature: tape.quadrature.clone(),
        })
    }

    /// The window on the device, copied from the host window.
    pub(crate) fn up_window<T: RealScalar>(
        &self,
        w: &Window<T>,
        pool: &mut Vec<Vector<T>>,
    ) -> Result<Window<T>> {
        let mut past = Vec::with_capacity(w.past.len());
        for (t, v) in &w.past {
            past.push((*t, self.up(v, pool)?));
        }
        Ok(Window {
            t: w.t,
            u: self.up(&w.u, pool)?,
            past,
        })
    }

    /// [`Window::after`] for a tape on the host.
    pub(crate) fn window_after<T: RealScalar>(
        &self,
        tape: &Tape<T>,
        t: f64,
        pool: &mut Vec<Vector<T>>,
    ) -> Result<Window<T>> {
        let mut past = Vec::with_capacity(tape.history.len());
        for &(tp, s) in &tape.history {
            past.push((tp, self.up(tape.value(s), pool)?));
        }
        Ok(Window {
            t,
            u: self.up(tape.output(), pool)?,
            past,
        })
    }
}
