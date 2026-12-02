//! Restarted GMRES with left preconditioning, as PETSc's `KSPGMRES` with classical Gram-Schmidt
//! and no refinement.

use crate::ksp::Context;
use crate::{ConvergedReason, SolveInfo};
use oxpetsc_core::{RealScalar, Result, Scalar, log_event};
use oxpetsc_vec::Vector;

const HAPPY_TOL: f64 = 1e-30;
// How far the recurrence residual may be from the computed residual at a restart, relative to
// the residual at the start of the cycle.
const BREAKDOWN_TOL: f64 = 0.1;

/// The state kept across restarts.
struct Gmres<T: Scalar> {
    restart: usize,
    // Krylov basis v_0..v_restart.
    vv: Vec<Vector<T>>,
    // Rotated Hessenberg matrix, column-major with columns of length restart + 1.
    hh: Vec<T>,
    // Rotated right-hand side of the least-squares problem.
    grs: Vec<T>,
    cc: Vec<T>,
    ss: Vec<T>,
    temp: Vector<T>,
    its: usize,
    // The last residual norm, `None` before the first cycle.
    rnorm: Option<f64>,
    // The residual norm at the start of the cycle.
    rnorm0: f64,
}

impl<T: Scalar> Gmres<T> {
    fn h(&mut self, row: usize, col: usize) -> &mut T {
        &mut self.hh[col * (self.restart + 1) + row]
    }

    /// Applies the previous rotations to column `it` and computes a new rotation. Returns the new
    /// residual norm, or `None` for a zero rotation.
    fn update_hessenberg(&mut self, it: usize, happy: bool) -> Option<f64> {
        for j in 0..it {
            let (c, s) = (self.cc[j], self.ss[j]);
            let t = *self.h(j, it);
            let t1 = *self.h(j + 1, it);
            *self.h(j, it) = c.conj() * t + s * t1;
            *self.h(j + 1, it) = c * t1 - s * t;
        }
        if happy {
            return Some(0.0);
        }
        let h0 = *self.h(it, it);
        let h1 = *self.h(it + 1, it);
        let tt = (h0.abs_sqr() + h1.abs_sqr()).sqrt();
        if tt == <T::Real as Scalar>::zero() {
            return None;
        }
        let tt = T::from_real(tt);
        let (c, s) = (h0 / tt, h1 / tt);
        self.cc[it] = c;
        self.ss[it] = s;
        self.grs[it + 1] = -(s * self.grs[it]);
        self.grs[it] = c.conj() * self.grs[it];
        *self.h(it, it) = c.conj() * h0 + s * h1;
        Some(self.grs[it + 1].abs().to_f64())
    }

    /// Adds the least-squares solution in the first `n` basis vectors to `x`.
    fn build_solution(&mut self, n: usize, x: &mut Vector<T>) -> Result<Option<ConvergedReason>> {
        if n == 0 {
            return Ok(None);
        }
        let mut nrs = vec![T::zero(); n];
        for k in (0..n).rev() {
            let mut t = self.grs[k];
            for (j, &y) in nrs.iter().enumerate().skip(k + 1) {
                t -= *self.h(k, j) * y;
            }
            let d = *self.h(k, k);
            if d == T::zero() {
                return Ok(Some(ConvergedReason::DivergedBreakdown));
            }
            nrs[k] = t / d;
        }
        self.temp.set(T::zero());
        let basis: Vec<&Vector<T>> = self.vv[..n].iter().collect();
        self.temp.maxpy(&nrs, &basis)?;
        x.axpy(T::one(), &self.temp)?;
        Ok(None)
    }

    /// One cycle of at most `restart` iterations, starting from the preconditioned residual in
    /// `vv[0]`. Returns the reason the solve stops, if it does, and the number of iterations.
    fn cycle(
        &mut self,
        ctx: &mut Context<T>,
        x: &mut Vector<T>,
    ) -> Result<(Option<ConvergedReason>, usize)> {
        let mut res = self.vv[0].normalize()?.to_f64();
        if let Some(prev) = self.rnorm {
            if prev > 0.0 && (res - prev).abs() > BREAKDOWN_TOL * self.rnorm0 {
                return Ok((Some(ConvergedReason::DivergedBreakdown), 0));
            }
        }
        self.grs[0] = T::from_f64(res);
        self.rnorm0 = res;
        self.rnorm = Some(res);
        ctx.monitor(self.its, res);
        if res == 0.0 {
            return Ok((Some(ConvergedReason::ConvergedAtol), 0));
        }
        let mut reason = ctx.test(self.its, res);
        let mut it = 0;
        while reason.is_none() && it < self.restart && self.its < ctx.max_it {
            if it > 0 {
                ctx.monitor(self.its, res);
            }
            if self.vv.len() < it + 2 {
                self.vv.push(self.temp.duplicate());
            }
            let (head, tail) = self.vv.split_at_mut(it + 1);
            ctx.apply_ba(&head[it], &mut tail[0], &mut self.temp)?;
            let h = {
                let _e = log_event!("KSPGMRESOrthog");
                let basis: Vec<&Vector<T>> = head.iter().collect();
                let h = tail[0].mdot(&basis)?;
                let minus: Vec<T> = h.iter().map(|&v| -v).collect();
                tail[0].maxpy(&minus, &basis)?;
                h
            };
            for (j, v) in h.into_iter().enumerate() {
                *self.h(j, it) = v;
            }
            let tt = self.vv[it + 1].normalize()?;
            *self.h(it + 1, it) = T::from_real(tt);
            let tt = tt.to_f64();
            let happy = tt
                < (T::from_f64(tt) / self.grs[it])
                    .abs()
                    .to_f64()
                    .min(HAPPY_TOL);
            let updated = self.update_hessenberg(it, happy);
            it += 1;
            self.its += 1;
            let Some(r) = updated else {
                reason = Some(ConvergedReason::DivergedNull);
                break;
            };
            res = r;
            self.rnorm = Some(res);
            reason = ctx.test(self.its, res);
            if happy && reason.is_none() {
                reason = Some(ConvergedReason::DivergedBreakdown);
                break;
            }
        }
        if let Some(r) = self.build_solution(it, x)? {
            reason = Some(r);
        }
        if reason.is_none() && self.its >= ctx.max_it {
            reason = Some(ConvergedReason::DivergedIts);
        }
        if it > 0 && reason.is_some() {
            ctx.monitor(self.its, res);
        }
        Ok((reason, it))
    }
}

pub(crate) fn solve<T: Scalar>(
    ctx: &mut Context<T>,
    pool: &mut Vec<Vector<T>>,
    restart: usize,
    b: &Vector<T>,
    x: &mut Vector<T>,
) -> Result<SolveInfo> {
    // The pool holds temp, t, and the Krylov basis, which grows as needed.
    let mut vv = std::mem::take(pool);
    while vv.len() < 3 {
        vv.push(b.duplicate());
    }
    let mut t = vv.remove(1);
    let temp = vv.remove(0);
    let mut g = Gmres {
        restart,
        vv,
        hh: vec![T::zero(); (restart + 1) * restart],
        grs: vec![T::zero(); restart + 1],
        cc: vec![T::zero(); restart],
        ss: vec![T::zero(); restart],
        temp,
        its: 0,
        rnorm: None,
        rnorm0: 0.0,
    };
    let result = iterate(ctx, &mut g, &mut t, b, x);
    *pool = [g.temp, t].into_iter().chain(g.vv).collect();
    result
}

fn iterate<T: Scalar>(
    ctx: &mut Context<T>,
    g: &mut Gmres<T>,
    t: &mut Vector<T>,
    b: &Vector<T>,
    x: &mut Vector<T>,
) -> Result<SolveInfo> {
    let mut guess_zero = ctx.guess_zero;
    let mut total = 0;
    loop {
        if guess_zero {
            ctx.pc.apply(b, &mut g.vv[0])?;
        } else {
            ctx.op.apply(x, &mut g.temp)?;
            t.waxpy(-T::one(), &g.temp, b)?;
            ctx.pc.apply(t, &mut g.vv[0])?;
        }
        let (reason, its) = g.cycle(ctx, x)?;
        total += its;
        let reason = match reason {
            None if total >= ctx.max_it => Some(ConvergedReason::DivergedIts),
            r => r,
        };
        if let Some(reason) = reason {
            return Ok(SolveInfo {
                reason,
                iterations: g.its,
                residual_norm: g.rnorm.unwrap_or(0.0),
            });
        }
        guess_zero = false;
    }
}
