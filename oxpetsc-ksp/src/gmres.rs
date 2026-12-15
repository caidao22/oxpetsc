//! Restarted GMRES, as PETSc's `KSPGMRES` with left preconditioning, and flexible GMRES, as
//! `KSPFGMRES` with right preconditioning. Both use classical Gram-Schmidt without refinement.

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
    // Flexible GMRES: right preconditioning, which may change from one iteration to the next.
    flexible: bool,
    // Krylov basis v_0..v_restart.
    vv: Vec<Vector<T>>,
    // Flexible GMRES only: the preconditioned basis z_i = B v_i.
    zz: Vec<Vector<T>>,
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
    // The Hessenberg matrix before rotations, as `hh`, if kept for eigenvalue estimates.
    origin: Option<Vec<T>>,
    // The iterations of the last cycle.
    last: usize,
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
                // PETSc's FGMRES drops a last direction with a zero diagonal.
                if self.flexible && k == n - 1 {
                    continue;
                }
                return Ok(Some(ConvergedReason::DivergedBreakdown));
            }
            nrs[k] = t / d;
        }
        self.temp.set(T::zero());
        let basis = if self.flexible { &self.zz } else { &self.vv };
        let basis: Vec<&Vector<T>> = basis[..n].iter().collect();
        self.temp.maxpy(&nrs, &basis)?;
        x.axpy(T::one(), &self.temp)?;
        Ok(None)
    }

    /// One cycle of at most `restart` iterations, starting from the residual in `vv[0]`,
    /// preconditioned unless flexible. Returns the reason the solve stops, if it does, and the number of iterations.
    fn cycle(
        &mut self,
        ctx: &mut Context<T>,
        x: &mut Vector<T>,
    ) -> Result<(Option<ConvergedReason>, usize)> {
        let mut res = self.vv[0].normalize()?.to_f64();
        if let Some(prev) = self.rnorm.filter(|_| !self.flexible) {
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
            if self.flexible {
                if self.zz.len() < it + 1 {
                    self.zz.push(self.temp.duplicate());
                }
                ctx.pc.apply(&head[it], &mut self.zz[it])?;
                ctx.op.apply(&self.zz[it], &mut tail[0])?;
            } else {
                ctx.apply_ba(&head[it], &mut tail[0], &mut self.temp)?;
            }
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
            if let Some(origin) = &mut self.origin {
                let n = self.restart + 1;
                origin[it * n..it * n + it + 2].copy_from_slice(&self.hh[it * n..it * n + it + 2]);
            }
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
        self.last = it;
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

/// Solves with GMRES, or flexible GMRES if `flexible`.
pub(crate) fn solve<T: Scalar>(
    ctx: &mut Context<T>,
    pool: &mut Vec<Vector<T>>,
    restart: usize,
    flexible: bool,
    b: &Vector<T>,
    x: &mut Vector<T>,
) -> Result<SolveInfo> {
    Ok(run(ctx, pool, restart, flexible, false, b, x)?.0)
}

/// Solves with GMRES and returns the Hessenberg matrix of the last cycle before rotations, `n`
/// by `n` for its `n` iterations, column-major, whose eigenvalues estimate those of the
/// preconditioned operator (PETSc's `KSPComputeEigenvalues()`).
pub(crate) fn solve_hessenberg<T: Scalar>(
    ctx: &mut Context<T>,
    pool: &mut Vec<Vector<T>>,
    restart: usize,
    b: &Vector<T>,
    x: &mut Vector<T>,
) -> Result<(SolveInfo, usize, Vec<T>)> {
    let (info, h) = run(ctx, pool, restart, false, true, b, x)?;
    Ok((info, h.0, h.1))
}

#[allow(clippy::type_complexity)]
fn run<T: Scalar>(
    ctx: &mut Context<T>,
    pool: &mut Vec<Vector<T>>,
    restart: usize,
    flexible: bool,
    keep: bool,
    b: &Vector<T>,
    x: &mut Vector<T>,
) -> Result<(SolveInfo, (usize, Vec<T>))> {
    // The pool holds temp, t, and the Krylov bases, which grow as needed. Flexible GMRES takes
    // every second vector for its preconditioned basis.
    let mut vv = std::mem::take(pool);
    while vv.len() < 3 {
        vv.push(b.duplicate());
    }
    let mut t = vv.remove(1);
    let temp = vv.remove(0);
    let mut zz = Vec::new();
    if flexible {
        let (even, odd): (Vec<_>, Vec<_>) =
            vv.into_iter().enumerate().partition(|(i, _)| i % 2 == 0);
        vv = even.into_iter().map(|(_, v)| v).collect();
        zz = odd.into_iter().map(|(_, v)| v).collect();
    }
    let mut g = Gmres {
        restart,
        flexible,
        vv,
        zz,
        hh: vec![T::zero(); (restart + 1) * restart],
        grs: vec![T::zero(); restart + 1],
        cc: vec![T::zero(); restart],
        ss: vec![T::zero(); restart],
        temp,
        its: 0,
        rnorm: None,
        rnorm0: 0.0,
        origin: keep.then(|| vec![T::zero(); (restart + 1) * restart]),
        last: 0,
    };
    let result = iterate(ctx, &mut g, &mut t, b, x);
    let n = g.last;
    let hessenberg = g.origin.take().map_or_else(Vec::new, |o| {
        let mut h = Vec::with_capacity(n * n);
        for j in 0..n {
            h.extend_from_slice(&o[j * (restart + 1)..j * (restart + 1) + n]);
        }
        h
    });
    *pool = vec![g.temp, t];
    let mut zz = g.zz.into_iter();
    for v in g.vv {
        pool.push(v);
        pool.extend(zz.next());
    }
    pool.extend(zz);
    Ok((result?, (n, hessenberg)))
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
        match (guess_zero, g.flexible) {
            (true, false) => ctx.precondition(b, &mut g.vv[0])?,
            (true, true) => g.vv[0].copy_from(b)?,
            (false, false) => {
                ctx.op.apply(x, &mut g.temp)?;
                t.waxpy(-T::one(), &g.temp, b)?;
                ctx.precondition(t, &mut g.vv[0])?;
            }
            (false, true) => {
                ctx.op.apply(x, &mut g.temp)?;
                g.vv[0].waxpy(-T::one(), &g.temp, b)?;
            }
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
