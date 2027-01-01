//! MINRES (Paige and Saunders) for symmetric, possibly indefinite matrices with a symmetric
//! positive definite preconditioner. The residual norm is the preconditioned one.

use crate::ksp::{Context, re, work};
use crate::{ConvergedReason, SolveInfo};
use oxpetsc_core::{Result, Scalar};
use oxpetsc_vec::Vector;

pub(crate) fn solve<T: Scalar>(
    ctx: &mut Context<T>,
    pool: &mut Vec<Vector<T>>,
    b: &Vector<T>,
    x: &mut Vector<T>,
) -> Result<SolveInfo> {
    let [a, c, y, v, d, e, f] = work(pool, b);
    // Rotated by swapping the references.
    let (mut r1, mut r2, mut w, mut w1, mut w2) = (a, c, d, e, f);
    let t = T::from_f64;
    let done = |reason, iterations, residual_norm| {
        Ok(SolveInfo {
            reason,
            iterations,
            residual_norm,
        })
    };
    if ctx.guess_zero {
        r2.copy_from(b)?;
    } else {
        ctx.op.apply(x, r2)?;
        r2.aypx(-T::one(), b)?;
    }
    r1.copy_from(r2)?;
    ctx.precondition(r2, y)?;
    let beta1 = re(r2.dot(y)?);
    if beta1 < 0.0 {
        return done(ConvergedReason::DivergedIndefinitePc, 0, 0.0);
    }
    let mut beta = beta1.sqrt();
    let mut phibar = beta;
    ctx.monitor(0, phibar);
    if let Some(reason) = ctx.test(0, phibar) {
        return done(reason, 0, phibar);
    }
    let (mut oldb, mut dbar, mut epsln, mut cs, mut sn) = (0.0f64, 0.0f64, 0.0f64, -1.0f64, 0.0f64);
    w.set(T::zero());
    w2.set(T::zero());
    for i in 1..=ctx.max_it {
        // Lanczos step: v = y / beta, y = A v - (beta / oldb) r1 - (alpha / beta) r2.
        v.copy_from(y)?;
        v.scale(t(1.0 / beta));
        ctx.op.apply(v, y)?;
        if i > 1 {
            y.axpy(t(-beta / oldb), &*r1)?;
        }
        let alpha = re(v.dot(y)?);
        y.axpy(t(-alpha / beta), &*r2)?;
        std::mem::swap(&mut r1, &mut r2);
        r2.copy_from(y)?;
        ctx.precondition(r2, y)?;
        oldb = beta;
        let betan = re(r2.dot(y)?);
        if betan < 0.0 {
            return done(ConvergedReason::DivergedIndefinitePc, i - 1, phibar);
        }
        beta = betan.sqrt();
        // The previous rotation, then the new one.
        let oldeps = epsln;
        let delta = cs * dbar + sn * alpha;
        let gbar = sn * dbar - cs * alpha;
        epsln = sn * beta;
        dbar = -cs * beta;
        let gamma = gbar.hypot(beta);
        if gamma == 0.0 {
            return done(ConvergedReason::DivergedBreakdown, i - 1, phibar);
        }
        cs = gbar / gamma;
        sn = beta / gamma;
        let phi = cs * phibar;
        phibar *= sn;
        // w = (v - oldeps w1 - delta w2) / gamma, with w1 the older direction.
        std::mem::swap(&mut w1, &mut w2);
        std::mem::swap(&mut w2, &mut w);
        w.axpbypcz(t(-oldeps / gamma), t(-delta / gamma), T::zero(), &*w1, &*w2)?;
        w.axpy(t(1.0 / gamma), v)?;
        x.axpy(t(phi), &*w)?;
        ctx.monitor(i, phibar);
        if let Some(reason) = ctx.test(i, phibar) {
            return done(reason, i, phibar);
        }
        if beta == 0.0 {
            return done(ConvergedReason::DivergedBreakdown, i, phibar);
        }
    }
    done(ConvergedReason::DivergedIts, ctx.max_it, phibar)
}
