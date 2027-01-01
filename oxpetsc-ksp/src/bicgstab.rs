//! BiCGStab with left preconditioning, as PETSc's `KSPBCGS`.

use crate::cg::norm_and_dot;
use crate::ksp::{Context, work};
use crate::{ConvergedReason, SolveInfo};
use oxpetsc_core::{Result, Scalar};
use oxpetsc_vec::Vector;

pub(crate) fn solve<T: Scalar>(
    ctx: &mut Context<T>,
    pool: &mut Vec<Vector<T>>,
    b: &Vector<T>,
    x: &mut Vector<T>,
) -> Result<SolveInfo> {
    let [r, rp, v, t, s, p] = work(pool, b);
    // r = B (b - A x)
    if ctx.guess_zero {
        t.copy_from(b)?;
    } else {
        ctx.op.apply(x, t)?;
        t.aypx(-T::one(), b)?;
    }
    ctx.precondition(t, r)?;
    // The norm and (r, rp) come from one reduction; rp is r's copy, so at the start they agree.
    rp.copy_from(r)?;
    let (mut dp, mut rho) = norm_and_dot(r, rp)?;
    ctx.monitor(0, dp);
    let done = |reason, iterations, residual_norm| {
        Ok(SolveInfo {
            reason,
            iterations,
            residual_norm,
        })
    };
    if let Some(reason) = ctx.test(0, dp) {
        return done(reason, 0, dp);
    }
    let mut rho_old = T::one();
    let mut alpha = T::one();
    let mut omega_old = T::one();
    p.set(T::zero());
    v.set(T::zero());
    let mut i = 0;
    while i < ctx.max_it {
        let rho_now = rho;
        let beta = (rho / rho_old) * (alpha / omega_old);
        // p = r - omega_old * beta * v + beta * p
        p.axpbypcz(T::one(), -omega_old * beta, beta, r, v)?;
        ctx.apply_ba(p, v, t)?;
        let d1 = v.dot(rp)?;
        if d1 == T::zero() {
            return done(ConvergedReason::DivergedBreakdown, i, dp);
        }
        alpha = rho / d1;
        s.waxpy(-alpha, v, r)?;
        // t = B A s, with r as workspace: r is rebuilt below.
        ctx.apply_ba(s, t, r)?;
        // (s, t) and (t, t) together.
        let (tnorm, ts) = norm_and_dot(t, s)?;
        let d2 = tnorm * tnorm;
        if d2 == 0.0 {
            if s.dot(s)? != T::zero() {
                return done(ConvergedReason::DivergedBreakdown, i, dp);
            }
            x.axpy(alpha, p)?;
            ctx.monitor(i + 1, 0.0);
            return done(ConvergedReason::ConvergedRtol, i + 1, 0.0);
        }
        let omega = Scalar::conj(ts) / T::from_f64(d2);
        x.axpbypcz(alpha, omega, T::one(), p, s)?;
        r.waxpy(-omega, t, s)?;
        (dp, rho) = norm_and_dot(r, rp)?;
        rho_old = rho_now;
        omega_old = omega;
        ctx.monitor(i + 1, dp);
        if let Some(reason) = ctx.test(i + 1, dp) {
            return done(reason, i + 1, dp);
        }
        if rho == T::zero() {
            return done(ConvergedReason::DivergedBreakdown, i + 1, dp);
        }
        i += 1;
    }
    done(ConvergedReason::DivergedIts, i, dp)
}
