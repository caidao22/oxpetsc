//! Preconditioned conjugate gradients, as PETSc's `KSPCG` with the preconditioned norm.

use crate::ksp::{Context, re};
use crate::{ConvergedReason, SolveInfo};
use oxpetsc_core::{RealScalar, Result, Scalar};
use oxpetsc_vec::{NormType, Vector};

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

pub(crate) fn solve<T: Scalar>(
    ctx: &mut Context<T>,
    b: &Vector<T>,
    x: &mut Vector<T>,
) -> Result<SolveInfo> {
    let mut r = b.duplicate();
    if ctx.guess_zero {
        r.copy_from(b)?;
    } else {
        ctx.op.apply(x, &mut r)?;
        r.aypx(-T::one(), b)?;
    }
    let mut z = b.duplicate();
    let mut p = b.duplicate();
    let mut w = b.duplicate();
    ctx.pc.apply(&r, &mut z)?;
    let mut dp = z.norm(NormType::Two)?.to_f64();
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
    let mut beta = z.dot(&r)?;
    let mut beta_old = T::one();
    let mut dpi = T::zero();
    let mut i = 0;
    while i < ctx.max_it {
        if beta == T::zero() {
            return done(ConvergedReason::ConvergedAtol, i, dp);
        }
        if !T::IS_COMPLEX && i > 0 && re(beta) * re(beta_old) < 0.0 {
            return done(ConvergedReason::DivergedIndefinitePc, i, dp);
        }
        if i == 0 {
            p.copy_from(&z)?;
        } else {
            p.aypx(beta / beta_old, &z)?;
        }
        let dpi_old = dpi;
        ctx.op.apply(&p, &mut w)?;
        dpi = p.dot(&w)?;
        beta_old = beta;
        let mut reason = None;
        let a = if dpi == T::zero() || (i > 0 && sign(re(dpi)) * sign(re(dpi_old)) < 0.0) {
            reason = Some(ConvergedReason::DivergedIndefiniteMat);
            T::zero()
        } else {
            beta / dpi
        };
        x.axpy(a, &p)?;
        r.axpy(-a, &w)?;
        ctx.pc.apply(&r, &mut z)?;
        dp = z.norm(NormType::Two)?.to_f64();
        ctx.monitor(i + 1, dp);
        if let Some(reason) = reason.or_else(|| ctx.test(i + 1, dp)) {
            return done(reason, i + 1, dp);
        }
        beta = z.dot(&r)?;
        i += 1;
    }
    done(ConvergedReason::DivergedIts, i, dp)
}
