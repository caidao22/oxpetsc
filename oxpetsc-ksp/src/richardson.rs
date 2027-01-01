//! Richardson iteration `x += scale B (b - A x)`, tested on the preconditioned residual, as PETSc's.

use crate::ksp::{Context, work};
use crate::{ConvergedReason, SolveInfo};
use oxpetsc_core::{RealScalar, Result, Scalar};
use oxpetsc_vec::{NormType, Vector};

pub(crate) fn solve<T: Scalar>(
    ctx: &mut Context<T>,
    pool: &mut Vec<Vector<T>>,
    scale: f64,
    b: &Vector<T>,
    x: &mut Vector<T>,
) -> Result<SolveInfo> {
    let [r, z] = work(pool, b);
    if ctx.guess_zero {
        r.copy_from(b)?;
    } else {
        ctx.op.apply(x, r)?;
        r.aypx(-T::one(), b)?;
    }
    let mut i = 0;
    loop {
        ctx.precondition(r, z)?;
        let rnorm = z.norm(NormType::Two)?.to_f64();
        ctx.monitor(i, rnorm);
        let reason = ctx
            .test(i, rnorm)
            .or((i >= ctx.max_it).then_some(ConvergedReason::DivergedIts));
        if let Some(reason) = reason {
            return Ok(SolveInfo {
                reason,
                iterations: i,
                residual_norm: rnorm,
            });
        }
        x.axpy(T::from_f64(scale), z)?;
        ctx.op.apply(x, r)?;
        r.aypx(-T::one(), b)?;
        i += 1;
    }
}
