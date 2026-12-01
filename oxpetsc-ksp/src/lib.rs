//! Krylov solvers and preconditioners.
//!
//! A [`Ksp`] solves `A x = b` with CG or GMRES, preconditioned by a [`Pc`]. The preconditioner
//! is built from a [`CsrMat`](oxpetsc_mat::CsrMat) and rebuilt only when that matrix changes.

mod cg;
mod gmres;
mod ksp;
mod pc;

pub use ksp::{ConvergedReason, Ksp, KspType, SolveInfo};
pub use pc::{BlockPc, Ilu0, Jacobi, LocalPc, Pc, PcNone, PcType, Precision, SinglePrecision};
