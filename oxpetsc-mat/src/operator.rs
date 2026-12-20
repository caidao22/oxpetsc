//! The operator trait.

use crate::CsrMat;
use oxpetsc_core::{Result, Scalar};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

/// A linear operator `y = A x`. Implement it for matrix-free operators (PETSc's `MatShell`).
///
/// The trait does not require `Send` or `Sync`, so an operator can wrap a closure that is neither.
/// Code that shares operators between threads asks for `Operator<T> + Sync`.
pub trait Operator<T: Scalar> {
    /// The layout of `y`.
    fn rows(&self) -> &Arc<Layout>;
    /// The layout of `x`.
    fn cols(&self) -> &Arc<Layout>;
    /// Computes `y = A x`. Collective.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` or `y` does not have the operator's layouts. Implementations may
    /// return other kinds for their own failures.
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()>;
    /// The operator as an assembled matrix, if it is one. Preconditioners that use the operator's
    /// entries ask for it.
    fn as_csr(&self) -> Option<&CsrMat<T>> {
        None
    }
}
