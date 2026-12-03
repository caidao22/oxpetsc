//! The operator trait.

use oxpetsc_core::{Result, Scalar};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

/// A linear operator `y = A x`. Implement it for matrix-free operators (PETSc's `MatShell`).
pub trait Operator<T: Scalar>: Send + Sync {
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
}
