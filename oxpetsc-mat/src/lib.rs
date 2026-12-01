//! Operators and sparse matrices.
//!
//! Anything that implements [`Operator`] can be solved with: a [`CsrMat`] or a matrix-free type of
//! the user's. A [`CsrMat`] is assembled from entries with a [`MatBuilder`], which needs no
//! preallocation.

mod csr;
mod csr_mat;
mod operator;

pub use csr::Csr;
pub use csr_mat::{CsrMat, InsertMode, MatBuilder};
pub use operator::Operator;
