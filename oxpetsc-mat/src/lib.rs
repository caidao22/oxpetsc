//! Operators and sparse matrices.
//!
//! Anything that implements [`Operator`] can be solved with: a [`CsrMat`] or a matrix-free type of
//! the user's. A [`CsrMat`] is assembled from entries with a [`MatBuilder`], which needs no
//! preallocation. An [`FdColoring`] computes a sparse Jacobian by finite differences.

mod csr;
mod csr_mat;
#[cfg(feature = "cuda")]
mod cuda;
mod dense;
mod fd_coloring;
mod gauss_seidel;
mod matching;
mod node_blocks;
mod operator;
mod overlap;
mod product;
mod sum;
mod transpose;

pub use csr::Csr;
pub use csr_mat::{CsrMat, InsertMode, JacobiStep, MatBuilder, SubmatrixMap};
#[cfg(feature = "cuda")]
pub use cuda::{DeviceBlock, DeviceRows};
pub use dense::{DenseLu, DenseMat, DenseMatLu, DenseRows};
pub use fd_coloring::{FdColoring, FdStep, VectorFn};
pub use gauss_seidel::GaussSeidel;
pub use matching::{Matching, weak_diagonal};
pub use node_blocks::NodeBlocks;
pub use operator::Operator;
pub use overlap::Overlap;
pub use product::Product;
pub use sum::Sum;
pub use transpose::Transposer;
