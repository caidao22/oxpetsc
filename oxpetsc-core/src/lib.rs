//! Foundation of oxpetsc: communicators, the options database, errors, and performance logging.
//!
//! A program starts with [`Env::init`]. It initializes MPI when the `mpi` feature is on, reads
//! options from the `OXPETSC_OPTIONS` environment variable and the command line, and gives access
//! to the communicators.
//!
//! ```
//! use oxpetsc_core::{Comm, ReduceOp};
//!
//! let comm = Comm::serial();
//! assert_eq!(comm.all_reduce(3.0, ReduceOp::Sum).unwrap(), 3.0);
//! ```

pub mod cfmt;
pub mod comm;
#[cfg(feature = "cuda")]
pub mod cuda;
mod device;
mod dual;
pub mod env;
pub mod error;
pub mod log;
pub mod options;
pub mod scalar;

#[cfg(feature = "mpi")]
#[doc(hidden)]
pub use mpi_sys;

pub use comm::{Comm, CommData, DataKind, Exchange, RawExchange, ReduceOp};
pub use device::{Device, GpuAwareMpi, MatMultKernel, MemSpace};
pub use dual::Dual;
pub use env::{Env, EnvBuilder, ThreadLevel};
pub use error::{Error, ErrorKind, Result, ResultExt};
pub use num_complex::Complex;
pub use options::{FromOption, Options, Prefixed};
pub use scalar::{GlobalIndex, LocalIndex, RealScalar, Scalar};
