//! oxpetsc: scalable solvers for partial differential equations, written in Rust.
//!
//! This crate re-exports the oxpetsc crates. The design is in `docs/design.md` in the repository.

pub use oxpetsc_core::*;
pub use oxpetsc_dm::*;
pub use oxpetsc_fe::*;
pub use oxpetsc_fv::*;
pub use oxpetsc_ksp::*;
pub use oxpetsc_mat::*;
pub use oxpetsc_snes::*;
pub use oxpetsc_ts::*;
/// CUDA devices, device arrays, and kernel launches.
#[cfg(feature = "cuda")]
pub use oxpetsc_vec::cuda;
pub use oxpetsc_vec::*;
