//! Time-dependent models: one function, written once over the scalar type. They live in
//! `oxpetsc-kernel`, which also builds for GPUs.

pub use oxpetsc_kernel::{Cost, Model, Params, Part, TerminalOf, Terms};
