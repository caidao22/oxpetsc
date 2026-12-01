//! Types, constants, and error handling for Rust code that replaces PETSc C functions.
//!
//! The types and constants come from the PETSc headers of `$PETSC_DIR/$PETSC_ARCH` at build time.

#![allow(non_camel_case_types, non_upper_case_globals)]

// Before the modules, so they see the generated macros.
include!(concat!(env!("OUT_DIR"), "/abi.rs"));

pub mod error;
pub mod mem;

/// `PetscBool` is C `bool`, which has the ABI of Rust `bool`.
pub type PetscBool = bool;

pub const PETSC_FALSE: PetscBool = false;
pub const PETSC_TRUE: PetscBool = true;
