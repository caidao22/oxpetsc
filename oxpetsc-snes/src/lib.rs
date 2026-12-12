//! Nonlinear solvers.
//!
//! A [`Snes`] solves `F(x) = 0` with Newton's method and a line search. A function given point by
//! point on a grid is written once over the scalar type, and [`Snes::solve_grid`] derives its
//! Jacobian: exactly by automatic differentiation, by finite differences with a coloring, or as
//! matrix-free products (`-snes_jacobian`). [`Snes::solve`] is the lower-level entry for other
//! functions: the Jacobian comes from the caller, from finite differences with a coloring
//! ([`FdColoring`](oxpetsc_mat::FdColoring)), or the solver is matrix-free with products by finite
//! differences ([`Jacobian::MatrixFree`]) or from a function ([`Jacobian::Product`]).
//!
#![doc = include_str!("../options.md")]

mod linesearch;
mod mffd;
mod snes;

pub use linesearch::LineSearchType;
pub use snes::{
    Jacobian, JacobianFn, JacobianSource, ProductFn, Snes, SnesConvergedReason, SnesInfo,
};

#[cfg(test)]
mod tests {
    /// The options table in the crate documentation matches the options the objects read. Run
    /// with `OXPETSC_BLESS=1` to rewrite it.
    #[test]
    fn options_table_is_current() {
        let options = oxpetsc_core::Options::new();
        let mut snes = crate::Snes::<f64>::new(&oxpetsc_core::Comm::serial());
        snes.set_from_options(&options).unwrap();
        let table = options.table(&[
            "Nonlinear solver (SNES)",
            "Line search (SNESLineSearch)",
            "Finite-difference Jacobian (MatFDColoring)",
        ]);
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/options.md");
        if std::env::var_os("OXPETSC_BLESS").is_some() {
            std::fs::write(path, &table).unwrap();
        }
        let current = std::fs::read_to_string(path).unwrap_or_default();
        assert!(
            current == table,
            "options.md is out of date; run with OXPETSC_BLESS=1"
        );
    }
}
