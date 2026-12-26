//! Nonlinear solvers.
//!
//! A [`Snes`] solves `F(x) = 0` with Newton's method and a line search. [`Snes::solve`] takes a
//! [`NonlinearProblem`]: the residual and the derivatives it offers, a Jacobian matrix, a
//! coloring for finite differences, or Jacobian-vector products, among which `-snes_jacobian`
//! chooses. Discretizations bind their models to the trait; on a grid, `GridResidual` of
//! oxpetsc-dm derives every derivative of a function given point by point by automatic
//! differentiation. Without a matrix the solver is matrix-free, with products by finite
//! differences of the residual.
//!
#![doc = include_str!("../options.md")]

mod forcing;
mod linesearch;
mod mffd;
mod problem;
mod snes;

pub use forcing::EisenstatWalker;
pub use linesearch::LineSearchType;
pub use problem::{JacobianMethod, NonlinearProblem};
pub use snes::{JacobianSource, Snes, SnesConvergedReason, SnesInfo};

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
