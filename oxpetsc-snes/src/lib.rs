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
mod trust;

pub use forcing::EisenstatWalker;
pub use linesearch::LineSearchType;
pub use problem::{JacobianMethod, NonlinearProblem};
pub use snes::{JacobianSource, Snes, SnesConvergedReason, SnesInfo, SnesType};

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
            "Trust region (SNESNEWTONTR)",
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

    /// The trust region takes short steps from a small radius, grows when steps are cut and
    /// good, and reaches the root.
    #[test]
    fn trust_region_solves_and_grows() {
        use oxpetsc_core::{Comm, Result};
        use oxpetsc_mat::{CsrMat, MatBuilder};
        use oxpetsc_vec::{Layout, Vector};
        use std::sync::Arc;

        struct Squares(CsrMat<f64>);
        impl crate::NonlinearProblem<f64> for Squares {
            fn layout(&self) -> &Arc<Layout> {
                self.0.rows()
            }
            fn residual(&self, x: &Vector<f64>, f: &mut Vector<f64>) -> Result<()> {
                for (fi, xi) in f.as_mut_slice().iter_mut().zip(x.as_slice()) {
                    *fi = xi * xi - 2.0;
                }
                Ok(())
            }
            fn matrix(&self) -> Option<&CsrMat<f64>> {
                Some(&self.0)
            }
            fn jacobian(&mut self, x: &Vector<f64>) -> Result<()> {
                let d = x.as_slice().iter().map(|xi| 2.0 * xi).collect();
                self.0.set_diagonal(&Vector::from_vec(x.layout(), d)?)
            }
        }
        let comm = Comm::serial();
        let layout = Layout::from_global(&comm, 3).unwrap();
        let run = |args: &[&str]| {
            let mut j = MatBuilder::square(&layout);
            for i in 0..3 {
                j.insert(i, i, 0.0).unwrap();
            }
            let mut x = Vector::new(&layout);
            x.set(10.0);
            let options = oxpetsc_core::Options::new();
            options.parse_args(args);
            let mut snes = crate::Snes::new(&comm);
            snes.set_from_options(&options).unwrap();
            let info = snes
                .solve(&mut Squares(j.assemble().unwrap()), &mut x)
                .unwrap();
            (info, x.as_slice()[0])
        };
        let (plain, _) = run(&[]);
        let (tr, root) = run(&["-snes_type", "newtontr", "-snes_tr_delta0", "0.5"]);
        assert!(tr.reason.converged());
        assert!((root - 2.0_f64.sqrt()).abs() < 1e-5);
        assert!(tr.iterations > plain.iterations);
        // A radius far below the steps needs many more iterations.
        let (slow, _) = run(&["-snes_type", "newtontr", "-snes_tr_delta0", "0.001"]);
        assert!(slow.reason.converged());
    }
}
