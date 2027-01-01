//! Symmetric SOR as a preconditioner (`-pc_type sor`).

use crate::Pc;
use oxpetsc_core::{Result, Scalar, ensure, log_event};
use oxpetsc_mat::{CsrMat, GaussSeidel};
use oxpetsc_vec::Vector;

/// Symmetric Gauss-Seidel sweeps on each process's diagonal block, from a zero guess (PETSc's
/// `PCSOR` with local symmetric sweeps and relaxation 1). `sweeps` sweeps per application
/// (`-pc_sor_its`). In CUDA memory the sweeps are multicolor, so iteration counts differ
/// from the host's ([`GaussSeidel`]).
#[derive(Debug)]
pub struct Sor<T: Scalar> {
    sweeps: usize,
    state: Option<(CsrMat<T>, GaussSeidel<T>)>,
}

impl<T: Scalar> Sor<T> {
    /// Preconditioner with `sweeps` symmetric sweeps per application.
    pub fn new(sweeps: usize) -> Self {
        Sor {
            sweeps,
            state: None,
        }
    }
}

impl<T: Scalar> Pc<T> for Sor<T> {
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        ensure!(
            pmat.rows().same(pmat.cols()),
            Incompatible,
            "a preconditioner needs a square matrix with equal row and column layouts"
        );
        let _e = log_event!("PCSetUp");
        // A clone has its own identifier, and the sweeps check theirs.
        let a = pmat.clone();
        let g = match self.state.take() {
            Some((_, mut g)) => {
                g.update(&a)?;
                g
            }
            None => GaussSeidel::new(&a)?,
        };
        self.state = Some((a, g));
        Ok(())
    }

    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let _e = log_event!("PCApply");
        let Some((a, g)) = &self.state else {
            oxpetsc_core::bail!(ArgWrong, "the preconditioner is not set up");
        };
        g.sweep(a, x, y, true, self.sweeps)
    }
}
