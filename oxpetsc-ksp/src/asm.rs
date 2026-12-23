//! Additive Schwarz with overlapping subdomains.

use crate::pc::{LocalPc, Pc};
use oxpetsc_core::{MemSpace, Prefixed, Result, Scalar, bail, ensure, log_event, option_choices};
use oxpetsc_mat::{CsrMat, Overlap};
use oxpetsc_vec::{Layout, Vector};
use std::sync::{Arc, Mutex};

/// Which overlap entries the restriction and the prolongation use (PETSc's `PCASMType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmType {
    /// The whole overlap both ways: the classical additive Schwarz.
    Basic,
    /// The whole overlap on restriction, the owned rows on prolongation (restricted additive
    /// Schwarz).
    Restrict,
    /// The owned rows on restriction, the whole overlap on prolongation.
    Interpolate,
    /// The owned rows both ways.
    None,
}

option_choices!(AsmType {
    "basic" => AsmType::Basic,
    "restrict" => AsmType::Restrict,
    "interpolate" => AsmType::Interpolate,
    "none" => AsmType::None,
});

/// The additive Schwarz settings. Start from [`AsmConfig::default`] and change fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AsmConfig {
    /// Steps of the matrix graph that each process's rows grow by.
    pub overlap: usize,
    /// The restriction and prolongation.
    pub ty: AsmType,
}

impl Default for AsmConfig {
    fn default() -> Self {
        AsmConfig {
            overlap: 1,
            ty: AsmType::Restrict,
        }
    }
}

impl AsmConfig {
    /// Reads the `-pc_asm_*` options, starting from `self`.
    ///
    /// # Errors
    ///
    /// `Options` if an option has an invalid value.
    pub fn read(mut self, opts: &Prefixed) -> Result<AsmConfig> {
        opts.section("Additive Schwarz (ASM)");
        let o = opts.with_prefix("pc_asm_");
        self.overlap = o.read(
            "overlap",
            self.overlap,
            "steps of the matrix graph in the overlap",
        )?;
        self.ty = o.read("type", self.ty, "restriction and prolongation")?;
        Ok(self)
    }
}

/// Additive Schwarz (PETSc's `PCASM`): one subdomain per process, its owned rows grown by
/// [`AsmConfig::overlap`] steps of the matrix graph, solved by a [`LocalPc`]. On one process
/// the subdomain is the whole matrix.
///
/// A new setup with the same patterns fetches only the values of the overlap rows, and the
/// subdomain matrix keeps its pattern, so the local preconditioner keeps its analysis. It runs
/// in host memory.
pub struct Asm<T: Scalar> {
    config: AsmConfig,
    local: Box<dyn LocalPc<T>>,
    overlap: Option<Overlap<T>>,
    layout: Option<Arc<Layout>>,
    // The subdomain's right-hand side and solution.
    work: Mutex<(Vec<T>, Vec<T>)>,
}

impl<T: Scalar> Asm<T> {
    /// Additive Schwarz with `config`, solving each subdomain with `local`.
    pub fn new(config: AsmConfig, local: Box<dyn LocalPc<T>>) -> Self {
        Asm {
            config,
            local,
            overlap: None,
            layout: None,
            work: Mutex::new((Vec::new(), Vec::new())),
        }
    }
}

impl<T: Scalar> Pc<T> for Asm<T> {
    #[track_caller]
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        ensure!(
            pmat.rows().same(pmat.cols()),
            Incompatible,
            "a preconditioner needs a square matrix with equal row and column layouts"
        );
        ensure!(
            pmat.rows().space() == MemSpace::Host,
            Unsupported,
            "additive Schwarz runs in host memory"
        );
        let _e = log_event!("PCSetUp");
        self.layout = None;
        match &mut self.overlap {
            Some(o) => o.update(pmat)?,
            None => self.overlap = Some(Overlap::new(pmat, self.config.overlap)?),
        }
        let o = self.overlap.as_ref().expect("set above");
        let m = o.indices().len();
        pmat.comm().all_ok(self.local.setup(o.matrix()))?;
        let mut work = self.work.lock().expect("an application does not panic");
        work.0.resize(m, T::zero());
        work.1.resize(m, T::zero());
        drop(work);
        self.layout = Some(pmat.rows().clone());
        Ok(())
    }

    #[track_caller]
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let (Some(layout), Some(o)) = (&self.layout, &self.overlap) else {
            bail!(ArgWrong, "the preconditioner is not set up");
        };
        ensure!(
            layout.same(x.layout()) && layout.same(y.layout()),
            Incompatible,
            "the vectors need the layout of the preconditioner matrix"
        );
        let _e = log_event!("PCApply");
        let ty = self.config.ty;
        let restrict = matches!(ty, AsmType::Basic | AsmType::Restrict);
        let interpolate = matches!(ty, AsmType::Basic | AsmType::Interpolate);
        let mut work = self.work.lock().expect("an application does not panic");
        let (rhs, sol) = &mut *work;
        o.restrict(x.cpu()?, rhs, restrict)?;
        self.local.apply(rhs, sol);
        o.prolong(sol, y.cpu_mut()?, interpolate)
    }
}
