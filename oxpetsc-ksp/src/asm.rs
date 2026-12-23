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
/// subdomain matrix keeps its pattern, so the local preconditioner keeps its analysis. With
/// vectors in CUDA memory, the restriction, the local solve
/// ([`LocalPc::setup_device`]), and the prolongation run on the device.
pub struct Asm<T: Scalar> {
    config: AsmConfig,
    local: Box<dyn LocalPc<T>>,
    overlap: Option<Overlap<T>>,
    layout: Option<Arc<Layout>>,
    // The subdomain's right-hand side and solution, in host memory or in CUDA memory.
    work: Mutex<(Vec<T>, Vec<T>)>,
    #[cfg(feature = "cuda")]
    device_work: Mutex<Option<(Vector<T>, Vector<T>)>>,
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
            #[cfg(feature = "cuda")]
            device_work: Mutex::new(None),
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
        let _e = log_event!("PCSetUp");
        self.layout = None;
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        let device = pmat.rows().space() == MemSpace::Cuda;
        match &mut self.overlap {
            #[cfg(feature = "cuda")]
            Some(o) if device => o.update_device(pmat)?,
            Some(o) => o.update(pmat)?,
            None => self.overlap = Some(Overlap::new(pmat, self.config.overlap)?),
        }
        #[cfg(feature = "cuda")]
        if device {
            // The subdomain matrix stays in CUDA memory, so the local solver sets up there.
            let o = self.overlap.as_mut().expect("set above");
            let sub = o.device_matrix(pmat.comm())?;
            let layout = sub.rows();
            let work = self
                .device_work
                .get_mut()
                .unwrap_or_else(|e| e.into_inner());
            if work.as_ref().is_none_or(|(v, _)| !v.layout().same(layout)) {
                *work = Some((Vector::new(layout), Vector::new(layout)));
            }
            pmat.comm().all_ok(self.local.setup_device_block(sub))?;
            self.layout = Some(pmat.rows().clone());
            return Ok(());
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
        if layout.space() == MemSpace::Cuda {
            #[cfg(feature = "cuda")]
            {
                let mut device = self.device_work.lock().unwrap_or_else(|e| e.into_inner());
                let Some((rhs, sol)) = &mut *device else {
                    bail!(ArgWrong, "the preconditioner is not set up for CUDA memory");
                };
                o.restrict_device(x, rhs, restrict)?;
                self.local.apply_vectors(rhs, sol)?;
                return o.prolong_device(sol, y, interpolate);
            }
            #[cfg(not(feature = "cuda"))]
            bail!(Unsupported, "oxpetsc is built without CUDA");
        }
        let mut work = self.work.lock().expect("an application does not panic");
        let (rhs, sol) = &mut *work;
        o.restrict(x.cpu()?, rhs, restrict)?;
        self.local.apply(rhs, sol);
        o.prolong(sol, y.cpu_mut()?, interpolate)
    }
}
