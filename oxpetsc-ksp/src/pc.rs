//! Preconditioners.

use oxpetsc_core::{
    Comm, LocalIndex, MemSpace, Prefixed, RealScalar, Result, Scalar, bail, ensure, log, log_event,
};
use oxpetsc_mat::{Csr, CsrMat};
use oxpetsc_vec::{Layout, Vector};
use std::sync::{Arc, Mutex};

/// A preconditioner: an approximation `B` of the inverse of a matrix.
pub trait Pc<T: Scalar>: Send + Sync {
    /// Builds the preconditioner from `pmat`. Collective.
    ///
    /// # Errors
    ///
    /// Implementations return `Incompatible` if `pmat` is not square, `ZeroPivot` if a
    /// factorization fails on this process, `Remote` if setup failed on another process, and `Comm`
    /// if the communication library fails.
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()>;
    /// Builds the preconditioner from `pmat`, given the operator `amat` too when it is an
    /// assembled matrix, as PETSc's `-pc_use_amat` needs. [`Ksp`](crate::Ksp) calls this one.
    /// The default implementation ignores `amat`. Collective.
    ///
    /// # Errors
    ///
    /// As [`Pc::setup`].
    fn setup_with(&mut self, amat: Option<&CsrMat<T>>, pmat: &CsrMat<T>) -> Result<()> {
        let _ = amat;
        self.setup(pmat)
    }
    /// Computes `y = B x`.
    ///
    /// # Errors
    ///
    /// Implementations return `ArgWrong` if the preconditioner is not set up, and `Incompatible` if
    /// `x` or `y` does not have the layout of the matrix given to `setup`.
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()>;
    /// Sets up the preconditioner for vectors of `layout` without a matrix, as for a matrix-free
    /// operator.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if the preconditioner needs a matrix, which the default implementation assumes.
    #[track_caller]
    fn setup_without_matrix(&mut self, layout: &Arc<Layout>) -> Result<()> {
        let _ = layout;
        bail!(
            ArgWrong,
            "the preconditioner needs a matrix; use -pc_type none or give a preconditioner matrix"
        )
    }
    /// Takes the null space of the operator, or `None`, for the next setup, as multigrid does
    /// to keep its coarsest level solvable. [`Ksp`](crate::Ksp) passes its own before each
    /// setup. Ignored by default.
    fn set_null_space(&mut self, null_space: Option<Arc<crate::NullSpace<T>>>) {
        let _ = null_space;
    }
    /// Takes the near-null space of the operator, or `None`, for the next setup: vectors that
    /// the operator nearly annihilates, such as rigid-body modes, which smoothed aggregation
    /// keeps in its coarse spaces. [`Ksp`](crate::Ksp) passes its own before each setup.
    /// Ignored by default.
    fn set_near_null_space(&mut self, near_null: Option<Arc<crate::NullSpace<T>>>) {
        let _ = near_null;
    }
    /// Takes the fields of the unknowns, or `None`, for the next setup, as a field split
    /// does. [`Ksp`](crate::Ksp) passes its own before each setup. Ignored by default.
    fn set_splits(&mut self, splits: Option<Arc<[crate::Split]>>) {
        let _ = splits;
    }
    /// Takes the tab level of the solver that holds the preconditioner and whether that solver
    /// fails when it does not converge, for solvers inside the preconditioner.
    /// [`Ksp`](crate::Ksp) passes its own before each setup. Ignored by default.
    fn set_nesting(&mut self, tab_level: usize, error_if_not_converged: bool) {
        let _ = (tab_level, error_if_not_converged);
    }
}

/// A preconditioner for a sequential matrix: the diagonal block a process owns.
///
/// [`BlockPc`] applies one on every process.
pub trait LocalPc<T: Scalar>: Send + Sync {
    /// Builds the preconditioner from the square matrix `a`.
    ///
    /// # Errors
    ///
    /// Implementations return `ZeroPivot` if a factorization meets a zero pivot or a missing
    /// diagonal entry.
    fn setup(&mut self, a: &Csr<T>) -> Result<()>;
    /// Computes `y = B x`. The slices have the size of the matrix given to `setup`.
    fn apply(&self, x: &[T], y: &mut [T]);
    /// Whether `setup` needs a matrix. Only the identity does not.
    fn needs_matrix(&self) -> bool {
        true
    }
    /// Whether the preconditioner needs no [`Matched`](crate::Matched) row permutation for
    /// vectors in host memory or, with `device`, in CUDA memory: it exchanges rows itself
    /// (partial pivoting), or it needs the matrix's symmetry (Cholesky).
    fn pivots(&self, device: bool) -> bool {
        let _ = device;
        false
    }
    /// Whether the preconditioner gives the same result on `Dr A Dc` as on `A`, applied with
    /// the scalings, for diagonal `Dr` and `Dc` (ILU(0), Jacobi), so that [`Matched`](crate::Matched)
    /// with no row exchange has nothing to do.
    fn scale_invariant(&self) -> bool {
        false
    }
    /// Prepares [`LocalPc::apply_vectors`] for vectors of `layout`, after `setup`. Used for
    /// vectors in CUDA memory, which [`LocalPc::apply`] cannot read.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the preconditioner runs only on host memory, which the default
    /// implementation assumes.
    #[track_caller]
    fn setup_vectors(&mut self, layout: &Arc<Layout>) -> Result<()> {
        bail!(
            Unsupported,
            "the preconditioner needs vectors in host memory, not {:?}",
            layout.space()
        )
    }
    /// Builds the preconditioner from `a` for [`LocalPc::apply_vectors`] on vectors of
    /// `layout`, in CUDA memory, in place of `setup` and `setup_vectors`. Preconditioners that
    /// compute on the device skip the host's work; the default runs both.
    ///
    /// # Errors
    ///
    /// As [`LocalPc::setup`] and [`LocalPc::setup_vectors`].
    #[track_caller]
    fn setup_device(&mut self, a: &Csr<T>, layout: &Arc<Layout>) -> Result<()> {
        self.setup(a)?;
        self.setup_vectors(layout)
    }
    /// As [`LocalPc::setup_device`], from the diagonal block of `pmat`. Preconditioners that
    /// keep an analysis of the block's pattern read its values in CUDA memory, without a host
    /// copy; the default takes [`CsrMat::diag_block`].
    ///
    /// # Errors
    ///
    /// As [`LocalPc::setup_device`].
    #[track_caller]
    fn setup_device_block(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        self.setup_device(pmat.diag_block(), pmat.rows())
    }
    /// Computes `y = B x` on the process's part of the vectors, in their memory.
    ///
    /// # Errors
    ///
    /// `Unsupported` if [`LocalPc::setup_vectors`] is not supported.
    #[track_caller]
    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let _ = (x, y);
        bail!(
            Unsupported,
            "the preconditioner needs vectors in host memory"
        )
    }
}

/// Whether a preconditioner on `layout` applies to whole vectors instead of host slices.
fn on_device(layout: &Layout) -> bool {
    layout.space() == MemSpace::Cuda
}

/// The preconditioner types that options can select.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcType {
    /// No preconditioning.
    None,
    /// The inverse of the diagonal.
    Jacobi,
    /// Incomplete Cholesky without fill, IC(0), for symmetric positive definite matrices.
    Icc,
    /// Symmetric SOR sweeps on each process's diagonal block.
    Sor,
    /// Incomplete LU factorization without fill. Needs one process.
    Ilu,
    /// Incomplete LU with a drop tolerance and a cap on the fill ([`Ilut`](crate::Ilut)).
    /// Needs one process.
    Ilut,
    /// A local preconditioner on the diagonal block of each process (`-sub_pc_type`).
    BJacobi,
    /// Additive Schwarz: overlapping subdomains, one per process, each solved by a local
    /// preconditioner (`-sub_pc_type`, [`Asm`](crate::Asm)).
    Asm,
    /// Sparse LU, an exact solve, from faer (feature `faer`). Needs one process.
    Lu,
    /// Sparse Cholesky of a Hermitian positive definite matrix, from faer (feature `faer`).
    /// Needs one process.
    Cholesky,
    /// hypre's BoomerAMG algebraic multigrid (feature `hypre`), over all processes.
    BoomerAmg,
    /// Native multigrid on a grid hierarchy ([`Ksp::set_hierarchy`](crate::Ksp::set_hierarchy)).
    Mg,
    /// Smoothed aggregation: native multigrid with levels built from the matrix, fitting the
    /// near-null space ([`Ksp::set_near_null_space`](crate::Ksp::set_near_null_space)).
    Sa,
    /// Several preconditioners together ([`Composite`](crate::Composite)), listed by
    /// `-pc_composite_pcs`.
    Composite,
    /// A solver for each field of the unknowns
    /// ([`Ksp::set_splits`](crate::Ksp::set_splits)), combined by [`FieldSplit`](crate::FieldSplit).
    FieldSplit,
}

oxpetsc_core::option_choices!(PcType {
    "none" => PcType::None,
    "jacobi" => PcType::Jacobi,
    "sor" => PcType::Sor,
    "icc" => PcType::Icc,
    "ilu" => PcType::Ilu,
    "ilut" => PcType::Ilut,
    "bjacobi" => PcType::BJacobi,
    "asm" => PcType::Asm,
    "lu" => PcType::Lu,
    "cholesky" => PcType::Cholesky,
    "boomeramg" => PcType::BoomerAmg,
    "mg" => PcType::Mg,
    "sa" => PcType::Sa,
    "fieldsplit" => PcType::FieldSplit,
    "composite" => PcType::Composite,
});

/// The precision a local preconditioner stores and applies its data in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// The precision of the solver.
    Same,
    /// Single precision, through [`SinglePrecision`].
    Single,
}

oxpetsc_core::option_choices!(Precision {
    "same" => Precision::Same,
    "single" => Precision::Single,
});

/// Creates the preconditioner the options select (`-pc_type`, `-pc_precision`, `-sub_pc_type`,
/// `-sub_pc_precision`). The default is ILU(0) on one process and block Jacobi with ILU(0) on
/// more. The block Jacobi precision defaults to `-pc_precision`.
/// The preconditioner type when no option chooses one: ILU(0) on one process, block Jacobi on more.
pub(crate) fn default_type(comm: &Comm) -> PcType {
    if comm.size() == 1 {
        PcType::Ilu
    } else {
        PcType::BJacobi
    }
}

/// The preconditioner options: types left out take the defaults when the preconditioner is built.
/// The settings of direct solves, which exist with faer.
#[cfg(feature = "faer")]
type FactorConfig = crate::DirectConfig;
#[cfg(not(feature = "faer"))]
type FactorConfig = ();

/// The settings of the factorizations.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Factor {
    #[cfg_attr(not(feature = "faer"), allow(dead_code))]
    direct: FactorConfig,
    ilut: crate::IlutConfig,
    // Levels of fill of ILU (`-pc_factor_levels`).
    levels: usize,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PcConfig {
    ty: Option<PcType>,
    factor: Factor,
    sub_factor: Factor,
    precision: Option<Precision>,
    sub_ty: Option<PcType>,
    sub_precision: Option<Precision>,
    matching: Option<crate::MatchingMode>,
    sub_matching: Option<crate::MatchingMode>,
    amg: Option<crate::boomeramg::Config>,
    asm: Option<crate::AsmConfig>,
    mg: Option<crate::mg::Config>,
    sor_sweeps: usize,
    // The combination and the types of `-pc_type composite`.
    composite: Option<(crate::CompositeType, Vec<PcType>)>,
    // The options and prefix the field solvers read at setup.
    split: Option<(crate::fieldsplit::Config, oxpetsc_core::Options, String)>,
}

impl PcConfig {
    /// Reads `-pc_type`, `-pc_precision`, `-sub_pc_type`, and `-sub_pc_precision`, and the BoomerAMG
    /// options with `-pc_type boomeramg`.
    pub(crate) fn read(opts: &Prefixed) -> Result<PcConfig> {
        opts.section("Preconditioner (PC)");
        let sub = opts.with_prefix("sub_");
        let precision = "precision of the preconditioner inside the solve";
        let ty = opts.read_optional(
            "pc_type",
            "ilu on one process, bjacobi on more",
            "preconditioner",
        )?;
        let mut config = PcConfig {
            ty,
            factor: Factor::default(),
            sub_factor: Factor::default(),
            amg: None,
            asm: None,
            mg: None,
            sor_sweeps: 1,
            composite: None,
            split: None,
            precision: opts.read_optional("pc_precision", "same", precision)?,
            sub_ty: sub.read_optional(
                "pc_type",
                "ilu",
                "block preconditioner of bjacobi and asm",
            )?,
            sub_precision: sub.read_optional(
                "pc_precision",
                "the -pc_precision value",
                "precision of the block preconditioner",
            )?,
            matching: opts.read_optional(
                "pc_matching",
                "auto",
                "row permutation to a large diagonal for ilu, jacobi, and lu without pivoting",
            )?,
            sub_matching: None,
        };
        config.sub_matching = sub.read_optional(
            "pc_matching",
            "the -pc_matching value",
            "row permutation of the block preconditioner",
        )?;
        #[cfg(feature = "faer")]
        {
            let direct = |t: Option<PcType>| matches!(t, Some(PcType::Lu | PcType::Cholesky));
            if direct(ty) {
                config.factor.direct = config.factor.direct.read(opts)?;
            }
            if direct(config.sub_ty) {
                config.sub_factor.direct = config.sub_factor.direct.read(&sub)?;
            }
        }
        if matches!(ty, None | Some(PcType::Ilu | PcType::BJacobi)) {
            config.factor.levels = read_levels(opts)?;
        }
        if matches!(config.sub_ty, None | Some(PcType::Ilu)) {
            config.sub_factor.levels = read_levels(&sub)?;
        }
        if ty == Some(PcType::Ilut) {
            config.factor.ilut = config.factor.ilut.read(opts)?;
        }
        if config.sub_ty == Some(PcType::Ilut) {
            config.sub_factor.ilut = config.sub_factor.ilut.read(&sub)?;
        }
        match ty {
            Some(PcType::BoomerAmg) => {
                config.amg = Some(crate::boomeramg::Config::default().read(opts)?);
            }
            Some(PcType::Asm) => {
                config.asm = Some(crate::AsmConfig::default().read(opts)?);
            }
            Some(PcType::Mg | PcType::Sa) => {
                config.mg = Some(crate::mg::Config::default().read(opts)?);
            }
            Some(PcType::Sor) => {
                config.sor_sweeps =
                    opts.read("pc_sor_its", 1usize, "symmetric sweeps per application")?;
                ensure!(
                    config.sor_sweeps > 0,
                    Options,
                    "-pc_sor_its must be positive"
                );
            }
            Some(PcType::Composite) => {
                let kind = crate::CompositeType::read(opts)?;
                let list: String = opts.read(
                    "pc_composite_pcs",
                    String::new(),
                    "comma-separated types: none, jacobi, sor, icc, ilu, ilut, lu, cholesky",
                )?;
                let mut types = Vec::new();
                for name in list.split(',').filter(|n| !n.is_empty()) {
                    let ty = <PcType as oxpetsc_core::FromOption>::parse_option(name.trim())
                        .map_err(|m| {
                            oxpetsc_core::Error::new(oxpetsc_core::ErrorKind::Options, m)
                        })?;
                    ensure!(
                        matches!(
                            ty,
                            PcType::None
                                | PcType::Jacobi
                                | PcType::Sor
                                | PcType::Icc
                                | PcType::Ilu
                                | PcType::Ilut
                                | PcType::Lu
                                | PcType::Cholesky
                        ),
                        Options,
                        "-pc_composite_pcs takes none, jacobi, sor, icc, ilu, ilut, lu, and cholesky, not {name}"
                    );
                    types.push(ty);
                }
                ensure!(
                    !types.is_empty(),
                    Options,
                    "-pc_type composite needs -pc_composite_pcs"
                );
                if types.contains(&PcType::Ilu) {
                    config.factor.levels = read_levels(opts)?;
                }
                if types.contains(&PcType::Ilut) {
                    config.factor.ilut = config.factor.ilut.read(opts)?;
                }
                if types.contains(&PcType::Sor) {
                    config.sor_sweeps =
                        opts.read("pc_sor_its", 1usize, "symmetric sweeps per application")?;
                }
                config.composite = Some((kind, types));
            }
            Some(PcType::FieldSplit) => {
                let split = crate::fieldsplit::Config::default().read(opts)?;
                config.split = Some((split, opts.options().clone(), opts.prefix().to_owned()));
            }
            _ => {}
        }
        Ok(config)
    }

    /// Builds the preconditioner, with `default` as the type if none was given. Multigrid takes
    /// its levels from `hierarchy`.
    #[track_caller]
    pub(crate) fn build<T: Scalar>(
        &self,
        comm: &Comm,
        default: PcType,
        hierarchy: Option<&Arc<dyn crate::Hierarchy<T>>>,
    ) -> Result<Built<T>> {
        let precision = self.precision.unwrap_or(Precision::Same);
        if matches!(precision, Precision::Single)
            && matches!(
                self.ty.unwrap_or(default),
                PcType::Mg
                    | PcType::Sa
                    | PcType::FieldSplit
                    | PcType::BoomerAmg
                    | PcType::Composite
            )
        {
            bail!(
                Unsupported,
                "-pc_precision single is for local preconditioners; run the whole solve with -scalar f32 instead"
            )
        }
        let local = match self.ty.unwrap_or(default) {
            PcType::Mg => {
                let mut mg = crate::Mg::new(self.mg.unwrap_or_default());
                if let Some(h) = hierarchy {
                    mg.set_hierarchy(h.clone());
                }
                return Ok(Built::Mg(Box::new(mg)));
            }
            PcType::Sa => {
                let mut mg = crate::Mg::new(self.mg.unwrap_or_default());
                mg.set_aggregation();
                return Ok(Built::Mg(Box::new(mg)));
            }
            PcType::Sor => {
                return Ok(Built::Other(Box::new(crate::Sor::new(self.sor_sweeps))));
            }
            PcType::Composite => {
                let (kind, types) = self.composite.clone().unwrap_or_default();
                let mut pcs: Vec<Box<dyn Pc<T>>> = Vec::new();
                for ty in types {
                    pcs.push(if ty == PcType::Sor {
                        Box::new(crate::Sor::new(self.sor_sweeps))
                    } else {
                        let local = local_in(
                            ty,
                            precision,
                            &self.factor,
                            self.matching.unwrap_or_default(),
                        )?;
                        Box::new(BlockPc::new(local))
                    });
                }
                return Ok(Built::Other(Box::new(crate::Composite::new(kind, pcs))));
            }
            PcType::FieldSplit => {
                let (config, options, prefix) = self.split.clone().unwrap_or_default();
                return Ok(Built::Other(Box::new(crate::FieldSplit::new(
                    config,
                    options,
                    &prefix,
                    hierarchy.cloned(),
                ))));
            }
            #[cfg(feature = "hypre")]
            PcType::BoomerAmg => {
                let config = self.amg.unwrap_or_default();
                return Ok(Built::Other(Box::new(crate::boomeramg::BoomerAmg::new(
                    config,
                ))));
            }
            ty @ (PcType::Ilu | PcType::Ilut | PcType::Icc | PcType::Lu | PcType::Cholesky)
                if comm.size() > 1 =>
            {
                let name = oxpetsc_core::FromOption::to_option(&ty);
                bail!(
                    Unsupported,
                    "pc_type {name} needs one process; use pc_type bjacobi with sub_pc_type {name}"
                )
            }
            PcType::Asm => {
                let ty = self.sub_ty.unwrap_or(PcType::Ilu);
                ensure!(
                    !matches!(ty, PcType::BJacobi | PcType::Asm),
                    Options,
                    "sub_pc_type cannot be bjacobi or asm"
                );
                let local = local_in(
                    ty,
                    self.sub_precision.unwrap_or(precision),
                    &self.sub_factor,
                    self.sub_matching.or(self.matching).unwrap_or_default(),
                )?;
                return Ok(Built::Other(Box::new(crate::Asm::new(
                    self.asm.unwrap_or_default(),
                    local,
                ))));
            }
            PcType::BJacobi => {
                let ty = self.sub_ty.unwrap_or(PcType::Ilu);
                ensure!(
                    ty != PcType::BJacobi,
                    Options,
                    "sub_pc_type cannot be bjacobi"
                );
                local_in(
                    ty,
                    self.sub_precision.unwrap_or(precision),
                    &self.sub_factor,
                    self.sub_matching.or(self.matching).unwrap_or_default(),
                )?
            }
            ty => local_in(
                ty,
                precision,
                &self.factor,
                self.matching.unwrap_or_default(),
            )?,
        };
        Ok(Built::Other(Box::new(BlockPc::new(local))))
    }
}

/// A preconditioner a solver holds. Multigrid keeps its type, so that a solver can give it
/// coarse operators.
pub(crate) enum Built<T: Scalar> {
    Mg(Box<crate::Mg<T>>),
    Other(Box<dyn Pc<T>>),
}

impl<T: Scalar> std::ops::Deref for Built<T> {
    type Target = dyn Pc<T>;

    fn deref(&self) -> &Self::Target {
        match self {
            Built::Mg(m) => &**m,
            Built::Other(p) => &**p,
        }
    }
}

impl<T: Scalar> std::ops::DerefMut for Built<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Built::Mg(m) => &mut **m,
            Built::Other(p) => &mut **p,
        }
    }
}

#[track_caller]
fn local_in<T: Scalar>(
    ty: PcType,
    precision: Precision,
    factor: &Factor,
    matching: crate::MatchingMode,
) -> Result<Box<dyn LocalPc<T>>> {
    Ok(match precision {
        Precision::Same => matched(local(ty, factor)?, ty, matching),
        Precision::Single => Box::new(SinglePrecision::<T>::new(matched(
            local(ty, factor)?,
            ty,
            matching,
        ))),
    })
}

/// Wraps `local` in [`Matched`](crate::Matched) for the types without pivoting.
fn matched<T: Scalar>(
    local: Box<dyn LocalPc<T>>,
    ty: PcType,
    mode: crate::MatchingMode,
) -> Box<dyn LocalPc<T>> {
    match (ty, mode) {
        (_, crate::MatchingMode::None) | (PcType::None | PcType::Cholesky, _) => local,
        _ => Box::new(crate::Matched::new(local, mode)),
    }
}

fn read_levels(opts: &Prefixed) -> Result<usize> {
    opts.section("Incomplete LU by levels of fill (ILU(k))");
    opts.read(
        "pc_factor_levels",
        0usize,
        "levels of fill kept by ilu; 0 keeps the matrix's pattern",
    )
}

#[track_caller]
#[cfg_attr(not(feature = "faer"), allow(unused_variables))]
fn local<T: Scalar>(ty: PcType, factor: &Factor) -> Result<Box<dyn LocalPc<T>>> {
    Ok(match ty {
        PcType::None => Box::new(PcNone),
        PcType::Jacobi => Box::new(Jacobi::new()),
        PcType::Ilu | PcType::BJacobi if factor.levels > 0 => {
            Box::new(crate::Iluk::new(factor.levels))
        }
        PcType::Ilu | PcType::BJacobi => Box::new(Ilu0::new()),
        PcType::Ilut => Box::new(crate::Ilut::with_config(factor.ilut)),
        PcType::Icc => Box::new(Icc::new()),
        #[cfg(feature = "faer")]
        PcType::Lu => Box::new(crate::Direct::with_config(
            crate::Factorization::Lu,
            factor.direct,
        )),
        #[cfg(feature = "faer")]
        PcType::Cholesky => Box::new(crate::Direct::with_config(
            crate::Factorization::Cholesky,
            factor.direct,
        )),
        #[cfg(not(feature = "faer"))]
        PcType::Lu | PcType::Cholesky => {
            bail!(
                Unsupported,
                "direct solves need oxpetsc built with the faer feature"
            )
        }
        #[cfg(feature = "hypre")]
        PcType::BoomerAmg => bail!(Unsupported, "boomeramg is not a block preconditioner"),
        #[cfg(not(feature = "hypre"))]
        PcType::BoomerAmg => bail!(
            Unsupported,
            "pc_type boomeramg needs oxpetsc built with the hypre feature"
        ),
        PcType::Asm => bail!(Unsupported, "asm is not a block preconditioner"),
        PcType::Mg => bail!(Unsupported, "mg is not a block preconditioner"),
        PcType::Sa => bail!(Unsupported, "sa is not a block preconditioner"),
        PcType::Sor => bail!(Unsupported, "sor is not a block preconditioner"),
        PcType::FieldSplit => bail!(Unsupported, "fieldsplit is not a block preconditioner"),
        PcType::Composite => bail!(Unsupported, "composite is not a block preconditioner"),
    })
}

/// Applies a [`LocalPc`] to the diagonal block of each process: block Jacobi with one block per
/// process. On one process the block is the whole matrix.
pub struct BlockPc<T: Scalar> {
    local: Box<dyn LocalPc<T>>,
    layout: Option<Arc<Layout>>,
}

impl<T: Scalar> BlockPc<T> {
    /// Wraps `local`.
    pub fn new(local: Box<dyn LocalPc<T>>) -> Self {
        BlockPc {
            local,
            layout: None,
        }
    }
}

impl<T: Scalar> Pc<T> for BlockPc<T> {
    #[track_caller]
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        ensure!(
            pmat.rows().same(pmat.cols()),
            Incompatible,
            "a preconditioner needs a square matrix with equal row and column layouts"
        );
        let _e = log_event!("PCSetUp");
        self.layout = None;
        let result = if on_device(pmat.rows()) {
            self.local.setup_device_block(pmat)
        } else {
            self.local.setup(pmat.diag_block())
        };
        pmat.comm().all_ok(result)?;
        self.layout = Some(pmat.rows().clone());
        Ok(())
    }

    #[track_caller]
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let Some(layout) = &self.layout else {
            bail!(ArgWrong, "the preconditioner is not set up");
        };
        ensure!(
            layout.same(x.layout()) && layout.same(y.layout()),
            Incompatible,
            "the vectors need the layout of the preconditioner matrix"
        );
        let _e = log_event!("PCApply");
        if on_device(layout) {
            return self.local.apply_vectors(x, y);
        }
        self.local.apply(x.cpu()?, y.cpu_mut()?);
        Ok(())
    }

    #[track_caller]
    fn setup_without_matrix(&mut self, layout: &Arc<Layout>) -> Result<()> {
        ensure!(
            !self.local.needs_matrix(),
            ArgWrong,
            "the preconditioner needs a matrix; use -pc_type none or give a preconditioner matrix"
        );
        if on_device(layout) {
            self.local.setup_vectors(layout)?;
        }
        self.layout = Some(layout.clone());
        Ok(())
    }
}

/// The identity.
#[derive(Clone, Copy, Debug, Default)]
pub struct PcNone;

impl<T: Scalar> LocalPc<T> for PcNone {
    fn setup(&mut self, _a: &Csr<T>) -> Result<()> {
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        y.copy_from_slice(x);
    }

    fn needs_matrix(&self) -> bool {
        false
    }

    fn setup_vectors(&mut self, _layout: &Arc<Layout>) -> Result<()> {
        Ok(())
    }

    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        y.copy_from(x)
    }
}

/// The inverse of the diagonal. A zero or missing diagonal entry is replaced by one.
#[derive(Clone, Debug, Default)]
pub struct Jacobi<T: Scalar> {
    inverse: Vec<T>,
    // The inverse as a vector, for apply_vectors.
    vector: Option<Vector<T>>,
}

impl<T: Scalar> Jacobi<T> {
    /// Creates a preconditioner to set up.
    pub fn new() -> Self {
        Jacobi {
            inverse: Vec::new(),
            vector: None,
        }
    }
}

impl<T: Scalar> LocalPc<T> for Jacobi<T> {
    fn scale_invariant(&self) -> bool {
        true
    }

    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        self.inverse = a
            .diagonal_positions()
            .into_iter()
            .map(|p| match p.map(|p| a.values()[p]) {
                Some(d) if d != T::zero() => T::one() / d,
                _ => T::one(),
            })
            .collect();
        self.vector = None;
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        for ((yi, &xi), &d) in y.iter_mut().zip(x).zip(&self.inverse) {
            *yi = d * xi;
        }
        log::add_flops(x.len() as f64);
    }

    fn setup_vectors(&mut self, layout: &Arc<Layout>) -> Result<()> {
        self.vector = Some(Vector::from_vec(layout, self.inverse.clone())?);
        Ok(())
    }

    // The inverse from the matrix's memory, without a host copy of a device-built matrix.
    #[track_caller]
    fn setup_device_block(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        self.inverse = Vec::new();
        self.vector = Some(pmat.diagonal_inverse()?);
        Ok(())
    }

    #[track_caller]
    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let Some(d) = &self.vector else {
            bail!(ArgWrong, "the preconditioner is not set up for vectors");
        };
        y.pointwise_mult(d, x)
    }
}

/// Incomplete LU factorization without fill, ILU(0), in the natural ordering.
///
/// The factors keep the sparsity pattern of the matrix. A missing diagonal entry or a pivot
/// smaller than `100 * EPSILON` times its row's absolute sum is an error of kind
/// [`ZeroPivot`](oxpetsc_core::ErrorKind::ZeroPivot).
///
/// The factorization and the triangular solves treat consecutive rows with the same columns
/// together, as PETSc's inode routines do, so a matrix with several degrees of freedom per grid
/// point reads each column index and each value of the solution once per point instead of once
/// per row. The analysis of the pattern is kept while the matrix keeps its
/// [`Csr::pattern_id`].
///
/// For vectors in CUDA memory ([`LocalPc::setup_device`]), the factorization and the solves run
/// on the device, rows in parallel by levels, rows with the same columns together.
#[derive(Clone, Debug)]
pub struct Ilu0<T> {
    factors: Factors<T>,
    // The factors of the pattern before, kept since an adjoint alternates between a matrix and
    // its transpose.
    other: Factors<T>,
    flops: f64,
    // The factors in CUDA memory, after setup_device. Clones leave them out.
    #[cfg(feature = "cuda")]
    device: OnDevice<crate::factor_cuda::DeviceIlu<T>>,
}

/// State in CUDA memory, which clones leave out.
#[cfg(feature = "cuda")]
pub(crate) struct OnDevice<D>(pub(crate) Option<D>);

#[cfg(feature = "cuda")]
impl<D> Clone for OnDevice<D> {
    fn clone(&self) -> Self {
        OnDevice(None)
    }
}

#[cfg(feature = "cuda")]
impl<D> std::fmt::Debug for OnDevice<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "OnDevice({})",
            if self.0.is_some() { "set" } else { "none" }
        )
    }
}

/// The factors for one pattern.
#[derive(Clone, Debug)]
struct Factors<T> {
    // The pattern analyzed, if any.
    pattern: Option<u64>,
    // First row and size of each group of rows with the same columns, and the group of each row.
    groups: Vec<(usize, usize)>,
    group_of: Vec<usize>,
    // The part of L left of each group, in group order.
    lower: Panels<T>,
    // The part of U right of each group, in reverse group order.
    upper: Panels<T>,
    // The square block of each group, row by row: L below the diagonal, U above, and the
    // inverse pivots on the diagonal.
    blocks: Vec<T>,
    block_ptr: Vec<usize>,
    // Scratch: the position of each column in the rows of the current group, and their values,
    // column by column.
    position: Vec<usize>,
    work: Vec<T>,
}

/// The largest group of rows, as [`Csr::groups`] finds them.
const MAX_GROUP: usize = 5;

/// For each group, columns outside the group and their values, column by column with one value
/// per row of the group.
#[derive(Clone, Debug, Default)]
struct Panels<T> {
    col_ptr: Vec<usize>,
    cols: Vec<LocalIndex>,
    value_ptr: Vec<usize>,
    values: Vec<T>,
}

impl<T: Scalar> Panels<T> {
    fn clear(&mut self) {
        self.col_ptr.clear();
        self.cols.clear();
        self.value_ptr.clear();
        self.col_ptr.push(0);
        self.value_ptr.push(0);
    }

    /// Adds a panel of `cols` for `k` rows.
    fn push(&mut self, cols: &[LocalIndex], k: usize) {
        self.cols.extend_from_slice(cols);
        self.col_ptr.push(self.cols.len());
        self.value_ptr
            .push(self.value_ptr[self.value_ptr.len() - 1] + k * cols.len());
    }

    /// `s - (panel k) . y` when every panel has one row, so that `value_ptr` equals `col_ptr`,
    /// where `y[near] = value` as in [`Panels::minus_dot`].
    #[inline(always)]
    fn minus_dot_row(&self, k: usize, mut s: T, y: &[T], near: usize, value: T) -> T {
        let range = self.col_ptr[k]..self.col_ptr[k + 1];
        for (&c, &v) in self.cols[range.clone()].iter().zip(&self.values[range]) {
            let c = c as usize;
            s -= v * if c == near { value } else { y[c] };
        }
        s
    }

    /// `s[a] -= sum_c panel[c][a] y[c]` for the `K` rows of panel `k`, where `y[near] = value`
    /// is given in a register to save a reload of the value just computed. Each row subtracts
    /// its terms in column order.
    #[inline(always)]
    fn minus_dot<const K: usize>(&self, k: usize, s: &mut [T; K], y: &[T], near: usize, value: T) {
        let cols = &self.cols[self.col_ptr[k]..self.col_ptr[k + 1]];
        let values = &self.values[self.value_ptr[k]..self.value_ptr[k + 1]];
        for (&c, v) in cols.iter().zip(values.chunks_exact(K)) {
            let c = c as usize;
            let yc = if c == near { value } else { y[c] };
            for a in 0..K {
                s[a] -= v[a] * yc;
            }
        }
    }
}

impl<T: Scalar> Ilu0<T> {
    /// Creates a preconditioner to set up.
    pub fn new() -> Self {
        Ilu0 {
            factors: Factors::new(),
            other: Factors::new(),
            flops: 0.0,
            #[cfg(feature = "cuda")]
            device: OnDevice(None),
        }
    }
}

impl<T: Scalar> Factors<T> {
    fn new() -> Self {
        Factors {
            pattern: None,
            groups: Vec::new(),
            group_of: Vec::new(),
            lower: Panels::default(),
            upper: Panels::default(),
            blocks: Vec::new(),
            block_ptr: Vec::new(),
            position: Vec::new(),
            work: Vec::new(),
        }
    }

    /// Finds the groups and lays out the factors for the pattern of `a`.
    #[track_caller]
    fn analyze(&mut self, a: &Csr<T>) -> Result<()> {
        self.pattern = None;
        let n = a.nrows();
        let (rowptr, cols) = (a.rowptr(), a.col_indices());
        let row_cols = |i: usize| &cols[rowptr[i]..rowptr[i + 1]];
        self.groups.clear();
        match a.groups() {
            Some(groups) => self.groups.extend_from_slice(groups),
            None => self.groups.extend((0..n).map(|i| (i, 1))),
        }
        self.group_of.clear();
        self.lower.clear();
        self.upper.clear();
        self.block_ptr.clear();
        self.block_ptr.push(0);
        let mut max_len = 0;
        // Rows with the same columns contain each other's diagonals, so their block is dense.
        for (g, &(start, k)) in self.groups.iter().enumerate() {
            let row = row_cols(start);
            let m = row.partition_point(|&c| (c as usize) < start);
            for b in 0..k {
                if row.get(m + b) != Some(&((start + b) as LocalIndex)) {
                    bail!(ZeroPivot, "row {} has no diagonal entry", start + b);
                }
            }
            self.group_of.extend(std::iter::repeat_n(g, k));
            self.lower.push(&row[..m], k);
            self.block_ptr.push(self.block_ptr[g] + k * k);
            max_len = max_len.max(row.len());
        }
        for &(start, k) in self.groups.iter().rev() {
            let row = row_cols(start);
            let m = row.partition_point(|&c| (c as usize) < start);
            self.upper.push(&row[m + k..], k);
        }
        let zero = T::zero();
        self.lower
            .values
            .resize(self.lower.value_ptr[self.groups.len()], zero);
        self.upper
            .values
            .resize(self.upper.value_ptr[self.groups.len()], zero);
        self.blocks.resize(self.block_ptr[self.groups.len()], zero);
        self.position.clear();
        self.position.resize(n, usize::MAX);
        self.work.resize(MAX_GROUP * max_len, zero);
        self.pattern = Some(a.pattern_id());
        Ok(())
    }

    /// Factors the `K` rows of group `g`, given the factors of the groups before it.
    #[inline(always)]
    #[track_caller]
    fn factor_group<const K: usize>(&mut self, a: &Csr<T>, g: usize, tol: f64) -> Result<()> {
        let start = self.groups[g].0;
        let base = a.rowptr()[start];
        let len = a.rowptr()[start + 1] - base;
        let row = &a.col_indices()[base..base + len];
        let m = self.lower.col_ptr[g + 1] - self.lower.col_ptr[g];
        let w = &mut self.work[..K * len];
        let mut sums = [0.0; K];
        for (x, values) in a.values()[base..base + K * len]
            .chunks_exact(len)
            .enumerate()
        {
            for (o, &v) in values.iter().enumerate() {
                w[o * K + x] = v;
            }
            sums[x] = values.iter().map(|v| v.abs().to_f64()).sum();
        }
        for (o, &c) in row.iter().enumerate() {
            self.position[c as usize] = o;
        }
        // Eliminate the columns left of the group with the rows of U before it.
        let ngroups = self.groups.len();
        for o in 0..m {
            let j = row[o] as usize;
            let g2 = self.group_of[j];
            let (s2, k2) = self.groups[g2];
            let b = j - s2;
            let block = &self.blocks[self.block_ptr[g2]..self.block_ptr[g2 + 1]];
            let inverse = block[b * k2 + b];
            let mut l = [T::zero(); K];
            for x in 0..K {
                l[x] = w[o * K + x] * inverse;
                w[o * K + x] = l[x];
            }
            for c in b + 1..k2 {
                let q = self.position[s2 + c];
                if q != usize::MAX {
                    let u = block[b * k2 + c];
                    for x in 0..K {
                        w[q * K + x] -= l[x] * u;
                    }
                }
            }
            let r = ngroups - 1 - g2;
            let ucols = &self.upper.cols[self.upper.col_ptr[r]..self.upper.col_ptr[r + 1]];
            let uvalues = &self.upper.values[self.upper.value_ptr[r]..self.upper.value_ptr[r + 1]];
            for (&c, u) in ucols.iter().zip(uvalues.chunks_exact(k2)) {
                let q = self.position[c as usize];
                if q != usize::MAX {
                    let u = u[b];
                    for x in 0..K {
                        w[q * K + x] -= l[x] * u;
                    }
                }
            }
        }
        for &c in row {
            self.position[c as usize] = usize::MAX;
        }
        // Eliminate within the group, which is dense.
        let mut inverse = [T::zero(); K];
        for x in 0..K {
            for b in 0..x {
                let l = w[(m + b) * K + x] * inverse[b];
                w[(m + b) * K + x] = l;
                for o in m + b + 1..len {
                    let u = w[o * K + b];
                    w[o * K + x] -= l * u;
                }
            }
            let pivot = w[(m + x) * K + x];
            if pivot.abs().to_f64() <= tol * sums[x] {
                bail!(ZeroPivot, "zero pivot {pivot} in row {}", start + x);
            }
            inverse[x] = T::one() / pivot;
        }
        let lv = self.lower.value_ptr[g];
        self.lower.values[lv..lv + m * K].copy_from_slice(&w[..m * K]);
        let block = &mut self.blocks[self.block_ptr[g]..self.block_ptr[g + 1]];
        for x in 0..K {
            for b in 0..K {
                block[x * K + b] = if x == b {
                    inverse[x]
                } else {
                    w[(m + b) * K + x]
                };
            }
        }
        let uv = self.upper.value_ptr[ngroups - 1 - g];
        self.upper.values[uv..uv + (len - m - K) * K].copy_from_slice(&w[(m + K) * K..len * K]);
        Ok(())
    }
}

/// The triangular solves by groups of rows.
struct GroupSolve<'a, T> {
    lower: &'a Panels<T>,
    upper: &'a Panels<T>,
    blocks: &'a [T],
    block_ptr: &'a [usize],
}

impl<T: Scalar> GroupSolve<'_, T> {
    /// The forward solve with group `g` of `K` rows starting at `start`. Returns the value of
    /// its last row.
    #[inline(always)]
    fn forward<const K: usize>(&self, g: usize, start: usize, x: &[T], y: &mut [T], last: T) -> T {
        let mut s: [T; K] = std::array::from_fn(|a| x[start + a]);
        self.lower
            .minus_dot(g, &mut s, y, start.wrapping_sub(1), last);
        let block = &self.blocks[self.block_ptr[g]..self.block_ptr[g] + K * K];
        for a in 1..K {
            for b in 0..a {
                let t = s[b];
                s[a] -= block[a * K + b] * t;
            }
        }
        y[start..start + K].copy_from_slice(&s);
        s[K - 1]
    }

    /// The backward solve with group `g` of `K` rows starting at `start`, which is panel `k`
    /// of the upper part. Returns the value of its first row.
    #[inline(always)]
    fn backward<const K: usize>(
        &self,
        g: usize,
        k: usize,
        start: usize,
        y: &mut [T],
        last: T,
    ) -> T {
        let mut s: [T; K] = std::array::from_fn(|a| y[start + a]);
        self.upper.minus_dot(k, &mut s, y, start + K, last);
        let block = &self.blocks[self.block_ptr[g]..self.block_ptr[g] + K * K];
        for a in (0..K).rev() {
            for b in a + 1..K {
                let t = s[b];
                s[a] -= block[a * K + b] * t;
            }
            s[a] *= block[a * K + a];
        }
        y[start..start + K].copy_from_slice(&s);
        s[0]
    }
}

impl<T: Scalar> Default for Ilu0<T> {
    fn default() -> Self {
        Ilu0::new()
    }
}

impl<T: Scalar> LocalPc<T> for Ilu0<T> {
    fn scale_invariant(&self) -> bool {
        true
    }

    #[track_caller]
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        let n = a.nrows();
        ensure!(
            a.ncols() == n,
            Incompatible,
            "ILU needs a square matrix, not {}x{}",
            n,
            a.ncols()
        );
        let pattern = Some(a.pattern_id());
        if self.factors.pattern != pattern {
            std::mem::swap(&mut self.factors, &mut self.other);
            if self.factors.pattern != pattern {
                self.factors.analyze(a)?;
            }
        }
        let tol = 100.0 * <T::Real as RealScalar>::EPSILON.to_f64();
        let f = &mut self.factors;
        for g in 0..f.groups.len() {
            match f.groups[g].1 {
                1 => f.factor_group::<1>(a, g, tol)?,
                2 => f.factor_group::<2>(a, g, tol)?,
                3 => f.factor_group::<3>(a, g, tol)?,
                4 => f.factor_group::<4>(a, g, tol)?,
                _ => f.factor_group::<MAX_GROUP>(a, g, tol)?,
            }
        }
        // Flops of the solves without the unit diagonal of L.
        self.flops = (2 * (a.nnz() - n) + n) as f64;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[track_caller]
    fn setup_device(&mut self, a: &Csr<T>, layout: &Arc<Layout>) -> Result<()> {
        let n = a.nrows();
        ensure!(
            a.ncols() == n && layout.local_size() == n,
            Incompatible,
            "ILU needs a square matrix with the vectors' size, not {}x{} for {}",
            n,
            a.ncols(),
            layout.local_size()
        );
        let Some(cuda) = layout.comm().device().cuda() else {
            bail!(Unsupported, "the layout's communicator has no CUDA device");
        };
        let slot = &mut self.device.0;
        if slot.as_ref().map(|d| d.pattern()) != Some(a.pattern_id()) {
            *slot = None;
            *slot = Some(crate::factor_cuda::DeviceIlu::new(cuda, a)?);
        }
        slot.as_mut().expect("set above").factor(a)?;
        self.flops = (2 * (a.nnz() - n) + n) as f64;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[track_caller]
    fn setup_device_block(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        let pattern = pmat.pattern_ids().0;
        let Some(d) = self.device.0.as_mut().filter(|d| d.pattern() == pattern) else {
            return self.setup_device(pmat.diag_block(), pmat.rows());
        };
        let (n, nnz) = pmat.with_device_blocks(|diag, _| {
            // SAFETY: the block holds the values of the analyzed pattern on the device.
            unsafe { d.factor_device(diag.values)? };
            Ok((diag.nrows, diag.nnz))
        })?;
        self.flops = (2 * (nnz - n) + n) as f64;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[track_caller]
    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let Some(d) = &self.device.0 else {
            bail!(
                ArgWrong,
                "the preconditioner is not set up for vectors in CUDA memory"
            );
        };
        let (Some(src), Some(dst)) = (x.device_ptr(), y.device_ptr_mut()) else {
            bail!(Unsupported, "the vectors are not in CUDA memory");
        };
        // SAFETY: both vectors hold the n entries of the factored matrix in CUDA memory.
        unsafe { d.apply(src, dst)? };
        log::add_flops(self.flops);
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        let f = &self.factors;
        let mut last = T::zero();
        if f.groups.len() == x.len() {
            // Rows alone: each block is one inverse pivot.
            let n = x.len();
            for i in 0..n {
                last = f.lower.minus_dot_row(i, x[i], y, i.wrapping_sub(1), last);
                y[i] = last;
            }
            for k in 0..n {
                let i = n - 1 - k;
                last = f.upper.minus_dot_row(k, y[i], y, i + 1, last) * f.blocks[i];
                y[i] = last;
            }
            log::add_flops(self.flops);
            return;
        }
        let solve = GroupSolve {
            lower: &f.lower,
            upper: &f.upper,
            blocks: &f.blocks,
            block_ptr: &f.block_ptr,
        };
        for (g, &(start, k)) in f.groups.iter().enumerate() {
            last = match k {
                1 => solve.forward::<1>(g, start, x, y, last),
                2 => solve.forward::<2>(g, start, x, y, last),
                3 => solve.forward::<3>(g, start, x, y, last),
                4 => solve.forward::<4>(g, start, x, y, last),
                _ => solve.forward::<MAX_GROUP>(g, start, x, y, last),
            };
        }
        let ngroups = f.groups.len();
        for (k, &(start, size)) in f.groups.iter().rev().enumerate() {
            let g = ngroups - 1 - k;
            last = match size {
                1 => solve.backward::<1>(g, k, start, y, last),
                2 => solve.backward::<2>(g, k, start, y, last),
                3 => solve.backward::<3>(g, k, start, y, last),
                4 => solve.backward::<4>(g, k, start, y, last),
                _ => solve.backward::<MAX_GROUP>(g, k, start, y, last),
            };
        }
        log::add_flops(self.flops);
    }
}

/// Incomplete Cholesky without fill, IC(0), in the natural ordering, for symmetric positive
/// definite matrices.
///
/// For a symmetric matrix with a symmetric pattern, IC(0) is ILU(0) in another form (`U = D L^T`),
/// so this runs [`Ilu0`], including its solves in CUDA memory, and checks what makes the
/// result a Cholesky factorization: on the host, `setup` fails with
/// [`Incompatible`](oxpetsc_core::ErrorKind::Incompatible) if the matrix is not symmetric, and with
/// [`ZeroPivot`](oxpetsc_core::ErrorKind::ZeroPivot) if a pivot is not positive, where the
/// factors would not be positive definite and CG could break down. PETSc shifts the diagonal
/// instead; here the matrix is left as it is. The checks are skipped for vectors in CUDA memory.
#[derive(Clone, Debug)]
pub struct Icc<T> {
    ilu: Ilu0<T>,
}

impl<T: Scalar> Icc<T> {
    /// Creates a preconditioner to set up.
    pub fn new() -> Self {
        Icc { ilu: Ilu0::new() }
    }
}

impl<T: Scalar> Default for Icc<T> {
    fn default() -> Self {
        Icc::new()
    }
}

impl<T: Scalar> LocalPc<T> for Icc<T> {
    fn scale_invariant(&self) -> bool {
        true
    }

    #[track_caller]
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        ensure!(
            a.is_symmetric(1e-12),
            Incompatible,
            "IC(0) needs a symmetric matrix"
        );
        self.ilu.setup(a)?;
        let f = &self.ilu.factors;
        for (g, &(start, k)) in f.groups.iter().enumerate() {
            let block = &f.blocks[f.block_ptr[g]..f.block_ptr[g + 1]];
            for x in 0..k {
                // The diagonal holds the inverse pivots.
                ensure!(
                    block[x * k + x].re().to_f64() > 0.0,
                    ZeroPivot,
                    "IC(0) has a pivot that is not positive in row {}: the matrix is not positive definite or needs more fill",
                    start + x
                );
            }
        }
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        self.ilu.apply(x, y);
    }

    #[cfg(feature = "cuda")]
    fn setup_vectors(&mut self, layout: &Arc<Layout>) -> Result<()> {
        self.ilu.setup_vectors(layout)
    }

    #[cfg(feature = "cuda")]
    fn setup_device(&mut self, a: &Csr<T>, layout: &Arc<Layout>) -> Result<()> {
        self.ilu.setup_device(a, layout)
    }

    #[cfg(feature = "cuda")]
    fn setup_device_block(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        self.ilu.setup_device_block(pmat)
    }

    #[cfg(feature = "cuda")]
    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        self.ilu.apply_vectors(x, y)
    }
}

/// Runs a local preconditioner in single precision: it is set up from a rounded copy of the
/// matrix, and applied to a rounded copy of `x`.
pub struct SinglePrecision<T: Scalar> {
    inner: Box<dyn LocalPc<T::Single>>,
    // The rounded x and y, sized at setup.
    work: Mutex<[Vec<T::Single>; 2]>,
    // The rounded x and y for vectors in CUDA memory.
    vectors: Mutex<Option<[Vector<T::Single>; 2]>>,
}

impl<T: Scalar> SinglePrecision<T> {
    /// Wraps `inner`.
    pub fn new(inner: Box<dyn LocalPc<T::Single>>) -> Self {
        SinglePrecision {
            inner,
            work: Mutex::new([Vec::new(), Vec::new()]),
            vectors: Mutex::new(None),
        }
    }
}

impl<T: Scalar> LocalPc<T> for SinglePrecision<T> {
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        let zero = <T::Single as Scalar>::zero();
        let work = self.work.get_mut().unwrap_or_else(|e| e.into_inner());
        *work = [vec![zero; a.ncols()], vec![zero; a.nrows()]];
        self.inner.setup(&a.cast())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        let mut work = self.work.lock().unwrap_or_else(|e| e.into_inner());
        let [xs, ys] = &mut *work;
        let zero = <T::Single as Scalar>::zero();
        xs.resize(x.len(), zero);
        ys.resize(y.len(), zero);
        for (s, v) in xs.iter_mut().zip(x) {
            *s = v.cast();
        }
        self.inner.apply(xs, ys);
        for (yi, v) in y.iter_mut().zip(ys.iter()) {
            *yi = v.cast();
        }
    }

    fn needs_matrix(&self) -> bool {
        self.inner.needs_matrix()
    }

    fn setup_vectors(&mut self, layout: &Arc<Layout>) -> Result<()> {
        self.inner.setup_vectors(layout)?;
        let vectors = self.vectors.get_mut().unwrap_or_else(|e| e.into_inner());
        *vectors = Some([Vector::new(layout), Vector::new(layout)]);
        Ok(())
    }

    fn setup_device(&mut self, a: &Csr<T>, layout: &Arc<Layout>) -> Result<()> {
        let zero = <T::Single as Scalar>::zero();
        let work = self.work.get_mut().unwrap_or_else(|e| e.into_inner());
        *work = [vec![zero; a.ncols()], vec![zero; a.nrows()]];
        self.inner.setup_device(&a.cast(), layout)?;
        let vectors = self.vectors.get_mut().unwrap_or_else(|e| e.into_inner());
        *vectors = Some([Vector::new(layout), Vector::new(layout)]);
        Ok(())
    }

    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let mut vectors = self.vectors.lock().unwrap_or_else(|e| e.into_inner());
        let Some([xs, ys]) = vectors.as_mut() else {
            bail!(ArgWrong, "the preconditioner is not set up for vectors");
        };
        xs.cast_from(x)?;
        self.inner.apply_vectors(xs, ys)?;
        y.cast_from(ys)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::ErrorKind;

    fn laplacian(n: usize) -> Csr<f64> {
        let mut rowptr = vec![0];
        let mut cols = Vec::new();
        let mut values = Vec::new();
        for i in 0..n {
            for (j, v) in [(i.wrapping_sub(1), -1.0), (i, 2.0), (i + 1, -1.0)] {
                if j < n {
                    cols.push(j as LocalIndex);
                    values.push(v);
                }
            }
            rowptr.push(cols.len());
        }
        Csr::new(n, n, rowptr, cols, values).unwrap()
    }

    #[test]
    fn icc_of_tridiagonal_is_exact() -> Result<()> {
        let a = laplacian(6);
        let x: Vec<f64> = (0..6).map(|i| 0.1 * (i as f64 + 1.0)).collect();
        let mut b = vec![0.0; 6];
        a.mult(&x, &mut b)?;
        let mut pc = Icc::new();
        pc.setup(&a)?;
        let mut y = vec![0.0; 6];
        pc.apply(&b, &mut y);
        for (u, v) in x.iter().zip(&y) {
            assert!((u - v).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn icc_rejects_matrices_that_are_not_symmetric_positive_definite() {
        let mut a = laplacian(4);
        // Symmetric, with a negative pivot in the last row.
        let mut neg = a.clone();
        let last = neg.nnz() - 1;
        neg.values_mut()[last] = -2.0;
        assert_eq!(
            Icc::new().setup(&neg).unwrap_err().kind(),
            ErrorKind::ZeroPivot
        );
        // Not symmetric.
        a.values_mut()[1] = -3.0;
        assert_eq!(
            Icc::new().setup(&a).unwrap_err().kind(),
            ErrorKind::Incompatible
        );
    }

    #[test]
    fn ilu_of_tridiagonal_is_exact() -> Result<()> {
        // ILU(0) of a tridiagonal matrix is its LU factorization, so B = A^-1.
        let a = laplacian(6);
        let x: Vec<f64> = (0..6).map(|i| 0.1 * (i as f64 + 1.0)).collect();
        let mut b = vec![0.0; 6];
        a.mult(&x, &mut b)?;
        let mut pc = Ilu0::new();
        pc.setup(&a)?;
        let mut y = vec![0.0; 6];
        pc.apply(&b, &mut y);
        for (yi, xi) in y.iter().zip(&x) {
            assert!((yi - xi).abs() < 1e-13);
        }

        let mut single = SinglePrecision::<f64>::new(Box::new(Ilu0::new()));
        single.setup(&a)?;
        single.apply(&b, &mut y);
        let errors: Vec<f64> = y.iter().zip(&x).map(|(yi, xi)| (yi - xi).abs()).collect();
        assert!(errors.iter().all(|&e| e < 1e-5) && errors.iter().any(|&e| e > 1e-12));
        Ok(())
    }

    #[test]
    fn grouped_ilu_of_block_tridiagonal_is_exact() -> Result<()> {
        // Dense blocks of size dof on a tridiagonal block pattern have no fill outside the
        // pattern, so ILU(0) is the LU factorization. The last row stands alone.
        for dof in 1..=6_usize {
            let points = 4_usize;
            let n = dof * points + 1;
            let (mut rowptr, mut cols, mut values) = (vec![0], Vec::new(), Vec::new());
            for i in 0..n {
                let p = (i / dof).min(points - 1);
                let range = if i == n - 1 {
                    vec![n - 2, n - 1]
                } else {
                    let first = p.saturating_sub(1) * dof;
                    let end = ((p + 2) * dof).min(dof * points);
                    let mut r: Vec<usize> = (first..end).collect();
                    if p == points - 1 && i == n - 2 {
                        r.push(n - 1);
                    }
                    r
                };
                for j in range {
                    cols.push(j as LocalIndex);
                    let d = if i == j {
                        10.0
                    } else {
                        -1.0 / (1.0 + (i + 2 * j) as f64)
                    };
                    values.push(d);
                }
                rowptr.push(cols.len());
            }
            let a = Csr::new(n, n, rowptr, cols, values).unwrap();
            let x: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * i as f64).collect();
            let mut b = vec![0.0; n];
            a.mult(&x, &mut b)?;
            let mut pc = Ilu0::new();
            pc.setup(&a)?;
            let sizes = || pc.factors.groups.iter().map(|&(_, k)| k);
            assert!(sizes().all(|k| k <= MAX_GROUP) && (dof == 1) == sizes().all(|k| k == 1));
            let mut y = vec![0.0; n];
            pc.apply(&b, &mut y);
            for (yi, xi) in y.iter().zip(&x) {
                assert!((yi - xi).abs() < 1e-13, "dof {dof}: {yi} != {xi}");
            }
        }
        Ok(())
    }

    /// A 2-D five-point pattern with `dof` unknowns per point and dense couplings. Row 7 misses
    /// the first unknown of each neighbor, so its point has groups of several sizes.
    fn grid(nx: usize, dof: usize, seed: f64) -> Csr<f64> {
        let n = nx * nx * dof;
        let (mut rowptr, mut cols, mut values) = (vec![0], Vec::new(), Vec::new());
        for i in 0..n {
            let (p, (x, y)) = (i / dof, (i / dof % nx, i / dof / nx));
            let mut points = vec![p];
            if x > 0 {
                points.push(p - 1);
            }
            if x + 1 < nx {
                points.push(p + 1);
            }
            if y > 0 {
                points.push(p - nx);
            }
            if y + 1 < nx {
                points.push(p + nx);
            }
            points.sort();
            for q in points {
                for j in q * dof..(q + 1) * dof {
                    if i == 7 && q != p && j == q * dof {
                        continue;
                    }
                    let h = ((i * 31 + j * 17) as f64 * seed).sin();
                    cols.push(j as LocalIndex);
                    values.push(if i == j { 8.0 + h } else { h });
                }
            }
            rowptr.push(cols.len());
        }
        Csr::new(n, n, rowptr, cols, values).unwrap()
    }

    /// ILU(0) row by row and its solves, for reference.
    fn reference_ilu(a: &Csr<f64>, b: &[f64]) -> Vec<f64> {
        let (n, rowptr, cols) = (a.nrows(), a.rowptr(), a.col_indices());
        let diag: Vec<usize> = a
            .diagonal_positions()
            .into_iter()
            .map(Option::unwrap)
            .collect();
        let mut v = a.values().to_vec();
        let mut position = vec![usize::MAX; n];
        for i in 0..n {
            for k in rowptr[i]..rowptr[i + 1] {
                position[cols[k] as usize] = k;
            }
            for k in rowptr[i]..diag[i] {
                let j = cols[k] as usize;
                v[k] /= v[diag[j]];
                for p in diag[j] + 1..rowptr[j + 1] {
                    let q = position[cols[p] as usize];
                    if q != usize::MAX {
                        v[q] -= v[k] * v[p];
                    }
                }
            }
            for k in rowptr[i]..rowptr[i + 1] {
                position[cols[k] as usize] = usize::MAX;
            }
        }
        let mut y = b.to_vec();
        for i in 0..n {
            for k in rowptr[i]..diag[i] {
                y[i] -= v[k] * y[cols[k] as usize];
            }
        }
        for i in (0..n).rev() {
            for k in diag[i] + 1..rowptr[i + 1] {
                y[i] -= v[k] * y[cols[k] as usize];
            }
            y[i] /= v[diag[i]];
        }
        y
    }

    #[test]
    fn grouped_ilu_matches_rows() -> Result<()> {
        for dof in 1..=6 {
            let mut a = grid(4, dof, 0.7);
            let n = a.nrows();
            let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).cos()).collect();
            let mut pc = Ilu0::new();
            let mut y = vec![0.0; n];
            for seed in [0.7, 1.3] {
                // The second setup reuses the analysis of the pattern after one of another.
                a.values_mut().copy_from_slice(grid(4, dof, seed).values());
                if seed > 1.0 {
                    pc.setup(&grid(3, dof, seed))?;
                }
                pc.setup(&a)?;
                pc.apply(&b, &mut y);
                let r = reference_ilu(&a, &b);
                for (yi, ri) in y.iter().zip(&r) {
                    assert!((yi - ri).abs() <= 1e-13 * ri.abs().max(1.0), "{yi} != {ri}");
                }
                let mut fresh = vec![0.0; n];
                let mut other = Ilu0::new();
                other.setup(&a)?;
                other.apply(&b, &mut fresh);
                assert_eq!(y, fresh);
            }
            let sizes: std::collections::BTreeSet<usize> =
                pc.factors.groups.iter().map(|g| g.1).collect();
            assert!(dof < 3 || sizes.len() > 1, "dof {dof}: sizes {sizes:?}");
        }
        Ok(())
    }

    #[test]
    fn ilu_zero_pivot() {
        let a = Csr::new(
            2,
            2,
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![1.0, 1.0, 1.0, 1.0],
        )
        .unwrap();
        assert_eq!(
            Ilu0::new().setup(&a).unwrap_err().kind(),
            ErrorKind::ZeroPivot
        );
        let a = Csr::new(2, 2, vec![0, 1, 2], vec![1, 0], vec![1.0, 1.0]).unwrap();
        assert_eq!(
            Ilu0::new().setup(&a).unwrap_err().kind(),
            ErrorKind::ZeroPivot
        );
    }

    #[test]
    fn jacobi_replaces_zero_diagonal() -> Result<()> {
        let a = Csr::new(2, 2, vec![0, 1, 2], vec![0, 0], vec![4.0, 1.0]).unwrap();
        let mut pc = Jacobi::new();
        pc.setup(&a)?;
        let mut y = [0.0; 2];
        pc.apply(&[2.0, 3.0], &mut y);
        assert_eq!(y, [0.5, 3.0]);
        Ok(())
    }
}
