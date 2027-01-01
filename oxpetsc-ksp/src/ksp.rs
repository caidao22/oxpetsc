//! The Krylov solver object.

use crate::Hierarchy;
use crate::pc::{self, BlockPc, Built, Ilu0, Pc, PcType};
use crate::{Mg, NullSpace, Split};
use crate::{bicgstab, cg, gmres, minres, richardson};
use oxpetsc_core::{Comm, Options, RealScalar, Result, Scalar, bail, cfmt, ensure, log_event};
use oxpetsc_mat::{CsrMat, Operator};
use oxpetsc_vec::{NormType, Vector};
use std::sync::Arc;

/// The Krylov methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KspType {
    /// Conjugate gradients, for Hermitian positive definite matrices and preconditioners.
    Cg,
    /// BiCGStab with left preconditioning, for general matrices, with fixed memory and two
    /// products per iteration.
    Bicgstab,
    /// MINRES, for symmetric indefinite matrices with a positive definite preconditioner.
    Minres,
    /// Richardson iteration `x += scale B (b - A x)`; the scale is `-ksp_richardson_scale`.
    /// Its residual norm is the preconditioned one.
    Richardson,
    /// Restarted GMRES with left preconditioning and classical Gram-Schmidt.
    Gmres,
    /// Restarted flexible GMRES with right preconditioning, which may vary between iterations.
    /// Its residual norm is that of the unpreconditioned residual.
    Fgmres,
    /// One application of the preconditioner, as for a solver inside a preconditioner. Needs a
    /// zero initial guess.
    Preonly,
}

oxpetsc_core::option_choices!(KspType {
    "cg" => KspType::Cg,
    "bcgs" => KspType::Bicgstab,
    "minres" => KspType::Minres,
    "richardson" => KspType::Richardson,
    "gmres" => KspType::Gmres,
    "fgmres" => KspType::Fgmres,
    "preonly" => KspType::Preonly,
});

/// Why a solve stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvergedReason {
    /// The residual norm fell below `rtol` times the initial norm.
    ConvergedRtol,
    /// The residual norm fell below `atol`.
    ConvergedAtol,
    /// The method ran its fixed number of iterations, as `preonly` does.
    ConvergedIts,
    /// The iteration limit was reached.
    DivergedIts,
    /// The residual norm grew above `divtol` times the initial norm.
    DivergedDtol,
    /// The residual norm is not finite.
    DivergedNanOrInf,
    /// The method broke down.
    DivergedBreakdown,
    /// CG found that the preconditioner is not positive definite.
    DivergedIndefinitePc,
    /// CG found that the matrix is not positive definite.
    DivergedIndefiniteMat,
    /// GMRES met a zero Givens rotation.
    DivergedNull,
}

impl ConvergedReason {
    /// Whether the solve converged.
    pub fn converged(self) -> bool {
        matches!(
            self,
            ConvergedReason::ConvergedRtol
                | ConvergedReason::ConvergedAtol
                | ConvergedReason::ConvergedIts
        )
    }

    /// PETSc's name for the reason, as in `CONVERGED_RTOL`.
    pub fn name(self) -> &'static str {
        match self {
            ConvergedReason::ConvergedRtol => "CONVERGED_RTOL",
            ConvergedReason::ConvergedAtol => "CONVERGED_ATOL",
            ConvergedReason::ConvergedIts => "CONVERGED_ITS",
            ConvergedReason::DivergedIts => "DIVERGED_ITS",
            ConvergedReason::DivergedDtol => "DIVERGED_DTOL",
            ConvergedReason::DivergedNanOrInf => "DIVERGED_NANORINF",
            ConvergedReason::DivergedBreakdown => "DIVERGED_BREAKDOWN",
            ConvergedReason::DivergedIndefinitePc => "DIVERGED_INDEFINITE_PC",
            ConvergedReason::DivergedIndefiniteMat => "DIVERGED_INDEFINITE_MAT",
            ConvergedReason::DivergedNull => "DIVERGED_NULL",
        }
    }
}

impl std::fmt::Display for ConvergedReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The outcome of a solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveInfo {
    /// Why the solve stopped.
    pub reason: ConvergedReason,
    /// The number of iterations.
    pub iterations: usize,
    /// The last residual norm the method computed, in its norm: the preconditioned residual
    /// for CG and GMRES, the unpreconditioned residual for FGMRES.
    pub residual_norm: f64,
}

/// A function of the iteration number and the residual norm that decides whether to stop; see
/// [`Ksp::set_convergence_test`].
type StopTest = Box<dyn FnMut(usize, f64) -> Option<ConvergedReason> + Send>;
/// A function of the iteration number and the residual norm; see [`Ksp::set_monitor_fn`].
type MonitorFn = Box<dyn FnMut(usize, f64) + Send>;

/// A Krylov solver for `A x = b` (PETSc's `KSP`).
///
/// The defaults are GMRES(30), `rtol = 1e-5`, `atol = 1e-50`, `divtol = 1e5`, 10000 iterations,
/// and ILU(0) on the diagonal block of each process.
///
/// # Examples
///
/// CG with Jacobi preconditioning for the 1D Laplacian. The options `-ksp_type cg -pc_type
/// jacobi` select the same through [`Ksp::set_from_options`].
///
/// ```
/// use oxpetsc_core::Comm;
/// use oxpetsc_ksp::{BlockPc, Jacobi, Ksp, KspType};
/// use oxpetsc_mat::MatBuilder;
/// use oxpetsc_vec::{Layout, Vector};
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let comm = Comm::serial();
/// let n = 100;
/// let layout = Layout::from_global(&comm, n)?;
/// let mut builder = MatBuilder::square(&layout);
/// for i in 0..n {
///     builder.add(i, i, 2.0)?;
///     if i > 0 {
///         builder.add(i, i - 1, -1.0)?;
///         builder.add(i - 1, i, -1.0)?;
///     }
/// }
/// let a = builder.assemble()?;
/// let mut b = Vector::new(&layout);
/// b.set(1.0);
/// let mut x = Vector::new(&layout);
///
/// let mut ksp = Ksp::new(&comm);
/// ksp.set_type(KspType::Cg).set_rtol(1e-10)?;
/// ksp.set_pc(Box::new(BlockPc::new(Box::new(Jacobi::new()))));
/// let info = ksp.solve(&a, &b, &mut x)?;
/// assert!(info.reason.converged());
/// assert!(info.iterations <= 50);
/// # Ok(())
/// # }
/// ```
pub struct Ksp<T: Scalar> {
    comm: Comm,
    prefix: String,
    ksp_type: KspType,
    rtol: f64,
    atol: f64,
    divtol: f64,
    max_it: usize,
    restart: usize,
    richardson_scale: f64,
    guess_nonzero: bool,
    error_if_not_converged: bool,
    monitor: bool,
    print_reason: bool,
    tab_level: usize,
    stop_test: Option<StopTest>,
    monitor_fn: Option<MonitorFn>,
    pc: Built<T>,
    pc_from_user: bool,
    pc_default: PcType,
    pc_config: pc::PcConfig,
    // The preconditioner matrix and the operator, as matrix and state, of the last setup.
    pc_key: Option<[(u64, u64); 2]>,
    splits: Option<Arc<[Split]>>,
    hierarchy: Option<Arc<dyn Hierarchy<T>>>,
    null_space: Option<Arc<NullSpace<T>>>,
    near_null_space: Option<Arc<NullSpace<T>>>,
    transpose_null_space: Option<Arc<NullSpace<T>>>,
    // b with the transpose null space removed.
    projected: Option<Vector<T>>,
    // Work vectors, kept across solves with the same layout.
    work: Vec<Vector<T>>,
}

impl<T: Scalar> Ksp<T> {
    /// Creates a solver with the default settings.
    pub fn new(comm: &Comm) -> Self {
        Ksp {
            comm: comm.clone(),
            prefix: String::new(),
            ksp_type: KspType::Gmres,
            rtol: 1e-5,
            atol: 1e-50,
            divtol: 1e5,
            max_it: 10000,
            restart: 30,
            richardson_scale: 1.0,
            guess_nonzero: false,
            error_if_not_converged: false,
            monitor: false,
            print_reason: false,
            tab_level: 0,
            stop_test: None,
            monitor_fn: None,
            pc: Built::Other(Box::new(BlockPc::new(Box::new(Ilu0::new())))),
            pc_from_user: false,
            pc_default: pc::default_type(comm),
            pc_config: pc::PcConfig::default(),
            pc_key: None,
            splits: None,
            hierarchy: None,
            null_space: None,
            near_null_space: None,
            transpose_null_space: None,
            projected: None,
            work: Vec::new(),
        }
    }

    /// Sets the prefix of the options [`Ksp::set_from_options`] reads, as in `-sub_ksp_type`.
    pub fn set_options_prefix(&mut self, prefix: &str) -> &mut Self {
        self.prefix = prefix.trim_start_matches('-').to_owned();
        self
    }

    /// Sets the Krylov method.
    pub fn set_type(&mut self, ksp_type: KspType) -> &mut Self {
        self.ksp_type = ksp_type;
        self
    }

    /// The relative tolerance.
    pub fn rtol(&self) -> f64 {
        self.rtol
    }

    /// Sets the relative tolerance, in `[0, 1)`.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if `rtol` is not in `[0, 1)`.
    #[track_caller]
    pub fn set_rtol(&mut self, rtol: f64) -> Result<&mut Self> {
        ensure!(
            (0.0..1.0).contains(&rtol),
            ArgWrong,
            "rtol {rtol} is not in [0, 1)"
        );
        self.rtol = rtol;
        Ok(self)
    }

    /// Sets the absolute tolerance, at least 0.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if `atol` is negative.
    #[track_caller]
    pub fn set_atol(&mut self, atol: f64) -> Result<&mut Self> {
        ensure!(atol >= 0.0, ArgWrong, "atol {atol} is negative");
        self.atol = atol;
        Ok(self)
    }

    /// Sets the divergence tolerance, relative to the initial residual norm.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if `divtol` is less than 1.
    #[track_caller]
    pub fn set_divtol(&mut self, divtol: f64) -> Result<&mut Self> {
        ensure!(divtol >= 1.0, ArgWrong, "divtol {divtol} is less than 1");
        self.divtol = divtol;
        Ok(self)
    }

    /// Sets the iteration limit.
    pub fn set_max_it(&mut self, max_it: usize) -> &mut Self {
        self.max_it = max_it;
        self
    }

    /// Sets the GMRES restart length, at least 1.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if `restart` is 0.
    #[track_caller]
    pub fn set_gmres_restart(&mut self, restart: usize) -> Result<&mut Self> {
        ensure!(
            restart >= 1,
            ArgWrong,
            "the GMRES restart must be at least 1"
        );
        self.restart = restart;
        Ok(self)
    }

    /// Sets the scale of [`KspType::Richardson`], which must be positive and finite.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if `scale` is not positive and finite.
    #[track_caller]
    pub fn set_richardson_scale(&mut self, scale: f64) -> Result<&mut Self> {
        ensure!(
            scale > 0.0 && scale.is_finite(),
            ArgWrong,
            "the Richardson scale must be positive and finite"
        );
        self.richardson_scale = scale;
        Ok(self)
    }

    /// Uses the entries of `x` given to the solve as the initial guess, instead of zero.
    pub fn set_initial_guess_nonzero(&mut self, nonzero: bool) -> &mut Self {
        self.guess_nonzero = nonzero;
        self
    }

    /// Makes a solve that does not converge return an error of kind
    /// [`NotConverged`](oxpetsc_core::ErrorKind::NotConverged).
    pub fn set_error_if_not_converged(&mut self, error: bool) -> &mut Self {
        self.error_if_not_converged = error;
        self
    }

    /// Prints the residual norm of every iteration on rank 0.
    pub fn set_monitor(&mut self, monitor: bool) -> &mut Self {
        self.monitor = monitor;
        self
    }

    /// Calls `f(iteration, residual_norm)` at every iteration, from iteration 0, on every process.
    /// The norm is the one the method tests, the same on all processes. Replaces an earlier
    /// function; `-ksp_monitor` still prints.
    pub fn set_monitor_fn(&mut self, f: impl FnMut(usize, f64) + Send + 'static) -> &mut Self {
        self.monitor_fn = Some(Box::new(f));
        self
    }

    /// Stops the solve when `f(iteration, residual_norm)` returns a reason, at every iteration
    /// from iteration 0. It runs after the default test (`rtol`, `atol`, `divtol`, NaN) and
    /// the iteration limit, so it can add a stop but not hide one; to use it alone, set `rtol` to
    /// zero. It runs on every process and must return the same on all of them, as a function
    /// of the norm does. Replaces an earlier function.
    pub fn set_convergence_test(
        &mut self,
        f: impl FnMut(usize, f64) -> Option<ConvergedReason> + Send + 'static,
    ) -> &mut Self {
        self.stop_test = Some(Box::new(f));
        self
    }

    /// Removes the functions of [`Ksp::set_monitor_fn`] and [`Ksp::set_convergence_test`].
    pub fn clear_hooks(&mut self) -> &mut Self {
        self.stop_test = None;
        self.monitor_fn = None;
        self
    }

    /// Indents the monitor and converged-reason output by two spaces per level, as for a solver
    /// inside another solver.
    pub fn set_tab_level(&mut self, level: usize) -> &mut Self {
        self.tab_level = level;
        self
    }

    /// Replaces the preconditioner. [`Ksp::set_from_options`] keeps it.
    pub fn set_pc(&mut self, pc: Box<dyn Pc<T>>) -> &mut Self {
        self.pc = Built::Other(pc);
        self.pc_from_user = true;
        self.pc_key = None;
        self
    }

    /// Gives multigrid (`-pc_type mg`) its levels. Unless [`Ksp::set_pc`] was called, the
    /// preconditioner is built again with them.
    ///
    /// # Errors
    ///
    /// As [`Ksp::set_from_options`] for building the preconditioner.
    pub fn set_hierarchy(&mut self, hierarchy: Arc<dyn Hierarchy<T>>) -> Result<&mut Self> {
        self.hierarchy = Some(hierarchy);
        if !self.pc_from_user {
            self.pc = self
                .pc_config
                .build(&self.comm, self.pc_default, self.hierarchy.as_ref())?;
            self.pc_key = None;
        }
        Ok(self)
    }

    /// Gives the null space of a singular operator, or `None`. With left preconditioning (CG
    /// and GMRES, not FGMRES), it is removed from each preconditioned vector, as in PETSc, and
    /// multigrid keeps the coarsest level solvable. The preconditioner is set up again.
    pub fn set_null_space(&mut self, null_space: Option<NullSpace<T>>) -> &mut Self {
        self.null_space = null_space.map(Arc::new);
        self.pc_key = None;
        self
    }

    /// Gives the null space of the transposed operator, or `None`: each solve removes it from
    /// the right-hand side, so that a singular system becomes consistent. For a symmetric
    /// operator it is the null space.
    pub fn set_transpose_null_space(&mut self, null_space: Option<NullSpace<T>>) -> &mut Self {
        self.transpose_null_space = null_space.map(Arc::new);
        self
    }

    /// Gives vectors the operator nearly annihilates, such as the rigid-body modes of
    /// elasticity, or `None`. Smoothed aggregation (`-pc_type sa`) keeps them in its coarse
    /// spaces; it uses the constants without them. The preconditioner is set up again.
    pub fn set_near_null_space(&mut self, near_null: Option<NullSpace<T>>) -> &mut Self {
        self.near_null_space = near_null.map(Arc::new);
        self.pc_key = None;
        self
    }

    /// Gives the fields of the unknowns, or `None`, for a field split preconditioner
    /// (`-pc_type fieldsplit`). The preconditioner is set up again.
    pub fn set_splits(&mut self, splits: Option<Vec<Split>>) -> &mut Self {
        self.splits = splits.map(Arc::from);
        self.pc_key = None;
        self
    }

    /// The null space, from [`Ksp::set_null_space`].
    pub fn null_space(&self) -> Option<&NullSpace<T>> {
        self.null_space.as_deref()
    }

    /// The preconditioner.
    pub fn pc(&self) -> &dyn Pc<T> {
        &*self.pc
    }

    /// The multigrid preconditioner, if the options or the default chose it.
    pub fn mg(&self) -> Option<&Mg<T>> {
        match &self.pc {
            Built::Mg(m) => Some(m),
            Built::Other(_) => None,
        }
    }

    /// The multigrid preconditioner, as [`Ksp::mg`], to change, as with [`Mg::set_operators`].
    /// The next solve sets it up again. [`Ksp::set_from_options`] and [`Ksp::set_hierarchy`]
    /// build a new one, without the changes.
    pub fn mg_mut(&mut self) -> Option<&mut Mg<T>> {
        match &mut self.pc {
            Built::Mg(m) => {
                self.pc_key = None;
                Some(m)
            }
            Built::Other(_) => None,
        }
    }

    /// Reads the KSP options and, unless [`Ksp::set_pc`] was called, the PC options, listed in
    /// the [crate documentation](crate#options).
    ///
    /// # Errors
    ///
    /// - `Options` if an option has an invalid value, or if `-sub_pc_type` is `bjacobi`.
    /// - `ArgWrong` if a tolerance or the restart length is out of range.
    /// - `Unsupported` if `-pc_type ilu` is given on more than one process.
    pub fn set_from_options(&mut self, options: &Options) -> Result<()> {
        let o = options.with_prefix(&self.prefix);
        o.section("Krylov solver (KSP)");
        self.ksp_type = o.read("ksp_type", self.ksp_type, "Krylov method")?;
        let rtol = "relative decrease in the residual norm for convergence";
        self.set_rtol(o.read("ksp_rtol", self.rtol, rtol)?)?;
        let atol = "residual norm for convergence";
        self.set_atol(o.read("ksp_atol", self.atol, atol)?)?;
        let divtol = "residual norm growth, relative to the initial norm, for divergence";
        self.set_divtol(o.read("ksp_divtol", self.divtol, divtol)?)?;
        self.max_it = o.read("ksp_max_it", self.max_it, "maximum number of iterations")?;
        let restart = "GMRES and FGMRES iterations before a restart";
        self.set_gmres_restart(o.read("ksp_gmres_restart", self.restart, restart)?)?;
        let scale = "the scale of Richardson iterations";
        let scale = o.read("ksp_richardson_scale", self.richardson_scale, scale)?;
        self.set_richardson_scale(scale)?;
        self.guess_nonzero = o.read(
            "ksp_initial_guess_nonzero",
            self.guess_nonzero,
            "start from the given x instead of zero",
        )?;
        self.error_if_not_converged = o.read(
            "ksp_error_if_not_converged",
            self.error_if_not_converged,
            "return an error if the solve does not converge",
        )?;
        let monitor = "print the residual norm of each iteration";
        self.monitor = o.read("ksp_monitor", self.monitor, monitor)?;
        let reason = "print why the solve stopped";
        self.print_reason = o.read("ksp_converged_reason", self.print_reason, reason)?;
        if !self.pc_from_user {
            self.pc_config = pc::PcConfig::read(&o)?;
            self.pc = self
                .pc_config
                .build(&self.comm, self.pc_default, self.hierarchy.as_ref())?;
            self.pc_key = None;
        }
        Ok(())
    }

    /// Sets the preconditioner type used when `-pc_type` is not given, `None` for the built-in
    /// default: ILU(0) on one process and block Jacobi with ILU(0) on more. Unless
    /// [`Ksp::set_pc`] was called, the preconditioner changes to it now.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the type is ILU(0) on more than one process.
    pub fn set_default_pc_type(&mut self, ty: Option<PcType>) -> Result<&mut Self> {
        let ty = ty.unwrap_or_else(|| pc::default_type(&self.comm));
        if ty != self.pc_default {
            self.pc_default = ty;
            if !self.pc_from_user {
                self.pc = self
                    .pc_config
                    .build(&self.comm, ty, self.hierarchy.as_ref())?;
                self.pc_key = None;
            }
        }
        Ok(self)
    }

    /// Solves `A x = b`, preconditioning with `A`. Collective.
    ///
    /// # Errors
    ///
    /// As [`Ksp::solve_with`].
    pub fn solve(&mut self, a: &CsrMat<T>, b: &Vector<T>, x: &mut Vector<T>) -> Result<SolveInfo> {
        self.solve_with(a, Some(a), b, x)
    }

    /// Solves `op x = b`, building the preconditioner from `pmat`. Collective.
    ///
    /// The preconditioner is rebuilt when `pmat` is a different matrix, or the same matrix with
    /// changed values, than in the previous solve. Without `pmat`, as for a matrix-free operator,
    /// the preconditioner must need no matrix, as `-pc_type none`.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the operator is not square or `pmat`, `b`, and `x` do not share its
    ///   layout.
    /// - `ArgWrong` if `pmat` is `None` and the preconditioner needs a matrix.
    /// - `ZeroPivot` if the preconditioner setup fails on this process.
    /// - `Remote` if the setup fails on another process.
    /// - `NotConverged` if the solve does not converge and [`Ksp::set_error_if_not_converged`] is
    ///   set.
    /// - Errors that `op` returns.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn solve_with(
        &mut self,
        op: &dyn Operator<T>,
        pmat: Option<&CsrMat<T>>,
        b: &Vector<T>,
        x: &mut Vector<T>,
    ) -> Result<SolveInfo> {
        ensure!(
            op.rows().same(op.cols())
                && pmat.is_none_or(|p| op.rows().same(p.rows()))
                && op.rows().same(b.layout())
                && op.rows().same(x.layout()),
            Incompatible,
            "the operator, the preconditioner matrix, b, and x need the same square layout"
        );
        ensure!(
            [
                &self.null_space,
                &self.near_null_space,
                &self.transpose_null_space
            ]
            .iter()
            .all(|n| n.as_ref().is_none_or(|n| n.layout().same(b.layout()))),
            Incompatible,
            "the null space does not have the layout of the operator"
        );
        ensure!(
            self.ksp_type != KspType::Preonly || !self.guess_nonzero,
            ArgWrong,
            "ksp_type preonly applies the preconditioner once and needs a zero initial guess"
        );
        self.pc.set_null_space(self.null_space.clone());
        self.pc.set_near_null_space(self.near_null_space.clone());
        self.pc.set_splits(self.splits.clone());
        self.pc
            .set_nesting(self.tab_level, self.error_if_not_converged);
        match pmat {
            Some(pmat) => {
                let amat = op.as_csr();
                let key = [
                    (pmat.id(), pmat.state()),
                    amat.map_or((0, 0), |a| (a.id(), a.state())),
                ];
                if self.pc_key != Some(key) {
                    self.pc_key = None;
                    self.pc.setup_with(amat, pmat)?;
                    self.pc_key = Some(key);
                }
            }
            None => {
                self.pc_key = None;
                self.pc.setup_without_matrix(op.rows())?;
            }
        }
        let _e = log_event!("KSPSolve");
        let b = match &self.transpose_null_space {
            Some(ns) => {
                let p = self.projected.get_or_insert_with(|| b.duplicate());
                if !p.layout().same(b.layout()) {
                    *p = b.duplicate();
                }
                p.copy_from(b)?;
                ns.remove(p)?;
                &*p
            }
            None => b,
        };
        if self
            .work
            .first()
            .is_some_and(|w| !w.layout().same(b.layout()))
        {
            self.work.clear();
        }
        let initial_norm = if self.guess_nonzero {
            // The norm of b in the norm the method tests.
            if self.ksp_type == KspType::Fgmres {
                Some(b.norm(NormType::Two)?.to_f64())
            } else {
                let [z] = work(&mut self.work, b);
                self.pc.apply(b, z)?;
                if let Some(ns) = &self.null_space {
                    ns.remove(z)?;
                }
                Some(z.norm(NormType::Two)?.to_f64())
            }
        } else {
            x.set(T::zero());
            None
        };
        let mut ctx = Context {
            op,
            pc: &*self.pc,
            null_space: self.null_space.as_deref(),
            max_it: self.max_it,
            guess_zero: !self.guess_nonzero,
            monitor: self.monitor && self.comm.rank() == 0,
            indent: 2 * self.tab_level,
            rtol: self.rtol,
            atol: self.atol,
            divtol: self.divtol,
            initial_norm,
            rnorm0: 0.0,
            ttol: 0.0,
            stop_test: self.stop_test.as_mut(),
            monitor_fn: self.monitor_fn.as_mut(),
        };
        let info = match self.ksp_type {
            KspType::Cg => cg::solve(&mut ctx, &mut self.work, b, x)?,
            KspType::Bicgstab => bicgstab::solve(&mut ctx, &mut self.work, b, x)?,
            KspType::Minres => minres::solve(&mut ctx, &mut self.work, b, x)?,
            KspType::Richardson => {
                richardson::solve(&mut ctx, &mut self.work, self.richardson_scale, b, x)?
            }
            KspType::Gmres => gmres::solve(&mut ctx, &mut self.work, self.restart, false, b, x)?,
            KspType::Fgmres => gmres::solve(&mut ctx, &mut self.work, self.restart, true, b, x)?,
            KspType::Preonly => preonly(&mut ctx, &mut self.work, self.monitor, b, x)?,
        };
        if self.print_reason && self.comm.rank() == 0 {
            let solve = match self.prefix.trim_end_matches('_') {
                "" => "Linear solve".to_owned(),
                p => format!("Linear {p} solve"),
            };
            let outcome = if info.reason.converged() {
                "converged"
            } else {
                "did not converge"
            };
            println!(
                "{:indent$}{solve} {outcome} due to {} iterations {}",
                "",
                info.reason,
                info.iterations,
                indent = 2 * (self.tab_level + 1)
            );
        }
        if self.error_if_not_converged && !info.reason.converged() {
            bail!(
                NotConverged,
                "the linear solve did not converge due to {} after {} iterations",
                info.reason,
                info.iterations
            );
        }
        Ok(info)
    }
}

impl<T: Scalar> std::fmt::Debug for Ksp<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ksp")
            .field("prefix", &self.prefix)
            .field("ksp_type", &self.ksp_type)
            .field("rtol", &self.rtol)
            .field("atol", &self.atol)
            .field("divtol", &self.divtol)
            .field("max_it", &self.max_it)
            .finish_non_exhaustive()
    }
}

/// `ksp_type preonly`: `x = B b` without the null space. Monitoring prints the norms of `b` and
/// of the true residual, as PETSc does.
fn preonly<T: Scalar>(
    ctx: &mut Context<'_, T>,
    pool: &mut Vec<Vector<T>>,
    monitor: bool,
    b: &Vector<T>,
    x: &mut Vector<T>,
) -> Result<SolveInfo> {
    if monitor {
        ctx.monitor(0, b.norm(NormType::Two)?.to_f64());
    }
    ctx.precondition(b, x)?;
    let mut residual_norm = 0.0;
    if monitor {
        let [r] = work(pool, b);
        ctx.op.apply(x, r)?;
        r.aypx(-T::one(), b)?;
        residual_norm = r.norm(NormType::Two)?.to_f64();
        ctx.monitor(1, residual_norm);
    }
    Ok(SolveInfo {
        reason: ConvergedReason::ConvergedIts,
        iterations: 1,
        residual_norm,
    })
}

/// What a Krylov method needs during one solve.
pub(crate) struct Context<'a, T: Scalar> {
    pub op: &'a dyn Operator<T>,
    pub pc: &'a dyn Pc<T>,
    // Removed from each preconditioned vector of left-preconditioned methods.
    pub null_space: Option<&'a NullSpace<T>>,
    pub max_it: usize,
    pub guess_zero: bool,
    monitor: bool,
    indent: usize,
    rtol: f64,
    atol: f64,
    divtol: f64,
    initial_norm: Option<f64>,
    rnorm0: f64,
    ttol: f64,
    stop_test: Option<&'a mut StopTest>,
    monitor_fn: Option<&'a mut MonitorFn>,
}

impl<'a, T: Scalar> Context<'a, T> {
    /// A context for a solve from a zero guess without monitoring, with PETSc's default
    /// absolute and divergence tolerances.
    pub fn new(op: &'a dyn Operator<T>, pc: &'a dyn Pc<T>, max_it: usize, rtol: f64) -> Self {
        Context {
            op,
            pc,
            null_space: None,
            max_it,
            guess_zero: true,
            monitor: false,
            indent: 0,
            rtol,
            atol: 1e-50,
            divtol: 1e5,
            initial_norm: None,
            rnorm0: 0.0,
            ttol: 0.0,
            stop_test: None,
            monitor_fn: None,
        }
    }

    /// Prints the residual norm of iteration `n` if monitoring.
    pub fn monitor(&mut self, n: usize, rnorm: f64) {
        if let Some(f) = self.monitor_fn.as_mut() {
            f(n, rnorm);
        }
        if self.monitor {
            println!(
                "{:indent$}{n:3} KSP Residual norm {}",
                "",
                cfmt::fmt_e(rnorm, 12),
                indent = self.indent
            );
        }
    }

    /// PETSc's default convergence test. With a nonzero initial guess, tolerances are relative
    /// to the norm of the right-hand side, preconditioned for left-preconditioned methods.
    pub fn test(&mut self, n: usize, rnorm: f64) -> Option<ConvergedReason> {
        let reason = self.default_test(n, rnorm);
        match self.stop_test.as_mut() {
            Some(f) => {
                let custom = f(n, rnorm);
                reason.or(custom)
            }
            None => reason,
        }
    }

    fn default_test(&mut self, n: usize, rnorm: f64) -> Option<ConvergedReason> {
        if n == 0 {
            self.rnorm0 = match self.initial_norm {
                Some(s) if s != 0.0 => s,
                _ => rnorm,
            };
            self.ttol = (self.rtol * self.rnorm0).max(self.atol);
        }
        if !rnorm.is_finite() {
            Some(ConvergedReason::DivergedNanOrInf)
        } else if rnorm <= self.ttol {
            Some(if rnorm < self.atol {
                ConvergedReason::ConvergedAtol
            } else {
                ConvergedReason::ConvergedRtol
            })
        } else if rnorm >= self.divtol * self.rnorm0 {
            Some(ConvergedReason::DivergedDtol)
        } else {
            None
        }
    }

    /// `y = B x` for left preconditioning, without the null space.
    pub fn precondition(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        self.pc.apply(x, y)?;
        match self.null_space {
            Some(ns) => ns.remove(y),
            None => Ok(()),
        }
    }

    /// `y = B A x`, without the null space, with `t` as workspace.
    pub fn apply_ba(&self, x: &Vector<T>, y: &mut Vector<T>, t: &mut Vector<T>) -> Result<()> {
        self.op.apply(x, t)?;
        self.precondition(t, y)
    }
}

/// The first `N` vectors of `pool`, created like `like` where missing.
pub(crate) fn work<'a, T: Scalar, const N: usize>(
    pool: &'a mut Vec<Vector<T>>,
    like: &Vector<T>,
) -> &'a mut [Vector<T>; N] {
    while pool.len() < N {
        pool.push(like.duplicate());
    }
    (&mut pool[..N])
        .try_into()
        .expect("the pool holds N vectors")
}

/// The real part as `f64`.
pub(crate) fn re<T: Scalar>(x: T) -> f64 {
    x.re().to_f64()
}

#[cfg(test)]
mod hook_tests {
    use super::*;
    use oxpetsc_mat::MatBuilder;
    use oxpetsc_vec::{Layout, Vector};
    use std::sync::{Arc, Mutex};

    fn laplacian(comm: &Comm, n: i64) -> (oxpetsc_mat::CsrMat<f64>, Vector<f64>, Arc<Layout>) {
        let layout = Layout::from_global(comm, n).unwrap();
        let mut builder = MatBuilder::square(&layout);
        for i in 0..n {
            builder.add(i, i, 2.0).unwrap();
            if i > 0 {
                builder.add(i, i - 1, -1.0).unwrap();
                builder.add(i - 1, i, -1.0).unwrap();
            }
        }
        let a = builder.assemble().unwrap();
        let mut b = Vector::new(&layout);
        b.set(1.0);
        (a, b, layout)
    }

    /// The relative true residual of `A x = b`.
    fn true_residual(a: &oxpetsc_mat::CsrMat<f64>, b: &Vector<f64>, x: &Vector<f64>) -> f64 {
        let mut r = b.duplicate();
        a.mult(x, &mut r).unwrap();
        r.aypx(-1.0, b).unwrap();
        r.norm(NormType::Two).unwrap() / b.norm(NormType::Two).unwrap()
    }

    #[test]
    fn bicgstab_solves_a_nonsymmetric_matrix() {
        let comm = Comm::serial();
        let n = 60;
        let layout = Layout::from_global(&comm, n).unwrap();
        let mut builder = MatBuilder::square(&layout);
        for i in 0..n {
            builder.add(i, i, 2.0).unwrap();
            if i > 0 {
                builder.add(i, i - 1, -1.3).unwrap();
            }
            if i + 1 < n {
                builder.add(i, i + 1, -0.7).unwrap();
            }
        }
        let a = builder.assemble().unwrap();
        let mut b = Vector::new(&layout);
        b.set(1.0);
        let mut x = Vector::new(&layout);
        let mut ksp = Ksp::new(&comm);
        ksp.set_type(KspType::Bicgstab).set_rtol(1e-10).unwrap();
        let info = ksp.solve(&a, &b, &mut x).unwrap();
        assert!(info.reason.converged());
        assert!(true_residual(&a, &b, &x) < 1e-8);
    }

    #[test]
    fn minres_solves_a_symmetric_indefinite_matrix() {
        let comm = Comm::serial();
        let n = 60;
        let layout = Layout::from_global(&comm, n).unwrap();
        let mut builder = MatBuilder::square(&layout);
        for i in 0..n {
            // The eigenvalues 0.3 - 2 cos(k pi / 61) take both signs.
            builder.add(i, i, 0.3).unwrap();
            if i > 0 {
                builder.add(i, i - 1, -1.0).unwrap();
                builder.add(i - 1, i, -1.0).unwrap();
            }
        }
        let a = builder.assemble().unwrap();
        let mut b = Vector::new(&layout);
        b.set(1.0);
        let mut x = Vector::new(&layout);
        let mut ksp = Ksp::new(&comm);
        ksp.set_type(KspType::Minres).set_rtol(1e-10).unwrap();
        ksp.set_pc(Box::new(crate::BlockPc::new(Box::new(crate::PcNone))));
        let info = ksp.solve(&a, &b, &mut x).unwrap();
        assert!(info.reason.converged());
        assert!(true_residual(&a, &b, &x) < 1e-8);
    }

    #[test]
    fn richardson_converges_with_a_damped_scale() {
        let comm = Comm::serial();
        let (a, b, layout) = laplacian(&comm, 20);
        let mut x = Vector::new(&layout);
        let mut ksp = Ksp::new(&comm);
        ksp.set_type(KspType::Richardson).set_rtol(1e-6).unwrap();
        ksp.set_max_it(20000);
        ksp.set_richardson_scale(0.5).unwrap();
        ksp.set_pc(Box::new(crate::BlockPc::new(Box::new(crate::PcNone))));
        let info = ksp.solve(&a, &b, &mut x).unwrap();
        assert!(info.reason.converged());
        assert!(true_residual(&a, &b, &x) < 1e-5);
        assert!(ksp.set_richardson_scale(0.0).is_err());
    }

    #[test]
    fn sor_preconditions_cg() {
        let comm = Comm::serial();
        let (a, b, layout) = laplacian(&comm, 200);
        let mut iterations = Vec::new();
        for sweeps in [1, 4] {
            let mut x = Vector::new(&layout);
            let mut ksp = Ksp::new(&comm);
            ksp.set_type(KspType::Cg).set_rtol(1e-8).unwrap();
            ksp.set_pc(Box::new(crate::Sor::new(sweeps)));
            let info = ksp.solve(&a, &b, &mut x).unwrap();
            assert!(info.reason.converged());
            assert!(true_residual(&a, &b, &x) < 1e-5);
            iterations.push(info.iterations);
        }
        assert!(iterations[1] < iterations[0]);
    }

    #[test]
    fn monitor_sees_every_iteration() {
        let comm = Comm::serial();
        let (a, b, layout) = laplacian(&comm, 50);
        let mut x = Vector::new(&layout);
        let history = Arc::new(Mutex::new(Vec::new()));
        let h = history.clone();
        let mut ksp = Ksp::new(&comm);
        ksp.set_type(KspType::Cg).set_rtol(1e-8).unwrap();
        ksp.set_monitor_fn(move |n, r| h.lock().unwrap().push((n, r)));
        let info = ksp.solve(&a, &b, &mut x).unwrap();
        let h = history.lock().unwrap();
        assert_eq!(h.len(), info.iterations + 1);
        assert!(h.iter().enumerate().all(|(i, &(n, _))| n == i));
        assert_eq!(h.last().unwrap().1, info.residual_norm);
    }

    #[test]
    fn custom_test_adds_a_stop_after_the_default_rule() {
        let comm = Comm::serial();
        let (a, b, layout) = laplacian(&comm, 50);
        let mut x = Vector::new(&layout);
        let mut ksp = Ksp::new(&comm);
        ksp.set_type(KspType::Cg).set_rtol(1e-12).unwrap();
        ksp.set_pc(Box::new(crate::BlockPc::new(
            Box::new(crate::Jacobi::new()),
        )));
        ksp.set_convergence_test(|n, _| (n == 3).then_some(ConvergedReason::ConvergedRtol));
        let info = ksp.solve(&a, &b, &mut x).unwrap();
        assert_eq!(info.iterations, 3);
        assert!(info.reason.converged());

        // Cleared, the default rule runs alone.
        ksp.clear_hooks();
        x.set(0.0);
        let info = ksp.solve(&a, &b, &mut x).unwrap();
        assert!(info.iterations > 3);
    }
}
