//! The nonlinear solver object: Newton's method with a line search (PETSc's `SNESNEWTONLS`).

use crate::forcing::EisenstatWalker;
use crate::linesearch::{LineSearch, LineSearchReason, Problem, Vectors};
use crate::mffd::{Mffd, MffdParams, Residual};
use crate::problem::{JacobianMethod, NonlinearProblem};
use crate::trust::{Failure, TrustRegion};
use oxpetsc_core::{Comm, Options, RealScalar, Result, Scalar, bail, cfmt, ensure, log_event};
use oxpetsc_ksp::mg::CoarseOperators;
use oxpetsc_ksp::{Ksp, PcType};
use oxpetsc_mat::{CsrMat, FdColoring, FdStep, Operator};
use oxpetsc_vec::{Layout, NormType, Vector};
use std::cell::Cell;
use std::sync::Arc;

/// Why a nonlinear solve stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnesConvergedReason {
    /// The function norm fell below `atol`.
    ConvergedFnormAbs,
    /// The function norm fell below `rtol` times the initial norm.
    ConvergedFnormRelative,
    /// The step fell below `stol` times the norm of the solution.
    ConvergedSnormRelative,
    /// The number of function evaluations reached its limit.
    DivergedFunctionCount,
    /// A linear solve failed.
    DivergedLinearSolve,
    /// The function norm is not finite.
    DivergedFunctionNanOrInf,
    /// The iteration limit was reached.
    DivergedMaxIt,
    /// The line search failed.
    DivergedLineSearch,
    /// The function norm grew above `divtol` times the initial norm.
    DivergedDtol,
    /// The trust region shrank below its minimum radius.
    DivergedTrDelta,
}

impl SnesConvergedReason {
    /// Whether the solve converged.
    pub fn converged(self) -> bool {
        matches!(
            self,
            SnesConvergedReason::ConvergedFnormAbs
                | SnesConvergedReason::ConvergedFnormRelative
                | SnesConvergedReason::ConvergedSnormRelative
        )
    }

    /// PETSc's name for the reason, as in `CONVERGED_FNORM_RELATIVE`.
    pub fn name(self) -> &'static str {
        match self {
            SnesConvergedReason::ConvergedFnormAbs => "CONVERGED_FNORM_ABS",
            SnesConvergedReason::ConvergedFnormRelative => "CONVERGED_FNORM_RELATIVE",
            SnesConvergedReason::ConvergedSnormRelative => "CONVERGED_SNORM_RELATIVE",
            SnesConvergedReason::DivergedFunctionCount => "DIVERGED_FUNCTION_COUNT",
            SnesConvergedReason::DivergedLinearSolve => "DIVERGED_LINEAR_SOLVE",
            SnesConvergedReason::DivergedFunctionNanOrInf => "DIVERGED_FUNCTION_NANORINF",
            SnesConvergedReason::DivergedMaxIt => "DIVERGED_MAX_IT",
            SnesConvergedReason::DivergedLineSearch => "DIVERGED_LINE_SEARCH",
            SnesConvergedReason::DivergedDtol => "DIVERGED_DTOL",
            SnesConvergedReason::DivergedTrDelta => "DIVERGED_TR_DELTA",
        }
    }
}

impl std::fmt::Display for SnesConvergedReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The outcome of a nonlinear solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnesInfo {
    /// Why the solve stopped.
    pub reason: SnesConvergedReason,
    /// The number of Newton iterations.
    pub iterations: usize,
    /// The total number of linear iterations.
    pub linear_iterations: usize,
    /// The last function norm.
    pub function_norm: f64,
    /// The number of function evaluations, including those for finite-difference Jacobians.
    pub function_evaluations: usize,
}

/// How the Newton loop gets the Jacobian.
enum Mode<'a, T: Scalar> {
    /// The problem fills its matrix, which also builds the preconditioner.
    Matrix,
    /// Finite differences of the residual, with columns grouped by a coloring.
    Coloring(&'a mut FdColoring<T>),
    /// Products by finite differences of the residual.
    MatrixFree,
    /// The problem's products.
    Product,
}

/// Which of a [`NonlinearProblem`]'s derivatives [`Snes::solve`] uses (`-snes_jacobian`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JacobianSource {
    /// The problem's Jacobian matrix, exact by automatic differentiation on grids. Without a
    /// matrix, products by finite differences of the residual, as with `-snes_mf`.
    Ad,
    /// The Jacobian matrix by finite differences with the problem's coloring.
    Fd,
    /// No matrix: the problem's Jacobian-vector products, exact by automatic differentiation on
    /// grids.
    AdProduct,
}

/// How Newton's method controls its step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnesType {
    /// The full step, shortened by a line search (PETSc's `newtonls`).
    NewtonLs,
    /// The step cut to a trust region whose radius follows the model's accuracy (`newtontr`).
    NewtonTr,
}

oxpetsc_core::option_choices!(SnesType {
    "newtonls" => SnesType::NewtonLs,
    "newtontr" => SnesType::NewtonTr,
});

oxpetsc_core::option_choices!(JacobianSource {
    "ad" => JacobianSource::Ad,
    "fd" => JacobianSource::Fd,
    "ad_product" => JacobianSource::AdProduct,
});

/// A nonlinear solver for `F(x) = 0` (PETSc's `SNES`): Newton's method with a line search.
///
/// Each iteration solves `J(x) y = F(x)` with a [`Ksp`] and sets `x = x - lambda y`, where the
/// line search chooses `lambda`. The defaults are PETSc's: `rtol = 1e-8`, `atol = 1e-50`, `stol
/// = 1e-8`, 50 iterations, 10000 function evaluations, and the backtracking line search with
/// cubic interpolation.
///
/// The Jacobian can be matrix-free (PETSc's `MatMFFD`): products `J(x) a` are approximated by
/// `(F(x + h a) - F(x)) / h`, with the step `h` of PETSc's `wp` or `ds` rule. With `-snes_mf`,
/// or for a problem without a matrix, no matrix is formed. With `-snes_mf_operator` the Jacobian
/// matrix only builds the preconditioner.
///
/// # Examples
///
/// Solves `x_i^2 = 2` for every entry, with the Jacobian given as a matrix.
///
/// ```
/// use oxpetsc_core::{Comm, Result};
/// use oxpetsc_mat::{CsrMat, MatBuilder};
/// use oxpetsc_snes::{NonlinearProblem, Snes};
/// use oxpetsc_vec::{Layout, Vector};
/// use std::sync::Arc;
///
/// struct Squares(CsrMat<f64>);
/// impl NonlinearProblem<f64> for Squares {
///     fn layout(&self) -> &Arc<Layout> {
///         self.0.rows()
///     }
///     fn residual(&self, x: &Vector<f64>, f: &mut Vector<f64>) -> Result<()> {
///         for (fi, xi) in f.as_mut_slice().iter_mut().zip(x.as_slice()) {
///             *fi = xi * xi - 2.0;
///         }
///         Ok(())
///     }
///     fn matrix(&self) -> Option<&CsrMat<f64>> {
///         Some(&self.0)
///     }
///     fn jacobian(&mut self, x: &Vector<f64>) -> Result<()> {
///         let d = x.as_slice().iter().map(|xi| 2.0 * xi).collect();
///         self.0.set_diagonal(&Vector::from_vec(x.layout(), d)?)
///     }
/// }
///
/// # fn main() -> Result<()> {
/// let comm = Comm::serial();
/// let layout = Layout::from_global(&comm, 3)?;
/// let mut j = MatBuilder::square(&layout);
/// for i in 0..3 {
///     j.insert(i, i, 0.0)?;
/// }
/// let mut x = Vector::new(&layout);
/// x.set(1.0);
/// let info = Snes::new(&comm).solve(&mut Squares(j.assemble()?), &mut x)?;
/// assert!(info.reason.converged());
/// assert!((x.as_slice()[0] - 2.0_f64.sqrt()).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
pub struct Snes<T: Scalar> {
    comm: Comm,
    prefix: String,
    ksp: Ksp<T>,
    rtol: f64,
    atol: f64,
    stol: f64,
    divtol: Option<f64>,
    max_it: usize,
    max_funcs: usize,
    max_fail: usize,
    max_linear_fail: usize,
    line_search: LineSearch,
    method: SnesType,
    trust: TrustRegion,
    ew: Option<EisenstatWalker>,
    monitor: bool,
    print_reason: bool,
    error_if_not_converged: bool,
    fd_step: Option<FdStep>,
    fd_parameters: Option<(f64, f64)>,
    mf: bool,
    mf_operator: bool,
    mffd: MffdParams,
    jacobian: JacobianSource,
    // The finite-difference Jacobian, kept while the problem's pattern stays.
    fd: Option<FdColoring<T>>,
    // f, y, w, g: the function, the Newton step, and the line search's trial point and function.
    // For matrix-free products also u, F(u), and the perturbed point.
    work: Vec<Vector<T>>,
    // The layout whose problem gave the linear solver its hierarchy and null spaces.
    problem_layout: Option<Arc<Layout>>,
    // The solution restricted to the coarse grids of multigrid, coarsest first.
    coarse_states: Vec<Vector<T>>,
}

impl<T: Scalar> Snes<T> {
    /// Creates a solver with the default settings.
    pub fn new(comm: &Comm) -> Self {
        let mut ksp = Ksp::new(comm);
        ksp.set_tab_level(1);
        Snes {
            comm: comm.clone(),
            prefix: String::new(),
            ksp,
            rtol: 1e-8,
            atol: 1e-50,
            stol: 1e-8,
            divtol: Some(1e4),
            max_it: 50,
            max_funcs: 10000,
            max_fail: 1,
            max_linear_fail: 1,
            line_search: LineSearch::default(),
            method: SnesType::NewtonLs,
            trust: TrustRegion::new(),
            ew: None,
            monitor: false,
            print_reason: false,
            error_if_not_converged: false,
            fd_step: None,
            fd_parameters: None,
            mf: false,
            mf_operator: false,
            mffd: MffdParams {
                step: FdStep::Wp,
                error_rel: <T::Real as RealScalar>::EPSILON.to_f64().sqrt(),
                utypical: 1.0,
            },
            jacobian: JacobianSource::Ad,
            fd: None,
            work: Vec::new(),
            problem_layout: None,
            coarse_states: Vec::new(),
        }
    }

    /// Sets the prefix of the options [`Snes::set_from_options`] reads, for this solver and its
    /// linear solver.
    pub fn set_options_prefix(&mut self, prefix: &str) -> &mut Self {
        self.prefix = prefix.trim_start_matches('-').to_owned();
        self.ksp.set_options_prefix(&self.prefix);
        self
    }

    /// Sets the tolerances: absolute and relative on the function norm, and relative on the step.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if a tolerance is negative or `rtol` or `stol` is not below 1.
    #[track_caller]
    pub fn set_tolerances(&mut self, atol: f64, rtol: f64, stol: f64) -> Result<&mut Self> {
        ensure!(atol >= 0.0, ArgWrong, "atol {atol} is negative");
        ensure!(
            (0.0..1.0).contains(&rtol) && (0.0..1.0).contains(&stol),
            ArgWrong,
            "rtol {rtol} and stol {stol} must be in [0, 1)"
        );
        (self.atol, self.rtol, self.stol) = (atol, rtol, stol);
        Ok(self)
    }

    /// Sets the iteration limit and the limit on function evaluations.
    pub fn set_max_it(&mut self, max_it: usize, max_funcs: usize) -> &mut Self {
        self.max_it = max_it;
        self.max_funcs = max_funcs;
        self
    }

    /// Prints the function norm of every iteration on rank 0.
    pub fn set_monitor(&mut self, monitor: bool) -> &mut Self {
        self.monitor = monitor;
        self
    }

    /// Makes a solve that does not converge return an error of kind
    /// [`NotConverged`](oxpetsc_core::ErrorKind::NotConverged).
    pub fn set_error_if_not_converged(&mut self, error: bool) -> &mut Self {
        self.error_if_not_converged = error;
        self
    }

    /// Chooses matrix-free Jacobian-vector products (PETSc's `SNESSetUseMatrixFree()`): for the
    /// operator only, with the Jacobian matrix building the preconditioner, or for both, with no
    /// matrix formed and the preconditioner type defaulting to none.
    pub fn set_matrix_free(&mut self, operator_only: bool, both: bool) -> &mut Self {
        self.mf_operator = operator_only;
        self.mf = both;
        self
    }

    /// Chooses which of the problem's derivatives [`Snes::solve`] uses (`-snes_jacobian`).
    pub fn set_jacobian_source(&mut self, source: JacobianSource) -> &mut Self {
        self.jacobian = source;
        self
    }

    /// Which of the problem's derivatives [`Snes::solve`] uses.
    pub fn jacobian_source(&self) -> JacobianSource {
        self.jacobian
    }

    /// Sets the linear solver's relative tolerance at each Newton step by Eisenstat and Walker's
    /// formula (`-snes_ksp_ew`), or by the `Ksp`'s own `rtol` for `None`. The `Ksp`'s `rtol` is
    /// restored when the solve ends.
    pub fn set_eisenstat_walker(&mut self, ew: Option<EisenstatWalker>) -> &mut Self {
        self.ew = ew;
        self
    }

    /// The linear solver.
    pub fn ksp(&self) -> &Ksp<T> {
        &self.ksp
    }

    /// The linear solver, for configuration.
    pub fn ksp_mut(&mut self) -> &mut Ksp<T> {
        &mut self.ksp
    }

    /// Reads the SNES, line search, and finite-difference options, listed in the [crate
    /// documentation](crate#options), and the options of [`Ksp::set_from_options`].
    ///
    /// # Errors
    ///
    /// - `Options` if an option has an invalid value.
    /// - `ArgWrong` if a tolerance is out of range.
    /// - Errors of [`Ksp::set_from_options`].
    pub fn set_from_options(&mut self, options: &Options) -> Result<()> {
        let o = options.with_prefix(&self.prefix);
        o.section("Nonlinear solver (SNES)");
        let atol = o.read("snes_atol", self.atol, "function norm for convergence")?;
        let rtol = "relative decrease in the function norm for convergence";
        let rtol = o.read("snes_rtol", self.rtol, rtol)?;
        let stol = "step norm, relative to the solution norm, for convergence";
        let stol = o.read("snes_stol", self.stol, stol)?;
        self.set_tolerances(atol, rtol, stol)?;
        let d = o.read(
            "snes_divergence_tolerance",
            self.divtol.unwrap_or(-1.0),
            "function norm growth, relative to the initial norm, for divergence; negative for none",
        )?;
        self.divtol = (d >= 0.0).then_some(d);
        let max_it = "maximum number of Newton iterations";
        self.max_it = o.read("snes_max_it", self.max_it, max_it)?;
        let max_funcs = "maximum number of function evaluations";
        self.max_funcs = o.read("snes_max_funcs", self.max_funcs, max_funcs)?;
        let max_fail = "line search failures before the solve stops";
        self.max_fail = o.read("snes_max_fail", self.max_fail, max_fail)?;
        self.max_linear_fail = o.read(
            "snes_max_linear_solve_fail",
            self.max_linear_fail,
            "linear solve failures before the solve stops",
        )?;
        let on = "tolerance of each linear solve by Eisenstat and Walker's forcing term";
        if o.read("snes_ksp_ew", self.ew.is_some(), on)? {
            let mut e = self.ew.take().unwrap_or_default();
            let v = o.read(
                "snes_ksp_ew_version",
                i64::from(e.version),
                "formula, 1 to 4",
            )?;
            ensure!(
                (1..=4).contains(&v),
                ArgWrong,
                "-snes_ksp_ew_version {v} is not 1 to 4"
            );
            e.version = v as u8;
            e.rtol_0 = o.read("snes_ksp_ew_rtol0", e.rtol_0, "tolerance of the first step")?;
            e.rtol_max = e.rtol_max.max(e.rtol_0);
            e.rtol_max = o.read("snes_ksp_ew_rtolmax", e.rtol_max, "largest tolerance")?;
            e.gamma = o.read("snes_ksp_ew_gamma", e.gamma, "factor, versions 2 and 3")?;
            e.alpha = o.read("snes_ksp_ew_alpha", e.alpha, "exponent, versions 2 and 3")?;
            e.alpha2 = o.read("snes_ksp_ew_alpha2", e.alpha2, "exponent, version 1")?;
            e.threshold = o.read(
                "snes_ksp_ew_threshold",
                e.threshold,
                "bound from the last step",
            )?;
            self.ew = Some(e);
        } else {
            self.ew = None;
        }
        let monitor = "print the function norm of each iteration";
        self.monitor = o.read("snes_monitor", self.monitor, monitor)?;
        let reason = "print why the solve stopped";
        self.print_reason = o.read("snes_converged_reason", self.print_reason, reason)?;
        self.error_if_not_converged = o.read(
            "snes_error_if_not_converged",
            self.error_if_not_converged,
            "return an error if the solve does not converge",
        )?;
        self.mf_operator = o.read(
            "snes_mf_operator",
            self.mf_operator,
            "matrix-free Jacobian products, with the Jacobian matrix for the preconditioner",
        )?;
        let mf = "matrix-free Jacobian products and no Jacobian matrix";
        self.mf = o.read("snes_mf", self.mf, mf)?;
        let jac = "which derivatives of the problem Newton's method uses";
        self.jacobian = o.read("snes_jacobian", self.jacobian, jac)?;
        let step = "step rule of the matrix-free products";
        self.mffd.step = o.read("mat_mffd_type", self.mffd.step, step)?;
        let err = o.read_optional(
            "mat_mffd_err",
            "square root of the machine epsilon",
            "relative error in the function, for the matrix-free step",
        )?;
        self.mffd.error_rel = err.unwrap_or(self.mffd.error_rel);
        let utypical = "smallest |u . a| relative to ||a||_1 for the ds step";
        self.mffd.utypical = o.read("mat_mffd_utypical", self.mffd.utypical, utypical)?;
        let method = "how a step is limited: a line search, or a trust region";
        self.method = o.read("snes_type", self.method, method)?;
        self.trust.read(&o)?;
        self.line_search.set_from_options(&o)?;
        let fd = FdColoring::<T>::read_options(&o)?;
        if fd.0.is_some() {
            self.fd_step = fd.0;
        }
        if fd.1.is_some() || fd.2.is_some() {
            let eps = <T::Real as RealScalar>::EPSILON.to_f64().sqrt();
            self.fd_parameters = Some((fd.1.unwrap_or(eps), fd.2.unwrap_or(100.0 * eps)));
        }
        self.ksp.set_from_options(options)
    }

    /// Solves `F(x) = 0` for `problem`, starting from the given `x`. Collective.
    ///
    /// `-snes_jacobian` chooses the problem's derivatives: its Jacobian matrix (the default),
    /// finite differences with its coloring, or its Jacobian-vector products. The matrix also
    /// builds the preconditioner. `-snes_mf` replaces the Jacobian by products by finite
    /// differences of the residual, and `-snes_mf_operator` does so for the operator only.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `x` does not have the problem's layout, or the problem's matrix does
    ///   not share it as a square layout.
    /// - `ArgWrong` if `-snes_jacobian fd` is set and the problem has no matrix or coloring,
    ///   `-snes_mf_operator` is set without a Jacobian matrix, or the Jacobian is matrix-free and
    ///   the preconditioner needs a matrix.
    /// - `NotConverged` if the solve does not converge and
    ///   [`Snes::set_error_if_not_converged`] is set.
    /// - Errors of the problem.
    /// - Errors of [`Ksp::solve`], other than `NotConverged`.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn solve<P: NonlinearProblem<T> + ?Sized>(
        &mut self,
        problem: &mut P,
        x: &mut Vector<T>,
    ) -> Result<SnesInfo> {
        ensure!(
            x.layout().same(problem.layout()),
            Incompatible,
            "x does not have the problem's layout"
        );
        let source = self.jacobian;
        let pure_mf = self.mf && !self.mf_operator;
        if source != JacobianSource::AdProduct && !pure_mf {
            problem.create_matrix()?;
        }
        let mat = match source {
            JacobianSource::AdProduct => None,
            _ if pure_mf => None,
            _ => problem.matrix(),
        };
        if let Some(mat) = mat {
            ensure!(
                mat.rows().same(mat.cols()) && mat.rows().same(x.layout()),
                Incompatible,
                "x and the Jacobian matrix need the same square layout"
            );
        }
        if self
            .problem_layout
            .as_ref()
            .is_none_or(|l| !Arc::ptr_eq(l, problem.layout()))
        {
            if let Some(h) = problem.hierarchy() {
                self.ksp.set_hierarchy(h)?;
            }
            if let Some(ns) = problem.null_space() {
                self.ksp.set_null_space(Some(ns));
            }
            if let Some(ns) = problem.near_null_space() {
                self.ksp.set_near_null_space(Some(ns));
            }
            if let Some(splits) = problem.splits() {
                self.ksp.set_splits(Some(splits));
            }
            self.problem_layout = Some(problem.layout().clone());
        }
        let key = |m: &CsrMat<T>| (m.diag_block().pattern_id(), m.offd_block().pattern_id());
        let mut fd = self.fd.take();
        if source == JacobianSource::Fd && !pure_mf {
            let Some(mat) = mat else {
                bail!(ArgWrong, "-snes_jacobian fd needs the problem's matrix")
            };
            if fd.as_ref().is_none_or(|f| key(f.matrix()) != key(mat)) {
                let Some(colors) = problem.coloring() else {
                    bail!(ArgWrong, "-snes_jacobian fd needs the problem's coloring")
                };
                fd = Some(FdColoring::new(mat.clone(), &colors)?);
            }
        }
        let has_matrix = mat.is_some();
        let mut mode = match (source, &mut fd) {
            (JacobianSource::AdProduct, _) => Mode::Product,
            (JacobianSource::Fd, Some(fd)) if !pure_mf => Mode::Coloring(fd),
            (JacobianSource::Ad, _) if has_matrix => Mode::Matrix,
            _ => Mode::MatrixFree,
        };
        let result = self.solve_with(problem, &mut mode, x);
        self.fd = fd;
        result
    }

    /// Solves `F(x) = 0` for the problem with the Jacobian of `mode`, starting from `x`.
    #[track_caller]
    fn solve_with<P: NonlinearProblem<T> + ?Sized>(
        &mut self,
        problem: &mut P,
        mode: &mut Mode<'_, T>,
        x: &mut Vector<T>,
    ) -> Result<SnesInfo> {
        let has_matrix = matches!(mode, Mode::Matrix | Mode::Coloring(_));
        ensure!(
            !self.mf_operator || has_matrix,
            ArgWrong,
            "-snes_mf_operator needs a Jacobian matrix to build the preconditioner"
        );
        let mf = self.mf || self.mf_operator || !has_matrix;
        let pure_mf = mf && !self.mf_operator;
        self.ksp
            .set_default_pc_type(pure_mf.then_some(PcType::None))?;
        if let Mode::Coloring(fd) = mode {
            if let Some(step) = self.fd_step {
                fd.set_step(step);
            }
            if let Some((err, umin)) = self.fd_parameters {
                fd.set_parameters(err, umin)?;
            }
        }
        let _e = log_event!("SNESSolve");
        if self
            .work
            .first()
            .is_some_and(|w| !w.layout().same(x.layout()))
        {
            self.work.clear();
        }
        while self.work.len() < if mf { 8 } else { 5 } {
            self.work.push(x.duplicate());
        }
        let mut work = std::mem::take(&mut self.work);
        let nfuncs = Cell::new(0_usize);
        let linear_rtol = self.ksp.rtol();
        if let Some(ew) = &mut self.ew {
            ew.reset();
        }
        let result = self.newton(problem, &nfuncs, mode, (mf, pure_mf), x, &mut work);
        self.work = work;
        self.ksp.set_rtol(linear_rtol)?;
        let info = result?;
        if self.print_reason && self.comm.rank() == 0 {
            let solve = match self.prefix.trim_end_matches('_') {
                "" => "Nonlinear solve".to_owned(),
                p => format!("Nonlinear {p} solve"),
            };
            let outcome = if info.reason.converged() {
                "converged"
            } else {
                "did not converge"
            };
            println!(
                "  {solve} {outcome} due to {} iterations {}",
                info.reason, info.iterations
            );
        }
        if self.error_if_not_converged && !info.reason.converged() {
            bail!(
                NotConverged,
                "the nonlinear solve did not converge due to {} after {} iterations",
                info.reason,
                info.iterations
            );
        }
        Ok(info)
    }
}

impl<T: Scalar> Snes<T> {
    fn newton<P: NonlinearProblem<T> + ?Sized>(
        &mut self,
        problem: &mut P,
        nfuncs: &Cell<usize>,
        mode: &mut Mode<'_, T>,
        (mf, pure_mf): (bool, bool),
        x: &mut Vector<T>,
        work: &mut [Vector<T>],
    ) -> Result<SnesInfo> {
        let [f, y, w, g, jy, mf_work @ ..] = work else {
            unreachable!("solve() creates the work vectors")
        };
        eval(&*problem, nfuncs, x, f)?;
        let mut fnorm = f.norm(NormType::Two)?.to_f64();
        let mut test = ConvergenceTest {
            rtol: self.rtol,
            atol: self.atol,
            stol: self.stol,
            divtol: self.divtol,
            max_it: self.max_it,
            max_funcs: self.max_funcs,
            ttol: 0.0,
            rnorm0: 0.0,
        };
        self.trust.reset();
        let mut reason = test.check(0, 0.0, 0.0, fnorm, nfuncs.get());
        self.print_monitor(0, fnorm);
        let (mut iterations, mut linear_iterations) = (0, 0);
        let (mut failures, mut linear_failures) = (0, 0);
        while reason.is_none() {
            let _e = log_event!("SNESJacobianEval");
            if !pure_mf {
                match mode {
                    Mode::Matrix => problem.jacobian(x)?,
                    Mode::Coloring(fd) => {
                        let mut f_of =
                            |a: &Vector<T>, b: &mut Vector<T>| eval(&*problem, nfuncs, a, b);
                        fd.compute(&mut f_of, x, f)?
                    }
                    Mode::MatrixFree | Mode::Product => {
                        unreachable!("solve() makes a missing matrix pure_mf")
                    }
                }
                let rediscretize = self.ksp.mg().is_some_and(|mg| {
                    mg.config().coarse_operators == CoarseOperators::Rediscretize
                });
                if let Some(mg) = self.ksp.mg_mut().filter(|_| rediscretize) {
                    let method = match &*mode {
                        Mode::Coloring(fd) => {
                            let (error_rel, umin) = fd.parameters();
                            let step = fd.step();
                            JacobianMethod::Fd {
                                step,
                                error_rel,
                                umin,
                            }
                        }
                        _ => JacobianMethod::Exact,
                    };
                    mg.restrict_state(x, &mut self.coarse_states)?;
                    problem.coarse_jacobians(&self.coarse_states, method, mg.operators_mut())?;
                }
            }
            // The rest of the iteration only reads the problem.
            let p = &*problem;
            let mut call = |a: &Vector<T>, b: &mut Vector<T>| eval(p, nfuncs, a, b);
            let func = Residual::new(&mut call);
            let func = &func;
            let jac = match &*mode {
                _ if pure_mf => None,
                Mode::Matrix => p.matrix(),
                Mode::Coloring(fd) => Some(fd.matrix()),
                Mode::MatrixFree | Mode::Product => None,
            };
            let pmat = match &*mode {
                _ if pure_mf => None,
                Mode::Matrix => p.preconditioner_matrix().or(p.matrix()),
                Mode::Coloring(fd) => Some(fd.matrix()),
                Mode::MatrixFree | Mode::Product => None,
            };
            let product = matches!(mode, Mode::Product);
            // Matrix-free operators linearize around copies of x and F(x), which stay fixed while
            // the line search moves x.
            let (mffd, linear);
            let op: &dyn Operator<T> = match (mf, jac) {
                (true, _) => {
                    let [u, fu, perturbed] = &mut *mf_work else {
                        unreachable!("solve() creates three more work vectors for mf")
                    };
                    u.copy_from(x)?;
                    if product {
                        linear = Linearized { problem: p, u };
                        &linear
                    } else {
                        fu.copy_from(f)?;
                        mffd = Mffd::new(func, u, fu, perturbed, self.mffd);
                        &mffd
                    }
                }
                (false, Some(mat)) => mat,
                (false, None) => unreachable!("without a matrix the Jacobian is matrix-free"),
            };
            drop(_e);
            let ew_rtol = match &mut self.ew {
                Some(ew) => {
                    let rtol = ew.rtol(iterations, fnorm, self.rtol);
                    self.ksp.set_rtol(rtol)?;
                    Some(rtol)
                }
                None => None,
            };
            let solve = match self.ksp.solve_with(op, pmat, f, y) {
                Err(e) if e.kind() == oxpetsc_core::ErrorKind::NotConverged => None,
                other => Some(other?),
            };
            if let (Some(ew), Some(rtol)) = (&mut self.ew, ew_rtol) {
                let mut lres = 0.0;
                if ew.needs_residual() {
                    // The true linear residual |J y - f|, in g, which the line search overwrites.
                    op.apply(y, g)?;
                    g.axpy(-T::one(), f)?;
                    lres = g.norm(NormType::Two)?.to_f64();
                }
                ew.finish(rtol, fnorm, lres);
            }
            if let Some(info) = solve {
                linear_iterations += info.iterations;
            }
            if solve.is_none_or(|info| !info.reason.converged()) {
                linear_failures += 1;
                let nan = solve
                    .is_some_and(|i| i.reason == oxpetsc_ksp::ConvergedReason::DivergedNanOrInf);
                if nan || linear_failures >= self.max_linear_fail {
                    reason = Some(SnesConvergedReason::DivergedLinearSolve);
                    break;
                }
            }
            let mut problem = Problem {
                func,
                nfuncs,
                max_funcs: self.max_funcs,
                stol: self.stol,
                jac: op,
                comm: &self.comm,
            };
            let vectors = Vectors {
                x: &mut *x,
                f: &mut *f,
                y: &*y,
                w: &mut *w,
                g: &mut *g,
            };
            let ls = if self.method == SnesType::NewtonTr {
                match self.trust.step(&mut problem, vectors, jy, fnorm)? {
                    Ok(out) => out,
                    Err(Failure::FunctionCount) => {
                        reason = Some(SnesConvergedReason::DivergedFunctionCount);
                        break;
                    }
                    Err(Failure::Radius) => {
                        reason = Some(SnesConvergedReason::DivergedTrDelta);
                        break;
                    }
                }
            } else {
                self.line_search.apply(&mut problem, vectors, fnorm)?
            };
            if ls.reason == LineSearchReason::FailedFunctionCount {
                reason = Some(SnesConvergedReason::DivergedFunctionCount);
                break;
            }
            fnorm = ls.fnorm;
            if ls.reason != LineSearchReason::Succeeded {
                if self.stol * ls.xnorm > ls.ynorm {
                    reason = Some(SnesConvergedReason::ConvergedSnormRelative);
                    break;
                } else if ls.reason == LineSearchReason::FailedNanOrInf {
                    reason = Some(SnesConvergedReason::DivergedFunctionNanOrInf);
                    break;
                }
                failures += 1;
                if failures >= self.max_fail {
                    reason = Some(SnesConvergedReason::DivergedLineSearch);
                    break;
                }
            }
            iterations += 1;
            let trust = self.method == SnesType::NewtonTr;
            // A trust region that only takes tiny steps sits at a minimum of |F|, not a root.
            test.stol = if trust { 0.0 } else { self.stol };
            reason = test.check(iterations, ls.xnorm, ls.ynorm, fnorm, nfuncs.get());
            if trust && reason.is_none() && ls.ynorm < self.stol * ls.xnorm {
                reason = Some(SnesConvergedReason::DivergedTrDelta);
            }
            self.print_monitor(iterations, fnorm);
        }
        Ok(SnesInfo {
            reason: reason.expect("the loop ends with a reason"),
            iterations,
            linear_iterations,
            function_norm: fnorm,
            function_evaluations: nfuncs.get(),
        })
    }

    fn print_monitor(&self, n: usize, fnorm: f64) {
        if self.monitor && self.comm.rank() == 0 {
            println!("{n:3} SNES Function norm {}", cfmt::fmt_e(fnorm, 12));
        }
    }
}

/// PETSc's default convergence test, with the iteration limit.
struct ConvergenceTest {
    rtol: f64,
    atol: f64,
    stol: f64,
    divtol: Option<f64>,
    max_it: usize,
    max_funcs: usize,
    ttol: f64,
    rnorm0: f64,
}

impl ConvergenceTest {
    fn check(
        &mut self,
        it: usize,
        xnorm: f64,
        snorm: f64,
        fnorm: f64,
        nfuncs: usize,
    ) -> Option<SnesConvergedReason> {
        if it == 0 {
            self.ttol = fnorm * self.rtol;
            self.rnorm0 = fnorm;
        }
        let mut reason = if !fnorm.is_finite() {
            Some(SnesConvergedReason::DivergedFunctionNanOrInf)
        } else if fnorm < self.atol {
            Some(SnesConvergedReason::ConvergedFnormAbs)
        } else if nfuncs >= self.max_funcs {
            Some(SnesConvergedReason::DivergedFunctionCount)
        } else {
            None
        };
        if it > 0 && reason.is_none() {
            if fnorm <= self.ttol {
                reason = Some(SnesConvergedReason::ConvergedFnormRelative);
            } else if snorm < self.stol * xnorm {
                reason = Some(SnesConvergedReason::ConvergedSnormRelative);
            } else if self.divtol.is_some_and(|d| fnorm > d * self.rnorm0) {
                reason = Some(SnesConvergedReason::DivergedDtol);
            }
        }
        if reason.is_none() && it == self.max_it {
            reason = Some(SnesConvergedReason::DivergedMaxIt);
        }
        reason
    }
}

impl<T: Scalar> std::fmt::Debug for Snes<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Snes")
            .field("prefix", &self.prefix)
            .field("rtol", &self.rtol)
            .field("atol", &self.atol)
            .field("stol", &self.stol)
            .field("max_it", &self.max_it)
            .field("line_search", &self.line_search.kind())
            .field("ksp", &self.ksp)
            .finish_non_exhaustive()
    }
}

/// `y = F(x)` for the problem, counted and logged.
fn eval<T: Scalar, P: NonlinearProblem<T> + ?Sized>(
    problem: &P,
    nfuncs: &Cell<usize>,
    x: &Vector<T>,
    f: &mut Vector<T>,
) -> Result<()> {
    nfuncs.set(nfuncs.get() + 1);
    let _e = log_event!("SNESFunctionEval");
    problem.residual(x, f)
}

/// The operator `a -> J(u) a` of the problem's products.
struct Linearized<'a, P: ?Sized, T: Scalar> {
    problem: &'a P,
    u: &'a Vector<T>,
}

impl<T: Scalar, P: NonlinearProblem<T> + ?Sized> Operator<T> for Linearized<'_, P, T> {
    fn rows(&self) -> &Arc<Layout> {
        self.u.layout()
    }

    fn cols(&self) -> &Arc<Layout> {
        self.u.layout()
    }

    fn apply(&self, a: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        ensure!(
            a.layout().same(self.u.layout()) && y.layout().same(self.u.layout()),
            Incompatible,
            "the vectors do not have the layout of the Jacobian"
        );
        self.problem.product(self.u, a, y)
    }
}
