//! The nonlinear solver object: Newton's method with a line search (PETSc's `SNESNEWTONLS`).

use crate::linesearch::{LineSearch, LineSearchReason, Problem, Vectors};
use crate::mffd::{Mffd, MffdParams, Residual};
use oxpetsc_core::{Comm, Options, RealScalar, Result, Scalar, bail, cfmt, ensure, log_event};
use oxpetsc_dm::{AdJacobian, AdProduct, Da, PointFunction};
use oxpetsc_ksp::{Ksp, PcType};
use oxpetsc_mat::{CsrMat, FdColoring, FdStep, Operator};
use oxpetsc_vec::{Layout, NormType, Vector};
use std::cell::{Cell, RefCell};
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

/// A function that fills the values of a matrix with the Jacobian at a point.
pub type JacobianFn<'a, T> = dyn FnMut(&Vector<T>, &mut CsrMat<T>) -> Result<()> + 'a;

/// A function that sets `y = J(x) a`, called as `product(x, a, y)`, for example with `AdProduct`
/// of oxpetsc-dm.
pub type ProductFn<'a, T> = dyn FnMut(&Vector<T>, &Vector<T>, &mut Vector<T>) -> Result<()> + 'a;

/// How [`Snes::solve`] gets the Jacobian.
pub enum Jacobian<'a, T: Scalar> {
    /// The function fills the values of the matrix with the Jacobian at the given point. The
    /// matrix also builds the preconditioner.
    Matrix(&'a mut CsrMat<T>, &'a mut JacobianFn<'a, T>),
    /// Finite differences of the residual, with columns grouped by a coloring.
    Coloring(&'a mut FdColoring<T>),
    /// No matrix: Jacobian-vector products by finite differences of the residual, as with
    /// `-snes_mf`. The preconditioner type defaults to none.
    MatrixFree,
    /// No matrix: Jacobian-vector products from the function, with no differencing step. The
    /// preconditioner type defaults to none.
    Product(&'a mut ProductFn<'a, T>),
}

impl<T: Scalar> std::fmt::Debug for Jacobian<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Jacobian::Matrix(..) => f.write_str("Jacobian::Matrix"),
            Jacobian::Coloring(..) => f.write_str("Jacobian::Coloring"),
            Jacobian::MatrixFree => f.write_str("Jacobian::MatrixFree"),
            Jacobian::Product(..) => f.write_str("Jacobian::Product"),
        }
    }
}

/// How [`Snes::solve_grid`] forms derivatives of a function given point by point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JacobianSource {
    /// The exact Jacobian matrix, by automatic differentiation.
    Ad,
    /// The Jacobian matrix by finite differences with a coloring.
    Fd,
    /// No matrix: exact Jacobian-vector products by automatic differentiation.
    AdProduct,
}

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
/// `(F(x + h a) - F(x)) / h`, with the step `h` of PETSc's `wp` or `ds` rule. With
/// [`Jacobian::MatrixFree`] or `-snes_mf` no matrix is formed. With `-snes_mf_operator` the
/// Jacobian matrix only builds the preconditioner.
///
/// # Examples
///
/// Solves `x_i^2 = 2` for every entry, with the Jacobian given as a matrix.
///
/// ```
/// use oxpetsc_core::Comm;
/// use oxpetsc_mat::MatBuilder;
/// use oxpetsc_snes::{Jacobian, Snes};
/// use oxpetsc_vec::{Layout, Vector};
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let comm = Comm::serial();
/// let layout = Layout::from_global(&comm, 3)?;
/// let mut j = MatBuilder::square(&layout);
/// for i in 0..3 {
///     j.insert(i, i, 0.0)?;
/// }
/// let mut j = j.assemble()?;
///
/// let mut residual = |x: &Vector<f64>, f: &mut Vector<f64>| {
///     for (fi, xi) in f.as_mut_slice().iter_mut().zip(x.as_slice()) {
///         *fi = xi * xi - 2.0;
///     }
///     Ok(())
/// };
/// let mut jacobian = |x: &Vector<f64>, j: &mut oxpetsc_mat::CsrMat<f64>| {
///     let d = x.as_slice().iter().map(|xi| 2.0 * xi).collect();
///     j.set_diagonal(&Vector::from_vec(x.layout(), d)?)
/// };
/// let mut x = Vector::new(&layout);
/// x.set(1.0);
/// let mut snes = Snes::new(&comm);
/// let info = snes.solve(&mut residual, Jacobian::Matrix(&mut j, &mut jacobian), &mut x)?;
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
    monitor: bool,
    print_reason: bool,
    error_if_not_converged: bool,
    fd_step: Option<FdStep>,
    fd_parameters: Option<(f64, f64)>,
    mf: bool,
    mf_operator: bool,
    mffd: MffdParams,
    jacobian: JacobianSource,
    // f, y, w, g: the function, the Newton step, and the line search's trial point and function.
    // For matrix-free products also u, F(u), and the perturbed point.
    work: Vec<Vector<T>>,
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
                umin: 1e-6,
            },
            jacobian: JacobianSource::Ad,
            work: Vec::new(),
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

    /// Chooses how [`Snes::solve_grid`] forms derivatives (`-snes_jacobian`).
    pub fn set_jacobian_source(&mut self, source: JacobianSource) -> &mut Self {
        self.jacobian = source;
        self
    }

    /// How [`Snes::solve_grid`] forms derivatives.
    pub fn jacobian_source(&self) -> JacobianSource {
        self.jacobian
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
        let jac = "derivatives of a function given point by point";
        self.jacobian = o.read("snes_jacobian", self.jacobian, jac)?;
        let step = "step rule of the matrix-free products";
        self.mffd.step = o.read("mat_mffd_type", self.mffd.step, step)?;
        let err = o.read_optional(
            "mat_mffd_err",
            "square root of the machine epsilon",
            "relative error in the function, for the matrix-free step",
        )?;
        self.mffd.error_rel = err.unwrap_or(self.mffd.error_rel);
        let umin = "smallest |u . a| relative to ||a||_1 for the ds step";
        self.mffd.umin = o.read("mat_mffd_umin", self.mffd.umin, umin)?;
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

    /// Solves `F(x) = 0`, starting from the given `x`. Collective.
    ///
    /// `residual` computes `F(x)`. The linear solver uses the Jacobian matrix both as the
    /// operator and to build the preconditioner.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `x` and the Jacobian matrix do not share a square layout.
    /// - `ArgWrong` if `-snes_mf_operator` is set without a Jacobian matrix, or the Jacobian is
    ///   matrix-free and the preconditioner needs a matrix.
    /// - `NotConverged` if the solve does not converge and
    ///   [`Snes::set_error_if_not_converged`] is set.
    /// - Errors that `residual` and the Jacobian function return.
    /// - Errors of [`Ksp::solve`], other than `NotConverged`.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn solve<F>(
        &mut self,
        mut residual: F,
        mut jacobian: Jacobian<'_, T>,
        x: &mut Vector<T>,
    ) -> Result<SnesInfo>
    where
        F: FnMut(&Vector<T>, &mut Vector<T>) -> Result<()>,
    {
        let mat = match &jacobian {
            Jacobian::Matrix(m, _) => Some(&**m),
            Jacobian::Coloring(c) => Some(c.matrix()),
            Jacobian::MatrixFree | Jacobian::Product(..) => None,
        };
        if let Some(mat) = mat {
            ensure!(
                mat.rows().same(mat.cols()) && mat.rows().same(x.layout()),
                Incompatible,
                "x and the Jacobian matrix need the same square layout"
            );
        }
        ensure!(
            !(self.mf_operator && mat.is_none()),
            ArgWrong,
            "-snes_mf_operator needs a Jacobian matrix to build the preconditioner"
        );
        let mf = self.mf || self.mf_operator || mat.is_none();
        let pure_mf = mf && !self.mf_operator;
        self.ksp
            .set_default_pc_type(pure_mf.then_some(PcType::None))?;
        if let Jacobian::Coloring(fd) = &mut jacobian {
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
        while self.work.len() < if mf { 7 } else { 4 } {
            self.work.push(x.duplicate());
        }
        let mut work = std::mem::take(&mut self.work);
        let nfuncs = Cell::new(0_usize);
        let mut func = |x: &Vector<T>, f: &mut Vector<T>| {
            nfuncs.set(nfuncs.get() + 1);
            let _e = log_event!("SNESFunctionEval");
            residual(x, f)
        };
        let func = Residual::new(&mut func);
        let result = self.newton(&func, &nfuncs, &mut jacobian, (mf, pure_mf), x, &mut work);
        self.work = work;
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

impl<T: RealScalar> Snes<T> {
    /// Solves `F(x) = 0` for a function given point by point on `da`, starting from the given
    /// `x`. Collective.
    ///
    /// The solver derives the Jacobian from `fun` as `-snes_jacobian` chooses: exactly by
    /// automatic differentiation (the default), by finite differences with a coloring, or as
    /// matrix-free products by automatic differentiation. `-snes_mf` and `-snes_mf_operator`
    /// work as in [`Snes::solve`].
    ///
    /// # Examples
    ///
    /// Solves `x_i^2 = 2` at every point of a grid.
    ///
    /// ```
    /// use oxpetsc_core::{Comm, Scalar};
    /// use oxpetsc_dm::{DaBuilder, Patch, PointFunction};
    /// use oxpetsc_snes::Snes;
    ///
    /// struct F;
    /// impl PointFunction<1> for F {
    ///     fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
    ///         let [u] = x[0];
    ///         [u * u - S::from_f64(2.0)]
    ///     }
    /// }
    ///
    /// # fn main() -> oxpetsc_core::Result<()> {
    /// let da = DaBuilder::new_1d(&Comm::serial(), 3).build()?;
    /// let mut x = da.global_vector::<f64>();
    /// x.set(1.0);
    /// let info = Snes::new(da.comm()).solve_grid(&da, &F, &mut x)?;
    /// assert!(info.reason.converged());
    /// assert!((x.as_slice()[0] - 2.0_f64.sqrt()).abs() < 1e-10);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `x` does not belong to `da` or `D` is not its number of degrees of
    ///   freedom.
    /// - Errors of [`Snes::solve`].
    #[track_caller]
    pub fn solve_grid<F: PointFunction<D>, const D: usize>(
        &mut self,
        da: &Da,
        fun: &F,
        x: &mut Vector<T>,
    ) -> Result<SnesInfo> {
        ensure!(
            D == da.dof() && x.layout().same(da.layout()),
            Incompatible,
            "x and a function with {D} values per point need the grid's layout and {} values",
            da.dof()
        );
        let mut local = da.local_vec();
        let residual = |x: &Vector<T>, f: &mut Vector<T>| da.eval_points(fun, x, f, &mut local);
        match self.jacobian {
            JacobianSource::Ad => {
                let mut ad = AdJacobian::new(da);
                let mut j = da.create_matrix()?;
                let mut compute = |x: &Vector<T>, j: &mut CsrMat<T>| ad.compute(fun, x, j);
                self.solve(residual, Jacobian::Matrix(&mut j, &mut compute), x)
            }
            JacobianSource::Fd => {
                let mut fd = FdColoring::new(da.create_matrix()?, &da.coloring())?;
                self.solve(residual, Jacobian::Coloring(&mut fd), x)
            }
            JacobianSource::AdProduct => {
                let mut ad = AdProduct::new(da);
                let mut product =
                    |x: &Vector<T>, a: &Vector<T>, y: &mut Vector<T>| ad.apply(fun, x, a, y);
                self.solve(residual, Jacobian::Product(&mut product), x)
            }
        }
    }
}

impl<T: Scalar> Snes<T> {
    fn newton(
        &mut self,
        func: &Residual<'_, T>,
        nfuncs: &Cell<usize>,
        jacobian: &mut Jacobian<'_, T>,
        (mf, pure_mf): (bool, bool),
        x: &mut Vector<T>,
        work: &mut [Vector<T>],
    ) -> Result<SnesInfo> {
        let [f, y, w, g, mf_work @ ..] = work else {
            unreachable!("solve() creates the work vectors")
        };
        func.call(x, f)?;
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
        let mut reason = test.check(0, 0.0, 0.0, fnorm, nfuncs.get());
        self.print_monitor(0, fnorm);
        let (mut iterations, mut linear_iterations) = (0, 0);
        let (mut failures, mut linear_failures) = (0, 0);
        while reason.is_none() {
            let _e = log_event!("SNESJacobianEval");
            if !pure_mf {
                match jacobian {
                    Jacobian::Matrix(mat, compute) => compute(x, mat)?,
                    Jacobian::Coloring(fd) => {
                        let mut f_of = |a: &Vector<T>, b: &mut Vector<T>| func.call(a, b);
                        fd.compute(&mut f_of, x, f)?
                    }
                    Jacobian::MatrixFree | Jacobian::Product(..) => {
                        unreachable!("solve() makes a missing matrix pure_mf")
                    }
                }
            }
            let (pmat, product) = match &mut *jacobian {
                Jacobian::Matrix(mat, _) => (Some(&**mat), None),
                Jacobian::Coloring(fd) => (Some(fd.matrix()), None),
                Jacobian::MatrixFree => (None, None),
                Jacobian::Product(p) => (None, Some(p)),
            };
            let pmat = if pure_mf { None } else { pmat };
            // Matrix-free operators linearize around copies of x and F(x), which stay fixed while
            // the line search moves x.
            let (mffd, linear);
            let op: &dyn Operator<T> = match (mf, pmat) {
                (true, _) => {
                    let [u, fu, perturbed] = &mut *mf_work else {
                        unreachable!("solve() creates three more work vectors for mf")
                    };
                    u.copy_from(x)?;
                    if let Some(product) = product {
                        linear = Linearized {
                            product: RefCell::new(&mut **product),
                            u,
                        };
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
            let solve = match self.ksp.solve_with(op, pmat, f, y) {
                Err(e) if e.kind() == oxpetsc_core::ErrorKind::NotConverged => None,
                other => Some(other?),
            };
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
            let ls = self.line_search.apply(&mut problem, vectors, fnorm)?;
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
            reason = test.check(iterations, ls.xnorm, ls.ynorm, fnorm, nfuncs.get());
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

/// The operator `a -> J(u) a` of a [`ProductFn`].
struct Linearized<'a, 'p, T: Scalar> {
    product: RefCell<&'a mut ProductFn<'p, T>>,
    u: &'a Vector<T>,
}

impl<T: Scalar> Operator<T> for Linearized<'_, '_, T> {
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
        (self.product.borrow_mut())(self.u, a, y)
    }
}
