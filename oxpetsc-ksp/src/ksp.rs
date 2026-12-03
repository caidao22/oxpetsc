//! The Krylov solver object.

use crate::pc::{self, BlockPc, Ilu0, Pc};
use crate::{cg, gmres};
use oxpetsc_core::{
    Comm, FromOption, Options, RealScalar, Result, Scalar, bail, cfmt, ensure, log_event,
    options::parse_choice,
};
use oxpetsc_mat::{CsrMat, Operator};
use oxpetsc_vec::{NormType, Vector};

/// The Krylov methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KspType {
    /// Conjugate gradients, for Hermitian positive definite matrices and preconditioners.
    Cg,
    /// Restarted GMRES with left preconditioning and classical Gram-Schmidt.
    Gmres,
}

impl FromOption for KspType {
    fn parse_option(value: &str) -> std::result::Result<Self, String> {
        parse_choice(value, &[("cg", KspType::Cg), ("gmres", KspType::Gmres)])
    }
}

/// Why a solve stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvergedReason {
    /// The residual norm fell below `rtol` times the initial norm.
    ConvergedRtol,
    /// The residual norm fell below `atol`.
    ConvergedAtol,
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
            ConvergedReason::ConvergedRtol | ConvergedReason::ConvergedAtol
        )
    }

    /// PETSc's name for the reason, as in `CONVERGED_RTOL`.
    pub fn name(self) -> &'static str {
        match self {
            ConvergedReason::ConvergedRtol => "CONVERGED_RTOL",
            ConvergedReason::ConvergedAtol => "CONVERGED_ATOL",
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
    /// for CG and GMRES.
    pub residual_norm: f64,
}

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
    guess_nonzero: bool,
    error_if_not_converged: bool,
    monitor: bool,
    print_reason: bool,
    pc: Box<dyn Pc<T>>,
    pc_from_user: bool,
    pc_key: Option<(u64, u64)>,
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
            guess_nonzero: false,
            error_if_not_converged: false,
            monitor: false,
            print_reason: false,
            pc: Box::new(BlockPc::new(Box::new(Ilu0::new()))),
            pc_from_user: false,
            pc_key: None,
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

    /// Replaces the preconditioner. [`Ksp::set_from_options`] keeps it.
    pub fn set_pc(&mut self, pc: Box<dyn Pc<T>>) -> &mut Self {
        self.pc = pc;
        self.pc_from_user = true;
        self.pc_key = None;
        self
    }

    /// The preconditioner.
    pub fn pc(&self) -> &dyn Pc<T> {
        &*self.pc
    }

    /// Reads the options `-ksp_type (cg|gmres)`, `-ksp_rtol`, `-ksp_atol`, `-ksp_divtol`,
    /// `-ksp_max_it`, `-ksp_gmres_restart`, `-ksp_initial_guess_nonzero`,
    /// `-ksp_error_if_not_converged`, `-ksp_monitor`, `-ksp_converged_reason`, and, unless
    /// [`Ksp::set_pc`] was called, the preconditioner options `-pc_type (none|jacobi|ilu|bjacobi)`,
    /// `-pc_precision (same|single)`, `-sub_pc_type`, and `-sub_pc_precision`.
    ///
    /// # Errors
    ///
    /// - `Options` if an option has an invalid value, or if `-sub_pc_type` is `bjacobi`.
    /// - `ArgWrong` if a tolerance or the restart length is out of range.
    /// - `Unsupported` if `-pc_type ilu` is given on more than one process.
    pub fn set_from_options(&mut self, options: &Options) -> Result<()> {
        let o = options.with_prefix(&self.prefix);
        if let Some(t) = o.get("ksp_type")? {
            self.ksp_type = t;
        }
        self.set_rtol(o.get_or("ksp_rtol", self.rtol)?)?;
        self.set_atol(o.get_or("ksp_atol", self.atol)?)?;
        self.set_divtol(o.get_or("ksp_divtol", self.divtol)?)?;
        self.max_it = o.get_or("ksp_max_it", self.max_it)?;
        self.set_gmres_restart(o.get_or("ksp_gmres_restart", self.restart)?)?;
        self.guess_nonzero = o.get_or("ksp_initial_guess_nonzero", self.guess_nonzero)?;
        self.error_if_not_converged =
            o.get_or("ksp_error_if_not_converged", self.error_if_not_converged)?;
        self.monitor = o.get_or("ksp_monitor", self.monitor)?;
        self.print_reason = o.get_or("ksp_converged_reason", self.print_reason)?;
        if !self.pc_from_user {
            self.pc = pc::from_options(&o, &self.comm)?;
            self.pc_key = None;
        }
        Ok(())
    }

    /// Solves `A x = b`, preconditioning with `A`. Collective.
    ///
    /// # Errors
    ///
    /// As [`Ksp::solve_with`].
    pub fn solve(&mut self, a: &CsrMat<T>, b: &Vector<T>, x: &mut Vector<T>) -> Result<SolveInfo> {
        self.solve_with(a, a, b, x)
    }

    /// Solves `op x = b`, building the preconditioner from `pmat`. Collective.
    ///
    /// The preconditioner is rebuilt when `pmat` is a different matrix, or the same matrix with
    /// changed values, than in the previous solve.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the operator is not square or `pmat`, `b`, and `x` do not share its
    ///   layout.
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
        pmat: &CsrMat<T>,
        b: &Vector<T>,
        x: &mut Vector<T>,
    ) -> Result<SolveInfo> {
        ensure!(
            op.rows().same(op.cols())
                && op.rows().same(pmat.rows())
                && op.rows().same(b.layout())
                && op.rows().same(x.layout()),
            Incompatible,
            "the operator, the preconditioner matrix, b, and x need the same square layout"
        );
        let key = (pmat.id(), pmat.state());
        if self.pc_key != Some(key) {
            self.pc_key = None;
            self.pc.setup(pmat)?;
            self.pc_key = Some(key);
        }
        let _e = log_event!("KSPSolve");
        if self
            .work
            .first()
            .is_some_and(|w| !w.layout().same(b.layout()))
        {
            self.work.clear();
        }
        let initial_norm = if self.guess_nonzero {
            let [z] = work(&mut self.work, b);
            self.pc.apply(b, z)?;
            Some(z.norm(NormType::Two)?.to_f64())
        } else {
            x.set(T::zero());
            None
        };
        let mut ctx = Context {
            op,
            pc: &*self.pc,
            max_it: self.max_it,
            guess_zero: !self.guess_nonzero,
            monitor: self.monitor && self.comm.rank() == 0,
            rtol: self.rtol,
            atol: self.atol,
            divtol: self.divtol,
            initial_norm,
            rnorm0: 0.0,
            ttol: 0.0,
        };
        let info = match self.ksp_type {
            KspType::Cg => cg::solve(&mut ctx, &mut self.work, b, x)?,
            KspType::Gmres => gmres::solve(&mut ctx, &mut self.work, self.restart, b, x)?,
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
                "{solve} {outcome} due to {} iterations {}",
                info.reason, info.iterations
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

/// What a Krylov method needs during one solve.
pub(crate) struct Context<'a, T: Scalar> {
    pub op: &'a dyn Operator<T>,
    pub pc: &'a dyn Pc<T>,
    pub max_it: usize,
    pub guess_zero: bool,
    monitor: bool,
    rtol: f64,
    atol: f64,
    divtol: f64,
    initial_norm: Option<f64>,
    rnorm0: f64,
    ttol: f64,
}

impl<T: Scalar> Context<'_, T> {
    /// Prints the residual norm of iteration `n` if monitoring.
    pub fn monitor(&self, n: usize, rnorm: f64) {
        if self.monitor {
            println!("{n:3} KSP Residual norm {}", cfmt::fmt_e(rnorm, 12));
        }
    }

    /// PETSc's default convergence test. With a nonzero initial guess, tolerances are relative
    /// to the norm of the preconditioned right-hand side.
    pub fn test(&mut self, n: usize, rnorm: f64) -> Option<ConvergedReason> {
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

    /// `y = B A x`, with `t` as workspace.
    pub fn apply_ba(&self, x: &Vector<T>, y: &mut Vector<T>, t: &mut Vector<T>) -> Result<()> {
        self.op.apply(x, t)?;
        self.pc.apply(t, y)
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
