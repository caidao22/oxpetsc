//! BoomerAMG on a copy of the matrix in hypre's ParCSR format, in host memory.

use super::Config;
use super::ffi::*;
use crate::Pc;
use oxpetsc_core::{Comm, MemSpace, RealScalar, Result, Scalar, bail, ensure, log_event};
use oxpetsc_mat::CsrMat;
use oxpetsc_vec::{Layout, Vector};
use std::any::TypeId;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// hypre's BoomerAMG as a preconditioner (`-pc_type boomeramg`), with the settings of a
/// [`Config`]. It copies the matrix into hypre at setup and lends hypre the vectors' arrays,
/// on the host.
///
/// The matrix needs real scalars and an MPI communicator. `f32` vectors are converted to
/// double precision for hypre.
pub struct BoomerAmg {
    config: Config,
    state: Option<(Arc<Layout>, Mutex<State>)>,
}

impl Default for BoomerAmg {
    fn default() -> Self {
        BoomerAmg::new(Config::default())
    }
}

impl BoomerAmg {
    /// BoomerAMG with `config`, which [`Config::check`] checks at setup.
    pub fn new(config: Config) -> Self {
        BoomerAmg {
            config,
            state: None,
        }
    }

    /// The settings.
    pub fn config(&self) -> &Config {
        &self.config
    }
}

/// Converts a hypre error code into an error, and clears hypre's error flag.
#[track_caller]
fn check(code: HYPRE_Int, call: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let mut text = [0u8; 256];
    // SAFETY: HYPRE_DescribeError writes a short NUL-terminated string; 256 bytes is ample.
    unsafe {
        HYPRE_DescribeError(code, text.as_mut_ptr().cast());
        HYPRE_ClearAllErrors();
    }
    let end = text.iter().position(|&c| c == 0).unwrap_or(text.len());
    let text = String::from_utf8_lossy(&text[..end]);
    bail!(
        Library,
        "hypre {call} failed with code {code}: {}",
        text.trim()
    )
}

/// Initializes hypre once per process.
fn initialize() -> Result<()> {
    static INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    let r = INIT.get_or_init(|| {
        let r = (|| {
            // SAFETY: these calls set hypre's global defaults and take no pointers.
            unsafe {
                if HYPRE_Initialized() == 0 {
                    check(HYPRE_Initialize(), "HYPRE_Initialize")?;
                }
            }
            Ok(())
        })();
        r.map_err(|e: oxpetsc_core::Error| e.to_string())
    });
    match r {
        Ok(()) => Ok(()),
        Err(e) => bail!(Library, "{e}"),
    }
}

#[track_caller]
fn int<I: TryFrom<usize>>(n: usize) -> Result<I> {
    match I::try_from(n) {
        Ok(v) => Ok(v),
        Err(_) => bail!(OutOfRange, "{n} does not fit hypre's integer type"),
    }
}

#[track_caller]
fn big(n: i64) -> Result<HYPRE_BigInt> {
    match HYPRE_BigInt::try_from(n) {
        Ok(v) => Ok(v),
        Err(_) => bail!(
            OutOfRange,
            "{n} does not fit HYPRE_BigInt; build hypre with --enable-mixedint"
        ),
    }
}

/// hypre's objects for one matrix. Dropping it destroys them before the communicator.
struct State {
    solver: HYPRE_Solver,
    matrix: HYPRE_IJMatrix,
    b: HYPRE_IJVector,
    x: HYPRE_IJVector,
    a_par: HYPRE_ParCSRMatrix,
    b_par: HYPRE_ParVector,
    x_par: HYPRE_ParVector,
    comm: Comm,
}

// SAFETY: the handles are only used through the Mutex around State, one thread at a time.
unsafe impl Send for State {}

impl Drop for State {
    fn drop(&mut self) {
        // SAFETY: each handle is null or was created by hypre and is destroyed once.
        unsafe {
            if !self.solver.is_null() {
                HYPRE_BoomerAMGDestroy(self.solver);
            }
            for v in [self.b, self.x] {
                if !v.is_null() {
                    HYPRE_IJVectorDestroy(v);
                }
            }
            if !self.matrix.is_null() {
                HYPRE_IJMatrixDestroy(self.matrix);
            }
        }
    }
}

impl State {
    fn new<T: Scalar>(comm: Comm, pmat: &CsrMat<T>, o: &Config) -> Result<State> {
        let mut s = State {
            solver: std::ptr::null_mut(),
            matrix: std::ptr::null_mut(),
            b: std::ptr::null_mut(),
            x: std::ptr::null_mut(),
            a_par: std::ptr::null_mut(),
            b_par: std::ptr::null_mut(),
            x_par: std::ptr::null_mut(),
            comm,
        };
        // hypre's memory location and execution policy are global; set them on every setup.
        // SAFETY: these calls take values only.
        unsafe {
            check(
                HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST),
                "HYPRE_SetMemoryLocation",
            )?;
            check(
                HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST),
                "HYPRE_SetExecutionPolicy",
            )?;
        }
        s.matrix(pmat)?;
        s.vectors(pmat.rows())?;
        s.solver(o)?;
        // SAFETY: the solver, matrix, and vectors were created above.
        let code = unsafe { HYPRE_BoomerAMGSetup(s.solver, s.a_par, s.b_par, s.x_par) };
        check(code, "HYPRE_BoomerAMGSetup")?;
        Ok(s)
    }

    fn raw_comm(&self) -> oxpetsc_core::mpi_sys::MPI_Comm {
        self.comm.raw_mpi().expect("an MPI communicator")
    }

    /// Copies `pmat` row by row; hypre splits each row into its diagonal and off-diagonal parts.
    fn matrix<T: Scalar>(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        let rows = pmat.rows();
        let n = rows.local_size();
        let start = rows.start();
        let (d, o, garray) = (pmat.diag_block(), pmat.offd_block(), pmat.garray());
        let (lo, hi) = (big(start)?, big(start + n as i64 - 1)?);
        let mut dsize = Vec::with_capacity(n);
        let mut osize = Vec::with_capacity(n);
        let mut ncols = Vec::with_capacity(n);
        let mut ids = Vec::with_capacity(n);
        let nnz = d.nnz() + o.nnz();
        let mut cols = Vec::with_capacity(nnz);
        let mut vals = Vec::with_capacity(nnz);
        for i in 0..n {
            let (dc, dv) = d.row(i);
            let (oc, ov) = o.row(i);
            dsize.push(int::<HYPRE_Int>(dc.len())?);
            osize.push(int::<HYPRE_Int>(oc.len())?);
            ncols.push(int::<HYPRE_Int>(dc.len() + oc.len())?);
            ids.push(big(start + i as i64)?);
            for (&c, &v) in dc.iter().zip(dv) {
                cols.push(big(start + c as i64)?);
                vals.push(v.re().to_f64());
            }
            for (&c, &v) in oc.iter().zip(ov) {
                cols.push(big(garray[c as usize])?);
                vals.push(v.re().to_f64());
            }
        }
        let comm = self.raw_comm();
        // SAFETY: the arrays have n entries, or nnz for cols and vals, and outlive the calls.
        unsafe {
            check(
                HYPRE_IJMatrixCreate(comm, lo, hi, lo, hi, &mut self.matrix),
                "HYPRE_IJMatrixCreate",
            )?;
            check(
                HYPRE_IJMatrixSetObjectType(self.matrix, HYPRE_PARCSR),
                "HYPRE_IJMatrixSetObjectType",
            )?;
            check(
                HYPRE_IJMatrixSetDiagOffdSizes(self.matrix, dsize.as_ptr(), osize.as_ptr()),
                "HYPRE_IJMatrixSetDiagOffdSizes",
            )?;
            check(
                HYPRE_IJMatrixInitialize_v2(self.matrix, HYPRE_MEMORY_HOST),
                "HYPRE_IJMatrixInitialize",
            )?;
            check(
                HYPRE_IJMatrixSetValues(
                    self.matrix,
                    int(n)?,
                    ncols.as_mut_ptr(),
                    ids.as_ptr(),
                    cols.as_ptr(),
                    vals.as_ptr(),
                ),
                "HYPRE_IJMatrixSetValues",
            )?;
            check(
                HYPRE_IJMatrixAssemble(self.matrix),
                "HYPRE_IJMatrixAssemble",
            )?;
            let mut obj: *mut c_void = std::ptr::null_mut();
            check(
                HYPRE_IJMatrixGetObject(self.matrix, &mut obj),
                "HYPRE_IJMatrixGetObject",
            )?;
            self.a_par = obj.cast();
        }
        Ok(())
    }

    /// Creates vectors without storage; `apply` lends them oxpetsc's arrays.
    fn vectors(&mut self, layout: &Layout) -> Result<()> {
        let n = layout.local_size() as i64;
        let (lo, hi) = (big(layout.start())?, big(layout.start() + n - 1)?);
        let comm = self.raw_comm();
        for (v, par) in [
            (&mut self.b, &mut self.b_par),
            (&mut self.x, &mut self.x_par),
        ] {
            // SAFETY: v receives a new vector; the other calls take it.
            unsafe {
                check(
                    HYPRE_IJVectorCreate(comm, lo, hi, v),
                    "HYPRE_IJVectorCreate",
                )?;
                check(
                    HYPRE_IJVectorSetObjectType(*v, HYPRE_PARCSR),
                    "HYPRE_IJVectorSetObjectType",
                )?;
                check(
                    HYPRE_IJVectorInitializeShell(*v),
                    "HYPRE_IJVectorInitializeShell",
                )?;
                let mut obj: *mut c_void = std::ptr::null_mut();
                check(
                    HYPRE_IJVectorGetObject(*v, &mut obj),
                    "HYPRE_IJVectorGetObject",
                )?;
                *par = obj.cast();
            }
        }
        Ok(())
    }

    /// Creates the solver with every setting of `o`, so hypre's defaults do not leak in.
    fn solver(&mut self, o: &Config) -> Result<()> {
        // SAFETY: HYPRE_BoomerAMGCreate writes a new solver.
        let code = unsafe { HYPRE_BoomerAMGCreate(&mut self.solver) };
        check(code, "HYPRE_BoomerAMGCreate")?;
        let s = self.solver;
        let i = |v: u32| -> Result<HYPRE_Int> { int(v as usize) };
        let cycle = match o.cycle {
            super::Cycle::V => 1,
            super::Cycle::W => 2,
        };
        let post = o.post_smoother.unwrap_or(o.smoother.adjoint());
        let smoothers = [o.smoother, post, o.coarse_solver];
        let sweeps = [o.sweeps, o.sweeps, o.coarse_sweeps];
        macro_rules! set {
            ($f:ident($($v:expr),+)) => {
                check($f(s, $($v),+), stringify!($f))?
            };
        }
        // SAFETY: s is the solver created above; the setters take values only.
        unsafe {
            set!(HYPRE_BoomerAMGSetCycleType(cycle));
            set!(HYPRE_BoomerAMGSetMaxIter(i(o.cycles)?));
            set!(HYPRE_BoomerAMGSetTol(0.0));
            set!(HYPRE_BoomerAMGSetMaxLevels(i(o.max_levels)?));
            set!(HYPRE_BoomerAMGSetMaxCoarseSize(i(o.coarse_size)?));
            set!(HYPRE_BoomerAMGSetCoarsenType(
                o.coarsening.code() as HYPRE_Int
            ));
            set!(HYPRE_BoomerAMGSetStrongThreshold(o.strong_threshold));
            set!(HYPRE_BoomerAMGSetMaxRowSum(o.max_row_sum));
            set!(HYPRE_BoomerAMGSetAggNumLevels(i(o.aggressive_levels)?));
            set!(HYPRE_BoomerAMGSetNumPaths(i(o.aggressive_paths)?));
            set!(HYPRE_BoomerAMGSetInterpType(
                o.interpolation.code() as HYPRE_Int
            ));
            set!(HYPRE_BoomerAMGSetPMaxElmts(i(o.interp_max_entries)?));
            set!(HYPRE_BoomerAMGSetTruncFactor(o.interp_trunc));
            for (k, (sm, n)) in (1..).zip(smoothers.into_iter().zip(sweeps)) {
                set!(HYPRE_BoomerAMGSetCycleRelaxType(sm.code() as HYPRE_Int, k));
                set!(HYPRE_BoomerAMGSetCycleNumSweeps(i(n)?, k));
            }
            set!(HYPRE_BoomerAMGSetRelaxOrder(HYPRE_Int::from(
                o.cf_relaxation
            )));
            set!(HYPRE_BoomerAMGSetRelaxWt(o.smoother_weight.unwrap_or(1.0)));
            set!(HYPRE_BoomerAMGSetOuterWt(o.outer_weight.unwrap_or(1.0)));
            set!(HYPRE_BoomerAMGSetNumFunctions(i(o
                .components
                .unwrap_or(1))?));
            set!(HYPRE_BoomerAMGSetPrintLevel(i(o.print_level)?));
        }
        Ok(())
    }

    /// Solves with BoomerAMG from a zero guess, `y = B x`, in place in `x` and `y`.
    fn apply(&mut self, x: &[f64], y: &mut [f64]) -> Result<()> {
        y.fill(0.0);
        // SAFETY: x and y have the local size of the vectors, which do not own them and only
        // hold them until the end of this call. hypre reads but never writes the right side.
        unsafe {
            check(
                HYPRE_IJVectorSetData(self.b, x.as_ptr().cast_mut()),
                "HYPRE_IJVectorSetData",
            )?;
            check(
                HYPRE_IJVectorSetData(self.x, y.as_mut_ptr()),
                "HYPRE_IJVectorSetData",
            )?;
            let code = HYPRE_BoomerAMGSolve(self.solver, self.a_par, self.b_par, self.x_par);
            HYPRE_IJVectorSetData(self.b, std::ptr::null_mut());
            HYPRE_IJVectorSetData(self.x, std::ptr::null_mut());
            if code == HYPRE_ERROR_CONV {
                HYPRE_ClearAllErrors();
                return Ok(());
            }
            check(code, "HYPRE_BoomerAMGSolve")
        }
    }
}

/// `v` as `f64`, when `T` is `f64`.
fn as_f64<T: Scalar>(v: &[T]) -> Option<&[f64]> {
    // SAFETY: T is f64, checked by TypeId.
    (TypeId::of::<T>() == TypeId::of::<f64>())
        .then(|| unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) })
}

fn as_f64_mut<T: Scalar>(v: &mut [T]) -> Option<&mut [f64]> {
    // SAFETY: T is f64, checked by TypeId.
    (TypeId::of::<T>() == TypeId::of::<f64>())
        .then(|| unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len()) })
}

impl<T: Scalar> Pc<T> for BoomerAmg {
    #[track_caller]
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        ensure!(
            pmat.rows().same(pmat.cols()),
            Incompatible,
            "a preconditioner needs a square matrix with equal row and column layouts"
        );
        ensure!(
            !T::IS_COMPLEX && !T::IS_DUAL,
            Unsupported,
            "hypre needs real scalars, not {}",
            T::NAME
        );
        ensure!(
            pmat.rows().space() == MemSpace::Host,
            Unsupported,
            "hypre runs on matrices in host memory"
        );
        let comm = pmat.comm();
        ensure!(
            comm.raw_mpi().is_some(),
            Unsupported,
            "hypre needs an MPI communicator, not Comm::serial()"
        );
        self.config.check()?;
        let _e = log_event!("PCSetUp");
        self.state = None;
        let hcomm = comm.dup()?;
        let state =
            comm.all_ok(initialize().and_then(|()| State::new(hcomm, pmat, &self.config)))?;
        self.state = Some((pmat.rows().clone(), Mutex::new(state)));
        Ok(())
    }

    #[track_caller]
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let Some((layout, state)) = &self.state else {
            bail!(ArgWrong, "the preconditioner is not set up");
        };
        ensure!(
            layout.same(x.layout()) && layout.same(y.layout()),
            Incompatible,
            "the vectors need the layout of the preconditioner matrix"
        );
        let _e = log_event!("PCApply");
        let mut s = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (xs, ys) = (x.cpu()?, y.cpu_mut()?);
        match (as_f64(xs), as_f64_mut(ys)) {
            (Some(xs), Some(ys)) => s.apply(xs, ys),
            _ => {
                let b: Vec<f64> = xs.iter().map(|v| v.re().to_f64()).collect();
                let mut out = vec![0.0; ys.len()];
                s.apply(&b, &mut out)?;
                for (y, v) in ys.iter_mut().zip(out) {
                    *y = T::from_f64(v);
                }
                Ok(())
            }
        }
    }
}
