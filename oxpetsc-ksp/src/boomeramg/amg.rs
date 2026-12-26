//! BoomerAMG on a copy of the matrix in hypre's ParCSR format, in host memory or, with hypre
//! built for GPUs, in CUDA memory.

use super::ffi::*;
use super::{Coarsening, Config, Smoother};
use crate::Pc;
use oxpetsc_core::{Comm, MemSpace, RealScalar, Result, Scalar, bail, ensure, log_event};
use oxpetsc_mat::CsrMat;
use oxpetsc_vec::{Layout, Vector};
use std::any::TypeId;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// hypre's BoomerAMG as a preconditioner (`-pc_type boomeramg`), with the settings of a
/// [`Config`]. It copies the matrix into hypre at setup and lends hypre the vectors' arrays.
/// With hypre built for GPUs and the matrix in CUDA memory, hypre sets up and solves on the
/// device, the matrix copied there without the host.
///
/// The matrix needs real scalars and an MPI communicator. `f32` needs hypre built with mixed
/// precision (`-DHYPRE_ENABLE_MIXED_PRECISION=ON`), and then runs in single precision.
pub struct BoomerAmg {
    config: Config,
    state: Option<(Arc<Layout>, Mutex<Hypre>)>,
    #[cfg(all(feature = "cuda", hypre_gpu))]
    pattern32: Option<DevicePattern<f32>>,
    #[cfg(all(feature = "cuda", hypre_gpu))]
    pattern64: Option<DevicePattern<f64>>,
}

/// The matrix's pattern in hypre's order in CUDA memory: each row's diagonal block entries,
/// then its off-diagonal ones, with global columns, and where each value comes from.
#[cfg(all(feature = "cuda", hypre_gpu))]
struct DevicePattern<R: Copy> {
    key: (Arc<Layout>, (u64, u64), Vec<oxpetsc_core::GlobalIndex>),
    dsize: Vec<HYPRE_Int>,
    osize: Vec<HYPRE_Int>,
    ncols: DeviceArray<HYPRE_Int>,
    rows: DeviceArray<HYPRE_BigInt>,
    cols: DeviceArray<HYPRE_BigInt>,
    src: DeviceArray<u64>,
    values: DeviceArray<R>,
}

#[cfg(all(feature = "cuda", hypre_gpu))]
use oxpetsc_vec::cuda::DeviceArray;

#[cfg(all(feature = "cuda", hypre_gpu))]
impl<R: HypreReal> DevicePattern<R> {
    #[track_caller]
    fn new<T: Scalar>(pmat: &CsrMat<T>) -> Result<Self> {
        let Some(cuda) = pmat.comm().device().cuda() else {
            bail!(Unsupported, "the matrix's communicator has no CUDA device");
        };
        let rows = pmat.rows();
        let (n, start) = (rows.local_size(), rows.start());
        let (d, o, garray) = (pmat.diag_block(), pmat.offd_block(), pmat.garray());
        let nd = d.nnz();
        let (mut dsize, mut osize, mut ncols, mut ids) = (vec![], vec![], vec![], vec![]);
        let (mut cols, mut src) = (Vec::new(), Vec::new());
        for i in 0..n {
            let (dc, _) = d.row(i);
            let (oc, _) = o.row(i);
            dsize.push(int::<HYPRE_Int>(dc.len())?);
            osize.push(int::<HYPRE_Int>(oc.len())?);
            ncols.push(int::<HYPRE_Int>(dc.len() + oc.len())?);
            ids.push(big(start + i as i64)?);
            for (e, &c) in dc.iter().enumerate() {
                cols.push(big(start + c as i64)?);
                src.push((d.rowptr()[i] + e) as u64);
            }
            for (e, &c) in oc.iter().enumerate() {
                cols.push(big(garray[c as usize])?);
                src.push((nd + o.rowptr()[i] + e) as u64);
            }
        }
        Ok(DevicePattern {
            key: (rows.clone(), pmat.pattern_ids(), garray.to_vec()),
            dsize,
            osize,
            ncols: DeviceArray::from_host(cuda, &ncols)?,
            rows: DeviceArray::from_host(cuda, &ids)?,
            values: DeviceArray::zeros(cuda, cols.len())?,
            cols: DeviceArray::from_host(cuda, &cols)?,
            src: DeviceArray::from_host(cuda, &src)?,
        })
    }

    fn matches<T: Scalar>(&self, pmat: &CsrMat<T>) -> bool {
        self.key.0.same(pmat.rows())
            && self.key.1 == pmat.pattern_ids()
            && self.key.2 == pmat.garray()
    }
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
            #[cfg(all(feature = "cuda", hypre_gpu))]
            pattern32: None,
            #[cfg(all(feature = "cuda", hypre_gpu))]
            pattern64: None,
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
struct State<R: HypreReal> {
    api: &'static Api<R>,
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
unsafe impl<R: HypreReal> Send for State<R> {}

impl<R: HypreReal> Drop for State<R> {
    fn drop(&mut self) {
        // SAFETY: each handle is null or was created by hypre and is destroyed once.
        unsafe {
            if !self.solver.is_null() {
                (self.api.BoomerAMGDestroy)(self.solver);
            }
            for v in [self.b, self.x] {
                if !v.is_null() {
                    (self.api.IJVectorDestroy)(v);
                }
            }
            if !self.matrix.is_null() {
                (self.api.IJMatrixDestroy)(self.matrix);
            }
        }
    }
}

/// Where hypre computes: its memory location and execution policy are global, so every setup
/// and solve sets them.
fn place(device: bool) -> Result<()> {
    let (memory, exec) = if device {
        (HYPRE_MEMORY_DEVICE, HYPRE_EXEC_DEVICE)
    } else {
        (HYPRE_MEMORY_HOST, HYPRE_EXEC_HOST)
    };
    // SAFETY: these calls take values only.
    unsafe {
        check(HYPRE_SetMemoryLocation(memory), "HYPRE_SetMemoryLocation")?;
        check(HYPRE_SetExecutionPolicy(exec), "HYPRE_SetExecutionPolicy")
    }
}

impl<R: HypreReal> State<R> {
    /// hypre's objects for `pmat`, copied from host memory, or from `pattern` in CUDA memory,
    /// whose values the caller has gathered.
    fn new<T: Scalar>(
        comm: Comm,
        pmat: &CsrMat<T>,
        o: &Config,
        #[cfg(all(feature = "cuda", hypre_gpu))] pattern: Option<&DevicePattern<R>>,
    ) -> Result<State<R>> {
        #[cfg(not(all(feature = "cuda", hypre_gpu)))]
        let device = false;
        #[cfg(all(feature = "cuda", hypre_gpu))]
        let device = pattern.is_some();
        let Some(api) = R::API else {
            bail!(
                Unsupported,
                "this hypre has no single precision; build it with mixed precision \
                 (-DHYPRE_ENABLE_MIXED_PRECISION=ON)"
            );
        };
        let mut s = State {
            api,
            solver: std::ptr::null_mut(),
            matrix: std::ptr::null_mut(),
            b: std::ptr::null_mut(),
            x: std::ptr::null_mut(),
            a_par: std::ptr::null_mut(),
            b_par: std::ptr::null_mut(),
            x_par: std::ptr::null_mut(),
            comm,
        };
        place(device)?;
        #[cfg(all(feature = "cuda", hypre_gpu))]
        if let Some(p) = pattern {
            let aware = HYPRE_Int::from(pmat.comm().device().gpu_aware_mpi());
            // SAFETY: these calls take values only.
            unsafe {
                check(HYPRE_SetGpuAwareMPI(aware), "HYPRE_SetGpuAwareMPI")?;
                check(HYPRE_SetSpGemmUseVendor(1), "HYPRE_SetSpGemmUseVendor")?;
            }
            s.device_matrix(pmat, p)?;
        } else {
            s.matrix(pmat)?;
        }
        #[cfg(not(all(feature = "cuda", hypre_gpu)))]
        s.matrix(pmat)?;
        s.vectors(pmat.rows())?;
        s.solver(o, device)?;
        // SAFETY: the solver, matrix, and vectors were created above.
        let code = unsafe { (s.api.BoomerAMGSetup)(s.solver, s.a_par, s.b_par, s.x_par) };
        check(code, "HYPRE_BoomerAMGSetup")?;
        Ok(s)
    }

    /// Copies the matrix from `p`, in CUDA memory with its values gathered, into hypre there.
    #[cfg(all(feature = "cuda", hypre_gpu))]
    fn device_matrix<T: Scalar>(&mut self, pmat: &CsrMat<T>, p: &DevicePattern<R>) -> Result<()> {
        let rows = pmat.rows();
        let (start, n) = (rows.start(), rows.local_size());
        let (lo, hi) = (big(start)?, big(start + n as i64 - 1)?);
        let comm = self.raw_comm();
        // SAFETY: the size arrays are on the host with n entries; the device arrays hold n
        // counts and row indices and the columns and values of every entry, live until the
        // matrix is assembled.
        unsafe {
            check(
                (self.api.IJMatrixCreate)(comm, lo, hi, lo, hi, &mut self.matrix),
                "HYPRE_IJMatrixCreate",
            )?;
            check(
                (self.api.IJMatrixSetObjectType)(self.matrix, HYPRE_PARCSR),
                "HYPRE_IJMatrixSetObjectType",
            )?;
            check(
                (self.api.IJMatrixSetDiagOffdSizes)(
                    self.matrix,
                    p.dsize.as_ptr(),
                    p.osize.as_ptr(),
                ),
                "HYPRE_IJMatrixSetDiagOffdSizes",
            )?;
            check(
                (self.api.IJMatrixInitialize_v2)(self.matrix, HYPRE_MEMORY_DEVICE),
                "HYPRE_IJMatrixInitialize",
            )?;
            check(
                (self.api.IJMatrixSetValues)(
                    self.matrix,
                    int(n)?,
                    p.ncols.ptr() as *mut HYPRE_Int,
                    p.rows.ptr() as *const HYPRE_BigInt,
                    p.cols.ptr() as *const HYPRE_BigInt,
                    p.values.ptr() as *const R,
                ),
                "HYPRE_IJMatrixSetValues",
            )?;
            check(
                (self.api.IJMatrixAssemble)(self.matrix),
                "HYPRE_IJMatrixAssemble",
            )?;
            let mut obj: *mut c_void = std::ptr::null_mut();
            check(
                (self.api.IJMatrixGetObject)(self.matrix, &mut obj),
                "HYPRE_IJMatrixGetObject",
            )?;
            self.a_par = obj.cast();
        }
        Ok(())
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
        let mut vals: Vec<R> = Vec::with_capacity(nnz);
        for i in 0..n {
            let (dc, dv) = d.row(i);
            let (oc, ov) = o.row(i);
            dsize.push(int::<HYPRE_Int>(dc.len())?);
            osize.push(int::<HYPRE_Int>(oc.len())?);
            ncols.push(int::<HYPRE_Int>(dc.len() + oc.len())?);
            ids.push(big(start + i as i64)?);
            for (&c, &v) in dc.iter().zip(dv) {
                cols.push(big(start + c as i64)?);
                vals.push(R::from_f64(v.re().to_f64()));
            }
            for (&c, &v) in oc.iter().zip(ov) {
                cols.push(big(garray[c as usize])?);
                vals.push(R::from_f64(v.re().to_f64()));
            }
        }
        let comm = self.raw_comm();
        // SAFETY: the arrays have n entries, or nnz for cols and vals, and outlive the calls.
        unsafe {
            check(
                (self.api.IJMatrixCreate)(comm, lo, hi, lo, hi, &mut self.matrix),
                "HYPRE_IJMatrixCreate",
            )?;
            check(
                (self.api.IJMatrixSetObjectType)(self.matrix, HYPRE_PARCSR),
                "HYPRE_IJMatrixSetObjectType",
            )?;
            check(
                (self.api.IJMatrixSetDiagOffdSizes)(self.matrix, dsize.as_ptr(), osize.as_ptr()),
                "HYPRE_IJMatrixSetDiagOffdSizes",
            )?;
            check(
                (self.api.IJMatrixInitialize_v2)(self.matrix, HYPRE_MEMORY_HOST),
                "HYPRE_IJMatrixInitialize",
            )?;
            check(
                (self.api.IJMatrixSetValues)(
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
                (self.api.IJMatrixAssemble)(self.matrix),
                "HYPRE_IJMatrixAssemble",
            )?;
            let mut obj: *mut c_void = std::ptr::null_mut();
            check(
                (self.api.IJMatrixGetObject)(self.matrix, &mut obj),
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
                    (self.api.IJVectorCreate)(comm, lo, hi, v),
                    "HYPRE_IJVectorCreate",
                )?;
                check(
                    (self.api.IJVectorSetObjectType)(*v, HYPRE_PARCSR),
                    "HYPRE_IJVectorSetObjectType",
                )?;
                check(
                    (self.api.IJVectorInitializeShell)(*v),
                    "HYPRE_IJVectorInitializeShell",
                )?;
                let mut obj: *mut c_void = std::ptr::null_mut();
                check(
                    (self.api.IJVectorGetObject)(*v, &mut obj),
                    "HYPRE_IJVectorGetObject",
                )?;
                *par = obj.cast();
            }
        }
        Ok(())
    }

    /// Creates the solver with every setting of `o`, so hypre's defaults do not leak in, and
    /// hypre's GPU settings on the device.
    fn solver(&mut self, o: &Config, device: bool) -> Result<()> {
        // SAFETY: HYPRE_BoomerAMGCreate writes a new solver.
        let code = unsafe { (self.api.BoomerAMGCreate)(&mut self.solver) };
        check(code, "HYPRE_BoomerAMGCreate")?;
        let s = self.solver;
        let api = self.api;
        let i = |v: u32| -> Result<HYPRE_Int> { int(v as usize) };
        let cycle = match o.cycle {
            super::Cycle::V => 1,
            super::Cycle::W => 2,
        };
        let (coarsening, smoother) = if device {
            (Coarsening::Pmis, Smoother::L1Jacobi)
        } else {
            (Coarsening::Hmis, Smoother::L1Gs)
        };
        let coarsening = o.coarsening.unwrap_or(coarsening);
        let smoother = o.smoother.unwrap_or(smoother);
        let post = o.post_smoother.unwrap_or(smoother.adjoint());
        let smoothers = [smoother, post, o.coarse_solver];
        if device {
            // hypre 3.2 on GPUs crashes on these, or gives wrong results (CG).
            ensure!(
                matches!(coarsening, Coarsening::Pmis | Coarsening::Hmis),
                Unsupported,
                "hypre on GPUs coarsens with pmis or hmis only, not {coarsening:?}"
            );
            ensure!(
                !matches!(
                    o.interpolation,
                    super::Interpolation::Classical
                        | super::Interpolation::Standard
                        | super::Interpolation::ExtICc
                ),
                Unsupported,
                "hypre on GPUs has no {:?} interpolation; use ext+i, ext, direct, multipass, \
                 ext+i-mm, or ext+e-mm",
                o.interpolation
            );
            if let Some(bad) = smoothers
                .iter()
                .find(|s| matches!(s, Smoother::Jacobi | Smoother::Cg))
            {
                bail!(
                    Unsupported,
                    "hypre on GPUs has no {bad:?} smoother; use l1-jacobi or chebyshev"
                );
            }
        }
        let sweeps = [o.sweeps, o.sweeps, o.coarse_sweeps];
        macro_rules! set {
            ($f:ident($($v:expr),+)) => {
                check((api.$f)(s, $($v),+), stringify!($f))?
            };
        }
        // SAFETY: s is the solver created above; the setters take values only.
        unsafe {
            set!(BoomerAMGSetCycleType(cycle));
            set!(BoomerAMGSetMaxIter(i(o.cycles)?));
            set!(BoomerAMGSetTol(R::from_f64(0.0)));
            set!(BoomerAMGSetMaxLevels(i(o.max_levels)?));
            set!(BoomerAMGSetMaxCoarseSize(i(o.coarse_size)?));
            set!(BoomerAMGSetCoarsenType(coarsening.code() as HYPRE_Int));
            set!(BoomerAMGSetStrongThreshold(R::from_f64(o.strong_threshold)));
            set!(BoomerAMGSetMaxRowSum(R::from_f64(o.max_row_sum)));
            set!(BoomerAMGSetAggNumLevels(i(o.aggressive_levels)?));
            set!(BoomerAMGSetNumPaths(i(o.aggressive_paths)?));
            set!(BoomerAMGSetInterpType(o.interpolation.code() as HYPRE_Int));
            set!(BoomerAMGSetPMaxElmts(i(o.interp_max_entries)?));
            set!(BoomerAMGSetTruncFactor(R::from_f64(o.interp_trunc)));
            for (k, (sm, n)) in (1..).zip(smoothers.into_iter().zip(sweeps)) {
                set!(BoomerAMGSetCycleRelaxType(sm.code() as HYPRE_Int, k));
                set!(BoomerAMGSetCycleNumSweeps(i(n)?, k));
            }
            set!(BoomerAMGSetRelaxOrder(HYPRE_Int::from(o.cf_relaxation)));
            set!(BoomerAMGSetRelaxWt(R::from_f64(
                o.smoother_weight.unwrap_or(1.0)
            )));
            set!(BoomerAMGSetOuterWt(R::from_f64(
                o.outer_weight.unwrap_or(1.0)
            )));
            set!(BoomerAMGSetNumFunctions(i(o.components.unwrap_or(1))?));
            set!(BoomerAMGSetPrintLevel(i(o.print_level)?));
            // hypre's choices for GPUs, as PCHYPRE's: the transposes kept for the Galerkin
            // product, which takes two steps, and aggressive coarsening's interpolation.
            let gpu = HYPRE_Int::from(device);
            set!(BoomerAMGSetKeepTranspose(gpu));
            set!(BoomerAMGSetModuleRAP2(gpu));
            set!(BoomerAMGSetAggInterpType(if device { 7 } else { 4 }));
        }
        Ok(())
    }

    /// Solves with BoomerAMG, `y = B x`, from the guess in `y`, with the vectors at `x` and `y`
    /// in hypre's memory location.
    ///
    /// # Safety
    ///
    /// `x` and `y` must address the local entries of the vectors there, which do not own them
    /// and only hold them until the end of this call. hypre reads but never writes `x`.
    unsafe fn solve(&mut self, x: *mut R, y: *mut R) -> Result<()> {
        // SAFETY: by the caller's contract.
        unsafe {
            check(
                (self.api.IJVectorSetData)(self.b, x),
                "HYPRE_IJVectorSetData",
            )?;
            check(
                (self.api.IJVectorSetData)(self.x, y),
                "HYPRE_IJVectorSetData",
            )?;
            let code = (self.api.BoomerAMGSolve)(self.solver, self.a_par, self.b_par, self.x_par);
            (self.api.IJVectorSetData)(self.b, std::ptr::null_mut());
            (self.api.IJVectorSetData)(self.x, std::ptr::null_mut());
            if code == HYPRE_ERROR_CONV {
                HYPRE_ClearAllErrors();
                return Ok(());
            }
            check(code, "HYPRE_BoomerAMGSolve")
        }
    }
}

/// hypre's objects in either precision.
enum Hypre {
    F32(State<f32>),
    F64(State<f64>),
}

/// The real types hypre computes in, with where this preconditioner keeps their objects.
trait Slot: HypreReal {
    fn wrap(s: State<Self>) -> Hypre;
    #[cfg(all(feature = "cuda", hypre_gpu))]
    fn pattern(p: &mut BoomerAmg) -> &mut Option<DevicePattern<Self>>;
}

impl Slot for f32 {
    fn wrap(s: State<f32>) -> Hypre {
        Hypre::F32(s)
    }
    #[cfg(all(feature = "cuda", hypre_gpu))]
    fn pattern(p: &mut BoomerAmg) -> &mut Option<DevicePattern<f32>> {
        &mut p.pattern32
    }
}

impl Slot for f64 {
    fn wrap(s: State<f64>) -> Hypre {
        Hypre::F64(s)
    }
    #[cfg(all(feature = "cuda", hypre_gpu))]
    fn pattern(p: &mut BoomerAmg) -> &mut Option<DevicePattern<f64>> {
        &mut p.pattern64
    }
}

impl BoomerAmg {
    /// Sets up hypre in precision `R`, which is `T`'s.
    #[track_caller]
    fn setup_in<T: Scalar, R: Slot>(&mut self, pmat: &CsrMat<T>, device: bool) -> Result<Hypre> {
        let comm = pmat.comm();
        let hcomm = comm.dup()?;
        let config = self.config;
        #[cfg(not(all(feature = "cuda", hypre_gpu)))]
        let _ = device;
        #[cfg(all(feature = "cuda", hypre_gpu))]
        {
            let pattern = if device {
                if !R::pattern(self).as_ref().is_some_and(|p| p.matches(pmat)) {
                    *R::pattern(self) = None;
                    *R::pattern(self) = Some(comm.all_ok(DevicePattern::<R>::new(pmat))?);
                }
                let p = R::pattern(self).as_ref().expect("made above");
                // SAFETY: the sources index the blocks' entries, and the values hold one per
                // source.
                comm.all_ok(unsafe { pmat.gather_device_values(&p.src, p.values.ptr()) })?;
                // hypre computes on its own streams.
                let cuda = comm.device().cuda().expect("checked by the layout");
                comm.all_ok(cuda.synchronize())?;
                Some(p)
            } else {
                None
            };
            let state = comm.all_ok(
                initialize().and_then(|()| State::<R>::new(hcomm, pmat, &config, pattern)),
            )?;
            if let Some(cuda) = comm.device().cuda().filter(|_| device) {
                comm.all_ok(cuda.synchronize())?;
            }
            Ok(R::wrap(state))
        }
        #[cfg(not(all(feature = "cuda", hypre_gpu)))]
        {
            let state =
                comm.all_ok(initialize().and_then(|()| State::<R>::new(hcomm, pmat, &config)))?;
            Ok(R::wrap(state))
        }
    }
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
        let device = pmat.rows().space() == MemSpace::Cuda;
        #[cfg(not(all(feature = "cuda", hypre_gpu)))]
        ensure!(
            !device,
            Unsupported,
            "hypre runs in CUDA memory only when built for GPUs, with oxpetsc's cuda feature"
        );
        let single = TypeId::of::<T>() == TypeId::of::<f32>();
        ensure!(
            single || TypeId::of::<T>() == TypeId::of::<f64>(),
            Unsupported,
            "hypre needs f32 or f64, not {}",
            T::NAME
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
        let state = if single {
            self.setup_in::<T, f32>(pmat, device)?
        } else {
            self.setup_in::<T, f64>(pmat, device)?
        };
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
        #[cfg(all(feature = "cuda", hypre_gpu))]
        if layout.space() == MemSpace::Cuda {
            let (Some(cuda), Some(src), Some(dst)) = (
                layout.comm().device().cuda().cloned(),
                x.device_ptr(),
                y.device_ptr_mut(),
            ) else {
                bail!(Unsupported, "the vectors are not in CUDA memory");
            };
            y.set(T::zero());
            cuda.synchronize()?;
            place(true)?;
            // SAFETY: the vectors hold the local entries of T (f32 or f64, as at setup) in CUDA
            // memory, hypre's memory location.
            unsafe {
                match &mut *s {
                    Hypre::F32(s) => s.solve(src as *mut f32, dst as *mut f32)?,
                    Hypre::F64(s) => s.solve(src as *mut f64, dst as *mut f64)?,
                }
            }
            return cuda.synchronize();
        }
        let (xs, ys) = (x.cpu()?, y.cpu_mut()?);
        ys.fill(T::zero());
        place(false)?;
        // SAFETY: T is the precision of the state, as at setup, and the slices have the local
        // size of the vectors.
        unsafe {
            match &mut *s {
                Hypre::F32(s) => s.solve(xs.as_ptr() as *mut f32, ys.as_mut_ptr() as *mut f32),
                Hypre::F64(s) => s.solve(xs.as_ptr() as *mut f64, ys.as_mut_ptr() as *mut f64),
            }
        }
    }
}
