//! Sparse LU and Cholesky in CUDA memory by NVIDIA's cuDSS: analysis, factorization, and
//! solves on the device, the reordering on host threads.

use crate::direct::{DirectConfig, Factorization};
use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::cudss::{self, Api, Config, Data, Handle, Matrix, check};
use oxpetsc_core::{LocalIndex, Result, Scalar, bail, ensure};
use oxpetsc_mat::{Csr, DeviceBlock};
use oxpetsc_vec::cuda::DeviceArray;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

/// Where a factorization reads its matrix.
pub(crate) enum Source<'a, T> {
    Host(&'a Csr<T>),
    Device(&'a DeviceBlock),
}

impl<T: Scalar> Source<'_, T> {
    fn shape(&self) -> (usize, usize, usize) {
        match self {
            Source::Host(a) => (a.nrows(), a.ncols(), a.nnz()),
            Source::Device(b) => (b.nrows, b.ncols, b.nnz),
        }
    }
}

/// cuDSS's objects for one factorization.
struct Objects {
    config: Config,
    data: Data,
    a: Matrix,
    b: Matrix,
    x: Matrix,
}

// SAFETY: the objects are used under the mutex of their `CudssFactors`, and cuDSS calls take the
// device's handle under the mutex of its `Cuda`.
unsafe impl Send for Objects {}

/// The cuDSS factors of one pattern, with copies of the matrix that cuDSS reads.
pub(crate) struct CudssFactors<T> {
    cuda: Arc<Cuda>,
    pattern: u64,
    n: usize,
    flops: f64,
    cholesky: bool,
    factored: bool,
    // The pattern and values that cuDSS reads through `objects.a`.
    _rowptr: DeviceArray<LocalIndex>,
    _cols: DeviceArray<LocalIndex>,
    values: DeviceArray<T>,
    objects: Mutex<Objects>,
}

/// The `cudaDataType_t` of `T`.
fn value_type<T: Scalar>() -> Result<i32> {
    Ok(
        match (T::IS_DUAL, T::IS_COMPLEX, 8 * size_of::<T::Real>()) {
            (false, false, 32) => cudss::R_32F,
            (false, false, 64) => cudss::R_64F,
            (false, true, 32) => cudss::C_32F,
            (false, true, 64) => cudss::C_64F,
            _ => bail!(Unsupported, "cuDSS has no direct solve for {}", T::NAME),
        },
    )
}

/// Host threads for reorderings: the cores over the processes on this node.
pub(crate) fn default_threads() -> usize {
    let local = ["MPI_LOCALNRANKS", "OMPI_COMM_WORLD_LOCAL_SIZE"]
        .iter()
        .find_map(|v| std::env::var(v).ok()?.parse::<usize>().ok())
        .unwrap_or(1);
    let cores = std::thread::available_parallelism().map_or(1, |c| c.get());
    (cores / local.max(1)).max(1)
}

impl<T: Scalar> CudssFactors<T> {
    /// Copies the pattern of `src` and analyzes it.
    ///
    /// # Errors
    ///
    /// `Unsupported` for scalar types cuDSS lacks, `Device` if cuDSS fails.
    #[track_caller]
    pub(crate) fn new(
        cuda: &Arc<Cuda>,
        kind: Factorization,
        config: &DirectConfig,
        pattern: u64,
        src: &Source<'_, T>,
    ) -> Result<Self> {
        let vt = value_type::<T>()?;
        let (n, ncols, nnz) = src.shape();
        ensure!(
            n == ncols,
            Incompatible,
            "a direct solve needs a square matrix, not {n}x{ncols}"
        );
        // The analysis reads the values too (matching and pivots).
        let mut rowptr = DeviceArray::zeros(cuda, n + 1)?;
        let mut cols = DeviceArray::zeros(cuda, nnz)?;
        let mut values = DeviceArray::zeros(cuda, nnz)?;
        match src {
            Source::Host(a) => {
                let r: Vec<LocalIndex> = a.rowptr().iter().map(|&p| p as LocalIndex).collect();
                rowptr.copy_from_host(&r)?;
                cols.copy_from_host(a.col_indices())?;
                values.copy_from_host(a.values())?;
            }
            // SAFETY: the block holds n + 1 offsets and nnz columns and values in CUDA memory.
            Source::Device(b) => unsafe {
                rowptr.copy_in(0, b.rowptr, n + 1)?;
                cols.copy_in(0, b.cols, nnz)?;
                values.copy_in(0, b.values, nnz)?;
            },
        }
        let it = if size_of::<LocalIndex>() == 4 {
            cudss::R_32I
        } else {
            cudss::R_64I
        };
        let mtype = match (kind, T::IS_COMPLEX) {
            (Factorization::Lu, _) => cudss::MTYPE_GENERAL,
            (Factorization::Cholesky, false) => cudss::MTYPE_SPD,
            (Factorization::Cholesky, true) => cudss::MTYPE_HPD,
        };
        let deterministic = i32::from(config.deterministic);
        let threads = config.threads.unwrap_or_else(default_threads) as i32;
        let objects = cuda.with_cudss(|api, h, threaded| {
            let mut o = Objects {
                config: std::ptr::null_mut(),
                data: std::ptr::null_mut(),
                a: std::ptr::null_mut(),
                b: std::ptr::null_mut(),
                x: std::ptr::null_mut(),
            };
            // SAFETY: each call writes a new object or sets a parameter of one, with sizes of the
            // values given; the matrix addresses are live device arrays of the stated types,
            // which the factors own and keep.
            unsafe {
                check((api.config_create)(&mut o.config), "config")?;
                let set = |p, v: &i32| {
                    check(
                        (api.config_set)(o.config, p, (v as *const i32).cast(), 4),
                        "config",
                    )
                };
                set(cudss::CONFIG_DETERMINISTIC_MODE, &deterministic)?;
                if threaded && threads > 1 {
                    set(cudss::CONFIG_HOST_NTHREADS, &threads)?;
                }
                check((api.data_create)(h, &mut o.data), "data")?;
                let (n, nnz) = (n as i64, nnz as i64);
                check(
                    (api.matrix_create_csr)(
                        &mut o.a,
                        n,
                        n,
                        nnz,
                        rowptr.ptr() as *const c_void,
                        std::ptr::null(),
                        cols.ptr() as *const c_void,
                        values.ptr() as *const c_void,
                        it,
                        it,
                        vt,
                        mtype,
                        0,
                        0,
                    ),
                    "matrix",
                )?;
                for m in [&mut o.b, &mut o.x] {
                    check(
                        (api.matrix_create_dn)(m, n, 1, n, std::ptr::null(), vt, 0),
                        "matrix",
                    )?;
                }
                check(
                    (api.execute)(h, cudss::PHASE_ANALYSIS, o.config, o.data, o.a, o.x, o.b),
                    "analysis",
                )?;
            }
            Ok(o)
        })?;
        Ok(CudssFactors {
            cuda: cuda.clone(),
            pattern,
            n,
            flops: 0.0,
            cholesky: kind == Factorization::Cholesky,
            factored: false,
            _rowptr: rowptr,
            _cols: cols,
            values,
            objects: Mutex::new(objects),
        })
    }

    /// The pattern analyzed.
    pub(crate) fn pattern(&self) -> u64 {
        self.pattern
    }

    /// The flops of one solve.
    pub(crate) fn flops(&self) -> f64 {
        self.flops
    }

    /// Factors the values of `src`, which has the analyzed pattern.
    ///
    /// # Errors
    ///
    /// `ZeroPivot` if a Cholesky factorization meets a pivot that is not positive, `Device` if
    /// cuDSS fails.
    #[track_caller]
    pub(crate) fn factor(&mut self, src: &Source<'_, T>) -> Result<()> {
        let nnz = self.values.len();
        match src {
            Source::Host(a) => self.values.copy_from_host(a.values())?,
            // SAFETY: the block holds nnz values of the analyzed pattern in CUDA memory.
            Source::Device(b) => unsafe { self.values.copy_in(0, b.values, nnz)? },
        }
        let phase = if self.factored {
            cudss::PHASE_REFACTORIZATION
        } else {
            cudss::PHASE_FACTORIZATION
        };
        let o = self.objects.get_mut().unwrap_or_else(|e| e.into_inner());
        let (info, lu_nnz) = self.cuda.with_cudss(|api, h, _| {
            // SAFETY: the objects are live; the matrix reads the factors' own arrays.
            unsafe {
                check(
                    (api.execute)(h, phase, o.config, o.data, o.a, o.x, o.b),
                    "factorization",
                )?;
                Ok((
                    get::<i32>(api, h, o.data, cudss::DATA_INFO)?,
                    get::<i64>(api, h, o.data, cudss::DATA_LU_NNZ)?,
                ))
            }
        })?;
        ensure!(
            info == 0,
            ZeroPivot,
            "the factorization met a pivot that is not positive (cuDSS info {info})"
        );
        self.factored = true;
        // Two flops per entry of the factors; a Cholesky factor serves both triangles.
        let uses = if self.cholesky { 2.0 } else { 1.0 };
        self.flops = 2.0 * uses * lu_nnz as f64 - self.n as f64;
        Ok(())
    }

    /// Solves `A y = x` for the vectors at device addresses `x` and `y`.
    ///
    /// # Safety
    ///
    /// `x` and `y` must address `n` entries of `T` each in live memory of the device.
    ///
    /// # Errors
    ///
    /// `Device` if cuDSS fails.
    #[track_caller]
    pub(crate) unsafe fn apply(&self, x: u64, y: u64) -> Result<()> {
        let o = self.objects.lock().unwrap_or_else(|e| e.into_inner());
        self.cuda.with_cudss(|api, h, _| {
            // SAFETY: the objects are live, and x and y address n entries by the caller's
            // contract.
            unsafe {
                check((api.matrix_set_values)(o.b, x as *const c_void), "matrix")?;
                check((api.matrix_set_values)(o.x, y as *mut c_void), "matrix")?;
                check(
                    (api.execute)(h, cudss::PHASE_SOLVE, o.config, o.data, o.a, o.x, o.b),
                    "solve",
                )
            }
        })
    }
}

/// Reads data parameter `p` of type `V`.
///
/// # Safety
///
/// `p` must be a parameter of type `V`, and the handle and data live.
unsafe fn get<V: Default>(api: &Api, h: Handle, data: Data, p: i32) -> Result<V> {
    let mut v = V::default();
    let mut written = 0;
    // SAFETY: by the caller's contract, `v` has the parameter's size.
    let status = unsafe {
        (api.data_get)(
            h,
            data,
            p,
            (&mut v as *mut V).cast(),
            size_of::<V>(),
            &mut written,
        )
    };
    check(status, "data")?;
    Ok(v)
}

impl<T> Drop for CudssFactors<T> {
    fn drop(&mut self) {
        let o = self.objects.get_mut().unwrap_or_else(|e| e.into_inner());
        let _ = self.cuda.with_cudss(|api, h, _| {
            // SAFETY: the objects are live and destroyed once; the stream orders the frees of
            // the arrays after work that reads them.
            unsafe {
                for m in [o.a, o.b, o.x] {
                    (api.matrix_destroy)(m);
                }
                (api.data_destroy)(h, o.data);
                (api.config_destroy)(o.config);
            }
            Ok(())
        });
    }
}
