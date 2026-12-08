//! Matrix products in CUDA memory.
//!
//! The host CSR arrays stay the reference copy. The device copy is made at the first product
//! and its values are copied again when the matrix state changes. Products use cuSPARSE, or with
//! `-device_mat_mult cpu_order` a kernel whose threads each sum one row in column order, as the
//! CPU loop does, so products match the CPU bit for bit.

use crate::Csr;
use cudarc::cusparse::sys;
use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::{
    Error, ErrorKind, LocalIndex, MatMultKernel, Result, Scalar, bail, ensure, log_event,
};
use oxpetsc_vec::cuda::{DeviceArray, HEADER, KernelArg, launch, suffix};
use oxpetsc_vec::{Sf, SfDeviceBuffers, Vector};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

const MODULE: &str = "oxpetsc_mat";

// Row products; in add mode, empty rows are left alone, as on the CPU.
const KERNELS: &str = r#"
#define CSRMV(S, T) \
extern "C" __global__ void csrmv_##S(u64 nrows, const idx* rowptr, const idx* cols, const T* vals, \
    const T* x, T* y, int add) { \
  LOOP(i, nrows) { \
    idx start = rowptr[i], end = rowptr[i + 1]; \
    if (add && start == end) continue; \
    T s = mk<T>(0, 0); \
    for (idx k = start; k < end; k++) s = s + vals[k] * x[cols[k]]; \
    y[i] = add ? y[i] + s : s; \
  } }
CSRMV(s, float)
CSRMV(d, double)
CSRMV(c, cx<float>)
CSRMV(z, cx<double>)
"#;

fn source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| format!("{HEADER}typedef {} idx;\n{KERNELS}", c_index()))
}

/// The C type of [`LocalIndex`].
fn c_index() -> &'static str {
    if size_of::<LocalIndex>() == 4 {
        "int"
    } else {
        "long long"
    }
}

#[track_caller]
fn check(status: sys::cusparseStatus_t) -> Result<()> {
    if status == sys::cusparseStatus_t::CUSPARSE_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(Error::new(
            ErrorKind::Device,
            format!("cuSPARSE: {status:?}"),
        ))
    }
}

/// A cuSPARSE descriptor of a CSR block.
struct SpMat(sys::cusparseSpMatDescr_t);

// SAFETY: the descriptor is used by one thread at a time, under the mutex of its DeviceCopy.
unsafe impl Send for SpMat {}

impl Drop for SpMat {
    fn drop(&mut self) {
        // SAFETY: the descriptor is live and dropped once.
        unsafe { sys::cusparseDestroySpMat(self.0) };
    }
}

/// A cuSPARSE descriptor of a vector in device memory.
struct DnVec(sys::cusparseDnVecDescr_t);

impl DnVec {
    #[track_caller]
    fn new(len: usize, ptr: u64, ty: sys::cudaDataType) -> Result<DnVec> {
        let mut d = std::ptr::null_mut();
        // SAFETY: creating a descriptor only records the address, length, and type.
        check(unsafe { sys::cusparseCreateDnVec(&mut d, len as i64, ptr as *mut c_void, ty) })?;
        Ok(DnVec(d))
    }
}

impl Drop for DnVec {
    fn drop(&mut self) {
        // SAFETY: the descriptor is live and dropped once.
        unsafe { sys::cusparseDestroyDnVec(self.0) };
    }
}

/// A host scalar aligned as `cuDoubleComplex`, which cuSPARSE loads with aligned instructions.
#[repr(align(16))]
struct Aligned<T>(T);

/// The cuSPARSE type of `T`, which has CUDA kernels.
fn data_type<T: 'static>() -> sys::cudaDataType {
    match suffix::<T>() {
        Some('s') => sys::cudaDataType::CUDA_R_32F,
        Some('d') => sys::cudaDataType::CUDA_R_64F,
        Some('c') => sys::cudaDataType::CUDA_C_32F,
        _ => sys::cudaDataType::CUDA_C_64F,
    }
}

/// A CSR block in CUDA memory.
struct DevCsr<T> {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    rowptr: DeviceArray<LocalIndex>,
    cols: DeviceArray<LocalIndex>,
    values: DeviceArray<T>,
    // The cuSPARSE descriptor and work buffer, made at the first library product.
    spmat: Option<SpMat>,
    buffer: Option<DeviceArray<u64>>,
}

impl<T: Scalar> DevCsr<T> {
    #[track_caller]
    fn new(cuda: &Arc<Cuda>, a: &Csr<T>) -> Result<Self> {
        ensure!(
            a.nnz() <= LocalIndex::MAX as usize,
            OutOfRange,
            "{} entries exceed the local index limit of device matrices",
            a.nnz()
        );
        let rowptr: Vec<LocalIndex> = a.rowptr().iter().map(|&p| p as LocalIndex).collect();
        Ok(DevCsr {
            nrows: a.nrows(),
            ncols: a.ncols(),
            nnz: a.nnz(),
            rowptr: DeviceArray::from_host(cuda, &rowptr)?,
            cols: DeviceArray::from_host(cuda, a.col_indices())?,
            values: DeviceArray::from_host(cuda, a.values())?,
            spmat: None,
            buffer: None,
        })
    }

    /// `y = A x`, or `y += A x` with `add`. `x` and `y` are device addresses of vectors with the
    /// column and row counts of the block.
    fn mult(
        &mut self,
        cuda: &Arc<Cuda>,
        kernel: MatMultKernel,
        x: u64,
        y: u64,
        add: bool,
    ) -> Result<()> {
        if add && self.nnz == 0 {
            return Ok(());
        }
        if kernel == MatMultKernel::CpuOrder || self.nnz == 0 {
            return self.mult_rows(cuda, x, y, add);
        }
        cuda.with_cusparse(|h| self.mult_library(cuda, h, x, y, add))
    }

    /// The product with one thread per row, in the CPU's order.
    fn mult_rows(&self, cuda: &Cuda, x: u64, y: u64, add: bool) -> Result<()> {
        let kernel = format!("csrmv_{}", suffix::<T>().expect("checked at the copy"));
        // SAFETY: csrmv_S reads rowptr[0..=nrows], the cols and values they index, and x at
        // column indices below the block's column count; it writes y[0..nrows].
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &kernel,
                self.nrows,
                &[
                    KernelArg::U64(self.nrows as u64),
                    KernelArg::U64(self.rowptr.ptr()),
                    KernelArg::U64(self.cols.ptr()),
                    KernelArg::U64(self.values.ptr()),
                    KernelArg::U64(x),
                    KernelArg::U64(y),
                    KernelArg::I32(add.into()),
                ],
            )
        }
    }

    /// The product by cuSPARSE, with its deterministic CSR algorithm.
    fn mult_library(
        &mut self,
        cuda: &Arc<Cuda>,
        h: sys::cusparseHandle_t,
        x: u64,
        y: u64,
        add: bool,
    ) -> Result<()> {
        let ty = data_type::<T>();
        let index = if size_of::<LocalIndex>() == 4 {
            sys::cusparseIndexType_t::CUSPARSE_INDEX_32I
        } else {
            sys::cusparseIndexType_t::CUSPARSE_INDEX_64I
        };
        if self.spmat.is_none() {
            let mut d = std::ptr::null_mut();
            // SAFETY: the arrays hold nrows + 1 offsets and nnz columns and values of the given
            // types, and outlive every product with the descriptor.
            check(unsafe {
                sys::cusparseCreateCsr(
                    &mut d,
                    self.nrows as i64,
                    self.ncols as i64,
                    self.nnz as i64,
                    self.rowptr.ptr() as *mut c_void,
                    self.cols.ptr() as *mut c_void,
                    self.values.ptr() as *mut c_void,
                    index,
                    index,
                    sys::cusparseIndexBase_t::CUSPARSE_INDEX_BASE_ZERO,
                    ty,
                )
            })?;
            self.spmat = Some(SpMat(d));
        }
        let mat = self.spmat.as_ref().expect("made above").0;
        let (vx, vy) = (
            DnVec::new(self.ncols, x, ty)?,
            DnVec::new(self.nrows, y, ty)?,
        );
        let (alpha, beta) = (
            Aligned(T::one()),
            Aligned(if add { T::one() } else { T::zero() }),
        );
        let (alpha, beta) = (
            &alpha.0 as *const T as *const c_void,
            &beta.0 as *const T as *const c_void,
        );
        let op = sys::cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE;
        let alg = sys::cusparseSpMVAlg_t::CUSPARSE_SPMV_CSR_ALG2;
        if self.buffer.is_none() {
            let mut size = 0;
            // SAFETY: the handle and descriptors are live; the scalars are host values of type T.
            check(unsafe {
                sys::cusparseSpMV_bufferSize(
                    h, op, alpha, mat, vx.0, beta, vy.0, ty, alg, &mut size,
                )
            })?;
            self.buffer = Some(DeviceArray::zeros(cuda, size.div_ceil(8).max(1))?);
        }
        let buffer = self.buffer.as_ref().expect("made above").ptr() as *mut c_void;
        let mut status = sys::cusparseStatus_t::CUSPARSE_STATUS_SUCCESS;
        let r = cuda.timed(|| {
            // SAFETY: as above; x has ncols entries and y nrows, and the buffer has the size
            // cuSPARSE asked for. The work is queued on the stream of `cuda`.
            status =
                unsafe { sys::cusparseSpMV(h, op, alpha, mat, vx.0, beta, vy.0, ty, alg, buffer) };
            Ok(())
        });
        cuda.result(r)?;
        check(status)
    }
}

/// The device copy of a distributed matrix and the buffers of its products.
struct DevMat<T> {
    diag: DevCsr<T>,
    offd: DevCsr<T>,
    ghosts: DeviceArray<T>,
    buffers: SfDeviceBuffers<T>,
    kernel: MatMultKernel,
    // The matrix state the values were copied at.
    state: u64,
}

/// The device copy of a [`crate::CsrMat`], made on first use. Clones start without one.
#[derive(Default)]
pub(crate) struct DeviceCopy<T>(Mutex<Option<DevMat<T>>>);

impl<T> Clone for DeviceCopy<T> {
    fn clone(&self) -> Self {
        DeviceCopy(Mutex::new(None))
    }
}

impl<T> std::fmt::Debug for DeviceCopy<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeviceCopy")
    }
}

/// The parts of a distributed matrix that a device product reads.
pub(crate) struct Parts<'a, T> {
    pub(crate) diag: &'a Csr<T>,
    pub(crate) offd: &'a Csr<T>,
    pub(crate) sf: &'a Sf,
    pub(crate) state: u64,
    pub(crate) kernel: MatMultKernel,
}

impl<T: Scalar> DeviceCopy<T> {
    /// `y = A x` with `x` and `y` in CUDA memory on `cuda`.
    pub(crate) fn mult(
        &self,
        cuda: &Arc<Cuda>,
        a: Parts<'_, T>,
        x: &Vector<T>,
        y: &mut Vector<T>,
    ) -> Result<()> {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let d = match &mut *guard {
            Some(d) if d.state == a.state => d,
            Some(d) => {
                let _e = log_event!("MatCopyToDevice");
                d.diag.values.copy_from_host(a.diag.values())?;
                d.offd.values.copy_from_host(a.offd.values())?;
                d.state = a.state;
                d
            }
            slot @ None => {
                let _e = log_event!("MatCopyToDevice");
                if suffix::<T>().is_none() {
                    bail!(
                        Unsupported,
                        "{} has no CUDA kernels",
                        std::any::type_name::<T>()
                    );
                }
                slot.insert(DevMat {
                    diag: DevCsr::new(cuda, a.diag)?,
                    offd: DevCsr::new(cuda, a.offd)?,
                    ghosts: DeviceArray::zeros(cuda, a.offd.ncols())?,
                    buffers: SfDeviceBuffers::default(),
                    kernel: a.kernel,
                    state: a.state,
                })
            }
        };
        let (Some(xp), Some(yp)) = (x.device_ptr(), y.device_ptr_mut()) else {
            bail!(Unsupported, "a device product needs vectors in CUDA memory");
        };
        let pending = a.sf.bcast_device_begin(x, &mut d.buffers)?;
        d.diag.mult(cuda, d.kernel, xp, yp, false)?;
        pending.end(&mut d.ghosts)?;
        d.offd.mult(cuda, d.kernel, d.ghosts.ptr(), yp, true)
    }
}
