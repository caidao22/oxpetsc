//! Matrices formed in CUDA memory: assembly from rows with global columns, the patterns of
//! products, transposed diagonal blocks, and rows gathered for other processes.

use super::{Aligned, DevCsr, DeviceCopy, Parts, SpMat, c_index, check, data_type, kernels_for};
use crate::csr_mat::Shape;
use cudarc::cusparse::sys;
use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::{GlobalIndex, LocalIndex, Result, Scalar, ensure};
use oxpetsc_vec::cuda::{DeviceArray, HEADER, KernelArg, exclusive_scan as scan, launch};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

const MODULE: &str = "oxpetsc_mat_build";

const KERNELS: &str = r#"
// Row offsets of blocks side by side: dp + op for the first nl + 1 rows, then base + rp.
extern "C" __global__ void concat_ptr(u64 nl, u64 nr, const idx* dp, const idx* op, const idx* rp,
    idx* out) {
  LOOP(i, nl + nr + 1) out[i] = i <= nl ? dp[i] + op[i] : dp[nl] + op[nl] + rp[i - nl];
}

// Each row: the diagonal block's entries, then the off-diagonal block's with columns mapped by
// map (or shifted by shift without one); then the rows rp, rc, rv. One thread per row.
#define CONCAT(S, T) \
extern "C" __global__ void concat_##S(u64 nl, u64 nr, const idx* dp, const idx* dc, const T* dv, \
    const idx* op, const idx* oc, const T* ov, const idx* map, idx shift, const idx* rp, \
    const idx* rc, const T* rv, const idx* out_ptr, idx* out_c, T* out_v) { \
  LOOP(i, nl + nr) { \
    idx q = out_ptr[i]; \
    if (i < nl) { \
      for (idx p = dp[i]; p < dp[i + 1]; p++, q++) { out_c[q] = dc[p]; out_v[q] = dv[p]; } \
      for (idx p = op[i]; p < op[i + 1]; p++, q++) { \
        out_c[q] = map ? map[oc[p]] : oc[p] + shift; out_v[q] = ov[p]; } \
    } else { \
      for (idx p = rp[i - nl]; p < rp[i - nl + 1]; p++, q++) { out_c[q] = rc[p]; out_v[q] = rv[p]; } \
    } \
  } }
CONCAT(s, float)
CONCAT(d, double)
CONCAT(c, cx<float>)
CONCAT(z, cx<double>)

// Sorts each row's columns by insertion, quick on the nearly sorted rows of products.
extern "C" __global__ void sort_rows(u64 n, const idx* p, idx* c) {
  LOOP(i, n) {
    for (idx a = p[i] + 1; a < p[i + 1]; a++) {
      idx v = c[a], b = a;
      while (b > p[i] && c[b - 1] > v) { c[b] = c[b - 1]; b--; }
      c[b] = v;
    }
  }
}

// Global columns of the product's columns: owned ones below nloc, then the ghosts.
extern "C" __global__ void to_global(u64 nnz, const idx* c, u64 nloc, gidx cstart,
    const gidx* ghosts, gidx* g) {
  LOOP(e, nnz) { idx k = c[e]; g[e] = (u64)k < nloc ? cstart + k : ghosts[k - nloc]; }
}

// Multiplications of a product: the lengths of B's rows that A's entries name, summed.
extern "C" __global__ void count_flops(u64 n, const idx* ap, const idx* ac, const idx* bp,
    u64* out) {
  u64 mine = 0;
  LOOP(i, n) { for (idx p = ap[i]; p < ap[i + 1]; p++) mine += bp[ac[p] + 1] - bp[ac[p]]; }
  add_count(out, mine);
}

// Rows with global columns: row i at stride * i with length p[i], or at p[i] to p[i + 1].
__device__ __forceinline__ void row_range(u64 i, u64 stride, const idx* p, u64* lo, u64* hi) {
  if (stride) { *lo = i * stride; *hi = *lo + p[i]; } else { *lo = p[i]; *hi = p[i + 1]; }
}

// The entries of each row in owned columns (cstart to cend) and in others.
extern "C" __global__ void split_counts(u64 n, u64 stride, const idx* p, const gidx* g,
    gidx cstart, gidx cend, idx* dn, idx* on) {
  LOOP(i, n) {
    u64 lo, hi; row_range(i, stride, p, &lo, &hi);
    idx d = 0;
    for (u64 e = lo; e < hi; e++) d += g[e] >= cstart && g[e] < cend;
    dn[i] = d; on[i] = (idx)(hi - lo) - d;
  } }

// Splits the rows into the diagonal block, with local columns, and the off-diagonal entries,
// with global columns (og).
#define SPLIT(S, T) \
extern "C" __global__ void split_##S(u64 n, u64 stride, const idx* p, const gidx* g, const T* v, \
    gidx cstart, gidx cend, const idx* dp, const idx* op, idx* dc, T* dv, gidx* og, T* ov) { \
  LOOP(i, n) { \
    u64 lo, hi; row_range(i, stride, p, &lo, &hi); \
    idx d = dp[i], o = op[i]; \
    for (u64 e = lo; e < hi; e++) { \
      if (g[e] >= cstart && g[e] < cend) { dc[d] = (idx)(g[e] - cstart); dv[d++] = v[e]; } \
      else { og[o] = g[e]; ov[o++] = v[e]; } \
    } \
  } }
SPLIT(s, float)
SPLIT(d, double)
SPLIT(c, cx<float>)
SPLIT(z, cx<double>)

// The position of each global column in garray, increasing.
extern "C" __global__ void map_ghosts(u64 nnz, const gidx* og, const gidx* garray, u64 ng,
    idx* oc) {
  LOOP(e, nnz) {
    u64 lo = 0, hi = ng;
    while (lo < hi) { u64 m = lo + (hi - lo) / 2; if (garray[m] < og[e]) lo = m + 1; else hi = m; }
    oc[e] = (idx)lo;
  } }

// The lengths of rows ids of a matrix's blocks.
extern "C" __global__ void gather_lens(u64 m, const idx* ids, const idx* dp, const idx* op,
    idx* lens) {
  LOOP(j, m) { idx i = ids[j]; lens[j] = dp[i + 1] - dp[i] + op[i + 1] - op[i]; } }

// Rows ids of a matrix's blocks at offs: columns as codes (k for the diagonal block's column k,
// -1 - k for the off-diagonal block's), unless codes is null, and values.
#define GATHER(S, T) \
extern "C" __global__ void gather_##S(u64 m, const idx* ids, const idx* dp, const idx* dc, \
    const T* dv, const idx* op, const idx* oc, const T* ov, const idx* offs, idx* codes, T* v) { \
  LOOP(j, m) { \
    idx i = ids[j], q = offs[j]; \
    for (idx p = dp[i]; p < dp[i + 1]; p++, q++) { if (codes) codes[q] = dc[p]; v[q] = dv[p]; } \
    for (idx p = op[i]; p < op[i + 1]; p++, q++) { if (codes) codes[q] = -1 - oc[p]; v[q] = ov[p]; } \
  } }
GATHER(s, float)
GATHER(d, double)
GATHER(c, cx<float>)
GATHER(z, cx<double>)
"#;

fn source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        format!(
            "{HEADER}typedef {} idx;\ntypedef long long gidx;\n{KERNELS}",
            c_index()
        )
    })
}

fn ptr<T: Copy + Default + 'static>(a: &DeviceArray<T>) -> KernelArg {
    KernelArg::U64(a.ptr())
}

fn int(v: usize) -> KernelArg {
    KernelArg::U64(v as u64)
}

/// Launches `kernel` of this module over `len` threads.
///
/// # Safety
///
/// As [`launch`].
unsafe fn run(cuda: &Cuda, kernel: &str, len: usize, args: &[KernelArg]) -> Result<()> {
    // SAFETY: the caller's.
    unsafe { launch(cuda, MODULE, source(), kernel, len, args) }
}

/// Rows of a matrix in CUDA memory with global columns, as device kernels write them, for
/// [`crate::CsrMat::from_device_rows`].
pub struct DeviceRows<T> {
    nrows: usize,
    // With a stride, row i starts at i * stride and has ptr[i] entries; else it holds entries
    // ptr[i]..ptr[i + 1].
    stride: usize,
    ptr: DeviceArray<LocalIndex>,
    cols: DeviceArray<GlobalIndex>,
    values: DeviceArray<T>,
}

impl<T: Scalar> DeviceRows<T> {
    /// Rows of at most `width` entries: row `i` holds the `lens[i]` columns from
    /// `cols[i * width]` and their values.
    ///
    /// # Safety
    ///
    /// Every length must be at most `width`, `cols` and `values` must hold `width` entries per
    /// row, and each row's columns must increase strictly within the matrix's columns.
    ///
    /// # Errors
    ///
    /// `Incompatible` if the arrays' lengths disagree.
    #[track_caller]
    pub unsafe fn padded(
        width: usize,
        lens: DeviceArray<LocalIndex>,
        cols: DeviceArray<GlobalIndex>,
        values: DeviceArray<T>,
    ) -> Result<Self> {
        ensure!(
            width > 0 && cols.len() == lens.len() * width && values.len() == cols.len(),
            Incompatible,
            "{} rows of width {width} need as many columns and values, not {} and {}",
            lens.len(),
            cols.len(),
            values.len()
        );
        Ok(DeviceRows {
            nrows: lens.len(),
            stride: width,
            ptr: lens,
            cols,
            values,
        })
    }

    /// Rows in compressed form: row `i` holds `cols[rowptr[i]..rowptr[i + 1]]` and their values.
    ///
    /// # Safety
    ///
    /// `rowptr` must start at 0, not decrease, and end at the number of columns, and each row's
    /// columns must increase strictly within the matrix's columns.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `rowptr` is empty or the columns and values differ in number.
    #[track_caller]
    pub unsafe fn compressed(
        rowptr: DeviceArray<LocalIndex>,
        cols: DeviceArray<GlobalIndex>,
        values: DeviceArray<T>,
    ) -> Result<Self> {
        ensure!(
            !rowptr.is_empty() && values.len() == cols.len(),
            Incompatible,
            "rows need row offsets and as many columns as values"
        );
        Ok(DeviceRows {
            nrows: rowptr.len() - 1,
            stride: 0,
            ptr: rowptr,
            cols,
            values,
        })
    }

    /// The number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }
}

/// The blocks of a matrix with owned columns `cstart..cend` (of `ncols_global`) from `rows`, in
/// CUDA memory, with the off-process columns they use, increasing. Not collective.
#[track_caller]
pub(crate) fn assemble_rows<T: Scalar>(
    cuda: &Arc<Cuda>,
    rows: &DeviceRows<T>,
    cstart: GlobalIndex,
    cend: GlobalIndex,
) -> Result<(DeviceCopy<T>, Shape, Vec<GlobalIndex>)> {
    let s = kernels_for::<T>()?;
    let n = rows.nrows;
    let (dn, on) = (
        DeviceArray::<LocalIndex>::zeros(cuda, n)?,
        DeviceArray::<LocalIndex>::zeros(cuda, n)?,
    );
    let range = [KernelArg::U64(cstart as u64), KernelArg::U64(cend as u64)];
    // SAFETY: split_counts reads each row's columns, within the arrays by DeviceRows' contract,
    // and writes dn and on at the n rows.
    unsafe {
        run(
            cuda,
            "split_counts",
            n,
            &[
                int(n),
                int(rows.stride),
                ptr(&rows.ptr),
                ptr(&rows.cols),
                range[0],
                range[1],
                ptr(&dn),
                ptr(&on),
            ],
        )?
    };
    let (dp, dnnz) = scan(cuda, &dn)?;
    let (op, onnz) = scan(cuda, &on)?;
    let (dc, dv) = (
        DeviceArray::<LocalIndex>::zeros(cuda, dnnz)?,
        DeviceArray::<T>::zeros(cuda, dnnz)?,
    );
    let (og, ov) = (
        DeviceArray::<GlobalIndex>::zeros(cuda, onnz)?,
        DeviceArray::<T>::zeros(cuda, onnz)?,
    );
    // SAFETY: split_S reads the rows as above and writes each row's entries at its offsets in
    // dp and op, which count them.
    unsafe {
        run(
            cuda,
            &format!("split_{s}"),
            n,
            &[
                int(n),
                int(rows.stride),
                ptr(&rows.ptr),
                ptr(&rows.cols),
                ptr(&rows.values),
                range[0],
                range[1],
                ptr(&dp),
                ptr(&op),
                ptr(&dc),
                ptr(&dv),
                ptr(&og),
                ptr(&ov),
            ],
        )?
    };
    // The off-process columns are few: they are numbered on the host.
    let mut garray = vec![0; onnz];
    og.copy_to_host(&mut garray)?;
    garray.sort_unstable();
    garray.dedup();
    let oc = DeviceArray::<LocalIndex>::zeros(cuda, onnz)?;
    if onnz > 0 {
        let g = DeviceArray::from_host(cuda, &garray)?;
        // SAFETY: map_ghosts reads og[0..onnz] and garray, and writes oc[0..onnz].
        unsafe {
            run(
                cuda,
                "map_ghosts",
                onnz,
                &[int(onnz), ptr(&og), ptr(&g), int(garray.len()), ptr(&oc)],
            )?
        };
    }
    let ncols = (cend - cstart) as usize;
    let diag = DevCsr::from_device(n, ncols, dp, dc, dv);
    let offd = DevCsr::from_device(n, garray.len(), op, oc, ov);
    let shape = Shape::new(n, [dnnz, onnz]);
    Ok((DeviceCopy::from_blocks(cuda, diag, offd)?, shape, garray))
}

/// A block's rows in a cuSPARSE descriptor.
fn descriptor<T: Scalar>(a: &DevCsr<T>) -> Result<SpMat> {
    let mut d = std::ptr::null_mut();
    let index = if size_of::<LocalIndex>() == 4 {
        sys::cusparseIndexType_t::CUSPARSE_INDEX_32I
    } else {
        sys::cusparseIndexType_t::CUSPARSE_INDEX_64I
    };
    // SAFETY: the arrays hold nrows + 1 offsets and nnz columns and values of the given types,
    // and outlive the descriptor's uses.
    check(unsafe {
        sys::cusparseCreateCsr(
            &mut d,
            a.nrows as i64,
            a.ncols as i64,
            a.nnz as i64,
            a.rowptr.ptr() as *mut c_void,
            a.cols.ptr() as *mut c_void,
            a.values.ptr() as *mut c_void,
            index,
            index,
            sys::cusparseIndexBase_t::CUSPARSE_INDEX_BASE_ZERO,
            data_type::<T>(),
        )
    })?;
    Ok(SpMat(d))
}

/// A cuSPARSE SpGEMM descriptor.
struct SpGemm(sys::cusparseSpGEMMDescr_t);

impl Drop for SpGemm {
    fn drop(&mut self) {
        // SAFETY: the descriptor is live and dropped once.
        unsafe { sys::cusparseSpGEMM_destroyDescr(self.0) };
    }
}

/// `C = A B` by cuSPARSE, columns sorted in each row; its values are cuSPARSE's.
#[track_caller]
fn spgemm<T: Scalar>(cuda: &Arc<Cuda>, a: &DevCsr<T>, b: &DevCsr<T>) -> Result<DevCsr<T>> {
    let m = a.nrows;
    if a.nnz == 0 || b.nnz == 0 {
        return Ok(DevCsr::from_device(
            m,
            b.ncols,
            DeviceArray::zeros(cuda, m + 1)?,
            DeviceArray::zeros(cuda, 0)?,
            DeviceArray::zeros(cuda, 0)?,
        ));
    }
    let c = cuda.with_cusparse(|h| {
        let ty = data_type::<T>();
        let (ma, mb) = (descriptor(a)?, descriptor(b)?);
        let empty = DevCsr::<T>::from_device(
            m,
            b.ncols,
            DeviceArray::zeros(cuda, m + 1)?,
            DeviceArray::zeros(cuda, 0)?,
            DeviceArray::zeros(cuda, 0)?,
        );
        let mc = descriptor(&empty)?;
        let mut d = std::ptr::null_mut();
        // SAFETY: creates a descriptor.
        check(unsafe { sys::cusparseSpGEMM_createDescr(&mut d) })?;
        let desc = SpGemm(d);
        let (alpha, beta) = (Aligned(T::one()), Aligned(T::zero()));
        let (alpha, beta) = (
            &alpha.0 as *const T as *const c_void,
            &beta.0 as *const T as *const c_void,
        );
        let op = sys::cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE;
        let alg = sys::cusparseSpGEMMAlg_t::CUSPARSE_SPGEMM_DEFAULT;
        let mut size = 0;
        // SAFETY: (this and the calls below) the handle and descriptors are live, the scalars
        // are host values of type T, and each buffer has the size cuSPARSE asked for.
        check(unsafe {
            sys::cusparseSpGEMM_workEstimation(
                h,
                op,
                op,
                alpha,
                ma.0,
                mb.0,
                beta,
                mc.0,
                ty,
                alg,
                desc.0,
                &mut size,
                std::ptr::null_mut(),
            )
        })?;
        let work = DeviceArray::<u64>::zeros(cuda, size.div_ceil(8).max(1))?;
        // SAFETY: as above.
        check(unsafe {
            sys::cusparseSpGEMM_workEstimation(
                h,
                op,
                op,
                alpha,
                ma.0,
                mb.0,
                beta,
                mc.0,
                ty,
                alg,
                desc.0,
                &mut size,
                work.ptr() as *mut c_void,
            )
        })?;
        let mut size2 = 0;
        // SAFETY: as above.
        check(unsafe {
            sys::cusparseSpGEMM_compute(
                h,
                op,
                op,
                alpha,
                ma.0,
                mb.0,
                beta,
                mc.0,
                ty,
                alg,
                desc.0,
                &mut size2,
                std::ptr::null_mut(),
            )
        })?;
        let work2 = DeviceArray::<u64>::zeros(cuda, size2.div_ceil(8).max(1))?;
        // SAFETY: as above.
        check(unsafe {
            sys::cusparseSpGEMM_compute(
                h,
                op,
                op,
                alpha,
                ma.0,
                mb.0,
                beta,
                mc.0,
                ty,
                alg,
                desc.0,
                &mut size2,
                work2.ptr() as *mut c_void,
            )
        })?;
        let (mut rows, mut cols, mut nnz) = (0i64, 0i64, 0i64);
        // SAFETY: as above.
        check(unsafe { sys::cusparseSpMatGetSize(mc.0, &mut rows, &mut cols, &mut nnz) })?;
        ensure!(
            nnz <= LocalIndex::MAX as i64,
            OutOfRange,
            "{nnz} entries of a product exceed the local index limit of device matrices"
        );
        let nnz = nnz as usize;
        let rowptr = DeviceArray::<LocalIndex>::zeros(cuda, m + 1)?;
        let (cc, cv) = (
            DeviceArray::<LocalIndex>::zeros(cuda, nnz)?,
            DeviceArray::<T>::zeros(cuda, nnz)?,
        );
        // SAFETY: as above.
        check(unsafe {
            sys::cusparseCsrSetPointers(
                mc.0,
                rowptr.ptr() as *mut c_void,
                cc.ptr() as *mut c_void,
                cv.ptr() as *mut c_void,
            )
        })?;
        // SAFETY: as above.
        check(unsafe {
            sys::cusparseSpGEMM_copy(h, op, op, alpha, ma.0, mb.0, beta, mc.0, ty, alg, desc.0)
        })?;
        Ok(DevCsr::from_device(m, b.ncols, rowptr, cc, cv))
    })?;
    // SAFETY: sort_rows reads the m + 1 offsets and sorts the columns of each row in place.
    unsafe {
        run(
            cuda,
            "sort_rows",
            m,
            &[int(m), ptr(&c.rowptr), ptr(&c.cols)],
        )?
    };
    Ok(c)
}

/// The rows of a matrix's two blocks side by side, the off-diagonal block's columns mapped by
/// `map` or shifted by `shift`, followed by the rows `extra` (offsets, columns, values).
#[track_caller]
fn concat<T: Scalar>(
    cuda: &Arc<Cuda>,
    d: &DevCsr<T>,
    o: &DevCsr<T>,
    map: Option<&DeviceArray<LocalIndex>>,
    shift: usize,
    extra: Option<(
        &DeviceArray<LocalIndex>,
        &DeviceArray<LocalIndex>,
        &DeviceArray<T>,
    )>,
    ncols: usize,
) -> Result<DevCsr<T>> {
    let s = kernels_for::<T>()?;
    let nl = d.nrows;
    let nr = extra.map_or(0, |e| e.0.len() - 1);
    let none = DeviceArray::<LocalIndex>::zeros(cuda, 1)?;
    let (rp, rc, rv) = match extra {
        Some((p, c, v)) => (p.ptr(), c.ptr(), v.ptr()),
        None => (none.ptr(), 0, 0),
    };
    let rnnz = extra.map_or(0, |e| e.1.len());
    let nnz = d.nnz + o.nnz + rnnz;
    ensure!(
        nnz <= LocalIndex::MAX as usize,
        OutOfRange,
        "{nnz} entries exceed the local index limit of device matrices"
    );
    let out_ptr = DeviceArray::<LocalIndex>::zeros(cuda, nl + nr + 1)?;
    let (cols, values) = (
        DeviceArray::<LocalIndex>::zeros(cuda, nnz)?,
        DeviceArray::<T>::zeros(cuda, nnz)?,
    );
    // SAFETY: concat_ptr reads the blocks' nl + 1 offsets and the extra rows' nr + 1, and writes
    // out_ptr[0..=nl + nr].
    unsafe {
        run(
            cuda,
            "concat_ptr",
            nl + nr + 1,
            &[
                int(nl),
                int(nr),
                ptr(&d.rowptr),
                ptr(&o.rowptr),
                KernelArg::U64(rp),
                ptr(&out_ptr),
            ],
        )?
    };
    // SAFETY: concat_S reads the rows of the blocks and the extra rows, and the map at the
    // off-diagonal columns, and writes each row at its offset in out_ptr.
    unsafe {
        run(
            cuda,
            &format!("concat_{s}"),
            nl + nr,
            &[
                int(nl),
                int(nr),
                ptr(&d.rowptr),
                ptr(&d.cols),
                ptr(&d.values),
                ptr(&o.rowptr),
                ptr(&o.cols),
                ptr(&o.values),
                KernelArg::U64(map.map_or(0, DeviceArray::ptr)),
                KernelArg::U64(shift as u64),
                KernelArg::U64(rp),
                KernelArg::U64(rc),
                KernelArg::U64(rv),
                ptr(&out_ptr),
                ptr(&cols),
                ptr(&values),
            ],
        )?
    };
    Ok(DevCsr::from_device(nl + nr, ncols, out_ptr, cols, values))
}

/// What forming a product's pattern in CUDA memory reads besides the factors: B's rows from
/// other processes, in the product's columns (sorted in each row), and B's off-diagonal
/// columns among the product's.
pub(crate) struct ProductInputs<'a, T> {
    pub(crate) remote: (
        &'a DeviceArray<LocalIndex>,
        &'a DeviceArray<LocalIndex>,
        &'a DeviceArray<T>,
    ),
    pub(crate) offd_index: &'a DeviceArray<LocalIndex>,
    // The product's owned columns, their first global column, and the other columns.
    pub(crate) nloc: usize,
    pub(crate) cstart: GlobalIndex,
    pub(crate) ghosts: &'a [GlobalIndex],
}

/// The rows of `C = A B` in CUDA memory with global columns, and the multiplications that
/// computing its values takes. The values are cuSPARSE's, for the caller to recompute.
#[track_caller]
pub(crate) fn product_rows<T: Scalar>(
    cuda: &Arc<Cuda>,
    a: (&DeviceCopy<T>, Parts<'_, T>),
    b: (&DeviceCopy<T>, Parts<'_, T>),
    inputs: ProductInputs<'_, T>,
) -> Result<(DeviceRows<T>, u64)> {
    let columns = inputs.nloc + inputs.ghosts.len();
    let bext = {
        let g = b.0.current(cuda, &b.1)?;
        let m = g.as_ref().expect("made by current");
        concat(
            cuda,
            &m.diag,
            &m.offd,
            Some(inputs.offd_index),
            0,
            Some(inputs.remote),
            columns,
        )?
    };
    let acat = {
        let g = a.0.current(cuda, &a.1)?;
        let m = g.as_ref().expect("made by current");
        concat(cuda, &m.diag, &m.offd, None, m.diag.ncols, None, bext.nrows)?
    };
    let flops = DeviceArray::<u64>::zeros(cuda, 1)?;
    // SAFETY: count_flops reads A's rows and B's offsets at A's columns, below B's rows.
    unsafe {
        run(
            cuda,
            "count_flops",
            acat.nrows,
            &[
                int(acat.nrows),
                ptr(&acat.rowptr),
                ptr(&acat.cols),
                ptr(&bext.rowptr),
                ptr(&flops),
            ],
        )?
    };
    let mut f = [0];
    flops.copy_to_host(&mut f)?;
    let c = spgemm(cuda, &acat, &bext)?;
    let global = DeviceArray::<GlobalIndex>::zeros(cuda, c.nnz)?;
    let ghosts = DeviceArray::from_host(cuda, inputs.ghosts)?;
    // SAFETY: to_global reads the nnz columns, which are below nloc plus the ghosts, and writes
    // global[0..nnz].
    unsafe {
        run(
            cuda,
            "to_global",
            c.nnz,
            &[
                int(c.nnz),
                ptr(&c.cols),
                int(inputs.nloc),
                KernelArg::U64(inputs.cstart as u64),
                ptr(&ghosts),
                ptr(&global),
            ],
        )?
    };
    // SAFETY: the offsets and sorted, distinct columns of cuSPARSE's product.
    let rows = unsafe { DeviceRows::compressed(c.rowptr, global, c.values)? };
    Ok((rows, f[0]))
}

/// The transpose of a block in CUDA memory, by cuSPARSE: rows sorted, values moved exactly.
#[track_caller]
pub(crate) fn transpose_block<T: Scalar>(cuda: &Arc<Cuda>, a: &DevCsr<T>) -> Result<DevCsr<T>> {
    ensure!(
        size_of::<LocalIndex>() == 4,
        Unsupported,
        "device transposes need 32-bit local indices"
    );
    let (m, n, nnz) = (a.nrows, a.ncols, a.nnz);
    let rowptr = DeviceArray::<LocalIndex>::zeros(cuda, n + 1)?;
    let (cols, values) = (
        DeviceArray::<LocalIndex>::zeros(cuda, nnz)?,
        DeviceArray::<T>::zeros(cuda, nnz)?,
    );
    if nnz > 0 {
        cuda.with_cusparse(|h| {
            let ty = data_type::<T>();
            let action = sys::cusparseAction_t::CUSPARSE_ACTION_NUMERIC;
            let base = sys::cusparseIndexBase_t::CUSPARSE_INDEX_BASE_ZERO;
            let alg = sys::cusparseCsr2CscAlg_t::CUSPARSE_CSR2CSC_ALG_DEFAULT;
            let mut size = 0;
            // SAFETY: a holds m + 1 offsets and nnz columns and values; the output holds n + 1
            // offsets and nnz rows and values; the buffer has the size cuSPARSE asked for.
            check(unsafe {
                sys::cusparseCsr2cscEx2_bufferSize(
                    h,
                    m as i32,
                    n as i32,
                    nnz as i32,
                    a.values.ptr() as *const c_void,
                    a.rowptr.ptr() as *const i32,
                    a.cols.ptr() as *const i32,
                    values.ptr() as *mut c_void,
                    rowptr.ptr() as *mut i32,
                    cols.ptr() as *mut i32,
                    ty,
                    action,
                    base,
                    alg,
                    &mut size,
                )
            })?;
            let work = DeviceArray::<u64>::zeros(cuda, size.div_ceil(8).max(1))?;
            // SAFETY: as above.
            check(unsafe {
                sys::cusparseCsr2cscEx2(
                    h,
                    m as i32,
                    n as i32,
                    nnz as i32,
                    a.values.ptr() as *const c_void,
                    a.rowptr.ptr() as *const i32,
                    a.cols.ptr() as *const i32,
                    values.ptr() as *mut c_void,
                    rowptr.ptr() as *mut i32,
                    cols.ptr() as *mut i32,
                    ty,
                    action,
                    base,
                    alg,
                    work.ptr() as *mut c_void,
                )
            })
        })?;
    }
    Ok(DevCsr::from_device(n, m, rowptr, cols, values))
}

/// Rows of a matrix in CUDA memory that other processes ask for, kept for gathering their
/// values again.
pub(crate) struct RowGather {
    ids: DeviceArray<LocalIndex>,
    offs: DeviceArray<LocalIndex>,
    total: usize,
}

impl RowGather {
    /// Gathers the local rows `ids` of `b`: their lengths, their columns as codes (`k` for
    /// the diagonal block's column `k`, `-1 - k` for the off-diagonal block's), and values.
    #[track_caller]
    #[allow(clippy::type_complexity)]
    pub(crate) fn new<T: Scalar>(
        cuda: &Arc<Cuda>,
        b: (&DeviceCopy<T>, Parts<'_, T>),
        ids: &[LocalIndex],
    ) -> Result<(Self, Vec<LocalIndex>, Vec<LocalIndex>, Vec<T>)> {
        let m = ids.len();
        let ids = DeviceArray::from_host(cuda, ids)?;
        let lens = DeviceArray::<LocalIndex>::zeros(cuda, m)?;
        let (offs, total) = {
            let g = b.0.current(cuda, &b.1)?;
            let d = g.as_ref().expect("made by current");
            // SAFETY: gather_lens reads the offsets of rows ids, local rows of the blocks, and
            // writes lens[0..m].
            unsafe {
                run(
                    cuda,
                    "gather_lens",
                    m,
                    &[
                        int(m),
                        ptr(&ids),
                        ptr(&d.diag.rowptr),
                        ptr(&d.offd.rowptr),
                        ptr(&lens),
                    ],
                )?
            };
            scan(cuda, &lens)?
        };
        let gather = RowGather { ids, offs, total };
        let codes = DeviceArray::<LocalIndex>::zeros(cuda, total)?;
        let values = gather.fill(cuda, b, Some(&codes))?;
        let (mut l, mut c) = (vec![0; m], vec![0; total]);
        lens.copy_to_host(&mut l)?;
        codes.copy_to_host(&mut c)?;
        Ok((gather, l, c, values))
    }

    /// The values of the same rows of `b`, whose pattern is unchanged.
    #[track_caller]
    pub(crate) fn values<T: Scalar>(
        &self,
        cuda: &Arc<Cuda>,
        b: (&DeviceCopy<T>, Parts<'_, T>),
    ) -> Result<Vec<T>> {
        self.fill(cuda, b, None)
    }

    fn fill<T: Scalar>(
        &self,
        cuda: &Arc<Cuda>,
        b: (&DeviceCopy<T>, Parts<'_, T>),
        codes: Option<&DeviceArray<LocalIndex>>,
    ) -> Result<Vec<T>> {
        let s = kernels_for::<T>()?;
        let m = self.ids.len();
        let values = DeviceArray::<T>::zeros(cuda, self.total)?;
        {
            let g = b.0.current(cuda, &b.1)?;
            let d = g.as_ref().expect("made by current");
            // SAFETY: gather_S reads rows ids of the blocks, whose pattern gave the offsets,
            // and writes each at its offset.
            unsafe {
                run(
                    cuda,
                    &format!("gather_{s}"),
                    m,
                    &[
                        int(m),
                        ptr(&self.ids),
                        ptr(&d.diag.rowptr),
                        ptr(&d.diag.cols),
                        ptr(&d.diag.values),
                        ptr(&d.offd.rowptr),
                        ptr(&d.offd.cols),
                        ptr(&d.offd.values),
                        ptr(&self.offs),
                        KernelArg::U64(codes.map_or(0, DeviceArray::ptr)),
                        ptr(&values),
                    ],
                )?
            };
        }
        let mut v = vec![T::zero(); self.total];
        values.copy_to_host(&mut v)?;
        Ok(v)
    }
}
