//! Matrices formed in CUDA memory: assembly from rows with global columns, the patterns of
//! products, transposed diagonal blocks, and rows gathered for other processes.

use super::{DevCsr, DeviceCopy, Parts, c_index, check, data_type, kernels_for};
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

// Each row's columns: the diagonal block's, then the off-diagonal block's mapped by map (or
// shifted by shift without one); then the rows rp, rc. One warp per row.
extern "C" __global__ void concat(u64 nl, u64 nr, const idx* dp, const idx* dc, const idx* op,
    const idx* oc, const idx* map, idx shift, const idx* rp, const idx* rc, const idx* out_ptr,
    idx* out_c) {
  idx lane = threadIdx.x % 32;
  u64 warps = (u64)gridDim.x * blockDim.x / 32;
  for (u64 i = (blockIdx.x * (u64)blockDim.x + threadIdx.x) / 32; i < nl + nr; i += warps) {
    idx q = out_ptr[i];
    if (i < nl) {
      idx nd = dp[i + 1] - dp[i];
      for (idx e = lane; e < nd; e += 32) out_c[q + e] = dc[dp[i] + e];
      q += nd;
      for (idx e = lane; e < op[i + 1] - op[i]; e += 32) {
        idx c = oc[op[i] + e]; out_c[q + e] = map ? map[c] : c + shift; }
    } else {
      idx r0 = rp[i - nl];
      for (idx e = lane; e < rp[i - nl + 1] - r0; e += 32) out_c[q + e] = rc[r0 + e];
    }
  } }


// The pattern of C = A B, columns unsorted: each warp hashes the columns of B's rows that its
// row of A names, in shared memory; rows reaching HLIMIT columns are left to sym_global.
// Without out, counts each row's columns in n; with it, writes them from p[i].
#define HSLOTS (4096 / (int)sizeof(idx))
#define HLIMIT (3 * HSLOTS / 4)
#define EMPTY ((idx)-1)
#define EMPTY_MAX ((idx)(~(unsigned long long)0 >> (65 - 8 * sizeof(idx))))
__device__ __forceinline__ idx cas(idx* a, idx e, idx v) {
  if (sizeof(idx) == 4) return (idx)atomicCAS((int*)a, (int)e, (int)v);
  return (idx)atomicCAS((unsigned long long*)a, (unsigned long long)e, (unsigned long long)v);
}
// Inserts k in the table t of mask + 1 slots, counting new keys in *n.
__device__ __forceinline__ void insert(idx* t, u64 mask, idx k, unsigned* n) {
  for (u64 h = ((u64)k * 2654435761ULL) & mask;; h = (h + 1) & mask) {
    idx old = cas(&t[h], EMPTY, k);
    if (old == EMPTY) { atomicAdd(n, 1u); return; }
    if (old == k) return;
  } }
// Writes the keys of t (slots a multiple of 32) at out, by one warp.
__device__ __forceinline__ void compact(const idx* t, u64 slots, idx* out) {
  unsigned lane = threadIdx.x % 32, off = 0;
  for (u64 j = lane; j < slots; j += 32) {
    idx k = t[j];
    unsigned b = __ballot_sync(0xffffffffu, k != EMPTY);
    if (k != EMPTY) out[off + __popc(b & ((1u << lane) - 1))] = k;
    off += __popc(b);
  } }
// counts[0] is the number of rows put in over, counts[1] their most multiplications.
extern "C" __global__ void sym_shared(u64 m, const idx* ap, const idx* ac, const idx* bp,
    const idx* bc, const idx* p, idx* out, idx* n, idx* over, u64* counts) {
  __shared__ idx tab[NT / 32][HSLOTS];
  __shared__ unsigned cnt[NT / 32];
  unsigned w = threadIdx.x / 32, lane = threadIdx.x % 32;
  idx* t = tab[w];
  u64 warps = (u64)gridDim.x * blockDim.x / 32;
  for (u64 i = (blockIdx.x * (u64)blockDim.x + threadIdx.x) / 32; i < m; i += warps) {
    for (int j = lane; j < HSLOTS; j += 32) t[j] = EMPTY;
    if (lane == 0) cnt[w] = 0;
    __syncwarp();
    bool full = false;
    for (idx a = ap[i]; a < ap[i + 1] && !full; a++) {
      idx c = ac[a];
      for (idx q = bp[c] + lane; q < bp[c + 1]; q += 32) {
        if (*(volatile unsigned*)&cnt[w] >= HLIMIT) break;
        insert(t, HSLOTS - 1, bc[q], &cnt[w]);
      }
      __syncwarp();
      full = cnt[w] >= HLIMIT;
    }
    if (out) {
      if (!full) compact(t, HSLOTS, out + p[i]);
    } else if (full) {
      u64 f = 0;
      for (idx a = ap[i] + lane; a < ap[i + 1]; a += 32) f += bp[ac[a] + 1] - bp[ac[a]];
      for (int s = 16; s > 0; s >>= 1) f += __shfl_down_sync(0xffffffffu, f, s);
      if (lane == 0) {
        over[atomicAdd(&counts[0], 1ULL)] = (idx)i; atomicMax(&counts[1], f); n[i] = 0; }
    } else if (lane == 0) n[i] = (idx)cnt[w];
    __syncwarp();
  } }
// As sym_shared for the nover rows in over, a block per row: with a table of BSLOTS in shared
// memory, leaving rows of BLIMIT columns to next, or without limit in slabs, size slots a block.
#define BSLOTS (32768 / (int)sizeof(idx))
#define BLIMIT (3 * BSLOTS / 4)
extern "C" __global__ void sym_block(u64 nover, const idx* over, const idx* ap, const idx* ac,
    const idx* bp, const idx* bc, const idx* p, idx* out, idx* n, idx* next, u64* counts,
    idx* slabs, u64 size) {
  __shared__ idx tab[BSLOTS];
  __shared__ unsigned cnt, off;
  __shared__ u64 red[NT / 32];
  bool sh = !slabs;
  idx* t = sh ? tab : slabs + blockIdx.x * size;
  u64 slots = sh ? BSLOTS : size;
  unsigned limit = sh ? BLIMIT : 0xffffffffu, w = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (u64 r = blockIdx.x; r < nover; r += gridDim.x) {
    idx i = over[r];
    for (u64 j = threadIdx.x; j < slots; j += blockDim.x) t[j] = EMPTY;
    if (threadIdx.x == 0) { cnt = 0; off = 0; }
    __syncthreads();
    for (idx a = ap[i] + w; a < ap[i + 1]; a += NT / 32) {
      if (*(volatile unsigned*)&cnt >= limit) break;
      idx c = ac[a];
      for (idx q = bp[c] + lane; q < bp[c + 1]; q += 32) {
        if (*(volatile unsigned*)&cnt >= limit) break;
        insert(t, slots - 1, bc[q], &cnt);
      }
    }
    __syncthreads();
    bool full = cnt >= limit;
    if (out) {
      // Columns in any order: sort_rows follows.
      if (!full)
        for (u64 j0 = 0; j0 < slots; j0 += blockDim.x) {
          u64 j = j0 + threadIdx.x;
          idx k = j < slots ? t[j] : EMPTY;
          unsigned b = __ballot_sync(0xffffffffu, k != EMPTY), base = 0;
          if (lane == 0 && b) base = atomicAdd(&off, __popc(b));
          base = __shfl_sync(0xffffffffu, base, 0);
          if (k != EMPTY) out[p[i] + base + __popc(b & ((1u << lane) - 1))] = k;
        }
    } else if (full) {
      u64 f = 0;
      for (idx a = ap[i] + threadIdx.x; a < ap[i + 1]; a += blockDim.x) f += bp[ac[a] + 1] - bp[ac[a]];
      for (int s = 16; s > 0; s >>= 1) f += __shfl_down_sync(0xffffffffu, f, s);
      if (lane == 0) red[w] = f;
      __syncthreads();
      if (threadIdx.x == 0) {
        for (int k = 1; k < NT / 32; k++) f += red[k];
        next[atomicAdd(&counts[0], 1ULL)] = i; atomicMax(&counts[1], f); n[i] = 0; }
    } else if (threadIdx.x == 0) n[i] = (idx)cnt;
    __syncthreads();
  } }

// Sorts each row's columns, one warp per row: a bitonic sort in shared memory, or a shell sort
// by one lane for rows longer than HSLOTS.
extern "C" __global__ void sort_rows(u64 n, const idx* p, idx* c) {
  __shared__ idx buf[NT / 32][HSLOTS];
  unsigned w = threadIdx.x / 32, lane = threadIdx.x % 32;
  idx* s = buf[w];
  u64 warps = (u64)gridDim.x * blockDim.x / 32;
  for (u64 i = (blockIdx.x * (u64)blockDim.x + threadIdx.x) / 32; i < n; i += warps) {
    idx* r = c + p[i];
    idx len = p[i + 1] - p[i];
    if (len <= 1) continue;
    if (len > HSLOTS) {
      if (lane == 0) {
        idx gap = 1;
        while (gap < len / 3) gap = 3 * gap + 1;
        for (; gap > 0; gap /= 3)
          for (idx a = gap; a < len; a++) {
            idx v = r[a], b = a;
            for (; b >= gap && r[b - gap] > v; b -= gap) r[b] = r[b - gap];
            r[b] = v;
          }
      }
      __syncwarp();
      continue;
    }
    idx l = 32;
    while (l < len) l *= 2;
    for (idx j = lane; j < l; j += 32) s[j] = j < len ? r[j] : EMPTY_MAX;
    __syncwarp();
    for (idx k = 2; k <= l; k *= 2)
      for (idx h = k / 2; h > 0; h /= 2) {
        for (idx j = lane; j < l; j += 32) {
          idx x = j ^ h;
          if (x > j) {
            bool up = (j & k) == 0;
            idx u = s[j], v = s[x];
            if ((u > v) == up) { s[j] = v; s[x] = u; }
          }
        }
        __syncwarp();
      }
    for (idx j = lane; j < len; j += 32) r[j] = s[j];
    __syncwarp();
  } }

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

/// The pattern of `C = A B` in CUDA memory, columns sorted in each row: each row
/// hashed in shared memory, or in global memory if it has many columns. cuSPARSE's SpGEMM is
/// slower, and its buffers grow with the multiplications (38 GB for A P on P2 elasticity).
#[track_caller]
fn spgemm(cuda: &Arc<Cuda>, a: &Pattern, b: &Pattern) -> Result<Pattern> {
    let m = a.nrows;
    let n = DeviceArray::<LocalIndex>::zeros(cuda, m)?;
    let over = DeviceArray::<LocalIndex>::zeros(cuda, m)?;
    // Rows left by the warps, then by the blocks: their number and most multiplications.
    let counts = DeviceArray::<u64>::zeros(cuda, 4)?;
    let rows = [ptr(&a.rowptr), ptr(&a.cols), ptr(&b.rowptr), ptr(&b.cols)];
    let fill_args = |fill: Option<(&DeviceArray<LocalIndex>, &DeviceArray<LocalIndex>)>| {
        let (p, out) = fill.map_or((0, 0), |(p, c)| (p.ptr(), c.ptr()));
        [KernelArg::U64(p), KernelArg::U64(out), ptr(&n)]
    };
    // A warp a row of A, in shared memory; with fill, writes the columns at its offsets.
    let warps = |fill| -> Result<()> {
        let mut args = vec![int(m)];
        args.extend(rows);
        args.extend(fill_args(fill));
        args.extend([ptr(&over), ptr(&counts)]);
        // SAFETY: sym_shared reads A's m rows and B's rows at their columns, and writes n, over,
        // and counts, or each row's columns from p[i], which n's offsets bound.
        unsafe { run(cuda, "sym_shared", 32 * m, &args) }
    };
    // A block a row of the nlist in list, in shared memory, leaving rows to next; or in slabs
    // of size slots a block.
    let blocks = |fill,
                  list: &DeviceArray<LocalIndex>,
                  nlist: usize,
                  next: &DeviceArray<LocalIndex>,
                  slabs: Option<(&DeviceArray<LocalIndex>, usize)>|
     -> Result<()> {
        let (s, size, nb) = slabs.map_or((0, 0, nlist.min(65535)), |(s, size)| {
            (s.ptr(), size, s.len() / size)
        });
        let mut args = vec![int(nlist), ptr(list)];
        args.extend(rows);
        args.extend(fill_args(fill));
        args.extend([
            ptr(next),
            KernelArg::U64(counts.ptr() + 16),
            KernelArg::U64(s),
            int(size),
        ]);
        // SAFETY: as sym_shared, for the rows in list; each of the nb blocks has its own slab.
        unsafe { run(cuda, "sym_block", 256 * nb, &args) }
    };
    let mut c = [0u64; 4];
    warps(None)?;
    counts.copy_to_host(&mut c)?;
    let nover = c[0] as usize;
    let next = DeviceArray::<LocalIndex>::zeros(cuda, nover)?;
    if nover > 0 {
        blocks(None, &over, nover, &next, None)?;
        counts.copy_to_host(&mut c)?;
    }
    let nnext = c[2] as usize;
    // Tables at most half full, for as many blocks as a quarter of the free memory holds.
    let slabs = if nnext > 0 {
        let size = (2 * (c[3] as usize).min(b.ncols))
            .next_power_of_two()
            .max(32);
        let fit = cuda.free_memory()? / 4 / (size * size_of::<LocalIndex>());
        ensure!(
            fit > 0,
            Device,
            "a sparse product's rows do not fit in CUDA memory"
        );
        let slabs = DeviceArray::<LocalIndex>::zeros(cuda, nnext.min(fit).min(65535) * size)?;
        blocks(None, &next, nnext, &next, Some((&slabs, size)))?;
        Some((slabs, size))
    } else {
        None
    };
    let (rowptr, nnz) = scan(cuda, &n)?;
    let cols = DeviceArray::<LocalIndex>::zeros(cuda, nnz)?;
    let fill = Some((&rowptr, &cols));
    warps(fill)?;
    if nover > 0 {
        blocks(fill, &over, nover, &next, None)?;
    }
    if let Some((slabs, size)) = &slabs {
        blocks(fill, &next, nnext, &next, Some((slabs, *size)))?;
    }
    // SAFETY: sort_rows reads the m + 1 offsets and sorts the columns of each row in place.
    unsafe {
        run(
            cuda,
            "sort_rows",
            32 * m,
            &[int(m), ptr(&rowptr), ptr(&cols)],
        )?
    };
    Ok(Pattern {
        nrows: m,
        ncols: b.ncols,
        rowptr,
        cols,
    })
}

/// The pattern of a matrix in CUDA memory: offsets and columns.
struct Pattern {
    nrows: usize,
    ncols: usize,
    rowptr: DeviceArray<LocalIndex>,
    cols: DeviceArray<LocalIndex>,
}

/// The columns of a matrix's two blocks side by side, the off-diagonal block's mapped by `map`
/// or shifted by `shift`, followed by the rows `extra` (offsets, columns).
#[track_caller]
fn concat<T: Scalar>(
    cuda: &Arc<Cuda>,
    d: &DevCsr<T>,
    o: &DevCsr<T>,
    map: Option<&DeviceArray<LocalIndex>>,
    shift: usize,
    extra: Option<(&DeviceArray<LocalIndex>, &DeviceArray<LocalIndex>)>,
    ncols: usize,
) -> Result<Pattern> {
    let nl = d.nrows;
    let nr = extra.map_or(0, |e| e.0.len() - 1);
    let none = DeviceArray::<LocalIndex>::zeros(cuda, 1)?;
    let (rp, rc) = match extra {
        Some((p, c)) => (p.ptr(), c.ptr()),
        None => (none.ptr(), 0),
    };
    let rnnz = extra.map_or(0, |e| e.1.len());
    let nnz = d.nnz + o.nnz + rnnz;
    ensure!(
        nnz <= LocalIndex::MAX as usize,
        OutOfRange,
        "{nnz} entries exceed the local index limit of device matrices"
    );
    let rowptr = DeviceArray::<LocalIndex>::zeros(cuda, nl + nr + 1)?;
    let cols = DeviceArray::<LocalIndex>::zeros(cuda, nnz)?;
    // SAFETY: concat_ptr reads the blocks' nl + 1 offsets and the extra rows' nr + 1, and writes
    // rowptr[0..=nl + nr]; concat reads the rows' columns and the map at the off-diagonal
    // columns, and writes each row at its offset.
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
                ptr(&rowptr),
            ],
        )?;
        run(
            cuda,
            "concat",
            32 * (nl + nr),
            &[
                int(nl),
                int(nr),
                ptr(&d.rowptr),
                ptr(&d.cols),
                ptr(&o.rowptr),
                ptr(&o.cols),
                KernelArg::U64(map.map_or(0, DeviceArray::ptr)),
                KernelArg::U64(shift as u64),
                KernelArg::U64(rp),
                KernelArg::U64(rc),
                ptr(&rowptr),
                ptr(&cols),
            ],
        )?;
    }
    Ok(Pattern {
        nrows: nl + nr,
        ncols,
        rowptr,
        cols,
    })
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
/// computing its values takes. The values are zero, for the caller to compute.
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
            Some((inputs.remote.0, inputs.remote.1)),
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
    let nnz = c.cols.len();
    let global = DeviceArray::<GlobalIndex>::zeros(cuda, nnz)?;
    let ghosts = DeviceArray::from_host(cuda, inputs.ghosts)?;
    // SAFETY: to_global reads the nnz columns, which are below nloc plus the ghosts, and writes
    // global[0..nnz].
    unsafe {
        run(
            cuda,
            "to_global",
            nnz,
            &[
                int(nnz),
                ptr(&c.cols),
                int(inputs.nloc),
                KernelArg::U64(inputs.cstart as u64),
                ptr(&ghosts),
                ptr(&global),
            ],
        )?
    };
    let values = DeviceArray::<T>::zeros(cuda, nnz)?;
    // SAFETY: the offsets and sorted, distinct columns of the product.
    let rows = unsafe { DeviceRows::compressed(c.rowptr, global, values)? };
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
