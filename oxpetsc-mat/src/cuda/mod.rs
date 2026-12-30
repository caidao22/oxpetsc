//! Matrices in CUDA memory.
//!
//! An assembled matrix keeps its host blocks; the device copy is made at the first product and
//! its values are copied again when the matrix state changes. A matrix computed on the device
//! (products, transposes, interpolations) has only the device copy until host code reads it.
//! Products use cuSPARSE, or with `-device_mat_mult cpu_order` a kernel whose threads each sum
//! one row in column order, as the CPU loop does.

mod build;

pub use build::DeviceRows;
pub(crate) use build::{ProductInputs, RowGather, assemble_rows, product_rows, transpose_block};

use crate::Csr;
use crate::csr_mat::{Blocks, Shape};
use cudarc::cusparse::sys;
use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::{
    Error, ErrorKind, GlobalIndex, LocalIndex, MatMultKernel, Result, Scalar, bail, ensure,
    log_event,
};
use oxpetsc_vec::cuda::{DeviceArray, HEADER, KernelArg, launch, suffix};
use oxpetsc_vec::{Sf, SfDeviceBuffers, Vector};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

const MODULE: &str = "oxpetsc_mat";

/// Converts a device count or offset, which fits the local index type, to `usize`.
fn to_usize(i: LocalIndex) -> usize {
    i as usize
}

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

template <class T> __device__ __forceinline__ T shfl_down(T v, int s, int g) { return __shfl_down_sync(0xffffffffu, v, s, g); }
template <class R> __device__ __forceinline__ cx<R> shfl_down(cx<R> v, int s, int g) {
  v.re = __shfl_down_sync(0xffffffffu, v.re, s, g); v.im = __shfl_down_sync(0xffffffffu, v.im, s, g); return v;
}
// As csrmv, with a group of g lanes (a power of two up to 32) per row, for long rows.
#define CSRMVG(S, T) \
extern "C" __global__ void csrmvg_##S(u64 nrows, const idx* rowptr, const idx* cols, const T* vals, \
    const T* x, T* y, int add, int g) { \
  u64 tid = blockIdx.x * (u64)blockDim.x + threadIdx.x, groups = (u64)blockDim.x * gridDim.x / g; \
  int lane = threadIdx.x & (g - 1); \
  for (u64 i0 = (tid & ~(u64)31) / g; i0 < nrows; i0 += groups) { \
    u64 i = i0 + (threadIdx.x & 31) / g; \
    bool live = i < nrows; \
    idx start = live ? rowptr[i] : 0, end = live ? rowptr[i + 1] : 0; \
    T s = mk<T>(0, 0); \
    for (idx k = start + lane; k < end; k += g) s = s + vals[k] * x[cols[k]]; \
    for (int w = g / 2; w > 0; w >>= 1) s = s + shfl_down(s, w, g); \
    if (live && lane == 0 && !(add && start == end)) y[i] = add ? y[i] + s : s; \
  } }
CSRMVG(s, float)
CSRMVG(d, double)
CSRMVG(c, cx<float>)
CSRMVG(z, cx<double>)

// A Jacobi smoother step, as CsrMat::jacobi_step: v is the row product (mode 0), y plus it
// (mode 1, empty rows left alone), or y (mode 2), and out = a x0 + b x1 + c d (rhs - v), in
// the order of csrmv, aypx, pmult, and axpbypcz or axpby.
#define CSRSTEP(S, T, R) \
extern "C" __global__ void csrstep_##S(u64 nrows, const idx* rowptr, const idx* cols, \
    const T* vals, const T* x, const T* y, int mode, const T* rhs, const T* d, const T* x0, \
    const T* x1, R ar, R ai, R br, R bi, R cr, R ci, T* out) { \
  T a = mk<T>(ar, ai), b = mk<T>(br, bi), c = mk<T>(cr, ci); \
  LOOP(i, nrows) { \
    T v; \
    if (mode == 2) v = y[i]; \
    else { \
      idx start = rowptr[i], end = rowptr[i + 1]; \
      T s = mk<T>(0, 0); \
      for (idx k = start; k < end; k++) s = s + vals[k] * x[cols[k]]; \
      v = mode == 0 ? s : (start == end ? y[i] : y[i] + s); \
    } \
    T t = d[i] * (rhs[i] + mk<T>(-1, 0) * v); \
    T u = x0 ? a * x0[i] + b * x1[i] : b * x1[i]; \
    out[i] = u + c * t; \
  } }
CSRSTEP(s, float, float)
CSRSTEP(d, double, double)
CSRSTEP(c, cx<float>, float)
CSRSTEP(z, cx<double>, double)

// As csrstep, with g lanes per row as csrmvg (mode 0 or 1).
#define CSRSTEPG(S, T, R) \
extern "C" __global__ void csrstepg_##S(u64 nrows, const idx* rowptr, const idx* cols, \
    const T* vals, const T* x, const T* y, int mode, const T* rhs, const T* d, const T* x0, \
    const T* x1, R ar, R ai, R br, R bi, R cr, R ci, T* out, int g) { \
  T a = mk<T>(ar, ai), b = mk<T>(br, bi), c = mk<T>(cr, ci); \
  u64 tid = blockIdx.x * (u64)blockDim.x + threadIdx.x, groups = (u64)blockDim.x * gridDim.x / g; \
  int lane = threadIdx.x & (g - 1); \
  for (u64 i0 = (tid & ~(u64)31) / g; i0 < nrows; i0 += groups) { \
    u64 i = i0 + (threadIdx.x & 31) / g; \
    bool live = i < nrows; \
    idx start = live ? rowptr[i] : 0, end = live ? rowptr[i + 1] : 0; \
    T s = mk<T>(0, 0); \
    for (idx k = start + lane; k < end; k += g) s = s + vals[k] * x[cols[k]]; \
    for (int w = g / 2; w > 0; w >>= 1) s = s + shfl_down(s, w, g); \
    if (live && lane == 0) { \
      T v = mode == 0 ? s : (start == end ? y[i] : y[i] + s); \
      T t = d[i] * (rhs[i] + mk<T>(-1, 0) * v); \
      T u = x0 ? a * x0[i] + b * x1[i] : b * x1[i]; \
      out[i] = u + c * t; \
    } \
  } }
CSRSTEPG(s, float, float)
CSRSTEPG(d, double, double)
CSRSTEPG(c, cx<float>, float)
CSRSTEPG(z, cx<double>, double)

// The first position in c[lo..hi], increasing, that is not below k.
__device__ __forceinline__ idx find(const idx* c, idx lo, idx hi, idx k) {
  while (lo < hi) { idx m = lo + (hi - lo) / 2; if (c[m] < k) lo = m + 1; else hi = m; }
  return lo;
}

// The first position in oc[lo..hi] whose column maps (by map) to at least k; the mapped
// columns increase.
__device__ __forceinline__ idx find_mapped(const idx* oc, const idx* map, idx lo, idx hi, idx k) {
  while (lo < hi) { idx m = lo + (hi - lo) / 2; if (map[oc[m]] < k) lo = m + 1; else hi = m; }
  return lo;
}

__device__ __forceinline__ void atomic_add(float* p, float v) { atomicAdd(p, v); }
__device__ __forceinline__ void atomic_add(double* p, double v) { atomicAdd(p, v); }
template <class R> __device__ __forceinline__ void atomic_add(cx<R>* p, cx<R> v) {
  atomicAdd(&p->re, v.re); atomicAdd(&p->im, v.im); }

// The values of C = A B in C's pattern, one warp per row of C: for each of A's entries, in
// order, the lanes add the products with B's row into C's row, as the CPU's accumulator does.
// With per_block, a block per row, its warps taking A's entries in turn and adding atomically.
// Columns are the product's: owned ones below nloc, then the others; B's off-diagonal columns
// map to them by boffd and C's by kept (increasing), and the rows fetched from other processes
// (rp, rc, rv) are in them, increasing. A's diagonal block goes against B's rows, then its
// off-diagonal block against the fetched rows.
#define PRODUCT(S, T) \
extern "C" __global__ void product_##S(u64 nrows, u64 owned, \
    const idx* adp, const idx* adc, const T* adv, const idx* aop, const idx* aoc, const T* aov, \
    const idx* bdp, const idx* bdc, const T* bdv, const idx* bop, const idx* boc, const T* bov, \
    const idx* rp, const idx* rc, const T* rv, const idx* boffd, const idx* kept, \
    const idx* cdp, const idx* cdc, T* cdv, const idx* cop, const idx* coc, T* cov, \
    u64 per_block) { \
  idx nloc = (idx)owned; \
  u64 lane = threadIdx.x % 32; \
  u64 first = (blockIdx.x * (u64)blockDim.x + threadIdx.x) / 32, step = (u64)gridDim.x * blockDim.x / 32; \
  idx w = 0, nw = 1, t0 = lane, nt = 32; \
  if (per_block) { \
    first = blockIdx.x; step = gridDim.x; w = threadIdx.x / 32; nw = blockDim.x / 32; \
    t0 = threadIdx.x; nt = blockDim.x; } \
  auto sync = [&]() { if (per_block) __syncthreads(); else __syncwarp(); }; \
  for (u64 i = first; i < nrows; i += step) { \
    idx d0 = cdp[i], d1 = cdp[i + 1], o0 = cop[i], o1 = cop[i + 1]; \
    for (idx e = d0 + t0; e < d1; e += nt) cdv[e] = mk<T>(0, 0); \
    for (idx e = o0 + t0; e < o1; e += nt) cov[e] = mk<T>(0, 0); \
    sync(); \
    auto put = [&](T* v, T y) { if (per_block) atomic_add(v, y); else *v = *v + y; }; \
    auto add = [&](idx k, T y) { \
      if (k < nloc) { \
        idx e = find(cdc, d0, d1, k); \
        if (e < d1 && cdc[e] == k) put(&cdv[e], y); \
      } else { \
        idx e = find_mapped(coc, kept, o0, o1, k); \
        if (e < o1 && kept[coc[e]] == k) put(&cov[e], y); \
      } }; \
    for (idx p = adp[i] + w; p < adp[i + 1]; p += nw) { \
      T x = adv[p]; idx col = adc[p]; \
      for (idx q = bdp[col] + lane; q < bdp[col + 1]; q += 32) add(bdc[q], x * bdv[q]); \
      for (idx q = bop[col] + lane; q < bop[col + 1]; q += 32) add(boffd[boc[q]], x * bov[q]); \
      __syncwarp(); \
    } \
    for (idx p = aop[i] + w; p < aop[i + 1]; p += nw) { \
      T x = aov[p]; idx col = aoc[p]; \
      for (idx q = rp[col] + lane; q < rp[col + 1]; q += 32) add(rc[q], x * rv[q]); \
      __syncwarp(); \
    } \
    sync(); \
  } }
PRODUCT(s, float)
PRODUCT(d, double)
PRODUCT(c, cx<float>)
PRODUCT(z, cx<double>)

// y = D^-1 x with the row-major inverses of the node blocks, one thread per row.
#define NODES(S, T) \
extern "C" __global__ void nodes_##S(u64 nrows, const idx* row_node, const idx* ptr, \
    const u64* offset, const T* inv, const T* x, T* y) { \
  LOOP(i, nrows) { \
    idx n = row_node[i], lo = ptr[n], k = ptr[n + 1] - lo; \
    const T* b = inv + offset[n] + (u64)(i - lo) * k; \
    T s = mk<T>(0, 0); \
    for (idx j = 0; j < k; j++) s = s + b[j] * x[lo + j]; \
    y[i] = s; \
  } }
NODES(s, float)
NODES(d, double)
NODES(c, cx<float>)
NODES(z, cx<double>)

// Inverts each node's diagonal block in place at its offset by Gauss-Jordan elimination with
// partial pivoting, as node_blocks.rs's invert; a singular block (a pivot below 1e-14 of the
// largest entry) becomes the inverse of its diagonal, with 1 for zeros.
#define INVERT(S, T) \
extern "C" __global__ void invert_blocks_##S(u64 nn, const idx* ptr, const u64* offset, \
    const idx* dp, const idx* dc, const T* dv, T* inverse) { \
  LOOP(n, nn) { \
    idx lo = ptr[n], hi = ptr[n + 1], k = hi - lo; \
    T* a = inverse + offset[n]; \
    for (idx e = 0; e < k * k; e++) a[e] = (T)0; \
    for (idx i = lo; i < hi; i++) \
      for (idx p = find(dc, dp[i], dp[i + 1], lo); p < dp[i + 1] && dc[p] < hi; p++) \
        a[(i - lo) * k + dc[p] - lo] = dv[p]; \
    T scale = 0; \
    for (idx e = 0; e < k * k; e++) scale = fmax(scale, fabs(a[e])); \
    int ok = scale != 0; \
    idx swaps[32]; \
    for (idx c = 0; ok && c < k; c++) { \
      idx p = c; T best = -1; \
      for (idx i = c; i < k; i++) if (fabs(a[i * k + c]) >= best) { best = fabs(a[i * k + c]); p = i; } \
      if ((double)best <= 1e-14 * (double)scale) { ok = 0; break; } \
      swaps[c] = p; \
      if (p != c) for (idx j = 0; j < k; j++) { T t = a[p * k + j]; a[p * k + j] = a[c * k + j]; a[c * k + j] = t; } \
      T inv = (T)1 / a[c * k + c]; \
      a[c * k + c] = (T)1; \
      for (idx j = 0; j < k; j++) a[c * k + j] *= inv; \
      for (idx i = 0; i < k; i++) { \
        if (i == c) continue; \
        T f = a[i * k + c]; \
        if (f != (T)0) { a[i * k + c] = (T)0; for (idx j = 0; j < k; j++) a[i * k + j] -= f * a[c * k + j]; } \
      } \
    } \
    if (ok) { \
      for (idx c = k - 1; c >= 0; c--) \
        if (swaps[c] != c) for (idx i = 0; i < k; i++) { T t = a[i * k + c]; a[i * k + c] = a[i * k + swaps[c]]; a[i * k + swaps[c]] = t; } \
    } else { \
      for (idx e = 0; e < k * k; e++) a[e] = (T)0; \
      for (idx j = 0; j < k; j++) { \
        idx i = lo + j, q = find(dc, dp[i], dp[i + 1], i); \
        T v = q < dp[i + 1] && dc[q] == i ? dv[q] : (T)0; \
        a[j * k + j] = v == (T)0 ? (T)1 : (T)1 / v; \
      } \
    } \
  } }
INVERT(s, float)
INVERT(d, double)

// Multicolor Gauss-Seidel: node order[t] gets x on its rows = its block inverse times b minus
// the rest of its rows' products. The rows are in color order (node order[t]'s first at
// prow[t]); off-diagonal columns, after the n local ones, read the ghost values g, skipped when
// g is null. One-row nodes (point) have their inverse at their index.
template <class T> __device__ __forceinline__ void gs_node(int point, u64 t, const idx* order,
    const idx* prow, const idx* ptr, const u64* offset, const T* inv, const idx* rp,
    const idx* rc, const T* rv, u64 n, const T* g, const T* b, T* x) {
  if (point) {
    idx i = order[t], pr = prow[t];
    T v = b[i];
    for (idx p = rp[pr]; p < rp[pr + 1]; p++) {
      idx c = rc[p];
      if ((u64)c >= n) { if (g) v = v - rv[p] * g[c - n]; }
      else if (c != i) v = v - rv[p] * x[c];
    }
    x[i] = inv[i] * v;
    return;
  }
  idx u = order[t], lo = ptr[u], k = ptr[u + 1] - lo, pr = prow[t];
  T s[32];
  for (idx r = 0; r < k; r++) {
    T v = b[lo + r];
    for (idx p = rp[pr + r]; p < rp[pr + r + 1]; p++) {
      idx c = rc[p];
      if ((u64)c >= n) { if (g) v = v - rv[p] * g[c - n]; }
      else if (c < lo || c >= lo + k) v = v - rv[p] * x[c];
    }
    s[r] = v;
  }
  const T* a = inv + offset[u];
  for (idx r = 0; r < k; r++) {
    T v = mk<T>(0, 0);
    for (idx j = 0; j < k; j++) v = v + a[r * k + j] * s[j];
    x[lo + r] = v;
  }
}
// One color's cnt nodes, one thread per node: gs_point for one-row nodes, gs_color else.
#define GS(S, T) \
extern "C" __global__ void gs_point_##S(u64 cnt, const idx* order, const idx* prow, \
    const idx* ptr, const u64* offset, const T* inv, const idx* rp, const idx* rc, const T* rv, \
    u64 n, const T* g, const T* b, T* x) { \
  LOOP(t, cnt) gs_node<T>(1, t, order, prow, ptr, offset, inv, rp, rc, rv, n, g, b, x); } \
extern "C" __global__ void gs_color_##S(u64 cnt, const idx* order, const idx* prow, \
    const idx* ptr, const u64* offset, const T* inv, const idx* rp, const idx* rc, const T* rv, \
    u64 n, const T* g, const T* b, T* x) { \
  LOOP(t, cnt) gs_node<T>(0, t, order, prow, ptr, offset, inv, rp, rc, rv, n, g, b, x); }
GS(s, float)
GS(d, double)
GS(c, cx<float>)
GS(z, cx<double>)

// The diagonal of the diagonal block (zero where it stores none), or with invert its inverse
// (one for zero), one thread per row.
#define DIAGONAL(S, T) \
extern "C" __global__ void diagonal_##S(u64 nrows, const idx* rowptr, const idx* cols, \
    const T* vals, int invert, T* d) { \
  LOOP(i, nrows) { \
    idx lo = rowptr[i], hi = rowptr[i + 1], q = find(cols, lo, hi, (idx)i); \
    T v = (q < hi && cols[q] == (idx)i) ? vals[q] : mk<T>(0, 0); \
    if (invert) v = (re_of(v) == 0 && im_of(v) == 0) ? mk<T>(1, 0) : mk<T>(1, 0) / v; \
    d[i] = v; \
  } }

// Counts the rows (after the first) with the columns of the row before; with flags, marks them.
extern "C" __global__ void same_rows(u64 nrows, const idx* dp, const idx* dc, const idx* op, \
    const idx* oc, idx* flags, u64* count) {
  u64 mine = 0;
  LOOP(i, nrows) {
    int same = 0;
    if (i > 0 && dp[i + 1] - dp[i] == dp[i] - dp[i - 1] && op[i + 1] - op[i] == op[i] - op[i - 1]) {
      same = 1;
      for (idx k = 0; same && k < dp[i + 1] - dp[i]; k++) same = dc[dp[i] + k] == dc[dp[i - 1] + k];
      for (idx k = 0; same && k < op[i + 1] - op[i]; k++) same = oc[op[i] + k] == oc[op[i - 1] + k];
    }
    if (flags) flags[i] = same;
    mine += same;
  }
  add_count(count, mine);
}
DIAGONAL(s, float)
DIAGONAL(d, double)
DIAGONAL(c, cx<float>)
DIAGONAL(z, cx<double>)

// The number of rows whose diagonal entry is missing, zero, or below ratio times the row's
// largest magnitude, added to count[0].
#define WEAK(S, T) \
extern "C" __global__ void weak_rows_##S(u64 nrows, const idx* rowptr, const idx* cols, \
    const T* vals, double ratio, u64* count) { \
  u64 mine = 0; \
  LOOP(i, nrows) { \
    double max = 0, diag = 0; \
    for (idx k = rowptr[i]; k < rowptr[i + 1]; k++) { \
      double m = (double)absv(vals[k]); \
      max = fmax(max, m); \
      if (cols[k] == (idx)i) diag = m; \
    } \
    if (!(diag > 0 && diag >= ratio * max)) mine++; \
  } \
  add_count(count, mine); }
WEAK(s, float)
WEAK(d, double)
WEAK(c, cx<float>)
WEAK(z, cx<double>)

// The number of rows with entries, added to count[0].
extern "C" __global__ void filled_rows(u64 nrows, const idx* rowptr, u64* count) {
  u64 mine = 0;
  LOOP(i, nrows) { if (rowptr[i + 1] > rowptr[i]) mine++; }
  add_count(count, mine);
}

// y = M b for nrows rows of M, stored by columns: a block per DR rows, its threads split the
// columns and sum in a fixed order.
#define DR 4
#define DENSE(S, T) \
extern "C" __global__ void dense_##S(u64 nrows, u64 ncols, const T* m, const T* b, T* y) { \
  __shared__ T sh[NT]; \
  int r = threadIdx.x % DR, part = threadIdx.x / DR; \
  for (u64 i0 = blockIdx.x * (u64)DR; i0 < nrows; i0 += (u64)DR * gridDim.x) { \
    u64 i = i0 + r; \
    T s = mk<T>(0, 0); \
    if (i < nrows) for (u64 j = part; j < ncols; j += NT / DR) s = s + m[j * nrows + i] * b[j]; \
    sh[threadIdx.x] = s; \
    __syncthreads(); \
    for (int w = NT / 2; w >= DR; w >>= 1) { \
      if (threadIdx.x < w) sh[threadIdx.x] = sh[threadIdx.x] + sh[threadIdx.x + w]; \
      __syncthreads(); \
    } \
    if (threadIdx.x < DR && i < nrows) y[i] = sh[threadIdx.x]; \
    __syncthreads(); \
  } }
DENSE(s, float)
DENSE(d, double)
DENSE(c, cx<float>)
DENSE(z, cx<double>)

// C = A B for A of m rows and k columns and B of k rows and p columns, all by columns: a block
// of 16 by 16 threads takes a 64 by 64 tile of C (a 4 by 4 patch per thread) and walks k in
// steps of 16 through shared memory, and adds the product to C; each entry sums in order of k.
#define GEMM(S, T) \
extern "C" __global__ void gemm_##S(u64 m, u64 k, u64 p, const T* a, const T* b, T* c) { \
  __shared__ T sa[16][65]; \
  __shared__ T sb[16][65]; \
  u64 ti = (m + 63) / 64, ntiles = ti * ((p + 63) / 64); \
  int tx = threadIdx.x % 16, ty = threadIdx.x / 16; \
  for (u64 t = blockIdx.x; t < ntiles; t += gridDim.x) { \
    u64 i0 = (t % ti) * 64, j0 = (t / ti) * 64; \
    T acc[4][4]; \
    for (int r = 0; r < 4; r++) for (int s = 0; s < 4; s++) acc[r][s] = mk<T>(0, 0); \
    for (u64 k0 = 0; k0 < k; k0 += 16) { \
      for (int r = 0; r < 4; r++) { \
        int ia = (threadIdx.x + 256 * r) % 64, qa = (threadIdx.x + 256 * r) / 64; \
        sa[qa][ia] = (i0 + ia < m && k0 + qa < k) ? a[(k0 + qa) * m + i0 + ia] : mk<T>(0, 0); \
        int qb = (threadIdx.x + 256 * r) % 16, jb = (threadIdx.x + 256 * r) / 16; \
        sb[qb][jb] = (k0 + qb < k && j0 + jb < p) ? b[(j0 + jb) * k + k0 + qb] : mk<T>(0, 0); \
      } \
      __syncthreads(); \
      for (int kk = 0; kk < 16; kk++) { \
        T av[4], bv[4]; \
        for (int r = 0; r < 4; r++) { av[r] = sa[kk][tx + 16 * r]; bv[r] = sb[kk][ty + 16 * r]; } \
        for (int r = 0; r < 4; r++) for (int s = 0; s < 4; s++) acc[r][s] = acc[r][s] + av[r] * bv[s]; \
      } \
      __syncthreads(); \
    } \
    for (int r = 0; r < 4; r++) for (int s = 0; s < 4; s++) \
      if (i0 + tx + 16 * r < m && j0 + ty + 16 * s < p) \
        c[(j0 + ty + 16 * s) * m + i0 + tx + 16 * r] = c[(j0 + ty + 16 * s) * m + i0 + tx + 16 * r] + acc[r][s]; \
  } }
GEMM(s, float)
GEMM(d, double)
GEMM(c, cx<float>)
GEMM(z, cx<double>)

// An overlapping subdomain's m entries: the leaves below the n owned entries, the owned
// entries, and the leaves above them. Restriction zeros the leaves' places when leaves is
// null; prolongation copies the owned entries to y and, when leaves is not null, the others
// to leaves. Fill copies the subdomain matrix's m values from the diagonal block's nd values,
// the off-diagonal block's no, and the fetched rows'.
#define OVERLAP(S, T) \
extern "C" __global__ void ovl_restrict_##S(const T* x, const T* leaves, u64 below, u64 n, u64 m, T* out) { \
  LOOP(i, m) { \
    if (i >= below && i < below + n) out[i] = x[i - below]; \
    else out[i] = leaves ? leaves[i < below ? i : i - n] : mk<T>(0, 0); } } \
extern "C" __global__ void ovl_prolong_##S(const T* sub, u64 below, u64 n, u64 m, T* y, T* leaves) { \
  LOOP(i, m) { \
    if (i >= below && i < below + n) y[i - below] = sub[i]; \
    else if (leaves) leaves[i < below ? i : i - n] = sub[i]; } } \
extern "C" __global__ void ovl_fill_##S(const u64* src, u64 nd, u64 no, const T* dv, const T* ov, const T* fv, u64 m, T* out) { \
  LOOP(k, m) { u64 s = src[k]; out[k] = s < nd ? dv[s] : s < nd + no ? ov[s - nd] : fv[s - nd - no]; } }
OVERLAP(s, float)
OVERLAP(d, double)
OVERLAP(c, cx<float>)
OVERLAP(z, cx<double>)

// Row scaling, and sums of matrices into a kept pattern: out[map[k]] += a x[k].
#define SPARSE(S, T) \
extern "C" __global__ void rowscale_##S(u64 nrows, const idx* rowptr, const T* s, T* v) { \
  LOOP(i, nrows) { T a = s[i]; for (idx k = rowptr[i]; k < rowptr[i + 1]; k++) v[k] = v[k] * a; } } \
extern "C" __global__ void zero_##S(u64 n, T* v) { LOOP(i, n) v[i] = mk<T>(0, 0); } \
extern "C" __global__ void addmap_##S(u64 n, const u64* map, const T* x, \
    typename real_of<T>::type ar, typename real_of<T>::type ai, T* out) { \
  T a = mk<T>(ar, ai); LOOP(k, n) out[map[k]] = out[map[k]] + a * x[k]; }
SPARSE(s, float)
SPARSE(d, double)
SPARSE(c, cx<float>)
SPARSE(z, cx<double>)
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

/// Multicolor Gauss-Seidel data in CUDA memory, by address: the nodes by color (color `c` at
/// `cptr[c]..cptr[c + 1]` of `order` and `prow`), the first row of each in color order, the rows
/// in that order (offsets, columns with the off-diagonal block's after the local ones, values),
/// and the node blocks (node offsets, inverse offsets, inverses).
pub(crate) struct ColorSweep<'a> {
    pub(crate) order: u64,
    pub(crate) cptr: &'a [usize],
    pub(crate) prow: u64,
    pub(crate) rowptr: u64,
    pub(crate) cols: u64,
    pub(crate) values: u64,
    pub(crate) blocks: (u64, u64, u64),
    // Every node has one row.
    pub(crate) pointwise: bool,
}

/// The arguments of `csrstep_S` after the mode: rhs, d, x0, x1, the coefficients, and out.
struct StepArgs([KernelArg; 11]);

/// A CSR block in CUDA memory.
pub(crate) struct DevCsr<T> {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    // Rows with entries, counted at the first product of a block made on the device.
    filled: Option<usize>,
    rowptr: DeviceArray<LocalIndex>,
    cols: DeviceArray<LocalIndex>,
    values: DeviceArray<T>,
    // The cuSPARSE descriptor and work buffer, made at the first library product.
    spmat: Option<SpMat>,
    buffer: Option<DeviceArray<u64>>,
}

/// Blocks with fewer entries multiply with the row kernel: on the RTX 3090, W-cycles of ex29
/// solve in 0.72 of the time with cuSPARSE on every level, and larger blocks are faster with
/// cuSPARSE.
const ROW_KERNEL_NNZ: usize = 1 << 20;

/// Rows per block of the dense product (`DR` in `dense_S`), and the block's threads.
const DENSE_ROWS: usize = 4;
const NT: usize = 256;

impl<T: Scalar> DevCsr<T> {
    #[track_caller]
    pub(crate) fn new(cuda: &Arc<Cuda>, a: &Csr<T>) -> Result<Self> {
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
            filled: Some(rowptr.windows(2).filter(|w| w[0] < w[1]).count()),
            rowptr: DeviceArray::from_host(cuda, &rowptr)?,
            cols: DeviceArray::from_host(cuda, a.col_indices())?,
            values: DeviceArray::from_host(cuda, a.values())?,
            spmat: None,
            buffer: None,
        })
    }

    /// A block of `nrows` empty rows and no columns.
    pub(crate) fn empty(cuda: &Arc<Cuda>, nrows: usize) -> Result<Self> {
        let mut e = DevCsr::from_device(
            nrows,
            0,
            DeviceArray::zeros(cuda, nrows + 1)?,
            DeviceArray::zeros(cuda, 0)?,
            DeviceArray::zeros(cuda, 0)?,
        );
        e.filled = Some(0);
        Ok(e)
    }

    /// A block from device arrays: `nrows + 1` row offsets, and the columns and values.
    pub(crate) fn from_device(
        nrows: usize,
        ncols: usize,
        rowptr: DeviceArray<LocalIndex>,
        cols: DeviceArray<LocalIndex>,
        values: DeviceArray<T>,
    ) -> Self {
        debug_assert!(rowptr.len() == nrows + 1 && cols.len() == values.len());
        DevCsr {
            nrows,
            ncols,
            nnz: cols.len(),
            filled: None,
            rowptr,
            cols,
            values,
            spmat: None,
            buffer: None,
        }
    }

    /// The number of entries.
    pub(crate) fn nnz(&self) -> usize {
        self.nnz
    }

    /// A copy in new device buffers.
    fn deep_clone(&self, cuda: &Arc<Cuda>) -> Result<Self> {
        let copy = |a: &DeviceArray<LocalIndex>| -> Result<DeviceArray<LocalIndex>> {
            let mut b = DeviceArray::zeros(cuda, a.len())?;
            b.copy_from_device(a)?;
            Ok(b)
        };
        let mut values = DeviceArray::zeros(cuda, self.values.len())?;
        values.copy_from_device(&self.values)?;
        Ok(DevCsr {
            nrows: self.nrows,
            ncols: self.ncols,
            nnz: self.nnz,
            filled: self.filled,
            rowptr: copy(&self.rowptr)?,
            cols: copy(&self.cols)?,
            values,
            spmat: None,
            buffer: None,
        })
    }

    /// The block in host memory, with pattern identifier `pattern`.
    pub(crate) fn download(&self, pattern: u64) -> Result<Csr<T>> {
        let mut rowptr = vec![0 as LocalIndex; self.nrows + 1];
        if self.nnz > 0 {
            self.rowptr.copy_to_host(&mut rowptr)?;
        }
        let mut cols = vec![0 as LocalIndex; self.nnz];
        self.cols.copy_to_host(&mut cols)?;
        let mut values = vec![T::zero(); self.nnz];
        self.values.copy_to_host(&mut values)?;
        let rowptr = rowptr.into_iter().map(to_usize).collect();
        Ok(Csr::with_pattern(
            self.nrows, self.ncols, rowptr, cols, values, pattern,
        ))
    }

    /// The number of rows with entries.
    fn filled(&mut self, cuda: &Arc<Cuda>) -> Result<usize> {
        if let Some(f) = self.filled {
            return Ok(f);
        }
        let count = DeviceArray::<u64>::zeros(cuda, 1)?;
        // SAFETY: filled_rows reads rowptr[0..=nrows] and adds to count[0].
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                "filled_rows",
                self.nrows,
                &[
                    KernelArg::U64(self.nrows as u64),
                    KernelArg::U64(self.rowptr.ptr()),
                    KernelArg::U64(count.ptr()),
                ],
            )?;
        }
        let mut host = [0];
        count.copy_to_host(&mut host)?;
        self.filled = Some(host[0] as usize);
        Ok(host[0] as usize)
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
        if self.row_kernel(cuda, kernel)? {
            if kernel == MatMultKernel::CpuOrder {
                return self.mult_rows(cuda, x, y, add);
            }
            return self.mult_groups(cuda, x, y, add);
        }
        cuda.with_cusparse(|h| self.mult_library(cuda, h, x, y, add))
    }

    /// Lanes per row: a quarter of the mean row length, a power of two up to a warp, or 1 below
    /// 8 entries. On the RTX 3090, groups beat cuSPARSE from 8 (ex19, ex17, ex62's velocity),
    /// and restrictions from smoothed aggregation have few rows of thousands of entries.
    fn group(&self) -> usize {
        let mean = self.nnz / self.nrows.max(1);
        if mean < 8 {
            return 1;
        }
        (mean / 4).next_power_of_two().min(32)
    }

    /// The product with [`Self::group`] lanes per row, or with [`Self::mult_rows`].
    fn mult_groups(&self, cuda: &Cuda, x: u64, y: u64, add: bool) -> Result<()> {
        let g = self.group();
        if g < 2 {
            return self.mult_rows(cuda, x, y, add);
        }
        let kernel = format!("csrmvg_{}", suffix::<T>().expect("checked at the copy"));
        // SAFETY: as csrmv_S in mult_rows; the launch has g threads per row.
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &kernel,
                self.nrows * g,
                &[
                    KernelArg::U64(self.nrows as u64),
                    KernelArg::U64(self.rowptr.ptr()),
                    KernelArg::U64(self.cols.ptr()),
                    KernelArg::U64(self.values.ptr()),
                    KernelArg::U64(x),
                    KernelArg::U64(y),
                    KernelArg::I32(add.into()),
                    KernelArg::I32(g as i32),
                ],
            )
        }
    }

    /// Whether products take the row kernels: blocks below ROW_KERNEL_NNZ entries, one launch
    /// against cuSPARSE's two or three, and blocks whose rows take lane groups. cuSPARSE's
    /// CSR_ALG2 (CUDA 12.8) drops `y` from `y += A x` when one row has entries.
    fn row_kernel(&mut self, cuda: &Arc<Cuda>, kernel: MatMultKernel) -> Result<bool> {
        Ok(kernel == MatMultKernel::CpuOrder
            || self.nnz < ROW_KERNEL_NNZ
            || self.group() > 1
            || self.filled(cuda)? < 2)
    }

    /// The Jacobi step's update with this block's product of `x` (`mode` 0), `y` plus it (1),
    /// or `y` alone (2), as `csrstep_S`.
    fn step_rows(
        &self,
        cuda: &Cuda,
        kernel: MatMultKernel,
        (x, y, mode): (u64, u64, i32),
        s: &StepArgs,
    ) -> Result<()> {
        let cpu = kernel == MatMultKernel::CpuOrder;
        let g = if mode == 2 || cpu { 1 } else { self.group() };
        let name = if g > 1 { "csrstepg" } else { "csrstep" };
        let f = format!("{name}_{}", suffix::<T>().expect("checked at the copy"));
        let mut args = vec![
            KernelArg::U64(self.nrows as u64),
            KernelArg::U64(self.rowptr.ptr()),
            KernelArg::U64(self.cols.ptr()),
            KernelArg::U64(self.values.ptr()),
            KernelArg::U64(x),
            KernelArg::U64(y),
            KernelArg::I32(mode),
        ];
        args.extend_from_slice(&s.0);
        if g > 1 {
            args.push(KernelArg::I32(g as i32));
        }
        // SAFETY: csrstep_S reads the block as csrmv_S (unless mode is 2), and y, rhs, d, x0
        // (if not null), and x1 at the nrows rows, and writes out there; csrstepg_S as well,
        // with g threads per row.
        unsafe { launch(cuda, MODULE, source(), &f, self.nrows * g, &args) }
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
            let buffer = DeviceArray::<u64>::zeros(cuda, size.div_ceil(8).max(1))?;
            // The row partition depends on the pattern only: made once here, not per product.
            // SAFETY: as above, with the buffer of the size cuSPARSE asked for.
            check(unsafe {
                sys::cusparseSpMV_preprocess(
                    h,
                    op,
                    alpha,
                    mat,
                    vx.0,
                    beta,
                    vy.0,
                    ty,
                    alg,
                    buffer.ptr() as *mut c_void,
                )
            })?;
            self.buffer = Some(buffer);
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

/// A block of a matrix in CUDA memory, for kernels: `nrows + 1` row offsets and `nnz` columns
/// (`LocalIndex`) and values, by device address.
#[derive(Clone, Copy, Debug)]
pub struct DeviceBlock {
    /// The number of rows.
    pub nrows: usize,
    /// The number of columns.
    pub ncols: usize,
    /// The number of entries.
    pub nnz: usize,
    /// The address of the row offsets.
    pub rowptr: u64,
    /// The address of the columns, increasing in each row.
    pub cols: u64,
    /// The address of the values.
    pub values: u64,
}

impl<T: Scalar> DevCsr<T> {
    pub(crate) fn view(&self) -> DeviceBlock {
        DeviceBlock {
            nrows: self.nrows,
            ncols: self.ncols,
            nnz: self.nnz,
            rowptr: self.rowptr.ptr(),
            cols: self.cols.ptr(),
            values: self.values.ptr(),
        }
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

impl<T: Scalar> DevMat<T> {
    fn new(
        cuda: &Arc<Cuda>,
        diag: DevCsr<T>,
        offd: DevCsr<T>,
        kernel: MatMultKernel,
    ) -> Result<Self> {
        Ok(DevMat {
            ghosts: DeviceArray::zeros(cuda, offd.ncols)?,
            diag,
            offd,
            buffers: SfDeviceBuffers::default(),
            kernel,
            state: 0,
        })
    }
}

/// The device copy of a [`crate::CsrMat`], made on first use. Clones with host blocks share
/// it: they have the same pattern, and states are unique, so the copy holds the values of
/// whichever state it was last made current for.
pub(crate) struct DeviceCopy<T>(Arc<Mutex<Option<DevMat<T>>>>);

impl<T> Default for DeviceCopy<T> {
    fn default() -> Self {
        DeviceCopy(Arc::new(Mutex::new(None)))
    }
}

impl<T> Clone for DeviceCopy<T> {
    fn clone(&self) -> Self {
        DeviceCopy(self.0.clone())
    }
}

impl<T> std::fmt::Debug for DeviceCopy<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeviceCopy")
    }
}

/// The parts of a distributed matrix that a device product reads.
pub(crate) struct Parts<'a, T> {
    // The host blocks, if the matrix has them.
    pub(crate) host: Option<&'a Blocks<T>>,
    pub(crate) sf: &'a Sf,
    pub(crate) state: u64,
    pub(crate) kernel: MatMultKernel,
}

/// A matrix's device copy and the host parts used to refresh it.
pub(crate) type DeviceOperand<'a, T> = (&'a DeviceCopy<T>, Parts<'a, T>);

impl<T: Scalar> DeviceCopy<T> {
    /// `y = A x`, or `y += A x` with `add`, with `x` and `y` in CUDA memory on `cuda`.
    pub(crate) fn mult(
        &self,
        cuda: &Arc<Cuda>,
        a: Parts<'_, T>,
        x: &Vector<T>,
        y: &mut Vector<T>,
        add: bool,
    ) -> Result<()> {
        let mut guard = self.current(cuda, &a)?;
        let d = guard.as_mut().expect("made by current");
        let (Some(xp), Some(yp)) = (x.device_ptr(), y.device_ptr_mut()) else {
            bail!(Unsupported, "a device product needs vectors in CUDA memory");
        };
        let pending = a.sf.bcast_device_begin(x, &mut d.buffers)?;
        d.diag.mult(cuda, d.kernel, xp, yp, add)?;
        pending.end(&mut d.ghosts)?;
        d.offd.mult(cuda, d.kernel, d.ghosts.ptr(), yp, true)
    }

    /// [`crate::CsrMat::jacobi_step`] with the vectors in CUDA memory on `cuda`: the update
    /// rides on the last product kernel when that is the row kernel.
    pub(crate) fn jacobi_step(
        &self,
        cuda: &Arc<Cuda>,
        a: Parts<'_, T>,
        step: &crate::JacobiStep<'_, T>,
        work: &mut Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        let mut guard = self.current(cuda, &a)?;
        let d = guard.as_mut().expect("made by current");
        let ptr = |v: &Vector<T>| v.device_ptr();
        let (Some(x1), Some(rhs), Some(dp), Some(wp)) =
            (ptr(step.x1), ptr(step.rhs), ptr(step.d), ptr(work))
        else {
            bail!(
                Unsupported,
                "a device Jacobi step needs vectors in CUDA memory"
            );
        };
        let x0 = match step.x0 {
            Some((_, v)) => match v.device_ptr() {
                Some(p) => p,
                None => bail!(
                    Unsupported,
                    "a device Jacobi step needs vectors in CUDA memory"
                ),
            },
            None => 0,
        };
        let Some(op) = out.device_ptr_mut() else {
            bail!(
                Unsupported,
                "a device Jacobi step needs vectors in CUDA memory"
            );
        };
        let a0 = step.x0.map_or(T::zero(), |x| x.0);
        let [ar, ai] = oxpetsc_vec::cuda::scalar_args(a0);
        let [br, bi] = oxpetsc_vec::cuda::scalar_args(step.b);
        let [cr, ci] = oxpetsc_vec::cuda::scalar_args(step.c);
        let args = StepArgs([
            KernelArg::U64(rhs),
            KernelArg::U64(dp),
            KernelArg::U64(x0),
            KernelArg::U64(x1),
            ar,
            ai,
            br,
            bi,
            cr,
            ci,
            KernelArg::U64(op),
        ]);
        let pending = a.sf.bcast_device_begin(step.x1, &mut d.buffers)?;
        if d.offd.nnz == 0 && d.diag.row_kernel(cuda, d.kernel)? {
            pending.end(&mut d.ghosts)?;
            return d.diag.step_rows(cuda, d.kernel, (x1, 0, 0), &args);
        }
        d.diag.mult(cuda, d.kernel, x1, wp, false)?;
        pending.end(&mut d.ghosts)?;
        if d.offd.nnz > 0 && d.offd.row_kernel(cuda, d.kernel)? {
            return d
                .offd
                .step_rows(cuda, d.kernel, (d.ghosts.ptr(), wp, 1), &args);
        }
        d.offd.mult(cuda, d.kernel, d.ghosts.ptr(), wp, true)?;
        d.offd.step_rows(cuda, d.kernel, (0, wp, 2), &args)
    }

    /// `sweeps` symmetric multicolor Gauss-Seidel sweeps ([`ColorSweep`]) with `x` and `b` in
    /// CUDA memory: colors `0..C` then `C - 1` down to 0 (the last color's second pass would
    /// repeat it). The off-process values of `x` are fetched before each sweep with `fetch`
    /// (collective), except a first `zero` one, which reads none.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gs_sweeps(
        &self,
        cuda: &Arc<Cuda>,
        a: Parts<'_, T>,
        sweep: &ColorSweep<'_>,
        b: &Vector<T>,
        x: &mut Vector<T>,
        zero: bool,
        sweeps: usize,
        fetch: bool,
    ) -> Result<()> {
        let s = kernels_for::<T>()?;
        let mut guard = self.current(cuda, &a)?;
        let d = guard.as_mut().expect("made by current");
        let Some(bp) = b.device_ptr() else {
            bail!(
                Unsupported,
                "device Gauss-Seidel needs vectors in CUDA memory"
            );
        };
        let n = d.diag.nrows as u64;
        let cptr = sweep.cptr;
        let colors = cptr.len().saturating_sub(1);
        for k in 0..sweeps {
            let g = if fetch && !(zero && k == 0) {
                let pending = a.sf.bcast_device_begin(x, &mut d.buffers)?;
                pending.end(&mut d.ghosts)?;
                d.ghosts.ptr()
            } else {
                0
            };
            let Some(xp) = x.device_ptr_mut() else {
                bail!(
                    Unsupported,
                    "device Gauss-Seidel needs vectors in CUDA memory"
                );
            };
            let tail = [
                KernelArg::U64(sweep.blocks.0),
                KernelArg::U64(sweep.blocks.1),
                KernelArg::U64(sweep.blocks.2),
                KernelArg::U64(sweep.rowptr),
                KernelArg::U64(sweep.cols),
                KernelArg::U64(sweep.values),
                KernelArg::U64(n),
                KernelArg::U64(g),
                KernelArg::U64(bp),
                KernelArg::U64(xp),
            ];
            let kind = if sweep.pointwise { "point" } else { "color" };
            let name = format!("gs_{kind}_{s}");
            for c in (0..colors).chain((0..colors.saturating_sub(1)).rev()) {
                let cnt = cptr[c + 1] - cptr[c];
                let at = (cptr[c] * size_of::<LocalIndex>()) as u64;
                let mut args = vec![
                    KernelArg::U64(cnt as u64),
                    KernelArg::U64(sweep.order + at),
                    KernelArg::U64(sweep.prow + at),
                ];
                args.extend(tail);
                // SAFETY: gs_node reads order and prow at the color's places, each node's
                // offsets and k by k inverse, its rows in color order, b, x, and the ghosts (one
                // per off-diagonal column); it writes x on the node's rows, which no other node
                // of the color reads, as the coloring separates nodes coupled in the block.
                unsafe { launch(cuda, MODULE, source(), &name, cnt, &args)? };
            }
        }
        Ok(())
    }

    /// A copy holding the blocks `diag` and `offd` made on the device.
    pub(crate) fn from_blocks(cuda: &Arc<Cuda>, diag: DevCsr<T>, offd: DevCsr<T>) -> Result<Self> {
        let d = DevMat::new(cuda, diag, offd, MatMultKernel::default())?;
        Ok(DeviceCopy(Arc::new(Mutex::new(Some(d)))))
    }

    /// Makes the device copy current.
    pub(crate) fn sync(&self, cuda: &Arc<Cuda>, a: &Parts<'_, T>) -> Result<()> {
        drop(self.current(cuda, a)?);
        Ok(())
    }

    /// Records that the device values are those of state `state`.
    pub(crate) fn set_state(&self, state: u64) {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(d) = guard.as_mut() {
            d.state = state;
        }
    }

    /// The blocks of state `state` in host memory, with the patterns of `shape`.
    pub(crate) fn download(&self, shape: &Shape, state: u64) -> Result<Blocks<T>> {
        let guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(d) = guard.as_ref() else {
            bail!(
                ArgWrong,
                "the matrix has neither host blocks nor a device copy"
            );
        };
        ensure!(
            d.state == state,
            ArgWrong,
            "the device copy holds other values than the matrix"
        );
        let _e = log_event!("MatCopyToHost");
        Ok(Blocks::new(
            d.diag.download(shape.patterns[0])?,
            d.offd.download(shape.patterns[1])?,
        ))
    }

    /// A copy in new device buffers, or a new empty copy if there is none.
    pub(crate) fn deep_clone(&self) -> Result<Self> {
        let guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(d) = guard.as_ref() else {
            return Ok(DeviceCopy::default());
        };
        let cuda = d.ghosts.cuda();
        let mut copy = DevMat::new(
            cuda,
            d.diag.deep_clone(cuda)?,
            d.offd.deep_clone(cuda)?,
            d.kernel,
        )?;
        copy.state = d.state;
        Ok(DeviceCopy(Arc::new(Mutex::new(Some(copy)))))
    }

    /// Makes the copy this matrix's own and present, for a kernel that writes its values: made
    /// from `host` if missing, copied if shared.
    pub(crate) fn make_unique(
        &mut self,
        cuda: &Arc<Cuda>,
        host: Option<&Blocks<T>>,
        shape: &Shape,
        state: u64,
    ) -> Result<()> {
        if Arc::strong_count(&self.0) > 1 {
            *self = self.deep_clone()?;
        }
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.is_none() {
            let Some(h) = host else {
                bail!(
                    ArgWrong,
                    "the matrix has neither host blocks nor a device copy"
                );
            };
            let _e = log_event!("MatCopyToDevice");
            kernels_for::<T>()?;
            let mut d = DevMat::new(
                cuda,
                DevCsr::new(cuda, &h.diag)?,
                DevCsr::new(cuda, &h.offd)?,
                MatMultKernel::default(),
            )?;
            d.state = state;
            *guard = Some(d);
        }
        debug_assert!(guard.as_ref().is_some_and(|d| d.diag.nnz == shape.nnz[0]));
        Ok(())
    }

    /// The diagonal of the matrix, or with `invert` its inverse (one for zero), into `d` in
    /// CUDA memory.
    pub(crate) fn diagonal(
        &self,
        cuda: &Arc<Cuda>,
        a: &Parts<'_, T>,
        invert: bool,
        d: &mut Vector<T>,
    ) -> Result<()> {
        let s = kernels_for::<T>()?;
        let guard = self.current(cuda, a)?;
        let m = guard.as_ref().expect("made by current");
        let Some(dp) = d.device_ptr_mut() else {
            bail!(
                Unsupported,
                "the diagonal of a device matrix goes into CUDA memory"
            );
        };
        // SAFETY: diagonal_S reads the rows of the diagonal block below nrows and writes d,
        // which holds the nrows owned rows.
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &format!("diagonal_{s}"),
                m.diag.nrows,
                &[
                    KernelArg::U64(m.diag.nrows as u64),
                    KernelArg::U64(m.diag.rowptr.ptr()),
                    KernelArg::U64(m.diag.cols.ptr()),
                    KernelArg::U64(m.diag.values.ptr()),
                    KernelArg::I32(invert.into()),
                    KernelArg::U64(dp),
                ],
            )
        }
    }

    /// Whether a row of the diagonal block has a diagonal entry missing or below `ratio` times
    /// its largest magnitude ([`crate::weak_diagonal`]), in CUDA memory.
    pub(crate) fn weak_diagonal(
        &self,
        cuda: &Arc<Cuda>,
        a: &Parts<'_, T>,
        ratio: f64,
    ) -> Result<bool> {
        let s = kernels_for::<T>()?;
        let guard = self.current(cuda, a)?;
        let m = guard.as_ref().expect("made by current");
        let count = DeviceArray::<u64>::zeros(cuda, 1)?;
        // SAFETY: weak_rows_S reads the rows of the diagonal block below nrows and adds to
        // count[0].
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &format!("weak_rows_{s}"),
                m.diag.nrows,
                &[
                    KernelArg::U64(m.diag.nrows as u64),
                    KernelArg::U64(m.diag.rowptr.ptr()),
                    KernelArg::U64(m.diag.cols.ptr()),
                    KernelArg::U64(m.diag.values.ptr()),
                    KernelArg::F64(ratio),
                    KernelArg::U64(count.ptr()),
                ],
            )?;
        }
        let mut host = [0];
        count.copy_to_host(&mut host)?;
        Ok(host[0] > 0)
    }

    /// The rows (after the first) with the columns of the row before, and with `flags`, a flag
    /// per row (zero for the first) that marks them.
    pub(crate) fn same_rows(
        &self,
        cuda: &Arc<Cuda>,
        a: &Parts<'_, T>,
        flags: bool,
    ) -> Result<(usize, Vec<LocalIndex>)> {
        let guard = self.current(cuda, a)?;
        let m = guard.as_ref().expect("made by current");
        let n = m.diag.nrows;
        let f = DeviceArray::<LocalIndex>::zeros(cuda, if flags { n } else { 0 })?;
        let count = DeviceArray::<u64>::zeros(cuda, 1)?;
        // SAFETY: same_rows reads the rows of both blocks below nrows, and writes f[0..n] if
        // asked and adds to count[0].
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                "same_rows",
                n,
                &[
                    KernelArg::U64(n as u64),
                    KernelArg::U64(m.diag.rowptr.ptr()),
                    KernelArg::U64(m.diag.cols.ptr()),
                    KernelArg::U64(m.offd.rowptr.ptr()),
                    KernelArg::U64(m.offd.cols.ptr()),
                    KernelArg::U64(if flags { f.ptr() } else { 0 }),
                    KernelArg::U64(count.ptr()),
                ],
            )?;
        }
        let mut c = [0];
        count.copy_to_host(&mut c)?;
        let mut out = vec![0; f.len()];
        f.copy_to_host(&mut out)?;
        Ok((c[0] as usize, out))
    }

    /// Runs `f` on the current device blocks.
    pub(crate) fn with_blocks<R>(
        &self,
        cuda: &Arc<Cuda>,
        a: &Parts<'_, T>,
        f: impl FnOnce(&DevCsr<T>, &DevCsr<T>) -> Result<R>,
    ) -> Result<R> {
        let guard = self.current(cuda, a)?;
        let m = guard.as_ref().expect("made by current");
        f(&m.diag, &m.offd)
    }

    /// The device copy, made on first use, with the values of state `a.state`.
    fn current(
        &self,
        cuda: &Arc<Cuda>,
        a: &Parts<'_, T>,
    ) -> Result<MutexGuard<'_, Option<DevMat<T>>>> {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let stale = || {
            Error::new(
                ErrorKind::ArgWrong,
                "the device copy holds other values than the matrix, which has no host blocks",
            )
        };
        match &mut *guard {
            Some(d) if d.state == a.state => d.kernel = a.kernel,
            Some(d) => {
                d.kernel = a.kernel;
                let h = a.host.ok_or_else(stale)?;
                let _e = log_event!("MatCopyToDevice");
                d.diag.values.copy_from_host(h.diag.values())?;
                d.offd.values.copy_from_host(h.offd.values())?;
                d.state = a.state;
            }
            slot @ None => {
                let h = a.host.ok_or_else(stale)?;
                let _e = log_event!("MatCopyToDevice");
                kernels_for::<T>()?;
                let mut d = DevMat::new(
                    cuda,
                    DevCsr::new(cuda, &h.diag)?,
                    DevCsr::new(cuda, &h.offd)?,
                    a.kernel,
                )?;
                d.state = a.state;
                *slot = Some(d);
            }
        }
        Ok(guard)
    }
}

/// Checks that `T` has CUDA kernels.
#[track_caller]
fn kernels_for<T: 'static>() -> Result<char> {
    match suffix::<T>() {
        Some(s) => Ok(s),
        None => bail!(
            Unsupported,
            "{} has no CUDA kernels",
            std::any::type_name::<T>()
        ),
    }
}

/// The node blocks of a [`crate::NodeBlocks`] in CUDA memory, made on first use or formed
/// there. Clones share them.
#[derive(Default)]
pub(crate) struct DeviceBlocks<T>(OnceLock<Arc<DevBlocks<T>>>);

struct DevBlocks<T> {
    row_node: DeviceArray<LocalIndex>,
    ptr: DeviceArray<LocalIndex>,
    offset: DeviceArray<u64>,
    inverse: DeviceArray<T>,
}

impl<T> Clone for DeviceBlocks<T> {
    fn clone(&self) -> Self {
        DeviceBlocks(self.0.clone())
    }
}

impl<T> std::fmt::Debug for DeviceBlocks<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeviceBlocks")
    }
}

/// The row nodes, node offsets, and inverse offsets of node blocks, in CUDA memory.
fn node_maps(
    cuda: &Arc<Cuda>,
    ptr: &[usize],
    offset: &[usize],
) -> Result<(
    DeviceArray<LocalIndex>,
    DeviceArray<LocalIndex>,
    DeviceArray<u64>,
)> {
    let mut row_node = Vec::with_capacity(ptr.last().copied().unwrap_or(0));
    for (n, w) in ptr.windows(2).enumerate() {
        row_node.extend(std::iter::repeat_n(n as LocalIndex, w[1] - w[0]));
    }
    let ptr: Vec<LocalIndex> = ptr.iter().map(|&p| p as LocalIndex).collect();
    let offset: Vec<u64> = offset.iter().map(|&o| o as u64).collect();
    Ok((
        DeviceArray::from_host(cuda, &row_node)?,
        DeviceArray::from_host(cuda, &ptr)?,
        DeviceArray::from_host(cuda, &offset)?,
    ))
}

impl<T: Scalar> DeviceCopy<T> {
    /// The inverses of the matrix's diagonal node blocks (`ptr`, inverses at `offset`, `entries`
    /// in all), formed in CUDA memory as the host forms them.
    pub(crate) fn node_blocks(
        &self,
        cuda: &Arc<Cuda>,
        a: &Parts<'_, T>,
        ptr: &[usize],
        offset: &[usize],
        entries: usize,
    ) -> Result<DeviceBlocks<T>> {
        let s = kernels_for::<T>()?;
        let (row_node, dptr, doffset) = node_maps(cuda, ptr, offset)?;
        let inverse = DeviceArray::<T>::zeros(cuda, entries)?;
        let nn = ptr.len().saturating_sub(1);
        self.with_blocks(cuda, a, |d, _| {
            // SAFETY: invert_blocks_S reads each node's rows of the diagonal block and writes
            // its k * k inverse at its offset, within the entries.
            unsafe {
                launch(
                    cuda,
                    MODULE,
                    source(),
                    &format!("invert_blocks_{s}"),
                    nn,
                    &[
                        KernelArg::U64(nn as u64),
                        KernelArg::U64(dptr.ptr()),
                        KernelArg::U64(doffset.ptr()),
                        KernelArg::U64(d.rowptr.ptr()),
                        KernelArg::U64(d.cols.ptr()),
                        KernelArg::U64(d.values.ptr()),
                        KernelArg::U64(inverse.ptr()),
                    ],
                )
            }
        })?;
        let blocks = DeviceBlocks::default();
        let _ = blocks.0.set(Arc::new(DevBlocks {
            row_node,
            ptr: dptr,
            offset: doffset,
            inverse,
        }));
        Ok(blocks)
    }
}

impl<T: Scalar> DeviceBlocks<T> {
    /// The blocks in CUDA memory, uploaded from `inverse()` on first use: the addresses of the
    /// node offsets, the inverse offsets, and the inverses.
    pub(crate) fn get<'a>(
        &self,
        cuda: &Arc<Cuda>,
        ptr: &[usize],
        offset: &[usize],
        inverse: impl FnOnce() -> &'a [T],
    ) -> Result<(u64, u64, u64)>
    where
        T: 'a,
    {
        let d = self.blocks(cuda, ptr, offset, inverse)?;
        Ok((d.ptr.ptr(), d.offset.ptr(), d.inverse.ptr()))
    }

    fn blocks<'a>(
        &self,
        cuda: &Arc<Cuda>,
        ptr: &[usize],
        offset: &[usize],
        inverse: impl FnOnce() -> &'a [T],
    ) -> Result<&Arc<DevBlocks<T>>>
    where
        T: 'a,
    {
        if let Some(d) = self.0.get() {
            return Ok(d);
        }
        let (row_node, ptr, offset) = node_maps(cuda, ptr, offset)?;
        let d = Arc::new(DevBlocks {
            row_node,
            ptr,
            offset,
            inverse: DeviceArray::from_host(cuda, inverse())?,
        });
        Ok(self.0.get_or_init(|| d))
    }

    /// The `entries` inverses in host memory.
    pub(crate) fn download(&self, entries: usize) -> Result<Vec<T>> {
        let Some(d) = self.0.get() else {
            bail!(ArgWrong, "the node blocks are in neither memory");
        };
        let mut v = vec![T::zero(); entries];
        d.inverse.copy_to_host(&mut v)?;
        Ok(v)
    }

    /// `y = D^-1 x` for vectors in CUDA memory on `cuda`, uploading the blocks on first use.
    pub(crate) fn apply<'a>(
        &self,
        cuda: &Arc<Cuda>,
        ptr: &[usize],
        offset: &[usize],
        inverse: impl FnOnce() -> &'a [T],
        x: &Vector<T>,
        y: &mut Vector<T>,
    ) -> Result<()>
    where
        T: 'a,
    {
        let s = kernels_for::<T>()?;
        let d = self.blocks(cuda, ptr, offset, inverse)?;
        let (Some(xp), Some(yp)) = (x.device_ptr(), y.device_ptr_mut()) else {
            bail!(Unsupported, "a device product needs vectors in CUDA memory");
        };
        let n = d.row_node.len();
        // SAFETY: nodes_S reads row_node[0..n], the node pointers and offsets it names, the
        // inverse entries of each node (k by k from its offset), and x at the node's rows; it
        // writes y[0..n]. The vectors hold the n owned rows.
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &format!("nodes_{s}"),
                n,
                &[
                    KernelArg::U64(n as u64),
                    KernelArg::U64(d.row_node.ptr()),
                    KernelArg::U64(d.ptr.ptr()),
                    KernelArg::U64(d.offset.ptr()),
                    KernelArg::U64(d.inverse.ptr()),
                    KernelArg::U64(xp),
                    KernelArg::U64(yp),
                ],
            )
        }
    }
}

/// The rows of a dense matrix in CUDA memory, with a buffer for the vectors they multiply.
pub(crate) struct DeviceDense<T> {
    m: OnceLock<DeviceArray<T>>,
    b: Mutex<Option<DeviceArray<T>>>,
}

impl<T> Default for DeviceDense<T> {
    fn default() -> Self {
        DeviceDense {
            m: OnceLock::new(),
            b: Mutex::new(None),
        }
    }
}

impl<T: Scalar> DeviceDense<T> {
    /// `y = M b` for the `nrows` by `b.len()` matrix `m`, stored by columns, with `y` in CUDA
    /// memory on `cuda`. `m` is uploaded on first use.
    pub(crate) fn apply(
        &self,
        cuda: &Arc<Cuda>,
        m: &[T],
        b: &[T],
        y: &mut Vector<T>,
    ) -> Result<()> {
        let mut guard = self.b.lock().unwrap_or_else(PoisonError::into_inner);
        let db = match &mut *guard {
            Some(d) if d.len() == b.len() => d,
            slot => slot.insert(DeviceArray::zeros(cuda, b.len())?),
        };
        db.copy_from_host(b)?;
        self.apply_device(cuda, m, db, y)
    }

    /// Adds `M[:, first..first + k] B` to the `nrows` by `p` matrix `dc` in CUDA memory, for the
    /// `k` by `p` matrix `b`, both by columns; `m` is the whole matrix, uploaded on first use.
    pub(crate) fn gemm_into(
        &self,
        cuda: &Arc<Cuda>,
        m: &[T],
        first: usize,
        (nrows, k, p): (usize, usize, usize),
        b: &[T],
        dc: &DeviceArray<T>,
    ) -> Result<()> {
        let s = kernels_for::<T>()?;
        let dm = match self.m.get() {
            Some(d) => d,
            None => {
                let d = DeviceArray::from_host(cuda, m)?;
                self.m.get_or_init(|| d)
            }
        };
        let db = DeviceArray::from_host(cuda, b)?;
        let tiles = nrows.div_ceil(64) * p.div_ceil(64);
        let a = dm.ptr() + (first * nrows * size_of::<T>()) as u64;
        // SAFETY: gemm_S reads a[0..nrows * k] and b[0..k * p] and adds to c[0..nrows * p]; a
        // block of NT = 256 threads takes a tile.
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &format!("gemm_{s}"),
                tiles * NT,
                &[
                    KernelArg::U64(nrows as u64),
                    KernelArg::U64(k as u64),
                    KernelArg::U64(p as u64),
                    KernelArg::U64(a),
                    KernelArg::U64(db.ptr()),
                    KernelArg::U64(dc.ptr()),
                ],
            )
        }
    }

    /// The entries of the product `dc` of [`DeviceDense::gemm_into`], and `dc` as the device
    /// copy of the matrix they make.
    pub(crate) fn finish_gemm(
        &self,
        dc: DeviceArray<T>,
        len: usize,
    ) -> Result<(Vec<T>, DeviceDense<T>)> {
        let mut values = vec![T::zero(); len];
        dc.copy_to_host(&mut values)?;
        let device = DeviceDense {
            m: OnceLock::from(dc),
            b: Mutex::new(None),
        };
        Ok((values, device))
    }

    /// As [`DeviceDense::apply`], with `b` in CUDA memory.
    pub(crate) fn apply_device(
        &self,
        cuda: &Arc<Cuda>,
        m: &[T],
        db: &DeviceArray<T>,
        y: &mut Vector<T>,
    ) -> Result<()> {
        let s = kernels_for::<T>()?;
        let dm = match self.m.get() {
            Some(d) => d,
            None => {
                let d = DeviceArray::from_host(cuda, m)?;
                self.m.get_or_init(|| d)
            }
        };
        let Some(yp) = y.device_ptr_mut() else {
            bail!(Unsupported, "a device product needs vectors in CUDA memory");
        };
        let nrows = y.layout().local_size();
        // SAFETY: dense_S reads m[0..nrows * ncols] and b[0..ncols], and writes y[0..nrows];
        // a block of NT threads takes DENSE_ROWS rows.
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &format!("dense_{s}"),
                nrows.div_ceil(DENSE_ROWS) * NT,
                &[
                    KernelArg::U64(nrows as u64),
                    KernelArg::U64(db.len() as u64),
                    KernelArg::U64(dm.ptr()),
                    KernelArg::U64(db.ptr()),
                    KernelArg::U64(yp),
                ],
            )
        }
    }
}

/// Converts indices to [`LocalIndex`], which the caller has checked they fit.
fn local_indices(v: &[usize]) -> Vec<LocalIndex> {
    v.iter().map(|&i| i as LocalIndex).collect()
}

/// What the values of a product `C = A B` need in CUDA memory besides the three matrices: the
/// pattern of B's rows from other processes in the product's columns, and where B's and C's
/// off-diagonal columns are among them.
pub(crate) struct DeviceProduct<T> {
    nloc: usize,
    remote_ptr: DeviceArray<LocalIndex>,
    remote_index: DeviceArray<LocalIndex>,
    offd_index: DeviceArray<LocalIndex>,
    kept: DeviceArray<LocalIndex>,
    // The remote entries sorted by column within each row, as positions among those fetched,
    // and their values in that order.
    order: Vec<usize>,
    sorted: Vec<T>,
    remote_values: DeviceArray<T>,
}

impl<T: Scalar> DeviceProduct<T> {
    /// The maps of a product with `nloc` owned columns: each remote row's entries
    /// (`remote_ptr`) and their columns, each of B's off-diagonal columns' column, and the
    /// column of each of C's off-diagonal columns (`kept`, which [`DeviceProduct::set_kept`]
    /// can give later).
    pub(crate) fn new(
        cuda: &Arc<Cuda>,
        nloc: usize,
        remote_ptr: &[usize],
        remote_index: &[usize],
        offd_index: &[usize],
        kept: &[usize],
    ) -> Result<Self> {
        kernels_for::<T>()?;
        ensure!(
            remote_index.len() <= LocalIndex::MAX as usize,
            OutOfRange,
            "{} entries of rows from other processes exceed the local index limit",
            remote_index.len()
        );
        let mut order: Vec<usize> = (0..remote_index.len()).collect();
        for w in remote_ptr.windows(2) {
            order[w[0]..w[1]].sort_unstable_by_key(|&e| remote_index[e]);
        }
        let sorted_index: Vec<usize> = order.iter().map(|&e| remote_index[e]).collect();
        Ok(DeviceProduct {
            nloc,
            remote_ptr: DeviceArray::from_host(cuda, &local_indices(remote_ptr))?,
            remote_index: DeviceArray::from_host(cuda, &local_indices(&sorted_index))?,
            offd_index: DeviceArray::from_host(cuda, &local_indices(offd_index))?,
            kept: DeviceArray::from_host(cuda, &local_indices(kept))?,
            sorted: vec![T::zero(); order.len()],
            order,
            remote_values: DeviceArray::zeros(cuda, remote_index.len())?,
        })
    }

    /// Sets the column of each of C's off-diagonal columns.
    pub(crate) fn set_kept(&mut self, cuda: &Arc<Cuda>, kept: &[usize]) -> Result<()> {
        self.kept = DeviceArray::from_host(cuda, &local_indices(kept))?;
        Ok(())
    }

    /// Copies the values of B's remote rows to the device, sorted as their columns.
    pub(crate) fn load_remote(&mut self, remote: &[T]) -> Result<()> {
        for (v, &e) in self.sorted.iter_mut().zip(&self.order) {
            *v = remote[e];
        }
        self.remote_values.copy_from_host(&self.sorted)
    }

    /// What forming the product's pattern reads besides the factors.
    pub(crate) fn inputs<'a>(
        &'a self,
        cstart: GlobalIndex,
        ghosts: &'a [GlobalIndex],
    ) -> ProductInputs<'a, T> {
        ProductInputs {
            remote: (&self.remote_ptr, &self.remote_index, &self.remote_values),
            offd_index: &self.offd_index,
            nloc: self.nloc,
            cstart,
            ghosts,
        }
    }

    /// Computes the values of `c = a b` in `c`'s device copy from the device copies of `a`
    /// and `b` and the values of B's remote rows. The host values of `c` are left stale.
    pub(crate) fn values(
        &mut self,
        cuda: &Arc<Cuda>,
        a: DeviceOperand<'_, T>,
        b: DeviceOperand<'_, T>,
        c: DeviceOperand<'_, T>,
        remote: &[T],
    ) -> Result<()> {
        let s = kernels_for::<T>()?;
        self.load_remote(remote)?;
        // Matrices that share a copy (a matrix and its clones) lock it once, so they must
        // have the same values.
        let shared =
            |x: &DeviceOperand<'_, T>, y: &DeviceOperand<'_, T>| Arc::ptr_eq(&x.0.0, &y.0.0);
        ensure!(
            !shared(&a, &c) && !shared(&b, &c) && (!shared(&a, &b) || a.1.state == b.1.state),
            Unsupported,
            "a device product's factors and result must not be clones with other values"
        );
        let ga = a.0.current(cuda, &a.1)?;
        let gb = if shared(&a, &b) {
            None
        } else {
            Some(b.0.current(cuda, &b.1)?)
        };
        let mut gc = c.0.current(cuda, &c.1)?;
        let da = ga.as_ref().expect("made by current");
        let db = gb
            .as_ref()
            .map_or(da, |g| g.as_ref().expect("made by current"));
        let dc = gc.as_mut().expect("made by current");
        let rows = dc.diag.nrows;
        // Rows of many entries of A (P^T on coarse levels) take a block each.
        let per_block = rows > 0 && da.diag.nnz + da.offd.nnz >= 64 * rows;
        // SAFETY: product_S reads the rows of A's blocks below nrows, the rows of B's blocks
        // and of the remote rows they name, and the maps at the columns stored there, all
        // within the arrays uploaded from the host product's pattern; it writes C's values in
        // C's rows below nrows.
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &format!("product_{s}"),
                if per_block { 256 * rows } else { 32 * rows },
                &[
                    KernelArg::U64(rows as u64),
                    KernelArg::U64(self.nloc as u64),
                    KernelArg::U64(da.diag.rowptr.ptr()),
                    KernelArg::U64(da.diag.cols.ptr()),
                    KernelArg::U64(da.diag.values.ptr()),
                    KernelArg::U64(da.offd.rowptr.ptr()),
                    KernelArg::U64(da.offd.cols.ptr()),
                    KernelArg::U64(da.offd.values.ptr()),
                    KernelArg::U64(db.diag.rowptr.ptr()),
                    KernelArg::U64(db.diag.cols.ptr()),
                    KernelArg::U64(db.diag.values.ptr()),
                    KernelArg::U64(db.offd.rowptr.ptr()),
                    KernelArg::U64(db.offd.cols.ptr()),
                    KernelArg::U64(db.offd.values.ptr()),
                    KernelArg::U64(self.remote_ptr.ptr()),
                    KernelArg::U64(self.remote_index.ptr()),
                    KernelArg::U64(self.remote_values.ptr()),
                    KernelArg::U64(self.offd_index.ptr()),
                    KernelArg::U64(self.kept.ptr()),
                    KernelArg::U64(dc.diag.rowptr.ptr()),
                    KernelArg::U64(dc.diag.cols.ptr()),
                    KernelArg::U64(dc.diag.values.ptr()),
                    KernelArg::U64(dc.offd.rowptr.ptr()),
                    KernelArg::U64(dc.offd.cols.ptr()),
                    KernelArg::U64(dc.offd.values.ptr()),
                    KernelArg::U64(u64::from(per_block)),
                ],
            )
        }
    }
}

/// The LU factors of a dense matrix in CUDA memory, by cuSOLVER, with a buffer for the
/// right-hand side.
pub(crate) struct DevLu<T> {
    n: usize,
    m: i32,
    lu: DeviceArray<T>,
    pivots: DeviceArray<i32>,
    info: DeviceArray<i32>,
    rhs: Mutex<DeviceArray<T>>,
}

#[track_caller]
fn cusolver_check(status: cudarc::cusolver::sys::cusolverStatus_t) -> Result<()> {
    if status == cudarc::cusolver::sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(Error::new(
            ErrorKind::Device,
            format!("cuSOLVER: {status:?}"),
        ))
    }
}

impl<T: Scalar> DevLu<T> {
    /// Factors the `n` by `n` matrix with entry `(i, j)` at `values[j * n + i]`.
    pub(crate) fn new(cuda: &Arc<Cuda>, n: usize, values: &[T]) -> Result<Self> {
        use cudarc::cusolver::sys as cs;
        let s = kernels_for::<T>()?;
        ensure!(
            s == 's' || s == 'd',
            Unsupported,
            "the cuSOLVER LU takes real scalars, not {}",
            std::any::type_name::<T>()
        );
        let m = i32::try_from(n)
            .map_err(|_| Error::new(ErrorKind::OutOfRange, format!("{n} rows are too many")))?;
        let lu = DeviceArray::from_host(cuda, values)?;
        let pivots = DeviceArray::<i32>::zeros(cuda, n)?;
        let info = DeviceArray::<i32>::zeros(cuda, 1)?;
        cuda.with_cusolver(|h| {
            let mut lwork = 0;
            // SAFETY: lu holds n * n values of the type the suffix names; the calls write the
            // workspace size, then the factors in place, the n pivots, and the info.
            unsafe {
                if s == 'd' {
                    let a = lu.ptr() as *mut f64;
                    cusolver_check(cs::cusolverDnDgetrf_bufferSize(h, m, m, a, m, &mut lwork))?;
                    let work = DeviceArray::<f64>::zeros(cuda, lwork.max(1) as usize)?;
                    cusolver_check(cs::cusolverDnDgetrf(
                        h,
                        m,
                        m,
                        a,
                        m,
                        work.ptr() as *mut f64,
                        pivots.ptr() as *mut i32,
                        info.ptr() as *mut i32,
                    ))
                } else {
                    let a = lu.ptr() as *mut f32;
                    cusolver_check(cs::cusolverDnSgetrf_bufferSize(h, m, m, a, m, &mut lwork))?;
                    let work = DeviceArray::<f32>::zeros(cuda, lwork.max(1) as usize)?;
                    cusolver_check(cs::cusolverDnSgetrf(
                        h,
                        m,
                        m,
                        a,
                        m,
                        work.ptr() as *mut f32,
                        pivots.ptr() as *mut i32,
                        info.ptr() as *mut i32,
                    ))
                }
            }
        })?;
        let mut info_host = [0];
        info.copy_to_host(&mut info_host)?;
        ensure!(
            info_host[0] == 0,
            ZeroPivot,
            "the dense LU met a zero pivot at row {}",
            info_host[0] - 1
        );
        Ok(DevLu {
            n,
            m,
            lu,
            pivots,
            info,
            rhs: Mutex::new(DeviceArray::zeros(cuda, n)?),
        })
    }

    /// Solves with the right-hand side `b` of length n and copies the solution's entries
    /// `offset..offset + len`, `len` the local size of `y`, to `y` in CUDA memory.
    pub(crate) fn solve(
        &self,
        cuda: &Arc<Cuda>,
        b: &[T],
        offset: usize,
        y: &mut Vector<T>,
    ) -> Result<()> {
        self.solve_with(cuda, b.len(), |rhs| rhs.copy_from_host(b), offset, y)
    }

    /// As [`DevLu::solve`], with `b` in CUDA memory.
    pub(crate) fn solve_device(
        &self,
        cuda: &Arc<Cuda>,
        b: &DeviceArray<T>,
        offset: usize,
        y: &mut Vector<T>,
    ) -> Result<()> {
        self.solve_with(cuda, b.len(), |rhs| rhs.copy_from_device(b), offset, y)
    }

    /// Solves with the `n` by `nrhs` right-hand sides `b`, by columns, in one call; the
    /// solutions are by columns too.
    pub(crate) fn solve_many(&self, cuda: &Arc<Cuda>, b: &[T], nrhs: usize) -> Result<Vec<T>> {
        use cudarc::cusolver::sys as cs;
        ensure!(
            b.len() == self.n * nrhs,
            Incompatible,
            "{} values for {nrhs} right-hand sides of size {}",
            b.len(),
            self.n
        );
        let k = i32::try_from(nrhs).map_err(|_| {
            Error::new(
                ErrorKind::OutOfRange,
                format!("{nrhs} columns are too many"),
            )
        })?;
        if nrhs == 0 {
            return Ok(Vec::new());
        }
        let rhs = DeviceArray::from_host(cuda, b)?;
        let m = self.m;
        let op = cs::cublasOperation_t::CUBLAS_OP_N;
        cuda.with_cusolver(|h| {
            // SAFETY: the factors and pivots of new() and the n * nrhs values of rhs, of the
            // type the constructor checked; the solve overwrites rhs.
            unsafe {
                if suffix::<T>() == Some('d') {
                    cusolver_check(cs::cusolverDnDgetrs(
                        h,
                        op,
                        m,
                        k,
                        self.lu.ptr() as *const f64,
                        m,
                        self.pivots.ptr() as *const i32,
                        rhs.ptr() as *mut f64,
                        m,
                        self.info.ptr() as *mut i32,
                    ))
                } else {
                    cusolver_check(cs::cusolverDnSgetrs(
                        h,
                        op,
                        m,
                        k,
                        self.lu.ptr() as *const f32,
                        m,
                        self.pivots.ptr() as *const i32,
                        rhs.ptr() as *mut f32,
                        m,
                        self.info.ptr() as *mut i32,
                    ))
                }
            }
        })?;
        let mut x = vec![T::zero(); b.len()];
        rhs.copy_to_host(&mut x)?;
        Ok(x)
    }

    /// The solve with the `nb` values of the right-hand side that `fill` writes.
    fn solve_with(
        &self,
        cuda: &Arc<Cuda>,
        nb: usize,
        fill: impl FnOnce(&mut DeviceArray<T>) -> Result<()>,
        offset: usize,
        y: &mut Vector<T>,
    ) -> Result<()> {
        use cudarc::cusolver::sys as cs;
        let len = y.layout().local_size();
        ensure!(
            nb == self.n && offset + len <= self.n,
            Incompatible,
            "a right-hand side of {nb} and entries {offset}..{} for a matrix of size {}",
            offset + len,
            self.n
        );
        let Some(yp) = y.device_ptr_mut() else {
            bail!(
                Unsupported,
                "the dense LU solve needs a vector in CUDA memory"
            );
        };
        let mut rhs = self.rhs.lock().unwrap_or_else(PoisonError::into_inner);
        fill(&mut rhs)?;
        let m = self.m;
        let op = cs::cublasOperation_t::CUBLAS_OP_N;
        cuda.with_cusolver(|h| {
            // SAFETY: the factors and pivots of new() and the n values of rhs, of the type the
            // constructor checked; the solve overwrites rhs.
            unsafe {
                if suffix::<T>() == Some('d') {
                    cusolver_check(cs::cusolverDnDgetrs(
                        h,
                        op,
                        m,
                        1,
                        self.lu.ptr() as *const f64,
                        m,
                        self.pivots.ptr() as *const i32,
                        rhs.ptr() as *mut f64,
                        m,
                        self.info.ptr() as *mut i32,
                    ))
                } else {
                    cusolver_check(cs::cusolverDnSgetrs(
                        h,
                        op,
                        m,
                        1,
                        self.lu.ptr() as *const f32,
                        m,
                        self.pivots.ptr() as *const i32,
                        rhs.ptr() as *mut f32,
                        m,
                        self.info.ptr() as *mut i32,
                    ))
                }
            }
        })?;
        let size = size_of::<T>();
        // SAFETY: both ranges lie in live device buffers on the device's one stream: rhs holds
        // n values and y holds len.
        let r = unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                yp,
                rhs.ptr() + (offset * size) as u64,
                len * size,
                cuda.stream().cu_stream(),
            )
        };
        cuda.result(r)
    }
}

/// Launches the overlap or sparse kernel `name` (`ovl_restrict`, `ovl_prolong`, `ovl_fill`,
/// `rowscale`, `zero`, or `addmap`) for `T` over `m` entries.
///
/// # Safety
///
/// As [`launch`]: `args` match the kernel, and the addresses hold the entries it touches.
pub(crate) unsafe fn overlap_kernel<T: Scalar>(
    cuda: &Cuda,
    name: &str,
    m: usize,
    args: &[KernelArg],
) -> Result<()> {
    let s = kernels_for::<T>()?;
    // SAFETY: the caller's.
    unsafe { launch(cuda, MODULE, source(), &format!("{name}_{s}"), m, args) }
}
