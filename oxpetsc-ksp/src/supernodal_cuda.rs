//! Sparse Cholesky in CUDA memory by our kernels: faer's supernodal symbolic factorization on
//! the host, in nested dissection order, then the numeric factorization and the solves on the
//! device.
//!
//! Supernodes are split into pieces of at most 32 columns. Each step runs one launch that
//! updates tiles of 32 rows of a piece, then one that factors pieces (the diagonal block, then
//! the rows below it). A supernode takes the updates of all its descendants in one step, as
//! tiles over all its columns (left-looking), and those of its own pieces one piece per step
//! (right-looking). One block owns a tile and adds its updates in a fixed order, so factors
//! repeat bit for bit.

use crate::cudss::Source;
use faer::Side;
use faer::sparse::SymbolicSparseColMatRef;
use faer::sparse::linalg::{SupernodalThreshold, cholesky};
use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::{LocalIndex, RealScalar, Result, Scalar, bail};
use oxpetsc_vec::cuda::{DeviceArray, HEADER, KernelArg, launch, suffix};
use std::sync::{Arc, Mutex, OnceLock};

const MODULE: &str = "oxpetsc_supernodal";

/// The columns of a piece and the rows of a tile.
const TS: usize = 32;

/// The `info` of a factor whose pattern misses an update (a bug, not a property of the matrix).
const STRUCTURE: u64 = 1 << 62;

const KERNELS: &str = r#"
#define TS 32
#define KC 16
typedef unsigned int u32;

// Supernode u's table: first column, columns, rows, value offset, offset of its rows below the
// diagonal block. Its panel holds its columns by columns, rows first the columns' own.
__device__ __forceinline__ u64 rowg(const u64* sn, const idx* rows, u64 u, u64 i) {
  const u64* q = sn + 5 * u;
  return i < q[1] ? q[0] + i : (u64)rows[q[4] + i - q[1]];
}
// The first panel row in [lo, hi) of supernode u that is at least g.
__device__ u64 lbound(const u64* sn, const idx* rows, u64 u, u64 lo, u64 hi, u64 g) {
  while (lo < hi) {
    u64 m = lo + (hi - lo) / 2;
    if (rowg(sn, rows, u, m) < g) lo = m + 1; else hi = m;
  }
  return lo;
}

// Tile it = (piece and side, first row, contributions): subtracts A_u[q, k] B_u[p, k] over k in
// [k0, k1) for each contribution (u, k0, k1, first row), rows q in the tile and p in the piece.
// Cholesky: A = L, B = conj(L). LU: the L side (0) takes A = L and B = U^T, the U^T side (1),
// at offset ut, A = U^T and B = L, and the diagonal stays on the L side.
template <class T>
__device__ void upd_tile(const u32* it, const u64* sn, const idx* rows, const u32* pieces,
    const u32* contrib, T* val, u64 ut, int lu, u64* info) {
  __shared__ T tile[TS][TS + 1];
  __shared__ T A[TS][KC + 1];
  __shared__ T B[TS][KC + 1];
  __shared__ u32 cq0[NT], cnq[NT], cp0[NT], cnp[NT];
  __shared__ int trow[TS], tcol[TS];
  const int tid = threadIdx.x, tx = tid % TS, ty = tid / TS;
  const u64 p = it[0] & 0x7fffffffu, side = it[0] >> 31, r0 = it[1], cb = it[2], ce = it[3];
  const u64 s = pieces[3 * p], t0 = pieces[3 * p + 1], t1 = pieces[3 * p + 2];
  const u64 bs = sn[5 * s], nrs = sn[5 * s + 2];
  T* ps = val + (side ? ut : 0) + sn[5 * s + 3];
  const int w = (int)(t1 - t0), rn = (int)min((u64)TS, nrs - r0);
  const u64 ga = rowg(sn, rows, s, r0), gb = rowg(sn, rows, s, r0 + rn - 1);
  for (int e = tid; e < TS * TS; e += NT) {
    const int r = e % TS, c = e / TS;
    if (r < rn && c < w) tile[r][c] = ps[(t0 + c) * nrs + r0 + r];
  }
  for (u64 c0 = cb; c0 < ce; c0 += NT) {
    const int m = (int)min((u64)NT, ce - c0);
    __syncthreads();
    if (tid < m) {
      const u32* ct = contrib + 4 * (c0 + tid);
      const u64 u = ct[0], rs = ct[3], nru = sn[5 * u + 2];
      const u64 p0 = lbound(sn, rows, u, rs, nru, bs + t0);
      const u64 p1 = lbound(sn, rows, u, p0, nru, bs + t1);
      const u64 qa = lbound(sn, rows, u, p0, nru, ga);
      const u64 qb = lbound(sn, rows, u, qa, nru, gb + 1);
      cp0[tid] = (u32)p0; cnp[tid] = (u32)(p1 - p0); cq0[tid] = (u32)qa; cnq[tid] = (u32)(qb - qa);
    }
    __syncthreads();
    for (int j = 0; j < m; j++) {
      const int np = cnp[j], nq = cnq[j];
      if (np == 0 || nq == 0) continue;
      const u32* ct = contrib + 4 * (c0 + j);
      const u64 u = ct[0], k0 = ct[1], k1 = ct[2];
      const u64 nru = sn[5 * u + 2];
      const T* pa = val + (side ? ut : 0) + sn[5 * u + 3];
      const T* pb = val + (lu && !side ? ut : 0) + sn[5 * u + 3];
      const u64 p0 = cp0[j], q0 = cq0[j];
      if (tid < nq) {
        const u64 g = rowg(sn, rows, u, q0 + tid);
        const u64 i = lbound(sn, rows, s, r0, r0 + rn, g);
        trow[tid] = (i < r0 + rn && rowg(sn, rows, s, i) == g) ? (int)(i - r0) : -1;
      } else if (tid >= TS && tid < TS + np) {
        tcol[tid - TS] = (int)(rowg(sn, rows, u, p0 + tid - TS) - bs - t0);
      }
      T acc[4];
#pragma unroll
      for (int a = 0; a < 4; a++) acc[a] = mk<T>(0, 0);
      for (u64 kk = k0; kk < k1; kk += KC) {
        const int kc = (int)min((u64)KC, k1 - kk);
        __syncthreads();
        for (int e = tid; e < TS * KC; e += NT) {
          const int r = e % TS, k = e / TS;
          if (k < kc) {
            if (r < nq) A[r][k] = pa[(kk + k) * nru + q0 + r];
            if (r < np) B[r][k] = pb[(kk + k) * nru + p0 + r];
          }
        }
        __syncthreads();
        if (tx < np) {
          for (int k = 0; k < kc; k++) {
            const T b = lu ? B[tx][k] : conjv(B[tx][k]);
#pragma unroll
            for (int a = 0; a < 4; a++) acc[a] = acc[a] + A[ty + 8 * a][k] * b;
          }
        }
      }
#pragma unroll
      for (int a = 0; a < 4; a++) {
        const int r = ty + 8 * a;
        if (r < nq && tx < np) {
          const int tr = trow[r];
          if (tr >= 0) tile[tr][tcol[tx]] = tile[tr][tcol[tx]] - acc[a];
          else atomicMin(info, STRUCTURE);
        }
      }
      __syncthreads();
    }
  }
  __syncthreads();
  for (int e = tid; e < TS * TS; e += NT) {
    const int r = e % TS, c = e / TS;
    if (r < rn && c < w && r0 + r >= t0 + c + side) ps[(t0 + c) * nrs + r0 + r] = tile[r][c];
  }
  __syncthreads();
}

// Row i of the w columns at c (column k at c + k * nrs) solved in place with the factored
// diagonal block D, in blocks of 8 columns: x L^H = b (KIND 0, Cholesky, dinv the inverse
// diagonal), x U = b (1), or x L^T = b with a unit diagonal (2).
template <class T, int KIND>
__device__ void trsm_row(T* c, u64 nrs, u64 i, int w, const T (*D)[TS + 1],
    const typename real_of<T>::type* dinv) {
  const T zero = mk<T>(0, 0);
  for (int jb = 0; jb < w; jb += 8) {
    T x[8];
#pragma unroll
    for (int a = 0; a < 8; a++) x[a] = jb + a < w ? c[(jb + a) * nrs + i] : zero;
    for (int k = 0; k < jb; k++) {
      const T xk = c[k * nrs + i];
#pragma unroll
      for (int a = 0; a < 8; a++) {
        const int j = jb + a;
        x[a] = x[a] - xk * (KIND == 0 ? conjv(D[j][k]) : KIND == 1 ? D[k][j] : D[j][k]);
      }
    }
#pragma unroll
    for (int a = 0; a < 8; a++) {
      const int j = jb + a;
#pragma unroll
      for (int b = 0; b < a; b++) {
        const int k = jb + b;
        x[a] = x[a] - x[b] * (KIND == 0 ? conjv(D[j][k]) : KIND == 1 ? D[k][j] : D[j][k]);
      }
      if (KIND == 0) x[a] = x[a] * mk<T>(dinv[j], 0);
      if (KIND == 1) x[a] = x[a] / D[j][j];
    }
#pragma unroll
    for (int a = 0; a < 8; a++) if (jb + a < w) c[(jb + a) * nrs + i] = x[a];
  }
}

// Rows below piece p (from t1 of nrs) that a factor kernel takes in mode 0 (all), 1 (none),
// or 2 (chunk `chunk` of NT rows).
#define BELOW(i, t1, nrs, mode, chunk) \
  for (u64 i = (t1) + (mode == 2 ? (u64)(chunk) * NT : 0) + threadIdx.x; \
       i < (mode == 1 ? 0 : mode == 2 ? min((u64)(nrs), (t1) + ((u64)(chunk) + 1) * NT) : (nrs)); \
       i += NT)

// Factors piece p: its diagonal block, then the rows below it, x L^H = b. Mode 2 takes the
// factored block from the panel.
template <class T>
__device__ void fac_piece(u64 p, u32 chunk, int mode, const u64* sn, const u32* pieces, T* val,
    u64* info) {
  typedef typename real_of<T>::type R;
  __shared__ T D[TS][TS + 1];
  __shared__ R dinv[TS];
  const int tid = threadIdx.x;
  const u64 s = pieces[3 * p], t0 = pieces[3 * p + 1], t1 = pieces[3 * p + 2];
  const u64 bs = sn[5 * s], nrs = sn[5 * s + 2];
  T* ps = val + sn[5 * s + 3];
  const int w = (int)(t1 - t0);
  for (int e = tid; e < TS * TS; e += NT) {
    const int r = e % TS, c = e / TS;
    if (r < w && c <= r) D[r][c] = ps[(t0 + c) * nrs + t0 + r];
  }
  __syncthreads();
  if (mode == 2 && tid < w) dinv[tid] = (R)1 / re_of(D[tid][tid]);
  if (mode != 2 && tid < TS) {
    for (int j = 0; j < w; j++) {
      if (tid == j) {
        R d = re_of(D[j][j]);
        if (!(d > 0)) { atomicMin(info, bs + t0 + j); d = 1; }
        d = sqrt(d);
        D[j][j] = mk<T>(d, 0);
        dinv[j] = (R)1 / d;
      }
      __syncwarp();
      if (tid > j && tid < w) D[tid][j] = D[tid][j] * mk<T>(dinv[j], 0);
      __syncwarp();
      if (tid > j && tid < w) {
        const T l = D[tid][j];
        for (int k = j + 1; k <= tid; k++) D[tid][k] = D[tid][k] - l * conjv(D[k][j]);
      }
      __syncwarp();
    }
  }
  __syncthreads();
  for (int e = tid; e < TS * TS && mode != 2; e += NT) {
    const int r = e % TS, c = e / TS;
    if (r < w && c <= r) ps[(t0 + c) * nrs + t0 + r] = D[r][c];
  }
  __syncthreads();
  BELOW(i, t1, nrs, mode, chunk) trsm_row<T, 0>(ps + t0 * nrs, nrs, i, w, D, dinv);
  __syncthreads();
}

__device__ __forceinline__ float shf(float v, int s) { return __shfl_sync(0xffffffffu, v, s); }
__device__ __forceinline__ double shf(double v, int s) { return __shfl_sync(0xffffffffu, v, s); }
template <class R> __device__ __forceinline__ cx<R> shf(cx<R> v, int s) {
  v.re = shf(v.re, s); v.im = shf(v.im, s); return v;
}
__device__ __forceinline__ float shd(float v, int s) { return __shfl_down_sync(0xffffffffu, v, s); }
__device__ __forceinline__ double shd(double v, int s) { return __shfl_down_sync(0xffffffffu, v, s); }
template <class R> __device__ __forceinline__ cx<R> shd(cx<R> v, int s) {
  v.re = shd(v.re, s); v.im = shd(v.im, s); return v;
}
// The sum of a warp's values, in lane 0, in a fixed order.
template <class T> __device__ __forceinline__ T wsum(T v) {
  for (int o = 16; o > 0; o >>= 1) v = v + shd(v, o);
  return v;
}

// Row j of L outside its diagonal block, by pairs (u, i): row i of supernode u's panel, whose
// columns are u's, copied to f[off..off + w_u]. A warp per pair.
template <class T>
__device__ void copy_rows(const u32* pu, const u64* off, u64 npairs, const u64* sn, const T* val,
    T* f) {
  const u64 lane = threadIdx.x % 32;
  for (u64 q = (blockIdx.x * (u64)blockDim.x + threadIdx.x) / 32; q < npairs;
       q += (u64)gridDim.x * blockDim.x / 32) {
    const u64 u = pu[2 * q], i = pu[2 * q + 1], w = sn[5 * u + 1], m = sn[5 * u + 2];
    const T* src = val + sn[5 * u + 3] + i;
    for (u64 k = lane; k < w; k += 32) f[off[q] + k] = src[k * m];
  }
}

// Forward, other supernodes: z[j] -= L[j, :] z for the columns j listed, a warp each.
template <class T>
__device__ void fwd_rows(const u32* cols, u64 n, const u64* fptr, const u32* pu, const u64* off,
    const u64* sn, const T* f, T* z) {
  const u64 lane = threadIdx.x % 32;
  for (u64 c = (blockIdx.x * (u64)blockDim.x + threadIdx.x) / 32; c < n;
       c += (u64)gridDim.x * blockDim.x / 32) {
    const u64 j = cols[c];
    T acc = mk<T>(0, 0);
    for (u64 q = fptr[j]; q < fptr[j + 1]; q++) {
      const u64 u = pu[2 * q], b = sn[5 * u], w = sn[5 * u + 1];
      const T* row = f + off[q];
      for (u64 k = lane; k < w; k += 32) acc = acc + row[k] * z[b + k];
    }
    acc = wsum(acc);
    if (lane == 0) z[j] = z[j] - acc;
  }
}

// Backward, other supernodes: z[j] -= sum_i conj(L[i, j]) z[i] over the rows i below the
// diagonal block of column j's supernode, a warp per column listed.
template <class T>
__device__ void bwd_cols(const u32* cols, u64 n, const u32* owner, const u64* sn,
    const idx* rows, const T* val, T* z, int lu) {
  const u64 lane = threadIdx.x % 32;
  for (u64 c = (blockIdx.x * (u64)blockDim.x + threadIdx.x) / 32; c < n;
       c += (u64)gridDim.x * blockDim.x / 32) {
    const u64 j = cols[c], s = owner[j];
    const u64* q = sn + 5 * s;
    const u64 w = q[1], m = q[2];
    const T* col = val + q[3] + (j - q[0]) * m;
    const idx* below = rows + q[4];
    T acc = mk<T>(0, 0);
    for (u64 i = w + lane; i < m; i += 32) acc = acc + (lu ? col[i] : conjv(col[i])) * z[below[i - w]];
    acc = wsum(acc);
    if (lane == 0) z[j] = z[j] - acc;
  }
}

// A pivot of magnitude below tau, moved to tau (static pivoting), counted in info[1].
template <class T>
__device__ __forceinline__ T perturb(T d, double tau, u64* info) {
  typedef typename real_of<T>::type R;
  const R a = absv(d);
  if (a >= (R)tau) return d;
  atomicAdd(info + 1, 1ull);
  return a == 0 ? mk<T>((R)tau, 0) : d * mk<T>((R)tau / a, 0);
}

// Factors piece p of an LU: its diagonal block D = L U (unit L; D's lower part on the L side,
// its strict upper part on the U^T side), then the rows below it on both sides.
template <class T>
__device__ void fac_piece_lu(u64 p, u32 chunk, int mode, const u64* sn, const u32* pieces,
    T* val, u64 ut, double tau, u64* info) {
  __shared__ T D[TS][TS + 1];
  const int tid = threadIdx.x;
  const u64 s = pieces[3 * p], t0 = pieces[3 * p + 1], t1 = pieces[3 * p + 2];
  const u64 nrs = sn[5 * s + 2];
  T* pl = val + sn[5 * s + 3];
  T* pu = pl + ut;
  const int w = (int)(t1 - t0);
  for (int e = tid; e < TS * TS; e += NT) {
    const int r = e % TS, c = e / TS;
    if (r < w && c < w) D[r][c] = r >= c ? pl[(t0 + c) * nrs + t0 + r] : pu[(t0 + r) * nrs + t0 + c];
  }
  __syncthreads();
  if (mode != 2 && tid < TS) {
    for (int j = 0; j < w; j++) {
      if (tid == j) D[j][j] = perturb(D[j][j], tau, info);
      __syncwarp();
      if (tid > j && tid < w) {
        const T l = D[tid][j] / D[j][j];
        D[tid][j] = l;
        for (int k = j + 1; k < w; k++) D[tid][k] = D[tid][k] - l * D[j][k];
      }
      __syncwarp();
    }
  }
  __syncthreads();
  for (int e = tid; e < TS * TS && mode != 2; e += NT) {
    const int r = e % TS, c = e / TS;
    if (r < w && c < w) {
      if (r >= c) pl[(t0 + c) * nrs + t0 + r] = D[r][c];
      if (r <= c) pu[(t0 + r) * nrs + t0 + c] = D[r][c];
    }
  }
  // L rows below: x U = b. U^T rows below: y L^T = b, unit diagonal.
  BELOW(i, t1, nrs, mode, chunk) {
    trsm_row<T, 1>(pl + t0 * nrs, nrs, i, w, D, nullptr);
    trsm_row<T, 2>(pu + t0 * nrs, nrs, i, w, D, nullptr);
  }
  __syncthreads();
}

// Supernode s's diagonal block D: z_s = D^-1 z_s (forward) or D^-H z_s, in blocks of 32
// columns, each solved by one warp from shared memory.
template <class T, bool BACK>
__device__ void diag_solve(u64 s, const u64* sn, const T* val, T* z, int lu) {
  typedef typename real_of<T>::type R;
  __shared__ T dt[TS][TS + 1];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const u64* q = sn + 5 * s;
  const u64 b = q[0], w = q[1], m = q[2];
  const T* d = val + q[3];
  T* zs = z + b;
  for (u64 t = 0; t < w; t += TS) {
    const u64 jb = BACK ? (w - 1) / TS * TS - t : t;
    const int nb = (int)min((u64)TS, w - jb);
    for (int e = tid; e < TS * TS; e += NT) {
      const int r = e % TS, c = e / TS;
      if (r < nb && c <= r) dt[r][c] = d[(jb + c) * m + jb + r];
    }
    if (BACK) {
      // Rows of the block take the solved part below it.
      for (int k = warp; k < nb; k += NT / 32) {
        const T* col = d + (jb + k) * m;
        T acc = mk<T>(0, 0);
        for (u64 i = jb + nb + lane; i < w; i += 32) acc = acc + (lu ? col[i] : conjv(col[i])) * zs[i];
        acc = wsum(acc);
        if (lane == 0) zs[jb + k] = zs[jb + k] - acc;
      }
    }
    __syncthreads();
    if (warp == 0) {
      T v = lane < nb ? zs[jb + lane] : mk<T>(0, 0);
      if (!BACK) {
        for (int j = 0; j < nb; j++) {
          if (lane == j && !lu) v = v * mk<T>((R)1 / re_of(dt[j][j]), 0);
          const T x = shf(v, j);
          if (lane > j && lane < nb) v = v - dt[lane][j] * x;
        }
      } else {
        for (int j = nb - 1; j >= 0; j--) {
          if (lane == j) v = lu ? v / dt[j][j] : v * mk<T>((R)1 / re_of(dt[j][j]), 0);
          const T x = shf(v, j);
          if (lane < j) v = v - (lu ? dt[j][lane] : conjv(dt[j][lane])) * x;
        }
      }
      if (lane < nb) zs[jb + lane] = v;
    }
    __syncthreads();
    if (!BACK) {
      // Rows below the block take its part.
      for (u64 i = jb + nb + tid; i < w; i += NT) {
        T acc = mk<T>(0, 0);
        for (int k = 0; k < nb; k++) acc = acc + d[(jb + k) * m + i] * zs[jb + k];
        zs[i] = zs[i] - acc;
      }
      __syncthreads();
    }
  }
}

// The sum of a warp's values, in every lane, in a fixed order.
template <class T> __device__ __forceinline__ T wall(T v) {
  for (int o = 16; o > 0; o >>= 1) v = v + shf(v, (threadIdx.x % 32) ^ o);
  return v;
}

// As diag_solve, one warp for a supernode of at most 32 columns.
template <class T, bool BACK>
__device__ void diag_warp(u64 s, const u64* sn, const T* val, T* z, int lu) {
  typedef typename real_of<T>::type R;
  const int lane = threadIdx.x % 32;
  const u64* q = sn + 5 * s;
  const int w = (int)q[1];
  const u64 m = q[2];
  const T* d = val + q[3];
  T* zs = z + q[0];
  const T zero = mk<T>(0, 0);
  T v = lane < w ? zs[lane] : zero;
  if (!BACK) {
    T c = lane < w ? d[lane] : zero;
    for (int j = 0; j < w; j++) {
      const T next = (j + 1 < w && lane < w) ? d[(j + 1) * m + lane] : zero;
      if (lane == j && !lu) v = v * mk<T>((R)1 / re_of(c), 0);
      const T x = shf(v, j);
      if (lane > j && lane < w) v = v - c * x;
      c = next;
    }
  } else {
    T c = lane < w ? d[(w - 1) * m + lane] : zero;
    for (int j = w - 1; j >= 0; j--) {
      const T next = (j > 0 && lane < w) ? d[(j - 1) * m + lane] : zero;
      // x_j = (v_j - sum_{i > j} conj(L[i][j]) x_i) / L[j][j], column j in c.
      const T acc = wall(lane > j && lane < w ? (lu ? c : conjv(c)) * v : zero);
      if (lane == j) v = lu ? (v - acc) / c : (v - acc) * mk<T>((R)1 / re_of(c), 0);
      c = next;
    }
  }
  if (lane < w) zs[lane] = v;
}

// Factors piece p of at most 8 columns of an LU with one warp, right-looking in the panels.
template <class T>
__device__ void fac_warp_lu(u64 p, const u64* sn, const u32* pieces, T* val, u64 ut,
    double tau, u64* info) {
  const int lane = threadIdx.x % 32;
  const u64 s = pieces[3 * p], t0 = pieces[3 * p + 1], t1 = pieces[3 * p + 2];
  const u64 nrs = sn[5 * s + 2];
  T* pl = val + sn[5 * s + 3];
  T* pu = pl + ut;
  for (u64 j = t0; j < t1; j++) {
    T* lj = pl + j * nrs;
    T* uj = pu + j * nrs;
    if (lane == 0) {
      const T d = perturb(lj[j], tau, info);
      lj[j] = d;
      uj[j] = d;
    }
    __syncwarp();
    const T d = lj[j];
    for (u64 i = j + 1 + lane; i < nrs; i += 32) lj[i] = lj[i] / d;
    __syncwarp();
    for (u64 k = j + 1; k < t1; k++) {
      // Column k of L takes l_ij u_jk; row k of U (column k of U^T) takes l_kj u_ji.
      T* lk = pl + k * nrs;
      T* uk = pu + k * nrs;
      const T ujk = uj[k], lkj = lj[k];
      for (u64 i = k + lane; i < nrs; i += 32) lk[i] = lk[i] - lj[i] * ujk;
      for (u64 i = k + 1 + lane; i < nrs; i += 32) uk[i] = uk[i] - uj[i] * lkj;
    }
    __syncwarp();
  }
}

// Factors piece p of at most 8 columns with one warp, right-looking in the panel.
template <class T>
__device__ void fac_warp(u64 p, const u64* sn, const u32* pieces, T* val, u64* info) {
  typedef typename real_of<T>::type R;
  const int lane = threadIdx.x % 32;
  const u64 s = pieces[3 * p], t0 = pieces[3 * p + 1], t1 = pieces[3 * p + 2];
  const u64 bs = sn[5 * s], nrs = sn[5 * s + 2];
  T* ps = val + sn[5 * s + 3];
  for (u64 j = t0; j < t1; j++) {
    T* cj = ps + j * nrs;
    R d = 0;
    if (lane == 0) {
      d = re_of(cj[j]);
      if (!(d > 0)) { atomicMin(info, bs + j); d = 1; }
      d = sqrt(d);
      cj[j] = mk<T>(d, 0);
    }
    const T di = mk<T>((R)1 / shf(d, 0), 0);
    for (u64 i = j + 1 + lane; i < nrs; i += 32) cj[i] = cj[i] * di;
    __syncwarp();
    for (u64 k = j + 1; k < t1; k++) {
      T* ck = ps + k * nrs;
      const T l = conjv(cj[k]);
      for (u64 i = k + lane; i < nrs; i += 32) ck[i] = ck[i] - cj[i] * l;
    }
    __syncwarp();
  }
}

// A warp per unit of a list, for units 0..n.
#define WARPS(q, n) \
  for (u64 q = (blockIdx.x * (u64)blockDim.x + threadIdx.x) / 32; q < n; \
       q += (u64)gridDim.x * blockDim.x / 32)

#define CHOL(S, T) \
extern "C" __global__ void chu_##S(const u32* items, u64 n, const u64* sn, const idx* rows, \
    const u32* pieces, const u32* contrib, T* val, u64 ut, int lu, u64* info) { \
  for (u64 b = blockIdx.x; b < n; b += gridDim.x) \
    upd_tile<T>(items + 4 * b, sn, rows, pieces, contrib, val, ut, lu, info); } \
extern "C" __global__ void chf_##S(const u32* order, u64 n, const u64* sn, const u32* pieces, \
    T* val, u64 ut, int lu, double tau, u64* info, int mode) { \
  for (u64 b = blockIdx.x; b < n; b += gridDim.x) { \
    if (lu) fac_piece_lu<T>(order[2 * b], order[2 * b + 1], mode, sn, pieces, val, ut, tau, info); \
    else fac_piece<T>(order[2 * b], order[2 * b + 1], mode, sn, pieces, val, info); } } \
extern "C" __global__ void cha_##S(const T* a, u64 n, u64* out) { \
  __shared__ double sh[1][NT]; \
  double m = 0; LOOP(e, n) m = fmax(m, (double)absv(a[e])); \
  sh[0][threadIdx.x] = m; \
  TREE(sh, 1, fmax) \
  if (threadIdx.x == 0 && sh[0][0] > 0) atomicMax(out, (u64)__double_as_longlong(sh[0][0])); } \
extern "C" __global__ void chs_##S(const u64* map, const T* a, u64 nnz, T* val) { \
  LOOP(e, nnz) { u64 m = map[e]; \
    if (m != ~0ull) { T v = a[e]; val[m & ~(1ull << 63)] = (m >> 63) ? conjv(v) : v; } } } \
extern "C" __global__ void chz_##S(T* v, u64 n) { LOOP(i, n) v[i] = mk<T>(0, 0); } \
extern "C" __global__ void chr_##S(const u32* pu, const u64* off, u64 npairs, const u64* sn, \
    const T* val, T* f) { copy_rows<T>(pu, off, npairs, sn, val, f); } \
extern "C" __global__ void sfr_##S(const u32* cols, u64 n, const u64* fptr, const u32* pu, \
    const u64* off, const u64* sn, const T* f, T* z) { fwd_rows<T>(cols, n, fptr, pu, off, sn, f, z); } \
extern "C" __global__ void sbc_##S(const u32* cols, u64 n, const u32* owner, const u64* sn, \
    const idx* rows, const T* val, T* z, int lu) { bwd_cols<T>(cols, n, owner, sn, rows, val, z, lu); } \
extern "C" __global__ void sfd_##S(const u32* sns, u64 n, const u64* sn, const T* val, T* z, int lu) { \
  for (u64 b = blockIdx.x; b < n; b += gridDim.x) diag_solve<T, false>(sns[b], sn, val, z, lu); } \
extern "C" __global__ void sbd_##S(const u32* sns, u64 n, const u64* sn, const T* val, T* z, int lu) { \
  for (u64 b = blockIdx.x; b < n; b += gridDim.x) diag_solve<T, true>(sns[b], sn, val, z, lu); } \
extern "C" __global__ void sfw_##S(const u32* sns, u64 n, const u64* sn, const T* val, T* z, int lu) { \
  WARPS(q, n) diag_warp<T, false>(sns[q], sn, val, z, lu); } \
extern "C" __global__ void sbw_##S(const u32* sns, u64 n, const u64* sn, const T* val, T* z, int lu) { \
  WARPS(q, n) diag_warp<T, true>(sns[q], sn, val, z, lu); } \
extern "C" __global__ void chw_##S(const u32* order, u64 n, const u64* sn, const u32* pieces, \
    T* val, u64 ut, int lu, double tau, u64* info, int mode) { WARPS(q, n) { \
    if (lu) fac_warp_lu<T>(order[2 * q], sn, pieces, val, ut, tau, info); \
    else fac_warp<T>(order[2 * q], sn, pieces, val, info); } } \
extern "C" __global__ void chp_##S(const T* x, const idx* p, u64 n, T* y) { LOOP(i, n) y[i] = x[p[i]]; }
CHOL(s, float)
CHOL(d, double)
CHOL(c, cx<float>)
CHOL(z, cx<double>)
"#;

fn source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let index = if size_of::<LocalIndex>() == 4 {
            "int"
        } else {
            "long long"
        };
        format!("{HEADER}typedef {index} idx;\n#define STRUCTURE {STRUCTURE}ull\n{KERNELS}")
    })
}

/// The host's part: the order, the supernodes and their pieces, the work of each step, where
/// the matrix's entries go, and the levels and rows of the solves.
struct Plan {
    fwd: Vec<usize>,
    // Five entries per supernode, as the kernels' `sn`.
    sn: Vec<u64>,
    rows: Vec<LocalIndex>,
    // Supernode, first column, and end of each piece.
    pieces: Vec<u32>,
    // Supernode, columns k0..k1, and first panel row of each contribution.
    contrib: Vec<u32>,
    // Piece, first row, and contributions of each tile, by steps.
    items: Vec<u32>,
    // The pieces factored and the chunks of their rows, by steps: those a warp factors, those
    // a block factors, the diagonal blocks of the rest, then chunks of their rows.
    order: Vec<u32>,
    // Where the tiles and pieces of each step start, and where the last ends.
    steps: Vec<usize>,
    // Where each of the four kinds of each step starts.
    order_ptr: Vec<usize>,
    // The panel position of each entry of the matrix, the top bit to conjugate, or u64::MAX.
    map: Vec<u64>,
    len_val: usize,
    // The supernodes and the columns of each level of the tree, from the leaves, and where each
    // level starts in both; supernodes that a warp solves with come first in a level.
    level_sn: Vec<u32>,
    level_cols: Vec<u32>,
    sn_ptr: Vec<usize>,
    col_ptr: Vec<usize>,
    // The supernode of each column.
    owner: Vec<u32>,
    // Row j of L outside its diagonal block: pairs fptr[j]..fptr[j + 1] of (supernode, panel
    // row), whose values start at foff.
    fptr: Vec<u64>,
    fpairs: Vec<u32>,
    foff: Vec<u64>,
    // Their entries, and those of L.
    off_block: usize,
    nnz: usize,
}

fn faer_error(e: faer::sparse::FaerError) -> oxpetsc_core::Error {
    oxpetsc_core::Error::new(
        oxpetsc_core::ErrorKind::OutOfRange,
        format!("the symbolic factorization failed: {e:?}"),
    )
}

/// Counts into offsets in place: `ptr[i + 1]` held the count of `i`.
fn offsets(ptr: &mut [usize]) {
    for i in 1..ptr.len() {
        ptr[i] += ptr[i - 1];
    }
}

/// Stable sort of `(step, value)` pairs by step, values flattened.
fn by_step<const K: usize>(nsteps: usize, list: &[(usize, [u32; K])]) -> (Vec<usize>, Vec<u32>) {
    let mut ptr = vec![0; nsteps + 1];
    for &(s, _) in list {
        ptr[s + 1] += 1;
    }
    offsets(&mut ptr);
    let mut next = ptr.clone();
    let mut out = vec![0; K * list.len()];
    for &(s, v) in list {
        out[K * next[s]..][..K].copy_from_slice(&v);
        next[s] += 1;
    }
    (ptr, out)
}

impl Plan {
    #[track_caller]
    fn new(n: usize, rowptr: &[usize], cols: &[usize], threads: usize, lu: bool) -> Result<Plan> {
        let fwd = crate::order::nested_dissection_with(n, rowptr, cols, threads);
        let mut inv = vec![0; n];
        for (new, &old) in fwd.iter().enumerate() {
            inv[old] = new;
        }
        // LU: the symbolic factor of A + A^T, whose transpose holds U.
        let (sym_ptr, sym_cols);
        let (rp, cs) = if lu {
            let (ptr, adj) = crate::order::symmetric_graph(n, rowptr, cols, threads);
            let mut c = Vec::with_capacity(adj.len() + n);
            let mut p = Vec::with_capacity(n + 1);
            p.push(0);
            for i in 0..n {
                let row = &adj[ptr[i]..ptr[i + 1]];
                let at = row.partition_point(|&j| (j as usize) < i);
                c.extend(row[..at].iter().map(|&j| j as usize));
                c.push(i);
                c.extend(row[at..].iter().map(|&j| j as usize));
                p.push(c.len());
            }
            (sym_ptr, sym_cols) = (p, c);
            (&sym_ptr[..], &sym_cols[..])
        } else {
            (rowptr, cols)
        };
        let pattern = SymbolicSparseColMatRef::new_checked(n, n, rp, None, cs);
        let params = cholesky::CholeskySymbolicParams {
            supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SUPERNODAL,
            ..Default::default()
        };
        let ordering =
            cholesky::SymmetricOrdering::Custom(faer::perm::PermRef::new_checked(&fwd, &inv, n));
        let symbolic =
            cholesky::factorize_symbolic_cholesky(pattern, Side::Lower, ordering, params)
                .map_err(faer_error)?;
        let cholesky::SymbolicCholeskyRaw::Supernodal(sym) = symbolic.raw() else {
            bail!(
                Library,
                "faer made simplicial factors where supernodal were asked"
            )
        };
        let (begin, end, rowp) = (
            sym.supernode_begin(),
            sym.supernode_end(),
            sym.col_ptr_for_row_idx(),
        );
        let ns = sym.n_supernodes();
        let mut rows: Vec<usize> = sym.row_idx().to_vec();
        for k in 0..ns {
            let r = &mut rows[rowp[k]..rowp[k + 1]];
            if !r.is_sorted() {
                r.sort_unstable();
            }
        }
        let width = |k: usize| end[k] - begin[k];
        let nrows = |k: usize| width(k) + rowp[k + 1] - rowp[k];

        // Supernodes, our panels, and pieces.
        let mut sn = Vec::with_capacity(5 * ns);
        let mut valp = Vec::with_capacity(ns + 1);
        valp.push(0);
        let mut pieces = Vec::new();
        let mut first_piece = Vec::with_capacity(ns + 1);
        let mut piece_of = vec![0_u32; n];
        for k in 0..ns {
            let (b, w, m) = (begin[k], width(k), nrows(k));
            sn.extend([b, w, m, valp[k], rowp[k]].map(|v| v as u64));
            valp.push(valp[k] + w * m);
            first_piece.push(pieces.len() / 3);
            for t0 in (0..w).step_by(TS) {
                let t1 = (t0 + TS).min(w);
                piece_of[b + t0..b + t1].fill((pieces.len() / 3) as u32);
                pieces.extend([k, t0, t1].map(|v| v as u32));
            }
        }
        first_piece.push(pieces.len() / 3);
        let npieces = pieces.len() / 3;
        let owner = |col: usize| pieces[3 * piece_of[col] as usize] as usize;

        // The step of each supernode's first piece: after its children's last.
        let mut start = vec![0_usize; ns];
        let mut nsteps = 0;
        for k in 0..ns {
            let finish = start[k] + first_piece[k + 1] - first_piece[k];
            nsteps = nsteps.max(finish);
            if rowp[k + 1] > rowp[k] {
                let parent = owner(rows[rowp[k]]);
                start[parent] = start[parent].max(finish);
            }
        }

        // The descendants of each piece: supernodes with rows among its columns.
        let mut dptr = vec![0_usize; npieces + 1];
        for u in 0..ns {
            let mut last = u32::MAX;
            for &r in &rows[rowp[u]..rowp[u + 1]] {
                if piece_of[r] != last {
                    last = piece_of[r];
                    dptr[last as usize + 1] += 1;
                }
            }
        }
        offsets(&mut dptr);
        let mut contrib = vec![0_u32; 4 * dptr[npieces]];
        let mut next = dptr.clone();
        for u in 0..ns {
            let mut last = u32::MAX;
            let w = width(u) as u32;
            for &r in &rows[rowp[u]..rowp[u + 1]] {
                if piece_of[r] != last {
                    last = piece_of[r];
                    let at = &mut next[last as usize];
                    contrib[4 * *at..][..4].copy_from_slice(&[u as u32, 0, w, w]);
                    *at += 1;
                }
            }
        }

        // Tiles and pieces of each step; an LU's tiles on the L side and on the U^T side.
        let sides = if lu { 0..2_u32 } else { 0..1 };
        let sides = sides.map(|side| side << 31);
        let mut items: Vec<(usize, [u32; 4])> = Vec::new();
        let mut order: Vec<(usize, [u32; 2])> = Vec::with_capacity(npieces);
        for k in 0..ns {
            let (m, fp, np) = (
                nrows(k),
                first_piece[k],
                first_piece[k + 1] - first_piece[k],
            );
            for t in 0..np {
                let p = fp + t;
                let (cb, ce) = (dptr[p] as u32, dptr[p + 1] as u32);
                if ce > cb {
                    for r0 in (t * TS..m).step_by(TS) {
                        for side in sides.clone() {
                            items.push((start[k], [p as u32 | side, r0 as u32, cb, ce]));
                        }
                    }
                }
                // A warp, a block, or a block for the diagonal block, then blocks of NT rows.
                let (t0, t1) = (pieces[3 * p + 1] as usize, pieces[3 * p + 2] as usize);
                let step = 4 * (start[k] + t);
                if t1 - t0 <= WARP_PIECE {
                    order.push((step, [p as u32, 0]));
                } else if m - t1 <= NT {
                    order.push((step + 1, [p as u32, 0]));
                } else {
                    order.push((step + 2, [p as u32, 0]));
                    for chunk in 0..(m - t1).div_ceil(NT) {
                        order.push((step + 3, [p as u32, chunk as u32]));
                    }
                }
            }
            for t in 1..np {
                let c = (contrib.len() / 4) as u32;
                let (k0, k1) = ((t - 1) * TS, t * TS);
                contrib.extend([k, k0, k1, k1].map(|v| v as u32));
                for t2 in t..np {
                    for r0 in (t2 * TS..m).step_by(TS) {
                        for side in sides.clone() {
                            let piece = (fp + t2) as u32 | side;
                            items.push((start[k] + t, [piece, r0 as u32, c, c + 1]));
                        }
                    }
                }
            }
        }
        let (steps, items) = by_step(nsteps, &items);
        let (order_ptr, order) = by_step(4 * nsteps, &order);

        // The panel position of an entry of the factor.
        let position = |row: usize, col: usize| -> Option<u64> {
            let k = owner(col);
            let (lc, w) = (col - begin[k], width(k));
            let ri = if row < end[k] {
                row - begin[k]
            } else {
                w + rows[rowp[k]..rowp[k + 1]].binary_search(&row).ok()?
            };
            Some((valp[k] + lc * nrows(k) + ri) as u64)
        };
        // Cholesky reads the entries that faer would: the rows are its columns, so c >= r. LU
        // reads all, those above the diagonal on the U^T side.
        let len_val = valp[ns];
        let mut map = vec![u64::MAX; cols.len()];
        for r in 0..n {
            for e in rowptr[r]..rowptr[r + 1] {
                let c = cols[e];
                if c < r && !lu {
                    continue;
                }
                let (i, j) = (inv[r], inv[c]);
                let (row, col, flag) = match (i >= j, lu) {
                    (true, _) => (i, j, 0),
                    (false, false) => (j, i, 1 << 63),
                    (false, true) => (j, i, len_val as u64),
                };
                let Some(pos) = position(row, col) else {
                    bail!(Library, "entry ({r}, {c}) is outside the symbolic factor");
                };
                map[e] = if lu { pos + flag } else { pos | flag };
            }
        }

        // The levels of the tree, from the leaves.
        let mut level = vec![0_usize; ns];
        for k in 0..ns {
            if rowp[k + 1] > rowp[k] {
                let parent = owner(rows[rowp[k]]);
                level[parent] = level[parent].max(level[k] + 1);
            }
        }
        let nlevels = level.iter().map(|&l| l + 1).max().unwrap_or(0);
        // Supernodes by level, those of at most 32 columns first.
        let key = |k: usize| 2 * level[k] + usize::from(width(k) > TS);
        let mut lptr = vec![0_usize; 2 * nlevels + 1];
        let mut cptr = vec![0_usize; nlevels + 1];
        for k in 0..ns {
            lptr[key(k) + 1] += 1;
            cptr[level[k] + 1] += width(k);
        }
        offsets(&mut lptr);
        offsets(&mut cptr);
        let (mut level_sn, mut level_cols) = (vec![0_u32; ns], vec![0_u32; n]);
        let (mut nl, mut nc) = (lptr.clone(), cptr.clone());
        for k in 0..ns {
            let l = level[k];
            level_sn[nl[key(k)]] = k as u32;
            nl[key(k)] += 1;
            for c in begin[k]..end[k] {
                level_cols[nc[l]] = c as u32;
                nc[l] += 1;
            }
        }
        let owner: Vec<u32> = (0..n).map(|c| owner(c) as u32).collect();

        // Rows of L outside the diagonal blocks, by (supernode, panel row) pairs.
        let mut fptr = vec![0_usize; n + 1];
        let mut eptr = vec![0_usize; n + 1];
        for u in 0..ns {
            for &r in &rows[rowp[u]..rowp[u + 1]] {
                fptr[r + 1] += 1;
                eptr[r + 1] += width(u);
            }
        }
        offsets(&mut fptr);
        offsets(&mut eptr);
        let off_block = eptr[n];
        let mut fpairs = vec![0_u32; 2 * fptr[n]];
        let mut foff = vec![0_u64; fptr[n]];
        let mut next = fptr[..n].to_vec();
        for u in 0..ns {
            let w = width(u);
            for (t, &r) in rows[rowp[u]..rowp[u + 1]].iter().enumerate() {
                let q = next[r];
                next[r] += 1;
                fpairs[2 * q] = u as u32;
                fpairs[2 * q + 1] = (w + t) as u32;
                foff[q] = eptr[r] as u64;
                eptr[r] += w;
            }
        }
        let nnz = off_block
            + (0..ns)
                .map(|k| width(k) * (width(k) + 1) / 2)
                .sum::<usize>();
        Ok(Plan {
            fwd,
            sn,
            rows: rows.iter().map(|&r| r as LocalIndex).collect(),
            pieces,
            contrib,
            items,
            order,
            steps,
            order_ptr,
            map,
            len_val,
            level_sn,
            level_cols,
            sn_ptr: lptr,
            col_ptr: cptr,
            owner,
            fptr: fptr.iter().map(|&p| p as u64).collect(),
            fpairs,
            foff,
            off_block,
            nnz,
        })
    }
}

/// A factorization in CUDA memory, for one pattern: Cholesky `P A P^T = L L^H`, or LU `P A P^T =
/// L U` with static pivots (no row exchanges; pivots below `sqrt(eps)` times the largest entry
/// are moved to that size).
pub(crate) struct SupernodalFactors<T> {
    cuda: Arc<Cuda>,
    pattern: u64,
    n: usize,
    lu: bool,
    // Where the U^T side starts in the panels (LU).
    ut: usize,
    // The pivots moved by the last factorization (LU).
    perturbed: u64,
    fwd: Vec<usize>,
    pre: DeviceArray<LocalIndex>,
    post: DeviceArray<LocalIndex>,
    sn: DeviceArray<u64>,
    rows: DeviceArray<LocalIndex>,
    pieces: DeviceArray<u32>,
    contrib: DeviceArray<u32>,
    items: DeviceArray<u32>,
    order: DeviceArray<u32>,
    steps: Vec<usize>,
    order_ptr: Vec<usize>,
    map: DeviceArray<u64>,
    level_sn: DeviceArray<u32>,
    level_cols: DeviceArray<u32>,
    sn_ptr: Vec<usize>,
    col_ptr: Vec<usize>,
    owner: DeviceArray<u32>,
    fptr: DeviceArray<u64>,
    fpairs: DeviceArray<u32>,
    foff: DeviceArray<u64>,
    // The rows of L outside the diagonal blocks, copied from the panels.
    frows: DeviceArray<T>,
    // The matrix's values, for a matrix on the host.
    values: DeviceArray<T>,
    panels: DeviceArray<T>,
    info: DeviceArray<u64>,
    // The permuted right-hand side, solved in place.
    work: Mutex<DeviceArray<T>>,
    flops: f64,
}

/// Launches kernel `name` for `T` (suffix `s`) with `len` threads.
///
/// # Safety
///
/// As [`launch`].
unsafe fn run(cuda: &Cuda, name: &str, s: char, len: usize, args: &[KernelArg]) -> Result<()> {
    // SAFETY: by the caller's contract.
    unsafe { launch(cuda, MODULE, source(), &format!("{name}_{s}"), len, args) }
}

/// Threads per block, as the kernels' NT.
const NT: usize = 256;

/// Pieces of at most this many columns are factored by a warp.
const WARP_PIECE: usize = 8;

impl<T: Scalar> SupernodalFactors<T> {
    /// Orders and analyzes the pattern of `src` for `kind`, ordering on `threads` host threads.
    ///
    /// # Errors
    ///
    /// `Unsupported` if `T` has no CUDA kernels, `Device` if a copy fails.
    #[track_caller]
    pub(crate) fn new(
        cuda: &Arc<Cuda>,
        kind: crate::Factorization,
        pattern: u64,
        src: &Source<'_, T>,
        threads: usize,
    ) -> Result<Self> {
        let Some(_) = suffix::<T>() else {
            bail!(Unsupported, "{} has no CUDA kernels", T::NAME);
        };
        let (n, rowptr, cols) = match src {
            Source::Host(a) => (
                a.nrows(),
                a.rowptr().to_vec(),
                a.col_indices().iter().map(|&c| c as usize).collect(),
            ),
            // SAFETY: the block holds n + 1 offsets and nnz columns in CUDA memory.
            Source::Device(b) => unsafe {
                let mut r = DeviceArray::<LocalIndex>::zeros(cuda, b.nrows + 1)?;
                let mut c = DeviceArray::<LocalIndex>::zeros(cuda, b.nnz)?;
                r.copy_in(0, b.rowptr, b.nrows + 1)?;
                c.copy_in(0, b.cols, b.nnz)?;
                let (mut rh, mut ch) = (vec![0; b.nrows + 1], vec![0; b.nnz]);
                r.copy_to_host(&mut rh)?;
                c.copy_to_host(&mut ch)?;
                (
                    b.nrows,
                    rh.iter().map(|&p| p as usize).collect::<Vec<_>>(),
                    ch.iter().map(|&p| p as usize).collect::<Vec<_>>(),
                )
            },
        };
        let lu = kind == crate::Factorization::Lu;
        let plan = Plan::new(n, &rowptr, &cols, threads, lu)?;
        let ut = if lu { plan.len_val } else { 0 };
        let mut post = vec![0 as LocalIndex; n];
        for (new, &old) in plan.fwd.iter().enumerate() {
            post[old] = new as LocalIndex;
        }
        let pre: Vec<LocalIndex> = plan.fwd.iter().map(|&i| i as LocalIndex).collect();
        let values_len = if matches!(src, Source::Host(_)) {
            cols.len()
        } else {
            0
        };
        Ok(SupernodalFactors {
            cuda: cuda.clone(),
            pattern,
            n,
            lu,
            ut,
            perturbed: 0,
            pre: DeviceArray::from_host(cuda, &pre)?,
            post: DeviceArray::from_host(cuda, &post)?,
            sn: DeviceArray::from_host(cuda, &plan.sn)?,
            rows: DeviceArray::from_host(cuda, &plan.rows)?,
            pieces: DeviceArray::from_host(cuda, &plan.pieces)?,
            contrib: DeviceArray::from_host(cuda, &plan.contrib)?,
            items: DeviceArray::from_host(cuda, &plan.items)?,
            order: DeviceArray::from_host(cuda, &plan.order)?,
            steps: plan.steps,
            order_ptr: plan.order_ptr,
            map: DeviceArray::from_host(cuda, &plan.map)?,
            level_sn: DeviceArray::from_host(cuda, &plan.level_sn)?,
            level_cols: DeviceArray::from_host(cuda, &plan.level_cols)?,
            sn_ptr: plan.sn_ptr,
            col_ptr: plan.col_ptr,
            owner: DeviceArray::from_host(cuda, &plan.owner)?,
            fptr: DeviceArray::from_host(cuda, &plan.fptr)?,
            fpairs: DeviceArray::from_host(cuda, &plan.fpairs)?,
            frows: DeviceArray::zeros(cuda, plan.off_block)?,
            foff: DeviceArray::from_host(cuda, &plan.foff)?,
            values: DeviceArray::zeros(cuda, values_len)?,
            panels: DeviceArray::zeros(cuda, plan.len_val + ut)?,
            info: DeviceArray::zeros(cuda, 2)?,
            work: Mutex::new(DeviceArray::zeros(cuda, n)?),
            fwd: plan.fwd,
            flops: 4.0 * plan.nnz as f64,
        })
    }

    /// The pattern analyzed.
    pub(crate) fn pattern(&self) -> u64 {
        self.pattern
    }

    /// Flops of one solve.
    pub(crate) fn flops(&self) -> f64 {
        self.flops
    }

    /// The pivots that the last factorization moved (LU).
    #[allow(dead_code)]
    pub(crate) fn perturbed(&self) -> u64 {
        self.perturbed
    }

    /// Factors the values of `src`, which has the analyzed pattern.
    ///
    /// # Errors
    ///
    /// `ZeroPivot` if a Cholesky factorization's matrix is not positive definite, `Device` if a
    /// copy or kernel fails.
    #[track_caller]
    pub(crate) fn factor(&mut self, src: &Source<'_, T>) -> Result<()> {
        let s = suffix::<T>().expect("checked when analyzed");
        let a = match src {
            Source::Host(a) => {
                self.values.copy_from_host(a.values())?;
                self.values.ptr()
            }
            Source::Device(b) => b.values,
        };
        let (cuda, panels, len) = (&*self.cuda, self.panels.ptr(), self.panels.len());
        // Static pivots: sqrt(eps) times the largest entry.
        let mut tau = 0.0_f64;
        if self.lu {
            self.info.copy_from_host(&[0, 0])?;
            // SAFETY: cha_S reads the matrix's nnz values and writes info[0].
            unsafe {
                run(
                    cuda,
                    "cha",
                    s,
                    self.map.len(),
                    &[
                        KernelArg::U64(a),
                        KernelArg::U64(self.map.len() as u64),
                        KernelArg::U64(self.info.ptr()),
                    ],
                )?;
            }
            let mut amax = [0_u64; 2];
            self.info.copy_to_host(&mut amax)?;
            let eps = <T::Real as RealScalar>::EPSILON.to_f64();
            tau = eps.sqrt() * f64::from_bits(amax[0]);
        }
        self.info.copy_from_host(&[u64::MAX, 0])?;
        let (ut, lu) = (
            KernelArg::U64(self.ut as u64),
            KernelArg::I32(i32::from(self.lu)),
        );
        // SAFETY: each kernel reads the plan's arrays, the matrix's values, and the panels
        // within their lengths, and writes the panels, the rows copied, and info.
        unsafe {
            run(
                cuda,
                "chz",
                s,
                len,
                &[KernelArg::U64(panels), KernelArg::U64(len as u64)],
            )?;
            run(
                cuda,
                "chs",
                s,
                self.map.len(),
                &[
                    KernelArg::U64(self.map.ptr()),
                    KernelArg::U64(a),
                    KernelArg::U64(self.map.len() as u64),
                    KernelArg::U64(panels),
                ],
            )?;
            for step in 0..self.steps.len() - 1 {
                let (i0, i1) = (self.steps[step], self.steps[step + 1]);
                if i1 > i0 {
                    run(
                        cuda,
                        "chu",
                        s,
                        (i1 - i0) * NT,
                        &[
                            KernelArg::U64(self.items.ptr() + 16 * i0 as u64),
                            KernelArg::U64((i1 - i0) as u64),
                            KernelArg::U64(self.sn.ptr()),
                            KernelArg::U64(self.rows.ptr()),
                            KernelArg::U64(self.pieces.ptr()),
                            KernelArg::U64(self.contrib.ptr()),
                            KernelArg::U64(panels),
                            ut,
                            lu,
                            KernelArg::U64(self.info.ptr()),
                        ],
                    )?;
                }
                let o = &self.order_ptr[4 * step..4 * step + 5];
                for (mode, name, per) in [
                    (0, "chw", 32),
                    (0, "chf", NT),
                    (1, "chf", NT),
                    (2, "chf", NT),
                ] {
                    let k = if name == "chw" { 0 } else { mode as usize + 1 };
                    let (o0, o1) = (o[k], o[k + 1]);
                    if o1 == o0 {
                        continue;
                    }
                    run(
                        cuda,
                        name,
                        s,
                        (o1 - o0) * per,
                        &[
                            KernelArg::U64(self.order.ptr() + 8 * o0 as u64),
                            KernelArg::U64((o1 - o0) as u64),
                            KernelArg::U64(self.sn.ptr()),
                            KernelArg::U64(self.pieces.ptr()),
                            KernelArg::U64(panels),
                            ut,
                            lu,
                            KernelArg::F64(tau),
                            KernelArg::U64(self.info.ptr()),
                            KernelArg::I32(mode),
                        ],
                    )?;
                }
            }
            let npairs = self.foff.len();
            run(
                cuda,
                "chr",
                s,
                npairs * 32,
                &[
                    KernelArg::U64(self.fpairs.ptr()),
                    KernelArg::U64(self.foff.ptr()),
                    KernelArg::U64(npairs as u64),
                    KernelArg::U64(self.sn.ptr()),
                    KernelArg::U64(panels),
                    KernelArg::U64(self.frows.ptr()),
                ],
            )?;
        }
        let mut info = [0_u64; 2];
        self.info.copy_to_host(&mut info)?;
        self.perturbed = info[1];
        if info[0] == STRUCTURE {
            bail!(Library, "the symbolic factor misses an update");
        }
        if info[0] != u64::MAX {
            let row = self.fwd[info[0] as usize];
            bail!(
                ZeroPivot,
                "the matrix is not positive definite (pivot of row {row}); use pc_type lu"
            );
        }
        Ok(())
    }

    /// `y = A^-1 x` for `x` and `y` of `n` entries in CUDA memory.
    ///
    /// # Safety
    ///
    /// `x` and `y` must address `n` entries of `T` in live memory of this device.
    pub(crate) unsafe fn apply(&self, x: u64, y: u64) -> Result<()> {
        let s = suffix::<T>().expect("checked when analyzed");
        let work = self.work.lock().unwrap_or_else(|e| e.into_inner());
        let (cuda, z, n, val) = (&*self.cuda, work.ptr(), self.n, self.panels.ptr());
        let (sn, cols, sns) = (self.sn.ptr(), self.level_cols.ptr(), self.level_sn.ptr());
        // The backward solve reads U^T for an LU, L for Cholesky.
        let back_val = val + (self.ut * size_of::<T>()) as u64;
        let lu = KernelArg::I32(i32::from(self.lu));
        // SAFETY: the permutations read x and z at indices below n and write the n entries of z
        // and y; the solves read the plan's arrays, the panels, and the rows copied, within
        // their lengths, and write z.
        unsafe {
            let permute = |from: u64, p: u64, to: u64| {
                run(
                    cuda,
                    "chp",
                    s,
                    n,
                    &[
                        KernelArg::U64(from),
                        KernelArg::U64(p),
                        KernelArg::U64(n as u64),
                        KernelArg::U64(to),
                    ],
                )
            };
            permute(x, self.pre.ptr(), z)?;
            let nlevels = self.col_ptr.len() - 1;
            let cols_of = |l: usize, name: &str, args: &[KernelArg]| {
                let (c0, c1) = (self.col_ptr[l], self.col_ptr[l + 1]);
                let mut all = vec![
                    KernelArg::U64(cols + 4 * c0 as u64),
                    KernelArg::U64((c1 - c0) as u64),
                ];
                all.extend_from_slice(args);
                run(cuda, name, s, (c1 - c0) * 32, &all)
            };
            let diag = |l: usize, back: bool| {
                let p = &self.sn_ptr[2 * l..2 * l + 3];
                let names = if back { ["sbw", "sbd"] } else { ["sfw", "sfd"] };
                let v = if back { back_val } else { val };
                for (name, (s0, s1), per) in
                    [(names[0], (p[0], p[1]), 32), (names[1], (p[1], p[2]), NT)]
                {
                    run(
                        cuda,
                        name,
                        s,
                        (s1 - s0) * per,
                        &[
                            KernelArg::U64(sns + 4 * s0 as u64),
                            KernelArg::U64((s1 - s0) as u64),
                            KernelArg::U64(sn),
                            KernelArg::U64(v),
                            KernelArg::U64(z),
                            lu,
                        ],
                    )?;
                }
                Ok::<(), oxpetsc_core::Error>(())
            };
            for l in 0..nlevels {
                cols_of(
                    l,
                    "sfr",
                    &[
                        KernelArg::U64(self.fptr.ptr()),
                        KernelArg::U64(self.fpairs.ptr()),
                        KernelArg::U64(self.foff.ptr()),
                        KernelArg::U64(sn),
                        KernelArg::U64(self.frows.ptr()),
                        KernelArg::U64(z),
                    ],
                )?;
                diag(l, false)?;
            }
            for l in (0..nlevels).rev() {
                cols_of(
                    l,
                    "sbc",
                    &[
                        KernelArg::U64(self.owner.ptr()),
                        KernelArg::U64(sn),
                        KernelArg::U64(self.rows.ptr()),
                        KernelArg::U64(back_val),
                        KernelArg::U64(z),
                        lu,
                    ],
                )?;
                diag(l, true)?;
            }
            permute(z, self.post.ptr(), y)
        }
    }
}
