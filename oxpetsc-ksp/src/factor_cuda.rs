//! Triangular factors in CUDA memory: ILU(0) and triangular solves over a level schedule. Warps
//! claim rows in the order of their levels, and a row waits for the rows it reads instead of a
//! barrier between levels, so levels overlap. A row waits only on rows claimed before it, by
//! warps that run. The threads launched, a few levels' worth, bound the rows in flight. Rows
//! with the same columns (several unknowns per point) are taken together, as units of lanes
//! that read each shared column once.

use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::{LocalIndex, RealScalar, Result, Scalar, bail, ensure};
use oxpetsc_mat::Csr;
use oxpetsc_vec::cuda::{DeviceArray, HEADER, KernelArg, launch, launch_threads, suffix};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const MODULE: &str = "oxpetsc_factor";
/// Rows in flight per row of the widest level.
const WINDOW: usize = 4;

/// Rows longer than this take a whole warp in the solves of direct factors.
const LONG: usize = 8;

const KERNELS: &str = r#"
// Entries in flight per lane on a long row.
#define UNR 2

// Loads past the L1 cache, for values that other blocks write during the launch.
__device__ __forceinline__ float ldcg(const float* p) { return __ldcg(p); }
__device__ __forceinline__ double ldcg(const double* p) { return __ldcg(p); }
__device__ __forceinline__ cx<float> ldcg(const cx<float>* p) {
  float2 v = __ldcg((const float2*)p); cx<float> c; c.re = v.x; c.im = v.y; return c;
}
__device__ __forceinline__ cx<double> ldcg(const cx<double>* p) {
  double2 v = __ldcg((const double2*)p); cx<double> c; c.re = v.x; c.im = v.y; return c;
}

// A solve's output starts as a signaling NaN in every word, which arithmetic never makes, and a
// reader waits until each word of an entry is written. Words are single-copy atomic, so no
// fence orders a value and a flag.
template <class R> struct word;
template <> struct word<double> {
  typedef unsigned long long U;
  static __device__ __forceinline__ U unset() { return 0x7ff0deadbeefcafeULL; }
  static __device__ __forceinline__ U quiet() { return 0x7ff8000000000000ULL; }
  static __device__ __forceinline__ double of(U u) { return __longlong_as_double((long long)u); }
  static __device__ __forceinline__ U bits(double x) { return (U)__double_as_longlong(x); }
};
template <> struct word<float> {
  typedef unsigned int U;
  static __device__ __forceinline__ U unset() { return 0x7f80badcU; }
  static __device__ __forceinline__ U quiet() { return 0x7fc00000U; }
  static __device__ __forceinline__ float of(U u) { return __uint_as_float(u); }
  static __device__ __forceinline__ U bits(float x) { return __float_as_uint(x); }
};
// Loads *p into out; false while a word is unset.
template <class R> __device__ __forceinline__ bool load_set(const R* p, R& out) {
  typedef word<R> W;
  typename W::U u = *(const volatile typename W::U*)p;
  out = W::of(u);
  return u != W::unset();
}
template <class R> __device__ __forceinline__ bool load_set(const cx<R>* p, cx<R>& out) {
  bool a = load_set(&p->re, out.re), b = load_set(&p->im, out.im);
  return a && b;
}
// Stores a computed value, an input's unset pattern made a quiet NaN.
template <class R> __device__ __forceinline__ void store_set(R* p, R x) {
  typedef word<R> W;
  typename W::U u = W::bits(x);
  *(volatile typename W::U*)p = u == W::unset() ? W::quiet() : u;
}
template <class R> __device__ __forceinline__ void store_set(cx<R>* p, cx<R> x) {
  store_set(&p->re, x.re);
  store_set(&p->im, x.im);
}
template <class R> __device__ __forceinline__ void unset(R* p) {
  *(typename word<R>::U*)p = word<R>::unset();
}
template <class R> __device__ __forceinline__ void unset(cx<R>* p) { unset(&p->re); unset(&p->im); }

__device__ __forceinline__ float shx(float v, int s) { return __shfl_xor_sync(0xffffffffu, v, s); }
__device__ __forceinline__ double shx(double v, int s) { return __shfl_xor_sync(0xffffffffu, v, s); }
template <class R> __device__ __forceinline__ cx<R> shx(cx<R> v, int s) {
  v.re = shx(v.re, s); v.im = shx(v.im, s); return v;
}
template <class T> __device__ __forceinline__ T warp_sum(T v) {
  for (int s = 16; s > 0; s >>= 1) v = v + shx(v, s);
  return v;
}

// Row i of a triangular solve: y[i] = (x[i] - sum v[p] y[c[p]]) d[i] over the positions
// beg[i] + off .. end[i]. d is null for a unit diagonal. y starts unset and x is another array.
// The lanes of a warp hold rows of one level (i < 0 for none) and wait together, polling four
// entries at a time, so that they do not diverge. The warp takes its rows longer than LONG in
// turn, the lanes sharing each row's entries.
template <class T> __device__ __forceinline__ void tri_row(idx i, const u64* beg, u64 off,
    const u64* end, const idx* c, const T* v, const T* d, const T* x, T* y) {
  u64 b = 0, e = 0;
  if (i >= 0) { b = beg[i] + off; e = end[i]; }
  if (__all_sync(0xffffffffu, e - b <= 4)) {
    // Short rows load their own values first and keep the values they wait for.
    T a[4], w[4], s = mk<T>(0, 0), di = mk<T>(1, 0);
    bool r[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
      r[t] = b + t >= e;
      if (!r[t]) w[t] = v[b + t];
    }
    if (i >= 0) { s = x[i]; if (d) di = d[i]; }
    for (;;) {
#pragma unroll
      for (int t = 0; t < 4; t++) if (!r[t]) r[t] = load_set(y + c[b + t], a[t]);
      if (__all_sync(0xffffffffu, r[0] && r[1] && r[2] && r[3])) break;
    }
    if (i < 0) return;
    u64 len = e - b;
#pragma unroll
    for (int t = 0; t < 4; t++) if (t < len) s = s - w[t] * a[t];
    if (d) s = s * di;
    store_set(y + i, s);
    return;
  }
  {
    // The lanes share each long row's entries, UNR each at a time; shorter rows follow.
    unsigned lane = threadIdx.x & 31, todo = __ballot_sync(0xffffffffu, e - b > LONG);
    T xi = mk<T>(0, 0), di = mk<T>(1, 0);
    if (e - b > LONG) { xi = x[i]; if (d) di = d[i]; }
    while (todo) {
      int l = __ffs(todo) - 1;
      todo &= todo - 1;
      u64 rb = __shfl_sync(0xffffffffu, b, l), re = __shfl_sync(0xffffffffu, e, l);
      T acc = mk<T>(0, 0);
      for (u64 q = rb + lane; q < re; q += 32 * UNR) {
        T a[UNR], w[UNR];
        idx cc[UNR];
        bool r[UNR];
#pragma unroll
        for (int t = 0; t < UNR; t++) {
          r[t] = q + 32 * t >= re;
          if (!r[t]) { w[t] = v[q + 32 * t]; cc[t] = c[q + 32 * t]; }
        }
        for (;;) {
#pragma unroll
          for (int t = 0; t < UNR; t++) if (!r[t]) r[t] = load_set(y + cc[t], a[t]);
          bool all = true;
#pragma unroll
          for (int t = 0; t < UNR; t++) all &= r[t];
          if (all) break;
        }
#pragma unroll
        for (int t = 0; t < UNR; t++) if (q + 32 * t < re) acc = acc + w[t] * a[t];
      }
      acc = warp_sum(acc);
      if (lane == l) {
        T s = xi - acc;
        if (d) s = s * di;
        store_set(y + i, s);
      }
    }
    if (e - b > LONG) { i = -1; b = e = 0; }
  }
  T s = mk<T>(0, 0), di = mk<T>(1, 0);
  if (i >= 0) { s = x[i]; if (d) di = d[i]; }
  for (u64 q = b;;) {
    bool r[4];
#pragma unroll
    for (int t = 0; t < 4; t++) { T a; r[t] = q + t >= e || load_set(y + c[q + t], a); }
#pragma unroll
    for (int t = 0; t < 4; t++) { if (!r[t]) break; if (q < e) q++; }
    if (__all_sync(0xffffffffu, q >= e)) break;
  }
  if (i < 0) return;
#pragma unroll 4
  for (u64 p = b; p < e; p++) s = s - v[p] * ldcg(y + c[p]);
  if (d) s = s * di;
  store_set(y + i, s);
}

// Waits until the rows c[b..e] are done in generation gen, polling them all at once, and marks
// row i done. The loads after a wait depend on its loop and read through to L2, where the rows'
// values arrived before their flags.
__device__ __forceinline__ void wait(const u64* done, const idx* c, u64 b, u64 e, u64 gen) {
  for (bool all = false; !all;) {
    all = true;
    for (u64 p = b; p < e; p++) all &= *(const volatile u64*)(done + c[p]) == gen;
  }
}
__device__ __forceinline__ void finish(u64* done, idx i, u64 gen) {
  asm volatile("st.release.gpu.u64 [%0], %1;" :: "l"(done + i), "l"(gen) : "memory");
}

// Row i of ILU(0) in place, as Ilu0 factors it on the host: multipliers left of the diagonal
// (position dg[i]), U from there on, inverse pivots in dinv. A pivot at most tol times the
// row's absolute sum puts the row in bad[0], the least such.
template <class T> __device__ __forceinline__ void ilu_row(idx i, u64* done, u64 gen,
    const u64* rp, const u64* dg, const idx* c, T* v, T* dinv, double tol, u64* bad) {
  u64 b = rp[i], e = rp[i + 1], di = dg[i];
  double sum = 0.0;
  for (u64 p = b; p < e; p++) sum += (double)absv(v[p]);
  wait(done, c, b, di, gen);
  for (u64 p = b; p < di; p++) {
    idx j = c[p];
    T l = v[p] * ldcg(dinv + j);
    v[p] = l;
    u64 q = p + 1;
    for (u64 r = dg[j] + 1, re = rp[j + 1]; r < re; r++) {
      idx cj = c[r];
      while (q < e && c[q] < cj) q++;
      if (q == e) break;
      if (c[q] == cj) v[q] = v[q] - l * ldcg(v + r);
    }
  }
  T piv = v[di];
  if ((double)absv(piv) <= tol * sum) atomicMin(bad, (u64)i);
  dinv[i] = mk<T>(1, 0) / piv;
  finish(done, i, gen);
}

// Runs body for row i = rows[k] of each k < n, claimed by warps 32 / vw at a time in order, vw
// lanes each: count[gen & 1] counts the rows claimed, and the launch zeroes the other counter for
// the next one. Each level fills a whole number of warps; i < 0 marks the rest.
#define CLAIMED_BY(vw, ...) \
  u64* claimed = count + (gen & 1); \
  if (blockIdx.x == 0 && threadIdx.x == 0) count[(gen + 1) & 1] = 0; \
  unsigned lane = threadIdx.x & 31; \
  for (;;) { \
    u64 k0 = 0; \
    if (lane == 0) k0 = atomicAdd(claimed, 32ULL / (vw)); \
    k0 = __shfl_sync(0xffffffffu, k0, 0); \
    if (k0 >= n) break; \
    u64 k = k0 + lane / (vw); \
    idx i = k < n ? rows[k] : -1; \
    __VA_ARGS__; \
  }
#define CLAIMED(...) CLAIMED_BY(1, __VA_ARGS__)

// The rows s .. s + ksz[s] (at most KM) of ILU(0) factors, which have the same columns, solved
// by vw >= KM lanes (g the lane's place): y = x - L y for the unit lower factor, or y = d (x - U
// y) for the upper one (UP). Entry t of each row has column c[rp[s] + t]; the rows' own columns
// are at ns + 0 .. ns + k - 1, where ns = dg[s] - rp[s], and the other columns of L (UP: of U)
// are shared, so the lanes poll each once for all k rows. Lane g then solves row g, taking the
// unit's earlier rows by shuffles.
__device__ __forceinline__ float shf(float v, int l) { return __shfl_sync(0xffffffffu, v, l); }
__device__ __forceinline__ double shf(double v, int l) { return __shfl_sync(0xffffffffu, v, l); }
template <class R> __device__ __forceinline__ cx<R> shf(cx<R> v, int l) {
  v.re = shf(v.re, l); v.im = shf(v.im, l); return v;
}
template <class T, bool UP, int KM> __device__ __forceinline__ void grp_rows(idx s, unsigned g,
    unsigned vw, const u64* rp, const u64* dg, const idx* ksz, const idx* c, const T* v,
    const T* d, const T* x, T* y) {
  int k = 0;
  u64 b = 0, ns = 0, len = 0, t0 = 0, t1 = 0;
  if (s >= 0) {
    k = ksz[s]; b = rp[s]; ns = dg[s] - b; len = rp[s + 1] - b;
    t0 = UP ? ns + k : 0; t1 = UP ? len : ns;
  }
  // This lane's row: its right-hand side, diagonal, and entries in the unit's columns.
  T xg = mk<T>(0, 0), dg_ = mk<T>(1, 0), wr[KM];
  bool mine = s >= 0 && (int)g < k;
  if (mine) {
    xg = x[s + g];
    if (UP) dg_ = d[s + g];
    const T* row = v + b + g * len + ns;
#pragma unroll
    for (int q = 0; q < KM; q++)
      if (UP ? (q > (int)g && q < k) : (q < (int)g)) wr[q] = row[q];
  }
  T acc[KM];
#pragma unroll
  for (int j = 0; j < KM; j++) acc[j] = mk<T>(0, 0);
  for (u64 t = t0 + g; t < t1; t += vw * UNR) {
    T a[UNR], w[UNR][KM];
    idx cc[UNR];
    bool r[UNR];
#pragma unroll
    for (int u = 0; u < UNR; u++) {
      r[u] = t + vw * u >= t1;
      if (!r[u]) {
        cc[u] = c[b + t + vw * u];
#pragma unroll
        for (int j = 0; j < KM; j++) if (j < k) w[u][j] = v[b + j * len + t + vw * u];
      }
    }
    for (;;) {
#pragma unroll
      for (int u = 0; u < UNR; u++) if (!r[u]) r[u] = load_set(y + cc[u], a[u]);
      bool all = true;
#pragma unroll
      for (int u = 0; u < UNR; u++) all &= r[u];
      if (all) break;
    }
#pragma unroll
    for (int u = 0; u < UNR; u++) {
      if (t + vw * u >= t1) break;
#pragma unroll
      for (int j = 0; j < KM; j++) if (j < k) acc[j] = acc[j] + w[u][j] * a[u];
    }
  }
  for (unsigned o = vw / 2; o > 0; o /= 2) {
#pragma unroll
    for (int j = 0; j < KM; j++) acc[j] = acc[j] + shx(acc[j], o);
  }
  int base = (threadIdx.x & 31) & ~(vw - 1);
  T z[KM];
#pragma unroll
  for (int jj = 0; jj < KM; jj++) {
    int j = UP ? KM - 1 - jj : jj;
    T zj = mk<T>(0, 0);
    if (mine && (int)g == j) {
      zj = xg - acc[j];
#pragma unroll
      for (int q = 0; q < KM; q++)
        if (UP ? (q > j && q < k) : (q < j)) zj = zj - wr[q] * z[q];
      if (UP) zj = zj * dg_;
      store_set(y + s + j, zj);
    }
    z[j] = shf(zj, base + j);
  }
}

// ILU(0) of the rows s .. s + ksz[s] (at most KM), which have the same columns, by vw lanes (g
// the lane's place): each multiplier of the shared columns of L updates all k rows, the lanes
// taking the pivot row's entries; then the rows' own block. Flags and pivots as in ilu_row.
template <class T, int KM> __device__ __forceinline__ void ilu_unit(idx s, unsigned g,
    unsigned vw, u64* done, u64 gen, const u64* rp, const u64* dg, const idx* ksz, const idx* c,
    T* v, T* dinv, double tol, u64* bad) {
  unsigned base = (threadIdx.x & 31) & ~(vw - 1);
  unsigned mask = vw == 32 ? 0xffffffffu : ((1u << vw) - 1) << base;
  if (s < 0) return;
  int k = ksz[s];
  u64 b = rp[s], ns = dg[s] - b, len = rp[s + 1] - b;
  double sum[KM];
#pragma unroll
  for (int r = 0; r < KM; r++) sum[r] = 0.0;
  for (u64 t = g; t < len; t += vw) {
#pragma unroll
    for (int r = 0; r < KM; r++) if (r < k) sum[r] += (double)absv(v[b + r * len + t]);
  }
  for (unsigned o = vw / 2; o > 0; o /= 2) {
#pragma unroll
    for (int r = 0; r < KM; r++) sum[r] += __shfl_xor_sync(mask, sum[r], o);
  }
  for (u64 t = g; t < ns; t += vw) {
    const volatile u64* f = done + c[b + t];
    while (*f != gen) {}
  }
  __syncwarp(mask);
  for (u64 t = 0; t < ns; t++) {
    idx j = c[b + t];
    T dj = ldcg(dinv + j), l[KM];
#pragma unroll
    for (int r = 0; r < KM; r++) if (r < k) l[r] = v[b + r * len + t] * dj;
    __syncwarp(mask);
    if (g == 0) {
#pragma unroll
      for (int r = 0; r < KM; r++) if (r < k) v[b + r * len + t] = l[r];
    }
    for (u64 e = dg[j] + 1 + g, e1 = rp[j + 1]; e < e1; e += vw) {
      idx col = c[e];
      u64 lo = t + 1, hi = len;
      while (lo < hi) {
        u64 mid = (lo + hi) / 2;
        if (c[b + mid] < col) lo = mid + 1; else hi = mid;
      }
      if (lo < len && c[b + lo] == col) {
        T u = ldcg(v + e);
#pragma unroll
        for (int r = 0; r < KM; r++) if (r < k) v[b + r * len + lo] = v[b + r * len + lo] - l[r] * u;
      }
    }
    __syncwarp(mask);
  }
  for (int p = 0; p < k; p++) {
    u64 tp = ns + p;
    T piv = v[b + p * len + tp], dp = mk<T>(1, 0) / piv, l[KM];
    if (g == 0) {
      if ((double)absv(piv) <= tol * sum[p]) atomicMin(bad, (u64)(s + p));
      dinv[s + p] = dp;
    }
#pragma unroll
    for (int r = 0; r < KM; r++) if (r > p && r < k) l[r] = v[b + r * len + tp] * dp;
    __syncwarp(mask);
    if (g == 0) {
#pragma unroll
      for (int r = 0; r < KM; r++) if (r > p && r < k) v[b + r * len + tp] = l[r];
    }
    for (u64 q = tp + 1 + g; q < len; q += vw) {
      T u = v[b + p * len + q];
#pragma unroll
      for (int r = 0; r < KM; r++)
        if (r > p && r < k) v[b + r * len + q] = v[b + r * len + q] - l[r] * u;
    }
    __syncwarp(mask);
  }
  __threadfence();
  __syncwarp(mask);
  if ((int)g < k) finish(done, s + g, gen);
}

// The units of the level order rows, KM rows at most each.
#define GROUPED(S, T, KM) \
extern "C" __global__ void grf##KM##_##S(const idx* rows, u64 n, u64 gen, u64* count, u64 vw, \
    const u64* rp, const u64* dg, const idx* ksz, const idx* c, const T* v, const T* d, \
    const T* x, T* y) { \
  CLAIMED_BY(vw, (grp_rows<T, false, KM>(i, lane % vw, vw, rp, dg, ksz, c, v, d, x, y))) } \
extern "C" __global__ void grb##KM##_##S(const idx* rows, u64 n, u64 gen, u64* count, u64 vw, \
    const u64* rp, const u64* dg, const idx* ksz, const idx* c, const T* v, const T* d, \
    const T* x, T* y) { \
  CLAIMED_BY(vw, (grp_rows<T, true, KM>(i, lane % vw, vw, rp, dg, ksz, c, v, d, x, y))) } \
extern "C" __global__ void ilg##KM##_##S(const idx* rows, u64 n, u64 gen, u64* count, u64 vw, \
    u64* done, const u64* rp, const u64* dg, const idx* ksz, const idx* c, T* v, T* dinv, \
    double tol, u64* bad) { \
  CLAIMED_BY(vw, (ilu_unit<T, KM>(i, lane % vw, vw, done, gen, rp, dg, ksz, c, v, dinv, tol, \
    bad))) }

// The n rows of the level order rows, each once the rows it reads are done.
#define FACTOR(S, T) \
extern "C" __global__ void tri_##S(const idx* rows, u64 n, u64 gen, u64* count, \
    const u64* beg, u64 off, const u64* end, const idx* c, const T* v, const T* d, const T* x, \
    T* y) { \
  CLAIMED(tri_row<T>(i, beg, off, end, c, v, d, x, y)) } \
GROUPED(S, T, 1) GROUPED(S, T, 2) GROUPED(S, T, 4) GROUPED(S, T, 8) \
extern "C" __global__ void ilu_##S(const idx* rows, u64 n, u64 gen, u64* count, u64* done, \
    const u64* rp, const u64* dg, const idx* c, T* v, T* dinv, double tol, u64* bad) { \
  CLAIMED(if (i >= 0) ilu_row<T>(i, done, gen, rp, dg, c, v, dinv, tol, bad)) } \
extern "C" __global__ void unset_##S(T* y, T* z, u64 n) { LOOP(i, n) { unset(y + i); unset(z + i); } } \
extern "C" __global__ void permute_##S(const T* x, const idx* p, u64 n, T* y) { \
  LOOP(i, n) y[i] = x[p[i]]; }
FACTOR(s, float)
FACTOR(d, double)
FACTOR(c, cx<float>)
FACTOR(z, cx<double>)
"#;

fn source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let index = if size_of::<LocalIndex>() == 4 {
            "int"
        } else {
            "long long"
        };
        format!("{HEADER}typedef {index} idx;\n#define LONG {LONG}\n{KERNELS}")
    })
}

/// The kernel suffix of `T`.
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

/// The levels of `n` rows, row `i` depending on the rows `deps[beg[i]..end[i]]`, which all come
/// before it (`forward`) or all after it.
fn levels(
    n: usize,
    beg: &[usize],
    end: &[usize],
    deps: &[LocalIndex],
    forward: bool,
) -> Vec<usize> {
    let mut level = vec![0_usize; n];
    let mut visit = |i: usize| {
        level[i] = deps[beg[i]..end[i]]
            .iter()
            .map(|&j| level[j as usize] + 1)
            .max()
            .unwrap_or(0);
    };
    if forward {
        (0..n).for_each(&mut visit);
    } else {
        (0..n).rev().for_each(&mut visit);
    }
    level
}

/// The rows of a triangular pattern in the order of their levels, with the counters of the
/// launches that run them.
struct Schedule {
    n: usize,
    rows: DeviceArray<LocalIndex>,
    // The threads to launch: WINDOW times the widest level's rows, within limits.
    threads: usize,
    generation: AtomicU64,
    // Two counters of claimed rows, used by turns.
    count: DeviceArray<u64>,
}

impl Schedule {
    /// The levels of `n` rows, row `i` depending on the rows `deps[beg[i]..end[i]]`, which all
    /// come before it (`forward`) or all after it.
    fn new(
        cuda: &Arc<Cuda>,
        n: usize,
        beg: &[usize],
        end: &[usize],
        deps: &[LocalIndex],
        forward: bool,
    ) -> Result<Self> {
        Self::with_levels(cuda, &levels(n, beg, end, deps, forward))
    }

    /// The schedule of rows at `level`.
    fn with_levels(cuda: &Arc<Cuda>, level: &[usize]) -> Result<Self> {
        Self::with_units(cuda, level, |i| i as LocalIndex, 1)
    }

    /// The schedule of units `u` at `level[u]`, each the row `id(u)` and taken by `vw` lanes.
    fn with_units(
        cuda: &Arc<Cuda>,
        level: &[usize],
        id: impl Fn(usize) -> LocalIndex,
        vw: usize,
    ) -> Result<Self> {
        let nlevels = level.iter().map(|&l| l + 1).max().unwrap_or(0);
        // Each level takes a whole number of warps.
        let per = 32 / vw;
        let mut next = vec![0_usize; nlevels + 1];
        for &l in level {
            next[l + 1] += 1;
        }
        let widest = next.iter().copied().max().unwrap_or(0);
        for l in 0..nlevels {
            next[l + 1] = next[l] + next[l + 1].div_ceil(per) * per;
        }
        let mut rows = vec![-1 as LocalIndex; next[nlevels]];
        for (u, &l) in level.iter().enumerate() {
            rows[next[l]] = id(u);
            next[l] += 1;
        }
        Ok(Schedule {
            n: rows.len(),
            rows: DeviceArray::from_host(cuda, &rows)?,
            threads: (WINDOW * widest * vw).clamp(256, launch_threads(usize::MAX)),
            generation: AtomicU64::new(0),
            count: DeviceArray::zeros(cuda, 2)?,
        })
    }

    /// Runs kernel `name` (`tri` or `ilu`) for `T` over the rows, with the arguments after the
    /// schedule's own.
    ///
    /// # Safety
    ///
    /// `args` must match the kernel's arguments after the schedule's, with live device
    /// addresses.
    unsafe fn run(&self, cuda: &Cuda, name: &str, s: char, args: &[KernelArg]) -> Result<()> {
        if self.n == 0 {
            return Ok(());
        }
        let generation = self.generation.fetch_add(1, Ordering::Relaxed) + 1;
        let mut all = vec![
            KernelArg::U64(self.rows.ptr()),
            KernelArg::U64(self.n as u64),
            KernelArg::U64(generation),
            KernelArg::U64(self.count.ptr()),
        ];
        all.extend_from_slice(args);
        // SAFETY: the caller's for args; rows holds n rows below n and count two counters.
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &format!("{name}_{s}"),
                self.threads,
                &all,
            )
        }
    }
}

/// The most rows of a unit of the grouped solves (KMAX in the kernels).
const KMAX: usize = 8;

/// The schedules of ILU(0) solves by units: runs of up to `KMAX` consecutive rows with the same
/// columns, `vw` lanes each, which read each column outside the unit once for all its rows.
struct Grouped {
    vw: usize,
    // The kernels' bound on the rows of a unit: 1, 2, 4, or 8.
    km: usize,
    // The rows of the unit that starts at each row.
    size: DeviceArray<LocalIndex>,
    lower: Schedule,
    upper: Schedule,
}

impl Grouped {
    /// The units of `a`, whose diagonal entries are at `diag`, or `None` when rows are single and
    /// short, which the row kernels take faster.
    fn new<T: Scalar>(cuda: &Arc<Cuda>, a: &Csr<T>, diag: &[usize]) -> Result<Option<Self>> {
        let n = a.nrows();
        let (rowptr, cols) = (a.rowptr(), a.col_indices());
        let mut units = Vec::new();
        match a.groups() {
            Some(groups) => {
                for &(start, k) in groups {
                    for b in (0..k).step_by(KMAX) {
                        units.push((start + b, KMAX.min(k - b)));
                    }
                }
            }
            None => units.extend((0..n).map(|i| (i, 1))),
        }
        let lower_len = |&(s, _): &(usize, usize)| diag[s] - rowptr[s];
        let upper_len = |&(s, k): &(usize, usize)| rowptr[s + 1] - diag[s] - k;
        let shared = units
            .iter()
            .map(lower_len)
            .sum::<usize>()
            .max(units.iter().map(upper_len).sum());
        let mean = shared as f64 / units.len().max(1) as f64;
        if units.len() == n && mean <= 4.0 {
            return Ok(None);
        }
        let km = units
            .iter()
            .map(|&(_, k)| k)
            .max()
            .unwrap_or(1)
            .next_power_of_two();
        // About one shared entry per lane.
        let vw = (mean.ceil() as usize).next_power_of_two().clamp(km, 32);
        let mut unit_of = vec![0_usize; n];
        let mut size = vec![0 as LocalIndex; n];
        for (u, &(s, k)) in units.iter().enumerate() {
            unit_of[s..s + k].fill(u);
            size[s] = k as LocalIndex;
        }
        let mut level = vec![0_usize; units.len()];
        for (u, &(s, _)) in units.iter().enumerate() {
            level[u] = cols[rowptr[s]..diag[s]]
                .iter()
                .map(|&c| level[unit_of[c as usize]] + 1)
                .max()
                .unwrap_or(0);
        }
        let lower = Schedule::with_units(cuda, &level, |u| units[u].0 as LocalIndex, vw)?;
        for (u, &(s, k)) in units.iter().enumerate().rev() {
            level[u] = cols[diag[s] + k..rowptr[s + 1]]
                .iter()
                .map(|&c| level[unit_of[c as usize]] + 1)
                .max()
                .unwrap_or(0);
        }
        let upper = Schedule::with_units(cuda, &level, |u| units[u].0 as LocalIndex, vw)?;
        Ok(Some(Grouped {
            vw,
            km,
            size: DeviceArray::from_host(cuda, &size)?,
            lower,
            upper,
        }))
    }
}

/// ILU(0) factored and solved in CUDA memory.
pub(crate) struct DeviceIlu<T> {
    cuda: Arc<Cuda>,
    n: usize,
    pattern: u64,
    rowptr: DeviceArray<usize>,
    diag: DeviceArray<usize>,
    cols: DeviceArray<LocalIndex>,
    // The solves by units of rows with the same columns, for groups or long rows.
    grouped: Option<Grouped>,
    values: DeviceArray<T>,
    dinv: DeviceArray<T>,
    bad: DeviceArray<u64>,
    lower: Schedule,
    upper: Schedule,
    // The generation of the factorization that last finished each row.
    done: DeviceArray<u64>,
    // The forward solve's result.
    work: Mutex<DeviceArray<T>>,
}

/// Sets the `n` entries at `y` and at `z` to the unset pattern that the solves wait on.
///
/// # Safety
///
/// `y` and `z` must address `n` entries of `T` in live memory of the device.
unsafe fn unset(cuda: &Cuda, s: char, y: u64, z: u64, n: usize) -> Result<()> {
    let args = [
        KernelArg::U64(y),
        KernelArg::U64(z),
        KernelArg::U64(n as u64),
    ];
    // SAFETY: unset_S(y, z, n) writes the n entries of y and of z.
    unsafe { launch(cuda, MODULE, source(), &format!("unset_{s}"), n, &args) }
}

impl<T: Scalar> DeviceIlu<T> {
    /// Analyzes the pattern of `a`.
    ///
    /// # Errors
    ///
    /// `ZeroPivot` if a row has no diagonal entry, `Unsupported` if `T` has no CUDA kernels.
    #[track_caller]
    pub(crate) fn new(cuda: &Arc<Cuda>, a: &Csr<T>) -> Result<Self> {
        kernels_for::<T>()?;
        let n = a.nrows();
        let (rowptr, cols) = (a.rowptr(), a.col_indices());
        let mut diag = Vec::with_capacity(n);
        for i in 0..n {
            let row = &cols[rowptr[i]..rowptr[i + 1]];
            let m = row.partition_point(|&c| (c as usize) < i);
            ensure!(
                row.get(m) == Some(&(i as LocalIndex)),
                ZeroPivot,
                "row {i} has no diagonal entry"
            );
            diag.push(rowptr[i] + m);
        }
        let grouped = Grouped::new(cuda, a, &diag)?;
        let upper_beg: Vec<usize> = diag.iter().map(|&d| d + 1).collect();
        Ok(DeviceIlu {
            cuda: cuda.clone(),
            n,
            pattern: a.pattern_id(),
            lower: Schedule::new(cuda, n, rowptr, &diag, cols, true)?,
            upper: Schedule::new(cuda, n, &upper_beg, &rowptr[1..], cols, false)?,
            rowptr: DeviceArray::from_host(cuda, rowptr)?,
            diag: DeviceArray::from_host(cuda, &diag)?,
            cols: DeviceArray::from_host(cuda, cols)?,
            grouped,
            values: DeviceArray::zeros(cuda, a.nnz())?,
            dinv: DeviceArray::zeros(cuda, n)?,
            bad: DeviceArray::zeros(cuda, 1)?,
            done: DeviceArray::zeros(cuda, n)?,
            work: Mutex::new(DeviceArray::zeros(cuda, n)?),
        })
    }

    /// The pattern analyzed.
    pub(crate) fn pattern(&self) -> u64 {
        self.pattern
    }

    /// Factors the values of `a`, which has the analyzed pattern.
    ///
    /// # Errors
    ///
    /// `ZeroPivot` for a pivot at most `100 * EPSILON` times its row's absolute sum, `Device`
    /// if a copy or kernel fails.
    #[track_caller]
    pub(crate) fn factor(&mut self, a: &Csr<T>) -> Result<()> {
        self.values.copy_from_host(a.values())?;
        self.factor_values()
    }

    /// Factors the values at device address `values`, of a block with the analyzed pattern.
    ///
    /// # Safety
    ///
    /// `values` must address the block's entries of `T` in live memory of the device.
    ///
    /// # Errors
    ///
    /// As [`DeviceIlu::factor`].
    #[track_caller]
    pub(crate) unsafe fn factor_device(&mut self, values: u64) -> Result<()> {
        let nnz = self.values.len();
        // SAFETY: by the caller's contract.
        unsafe { self.values.copy_in(0, values, nnz)? };
        self.factor_values()
    }

    /// Factors the values copied to `self.values`.
    #[track_caller]
    fn factor_values(&mut self) -> Result<()> {
        let s = kernels_for::<T>()?;
        self.bad.copy_from_host(&[u64::MAX])?;
        let tol = 100.0 * <T::Real as RealScalar>::EPSILON.to_f64();
        // SAFETY: ilu_S and ilgK_S read the pattern arrays of n rows and their nnz values and
        // write the values, the n inverse pivots, and bad.
        unsafe {
            if let Some(g) = &self.grouped {
                g.lower.run(
                    &self.cuda,
                    &format!("ilg{}", g.km),
                    s,
                    &[
                        KernelArg::U64(g.vw as u64),
                        KernelArg::U64(self.done.ptr()),
                        KernelArg::U64(self.rowptr.ptr()),
                        KernelArg::U64(self.diag.ptr()),
                        KernelArg::U64(g.size.ptr()),
                        KernelArg::U64(self.cols.ptr()),
                        KernelArg::U64(self.values.ptr()),
                        KernelArg::U64(self.dinv.ptr()),
                        KernelArg::F64(tol),
                        KernelArg::U64(self.bad.ptr()),
                    ],
                )?;
            } else {
                self.lower.run(
                    &self.cuda,
                    "ilu",
                    s,
                    &[
                        KernelArg::U64(self.done.ptr()),
                        KernelArg::U64(self.rowptr.ptr()),
                        KernelArg::U64(self.diag.ptr()),
                        KernelArg::U64(self.cols.ptr()),
                        KernelArg::U64(self.values.ptr()),
                        KernelArg::U64(self.dinv.ptr()),
                        KernelArg::F64(tol),
                        KernelArg::U64(self.bad.ptr()),
                    ],
                )?;
            }
        }
        let mut bad = [0_u64];
        self.bad.copy_to_host(&mut bad)?;
        if bad[0] != u64::MAX {
            let row = bad[0] as usize;
            let mut pivot = vec![T::zero(); self.n];
            self.dinv.copy_to_host(&mut pivot)?;
            bail!(
                ZeroPivot,
                "zero pivot {} in row {row}",
                T::one() / pivot[row]
            );
        }
        Ok(())
    }

    /// `y = (LU)^-1 x` for `x` and `y` of `n` entries in CUDA memory.
    ///
    /// # Safety
    ///
    /// `x` and `y` must address `n` entries of `T` in live memory of this device.
    pub(crate) unsafe fn apply(&self, x: u64, y: u64) -> Result<()> {
        let s = kernels_for::<T>()?;
        let size = size_of::<usize>() as u64;
        let w = self.work.lock().unwrap_or_else(|e| e.into_inner());
        let w = w.ptr();
        // SAFETY: tri_S reads x and the factors' n rows and writes w, forward from L's
        // positions rowptr[i]..diag[i] with a unit diagonal, then reads w and writes y,
        // backward from U's positions diag[i] + 1..rowptr[i + 1] with the inverse pivots.
        unsafe {
            unset(&self.cuda, s, w, y, self.n)?;
            if let Some(g) = &self.grouped {
                let args = |d: u64, x: u64, y: u64| {
                    [
                        KernelArg::U64(g.vw as u64),
                        KernelArg::U64(self.rowptr.ptr()),
                        KernelArg::U64(self.diag.ptr()),
                        KernelArg::U64(g.size.ptr()),
                        KernelArg::U64(self.cols.ptr()),
                        KernelArg::U64(self.values.ptr()),
                        KernelArg::U64(d),
                        KernelArg::U64(x),
                        KernelArg::U64(y),
                    ]
                };
                g.lower
                    .run(&self.cuda, &format!("grf{}", g.km), s, &args(0, x, w))?;
                let upper = format!("grb{}", g.km);
                return g
                    .upper
                    .run(&self.cuda, &upper, s, &args(self.dinv.ptr(), w, y));
            }
            self.lower.run(
                &self.cuda,
                "tri",
                s,
                &[
                    KernelArg::U64(self.rowptr.ptr()),
                    KernelArg::U64(0),
                    KernelArg::U64(self.diag.ptr()),
                    KernelArg::U64(self.cols.ptr()),
                    KernelArg::U64(self.values.ptr()),
                    KernelArg::U64(0),
                    KernelArg::U64(x),
                    KernelArg::U64(w),
                ],
            )?;
            self.upper.run(
                &self.cuda,
                "tri",
                s,
                &[
                    KernelArg::U64(self.diag.ptr()),
                    KernelArg::U64(1),
                    KernelArg::U64(self.rowptr.ptr() + size),
                    KernelArg::U64(self.cols.ptr()),
                    KernelArg::U64(self.values.ptr()),
                    KernelArg::U64(self.dinv.ptr()),
                    KernelArg::U64(w),
                    KernelArg::U64(y),
                ],
            )
        }
    }
}

#[cfg(feature = "faer")]
/// A strictly triangular matrix by rows, and the diagonal's inverse (or a
/// unit diagonal), for [`DeviceFactors`].
pub(crate) struct HostTriangle<T> {
    pub(crate) rowptr: Vec<usize>,
    pub(crate) cols: Vec<LocalIndex>,
    pub(crate) values: Vec<T>,
    pub(crate) inv_diag: Option<Vec<T>>,
}

#[cfg(feature = "faer")]
struct Triangle<T> {
    rowptr: DeviceArray<usize>,
    cols: DeviceArray<LocalIndex>,
    values: DeviceArray<T>,
    inv_diag: Option<DeviceArray<T>>,
    schedule: Schedule,
}

#[cfg(feature = "faer")]
/// The schedule of the rows of a triangle, and its columns with `payload` (an entry each) in
/// the order the solves read them.
fn ordered<V: Copy>(
    cuda: &Arc<Cuda>,
    rowptr: &[usize],
    cols: &[LocalIndex],
    payload: &[V],
    forward: bool,
) -> Result<(Schedule, Vec<LocalIndex>, Vec<V>)> {
    let n = rowptr.len() - 1;
    let level = levels(n, rowptr, &rowptr[1..], cols, forward);
    // A long row reads the rows done last at its end, so the warp waits there only.
    let (mut c, mut p) = (
        Vec::with_capacity(cols.len()),
        Vec::with_capacity(payload.len()),
    );
    let mut row = Vec::new();
    for i in 0..n {
        let r = rowptr[i]..rowptr[i + 1];
        if r.len() <= LONG {
            c.extend_from_slice(&cols[r.clone()]);
            p.extend_from_slice(&payload[r]);
            continue;
        }
        row.clear();
        row.extend(
            cols[r.clone()]
                .iter()
                .copied()
                .zip(payload[r].iter().copied()),
        );
        row.sort_unstable_by_key(|&(c, _)| (level[c as usize], c));
        c.extend(row.iter().map(|&(c, _)| c));
        p.extend(row.iter().map(|&(_, v)| v));
    }
    Ok((Schedule::with_levels(cuda, &level)?, c, p))
}

#[cfg(feature = "faer")]
impl<T: Scalar> Triangle<T> {
    fn new(cuda: &Arc<Cuda>, t: &HostTriangle<T>, forward: bool) -> Result<Self> {
        let (schedule, cols, values) = ordered(cuda, &t.rowptr, &t.cols, &t.values, forward)?;
        Ok(Triangle {
            schedule,
            rowptr: DeviceArray::from_host(cuda, &t.rowptr)?,
            cols: DeviceArray::from_host(cuda, &cols)?,
            values: DeviceArray::from_host(cuda, &values)?,
            inv_diag: match &t.inv_diag {
                Some(d) => Some(DeviceArray::from_host(cuda, d)?),
                None => None,
            },
        })
    }

    /// Solves with the `n` entries at `x` into those at `y`, which are unset.
    ///
    /// # Safety
    ///
    /// `x` and `y` must address `n` entries of `T` each in live memory of this device.
    unsafe fn solve(&self, cuda: &Cuda, s: char, x: u64, y: u64) -> Result<()> {
        let size = size_of::<usize>() as u64;
        // SAFETY: tri_S reads x and the triangle's rows and writes y.
        unsafe {
            self.schedule.run(
                cuda,
                "tri",
                s,
                &[
                    KernelArg::U64(self.rowptr.ptr()),
                    KernelArg::U64(0),
                    KernelArg::U64(self.rowptr.ptr() + size),
                    KernelArg::U64(self.cols.ptr()),
                    KernelArg::U64(self.values.ptr()),
                    KernelArg::U64(self.inv_diag.as_ref().map_or(0, DeviceArray::ptr)),
                    KernelArg::U64(x),
                    KernelArg::U64(y),
                ],
            )
        }
    }
}

#[cfg(feature = "faer")]
/// The factors of a direct solve in CUDA memory: `y = Q U^-1 L^-1 P x`, with `(P x)[i] =
/// x[pre[i]]` and `(Q w)[i] = w[post[i]]`.
pub(crate) struct DeviceFactors<T> {
    cuda: Arc<Cuda>,
    n: usize,
    pre: DeviceArray<LocalIndex>,
    post: DeviceArray<LocalIndex>,
    lower: Triangle<T>,
    upper: Triangle<T>,
    // The permuted right-hand side and the two solves' results.
    work: Mutex<[DeviceArray<T>; 3]>,
}

#[cfg(feature = "faer")]
impl<T: Scalar> DeviceFactors<T> {
    /// Copies the factors to the device.
    ///
    /// # Errors
    ///
    /// `Unsupported` if `T` has no CUDA kernels, `Device` if a copy fails.
    #[track_caller]
    pub(crate) fn new(
        cuda: &Arc<Cuda>,
        pre: &[usize],
        post: &[usize],
        lower: &HostTriangle<T>,
        upper: &HostTriangle<T>,
    ) -> Result<Self> {
        kernels_for::<T>()?;
        let n = pre.len();
        let index =
            |p: &[usize]| -> Vec<LocalIndex> { p.iter().map(|&i| i as LocalIndex).collect() };
        Ok(DeviceFactors {
            cuda: cuda.clone(),
            n,
            pre: DeviceArray::from_host(cuda, &index(pre))?,
            post: DeviceArray::from_host(cuda, &index(post))?,
            lower: Triangle::new(cuda, lower, true)?,
            upper: Triangle::new(cuda, upper, false)?,
            work: Mutex::new([
                DeviceArray::zeros(cuda, n)?,
                DeviceArray::zeros(cuda, n)?,
                DeviceArray::zeros(cuda, n)?,
            ]),
        })
    }

    /// `y = B x` for `x` and `y` of `n` entries in CUDA memory.
    ///
    /// # Safety
    ///
    /// `x` and `y` must address `n` entries of `T` in live memory of this device.
    pub(crate) unsafe fn apply(&self, x: u64, y: u64) -> Result<()> {
        let s = kernels_for::<T>()?;
        let work = self.work.lock().unwrap_or_else(|e| e.into_inner());
        let [w0, w1, w2] = [work[0].ptr(), work[1].ptr(), work[2].ptr()];
        let permute = format!("permute_{s}");
        // SAFETY: permute_S(x, p, n, y) reads x at the n indices of p, below n, and writes the
        // n entries of y; the solves read and write the work arrays of n entries.
        unsafe {
            launch(
                &self.cuda,
                MODULE,
                source(),
                &permute,
                self.n,
                &[
                    KernelArg::U64(x),
                    KernelArg::U64(self.pre.ptr()),
                    KernelArg::U64(self.n as u64),
                    KernelArg::U64(w0),
                ],
            )?;
            unset(&self.cuda, s, w1, w2, self.n)?;
            self.lower.solve(&self.cuda, s, w0, w1)?;
            self.upper.solve(&self.cuda, s, w1, w2)?;
            launch(
                &self.cuda,
                MODULE,
                source(),
                &permute,
                self.n,
                &[
                    KernelArg::U64(w2),
                    KernelArg::U64(self.post.ptr()),
                    KernelArg::U64(self.n as u64),
                    KernelArg::U64(y),
                ],
            )
        }
    }
}
