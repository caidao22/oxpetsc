//! Smoothed aggregation's setup in CUDA memory: the strength graph, the aggregates, the
//! tentative interpolation, and its smoothing, as the host forms them. Node states move between
//! processes as the bits of `f64` vectors.

use super::{ESTIMATE_STEPS, MIN_NODES_PER_AGGREGATE, Nodes, THETA, TIE, WIDE_STENCIL};
use super::{chebyshev, reduce_processes};
use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::{
    Error, ErrorKind, GlobalIndex, LocalIndex, RealScalar, ReduceOp, Result, Scalar, log_event,
};
use oxpetsc_mat::{CsrMat, DeviceBlock, DeviceRows, NodeBlocks};
use oxpetsc_vec::cuda::{DeviceArray, HEADER, KernelArg, exclusive_scan, launch, suffix};
use oxpetsc_vec::{Layout, Sf, SfDeviceBuffers, Vector};
use std::sync::{Arc, OnceLock};

const MODULE: &str = "oxpetsc_sa";

/// Near-null spaces of at most this many vectors aggregate in CUDA memory.
pub(super) const KMAX: usize = 8;

const KERNELS: &str = r#"
typedef long long gidx;
#define KMAX 8
#define UNDECIDED 0ULL
#define ROOT 1ULL
#define REMOVED 2ULL
#define ISOLATED 3ULL
#define NONE 0xffffffffffffffffULL

__device__ __forceinline__ u64 bits(double x) { return (u64)__double_as_longlong(x); }
__device__ __forceinline__ double dbl(u64 x) { return __longlong_as_double((long long)x); }

// The priority of a node as a root, as aggregation.rs's priority.
__device__ __forceinline__ u64 priority(gidx g) {
  u64 z = (u64)g + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Sorts the pairs by target: a shell sort, since insertion sorts take time quadratic in the
// node's entries.
__device__ void sort_pairs(gidx* t, double* w, idx n) {
  idx h = 1;
  while (h < n / 3) h = 3 * h + 1;
  for (; h > 0; h /= 3)
    for (idx a = h; a < n; a++) {
      gidx x = t[a]; double y = w[a]; idx b = a;
      while (b >= h && t[b - h] > x) { t[b] = t[b - h]; w[b] = w[b - h]; b -= h; }
      t[b] = x; w[b] = y;
    }
}

// Merges the rows' runs h[j]..e[j] of columns c, which map increasing to the nodes below
// limit, into couplings at q: each node once, with the squares of its entries summed.
#define MAXR 8
#define NOLIMIT 0x7fffffffffffffffLL
template <typename T, typename F>
__device__ idx merge_runs(idx k, idx* h, const idx* e, const idx* c, const T* v, F map,
    gidx limit, gidx* tg, double* w, idx q) {
  for (;;) {
    gidx t = limit;
    for (idx j = 0; j < k; j++) if (h[j] < e[j]) { gidx x = map(c[h[j]]); if (x < t) t = x; }
    if (t >= limit) return q;
    double s = 0.0;
    for (idx j = 0; j < k; j++)
      for (; h[j] < e[j] && map(c[h[j]]) == t; h[j]++) { double a = fabs((double)v[h[j]]); s += a * a; }
    tg[q] = t; w[q] = s; q++;
  } }

// Each node's couplings to nodes (global numbers in tg) with the squares of the entries summed
// (w), in its segment of the matrix's entries; len their number and dg the norm of its
// diagonal block. Rows' columns increase, so up to MAXR rows merge; more fill and sort.
#define PAIRS(S, T) \
extern "C" __global__ void pairs_##S(u64 nl, const idx* nptr, gidx nstart, const idx* row_node, \
    const double* ghost_node, const idx* dp, const idx* dc, const T* dv, const idx* op, \
    const idx* oc, const T* ov, gidx* tg, double* w, idx* len, double* dg) { \
  LOOP(n, nl) { \
    idx r0 = nptr[n], r1 = nptr[n + 1], base = dp[r0] + op[r0], q = base, m = base; \
    if (r1 - r0 <= MAXR) { \
      idx hd[MAXR], ed[MAXR], ho[MAXR], eo[MAXR], k = r1 - r0; \
      for (idx j = 0; j < k; j++) { \
        hd[j] = dp[r0 + j]; ed[j] = dp[r0 + j + 1]; ho[j] = op[r0 + j]; eo[j] = op[r0 + j + 1]; } \
      auto dmap = [&](idx c) { return nstart + (gidx)row_node[c]; }; \
      auto omap = [&](idx c) { return (gidx)ghost_node[c]; }; \
      m = merge_runs(k, ho, eo, oc, ov, omap, nstart, tg, w, m); \
      m = merge_runs(k, hd, ed, dc, dv, dmap, NOLIMIT, tg, w, m); \
      m = merge_runs(k, ho, eo, oc, ov, omap, NOLIMIT, tg, w, m); \
    } else { \
      for (idx r = r0; r < r1; r++) { \
        for (idx p = dp[r]; p < dp[r + 1]; p++, q++) { \
          double a = fabs((double)dv[p]); tg[q] = nstart + row_node[dc[p]]; w[q] = a * a; } \
        for (idx p = op[r]; p < op[r + 1]; p++, q++) { \
          double a = fabs((double)ov[p]); tg[q] = (gidx)ghost_node[oc[p]]; w[q] = a * a; } \
      } \
      sort_pairs(tg + base, w + base, q - base); \
      for (idx a = base; a < q;) { \
        gidx t = tg[a]; double s = 0.0; \
        while (a < q && tg[a] == t) { s += w[a]; a++; } \
        tg[m] = t; w[m] = s; m++; \
      } \
    } \
    double self = 0.0; \
    for (idx a = base; a < m; a++) if (tg[a] == nstart + (gidx)n) self = w[a]; \
    len[n] = m - base; dg[n] = sqrt(self); \
  } }
PAIRS(s, float)
PAIRS(d, double)

// Appends the couplings' nodes owned by other processes to out.
extern "C" __global__ void offproc(u64 nl, const idx* nptr, const idx* dp, const idx* op,
    const gidx* tg, const idx* len, gidx nstart, gidx nend, gidx* out, u64* count) {
  LOOP(n, nl) {
    idx base = dp[nptr[n]] + op[nptr[n]];
    for (idx e = base; e < base + len[n]; e++)
      if (tg[e] < nstart || tg[e] >= nend) out[atomicAdd(count, 1ULL)] = tg[e];
  } }

// The strengths |A_IJ| / sqrt(|A_II| |A_JJ|) in place of the sums, -1 where there is none; and
// the number of each node's couplings.
extern "C" __global__ void strength(u64 nl, const idx* nptr, const idx* dp, const idx* op,
    const gidx* tg, double* w, const idx* len, gidx nstart, gidx nend, const double* dg,
    const double* gdg, const gidx* ghosts, u64 ng, idx* valid) {
  LOOP(n, nl) {
    idx base = dp[nptr[n]] + op[nptr[n]], v = 0;
    for (idx e = base; e < base + len[n]; e++) {
      gidx t = tg[e];
      double s = -1.0;
      if (t != nstart + (gidx)n) {
        double dt;
        if (t >= nstart && t < nend) dt = dg[t - nstart];
        else {
          u64 lo = 0, hi = ng;
          while (lo < hi) { u64 m = lo + (hi - lo) / 2; if (ghosts[m] < t) lo = m + 1; else hi = m; }
          dt = gdg[lo];
        }
        double scale = dg[n] * dt;
        if (scale > 0.0 && w[e] > 0.0) { s = sqrt(w[e]) / sqrt(scale); v++; }
      }
      w[e] = s;
    }
    valid[n] = v;
  } }

// The couplings with strengths, compressed at offsets out_ptr.
extern "C" __global__ void compress(u64 nl, const idx* nptr, const idx* dp, const idx* op,
    const gidx* tg, const double* w, const idx* len, const idx* out_ptr, gidx* oc, double* ov) {
  LOOP(n, nl) {
    idx base = dp[nptr[n]] + op[nptr[n]], q = out_ptr[n];
    for (idx e = base; e < base + len[n]; e++) if (w[e] >= 0.0) { oc[q] = tg[e]; ov[q++] = w[e]; }
  } }

// Entry t of row i of a matrix in global column order: off-diagonal columns below the owned
// ones (lo of them), the owned ones, then the other off-diagonal ones.
struct Row { const idx *dc, *oc; const double *dv, *ov; const gidx* ga; gidx cs; idx d0, nd, o0, no, lo; };
__device__ __forceinline__ Row row_of(u64 i, const idx* dp, const idx* dc, const double* dv,
    const idx* op, const idx* oc, const double* ov, const gidx* ga, gidx cs) {
  Row r; r.dc = dc; r.oc = oc; r.dv = dv; r.ov = ov; r.ga = ga; r.cs = cs;
  r.d0 = dp[i]; r.nd = dp[i + 1] - r.d0; r.o0 = op[i]; r.no = op[i + 1] - r.o0;
  idx a = 0, b = r.no;
  while (a < b) { idx m = a + (b - a) / 2; if (ga[oc[r.o0 + m]] < cs) a = m + 1; else b = m; }
  r.lo = a;
  return r;
}
__device__ __forceinline__ void entry(const Row& r, idx t, gidx* c, double* v) {
  if (t < r.lo) { idx p = r.o0 + t; *c = r.ga[r.oc[p]]; *v = r.ov[p]; }
  else if (t < r.lo + r.nd) { idx p = r.d0 + t - r.lo; *c = r.cs + r.dc[p]; *v = r.dv[p]; }
  else { idx p = r.o0 + t - r.nd; *c = r.ga[r.oc[p]]; *v = r.ov[p]; }
}

// The rows of max(A, B) over the union of their patterns: counts, or with out_ptr the rows.
#define MAT(X) const idx* X##dp, const idx* X##dc, const double* X##dv, const idx* X##op, \
    const idx* X##oc, const double* X##ov, const gidx* X##ga
extern "C" __global__ void merge_max(u64 n, gidx cs, MAT(a), MAT(b), const idx* out_ptr,
    gidx* outc, double* outv, idx* count) {
  LOOP(i, n) {
    Row ra = row_of(i, adp, adc, adv, aop, aoc, aov, aga, cs);
    Row rb = row_of(i, bdp, bdc, bdv, bop, boc, bov, bga, cs);
    idx la = ra.nd + ra.no, lb = rb.nd + rb.no, x = 0, y = 0, q = 0;
    idx at = out_ptr ? out_ptr[i] : 0;
    gidx ca, cb; double va, vb;
    while (x < la || y < lb) {
      if (x < la) entry(ra, x, &ca, &va);
      if (y < lb) entry(rb, y, &cb, &vb);
      gidx c; double v;
      if (y >= lb || (x < la && ca < cb)) { c = ca; v = va; x++; }
      else if (x >= la || cb < ca) { c = cb; v = vb; y++; }
      else { c = ca; v = fmax(va, vb); x++; y++; }
      if (out_ptr) { outc[at + q] = c; outv[at + q] = v; }
      q++;
    }
    if (!out_ptr) count[i] = q;
  } }

#define STRONG(v) ((v) >= theta)

// UNDECIDED for nodes with strong couplings, else ISOLATED.
extern "C" __global__ void agg_init(u64 nl, const idx* dp, const double* dv, const idx* op,
    const double* ov, double theta, double* state) {
  LOOP(i, nl) {
    int strong = 0;
    for (idx p = dp[i]; p < dp[i + 1] && !strong; p++) strong = STRONG(dv[p]);
    for (idx p = op[i]; p < op[i + 1] && !strong; p++) strong = STRONG(ov[p]);
    state[i] = dbl(strong ? UNDECIDED : ISOLATED);
  } }

// Adds the number of x equal to v to count.
extern "C" __global__ void count_eq(u64 n, const double* x, u64 v, u64* count) {
  u64 mine = 0;
  LOOP(i, n) mine += bits(x[i]) == v;
  add_count(count, mine);
}

// The priorities of undecided nodes, else 0.
extern "C" __global__ void undecided_priority(u64 nl, gidx start, const double* state,
    double* m) {
  LOOP(i, nl) m[i] = dbl(bits(state[i]) == UNDECIDED ? priority(start + (gidx)i) : 0ULL);
}

// The largest value over each node and its strong neighbors.
extern "C" __global__ void spread(u64 nl, const idx* dp, const idx* dc, const double* dv,
    const idx* op, const idx* oc, const double* ov, double theta, const double* own,
    const double* ghost, double* out) {
  LOOP(i, nl) {
    u64 m = bits(own[i]);
    for (idx p = dp[i]; p < dp[i + 1]; p++) if (STRONG(dv[p])) { u64 x = bits(own[dc[p]]); if (x > m) m = x; }
    for (idx p = op[i]; p < op[i + 1]; p++) if (STRONG(ov[p])) { u64 x = bits(ghost[oc[p]]); if (x > m) m = x; }
    out[i] = dbl(m);
  } }

// Undecided nodes whose priority is the largest around become roots.
extern "C" __global__ void make_roots(u64 nl, gidx start, double* state, const double* m) {
  LOOP(i, nl) if (bits(state[i]) == UNDECIDED && bits(m[i]) == priority(start + (gidx)i))
    state[i] = dbl(ROOT);
}

// 1 at roots, else 0.
extern "C" __global__ void at_roots(u64 nl, const double* state, double* near) {
  LOOP(i, nl) near[i] = dbl(bits(state[i]) == ROOT ? 1ULL : 0ULL);
}

// Undecided nodes near a root are removed.
extern "C" __global__ void remove_near(u64 nl, double* state, const double* near) {
  LOOP(i, nl) if (bits(state[i]) == UNDECIDED && bits(near[i]) == 1ULL) state[i] = dbl(REMOVED);
}

// Roots form aggregates with the removed nodes next to them.
extern "C" __global__ void assign(u64 nl, gidx start, const idx* dp, const idx* dc,
    const double* dv, const idx* op, const idx* oc, const double* ov, double theta,
    const double* state, const double* gstate, const gidx* ga, double* agg) {
  LOOP(i, nl) {
    u64 a = NONE, s = bits(state[i]);
    if (s == ROOT) a = (u64)(start + (gidx)i);
    else if (s == REMOVED) {
      for (idx p = dp[i]; p < dp[i + 1] && a == NONE; p++)
        if (STRONG(dv[p]) && bits(state[dc[p]]) == ROOT) a = (u64)(start + dc[p]);
      for (idx p = op[i]; p < op[i + 1] && a == NONE; p++)
        if (STRONG(ov[p]) && bits(gstate[oc[p]]) == ROOT) a = (u64)ga[oc[p]];
    }
    agg[i] = dbl(a);
  } }

// Nodes without an aggregate join that of the neighbor they couple to most strongly (ties to
// the lower aggregate), over strong couplings, or with weak all couplings and every node.
extern "C" __global__ void join(u64 nl, gidx cs, const idx* dp, const idx* dc, const double* dv,
    const idx* op, const idx* oc, const double* ov, const gidx* ga, double theta, int weak,
    const double* state, const double* agg, const double* gagg, double* out) {
  LOOP(i, nl) {
    u64 mine = bits(agg[i]);
    out[i] = agg[i];
    if (mine != NONE || (!weak && bits(state[i]) == ISOLATED)) continue;
    Row r = row_of(i, dp, dc, dv, op, oc, ov, ga, cs);
    int found = 0; double best = 0.0; u64 ba = 0;
    for (idx t = 0; t < r.nd + r.no; t++) {
      gidx c; double w; entry(r, t, &c, &w);
      if (weak ? w < 0.0 : !STRONG(w)) continue;
      u64 a = (t >= r.lo && t < r.lo + r.nd) ? bits(agg[c - cs]) : bits(gagg[r.oc[r.o0 + (t < r.lo ? t : t - r.nd)]]);
      if (a == NONE) continue;
      int better = !found;
      if (found) {
        int tie = fabs(w - best) <= TIE * fmax(w, best);
        better = (w > best && !tie) || (tie && (weak ? (long long)a < (long long)ba : a < ba));
      }
      if (better) { found = 1; best = w; ba = a; }
    }
    if (found) out[i] = dbl(ba);
  } }

// Each node's aggregate: -1 for isolated nodes, itself for those left over.
extern "C" __global__ void finish(u64 nl, gidx start, const double* state, double* agg) {
  LOOP(i, nl) {
    if (bits(state[i]) == ISOLATED) agg[i] = dbl(NONE);
    else if (bits(agg[i]) == NONE) agg[i] = dbl((u64)(start + (gidx)i));
  } }

// Adds the number of roots (nodes in their own aggregate) and of aggregated nodes.
extern "C" __global__ void count_aggregates(u64 nl, gidx start, const double* agg, u64* count) {
  u64 roots = 0, members = 0;
  LOOP(i, nl) {
    long long a = (long long)bits(agg[i]);
    roots += a == start + (gidx)i;
    members += a >= 0;
  }
  add_count(count, roots);
  add_count(count + 1, members);
}

// Each node's aggregate's local root, or -1 when another process owns it or there is none;
// counts the local members of each root, and the leaves with roots elsewhere.
extern "C" __global__ void local_roots(u64 nl, gidx start, const double* agg, idx* root,
    idx* members, u64* remote) {
  LOOP(i, nl) {
    long long a = (long long)bits(agg[i]);
    root[i] = -1;
    if (a >= start && a < start + (gidx)nl) { root[i] = (idx)(a - start); atomicAdd(&members[a - start], 1); }
    else if (a >= 0) atomicAdd(remote, 1ULL);
  } }

// Lists each root's local members at its offset, then sorts each list.
extern "C" __global__ void place_members(u64 nl, const idx* root, const idx* offs, idx* fill,
    idx* list) {
  LOOP(i, nl) if (root[i] >= 0) list[offs[root[i]] + atomicAdd(&fill[root[i]], 1)] = (idx)i;
}
extern "C" __global__ void sort_members(u64 nl, const idx* offs, idx* list) {
  LOOP(r, nl) {
    for (idx a = offs[r] + 1; a < offs[r + 1]; a++) {
      idx v = list[a], b = a;
      while (b > offs[r] && list[b - 1] > v) { list[b] = list[b - 1]; b--; }
      list[b] = v;
    }
  } }

// The Gram matrix of each leaf's rows of the near-null space b times its m (k by k).
extern "C" __global__ void gram(u64 nl, int k, const idx* nptr, const double* b,
    const double* agg, const double* m, double* g) {
  LOOP(n, nl) {
    int kk = k * k;
    double* gn = g + n * kk;
    const double* mn = m + n * kk;
    for (int e = 0; e < kk; e++) gn[e] = 0.0;
    if ((long long)bits(agg[n]) < 0) continue;
    double q[KMAX];
    for (idx row = nptr[n]; row < nptr[n + 1]; row++) {
      const double* br = b + (u64)row * k;
      for (int j = 0; j < k; j++) { double s = 0.0; for (int i = 0; i < k; i++) s += br[i] * mn[i * k + j]; q[j] = s; }
      for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) gn[i * k + j] += q[i] * q[j];
    }
  } }

// Each root's sum of its local members' Gram matrices, in node order.
extern "C" __global__ void root_sums(u64 nl, int k, const idx* offs, const idx* list,
    const double* g, double* sums) {
  LOOP(r, nl) {
    int kk = k * k;
    for (int e = 0; e < kk; e++) {
      double s = 0.0;
      for (idx a = offs[r]; a < offs[r + 1]; a++) s += g[(u64)list[a] * kk + e];
      sums[r * kk + e] = s;
    }
  } }

// c = a b for k by k row-major matrices, as aggregation.rs's matmul.
__device__ void matmul(const double* a, const double* b, int k, double* c) {
  for (int e = 0; e < k * k; e++) c[e] = 0.0;
  for (int i = 0; i < k; i++)
    for (int l = 0; l < k; l++) {
      double x = a[i * k + l];
      if (x != 0.0) for (int j = 0; j < k; j++) c[i * k + j] += x * b[l * k + j];
    }
}

// For each root, orthonormalizes its Gram matrix as aggregation.rs's orthonormalize and updates
// m = m m2 and r = r2 r; rank is the number of directions.
extern "C" __global__ void orthonormalize(u64 nl, gidx start, int k, const double* agg,
    const double* sums, double* rm, double* rr, idx* rank) {
  LOOP(n, nl) {
    if ((long long)bits(agg[n]) != start + (gidx)n) continue;
    int kk = k * k;
    const double* g = sums + n * kk;
    double scale[KMAX], u[KMAX * KMAX], m2[KMAX * KMAX], r2[KMAX * KMAX], t[KMAX * KMAX];
    int pivot[KMAX], np = 0;
    for (int i = 0; i < k; i++) { double d = g[i * k + i]; scale[i] = d > 0.0 ? sqrt(d) : 0.0; }
    for (int e = 0; e < kk; e++) { u[e] = 0.0; m2[e] = 0.0; r2[e] = 0.0; }
    for (int j = 0; j < k; j++) {
      if (!(scale[j] > 0.0)) continue;
      for (int l = 0; l < np; l++) {
        int c = pivot[l];
        double dot = 0.0;
        for (int q = 0; q < l; q++) dot += u[q * k + c] * u[q * k + j];
        u[l * k + j] = (g[c * k + j] / (scale[c] * scale[j]) - dot) / u[l * k + c];
      }
      double sum = 0.0;
      for (int l = 0; l < np; l++) sum += u[l * k + j] * u[l * k + j];
      double rest = g[j * k + j] / (scale[j] * scale[j]) - sum;
      if (rest > 1e-12) { u[np * k + j] = sqrt(rest); pivot[np++] = j; }
    }
    for (int c = 0; c < np; c++)
      for (int a = c; a >= 0; a--) {
        double sum = 0.0;
        for (int b = a + 1; b <= c; b++) sum += u[a * k + pivot[b]] * m2[pivot[b] * k + c] * scale[pivot[b]];
        double rhs = a == c ? 1.0 : 0.0;
        m2[pivot[a] * k + c] = (rhs - sum) / u[a * k + pivot[a]] / scale[pivot[a]];
      }
    for (int l = 0; l < np; l++) for (int i = 0; i < k; i++) r2[l * k + i] = u[l * k + i] * scale[i];
    double* m = rm + n * kk;
    double* r = rr + n * kk;
    int zero = 1;
    for (int e = 0; e < kk; e++) zero = zero && m[e] == 0.0;
    double m1[KMAX * KMAX];
    for (int e = 0; e < kk; e++) m1[e] = zero ? (e / k == e % k ? 1.0 : 0.0) : m[e];
    matmul(m1, m2, k, t);
    for (int e = 0; e < kk; e++) m[e] = t[e];
    for (int e = 0; e < kk; e++) m1[e] = r[e];
    matmul(r2, m1, k, t);
    for (int e = 0; e < kk; e++) r[e] = t[e];
    rank[n] = np;
  } }

// Leaves with local roots take their root's m.
extern "C" __global__ void root_to_leaves(u64 nl, int k, const idx* root, const double* rm,
    double* m) {
  LOOP(n, nl) if (root[n] >= 0) { int kk = k * k; for (int e = 0; e < kk; e++) m[n * kk + e] = rm[(u64)root[n] * kk + e]; }
}

// Writes block entries of `x` (width w) to the listed nodes.
extern "C" __global__ void scatter_blocks(u64 m, int w, const idx* nodes, const double* x,
    double* out) {
  LOOP(j, m) for (int e = 0; e < w; e++) out[(u64)nodes[j] * w + e] = x[j * w + e];
}

// Gathers block entries (width w) of the listed nodes.
extern "C" __global__ void gather_blocks(u64 m, int w, const idx* nodes, const double* x,
    double* out) {
  LOOP(j, m) for (int e = 0; e < w; e++) out[j * w + e] = x[(u64)nodes[j] * w + e];
}

// The coarse near-null space: each root's first rank rows of r at its coarse rows.
extern "C" __global__ void coarse_b(u64 nl, gidx start, int k, const double* agg,
    const idx* place, const idx* rank, const double* rr, double* cb) {
  LOOP(n, nl) {
    if ((long long)bits(agg[n]) != start + (gidx)n) continue;
    for (int e = 0; e < rank[n] * k; e++) cb[(u64)place[n] * k + e] = rr[n * k * k + e];
  } }

// Each leaf's first coarse column and number of them, from its local root.
extern "C" __global__ void leaf_place(u64 nl, gidx cstart, const idx* root, const idx* place,
    const idx* rank, gidx* first, idx* count) {
  LOOP(n, nl) if (root[n] >= 0) { first[n] = cstart + place[root[n]]; count[n] = rank[root[n]]; }
}

// The rows of the tentative interpolation: b times the node's m, at its coarse columns.
#define TENTATIVE(S, T) \
extern "C" __global__ void tentative_##S(u64 nl, int k, const idx* nptr, const double* b, \
    const double* m, const gidx* first, const idx* count, idx* lens, gidx* cols, T* vals) { \
  LOOP(n, nl) { \
    const double* mn = m + n * k * k; \
    for (idx row = nptr[n]; row < nptr[n + 1]; row++) { \
      const double* br = b + (u64)row * k; \
      int c = count[n]; \
      for (int j = 0; j < c; j++) { \
        double v = 0.0; \
        for (int i = 0; i < k; i++) v += br[i] * mn[i * k + j]; \
        cols[(u64)row * k + j] = first[n] + j; vals[(u64)row * k + j] = (T)v; \
      } \
      lens[row] = c; \
    } \
  } }
TENTATIVE(s, float)
TENTATIVE(d, double)

// (I - omega D^-1 A) p0 in place in the values of A p0, row by row: the rows of A p0 scaled by
// -omega / d (0 for d = 0), and p0's entries added; missing counts p0's entries not in A p0.
#define SMOOTH(S, T) \
extern "C" __global__ void smooth_##S(u64 n, T omega, const T* d, int scale, const idx* adp, \
    const idx* adc, T* adv, const idx* aop, const idx* aoc, T* aov, const gidx* aga, u64 ang, \
    const idx* pdp, const idx* pdc, const T* pdv, const idx* pop, const idx* poc, \
    const T* pov, const gidx* pga, u64* missing) { \
  LOOP(i, n) { \
    if (scale) { \
      T w = d[i] == (T)0 ? (T)0 : -omega / d[i]; \
      for (idx p = adp[i]; p < adp[i + 1]; p++) adv[p] *= w; \
      for (idx p = aop[i]; p < aop[i + 1]; p++) aov[p] *= w; \
    } \
    for (idx p = pdp[i]; p < pdp[i + 1]; p++) { \
      idx lo = adp[i], hi = adp[i + 1], c = pdc[p]; \
      while (lo < hi) { idx m = lo + (hi - lo) / 2; if (adc[m] < c) lo = m + 1; else hi = m; } \
      if (lo < adp[i + 1] && adc[lo] == c) adv[lo] += pdv[p]; else atomicAdd(missing, 1ULL); \
    } \
    for (idx p = pop[i]; p < pop[i + 1]; p++) { \
      gidx g = pga[poc[p]]; u64 a = 0, b = ang; \
      while (a < b) { u64 m = a + (b - a) / 2; if (aga[m] < g) a = m + 1; else b = m; } \
      if (a == ang || aga[a] != g) { atomicAdd(missing, 1ULL); continue; } \
      idx lo = aop[i], hi = aop[i + 1], c = (idx)a; \
      while (lo < hi) { idx m = lo + (hi - lo) / 2; if (aoc[m] < c) lo = m + 1; else hi = m; } \
      if (lo < aop[i + 1] && aoc[lo] == c) aov[lo] += pov[p]; else atomicAdd(missing, 1ULL); \
    } \
  } }
SMOOTH(s, float)
SMOOTH(d, double)

// The node-block form of the scaling: each node's rows of a block, which must have one length,
// become -omega times its inverse block times them; scratch has the block's size.
#define BLOCK_SCALE(S, T) \
extern "C" __global__ void block_scale_##S(u64 nn, T omega, const idx* nptr, const u64* offset, \
    const T* inverse, const idx* rp, T* v, T* scratch, u64* missing) { \
  LOOP(n, nn) { \
    idx r0 = nptr[n], r1 = nptr[n + 1], k = r1 - r0, len = rp[r0 + 1] - rp[r0]; \
    int same = 1; \
    for (idx r = r0; r < r1; r++) same = same && rp[r + 1] - rp[r] == len; \
    if (!same) { atomicAdd(missing, 1ULL); continue; } \
    const T* inv = inverse + offset[n]; \
    T* s = scratch + rp[r0]; \
    for (idx e = 0; e < k * len; e++) s[e] = (T)0; \
    for (idx r = 0; r < k; r++) \
      for (idx q = 0; q < k; q++) { \
        T f = -omega * inv[r * k + q]; \
        for (idx e = 0; e < len; e++) s[r * len + e] += f * v[rp[r0 + q] + e]; \
      } \
    for (idx e = 0; e < k * len; e++) v[rp[r0] + e] = s[e]; \
  } }
BLOCK_SCALE(s, float)
BLOCK_SCALE(d, double)
"#;

fn source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let idx = if size_of::<LocalIndex>() == 4 {
            "int"
        } else {
            "long long"
        };
        format!("{HEADER}typedef {idx} idx;\n#define TIE {TIE:e}\n{KERNELS}")
    })
}

fn p<T: Copy + Default + 'static>(a: &DeviceArray<T>) -> KernelArg {
    KernelArg::U64(a.ptr())
}

fn u(v: usize) -> KernelArg {
    KernelArg::U64(v as u64)
}

fn g(v: GlobalIndex) -> KernelArg {
    KernelArg::U64(v as u64)
}

fn vp(v: &Vector<f64>) -> KernelArg {
    KernelArg::U64(v.device_ptr().expect("a vector in CUDA memory"))
}

fn vpm(v: &mut Vector<f64>) -> KernelArg {
    KernelArg::U64(v.device_ptr_mut().expect("a vector in CUDA memory"))
}

/// A block's three arrays as kernel arguments.
fn block(b: &DeviceBlock) -> [KernelArg; 3] {
    [
        KernelArg::U64(b.rowptr),
        KernelArg::U64(b.cols),
        KernelArg::U64(b.values),
    ]
}

/// Launches `kernel` over `len` threads.
///
/// # Safety
///
/// As [`launch`].
unsafe fn run(cuda: &Cuda, kernel: &str, len: usize, args: &[KernelArg]) -> Result<()> {
    // SAFETY: the caller's.
    unsafe { launch(cuda, MODULE, source(), kernel, len, args) }
}

/// The values of a device counter of `n` entries.
fn counter(cuda: &Arc<Cuda>, n: usize) -> Result<DeviceArray<u64>> {
    DeviceArray::zeros(cuda, n)
}

fn read<T: Copy + Default + 'static>(a: &DeviceArray<T>) -> Result<Vec<T>> {
    let mut v = vec![T::default(); a.len()];
    a.copy_to_host(&mut v)?;
    Ok(v)
}

/// Whether smoothed aggregation can form `a`'s levels in CUDA memory.
pub(super) fn applies<T: Scalar>(a: &CsrMat<T>, k: usize) -> bool {
    a.comm().device().cuda().is_some() && matches!(suffix::<T>(), Some('s' | 'd')) && k <= KMAX
}

/// Coarsens one level in CUDA memory, as the host's `coarsen`. Collective.
#[allow(clippy::type_complexity)]
pub(super) fn coarsen<T: Scalar>(
    a: &CsrMat<T>,
    nodes: &Nodes<T>,
    k: usize,
    level: usize,
    wide: bool,
    blocks: bool,
) -> Result<Option<(CsrMat<T>, Nodes<T>, f64)>> {
    let comm = a.comm();
    let cuda = comm.device().cuda().expect("checked by applies").clone();
    let nl = nodes.ptr.len().saturating_sub(1);
    let node_layout = Layout::from_local(comm, nl)?;
    let nptr = DeviceArray::from_host(&cuda, &local(&nodes.ptr))?;
    let graph = {
        let _e = log_event!("SAGraph");
        graph(&cuda, a, &nodes.ptr, &nptr, &node_layout)?
    };
    let mut theta = THETA * 0.5_f64.powi(level as i32);
    let mut radius = 1;
    if wide {
        let edges = comm.all_reduce(graph.local_nnz() as u64, ReduceOp::Sum)?;
        let total = comm.all_reduce(nl as u64, ReduceOp::Sum)?;
        if edges as f64 > WIDE_STENCIL * total as f64 {
            radius = 2;
        }
    }
    let agg = loop {
        let _e = log_event!("SAAggregate");
        let (agg, roots, members) = aggregate(&cuda, &graph, theta, radius)?;
        if roots == 0 && theta == 0.0 {
            return Ok(None);
        }
        if roots > 0 && (theta == 0.0 || members as f64 >= MIN_NODES_PER_AGGREGATE * roots as f64) {
            break join(&cuda, &graph, -1.0, true, None, agg)?;
        }
        theta = if theta > THETA * 1e-3 {
            theta / 4.0
        } else {
            0.0
        };
    };
    let (p0, coarse) = {
        let _e = log_event!("SATentative");
        tentative(&cuda, a, nodes, &nptr, k, &node_layout, &agg)?
    };
    let jacobi = chebyshev::jacobi(a, blocks)?;
    let emax = {
        let _e = log_event!("SAEstimate");
        chebyshev::estimate(a, &jacobi, ESTIMATE_STEPS, None)?
    };
    let p = {
        let _e = log_event!("SASmooth");
        let node_blocks = match &jacobi {
            chebyshev::LevelJacobi::Blocks(b) => Some(b),
            _ => None,
        };
        smooth(&cuda, a, &p0, 4.0 / (3.0 * emax), node_blocks)?
    };
    let (p, coarse) = reduce_processes(p, coarse, k)?;
    Ok(Some((p, coarse, emax)))
}

fn local(v: &[usize]) -> Vec<LocalIndex> {
    v.iter().map(|&x| x as LocalIndex).collect()
}

/// The symmetrized strength graph of the nodes, as a matrix on the node layout without its
/// diagonal. Collective.
fn graph<T: Scalar>(
    cuda: &Arc<Cuda>,
    a: &CsrMat<T>,
    ptr: &[usize],
    nptr: &DeviceArray<LocalIndex>,
    node_layout: &Arc<Layout>,
) -> Result<CsrMat<f64>> {
    let s = suffix::<T>().expect("checked by applies");
    let nl = ptr.len().saturating_sub(1);
    let (nstart, nend) = (node_layout.start(), node_layout.end());
    let n = a.rows().local_size();
    let mut row_node = vec![0 as LocalIndex; n];
    for k in 0..nl {
        row_node[ptr[k]..ptr[k + 1]].fill(k as LocalIndex);
    }
    // Each ghost column's node, from its owner.
    let owned: Vec<f64> = row_node
        .iter()
        .map(|&k| (nstart + k as GlobalIndex) as f64)
        .collect();
    let owned = Vector::from_vec(a.cols(), owned)?;
    let mut ghost_node = DeviceArray::<f64>::zeros(cuda, a.garray().len())?;
    a.column_sf()
        .bcast_device_begin(&owned, &mut SfDeviceBuffers::default())?
        .end(&mut ghost_node)?;
    let row_node = DeviceArray::from_host(cuda, &row_node)?;
    let nnz = a.local_nnz();
    let tg = DeviceArray::<GlobalIndex>::zeros(cuda, nnz)?;
    let w = DeviceArray::<f64>::zeros(cuda, nnz)?;
    let len = DeviceArray::<LocalIndex>::zeros(cuda, nl)?;
    let dg = DeviceArray::<f64>::zeros(cuda, nl)?;
    let (rowptr, cols, vals) = a.with_device_blocks(|d, o| {
        let [dp, dc, dv] = block(d);
        let [op, oc, ov] = block(o);
        // SAFETY: pairs_S reads each node's rows of both blocks, the row and ghost maps at their
        // columns, and writes each node's segment of the entries, which its rows' offsets bound.
        unsafe {
            run(
                cuda,
                &format!("pairs_{s}"),
                nl,
                &[
                    u(nl),
                    p(nptr),
                    g(nstart),
                    p(&row_node),
                    p(&ghost_node),
                    dp,
                    dc,
                    dv,
                    op,
                    oc,
                    ov,
                    p(&tg),
                    p(&w),
                    p(&len),
                    p(&dg),
                ],
            )?
        };
        let out = DeviceArray::<GlobalIndex>::zeros(cuda, o.nnz)?;
        let count = counter(cuda, 1)?;
        // SAFETY: offproc reads the segments written above and appends at most the
        // off-diagonal block's entries to out.
        unsafe {
            run(
                cuda,
                "offproc",
                nl,
                &[
                    u(nl),
                    p(nptr),
                    dp,
                    op,
                    p(&tg),
                    p(&len),
                    g(nstart),
                    g(nend),
                    p(&out),
                    p(&count),
                ],
            )?
        };
        let m = read(&count)?[0] as usize;
        let mut ghosts = read(&out)?;
        ghosts.truncate(m);
        ghosts.sort_unstable();
        ghosts.dedup();
        let dgv = Vector::from_vec(node_layout, read(&dg)?)?;
        let mut gdg = DeviceArray::<f64>::zeros(cuda, ghosts.len())?;
        Sf::from_global_indices(node_layout, &ghosts)?
            .bcast_device_begin(&dgv, &mut SfDeviceBuffers::default())?
            .end(&mut gdg)?;
        let gd = DeviceArray::from_host(cuda, &ghosts)?;
        let valid = DeviceArray::<LocalIndex>::zeros(cuda, nl)?;
        // SAFETY: strength reads the segments, the norms of owned nodes and of the ghosts it
        // finds in gd, and writes the segments' strengths and valid[0..nl].
        unsafe {
            run(
                cuda,
                "strength",
                nl,
                &[
                    u(nl),
                    p(nptr),
                    dp,
                    op,
                    p(&tg),
                    p(&w),
                    p(&len),
                    g(nstart),
                    g(nend),
                    p(&dg),
                    p(&gdg),
                    p(&gd),
                    u(ghosts.len()),
                    p(&valid),
                ],
            )?
        };
        let (rowptr, total) = exclusive_scan(cuda, &valid)?;
        let cols = DeviceArray::<GlobalIndex>::zeros(cuda, total)?;
        let vals = DeviceArray::<f64>::zeros(cuda, total)?;
        // SAFETY: compress reads the segments and writes each node's strengths at its offset.
        unsafe {
            run(
                cuda,
                "compress",
                nl,
                &[
                    u(nl),
                    p(nptr),
                    dp,
                    op,
                    p(&tg),
                    p(&w),
                    p(&len),
                    p(&rowptr),
                    p(&cols),
                    p(&vals),
                ],
            )?
        };
        Ok((rowptr, cols, vals))
    })?;
    // SAFETY: the offsets of the counts, and columns sorted and distinct in each node's segment.
    let rows = unsafe { DeviceRows::compressed(rowptr, cols, vals)? };
    let s0 = CsrMat::from_device_rows(node_layout, node_layout, &rows)?;
    let s0t = s0.transpose()?;
    merge_max(cuda, &s0, &s0t)
}

/// `max(a, b)` over the union of the patterns of two matrices with one layout. Collective.
fn merge_max(cuda: &Arc<Cuda>, a: &CsrMat<f64>, b: &CsrMat<f64>) -> Result<CsrMat<f64>> {
    let n = a.rows().local_size();
    let cs = a.cols().start();
    let (aga, bga) = (
        DeviceArray::from_host(cuda, a.garray())?,
        DeviceArray::from_host(cuda, b.garray())?,
    );
    let counts = DeviceArray::<LocalIndex>::zeros(cuda, n)?;
    let launch_merge = |out: Option<(
        &DeviceArray<LocalIndex>,
        &DeviceArray<GlobalIndex>,
        &DeviceArray<f64>,
    )>| {
        a.with_device_blocks(|ad, ao| {
            b.with_device_blocks(|bd, bo| {
                let mut args = vec![u(n), g(cs)];
                args.extend(block(ad));
                args.extend(block(ao));
                args.push(p(&aga));
                args.extend(block(bd));
                args.extend(block(bo));
                args.push(p(&bga));
                match out {
                    Some((ptr, c, v)) => args.extend([p(ptr), p(c), p(v), KernelArg::U64(0)]),
                    None => args.extend([
                        KernelArg::U64(0),
                        KernelArg::U64(0),
                        KernelArg::U64(0),
                        p(&counts),
                    ]),
                }
                // SAFETY: merge_max reads row i of both matrices and their garrays, and writes
                // the count of row i, or its merged entries at its offset.
                unsafe { run(cuda, "merge_max", n, &args) }
            })
        })
    };
    launch_merge(None)?;
    let (rowptr, total) = exclusive_scan(cuda, &counts)?;
    let cols = DeviceArray::<GlobalIndex>::zeros(cuda, total)?;
    let vals = DeviceArray::<f64>::zeros(cuda, total)?;
    launch_merge(Some((&rowptr, &cols, &vals)))?;
    // SAFETY: the offsets of the counts, and the merged columns increase in each row.
    let rows = unsafe { DeviceRows::compressed(rowptr, cols, vals)? };
    CsrMat::from_device_rows(a.rows(), a.cols(), &rows)
}

/// A vector of node states and its ghosts, exchanged through the graph's star forest.
struct States<'a> {
    graph: &'a CsrMat<f64>,
    own: Vector<f64>,
    ghost: DeviceArray<f64>,
    buffers: SfDeviceBuffers<f64>,
}

impl<'a> States<'a> {
    fn new(cuda: &Arc<Cuda>, graph: &'a CsrMat<f64>) -> Result<Self> {
        Ok(States {
            graph,
            own: Vector::new(graph.rows()),
            ghost: DeviceArray::zeros(cuda, graph.garray().len())?,
            buffers: SfDeviceBuffers::default(),
        })
    }

    fn exchange(&mut self) -> Result<()> {
        self.graph
            .column_sf()
            .bcast_device_begin(&self.own, &mut self.buffers)?
            .end(&mut self.ghost)
    }
}

/// The number of owned entries of `x` with bits `v`, summed over the processes.
fn count_global(
    cuda: &Arc<Cuda>,
    comm: &oxpetsc_core::Comm,
    x: &Vector<f64>,
    v: u64,
) -> Result<u64> {
    let n = x.layout().local_size();
    let c = counter(cuda, 1)?;
    // SAFETY: count_eq reads x[0..n] and adds to c[0].
    unsafe {
        run(
            cuda,
            "count_eq",
            n,
            &[u(n), vp(x), KernelArg::U64(v), p(&c)],
        )?
    };
    comm.all_reduce(read(&c)?[0], ReduceOp::Sum)
}

const UNDECIDED: u64 = 0;

/// Aggregates the nodes over couplings of strength at least `theta`, as the host's
/// `aggregate`: each owned node's aggregate (bits of its root's global number, or -1), the
/// number of aggregates, and the number of aggregated nodes. Collective.
fn aggregate(
    cuda: &Arc<Cuda>,
    graph: &CsrMat<f64>,
    theta: f64,
    radius: usize,
) -> Result<(Vector<f64>, u64, u64)> {
    let comm = graph.comm();
    let nl = graph.rows().local_size();
    let start = graph.rows().start();
    let ga = DeviceArray::from_host(cuda, graph.garray())?;
    let mut state = States::new(cuda, graph)?;
    let mut m = States::new(cuda, graph)?;
    let mut scratch = Vector::new(graph.rows());
    graph.with_device_blocks(|d, o| {
        // SAFETY: agg_init reads the rows of both blocks and writes state[0..nl].
        unsafe {
            run(
                cuda,
                "agg_init",
                nl,
                &[
                    u(nl),
                    KernelArg::U64(d.rowptr),
                    KernelArg::U64(d.values),
                    KernelArg::U64(o.rowptr),
                    KernelArg::U64(o.values),
                    KernelArg::F64(theta),
                    vpm(&mut state.own),
                ],
            )
        }
    })?;
    state.exchange()?;
    // The largest value within distance 1 of each node, `times` times over.
    let spread = |v: &mut States<'_>, scratch: &mut Vector<f64>, times: usize| -> Result<()> {
        for _ in 0..times {
            graph.with_device_blocks(|d, o| {
                let mut args = vec![u(nl)];
                args.extend(block(d));
                args.extend(block(o));
                args.extend([KernelArg::F64(theta), vp(&v.own), p(&v.ghost), vpm(scratch)]);
                // SAFETY: spread reads the rows of both blocks, the owned and ghost values at
                // their columns, and writes scratch[0..nl].
                unsafe { run(cuda, "spread", nl, &args) }
            })?;
            std::mem::swap(&mut v.own, scratch);
            v.exchange()?;
        }
        Ok(())
    };
    while count_global(cuda, comm, &state.own, UNDECIDED)? > 0 {
        // SAFETY: (the launches below) each kernel reads and writes the nl owned entries of
        // the vectors it is given.
        unsafe {
            run(
                cuda,
                "undecided_priority",
                nl,
                &[u(nl), g(start), vp(&state.own), vpm(&mut m.own)],
            )?
        };
        m.exchange()?;
        spread(&mut m, &mut scratch, 2 * radius)?;
        // SAFETY: as above.
        unsafe {
            run(
                cuda,
                "make_roots",
                nl,
                &[u(nl), g(start), vpm(&mut state.own), vp(&m.own)],
            )?
        };
        state.exchange()?;
        // SAFETY: as above.
        unsafe {
            run(
                cuda,
                "at_roots",
                nl,
                &[u(nl), vp(&state.own), vpm(&mut m.own)],
            )?
        };
        m.exchange()?;
        spread(&mut m, &mut scratch, 2 * radius)?;
        // SAFETY: as above.
        unsafe {
            run(
                cuda,
                "remove_near",
                nl,
                &[u(nl), vpm(&mut state.own), vp(&m.own)],
            )?
        };
        state.exchange()?;
    }
    // Roots take their neighbors, which no other root neighbors.
    let mut agg = Vector::new(graph.rows());
    graph.with_device_blocks(|d, o| {
        let mut args = vec![u(nl), g(start)];
        args.extend(block(d));
        args.extend(block(o));
        args.extend([
            KernelArg::F64(theta),
            vp(&state.own),
            p(&state.ghost),
            p(&ga),
            vpm(&mut agg),
        ]);
        // SAFETY: assign reads the rows of both blocks, the states at their columns, and
        // garray at the off-diagonal ones, and writes agg[0..nl].
        unsafe { run(cuda, "assign", nl, &args) }
    })?;
    let mut agg = Some(agg);
    for _ in 0..2 * radius - 1 {
        agg = Some(join(
            cuda,
            graph,
            theta,
            false,
            Some(&state.own),
            agg.take().expect("set"),
        )?);
    }
    let mut agg = agg.expect("set");
    // SAFETY: finish reads the states and writes agg[0..nl].
    unsafe {
        run(
            cuda,
            "finish",
            nl,
            &[u(nl), g(start), vp(&state.own), vpm(&mut agg)],
        )?
    };
    let c = counter(cuda, 2)?;
    // SAFETY: count_aggregates reads agg[0..nl] and adds to c[0] and c[1].
    unsafe {
        run(
            cuda,
            "count_aggregates",
            nl,
            &[u(nl), g(start), vp(&agg), p(&c)],
        )?
    };
    let mut counts = read(&c)?;
    comm.all_reduce_in_place(&mut counts, ReduceOp::Sum)?;
    Ok((agg, counts[0], counts[1]))
}

/// One round of joining: nodes without an aggregate join their strongest neighbor's, over
/// couplings of strength at least `theta`, or with `weak` over all couplings and every node.
/// Collective.
fn join(
    cuda: &Arc<Cuda>,
    graph: &CsrMat<f64>,
    theta: f64,
    weak: bool,
    state: Option<&Vector<f64>>,
    agg: Vector<f64>,
) -> Result<Vector<f64>> {
    let comm = graph.comm();
    let nl = graph.rows().local_size();
    if weak {
        // Only when some node coupling weakly has no aggregate.
        let none = count_global(cuda, comm, &agg, u64::MAX)?;
        if none == 0 {
            return Ok(agg);
        }
    }
    let ga = DeviceArray::from_host(cuda, graph.garray())?;
    let mut ghost = DeviceArray::<f64>::zeros(cuda, graph.garray().len())?;
    graph
        .column_sf()
        .bcast_device_begin(&agg, &mut SfDeviceBuffers::default())?
        .end(&mut ghost)?;
    let mut out = Vector::new(graph.rows());
    let cs = graph.cols().start();
    graph.with_device_blocks(|d, o| {
        let mut args = vec![u(nl), g(cs)];
        args.extend(block(d));
        args.extend(block(o));
        args.extend([
            p(&ga),
            KernelArg::F64(theta),
            KernelArg::I32(weak.into()),
            state.map_or(vp(&agg), vp),
            vp(&agg),
            p(&ghost),
            vpm(&mut out),
        ]);
        // SAFETY: join reads the rows of both blocks, the aggregates at their columns, and
        // garray at the off-diagonal ones, and writes out[0..nl].
        unsafe { run(cuda, "join", nl, &args) }
    })?;
    Ok(out)
}

/// Nodes whose aggregates other processes own: their numbers, aggregates, and a star forest
/// from the aggregates' roots to them.
struct RemoteLeaves {
    nodes: Vec<LocalIndex>,
    dev: DeviceArray<LocalIndex>,
    sf: Sf,
}

/// The tentative interpolation and the coarse nodes, as the host's `tentative`. Collective.
fn tentative<T: Scalar>(
    cuda: &Arc<Cuda>,
    a: &CsrMat<T>,
    nodes: &Nodes<T>,
    nptr: &DeviceArray<LocalIndex>,
    k: usize,
    node_layout: &Arc<Layout>,
    agg: &Vector<f64>,
) -> Result<(CsrMat<T>, Nodes<T>)> {
    let comm = a.comm();
    let s = suffix::<T>().expect("checked by applies");
    let nl = node_layout.local_size();
    let start = node_layout.start();
    let kk = k * k;
    let ki = KernelArg::I32(k as i32);
    // Each root's local members, in node order.
    let root = DeviceArray::<LocalIndex>::zeros(cuda, nl)?;
    let members = DeviceArray::<LocalIndex>::zeros(cuda, nl)?;
    let remote_count = counter(cuda, 1)?;
    // SAFETY: local_roots reads agg[0..nl] and writes root and members at owned nodes.
    unsafe {
        run(
            cuda,
            "local_roots",
            nl,
            &[
                u(nl),
                g(start),
                vp(agg),
                p(&root),
                p(&members),
                p(&remote_count),
            ],
        )?
    };
    let (offs, total) = exclusive_scan(cuda, &members)?;
    let list = DeviceArray::<LocalIndex>::zeros(cuda, total)?;
    let fill = DeviceArray::<LocalIndex>::zeros(cuda, nl)?;
    // SAFETY: place_members writes each leaf with a local root in that root's range of list,
    // whose size counts them; sort_members sorts each range.
    unsafe {
        run(
            cuda,
            "place_members",
            nl,
            &[u(nl), p(&root), p(&offs), p(&fill), p(&list)],
        )?;
        run(cuda, "sort_members", nl, &[u(nl), p(&offs), p(&list)])?;
    }
    // Leaves whose roots other processes own go through the host.
    let remote = if comm.all_reduce(read(&remote_count)?[0], ReduceOp::Sum)? > 0 {
        let mut aggs = vec![0.0; nl];
        agg.copy_to_host(&mut aggs)?;
        let (mut leaves, mut roots) = (Vec::new(), Vec::new());
        let (lo, hi) = (start, node_layout.end());
        for (n, &x) in aggs.iter().enumerate() {
            let r = x.to_bits() as i64;
            if r >= 0 && !(lo..hi).contains(&r) {
                leaves.push(n as LocalIndex);
                roots.push(r);
            }
        }
        Some(RemoteLeaves {
            dev: DeviceArray::from_host(cuda, &leaves)?,
            nodes: leaves,
            sf: Sf::from_global_indices(node_layout, &roots)?,
        })
    } else {
        None
    };
    let b: Vec<f64> = nodes.b.iter().map(|x| x.re().to_f64()).collect();
    let b = DeviceArray::from_host(cuda, &b)?;
    let identity: Vec<f64> = (0..kk)
        .map(|e| f64::from(u8::from(e / k.max(1) == e % k.max(1))))
        .collect();
    let leaf_m = DeviceArray::from_host(cuda, &identity.repeat(nl))?;
    let root_m = DeviceArray::<f64>::zeros(cuda, nl * kk)?;
    let root_r = DeviceArray::from_host(cuda, &identity.repeat(nl))?;
    let rank = DeviceArray::<LocalIndex>::zeros(cuda, nl)?;
    let contributions = DeviceArray::<f64>::zeros(cuda, nl * kk)?;
    let mut sums = DeviceArray::<f64>::zeros(cuda, nl * kk)?;
    let w = KernelArg::I32(kk as i32);
    for _ in 0..2 {
        // SAFETY: gram reads each node's rows of b and its m, and writes its contribution;
        // root_sums reads the members' contributions and writes each root's sum.
        unsafe {
            run(
                cuda,
                "gram",
                nl,
                &[
                    u(nl),
                    ki,
                    p(nptr),
                    p(&b),
                    vp(agg),
                    p(&leaf_m),
                    p(&contributions),
                ],
            )?;
            run(
                cuda,
                "root_sums",
                nl,
                &[u(nl), ki, p(&offs), p(&list), p(&contributions), p(&sums)],
            )?;
        }
        if let Some(r) = &remote {
            let m = r.nodes.len();
            let mine = DeviceArray::<f64>::zeros(cuda, m * kk)?;
            // SAFETY: gather_blocks reads the listed nodes' contributions and writes mine.
            unsafe {
                run(
                    cuda,
                    "gather_blocks",
                    m,
                    &[u(m), w, p(&r.dev), p(&contributions), p(&mine)],
                )?
            };
            let mut host = read(&sums)?;
            r.sf.reduce_blocks(&read(&mine)?, &mut host, kk, |x, v| *x += v)?;
            sums.copy_from_host(&host)?;
        }
        // SAFETY: orthonormalize reads each root's sum and updates its m, r, and rank;
        // root_to_leaves copies the m of local roots to their leaves.
        unsafe {
            run(
                cuda,
                "orthonormalize",
                nl,
                &[
                    u(nl),
                    g(start),
                    ki,
                    vp(agg),
                    p(&sums),
                    p(&root_m),
                    p(&root_r),
                    p(&rank),
                ],
            )?;
            run(
                cuda,
                "root_to_leaves",
                nl,
                &[u(nl), ki, p(&root), p(&root_m), p(&leaf_m)],
            )?;
        }
        if let Some(r) = &remote {
            let m = r.nodes.len();
            let mut got = vec![0.0; m * kk];
            r.sf.bcast_blocks(&read(&root_m)?, &mut got, kk)?;
            let got = DeviceArray::from_host(cuda, &got)?;
            // SAFETY: scatter_blocks writes the listed nodes' m.
            unsafe {
                run(
                    cuda,
                    "scatter_blocks",
                    m,
                    &[u(m), w, p(&r.dev), p(&got), p(&leaf_m)],
                )?
            };
        }
    }
    // Coarse rows: each owned aggregate's rank, in node order.
    let ranks = read(&rank)?;
    let aggs = {
        let mut v = vec![0.0; nl];
        agg.copy_to_host(&mut v)?;
        v
    };
    let is_root = |n: usize| aggs[n].to_bits() as i64 == start + n as GlobalIndex;
    let mut place = vec![0 as LocalIndex; nl];
    let mut ptr = vec![0];
    let mut next = 0;
    for n in (0..nl).filter(|&n| is_root(n)) {
        place[n] = next as LocalIndex;
        let r = ranks[n] as usize;
        next += r;
        if r > 0 {
            ptr.push(next);
        }
    }
    let ncoarse = next;
    let coarse_layout = Layout::from_local(comm, ncoarse)?;
    let cstart = coarse_layout.start();
    let place_d = DeviceArray::from_host(cuda, &place)?;
    let cb = DeviceArray::<f64>::zeros(cuda, ncoarse * k)?;
    let mut first = DeviceArray::<GlobalIndex>::zeros(cuda, nl)?;
    let mut count = DeviceArray::<LocalIndex>::zeros(cuda, nl)?;
    // SAFETY: coarse_b writes each root's rows of r at its coarse rows, within the ncoarse;
    // leaf_place writes the place of leaves with local roots.
    unsafe {
        run(
            cuda,
            "coarse_b",
            nl,
            &[
                u(nl),
                g(start),
                ki,
                vp(agg),
                p(&place_d),
                p(&rank),
                p(&root_r),
                p(&cb),
            ],
        )?;
        run(
            cuda,
            "leaf_place",
            nl,
            &[
                u(nl),
                g(cstart),
                p(&root),
                p(&place_d),
                p(&rank),
                p(&first),
                p(&count),
            ],
        )?;
    }
    if let Some(r) = &remote {
        let m = r.nodes.len();
        let roots: Vec<GlobalIndex> = (0..nl)
            .flat_map(|n| [cstart + place[n] as GlobalIndex, ranks[n] as GlobalIndex])
            .collect();
        let mut got = vec![0 as GlobalIndex; m * 2];
        r.sf.bcast_blocks(&roots, &mut got, 2)?;
        let (mut f, mut c) = (read(&first)?, read(&count)?);
        for (j, &n) in r.nodes.iter().enumerate() {
            f[n as usize] = got[2 * j];
            c[n as usize] = got[2 * j + 1] as LocalIndex;
        }
        first.copy_from_host(&f)?;
        count.copy_from_host(&c)?;
    }
    let places = (&first, &count);
    finish_tentative(
        cuda,
        a,
        nodes,
        nptr,
        k,
        s,
        &b,
        &leaf_m,
        places,
        &coarse_layout,
        ptr,
        &cb,
    )
}

/// The tentative interpolation's rows from each node's m and coarse columns, and the coarse
/// nodes. Collective.
#[allow(clippy::too_many_arguments)]
fn finish_tentative<T: Scalar>(
    cuda: &Arc<Cuda>,
    a: &CsrMat<T>,
    nodes: &Nodes<T>,
    nptr: &DeviceArray<LocalIndex>,
    k: usize,
    s: char,
    b: &DeviceArray<f64>,
    leaf_m: &DeviceArray<f64>,
    (first, count): (&DeviceArray<GlobalIndex>, &DeviceArray<LocalIndex>),
    coarse_layout: &Arc<Layout>,
    ptr: Vec<usize>,
    cb: &DeviceArray<f64>,
) -> Result<(CsrMat<T>, Nodes<T>)> {
    let nl = nodes.ptr.len().saturating_sub(1);
    let n = a.rows().local_size();
    let width = k.max(1);
    let lens = DeviceArray::<LocalIndex>::zeros(cuda, n)?;
    let cols = DeviceArray::<GlobalIndex>::zeros(cuda, n * width)?;
    let vals = DeviceArray::<T>::zeros(cuda, n * width)?;
    // SAFETY: tentative_S reads each node's rows of b, its m, and its coarse columns, and writes
    // at most k entries of each of its rows.
    unsafe {
        run(
            cuda,
            &format!("tentative_{s}"),
            nl,
            &[
                u(nl),
                KernelArg::I32(k as i32),
                p(nptr),
                p(b),
                p(leaf_m),
                p(first),
                p(count),
                p(&lens),
                p(&cols),
                p(&vals),
            ],
        )?
    };
    // SAFETY: at most k entries per row, in increasing coarse columns.
    let rows = unsafe { DeviceRows::padded(width, lens, cols, vals)? };
    let p0 = CsrMat::from_device_rows(a.rows(), coarse_layout, &rows)?;
    let coarse = Nodes {
        ptr,
        b: read(cb)?.into_iter().map(T::from_f64).collect(),
    };
    Ok((p0, coarse))
}

/// `(I - omega D^-1 A) p0` in CUDA memory, as the host's `smooth`. Collective.
fn smooth<T: Scalar>(
    cuda: &Arc<Cuda>,
    a: &CsrMat<T>,
    p0: &CsrMat<T>,
    omega: f64,
    blocks: Option<&NodeBlocks<T>>,
) -> Result<CsrMat<T>> {
    let s = suffix::<T>().expect("checked by applies");
    let mut ap = a.matmul(p0)?;
    let diag = a.diagonal()?;
    let n = a.rows().local_size();
    let omega_arg = if s == 's' {
        KernelArg::F32(omega as f32)
    } else {
        KernelArg::F64(omega)
    };
    let aga = DeviceArray::from_host(cuda, ap.garray())?;
    let pga = DeviceArray::from_host(cuda, p0.garray())?;
    let missing = counter(cuda, 1)?;
    let dptr = diag.device_ptr().expect("a vector in CUDA memory");
    ap.with_device_values_mut(|ad, ao| {
        if let Some(b) = blocks {
            let nn = b.nodes().len().saturating_sub(1);
            b.with_device_blocks(cuda, |ptr, offset, inverse| {
                for blk in [ad, ao] {
                    let scratch = DeviceArray::<T>::zeros(cuda, blk.nnz)?;
                    // SAFETY: block_scale_S reads each node's rows of the block, which lie
                    // together, and its inverse, and writes those rows through scratch of the
                    // block's size.
                    unsafe {
                        run(
                            cuda,
                            &format!("block_scale_{s}"),
                            nn,
                            &[
                                u(nn),
                                omega_arg,
                                KernelArg::U64(ptr),
                                KernelArg::U64(offset),
                                KernelArg::U64(inverse),
                                KernelArg::U64(blk.rowptr),
                                KernelArg::U64(blk.values),
                                p(&scratch),
                                p(&missing),
                            ],
                        )?
                    };
                }
                Ok(())
            })?;
        }
        p0.with_device_blocks(|pd, po| {
            let mut args = vec![
                u(n),
                omega_arg,
                KernelArg::U64(dptr),
                KernelArg::I32(i32::from(blocks.is_none())),
            ];
            args.extend(block(ad));
            args.extend(block(ao));
            args.extend([p(&aga), u(aga.len())]);
            args.extend(block(pd));
            args.extend(block(po));
            args.extend([p(&pga), p(&missing)]);
            // SAFETY: smooth_S reads row i of A p0, p0, the diagonal, and the garrays, and
            // writes the values of row i of A p0.
            unsafe { run(cuda, &format!("smooth_{s}"), n, &args) }
        })
    })?;
    let lost = read(&missing)?[0] > 0;
    a.comm().all_ok(if lost {
        Err(Error::new(
            ErrorKind::ArgWrong,
            "smoothed aggregation needs the diagonal in the matrix's pattern, and node rows with \
             the same pattern",
        ))
    } else {
        Ok(())
    })?;
    Ok(ap)
}
