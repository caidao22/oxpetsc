//! Grid matrices formed in CUDA memory, and pointwise functions run there.

use crate::device::DeviceKernels;
use crate::point::Walk;
use crate::{AdJacobian, Da};
use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::{
    Dual, GlobalIndex, LocalIndex, RealScalar, Result, Scalar, ensure, log, log_event,
};
use oxpetsc_kernel::device::{DeviceGrid, LANES, LOCAL_BOXES};
use oxpetsc_mat::{CsrMat, DeviceRows};
use oxpetsc_vec::cuda::{
    DeviceArray, HEADER, KernelArg, launch, launch_linked, launch_threads, suffix,
};
use oxpetsc_vec::{SfDeviceBuffers, Vector};
use std::sync::{Arc, OnceLock};

const MODULE: &str = "oxpetsc_dm";

/// The name of the vector kernel `base` for `R`: `base_s` or `base_d`.
fn vec_kernel<R: RealScalar>(base: &str) -> String {
    format!("{base}_{}", suffix::<R>().expect("a real scalar"))
}

/// The suffix of the exported point function symbols for `R`.
#[doc(hidden)]
pub fn point_suffix<R: RealScalar>() -> &'static str {
    if size_of::<R>() == 4 { "_f32" } else { "" }
}

// Q1 interpolation rows, one thread per fine point, as Da::interpolation forms them on the host.
const KERNELS: &str = r#"
typedef long long gidx;

#define INTERP(S, T) \
extern "C" __global__ void interp_##S(u64 nx, u64 ny, u64 nz, int dim, gidx dof, \
    const gidx* fb, const double* ft, const int* fo, const gidx* ak, const gidx* aq, \
    const gidx* al, gidx ay, gidx az, const gidx* ranges, gidx p0, gidx p1, int width, \
    idx* lens, gidx* cols, T* vals) { \
  LOOP(pt, nx * ny * nz) { \
    u64 f[3] = {pt % nx, nx + (pt / nx) % ny, nx + ny + pt / (nx * ny)}; \
    gidx base[3] = {fb[f[0]], fb[f[1]] + ay, fb[f[2]] + az}; \
    double x = ft[f[0]], y = ft[f[1]], z = ft[f[2]]; \
    int o0 = fo[f[0]], o1 = fo[f[1]], o2 = fo[f[2]]; \
    int off[8][3]; double w[8]; int n = 0; \
    if (dim == 1) { \
      W(0, 0, 0, -x + 1.0); if (o0) W(1, 0, 0, x); \
    } else if (dim == 2) { \
      W(0, 0, 0, x * y - x - y + 1.0); \
      if (o0) W(1, 0, 0, -x * y + x); \
      if (o1) W(0, 1, 0, -x * y + y); \
      if (o0 && o1) W(1, 1, 0, x * y); \
    } else { \
      double a = 2.0 * x - 1.0, b = 2.0 * y - 1.0, c = 2.0 * z - 1.0; \
      W(0, 0, 0, Q(-1.0, -1.0, -1.0)); \
      if (o0) W(1, 0, 0, Q(1.0, -1.0, -1.0)); \
      if (o1) W(0, 1, 0, Q(-1.0, 1.0, -1.0)); \
      if (o2) W(0, 0, 1, Q(-1.0, -1.0, 1.0)); \
      if (o0 && o1) W(1, 1, 0, Q(1.0, 1.0, -1.0)); \
      if (o1 && o2) W(0, 1, 1, Q(-1.0, 1.0, 1.0)); \
      if (o0 && o2) W(1, 0, 1, Q(1.0, -1.0, 1.0)); \
      if (o0 && o1 && o2) W(1, 1, 1, Q(1.0, 1.0, 1.0)); \
    } \
    for (gidx comp = 0; comp < dof; comp++) { \
      gidx cc[8]; double ww[8]; \
      for (int e = 0; e < n; e++) { \
        gidx px = base[0] + off[e][0], py = base[1] + off[e][1], pz = base[2] + off[e][2]; \
        gidx start = ranges[ak[px] + p0 * (ak[py] + p1 * ak[pz])]; \
        gidx k = (aq[pz] * al[py] + aq[py]) * al[px] + aq[px]; \
        gidx col = start + k * dof + comp; \
        int b = e; \
        while (b > 0 && cc[b - 1] > col) { cc[b] = cc[b - 1]; ww[b] = ww[b - 1]; b--; } \
        cc[b] = col; ww[b] = w[e]; \
      } \
      u64 r = pt * dof + comp, at = r * width; \
      int m = 0; \
      for (int e = 0; e < n; e++) { \
        if (m > 0 && cols[at + m - 1] == cc[e]) vals[at + m - 1] = vals[at + m - 1] + mk<T>(ww[e], 0); \
        else { cols[at + m] = cc[e]; vals[at + m] = mk<T>(ww[e], 0); m++; } \
      } \
      lens[r] = m; \
    } \
  } }
#define W(i, j, k, v) { off[n][0] = i; off[n][1] = j; off[n][2] = k; w[n] = (v); n++; }
#define Q(sa, sb, sc) (0.125 * (1.0 + (sa) * a) * (1.0 + (sb) * b) * (1.0 + (sc) * c))
INTERP(s, float)
INTERP(d, double)
INTERP(c, cx<float>)
INTERP(z, cx<double>)

// Local vectors: the owned values of x in their rows, the ghosts at their positions, duals with
// value x and derivative a, the derivatives of duals, and zeros.
#define VEC_KERNELS(S, T) \
extern "C" __global__ void owned_to_local_##S(u64 n, const T* x, T* local, u64 row, u64 ym, \
    u64 ldy, u64 ldz, u64 base) { \
  LOOP(e, n) { \
    u64 r = e / row, c = e % row; \
    local[base + (r % ym) * ldy + (r / ym) * ldz + c] = x[e]; \
  } \
} \
extern "C" __global__ void place_##S(u64 n, const T* in, const u64* at, T* out) { \
  LOOP(e, n) out[at[e]] = in[e]; \
} \
extern "C" __global__ void pair_##S(u64 n, const T* x, const T* a, T* out) { \
  LOOP(e, n) { out[2 * e] = x[e]; out[2 * e + 1] = a[e]; } \
} \
extern "C" __global__ void derivative_##S(u64 n, const T* f, T* y) { \
  LOOP(e, n) y[e] = f[2 * e + 1]; \
} \
extern "C" __global__ void unpair_##S(u64 n, const T* in, T* a, T* b) { \
  LOOP(e, n) { a[e] = in[2 * e]; b[e] = in[2 * e + 1]; } \
} \
extern "C" __global__ void lift_##S(u64 n, const T* in, T* out) { \
  LOOP(e, n) { \
    out[4 * e] = in[2 * e]; out[4 * e + 1] = in[2 * e + 1]; out[4 * e + 2] = 0; out[4 * e + 3] = 0; \
  } \
} \
extern "C" __global__ void tail_##S(u64 n, const T* in, T* a, T* b) { \
  LOOP(e, n) { a[e] = in[4 * e + 2]; b[e] = in[4 * e + 3]; } \
} \
extern "C" __global__ void zero_##S(u64 n, T* y) { LOOP(e, n) y[e] = 0; }
VEC_KERNELS(d, double)
VEC_KERNELS(s, float)

// The grid numbering of Da::index_of, with g = Numbering::params and tab its tables.
__device__ __forceinline__ void grid_point(const gidx* g, u64 pt, gidx* p) {
  p[0] = g[0] + pt % g[3]; p[1] = g[1] + (pt / g[3]) % g[4]; p[2] = g[2] + pt / (g[3] * g[4]);
}
// The first column of point p + o, or false if it lies outside a direction that is not periodic.
__device__ __forceinline__ bool grid_column(const gidx* g, const gidx* tab, const gidx* ranges,
    const gidx* p, const gidx* o, gidx* col) {
  gidx a[3];
  for (int d = 0; d < 3; d++) {
    gidx m = g[6 + d], q = p[d] + o[d];
    if (g[9 + d]) { q %= m; if (q < 0) q += m; }
    else if (q < 0 || q >= m) return false;
    a[d] = g[12 + d] + q;
  }
  const gidx *k = tab, *off = tab + g[18], *len = tab + 2 * g[18];
  gidx rank = k[a[0]] + g[15] * (k[a[1]] + g[16] * k[a[2]]);
  *col = ranges[rank] + ((off[a[2]] * len[a[1]] + off[a[1]]) * len[a[0]] + off[a[0]]) * g[17];
  return true;
}

// The rows of Da::create_matrix, one thread per owned point, nd * dof entries per row.
extern "C" __global__ void grid_rows(const gidx* g, const gidx* tab, const gidx* ranges,
    u64 npts, const gidx* deltas, int nd, idx* lens, gidx* cols) {
  LOOP(pt, npts) {
    gidx p[3], b[MAX_STENCIL];
    grid_point(g, pt, p);
    int n = 0;
    for (int t = 0; t < nd; t++) {
      gidx c;
      if (!grid_column(g, tab, ranges, p, deltas + 3 * t, &c)) continue;
      int k = n++;
      while (k > 0 && b[k - 1] > c) { b[k] = b[k - 1]; k--; }
      b[k] = c;
    }
    // A periodic direction shorter than the stencil reaches some points twice.
    int m = 0;
    for (int e = 0; e < n; e++) if (m == 0 || b[m - 1] != b[e]) b[m++] = b[e];
    gidx dof = g[17];
    u64 width = (u64)nd * dof;
    for (gidx c = 0; c < dof; c++) {
      u64 r = pt * dof + c;
      for (int e = 0; e < m; e++)
        for (gidx cc = 0; cc < dof; cc++) cols[r * width + e * dof + cc] = b[e] + cc;
      lens[r] = m * dof;
    }
  }
}

// Where the dof columns of each owned point's stencil point t start in the point's rows, as
// AdJacobian::find_positions finds them: (offset << 1) | block, or -1 (NONE). Counts in bad the
// stencil points whose columns are not all there in every row.
extern "C" __global__ void grid_positions(const gidx* g, const gidx* tab, const gidx* ranges,
    u64 npts, const gidx* offsets, int m, gidx cstart, gidx cend, const gidx* garray, u64 ng,
    const idx* drow, const idx* dcol, const idx* orow, const idx* ocol, int* pos, u64* bad) {
  LOOP(e, npts * m) {
    u64 pt = e / m;
    int t = e % m;
    gidx p[3], c;
    grid_point(g, pt, p);
    pos[e] = -1;
    if (!grid_column(g, tab, ranges, p, offsets + 3 * t, &c)) continue;
    int block = 0;
    gidx col = c - cstart;
    if (c < cstart || c >= cend) {
      u64 lo = 0, hi = ng;
      while (lo < hi) { u64 mid = (lo + hi) / 2; if (garray[mid] < c) lo = mid + 1; else hi = mid; }
      if (lo == ng || garray[lo] != c) continue;
      block = 1;
      col = lo;
    }
    const idx *rp = block ? orow : drow, *cs = block ? ocol : dcol;
    gidx dof = g[17];
    u64 r = pt * dof, lo = rp[r], hi = rp[r + 1];
    while (lo < hi) { u64 mid = (lo + hi) / 2; if (cs[mid] < col) lo = mid + 1; else hi = mid; }
    if (lo == (u64)rp[r + 1] || cs[lo] != col) continue;
    u64 off = lo - rp[r];
    bool complete = true;
    for (gidx k = 0; k < dof; k++) {
      u64 start = rp[r + k] + off, end = rp[r + k + 1];
      complete = complete && end >= start + dof;
      for (gidx kk = 0; complete && kk < dof; kk++) complete = cs[start + kk] == col + kk;
    }
    if (!complete) atomicAdd(bad, 1ull);
    pos[e] = (int)((off << 1) | block);
  }
}
"#;

fn source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let idx = if size_of::<LocalIndex>() == 4 {
            "int"
        } else {
            "long long"
        };
        format!("{HEADER}typedef {idx} idx;\n#define MAX_STENCIL {MAX_STENCIL}\n{KERNELS}")
    })
}

/// Sets the `n` values of `R` at device address `values` to zero.
#[doc(hidden)]
#[track_caller]
pub fn zero_device<R: RealScalar>(cuda: &Arc<Cuda>, n: usize, values: u64) -> Result<()> {
    // SAFETY: zero writes n values at `values`, which the caller owns.
    unsafe {
        launch(
            cuda,
            MODULE,
            source(),
            &vec_kernel::<R>("zero"),
            n,
            &[KernelArg::U64(n as u64), KernelArg::U64(values)],
        )
    }
}

/// Interleaves the `n` values of `R` at device addresses `x` and `a` into `out` as pairs
/// `(x[e], a[e])`.
///
/// # Safety
///
/// `x` and `a` must hold `n` values and `out` `2 n`, in device memory.
#[doc(hidden)]
#[track_caller]
pub unsafe fn pair_device<R: RealScalar>(
    cuda: &Arc<Cuda>,
    n: usize,
    [x, a]: [u64; 2],
    out: u64,
) -> Result<()> {
    // SAFETY: by the caller's contract.
    unsafe {
        launch(
            cuda,
            MODULE,
            source(),
            &vec_kernel::<R>("pair"),
            n,
            &[
                KernelArg::U64(n as u64),
                KernelArg::U64(x),
                KernelArg::U64(a),
                KernelArg::U64(out),
            ],
        )
    }
}

/// Lifts the `n` pairs `(x, a)` of `R` at device address `pairs` to nested pairs `((x, a), (0, 0))`
/// in `out`.
///
/// # Safety
///
/// `pairs` must hold `2 n` values and `out` `4 n`, in device memory.
#[doc(hidden)]
#[track_caller]
pub unsafe fn lift_device<R: RealScalar>(
    cuda: &Arc<Cuda>,
    n: usize,
    pairs: u64,
    out: u64,
) -> Result<()> {
    // SAFETY: by the caller's contract.
    unsafe {
        launch(
            cuda,
            MODULE,
            source(),
            &vec_kernel::<R>("lift"),
            n,
            &[
                KernelArg::U64(n as u64),
                KernelArg::U64(pairs),
                KernelArg::U64(out),
            ],
        )
    }
}

/// Copies the last two values `a` and `b` of the `n` nested pairs at device address `nested`.
///
/// # Safety
///
/// `nested` must hold `4 n` values and `a` and `b` `n`, in device memory.
#[doc(hidden)]
#[track_caller]
pub unsafe fn tail_device<R: RealScalar>(
    cuda: &Arc<Cuda>,
    n: usize,
    nested: u64,
    [a, b]: [u64; 2],
) -> Result<()> {
    // SAFETY: by the caller's contract.
    unsafe {
        launch(
            cuda,
            MODULE,
            source(),
            &vec_kernel::<R>("tail"),
            n,
            &[
                KernelArg::U64(n as u64),
                KernelArg::U64(nested),
                KernelArg::U64(a),
                KernelArg::U64(b),
            ],
        )
    }
}

/// Splits the `n` pairs of `R` at device address `pairs` into `a` and `b`.
///
/// # Safety
///
/// `pairs` must hold `2 n` values and `a` and `b` `n`, in device memory.
#[doc(hidden)]
#[track_caller]
pub unsafe fn unpair_device<R: RealScalar>(
    cuda: &Arc<Cuda>,
    n: usize,
    pairs: u64,
    [a, b]: [u64; 2],
) -> Result<()> {
    // SAFETY: by the caller's contract.
    unsafe {
        launch(
            cuda,
            MODULE,
            source(),
            &vec_kernel::<R>("unpair"),
            n,
            &[
                KernelArg::U64(n as u64),
                KernelArg::U64(pairs),
                KernelArg::U64(a),
                KernelArg::U64(b),
            ],
        )
    }
}

/// The most stencil points a matrix row is built from on the device: a 3-D box of width 2.
/// Each thread keeps that many columns in local memory.
const MAX_STENCIL: usize = 125;

/// The number of `Numbering::params`.
pub(crate) const NUMBERING_PARAMS: usize = 19;

/// The numbering of `Da::index_of` for device kernels. `params`: the owned box's start and
/// lengths, the grid's sizes, whether each direction is periodic, where each direction starts in
/// the tables, the processes in x and y, the degrees of freedom, and the tables' length. Per
/// direction, `tables` holds each coordinate's process, then its offset in that process, then
/// the process's length; `ranges` holds the processes' first rows.
pub(crate) struct Numbering<'a> {
    pub(crate) params: [GlobalIndex; NUMBERING_PARAMS],
    pub(crate) tables: Vec<GlobalIndex>,
    pub(crate) ranges: &'a [GlobalIndex],
    pub(crate) points: usize,
}

/// A numbering in CUDA memory.
struct DeviceNumbering {
    params: DeviceArray<GlobalIndex>,
    tables: DeviceArray<GlobalIndex>,
    ranges: DeviceArray<GlobalIndex>,
}

impl Numbering<'_> {
    #[track_caller]
    fn upload(&self, cuda: &Arc<Cuda>) -> Result<DeviceNumbering> {
        Ok(DeviceNumbering {
            params: DeviceArray::from_host(cuda, &self.params)?,
            tables: DeviceArray::from_host(cuda, &self.tables)?,
            ranges: DeviceArray::from_host(cuda, self.ranges)?,
        })
    }

    fn dof(&self) -> usize {
        self.params[17] as usize
    }
}

impl DeviceNumbering {
    fn args(&self) -> [KernelArg; 3] {
        [
            KernelArg::U64(self.params.ptr()),
            KernelArg::U64(self.tables.ptr()),
            KernelArg::U64(self.ranges.ptr()),
        ]
    }
}

/// The rows of `Da::create_matrix` with stencil `deltas` in CUDA memory, or `None` if `T` has
/// no CUDA kernels or the stencil is too large.
#[track_caller]
pub(crate) fn grid_rows<T: Scalar>(
    cuda: &Arc<Cuda>,
    num: &Numbering<'_>,
    deltas: &[[GlobalIndex; 3]],
) -> Result<Option<DeviceRows<T>>> {
    if suffix::<T>().is_none() || deltas.len() > MAX_STENCIL {
        return Ok(None);
    }
    let dof = num.dof();
    let rows = num.points * dof;
    let width = deltas.len() * dof;
    let dev = num.upload(cuda)?;
    let flat: Vec<GlobalIndex> = deltas.iter().flatten().copied().collect();
    let deltas_d = DeviceArray::from_host(cuda, &flat)?;
    let lens = DeviceArray::<LocalIndex>::zeros(cuda, rows)?;
    let cols = DeviceArray::<GlobalIndex>::zeros(cuda, rows * width)?;
    let vals = DeviceArray::<T>::zeros(cuda, rows * width)?;
    let mut args = dev.args().to_vec();
    args.extend([
        KernelArg::U64(num.points as u64),
        KernelArg::U64(deltas_d.ptr()),
        KernelArg::I32(deltas.len() as i32),
        KernelArg::U64(lens.ptr()),
        KernelArg::U64(cols.ptr()),
    ]);
    // SAFETY: grid_rows reads the numbering at coordinates within the grid and writes at most
    // width entries for each of the points * dof rows.
    unsafe { launch(cuda, MODULE, source(), "grid_rows", num.points, &args)? };
    // SAFETY: each row has at most width entries, columns of the grid sorted and merged above.
    Ok(Some(unsafe {
        DeviceRows::padded(width, lens, cols, vals)?
    }))
}

/// Where the columns of each owned point's stencil points start in its rows of `mat`, in
/// CUDA memory, as `AdJacobian::find_positions` finds them.
#[track_caller]
fn grid_positions<R: RealScalar>(
    cuda: &Arc<Cuda>,
    num: &Numbering<'_>,
    offsets: &[[GlobalIndex; 3]],
    mat: &CsrMat<R>,
) -> Result<DeviceArray<i32>> {
    let dev = num.upload(cuda)?;
    let flat: Vec<GlobalIndex> = offsets.iter().flatten().copied().collect();
    let offsets_d = DeviceArray::from_host(cuda, &flat)?;
    let garray = DeviceArray::from_host(cuda, mat.garray())?;
    let len = num.points * offsets.len();
    let positions = DeviceArray::<i32>::zeros(cuda, len)?;
    let bad = DeviceArray::<u64>::zeros(cuda, 1)?;
    mat.with_device_blocks(|diag, offd| {
        let mut args = dev.args().to_vec();
        args.extend([
            KernelArg::U64(num.points as u64),
            KernelArg::U64(offsets_d.ptr()),
            KernelArg::I32(offsets.len() as i32),
            KernelArg::U64(mat.cols().start() as u64),
            KernelArg::U64(mat.cols().end() as u64),
            KernelArg::U64(garray.ptr()),
            KernelArg::U64(garray.len() as u64),
            KernelArg::U64(diag.rowptr),
            KernelArg::U64(diag.cols),
            KernelArg::U64(offd.rowptr),
            KernelArg::U64(offd.cols),
            KernelArg::U64(positions.ptr()),
            KernelArg::U64(bad.ptr()),
        ]);
        // SAFETY: grid_positions reads the numbering as grid_rows, the blocks' rows of owned
        // points (dof each), and garray, and writes one position per point and offset.
        unsafe { launch(cuda, MODULE, source(), "grid_positions", len, &args) }
    })?;
    let mut count = [0];
    bad.copy_to_host(&mut count)?;
    ensure!(
        count[0] == 0,
        Incompatible,
        "the matrix does not have the pattern of Da::create_matrix"
    );
    Ok(positions)
}

/// The tables of a Q1 interpolation: per direction, each owned fine coordinate's coarse
/// coordinate below (relative to the first), offset, and whether it lies between coarse
/// points; and each coarse coordinate's process, offset in that process, and length there.
pub(crate) struct InterpTables<'a> {
    pub(crate) dim: usize,
    pub(crate) dof: GlobalIndex,
    pub(crate) fine: &'a [Vec<(usize, f64, bool)>; 3],
    pub(crate) axes: &'a [Vec<(usize, GlobalIndex, GlobalIndex)>; 3],
    pub(crate) ranges: &'a [GlobalIndex],
    pub(crate) procs: [usize; 2],
}

/// The interpolation's rows in CUDA memory, or `None` if `T` has no CUDA kernels.
#[track_caller]
pub(crate) fn interpolation_rows<T: Scalar>(
    cuda: &Arc<Cuda>,
    t: &InterpTables<'_>,
) -> Result<Option<DeviceRows<T>>> {
    let Some(s) = suffix::<T>() else {
        return Ok(None);
    };
    let [nx, ny, nz] = [t.fine[0].len(), t.fine[1].len(), t.fine[2].len()];
    let points = nx * ny * nz;
    let rows = points * t.dof as usize;
    let width = 1 << t.dim;
    let fine = t.fine.iter().flatten();
    let fb: Vec<GlobalIndex> = fine.clone().map(|f| f.0 as GlobalIndex).collect();
    let ft: Vec<f64> = fine.clone().map(|f| f.1).collect();
    let fo: Vec<i32> = fine.map(|f| i32::from(f.2)).collect();
    let axes = t.axes.iter().flatten();
    let ak: Vec<GlobalIndex> = axes.clone().map(|a| a.0 as GlobalIndex).collect();
    let aq: Vec<GlobalIndex> = axes.clone().map(|a| a.1).collect();
    let al: Vec<GlobalIndex> = axes.map(|a| a.2).collect();
    let (ay, az) = (t.axes[0].len(), t.axes[0].len() + t.axes[1].len());
    let up = |v: &[GlobalIndex]| DeviceArray::from_host(cuda, v);
    let (fb, ak, aq, al, ranges) = (up(&fb)?, up(&ak)?, up(&aq)?, up(&al)?, up(t.ranges)?);
    let ft = DeviceArray::from_host(cuda, &ft)?;
    let fo = DeviceArray::from_host(cuda, &fo)?;
    let lens = DeviceArray::<LocalIndex>::zeros(cuda, rows)?;
    let cols = DeviceArray::<GlobalIndex>::zeros(cuda, rows * width)?;
    let vals = DeviceArray::<T>::zeros(cuda, rows * width)?;
    // SAFETY: interp_S reads the tables at the coordinates of owned fine points and the coarse
    // points around them, all within the tables, and writes width entries for each of the
    // points * dof rows.
    unsafe {
        launch(
            cuda,
            MODULE,
            source(),
            &format!("interp_{s}"),
            points,
            &[
                KernelArg::U64(nx as u64),
                KernelArg::U64(ny as u64),
                KernelArg::U64(nz as u64),
                KernelArg::I32(t.dim as i32),
                KernelArg::U64(t.dof as u64),
                KernelArg::U64(fb.ptr()),
                KernelArg::U64(ft.ptr()),
                KernelArg::U64(fo.ptr()),
                KernelArg::U64(ak.ptr()),
                KernelArg::U64(aq.ptr()),
                KernelArg::U64(al.ptr()),
                KernelArg::U64(ay as u64),
                KernelArg::U64(az as u64),
                KernelArg::U64(ranges.ptr()),
                KernelArg::U64(t.procs[0] as u64),
                KernelArg::U64(t.procs[1] as u64),
                KernelArg::I32(width as i32),
                KernelArg::U64(lens.ptr()),
                KernelArg::U64(cols.ptr()),
                KernelArg::U64(vals.ptr()),
            ],
        )?;
    }
    // SAFETY: each row has at most width = 2^dim entries, sorted and merged above, in columns
    // of the coarse grid.
    Ok(Some(unsafe {
        DeviceRows::padded(width, lens, cols, vals)?
    }))
}

/// The memory of the AD Jacobian's stencil boxes over all threads, in bytes. Fewer threads than
/// points keep the boxes in cache.
const BOX_BYTES: usize = 1 << 27;

/// A local vector in CUDA memory and what updating its ghosts needs.
struct DeviceLocal<R: RealScalar> {
    local: DeviceArray<R>,
    ghosts: DeviceArray<R>,
    positions: DeviceArray<u64>,
    buffers: SfDeviceBuffers<R>,
}

impl<R: RealScalar> DeviceLocal<R> {
    #[track_caller]
    fn new(cuda: &Arc<Cuda>, da: &Da) -> Result<Self> {
        let (_, positions) = da.ghost_update();
        let positions: Vec<u64> = positions.iter().map(|&p| p as u64).collect();
        Ok(DeviceLocal {
            local: DeviceArray::zeros(cuda, da.ghosted().len() * da.dof())?,
            ghosts: DeviceArray::zeros(cuda, positions.len())?,
            positions: DeviceArray::from_host(cuda, &positions)?,
            buffers: SfDeviceBuffers::default(),
        })
    }

    /// Sets the local vector to `x` and its ghost values, as `Da::global_to_local`. Collective.
    #[track_caller]
    fn update(&mut self, cuda: &Cuda, da: &Da, x: &Vector<R>) -> Result<()> {
        let _e = log_event!("DMGlobalToLocal");
        let Some(src) = x.device_ptr() else {
            oxpetsc_core::bail!(Unsupported, "the vector is not in CUDA memory");
        };
        let (sf, _) = da.ghost_update();
        let pending = sf.bcast_device_begin(x, &mut self.buffers)?;
        let (o, g, dof) = (da.owned(), da.ghosted(), da.dof());
        let row = o.xm() * dof;
        let base = g.offset((o.xs, o.ys, o.zs)) * dof;
        let n = o.len() * dof;
        // SAFETY: owned_to_local reads the n owned values of x and writes each at its point of
        // the local vector, which holds every ghosted point.
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &vec_kernel::<R>("owned_to_local"),
                n,
                &[
                    KernelArg::U64(n as u64),
                    KernelArg::U64(src),
                    KernelArg::U64(self.local.ptr()),
                    KernelArg::U64(row as u64),
                    KernelArg::U64(o.ym() as u64),
                    KernelArg::U64((g.xm() * dof) as u64),
                    KernelArg::U64((g.xm() * g.ym() * dof) as u64),
                    KernelArg::U64(base as u64),
                ],
            )?;
        }
        pending.end(&mut self.ghosts)?;
        let n = self.ghosts.len();
        // SAFETY: place writes the n ghosts at their positions, which lie in the local vector.
        unsafe {
            launch(
                cuda,
                MODULE,
                source(),
                &vec_kernel::<R>("place"),
                n,
                &[
                    KernelArg::U64(n as u64),
                    KernelArg::U64(self.ghosts.ptr()),
                    KernelArg::U64(self.positions.ptr()),
                    KernelArg::U64(self.local.ptr()),
                ],
            )
        }
    }
}

/// A pointwise function bound to a grid on a CUDA device: its code, its bytes and the grid's in
/// device memory, and the work space of its residual, AD Jacobian, and AD products.
pub(crate) struct DevicePoints<R: RealScalar> {
    cuda: Arc<Cuda>,
    kernels: Arc<DeviceKernels>,
    at: usize,
    name: &'static str,
    fun: DeviceArray<u64>,
    grid: DeviceArray<u64>,
    points: usize,
    flops: f64,
    x: DeviceLocal<R>,
    product: Option<Product<R>>,
    second: Option<(DeviceArray<R>, DeviceArray<R>)>,
    jacobian: Option<Jacobian<R>>,
}

/// The work space of AD products: the local `a`, and duals of the local vector and residual.
struct Product<R: RealScalar> {
    a: DeviceLocal<R>,
    local: DeviceArray<R>,
    f: DeviceArray<R>,
}

/// The work space of the AD Jacobian: the stencil, its box, the positions of each owned point's
/// stencil in its rows, and the threads' boxes.
struct Jacobian<R: RealScalar> {
    // The matrix the positions belong to.
    pattern: u64,
    offsets: DeviceArray<GlobalIndex>,
    m: usize,
    box_shape: DeviceArray<u64>,
    box_len: usize,
    positions: DeviceArray<i32>,
    threads: usize,
    // The kernel, and for boxes that do not fit in local memory, their scratch memory.
    kernel: String,
    scratch: Option<DeviceArray<R>>,
    // The same for nested dual numbers (second derivatives), made on first use: the dual
    // values of the diagonal and off-diagonal blocks, and the scratch boxes.
    second: Option<SecondJacobian<R>>,
}

/// The work space of [`DevicePoints::jacobian_dual`].
struct SecondJacobian<R: RealScalar> {
    values: [DeviceArray<R>; 2],
    scratch: Option<DeviceArray<R>>,
}

impl<R: RealScalar> DevicePoints<R> {
    /// Binds `fun`, entry `at` of `kernels`, to `da` on `cuda`.
    #[track_caller]
    pub(crate) fn new<F>(
        cuda: &Arc<Cuda>,
        da: &Da,
        fun: &F,
        flops: f64,
        kernels: Arc<DeviceKernels>,
        at: usize,
    ) -> Result<Self> {
        let fun = DeviceArray::from_bytes_of(cuda, fun)?;
        Self::with_function(cuda, da, fun, flops, kernels, at)
    }

    /// As [`new`](Self::new), for a function that `fun` holds the bytes of.
    #[track_caller]
    pub(crate) fn with_function(
        cuda: &Arc<Cuda>,
        da: &Da,
        fun: DeviceArray<u64>,
        flops: f64,
        kernels: Arc<DeviceKernels>,
        at: usize,
    ) -> Result<Self> {
        let walk = Walk::new(da);
        let region = |r: crate::Region| {
            [
                r.xs,
                r.ys,
                r.zs,
                r.xm() as GlobalIndex,
                r.ym() as GlobalIndex,
                r.zm() as GlobalIndex,
            ]
        };
        let grid = DeviceGrid {
            owned: region(walk.owned),
            ghosted: region(walk.ghosted),
            shape: walk.shape,
        };
        Ok(DevicePoints {
            cuda: cuda.clone(),
            name: kernels.entries[at].name,
            kernels,
            at,
            fun,
            grid: DeviceArray::from_bytes_of(cuda, &grid)?,
            points: walk.owned.len(),
            flops,
            x: DeviceLocal::new(cuda, da)?,
            product: None,
            second: None,
            jacobian: None,
        })
    }

    /// Replaces the function's bytes, `bytes` as 8-byte words, for the next launches.
    #[track_caller]
    pub(crate) fn set_function(&mut self, bytes: &[u64]) -> Result<()> {
        self.fun.copy_from_host(bytes)
    }

    /// The same function, `fun`, on another grid, such as a coarse grid of multigrid.
    #[track_caller]
    pub(crate) fn on_grid<F>(&self, da: &Da, fun: &F) -> Result<Self> {
        DevicePoints::new(
            &self.cuda,
            da,
            fun,
            self.flops,
            self.kernels.clone(),
            self.at,
        )
    }

    /// The code and flops of the function, to bind it to another grid.
    pub(crate) fn binding(&self) -> (Arc<DeviceKernels>, usize, f64) {
        (self.kernels.clone(), self.at, self.flops)
    }

    /// Launches kernel `kernel` of the function with one thread per entry for `len` entries.
    ///
    /// # Safety
    ///
    /// As [`launch_linked`].
    #[track_caller]
    unsafe fn launch(&self, kernel: &str, len: usize, args: &[KernelArg]) -> Result<()> {
        let k = &self.kernels;
        let name = format!("{}_{kernel}{}", self.name, point_suffix::<R>());
        // SAFETY: by the caller's contract.
        unsafe { launch_linked(&self.cuda, k.module, k.ptx, k.source(), &name, len, args) }
    }

    /// `f = F(x)`, as `Da::eval_points`. Collective.
    #[track_caller]
    pub(crate) fn residual(&mut self, da: &Da, x: &Vector<R>, f: &mut Vector<R>) -> Result<()> {
        self.x.update(&self.cuda, da, x)?;
        let Some(out) = f.device_ptr_mut() else {
            oxpetsc_core::bail!(Unsupported, "the vector is not in CUDA memory");
        };
        // SAFETY: the residual reads the function, the grid, and the local vector of every
        // ghosted point, and writes D values per owned point of f.
        unsafe {
            self.launch(
                "residual",
                self.points,
                &[
                    KernelArg::U64(self.fun.ptr()),
                    KernelArg::U64(self.grid.ptr()),
                    KernelArg::U64(self.x.local.ptr()),
                    KernelArg::U64(out),
                ],
            )?;
        }
        log::add_flops(self.flops * self.points as f64);
        Ok(())
    }

    /// `y = J(x) a`, as `AdProduct::apply`. Collective.
    #[track_caller]
    pub(crate) fn product(
        &mut self,
        da: &Da,
        x: &Vector<R>,
        a: &Vector<R>,
        y: &mut Vector<R>,
    ) -> Result<()> {
        let _e = log_event!("MatMultAD");
        let cuda = self.cuda.clone();
        if self.product.is_none() {
            let len = self.x.local.len();
            self.product = Some(Product {
                a: DeviceLocal::new(&cuda, da)?,
                local: DeviceArray::zeros(&cuda, 2 * len)?,
                f: DeviceArray::zeros(&cuda, 2 * da.owned().len() * da.dof())?,
            });
        }
        self.x.update(&cuda, da, x)?;
        let p = self.product.as_mut().expect("made above");
        p.a.update(&cuda, da, a)?;
        let Some(out) = y.device_ptr_mut() else {
            oxpetsc_core::bail!(Unsupported, "the vector is not in CUDA memory");
        };
        let n = self.x.local.len();
        // SAFETY: pair reads n values of each local vector and writes 2 n.
        unsafe {
            launch(
                &cuda,
                MODULE,
                source(),
                &vec_kernel::<R>("pair"),
                n,
                &[
                    KernelArg::U64(n as u64),
                    KernelArg::U64(self.x.local.ptr()),
                    KernelArg::U64(p.a.local.ptr()),
                    KernelArg::U64(p.local.ptr()),
                ],
            )?;
        }
        let p = self.product.as_ref().expect("made above");
        // SAFETY: as in `residual`, on duals of one derivative, repr(C) pairs of f64.
        unsafe {
            self.launch(
                "product",
                self.points,
                &[
                    KernelArg::U64(self.fun.ptr()),
                    KernelArg::U64(self.grid.ptr()),
                    KernelArg::U64(p.local.ptr()),
                    KernelArg::U64(p.f.ptr()),
                ],
            )?;
        }
        let n = p.f.len() / 2;
        // SAFETY: derivative reads 2 n values of the dual residual and writes n of y.
        unsafe {
            launch(
                &cuda,
                MODULE,
                source(),
                &vec_kernel::<R>("derivative"),
                n,
                &[
                    KernelArg::U64(n as u64),
                    KernelArg::U64(p.f.ptr()),
                    KernelArg::U64(out),
                ],
            )
        }
    }

    /// Fills `mat` with the Jacobian at `x`, as `AdJacobian::compute`, with `ad` for the
    /// stencil. Collective.
    #[track_caller]
    pub(crate) fn jacobian<const D: usize>(
        &mut self,
        ad: &AdJacobian<R>,
        x: &Vector<R>,
        mat: &mut CsrMat<R>,
    ) -> Result<()> {
        let da = ad.da().clone();
        ensure!(
            mat.rows().same(da.layout()) && mat.cols().same(da.layout()),
            Incompatible,
            "the matrix does not belong to this grid"
        );
        let _e = log_event!("MatADPointApply");
        let cuda = self.cuda.clone();
        self.prepare_jacobian::<D>(ad, mat)?;
        self.x.update(&cuda, &da, x)?;
        let this = &*self;
        let j = this.jacobian.as_ref().expect("made above");
        mat.with_device_values_mut(|diag, offd| {
            for b in [diag, offd] {
                // SAFETY: zero writes the block's nnz values.
                unsafe {
                    launch(
                        &cuda,
                        MODULE,
                        source(),
                        &vec_kernel::<R>("zero"),
                        b.nnz,
                        &[KernelArg::U64(b.nnz as u64), KernelArg::U64(b.values)],
                    )?;
                }
            }
            for start in (0..j.m * D).step_by(LANES) {
                let mut args = vec![
                    KernelArg::U64(this.fun.ptr()),
                    KernelArg::U64(this.grid.ptr()),
                    KernelArg::U64(this.x.local.ptr()),
                    KernelArg::U64(j.offsets.ptr()),
                    KernelArg::U64(j.m as u64),
                    KernelArg::U64(j.box_shape.ptr()),
                    KernelArg::U64(j.positions.ptr()),
                    KernelArg::U64(diag.rowptr),
                    KernelArg::U64(offd.rowptr),
                    KernelArg::U64(diag.values),
                    KernelArg::U64(offd.values),
                    KernelArg::U64(start as u64),
                ];
                if let Some(scratch) = &j.scratch {
                    args.push(KernelArg::U64(scratch.ptr()));
                }
                // SAFETY: the pass reads the local vector of every ghosted point, m offsets and
                // m positions per owned point (found for this matrix), and the blocks' row
                // offsets, and adds to values in the rows of the thread's points; each of the
                // launched threads has a box of its own, in local memory or the scratch.
                unsafe { this.launch(&j.kernel, j.threads, &args)? };
            }
            Ok(())
        })
    }

    /// Makes the stencil, positions, and boxes of the AD Jacobian for `mat`'s pattern.
    #[track_caller]
    fn prepare_jacobian<const D: usize>(
        &mut self,
        ad: &AdJacobian<R>,
        mat: &CsrMat<R>,
    ) -> Result<()> {
        let da = ad.da().clone();
        let cuda = self.cuda.clone();
        if self.jacobian.as_ref().is_none_or(|j| j.pattern != mat.id()) {
            let (offsets, box_shape) = ad.device_stencil();
            let positions = grid_positions::<R>(&cuda, &da.numbering(), offsets, mat)?;
            let points = box_shape.len;
            let nbox = points * D;
            let m = offsets.len();
            let per_thread = nbox * size_of::<Dual<R, LANES>>();
            let most = (BOX_BYTES / per_thread / 256).max(1) * 256;
            let threads = launch_threads(self.points.min(most));
            let local = LOCAL_BOXES.contains(&points);
            let flat: Vec<GlobalIndex> = offsets.iter().flatten().copied().collect();
            self.jacobian = Some(Jacobian {
                pattern: mat.id(),
                offsets: DeviceArray::from_host(&cuda, &flat)?,
                m,
                box_shape: DeviceArray::from_bytes_of(&cuda, &box_shape)?,
                box_len: points,
                positions,
                threads,
                kernel: if local {
                    format!("jacobian{points}")
                } else {
                    "jacobian".into()
                },
                scratch: if local {
                    None
                } else {
                    Some(DeviceArray::zeros(&cuda, threads * nbox * (LANES + 1))?)
                },
                second: None,
            });
        }
        Ok(())
    }

    /// `a = dF/dp_k` and `b = d(dF/dp_k)/d eps` at `x` along the tangent `dx`, where the
    /// function reads its parameters `p + eps dp` with `p_k` seeded. The function must have
    /// been compiled with the second-order kernel (models and costs). Collective.
    #[track_caller]
    pub(crate) fn param_second(
        &mut self,
        da: &Da,
        x: &Vector<R>,
        dx: &Vector<R>,
        k: usize,
        a: &mut Vector<R>,
        b: &mut Vector<R>,
    ) -> Result<()> {
        let cuda = self.cuda.clone();
        self.dual_local(da, x, dx)?;
        if self.second.is_none() {
            let len = self.x.local.len();
            self.second = Some((
                DeviceArray::zeros(&cuda, 4 * len)?,
                DeviceArray::zeros(&cuda, 2 * da.owned().len() * da.dof())?,
            ));
        }
        let (Some(pa), Some(pb)) = (a.device_ptr_mut(), b.device_ptr_mut()) else {
            oxpetsc_core::bail!(Unsupported, "the vector is not in CUDA memory");
        };
        let n = self.x.local.len();
        let p = self.product.as_ref().expect("made by dual_local");
        let (nested, out) = self.second.as_ref().expect("made above");
        // SAFETY: lift reads 2 n values and writes 4 n.
        unsafe {
            launch(
                &cuda,
                MODULE,
                source(),
                &vec_kernel::<R>("lift"),
                n,
                &[
                    KernelArg::U64(n as u64),
                    KernelArg::U64(p.local.ptr()),
                    KernelArg::U64(nested.ptr()),
                ],
            )?;
        }
        // SAFETY: the kernel reads nested duals of every ghosted point and writes a pair per
        // owned value.
        unsafe {
            self.launch(
                "param_second",
                self.points,
                &[
                    KernelArg::U64(self.fun.ptr()),
                    KernelArg::U64(self.grid.ptr()),
                    KernelArg::U64(nested.ptr()),
                    KernelArg::U64(out.ptr()),
                    KernelArg::U64(k as u64),
                ],
            )?;
        }
        let m = out.len() / 2;
        // SAFETY: unpair reads 2 m values and writes m to each vector.
        unsafe {
            launch(
                &cuda,
                MODULE,
                source(),
                &vec_kernel::<R>("unpair"),
                m,
                &[
                    KernelArg::U64(m as u64),
                    KernelArg::U64(out.ptr()),
                    KernelArg::U64(pa),
                    KernelArg::U64(pb),
                ],
            )
        }
    }

    /// The local vector of duals `x + eps a` in the product's work space, as pairs.
    #[track_caller]
    fn dual_local(&mut self, da: &Da, x: &Vector<R>, a: &Vector<R>) -> Result<()> {
        let cuda = self.cuda.clone();
        if self.product.is_none() {
            let len = self.x.local.len();
            self.product = Some(Product {
                a: DeviceLocal::new(&cuda, da)?,
                local: DeviceArray::zeros(&cuda, 2 * len)?,
                f: DeviceArray::zeros(&cuda, 2 * da.owned().len() * da.dof())?,
            });
        }
        self.x.update(&cuda, da, x)?;
        let p = self.product.as_mut().expect("made above");
        p.a.update(&cuda, da, a)?;
        let n = self.x.local.len();
        // SAFETY: pair reads n values of each local vector and writes 2 n.
        unsafe {
            launch(
                &cuda,
                MODULE,
                source(),
                &vec_kernel::<R>("pair"),
                n,
                &[
                    KernelArg::U64(n as u64),
                    KernelArg::U64(self.x.local.ptr()),
                    KernelArg::U64(p.a.local.ptr()),
                    KernelArg::U64(p.local.ptr()),
                ],
            )
        }
    }

    /// Fills `mat` with the Jacobian at `x` and `mdot` with its derivative along the tangent
    /// `dx`, by nested dual numbers on the device. Both have the pattern of `ad`'s matrices.
    /// Collective.
    #[track_caller]
    pub(crate) fn jacobian_dual<const D: usize>(
        &mut self,
        ad: &AdJacobian<R>,
        x: &Vector<R>,
        dx: &Vector<R>,
        mat: &mut CsrMat<R>,
        mdot: &mut CsrMat<R>,
    ) -> Result<()> {
        let da = ad.da().clone();
        ensure!(
            mat.rows().same(da.layout()) && mat.cols().same(da.layout()),
            Incompatible,
            "the matrix does not belong to this grid"
        );
        ensure!(
            mat.id() != mdot.id()
                && mat.diag_block().values().len() == mdot.diag_block().values().len()
                && mat.offd_block().values().len() == mdot.offd_block().values().len(),
            Incompatible,
            "the matrices do not have one pattern"
        );
        let _e = log_event!("MatADPointApply");
        let cuda = self.cuda.clone();
        self.prepare_jacobian::<D>(ad, mat)?;
        self.dual_local(&da, x, dx)?;
        let (nd, no) = (
            mat.diag_block().values().len(),
            mat.offd_block().values().len(),
        );
        {
            let j = self.jacobian.as_mut().expect("made above");
            if j.second.is_none() {
                let nbox = j.box_len * D;
                j.second = Some(SecondJacobian {
                    values: [
                        DeviceArray::zeros(&cuda, 2 * nd.max(1))?,
                        DeviceArray::zeros(&cuda, 2 * no.max(1))?,
                    ],
                    scratch: if j.scratch.is_none() {
                        None
                    } else {
                        Some(DeviceArray::zeros(
                            &cuda,
                            2 * j.threads * nbox * (LANES + 1),
                        )?)
                    },
                });
            }
        }
        let this = &*self;
        let j = this.jacobian.as_ref().expect("made above");
        let s = j.second.as_ref().expect("made above");
        let p = this.product.as_ref().expect("made by dual_local");
        let kernel = j.kernel.replacen("jacobian", "jacobian_dual", 1);
        mat.with_device_values_mut(|diag, offd| {
            for (v, n) in s.values.iter().zip([2 * nd, 2 * no]) {
                // SAFETY: zero writes the 2 nnz values of the block's duals.
                unsafe {
                    launch(
                        &cuda,
                        MODULE,
                        source(),
                        &vec_kernel::<R>("zero"),
                        n,
                        &[KernelArg::U64(n as u64), KernelArg::U64(v.ptr())],
                    )?;
                }
            }
            for start in (0..j.m * D).step_by(LANES) {
                let mut args = vec![
                    KernelArg::U64(this.fun.ptr()),
                    KernelArg::U64(this.grid.ptr()),
                    KernelArg::U64(p.local.ptr()),
                    KernelArg::U64(j.offsets.ptr()),
                    KernelArg::U64(j.m as u64),
                    KernelArg::U64(j.box_shape.ptr()),
                    KernelArg::U64(j.positions.ptr()),
                    KernelArg::U64(diag.rowptr),
                    KernelArg::U64(offd.rowptr),
                    KernelArg::U64(s.values[0].ptr()),
                    KernelArg::U64(s.values[1].ptr()),
                    KernelArg::U64(start as u64),
                ];
                if let Some(scratch) = &s.scratch {
                    args.push(KernelArg::U64(scratch.ptr()));
                }
                // SAFETY: as in `jacobian`, on duals: the local vector holds pairs, the values
                // and scratch twice the reals.
                unsafe { this.launch(&kernel, j.threads, &args)? };
            }
            mdot.with_device_values_mut(|ddiag, doffd| {
                for (v, a, b) in [(&s.values[0], &diag, &ddiag), (&s.values[1], &offd, &doffd)] {
                    // SAFETY: unpair reads 2 nnz values and writes nnz to each block.
                    unsafe {
                        launch(
                            &cuda,
                            MODULE,
                            source(),
                            &vec_kernel::<R>("unpair"),
                            a.nnz,
                            &[
                                KernelArg::U64(a.nnz as u64),
                                KernelArg::U64(v.ptr()),
                                KernelArg::U64(a.values),
                                KernelArg::U64(b.values),
                            ],
                        )?;
                    }
                }
                Ok(())
            })
        })
    }
}

impl DeviceKernels {
    /// The CUDA C half of the module: the math functions that the Rust code calls, and the
    /// kernels, which call the Rust loops with each thread's first point and the stride.
    pub(crate) fn source(&self) -> &str {
        self.source.get_or_init(|| {
            let mut s = format!(
                "typedef unsigned long long u64;\n{}\n\
                 #define FIRST u64 first = blockIdx.x * (u64)blockDim.x + threadIdx.x, \
                 step = (u64)blockDim.x * gridDim.x;\n\
                 extern __shared__ __align__(16) unsigned char oxp_shared[];\n\
                 #define GROUP_SHARED (void*)(oxp_shared + (threadIdx.x / group) * stride), group\n\
                 extern \"C\" __device__ void oxp_syncwarp(unsigned m) {{ __syncwarp(m); }}\n\
                 extern \"C\" __device__ void oxp_atomic_add(double* p, double v) {{ atomicAdd(p, v); }}\n\
                 extern \"C\" __device__ void oxp_atomic_add_f32(float* p, float v) {{ atomicAdd(p, v); }}\n",
                oxpetsc_kernel::CUDA_WRAPPERS
            );
            for e in &self.entries {
                let n = e.name;
                if e.dim > 0 && e.seeded {
                    for sfx in ["", "_dual", "_dual2"] {
                        s += &fe_cost_wrappers(n, sfx);
                    }
                    continue;
                }
                if e.dim > 0 {
                    for sfx in ["", "_f32"] {
                        s += &if e.time {
                            fe_time_wrappers(n, sfx)
                        } else {
                            fe_wrappers(n, sfx)
                        };
                    }
                    if e.time {
                        // Pairs of values and tangents, for second-order passes, and nested
                        // pairs with a seeded parameter.
                        s += &fe_time_wrappers(n, "_dual");
                        s += &fe_time_wrappers(n, "_dual2");
                    }
                    continue;
                }
                for (k, sfx) in
                    ["residual", "product"].into_iter().flat_map(|k| [(k, ""), (k, "_f32")])
                {
                    s += &format!(
                        "extern \"C\" __device__ void oxp_{n}_{k}{sfx}(const void*, const void*, \
                         const void*, void*, u64, u64);\n\
                         extern \"C\" __global__ void {n}_{k}{sfx}(const void* fun, const void* grid, \
                         const void* local, void* f) {{ FIRST oxp_{n}_{k}{sfx}(fun, grid, local, f, \
                         first, step); }}\n"
                    );
                }
                if e.seeded {
                    for sfx in ["", "_f32"] {
                        s += &format!(
                            "extern \"C\" __device__ void oxp_{n}_param_second{sfx}(const void*, \
                             const void*, const void*, void*, u64, u64, u64);\n\
                             extern \"C\" __global__ void {n}_param_second{sfx}(const void* fun, \
                             const void* grid, const void* local, void* out, u64 seed) {{ FIRST \
                             oxp_{n}_param_second{sfx}(fun, grid, local, out, seed, first, step); }}\n"
                        );
                    }
                }
                let boxes = LOCAL_BOXES.iter().map(|b| (b.to_string(), ""));
                let boxes: Vec<_> = boxes.chain([(String::new(), ", void* scratch")]).collect();
                let boxes = ["jacobian", "jacobian_dual"]
                    .into_iter()
                    .flat_map(|k| boxes.iter().cloned().map(move |b| (k, b)));
                for ((k, (b, scratch)), sfx) in boxes.flat_map(|b| [(b.clone(), ""), (b, "_f32")]) {
                    let (decl, arg) = if scratch.is_empty() {
                        ("", "")
                    } else {
                        ("void*, ", "scratch, ")
                    };
                    s += &format!(
                        "extern \"C\" __device__ void oxp_{n}_{k}{b}{sfx}(const void*, \
                         const void*, const void*, const void*, u64, const void*, const void*, \
                         const void*, const void*, void*, void*, u64, {decl}u64, u64);\n\
                         extern \"C\" __global__ void {n}_{k}{b}{sfx}(const void* fun, \
                         const void* grid, const void* local, const void* offsets, u64 m, \
                         const void* box, const void* positions, const void* drows, \
                         const void* orows, void* dvals, void* ovals, u64 start{scratch}) {{ FIRST oxp_{n}_{k}{b}{sfx}(fun, grid, local, offsets, m, \
                         box, positions, drows, orows, dvals, ovals, start, {arg}first, step); \
                         }}\n"
                    );
                }
            }
            s
        })
    }
}

/// The CUDA C kernels of a finite element model, for simplices (10) and tensor cells (27): a group
/// of `group` threads per cell, each with `stride` bytes of the dynamic shared memory.
fn fe_wrappers(n: &str, sfx: &str) -> String {
    let mut s = String::new();
    for b in [10, 27] {
        s += &format!(
            "extern \"C\" __device__ void oxp_{n}_residual{b}{sfx}(const void*, const void*, \
             const void*, const void*, void*, const void*, u64, void*, u64, u64, u64);\n\
             extern \"C\" __global__ void {n}_residual{b}{sfx}(const void* model, const void* space, \
             const void* x, const void* xg, void* f, const void* cells, u64 ncells, u64 stride, u64 group) \
             {{ FIRST oxp_{n}_residual{b}{sfx}(model, space, x, xg, f, cells, ncells, GROUP_SHARED, \
             first, step); }}\n\
             extern \"C\" __device__ void oxp_{n}_product{b}{sfx}(const void*, const void*, \
             const void*, const void*, const void*, const void*, void*, const void*, u64, void*, \
             u64, u64, u64);\n\
             extern \"C\" __global__ void {n}_product{b}{sfx}(const void* model, const void* space, \
             const void* x, const void* xg, const void* a, const void* ag, void* y, \
             const void* cells, u64 ncells, u64 stride, u64 group) {{ FIRST oxp_{n}_product{b}{sfx}(model, space, \
             x, xg, a, ag, y, cells, ncells, GROUP_SHARED, first, step); }}\n\
             extern \"C\" __device__ void oxp_{n}_jacobian{b}{sfx}(const void*, const void*, \
             const void*, const void*, const void*, u64, const void*, const void*, void*, \
             const void*, const void*, void*, u64, u64, void*, u64, u64, u64);\n\
             extern \"C\" __global__ void {n}_jacobian{b}{sfx}(const void* model, const void* space, \
             const void* x, const void* xg, const void* cells, u64 ncells, const void* drows, \
             const void* dcols, void* dvals, const void* orows, const void* ocols, void* ovals, \
             u64 pre, u64 chunk, u64 stride, u64 group) {{ FIRST oxp_{n}_jacobian{b}{sfx}(model, space, x, xg, \
             cells, ncells, drows, dcols, dvals, orows, ocols, ovals, pre, chunk, GROUP_SHARED, \
             first, step); }}\n"
        );
    }
    s
}

/// A `__global__` kernel `{n}_{k}` with parameters `params` that calls the Rust loop
/// `oxp_{n}_{k}` with the group's shared memory, its first thread, and the stride.
fn warp_kernel(n: &str, k: &str, params: &[&str]) -> String {
    let types: Vec<&str> = params
        .iter()
        .map(|p| p.rsplit_once(' ').map_or(*p, |(t, _)| t))
        .collect();
    let names: Vec<&str> = params
        .iter()
        .map(|p| p.rsplit_once(' ').map_or(*p, |(_, n)| n))
        .collect();
    format!(
        "extern \"C\" __device__ void oxp_{n}_{k}({}, void*, u64, u64, u64);\n\
         extern \"C\" __global__ void {n}_{k}({}, u64 stride, u64 group) {{ FIRST oxp_{n}_{k}({}, \
         GROUP_SHARED, first, step); }}\n",
        types.join(", "),
        params.join(", "),
        names.join(", ")
    )
}

/// The CUDA C kernels of a finite element cost: the gradient (`tresidual`, as a time model's
/// residual) for the scalars that have one, and the sums, a thread per cell.
fn fe_cost_wrappers(n: &str, sfx: &str) -> String {
    const TIME: [&str; 8] = [
        "double t",
        "u64 sel",
        "double c0",
        "double ra",
        "double rb",
        "double cbt",
        "const void* params",
        "u64 np",
    ];
    let head = [
        "const void* model",
        "const void* space",
        "const void* x",
        "const void* xg",
    ];
    let mut s = String::new();
    for b in [10, 27] {
        if sfx != "_dual2" {
            let residual: Vec<&str> = [
                &head[..],
                &["const void* z", "const void* zg", "void* f"],
                &TIME,
                &["const void* cells", "u64 ncells"],
            ]
            .concat();
            s += &warp_kernel(n, &format!("tresidual{b}{sfx}"), &residual);
        }
        s += &format!(
            "extern \"C\" __device__ void oxp_{n}_csum{b}{sfx}(const void*, const void*, \
             const void*, const void*, void*, double, u64, const void*, u64, u64, u64, u64);\n\
             extern \"C\" __global__ void {n}_csum{b}{sfx}(const void* model, const void* space, \
             const void* x, const void* xg, void* out, double t, u64 terminal, \
             const void* params, u64 np, u64 ncells) {{ FIRST oxp_{n}_csum{b}{sfx}(model, space, \
             x, xg, out, t, terminal, params, np, ncells, first, step); }}\n"
        );
    }
    s
}

/// The CUDA C kernels of a time-dependent finite element model, as [`fe_wrappers`].
fn fe_time_wrappers(n: &str, sfx: &str) -> String {
    const TIME: [&str; 8] = [
        "double t",
        "u64 sel",
        "double c0",
        "double ra",
        "double rb",
        "double cbt",
        "const void* params",
        "u64 np",
    ];
    let head = [
        "const void* model",
        "const void* space",
        "const void* x",
        "const void* xg",
    ];
    let cells = ["const void* cells", "u64 ncells"];
    let rate = ["const void* z", "const void* zg"];
    let mut s = String::new();
    for b in [10, 27] {
        let residual: Vec<&str> = [&head[..], &rate, &["void* f"], &TIME, &cells].concat();
        s += &warp_kernel(n, &format!("tresidual{b}{sfx}"), &residual);
        let product: Vec<&str> = [
            &head[..],
            &["const void* a", "const void* ag"],
            &rate,
            &["void* y"],
            &TIME,
            &cells,
        ]
        .concat();
        s += &warp_kernel(n, &format!("tproduct{b}{sfx}"), &product);
        let jacobian: Vec<&str> = [
            &head[..],
            &rate,
            &TIME,
            &cells,
            &[
                "const void* drows",
                "const void* dcols",
                "void* dvals",
                "const void* orows",
                "const void* ocols",
                "void* ovals",
                "double au",
                "double at",
                "u64 chunk",
            ],
        ]
        .concat();
        s += &warp_kernel(n, &format!("tjacobian{b}{sfx}"), &jacobian);
    }
    s
}

// Dual numbers of one derivative are pairs of f64 in device memory.
const _: () = assert!(size_of::<Dual<f64, 1>>() == 2 * size_of::<f64>());
