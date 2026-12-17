//! Grid matrices formed in CUDA memory.

use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::{GlobalIndex, LocalIndex, Result, Scalar};
use oxpetsc_mat::DeviceRows;
use oxpetsc_vec::cuda::{DeviceArray, HEADER, KernelArg, launch, suffix};
use std::sync::{Arc, OnceLock};

const MODULE: &str = "oxpetsc_dm";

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
"#;

fn source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let idx = if size_of::<LocalIndex>() == 4 {
            "int"
        } else {
            "long long"
        };
        format!("{HEADER}typedef {idx} idx;\n{KERNELS}")
    })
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
