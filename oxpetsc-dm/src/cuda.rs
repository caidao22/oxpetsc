//! Grid matrices formed in CUDA memory, and pointwise functions run there.

use crate::device::DeviceKernels;
use crate::point::Walk;
use crate::{AdJacobian, Da};
use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::{Dual, GlobalIndex, LocalIndex, Result, Scalar, ensure, log, log_event};
use oxpetsc_kernel::device::{DeviceGrid, LANES, LOCAL_BOXES};
use oxpetsc_mat::{CsrMat, DeviceRows};
use oxpetsc_vec::cuda::{
    DeviceArray, HEADER, KernelArg, launch, launch_linked, launch_threads, suffix,
};
use oxpetsc_vec::{SfDeviceBuffers, Vector};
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

// Local vectors: the owned values of x in their rows, the ghosts at their positions, duals with
// value x and derivative a, the derivatives of duals, and zeros.
extern "C" __global__ void owned_to_local(u64 n, const double* x, double* local, u64 row, u64 ym,
    u64 ldy, u64 ldz, u64 base) {
  LOOP(e, n) {
    u64 r = e / row, c = e % row;
    local[base + (r % ym) * ldy + (r / ym) * ldz + c] = x[e];
  }
}
extern "C" __global__ void place(u64 n, const double* in, const u64* at, double* out) {
  LOOP(e, n) out[at[e]] = in[e];
}
extern "C" __global__ void pair(u64 n, const double* x, const double* a, double* out) {
  LOOP(e, n) { out[2 * e] = x[e]; out[2 * e + 1] = a[e]; }
}
extern "C" __global__ void derivative(u64 n, const double* f, double* y) {
  LOOP(e, n) y[e] = f[2 * e + 1];
}
extern "C" __global__ void zero(u64 n, double* y) { LOOP(e, n) y[e] = 0.0; }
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

/// The memory of the AD Jacobian's stencil boxes over all threads, in bytes. Fewer threads than
/// points keep the boxes in cache.
const BOX_BYTES: usize = 1 << 27;

/// A local vector in CUDA memory and what updating its ghosts needs.
struct DeviceLocal {
    local: DeviceArray<f64>,
    ghosts: DeviceArray<f64>,
    positions: DeviceArray<u64>,
    buffers: SfDeviceBuffers<f64>,
}

impl DeviceLocal {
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
    fn update(&mut self, cuda: &Cuda, da: &Da, x: &Vector<f64>) -> Result<()> {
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
                "owned_to_local",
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
                "place",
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
pub(crate) struct DevicePoints {
    cuda: Arc<Cuda>,
    kernels: Arc<DeviceKernels>,
    at: usize,
    name: &'static str,
    fun: DeviceArray<u64>,
    grid: DeviceArray<u64>,
    points: usize,
    flops: f64,
    x: DeviceLocal,
    product: Option<Product>,
    jacobian: Option<Jacobian>,
}

/// The work space of AD products: the local `a`, and duals of the local vector and residual.
struct Product {
    a: DeviceLocal,
    local: DeviceArray<f64>,
    f: DeviceArray<f64>,
}

/// The work space of the AD Jacobian: the stencil, its box, the positions of each owned point's
/// stencil in its rows, and the threads' boxes.
struct Jacobian {
    // The matrix the positions belong to.
    pattern: u64,
    offsets: DeviceArray<GlobalIndex>,
    m: usize,
    box_shape: DeviceArray<u64>,
    positions: DeviceArray<i32>,
    threads: usize,
    // The kernel, and for boxes that do not fit in local memory, their scratch memory.
    kernel: String,
    scratch: Option<DeviceArray<f64>>,
}

impl DevicePoints {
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
            fun: DeviceArray::from_bytes_of(cuda, fun)?,
            grid: DeviceArray::from_bytes_of(cuda, &grid)?,
            points: walk.owned.len(),
            flops,
            x: DeviceLocal::new(cuda, da)?,
            product: None,
            jacobian: None,
        })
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

    /// Launches kernel `kernel` of the function with one thread per entry for `len` entries.
    ///
    /// # Safety
    ///
    /// As [`launch_linked`].
    #[track_caller]
    unsafe fn launch(&self, kernel: &str, len: usize, args: &[KernelArg]) -> Result<()> {
        let k = &self.kernels;
        let name = format!("{}_{kernel}", self.name);
        // SAFETY: by the caller's contract.
        unsafe { launch_linked(&self.cuda, k.module, k.ptx, k.source(), &name, len, args) }
    }

    /// `f = F(x)`, as `Da::eval_points`. Collective.
    #[track_caller]
    pub(crate) fn residual(&mut self, da: &Da, x: &Vector<f64>, f: &mut Vector<f64>) -> Result<()> {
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
        x: &Vector<f64>,
        a: &Vector<f64>,
        y: &mut Vector<f64>,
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
                "pair",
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
                "derivative",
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
    /// stencil and positions. Collective.
    #[track_caller]
    pub(crate) fn jacobian<const D: usize>(
        &mut self,
        ad: &mut AdJacobian<f64>,
        x: &Vector<f64>,
        mat: &mut CsrMat<f64>,
    ) -> Result<()> {
        let da = ad.da().clone();
        ensure!(
            mat.rows().same(da.layout()) && mat.cols().same(da.layout()),
            Incompatible,
            "the matrix does not belong to this grid"
        );
        let _e = log_event!("MatADPointApply");
        let cuda = self.cuda.clone();
        if self.jacobian.as_ref().is_none_or(|j| j.pattern != mat.id()) {
            let (offsets, box_shape, positions) = ad.device_parts::<D>(mat)?;
            let points = box_shape.len;
            let nbox = points * D;
            let m = offsets.len();
            let per_thread = nbox * size_of::<Dual<f64, LANES>>();
            let most = (BOX_BYTES / per_thread / 256).max(1) * 256;
            let threads = launch_threads(self.points.min(most));
            let local = LOCAL_BOXES.contains(&points);
            let flat: Vec<GlobalIndex> = offsets.iter().flatten().copied().collect();
            let positions: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
            self.jacobian = Some(Jacobian {
                pattern: mat.id(),
                offsets: DeviceArray::from_host(&cuda, &flat)?,
                m,
                box_shape: DeviceArray::from_bytes_of(&cuda, &box_shape)?,
                positions: DeviceArray::from_host(&cuda, &positions)?,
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
            });
        }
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
                        "zero",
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
}

impl DeviceKernels {
    /// The CUDA C half of the module: the math functions that the Rust code calls, and the
    /// kernels, which call the Rust loops with each thread's first point and the stride.
    pub(crate) fn source(&self) -> &str {
        self.source.get_or_init(|| {
            let mut s = format!(
                "typedef unsigned long long u64;\n{}\n\
                 #define FIRST u64 first = blockIdx.x * (u64)blockDim.x + threadIdx.x, \
                 step = (u64)blockDim.x * gridDim.x;\n",
                oxpetsc_kernel::CUDA_WRAPPERS
            );
            for e in &self.entries {
                let n = e.name;
                for k in ["residual", "product"] {
                    s += &format!(
                        "extern \"C\" __device__ void oxp_{n}_{k}(const void*, const void*, \
                         const void*, void*, u64, u64);\n\
                         extern \"C\" __global__ void {n}_{k}(const void* fun, const void* grid, \
                         const void* local, void* f) {{ FIRST oxp_{n}_{k}(fun, grid, local, f, \
                         first, step); }}\n"
                    );
                }
                let boxes = LOCAL_BOXES.iter().map(|b| (b.to_string(), ""));
                for (b, scratch) in boxes.chain([(String::new(), ", void* scratch")]) {
                    let (decl, arg) = if scratch.is_empty() {
                        ("", "")
                    } else {
                        ("void*, ", "scratch, ")
                    };
                    s += &format!(
                        "extern \"C\" __device__ void oxp_{n}_jacobian{b}(const void*, \
                         const void*, const void*, const void*, u64, const void*, const void*, \
                         const void*, const void*, void*, void*, u64, {decl}u64, u64);\n\
                         extern \"C\" __global__ void {n}_jacobian{b}(const void* fun, \
                         const void* grid, const void* local, const void* offsets, u64 m, \
                         const void* box, const void* positions, const void* drows, \
                         const void* orows, void* dvals, void* ovals, u64 start{scratch}) {{ FIRST oxp_{n}_jacobian{b}(fun, grid, local, offsets, m, \
                         box, positions, drows, orows, dvals, ovals, start, {arg}first, step); \
                         }}\n"
                    );
                }
            }
            s
        })
    }
}

// Dual numbers of one derivative are pairs of f64 in device memory.
const _: () = assert!(size_of::<Dual<f64, 1>>() == 2 * size_of::<f64>());
