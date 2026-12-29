//! Finite element assembly in CUDA memory (decision 34): the space's tables on the device, cells
//! by color, and launches of the model's compiled loops.

use crate::{DeviceAssembly, Space};
use oxpetsc_core::RealScalar;
use oxpetsc_core::{LocalIndex, Result, bail, ensure};
use oxpetsc_dm::{DeviceKernels, point_suffix, zero_device};
use oxpetsc_kernel::fe::cell::Facet;
use oxpetsc_kernel::fe::device::{
    DeviceSpace, Raw, jacobian_rows, jacobian_shared, residual_shared,
};
use oxpetsc_mat::CsrMat;
use oxpetsc_vec::cuda::{Cuda, DeviceArray, KernelArg};
use oxpetsc_vec::{SfDeviceBuffers, Vector};
use std::cell::{RefCell, RefMut};
use std::sync::Arc;

/// Whether a model runs on the device: not yet known, no device, yes, or not, and why.
pub(crate) enum OnDevice<R: RealScalar> {
    Unknown,
    No,
    Yes(Box<DeviceFe<R>>),
    Unavailable(String),
}

/// Where to find a model's compiled loops.
type Find = fn() -> std::result::Result<Option<(Arc<DeviceKernels>, &'static str)>, String>;

impl<R: RealScalar> OnDevice<R> {
    /// The model on the communicator's CUDA device, opened on first use with the Dirichlet
    /// values `bc` and the loops `find` gives, or `None` without a device.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the communicator has a device but the model has no GPU code there.
    #[track_caller]
    pub(crate) fn open<'s, M>(
        state: &'s RefCell<OnDevice<R>>,
        space: &Space<'_>,
        model: &M,
        bc: impl FnOnce() -> Vec<f64>,
        find: Find,
    ) -> Result<Option<RefMut<'s, DeviceFe<R>>>> {
        let mut st = state.borrow_mut();
        if let OnDevice::Unknown = *st {
            *st = match space.mesh().comm().device().cuda() {
                None => OnDevice::No,
                Some(cuda) => match find() {
                    Ok(Some((kernels, name))) => {
                        match DeviceFe::new(cuda, space, model, &bc(), kernels, name) {
                            Ok(d) => OnDevice::Yes(Box::new(d)),
                            Err(e) if e.kind() == oxpetsc_core::ErrorKind::Unsupported => {
                                OnDevice::Unavailable(e.to_string())
                            }
                            Err(e) => return Err(e),
                        }
                    }
                    Ok(None) => OnDevice::Unavailable(format!(
                        "{} has no GPU code; compile it with oxpetsc_build::fe_models (or \
                         fe_time_models) and load it with load_device_kernels",
                        std::any::type_name::<M>()
                    )),
                    Err(why) => OnDevice::Unavailable(why),
                },
            };
        }
        if let OnDevice::Unavailable(why) = &*st {
            oxpetsc_core::note_host_fallback(space.mesh().comm(), why);
            return Ok(None);
        }
        Ok(RefMut::filter_map(st, |s| match s {
            OnDevice::Yes(p) => Some(&mut **p),
            _ => None,
        })
        .ok())
    }
}

/// Groups of a Jacobian launch whose cell matrix rows are in global memory (a warp each), a
/// multiple of the warps of a block.
const GLOBAL_GROUPS: usize = 1024;

/// The device half of an [`FeResidual`](crate::FeResidual).
pub(crate) struct DeviceFe<R: RealScalar> {
    cuda: Arc<Cuda>,
    kernels: Arc<DeviceKernels>,
    name: &'static str,
    // 10 for simplices, 27 for tensor cells.
    bound: usize,
    nodes: usize,
    // Quadrature points of a cell.
    points: usize,
    components: usize,
    dim: usize,
    model: DeviceArray<u64>,
    // Whether the loops take rates (a cost's do not).
    rate: bool,
    host_space: DeviceSpace,
    space: DeviceArray<u64>,
    // Arrays that `space` points into.
    _f64: Vec<DeviceArray<f64>>,
    _u32: Vec<DeviceArray<u32>>,
    _local: Vec<DeviceArray<LocalIndex>>,
    _i32: DeviceArray<i32>,
    _bytes: Vec<DeviceArray<u64>>,
    ghost_cols: Option<DeviceArray<LocalIndex>>,
    // The Jacobian's cell matrix rows when they do not fit in shared memory.
    rows: Option<DeviceArray<R>>,
    // The Dirichlet values and their time derivatives, and the time they are for.
    bc: DeviceArray<f64>,
    bct: DeviceArray<f64>,
    bc_time: Option<u64>,
    params: Option<(DeviceArray<f64>, usize)>,
    // The cells with owned values, color after color: colors[k]..colors[k + 1].
    cells: DeviceArray<u32>,
    colors: Vec<usize>,
    ghosts: [DeviceArray<R>; 3],
    buffers: [SfDeviceBuffers<R>; 3],
}

/// How the Jacobian loop runs: the bytes of a value, the points a pass takes, whether the rows
/// of the cell matrix are in global memory, and the most groups.
#[derive(Clone, Copy)]
struct JacobianPlan {
    elem: usize,
    chunk: usize,
    global: bool,
    max_groups: usize,
}

/// The time arguments of the loops of a time-dependent model: the time, the terms of `F`
/// (0 none, 1 both, 2 stiff, 3 nonstiff), and the rates `c0 + ra z + rb x` of free values
/// (`z` optional) and `c0 + cbt bct` of constrained ones.
#[derive(Clone, Copy)]
pub(crate) struct TimeArgs<'v, R: RealScalar> {
    pub(crate) t: f64,
    pub(crate) sel: u32,
    pub(crate) c0: f64,
    pub(crate) ra: f64,
    pub(crate) rb: f64,
    pub(crate) cbt: f64,
    pub(crate) z: Option<&'v Vector<R>>,
}

/// Colors the cells with owned values so that no two cells of a color share a node, or with
/// atomic assembly puts them in one color in mesh order; returns the cells color after color and
/// where each color starts.
fn color_cells(s: &Space<'_>) -> Result<(Vec<u32>, Vec<usize>)> {
    let atomic = s.device_assembly() == DeviceAssembly::Atomic;
    let nc = s.components();
    let owned = 0..s.owned_free as i64;
    let mut used = vec![0u128; s.num_nodes()];
    let mut by_color: Vec<Vec<u32>> = Vec::new();
    for c in 0..s.mesh().num_cells() {
        let nodes = s.cell_nodes(c);
        let has_owned = nodes
            .iter()
            .any(|&n| (0..nc).any(|k| owned.contains(&s.slots[n as usize * nc + k])));
        if !has_owned {
            continue;
        }
        if atomic {
            by_color.resize(1, Vec::new());
            by_color[0].push(c as u32);
            continue;
        }
        let taken = nodes.iter().fold(0u128, |m, &n| m | used[n as usize]);
        ensure!(
            taken != u128::MAX,
            Unsupported,
            "cells that need more than 128 colors"
        );
        let color = taken.trailing_ones() as usize;
        for &n in nodes {
            used[n as usize] |= 1 << color;
        }
        if by_color.len() <= color {
            by_color.resize(color + 1, Vec::new());
        }
        by_color[color].push(c as u32);
    }
    let mut colors = vec![0];
    let mut cells = Vec::new();
    for v in by_color {
        cells.extend(v);
        colors.push(cells.len());
    }
    Ok((cells, colors))
}

impl<R: RealScalar> DeviceFe<R> {
    /// Uploads the tables of `s`, the Dirichlet values `bc`, and the model `model` for the
    /// compiled loops `name` of `kernels`.
    #[track_caller]
    pub(crate) fn new<M>(
        cuda: &Arc<Cuda>,
        s: &Space<'_>,
        model: &M,
        bc: &[f64],
        kernels: Arc<DeviceKernels>,
        name: &'static str,
    ) -> Result<Self> {
        ensure!(
            size_of::<LocalIndex>() == 4,
            Unsupported,
            "GPU assembly needs 32-bit local indices"
        );
        let t = s.tables();
        let nc = s.components();
        let nn = t.nodes;
        // The device Jacobian unrolls its rows for these cells (oxpetsc-kernel's add_row).
        let d = s.mesh().dim();
        ensure!(
            matches!((d, nn), (2, 3 | 4 | 6 | 9) | (3, 4 | 8 | 10 | 27)),
            Unsupported,
            "GPU assembly takes Lagrange cells of degree 1 and 2, not {nn} nodes in {d}-D"
        );
        let mut f64s = Vec::new();
        let mut up = |v: &[f64]| -> Result<Raw<f64>> {
            if v.is_empty() {
                return Ok(Raw::new(0, 0));
            }
            let a = DeviceArray::from_host(cuda, v)?;
            let r = Raw::new(a.ptr(), v.len() as u64);
            f64s.push(a);
            Ok(r)
        };
        let tab = |up: &mut dyn FnMut(&[f64]) -> Result<Raw<f64>>,
                   t: Option<&oxpetsc_kernel::fe::cell::Tab<'_>>|
         -> Result<[Raw<f64>; 2]> {
            Ok(match t {
                Some(t) => [up(t.values)?, up(t.grads)?],
                None => [Raw::new(0, 0); 2],
            })
        };
        let coords = up(t.coords)?;
        let weights = up(t.weights)?;
        let bary = up(t.bary)?;
        let tab_ = tab(&mut up, Some(&t.tab))?;
        let geometry = up(t.geometry)?;
        let geo = tab(&mut up, t.geo.as_ref())?;
        let facet_weights = up(t.facet_weights)?;
        let facet_bary = up(t.facet_bary)?;
        let facet_tab = tab(&mut up, Some(&t.facet_tab))?;
        let geo_facet_tab = tab(&mut up, Some(&t.geo_facet_tab))?;
        let bc_dev = DeviceArray::from_host(cuda, if bc.is_empty() { &[0.0] } else { bc })?;
        let bct_dev = DeviceArray::zeros(cuda, bc.len().max(1))?;
        let bc_ = Raw::new(bc_dev.ptr(), bc.len() as u64);
        let bct_ = Raw::new(bct_dev.ptr(), bc.len() as u64);
        let mut u32s = Vec::new();
        let mut up32 = |v: &[u32]| -> Result<Raw<u32>> {
            if v.is_empty() {
                return Ok(Raw::new(0, 0));
            }
            let a = DeviceArray::from_host(cuda, v)?;
            let r = Raw::new(a.ptr(), v.len() as u64);
            u32s.push(a);
            Ok(r)
        };
        let facet_ptr = up32(t.facet_ptr)?;
        let natural = s.natural_names();
        let mut name_ptr = vec![0u32];
        let mut names = Vec::new();
        for n in natural {
            names.extend_from_slice(n.as_bytes());
            name_ptr.push(names.len() as u32);
        }
        let name_ptr_ = up32(&name_ptr)?;
        // Components of lower degree and the entities of the nodes after the vertices.
        let (mut low, mut ent_ptr, mut ent) = (0u64, vec![0u32], Vec::new());
        if s.mixed {
            ensure!(
                nc <= 64,
                Unsupported,
                "GPU assembly mixes degrees in up to 64 components"
            );
            for (k, &l) in s.low.iter().enumerate() {
                low |= (l as u64) << k;
            }
            for e in &s.entities[t.verts..nn] {
                ent.extend(e.iter().map(|&v| v as u32));
                ent_ptr.push(ent.len() as u32);
            }
        }
        let ent_ptr_ = up32(&ent_ptr)?;
        let ent_ = up32(&ent)?;
        let mut bytes = Vec::new();
        let mut up_bytes = |b: &[u8]| -> Result<u64> {
            if b.is_empty() {
                return Ok(0);
            }
            let mut w = vec![0u64; b.len().div_ceil(8)];
            // SAFETY: w holds at least b.len() bytes.
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), w.as_mut_ptr().cast(), b.len()) };
            let a = DeviceArray::from_host(cuda, &w)?;
            let p = a.ptr();
            bytes.push(a);
            Ok(p)
        };
        let names_ = Raw::new(up_bytes(&names)?, names.len() as u64);
        // SAFETY: Facet is repr(C) plain data without padding (two u32 and four f64, 40 bytes).
        let facet_bytes = unsafe {
            std::slice::from_raw_parts(t.facets.as_ptr().cast::<u8>(), size_of_val(t.facets))
        };
        const _: () = assert!(size_of::<Facet>() == 40);
        let facets = Raw::new(up_bytes(facet_bytes)?, t.facets.len() as u64);
        let cells_ = DeviceArray::from_host(cuda, t.cells)?;
        let cells_raw = Raw::new(cells_.ptr(), t.cells.len() as u64);
        let mut slots = Vec::with_capacity(s.mesh().num_cells() * nn * nc);
        for c in 0..s.mesh().num_cells() {
            for &n in s.cell_nodes(c) {
                for k in 0..nc {
                    let slot = s.slots[n as usize * nc + k];
                    slots.push(match slot {
                        i64::MIN => i32::MIN,
                        _ => i32::try_from(slot).map_err(|_| {
                            oxpetsc_core::Error::new(
                                oxpetsc_core::ErrorKind::Unsupported,
                                "GPU assembly needs fewer than 2^31 values per process",
                            )
                        })?,
                    });
                }
            }
        }
        let slots_ = DeviceArray::from_host(cuda, &slots)?;
        let host_space = DeviceSpace {
            nodes: nn as u64,
            verts: t.verts as u64,
            owned: s.owned_free as u64,
            tensor: t.geo.is_some() as u64,
            cells: cells_raw,
            coords,
            weights,
            bary,
            tab: tab_,
            geometry,
            geo,
            facet_weights,
            facet_bary,
            facet_tab,
            geo_facet_tab,
            facet_ptr,
            facets,
            slots: Raw::new(slots_.ptr(), slots.len() as u64),
            ghost_cols: Raw::new(0, 0),
            bc: bc_,
            bct: bct_,
            names: names_,
            name_ptr: name_ptr_,
            low,
            ent_ptr: ent_ptr_,
            ent: ent_,
            rows: Raw::new(0, 0),
        };
        let (cells, colors) = color_cells(s)?;
        let nghosts = s.ghosts().len();
        Ok(DeviceFe {
            cuda: cuda.clone(),
            kernels,
            name,
            bound: if t.geo.is_some() { 27 } else { 10 },
            nodes: nn,
            points: t.weights.len(),
            components: nc,
            dim: s.mesh().dim(),
            model: DeviceArray::from_bytes_of(cuda, model)?,
            rate: true,
            space: DeviceArray::from_bytes_of(cuda, &host_space)?,
            host_space,
            _f64: f64s,
            _u32: u32s,
            _local: vec![cells_],
            _i32: slots_,
            _bytes: bytes,
            ghost_cols: None,
            rows: None,
            bc: bc_dev,
            bct: bct_dev,
            bc_time: None,
            params: None,
            cells: DeviceArray::from_host(cuda, &cells)?,
            colors,
            ghosts: [
                DeviceArray::zeros(cuda, nghosts)?,
                DeviceArray::zeros(cuda, nghosts)?,
                DeviceArray::zeros(cuda, nghosts)?,
            ],
            buffers: Default::default(),
        })
    }

    /// The device address of `x` and of its ghost values in buffer `i`, after the exchange.
    /// Collective.
    #[track_caller]
    fn ghosted(&mut self, s: &Space<'_>, x: &Vector<R>, i: usize) -> Result<[u64; 2]> {
        let Some(px) = x.device_ptr() else {
            bail!(Unsupported, "the vector is not in CUDA memory");
        };
        if s.mesh().comm().size() == 1 {
            return Ok([px, px]);
        }
        // A process without ghosts still sends to the others.
        let pending = s.sf().bcast_device_begin(x, &mut self.buffers[i])?;
        pending.end(&mut self.ghosts[i])?;
        let g = if self.ghosts[i].is_empty() {
            px
        } else {
            self.ghosts[i].ptr()
        };
        Ok([px, g])
    }

    /// Launches `kernel` once per color with a group of threads per cell, `shared(width)` bytes of
    /// shared memory per group of `width`, and at most `max_groups` groups; `args` follow the
    /// model and the space, and precede the cells. With `wide`, groups take a warp.
    ///
    /// # Safety
    ///
    /// As the kernel's loop.
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    unsafe fn per_color(
        &self,
        kernel: &str,
        suffix: &str,
        shared: impl Fn(usize) -> usize,
        wide: bool,
        max_groups: usize,
        args: &[KernelArg],
        tail: &[KernelArg],
    ) -> Result<()> {
        let name = format!("{}_{kernel}{}{suffix}", self.name, self.bound);
        // Up to 8 warps a block within the 48 KB that needs no opt-in.
        let block = |width: usize| {
            let warps = (48 * 1024 / (32 / width * shared(width))).clamp(1, 8);
            let threads = 32 * warps;
            (threads as u32, (threads / width * shared(width)) as u32)
        };
        // Blocks that run at once, per width (1 to 32).
        let mut resident = [0usize; 6];
        let mut resident_at = |width: usize| -> Result<usize> {
            let slot = &mut resident[width.trailing_zeros() as usize];
            if *slot == 0 {
                let (threads, bytes) = block(width);
                *slot = self
                    .kernels
                    .resident_blocks(&self.cuda, &name, threads, bytes)?
                    as usize;
            }
            Ok(*slot)
        };
        let slots = resident_at(32)? * block(32).0 as usize;
        // Lanes beyond the cell's values and points idle.
        let busy = (self.nodes * self.components).max(self.points);
        let most = if wide {
            32
        } else {
            busy.next_power_of_two().min(32)
        };
        for w in self.colors.windows(2) {
            let n = w[1] - w[0];
            // A lane per value or point in one launch; per color, the narrowest groups that
            // fill the device.
            let mut width = match self.colors.len() {
                2 => most,
                _ => slots.div_ceil(n.max(1)).next_power_of_two().clamp(1, most),
            };
            while width < 32 && 32 / width * shared(width) > 48 * 1024 {
                width *= 2;
            }
            let (threads, bytes) = block(width);
            let mut a = vec![
                KernelArg::U64(self.model.ptr()),
                KernelArg::U64(self.space.ptr()),
            ];
            a.extend_from_slice(args);
            a.push(KernelArg::U64(self.cells.ptr() + 4 * w[0] as u64));
            a.push(KernelArg::U64(n as u64));
            a.extend_from_slice(tail);
            a.push(KernelArg::U64(shared(width) as u64));
            a.push(KernelArg::U64(width as u64));
            let per_block = threads as usize / width;
            // No more blocks than run at once; their threads stride over the rest.
            let blocks = n
                .div_ceil(per_block)
                .min(resident_at(width)?)
                .min(max_groups / per_block)
                .max(1) as u32;
            let config = (blocks, threads, bytes);
            // SAFETY: by the caller's contract; each group gets `shared(width)` bytes.
            unsafe { self.kernels.launch_shared(&self.cuda, &name, config, &a)? };
        }
        Ok(())
    }

    /// `f = F(x)`, or with `time` the residual of the time-dependent model. Collective.
    #[track_caller]
    pub(crate) fn residual(
        &mut self,
        s: &Space<'_>,
        x: &Vector<R>,
        f: &mut Vector<R>,
        time: Option<&TimeArgs<'_, R>>,
    ) -> Result<()> {
        let [px, pg] = self.ghosted(s, x, 0)?;
        let (z, targs) = self.time_args(s, time)?;
        f.set(R::ZERO);
        let Some(pf) = f.device_ptr_mut() else {
            bail!(Unsupported, "the vector is not in CUDA memory");
        };
        let mut args = vec![KernelArg::U64(px), KernelArg::U64(pg)];
        args.extend(z);
        args.push(KernelArg::U64(pf));
        args.extend(targs);
        let (nn, nc, d, t) = (self.nodes, self.components, self.dim, time.is_some());
        let rate = t && self.rate;
        // SAFETY: the loop reads the tables, x and its ghosts, and adds to the owned values of
        // f; cells of a color share no node.
        unsafe {
            self.per_color(
                if t { "tresidual" } else { "residual" },
                point_suffix::<R>(),
                |w| residual_shared(w, nn, nc, d, size_of::<R>(), rate),
                false,
                usize::MAX,
                &args,
                &[],
            )
        }
    }

    /// `y = F'(x) a`, or with `time` the product of the time-dependent residual. Collective.
    #[track_caller]
    pub(crate) fn product(
        &mut self,
        s: &Space<'_>,
        x: &Vector<R>,
        a: &Vector<R>,
        y: &mut Vector<R>,
        time: Option<&TimeArgs<'_, R>>,
    ) -> Result<()> {
        let [px, pg] = self.ghosted(s, x, 0)?;
        let [pa, pag] = self.ghosted(s, a, 1)?;
        let (z, targs) = self.time_args(s, time)?;
        y.set(R::ZERO);
        let Some(py) = y.device_ptr_mut() else {
            bail!(Unsupported, "the vector is not in CUDA memory");
        };
        let mut args = [px, pg, pa, pag].map(KernelArg::U64).to_vec();
        args.extend(z);
        args.push(KernelArg::U64(py));
        args.extend(targs);
        let (nn, nc, d, t) = (self.nodes, self.components, self.dim, time.is_some());
        // SAFETY: as in residual, for x, a, and y.
        unsafe {
            self.per_color(
                if t { "tproduct" } else { "product" },
                point_suffix::<R>(),
                |w| residual_shared(w, nn, nc, d, 2 * size_of::<R>(), t),
                false,
                usize::MAX,
                &args,
                &[],
            )
        }
    }

    /// Fills `j`, of the space's pattern with off-diagonal columns `ghost_cols`, with the
    /// Jacobian at `x`, or the preconditioner's term if `pre`; with `time`, `au` times the
    /// derivative in `x` plus `at` times that in the rates. Collective.
    #[track_caller]
    pub(crate) fn jacobian(
        &mut self,
        s: &Space<'_>,
        x: &Vector<R>,
        j: &mut CsrMat<R>,
        ghost_cols: &[LocalIndex],
        pre: bool,
        time: Option<(&TimeArgs<'_, R>, [f64; 2])>,
    ) -> Result<()> {
        self.set_ghost_cols(ghost_cols)?;
        let [px, pg] = self.ghosted(s, x, 0)?;
        let (z, targs) = self.time_args(s, time.map(|t| t.0))?;
        let mut args = vec![KernelArg::U64(px), KernelArg::U64(pg)];
        args.extend(z);
        args.extend(targs);
        let t = time.is_some();
        let plan = self.jacobian_plan(size_of::<R>(), t)?;
        let coef = match time {
            Some((_, [au, at])) => vec![KernelArg::F64(au), KernelArg::F64(at)],
            None => vec![KernelArg::U64(pre as u64)],
        };
        j.with_device_values_mut(|diag, offd| {
            for b in [diag, offd] {
                zero_device::<R>(&self.cuda, b.nnz, b.values)?;
            }
            let blocks = [diag, offd].map(|b| [b.rowptr, b.cols, b.values]);
            // SAFETY: the loop reads the tables and x, and adds to the entries of the rows of
            // its cell, which no other warp of the color has.
            unsafe { self.jacobian_launch(&plan, point_suffix::<R>(), t, &args, blocks, &coef) }
        })
    }

    /// As [`DeviceFe::jacobian`] with `time`, for pairs of values and tangents: fills `j` with
    /// the Jacobian at `x`, and `jd` with its derivative along `dx`, the tangents `dz` of the
    /// rates' input, and the parameters' tangents `dp`. Collective. The vectors are in `f64`.
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn jacobian_dual(
        &mut self,
        s: &Space<'_>,
        (x, dx): (&Vector<R>, &Vector<R>),
        dz: Option<&Vector<R>>,
        (j, jd): (&mut CsrMat<R>, &mut CsrMat<R>),
        ghost_cols: &[LocalIndex],
        (ta, coef): (&TimeArgs<'_, R>, [f64; 2]),
        dp: &[f64],
    ) -> Result<()> {
        ensure!(
            size_of::<R>() == 8,
            Unsupported,
            "second-order passes on the GPU take f64"
        );
        self.set_ghost_cols(ghost_cols)?;
        let cuda = self.cuda.clone();
        let (xp, xg) = self.paired(s, x, Some(dx))?;
        let mut args = vec![KernelArg::U64(xp.ptr()), KernelArg::U64(xg.ptr())];
        let zp = match ta.z {
            Some(z) => Some(self.paired(s, z, dz)?),
            None => None,
        };
        match &zp {
            Some((a, b)) => args.extend([a.ptr(), b.ptr()].map(KernelArg::U64)),
            None => args.extend([0, 0].map(KernelArg::U64)),
        }
        let Some((params, np)) = &self.params else {
            bail!(ArgWrong, "the time is not set");
        };
        // The parameters, then their tangents.
        let mut pd = vec![0.0; 2 * np];
        if *np > 0 {
            params.copy_to_host(&mut pd[..*np])?;
            pd[*np..].copy_from_slice(dp);
        }
        let pd = DeviceArray::from_host(&cuda, &pd)?;
        args.extend([
            KernelArg::F64(ta.t),
            KernelArg::U64(ta.sel as u64),
            KernelArg::F64(ta.c0),
            KernelArg::F64(ta.ra),
            KernelArg::F64(ta.rb),
            KernelArg::F64(ta.cbt),
            KernelArg::U64(pd.ptr()),
            KernelArg::U64(*np as u64),
        ]);
        let plan = self.jacobian_plan(2 * size_of::<R>(), true)?;
        let coef = [KernelArg::F64(coef[0]), KernelArg::F64(coef[1])];
        // Pairs of values and derivatives, then split into the two matrices.
        j.with_device_values_mut(|diag, offd| {
            jd.with_device_values_mut(|dd, od| {
                let tmp = [
                    DeviceArray::<R>::zeros(&cuda, 2 * diag.nnz.max(1))?,
                    DeviceArray::<R>::zeros(&cuda, 2 * offd.nnz.max(1))?,
                ];
                let blocks =
                    [(diag, &tmp[0]), (offd, &tmp[1])].map(|(b, t)| [b.rowptr, b.cols, t.ptr()]);
                // SAFETY: as in jacobian, on pairs.
                unsafe { self.jacobian_launch(&plan, "_dual", true, &args, blocks, &coef)? };
                for ((b, d), t) in [(diag, dd), (offd, od)].into_iter().zip(&tmp) {
                    // SAFETY: the pairs hold twice the block's entries.
                    unsafe {
                        oxpetsc_dm::unpair_device::<R>(&cuda, b.nnz, t.ptr(), [b.values, d.values])?
                    };
                }
                Ok(())
            })
        })?;
        drop((xp, xg, zp, pd));
        Ok(())
    }

    /// For each parameter `k`, calls `each(k, g, gd)` with the derivative `g` of the time
    /// residual with respect to `p_k` at `x` with rates from `ta`, and `gd` its derivative along
    /// `dx`, the tangents `dz` of the rates' input, and the parameters' tangents `dp`: owned
    /// entries on this process. Collective. The vectors are in `f64`.
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn param_second(
        &mut self,
        s: &Space<'_>,
        (x, dx): (&Vector<R>, &Vector<R>),
        dz: Option<&Vector<R>>,
        ta: &TimeArgs<'_, R>,
        dp: &[f64],
        mut each: impl FnMut(usize, &Vector<R>, &Vector<R>) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            size_of::<R>() == 8,
            Unsupported,
            "second-order passes on the GPU take f64"
        );
        let cuda = self.cuda.clone();
        let n = x.layout().local_size();
        let (xp, xg) = self.paired(s, x, Some(dx))?;
        let zp = match ta.z {
            Some(z) => Some(self.paired(s, z, dz)?),
            None => None,
        };
        let ng = self.ghosts[0].len();
        // Nested pairs ((v, dv), (0, 0)) of the owned values and ghosts.
        let lift = |p: &DeviceArray<R>, m: usize| -> Result<DeviceArray<R>> {
            let out = DeviceArray::<R>::zeros(&cuda, 4 * m.max(1))?;
            // SAFETY: the pairs hold 2 m values, the output 4 m.
            unsafe { oxpetsc_dm::lift_device::<R>(&cuda, m, p.ptr(), out.ptr())? };
            Ok(out)
        };
        let (xq, xgq) = (lift(&xp, n)?, lift(&xg, ng)?);
        let zq = match &zp {
            Some((a, b)) => Some((lift(a, n)?, lift(b, ng)?)),
            None => None,
        };
        let np = self.params.as_ref().map_or(0, |p| p.1);
        let Some((params, _)) = &self.params else {
            bail!(ArgWrong, "the time is not set");
        };
        let mut pd = vec![0.0; 2 * np + 1];
        if np > 0 {
            params.copy_to_host(&mut pd[..np])?;
            pd[np..2 * np].copy_from_slice(dp);
        }
        let (nn, nc, d) = (self.nodes, self.components, self.dim);
        let (mut g, mut gd) = (x.duplicate(), x.duplicate());
        let f = DeviceArray::<R>::zeros(&cuda, 4 * n.max(1))?;
        for k in 0..np {
            pd[2 * np] = k as f64;
            let pk = DeviceArray::from_host(&cuda, &pd)?;
            zero_device::<R>(&cuda, 4 * n, f.ptr())?;
            let mut args = vec![KernelArg::U64(xq.ptr()), KernelArg::U64(xgq.ptr())];
            match &zq {
                Some((a, b)) => args.extend([a.ptr(), b.ptr()].map(KernelArg::U64)),
                None => args.extend([0, 0].map(KernelArg::U64)),
            }
            args.push(KernelArg::U64(f.ptr()));
            args.extend([
                KernelArg::F64(ta.t),
                KernelArg::U64(ta.sel as u64),
                KernelArg::F64(ta.c0),
                KernelArg::F64(ta.ra),
                KernelArg::F64(ta.rb),
                KernelArg::F64(ta.cbt),
                KernelArg::U64(pk.ptr()),
                KernelArg::U64(np as u64),
            ]);
            // SAFETY: the loop reads the tables, x and z with their ghosts as nested pairs, and
            // adds to the owned rows of f; cells of a color share no node.
            unsafe {
                self.per_color(
                    "tresidual",
                    "_dual2",
                    |w| residual_shared(w, nn, nc, d, 4 * size_of::<R>(), true),
                    false,
                    usize::MAX,
                    &args,
                    &[],
                )?;
            }
            let (Some(pg), Some(pgd)) = (g.device_ptr_mut(), gd.device_ptr_mut()) else {
                bail!(Unsupported, "the vector is not in CUDA memory");
            };
            // SAFETY: f holds 4 n values; g and gd n.
            unsafe { oxpetsc_dm::tail_device::<R>(&cuda, n, f.ptr(), [pg, pgd])? };
            each(k, &g, &gd)?;
        }
        drop((xp, xg, zp, xq, xgq, zq));
        Ok(())
    }

    /// Makes this the device of a cost `cost`: its loops take no rates, and `cost` is uploaded.
    #[track_caller]
    pub(crate) fn set_cost<I>(&mut self, cost: &I) -> Result<()> {
        self.rate = false;
        self.model = DeviceArray::from_bytes_of(&self.cuda, cost)?;
        Ok(())
    }

    /// Whether the cost sums can run here: the space has no embedding.
    pub(crate) fn sums_ok(&self) -> bool {
        self.host_space.low == 0
    }

    /// `(g, gd)`: the cost's gradient at `x` (selector `ta.sel`) and its derivative along `dx` and
    /// the parameters' tangents `dp`. Collective; `f64`.
    #[track_caller]
    pub(crate) fn residual_dual(
        &mut self,
        s: &Space<'_>,
        (x, dx): (&Vector<R>, &Vector<R>),
        (g, gd): (&mut Vector<R>, &mut Vector<R>),
        ta: &TimeArgs<'_, R>,
        dp: &[f64],
    ) -> Result<()> {
        ensure!(
            size_of::<R>() == 8,
            Unsupported,
            "cost passes on the GPU take f64"
        );
        let cuda = self.cuda.clone();
        let n = x.layout().local_size();
        let (xp, xg) = self.paired(s, x, Some(dx))?;
        let Some((params, np)) = &self.params else {
            bail!(ArgWrong, "the time is not set");
        };
        let mut pd = vec![0.0; 2 * np.max(&1)];
        if *np > 0 {
            params.copy_to_host(&mut pd[..*np])?;
            pd[*np..2 * np].copy_from_slice(dp);
        }
        let np = *np;
        let pd = DeviceArray::from_host(&cuda, &pd)?;
        let f = DeviceArray::<R>::zeros(&cuda, 2 * n.max(1))?;
        let mut args = vec![
            KernelArg::U64(xp.ptr()),
            KernelArg::U64(xg.ptr()),
            KernelArg::U64(0),
            KernelArg::U64(0),
            KernelArg::U64(f.ptr()),
        ];
        args.extend([
            KernelArg::F64(ta.t),
            KernelArg::U64(ta.sel as u64),
            KernelArg::F64(0.0),
            KernelArg::F64(0.0),
            KernelArg::F64(0.0),
            KernelArg::F64(0.0),
            KernelArg::U64(pd.ptr()),
            KernelArg::U64(np as u64),
        ]);
        let (nn, nc, d) = (self.nodes, self.components, self.dim);
        // SAFETY: the loop reads the tables and x as pairs, and adds to the owned rows of f.
        unsafe {
            self.per_color(
                "tresidual",
                "_dual",
                |w| residual_shared(w, nn, nc, d, 2 * size_of::<R>(), false),
                false,
                usize::MAX,
                &args,
                &[],
            )?;
        }
        let (Some(pg), Some(pgd)) = (g.device_ptr_mut(), gd.device_ptr_mut()) else {
            bail!(Unsupported, "the vector is not in CUDA memory");
        };
        // SAFETY: f holds n pairs; g and gd n values.
        unsafe { oxpetsc_dm::unpair_device::<R>(&cuda, n, f.ptr(), [pg, pgd])? };
        drop((xp, xg, pd));
        Ok(())
    }

    /// The owned cells' contributions to the `costs` sums of the cost at `x`, `mode` values per
    /// sum (1 values; 2 pairs; 4 nested pairs), by the kernel with suffix `sfx`, whose
    /// parameters are `pk`: the sums of this process.
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    fn cost_sums_launch(
        &self,
        sfx: &str,
        xs: [u64; 2],
        (t, terminal): (f64, bool),
        pk: (&DeviceArray<f64>, usize),
        ncells: usize,
        mode: usize,
        costs: usize,
    ) -> Result<Vec<f64>> {
        let out = DeviceArray::<R>::zeros(&self.cuda, 8 * mode)?;
        let name = format!("{}_csum{}{sfx}", self.name, self.bound);
        let args = [
            KernelArg::U64(self.model.ptr()),
            KernelArg::U64(self.space.ptr()),
            KernelArg::U64(xs[0]),
            KernelArg::U64(xs[1]),
            KernelArg::U64(out.ptr()),
            KernelArg::F64(t),
            KernelArg::U64(terminal as u64),
            KernelArg::U64(pk.0.ptr()),
            KernelArg::U64(pk.1 as u64),
            KernelArg::U64(ncells as u64),
        ];
        let blocks = ncells.div_ceil(64).clamp(1, 4096) as u32;
        // SAFETY: the kernel reads the tables, x and its ghosts, and adds to out's sums.
        unsafe {
            self.kernels
                .launch_shared(&self.cuda, &name, (blocks, 64, 0), &args)?
        };
        let mut h = vec![R::ZERO; 8 * mode];
        out.copy_to_host(&mut h)?;
        Ok(h[..costs * mode].iter().map(|v| v.to_f64()).collect())
    }

    /// The sums of the cost's `costs` terms over the owned cells at `x`. Collective. `f64`.
    #[track_caller]
    pub(crate) fn cost_sums(
        &mut self,
        s: &Space<'_>,
        x: &Vector<R>,
        tt: (f64, bool),
        costs: usize,
    ) -> Result<Vec<f64>> {
        ensure!(
            size_of::<R>() == 8,
            Unsupported,
            "cost passes on the GPU take f64"
        );
        let xs = self.ghosted(s, x, 0)?;
        let Some((params, np)) = &self.params else {
            bail!(ArgWrong, "the time is not set");
        };
        let nown = s.mesh().num_owned_cells();
        self.cost_sums_launch("", xs, tt, (params, *np), nown, 1, costs)
    }

    /// The derivatives of the sums with respect to each parameter, at `x`: `[c * np + k]`.
    #[track_caller]
    pub(crate) fn cost_sums_param(
        &mut self,
        s: &Space<'_>,
        x: &Vector<R>,
        tt: (f64, bool),
        costs: usize,
    ) -> Result<Vec<f64>> {
        ensure!(
            size_of::<R>() == 8,
            Unsupported,
            "cost passes on the GPU take f64"
        );
        let (xp, xg) = self.paired(s, x, None)?;
        let Some((params, np)) = &self.params else {
            bail!(ArgWrong, "the time is not set");
        };
        let np = *np;
        let mut pd = vec![0.0; 2 * np + 1];
        params.copy_to_host(&mut pd[..np])?;
        let nown = s.mesh().num_owned_cells();
        let mut sums = vec![0.0; costs * np];
        for k in 0..np {
            pd[2 * np] = k as f64;
            let pk = DeviceArray::from_host(&self.cuda, &pd)?;
            let h = self.cost_sums_launch(
                "_dual",
                [xp.ptr(), xg.ptr()],
                tt,
                (&pk, np),
                nown,
                2,
                costs,
            )?;
            for c in 0..costs {
                sums[c * np + k] = h[2 * c + 1];
            }
        }
        Ok(sums)
    }

    /// The derivatives along `dx` and `dp` of the sums' derivatives with respect to each
    /// parameter: `[(c * np + k) * 2]` the derivative and its tangent.
    #[track_caller]
    pub(crate) fn cost_sums_param_dual(
        &mut self,
        s: &Space<'_>,
        (x, dx): (&Vector<R>, &Vector<R>),
        dp: &[f64],
        tt: (f64, bool),
        costs: usize,
    ) -> Result<Vec<f64>> {
        ensure!(
            size_of::<R>() == 8,
            Unsupported,
            "cost passes on the GPU take f64"
        );
        let cuda = self.cuda.clone();
        let (n, ng) = (x.layout().local_size(), 0);
        let (xp, xg) = self.paired(s, x, Some(dx))?;
        let ng = ng.max(self.ghosts[0].len());
        let lift = |p: &DeviceArray<R>, m: usize| -> Result<DeviceArray<R>> {
            let out = DeviceArray::<R>::zeros(&cuda, 4 * m.max(1))?;
            // SAFETY: the pairs hold 2 m values, the output 4 m.
            unsafe { oxpetsc_dm::lift_device::<R>(&cuda, m, p.ptr(), out.ptr())? };
            Ok(out)
        };
        let (xq, xgq) = (lift(&xp, n)?, lift(&xg, ng)?);
        let Some((params, np)) = &self.params else {
            bail!(ArgWrong, "the time is not set");
        };
        let np = *np;
        let mut pd = vec![0.0; 2 * np + 1];
        if np > 0 {
            params.copy_to_host(&mut pd[..np])?;
            pd[np..2 * np].copy_from_slice(dp);
        }
        let nown = s.mesh().num_owned_cells();
        let mut sums = vec![0.0; costs * np * 2];
        for k in 0..np {
            pd[2 * np] = k as f64;
            let pk = DeviceArray::from_host(&cuda, &pd)?;
            let h = self.cost_sums_launch(
                "_dual2",
                [xq.ptr(), xgq.ptr()],
                tt,
                (&pk, np),
                nown,
                4,
                costs,
            )?;
            for c in 0..costs {
                sums[(c * np + k) * 2] = h[4 * c + 2];
                sums[(c * np + k) * 2 + 1] = h[4 * c + 3];
            }
        }
        drop((xp, xg, xq, xgq));
        Ok(sums)
    }

    /// The device address of the pairs `(x, dx)` of owned values, and of their ghosts; `dx`
    /// zero if `None`.
    #[track_caller]
    fn paired(
        &mut self,
        s: &Space<'_>,
        x: &Vector<R>,
        dx: Option<&Vector<R>>,
    ) -> Result<(DeviceArray<R>, DeviceArray<R>)> {
        let n = x.layout().local_size();
        let [px, gx] = self.ghosted(s, x, 0)?;
        let d = match dx {
            Some(dx) => Some(self.ghosted(s, dx, 1)?),
            None => None,
        };
        let ng = self.ghosts[0].len();
        let zeros = DeviceArray::<R>::zeros(&self.cuda, n.max(ng).max(1))?;
        let [pd, gd] = d.unwrap_or([zeros.ptr(); 2]);
        let own = DeviceArray::<R>::zeros(&self.cuda, 2 * n.max(1))?;
        let ghost = DeviceArray::<R>::zeros(&self.cuda, 2 * ng.max(1))?;
        // SAFETY: the vectors hold n owned values and ng ghosts; the pairs twice that.
        unsafe {
            oxpetsc_dm::pair_device::<R>(&self.cuda, n, [px, pd], own.ptr())?;
            if ng > 0 {
                oxpetsc_dm::pair_device::<R>(&self.cuda, ng, [gx, gd], ghost.ptr())?;
            }
        }
        Ok((own, ghost))
    }

    /// Uploads the off-diagonal columns of the Jacobian's pattern on first use.
    #[track_caller]
    fn set_ghost_cols(&mut self, ghost_cols: &[LocalIndex]) -> Result<()> {
        if self.ghost_cols.is_none() {
            let g = if ghost_cols.is_empty() {
                None
            } else {
                Some(DeviceArray::from_host(&self.cuda, ghost_cols)?)
            };
            self.host_space.ghost_cols = match &g {
                Some(g) => Raw::new(g.ptr(), ghost_cols.len() as u64),
                None => Raw::new(0, 0),
            };
            self.space = DeviceArray::from_bytes_of(&self.cuda, &self.host_space)?;
            self.ghost_cols = Some(g.unwrap_or(DeviceArray::zeros(&self.cuda, 1)?));
        }
        Ok(())
    }

    /// How the Jacobian loop runs for values of `elem` bytes: the points a pass takes, whether
    /// the rows of the cell matrix go to global memory, and the most groups.
    #[track_caller]
    fn jacobian_plan(&mut self, elem: usize, t: bool) -> Result<JacobianPlan> {
        let (nn, nc, d) = (self.nodes, self.components, self.dim);
        // The most points a pass within 48 KB a warp of one group (fewer in narrower groups);
        // the rows of the cell matrix go to global memory if they do not fit in the device's
        // shared memory.
        let fits = |k, g| jacobian_shared(elem, 32, nn, nc, d, k, t, g) <= 48 * 1024;
        let global = jacobian_shared(elem, 32, nn, nc, d, 1, t, false) > self.cuda.max_shared()?;
        let chunk = [32, 16, 8, 4, 2, 1]
            .into_iter()
            .find(|&k| fits(k, global))
            .unwrap_or(1);
        let shared = jacobian_shared(elem, 32, nn, nc, d, chunk, t, global);
        ensure!(
            shared <= self.cuda.max_shared()?,
            Unsupported,
            "the GPU Jacobian needs {shared} bytes of shared memory a warp, more than the device has"
        );
        let max_groups = if global {
            let need = GLOBAL_GROUPS * jacobian_rows(32, nn, nc) * (elem / size_of::<R>());
            if self.rows.as_ref().is_none_or(|r| r.len() < need) {
                let a = DeviceArray::zeros(&self.cuda, need)?;
                self.host_space.rows = Raw::new(a.ptr(), a.len() as u64);
                self.space = DeviceArray::from_bytes_of(&self.cuda, &self.host_space)?;
                self.rows = Some(a);
            }
            GLOBAL_GROUPS
        } else {
            usize::MAX
        };
        Ok(JacobianPlan {
            elem,
            chunk,
            global,
            max_groups,
        })
    }

    /// Runs the Jacobian loop on the blocks `[rowptr, cols, values]` (diagonal, then
    /// off-diagonal) with `args` after the space and `coef` before the chunk.
    ///
    /// # Safety
    ///
    /// As the loop.
    #[track_caller]
    unsafe fn jacobian_launch(
        &self,
        plan: &JacobianPlan,
        suffix: &str,
        t: bool,
        args: &[KernelArg],
        [d, o]: [[u64; 3]; 2],
        coef: &[KernelArg],
    ) -> Result<()> {
        let (nn, nc, dim) = (self.nodes, self.components, self.dim);
        let JacobianPlan {
            elem,
            chunk,
            global,
            max_groups,
        } = *plan;
        let mut tail = [d[0], d[1], d[2], o[0], o[1], o[2]]
            .map(KernelArg::U64)
            .to_vec();
        tail.extend_from_slice(coef);
        tail.push(KernelArg::U64(chunk as u64));
        // SAFETY: by the caller's contract.
        unsafe {
            self.per_color(
                if t { "tjacobian" } else { "jacobian" },
                suffix,
                |w| jacobian_shared(elem, w, nn, nc, dim, chunk.min(w), t, global),
                global,
                max_groups,
                args,
                &tail,
            )
        }
    }

    /// Sets the Dirichlet values `bc` and their time derivatives `bct` for time `t`, unless they
    /// are for `t` already, and the parameters `params` on first use.
    #[track_caller]
    pub(crate) fn set_time(
        &mut self,
        t: f64,
        params: &[f64],
        bc: impl FnOnce() -> (Vec<f64>, Vec<f64>),
    ) -> Result<()> {
        if self.params.is_none() {
            let a = DeviceArray::from_host(
                &self.cuda,
                if params.is_empty() { &[0.0] } else { params },
            )?;
            self.params = Some((a, params.len()));
        }
        if self.bc_time != Some(t.to_bits()) {
            let (bc, bct) = bc();
            if !bc.is_empty() {
                self.bc.copy_from_host(&bc)?;
                self.bct.copy_from_host(&bct)?;
            }
            self.bc_time = Some(t.to_bits());
        }
        Ok(())
    }

    /// The rate vector's addresses (in buffer 2) and the time arguments of `time`, or none.
    #[track_caller]
    fn time_args(
        &mut self,
        s: &Space<'_>,
        time: Option<&TimeArgs<'_, R>>,
    ) -> Result<(Vec<KernelArg>, Vec<KernelArg>)> {
        let Some(ta) = time else {
            return Ok((Vec::new(), Vec::new()));
        };
        let z = match ta.z {
            Some(z) => self.ghosted(s, z, 2)?,
            None => [0, 0],
        };
        let Some((params, np)) = &self.params else {
            bail!(ArgWrong, "the time is not set");
        };
        Ok((
            z.map(KernelArg::U64).to_vec(),
            vec![
                KernelArg::F64(ta.t),
                KernelArg::U64(ta.sel as u64),
                KernelArg::F64(ta.c0),
                KernelArg::F64(ta.ra),
                KernelArg::F64(ta.rb),
                KernelArg::F64(ta.cbt),
                KernelArg::U64(params.ptr()),
                KernelArg::U64(*np as u64),
            ],
        ))
    }
}
