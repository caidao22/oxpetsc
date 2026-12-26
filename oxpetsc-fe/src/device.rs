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
            bail!(Unsupported, "{why}");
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
    unsafe fn per_color(
        &self,
        kernel: &str,
        shared: impl Fn(usize) -> usize,
        wide: bool,
        max_groups: usize,
        args: &[KernelArg],
        tail: &[KernelArg],
    ) -> Result<()> {
        let name = format!(
            "{}_{kernel}{}{}",
            self.name,
            self.bound,
            point_suffix::<R>()
        );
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
        // SAFETY: the loop reads the tables, x and its ghosts, and adds to the owned values of
        // f; cells of a color share no node.
        unsafe {
            self.per_color(
                if t { "tresidual" } else { "residual" },
                |w| residual_shared(w, nn, nc, d, size_of::<R>(), t),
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
        let [px, pg] = self.ghosted(s, x, 0)?;
        let (z, targs) = self.time_args(s, time.map(|t| t.0))?;
        let mut args = vec![KernelArg::U64(px), KernelArg::U64(pg)];
        args.extend(z);
        args.extend(targs);
        let (nn, nc, d, t) = (self.nodes, self.components, self.dim, time.is_some());
        // The most points a pass within 48 KB a warp of one group (fewer in narrower groups);
        // the rows of the cell matrix go to global memory if they do not fit in the device's
        // shared memory.
        let fits = |k, g| jacobian_shared(size_of::<R>(), 32, nn, nc, d, k, t, g) <= 48 * 1024;
        let global =
            jacobian_shared(size_of::<R>(), 32, nn, nc, d, 1, t, false) > self.cuda.max_shared()?;
        let chunk = [32, 16, 8, 4, 2, 1]
            .into_iter()
            .find(|&k| fits(k, global))
            .unwrap_or(1);
        let shared = jacobian_shared(size_of::<R>(), 32, nn, nc, d, chunk, t, global);
        ensure!(
            shared <= self.cuda.max_shared()?,
            Unsupported,
            "the GPU Jacobian needs {shared} bytes of shared memory a warp, more than the device has"
        );
        let max_groups = if global {
            if self.rows.is_none() {
                let a = DeviceArray::zeros(&self.cuda, GLOBAL_GROUPS * jacobian_rows(32, nn, nc))?;
                self.host_space.rows = Raw::new(a.ptr(), a.len() as u64);
                self.space = DeviceArray::from_bytes_of(&self.cuda, &self.host_space)?;
                self.rows = Some(a);
            }
            GLOBAL_GROUPS
        } else {
            usize::MAX
        };
        let coef = match time {
            Some((_, [au, at])) => vec![KernelArg::F64(au), KernelArg::F64(at)],
            None => vec![KernelArg::U64(pre as u64)],
        };
        j.with_device_values_mut(|diag, offd| {
            for b in [diag, offd] {
                zero_device::<R>(&self.cuda, b.nnz, b.values)?;
            }
            let mut tail = [
                diag.rowptr,
                diag.cols,
                diag.values,
                offd.rowptr,
                offd.cols,
                offd.values,
            ]
            .map(KernelArg::U64)
            .to_vec();
            tail.extend_from_slice(&coef);
            tail.push(KernelArg::U64(chunk as u64));
            // SAFETY: the loop reads the tables and x, and adds to the entries of the rows of
            // its cell, which no other warp of the color has.
            unsafe {
                self.per_color(
                    if t { "tjacobian" } else { "jacobian" },
                    |w| jacobian_shared(size_of::<R>(), w, nn, nc, d, chunk.min(w), t, global),
                    global,
                    max_groups,
                    &args,
                    &tail,
                )
            }
        })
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
