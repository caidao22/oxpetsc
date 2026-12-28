//! The cell loops that run a [`FeModel`] on a GPU (decision 34): a group of 1 to 32 threads per
//! cell, its lanes over quadrature points and then over nodes, with the cell's values in shared
//! memory, over the cells of one color, so that no two groups add to the same entry.
//!
//! `export_fe_model!` instantiates them for one model as `extern "C"` symbols that the CUDA C
//! entry points call.

use super::cell::{self, Facet, RefPoint, Tab, Tables};
use super::{FacetPoint, FeModel, FeTerms, FeTimeModel, Integrands, QuadPoint};
use crate::{Dual, LocalIndex, Params, RealScalar, Scalar};

/// A device array: its address and length.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Raw<T> {
    pub ptr: u64,
    pub len: u64,
    _t: core::marker::PhantomData<T>,
}

impl<T> Raw<T> {
    /// The array at `ptr` with `len` entries.
    pub const fn new(ptr: u64, len: u64) -> Self {
        Raw {
            ptr,
            len,
            _t: core::marker::PhantomData,
        }
    }

    /// # Safety
    ///
    /// The array must hold `len` values of `T` while the slice lives.
    #[inline(always)]
    unsafe fn get<'a>(&self) -> &'a [T] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: by the caller's contract.
        unsafe { core::slice::from_raw_parts(self.ptr as *const T, self.len as usize) }
    }
}

/// The tables of a space in device memory, as [`Tables`] and the cell slots.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeviceSpace {
    pub nodes: u64,
    pub verts: u64,
    /// Owned free values: slots `0..owned`; ghost free values follow.
    pub owned: u64,
    /// Whether cells are tensor cells, with a geometric tabulation.
    pub tensor: u64,
    pub cells: Raw<LocalIndex>,
    pub coords: Raw<f64>,
    pub weights: Raw<f64>,
    pub bary: Raw<f64>,
    pub tab: [Raw<f64>; 2],
    pub geometry: Raw<f64>,
    pub geo: [Raw<f64>; 2],
    pub facet_weights: Raw<f64>,
    pub facet_bary: Raw<f64>,
    pub facet_tab: [Raw<f64>; 2],
    pub geo_facet_tab: [Raw<f64>; 2],
    pub facet_ptr: Raw<u32>,
    pub facets: Raw<Facet>,
    /// The slot of each value of each cell, `nodes * C` per cell: free, `-1 - k` for Dirichlet
    /// value `k`, or `i32::MIN` if unused.
    pub slots: Raw<i32>,
    /// The off-diagonal column of each ghost value, or -1.
    pub ghost_cols: Raw<LocalIndex>,
    pub bc: Raw<f64>,
    /// The Dirichlet values' time derivatives, for time-dependent models.
    pub bct: Raw<f64>,
    /// The natural group names, `names[name_ptr[g]..name_ptr[g + 1]]`.
    pub names: Raw<u8>,
    pub name_ptr: Raw<u32>,
    /// The components of lower degree, a bit each, in spaces that mix degrees, and the cell
    /// vertices of the entity of each node `i` after the vertices:
    /// `ent[ent_ptr[i - verts]..ent_ptr[i - verts + 1]]`.
    pub low: u64,
    pub ent_ptr: Raw<u32>,
    pub ent: Raw<u32>,
    /// Rows of the cell matrix in global memory, [`jacobian_rows`] values a group, when they do
    /// not fit in shared memory; empty otherwise.
    pub rows: Raw<f64>,
}

impl DeviceSpace {
    /// # Safety
    ///
    /// The arrays must be in memory this thread reads.
    #[inline(always)]
    unsafe fn tables(&self) -> Tables<'_> {
        let tab = |t: &[Raw<f64>; 2]| Tab {
            // SAFETY: by the caller's contract.
            values: unsafe { t[0].get() },
            // SAFETY: by the caller's contract.
            grads: unsafe { t[1].get() },
        };
        // SAFETY: by the caller's contract.
        unsafe {
            Tables {
                nodes: self.nodes as usize,
                verts: self.verts as usize,
                cells: self.cells.get(),
                coords: self.coords.get(),
                weights: self.weights.get(),
                bary: self.bary.get(),
                tab: tab(&self.tab),
                geometry: self.geometry.get(),
                geo: (self.tensor != 0).then(|| tab(&self.geo)),
                facet_weights: self.facet_weights.get(),
                facet_bary: self.facet_bary.get(),
                facet_tab: tab(&self.facet_tab),
                geo_facet_tab: tab(&self.geo_facet_tab),
                facet_ptr: self.facet_ptr.get(),
                facets: self.facets.get(),
            }
        }
    }

    /// # Safety
    ///
    /// As [`tables`](Self::tables); the names must be UTF-8.
    #[inline(always)]
    unsafe fn group(&self, g: u32) -> &str {
        // SAFETY: by the caller's contract.
        let (names, ptr) = unsafe { (self.names.get(), self.name_ptr.get()) };
        let g = g as usize;
        // SAFETY: the host wrote the names from strings.
        unsafe { core::str::from_utf8_unchecked(&names[ptr[g] as usize..ptr[g + 1] as usize]) }
    }

    /// The cell vertices of the entity of node `i`, after the vertices.
    ///
    /// # Safety
    ///
    /// As [`tables`](Self::tables).
    #[inline(always)]
    unsafe fn entity(&self, i: usize) -> &[u32] {
        // SAFETY: by the caller's contract.
        let (ptr, ent) = unsafe { (self.ent_ptr.get(), self.ent.get()) };
        let i = i - self.verts as usize;
        &ent[ptr[i] as usize..ptr[i + 1] as usize]
    }

    /// Sets the components of lower degree at the nodes after the vertices of the cell values
    /// `v` (`C` per node) to their means at the vertices of the node's entity, as oxpetsc-fe's
    /// `Space::embed`. Lanes of `g` take entries; the group must sync before and after.
    ///
    /// # Safety
    ///
    /// As [`tables`](Self::tables); `v` must hold the cell values.
    #[inline(always)]
    unsafe fn embed<S: Scalar, const C: usize>(&self, v: *mut S, g: Group) {
        let (nv, n) = (self.verts as usize * C, self.nodes as usize * C);
        for j in (nv + g.lane..n).step_by(g.width) {
            let (i, k) = (j / C, j % C);
            if self.low >> k & 1 == 0 {
                continue;
            }
            // SAFETY: by the caller's contract; entry j is this lane's, and it reads vertex
            // entries only.
            unsafe {
                let e = self.entity(i);
                let mut s = S::zero();
                for &w in e {
                    s += *v.add(w as usize * C + k);
                }
                *v.add(j) = s * S::from_f64(1.0 / e.len() as f64);
            }
        }
    }

    /// The transpose of [`embed`](Self::embed) for row or column `j` at a vertex: the sum of
    /// `at(r)` over the entries `r` of its component after the vertices whose entity holds its
    /// vertex, each over the entity's size.
    ///
    /// # Safety
    ///
    /// As [`tables`](Self::tables).
    #[inline(always)]
    unsafe fn folded<S: Scalar, const C: usize>(&self, j: usize, at: impl Fn(usize) -> S) -> S {
        let (v, k) = (j / C, j % C);
        let mut s = S::zero();
        for i in self.verts as usize..self.nodes as usize {
            // SAFETY: by the caller's contract.
            let e = unsafe { self.entity(i) };
            if e.contains(&(v as u32)) {
                s += at(i * C + k) * S::from_f64(1.0 / e.len() as f64);
            }
        }
        s
    }

    /// The value with slot `s`, where `free` gives the free values.
    #[inline(always)]
    fn value<S: Scalar>(&self, s: i32, free: impl Fn(usize) -> S, bc: &[f64]) -> S {
        match s {
            0.. => free(s as usize),
            i32::MIN => S::zero(),
            _ => S::from_f64(bc[(-1 - s) as usize]),
        }
    }
}

/// The free value `i` of `x` (owned) and `xg` (ghosts).
///
/// # Safety
///
/// `i` must be below `owned` plus the ghosts.
#[inline(always)]
unsafe fn free<S: Copy>(x: *const S, xg: *const S, owned: usize, i: usize) -> S {
    // SAFETY: by the caller's contract.
    unsafe {
        if i < owned {
            *x.add(i)
        } else {
            *xg.add(i - owned)
        }
    }
}

/// Threads in a warp.
const WARP: usize = 32;

/// The threads that take a cell together: `width` (1, 2, 4, 8, 16, or 32) consecutive threads of
/// a warp, this one `lane` of them.
#[derive(Clone, Copy)]
struct Group {
    width: usize,
    lane: usize,
    mask: u32,
}

impl Group {
    /// The group of thread `first` (counted from the grid's first) for groups of `width`.
    #[inline(always)]
    fn new(first: u64, width: u64) -> Group {
        let width = width as usize;
        let wl = (first % WARP as u64) as usize;
        let mask = if width >= WARP {
            u32::MAX
        } else {
            ((1u32 << width) - 1) << (wl / width * width)
        };
        Group {
            width,
            lane: wl % width,
            mask,
        }
    }

    /// Waits for the other lanes of the group, whose shared memory writes become visible.
    #[inline(always)]
    fn sync(&self) {
        if self.width > 1 {
            sync(self.mask)
        }
    }
}

/// Bytes of shared memory per group of [`residual`] for groups of `width`, `nodes` nodes, and
/// scalars of `bytes` bytes: the cell values (and rates with `rate`), the cell residual, a point
/// of integrands per lane, and their table rows. Single threads take an odd number of words, so
/// a warp's threads hit distinct banks.
pub const fn residual_shared(
    width: usize,
    nodes: usize,
    c: usize,
    d: usize,
    bytes: usize,
    rate: bool,
) -> usize {
    let b = bytes * ((2 + rate as usize) * nodes * c + width * c * (1 + d)) + width * 16 + 8;
    padded(width, b)
}

/// `b` rounded up to whole words, an odd number of them for single threads.
const fn padded(width: usize, b: usize) -> usize {
    let w = b.div_ceil(8);
    8 * if width == 1 && w % 2 == 0 { w + 1 } else { w }
}

/// Bytes of shared memory per group of [`jacobian`] with groups of `width` and `chunk` points a
/// pass: the cell values (and rates with `rate`), a chunk of point matrices, the rows of the cell
/// matrix, the table rows, and the cell's columns in order. With `global_rows`, the rows are in
/// [`DeviceSpace::rows`] instead.
#[allow(clippy::too_many_arguments)]
pub const fn jacobian_shared(
    bytes: usize,
    width: usize,
    nodes: usize,
    c: usize,
    d: usize,
    chunk: usize,
    rate: bool,
    global_rows: bool,
) -> usize {
    let (m, nv) = (c * (1 + d), nodes * c);
    let vals = (1 + rate as usize) * nv;
    let rows = if global_rows {
        0
    } else {
        jacobian_rows(width, nodes, c)
    };
    padded(
        width,
        bytes * (vals + chunk * m * m + rows) + chunk * 16 + 12 * nv + 8,
    )
}

/// Values of the rows of the cell matrix per group of `width` of [`jacobian`].
pub const fn jacobian_rows(width: usize, nodes: usize, c: usize) -> usize {
    let nv = nodes * c;
    nv.div_ceil(width) * width * nv
}

/// The integrands the loops evaluate: a [`FeModel`] ([`Steady`]), or the terms of a
/// [`FeTimeModel`] with the mass times the rate ([`Timed`]).
#[doc(hidden)]
pub trait Form<const C: usize, const D: usize> {
    /// Whether the integrands take the rate `v`.
    const RATE: bool;

    /// Fills `r`, zero on entry, at `p` with the rate `v`.
    fn eval<S: RealScalar>(&self, p: &QuadPoint<S, C, D>, v: &[S; C], r: &mut Integrands<S, C, D>);

    /// As [`FeModel::eval_preconditioner`].
    fn eval_preconditioner<S: Scalar>(
        &self,
        p: &QuadPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) -> bool;

    /// The natural boundary terms of group `group` at `p`.
    fn boundary<S: Scalar>(
        &self,
        group: &str,
        p: &FacetPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    );
}

/// A [`FeModel`] as a [`Form`].
#[doc(hidden)]
pub struct Steady<'a, M>(pub &'a M);

impl<M: FeModel<C, D>, const C: usize, const D: usize> Form<C, D> for Steady<'_, M> {
    const RATE: bool = false;

    #[inline(always)]
    fn eval<S: RealScalar>(&self, p: &QuadPoint<S, C, D>, _: &[S; C], r: &mut Integrands<S, C, D>) {
        self.0.eval(p, r)
    }

    #[inline(always)]
    fn eval_preconditioner<S: Scalar>(
        &self,
        p: &QuadPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) -> bool {
        self.0.eval_preconditioner(p, r)
    }

    #[inline(always)]
    fn boundary<S: Scalar>(
        &self,
        group: &str,
        p: &FacetPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) {
        self.0.boundary(group, p, r)
    }
}

/// `M(u) v - F(t, u)` of a [`FeTimeModel`], with the terms `sel` selects in `F`: 0 none, 1 both,
/// 2 stiff, 3 nonstiff. Facets take `-F` only.
#[doc(hidden)]
pub struct Timed<'a, M> {
    pub model: &'a M,
    pub t: f64,
    pub params: &'a [f64],
    /// The parameters' tangents, if any, for second derivatives.
    pub dp: &'a [f64],
    /// The parameter seeded in the outermost dual number, if any (`np` or more for none).
    pub seed: usize,
    pub sel: u32,
}

/// The parameters `params`, with the tangents `dp` if there are any and `seed` seeded in the
/// scalar.
#[inline(always)]
pub fn params_of<'a, S: Scalar>(params: &'a [f64], dp: &'a [f64], seed: usize) -> Params<'a, S> {
    let p = match (seed < params.len(), dp.is_empty()) {
        (true, false) => Params::with_seed(params, seed, S::from_seed(params[seed], dp[seed])),
        (true, true) => Params::with_seed(params, seed, S::from_seed(params[seed], 0.0)),
        _ => Params::new(params),
    };
    if dp.is_empty() { p } else { p.with_tangent(dp) }
}

impl<M> Timed<'_, M> {
    /// The parameters, with their tangents if there are any.
    #[inline(always)]
    fn params<S: Scalar>(&self) -> Params<'_, S> {
        params_of(self.params, self.dp, self.seed)
    }

    #[inline(always)]
    fn select<S: Scalar, const C: usize, const D: usize>(
        &self,
        eq: &FeTerms<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) {
        let mut sub = |f: &Integrands<S, C, D>| {
            for k in 0..C {
                r.f0[k] -= f.f0[k];
                for d in 0..D {
                    r.f1[k][d] -= f.f1[k][d];
                }
            }
        };
        match self.sel {
            1 => {
                sub(&eq.stiff);
                sub(&eq.nonstiff);
            }
            2 => sub(&eq.stiff),
            3 => sub(&eq.nonstiff),
            _ => {}
        }
    }
}

impl<M: FeTimeModel<C, D>, const C: usize, const D: usize> Form<C, D> for Timed<'_, M> {
    const RATE: bool = true;

    #[inline(always)]
    fn eval<S: RealScalar>(&self, p: &QuadPoint<S, C, D>, v: &[S; C], r: &mut Integrands<S, C, D>) {
        let mut eq = FeTerms::new();
        self.model.eval(self.t, p, &self.params(), &mut eq);
        self.select(&eq, r);
        for ((f, &m), &v) in r.f0.iter_mut().zip(&eq.mass).zip(v) {
            *f += m * v;
        }
    }

    #[inline(always)]
    fn eval_preconditioner<S: Scalar>(
        &self,
        _: &QuadPoint<S, C, D>,
        _: &mut Integrands<S, C, D>,
    ) -> bool {
        false
    }

    #[inline(always)]
    fn boundary<S: Scalar>(
        &self,
        group: &str,
        p: &FacetPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) {
        let mut eq = FeTerms::new();
        self.model
            .boundary(group, self.t, p, &self.params(), &mut eq);
        self.select(&eq, r);
    }
}

/// [`Rate::at`] or [`Rate::at_r`].
type RateAt<R, S> = unsafe fn(&Rate<R>, i32, S, usize, &[f64]) -> S;

/// The rates of a cell's values: `c0 + a z + b x` for free values (`z` with its ghosts, or
/// none), `c0 + cbt bct` for constrained ones, and `c0` for unused ones.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct Rate<R = f64> {
    pub z: [*const R; 2],
    pub c0: f64,
    pub a: f64,
    pub b: f64,
    pub cbt: f64,
}

impl<R: RealScalar> Rate<R> {
    /// No rates, for [`Steady`] forms.
    pub const NONE: Rate<R> = Rate {
        z: [core::ptr::null(); 2],
        c0: 0.0,
        a: 0.0,
        b: 0.0,
        cbt: 0.0,
    };

    /// The rate of the value with slot `s` and value `u`.
    ///
    /// # Safety
    ///
    /// `z`, if not null, must hold the free values, as in [`free`].
    #[inline(always)]
    unsafe fn at<S: Scalar>(&self, s: i32, u: S, owned: usize, bct: &[f64]) -> S {
        match s {
            0.. => {
                let z = if self.z[0].is_null() {
                    0.0
                } else {
                    // SAFETY: by the caller's contract.
                    self.a * unsafe { free(self.z[0], self.z[1], owned, s as usize) }.to_f64()
                };
                S::from_f64(self.c0 + z) + S::from_f64(self.b) * u
            }
            i32::MIN => S::from_f64(self.c0),
            _ => S::from_f64(self.c0 + self.cbt * bct[(-1 - s) as usize]),
        }
    }
}

impl<R: RealScalar> Rate<R> {
    /// [`Rate::at`] for values of the loops' own type, keeping the derivatives of `z`.
    ///
    /// # Safety
    ///
    /// As [`Rate::at`].
    #[inline(always)]
    unsafe fn at_r(&self, s: i32, u: R, owned: usize, bct: &[f64]) -> R {
        match s {
            0.. if self.z[0].is_null() => R::from_f64(self.c0) + R::from_f64(self.b) * u,
            0.. => {
                // SAFETY: by the caller's contract.
                let z = unsafe { free(self.z[0], self.z[1], owned, s as usize) };
                R::from_f64(self.c0) + R::from_f64(self.a) * z + R::from_f64(self.b) * u
            }
            i32::MIN => R::from_f64(self.c0),
            _ => R::from_f64(self.c0 + self.cbt * bct[(-1 - s) as usize]),
        }
    }
}

/// The values at `p` from the node values `ve`.
///
/// # Safety
///
/// `ve` must hold the values of the point's nodes.
#[inline(always)]
unsafe fn values<S: Scalar, const C: usize, const D: usize>(
    p: &RefPoint<'_, D>,
    ve: *const S,
) -> [S; C] {
    let mut v = [S::zero(); C];
    for (n, &phi) in p.phi.iter().enumerate() {
        for (k, v) in v.iter_mut().enumerate() {
            // SAFETY: by the caller's contract.
            *v += S::from_f64(phi) * unsafe { *ve.add(n * C + k) };
        }
    }
    v
}

#[cfg(target_arch = "nvptx64")]
unsafe extern "C" {
    /// `__syncwarp(mask)`, from the CUDA C half of the module.
    fn oxp_syncwarp(mask: u32);
    /// `atomicAdd(p, v)`, from the CUDA C half of the module.
    fn oxp_atomic_add(p: *mut f64, v: f64);
    /// As `oxp_atomic_add`, for `float`.
    fn oxp_atomic_add_f32(p: *mut f32, v: f32);
}

/// A real scalar the loops add to atomically: `f32` or `f64`.
#[doc(hidden)]
pub trait Real: RealScalar {
    /// `*p += v`, atomic on the device, where cells of a launch may share nodes.
    ///
    /// # Safety
    ///
    /// `p` must be valid for reads and writes.
    unsafe fn add(p: *mut Self, v: Self);
}

macro_rules! real {
    ($t:ty, $f:ident) => {
        impl Real for $t {
            #[inline(always)]
            unsafe fn add(p: *mut $t, v: $t) {
                #[cfg(target_arch = "nvptx64")]
                // SAFETY: by the caller's contract.
                unsafe {
                    $f(p, v)
                }
                #[cfg(not(target_arch = "nvptx64"))]
                // SAFETY: by the caller's contract.
                unsafe {
                    *p += v
                }
            }
        }
    };
}
impl<R: Real> Real for Dual<R, 1> {
    #[inline(always)]
    unsafe fn add(p: *mut Self, v: Self) {
        // SAFETY: by the caller's contract; a dual number is its value, then its derivative.
        unsafe {
            <R as Real>::add(p.cast::<R>(), v.value());
            <R as Real>::add(p.cast::<R>().add(1), v.derivatives()[0]);
        }
    }
}

real!(f64, oxp_atomic_add);
real!(f32, oxp_atomic_add_f32);

/// `*p += v`, atomic on the device.
///
/// # Safety
///
/// `p` must be valid for reads and writes.
#[inline(always)]
unsafe fn add<R: Real>(p: *mut R, v: R) {
    // SAFETY: by the caller's contract.
    unsafe { <R as Real>::add(p, v) }
}

/// Waits for the lanes of `mask`, whose shared memory writes become visible.
#[inline(always)]
fn sync(mask: u32) {
    #[cfg(target_arch = "nvptx64")]
    // SAFETY: every lane of a group reaches each call, since groups take whole cells.
    unsafe {
        oxp_syncwarp(mask)
    }
    #[cfg(not(target_arch = "nvptx64"))]
    let _ = mask;
}

/// Point `i` of cell `c`: the cell points, then those of each natural facet.
#[inline(always)]
fn point<'t, const D: usize, const N: usize>(
    t: &Tables<'t>,
    facets: &'t [Facet],
    c: usize,
    i: usize,
) -> (RefPoint<'t, D>, Option<&'t Facet>) {
    let nq = t.weights.len();
    if i < nq {
        return (cell::cell_ref_point::<D, N>(t, c, i), None);
    }
    let nfq = t.facet_weights.len();
    let f = &facets[(i - nq) / nfq];
    (
        cell::facet_ref_point::<D, N>(t, c, f, (i - nq) % nfq),
        Some(f),
    )
}

/// The solution and its physical gradient at `p` from the values `ue` (node by node).
///
/// # Safety
///
/// `ue` must hold the values of the point's nodes.
#[inline(always)]
unsafe fn interpolate<S: Scalar, const C: usize, const D: usize>(
    p: &RefPoint<'_, D>,
    ue: *const S,
) -> ([S; C], [[S; D]; C]) {
    let (mut u, mut gr) = ([S::zero(); C], [[S::zero(); D]; C]);
    for (n, &phi) in p.phi.iter().enumerate() {
        let gref = &p.gref[n * D..][..D];
        for k in 0..C {
            // SAFETY: by the caller's contract.
            let v = unsafe { *ue.add(n * C + k) };
            u[k] += S::from_f64(phi) * v;
            for e in 0..D {
                gr[k][e] += S::from_f64(gref[e]) * v;
            }
        }
    }
    let grad = core::array::from_fn(|k| {
        core::array::from_fn(|d| {
            let mut s = S::zero();
            for (e, &g) in gr[k].iter().enumerate() {
                s += S::from_f64(p.jit[d * D + e]) * g;
            }
            s
        })
    });
    (u, grad)
}

/// Adds the residual of `model` on the cells `cells[w], cells[w + groups], ...`, group `w` of
/// `groups` of `group` threads, to the owned entries `out` gives, with free values from `value`.
/// Lanes load the cell values, evaluate the model at a point each pass (weighted integrands
/// against reference gradients), and sum them for a node value each. `sh` is the group's shared
/// memory, [`residual_shared`] bytes.
///
/// # Safety
///
/// `space` must be in device memory; `cells` must hold `ncells` cells of one color; `group` must
/// be 1, 2, 4, 8, 16, or 32, and all lanes of each group must run the loop.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn residual<F, S, R, const C: usize, const D: usize, const N: usize>(
    form: &F,
    space: &DeviceSpace,
    (rate, at): (&Rate<R>, RateAt<R, S>),
    value: impl Fn(usize) -> S,
    mut out: impl FnMut(usize, S),
    cells: *const u32,
    ncells: u64,
    sh: *mut u8,
    group: u64,
    first: u64,
    step: u64,
) where
    F: Form<C, D>,
    S: RealScalar,
    R: RealScalar,
{
    // SAFETY: by the caller's contract.
    let (t, slots, bc, bct) = unsafe {
        (
            space.tables(),
            space.slots.get(),
            space.bc.get(),
            space.bct.get(),
        )
    };
    let (nv, m) = (t.nodes * C, C * (1 + D));
    let owned = space.owned as i32;
    let g = Group::new(first, group);
    let (lane, gw) = (g.lane, g.width);
    let (ue, ve, re, fq, rows);
    // SAFETY: the group's shared memory holds residual_shared bytes; scalars take 8 or 16 bytes,
    // so the table rows are aligned.
    unsafe {
        ue = sh as *mut S;
        ve = ue.add(if F::RATE { nv } else { 0 });
        re = ve.add(nv);
        fq = re.add(nv);
        let end = fq.add(gw * m);
        rows = (end as usize).next_multiple_of(8) as *mut [*const f64; 2];
    }
    // SAFETY: the names are in device memory.
    let gname = |g: u32| unsafe { space.group(g) };
    let mut k = first / group;
    while k < ncells {
        // SAFETY: by the caller's contract.
        let c = unsafe { *cells.add(k as usize) } as usize;
        k += step / group;
        let sl = &slots[c * nv..][..nv];
        for j in (lane..nv).step_by(gw) {
            // SAFETY: entry j of the cell is this lane's.
            unsafe {
                let u = space.value(sl[j], &value, bc);
                *ue.add(j) = u;
                if F::RATE {
                    *ve.add(j) = at(rate, sl[j], u, owned as usize, bct);
                }
                *re.add(j) = S::zero();
            }
        }
        g.sync();
        if space.low != 0 {
            // SAFETY: the cell values (and rates) are written.
            unsafe {
                space.embed::<S, C>(ue, g);
                if F::RATE {
                    space.embed::<S, C>(ve, g);
                }
            }
            g.sync();
        }
        let fs = cell::facets(&t, c);
        let np = t.weights.len() + fs.len() * t.facet_weights.len();
        for ch in (0..np).step_by(gw) {
            if ch + lane < np {
                let (p, f) = point::<D, N>(&t, fs, c, ch + lane);
                // SAFETY: ue holds the cell values.
                let (u, grad) = unsafe { interpolate::<S, C, D>(&p, ue) };
                let qp = QuadPoint::new(u, grad, p.x.map(S::from_f64));
                let mut r = Integrands::new();
                match f {
                    None => {
                        let v = if F::RATE {
                            // SAFETY: ve holds the cell rates when F::RATE.
                            unsafe { values::<S, C, D>(&p, ve) }
                        } else {
                            [S::zero(); C]
                        };
                        form.eval(&qp, &v, &mut r)
                    }
                    Some(f) => {
                        form.boundary(gname(f.group), &cell::facet_point_of(&qp, &p.n), &mut r)
                    }
                }
                let w = S::from_f64(p.w);
                // SAFETY: the lane's integrands and table row.
                unsafe {
                    let fl = fq.add(lane * m);
                    for a in 0..C {
                        *fl.add(a * (1 + D)) = w * r.f0[a];
                        for e in 0..D {
                            let mut s = S::zero();
                            for d in 0..D {
                                s += S::from_f64(p.jit[d * D + e]) * r.f1[a][d];
                            }
                            *fl.add(a * (1 + D) + 1 + e) = w * s;
                        }
                    }
                    *rows.add(lane) = [p.phi.as_ptr(), p.gref.as_ptr()];
                }
            }
            g.sync();
            let cnt = gw.min(np - ch);
            for j in (lane..nv).step_by(gw) {
                let (n, a) = (j / C, j % C);
                // SAFETY: entry j is this lane's; the chunk's integrands and rows are written.
                unsafe {
                    let mut s = *re.add(j);
                    for i in 0..cnt {
                        let [phi, gref] = *rows.add(i);
                        let fi = fq.add(i * m + a * (1 + D));
                        s += S::from_f64(*phi.add(n)) * *fi;
                        for e in 0..D {
                            s += S::from_f64(*gref.add(n * D + e)) * *fi.add(1 + e);
                        }
                    }
                    *re.add(j) = s;
                }
            }
            g.sync();
        }
        let low = space.low != 0;
        for j in (lane..nv).step_by(gw) {
            if (0..owned).contains(&sl[j]) {
                // SAFETY: entry j is this lane's.
                let mut r = unsafe { *re.add(j) };
                if low && j < t.verts * C && space.low >> (j % C) & 1 != 0 {
                    // SAFETY: the cell residual is written (the chunk loop syncs).
                    r += unsafe { space.folded::<S, C>(j, |i| *re.add(i)) };
                }
                out(sl[j] as usize, r);
            }
        }
        if low {
            // The next cell rewrites entries other lanes read.
            g.sync();
        }
    }
}

/// `f += F(x)` on cells of one color: [`residual`] with free values from `x` and `xg`.
///
/// # Safety
///
/// As [`residual`]; `x` and `f` hold the owned free values and `xg` the ghosts.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn residual_vec<F, R, const C: usize, const D: usize, const N: usize>(
    form: &F,
    space: &DeviceSpace,
    rate: &Rate<R>,
    x: *const R,
    xg: *const R,
    f: *mut R,
    cells: *const u32,
    ncells: u64,
    sh: *mut u8,
    group: u64,
    first: u64,
    step: u64,
) where
    F: Form<C, D>,
    R: Real,
{
    let owned = space.owned as usize;
    // SAFETY: by the caller's contract; adds are atomic.
    unsafe {
        residual::<F, R, R, C, D, N>(
            form,
            space,
            (rate, Rate::<R>::at_r),
            |i| free(x, xg, owned, i),
            |i, v| add(f.add(i), v),
            cells,
            ncells,
            sh,
            group,
            first,
            step,
        )
    }
}

/// The parameters `np` values at `params`, then for `dp` 1 or 2 their tangents, then for 2 the
/// seeded parameter's index.
///
/// # Safety
///
/// `params` must hold what `dp` says, in device memory.
#[doc(hidden)]
#[inline(always)]
pub unsafe fn param_views<'a>(
    params: *const f64,
    np: u64,
    dp: u32,
) -> (&'a [f64], &'a [f64], usize) {
    let np = np as usize;
    // SAFETY: by the caller's contract.
    unsafe {
        if np == 0 {
            (&[], &[], usize::MAX)
        } else if dp >= 1 {
            (
                core::slice::from_raw_parts(params, np),
                core::slice::from_raw_parts(params.add(np), np),
                if dp == 2 {
                    *params.add(2 * np) as usize
                } else {
                    usize::MAX
                },
            )
        } else {
            (core::slice::from_raw_parts(params, np), &[], usize::MAX)
        }
    }
}

/// `out[j] += ` the sum over cells `first, first + step, ...` below `ncells` of the weighted
/// integrand (or terminal term) `j` of `cost` at each quadrature point, the cell by one thread.
/// `ue` is the thread's scratch for the cell values.
///
/// # Safety
///
/// `space` must be in device memory with no embedding (`low` 0); `x`, `xg`, and `out` must hold
/// the owned values, ghosts, and the sums; the first `ncells` cells must be the owned ones.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn cost_sum<I, R, const C: usize, const D: usize, const N: usize>(
    cost: &I,
    space: &DeviceSpace,
    (x, xg): (*const R, *const R),
    out: *mut R,
    (t, terminal): (f64, bool),
    params: &Params<R>,
    ue: &mut [R],
    ncells: u64,
    first: u64,
    step: u64,
) where
    I: super::FeCost<C, D>,
    R: Real,
{
    // SAFETY: by the caller's contract.
    let (tab, slots, bc) = unsafe { (space.tables(), space.slots.get(), space.bc.get()) };
    let (nv, owned) = (tab.nodes * C, space.owned as usize);
    let nc = cost.costs().min(8);
    let mut c = first;
    while c < ncells {
        let cu = c as usize;
        c += step;
        let sl = &slots[cu * nv..][..nv];
        for j in 0..nv {
            // SAFETY: by the caller's contract.
            ue[j] = unsafe { space.value(sl[j], |i| free(x, xg, owned, i), bc) };
        }
        let mut sums = [R::zero(); 8];
        for q in 0..tab.weights.len() {
            let p = cell::cell_ref_point::<D, N>(&tab, cu, q);
            // SAFETY: ue holds the cell values.
            let (u, grad) = unsafe { interpolate::<R, C, D>(&p, ue.as_ptr()) };
            let qp = QuadPoint::new(u, grad, p.x.map(R::from_f64));
            let mut r = [R::zero(); 8];
            match terminal {
                true => cost.terminal(t, &qp, params, &mut r[..nc]),
                false => cost.integrand(t, &qp, params, &mut r[..nc]),
            }
            let w = R::from_f64(p.w);
            for j in 0..nc {
                sums[j] += w * r[j];
            }
        }
        for (j, &s) in sums.iter().enumerate().take(nc) {
            // SAFETY: out holds a sum per cost.
            unsafe { add(out.add(j), s) };
        }
    }
}

/// `y += F'(x) a` on cells of one color: [`residual`] on `Dual<f64, 1>`.
///
/// # Safety
///
/// As [`residual_vec`], for `x`, `a` (with ghosts `xg`, `ag`), and `y`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn product<F, R, const C: usize, const D: usize, const N: usize>(
    form: &F,
    space: &DeviceSpace,
    rate: &Rate<R>,
    x: [*const R; 2],
    a: [*const R; 2],
    y: *mut R,
    cells: *const u32,
    ncells: u64,
    sh: *mut u8,
    group: u64,
    first: u64,
    step: u64,
) where
    F: Form<C, D>,
    R: Real,
{
    let owned = space.owned as usize;
    // SAFETY: by the caller's contract, as in residual_vec.
    unsafe {
        residual::<F, Dual<R, 1>, R, C, D, N>(
            form,
            space,
            (rate, Rate::<R>::at::<Dual<R, 1>>),
            |i| Dual::new(free(x[0], x[1], owned, i), [free(a[0], a[1], owned, i)]),
            |i, v| add(y.add(i), v.derivatives()[0]),
            cells,
            ncells,
            sh,
            group,
            first,
            step,
        )
    }
}

/// Adds row `(mm, a)` of a chunk's cell matrix on `K` nodes to the lane's row `kr` in shared
/// memory: the columns of each component sum in registers over the chunk's `cnt` points.
///
/// # Safety
///
/// `am` and `tr` must hold the chunk's point matrices and table rows; `kr` the lane's row.
#[inline(always)]
unsafe fn add_row<R: Real, const C: usize, const D: usize, const K: usize>(
    am: *const R,
    tr: *const [*const f64; 2],
    cnt: usize,
    mm: usize,
    a: usize,
    kr: *mut R,
    gw: usize,
) {
    let (m, b1) = (C * (1 + D), 1 + D);
    for b in 0..C {
        let mut acc = [R::ZERO; K];
        for i in 0..cnt {
            // SAFETY: by the caller's contract.
            unsafe {
                let [phi, gref] = *tr.add(i);
                let at = am.add(i * m * m + a * b1 * m + b * b1);
                let mut bm = [R::ZERO; 4];
                bm[0] = R::from_f64(*phi.add(mm));
                for e in 0..D {
                    bm[1 + e] = R::from_f64(*gref.add(mm * D + e));
                }
                let mut cv = [R::ZERO; 4];
                for (ii, &bi) in bm.iter().enumerate().take(b1) {
                    for (j, v) in cv.iter_mut().enumerate().take(b1) {
                        *v += bi * *at.add(ii * m + j);
                    }
                }
                for (n, s) in acc.iter_mut().enumerate() {
                    let mut v = cv[0] * R::from_f64(*phi.add(n));
                    for e in 0..D {
                        v += cv[1 + e] * R::from_f64(*gref.add(n * D + e));
                    }
                    *s += v;
                }
            }
        }
        for (n, &s) in acc.iter().enumerate() {
            // SAFETY: by the caller's contract.
            unsafe { *kr.add((n * C + b) * gw) += s };
        }
    }
}

/// Adds the Jacobian (or with `pre` the preconditioner's term) of the cells of one color to the
/// diagonal and off-diagonal blocks (row offsets, columns, values), a group per cell as in
/// [`residual`]. Lanes take `chunk` points each pass and store the model's derivatives against
/// the reference basis, `(C (1 + D))^2` a point; then a row of the cell matrix each. `sh` holds
/// [`jacobian_shared`] bytes.
///
/// # Safety
///
/// As [`residual_vec`]; the blocks must have the pattern of the space; `chunk` is at most `group`;
/// nonempty [`DeviceSpace::rows`] hold [`jacobian_rows`] values for each group launched.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn jacobian<F, R, const C: usize, const D: usize, const L: usize, const N: usize>(
    form: &F,
    space: &DeviceSpace,
    rate: &Rate<R>,
    x: [*const R; 2],
    cells: *const u32,
    ncells: u64,
    rows: [*const LocalIndex; 2],
    cols: [*const LocalIndex; 2],
    vals: [*mut R; 2],
    pre: bool,
    [au, at]: [f64; 2],
    chunk: usize,
    sh: *mut u8,
    group: u64,
    first: u64,
    step: u64,
) where
    F: Form<C, D>,
    R: Real,
{
    // SAFETY: by the caller's contract.
    let (t, slots, bc, bct, ghost_cols) = unsafe {
        (
            space.tables(),
            space.slots.get(),
            space.bc.get(),
            space.bct.get(),
            space.ghost_cols.get(),
        )
    };
    // Rate inputs follow the gradients'.
    let (au, at) = (R::from_f64(au), R::from_f64(at));
    let tl = C * (1 + D);
    let nn = t.nodes;
    let (nv, m, b1) = (nn * C, C * (1 + D), 1 + D);
    let owned = space.owned as i32;
    let g = Group::new(first, group);
    let (lane, gw) = (g.lane, g.width);
    let chunk = chunk.min(gw);
    let krows = nv.div_ceil(gw);
    // Rows of components of lower degree after the vertices fold into the vertex rows.
    let low = space.low != 0;
    let folds = |row: usize| low && row >= t.verts * C && space.low >> (row % C) & 1 != 0;
    let (ue, ve, am, krow, tr, keys, order);
    // SAFETY: the group's shared memory holds jacobian_shared bytes.
    unsafe {
        ue = sh as *mut R;
        ve = ue.add(nv);
        am = ve.add(if F::RATE { nv } else { 0 });
        let kn = krows * gw * nv;
        let next;
        (krow, next) = if space.rows.len == 0 {
            let r = am.add(chunk * m * m);
            (r, r.add(kn))
        } else {
            // The group's part of the global rows.
            let w = (first / group) as usize;
            (
                (space.rows.ptr as *mut R).add(w * kn),
                am.add(chunk * m * m),
            )
        };
        tr = (next as usize).next_multiple_of(8) as *mut [*const f64; 2];
        keys = tr.add(chunk) as *mut u64;
        order = keys.add(nv) as *mut u32;
    }
    // SAFETY: the names are in device memory.
    let gname = |g: u32| unsafe { space.group(g) };
    let mut k = first / group;
    while k < ncells {
        // SAFETY: by the caller's contract.
        let c = unsafe { *cells.add(k as usize) } as usize;
        k += step / group;
        let sl = &slots[c * nv..][..nv];
        for j in (lane..nv).step_by(gw) {
            // SAFETY: by the caller's contract; entry j is this lane's.
            unsafe {
                let u = space.value(sl[j], |i| free(x[0], x[1], owned as usize, i), bc);
                *ue.add(j) = u;
                if F::RATE {
                    *ve.add(j) = rate.at_r(sl[j], u, owned as usize, bct);
                }
            }
        }
        for j in (lane..krows * gw * nv).step_by(gw) {
            // SAFETY: the lane's column of the rows.
            unsafe { *krow.add(j) = R::ZERO };
        }
        // The cell's columns as (block, column) keys, unused ones last, and their order.
        for j in (lane..nv).step_by(gw) {
            let key = match sl[j] {
                col if col < 0 => u64::MAX,
                col if col < owned => col as u64,
                col => match ghost_cols[(col - owned) as usize] {
                    -1 => u64::MAX,
                    g => 1 << 40 | g as u64,
                },
            };
            // SAFETY: entry j is this lane's.
            unsafe { *keys.add(j) = key };
        }
        g.sync();
        for j in (lane..nv).step_by(gw) {
            // SAFETY: the keys are written; ranks are distinct.
            unsafe {
                let kj = *keys.add(j);
                let mut r = 0;
                for t in 0..nv {
                    let kt = *keys.add(t);
                    r += (kt < kj || (kt == kj && t < j)) as usize;
                }
                *order.add(r) = j as u32;
            }
        }
        g.sync();
        if low {
            // SAFETY: the cell values (and rates) are written.
            unsafe {
                space.embed::<R, C>(ue, g);
                if F::RATE {
                    space.embed::<R, C>(ve, g);
                }
            }
            g.sync();
        }
        let fs = cell::facets(&t, c);
        let np = t.weights.len() + fs.len() * t.facet_weights.len();
        for ch in (0..np).step_by(chunk) {
            if lane < chunk && ch + lane < np {
                let (p, f) = point::<D, N>(&t, fs, c, ch + lane);
                // SAFETY: ue holds the cell values.
                let (u, grad) = unsafe { interpolate::<R, C, D>(&p, ue) };
                // Inputs: u[k] in lane k, grad[k][d] in lane C + k D + d.
                let qp = QuadPoint::new(
                    core::array::from_fn(|k| Dual::<R, L>::variable(u[k], k)),
                    core::array::from_fn(|k| {
                        core::array::from_fn(|d| Dual::variable(grad[k][d], C + k * D + d))
                    }),
                    p.x.map(|v| Dual::constant(R::from_f64(v))),
                );
                let mut r = Integrands::new();
                match f {
                    None if pre => {
                        form.eval_preconditioner(&qp, &mut r);
                    }
                    None => {
                        let v = if F::RATE {
                            // SAFETY: ve holds the cell rates.
                            let v = unsafe { values::<R, C, D>(&p, ve) };
                            core::array::from_fn(|k| Dual::variable(v[k], tl + k))
                        } else {
                            [Dual::constant(R::ZERO); C]
                        };
                        form.eval(&qp, &v, &mut r)
                    }
                    Some(f) => {
                        form.boundary(gname(f.group), &cell::facet_point_of(&qp, &p.n), &mut r)
                    }
                }
                // Test function (a, i) and trial function (b, j) against the reference basis:
                // i = 0 the value, 1 + e reference derivative e.
                for a in 0..C {
                    for i in 0..b1 {
                        let mut dv = [R::ZERO; L];
                        if i == 0 {
                            dv = *r.f0[a].derivatives();
                        } else {
                            for d in 0..D {
                                let s = R::from_f64(p.jit[d * D + i - 1]);
                                for (v, &g) in dv.iter_mut().zip(r.f1[a][d].derivatives()) {
                                    *v += s * g;
                                }
                            }
                        }
                        for b in 0..C {
                            for j in 0..b1 {
                                let v = if j == 0 {
                                    let v = au * dv[b];
                                    if F::RATE { v + at * dv[tl + b] } else { v }
                                } else {
                                    let mut s = R::ZERO;
                                    for d in 0..D {
                                        s += R::from_f64(p.jit[d * D + j - 1]) * dv[C + b * D + d];
                                    }
                                    au * s
                                };
                                // SAFETY: the lane's point matrix.
                                unsafe {
                                    *am.add(lane * m * m + (a * b1 + i) * m + b * b1 + j) =
                                        R::from_f64(p.w) * v
                                };
                            }
                        }
                    }
                }
                // SAFETY: the lane's table row.
                unsafe { *tr.add(lane) = [p.phi.as_ptr(), p.gref.as_ptr()] };
            }
            g.sync();
            let cnt = chunk.min(np - ch);
            for kk in 0..krows {
                let row = lane + kk * gw;
                if row >= nv || !((0..owned).contains(&sl[row]) || folds(row)) {
                    continue;
                }
                let (mm, a) = (row / C, row % C);
                let kr = krow.wrapping_add(kk * nv * gw + lane);
                // SAFETY: the chunk's matrices and table rows are written; kr is the lane's row.
                // Spaces have the node counts of degrees 1 and 2 (oxpetsc-fe checks).
                unsafe {
                    match (D, nn) {
                        (2, 3) => add_row::<R, C, D, 3>(am, tr, cnt, mm, a, kr, gw),
                        (_, 4) => add_row::<R, C, D, 4>(am, tr, cnt, mm, a, kr, gw),
                        (2, 6) => add_row::<R, C, D, 6>(am, tr, cnt, mm, a, kr, gw),
                        (2, 9) => add_row::<R, C, D, 9>(am, tr, cnt, mm, a, kr, gw),
                        (3, 8) => add_row::<R, C, D, 8>(am, tr, cnt, mm, a, kr, gw),
                        (3, 10) => add_row::<R, C, D, 10>(am, tr, cnt, mm, a, kr, gw),
                        (3, 27) => add_row::<R, C, D, 27>(am, tr, cnt, mm, a, kr, gw),
                        _ => {}
                    }
                }
            }
            g.sync();
        }
        if low {
            // E^T K E (oxpetsc-fe's Space::fold_matrix): the lane's rows fold their columns,
            // then the vertex rows take the rows after the vertices.
            for kk in 0..krows {
                let row = lane + kk * gw;
                if row >= nv || !((0..owned).contains(&sl[row]) || folds(row)) {
                    continue;
                }
                let kr = krow.wrapping_add(kk * nv * gw + lane);
                for j in 0..t.verts * C {
                    if space.low >> (j % C) & 1 != 0 {
                        // SAFETY: kr is the lane's row.
                        unsafe { *kr.add(j * gw) += space.folded::<R, C>(j, |i| *kr.add(i * gw)) };
                    }
                }
            }
            g.sync();
            for kk in 0..krows {
                let row = lane + kk * gw;
                if row >= t.verts * C
                    || space.low >> (row % C) & 1 == 0
                    || !(0..owned).contains(&sl[row])
                {
                    continue;
                }
                let kr = krow.wrapping_add(kk * nv * gw + lane);
                for j in 0..nv {
                    // SAFETY: kr is the lane's row; the rows after the vertices are folded, and
                    // no lane writes them now.
                    unsafe {
                        *kr.add(j * gw) += space
                            .folded::<R, C>(row, |i| *krow.add(((i / gw) * nv + j) * gw + i % gw))
                    };
                }
            }
        }
        for kk in 0..krows {
            let r = lane + kk * gw;
            if r >= nv || !(0..owned).contains(&sl[r]) {
                continue;
            }
            let row = sl[r] as usize;
            // Merges the cell's ordered columns with the row's, block by block.
            // SAFETY: the blocks' rows are sorted; adds are atomic.
            unsafe {
                let mut block = 0;
                let (mut p, mut hi) = (*rows[0].add(row) as usize, *rows[0].add(row + 1) as usize);
                for o in 0..nv {
                    let j = *order.add(o) as usize;
                    let key = *keys.add(j);
                    if key == u64::MAX {
                        break;
                    }
                    if (key >> 40) as usize != block {
                        block = 1;
                        (p, hi) = (*rows[1].add(row) as usize, *rows[1].add(row + 1) as usize);
                    }
                    let col = (key & ((1 << 40) - 1)) as LocalIndex;
                    while p < hi && *cols[block].add(p) < col {
                        p += 1;
                    }
                    if p < hi && *cols[block].add(p) == col {
                        add(vals[block].add(p), *krow.add((kk * nv + j) * gw + lane));
                    }
                }
            }
        }
        // The next cell rewrites the keys.
        g.sync();
    }
}

/// Exports the device loops of a [`FeModel`] with `C` components in `D` dimensions as
/// `extern "C"` symbols, for the crate that `oxpetsc-build` generates: `oxp_<name>_residual<N>`,
/// `oxp_<name>_product<N>`, and `oxp_<name>_jacobian<N>` for simplices (N = 10) and tensor cells
/// (N = 27), and the global `oxp_<name>_size`.
#[doc(hidden)]
#[macro_export]
macro_rules! export_fe_model_as {
    ($m:ty, $c:literal, $d:literal, $name:ident, $r:ty, $sfx:literal) => {
        const _: () = {
            use $crate::LocalIndex;
            use $crate::fe::device::{DeviceSpace, Rate, Steady};

            macro_rules! cells {
                                ($n:literal) => {
                                    const _: () = {
                                        /// # Safety
                                        ///
                                        /// As `oxpetsc_kernel::fe::device::residual_vec`.
                                        #[allow(clippy::too_many_arguments)]
                                        #[unsafe(export_name = concat!(
                                            "oxp_", stringify!($name), "_residual", stringify!($n), $sfx
                                        ))]
                                        unsafe extern "C" fn residual(
                                            model: *const $m,
                                            space: *const DeviceSpace,
                                            x: *const $r,
                                            xg: *const $r,
                                            f: *mut $r,
                                            cells: *const u32,
                                            ncells: u64,
                                            sh: *mut u8,
                                            group: u64,
                                            first: u64,
                                            step: u64,
                                        ) {
                                            // SAFETY: by the caller's contract.
                                            unsafe {
                                                $crate::fe::device::residual_vec::<_, $r, $c, $d, $n>(
                                                    &Steady(&*model),
                                                    &*space,
                                                    &Rate::<$r>::NONE,
                                                    x,
                                                    xg,
                                                    f,
                                                    cells,
                                                    ncells,
                                                    sh,
                                                    group,
                                                    first,
                                                    step,
                                                )
                                            }
                                        }

                                        /// # Safety
                                        ///
                                        /// As `oxpetsc_kernel::fe::device::product`.
                                        #[allow(clippy::too_many_arguments)]
                                        #[unsafe(export_name = concat!(
                                            "oxp_", stringify!($name), "_product", stringify!($n), $sfx
                                        ))]
                                        unsafe extern "C" fn product(
                                            model: *const $m,
                                            space: *const DeviceSpace,
                                            x: *const $r,
                                            xg: *const $r,
                                            a: *const $r,
                                            ag: *const $r,
                                            y: *mut $r,
                                            cells: *const u32,
                                            ncells: u64,
                                            sh: *mut u8,
                                            group: u64,
                                            first: u64,
                                            step: u64,
                                        ) {
                                            // SAFETY: by the caller's contract.
                                            unsafe {
                                                $crate::fe::device::product::<_, $r, $c, $d, $n>(
                                                    &Steady(&*model),
                                                    &*space,
                                                    &Rate::<$r>::NONE,
                                                    [x, xg],
                                                    [a, ag],
                                                    y,
                                                    cells,
                                                    ncells,
                                                    sh,
                                                    group,
                                                    first,
                                                    step,
                                                )
                                            }
                                        }

                                        /// # Safety
                                        ///
                                        /// As `oxpetsc_kernel::fe::device::jacobian`.
                                        #[allow(clippy::too_many_arguments)]
                                        #[unsafe(export_name = concat!(
                                            "oxp_", stringify!($name), "_jacobian", stringify!($n), $sfx
                                        ))]
                                        unsafe extern "C" fn jacobian(
                                            model: *const $m,
                                            space: *const DeviceSpace,
                                            x: *const $r,
                                            xg: *const $r,
                                            cells: *const u32,
                                            ncells: u64,
                                            drows: *const LocalIndex,
                                            dcols: *const LocalIndex,
                                            dvals: *mut $r,
                                            orows: *const LocalIndex,
                                            ocols: *const LocalIndex,
                                            ovals: *mut $r,
                                            pre: u64,
                                            chunk: u64,
                                            sh: *mut u8,
                                            group: u64,
                                            first: u64,
                                            step: u64,
                                        ) {
                                            // SAFETY: by the caller's contract.
                                            unsafe {
                                                $crate::fe::device::jacobian::<
                                                    _,
                                                    $r,
                                                    $c,
                                                    $d,
                                                    { ($c * (1 + $d) + 3) / 4 * 4 },
                                                    $n,
                                                >(
                                                    &Steady(&*model),
                                                    &*space,
                                                    &Rate::<$r>::NONE,
                                                    [x, xg],
                                                    cells,
                                                    ncells,
                                                    [drows, orows],
                                                    [dcols, ocols],
                                                    [dvals, ovals],
                                                    pre != 0,
                                                    [1.0, 0.0],
                                                    chunk as usize,
                                                    sh,
                                                    group,
                                                    first,
                                                    step,
                                                )
                                            }
                                        }
                                    };
                                };
                            }
            cells!(10);
            cells!(27);
        };
    };
}

/// Exports the device loops of a [`FeTimeModel`] as [`export_fe_model!`] does, as
/// `oxp_<name>_tresidual<N>`, `oxp_<name>_tproduct<N>`, and `oxp_<name>_tjacobian<N>`: the
/// residual `M(u) v - F(t, u)` of [`Timed`] with the rates of [`Rate`].
#[doc(hidden)]
#[macro_export]
macro_rules! export_fe_time_model_as {
    ($m:ty, $c:literal, $d:literal, $name:ident, $r:ty, $sfx:literal, $dp:literal) => {
        const _: () = {
            use $crate::fe::device::{DeviceSpace, Rate, Timed};
            use $crate::LocalIndex;

            /// The form and rates from the time arguments.
            ///
            /// # Safety
            ///
            /// `model` and `params` (`np` values, then their tangents if `$dp` is 1 or 2, then the seeded parameter if 2) must be in device
            /// memory.
            #[allow(clippy::too_many_arguments)]
            #[inline(always)]
            unsafe fn form<'a>(
                model: *const $m,
                t: f64,
                sel: u64,
                params: *const f64,
                np: u64,
                z: *const $r,
                zg: *const $r,
                [c0, a, b, cbt]: [f64; 4],
            ) -> (Timed<'a, $m>, Rate<$r>) {
                // SAFETY: by the caller's contract.
                let (params, dp, seed): (&[f64], &[f64], usize) = unsafe {
                    if np == 0 {
                        (&[], &[], usize::MAX)
                    } else if $dp >= 1 {
                        (
                            core::slice::from_raw_parts(params, np as usize),
                            core::slice::from_raw_parts(params.add(np as usize), np as usize),
                            // 2: the seed's index follows the tangents.
                            if $dp == 2 {
                                *params.add(2 * np as usize) as usize
                            } else {
                                usize::MAX
                            },
                        )
                    } else {
                        (
                            core::slice::from_raw_parts(params, np as usize),
                            &[],
                            usize::MAX,
                        )
                    }
                };
                (
                    Timed {
                        // SAFETY: by the caller's contract.
                        model: unsafe { &*model },
                        t,
                        params,
                        dp,
                        seed,
                        sel: sel as u32,
                    },
                    Rate {
                        z: [z, zg],
                        c0,
                        a,
                        b,
                        cbt,
                    },
                )
            }

            macro_rules! cells {
                ($n:literal) => {
                    const _: () = {
                        /// # Safety
                        ///
                        /// As `oxpetsc_kernel::fe::device::residual_vec`.
                        #[allow(clippy::too_many_arguments)]
                        #[unsafe(export_name = concat!(
                            "oxp_", stringify!($name), "_tresidual", stringify!($n), $sfx
                        ))]
                        unsafe extern "C" fn residual(
                            model: *const $m,
                            space: *const DeviceSpace,
                            x: *const $r,
                            xg: *const $r,
                            z: *const $r,
                            zg: *const $r,
                            f: *mut $r,
                            t: f64,
                            sel: u64,
                            c0: f64,
                            a: f64,
                            b: f64,
                            cbt: f64,
                            params: *const f64,
                            np: u64,
                            cells: *const u32,
                            ncells: u64,
                            sh: *mut u8,
                            group: u64,
                            first: u64,
                            step: u64,
                        ) {
                            // SAFETY: by the caller's contract.
                            unsafe {
                                let (form, rate) =
                                    form(model, t, sel, params, np, z, zg, [c0, a, b, cbt]);
                                $crate::fe::device::residual_vec::<_, $r, $c, $d, $n>(
                                    &form, &*space, &rate, x, xg, f, cells, ncells, sh, group,
                                    first, step,
                                )
                            }
                        }

                        /// # Safety
                        ///
                        /// As `oxpetsc_kernel::fe::device::product`.
                        #[allow(clippy::too_many_arguments)]
                        #[unsafe(export_name = concat!(
                            "oxp_", stringify!($name), "_tproduct", stringify!($n), $sfx
                        ))]
                        unsafe extern "C" fn product(
                            model: *const $m,
                            space: *const DeviceSpace,
                            x: *const $r,
                            xg: *const $r,
                            da: *const $r,
                            dag: *const $r,
                            z: *const $r,
                            zg: *const $r,
                            y: *mut $r,
                            t: f64,
                            sel: u64,
                            c0: f64,
                            a: f64,
                            b: f64,
                            cbt: f64,
                            params: *const f64,
                            np: u64,
                            cells: *const u32,
                            ncells: u64,
                            sh: *mut u8,
                            group: u64,
                            first: u64,
                            step: u64,
                        ) {
                            // SAFETY: by the caller's contract.
                            unsafe {
                                let (form, rate) =
                                    form(model, t, sel, params, np, z, zg, [c0, a, b, cbt]);
                                $crate::fe::device::product::<_, $r, $c, $d, $n>(
                                    &form,
                                    &*space,
                                    &rate,
                                    [x, xg],
                                    [da, dag],
                                    y,
                                    cells,
                                    ncells,
                                    sh,
                                    group,
                                    first,
                                    step,
                                )
                            }
                        }

                        /// # Safety
                        ///
                        /// As `oxpetsc_kernel::fe::device::jacobian`.
                        #[allow(clippy::too_many_arguments)]
                        #[unsafe(export_name = concat!(
                            "oxp_", stringify!($name), "_tjacobian", stringify!($n), $sfx
                        ))]
                        unsafe extern "C" fn jacobian(
                            model: *const $m,
                            space: *const DeviceSpace,
                            x: *const $r,
                            xg: *const $r,
                            z: *const $r,
                            zg: *const $r,
                            t: f64,
                            sel: u64,
                            c0: f64,
                            a: f64,
                            b: f64,
                            cbt: f64,
                            params: *const f64,
                            np: u64,
                            cells: *const u32,
                            ncells: u64,
                            drows: *const LocalIndex,
                            dcols: *const LocalIndex,
                            dvals: *mut $r,
                            orows: *const LocalIndex,
                            ocols: *const LocalIndex,
                            ovals: *mut $r,
                            au: f64,
                            at: f64,
                            chunk: u64,
                            sh: *mut u8,
                            group: u64,
                            first: u64,
                            step: u64,
                        ) {
                            // SAFETY: by the caller's contract.
                            unsafe {
                                let (form, rate) =
                                    form(model, t, sel, params, np, z, zg, [c0, a, b, cbt]);
                                $crate::fe::device::jacobian::<
                                    _,
                                    $r,
                                    $c,
                                    $d,
                                    { ($c * (2 + $d) + 3) / 4 * 4 },
                                    $n,
                                >(
                                    &form,
                                    &*space,
                                    &rate,
                                    [x, xg],
                                    cells,
                                    ncells,
                                    [drows, orows],
                                    [dcols, ocols],
                                    [dvals, ovals],
                                    false,
                                    [au, at],
                                    chunk as usize,
                                    sh,
                                    group,
                                    first,
                                    step,
                                )
                            }
                        }
                    };
                };
            }
            cells!(10);
            cells!(27);
        };
    };
}

/// Exports the device loops of a [`FeModel`] with `C` components in `D` dimensions as
/// `extern "C"` symbols, for the crate that `oxpetsc-build` generates: `oxp_<name>_residual<N>`,
/// `oxp_<name>_product<N>`, and `oxp_<name>_jacobian<N>` for simplices (N = 10) and tensor cells
/// (N = 27) in `f64`, the same with `_f32` appended in `f32`, and the global `oxp_<name>_size`.
#[doc(hidden)]
#[macro_export]
macro_rules! export_fe_model {
    ($m:ty, $c:literal, $d:literal, $name:ident) => {
        const _: () = {
            #[unsafe(export_name = concat!("oxp_", stringify!($name), "_size"))]
            static SIZE: u64 = core::mem::size_of::<$m>() as u64;
        };
        $crate::export_fe_model_as!($m, $c, $d, $name, f64, "");
        $crate::export_fe_model_as!($m, $c, $d, $name, f32, "_f32");
    };
}

/// As [`export_fe_model!`], for a [`FeTimeModel`]: `oxp_<name>_tresidual<N>`,
/// `oxp_<name>_tproduct<N>`, and `oxp_<name>_tjacobian<N>`, with `_f32` for `f32`.
#[doc(hidden)]
#[macro_export]
macro_rules! export_fe_time_model {
    ($m:ty, $c:literal, $d:literal, $name:ident) => {
        const _: () = {
            #[unsafe(export_name = concat!("oxp_", stringify!($name), "_size"))]
            static SIZE: u64 = core::mem::size_of::<$m>() as u64;
        };
        $crate::export_fe_time_model_as!($m, $c, $d, $name, f64, "", 0);
        $crate::export_fe_time_model_as!($m, $c, $d, $name, f32, "_f32", 0);
        // Pairs of a value and a tangent, with the parameters' tangents: the second-order
        // passes of adjoints.
        $crate::export_fe_time_model_as!($m, $c, $d, $name, $crate::Dual<f64, 1>, "_dual", 1);
        // Nested pairs with one parameter seeded in the outer one: parameter derivatives.
        $crate::export_fe_time_model_as!(
            $m, $c, $d, $name, $crate::Dual<$crate::Dual<f64, 1>, 1>, "_dual2", 2
        );
    };
}

/// Exports the device loops of a [`FeCost`](super::FeCost) with `C` components in `D`
/// dimensions, for the crate that `oxpetsc-build` generates: `oxp_<name>_tresidual<N>` (the
/// gradient of one cost, selected by `sel = 2 * cost + terminal`, with the time model's
/// arguments) in `f64` and, with the parameters' tangents, on pairs (`_dual`), `oxp_<name>_csum<N>`
/// (the sums of the costs over the owned cells) in `f64`, with a seeded parameter on pairs
/// (`_seed`), and on nested pairs (`_dual2`), and `oxp_<name>_size`.
#[doc(hidden)]
#[macro_export]
macro_rules! export_fe_cost {
    ($i:ty, $c:literal, $d:literal, $name:ident) => {
        const _: () = {
            #[unsafe(export_name = concat!("oxp_", stringify!($name), "_size"))]
            static SIZE: u64 = core::mem::size_of::<$i>() as u64;
        };
        $crate::export_fe_cost_as!($i, $c, $d, $name, f64, "", 0, 0);
        $crate::export_fe_cost_as!($i, $c, $d, $name, $crate::Dual<f64, 1>, "_dual", 1, 2);
        $crate::export_fe_cost_as!(
            $i, $c, $d, $name, $crate::Dual<$crate::Dual<f64, 1>, 1>, "_dual2", 2, 2
        );
    };
}

/// One scalar of [`export_fe_cost!`]: the gradient with `$dp` parameter mode and the sums with
/// `$sdp`.
#[doc(hidden)]
#[macro_export]
macro_rules! export_fe_cost_as {
    ($i:ty, $c:literal, $d:literal, $name:ident, $r:ty, $sfx:literal, $dp:literal, $sdp:literal) => {
        const _: () = {
            use $crate::fe::cost::CostForm;
            use $crate::fe::device::{DeviceSpace, Rate, param_views};

            macro_rules! cells {
                ($n:literal) => {
                    const _: () = {
                        /// # Safety
                        ///
                        /// As `oxpetsc_kernel::fe::device::residual_vec`.
                        #[allow(clippy::too_many_arguments)]
                        #[unsafe(export_name = concat!(
                            "oxp_", stringify!($name), "_tresidual", stringify!($n), $sfx
                        ))]
                        unsafe extern "C" fn residual(
                            cost: *const $i,
                            space: *const DeviceSpace,
                            x: *const $r,
                            xg: *const $r,
                            z: *const $r,
                            zg: *const $r,
                            f: *mut $r,
                            t: f64,
                            sel: u64,
                            c0: f64,
                            a: f64,
                            b: f64,
                            cbt: f64,
                            params: *const f64,
                            np: u64,
                            cells: *const u32,
                            ncells: u64,
                            sh: *mut u8,
                            group: u64,
                            first: u64,
                            step: u64,
                        ) {
                            // SAFETY: by the caller's contract.
                            unsafe {
                                let (params, dp, seed) = param_views(params, np, $dp);
                                let form = CostForm {
                                    cost: &*cost,
                                    t,
                                    params,
                                    dp,
                                    seed,
                                    sel: sel as u32,
                                };
                                let rate = Rate::<$r> {
                                    z: [z, zg],
                                    c0,
                                    a,
                                    b,
                                    cbt,
                                };
                                $crate::fe::device::residual_vec::<_, $r, $c, $d, $n>(
                                    &form, &*space, &rate, x, xg, f, cells, ncells, sh, group,
                                    first, step,
                                )
                            }
                        }

                        /// # Safety
                        ///
                        /// As `oxpetsc_kernel::fe::device::cost_sum`.
                        #[allow(clippy::too_many_arguments)]
                        #[unsafe(export_name = concat!(
                            "oxp_", stringify!($name), "_csum", stringify!($n), $sfx
                        ))]
                        unsafe extern "C" fn sums(
                            cost: *const $i,
                            space: *const DeviceSpace,
                            x: *const $r,
                            xg: *const $r,
                            out: *mut $r,
                            t: f64,
                            terminal: u64,
                            params: *const f64,
                            np: u64,
                            ncells: u64,
                            first: u64,
                            step: u64,
                        ) {
                            // SAFETY: by the caller's contract.
                            unsafe {
                                let (params, dp, seed) = param_views(params, np, $sdp);
                                let p = $crate::fe::device::params_of::<$r>(params, dp, seed);
                                let mut ue = [<$r as $crate::Scalar>::zero(); $n * $c];
                                $crate::fe::device::cost_sum::<_, $r, $c, $d, $n>(
                                    &*cost,
                                    &*space,
                                    (x, xg),
                                    out,
                                    (t, terminal != 0),
                                    &p,
                                    &mut ue,
                                    ncells,
                                    first,
                                    step,
                                )
                            }
                        }
                    };
                };
            }
            cells!(10);
            cells!(27);
        };
    };
}
