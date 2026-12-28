//! The per-point loops that run a [`PointFunction`] on a GPU, one thread per point.
//!
//! `export_point_function!` instantiates them for one function as `extern "C"` symbols that the
//! CUDA C entry points call. They mirror `Da::eval_points` and `AdJacobian` on the host, so the
//! arithmetic gives the host's bits.

use crate::{Dual, GlobalIndex, GridShape, LocalIndex, Patch, PointFunction, RealScalar, Scalar};

/// No matrix entries for this offset (as on the host).
pub const NONE: u32 = u32::MAX;

/// The inputs differentiated in one evaluation. Few lanes keep each thread's box of dual numbers
/// small, which makes up for the evaluations they repeat.
pub const LANES: usize = 4;

/// The stencil boxes that live in each thread's local memory, by number of points: widths 1 and
/// 2 in one, two, and three dimensions. Other boxes go in scratch memory.
pub const LOCAL_BOXES: [usize; 6] = [3, 5, 9, 25, 27, 125];

/// A grid as the device loops see it: the owned and ghosted boxes and the grid's shape.
#[doc(hidden)]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeviceGrid {
    /// The first owned point and the owned box's size.
    pub owned: [GlobalIndex; 6],
    /// The first ghosted point and the ghosted box's size.
    pub ghosted: [GlobalIndex; 6],
    pub shape: GridShape,
}

impl DeviceGrid {
    /// The number of owned points.
    #[inline(always)]
    pub fn points(&self) -> u64 {
        (self.owned[3] * self.owned[4] * self.owned[5]) as u64
    }

    /// The point strides of a local vector.
    #[inline(always)]
    pub fn strides(&self) -> [usize; 3] {
        let g = &self.ghosted;
        [1, g[3] as usize, (g[3] * g[4]) as usize]
    }

    /// The `n`-th owned point and its position in a local vector, by point.
    #[inline(always)]
    pub fn point(&self, n: u64) -> ([GlobalIndex; 3], usize) {
        let o = &self.owned;
        let n = n as GlobalIndex;
        let (i, r) = (n % o[3], n / o[3]);
        let (j, k) = (r % o[4], r / o[4]);
        let p = [o[0] + i, o[1] + j, o[2] + k];
        let g = &self.ghosted;
        let at = (p[0] - g[0]) + g[3] * ((p[1] - g[1]) + g[4] * (p[2] - g[2]));
        (p, at as usize)
    }
}

/// `f = F(x)` at the owned points `first, first + step, ...`, from the local vector `local`.
///
/// # Safety
///
/// `local` must hold `D` values for each ghosted point of `grid` and `f` for each owned point.
#[doc(hidden)]
#[inline(always)]
pub unsafe fn residual<F: PointFunction<D>, S: Scalar, const D: usize>(
    fun: &F,
    grid: &DeviceGrid,
    local: *const S,
    f: *mut S,
    first: u64,
    step: u64,
) {
    let g = &grid.ghosted;
    let len = (g[3] * g[4] * g[5]) as usize * D;
    // SAFETY: by the caller's contract.
    let data = unsafe { core::slice::from_raw_parts(local, len) };
    let strides = grid.strides();
    let mut n = first;
    while n < grid.points() {
        let (p, center) = grid.point(n);
        // SAFETY: the local vector holds every ghosted point, which includes the stencil of
        // each owned point inside the grid or across a periodic edge.
        let x = unsafe { Patch::new(data, center, strides, p, &grid.shape) };
        let v = fun.eval(&x);
        for (c, v) in v.into_iter().enumerate() {
            // SAFETY: f holds D values per owned point.
            unsafe { *f.add(n as usize * D + c) = v };
        }
        n += step;
    }
}

/// For parameter `seed`, `out = (dF/dp_seed, d/deps dF/dp_seed)` at the owned points `first,
/// first + step, ...` from the nested constant local vector `local` (a state and its tangent):
/// `F` on nested dual numbers with the parameter seeded in the outer one and the parameters'
/// tangents in the inner one.
///
/// # Safety
///
/// `local` must hold `D` values for each ghosted point of `grid` and `out` for each owned point.
#[doc(hidden)]
#[inline(always)]
pub unsafe fn param_second<F: crate::SeededFn<D>, R: RealScalar, const D: usize>(
    fun: &F,
    grid: &DeviceGrid,
    local: *const Dual<Dual<R, 1>, 1>,
    out: *mut Dual<R, 1>,
    seed: u64,
    first: u64,
    step: u64,
) {
    let g = &grid.ghosted;
    let len = (g[3] * g[4] * g[5]) as usize * D;
    // SAFETY: by the caller's contract.
    let data = unsafe { core::slice::from_raw_parts(local, len) };
    let strides = grid.strides();
    let mut n = first;
    while n < grid.points() {
        let (p, center) = grid.point(n);
        // SAFETY: as in `residual`.
        let x = unsafe { Patch::new(data, center, strides, p, &grid.shape) };
        let v = fun.seeded::<R>(&x, seed as usize);
        for (c, v) in v.into_iter().enumerate() {
            // SAFETY: out holds D values per owned point.
            unsafe { *out.add(n as usize * D + c) = v.derivatives()[0] };
        }
        n += step;
    }
}

/// One pass of the AD Jacobian, as `AdJacobian` on the host: for the inputs `start..start + N`
/// of each owned point's stencil, evaluates `fun` on dual numbers and adds the derivatives to
/// the point's rows. Every thread has a stencil box of its own in `scratch`.
///
/// # Safety
///
/// `local` must hold `D` values per ghosted point; `offsets` the `m` stencil offsets;
/// `positions` `m` entries per owned point, as `AdJacobian` finds them; `rows` the row offsets
/// and `vals` the values of the diagonal and off-diagonal blocks; `scratch` `nbox` dual numbers
/// per thread for `step` threads, where `nbox` is the box size times `D`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn jacobian<F: PointFunction<D>, R: RealScalar, const D: usize, const N: usize>(
    fun: &F,
    grid: &DeviceGrid,
    local: *const R,
    offsets: *const [GlobalIndex; 3],
    m: usize,
    box_: &BoxShape,
    positions: *const u32,
    rows: [*const LocalIndex; 2],
    vals: [*mut R; 2],
    start: usize,
    scratch: *mut Dual<R, N>,
    first: u64,
    step: u64,
) {
    let nbox = box_.len * D;
    // SAFETY: by the caller's contract, each thread's box is its own.
    let buf = unsafe { core::slice::from_raw_parts_mut(scratch.add(first as usize * nbox), nbox) };
    // SAFETY: by the caller's contract.
    unsafe {
        jacobian_in(
            fun, grid, local, offsets, m, box_, positions, rows, vals, start, buf, first, step,
        )
    }
}

/// As [`jacobian`], with the thread's box in `buf`, which holds `box_.len * D` dual numbers.
///
/// # Safety
///
/// As [`jacobian`], without `scratch`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn jacobian_in<F: PointFunction<D>, R: RealScalar, const D: usize, const N: usize>(
    fun: &F,
    grid: &DeviceGrid,
    local: *const R,
    offsets: *const [GlobalIndex; 3],
    m: usize,
    box_: &BoxShape,
    positions: *const u32,
    rows: [*const LocalIndex; 2],
    vals: [*mut R; 2],
    start: usize,
    buf: &mut [Dual<R, N>],
    first: u64,
    step: u64,
) {
    // SAFETY: by the caller's contract.
    let offsets = unsafe { core::slice::from_raw_parts(offsets, m) };
    let at = |s: [usize; 3], o: &[GlobalIndex; 3]| {
        (o[0] as isize + o[1] as isize * s[1] as isize + o[2] as isize * s[2] as isize) * D as isize
    };
    let gs = grid.strides();
    let lane = |k: usize| k.checked_sub(start).filter(|&l| l < N);
    // Input k = t D + c is the value c at offset t; its derivatives stay for the pass.
    for (t, o) in offsets.iter().enumerate() {
        let b = (box_.center as isize * D as isize + at(box_.strides, o)) as usize;
        for c in 0..D {
            buf[b + c] = match lane(t * D + c) {
                Some(l) => Dual::variable(R::ZERO, l),
                None => Dual::constant(R::ZERO),
            };
        }
    }
    let span = start / D..(start + N).div_ceil(D).min(m);
    let mut n = first;
    while n < grid.points() {
        let (p, center) = grid.point(n);
        let reach = grid.shape.reach(p);
        for o in offsets {
            if reach.contains(*o) {
                let g = (center as isize * D as isize + at(gs, o)) as usize;
                let b = (box_.center as isize * D as isize + at(box_.strides, o)) as usize;
                for c in 0..D {
                    let d = &mut buf[b + c];
                    // SAFETY: g is a value of a ghosted point.
                    *d = Dual::new(unsafe { *local.add(g + c) }, *d.derivatives());
                }
            }
        }
        // SAFETY: the box holds every point of one stencil around its center.
        let x = unsafe { Patch::new(&*buf, box_.center, box_.strides, p, &grid.shape) };
        let f = fun.eval(&x);
        for t in span.clone() {
            // SAFETY: positions holds m entries per owned point.
            let pos = unsafe { *positions.add(n as usize * m + t) };
            if pos == NONE {
                continue;
            }
            let block = (pos & 1) as usize;
            let off = (pos >> 1) as usize;
            for (c, fc) in f.iter().enumerate() {
                // SAFETY: the point's rows are in the block's row offsets.
                let row = unsafe { *rows[block].add(n as usize * D + c) } as usize + off;
                for cc in 0..D {
                    if let Some(l) = lane(t * D + cc) {
                        // SAFETY: the entries of a stencil point follow `off` in each row; only
                        // this thread writes the rows of point n.
                        unsafe { *vals[block].add(row + cc) += fc.derivatives()[l] };
                    }
                }
            }
        }
        n += step;
    }
}

/// A box holding one stencil, as on the host: its number of points, point strides, and center.
#[doc(hidden)]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BoxShape {
    pub len: usize,
    pub strides: [usize; 3],
    pub center: usize,
}

/// Exports the device loops of a [`PointFunction`] as `extern "C"` symbols, for the crate that
/// `oxpetsc-build` generates: `oxp_<name>_residual`, `oxp_<name>_product` (on `Dual<f64, 1>`),
/// `oxp_<name>_jacobian` with boxes in scratch memory, `oxp_<name>_jacobian<B>` with boxes of B
/// points in local memory (B in [`LOCAL_BOXES`]), and the global `oxp_<name>_size`.
#[doc(hidden)]
#[macro_export]
macro_rules! export_point_function {
    ($f:ty, $d:literal, $name:ident) => {
        $crate::export_point_function_as!($f, $d, $name, f64, "");
        $crate::export_point_function_as!($f, $d, $name, f32, "_f32");
        const _: () = {
            #[unsafe(export_name = concat!("oxp_", stringify!($name), "_size"))]
            static SIZE: u64 = core::mem::size_of::<$f>() as u64;
        };
    };
}

/// One scalar type's symbols of [`export_point_function`]: `$r` is `f32` or `f64`, and `$sfx`
/// ends the names (`""` or `"_f32"`).
#[doc(hidden)]
#[macro_export]
macro_rules! export_point_function_as {
    ($f:ty, $d:literal, $name:ident, $r:ty, $sfx:literal) => {
        const _: () = {
            use $crate::device::{BoxShape, DeviceGrid};
            use $crate::{Dual, GlobalIndex, LocalIndex};

            /// # Safety
            ///
            /// As `oxpetsc_kernel::device::residual`.
            #[unsafe(export_name = concat!("oxp_", stringify!($name), "_residual", $sfx))]
            unsafe extern "C" fn residual(
                fun: *const $f,
                grid: *const DeviceGrid,
                local: *const $r,
                f: *mut $r,
                first: u64,
                step: u64,
            ) {
                // SAFETY: by the caller's contract.
                unsafe {
                    $crate::device::residual::<$f, $r, $d>(&*fun, &*grid, local, f, first, step)
                }
            }

            /// # Safety
            ///
            /// As `oxpetsc_kernel::device::residual`.
            #[unsafe(export_name = concat!("oxp_", stringify!($name), "_product", $sfx))]
            unsafe extern "C" fn product(
                fun: *const $f,
                grid: *const DeviceGrid,
                local: *const Dual<$r, 1>,
                f: *mut Dual<$r, 1>,
                first: u64,
                step: u64,
            ) {
                // SAFETY: by the caller's contract.
                unsafe {
                    $crate::device::residual::<$f, Dual<$r, 1>, $d>(
                        &*fun, &*grid, local, f, first, step,
                    )
                }
            }

            /// # Safety
            ///
            /// As `oxpetsc_kernel::device::jacobian`.
            #[allow(clippy::too_many_arguments)]
            #[unsafe(export_name = concat!("oxp_", stringify!($name), "_jacobian", $sfx))]
            unsafe extern "C" fn jacobian(
                fun: *const $f,
                grid: *const DeviceGrid,
                local: *const $r,
                offsets: *const [GlobalIndex; 3],
                m: u64,
                box_: *const BoxShape,
                positions: *const u32,
                drows: *const LocalIndex,
                orows: *const LocalIndex,
                dvals: *mut $r,
                ovals: *mut $r,
                start: u64,
                scratch: *mut Dual<$r, { $crate::device::LANES }>,
                first: u64,
                step: u64,
            ) {
                // SAFETY: by the caller's contract.
                unsafe {
                    $crate::device::jacobian::<$f, $r, $d, { $crate::device::LANES }>(
                        &*fun,
                        &*grid,
                        local,
                        offsets,
                        m as usize,
                        &*box_,
                        positions,
                        [drows, orows],
                        [dvals, ovals],
                        start as usize,
                        scratch,
                        first,
                        step,
                    )
                }
            }

            macro_rules! jacobian_local {
                ($b:literal) => {
                    const _: () = {
                        /// # Safety
                        ///
                        /// As `oxpetsc_kernel::device::jacobian_in`, for boxes of `$b` points.
                        #[allow(clippy::too_many_arguments)]
                        #[unsafe(export_name = concat!(
                            "oxp_", stringify!($name), "_jacobian", stringify!($b), $sfx
                        ))]
                        unsafe extern "C" fn jacobian(
                            fun: *const $f,
                            grid: *const DeviceGrid,
                            local: *const $r,
                            offsets: *const [GlobalIndex; 3],
                            m: u64,
                            box_: *const BoxShape,
                            positions: *const u32,
                            drows: *const LocalIndex,
                            orows: *const LocalIndex,
                            dvals: *mut $r,
                            ovals: *mut $r,
                            start: u64,
                            first: u64,
                            step: u64,
                        ) {
                            let mut buf =
                                [Dual::<$r, { $crate::device::LANES }>::default(); $b * $d];
                            // SAFETY: by the caller's contract, with a box of $b points.
                            unsafe {
                                $crate::device::jacobian_in::<$f, $r, $d, { $crate::device::LANES }>(
                                    &*fun,
                                    &*grid,
                                    local,
                                    offsets,
                                    m as usize,
                                    &*box_,
                                    positions,
                                    [drows, orows],
                                    [dvals, ovals],
                                    start as usize,
                                    &mut buf,
                                    first,
                                    step,
                                )
                            }
                        }
                    };
                };
            }
            jacobian_local!(3);
            jacobian_local!(5);
            jacobian_local!(9);
            jacobian_local!(25);
            jacobian_local!(27);
            jacobian_local!(125);

            /// # Safety
            ///
            /// As `oxpetsc_kernel::device::jacobian`, on nested dual numbers: the local vector and
            /// the values are `Dual<$r, 1>`, a value and its derivative along a tangent.
            #[allow(clippy::too_many_arguments)]
            #[unsafe(export_name = concat!("oxp_", stringify!($name), "_jacobian_dual", $sfx))]
            unsafe extern "C" fn jacobian_dual(
                fun: *const $f,
                grid: *const DeviceGrid,
                local: *const Dual<$r, 1>,
                offsets: *const [GlobalIndex; 3],
                m: u64,
                box_: *const BoxShape,
                positions: *const u32,
                drows: *const LocalIndex,
                orows: *const LocalIndex,
                dvals: *mut Dual<$r, 1>,
                ovals: *mut Dual<$r, 1>,
                start: u64,
                scratch: *mut Dual<Dual<$r, 1>, { $crate::device::LANES }>,
                first: u64,
                step: u64,
            ) {
                // SAFETY: by the caller's contract.
                unsafe {
                    $crate::device::jacobian::<$f, Dual<$r, 1>, $d, { $crate::device::LANES }>(
                        &*fun,
                        &*grid,
                        local,
                        offsets,
                        m as usize,
                        &*box_,
                        positions,
                        [drows, orows],
                        [dvals, ovals],
                        start as usize,
                        scratch,
                        first,
                        step,
                    )
                }
            }

            macro_rules! jacobian_dual_local {
                ($b:literal) => {
                    const _: () = {
                        /// # Safety
                        ///
                        /// As `jacobian_dual`, with boxes of `$b` points in local memory.
                        #[allow(clippy::too_many_arguments)]
                        #[unsafe(export_name = concat!(
                            "oxp_", stringify!($name), "_jacobian_dual", stringify!($b), $sfx
                        ))]
                        unsafe extern "C" fn jacobian(
                            fun: *const $f,
                            grid: *const DeviceGrid,
                            local: *const Dual<$r, 1>,
                            offsets: *const [GlobalIndex; 3],
                            m: u64,
                            box_: *const BoxShape,
                            positions: *const u32,
                            drows: *const LocalIndex,
                            orows: *const LocalIndex,
                            dvals: *mut Dual<$r, 1>,
                            ovals: *mut Dual<$r, 1>,
                            start: u64,
                            first: u64,
                            step: u64,
                        ) {
                            let mut buf = [Dual::<Dual<$r, 1>, { $crate::device::LANES }>::default();
                                $b * $d];
                            // SAFETY: by the caller's contract, with a box of $b points.
                            unsafe {
                                $crate::device::jacobian_in::<
                                    $f,
                                    Dual<$r, 1>,
                                    $d,
                                    { $crate::device::LANES },
                                >(
                                    &*fun,
                                    &*grid,
                                    local,
                                    offsets,
                                    m as usize,
                                    &*box_,
                                    positions,
                                    [drows, orows],
                                    [dvals, ovals],
                                    start as usize,
                                    &mut buf,
                                    first,
                                    step,
                                )
                            }
                        }
                    };
                };
            }
            jacobian_dual_local!(3);
            jacobian_dual_local!(5);
            jacobian_dual_local!(9);
            jacobian_dual_local!(25);
            jacobian_dual_local!(27);
            jacobian_dual_local!(125);
        };
    };
}

/// Exports the device loops of a [`Model`](crate::Model) at one time: as
/// [`export_point_function`] for [`OdeFn<M, f64>`](crate::OdeFn) (symbols `oxp_<name>_...`) and
/// `OdeFn<M, f32>` (`_f32`), with the global `oxp_<name>_size` that of `OdeFn<M, f64>`.
#[doc(hidden)]
#[macro_export]
macro_rules! export_ode_model {
    ($m:ty, $d:literal, $name:ident) => {
        $crate::export_param_second_as!($crate::OdeFn<$m, f64>, $d, $name, f64, "");
        $crate::export_param_second_as!($crate::OdeFn<$m, f32>, $d, $name, f32, "_f32");
        $crate::export_point_function_as!($crate::OdeFn<$m, f64>, $d, $name, f64, "");
        $crate::export_point_function_as!($crate::OdeFn<$m, f32>, $d, $name, f32, "_f32");
        const _: () = {
            #[unsafe(export_name = concat!("oxp_", stringify!($name), "_size"))]
            static SIZE: u64 = core::mem::size_of::<$crate::OdeFn<$m, f64>>() as u64;
        };
    };
}

/// [`export_point_function`] for [`CostFn<C>`](crate::CostFn) (symbols `oxp_<name>_...`, and
/// `_f32`), with the global `oxp_<name>_size`.
#[macro_export]
macro_rules! export_cost {
    ($c:ty, $d:literal, $name:ident) => {
        $crate::export_point_function!($crate::CostFn<$c>, $d, $name);
        $crate::export_param_second_as!($crate::CostFn<$c>, $d, $name, f64, "");
        $crate::export_param_second_as!($crate::CostFn<$c>, $d, $name, f32, "_f32");
    };
}

/// The symbol `oxp_<name>_param_second` (and `_f32`) of one scalar type for a [`SeededFn`].
#[doc(hidden)]
#[macro_export]
macro_rules! export_param_second_as {
    ($f:ty, $d:literal, $name:ident, $r:ty, $sfx:literal) => {
        const _: () = {
            use $crate::Dual;
            use $crate::device::DeviceGrid;

            /// # Safety
            ///
            /// As `oxpetsc_kernel::device::param_second`.
            #[unsafe(export_name = concat!("oxp_", stringify!($name), "_param_second", $sfx))]
            unsafe extern "C" fn param_second(
                fun: *const $f,
                grid: *const DeviceGrid,
                local: *const Dual<Dual<$r, 1>, 1>,
                out: *mut Dual<$r, 1>,
                seed: u64,
                first: u64,
                step: u64,
            ) {
                // SAFETY: by the caller's contract.
                unsafe {
                    $crate::device::param_second::<$f, $r, $d>(
                        &*fun, &*grid, local, out, seed, first, step,
                    )
                }
            }
        };
    };
}
