//! Functions given point by point on a grid.

use crate::{Boundary, Da, GridPoint, Region, Stencil};
use oxpetsc_core::{GlobalIndex, Result, Scalar, ensure, log};
use oxpetsc_vec::Vector;
use std::ops::Index;

/// A function given point by point on a [`Da`], such as a residual, written once for every
/// scalar type.
///
/// It computes `f` at one point from `x` at the point and its stencil neighbors (PETSc's
/// `DMDASNESSetFunctionLocal()`, one point at a time). Because each point is independent, the
/// library chooses the loop: [`Da::eval_points`] on the CPU, one thread per point on a GPU.
/// Because it is generic over the scalar, the same code gives the exact Jacobian with
/// [`AdJacobian`](crate::AdJacobian).
/// A part only available in `f64`, such as a library call, goes through
/// [`Scalar::with_derivatives`](oxpetsc_core::Scalar::with_derivatives) with its derivatives,
/// or the Jacobian comes from finite differences (`-snes_jacobian fd`).
///
/// # Examples
///
/// ```
/// use oxpetsc_core::{Comm, Result, Scalar};
/// use oxpetsc_dm::{DaBuilder, Patch, PointFunction};
///
/// // f = x^2 - (west + east) at interior points, x at the boundary.
/// struct F;
/// impl PointFunction<1> for F {
///     fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
///         let [u] = x[0];
///         if x.i() == 0 || x.i() == 4 {
///             [u]
///         } else {
///             [u * u - x[-1][0] - x[1][0]]
///         }
///     }
/// }
///
/// # fn main() -> Result<()> {
/// let da = DaBuilder::new_1d(&Comm::serial(), 5).build()?;
/// let mut x = da.global_vector::<f64>();
/// x.as_mut_slice().copy_from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0]);
/// let mut f = da.global_vector();
/// da.eval_points(&F, &x, &mut f, &mut da.local_vec())?;
/// assert_eq!(f.as_slice(), &[0.0, -1.0, 0.0, 3.0, 4.0]);
/// # Ok(())
/// # }
/// ```
pub trait PointFunction<const D: usize> {
    /// The `D` values of `f` at the point of `x`.
    fn eval<S: Scalar>(&self, x: &Patch<S, D>) -> [S; D];

    /// The floating-point operations of one evaluation, for `-log_view`.
    fn flops(&self) -> f64 {
        0.0
    }
}

/// The values at a grid point and its stencil neighbors, `D` per point.
///
/// `x[0]`, `x[(0, 0)]`, or `x[(0, 0, 0)]` is the point itself, and `x[(-1, 0)]` its west
/// neighbor. Offsets must lie in the stencil and, in a direction that is not periodic, inside the
/// grid. Reading other points panics, since their values may be missing.
#[derive(Clone, Copy, Debug)]
pub struct Patch<'a, T, const D: usize> {
    data: &'a [T],
    center: usize,
    strides: [usize; 3],
    point: [GlobalIndex; 3],
    sizes: [GlobalIndex; 3],
    reach: Reach,
    star: bool,
    dim: usize,
}

/// The offsets a patch may read in each direction, `lo[d]..=lo[d] + span[d]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reach {
    lo: [GlobalIndex; 3],
    span: [u64; 3],
}

impl Reach {
    /// Whether the reach contains `o` in its first `dim` directions.
    #[inline(always)]
    fn contains_in(&self, o: [GlobalIndex; 3], dim: usize) -> bool {
        (0..dim).all(|d| o[d].wrapping_sub(self.lo[d]) as u64 <= self.span[d])
    }

    #[inline(always)]
    pub(crate) fn contains(&self, o: [GlobalIndex; 3]) -> bool {
        self.contains_in(o, 3)
    }
}

impl<'a, T, const D: usize> Patch<'a, T, D> {
    /// The patch at point `p`, stored at `center` of `data` with the given point strides.
    #[inline(always)]
    pub(crate) fn new(
        data: &'a [T],
        center: usize,
        strides: [usize; 3],
        p: [GlobalIndex; 3],
        walk: &Walk,
    ) -> Self {
        Patch {
            data,
            center,
            strides,
            point: p,
            sizes: walk.sizes,
            reach: walk.reach(p),
            star: walk.star,
            dim: walk.dim,
        }
    }

    /// Moves the patch to point `p`, stored at `center`.
    #[inline(always)]
    pub(crate) fn move_to(&mut self, center: usize, p: [GlobalIndex; 3], walk: &Walk) {
        self.center = center;
        self.point = p;
        self.reach = walk.reach(p);
    }

    /// The x coordinate of the point.
    pub fn i(&self) -> GlobalIndex {
        self.point[0]
    }

    /// The y coordinate of the point, 0 on a 1-D grid.
    pub fn j(&self) -> GlobalIndex {
        self.point[1]
    }

    /// The z coordinate of the point, 0 on a 1-D or 2-D grid.
    pub fn k(&self) -> GlobalIndex {
        self.point[2]
    }

    /// The number of points of the grid in x. A function that takes the spacing from the patch
    /// works on every grid of a multigrid hierarchy.
    #[inline(always)]
    pub fn mx(&self) -> GlobalIndex {
        self.sizes[0]
    }

    /// The number of points in y, 1 on a 1-D grid.
    #[inline(always)]
    pub fn my(&self) -> GlobalIndex {
        self.sizes[1]
    }

    /// The number of points in z, 1 on a 1-D or 2-D grid.
    #[inline(always)]
    pub fn mz(&self) -> GlobalIndex {
        self.sizes[2]
    }

    /// The values at the point itself, on a grid of any dimension.
    #[inline(always)]
    pub fn center(&self) -> &[T; D] {
        let at = self.center * D;
        debug_assert!(at + D <= self.data.len());
        // SAFETY: the center is a point of the local vector or stencil box the patch was made on.
        unsafe { &*(self.data.as_ptr().add(at) as *const [T; D]) }
    }
}

impl<T, P: GridPoint, const D: usize> Index<P> for Patch<'_, T, D> {
    type Output = [T; D];

    /// The values at an offset from the point. Panics if the offset does not have the grid's
    /// dimension, lies outside the stencil, or lies outside the grid in a direction that is not
    /// periodic.
    #[inline(always)]
    fn index(&self, offset: P) -> &[T; D] {
        let o = offset.coords();
        // Unused coordinates are 0, so only the offset's own directions need checks.
        let axes = (0..P::DIM).filter(|&d| o[d] != 0).count();
        let inside = self.reach.contains_in(o, P::DIM) && (!self.star || axes <= 1);
        if P::DIM != self.dim || !inside {
            outside(&offset, &self.point[..self.dim]);
        }
        let mut at = self.center as isize + o[0] as isize;
        if P::DIM >= 2 {
            at += o[1] as isize * self.strides[1] as isize;
        }
        if P::DIM >= 3 {
            at += o[2] as isize * self.strides[2] as isize;
        }
        let at = at as usize * D;
        debug_assert!(at + D <= self.data.len());
        // SAFETY: patches are made only in this crate, over a local vector or a stencil box that
        // holds every offset of the stencil inside the grid, and the checks above enforce those.
        unsafe { &*(self.data.as_ptr().add(at) as *const [T; D]) }
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn outside(offset: &dyn std::fmt::Debug, point: &[GlobalIndex]) -> ! {
    panic!(
        "offset {offset:?} from point {point:?} is outside the stencil or the grid, or has \
         another dimension"
    )
}

/// A walk over the owned points of a grid, with what patches need.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Walk {
    pub(crate) owned: Region,
    pub(crate) ghosted: Region,
    sizes: [GlobalIndex; 3],
    periodic: [bool; 3],
    width: GlobalIndex,
    pub(crate) star: bool,
    pub(crate) dim: usize,
}

impl Walk {
    pub(crate) fn new(da: &Da) -> Self {
        let mut periodic = [false; 3];
        for (p, b) in periodic.iter_mut().zip(da.boundary()) {
            *p = *b == Boundary::Periodic;
        }
        Walk {
            owned: da.owned(),
            ghosted: da.ghosted(),
            sizes: [da.mx(), da.my(), da.mz()],
            periodic,
            width: da.stencil_width() as GlobalIndex,
            star: da.stencil() == Stencil::Star,
            dim: da.dim(),
        }
    }

    /// The offsets readable at point `p`: the stencil's box, cut at edges that are not periodic.
    #[inline(always)]
    pub(crate) fn reach(&self, p: [GlobalIndex; 3]) -> Reach {
        let mut reach = Reach {
            lo: [0; 3],
            span: [0; 3],
        };
        for (d, &x) in p.iter().enumerate().take(self.dim) {
            (reach.lo[d], reach.span[d]) = self.axis(d, x);
        }
        reach
    }

    /// The reach in direction `d` at coordinate `x`, as `(lo, span)`.
    #[inline(always)]
    fn axis(&self, d: usize, x: GlobalIndex) -> (GlobalIndex, u64) {
        let s = self.width;
        let (lo, hi) = if self.periodic[d] {
            (-s, s)
        } else {
            ((-s).max(-x), s.min(self.sizes[d] - 1 - x))
        };
        (lo, (hi - lo) as u64)
    }

    /// The point strides of a local vector.
    pub(crate) fn ghosted_strides(&self) -> [usize; 3] {
        let g = self.ghosted;
        [1, g.xm(), g.xm() * g.ym()]
    }

    /// Calls `visit(n, center, p)` for each owned point `p`, the `n`-th in a global vector and at
    /// point `center` of a local vector.
    #[inline(always)]
    pub(crate) fn for_each(&self, mut visit: impl FnMut(usize, usize, [GlobalIndex; 3])) {
        let (o, g) = (self.owned, self.ghosted);
        let mut n = 0;
        for k in o.zs..o.ze {
            for j in o.ys..o.ye {
                let row = g.offset((o.xs, j, k));
                for (at, i) in (o.xs..o.xe).enumerate() {
                    visit(n, row + at, [i, j, k]);
                    n += 1;
                }
            }
        }
    }
}

impl Da {
    /// Evaluates `f = F(x)` for a function given point by point: updates the ghost values of `x`
    /// in `local`, a vector from [`Da::local_vec`], and calls `fun` at each owned point.
    /// Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if a vector does not belong to the grid or `D` is not the number of
    ///   degrees of freedom.
    /// - `Unsupported` if the vectors are in a memory space without CPU kernels.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn eval_points<T: Scalar, F: PointFunction<D>, const D: usize>(
        &self,
        fun: &F,
        x: &Vector<T>,
        f: &mut Vector<T>,
        local: &mut [T],
    ) -> Result<()> {
        self.check_view::<D>(local.len(), self.ghosted())?;
        ensure!(
            f.layout().same(self.layout()),
            Incompatible,
            "the vector does not belong to this grid"
        );
        self.global_to_local(x, local)?;
        let out = f.cpu_mut()?;
        let walk = Walk::new(self);
        let strides = walk.ghosted_strides();
        let (o, g) = (walk.owned, walk.ghosted);
        let mut x = Patch::new(&*local, 0, strides, [0; 3], &walk);
        let mut out = out.chunks_exact_mut(D);
        // The reach in y and z changes once per row.
        for k in o.zs..o.ze {
            for j in o.ys..o.ye {
                let row = g.offset((o.xs, j, k));
                x.move_to(row, [o.xs, j, k], &walk);
                for (at, i) in (o.xs..o.xe).enumerate() {
                    x.center = row + at;
                    x.point[0] = i;
                    (x.reach.lo[0], x.reach.span[0]) = walk.axis(0, i);
                    let f = out.next().expect("one chunk per owned point");
                    f.copy_from_slice(&fun.eval(&x));
                }
            }
        }
        log::add_flops(fun.flops() * walk.owned.len() as f64);
        Ok(())
    }
}

impl Da {
    /// Calls `visit(n, x)` for each owned point, the `n`-th of a global vector, with its patch of
    /// `local`, a ghosted array from [`Da::local_vec`] whose ghost values are current.
    ///
    /// Unlike [`Da::eval_points`], the scalar type is fixed by the caller, so `visit` can pass
    /// values of that type, such as dual numbers seeded with parameters, to generic code.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `local` does not hold `D` values per ghosted point.
    #[track_caller]
    pub fn visit_points<S: Scalar, const D: usize>(
        &self,
        local: &[S],
        mut visit: impl FnMut(usize, &Patch<S, D>),
    ) -> Result<()> {
        self.check_view::<D>(local.len(), self.ghosted())?;
        let walk = Walk::new(self);
        let strides = walk.ghosted_strides();
        let mut x = Patch::new(local, 0, strides, [0; 3], &walk);
        walk.for_each(|n, center, p| {
            x.move_to(center, p, &walk);
            visit(n, &x);
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DaBuilder;
    use oxpetsc_core::Comm;

    // f = the sum of the neighbors' first values, read through every allowed offset.
    struct Sum;
    impl PointFunction<2> for Sum {
        fn eval<S: Scalar>(&self, x: &Patch<S, 2>) -> [S; 2] {
            let mut s = S::zero();
            for dj in -1..=1 {
                for di in -1..=1 {
                    let o = [x.i() + di, x.j() + dj];
                    if (di == 0 || dj == 0) && (0..5).contains(&o[0]) {
                        s += x[(di, dj)][0];
                    }
                }
            }
            [s, x[(0, 0)][1]]
        }
    }

    #[test]
    fn patches_read_the_stencil() -> Result<()> {
        // Periodic in y, so the reach wraps there and is cut in x.
        let da = DaBuilder::new_2d(&Comm::serial(), 5, 4)
            .dof(2)
            .boundary(&[Boundary::None, Boundary::Periodic])
            .build()?;
        let mut x = da.global_vector::<f64>();
        for (n, v) in x.as_mut_slice().chunks_mut(2).enumerate() {
            v.copy_from_slice(&[n as f64, -1.0]);
        }
        let mut f = da.global_vector();
        da.eval_points(&Sum, &x, &mut f, &mut da.local_vec())?;
        // Point (0, 0) is 0: its neighbors are (1, 0) = 1, (0, 1) = 5, and (0, 3) = 15.
        assert_eq!(&f.as_slice()[..2], &[21.0, -1.0]);
        // Point (4, 3) is 19: (3, 3) = 18, (4, 2) = 14, and (4, 0) = 4.
        assert_eq!(&f.as_slice()[38..], &[55.0, -1.0]);
        Ok(())
    }

    struct Corner;
    impl PointFunction<1> for Corner {
        fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
            x[(1, 1)]
        }
    }

    #[test]
    #[should_panic(expected = "outside the stencil")]
    fn star_patches_refuse_corners() {
        let da = DaBuilder::new_2d(&Comm::serial(), 3, 3).build().unwrap();
        let x = da.global_vector::<f64>();
        let mut f = da.global_vector();
        da.eval_points(&Corner, &x, &mut f, &mut da.local_vec())
            .unwrap();
    }
}
