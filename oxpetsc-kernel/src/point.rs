//! Functions given point by point on a structured grid, and the patches they read.

use crate::{GlobalIndex, Scalar};
use core::fmt::Debug;
use core::ops::Index;

/// A function given point by point on a structured grid (`oxpetsc_dm::Da`), such as a
/// residual, written once for every scalar type.
///
/// It computes `f` at one point from `x` at the point and its stencil neighbors (PETSc's
/// `DMDASNESSetFunctionLocal()`, one point at a time). Because each point is independent, the
/// library chooses the loop: `Da::eval_points` on the CPU, one thread per point on a GPU.
/// Because it is generic over the scalar, the same code gives the exact Jacobian with
/// `AdJacobian`. A part only available in `f64`, such as a library call, goes through
/// [`Scalar::with_derivatives`] with its derivatives, or the Jacobian comes from finite
/// differences (`-snes_jacobian fd`).
///
/// `#[inline(always)]` on `eval` lets the compiler fold the stencil checks and the call: on
/// ex19's residual it takes 14 percent off the evaluation.
///
/// # Examples
///
/// ```
/// use oxpetsc_kernel::{Patch, PointFunction, Scalar};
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
/// ```
pub trait PointFunction<const D: usize> {
    /// The `D` values of `f` at the point of `x`.
    fn eval<S: Scalar>(&self, x: &Patch<S, D>) -> [S; D];

    /// The floating-point operations of one evaluation, for `-log_view`.
    fn flops(&self) -> f64 {
        0.0
    }
}

/// A grid point: `i` in 1-D, `(i, j)` in 2-D, and `(i, j, k)` in 3-D.
pub trait GridPoint: Copy + Debug + sealed::Sealed {
    /// The number of coordinates.
    const DIM: usize;
    /// The coordinates, with 0 for the unused ones.
    fn coords(self) -> [GlobalIndex; 3];
}

mod sealed {
    use crate::GlobalIndex;
    pub trait Sealed {}
    impl Sealed for GlobalIndex {}
    impl Sealed for (GlobalIndex, GlobalIndex) {}
    impl Sealed for (GlobalIndex, GlobalIndex, GlobalIndex) {}
}

impl GridPoint for GlobalIndex {
    const DIM: usize = 1;
    #[inline(always)]
    fn coords(self) -> [GlobalIndex; 3] {
        [self, 0, 0]
    }
}

impl GridPoint for (GlobalIndex, GlobalIndex) {
    const DIM: usize = 2;
    #[inline(always)]
    fn coords(self) -> [GlobalIndex; 3] {
        [self.0, self.1, 0]
    }
}

impl GridPoint for (GlobalIndex, GlobalIndex, GlobalIndex) {
    const DIM: usize = 3;
    #[inline(always)]
    fn coords(self) -> [GlobalIndex; 3] {
        [self.0, self.1, self.2]
    }
}

/// What patches need to know of a grid: its size, periodic directions, and stencil.
#[doc(hidden)]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GridShape {
    pub sizes: [GlobalIndex; 3],
    pub periodic: [bool; 3],
    pub star: bool,
    pub width: GlobalIndex,
    pub dim: usize,
}

impl GridShape {
    /// The offsets readable at point `p`: the stencil's box, cut at edges that are not periodic.
    #[inline(always)]
    pub fn reach(&self, p: [GlobalIndex; 3]) -> Reach {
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
    pub fn axis(&self, d: usize, x: GlobalIndex) -> (GlobalIndex, u64) {
        let s = self.width;
        let (lo, hi) = if self.periodic[d] {
            (-s, s)
        } else {
            ((-s).max(-x), s.min(self.sizes[d] - 1 - x))
        };
        (lo, (hi - lo) as u64)
    }
}

/// The offsets a patch may read in each direction, `lo[d]..=lo[d] + span[d]`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Reach {
    pub lo: [GlobalIndex; 3],
    pub span: [u64; 3],
}

impl Reach {
    /// Whether the reach contains `o` in its first `dim` directions.
    #[inline(always)]
    fn contains_in(&self, o: [GlobalIndex; 3], dim: usize) -> bool {
        // A zero offset is always inside, and known zeros let the compiler drop their checks.
        (0..dim).all(|d| o[d] == 0 || o[d].wrapping_sub(self.lo[d]) as u64 <= self.span[d])
    }

    /// Whether the reach contains `o`.
    #[inline(always)]
    pub fn contains(&self, o: [GlobalIndex; 3]) -> bool {
        self.contains_in(o, 3)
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

impl<'a, T, const D: usize> Patch<'a, T, D> {
    /// The patch at point `p`, stored at point `center` of `data` with the given point strides.
    ///
    /// # Safety
    ///
    /// `data` must hold `D` values for every point of the stencil around `center` that lies
    /// inside the grid or across a periodic edge, at the given strides; so must every center
    /// that `move_to` and `set_x` give later.
    #[doc(hidden)]
    #[inline(always)]
    pub unsafe fn new(
        data: &'a [T],
        center: usize,
        strides: [usize; 3],
        p: [GlobalIndex; 3],
        shape: &GridShape,
    ) -> Self {
        Patch {
            data,
            center,
            strides,
            point: p,
            sizes: shape.sizes,
            reach: shape.reach(p),
            star: shape.star,
            dim: shape.dim,
        }
    }

    /// Moves the patch to point `p`, stored at `center`.
    ///
    /// # Safety
    ///
    /// As [`Patch::new`].
    #[doc(hidden)]
    #[inline(always)]
    pub unsafe fn move_to(&mut self, center: usize, p: [GlobalIndex; 3], shape: &GridShape) {
        self.center = center;
        self.point = p;
        self.reach = shape.reach(p);
    }

    /// Moves the patch along x to coordinate `i`, stored at `center`.
    ///
    /// # Safety
    ///
    /// As [`Patch::new`].
    #[doc(hidden)]
    #[inline(always)]
    pub unsafe fn set_x(&mut self, center: usize, i: GlobalIndex, shape: &GridShape) {
        self.center = center;
        self.point[0] = i;
        (self.reach.lo[0], self.reach.span[0]) = shape.axis(0, i);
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
        // SAFETY: the center is a point of the data the patch was made on (`Patch::new`).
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
        // SAFETY: the data holds every offset of the stencil inside the grid (`Patch::new`), and
        // the checks above enforce those.
        unsafe { &*(self.data.as_ptr().add(at) as *const [T; D]) }
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn outside(offset: &dyn Debug, point: &[GlobalIndex]) -> ! {
    #[cfg(not(target_arch = "nvptx64"))]
    panic!(
        "offset {offset:?} from point {point:?} is outside the stencil or the grid, or has \
         another dimension"
    );
    #[cfg(target_arch = "nvptx64")]
    {
        let _ = (offset, point);
        panic!()
    }
}
