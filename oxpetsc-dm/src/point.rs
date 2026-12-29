//! Functions given point by point on a grid.

use crate::{Boundary, Da, Region, Stencil};
use oxpetsc_core::{GlobalIndex, Result, Scalar, ensure, log};
use oxpetsc_kernel::GridShape;
pub use oxpetsc_kernel::{Patch, PointFunction};
use oxpetsc_vec::Vector;

/// A walk over the owned points of a grid, with what patches need.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Walk {
    pub(crate) owned: Region,
    pub(crate) ghosted: Region,
    pub(crate) shape: GridShape,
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
            shape: GridShape {
                sizes: [da.mx(), da.my(), da.mz()],
                periodic,
                star: da.stencil() == Stencil::Star,
                width: da.stencil_width() as GlobalIndex,
                dim: da.dim(),
            },
        }
    }

    /// The offsets readable at point `p`.
    #[inline(always)]
    pub(crate) fn reach(&self, p: [GlobalIndex; 3]) -> oxpetsc_kernel::Reach {
        self.shape.reach(p)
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
        let mut out = f.host_view_mut();
        let walk = Walk::new(self);
        let strides = walk.ghosted_strides();
        let (o, g) = (walk.owned, walk.ghosted);
        // SAFETY: the local vector holds every ghosted point, which includes the stencil of each
        // owned point inside the grid or across a periodic edge.
        let mut x = unsafe { Patch::new(&*local, 0, strides, [0; 3], &walk.shape) };
        let mut out = out.chunks_exact_mut(D);
        // The reach in y and z changes once per row.
        for k in o.zs..o.ze {
            for j in o.ys..o.ye {
                let row = g.offset((o.xs, j, k));
                // SAFETY: as above, at owned points.
                unsafe { x.move_to(row, [o.xs, j, k], &walk.shape) };
                for (at, i) in (o.xs..o.xe).enumerate() {
                    // SAFETY: as above.
                    unsafe { x.set_x(row + at, i, &walk.shape) };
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
        // SAFETY: as in `eval_points`.
        let mut x = unsafe { Patch::new(local, 0, strides, [0; 3], &walk.shape) };
        walk.for_each(|n, center, p| {
            // SAFETY: as above, at owned points.
            unsafe { x.move_to(center, p, &walk.shape) };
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
