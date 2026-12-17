//! Jacobians by forward-mode automatic differentiation, one grid point at a time.

use crate::point::Walk;
use crate::{Da, Patch, PointFunction, Stencil};
use oxpetsc_core::{Dual, GlobalIndex, RealScalar, Result, ensure, log_event};
use oxpetsc_mat::{Csr, CsrMat};
use oxpetsc_vec::Vector;

/// The most inputs differentiated in one evaluation. More lanes than inputs cost time.
const MAX_LANES: usize = 20;

/// No matrix entries for this offset.
const NONE: u32 = u32::MAX;

/// Computes exact sparse Jacobians of a [`PointFunction`] by automatic differentiation.
///
/// At each owned point, the function runs on [`Dual`] numbers whose derivative directions are
/// the values of the point's stencil, so one evaluation gives the point's rows of the Jacobian.
/// Stencils with more than 20 values take several evaluations. No coloring is needed, and,
/// unlike [`FdColoring`](oxpetsc_mat::FdColoring), the entries have no truncation error.
///
/// # Examples
///
/// ```
/// use oxpetsc_core::{Comm, Result, Scalar};
/// use oxpetsc_dm::{AdJacobian, DaBuilder, Patch, PointFunction};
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
/// let mut j = da.create_matrix()?;
/// AdJacobian::new(&da).compute(&F, &x, &mut j)?;
/// assert_eq!(j.row(2), vec![(1, -1.0), (2, 4.0), (3, -1.0)]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct AdJacobian<T: RealScalar> {
    da: Da,
    walk: Walk,
    // The stencil offsets, x fastest.
    offsets: Vec<[GlobalIndex; 3]>,
    // A box holding one stencil: its point strides and the point at its center.
    box_strides: [usize; 3],
    box_center: usize,
    // x on the ghosted points.
    local: Vec<T>,
    // For each owned point and offset: (column in the point's rows << 1) | block, or NONE.
    positions: Vec<u32>,
    // The matrix that `positions` belongs to.
    pattern: Option<u64>,
    work: Work<T>,
}

/// The stencil offsets, the box, and the positions, for the device passes.
#[cfg(feature = "cuda")]
type DeviceParts<'a> = (
    &'a [[GlobalIndex; 3]],
    oxpetsc_kernel::device::BoxShape,
    &'a [u32],
);

/// The stencil box in dual numbers, with as many lanes as inputs fit in one evaluation, rounded
/// up to a multiple of 4.
#[derive(Debug)]
enum Work<T> {
    L4(Vec<Dual<T, 4>>),
    L8(Vec<Dual<T, 8>>),
    L12(Vec<Dual<T, 12>>),
    L16(Vec<Dual<T, 16>>),
    L20(Vec<Dual<T, 20>>),
}

impl<T: RealScalar> AdJacobian<T> {
    /// Prepares to differentiate functions on `da`.
    pub fn new(da: &Da) -> Self {
        let s = da.stencil_width() as GlobalIndex;
        let reach = |d: usize| if d < da.dim() { -s..=s } else { 0..=0 };
        let mut offsets = Vec::new();
        for dk in reach(2) {
            for dj in reach(1) {
                for di in reach(0) {
                    let axes = [di, dj, dk].iter().filter(|&&d| d != 0).count();
                    if da.stencil() == Stencil::Box || axes <= 1 {
                        offsets.push([di, dj, dk]);
                    }
                }
            }
        }
        let w = 2 * da.stencil_width() + 1;
        let box_strides = [1, w, w * w];
        let box_center = (0..da.dim()).map(|d| box_strides[d] * (w / 2)).sum();
        let nbox = w.pow(da.dim() as u32) * da.dof();
        let inputs = offsets.len() * da.dof();
        let passes = inputs.div_ceil(MAX_LANES).max(1);
        let work = match inputs.div_ceil(passes).next_multiple_of(4) {
            0..=4 => Work::L4(vec![Dual::default(); nbox]),
            5..=8 => Work::L8(vec![Dual::default(); nbox]),
            9..=12 => Work::L12(vec![Dual::default(); nbox]),
            13..=16 => Work::L16(vec![Dual::default(); nbox]),
            _ => Work::L20(vec![Dual::default(); nbox]),
        };
        AdJacobian {
            da: da.clone(),
            walk: Walk::new(da),
            offsets,
            box_strides,
            box_center,
            local: da.local_vec(),
            positions: Vec::new(),
            pattern: None,
            work,
        }
    }

    /// The grid.
    pub fn da(&self) -> &Da {
        &self.da
    }

    /// The number of evaluations of the function per point and Jacobian.
    pub fn evaluations(&self) -> usize {
        let lanes = match self.work {
            Work::L4(..) => 4,
            Work::L8(..) => 8,
            Work::L12(..) => 12,
            Work::L16(..) => 16,
            Work::L20(..) => 20,
        };
        (self.offsets.len() * self.da.dof()).div_ceil(lanes)
    }

    /// Fills `mat` with the Jacobian of `fun` at `x`. Collective.
    ///
    /// `mat` needs the pattern of [`Da::create_matrix`], or that pattern without some stencil
    /// points, whose entries are then dropped.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `x` or `mat` does not belong to the grid, `mat` has another pattern,
    ///   or `D` is not the number of degrees of freedom.
    /// - `Unsupported` if `x` is in a memory space without CPU kernels.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn compute<F: PointFunction<D>, const D: usize>(
        &mut self,
        fun: &F,
        x: &Vector<T>,
        mat: &mut CsrMat<T>,
    ) -> Result<()> {
        let da = &self.da;
        ensure!(
            D == da.dof(),
            Incompatible,
            "a function with {D} values per point on a grid with {} degrees of freedom",
            da.dof()
        );
        ensure!(
            mat.rows().same(da.layout()) && mat.cols().same(da.layout()),
            Incompatible,
            "the matrix does not belong to this grid"
        );
        let _e = log_event!("MatADPointApply");
        da.global_to_local(x, &mut self.local)?;
        if self.pattern != Some(mat.id()) {
            self.find_positions::<D>(mat)?;
            self.pattern = Some(mat.id());
        }
        let pass = Pass {
            walk: &self.walk,
            offsets: &self.offsets,
            box_strides: self.box_strides,
            box_center: self.box_center,
            local: &self.local,
            positions: &self.positions,
        };
        let (diag, offd) = mat.blocks_mut();
        match &mut self.work {
            Work::L4(b) => pass.run(fun, b, diag, offd),
            Work::L8(b) => pass.run(fun, b, diag, offd),
            Work::L12(b) => pass.run(fun, b, diag, offd),
            Work::L16(b) => pass.run(fun, b, diag, offd),
            Work::L20(b) => pass.run(fun, b, diag, offd),
        }
        Ok(())
    }

    /// What the device passes need for `mat`: the stencil offsets, the box, and the positions of
    /// each owned point's stencil in its rows.
    #[cfg(feature = "cuda")]
    pub(crate) fn device_parts<const D: usize>(
        &mut self,
        mat: &CsrMat<T>,
    ) -> Result<DeviceParts<'_>> {
        if self.pattern != Some(mat.id()) {
            self.find_positions::<D>(mat)?;
            self.pattern = Some(mat.id());
        }
        let w = 2 * self.da.stencil_width() + 1;
        let shape = oxpetsc_kernel::device::BoxShape {
            len: w.pow(self.da.dim() as u32),
            strides: self.box_strides,
            center: self.box_center,
        };
        Ok((&self.offsets, shape, &self.positions))
    }

    /// Finds where the columns of each stencil point start in the rows of each owned point. All
    /// rows of a point hold the `D` columns of a stencil point at the same place.
    fn find_positions<const D: usize>(&mut self, mat: &CsrMat<T>) -> Result<()> {
        let (da, walk) = (&self.da, self.walk);
        let blocks = [mat.diag_block(), mat.offd_block()];
        let garray = mat.garray();
        let mut positions = Vec::with_capacity(walk.owned.len() * self.offsets.len());
        let mut pattern_ok = true;
        walk.for_each(|n, _, p| {
            let reach = walk.reach(p);
            for o in &self.offsets {
                positions.push(NONE);
                if !reach.contains(*o) {
                    continue;
                }
                let q = da.wrap([0, 1, 2].map(|d| p[d] + o[d]));
                let (block, col) = if walk.owned.contains((q[0], q[1], q[2])) {
                    (0, walk.owned.offset((q[0], q[1], q[2])) * D)
                } else {
                    match garray.binary_search(&da.index_of(q, 0)) {
                        Ok(c) => (1, c),
                        Err(_) => continue,
                    }
                };
                let (ptr, cols) = (blocks[block].rowptr(), blocks[block].col_indices());
                let row = &cols[ptr[n * D]..ptr[n * D + 1]];
                let Some(off) = row.iter().position(|&c| c as usize == col) else {
                    continue;
                };
                let complete = (0..D).all(|c| {
                    let (start, end) = (ptr[n * D + c] + off, ptr[n * D + c + 1]);
                    end >= start + D && (0..D).all(|cc| cols[start + cc] as usize == col + cc)
                });
                pattern_ok &= complete;
                *positions.last_mut().expect("pushed above") = ((off as u32) << 1) | block as u32;
            }
        });
        ensure!(
            pattern_ok,
            Incompatible,
            "the matrix does not have the pattern of Da::create_matrix"
        );
        self.positions = positions;
        Ok(())
    }
}

/// What the evaluations need besides the dual numbers.
struct Pass<'b, T> {
    walk: &'b Walk,
    offsets: &'b [[GlobalIndex; 3]],
    box_strides: [usize; 3],
    box_center: usize,
    local: &'b [T],
    positions: &'b [u32],
}

impl<T: RealScalar> Pass<'_, T> {
    /// For each group of `N` inputs, evaluates the function on duals at each owned point and
    /// adds the derivatives to the point's rows.
    fn run<F: PointFunction<D>, const D: usize, const N: usize>(
        &self,
        fun: &F,
        buf: &mut [Dual<T, N>],
        diag: &mut Csr<T>,
        offd: &mut Csr<T>,
    ) {
        let (dptr, _, dvals) = diag.pattern_values_mut();
        let (optr, _, ovals) = offd.pattern_values_mut();
        // Offsets that wrap onto one point add to the same entry, so entries start at zero.
        dvals.fill(T::ZERO);
        ovals.fill(T::ZERO);
        let walk = self.walk;
        let at = |s: [usize; 3], o: &[GlobalIndex; 3]| {
            (o[0] as isize + o[1] as isize * s[1] as isize + o[2] as isize * s[2] as isize)
                * D as isize
        };
        let gs = walk.ghosted_strides();
        let ghost: Vec<isize> = self.offsets.iter().map(|o| at(gs, o)).collect();
        let boxed: Vec<usize> = self
            .offsets
            .iter()
            .map(|o| (self.box_center as isize * D as isize + at(self.box_strides, o)) as usize)
            .collect();
        let m = self.offsets.len();
        let lane = |k: usize, start: usize| k.checked_sub(start).filter(|&l| l < N);
        for start in (0..m * D).step_by(N) {
            // Input k = t D + c is the value c at offset t. Its derivatives stay for the pass.
            for (t, &b) in boxed.iter().enumerate() {
                for c in 0..D {
                    buf[b + c] = match lane(t * D + c, start) {
                        Some(l) => Dual::variable(T::ZERO, l),
                        None => Dual::constant(T::ZERO),
                    };
                }
            }
            let offsets = start / D..(start + N).div_ceil(D).min(m);
            walk.for_each(|n, center, p| {
                let reach = walk.reach(p);
                for (t, o) in self.offsets.iter().enumerate() {
                    if reach.contains(*o) {
                        let g = (center as isize * D as isize + ghost[t]) as usize;
                        for c in 0..D {
                            let d = &mut buf[boxed[t] + c];
                            *d = Dual::new(self.local[g + c], *d.derivatives());
                        }
                    }
                }
                // SAFETY: the box holds every point of one stencil around its center.
                let x =
                    unsafe { Patch::new(&*buf, self.box_center, self.box_strides, p, &walk.shape) };
                let f = fun.eval(&x);
                let positions = &self.positions[n * m..(n + 1) * m];
                for t in offsets.clone() {
                    let pos = positions[t];
                    if pos == NONE {
                        continue;
                    }
                    let (vals, ptr) = if pos & 1 == 0 {
                        (&mut *dvals, dptr)
                    } else {
                        (&mut *ovals, optr)
                    };
                    let off = (pos >> 1) as usize;
                    for (c, fc) in f.iter().enumerate() {
                        let row = ptr[n * D + c] + off;
                        for cc in 0..D {
                            if let Some(l) = lane(t * D + cc, start) {
                                vals[row + cc] += fc.derivatives()[l];
                            }
                        }
                    }
                }
            });
        }
    }
}

/// Computes exact Jacobian-vector products `y = J(x) a` of a [`PointFunction`] by automatic
/// differentiation, for matrix-free Newton methods (`-snes_jacobian ad_product` with [`GridResidual`](crate::GridResidual)).
///
/// The function runs once on [`Dual`] numbers with value `x` and derivative `a`, so a product
/// costs about two function evaluations and one ghost update. Unlike differences of the
/// function, the product needs no step and has no truncation error.
///
/// # Examples
///
/// ```
/// use oxpetsc_core::{Comm, Result, Scalar};
/// use oxpetsc_dm::{AdProduct, DaBuilder, Patch, PointFunction};
///
/// // f = x^2 + east, so J a = 2 x a + a_east.
/// struct F;
/// impl PointFunction<1> for F {
///     fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
///         let [u] = x[0];
///         if x.i() == 2 { [u * u] } else { [u * u + x[1][0]] }
///     }
/// }
///
/// # fn main() -> Result<()> {
/// let da = DaBuilder::new_1d(&Comm::serial(), 3).build()?;
/// let mut x = da.global_vector::<f64>();
/// x.as_mut_slice().copy_from_slice(&[1.0, 2.0, 3.0]);
/// let mut a = da.global_vector();
/// a.as_mut_slice().copy_from_slice(&[1.0, 0.0, 1.0]);
/// let mut y = da.global_vector();
/// AdProduct::new(&da).apply(&F, &x, &a, &mut y)?;
/// assert_eq!(y.as_slice(), &[2.0, 1.0, 6.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct AdProduct<T: RealScalar> {
    da: Da,
    xa: Vector<Dual<T, 1>>,
    f: Vector<Dual<T, 1>>,
    local: Vec<Dual<T, 1>>,
}

impl<T: RealScalar> AdProduct<T> {
    /// Prepares products of functions on `da`.
    pub fn new(da: &Da) -> Self {
        AdProduct {
            da: da.clone(),
            xa: da.global_vector(),
            f: da.global_vector(),
            local: da.local_vec(),
        }
    }

    /// Sets `y = J(x) a` for the Jacobian `J` of `fun`. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if a vector does not belong to the grid or `D` is not the number of
    ///   degrees of freedom.
    /// - `Unsupported` if the vectors are in a memory space without CPU kernels.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn apply<F: PointFunction<D>, const D: usize>(
        &mut self,
        fun: &F,
        x: &Vector<T>,
        a: &Vector<T>,
        y: &mut Vector<T>,
    ) -> Result<()> {
        let layout = self.da.layout();
        ensure!(
            [x, a, &*y].iter().all(|v| v.layout().same(layout)),
            Incompatible,
            "the vectors do not belong to this grid"
        );
        let _e = log_event!("MatMultAD");
        for ((d, &v), &w) in self.xa.cpu_mut()?.iter_mut().zip(x.cpu()?).zip(a.cpu()?) {
            *d = Dual::new(v, [w]);
        }
        self.da
            .eval_points(fun, &self.xa, &mut self.f, &mut self.local)?;
        for (v, d) in y.cpu_mut()?.iter_mut().zip(self.f.cpu()?) {
            *v = d.derivatives()[0];
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Boundary, DaBuilder};
    use oxpetsc_core::{Comm, Scalar};

    // A nonlinear function that couples both components of every point in the stencil.
    struct Coupled {
        stencil: Stencil,
        width: GlobalIndex,
        m: [GlobalIndex; 2],
        periodic: bool,
    }

    impl PointFunction<2> for Coupled {
        fn eval<S: Scalar>(&self, x: &Patch<S, 2>) -> [S; 2] {
            let s = self.width;
            let [u0, u1] = x[(0, 0)];
            let (mut f0, mut f1) = (u0 * u1, u1.exp());
            for dj in -s..=s {
                for di in -s..=s {
                    let q = [x.i() + di, x.j() + dj];
                    let inside = self.periodic || (0..2).all(|d| (0..self.m[d]).contains(&q[d]));
                    let star = di == 0 || dj == 0;
                    if (di, dj) == (0, 0) || !inside || (self.stencil == Stencil::Star && !star) {
                        continue;
                    }
                    let [n0, n1] = x[(di, dj)];
                    let w = S::from_f64(2.5 + 0.3 * di as f64 + 0.2 * dj as f64);
                    f0 += w * n0 * u1;
                    f1 -= n1 * n0 / w;
                }
            }
            [f0, f1]
        }
    }

    #[test]
    fn jacobian_equals_column_by_column() -> Result<()> {
        // The last grid is periodic and 2 wide in x, so offsets -1 and 1 reach the same point.
        let cases = [
            (Stencil::Box, 1, [9, 7], false, 1),
            (Stencil::Star, 2, [9, 7], false, 1),
            (Stencil::Box, 2, [9, 7], false, 3),
            (Stencil::Box, 1, [2, 5], true, 1),
        ];
        for (stencil, width, m, periodic, evaluations) in cases {
            let boundary = if periodic {
                Boundary::Periodic
            } else {
                Boundary::None
            };
            let da = DaBuilder::new_2d(&Comm::serial(), m[0], m[1])
                .dof(2)
                .stencil(stencil)
                .stencil_width(width)
                .boundary(&[boundary, boundary])
                .build()?;
            let fun = Coupled {
                stencil,
                width: width as GlobalIndex,
                m,
                periodic,
            };
            let mut x = da.global_vector::<f64>();
            for (k, v) in x.as_mut_slice().iter_mut().enumerate() {
                *v = 0.05 * (k % 11) as f64 - 0.2;
            }
            let mut ad = AdJacobian::new(&da);
            // 18 inputs in one evaluation of 20 lanes, 50 in three of 20.
            assert_eq!(ad.evaluations(), evaluations);
            let mut j = da.create_matrix()?;
            ad.compute(&fun, &x, &mut j)?;

            // The product equals the matrix times a vector.
            let mut a = da.global_vector::<f64>();
            for (k, v) in a.as_mut_slice().iter_mut().enumerate() {
                *v = 1.0 - 0.3 * (k % 7) as f64;
            }
            let (mut ya, mut yj) = (da.global_vector(), da.global_vector());
            AdProduct::new(&da).apply(&fun, &x, &a, &mut ya)?;
            j.mult(&a, &mut yj)?;
            for (p, q) in ya.as_slice().iter().zip(yj.as_slice()) {
                assert!((p - q).abs() < 1e-13 * (1.0 + q.abs()), "{p} {q}");
            }

            // On one process the local and global orderings agree, so column g is unknown g.
            let n = x.as_slice().len();
            let mut xd = da.global_vector::<Dual<f64, 1>>();
            let mut f = da.global_vector::<Dual<f64, 1>>();
            let mut local = da.local_vec();
            for g in 0..n {
                for (k, (d, &v)) in xd.as_mut_slice().iter_mut().zip(x.as_slice()).enumerate() {
                    *d = Dual::new(v, [if k == g { 1.0 } else { 0.0 }]);
                }
                da.eval_points(&fun, &xd, &mut f, &mut local)?;
                for (r, fr) in f.as_slice().iter().enumerate() {
                    let entry = j.row(r).into_iter().find(|&(c, _)| c as usize == g);
                    let d = fr.derivatives()[0];
                    let case = format!("{stencil:?} {width} {m:?}: ({r}, {g})");
                    match entry {
                        Some((_, v)) => assert!((v - d).abs() < 1e-14, "{case}: {v} {d}"),
                        None => assert_eq!(d, 0.0, "{case}"),
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn other_patterns_are_refused() -> Result<()> {
        let da = DaBuilder::new_1d(&Comm::serial(), 4).dof(2).build()?;
        let mut builder = oxpetsc_mat::MatBuilder::square(da.layout());
        // Row 0 couples to both values of point 1, row 1 to one of them.
        for (r, c) in [(0, 0), (0, 2), (0, 3), (1, 1), (1, 2)] {
            builder.insert(r, c, 0.0)?;
        }
        let mut j = builder.assemble()?;
        let x = da.global_vector::<f64>();
        struct Id;
        impl PointFunction<2> for Id {
            fn eval<S: Scalar>(&self, x: &Patch<S, 2>) -> [S; 2] {
                x[0]
            }
        }
        let e = AdJacobian::new(&da).compute(&Id, &x, &mut j).unwrap_err();
        assert_eq!(e.kind(), oxpetsc_core::ErrorKind::Incompatible);
        Ok(())
    }
}
