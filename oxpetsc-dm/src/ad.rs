//! Jacobians by forward-mode automatic differentiation with the grid's coloring.

use crate::{Da, LocalFunction};
use oxpetsc_core::{Dual, RealScalar, Result, ensure, log_event};
use oxpetsc_mat::{Csr, CsrMat};
use oxpetsc_vec::Vector;

/// The most colors differentiated in one evaluation. More lanes than colors cost time, and
/// passes cost about one function evaluation each.
const MAX_LANES: usize = 20;

/// Computes exact sparse Jacobians of a [`LocalFunction`] by automatic differentiation.
///
/// The function runs on [`Dual`] numbers whose derivative directions are colors of
/// [`Da::coloring`]: each unknown of color `k` gets derivative one in direction `k`. Columns of
/// one color share no row, so the derivative of `f_i` in direction `k` is the entry of row `i` in
/// the column of color `k`. One evaluation covers up to 20 colors. Unlike
/// [`FdColoring`](oxpetsc_mat::FdColoring), the entries have no truncation error and need no step.
/// The work arrays hold one more value per local unknown than the colors of one evaluation.
///
/// # Examples
///
/// ```
/// use oxpetsc_core::{Comm, Result, Scalar};
/// use oxpetsc_dm::{AdJacobian, DaBuilder, GhostedView, LocalFunction, OwnedViewMut};
///
/// // f = x^2 - (west + east) at interior points, x at the boundary.
/// struct F;
/// impl LocalFunction<1> for F {
///     fn eval<S: Scalar>(&self, x: &GhostedView<S, 1>, f: &mut OwnedViewMut<S, 1>) -> Result<()> {
///         let r = f.region();
///         for i in r.xs..r.xe {
///             let [u] = x[i];
///             f[i] = if i == 0 || i == 4 {
///                 [u]
///             } else {
///                 [u * u - x[i - 1][0] - x[i + 1][0]]
///             };
///         }
///         Ok(())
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
pub struct AdJacobian<'a, T: RealScalar> {
    da: &'a Da,
    ncolors: usize,
    // The colors of the ghosted and of the owned unknowns.
    local_colors: Vec<u32>,
    owned_colors: Vec<u32>,
    // x on the ghosted points.
    local: Vec<T>,
    work: Work<T>,
}

/// Dual numbers for x on the ghosted points and f on the owned points, with as many lanes as
/// colors fit in one evaluation, rounded up to a multiple of 4.
#[derive(Debug)]
enum Work<T> {
    L4(Vec<Dual<T, 4>>, Vec<Dual<T, 4>>),
    L8(Vec<Dual<T, 8>>, Vec<Dual<T, 8>>),
    L12(Vec<Dual<T, 12>>, Vec<Dual<T, 12>>),
    L16(Vec<Dual<T, 16>>, Vec<Dual<T, 16>>),
    L20(Vec<Dual<T, 20>>, Vec<Dual<T, 20>>),
}

/// What one evaluation needs besides the dual arrays.
struct Pass<'b, T, F> {
    da: &'b Da,
    fun: &'b F,
    ncolors: usize,
    local: &'b [T],
    local_colors: &'b [u32],
    owned_colors: &'b [u32],
    ghost_colors: &'b [u32],
}

impl<'a, T: RealScalar> AdJacobian<'a, T> {
    /// Prepares to differentiate functions on `da`.
    pub fn new(da: &'a Da) -> Self {
        let mut local_colors = Vec::with_capacity(da.ghosted().len() * da.dof());
        for p in da.ghosted_points() {
            local_colors.extend((0..da.dof()).map(|c| da.color(p, c)));
        }
        let ncolors = da.ncolors();
        let (nx, nf) = (local_colors.len(), da.owned().len() * da.dof());
        let passes = ncolors.div_ceil(MAX_LANES).max(1);
        let work = match ncolors.div_ceil(passes).next_multiple_of(4) {
            0..=4 => Work::L4(vec![Dual::default(); nx], vec![Dual::default(); nf]),
            5..=8 => Work::L8(vec![Dual::default(); nx], vec![Dual::default(); nf]),
            9..=12 => Work::L12(vec![Dual::default(); nx], vec![Dual::default(); nf]),
            13..=16 => Work::L16(vec![Dual::default(); nx], vec![Dual::default(); nf]),
            _ => Work::L20(vec![Dual::default(); nx], vec![Dual::default(); nf]),
        };
        AdJacobian {
            da,
            ncolors,
            owned_colors: da.coloring(),
            local: da.local_vec(),
            local_colors,
            work,
        }
    }

    /// The number of evaluations of the function per Jacobian.
    pub fn evaluations(&self) -> usize {
        let lanes = match self.work {
            Work::L4(..) => 4,
            Work::L8(..) => 8,
            Work::L12(..) => 12,
            Work::L16(..) => 16,
            Work::L20(..) => 20,
        };
        self.ncolors.div_ceil(lanes)
    }

    /// Fills `mat` with the Jacobian of `fun` at `x`. Collective.
    ///
    /// `mat` needs the pattern of [`Da::create_matrix`] or a pattern with the same coloring.
    /// Entries outside the pattern are dropped.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `x` or `mat` does not belong to the grid, or `D` is not the number of
    ///   degrees of freedom.
    /// - Errors that `fun` returns.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn compute<F: LocalFunction<D>, const D: usize>(
        &mut self,
        fun: &F,
        x: &Vector<T>,
        mat: &mut CsrMat<T>,
    ) -> Result<()> {
        let da = self.da;
        ensure!(
            mat.rows().same(da.layout()) && mat.cols().same(da.layout()),
            Incompatible,
            "the matrix does not belong to this grid"
        );
        let _e = log_event!("MatADColorApply");
        da.global_to_local(x, &mut self.local)?;
        let ghost_colors: Vec<u32> = mat
            .garray()
            .iter()
            .map(|&g| {
                let (p, c) = da.point_of(g);
                da.color(p, c)
            })
            .collect();
        let pass = Pass {
            da,
            fun,
            ncolors: self.ncolors,
            local: &self.local,
            local_colors: &self.local_colors,
            owned_colors: &self.owned_colors,
            ghost_colors: &ghost_colors,
        };
        let (diag, offd) = mat.blocks_mut();
        match &mut self.work {
            Work::L4(xd, fd) => pass.run(xd, fd, diag, offd),
            Work::L8(xd, fd) => pass.run(xd, fd, diag, offd),
            Work::L12(xd, fd) => pass.run(xd, fd, diag, offd),
            Work::L16(xd, fd) => pass.run(xd, fd, diag, offd),
            Work::L20(xd, fd) => pass.run(xd, fd, diag, offd),
        }
    }
}

impl<T: RealScalar, F> Pass<'_, T, F> {
    /// Evaluates the function on duals for each group of `N` colors and stores the derivatives.
    fn run<const D: usize, const N: usize>(
        &self,
        xd: &mut [Dual<T, N>],
        fd: &mut [Dual<T, N>],
        diag: &mut Csr<T>,
        offd: &mut Csr<T>,
    ) -> Result<()>
    where
        F: LocalFunction<D>,
    {
        for start in (0..self.ncolors).step_by(N) {
            let lane = |c: u32| (c as usize).checked_sub(start).filter(|&k| k < N);
            for ((x, &v), &c) in xd.iter_mut().zip(self.local).zip(self.local_colors) {
                *x = match lane(c) {
                    Some(k) => Dual::variable(v, k),
                    None => Dual::constant(v),
                };
            }
            let xv = self.da.ghosted_view::<_, D>(xd)?;
            let mut fv = self.da.owned_slice_view::<_, D>(fd)?;
            self.fun.eval(&xv, &mut fv)?;
            for (block, colors) in [
                (&mut *diag, self.owned_colors),
                (&mut *offd, self.ghost_colors),
            ] {
                let (rowptr, cols, values) = block.pattern_values_mut();
                for (r, fr) in fd.iter().enumerate() {
                    for p in rowptr[r]..rowptr[r + 1] {
                        if let Some(k) = lane(colors[cols[p] as usize]) {
                            values[p] = fr.derivatives()[k];
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DaBuilder, GhostedView, OwnedViewMut, Stencil};
    use oxpetsc_core::{Comm, GlobalIndex, Scalar};

    // A nonlinear function that couples both components of every point in the stencil.
    struct Coupled {
        stencil: Stencil,
        width: GlobalIndex,
        mx: GlobalIndex,
        my: GlobalIndex,
    }

    impl LocalFunction<2> for Coupled {
        fn eval<S: Scalar>(&self, x: &GhostedView<S, 2>, f: &mut OwnedViewMut<S, 2>) -> Result<()> {
            let r = f.region();
            let s = self.width;
            for j in r.ys..r.ye {
                for i in r.xs..r.xe {
                    let [u0, u1] = x[(i, j)];
                    let (mut f0, mut f1) = (u0 * u1, u1.exp());
                    for dj in -s..=s {
                        for di in -s..=s {
                            let (pi, pj) = (i + di, j + dj);
                            let star = di == 0 || dj == 0;
                            if (di, dj) == (0, 0)
                                || !(0..self.mx).contains(&pi)
                                || !(0..self.my).contains(&pj)
                                || (self.stencil == Stencil::Star && !star)
                            {
                                continue;
                            }
                            let [n0, n1] = x[(pi, pj)];
                            let w = S::from_f64(2.5 + 0.3 * di as f64 + 0.2 * dj as f64);
                            f0 += w * n0 * u1;
                            f1 -= n1 * n0 / w;
                        }
                    }
                    f[(i, j)] = [f0, f1];
                }
            }
            Ok(())
        }
    }

    #[test]
    fn colored_jacobian_equals_column_by_column() -> Result<()> {
        for (stencil, width) in [(Stencil::Box, 1), (Stencil::Star, 2), (Stencil::Box, 2)] {
            let (mx, my) = (9, 7);
            let da = DaBuilder::new_2d(&Comm::serial(), mx, my)
                .dof(2)
                .stencil(stencil)
                .stencil_width(width)
                .build()?;
            let fun = Coupled {
                stencil,
                width: width as GlobalIndex,
                mx,
                my,
            };
            let mut x = da.global_vector::<f64>();
            for (k, v) in x.as_mut_slice().iter_mut().enumerate() {
                *v = 0.05 * (k % 11) as f64 - 0.2;
            }
            let mut ad = AdJacobian::new(&da);
            // 18 colors in one evaluation of 20 lanes, 50 in three of 20.
            assert_eq!(ad.evaluations(), if width == 1 { 1 } else { 3 });
            let mut j = da.create_matrix()?;
            ad.compute(&fun, &x, &mut j)?;

            // On one process the local and global orderings agree, so column g is unknown g.
            let n = x.as_slice().len();
            let mut f = vec![Dual::<f64, 1>::default(); n];
            for g in 0..n {
                let xd: Vec<Dual<f64, 1>> = x
                    .as_slice()
                    .iter()
                    .enumerate()
                    .map(|(k, &v)| Dual::new(v, [if k == g { 1.0 } else { 0.0 }]))
                    .collect();
                fun.eval(
                    &da.ghosted_view::<_, 2>(&xd)?,
                    &mut da.owned_slice_view::<_, 2>(&mut f)?,
                )?;
                for (r, fr) in f.iter().enumerate() {
                    let entry = j.row(r).into_iter().find(|&(c, _)| c as usize == g);
                    let d = fr.derivatives()[0];
                    match entry {
                        Some((_, v)) => assert_eq!(v, d, "{stencil:?} {width}: ({r}, {g})"),
                        None => assert_eq!(d, 0.0, "{stencil:?} {width}: ({r}, {g})"),
                    }
                }
            }
        }
        Ok(())
    }
}
