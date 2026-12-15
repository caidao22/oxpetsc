//! Jacobians by finite differences, with columns grouped by a coloring (PETSc's `MatFDColoring`).

use crate::CsrMat;
use oxpetsc_core::{Prefixed, RealScalar, ReduceOp, Result, Scalar, ensure, log_event};
use oxpetsc_vec::{NormType, Vector};

/// A function from vectors to vectors, `y = F(x)`, such as a residual.
pub type VectorFn<'a, T> = dyn FnMut(&Vector<T>, &mut Vector<T>) -> Result<()> + 'a;

/// How [`FdColoring`] chooses the differencing step `h` for column `j`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FdStep {
    /// One step for all columns: `h = error_rel * sqrt(1 + ||x||)`, as in PETSc's `wp`.
    Wp,
    /// A step per column: `h = error_rel * x_j`, with `|x_j|` raised to at least `umin`, as in
    /// PETSc's `ds`.
    Ds,
}

oxpetsc_core::option_choices!(FdStep {
    "wp" => FdStep::Wp,
    "ds" => FdStep::Ds,
});

/// The entries of one color: local row, position in the block's values, and column (local for
/// the diagonal block, the off-diagonal block's numbering for the other).
#[derive(Clone, Debug, Default)]
struct ColorEntries {
    columns: Vec<usize>,
    diag: Vec<(usize, usize, usize)>,
    offd: Vec<(usize, usize, usize)>,
}

/// Computes the values of a sparse Jacobian by finite differences of a function `F`.
///
/// Columns of the same color share no row, so one evaluation of `F` per color gives all their
/// entries: `J[i][j] = (F(x + h e_j)[i] - F(x)[i]) / h`. The coloring usually comes from the
/// grid, for example [`Da::coloring`](../oxpetsc_dm/struct.Da.html#method.coloring). The matrix
/// keeps its sparsity pattern, including entries that come out zero.
#[derive(Debug)]
pub struct FdColoring<T: Scalar> {
    mat: CsrMat<T>,
    colors: Vec<ColorEntries>,
    step: FdStep,
    error_rel: f64,
    umin: f64,
    // Work vectors: the perturbed point and the function difference.
    w2: Vector<T>,
    w3: Vector<T>,
}

impl<T: Scalar> FdColoring<T> {
    /// Prepares to fill `mat`, whose owned columns have the given colors. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `mat` is not square or `colors` does not hold one color per owned
    ///   column.
    /// - `ArgWrong` if two columns of a row have the same color.
    /// - `Remote` if that happens on another process.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn new(mat: CsrMat<T>, colors: &[u32]) -> Result<Self> {
        ensure!(
            mat.rows().same(mat.cols()),
            Incompatible,
            "finite-difference coloring needs a square matrix with equal row and column layouts"
        );
        ensure!(
            colors.len() == mat.cols().local_size(),
            Incompatible,
            "{} colors for {} owned columns",
            colors.len(),
            mat.cols().local_size()
        );
        let comm = mat.comm().clone();
        let mut ghost_colors = vec![0_u32; mat.garray().len()];
        mat.column_sf().bcast(colors, &mut ghost_colors)?;
        let local_max = colors
            .iter()
            .chain(&ghost_colors)
            .max()
            .map_or(0, |&c| c + 1);
        let ncolors = comm.all_reduce(local_max, ReduceOp::Max)? as usize;
        let mut groups = vec![ColorEntries::default(); ncolors];
        for (j, &c) in colors.iter().enumerate() {
            groups[c as usize].columns.push(j);
        }
        let (diag, offd) = (mat.diag_block(), mat.offd_block());
        let mut marker = vec![usize::MAX; ncolors];
        let mut conflict = None;
        for i in 0..diag.nrows() {
            for (block, color_of, which) in [(diag, colors, 0), (offd, ghost_colors.as_slice(), 1)]
            {
                for p in block.rowptr()[i]..block.rowptr()[i + 1] {
                    let col = block.col_indices()[p] as usize;
                    let c = color_of[col] as usize;
                    if marker[c] == i {
                        conflict = conflict.or(Some((i, c)));
                    }
                    marker[c] = i;
                    let group = &mut groups[c];
                    if which == 0 {
                        group.diag.push((i, p, col));
                    } else {
                        group.offd.push((i, p, col));
                    }
                }
            }
        }
        comm.all_ok(match conflict {
            None => Ok(()),
            Some((i, c)) => Err(oxpetsc_core::Error::new(
                oxpetsc_core::ErrorKind::ArgWrong,
                format!(
                    "two columns of local row {i} have color {c}; the coloring does not fit the matrix"
                ),
            )),
        })?;
        let w2 = Vector::new(mat.rows());
        let w3 = Vector::new(mat.rows());
        Ok(FdColoring {
            mat,
            colors: groups,
            step: FdStep::Wp,
            error_rel: <T::Real as RealScalar>::EPSILON.to_f64().sqrt(),
            umin: 100.0 * <T::Real as RealScalar>::EPSILON.to_f64().sqrt(),
            w2,
            w3,
        })
    }

    /// The number of colors: the number of function evaluations per Jacobian.
    pub fn ncolors(&self) -> usize {
        self.colors.len()
    }

    /// The matrix.
    pub fn matrix(&self) -> &CsrMat<T> {
        &self.mat
    }

    /// How the step is chosen.
    pub fn step(&self) -> FdStep {
        self.step
    }

    /// The relative error of the function and the smallest `|x_j|` of the `ds` step.
    pub fn parameters(&self) -> (f64, f64) {
        (self.error_rel, self.umin)
    }

    /// Sets how the step is chosen. The default is [`FdStep::Wp`].
    pub fn set_step(&mut self, step: FdStep) -> &mut Self {
        self.step = step;
        self
    }

    /// Sets the relative error of the function, by default the square root of the machine
    /// epsilon, and the smallest `|x_j|` the `ds` step uses, by default 100 times that.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if a value is not positive.
    #[track_caller]
    pub fn set_parameters(&mut self, error_rel: f64, umin: f64) -> Result<&mut Self> {
        ensure!(
            error_rel > 0.0 && umin > 0.0,
            ArgWrong,
            "error_rel {error_rel} and umin {umin} must be positive"
        );
        self.error_rel = error_rel;
        self.umin = umin;
        Ok(self)
    }

    /// Reads the options `-mat_fd_type (wp|ds)`, `-mat_fd_coloring_err value`, and
    /// `-mat_fd_coloring_umin value`.
    ///
    /// # Errors
    ///
    /// - `Options` if an option has an invalid value.
    /// - `ArgWrong` if a value is not positive.
    pub fn set_from_options(&mut self, options: &Prefixed) -> Result<()> {
        let (step, error_rel, umin) = Self::read_options(options)?;
        self.step = step.unwrap_or(self.step);
        self.set_parameters(
            error_rel.unwrap_or(self.error_rel),
            umin.unwrap_or(self.umin),
        )?;
        Ok(())
    }

    /// Reads the options of [`FdColoring::set_from_options`] without applying them, for objects
    /// that apply them to colorings they receive later: the step rule, `error_rel`, and `umin`,
    /// where given.
    ///
    /// # Errors
    ///
    /// `Options` if an option has an invalid value.
    pub fn read_options(options: &Prefixed) -> Result<(Option<FdStep>, Option<f64>, Option<f64>)> {
        options.section("Finite-difference Jacobian (MatFDColoring)");
        Ok((
            options.read_optional("mat_fd_type", "wp", "step rule")?,
            options.read_optional(
                "mat_fd_coloring_err",
                "square root of the machine epsilon",
                "relative error in the function",
            )?,
            options.read_optional(
                "mat_fd_coloring_umin",
                "100 times the square root of the machine epsilon",
                "smallest |x_j| for the ds step",
            )?,
        ))
    }

    /// Fills the matrix with the Jacobian of `f` at `x`, given `fx = F(x)`. Collective.
    ///
    /// Calls `f` once per color.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `x` or `fx` does not have the matrix's layout.
    /// - Errors that `f` returns.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn compute(
        &mut self,
        f: &mut VectorFn<'_, T>,
        x: &Vector<T>,
        fx: &Vector<T>,
    ) -> Result<()> {
        let layout = self.mat.rows().clone();
        ensure!(
            layout.same(x.layout()) && layout.same(fx.layout()),
            Incompatible,
            "x and F(x) need the layout of the matrix"
        );
        let _e = log_event!("MatFDColorApply");
        let real = |v: f64| <T::Real as Scalar>::from_f64(v);
        let eps = real(self.error_rel);
        // The ds steps per column and per ghost column, in buffers reused across Jacobians.
        let ds = matches!(self.step, FdStep::Ds);
        let lens = [layout.local_size(), self.mat.garray().len()].map(|n| if ds { n } else { 0 });
        let mut vscale = layout.buffer::<T>(lens[0]);
        let mut ghost_vscale = self.mat.cols().buffer::<T>(lens[1]);
        // As in PETSc, `dx` is the reciprocal of the step.
        let dx = match self.step {
            FdStep::Wp => {
                let unorm = x.norm(NormType::Two)?;
                let one = <T::Real as Scalar>::one();
                T::from_real(one / ((one + unorm).sqrt() * eps))
            }
            FdStep::Ds => {
                let umin = real(self.umin);
                for (s, &v) in vscale.cpu_mut()?.iter_mut().zip(x.cpu()?) {
                    let mut d = v;
                    if v.abs() < umin {
                        d = T::from_real(if v.re() >= <T::Real as Scalar>::zero() {
                            umin
                        } else {
                            -umin
                        });
                    }
                    *s = T::one() / (d * T::from_real(eps));
                }
                self.mat
                    .column_sf()
                    .bcast(vscale.cpu()?, ghost_vscale.cpu_mut()?)?;
                T::zero()
            }
        };
        let (vscale, ghost_vscale) = (vscale.cpu()?, ghost_vscale.cpu()?);
        let step = self.step;
        let (diag, offd) = self.mat.blocks_mut();
        for group in &self.colors {
            self.w3.copy_from(x)?;
            let w3 = self.w3.cpu_mut()?;
            for &j in &group.columns {
                w3[j] += match step {
                    FdStep::Wp => T::one() / dx,
                    FdStep::Ds => T::one() / vscale[j],
                };
            }
            f(&self.w3, &mut self.w2)?;
            self.w2.axpy(-T::one(), fx)?;
            let dy = self.w2.cpu()?;
            let dv = diag.values_mut();
            for &(i, p, j) in &group.diag {
                dv[p] = dy[i]
                    * match step {
                        FdStep::Wp => dx,
                        FdStep::Ds => vscale[j],
                    };
            }
            let ov = offd.values_mut();
            for &(i, p, g) in &group.offd {
                ov[p] = dy[i]
                    * match step {
                        FdStep::Wp => dx,
                        FdStep::Ds => ghost_vscale[g],
                    };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MatBuilder;
    use oxpetsc_core::{Comm, ErrorKind};
    use oxpetsc_vec::Layout;

    // F(x)_i = x_i^2 - x_{i-1} x_{i+1}, tridiagonal Jacobian.
    fn f(x: &Vector<f64>, y: &mut Vector<f64>) -> Result<()> {
        let x = x.as_slice();
        let n = x.len();
        for (i, yi) in y.as_mut_slice().iter_mut().enumerate() {
            let left = if i > 0 { x[i - 1] } else { 0.0 };
            let right = if i + 1 < n { x[i + 1] } else { 0.0 };
            *yi = x[i] * x[i] - left * right;
        }
        Ok(())
    }

    #[test]
    fn tridiagonal_jacobian() -> Result<()> {
        let n = 7;
        let layout = Layout::from_global(&Comm::serial(), n)?;
        let colors: Vec<u32> = (0..n).map(|i| (i % 3) as u32).collect();
        let x = Vector::from_vec(&layout, (0..n).map(|i| 1.0 + i as f64).collect())?;
        let mut fx = x.duplicate();
        f(&x, &mut fx)?;
        for step in [FdStep::Wp, FdStep::Ds] {
            let mut fd = FdColoring::new(tridiagonal(&layout, n)?, &colors)?;
            assert_eq!(fd.ncolors(), 3);
            fd.set_step(step);
            let state = fd.matrix().state();
            fd.compute(&mut f, &x, &fx)?;
            assert!(fd.matrix().state() > state);
            let xs = x.as_slice();
            for i in 0..n as usize {
                for (j, v) in fd.matrix().row(i) {
                    let j = j as usize;
                    let exact = if i == j {
                        2.0 * xs[i]
                    } else if j + 1 == i {
                        -xs.get(i + 1).copied().unwrap_or(0.0)
                    } else if i > 0 {
                        -xs[i - 1]
                    } else {
                        0.0
                    };
                    assert!(
                        (v - exact).abs() < 1e-6 * (1.0 + exact.abs()),
                        "{i} {j} {v}"
                    );
                }
            }
        }
        let bad: Vec<u32> = (0..n).map(|i| (i % 2) as u32).collect();
        let e = FdColoring::new(tridiagonal(&layout, n)?, &bad).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::ArgWrong);
        Ok(())
    }

    fn tridiagonal(
        layout: &std::sync::Arc<Layout>,
        n: oxpetsc_core::GlobalIndex,
    ) -> Result<CsrMat<f64>> {
        let mut b = MatBuilder::square(layout);
        for i in 0..n {
            for j in (i - 1).max(0)..(i + 2).min(n) {
                b.insert(i, j, 0.0)?;
            }
        }
        b.assemble()
    }
}
