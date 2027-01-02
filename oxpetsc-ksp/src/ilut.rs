//! Incomplete LU with a drop tolerance and a cap on the fill, ILUT.

use crate::LocalPc;
use oxpetsc_core::{LocalIndex, Prefixed, RealScalar, Result, Scalar, bail, ensure, log};
use oxpetsc_mat::Csr;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// The settings of [`Ilut`].
#[derive(Clone, Copy, Debug)]
pub struct IlutConfig {
    /// An entry of row `i` is dropped when it is smaller than `tol` times the 2-norm of the
    /// row of the matrix (`-pc_ilut_tol`).
    pub tol: f64,
    /// The most entries kept in the `L` part and in the `U` part of each row, besides the
    /// diagonal (`-pc_ilut_fill`).
    pub fill: usize,
}

impl Default for IlutConfig {
    fn default() -> Self {
        IlutConfig {
            tol: 1e-3,
            fill: 10,
        }
    }
}

impl IlutConfig {
    /// Reads `-pc_ilut_tol` and `-pc_ilut_fill`.
    pub(crate) fn read(mut self, opts: &Prefixed) -> Result<Self> {
        opts.section("Incomplete LU with thresholds (ILUT)");
        self.tol = opts.read(
            "pc_ilut_tol",
            self.tol,
            "drop entries below this times the row's norm",
        )?;
        self.fill = opts.read(
            "pc_ilut_fill",
            self.fill,
            "most entries kept per row in each of L and U",
        )?;
        ensure!(
            self.tol >= 0.0 && self.tol.is_finite(),
            Options,
            "-pc_ilut_tol must be nonnegative"
        );
        Ok(self)
    }
}

/// Incomplete LU factorization with dual thresholding (Saad's ILUT), in the natural ordering.
///
/// Row by row, the row of the matrix is eliminated with the rows of `U` above it; entries below
/// [`IlutConfig::tol`] times the row's 2-norm are dropped as they appear, and after the
/// elimination only the [`IlutConfig::fill`] largest entries of each of `L` and `U` stay. With
/// `tol = 0` and a large `fill` the factorization is exact. The pattern depends on the values,
/// so every setup analyzes and factors the matrix again. A pivot smaller than `100 * EPSILON`
/// times its row's absolute sum is an error of kind
/// [`ZeroPivot`](oxpetsc_core::ErrorKind::ZeroPivot).
///
/// It runs on host memory; vectors in CUDA memory are not supported.
#[derive(Clone, Debug)]
pub struct Ilut<T> {
    config: IlutConfig,
    // `L` without its unit diagonal, and `U` without its diagonal, by rows with sorted columns.
    l_ptr: Vec<usize>,
    l_cols: Vec<LocalIndex>,
    l_values: Vec<T>,
    u_ptr: Vec<usize>,
    u_cols: Vec<LocalIndex>,
    u_values: Vec<T>,
    inverse: Vec<T>,
    flops: f64,
}

impl<T: Scalar> Ilut<T> {
    /// Creates a preconditioner with the default settings.
    pub fn new() -> Self {
        Ilut::with_config(IlutConfig::default())
    }

    /// Creates a preconditioner with `config`.
    pub fn with_config(config: IlutConfig) -> Self {
        Ilut {
            config,
            l_ptr: Vec::new(),
            l_cols: Vec::new(),
            l_values: Vec::new(),
            u_ptr: Vec::new(),
            u_cols: Vec::new(),
            u_values: Vec::new(),
            inverse: Vec::new(),
            flops: 0.0,
        }
    }

    /// The entries stored in the factors, the diagonal included.
    pub fn nnz(&self) -> usize {
        self.l_cols.len() + self.u_cols.len() + self.inverse.len()
    }
}

impl<T: Scalar> Default for Ilut<T> {
    fn default() -> Self {
        Ilut::new()
    }
}

/// Keeps the `fill` entries of `row` with the largest magnitude, sorted by column.
fn keep_largest<T: Scalar>(row: &mut Vec<(LocalIndex, T)>, fill: usize) {
    if row.len() > fill {
        if fill > 0 {
            row.select_nth_unstable_by(fill - 1, |a, b| {
                b.1.abs()
                    .to_f64()
                    .partial_cmp(&a.1.abs().to_f64())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        row.truncate(fill);
    }
    row.sort_unstable_by_key(|e| e.0);
}

impl<T: Scalar> LocalPc<T> for Ilut<T> {
    #[track_caller]
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        let n = a.nrows();
        ensure!(
            a.ncols() == n,
            Incompatible,
            "ILUT needs a square matrix, not {}x{}",
            n,
            a.ncols()
        );
        let (rowptr, cols, values) = (a.rowptr(), a.col_indices(), a.values());
        let tiny = 100.0 * <T::Real as RealScalar>::EPSILON.to_f64();
        self.l_ptr.clear();
        self.l_cols.clear();
        self.l_values.clear();
        self.u_ptr.clear();
        self.u_cols.clear();
        self.u_values.clear();
        self.inverse.clear();
        self.l_ptr.push(0);
        self.u_ptr.push(0);
        // The current row, dense, with the columns that are in it.
        let zero = T::zero();
        let mut w = vec![zero; n];
        let mut present = vec![false; n];
        let mut nz: Vec<usize> = Vec::new();
        let mut pending: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        let mut lower: Vec<(LocalIndex, T)> = Vec::new();
        let mut upper: Vec<(LocalIndex, T)> = Vec::new();
        let mut flops = 0.0;
        for i in 0..n {
            let mut norm2 = 0.0;
            let mut sum = 0.0;
            for p in rowptr[i]..rowptr[i + 1] {
                let j = cols[p] as usize;
                let v = values[p];
                let m = v.abs().to_f64();
                norm2 += m * m;
                sum += m;
                w[j] += v;
                if !present[j] {
                    present[j] = true;
                    nz.push(j);
                    if j < i {
                        pending.push(Reverse(j));
                    }
                }
            }
            let drop = self.config.tol * norm2.sqrt();
            while let Some(Reverse(k)) = pending.pop() {
                let l = w[k] * self.inverse[k];
                if l.abs().to_f64() < drop {
                    w[k] = zero;
                    continue;
                }
                w[k] = l;
                for p in self.u_ptr[k]..self.u_ptr[k + 1] {
                    let j = self.u_cols[p] as usize;
                    w[j] -= l * self.u_values[p];
                    flops += 2.0;
                    if !present[j] {
                        present[j] = true;
                        nz.push(j);
                        if j < i {
                            pending.push(Reverse(j));
                        }
                    }
                }
                flops += 1.0;
            }
            lower.clear();
            upper.clear();
            let mut diagonal = zero;
            for &j in &nz {
                let v = w[j];
                w[j] = zero;
                present[j] = false;
                if j == i {
                    diagonal = v;
                } else if v.abs().to_f64() >= drop && v.abs().to_f64() > 0.0 {
                    if j < i {
                        lower.push((j as LocalIndex, v));
                    } else {
                        upper.push((j as LocalIndex, v));
                    }
                }
            }
            nz.clear();
            if diagonal.abs().to_f64() <= tiny * sum {
                bail!(ZeroPivot, "zero pivot {diagonal} in row {i}");
            }
            keep_largest(&mut lower, self.config.fill);
            keep_largest(&mut upper, self.config.fill);
            for &(j, v) in &lower {
                self.l_cols.push(j);
                self.l_values.push(v);
            }
            for &(j, v) in &upper {
                self.u_cols.push(j);
                self.u_values.push(v);
            }
            self.l_ptr.push(self.l_cols.len());
            self.u_ptr.push(self.u_cols.len());
            self.inverse.push(T::one() / diagonal);
        }
        log::add_flops(flops);
        self.flops = (2 * (self.l_cols.len() + self.u_cols.len()) + n) as f64;
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        let n = x.len();
        for i in 0..n {
            let mut s = x[i];
            for p in self.l_ptr[i]..self.l_ptr[i + 1] {
                s -= self.l_values[p] * y[self.l_cols[p] as usize];
            }
            y[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = y[i];
            for p in self.u_ptr[i]..self.u_ptr[i + 1] {
                s -= self.u_values[p] * y[self.u_cols[p] as usize];
            }
            y[i] = s * self.inverse[i];
        }
        log::add_flops(self.flops);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::ErrorKind;

    /// The 5-point Laplacian on an `m` by `m` grid.
    fn poisson(m: usize) -> Csr<f64> {
        let n = m * m;
        let (mut rowptr, mut cols, mut values) = (vec![0], Vec::new(), Vec::new());
        for i in 0..n {
            let (r, c) = (i / m, i % m);
            let mut push = |j: usize, v: f64| {
                cols.push(j as LocalIndex);
                values.push(v);
            };
            if r > 0 {
                push(i - m, -1.0);
            }
            if c > 0 {
                push(i - 1, -1.0);
            }
            push(i, 4.0);
            if c + 1 < m {
                push(i + 1, -1.0);
            }
            if r + 1 < m {
                push(i + m, -1.0);
            }
            rowptr.push(cols.len());
        }
        Csr::new(n, n, rowptr, cols, values).unwrap()
    }

    fn residual(a: &Csr<f64>, pc: &Ilut<f64>, b: &[f64]) -> f64 {
        let mut y = vec![0.0; b.len()];
        pc.apply(b, &mut y);
        let mut r = vec![0.0; b.len()];
        a.mult(&y, &mut r).unwrap();
        let num: f64 = r.iter().zip(b).map(|(r, b)| (r - b) * (r - b)).sum();
        let den: f64 = b.iter().map(|b| b * b).sum();
        (num / den).sqrt()
    }

    #[test]
    fn without_dropping_it_is_the_exact_factorization() -> Result<()> {
        let a = poisson(8);
        let b: Vec<f64> = (0..64).map(|i| (i as f64 * 0.37).sin() + 1.0).collect();
        let mut pc = Ilut::with_config(IlutConfig { tol: 0.0, fill: 64 });
        pc.setup(&a)?;
        assert!(residual(&a, &pc, &b) < 1e-13);
        Ok(())
    }

    #[test]
    fn more_fill_and_a_smaller_tolerance_give_a_better_factorization() -> Result<()> {
        let a = poisson(12);
        let b: Vec<f64> = (0..144).map(|i| (i as f64 * 0.21).cos() + 2.0).collect();
        let mut last = f64::INFINITY;
        for (tol, fill) in [(1e-1, 2), (1e-2, 4), (1e-3, 8), (1e-4, 16)] {
            let mut pc = Ilut::with_config(IlutConfig { tol, fill });
            pc.setup(&a)?;
            let r = residual(&a, &pc, &b);
            assert!(r < last, "{r} after {last} at tol {tol}, fill {fill}");
            last = r;
        }
        Ok(())
    }

    #[test]
    fn the_fill_caps_each_row() -> Result<()> {
        let a = poisson(10);
        let mut pc = Ilut::with_config(IlutConfig { tol: 0.0, fill: 3 });
        pc.setup(&a)?;
        for i in 0..100 {
            assert!(pc.l_ptr[i + 1] - pc.l_ptr[i] <= 3);
            assert!(pc.u_ptr[i + 1] - pc.u_ptr[i] <= 3);
        }
        Ok(())
    }

    #[test]
    fn a_zero_pivot_is_an_error() {
        let a = Csr::new(
            2,
            2,
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![1.0, 1.0, 1.0, 1.0],
        )
        .unwrap();
        let mut pc = Ilut::new();
        assert_eq!(pc.setup(&a).unwrap_err().kind(), ErrorKind::ZeroPivot);
    }
}
