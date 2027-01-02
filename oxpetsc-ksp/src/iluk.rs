//! Incomplete LU by levels of fill, ILU(k).

use crate::{Ilu0, LocalPc};
use oxpetsc_core::{LocalIndex, Result, Scalar, bail, ensure};
use oxpetsc_mat::Csr;
use oxpetsc_vec::{Layout, Vector};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

/// Incomplete LU keeping the entries of level at most `k` (`-pc_factor_levels k`).
///
/// An entry of the matrix has level 0; a fill entry created from entries of levels `a` and `b`
/// has level `a + b + 1`. The pattern of levels up to `k` depends on the matrix's pattern only,
/// so it is found once and kept while [`Csr::pattern_id`] stays. The matrix is padded with
/// explicit zeros on that pattern and factored by [`Ilu0`], which gives ILU(k) the analysis,
/// the grouped rows, and the solves of ILU(0) on the host and in CUDA memory.
#[derive(Clone, Debug)]
pub struct Iluk<T> {
    levels: usize,
    inner: Ilu0<T>,
    padded: Option<Padded<T>>,
}

#[derive(Clone, Debug)]
struct Padded<T> {
    // The pattern of the matrix given to setup.
    pattern: u64,
    matrix: Csr<T>,
    // The position in `matrix` of each entry of the matrix given to setup.
    position: Vec<usize>,
}

impl<T: Scalar> Iluk<T> {
    /// Creates ILU(`levels`); level 0 is [`Ilu0`]'s pattern.
    pub fn new(levels: usize) -> Self {
        Iluk {
            levels,
            inner: Ilu0::new(),
            padded: None,
        }
    }

    /// The number of entries of the padded matrix, after setup.
    pub fn nnz(&self) -> usize {
        self.padded.as_ref().map_or(0, |p| p.matrix.nnz())
    }

    #[track_caller]
    fn pad(&mut self, a: &Csr<T>) -> Result<&Csr<T>> {
        let n = a.nrows();
        ensure!(
            a.ncols() == n,
            Incompatible,
            "ILU needs a square matrix, not {}x{}",
            n,
            a.ncols()
        );
        if self.padded.as_ref().map(|p| p.pattern) != Some(a.pattern_id()) {
            self.padded = Some(pad_pattern(a, self.levels)?);
        }
        let p = self.padded.as_mut().expect("set above");
        let values = p.matrix.values_mut();
        values.fill(T::zero());
        for (&pos, &v) in p.position.iter().zip(a.values()) {
            values[pos] = v;
        }
        Ok(&p.matrix)
    }
}

/// The matrix padded with zeros to the pattern of levels up to `levels`.
#[track_caller]
fn pad_pattern<T: Scalar>(a: &Csr<T>, levels: usize) -> Result<Padded<T>> {
    let n = a.nrows();
    let (rowptr, cols) = (a.rowptr(), a.col_indices());
    let none = usize::MAX;
    // The final rows: columns and levels, with the upper part of each row kept for the rows
    // below it.
    let mut out_ptr = vec![0usize];
    let mut out_cols: Vec<LocalIndex> = Vec::with_capacity(cols.len());
    let mut out_lev: Vec<usize> = Vec::with_capacity(cols.len());
    let mut upper_start = Vec::with_capacity(n);
    // The level of each column in the current row, and the columns in it.
    let mut level = vec![none; n];
    let mut row: Vec<usize> = Vec::new();
    let mut pending = BinaryHeap::new();
    for i in 0..n {
        row.clear();
        for &c in &cols[rowptr[i]..rowptr[i + 1]] {
            let c = c as usize;
            level[c] = 0;
            row.push(c);
            if c < i {
                pending.push(Reverse(c));
            }
        }
        if level[i] == none {
            bail!(ZeroPivot, "ILU needs the diagonal entry of row {i}");
        }
        while let Some(Reverse(j)) = pending.pop() {
            let lij = level[j];
            for k in upper_start[j]..out_ptr[j + 1] {
                let c = out_cols[k] as usize;
                let new = lij + out_lev[k] + 1;
                if new > levels {
                    continue;
                }
                if level[c] == none {
                    level[c] = new;
                    row.push(c);
                    if c < i {
                        pending.push(Reverse(c));
                    }
                } else if new < level[c] {
                    level[c] = new;
                }
            }
        }
        row.sort_unstable();
        for &c in &row {
            out_cols.push(c as LocalIndex);
            out_lev.push(level[c]);
            level[c] = none;
        }
        // The upper part starts after the diagonal; it is only read for rows above the current.
        upper_start.push(out_ptr[i] + row.iter().take_while(|&&c| c <= i).count());
        out_ptr.push(out_cols.len());
    }
    let mut position = Vec::with_capacity(cols.len());
    for i in 0..n {
        let padded_row = &out_cols[out_ptr[i]..out_ptr[i + 1]];
        for &c in &cols[rowptr[i]..rowptr[i + 1]] {
            let at = padded_row
                .binary_search(&c)
                .expect("the pattern contains A's");
            position.push(out_ptr[i] + at);
        }
    }
    let values = vec![T::zero(); out_cols.len()];
    let matrix = Csr::new(n, n, out_ptr, out_cols, values)?;
    Ok(Padded {
        pattern: a.pattern_id(),
        matrix,
        position,
    })
}

impl<T: Scalar> LocalPc<T> for Iluk<T> {
    fn scale_invariant(&self) -> bool {
        true
    }

    #[track_caller]
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        self.pad(a)?;
        let p = self.padded.as_ref().expect("set by pad");
        self.inner.setup(&p.matrix)
    }

    fn setup_vectors(&mut self, layout: &Arc<Layout>) -> Result<()> {
        self.inner.setup_vectors(layout)
    }

    #[track_caller]
    fn setup_device(&mut self, a: &Csr<T>, layout: &Arc<Layout>) -> Result<()> {
        self.pad(a)?;
        let p = self.padded.as_ref().expect("set by pad");
        self.inner.setup_device(&p.matrix, layout)
    }

    #[track_caller]
    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        self.inner.apply_vectors(x, y)
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        self.inner.apply(x, y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The 5-point Laplacian on an m x m grid.
    fn laplacian(m: usize) -> Csr<f64> {
        let n = m * m;
        let (mut ptr, mut cols, mut vals) = (vec![0], vec![], vec![]);
        for i in 0..n {
            let (x, y) = (i % m, i / m);
            if y > 0 {
                cols.push((i - m) as LocalIndex);
                vals.push(-1.0);
            }
            if x > 0 {
                cols.push((i - 1) as LocalIndex);
                vals.push(-1.0);
            }
            cols.push(i as LocalIndex);
            vals.push(4.0);
            if x + 1 < m {
                cols.push((i + 1) as LocalIndex);
                vals.push(-1.0);
            }
            if y + 1 < m {
                cols.push((i + m) as LocalIndex);
                vals.push(-1.0);
            }
            ptr.push(cols.len());
        }
        Csr::new(n, n, ptr, cols, vals).unwrap()
    }

    fn residual(a: &Csr<f64>, pc: &Iluk<f64>) -> f64 {
        let n = a.nrows();
        let x: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
        let mut b = vec![0.0; n];
        a.mult(&x, &mut b).unwrap();
        let mut y = vec![0.0; n];
        pc.apply(&b, &mut y);
        let err: f64 = x.iter().zip(&y).map(|(p, q)| (p - q).powi(2)).sum();
        (err / x.iter().map(|p| p * p).sum::<f64>()).sqrt()
    }

    #[test]
    fn level_zero_keeps_the_pattern() {
        let a = laplacian(6);
        let mut pc = Iluk::new(0);
        pc.setup(&a).unwrap();
        assert_eq!(pc.nnz(), a.nnz());
    }

    #[test]
    fn the_pattern_grows_with_the_level() {
        let a = laplacian(8);
        let mut sizes = vec![];
        for k in 0..4 {
            let mut pc = Iluk::new(k);
            pc.setup(&a).unwrap();
            sizes.push(pc.nnz());
        }
        assert!(sizes.windows(2).all(|w| w[0] < w[1]), "{sizes:?}");
    }

    #[test]
    fn more_levels_give_a_better_factorization() {
        let a = laplacian(10);
        let mut errs = vec![];
        for k in [0, 1, 2, 4] {
            let mut pc = Iluk::new(k);
            pc.setup(&a).unwrap();
            errs.push(residual(&a, &pc));
        }
        assert!(errs.windows(2).all(|w| w[1] < w[0]), "{errs:?}");
    }

    #[test]
    fn enough_levels_are_exact() {
        // The band of an m x m grid is m wide, so levels up to m fill all of it.
        let a = laplacian(5);
        let mut pc = Iluk::new(25);
        pc.setup(&a).unwrap();
        assert!(residual(&a, &pc) < 1e-12);
    }

    #[test]
    fn new_values_reuse_the_pattern() {
        let mut a = laplacian(6);
        let mut pc = Iluk::new(2);
        pc.setup(&a).unwrap();
        let before = pc.nnz();
        for v in a.values_mut() {
            *v *= 2.0;
        }
        pc.setup(&a).unwrap();
        assert_eq!(pc.nnz(), before);
        assert!(residual(&a, &pc) < 0.5);
    }
}
