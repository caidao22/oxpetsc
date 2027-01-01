//! Sequential compressed sparse row storage.

use oxpetsc_core::{LocalIndex, Result, Scalar, ensure};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_PATTERN: AtomicU64 = AtomicU64::new(0);

/// A pattern identifier no matrix has.
pub(crate) fn new_pattern_id() -> u64 {
    NEXT_PATTERN.fetch_add(1, Ordering::Relaxed)
}

/// A sequential sparse matrix in compressed sparse row form.
///
/// Row `i` holds the column indices `col_indices()[rowptr()[i]..rowptr()[i + 1]]`, strictly
/// increasing, and the matching values.
///
/// The matrix product treats consecutive rows with the same columns together, as PETSc's inode
/// routines do, so it reads their column indices and the entries of `x` once.
#[derive(Clone, Debug)]
pub struct Csr<T> {
    nrows: usize,
    ncols: usize,
    rowptr: Vec<usize>,
    cols: Vec<LocalIndex>,
    values: Vec<T>,
    // First row and size of each group of rows with the same columns, if any group has more than
    // one row.
    groups: Option<Vec<(usize, usize)>>,
    // Identifies the pattern; copies and casts keep it.
    pattern: u64,
}

impl<T: PartialEq> PartialEq for Csr<T> {
    fn eq(&self, other: &Self) -> bool {
        (self.nrows, self.ncols) == (other.nrows, other.ncols)
            && self.rowptr == other.rowptr
            && self.cols == other.cols
            && self.values == other.values
    }
}

/// The largest group of rows the product treats together.
const MAX_GROUP: usize = 5;

/// Whether two rows have the same columns. Lengths and first columns reject most rows without
/// a call to memcmp.
fn same(a: &[LocalIndex], b: &[LocalIndex]) -> bool {
    a.len() == b.len() && (a.is_empty() || (a[0] == b[0] && a == b))
}

/// The groups of consecutive rows with the same columns, or `None` if every group has one row.
fn find_groups(rowptr: &[usize], cols: &[LocalIndex]) -> Option<Vec<(usize, usize)>> {
    let n = rowptr.len() - 1;
    let row = |i: usize| &cols[rowptr[i]..rowptr[i + 1]];
    let mut groups = Vec::new();
    let mut start = 0;
    while start < n {
        let mut k = 1;
        while k < MAX_GROUP && start + k < n && same(row(start + k), row(start)) {
            k += 1;
        }
        groups.push((start, k));
        start += k;
    }
    (groups.len() < n).then_some(groups)
}

impl<T: Scalar> Csr<T> {
    /// Creates a matrix from its arrays, after checking them.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if `rowptr` does not start at 0, is not nondecreasing, or does not end at the
    /// number of entries, if `cols` and `values` differ in length, or if the columns of a row are
    /// not strictly increasing in `0..ncols`.
    #[track_caller]
    pub fn new(
        nrows: usize,
        ncols: usize,
        rowptr: Vec<usize>,
        cols: Vec<LocalIndex>,
        values: Vec<T>,
    ) -> Result<Self> {
        ensure!(
            rowptr.len() == nrows + 1 && rowptr[0] == 0,
            ArgWrong,
            "rowptr needs {} entries starting with 0",
            nrows + 1
        );
        ensure!(
            rowptr.windows(2).all(|w| w[0] <= w[1])
                && rowptr[nrows] == cols.len()
                && cols.len() == values.len(),
            ArgWrong,
            "rowptr must be nondecreasing and end at the number of entries ({})",
            cols.len()
        );
        for i in 0..nrows {
            let row = &cols[rowptr[i]..rowptr[i + 1]];
            ensure!(
                row.iter().all(|&c| c >= 0 && (c as usize) < ncols)
                    && row.windows(2).all(|w| w[0] < w[1]),
                ArgWrong,
                "row {i} needs strictly increasing column indices in 0..{ncols}"
            );
        }
        let groups = find_groups(&rowptr, &cols);
        Ok(Csr {
            nrows,
            ncols,
            rowptr,
            cols,
            values,
            groups,
            pattern: new_pattern_id(),
        })
    }

    /// Creates a matrix from arrays known to be valid.
    pub(crate) fn from_parts(
        nrows: usize,
        ncols: usize,
        rowptr: Vec<usize>,
        cols: Vec<LocalIndex>,
        values: Vec<T>,
    ) -> Self {
        Csr::with_pattern(nrows, ncols, rowptr, cols, values, new_pattern_id())
    }

    /// As [`Csr::from_parts`], with the pattern identifier `pattern`.
    pub(crate) fn with_pattern(
        nrows: usize,
        ncols: usize,
        rowptr: Vec<usize>,
        cols: Vec<LocalIndex>,
        values: Vec<T>,
        pattern: u64,
    ) -> Self {
        debug_assert!(Csr::new(nrows, ncols, rowptr.clone(), cols.clone(), values.clone()).is_ok());
        let groups = find_groups(&rowptr, &cols);
        Csr {
            nrows,
            ncols,
            rowptr,
            cols,
            values,
            groups,
            pattern,
        }
    }

    /// The transpose, by a counting sort; each row's columns come out increasing.
    pub(crate) fn transpose(&self) -> Csr<T> {
        let mut ptr = vec![0; self.ncols + 1];
        for &c in &self.cols {
            ptr[c as usize + 1] += 1;
        }
        for j in 0..self.ncols {
            ptr[j + 1] += ptr[j];
        }
        let mut next = ptr.clone();
        let mut cols = vec![0 as LocalIndex; self.cols.len()];
        let mut values = vec![T::zero(); self.cols.len()];
        for i in 0..self.nrows {
            for k in self.rowptr[i]..self.rowptr[i + 1] {
                let slot = &mut next[self.cols[k] as usize];
                cols[*slot] = i as LocalIndex;
                values[*slot] = self.values[k];
                *slot += 1;
            }
        }
        Csr::from_parts(self.ncols, self.nrows, ptr, cols, values)
    }

    /// Whether the matrix equals its transpose, entry by entry, up to `rtol` times the largest
    /// absolute entry.
    pub fn is_symmetric(&self, rtol: f64) -> bool {
        use oxpetsc_core::RealScalar;
        if self.nrows != self.ncols {
            return false;
        }
        let t = self.transpose();
        if t.rowptr != self.rowptr || t.cols != self.cols {
            return false;
        }
        let big = self
            .values
            .iter()
            .map(|v| v.abs().to_f64())
            .fold(0.0, f64::max);
        self.values
            .iter()
            .zip(&t.values)
            .all(|(&a, &b)| (a - b).abs().to_f64() <= rtol * big)
    }

    /// The number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// The number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// The number of stored entries.
    pub fn nnz(&self) -> usize {
        self.cols.len()
    }

    /// The row offsets.
    pub fn rowptr(&self) -> &[usize] {
        &self.rowptr
    }

    /// The column indices of all rows.
    pub fn col_indices(&self) -> &[LocalIndex] {
        &self.cols
    }

    /// The values of all rows.
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// The first row and size of each group of up to 5 consecutive rows with the same columns, or
    /// `None` if every group has one row.
    pub fn groups(&self) -> Option<&[(usize, usize)]> {
        self.groups.as_deref()
    }

    /// Identifies the sparsity pattern, so that factorizations can reuse their analysis of it.
    /// Matrices with the same id have the same rows and columns; copies and casts keep the id.
    pub fn pattern_id(&self) -> u64 {
        self.pattern
    }

    /// The values of all rows, for writing. The sparsity pattern cannot change.
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// The row pointers and column indices with the values for writing.
    pub fn pattern_values_mut(&mut self) -> (&[usize], &[LocalIndex], &mut [T]) {
        (&self.rowptr, &self.cols, &mut self.values)
    }

    /// The column indices and values of row `i`.
    pub fn row(&self, i: usize) -> (&[LocalIndex], &[T]) {
        let range = self.rowptr[i]..self.rowptr[i + 1];
        (&self.cols[range.clone()], &self.values[range])
    }

    /// The position of the diagonal entry of each row in the value array, if it is stored.
    pub fn diagonal_positions(&self) -> Vec<Option<usize>> {
        (0..self.nrows)
            .map(|i| {
                let (cols, _) = self.row(i);
                cols.binary_search(&(i as LocalIndex))
                    .ok()
                    .map(|k| self.rowptr[i] + k)
            })
            .collect()
    }

    /// Computes `y = A x`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` does not have length `ncols` or `y` does not have length `nrows`.
    #[track_caller]
    pub fn mult(&self, x: &[T], y: &mut [T]) -> Result<()> {
        self.check_lengths(x, y)?;
        self.mult_unchecked(x, y);
        Ok(())
    }

    /// Computes `y = y + A x`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` does not have length `ncols` or `y` does not have length `nrows`.
    #[track_caller]
    pub fn mult_add(&self, x: &[T], y: &mut [T]) -> Result<()> {
        self.check_lengths(x, y)?;
        self.mult_add_unchecked(x, y);
        Ok(())
    }

    #[track_caller]
    fn check_lengths(&self, x: &[T], y: &[T]) -> Result<()> {
        ensure!(
            x.len() == self.ncols && y.len() == self.nrows,
            Incompatible,
            "a {}x{} matrix cannot multiply x of length {} into y of length {}",
            self.nrows,
            self.ncols,
            x.len(),
            y.len()
        );
        Ok(())
    }

    pub(crate) fn mult_unchecked(&self, x: &[T], y: &mut [T]) {
        match &self.groups {
            None => {
                for (yi, w) in y.iter_mut().zip(self.rowptr.windows(2)) {
                    *yi = self.dot(w[0], w[1], x);
                }
            }
            Some(groups) => {
                for &(start, k) in groups {
                    self.group_dot(start, k, x, &mut y[start..start + k], false);
                }
            }
        }
    }

    /// The groups of rows for [`Csr::mult_add_groups_unchecked`]: those with entries, or each
    /// row with entries alone if no rows group.
    pub(crate) fn nonempty_groups(&self) -> Vec<(usize, usize)> {
        let nonempty = |&(start, _): &(usize, usize)| self.rowptr[start] < self.rowptr[start + 1];
        match &self.groups {
            Some(groups) => groups.iter().copied().filter(nonempty).collect(),
            None => (0..self.nrows).map(|i| (i, 1)).filter(nonempty).collect(),
        }
    }

    /// `y[i] += (A x)[i]` for the rows of the given groups only.
    pub(crate) fn mult_add_groups_unchecked(
        &self,
        groups: &[(usize, usize)],
        x: &[T],
        y: &mut [T],
    ) {
        for &(start, k) in groups {
            self.group_dot(start, k, x, &mut y[start..start + k], true);
        }
    }

    /// The products of the `k` rows from `start`, which have the same columns, with `x`, stored in
    /// or added to `y`. Each row adds its terms in column order, as [`Csr::dot`].
    #[inline(always)]
    fn group_dot(&self, start: usize, k: usize, x: &[T], y: &mut [T], add: bool) {
        match k {
            1 => {
                let d = self.dot(self.rowptr[start], self.rowptr[start + 1], x);
                if add { y[0] += d } else { y[0] = d }
            }
            2 => self.group_dot_k::<2>(start, x, y, add),
            3 => self.group_dot_k::<3>(start, x, y, add),
            4 => self.group_dot_k::<4>(start, x, y, add),
            _ => self.group_dot_k::<MAX_GROUP>(start, x, y, add),
        }
    }

    #[inline(always)]
    fn group_dot_k<const K: usize>(&self, start: usize, x: &[T], y: &mut [T], add: bool) {
        let len = self.rowptr[start + 1] - self.rowptr[start];
        let cols = &self.cols[self.rowptr[start]..self.rowptr[start] + len];
        let rows: [&[T]; K] =
            std::array::from_fn(|a| &self.values[self.rowptr[start + a]..][..len]);
        let mut s = [T::zero(); K];
        for (p, &c) in cols.iter().enumerate() {
            let xc = x[c as usize];
            for a in 0..K {
                s[a] += rows[a][p] * xc;
            }
        }
        for (yi, si) in y.iter_mut().zip(s) {
            if add { *yi += si } else { *yi = si }
        }
    }

    pub(crate) fn mult_add_unchecked(&self, x: &[T], y: &mut [T]) {
        match &self.groups {
            None => {
                for (yi, w) in y.iter_mut().zip(self.rowptr.windows(2)) {
                    *yi += self.dot(w[0], w[1], x);
                }
            }
            Some(groups) => self.mult_add_groups_unchecked(groups, x, y),
        }
    }

    /// The product of the entries `start..end` with `x`.
    #[inline(always)]
    fn dot(&self, start: usize, end: usize, x: &[T]) -> T {
        let mut sum = T::zero();
        for (&c, &v) in self.cols[start..end].iter().zip(&self.values[start..end]) {
            sum += v * x[c as usize];
        }
        sum
    }

    /// A copy converted to another scalar type.
    pub fn cast<U: Scalar>(&self) -> Csr<U> {
        Csr {
            nrows: self.nrows,
            ncols: self.ncols,
            rowptr: self.rowptr.clone(),
            cols: self.cols.clone(),
            values: self.values.iter().map(|v| v.cast()).collect(),
            groups: self.groups.clone(),
            pattern: self.pattern,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::ErrorKind;

    fn example() -> Csr<f64> {
        // [2 0 1]
        // [0 3 0]
        Csr::new(2, 3, vec![0, 2, 3], vec![0, 2, 1], vec![2.0, 1.0, 3.0]).unwrap()
    }

    #[test]
    fn multiply() -> Result<()> {
        let a = example();
        let mut y = [0.0; 2];
        a.mult(&[1.0, 2.0, 3.0], &mut y)?;
        assert_eq!(y, [5.0, 6.0]);
        a.mult_add(&[1.0, 0.0, 0.0], &mut y)?;
        assert_eq!(y, [7.0, 6.0]);
        assert_eq!(a.diagonal_positions(), [Some(0), Some(2)]);
        assert_eq!(a.cast::<f32>().values(), [2.0_f32, 1.0, 3.0]);
        assert_eq!(
            a.mult(&[1.0], &mut y).unwrap_err().kind(),
            ErrorKind::Incompatible
        );
        Ok(())
    }

    #[test]
    fn invalid_arrays() {
        let kind = |r: Result<Csr<f64>>| r.unwrap_err().kind();
        assert_eq!(
            kind(Csr::new(1, 2, vec![0, 2], vec![1, 0], vec![1.0, 1.0])),
            ErrorKind::ArgWrong
        );
        assert_eq!(
            kind(Csr::new(1, 2, vec![0, 1], vec![2], vec![1.0])),
            ErrorKind::ArgWrong
        );
        assert_eq!(
            kind(Csr::new(1, 2, vec![1, 1], vec![], vec![])),
            ErrorKind::ArgWrong
        );
    }

    #[test]
    fn grouped_rows_match_row_products() {
        // Runs of 1 to 7 rows with the same columns, so groups of every size and a split run.
        let (mut rowptr, mut cols) = (vec![0], Vec::new());
        for (run, &len) in [1usize, 2, 3, 4, 5, 7, 0, 2].iter().enumerate() {
            for _ in 0..len {
                cols.extend((0..=run as LocalIndex).map(|c| 2 * c));
                rowptr.push(cols.len());
            }
            if len == 0 {
                rowptr.push(cols.len());
            }
        }
        let n = rowptr.len() - 1;
        let values: Vec<f64> = (0..cols.len()).map(|k| 1.0 + k as f64 / 7.0).collect();
        let a = Csr::new(n, 16, rowptr.clone(), cols.clone(), values.clone()).unwrap();
        assert!(a.groups.is_some());
        let x: Vec<f64> = (0..16).map(|c| 0.3 * c as f64 - 1.0).collect();
        let (mut y, mut z) = (vec![1.0; n], vec![1.0; n]);
        a.mult_add(&x, &mut y).unwrap();
        a.mult(&x, &mut z).unwrap();
        for i in 0..n {
            let row = rowptr[i]..rowptr[i + 1];
            let dot = row.fold(0.0, |s, k| s + values[k] * x[cols[k] as usize]);
            assert_eq!((y[i], z[i]), (1.0 + dot, dot), "row {i}");
        }
    }
}
