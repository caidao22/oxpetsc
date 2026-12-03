//! Sequential compressed sparse row storage.

use oxpetsc_core::{LocalIndex, Result, Scalar, ensure};

/// A sequential sparse matrix in compressed sparse row form.
///
/// Row `i` holds the column indices `col_indices()[rowptr()[i]..rowptr()[i + 1]]`, strictly
/// increasing, and the matching values.
#[derive(Clone, Debug, PartialEq)]
pub struct Csr<T> {
    nrows: usize,
    ncols: usize,
    rowptr: Vec<usize>,
    cols: Vec<LocalIndex>,
    values: Vec<T>,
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
        Ok(Csr {
            nrows,
            ncols,
            rowptr,
            cols,
            values,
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
        debug_assert!(Csr::new(nrows, ncols, rowptr.clone(), cols.clone(), values.clone()).is_ok());
        Csr {
            nrows,
            ncols,
            rowptr,
            cols,
            values,
        }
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

    /// The values of all rows, for writing. The sparsity pattern cannot change.
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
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
        for (yi, w) in y.iter_mut().zip(self.rowptr.windows(2)) {
            *yi = self.dot(w[0], w[1], x);
        }
    }

    pub(crate) fn mult_add_unchecked(&self, x: &[T], y: &mut [T]) {
        for (yi, w) in y.iter_mut().zip(self.rowptr.windows(2)) {
            *yi += self.dot(w[0], w[1], x);
        }
    }

    /// `y[i] += (A x)[i]` for the given rows only.
    pub(crate) fn mult_add_rows_unchecked(&self, rows: &[usize], x: &[T], y: &mut [T]) {
        for &i in rows {
            y[i] += self.dot(self.rowptr[i], self.rowptr[i + 1], x);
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
}
