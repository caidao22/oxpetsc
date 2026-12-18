//! Dense matrices that every process holds whole or by rows, for multigrid's coarse solve.

use oxpetsc_core::{Comm, Result, Scalar, ensure, log};
use oxpetsc_vec::Vector;

/// This process's rows of a dense matrix, such as the rows of multigrid's coarse inverse, for
/// products `y = M b` with a vector `b` that every process holds whole and `y` in host or CUDA
/// memory. The rows sum in column order in both memories, so the results agree bit for bit.
pub struct DenseRows<T> {
    nrows: usize,
    ncols: usize,
    // By columns, so that device threads, one per row, read consecutive entries.
    values: Vec<T>,
    #[cfg(feature = "cuda")]
    device: crate::cuda::DeviceDense<T>,
}

impl<T: Scalar> DenseRows<T> {
    /// The `nrows` by `ncols` matrix with entry `(i, j)` at `values[j * nrows + i]`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `values` does not have `nrows * ncols` entries.
    #[track_caller]
    pub fn new(nrows: usize, ncols: usize, values: Vec<T>) -> Result<Self> {
        ensure!(
            values.len() == nrows * ncols,
            Incompatible,
            "{} values for a {nrows} by {ncols} matrix",
            values.len()
        );
        Ok(DenseRows {
            nrows,
            ncols,
            values,
            #[cfg(feature = "cuda")]
            device: Default::default(),
        })
    }

    /// `y = M b`, with the matrix copied to the device on first use there.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `b` does not have a value per column or `y` an entry per row.
    /// - `Unsupported` if `y` is in CUDA memory and `T` has no CUDA kernels.
    /// - `Device` if a copy or kernel fails.
    #[track_caller]
    pub fn apply(&self, b: &[T], y: &mut Vector<T>) -> Result<()> {
        ensure!(
            b.len() == self.ncols && y.layout().local_size() == self.nrows,
            Incompatible,
            "a {} by {} matrix cannot multiply {} values into {}",
            self.nrows,
            self.ncols,
            b.len(),
            y.layout().local_size()
        );
        log::add_flops(2.0 * self.values.len() as f64);
        #[cfg(feature = "cuda")]
        if let Some(cuda) = y.comm().device().cuda().cloned() {
            return self.device.apply(&cuda, &self.values, b, y);
        }
        let y = y.cpu_mut()?;
        y.fill(T::zero());
        for (column, &bj) in self.values.chunks_exact(self.nrows.max(1)).zip(b) {
            for (yi, &m) in y.iter_mut().zip(column) {
                *yi += m * bj;
            }
        }
        Ok(())
    }

    /// As [`DenseRows::apply`], with `b` in CUDA memory and `y` there.
    ///
    /// # Errors
    ///
    /// As [`DenseRows::apply`], and `Incompatible` if `y`'s communicator has no CUDA device.
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub fn apply_device(
        &self,
        b: &oxpetsc_vec::cuda::DeviceArray<T>,
        y: &mut Vector<T>,
    ) -> Result<()> {
        ensure!(
            b.len() == self.ncols && y.layout().local_size() == self.nrows,
            Incompatible,
            "a {} by {} matrix cannot multiply {} values into {}",
            self.nrows,
            self.ncols,
            b.len(),
            y.layout().local_size()
        );
        let Some(cuda) = y.comm().device().cuda().cloned() else {
            oxpetsc_core::bail!(Incompatible, "the vector's communicator has no CUDA device");
        };
        log::add_flops(2.0 * self.values.len() as f64);
        self.device.apply_device(&cuda, &self.values, b, y)
    }
}

/// The LU factors of a dense matrix that every process holds whole, factored in CUDA memory by
/// cuSOLVER: multigrid's coarse solve. Each solve takes the whole right-hand side and gives
/// this process's part of the solution.
pub struct DenseLu<T> {
    #[cfg(feature = "cuda")]
    lu: crate::cuda::DevLu<T>,
    _scalar: std::marker::PhantomData<T>,
}

impl<T: Scalar> DenseLu<T> {
    /// Factors the `n` by `n` matrix with entry `(i, j)` at `values[j * n + i]`, on the CUDA
    /// device of `comm`.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `values` does not have `n * n` entries.
    /// - `Unsupported` if `comm` has no CUDA device or `T` is not `f32` or `f64`.
    /// - `ZeroPivot` if the matrix is singular.
    /// - `Device` if cuSOLVER fails.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn new(comm: &Comm, n: usize, values: &[T]) -> Result<Self> {
        ensure!(
            values.len() == n * n,
            Incompatible,
            "{} values for a {n} by {n} matrix",
            values.len()
        );
        #[cfg(feature = "cuda")]
        if let Some(cuda) = comm.device().cuda() {
            return Ok(DenseLu {
                lu: crate::cuda::DevLu::new(cuda, n, values)?,
                _scalar: std::marker::PhantomData,
            });
        }
        oxpetsc_core::bail!(Unsupported, "the dense LU runs in CUDA memory")
    }

    /// Solves with the whole right-hand side `b` and puts the solution's entries
    /// `offset..offset + m` in `y`, of local size `m`.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `b` does not have a value per row or the entries are out of range.
    /// - `Unsupported` if `y` is not in CUDA memory.
    /// - `Device` if a copy or cuSOLVER fails.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn solve(&self, b: &[T], offset: usize, y: &mut Vector<T>) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = y.comm().device().cuda().cloned() {
            return self.lu.solve(&cuda, b, offset, y);
        }
        oxpetsc_core::bail!(Unsupported, "the dense LU runs in CUDA memory")
    }

    /// As [`DenseLu::solve`], with `b` in CUDA memory.
    ///
    /// # Errors
    ///
    /// As [`DenseLu::solve`].
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub fn solve_device(
        &self,
        b: &oxpetsc_vec::cuda::DeviceArray<T>,
        offset: usize,
        y: &mut Vector<T>,
    ) -> Result<()> {
        let Some(cuda) = y.comm().device().cuda().cloned() else {
            oxpetsc_core::bail!(Unsupported, "the dense LU runs in CUDA memory");
        };
        self.lu.solve_device(&cuda, b, offset, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::Comm;
    use oxpetsc_vec::Layout;

    #[test]
    fn rows_by_columns() -> Result<()> {
        let l = Layout::from_global(&Comm::serial(), 2)?;
        // [1 2 3; 4 5 6] by columns.
        let m = DenseRows::new(2, 3, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0])?;
        let mut y = Vector::new(&l);
        m.apply(&[1.0, 0.5, -1.0], &mut y)?;
        assert_eq!(y.as_slice(), [-1.0, 0.5]);
        assert!(m.apply(&[1.0], &mut y).is_err());
        Ok(())
    }
}
