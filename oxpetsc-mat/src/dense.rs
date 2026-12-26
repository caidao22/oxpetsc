//! Dense matrices: `DenseMat`, distributed by rows, and the helpers of multigrid's coarse solve.

use crate::Operator;
use oxpetsc_core::{Comm, RealScalar, Result, Scalar, ensure, log};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

/// The concatenation of every process's `local` entries, on every process, in rank order.
/// `counts[r]` is the number of entries of rank `r`. Collective.
fn all_gatherv<T: Scalar>(comm: &Comm, local: &[T], counts: &[usize]) -> Result<Vec<T>> {
    if comm.size() == 1 {
        return Ok(local.to_vec());
    }
    let rank = comm.rank();
    let others = || (0..comm.size()).filter(|&r| r != rank);
    let sends = others().map(|r| (r, local.to_vec())).collect();
    let recvs: Vec<(usize, usize)> = others().map(|r| (r, counts[r])).collect();
    let parts = comm.exchange(sends, &recvs)?.wait()?;
    let mut starts = vec![0; counts.len() + 1];
    for r in 0..counts.len() {
        starts[r + 1] = starts[r] + counts[r];
    }
    let mut whole = vec![T::zero(); starts[counts.len()]];
    whole[starts[rank]..starts[rank + 1]].copy_from_slice(local);
    for (&(r, _), part) in recvs.iter().zip(parts) {
        whole[starts[r]..starts[r + 1]].copy_from_slice(&part);
    }
    Ok(whole)
}

/// This process's rows of a dense matrix, such as the rows of multigrid's coarse inverse, for
/// products `y = M b` with a vector `b` that every process holds whole and `y` in host or CUDA
/// memory. The rows sum in column order in both memories.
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

/// A dense matrix distributed by rows: each process holds its rows of the row layout, in every
/// column, by columns. Products gather the whole vector, so dense matrices suit small and
/// medium sizes (a Schur complement, a reduced model, a coarse operator). With `-device cuda`
/// the vectors and the product are in CUDA memory; the matrix is copied there on first use.
pub struct DenseMat<T: Scalar> {
    rows: Arc<Layout>,
    cols: Arc<Layout>,
    local: DenseRows<T>,
    #[cfg(feature = "cuda")]
    gather: std::sync::Mutex<Option<oxpetsc_vec::DeviceGather<T>>>,
}

impl<T: Scalar> DenseMat<T> {
    /// The matrix whose local rows have entry `(i, j)` (`i` local, `j` global) at
    /// `local[j * m + i]`, with `m` the local row count. Collective only in that every process
    /// must call it.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `local` does not have `m * global columns` entries.
    #[track_caller]
    pub fn new(rows: &Arc<Layout>, cols: &Arc<Layout>, local: Vec<T>) -> Result<Self> {
        let m = DenseRows::new(rows.local_size(), cols.global_size() as usize, local)?;
        Ok(DenseMat {
            rows: rows.clone(),
            cols: cols.clone(),
            local: m,
            #[cfg(feature = "cuda")]
            gather: Default::default(),
        })
    }

    /// The matrix with entry `(i, j)` (global indices) equal to `f(i, j)`, for the rows this
    /// process owns.
    ///
    /// # Errors
    ///
    /// As [`DenseMat::new`].
    #[track_caller]
    pub fn from_fn(
        rows: &Arc<Layout>,
        cols: &Arc<Layout>,
        f: impl Fn(usize, usize) -> T,
    ) -> Result<Self> {
        let (m, n) = (rows.local_size(), cols.global_size() as usize);
        let start = rows.start() as usize;
        let mut v = Vec::with_capacity(m * n);
        for j in 0..n {
            v.extend((0..m).map(|i| f(start + i, j)));
        }
        Self::new(rows, cols, v)
    }

    /// Entry `(i, j)`, with `i` a local row and `j` a global column.
    #[must_use]
    pub fn local_get(&self, i: usize, j: usize) -> T {
        self.local.values[j * self.local.nrows + i]
    }

    /// The whole matrix by columns, `n` by `n` entries, on every process, where `n` is the row
    /// count. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the matrix is not square.
    /// - `Comm` if the communication library fails.
    fn whole(&self) -> Result<Vec<T>> {
        let comm = self.rows.comm();
        let n = self.rows.global_size() as usize;
        ensure!(
            n == self.cols.global_size() as usize,
            Incompatible,
            "a {n} by {} matrix is not square",
            self.cols.global_size()
        );
        let ranges = self.rows.ranges();
        let counts: Vec<usize> = (0..comm.size())
            .map(|r| (ranges[r + 1] - ranges[r]) as usize)
            .collect();
        // By rank, each part by columns of its own rows: reorder to whole columns.
        let sizes: Vec<usize> = counts.iter().map(|&m| m * n).collect();
        let parts = all_gatherv(comm, &self.local.values, &sizes)?;
        let mut whole = vec![T::zero(); n * n];
        let mut at = 0;
        for (r, &m) in counts.iter().enumerate() {
            let first = ranges[r] as usize;
            for j in 0..n {
                whole[j * n + first..j * n + first + m]
                    .copy_from_slice(&parts[at + j * m..at + (j + 1) * m]);
            }
            at += m * n;
        }
        Ok(whole)
    }

    /// Factors the matrix, which must be square: every process gets the whole matrix and factors
    /// it (on the device in CUDA memory, by cuSOLVER). Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the matrix is not square.
    /// - `ZeroPivot` if it is singular.
    /// - `Device` if cuSOLVER fails.
    #[track_caller]
    pub fn lu(&self) -> Result<DenseMatLu<T>> {
        let n = self.rows.global_size() as usize;
        let whole = self.whole()?;
        #[cfg(feature = "cuda")]
        if self.rows.comm().device().cuda().is_some() {
            return Ok(DenseMatLu {
                rows: self.rows.clone(),
                method: LuMethod::Device(Box::new(DenseLu::new(self.rows.comm(), n, &whole)?)),
            });
        }
        Ok(DenseMatLu {
            rows: self.rows.clone(),
            method: LuMethod::Host(HostLu::new(n, whole)?),
        })
    }
}

impl<T: Scalar> Operator<T> for DenseMat<T> {
    fn rows(&self) -> &Arc<Layout> {
        &self.rows
    }

    fn cols(&self) -> &Arc<Layout> {
        &self.cols
    }

    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        ensure!(
            x.layout().global_size() == self.cols.global_size()
                && x.layout().local_size() == self.cols.local_size()
                && y.layout().local_size() == self.rows.local_size()
                && y.layout().global_size() == self.rows.global_size(),
            Incompatible,
            "vectors of other layouts than the dense matrix's"
        );
        #[cfg(feature = "cuda")]
        if y.layout().space() == oxpetsc_core::MemSpace::Cuda {
            let mut slot = self
                .gather
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.is_none() {
                *slot = Some(oxpetsc_vec::DeviceGather::new(&self.cols, 0)?);
            }
            let whole = slot.as_mut().expect("just set").gather(x)?;
            return self.local.apply_device(whole, y);
        }
        let ranges = self.cols.ranges();
        let comm = self.cols.comm();
        let counts: Vec<usize> = (0..comm.size())
            .map(|r| (ranges[r + 1] - ranges[r]) as usize)
            .collect();
        let whole = all_gatherv(comm, x.cpu()?, &counts)?;
        self.local.apply(&whole, y)
    }
}

/// A dense LU factorization (partial pivoting) of a [`DenseMat`], held whole on every process.
pub struct DenseMatLu<T> {
    rows: Arc<Layout>,
    method: LuMethod<T>,
}

enum LuMethod<T> {
    Host(HostLu<T>),
    #[cfg(feature = "cuda")]
    Device(Box<DenseLu<T>>),
}

impl<T: Scalar> DenseMatLu<T> {
    /// Solves `A x = b`. Collective.
    ///
    /// # Errors
    ///
    /// `Incompatible` if the vectors are not of the matrix's row layout.
    #[track_caller]
    pub fn solve(&self, b: &Vector<T>, x: &mut Vector<T>) -> Result<()> {
        ensure!(
            b.layout().global_size() == self.rows.global_size()
                && b.layout().local_size() == self.rows.local_size()
                && x.layout().local_size() == self.rows.local_size(),
            Incompatible,
            "vectors of other layouts than the matrix's"
        );
        let comm = self.rows.comm();
        let offset = self.rows.start() as usize;
        match &self.method {
            LuMethod::Host(lu) => {
                let ranges = self.rows.ranges();
                let counts: Vec<usize> = (0..comm.size())
                    .map(|r| (ranges[r + 1] - ranges[r]) as usize)
                    .collect();
                let mut whole = all_gatherv(comm, b.cpu()?, &counts)?;
                lu.solve(&mut whole);
                x.copy_from_host(&whole[offset..offset + self.rows.local_size()])
            }
            #[cfg(feature = "cuda")]
            LuMethod::Device(lu) => {
                let mut whole = {
                    let mut host = vec![T::zero(); b.layout().local_size()];
                    b.copy_to_host(&mut host)?;
                    let ranges = self.rows.ranges();
                    let counts: Vec<usize> = (0..comm.size())
                        .map(|r| (ranges[r + 1] - ranges[r]) as usize)
                        .collect();
                    all_gatherv(comm, &host, &counts)?
                };
                lu.solve(&whole, offset, x)?;
                whole.clear();
                Ok(())
            }
        }
    }
}

/// LU with partial pivoting of a small dense matrix, on the host.
struct HostLu<T> {
    n: usize,
    // By columns: `L` below the diagonal (unit), `U` on and above.
    lu: Vec<T>,
    perm: Vec<usize>,
}

impl<T: Scalar> HostLu<T> {
    #[track_caller]
    fn new(n: usize, mut a: Vec<T>) -> Result<Self> {
        let mut perm: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let p = (k..n)
                .max_by(|&i, &j| {
                    a[k * n + i]
                        .abs()
                        .to_f64()
                        .total_cmp(&a[k * n + j].abs().to_f64())
                })
                .unwrap_or(k);
            ensure!(
                a[k * n + p].abs().to_f64() > 0.0,
                ZeroPivot,
                "the dense matrix is singular at row {k}"
            );
            if p != k {
                for j in 0..n {
                    a.swap(j * n + k, j * n + p);
                }
                perm.swap(k, p);
            }
            let d = a[k * n + k];
            for i in k + 1..n {
                a[k * n + i] /= d;
            }
            for j in k + 1..n {
                let ukj = a[j * n + k];
                for i in k + 1..n {
                    let lik = a[k * n + i];
                    a[j * n + i] -= lik * ukj;
                }
            }
        }
        Ok(HostLu { n, lu: a, perm })
    }

    /// Overwrites `b` with the solution.
    fn solve(&self, b: &mut [T]) {
        let n = self.n;
        let mut y: Vec<T> = self.perm.iter().map(|&p| b[p]).collect();
        for k in 0..n {
            let yk = y[k];
            for (yi, &l) in y[k + 1..]
                .iter_mut()
                .zip(&self.lu[k * n + k + 1..(k + 1) * n])
            {
                *yi -= l * yk;
            }
        }
        for k in (0..n).rev() {
            y[k] /= self.lu[k * n + k];
            let yk = y[k];
            for (yi, &u) in y[..k].iter_mut().zip(&self.lu[k * n..k * n + k]) {
                *yi -= u * yk;
            }
        }
        b.copy_from_slice(&y);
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

    #[test]
    fn dense_mat_product_and_lu() -> Result<()> {
        let l = Layout::from_global(&Comm::serial(), 3)?;
        let a = DenseMat::<f64>::from_fn(&l, &l, |i, j| {
            [[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]][i][j]
        })?;
        let mut x = Vector::new(&l);
        x.copy_from_host(&[1.0, 2.0, 3.0])?;
        let mut y = Vector::new(&l);
        a.apply(&x, &mut y)?;
        assert_eq!(y.as_slice(), [4.0, 10.0, 14.0]);
        let mut z = Vector::new(&l);
        a.lu()?.solve(&y, &mut z)?;
        for (u, v) in z.as_slice().iter().zip(x.as_slice()) {
            assert!((u - v).abs() < 1e-14);
        }
        Ok(())
    }
}
