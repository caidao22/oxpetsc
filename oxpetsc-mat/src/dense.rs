//! Dense matrices: `DenseMat`, distributed by rows, and the helpers of multigrid's coarse solve.

use crate::Operator;
use oxpetsc_core::{Comm, RealScalar, Result, Scalar, ensure, log};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

/// Passes the row blocks of a matrix with `p` columns once around the processes, each block
/// to every process: `own` is this process's block (the rows of `ranges`, by columns). `f` is
/// called once per block with its first row, its row count, and its values; the next block is
/// in flight while `f` runs. Collective.
fn ring<T: Scalar>(
    comm: &Comm,
    ranges: &[oxpetsc_core::GlobalIndex],
    p: usize,
    own: &[T],
    mut f: impl FnMut(usize, usize, &[T]) -> Result<()>,
) -> Result<()> {
    let (size, rank) = (comm.size(), comm.rank());
    let rows = |q: usize| (ranges[q + 1] - ranges[q]) as usize;
    let mut held = own.to_vec();
    for step in 0..size {
        // The block held came from `q`; the next one comes from `q - 1`.
        let q = (rank + size - step) % size;
        let pending = if step + 1 < size {
            let from = (rank + size - 1) % size;
            let origin = (q + size - 1) % size;
            let sends = vec![((rank + 1) % size, held.clone())];
            Some(comm.exchange(sends, &[(from, rows(origin) * p)])?)
        } else {
            None
        };
        if rows(q) > 0 {
            f(ranges[q] as usize, rows(q), &held)?;
        }
        if let Some(pending) = pending {
            held = pending.wait()?.swap_remove(0);
        }
    }
    Ok(())
}

/// `c += a b` for `a` of `m` rows and `k` columns and `b` of `k` rows, all by columns: four
/// columns of `c` at a time, so `a` is read a quarter as often; each entry sums in order of `k`.
fn gemm<T: Scalar>(m: usize, k: usize, a: &[T], b: &[T], c: &mut [T]) {
    let mut j = 0;
    for group in c.chunks_mut(4 * m) {
        let w = group.len() / m;
        if w == 4 {
            let (c0, rest) = group.split_at_mut(m);
            let (c1, rest) = rest.split_at_mut(m);
            let (c2, c3) = rest.split_at_mut(m);
            for (kk, acol) in a.chunks_exact(m).enumerate() {
                let bs = [0, 1, 2, 3].map(|t| b[(j + t) * k + kk]);
                for i in 0..m {
                    let x = acol[i];
                    c0[i] += x * bs[0];
                    c1[i] += x * bs[1];
                    c2[i] += x * bs[2];
                    c3[i] += x * bs[3];
                }
            }
        } else {
            for (t, col) in group.chunks_exact_mut(m).enumerate() {
                for (kk, acol) in a.chunks_exact(m).enumerate() {
                    let bv = b[(j + t) * k + kk];
                    for (ci, &x) in col.iter_mut().zip(acol) {
                        *ci += x * bv;
                    }
                }
            }
        }
        j += w;
    }
}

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

    /// `M B` for the `ncols` by `p` matrix `B` that the processes hold by rows (`ranges` are
    /// its row ownership, `own` this process's rows by columns): an `nrows` by `p` matrix. The
    /// blocks of `B` go around a ring, so no process holds more than two at once, and the next
    /// block travels while the current one is multiplied. On the device of `comm`, if it has
    /// one, the product is computed there and stays there. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the row ranges do not cover the columns or `own` has the wrong size.
    /// - `Comm` if the communication library fails.
    /// - `Device` if a copy or kernel fails.
    #[track_caller]
    fn matmul(
        &self,
        comm: &Comm,
        ranges: &[oxpetsc_core::GlobalIndex],
        own: &[T],
        p: usize,
    ) -> Result<DenseRows<T>> {
        let (m, k) = (self.nrows, self.ncols);
        let rank = comm.rank();
        ensure!(
            ranges.last().map(|&e| e as usize) == Some(k)
                && own.len() == (ranges[rank + 1] - ranges[rank]) as usize * p,
            Incompatible,
            "{} values for {p} columns of a matrix of {k} rows",
            own.len()
        );
        log::add_flops(2.0 * (m * k * p) as f64);
        #[cfg(feature = "cuda")]
        if let Some(cuda) = comm.device().cuda() {
            let dc = oxpetsc_vec::cuda::DeviceArray::<T>::zeros(cuda, m * p)?;
            ring(comm, ranges, p, own, |first, kq, block| {
                self.device
                    .gemm_into(cuda, &self.values, first, (m, kq, p), block, &dc)
            })?;
            let (values, device) = self.device.finish_gemm(dc, m * p)?;
            return Ok(DenseRows {
                nrows: m,
                ncols: p,
                values,
                device,
            });
        }
        let mut c = vec![T::zero(); m * p];
        if m > 0 {
            ring(comm, ranges, p, own, |first, kq, block| {
                gemm(
                    m,
                    kq,
                    &self.values[first * m..(first + kq) * m],
                    block,
                    &mut c,
                );
                Ok(())
            })?;
        } else {
            ring(comm, ranges, p, own, |_, _, _| Ok(()))?;
        }
        DenseRows::new(m, p, c)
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

    /// Solves for the `n` by `nrhs` right-hand sides `b`, by columns: the solutions, by columns.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `b` does not have `n * nrhs` entries.
    /// - `Unsupported` if `comm` has no CUDA device.
    /// - `Device` if a copy or cuSOLVER fails.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn solve_many(&self, comm: &Comm, b: &[T], nrhs: usize) -> Result<Vec<T>> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = comm.device().cuda() {
            return self.lu.solve_many(cuda, b, nrhs);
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

    /// The whole matrix by columns, rows by columns entries, on every process. Collective.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    fn whole(&self) -> Result<Vec<T>> {
        let comm = self.rows.comm();
        let n = self.cols.global_size() as usize;
        let total = self.rows.global_size() as usize;
        let ranges = self.rows.ranges();
        let counts: Vec<usize> = (0..comm.size())
            .map(|r| (ranges[r + 1] - ranges[r]) as usize)
            .collect();
        // By rank, each part by columns of its own rows: reorder to whole columns.
        let sizes: Vec<usize> = counts.iter().map(|&m| m * n).collect();
        let parts = all_gatherv(comm, &self.local.values, &sizes)?;
        let mut whole = vec![T::zero(); total * n];
        let mut at = 0;
        for (r, &m) in counts.iter().enumerate() {
            let first = ranges[r] as usize;
            for j in 0..n {
                whole[j * total + first..j * total + first + m]
                    .copy_from_slice(&parts[at + j * m..at + (j + 1) * m]);
            }
            at += m * n;
        }
        Ok(whole)
    }

    /// The transpose `A^T` as a new matrix: its rows are laid out like this matrix's columns and
    /// its columns like its rows. Each process sends every other the block of its rows in that
    /// process's columns. Collective.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    pub fn transpose(&self) -> Result<DenseMat<T>> {
        let comm = self.rows.comm();
        let rank = comm.rank();
        let m = self.local.nrows;
        let total = self.rows.global_size() as usize;
        let n_mine = self.cols.local_size();
        let (rr, cr) = (self.rows.ranges(), self.cols.ranges());
        let others = || (0..comm.size()).filter(|&q| q != rank);
        // My rows in process q's columns are the contiguous columns of the local values.
        let sends = others()
            .map(|q| {
                let (c0, c1) = (cr[q] as usize, cr[q + 1] as usize);
                (q, self.local.values[c0 * m..c1 * m].to_vec())
            })
            .collect();
        let recvs: Vec<(usize, usize)> = others()
            .map(|p| (p, (rr[p + 1] - rr[p]) as usize * n_mine))
            .collect();
        let parts = if recvs.is_empty() {
            Vec::new()
        } else {
            comm.exchange(sends, &recvs)?.wait()?
        };
        let mut out = vec![T::zero(); n_mine * total];
        // The block of rank p, `mp` by `n_mine` by columns, becomes columns of the result.
        let mut place = |p: usize, block: &[T]| {
            let (first, mp) = (rr[p] as usize, (rr[p + 1] - rr[p]) as usize);
            for c in 0..n_mine {
                for i in 0..mp {
                    out[(first + i) * n_mine + c] = block[c * mp + i];
                }
            }
        };
        let c0 = cr[rank] as usize;
        place(rank, &self.local.values[c0 * m..(c0 + n_mine) * m]);
        for (&(p, _), part) in recvs.iter().zip(&parts) {
            place(p, part);
        }
        DenseMat::new(&self.cols, &self.rows, out)
    }

    /// The product `C = A B` as a new matrix, with `C`'s rows laid out like this matrix's and
    /// its columns like `b`'s. The row blocks of `b` go around a ring and every process multiplies
    /// its own rows by each; with
    /// `-device cuda` the product runs on the device and `C` stays there. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if this matrix's column count differs from `b`'s row count.
    /// - `Comm` if the communication library fails.
    /// - `Device` if a copy or kernel fails.
    #[track_caller]
    pub fn matmul(&self, b: &DenseMat<T>) -> Result<DenseMat<T>> {
        ensure!(
            self.cols.global_size() == b.rows.global_size(),
            Incompatible,
            "a matrix with {} columns cannot multiply one with {} rows",
            self.cols.global_size(),
            b.rows.global_size()
        );
        let p = b.cols.global_size() as usize;
        let comm = self.rows.comm();
        Ok(DenseMat {
            rows: self.rows.clone(),
            cols: b.cols.clone(),
            local: self
                .local
                .matmul(comm, b.rows.ranges(), &b.local.values, p)?,
            #[cfg(feature = "cuda")]
            gather: Default::default(),
        })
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
        ensure!(
            n == self.cols.global_size() as usize,
            Incompatible,
            "a {n} by {} matrix is not square",
            self.cols.global_size()
        );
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

    /// Solves `A X = B` for every column of `b`, a matrix of this matrix's row layout, and
    /// returns `X` with the same layouts. On the device all columns go to cuSOLVER in one call;
    /// on the host each column is solved by the factors. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `b`'s rows are not laid out like this matrix's.
    /// - `Comm` if the communication library fails.
    /// - `Device` if a copy or cuSOLVER fails.
    #[track_caller]
    pub fn solve_mat(&self, b: &DenseMat<T>) -> Result<DenseMat<T>> {
        ensure!(
            b.rows.global_size() == self.rows.global_size()
                && b.rows.local_size() == self.rows.local_size(),
            Incompatible,
            "right-hand sides of other row layouts than the matrix's"
        );
        let n = self.rows.global_size() as usize;
        let p = b.cols.global_size() as usize;
        let (offset, m) = (self.rows.start() as usize, self.rows.local_size());
        let mut whole = b.whole()?;
        match &self.method {
            LuMethod::Host(lu) => {
                for col in whole.chunks_exact_mut(n.max(1)) {
                    lu.solve(col);
                }
            }
            #[cfg(feature = "cuda")]
            LuMethod::Device(lu) => {
                whole = lu.solve_many(self.rows.comm(), &whole, p)?;
            }
        }
        let mut local = Vec::with_capacity(m * p);
        for col in whole.chunks_exact(n.max(1)).take(p) {
            local.extend_from_slice(&col[offset..offset + m]);
        }
        DenseMat::new(&self.rows, &b.cols, local)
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

    #[test]
    fn dense_mat_transpose_and_matmul() -> Result<()> {
        let comm = Comm::serial();
        let (l3, l2, l4) = (
            Layout::from_global(&comm, 3)?,
            Layout::from_global(&comm, 2)?,
            Layout::from_global(&comm, 5)?,
        );
        let a = DenseMat::<f64>::from_fn(&l3, &l2, |i, j| (1 + 2 * i + j) as f64)?;
        let b = DenseMat::<f64>::from_fn(&l2, &l4, |i, j| (i as f64) - 3.0 * j as f64)?;
        let at = a.transpose()?;
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(at.local_get(i, j), a.local_get(j, i));
            }
        }
        let c = a.matmul(&b)?;
        for i in 0..3 {
            for j in 0..5 {
                let want: f64 = (0..2).map(|k| a.local_get(i, k) * b.local_get(k, j)).sum();
                assert_eq!(c.local_get(i, j), want);
            }
        }
        // 3 by 2 times 3 by 5 does not fit.
        assert!(a.matmul(&a).is_err());
        Ok(())
    }

    #[test]
    fn dense_lu_solves_for_many_right_hand_sides() -> Result<()> {
        let comm = Comm::serial();
        let (l3, l2) = (
            Layout::from_global(&comm, 3)?,
            Layout::from_global(&comm, 2)?,
        );
        let a = DenseMat::<f64>::from_fn(&l3, &l3, |i, j| {
            [[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]][i][j]
        })?;
        let b = DenseMat::<f64>::from_fn(&l3, &l2, |i, j| (1 + i + 5 * j) as f64)?;
        let x = a.lu()?.solve_mat(&b)?;
        let ax = a.matmul(&x)?;
        for i in 0..3 {
            for j in 0..2 {
                assert!((ax.local_get(i, j) - b.local_get(i, j)).abs() < 1e-13);
            }
        }
        Ok(())
    }
}
