//! The coarse solve: an LU factorization of the whole coarse matrix on every process (PETSc's
//! `PCREDUNDANT` with `PCLU`), or of the matrix itself on one process; this process's rows of
//! its inverse, which a device applies in one kernel; or cuSOLVER's dense LU on the device. A
//! singular matrix is bordered by a basis `N` of its null space: `[A N; N^T 0]` is nonsingular,
//! and for a consistent right-hand side its solution solves `A x = b` with `N^T x = 0`.

use super::CoarseSolver;
use crate::LocalPc;
use oxpetsc_core::{GlobalIndex, LocalIndex, MemSpace, RealScalar, Result, Scalar, ensure};
use oxpetsc_mat::{Csr, CsrMat, DenseLu, DenseRows};
use oxpetsc_vec::{Layout, Vector};
use std::borrow::Cow;
use std::sync::Arc;

/// The largest coarse matrix whose inverse is formed by default in CUDA memory.
pub(crate) const INVERSE_ROWS: GlobalIndex = 4096;

pub(crate) struct CoarseLu<T: Scalar> {
    method: Method<T>,
    layout: Arc<Layout>,
    // The number of bordering vectors.
    border: usize,
    // The whole right-hand side in CUDA memory, for the inverse and the dense LU there.
    #[cfg(feature = "cuda")]
    gather: Option<std::sync::Mutex<oxpetsc_vec::DeviceGather<T>>>,
}

enum Method<T: Scalar> {
    Lu(Box<dyn LocalPc<T>>),
    Inverse(DenseRows<T>),
    DenseLu(DenseLu<T>),
}

impl<T: Scalar> CoarseLu<T> {
    /// Factors `a`, gathered on every process, bordered by the null space `border`: whether
    /// it holds the constants, and other basis vectors. `solver` defaults to LU in host memory
    /// and to the inverse in CUDA memory, up to [`INVERSE_ROWS`] rows. Collective.
    #[track_caller]
    pub fn new(
        a: &CsrMat<T>,
        border: Option<&(bool, Vec<Vector<T>>)>,
        solver: Option<CoarseSolver>,
    ) -> Result<Self> {
        let comm = a.comm();
        let layout = a.rows().clone();
        let solver = solver.unwrap_or_else(|| {
            if layout.space() == MemSpace::Cuda && layout.global_size() <= INVERSE_ROWS {
                CoarseSolver::Inverse
            } else {
                CoarseSolver::Lu
            }
        });
        let mut border_columns = Vec::new();
        if let Some((constant, vectors)) = border {
            let n = layout.global_size() as usize;
            if *constant {
                border_columns.push(vec![T::one(); n]);
            }
            for v in vectors {
                let mut full = everywhere(v)?;
                // Entries of order one, as those of the constants.
                let big = full.iter().map(|x| x.abs().to_f64()).fold(0.0, f64::max);
                if big > 0.0 {
                    full.iter_mut().for_each(|x| *x /= T::from_f64(big));
                }
                border_columns.push(full);
            }
        }
        let whole_matrix = || -> Result<Cow<'_, Csr<T>>> {
            Ok(if comm.size() == 1 && border_columns.is_empty() {
                Cow::Borrowed(a.diag_block())
            } else if comm.size() == 1 {
                Cow::Owned(bordered(a.diag_block(), &border_columns)?)
            } else {
                Cow::Owned(bordered(&gather(a)?, &border_columns)?)
            })
        };
        let method = comm.all_ok(whole_matrix().and_then(|matrix| match solver {
            CoarseSolver::Lu => {
                let mut lu = factorization::<T>()?;
                lu.setup(matrix.as_ref())?;
                Ok(Method::Lu(lu))
            }
            CoarseSolver::Inverse => inverse_rows(matrix.as_ref(), &layout).map(Method::Inverse),
            CoarseSolver::DenseLu => {
                let n = matrix.nrows();
                let mut values = vec![T::zero(); n * n];
                for i in 0..n {
                    let (cols, vals) = matrix.row(i);
                    for (&c, &v) in cols.iter().zip(vals) {
                        values[c as usize * n + i] = v;
                    }
                }
                DenseLu::new(comm, n, &values).map(Method::DenseLu)
            }
        }))?;
        let border = border_columns.len();
        #[cfg(feature = "cuda")]
        let gather = match &method {
            _ if layout.space() != MemSpace::Cuda => None,
            Method::Lu(_) => None,
            Method::Inverse(_) => Some(oxpetsc_vec::DeviceGather::new(&layout, 0)?),
            Method::DenseLu(_) => Some(oxpetsc_vec::DeviceGather::new(&layout, border)?),
        };
        Ok(CoarseLu {
            method,
            layout,
            border,
            #[cfg(feature = "cuda")]
            gather: gather.map(std::sync::Mutex::new),
        })
    }

    /// `x = A^{-1} b`, with `full` as workspace of the global size on more than one process.
    /// Collective.
    pub fn solve(&self, b: &Vector<T>, x: &mut Vector<T>, full: &mut Vec<T>) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(gather) = &self.gather {
            let mut gather = gather
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let whole = gather.gather(b)?;
            return match &self.method {
                Method::Inverse(m) => m.apply_device(whole, x),
                Method::DenseLu(lu) => lu.solve_device(whole, self.layout.start() as usize, x),
                Method::Lu(_) => unreachable!("the gather serves the device methods"),
            };
        }
        let comm = self.layout.comm();
        let host = self.layout.space() == MemSpace::Host;
        match &self.method {
            Method::Lu(lu) if host && comm.size() == 1 && self.border == 0 => {
                lu.apply(b.cpu()?, x.cpu_mut()?);
                Ok(())
            }
            Method::Lu(lu) => {
                let mut rhs = everywhere(b)?;
                let n = rhs.len();
                rhs.resize(n + self.border, T::zero());
                full.resize(n + self.border, T::zero());
                lu.apply(&rhs, full);
                let ranges = self.layout.ranges();
                let rank = comm.rank();
                x.copy_from_host(&full[ranges[rank] as usize..ranges[rank + 1] as usize])
            }
            Method::Inverse(m) => m.apply(&everywhere(b)?, x),
            Method::DenseLu(lu) => {
                let mut rhs = everywhere(b)?;
                rhs.resize(rhs.len() + self.border, T::zero());
                lu.solve(&rhs, self.layout.start() as usize, x)
            }
        }
    }
}

/// This process's rows of the inverse of `a`, the whole (possibly bordered) coarse matrix,
/// in the columns of the unbordered matrix: row `i` of `A^{-1}` solves `A^T y = e_i`.
#[cfg(feature = "faer")]
#[track_caller]
fn inverse_rows<T: Scalar>(a: &Csr<T>, layout: &Layout) -> Result<DenseRows<T>> {
    let mut lu = crate::Direct::new(crate::Factorization::Lu);
    lu.setup(a)?;
    let bordered_size = a.nrows();
    let global = layout.global_size() as usize;
    let (start, nloc) = (layout.start() as usize, layout.local_size());
    let mut values = vec![T::zero(); nloc * global];
    let (mut e, mut y) = (
        vec![T::zero(); bordered_size],
        vec![T::zero(); bordered_size],
    );
    for i in 0..nloc {
        e[start + i] = T::one();
        lu.apply_transpose(&e, &mut y);
        e[start + i] = T::zero();
        for (j, &v) in y[..global].iter().enumerate() {
            values[j * nloc + i] = v;
        }
    }
    DenseRows::new(nloc, global, values)
}

#[cfg(not(feature = "faer"))]
#[track_caller]
fn inverse_rows<T: Scalar>(_: &Csr<T>, _: &Layout) -> Result<DenseRows<T>> {
    oxpetsc_core::bail!(
        Unsupported,
        "the multigrid coarse inverse needs oxpetsc built with the faer feature"
    )
}

/// The whole vector on every process. Collective.
fn everywhere<T: Scalar>(v: &Vector<T>) -> Result<Vec<T>> {
    let layout = v.layout();
    let comm = layout.comm();
    let local = v.host_view().to_vec();
    if comm.size() == 1 {
        return Ok(local);
    }
    let ranges = layout.ranges();
    let rank = comm.rank();
    let sends = (0..comm.size())
        .filter(|&r| r != rank)
        .map(|r| (r, local.clone()))
        .collect();
    let recvs: Vec<(usize, usize)> = (0..comm.size())
        .filter(|&r| r != rank)
        .map(|r| (r, (ranges[r + 1] - ranges[r]) as usize))
        .collect();
    let parts = comm.exchange(sends, &recvs)?.wait()?;
    let mut full = vec![T::zero(); layout.global_size() as usize];
    let at = |r: usize| ranges[r] as usize..ranges[r + 1] as usize;
    full[at(rank)].copy_from_slice(&local);
    for (&(r, _), part) in recvs.iter().zip(parts) {
        full[at(r)].copy_from_slice(&part);
    }
    Ok(full)
}

/// `[A N; N^T 0]` for the columns `N`, each of `A`'s size.
#[track_caller]
fn bordered<T: Scalar>(a: &Csr<T>, columns: &[Vec<T>]) -> Result<Csr<T>> {
    let (n, k) = (a.nrows(), columns.len());
    ensure!(
        n + k <= LocalIndex::MAX as usize,
        OutOfRange,
        "the bordered coarse matrix of size {} is too large",
        n + k
    );
    let mut rowptr = Vec::with_capacity(n + k + 1);
    let mut cols = Vec::with_capacity(a.nnz() + 2 * n * k);
    let mut vals = Vec::with_capacity(a.nnz() + 2 * n * k);
    rowptr.push(0);
    for i in 0..n {
        let (c, v) = a.row(i);
        cols.extend_from_slice(c);
        vals.extend_from_slice(v);
        for (j, col) in columns.iter().enumerate() {
            cols.push((n + j) as LocalIndex);
            vals.push(col[i]);
        }
        rowptr.push(cols.len());
    }
    for col in columns {
        cols.extend((0..n).map(|c| c as LocalIndex));
        vals.extend_from_slice(col);
        rowptr.push(cols.len());
    }
    Csr::new(n + k, n + k, rowptr, cols, vals)
}

#[cfg(feature = "faer")]
fn factorization<T: Scalar>() -> Result<Box<dyn LocalPc<T>>> {
    Ok(Box::new(crate::Direct::new(crate::Factorization::Lu)))
}

#[cfg(not(feature = "faer"))]
#[track_caller]
fn factorization<T: Scalar>() -> Result<Box<dyn LocalPc<T>>> {
    oxpetsc_core::bail!(
        Unsupported,
        "the multigrid coarse solve needs oxpetsc built with the faer feature"
    )
}

/// `data` addressed to each of `ranks`.
fn to_all<D: Clone>(ranks: &[usize], data: &[D]) -> Vec<(usize, Vec<D>)> {
    ranks.iter().map(|&r| (r, data.to_vec())).collect()
}

/// The whole matrix on every process, rows in global order.
#[track_caller]
fn gather<T: Scalar>(a: &CsrMat<T>) -> Result<Csr<T>> {
    let comm = a.comm();
    let (rank, size) = (comm.rank(), comm.size());
    let n = a.rows().global_size();
    ensure!(
        n <= LocalIndex::MAX as GlobalIndex,
        OutOfRange,
        "the coarse matrix of size {n} is too large to gather"
    );
    let (mut lens, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..a.rows().local_size() {
        let row = a.row(i);
        lens.push(row.len() as u64);
        cols.extend(row.iter().map(|e| e.0));
        vals.extend(row.iter().map(|e| e.1));
    }
    let nnz = comm.all_gather(cols.len() as u64)?;
    let ranges = a.rows().ranges();
    let others: Vec<usize> = (0..size).filter(|&r| r != rank).collect();
    let rows_in: Vec<(usize, usize)> = others
        .iter()
        .map(|&r| (r, (ranges[r + 1] - ranges[r]) as usize))
        .collect();
    let nnz_in: Vec<(usize, usize)> = others.iter().map(|&r| (r, nnz[r] as usize)).collect();
    let lens_x = comm.exchange(to_all(&others, &lens), &rows_in)?;
    let cols_x = comm.exchange(to_all(&others, &cols), &nnz_in)?;
    let vals_x = comm.exchange(to_all(&others, &vals), &nnz_in)?;
    let (lens_r, cols_r, vals_r) = (lens_x.wait()?, cols_x.wait()?, vals_x.wait()?);
    let mut parts: Vec<(Vec<u64>, Vec<GlobalIndex>, Vec<T>)> = Vec::with_capacity(size);
    let mut received = lens_r.into_iter().zip(cols_r).zip(vals_r);
    for r in 0..size {
        if r == rank {
            parts.push((lens.clone(), cols.clone(), vals.clone()));
        } else {
            let ((l, c), v) = received.next().expect("one message from each process");
            parts.push((l, c, v));
        }
    }
    let mut rowptr = vec![0];
    let (mut gc, mut gv) = (Vec::new(), Vec::new());
    for (l, c, v) in parts {
        for len in l {
            rowptr.push(rowptr.last().copied().unwrap_or(0) + len as usize);
        }
        gc.extend(c.into_iter().map(|c| c as LocalIndex));
        gv.extend(v);
    }
    Csr::new(n as usize, n as usize, rowptr, gc, gv)
}
