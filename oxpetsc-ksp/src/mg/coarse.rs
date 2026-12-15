//! The coarse solve: an LU factorization of the whole coarse matrix on every process (PETSc's
//! `PCREDUNDANT` with `PCLU`), or of the matrix itself on one process. A singular matrix is
//! bordered by a basis `N` of its null space: `[A N; N^T 0]` is nonsingular, and for a
//! consistent right-hand side its solution solves `A x = b` with `N^T x = 0`.

use crate::LocalPc;
use oxpetsc_core::{GlobalIndex, LocalIndex, RealScalar, Result, Scalar, ensure};
use oxpetsc_mat::{Csr, CsrMat};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

pub(crate) struct CoarseLu<T: Scalar> {
    lu: Box<dyn LocalPc<T>>,
    layout: Arc<Layout>,
    // The number of bordering vectors.
    border: usize,
}

impl<T: Scalar> CoarseLu<T> {
    /// Factors `a`, gathered on every process, bordered by the null space `border`: whether
    /// it holds the constants, and other basis vectors. Collective.
    #[track_caller]
    pub fn new(a: &CsrMat<T>, border: Option<&(bool, Vec<Vector<T>>)>) -> Result<Self> {
        let mut lu = factorization::<T>()?;
        let comm = a.comm();
        let layout = a.rows().clone();
        let mut columns = Vec::new();
        if let Some((constant, vectors)) = border {
            let n = layout.global_size() as usize;
            if *constant {
                columns.push(vec![T::one(); n]);
            }
            for v in vectors {
                let mut full = everywhere(v)?;
                // Entries of order one, as those of the constants.
                let big = full.iter().map(|x| x.abs().to_f64()).fold(0.0, f64::max);
                if big > 0.0 {
                    full.iter_mut().for_each(|x| *x /= T::from_f64(big));
                }
                columns.push(full);
            }
        }
        let result = if comm.size() == 1 && columns.is_empty() {
            lu.setup(a.diag_block())
        } else if comm.size() == 1 {
            bordered(a.diag_block(), &columns).and_then(|g| lu.setup(&g))
        } else {
            gather(a)
                .and_then(|g| bordered(&g, &columns))
                .and_then(|g| lu.setup(&g))
        };
        comm.all_ok(result)?;
        Ok(CoarseLu {
            lu,
            layout,
            border: columns.len(),
        })
    }

    /// `x = A^{-1} b`, with `full` as workspace of the global size on more than one process.
    /// Collective.
    pub fn solve(&self, b: &Vector<T>, x: &mut Vector<T>, full: &mut Vec<T>) -> Result<()> {
        let comm = self.layout.comm();
        if comm.size() == 1 && self.border == 0 {
            self.lu.apply(b.cpu()?, x.cpu_mut()?);
            return Ok(());
        }
        let mut rhs = everywhere(b)?;
        let n = rhs.len();
        rhs.resize(n + self.border, T::zero());
        full.resize(n + self.border, T::zero());
        self.lu.apply(&rhs, full);
        let ranges = self.layout.ranges();
        let rank = comm.rank();
        x.cpu_mut()?
            .copy_from_slice(&full[ranges[rank] as usize..ranges[rank + 1] as usize]);
        Ok(())
    }
}

/// The whole vector on every process. Collective.
fn everywhere<T: Scalar>(v: &Vector<T>) -> Result<Vec<T>> {
    let layout = v.layout();
    let comm = layout.comm();
    if comm.size() == 1 {
        return Ok(v.cpu()?.to_vec());
    }
    let ranges = layout.ranges();
    let rank = comm.rank();
    let local = v.cpu()?.to_vec();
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
