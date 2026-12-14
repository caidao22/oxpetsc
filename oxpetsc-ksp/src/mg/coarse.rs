//! The coarse solve: an LU factorization of the whole coarse matrix on every process (PETSc's
//! `PCREDUNDANT` with `PCLU`), or of the matrix itself on one process.

use crate::LocalPc;
use oxpetsc_core::{GlobalIndex, LocalIndex, Result, Scalar, ensure};
use oxpetsc_mat::{Csr, CsrMat};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

pub(crate) struct CoarseLu<T: Scalar> {
    lu: Box<dyn LocalPc<T>>,
    layout: Arc<Layout>,
}

impl<T: Scalar> CoarseLu<T> {
    /// Factors `a`, gathered on every process. Collective.
    #[track_caller]
    pub fn new(a: &CsrMat<T>) -> Result<Self> {
        let mut lu = factorization::<T>()?;
        let comm = a.comm();
        let result = if comm.size() == 1 {
            lu.setup(a.diag_block())
        } else {
            gather(a).and_then(|g| lu.setup(&g))
        };
        comm.all_ok(result)?;
        Ok(CoarseLu {
            lu,
            layout: a.rows().clone(),
        })
    }

    /// `x = A^{-1} b`, with `full` as workspace of the global size on more than one process.
    /// Collective.
    pub fn solve(&self, b: &Vector<T>, x: &mut Vector<T>, full: &mut Vec<T>) -> Result<()> {
        let comm = self.layout.comm();
        if comm.size() == 1 {
            self.lu.apply(b.cpu()?, x.cpu_mut()?);
            return Ok(());
        }
        let ranges = self.layout.ranges();
        let rank = comm.rank();
        let local = b.cpu()?.to_vec();
        let sends = (0..comm.size())
            .filter(|&r| r != rank)
            .map(|r| (r, local.clone()))
            .collect();
        let recvs: Vec<(usize, usize)> = (0..comm.size())
            .filter(|&r| r != rank)
            .map(|r| (r, (ranges[r + 1] - ranges[r]) as usize))
            .collect();
        let parts = comm.exchange(sends, &recvs)?.wait()?;
        let n = self.layout.global_size() as usize;
        let mut rhs = vec![T::zero(); n];
        let at = |r: usize| ranges[r] as usize..ranges[r + 1] as usize;
        rhs[at(rank)].copy_from_slice(b.cpu()?);
        for (&(r, _), part) in recvs.iter().zip(parts) {
            rhs[at(r)].copy_from_slice(&part);
        }
        full.resize(n, T::zero());
        self.lu.apply(&rhs, full);
        x.cpu_mut()?.copy_from_slice(&full[at(rank)]);
        Ok(())
    }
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
