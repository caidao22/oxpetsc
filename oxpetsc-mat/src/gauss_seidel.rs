//! Symmetric Gauss-Seidel sweeps local to each process.

use crate::node_blocks::multiply;
use crate::{CsrMat, NodeBlocks};
use oxpetsc_core::{ReduceOp, Result, Scalar, ensure, log, log_event};
use oxpetsc_vec::Vector;

/// Symmetric Gauss-Seidel sweeps on each process's diagonal block, a forward then a backward
/// sweep, with the off-process values of `x` updated between sweeps (PETSc's `MatSOR` with
/// `SOR_LOCAL_SYMMETRIC_SWEEP` and relaxation 1). Holds the inverted diagonal of the matrix it
/// was built from, or its inverted node blocks ([`GaussSeidel::with_node_blocks`]).
#[derive(Debug)]
pub struct GaussSeidel<T: Scalar> {
    // The position of each row's diagonal entry, and its inverse.
    diag: Vec<usize>,
    idiag: Vec<T>,
    // Point-block sweeps: the inverted node blocks.
    blocks: Option<NodeBlocks<T>>,
    id: u64,
    state: u64,
}

impl<T: Scalar> GaussSeidel<T> {
    /// Inverts the diagonal of `a`, which must be square.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `a` is not square with equal layouts.
    /// - `ZeroPivot` if a diagonal entry is missing or zero.
    #[track_caller]
    pub fn new(a: &CsrMat<T>) -> Result<Self> {
        ensure!(
            a.rows().same(a.cols()),
            Incompatible,
            "Gauss-Seidel needs a square matrix with equal row and column layouts"
        );
        let d = a.diag_block();
        let mut diag = Vec::with_capacity(d.nrows());
        let mut idiag = Vec::with_capacity(d.nrows());
        let mut bad = None;
        for (i, p) in d.diagonal_positions().into_iter().enumerate() {
            match p {
                Some(k) if d.values()[k] != T::zero() => {
                    diag.push(k);
                    idiag.push(T::one() / d.values()[k]);
                }
                _ => {
                    bad.get_or_insert(i);
                    diag.push(d.rowptr()[i]);
                    idiag.push(T::zero());
                }
            }
        }
        ensure!(
            bad.is_none(),
            ZeroPivot,
            "local row {} has a zero or missing diagonal entry",
            bad.unwrap_or(0)
        );
        Ok(GaussSeidel {
            diag,
            idiag,
            blocks: None,
            id: a.id(),
            state: a.state(),
        })
    }

    /// Point-block Gauss-Seidel: each sweep solves for a node's rows together, with the
    /// inverse of its diagonal block ([`NodeBlocks`]). With one-row nodes on every process, as
    /// [`GaussSeidel::new`]. Collective.
    ///
    /// # Errors
    ///
    /// As [`GaussSeidel::new`] when every node has one row; else `Incompatible` if `a` is not
    /// square with equal layouts.
    #[track_caller]
    pub fn with_node_blocks(a: &CsrMat<T>) -> Result<Self> {
        ensure!(
            a.rows().same(a.cols()),
            Incompatible,
            "Gauss-Seidel needs a square matrix with equal row and column layouts"
        );
        let blocks = NodeBlocks::new(a);
        let several = u64::from(!blocks.is_pointwise());
        if a.comm().all_reduce(several, ReduceOp::Max)? == 0 {
            return Self::new(a);
        }
        Ok(GaussSeidel {
            diag: Vec::new(),
            idiag: Vec::new(),
            blocks: Some(blocks),
            id: a.id(),
            state: a.state(),
        })
    }

    /// Runs `sweeps` symmetric sweeps for `a x = b`, from `x` or from zero if `zero`. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `a` is not the matrix this was built from, unchanged, or the vectors
    ///   do not have its layout.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn sweep(
        &self,
        a: &CsrMat<T>,
        b: &Vector<T>,
        x: &mut Vector<T>,
        zero: bool,
        sweeps: usize,
    ) -> Result<()> {
        ensure!(
            a.id() == self.id && a.state() == self.state,
            Incompatible,
            "Gauss-Seidel sweeps need the matrix they were set up with, unchanged"
        );
        ensure!(
            a.rows().same(b.layout()) && a.rows().same(x.layout()),
            Incompatible,
            "b and x need the layout of the matrix"
        );
        if sweeps == 0 {
            return Ok(());
        }
        let _e = log_event!("MatSOR");
        let n = a.rows().local_size();
        let (b, x) = (b.cpu()?, x.cpu_mut()?);
        let mut t = a.rows().buffer::<T>(n);
        let t = t.cpu_mut()?;
        let parallel = a.comm().size() > 1;
        let mut rest = sweeps;
        if zero {
            self.zero_sweep(a, b, x, t);
            rest -= 1;
        }
        if rest > 0 && parallel {
            let (offd, garray) = (a.offd_block(), a.garray());
            let mut ghosts = a.cols().buffer::<T>(garray.len());
            let mut rhs = a.rows().buffer::<T>(n);
            let rhs = rhs.cpu_mut()?;
            for _ in 0..rest {
                // rhs = b - B x, with the off-process values of x.
                let pending = a.column_sf().bcast_begin(x)?;
                let g = ghosts.cpu_mut()?;
                pending.end(g)?;
                g.iter_mut().for_each(|v| *v = -*v);
                for (i, r) in rhs.iter_mut().enumerate() {
                    let (cols, vals) = offd.row(i);
                    let mut sum = b[i];
                    for (&c, &v) in cols.iter().zip(vals) {
                        sum += v * g[c as usize];
                    }
                    *r = sum;
                }
                self.full_sweep(a, rhs, x, t);
            }
        } else {
            for _ in 0..rest {
                self.full_sweep(a, b, x, t);
            }
        }
        let nnz = a.diag_block().nnz() as f64;
        log::add_flops(2.0 * nnz * sweeps as f64);
        Ok(())
    }

    /// A symmetric sweep from zero, ignoring off-process values: the forward sweep saves
    /// `b - L x` in `t` for the backward one.
    fn zero_sweep(&self, a: &CsrMat<T>, b: &[T], x: &mut [T], t: &mut [T]) {
        if let Some(blocks) = &self.blocks {
            return block_sweep(blocks, a, b, x, t, true);
        }
        let d = a.diag_block();
        let (ptr, cols, vals) = (d.rowptr(), d.col_indices(), d.values());
        for i in 0..self.diag.len() {
            let mut sum = b[i];
            for k in ptr[i]..self.diag[i] {
                sum -= vals[k] * x[cols[k] as usize];
            }
            t[i] = sum;
            x[i] = sum * self.idiag[i];
        }
        for i in (0..self.diag.len()).rev() {
            let mut sum = t[i];
            for k in self.diag[i] + 1..ptr[i + 1] {
                sum -= vals[k] * x[cols[k] as usize];
            }
            x[i] = sum * self.idiag[i];
        }
    }

    /// A symmetric sweep from `x` for the right side `b`.
    fn full_sweep(&self, a: &CsrMat<T>, b: &[T], x: &mut [T], t: &mut [T]) {
        if let Some(blocks) = &self.blocks {
            return block_sweep(blocks, a, b, x, t, false);
        }
        let d = a.diag_block();
        let (ptr, cols, vals) = (d.rowptr(), d.col_indices(), d.values());
        for i in 0..self.diag.len() {
            let mut sum = b[i];
            for k in ptr[i]..self.diag[i] {
                sum -= vals[k] * x[cols[k] as usize];
            }
            t[i] = sum;
            for k in self.diag[i] + 1..ptr[i + 1] {
                sum -= vals[k] * x[cols[k] as usize];
            }
            x[i] = sum * self.idiag[i];
        }
        for i in (0..self.diag.len()).rev() {
            let mut sum = t[i];
            for k in self.diag[i] + 1..ptr[i + 1] {
                sum -= vals[k] * x[cols[k] as usize];
            }
            x[i] = sum * self.idiag[i];
        }
    }
}

/// A symmetric point-block sweep, from zero (ignoring `x` above the diagonal) or from `x`; the
/// forward sweep saves `b - L x` in `t` for the backward one, `L` the blocks below the diagonal.
fn block_sweep<T: Scalar>(
    blocks: &NodeBlocks<T>,
    a: &CsrMat<T>,
    b: &[T],
    x: &mut [T],
    t: &mut [T],
    zero: bool,
) {
    let d = a.diag_block();
    let ptr = blocks.nodes();
    let mut s = Vec::new();
    for n in 0..ptr.len() - 1 {
        let (lo, hi) = (ptr[n], ptr[n + 1]);
        s.clear();
        for i in lo..hi {
            let (cols, vals) = d.row(i);
            let mut sum = b[i];
            let (mut lower, mut upper) = (T::zero(), T::zero());
            for (&c, &v) in cols.iter().zip(vals) {
                let c = c as usize;
                if c < lo {
                    lower += v * x[c];
                } else if c >= hi && !zero {
                    upper += v * x[c];
                }
            }
            sum -= lower;
            t[i] = sum;
            s.push(sum - upper);
        }
        multiply(blocks.inverse(n), &s, &mut x[lo..hi]);
    }
    for n in (0..ptr.len() - 1).rev() {
        let (lo, hi) = (ptr[n], ptr[n + 1]);
        s.clear();
        for (i, &ti) in t.iter().enumerate().take(hi).skip(lo) {
            let (cols, vals) = d.row(i);
            let mut sum = ti;
            for (&c, &v) in cols.iter().zip(vals) {
                if c as usize >= hi {
                    sum -= v * x[c as usize];
                }
            }
            s.push(sum);
        }
        multiply(blocks.inverse(n), &s, &mut x[lo..hi]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MatBuilder;
    use oxpetsc_core::{Comm, ErrorKind};
    use oxpetsc_vec::Layout;

    #[test]
    fn sweeps_converge_and_match_by_hand() -> Result<()> {
        let l = Layout::from_global(&Comm::serial(), 3)?;
        let mut m = MatBuilder::square(&l);
        for i in 0..3 {
            m.add(i, i, 4.0)?;
            if i > 0 {
                m.add(i, i - 1, -1.0)?;
                m.add(i - 1, i, -1.0)?;
            }
        }
        let a = m.assemble()?;
        let gs = GaussSeidel::new(&a)?;
        let b = Vector::from_vec(&l, vec![4.0, 8.0, 4.0])?;
        let mut x = Vector::new(&l);
        // Forward: 1, 9/4, 25/16; backward from b - L x: x2 = 25/16, x1 = (8 + 1 + 25/16)/4,
        // x0 = (4 + x1)/4.
        gs.sweep(&a, &b, &mut x, true, 1)?;
        let x1 = (8.0 + 1.0 + 25.0 / 16.0) / 4.0;
        assert_eq!(x.as_slice(), [(4.0 + x1) / 4.0, x1, 25.0 / 16.0]);
        // The solution is (12, 20, 12) / 7.
        gs.sweep(&a, &b, &mut x, false, 20)?;
        for (v, w) in x
            .as_slice()
            .iter()
            .zip([12.0 / 7.0, 20.0 / 7.0, 12.0 / 7.0])
        {
            assert!((v - w).abs() < 1e-14);
        }
        // From zero and from a zero vector agree bit for bit.
        let (mut y, mut z) = (Vector::new(&l), Vector::new(&l));
        gs.sweep(&a, &b, &mut y, true, 3)?;
        gs.sweep(&a, &b, &mut z, false, 3)?;
        assert_eq!(y.as_slice(), z.as_slice());

        let mut m = MatBuilder::square(&l);
        m.add(0, 1, 1.0)?;
        let r = GaussSeidel::new(&m.assemble()?);
        assert_eq!(r.unwrap_err().kind(), ErrorKind::ZeroPivot);
        Ok(())
    }

    #[test]
    fn block_sweeps_solve_coupled_pairs() -> Result<()> {
        // Four points of two coupled components, the Kronecker product of the 1-D Laplacian
        // [2 -1; -1 2] stencil with [2 -1; -1 2]: nodes of two rows.
        let (points, k) = (4_i64, [[2.0, -1.0], [-1.0, 2.0]]);
        let l = Layout::from_global(&Comm::serial(), 2 * points)?;
        let mut m = MatBuilder::square(&l);
        for p in 0..points {
            for (q, w) in [(p - 1, -1.0), (p, 2.0), (p + 1, -1.0)] {
                if (0..points).contains(&q) {
                    for c in 0..2 {
                        for d in 0..2 {
                            m.add(2 * p + c, 2 * q + d, w * k[c as usize][d as usize])?;
                        }
                    }
                }
            }
        }
        let a = m.assemble()?;
        let gs = GaussSeidel::with_node_blocks(&a)?;
        assert!(gs.blocks.is_some());
        let u: Vec<f64> = (0..2 * points).map(|i| 1.0 + i as f64).collect();
        let u = Vector::from_vec(&l, u)?;
        let mut b = Vector::new(&l);
        a.mult(&u, &mut b)?;
        let mut x = Vector::new(&l);
        gs.sweep(&a, &b, &mut x, true, 60)?;
        for (v, w) in x.as_slice().iter().zip(u.as_slice()) {
            assert!((v - w).abs() < 1e-10, "{v} {w}");
        }
        // One-row nodes give point sweeps.
        let mut m = MatBuilder::square(&l);
        for i in 0..2 * points {
            m.add(i, i, 2.0)?;
        }
        assert!(
            GaussSeidel::with_node_blocks(&m.assemble()?)?
                .blocks
                .is_none()
        );
        Ok(())
    }
}
