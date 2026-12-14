//! Products of distributed sparse matrices.

use crate::{Csr, CsrMat};
use oxpetsc_core::{GlobalIndex, LocalIndex, Result, Scalar, ensure, log_event};

/// Rows of a matrix owned by other processes, with global column indices.
struct RemoteRows<T> {
    ptr: Vec<usize>,
    cols: Vec<GlobalIndex>,
    vals: Vec<T>,
}

impl<T: Scalar> RemoteRows<T> {
    /// Fetches the rows `rows` of `b`, increasing and owned by other processes. Collective.
    fn fetch(b: &CsrMat<T>, rows: &[GlobalIndex]) -> Result<Self> {
        let comm = b.comm();
        let layout = b.rows();
        let size = comm.size();
        let mut wanted: Vec<Vec<GlobalIndex>> = vec![Vec::new(); size];
        for &r in rows {
            wanted[layout.owner(r).expect("rows have owners")].push(r);
        }
        let counts: Vec<u64> = wanted.iter().map(|w| w.len() as u64).collect();
        let incoming = comm.all_to_all(&counts)?;
        let asks: Vec<(usize, usize)> = (0..size)
            .filter(|&r| incoming[r] > 0)
            .map(|r| (r, incoming[r] as usize))
            .collect();
        let owners: Vec<(usize, usize)> = (0..size)
            .filter(|&r| !wanted[r].is_empty())
            .map(|r| (r, wanted[r].len()))
            .collect();
        let sends = owners
            .iter()
            .map(|&(r, _)| (r, wanted[r].clone()))
            .collect();
        let asked = comm.exchange(sends, &asks)?.wait()?;

        // Each asked row goes back as its length, its global columns, and its values.
        let (rstart, cstart) = (layout.start(), b.cols().start());
        let (bd, bo, bg) = (b.diag_block(), b.offd_block(), b.garray());
        let (mut lens, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for (&(r, _), ids) in asks.iter().zip(&asked) {
            let (mut l, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
            for &id in ids {
                let i = (id - rstart) as usize;
                let (dc, dv) = bd.row(i);
                let (oc, ov) = bo.row(i);
                l.push((dc.len() + oc.len()) as u64);
                c.extend(dc.iter().map(|&k| cstart + k as GlobalIndex));
                c.extend(oc.iter().map(|&k| bg[k as usize]));
                v.extend_from_slice(dv);
                v.extend_from_slice(ov);
            }
            lens.push((r, l));
            cols.push((r, c));
            vals.push((r, v));
        }
        let got = comm.exchange(lens, &owners)?.wait()?;
        let sizes: Vec<(usize, usize)> = owners
            .iter()
            .zip(&got)
            .map(|(&(r, _), l)| (r, l.iter().sum::<u64>() as usize))
            .collect();
        let cols_in = comm.exchange(cols, &sizes)?;
        let vals_in = comm.exchange(vals, &sizes)?;
        // Owners come in rank order, so the rows arrive in the order asked.
        let mut ptr = Vec::with_capacity(rows.len() + 1);
        ptr.push(0);
        for l in got.iter().flatten() {
            ptr.push(ptr.last().copied().unwrap_or(0) + *l as usize);
        }
        Ok(RemoteRows {
            ptr,
            cols: cols_in.wait()?.concat(),
            vals: vals_in.wait()?.concat(),
        })
    }
}

/// Adds `v` to column `k` of a row being formed; `slot` holds each column's place in `row`.
#[inline]
fn add<T: Scalar>(slot: &mut [usize], row: &mut Vec<(usize, T)>, k: usize, v: T) {
    if slot[k] == usize::MAX {
        slot[k] = row.len();
        row.push((k, v));
    } else {
        row[slot[k]].1 += v;
    }
}

impl<T: Scalar> CsrMat<T> {
    /// The product `A B`, with the row layout of `A` and the column layout of `B`. Collective.
    ///
    /// Each process fetches the rows of `B` its off-diagonal columns refer to.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the column layout of `A` is not the row layout of `B`.
    /// - `OutOfRange` if the off-process columns of a process exceed the local index limit.
    /// - `Remote` if that happens on another process.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn matmul(&self, b: &CsrMat<T>) -> Result<CsrMat<T>> {
        ensure!(
            self.cols().same(b.rows()),
            Incompatible,
            "a {}x{} matrix cannot multiply a {}x{} matrix with another row layout",
            self.rows().global_size(),
            self.cols().global_size(),
            b.rows().global_size(),
            b.cols().global_size()
        );
        let _e = log_event!("MatMatMult");
        let remote = RemoteRows::fetch(b, self.garray())?;
        let (cstart, cend) = (b.cols().start(), b.cols().end());
        let nloc = b.cols().local_size();
        let owned = |c: GlobalIndex| (cstart..cend).contains(&c);
        // Columns are numbered 0..nloc for owned ones, then nloc.. for the others, increasing.
        let mut ghosts: Vec<GlobalIndex> = b.garray().to_vec();
        ghosts.extend(remote.cols.iter().copied().filter(|&c| !owned(c)));
        ghosts.sort_unstable();
        ghosts.dedup();
        let ghost = |c: GlobalIndex| nloc + ghosts.binary_search(&c).expect("a ghost column");
        let offd_index: Vec<usize> = b.garray().iter().map(|&c| ghost(c)).collect();
        let remote_index: Vec<usize> = remote
            .cols
            .iter()
            .map(|&c| {
                if owned(c) {
                    (c - cstart) as usize
                } else {
                    ghost(c)
                }
            })
            .collect();

        let n = self.rows().local_size();
        let (ad, ao) = (self.diag_block(), self.offd_block());
        let (bd, bo) = (b.diag_block(), b.offd_block());
        let mut slot = vec![usize::MAX; nloc + ghosts.len()];
        let mut row: Vec<(usize, T)> = Vec::new();
        // Products of sparse operators have about as many entries as their left factor.
        let guess = ad.nnz();
        let mut dptr = Vec::with_capacity(n + 1);
        dptr.push(0);
        let (mut dcol, mut dval) = (Vec::with_capacity(guess), Vec::with_capacity(guess));
        let (mut optr, mut ocol, mut oval) = (vec![0], Vec::new(), Vec::new());
        let mut flops = 0;
        for i in 0..n {
            row.clear();
            let (ac, av) = ad.row(i);
            for (&c, &a) in ac.iter().zip(av) {
                let (dc, dv) = bd.row(c as usize);
                for (&k, &v) in dc.iter().zip(dv) {
                    add(&mut slot, &mut row, k as usize, a * v);
                }
                let (oc, ov) = bo.row(c as usize);
                for (&k, &v) in oc.iter().zip(ov) {
                    add(&mut slot, &mut row, offd_index[k as usize], a * v);
                }
                flops += dc.len() + oc.len();
            }
            let (ac, av) = ao.row(i);
            for (&c, &a) in ac.iter().zip(av) {
                let range = remote.ptr[c as usize]..remote.ptr[c as usize + 1];
                for (&k, &v) in remote_index[range.clone()]
                    .iter()
                    .zip(&remote.vals[range.clone()])
                {
                    add(&mut slot, &mut row, k, a * v);
                }
                flops += range.len();
            }
            row.sort_unstable_by_key(|e| e.0);
            for &(k, v) in &row {
                slot[k] = usize::MAX;
                if k < nloc {
                    dcol.push(k as LocalIndex);
                    dval.push(v);
                } else {
                    ocol.push((k - nloc) as LocalIndex);
                    oval.push(v);
                }
            }
            dptr.push(dcol.len());
            optr.push(ocol.len());
        }
        oxpetsc_core::log::add_flops(2.0 * flops as f64);
        let too_many = ghosts.len() > LocalIndex::MAX as usize;
        self.comm().all_ok(if too_many {
            Err(oxpetsc_core::Error::new(
                oxpetsc_core::ErrorKind::OutOfRange,
                format!(
                    "{} off-process columns exceed the local index limit",
                    ghosts.len()
                ),
            ))
        } else {
            Ok(())
        })?;
        let diag = Csr::from_parts(n, nloc, dptr, dcol, dval);
        let offd = Csr::from_parts(n, ghosts.len(), optr, ocol, oval);
        CsrMat::from_blocks(self.rows().clone(), b.cols().clone(), diag, offd, ghosts)
    }

    /// The Galerkin product `P^T A P` of a square `A`. Collective.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::matmul`] and [`CsrMat::transpose`].
    #[track_caller]
    pub fn ptap(&self, p: &CsrMat<T>) -> Result<CsrMat<T>> {
        let _e = log_event!("MatPtAP");
        p.transpose()?.matmul(&self.matmul(p)?)
    }
}

#[cfg(test)]
mod tests {
    use crate::MatBuilder;
    use oxpetsc_core::{Comm, ErrorKind, Result};
    use oxpetsc_vec::Layout;

    #[test]
    fn products_match_dense() -> Result<()> {
        let comm = Comm::serial();
        let (l3, l2) = (
            Layout::from_global(&comm, 3)?,
            Layout::from_global(&comm, 2)?,
        );
        let mut a = MatBuilder::square(&l3);
        for (i, j, v) in [
            (0, 0, 2.0),
            (0, 1, -1.0),
            (1, 1, 3.0),
            (2, 0, 1.0),
            (2, 2, 4.0),
        ] {
            a.insert(i, j, v)?;
        }
        let a = a.assemble()?;
        let mut p = MatBuilder::new(&l3, &l2)?;
        for (i, j, v) in [(0, 0, 1.0), (1, 0, 0.5), (1, 1, 0.5), (2, 1, 1.0)] {
            p.insert(i, j, v)?;
        }
        let p = p.assemble()?;
        let ap = a.matmul(&p)?;
        assert_eq!(ap.row(0), [(0, 1.5), (1, -0.5)]);
        assert_eq!(ap.row(1), [(0, 1.5), (1, 1.5)]);
        assert_eq!(ap.row(2), [(0, 1.0), (1, 4.0)]);
        let c = a.ptap(&p)?;
        // P^T (A P): rows of P^T are [1 0.5 0] and [0 0.5 1].
        assert_eq!(c.row(0), [(0, 2.25), (1, 0.25)]);
        assert_eq!(c.row(1), [(0, 1.75), (1, 4.75)]);
        assert_eq!(p.matmul(&p).unwrap_err().kind(), ErrorKind::Incompatible);
        Ok(())
    }
}
