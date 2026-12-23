//! Products of distributed sparse matrices.

use crate::{Csr, CsrMat};
use oxpetsc_core::{GlobalIndex, LocalIndex, ReduceOp, Result, Scalar, ensure, log_event};
use oxpetsc_vec::Layout;
use std::sync::Arc;

/// Rows of a matrix owned by other processes, with global column indices, and the exchange
/// that fetched them.
pub(crate) struct RemoteRows<T> {
    pub(crate) ptr: Vec<usize>,
    pub(crate) cols: Vec<GlobalIndex>,
    pub(crate) vals: Vec<T>,
    // The ranks that ask this process for rows, with the rows they ask.
    asks: Vec<(usize, usize)>,
    asked: Vec<Vec<GlobalIndex>>,
    // The ranks this process asks, with the number of entries each sends.
    sizes: Vec<(usize, usize)>,
    // The number of entries sent to each asking rank.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    sent: Vec<usize>,
    // The asked rows in CUDA memory, for matrices whose blocks are there alone.
    #[cfg(feature = "cuda")]
    gather: Option<crate::cuda::RowGather>,
}

/// The device of `comm` if `T` has CUDA kernels there.
#[cfg(feature = "cuda")]
fn device_of<T: Scalar>(comm: &oxpetsc_core::Comm) -> Option<&Arc<oxpetsc_core::cuda::Cuda>> {
    comm.device()
        .cuda()
        .filter(|_| oxpetsc_vec::cuda::suffix::<T>().is_some())
}

impl<T: Scalar> RemoteRows<T> {
    /// Fetches the rows `rows` of `b`, increasing and owned by other processes. Collective.
    pub(crate) fn fetch(b: &CsrMat<T>, rows: &[GlobalIndex]) -> Result<Self> {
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
        let bg = b.garray();
        let (mut lens, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        let mut sent = Vec::with_capacity(asks.len());
        #[cfg(feature = "cuda")]
        let mut gather = None;
        #[cfg(feature = "cuda")]
        if let Some(cuda) = device_of::<T>(comm).filter(|_| !b.on_host()) {
            // The rows are gathered on the device, columns coded by block.
            let ids: Vec<LocalIndex> = asked
                .iter()
                .flatten()
                .map(|&id| (id - rstart) as LocalIndex)
                .collect();
            let (g, l, codes, v) = crate::cuda::RowGather::new(cuda, b.device_parts(), &ids)?;
            gather = Some(g);
            let (mut row, mut entry) = (0, 0);
            for (&(r, _), ids) in asks.iter().zip(&asked) {
                let l = &l[row..row + ids.len()];
                let n = l.iter().map(|&k| k as usize).sum::<usize>();
                let code = |k: LocalIndex| {
                    if k >= 0 {
                        cstart + k as GlobalIndex
                    } else {
                        bg[(-1 - k) as usize]
                    }
                };
                lens.push((r, l.iter().map(|&k| k as u64).collect()));
                cols.push((
                    r,
                    codes[entry..entry + n].iter().map(|&k| code(k)).collect(),
                ));
                vals.push((r, v[entry..entry + n].to_vec()));
                sent.push(n);
                row += ids.len();
                entry += n;
            }
        }
        if lens.is_empty() && !asks.is_empty() {
            let (bd, bo) = (b.diag_block(), b.offd_block());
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
                sent.push(c.len());
                lens.push((r, l));
                cols.push((r, c));
                vals.push((r, v));
            }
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
            asks,
            asked,
            sizes,
            sent,
            #[cfg(feature = "cuda")]
            gather,
        })
    }

    /// The values of the same rows of `b`, whose pattern is unchanged. Collective.
    pub(crate) fn refetch(&mut self, b: &CsrMat<T>) -> Result<Vec<T>> {
        let rstart = b.rows().start();
        #[cfg(feature = "cuda")]
        if let Some(cuda) = device_of::<T>(b.comm()).filter(|_| !b.on_host()) {
            if self.gather.is_none() {
                let ids: Vec<LocalIndex> = self
                    .asked
                    .iter()
                    .flatten()
                    .map(|&id| (id - rstart) as LocalIndex)
                    .collect();
                self.gather = Some(crate::cuda::RowGather::new(cuda, b.device_parts(), &ids)?.0);
            }
            let g = self.gather.as_ref().expect("made above");
            let mut v = g.values(cuda, b.device_parts())?.into_iter();
            let sends = self
                .asks
                .iter()
                .zip(&self.sent)
                .map(|(&(r, _), &n)| (r, v.by_ref().take(n).collect()))
                .collect();
            return Ok(b.comm().exchange(sends, &self.sizes)?.wait()?.concat());
        }
        let (bd, bo) = (b.diag_block(), b.offd_block());
        let sends = self
            .asks
            .iter()
            .zip(&self.asked)
            .map(|(&(r, _), ids)| {
                let mut v = Vec::new();
                for &id in ids {
                    let i = (id - rstart) as usize;
                    v.extend_from_slice(bd.row(i).1);
                    v.extend_from_slice(bo.row(i).1);
                }
                (r, v)
            })
            .collect();
        Ok(b.comm().exchange(sends, &self.sizes)?.wait()?.concat())
    }
}

/// What a product's pattern depends on: the factors' layouts and patterns.
struct Key {
    layouts: [Arc<Layout>; 3],
    patterns: [u64; 4],
    garrays: [Vec<GlobalIndex>; 2],
}

impl Key {
    fn new<T: Scalar>(a: &CsrMat<T>, b: &CsrMat<T>) -> Self {
        Key {
            layouts: [a.rows().clone(), b.rows().clone(), b.cols().clone()],
            patterns: [
                a.pattern_ids().0,
                a.pattern_ids().1,
                b.pattern_ids().0,
                b.pattern_ids().1,
            ],
            garrays: [a.garray().to_vec(), b.garray().to_vec()],
        }
    }

    fn matches<T: Scalar>(&self, a: &CsrMat<T>, b: &CsrMat<T>) -> bool {
        let new = Key::new(a, b);
        self.layouts
            .iter()
            .zip(&new.layouts)
            .all(|(x, y)| x.same(y))
            && self.patterns == new.patterns
            && self.garrays == new.garrays
    }
}

/// The product `A B` of distributed sparse matrices, kept with what depends only on the
/// factors' patterns, so that new values of the factors recompute it without forming its
/// pattern or fetching remote patterns again (multigrid's Galerkin operators on each Newton
/// step).
pub struct Product<T: Scalar> {
    c: Arc<CsrMat<T>>,
    remote: RemoteRows<T>,
    // Each remote entry's column in the product, owned columns first.
    remote_index: Vec<usize>,
    // Each of B's off-diagonal columns' column in the product.
    offd_index: Vec<usize>,
    // The number of the product's columns, owned and off-process, and each off-diagonal
    // column of the matrix among them (the matrix keeps only the columns with entries).
    columns: usize,
    kept: Vec<usize>,
    key: Key,
    // Multiplications per computation.
    flops: usize,
    // The maps of the product in CUDA memory, made at the first update there.
    #[cfg(feature = "cuda")]
    device: Option<crate::cuda::DeviceProduct<T>>,
}

impl<T: Scalar> Product<T> {
    /// Forms `A B`, as [`CsrMat::matmul`]. Collective.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::matmul`].
    #[track_caller]
    pub fn new(a: &CsrMat<T>, b: &CsrMat<T>) -> Result<Self> {
        a.product(b)
    }

    /// The product.
    pub fn matrix(&self) -> &Arc<CsrMat<T>> {
        &self.c
    }

    /// Recomputes the product for new values of `a` and `b`. With the layouts and patterns of
    /// the last computation, only the values are recomputed and summed into the same pattern.
    /// For matrices in CUDA memory, this happens on the device, and the values are then copied
    /// to the host. With a new layout or pattern, the product is formed anew. The matrix is
    /// changed in place unless it is shared, when it is copied first. Collective.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::matmul`].
    #[track_caller]
    pub fn update(&mut self, a: &CsrMat<T>, b: &CsrMat<T>) -> Result<()> {
        let stale = u64::from(!self.key.matches(a, b));
        if a.comm().all_reduce(stale, ReduceOp::Max)? > 0 {
            *self = a.product(b)?;
            return Ok(());
        }
        let _e = log_event!("MatMatMultNum");
        let remote_values = self.remote.refetch(b)?;
        #[cfg(feature = "cuda")]
        if let Some(cuda) = device_of::<T>(a.comm()) {
            return self.update_device(cuda, a, b, &remote_values);
        }
        let c = Arc::make_mut(&mut self.c);
        let mut acc = vec![T::zero(); self.columns];
        let (ad, ao) = (a.diag_block(), a.offd_block());
        let (bd, bo) = (b.diag_block(), b.offd_block());
        let (cd, co) = c.blocks_mut();
        let (dptr, dcol, dval) = cd.pattern_values_mut();
        let (optr, ocol, oval) = co.pattern_values_mut();
        for i in 0..ad.nrows() {
            let (ac, av) = ad.row(i);
            for (&col, &x) in ac.iter().zip(av) {
                let (dc, dv) = bd.row(col as usize);
                for (&k, &v) in dc.iter().zip(dv) {
                    acc[k as usize] += x * v;
                }
                let (oc, ov) = bo.row(col as usize);
                for (&k, &v) in oc.iter().zip(ov) {
                    acc[self.offd_index[k as usize]] += x * v;
                }
            }
            let (ac, av) = ao.row(i);
            for (&col, &x) in ac.iter().zip(av) {
                let range = self.remote.ptr[col as usize]..self.remote.ptr[col as usize + 1];
                for (&k, &v) in self.remote_index[range.clone()]
                    .iter()
                    .zip(&remote_values[range.clone()])
                {
                    acc[k] += x * v;
                }
            }
            for e in dptr[i]..dptr[i + 1] {
                let k = dcol[e] as usize;
                dval[e] = std::mem::replace(&mut acc[k], T::zero());
            }
            for e in optr[i]..optr[i + 1] {
                let k = self.kept[ocol[e] as usize];
                oval[e] = std::mem::replace(&mut acc[k], T::zero());
            }
        }
        oxpetsc_core::log::add_flops(2.0 * self.flops as f64);
        Ok(())
    }

    /// The values-only update in CUDA memory, with B's remote rows' `remote_values`, summed in
    /// the same order as on the host, so the values agree bit for bit.
    #[cfg(feature = "cuda")]
    fn update_device(
        &mut self,
        cuda: &Arc<oxpetsc_core::cuda::Cuda>,
        a: &CsrMat<T>,
        b: &CsrMat<T>,
        remote_values: &[T],
    ) -> Result<()> {
        let c = Arc::make_mut(&mut self.c);
        let dp = match &mut self.device {
            Some(d) => d,
            slot => slot.insert(crate::cuda::DeviceProduct::new(
                cuda,
                b.cols().local_size(),
                &self.remote.ptr,
                &self.remote_index,
                &self.offd_index,
                &self.kept,
            )?),
        };
        c.device_for_writing(cuda)?;
        dp.values(
            cuda,
            a.device_parts(),
            b.device_parts(),
            c.device_parts(),
            remote_values,
        )?;
        c.device_values_changed();
        oxpetsc_core::log::add_flops(2.0 * self.flops as f64);
        Ok(())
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
        let c = self.product(b)?.c;
        Ok(Arc::try_unwrap(c).unwrap_or_else(|c| (*c).clone()))
    }

    /// The product with what [`Product::update`] needs to recompute it. Collective.
    #[track_caller]
    fn product(&self, b: &CsrMat<T>) -> Result<Product<T>> {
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

        #[cfg(feature = "cuda")]
        if let Some(cuda) = device_of::<T>(self.comm()) {
            return self.product_device(cuda, b, remote, ghosts, remote_index, offd_index);
        }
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
        let columns = nloc + ghosts.len();
        let c = CsrMat::from_blocks(
            self.rows().clone(),
            b.cols().clone(),
            diag,
            offd,
            ghosts.clone(),
        )?;
        let kept = c.garray().iter().map(|&g| ghost(g)).collect();
        // Updates fetch values only, in the same order.
        let remote = RemoteRows {
            cols: Vec::new(),
            vals: Vec::new(),
            ..remote
        };
        Ok(Product {
            c: Arc::new(c),
            remote,
            remote_index,
            offd_index,
            columns,
            kept,
            key: Key::new(self, b),
            flops,
            #[cfg(feature = "cuda")]
            device: None,
        })
    }

    /// The product in CUDA memory: cuSPARSE forms the pattern, and the values are summed as
    /// [`Product::update`] sums them, in the order of A's entries. Collective.
    #[cfg(feature = "cuda")]
    #[track_caller]
    fn product_device(
        &self,
        cuda: &Arc<oxpetsc_core::cuda::Cuda>,
        b: &CsrMat<T>,
        remote: RemoteRows<T>,
        ghosts: Vec<GlobalIndex>,
        remote_index: Vec<usize>,
        offd_index: Vec<usize>,
    ) -> Result<Product<T>> {
        let (cstart, nloc) = (b.cols().start(), b.cols().local_size());
        let ghost = |c: GlobalIndex| nloc + ghosts.binary_search(&c).expect("a ghost column");
        let mut dp = crate::cuda::DeviceProduct::new(
            cuda,
            nloc,
            &remote.ptr,
            &remote_index,
            &offd_index,
            &[],
        )?;
        let built = (|| {
            ensure!(
                ghosts.len() <= LocalIndex::MAX as usize,
                OutOfRange,
                "{} off-process columns exceed the local index limit",
                ghosts.len()
            );
            dp.load_remote(&remote.vals)?;
            let (rows, flops) = crate::cuda::product_rows(
                cuda,
                self.device_parts(),
                b.device_parts(),
                dp.inputs(cstart, &ghosts),
            )?;
            let (copy, shape, garray) =
                crate::cuda::assemble_rows(cuda, &rows, cstart, b.cols().end())?;
            Ok((copy, shape, garray, flops as usize))
        })();
        let (copy, shape, garray, flops) = self.comm().all_ok(built)?;
        let mut c =
            CsrMat::from_device(self.rows().clone(), b.cols().clone(), copy, shape, garray)?;
        let kept: Vec<usize> = c.garray().iter().map(|&g| ghost(g)).collect();
        dp.set_kept(cuda, &kept)?;
        c.device_for_writing(cuda)?;
        dp.values(
            cuda,
            self.device_parts(),
            b.device_parts(),
            c.device_parts(),
            &remote.vals,
        )?;
        oxpetsc_core::log::add_flops(2.0 * flops as f64);
        let remote = RemoteRows {
            cols: Vec::new(),
            vals: Vec::new(),
            ..remote
        };
        Ok(Product {
            c: Arc::new(c),
            remote,
            remote_index,
            offd_index,
            columns: nloc + ghosts.len(),
            kept,
            key: Key::new(self, b),
            flops,
            device: Some(dp),
        })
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
    use super::Product;
    use crate::MatBuilder;
    use oxpetsc_core::{Comm, ErrorKind, Result};
    use oxpetsc_vec::Layout;
    use std::sync::Arc;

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

    #[test]
    fn updates_match_new_products() -> Result<()> {
        let comm = Comm::serial();
        let l = Layout::from_global(&comm, 3)?;
        let build = |entries: &[(i64, i64, f64)]| {
            let mut m = MatBuilder::square(&l);
            for &(i, j, v) in entries {
                m.insert(i, j, v)?;
            }
            m.assemble()
        };
        let mut a = build(&[(0, 0, 2.0), (0, 2, -1.0), (1, 1, 3.0), (2, 0, 1.0)])?;
        let b = build(&[(0, 1, 1.0), (1, 1, 2.0), (2, 0, 4.0), (2, 2, 1.0)])?;
        let mut ab = Product::new(&a, &b)?;
        // New values in the same pattern: only the values are recomputed.
        a.blocks_mut()
            .0
            .values_mut()
            .iter_mut()
            .for_each(|v| *v *= 1.5);
        let (before, id) = (
            Arc::as_ptr(ab.matrix()),
            ab.matrix().diag_block().pattern_id(),
        );
        ab.update(&a, &b)?;
        assert_eq!(Arc::as_ptr(ab.matrix()), before);
        assert_eq!(ab.matrix().diag_block().pattern_id(), id);
        let want = a.matmul(&b)?;
        for i in 0..3 {
            assert_eq!(ab.matrix().row(i), want.row(i));
        }
        // Another pattern forms the product anew.
        let a2 = build(&[(0, 0, 1.0), (1, 2, 2.0), (2, 1, 3.0)])?;
        ab.update(&a2, &b)?;
        let want = a2.matmul(&b)?;
        for i in 0..3 {
            assert_eq!(ab.matrix().row(i), want.row(i));
        }
        Ok(())
    }
}
