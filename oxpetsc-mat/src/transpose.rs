//! Repeated transposes of matrices with one sparsity pattern.

use crate::CsrMat;
use oxpetsc_core::{GlobalIndex, LocalIndex, Result, Scalar, ensure, log_event};

/// The transpose of a matrix whose values change but whose pattern does not, as for a Jacobian
/// formed again at each step. The first transpose assembles the pattern and finds where each
/// entry goes; later ones move values, with one message per neighboring process.
///
/// # Examples
///
/// ```
/// use oxpetsc_core::Comm;
/// use oxpetsc_mat::{MatBuilder, Transposer};
/// use oxpetsc_vec::Layout;
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let layout = Layout::from_global(&Comm::serial(), 2)?;
/// let mut b = MatBuilder::square(&layout);
/// b.insert(0, 1, 2.0)?;
/// b.insert(1, 1, 3.0)?;
/// let mut a = b.assemble()?;
/// let mut t = Transposer::new(&a)?;
/// assert_eq!(t.matrix().row(1), vec![(0, 2.0), (1, 3.0)]);
/// a.scale(2.0);
/// assert_eq!(t.update(&a)?.row(1), vec![(0, 4.0), (1, 6.0)]);
/// # Ok(())
/// # }
/// ```
pub struct Transposer<T: Scalar> {
    out: CsrMat<T>,
    source: (u64, usize, usize),
    // The position in the transpose's diagonal block of each diagonal entry of the source.
    diag_pos: Vec<usize>,
    // Per destination rank, the source's off-diagonal entries it receives, in order.
    send: Vec<(usize, Vec<usize>)>,
    // Per source rank, the positions in the transpose's off-diagonal block of what it sends.
    recv: Vec<(usize, Vec<usize>)>,
    // For each entry of the transpose's diagonal block, its source entry, in CUDA memory.
    #[cfg(feature = "cuda")]
    inverse: Option<oxpetsc_vec::cuda::DeviceArray<u64>>,
}

impl<T: Scalar> Transposer<T> {
    /// The transpose of `a`, and the plan for later values. Collective.
    ///
    /// # Errors
    ///
    /// Errors of [`CsrMat::transpose`] and the communication library.
    pub fn new(a: &CsrMat<T>) -> Result<Self> {
        let out = a.transpose()?;
        let (rows, cols) = (a.rows(), a.cols());
        let (rstart, cstart) = (rows.start(), cols.start());
        let comm = a.comm();
        let find = |blk: &crate::Csr<T>, row: usize, col: LocalIndex| {
            let (cs, _) = blk.row(row);
            blk.rowptr()[row]
                + cs.binary_search(&col)
                    .expect("the transpose has every entry")
        };
        let (dg, og) = (a.diag_block(), a.offd_block());
        let mut diag_pos = Vec::with_capacity(dg.nnz());
        let mut by_rank: Vec<Vec<usize>> = vec![Vec::new(); comm.size()];
        let mut pairs: Vec<Vec<GlobalIndex>> = vec![Vec::new(); comm.size()];
        for i in 0..rows.local_size() {
            let (dc, _) = dg.row(i);
            for &c in dc {
                diag_pos.push(find(out.diag_block(), c as usize, i as LocalIndex));
            }
            let start = og.rowptr()[i];
            let (oc, _) = og.row(i);
            for (k, &c) in oc.iter().enumerate() {
                let gc = a.garray()[c as usize];
                let r = cols.owner(gc).expect("columns have owners");
                by_rank[r].push(start + k);
                pairs[r].extend([gc, rstart + i as GlobalIndex]);
            }
        }
        let counts: Vec<u64> = pairs.iter().map(|p| p.len() as u64).collect();
        let incoming = comm.all_to_all(&counts)?;
        let sends: Vec<(usize, Vec<GlobalIndex>)> = pairs
            .into_iter()
            .enumerate()
            .filter(|(_, p)| !p.is_empty())
            .collect();
        let recvs: Vec<(usize, usize)> = incoming
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(r, &n)| (r, n as usize))
            .collect();
        let received = comm.exchange(sends, &recvs)?.wait()?;
        let ob = out.offd_block();
        let mut recv = Vec::with_capacity(recvs.len());
        for (&(r, _), data) in recvs.iter().zip(received) {
            let pos = data
                .chunks_exact(2)
                .map(|p| {
                    let row = (p[0] - cstart) as usize;
                    let col =
                        out.garray().binary_search(&p[1]).expect("a ghost column") as LocalIndex;
                    find(ob, row, col)
                })
                .collect();
            recv.push((r, pos));
        }
        let send = by_rank
            .into_iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .collect();
        Ok(Transposer {
            out,
            source: (a.id(), dg.nnz(), og.nnz()),
            diag_pos,
            send,
            recv,
            #[cfg(feature = "cuda")]
            inverse: None,
        })
    }

    /// The transpose.
    pub fn matrix(&self) -> &CsrMat<T> {
        &self.out
    }

    /// The transpose of `a`, the matrix the plan was made from, with new values. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `a` is not that matrix.
    /// - `Comm` if the communication library fails.
    pub fn update(&mut self, a: &CsrMat<T>) -> Result<&CsrMat<T>> {
        let _e = log_event!("MatTranspose");
        let [dnnz, onnz] = a.block_nnz();
        ensure!(
            self.source == (a.id(), dnnz, onnz),
            Incompatible,
            "a transpose plan applies to the matrix it was made from"
        );
        // Values that only CUDA memory holds move there, if no entry goes to another process.
        #[cfg(feature = "cuda")]
        if self.send.is_empty() && self.recv.is_empty() && !a.on_host() {
            if let Some(cuda) = a.comm().device().cuda() {
                if oxpetsc_vec::cuda::suffix::<T>().is_some() {
                    if self.inverse.is_none() {
                        let mut inv = vec![0u64; self.diag_pos.len()];
                        for (k, &p) in self.diag_pos.iter().enumerate() {
                            inv[p] = k as u64;
                        }
                        self.inverse = Some(oxpetsc_vec::cuda::DeviceArray::from_host(cuda, &inv)?);
                    }
                    let inv = self.inverse.as_ref().expect("made above");
                    self.out.with_device_values_mut(|d, _| {
                        // SAFETY: d.values holds one entry per source, each below the
                        // diagonal block's entries.
                        unsafe { a.gather_device_values(inv, d.values) }
                    })?;
                    return Ok(&self.out);
                }
            }
        }
        let (dg, og) = (a.diag_block(), a.offd_block());
        let sends: Vec<(usize, Vec<T>)> = self
            .send
            .iter()
            .map(|(r, ks)| (*r, ks.iter().map(|&k| og.values()[k]).collect()))
            .collect();
        let recvs: Vec<(usize, usize)> = self.recv.iter().map(|(r, p)| (*r, p.len())).collect();
        let exchange = a.comm().exchange(sends, &recvs)?;
        let (od, oo) = self.out.blocks_mut();
        let dv = od.values_mut();
        for (&v, &p) in dg.values().iter().zip(&self.diag_pos) {
            dv[p] = v;
        }
        let ov = oo.values_mut();
        for ((_, pos), data) in self.recv.iter().zip(exchange.wait()?) {
            for (&p, v) in pos.iter().zip(data) {
                ov[p] = v;
            }
        }
        Ok(&self.out)
    }
}
