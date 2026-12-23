//! Overlapping subdomains of distributed matrices, for additive Schwarz.

use crate::product::RemoteRows;
use crate::{Csr, CsrMat};
use oxpetsc_core::{GlobalIndex, LocalIndex, ReduceOp, Result, Scalar, ensure, log_event};
use oxpetsc_vec::{Layout, Sf};
use std::ops::Range;
use std::sync::Arc;
#[cfg(feature = "cuda")]
use {oxpetsc_vec::Vector, oxpetsc_vec::cuda::KernelArg};

/// A process's overlapping subdomain of a square distributed matrix: its owned rows grown by
/// `levels` steps of the matrix graph (PETSc's `MatIncreaseOverlap`), and the submatrix on
/// those rows and columns, in increasing global order (PETSc's `MatCreateSubMatrices`).
///
/// [`Overlap::update`] takes new values and, while the patterns stay, refetches only the
/// values of the rows owned by other processes. The subdomain matrix then keeps its
/// [`Csr::pattern_id`], so factorizations keep their analysis.
pub struct Overlap<T: Scalar> {
    levels: usize,
    indices: Vec<GlobalIndex>,
    owned: Range<usize>,
    matrix: Csr<T>,
    // The source of each subdomain entry in the diagonal block's values, then the
    // off-diagonal block's, then the fetched rows'.
    src: Vec<usize>,
    remote: RemoteRows<T>,
    // Leaves: the subdomain indices owned by other processes, in order.
    sf: Sf,
    // What the subdomain depends on: the layout, the block patterns, and the ghost columns.
    layout: Arc<Layout>,
    patterns: (u64, u64),
    garray: Vec<GlobalIndex>,
    // The leaves and message buffers of restrictions and prolongations in CUDA memory.
    #[cfg(feature = "cuda")]
    device: std::sync::Mutex<Option<DeviceLeaves<T>>>,
    // The subdomain matrix in CUDA memory, made on first use.
    #[cfg(feature = "cuda")]
    sub: Option<DeviceSub<T>>,
}

#[cfg(feature = "cuda")]
struct DeviceLeaves<T> {
    leaves: oxpetsc_vec::cuda::DeviceArray<T>,
    buffers: oxpetsc_vec::SfDeviceBuffers<T>,
}

/// The subdomain matrix on one process in CUDA memory, the sources of its values, and the
/// fetched rows' values.
#[cfg(feature = "cuda")]
struct DeviceSub<T: Scalar> {
    matrix: CsrMat<T>,
    src: oxpetsc_vec::cuda::DeviceArray<u64>,
    fetched: oxpetsc_vec::cuda::DeviceArray<T>,
}

impl<T: Scalar> Overlap<T> {
    /// The subdomain of the owned rows of `a` grown by `levels` steps: each step adds the
    /// columns of the rows already in. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `a` is not square with equal row and column layouts.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn new(a: &CsrMat<T>, levels: usize) -> Result<Self> {
        ensure!(
            a.rows().same(a.cols()),
            Incompatible,
            "an overlap needs a square matrix with equal row and column layouts"
        );
        let _e = log_event!("MatIncreaseOvlp");
        let layout = a.rows().clone();
        let (rstart, n) = (layout.start(), layout.local_size());
        let rend = rstart + n as GlobalIndex;
        let owned = |g: GlobalIndex| (rstart..rend).contains(&g);
        // The indices owned by other processes, increasing, grown one step at a time.
        let mut remote: Vec<GlobalIndex> = if levels > 0 {
            a.garray().to_vec()
        } else {
            Vec::new()
        };
        let mut frontier = remote.clone();
        for _ in 1..levels {
            let rows = RemoteRows::fetch(a, &frontier)?;
            let mut new: Vec<GlobalIndex> = rows
                .cols
                .iter()
                .copied()
                .filter(|&g| !owned(g) && remote.binary_search(&g).is_err())
                .collect();
            new.sort_unstable();
            new.dedup();
            remote.extend_from_slice(&new);
            remote.sort_unstable();
            frontier = new;
        }
        let rows = RemoteRows::fetch(a, &remote)?;
        let below = remote.partition_point(|&g| g < rstart);
        let mut indices = Vec::with_capacity(remote.len() + n);
        indices.extend_from_slice(&remote[..below]);
        indices.extend((0..n).map(|i| rstart + i as GlobalIndex));
        indices.extend_from_slice(&remote[below..]);
        let position = |g: GlobalIndex| -> Option<usize> {
            if owned(g) {
                Some(below + (g - rstart) as usize)
            } else {
                remote
                    .binary_search(&g)
                    .ok()
                    .map(|k| if k < below { k } else { k + n })
            }
        };

        let (diag, offd) = (a.diag_block(), a.offd_block());
        let garray = a.garray();
        // Each off-diagonal column's subdomain position, if it is in the subdomain.
        let offd_pos: Vec<Option<usize>> = garray.iter().map(|&g| position(g)).collect();
        let (nd, no) = (diag.nnz(), offd.nnz());
        let (mut rowptr, mut cols, mut src) = (vec![0], Vec::new(), Vec::new());
        let mut row: Vec<(usize, usize)> = Vec::new();
        for (k, &g) in indices.iter().enumerate() {
            row.clear();
            if owned(g) {
                let i = (g - rstart) as usize;
                let (dc, _) = diag.row(i);
                let d0 = diag.rowptr()[i];
                row.extend(
                    dc.iter()
                        .enumerate()
                        .map(|(e, &c)| (below + c as usize, d0 + e)),
                );
                let (oc, _) = offd.row(i);
                let o0 = offd.rowptr()[i];
                row.extend(
                    oc.iter()
                        .enumerate()
                        .filter_map(|(e, &c)| offd_pos[c as usize].map(|p| (p, nd + o0 + e))),
                );
            } else {
                let r = if k < below { k } else { k - n };
                let (start, end) = (rows.ptr[r], rows.ptr[r + 1]);
                row.extend(
                    (start..end).filter_map(|e| position(rows.cols[e]).map(|p| (p, nd + no + e))),
                );
            }
            row.sort_unstable_by_key(|e| e.0);
            cols.extend(row.iter().map(|e| e.0 as LocalIndex));
            src.extend(row.iter().map(|e| e.1));
            rowptr.push(cols.len());
        }
        let m = indices.len();
        let values = vec![T::zero(); src.len()];
        let sf = Sf::from_global_indices(&layout, &remote)?;
        let mut overlap = Overlap {
            levels,
            indices,
            owned: below..below + n,
            matrix: Csr::from_parts(m, m, rowptr, cols, values),
            src,
            remote: rows,
            sf,
            layout,
            patterns: a.pattern_ids(),
            garray: garray.to_vec(),
            #[cfg(feature = "cuda")]
            device: std::sync::Mutex::new(None),
            #[cfg(feature = "cuda")]
            sub: None,
        };
        let fetched = std::mem::take(&mut overlap.remote.vals);
        overlap.fill(a, &fetched);
        overlap.remote.vals = fetched;
        Ok(overlap)
    }

    /// Takes the values of `a`. With the layout and patterns of the last setup on every
    /// process, only the values are fetched again, and the subdomain matrix keeps its pattern.
    /// Otherwise the subdomain is built anew. Collective.
    ///
    /// # Errors
    ///
    /// As [`Overlap::new`].
    #[track_caller]
    pub fn update(&mut self, a: &CsrMat<T>) -> Result<()> {
        let same = a.rows().same(&self.layout)
            && a.pattern_ids() == self.patterns
            && a.garray() == self.garray.as_slice();
        if a.comm().all_reduce(u64::from(!same), ReduceOp::Max)? > 0 {
            *self = Overlap::new(a, self.levels)?;
            return Ok(());
        }
        let _e = log_event!("MatCreateSubMats");
        let fetched = self.remote.refetch(a)?;
        self.fill(a, &fetched);
        #[cfg(feature = "cuda")]
        {
            self.sub = None;
        }
        Ok(())
    }

    /// As [`Overlap::update`], for a matrix in CUDA memory: the subdomain matrix there
    /// ([`Overlap::device_matrix`]) takes the values on the device, and only the fetched rows'
    /// values pass through the host. [`Overlap::matrix`] keeps the values of the last host
    /// update. Collective.
    ///
    /// # Errors
    ///
    /// As [`Overlap::update`], and `Device` if a copy or kernel fails.
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub fn update_device(&mut self, a: &CsrMat<T>) -> Result<()> {
        if self.sub.is_none() {
            return self.update(a);
        }
        let same = a.rows().same(&self.layout)
            && a.pattern_ids() == self.patterns
            && a.garray() == self.garray.as_slice();
        if a.comm().all_reduce(u64::from(!same), ReduceOp::Max)? > 0 {
            *self = Overlap::new(a, self.levels)?;
            return Ok(());
        }
        let _e = log_event!("MatCreateSubMats");
        let fetched = self.remote.refetch(a)?;
        let sub = self.sub.as_mut().expect("checked above");
        sub.fetched.copy_from_host(&fetched)?;
        let Some(cuda) = a.comm().device().cuda().cloned() else {
            oxpetsc_core::bail!(Unsupported, "the matrix's communicator has no CUDA device");
        };
        let (src, fv) = (sub.src.ptr(), sub.fetched.ptr());
        a.with_device_blocks(|d, o| {
            sub.matrix.with_device_values_mut(|out, _| {
                // SAFETY: ovl_fill_S reads the m sources, each below nd + no + the fetched
                // values, and writes the m values of the subdomain matrix.
                unsafe {
                    crate::cuda::overlap_kernel::<T>(
                        &cuda,
                        "ovl_fill",
                        out.nnz,
                        &[
                            KernelArg::U64(src),
                            KernelArg::U64(d.nnz as u64),
                            KernelArg::U64(o.nnz as u64),
                            KernelArg::U64(d.values),
                            KernelArg::U64(o.values),
                            KernelArg::U64(fv),
                            KernelArg::U64(out.nnz as u64),
                            KernelArg::U64(out.values),
                        ],
                    )
                }
            })
        })
    }

    /// The subdomain matrix in CUDA memory, as a matrix on one process with the device of
    /// `comm`, made from [`Overlap::matrix`] on first use. Its pattern stays while
    /// [`Overlap::update_device`] keeps the subdomain.
    ///
    /// # Errors
    ///
    /// `Device` if a copy fails.
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub fn device_matrix(&mut self, comm: &oxpetsc_core::Comm) -> Result<&CsrMat<T>> {
        if self.sub.is_none() {
            let Some(cuda) = comm.device().cuda() else {
                oxpetsc_core::bail!(Unsupported, "the communicator has no CUDA device");
            };
            let serial = oxpetsc_core::Comm::serial().with_device(comm.device().clone());
            let m = self.indices.len();
            let layout = Layout::from_local(&serial, m)?;
            let empty = Csr::from_parts(m, 0, vec![0; m + 1], Vec::new(), Vec::new());
            let matrix = CsrMat::from_blocks(
                layout.clone(),
                layout,
                self.matrix.clone(),
                empty,
                Vec::new(),
            )?;
            let src: Vec<u64> = self.src.iter().map(|&s| s as u64).collect();
            self.sub = Some(DeviceSub {
                matrix,
                src: oxpetsc_vec::cuda::DeviceArray::from_host(cuda, &src)?,
                fetched: oxpetsc_vec::cuda::DeviceArray::zeros(cuda, self.remote.vals.len())?,
            });
        }
        Ok(&self.sub.as_ref().expect("made above").matrix)
    }

    /// Copies the values of the subdomain matrix from `a` and the fetched rows.
    fn fill(&mut self, a: &CsrMat<T>, fetched: &[T]) {
        let (dv, ov) = (a.diag_block().values(), a.offd_block().values());
        let (nd, no) = (dv.len(), ov.len());
        for (v, &s) in self.matrix.values_mut().iter_mut().zip(&self.src) {
            *v = if s < nd {
                dv[s]
            } else if s < nd + no {
                ov[s - nd]
            } else {
                fetched[s - nd - no]
            };
        }
    }

    /// The global indices of the subdomain, increasing.
    pub fn indices(&self) -> &[GlobalIndex] {
        &self.indices
    }

    /// The positions of the owned rows in the subdomain.
    pub fn owned(&self) -> Range<usize> {
        self.owned.clone()
    }

    /// The submatrix on the subdomain's rows and columns.
    pub fn matrix(&self) -> &Csr<T> {
        &self.matrix
    }

    /// Copies the subdomain's entries of the distributed vector whose owned part is `x` into
    /// `out`, with other processes' entries fetched (`ghosts`) or zero. Collective when
    /// `ghosts`, which must then hold on every process.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `x` or `out` has the wrong length.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn restrict(&self, x: &[T], out: &mut [T], ghosts: bool) -> Result<()> {
        self.check(x, out)?;
        let o = self.owned();
        let (below, n) = (o.start, o.len());
        if ghosts {
            let mut leaves = vec![T::zero(); self.indices.len() - n];
            self.sf.bcast(x, &mut leaves)?;
            out[..below].copy_from_slice(&leaves[..below]);
            out[o.end..].copy_from_slice(&leaves[below..]);
        } else {
            out[..below].fill(T::zero());
            out[o.end..].fill(T::zero());
        }
        out[o].copy_from_slice(x);
        Ok(())
    }

    /// Sets the owned part `y` of a distributed vector from the subdomain values `sub`: its
    /// owned entries, plus, with `ghosts`, the other entries added to their owners. Collective
    /// when `ghosts`, which must then hold on every process.
    ///
    /// # Errors
    ///
    /// As [`Overlap::restrict`].
    #[track_caller]
    pub fn prolong(&self, sub: &[T], y: &mut [T], ghosts: bool) -> Result<()> {
        self.check(y, sub)?;
        let o = self.owned();
        y.copy_from_slice(&sub[o.clone()]);
        if ghosts {
            let leaves: Vec<T> = sub[..o.start]
                .iter()
                .chain(&sub[o.end..])
                .copied()
                .collect();
            self.sf.reduce_blocks(&leaves, y, 1, |r, v| *r += v)?;
        }
        Ok(())
    }

    /// As [`Overlap::restrict`], with `x` and `out` in CUDA memory: `out` holds the subdomain's
    /// entries, on a layout of their number.
    ///
    /// # Errors
    ///
    /// As [`Overlap::restrict`], and `Unsupported` if a vector is not in CUDA memory, `Device`
    /// if a copy or kernel fails.
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub fn restrict_device(&self, x: &Vector<T>, out: &mut Vector<T>, ghosts: bool) -> Result<()> {
        self.check_sizes(x.layout().local_size(), out.layout().local_size())?;
        let mut guard = self.device.lock().unwrap_or_else(|e| e.into_inner());
        let leaves = if ghosts {
            let d = self.device_leaves(&mut guard, x)?;
            let pending = self.sf.bcast_device_begin(x, &mut d.buffers)?;
            pending.end(&mut d.leaves)?;
            d.leaves.ptr()
        } else {
            0
        };
        let (Some(cuda), Some(src), Some(dst)) = (
            x.comm().device().cuda().cloned(),
            x.device_ptr(),
            out.device_ptr_mut(),
        ) else {
            oxpetsc_core::bail!(
                Unsupported,
                "a device restriction needs vectors in CUDA memory"
            );
        };
        let m = self.indices.len();
        // SAFETY: ovl_restrict_S(x, leaves, below, n, m, out) reads the n owned entries of x and
        // the m - n leaves, and writes the m entries of out.
        unsafe {
            crate::cuda::overlap_kernel::<T>(
                &cuda,
                "ovl_restrict",
                m,
                &[
                    KernelArg::U64(src),
                    KernelArg::U64(leaves),
                    KernelArg::U64(self.owned.start as u64),
                    KernelArg::U64(self.owned.len() as u64),
                    KernelArg::U64(m as u64),
                    KernelArg::U64(dst),
                ],
            )
        }
    }

    /// As [`Overlap::prolong`], with `sub` and `y` in CUDA memory.
    ///
    /// # Errors
    ///
    /// As [`Overlap::restrict_device`].
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub fn prolong_device(&self, sub: &Vector<T>, y: &mut Vector<T>, ghosts: bool) -> Result<()> {
        self.check_sizes(y.layout().local_size(), sub.layout().local_size())?;
        let mut guard = self.device.lock().unwrap_or_else(|e| e.into_inner());
        let leaves = if ghosts {
            self.device_leaves(&mut guard, y)?.leaves.ptr()
        } else {
            0
        };
        let (Some(cuda), Some(src), Some(dst)) = (
            y.comm().device().cuda().cloned(),
            sub.device_ptr(),
            y.device_ptr_mut(),
        ) else {
            oxpetsc_core::bail!(
                Unsupported,
                "a device prolongation needs vectors in CUDA memory"
            );
        };
        let m = self.indices.len();
        // SAFETY: ovl_prolong_S(sub, below, n, m, y, leaves) reads the m entries of sub and
        // writes the n owned entries of y and the m - n leaves.
        unsafe {
            crate::cuda::overlap_kernel::<T>(
                &cuda,
                "ovl_prolong",
                m,
                &[
                    KernelArg::U64(src),
                    KernelArg::U64(self.owned.start as u64),
                    KernelArg::U64(self.owned.len() as u64),
                    KernelArg::U64(m as u64),
                    KernelArg::U64(dst),
                    KernelArg::U64(leaves),
                ],
            )?;
        }
        if ghosts {
            let d = guard.as_mut().expect("made above");
            self.sf.reduce_add_device(&d.leaves, y, &mut d.buffers)?;
        }
        Ok(())
    }

    /// The device leaves, made on first use on the device of `v`.
    #[cfg(feature = "cuda")]
    fn device_leaves<'a>(
        &self,
        slot: &'a mut Option<DeviceLeaves<T>>,
        v: &Vector<T>,
    ) -> Result<&'a mut DeviceLeaves<T>> {
        if slot.is_none() {
            let Some(cuda) = v.comm().device().cuda() else {
                oxpetsc_core::bail!(Unsupported, "the vector's communicator has no CUDA device");
            };
            *slot = Some(DeviceLeaves {
                leaves: oxpetsc_vec::cuda::DeviceArray::zeros(cuda, self.sf.nleaves())?,
                buffers: Default::default(),
            });
        }
        Ok(slot.as_mut().expect("set above"))
    }

    #[track_caller]
    fn check(&self, owned: &[T], sub: &[T]) -> Result<()> {
        self.check_sizes(owned.len(), sub.len())
    }

    #[track_caller]
    fn check_sizes(&self, owned: usize, sub: usize) -> Result<()> {
        ensure!(
            owned == self.owned.len() && sub == self.indices.len(),
            Incompatible,
            "{} owned and {} subdomain values for {} owned rows and {} subdomain rows",
            owned,
            sub,
            self.owned.len(),
            self.indices.len()
        );
        Ok(())
    }
}
