//! Distributed CSR matrices (PETSc's `MATAIJ`) and their assembly.

#[cfg(feature = "cuda")]
use crate::cuda::{DeviceOperand, Parts};
use crate::{Csr, Operator};
use oxpetsc_core::{GlobalIndex, LocalIndex, ReduceOp, Result, Scalar, ensure, log, log_event};
use oxpetsc_vec::{Layout, Sf, Vector};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_STATE: AtomicU64 = AtomicU64::new(1);

/// A state no matrix has had, so that equal states mean equal values, also between clones.
fn next_state() -> u64 {
    NEXT_STATE.fetch_add(1, Ordering::Relaxed)
}

/// The vectors and coefficients of [`CsrMat::jacobi_step`]: `out = a x0 + b x1 + c d (rhs - A
/// x1)`, with `x0 = Some((a, x0))`.
#[derive(Clone, Copy, Debug)]
pub struct JacobiStep<'a, T: Scalar> {
    /// The coefficient and vector of the first term, if any.
    pub x0: Option<(T, &'a Vector<T>)>,
    /// The coefficient of `x1`.
    pub b: T,
    /// The vector the matrix multiplies.
    pub x1: &'a Vector<T>,
    /// The coefficient of the preconditioned residual.
    pub c: T,
    /// The Jacobi scaling, such as the inverse diagonal.
    pub d: &'a Vector<T>,
    /// The right-hand side.
    pub rhs: &'a Vector<T>,
}

/// How [`MatBuilder`] combines entries given more than once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertMode {
    /// The last value wins.
    Insert,
    /// Values are summed.
    Add,
}

/// A distributed sparse matrix. Each process owns a contiguous block of rows.
///
/// As in PETSc's MPIAIJ format, each process stores its rows in two blocks: the diagonal block,
/// with the columns the process owns, and the off-diagonal block, with the other columns
/// compressed. A matrix product sends the needed entries of `x` while the diagonal block is
/// multiplied.
#[derive(Debug)]
pub struct CsrMat<T: Scalar> {
    rows: Arc<Layout>,
    cols: Arc<Layout>,
    // The blocks in host memory. A matrix computed in CUDA memory has none until host code
    // reads them, which copies them from the device.
    host: OnceLock<Blocks<T>>,
    shape: Shape,
    garray: Vec<GlobalIndex>,
    sf: Arc<Sf>,
    id: u64,
    state: u64,
    #[cfg(feature = "cuda")]
    device: crate::cuda::DeviceCopy<T>,
}

/// Where the values of a submatrix come from ([`CsrMat::submatrix_map`]).
#[derive(Debug)]
pub struct SubmatrixMap {
    // Per block of the submatrix, the source of each value: below the diagonal block's entries
    // a position there, else in the off-diagonal block after them.
    src: [Vec<u64>; 2],
    patterns: (u64, u64),
    #[cfg(feature = "cuda")]
    dev: Option<[oxpetsc_vec::cuda::DeviceArray<u64>; 2]>,
}

impl SubmatrixMap {
    /// Whether the map is for the patterns of `a`.
    pub fn fits<T: Scalar>(&self, a: &CsrMat<T>) -> bool {
        self.patterns == a.pattern_ids()
    }

    fn fill_host<T: Scalar>(&self, from: &Blocks<T>, sub: &mut CsrMat<T>) {
        let nd = from.diag.nnz();
        let (dv, ov) = (from.diag.values(), from.offd.values());
        let (d, o) = sub.blocks_mut();
        for (b, src) in [d, o].into_iter().zip(&self.src) {
            for (v, &p) in b.values_mut().iter_mut().zip(src) {
                let p = p as usize;
                *v = if p < nd { dv[p] } else { ov[p - nd] };
            }
        }
    }
}

/// A matrix's blocks in host memory.
#[derive(Clone, Debug)]
pub(crate) struct Blocks<T> {
    pub(crate) diag: Csr<T>,
    pub(crate) offd: Csr<T>,
    // The groups of rows with off-diagonal entries.
    pub(crate) offd_groups: Vec<(usize, usize)>,
}

impl<T: Scalar> Blocks<T> {
    pub(crate) fn new(diag: Csr<T>, offd: Csr<T>) -> Self {
        Blocks {
            offd_groups: offd.nonempty_groups(),
            diag,
            offd,
        }
    }
}

/// The sizes and patterns of a matrix's blocks, known wherever the blocks are.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub(crate) nrows: usize,
    // Entries and pattern identifiers of the diagonal and off-diagonal blocks.
    pub(crate) nnz: [usize; 2],
    pub(crate) patterns: [u64; 2],
}

impl Shape {
    /// The shape of blocks with new patterns.
    #[cfg(feature = "cuda")]
    pub(crate) fn new(nrows: usize, nnz: [usize; 2]) -> Shape {
        Shape {
            nrows,
            nnz,
            patterns: [crate::csr::new_pattern_id(), crate::csr::new_pattern_id()],
        }
    }

    fn of<T: Scalar>(b: &Blocks<T>) -> Shape {
        Shape {
            nrows: b.diag.nrows(),
            nnz: [b.diag.nnz(), b.offd.nnz()],
            patterns: [b.diag.pattern_id(), b.offd.pattern_id()],
        }
    }
}

// By hand, so that a clone gets its own identifier: solvers key preconditioners on it.
impl<T: Scalar> Clone for CsrMat<T> {
    fn clone(&self) -> Self {
        // Clones share the device copy (states are unique), unless the device copy alone holds
        // the values, which another clone could then overwrite.
        #[cfg(feature = "cuda")]
        let device = if self.host.get().is_some() {
            self.device.clone()
        } else {
            self.device
                .deep_clone()
                .unwrap_or_else(|e| panic!("copying a matrix in CUDA memory failed: {e}"))
        };
        CsrMat {
            rows: self.rows.clone(),
            cols: self.cols.clone(),
            host: self.host.clone(),
            shape: self.shape,
            garray: self.garray.clone(),
            sf: self.sf.clone(),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            state: self.state,
            #[cfg(feature = "cuda")]
            device,
        }
    }
}

impl<T: Scalar> CsrMat<T> {
    /// The row layout.
    pub fn rows(&self) -> &Arc<Layout> {
        &self.rows
    }

    /// The column layout.
    pub fn cols(&self) -> &Arc<Layout> {
        &self.cols
    }

    /// The communicator.
    pub fn comm(&self) -> &oxpetsc_core::Comm {
        self.rows.comm()
    }

    /// The diagonal block: local rows and the columns this process owns, numbered from 0. A
    /// matrix computed in CUDA memory copies its blocks to the host first.
    pub fn diag_block(&self) -> &Csr<T> {
        &self.blocks().diag
    }

    /// The off-diagonal block: local rows and the other columns, numbered by [`CsrMat::garray`].
    /// A matrix computed in CUDA memory copies its blocks to the host first.
    pub fn offd_block(&self) -> &Csr<T> {
        &self.blocks().offd
    }

    /// The pattern identifiers of the diagonal and off-diagonal blocks ([`Csr::pattern_id`]),
    /// without copying blocks from CUDA memory.
    pub fn pattern_ids(&self) -> (u64, u64) {
        (self.shape.patterns[0], self.shape.patterns[1])
    }

    /// The blocks in host memory, copied from the device copy if only it holds them.
    pub(crate) fn blocks(&self) -> &Blocks<T> {
        if let Some(b) = self.host.get() {
            return b;
        }
        self.load()
    }

    #[cfg(feature = "cuda")]
    fn load(&self) -> &Blocks<T> {
        self.host.get_or_init(|| {
            self.device
                .download(&self.shape, self.state)
                .unwrap_or_else(|e| panic!("copying a matrix from CUDA memory failed: {e}"))
        })
    }

    #[cfg(not(feature = "cuda"))]
    fn load(&self) -> &Blocks<T> {
        unreachable!("without CUDA, matrices have their blocks in host memory")
    }

    /// Whether the blocks are in host memory.
    #[cfg(feature = "cuda")]
    pub(crate) fn on_host(&self) -> bool {
        self.host.get().is_some()
    }

    /// The host blocks for writing; the values change.
    fn blocks_for_writing(&mut self) -> &mut Blocks<T> {
        self.blocks();
        self.values_changed();
        self.host.get_mut().expect("loaded above")
    }

    /// The global column of each off-diagonal block column, increasing.
    pub fn garray(&self) -> &[GlobalIndex] {
        &self.garray
    }

    /// The diagonal and off-diagonal blocks, for changing values. The sparsity pattern stays
    /// fixed. Marks the values as changed.
    pub fn blocks_mut(&mut self) -> (&mut Csr<T>, &mut Csr<T>) {
        let b = self.blocks_for_writing();
        (&mut b.diag, &mut b.offd)
    }

    /// Marks the values as changed.
    fn values_changed(&mut self) {
        self.state = next_state();
    }

    /// The device copy and what refreshing it reads.
    #[cfg(feature = "cuda")]
    pub(crate) fn device_parts(&self) -> DeviceOperand<'_, T> {
        (
            &self.device,
            Parts {
                host: self.host.get(),
                sf: &self.sf,
                state: self.state,
                kernel: self.comm().device().mat_mult(),
            },
        )
    }

    /// Marks the values as changed by a device kernel that wrote them in the device copy,
    /// which then alone holds them.
    #[cfg(feature = "cuda")]
    pub(crate) fn device_values_changed(&mut self) {
        self.values_changed();
        self.host = OnceLock::new();
        self.device.set_state(self.state);
    }

    /// The device copy for a kernel that writes all values: made if missing, its own if
    /// shared, its values left as they are.
    #[cfg(feature = "cuda")]
    pub(crate) fn device_for_writing(
        &mut self,
        cuda: &Arc<oxpetsc_core::cuda::Cuda>,
    ) -> Result<&crate::cuda::DeviceCopy<T>> {
        self.device
            .make_unique(cuda, self.host.get(), &self.shape, self.state)?;
        Ok(&self.device)
    }

    /// A matrix whose blocks `device` holds in CUDA memory alone, with off-diagonal columns
    /// `garray`. Collective.
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub(crate) fn from_device(
        rows: Arc<Layout>,
        cols: Arc<Layout>,
        device: crate::cuda::DeviceCopy<T>,
        shape: Shape,
        garray: Vec<GlobalIndex>,
    ) -> Result<CsrMat<T>> {
        let sf = Sf::from_global_indices(&cols, &garray)?;
        let state = next_state();
        device.set_state(state);
        Ok(CsrMat {
            rows,
            cols,
            host: OnceLock::new(),
            shape,
            garray,
            sf: Arc::new(sf),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            state,
            device,
        })
    }

    /// A matrix with host blocks `diag` and `offd`. Collective through `Sf` creation by the
    /// caller.
    fn with_blocks(
        rows: Arc<Layout>,
        cols: Arc<Layout>,
        blocks: Blocks<T>,
        garray: Vec<GlobalIndex>,
        sf: Arc<Sf>,
    ) -> CsrMat<T> {
        let shape = Shape::of(&blocks);
        CsrMat {
            rows,
            cols,
            host: OnceLock::from(blocks),
            shape,
            garray,
            sf,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            state: next_state(),
            #[cfg(feature = "cuda")]
            device: Default::default(),
        }
    }

    /// Runs `f` on the diagonal and off-diagonal blocks in CUDA memory, copied there first if
    /// needed, for kernels that read them. Kernels queued on the device's stream see the
    /// blocks; they must not write them.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the matrix's communicator has no CUDA device.
    /// - `Unsupported` if `T` has no CUDA kernels.
    /// - Errors of `f`, and `Device` if a copy fails.
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub fn with_device_blocks<R>(
        &self,
        f: impl FnOnce(&crate::cuda::DeviceBlock, &crate::cuda::DeviceBlock) -> Result<R>,
    ) -> Result<R> {
        let Some(cuda) = self.comm().device().cuda() else {
            oxpetsc_core::bail!(Incompatible, "the matrix's communicator has no CUDA device");
        };
        let (copy, parts) = self.device_parts();
        copy.with_blocks(cuda, &parts, |d, o| f(&d.view(), &o.view()))
    }

    /// As [`CsrMat::with_device_blocks`], for kernels that write values (not the pattern). The
    /// values change; the device copy then alone holds them.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::with_device_blocks`].
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub fn with_device_values_mut<R>(
        &mut self,
        f: impl FnOnce(&crate::cuda::DeviceBlock, &crate::cuda::DeviceBlock) -> Result<R>,
    ) -> Result<R> {
        let Some(cuda) = self.comm().device().cuda().cloned() else {
            oxpetsc_core::bail!(Incompatible, "the matrix's communicator has no CUDA device");
        };
        self.device_for_writing(&cuda)?;
        let r = self.with_device_blocks(f);
        self.device_values_changed();
        r
    }

    /// Copies values of the blocks in CUDA memory into `out` at device address `out`: entry
    /// `k` is the diagonal block's value `src[k]`, or the off-diagonal block's value
    /// `src[k] - n`, with `n` the diagonal block's entries.
    ///
    /// # Safety
    ///
    /// `out` must address `src.len()` entries of `T` in live memory of the matrix's device, and
    /// each source must be below the blocks' entries.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::with_device_blocks`], and `Device` if the kernel fails.
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub unsafe fn gather_device_values(
        &self,
        src: &oxpetsc_vec::cuda::DeviceArray<u64>,
        out: u64,
    ) -> Result<()> {
        let Some(cuda) = self.comm().device().cuda().cloned() else {
            oxpetsc_core::bail!(Incompatible, "the matrix's communicator has no CUDA device");
        };
        self.with_device_blocks(|d, o| {
            use oxpetsc_vec::cuda::KernelArg;
            // SAFETY: ovl_fill_S reads the sources, each below the blocks' entries by the
            // caller's contract (so never the null fetched values), and writes src.len()
            // entries at out.
            unsafe {
                crate::cuda::overlap_kernel::<T>(
                    &cuda,
                    "ovl_fill",
                    src.len(),
                    &[
                        KernelArg::U64(src.ptr()),
                        KernelArg::U64(d.nnz as u64),
                        KernelArg::U64(o.nnz as u64),
                        KernelArg::U64(d.values),
                        KernelArg::U64(o.values),
                        KernelArg::U64(0),
                        KernelArg::U64(src.len() as u64),
                        KernelArg::U64(out),
                    ],
                )
            }
        })
    }

    /// The star forest from owned columns to the off-diagonal block's columns
    /// ([`CsrMat::garray`]), which a product uses to fetch the entries of `x` it needs.
    pub fn column_sf(&self) -> &Sf {
        &self.sf
    }

    /// The number of entries stored on this process.
    pub fn local_nnz(&self) -> usize {
        self.shape.nnz[0] + self.shape.nnz[1]
    }

    /// The entries of the diagonal and off-diagonal blocks on this process.
    pub(crate) fn block_nnz(&self) -> [usize; 2] {
        self.shape.nnz
    }

    /// An identifier unique to this matrix in the process. Clones and casts get new identifiers.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The state of the values (PETSc's `MatStateGet`). It changes whenever the values change, to
    /// a value that increases and that no other matrix in the process has had. Clones keep it.
    /// Solvers use it with [`CsrMat::id`] to know when to rebuild preconditioners.
    pub fn state(&self) -> u64 {
        self.state
    }

    /// The entries of local row `i`, as global column and value, ordered by column.
    pub fn row(&self, i: usize) -> Vec<(GlobalIndex, T)> {
        let cstart = self.cols.start();
        let b = self.blocks();
        let (dc, dv) = b.diag.row(i);
        let (oc, ov) = b.offd.row(i);
        let mut entries: Vec<(GlobalIndex, T)> = dc
            .iter()
            .map(|&c| c as GlobalIndex + cstart)
            .zip(dv.iter().copied())
            .chain(
                oc.iter()
                    .map(|&c| self.garray[c as usize])
                    .zip(ov.iter().copied()),
            )
            .collect();
        entries.sort_by_key(|e| e.0);
        entries
    }

    /// The submatrix of the owned rows `rows` and the owned columns `cols` of each process, both
    /// strictly increasing local indices, numbered in order by `row_layout` and `col_layout`
    /// (PETSc's `MatCreateSubMatrix`). Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if a layout's local size is not the number of indices given, or its
    ///   communicator is not the matrix's.
    /// - `ArgWrong` if the indices are not strictly increasing owned indices.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn submatrix(
        &self,
        rows: &[usize],
        row_layout: &Arc<Layout>,
        cols: &[usize],
        col_layout: &Arc<Layout>,
    ) -> Result<CsrMat<T>> {
        let comm = self.comm();
        let ok = row_layout.local_size() == rows.len()
            && col_layout.local_size() == cols.len()
            && row_layout.comm().is_same(comm)
            && col_layout.comm().is_same(comm);
        comm.all_ok(if ok {
            Ok(())
        } else {
            Err(oxpetsc_core::Error::new(
                oxpetsc_core::ErrorKind::Incompatible,
                "the submatrix layouts must hold the indices given, on the matrix's communicator",
            ))
        })?;
        let increasing = |ix: &[usize], n: usize| {
            ix.windows(2).all(|w| w[0] < w[1]) && ix.last().is_none_or(|&i| i < n)
        };
        let ok =
            increasing(rows, self.rows.local_size()) && increasing(cols, self.cols.local_size());
        comm.all_ok(if ok {
            Ok(())
        } else {
            Err(oxpetsc_core::Error::new(
                oxpetsc_core::ErrorKind::ArgWrong,
                "submatrix indices must be strictly increasing owned indices",
            ))
        })?;
        let _e = log_event!("MatCreateSubMat");
        // The new global column of each owned column, or -1, sent to the ghost columns.
        let mut map = vec![-1 as GlobalIndex; self.cols.local_size()];
        for (k, &c) in cols.iter().enumerate() {
            map[c] = col_layout.start() + k as GlobalIndex;
        }
        let mut ghosts = vec![-1 as GlobalIndex; self.garray.len()];
        self.sf.bcast(&map, &mut ghosts)?;
        let b = self.blocks();
        let (mut rowptr, mut columns, mut values) = (vec![0], Vec::new(), Vec::new());
        let mut row: Vec<(GlobalIndex, T)> = Vec::new();
        for &i in rows {
            row.clear();
            let (dc, dv) = b.diag.row(i);
            let (oc, ov) = b.offd.row(i);
            row.extend(dc.iter().map(|&c| map[c as usize]).zip(dv.iter().copied()));
            row.extend(
                oc.iter()
                    .map(|&c| ghosts[c as usize])
                    .zip(ov.iter().copied()),
            );
            row.retain(|e| e.0 >= 0);
            row.sort_by_key(|e| e.0);
            columns.extend(row.iter().map(|e| e.0));
            values.extend(row.iter().map(|e| e.1));
            rowptr.push(columns.len());
        }
        CsrMat::from_rows(row_layout, col_layout, rowptr, columns, values)
    }

    /// As [`CsrMat::submatrix`], with where its values come from, so that
    /// [`CsrMat::refill_submatrix`] can copy them again (in CUDA memory if the matrix's
    /// communicator has a CUDA device) while the patterns stay. Collective.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::submatrix`], and `Device` if a copy to CUDA memory fails.
    #[track_caller]
    pub fn submatrix_map(
        &self,
        rows: &[usize],
        row_layout: &Arc<Layout>,
        cols: &[usize],
        col_layout: &Arc<Layout>,
    ) -> Result<(CsrMat<T>, SubmatrixMap)> {
        // The submatrix of the positions of the values, exact in f64.
        let b = self.blocks();
        let nd = b.diag.nnz();
        let mut diag: Csr<f64> = b.diag.cast();
        let mut offd: Csr<f64> = b.offd.cast();
        for (k, v) in diag.values_mut().iter_mut().enumerate() {
            *v = k as f64;
        }
        for (k, v) in offd.values_mut().iter_mut().enumerate() {
            *v = (nd + k) as f64;
        }
        let pos = CsrMat::with_blocks(
            self.rows.clone(),
            self.cols.clone(),
            Blocks::new(diag, offd),
            self.garray.clone(),
            self.sf.clone(),
        );
        let s = pos.submatrix(rows, row_layout, cols, col_layout)?;
        let sb = s.blocks();
        let src: [Vec<u64>; 2] =
            [&sb.diag, &sb.offd].map(|c| c.values().iter().map(|&p| p as u64).collect());
        let map = SubmatrixMap {
            #[cfg(feature = "cuda")]
            dev: match self.comm().device().cuda() {
                Some(c) => Some([
                    oxpetsc_vec::cuda::DeviceArray::from_host(c, &src[0])?,
                    oxpetsc_vec::cuda::DeviceArray::from_host(c, &src[1])?,
                ]),
                None => None,
            },
            src,
            patterns: self.pattern_ids(),
        };
        let mut sub = s.cast::<T>();
        map.fill_host(b, &mut sub);
        Ok((sub, map))
    }

    /// Copies this matrix's values into `sub`, made by [`CsrMat::submatrix_map`] with `map`.
    /// Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if this matrix's patterns are not those of the map.
    /// - `Device` if a kernel in CUDA memory fails.
    #[track_caller]
    pub fn refill_submatrix(&self, sub: &mut CsrMat<T>, map: &SubmatrixMap) -> Result<()> {
        let ok = map.patterns == self.pattern_ids()
            && sub.block_nnz() == [map.src[0].len(), map.src[1].len()];
        self.comm().all_ok(if ok {
            Ok(())
        } else {
            Err(oxpetsc_core::Error::new(
                oxpetsc_core::ErrorKind::Incompatible,
                "the submatrix map is for another pattern",
            ))
        })?;
        #[cfg(feature = "cuda")]
        if let Some(dev) = &map.dev {
            let r = sub.with_device_values_mut(|d, o| {
                // SAFETY: the sources are positions in this matrix's blocks, whose pattern the
                // map is for, and d and o hold src[0].len() and src[1].len() values.
                unsafe {
                    self.gather_device_values(&dev[0], d.values)?;
                    self.gather_device_values(&dev[1], o.values)
                }
            });
            return self.comm().all_ok(r);
        }
        map.fill_host(self.blocks(), sub);
        Ok(())
    }

    /// The transpose, distributed by the column layout. Collective.
    ///
    /// The diagonal block transposes in place; off-diagonal entries move to the processes that
    /// own their columns.
    ///
    /// # Errors
    ///
    /// - `OutOfRange` if the off-process columns of a process exceed the local index limit.
    /// - `Remote` if that happens on another process.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn transpose(&self) -> Result<CsrMat<T>> {
        let _e = log_event!("MatTranspose");
        let comm = self.comm().clone();
        let (size, rstart, cstart) = (comm.size(), self.rows.start(), self.cols.start());
        // In CUDA memory, the diagonal block transposes there; the off-diagonal block is read
        // on the host, downloaded if only the device holds it and it has entries.
        #[cfg(feature = "cuda")]
        let device = match self.comm().device().cuda() {
            Some(cuda) if oxpetsc_vec::cuda::suffix::<T>().is_some() => {
                let (copy, parts) = self.device_parts();
                let pattern = self.shape.patterns[1];
                let host = self.host.get();
                Some(copy.with_blocks(cuda, &parts, |d, o| {
                    let offd = match host {
                        Some(_) => None,
                        None if o.nnz() == 0 => Some(None),
                        None => Some(Some(o.download(pattern)?)),
                    };
                    Ok((cuda, crate::cuda::transpose_block(cuda, d)?, offd))
                })?)
            }
            _ => None,
        };
        #[cfg(feature = "cuda")]
        let offd_block = match &device {
            Some((_, _, Some(o))) => o.as_ref(),
            _ => Some(&self.blocks().offd),
        };
        #[cfg(not(feature = "cuda"))]
        let offd_block = Some(&self.blocks().offd);
        // Entries (column, row, value) for the owner of each off-process column.
        let mut outgoing: Vec<Vec<(GlobalIndex, GlobalIndex, T)>> = vec![Vec::new(); size];
        if let Some(offd_block) = offd_block {
            for i in 0..self.rows.local_size() {
                let (oc, ov) = offd_block.row(i);
                for (&c, &v) in oc.iter().zip(ov) {
                    let g = self.garray[c as usize];
                    let owner = self.cols.owner(g).expect("columns have owners");
                    outgoing[owner].push((g, rstart + i as GlobalIndex, v));
                }
            }
        }
        let counts: Vec<u64> = outgoing.iter().map(|o| o.len() as u64).collect();
        let incoming = comm.all_to_all(&counts)?;
        let recvs: Vec<(usize, usize)> = (0..size)
            .filter(|&r| incoming[r] > 0)
            .map(|r| (r, incoming[r] as usize))
            .collect();
        let targets: Vec<usize> = (0..size).filter(|&r| !outgoing[r].is_empty()).collect();
        let pick = |f: fn(&(GlobalIndex, GlobalIndex, T)) -> GlobalIndex| -> Vec<(usize, Vec<GlobalIndex>)> {
            targets.iter().map(|&r| (r, outgoing[r].iter().map(f).collect())).collect()
        };
        let rows_in = comm.exchange(pick(|e| e.0), &recvs)?;
        let cols_in = comm.exchange(pick(|e| e.1), &recvs)?;
        let values: Vec<(usize, Vec<T>)> = targets
            .iter()
            .map(|&r| (r, outgoing[r].iter().map(|e| e.2).collect()))
            .collect();
        let values_in = comm.exchange(values, &recvs)?;
        let (rows_in, cols_in, values_in) = (
            rows_in.wait()?.concat(),
            cols_in.wait()?.concat(),
            values_in.wait()?.concat(),
        );

        // Senders come in rank order and send their rows in order, so a stable bucket sort by
        // row leaves each row's columns increasing.
        let n = self.cols.local_size();
        let mut garray = cols_in.clone();
        garray.sort_unstable();
        garray.dedup();
        let too_many = garray.len() > LocalIndex::MAX as usize;
        comm.all_ok(if too_many {
            Err(oxpetsc_core::Error::new(
                oxpetsc_core::ErrorKind::OutOfRange,
                format!(
                    "{} off-process columns exceed the local index limit",
                    garray.len()
                ),
            ))
        } else {
            Ok(())
        })?;
        let offd = || {
            let mut optr = vec![0; n + 1];
            for &r in &rows_in {
                optr[(r - cstart) as usize + 1] += 1;
            }
            for i in 0..n {
                optr[i + 1] += optr[i];
            }
            let mut next = optr.clone();
            let mut ocol = vec![0 as LocalIndex; rows_in.len()];
            let mut oval = vec![T::zero(); rows_in.len()];
            for ((&r, &c), &v) in rows_in.iter().zip(&cols_in).zip(&values_in) {
                let slot = &mut next[(r - cstart) as usize];
                ocol[*slot] = garray.binary_search(&c).expect("a received column") as LocalIndex;
                oval[*slot] = v;
                *slot += 1;
            }
            Csr::from_parts(n, garray.len(), optr, ocol, oval)
        };
        #[cfg(feature = "cuda")]
        if let Some((cuda, diag, _)) = device {
            let shape = Shape::new(n, [diag.nnz(), rows_in.len()]);
            let offd = if rows_in.is_empty() {
                crate::cuda::DevCsr::empty(cuda, n)?
            } else {
                crate::cuda::DevCsr::new(cuda, &offd())?
            };
            let copy = crate::cuda::DeviceCopy::from_blocks(cuda, diag, offd)?;
            return CsrMat::from_device(self.cols.clone(), self.rows.clone(), copy, shape, garray);
        }
        CsrMat::from_blocks(
            self.cols.clone(),
            self.rows.clone(),
            self.blocks().diag.transpose(),
            offd(),
            garray,
        )
    }

    #[track_caller]
    fn check_vectors(&self, x: &Vector<T>, y: &Vector<T>) -> Result<()> {
        ensure!(
            self.cols.same(x.layout()) && self.rows.same(y.layout()),
            Incompatible,
            "a {}x{} matrix needs x of global size {} and y of global size {} with its layouts",
            self.rows.global_size(),
            self.cols.global_size(),
            self.cols.global_size(),
            self.rows.global_size()
        );
        Ok(())
    }

    /// Computes `y = A x` (PETSc's `MatMult`). Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `x` or `y` does not have the matrix's layouts.
    /// - `Unsupported` if the vectors are in CUDA memory and `T` has no CUDA kernels.
    /// - `Device` if a copy or kernel in CUDA memory fails.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn mult(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        self.check_vectors(x, y)?;
        let _e = log_event!("MatMult");
        let flops = (2 * self.local_nnz()).saturating_sub(self.shape.nrows) as f64;
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.comm().device().cuda() {
            let (copy, parts) = self.device_parts();
            copy.mult(cuda, parts, x, y, false)?;
            log::add_flops(flops);
            return Ok(());
        }
        let (x, y) = (x.cpu()?, y.cpu_mut()?);
        let b = self.blocks();
        let pending = self.sf.bcast_begin(x)?;
        b.diag.mult_unchecked(x, y);
        let mut ghosts = self.cols.buffer::<T>(self.garray.len());
        pending.end(ghosts.cpu_mut()?)?;
        b.offd
            .mult_add_groups_unchecked(&b.offd_groups, ghosts.cpu()?, y);
        log::add_flops(flops);
        Ok(())
    }

    /// One step of a polynomial smoother with Jacobi, as Chebyshev's: `out = a x0 + b x1 + c d
    /// (rhs - A x1)`, entry by entry, `x0` dropped when `a` is not given. In CUDA memory the
    /// product and the update take one kernel when the product uses the row kernel; the values
    /// are those of [`CsrMat::mult`] and the vector operations in turn, to rounding, and the
    /// step is logged as `MatJacobiStep`. `work` is workspace of the row layout. Collective.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::mult`], and `Incompatible` if a vector does not have the row layout.
    #[track_caller]
    pub fn jacobi_step(
        &self,
        step: &JacobiStep<'_, T>,
        work: &mut Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        self.check_vectors(step.x1, out)?;
        for v in [step.rhs, step.d, &*work]
            .into_iter()
            .chain(step.x0.map(|x| x.1))
        {
            ensure!(
                v.layout().same(&self.rows),
                Incompatible,
                "the vectors of a Jacobi step need the matrix's row layout"
            );
        }
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.comm().device().cuda() {
            let _e = log_event!("MatJacobiStep");
            let n = self.shape.nrows;
            let flops = (2 * self.local_nnz()).saturating_sub(n) + 7 * n;
            let (copy, parts) = self.device_parts();
            copy.jacobi_step(cuda, parts, step, work, out)?;
            log::add_flops(flops as f64);
            return Ok(());
        }
        self.mult(step.x1, work)?;
        work.aypx(-T::one(), step.rhs)?;
        out.pointwise_mult(step.d, work)?;
        match step.x0 {
            Some((a, x0)) => out.axpbypcz(a, step.b, step.c, x0, step.x1),
            None => out.axpby(step.b, step.c, step.x1),
        }
    }

    /// Copies the values to the device now, in CUDA memory, instead of at the next product.
    ///
    /// # Errors
    ///
    /// - `Unsupported` if the matrix is in CUDA memory and `T` has no CUDA kernels.
    /// - `Device` if a copy fails.
    #[track_caller]
    pub fn sync_device(&self) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.comm().device().cuda() {
            let (copy, parts) = self.device_parts();
            copy.sync(cuda, &parts)?;
        }
        Ok(())
    }

    /// Computes `y = y + A x` (PETSc's `MatMultAdd`). Collective.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::mult`].
    #[track_caller]
    pub fn mult_add(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        self.check_vectors(x, y)?;
        let _e = log_event!("MatMultAdd");
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.comm().device().cuda() {
            let (copy, parts) = self.device_parts();
            copy.mult(cuda, parts, x, y, true)?;
            log::add_flops((2 * self.local_nnz()) as f64);
            return Ok(());
        }
        let (x, y) = (x.cpu()?, y.cpu_mut()?);
        let b = self.blocks();
        let pending = self.sf.bcast_begin(x)?;
        b.diag.mult_add_unchecked(x, y);
        let mut ghosts = self.cols.buffer::<T>(self.garray.len());
        pending.end(ghosts.cpu_mut()?)?;
        b.offd
            .mult_add_groups_unchecked(&b.offd_groups, ghosts.cpu()?, y);
        log::add_flops((2 * self.local_nnz()) as f64);
        Ok(())
    }

    /// Creates a matrix from the rows this process owns, in order: row `i` holds the global
    /// columns `cols[rowptr[i]..rowptr[i + 1]]`, strictly increasing, and their values. Faster
    /// than a [`MatBuilder`] when the rows are known locally (PETSc's
    /// `MatCreateMPIAIJWithArrays`). Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the layouts have different communicators.
    /// - `ArgWrong` if `rowptr` does not have one entry per owned row plus one, starting at 0,
    ///   nondecreasing, and ending at the number of columns and values given, or a row's
    ///   columns are not strictly increasing within the column layout.
    /// - `OutOfRange` if the off-process columns of a process exceed the local index limit.
    /// - `Remote` if an error happens on another process.
    #[track_caller]
    pub fn from_rows(
        rows: &Arc<Layout>,
        cols: &Arc<Layout>,
        rowptr: Vec<usize>,
        columns: Vec<GlobalIndex>,
        values: Vec<T>,
    ) -> Result<CsrMat<T>> {
        ensure!(
            rows.comm().is_same(cols.comm()),
            Incompatible,
            "row and column layouts must share a communicator"
        );
        let n = rows.local_size();
        let ncols = cols.global_size();
        let valid = rowptr.len() == n + 1
            && rowptr[0] == 0
            && rowptr[n] == columns.len()
            && columns.len() == values.len()
            && rowptr.windows(2).all(|w| {
                w[0] <= w[1]
                    && columns[w[0]..w[1]].windows(2).all(|c| c[0] < c[1])
                    && columns[w[0]..w[1]].iter().all(|&c| (0..ncols).contains(&c))
            });
        rows.comm().all_ok(if valid {
            Ok(())
        } else {
            Err(oxpetsc_core::Error::new(
                oxpetsc_core::ErrorKind::ArgWrong,
                format!(
                    "rows need {} row pointers from 0 to the number of entries, and strictly \
                     increasing columns in 0..{ncols}",
                    n + 1
                ),
            ))
        })?;
        let _e = log_event!("MatAssembly");
        build(rows.clone(), cols.clone(), &rowptr, |k| {
            (columns[k], values[k])
        })
    }

    /// Creates a matrix in CUDA memory from the rows this process owns, as kernels computed them
    /// there; the blocks stay on the device until host code reads them. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the layouts have different communicators, there is not one row per
    ///   owned row, or the rows' communicator has no CUDA device.
    /// - `OutOfRange` if the entries or off-process columns exceed the local index limit.
    /// - `Device` if a kernel or copy fails.
    /// - `Remote` if an error happens on another process.
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub fn from_device_rows(
        rows: &Arc<Layout>,
        cols: &Arc<Layout>,
        entries: &crate::cuda::DeviceRows<T>,
    ) -> Result<CsrMat<T>> {
        let comm = rows.comm();
        let built = (|| {
            ensure!(
                comm.is_same(cols.comm()) && entries.nrows() == rows.local_size(),
                Incompatible,
                "device rows need one row per owned row and layouts on one communicator"
            );
            let Some(cuda) = comm.device().cuda() else {
                oxpetsc_core::bail!(
                    Incompatible,
                    "device rows need a communicator with a CUDA device"
                );
            };
            let (copy, shape, garray) =
                crate::cuda::assemble_rows(cuda, entries, cols.start(), cols.end())?;
            ensure!(
                garray.len() <= LocalIndex::MAX as usize,
                OutOfRange,
                "{} off-process columns exceed the local index limit",
                garray.len()
            );
            Ok((copy, shape, garray))
        })();
        let (copy, shape, garray) = comm.all_ok(built)?;
        CsrMat::from_device(rows.clone(), cols.clone(), copy, shape, garray)
    }

    /// Creates a matrix from its blocks: `offd` numbers its columns by `garray`, which must be
    /// increasing and hold no owned column. Columns of `garray` that no entry uses are dropped.
    /// Collective.
    #[track_caller]
    pub(crate) fn from_blocks(
        rows: Arc<Layout>,
        cols: Arc<Layout>,
        diag: Csr<T>,
        offd: Csr<T>,
        garray: Vec<GlobalIndex>,
    ) -> Result<CsrMat<T>> {
        let mut used = vec![false; garray.len()];
        for &c in offd.col_indices() {
            used[c as usize] = true;
        }
        let (offd, garray) = if used.iter().all(|&u| u) {
            (offd, garray)
        } else {
            let mut new = vec![0 as LocalIndex; garray.len()];
            let mut kept = Vec::new();
            for (k, &g) in garray.iter().enumerate() {
                if used[k] {
                    new[k] = kept.len() as LocalIndex;
                    kept.push(g);
                }
            }
            let ocols = offd
                .col_indices()
                .iter()
                .map(|&c| new[c as usize])
                .collect();
            let rowptr = offd.rowptr().to_vec();
            let values = offd.values().to_vec();
            let offd = Csr::from_parts(offd.nrows(), kept.len(), rowptr, ocols, values);
            (offd, kept)
        };
        let sf = Sf::from_global_indices(&cols, &garray)?;
        Ok(CsrMat::with_blocks(
            rows,
            cols,
            Blocks::new(diag, offd),
            garray,
            Arc::new(sf),
        ))
    }

    #[track_caller]
    fn check_square(&self) -> Result<()> {
        ensure!(
            self.rows.same(&self.cols),
            Incompatible,
            "the operation needs a square matrix with equal row and column layouts"
        );
        Ok(())
    }

    /// The diagonal as a vector. The matrix must be square.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the row and column layouts differ.
    /// - `Device` if a kernel in CUDA memory fails.
    #[track_caller]
    pub fn diagonal(&self) -> Result<Vector<T>> {
        self.diagonal_or_inverse(false)
    }

    /// The inverse of the diagonal, with one for a zero or missing entry, as Jacobi uses it.
    /// The matrix must be square.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::diagonal`].
    #[track_caller]
    pub fn diagonal_inverse(&self) -> Result<Vector<T>> {
        self.diagonal_or_inverse(true)
    }

    /// Whether the diagonal block has a row whose diagonal entry is missing or below `ratio`
    /// times the row's largest magnitude ([`crate::weak_diagonal`]), read in the matrix's
    /// memory.
    ///
    /// # Errors
    ///
    /// `Device` if a kernel in CUDA memory fails.
    #[track_caller]
    pub fn weak_diagonal(&self, ratio: f64) -> Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.comm().device().cuda()
            && oxpetsc_vec::cuda::suffix::<T>().is_some()
        {
            let (copy, parts) = self.device_parts();
            return copy.weak_diagonal(cuda, &parts, ratio);
        }
        Ok(crate::weak_diagonal(self.diag_block(), ratio))
    }

    #[track_caller]
    fn diagonal_or_inverse(&self, invert: bool) -> Result<Vector<T>> {
        self.check_square()?;
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.comm().device().cuda()
            && oxpetsc_vec::cuda::suffix::<T>().is_some()
        {
            let mut d = Vector::new(&self.rows);
            let (copy, parts) = self.device_parts();
            copy.diagonal(cuda, &parts, invert, &mut d)?;
            return Ok(d);
        }
        let diag = &self.blocks().diag;
        let d = diag.diagonal_positions().into_iter();
        let entry = |pos: Option<usize>| {
            let v = pos.map_or(T::zero(), |k| diag.values()[k]);
            match invert {
                false => v,
                true if v == T::zero() => T::one(),
                true => T::one() / v,
            }
        };
        Vector::from_vec(&self.rows, d.map(entry).collect())
    }

    /// Sets the diagonal entries to the values of `d` (PETSc's `MatDiagonalSet()` with
    /// `INSERT_VALUES`). Every row must store its diagonal entry.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the matrix is not square or `d` does not have its layout.
    /// - `ArgWrong` if a row stores no diagonal entry.
    #[track_caller]
    pub fn set_diagonal(&mut self, d: &Vector<T>) -> Result<()> {
        self.check_square()?;
        ensure!(
            self.rows.same(d.layout()),
            Incompatible,
            "the diagonal needs the layout of the matrix"
        );
        let positions = self.blocks().diag.diagonal_positions();
        if let Some(i) = positions.iter().position(Option::is_none) {
            oxpetsc_core::bail!(
                ArgWrong,
                "row {} stores no diagonal entry",
                self.rows.start() + i as GlobalIndex
            );
        }
        let d = d.host_view();
        let values = self.blocks_for_writing().diag.values_mut();
        for (k, &v) in positions.into_iter().flatten().zip(d.iter()) {
            values[k] = v;
        }
        Ok(())
    }

    /// Sets every stored entry to zero, keeping the pattern.
    pub fn zero_entries(&mut self) {
        let b = self.blocks_for_writing();
        b.diag.values_mut().fill(T::zero());
        b.offd.values_mut().fill(T::zero());
    }

    /// Adds or sets a dense block of entries in place, given row by row, as when filling a
    /// Jacobian by hand. Rows are global and owned by this process, entries must be in the
    /// pattern, and nothing is communicated. Marks the values as changed.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `values` does not hold `rows.len() * cols.len()` values.
    /// - `OutOfRange` if a row is not owned or an entry is not in the pattern. Entries before
    ///   it are already changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use oxpetsc_core::Comm;
    /// use oxpetsc_mat::{InsertMode, MatBuilder};
    /// use oxpetsc_vec::Layout;
    ///
    /// # fn main() -> oxpetsc_core::Result<()> {
    /// let layout = Layout::from_global(&Comm::serial(), 2)?;
    /// let mut b = MatBuilder::<f64>::square(&layout);
    /// b.set_block(InsertMode::Insert, &[0, 1], &[0, 1], &[0.0; 4])?;
    /// let mut a = b.assemble()?;
    /// a.set_block(InsertMode::Insert, &[1], &[0, 1], &[-1.0, 2.0])?;
    /// a.set_block(InsertMode::Add, &[1], &[1], &[1.0])?;
    /// assert_eq!(a.diag_block().row(1).1, [-1.0, 3.0]);
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn set_block(
        &mut self,
        mode: InsertMode,
        rows: &[GlobalIndex],
        cols: &[GlobalIndex],
        values: &[T],
    ) -> Result<()> {
        ensure!(
            values.len() == rows.len() * cols.len(),
            Incompatible,
            "a {}x{} block needs {} values, not {}",
            rows.len(),
            cols.len(),
            rows.len() * cols.len(),
            values.len()
        );
        let (rstart, rend) = (self.rows.start(), self.rows.end());
        let (cstart, cend) = (self.cols.start(), self.cols.end());
        self.blocks_for_writing();
        let b = self.host.get_mut().expect("loaded for writing");
        let garray = &self.garray;
        for (i, &r) in rows.iter().enumerate() {
            ensure!(
                (rstart..rend).contains(&r),
                OutOfRange,
                "row {r} is not owned by this process ({rstart}..{rend})"
            );
            let lr = (r - rstart) as usize;
            for (j, &c) in cols.iter().enumerate() {
                let (block, local) = if (cstart..cend).contains(&c) {
                    (&mut b.diag, Some(c - cstart))
                } else {
                    let k = garray.binary_search(&c).ok();
                    (&mut b.offd, k.map(|k| k as GlobalIndex))
                };
                let (rowptr, cols_of, vals) = block.pattern_values_mut();
                let (lo, hi) = (rowptr[lr], rowptr[lr + 1]);
                let at = local.and_then(|l| {
                    cols_of[lo..hi]
                        .binary_search(&(l as LocalIndex))
                        .ok()
                        .map(|p| lo + p)
                });
                let Some(at) = at else {
                    oxpetsc_core::bail!(OutOfRange, "entry ({r}, {c}) is not in the pattern");
                };
                let v = values[i * cols.len() + j];
                match mode {
                    InsertMode::Insert => vals[at] = v,
                    InsertMode::Add => vals[at] += v,
                }
            }
        }
        Ok(())
    }

    /// Multiplies all entries by `a`.
    pub fn scale(&mut self, a: T) {
        let b = self.blocks_for_writing();
        b.diag.values_mut().iter_mut().for_each(|v| *v *= a);
        b.offd.values_mut().iter_mut().for_each(|v| *v *= a);
    }

    /// Multiplies each row by the entry of `left` with its index (PETSc's
    /// `MatDiagonalScale()` from the left), in the matrix's memory.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `left` does not have the row layout.
    /// - `Device` if a kernel in CUDA memory fails.
    #[track_caller]
    pub fn diagonal_scale(&mut self, left: &Vector<T>) -> Result<()> {
        ensure!(
            self.rows.same(left.layout()),
            Incompatible,
            "the scaling needs the row layout of the matrix"
        );
        #[cfg(feature = "cuda")]
        if let Some(s) = left.device_ptr()
            && let Some(cuda) = self.comm().device().cuda().cloned()
        {
            return self.with_device_values_mut(|d, o| {
                use oxpetsc_vec::cuda::KernelArg;
                for b in [d, o] {
                    let args = [
                        KernelArg::U64(b.nrows as u64),
                        KernelArg::U64(b.rowptr),
                        KernelArg::U64(s),
                        KernelArg::U64(b.values),
                    ];
                    // SAFETY: rowscale_S scales b's values row by row by s, which holds
                    // b.nrows entries (the row layout).
                    unsafe { crate::cuda::overlap_kernel::<T>(&cuda, "rowscale", b.nrows, &args)? };
                }
                Ok(())
            });
        }
        let s = left.host_view();
        let b = self.blocks_for_writing();
        for block in [&mut b.diag, &mut b.offd] {
            let (rowptr, _, vals) = block.pattern_values_mut();
            for (i, &a) in s.iter().enumerate() {
                vals[rowptr[i]..rowptr[i + 1]]
                    .iter_mut()
                    .for_each(|v| *v *= a);
            }
        }
        Ok(())
    }

    /// Adds `a` to every diagonal entry. Every row must store its diagonal entry.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the row and column layouts differ.
    /// - `ArgWrong` if a row stores no diagonal entry.
    #[track_caller]
    pub fn shift(&mut self, a: T) -> Result<()> {
        self.check_square()?;
        let positions = self.blocks().diag.diagonal_positions();
        if let Some(i) = positions.iter().position(Option::is_none) {
            oxpetsc_core::bail!(
                ArgWrong,
                "row {} stores no diagonal entry",
                self.rows.start() + i as GlobalIndex
            );
        }
        let values = self.blocks_for_writing().diag.values_mut();
        for k in positions.into_iter().flatten() {
            values[k] += a;
        }
        Ok(())
    }

    /// The Frobenius norm. Collective.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn norm_frobenius(&self) -> Result<T::Real> {
        let b = self.blocks();
        let local: T::Real = b
            .diag
            .values()
            .iter()
            .chain(b.offd.values())
            .map(|v| v.abs_sqr())
            .sum();
        Ok(self.comm().all_reduce(local, ReduceOp::Sum)?.sqrt())
    }

    /// A copy converted to another scalar type, with a new identifier.
    pub fn cast<U: Scalar>(&self) -> CsrMat<U> {
        let b = self.blocks();
        CsrMat::with_blocks(
            self.rows.clone(),
            self.cols.clone(),
            Blocks {
                diag: b.diag.cast(),
                offd: b.offd.cast(),
                offd_groups: b.offd_groups.clone(),
            },
            self.garray.clone(),
            self.sf.clone(),
        )
    }
}

impl<T: Scalar> Operator<T> for CsrMat<T> {
    fn rows(&self) -> &Arc<Layout> {
        &self.rows
    }

    fn cols(&self) -> &Arc<Layout> {
        &self.cols
    }

    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        self.mult(x, y)
    }

    fn as_csr(&self) -> Option<&CsrMat<T>> {
        Some(self)
    }
}

/// Collects matrix entries on any process and assembles a [`CsrMat`].
///
/// Entries may belong to rows of other processes. [`MatBuilder::assemble`] sends them to their
/// owners. No preallocation is needed.
///
/// # Examples
///
/// ```
/// use oxpetsc_core::Comm;
/// use oxpetsc_mat::MatBuilder;
/// use oxpetsc_vec::{Layout, Vector};
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let layout = Layout::from_global(&Comm::serial(), 3)?;
/// let mut builder = MatBuilder::square(&layout);
/// for i in 0..3 {
///     builder.add(i, i, 2.0)?;
///     if i > 0 {
///         builder.add(i, i - 1, -1.0)?;
///         builder.add(i - 1, i, -1.0)?;
///     }
/// }
/// let a = builder.assemble()?;
/// let x = Vector::from_vec(&layout, vec![1.0, 1.0, 1.0])?;
/// let mut y = x.duplicate();
/// a.mult(&x, &mut y)?;
/// assert_eq!(y.as_slice(), [1.0, 0.0, 1.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct MatBuilder<T: Scalar> {
    rows: Arc<Layout>,
    cols: Arc<Layout>,
    entries: Vec<(GlobalIndex, GlobalIndex, T)>,
    inserted: bool,
    added: bool,
}

impl<T: Scalar> MatBuilder<T> {
    /// Starts a matrix with the given row and column layouts, on the same communicator.
    ///
    /// # Errors
    ///
    /// `Incompatible` if the layouts have different communicators.
    #[track_caller]
    pub fn new(rows: &Arc<Layout>, cols: &Arc<Layout>) -> Result<Self> {
        ensure!(
            rows.comm().is_same(cols.comm()),
            Incompatible,
            "row and column layouts must share a communicator"
        );
        Ok(MatBuilder {
            rows: rows.clone(),
            cols: cols.clone(),
            entries: Vec::new(),
            inserted: false,
            added: false,
        })
    }

    /// Starts a square matrix whose rows and columns share a layout.
    pub fn square(layout: &Arc<Layout>) -> Self {
        MatBuilder {
            rows: layout.clone(),
            cols: layout.clone(),
            entries: Vec::new(),
            inserted: false,
            added: false,
        }
    }

    #[track_caller]
    fn push(
        &mut self,
        mode: InsertMode,
        row: GlobalIndex,
        col: GlobalIndex,
        value: T,
    ) -> Result<()> {
        ensure!(
            (0..self.rows.global_size()).contains(&row)
                && (0..self.cols.global_size()).contains(&col),
            OutOfRange,
            "entry ({row}, {col}) is outside the {}x{} matrix",
            self.rows.global_size(),
            self.cols.global_size()
        );
        match mode {
            InsertMode::Insert => self.inserted = true,
            InsertMode::Add => self.added = true,
        }
        self.entries.push((row, col, value));
        Ok(())
    }

    /// Adds `value` to entry `(row, col)`.
    ///
    /// # Errors
    ///
    /// `OutOfRange` if the entry is outside the matrix.
    #[track_caller]
    pub fn add(&mut self, row: GlobalIndex, col: GlobalIndex, value: T) -> Result<()> {
        self.push(InsertMode::Add, row, col, value)
    }

    /// Sets entry `(row, col)`. If it is set more than once, the last value wins.
    ///
    /// # Errors
    ///
    /// `OutOfRange` if the entry is outside the matrix.
    #[track_caller]
    pub fn insert(&mut self, row: GlobalIndex, col: GlobalIndex, value: T) -> Result<()> {
        self.push(InsertMode::Insert, row, col, value)
    }

    /// Adds or sets a dense block of entries, given row by row.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `values` does not hold `rows.len() * cols.len()` values.
    /// - `OutOfRange` if an entry is outside the matrix.
    #[track_caller]
    pub fn set_block(
        &mut self,
        mode: InsertMode,
        rows: &[GlobalIndex],
        cols: &[GlobalIndex],
        values: &[T],
    ) -> Result<()> {
        ensure!(
            values.len() == rows.len() * cols.len(),
            Incompatible,
            "a {}x{} block needs {} values, not {}",
            rows.len(),
            cols.len(),
            rows.len() * cols.len(),
            values.len()
        );
        for (i, &r) in rows.iter().enumerate() {
            for (j, &c) in cols.iter().enumerate() {
                self.push(mode, r, c, values[i * cols.len() + j])?;
            }
        }
        Ok(())
    }

    /// Sends entries to the processes that own their rows and builds the matrix. Collective.
    ///
    /// All processes must use the same [`InsertMode`].
    ///
    /// # Errors
    ///
    /// - `Incompatible` if entries were both inserted and added.
    /// - `OutOfRange` if the off-process columns of a process exceed the local index limit.
    /// - `Remote` if that happens on another process.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn assemble(self) -> Result<CsrMat<T>> {
        let _e = log_event!("MatAssembly");
        let comm = self.rows.comm().clone();
        let (size, rank) = (comm.size(), comm.rank());
        let inserted = comm.all_reduce(self.inserted, ReduceOp::Or)?;
        let added = comm.all_reduce(self.added, ReduceOp::Or)?;
        ensure!(
            !(inserted && added),
            Incompatible,
            "entries were both inserted and added; use one InsertMode on all processes"
        );

        let local_rows = self.rows.start()..self.rows.end();
        let mut entries = self.entries;
        let mut outgoing: Vec<Vec<(GlobalIndex, GlobalIndex, T)>> = vec![Vec::new(); size];
        entries.retain(|e| {
            if local_rows.contains(&e.0) {
                return true;
            }
            let owner = self.rows.owner(e.0).expect("push() checked the row");
            outgoing[owner].push(*e);
            false
        });
        let counts: Vec<u64> = outgoing.iter().map(|o| o.len() as u64).collect();
        let incoming = comm.all_to_all(&counts)?;
        let recvs: Vec<(usize, usize)> = (0..size)
            .filter(|&r| r != rank && incoming[r] > 0)
            .map(|r| (r, incoming[r] as usize))
            .collect();
        let targets: Vec<usize> = (0..size).filter(|&r| !outgoing[r].is_empty()).collect();
        let pick = |f: fn(&(GlobalIndex, GlobalIndex, T)) -> GlobalIndex| -> Vec<(usize, Vec<GlobalIndex>)> {
            targets.iter().map(|&r| (r, outgoing[r].iter().map(f).collect())).collect()
        };
        let rows_in = comm.exchange(pick(|e| e.0), &recvs)?;
        let cols_in = comm.exchange(pick(|e| e.1), &recvs)?;
        let values: Vec<(usize, Vec<T>)> = targets
            .iter()
            .map(|&r| (r, outgoing[r].iter().map(|e| e.2).collect()))
            .collect();
        let values_in = comm.exchange(values, &recvs)?;
        for ((r, c), v) in rows_in
            .wait()?
            .into_iter()
            .zip(cols_in.wait()?)
            .zip(values_in.wait()?)
        {
            entries.extend(r.into_iter().zip(c).zip(v).map(|((r, c), v)| (r, c, v)));
        }

        let (rstart, nrows) = (local_rows.start, self.rows.local_size());
        let mut ptr = vec![0; nrows + 1];
        for e in &entries {
            ptr[(e.0 - rstart) as usize + 1] += 1;
        }
        for i in 0..nrows {
            ptr[i + 1] += ptr[i];
        }
        let combine = |last: &mut T, v: T| {
            if inserted {
                *last = v;
            } else {
                *last += v;
            }
        };
        if entries.is_sorted_by_key(|e| e.0) {
            let len = merge_rows(
                &mut ptr,
                &mut entries,
                |e| e.1,
                |a, b| combine(&mut a.2, b.2),
            );
            entries.truncate(len);
            return build(self.rows, self.cols, &ptr, |k| (entries[k].1, entries[k].2));
        }
        // A stable bucket sort by row keeps the order in which values were given.
        let mut next = ptr.clone();
        let mut sorted = vec![(0, T::zero()); entries.len()];
        for (r, c, v) in entries {
            let slot = &mut next[(r - rstart) as usize];
            sorted[*slot] = (c, v);
            *slot += 1;
        }
        drop(next);
        let len = merge_rows(
            &mut ptr,
            &mut sorted,
            |e| e.0,
            |a, b| combine(&mut a.1, b.1),
        );
        sorted.truncate(len);
        build(self.rows, self.cols, &ptr, |k| sorted[k])
    }
}

/// Sorts each row `entries[ptr[i]..ptr[i + 1]]` by column and merges entries of equal columns with
/// `combine`, in place. The sort is stable, so entries combine in the order given. Updates `ptr`
/// and returns the number of entries kept.
fn merge_rows<E: Copy>(
    ptr: &mut [usize],
    entries: &mut [E],
    col: impl Fn(&E) -> GlobalIndex,
    combine: impl Fn(&mut E, &E),
) -> usize {
    let (mut start, mut write) = (0, 0);
    for i in 0..ptr.len() - 1 {
        let end = ptr[i + 1];
        entries[start..end].sort_by_key(&col);
        for k in start..end {
            let e = entries[k];
            if write > ptr[i] && col(&entries[write - 1]) == col(&e) {
                combine(&mut entries[write - 1], &e);
            } else {
                entries[write] = e;
                write += 1;
            }
        }
        ptr[i + 1] = write;
        start = end;
    }
    write
}

/// Builds the matrix from this process's rows: row `i` holds `entries[ptr[i]..ptr[i + 1]]`, which
/// `get` maps to global column and value, sorted by column without duplicates.
#[track_caller]
fn build<T: Scalar>(
    rows: Arc<Layout>,
    cols: Arc<Layout>,
    ptr: &[usize],
    get: impl Fn(usize) -> (GlobalIndex, T),
) -> Result<CsrMat<T>> {
    let nrows = rows.local_size();
    let (cstart, cend, ncols) = (cols.start(), cols.end(), cols.local_size());
    let owned = |c: &GlobalIndex| (cstart..cend).contains(c);
    let len = ptr[nrows];
    let mut garray: Vec<GlobalIndex> = (0..len).map(|k| get(k).0).filter(|c| !owned(c)).collect();
    let noffd = garray.len();
    garray.sort_unstable();
    garray.dedup();
    let too_many = garray.len() > LocalIndex::MAX as usize;
    rows.comm().all_ok(if too_many {
        Err(oxpetsc_core::Error::new(
            oxpetsc_core::ErrorKind::OutOfRange,
            format!(
                "{} off-process columns exceed the local index limit",
                garray.len()
            ),
        ))
    } else {
        Ok(())
    })?;

    let ndiag = len - noffd;
    let (mut drow, mut dcol, mut dval) = (
        Vec::with_capacity(nrows + 1),
        Vec::with_capacity(ndiag),
        Vec::with_capacity(ndiag),
    );
    let (mut orow, mut ocol, mut oval) = (
        Vec::with_capacity(nrows + 1),
        Vec::with_capacity(noffd),
        Vec::with_capacity(noffd),
    );
    drow.push(0);
    orow.push(0);
    for w in ptr.windows(2) {
        for k in w[0]..w[1] {
            let (c, v) = get(k);
            if owned(&c) {
                dcol.push((c - cstart) as LocalIndex);
                dval.push(v);
            } else {
                ocol.push(
                    garray
                        .binary_search(&c)
                        .expect("garray holds every off-process column")
                        as LocalIndex,
                );
                oval.push(v);
            }
        }
        drow.push(dcol.len());
        orow.push(ocol.len());
    }
    let sf = Sf::from_global_indices(&cols, &garray)?;
    let offd = Csr::from_parts(nrows, garray.len(), orow, ocol, oval);
    let diag = Csr::from_parts(nrows, ncols, drow, dcol, dval);
    Ok(CsrMat::with_blocks(
        rows,
        cols,
        Blocks::new(diag, offd),
        garray,
        Arc::new(sf),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::{Comm, ErrorKind};

    fn layout(n: GlobalIndex) -> Arc<Layout> {
        Layout::from_global(&Comm::serial(), n).unwrap()
    }

    #[test]
    fn assemble_and_multiply() -> Result<()> {
        let l = layout(3);
        let mut b = MatBuilder::square(&l);
        for i in 0..3 {
            b.add(i, i, 2.0)?;
            if i > 0 {
                b.add(i, i - 1, -1.0)?;
            }
        }
        b.add(0, 0, 1.0)?;
        let a = b.assemble()?;
        assert_eq!(a.row(0), [(0, 3.0)]);
        assert_eq!(a.row(2), [(1, -1.0), (2, 2.0)]);
        assert_eq!(a.local_nnz(), 5);
        let x = Vector::from_vec(&l, vec![1.0, 2.0, 3.0])?;
        let mut y = x.duplicate();
        a.mult(&x, &mut y)?;
        assert_eq!(y.as_slice(), [3.0, 3.0, 4.0]);
        assert_eq!(a.diagonal()?.as_slice(), [3.0, 2.0, 2.0]);
        Ok(())
    }

    #[test]
    fn row_ordered_entries_merge_in_place() -> Result<()> {
        let l = layout(3);
        for (mode, expected) in [(InsertMode::Add, 9.0), (InsertMode::Insert, 5.0)] {
            let mut b = MatBuilder::square(&l);
            b.set_block(mode, &[0], &[2, 0, 2], &[4.0, 1.0, 5.0])?;
            b.set_block(mode, &[2], &[1, 2], &[6.0, 7.0])?;
            let a = b.assemble()?;
            assert_eq!(a.row(0), [(0, 1.0), (2, expected)]);
            assert!(a.row(1).is_empty());
            assert_eq!(a.row(2), [(1, 6.0), (2, 7.0)]);
        }
        Ok(())
    }

    #[test]
    fn insert_last_wins_and_state_changes() -> Result<()> {
        let l = layout(2);
        let mut b = MatBuilder::square(&l);
        b.insert(1, 1, 5.0)?;
        b.insert(0, 0, 1.0)?;
        b.insert(1, 1, 7.0)?;
        let mut a = b.assemble()?;
        assert_eq!(a.row(1), [(1, 7.0)]);
        let state = a.state();
        a.shift(1.0)?;
        a.scale(2.0);
        assert_eq!(a.row(1), [(1, 16.0)]);
        assert!(a.state() > state);
        let single = a.cast::<f32>();
        assert_ne!(single.id(), a.id());
        assert_eq!(single.row(0), [(0, 4.0_f32)]);
        Ok(())
    }

    #[test]
    fn invalid_use() -> Result<()> {
        let l = layout(2);
        let mut b = MatBuilder::<f64>::square(&l);
        assert_eq!(b.add(2, 0, 1.0).unwrap_err().kind(), ErrorKind::OutOfRange);
        b.add(0, 0, 1.0)?;
        b.insert(1, 1, 1.0)?;
        assert_eq!(b.assemble().unwrap_err().kind(), ErrorKind::Incompatible);
        let mut b = MatBuilder::<f64>::square(&l);
        b.add(0, 1, 1.0)?;
        let mut a = b.assemble()?;
        assert_eq!(a.shift(1.0).unwrap_err().kind(), ErrorKind::ArgWrong);
        Ok(())
    }
}
