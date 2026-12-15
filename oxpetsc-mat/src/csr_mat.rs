//! Distributed CSR matrices (PETSc's `MATAIJ`) and their assembly.

use crate::{Csr, Operator};
use oxpetsc_core::{GlobalIndex, LocalIndex, ReduceOp, Result, Scalar, ensure, log, log_event};
use oxpetsc_vec::{Layout, Sf, Vector};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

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
    diag: Csr<T>,
    offd: Csr<T>,
    // The groups of rows with off-diagonal entries.
    offd_groups: Vec<(usize, usize)>,
    garray: Vec<GlobalIndex>,
    sf: Arc<Sf>,
    id: u64,
    state: u64,
    #[cfg(feature = "cuda")]
    device: crate::cuda::DeviceCopy<T>,
}

// By hand, so that a clone gets its own identifier: solvers key preconditioners on it.
impl<T: Scalar> Clone for CsrMat<T> {
    fn clone(&self) -> Self {
        CsrMat {
            rows: self.rows.clone(),
            cols: self.cols.clone(),
            diag: self.diag.clone(),
            offd: self.offd.clone(),
            offd_groups: self.offd_groups.clone(),
            garray: self.garray.clone(),
            sf: self.sf.clone(),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            state: 0,
            #[cfg(feature = "cuda")]
            device: Default::default(),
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

    /// The diagonal block: local rows and the columns this process owns, numbered from 0.
    pub fn diag_block(&self) -> &Csr<T> {
        &self.diag
    }

    /// The off-diagonal block: local rows and the other columns, numbered by [`CsrMat::garray`].
    pub fn offd_block(&self) -> &Csr<T> {
        &self.offd
    }

    /// The global column of each off-diagonal block column, increasing.
    pub fn garray(&self) -> &[GlobalIndex] {
        &self.garray
    }

    /// The diagonal and off-diagonal blocks, for changing values. The sparsity pattern stays
    /// fixed. Marks the values as changed.
    pub fn blocks_mut(&mut self) -> (&mut Csr<T>, &mut Csr<T>) {
        self.state += 1;
        (&mut self.diag, &mut self.offd)
    }

    /// The star forest from owned columns to the off-diagonal block's columns.
    pub(crate) fn column_sf(&self) -> &Sf {
        &self.sf
    }

    /// The number of entries stored on this process.
    pub fn local_nnz(&self) -> usize {
        self.diag.nnz() + self.offd.nnz()
    }

    /// An identifier unique to this matrix in the process. Clones and casts get new identifiers.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// A counter that increases whenever the values change. Solvers use it with [`CsrMat::id`] to
    /// know when to rebuild preconditioners.
    pub fn state(&self) -> u64 {
        self.state
    }

    /// The entries of local row `i`, as global column and value, ordered by column.
    pub fn row(&self, i: usize) -> Vec<(GlobalIndex, T)> {
        let cstart = self.cols.start();
        let (dc, dv) = self.diag.row(i);
        let (oc, ov) = self.offd.row(i);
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
        // Entries (column, row, value) for the owner of each off-process column.
        let mut outgoing: Vec<Vec<(GlobalIndex, GlobalIndex, T)>> = vec![Vec::new(); size];
        for i in 0..self.rows.local_size() {
            let (oc, ov) = self.offd.row(i);
            for (&c, &v) in oc.iter().zip(ov) {
                let g = self.garray[c as usize];
                let owner = self.cols.owner(g).expect("columns have owners");
                outgoing[owner].push((g, rstart + i as GlobalIndex, v));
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
        let offd = Csr::from_parts(n, garray.len(), optr, ocol, oval);
        CsrMat::from_blocks(
            self.cols.clone(),
            self.rows.clone(),
            self.diag.transpose(),
            offd,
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

    /// Computes `y = A x`. Collective.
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
        let flops = (2 * self.local_nnz()).saturating_sub(self.diag.nrows()) as f64;
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.comm().device().cuda() {
            let parts = crate::cuda::Parts {
                diag: &self.diag,
                offd: &self.offd,
                sf: &self.sf,
                state: self.state,
                kernel: self.comm().device().mat_mult(),
            };
            self.device.mult(cuda, parts, x, y)?;
            log::add_flops(flops);
            return Ok(());
        }
        let (x, y) = (x.cpu()?, y.cpu_mut()?);
        let pending = self.sf.bcast_begin(x)?;
        self.diag.mult_unchecked(x, y);
        let mut ghosts = self.cols.buffer::<T>(self.garray.len());
        pending.end(ghosts.cpu_mut()?)?;
        self.offd
            .mult_add_groups_unchecked(&self.offd_groups, ghosts.cpu()?, y);
        log::add_flops(flops);
        Ok(())
    }

    /// Computes `y = y + A x`. Collective.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::mult`].
    #[track_caller]
    pub fn mult_add(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        self.check_vectors(x, y)?;
        #[cfg(feature = "cuda")]
        if self.comm().device().cuda().is_some() {
            let mut t = y.duplicate();
            self.mult(x, &mut t)?;
            return y.axpy(T::one(), &t);
        }
        let _e = log_event!("MatMultAdd");
        let (x, y) = (x.cpu()?, y.cpu_mut()?);
        let pending = self.sf.bcast_begin(x)?;
        self.diag.mult_add_unchecked(x, y);
        let mut ghosts = self.cols.buffer::<T>(self.garray.len());
        pending.end(ghosts.cpu_mut()?)?;
        self.offd
            .mult_add_groups_unchecked(&self.offd_groups, ghosts.cpu()?, y);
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
        let entries: Vec<(GlobalIndex, T)> = columns.into_iter().zip(values).collect();
        build(rows.clone(), cols.clone(), &rowptr, &entries, |&e| e)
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
        Ok(CsrMat {
            offd_groups: offd.nonempty_groups(),
            diag,
            offd,
            rows,
            cols,
            garray,
            sf: Arc::new(sf),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            state: 0,
            #[cfg(feature = "cuda")]
            device: Default::default(),
        })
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
    /// `Incompatible` if the row and column layouts differ.
    #[track_caller]
    pub fn diagonal(&self) -> Result<Vector<T>> {
        self.check_square()?;
        let d = self.diag.diagonal_positions().into_iter();
        Vector::from_vec(
            &self.rows,
            d.map(|pos| pos.map_or(T::zero(), |k| self.diag.values()[k]))
                .collect(),
        )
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
        let positions = self.diag.diagonal_positions();
        if let Some(i) = positions.iter().position(Option::is_none) {
            oxpetsc_core::bail!(
                ArgWrong,
                "row {} stores no diagonal entry",
                self.rows.start() + i as GlobalIndex
            );
        }
        let values = self.diag.values_mut();
        for (k, &v) in positions.into_iter().flatten().zip(d.host_view().iter()) {
            values[k] = v;
        }
        self.state += 1;
        Ok(())
    }

    /// Sets every stored entry to zero, keeping the pattern.
    pub fn zero_entries(&mut self) {
        self.diag.values_mut().fill(T::zero());
        self.offd.values_mut().fill(T::zero());
        self.state += 1;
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
        self.state += 1;
        let (rstart, rend) = (self.rows.start(), self.rows.end());
        let (cstart, cend) = (self.cols.start(), self.cols.end());
        for (i, &r) in rows.iter().enumerate() {
            ensure!(
                (rstart..rend).contains(&r),
                OutOfRange,
                "row {r} is not owned by this process ({rstart}..{rend})"
            );
            let lr = (r - rstart) as usize;
            for (j, &c) in cols.iter().enumerate() {
                let (block, local) = if (cstart..cend).contains(&c) {
                    (&mut self.diag, Some(c - cstart))
                } else {
                    let k = self.garray.binary_search(&c).ok();
                    (&mut self.offd, k.map(|k| k as GlobalIndex))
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
        self.diag.values_mut().iter_mut().for_each(|v| *v *= a);
        self.offd.values_mut().iter_mut().for_each(|v| *v *= a);
        self.state += 1;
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
        let positions = self.diag.diagonal_positions();
        if let Some(i) = positions.iter().position(Option::is_none) {
            oxpetsc_core::bail!(
                ArgWrong,
                "row {} stores no diagonal entry",
                self.rows.start() + i as GlobalIndex
            );
        }
        for k in positions.into_iter().flatten() {
            self.diag.values_mut()[k] += a;
        }
        self.state += 1;
        Ok(())
    }

    /// The Frobenius norm. Collective.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn norm_frobenius(&self) -> Result<T::Real> {
        let local: T::Real = self
            .diag
            .values()
            .iter()
            .chain(self.offd.values())
            .map(|v| v.abs_sqr())
            .sum();
        Ok(self.comm().all_reduce(local, ReduceOp::Sum)?.sqrt())
    }

    /// A copy converted to another scalar type, with a new identifier.
    pub fn cast<U: Scalar>(&self) -> CsrMat<U> {
        CsrMat {
            rows: self.rows.clone(),
            cols: self.cols.clone(),
            diag: self.diag.cast(),
            offd: self.offd.cast(),
            offd_groups: self.offd_groups.clone(),
            garray: self.garray.clone(),
            sf: self.sf.clone(),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            state: 0,
            #[cfg(feature = "cuda")]
            device: Default::default(),
        }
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
            return build(self.rows, self.cols, &ptr, &entries, |e| (e.1, e.2));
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
        build(self.rows, self.cols, &ptr, &sorted, |&e| e)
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
fn build<T: Scalar, E>(
    rows: Arc<Layout>,
    cols: Arc<Layout>,
    ptr: &[usize],
    entries: &[E],
    get: impl Fn(&E) -> (GlobalIndex, T),
) -> Result<CsrMat<T>> {
    let nrows = rows.local_size();
    let (cstart, cend, ncols) = (cols.start(), cols.end(), cols.local_size());
    let owned = |c: &GlobalIndex| (cstart..cend).contains(c);
    let mut garray: Vec<GlobalIndex> = entries
        .iter()
        .map(|e| get(e).0)
        .filter(|c| !owned(c))
        .collect();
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

    let ndiag = entries.len() - noffd;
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
        for e in &entries[w[0]..w[1]] {
            let (c, v) = get(e);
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
    Ok(CsrMat {
        diag: Csr::from_parts(nrows, ncols, drow, dcol, dval),
        offd_groups: offd.nonempty_groups(),
        offd,
        rows,
        cols,
        garray,
        sf: Arc::new(sf),
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        state: 0,
        #[cfg(feature = "cuda")]
        device: Default::default(),
    })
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
