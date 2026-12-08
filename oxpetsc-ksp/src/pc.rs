//! Preconditioners.

use oxpetsc_core::{
    Comm, LocalIndex, MemSpace, Prefixed, RealScalar, Result, Scalar, bail, ensure, log, log_event,
};
use oxpetsc_mat::{Csr, CsrMat};
use oxpetsc_vec::{Layout, Vector};
use std::sync::{Arc, Mutex};

/// A preconditioner: an approximation `B` of the inverse of a matrix.
pub trait Pc<T: Scalar>: Send + Sync {
    /// Builds the preconditioner from `pmat`. Collective.
    ///
    /// # Errors
    ///
    /// Implementations return `Incompatible` if `pmat` is not square, `ZeroPivot` if a
    /// factorization fails on this process, `Remote` if setup failed on another process, and `Comm`
    /// if the communication library fails.
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()>;
    /// Computes `y = B x`.
    ///
    /// # Errors
    ///
    /// Implementations return `ArgWrong` if the preconditioner is not set up, and `Incompatible` if
    /// `x` or `y` does not have the layout of the matrix given to `setup`.
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()>;
    /// Sets up the preconditioner for vectors of `layout` without a matrix, as for a matrix-free
    /// operator.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if the preconditioner needs a matrix, which the default implementation assumes.
    #[track_caller]
    fn setup_without_matrix(&mut self, layout: &Arc<Layout>) -> Result<()> {
        let _ = layout;
        bail!(
            ArgWrong,
            "the preconditioner needs a matrix; use -pc_type none or give a preconditioner matrix"
        )
    }
}

/// A preconditioner for a sequential matrix: the diagonal block a process owns.
///
/// [`BlockPc`] applies one on every process.
pub trait LocalPc<T: Scalar>: Send + Sync {
    /// Builds the preconditioner from the square matrix `a`.
    ///
    /// # Errors
    ///
    /// Implementations return `ZeroPivot` if a factorization meets a zero pivot or a missing
    /// diagonal entry.
    fn setup(&mut self, a: &Csr<T>) -> Result<()>;
    /// Computes `y = B x`. The slices have the size of the matrix given to `setup`.
    fn apply(&self, x: &[T], y: &mut [T]);
    /// Whether `setup` needs a matrix. Only the identity does not.
    fn needs_matrix(&self) -> bool {
        true
    }
    /// Prepares [`LocalPc::apply_vectors`] for vectors of `layout`, after `setup`. Used for
    /// vectors in CUDA memory, which [`LocalPc::apply`] cannot read.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the preconditioner runs only on host memory, which the default
    /// implementation assumes.
    #[track_caller]
    fn setup_vectors(&mut self, layout: &Arc<Layout>) -> Result<()> {
        bail!(
            Unsupported,
            "the preconditioner needs vectors in host memory, not {:?}",
            layout.space()
        )
    }
    /// Computes `y = B x` on the process's part of the vectors, in their memory.
    ///
    /// # Errors
    ///
    /// `Unsupported` if [`LocalPc::setup_vectors`] is not supported.
    #[track_caller]
    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let _ = (x, y);
        bail!(
            Unsupported,
            "the preconditioner needs vectors in host memory"
        )
    }
}

/// Whether a preconditioner on `layout` applies to whole vectors instead of host slices.
fn on_device(layout: &Layout) -> bool {
    layout.space() == MemSpace::Cuda
}

/// The preconditioner types that options can select.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcType {
    /// No preconditioning.
    None,
    /// The inverse of the diagonal.
    Jacobi,
    /// Incomplete LU factorization without fill. Needs one process.
    Ilu,
    /// A local preconditioner on the diagonal block of each process (`-sub_pc_type`).
    BJacobi,
}

oxpetsc_core::option_choices!(PcType {
    "none" => PcType::None,
    "jacobi" => PcType::Jacobi,
    "ilu" => PcType::Ilu,
    "bjacobi" => PcType::BJacobi,
});

/// The precision a local preconditioner stores and applies its data in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// The precision of the solver.
    Same,
    /// Single precision, through [`SinglePrecision`].
    Single,
}

oxpetsc_core::option_choices!(Precision {
    "same" => Precision::Same,
    "single" => Precision::Single,
});

/// Creates the preconditioner the options select (`-pc_type`, `-pc_precision`, `-sub_pc_type`,
/// `-sub_pc_precision`). The default is ILU(0) on one process and block Jacobi with ILU(0) on
/// more. The block Jacobi precision defaults to `-pc_precision`.
/// The preconditioner type when no option chooses one: ILU(0) on one process, block Jacobi on more.
pub(crate) fn default_type(comm: &Comm) -> PcType {
    if comm.size() == 1 {
        PcType::Ilu
    } else {
        PcType::BJacobi
    }
}

/// The preconditioner options: types left out take the defaults when the preconditioner is built.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PcConfig {
    ty: Option<PcType>,
    precision: Option<Precision>,
    sub_ty: Option<PcType>,
    sub_precision: Option<Precision>,
}

impl PcConfig {
    /// Reads `-pc_type`, `-pc_precision`, `-sub_pc_type`, and `-sub_pc_precision`.
    pub(crate) fn read(opts: &Prefixed) -> Result<PcConfig> {
        opts.section("Preconditioner (PC)");
        let sub = opts.with_prefix("sub_");
        let precision = "precision of the preconditioner inside the solve";
        Ok(PcConfig {
            ty: opts.read_optional(
                "pc_type",
                "ilu on one process, bjacobi on more",
                "preconditioner",
            )?,
            precision: opts.read_optional("pc_precision", "same", precision)?,
            sub_ty: sub.read_optional("pc_type", "ilu", "block preconditioner of bjacobi")?,
            sub_precision: sub.read_optional(
                "pc_precision",
                "the -pc_precision value",
                "precision of the block preconditioner",
            )?,
        })
    }

    /// Builds the preconditioner, with `default` as the type if none was given.
    #[track_caller]
    pub(crate) fn build<T: Scalar>(&self, comm: &Comm, default: PcType) -> Result<Box<dyn Pc<T>>> {
        let precision = self.precision.unwrap_or(Precision::Same);
        let local = match self.ty.unwrap_or(default) {
            PcType::Ilu if comm.size() > 1 => bail!(
                Unsupported,
                "pc_type ilu needs one process; use pc_type bjacobi with sub_pc_type ilu"
            ),
            PcType::BJacobi => {
                let ty = self.sub_ty.unwrap_or(PcType::Ilu);
                ensure!(
                    ty != PcType::BJacobi,
                    Options,
                    "sub_pc_type cannot be bjacobi"
                );
                local_in(ty, self.sub_precision.unwrap_or(precision))
            }
            ty => local_in(ty, precision),
        };
        Ok(Box::new(BlockPc::new(local)))
    }
}

fn local_in<T: Scalar>(ty: PcType, precision: Precision) -> Box<dyn LocalPc<T>> {
    match precision {
        Precision::Same => local(ty),
        Precision::Single => Box::new(SinglePrecision::<T>::new(local(ty))),
    }
}

fn local<T: Scalar>(ty: PcType) -> Box<dyn LocalPc<T>> {
    match ty {
        PcType::None => Box::new(PcNone),
        PcType::Jacobi => Box::new(Jacobi::new()),
        PcType::Ilu | PcType::BJacobi => Box::new(Ilu0::new()),
    }
}

/// Applies a [`LocalPc`] to the diagonal block of each process: block Jacobi with one block per
/// process. On one process the block is the whole matrix.
pub struct BlockPc<T: Scalar> {
    local: Box<dyn LocalPc<T>>,
    layout: Option<Arc<Layout>>,
}

impl<T: Scalar> BlockPc<T> {
    /// Wraps `local`.
    pub fn new(local: Box<dyn LocalPc<T>>) -> Self {
        BlockPc {
            local,
            layout: None,
        }
    }
}

impl<T: Scalar> Pc<T> for BlockPc<T> {
    #[track_caller]
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        ensure!(
            pmat.rows().same(pmat.cols()),
            Incompatible,
            "a preconditioner needs a square matrix with equal row and column layouts"
        );
        let _e = log_event!("PCSetUp");
        self.layout = None;
        let mut result = self.local.setup(pmat.diag_block());
        if result.is_ok() && on_device(pmat.rows()) {
            result = self.local.setup_vectors(pmat.rows());
        }
        pmat.comm().all_ok(result)?;
        self.layout = Some(pmat.rows().clone());
        Ok(())
    }

    #[track_caller]
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let Some(layout) = &self.layout else {
            bail!(ArgWrong, "the preconditioner is not set up");
        };
        ensure!(
            layout.same(x.layout()) && layout.same(y.layout()),
            Incompatible,
            "the vectors need the layout of the preconditioner matrix"
        );
        let _e = log_event!("PCApply");
        if on_device(layout) {
            return self.local.apply_vectors(x, y);
        }
        self.local.apply(x.cpu()?, y.cpu_mut()?);
        Ok(())
    }

    #[track_caller]
    fn setup_without_matrix(&mut self, layout: &Arc<Layout>) -> Result<()> {
        ensure!(
            !self.local.needs_matrix(),
            ArgWrong,
            "the preconditioner needs a matrix; use -pc_type none or give a preconditioner matrix"
        );
        if on_device(layout) {
            self.local.setup_vectors(layout)?;
        }
        self.layout = Some(layout.clone());
        Ok(())
    }
}

/// The identity.
#[derive(Clone, Copy, Debug, Default)]
pub struct PcNone;

impl<T: Scalar> LocalPc<T> for PcNone {
    fn setup(&mut self, _a: &Csr<T>) -> Result<()> {
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        y.copy_from_slice(x);
    }

    fn needs_matrix(&self) -> bool {
        false
    }

    fn setup_vectors(&mut self, _layout: &Arc<Layout>) -> Result<()> {
        Ok(())
    }

    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        y.copy_from(x)
    }
}

/// The inverse of the diagonal. A zero or missing diagonal entry is replaced by one.
#[derive(Clone, Debug, Default)]
pub struct Jacobi<T: Scalar> {
    inverse: Vec<T>,
    // The inverse as a vector, for apply_vectors.
    vector: Option<Vector<T>>,
}

impl<T: Scalar> Jacobi<T> {
    /// Creates a preconditioner to set up.
    pub fn new() -> Self {
        Jacobi {
            inverse: Vec::new(),
            vector: None,
        }
    }
}

impl<T: Scalar> LocalPc<T> for Jacobi<T> {
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        self.inverse = a
            .diagonal_positions()
            .into_iter()
            .map(|p| match p.map(|p| a.values()[p]) {
                Some(d) if d != T::zero() => T::one() / d,
                _ => T::one(),
            })
            .collect();
        self.vector = None;
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        for ((yi, &xi), &d) in y.iter_mut().zip(x).zip(&self.inverse) {
            *yi = d * xi;
        }
        log::add_flops(x.len() as f64);
    }

    fn setup_vectors(&mut self, layout: &Arc<Layout>) -> Result<()> {
        self.vector = Some(Vector::from_vec(layout, self.inverse.clone())?);
        Ok(())
    }

    #[track_caller]
    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let Some(d) = &self.vector else {
            bail!(ArgWrong, "the preconditioner is not set up for vectors");
        };
        y.pointwise_mult(d, x)
    }
}

/// Incomplete LU factorization without fill, ILU(0), in the natural ordering.
///
/// The factors keep the sparsity pattern of the matrix. A missing diagonal entry or a pivot
/// smaller than `100 * EPSILON` times its row's absolute sum is an error of kind
/// [`ZeroPivot`](oxpetsc_core::ErrorKind::ZeroPivot).
///
/// The triangular solves treat consecutive rows with the same columns together, as PETSc's
/// inode routines do, so a matrix with several degrees of freedom per grid point reads each
/// value of the solution once per point instead of once per row.
#[derive(Clone, Debug)]
pub struct Ilu0<T> {
    factors: Factors<T>,
    flops: f64,
}

#[derive(Clone, Debug)]
enum Factors<T> {
    /// No two consecutive rows have the same columns: the solves go row by row.
    Rows {
        // Strictly lower part of L, which has a unit diagonal.
        lower: Rows<T>,
        // Strictly upper part of U, rows in reverse order so the backward solve reads forward.
        upper: Rows<T>,
        // Inverse diagonal of U, in reverse order.
        inverse_diag: Vec<T>,
    },
    /// The solves go by groups of rows with the same columns.
    Groups {
        // First row and size of each group.
        groups: Vec<(usize, usize)>,
        // The part of L left of each group, in group order.
        lower: Panels<T>,
        // The part of U right of each group, in reverse group order.
        upper: Panels<T>,
        // The square block of each group, row by row: L below the diagonal, U above, and the
        // inverse pivots on the diagonal.
        blocks: Vec<T>,
        block_ptr: Vec<usize>,
    },
}

/// Rows of a sparse matrix in compressed form.
#[derive(Clone, Debug, Default)]
struct Rows<T> {
    ptr: Vec<usize>,
    cols: Vec<LocalIndex>,
    values: Vec<T>,
}

impl<T: Scalar> Rows<T> {
    fn push(&mut self, cols: &[LocalIndex], values: &[T]) {
        if self.ptr.is_empty() {
            self.ptr.push(0);
        }
        self.cols.extend_from_slice(cols);
        self.values.extend_from_slice(values);
        self.ptr.push(self.cols.len());
    }

    /// `s - (row k) . y`, where `y[near] = value`, given in a register to save a reload of the
    /// value just computed. The terms are subtracted in column order.
    #[inline(always)]
    fn minus_dot(&self, k: usize, mut s: T, y: &[T], near: usize, value: T) -> T {
        let range = self.ptr[k]..self.ptr[k + 1];
        for (&c, &v) in self.cols[range.clone()].iter().zip(&self.values[range]) {
            let c = c as usize;
            s -= v * if c == near { value } else { y[c] };
        }
        s
    }
}

/// The largest group of rows the solves treat together.
const MAX_GROUP: usize = 5;

/// For each group, columns outside the group and their values, column by column with one value
/// per row of the group.
#[derive(Clone, Debug, Default)]
struct Panels<T> {
    col_ptr: Vec<usize>,
    cols: Vec<LocalIndex>,
    value_ptr: Vec<usize>,
    values: Vec<T>,
}

impl<T: Scalar> Panels<T> {
    fn push(&mut self, cols: &[LocalIndex], values: impl IntoIterator<Item = T>) {
        if self.col_ptr.is_empty() {
            self.col_ptr.push(0);
            self.value_ptr.push(0);
        }
        self.cols.extend_from_slice(cols);
        self.values.extend(values);
        self.col_ptr.push(self.cols.len());
        self.value_ptr.push(self.values.len());
    }

    /// `s[a] -= sum_c panel[c][a] y[c]` for the `K` rows of panel `k`, where `y[near] = value`
    /// is given in a register to save a reload of the value just computed. Each row subtracts
    /// its terms in column order.
    #[inline(always)]
    fn minus_dot<const K: usize>(&self, k: usize, s: &mut [T; K], y: &[T], near: usize, value: T) {
        let cols = &self.cols[self.col_ptr[k]..self.col_ptr[k + 1]];
        let values = &self.values[self.value_ptr[k]..self.value_ptr[k + 1]];
        for (&c, v) in cols.iter().zip(values.chunks_exact(K)) {
            let c = c as usize;
            let yc = if c == near { value } else { y[c] };
            for a in 0..K {
                s[a] -= v[a] * yc;
            }
        }
    }
}

impl<T: Scalar> Ilu0<T> {
    /// Creates a preconditioner to set up.
    pub fn new() -> Self {
        Ilu0 {
            factors: Factors::Rows {
                lower: Rows::default(),
                upper: Rows::default(),
                inverse_diag: Vec::new(),
            },
            flops: 0.0,
        }
    }
}

/// The triangular solves by groups of rows.
struct GroupSolve<'a, T> {
    lower: &'a Panels<T>,
    upper: &'a Panels<T>,
    blocks: &'a [T],
    block_ptr: &'a [usize],
}

impl<T: Scalar> GroupSolve<'_, T> {
    /// The forward solve with group `g` of `K` rows starting at `start`. Returns the value of
    /// its last row.
    #[inline(always)]
    fn forward<const K: usize>(&self, g: usize, start: usize, x: &[T], y: &mut [T], last: T) -> T {
        let mut s: [T; K] = std::array::from_fn(|a| x[start + a]);
        self.lower
            .minus_dot(g, &mut s, y, start.wrapping_sub(1), last);
        let block = &self.blocks[self.block_ptr[g]..self.block_ptr[g] + K * K];
        for a in 1..K {
            for b in 0..a {
                let t = s[b];
                s[a] -= block[a * K + b] * t;
            }
        }
        y[start..start + K].copy_from_slice(&s);
        s[K - 1]
    }

    /// The backward solve with group `g` of `K` rows starting at `start`, which is panel `k`
    /// of the upper part. Returns the value of its first row.
    #[inline(always)]
    fn backward<const K: usize>(
        &self,
        g: usize,
        k: usize,
        start: usize,
        y: &mut [T],
        last: T,
    ) -> T {
        let mut s: [T; K] = std::array::from_fn(|a| y[start + a]);
        self.upper.minus_dot(k, &mut s, y, start + K, last);
        let block = &self.blocks[self.block_ptr[g]..self.block_ptr[g] + K * K];
        for a in (0..K).rev() {
            for b in a + 1..K {
                let t = s[b];
                s[a] -= block[a * K + b] * t;
            }
            s[a] *= block[a * K + a];
        }
        y[start..start + K].copy_from_slice(&s);
        s[0]
    }
}

impl<T: Scalar> Default for Ilu0<T> {
    fn default() -> Self {
        Ilu0::new()
    }
}

impl<T: Scalar> LocalPc<T> for Ilu0<T> {
    #[track_caller]
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        let n = a.nrows();
        ensure!(
            a.ncols() == n,
            Incompatible,
            "ILU needs a square matrix, not {}x{}",
            n,
            a.ncols()
        );
        let rowptr = a.rowptr();
        let cols = a.col_indices();
        let mut diag = Vec::with_capacity(n);
        for (i, p) in a.diagonal_positions().into_iter().enumerate() {
            let Some(p) = p else {
                bail!(ZeroPivot, "row {i} has no diagonal entry");
            };
            diag.push(p);
        }
        let mut v = a.values().to_vec();
        let mut inverse_diag = vec![T::zero(); n];
        let mut position = vec![usize::MAX; n];
        let tol = 100.0 * <T::Real as RealScalar>::EPSILON.to_f64();
        for i in 0..n {
            let row = rowptr[i]..rowptr[i + 1];
            for k in row.clone() {
                position[cols[k] as usize] = k;
            }
            let row_sum: f64 = v[row.clone()].iter().map(|x| x.abs().to_f64()).sum();
            for k in rowptr[i]..diag[i] {
                let j = cols[k] as usize;
                let l = v[k] * inverse_diag[j];
                v[k] = l;
                for p in diag[j] + 1..rowptr[j + 1] {
                    let q = position[cols[p] as usize];
                    if q != usize::MAX {
                        let u = v[p];
                        v[q] -= l * u;
                    }
                }
            }
            let pivot = v[diag[i]];
            if pivot.abs().to_f64() <= tol * row_sum {
                bail!(ZeroPivot, "zero pivot {pivot} in row {i}");
            }
            inverse_diag[i] = T::one() / pivot;
            for k in row {
                position[cols[k] as usize] = usize::MAX;
            }
        }

        // Rows with the same columns contain each other's diagonals, so their block is dense.
        let row_cols = |i: usize| &cols[rowptr[i]..rowptr[i + 1]];
        let mut groups = Vec::new();
        let mut start = 0;
        while start < n {
            let mut k = 1;
            while k < MAX_GROUP && start + k < n && row_cols(start + k) == row_cols(start) {
                k += 1;
            }
            groups.push((start, k));
            start += k;
        }
        // Flops of the solves without the unit diagonal of L.
        let flops = (2 * (a.nnz() - n) + n) as f64;
        if groups.len() == n {
            let (mut lower, mut upper) = (Rows::default(), Rows::default());
            for i in 0..n {
                let range = rowptr[i]..diag[i];
                lower.push(&cols[range.clone()], &v[range]);
            }
            for i in (0..n).rev() {
                let range = diag[i] + 1..rowptr[i + 1];
                upper.push(&cols[range.clone()], &v[range]);
            }
            inverse_diag.reverse();
            self.factors = Factors::Rows {
                lower,
                upper,
                inverse_diag,
            };
            self.flops = flops;
            return Ok(());
        }
        let mut lower = Panels::default();
        let mut upper = Panels::default();
        let mut blocks = Vec::new();
        let mut block_ptr = vec![0];
        for &(start, k) in &groups {
            let m = diag[start] - rowptr[start];
            let value = |a: usize, p: usize| v[rowptr[start + a] + p];
            lower.push(
                &row_cols(start)[..m],
                (0..m)
                    .flat_map(|p| (0..k).map(move |a| (a, p)))
                    .map(|(a, p)| value(a, p)),
            );
            for a in 0..k {
                for b in 0..k {
                    blocks.push(if a == b {
                        inverse_diag[start + a]
                    } else {
                        value(a, m + b)
                    });
                }
            }
            block_ptr.push(blocks.len());
        }
        for &(start, k) in groups.iter().rev() {
            let (m, len) = (
                diag[start] - rowptr[start],
                rowptr[start + 1] - rowptr[start],
            );
            let value = |a: usize, p: usize| v[rowptr[start + a] + p];
            upper.push(
                &row_cols(start)[m + k..],
                (m + k..len)
                    .flat_map(|p| (0..k).map(move |a| (a, p)))
                    .map(|(a, p)| value(a, p)),
            );
        }
        self.factors = Factors::Groups {
            groups,
            lower,
            upper,
            blocks,
            block_ptr,
        };
        self.flops = flops;
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        let mut last = T::zero();
        match &self.factors {
            Factors::Rows {
                lower,
                upper,
                inverse_diag,
            } => {
                let n = inverse_diag.len();
                for i in 0..n {
                    last = lower.minus_dot(i, x[i], y, i.wrapping_sub(1), last);
                    y[i] = last;
                }
                for (k, &d) in inverse_diag.iter().enumerate() {
                    let i = n - 1 - k;
                    last = upper.minus_dot(k, y[i], y, i + 1, last) * d;
                    y[i] = last;
                }
            }
            Factors::Groups {
                groups,
                lower,
                upper,
                blocks,
                block_ptr,
            } => {
                let solve = GroupSolve {
                    lower,
                    upper,
                    blocks,
                    block_ptr,
                };
                for (g, &(start, k)) in groups.iter().enumerate() {
                    last = match k {
                        1 => solve.forward::<1>(g, start, x, y, last),
                        2 => solve.forward::<2>(g, start, x, y, last),
                        3 => solve.forward::<3>(g, start, x, y, last),
                        4 => solve.forward::<4>(g, start, x, y, last),
                        _ => solve.forward::<MAX_GROUP>(g, start, x, y, last),
                    };
                }
                let ngroups = groups.len();
                for (k, &(start, size)) in groups.iter().rev().enumerate() {
                    let g = ngroups - 1 - k;
                    last = match size {
                        1 => solve.backward::<1>(g, k, start, y, last),
                        2 => solve.backward::<2>(g, k, start, y, last),
                        3 => solve.backward::<3>(g, k, start, y, last),
                        4 => solve.backward::<4>(g, k, start, y, last),
                        _ => solve.backward::<MAX_GROUP>(g, k, start, y, last),
                    };
                }
            }
        }
        log::add_flops(self.flops);
    }
}

/// Runs a local preconditioner in single precision: it is set up from a rounded copy of the
/// matrix, and applied to a rounded copy of `x`.
pub struct SinglePrecision<T: Scalar> {
    inner: Box<dyn LocalPc<T::Single>>,
    // The rounded x and y, sized at setup.
    work: Mutex<[Vec<T::Single>; 2]>,
}

impl<T: Scalar> SinglePrecision<T> {
    /// Wraps `inner`.
    pub fn new(inner: Box<dyn LocalPc<T::Single>>) -> Self {
        SinglePrecision {
            inner,
            work: Mutex::new([Vec::new(), Vec::new()]),
        }
    }
}

impl<T: Scalar> LocalPc<T> for SinglePrecision<T> {
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        let zero = <T::Single as Scalar>::zero();
        let work = self.work.get_mut().unwrap_or_else(|e| e.into_inner());
        *work = [vec![zero; a.ncols()], vec![zero; a.nrows()]];
        self.inner.setup(&a.cast())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        let mut work = self.work.lock().unwrap_or_else(|e| e.into_inner());
        let [xs, ys] = &mut *work;
        let zero = <T::Single as Scalar>::zero();
        xs.resize(x.len(), zero);
        ys.resize(y.len(), zero);
        for (s, v) in xs.iter_mut().zip(x) {
            *s = v.cast();
        }
        self.inner.apply(xs, ys);
        for (yi, v) in y.iter_mut().zip(ys.iter()) {
            *yi = v.cast();
        }
    }

    fn needs_matrix(&self) -> bool {
        self.inner.needs_matrix()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::ErrorKind;

    fn laplacian(n: usize) -> Csr<f64> {
        let mut rowptr = vec![0];
        let mut cols = Vec::new();
        let mut values = Vec::new();
        for i in 0..n {
            for (j, v) in [(i.wrapping_sub(1), -1.0), (i, 2.0), (i + 1, -1.0)] {
                if j < n {
                    cols.push(j as LocalIndex);
                    values.push(v);
                }
            }
            rowptr.push(cols.len());
        }
        Csr::new(n, n, rowptr, cols, values).unwrap()
    }

    #[test]
    fn ilu_of_tridiagonal_is_exact() -> Result<()> {
        // ILU(0) of a tridiagonal matrix is its LU factorization, so B = A^-1.
        let a = laplacian(6);
        let x: Vec<f64> = (0..6).map(|i| 0.1 * (i as f64 + 1.0)).collect();
        let mut b = vec![0.0; 6];
        a.mult(&x, &mut b)?;
        let mut pc = Ilu0::new();
        pc.setup(&a)?;
        let mut y = vec![0.0; 6];
        pc.apply(&b, &mut y);
        for (yi, xi) in y.iter().zip(&x) {
            assert!((yi - xi).abs() < 1e-13);
        }

        let mut single = SinglePrecision::<f64>::new(Box::new(Ilu0::new()));
        single.setup(&a)?;
        single.apply(&b, &mut y);
        let errors: Vec<f64> = y.iter().zip(&x).map(|(yi, xi)| (yi - xi).abs()).collect();
        assert!(errors.iter().all(|&e| e < 1e-5) && errors.iter().any(|&e| e > 1e-12));
        Ok(())
    }

    #[test]
    fn grouped_ilu_of_block_tridiagonal_is_exact() -> Result<()> {
        // Dense blocks of size dof on a tridiagonal block pattern have no fill outside the
        // pattern, so ILU(0) is the LU factorization. The last row stands alone.
        for dof in 1..=6_usize {
            let points = 4_usize;
            let n = dof * points + 1;
            let (mut rowptr, mut cols, mut values) = (vec![0], Vec::new(), Vec::new());
            for i in 0..n {
                let p = (i / dof).min(points - 1);
                let range = if i == n - 1 {
                    vec![n - 2, n - 1]
                } else {
                    let first = p.saturating_sub(1) * dof;
                    let end = ((p + 2) * dof).min(dof * points);
                    let mut r: Vec<usize> = (first..end).collect();
                    if p == points - 1 && i == n - 2 {
                        r.push(n - 1);
                    }
                    r
                };
                for j in range {
                    cols.push(j as LocalIndex);
                    let d = if i == j {
                        10.0
                    } else {
                        -1.0 / (1.0 + (i + 2 * j) as f64)
                    };
                    values.push(d);
                }
                rowptr.push(cols.len());
            }
            let a = Csr::new(n, n, rowptr, cols, values).unwrap();
            let x: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * i as f64).collect();
            let mut b = vec![0.0; n];
            a.mult(&x, &mut b)?;
            let mut pc = Ilu0::new();
            pc.setup(&a)?;
            match &pc.factors {
                Factors::Rows { .. } => assert_eq!(dof, 1),
                Factors::Groups { groups, .. } => {
                    assert!(dof > 1 && groups.iter().all(|&(_, k)| k <= MAX_GROUP));
                }
            }
            let mut y = vec![0.0; n];
            pc.apply(&b, &mut y);
            for (yi, xi) in y.iter().zip(&x) {
                assert!((yi - xi).abs() < 1e-13, "dof {dof}: {yi} != {xi}");
            }
        }
        Ok(())
    }

    #[test]
    fn ilu_zero_pivot() {
        let a = Csr::new(
            2,
            2,
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![1.0, 1.0, 1.0, 1.0],
        )
        .unwrap();
        assert_eq!(
            Ilu0::new().setup(&a).unwrap_err().kind(),
            ErrorKind::ZeroPivot
        );
        let a = Csr::new(2, 2, vec![0, 1, 2], vec![1, 0], vec![1.0, 1.0]).unwrap();
        assert_eq!(
            Ilu0::new().setup(&a).unwrap_err().kind(),
            ErrorKind::ZeroPivot
        );
    }

    #[test]
    fn jacobi_replaces_zero_diagonal() -> Result<()> {
        let a = Csr::new(2, 2, vec![0, 1, 2], vec![0, 0], vec![4.0, 1.0]).unwrap();
        let mut pc = Jacobi::new();
        pc.setup(&a)?;
        let mut y = [0.0; 2];
        pc.apply(&[2.0, 3.0], &mut y);
        assert_eq!(y, [0.5, 3.0]);
        Ok(())
    }
}
