//! Sparse direct factorizations: our supernodal LU and Cholesky, and faer's.

use crate::pc::LocalPc;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::{LuError, cholesky, lu};
use faer::sparse::{FaerError, SparseColMatRef, SymbolicSparseColMatRef};
use faer::traits::ComplexField;
use faer::{Conj, MatMut, Par, Side};
use oxpetsc_core::{Complex, Prefixed, Result, Scalar, bail, ensure, log, option_choices};
use oxpetsc_mat::Csr;
use std::sync::Mutex;

/// The factorization a [`Direct`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factorization {
    /// LU (PETSc's `-pc_type lu`): by default oxpetsc's supernodal LU in nested dissection
    /// order with static pivots, or faer's with partial pivoting ([`DirectConfig::solver`]).
    Lu,
    /// Cholesky `L L^H` of a Hermitian positive definite matrix with a fill-reducing ordering
    /// (PETSc's `-pc_type cholesky`).
    Cholesky,
}

/// The library that factors LU, and Cholesky for vectors in CUDA memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactorSolver {
    /// faer: LU with partial pivoting in COLAMD order, or Cholesky in nested dissection order,
    /// on the host. For vectors in CUDA memory
    /// the factors are computed on the host and the solves run on the device.
    Faer,
    /// NVIDIA's cuDSS, loaded at run time: analysis, factorization, and solves on the device.
    Cudss,
    /// oxpetsc's own supernodal factorization in nested dissection order, on the host or, for
    /// vectors in CUDA memory, on the device (the analysis stays on the host). LU pivots
    /// statically: tiny pivots are raised to `sqrt(eps)` times the largest entry, without row
    /// exchanges.
    Oxpetsc,
}

option_choices!(FactorSolver {
    "faer" => FactorSolver::Faer,
    "cudss" => FactorSolver::Cudss,
    "oxpetsc" => FactorSolver::Oxpetsc,
});

/// The settings of direct solves. Start from [`DirectConfig::default`] and change fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DirectConfig {
    /// The library: by default oxpetsc's (faer for scalar types without CUDA kernels in CUDA
    /// memory).
    pub solver: Option<FactorSolver>,
    /// cuDSS: factors and solves that repeat bit for bit, whose solves take up to twice as long.
    pub deterministic: bool,
    /// The host threads of the reordering (cuDSS's and oxpetsc's); by default the cores over
    /// the processes on the node.
    pub threads: Option<usize>,
}

impl Default for DirectConfig {
    fn default() -> Self {
        DirectConfig {
            solver: None,
            deterministic: true,
            threads: None,
        }
    }
}

impl DirectConfig {
    /// Reads the `-pc_factor_*` options, starting from `self`.
    ///
    /// # Errors
    ///
    /// `Options` if an option has an invalid value.
    pub fn read(mut self, opts: &Prefixed) -> Result<DirectConfig> {
        opts.section("Direct solves (LU, Cholesky)");
        let o = opts.with_prefix("pc_factor_");
        self.solver = o
            .read_optional("mat_solver_type", "oxpetsc", "library that factors")?
            .or(self.solver);
        self.deterministic = o.read(
            "cudss_deterministic",
            self.deterministic,
            "cuDSS factors and solves that repeat bit for bit",
        )?;
        self.threads = o
            .read_optional(
                "threads",
                "the cores over the processes on the node",
                "host threads of the reordering",
            )?
            .or(self.threads);
        Ok(self)
    }
}

/// A sparse direct solve, `B = A^-1` (PETSc's `-pc_type lu` and `-pc_type cholesky`), by
/// oxpetsc's supernodal factors or the faer crate.
///
/// The analysis of the pattern (ordering and symbolic factorization) is kept while the matrix
/// keeps its [`Csr::pattern_id`], so a new setup with new values only factors again. As with
/// [`Ilu0`](crate::Ilu0), the analyses of two patterns are kept. faer supports `f32`, `f64`, and
/// their complex types; other scalar types give `Unsupported`. Our LU does not exchange rows,
/// so [`Matched`](crate::Matched) puts large entries on the diagonal first where some are
/// missing or small.
///
/// For vectors in CUDA memory ([`LocalPc::setup_device`]), LU and Cholesky factor and solve on
/// the device by oxpetsc's kernels, or by cuDSS on request ([`DirectConfig::solver`]). With
/// faer there, the factors are computed on the host and the solves run on the device; LU then
/// uses faer's simplicial factorization with columns in nested dissection order, since faer
/// keeps its supernodal LU factors private.
pub struct Direct<T> {
    kind: Factorization,
    config: DirectConfig,
    #[cfg(feature = "cuda")]
    cudss: Option<crate::cudss::CudssFactors<T>>,
    #[cfg(feature = "cuda")]
    native: Option<crate::supernodal_cuda::SupernodalFactors<T>>,
    typed: Option<Typed>,
    flops: f64,
    // Whether the factors are for solves in CUDA memory, and their copy there.
    device: bool,
    #[cfg(feature = "cuda")]
    on_device: Option<crate::factor_cuda::DeviceFactors<T>>,
    _scalar: std::marker::PhantomData<fn(T)>,
}

/// The factors in faer's scalar type.
enum Typed {
    F32(Slots<f32>),
    F64(Slots<f64>),
    C32(Slots<Complex<f32>>),
    C64(Slots<Complex<f64>>),
}

/// The factors of the current pattern and of the one before.
struct Slots<F> {
    current: Option<Factors<F>>,
    other: Option<Factors<F>>,
}

impl<F> Default for Slots<F> {
    fn default() -> Self {
        Slots {
            current: None,
            other: None,
        }
    }
}

enum Symbolic {
    // oxpetsc's LU or Cholesky, whose analysis is in its numeric part.
    Supernodal,
    Lu(lu::SymbolicLu<usize>),
    // The column order of a simplicial LU, forward and inverse.
    Columns(Vec<usize>, Vec<usize>),
    Cholesky(cholesky::SymbolicCholesky<usize>),
}

enum Numeric<F> {
    Supernodal(Box<crate::supernodal::Supernodal<F>>),
    Lu(Box<lu::NumericLu<usize, F>>),
    // Simplicial LU, whose factors a device can solve with, and the row permutation.
    SimplicialLu(
        Box<lu::simplicial::SimplicialLu<usize, F>>,
        Vec<usize>,
        Vec<usize>,
    ),
    // The factor's values and the inverses of its diagonal (supernodal only).
    Cholesky(Vec<F>, Vec<F>),
}

/// The factors of one pattern. The rows of the matrix are read as columns, so faer factors
/// `A^T`, and the solves undo the transpose.
struct Factors<F> {
    pattern: u64,
    // Factored as `L D L^T`: the values were symmetric.
    sym: bool,
    device: bool,
    n: usize,
    rowptr: Vec<usize>,
    cols: Vec<usize>,
    values: Vec<F>,
    symbolic: Symbolic,
    numeric: Numeric<F>,
    factor_scratch: MemBuffer,
    // The right-hand side in faer's type, the solve's workspace, and gathered rows.
    solve: Mutex<(Vec<F>, MemBuffer, Vec<F>)>,
}

fn faer_error(e: FaerError) -> oxpetsc_core::Error {
    oxpetsc_core::Error::new(
        oxpetsc_core::ErrorKind::OutOfRange,
        format!("the direct factorization failed: {e:?}"),
    )
}

impl<F: Scalar + ComplexField> Factors<F> {
    /// Orders and factors the pattern of `a` symbolically.
    #[track_caller]
    fn analyze<T: Scalar>(
        kind: Factorization,
        a: &Csr<T>,
        device: bool,
        ours: Option<usize>,
        sym: bool,
    ) -> Result<Self> {
        let n = a.nrows();
        let rowptr = a.rowptr().to_vec();
        let cols: Vec<usize> = a.col_indices().iter().map(|&c| c as usize).collect();
        let pattern = SymbolicSparseColMatRef::new_checked(n, n, &rowptr, None, &cols);
        let par = Par::Seq;
        let (symbolic, numeric, factor, solve) = match kind {
            Factorization::Lu if device => {
                // Simplicial factors, which faer exposes, for the device's solves, with columns
                // in nested dissection order: it fills less than COLAMD on grids and meshes.
                let (fwd, inv) = nested_dissection(n, &rowptr, &cols);
                let factor =
                    lu::simplicial::factorize_simplicial_numeric_lu_scratch::<usize, F>(n, n);
                let solve = lu::simplicial::solve_in_place_scratch::<usize, F>(n, 1, par);
                let numeric = Numeric::SimplicialLu(Box::default(), vec![0; n], vec![0; n]);
                (Symbolic::Columns(fwd, inv), numeric, factor, solve)
            }
            _ if ours.is_some() => {
                let threads = ours.expect("checked by the guard");
                let lu = kind == Factorization::Lu;
                let f = crate::supernodal::Supernodal::new(n, &rowptr, &cols, threads, lu, sym)?;
                let numeric = Numeric::Supernodal(Box::new(f));
                let none = faer::dyn_stack::StackReq::EMPTY;
                (Symbolic::Supernodal, numeric, none, none)
            }
            Factorization::Lu => {
                let s =
                    lu::factorize_symbolic_lu(pattern, Default::default()).map_err(faer_error)?;
                let factor = s.factorize_numeric_lu_scratch::<F>(par, Default::default());
                // Solves may transpose or not, so reserve both scratch sizes.
                let solve = s
                    .solve_transpose_in_place_scratch::<F>(1, par)
                    .or(s.solve_in_place_scratch::<F>(1, par));
                (Symbolic::Lu(s), Numeric::Lu(Box::default()), factor, solve)
            }
            Factorization::Cholesky => {
                // Nested dissection, as C PETSc's default: it fills less than faer's AMD on
                // grids and meshes.
                let (fwd, inv) = nested_dissection(n, &rowptr, &cols);
                let ordering = cholesky::SymmetricOrdering::Custom(
                    faer::perm::PermRef::new_checked(&fwd, &inv, n),
                );
                let s = cholesky::factorize_symbolic_cholesky(
                    pattern,
                    Side::Lower,
                    ordering,
                    Default::default(),
                )
                .map_err(faer_error)?;
                let factor = s.factorize_numeric_llt_scratch::<F>(par, Default::default());
                let solve = s.solve_in_place_scratch::<F>(1, par);
                let values = vec![F::zero(); s.len_val()];
                (
                    Symbolic::Cholesky(s),
                    Numeric::Cholesky(values, Vec::new()),
                    factor,
                    solve,
                )
            }
        };
        Ok(Factors {
            pattern: a.pattern_id(),
            sym: sym && ours.is_some() && kind == Factorization::Lu,
            device,
            n,
            rowptr,
            cols,
            values: Vec::with_capacity(a.nnz()),
            symbolic,
            numeric,
            factor_scratch: MemBuffer::new(factor),
            solve: Mutex::new((vec![F::zero(); n], MemBuffer::new(solve), Vec::new())),
        })
    }

    /// Factors the values of `a`, whose pattern was analyzed.
    #[track_caller]
    fn factor<T: Scalar>(&mut self, a: &Csr<T>) -> Result<()> {
        self.values.clear();
        self.values.extend(a.values().iter().map(|v| v.cast::<F>()));
        let pattern =
            SymbolicSparseColMatRef::new_checked(self.n, self.n, &self.rowptr, None, &self.cols);
        let mat = SparseColMatRef::new(pattern, &self.values);
        let stack = MemStack::new(&mut self.factor_scratch);
        match (&self.symbolic, &mut self.numeric) {
            (Symbolic::Supernodal, Numeric::Supernodal(f)) => f.factor(&self.values)?,
            (Symbolic::Lu(s), Numeric::Lu(numeric)) => {
                match s.factorize_numeric_lu(numeric, mat, Par::Seq, stack, Default::default()) {
                    Ok(_) => {}
                    Err(LuError::SymbolicSingular { index }) => {
                        bail!(ZeroPivot, "the matrix is structurally singular at {index}")
                    }
                    Err(LuError::Generic(e)) => return Err(faer_error(e)),
                }
            }
            (Symbolic::Columns(cf, ci), Numeric::SimplicialLu(numeric, fwd, inv)) => {
                match lu::simplicial::factorize_simplicial_numeric_lu(
                    fwd,
                    inv,
                    numeric,
                    mat,
                    faer::perm::PermRef::new_checked(cf, ci, self.n),
                    stack,
                ) {
                    Ok(()) => {}
                    Err(LuError::SymbolicSingular { index }) => {
                        bail!(ZeroPivot, "the matrix is structurally singular at {index}")
                    }
                    Err(LuError::Generic(e)) => return Err(faer_error(e)),
                }
            }
            (Symbolic::Cholesky(s), Numeric::Cholesky(values, inv_diag)) => {
                // A^T = conj(A) for a Hermitian A, so factoring A^T factors conj(A).
                match s.factorize_numeric_llt(
                    values,
                    mat,
                    Side::Lower,
                    Default::default(),
                    Par::Seq,
                    stack,
                    Default::default(),
                ) {
                    Ok(_) => {}
                    Err(e) => bail!(
                        ZeroPivot,
                        "the matrix is not positive definite ({e:?}); use pc_type lu"
                    ),
                }
                if let cholesky::SymbolicCholeskyRaw::Supernodal(sn) = s.raw() {
                    inv_diag.clear();
                    for k in 0..sn.n_supernodes() {
                        let ncols = sn.supernode_end()[k] - sn.supernode_begin()[k];
                        let block = &values[sn.col_ptr_for_val()[k]..sn.col_ptr_for_val()[k + 1]];
                        let nrows = block.len() / ncols;
                        inv_diag.extend((0..ncols).map(|j| F::one() / block[j * nrows + j]));
                    }
                }
            }
            _ => unreachable!("the numeric factors match the symbolic ones"),
        }
        Ok(())
    }

    /// Solves `A y = x`, or `A^T y = x` with `transpose`.
    fn solve<T: Scalar>(&self, x: &[T], y: &mut [T], transpose: bool) {
        let mut scratch = self.solve.lock().expect("a solve does not panic");
        let (rhs, buffer, gathered) = &mut *scratch;
        if let Numeric::Supernodal(lu) = &self.numeric {
            lu.solve(x, y, transpose, rhs, gathered);
            return;
        }
        if let (Symbolic::Cholesky(s), Numeric::Cholesky(values, inv_diag)) =
            (&self.symbolic, &self.numeric)
        {
            if let cholesky::SymbolicCholeskyRaw::Supernodal(_) = s.raw() {
                // faer holds the factors of conj(A), which is A^T.
                supernodal_solve(s, values, inv_diag, !transpose, x, y, rhs);
                return;
            }
        }
        for (r, &xi) in rhs.iter_mut().zip(x) {
            *r = xi.cast();
        }
        let n = self.n;
        let b = MatMut::from_column_major_slice_mut(rhs, n, 1);
        let stack = MemStack::new(buffer);
        match (&self.symbolic, &self.numeric) {
            // faer holds the factors of A^T.
            (Symbolic::Lu(s), Numeric::Lu(numeric)) => {
                let lu = lu::LuRef::new_unchecked(s, numeric);
                if transpose {
                    lu.solve_in_place_with_conj(Conj::No, b, Par::Seq, stack);
                } else {
                    lu.solve_transpose_in_place_with_conj(Conj::No, b, Par::Seq, stack);
                }
            }
            (Symbolic::Columns(cf, ci), Numeric::SimplicialLu(numeric, fwd, inv)) => {
                let rows = faer::perm::PermRef::new_checked(fwd, inv, n);
                let columns = faer::perm::PermRef::new_checked(cf, ci, n);
                if transpose {
                    numeric.solve_in_place_with_conj(rows, columns, Conj::No, b, Par::Seq, stack);
                } else {
                    numeric.solve_transpose_in_place_with_conj(
                        rows,
                        columns,
                        Conj::No,
                        b,
                        Par::Seq,
                        stack,
                    );
                }
            }
            // faer holds the factors of conj(A), which is A^T.
            (Symbolic::Cholesky(s), Numeric::Cholesky(values, _)) => {
                let conj = if transpose { Conj::No } else { Conj::Yes };
                cholesky::LltRef::new(s, values).solve_in_place_with_conj(conj, b, Par::Seq, stack);
            }
            _ => unreachable!("the numeric factors match the symbolic ones"),
        }
        for (yi, r) in y.iter_mut().zip(rhs.iter()) {
            *yi = r.cast();
        }
    }

    /// Flops of one solve. faer does not report the size of its supernodal LU factors, so LU
    /// solves count none.
    fn flops(&self) -> f64 {
        match &self.numeric {
            Numeric::Supernodal(lu) => 2.0 * lu.nnz() as f64,
            Numeric::Lu(_) => 0.0,
            Numeric::SimplicialLu(numeric, _, _) => {
                let nnz = numeric.l_factor_unsorted().compute_nnz()
                    + numeric.u_factor_unsorted().compute_nnz();
                2.0 * nnz as f64
            }
            Numeric::Cholesky(values, _) => 4.0 * values.len() as f64,
        }
    }
}

impl<F: Scalar + ComplexField> Factors<F> {
    /// The factors as the permutations and triangles of a solve in CUDA memory, `y = Q U^-1
    /// L^-1 P x`, for solves with the matrix (not its transpose).
    #[cfg(feature = "cuda")]
    fn device_parts<T: Scalar>(&self) -> DeviceParts<T> {
        let n = self.n;
        let identity: Vec<usize> = (0..n).collect();
        match (&self.symbolic, &self.numeric) {
            (Symbolic::Cholesky(s), Numeric::Cholesky(values, _)) => {
                // faer factors the transpose, conj(A) = L L^H; the host solves conj(L) z = P x,
                // then L^T y = z.
                let (col_ptr, rows, vals) = cholesky_columns(s, values);
                let upper = by_columns(n, &col_ptr, &rows, &vals, false, |v| v.cast::<T>());
                let lower = by_columns(n, &col_ptr, &rows, &vals, true, |v| {
                    Scalar::conj(v).cast::<T>()
                });
                let (pre, post) = match s.perm() {
                    Some(p) => (p.arrays().0.to_vec(), p.arrays().1.to_vec()),
                    None => (identity.clone(), identity),
                };
                (pre, post, lower, upper)
            }
            (Symbolic::Columns(cf, _), Numeric::SimplicialLu(numeric, _, inv)) => {
                // A^T = P^T L U Q: solve U^T, then L^T (unit), as faer's transposed solve.
                let triangle = |m: SparseColMatRef<'_, usize, F>| {
                    by_columns(n, m.col_ptr(), m.row_idx(), m.val(), false, |v| {
                        v.cast::<T>()
                    })
                };
                let lower = triangle(numeric.u_factor_unsorted());
                let mut upper = triangle(numeric.l_factor_unsorted());
                upper.inv_diag = None;
                (cf.clone(), inv.clone(), lower, upper)
            }
            _ => unreachable!("device factors are Cholesky or simplicial LU"),
        }
    }
}

#[cfg(feature = "cuda")]
type DeviceParts<T> = (
    Vec<usize>,
    Vec<usize>,
    crate::factor_cuda::HostTriangle<T>,
    crate::factor_cuda::HostTriangle<T>,
);

/// The nested dissection order of a pattern, forward and inverse.
pub(crate) fn nested_dissection(
    n: usize,
    rowptr: &[usize],
    cols: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let fwd = crate::order::nested_dissection(n, rowptr, cols);
    let mut inv = vec![0; n];
    for (new, &old) in fwd.iter().enumerate() {
        inv[old] = new;
    }
    (fwd, inv)
}

/// The columns of a Cholesky factor, by column offsets, rows, and values, the diagonal among
/// them.
#[cfg(feature = "cuda")]
fn cholesky_columns<F: Scalar>(
    s: &cholesky::SymbolicCholesky<usize>,
    values: &[F],
) -> (Vec<usize>, Vec<usize>, Vec<F>) {
    match s.raw() {
        cholesky::SymbolicCholeskyRaw::Simplicial(sym) => (
            sym.col_ptr().to_vec(),
            sym.row_idx().to_vec(),
            values.to_vec(),
        ),
        cholesky::SymbolicCholeskyRaw::Supernodal(sn) => {
            let (begin, end, rowp, valp, rows) = (
                sn.supernode_begin(),
                sn.supernode_end(),
                sn.col_ptr_for_row_idx(),
                sn.col_ptr_for_val(),
                sn.row_idx(),
            );
            let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
            for k in 0..sn.n_supernodes() {
                let (start, ncols) = (begin[k], end[k] - begin[k]);
                let block = &values[valp[k]..valp[k + 1]];
                let nrows = block.len() / ncols;
                let below = &rows[rowp[k]..][..nrows - ncols];
                for j in 0..ncols {
                    let col = &block[j * nrows..][..nrows];
                    for (i, &v) in col.iter().enumerate().take(ncols).skip(j) {
                        idx.push(start + i);
                        val.push(v);
                    }
                    for (&r, &v) in below.iter().zip(&col[ncols..]) {
                        idx.push(r);
                        val.push(v);
                    }
                    ptr.push(idx.len());
                }
            }
            (ptr, idx, val)
        }
    }
}

/// The strict triangle of the transpose of a triangular matrix stored by columns, or with
/// `as_stored` of the matrix itself, by rows: values mapped by `f`, and the inverses of the
/// diagonal mapped by `f`.
#[cfg(feature = "cuda")]
fn by_columns<F: Scalar, T: Scalar>(
    n: usize,
    col_ptr: &[usize],
    rows: &[usize],
    vals: &[F],
    as_stored: bool,
    f: impl Fn(F) -> T,
) -> crate::factor_cuda::HostTriangle<T> {
    let row_of = |r: usize, c: usize| if as_stored { (r, c) } else { (c, r) };
    let mut rowptr = vec![0; n + 1];
    for c in 0..n {
        for &r in &rows[col_ptr[c]..col_ptr[c + 1]] {
            if r != c {
                rowptr[row_of(r, c).0 + 1] += 1;
            }
        }
    }
    for i in 0..n {
        rowptr[i + 1] += rowptr[i];
    }
    let mut inv_diag = vec![T::one(); n];
    let mut cols = vec![0 as oxpetsc_core::LocalIndex; rowptr[n]];
    let mut values = vec![T::zero(); rowptr[n]];
    let mut next = rowptr[..n].to_vec();
    for c in 0..n {
        for k in col_ptr[c]..col_ptr[c + 1] {
            let r = rows[k];
            if r == c {
                inv_diag[c] = f(F::one() / vals[k]);
            } else {
                let (i, j) = row_of(r, c);
                cols[next[i]] = j as oxpetsc_core::LocalIndex;
                values[next[i]] = f(vals[k]);
                next[i] += 1;
            }
        }
    }
    crate::factor_cuda::HostTriangle {
        rowptr,
        cols,
        values,
        inv_diag: Some(inv_diag),
    }
}

/// Solves `L L^H y = x` (`conj(L) L^T` with `conj`) on faer's supernodal factor in the
/// order of `symbolic`: column sweeps forward, row sweeps back, one right-hand side.
fn supernodal_solve<F: Scalar, T: Scalar>(
    symbolic: &cholesky::SymbolicCholesky<usize>,
    values: &[F],
    inv_diag: &[F],
    conj: bool,
    x: &[T],
    y: &mut [T],
    w: &mut [F],
) {
    let cholesky::SymbolicCholeskyRaw::Supernodal(s) = symbolic.raw() else {
        unreachable!("the factor is supernodal")
    };
    let perm = symbolic.perm();
    let c = |v: F| if conj { Scalar::conj(v) } else { v };
    match perm {
        Some(p) => {
            for (wi, &old) in w.iter_mut().zip(p.arrays().0) {
                *wi = x[old].cast();
            }
        }
        None => {
            for (wi, &xi) in w.iter_mut().zip(x) {
                *wi = xi.cast();
            }
        }
    }
    let (begin, end, rowp, valp, rows) = (
        s.supernode_begin(),
        s.supernode_end(),
        s.col_ptr_for_row_idx(),
        s.col_ptr_for_val(),
        s.row_idx(),
    );
    // Supernode `k`: its first column, pattern below the diagonal block, and values.
    let node = |k: usize| {
        let (start, ncols) = (begin[k], end[k] - begin[k]);
        let block = &values[valp[k]..valp[k + 1]];
        let nrows = block.len() / ncols;
        (
            start,
            ncols,
            nrows,
            &rows[rowp[k]..][..nrows - ncols],
            block,
        )
    };
    // The rows of a supernode below its diagonal block, gathered.
    let mut t: Vec<F> = Vec::new();
    for k in 0..s.n_supernodes() {
        let (start, ncols, nrows, pattern, block) = node(k);
        t.clear();
        t.resize(pattern.len(), F::zero());
        for j in 0..ncols {
            let col = &block[j * nrows..][..nrows];
            let xj = w[start + j] * c(inv_diag[start + j]);
            w[start + j] = xj;
            for (i, &lij) in col.iter().enumerate().take(ncols).skip(j + 1) {
                w[start + i] -= c(lij) * xj;
            }
            for (ti, &lij) in t.iter_mut().zip(&col[ncols..]) {
                *ti += c(lij) * xj;
            }
        }
        for (&row, &ti) in pattern.iter().zip(&t) {
            w[row] -= ti;
        }
    }
    for k in (0..s.n_supernodes()).rev() {
        let (start, ncols, nrows, pattern, block) = node(k);
        t.clear();
        t.extend(pattern.iter().map(|&row| w[row]));
        for j in (0..ncols).rev() {
            let col = &block[j * nrows..][..nrows];
            let mut sum = w[start + j];
            for (i, &lij) in col.iter().enumerate().take(ncols).skip(j + 1) {
                sum -= Scalar::conj(c(lij)) * w[start + i];
            }
            for (&ti, &lij) in t.iter().zip(&col[ncols..]) {
                sum -= Scalar::conj(c(lij)) * ti;
            }
            w[start + j] = sum * Scalar::conj(c(inv_diag[start + j]));
        }
    }
    match perm {
        Some(p) => {
            for (&new, yi) in p.arrays().1.iter().zip(y.iter_mut()) {
                *yi = w[new].cast();
            }
        }
        None => {
            for (yi, &wi) in y.iter_mut().zip(w.iter()) {
                *yi = wi.cast();
            }
        }
    }
}

/// Whether the values equal their transpose exactly (a stored entry needs its mirror).
fn is_symmetric<T: Scalar>(a: &Csr<T>) -> bool {
    let n = a.nrows();
    if a.ncols() != n {
        return false;
    }
    let (rp, ci, v) = (a.rowptr(), a.col_indices(), a.values());
    for i in 0..n {
        for e in rp[i]..rp[i + 1] {
            let j = ci[e] as usize;
            if j == i {
                continue;
            }
            let row = &ci[rp[j]..rp[j + 1]];
            match row.binary_search(&(i as _)) {
                Ok(k) if v[rp[j] + k] == v[e] => {}
                _ => return false,
            }
        }
    }
    true
}

impl<F: Scalar + ComplexField> Slots<F> {
    #[track_caller]
    fn setup<T: Scalar>(
        &mut self,
        kind: Factorization,
        a: &Csr<T>,
        device: bool,
        ours: Option<usize>,
    ) -> Result<f64> {
        let key = Some((a.pattern_id(), device));
        let key_of = |f: &Option<Factors<F>>| f.as_ref().map(|f| (f.pattern, f.device));
        // An LU of symmetric values is `L D L^T`, half the work and storage; checked at every
        // setup, since values change under a pattern.
        let sym = kind == Factorization::Lu && ours.is_some() && is_symmetric(a);
        if key_of(&self.current) != key {
            std::mem::swap(&mut self.current, &mut self.other);
            if key_of(&self.current) != key {
                self.current = None;
                self.current = Some(Factors::analyze(kind, a, device, ours, sym)?);
            }
        }
        if self.current.as_ref().is_some_and(|f| f.sym && !sym) {
            self.current = Some(Factors::analyze(kind, a, device, ours, false)?);
        }
        let factors = self
            .current
            .as_mut()
            .expect("the factors were just analyzed");
        factors.factor(a)?;
        Ok(factors.flops())
    }

    #[cfg(feature = "cuda")]
    fn current(&self) -> &Factors<F> {
        self.current.as_ref().expect("the preconditioner is set up")
    }

    fn apply<T: Scalar>(&self, x: &[T], y: &mut [T], transpose: bool) {
        self.current
            .as_ref()
            .expect("the preconditioner is set up")
            .solve(x, y, transpose);
    }
}

impl<T: Scalar> Direct<T> {
    /// Creates a direct solve to set up.
    pub fn new(kind: Factorization) -> Self {
        Direct::with_config(kind, DirectConfig::default())
    }

    /// Creates a direct solve with `config`.
    pub fn with_config(kind: Factorization, config: DirectConfig) -> Self {
        Direct {
            kind,
            config,
            #[cfg(feature = "cuda")]
            cudss: None,
            #[cfg(feature = "cuda")]
            native: None,
            typed: None,
            flops: 0.0,
            device: false,
            #[cfg(feature = "cuda")]
            on_device: None,
            _scalar: std::marker::PhantomData,
        }
    }

    /// Solves `A^T y = x` after setup (PETSc's `PCApplyTranspose`).
    ///
    /// # Panics
    ///
    /// If the solve is not set up.
    pub fn apply_transpose(&self, x: &[T], y: &mut [T]) {
        self.solve(x, y, true);
    }

    /// Whether host factors are ours.
    fn ours_on_host(&self) -> bool {
        self.config.solver != Some(FactorSolver::Faer)
    }

    /// The library that factors for vectors in CUDA memory.
    #[cfg(feature = "cuda")]
    #[track_caller]
    fn device_solver(&self) -> Result<FactorSolver> {
        Ok(match self.config.solver {
            Some(FactorSolver::Cudss) => {
                oxpetsc_core::cudss::api()?;
                FactorSolver::Cudss
            }
            Some(FactorSolver::Oxpetsc) => FactorSolver::Oxpetsc,
            Some(FactorSolver::Faer) => FactorSolver::Faer,
            None if oxpetsc_vec::cuda::suffix::<T>().is_some() => FactorSolver::Oxpetsc,
            None => FactorSolver::Faer,
        })
    }

    /// Factors `src` with our kernels, analyzing its pattern first if it is new.
    #[cfg(feature = "cuda")]
    #[track_caller]
    fn setup_native(
        &mut self,
        cuda: &std::sync::Arc<oxpetsc_core::cuda::Cuda>,
        pattern: u64,
        src: &crate::cudss::Source<'_, T>,
    ) -> Result<()> {
        self.on_device = None;
        self.typed = None;
        self.cudss = None;
        if self.native.as_ref().map(|f| f.pattern()) != Some(pattern) {
            self.native = None;
            let threads = self
                .config
                .threads
                .unwrap_or_else(crate::order::default_threads);
            self.native = Some(crate::supernodal_cuda::SupernodalFactors::new(
                cuda, self.kind, pattern, src, threads,
            )?);
        }
        let f = self.native.as_mut().expect("made above");
        f.factor(src)?;
        self.flops = f.flops();
        Ok(())
    }

    /// Factors `src` with cuDSS, analyzing its pattern first if it is new.
    #[cfg(feature = "cuda")]
    #[track_caller]
    fn setup_cudss(
        &mut self,
        cuda: &std::sync::Arc<oxpetsc_core::cuda::Cuda>,
        pattern: u64,
        src: &crate::cudss::Source<'_, T>,
    ) -> Result<()> {
        self.on_device = None;
        self.typed = None;
        self.native = None;
        if self.cudss.as_ref().map(|f| f.pattern()) != Some(pattern) {
            self.cudss = None;
            self.cudss = Some(crate::cudss::CudssFactors::new(
                cuda,
                self.kind,
                &self.config,
                pattern,
                src,
            )?);
        }
        let f = self.cudss.as_mut().expect("made above");
        f.factor(src)?;
        self.flops = f.flops();
        Ok(())
    }

    fn solve(&self, x: &[T], y: &mut [T], transpose: bool) {
        match self.typed.as_ref().expect("the preconditioner is set up") {
            Typed::F32(s) => s.apply(x, y, transpose),
            Typed::F64(s) => s.apply(x, y, transpose),
            Typed::C32(s) => s.apply(x, y, transpose),
            Typed::C64(s) => s.apply(x, y, transpose),
        }
        log::add_flops(self.flops);
    }
}

impl<T: Scalar> LocalPc<T> for Direct<T> {
    #[track_caller]
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        let n = a.nrows();
        ensure!(
            a.ncols() == n,
            Incompatible,
            "a direct solve needs a square matrix, not {}x{}",
            n,
            a.ncols()
        );
        let ours = (!self.device && self.ours_on_host()).then(|| {
            self.config
                .threads
                .unwrap_or_else(crate::order::default_threads)
        });
        let bits = 8 * std::mem::size_of::<T::Real>();
        let typed = match &mut self.typed {
            Some(typed) => typed,
            None => self.typed.insert(match (T::IS_DUAL, T::IS_COMPLEX, bits) {
                (false, false, 32) => Typed::F32(Slots::default()),
                (false, false, 64) => Typed::F64(Slots::default()),
                (false, true, 32) => Typed::C32(Slots::default()),
                (false, true, 64) => Typed::C64(Slots::default()),
                _ => bail!(Unsupported, "faer has no direct solve for {}", T::NAME),
            }),
        };
        let device = self.device;
        self.flops = match typed {
            Typed::F32(s) => s.setup(self.kind, a, device, ours)?,
            Typed::F64(s) => s.setup(self.kind, a, device, ours)?,
            Typed::C32(s) => s.setup(self.kind, a, device, ours)?,
            Typed::C64(s) => s.setup(self.kind, a, device, ours)?,
        };
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        self.solve(x, y, false);
    }

    #[cfg(feature = "cuda")]
    #[track_caller]
    fn setup_device(
        &mut self,
        a: &Csr<T>,
        layout: &std::sync::Arc<oxpetsc_vec::Layout>,
    ) -> Result<()> {
        ensure!(
            layout.local_size() == a.nrows(),
            Incompatible,
            "{} rows for vectors of {} entries",
            a.nrows(),
            layout.local_size()
        );
        let Some(cuda) = layout.comm().device().cuda() else {
            bail!(Unsupported, "the layout's communicator has no CUDA device");
        };
        match self.device_solver()? {
            FactorSolver::Cudss => {
                return self.setup_cudss(cuda, a.pattern_id(), &crate::cudss::Source::Host(a));
            }
            FactorSolver::Oxpetsc => {
                return self.setup_native(cuda, a.pattern_id(), &crate::cudss::Source::Host(a));
            }
            FactorSolver::Faer => {}
        }
        self.cudss = None;
        self.native = None;
        self.on_device = None;
        self.device = true;
        let result = self.setup(a);
        self.device = false;
        result?;
        let (pre, post, lower, upper) = match self.typed.as_ref().expect("set up above") {
            Typed::F32(s) => s.current().device_parts::<T>(),
            Typed::F64(s) => s.current().device_parts::<T>(),
            Typed::C32(s) => s.current().device_parts::<T>(),
            Typed::C64(s) => s.current().device_parts::<T>(),
        };
        self.on_device = Some(crate::factor_cuda::DeviceFactors::new(
            cuda, &pre, &post, &lower, &upper,
        )?);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[track_caller]
    fn setup_device_block(&mut self, pmat: &oxpetsc_mat::CsrMat<T>) -> Result<()> {
        let Some(cuda) = pmat.comm().device().cuda().cloned() else {
            bail!(Unsupported, "the matrix's communicator has no CUDA device");
        };
        let solver = self.device_solver()?;
        if solver == FactorSolver::Faer {
            return self.setup_device(pmat.diag_block(), pmat.rows());
        }
        let pattern = pmat.pattern_ids().0;
        pmat.with_device_blocks(|diag, _| {
            let src = crate::cudss::Source::Device(diag);
            if solver == FactorSolver::Cudss {
                self.setup_cudss(&cuda, pattern, &src)
            } else {
                self.setup_native(&cuda, pattern, &src)
            }
        })
    }

    fn pivots(&self, device: bool) -> bool {
        // Cholesky keeps the symmetry; faer's LU and cuDSS exchange rows, ours does not.
        if self.kind == Factorization::Cholesky {
            return true;
        }
        #[cfg(feature = "cuda")]
        if device {
            return !matches!(self.device_solver(), Ok(FactorSolver::Oxpetsc));
        }
        let _ = device;
        !self.ours_on_host()
    }

    #[cfg(feature = "cuda")]
    #[track_caller]
    fn apply_vectors(
        &self,
        x: &oxpetsc_vec::Vector<T>,
        y: &mut oxpetsc_vec::Vector<T>,
    ) -> Result<()> {
        if let Some(f) = &self.cudss {
            let (Some(src), Some(dst)) = (x.device_ptr(), y.device_ptr_mut()) else {
                bail!(Unsupported, "the vectors are not in CUDA memory");
            };
            // SAFETY: both vectors hold the n entries of the factored matrix in CUDA memory.
            unsafe { f.apply(src, dst)? };
            log::add_flops(self.flops);
            return Ok(());
        }
        if let Some(f) = &self.native {
            let (Some(src), Some(dst)) = (x.device_ptr(), y.device_ptr_mut()) else {
                bail!(Unsupported, "the vectors are not in CUDA memory");
            };
            // SAFETY: both vectors hold the n entries of the factored matrix in CUDA memory.
            unsafe { f.apply(src, dst)? };
            log::add_flops(self.flops);
            return Ok(());
        }
        let Some(d) = &self.on_device else {
            bail!(
                ArgWrong,
                "the preconditioner is not set up for vectors in CUDA memory"
            );
        };
        let (Some(src), Some(dst)) = (x.device_ptr(), y.device_ptr_mut()) else {
            bail!(Unsupported, "the vectors are not in CUDA memory");
        };
        // SAFETY: both vectors hold the n entries of the factored matrix in CUDA memory.
        unsafe { d.apply(src, dst)? };
        log::add_flops(self.flops);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::{Dual, ErrorKind, LocalIndex, RealScalar};

    /// A five-point pattern on an `m` by `m` grid with entries from `entry(i, j)`.
    fn grid<T: Scalar>(m: usize, entry: impl Fn(usize, usize) -> T) -> Csr<T> {
        let n = m * m;
        let (mut rowptr, mut cols, mut values) = (vec![0], Vec::new(), Vec::new());
        for i in 0..n {
            let (x, y) = (i % m, i / m);
            let mut near = vec![i];
            if y > 0 {
                near.push(i - m);
            }
            if x > 0 {
                near.push(i - 1);
            }
            if x + 1 < m {
                near.push(i + 1);
            }
            if y + 1 < m {
                near.push(i + m);
            }
            near.sort();
            for j in near {
                cols.push(j as LocalIndex);
                values.push(entry(i, j));
            }
            rowptr.push(cols.len());
        }
        Csr::new(n, n, rowptr, cols, values).unwrap()
    }

    /// `|A y - b| / |b|` after a solve with `pc`.
    fn residual<T: Scalar>(pc: &Direct<T>, a: &Csr<T>) -> f64 {
        let n = a.nrows();
        let b: Vec<T> = (0..n)
            .map(|i| T::from_parts((i as f64).sin(), 0.5))
            .collect();
        let mut y = vec![T::zero(); n];
        pc.apply(&b, &mut y);
        let mut ay = vec![T::zero(); n];
        a.mult(&y, &mut ay).unwrap();
        let norm = |v: &[T]| v.iter().map(|x| x.abs_sqr().to_f64()).sum::<f64>().sqrt();
        let r: Vec<T> = ay.iter().zip(&b).map(|(&p, &q)| p - q).collect();
        norm(&r) / norm(&b)
    }

    /// faer's LU, which exchanges rows.
    fn faer_lu<T: Scalar>() -> Direct<T> {
        let config = DirectConfig {
            solver: Some(FactorSolver::Faer),
            ..Default::default()
        };
        Direct::with_config(Factorization::Lu, config)
    }

    /// A nonsymmetric matrix that needs pivoting in some rows.
    fn nonsymmetric(i: usize, j: usize, seed: f64) -> f64 {
        let h = ((i * 7 + j * 3) as f64 * seed).sin();
        if i == j { 0.1 * h } else { 1.0 + h }
    }

    #[test]
    fn transposed_solves() -> Result<()> {
        let a = grid(9, |i, j| nonsymmetric(i, j, 0.3));
        let n = a.nrows();
        let x: Vec<f64> = (0..n).map(|i| (0.3 * i as f64).sin()).collect();
        let mut pc = faer_lu();
        pc.setup(&a)?;
        let mut y = vec![0.0; n];
        pc.apply_transpose(&x, &mut y);
        // A^T y = x, with A^T y summed by rows of A.
        let mut aty = vec![0.0; n];
        for (i, &yi) in y.iter().enumerate() {
            let (cols, vals) = a.row(i);
            for (&c, &v) in cols.iter().zip(vals) {
                aty[c as usize] += v * yi;
            }
        }
        let err = aty
            .iter()
            .zip(&x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-12, "{err}");
        Ok(())
    }

    #[test]
    fn lu_solves_in_every_precision() -> Result<()> {
        // The larger grid takes faer's supernodal path.
        for m in [9, 60] {
            let a = grid(m, |i, j| nonsymmetric(i, j, 0.3));
            for kind in [Factorization::Lu, Factorization::Cholesky] {
                let spd = grid(m, |i, j| if i == j { 4.0 } else { -1.0 });
                let a = if kind == Factorization::Lu { &a } else { &spd };
                let mut pc = if kind == Factorization::Lu {
                    faer_lu()
                } else {
                    Direct::new(kind)
                };
                pc.setup(a)?;
                assert!(residual(&pc, a) < 1e-11, "{kind:?} on {m}x{m}");
            }
        }
        let a = grid(9, |i, j| nonsymmetric(i, j, 0.3));
        let a32 = a.cast::<f32>();
        let mut pc = faer_lu();
        pc.setup(&a32)?;
        assert!(residual(&pc, &a32) < 1e-4);
        let c = grid(9, |i, j| {
            Complex::new(nonsymmetric(i, j, 0.3), nonsymmetric(j, i, 0.7))
        });
        let mut pc = faer_lu();
        pc.setup(&c)?;
        assert!(residual(&pc, &c) < 1e-12);
        Ok(())
    }

    #[test]
    fn our_lu_solves_without_pivoting() -> Result<()> {
        // Diagonally dominant and nonsymmetric; the larger grids give wide supernodes.
        let dominant = |i: usize, j: usize| {
            if i == j {
                5.0
            } else {
                -1.0 + 0.5 * ((3 * i + j) as f64).sin()
            }
        };
        for m in [3, 9, 60, 150] {
            let a = grid(m, dominant);
            let mut pc = Direct::new(Factorization::Lu);
            pc.setup(&a)?;
            assert!(residual(&pc, &a) < 1e-13, "{m}x{m}: {}", residual(&pc, &a));
            let n = a.nrows();
            let x: Vec<f64> = (0..n).map(|i| (0.3 * i as f64).cos()).collect();
            let mut y = vec![0.0; n];
            pc.apply_transpose(&x, &mut y);
            let mut aty = vec![0.0; n];
            for (i, &yi) in y.iter().enumerate() {
                let (cols, vals) = a.row(i);
                for (&c, &v) in cols.iter().zip(vals) {
                    aty[c as usize] += v * yi;
                }
            }
            let err = aty
                .iter()
                .zip(&x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-13, "transpose {m}x{m}: {err}");
        }
        let c = grid(40, |i, j| {
            Complex::new(dominant(i, j), 0.3 * dominant(j, i))
        });
        let mut pc = Direct::new(Factorization::Lu);
        pc.setup(&c)?;
        assert!(residual(&pc, &c) < 1e-13);
        let a32 = grid(40, dominant).cast::<f32>();
        let mut pc = Direct::new(Factorization::Lu);
        pc.setup(&a32)?;
        assert!(residual(&pc, &a32) < 1e-5);
        Ok(())
    }

    #[test]
    fn cholesky_solves_hermitian_systems() -> Result<()> {
        let laplacian = |i: usize, j: usize| if i == j { 4.0 } else { -1.0 };
        // Hermitian, with an antisymmetric imaginary part, and diagonally dominant.
        let hermitian = |i: usize, j: usize| {
            let im = 0.3 * ((i + j) as f64).sin();
            let im = if i < j { im } else { -im };
            if i == j {
                Complex::new(4.5, 0.0)
            } else {
                Complex::new(-1.0, im)
            }
        };
        let faer = DirectConfig {
            solver: Some(FactorSolver::Faer),
            ..Default::default()
        };
        // The larger grids give wide supernodes.
        for m in [3, 9, 60, 150] {
            for config in [DirectConfig::default(), faer] {
                let a = grid(m, laplacian);
                let mut pc = Direct::with_config(Factorization::Cholesky, config);
                pc.setup(&a)?;
                assert!(residual(&pc, &a) < 1e-12, "{m}x{m}: {}", residual(&pc, &a));
                let c = grid(m, hermitian);
                let mut pc = Direct::with_config(Factorization::Cholesky, config);
                pc.setup(&c)?;
                assert!(residual(&pc, &c) < 1e-12, "{m}x{m}: {}", residual(&pc, &c));
                // A^T y = x, with A^T y summed by rows of A.
                let n = c.nrows();
                let x: Vec<Complex<f64>> = (0..n)
                    .map(|i| Complex::new((0.3 * i as f64).cos(), 0.2))
                    .collect();
                let mut y = vec![Complex::new(0.0, 0.0); n];
                pc.apply_transpose(&x, &mut y);
                let mut aty = vec![Complex::new(0.0, 0.0); n];
                for (i, &yi) in y.iter().enumerate() {
                    let (cols, vals) = c.row(i);
                    for (&col, &v) in cols.iter().zip(vals) {
                        aty[col as usize] += v * yi;
                    }
                }
                let err = aty
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| (a - b).norm())
                    .fold(0.0, f64::max);
                assert!(err < 1e-12, "transpose {m}x{m}: {err}");
            }
        }
        let a32 = grid(40, laplacian).cast::<f32>();
        let mut pc = Direct::new(Factorization::Cholesky);
        pc.setup(&a32)?;
        assert!(residual(&pc, &a32) < 1e-5);
        Ok(())
    }

    #[test]
    fn symmetric_lu_is_ldlt() -> Result<()> {
        // Indefinite: the diagonal changes sign.
        let indefinite = |i: usize, j: usize| {
            if i == j {
                if i % 3 == 0 { -4.5 } else { 4.5 }
            } else {
                -1.0
            }
        };
        let complex_symmetric = |i: usize, j: usize| {
            if i == j {
                Complex::new(4.5, 0.5)
            } else {
                Complex::new(-1.0, 0.3 * ((i + j) as f64).sin())
            }
        };
        for m in [3, 9, 60, 150] {
            let a = grid(m, indefinite);
            let mut pc = Direct::new(Factorization::Lu);
            pc.setup(&a)?;
            assert!(residual(&pc, &a) < 1e-10, "{m}x{m}: {}", residual(&pc, &a));
            let c = grid(m, complex_symmetric);
            let mut pc = Direct::new(Factorization::Lu);
            pc.setup(&c)?;
            assert!(residual(&pc, &c) < 1e-12, "{m}x{m}: {}", residual(&pc, &c));
            // A^T = A.
            let n = c.nrows();
            let x: Vec<Complex<f64>> = (0..n)
                .map(|i| Complex::new((0.3 * i as f64).cos(), 0.2))
                .collect();
            let (mut y, mut ay) = (
                vec![Complex::new(0.0, 0.0); n],
                vec![Complex::new(0.0, 0.0); n],
            );
            pc.apply_transpose(&x, &mut y);
            c.mult(&y, &mut ay)?;
            let err = ay
                .iter()
                .zip(&x)
                .map(|(a, b)| (a - b).norm())
                .fold(0.0, f64::max);
            assert!(err < 1e-12, "transpose {m}x{m}: {err}");
        }
        // The same pattern, symmetric and then not.
        let mut a = grid(20, indefinite);
        let mut pc = Direct::new(Factorization::Lu);
        pc.setup(&a)?;
        assert!(residual(&pc, &a) < 1e-10);
        let b = grid(20, |i, j| {
            nonsymmetric(i, j, 0.4) + if i == j { 6.0 } else { 0.0 }
        });
        a.values_mut().copy_from_slice(b.values());
        pc.setup(&a)?;
        assert!(residual(&pc, &a) < 1e-12);
        Ok(())
    }

    #[test]
    fn new_values_and_patterns_factor_again() -> Result<()> {
        // Ours does not exchange rows: give it a heavier diagonal.
        for (mut pc, shift) in [(faer_lu(), 0.0), (Direct::new(Factorization::Lu), 6.0)] {
            let entry = |i: usize, j: usize, seed: f64| {
                nonsymmetric(i, j, seed) + if i == j { shift } else { 0.0 }
            };
            let mut a = grid(8, |i, j| entry(i, j, 0.3));
            let other = grid(5, |i, j| entry(i, j, 0.9));
            for seed in [0.3, 1.1, 2.3] {
                a.values_mut()
                    .copy_from_slice(grid(8, |i, j| entry(i, j, seed)).values());
                pc.setup(&a)?;
                assert!(residual(&pc, &a) < 1e-12);
                pc.setup(&other)?;
                assert!(residual(&pc, &other) < 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn failures_are_errors() {
        let indefinite = grid(4, |i, j| if i == j { -4.0 } else { -1.0 });
        let mut pc = Direct::new(Factorization::Cholesky);
        assert_eq!(
            pc.setup(&indefinite).unwrap_err().kind(),
            ErrorKind::ZeroPivot
        );
        // Two rows with one shared column: structurally singular.
        let singular = Csr::new(2, 2, vec![0, 1, 2], vec![0, 0], vec![1.0, 2.0]).unwrap();
        let mut pc = faer_lu();
        assert_eq!(
            pc.setup(&singular).unwrap_err().kind(),
            ErrorKind::ZeroPivot
        );
        let dual = grid(3, |i, j| {
            Dual::<f64, 1>::from_parts(nonsymmetric(i, j, 0.3), 0.0)
        });
        let mut pc = Direct::new(Factorization::Lu);
        assert_eq!(pc.setup(&dual).unwrap_err().kind(), ErrorKind::Unsupported);
    }
}
