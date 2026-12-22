//! Sparse direct factorizations from the faer crate.

use crate::pc::LocalPc;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::{LuError, cholesky, lu};
use faer::sparse::{FaerError, SparseColMatRef, SymbolicSparseColMatRef};
use faer::traits::ComplexField;
use faer::{Conj, MatMut, Par, Side};
use oxpetsc_core::{Complex, Result, Scalar, bail, ensure, log};
use oxpetsc_mat::Csr;
use std::sync::Mutex;

/// The factorization a [`Direct`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factorization {
    /// LU with partial pivoting and a column ordering (PETSc's `-pc_type lu`).
    Lu,
    /// Cholesky `L L^H` of a Hermitian positive definite matrix with a fill-reducing ordering
    /// (PETSc's `-pc_type cholesky`).
    Cholesky,
}

/// A sparse direct solve, `B = A^-1`, by the faer crate (PETSc's `-pc_type lu` and
/// `-pc_type cholesky`).
///
/// The analysis of the pattern (ordering and symbolic factorization) is kept while the matrix
/// keeps its [`Csr::pattern_id`], so a new setup with new values only factors again. As with
/// [`Ilu0`](crate::Ilu0), the analyses of two patterns are kept. faer supports `f32`, `f64`, and
/// their complex types; other scalar types give `Unsupported`.
pub struct Direct<T> {
    kind: Factorization,
    typed: Option<Typed>,
    flops: f64,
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
    Lu(lu::SymbolicLu<usize>),
    Cholesky(cholesky::SymbolicCholesky<usize>),
}

enum Numeric<F> {
    Lu(Box<lu::NumericLu<usize, F>>),
    // The factor's values and the inverses of its diagonal (supernodal only).
    Cholesky(Vec<F>, Vec<F>),
}

/// The factors of one pattern. The rows of the matrix are read as columns, so faer factors
/// `A^T`, and the solves undo the transpose.
struct Factors<F> {
    pattern: u64,
    n: usize,
    rowptr: Vec<usize>,
    cols: Vec<usize>,
    values: Vec<F>,
    symbolic: Symbolic,
    numeric: Numeric<F>,
    factor_scratch: MemBuffer,
    // The right-hand side in faer's type and the solve's workspace.
    solve: Mutex<(Vec<F>, MemBuffer)>,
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
    fn analyze<T: Scalar>(kind: Factorization, a: &Csr<T>) -> Result<Self> {
        let n = a.nrows();
        let rowptr = a.rowptr().to_vec();
        let cols: Vec<usize> = a.col_indices().iter().map(|&c| c as usize).collect();
        let pattern = SymbolicSparseColMatRef::new_checked(n, n, &rowptr, None, &cols);
        let par = Par::Seq;
        let (symbolic, numeric, factor, solve) = match kind {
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
                let fwd = crate::order::nested_dissection(n, &rowptr, &cols);
                let mut inv = vec![0; n];
                for (new, &old) in fwd.iter().enumerate() {
                    inv[old] = new;
                }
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
            n,
            rowptr,
            cols,
            values: Vec::with_capacity(a.nnz()),
            symbolic,
            numeric,
            factor_scratch: MemBuffer::new(factor),
            solve: Mutex::new((vec![F::zero(); n], MemBuffer::new(solve))),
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
            (Symbolic::Lu(s), Numeric::Lu(numeric)) => {
                match s.factorize_numeric_lu(numeric, mat, Par::Seq, stack, Default::default()) {
                    Ok(_) => {}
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
        let (rhs, buffer) = &mut *scratch;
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
            Numeric::Lu(_) => 0.0,
            Numeric::Cholesky(values, _) => 4.0 * values.len() as f64,
        }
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

impl<F: Scalar + ComplexField> Slots<F> {
    #[track_caller]
    fn setup<T: Scalar>(&mut self, kind: Factorization, a: &Csr<T>) -> Result<f64> {
        let pattern = a.pattern_id();
        if self.current.as_ref().map(|f| f.pattern) != Some(pattern) {
            std::mem::swap(&mut self.current, &mut self.other);
            if self.current.as_ref().map(|f| f.pattern) != Some(pattern) {
                self.current = None;
                self.current = Some(Factors::analyze(kind, a)?);
            }
        }
        let factors = self
            .current
            .as_mut()
            .expect("the factors were just analyzed");
        factors.factor(a)?;
        Ok(factors.flops())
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
        Direct {
            kind,
            typed: None,
            flops: 0.0,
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
        self.flops = match typed {
            Typed::F32(s) => s.setup(self.kind, a)?,
            Typed::F64(s) => s.setup(self.kind, a)?,
            Typed::C32(s) => s.setup(self.kind, a)?,
            Typed::C64(s) => s.setup(self.kind, a)?,
        };
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        self.solve(x, y, false);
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
        let mut pc = Direct::new(Factorization::Lu);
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
                let mut pc = Direct::new(kind);
                pc.setup(a)?;
                assert!(residual(&pc, a) < 1e-11, "{kind:?} on {m}x{m}");
            }
        }
        let a = grid(9, |i, j| nonsymmetric(i, j, 0.3));
        let a32 = a.cast::<f32>();
        let mut pc = Direct::new(Factorization::Lu);
        pc.setup(&a32)?;
        assert!(residual(&pc, &a32) < 1e-4);
        let c = grid(9, |i, j| {
            Complex::new(nonsymmetric(i, j, 0.3), nonsymmetric(j, i, 0.7))
        });
        let mut pc = Direct::new(Factorization::Lu);
        pc.setup(&c)?;
        assert!(residual(&pc, &c) < 1e-12);
        Ok(())
    }

    #[test]
    fn cholesky_solves_hermitian_systems() -> Result<()> {
        let laplacian = |i: usize, j: usize| if i == j { 4.0 } else { -1.0 };
        let a = grid(9, laplacian);
        let mut pc = Direct::new(Factorization::Cholesky);
        pc.setup(&a)?;
        assert!(residual(&pc, &a) < 1e-12);
        // A Hermitian matrix with an antisymmetric imaginary part.
        let c = grid(9, |i, j| {
            let im = if i < j {
                0.3
            } else if i > j {
                -0.3
            } else {
                0.0
            };
            Complex::new(laplacian(i, j), im)
        });
        let mut pc = Direct::new(Factorization::Cholesky);
        pc.setup(&c)?;
        assert!(residual(&pc, &c) < 1e-12);
        Ok(())
    }

    #[test]
    fn new_values_and_patterns_factor_again() -> Result<()> {
        let mut a = grid(8, |i, j| nonsymmetric(i, j, 0.3));
        let other = grid(5, |i, j| nonsymmetric(i, j, 0.9));
        let mut pc = Direct::new(Factorization::Lu);
        for seed in [0.3, 1.1, 2.3] {
            a.values_mut()
                .copy_from_slice(grid(8, |i, j| nonsymmetric(i, j, seed)).values());
            pc.setup(&a)?;
            assert!(residual(&pc, &a) < 1e-12);
            pc.setup(&other)?;
            assert!(residual(&pc, &other) < 1e-12);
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
        let mut pc = Direct::new(Factorization::Lu);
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
