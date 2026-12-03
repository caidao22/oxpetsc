//! Preconditioners.

use oxpetsc_core::{
    Comm, FromOption, LocalIndex, Prefixed, RealScalar, Result, Scalar, bail, ensure, log,
    log_event, options::parse_choice,
};
use oxpetsc_mat::{Csr, CsrMat};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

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

impl FromOption for PcType {
    fn parse_option(value: &str) -> std::result::Result<Self, String> {
        parse_choice(
            value,
            &[
                ("none", PcType::None),
                ("jacobi", PcType::Jacobi),
                ("ilu", PcType::Ilu),
                ("bjacobi", PcType::BJacobi),
            ],
        )
    }
}

/// The precision a local preconditioner stores and applies its data in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// The precision of the solver.
    Same,
    /// Single precision, through [`SinglePrecision`].
    Single,
}

impl FromOption for Precision {
    fn parse_option(value: &str) -> std::result::Result<Self, String> {
        parse_choice(
            value,
            &[("same", Precision::Same), ("single", Precision::Single)],
        )
    }
}

/// Creates the preconditioner the options select (`-pc_type`, `-pc_precision`, `-sub_pc_type`,
/// `-sub_pc_precision`). The default is ILU(0) on one process and block Jacobi with ILU(0) on
/// more. The block Jacobi precision defaults to `-pc_precision`.
pub(crate) fn from_options<T: Scalar>(opts: &Prefixed, comm: &Comm) -> Result<Box<dyn Pc<T>>> {
    let default = if comm.size() == 1 {
        PcType::Ilu
    } else {
        PcType::BJacobi
    };
    let precision = opts.get_or("pc_precision", Precision::Same)?;
    let local = match opts.get("pc_type")?.unwrap_or(default) {
        PcType::Ilu if comm.size() > 1 => bail!(
            Unsupported,
            "pc_type ilu needs one process; use pc_type bjacobi with sub_pc_type ilu"
        ),
        PcType::BJacobi => {
            let sub = opts.with_prefix("sub_");
            let ty = sub.get("pc_type")?.unwrap_or(PcType::Ilu);
            ensure!(
                ty != PcType::BJacobi,
                Options,
                "sub_pc_type cannot be bjacobi"
            );
            local_in(ty, sub.get_or("pc_precision", precision)?)
        }
        ty => local_in(ty, precision),
    };
    Ok(Box::new(BlockPc::new(local)))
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
        let result = self.local.setup(pmat.diag_block());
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
        self.local.apply(x.as_slice(), y.as_mut_slice());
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
}

/// The inverse of the diagonal. A zero or missing diagonal entry is replaced by one.
#[derive(Clone, Debug, Default)]
pub struct Jacobi<T> {
    inverse: Vec<T>,
}

impl<T: Scalar> Jacobi<T> {
    /// Creates a preconditioner to set up.
    pub fn new() -> Self {
        Jacobi {
            inverse: Vec::new(),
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
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        for ((yi, &xi), &d) in y.iter_mut().zip(x).zip(&self.inverse) {
            *yi = d * xi;
        }
        log::add_flops(x.len() as f64);
    }
}

/// Incomplete LU factorization without fill, ILU(0), in the natural ordering.
///
/// The factors keep the sparsity pattern of the matrix. A missing diagonal entry or a pivot
/// smaller than `100 * EPSILON` times its row's absolute sum is an error of kind
/// [`ZeroPivot`](oxpetsc_core::ErrorKind::ZeroPivot).
#[derive(Clone, Debug)]
pub struct Ilu0<T> {
    // Strictly lower part of L, which has a unit diagonal.
    lower: Rows<T>,
    // Strictly upper part of U, rows in reverse order so the backward solve reads forward.
    upper: Rows<T>,
    // Inverse diagonal of U, in reverse order.
    inverse_diag: Vec<T>,
}

/// Rows of a sparse matrix in compressed form.
#[derive(Clone, Debug, Default)]
struct Rows<T> {
    ptr: Vec<usize>,
    cols: Vec<LocalIndex>,
    values: Vec<T>,
}

impl<T: Scalar> Rows<T> {
    fn new(n: usize) -> Self {
        Rows {
            ptr: Vec::with_capacity(n + 1),
            cols: Vec::new(),
            values: Vec::new(),
        }
    }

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

impl<T: Scalar> Ilu0<T> {
    /// Creates a preconditioner to set up.
    pub fn new() -> Self {
        Ilu0 {
            lower: Rows::new(0),
            upper: Rows::new(0),
            inverse_diag: Vec::new(),
        }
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
        let (mut lower, mut upper) = (Rows::new(n), Rows::new(n));
        for i in 0..n {
            let range = rowptr[i]..diag[i];
            lower.push(&cols[range.clone()], &v[range]);
        }
        for i in (0..n).rev() {
            let range = diag[i] + 1..rowptr[i + 1];
            upper.push(&cols[range.clone()], &v[range]);
        }
        inverse_diag.reverse();
        *self = Ilu0 {
            lower,
            upper,
            inverse_diag,
        };
        Ok(())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        let n = self.inverse_diag.len();
        let mut last = T::zero();
        for i in 0..n {
            last = self.lower.minus_dot(i, x[i], y, i.wrapping_sub(1), last);
            y[i] = last;
        }
        for (k, &d) in self.inverse_diag.iter().enumerate() {
            let i = n - 1 - k;
            last = self.upper.minus_dot(k, y[i], y, i + 1, last) * d;
            y[i] = last;
        }
        log::add_flops((2 * (self.lower.cols.len() + self.upper.cols.len()) + n) as f64);
    }
}

/// Runs a local preconditioner in single precision: it is set up from a rounded copy of the
/// matrix, and applied to a rounded copy of `x`.
pub struct SinglePrecision<T: Scalar> {
    inner: Box<dyn LocalPc<T::Single>>,
}

impl<T: Scalar> SinglePrecision<T> {
    /// Wraps `inner`.
    pub fn new(inner: Box<dyn LocalPc<T::Single>>) -> Self {
        SinglePrecision { inner }
    }
}

impl<T: Scalar> LocalPc<T> for SinglePrecision<T> {
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        self.inner.setup(&a.cast())
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        let xs: Vec<T::Single> = x.iter().map(|v| v.cast()).collect();
        let mut ys = vec![<T::Single as Scalar>::zero(); y.len()];
        self.inner.apply(&xs, &mut ys);
        for (yi, v) in y.iter_mut().zip(ys) {
            *yi = v.cast();
        }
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
