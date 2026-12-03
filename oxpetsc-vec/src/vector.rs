//! Distributed vectors (PETSc's `Vec`).

use crate::Layout;
use oxpetsc_core::{ReduceOp, Result, Scalar, ensure, log, log_event};
use std::sync::Arc;

/// Vector norms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormType {
    /// Sum of absolute values.
    One,
    /// Euclidean norm.
    Two,
    /// Largest absolute value.
    Infinity,
}

/// A distributed vector. Each process stores the entries its [`Layout`] assigns to it.
///
/// Operations that combine vectors require the same layout. Reductions such as
/// [`Vector::dot`] and [`Vector::norm`] are collective. Elementwise operations are local.
///
/// # Examples
///
/// ```
/// use oxpetsc_core::Comm;
/// use oxpetsc_vec::{Layout, NormType, Vector};
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// // A parallel program passes `env.world()` instead of the serial communicator.
/// let layout = Layout::from_global(&Comm::serial(), 3)?;
/// let x = Vector::<f64>::from_vec(&layout, vec![3.0, 0.0, 4.0])?;
/// let mut y = x.duplicate();
/// y.set(1.0);
/// y.axpy(2.0, &x)?;
/// assert_eq!(y.as_slice(), [7.0, 1.0, 9.0]);
/// assert_eq!(x.norm(NormType::Two)?, 5.0);
/// assert_eq!(x.dot(&y)?, 57.0);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Vector<T: Scalar> {
    layout: Arc<Layout>,
    data: Vec<T>,
}

/// Partial sums per SIMD lane, so the compiler can vectorize reductions without reordering
/// floating-point additions itself.
const LANES: usize = 8;

/// The products `sum_i x[i] conj(y[i])` for `N` vectors in one pass over `x`.
fn dots<T: Scalar, const N: usize>(x: &[T], ys: [&[T]; N]) -> [T; N] {
    assert!(ys.iter().all(|y| y.len() == x.len()));
    let mut acc = [[T::zero(); LANES]; N];
    let body = x.len() - x.len() % LANES;
    for i in (0..body).step_by(LANES) {
        let c = &x[i..i + LANES];
        for (a, y) in acc.iter_mut().zip(&ys) {
            let y = &y[i..i + LANES];
            for l in 0..LANES {
                a[l] += c[l] * y[l].conj();
            }
        }
    }
    let mut sums = [T::zero(); N];
    for ((s, a), y) in sums.iter_mut().zip(&acc).zip(&ys) {
        *s = lanes_sum(a);
        for i in body..x.len() {
            *s += x[i] * y[i].conj();
        }
    }
    sums
}

/// `sum_i |x[i]|^2`, with partial sums per lane as [`dots`].
fn sum_sqr<T: Scalar>(x: &[T]) -> T::Real {
    let mut acc = [<T::Real as Scalar>::zero(); LANES];
    let chunks = x.chunks_exact(LANES);
    let rest = chunks.remainder();
    for c in chunks {
        for l in 0..LANES {
            acc[l] += c[l].abs_sqr();
        }
    }
    let mut s = lanes_sum(&acc);
    for v in rest {
        s += v.abs_sqr();
    }
    s
}

/// Pairwise sum of the lanes.
fn lanes_sum<T: Scalar>(a: &[T; LANES]) -> T {
    let mut v = *a;
    let mut w = LANES;
    while w > 1 {
        w /= 2;
        for l in 0..w {
            let u = v[l + w];
            v[l] += u;
        }
    }
    v[0]
}

fn flops(n: usize) {
    log::add_flops(n as f64);
}

impl<T: Scalar> Vector<T> {
    /// Creates a vector of zeros.
    pub fn new(layout: &Arc<Layout>) -> Self {
        Vector {
            layout: layout.clone(),
            data: vec![T::zero(); layout.local_size()],
        }
    }

    /// Creates a vector from this process's entries.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `data` does not have the local size of `layout`.
    #[track_caller]
    pub fn from_vec(layout: &Arc<Layout>, data: Vec<T>) -> Result<Self> {
        ensure!(
            data.len() == layout.local_size(),
            Incompatible,
            "{} local values do not match the local size {}",
            data.len(),
            layout.local_size()
        );
        Ok(Vector {
            layout: layout.clone(),
            data,
        })
    }

    /// A vector of zeros with the same layout.
    pub fn duplicate(&self) -> Self {
        Vector::new(&self.layout)
    }

    /// The layout.
    pub fn layout(&self) -> &Arc<Layout> {
        &self.layout
    }

    /// The communicator.
    pub fn comm(&self) -> &oxpetsc_core::Comm {
        self.layout.comm()
    }

    /// This process's entries.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// This process's entries, for writing.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Returns this process's entries.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    #[track_caller]
    fn check<U: Scalar>(&self, other: &Vector<U>) -> Result<()> {
        ensure!(
            self.layout.same(&other.layout),
            Incompatible,
            "vector layouts differ: global sizes {} and {}",
            self.layout.global_size(),
            other.layout.global_size()
        );
        Ok(())
    }

    /// Sets every entry to `a`.
    pub fn set(&mut self, a: T) {
        self.data.fill(a);
    }

    /// Copies the entries of `x`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn copy_from(&mut self, x: &Vector<T>) -> Result<()> {
        self.check(x)?;
        self.data.copy_from_slice(&x.data);
        Ok(())
    }

    /// `self = a * self`.
    pub fn scale(&mut self, a: T) {
        let _e = log_event!("VecScale");
        self.data.iter_mut().for_each(|v| *v *= a);
        flops(self.data.len());
    }

    /// `self = self + a * x`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn axpy(&mut self, a: T, x: &Vector<T>) -> Result<()> {
        self.check(x)?;
        let _e = log_event!("VecAXPY");
        self.data
            .iter_mut()
            .zip(&x.data)
            .for_each(|(s, &xi)| *s += a * xi);
        flops(2 * self.data.len());
        Ok(())
    }

    /// `self = x + a * self`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn aypx(&mut self, a: T, x: &Vector<T>) -> Result<()> {
        self.check(x)?;
        let _e = log_event!("VecAYPX");
        self.data
            .iter_mut()
            .zip(&x.data)
            .for_each(|(s, &xi)| *s = xi + a * *s);
        flops(2 * self.data.len());
        Ok(())
    }

    /// `self = a * x + b * self`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn axpby(&mut self, a: T, b: T, x: &Vector<T>) -> Result<()> {
        self.check(x)?;
        let _e = log_event!("VecAXPBY");
        self.data
            .iter_mut()
            .zip(&x.data)
            .for_each(|(s, &xi)| *s = a * xi + b * *s);
        flops(3 * self.data.len());
        Ok(())
    }

    /// `self = a * x + y`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` or `y` has a different layout.
    #[track_caller]
    pub fn waxpy(&mut self, a: T, x: &Vector<T>, y: &Vector<T>) -> Result<()> {
        self.check(x)?;
        self.check(y)?;
        let _e = log_event!("VecWAXPY");
        for ((s, &xi), &yi) in self.data.iter_mut().zip(&x.data).zip(&y.data) {
            *s = a * xi + yi;
        }
        flops(2 * self.data.len());
        Ok(())
    }

    /// `self = self + sum_j alphas[j] * xs[j]`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `alphas` and `xs` differ in length, or if a vector in `xs` has a different
    /// layout.
    #[track_caller]
    pub fn maxpy(&mut self, alphas: &[T], xs: &[&Vector<T>]) -> Result<()> {
        ensure!(
            alphas.len() == xs.len(),
            Incompatible,
            "{} coefficients for {} vectors",
            alphas.len(),
            xs.len()
        );
        for x in xs {
            self.check(x)?;
        }
        let _e = log_event!("VecMAXPY");
        // As in PETSc, the first len % 4 vectors go in one pass, then four per pass.
        let split = xs.len() % 4;
        let groups = std::iter::once((&alphas[..split], &xs[..split]))
            .chain(alphas[split..].chunks(4).zip(xs[split..].chunks(4)));
        let d = &mut self.data;
        for group in groups {
            match group {
                ([], []) => {}
                (&[a], [x]) => {
                    for (s, &x) in d.iter_mut().zip(&x.data) {
                        *s += a * x;
                    }
                }
                (&[a, b], [x, y]) => {
                    for ((s, &x), &y) in d.iter_mut().zip(&x.data).zip(&y.data) {
                        *s += a * x + b * y;
                    }
                }
                (&[a, b, c], [x, y, z]) => {
                    for (((s, &x), &y), &z) in d.iter_mut().zip(&x.data).zip(&y.data).zip(&z.data) {
                        *s += a * x + b * y + c * z;
                    }
                }
                (&[a, b, c, e], [x, y, z, w]) => {
                    let it = d.iter_mut().zip(&x.data).zip(&y.data).zip(&z.data);
                    for ((((s, &x), &y), &z), &w) in it.zip(&w.data) {
                        *s += a * x + b * y + c * z + e * w;
                    }
                }
                _ => unreachable!("groups hold at most four vectors"),
            }
        }
        flops(2 * self.data.len() * xs.len());
        Ok(())
    }

    /// `self[i] = x[i] * y[i]`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` or `y` has a different layout.
    #[track_caller]
    pub fn pointwise_mult(&mut self, x: &Vector<T>, y: &Vector<T>) -> Result<()> {
        self.check(x)?;
        self.check(y)?;
        for ((s, &xi), &yi) in self.data.iter_mut().zip(&x.data).zip(&y.data) {
            *s = xi * yi;
        }
        flops(self.data.len());
        Ok(())
    }

    /// `self[i] = x[i] / y[i]`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` or `y` has a different layout.
    #[track_caller]
    pub fn pointwise_divide(&mut self, x: &Vector<T>, y: &Vector<T>) -> Result<()> {
        self.check(x)?;
        self.check(y)?;
        for ((s, &xi), &yi) in self.data.iter_mut().zip(&x.data).zip(&y.data) {
            *s = xi / yi;
        }
        flops(self.data.len());
        Ok(())
    }

    /// The inner product `sum_i self[i] * conj(y[i])`, as PETSc's `VecDot(self, y)`. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `y` has a different layout.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn dot(&self, y: &Vector<T>) -> Result<T> {
        self.check(y)?;
        let _e = log_event!("VecDot");
        let [local] = dots(&self.data, [&y.data]);
        flops((2 * self.data.len()).saturating_sub(1));
        self.comm().all_reduce(local, ReduceOp::Sum)
    }

    /// The inner products with several vectors, in one reduction. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if a vector in `ys` has a different layout.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn mdot(&self, ys: &[&Vector<T>]) -> Result<Vec<T>> {
        for y in ys {
            self.check(y)?;
        }
        let _e = log_event!("VecMDot");
        let mut local = Vec::with_capacity(ys.len());
        for group in ys.chunks(4) {
            let x = &self.data;
            match group {
                [a] => local.extend(dots(x, [&a.data])),
                [a, b] => local.extend(dots(x, [&a.data, &b.data])),
                [a, b, c] => local.extend(dots(x, [&a.data, &b.data, &c.data])),
                [a, b, c, d] => local.extend(dots(x, [&a.data, &b.data, &c.data, &d.data])),
                _ => unreachable!("chunks hold one to four vectors"),
            }
        }
        flops((2 * self.data.len()).saturating_sub(1) * ys.len());
        self.comm().all_reduce_in_place(&mut local, ReduceOp::Sum)?;
        Ok(local)
    }

    /// A norm. Collective.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn norm(&self, kind: NormType) -> Result<T::Real> {
        let _e = log_event!("VecNorm");
        let comm = self.comm();
        let zero = <T::Real as Scalar>::zero();
        match kind {
            NormType::One => {
                let local: T::Real = self.data.iter().map(|v| v.abs()).sum();
                flops(self.data.len());
                comm.all_reduce(local, ReduceOp::Sum)
            }
            NormType::Two => {
                let local = sum_sqr(&self.data);
                flops(2 * self.data.len());
                Ok(comm.all_reduce(local, ReduceOp::Sum)?.sqrt())
            }
            NormType::Infinity => {
                use oxpetsc_core::RealScalar;
                let local = self.data.iter().fold(zero, |m, v| {
                    let a = v.abs();
                    if a.is_nan() || m.is_nan() {
                        a + m
                    } else {
                        m.max(a)
                    }
                });
                comm.all_reduce(local, ReduceOp::Max)
            }
        }
    }

    /// Scales the vector to unit 2-norm and returns the norm it had. Collective. A zero vector
    /// stays zero.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn normalize(&mut self) -> Result<T::Real> {
        let norm = self.norm(NormType::Two)?;
        if norm != <T::Real as Scalar>::zero() {
            self.scale(T::from_real(<T::Real as Scalar>::one() / norm));
        }
        Ok(norm)
    }

    /// The sum of all entries. Collective.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn sum(&self) -> Result<T> {
        let local: T = self.data.iter().copied().sum();
        self.comm().all_reduce(local, ReduceOp::Sum)
    }

    /// A copy converted to another scalar type, rounded to its precision.
    pub fn cast<U: Scalar>(&self) -> Vector<U> {
        Vector {
            layout: self.layout.clone(),
            data: self.data.iter().map(|v| v.cast()).collect(),
        }
    }

    /// Converts the entries of `x` into this vector.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn cast_from<U: Scalar>(&mut self, x: &Vector<U>) -> Result<()> {
        self.check(x)?;
        self.data
            .iter_mut()
            .zip(&x.data)
            .for_each(|(s, &xi)| *s = xi.cast());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::{Comm, Complex, ErrorKind};

    fn layout(n: i64) -> Arc<Layout> {
        Layout::from_global(&Comm::serial(), n).unwrap()
    }

    #[test]
    fn arithmetic() -> Result<()> {
        let l = layout(3);
        let mut x = Vector::<f64>::from_vec(&l, vec![1.0, 2.0, 3.0])?;
        let mut y = x.duplicate();
        y.set(1.0);
        y.axpy(2.0, &x)?;
        assert_eq!(y.as_slice(), [3.0, 5.0, 7.0]);
        y.aypx(0.5, &x)?;
        assert_eq!(y.as_slice(), [2.5, 4.5, 6.5]);
        y.axpby(2.0, -1.0, &x)?;
        assert_eq!(y.as_slice(), [-0.5, -0.5, -0.5]);
        let w = x.clone();
        x.waxpy(-1.0, &w, &y)?;
        assert_eq!(x.as_slice(), [-1.5, -2.5, -3.5]);
        x.maxpy(&[1.0, 2.0], &[&w, &y])?;
        assert_eq!(x.as_slice(), [-1.5, -1.5, -1.5]);
        x.pointwise_mult(&w, &w)?;
        assert_eq!(x.as_slice(), [1.0, 4.0, 9.0]);
        x.pointwise_divide(&x.clone(), &w)?;
        assert_eq!(x.as_slice(), [1.0, 2.0, 3.0]);
        assert_eq!(x.dot(&w)?, 14.0);
        assert_eq!(x.mdot(&[&w, &y])?, [14.0, -3.0]);
        assert_eq!(x.norm(NormType::One)?, 6.0);
        assert_eq!(x.norm(NormType::Infinity)?, 3.0);
        assert_eq!(x.sum()?, 6.0);
        let n = x.normalize()?;
        assert_eq!(n, 14.0_f64.sqrt());
        assert!((x.norm(NormType::Two)? - 1.0).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn complex_dot_conjugates_second() -> Result<()> {
        let l = layout(1);
        let x = Vector::from_vec(&l, vec![Complex::<f64>::new(0.0, 1.0)])?;
        let y = Vector::from_vec(&l, vec![Complex::new(1.0, 1.0)])?;
        // i * conj(1 + i) = i * (1 - i) = 1 + i
        assert_eq!(x.dot(&y)?, Complex::new(1.0, 1.0));
        assert_eq!(x.norm(NormType::Two)?, 1.0);
        Ok(())
    }

    #[test]
    fn nan_propagates_in_infinity_norm() -> Result<()> {
        let x = Vector::from_vec(&layout(2), vec![f64::NAN, 1.0])?;
        assert!(x.norm(NormType::Infinity)?.is_nan());
        Ok(())
    }

    #[test]
    fn casts_and_layout_checks() -> Result<()> {
        let x = Vector::from_vec(&layout(2), vec![0.1_f64, 2.0])?;
        let single: Vector<f32> = x.cast();
        assert_eq!(single.as_slice(), [0.1_f32, 2.0]);
        let mut back = x.duplicate();
        back.cast_from(&single)?;
        assert_eq!(back.as_slice()[1], 2.0);
        let other = Vector::<f64>::new(&layout(3));
        let e = back.copy_from(&other).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Incompatible);
        assert_eq!(
            Vector::<f64>::from_vec(&layout(2), vec![1.0])
                .unwrap_err()
                .kind(),
            ErrorKind::Incompatible
        );
        Ok(())
    }
}
