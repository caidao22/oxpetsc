//! Dual numbers for forward-mode automatic differentiation.

use crate::comm::{CommData, DataKind, sealed};
use crate::scalar::{RealScalar, Scalar};
use std::cmp::Ordering;
use std::fmt;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A value with its derivatives in `N` directions, for forward-mode automatic differentiation.
///
/// Arithmetic applies the chain rule, so code that is generic over [`Scalar`] computes
/// derivatives along with values when it runs on `Dual`. Comparisons use the value only. At a kink
/// such as `abs` at zero, the derivative is the one from the right.
///
/// `Dual` values can be sent between processes but not reduced.
///
/// # Examples
///
/// ```
/// use oxpetsc_core::{Dual, Scalar};
///
/// fn f<S: Scalar>(x: S, y: S) -> S {
///     x * x * y + y.exp()
/// }
/// let (x, y) = (Dual::<f64, 2>::variable(3.0, 0), Dual::variable(0.0, 1));
/// let z = f(x, y);
/// assert_eq!(z.value(), 1.0);
/// assert_eq!(z.derivatives(), &[0.0, 10.0]); // df/dx = 2 x y, df/dy = x^2 + e^y
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Dual<T, const N: usize> {
    v: T,
    d: [T; N],
}

impl<T: RealScalar, const N: usize> Dual<T, N> {
    /// A constant: the value `v` with zero derivatives.
    pub fn constant(v: T) -> Self {
        Dual { v, d: [T::ZERO; N] }
    }

    /// The independent variable `k` at value `v`: derivative one in direction `k`, zero in the
    /// others. Panics if `k >= N`.
    pub fn variable(v: T, k: usize) -> Self {
        let mut d = [T::ZERO; N];
        d[k] = T::one();
        Dual { v, d }
    }

    /// The value `v` with derivatives `d`.
    pub fn new(v: T, d: [T; N]) -> Self {
        Dual { v, d }
    }

    /// The value.
    pub fn value(&self) -> T {
        self.v
    }

    /// The derivatives.
    pub fn derivatives(&self) -> &[T; N] {
        &self.d
    }

    /// `f(self)` given `f(v)` and `f'(v)`.
    #[inline(always)]
    fn chain(self, fv: T, dfv: T) -> Self {
        Dual {
            v: fv,
            d: self.d.map(|d| d * dfv),
        }
    }

    /// As `chain`, for a derivative `dfv` that may be infinite: zero directions stay zero.
    fn chain_singular(self, fv: T, dfv: T) -> Self {
        Dual {
            v: fv,
            d: self.d.map(|d| if d == T::ZERO { d } else { d * dfv }),
        }
    }
}

impl<T: RealScalar, const N: usize> Default for Dual<T, N> {
    fn default() -> Self {
        Self::constant(T::ZERO)
    }
}

impl<T: RealScalar, const N: usize> PartialEq for Dual<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.v == other.v
    }
}

impl<T: RealScalar, const N: usize> PartialOrd for Dual<T, N> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.v.partial_cmp(&other.v)
    }
}

impl<T: RealScalar, const N: usize> fmt::Display for Dual<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.v, f)
    }
}

impl<T: RealScalar, const N: usize> Add for Dual<T, N> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Dual {
            v: self.v + o.v,
            d: std::array::from_fn(|k| self.d[k] + o.d[k]),
        }
    }
}

impl<T: RealScalar, const N: usize> Sub for Dual<T, N> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Dual {
            v: self.v - o.v,
            d: std::array::from_fn(|k| self.d[k] - o.d[k]),
        }
    }
}

// The product and quotient rules mix operations.
#[allow(clippy::suspicious_arithmetic_impl)]
impl<T: RealScalar, const N: usize> Mul for Dual<T, N> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Dual {
            v: self.v * o.v,
            d: std::array::from_fn(|k| self.d[k] * o.v + self.v * o.d[k]),
        }
    }
}

// The product and quotient rules mix operations.
#[allow(clippy::suspicious_arithmetic_impl)]
impl<T: RealScalar, const N: usize> Div for Dual<T, N> {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        let q = self.v / o.v;
        Dual {
            v: q,
            d: std::array::from_fn(|k| (self.d[k] - q * o.d[k]) / o.v),
        }
    }
}

impl<T: RealScalar, const N: usize> Neg for Dual<T, N> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Dual {
            v: -self.v,
            d: self.d.map(|d| -d),
        }
    }
}

macro_rules! assign_ops {
    ($($trait:ident $method:ident $op:tt;)*) => {$(
        impl<T: RealScalar, const N: usize> $trait for Dual<T, N> {
            #[inline(always)]
            fn $method(&mut self, o: Self) {
                *self = *self $op o;
            }
        }
    )*};
}

assign_ops! {
    AddAssign add_assign +;
    SubAssign sub_assign -;
    MulAssign mul_assign *;
    DivAssign div_assign /;
}

impl<T: RealScalar, const N: usize> Sum for Dual<T, N> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |a, b| a + b)
    }
}

impl<T: RealScalar, const N: usize> sealed::Sealed for Dual<T, N> {}

impl<T: RealScalar, const N: usize> CommData for Dual<T, N> {
    const KIND: DataKind = DataKind::Dual;

    #[cfg(feature = "mpi")]
    fn mpi_datatype() -> mpi_sys::MPI_Datatype {
        crate::comm::contiguous_datatype::<Self>(T::mpi_datatype(), N + 1)
    }
}

impl<T: RealScalar, const N: usize> Scalar for Dual<T, N> {
    type Real = Self;
    type Single = Self;
    const IS_COMPLEX: bool = false;
    const IS_DUAL: bool = true;
    const NAME: &'static str = "dual";

    fn from_tangent(value: f64, tangent: f64) -> Self {
        if T::IS_DUAL {
            Self::constant(T::from_tangent(value, tangent))
        } else {
            let mut d = [T::ZERO; N];
            if let Some(d0) = d.first_mut() {
                *d0 = T::from_f64(tangent);
            }
            Self::new(T::from_f64(value), d)
        }
    }

    fn zero() -> Self {
        Self::default()
    }
    fn one() -> Self {
        Self::constant(T::one())
    }
    fn from_real(r: Self) -> Self {
        r
    }
    fn from_parts(re: f64, _im: f64) -> Self {
        Self::constant(T::from_f64(re))
    }
    fn re(self) -> Self {
        self
    }
    fn im(self) -> Self {
        Self::default()
    }
    fn conj(self) -> Self {
        self
    }
    #[inline(always)]
    fn abs(self) -> Self {
        if self.v < T::ZERO { -self } else { self }
    }
    fn abs_sqr(self) -> Self {
        self * self
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        self.chain_singular(s, T::one() / (s + s))
    }
    #[inline(always)]
    fn exp(self) -> Self {
        let e = self.v.exp();
        self.chain(e, e)
    }
    #[inline(always)]
    fn with_derivatives(self, g: impl FnOnce(f64) -> [f64; 3]) -> Self {
        let [g0, g1, g2] = g(self.to_f64());
        // g and g' at the value, itself a dual number when nested; third derivatives are dropped.
        let v = self.v.with_derivatives(|_| [g0, g1, g2]);
        let dv = self.v.with_derivatives(|_| [g1, g2, 0.0]);
        self.chain(v, dv)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        self.chain_singular(self.v.ln(), T::one() / self.v)
    }
    #[inline(always)]
    fn sin(self) -> Self {
        self.chain(self.v.sin(), self.v.cos())
    }
    #[inline(always)]
    fn cos(self) -> Self {
        self.chain(self.v.cos(), -self.v.sin())
    }
    fn is_finite(self) -> bool {
        self.v.is_finite() && self.d.iter().all(|d| d.is_finite())
    }
}

impl<T: RealScalar, const N: usize> RealScalar for Dual<T, N> {
    const ZERO: Self = Dual {
        v: T::ZERO,
        d: [T::ZERO; N],
    };
    const EPSILON: Self = Dual {
        v: T::EPSILON,
        d: [T::ZERO; N],
    };
    fn to_f64(self) -> f64 {
        self.v.to_f64()
    }
    fn max(self, other: Self) -> Self {
        if self.v.is_nan() || other.v > self.v {
            other
        } else {
            self
        }
    }
    fn min(self, other: Self) -> Self {
        if self.v.is_nan() || other.v < self.v {
            other
        } else {
            self
        }
    }
    fn is_nan(self) -> bool {
        self.v.is_nan()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Comm, ErrorKind, ReduceOp};

    type D2 = Dual<f64, 2>;

    // Derivatives against central differences.
    fn check(f: impl Fn(D2, D2) -> D2, g: impl Fn(f64, f64) -> f64, x: f64, y: f64) {
        let z = f(D2::variable(x, 0), D2::variable(y, 1));
        let h = 1e-6;
        let dx = (g(x + h, y) - g(x - h, y)) / (2.0 * h);
        let dy = (g(x, y + h) - g(x, y - h)) / (2.0 * h);
        assert!((z.value() - g(x, y)).abs() < 1e-14);
        assert!(
            (z.d[0] - dx).abs() < 1e-7 * (1.0 + dx.abs()),
            "{} {dx}",
            z.d[0]
        );
        assert!(
            (z.d[1] - dy).abs() < 1e-7 * (1.0 + dy.abs()),
            "{} {dy}",
            z.d[1]
        );
    }

    #[test]
    fn known_derivatives_match_ad() {
        let g = |t: f64| [t.sin(), t.cos(), -t.sin()];
        let x = D2::new(0.7, [1.5, -2.0]);
        let (a, b) = (x.with_derivatives(g), x.sin());
        assert_eq!((a.v, a.d), (b.v, b.d));
        // Second derivatives through nested dual numbers.
        type N = Dual<Dual<f64, 1>, 2>;
        let y = N::new(
            Dual::new(0.7, [0.3]),
            [Dual::new(1.5, [0.2]), Dual::new(-2.0, [0.0])],
        );
        let (a, b) = (y.with_derivatives(g), y.sin());
        assert!((a.v.v - b.v.v).abs() < 1e-15 && (a.v.d[0] - b.v.d[0]).abs() < 1e-15);
        for k in 0..2 {
            assert!((a.d[k].v - b.d[k].v).abs() < 1e-15);
            assert!((a.d[k].d[0] - b.d[k].d[0]).abs() < 1e-15, "{k}");
        }
    }

    #[test]
    fn chain_rule() {
        check(|x, y| x * y - x / y, |x, y| x * y - x / y, 1.5, -0.7);
        check(|x, y| (x * y).sqrt(), |x, y| (x * y).sqrt(), 1.5, 0.7);
        check(|x, y| x.exp() * y.ln(), |x, y| x.exp() * y.ln(), 0.3, 2.0);
        check(|x, y| x.sin() * y.cos(), |x, y| x.sin() * y.cos(), 0.3, 2.0);
        check(
            |x, y| (x - y).abs() + -x,
            |x, y| (x - y).abs() - x,
            0.2,
            0.9,
        );
        let mut a = D2::variable(2.0, 0);
        a *= a;
        a += D2::one();
        a /= D2::from_f64(5.0);
        a -= D2::zero();
        assert_eq!((a.value(), a.d), (1.0, [0.8, 0.0]));
    }

    #[test]
    fn tangents_go_to_the_innermost_dual() {
        type Nested = Dual<Dual<f64, 1>, 2>;
        let x = Nested::from_tangent(3.0, 0.5);
        assert_eq!(
            (x.value().value(), x.value().d, x.d),
            (3.0, [0.5], [Dual::ZERO; 2])
        );
        assert_eq!(D2::from_tangent(3.0, 0.5).d, [0.5, 0.0]);
        assert_eq!(f64::from_tangent(3.0, 0.5), 3.0);
    }

    #[test]
    fn kinks_take_the_right_derivative() {
        assert_eq!(D2::variable(0.0, 0).abs().d, [1.0, 0.0]);
        assert_eq!(D2::variable(-1.0, 1).abs().d, [0.0, -1.0]);
        let (a, b) = (D2::new(1.0, [1.0, 0.0]), D2::new(1.0, [0.0, 1.0]));
        assert!(a == b && a <= b && !a.is_nan() && a.is_finite());
        assert!(!D2::new(1.0, [f64::NAN, 0.0]).is_finite());
        assert_eq!(RealScalar::max(D2::constant(f64::NAN), a).value(), 1.0);
        // At zero, sqrt and ln keep zero directions zero, as for constants in a colored pass.
        assert_eq!(D2::constant(0.0).sqrt().d, [0.0, 0.0]);
        assert_eq!(D2::constant(0.0).ln().d, [0.0, 0.0]);
        assert_eq!(D2::variable(0.0, 1).sqrt().d, [0.0, f64::INFINITY]);
    }

    #[test]
    fn duals_are_not_reduced() {
        let e = Comm::serial()
            .all_reduce(D2::one(), ReduceOp::Sum)
            .unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Unsupported);
    }
}
