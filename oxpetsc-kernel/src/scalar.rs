//! Scalar and index types.
//!
//! oxpetsc is generic over [`Scalar`]: `f32`, `f64`, `Complex<f32>`, and `Complex<f64>` all work
//! in one build, and [`Dual`](crate::Dual) gives derivatives of generic code. Index types are fixed (see `docs/design.md`, section 4).

use crate::CommData;
use crate::math::Elementary;
use core::fmt::{Debug, Display};
use core::iter::Sum;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
#[cfg(not(target_arch = "nvptx64"))]
use num_complex::Complex;

/// A global index: a row or column number in the whole distributed problem.
pub type GlobalIndex = i64;

/// A local index: a row or column number within one process.
#[cfg(not(feature = "local-index-64"))]
pub type LocalIndex = i32;

/// A local index: a row or column number within one process.
#[cfg(feature = "local-index-64")]
pub type LocalIndex = i64;

/// A number type for vectors, matrices, and solvers.
pub trait Scalar:
    CommData
    + Debug
    + Display
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Sum
{
    /// The real type of norms and of the real and imaginary parts.
    type Real: RealScalar;
    /// The single-precision type of the same kind, for mixed-precision preconditioners.
    type Single: Scalar;
    /// Whether the type is complex.
    const IS_COMPLEX: bool;
    /// Whether the type is a dual number.
    const IS_DUAL: bool = false;
    /// The type's name in messages, for example `f64` or `complex<f64>`.
    const NAME: &'static str;

    /// Zero.
    fn zero() -> Self;
    /// One.
    fn one() -> Self;
    /// The scalar with real part `r` and imaginary part zero.
    fn from_real(r: Self::Real) -> Self;
    /// Converts from parts given in `f64`. Real types ignore `im`.
    fn from_parts(re: f64, im: f64) -> Self;
    /// Converts from `f64`.
    fn from_f64(x: f64) -> Self {
        Self::from_parts(x, 0.0)
    }
    /// `value` with derivative `tangent` in the first direction of the innermost dual number,
    /// for second derivatives through nested dual numbers. Types without dual numbers drop the
    /// tangent.
    fn from_tangent(value: f64, tangent: f64) -> Self {
        let _ = tangent;
        Self::from_f64(value)
    }
    /// `value` seeded as the variable of the outermost dual number, with `tangent` in the
    /// innermost one; types without dual numbers drop both.
    fn from_seed(value: f64, tangent: f64) -> Self {
        let _ = tangent;
        Self::from_f64(value)
    }
    /// `g(self)` for a real function `g` that automatic differentiation cannot see through, such
    /// as a library call or a table: `g` returns its value and first and second derivatives at
    /// the real value. Dual numbers get exact derivatives by the chain rule, nested dual numbers
    /// exact second derivatives; other types take the value, complex types its real part.
    ///
    /// Converting to `f64` and back instead gives a correct value but silently drops the
    /// derivatives.
    ///
    /// ```
    /// use oxpetsc_kernel::{Dual, Scalar};
    ///
    /// // exp through its derivatives, as for a function only known in f64.
    /// fn f<S: Scalar>(x: S) -> S {
    ///     x.with_derivatives(|t| [t.exp(), t.exp(), t.exp()])
    /// }
    /// let x = Dual::<f64, 1>::variable(0.5, 0);
    /// assert_eq!(f(x), x.exp());
    /// assert_eq!(f(0.5), 0.5_f64.exp());
    /// ```
    #[inline(always)]
    fn with_derivatives(self, g: impl FnOnce(f64) -> [f64; 3]) -> Self {
        Self::from_f64(g(self.re().to_f64())[0])
    }
    /// The real part.
    fn re(self) -> Self::Real;
    /// The imaginary part. Zero for real types.
    fn im(self) -> Self::Real;
    /// The complex conjugate.
    fn conj(self) -> Self;
    /// The absolute value.
    fn abs(self) -> Self::Real;
    /// The squared absolute value.
    fn abs_sqr(self) -> Self::Real;
    /// The principal square root.
    fn sqrt(self) -> Self;
    /// The exponential.
    fn exp(self) -> Self;
    /// The natural logarithm, the principal value for complex types.
    fn ln(self) -> Self;
    /// The sine.
    fn sin(self) -> Self;
    /// The cosine.
    fn cos(self) -> Self;
    /// Whether the value has no infinite or NaN part.
    fn is_finite(self) -> bool;
    /// Converts to another scalar type, rounding to its precision. Real targets drop the imaginary part.
    fn cast<U: Scalar>(self) -> U {
        U::from_parts(self.re().to_f64(), self.im().to_f64())
    }
}

/// A real [`Scalar`]: `f32` or `f64`.
pub trait RealScalar: Scalar<Real = Self> + PartialOrd {
    /// Zero, usable in constants.
    const ZERO: Self;
    /// The machine epsilon.
    const EPSILON: Self;
    /// Converts to `f64`.
    fn to_f64(self) -> f64;
    /// The larger value. NaN loses to a number.
    fn max(self, other: Self) -> Self;
    /// The smaller value. NaN loses to a number.
    fn min(self, other: Self) -> Self;
    /// Whether the value is NaN.
    fn is_nan(self) -> bool;
}

macro_rules! real_scalar {
    ($($t:ident => $single:ty;)*) => {$(
        impl Scalar for $t {
            type Real = $t;
            type Single = $single;
            const IS_COMPLEX: bool = false;
            const NAME: &'static str = stringify!($t);
            fn zero() -> Self { 0.0 }
            fn one() -> Self { 1.0 }
            fn from_real(r: Self) -> Self { r }
            fn from_parts(re: f64, _im: f64) -> Self { re as $t }
            fn re(self) -> Self { self }
            fn im(self) -> Self { 0.0 }
            fn conj(self) -> Self { self }
            fn abs(self) -> Self { $t::abs(self) }
            fn abs_sqr(self) -> Self { self * self }
            fn sqrt(self) -> Self { self.sqrt_() }
            fn exp(self) -> Self { self.exp_() }
            fn ln(self) -> Self { self.ln_() }
            fn sin(self) -> Self { self.sin_() }
            fn cos(self) -> Self { self.cos_() }
            fn is_finite(self) -> bool { $t::is_finite(self) }
        }

        impl RealScalar for $t {
            const ZERO: Self = 0.0;
            const EPSILON: Self = $t::EPSILON;
            fn to_f64(self) -> f64 { self as f64 }
            fn max(self, other: Self) -> Self { $t::max(self, other) }
            fn min(self, other: Self) -> Self { $t::min(self, other) }
            fn is_nan(self) -> bool { $t::is_nan(self) }
        }
    )*};
}

real_scalar! {
    f32 => f32;
    f64 => f32;
}

#[cfg(not(target_arch = "nvptx64"))]
macro_rules! complex_scalar {
    ($($t:ident => $name:literal;)*) => {$(
        impl Scalar for Complex<$t> {
            type Real = $t;
            type Single = Complex<f32>;
            const IS_COMPLEX: bool = true;
            const NAME: &'static str = $name;
            fn zero() -> Self { Complex::new(0.0, 0.0) }
            fn one() -> Self { Complex::new(1.0, 0.0) }
            fn from_real(r: $t) -> Self { Complex::new(r, 0.0) }
            fn from_parts(re: f64, im: f64) -> Self { Complex::new(re as $t, im as $t) }
            fn re(self) -> $t { self.re }
            fn im(self) -> $t { self.im }
            fn conj(self) -> Self { Complex::conj(&self) }
            fn abs(self) -> $t { self.norm() }
            fn abs_sqr(self) -> $t { self.norm_sqr() }
            fn sqrt(self) -> Self { Complex::sqrt(self) }
            fn exp(self) -> Self { Complex::exp(self) }
            fn ln(self) -> Self { Complex::ln(self) }
            fn sin(self) -> Self { Complex::sin(self) }
            fn cos(self) -> Self { Complex::cos(self) }
            fn is_finite(self) -> bool { Complex::is_finite(self) }
        }
    )*};
}

#[cfg(not(target_arch = "nvptx64"))]
complex_scalar! {
    f32 => "complex<f32>";
    f64 => "complex<f64>";
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm2<T: Scalar>(v: &[T]) -> T::Real {
        v.iter().map(|x| x.abs_sqr()).sum::<T::Real>().sqrt()
    }

    #[test]
    fn generic_code_runs_for_all_types() {
        assert_eq!(norm2(&[3.0_f64, 4.0]), 5.0);
        assert_eq!(norm2(&[3.0_f32, 4.0]), 5.0);
        assert_eq!(norm2(&[Complex::new(3.0_f64, 4.0)]), 5.0);
        assert_eq!(norm2(&[Complex::new(0.0_f32, 2.0)]), 2.0);
    }

    #[test]
    fn casts() {
        let z = Complex::new(1.5_f64, -2.0);
        assert_eq!(z.cast::<Complex<f32>>(), Complex::new(1.5_f32, -2.0));
        assert_eq!(z.cast::<f64>(), 1.5);
        assert_eq!(Scalar::cast::<f32>(0.1_f64), 0.1_f32);
        assert_eq!(<Complex<f64> as Scalar>::NAME, "complex<f64>");
        assert!(!(f64::NAN).is_finite());
        assert_eq!(z.conj(), Complex::new(1.5, 2.0));
    }
}
