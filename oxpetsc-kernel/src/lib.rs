//! The oxpetsc types that pointwise functions use, which also build for GPUs.
//!
//! A residual that runs on a GPU is compiled twice: for the host, as part of the program, and
//! for `nvptx64-nvidia-cuda`, where this crate builds without the standard library (decision 20
//! in `docs/design.md`). Other crates re-export these items, so programs name them through
//! `oxpetsc_core` or `oxpetsc`.

#![cfg_attr(target_arch = "nvptx64", no_std)]

#[doc(hidden)]
pub mod device;
mod dual;
pub mod fe;
mod math;
mod model;
mod ode;
mod params;
mod point;
pub mod scalar;

pub use dual::Dual;
pub use fe::{FacetPoint, FeCost, FeModel, FeTerms, FeTimeModel, Integrands, QuadPoint};
pub use math::CUDA_WRAPPERS;
pub use model::{Cost, Model, Part, TerminalOf, Terms};
pub use ode::{CostArgs, CostFn, MAX_DEVICE_COSTS, OdeArgs, OdeFn, OdeKind, SeededFn};
pub use params::Params;
pub use point::{GridPoint, GridShape, Patch, PointFunction, Reach};
pub use scalar::{GlobalIndex, LocalIndex, RealScalar, Scalar};

#[cfg(not(target_arch = "nvptx64"))]
pub use num_complex::Complex;

/// The kind of a value that communicators send and reduce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataKind {
    /// `bool`.
    Bool,
    /// Signed and unsigned integers.
    Integer,
    /// `f32` and `f64`.
    Real,
    /// `Complex<f32>` and `Complex<f64>`.
    Complex,
    /// [`Dual`] numbers, which are sent but not reduced.
    Dual,
}

/// The machine type that values are made of, for building message types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Primitive {
    /// `bool`.
    Bool,
    /// `i32`.
    I32,
    /// `i64`.
    I64,
    /// `u32`.
    U32,
    /// `u64`.
    U64,
    /// `f32`.
    F32,
    /// `f64`.
    F64,
    /// `Complex<f32>`.
    C32,
    /// `Complex<f64>`.
    C64,
}

#[doc(hidden)]
pub mod sealed {
    pub trait Sealed {}
}

/// Plain data that communicators send and reduce. This trait is sealed.
pub trait CommData: sealed::Sealed + Copy + Default + Send + Sync + 'static {
    /// The kind of value.
    const KIND: DataKind;
    /// The machine type each value is made of.
    const PRIMITIVE: Primitive;
    /// The number of `PRIMITIVE` values in one value.
    const COUNT: usize = 1;
}

macro_rules! comm_data {
    ($($t:ty => $kind:ident, $primitive:ident;)*) => {$(
        impl sealed::Sealed for $t {}
        impl CommData for $t {
            const KIND: DataKind = DataKind::$kind;
            const PRIMITIVE: Primitive = Primitive::$primitive;
        }
    )*};
}

comm_data! {
    bool => Bool, Bool;
    i32 => Integer, I32;
    i64 => Integer, I64;
    u32 => Integer, U32;
    u64 => Integer, U64;
    f32 => Real, F32;
    f64 => Real, F64;
}

#[cfg(not(target_arch = "nvptx64"))]
comm_data! {
    Complex<f32> => Complex, C32;
    Complex<f64> => Complex, C64;
}

#[cfg(target_pointer_width = "64")]
comm_data! {
    usize => Integer, U64;
}

/// Stops a GPU thread; the host's panic handler does the same for host builds.
#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    // SAFETY: the entry point's CUDA C defines oxp_trap as `__trap()`, which aborts the kernel;
    // the next CUDA call reports the error.
    unsafe { math::oxp_trap() }
}
