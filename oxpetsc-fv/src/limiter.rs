//! Reconstructions and slope limiters.

use oxpetsc_core::RealScalar;

/// How face states come from cell averages, PETSc's `PetscFVType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reconstruction {
    /// The cell averages, first order (`upwind`).
    Upwind,
    /// Linear, with least-squares gradients from the neighbors across interior faces and a
    /// limiter (`leastsquares`).
    LeastSquares,
}

oxpetsc_core::option_choices!(Reconstruction {
    "upwind" => Reconstruction::Upwind,
    "leastsquares" => Reconstruction::LeastSquares,
});

/// A slope limiter `phi(f)`, PETSc's `PetscLimiterType`, of the ratio `f` of half the jump to a
/// neighbor to the gradient's change there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limiter {
    /// `1`: the gradient as computed (`none`).
    None,
    /// `0`: first order (`zero`).
    Zero,
    /// `2 max(0, min(f, 1 - f))` (`minmod`).
    Minmod,
    /// `sin(pi max(0, min(f, 1)))` (`sin`).
    Sin,
    /// `max(0, min(4 min(f, 1 - f), 2 max(f, 1 - f)))` (`superbee`).
    Superbee,
    /// `min(1, 4 max(0, min(f, 1 - f)))` (`mc`).
    Mc,
    /// `max(0, 4 f (1 - f))` (`vanleer`).
    VanLeer,
    /// `max(0, 2 f (1 - f) / (f^2 + (1 - f)^2))` (`vanalbada`).
    VanAlbada,
}

oxpetsc_core::option_choices!(Limiter {
    "none" => Limiter::None,
    "zero" => Limiter::Zero,
    "minmod" => Limiter::Minmod,
    "sin" => Limiter::Sin,
    "superbee" => Limiter::Superbee,
    "mc" => Limiter::Mc,
    "vanleer" => Limiter::VanLeer,
    "vanalbada" => Limiter::VanAlbada,
});

impl Limiter {
    /// `phi(f)`.
    pub fn limit<S: RealScalar>(self, f: S) -> S {
        let (zero, one) = (S::zero(), S::one());
        let c = |v: f64| S::from_f64(v);
        let g = one - f;
        match self {
            Limiter::None => one,
            Limiter::Zero => zero,
            Limiter::Minmod => c(2.0) * zero.max(f.min(g)),
            Limiter::Sin => (c(std::f64::consts::PI) * zero.max(f.min(one))).sin(),
            Limiter::Superbee => zero.max((c(4.0) * f.min(g)).min(c(2.0) * f.max(g))),
            Limiter::Mc => one.min(c(4.0) * zero.max(f.min(g))),
            Limiter::VanLeer => zero.max(c(4.0) * f * g),
            Limiter::VanAlbada => zero.max(c(2.0) * f * g / (f * f + g * g)),
        }
    }
}
