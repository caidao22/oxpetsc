//! Finite volume models and approximate Riemann solvers.

use oxpetsc_core::RealScalar;
use oxpetsc_ts::Params;

/// A conservation law `u' + div f(u) = 0` with `C` components in `D` dimensions, given by its
/// numerical flux, PETSc's `PetscRiemannFunc`, and its boundary states.
///
/// Methods are generic over the scalar so that oxpetsc differentiates them with dual numbers
/// (design decision 4): write them with the operations of [`RealScalar`] only.
pub trait FvModel<const C: usize, const D: usize> {
    /// The flux through a face with centroid `x` and normal `n`, scaled by the face's area,
    /// from the state `ul` on its left to `ur` on its right.
    fn flux<S: RealScalar>(
        &self,
        t: f64,
        x: &[f64; D],
        n: &[f64; D],
        ul: &[S; C],
        ur: &[S; C],
        p: &Params<S>,
    ) -> [S; C];

    /// The state outside a face of the boundary group `group`, PETSc's boundary function
    /// (`PetscDSAddBoundary` with `DM_BC_NATURAL_RIEMANN`), from the inside state `u` at the
    /// face. `n` points out of the domain.
    fn boundary<S: RealScalar>(
        &self,
        group: &str,
        t: f64,
        x: &[f64; D],
        n: &[f64; D],
        u: &[S; C],
        p: &Params<S>,
    ) -> [S; C];
}

fn norm<const D: usize>(n: &[f64; D]) -> f64 {
    n.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// The Rusanov (local Lax-Friedrichs) flux through a face with area-scaled normal `n`:
/// `(f(ul) + f(ur)) / 2 + s (ul - ur) / 2` times the area, with `s` the larger of `speed(ul)`
/// and `speed(ur)`. `flux` and `speed` take a state and the unit normal.
pub fn rusanov<S: RealScalar, const C: usize, const D: usize>(
    n: &[f64; D],
    ul: &[S; C],
    ur: &[S; C],
    flux: impl Fn(&[S; C], &[f64; D]) -> [S; C],
    speed: impl Fn(&[S; C], &[f64; D]) -> S,
) -> [S; C] {
    let area = norm(n);
    let nn = n.map(|v| v / area);
    let (fl, fr) = (flux(ul, &nn), flux(ur, &nn));
    let s = speed(ul, &nn).max(speed(ur, &nn));
    let (half, a) = (S::from_f64(0.5), S::from_f64(area));
    std::array::from_fn(|i| (half * (fl[i] + fr[i]) + half * s * (ul[i] - ur[i])) * a)
}

/// The HLL flux through a face with area-scaled normal `n`, from the smallest and largest wave
/// speeds `speeds(u)` of each state. `flux` and `speeds` take a state and the unit normal.
pub fn hll<S: RealScalar, const C: usize, const D: usize>(
    n: &[f64; D],
    ul: &[S; C],
    ur: &[S; C],
    flux: impl Fn(&[S; C], &[f64; D]) -> [S; C],
    speeds: impl Fn(&[S; C], &[f64; D]) -> (S, S),
) -> [S; C] {
    let area = norm(n);
    let nn = n.map(|v| v / area);
    let a = S::from_f64(area);
    let ((l0, l1), (r0, r1)) = (speeds(ul, &nn), speeds(ur, &nn));
    let (sl, sr) = (l0.min(r0), l1.max(r1));
    let fl = flux(ul, &nn);
    if sl > S::zero() {
        return fl.map(|v| v * a);
    }
    let fr = flux(ur, &nn);
    if sr < S::zero() {
        return fr.map(|v| v * a);
    }
    std::array::from_fn(|i| (sr * fl[i] - sl * fr[i] + sr * sl * (ur[i] - ul[i])) / (sr - sl) * a)
}
