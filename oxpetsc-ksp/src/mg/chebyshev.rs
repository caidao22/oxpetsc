//! Chebyshev smoothing with a Jacobi or point-block Jacobi preconditioner, its interval from a
//! GMRES estimate of the largest eigenvalue, as PETSc's `KSPCHEBYSHEV` with `PCJACOBI` or
//! `PCPBJACOBI` in `PCMG`.

use super::eig::hessenberg_eigenvalues;
use crate::ksp::Context;
use crate::{BlockPc, Jacobi, NullSpace, Pc, gmres};
use oxpetsc_core::{GlobalIndex, MemSpace, RealScalar, ReduceOp, Result, Scalar, bail};
use oxpetsc_mat::{CsrMat, JacobiStep, NodeBlocks};
use oxpetsc_vec::Vector;
use std::sync::Arc;

/// PETSc's noisy right-hand side: a hash of the global index, in about [-1, 1].
fn noisy(i: GlobalIndex) -> f64 {
    let mut x = i as u32;
    x = ((x >> 16) ^ x).wrapping_mul(0x45d_9f3b);
    x = ((x >> 16) ^ x).wrapping_mul(0x45d_9f3b);
    x = (x >> 16) ^ x;
    (i64::from(x) - 2_147_483_648) as f64 * 5e-10
}

/// Chebyshev iterations on one level.
pub(crate) struct Chebyshev<T: Scalar> {
    jacobi: LevelJacobi<T>,
    emin: f64,
    emax: f64,
    sweeps: usize,
    // Removed after each Jacobi application, on the finest level of a singular operator.
    null_space: Option<Arc<NullSpace<T>>>,
}

/// Jacobi, or point-block Jacobi with the inverted node blocks.
pub(crate) enum LevelJacobi<T: Scalar> {
    Point(BlockPc<T>),
    Blocks(NodeBlocks<T>),
    // The inverse diagonal, from the matrix in CUDA memory.
    Diagonal(Vector<T>),
}

impl<T: Scalar> Pc<T> for LevelJacobi<T> {
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        match self {
            LevelJacobi::Point(p) => p.setup(pmat),
            LevelJacobi::Blocks(b) => {
                *b = NodeBlocks::new(pmat);
                Ok(())
            }
            LevelJacobi::Diagonal(d) => {
                *d = pmat.diagonal_inverse()?;
                Ok(())
            }
        }
    }

    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        match self {
            LevelJacobi::Point(p) => p.apply(x, y),
            LevelJacobi::Blocks(b) => b.apply_vector(x, y),
            LevelJacobi::Diagonal(d) => y.pointwise_mult(d, x),
        }
    }
}

/// Jacobi on `a`, for one process's diagonal block; with `blocks`, on its node blocks when a
/// process has nodes of several rows. Collective.
pub(crate) fn jacobi<T: Scalar>(a: &CsrMat<T>, blocks: bool) -> Result<LevelJacobi<T>> {
    if blocks {
        // One node per row means pointwise blocks.
        let has_blocks = u64::from(a.has_node_blocks());
        if a.comm().all_reduce(has_blocks, ReduceOp::Max)? > 0 {
            return Ok(LevelJacobi::Blocks(NodeBlocks::new(a)));
        }
    }
    if a.rows().space() == MemSpace::Cuda {
        return Ok(LevelJacobi::Diagonal(a.diagonal_inverse()?));
    }
    let mut jacobi = BlockPc::new(Box::new(Jacobi::new()));
    jacobi.setup(a)?;
    Ok(LevelJacobi::Point(jacobi))
}

/// The largest eigenvalue of `jacobi` times `a`, estimated by `steps` GMRES iterations from the
/// noisy right-hand side, without the null space if one is given. Collective.
pub(crate) fn estimate<T: Scalar>(
    a: &CsrMat<T>,
    jacobi: &LevelJacobi<T>,
    steps: usize,
    null_space: Option<&NullSpace<T>>,
) -> Result<f64> {
    let layout = a.rows();
    let start = layout.start();
    let values = (0..layout.local_size())
        .map(|i| T::from_f64(noisy(start + i as GlobalIndex)))
        .collect();
    let mut b = Vector::from_vec(layout, values)?;
    if let Some(ns) = null_space {
        ns.remove(&mut b)?;
    }
    let mut x = Vector::new(layout);
    let mut ctx = Context::new(a, jacobi, steps, 1e-12);
    ctx.null_space = null_space;
    let (_, n, h) = gmres::solve_hessenberg(&mut ctx, &mut Vec::new(), 30, &b, &mut x)?;
    if n == 0 {
        bail!(
            ArgWrong,
            "the eigenvalue estimate for Chebyshev took no iterations"
        );
    }
    let h: Vec<f64> = h.iter().map(|v| v.re().to_f64()).collect();
    Ok(hessenberg_eigenvalues(n, &h)?
        .iter()
        .map(|e| e.0)
        .fold(f64::MIN, f64::max))
}

impl<T: Scalar> Chebyshev<T> {
    /// Sets up Jacobi on `a`, on its node blocks with `blocks`, and estimates the eigenvalues of
    /// the Jacobi-preconditioned `a` with `steps` GMRES iterations from the noisy right-hand
    /// side, unless `emax` gives the largest.
    /// The interval is `range` times the largest. A null space is removed from the right-hand
    /// side and from each Jacobi application, here and in the smoothing, as PETSc's level
    /// solvers do. Collective.
    pub fn new(
        a: &CsrMat<T>,
        sweeps: usize,
        range: (f64, f64),
        steps: usize,
        null_space: Option<Arc<NullSpace<T>>>,
        emax: Option<f64>,
        blocks: bool,
    ) -> Result<Self> {
        let jacobi = jacobi(a, blocks)?;
        let emax = match emax {
            Some(e) => e,
            None => estimate(a, &jacobi, steps, null_space.as_deref())?,
        };
        Ok(Chebyshev {
            jacobi,
            emin: range.0 * emax,
            emax: range.1 * emax,
            sweeps,
            null_space,
        })
    }

    /// The inverse diagonal, when a step's product and update can go in one
    /// [`CsrMat::jacobi_step`]: point Jacobi in CUDA memory, without a null space.
    fn fused(&self) -> Option<&Vector<T>> {
        match (&self.jacobi, &self.null_space) {
            (LevelJacobi::Diagonal(d), None) => Some(d),
            _ => None,
        }
    }

    /// Jacobi, without the null space.
    fn precondition(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        self.jacobi.apply(x, y)?;
        match &self.null_space {
            Some(ns) => ns.remove(y),
            None => Ok(()),
        }
    }

    /// The interval the polynomial targets.
    pub fn interval(&self) -> (f64, f64) {
        (self.emin, self.emax)
    }

    /// Smooths `x` for `A x = b` with `sweeps` iterations of the first kind, from `x` or from
    /// zero if `zero`. `w` is workspace.
    pub fn smooth(
        &self,
        a: &CsrMat<T>,
        b: &Vector<T>,
        x: &mut Vector<T>,
        zero: bool,
        w: &mut [Vector<T>; 3],
    ) -> Result<()> {
        if self.sweeps == 0 {
            return Ok(());
        }
        let (emin, emax) = (self.emin, self.emax);
        let scale = 2.0 / (emax + emin);
        let alpha = 1.0 - scale * emin;
        let mu = 1.0 / alpha;
        let omegaprod = 2.0 / alpha;
        let (mut c_km1, mut c_k) = (1.0, mu);
        let [w0, w1, r] = w;
        // Iterates rotate through three vectors and the last is p[sweeps % 3]. From zero, x is
        // put there and the zero iterate is never formed, which saves two copies.
        let mut p: [&mut Vector<T>; 3] = match (zero, self.sweeps % 3) {
            (true, 1) => [w0, x, w1],
            (true, 2) => [w0, w1, x],
            _ => [x, w0, w1],
        };
        let mut s = 0;
        {
            let (km1, k, _) = rotate(&mut p, s);
            if zero {
                self.precondition(b, k)?;
                k.scale(T::from_f64(scale));
            } else if let Some(d) = self.fused() {
                let step = JacobiStep {
                    x0: None,
                    b: T::one(),
                    x1: km1,
                    c: T::from_f64(scale),
                    d,
                    rhs: b,
                };
                a.jacobi_step(&step, r, k)?;
            } else {
                a.mult(km1, r)?;
                r.aypx(-T::one(), b)?;
                self.precondition(r, k)?;
                k.aypx(T::from_f64(scale), km1)?;
            }
        }
        for _ in 1..self.sweeps {
            let (km1, k, kp1) = rotate(&mut p, s);
            let c_kp1 = 2.0 * mu * c_k - c_km1;
            let omega = omegaprod * c_k / c_kp1;
            let (o, g) = (T::from_f64(omega), T::from_f64(omega * scale));
            if let Some(d) = self.fused() {
                let step = JacobiStep {
                    x0: (!(zero && s == 0)).then_some((T::one() - o, &*km1)),
                    b: o,
                    x1: k,
                    c: g,
                    d,
                    rhs: b,
                };
                a.jacobi_step(&step, r, kp1)?;
                c_km1 = c_k;
                c_k = c_kp1;
                s += 1;
                continue;
            }
            a.mult(k, r)?;
            r.aypx(-T::one(), b)?;
            self.precondition(r, kp1)?;
            if zero && s == 0 {
                kp1.axpby(o, g, k)?;
            } else {
                kp1.axpbypcz(T::one() - o, o, g, km1, k)?;
            }
            c_km1 = c_k;
            c_k = c_kp1;
            s += 1;
        }
        if zero {
            return Ok(());
        }
        // The solution is in p[k]; copy it into x unless it is there.
        let (km1, k, kp1) = rotate(&mut p, s);
        match s % 3 {
            0 => km1.copy_from(k),
            1 => kp1.copy_from(k),
            _ => Ok(()),
        }
    }
}

/// The vectors `(p[k - 1], p[k], p[k + 1])` after `s` rotations.
fn rotate<'a, T: Scalar>(
    p: &'a mut [&mut Vector<T>; 3],
    s: usize,
) -> (&'a mut Vector<T>, &'a mut Vector<T>, &'a mut Vector<T>) {
    let [a, b, c] = p;
    match s % 3 {
        0 => (a, b, c),
        1 => (b, c, a),
        _ => (c, a, b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noisy_matches_petsc() {
        // KSPNoisyHash_Private() at 0, 1, and 12345.
        assert_eq!(noisy(0), -1.073741824);
        assert_eq!(noisy(1), -0.6614840765000001);
        assert_eq!(noisy(12345), -0.1999688835);
    }
}
