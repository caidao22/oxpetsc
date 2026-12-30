//! Matrix-free Jacobian-vector products by finite differences (PETSc's `MatMFFD`).

use oxpetsc_core::{RealScalar, Result, Scalar, log_event};
use oxpetsc_mat::{FdStep, Operator, VectorFn};
use oxpetsc_vec::{Layout, NormType, Vector};
use std::cell::{Cell, RefCell};
use std::sync::Arc;

/// The residual, shared by the Newton loop, the line search, and the matrix-free operator.
pub(crate) struct Residual<'f, T: Scalar> {
    f: RefCell<&'f mut VectorFn<'f, T>>,
}

impl<'f, T: Scalar> Residual<'f, T> {
    pub fn new(f: &'f mut VectorFn<'f, T>) -> Self {
        Residual { f: RefCell::new(f) }
    }

    /// `y = F(x)`.
    pub fn call(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        (self.f.borrow_mut())(x, y)
    }
}

/// The step rule and its parameters: `-mat_mffd_type`, `-mat_mffd_err`, and `-mat_mffd_utypical`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MffdParams {
    pub step: FdStep,
    pub error_rel: f64,
    pub utypical: f64,
}

/// `y = (F(u + h a) - F(u)) / h`, which approximates `J(u) a`, with `u` and `F(u)` fixed when the
/// operator is created.
pub(crate) struct Mffd<'a, 'f, T: Scalar> {
    func: &'a Residual<'f, T>,
    u: &'a Vector<T>,
    fu: &'a Vector<T>,
    w: RefCell<&'a mut Vector<T>>,
    params: MffdParams,
    // sqrt(1 + ||u||) for the wp rule, computed at the first product.
    normu_fact: Cell<Option<f64>>,
}

impl<'a, 'f, T: Scalar> Mffd<'a, 'f, T> {
    pub fn new(
        func: &'a Residual<'f, T>,
        u: &'a Vector<T>,
        fu: &'a Vector<T>,
        w: &'a mut Vector<T>,
        params: MffdParams,
    ) -> Self {
        Mffd {
            func,
            u,
            fu,
            w: RefCell::new(w),
            params,
            normu_fact: Cell::new(None),
        }
    }

    /// The differencing step for direction `a`, or `None` if `a` is zero.
    fn step(&self, a: &Vector<T>) -> Result<Option<T>> {
        let p = &self.params;
        Ok(match p.step {
            FdStep::Wp => {
                let fact = match self.normu_fact.get() {
                    Some(f) => f,
                    None => {
                        let f = (1.0 + self.u.norm(NormType::Two)?.to_f64()).sqrt();
                        self.normu_fact.set(Some(f));
                        f
                    }
                };
                let norma = a.norm(NormType::Two)?.to_f64();
                (norma != 0.0).then(|| T::from_f64(p.error_rel * fact / norma))
            }
            FdStep::Ds => {
                let dot = self.u.dot(a)?;
                let sum = a.norm(NormType::One)?.to_f64();
                let nrm = a.norm(NormType::Two)?.to_f64();
                (nrm != 0.0).then(|| {
                    // Keep |dot| at least utypical * ||a||_1, with its sign.
                    let floor = p.utypical * sum;
                    let dot = if dot.abs().to_f64() >= floor {
                        dot
                    } else if dot.re().to_f64() >= 0.0 {
                        T::from_f64(floor)
                    } else {
                        T::from_f64(-floor)
                    };
                    dot * T::from_f64(p.error_rel / (nrm * nrm))
                })
            }
        })
    }
}

impl<T: Scalar> Operator<T> for Mffd<'_, '_, T> {
    fn rows(&self) -> &Arc<Layout> {
        self.u.layout()
    }

    fn cols(&self) -> &Arc<Layout> {
        self.u.layout()
    }

    fn apply(&self, a: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let _e = log_event!("MatMultMFFD");
        let Some(h) = self.step(a)? else {
            y.set(T::zero());
            return Ok(());
        };
        let mut w = self.w.borrow_mut();
        w.waxpy(h, a, self.u)?;
        self.func.call(&w, y)?;
        y.axpy(-T::one(), self.fu)?;
        y.scale(T::one() / h);
        Ok(())
    }
}
