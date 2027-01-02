//! Preconditioners made of preconditioners (`-pc_type composite`) and from closures.

use crate::Pc;
use oxpetsc_core::{Prefixed, Result, Scalar, bail, ensure, log_event};
use oxpetsc_mat::CsrMat;
use oxpetsc_vec::{Layout, Vector};
use std::sync::{Arc, Mutex};

/// How a [`Composite`] combines its preconditioners `B_0, B_1, ...`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompositeType {
    /// `y = B_0 x + B_1 x + ...`.
    Additive,
    /// Each one corrects the residual the ones before it leave: `y = B_0 x`, then
    /// `y += B_i (x - A y)` for `i = 1, 2, ...`. Needs the operator.
    #[default]
    Multiplicative,
    /// The multiplicative sequence followed by the same in reverse order, so that a symmetric
    /// preconditioner stays symmetric. Needs the operator.
    SymmetricMultiplicative,
}

oxpetsc_core::option_choices!(CompositeType {
    "additive" => CompositeType::Additive,
    "multiplicative" => CompositeType::Multiplicative,
    "symmetric_multiplicative" => CompositeType::SymmetricMultiplicative,
});

impl CompositeType {
    /// Reads `-pc_composite_type`.
    pub(crate) fn read(opts: &Prefixed) -> Result<Self> {
        opts.section("Composite preconditioner");
        opts.read(
            "pc_composite_type",
            CompositeType::default(),
            "how the preconditioners combine",
        )
    }
}

/// Work vectors for one application, kept between applications.
type Work<T> = Mutex<Option<(Vector<T>, Vector<T>, Vector<T>)>>;

/// Several preconditioners applied together (PETSc's `PCCOMPOSITE`).
///
/// With `-pc_type composite`, `-pc_composite_pcs` lists the types (`jacobi,ilut`, say) and
/// `-pc_composite_type` the combination.
pub struct Composite<T: Scalar> {
    kind: CompositeType,
    pcs: Vec<Box<dyn Pc<T>>>,
    // The operator of the multiplicative kinds.
    a: Option<CsrMat<T>>,
    work: Work<T>,
}

impl<T: Scalar> Composite<T> {
    /// Combines `pcs`, which must not be empty, in the order given.
    pub fn new(kind: CompositeType, pcs: Vec<Box<dyn Pc<T>>>) -> Self {
        assert!(!pcs.is_empty(), "a composite needs a preconditioner");
        Composite {
            kind,
            pcs,
            a: None,
            work: Mutex::new(None),
        }
    }

    /// The indices of the preconditioners in the order they act.
    fn order(&self) -> Vec<usize> {
        let k = self.pcs.len();
        let mut order: Vec<usize> = (0..k).collect();
        if self.kind == CompositeType::SymmetricMultiplicative {
            order.extend((0..k.saturating_sub(1)).rev());
        }
        order
    }
}

impl<T: Scalar> Pc<T> for Composite<T> {
    #[track_caller]
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        self.setup_with(None, pmat)
    }

    #[track_caller]
    fn setup_with(&mut self, amat: Option<&CsrMat<T>>, pmat: &CsrMat<T>) -> Result<()> {
        let _e = log_event!("PCSetUp");
        for pc in &mut self.pcs {
            pc.setup_with(amat, pmat)?;
        }
        self.a = (self.kind != CompositeType::Additive).then(|| amat.unwrap_or(pmat).clone());
        *self.work.lock().expect("lock") = None;
        Ok(())
    }

    #[track_caller]
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let _e = log_event!("PCApply");
        let mut guard = self.work.lock().expect("lock");
        let (r, z, ay) = guard.get_or_insert_with(|| (x.duplicate(), x.duplicate(), x.duplicate()));
        let minus_one = T::zero() - T::one();
        match self.kind {
            CompositeType::Additive => {
                self.pcs[0].apply(x, y)?;
                for pc in &self.pcs[1..] {
                    pc.apply(x, z)?;
                    y.axpy(T::one(), z)?;
                }
            }
            _ => {
                let Some(a) = &self.a else {
                    bail!(ArgWrong, "the preconditioner is not set up");
                };
                let order = self.order();
                self.pcs[order[0]].apply(x, y)?;
                for &i in &order[1..] {
                    a.mult(y, ay)?;
                    r.copy_from(x)?;
                    r.axpy(minus_one, ay)?;
                    self.pcs[i].apply(r, z)?;
                    y.axpy(T::one(), z)?;
                }
            }
        }
        Ok(())
    }

    fn setup_without_matrix(&mut self, layout: &Arc<Layout>) -> Result<()> {
        ensure!(
            self.kind == CompositeType::Additive,
            ArgWrong,
            "a multiplicative composite needs the operator as a matrix"
        );
        for pc in &mut self.pcs {
            pc.setup_without_matrix(layout)?;
        }
        Ok(())
    }

    fn set_null_space(&mut self, null_space: Option<Arc<crate::NullSpace<T>>>) {
        for pc in &mut self.pcs {
            pc.set_null_space(null_space.clone());
        }
    }

    fn set_near_null_space(&mut self, near_null: Option<Arc<crate::NullSpace<T>>>) {
        for pc in &mut self.pcs {
            pc.set_near_null_space(near_null.clone());
        }
    }

    fn set_splits(&mut self, splits: Option<Arc<[crate::Split]>>) {
        for pc in &mut self.pcs {
            pc.set_splits(splits.clone());
        }
    }

    fn set_nesting(&mut self, tab_level: usize, error_if_not_converged: bool) {
        for pc in &mut self.pcs {
            pc.set_nesting(tab_level, error_if_not_converged);
        }
    }
}

type ApplyFn<T> = dyn Fn(&Vector<T>, &mut Vector<T>) -> Result<()> + Send + Sync;
type SetupFn<T> = dyn FnMut(&CsrMat<T>) -> Result<()> + Send + Sync;

/// A preconditioner given by closures (PETSc's `PCSHELL`): `apply` computes `y = B x`, and an
/// optional `setup` runs when the solver sets up with a matrix. It works without a matrix
/// too, for matrix-free operators.
///
/// ```
/// use oxpetsc_core::Comm;
/// use oxpetsc_ksp::{Ksp, KspType, Shell};
/// use oxpetsc_mat::MatBuilder;
/// use oxpetsc_vec::{Layout, Vector};
///
/// let comm = Comm::serial();
/// let layout = Layout::from_global(&comm, 100)?;
/// let mut builder = MatBuilder::square(&layout);
/// for i in 0..100 {
///     builder.add(i, i, 2.0)?;
///     if i > 0 {
///         builder.add(i, i - 1, -1.0)?;
///         builder.add(i - 1, i, -1.0)?;
///     }
/// }
/// let a = builder.assemble()?;
/// let mut b = Vector::new(&layout);
/// b.set(1.0);
///
/// // Jacobi: setup keeps the inverse diagonal, apply multiplies by it.
/// let shell = Shell::with_state(
///     None,
///     |inverse, pmat| {
///         *inverse = Some(pmat.diagonal_inverse()?);
///         Ok(())
///     },
///     |inverse: &Option<Vector<f64>>, x, y| y.pointwise_mult(x, inverse.as_ref().unwrap()),
/// );
/// let mut ksp = Ksp::new(&comm);
/// ksp.set_type(KspType::Cg).set_rtol(1e-8)?;
/// ksp.set_pc(Box::new(shell));
/// let mut x = Vector::new(&layout);
/// assert!(ksp.solve(&a, &b, &mut x)?.reason.converged());
/// # Ok::<(), oxpetsc_core::Error>(())
/// ```
pub struct Shell<T: Scalar> {
    apply: Box<ApplyFn<T>>,
    setup: Option<Box<SetupFn<T>>>,
}

impl<T: Scalar> Shell<T> {
    /// A preconditioner that calls `apply`.
    pub fn new(
        apply: impl Fn(&Vector<T>, &mut Vector<T>) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        Shell {
            apply: Box::new(apply),
            setup: None,
        }
    }

    /// A preconditioner with state `state`: `setup` rebuilds it from the preconditioner matrix
    /// at each setup, and `apply` computes `y = B x` from it.
    pub fn with_state<S: Send + 'static>(
        state: S,
        mut setup: impl FnMut(&mut S, &CsrMat<T>) -> Result<()> + Send + Sync + 'static,
        apply: impl Fn(&S, &Vector<T>, &mut Vector<T>) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        let state = Arc::new(Mutex::new(state));
        let shared = Arc::clone(&state);
        Shell::new(move |x, y| apply(&state.lock().expect("no panic holds the state"), x, y))
            .with_setup(move |pmat| {
                setup(&mut shared.lock().expect("no panic holds the state"), pmat)
            })
    }

    /// Calls `setup` with the preconditioner matrix at each setup.
    #[must_use]
    pub fn with_setup(
        mut self,
        setup: impl FnMut(&CsrMat<T>) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        self.setup = Some(Box::new(setup));
        self
    }
}

impl<T: Scalar> Pc<T> for Shell<T> {
    #[track_caller]
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        match &mut self.setup {
            Some(f) => f(pmat),
            None => Ok(()),
        }
    }

    #[track_caller]
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let _e = log_event!("PCApply");
        (self.apply)(x, y)
    }

    fn setup_without_matrix(&mut self, _layout: &Arc<Layout>) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BlockPc, Ilut, Jacobi, Ksp, KspType, PcNone};
    use oxpetsc_core::Comm;
    use oxpetsc_mat::MatBuilder;

    fn laplacian(n: i64) -> (CsrMat<f64>, Vector<f64>, Arc<Layout>) {
        let comm = Comm::serial();
        let layout = Layout::from_global(&comm, n).unwrap();
        let mut builder = MatBuilder::square(&layout);
        for i in 0..n {
            builder.add(i, i, 2.0).unwrap();
            if i > 0 {
                builder.add(i, i - 1, -1.0).unwrap();
                builder.add(i - 1, i, -1.0).unwrap();
            }
        }
        let mut b = Vector::new(&layout);
        b.set(1.0);
        (builder.assemble().unwrap(), b, layout)
    }

    fn apply_to_ones(pc: &mut dyn Pc<f64>, a: &CsrMat<f64>, layout: &Arc<Layout>) -> Vec<f64> {
        pc.setup(a).unwrap();
        let mut x = Vector::new(layout);
        x.set(1.0);
        let mut y = Vector::new(layout);
        pc.apply(&x, &mut y).unwrap();
        let mut out = vec![0.0; layout.local_size()];
        y.copy_to_host(&mut out).unwrap();
        out
    }

    #[test]
    fn additive_sums_the_parts() {
        let (a, _, layout) = laplacian(10);
        let jacobi = apply_to_ones(&mut BlockPc::new(Box::new(Jacobi::new())), &a, &layout);
        let mut add = Composite::new(
            CompositeType::Additive,
            vec![
                Box::new(BlockPc::new(Box::new(Jacobi::new()))),
                Box::new(BlockPc::new(Box::new(Jacobi::new()))),
            ],
        );
        let sum = apply_to_ones(&mut add, &a, &layout);
        for (s, j) in sum.iter().zip(&jacobi) {
            assert!((s - 2.0 * j).abs() < 1e-14);
        }
    }

    #[test]
    fn multiplicative_with_an_exact_part_is_exact() {
        // The second part sees a zero residual after the exact first one.
        let (a, b, layout) = laplacian(30);
        for kind in [
            CompositeType::Multiplicative,
            CompositeType::SymmetricMultiplicative,
        ] {
            let mut pc = Composite::new(
                kind,
                vec![
                    Box::new(BlockPc::new(Box::new(Ilut::with_config(
                        crate::IlutConfig { tol: 0.0, fill: 30 },
                    )))),
                    Box::new(BlockPc::new(Box::new(Jacobi::new()))),
                ],
            );
            pc.setup(&a).unwrap();
            let mut x = Vector::new(&layout);
            pc.apply(&b, &mut x).unwrap();
            let mut r = b.duplicate();
            a.mult(&x, &mut r).unwrap();
            r.axpy(-1.0, &b).unwrap();
            assert!(
                r.norm(oxpetsc_vec::NormType::Two).unwrap() < 1e-11,
                "{kind:?}"
            );
        }
    }

    #[test]
    fn a_shell_and_a_composite_drive_a_solve() {
        let comm = Comm::serial();
        let (a, b, layout) = laplacian(50);
        let shell = Shell::<f64>::new(|x, y| {
            y.copy_from(x)?;
            y.scale(0.5);
            Ok(())
        });
        let composite = Composite::new(
            CompositeType::Multiplicative,
            vec![Box::new(shell), Box::new(BlockPc::new(Box::new(PcNone)))],
        );
        let mut x = Vector::new(&layout);
        let mut ksp = Ksp::new(&comm);
        ksp.set_type(KspType::Gmres).set_rtol(1e-10).unwrap();
        ksp.set_pc(Box::new(composite));
        let info = ksp.solve(&a, &b, &mut x).unwrap();
        assert!(info.reason.converged());
    }
}
