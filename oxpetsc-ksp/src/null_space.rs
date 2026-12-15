//! Null spaces of singular operators.

use oxpetsc_core::{RealScalar, Result, Scalar, ensure};
use oxpetsc_vec::{Layout, NormType, Vector};
use std::sync::Arc;

/// The null space of a singular operator: the constants, orthonormal vectors, or both (PETSc's
/// `MatNullSpace`). A solver given one ([`Ksp::set_null_space`](crate::Ksp::set_null_space))
/// keeps its iterates free of it.
#[derive(Clone, Debug)]
pub struct NullSpace<T: Scalar> {
    layout: Arc<Layout>,
    // The ones vector, when the constants are in the space.
    ones: Option<Vector<T>>,
    vectors: Vec<Vector<T>>,
}

impl<T: Scalar> NullSpace<T> {
    /// The constant vectors on `layout`.
    pub fn constant(layout: &Arc<Layout>) -> Self {
        let mut ones = Vector::new(layout);
        ones.set(T::one());
        NullSpace {
            layout: layout.clone(),
            ones: Some(ones),
            vectors: Vec::new(),
        }
    }

    /// The span of `vectors`, and of the constants if `constant`. The vectors are orthonormalized,
    /// against the constants too. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if a vector does not have `layout`.
    /// - `ArgWrong` if the vectors are linearly dependent, or depend on the constants.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn new(layout: &Arc<Layout>, constant: bool, vectors: Vec<Vector<T>>) -> Result<Self> {
        ensure!(
            vectors.iter().all(|v| v.layout().same(layout)),
            Incompatible,
            "the null space vectors need the layout of the operator"
        );
        let mut space = if constant {
            Self::constant(layout)
        } else {
            NullSpace {
                layout: layout.clone(),
                ones: None,
                vectors: Vec::new(),
            }
        };
        for (k, mut v) in vectors.into_iter().enumerate() {
            let before = v.norm(NormType::Two)?.to_f64();
            // Twice, as modified Gram-Schmidt alone loses orthogonality.
            space.remove(&mut v)?;
            space.remove(&mut v)?;
            let after = v.normalize()?.to_f64();
            ensure!(
                after > 1e-10 * before,
                ArgWrong,
                "null space vector {k} depends on the ones before it"
            );
            space.vectors.push(v);
        }
        Ok(space)
    }

    /// The layout of the vectors.
    pub fn layout(&self) -> &Arc<Layout> {
        &self.layout
    }

    /// Whether the constants are in the space.
    pub fn has_constant(&self) -> bool {
        self.ones.is_some()
    }

    /// The orthonormal vectors besides the constants.
    pub fn vectors(&self) -> &[Vector<T>] {
        &self.vectors
    }

    /// Removes the components of `v` in the space, as PETSc's `MatNullSpaceRemove()`: the mean,
    /// then the projections on the vectors. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `v` does not have the layout of the space.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn remove(&self, v: &mut Vector<T>) -> Result<()> {
        ensure!(
            v.layout().same(&self.layout),
            Incompatible,
            "the vector does not have the layout of the null space"
        );
        if let Some(ones) = &self.ones {
            let n = self.layout.global_size();
            if n > 0 {
                let shift = v.sum()? / T::from_f64(-(n as f64));
                v.axpy(shift, ones)?;
            }
        }
        if !self.vectors.is_empty() {
            let refs: Vec<&Vector<T>> = self.vectors.iter().collect();
            let mut alphas = v.mdot(&refs)?;
            alphas.iter_mut().for_each(|a| *a = -*a);
            v.maxpy(&alphas, &refs)?;
        }
        Ok(())
    }

    /// The largest `||A n|| / ||n||` over the basis, the constants included, to check that the
    /// space is the operator's null space. Collective.
    ///
    /// # Errors
    ///
    /// As [`Operator::apply`](oxpetsc_mat::Operator::apply).
    pub fn residual(&self, a: &dyn oxpetsc_mat::Operator<T>) -> Result<f64> {
        let mut worst = 0.0_f64;
        let mut av = Vector::new(&self.layout);
        for v in self.ones.iter().chain(&self.vectors) {
            a.apply(v, &mut av)?;
            let r = av.norm(NormType::Two)?.to_f64() / v.norm(NormType::Two)?.to_f64();
            worst = worst.max(r);
        }
        Ok(worst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::Comm;

    #[test]
    fn removal_leaves_no_component() -> Result<()> {
        let layout = Layout::from_global(&Comm::serial(), 4)?;
        let v = Vector::from_vec(&layout, vec![1.0, 2.0, 3.0, 5.0])?;
        let ns = NullSpace::new(&layout, true, vec![v])?;
        assert_eq!(ns.vectors().len(), 1);
        let w = &ns.vectors()[0];
        assert!(w.sum()?.abs() < 1e-14);
        let norm: f64 = w.norm(NormType::Two)?;
        assert!((norm - 1.0).abs() < 1e-14);
        let mut x = Vector::from_vec(&layout, vec![4.0, -1.0, 0.5, 2.0])?;
        ns.remove(&mut x)?;
        assert!(x.sum()?.abs() < 1e-13 && x.dot(w)?.abs() < 1e-13);
        let dependent = Vector::from_vec(&layout, vec![2.0; 4])?;
        let e = NullSpace::new(&layout, true, vec![dependent]).unwrap_err();
        assert_eq!(e.kind(), oxpetsc_core::ErrorKind::ArgWrong);
        Ok(())
    }
}
