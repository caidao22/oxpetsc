//! A function given point by point on a grid, bound to the nonlinear solver.

use crate::{AdJacobian, AdProduct, Da, PointFunction};
use oxpetsc_core::{RealScalar, Result, ensure};
use oxpetsc_ksp::Hierarchy;
use oxpetsc_mat::CsrMat;
use oxpetsc_snes::NonlinearProblem;
use oxpetsc_vec::{Layout, Vector};
use std::cell::RefCell;
use std::sync::Arc;

/// `F(x) = 0` for a function given point by point on a grid, with every derivative by automatic
/// differentiation: the Jacobian matrix with [`AdJacobian`], Jacobian-vector products with
/// [`AdProduct`], and the grid's coloring for finite differences.
///
/// The Jacobian matrix and the derivatives' work space are created when first needed and kept,
/// so a problem solved repeatedly sets up once.
///
/// The grid is the hierarchy for multigrid. With `-mg_coarse_operators rediscretize`, the
/// Jacobians of the coarse levels are those of the same function on the coarse grids, so the
/// function must take the grid size from the patch ([`Patch::mx`](crate::Patch::mx)).
///
/// # Examples
///
/// Solves `x_i^2 = 2` at every point of a grid.
///
/// ```
/// use oxpetsc_core::{Comm, Scalar};
/// use oxpetsc_dm::{DaBuilder, GridResidual, Patch, PointFunction};
/// use oxpetsc_snes::Snes;
///
/// struct F;
/// impl PointFunction<1> for F {
///     fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
///         let [u] = x[0];
///         [u * u - S::from_f64(2.0)]
///     }
/// }
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let da = DaBuilder::new_1d(&Comm::serial(), 3).build()?;
/// let mut x = da.global_vector::<f64>();
/// x.set(1.0);
/// let info = Snes::new(da.comm()).solve(&mut GridResidual::new(&da, &F)?, &mut x)?;
/// assert!(info.reason.converged());
/// assert!((x.as_slice()[0] - 2.0_f64.sqrt()).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
pub struct GridResidual<'a, T: RealScalar, F, const D: usize> {
    da: &'a Da,
    fun: &'a F,
    local: RefCell<Vec<T>>,
    matrix: Option<CsrMat<T>>,
    ad: Option<AdJacobian<T>>,
    product: RefCell<Option<AdProduct<T>>>,
    // The coarse grids of multigrid, coarsest first, with their Jacobians' work space.
    coarse: Vec<AdJacobian<T>>,
}

impl<'a, T: RealScalar, F: PointFunction<D>, const D: usize> GridResidual<'a, T, F, D> {
    /// Binds `fun` to `da`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `D` is not the grid's number of degrees of freedom.
    #[track_caller]
    pub fn new(da: &'a Da, fun: &'a F) -> Result<Self> {
        ensure!(
            D == da.dof(),
            Incompatible,
            "a function with {D} values per point on a grid with {} degrees of freedom",
            da.dof()
        );
        Ok(GridResidual {
            da,
            fun,
            local: RefCell::new(da.local_vec()),
            matrix: None,
            ad: None,
            product: RefCell::new(None),
            coarse: Vec::new(),
        })
    }
}

impl<T: RealScalar, F: PointFunction<D>, const D: usize> NonlinearProblem<T>
    for GridResidual<'_, T, F, D>
{
    fn layout(&self) -> &Arc<Layout> {
        self.da.layout()
    }

    fn residual(&self, x: &Vector<T>, f: &mut Vector<T>) -> Result<()> {
        self.da
            .eval_points(self.fun, x, f, &mut self.local.borrow_mut())
    }

    fn create_matrix(&mut self) -> Result<()> {
        if self.matrix.is_none() {
            self.matrix = Some(self.da.create_matrix()?);
        }
        Ok(())
    }

    fn matrix(&self) -> Option<&CsrMat<T>> {
        self.matrix.as_ref()
    }

    fn jacobian(&mut self, x: &Vector<T>) -> Result<()> {
        self.create_matrix()?;
        let da = self.da;
        let j = self.matrix.as_mut().expect("created above");
        self.ad
            .get_or_insert_with(|| AdJacobian::new(da))
            .compute(self.fun, x, j)
    }

    fn coloring(&self) -> Option<Vec<u32>> {
        Some(self.da.coloring())
    }

    fn product(&self, x: &Vector<T>, a: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let da = self.da;
        self.product
            .borrow_mut()
            .get_or_insert_with(|| AdProduct::new(da))
            .apply(self.fun, x, a, y)
    }

    fn hierarchy(&self) -> Option<Arc<dyn Hierarchy<T>>> {
        Some(Arc::new(self.da.clone()))
    }

    fn coarse_jacobians(
        &mut self,
        states: &[Vector<T>],
        jacobians: &mut Vec<CsrMat<T>>,
    ) -> Result<()> {
        let fits = |c: &[AdJacobian<T>]| {
            c.len() == states.len()
                && c.iter()
                    .zip(states)
                    .all(|(a, s)| a.da().layout().same(s.layout()))
        };
        if !fits(&self.coarse) {
            let mut grids = Vec::with_capacity(states.len());
            for _ in states {
                grids.push(grids.last().unwrap_or(self.da).coarsen()?);
            }
            grids.reverse();
            self.coarse = grids.iter().map(AdJacobian::new).collect();
            ensure!(
                fits(&self.coarse),
                Incompatible,
                "the states do not have the layouts of the coarsened grids"
            );
        }
        if jacobians.len() != states.len()
            || jacobians
                .iter()
                .zip(states)
                .any(|(j, s)| !j.rows().same(s.layout()))
        {
            jacobians.clear();
            for ad in &self.coarse {
                jacobians.push(ad.da().create_matrix()?);
            }
        }
        for ((ad, s), j) in self.coarse.iter_mut().zip(states).zip(jacobians) {
            ad.compute(self.fun, s, j)?;
        }
        Ok(())
    }
}

impl<T: RealScalar, F, const D: usize> std::fmt::Debug for GridResidual<'_, T, F, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GridResidual")
            .field("dof", &D)
            .finish_non_exhaustive()
    }
}
