//! What a nonlinear solver needs from a problem.

use oxpetsc_core::{Result, Scalar, bail};
use oxpetsc_ksp::{Hierarchy, NullSpace};
use oxpetsc_mat::{CsrMat, FdStep};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

/// How the solver computes the Jacobian, which [`NonlinearProblem::coarse_jacobians`] follows
/// on the coarse grids.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum JacobianMethod {
    /// Exact derivatives, as by AD.
    Exact,
    /// Finite differences with coloring (`-snes_jacobian fd`), with the fine Jacobian's step
    /// rule, relative error of the function, and smallest `|x_j|` of the `ds` step.
    Fd {
        /// The step rule.
        step: FdStep,
        /// The relative error of the function.
        error_rel: f64,
        /// The smallest `|x_j|` of the `ds` step.
        umin: f64,
    },
}

/// A nonlinear problem `F(x) = 0` as [`Snes::solve`](crate::Snes::solve) sees it: the residual
/// and the ways it offers to get the Jacobian.
///
/// Discretizations bind their models to this trait: `GridResidual` in oxpetsc-dm for functions
/// given point by point on a grid, and `FeResidual` in oxpetsc-fe for finite element models,
/// with every derivative from automatic differentiation. A hand-written problem implements the
/// residual and whichever derivatives it has; `-snes_jacobian` chooses among them.
///
/// The problem owns its Jacobian matrix, so a caller such as a time integrator can use the same
/// matrix between solves. The solver reads the matrix during the linear solve while it evaluates
/// the residual, so [`NonlinearProblem::residual`] and [`NonlinearProblem::product`] take
/// `&self`; keep their work space in a `RefCell`.
pub trait NonlinearProblem<T: Scalar> {
    /// The layout of `x` and `F(x)`.
    fn layout(&self) -> &Arc<Layout>;

    /// Sets `f = F(x)`. Collective.
    ///
    /// # Errors
    ///
    /// Errors of the problem; they end the solve.
    fn residual(&self, x: &Vector<T>, f: &mut Vector<T>) -> Result<()>;

    /// Creates the Jacobian matrix, for problems that create it when first needed. The solver
    /// calls it before [`NonlinearProblem::matrix`] when it uses a matrix. Nothing by default.
    /// Collective.
    ///
    /// # Errors
    ///
    /// Errors of creating the matrix.
    fn create_matrix(&mut self) -> Result<()> {
        Ok(())
    }

    /// The Jacobian matrix, which [`NonlinearProblem::jacobian`] fills, or `None` if the problem
    /// has no matrix (the default).
    fn matrix(&self) -> Option<&CsrMat<T>> {
        None
    }

    /// Fills the matrix with the Jacobian at `x` (`-snes_jacobian ad`). Collective.
    ///
    /// # Errors
    ///
    /// `Unsupported` by default.
    fn jacobian(&mut self, x: &Vector<T>) -> Result<()> {
        let _ = x;
        bail!(
            Unsupported,
            "the problem has no Jacobian matrix; use -snes_jacobian fd or -snes_mf"
        )
    }

    /// A coloring of the columns of the matrix for finite differences (`-snes_jacobian fd`),
    /// one color per local column, or `None`. The solver keeps a matrix of its own for them.
    fn coloring(&self) -> Option<Vec<u32>> {
        None
    }

    /// The matrix the preconditioner is built from, which [`NonlinearProblem::jacobian`] fills
    /// beside the Jacobian, or `None` (the default) to build it from the Jacobian, as PETSc's
    /// `Pmat`. Field splits take the operator's blocks from the Jacobian with `-pc_use_amat`.
    fn preconditioner_matrix(&self) -> Option<&CsrMat<T>> {
        None
    }

    /// The fields of the unknowns for field splits (`-pc_type fieldsplit`,
    /// [`Ksp::set_splits`](oxpetsc_ksp::Ksp::set_splits)), or `None` (the default). The solver
    /// asks once for each layout it solves on.
    fn splits(&self) -> Option<Vec<oxpetsc_ksp::Split>> {
        None
    }

    /// Sets `y = J(x) a` (`-snes_jacobian ad_product`). Collective.
    ///
    /// # Errors
    ///
    /// `Unsupported` by default.
    fn product(&self, x: &Vector<T>, a: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let _ = (x, a, y);
        bail!(
            Unsupported,
            "the problem has no Jacobian products; use -snes_jacobian ad or -snes_mf"
        )
    }

    /// The grids multigrid (`-pc_type mg`) coarsens to, or `None` (the default). The solver asks
    /// once for each layout it solves on.
    fn hierarchy(&self) -> Option<Arc<dyn Hierarchy<T>>> {
        None
    }

    /// The null space of the Jacobian, or `None` (the default), for a singular problem such as
    /// one with only Neumann conditions. The linear solver keeps its iterates free of it
    /// ([`Ksp::set_null_space`](oxpetsc_ksp::Ksp::set_null_space)). The solver asks once for each
    /// layout it solves on.
    fn null_space(&self) -> Option<NullSpace<T>> {
        None
    }

    /// Vectors the Jacobian nearly annihilates, such as rigid-body modes, or `None` (the
    /// default), for smoothed aggregation (`-pc_type sa`,
    /// [`Ksp::set_near_null_space`](oxpetsc_ksp::Ksp::set_near_null_space)). The solver asks
    /// once for each layout it solves on.
    fn near_null_space(&self) -> Option<NullSpace<T>> {
        None
    }

    /// Sets `jacobians` to the Jacobians on the coarse grids of [`NonlinearProblem::hierarchy`],
    /// coarsest first, at `states`, the solution restricted to each grid, for multigrid with
    /// `-mg_coarse_operators rediscretize`. `method` is how the solver computes the fine
    /// Jacobian. `jacobians` holds the matrices of the previous call, to fill again. Collective.
    ///
    /// # Errors
    ///
    /// `Unsupported` by default.
    fn coarse_jacobians(
        &mut self,
        states: &[Vector<T>],
        method: JacobianMethod,
        jacobians: &mut Vec<CsrMat<T>>,
    ) -> Result<()> {
        let _ = (states, method, jacobians);
        bail!(
            Unsupported,
            "the problem has no coarse Jacobians; use -mg_coarse_operators galerkin"
        )
    }
}
