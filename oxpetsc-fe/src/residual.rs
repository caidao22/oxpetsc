//! A finite element model on a space, bound to the nonlinear solver.

use crate::cell::{self, Point};
use crate::{FeModel, Integrands, QuadPoint, Space};
use oxpetsc_core::{Dual, LocalIndex, RealScalar, Result, Scalar, bail, ensure, log_event};
use oxpetsc_mat::CsrMat;
use oxpetsc_snes::NonlinearProblem;
use oxpetsc_vec::{Layout, Vector};
use std::cell::RefCell;
use std::sync::Arc;

/// `F(u) = 0` for a [`FeModel`] on a [`Space`], with every derivative by automatic
/// differentiation at the quadrature points: the Jacobian matrix, assembled from cell matrices,
/// and Jacobian-vector products with `Dual<T, 1>`.
///
/// The global vector holds the free degrees of freedom; the constrained ones take the model's
/// Dirichlet values, computed when the problem is created. On a distributed mesh, each process
/// computes the rows it owns from its cells and ghost cells, after one exchange of ghost values.
///
/// # Examples
///
/// Poisson's equation on the unit square with the solution `x^2 + y^2`, which P2 elements
/// represent exactly.
///
/// ```
/// use oxpetsc_core::{Comm, Scalar};
/// use oxpetsc_dm::{CellType, Mesh};
/// use oxpetsc_fe::{FeModel, FeResidual, Integrands, QuadPoint, SpaceBuilder};
/// use oxpetsc_snes::Snes;
///
/// struct Poisson;
/// impl<const D: usize> FeModel<1, D> for Poisson {
///     fn eval<S: Scalar>(&self, p: &QuadPoint<S, 1, D>, r: &mut Integrands<S, 1, D>) {
///         r.f0 = [S::from_f64(2.0 * D as f64)];
///         r.f1 = p.grad;
///     }
///     fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; D]) -> [S; 1] {
///         [x.iter().map(|&xi| xi * xi).sum()]
///     }
/// }
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let comm = Comm::serial();
/// // The unit square as four triangles around its center.
/// let coords = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.5];
/// let cells = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
/// let mesh = Mesh::from_arrays(&comm, CellType::Triangle, cells, coords, vec![])?;
/// let space = SpaceBuilder::new(&mesh).degree(2).dirichlet_boundary().build()?;
/// let mut u = space.global_vector::<f64>();
/// // Poisson works in any dimension, so the problem's type names it.
/// let mut problem: FeResidual<f64, _, 1, 2> = FeResidual::new(&space, &Poisson)?;
/// Snes::new(&comm).solve(&mut problem, &mut u)?;
/// let exact = |x: &[f64]| vec![x[0] * x[0] + x[1] * x[1]];
/// assert!(problem.l2_error(&u, exact)? < 1e-12);
/// # Ok(())
/// # }
/// ```
pub struct FeResidual<'a, T: RealScalar, M, const C: usize, const D: usize> {
    space: &'a Space<'a>,
    model: &'a M,
    // Dirichlet values, one per constrained value of the space.
    bc: Vec<T>,
    matrix: Option<CsrMat<T>>,
    // The preconditioner matrix, if the model has a term for it.
    pre_matrix: Option<CsrMat<T>>,
    has_pre: bool,
    null_space: Option<oxpetsc_ksp::NullSpace<T>>,
    // Fields whose split has the constants as null space.
    constant_fields: Vec<String>,
    // The off-diagonal column of each ghost value, or -1.
    ghost_cols: Vec<LocalIndex>,
    // Free values on this process, ghosts included, for u and a direction.
    local: RefCell<(Vec<T>, Vec<T>)>,
}

impl<'a, T: RealScalar, M: FeModel<C, D>, const C: usize, const D: usize>
    FeResidual<'a, T, M, C, D>
{
    /// Binds `model` to `space` and computes the Dirichlet values.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `C` is not the space's number of components or `D` its dimension.
    #[track_caller]
    pub fn new(space: &'a Space<'a>, model: &'a M) -> Result<Self> {
        ensure!(
            C == space.components() && D == space.dim(),
            Incompatible,
            "a model with {C} components in {D}-D on a space with {} in {}-D",
            space.components(),
            space.dim()
        );
        let bc = space
            .constrained
            .iter()
            .map(|&(n, k, g)| {
                let p = space.node_position(n as usize);
                let x: [T; D] = std::array::from_fn(|d| T::from_f64(p[d]));
                model.dirichlet(&space.constraint_names()[g as usize], &x)[k as usize]
            })
            .collect();
        let qp = QuadPoint {
            u: [T::zero(); C],
            grad: [[T::zero(); D]; C],
            x: [T::zero(); D],
        };
        let has_pre = model.eval_preconditioner(&qp, &mut Integrands::new());
        Ok(FeResidual {
            space,
            model,
            bc,
            matrix: None,
            pre_matrix: None,
            has_pre,
            null_space: None,
            constant_fields: Vec::new(),
            ghost_cols: Vec::new(),
            local: RefCell::default(),
        })
    }

    /// The space.
    pub fn space(&self) -> &'a Space<'a> {
        self.space
    }

    /// Sets the null space of the Jacobian, such as [`Space::field_constants`] of the pressure.
    pub fn set_null_space(&mut self, null_space: oxpetsc_ksp::NullSpace<T>) -> &mut Self {
        self.null_space = Some(null_space);
        self
    }

    /// Makes the constants of the field `name` the null space of the Jacobian and of the field's
    /// block in field splits, as for the pressure of enclosed flow.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if the space has no field `name`.
    pub fn set_constant_null_space(&mut self, name: &str) -> Result<&mut Self> {
        self.null_space = Some(self.space.field_constants(name)?);
        self.constant_fields.push(name.to_owned());
        Ok(self)
    }

    /// The values at every node on this process, ghost nodes included, `C` per node, with the
    /// Dirichlet values where constrained and zero at nodes no cell uses, for output.
    /// Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `u` does not have the space's layout.
    /// - `Unsupported` if `u` is in a memory space without CPU kernels.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn nodal_values(&self, u: &Vector<T>) -> Result<Vec<T>> {
        ensure!(
            u.layout().same(self.space.layout()),
            Incompatible,
            "u does not have the space's layout"
        );
        let mut local = Vec::new();
        self.space.ghosted(u.cpu()?, &mut local)?;
        Ok(self.space.nodal(|s| self.value(&local, s)))
    }

    /// The L2 norm of `u - exact` over the mesh with the space's quadrature (PETSc's
    /// `DMComputeL2Diff`). Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `u` does not have the space's layout.
    /// - `Unsupported` if `u` is in a memory space without CPU kernels.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn l2_error(&self, u: &Vector<T>, exact: impl Fn(&[f64]) -> Vec<f64>) -> Result<f64> {
        ensure!(
            u.layout().same(self.space.layout()),
            Incompatible,
            "u does not have the space's layout"
        );
        let mut local = Vec::new();
        self.space.ghosted(u.cpu()?, &mut local)?;
        cell::l2_error::<C, D>(self.space, |s| self.value(&local, s).to_f64(), exact)
    }

    /// The L2 norm of `u - exact` over each field, in the space's order (PETSc's
    /// `DMComputeL2FieldDiff`). Collective.
    ///
    /// # Errors
    ///
    /// As [`l2_error`](Self::l2_error).
    #[track_caller]
    pub fn l2_field_errors(
        &self,
        u: &Vector<T>,
        exact: impl Fn(&[f64]) -> Vec<f64>,
    ) -> Result<Vec<f64>> {
        ensure!(
            u.layout().same(self.space.layout()),
            Incompatible,
            "u does not have the space's layout"
        );
        let mut local = Vec::new();
        self.space.ghosted(u.cpu()?, &mut local)?;
        cell::l2_field_errors::<C, D>(self.space, |s| self.value(&local, s).to_f64(), exact)
    }

    /// The value with slot `s`: free, unused, or constrained.
    #[inline(always)]
    fn value(&self, u: &[T], s: i64) -> T {
        match s {
            0.. => u[s as usize],
            i64::MIN => T::zero(),
            _ => self.bc[(-1 - s) as usize],
        }
    }

    /// Adds the integrands `eval` gives at `p` against the test functions to `re`.
    #[inline(always)]
    fn residual_at<S: Scalar, const N: usize>(
        p: &Point<'_, D, N>,
        ue: &[S],
        re: &mut [S],
        eval: impl FnOnce(&QuadPoint<S, C, D>, &mut Integrands<S, C, D>),
    ) {
        let qp = cell::quad_point(p, cell::interpolate(p, ue));
        let mut r = Integrands::new();
        eval(&qp, &mut r);
        cell::project(p, &r, re);
    }

    /// Adds the residual of cell `c` and its natural facets with values `ue` (node by node) to
    /// `re`.
    #[inline(always)]
    fn cell_residual<S: Scalar, const N: usize>(&self, c: usize, ue: &[S], re: &mut [S]) {
        let s = self.space;
        for q in 0..s.quadrature().len() {
            let p = cell::cell_point::<D, N>(s, c, q);
            Self::residual_at(&p, ue, re, |qp, r| self.model.eval(qp, r));
        }
        for f in cell::facets(s, c) {
            let group = &s.natural_names()[f.group];
            for q in 0..s.facet_quad.len() {
                let p = cell::facet_point::<D, N>(s, c, f, q);
                Self::residual_at(&p, ue, re, |qp, r| {
                    let fp = cell::facet_point_of(qp, &p.n);
                    self.model.boundary(group, &fp, r)
                });
            }
        }
    }

    /// Calls `out` with the owned entries of `F(u)` in `S`, where `value` gives the free values
    /// on this process and `bc` lifts Dirichlet values.
    fn assemble_residual<S: Scalar>(
        &self,
        value: impl Fn(usize) -> S,
        bc: impl Fn(T) -> S,
        mut out: impl FnMut(usize, S),
    ) {
        let s = self.space;
        let nn = s.tab.nodes;
        let owned = 0..s.owned_free as i64;
        let (mut ue, mut re) = (vec![S::zero(); nn * C], vec![S::zero(); nn * C]);
        cell::with_nodes!(s, N => {
            for c in 0..s.mesh().num_cells() {
                s.cell_values(
                    c,
                    |slot| match slot {
                        0.. => value(slot as usize),
                        _ => bc(self.bc[(-1 - slot) as usize]),
                    },
                    &mut ue,
                );
                re.fill(S::zero());
                self.cell_residual::<S, N>(c, &ue, &mut re);
                s.fold(&mut re);
                for (i, &n) in s.cell_nodes(c).iter().enumerate() {
                    for k in 0..C {
                        let slot = s.slots[n as usize * C + k];
                        if owned.contains(&slot) {
                            out(slot as usize, re[i * C + k]);
                        }
                    }
                }
            }
        });
    }

    /// Adds the cell matrix of the integrands `eval` gives at `p`, at values `ue`, to `ke`, with
    /// derivatives in `L` dual lanes.
    #[inline(always)]
    fn jacobian_at<const L: usize, const N: usize>(
        p: &Point<'_, D, N>,
        ue: &[T],
        ke: &mut [T],
        eval: impl FnOnce(&QuadPoint<Dual<T, L>, C, D>, &mut Integrands<Dual<T, L>, C, D>),
    ) {
        let (u, grad) = cell::interpolate::<T, C, D, N>(p, ue);
        // Inputs: u[k] in lane k, grad[k][d] in lane C + k D + d.
        let qp = QuadPoint {
            u: std::array::from_fn(|k| Dual::<T, L>::variable(u[k], k)),
            grad: std::array::from_fn(|k| {
                std::array::from_fn(|d| Dual::variable(grad[k][d], C + k * D + d))
            }),
            x: p.x.map(|x| Dual::constant(T::from_f64(x))),
        };
        let mut r = Integrands::new();
        eval(&qp, &mut r);
        let (phi, g, w) = (p.phi, &p.g, T::from_f64(p.w));
        let nn = phi.len();
        let ncols = nn * C;
        for n in 0..nn {
            for b in 0..C {
                // The trial function (n, b) in the inputs: phi_n in lane b, its gradient in the
                // lanes of grad[b].
                let trial = |dv: &[T; L]| {
                    let mut t = dv[b] * T::from_f64(phi[n]);
                    for e in 0..D {
                        t += dv[C + b * D + e] * T::from_f64(g[n][e]);
                    }
                    t
                };
                for a in 0..C {
                    let a0 = trial(r.f0[a].derivatives()) * w;
                    let a1: [T; D] = std::array::from_fn(|d| trial(r.f1[a][d].derivatives()) * w);
                    for m in 0..nn {
                        let mut v = a0 * T::from_f64(phi[m]);
                        for d in 0..D {
                            v += a1[d] * T::from_f64(g[m][d]);
                        }
                        ke[(m * C + a) * ncols + n * C + b] += v;
                    }
                }
            }
        }
    }

    /// Adds the matrix of cell `c` and its natural facets at values `ue` to `ke`.
    #[inline(always)]
    fn cell_jacobian<const L: usize, const N: usize>(
        &self,
        c: usize,
        ue: &[T],
        ke: &mut [T],
        pre: bool,
    ) {
        let s = self.space;
        for q in 0..s.quadrature().len() {
            let p = cell::cell_point::<D, N>(s, c, q);
            if pre {
                Self::jacobian_at::<L, N>(&p, ue, ke, |qp, r| {
                    self.model.eval_preconditioner(qp, r);
                });
            } else {
                Self::jacobian_at::<L, N>(&p, ue, ke, |qp, r| self.model.eval(qp, r));
            }
        }
        for f in cell::facets(s, c) {
            let group = &s.natural_names()[f.group];
            for q in 0..s.facet_quad.len() {
                let p = cell::facet_point::<D, N>(s, c, f, q);
                Self::jacobian_at::<L, N>(&p, ue, ke, |qp, r| {
                    let fp = cell::facet_point_of(qp, &p.n);
                    self.model.boundary(group, &fp, r)
                });
            }
        }
    }

    /// Fills `j`, a matrix of the problem's pattern, with the Jacobian at `u`, or with the
    /// preconditioner's term if `pre`.
    fn fill_jacobian(&self, u: &Vector<T>, j: &mut CsrMat<T>, pre: bool) -> Result<()> {
        let mut local = self.local.borrow_mut();
        self.space.ghosted(u.cpu()?, &mut local.0)?;
        let u = &local.0;
        match (C * (1 + D)).next_multiple_of(4) {
            4 => self.assemble_jacobian::<4>(u, j, pre),
            8 => self.assemble_jacobian::<8>(u, j, pre),
            12 => self.assemble_jacobian::<12>(u, j, pre),
            16 => self.assemble_jacobian::<16>(u, j, pre),
            n => bail!(
                Unsupported,
                "AD Jacobians with {n} inputs per quadrature point, above 16"
            ),
        }
    }

    fn assemble_jacobian<const L: usize>(
        &self,
        u: &[T],
        j: &mut CsrMat<T>,
        pre: bool,
    ) -> Result<()> {
        let s = self.space;
        let nn = s.tab.nodes;
        let n = nn * C;
        let (diag, offd) = j.blocks_mut();
        let (drowptr, dcols, dvalues) = diag.pattern_values_mut();
        let (orowptr, ocols, ovalues) = offd.pattern_values_mut();
        dvalues.fill(T::zero());
        ovalues.fill(T::zero());
        let mut ue = vec![T::zero(); n];
        let mut ke = vec![T::zero(); n * n];
        let (mut rows, mut cols) = (vec![-1_i64; n], vec![-1_i64; n]);
        cell::with_nodes!(s, N => {
            for c in 0..s.mesh().num_cells() {
                cell::rows_cols(s, &self.ghost_cols, c, &mut rows, &mut cols);
                if rows.iter().all(|&r| r < 0) {
                    continue;
                }
                s.cell_values(c, |slot| self.value(u, slot), &mut ue);
                ke.fill(T::zero());
                self.cell_jacobian::<L, N>(c, &ue, &mut ke, pre);
                s.fold_matrix(&mut ke);
                cell::scatter(
                    (drowptr, dcols),
                    (orowptr, ocols),
                    &rows,
                    &cols,
                    |off, k, e| match off {
                        false => dvalues[k] += ke[e],
                        true => ovalues[k] += ke[e],
                    },
                )?;
            }
        });
        Ok(())
    }
}

impl<T: RealScalar, M: FeModel<C, D>, const C: usize, const D: usize> NonlinearProblem<T>
    for FeResidual<'_, T, M, C, D>
{
    fn layout(&self) -> &Arc<Layout> {
        self.space.layout()
    }

    fn residual(&self, u: &Vector<T>, f: &mut Vector<T>) -> Result<()> {
        let _e = log_event!("FEResidual");
        let mut local = self.local.borrow_mut();
        self.space.ghosted(u.cpu()?, &mut local.0)?;
        let u = &local.0;
        let f = f.cpu_mut()?;
        f.fill(T::zero());
        self.assemble_residual(|i| u[i], |b| b, |i, v| f[i] += v);
        Ok(())
    }

    fn create_matrix(&mut self) -> Result<()> {
        if self.matrix.is_none() {
            let (matrix, ghost_cols) = cell::create_matrix(self.space)?;
            self.pre_matrix = self.has_pre.then(|| matrix.clone());
            self.matrix = Some(matrix);
            self.ghost_cols = ghost_cols;
        }
        Ok(())
    }

    fn matrix(&self) -> Option<&CsrMat<T>> {
        self.matrix.as_ref()
    }

    fn jacobian(&mut self, u: &Vector<T>) -> Result<()> {
        let _e = log_event!("FEJacobianAD");
        self.create_matrix()?;
        let mut j = self.matrix.take().expect("created above");
        let result = self.fill_jacobian(u, &mut j, false);
        self.matrix = Some(j);
        result?;
        if let Some(mut p) = self.pre_matrix.take() {
            let result = self.fill_jacobian(u, &mut p, true);
            self.pre_matrix = Some(p);
            result?;
        }
        Ok(())
    }

    fn preconditioner_matrix(&self) -> Option<&CsrMat<T>> {
        self.pre_matrix.as_ref()
    }

    /// The space's fields, if it has more than one.
    fn splits(&self) -> Option<Vec<oxpetsc_ksp::Split>> {
        self.space.splits(&self.constant_fields)
    }

    fn coloring(&self) -> Option<Vec<u32>> {
        cell::coloring(self.matrix.as_ref()?)
    }

    fn null_space(&self) -> Option<oxpetsc_ksp::NullSpace<T>> {
        self.null_space.clone()
    }

    fn near_null_space(&self) -> Option<oxpetsc_ksp::NullSpace<T>> {
        self.space.near_null_space().ok()
    }

    /// For degree 2, degree 1 below it (p-multigrid); smoothed aggregation continues below.
    fn hierarchy(&self) -> Option<Arc<dyn oxpetsc_ksp::mg::Hierarchy<T>>> {
        crate::levels::DegreeLevels::<T>::new(self.space)
            .map(|h| Arc::new(h) as Arc<dyn oxpetsc_ksp::mg::Hierarchy<T>>)
    }

    fn product(&self, u: &Vector<T>, a: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let _e = log_event!("MatMultAD");
        let mut local = self.local.borrow_mut();
        let (u_local, a_local) = &mut *local;
        self.space.ghosted(u.cpu()?, u_local)?;
        self.space.ghosted(a.cpu()?, a_local)?;
        let (u, a) = (&*u_local, &*a_local);
        let y = y.cpu_mut()?;
        y.fill(T::zero());
        self.assemble_residual(
            |i| Dual::<T, 1>::new(u[i], [a[i]]),
            Dual::constant,
            |i, v| y[i] += v.derivatives()[0],
        );
        Ok(())
    }
}

impl<T: RealScalar, M, const C: usize, const D: usize> std::fmt::Debug
    for FeResidual<'_, T, M, C, D>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeResidual")
            .field("components", &C)
            .field("dim", &D)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testmesh::{cube, tensor_cube};
    use crate::{FacetPoint, SpaceBuilder};
    use oxpetsc_core::{Comm, ErrorKind};
    use oxpetsc_dm::Mesh;

    /// A nonlinear problem with `C` coupled components: f0 = u_c^3 + u_0 u_c + sin(x . 1), f1 =
    /// (1 + u_c^2) grad u_c + u_0 grad u_{c+1}.
    struct Nonlinear;
    impl<const C: usize, const D: usize> FeModel<C, D> for Nonlinear {
        fn eval<S: Scalar>(&self, p: &QuadPoint<S, C, D>, r: &mut Integrands<S, C, D>) {
            let s = p.x.iter().fold(S::zero(), |a, &x| a + x).sin();
            for c in 0..C {
                let u = p.u[c];
                r.f0[c] = u * u * u + p.u[0] * u + s;
                for d in 0..D {
                    r.f1[c][d] =
                        (S::one() + u * u) * p.grad[c][d] + p.u[0] * p.grad[(c + 1) % C][d];
                }
            }
        }
        fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; D]) -> [S; C] {
            std::array::from_fn(|c| x[0] + S::from_f64(c as f64))
        }
        // f0 = u_c^2 n_0 + x . n, f1 = u_c n.
        fn boundary<S: Scalar>(
            &self,
            _group: &str,
            p: &FacetPoint<S, C, D>,
            r: &mut Integrands<S, C, D>,
        ) {
            let xn = (0..D).fold(S::zero(), |a, d| a + p.x[d] * p.n[d]);
            for c in 0..C {
                r.f0[c] = p.u[c] * p.u[c] * p.n[0] + xn;
                r.f1[c] = p.n.map(|n| p.u[c] * n);
            }
        }
    }

    fn check_derivatives<const C: usize, const D: usize>(degree: usize, tensor: bool) {
        let mesh = if tensor {
            tensor_cube(D, 3)
        } else {
            cube(D, 3)
        };
        // The last component fixed on the left, and boundary terms on both sides. Degree 0 mixes
        // degree 2 on the first components with degree 1 on the last.
        let builder = SpaceBuilder::new(&mesh);
        let builder = match degree {
            0 => builder.field("a", C - 1, 2).field("b", 1, 1),
            _ => builder.degree(degree).components(C),
        };
        let space = builder
            .dirichlet_components("left", &[C - 1])
            .natural("left")
            .natural("right")
            .build()
            .unwrap();
        let mut p: FeResidual<f64, _, C, D> = FeResidual::new(&space, &Nonlinear).unwrap();
        let n = space.layout().local_size();
        let wave = |k: usize, s: f64| ((k as f64 * s).sin() + 0.5) * 0.7;
        let u = Vector::from_vec(space.layout(), (0..n).map(|k| wave(k, 1.3)).collect()).unwrap();
        let a = Vector::from_vec(space.layout(), (0..n).map(|k| wave(k, 0.7)).collect()).unwrap();
        p.jacobian(&u).unwrap();
        let j = p.matrix().unwrap();
        let mut ja = space.global_vector();
        j.mult(&a, &mut ja).unwrap();
        let mut prod = space.global_vector();
        p.product(&u, &a, &mut prod).unwrap();
        // Central differences of the residual along a.
        let h = 1e-6;
        let (mut up, mut um) = (u.clone(), u.clone());
        up.axpy(h, &a).unwrap();
        um.axpy(-h, &a).unwrap();
        let (mut fp, mut fm) = (space.global_vector(), space.global_vector());
        p.residual(&up, &mut fp).unwrap();
        p.residual(&um, &mut fm).unwrap();
        let scale = ja.as_slice().iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for k in 0..n {
            let fd = (fp.as_slice()[k] - fm.as_slice()[k]) / (2.0 * h);
            let (jv, pv) = (ja.as_slice()[k], prod.as_slice()[k]);
            assert!(
                (jv - pv).abs() <= 1e-13 * scale,
                "{C} {D} P{degree} row {k}: {jv} {pv}"
            );
            assert!(
                (jv - fd).abs() <= 1e-7 * scale,
                "{C} {D} P{degree} row {k}: {jv} {fd}"
            );
        }
        // Columns that share a row have different colors.
        let colors = p.coloring().unwrap();
        let m = j.diag_block();
        for i in 0..n {
            let cols = &m.col_indices()[m.rowptr()[i]..m.rowptr()[i + 1]];
            let mut seen: Vec<u32> = cols.iter().map(|&c| colors[c as usize]).collect();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), cols.len());
        }
    }

    #[test]
    fn ad_derivatives_match_finite_differences() {
        for degree in [1, 2] {
            for tensor in [false, true] {
                check_derivatives::<1, 2>(degree, tensor);
                check_derivatives::<2, 2>(degree, tensor);
                check_derivatives::<1, 3>(degree, tensor);
                check_derivatives::<3, 3>(degree, tensor);
            }
        }
        for tensor in [false, true] {
            check_derivatives::<3, 2>(0, tensor);
            check_derivatives::<4, 3>(0, tensor);
        }
    }

    /// Plane strain elasticity with a traction t on the right side of the unit square, u_x = 0 on
    /// the left, u_y = 0 on the bottom: the uniaxial state.
    struct Axial {
        mu: f64,
        lambda: f64,
        t: f64,
    }
    impl FeModel<2, 2> for Axial {
        fn eval<S: Scalar>(&self, p: &QuadPoint<S, 2, 2>, r: &mut Integrands<S, 2, 2>) {
            let (mu, lambda, g) = (S::from_f64(self.mu), S::from_f64(self.lambda), &p.grad);
            r.f1 = std::array::from_fn(|c| std::array::from_fn(|d| mu * (g[c][d] + g[d][c])));
            for c in 0..2 {
                r.f1[c][c] += lambda * (g[0][0] + g[1][1]);
            }
        }
        fn boundary<S: Scalar>(
            &self,
            _: &str,
            _: &FacetPoint<S, 2, 2>,
            r: &mut Integrands<S, 2, 2>,
        ) {
            r.f0[0] = S::from_f64(-self.t);
        }
    }

    #[test]
    fn tractions_and_component_constraints_give_the_uniaxial_state() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../oxpetsc-dm/meshes");
        let mesh = Mesh::read_gmsh(&Comm::serial(), format!("{dir}/box.msh")).unwrap();
        let quads = Mesh::read_gmsh(&Comm::serial(), format!("{dir}/square-quad.msh")).unwrap();
        let model = Axial {
            mu: 0.7,
            lambda: 1.9,
            t: 0.3,
        };
        let s = 4.0 * model.mu * (model.lambda + model.mu);
        let exact = |x: &[f64]| {
            let ex = model.t * (model.lambda + 2.0 * model.mu) / s;
            vec![ex * x[0], -model.t * model.lambda / s * x[1]]
        };
        for (degree, mesh) in [(1, &mesh), (2, &mesh), (1, &quads), (2, &quads)] {
            let space = SpaceBuilder::new(mesh)
                .degree(degree)
                .components(2)
                .dirichlet_components("left", &[0])
                .dirichlet_components("bottom", &[1])
                .natural("right")
                .build()
                .unwrap();
            let mut p: FeResidual<f64, _, 2, 2> = FeResidual::new(&space, &model).unwrap();
            let mut u = space.global_vector();
            let mut snes = oxpetsc_snes::Snes::new(&Comm::serial());
            snes.set_tolerances(1e-14, 1e-12, 1e-14).unwrap();
            assert!(snes.solve(&mut p, &mut u).unwrap().reason.converged());
            let kind = mesh.cell_type();
            assert!(p.l2_error(&u, exact).unwrap() < 1e-11, "{kind:?} {degree}");
        }
        let bad = |b: SpaceBuilder<'_>| b.build().unwrap_err().kind();
        let b = || SpaceBuilder::new(&mesh).components(2);
        assert_eq!(
            bad(b().dirichlet_components("left", &[2])),
            ErrorKind::ArgWrong
        );
        assert_eq!(bad(b().natural("domain")), ErrorKind::ArgWrong);
        assert_eq!(bad(b().natural("nowhere")), ErrorKind::ArgWrong);
    }

    /// -lap u = f for u = sin(pi x) sin(pi y) (sin(pi z)), zero on the boundary.
    struct Sines;
    impl<const D: usize> FeModel<1, D> for Sines {
        fn eval<S: Scalar>(&self, p: &QuadPoint<S, 1, D>, r: &mut Integrands<S, 1, D>) {
            let pi = S::from_f64(std::f64::consts::PI);
            let u = p.x.iter().fold(S::one(), |a, &x| a * (pi * x).sin());
            r.f0 = [-S::from_f64(D as f64) * pi * pi * u];
            r.f1 = p.grad;
        }
    }

    fn sines_error<const D: usize>(degree: usize, n: usize, tensor: bool) -> f64 {
        let mesh = if tensor {
            tensor_cube(D, n)
        } else {
            cube(D, n)
        };
        let space = SpaceBuilder::new(&mesh)
            .degree(degree)
            .dirichlet_boundary()
            .build()
            .unwrap();
        let mut p: FeResidual<f64, _, 1, D> = FeResidual::new(&space, &Sines).unwrap();
        let mut u = space.global_vector();
        let mut snes = oxpetsc_snes::Snes::new(&Comm::serial());
        snes.set_tolerances(1e-14, 1e-12, 1e-14).unwrap();
        let info = snes.solve(&mut p, &mut u).unwrap();
        assert!(info.reason.converged(), "{info:?}");
        let pi = std::f64::consts::PI;
        p.l2_error(&u, |x| vec![x.iter().map(|&xi| (pi * xi).sin()).product()])
            .unwrap()
    }

    #[test]
    fn errors_converge_at_the_expected_rates() {
        for tensor in [false, true] {
            for (degree, rate) in [(1, 2.0), (2, 3.0)] {
                let e = |n| sines_error::<2>(degree, n, tensor);
                let r = (e(8) / e(16)).log2();
                assert!(
                    (r - rate).abs() < 0.15,
                    "2-D degree {degree} {tensor}: rate {r}"
                );
                let e = |n| sines_error::<3>(degree, n, tensor);
                let r = (e(4) / e(8)).log2();
                assert!(
                    (r - rate).abs() < 0.35,
                    "3-D degree {degree} {tensor}: rate {r}"
                );
            }
        }
    }

    /// Stokes flow with mu = 1 and the quadratic velocity and linear pressure of PETSc's SNES
    /// ex62: u = (x^2 + y^2, 2x^2 - 2xy), p = x + y - 1, f = (-3, -3). With `pre`, the
    /// preconditioner matrix has the pressure mass matrix in place of the zero block.
    struct Stokes {
        pre: bool,
    }
    impl FeModel<3, 2> for Stokes {
        fn eval_preconditioner<S: Scalar>(
            &self,
            p: &QuadPoint<S, 3, 2>,
            r: &mut Integrands<S, 3, 2>,
        ) -> bool {
            for c in 0..2 {
                for d in 0..2 {
                    r.f1[c][d] = p.grad[c][d] + p.grad[d][c];
                }
            }
            r.f0[2] = p.u[2];
            self.pre
        }
        fn eval<S: Scalar>(&self, p: &QuadPoint<S, 3, 2>, r: &mut Integrands<S, 3, 2>) {
            for c in 0..2 {
                r.f0[c] = S::from_f64(3.0);
                for d in 0..2 {
                    r.f1[c][d] = p.grad[c][d] + p.grad[d][c];
                }
                r.f1[c][c] -= p.u[2];
            }
            r.f0[2] = -(p.grad[0][0] + p.grad[1][1]);
        }
        fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; 2]) -> [S; 3] {
            let (a, b) = (x[0], x[1]);
            let two = S::from_f64(2.0);
            [a * a + b * b, two * a * a - two * a * b, S::zero()]
        }
    }

    /// The L2 error of P2-P1 or Q2-Q1 elements on quadratic Stokes flow, `n` intervals a side,
    /// solved with the options `opts`.
    fn stokes_error(n: usize, tensor: bool, pre: bool, opts: &str) -> f64 {
        let mesh = if tensor {
            tensor_cube(2, n)
        } else {
            cube(2, n)
        };
        let space = SpaceBuilder::new(&mesh)
            .field("velocity", 2, 2)
            .field("pressure", 1, 1)
            .dirichlet_boundary_components(&[0, 1])
            .build()
            .unwrap();
        let f = space.fields();
        assert_eq!(f[0].values.end, f[1].values.start);
        assert_eq!(f[1].values.end, space.layout().local_size());
        let model = Stokes { pre };
        let mut p: FeResidual<f64, _, 3, 2> = FeResidual::new(&space, &model).unwrap();
        p.set_constant_null_space("pressure").unwrap();
        let mut u = space.global_vector();
        let options = oxpetsc_core::Options::new();
        options.parse_str(opts);
        let mut snes = oxpetsc_snes::Snes::new(&Comm::serial());
        snes.set_from_options(&options).unwrap();
        snes.set_tolerances(1e-12, 1e-12, 1e-14).unwrap();
        let info = snes.solve(&mut p, &mut u).unwrap();
        assert!(info.reason.converged(), "{info:?}");
        // The pressure is determined up to a constant: its values at the vertices sum to
        // zero, so shift the exact one to match.
        let nodal = p.nodal_values(&u).unwrap();
        let nv = mesh.num_vertices();
        let shift = (0..nv)
            .map(|v| {
                let x = space.node_position(v);
                nodal[v * 3 + 2] - (x[0] + x[1] - 1.0)
            })
            .sum::<f64>()
            / nv as f64;
        let exact = |x: &[f64]| {
            let (a, b) = (x[0], x[1]);
            vec![
                a * a + b * b,
                2.0 * a * a - 2.0 * a * b,
                a + b - 1.0 + shift,
            ]
        };
        p.l2_error(&u, exact).unwrap()
    }

    #[test]
    fn taylor_hood_elements_are_exact_on_quadratic_stokes_flow() {
        // Q2 holds quadratics on bilinear cells too.
        let none = "-ksp_type gmres -ksp_gmres_restart 400 -pc_type none -ksp_rtol 1e-13";
        // ex62's schur and block triangular tests, with GMRES and ILU in place of LU (which
        // needs faer); the pressure mass matrix preconditions the Schur complement.
        let schur = "-ksp_type fgmres -ksp_rtol 1e-13 -ksp_error_if_not_converged -pc_use_amat \
                     -pc_type fieldsplit -pc_fieldsplit_type schur -pc_fieldsplit_off_diag_use_amat \
                     -fieldsplit_velocity_ksp_rtol 1e-12 -fieldsplit_velocity_pc_type ilu \
                     -fieldsplit_pressure_ksp_rtol 1e-12 -fieldsplit_pressure_pc_type jacobi";
        let triangular = "-ksp_type fgmres -ksp_gmres_restart 100 -ksp_rtol 1e-13 \
                          -pc_type fieldsplit -fieldsplit_velocity_pc_type ilu \
                          -fieldsplit_pressure_pc_type jacobi";
        for tensor in [false, true] {
            for (pre, opts) in [(false, none), (true, schur), (false, triangular)] {
                let e = stokes_error(4, tensor, pre, opts);
                assert!(e < 1e-9, "{tensor} {opts}: {e}");
            }
        }
    }
}
