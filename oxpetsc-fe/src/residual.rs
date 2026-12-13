//! A finite element model on a space, bound to the nonlinear solver.

use crate::space::Facet;
use crate::{FacetPoint, FeModel, Integrands, QuadPoint, Space};
use oxpetsc_core::{Dual, LocalIndex, RealScalar, Result, Scalar, bail, ensure, log_event};
use oxpetsc_mat::{CsrMat, MatBuilder};
use oxpetsc_snes::NonlinearProblem;
use oxpetsc_vec::{Layout, Vector};
use std::cell::RefCell;
use std::sync::Arc;

/// The most nodes of a cell: a P2 tetrahedron.
const MAX_NODES: usize = 10;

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
    // The off-diagonal column of each ghost value, or -1.
    ghost_cols: Vec<LocalIndex>,
    // Free values on this process, ghosts included, for u and a direction.
    local: RefCell<(Vec<T>, Vec<T>)>,
}

/// A quadrature point of a cell or facet: basis values, physical basis gradients, weight times
/// measure, and position.
struct Point<'t, const D: usize> {
    phi: &'t [f64],
    g: [[f64; D]; MAX_NODES],
    w: f64,
    x: [f64; D],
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
        Ok(FeResidual {
            space,
            model,
            bc,
            matrix: None,
            ghost_cols: Vec::new(),
            local: RefCell::default(),
        })
    }

    /// The space.
    pub fn space(&self) -> &'a Space<'a> {
        self.space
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
        Ok(self
            .space
            .slots
            .iter()
            .map(|&s| self.value(&local, s))
            .collect())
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
        let s = self.space;
        let mut u_local = Vec::new();
        s.ghosted(u.cpu()?, &mut u_local)?;
        let u = &u_local;
        let (tab, quad) = (&s.tab, s.quadrature());
        let nn = tab.nodes;
        let mut sum = 0.0;
        for c in 0..s.mesh().num_owned_cells() {
            let det = s.geometry[c * s.cell_stride()];
            let nodes = s.cell_nodes(c);
            for q in 0..quad.len() {
                let x = self.position(c, quad.barycentric(q));
                let want = exact(&x);
                for (k, want) in want.iter().enumerate().take(C) {
                    let mut uh = 0.0;
                    for (i, &n) in nodes.iter().enumerate() {
                        let v = self.value(u, s.slots[n as usize * C + k]).to_f64();
                        uh += tab.values[q * nn + i] * v;
                    }
                    sum += quad.weights()[q] * det * (uh - want) * (uh - want);
                }
            }
        }
        let total = s
            .layout()
            .comm()
            .all_reduce(sum, oxpetsc_core::ReduceOp::Sum)?;
        Ok(total.sqrt())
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

    /// The position in cell `c` with barycentric coordinates `l`.
    fn position(&self, c: usize, l: &[f64]) -> [f64; D] {
        let mesh = self.space.mesh();
        let v = mesh.cell(c);
        std::array::from_fn(|d| (0..=D).map(|i| l[i] * mesh.vertex(v[i] as usize)[d]).sum())
    }

    /// The physical gradients in cell `c` of basis functions with reference gradients `gref`.
    #[inline(always)]
    fn gradients(&self, c: usize, gref: &[f64]) -> [[f64; D]; MAX_NODES] {
        let s = self.space;
        let jit = &s.geometry[c * s.cell_stride() + 1..][..D * D];
        let mut g = [[0.0; D]; MAX_NODES];
        for (n, gn) in g.iter_mut().enumerate().take(s.tab.nodes) {
            for (d, gnd) in gn.iter_mut().enumerate() {
                *gnd = (0..D).map(|k| jit[d * D + k] * gref[n * D + k]).sum();
            }
        }
        g
    }

    /// Point `q` of cell `c`.
    #[inline(always)]
    fn cell_point(&self, c: usize, q: usize) -> Point<'a, D> {
        let s = self.space;
        let (tab, quad, nn) = (&s.tab, s.quadrature(), s.tab.nodes);
        Point {
            phi: &tab.values[q * nn..][..nn],
            g: self.gradients(c, &tab.grads[q * nn * D..][..nn * D]),
            w: quad.weights()[q] * s.geometry[c * s.cell_stride()],
            x: self.position(c, quad.barycentric(q)),
        }
    }

    /// Point `q` of facet `f` of cell `c`.
    #[inline(always)]
    fn facet_point(&self, c: usize, f: &Facet, q: usize) -> Point<'a, D> {
        let s = self.space;
        let (tab, nn) = (&s.facet_tabs[f.skip], s.tab.nodes);
        let lf = s.facet_quad.barycentric(q);
        let l: [f64; 4] = std::array::from_fn(|i| match i.cmp(&f.skip) {
            std::cmp::Ordering::Less => lf[i],
            std::cmp::Ordering::Equal => 0.0,
            std::cmp::Ordering::Greater => lf.get(i - 1).copied().unwrap_or(0.0),
        });
        Point {
            phi: &tab.values[q * nn..][..nn],
            g: self.gradients(c, &tab.grads[q * nn * D..][..nn * D]),
            w: s.facet_quad.weights()[q] * f.scale,
            x: self.position(c, &l),
        }
    }

    /// The solution and its gradient at `p` from the cell values `ue`.
    #[inline(always)]
    fn interpolate<S: Scalar>(p: &Point<'_, D>, ue: &[S]) -> ([S; C], [[S; D]; C]) {
        let (mut u, mut grad) = ([S::zero(); C], [[S::zero(); D]; C]);
        for (n, &phi) in p.phi.iter().enumerate() {
            for k in 0..C {
                let v = ue[n * C + k];
                u[k] += S::from_f64(phi) * v;
                for (gk, &gd) in grad[k].iter_mut().zip(&p.g[n]) {
                    *gk += S::from_f64(gd) * v;
                }
            }
        }
        (u, grad)
    }

    /// Adds the integrands `eval` gives at `p` against the test functions to `re`.
    #[inline(always)]
    fn residual_at<S: Scalar>(
        p: &Point<'_, D>,
        ue: &[S],
        re: &mut [S],
        eval: impl FnOnce(&QuadPoint<S, C, D>, &mut Integrands<S, C, D>),
    ) {
        let (u, grad) = Self::interpolate(p, ue);
        let qp = QuadPoint {
            u,
            grad,
            x: p.x.map(S::from_f64),
        };
        let mut r = Integrands::new();
        eval(&qp, &mut r);
        for (n, &phi) in p.phi.iter().enumerate() {
            for k in 0..C {
                let mut t = S::from_f64(p.w * phi) * r.f0[k];
                for (&gd, &f) in p.g[n].iter().zip(&r.f1[k]) {
                    t += S::from_f64(p.w * gd) * f;
                }
                re[n * C + k] += t;
            }
        }
    }

    /// Adds the residual of cell `c` and its natural facets with values `ue` (node by node) to
    /// `re`.
    #[inline(always)]
    fn cell_residual<S: Scalar>(&self, c: usize, ue: &[S], re: &mut [S]) {
        let s = self.space;
        for q in 0..s.quadrature().len() {
            let p = self.cell_point(c, q);
            Self::residual_at(&p, ue, re, |qp, r| self.model.eval(qp, r));
        }
        for f in &s.facets[s.facet_ptr[c]..s.facet_ptr[c + 1]] {
            let (group, n) = (&s.natural_names()[f.group], f.normal);
            for q in 0..s.facet_quad.len() {
                let p = self.facet_point(c, f, q);
                Self::residual_at(&p, ue, re, |qp, r| {
                    let fp = facet_point(qp, &n);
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
        for c in 0..s.mesh().num_cells() {
            let nodes = s.cell_nodes(c);
            for (i, &n) in nodes.iter().enumerate() {
                for k in 0..C {
                    let slot = s.slots[n as usize * C + k];
                    ue[i * C + k] = if slot >= 0 {
                        value(slot as usize)
                    } else {
                        bc(self.bc[(-1 - slot) as usize])
                    };
                }
            }
            re.fill(S::zero());
            self.cell_residual(c, &ue, &mut re);
            for (i, &n) in nodes.iter().enumerate() {
                for k in 0..C {
                    let slot = s.slots[n as usize * C + k];
                    if owned.contains(&slot) {
                        out(slot as usize, re[i * C + k]);
                    }
                }
            }
        }
    }

    /// Adds the cell matrix of the integrands `eval` gives at `p`, at values `ue`, to `ke`, with
    /// derivatives in `L` dual lanes.
    #[inline(always)]
    fn jacobian_at<const L: usize>(
        p: &Point<'_, D>,
        ue: &[T],
        ke: &mut [T],
        eval: impl FnOnce(&QuadPoint<Dual<T, L>, C, D>, &mut Integrands<Dual<T, L>, C, D>),
    ) {
        let (u, grad) = Self::interpolate(p, ue);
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
    fn cell_jacobian<const L: usize>(&self, c: usize, ue: &[T], ke: &mut [T]) {
        let s = self.space;
        for q in 0..s.quadrature().len() {
            let p = self.cell_point(c, q);
            Self::jacobian_at::<L>(&p, ue, ke, |qp, r| self.model.eval(qp, r));
        }
        for f in &s.facets[s.facet_ptr[c]..s.facet_ptr[c + 1]] {
            let (group, n) = (&s.natural_names()[f.group], f.normal);
            for q in 0..s.facet_quad.len() {
                let p = self.facet_point(c, f, q);
                Self::jacobian_at::<L>(&p, ue, ke, |qp, r| {
                    let fp = facet_point(qp, &n);
                    self.model.boundary(group, &fp, r)
                });
            }
        }
    }

    /// Fills `j`, the problem's matrix, with the Jacobian at `u`.
    fn fill_jacobian(&self, u: &Vector<T>, j: &mut CsrMat<T>) -> Result<()> {
        let mut local = self.local.borrow_mut();
        self.space.ghosted(u.cpu()?, &mut local.0)?;
        let u = &local.0;
        match (C * (1 + D)).next_multiple_of(4) {
            4 => self.assemble_jacobian::<4>(u, j),
            8 => self.assemble_jacobian::<8>(u, j),
            12 => self.assemble_jacobian::<12>(u, j),
            16 => self.assemble_jacobian::<16>(u, j),
            n => bail!(
                Unsupported,
                "AD Jacobians with {n} inputs per quadrature point, above 16"
            ),
        }
    }

    fn assemble_jacobian<const L: usize>(&self, u: &[T], j: &mut CsrMat<T>) -> Result<()> {
        let s = self.space;
        let nn = s.tab.nodes;
        let n = nn * C;
        let owned = s.owned_free as i64;
        let (diag, offd) = j.blocks_mut();
        let (drowptr, dcols, dvalues) = diag.pattern_values_mut();
        let (orowptr, ocols, ovalues) = offd.pattern_values_mut();
        dvalues.fill(T::zero());
        ovalues.fill(T::zero());
        let mut ue = vec![T::zero(); n];
        let mut ke = vec![T::zero(); n * n];
        // Owned rows, and columns: diagonal block >= 0, off-diagonal block -2 - k, none -1.
        let (mut rows, mut cols) = (vec![-1_i64; n], vec![-1_i64; n]);
        for c in 0..s.mesh().num_cells() {
            for (i, &node) in s.cell_nodes(c).iter().enumerate() {
                for k in 0..C {
                    let slot = s.slots[node as usize * C + k];
                    ue[i * C + k] = self.value(u, slot);
                    rows[i * C + k] = if (0..owned).contains(&slot) { slot } else { -1 };
                    cols[i * C + k] = match slot {
                        _ if slot < 0 => -1,
                        _ if slot < owned => slot,
                        _ => -2 - self.ghost_cols[(slot - owned) as usize] as i64,
                    };
                }
            }
            if rows.iter().all(|&r| r < 0) {
                continue;
            }
            ke.fill(T::zero());
            self.cell_jacobian::<L>(c, &ue, &mut ke);
            for (a, &row) in rows.iter().enumerate() {
                if row < 0 {
                    continue;
                }
                let r = row as usize;
                for (b, &col) in cols.iter().enumerate() {
                    let (rowptr, cols, values, col) = match col {
                        -1 => continue,
                        0.. => (drowptr, dcols, &mut *dvalues, col),
                        _ => (orowptr, ocols, &mut *ovalues, -2 - col),
                    };
                    let row_cols = &cols[rowptr[r]..rowptr[r + 1]];
                    let Ok(k) = row_cols.binary_search(&(col as LocalIndex)) else {
                        bail!(Incompatible, "the matrix does not have the space's pattern")
                    };
                    values[rowptr[r] + k] += ke[a * n + b];
                }
            }
        }
        Ok(())
    }
}

/// The facet point with normal `n` at the quadrature point `p`.
#[inline(always)]
fn facet_point<S: Scalar, const C: usize, const D: usize>(
    p: &QuadPoint<S, C, D>,
    n: &[f64; 3],
) -> FacetPoint<S, C, D> {
    FacetPoint {
        u: p.u,
        grad: p.grad,
        x: p.x,
        n: std::array::from_fn(|d| S::from_f64(n[d])),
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
            let s = self.space;
            let (start, owned) = (s.layout().start(), s.owned_free as i64);
            let global = |slot: i64| {
                if slot < owned {
                    start + slot
                } else {
                    s.ghosts()[(slot - owned) as usize]
                }
            };
            let mut b = MatBuilder::square(s.layout());
            let (mut rows, mut cols) = (Vec::new(), Vec::new());
            for c in 0..s.mesh().num_cells() {
                rows.clear();
                cols.clear();
                for &n in s.cell_nodes(c) {
                    for &slot in &s.slots[n as usize * C..(n as usize + 1) * C] {
                        if slot >= 0 {
                            cols.push(global(slot));
                            if slot < owned {
                                rows.push(global(slot));
                            }
                        }
                    }
                }
                for &i in &rows {
                    for &j in &cols {
                        b.insert(i, j, T::zero())?;
                    }
                }
            }
            let matrix = b.assemble()?;
            self.ghost_cols = s
                .ghosts()
                .iter()
                .map(|g| {
                    matrix
                        .garray()
                        .binary_search(g)
                        .map_or(-1, |k| k as LocalIndex)
                })
                .collect();
            self.matrix = Some(matrix);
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
        let result = self.fill_jacobian(u, &mut j);
        self.matrix = Some(j);
        result
    }

    fn coloring(&self) -> Option<Vec<u32>> {
        let m = self.matrix.as_ref()?;
        let (diag, offd) = (m.diag_block(), m.offd_block());
        let (rowptr, cols) = (diag.rowptr(), diag.col_indices());
        let (orowptr, ocols) = (offd.rowptr(), offd.col_indices());
        let n = diag.ncols();
        // Columns with off-process entries in their (symmetric) rows are boundary columns. They
        // also share rows of other processes when their rows share an off-process column.
        let boundary: Vec<bool> = (0..n).map(|j| orowptr[j + 1] > orowptr[j]).collect();
        let mut by_ghost = vec![Vec::new(); offd.ncols()];
        for j in 0..n {
            for &o in &ocols[orowptr[j]..orowptr[j + 1]] {
                by_ghost[o as usize].push(j);
            }
        }
        // Greedy distance-2 coloring within each class.
        let mut colors = vec![u32::MAX; n];
        let mut seen: Vec<usize> = Vec::new();
        for j in 0..n {
            let mut mark = |k: usize| {
                let ck = colors[k];
                if ck != u32::MAX && boundary[k] == boundary[j] {
                    if seen.len() <= ck as usize {
                        seen.resize(ck as usize + 1, usize::MAX);
                    }
                    seen[ck as usize] = j;
                }
            };
            for &i in &cols[rowptr[j]..rowptr[j + 1]] {
                for &k in &cols[rowptr[i as usize]..rowptr[i as usize + 1]] {
                    mark(k as usize);
                }
            }
            for &o in &ocols[orowptr[j]..orowptr[j + 1]] {
                for &k in &by_ghost[o as usize] {
                    mark(k);
                }
            }
            colors[j] = seen.iter().position(|&s| s != j).unwrap_or(seen.len()) as u32;
        }
        // Interior colors are shared; boundary colors are offset by them and differ by process.
        let comm = m.comm();
        let interior = (0..n)
            .filter(|&j| !boundary[j])
            .map(|j| colors[j] + 1)
            .max()
            .unwrap_or(0);
        let interior = comm
            .all_reduce(interior, oxpetsc_core::ReduceOp::Max)
            .ok()?;
        let (rank, size) = (comm.rank() as u32, comm.size() as u32);
        for j in (0..n).filter(|&j| boundary[j]) {
            colors[j] = interior + colors[j] * size + rank;
        }
        Some(colors)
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
    use crate::SpaceBuilder;
    use oxpetsc_core::{Comm, ErrorKind};
    use oxpetsc_dm::{CellType, Mesh};

    /// The unit square (2-D) or cube (3-D) with `n` intervals per side, cut into simplices.
    fn cube(dim: usize, n: usize) -> Mesh {
        let m = n + 1;
        let mut coords = Vec::new();
        let ks = if dim == 3 { m } else { 1 };
        for k in 0..ks {
            for j in 0..m {
                for i in 0..m {
                    coords.extend([i as f64 / n as f64, j as f64 / n as f64]);
                    if dim == 3 {
                        coords.push(k as f64 / n as f64);
                    }
                }
            }
        }
        let id = |i: usize, j: usize, k: usize| (i + m * (j + m * k)) as LocalIndex;
        let mut cells = Vec::new();
        let kc = if dim == 3 { n } else { 1 };
        for k in 0..kc {
            for j in 0..n {
                for i in 0..n {
                    if dim == 2 {
                        cells.extend([id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0)]);
                        cells.extend([id(i, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0)]);
                    } else {
                        // Kuhn's six tetrahedra: paths from corner 0 to corner 7 along the axes.
                        for perm in [
                            [0, 1, 2],
                            [0, 2, 1],
                            [1, 0, 2],
                            [1, 2, 0],
                            [2, 0, 1],
                            [2, 1, 0],
                        ] {
                            let mut p = [i, j, k];
                            cells.push(id(p[0], p[1], p[2]));
                            for &a in &perm {
                                p[a] += 1;
                                cells.push(id(p[0], p[1], p[2]));
                            }
                        }
                    }
                }
            }
        }
        // The sides x = 0 and x = 1 as groups "left" and "right".
        let mut groups = Vec::new();
        for (name, side) in [("left", 0.0), ("right", 1.0)] {
            let mut members = Vec::new();
            for cell in cells.chunks_exact(dim + 1) {
                for skip in 0..=dim {
                    let f: Vec<LocalIndex> =
                        (0..=dim).filter(|&i| i != skip).map(|i| cell[i]).collect();
                    if f.iter().all(|&v| coords[v as usize * dim] == side) {
                        members.extend(f);
                    }
                }
            }
            groups.push(oxpetsc_dm::Group::new(
                Some(name.into()),
                1,
                dim - 1,
                members,
            ));
        }
        let ct = CellType::simplex(dim).unwrap();
        Mesh::from_arrays(&Comm::serial(), ct, cells, coords, groups).unwrap()
    }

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

    fn check_derivatives<const C: usize, const D: usize>(degree: usize) {
        let mesh = cube(D, 3);
        // The last component fixed on the left, and boundary terms on both sides.
        let space = SpaceBuilder::new(&mesh)
            .degree(degree)
            .components(C)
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
            check_derivatives::<1, 2>(degree);
            check_derivatives::<2, 2>(degree);
            check_derivatives::<1, 3>(degree);
            check_derivatives::<3, 3>(degree);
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
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../oxpetsc-dm/meshes/box.msh");
        let mesh = Mesh::read_gmsh(&Comm::serial(), file).unwrap();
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
        for degree in [1, 2] {
            let space = SpaceBuilder::new(&mesh)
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
            assert!(p.l2_error(&u, exact).unwrap() < 1e-11, "P{degree}");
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

    fn sines_error<const D: usize>(degree: usize, n: usize) -> f64 {
        let mesh = cube(D, n);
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
        for (degree, rate) in [(1, 2.0), (2, 3.0)] {
            let (e1, e2) = (sines_error::<2>(degree, 8), sines_error::<2>(degree, 16));
            let r = (e1 / e2).log2();
            assert!((r - rate).abs() < 0.15, "2-D P{degree}: rate {r}");
            let (e1, e2) = (sines_error::<3>(degree, 4), sines_error::<3>(degree, 8));
            let r = (e1 / e2).log2();
            assert!((r - rate).abs() < 0.35, "3-D P{degree}: rate {r}");
        }
    }
}
