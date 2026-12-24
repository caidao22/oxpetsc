//! A finite volume model on a mesh, bound to the time stepper.

use crate::geometry::{Geometry, Side};
use crate::{FvModel, Limiter, Reconstruction};
use oxpetsc_core::{
    Dual, GlobalIndex, LocalIndex, Options, RealScalar, ReduceOp, Result, bail, ensure, log_event,
};
use oxpetsc_dm::Mesh;
use oxpetsc_mat::{CsrMat, MatBuilder, Transposer};
use oxpetsc_snes::{NonlinearProblem, Snes, SnesInfo};
use oxpetsc_ts::{Fun, Params, Part, Stage, Tangent, TimeProblem};
use oxpetsc_vec::{Layout, Sf, Vector};
use std::sync::Arc;

/// `u' = F(t, u, p)`, the cell averages of an [`FvModel`] on a [`Mesh`], bound to
/// [`Ts`](oxpetsc_ts::Ts) (design decision 22), as PETSc's `DMPlexTSComputeRHSFunctionFVM`.
///
/// The global vector holds `C` values per owned cell. `F` sums the model's fluxes through each
/// cell's faces, divided by its volume; the processes on both sides of a face compute its flux.
/// Implicit stages and adjoints use the Jacobian of `F` from dual numbers, one cell's
/// components at a time. All of `F` is the stiff part.
///
/// The mesh needs two rings of ghost cells across faces ([`Mesh::distribute_faces`]) for
/// least-squares reconstruction, one for first order.
pub struct FvOde<'a, T: RealScalar, M, const C: usize, const D: usize> {
    mesh: &'a Mesh,
    model: &'a M,
    params: &'a [f64],
    names: Vec<String>,
    geo: Geometry<D>,
    layout: Arc<Layout>,
    sf: Sf,
    recon: Reconstruction,
    limiter: Limiter,
    // Least-squares weights per cell: the neighbors across interior faces, and the gradient's
    // weights of their differences.
    lsq_ptr: Vec<usize>,
    lsq: Vec<(usize, [f64; D])>,
    // Whether the cells whose gradients owned cells use have all their neighbors here.
    ringed: bool,
    flux_faces: Vec<usize>,
    grad_cells: Vec<usize>,
    jac: Option<CsrMat<T>>,
    garray: Vec<GlobalIndex>,
    // Per owned cell, the cells its residual depends on.
    dep_ptr: Vec<usize>,
    deps: Vec<usize>,
    transposer: Option<Transposer<T>>,
}

/// The time derivative `shift (x - z)` of a stage, in the order PETSc forms it.
fn stage_rate<S: RealScalar>(shift: f64, x: &[S], z: &[S]) -> Vec<S> {
    let (a, b) = (S::from_f64(-shift), S::from_f64(shift));
    x.iter().zip(z).map(|(&x, &z)| a * z + b * x).collect()
}

/// Dual values `v + eps dv`.
fn duals<T: RealScalar>(v: &[T], dv: Option<&[T]>) -> Vec<Dual<T, 1>> {
    match dv {
        Some(dv) => v.iter().zip(dv).map(|(&v, &d)| Dual::new(v, [d])).collect(),
        None => v.iter().map(|&v| Dual::constant(v)).collect(),
    }
}

/// The derivative parts of dual values.
fn tangents<T: RealScalar>(v: &[Dual<T, 1>]) -> impl Iterator<Item = T> + '_ {
    v.iter().map(|d| d.derivatives()[0])
}

/// Least-squares weights: row `j` of the pseudo-inverse of the matrix whose rows are `dx`, from
/// an eigen-decomposition of its normal matrix, so that rank-deficient stencils give the
/// smallest gradient.
#[allow(clippy::needless_range_loop)] // Jacobi rotations index rows and columns
fn pseudo_inverse<const D: usize>(dx: &[[f64; D]]) -> Vec<[f64; D]> {
    let mut a = [[0.0; D]; D];
    for v in dx {
        for i in 0..D {
            for j in 0..D {
                a[i][j] += v[i] * v[j];
            }
        }
    }
    // Cyclic Jacobi rotations: a = q diag(l) q^T.
    let mut q = [[0.0; D]; D];
    for (i, row) in q.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..50 {
        let off: f64 = (0..D)
            .flat_map(|i| (0..D).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        if off <= 1e-30 * (0..D).map(|i| a[i][i] * a[i][i]).sum::<f64>() {
            break;
        }
        for p in 0..D {
            for r in p + 1..D {
                if a[p][r] == 0.0 {
                    continue;
                }
                let theta = (a[r][r] - a[p][p]) / (2.0 * a[p][r]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..D {
                    let (akp, akr) = (a[k][p], a[k][r]);
                    a[k][p] = c * akp - s * akr;
                    a[k][r] = s * akp + c * akr;
                }
                for k in 0..D {
                    let (apk, ark) = (a[p][k], a[r][k]);
                    a[p][k] = c * apk - s * ark;
                    a[r][k] = s * apk + c * ark;
                }
                for row in q.iter_mut() {
                    let (qp, qr) = (row[p], row[r]);
                    row[p] = c * qp - s * qr;
                    row[r] = s * qp + c * qr;
                }
            }
        }
    }
    let big = (0..D).map(|i| a[i][i].abs()).fold(0.0, f64::max);
    let inv: [f64; D] = std::array::from_fn(|i| {
        if a[i][i] > 1e-12 * big {
            1.0 / a[i][i]
        } else {
            0.0
        }
    });
    dx.iter()
        .map(|v| {
            // (q diag(inv) q^T) v
            let w: [f64; D] =
                std::array::from_fn(|k| inv[k] * (0..D).map(|i| q[i][k] * v[i]).sum::<f64>());
            std::array::from_fn(|i| (0..D).map(|k| q[i][k] * w[k]).sum())
        })
        .collect()
}

impl<'a, T: RealScalar, M: FvModel<C, D>, const C: usize, const D: usize> FvOde<'a, T, M, C, D> {
    /// Binds `model` with the parameters `params` to `mesh`, with the boundary groups named in
    /// `boundary`: their faces take the model's [`FvModel::boundary`] states. Least squares with
    /// the `sin` limiter, as PETSc's ex11.
    ///
    /// Collective.
    ///
    /// # Errors
    ///
    /// - `ArgWrong` if `D` is not the mesh's dimension, if a name is no group's, or if an owned
    ///   cell has a boundary face in no group listed.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn new(mesh: &'a Mesh, model: &'a M, params: &'a [f64], boundary: &[&str]) -> Result<Self> {
        let geo = Geometry::<D>::new(mesh, boundary)?;
        let comm = mesh.comm();
        let (ncells, owned) = (geo.num_cells(), geo.num_owned_cells());
        let layout = Layout::from_local(comm, owned * C)?;
        let sf = Sf::from_global_indices(mesh.cell_layout(), mesh.ghost_cells())?;
        let (mut lsq_ptr, mut lsq) = (vec![0], Vec::new());
        for c in 0..ncells {
            let cc = geo.centroid(c);
            let nb: Vec<usize> = geo.neighbors(c).collect();
            let dx: Vec<[f64; D]> = nb
                .iter()
                .map(|&o| std::array::from_fn(|d| geo.centroid(o)[d] - cc[d]))
                .collect();
            lsq.extend(nb.into_iter().zip(pseudo_inverse(&dx)));
            lsq_ptr.push(lsq.len());
        }
        let mut need = vec![false; ncells];
        for c in 0..owned {
            need[c] = true;
            for o in geo.neighbors(c) {
                need[o] = true;
            }
        }
        let grad_cells: Vec<usize> = (0..ncells).filter(|&c| need[c]).collect();
        let open = grad_cells
            .iter()
            .flat_map(|&c| geo.cell_faces(c).iter().map(move |&f| (f, c)))
            .filter(|&(f, c)| geo.across(f, c) == Side::Open)
            .count();
        let ringed = comm.all_reduce(open as f64, ReduceOp::Sum)? == 0.0;
        let flux_faces: Vec<usize> = (0..geo.faces().len())
            .filter(|&f| {
                let face = &geo.faces()[f];
                face.left < owned || matches!(face.right, Side::Cell(r) if r < owned)
            })
            .collect();
        let mut ode = FvOde {
            mesh,
            model,
            params,
            names: boundary.iter().map(|s| s.to_string()).collect(),
            geo,
            layout,
            sf,
            recon: Reconstruction::LeastSquares,
            limiter: Limiter::Sin,
            lsq_ptr,
            lsq,
            ringed,
            flux_faces,
            grad_cells,
            jac: None,
            garray: Vec::new(),
            dep_ptr: Vec::new(),
            deps: Vec::new(),
            transposer: None,
        };
        ode.set_reconstruction(Reconstruction::LeastSquares)?;
        Ok(ode)
    }

    /// Sets how face states come from cell averages.
    ///
    /// # Errors
    ///
    /// - `ArgWrong` for least squares on a mesh with fewer than two rings of ghost cells.
    pub fn set_reconstruction(&mut self, recon: Reconstruction) -> Result<&mut Self> {
        ensure!(
            recon == Reconstruction::Upwind || self.ringed,
            ArgWrong,
            "least squares needs two rings of ghost cells: distribute with Mesh::distribute_faces(2)"
        );
        if recon != self.recon || self.dep_ptr.is_empty() {
            self.recon = recon;
            self.dependencies();
            self.jac = None;
            self.transposer = None;
        }
        Ok(self)
    }

    /// Sets the slope limiter of least-squares reconstruction.
    pub fn set_limiter(&mut self, limiter: Limiter) -> &mut Self {
        self.limiter = limiter;
        self
    }

    /// Reads the options listed in the [crate documentation](crate#options).
    ///
    /// # Errors
    ///
    /// - `Options` if an option has an invalid value.
    /// - Errors of [`FvOde::set_reconstruction`].
    pub fn set_from_options(&mut self, options: &Options) -> Result<()> {
        options.section("Finite volumes (FV)");
        let recon = options.read("fv_type", self.recon, "reconstruction")?;
        let limiter = options.read("fv_limiter", self.limiter, "slope limiter")?;
        self.set_reconstruction(recon)?;
        self.set_limiter(limiter);
        Ok(())
    }

    /// The mesh.
    pub fn mesh(&self) -> &'a Mesh {
        self.mesh
    }

    /// The model.
    pub fn model(&self) -> &'a M {
        self.model
    }

    /// The cell and face geometry.
    pub fn geometry(&self) -> &Geometry<D> {
        &self.geo
    }

    /// The values `f(x)` at the centroids of the owned cells, PETSc's `DMProjectFunction` for
    /// piecewise constants on cells whose centroids are their reference centres.
    ///
    /// # Errors
    ///
    /// Errors of accessing the vector's values.
    pub fn cell_values(&self, f: impl Fn(&[f64; D]) -> [f64; C]) -> Result<Vector<T>> {
        let mut u = Vector::<T>::new(&self.layout);
        let x = u.cpu_mut()?;
        for c in 0..self.geo.num_owned_cells() {
            for (k, v) in f(self.geo.centroid(c)).into_iter().enumerate() {
                x[c * C + k] = T::from_f64(v);
            }
        }
        Ok(u)
    }

    /// The cells each owned cell's residual depends on.
    fn dependencies(&mut self) {
        let owned = self.geo.num_owned_cells();
        let geo = &self.geo;
        let (mut ptr, mut deps) = (vec![0], Vec::new());
        for c in 0..owned {
            let mut d = vec![c];
            for o in geo.neighbors(c) {
                d.push(o);
                if self.recon == Reconstruction::LeastSquares {
                    d.extend(geo.neighbors(o));
                }
            }
            d.sort_unstable();
            d.dedup();
            deps.extend(d);
            ptr.push(deps.len());
        }
        self.dep_ptr = ptr;
        self.deps = deps;
    }

    /// The values on every cell here, ghosts included.
    fn ghost(&self, u: &Vector<T>) -> Result<Vec<T>> {
        ensure!(
            u.layout().same(&self.layout),
            Incompatible,
            "a vector does not have the problem's layout"
        );
        self.ghost_slice(u.cpu()?)
    }

    fn ghost_slice(&self, u: &[T]) -> Result<Vec<T>> {
        let n = u.len();
        let mut local = vec![T::zero(); self.geo.num_cells() * C];
        local[..n].copy_from_slice(u);
        self.sf.bcast_blocks(u, &mut local[n..], C)?;
        Ok(local)
    }

    /// The limited least-squares gradient of cell `c`, as PETSc's: boundary neighbors are the
    /// reflected centroids with zero values.
    fn gradient<S: RealScalar>(&self, c: usize, x: &impl Fn(usize) -> [S; C]) -> [[S; D]; C] {
        let xc = x(c);
        let mut g = [[S::zero(); D]; C];
        for &(j, w) in &self.lsq[self.lsq_ptr[c]..self.lsq_ptr[c + 1]] {
            let xj = x(j);
            for k in 0..C {
                let dk = xj[k] - xc[k];
                for d in 0..D {
                    g[k][d] += S::from_f64(w[d]) * dk;
                }
            }
        }
        if self.limiter == Limiter::None {
            return g;
        }
        let cc = self.geo.centroid(c);
        // PETSc starts at the largest real: superbee exceeds 1.
        let mut phi = [S::from_f64(f64::MAX); C];
        let half = S::from_f64(0.5);
        for &f in self.geo.cell_faces(c) {
            let (xn, cn) = match self.geo.across(f, c) {
                Side::Cell(o) => (x(o), *self.geo.centroid(o)),
                Side::Boundary(_) => ([S::zero(); C], self.geo.faces()[f].ghost),
                Side::Open => continue,
            };
            let v: [f64; D] = std::array::from_fn(|d| cn[d] - cc[d]);
            for k in 0..C {
                let mut denom = S::zero();
                for d in 0..D {
                    denom += g[k][d] * S::from_f64(v[d]);
                }
                let fact = if denom == S::zero() {
                    S::from_f64(1e30)
                } else {
                    S::one() / denom
                };
                phi[k] = phi[k].min(self.limiter.limit(half * (xn[k] - xc[k]) * fact));
            }
        }
        for (gk, &pk) in g.iter_mut().zip(&phi) {
            for v in gk.iter_mut() {
                *v *= pk;
            }
        }
        g
    }

    /// The state of cell `c` at the point `p`.
    fn state<S: RealScalar>(
        &self,
        c: usize,
        x: &impl Fn(usize) -> [S; C],
        g: &impl Fn(usize) -> Option<[[S; D]; C]>,
        p: &[f64; D],
    ) -> [S; C] {
        let mut u = x(c);
        if let Some(g) = g(c) {
            let cc = self.geo.centroid(c);
            for k in 0..C {
                for d in 0..D {
                    u[k] += g[k][d] * S::from_f64(p[d] - cc[d]);
                }
            }
        }
        u
    }

    /// The flux through face `f`.
    fn face_flux<S: RealScalar>(
        &self,
        t: f64,
        f: usize,
        x: &impl Fn(usize) -> [S; C],
        g: &impl Fn(usize) -> Option<[[S; D]; C]>,
        p: &Params<S>,
    ) -> [S; C] {
        let face = &self.geo.faces()[f];
        let (fc, n) = (&face.centroid, &face.normal);
        let ul = self.state(face.left, x, g, fc);
        let ur = match face.right {
            Side::Cell(r) => self.state(r, x, g, fc),
            Side::Boundary(b) => self.model.boundary(&self.names[b], t, fc, n, &ul, p),
            Side::Open => unreachable!("fluxes are computed on faces of owned cells"),
        };
        self.model.flux(t, fc, n, &ul, &ur, p)
    }

    /// `F` on the owned cells from the values `x` on every cell here.
    fn slope_terms<S: RealScalar>(&self, t: f64, part: Part, x: &[S], p: &Params<S>) -> Vec<S> {
        let _e = log_event!("FVResidual");
        let owned = self.geo.num_owned_cells();
        let mut out = vec![S::zero(); owned * C];
        if part == Part::Nonstiff {
            return out;
        }
        let xa = |i: usize| -> [S; C] { std::array::from_fn(|k| x[i * C + k]) };
        let mut grads = Vec::new();
        if self.recon == Reconstruction::LeastSquares {
            grads = vec![None; self.geo.num_cells()];
            for &c in &self.grad_cells {
                grads[c] = Some(self.gradient(c, &xa));
            }
        }
        let ga = |i: usize| grads.get(i).copied().flatten();
        for &f in &self.flux_faces {
            let fl = self.face_flux(t, f, &xa, &ga, p);
            let face = &self.geo.faces()[f];
            if face.left < owned {
                let v = S::from_f64(self.geo.volume(face.left));
                for k in 0..C {
                    out[face.left * C + k] -= fl[k] / v;
                }
            }
            if let Side::Cell(r) = face.right {
                if r < owned {
                    let v = S::from_f64(self.geo.volume(r));
                    for k in 0..C {
                        out[r * C + k] += fl[k] / v;
                    }
                }
            }
        }
        out
    }

    /// `F` at owned cell `c` from the cell values `x(i)`.
    fn cell_terms<S: RealScalar>(
        &self,
        t: f64,
        c: usize,
        x: &impl Fn(usize) -> [S; C],
        p: &Params<S>,
    ) -> [S; C] {
        let mut grads: Vec<(usize, [[S; D]; C])> = Vec::new();
        if self.recon == Reconstruction::LeastSquares {
            grads.push((c, self.gradient(c, x)));
            for &f in self.geo.cell_faces(c) {
                if let Side::Cell(o) = self.geo.across(f, c) {
                    grads.push((o, self.gradient(o, x)));
                }
            }
        }
        let ga = |i: usize| grads.iter().find(|e| e.0 == i).map(|e| e.1);
        let mut out = [S::zero(); C];
        let v = S::from_f64(self.geo.volume(c));
        for &f in self.geo.cell_faces(c) {
            let fl = self.face_flux(t, f, x, &ga, p);
            let left = self.geo.faces()[f].left == c;
            for k in 0..C {
                if left {
                    out[k] -= fl[k] / v;
                } else {
                    out[k] += fl[k] / v;
                }
            }
        }
        out
    }

    /// The matrix's pattern: each owned cell's rows couple to the cells it depends on.
    fn create_matrix(&mut self) -> Result<()> {
        if self.jac.is_some() {
            return Ok(());
        }
        let mut b = MatBuilder::square(&self.layout);
        let owned = self.geo.num_owned_cells();
        let cg = |c: usize| self.mesh.global_cell(c) * C as GlobalIndex;
        for c in 0..owned {
            for &j in &self.deps[self.dep_ptr[c]..self.dep_ptr[c + 1]] {
                for a in 0..C {
                    for k in 0..C {
                        b.insert(
                            cg(c) + a as GlobalIndex,
                            cg(j) + k as GlobalIndex,
                            T::zero(),
                        )?;
                    }
                }
            }
        }
        let j = b.assemble()?;
        self.garray = j.garray().to_vec();
        self.jac = Some(j);
        Ok(())
    }

    /// The matrix `shift I - dF/dx` at the values `x` on every cell here.
    fn fill(&mut self, t: f64, part: Part, shift: f64, x: &[T]) -> Result<()> {
        let _e = log_event!("FVJacobianAD");
        self.create_matrix()?;
        let owned = self.geo.num_owned_cells();
        let p = Params::<Dual<T, C>>::new(self.params);
        let mut j = self.jac.take().expect("created");
        {
            let (diag, offd) = j.blocks_mut();
            let (drp, dcols, dvals) = diag.pattern_values_mut();
            let (orp, ocols, ovals) = offd.pattern_values_mut();
            dvals.fill(T::zero());
            ovals.fill(T::zero());
            for c in 0..owned {
                for &jc in &self.deps[self.dep_ptr[c]..self.dep_ptr[c + 1]] {
                    let r = if part == Part::Nonstiff {
                        [Dual::constant(T::zero()); C]
                    } else {
                        let xa = |i: usize| -> [Dual<T, C>; C] {
                            std::array::from_fn(|k| {
                                let v = x[i * C + k];
                                if i == jc {
                                    Dual::variable(v, k)
                                } else {
                                    Dual::constant(v)
                                }
                            })
                        };
                        self.cell_terms(t, c, &xa, &p)
                    };
                    for (a, ra) in r.iter().enumerate() {
                        let row = c * C + a;
                        for k in 0..C {
                            let mut v = -ra.derivatives()[k];
                            if jc == c && a == k {
                                v += T::from_f64(shift);
                            }
                            if jc < owned {
                                let col = (jc * C + k) as LocalIndex;
                                let cols = &dcols[drp[row]..drp[row + 1]];
                                let pos = cols.binary_search(&col).expect("in the pattern");
                                dvals[drp[row] + pos] = v;
                            } else {
                                let g =
                                    self.mesh.global_cell(jc) * C as GlobalIndex + k as GlobalIndex;
                                let col = self.garray.binary_search(&g).expect("in the pattern")
                                    as LocalIndex;
                                let cols = &ocols[orp[row]..orp[row + 1]];
                                let pos = cols.binary_search(&col).expect("in the pattern");
                                ovals[orp[row] + pos] = v;
                            }
                        }
                    }
                }
            }
        }
        self.jac = Some(j);
        Ok(())
    }

    fn transpose(&mut self) -> Result<&CsrMat<T>> {
        let j = self.jac.as_ref().expect("filled");
        if self.transposer.is_none() {
            self.transposer = Some(Transposer::new(j)?);
        }
        self.transposer.as_mut().expect("created").update(j)
    }

    /// For each parameter `k`, `sum_i w_i dF_i/dp_k` over the owned cells, reduced over
    /// processes.
    fn param_sums(&self, t: f64, part: Part, x: &[T], w: &[&[T]]) -> Result<Vec<f64>> {
        let (np, m) = (self.params.len(), w.len());
        let mut sums = vec![0.0; np * m];
        let xd = duals(x, None);
        for k in 0..np {
            let p = Params::with_seed(
                self.params,
                k,
                Dual::variable(T::from_f64(self.params[k]), 0),
            );
            let r = self.slope_terms(t, part, &xd, &p);
            for (c, w) in w.iter().enumerate() {
                let mut acc = T::zero();
                for (&wi, ri) in w.iter().zip(&r) {
                    acc += wi * ri.derivatives()[0];
                }
                sums[k * m + c] = acc.to_f64();
            }
        }
        self.layout
            .comm()
            .all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
        Ok(sums)
    }
}

impl<T: RealScalar, M: FvModel<C, D>, const C: usize, const D: usize> TimeProblem<T>
    for FvOde<'_, T, M, C, D>
{
    fn layout(&self) -> &Arc<Layout> {
        &self.layout
    }

    fn num_params(&self) -> usize {
        self.params.len()
    }

    fn has_algebraic(&mut self, _t: f64, _u: &Vector<T>) -> Result<bool> {
        Ok(false)
    }

    fn eval(&mut self, t: f64, f: Fun<'_, T>, x: &Vector<T>, out: &mut Vector<T>) -> Result<()> {
        let xl = self.ghost(x)?;
        let p = Params::new(self.params);
        match f {
            Fun::Slope(part) => {
                let s = self.slope_terms(t, part, &xl, &p);
                out.cpu_mut()?.copy_from_slice(&s);
            }
            Fun::Stage(st) => {
                let z = st.z.cpu()?;
                let v = stage_rate(st.shift, &xl[..z.len()], z);
                let s = self.slope_terms(t, st.part, &xl, &p);
                for ((o, v), s) in out.cpu_mut()?.iter_mut().zip(v).zip(s) {
                    *o = v - s;
                }
            }
        }
        Ok(())
    }

    fn tangent_eval(
        &mut self,
        t: f64,
        f: Fun<'_, T>,
        tan: Tangent<'_, T>,
        x: &Vector<T>,
        dx: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        let xd = duals(&self.ghost(x)?, Some(&self.ghost(dx)?));
        let p = Params::<Dual<T, 1>>::new(self.params).with_tangent(tan.dp);
        match f {
            Fun::Slope(part) => {
                let s = self.slope_terms(t, part, &xd, &p);
                for (o, d) in out.cpu_mut()?.iter_mut().zip(tangents(&s)) {
                    *o = d;
                }
            }
            Fun::Stage(st) => {
                let dz = tan.dz.map(|v| v.cpu()).transpose()?;
                let zd = duals(st.z.cpu()?, dz);
                let v = stage_rate(st.shift, &xd[..zd.len()], &zd);
                let s = self.slope_terms(t, st.part, &xd, &p);
                for ((o, v), s) in out.cpu_mut()?.iter_mut().zip(v).zip(s) {
                    *o = (v - s).derivatives()[0];
                }
            }
        }
        Ok(())
    }

    fn solve_stage(
        &mut self,
        snes: &mut Snes<T>,
        t: f64,
        stage: Stage<'_, T>,
        x: &mut Vector<T>,
    ) -> Result<SnesInfo> {
        self.create_matrix()?;
        let mut f = StageFn {
            ode: self,
            t,
            part: stage.part,
            shift: stage.shift,
            z: stage.z.cpu()?.to_vec(),
        };
        snes.solve(&mut f, x)
    }

    fn jacobian(&mut self, t: f64, stage: Stage<'_, T>, x: &Vector<T>) -> Result<&CsrMat<T>> {
        let xl = self.ghost(x)?;
        self.fill(t, stage.part, stage.shift, &xl)?;
        Ok(self.jac.as_ref().expect("filled"))
    }

    fn transposed_jacobian(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        x: &Vector<T>,
    ) -> Result<&CsrMat<T>> {
        self.jacobian(t, stage, x)?;
        self.transpose()
    }

    fn dual_transposed_jacobians(
        &mut self,
        _t: f64,
        _stage: Stage<'_, T>,
        _tan: Tangent<'_, T>,
        _x: &Vector<T>,
        _dx: &Vector<T>,
    ) -> Result<(&CsrMat<T>, &CsrMat<T>)> {
        bail!(Unsupported, "second-order adjoints of finite volumes")
    }

    fn stage_param_add(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        x: &Vector<T>,
        alpha: f64,
        w: &Vector<T>,
        mu: &mut [f64],
    ) -> Result<()> {
        if self.params.is_empty() {
            return Ok(());
        }
        // dG/dp = -dF/dp for G = shift (x - z) - F.
        let sums = self.param_sums(t, stage.part, &self.ghost(x)?, &[w.cpu()?])?;
        for (m, s) in mu.iter_mut().zip(sums) {
            *m -= alpha * s;
        }
        Ok(())
    }

    fn stage_param_dual(
        &mut self,
        _t: f64,
        _stage: Stage<'_, T>,
        _tan: Tangent<'_, T>,
        _x: &Vector<T>,
        _dx: &Vector<T>,
        _alpha: f64,
        _w: (&Vector<T>, &Vector<T>),
        _mu: (&mut [f64], &mut [f64]),
    ) -> Result<()> {
        bail!(Unsupported, "second-order adjoints of finite volumes")
    }

    fn mass_transposed(
        &mut self,
        _t: f64,
        _x: &Vector<T>,
        w: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        out.copy_from(w)
    }

    fn mass_transposed_tangent(
        &mut self,
        _t: f64,
        _x: &Vector<T>,
        _dx: &Vector<T>,
        _dp: &[f64],
        _w: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        out.cpu_mut()?.fill(T::zero());
        Ok(())
    }

    fn slope_adjoint(
        &mut self,
        t: f64,
        part: Part,
        x: &Vector<T>,
        w: &[Option<&Vector<T>>],
        xbar: Option<&mut [Vector<T>]>,
        mu: &mut [Vec<f64>],
    ) -> Result<()> {
        let xl = self.ghost(x)?;
        if let Some(xbar) = xbar {
            // xbar = (dF/dx)^T w = -(0 I - dF/dx)^T w.
            self.fill(t, part, 0.0, &xl)?;
            let jt = self.transpose()?;
            for (w, out) in w.iter().zip(xbar.iter_mut()) {
                if let Some(w) = w {
                    jt.mult(w, out)?;
                    out.scale(-T::one());
                }
            }
        }
        if !mu.is_empty() && !self.params.is_empty() {
            let zero = vec![T::zero(); self.layout.local_size()];
            let ws: Vec<&[T]> = w
                .iter()
                .map(|w| w.map_or(Ok(&zero[..]), |w| w.cpu()))
                .collect::<Result<_>>()?;
            let nc = w.len();
            let sums = self.param_sums(t, part, &xl, &ws)?;
            for (c, m) in mu.iter_mut().enumerate() {
                if w[c].is_some() {
                    for (k, v) in m.iter_mut().enumerate() {
                        *v += sums[k * nc + c];
                    }
                }
            }
        }
        Ok(())
    }

    fn slope_adjoint_dual(
        &mut self,
        _t: f64,
        _part: Part,
        _dp: &[f64],
        _x: &Vector<T>,
        _dx: &Vector<T>,
        _w: &[Option<&Vector<T>>],
        _wd: &[Option<&Vector<T>>],
        _xbar: Option<(&mut [Vector<T>], &mut [Vector<T>])>,
        _mu: Option<(&mut [Vec<f64>], &mut [Vec<f64>])>,
    ) -> Result<()> {
        bail!(Unsupported, "second-order adjoints of finite volumes")
    }
}

/// The nonlinear system of an implicit stage, `shift (x - z) - F(x) = 0`.
struct StageFn<'p, 'a, T: RealScalar, M, const C: usize, const D: usize> {
    ode: &'p mut FvOde<'a, T, M, C, D>,
    t: f64,
    part: Part,
    shift: f64,
    z: Vec<T>,
}

impl<T: RealScalar, M: FvModel<C, D>, const C: usize, const D: usize> NonlinearProblem<T>
    for StageFn<'_, '_, T, M, C, D>
{
    fn layout(&self) -> &Arc<Layout> {
        &self.ode.layout
    }

    fn residual(&self, x: &Vector<T>, f: &mut Vector<T>) -> Result<()> {
        let xl = self.ode.ghost(x)?;
        let n = self.z.len();
        let v = stage_rate(self.shift, &xl[..n], &self.z);
        let p = Params::new(self.ode.params);
        let s = self.ode.slope_terms(self.t, self.part, &xl, &p);
        for ((o, v), s) in f.cpu_mut()?.iter_mut().zip(v).zip(s) {
            *o = v - s;
        }
        Ok(())
    }

    fn matrix(&self) -> Option<&CsrMat<T>> {
        self.ode.jac.as_ref()
    }

    fn jacobian(&mut self, x: &Vector<T>) -> Result<()> {
        let xl = self.ode.ghost(x)?;
        self.ode.fill(self.t, self.part, self.shift, &xl)
    }

    fn product(&self, x: &Vector<T>, a: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let _e = log_event!("MatMultAD");
        let xd = duals(&self.ode.ghost(x)?, Some(&self.ode.ghost(a)?));
        let n = self.z.len();
        let v = stage_rate(self.shift, &xd[..n], &duals(&self.z, None));
        let p = Params::new(self.ode.params);
        let s = self.ode.slope_terms(self.t, self.part, &xd, &p);
        for ((o, v), s) in y.cpu_mut()?.iter_mut().zip(v).zip(s) {
            *o = (v - s).derivatives()[0];
        }
        Ok(())
    }
}

impl<T: RealScalar, M, const C: usize, const D: usize> std::fmt::Debug for FvOde<'_, T, M, C, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FvOde")
            .field("components", &C)
            .field("dim", &D)
            .field("cells", &self.geo.num_owned_cells())
            .field("reconstruction", &self.recon)
            .field("limiter", &self.limiter)
            .finish_non_exhaustive()
    }
}
