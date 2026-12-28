//! A time-dependent finite element model on a space, bound to the time stepper.

use crate::cell::{self, Point};
use crate::{FeCost, FeTerms, FeTimeModel, Integrands, QuadPoint, Space};
use oxpetsc_core::{
    Dual, LocalIndex, Options, RealScalar, ReduceOp, Result, bail, ensure, log_event,
};
use oxpetsc_ksp::Ksp;
use oxpetsc_mat::{CsrMat, Transposer};
use oxpetsc_snes::{NonlinearProblem, Snes, SnesInfo};
use oxpetsc_ts::{Fun, Params, Part, Stage, Tangent, TimeCost, TimeProblem};
use oxpetsc_vec::{Layout, Vector};
use std::sync::Arc;

/// `M(u) u' = stiff(t, u, p) + nonstiff(t, u, p)` for a [`FeTimeModel`] on a [`Space`], bound
/// to [`Ts`](oxpetsc_ts::Ts) (design decision 13), with every derivative by automatic
/// differentiation at the quadrature points.
///
/// The global vector holds the free degrees of freedom. Constrained ones take the model's
/// Dirichlet values at each time, and their time derivatives, from dual numbers, enter the mass
/// term with the stiff part, as in PETSc's implicit TS on DMPlex. Implicit stages solve
/// `M(x) shift (x - z) - F(x) = 0` with the consistent mass. Explicit slopes solve `M s = F`
/// with the mass's own linear solver (options prefix `mass_`), or divide by the row sums of the
/// mass with [`FeOde::lump_mass`], as PETSc's `DMTSCreateRHSMassMatrixLumped`. PETSc's explicit
/// slopes with the consistent mass leave out the Dirichlet values' time derivatives.
///
/// # Examples
///
/// The heat equation with the solution `u = 2 t + x^2 + y^2`, which P2 elements and backward
/// Euler reproduce.
///
/// ```
/// use oxpetsc_core::{Comm, Scalar};
/// use oxpetsc_dm::{CellType, Mesh};
/// use oxpetsc_fe::{FeOde, FeTerms, FeTimeModel, QuadPoint, SpaceBuilder};
/// use oxpetsc_ts::{Params, Ts, TsType};
///
/// struct Heat;
/// impl FeTimeModel<1, 2> for Heat {
///     fn eval<S: Scalar>(&self, _t: f64, p: &QuadPoint<S, 1, 2>, _: &Params<S>, eq: &mut FeTerms<S, 1, 2>) {
///         eq.stiff.f0 = [S::from_f64(-2.0)];
///         eq.stiff.f1 = [p.grad[0].map(|g| -g)];
///     }
///     fn dirichlet<S: Scalar>(&self, _: &str, t: S, x: &[S; 2], _: &Params<S>) -> [S; 1] {
///         [S::from_f64(2.0) * t + x[0] * x[0] + x[1] * x[1]]
///     }
/// }
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let comm = Comm::serial();
/// let coords = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.5];
/// let cells = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
/// let mesh = Mesh::from_arrays(&comm, CellType::Triangle, cells, coords, vec![])?;
/// let space = SpaceBuilder::new(&mesh).degree(2).dirichlet_boundary().build()?;
/// let exact = |t: f64| move |x: &[f64]| vec![2.0 * t + x[0] * x[0] + x[1] * x[1]];
/// let mut u = space.global_vector::<f64>();
/// space.interpolate(exact(0.0), &mut u)?;
/// let mut ode = FeOde::new(&space, &Heat, &[])?;
/// let mut ts = Ts::<f64>::new(&comm);
/// ts.set_type(TsType::Beuler).set_time_step(0.1).set_max_time(0.5);
/// ts.solve(&mut ode, &mut u)?;
/// assert!(ode.l2_error(0.5, &u, exact(0.5))? < 1e-12);
/// # Ok(())
/// # }
/// ```
pub struct FeOde<'a, T: RealScalar, M, const C: usize, const D: usize> {
    space: &'a Space<'a>,
    model: &'a M,
    params: &'a [f64],
    lumped: bool,
    // The off-diagonal column of each ghost value, or -1.
    ghost_cols: Vec<LocalIndex>,
    // The Jacobian of stages and slopes, its derivative along tangents, and the mass.
    jac: Option<CsrMat<T>>,
    jdot: Option<CsrMat<T>>,
    mass: Option<CsrMat<T>>,
    transposer: Option<Transposer<T>>,
    tdot: Option<Transposer<T>>,
    ksp: Ksp<T>,
    // The model on the communicator's CUDA device, and whether its lumped mass has no zero row.
    #[cfg(feature = "cuda")]
    device: std::cell::RefCell<crate::device::OnDevice<T>>,
    // The cost on the device, and the name of its type.
    #[cfg(feature = "cuda")]
    cost_dev: std::cell::RefCell<crate::device::OnDevice<T>>,
    #[cfg(feature = "cuda")]
    cost_ty: std::cell::Cell<&'static str>,
    #[cfg(feature = "cuda")]
    lumped_ok: bool,
    // Whether a cost without GPU code is an error (`-ts_cost_device require`).
    #[cfg(feature = "cuda")]
    cost_required: bool,
}

/// How the time derivative enters a residual: interpolated against the mass (consistent), or
/// times the row sums of the mass (lumped), which leave out the constrained values' rates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Consistent,
    Lumped,
}

/// The terms a residual includes: a part, or none for the mass alone.
type Sel = Option<Part>;

/// The terms and mode, trial weights, free values and rates, parameters, and whether rates of
/// constrained values are the Dirichlet values' time derivatives.
type JacArgs<'v, B> = (
    (Sel, Mode),
    (f64, f64),
    (&'v [B], &'v [B]),
    &'v Params<'v, B>,
    bool,
);

/// The device's code for the selected terms.
#[cfg(feature = "cuda")]
fn sel_code(sel: Sel) -> u32 {
    match sel {
        None => 0,
        Some(Part::Full) => 1,
        Some(Part::Stiff) => 2,
        Some(Part::Nonstiff) => 3,
    }
}

/// The device's arguments of a stage of `part` with rate `shift (x - z)`.
#[cfg(feature = "cuda")]
fn stage_args<'v, T: RealScalar>(
    t: f64,
    part: Part,
    shift: f64,
    z: &'v Vector<T>,
) -> crate::device::TimeArgs<'v, T> {
    crate::device::TimeArgs {
        t,
        sel: sel_code(Some(part)),
        c0: 0.0,
        ra: -shift,
        rb: shift,
        cbt: f64::from(u8::from(rate_bc(part))),
        z: Some(z),
    }
}

/// `-F` of the selected terms.
#[inline(always)]
fn select<S: RealScalar, const C: usize, const D: usize>(
    sel: Sel,
    eq: &FeTerms<S, C, D>,
) -> Integrands<S, C, D> {
    let mut r = Integrands::new();
    let mut sub = |f: &Integrands<S, C, D>| {
        for k in 0..C {
            r.f0[k] -= f.f0[k];
            for d in 0..D {
                r.f1[k][d] -= f.f1[k][d];
            }
        }
    };
    match sel {
        None => {}
        Some(Part::Stiff) => sub(&eq.stiff),
        Some(Part::Nonstiff) => sub(&eq.nonstiff),
        Some(Part::Full) => {
            sub(&eq.stiff);
            sub(&eq.nonstiff);
        }
    }
    r
}

/// Whether the constrained values' rates, the Dirichlet values' time derivatives, enter the
/// terms of `part`: they belong to the stiff part, which IMEX methods treat implicitly.
fn rate_bc(part: Part) -> bool {
    part != Part::Nonstiff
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

/// The local values of a Jacobian of base type `B`, split into a value and a derivative.
trait Split<T>: RealScalar {
    fn split(self) -> (T, T);
}

impl<T: RealScalar> Split<T> for T {
    fn split(self) -> (T, T) {
        (self, T::zero())
    }
}

impl<T: RealScalar> Split<T> for Dual<T, 1> {
    fn split(self) -> (T, T) {
        (self.value(), self.derivatives()[0])
    }
}

impl<'a, T: RealScalar, M: FeTimeModel<C, D>, const C: usize, const D: usize>
    FeOde<'a, T, M, C, D>
{
    /// Binds `model` with the parameters `params` to `space`.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `C` is not the space's number of components or `D` its dimension.
    /// - Errors of creating the matrix.
    #[track_caller]
    pub fn new(space: &'a Space<'a>, model: &'a M, params: &'a [f64]) -> Result<Self> {
        ensure!(
            C == space.components() && D == space.dim(),
            Incompatible,
            "a model with {C} components in {D}-D on a space with {} in {}-D",
            space.components(),
            space.dim()
        );
        let (jac, ghost_cols) = cell::create_matrix(space)?;
        let mut ksp = Ksp::new(space.layout().comm());
        ksp.set_options_prefix("mass_");
        Ok(FeOde {
            space,
            model,
            params,
            lumped: false,
            ghost_cols,
            jac: Some(jac),
            jdot: None,
            mass: None,
            transposer: None,
            tdot: None,
            ksp,
            #[cfg(feature = "cuda")]
            device: std::cell::RefCell::new(crate::device::OnDevice::Unknown),
            #[cfg(feature = "cuda")]
            cost_dev: std::cell::RefCell::new(crate::device::OnDevice::Unknown),
            #[cfg(feature = "cuda")]
            cost_ty: std::cell::Cell::new(""),
            #[cfg(feature = "cuda")]
            lumped_ok: false,
            #[cfg(feature = "cuda")]
            cost_required: false,
        })
    }

    /// Divides explicit slopes by the row sums of the mass, in place of solving with the mass.
    /// Implicit stages keep the consistent mass. The row sums vanish for P2 elements.
    pub fn lump_mass(&mut self, lumped: bool) -> &mut Self {
        self.lumped = lumped;
        self
    }

    /// Reads the options of the mass's linear solver (prefix `mass_`), and `-ts_cost_device
    /// (auto|require)`: with `require`, a cost on vectors in CUDA memory that has no GPU code is
    /// an error, where `auto` (the default) warns once and runs it on the host.
    ///
    /// # Errors
    ///
    /// Errors of the options.
    pub fn set_from_options(&mut self, options: &Options) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            let mode: String = options.read(
                "ts_cost_device",
                "auto".to_owned(),
                "costs without GPU code: auto (warn, use the host) or require (error)",
            )?;
            self.cost_required = match mode.as_str() {
                "auto" => false,
                "require" => true,
                other => oxpetsc_core::bail!(Options, "-ts_cost_device {other}: auto or require"),
            };
        }
        self.ksp.set_from_options(options)
    }

    /// The space.
    pub fn space(&self) -> &'a Space<'a> {
        self.space
    }

    /// The model.
    pub fn model(&self) -> &'a M {
        self.model
    }

    /// The values at every node on this process at time `t`, ghost nodes included, `C` per
    /// node, with the Dirichlet values where constrained, for output. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `u` does not have the space's layout.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn nodal_values(&self, t: f64, u: &Vector<T>) -> Result<Vec<T>> {
        let local = self.ghost(u)?;
        let (bc, _) = self.bc(t, &Params::<T>::new(self.params));
        Ok(self.space.nodal(|s| value(&local, &bc, s)))
    }

    /// The L2 norm of `u - exact` at time `t` (PETSc's `DMComputeL2Diff`). Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `u` does not have the space's layout.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn l2_error(
        &self,
        t: f64,
        u: &Vector<T>,
        exact: impl Fn(&[f64]) -> Vec<f64>,
    ) -> Result<f64> {
        let local = self.ghost(u)?;
        let (bc, _) = self.bc(t, &Params::<T>::new(self.params));
        cell::l2_error::<C, D>(self.space, |s| value(&local, &bc, s).to_f64(), exact)
    }

    /// `r = M(u) u_t - F(t, u)`, PETSc's implicit function, for checks. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if a vector does not have the space's layout.
    /// - `Comm` if the communication library fails.
    pub fn implicit_residual(
        &self,
        t: f64,
        u: &Vector<T>,
        u_t: &Vector<T>,
        r: &mut Vector<T>,
    ) -> Result<()> {
        let (x, v) = (self.ghost(u)?, self.ghost(u_t)?);
        let p = Params::new(self.params);
        let out = self.residual(t, Some(Part::Full), Mode::Consistent, &x, &v, &p, true);
        r.host_view_mut().copy_from_slice(&out);
        Ok(())
    }

    /// The Jacobian `dF/du + shift dF/du_t` of [`FeOde::implicit_residual`], PETSc's implicit
    /// Jacobian, for checks. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if a vector does not have the space's layout.
    /// - `Comm` if the communication library fails.
    pub fn implicit_jacobian(
        &mut self,
        t: f64,
        u: &Vector<T>,
        u_t: &Vector<T>,
        shift: f64,
    ) -> Result<&CsrMat<T>> {
        let (x, v) = (self.ghost(u)?, self.ghost(u_t)?);
        let p = Params::new(self.params);
        self.fill(
            t,
            Some(Part::Full),
            Mode::Consistent,
            (1.0, shift),
            &x,
            &v,
            &p,
            true,
        )?;
        Ok(self.jac.as_ref().expect("kept"))
    }

    /// The free values on this process, ghosts included.
    fn ghost(&self, u: &Vector<T>) -> Result<Vec<T>> {
        ensure!(
            u.layout().same(self.space.layout()),
            Incompatible,
            "a vector does not have the space's layout"
        );
        self.ghost_slice(&u.host_view())
    }

    fn ghost_slice(&self, u: &[T]) -> Result<Vec<T>> {
        let mut local = Vec::new();
        self.space.ghosted(u, &mut local)?;
        Ok(local)
    }

    /// The Dirichlet values at time `t` and their time derivatives, one per constrained value.
    fn bc<S: RealScalar>(&self, t: f64, p: &Params<S>) -> (Vec<S>, Vec<S>) {
        let s = self.space;
        let pl = p.lift(Dual::<S, 1>::constant);
        let tt = Dual::<S, 1>::variable(S::from_f64(t), 0);
        s.constrained
            .iter()
            .map(|&(n, k, g)| {
                let pos = s.node_position(n as usize);
                let x: [Dual<S, 1>; D] =
                    std::array::from_fn(|d| Dual::constant(S::from_f64(pos[d])));
                let v = self
                    .model
                    .dirichlet(&s.constraint_names()[g as usize], tt, &x, &pl)[k as usize];
                (v.value(), v.derivatives()[0])
            })
            .unzip()
    }

    /// The values of cell `c`: `ue` from `x` and the Dirichlet values, `ve` from the rates `v`
    /// and the Dirichlet values' time derivatives. Returns whether the process owns a row of the
    /// cell.
    #[allow(clippy::too_many_arguments)]
    fn gather<S: RealScalar>(
        &self,
        c: usize,
        (x, v): (&[S], &[S]),
        (bc, bct): (&[S], &[S]),
        ue: &mut [S],
        ve: &mut [S],
    ) -> bool {
        let s = self.space;
        let owned = s.owned_free as i64;
        let mut any = false;
        for (i, &n) in s.cell_nodes(c).iter().enumerate() {
            for k in 0..C {
                let (j, slot) = (i * C + k, s.slots[n as usize * C + k]);
                (ue[j], ve[j]) = match slot {
                    0.. => (x[slot as usize], v[slot as usize]),
                    i64::MIN => (S::zero(), S::zero()),
                    _ => (bc[(-1 - slot) as usize], bct[(-1 - slot) as usize]),
                };
                any |= (0..owned).contains(&slot);
            }
        }
        s.embed(ue);
        s.embed(ve);
        any
    }

    /// Adds the residual of cell `c` and its natural facets to `re`.
    #[allow(clippy::too_many_arguments)]
    fn cell_residual<S: RealScalar, const N: usize>(
        &self,
        c: usize,
        t: f64,
        (sel, mode): (Sel, Mode),
        (ue, ve): (&[S], &[S]),
        p: &Params<S>,
        re: &mut [S],
    ) {
        let s = self.space;
        for q in 0..s.quadrature().len() {
            let pt = cell::cell_point::<D, N>(s, c, q);
            let qp = cell::quad_point(&pt, cell::interpolate(&pt, ue));
            let mut eq = FeTerms::new();
            self.model.eval(t, &qp, p, &mut eq);
            let mut r = select(sel, &eq);
            if mode == Mode::Consistent {
                let v = cell::values::<S, C, D, N>(&pt, ve);
                for ((f, &m), &v) in r.f0.iter_mut().zip(&eq.mass).zip(&v) {
                    *f += m * v;
                }
            }
            cell::project(&pt, &r, re);
            if mode == Mode::Lumped {
                // The basis sums to one, so the row sums are the integrals of the basis.
                for (n, &phi) in pt.phi.iter().enumerate() {
                    for k in 0..C {
                        let j = n * C + k;
                        re[j] += S::from_f64(pt.w * phi) * eq.mass[k] * ve[j];
                    }
                }
            }
        }
        for f in cell::facets(s, c) {
            let group = &s.natural_names()[f.group as usize];
            for q in 0..s.facet_quad.len() {
                let pt = cell::facet_point::<D, N>(s, c, f, q);
                let qp = cell::quad_point(&pt, cell::interpolate(&pt, ue));
                let fp = cell::facet_point_of(&qp, &pt.n);
                let mut eq = FeTerms::new();
                self.model.boundary(group, t, &fp, p, &mut eq);
                cell::project(&pt, &select(sel, &eq), re);
            }
        }
    }

    /// The owned entries of `R(x, v) = M(x) v - F(t, x)` of the selected terms (consistent), or
    /// `d(x) v - F` with the lumped mass `d`, from the free values `x` and rates `v` on this
    /// process. With `rate_bc`, the constrained values' rates are the Dirichlet values' time
    /// derivatives; otherwise zero.
    #[allow(clippy::too_many_arguments)]
    fn residual<S: RealScalar>(
        &self,
        t: f64,
        sel: Sel,
        mode: Mode,
        x: &[S],
        v: &[S],
        p: &Params<S>,
        rate_bc: bool,
    ) -> Vec<S> {
        let _e = log_event!("FEResidual");
        let s = self.space;
        let (bc, mut bct) = self.bc(t, p);
        if !rate_bc || mode == Mode::Lumped {
            bct.fill(S::zero());
        }
        let n = s.tab.nodes * C;
        let owned = 0..s.owned_free as i64;
        let (mut ue, mut ve, mut re) = (vec![S::zero(); n], vec![S::zero(); n], vec![S::zero(); n]);
        let mut out = vec![S::zero(); s.owned_free];
        cell::with_nodes!(s, N => {
            for c in 0..s.mesh().num_cells() {
                if !self.gather(c, (x, v), (&bc, &bct), &mut ue, &mut ve) {
                    continue;
                }
                re.fill(S::zero());
                self.cell_residual::<S, N>(c, t, (sel, mode), (&ue, &ve), p, &mut re);
                s.fold(&mut re);
                for (i, &node) in s.cell_nodes(c).iter().enumerate() {
                    for k in 0..C {
                        let slot = s.slots[node as usize * C + k];
                        if owned.contains(&slot) {
                            out[slot as usize] += re[i * C + k];
                        }
                    }
                }
            }
        });
        out
    }

    /// Adds the cell matrix at `pt` to `ke`, with derivatives in `L` dual lanes, for trial
    /// functions that move the solution with weight `au` and the rate with weight `at`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn point_jacobian<B: RealScalar, const L: usize, const N: usize>(
        pt: &Point<'_, D, N>,
        (ue, ve): (&[B], &[B]),
        (sel, mode, facet): (Sel, Mode, bool),
        (au, at): (f64, f64),
        eval: impl FnOnce(&QuadPoint<Dual<B, L>, C, D>, &mut FeTerms<Dual<B, L>, C, D>),
        ke: &mut [B],
    ) {
        let (u, grad) = cell::interpolate::<B, C, D, N>(pt, ue);
        // Inputs: u[k] in lane k, grad[k][d] in lane C + k D + d, the rate in lane tl + k.
        let tl = C * (1 + D);
        let qp = QuadPoint::new(
            std::array::from_fn(|k| Dual::<B, L>::variable(u[k], k)),
            std::array::from_fn(|k| {
                std::array::from_fn(|d| Dual::variable(grad[k][d], C + k * D + d))
            }),
            pt.x.map(|x| Dual::constant(B::from_f64(x))),
        );
        let mut eq = FeTerms::new();
        eval(&qp, &mut eq);
        let mut r = select(sel, &eq);
        if !facet && mode == Mode::Consistent {
            let v = cell::values::<B, C, D, N>(pt, ve);
            for (k, (f, &m)) in r.f0.iter_mut().zip(&eq.mass).enumerate() {
                *f += m * Dual::variable(v[k], tl + k);
            }
        }
        let lumped = !facet && mode == Mode::Lumped;
        let (phi, g, w) = (pt.phi, &pt.g, B::from_f64(pt.w));
        let (au, at) = (B::from_f64(au), B::from_f64(at));
        let nn = phi.len();
        let ncols = nn * C;
        for n in 0..nn {
            for b in 0..C {
                let trial = |dv: &[B; L]| {
                    let mut t = dv[b] * B::from_f64(phi[n]);
                    for e in 0..D {
                        t += dv[C + b * D + e] * B::from_f64(g[n][e]);
                    }
                    au * t + at * dv[tl + b] * B::from_f64(phi[n])
                };
                for a in 0..C {
                    let a0 = trial(r.f0[a].derivatives()) * w;
                    let a1: [B; D] = std::array::from_fn(|d| trial(r.f1[a][d].derivatives()) * w);
                    let am = if lumped {
                        trial(eq.mass[a].derivatives()) * w
                    } else {
                        B::zero()
                    };
                    for m in 0..nn {
                        let mut v = a0 * B::from_f64(phi[m]);
                        for d in 0..D {
                            v += a1[d] * B::from_f64(g[m][d]);
                        }
                        if lumped {
                            v += am * B::from_f64(phi[m]) * ve[m * C + a];
                        }
                        ke[(m * C + a) * ncols + n * C + b] += v;
                    }
                }
            }
        }
    }

    /// Adds the matrix of cell `c` and its natural facets to `ke`.
    #[allow(clippy::too_many_arguments)]
    fn cell_jacobian<B: RealScalar, const L: usize, const N: usize>(
        &self,
        c: usize,
        t: f64,
        (sel, mode): (Sel, Mode),
        coef: (f64, f64),
        cv: (&[B], &[B]),
        p: &Params<Dual<B, L>>,
        ke: &mut [B],
    ) {
        let s = self.space;
        for q in 0..s.quadrature().len() {
            let pt = cell::cell_point::<D, N>(s, c, q);
            let eval = |qp: &QuadPoint<_, C, D>, eq: &mut _| self.model.eval(t, qp, p, eq);
            Self::point_jacobian::<B, L, N>(&pt, cv, (sel, mode, false), coef, eval, ke);
        }
        for f in cell::facets(s, c) {
            let group = &s.natural_names()[f.group as usize];
            for q in 0..s.facet_quad.len() {
                let pt = cell::facet_point::<D, N>(s, c, f, q);
                let eval = |qp: &QuadPoint<_, C, D>, eq: &mut _| {
                    let fp = cell::facet_point_of(qp, &pt.n);
                    self.model.boundary(group, t, &fp, p, eq)
                };
                Self::point_jacobian::<B, L, N>(&pt, cv, (sel, mode, true), coef, eval, ke);
            }
        }
    }

    /// Fills `j` with the Jacobian of [`FeOde::residual`] for trial weights `coef`, and `jd`, if
    /// given, with its derivative along the tangents in the dual values of base type `B`.
    #[allow(clippy::too_many_arguments)]
    fn assemble_jacobian<B: Split<T>, const L: usize>(
        &self,
        t: f64,
        (sel, mode): (Sel, Mode),
        coef: (f64, f64),
        (x, v): (&[B], &[B]),
        p: &Params<B>,
        rate_bc: bool,
        j: &mut CsrMat<T>,
        mut jd: Option<&mut CsrMat<T>>,
    ) -> Result<()> {
        let s = self.space;
        let n = s.tab.nodes * C;
        let (bc, mut bct) = self.bc(t, p);
        if !rate_bc || mode == Mode::Lumped {
            bct.fill(B::zero());
        }
        let pl = p.lift(Dual::<B, L>::constant);
        let (diag, offd) = j.blocks_mut();
        let (drowptr, dcols, dvalues) = diag.pattern_values_mut();
        let (orowptr, ocols, ovalues) = offd.pattern_values_mut();
        dvalues.fill(T::zero());
        ovalues.fill(T::zero());
        let mut dd = jd.as_mut().map(|m| {
            let (d, o) = m.blocks_mut();
            let (dv, ov) = (d.pattern_values_mut().2, o.pattern_values_mut().2);
            dv.fill(T::zero());
            ov.fill(T::zero());
            (dv, ov)
        });
        let (mut ue, mut ve, mut ke) = (
            vec![B::zero(); n],
            vec![B::zero(); n],
            vec![B::zero(); n * n],
        );
        let (mut rows, mut cols) = (vec![-1_i64; n], vec![-1_i64; n]);
        cell::with_nodes!(s, N => {
            for c in 0..s.mesh().num_cells() {
                if !self.gather(c, (x, v), (&bc, &bct), &mut ue, &mut ve) {
                    continue;
                }
                cell::rows_cols(s, &self.ghost_cols, c, &mut rows, &mut cols);
                ke.fill(B::zero());
                self.cell_jacobian::<B, L, N>(c, t, (sel, mode), coef, (&ue, &ve), &pl, &mut ke);
                s.fold_matrix(&mut ke);
                cell::scatter(
                    (drowptr, dcols),
                    (orowptr, ocols),
                    &rows,
                    &cols,
                    |off, k, e| {
                        let (val, der) = ke[e].split();
                        match off {
                            false => dvalues[k] += val,
                            true => ovalues[k] += val,
                        }
                        if let Some((dv, ov)) = dd.as_mut() {
                            match off {
                                false => dv[k] += der,
                                true => ov[k] += der,
                            }
                        }
                    },
                )?;
            }
        });
        Ok(())
    }

    /// [`FeOde::assemble_jacobian`] with as many dual lanes as the inputs need.
    fn jacobian_into<B: Split<T>>(
        &self,
        t: f64,
        (sm, coef, xv, p, rate_bc): JacArgs<'_, B>,
        j: &mut CsrMat<T>,
        jd: Option<&mut CsrMat<T>>,
    ) -> Result<()> {
        match (C * (2 + D)).next_multiple_of(4) {
            4 => self.assemble_jacobian::<B, 4>(t, sm, coef, xv, p, rate_bc, j, jd),
            8 => self.assemble_jacobian::<B, 8>(t, sm, coef, xv, p, rate_bc, j, jd),
            12 => self.assemble_jacobian::<B, 12>(t, sm, coef, xv, p, rate_bc, j, jd),
            16 => self.assemble_jacobian::<B, 16>(t, sm, coef, xv, p, rate_bc, j, jd),
            n => bail!(
                Unsupported,
                "AD Jacobians with {n} inputs per quadrature point, above 16"
            ),
        }
    }

    /// [`FeOde::assemble_jacobian`] into the problem's matrix, and into its derivative's when
    /// `B` is a dual number.
    #[allow(clippy::too_many_arguments)]
    fn fill<B: Split<T>>(
        &mut self,
        t: f64,
        sel: Sel,
        mode: Mode,
        coef: (f64, f64),
        x: &[B],
        v: &[B],
        p: &Params<B>,
        rate_bc: bool,
    ) -> Result<()> {
        let _e = log_event!("FEJacobianAD");
        let dual = B::IS_DUAL && !T::IS_DUAL;
        if dual && self.jdot.is_none() {
            self.jdot = Some(cell::create_matrix(self.space)?.0);
        }
        let mut j = self.jac.take().expect("kept");
        let mut jd = if dual { self.jdot.take() } else { None };
        let args = ((sel, mode), coef, (x, v), p, rate_bc);
        let r = self.jacobian_into(t, args, &mut j, jd.as_mut());
        self.jac = Some(j);
        if jd.is_some() {
            self.jdot = jd;
        }
        r
    }

    /// The transpose of the problem's matrix, and of its derivative's with `dual`.
    fn transposes(&mut self, dual: bool) -> Result<(&CsrMat<T>, Option<&CsrMat<T>>)> {
        let j = self.jac.as_ref().expect("kept");
        if self.transposer.is_none() {
            self.transposer = Some(Transposer::new(j)?);
        }
        let jt = self.transposer.as_mut().expect("created").update(j)?;
        if !dual {
            return Ok((jt, None));
        }
        let jd = self.jdot.as_ref().expect("filled");
        if self.tdot.is_none() {
            self.tdot = Some(Transposer::new(jd)?);
        }
        let jdt = self.tdot.as_mut().expect("created").update(jd)?;
        Ok((jt, Some(jdt)))
    }

    /// The consistent mass at `x`, in the problem's mass matrix.
    fn fill_mass(&mut self, t: f64, x: &[T]) -> Result<()> {
        if self.mass.is_none() {
            self.mass = Some(cell::create_matrix(self.space)?.0);
        }
        let mut m = self.mass.take().expect("created");
        let p = Params::new(self.params);
        let zero = vec![T::zero(); x.len()];
        let args = (
            (None, Mode::Consistent),
            (0.0, 1.0),
            (x, &zero[..]),
            &p,
            false,
        );
        let r = self.jacobian_into(t, args, &mut m, None);
        self.mass = Some(m);
        r
    }

    /// The row sums of the mass at `x`, with its derivative along `dx`
    /// and the parameters' tangents in dual numbers.
    fn lumped_diag<S: RealScalar>(&self, t: f64, x: &[S], p: &Params<S>) -> Vec<S> {
        let ones = vec![S::one(); x.len()];
        self.residual(t, None, Mode::Lumped, x, &ones, p, false)
    }

    /// Solves `A y = b` with the mass `A` at `x`: the consistent mass, which must be filled, or
    /// the lumped `d`.
    fn mass_solve(&mut self, d: Option<&[T]>, b: &[T], y: &mut Vector<T>) -> Result<()> {
        match d {
            Some(d) => {
                for ((y, &b), &d) in y.host_view_mut().iter_mut().zip(b).zip(d) {
                    *y = b / d;
                }
                Ok(())
            }
            None => {
                let mut rhs = self.space.global_vector::<T>();
                rhs.host_view_mut().copy_from_slice(b);
                let m = self.mass.as_ref().expect("filled");
                let info = self.ksp.solve(m, &rhs, y)?;
                ensure!(
                    info.reason.converged(),
                    NotConverged,
                    "the mass solve did not converge due to {:?}",
                    info.reason
                );
                Ok(())
            }
        }
    }

    /// The model on the communicator's CUDA device at time `t`, or `None` without a device.
    #[cfg(feature = "cuda")]
    #[track_caller]
    fn device(&self, t: f64) -> Result<Option<std::cell::RefMut<'_, crate::device::DeviceFe<T>>>> {
        let bc = || {
            let (bc, bct) = self.bc::<f64>(t, &Params::new(self.params));
            (bc, bct)
        };
        let d = crate::device::OnDevice::open::<M>(
            &self.device,
            self.space,
            self.model,
            || bc().0,
            oxpetsc_dm::find_fe_time::<M, C, D>,
        )?;
        let Some(mut d) = d else { return Ok(None) };
        d.set_time(t, self.params, bc)?;
        Ok(Some(d))
    }

    /// The cost on the communicator's CUDA device at time `t` with the model's Dirichlet values,
    /// or `None` without a device, without GPU code for the cost, or where the cost passes
    /// cannot run there: `x` not in CUDA memory, not `f64`, or terms the kernels do not take.
    #[cfg(feature = "cuda")]
    #[track_caller]
    fn cost_device<I: FeCost<C, D>>(
        &self,
        cost: &I,
        t: f64,
        x: &Vector<T>,
    ) -> Result<Option<std::cell::RefMut<'_, crate::device::DeviceFe<T>>>> {
        if size_of::<T>() != 8
            || x.device_ptr().is_none()
            || cost.costs() > 8
            || (C * (1 + D)).next_multiple_of(4) > 16
        {
            return Ok(None);
        }
        let ty = std::any::type_name::<I>();
        if self.cost_ty.get() != ty {
            *self.cost_dev.borrow_mut() = crate::device::OnDevice::Unknown;
            self.cost_ty.set(ty);
        }
        let bc = || self.bc::<f64>(t, &Params::new(self.params));
        let d = crate::device::OnDevice::open::<I>(
            &self.cost_dev,
            self.space,
            cost,
            || bc().0,
            oxpetsc_dm::find_fe_time::<I, C, D>,
        );
        let d = match d {
            Ok(d) => d,
            Err(e) if e.kind() == oxpetsc_core::ErrorKind::Unsupported && self.cost_required => {
                return Err(e);
            }
            Err(e) if e.kind() == oxpetsc_core::ErrorKind::Unsupported => {
                static WARNED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if x.comm().rank() == 0 && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
                {
                    eprintln!(
                        "oxpetsc: cost {ty} has no GPU code (register it with \
                         fe_time_models_with_costs); its passes run on the host"
                    );
                }
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        let Some(mut d) = d else { return Ok(None) };
        if !d.sums_ok() {
            return Ok(None);
        }
        d.set_cost(cost)?;
        d.set_time(t, self.params, bc)?;
        Ok(Some(d))
    }

    /// Whether the Dirichlet values depend on the parameters along `dp` (if given) or on any of
    /// them with its own seed (with `seeds`).
    #[cfg(feature = "cuda")]
    fn bc_depends(&self, t: f64, dp: Option<&[f64]>, seeds: bool) -> bool {
        let depends = |bc: &[Dual<T, 1>], bct: &[Dual<T, 1>]| {
            bc.iter()
                .chain(bct)
                .any(|v| v.derivatives()[0] != T::zero())
        };
        if let Some(dp) = dp {
            let p = Params::<Dual<T, 1>>::new(self.params).with_tangent(dp);
            let (bc, bct) = self.bc(t, &p);
            if depends(&bc, &bct) {
                return true;
            }
        }
        seeds
            && (0..self.params.len()).any(|k| {
                let (bc, bct) = self.bc(t, &self.seeded(k));
                depends(&bc, &bct)
            })
    }

    /// The slope of `part` at `x` into `out` on the device; false without a device.
    #[cfg(feature = "cuda")]
    fn slope_device(
        &mut self,
        t: f64,
        part: Part,
        x: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<bool> {
        use crate::device::TimeArgs;
        let lumped = self.lumped;
        let ta = TimeArgs {
            t,
            sel: sel_code(Some(part)),
            c0: 0.0,
            ra: 0.0,
            rb: 0.0,
            cbt: f64::from(u8::from(!lumped && rate_bc(part))),
            z: None,
        };
        let mut m = match (lumped, self.mass.take()) {
            (true, m) => m,
            (false, Some(m)) => Some(m),
            (false, None) => Some(cell::create_matrix(self.space)?.0),
        };
        let mut b = self.space.global_vector::<T>();
        let mut dg = lumped.then(|| self.space.global_vector::<T>());
        let r = (|| -> Result<bool> {
            let Some(mut d) = self.device(t)? else {
                return Ok(false);
            };
            let _e = log_event!("FEResidual");
            d.residual(self.space, x, &mut b, Some(&ta))?;
            match dg.as_mut() {
                Some(dg) => {
                    let one = TimeArgs {
                        sel: 0,
                        c0: 1.0,
                        cbt: 0.0,
                        ..ta
                    };
                    d.residual(self.space, x, dg, Some(&one))?;
                }
                None => {
                    let _e = log_event!("FEJacobianAD");
                    let mass = TimeArgs {
                        sel: 0,
                        cbt: 0.0,
                        ..ta
                    };
                    let m = m.as_mut().expect("consistent");
                    d.jacobian(
                        self.space,
                        x,
                        m,
                        &self.ghost_cols,
                        false,
                        Some((&mass, [0.0, 1.0])),
                    )?;
                }
            }
            Ok(true)
        })();
        if m.is_some() {
            self.mass = m;
        }
        if !r? {
            return Ok(false);
        }
        b.scale(-T::one());
        match dg {
            Some(dg) => {
                if !self.lumped_ok {
                    // Interpolating 1 leaves roundoff where the host's row sums vanish.
                    let comm = self.space.layout().comm();
                    let h = dg.host_view();
                    let big = h.iter().fold(0.0f64, |m, d| m.max(d.to_f64().abs()));
                    let big = comm.all_reduce(big, ReduceOp::Max)?;
                    let zeros = h.iter().filter(|d| d.to_f64().abs() <= 1e-12 * big).count() as f64;
                    ensure!(
                        comm.all_reduce(zeros, ReduceOp::Sum)? == 0.0,
                        Unsupported,
                        "the lumped mass has zero rows, as P2 elements do; use the consistent mass"
                    );
                    self.lumped_ok = true;
                }
                out.pointwise_divide(&b, &dg)?;
            }
            None => {
                let m = self.mass.as_ref().expect("filled");
                let info = self.ksp.solve(m, &b, out)?;
                ensure!(
                    info.reason.converged(),
                    NotConverged,
                    "the mass solve did not converge due to {:?}",
                    info.reason
                );
            }
        }
        Ok(true)
    }

    /// The stage Jacobian on the device into the problem's matrix; false without a device.
    #[cfg(feature = "cuda")]
    fn stage_jacobian_device(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        x: &Vector<T>,
    ) -> Result<bool> {
        let mut j = self.jac.take().expect("kept");
        let r = (|| -> Result<bool> {
            let Some(mut d) = self.device(t)? else {
                return Ok(false);
            };
            let _e = log_event!("FEJacobianAD");
            let ta = stage_args(t, stage.part, stage.shift, stage.z);
            let (x, j) = (x, &mut j);
            d.jacobian(
                self.space,
                x,
                j,
                &self.ghost_cols,
                false,
                Some((&ta, [1.0, stage.shift])),
            )?;
            Ok(true)
        })();
        self.jac = Some(j);
        r
    }

    /// The Jacobian of the stage (or, with `slope`, of the slope's residual in `x` at the rate
    /// input `z`) and its derivative along `dx`, `dz`, and the parameters' tangents `dp`, on the
    /// device into the problem's two matrices; false without a device, and where the
    /// Dirichlet values depend on the parameters.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn dual_jacobians_device(
        &mut self,
        t: f64,
        ta: crate::device::TimeArgs<'_, T>,
        coef: [f64; 2],
        (x, dx): (&Vector<T>, &Vector<T>),
        dz: Option<&Vector<T>>,
        dp: &[f64],
    ) -> Result<bool> {
        if size_of::<T>() != 8 || self.lumped || x.device_ptr().is_none() {
            return Ok(false);
        }
        let p = Params::<Dual<T, 1>>::new(self.params).with_tangent(dp);
        let (bc, bct) = self.bc(t, &p);
        if bc
            .iter()
            .chain(&bct)
            .any(|v| v.derivatives()[0] != T::zero())
        {
            return Ok(false);
        }
        let mut j = self.jac.take().expect("kept");
        let jd = self.jdot.take();
        let mut jd = match jd {
            Some(m) => m,
            None => match cell::create_matrix(self.space) {
                Ok(m) => m.0,
                Err(e) => {
                    self.jac = Some(j);
                    return Err(e);
                }
            },
        };
        let r = (|| -> Result<bool> {
            let Some(mut d) = self.device(t)? else {
                return Ok(false);
            };
            let _e = log_event!("FEJacobianAD");
            d.jacobian_dual(
                self.space,
                (x, dx),
                dz,
                (&mut j, &mut jd),
                &self.ghost_cols,
                (&ta, coef),
                dp,
            )?;
            Ok(true)
        })();
        self.jac = Some(j);
        self.jdot = Some(jd);
        r
    }

    /// The sums over the owned entries of `(y_c, yd_c)` for `ws` with the derivative of the
    /// residual with respect to each parameter and its tangent, in the layout of
    /// [`param_pass_dual_m`]: on the device, reduced; `None` without a device, and where the
    /// Dirichlet values depend on the parameters.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn param_second_device(
        &mut self,
        t: f64,
        ta: crate::device::TimeArgs<'_, T>,
        (x, dx): (&Vector<T>, &Vector<T>),
        dz: Option<&Vector<T>>,
        dp: &[f64],
        ws: &[(&Vector<T>, &Vector<T>)],
    ) -> Result<Option<Vec<f64>>> {
        if size_of::<T>() != 8 || self.lumped || x.device_ptr().is_none() {
            return Ok(None);
        }
        let np = self.params.len();
        let depends = |bc: &[Dual<T, 1>], bct: &[Dual<T, 1>]| {
            bc.iter()
                .chain(bct)
                .any(|v| v.derivatives()[0] != T::zero())
        };
        let p = Params::<Dual<T, 1>>::new(self.params).with_tangent(dp);
        let (bc, bct) = self.bc(t, &p);
        if depends(&bc, &bct) {
            return Ok(None);
        }
        for k in 0..np {
            let (bc, bct) = self.bc(t, &self.seeded(k));
            if depends(&bc, &bct) {
                return Ok(None);
            }
        }
        let Some(mut d) = self.device(t)? else {
            return Ok(None);
        };
        let nc = ws.len();
        let mut sums = vec![0.0; 2 * nc * np];
        let _e = log_event!("FEParamAD");
        d.param_second(self.space, (x, dx), dz, &ta, dp, |k, g, gd| {
            for (c, (a, b)) in ws.iter().enumerate() {
                let (ag, bg, agd) = (a.dot(g)?, b.dot(g)?, a.dot(gd)?);
                sums[k * 2 * nc + 2 * c] = ag.to_f64();
                sums[k * 2 * nc + 2 * c + 1] = (bg + agd).to_f64();
            }
            Ok(())
        })?;
        Ok(Some(sums))
    }

    fn mode(&self) -> Mode {
        if self.lumped {
            Mode::Lumped
        } else {
            Mode::Consistent
        }
    }

    /// The slope of `part` at the free values `x` on this process, and the lumped mass if
    /// lumped; the consistent mass at `x` is left in the mass matrix.
    fn slope(&mut self, t: f64, part: Part, x: &[T]) -> Result<(Vector<T>, Option<Vec<T>>)> {
        let p = Params::new(self.params);
        let zero = vec![T::zero(); x.len()];
        let mode = self.mode();
        let b: Vec<T> = self
            .residual(t, Some(part), mode, x, &zero, &p, rate_bc(part))
            .into_iter()
            .map(|v| -v)
            .collect();
        let d = match mode {
            Mode::Lumped => {
                let d = self.lumped_diag(t, x, &p);
                let zeros = d.iter().filter(|&&d| d == T::zero()).count() as f64;
                let comm = self.space.layout().comm();
                ensure!(
                    comm.all_reduce(zeros, ReduceOp::Sum)? == 0.0,
                    Unsupported,
                    "the lumped mass has zero rows, as P2 elements do; use the consistent mass"
                );
                Some(d)
            }
            Mode::Consistent => {
                self.fill_mass(t, x)?;
                None
            }
        };
        let mut s = self.space.global_vector::<T>();
        self.mass_solve(d.as_deref(), &b, &mut s)?;
        Ok((s, d))
    }

    /// The slope's tangent along `dx` and the parameters' tangents `dp`, given the slope `s`
    /// and the mass at `x`.
    fn slope_tangent(
        &mut self,
        t: f64,
        part: Part,
        (x, dx): (&[T], &[T]),
        dp: &[f64],
        (s, d): (&[T], Option<&[T]>),
        out: &mut Vector<T>,
    ) -> Result<()> {
        let p = Params::<Dual<T, 1>>::new(self.params).with_tangent(dp);
        let xd = duals(x, Some(dx));
        let sd = duals(s, None);
        let h = self.residual(t, Some(part), self.mode(), &xd, &sd, &p, rate_bc(part));
        let rhs: Vec<T> = tangents(&h).map(|v| -v).collect();
        self.mass_solve(d, &rhs, out)
    }

    /// For each parameter `k`, the sums `add(k, r, acc)` accumulates over the owned entries
    /// `r` of the residual with `p_k` seeded in the outer dual number, where `inputs(k)` gives
    /// the parameters and the free values and rates. Reduced over processes.
    fn param_pass<S: RealScalar>(
        &self,
        t: f64,
        (sel, mode, rate_bc): (Sel, Mode, bool),
        m: usize,
        inputs: impl Fn(usize) -> (Params<'a, S>, Vec<S>, Vec<S>),
        mut add: impl FnMut(&[S], &mut [T]),
    ) -> Result<Vec<f64>> {
        let np = self.params.len();
        let mut sums = vec![0.0; m * np];
        let mut acc = vec![T::zero(); m];
        for k in 0..np {
            let (p, x, v) = inputs(k);
            let r = self.residual(t, sel, mode, &x, &v, &p, rate_bc);
            acc.fill(T::zero());
            add(&r, &mut acc);
            for (s, a) in sums[k * m..(k + 1) * m].iter_mut().zip(&acc) {
                *s = a.to_f64();
            }
        }
        self.space
            .layout()
            .comm()
            .all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
        Ok(sums)
    }

    /// The parameters with `p_k` seeded, for first derivatives.
    fn seeded(&self, k: usize) -> Params<'a, Dual<T, 1>> {
        Params::with_seed(
            self.params,
            k,
            Dual::variable(T::from_f64(self.params[k]), 0),
        )
    }

    /// The cost sums over the owned cells of this process, `nc` values.
    fn cost_sums<S: RealScalar, I: FeCost<C, D> + ?Sized>(
        &self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &[S],
        p: &Params<S>,
    ) -> Vec<S> {
        let s = self.space;
        let nc = cost.costs();
        let n = s.tab.nodes * C;
        let (bc, bct) = self.bc(t, p);
        let (mut ue, mut ve) = (vec![S::zero(); n], vec![S::zero(); n]);
        let (mut sums, mut r) = (vec![S::zero(); nc], vec![S::zero(); nc]);
        cell::with_nodes!(s, N => {
            for c in 0..s.mesh().num_owned_cells() {
                self.gather(c, (x, x), (&bc, &bct), &mut ue, &mut ve);
                for q in 0..s.quadrature().len() {
                    let pt = cell::cell_point::<D, N>(s, c, q);
                    let qp = cell::quad_point(&pt, cell::interpolate(&pt, &ue));
                    r.fill(S::zero());
                    match terminal {
                        true => cost.terminal(t, &qp, p, &mut r),
                        false => cost.integrand(t, &qp, p, &mut r),
                    }
                    for (s, &v) in sums.iter_mut().zip(&r) {
                        *s += S::from_f64(pt.w) * v;
                    }
                }
            }
        });
        sums
    }

    /// The gradients of the cost sums with respect to the owned free values, from all cells on
    /// this process, `L` dual lanes per quadrature point.
    fn cost_grads<B: RealScalar, I: FeCost<C, D> + ?Sized, const L: usize>(
        &self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &[B],
        p: &Params<B>,
    ) -> Vec<Vec<B>> {
        let s = self.space;
        let nc = cost.costs();
        let n = s.tab.nodes * C;
        let owned = 0..s.owned_free as i64;
        let (bc, bct) = self.bc(t, p);
        let pl = p.lift(Dual::<B, L>::constant);
        let (mut ue, mut ve) = (vec![B::zero(); n], vec![B::zero(); n]);
        let mut re = vec![B::zero(); nc * n];
        let mut r = vec![Dual::<B, L>::constant(B::zero()); nc];
        let mut out = vec![vec![B::zero(); s.owned_free]; nc];
        cell::with_nodes!(s, N => {
            for c in 0..s.mesh().num_cells() {
                if !self.gather(c, (x, x), (&bc, &bct), &mut ue, &mut ve) {
                    continue;
                }
                re.fill(B::zero());
                for q in 0..s.quadrature().len() {
                    let pt = cell::cell_point::<D, N>(s, c, q);
                    let (u, grad) = cell::interpolate::<B, C, D, N>(&pt, &ue);
                    let qp = QuadPoint::new(
                        std::array::from_fn(|k| Dual::<B, L>::variable(u[k], k)),
                        std::array::from_fn(|k| {
                            std::array::from_fn(|d| Dual::variable(grad[k][d], C + k * D + d))
                        }),
                        pt.x.map(|x| Dual::constant(B::from_f64(x))),
                    );
                    r.fill(Dual::constant(B::zero()));
                    match terminal {
                        true => cost.terminal(t, &qp, &pl, &mut r),
                        false => cost.integrand(t, &qp, &pl, &mut r),
                    }
                    let w = B::from_f64(pt.w);
                    for (j, rj) in r.iter().enumerate() {
                        let dv = rj.derivatives();
                        for (m, &phi) in pt.phi.iter().enumerate() {
                            for a in 0..C {
                                let mut v = dv[a] * B::from_f64(phi);
                                for d in 0..D {
                                    v += dv[C + a * D + d] * B::from_f64(pt.g[m][d]);
                                }
                                re[j * n + m * C + a] += w * v;
                            }
                        }
                    }
                }
                for block in re.chunks_exact_mut(n) {
                    s.fold(block);
                }
                for (i, &node) in s.cell_nodes(c).iter().enumerate() {
                    for k in 0..C {
                        let slot = s.slots[node as usize * C + k];
                        if owned.contains(&slot) {
                            for (j, o) in out.iter_mut().enumerate() {
                                o[slot as usize] += re[j * n + i * C + k];
                            }
                        }
                    }
                }
            }
        });
        out
    }

    fn cost_grads_any<B: RealScalar, I: FeCost<C, D> + ?Sized>(
        &self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &[B],
        p: &Params<B>,
    ) -> Result<Vec<Vec<B>>> {
        Ok(match (C * (1 + D)).next_multiple_of(4) {
            4 => self.cost_grads::<B, I, 4>(cost, terminal, t, x, p),
            8 => self.cost_grads::<B, I, 8>(cost, terminal, t, x, p),
            12 => self.cost_grads::<B, I, 12>(cost, terminal, t, x, p),
            16 => self.cost_grads::<B, I, 16>(cost, terminal, t, x, p),
            n => bail!(
                Unsupported,
                "AD gradients with {n} inputs per quadrature point, above 16"
            ),
        })
    }
}

/// The value with slot `s`: free, unused, or constrained.
#[inline(always)]
fn value<T: RealScalar>(local: &[T], bc: &[T], s: i64) -> T {
    match s {
        0.. => local[s as usize],
        i64::MIN => T::zero(),
        _ => bc[(-1 - s) as usize],
    }
}
impl<T: RealScalar, M: FeTimeModel<C, D>, const C: usize, const D: usize> TimeProblem<T>
    for FeOde<'_, T, M, C, D>
{
    fn layout(&self) -> &Arc<Layout> {
        self.space.layout()
    }

    fn second_order_on_device(&self) -> bool {
        true
    }

    fn num_params(&self) -> usize {
        self.params.len()
    }

    fn has_algebraic(&mut self, t: f64, u: &Vector<T>) -> Result<bool> {
        let x = self.ghost(u)?;
        self.fill_mass(t, &x)?;
        let diag = self.mass.as_ref().expect("filled").diag_block();
        let (rowptr, cols, values) = (diag.rowptr(), diag.col_indices(), diag.values());
        let mut zeros = 0.0;
        for r in 0..rowptr.len() - 1 {
            let row = &cols[rowptr[r]..rowptr[r + 1]];
            if let Ok(k) = row.binary_search(&(r as LocalIndex)) {
                zeros += f64::from(u8::from(values[rowptr[r] + k] == T::zero()));
            }
        }
        let zeros = u.comm().all_reduce(zeros, ReduceOp::Sum)?;
        Ok(zeros > 0.0)
    }

    fn eval(&mut self, t: f64, f: Fun<'_, T>, x: &Vector<T>, out: &mut Vector<T>) -> Result<()> {
        #[cfg(feature = "cuda")]
        match f {
            Fun::Slope(part) => {
                if self.slope_device(t, part, x, out)? {
                    return Ok(());
                }
            }
            Fun::Stage(st) => {
                if let Some(mut d) = self.device(t)? {
                    let _e = log_event!("FEResidual");
                    let ta = stage_args(t, st.part, st.shift, st.z);
                    return d.residual(self.space, x, out, Some(&ta));
                }
            }
        }
        let xl = self.ghost(x)?;
        match f {
            Fun::Slope(part) => {
                let (s, _) = self.slope(t, part, &xl)?;
                out.copy_from(&s)
            }
            Fun::Stage(st) => {
                let z = self.ghost(st.z)?;
                let v = stage_rate(st.shift, &xl, &z);
                let p = Params::new(self.params);
                let r = self.residual(
                    t,
                    Some(st.part),
                    Mode::Consistent,
                    &xl,
                    &v,
                    &p,
                    rate_bc(st.part),
                );
                out.host_view_mut().copy_from_slice(&r);
                Ok(())
            }
        }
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
        let (xl, dxl) = (self.ghost(x)?, self.ghost(dx)?);
        match f {
            Fun::Slope(part) => {
                let (s, d) = self.slope(t, part, &xl)?;
                let sl = self.ghost(&s)?;
                self.slope_tangent(t, part, (&xl, &dxl), tan.dp, (&sl, d.as_deref()), out)
            }
            Fun::Stage(st) => {
                let z = self.ghost(st.z)?;
                let dz = match tan.dz {
                    Some(dz) => Some(self.ghost(dz)?),
                    None => None,
                };
                let xd = duals(&xl, Some(&dxl));
                let zd = duals(&z, dz.as_deref());
                let v = stage_rate(st.shift, &xd, &zd);
                let p = Params::<Dual<T, 1>>::new(self.params).with_tangent(tan.dp);
                let r = self.residual(
                    t,
                    Some(st.part),
                    Mode::Consistent,
                    &xd,
                    &v,
                    &p,
                    rate_bc(st.part),
                );
                for (o, d) in out.host_view_mut().iter_mut().zip(tangents(&r)) {
                    *o = d;
                }
                Ok(())
            }
        }
    }

    fn solve_stage(
        &mut self,
        snes: &mut Snes<T>,
        t: f64,
        stage: Stage<'_, T>,
        x: &mut Vector<T>,
    ) -> Result<SnesInfo> {
        #[cfg(feature = "cuda")]
        let on_device = self.device(t)?.is_some();
        #[cfg(not(feature = "cuda"))]
        let on_device = false;
        let z = if on_device {
            Vec::new()
        } else {
            self.ghost(stage.z)?
        };
        let mut f = StageFn {
            ode: self,
            t,
            part: stage.part,
            shift: stage.shift,
            z,
            zv: stage.z,
        };
        snes.solve(&mut f, x)
    }

    fn jacobian(&mut self, t: f64, stage: Stage<'_, T>, x: &Vector<T>) -> Result<&CsrMat<T>> {
        #[cfg(feature = "cuda")]
        if self.stage_jacobian_device(t, stage, x)? {
            return Ok(self.jac.as_ref().expect("kept"));
        }
        let xl = self.ghost(x)?;
        let z = self.ghost(stage.z)?;
        let v = stage_rate(stage.shift, &xl, &z);
        let p = Params::new(self.params);
        let (sel, coef) = (Some(stage.part), (1.0, stage.shift));
        self.fill(
            t,
            sel,
            Mode::Consistent,
            coef,
            &xl,
            &v,
            &p,
            rate_bc(stage.part),
        )?;
        Ok(self.jac.as_ref().expect("kept"))
    }

    fn transposed_jacobian(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        x: &Vector<T>,
    ) -> Result<&CsrMat<T>> {
        self.jacobian(t, stage, x)?;
        Ok(self.transposes(false)?.0)
    }

    fn dual_transposed_jacobians(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        tan: Tangent<'_, T>,
        x: &Vector<T>,
        dx: &Vector<T>,
    ) -> Result<(&CsrMat<T>, &CsrMat<T>)> {
        #[cfg(feature = "cuda")]
        {
            let ta = stage_args(t, stage.part, stage.shift, stage.z);
            let coef = [1.0, stage.shift];
            if self.dual_jacobians_device(t, ta, coef, (x, dx), tan.dz, tan.dp)? {
                let (jt, jdt) = self.transposes(true)?;
                return Ok((jt, jdt.expect("dual")));
            }
        }
        let (xl, dxl) = (self.ghost(x)?, self.ghost(dx)?);
        let z = self.ghost(stage.z)?;
        let dz = match tan.dz {
            Some(dz) => Some(self.ghost(dz)?),
            None => None,
        };
        let xd = duals(&xl, Some(&dxl));
        let v = stage_rate(stage.shift, &xd, &duals(&z, dz.as_deref()));
        let p = Params::<Dual<T, 1>>::new(self.params).with_tangent(tan.dp);
        let (sel, coef) = (Some(stage.part), (1.0, stage.shift));
        self.fill(
            t,
            sel,
            Mode::Consistent,
            coef,
            &xd,
            &v,
            &p,
            rate_bc(stage.part),
        )?;
        let (jt, jdt) = self.transposes(true)?;
        Ok((jt, jdt.expect("dual")))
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
        let xd = duals(&self.ghost(x)?, None);
        let v = stage_rate(stage.shift, &xd, &duals(&self.ghost(stage.z)?, None));
        let w = w.host_view();
        let sel = (Some(stage.part), Mode::Consistent, rate_bc(stage.part));
        let sums = self.param_pass(
            t,
            sel,
            1,
            |k| (self.seeded(k), xd.clone(), v.clone()),
            |r, acc| {
                for (&wi, ri) in w.iter().zip(r) {
                    acc[0] += wi * ri.derivatives()[0];
                }
            },
        )?;
        for (m, s) in mu.iter_mut().zip(sums) {
            *m += alpha * s;
        }
        Ok(())
    }

    fn stage_param_dual(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        tan: Tangent<'_, T>,
        x: &Vector<T>,
        dx: &Vector<T>,
        alpha: f64,
        w: (&Vector<T>, &Vector<T>),
        mu: (&mut [f64], &mut [f64]),
    ) -> Result<()> {
        if self.params.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            let ta = stage_args(t, stage.part, stage.shift, stage.z);
            if let Some(sums) =
                self.param_second_device(t, ta, (x, dx), tan.dz, tan.dp, &[(w.0, w.1)])?
            {
                for k in 0..self.params.len() {
                    mu.0[k] += alpha * sums[2 * k];
                    mu.1[k] += alpha * sums[2 * k + 1];
                }
                return Ok(());
            }
        }
        let xd = duals(&self.ghost(x)?, Some(&self.ghost(dx)?));
        let dz = match tan.dz {
            Some(dz) => Some(self.ghost(dz)?),
            None => None,
        };
        let zd = duals(&self.ghost(stage.z)?, dz.as_deref());
        let v = stage_rate(stage.shift, &xd, &zd);
        let lift = |a: &[Dual<T, 1>]| a.iter().map(|&v| Dual::constant(v)).collect::<Vec<_>>();
        let (x2, v2) = (lift(&xd), lift(&v));
        let (w0, w1) = (w.0.host_view(), w.1.host_view());
        let dp: Vec<f64> = tan.dp.to_vec();
        let dp: &[f64] = &dp;
        let sel = (Some(stage.part), Mode::Consistent, rate_bc(stage.part));
        let sums = param_pass_dual(self, t, sel, dp, (&x2, &v2), |r, acc| {
            for ((&a, &b), ri) in w0.iter().zip(w1.iter()).zip(r) {
                let g = ri.derivatives()[0];
                acc[0] += a * g.value();
                acc[1] += b * g.value() + a * g.derivatives()[0];
            }
        })?;
        for k in 0..self.params.len() {
            mu.0[k] += alpha * sums[2 * k];
            mu.1[k] += alpha * sums[2 * k + 1];
        }
        Ok(())
    }

    fn mass_transposed(
        &mut self,
        t: f64,
        x: &Vector<T>,
        w: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        // The mass is symmetric: M^T w = M w.
        let (xl, wl) = (self.ghost(x)?, self.ghost(w)?);
        let p = Params::new(self.params);
        let r = self.residual(t, None, Mode::Consistent, &xl, &wl, &p, false);
        out.host_view_mut().copy_from_slice(&r);
        Ok(())
    }

    fn mass_transposed_tangent(
        &mut self,
        t: f64,
        x: &Vector<T>,
        dx: &Vector<T>,
        dp: &[f64],
        w: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        let xd = duals(&self.ghost(x)?, Some(&self.ghost(dx)?));
        let wd = duals(&self.ghost(w)?, None);
        let p = Params::<Dual<T, 1>>::new(self.params).with_tangent(dp);
        let r = self.residual(t, None, Mode::Consistent, &xd, &wd, &p, false);
        for (o, d) in out.host_view_mut().iter_mut().zip(tangents(&r)) {
            *o = d;
        }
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
        let (s, d) = self.slope(t, part, &xl)?;
        let sl = self.ghost(&s)?;
        // y = A^{-T} w, with A symmetric.
        let mut ys: Vec<Option<Vector<T>>> = Vec::with_capacity(w.len());
        for w in w {
            ys.push(match w {
                Some(w) => {
                    let mut y = x.duplicate();
                    self.mass_solve(d.as_deref(), &w.host_view(), &mut y)?;
                    Some(y)
                }
                None => None,
            });
        }
        let mode = self.mode();
        if let Some(xbar) = xbar {
            // xbar = -(dH/dx)^T y for H(x, s) = A(x) s - F(x).
            let p = Params::new(self.params);
            self.fill(t, Some(part), mode, (1.0, 0.0), &xl, &sl, &p, rate_bc(part))?;
            let jt = self.transposes(false)?.0;
            for (y, out) in ys.iter().zip(xbar.iter_mut()) {
                if let Some(y) = y {
                    jt.mult(y, out)?;
                    out.scale(-T::one());
                }
            }
        }
        if !mu.is_empty() && !self.params.is_empty() {
            let (xd, sd) = (duals(&xl, None), duals(&sl, None));
            let yl: Vec<Option<Vec<T>>> = ys
                .iter()
                .map(|y| y.as_ref().map(|y| y.host_view().to_vec()))
                .collect();
            let nc = w.len();
            let sums = self.param_pass(
                t,
                (Some(part), mode, rate_bc(part)),
                nc,
                |k| (self.seeded(k), xd.clone(), sd.clone()),
                |r, acc| {
                    for (c, y) in yl.iter().enumerate() {
                        if let Some(y) = y {
                            for (&yi, ri) in y.iter().zip(r) {
                                acc[c] += yi * ri.derivatives()[0];
                            }
                        }
                    }
                },
            )?;
            for (c, m) in mu.iter_mut().enumerate() {
                for (k, v) in m.iter_mut().enumerate() {
                    *v -= sums[k * nc + c];
                }
            }
        }
        Ok(())
    }

    fn slope_adjoint_dual(
        &mut self,
        t: f64,
        part: Part,
        dp: &[f64],
        x: &Vector<T>,
        dx: &Vector<T>,
        w: &[Option<&Vector<T>>],
        wd: &[Option<&Vector<T>>],
        xbar: Option<(&mut [Vector<T>], &mut [Vector<T>])>,
        mu: Option<(&mut [Vec<f64>], &mut [Vec<f64>])>,
    ) -> Result<()> {
        let (xl, dxl) = (self.ghost(x)?, self.ghost(dx)?);
        let (s, d) = self.slope(t, part, &xl)?;
        let sl = self.ghost(&s)?;
        let mut sdot = x.duplicate();
        self.slope_tangent(t, part, (&xl, &dxl), dp, (&sl, d.as_deref()), &mut sdot)?;
        let sdl = self.ghost(&sdot)?;
        let mode = self.mode();
        let pt = Params::<Dual<T, 1>>::new(self.params).with_tangent(dp);
        let xd = duals(&xl, Some(&dxl));
        // The lumped mass's tangent, for Adot y.
        let ddot: Option<Vec<T>> = d
            .as_ref()
            .map(|_| tangents(&self.lumped_diag(t, &xd, &pt)).collect());
        // y = A^{-1} w and ydot = A^{-1} (wd - Adot y).
        let mut ys: Vec<Option<(Vector<T>, Vector<T>)>> = Vec::with_capacity(w.len());
        for (c, w) in w.iter().enumerate() {
            let Some(w) = w else {
                ys.push(None);
                continue;
            };
            let mut y = x.duplicate();
            self.mass_solve(d.as_deref(), &w.host_view(), &mut y)?;
            let yl = self.ghost(&y)?;
            let ady: Vec<T> = match &ddot {
                Some(dd) => dd
                    .iter()
                    .zip(y.host_view().iter())
                    .map(|(&a, &b)| a * b)
                    .collect(),
                None => {
                    let r = self.residual(
                        t,
                        None,
                        Mode::Consistent,
                        &xd,
                        &duals(&yl, None),
                        &pt,
                        false,
                    );
                    tangents(&r).collect()
                }
            };
            let mut rhs: Vec<T> = ady.iter().map(|&v| -v).collect();
            if let Some(wd) = wd[c] {
                for (r, &v) in rhs.iter_mut().zip(wd.host_view().iter()) {
                    *r += v;
                }
            }
            let mut yd = x.duplicate();
            self.mass_solve(d.as_deref(), &rhs, &mut yd)?;
            ys.push(Some((y, yd)));
        }
        let sd = duals(&sl, Some(&sdl));
        if let Some((xb, xbd)) = xbar {
            #[cfg(feature = "cuda")]
            let done = {
                let ta = crate::device::TimeArgs {
                    t,
                    sel: sel_code(Some(part)),
                    c0: 0.0,
                    ra: 1.0,
                    rb: 0.0,
                    cbt: f64::from(u8::from(rate_bc(part))),
                    z: Some(&s),
                };
                self.dual_jacobians_device(t, ta, [1.0, 0.0], (x, dx), Some(&sdot), dp)?
            };
            #[cfg(not(feature = "cuda"))]
            let done = false;
            if !done {
                self.fill(
                    t,
                    Some(part),
                    mode,
                    (1.0, 0.0),
                    &xd,
                    &sd,
                    &pt,
                    rate_bc(part),
                )?;
            }
            let (jt, jdt) = self.transposes(true)?;
            let jdt = jdt.expect("dual");
            let mut tmp = x.duplicate();
            for (c, y) in ys.iter().enumerate() {
                let Some((y, yd)) = y else { continue };
                jt.mult(y, &mut xb[c])?;
                xb[c].scale(-T::one());
                jt.mult(yd, &mut xbd[c])?;
                jdt.mult(y, &mut tmp)?;
                xbd[c].axpy(T::one(), &tmp)?;
                xbd[c].scale(-T::one());
            }
        }
        if let Some((mu, hp)) = mu {
            if !self.params.is_empty() {
                let lift =
                    |a: &[Dual<T, 1>]| a.iter().map(|&v| Dual::constant(v)).collect::<Vec<_>>();
                let (x2, s2) = (lift(&xd), lift(&sd));
                let yl: Vec<Option<(Vec<T>, Vec<T>)>> = ys
                    .iter()
                    .map(|y| {
                        y.as_ref()
                            .map(|(a, b)| (a.host_view().to_vec(), b.host_view().to_vec()))
                    })
                    .collect();
                let nc = w.len();
                let dpv: Vec<f64> = dp.to_vec();
                #[cfg(feature = "cuda")]
                let dev = {
                    let present: Vec<usize> = (0..nc).filter(|&c| ys[c].is_some()).collect();
                    let ws: Vec<(&Vector<T>, &Vector<T>)> = present
                        .iter()
                        .map(|&c| {
                            let (y, yd) = ys[c].as_ref().expect("present");
                            (y, yd)
                        })
                        .collect();
                    let ta = crate::device::TimeArgs {
                        t,
                        sel: sel_code(Some(part)),
                        c0: 0.0,
                        ra: 1.0,
                        rb: 0.0,
                        cbt: f64::from(u8::from(rate_bc(part))),
                        z: Some(&s),
                    };
                    match self.param_second_device(t, ta, (x, dx), Some(&sdot), dp, &ws)? {
                        Some(small) => {
                            let np = self.params.len();
                            let mut full = vec![0.0; 2 * nc * np];
                            for k in 0..np {
                                for (i, &c) in present.iter().enumerate() {
                                    for o in 0..2 {
                                        full[k * 2 * nc + 2 * c + o] =
                                            small[k * 2 * present.len() + 2 * i + o];
                                    }
                                }
                            }
                            Some(full)
                        }
                        None => None,
                    }
                };
                #[cfg(not(feature = "cuda"))]
                let dev: Option<Vec<f64>> = None;
                let sums = match dev {
                    Some(v) => v,
                    None => param_pass_dual_m(
                        self,
                        t,
                        (Some(part), mode, rate_bc(part)),
                        &dpv,
                        (&x2, &s2),
                        2 * nc,
                        |r, acc| {
                            for (c, y) in yl.iter().enumerate() {
                                if let Some((y, yd)) = y {
                                    for ((&a, &b), ri) in y.iter().zip(yd.iter()).zip(r) {
                                        let g = ri.derivatives()[0];
                                        acc[2 * c] += a * g.value();
                                        acc[2 * c + 1] += b * g.value() + a * g.derivatives()[0];
                                    }
                                }
                            }
                        },
                    )?,
                };
                for c in 0..nc {
                    for k in 0..self.params.len() {
                        mu[c][k] -= sums[k * 2 * nc + 2 * c];
                        hp[c][k] -= sums[k * 2 * nc + 2 * c + 1];
                    }
                }
            }
        }
        Ok(())
    }
}

/// Nested dual numbers: tangents inside, a seeded parameter outside.
type Dual2<T> = Dual<Dual<T, 1>, 1>;

/// [`FeOde::param_pass`] with `p_k` seeded in the outer dual number and the tangents `dp` in the
/// inner one, on the fixed inputs `(x, v)`, two sums per parameter.
fn param_pass_dual<T: RealScalar, M: FeTimeModel<C, D>, const C: usize, const D: usize>(
    ode: &FeOde<'_, T, M, C, D>,
    t: f64,
    sel: (Sel, Mode, bool),
    dp: &[f64],
    xv: (&[Dual2<T>], &[Dual2<T>]),
    add: impl FnMut(&[Dual2<T>], &mut [T]),
) -> Result<Vec<f64>> {
    param_pass_dual_m(ode, t, sel, dp, xv, 2, add)
}

/// [`param_pass_dual`] with `m` sums per parameter.
fn param_pass_dual_m<T: RealScalar, M: FeTimeModel<C, D>, const C: usize, const D: usize>(
    ode: &FeOde<'_, T, M, C, D>,
    t: f64,
    (sel, mode, rate_bc): (Sel, Mode, bool),
    dp: &[f64],
    (x, v): (&[Dual2<T>], &[Dual2<T>]),
    m: usize,
    mut add: impl FnMut(&[Dual2<T>], &mut [T]),
) -> Result<Vec<f64>> {
    let np = ode.params.len();
    let mut sums = vec![0.0; m * np];
    let mut acc = vec![T::zero(); m];
    for k in 0..np {
        let inner = Dual::new(T::from_f64(ode.params[k]), [T::from_f64(dp[k])]);
        let p = Params::with_seed(ode.params, k, Dual::variable(inner, 0)).with_tangent(dp);
        let r = ode.residual(t, sel, mode, x, v, &p, rate_bc);
        acc.fill(T::zero());
        add(&r, &mut acc);
        for (s, a) in sums[k * m..(k + 1) * m].iter_mut().zip(&acc) {
            *s = a.to_f64();
        }
    }
    ode.space
        .layout()
        .comm()
        .all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
    Ok(sums)
}

impl<T: RealScalar, M: FeTimeModel<C, D>, I: FeCost<C, D>, const C: usize, const D: usize>
    TimeCost<T, I> for FeOde<'_, T, M, C, D>
{
    fn costs(&self, cost: &I) -> usize {
        cost.costs()
    }

    fn parts(&self, _cost: &I) -> (bool, bool) {
        (I::INTEGRAND, I::TERMINAL)
    }

    fn cost_add(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        w: f64,
        value: &mut [f64],
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(mut d) = self.cost_device(cost, t, x)? {
            let _e = log_event!("FECostAdd");
            let mut sums = d.cost_sums(self.space, x, (t, terminal), cost.costs())?;
            drop(d);
            x.comm().all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
            for (o, s) in value.iter_mut().zip(sums) {
                *o += w * s;
            }
            return Ok(());
        }
        let xl = self.ghost(x)?;
        let p = Params::new(self.params);
        let mut sums: Vec<f64> = self
            .cost_sums(cost, terminal, t, &xl, &p)
            .into_iter()
            .map(|v| v.to_f64())
            .collect();
        x.comm().all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
        for (o, s) in value.iter_mut().zip(sums) {
            *o += w * s;
        }
        Ok(())
    }

    fn cost_gradients(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        grads: &mut [Vector<T>],
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if grads.iter().all(|g| g.device_ptr().is_some()) {
            if let Some(mut d) = self.cost_device(cost, t, x)? {
                let _e = log_event!("FECostGrad");
                for (j, g) in grads.iter_mut().enumerate() {
                    let ta = crate::device::TimeArgs {
                        t,
                        sel: (2 * j + terminal as usize) as u32,
                        c0: 0.0,
                        ra: 0.0,
                        rb: 0.0,
                        cbt: 0.0,
                        z: None,
                    };
                    d.residual(self.space, x, g, Some(&ta))?;
                }
                return Ok(());
            }
        }
        let xl = self.ghost(x)?;
        let p = Params::new(self.params);
        let g = self.cost_grads_any(cost, terminal, t, &xl, &p)?;
        for (out, g) in grads.iter_mut().zip(g) {
            out.host_view_mut().copy_from_slice(&g);
        }
        Ok(())
    }

    fn cost_param_add(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        w: f64,
        mu: &mut [Vec<f64>],
    ) -> Result<()> {
        let (np, nc) = (self.params.len(), cost.costs());
        if np == 0 || mu.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if !self.bc_depends(t, None, true) {
            if let Some(mut d) = self.cost_device(cost, t, x)? {
                let _e = log_event!("FECostParam");
                let mut sums = d.cost_sums_param(self.space, x, (t, terminal), nc)?;
                drop(d);
                x.comm().all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
                for (c, m) in mu.iter_mut().enumerate() {
                    for (k, v) in m.iter_mut().enumerate() {
                        *v += w * sums[c * np + k];
                    }
                }
                return Ok(());
            }
        }
        let xd = duals(&self.ghost(x)?, None);
        let mut sums = vec![0.0; np * nc];
        for k in 0..np {
            let s = self.cost_sums(cost, terminal, t, &xd, &self.seeded(k));
            for (c, v) in s.iter().enumerate() {
                sums[c * np + k] = v.derivatives()[0].to_f64();
            }
        }
        x.comm().all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
        for (c, m) in mu.iter_mut().enumerate() {
            for (k, v) in m.iter_mut().enumerate() {
                *v += w * sums[c * np + k];
            }
        }
        Ok(())
    }

    fn cost_gradients_dual(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        dx: &Vector<T>,
        dp: &[f64],
        (grads, gdots): (&mut [Vector<T>], &mut [Vector<T>]),
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if grads
            .iter()
            .chain(gdots.iter())
            .all(|g| g.device_ptr().is_some())
            && dx.device_ptr().is_some()
            && !self.bc_depends(t, Some(dp), false)
        {
            if let Some(mut d) = self.cost_device(cost, t, x)? {
                let _e = log_event!("FECostGradDual");
                for (j, (g, gd)) in grads.iter_mut().zip(gdots.iter_mut()).enumerate() {
                    let ta = crate::device::TimeArgs {
                        t,
                        sel: (2 * j + terminal as usize) as u32,
                        c0: 0.0,
                        ra: 0.0,
                        rb: 0.0,
                        cbt: 0.0,
                        z: None,
                    };
                    d.residual_dual(self.space, (x, dx), (g, gd), &ta, dp)?;
                }
                return Ok(());
            }
        }
        let xd = duals(&self.ghost(x)?, Some(&self.ghost(dx)?));
        let p = Params::<Dual<T, 1>>::new(self.params).with_tangent(dp);
        let g = self.cost_grads_any(cost, terminal, t, &xd, &p)?;
        for ((out, outd), g) in grads.iter_mut().zip(gdots.iter_mut()).zip(g) {
            for ((o, od), v) in out
                .host_view_mut()
                .iter_mut()
                .zip(outd.host_view_mut().iter_mut())
                .zip(g)
            {
                (*o, *od) = (v.value(), v.derivatives()[0]);
            }
        }
        Ok(())
    }

    fn cost_param_dual(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        dx: &Vector<T>,
        dp: &[f64],
        w: f64,
        mu: (&mut [Vec<f64>], &mut [Vec<f64>]),
    ) -> Result<()> {
        let (np, nc) = (self.params.len(), cost.costs());
        if np == 0 || mu.0.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if dx.device_ptr().is_some() && !self.bc_depends(t, Some(dp), true) {
            if let Some(mut d) = self.cost_device(cost, t, x)? {
                let _e = log_event!("FECostParamDual");
                let mut sums =
                    d.cost_sums_param_dual(self.space, (x, dx), dp, (t, terminal), nc)?;
                drop(d);
                x.comm().all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
                for c in 0..nc {
                    for k in 0..np {
                        mu.0[c][k] += w * sums[(c * np + k) * 2];
                        mu.1[c][k] += w * sums[(c * np + k) * 2 + 1];
                    }
                }
                return Ok(());
            }
        }
        let xd = duals(&self.ghost(x)?, Some(&self.ghost(dx)?));
        let x2: Vec<Dual<Dual<T, 1>, 1>> = xd.iter().map(|&v| Dual::constant(v)).collect();
        let mut sums = vec![0.0; 2 * np * nc];
        for k in 0..np {
            let inner = Dual::new(T::from_f64(self.params[k]), [T::from_f64(dp[k])]);
            let p = Params::with_seed(self.params, k, Dual::variable(inner, 0)).with_tangent(dp);
            let s = self.cost_sums(cost, terminal, t, &x2, &p);
            for (c, v) in s.iter().enumerate() {
                let g = v.derivatives()[0];
                sums[(c * np + k) * 2] = g.value().to_f64();
                sums[(c * np + k) * 2 + 1] = g.derivatives()[0].to_f64();
            }
        }
        x.comm().all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
        for c in 0..nc {
            for k in 0..np {
                mu.0[c][k] += w * sums[(c * np + k) * 2];
                mu.1[c][k] += w * sums[(c * np + k) * 2 + 1];
            }
        }
        Ok(())
    }
}

/// An implicit stage as a nonlinear problem, which fills the problem's own matrix.
struct StageFn<'p, 'a, T: RealScalar, M, const C: usize, const D: usize> {
    ode: &'p mut FeOde<'a, T, M, C, D>,
    t: f64,
    part: Part,
    shift: f64,
    // The stage's base, ghosted on the host unless the device runs the model.
    z: Vec<T>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    zv: &'p Vector<T>,
}

impl<T: RealScalar, M: FeTimeModel<C, D>, const C: usize, const D: usize> NonlinearProblem<T>
    for StageFn<'_, '_, T, M, C, D>
{
    fn layout(&self) -> &Arc<Layout> {
        self.ode.space.layout()
    }

    fn near_null_space(&self) -> Option<oxpetsc_ksp::NullSpace<T>> {
        self.ode.space.near_null_space().ok()
    }

    fn splits(&self) -> Option<Vec<oxpetsc_ksp::Split>> {
        self.ode.space.splits(&[])
    }

    fn hierarchy(&self) -> Option<Arc<dyn oxpetsc_ksp::mg::Hierarchy<T>>> {
        crate::levels::hierarchy(self.ode.space)
    }

    fn residual(&self, x: &Vector<T>, f: &mut Vector<T>) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(mut d) = self.ode.device(self.t)? {
            let _e = log_event!("FEResidual");
            let ta = stage_args(self.t, self.part, self.shift, self.zv);
            return d.residual(self.ode.space, x, f, Some(&ta));
        }
        let xl = self.ode.ghost(x)?;
        let v = stage_rate(self.shift, &xl, &self.z);
        let p = Params::new(self.ode.params);
        let r = self.ode.residual(
            self.t,
            Some(self.part),
            Mode::Consistent,
            &xl,
            &v,
            &p,
            rate_bc(self.part),
        );
        f.host_view_mut().copy_from_slice(&r);
        Ok(())
    }

    fn matrix(&self) -> Option<&CsrMat<T>> {
        self.ode.jac.as_ref()
    }

    fn jacobian(&mut self, x: &Vector<T>) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            let stage = Stage {
                part: self.part,
                shift: self.shift,
                z: self.zv,
            };
            if self.ode.stage_jacobian_device(self.t, stage, x)? {
                return Ok(());
            }
        }
        let xl = self.ode.ghost(x)?;
        let v = stage_rate(self.shift, &xl, &self.z);
        let p = Params::new(self.ode.params);
        let (sel, coef) = (Some(self.part), (1.0, self.shift));
        self.ode.fill(
            self.t,
            sel,
            Mode::Consistent,
            coef,
            &xl,
            &v,
            &p,
            rate_bc(self.part),
        )
    }

    fn coloring(&self) -> Option<Vec<u32>> {
        cell::coloring(self.ode.jac.as_ref()?)
    }

    fn product(&self, x: &Vector<T>, a: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let _e = log_event!("MatMultAD");
        #[cfg(feature = "cuda")]
        if let Some(mut d) = self.ode.device(self.t)? {
            let ta = stage_args(self.t, self.part, self.shift, self.zv);
            return d.product(self.ode.space, x, a, y, Some(&ta));
        }
        let xd = duals(&self.ode.ghost(x)?, Some(&self.ode.ghost(a)?));
        let zd = duals(&self.z, None);
        let v = stage_rate(self.shift, &xd, &zd);
        let p = Params::new(self.ode.params);
        let r = self.ode.residual(
            self.t,
            Some(self.part),
            Mode::Consistent,
            &xd,
            &v,
            &p,
            rate_bc(self.part),
        );
        for (o, d) in y.host_view_mut().iter_mut().zip(tangents(&r)) {
            *o = d;
        }
        Ok(())
    }
}

impl<T: RealScalar, M, const C: usize, const D: usize> std::fmt::Debug for FeOde<'_, T, M, C, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeOde")
            .field("components", &C)
            .field("dim", &D)
            .field("params", &self.params)
            .field("lumped", &self.lumped)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testmesh::cube;
    use crate::{FacetPoint, SpaceBuilder};
    use oxpetsc_core::{Comm, Scalar};
    use oxpetsc_ts::{HessianProduct, Ts};
    use oxpetsc_vec::NormType;

    /// The heat equation with the solution `2 t + |x|^2`.
    struct Heat;
    impl FeTimeModel<1, 2> for Heat {
        fn eval<S: Scalar>(
            &self,
            _t: f64,
            p: &QuadPoint<S, 1, 2>,
            _: &Params<S>,
            eq: &mut FeTerms<S, 1, 2>,
        ) {
            eq.stiff.f0 = [S::from_f64(-2.0)];
            eq.stiff.f1 = [p.grad[0].map(|g| -g)];
        }
        fn dirichlet<S: Scalar>(&self, _: &str, t: S, x: &[S; 2], _: &Params<S>) -> [S; 1] {
            [S::from_f64(2.0) * t + x[0] * x[0] + x[1] * x[1]]
        }
    }

    fn options(opts: &str) -> Options {
        let options = Options::new();
        options.parse_str(&format!(
            "-ts_time_step 0.02 -ts_max_time 0.1 -ts_adapt_type none -snes_rtol 1e-13 \
             -snes_atol 1e-14 -ksp_rtol 1e-14 -pc_type ilu -mass_ksp_type cg \
             -mass_pc_type jacobi -mass_ksp_rtol 1e-14 {opts}"
        ));
        options
    }

    const METHODS: [&str; 6] = [
        "-ts_type beuler",
        "-ts_type cn",
        "-ts_type rk -ts_rk_type 3bs",
        "-ts_type arkimex -ts_arkimex_type 2e",
        "-ts_type bdf -ts_bdf_order 2",
        "-ts_type rk -ts_rk_type 4",
    ];

    #[test]
    fn p2_heat_solutions_are_exact() {
        let comm = Comm::serial();
        let mesh = cube(2, 3);
        let space = SpaceBuilder::new(&mesh)
            .degree(2)
            .dirichlet_boundary()
            .build()
            .unwrap();
        let exact = |t: f64| move |x: &[f64]| vec![2.0 * t + x[0] * x[0] + x[1] * x[1]];
        for opts in METHODS {
            // Explicit methods need steps within their stability limit.
            let small = if opts.contains("rk") {
                "-ts_time_step 0.001 -ts_max_time 0.004"
            } else {
                ""
            };
            let options = options(&format!("{opts} {small}"));
            let mut ts = Ts::<f64>::new(&comm);
            ts.set_from_options(&options).unwrap();
            let mut ode = FeOde::new(&space, &Heat, &[]).unwrap();
            ode.set_from_options(&options).unwrap();
            let mut u = space.global_vector::<f64>();
            space.interpolate(exact(0.0), &mut u).unwrap();
            let info = ts.solve(&mut ode, &mut u).unwrap();
            let err = ode.l2_error(info.time, &u, exact(info.time)).unwrap();
            assert!(err < 1e-11, "{opts}: error {err:e}");
        }
    }

    /// A Brusselator with diffusion, `p = [a, b]`: nonlinear mass, diffusion, reaction, and
    /// boundary terms, and Dirichlet values that move with time and `a`.
    struct Bruss;
    impl FeTimeModel<2, 2> for Bruss {
        fn eval<S: Scalar>(
            &self,
            _t: f64,
            q: &QuadPoint<S, 2, 2>,
            p: &Params<S>,
            eq: &mut FeTerms<S, 2, 2>,
        ) {
            let c = S::from_f64;
            let [u, v] = q.u;
            let (a, b) = (p.global(0), p.global(1));
            let k0 = c(0.05) * (S::one() + u * u);
            eq.stiff.f1 = [q.grad[0].map(|g| -k0 * g), q.grad[1].map(|g| -c(0.05) * g)];
            eq.nonstiff.f0 = [a - (b + S::one()) * u + u * u * v, b * u - u * u * v];
            eq.mass = [S::one() + c(0.5) * u * u, c(2.0)];
        }
        fn dirichlet<S: Scalar>(&self, _: &str, t: S, x: &[S; 2], p: &Params<S>) -> [S; 2] {
            let c = S::from_f64;
            [
                S::one() + c(0.1) * p.global(0) * t + c(0.1) * x[1],
                c(3.0) + t.sin(),
            ]
        }
        fn boundary<S: Scalar>(
            &self,
            _: &str,
            _t: f64,
            f: &FacetPoint<S, 2, 2>,
            p: &Params<S>,
            eq: &mut FeTerms<S, 2, 2>,
        ) {
            let c = S::from_f64;
            eq.stiff.f0 = [-c(0.1) * (f.u[0] * f.u[1] - p.global(1)), S::zero()];
        }
    }

    /// `∫ b u^2 dx` at the end and `∫∫ u v + a v^2 / 100 dx dt`.
    struct Objective;
    impl FeCost<2, 2> for Objective {
        fn costs(&self) -> usize {
            1
        }
        fn integrand<S: Scalar>(
            &self,
            _t: f64,
            q: &QuadPoint<S, 2, 2>,
            p: &Params<S>,
            r: &mut [S],
        ) {
            let [u, v] = q.u;
            r[0] = u * v + S::from_f64(0.01) * p.global(0) * v * v;
        }
        fn terminal<S: Scalar>(
            &self,
            _t: f64,
            q: &QuadPoint<S, 2, 2>,
            p: &Params<S>,
            phi: &mut [S],
        ) {
            phi[0] = p.global(1) * q.u[0] * q.u[0];
        }
    }

    /// The final state, cost, gradient, and with a direction the Hessian product and tangent.
    type Run = (
        Vector<f64>,
        f64,
        Vector<f64>,
        Vec<f64>,
        Option<(Vector<f64>, Vec<f64>, Vector<f64>)>,
    );

    #[allow(clippy::too_many_arguments)]
    fn run(
        space: &Space<'_>,
        options: &Options,
        lumped: bool,
        u0: &Vector<f64>,
        p: &[f64],
        dir: Option<(&Vector<f64>, &[f64])>,
    ) -> Run {
        let mut ts = Ts::<f64>::new(space.layout().comm());
        ts.set_from_options(options).unwrap();
        let mut ode = FeOde::new(space, &Bruss, p).unwrap();
        ode.set_from_options(options).unwrap();
        ode.lump_mass(lumped);
        let mut u = u0.clone();
        let mut rec = ts.solve_recorded(&mut ode, &mut u).unwrap();
        let mut lambda = [u0.duplicate()];
        let mut mu = vec![vec![0.0; 2]];
        let mut j = [0.0];
        let second = match dir {
            Some((du0, dp)) => {
                let mut hu = [u0.duplicate()];
                let mut hp = vec![vec![0.0; 2]];
                let hv = HessianProduct {
                    du0,
                    dp,
                    hu: &mut hu,
                    hp: &mut hp,
                };
                rec.hessian_product_with_cost(&Objective, &mut lambda, &mut mu, &mut j, hv)
                    .unwrap();
                let mut du = u0.duplicate();
                rec.tangent(du0, dp, &mut du).unwrap();
                let [hu] = hu;
                Some((hu, hp.remove(0), du))
            }
            None => {
                rec.adjoint_with_cost(&Objective, &mut lambda, &mut mu, &mut j)
                    .unwrap();
                None
            }
        };
        let [l] = lambda;
        (u, j[0], l, mu.remove(0), second)
    }

    /// Gradients, Hessian products, and tangents of every family of integrators on a mesh
    /// match central differences.
    #[test]
    fn derivatives_match_central_differences() {
        let mesh = cube(2, 3);
        let space = SpaceBuilder::new(&mesh)
            .components(2)
            .dirichlet("left")
            .natural("right")
            .build()
            .unwrap();
        let mut u0 = space.global_vector::<f64>();
        space
            .interpolate(
                |x| {
                    vec![
                        1.0 + 0.5 * (3.0 * x[0] + x[1]).sin(),
                        3.0 + 0.2 * (2.0 * x[1]).cos(),
                    ]
                },
                &mut u0,
            )
            .unwrap();
        let mut du = space.global_vector::<f64>();
        space
            .interpolate(
                |x| {
                    vec![
                        0.1 * (5.0 * x[0] + 2.0 * x[1]).cos(),
                        0.05 * (4.0 * x[1] - x[0]).sin(),
                    ]
                },
                &mut du,
            )
            .unwrap();
        let (p0, dp) = ([1.0, 3.0], [0.3, -0.2]);
        let cases = METHODS
            .iter()
            .map(|m| (*m, false))
            .chain([("-ts_type rk -ts_rk_type 4", true)]);
        for (opts, lumped) in cases {
            let options = options(opts);
            let (_, _, l, mu, second) = run(&space, &options, lumped, &u0, &p0, Some((&du, &dp)));
            let (hu, hp, tan) = second.unwrap();
            let h = 1e-5;
            let shifted = |s: f64| {
                let mut u = u0.clone();
                u.axpy(s * h, &du).unwrap();
                let p = [p0[0] + s * h * dp[0], p0[1] + s * h * dp[1]];
                run(&space, &options, lumped, &u, &p, None)
            };
            let (up, jp, lp, mp, _) = shifted(1.0);
            let (um, jm, lm, mm, _) = shifted(-1.0);
            // The gradient along the direction.
            let fd = (jp - jm) / (2.0 * h);
            let ad = l.dot(&du).unwrap() + mu[0] * dp[0] + mu[1] * dp[1];
            assert!(
                (fd - ad).abs() < 1e-7 * fd.abs().max(1.0),
                "{opts} lumped {lumped}: gradient {ad} fd {fd}"
            );
            // The Hessian product.
            let mut fu = lp.clone();
            fu.axpy(-1.0, &lm).unwrap();
            fu.scale(1.0 / (2.0 * h));
            fu.axpy(-1.0, &hu).unwrap();
            let err = fu.norm(NormType::Infinity).unwrap() / hu.norm(NormType::Infinity).unwrap();
            assert!(err < 1e-6, "{opts} lumped {lumped}: hu differs by {err:e}");
            for k in 0..2 {
                let f = (mp[k] - mm[k]) / (2.0 * h);
                assert!(
                    (f - hp[k]).abs() < 1e-6 * f.abs().max(1.0),
                    "{opts} lumped {lumped}: hp[{k}] {} fd {f}",
                    hp[k]
                );
            }
            // The tangent of the final state.
            let mut fdu = up.clone();
            fdu.axpy(-1.0, &um).unwrap();
            fdu.scale(1.0 / (2.0 * h));
            fdu.axpy(-1.0, &tan).unwrap();
            let err = fdu.norm(NormType::Infinity).unwrap() / tan.norm(NormType::Infinity).unwrap();
            assert!(
                err < 1e-6,
                "{opts} lumped {lumped}: tangent differs by {err:e}"
            );
        }
    }

    /// Stage and adjoint solves split a space's named fields as the options say.
    #[test]
    fn stage_solves_split_named_fields() {
        let mesh = cube(2, 3);
        let space = SpaceBuilder::new(&mesh)
            .field("u", 1, 1)
            .field("v", 1, 1)
            .dirichlet("left")
            .natural("right")
            .build()
            .unwrap();
        let mut u0 = space.global_vector::<f64>();
        space
            .interpolate(|x| vec![1.0 + 0.5 * x[0], 3.0 - x[1]], &mut u0)
            .unwrap();
        let split = "-ksp_type fgmres -pc_type fieldsplit -pc_fieldsplit_type multiplicative \
                     -fieldsplit_u_pc_type ilu -fieldsplit_v_ksp_type gmres \
                     -fieldsplit_v_ksp_rtol 1e-14 -fieldsplit_v_pc_type jacobi";
        for method in ["-ts_type beuler", "-ts_type arkimex -ts_arkimex_type 2e"] {
            let (u, j, l, mu, _) = run(&space, &options(method), false, &u0, &[1.0, 3.0], None);
            let opts = options(&format!("{method} {split}"));
            let (su, sj, sl, smu, _) = run(&space, &opts, false, &u0, &[1.0, 3.0], None);
            let diff = |a: &Vector<f64>, b: &Vector<f64>| {
                let mut d = a.clone();
                d.axpy(-1.0, b).unwrap();
                d.norm(NormType::Infinity).unwrap() / b.norm(NormType::Infinity).unwrap()
            };
            assert!(diff(&su, &u) < 1e-11, "{method}: state");
            assert!(diff(&sl, &l) < 1e-10, "{method}: gradient");
            assert!((sj - j).abs() < 1e-11 * j.abs(), "{method}: cost");
            for k in 0..2 {
                assert!(
                    (smu[k] - mu[k]).abs() < 1e-10 * mu[k].abs().max(1.0),
                    "{method}"
                );
            }
        }
        // Without named fields there is nothing to split.
        let plain = SpaceBuilder::new(&mesh)
            .components(2)
            .dirichlet("left")
            .build()
            .unwrap();
        let mut ts = Ts::<f64>::new(plain.layout().comm());
        let options = options(&format!("-ts_type beuler {split}"));
        ts.set_from_options(&options).unwrap();
        let mut ode = FeOde::new(&plain, &Bruss, &[1.0, 3.0]).unwrap();
        let mut u = plain.global_vector::<f64>();
        let e = ts.solve(&mut ode, &mut u).unwrap_err();
        assert!(e.to_string().contains("fieldsplit needs the fields"), "{e}");
    }
}
