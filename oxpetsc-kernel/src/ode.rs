//! A [`Model`] at one time as a [`PointFunction`], for the integrators on the host and the GPU.

use crate::{
    Cost, Dual, GlobalIndex, Model, Params, Part, Patch, PointFunction, RealScalar, Scalar, Terms,
};

/// What an [`OdeFn`] computes from the model's terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdeKind {
    /// The slope `terms / m` of the selected terms, zero where `m = 0`.
    Slope(Part),
    /// `m(x) shift (x - z) - terms(x)`, the residual of an implicit stage.
    Stage(Part),
    /// The mass.
    Mass,
}

/// The inputs of an [`OdeFn`] besides the model, as plain data that GPU code reads: the host
/// fills them with pointers into its arrays or into device memory.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct OdeArgs<R> {
    /// The time.
    pub t: f64,
    /// The shift of a stage.
    pub shift: f64,
    /// 0 for a slope, 1 for a stage, 2 for the mass.
    pub kind: u32,
    /// 0, 1, or 2 for the full, stiff, or nonstiff part.
    pub part: u32,
    /// The parameters and their number.
    pub params: *const f64,
    /// The number of parameters.
    pub nparams: u64,
    /// The stage's `z`, `D` values per owned point, or null.
    pub z: *const R,
    /// The tangent of `z`, or null.
    pub dz: *const R,
    /// The tangents of the parameters, or null.
    pub dp: *const f64,
    /// The first owned point and the owned box's size.
    pub owned: [GlobalIndex; 6],
}

impl<R> OdeArgs<R> {
    /// The arguments of `kind` at time `t` with `shift`; the pointers start null.
    pub fn new(t: f64, shift: f64, kind: OdeKind, owned: [GlobalIndex; 6]) -> Self {
        let (kind, part) = match kind {
            OdeKind::Slope(p) => (0, p as u32),
            OdeKind::Stage(p) => (1, p as u32),
            OdeKind::Mass => (2, 0),
        };
        OdeArgs {
            t,
            shift,
            kind,
            part,
            params: core::ptr::null(),
            nparams: 0,
            z: core::ptr::null(),
            dz: core::ptr::null(),
            dp: core::ptr::null(),
            owned,
        }
    }
}

/// A [`Model`] and the [`OdeArgs`] of one evaluation, as a point function. `R` is the type of
/// the vectors `z` and `dz` hold.
///
/// On the host `M` is a reference to the model; the GPU's copy holds the model itself, which
/// `oxpetsc_build::ode_models` compiles, so it must be plain data.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct OdeFn<M, R> {
    /// The model.
    pub model: M,
    /// The inputs of the evaluation.
    pub args: OdeArgs<R>,
}

impl<M, R: RealScalar> OdeFn<M, R> {
    /// # Safety
    ///
    /// The pointers of `args` must stay valid for every use: `params` for `nparams` values, and
    /// `z` and `dz` (if not null) for `D` values per owned point, `dp` for `nparams`.
    pub unsafe fn new(model: M, args: OdeArgs<R>) -> Self {
        OdeFn { model, args }
    }

    /// The parameters, with their tangents if any.
    #[inline(always)]
    pub fn params<S: Scalar>(&self) -> Params<'_, S> {
        let a = &self.args;
        // SAFETY: by `new`'s contract.
        let p = Params::new(unsafe { core::slice::from_raw_parts(a.params, a.nparams as usize) });
        if a.dp.is_null() {
            p
        } else {
            // SAFETY: by `new`'s contract.
            p.with_tangent(unsafe { core::slice::from_raw_parts(a.dp, a.nparams as usize) })
        }
    }

    /// The position of the patch's point among the owned points.
    #[inline(always)]
    fn index<S, const D: usize>(&self, x: &Patch<S, D>) -> usize {
        let o = &self.args.owned;
        (((x.k() - o[2]) as usize * o[4] as usize + (x.j() - o[1]) as usize) * o[3] as usize)
            + (x.i() - o[0]) as usize
    }
}

impl<M, R: RealScalar> OdeFn<M, R> {
    /// The values at the point of `x` with parameters `p`, which may differ from the stored
    /// ones by a seed.
    #[inline(always)]
    pub fn value<S: Scalar, const D: usize>(&self, x: &Patch<S, D>, p: &Params<S>) -> [S; D]
    where
        M: Model<D>,
    {
        let a = &self.args;
        let mut eq = Terms::new();
        self.model.eval(a.t, x, p, &mut eq);
        let part = match a.part {
            0 => Part::Full,
            1 => Part::Stiff,
            _ => Part::Nonstiff,
        };
        match a.kind {
            0 => {
                let f = part.of(&eq);
                core::array::from_fn(|c| {
                    // Algebraic components get slope 0, as in PETSc's TSARKIMEX.
                    if eq.mass[c] == S::zero() {
                        S::zero()
                    } else {
                        f[c] / eq.mass[c]
                    }
                })
            }
            1 => {
                let n = self.index(x);
                let f = part.of(&eq);
                let u = x.center();
                let (lo, hi) = (S::from_f64(-a.shift), S::from_f64(a.shift));
                core::array::from_fn(|c| {
                    let i = n * D + c;
                    // SAFETY: z and dz hold D values per owned point, by `new`'s contract.
                    let z = unsafe { (*a.z.add(i)).to_f64() };
                    let z = if a.dz.is_null() {
                        S::from_f64(z)
                    } else {
                        // SAFETY: as for z.
                        S::from_tangent(z, unsafe { (*a.dz.add(i)).to_f64() })
                    };
                    // Ydot = -shift z + shift x, in the order PETSc forms it.
                    eq.mass[c] * (lo * z + hi * u[c]) - f[c]
                })
            }
            _ => eq.mass,
        }
    }
}

impl<M: Model<D>, R: RealScalar, const D: usize> PointFunction<D> for OdeFn<M, R> {
    #[inline(always)]
    fn eval<S: Scalar>(&self, x: &Patch<S, D>) -> [S; D] {
        self.value(x, &self.params())
    }

    fn flops(&self) -> f64 {
        self.model.flops()
    }
}

impl<M: Model<D>, const D: usize> Model<D> for &M {
    #[inline(always)]
    fn eval<S: Scalar>(&self, t: f64, u: &Patch<S, D>, p: &Params<S>, eq: &mut Terms<S, D>) {
        (**self).eval(t, u, p, eq);
    }

    fn flops(&self) -> f64 {
        (**self).flops()
    }
}

/// The most costs of one registered [`Cost`] on the GPU.
pub const MAX_DEVICE_COSTS: usize = 16;

/// The inputs of a [`CostFn`] besides the cost, as plain data that GPU code reads.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CostArgs {
    /// The time.
    pub t: f64,
    /// The parameters.
    pub params: *const f64,
    /// The tangents of the parameters, or null.
    pub dp: *const f64,
    /// The number of parameters.
    pub nparams: u64,
    /// The first cost of the window.
    pub c0: u64,
    /// Nonzero for the terminal terms in place of the integrands.
    pub terminal: u64,
}

/// The integrands `c0..c0 + D` of a [`Cost`] at one time, as a point function, zero past the
/// last cost. On the GPU `C` is the cost itself, plain data that `oxpetsc_build::costs`
/// compiles.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CostFn<C> {
    /// The cost.
    pub cost: C,
    /// The inputs of the evaluation.
    pub args: CostArgs,
}

impl<C> CostFn<C> {
    /// The parameters and their tangents as the host set them.
    #[inline(always)]
    fn raw(&self) -> (&[f64], &[f64]) {
        let a = &self.args;
        // SAFETY: the pointers hold `nparams` values, by the host's contract.
        unsafe {
            (
                core::slice::from_raw_parts(a.params, a.nparams as usize),
                if a.dp.is_null() {
                    &[]
                } else {
                    core::slice::from_raw_parts(a.dp, a.nparams as usize)
                },
            )
        }
    }

    /// The values of the window at the point of `x` with parameters `p`.
    #[inline(always)]
    fn window<S: Scalar, const D: usize>(&self, x: &Patch<S, D>, p: &Params<S>) -> [S; D]
    where
        C: Cost<D>,
    {
        let mut r = [S::zero(); MAX_DEVICE_COSTS];
        let n = self.cost.costs().min(MAX_DEVICE_COSTS);
        if self.args.terminal != 0 {
            self.cost.terminal(self.args.t, x, p, &mut r[..n]);
        } else {
            self.cost.integrand(self.args.t, x, p, &mut r[..n]);
        }
        core::array::from_fn(|k| {
            r.get(self.args.c0 as usize + k)
                .copied()
                .unwrap_or(S::zero())
        })
    }
}

impl<C: Cost<D>, const D: usize> PointFunction<D> for CostFn<C> {
    #[inline(always)]
    fn eval<S: Scalar>(&self, x: &Patch<S, D>) -> [S; D] {
        let (p, dp) = self.raw();
        let p = Params::new(p);
        let p = if dp.is_empty() { p } else { p.with_tangent(dp) };
        self.window(x, &p)
    }
}

/// A function of the parameters whose derivative with respect to one parameter, and its
/// derivative along a tangent, the GPU computes on nested dual numbers.
pub trait SeededFn<const D: usize> {
    /// The values at the point of `x` with the parameter `k` seeded in the outer dual number
    /// and the tangents of the parameters in the inner one.
    fn seeded<R: RealScalar>(
        &self,
        x: &Patch<Dual<Dual<R, 1>, 1>, D>,
        k: usize,
    ) -> [Dual<Dual<R, 1>, 1>; D];
}

/// The parameters `p` with `p[k]` seeded in the outer dual number, and `dp` as tangents.
#[inline(always)]
fn seeded_params<'a, R: RealScalar>(
    p: &'a [f64],
    dp: &'a [f64],
    k: usize,
) -> Params<'a, Dual<Dual<R, 1>, 1>> {
    let inner = Dual::new(R::from_f64(p[k]), [R::from_f64(dp[k])]);
    Params::with_seed(p, k, Dual::variable(inner, 0)).with_tangent(dp)
}

impl<C: Cost<D>, const D: usize> SeededFn<D> for CostFn<C> {
    #[inline(always)]
    fn seeded<R: RealScalar>(
        &self,
        x: &Patch<Dual<Dual<R, 1>, 1>, D>,
        k: usize,
    ) -> [Dual<Dual<R, 1>, 1>; D] {
        let (p, dp) = self.raw();
        self.window(x, &seeded_params(p, dp, k))
    }
}

impl<M: Model<D>, Z: RealScalar, const D: usize> SeededFn<D> for OdeFn<M, Z> {
    #[inline(always)]
    fn seeded<R: RealScalar>(
        &self,
        x: &Patch<Dual<Dual<R, 1>, 1>, D>,
        k: usize,
    ) -> [Dual<Dual<R, 1>, 1>; D] {
        let a = &self.args;
        // SAFETY: by `OdeFn::new`'s contract, `params` and `dp` hold `nparams` values.
        let (p, dp) = unsafe {
            (
                core::slice::from_raw_parts(a.params, a.nparams as usize),
                core::slice::from_raw_parts(a.dp, a.nparams as usize),
            )
        };
        self.value(x, &seeded_params(p, dp, k))
    }
}
