//! A model on a grid bound to the time stepper: evaluations, Jacobians, transposed products, and
//! parameter derivatives.

use crate::model::{Cost, Model, Params, Part};
use crate::problem::{Fun, Stage, Tangent, TimeCost, TimeProblem};
use oxpetsc_core::{
    Dual, GlobalIndex, RealScalar, ReduceOp, Result, Scalar, bail, ensure, log_event,
};
use oxpetsc_dm::DeviceFun;
use oxpetsc_dm::{AdJacobian, AdProduct, Da, Patch, PointFunction, Region};
use oxpetsc_kernel::{CostArgs, CostFn, MAX_DEVICE_COSTS, OdeArgs, OdeFn, OdeKind};
use oxpetsc_ksp::Hierarchy;
use oxpetsc_mat::{CsrMat, Transposer};
use oxpetsc_snes::{JacobianMethod, NonlinearProblem, Snes, SnesInfo};
use oxpetsc_vec::{Layout, Vector};
use std::cell::{Cell, RefCell};
use std::sync::Arc;

/// What a point function computes from the model's terms.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind<'v, T> {
    /// The slope `terms / m` of the selected terms, zero where `m = 0`.
    Slope(Part),
    /// `m(x) shift (x - z) - terms(x)`, the residual of an implicit stage.
    Stage(Part, f64, &'v [T]),
    /// The mass.
    Mass,
    /// `Stage` with `z` in CUDA memory at this address.
    StageDev(Part, f64, u64),
}

/// Whether `x` is in CUDA memory.
fn is_device<T: RealScalar>(x: &Vector<T>) -> bool {
    #[cfg(feature = "cuda")]
    return x.device_ptr().is_some();
    #[cfg(not(feature = "cuda"))]
    {
        let _ = x;
        false
    }
}

/// The bytes of `OdeFn<M, T>` as 8-byte words: the model, then the arguments, as the kernels
/// of `export_ode_model!` lay out their function (the model inline, not by reference).
fn function_words<M, T: RealScalar>(model: &M, args: OdeArgs<T>) -> Vec<u64> {
    words_of(
        model,
        &args,
        std::mem::size_of::<OdeFn<M, T>>(),
        std::mem::offset_of!(OdeFn<M, T>, args),
    )
}

/// The bytes of a [`CostFn`] with `cost` and `args`, as 8-byte words.
fn cost_words<C>(cost: &C, args: CostArgs) -> Vec<u64> {
    words_of(
        cost,
        &args,
        std::mem::size_of::<CostFn<C>>(),
        std::mem::offset_of!(CostFn<C>, args),
    )
}

/// A `repr(C)` pair of `size` bytes with `first` at its start and `second` at `at`, as words.
fn words_of<A, B>(first: &A, second: &B, size: usize, at: usize) -> Vec<u64> {
    let mut bytes = vec![0u8; size.div_ceil(8) * 8];
    // SAFETY: both are plain data of the sizes copied, and both ranges lie in `bytes` by the
    // layout of the `repr(C)` pair.
    unsafe {
        std::ptr::copy_nonoverlapping(
            std::ptr::from_ref(first).cast::<u8>(),
            bytes.as_mut_ptr(),
            std::mem::size_of::<A>(),
        );
        std::ptr::copy_nonoverlapping(
            std::ptr::from_ref(second).cast::<u8>(),
            bytes.as_mut_ptr().add(at),
            std::mem::size_of::<B>(),
        );
    }
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_ne_bytes(c.try_into().expect("eight bytes")))
        .collect()
}

/// A model evaluation of one kind at one time, as a point function: an [`OdeFn`] over the
/// host's arrays, which live as long as `'v`.
pub(crate) struct PointFn<'a, 'v, M, T> {
    f: OdeFn<&'a M, T>,
    arrays: std::marker::PhantomData<&'v [T]>,
}

/// A [`Tangent`] with `dz` in host memory.
#[derive(Clone, Copy)]
struct Tan<'v, T> {
    dp: &'v [f64],
    dz: Option<&'v [T]>,
}

impl<'v, T: RealScalar> Tan<'v, T> {
    /// The tangent with `dz` in host memory: `dz` holds the copy of a vector in another space.
    fn of(t: Tangent<'v, T>, dz: &'v Option<oxpetsc_vec::HostView<'v, T>>) -> Self {
        Tan {
            dp: t.dp,
            dz: dz.as_deref(),
        }
    }
}

impl<'a, 'v, M, T: RealScalar> PointFn<'a, 'v, M, T> {
    fn new(
        model: &'a M,
        t: f64,
        params: &'a [f64],
        kind: Kind<'v, T>,
        tan: Option<Tan<'v, T>>,
        owned: Region,
    ) -> Self {
        let o = [
            owned.xs,
            owned.ys,
            owned.zs,
            owned.xm() as GlobalIndex,
            owned.ym() as GlobalIndex,
            owned.zm() as GlobalIndex,
        ];
        let mut args = match kind {
            Kind::Slope(part) => OdeArgs::new(t, 0.0, OdeKind::Slope(part), o),
            Kind::Stage(part, shift, z) => {
                let mut a = OdeArgs::new(t, shift, OdeKind::Stage(part), o);
                a.z = z.as_ptr();
                a
            }
            Kind::Mass => OdeArgs::new(t, 0.0, OdeKind::Mass, o),
            Kind::StageDev(..) => unreachable!("stages in CUDA memory run on the device"),
        };
        args.params = params.as_ptr();
        args.nparams = params.len() as u64;
        if let Some(tan) = tan {
            args.dp = tan.dp.as_ptr();
            if let Some(dz) = tan.dz {
                args.dz = dz.as_ptr();
            }
        }
        // SAFETY: the pointers are those of slices that live for 'a and 'v, which the point
        // function's type borrows; z and dz hold D values per owned point.
        let f = unsafe { OdeFn::new(model, args) };
        PointFn {
            f,
            arrays: std::marker::PhantomData,
        }
    }
}

impl<T: RealScalar, M> PointFn<'_, '_, M, T> {
    #[inline(always)]
    fn value<S: Scalar, const D: usize>(&self, x: &Patch<S, D>, p: &Params<S>) -> [S; D]
    where
        M: Model<D>,
    {
        self.f.value(x, p)
    }
}

impl<M: Model<D>, T: RealScalar, const D: usize> PointFunction<D> for PointFn<'_, '_, M, T> {
    #[inline(always)]
    fn eval<S: Scalar>(&self, x: &Patch<S, D>) -> [S; D] {
        self.f.eval(x)
    }

    fn flops(&self) -> f64 {
        PointFunction::<D>::flops(&self.f)
    }
}

/// Calls `f` with a zeroed buffer of `n` values, on the stack for a few costs.
#[inline(always)]
fn with_buffer<S: Scalar, R>(n: usize, f: impl FnOnce(&mut [S]) -> R) -> R {
    if n <= 8 {
        f(&mut [S::zero(); 8][..n])
    } else {
        f(&mut vec![S::zero(); n])
    }
}

/// The integrands of `cost`, or its terminal terms, at the point of `x`.
#[inline(always)]
fn terms_of<I: Cost<D>, S: Scalar, const D: usize>(
    cost: &I,
    terminal: bool,
    t: f64,
    x: &Patch<S, D>,
    p: &Params<S>,
    r: &mut [S],
) {
    if terminal {
        cost.terminal(t, x, p, r);
    } else {
        cost.integrand(t, x, p, r);
    }
}

/// Integrands `c0..c0 + D` of a cost as a point function, zero past the last cost.
struct IntegrandFn<'a, I> {
    cost: &'a I,
    t: f64,
    params: &'a [f64],
    dp: Option<&'a [f64]>,
    c0: usize,
    terminal: bool,
}

impl<I: Cost<D>, const D: usize> PointFunction<D> for IntegrandFn<'_, I> {
    #[inline(always)]
    fn eval<S: Scalar>(&self, x: &Patch<S, D>) -> [S; D] {
        let n = self.cost.costs();
        let p = Params::new(self.params);
        let p = match self.dp {
            Some(dp) => p.with_tangent(dp),
            None => p,
        };
        with_buffer(n, |r| {
            terms_of(self.cost, self.terminal, self.t, x, &p, r);
            std::array::from_fn(|k| r.get(self.c0 + k).copied().unwrap_or(S::zero()))
        })
    }
}

/// The work space of second derivatives: values with tangents, and the Jacobian with its
/// derivative along the tangent.
struct SecondWork<T: RealScalar> {
    // The grid with host memory, where the dual values live.
    da: Da,
    ad: AdJacobian<Dual<T, 1>>,
    jac: CsrMat<Dual<T, 1>>,
    jdot: CsrMat<T>,
    transposer: Option<Transposer<T>>,
    x: Vector<Dual<T, 1>>,
    f: Vector<Dual<T, 1>>,
    local: Vec<Dual<T, 1>>,
}

/// `out = sum of the derivative parts of the dual values` into a real vector.
fn tangent_parts<T: RealScalar>(d: &Vector<Dual<T, 1>>, out: &mut Vector<T>) -> Result<()> {
    for (o, v) in out.host_view_mut().iter_mut().zip(d.host_view().iter()) {
        *o = v.derivatives()[0];
    }
    Ok(())
}

/// A [`Model`] on a grid with its parameters, bound to [`Ts`](crate::Ts) (design decision
/// 13), with the work space of its derivatives: Jacobians by AD with coloring, transposed for
/// adjoints, and parameter derivatives by dual numbers.
///
/// # Examples
///
/// See [`Ts`](crate::Ts).
pub struct GridOde<'a, T: RealScalar, M, const D: usize> {
    da: &'a Da,
    model: &'a M,
    params: &'a [f64],
    owned: Region,
    local: Vec<T>,
    ad: AdJacobian<T>,
    // Made at the first implicit stage: dual vectors live in host memory only.
    product: Option<AdProduct<T>>,
    jac: CsrMat<T>,
    // The coarse grids of a stage's multigrid, coarsest first, for rediscretized operators.
    coarse: Vec<CoarseStage<T>>,
    transposer: Option<Transposer<T>>,
    second: Option<SecondWork<T>>,
    // Function evaluations, for statistics.
    evaluations: usize,
    // A vector for the mass.
    work: Option<Vector<T>>,
    // The model's function in CUDA memory, made at the first evaluation on the device.
    device: Option<DeviceFun<T>>,
    // The registered costs' functions by type name, `None` where the cost has no GPU code.
    cost_funs: Vec<(&'static str, Option<DeviceFun<T>>)>,
    // Whether the cost passes take the terminal terms in place of the integrands.
    terminal: bool,
    // Vectors that are one at component `k` of each point and zero elsewhere, for sums.
    masks: Vec<Vector<T>>,
    // Whether the model has no GPU code although vectors are in CUDA memory: everything runs on
    // host copies (design decision 36).
    host_only: bool,
}

impl<'a, T: RealScalar, M: Model<D> + 'static, const D: usize> GridOde<'a, T, M, D> {
    /// Binds `model` with the parameters `params` to the grid `da`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if the grid does not have `D` values per point.
    #[track_caller]
    pub fn new(da: &'a Da, model: &'a M, params: &'a [f64]) -> Result<Self> {
        ensure!(
            da.dof() == D,
            Incompatible,
            "the model has {D} values per point; the grid has {}",
            da.dof()
        );
        let host_only = DeviceFun::<T>::runs_on_host::<M, D>(da);
        Ok(GridOde {
            host_only,
            da,
            model,
            params,
            owned: da.owned(),
            local: da.local_vec(),
            ad: AdJacobian::new(da),
            product: None,
            jac: da.create_matrix()?,
            coarse: Vec::new(),
            transposer: None,
            second: None,
            evaluations: 0,
            work: None,
            device: None,
            cost_funs: Vec::new(),
            terminal: false,
            masks: Vec::new(),
        })
    }

    /// Whether the kind at `x` runs on the device.
    fn on_device(&self, x: &Vector<T>, kind: &Kind<'_, T>) -> bool {
        !self.host_only && (is_device(x) || matches!(kind, Kind::StageDev(..)))
    }

    /// The kind of a stage: on the device if its vector is there and the model runs there, else
    /// with `z` in host memory (`hold` keeps a copy).
    fn stage_kind_any<'v>(
        &self,
        s: Stage<'v, T>,
        hold: &'v mut Option<oxpetsc_vec::HostView<'v, T>>,
    ) -> Result<Kind<'v, T>> {
        if self.host_only {
            let z = hold.insert(s.z.host_view());
            return Ok(Kind::Stage(s.part, s.shift, &z[..]));
        }
        stage_kind_any(s)
    }

    fn fun_kind<'v>(
        &self,
        f: Fun<'v, T>,
        hold: &'v mut Option<oxpetsc_vec::HostView<'v, T>>,
    ) -> Result<Kind<'v, T>> {
        Ok(match f {
            Fun::Slope(part) => Kind::Slope(part),
            Fun::Stage(s) => self.stage_kind_any(s, hold)?,
        })
    }

    fn point<'v>(&self, t: f64, kind: Kind<'v, T>) -> PointFn<'a, 'v, M, T> {
        PointFn::new(self.model, t, self.params, kind, None, self.owned)
    }

    fn point_tan<'v>(&self, t: f64, kind: Kind<'v, T>, tan: Tan<'v, T>) -> PointFn<'a, 'v, M, T> {
        PointFn::new(self.model, t, self.params, kind, Some(tan), self.owned)
    }

    /// `out = F(x)` for the kind at time `t`.
    fn eval_kind(
        &mut self,
        t: f64,
        kind: Kind<'_, T>,
        x: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        self.evaluations += 1;
        let _e = log_event!("TSFunctionEval");
        if self.on_device(x, &kind) {
            return self.eval_device(t, kind, x, out);
        }
        let f = self.point(t, kind);
        self.da.eval_points(&f, x, out, &mut self.local)
    }

    /// `out = F(x)` on the device. The function's bytes are the model's and the arguments
    /// of this call, which a kernel reads in place of the host's `OdeFn` (see `OdeFn`).
    fn eval_device(
        &mut self,
        t: f64,
        kind: Kind<'_, T>,
        x: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        self.prepare_device(t, kind)?;
        let dev = self.device.as_mut().expect("made by prepare_device");
        dev.residual(self.da, x, out)
    }

    /// The device function, made if need be, with the bytes of `kind` at time `t` set.
    fn prepare_device(&mut self, t: f64, kind: Kind<'_, T>) -> Result<()> {
        self.prepare_device_tangent(t, kind, None)
    }

    /// [`Self::prepare_device`] with a tangent: the tangents of the parameters and the device
    /// address of the tangent of the stage's `z`.
    fn prepare_device_tangent(
        &mut self,
        t: f64,
        kind: Kind<'_, T>,
        tangent: Option<(&[f64], Option<u64>)>,
    ) -> Result<()> {
        let o = &self.owned;
        let owned = [
            o.xs,
            o.ys,
            o.zs,
            o.xm() as GlobalIndex,
            o.ym() as GlobalIndex,
            o.zm() as GlobalIndex,
        ];
        let mut args = match kind {
            Kind::Slope(p) => OdeArgs::<T>::new(t, 0.0, OdeKind::Slope(p), owned),
            Kind::Mass => OdeArgs::new(t, 0.0, OdeKind::Mass, owned),
            Kind::StageDev(p, shift, z) => {
                let mut a = OdeArgs::new(t, shift, OdeKind::Stage(p), owned);
                a.z = z as *const T;
                a
            }
            Kind::Stage(..) => bail!(Unsupported, "the stage's vector is not in CUDA memory"),
        };
        args.nparams = self.params.len() as u64;
        if self.device.is_none() {
            let words = function_words(self.model, args);
            let flops = PointFunction::<D>::flops(&self.point(t, Kind::Slope(Part::Full)));
            self.device = DeviceFun::new::<M, D>(self.da, &words, self.params, flops)?;
        }
        let Some(dev) = self.device.as_mut() else {
            bail!(
                Unsupported,
                "the vectors are in CUDA memory but the communicator has no device"
            )
        };
        args.params = dev.params_ptr() as *const f64;
        if let Some((dp, dz)) = tangent {
            if !dp.is_empty() {
                args.dp = dev.dp_ptr(dp)? as *const f64;
            }
            if let Some(dz) = dz {
                args.dz = dz as *const T;
            }
        }
        dev.set_function(&function_words(self.model, args))
    }

    /// Fills the matrix with the Jacobian of the kind at `x`, on the device if `x` is there.
    fn fill_jacobian(&mut self, t: f64, kind: Kind<'_, T>, x: &Vector<T>) -> Result<()> {
        if self.on_device(x, &kind) {
            self.prepare_device(t, kind)?;
            let dev = self.device.as_mut().expect("made by prepare_device");
            return dev.jacobian::<D>(&self.ad, x, &mut self.jac);
        }
        let f = self.point(t, kind);
        self.ad.compute(&f, x, &mut self.jac)
    }

    /// The transposed Jacobian of the kind at `x`, formed explicitly (design decision 10).
    fn transposed_kind(&mut self, t: f64, kind: Kind<'_, T>, x: &Vector<T>) -> Result<&CsrMat<T>> {
        self.fill_jacobian(t, kind, x)?;
        if self.transposer.is_none() {
            self.transposer = Some(Transposer::new(&self.jac)?);
        }
        self.transposer
            .as_mut()
            .expect("created above")
            .update(&self.jac)
    }

    /// `mu[k] += alpha w . dF/dp_k` at `x`, one dual pass per parameter. Collective.
    fn param_kind_add(
        &mut self,
        t: f64,
        kind: Kind<'_, T>,
        x: &Vector<T>,
        alpha: f64,
        w: &Vector<T>,
        mu: &mut [f64],
    ) -> Result<()> {
        if self.params.is_empty() {
            return Ok(());
        }
        if self.on_device(x, &kind) {
            // dF/dp_k is the product with the tangent e_k of the parameters and none of the state.
            let (zero, mut out) = (x.duplicate(), x.duplicate());
            for k in 0..self.params.len() {
                let mut dp = vec![0.0; self.params.len()];
                dp[k] = 1.0;
                self.tangent_kind(t, kind, Tangent { dp: &dp, dz: None }, x, &zero, &mut out)?;
                mu[k] += alpha * w.dot(&out)?.to_f64();
            }
            return Ok(());
        }
        self.da.global_to_local(x, &mut self.local)?;
        let local: Vec<Dual<T, 1>> = self.local.iter().map(|&v| Dual::constant(v)).collect();
        let w = w.host_view();
        let f = self.point(t, kind);
        let mut sums = vec![0.0; self.params.len()];
        for (k, sum) in sums.iter_mut().enumerate() {
            let seed = Dual::variable(T::from_f64(self.params[k]), 0);
            let mut s = T::zero();
            self.da
                .visit_points(&local, |n, x: &Patch<Dual<T, 1>, D>| {
                    let p = Params::with_seed(self.params, k, seed);
                    let v = f.value(x, &p);
                    for c in 0..D {
                        s += w[n * D + c] * v[c].derivatives()[0];
                    }
                })?;
            *sum = s.to_f64();
        }
        self.da
            .comm()
            .all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
        for (m, s) in mu.iter_mut().zip(sums) {
            *m += alpha * s;
        }
        Ok(())
    }

    /// The device function of `cost` set to the integrands `c0..c0 + D` with the parameter
    /// tangents `dp`, as an index into `cost_funs`; `None` if the cost has no GPU code or has
    /// more costs than a kernel holds.
    fn cost_fun<I: Cost<D>>(
        &mut self,
        cost: &I,
        t: f64,
        c0: usize,
        dp: Option<&[f64]>,
    ) -> Result<Option<usize>> {
        if cost.costs() > MAX_DEVICE_COSTS {
            return Ok(None);
        }
        let name = std::any::type_name::<I>();
        let nparams = self.params.len() as u64;
        let terminal = self.terminal;
        let args = |params: u64, dp: u64| CostArgs {
            t,
            params: params as *const f64,
            dp: dp as *const f64,
            nparams,
            c0: c0 as u64,
            terminal: u64::from(terminal),
        };
        let at = match self.cost_funs.iter().position(|(n, _)| *n == name) {
            Some(at) => at,
            None => {
                let words = cost_words(cost, args(0, 0));
                let f = DeviceFun::new_cost::<I, D>(self.da, &words, self.params)?;
                self.cost_funs.push((name, f));
                self.cost_funs.len() - 1
            }
        };
        let Some(dev) = self.cost_funs[at].1.as_mut() else {
            return Ok(None);
        };
        let dp = match dp {
            Some(dp) => dev.dp_ptr(dp)?,
            None => 0,
        };
        dev.set_function(&cost_words(cost, args(dev.params_ptr(), dp)))?;
        Ok(Some(at))
    }

    /// The vectors that select component `k` of each point, made at first use and taken out
    /// of the work space; put them back in `self.masks`.
    fn take_masks(&mut self, x: &Vector<T>) -> Vec<Vector<T>> {
        let mut masks = std::mem::take(&mut self.masks);
        while masks.len() < D {
            let k = masks.len();
            let mut m = x.duplicate();
            for (i, v) in m.host_view_mut().iter_mut().enumerate() {
                *v = if i % D == k { T::one() } else { T::zero() };
            }
            masks.push(m);
        }
        masks
    }

    /// `out[c] += w * sum over points of r_c(t, x)`. Collective.
    fn integral_add<I: Cost<D>>(
        &mut self,
        cost: &I,
        t: f64,
        x: &Vector<T>,
        w: f64,
        out: &mut [f64],
    ) -> Result<()> {
        let terminal = self.terminal;
        let nc = cost.costs();
        if is_device(x) && self.cost_fun(cost, t, 0, None)?.is_some() {
            let masks = self.take_masks(x);
            let mut y = x.duplicate();
            for c0 in (0..nc).step_by(D) {
                let at = self.cost_fun(cost, t, c0, None)?.expect("set above");
                let dev = self.cost_funs[at].1.as_mut().expect("set above");
                dev.residual(self.da, x, &mut y)?;
                for (k, m) in masks.iter().enumerate().take(nc - c0) {
                    if let Some(o) = out.get_mut(c0 + k) {
                        *o += w * y.dot(m)?.to_f64();
                    }
                }
            }
            self.masks = masks;
            return Ok(());
        }
        self.da.global_to_local(x, &mut self.local)?;
        let mut sums = vec![T::zero(); nc];
        let p = Params::new(self.params);
        self.da.visit_points(&self.local, |_, x: &Patch<T, D>| {
            with_buffer(sums.len(), |r| {
                terms_of(cost, terminal, t, x, &p, r);
                for (s, &v) in sums.iter_mut().zip(r.iter()) {
                    *s += v;
                }
            });
        })?;
        let mut sums: Vec<f64> = sums.into_iter().map(|v| v.to_f64()).collect();
        self.da
            .comm()
            .all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
        for (o, s) in out.iter_mut().zip(sums) {
            *o += w * s;
        }
        Ok(())
    }

    /// `grads[c] = d/dx sum over points of r_c(t, x)`, the transposed Jacobian of the
    /// integrands applied to ones, `D` costs per AD Jacobian. Collective.
    fn integrand_gradients<I: Cost<D>>(
        &mut self,
        cost: &I,
        t: f64,
        x: &Vector<T>,
        grads: &mut [Vector<T>],
    ) -> Result<()> {
        let on_device = is_device(x) && self.cost_fun(cost, t, 0, None)?.is_some();
        let mut ones = x.duplicate();
        for c0 in (0..grads.len()).step_by(D) {
            if on_device {
                let at = self.cost_fun(cost, t, c0, None)?.expect("set above");
                let dev = self.cost_funs[at].1.as_mut().expect("set above");
                dev.jacobian::<D>(&self.ad, x, &mut self.jac)?;
            } else {
                let f = IntegrandFn {
                    cost,
                    t,
                    params: self.params,
                    dp: None,
                    c0,
                    terminal: self.terminal,
                };
                self.ad.compute(&f, x, &mut self.jac)?;
            }
            if self.transposer.is_none() {
                self.transposer = Some(Transposer::new(&self.jac)?);
            }
            let jt = self
                .transposer
                .as_mut()
                .expect("created above")
                .update(&self.jac)?;
            for (k, g) in grads[c0..].iter_mut().take(D).enumerate() {
                for (i, v) in ones.host_view_mut().iter_mut().enumerate() {
                    *v = if i % D == k { T::one() } else { T::zero() };
                }
                jt.mult(&ones, g)?;
            }
        }
        Ok(())
    }

    /// `mu[c][k] += w d/dp_k sum over points of r_c(t, x)`, one dual pass per parameter.
    /// Collective.
    fn integrand_param_add<I: Cost<D>>(
        &mut self,
        cost: &I,
        t: f64,
        x: &Vector<T>,
        w: f64,
        mu: &mut [Vec<f64>],
    ) -> Result<()> {
        let terminal = self.terminal;
        let (np, nc) = (self.params.len(), cost.costs());
        if np == 0 || mu.is_empty() {
            return Ok(());
        }
        if is_device(x) && self.cost_fun(cost, t, 0, None)?.is_some() {
            // d/dp_k is the product with the tangent e_k of the parameters and none of the state.
            let masks = self.take_masks(x);
            let (zero, mut y) = (x.duplicate(), x.duplicate());
            for k in 0..np {
                let mut dp = vec![0.0; np];
                dp[k] = 1.0;
                for c0 in (0..nc).step_by(D) {
                    let at = self.cost_fun(cost, t, c0, Some(&dp))?.expect("set above");
                    let dev = self.cost_funs[at].1.as_mut().expect("set above");
                    dev.product(self.da, x, &zero, &mut y)?;
                    for (j, m) in masks.iter().enumerate().take(nc - c0) {
                        if let Some(v) = mu.get_mut(c0 + j).and_then(|m| m.get_mut(k)) {
                            *v += w * y.dot(m)?.to_f64();
                        }
                    }
                }
            }
            self.masks = masks;
            return Ok(());
        }
        self.da.global_to_local(x, &mut self.local)?;
        let local: Vec<Dual<T, 1>> = self.local.iter().map(|&v| Dual::constant(v)).collect();
        let mut sums = vec![0.0; np * nc];
        for k in 0..np {
            let seed = Dual::variable(T::from_f64(self.params[k]), 0);
            let p = Params::with_seed(self.params, k, seed);
            let mut s = vec![T::zero(); nc];
            self.da
                .visit_points(&local, |_, x: &Patch<Dual<T, 1>, D>| {
                    with_buffer(nc, |r| {
                        terms_of(cost, terminal, t, x, &p, r);
                        for (s, v) in s.iter_mut().zip(r.iter()) {
                            *s += v.derivatives()[0];
                        }
                    });
                })?;
            for c in 0..nc {
                sums[c * np + k] = s[c].to_f64();
            }
        }
        self.da
            .comm()
            .all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
        for (c, m) in mu.iter_mut().enumerate() {
            for (k, v) in m.iter_mut().enumerate() {
                *v += w * sums[c * np + k];
            }
        }
        Ok(())
    }

    fn second(&mut self) -> Result<&mut SecondWork<T>> {
        if self.second.is_none() {
            let da = self.da;
            let host = da.on_host()?;
            self.second = Some(SecondWork {
                ad: AdJacobian::new(&host),
                jac: host.create_matrix()?,
                jdot: da.create_matrix()?,
                transposer: None,
                x: host.global_vector(),
                f: host.global_vector(),
                local: host.local_vec(),
                da: host,
            });
        }
        Ok(self.second.as_mut().expect("created above"))
    }

    /// Sets the dual state `x + eps dx` of the second-derivative work space.
    fn set_dual(&mut self, x: &Vector<T>, dx: &Vector<T>) -> Result<()> {
        let w = self.second()?;
        let (xh, dh) = (x.host_view(), dx.host_view());
        for ((d, &v), &t) in w.x.host_view_mut().iter_mut().zip(xh.iter()).zip(dh.iter()) {
            *d = Dual::new(v, [t]);
        }
        Ok(())
    }

    /// `out = d/deps F(x + eps dx)` for the kind, with the parameters and `z` moving along
    /// their tangents. Collective.
    fn tangent_kind(
        &mut self,
        t: f64,
        kind: Kind<'_, T>,
        tan: Tangent<'_, T>,
        x: &Vector<T>,
        dx: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        self.evaluations += 1;
        if self.on_device(x, &kind) {
            let dz = match tan.dz {
                Some(v) => match device_address(v) {
                    Some(a) => Some(a),
                    None => bail!(Unsupported, "dz is not in CUDA memory"),
                },
                None => None,
            };
            self.prepare_device_tangent(t, kind, Some((tan.dp, dz)))?;
            let dev = self.device.as_mut().expect("made by prepare_device");
            return dev.product(self.da, x, dx, out);
        }
        self.set_dual(x, dx)?;
        let dz = tan.dz.map(|v| v.host_view());
        let f = self.point_tan(t, kind, Tan::of(tan, &dz));
        let w = self.second.as_mut().expect("set up");
        w.da.eval_points(&f, &w.x, &mut w.f, &mut w.local)?;
        tangent_parts(&w.f, out)
    }

    /// The transposed Jacobian `J^T` of a point function at `x` and the transpose of its
    /// derivative along the tangent, `(dJ/deps)^T`, from one AD Jacobian on dual values.
    fn dual_transposes<F: PointFunction<D>>(
        &mut self,
        f: &F,
        x: &Vector<T>,
        dx: &Vector<T>,
    ) -> Result<(&CsrMat<T>, &CsrMat<T>)> {
        self.set_dual(x, dx)?;
        let w = self.second.as_mut().expect("set up");
        w.ad.compute(f, &w.x, &mut w.jac)?;
        let (vd, vo) = (w.jac.diag_block().values(), w.jac.offd_block().values());
        {
            let (d, o) = self.jac.blocks_mut();
            for (a, b) in d.values_mut().iter_mut().zip(vd) {
                *a = b.value();
            }
            for (a, b) in o.values_mut().iter_mut().zip(vo) {
                *a = b.value();
            }
        }
        {
            let (d, o) = w.jdot.blocks_mut();
            for (a, b) in d.values_mut().iter_mut().zip(vd) {
                *a = b.derivatives()[0];
            }
            for (a, b) in o.values_mut().iter_mut().zip(vo) {
                *a = b.derivatives()[0];
            }
        }
        self.finish_transposes()
    }

    /// The transposes of `self.jac` and the second work space's `jdot`.
    fn finish_transposes(&mut self) -> Result<(&CsrMat<T>, &CsrMat<T>)> {
        let w = self.second.as_mut().expect("set up");
        if self.transposer.is_none() {
            self.transposer = Some(Transposer::new(&self.jac)?);
        }
        if w.transposer.is_none() {
            w.transposer = Some(Transposer::new(&w.jdot)?);
        }
        let jt = self
            .transposer
            .as_mut()
            .expect("created above")
            .update(&self.jac)?;
        let jdt = w
            .transposer
            .as_mut()
            .expect("created above")
            .update(&w.jdot)?;
        Ok((jt, jdt))
    }

    /// `J^T` and `(dJ/deps)^T` of the kind at `x` along the tangent. Collective.
    fn dual_transposed_kind(
        &mut self,
        t: f64,
        kind: Kind<'_, T>,
        tan: Tangent<'_, T>,
        x: &Vector<T>,
        dx: &Vector<T>,
    ) -> Result<(&CsrMat<T>, &CsrMat<T>)> {
        if self.on_device(x, &kind) {
            let dz = match tan.dz {
                Some(v) => match device_address(v) {
                    Some(a) => Some(a),
                    None => bail!(Unsupported, "dz is not in CUDA memory"),
                },
                None => None,
            };
            self.prepare_device_tangent(t, kind, Some((tan.dp, dz)))?;
            self.second()?;
            let w = self.second.as_mut().expect("set up");
            let dev = self.device.as_mut().expect("made by prepare_device");
            dev.jacobian_dual::<D>(&self.ad, x, dx, &mut self.jac, &mut w.jdot)?;
            return self.finish_transposes();
        }
        let dz = tan.dz.map(|v| v.host_view());
        let f = self.point_tan(t, kind, Tan::of(tan, &dz));
        self.dual_transposes(&f, x, dx)
    }

    /// The Jacobian of the kind at `x`, for tangent solves. Collective.
    fn jacobian_kind(&mut self, t: f64, kind: Kind<'_, T>, x: &Vector<T>) -> Result<&CsrMat<T>> {
        self.fill_jacobian(t, kind, x)?;
        Ok(&self.jac)
    }

    /// `mu[k] += alpha w . dF/dp_k` and `mu_dot[k] += alpha (w_dot . dF/dp_k + w . d/deps
    /// dF/dp_k)` at `x` along the tangent, one nested dual pass per parameter. Collective.
    #[allow(clippy::too_many_arguments)]
    fn param_kind_dual(
        &mut self,
        t: f64,
        kind: Kind<'_, T>,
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
        if self.on_device(x, &kind) {
            let dz = match tan.dz {
                Some(v) => match device_address(v) {
                    Some(a) => Some(a),
                    None => bail!(Unsupported, "dz is not in CUDA memory"),
                },
                None => None,
            };
            self.prepare_device_tangent(t, kind, Some((tan.dp, dz)))?;
            let da = self.da;
            let (mut a, mut b) = (x.duplicate(), x.duplicate());
            let dev = self.device.as_mut().expect("made by prepare_device");
            for k in 0..self.params.len() {
                dev.param_second(da, x, dx, k, &mut a, &mut b)?;
                mu.0[k] += alpha * w.0.dot(&a)?.to_f64();
                mu.1[k] += alpha * (w.1.dot(&a)?.to_f64() + w.0.dot(&b)?.to_f64());
            }
            return Ok(());
        }
        let dz = tan.dz.map(|v| v.host_view());
        let f = self.point_tan(t, kind, Tan::of(tan, &dz));
        let (w0, w1) = (w.0.host_view(), w.1.host_view());
        let sums = self.nested_param_pass(x, dx, tan.dp, 2, |n, x, p, acc| {
            let v = f.value(x, p);
            for (c, vc) in v.iter().enumerate() {
                let (g, i) = (vc.derivatives()[0], n * D + c);
                acc[0] += w0[i] * g.value();
                acc[1] += w1[i] * g.value() + w0[i] * g.derivatives()[0];
            }
        })?;
        for k in 0..self.params.len() {
            mu.0[k] += alpha * sums[2 * k];
            mu.1[k] += alpha * sums[2 * k + 1];
        }
        Ok(())
    }

    /// For each parameter `k`, the `m` sums that `add(n, x, p, acc)` accumulates over the points
    /// on the dual state `x + eps dx`, with `p_k` seeded in the outer dual number and the
    /// parameters' tangents in the inner one: `acc[k m..(k + 1) m]`, reduced over processes.
    fn nested_param_pass<A>(
        &mut self,
        x: &Vector<T>,
        dx: &Vector<T>,
        dp: &[f64],
        m: usize,
        mut add: A,
    ) -> Result<Vec<f64>>
    where
        A: FnMut(usize, &Patch<Dual<Dual<T, 1>, 1>, D>, &Params<Dual<Dual<T, 1>, 1>>, &mut [T]),
    {
        self.set_dual(x, dx)?;
        let sw = self.second.as_mut().expect("set up");
        sw.da.global_to_local(&sw.x, &mut sw.local)?;
        let local: Vec<Dual<Dual<T, 1>, 1>> = sw.local.iter().map(|&v| Dual::constant(v)).collect();
        let np = self.params.len();
        let mut sums = vec![0.0; m * np];
        let mut acc = vec![T::zero(); m];
        for k in 0..np {
            let inner = Dual::new(T::from_f64(self.params[k]), [T::from_f64(dp[k])]);
            let p = Params::with_seed(self.params, k, Dual::variable(inner, 0)).with_tangent(dp);
            acc.fill(T::zero());
            self.da
                .visit_points(&local, |n, x: &Patch<Dual<Dual<T, 1>, 1>, D>| {
                    add(n, x, &p, &mut acc)
                })?;
            for (s, a) in sums[k * m..(k + 1) * m].iter_mut().zip(&acc) {
                *s = a.to_f64();
            }
        }
        self.da
            .comm()
            .all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
        Ok(sums)
    }

    /// `grads[c]` and `gdots[c]`: the gradient of the sum of `r_c` at `x` and its derivative
    /// along the tangent. Collective.
    fn integrand_gradients_dual<I: Cost<D>>(
        &mut self,
        cost: &I,
        t: f64,
        x: &Vector<T>,
        dx: &Vector<T>,
        dp: &[f64],
        (grads, gdots): (&mut [Vector<T>], &mut [Vector<T>]),
    ) -> Result<()> {
        if is_device(x) && self.cost_fun(cost, t, 0, Some(dp))?.is_some() {
            let masks = self.take_masks(x);
            self.second()?;
            for c0 in (0..grads.len()).step_by(D) {
                let at = self.cost_fun(cost, t, c0, Some(dp))?.expect("set above");
                let dev = self.cost_funs[at].1.as_mut().expect("set above");
                let w = self.second.as_mut().expect("set up");
                dev.jacobian_dual::<D>(&self.ad, x, dx, &mut self.jac, &mut w.jdot)?;
                let (jt, jdt) = self.finish_transposes()?;
                for (k, m) in masks.iter().enumerate().take(grads.len() - c0) {
                    jt.mult(m, &mut grads[c0 + k])?;
                    jdt.mult(m, &mut gdots[c0 + k])?;
                }
            }
            self.masks = masks;
            return Ok(());
        }
        let mut ones = x.duplicate();
        for c0 in (0..grads.len()).step_by(D) {
            let f = IntegrandFn {
                cost,
                t,
                params: self.params,
                dp: Some(dp),
                c0,
                terminal: self.terminal,
            };
            let (jt, jdt) = self.dual_transposes(&f, x, dx)?;
            for k in 0..D.min(grads.len() - c0) {
                for (i, v) in ones.host_view_mut().iter_mut().enumerate() {
                    *v = if i % D == k { T::one() } else { T::zero() };
                }
                jt.mult(&ones, &mut grads[c0 + k])?;
                jdt.mult(&ones, &mut gdots[c0 + k])?;
            }
        }
        Ok(())
    }

    /// `mu[c][k] += w d/dp_k sum r_c` and `mu_dot[c][k] += w d/deps d/dp_k sum r_c` at `x`
    /// along the tangent. Collective.
    #[allow(clippy::too_many_arguments)]
    fn integrand_param_dual<I: Cost<D>>(
        &mut self,
        cost: &I,
        t: f64,
        x: &Vector<T>,
        dx: &Vector<T>,
        dp: &[f64],
        w: f64,
        mu: (&mut [Vec<f64>], &mut [Vec<f64>]),
    ) -> Result<()> {
        let terminal = self.terminal;
        let (np, nc) = (self.params.len(), cost.costs());
        if np == 0 || mu.0.is_empty() {
            return Ok(());
        }
        if is_device(x) && self.cost_fun(cost, t, 0, Some(dp))?.is_some() {
            let masks = self.take_masks(x);
            let da = self.da;
            let (mut a, mut b) = (x.duplicate(), x.duplicate());
            for c0 in (0..nc).step_by(D) {
                let at = self.cost_fun(cost, t, c0, Some(dp))?.expect("set above");
                let dev = self.cost_funs[at].1.as_mut().expect("set above");
                for k in 0..np {
                    dev.param_second(da, x, dx, k, &mut a, &mut b)?;
                    for (j, m) in masks.iter().enumerate().take(nc - c0) {
                        mu.0[c0 + j][k] += w * a.dot(m)?.to_f64();
                        mu.1[c0 + j][k] += w * b.dot(m)?.to_f64();
                    }
                }
            }
            self.masks = masks;
            return Ok(());
        }
        // Per parameter: the derivative of each cost and its tangent.
        let sums = self.nested_param_pass(x, dx, dp, 2 * nc, |_, x, p, acc| {
            with_buffer(nc, |r| {
                terms_of(cost, terminal, t, x, p, r);
                for (c, v) in r.iter().enumerate() {
                    let g = v.derivatives()[0];
                    acc[2 * c] += g.value();
                    acc[2 * c + 1] += g.derivatives()[0];
                }
            });
        })?;
        for c in 0..nc {
            for k in 0..np {
                mu.0[c][k] += w * sums[k * 2 * nc + 2 * c];
                mu.1[c][k] += w * sums[k * 2 * nc + 2 * c + 1];
            }
        }
        Ok(())
    }

    /// Solves the implicit stage `F(x) = b` for the kind with Newton's method, starting from `x`.
    /// Collective.
    fn solve_kind(
        &mut self,
        snes: &mut Snes<T>,
        t: f64,
        kind: Kind<'_, T>,
        z: &Vector<T>,
        x: &mut Vector<T>,
    ) -> Result<SnesInfo> {
        let evaluations = Cell::new(self.evaluations);
        if matches!(kind, Kind::StageDev(..)) {
            let da = self.da;
            self.prepare_device(t, kind)?;
            let dev = self.device.as_mut().expect("made by prepare_device");
            let (Kind::StageDev(part, shift, _) | Kind::Stage(part, shift, _)) = kind else {
                unreachable!("checked above");
            };
            let mut stage = DeviceStage::<M, T, D> {
                da,
                dev: RefCell::new(dev),
                evaluations: &evaluations,
                ad: &mut self.ad,
                jac: &mut self.jac,
                spec: StageSpec {
                    model: self.model,
                    params: self.params,
                    t,
                    part,
                    shift,
                    z,
                },
                coarse: &mut self.coarse,
            };
            let info = snes.solve(&mut stage, x);
            self.evaluations = evaluations.get();
            return info;
        }
        let Kind::Stage(part, shift, _) = kind else {
            bail!(Unsupported, "only stages are solved");
        };
        let mut stage = StageFn::<_, _, D> {
            da: self.da,
            f: self.point(t, kind),
            local: RefCell::new(&mut self.local),
            evaluations: &evaluations,
            ad: &mut self.ad,
            product: RefCell::new(self.product.get_or_insert_with(|| AdProduct::new(self.da))),
            jac: &mut self.jac,
            spec: StageSpec {
                model: self.model,
                params: self.params,
                t,
                part,
                shift,
                z,
            },
            coarse: &mut self.coarse,
        };
        let info = snes.solve(&mut stage, x);
        self.evaluations = evaluations.get();
        info
    }
}

/// A coarse grid of a stage's multigrid: its Jacobian by AD, and the stage's `z` injected to it.
struct CoarseStage<T: RealScalar> {
    ad: AdJacobian<T>,
    owned: Region,
    // Injects the next finer grid's vector to this grid.
    inject: CsrMat<T>,
    z: Vector<T>,
    // The model on this grid in CUDA memory, made at the first stage solved there.
    dev: Option<DeviceFun<T>>,
}

/// What a stage's rediscretized coarse Jacobians need beyond the point function.
struct StageSpec<'p, 'a, M, T: RealScalar> {
    model: &'a M,
    params: &'a [f64],
    t: f64,
    part: Part,
    shift: f64,
    z: &'p Vector<T>,
}

/// An implicit stage as a nonlinear problem.
/// The stage fills the problem's own matrix, which the tangent and adjoint sweeps use too.
struct StageFn<'p, 'a, 'v, M, T: RealScalar, const D: usize> {
    da: &'a Da,
    f: PointFn<'a, 'v, M, T>,
    local: RefCell<&'p mut Vec<T>>,
    evaluations: &'p Cell<usize>,
    ad: &'p mut AdJacobian<T>,
    product: RefCell<&'p mut AdProduct<T>>,
    jac: &'p mut CsrMat<T>,
    spec: StageSpec<'p, 'a, M, T>,
    coarse: &'p mut Vec<CoarseStage<T>>,
}

impl<M: Model<D>, T: RealScalar, const D: usize> NonlinearProblem<T>
    for StageFn<'_, '_, '_, M, T, D>
{
    fn layout(&self) -> &Arc<Layout> {
        self.da.layout()
    }

    fn residual(&self, x: &Vector<T>, out: &mut Vector<T>) -> Result<()> {
        self.evaluations.set(self.evaluations.get() + 1);
        self.da
            .eval_points(&self.f, x, out, &mut self.local.borrow_mut())
    }

    fn matrix(&self) -> Option<&CsrMat<T>> {
        Some(self.jac)
    }

    fn jacobian(&mut self, x: &Vector<T>) -> Result<()> {
        self.ad.compute(&self.f, x, self.jac)
    }

    fn coloring(&self) -> Option<Vec<u32>> {
        Some(self.da.coloring())
    }

    fn product(&self, x: &Vector<T>, a: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        self.product.borrow_mut().apply(&self.f, x, a, y)
    }

    fn hierarchy(&self) -> Option<Arc<dyn oxpetsc_ksp::Hierarchy<T>>> {
        Some(Arc::new(self.da.clone()))
    }

    /// The stage's Jacobian on each coarse grid by AD, at the state and `z` injected to it.
    fn coarse_jacobians(
        &mut self,
        states: &[Vector<T>],
        _method: JacobianMethod,
        jacobians: &mut Vec<CsrMat<T>>,
    ) -> Result<()> {
        coarse_setup(self.da, self.coarse, self.spec.z, states, jacobians)?;
        let sp = &self.spec;
        for ((c, s), j) in self.coarse.iter_mut().zip(states).zip(jacobians) {
            let kind = Kind::Stage(sp.part, sp.shift, c.z.cpu()?);
            let f = PointFn::new(sp.model, sp.t, sp.params, kind, None, c.owned);
            c.ad.compute(&f, s, j)?;
        }
        Ok(())
    }
}

/// Makes the coarse grids of a stage's multigrid for `states` (coarsest first) if they are not
/// there, injects `z` down them, and sizes `jacobians` to them.
fn coarse_setup<T: RealScalar>(
    da: &Da,
    coarse: &mut Vec<CoarseStage<T>>,
    z: &Vector<T>,
    states: &[Vector<T>],
    jacobians: &mut Vec<CsrMat<T>>,
) -> Result<()> {
    let n = states.len();
    let fits = |c: &[CoarseStage<T>]| {
        c.len() == n
            && c.iter()
                .zip(states)
                .all(|(c, s)| c.z.layout().same(s.layout()))
    };
    if !fits(coarse) {
        let Some(injections) = Hierarchy::<T>::injections(da, n + 1)? else {
            bail!(Unsupported, "the grid has no injections");
        };
        ensure!(
            injections.len() == n,
            Incompatible,
            "wrong number of injections"
        );
        let mut grids = Vec::with_capacity(n);
        for _ in 0..n {
            grids.push(grids.last().unwrap_or(da).coarsen()?);
        }
        grids.reverse();
        *coarse = grids
            .iter()
            .zip(injections)
            .map(|(g, inject)| CoarseStage {
                ad: AdJacobian::new(g),
                owned: g.owned(),
                z: Vector::new(inject.rows()),
                inject,
                dev: None,
            })
            .collect();
        ensure!(
            fits(coarse),
            Incompatible,
            "the states do not have the layouts of the coarsened grids"
        );
    }
    for k in (0..n).rev() {
        let (coarse, finer) = coarse.split_at_mut(k + 1);
        let fine = finer.first().map_or(z, |c| &c.z);
        let c = &mut coarse[k];
        c.inject.mult(fine, &mut c.z)?;
    }
    if jacobians.len() != n
        || jacobians
            .iter()
            .zip(states)
            .any(|(j, s)| !j.rows().same(s.layout()))
    {
        jacobians.clear();
        for c in coarse.iter() {
            jacobians.push(c.ad.da().create_matrix()?);
        }
    }
    Ok(())
}

/// An implicit stage in CUDA memory as a nonlinear problem: `StageFn` over the device
/// function, whose bytes were set for the stage.
struct DeviceStage<'p, 'a, M, T: RealScalar, const D: usize> {
    da: &'a Da,
    dev: RefCell<&'p mut DeviceFun<T>>,
    evaluations: &'p Cell<usize>,
    ad: &'p mut AdJacobian<T>,
    jac: &'p mut CsrMat<T>,
    spec: StageSpec<'p, 'a, M, T>,
    coarse: &'p mut Vec<CoarseStage<T>>,
}

impl<M: Model<D>, T: RealScalar, const D: usize> NonlinearProblem<T>
    for DeviceStage<'_, '_, M, T, D>
{
    fn layout(&self) -> &Arc<Layout> {
        self.da.layout()
    }

    fn residual(&self, x: &Vector<T>, out: &mut Vector<T>) -> Result<()> {
        self.evaluations.set(self.evaluations.get() + 1);
        self.dev.borrow_mut().residual(self.da, x, out)
    }

    fn matrix(&self) -> Option<&CsrMat<T>> {
        Some(self.jac)
    }

    fn jacobian(&mut self, x: &Vector<T>) -> Result<()> {
        self.dev.borrow_mut().jacobian::<D>(self.ad, x, self.jac)
    }

    fn coloring(&self) -> Option<Vec<u32>> {
        Some(self.da.coloring())
    }

    fn product(&self, x: &Vector<T>, a: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        self.dev.borrow_mut().product(self.da, x, a, y)
    }

    fn hierarchy(&self) -> Option<Arc<dyn oxpetsc_ksp::Hierarchy<T>>> {
        Some(Arc::new(self.da.clone()))
    }

    /// As the host's, on the device: each coarse grid has the model's function with its own
    /// bytes (its owned box, its `z`).
    fn coarse_jacobians(
        &mut self,
        states: &[Vector<T>],
        _method: JacobianMethod,
        jacobians: &mut Vec<CsrMat<T>>,
    ) -> Result<()> {
        coarse_setup(self.da, self.coarse, self.spec.z, states, jacobians)?;
        let sp = &self.spec;
        let fine = self.dev.get_mut();
        for ((c, s), j) in self.coarse.iter_mut().zip(states).zip(jacobians) {
            let Some(z) = device_address(&c.z) else {
                bail!(Unsupported, "the stage's grids are not in CUDA memory");
            };
            let words = |params: u64| {
                let o = &c.owned;
                let owned = [
                    o.xs,
                    o.ys,
                    o.zs,
                    o.xm() as GlobalIndex,
                    o.ym() as GlobalIndex,
                    o.zm() as GlobalIndex,
                ];
                let mut a = OdeArgs::<T>::new(sp.t, sp.shift, OdeKind::Stage(sp.part), owned);
                a.z = z as *const T;
                a.nparams = sp.params.len() as u64;
                a.params = params as *const f64;
                function_words(sp.model, a)
            };
            if c.dev.is_none() {
                c.dev = Some(fine.on_grid(c.ad.da(), &words(0), sp.params)?);
            }
            let dev = c.dev.as_mut().expect("made above");
            dev.set_function(&words(dev.params_ptr()))?;
            dev.jacobian::<D>(&c.ad, s, j)?;
        }
        Ok(())
    }
}

/// The kind of a stage, on the device if its vector is there.
fn stage_kind_any<T: RealScalar>(s: Stage<'_, T>) -> Result<Kind<'_, T>> {
    match device_address(s.z) {
        Some(z) => Ok(Kind::StageDev(s.part, s.shift, z)),
        None => stage_kind(s),
    }
}

/// The device address of `x`'s entries, `None` in host memory.
fn device_address<T: RealScalar>(x: &Vector<T>) -> Option<u64> {
    #[cfg(feature = "cuda")]
    return x.device_ptr();
    #[cfg(not(feature = "cuda"))]
    {
        let _ = x;
        None
    }
}

fn stage_kind<T: RealScalar>(s: Stage<'_, T>) -> Result<Kind<'_, T>> {
    Ok(Kind::Stage(s.part, s.shift, s.z.cpu()?))
}

impl<T: RealScalar, M: Model<D> + 'static, const D: usize> TimeProblem<T> for GridOde<'_, T, M, D> {
    fn layout(&self) -> &Arc<Layout> {
        self.da.layout()
    }

    fn num_params(&self) -> usize {
        self.params.len()
    }

    fn second_order_on_device(&self) -> bool {
        !self.host_only
    }

    fn has_algebraic(&mut self, t: f64, u: &Vector<T>) -> Result<bool> {
        let mut m = u.duplicate();
        self.eval_kind(t, Kind::Mass, u, &mut m)?;
        let mut zeros = [m.host_view().iter().filter(|&&v| v == T::zero()).count() as f64];
        u.comm().all_reduce_in_place(&mut zeros, ReduceOp::Sum)?;
        Ok(zeros[0] > 0.0)
    }

    fn eval(&mut self, t: f64, f: Fun<'_, T>, x: &Vector<T>, out: &mut Vector<T>) -> Result<()> {
        let mut hold = None;
        let kind = self.fun_kind(f, &mut hold)?;
        self.eval_kind(t, kind, x, out)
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
        let mut hold = None;
        let kind = self.fun_kind(f, &mut hold)?;
        self.tangent_kind(t, kind, tan, x, dx, out)
    }

    fn solve_stage(
        &mut self,
        snes: &mut Snes<T>,
        t: f64,
        stage: Stage<'_, T>,
        x: &mut Vector<T>,
    ) -> Result<SnesInfo> {
        let mut hold = None;
        let kind = self.stage_kind_any(stage, &mut hold)?;
        self.solve_kind(snes, t, kind, stage.z, x)
    }

    fn jacobian(&mut self, t: f64, stage: Stage<'_, T>, x: &Vector<T>) -> Result<&CsrMat<T>> {
        let mut hold = None;
        let kind = self.stage_kind_any(stage, &mut hold)?;
        self.jacobian_kind(t, kind, x)
    }

    fn transposed_jacobian(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        x: &Vector<T>,
    ) -> Result<&CsrMat<T>> {
        let mut hold = None;
        let kind = self.stage_kind_any(stage, &mut hold)?;
        self.transposed_kind(t, kind, x)
    }

    fn dual_transposed_jacobians(
        &mut self,
        t: f64,
        stage: Stage<'_, T>,
        tan: Tangent<'_, T>,
        x: &Vector<T>,
        dx: &Vector<T>,
    ) -> Result<(&CsrMat<T>, &CsrMat<T>)> {
        let mut hold = None;
        let kind = self.stage_kind_any(stage, &mut hold)?;
        self.dual_transposed_kind(t, kind, tan, x, dx)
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
        let mut hold = None;
        let kind = self.stage_kind_any(stage, &mut hold)?;
        self.param_kind_add(t, kind, x, alpha, w, mu)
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
        let mut hold = None;
        let kind = self.stage_kind_any(stage, &mut hold)?;
        self.param_kind_dual(t, kind, tan, x, dx, alpha, w, mu)
    }

    fn mass_transposed(
        &mut self,
        t: f64,
        x: &Vector<T>,
        w: &Vector<T>,
        out: &mut Vector<T>,
    ) -> Result<()> {
        let mut m = self.work.take().unwrap_or_else(|| x.duplicate());
        let r = self.eval_kind(t, Kind::Mass, x, &mut m);
        let r = r.and_then(|()| out.pointwise_mult(&m, w));
        self.work = Some(m);
        r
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
        let tan = Tangent { dp, dz: None };
        let mut md = self.work.take().unwrap_or_else(|| x.duplicate());
        let r = self.tangent_kind(t, Kind::Mass, tan, x, dx, &mut md);
        let r = r.and_then(|()| out.pointwise_mult(&md, w));
        self.work = Some(md);
        r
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
        let kind = Kind::Slope(part);
        if let Some(xbar) = xbar {
            let jt = self.transposed_kind(t, kind, x)?;
            for (w, out) in w.iter().zip(xbar.iter_mut()) {
                if let Some(w) = w {
                    jt.mult(w, out)?;
                }
            }
        }
        if !mu.is_empty() {
            for (w, mu) in w.iter().zip(mu.iter_mut()) {
                if let Some(w) = w {
                    self.param_kind_add(t, kind, x, 1.0, w, mu)?;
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
        let kind = Kind::Slope(part);
        let tan = Tangent { dp, dz: None };
        if let Some((xb, xbd)) = xbar {
            let (jt, jdt) = self.dual_transposed_kind(t, kind, tan, x, dx)?;
            let mut tmp = x.duplicate();
            for (c, w) in w.iter().enumerate() {
                let Some(w) = w else { continue };
                jt.mult(w, &mut xb[c])?;
                jdt.mult(w, &mut xbd[c])?;
                if let Some(wd) = wd[c] {
                    jt.mult(wd, &mut tmp)?;
                    xbd[c].axpy(T::one(), &tmp)?;
                }
            }
        }
        if let Some((mu, hp)) = mu {
            let zero = x.duplicate();
            for (c, w) in w.iter().enumerate() {
                let Some(w) = w else { continue };
                let wd = wd[c].unwrap_or(&zero);
                self.param_kind_dual(t, kind, tan, x, dx, 1.0, (w, wd), (&mut mu[c], &mut hp[c]))?;
            }
        }
        Ok(())
    }
}

impl<T: RealScalar, M: Model<D> + 'static, I: Cost<D>, const D: usize> TimeCost<T, I>
    for GridOde<'_, T, M, D>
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
        self.terminal = terminal;
        let r = self.integral_add(cost, t, x, w, value);
        self.terminal = false;
        r
    }

    fn cost_gradients(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        grads: &mut [Vector<T>],
    ) -> Result<()> {
        self.terminal = terminal;
        let r = self.integrand_gradients(cost, t, x, grads);
        self.terminal = false;
        r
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
        self.terminal = terminal;
        let r = self.integrand_param_add(cost, t, x, w, mu);
        self.terminal = false;
        r
    }

    fn cost_gradients_dual(
        &mut self,
        cost: &I,
        terminal: bool,
        t: f64,
        x: &Vector<T>,
        dx: &Vector<T>,
        dp: &[f64],
        grads: (&mut [Vector<T>], &mut [Vector<T>]),
    ) -> Result<()> {
        self.terminal = terminal;
        let r = self.integrand_gradients_dual(cost, t, x, dx, dp, grads);
        self.terminal = false;
        r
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
        self.terminal = terminal;
        let r = self.integrand_param_dual(cost, t, x, dx, dp, w, mu);
        self.terminal = false;
        r
    }
}

impl<T: RealScalar, M, const D: usize> std::fmt::Debug for GridOde<'_, T, M, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GridOde")
            .field("dof", &D)
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}
