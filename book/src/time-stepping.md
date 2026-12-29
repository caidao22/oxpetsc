# Time stepping and adjoints

`Ts` integrates `u' = f(t, u)`, or an IMEX split of it, and can differentiate the result. The
right-hand side is a `Model`, written once. The integrator is a choice of option
(`-ts_type rk|dirk|arkimex|bdf|cn|beuler|ssp`), so the same model runs with an explicit,
implicit, or IMEX method.

## A model

A `Model<DOF>` fills a `Terms` with two parts: `nonstiff`, which every method may treat
explicitly, and `stiff`, which IMEX methods treat implicitly. The right-hand side is generic over
`Scalar`, so Jacobians, tangents, and adjoints come from automatic differentiation of the same
code. Parameters arrive in `Params`.

This is the van der Pol oscillator `y' = z`, `z' = mu ((1 - y^2) z - y)` with `mu` as parameter 0.
It follows `oxpetsc/examples/ts-vanderpol.rs`.

```rust
# extern crate oxpetsc;
use oxpetsc::{Env, GridOde, Model, Params, Patch, Result, Scalar, Terms, Ts, TsType};

struct VanDerPol;

impl Model<2> for VanDerPol {
    fn eval<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
        let [y, z] = *u.center();
        eq.nonstiff = [z, S::zero()];
        eq.stiff = [S::zero(), p.global(0) * ((S::one() - y * y) * z - y)];
    }
}

# fn main() -> Result<()> {
let env = Env::init()?;
let comm = env.world();
let mu = 2.0;

let da = Ts::<f64>::system_grid(comm, 2)?;
let mut ts = Ts::<f64>::new(comm);
ts.set_type(TsType::Rk);
ts.set_max_time(1.0).set_time_step(0.01);
ts.set_from_options(env.options())?;

let mut u = da.global_vector::<f64>();
u.as_mut_slice().copy_from_slice(&[2.0, 0.0]);
let params = [mu];
let mut ode = GridOde::new(&da, &VanDerPol, &params)?;
let mut rec = ts.solve_recorded(&mut ode, &mut u)?;

// Derivatives of y(T) and z(T) with respect to the initial state and to mu.
let mut lambda = [da.global_vector::<f64>(), da.global_vector::<f64>()];
lambda[0].as_mut_slice().copy_from_slice(&[1.0, 0.0]);
lambda[1].as_mut_slice().copy_from_slice(&[0.0, 1.0]);
let mut dmu = vec![vec![0.0], vec![0.0]];
rec.adjoint(&mut lambda, &mut dmu)?;
assert!(dmu[0][0].is_finite());
env.finalize()
# }
```

`Ts::system_grid` makes the grid for a system of `DOF` unknowns without space (an ODE). For a
PDE, use a `Da` and `GridOde`, or a finite element space and `FeOde`.

`solve_recorded` stores a tape of the steps. `adjoint` then runs it backward. Each entry of
`lambda` starts as the gradient of one output with respect to the final state, and ends as its
gradient with respect to the initial state; `dmu` receives the gradients with respect to the
parameters. The adjoint is the discrete adjoint of the steps taken, so it agrees with finite
differences of the computed solution to rounding.

## Memory for the tape

By default the tape keeps every step. For long runs, checkpointing trades recomputation for
memory: `-ts_trajectory_max_cps_ram` limits the checkpoints kept in memory,
`-ts_trajectory_memory_type revolve|cams` picks the schedule, and `-ts_trajectory_solution_only`
keeps states only and recomputes each step. See the [options index](options-index.md). Checkpoints are
always kept in host memory, also with `-device cuda`.

A recording can be reused: run any number of adjoints, tangents, and Hessian products on it.

## Tangents

The tangent is the forward counterpart of the adjoint. Given a direction `du0` in the initial
state and `dp` in the parameters, `tangent` returns the change `du` of the final state. It costs
one pass for one direction, where the adjoint costs one pass for one output, so it is the better
choice with few inputs and many outputs.

```rust
# extern crate oxpetsc;
# use oxpetsc::{Env, GridOde, Model, Params, Patch, Result, Scalar, Terms, Ts};
# struct VanDerPol;
# impl Model<2> for VanDerPol {
#     fn eval<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
#         let [y, z] = *u.center();
#         eq.nonstiff = [z, p.global(0) * ((S::one() - y * y) * z - y)];
#     }
# }
# fn main() -> Result<()> {
# let env = Env::init()?;
# let comm = env.world();
# let da = Ts::<f64>::system_grid(comm, 2)?;
# let mut ts = Ts::<f64>::new(comm);
# ts.set_max_time(1.0).set_time_step(0.01);
# let mut u = da.global_vector::<f64>();
# u.as_mut_slice().copy_from_slice(&[2.0, 0.0]);
# let params = [2.0];
# let mut ode = GridOde::new(&da, &VanDerPol, &params)?;
# let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
let mut du0 = da.global_vector::<f64>();
du0.as_mut_slice().copy_from_slice(&[1.0, 0.0]);
let mut du = da.global_vector::<f64>();
// A perturbation of y(0), with mu unchanged.
rec.tangent(&du0, &[0.0], &mut du)?;
assert!(du.as_slice()[0].is_finite());
# env.finalize()
# }
```

## Cost functionals

A cost is an integral over time, a function of the final state, or both. A type that implements
`Cost<DOF>` gives the integrand (and a terminal term when `TERMINAL` is true) as generic code,
so its derivatives come from automatic differentiation too. `adjoint_with_cost` returns the
gradients of the cost and its value. `oxpetsc/examples/ts-generator.rs` is a complete example,
with a cost of the generator's rotor angle.

```rust
# extern crate oxpetsc;
# use oxpetsc::{Cost, Env, GridOde, Model, Params, Patch, Result, Scalar, Terms, Ts};
# struct VanDerPol;
# impl Model<2> for VanDerPol {
#     fn eval<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
#         let [y, z] = *u.center();
#         eq.nonstiff = [z, p.global(0) * ((S::one() - y * y) * z - y)];
#     }
# }

# struct Energy;
impl Cost<2> for Energy {
    const TERMINAL: bool = false;

    fn costs(&self) -> usize {
        1
    }

    // The integrand of J = integral of (y^2 + z^2) / 2 dt.
    fn integrand<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, _p: &Params<S>, r: &mut [S]) {
        let [y, z] = *u.center();
        r[0] = (y * y + z * z) * S::from_f64(0.5);
    }
}
# fn main() -> Result<()> {
# let env = Env::init()?;
# let comm = env.world();
# let da = Ts::<f64>::system_grid(comm, 2)?;
# let mut ts = Ts::<f64>::new(comm);
# ts.set_max_time(1.0).set_time_step(0.01);
# let mut u = da.global_vector::<f64>();
# u.as_mut_slice().copy_from_slice(&[2.0, 0.0]);
# let params = [2.0];
# let mut ode = GridOde::new(&da, &VanDerPol, &params)?;
# let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
let mut lambda = [da.global_vector::<f64>()];
let mut mu = vec![vec![0.0]];
let mut value = [0.0];
rec.adjoint_with_cost(&Energy, &mut lambda, &mut mu, &mut value)?;
// mu[0][0] is dJ/dmu, lambda[0] holds dJ/du(0), and value[0] is J.
assert!(value[0] > 0.0);
# env.finalize()
# }
```

## Hessian-vector products

`hessian_product` differentiates the adjoint again, forward over reverse. For a direction
`(du0, dp)` it returns the product of the cost's Hessian with it, in the same shape as the
gradient: `hu` for the initial state and `hp` for the parameters. It runs on the recording of
the same forward solve, so a Newton-CG optimizer needs one forward run and then one such pass
per CG step.

```rust
# extern crate oxpetsc;
# use oxpetsc::{HessianProduct, Env, GridOde, Model, Params, Patch, Result, Scalar, Terms, Ts};
# struct VanDerPol;
# impl Model<2> for VanDerPol {
#     fn eval<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
#         let [y, z] = *u.center();
#         eq.nonstiff = [z, p.global(0) * ((S::one() - y * y) * z - y)];
#     }
# }

# fn main() -> Result<()> {
# let env = Env::init()?;
# let comm = env.world();
# let da = Ts::<f64>::system_grid(comm, 2)?;
# let mut ts = Ts::<f64>::new(comm);
# ts.set_max_time(1.0).set_time_step(0.01);
# let mut u = da.global_vector::<f64>();
# u.as_mut_slice().copy_from_slice(&[2.0, 0.0]);
# let params = [2.0];
# let mut ode = GridOde::new(&da, &VanDerPol, &params)?;
# let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
let mut lambda = [da.global_vector::<f64>()];
lambda[0].as_mut_slice().copy_from_slice(&[1.0, 0.0]); // the cost is y(T)
let mut mu = vec![vec![0.0]];
let mut du0 = da.global_vector::<f64>();
du0.as_mut_slice().copy_from_slice(&[0.0, 1.0]);
let mut hu = [da.global_vector::<f64>()];
let mut hp = [vec![0.0]];
rec.hessian_product(
    &mut lambda,
    &mut mu,
    HessianProduct { du0: &du0, dp: &[0.3], hu: &mut hu, hp: &mut hp },
)?;
# env.finalize()
# }
```

After the call `lambda` and `mu` hold the gradient, as `adjoint` would give. The example
`oxpetsc/examples/ts-hessian.rs` checks the product against central differences of the gradient,
for a direction in each of the initial state and the parameter. They agree to 8 digits.
Hessian products with a cost use `hessian_product_with_cost`.

## Partial differential equations

`GridOde` takes a model over a structured grid (`Da`), with the stencil in `Patch`. `FeOde`
does the same for finite elements: an `FeTimeModel` gives the mass term, the flux, and the source
and Dirichlet values as functions of time, and `FeCost` is the corresponding cost. Everything
above works unchanged: `solve_recorded`, `adjoint`, `adjoint_with_cost`, `tangent`, and
`hessian_product`. `oxpetsc/examples/fe-heat/` shows a heat equation on an unstructured mesh, and
`oxpetsc/examples/ts-grayscott/` a reaction-diffusion system on a grid, both with adjoints. The
stage solves use the usual `-ksp_` and `-pc_` options, and `-pc_type mg` or `sa` works as for
steady problems. The [GPU chapter](gpus.md) shows how to run them on the device.

## Adaptive steps

`-ts_adapt_type basic` (the default for methods with an embedded error estimate) is PETSc's controller.
`-ts_atol` and `-ts_rtol` set the tolerances, and `-ts_monitor` prints each step.
