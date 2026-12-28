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
keeps states only and recomputes each step. See the [options index](options-index.md). Hessian-vector products come from forward-over-reverse
differentiation of the same tape.

## Adaptive steps

`-ts_adapt_type basic` (the default for methods with an embedded error estimate) is PETSc's controller.
`-ts_atol` and `-ts_rtol` set the tolerances, and `-ts_monitor` prints each step.
