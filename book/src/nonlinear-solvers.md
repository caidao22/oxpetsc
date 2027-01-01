# Nonlinear solvers

`Snes` solves `F(x) = 0` by Newton's method with a line search. It takes the problem through a
trait, `NonlinearProblem`, rather than through callbacks. For problems on a structured grid,
`GridResidual` (in `oxpetsc-dm`) implements the trait from a pointwise residual.

## A residual on a grid

A residual is a type that implements `PointFunction<DOF>`. It receives the stencil patch around
one grid point and returns the residual there. The function is generic over `Scalar`, so the same
code runs on `f64` and on the dual numbers that automatic differentiation uses. The solver
derives the exact Jacobian from it; you write no Jacobian.

This solves the Bratu problem `-u'' - lambda e^u = 0` on `(0, 1)` with `u = 0` at both ends. It
is the 1-D form of `oxpetsc/examples/snes-bratu-3d.rs`.

```rust
# extern crate oxpetsc;
use oxpetsc::{
    DaBuilder, Env, GlobalIndex, GridResidual, NormType, Patch, PointFunction, Result, Scalar,
    Snes, Stencil,
};

struct Bratu {
    lambda: f64,
    m: GlobalIndex,
}

impl PointFunction<1> for Bratu {
    fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
        let [u] = x[0];
        if x.i() == 0 || x.i() == self.m - 1 {
            return [u];
        }
        let h = 1.0 / (self.m - 1) as f64;
        let two = S::from_f64(2.0);
        let uxx = (two * u - x[-1][0] - x[1][0]) * S::from_f64(1.0 / h);
        [uxx - S::from_f64(h * self.lambda) * u.exp()]
    }
}

# fn main() -> Result<()> {
let env = Env::init()?;
let comm = env.world();
let da = DaBuilder::new_1d(comm, 33).stencil(Stencil::Star).build()?;
let bratu = Bratu { lambda: 1.0, m: da.mx() };

let mut snes = Snes::<f64>::new(comm);
snes.set_from_options(env.options())?;

let mut x = da.global_vector();
x.set(0.0);
let info = snes.solve(&mut GridResidual::new(&da, &bratu)?, &mut x)?;
assert!(info.reason.converged());
assert!(x.norm(NormType::Infinity)? > 0.1);
env.finalize()
# }
```

The patch is indexed by offsets from the point (`x[di]` in 1-D, `x[(di, dj)]` in 2-D, `x[(di, dj, dk)]` in 3-D), and each entry holds the
`DOF` unknowns at that point. `x.i()`, `x.j()`, and `x.k()` give the global position, so the
residual can treat the boundary itself, as above.

## Options

`Snes::set_from_options` reads the `-snes_` options, and the linear solver inside reads the
`-ksp_` and `-pc_` options. Useful ones:

| Option | Meaning |
|---|---|
| `-snes_monitor` | print the residual norm at each Newton step |
| `-snes_rtol`, `-snes_atol`, `-snes_max_it` | convergence tests |
| `-snes_jacobian ad\|fd` | exact Jacobian by automatic differentiation (default) or finite differences |
| `-snes_type newtontr` | limit each step by a trust region instead of a line search: `-snes_tr_delta0` for the first radius |
| `-snes_ksp_ew` | Eisenstat-Walker forcing terms (see below) |
| `-pc_type mg` | geometric multigrid on the grid's own hierarchy |

The complete list is in the [options index](options-index.md).

## Forcing terms

By default every Newton step solves its linear system to the `Ksp`'s `rtol`. Early steps do not
need that accuracy: the Newton direction is poor anyway. `-snes_ksp_ew` chooses the tolerance of
each step by Eisenstat and Walker's formula, loose at first and tighter as the residual falls,
which saves Krylov iterations on hard problems. `-snes_ksp_ew_version 1|2|3|4` picks the
formula (the default is PETSc's), and `-snes_ksp_ew_rtol0`, `-snes_ksp_ew_rtolmax`, and
`-snes_ksp_ew_gamma` set its constants. In code, `Snes::set_eisenstat_walker(Some(EisenstatWalker::default()))`
does the same. The `Ksp`'s `rtol` is restored when the solve ends.

## What else the problem provides

A `NonlinearProblem` can also supply a null space, a coarse hierarchy for multigrid, the matrix
that preconditions, and field splits. `GridResidual` provides these for grid problems; the finite
element chapters show the same traits at work on meshes.
