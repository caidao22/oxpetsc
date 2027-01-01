# Finite elements and finite volumes

## Meshes

`Mesh` (in `oxpetsc-dm`) holds triangles, tetrahedra, quadrilaterals, or hexahedra, one cell type
per mesh. It reads Gmsh MSH 2.2 and 4.1 files and writes VTU. `Mesh::distribute` partitions a mesh
over the processes along a Hilbert curve and adds a layer of ghost cells; `Mesh::refine` refines
it in place. The options `-dm_refine` and `-dm_refine_hierarchy` refine at start-up; the
hierarchy's coarser meshes become the levels of `-pc_type mg`.

## Finite elements

`oxpetsc-fe` has Lagrange spaces of degree 1 and 2 (P1, P2, Q1, Q2) on those cells, symmetric
quadrature on simplices and Gauss tensor rules on tensor cells, and Dirichlet constraints taken
from the model. An `FeModel` states the weak form as two functions: `f0` for the terms with the
test function, and `f1` for those with its gradient. Natural boundary terms come from
`FeModel::boundary`. Jacobians and products are derived by automatic differentiation of the same
code, as for grid residuals.

## A worked example

The weak form of `-lap u = 1` with `u = 0` on the boundary: `f0` is the source and `f1` the
gradient of the solution, both at one quadrature point. The model is generic over the scalar
`S`, so the Jacobian comes from automatic differentiation of the same code. This follows
`oxpetsc/examples/fe-poisson/`.

```rust,no_run
# extern crate oxpetsc;
use oxpetsc::{
    Env, FeModel, FeResidual, Integrands, Mesh, QuadPoint, Result, Scalar, Snes, SpaceBuilder,
};

struct Poisson;

impl FeModel<1, 2> for Poisson {
    fn eval<S: Scalar>(&self, p: &QuadPoint<S, 1, 2>, r: &mut Integrands<S, 1, 2>) {
        r.f0 = [S::one()];
        r.f1 = [p.grad[0]];
    }

    fn dirichlet<S: Scalar>(&self, _group: &str, _x: &[S; 2]) -> [S; 1] {
        [S::zero()]
    }
}

# fn main() -> Result<()> {
let env = Env::init()?;
let comm = env.world();
let mesh = Mesh::read_gmsh(comm, "square.msh")?.distribute()?;
let space = SpaceBuilder::new(&mesh)
    .degree(2)
    .dirichlet_boundary()
    .from_options(env.options())?
    .build()?;
let mut problem: FeResidual<f64, _, 1, 2> = FeResidual::new(&space, &Poisson)?;
let mut u = space.global_vector();
let mut snes = Snes::<f64>::new(comm);
snes.set_from_options(env.options())?;
snes.solve(&mut problem, &mut u)?;
# env.finalize()
# }
```

The type parameters of `FeModel<C, D>` are the number of components and the dimension. A model
for two components (elasticity) fills `f0` and `f1` with two entries each, and the same code
runs on triangles, quadrilaterals, and, with `D = 3`, tetrahedra and hexahedra. The linear
solver reads `-ksp_` and `-pc_`, so `-pc_type mg` and `-pc_type sa` apply as usual.

Mixed spaces use named fields (`SpaceBuilder::field`), such as Taylor-Hood P2-P1 for Stokes.
`-pc_type fieldsplit` then takes the splits and the preconditioner matrix from the problem.

`FeResidual` implements `NonlinearProblem`, so `Snes::solve` takes it as it takes `GridResidual`.
`FeOde` does the same for time stepping, with adjoints (see [Time stepping and
adjoints](time-stepping.md)). The examples
`fe-poisson`, `fe-elasticity`, `fe-heat` (heat equation), and `fe-stokes` in `oxpetsc/examples` are
complete programs.

Useful options:

| Option | Meaning |
|---|---|
| `-fe_reorder rcm\|none` | number the owned nodes in reverse Cuthill-McKee order (default `rcm`), so products miss the cache less |
| `-pc_type mg` | on P2 problems, p-multigrid down to P1, then smoothed aggregation; on refined meshes, geometric levels |
| `-pc_type sa` | smoothed aggregation, with the near-null space (rigid-body modes in elasticity) from the problem; `-mg_sa_threshold` and `-mg_sa_distance` override the automatic choices; for P2 spaces use `-pc_type mg`, which coarsens in degree first and takes fewer iterations |

## On the GPU

Register an `FeModel` with `oxpetsc_build::fe_models` in the build script (and an `FeTimeModel`
with `fe_time_models`), and `-device cuda` assembles residuals and Jacobians on the device, and
solves there as well. See the [GPU chapter](gpus.md). `-fe_device_assembly colors` makes the
sums repeatable.

## Finite volumes

`oxpetsc-fv` has `FvModel`, which gives the fluxes and boundary states over the scalar type (with
`rusanov` and `hll` Riemann solvers), and `FvOde` for TS: upwind or least-squares reconstruction
with PETSc's limiters, automatic Jacobians, and adjoints. `-ts_type ssp` selects the strong
stability preserving methods. `oxpetsc/examples/fv-advection.rs` solves advection and shallow water.
