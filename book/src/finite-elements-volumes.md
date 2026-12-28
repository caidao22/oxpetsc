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

Mixed spaces use named fields (`SpaceBuilder::field`), such as Taylor-Hood P2-P1 for Stokes.
`-pc_type fieldsplit` then takes the splits and the preconditioner matrix from the problem.

`FeResidual` implements `NonlinearProblem`, so `Snes::solve` takes it as it takes `GridResidual`.
`FeOde` does the same for time stepping, with adjoints. The examples
`fe-poisson`, `fe-elasticity`, `fe-heat` (heat equation), and `fe-stokes` in `oxpetsc/examples` are
complete programs.

Useful options:

| Option | Meaning |
|---|---|
| `-fe_reorder rcm\|none` | number the owned nodes in reverse Cuthill-McKee order (default `rcm`), so products miss the cache less |
| `-pc_type mg` | on P2 problems, p-multigrid down to P1, then smoothed aggregation; on refined meshes, geometric levels |
| `-pc_type sa` | smoothed aggregation, with the near-null space (rigid-body modes in elasticity) from the problem |

## Finite volumes

`oxpetsc-fv` has `FvModel`, which gives the fluxes and boundary states over the scalar type (with
`rusanov` and `hll` Riemann solvers), and `FvOde` for TS: upwind or least-squares reconstruction
with PETSc's limiters, automatic Jacobians, and adjoints. `-ts_type ssp` selects the strong
stability preserving methods. `oxpetsc/examples/fv-advection.rs` solves advection and shallow water.
