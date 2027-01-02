# Examples

Each example is a complete program. Build and run one with

```sh
cargo run --release --no-default-features --example ksp-poisson -- -ksp_type cg -ksp_monitor
```

(drop `--no-default-features` to use MPI, then `mpiexec -n 4 target/release/examples/<name>`).
Every program takes oxpetsc's options; add `-help` to list them. The names start with the
library area: `ksp` (linear solvers), `snes` (nonlinear solvers), `ts` (time stepping), `fe`
(finite elements on unstructured meshes), `fv` (finite volumes). The last column is the PETSc
tutorial each one ports, which `make compare` runs beside it.

Some examples add options of their own, listed under their own section in `-help`: for instance
`ts-grayscott` takes `-forwardonly`, `-implicitform`, `-ts_adjoint_view_solution`, and
`-save_field <file>`, which writes the final state as rows of `i j u v` for plotting.

## Start here

| Example | What it shows | PETSc |
| --- | --- | --- |
| [`ksp-poisson`](ksp-poisson.rs) | Assemble a 2-D Laplacian, solve it with any Krylov method and preconditioner, check the error. The smallest complete program. | `ksp ex2` |
| [`snes-bratu-3d`](snes-bratu-3d.rs) | A nonlinear problem on a structured grid; Jacobians by hand, finite differences, AD, or matrix-free. | `snes ex14` |
| [`snes-cavity`](snes-cavity) | Driven cavity: a residual written once as a pointwise function gives the AD Jacobian, and runs on the GPU. | `snes ex19` |
| [`ts-vanderpol`](ts-vanderpol.rs) | A small ODE with its gradient from the discrete adjoint; time steppers, adaptivity, checkpoint schedules. | `ts ex20adj` |

## Linear and nonlinear solvers

| Example | What it shows | PETSc |
| --- | --- | --- |
| [`ksp-multigrid`](ksp-multigrid.rs) | Geometric multigrid on a structured grid: V- and W-cycles, smoothers, Galerkin or rediscretized coarse operators, Neumann conditions. | `ksp ex29` |
| [`snes-periodic-1d`](snes-periodic-1d.rs) | Periodic grids: coupling across the boundary and colorings. | `snes ex78` |

## Time stepping and adjoints

| Example | What it shows | PETSc |
| --- | --- | --- |
| [`ts-hessian`](ts-hessian.rs) | Second-order adjoints: the gradient and a Hessian-vector product from one recorded run, checked against central differences of the gradient. | none |
| [`ts-grayscott`](ts-grayscott) | Gray-Scott reaction-diffusion on a periodic grid: implicit stages with multigrid, the adjoint for the whole state, in parallel and on the GPU. | `ts ex5adj` |
| [`ts-generator`](ts-generator.rs) | A swing equation with a fault: an integral cost and its gradients for the initial state and a parameter. | `ts ex9adj` |

`ts-grayscott` and `fe-heat` run their time stepping on the GPU with `-device cuda` (build with
`--features oxpetsc/cuda`): implicit stages, adjoints, tangents, and Hessian products stay in CUDA
memory, and checkpoints stay on the host.

## Finite elements and finite volumes

| Example | What it shows | PETSc |
| --- | --- | --- |
| [`fe-poisson`](fe-poisson) | Poisson on triangle, tetrahedron, quadrilateral, and hexahedron meshes, P1, P2, Q1, Q2; distributed meshes; AD Jacobians. | `snes ex12` |
| [`fe-elasticity`](fe-elasticity) | Vector fields, constrained components, natural boundary terms, rigid-body near-null spaces for smoothed aggregation. | `snes ex17` |
| [`fe-stokes`](fe-stokes) | Mixed Taylor-Hood elements and field-split preconditioners (additive, multiplicative, Schur). | `snes ex62` |
| [`fe-heat`](fe-heat) | The heat equation on a mesh: implicit and explicit steps, lumped or consistent mass, `FeOde`. | `ts ex45` |
| [`fv-advection`](fv-advection.rs) | Finite volumes: advection and shallow water with limited reconstruction and SSP steps. | `ts ex11` |

A program in a directory (`snes-cavity/`, `fe-poisson/`, ...) keeps its pointwise or element
functions in a second file, which the build script compiles for the GPU
(see [`oxpetsc/build.rs`](../build.rs)); read `main.rs` first.
