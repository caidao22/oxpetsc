# Introduction

oxpetsc is a Rust toolkit for the scalable solution of partial differential equations. It is a
redesign of PETSc, not a port: C PETSc is the reference against which oxpetsc is tested and
benchmarked, and oxpetsc aims to be better than it. C API and ABI compatibility are not goals.

This manual explains the concepts and shows how to do common tasks. The [API reference](https://caidao22.github.io/oxpetsc/api/oxpetsc/) (rustdoc)
lists every public item; the design document (`docs/design.md`) explains why the library is the
way it is.

## What is here

| Crate | Contents |
| --- | --- |
| `oxpetsc-core` | MPI communicators, options, errors, scalar types, logging |
| `oxpetsc-vec` | distributed vectors, layouts, the GPU device |
| `oxpetsc-mat` | sparse matrices, products, orderings, matchings |
| `oxpetsc-ksp` | Krylov solvers and preconditioners: ILU, Schwarz, LU, Cholesky, multigrid, BoomerAMG |
| `oxpetsc-dm` | structured grids (`Da`) and unstructured meshes (`Mesh`) |
| `oxpetsc-snes` | Newton's method |
| `oxpetsc-ts` | time stepping with discrete adjoints |
| `oxpetsc-fe`, `oxpetsc-fv` | finite elements and finite volumes |
| `oxpetsc` | all of the above in one crate |

Applications depend on `oxpetsc` and use `oxpetsc::...` throughout this manual.

## Conventions

- Operations that every process of a communicator must call are *collective*. Each function's
  documentation says whether it is.
- Every fallible operation returns `oxpetsc::Result`, and errors name their kind.
- Code in this manual is compiled by `mdbook test`, so it matches the code.
