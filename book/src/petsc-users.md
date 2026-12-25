# For PETSc users

oxpetsc is a redesign, not a port. It has no C API and does not aim to agree with PETSc bit for
bit; PETSc is the reference its results and timings are checked against. This chapter maps what
you know onto it.

| PETSc | oxpetsc |
|---|---|
| `PetscInitialize`, `PetscFinalize` | `Env::init()`, `env.finalize()` |
| `PETSC_COMM_WORLD` | `env.world()` |
| options database, `-xxx_view` | `env.options()`, `Options::read`, `set_from_options` |
| `Vec`, `VecSet`, `VecAXPY`, `VecNorm` | `Vector<T>`, `set`, `axpy`, `norm(NormType)` |
| `VecGetArray` | `as_slice`, `as_mut_slice`, `host_view` (also for device vectors) |
| `Mat`, `MatSetValues`, `MatAssemblyEnd` | `MatBuilder::add`, `assemble()` giving a `CsrMat` |
| `MatMult` | `CsrMat::mult` |
| `KSPSetOperators`, `KSPSolve` | `Ksp::solve(&a, &b, &mut x)`: the operator is an argument |
| `KSPGetConvergedReason` | `info.reason`, with `info.reason.converged()` |
| `PCSetType` | `-pc_type`, or `Ksp` setters; the preconditioner is kept across solves while the matrix is |
| `MatSetNullSpace` | `NullSpace`, `Ksp::set_null_space` |
| `DMDACreate` | `DaBuilder` |
| `SNESSetFunction`, `SNESSetJacobian` | `Snes::solve(&mut problem, &mut x)` with a `NonlinearProblem`; Jacobians by AD |
| `TSSetRHSFunction`, `TSSetIFunction` | one `Model`, with `Terms::nonstiff` and `stiff` |
| `TSAdjointSolve` | `solve_recorded`, then `adjoint` |
| `DMPlex` | `Mesh` |
| `PetscCall(...)` | `?`, with `Result` |

## Differences to expect

- **Problems are traits, not callbacks.** There are no function pointers and no user context
  pointer: the type that implements `PointFunction`, `Model`, or `FeModel` holds its parameters.
- **Jacobians come from the residual.** Write the residual once, generic over `Scalar`. Hand
  Jacobians remain possible (`CsrMat::set_block`, `Scalar::with_derivatives`).
- **Errors are values.** A failed call returns `Err`; a solver that diverges is a `SolveInfo`
  reason, as in PETSc.
- **Options are read where used.** Each `read` names the option, its default, and a description.
- **Precision is a type parameter** (`Snes::<f64>`), not a build option.
- **Direct solvers, matchings, and multigrid are built in.** `-pc_type lu|cholesky` use our own
  supernodal factorizations; `-pc_type mg` and `-pc_type sa` replace PCMG and PCGAMG; `-pc_matching`
  reorders to avoid zero diagonals.
- **Options differ where oxpetsc does something different.** The compare scripts translate
  PETSc's options to oxpetsc's; the [options index](options-index.md) lists what exists here.
