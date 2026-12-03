# oxpetsc design (draft)

oxpetsc is a Rust-native toolkit for scalable PDE solvers. It covers PETSc's functionality and aims
to improve on it in precision, safety, threading, extensibility, and build. It is a redesign, not
a port: C PETSc is the reference that oxpetsc is tested and benchmarked against, not an interface
it must keep.

## 1. Goals and non-goals

Goals:

- Every scalar type in one build, including mixed precision.
- Separate local and global index types, so large problems do not pay 64 bits everywhere.
- Memory safety and thread safety enforced by the compiler.
- Run-time selection and composition of solvers from options, as in PETSc.
- Performance equal to or better than C PETSc on the same problems.

Non-goals:

- Compatibility with the C API, the C ABI, or the private headers.
- Bit-for-bit agreement with C PETSc. Results agree within tolerances.
- Fortran support. A C or Python layer can be added later on top of the Rust API.

## 2. Principles

- **Keep PETSc's run-time composability.** The options database selects implementations, and
  users can nest solvers, for example `-pc_type fieldsplit -fieldsplit_0_pc_type gamg`.
- **Static types for kernels, dynamic types for composition.** Numerical kernels are generic and
  compiled per type. Solvers, preconditioners, and operators connect through trait objects, so
  the framework is not compiled once per type combination.
- **Errors are values.** Functions return `Result`. A panic is a bug and aborts the program.
- **Collective operations are explicit.** Documentation marks each collective method, and
  types make the communicator visible.

## 3. Crate layout

The crates follow PETSc's package layers. A crate depends only on the crates below it.

| Crate | PETSc counterpart | Contents |
| --- | --- | --- |
| `oxpetsc-core` | `sys` | communicator, options, errors, logging, viewers |
| `oxpetsc-vec` | `vec` | layout, vector, index sets, star forest communication |
| `oxpetsc-mat` | `mat` | operators, sparse and dense matrices, assembly |
| `oxpetsc-ksp` | `ksp` | Krylov methods and preconditioners |
| `oxpetsc-snes` | `snes` | nonlinear solvers |
| `oxpetsc-ts` | `ts` | time integrators and adjoints |
| `oxpetsc-tao` | `tao` | optimization |
| `oxpetsc-dm` | `dm` | structured and unstructured meshes |
| `oxpetsc` | | re-exports all of the above |

## 4. Numeric types

- `trait Scalar` is implemented for `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`. Half and
  quad precision are optional features. Each scalar has an associated `Real` type for norms.
- Index types are fixed, not generic: local indices are `i32`, global indices are `i64`, and
  offsets into entry arrays are `usize`. Local matrix storage then stays 32-bit when the global
  problem needs 64-bit indices. The Cargo feature `local-index-64` makes local indices 64-bit.
- Signed indices pass to hypre, MUMPS, METIS, SuperLU, and MPI without copies.
- The public API has no negative sentinel values. `Option` expresses an ignored or unmapped
  entry, so a negative index is always a bug.
- Mixed precision uses adapters. For example, `Cast<Pc<f32>>` implements
  `Preconditioner<f64>` and converts at its boundary.

## 5. Parallel model

- `oxpetsc-core` has its own thin communication layer. It exposes only what oxpetsc needs:
  nonblocking point-to-point, collectives, neighborhood collectives, and shared-memory windows.
  The MPI backend uses the raw `mpi-sys` bindings. `ferrompi` is the alternative to evaluate.
  Other backends, such as serial or threads as ranks, implement the same layer.
- `Layout` (PETSc's `PetscLayout`) holds ownership ranges. Objects share it through `Arc`.
- A star forest (PETSc's `PetscSF`) is the single communication primitive. Ghost updates,
  scatters, and matrix assembly use it.
- Split-phase communication returns a guard: `let pending = v.ghost_update_begin()?;` and later
  `pending.end()?`. The borrow checker prevents use of the vector between begin and end.
- Objects are `Send`. Threads inside a process use `rayon` where it pays off.

## 6. Object model

- There is no reference-counted base object. Objects are plain Rust values, shared through `Arc`
  where sharing is necessary.
- **Solvers borrow operators per call.** `ksp.solve(&a, &b, &mut x)` instead of
  `KSPSetOperators()` followed by `KSPSolve()`. A solver keeps only derived data, such as a
  factorization, together with the operator's state number, and redoes its setup when the
  state changes. The user can update matrix values between solves without shared mutable state.
- **Assembly is typed.** A `MatBuilder` collects entries, including off-process entries.
  `assemble()` consumes it and returns a `Mat`. Use of an unassembled matrix does not compile.
- **Implementations come from registries.** Each family (`Ksp`, `Pc`, `Mat`, ...) maps names to
  constructors, as the `*Register()` functions do. Users register their own implementations.
- **Matrix-free operators need no special type.** Any type that implements `Operator<T>` is an
  operator. This replaces `MatShell` and `PCShell`.
- **Optional operations are separate traits**, for example `GetDiagonal<T>`. A solver that needs
  an optional operation asks for it and gets a clear error when the operator does not provide it.
- **Auxiliary data is typed.** Struct fields and trait methods replace `PetscObjectCompose()`.
  An `Any`-based extension map is available for the rare dynamic case.

## 7. Options

- The options database keeps PETSc's syntax: `-prefix_ksp_type gmres`.
- Every configurable object has `from_options(prefix)` and an equivalent typed builder for
  configuration in code.
- Options are typed when read. A wrong value is an error that names the option.
- Unused options are reported at the end of the run, as `-options_left` does.

## 8. Vectors and matrices

- `Vector<T>` owns its local storage. `as_slice()` and `as_mut_slice()` replace
  `VecGetArray()` and `VecRestoreArray()`.
- Storage is a type behind the vector from the start, so a device memory space can be added
  without changing the vector API.
- The first matrix formats are CSR (PETSc's AIJ) and dense, sequential and MPI. The MPI CSR matrix
  splits each local row block into diagonal and off-diagonal parts, as in PETSc.

## 9. Solvers

- `Ksp<T>`: CG, GMRES, FGMRES, BiCGStab, and others. Monitors and convergence tests are closures.
- `Pc<T>`: Jacobi, block Jacobi and ILU, ASM, multigrid, field split, GAMG.
- External packages (hypre, MUMPS, SuperLU_DIST, ParMETIS) sit behind Cargo features as FFI
  wrappers. A package built for one scalar type is available only for that type.
- `Snes<T>` and `Ts<T>` take residual and Jacobian closures or traits, with no `void *` context.
- `Ts` supports adjoints from the start, with checkpointing strategies as a trait.
- Jacobians come from user code, finite differences with coloring, or automatic differentiation.
  Rust's automatic differentiation (Enzyme) is experimental and needs nightly Rust, so it is an
  optional feature.

## 10. Errors and logging

- `Error` holds a kind (comparable to PETSc's error classes), a message, and a chain of contexts
  that records where the error passed through.
- An error on one rank does not make the operation fail on the others. `comm.all_ok(result)`
  makes a result collective where the algorithm needs it.
- Events and stages work as in `-log_view`, including flop counts, so performance can be compared
  with C PETSc directly.

## 11. Verification and benchmarks

- Each crate has unit tests and property tests (for example, sorted output is a permutation of
  the input).
- **Reference tests against C PETSc.** A test crate, behind a feature, links C PETSc. It solves
  the same problems in both and compares solutions within tolerances, iteration counts, and time.
- PETSc tutorials are ported as examples and regression tests, starting with
  `src/ksp/ksp/tutorials/ex2.c` (Poisson).
- MPI tests run under `mpiexec` with several process counts. CI runs all tests.

## 12. Documentation

Documentation comes from the code or is tested against it, so it cannot drift from the code.

| Layer | Tool | Contents | Kept correct by |
| --- | --- | --- | --- |
| API reference | rustdoc | every public item, cross-linked | `missing_docs`, `missing_errors_doc`, broken intra-doc links as errors, doctests |
| User manual | mdBook | concepts and how-to guides: options, parallel model, assembly, solvers, mixed precision | `mdbook test` compiles its code blocks |
| Tutorials | `examples/` | ported PETSc tutorials | `make compare` against C PETSc |
| Developer documents | `docs/` | this design, decisions, conventions, benchmark method | review |

- **Options are declared once.** Each configurable object declares its options in a table with
  name, type, default, choices, and a one-line description. The same table drives parsing,
  `-help` output, the options section of the object's rustdoc page, an options index in the
  manual, and suggestions for misspelled options left unused.
- **Doc comments have required parts**, listed in `docs/conventions.md`: whether the function is
  collective, an `# Errors` section that names the error kinds, and on main entry points an
  `# Examples` section that runs as a doctest on one process. MPI behavior is shown in
  `examples/` and tested in `oxpetsc-mpitest`, because doctests do not run under `mpiexec`.
- **Intra-doc links replace `.seealso`.** A renamed item breaks the documentation build.
- **The manual has a guide for PETSc users.** It maps PETSc calls to oxpetsc, for example
  `KSPSetOperators()` and `KSPSolve()` to `Ksp::solve`. API pages name their PETSc counterpart.
- **Math** renders with KaTeX in rustdoc and MathJax in mdBook.
- `CHANGELOG.md` records each change that users see.
- `make docs` builds rustdoc and the manual. Where they are hosted is decided with the repository
  hosting (decision 5).

Order of work: lints, `# Errors` sections, doctests, and conventions now; the options table with
SNES in M2; the manual and its PETSc guide before oxpetsc is presented.

## 13. Roadmap

| Milestone | Contents | Done when |
| --- | --- | --- |
| M0 | rename the repository; `oxpetsc-core`: communicator, options, errors, logging | unit tests pass under MPI |
| M1 | layout, vector, star forest, CSR matrix (sequential and MPI), CG, GMRES, Jacobi, block Jacobi with ILU(0) | ex2 matches C PETSc within tolerances; timing is comparable; a mixed-precision run works |
| M2 | Newton line search, structured grid (like DMDA), finite differences with coloring | a nonlinear tutorial, for example SNES ex19, matches C PETSc |
| M3 | time integrators with adjoints, GAMG or hypre, MUMPS | a TS adjoint tutorial matches C PETSc |
| M4 | unstructured meshes (like DMPlex), TAO | to be planned after M3 |

### M1 results

- `make compare` builds PETSc's `ex2.c` against a PETSc installation and runs it beside the
  oxpetsc port. Over 117 configurations (CG and GMRES; no preconditioner, Jacobi, ILU(0), and
  block Jacobi; three grids; 1, 2, and 4 processes), iteration counts are equal and error norms
  agree to the printed six digits, with at most a difference in the last one. Residual histories
  agree to about 1e-11 relative.
- The comparison runs both programs and compares their output, so M1 needs no C bindings.
- A single-precision preconditioner inside a double-precision solve gives the same iteration
  counts on ex2. Because rounding makes the preconditioner nonlinear, left-preconditioned GMRES
  and CG then reach an error floor of a few single-precision ulps of the solution. Flexible
  GMRES removes the floor and is planned for M2.
- `scripts/bench-ex2.py` times both versions of ex2 against PETSc built with `-O3` and OpenBLAS
  0.3.20 (AVX-512 kernels, one thread). On 300x300 and 1000x1000 grids and 1, 2, and 4 processes,
  the oxpetsc solve takes 0.94 to 1.05 of the C time. With PETSc's own loops in VecMDot
  (`-vec_mdot_use_gemv 0`) the range is 0.82 to 1.03.
- oxpetsc is faster in the ILU(0) solves (0.84 to 0.92 of the C time) and in VecMDot against
  PETSc's own loops (0.67 to 0.99). It is slower than OpenBLAS in VecNorm (1.17 to 1.32 at
  1000x1000) and in VecMDot through gemv (1.05 to 1.14). The matrix product is up to 9 percent
  slower on 2 and 4 processes. More partial-sum lanes or AVX-512 code do not close the gap to
  OpenBLAS. The gap remains on 32 MB vectors, which both read from memory.
- Assembly buckets entries by row and sorts each row, and skips the bucket copy when entries come
  in row order. It sizes the CSR arrays exactly. On 1000x1000 it takes 0.06 s instead of 0.30 s,
  and the total time of ex2 is 0.98 to 1.02 of the C time on 1, 2, and 4 processes.
- CG computes `w = A p` into `z`, as PETSc does. With four work vectors instead of three, the
  4-process run had 6 times more last-level cache store misses and was 15 percent slower.
- `Ksp` keeps its work vectors across solves. The first solve still takes the page faults of
  fresh memory inside its kernels.
- Kernels that made this possible: skipping rows without off-process entries in the matrix
  product; L and U stored apart, U in reverse order, and the last solved value kept in a register
  in the ILU solves; four vectors per pass in VecMAXPY and VecMDot; partial sums per SIMD lane in
  reductions, which lets the compiler vectorize them without fast-math. `-C target-cpu=native`
  gave nothing at these sizes, which are bandwidth bound.
- Not yet done from sections 8 and 9: a storage type behind `Vector`, dense matrices, and
  monitors and convergence tests as closures. `Ksp` has a fixed monitor and the PETSc default
  test.

## 14. Decisions

1. **Decided: stable core, nightly optional.** Everything builds on stable Rust. Cargo features
   such as `autodiff` or `f128` add nightly-only capabilities. No core API depends on nightly.
   CI tests stable and nightly.
2. **Decided: MPI optional, on by default.** The Cargo feature `mpi` is a default feature.
   `--no-default-features` builds a serial `Comm` (like MPIUNI), so builds need no system
   libraries. Packages that need MPI (hypre, parallel MUMPS, ParMETIS) require the feature.
3. **Decided: fixed signed index types.** Local `i32`, global `i64`, offsets `usize`, and no
   negative sentinels. See section 4.
4. **Decided: remove the drop-in port from `main`.** Its last commit is tagged `dropin-final`.
   The reference tests against C PETSc choose their bindings in M1: the upstream `petsc-rs`
   bindings or our own generated ones.
5. **Decided: independent until M1.** oxpetsc is presented to the PETSc team with M1 results.
   Upstream `petsc-rs` is a possible dependency for the reference tests, not a merge target.
   Hosting is chosen later. Until then the repository is local only.
