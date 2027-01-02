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
- Optimization solvers (PETSc's TAO), left out on 2026-12-17. Adjoints and Hessian products
  (M3) give what an outside optimizer needs.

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
| `oxpetsc-dm` | `dm` | structured grids and unstructured meshes |
| `oxpetsc-ts` | `ts` | time integrators and adjoints |
| `oxpetsc-fe` | `dt`, `PetscFE` | finite element spaces, quadrature, and the cell loop |
| `oxpetsc-fv` | `PetscFV`, `PetscLimiter` | finite volume models, reconstruction, and the face loop |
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
- Every configurable object has `set_from_options` and an equivalent typed builder for
  configuration in code.
- An object declares each option where it reads it, with `Options::read(key, default, help)`.
  The declaration feeds `-help`, the options tables in the crate documentation, and suggestions
  for misspelled options.
- Options are typed when read. A wrong value is an error that names the option.
- Unused options are reported at the end of the run, as `-options_left` does.

## 8. Vectors and matrices

- `Vector<T>` owns its local storage. `as_slice()` and `as_mut_slice()` replace
  `VecGetArray()` and `VecRestoreArray()`.
- A vector's memory space is a property of its layout. A host vector holds a `Vec<T>`; a vector
  in CUDA memory holds a device array and an empty `Vec`. Adding the device changed no vector
  API. Section 15 gives the GPU design. Alternatives considered: an enum of homes inside the
  vector (the compiler would forbid two homes, at the cost of a large mechanical change), a trait
  object per backend (worth it only with a second backend), and generics or separate host and
  device types (these multiply the solver API).
- The first matrix formats are CSR (PETSc's AIJ) and dense, sequential and MPI. The MPI CSR matrix
  splits each local row block into diagonal and off-diagonal parts, as in PETSc.

## 9. Solvers

- `Ksp<T>`: CG, GMRES, FGMRES, BiCGStab, and others. Monitors and convergence tests are closures.
- `Pc<T>`: Jacobi, block Jacobi and ILU, ASM, multigrid, field split, GAMG.
- External packages (hypre, MUMPS, SuperLU_DIST, ParMETIS) sit behind Cargo features as FFI
  wrappers. A package built for one scalar type is available only for that type.
- `Snes<T>` and `Ts<T>` take a model: one function written once over `Scalar`, with no `void *`
  context and no derivative callbacks. Options choose how derivatives are formed (decision 11).
- `Ts` supports adjoints from the start, with checkpointing strategies as a trait. Discrete
  adjoints come from a tape of each step's vector operations, not from code per method
  (decision 10).
- Jacobians come from user code, finite differences with coloring, or automatic differentiation.
  Forward mode works on stable Rust: `Dual<T, N>` is a `Scalar`, so a residual written once over
  `Scalar` runs on dual numbers at each grid point and gives the exact Jacobian, or with
  `Dual<T, 1>` exact Jacobian-vector products.
  Rust's built-in reverse mode (`std::autodiff`, Enzyme) is experimental and needs nightly Rust,
  so it is an optional feature, for adjoints with many parameters.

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

- **Options are declared once.** Each configurable object declares its options as it reads them,
  with name, type, default, choices, and a one-line description. The declarations drive parsing,
  `-help` output, the options tables of the crate documentation, and suggestions for misspelled
  options left unused. The tables are files (`options.md` in each crate) that a test compares
  with the declarations; `OXPETSC_BLESS=1` rewrites them. An options index in the manual comes
  with the manual.
- **Doc comments have required parts**, listed in `docs/conventions.md`: whether the function is
  collective, an `# Errors` section that names the error kinds, and on main entry points an
  `# Examples` section that runs as a doctest on one process. MPI behavior is shown in
  `examples/` and tested in `oxpetsc-mpitest`, because doctests do not run under `mpiexec`.
- **Intra-doc links replace `.seealso`.** A renamed item breaks the documentation build.
- **The manual has a guide for PETSc users.** It maps PETSc calls to oxpetsc, for example
  `KSPSetOperators()` and `KSPSolve()` to `Ksp::solve`. API pages name their PETSc counterpart.
- **Math** renders with KaTeX in rustdoc and MathJax in mdBook.
- `CHANGELOG.md` records each change that users see.
- `make docs` tests the manual's code blocks and builds it into `book/book` (rustdoc is built by
  `make check`). The manual is done: introduction, getting started, options, vectors and matrices,
  linear and nonlinear solvers, time stepping and adjoints, finite elements and volumes, GPUs, a
  guide for PETSc users, and the options index, which includes each crate's `options.md`. The
  `docs` workflow publishes the manual and the API reference to GitHub Pages on each push to main:
  <https://caidao22.github.io/oxpetsc/> and `/api/oxpetsc/`.

Order of work: lints, `# Errors` sections, doctests, and conventions now; the options table with
SNES in M2; the manual and its PETSc guide came after M4.

## 13. Roadmap

| Milestone | Contents | Done when |
| --- | --- | --- |
| M0 | rename the repository; `oxpetsc-core`: communicator, options, errors, logging | unit tests pass under MPI |
| M1 | layout, vector, star forest, CSR matrix (sequential and MPI), CG, GMRES, Jacobi, block Jacobi with ILU(0) | ex2 matches C PETSc within tolerances; timing is comparable; a mixed-precision run works |
| M2 | Newton line search, structured grid (like DMDA), finite differences with coloring | a nonlinear tutorial, for example SNES ex19, matches C PETSc |
| M3 | time integrators with discrete adjoints (decision 10); models for SNES and TS (decision 11) | `ex20adj`, then `ex5adj`, match C PETSc's gradients |
| M4 | sparse direct solvers through faer (done); unstructured simplicial meshes from Gmsh, P1 and P2 Lagrange, models at quadrature points (decision 12) | `-pc_type lu` and `cholesky` match C PETSc; SNES ex12, ex17, and TS ex45 match C PETSc on DMPlex |
| M5 | hypre's BoomerAMG (done); additive Schwarz (done, decision 27); native multigrid, geometric (on `Da`, Galerkin and rediscretized, done) and p-multigrid (done, decision 21), null spaces (done), smoothed aggregation (done; decisions 14 and 17); quadrilaterals and hexahedra (done, section 16, choices 16 to 18), finite volumes (done, decision 22), field split with mixed spaces (done, decision 23), and uniform refinement of Gmsh meshes with geometric multigrid on its levels (done, decision 24) | ex2 matches C PETSc's PCHYPRE (done); ex29 matches PCMG (done); ex12, ex17, and ex45 match on quadrilaterals and hexahedra (done); TS ex11 matches on Gmsh meshes (done); SNES ex62 (Stokes) matches (done); ex12, ex17, and ex62 match PCMG on refined DMPlex meshes (done); M5 is done |
| G1 | CPU preparation for GPUs, step 1 of section 15 | `make compare` unchanged with the new vector operations and pointwise residuals |
| G2 | CUDA backend, step 2 of section 15 | ex2 matches C PETSc's CUDA build and is timed against it |
| G3 | step 3 of section 15: multigrid in CUDA memory (decision 19), GPU-aware MPI, residuals, AD Jacobians and products on the device (decision 20; done); assembly on the device (done); fused smoother steps (done; CUDA Graphs not done) | ex29 matches PCMG on C's CUDA build and multigrid is timed against it (done); ex19 runs its residual and Jacobian on the device (done) |

G1 and G2 come before M3.

### M1 results

- `make compare` builds PETSc's `ex2.c` against a PETSc installation and runs it beside the
  oxpetsc port. Over 144 configurations (CG, GMRES, and FGMRES; no preconditioner, Jacobi, ILU(0),
  and block Jacobi; three grids; 1, 2, and 4 processes), iteration counts are equal and error norms
  agree to the printed six digits, with at most a difference in the last one. Residual histories
  agree to about 1e-11 relative.
- The comparison runs both programs and compares their output, so M1 needs no C bindings.
- A single-precision preconditioner inside a double-precision solve gives the same iteration
  counts on ex2. Because rounding makes the preconditioner nonlinear, left-preconditioned GMRES
  and CG then reach an error floor of a few single-precision ulps of the solution. FGMRES
  (`-ksp_type fgmres`, added in M2) removes the floor.
- `scripts/bench.py ex2` times both versions of ex2 against PETSc built with `-O3` and OpenBLAS
  0.3.20 (AVX-512 kernels, one thread). On 300x300 and 1000x1000 grids and 1, 2, and 4 processes,
  the oxpetsc solve takes 0.94 to 1.05 of the C time. With PETSc's own loops in VecMDot
  (`-vec_mdot_use_gemv 0`) the range is 0.82 to 1.03.
- oxpetsc is faster in the ILU(0) solves (0.84 to 0.92 of the C time) and in VecMDot against
  PETSc's own loops (0.67 to 0.99). Reductions dispatch to AVX2 at run time (16 lanes
  for one or two vectors, 8 for more, plain adds, so results do not depend on the CPU); with that
  VecNorm takes 0.79 to 0.99 of C's time and VecMDot through gemv 0.91 to 1.01, after blocking `x` in 8 KiB pieces so that every group of four vectors passes over it in L1 (before: 0.95 to 1.12; the
  microbenchmark against `ddot` was 0.64 to 0.98 in cache and 0.93 to 0.97 on 4 to 64 million
  entries). Before it, the baseline SSE2 kernel was 1.17 to 1.32 slower at 1000x1000: the gap
  was vector width and accumulators, not memory access. The matrix product takes up to 1.04
  of C's time on 2 and 4 processes (one run each; it was 9 percent in earlier measurements).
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
- Dense matrices are done: `DenseMat`, distributed by rows (each process holds its rows in every
  column), an `Operator` whose product gathers the vector (on the device by a star forest) and
  multiplies; `lu()` gathers the matrix and factors it on every process (host partial pivoting,
  or cuSOLVER in CUDA memory). `transpose()` returns `A^T` as a new matrix (blocks
  go to their owners and are transposed there, on the host), and `matmul(&B)` returns `A B`
  (the row blocks of `B` go around a ring, the next one in flight while the current is multiplied; on the device by our own tiled kernel,
  64 by 64 tiles through shared memory, 4 by 4 entries per thread, and the result stays in CUDA memory). It is for small
  and medium sizes. `DenseMatLu::solve_mat` solves for a matrix of right-hand sides (on the
  device, one cuSOLVER call for all columns).
  `Ksp::set_monitor_fn` and `set_convergence_test` take closures of the iteration and the
  residual norm; the test runs after the default rule and can only add a stop.

### M2 results

- New crates: `oxpetsc-dm` with `Da`, a structured grid like DMDA in one, two, and three
  dimensions (dof, star and box stencils, periodic boundaries, PETSc's process grid and ordering,
  ghost updates, matrix preallocation, and colorings), and `oxpetsc-snes` with `Snes`, Newton's
  method with the `bt` and `basic` line searches and PETSc's convergence test. `oxpetsc-mat`
  gains `FdColoring` (MatFDColoring, with the `wp` and `ds` step rules) and `oxpetsc-ksp` gains
  FGMRES.
- `oxpetsc/examples/snes-cavity` ports SNES ex19, the driven cavity. Over 108 configurations (three
  grids; ILU(0), Jacobi, and block Jacobi; GMRES and FGMRES; both line searches and quadratic and
  cubic backtracking; both step rules; matrix-free; Grashof numbers up to 1e5; 1, 2, and 4
  processes), the convergence reasons, Newton and linear iteration counts, and line search steps
  equal C PETSc's, and the function norms agree to about 1e-7 relative (`scripts/compare-snes.py
  ex19`). The finite-difference Jacobian depends on the last bit of `||x||`, so the norms do not
  agree as closely as in ex2.
- Matrix-free Newton (MatMFFD): `-snes_mf` forms no matrix and defaults to no preconditioner,
  `-snes_mf_operator` builds the preconditioner from the Jacobian matrix, and a problem without
  a matrix gets the first. Both PETSc step rules (`-mat_mffd_type
  wp|ds`) are implemented. In 27 ex19 configurations all steps equal C's.
- `snes-bratu-3d.rs` ports SNES ex14, the Bratu problem in 3-D, with its exact Jacobian, finite
  differences with coloring, AD, and matrix-free. Over 90 configurations (three grids, 1, 2, and 4
  processes) all steps equal C's. `snes-periodic-1d.rs` ports SNES ex78, `u'' = f` on a periodic 1-D grid, in
  30 configurations. Its source is an eigenvector of the operator, so one Krylov step solves each
  system; the comparison checks the periodic coupling and colorings rather than the solvers. C
  attaches a constant null space; oxpetsc did not have one until M5, and the results agreed
  since the system is consistent. When GMRES solves a system in one step, whether its residual estimate is
  exactly zero (reported as CONVERGED_ATOL) depends on roundoff, so the comparison counts it as
  CONVERGED_RTOL.
- A periodic direction whose size `2 s + 1` does not divide gets the smallest larger color period
  that does, where PETSc stops with an error. ex78 on 40 points uses 4 colors.
- Options: every option is declared where it is read (section 7). `-help` lists the options as
  objects read them, unused options get a suggestion such as `-ksp_rtol` for `-ksp_rtl`, and the
  crate documentation of `oxpetsc-ksp`, `oxpetsc-snes`, and `oxpetsc-dm` holds tables generated
  from the declarations.
- Automatic differentiation: `oxpetsc-core` has `Dual<T, N>`, a dual number that implements
  `Scalar`. In M2 a residual on a `Da` looped over a region, and `AdJacobian` ran it on duals
  seeded by the coloring. Since G1 the residual is pointwise and `AdJacobian` differentiates each
  point against its stencil (section 15). One evaluation covers up to 20 inputs, with the lanes
  rounded up to a multiple of 4, since unused lanes cost more than their arithmetic: on ex19 (20
  inputs), 20 lanes took 0.033 s per two Jacobians, 8 lanes 0.048 s, and 24 lanes 0.049 s. ex19
  selects it with `-snes_jacobian ad` without changing its residual code. The AD Jacobian equals a hand-coded one to 1e-14 (Bratu in `dm-check`) and
  equals column-by-column differentiation exactly. `compare-snes.py ex19` runs 27 AD configurations
  against C's finite-difference Jacobian. Iteration counts and line search steps are equal, and
  norms differ by at most 7e-6 of the previous norm, the effect of the finite-difference error.
- Rows with the same columns, such as the dof rows of one grid point, are handled together in the
  matrix product and the ILU(0) solves, as PETSc's inode routines do. Each column index and entry
  of `x` is read once per group. The terms still add in column order, so results do not change.
- `scripts/bench.py ex19` times ex19 with ILU(0) and GMRES or FGMRES on 129x129 and 257x257 grids,
  and with the AD Jacobian against C's finite differences. The total time is 0.79 to 1.00 of the C
  time. The ILU(0) solves take 0.64 to 0.92 of the C time, and the matrix product 0.76 to 1.03.
  The AD Jacobian takes 0.41 to 0.49 of the time of C's finite-difference Jacobian, and oxpetsc's
  own finite-difference Jacobian 0.48 to 0.90. The function evaluations are 1.2 to 1.5 times
  slower (257x257, 1, 2, and 4 processes; `Patch` skips the range check of zero offsets, which
  took a third of the evaluation, and the example's `eval` is `#[inline(always)]`), under 1
  percent of the time. These times are from after the grid gained 1-D, 3-D, and
  periodic support. (The factorization, then 2.5 times slower, was fixed in M3.)
- ex2 after M2: the solve takes 0.95 to 1.04 of the C time and the total 0.95 to 1.02.
- M2 is complete. Left for later from section 12: the manual with its options index and PETSc
  guide. Null spaces (`MatNullSpace`) came in M5.

### M3 results

- New crate `oxpetsc-ts`. A `Model<D>` fills `stiff`, `nonstiff`, and the diagonal `mass` at a
  grid point (decision 11); `Params<S>` passes replicated parameters, seeded with dual numbers
  for parameter derivatives. A system of a few unknowns is a grid of one point
  (`Ts::system_grid`). `Ts` runs three families of Runge-Kutta tableaux: explicit RK (`1fe`,
  `2a`, `2b`, `3`, `3bs`, `4`, `5f`, `5dp`), diagonally implicit DIRK (`beuler`, `cn`, `s212`,
  `es122sal`, `es213sal`, `es324sal`, `es325sal`), and ARKIMEX (`1bee`, `ars122`, `a2`, `l2`,
  `2c`, `2d`, `2e`, `prssp2`, `3`), with PETSc's coefficients, PETSc's `basic` controller with
  its defaults, and PETSc's `matchstep` handling of the final time. Backward Euler and
  Crank-Nicolson are DIRK tableaux (`-ts_type (beuler|cn)` select them), so there is no separate
  θ-method; DIRK takes models with any diagonal mass, and an explicit first stage uses the
  slope `f/m`, zero where `m = 0`. Users add tableaux with `register_rk`, `register_dirk`, and
  `register_arkimex`.
- SSP methods (`-ts_type ssp`) as PETSc's `TSSSP` in its low-storage forms: `rks2` (order 2,
  any number of stages), `rks3` (order 3, a square number), and `rk104` (order 4, ten stages).
  Their vector operations go on the step tape (decision 10), so they have adjoints; C's TSSSP
  has none.
- BDF of order 1 to 6 (`-ts_type bdf -ts_bdf_order k`), variable step as PETSc's `TSBDF`: the
  coefficients come from the Lagrange polynomial through the actual times, the initial guess
  extrapolates the past states, and the error estimate is PETSc's. It takes any diagonal mass,
  so index-1 DAEs too. It starts as PETSc does (a backward Euler half step, then the order
  rises by one per step), or with `-ts_bdf_start dirk` by `es324sal` steps, which keeps fixed
  steps at full order up to 4 (the half step limits them to 2). Integral costs integrate the
  step's interpolating polynomial over the step (order k + 1). The runner keeps the past
  states: a step reads them as inputs (`StepContext::history`) and names those it keeps
  (`Step::keep`), so a step's record has several inputs, a state checkpoint holds the window,
  and the reverse sweep carries one adjoint per past state between steps, hidden from users.
  BDF is 140 lines with no adjoint code, and its adjoints, tangents, and Hessian products need
  none either. `compare-ts.py ex5adj` matches C's adaptive steps, with rejections, for orders 2
  to 6 on 1, 2, and 4 processes; C's `TSBDF` has no adjoint, so its gradients are checked
  against central differences, and every schedule gives the same gradients to the bit.
- Each step is recorded through `StepContext` as three kinds of operations on numbered vectors:
  linear combinations, function evaluations, and Newton solves of `m(x) σ (x - z) - f(x) = 0`.
  The three families take about 190 lines, with no adjoint code.
  The reverse sweep transposes the combinations, applies `Jᵀ` from per-point AD to evaluations,
  and solves `(∂G/∂x)ᵀ w = x̄` for each Newton solve with the SNES's KSP on an explicit `Jᵀ`.
  Parameter gradients take one `Dual<T, 1>` pass per parameter. `Transposer` moves the values
  of a Jacobian into its transpose's pattern, found once, with one message per neighbor.
- Checkpoints hold a state (one vector) or a step's record compacted to the values its adjoint
  reads (CN: three vectors, `u`, the stage base `z`, and the solution). Schedules: store-all,
  offline revolve (the closed form of the binomial cost, with the initial state counted as a
  checkpoint as in PETSc), and cams, which here is oxpetsc's own dynamic program over both
  kinds with PETSc's cost model, since C's libcams is external. The last step's record is kept, as in PETSc's first turn. A unit test
  checks that every schedule gives the store-all gradients to the bit, and another that
  every method's adjoint matches central differences to 1e-6.
- `compare-ts.py ex20adj` (29 configurations, one process): the step sequences, including
  adaptive RK and ARKIMEX runs with rejections, equal C's, and the printed gradients agree to
  every digit, with store-all, states only, revolve, and cams. `compare-ts.py ex5adj` (54
  configurations on 1, 2, and 4 processes) compares the full gradient field. C's DIRK adjoint
  fails on both examples (`ADJOINT_DIVERGED_LINEAR_SOLVE`, for every tableau tried), so DIRK is
  compared on its adaptive forward steps (`s212`, `es213sal`, `es324sal`), and its gradients
  against central differences in the unit test, with and without a state-dependent mass.
- Costs `J_c = Σ φ_c(u(T), p) + ∫ Σ r_c dt`: a `Cost<D>` gives the terminal terms `φ_c` and
  the integrands `r_c` point by point, written once over the scalar type, either one zero by
  default. Each step reports its quadrature, `h Σ b_i r(t_i, Y_i)`
  over its stages, so the integral has the method's order (CN and backward Euler give C's
  rules; ARKIMEX uses its implicit weights). The stages are already in the record, so the cost
  is given at adjoint time, `rec.adjoint_with_cost(&cost, &mut lambda, &mut mu, &mut value)`,
  which also returns the values. `∂r/∂u` comes from the AD Jacobian of the integrands
  applied transposed to ones (`D` costs per Jacobian), `∂r/∂p` from one dual pass per
  parameter; the terminal terms are the same code at `u(T)` with weight 1. Linear terminal
  terms can still be given through `lambda` and `mu` on entry. `compare-ts.py ex9adj` (14 configurations, the swing equation with a fault)
  matches C's integral and gradients to every printed digit, with RK, CN, and backward Euler,
  adaptive steps, and every schedule.
- Hessian-vector products (second-order adjoints), forward over reverse:
  `rec.hessian_product(&mut lambda, &mut mu, hv)` returns the gradients and `H (du0, dp)` for
  the initial state and the parameters, with costs too (`hessian_product_with_cost`). Each step's tangents come from
  its record (a tangent evaluation per `Eval`, a linear solve per `Newton`), and the reverse
  sweep adds `J̇ᵀ w` to each transposed product, with `J̇` from an AD Jacobian on dual values
  and parameter terms from nested dual numbers (`Scalar::from_tangent` puts a tangent in the
  innermost dual). Users write no Hessian terms. The tangents at the checkpoints come from a
  forward tangent sweep, and recomputed segments carry their tangents, so every schedule gives
  the same products to the bit. A point-by-point terminal term gets its second-order seed
  from the tangent `u̇(T)` the sweep computes first; other terminal costs pass their seeds in
  `hu` and `hp` on entry, as PETSc's `Lambda2` and `Mup2`, with `u̇(T)` from
  `rec.tangent(&du0, &dp, &mut du)`: forward sensitivities in one direction from the same
  records, matching central differences to 1e-8 with every schedule. A recording is
  reusable (`&mut self`): store-all keeps its checkpoints, and under a memory limit the next
  sweep first reruns the forward steps from the kept initial state. The unit tests match
  central differences of the gradients to 1e-9 (CN, RK4, DIRK, and ARKIMEX, with mass and
  integral costs), and `ts-check` repeats it on 1 to 4 processes with equal products. C's
  second-order examples need TAO and hand-written Hessian terms, so there is no C comparison.
- SNES takes models the same way: `Snes::solve(&mut GridResidual::new(&da, &f)?, &mut x)` with
  `-snes_jacobian (ad|fd|ad_product)`, default `ad` (decision 13). ex19, ex14, and ex78 use it.
- Timing (`bench.py ex5adj`, 64x64 for 100 steps and 256x256 for 20, best of 3, 1, 2, and 4
  processes, against `arch-leapfrog-double-opt`): the forward run plus the adjoint takes 0.75
  to 0.97 of C's time with CN, 0.76 to 0.94 with CN storing states only, and 0.67 to 0.97
  with RK4. The adjoint steps take 0.73 to 1.04 of C's time with CN and 0.66 to 0.94 with RK4.
  The RK4 forward steps take 1.5 to 2.4 times C's, under 7 percent of the total.
- ILU(0) after M3: the factorization treats each group of rows with the same columns together,
  as the solves already did, and writes the factors directly in the layout of the solves. It
  keeps the analysis of a pattern (groups, layout) while the matrix keeps its
  `Csr::pattern_id`, and keeps a second one, since an adjoint alternates between a matrix and its
  transpose. The setup took 2.1 times C's time on ex5adj and 2.4 times on ex19; it now takes 0.89
  to 1.06 and 0.71 to 0.82, and ex5adj's KSPSolve 0.84 to 1.05 (C's KSPSolveTranspose added).
  CN runs of ex5adj took 0.89 to 1.16 of C's time before. ex2's ILU(0) solves are unchanged,
  and ex19's Newton solves take 0.76 to 0.96. Comparing a row with the next by length and first
  column before memcmp halved ex2's assembly (0.12 s to 0.07 s on 1000x1000).
- A model's `eval` must be inlined into the point loop: without `#[inline]`, the Gray-Scott
  function evaluation is 2.5 times slower, because the caller reloads the terms the call
  stored, and the two stores cannot be forwarded to the one wide load.
- Not in M3: variable-order BDF, online and disk checkpoints,
  `TSInterpolate`, PETSc's DIRK tableaux of order 6 and above, and models with mass in ARKIMEX.

### M4 results

- `Direct` (`-pc_type (lu|cholesky)`) wraps faer's sparse LU, with partial pivoting and a COLAMD
  column ordering, and its supernodal Cholesky in a nested dissection order of our own
  (decision 26). faer reads the CSR arrays as a column
  matrix, so it factors `A^T`, and the solves undo the transpose (for Cholesky, conjugation).
  The symbolic analysis is kept per `Csr::pattern_id`, two patterns at a time, as in ILU(0).
  faer runs on `f32`, `f64`, and their complex types, converted from `T`; dual numbers give
  `Unsupported`. The `faer` feature is on by default and needs no system library.
- `make compare` adds LU and Cholesky to ex2, block Jacobi with LU to ex19 and ex5adj, and runs
  ex9adj's implicit methods with LU on both sides: 544 configurations. Exact solves leave
  errors of about 1e-12 that differ from C's by the ordering, so ex2's rounding floor is now
  1e-11.
- Timing on ex2, one process, against `arch-leapfrog-double-opt`: LU setup takes 0.84 of C's
  time on 300x300 and 0.52 on 1000x1000, and its solves 1.7 to 1.8 times C's. With nested
  dissection (decision 26), Cholesky setup takes 0.28 and 0.13 of C's time and its solves 1.3
  to 1.5 times C's (1.7 to 1.9 with AMD). Our supernodal LU and Cholesky (decision 35)
  replaced faer's as the defaults: LU setup 0.44 and 0.21 of C's time, solves 1.02 and 0.75;
  Cholesky setup 0.25 and 0.12, solves 1.02 and 0.74 (11 applications).
- Step 1 of the unstructured meshes: `Mesh` in `oxpetsc-dm` holds triangles or tetrahedra,
  coordinates, and `Group`s (Gmsh physical groups: cell indices for regions, vertex lists for
  boundary entities). `Mesh::read_gmsh` reads MSH 2.2 and 4.1, ASCII and binary, with a native
  parser; process 0 reads and holds the mesh, and the other processes get the dimension and
  the groups until `Mesh::distribute` (step 3). Cells are reoriented to a positive determinant; MSH
  2.2's repeated cells (one per physical group) are merged. `Mesh::write_vtu` writes ASCII VTU
  with vertex and cell fields. The tests read a square and a cube in all four formats and
  check areas, volumes, and boundary measures; `mesh-check` runs on 1 to 4 processes. Finite
  element spaces go into a new crate, `oxpetsc-fe`.
- Solvers take problems through traits (decision 13). `Snes::solve` takes a
  `NonlinearProblem`; `GridResidual` binds a `PointFunction` to a `Da` and keeps its matrix and
  AD work space across solves, and the TS stage solves are a `NonlinearProblem` too. The
  problem owns its Jacobian matrix, so there is one matrix: TS's stages fill the matrix its
  tangent and adjoint sweeps use. The solver reads the matrix while the linear solve evaluates
  the residual (`-snes_mf_operator`), so `residual` and `product` take `&self` and problems keep
  work space in a `RefCell`. Only `-snes_jacobian fd` has a second matrix, in the solver.
  `solve_grid` and the `Jacobian` enum are gone. `CsrMat` clones now get their own identifier,
  as documented: a clone shared the original's, so KSP could keep a preconditioner built from
  other values.
- Step 2 of the unstructured meshes: `oxpetsc-fe` has the symmetric quadrature rules C PETSc
  uses by default (Witherden and Vincent on triangles, Jaśkowiec and Sukumar on tetrahedra, to
  degree 4), P1 and P2 Lagrange spaces (`SpaceBuilder`: edges derived from cells, Dirichlet
  nodes on named groups or the whole boundary, removed from the global vector), and
  `FeResidual`, which binds an `FeModel` (`f0` and `f1` at quadrature points, written once over
  `Scalar`) to a space. The Jacobian comes from dual numbers over `(u, grad u)` at each point,
  `C (1 + D)` lanes, assembled as `B^T G B` into the cell matrix; products run the residual on
  `Dual<T, 1>`; a greedy coloring of the pattern serves `-snes_jacobian fd`. Tests check the AD
  Jacobian and products against central differences for 1 to 3 coupled components, P1 and P2,
  in 2-D and 3-D, and convergence rates 2 and 3 for P1 and P2.
- `fe-poisson` ports SNES ex12 with Dirichlet conditions on the whole boundary, the default,
  analytic, 4-Laplacian, and ball problems, and `-run_type test`. On Gmsh meshes of the square
  and cube, coarse and fine, it matches C in 68 configurations on one process: SNES and KSP
  norms, and the L2 error and residuals at the exact solution, to 1e-6 or better. Solvers are
  ones whose iterations do not depend on the numbering of the unknowns, which differs from
  DMPlex's (CG with Jacobi, LU); long CG runs drift apart by roundoff after about 60 iterations.
- Step 3 of the unstructured meshes: `Mesh::distribute` orders the cells of a mesh held by
  process 0 along a Hilbert curve through their centers (Skilling's algorithm, 31 bits per axis
  in 2-D and 21 in 3-D) and cuts the curve into equal pieces. A vertex belongs to one of the
  processes of its cells, picked by a hash of its number; the owners' vertices are numbered contiguously. Each process gets its
  cells, then ghost cells, the other cells that touch a vertex it owns, so it has every cell
  around what it owns (choice 10). A space gives each node the owner of its vertex, or for an
  edge, face, or cell, of one of its vertices, picked by a hash of their global numbers (the
  lowest process or number gave the lower processes more rows); the owner decides constraints, and other
  processes ask it for the global number or the constraint of each node they hold. `FeResidual`
  exchanges ghost values once through a star forest, then computes its owned rows from all its
  cells: no reverse sum, and Jacobian rows built locally in both blocks. The coloring for
  `-snes_jacobian fd` colors interior columns greedily with shared colors and boundary columns
  (rows with off-process entries) with colors offset by those and distinct per process, which
  covers columns that meet only in another process's rows. `mesh-check` and a new `fe-check`
  check distribution, AD Jacobians against products and colored differences, and solves on 1
  to 4 processes. ex12 matches C in 44 more configurations on each of 2 and 4 processes (test
  mode and CG with Jacobi; LU stays on one), 156 in all, so `make compare` has 700.
- Step 4 of the unstructured meshes: constraints are per node and component, so
  `dirichlet_components` fixes some components on a group, such as one displacement on a
  symmetry plane (choice 12). `natural` names groups of facets whose terms come from
  `FeModel::boundary`, written over `Scalar` with the outward normal in `FacetPoint` (choice
  13). Each boundary facet belongs to one cell; facet rules are the symmetric rules one
  dimension lower (Gauss-Legendre on segments) placed on the cell's facet, so the cell's basis
  and `J^{-T}` serve, and AD differentiates the facet terms with the cell's. Tests check the
  derivatives of nonlinear facet terms with `f0` and `f1`, and the plane strain uniaxial state
  under a traction to 1e-11 for P1 and P2; `fe-check` repeats them on 1 to 4 processes.
- `fe-elasticity` ports SNES ex17: vector Laplacian and elasticity with quadratic and
  trigonometric solutions, uniform strain, a mass problem, and the axial problem, with
  `-dmsnes_check` (error, residual, and Taylor test at the exact solution). It matches C in 144
  configurations: LU on one process, coarse and fine meshes, and CG with Jacobi on 1, 2, and 4
  processes, with other Lamé parameters. C's axial solution has the other sign of `u_x` for
  its traction term and holds only with its box mesh's labels, which a Gmsh file cannot give
  C, so oxpetsc's axial problem is checked against the true uniaxial state instead.
  `make compare` has 844 configurations.
- Step 5: TS takes problems through `TimeProblem` and `TimeCost` (decision 13). `GridOde`
  binds a grid `Model` and gives the M3 results bit for bit. Integrators ask for the slope
  `m^{-1} terms(x)` of a part in place of the terms, so ARKIMEX needs only that no equation is
  algebraic, not a unit mass. `FeOde` binds an `FeTimeModel` (choice 14) to a space: stages
  solve `M(x) shift (x - z) - F(x) = 0` with the consistent mass and AD Jacobians in
  `C (2 + D)` lanes (value, gradient, rate); explicit slopes solve with the mass (its own
  KSP, prefix `mass_`) or divide by its row sums (`lump_mass`). The Dirichlet values' time
  derivatives come from AD over `t` and enter with the stiff part (choice 15). Adjoints,
  tangents, and Hessian products with `FeCost` integrals match central differences for BE,
  CN, RK, ARKIMEX, and BDF, consistent and lumped, in the unit tests and in `fe-check` on 1 to
  4 processes. `Ts::solve_monitored` calls a monitor with the problem at each step, and
  `-ts_type euler` is forward Euler.
- `fe-heat` ports TS ex45 (heat equation) with its four solutions, `-dmts_check`,
  `-ts_monitor_error`, and `-explicit` with the lumped or consistent mass. It matches C in 172
  configurations: BE and CN with LU on one process on coarse and fine meshes, CG with Jacobi
  on 1, 2, and 4 processes, and forward Euler and RK4 with the lumped mass. C's explicit
  slopes with the consistent mass leave out the Dirichlet values' time derivatives, so their
  error grows near the boundary; oxpetsc keeps them, and that case is compared only without
  Dirichlet conditions. `make compare` has 1016 configurations.
- Timing of the finite element examples on one, two, and four processes against
  `arch-leapfrog-double-opt` (`scripts/bench.py ex12|ex17|ex45`, Gmsh meshes of the square
  with about 190,000 triangles and the cube with about 330,000 tetrahedra, P1 and P2, CG with
  Jacobi). Residuals take 0.04 to 0.20 of C's time and AD Jacobians 0.08 to 0.54 of C's
  hand-written `g0` to `g3`. ex45's explicit steps with the lumped mass take 0.13 to
  0.29. Solves on one process take 0.86 to 1.14 of C's time (1.12 to 1.14 only on the cube's
  P1 solves of 0.03 to 0.2 seconds). C's elasticity products use inodes (rows in pairs), 9
  percent faster than without; oxpetsc's take 1.03 of C's without inodes, so ex17's P2 square
  solve took 1.12 before the RCM order (decision 25). `arch-leapfrog-double-opt` has neither ParMETIS nor PT-Scotch, so DMPlex
  uses its `simple` partitioner on the file's cell order and C's solves do not scale there.
  Against `arch-leapfrog-cuda-opt` (ParMETIS, also `-O3` with the same BLAS), CG with Jacobi
  on 2 and 4 processes takes 0.83 to 1.16 of C's time (ex12, ex17). Rerun on
  `arch-leapfrog-cuda-opt` after quadrilaterals and hexahedra, with the settings of the
  timing bullet below: residuals 0.07 to 0.22, AD Jacobians 0.15 to 0.59, Jacobi solves 0.84 to
  1.20 (above 1.12 only on the cube's P1 solves of 0.01 to 0.23 seconds), and lumped steps 0.24
  to 0.31. With the owned nodes in RCM order (decision 25), Jacobi solves take 0.36 to 0.99 of C's
  time on one process (ex12; ex17 0.55 to 0.81) and 0.46 to 1.26 on 2 and 4 (ex12 0.77 to 1.16,
  ex17 0.46 to 1.26; above 1.16 only on ex17's cube P1; cube P2 on 4 processes 1.08 to 1.11, in
  the diagonal block of the product).

### M5 results

- hypre's BoomerAMG (decision 14): `-pc_type boomeramg` with feature `hypre`, linked from
  `HYPRE_DIR` (hypre 3.2.1, built with CUDA, run on the host as PCHYPRE runs it for host
  matrices). The matrix is copied into hypre's IJ interface row by row, with diagonal and
  off-diagonal sizes given, so hypre stores it as PCHYPRE's conversion does. ex2 matches
  PCHYPRE, given the same settings in its options, in 126 configurations (14 settings on three
  grids and 1, 2, and 4 processes): iterations and error norms, and residual histories to 13
  digits.
- Timing against `arch-leapfrog-cuda-opt` (`HYPRE=1 scripts/bench.py ex2`, 1000x1000 and
  2000x2000 grids, CG and GMRES with hypre's defaults and CG with PCHYPRE's, on 1, 2, and 4
  processes, C given the same settings). PCSetUp takes 0.84 to 0.96 of C's time, PCApply 0.98
  to 1.03, KSPSolve 0.99 to 1.02, and the total 0.65 to 0.95. Applications copied the vectors
  into and out of hypre at first and took 1.01 to 1.06; lending hypre the arrays removed the
  difference. On this 2-D problem hypre's defaults set up 1.13 to 1.25 times slower than
  PCHYPRE's and solve 0.65 to 1.07 times as long; the 2000x2000 CG total is 1.12 times
  PCHYPRE's on one process and 0.89 on four.
- Geometric multigrid (decision 15): `-pc_type mg` with a `Hierarchy`, implemented by `Da`
  (`Ksp::set_hierarchy`), or explicit interpolations. Coarse grids, ownership, and Q1
  interpolation follow `DMCoarsen` and `DMCreateInterpolation` for `DMDA`; coarse operators are
  Galerkin products (`CsrMat::ptap`, new parallel sparse products); smoothers are Chebyshev
  with Jacobi, bounds from a GMRES estimate of the largest eigenvalue as in PCMG; the coarsest
  level is solved by LU (redundant in parallel). ex29 (variable-coefficient Poisson) matches
  PCMG, given Galerkin operators and Jacobi smoothing, in 126 configurations (14 settings on
  three grids and 1, 2, and 4 processes): iterations and residual histories to 13 digits.
- Symmetric Gauss-Seidel on each process (`-mg_smoother gauss-seidel`, `GaussSeidel` in
  oxpetsc-mat) is PETSc's point SOR (`-mg_levels_ksp_type richardson -mg_levels_pc_type sor`),
  digit for digit. C uses it only without inodes (`-mat_no_inode`): with them, rows that share
  columns, as on a process holding a 2x2 corner of a coarse grid, get block Gauss-Seidel. ex29
  matches in 27 more configurations (153 in all), ex19 in 9 more (225).
- Timing against `arch-leapfrog-double-opt` (`scripts/bench.py ex29`, 513x513 and 1025x1025
  grids with 9 and 10 levels, GMRES and CG with V-cycles, CG with W-cycles, and CG with
  Gauss-Seidel, on 1, 2, and 4 processes). The total takes 0.67 to 0.91 of C's time, PCSetUp
  0.57 to 1.16 (above 1 only for Gauss-Seidel on one process, whose setup is mostly the
  Galerkin products), KSPSolve 0.82 to 1.07, and PCApply 0.82 to 1.17 (1.17 for four GMRES
  iterations on one process, where the first application touches the work vectors' pages). Setup took 1.13 to 1.24 of C's time on
  one process at first: interpolation now uses per-direction tables in place of a grid lookup
  per entry, transposes sort the diagonal block in place rather than reassembling, products
  reserve their storage, and Chebyshev from a zero guess skips two copies, bit for bit. Later,
  interpolation rows go straight to `CsrMat::from_rows`, without assembly. C's
  MatMult is counted with its MatMultTranspose (restriction), which oxpetsc does as a product
  with the stored transpose.
- SNES asks the problem for its hierarchy (`NonlinearProblem::hierarchy`, `None` by default)
  once per layout; `GridResidual` gives its `Da`. ex19 matches PCMG with Galerkin operators in
  63 configurations (7 settings on three grids, 1, 2, and 4 processes, one with Gauss-Seidel),
  with finite-difference and AD Jacobians, next to its 162 others. TS stage solves on grids give it too: ex5adj matches
  on its periodic grid in 6 more configurations, the adjoint with tight solves, since C's
  adjoint applies the transpose of the forward preconditioner and oxpetsc's builds multigrid
  for `J^T`, whose Chebyshev bounds differ.
- Rediscretized coarse operators (decision 15). PETSc's SNES moves the solution to coarse
  `DMDA` grids by injection, not by the scaled restriction, which is the fallback for
  hierarchies without injections; with it, oxpetsc's coarse Jacobians matched C's finite
  differences to every printed digit in a trial with finite differences on both sides. ex29
  matches PCMG with `-pc_mg_galerkin none` in 27 more configurations (180), each coarse grid
  assembling its own operator. ex19 matches in 36 more (261), including `-snes_mf_operator`:
  with `-snes_jacobian fd` the coarse Jacobians are finite differences, as in C, to about 12
  digits; otherwise AD against C's finite differences.
- Where AD cannot see through code, such as a library call in `f64`, `Scalar::with_derivatives`
  takes the function's value and first and second derivatives and applies the chain rule, so
  Jacobians, adjoints, and Hessian products stay exact; converting to `f64` and back would drop
  the derivatives silently. Otherwise Jacobians come from finite differences
  (`-snes_jacobian fd`, also on coarse grids), matrix-free products (`-snes_mf_operator`, with
  an approximate matrix), or by hand: `CsrMat::set_block` and `zero_entries` fill an
  assembled matrix in place by global indices (`Da::global_index`), keeping its pattern.
- Null spaces (decision 16): `NullSpace` holds the constants and orthonormal vectors;
  `Ksp::set_null_space` removes it from each preconditioned vector of CG and GMRES (left
  preconditioning, as PETSc's `KSP_RemoveNullSpace`), and `Ksp::set_transpose_null_space` from
  the right-hand side. In multigrid it is removed in the finest level's Chebyshev iterations,
  or every level's with rediscretized operators, as in PETSc, and the coarsest level factors
  the bordered matrix `[A N; N^T 0]`, with N moved down by the injections, where C shifts zero
  pivots. ex29 with `-bc_type neumann` matches PCMG in 72 more configurations (252): residual
  histories to 12 digits, Galerkin and rediscretized. ex78 gives the linear solver its constant
  null space, as C does.
- Smoothed aggregation (decision 17, `-pc_type sa`). Nodes are runs of rows with the same
  columns; strength is `|A_IJ| / sqrt(|A_II| |A_JJ|)` on node blocks, symmetrized. Roots form a
  distance-2 maximal independent set by a hash of the global node number (distance 4 on a
  problem's finest level whose nodes average more than 8 neighbors: 3-D or higher order; not
  below a multigrid hierarchy), each takes its
  strong neighbors, and the rest join their strongest aggregated neighbor round by round
  (strengths within 1e-8 tie, so roundoff from summation order does not move nodes); nodes
  with only weak couplings join last, so only uncoupled rows stay out. The near-null space (the null space's vectors first,
  then the near-null vectors or the constants) is orthonormalized on each aggregate by a
  Cholesky factorization of its Gram matrix in column order, twice, skipping columns the
  aggregate does not span; unlike an eigendecomposition it changes continuously with the
  basis, so roundoff does not rotate the coarse basis; one point-block Jacobi step with
  `4 / (3 emax)` smooths the interpolation, and its eigenvalue estimate serves Chebyshev too. The threshold starts at 0.08,
  halves per level, and falls when aggregates average fewer than two nodes or none form; levels stop at 1000
  rows; a coarse level with fewer than 1000 rows per process moves to every `size / active`th
  process by a layout change `P Q`. On a matrix whose numbering does not change, the hierarchy
  is the same on 1, 2, 3, and 4 processes (mg-check); `Da` and distributed meshes number their
  points by process, so there the iterations vary slightly with the process count.
- Against GAMG's defaults (`scripts/bench.py ex12|ex17` with `arch-leapfrog-cuda-opt` for
  ParMETIS, CG to 1e-8) on 1, 2, and 4 processes, SA's setup takes 0.21 to 0.94 of GAMG's time,
  its solves 0.71 to 1.43 (above 1.15 only on ex12's cube P1 solves of 11 to 24 milliseconds),
  and whole runs 0.10 to 0.63. It takes 0.80 to 0.95 of GAMG's iterations on P2 and up to 4
  more on 3-D P1 (15 against 11), where distance-4 aggregation trades iterations for setup.
  Before that aggregation, 3-D P2 elasticity's first coarse level had three times GAMG's rows
  and operator complexity 1.78, and its setup took 1.28 to 2.11 of GAMG's time; now 0.43 to
  0.73, with complexity 1.06. SA's iterations stay within one on 1, 2, and 4 processes.
- Against C's PCHYPRE (`HYPRE=1 scripts/bench.py ex12|ex17`, hypre's defaults, the components
  from the block size), oxpetsc's BoomerAMG sets up in 0.97 to 1.12 of C's time and solves in
  0.96 to 1.08 (0.5 to 2.1 only on ex12's cube P1 runs of under 0.1 seconds on 2 and 4
  processes). SA sets up in 0.27 to 0.82 of BoomerAMG's time and solves in 0.37 to 1.21 on
  elasticity and 0.59 to 1.93 on the Poisson problem, where BoomerAMG takes 7 to 10
  iterations against SA's 12 to 19.
- `Product` keeps a sparse product with its remote rows' pattern and column maps; `update`
  fetches only values and sums them into the same pattern, in the same order, so the result
  is the same to the bit. Multigrid keeps its Galerkin products across setups, as PETSc's
  `MAT_REUSE_MATRIX` does: the values-only product takes 0.33 to 0.53 of the time of a full
  one (ex19, ex17), and SA's second setup on ex17's P2 cube 8.6 seconds instead of 17.6.
  It keeps what it built (products, aggregates and transfers, levels below a hierarchy,
  Gauss-Seidel colorings) for two finest patterns, so adjoints with recomputed steps
  (revolve, cams), which alternate `J` and `J^T`, rebuild nothing on each switch.
- p-multigrid (decision 21, `-pc_type mg` on P2): P2, then P1, then smoothed aggregation from
  the Galerkin P1 operator, 4 to 5 levels with operator complexity 1.06 to 1.21. On ex12 and
  ex17 P2 (`scripts/bench.py ex12|ex17`, `CONFIGS=cg+pmg|elas+pmg`, `arch-leapfrog-double-opt`
  on one process, `arch-leapfrog-cuda-opt` on 2 and 4, CG to 1e-8) it takes 9 to 14
  iterations against GAMG's 20 to 24; setup takes 0.06 to 0.44 of GAMG's time, solves 0.41 to
  0.67, and whole runs 0.17 to 0.45 (before aggregation below a hierarchy kept to distance 2:
  12 to 14 iterations, solves 0.52 to 0.74).
  Against our SA on the same problems, setup takes 0.30 to 0.54 and solves 0.55 to 0.75.
  Against PCHYPRE (`HYPRE=1`, `pmg/amg`), BoomerAMG takes 8 to 14 iterations against 9 to 13;
  setup takes 0.19 to 0.40 of C's time and solves 0.61 to 1.45, above 1 only on the squares,
  where BoomerAMG takes 8 to 10 iterations; whole runs 0.22 to 0.46. The solution matches the default solver's on 1 to 4 processes (fe-check). In TS stage solves, ex45's P2
  heat equation takes 10 CG iterations per step instead of 1205 with Jacobi.
- Quadrilaterals and hexahedra (section 16, choices 16 to 18): Gmsh's types 3 and 5, with
  vertices in Gmsh's order; full tensor Q1 and Q2 spaces, Gauss rules of degree + 1 points per
  direction, and the Jacobian, its inverse, and facet normals (Nanson's formula) recomputed at
  each quadrature point from the vertices. Cells are mirrored if their corner Jacobians sum
  negative, and rejected if any is not positive. Entity nodes are keyed by sorted vertex lists,
  so edges, faces, and cell interiors share one numbering path with simplices, as does
  p-multigrid (Q2 to Q1, each node the mean of its entity's vertices). ex12, ex17, and ex45
  match C on `square-quad` and `cube-hex` (Gmsh's recombination and subdivision, so cells are
  not parallelograms) and their fine versions: 156, 96, and 172 more configurations (312,
  240, and 344). The coarse test meshes are about the size of the simplex ones: on a first quadrilateral
  mesh with three times the rows, CG with Jacobi on elasticity nearly exhausted the space and
  C's own norms differed between 1, 2, and 4 processes, so ex17's CG runs leave quadrilaterals
  out (C differs from itself there in 5 of 16 configurations on every size tried).
- Timing on quadrilaterals and hexahedra (`MESHES="quad hex" scripts/bench.py ex12|ex17|ex45`,
  `arch-leapfrog-cuda-opt`, 183,000 Q1 rows on the square and 32,000 on the cube, 1, 2, and 4
  processes). Residuals take 0.08 to 0.30 of C's time and AD Jacobians 0.19 to 0.69; CG with
  Jacobi solves take 0.71 to 1.14, explicit heat steps 0.35 to 0.43. p-multigrid against GAMG
  takes 12 to 18 iterations against 22 to 37; whole runs take 0.13 to 0.45 of C's time, setup
  0.04 to 0.39 (GAMG sets up hexahedral Q2 in 6 to 22 seconds), and solves 0.41 to 0.62.
  Smoothed aggregation against GAMG: whole runs 0.18 to 0.66, setup 0.08 to 1.21, solves 0.48
  to 1.53 (1.24 and 1.53 only on hexahedral Q1 solves of 20 to 24 milliseconds). Newton took
  a second step on either side by roundoff, since one solve to `-ksp_rtol 1e-8` leaves the
  function norm at the default `-snes_rtol 1e-8`; the finite element benchmarks now pass
  `-snes_rtol 1e-6`, sum the iterations over the solves, stop Jacobi solves at 300 iterations
  as ex2's large grid does (ex12 and ex17), and run rows over 30 seconds once.
- Finite volumes (decision 22; section 16, choices 19 and 20): `fv-advection.rs` ports TS ex11's
  advection and shallow water (Rusanov and HLL fluxes) with `-ts_type ssp` (PETSc's `rks2`,
  `rks3`, and `rk104`, with adjoints, which C's TSSSP lacks). It matches C on the triangle
  and quadrilateral Gmsh squares, an annulus of triangles (`annulus.msh`), and C's own box, in
  192 configurations on 1, 2, and 4 processes: upwind, unlimited least squares, and all seven
  limiters, with the minimum, maximum, and integral of each functional at every step.
  Limited runs match for 5 steps only. C's least-squares weights come from a LAPACK
  pseudo-inverse and its geometry from other formulas, so unlimited states differ from ours
  by about one unit in the last place; a limiter's choice between slopes amplifies that by
  about 20 a step, and the printed digits part after 6 to 10 steps. C's debug and optimized
  builds agree exactly, so the cause is the order of operations. On a symmetric bump
  (C's `sw_hll` test), C's momentum on the axis is 1e-17 where ours is 0, and the limiter
  sees a ratio of roundoff. The compared meshes have no cells on an axis of the hump at
  (1.5, 1).
- Timing against `arch-leapfrog-cuda-opt` (`MESHES="square quad" scripts/bench.py ex11`, 20
  SSP steps of shallow water at CFL 3.6, 190,000 triangles and 183,000 quadrilaterals, walls
  on all sides; upwind, minmod least squares with Rusanov and with HLL): whole runs take 0.13
  to 0.28 of C's time on 1, 2, and 4 processes, steps 0.07 to 0.26, and residuals (C's
  `TSFunctionEval`, our `FVResidual`) 0.06 to 0.26.
- Field split (decision 23; section 16, choice 21): `fe-stokes` ports SNES ex62 (Stokes) with
  Taylor-Hood P2-P1 and Q2-Q1 on the Gmsh squares and cubes. It matches C in 215
  configurations on 1, 2, and 4 processes: additive and multiplicative splits, Schur
  factorizations `diag` (scaled either way), `lower`, `upper`, and `full`, preconditioners
  `a11`, `selfp`, and `self` (matrix-free), SIMPLE through `inner_` and `upper_` solvers, the
  pressure mass matrix as preconditioner matrix or none, with Newton and linear steps, each
  field's L_2 error, and the residual at the exact solution. With the trig solution the
  interpolated boundary velocity has a net flux, so the discrete system is inconsistent in
  the pressure constant and 3-D residuals stall near 4e-6 relative; C stalls the same way.
- Timing of ex62 (`scripts/bench.py ex62`; the bench meshes coarsened by 2, Taylor-Hood;
  FGMRES with full and lower Schur splits, the pressure mass with Jacobi to 1e-5, the
  velocity by GMRES with our smoothed aggregation against GAMG; `arch-leapfrog-double-opt` on
  one process, `arch-leapfrog-cuda-opt` on 2 and 4): the same iteration counts; whole runs
  take 0.59 to 0.93 of C's time, AD Jacobians 0.28 to 0.43, KSPSolve 0.66 to 1.05 (above 1
  only on the triangle square), PCSetUp 0.59 to 1.10. Each split takes the near-null space
  restricted to its field; without the velocity component constants, aggregation took 27 to
  43 iterations per velocity solve against GAMG's 12 to 14 (now 11 to 13).
- Refinement and multigrid on its levels (decision 24): `-dm_refine` and `-dm_refine_hierarchy`
  refine the distributed Gmsh mesh in place, and `-pc_type mg` takes the refined levels with
  Galerkin coarse operators, the field's levels in a field split. ex12, ex17, and ex62 match
  PCMG on refined DMPlex meshes in 138, 92, and 40 more configurations (447, 332, and 255) on 1,
  2, and 4 processes. The compare lets ours take fewer linear iterations than C (11 ex17 P2
  cases, where Chebyshev's noise differs) and stops ours at the coarsest mesh as PCMG does
  (`-mg_aggregate_coarse false`). C's nested interpolation fails on the refined P1 tetrahedral
  cube on 4 processes, and C's velocity multigrid in ex62 fails, so ex62's C side uses GAMG.
- Timing (`CONFIGS=cg+gmg|elas+gmg|full+gmg scripts/bench.py ex12|ex17|ex62`, the bench
  meshes coarsened 8 times and refined 3 times, ex62's 2 times from its bench meshes,
  `arch-leapfrog-double-opt` on one process, `arch-leapfrog-cuda-opt` on 2 and 4). Ours
  continues below the coarsest mesh by aggregation, C does LU there. ex12: 8 to 16
  iterations, against C's 7 to 16 (2-D P2 and Q2: 11 against
  8); whole runs 0.11 to 0.30 of C's time, setup 0.06 to 0.22, solves 0.12 to 0.79 (above 0.7
  only on 3-D degree 1 solves of 23 to 290 milliseconds). ex17: 9 to 21 iterations against
  8 to 22; whole runs 0.15 to 0.29, setup 0.04 to 0.20, solves 0.10 to 0.84 (C's parallel
  2-D P2 and Q2 solves take 10 to 18 seconds). C ran out of memory on hexahedral Q2
  elasticity, so the elasticity bench leaves hexahedra out. ex62 with the velocity by
  multigrid against GAMG: whole runs 0.34 to 0.64, KSPSolve 0.35 to 0.71, PCSetUp 0.48 to
  0.97. On 2 and 4 processes these are one run each without hexahedra; hexahedra there, timed
  on a loaded machine, fall inside the ranges. Before shared entities were owned by a hash
  (choice 22), rank 0 of 4 held 4.2 times rank 3's rows: totals up to 0.44 (ex12) and 0.38
  (ex17), ex62's PCSetUp up to 1.73.
- Additive Schwarz (decision 27, `-pc_type asm`): ex2 matches PCASM in 63 more configurations
  (225) and ex19 in 18 more (279), on 1, 2, and 4 processes, with every `-pc_asm_type`,
  overlaps 0 to 3, and ILU, LU, and Cholesky on the subdomains. Iteration counts and error
  norms agree to all printed digits.
- Timing on ex2 (`CONFIGS="gmres+asm asm+lu" scripts/bench.py ex2`, `arch-leapfrog-double-opt`,
  300x300 and 1000x1000, 1, 2, and 4 processes). With ILU on the subdomains, whole runs take
  0.92 to 0.96 of C's time, PCSetUp 0.61 to 0.64 on 2 and 4 processes, and PCApply 0.79 to
  0.94. With LU, PCSetUp takes 0.49 to 0.65 on 1000x1000, but PCApply takes 1.7 to 2.1 times
  C's (faer's LU solves), so whole runs take 0.53 to 1.49. With our LU (decision 35), PCApply
  takes 0.76 and 0.57 of C's time and KSPSolve 0.58 and 0.24 on 600x600, 2 and 4 processes;
  with our Cholesky, PCApply 0.74 and 0.50, setup and KSPSolve together 0.74 and 0.28.
- The reference builds must not use `-march=native`: it turns on PETSc's AVX-512 MatMult
  kernel (`--with-avx512-kernels` defaults to on), which gathers every row, and this CPU's
  Downfall (GDS) microcode mitigation slows gathers, so MatMult on ex2 took 4.1 times as long.
  For the same reason oxpetsc builds for baseline x86-64: `-C target-cpu=native` makes LLVM
  emit gathers and ex19's MatMult 4 times slower, and `x86-64-v3`, `opt-level = 2`, and fat LTO
  were no faster than the default `opt-level = 3` (O2 was 4 to 19 percent slower).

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
   The repository is public on GitHub (`caidao22/oxpetsc`), where CI runs `make check`.
6. **Decided: GPU data has a single home.** No host mirror. Transfers are explicit and logged,
   synchronization is visible, and the execution context is passed explicitly. NVIDIA first,
   through `cudarc`. See section 15.
7. **Decided: user GPU kernels in stable Rust compiled to PTX.** Pointwise residuals compile with
   the `nvptx64-nvidia-cuda` target and loop over points in Rust. A short CUDA C entry point,
   compiled by NVRTC, supplies what stable Rust lacks: the kernel ABI and libdevice math. It goes
   away when `abi_ptx` and the NVPTX intrinsics are stable. Library kernels that need shared
   memory or warp operations stay in CUDA C through NVRTC. Rust-CUDA is not planned: it pins a
   nightly and LLVM 7, against decision 1. See section 15.
8. **Decided: the device belongs to the communicator.** A `Comm` may carry a device, chosen once
   with `-device` or `Comm::with_device`, and every object created on it inherits that memory
   space. No vector or matrix has its own device option, unlike PETSc's `-vec_type` and
   `-mat_type`. The device `Comm` owns the NCCL communicator built from its MPI communicator and
   device, and splits keep the device. Kernels dispatch at run time on the recorded memory
   space. Data crosses spaces only in explicit components, such as a preconditioner that runs on
   the host inside a device solve, in the way `-pc_precision single` wraps one in another
   precision. libCEED's `Ceed` and Ginkgo's executors are the precedent. A compile-time backend
   parameter, as in Kokkos, was rejected: it adds a type parameter to every solver type, and
   dispatch costs nanoseconds against microsecond kernel launches. See section 15.
9. **Decided: the scalar type of user objects is a compile-time parameter.** Users write
   `Vector<f64>` or `Ksp<f32>`, or a type alias, and a program that picks its precision at run
   time does so with one `match` in `main` (ex19's `-scalar`). One build of oxpetsc serves every
   type, and precision inside solvers stays a run-time option per component
   (`-pc_precision single`). The compiler checks that the types of objects match.
10. **Decided: discrete adjoints from a tape of vector operations.** Integrators are written once,
    forward only, from residual evaluations, vector updates, and linear and nonlinear solves.
    Each step's operations are recorded and replayed in reverse with their transposes:
    transposed Jacobian products come from per-point AD of the residual, a linear solve becomes
    a transposed solve, and a Newton solve is one block handled by the implicit function
    theorem. Every integrator, including ones users add, gets its discrete adjoint without code
    of its own, unlike PETSc's adjoint per method. Second-order adjoints add a tangent rule to
    each operation (forward over reverse), with second derivatives from nested dual numbers, so
    users write no Hessian products. Methods that use the Jacobian inside a step (Rosenbrock) come last,
    since their adjoints need higher derivatives. dolfin-adjoint is the precedent. M3 ships
    three families of tableaux: explicit RK (default `3bs`), DIRK (with backward Euler and
    Crank-Nicolson as tableaux, in place of PETSc's θ-methods), and ARKIMEX pairs, and BDF of
    order 1 to 6, whose past states the runner carries through records, checkpoints, and
    adjoints. A transposed solve forms `Jᵀ` explicitly and runs the usual KSP
    and preconditioner on `σI − Jᵀ`, so every solver, including later external ones and the
    GPU path, works in adjoints without transpose code of its own. The reverse sweep recomputes
    `J` and the preconditioner at each step anyway, so the transpose is the only added cost.
    Preconditioners keep their analyses for two patterns (factors, ILU(0), matchings,
    multigrid), so recomputed steps that alternate `J` and `J^T` recompute values only.
    C offers the same as `-ksp_use_explicittranspose`; here it is the only way.
    A checkpoint holds either the state, from which the reverse sweep reruns a segment to
    rebuild its tape, or the step's stage values, which spare it the rerun. Schedules implement a trait; M3 has store-all, revolve, and CAMS
    in memory for a known number of steps. The recording keeps each step's `t` and `dt`, and
    reruns skip the controller, so they repeat the forward run exactly. Adaptive steps use the tableaux's embedded error
    estimates and a controller that repeats PETSc's `basic` step sequence. The adjoint treats
    accepted step sizes as constants and leaves rejected steps off the tape, as C does.
    Adaptive runs use store-all; online schedules and disk come after M3. A recorded forward
    run returns a recording that owns the checkpoints and borrows the stepper, grid, model, and
    parameters: `ts.solve_recorded(&da, &model, &p, &mut u)`, then `rec.adjoint(&mut lambda,
    &mut mu)`, so the compiler rules out an adjoint without a forward run or after the model
    changed. The recording can be swept again, for other costs or Hessian products. Several
    costs share one reverse sweep, one `lambda` each. Terminal and integral terms are given
    point by point as a `Cost` to `rec.adjoint_with_cost`, with every derivative from dual
    numbers and the integrals by the method's own quadrature in place of PETSc's quadrature TS;
    linear terminal terms can also come as `lambda = dJ/du(T)`. Models receive
    parameters as `&Params<S>`; in M3 it holds replicated values (`p.global(i)`), and a
    distributed field (`p.field()`) can join later, with matrix-free `Jᵀv`, without breaking
    models. Users register RK and ARKIMEX tableaux; the `Method` trait for new families sits
    behind the `unstable-method` feature; BDF has now shaped it (`StepContext::history`,
    `Step::keep`).
11. **Decided: models are written once; the library derives every derivative.** A model is one
    function generic over `Scalar`, per grid point or over a small system, with parameters as
    arguments of the same type. A time-dependent model fills labeled terms of
    `m(u) u' = stiff + nonstiff`: explicit methods use both terms, implicit methods treat both
    implicitly, and IMEX splits them, so moving a term between the two is the only change. The
    time-derivative side is the identity by default; `m = 0` marks an algebraic equation, and
    a diagonal `m(u)` is allowed. Mass matrices that couple neighbors wait for unstructured
    meshes (M5). Jacobians, shifted Jacobians, parameter Jacobians, transposed products,
    Hessian terms, and cost-function derivatives come from dual numbers, with sparsity from the
    stencil; `-snes_jacobian (ad|fd|ad_product)` chooses the source, and `-snes_mf` keeps
    PETSc's finite-difference products. This replaces PETSc's
    `IFunction`, `IJacobian`, `RHSFunction`, `RHSJacobian`, their parameter and Hessian
    variants, the shift, and the quadrature TS. SNES uses the same pattern (`GridResidual`). A model
    that cannot be generic runs with finite differences, or wraps its non-generic call in a
    type that supplies the call's derivative, so dual numbers pass through it.

12. **Decided: unstructured meshes come from outside; assembly stays in oxpetsc.** Meshes come
    from Gmsh files or plain arrays. oxpetsc owns distribution, degree-of-freedom maps, the cell
    loop, quadrature, element geometry, and assembly, so a model written once over `Scalar`
    keeps AD, adjoints, and Hessian products. MFEM, deal.II, and Firedrake are not linked; they
    are sources of meshes and baselines. The first version has triangles and tetrahedra, P1 and
    P2 Lagrange spaces, models in PETSc's `f0`/`f1` form at quadrature points with AD in place
    of `g0` to `g3`, a native Hilbert-curve partitioner, and matrix-free AD products besides
    assembled Jacobians. The scalable preconditioner is decision 14.
    Section 16 gives the design.
13. **Decided: solvers take problems through traits; discretizations bind models to them.**
    Each solver states what it needs as a trait over vectors and matrices: `NonlinearProblem`
    for SNES (the residual, and a Jacobian matrix, a coloring, or products), and for TS
    `TimeProblem` and `TimeCost` (M4 step 5): evaluations and stage solves, and the derivatives
    their tangents and adjoints take. Each discretization binds its own kind of model:
    `GridResidual` in oxpetsc-dm and `FeResidual` in oxpetsc-fe for SNES, `GridOde` in
    oxpetsc-ts and `FeOde` in oxpetsc-fe for TS. The problem owns
    its Jacobian matrix, so callers such as TS share it with the solver. A
    solver has one entry (`Snes::solve`), so a new discretization adds a binding and no solver
    methods, users can bring their own discretization, and solver crates do not depend on
    discretizations. The alternatives were a method per discretization (`solve_grid`,
    `solve_fe`), which multiplies with solvers and their variants, and closures written by each
    user. The SNES trait is open, since `Snes::solve` already took any residual and Jacobian;
    the TS traits are public only with the `unstable-problem` feature (which oxpetsc-fe turns
    on) until more bindings have tested them. oxpetsc-ts is an exception to the crate rule: it
    keeps `Model`, `Cost`, and `GridOde` and depends on oxpetsc-dm, which avoided moving about
    1,000 lines and the M3 imports; moving them to oxpetsc-dm was the alternative. A solver-owned copy of the
    matrix (twice the memory) and a matrix passed by the caller, as in PETSc's
    `SNESSetJacobian`, were the alternatives to the problem owning it. The binding types are
    named for the function they give, `GridResidual` and `FeResidual`, not as kinds of problem.
14. **Decided: native multigrid, with hypre's BoomerAMG beside it** (2026-12-13). The scalable
    preconditioner has four parts: a native multigrid framework (levels, smoothers, coarse
    solves, and cycles, as PCMG); native geometric multigrid on `Da` and
    p-multigrid on finite element spaces (decision 21); a native smoothed-aggregation AMG for vector problems
    such as elasticity, with near-null spaces taken from the space (GAMG's role, designed for
    oxpetsc rather than ported); and hypre's BoomerAMG (feature `hypre`), the scalar AMG and a
    coarse solver for the others. BoomerAMG came first. It links the user's hypre from
    `HYPRE_DIR` through hand-written bindings for about 50 functions, with the integer types
    from `HYPRE_config.h`; builds in single, long double, complex, or mixed precision are
    refused. hypre solves in place on oxpetsc's vector arrays, lent through
    `HYPRE_IJVectorSetData` (hypre 2.33 or later), so applications copy nothing and need none
    of hypre's internal headers, which PCHYPRE uses to swap pointers. The matrix is copied
    into hypre's format at setup, since hypre stores each row's diagonal entry first. The
    interface is oxpetsc's, not PCHYPRE's: a typed `boomeramg::Config` that the
    `-boomeramg_*` options fill, with names the native multigrid will share (cycle, levels,
    smoother, sweeps, coarse size), and hypre's current defaults (HMIS, extended+i
    interpolation with four entries per row, l1-Gauss-Seidel forward then backward) rather
    than PCHYPRE's, which are hypre's old ones (Falgout, classical, no limit, hybrid SSOR). The
    smoother after the coarse correction defaults to the adjoint of the one before, so cycles
    stay symmetric for CG. PETSc's names (`-pc_hypre_boomeramg_*`) and defaults were the
    alternative; the compare scripts translate between the two. The other alternatives were hypre alone (Ruge-Stüben AMG is weaker than smoothed aggregation on
    elasticity, and hypre's nodal coarsening ignores eliminated component constraints, hypre
    issue 1495), native AMG alone (years to match BoomerAMG's robustness and GPU support), a
    port of GAMG (C tied to PETSc's matrix internals), and bindgen (libclang at build time for
    a small interface).
15. **Decided: multigrid takes its grids through a `Hierarchy` trait** (2026-12-14). A
    `Hierarchy` gives a default number of levels and the interpolations between them, coarsest
    first. `Da` implements it; `Ksp::set_hierarchy` passes one to the preconditioner, and SNES
    takes it from the problem trait (decision 13, `NonlinearProblem::hierarchy`). `Mg` also takes explicit interpolations,
    and the `Pc` trait is unchanged (until decision 16). The trait plays the part of the DM that PETSc's
    `KSPSetDM` attaches, reduced to what multigrid uses. The options are oxpetsc's (`-mg_cycle`,
    `-mg_levels`, `-mg_sweeps`, `-mg_smoother (chebyshev|gauss-seidel)`, `-mg_coarse_solver`),
    with names shared with
    BoomerAMG, rather than PCMG's per-level KSP prefixes. The defaults differ from PCMG's where
    PCMG's are weak in parallel or need a discretization: coarse operators are Galerkin products,
    the smoother is two Chebyshev
    steps with Jacobi rather than SOR, and the coarsest level is solved by LU even with one
    level. The alternatives were a method per discretization on `Ksp` (`set_da`), a full DM
    object, and passing the hierarchy through the `Pc` trait.
    Rediscretized coarse operators (`-mg_coarse_operators rediscretize`, 2026-12-14) come from
    the problem: at each Jacobian, SNES moves the solution to the coarse grids with the
    hierarchy's injections (`Hierarchy::injections`, PETSc's for `DMDA`), and
    `NonlinearProblem::coarse_jacobians` fills the coarse matrices. `GridResidual` evaluates
    the AD Jacobian of its point function on each coarse grid, so the function reads the grid
    size from the patch. Linear solves give `Mg::set_operators` through `Ksp::mg_mut`. Galerkin
    stays the default: it needs no discretization and suits variable coefficients. The
    alternative was coarse operators from the `Hierarchy`, which has no state and so works
    only for linear problems. TS stage solves rediscretize too (2026-12-30): `StageFn` implements
    `coarse_jacobians`, moving the stage's `z` to the coarse grids by the same injections as
    the state and taking the AD Jacobian of the stage function there (ex5adj matches C's
    `-pc_mg_galerkin none` in 6 more configurations). Stages in CUDA memory (`DeviceStage`)
    do it on the device: each coarse grid has the model's function bound by
    `DeviceFun::on_grid`, with its own bytes (owned box, injected `z`), and assembles the
    Jacobian there.
18. **Decided: point-block smoothing by default** (2026-12-16). Multigrid's Jacobi (inside
    Chebyshev) and Gauss-Seidel invert each node's diagonal block, nodes found from the matrix
    as smoothed aggregation finds them (consecutive rows with the same columns), so coupled
    systems need no block size and scalar problems are unchanged; `-mg_point_blocks false`
    gives point smoothers. C's comparisons use `pbjacobi`; C has no point-block SOR for AIJ.
    The alternatives were blocks for smoothed aggregation only, and an option that is off by
    default, which users would have to know about.
17. **Decided: smoothed aggregation that sets itself, with two overrides** (2026-12-15;
    overrides 2027-01-01). oxpetsc's own
    smoothed aggregation, not a copy of GAMG: GAMG's threshold, aggressive-coarsening, square
    graph, eigenvalue-estimate, process-limit, and reuse options are decisions the solver
    makes itself, from a coarsening target, fixed safe choices, and the matrix's pattern.
    Root priorities hash the global node number, so the hierarchy does not depend on how rows
    are divided among processes, and that independence is the main correctness test in place
    of matching C digit for digit; GAMG and BoomerAMG are the benchmarks. The levels are
    `Mg`'s, with interpolations from the matrix, and the near-null space comes like the null
    space (decision 16). The alternatives were matching GAMG exactly, which inherits its
    tuning surface and random shuffle, and matching it on one process only.
    The defaults adapt (threshold halved per level, distance by stencil width); `-mg_sa_threshold`
    (0 to below 1) and `-mg_sa_distance` (2 or 4, finest level) override them and nothing else
    is exposed.
    On P2 problems with a mesh, `-pc_type mg` (p-multigrid) is the better choice: ex12 on the
    square mesh (one process, CG to 1e-8) takes 12 iterations and 0.97 s for setup and solve
    with `mg`, against 19 and 1.65 s with SA on the P2 matrix. SA's levels there coarsen about
    31 times per level (distance-4 aggregation on the wide stencil). Tried and dropped, each
    on that case: distance-2 aggregation (14 iterations, setup and solve equal), the Chebyshev
    degree and interval (at most one iteration), a second smoothing pass on the prolongator
    (8 to 11 iterations against 12 on the bench's two solves, but setup 28 to 69 percent
    higher, so the total is worse in all four cases tried), and SA on the low-order-refined P1
    matrix as the preconditioner matrix (15 iterations, 1.29 s without assembling that matrix,
    one process, 2-D only). SA stays for P1, systems, and problems without a mesh.
16. **Decided: null spaces belong to the solver and the problem, not the matrix** (2026-12-14).
    `Ksp::set_null_space` and `set_transpose_null_space` take a `NullSpace`;
    `NonlinearProblem::null_space` gives one to SNES; `Pc::set_null_space` (ignored by default)
    passes it to preconditioners such as multigrid. Matrices stay plain data, where PETSc
    attaches null spaces to the `Mat`. Removal follows PETSc's rules: from the right-hand side
    only with a transpose null space, and from preconditioned vectors only with left
    preconditioning (not FGMRES), so results compare with C. Multigrid's coarsest level
    factors the matrix bordered by the null space, which makes it nonsingular; PETSc shifts
    zero pivots instead, whose solution depends on roundoff. The alternatives were null spaces
    on `CsrMat`, which every operator type would need, and removing them in every method
    (the projected-Krylov approach), which departs from C's iterates.
19. **Decided: multigrid in CUDA memory** (2026-12-16). The setup and the cycle run on the
    device. Galerkin products take their pattern from our own symbolic SpGEMM (decision 34)
    and their values from our kernel, one warp per row and one lane per entry, each entry
    summed in the host's order, so they agree with the host to the bit; rows of A with 64
    entries or more on average take a block per row and atomic adds, whose order varies. Transposes use cuSPARSE's csr2csc; `Da`
    interpolations and smoothed aggregation (strength graph, aggregation, tentative
    interpolation, smoothing) have their own kernels. A matrix built on the device has no
    host copy until something reads one, which downloads it once. The cycle runs Chebyshev
    with Jacobi or point-block Jacobi and the coarse solve; Gauss-Seidel is multicolor there
    (decision 31).
    The coarse solve defaults to each process's rows of the inverse, applied in one kernel
    (up to 4096 rows); cuSOLVER's dense LU and the host LU are options. The star forest passes
    device buffers to MPI when the library reports CUDA support (`-gpu_aware_mpi auto`), and
    copies through host memory otherwise. The alternatives were the setup on the host with
    uploads (the first version, with PCSetUp 1.5 to 1.9 times C's); a host copy of every
    device-built matrix (twice the traffic for copies rarely read); keeping cuSPARSE's values
    for the products (it saves our kernel, 6 of the 90 ms of products at 2049x2049, and loses
    the host's bits); requiring GPU-aware MPI, as
    PETSc does unless told otherwise, which fails on MPI builds without CUDA; and the coarse
    solve on the host each cycle, or with cuDSS, a separate install.
20. **Decided: device residuals from one file compiled twice** (2026-12-17). A residual that
    runs on the GPU lives in its own file, which the program includes as a module and a
    build-script call (`oxpetsc-build`) also compiles for `nvptx64-nvidia-cuda` into PTX that
    the program embeds; it uses only `oxpetsc-kernel`, which holds `Scalar`, `Dual`, and
    `Patch` and builds without the standard library on the GPU. At run time the PTX is linked
    with a short NVRTC entry point (decision 7). The AD Jacobian is formed as on the host:
    one thread per point, derivatives against the whole stencil, values written into the
    matrix's device copy at positions found once. The alternatives were a separate package
    per residual (a folder and manifest per application); compiling the residual at run time
    (rustc on every machine that runs it); colored passes with fewer derivatives per point
    (one residual evaluation per color); and the Jacobian on the host (a copy per Newton
    step). Arithmetic agrees with the host's to rounding: the GPU contracts multiplies and adds
    (since 2026-12-23), and `exp` and other libdevice functions may differ by an ulp. As built: the program loads the PTX with
    `load_device_kernels(device_kernels!(file))`, which keys it by the function's type, and
    `GridResidual` on a communicator with a device runs the function there or reports why it
    cannot (no code, or a scalar other than `f64`); there is no host fallback, since the
    vectors live on the device. The AD Jacobian differentiates 4 inputs per evaluation and
    keeps each thread's stencil box in local memory for boxes of widths 1 and 2, in scratch
    memory otherwise: with 20 lanes as on the host and the boxes in scratch memory, the
    Jacobian took 1.8 to 2.1 times as long on ex19.
21. **Decided: p-multigrid by degree, smoothed aggregation below** (2026-12-17). A P2 space
    gives multigrid a two-level `Hierarchy`, P1 on the same mesh below it
    (`FeResidual::hierarchy`, and FE stage solves in TS): P1 interpolates onto P2 exactly,
    edge midpoints taking the mean of their ends, and injection takes the vertex values. When
    the coarsest Galerkin operator of any hierarchy still has more than 1000 rows, smoothed
    aggregation (decision 17) continues below it from that operator, with the near-null space
    moved down by injection (`-mg_aggregate_coarse`, on by default). The number of levels
    (`-mg_levels`) caps the total, aggregation's included (decided 2026-12-18): a grid
    hierarchy builds all of them, as PCMG does, and a degree hierarchy, which has two
    (`Hierarchy::max_levels`), leaves the rest to aggregation. Turning aggregation off whenever
    the number is set was the alternative. One preconditioner, `-pc_type mg`, covers P1 (aggregation
    only) and P2 (degree, then aggregation). Matrices are assembled, not matrix-free as
    decision 14 planned: the AD Jacobian assembles P2 anyway, and Galerkin P1 needs no
    rediscretization; matrix-free smoothing waits for higher degrees. C PETSc has no
    comparable option path, so GAMG and PCHYPRE on the same P2 problems are the references.
    The alternatives were a degree hierarchy ending in LU on P1 (too large on fine meshes),
    BoomerAMG below P1 (needs the `hypre` feature), and a separate `-pc_type pmg`.
    Aggregation below a hierarchy works at distance 2 even on wide stencils (decided
    2026-12-20): distance 4 there coarsened about 30 times and cost up to a third more
    iterations (ex12 square P2 on refined meshes: 14 against 11; cube P2: 13 against 9), at no
    gain in time. Ending refined-mesh hierarchies in LU, as PCMG does, was the alternative; it
    gets expensive on large 3-D coarse meshes.
22. **Decided: finite volumes as a model of fluxes, bound for TS** (2026-12-18). A crate
    `oxpetsc-fv` has `FvModel<C, D>`: a numerical flux through a face and a state outside each
    boundary face (PETSc's `PetscRiemannFunc` and `DM_BC_NATURAL_RIEMANN`), written once over
    the scalar, with `rusanov` and `hll` built from a physical flux and wave speeds. `FvOde`
    binds a model to a mesh of cell averages as a `TimeProblem` (decision 13), so explicit
    methods, implicit ones through the AD Jacobian, tangents, and adjoints all come from
    one model. Reconstruction is PetscFV's: upwind, or least-squares gradients from the
    face neighbors, limited per cell by PETSc's limiters, with boundary neighbors at
    the reflected centroid. As in C, boundary ghosts enter the limiter with zero values. C's
    `PetscFV` and its `DMTS` local callbacks were the reference; a cell-loop residual, as in
    oxpetsc-fe, was the alternative, but a face loop computes each flux once. ex11's Euler
    equations (gas dynamics), ROSW, and C's time 0 for the ghosts it builds from the limited
    states are left out.
23. **Decided: field split over named fields of one space** (2026-12-19). A mixed problem is
    one `Space` with a degree per field (`SpaceBuilder::field(name, components, degree)`) and
    one `FeModel` over all components, so AD, adjoints, and multigrid see one model (section
    16, choice 21). The problem names its splits (`NonlinearProblem::splits`, filled by
    `FeResidual` from the fields), so options read `-fieldsplit_velocity_*`; `Ksp::set_splits`
    takes them from linear users. A preconditioner matrix comes from a second model term,
    `FeModel::eval_preconditioner`, differentiated like the residual
    (`NonlinearProblem::preconditioner_matrix`, `Pc::setup_with(amat, pmat)`, `-pc_use_amat`,
    `-pc_fieldsplit_off_diag_use_amat`), in place of PETSc's separate `g0` to `g3` kernels.
    `-pc_type fieldsplit` covers PCFIELDSPLIT's additive, multiplicative, and Schur splits
    (diag, lower, upper, full; `a11`, `selfp`, `self`; a matrix-free complement; the `inner_`
    and `upper_` solvers). A field's constant null space (`set_constant_null_space`) goes to
    its split solvers, as C's "nullspace" on the field's index set does; the near-null space
    goes restricted to each field, so smoothed aggregation on the velocity keeps its component
    constants (or rigid-body modes), as GAMG takes the block size. `FeOde`'s stage
    solves, and the adjoint solves that reuse their solver, split the fields too; a separate
    preconditioner term for time models is not done. The alternatives were
    a space per field with a model per pair of fields, which multiplies per discretization,
    and index sets from the user only. FETI-DP, BDDC, and Vanka splits are left out.
24. **Decided: geometric multigrid on refined meshes** (2026-12-20). `Mesh::refine` splits
    each cell regularly (section 16, choice 22) and the refined mesh keeps the mesh it came
    from with each cell's parent (`Mesh::coarser`, `Mesh::parent`); `-dm_refine` and
    `-dm_refine_hierarchy` (`Mesh::refine_from_options`) drop or keep the coarser meshes, as
    DMPlex's options do. A space on a mesh that keeps its coarser meshes gives multigrid a level
    per mesh with the same degree and fields (`MeshLevels`): each fine node takes the coarse
    basis of its parent cell at its position there, so the interpolation is exact for the
    coarse space, and smoothed aggregation continues below the coarsest mesh as in decision 21.
    The space builds the coarse spaces again from its own settings, so `FeResidual` and
    `FeOde` need no new API. Coarse operators are Galerkin products; rediscretized ones, as on
    `Da`, are left for later. The alternatives were a separate hierarchy object the user
    builds from the meshes, which every discretization would need its own of, and P1 on the
    coarser meshes below P2, which C's PCMG on DMPlex does not do, so it could not be checked
    against C.
25. **Decided: finite element spaces number their owned nodes by reverse Cuthill-McKee**
    (2026-12-21). Matrix products on large FE problems are bound by the gather of `x`: in C's
    order (vertices, then edges, faces, cells), the median distance between a row and its
    columns on ex17's P2 square is 313,000, and the 12 MB `x` barely fits in the cache. C's
    inodes and our row groups read each `x` entry once per pair of rows, and prefetching helped
    some meshes and hurt others by up to 27 percent. Each process orders its owned nodes by RCM
    over the nodes that share cells (`Reorder::Rcm`, the default; `-fe_reorder none` keeps C's
    order), and fields keep their contiguous ranges. The median distance falls to 21, products
    on that matrix take 0.41 of the time, and the p-multigrid P1 level keeps the order. Products
    stay bit for bit with `-device_mat_mult cpu_order`; ILU, SOR, and aggregation see another
    order, and the compares pass unchanged. The alternatives were reordering the assembled
    matrix, which every discretization would need, and tuning the product kernel, which the
    measurements above ruled out.
26. **Decided: sparse Cholesky in a nested dissection order of our own** (2026-12-22). faer
    orders by AMD, which fills more than C's nested dissection: on ex2's 1000x1000 grid, 1.7
    times the entries. `order::nested_dissection` follows SPARSEPACK's `gennd`, as C does:
    each connected part is split by the middle level of a breadth-first search from a
    pseudo-peripheral vertex, with the separator numbered last. It runs in place over ranges
    of one array, with search stamps in place of masks, and takes 0.3 s on 1000x1000 (C's
    ordering 0.26 s). The factor's entries fall to within 0.5 percent of C's. On the Gmsh
    meshes of ex12 (P1 and P2 triangles, P1 tetrahedra), they fall to 0.70 to 0.80 of AMD's, with setup
    0.61 to 0.65 of its time. faer's supernodal solve was replaced by one with a right-hand
    side of one column, which gathers the rows below each supernode (0.82 to 0.86 of faer's
    time). LU keeps COLAMD: faer pivots rows, so its column order bounds the fill through
    `A^T A`, and the nested dissection order made setup 1.12 to 1.16 times slower and solves
    1.13 to 1.22. Matching C's LU solves needs an LU without pivoting in a symmetric order, as
    C's native LU is, which is left for later. The alternatives were a partitioner-based
    dissection (METIS-like multilevel bisection), which fills less on irregular meshes but is
    far more code, and leaving AMD.
27. **Decided: additive Schwarz over an `Overlap` in oxpetsc-mat** (2026-12-22). `Overlap`
    grows each process's rows by levels of the matrix graph (PETSc's `MatIncreaseOverlap`),
    fetches the rows owned elsewhere with the sparse products' remote-row exchange, and holds
    the submatrix in increasing global order, as PCASM sorts it, so ILU on a subdomain matches
    C's. A star forest restricts to the subdomain and adds back to the owners. New values with
    the same patterns are refetched into the same subdomain pattern, so the local
    factorization keeps its analysis. `Asm` takes one subdomain per process and any block
    preconditioner (`-sub_pc_type`), with PETSc's `-pc_asm_overlap` (default 1) and
    `-pc_asm_type` (default `restrict`). In CUDA memory, kernels restrict and prolong, the star
    forest adds back on the device (`Sf::reduce_add_device`), and the subdomain solvers run
    there (decision 28). Several subdomains per process, the multiplicative local type, and
    subdomains from `Da` or the mesh were left for later. The alternative was keeping the
    overlap private to the preconditioner, which multigrid Schwarz smoothers could not reuse.
28. **Decided: ILU(0) and triangular solves in CUDA memory by kernels of our own** (2026-12-22).
    Block Jacobi and additive Schwarz run with `-device cuda`, their subdomain solvers on the
    device (`LocalPc::setup_device`). ILU(0) factors and solves there. LU and Cholesky use
    our supernodal kernels (decision 32) or cuDSS (decision 29), or factor on the host with
    faer and solve on the device, the factors
    copied as rows. The kernels (`factor_cuda.rs`):
    - Rows are sorted by level (computed on the host), each level padded to whole warps. Warps
      claim 32 rows at a time from a counter, so a row waits only on rows claimed before it,
      by warps that run: no barrier between levels, which overlap. The threads launched, four
      times the widest level, bound the rows in flight.
    - A solve's output starts as a signaling NaN, which arithmetic does not make, and readers
      poll the values themselves: no flags or fences. The lanes of a warp wait together
      (`__all_sync`), and short rows load their own values before they wait. On ex2's ILU,
      barriers between levels took 4.5 to 7 times as long, per-row flags with fences 3.5 to 4.
    - The factorization waits on per-row flags with a generation per launch and refuses the
      pivots the host refuses.
    - The host analyzes a pattern once. Later setups copy the values from the matrix's device
      block (`LocalPc::setup_device_block`), so a Jacobian assembled on the device never
      visits the host. Schwarz keeps its subdomain matrix in CUDA memory
      (`Overlap::update_device`): a kernel fills it from the blocks there, and only the rows
      of other processes pass through the host (0.25 MB per setup on ex19 at 257x257 on 2 processes).
    - Rows with the same columns (the unknowns of a point) are solved and factored as units of
      up to 8 rows, by 1 to 32 lanes (about one column each): the lanes read each column
      outside the unit once for all its rows, and each lane then solves one row of the unit,
      taking the earlier ones by shuffles. Levels count points instead of rows. On ex19
      (385x385, 4 unknowns per point), ILU solves took 36 ms each row by row and take 2.9 ms
      (C's `SpSV` 17 ms); the factorization takes 0.02 s against 0.42 s.
    - Rows longer than 8 entries take a warp each, the lanes sharing the entries, which direct
      factors sort by level so the warp waits at the end.
    - LU on the device is faer's simplicial factorization, since its supernodal factors are
      private, with columns in nested dissection order: COLAMD's factors had 2.2 times the
      entries and took 4 times as long to compute.

    Results agree with the host's to rounding: matching its bits (the first version) made
    multi-unknown solves row by row. The alternatives were cuSPARSE's `csrilu02` and `SpSV`, as
    C uses, which are slower, and host solves, with two copies per application.

29. **Decided: LU and Cholesky in CUDA memory by NVIDIA's cuDSS** (2026-12-22). With
    `-device cuda`, cuDSS analyzes, factors, and solves on the device
    (`-pc_factor_mat_solver_type cudss`, PETSc's name) when `libcudss.so.1` loads at run time
    (`CUDSS_DIR` or the loader's path). oxpetsc does not link it, so builds need nothing. It
    was the default until decision 32.
    - A new pattern is analyzed (the reordering on host threads, `-pc_factor_threads`,
      by default the cores over the processes on the node); new values on the same pattern
      refactor. The values come from the matrix's device block, without host copies.
    - Deterministic mode is on (`-pc_factor_cudss_deterministic`): without it, solves on the
      same matrix differ from run to run in the last places. It doubles the solve's time.
    - General matrices use cuDSS's pivoting, which perturbs tiny pivots instead of failing;
      Cholesky reports a pivot that is not positive as `ZeroPivot`.
    - On ex2's 1000x1000 matrix (LU): analysis 1.0 s on 16 threads (3.3 s on one),
      factorization 0.13 s, refactorization 0.11 s, solve 13.6 ms (6.7 ms without determinism).
      faer's path took 17 to 18 s to set up and solves in 3 ms; C sets up in 8 s.
    - Our nested dissection given as cuDSS's permutation made 1.7 times the fill and 37 times
      the factorization time: cuDSS takes its parallelism from its own dissection tree.

    The alternatives were a numeric factorization of our own on the device over a host
    analysis, without pivoting as C's native LU, or with the pivots of a first host
    factorization. Both keep our faster triangular solves; cuDSS was chosen for its pivoting
    and maturity. The faer path stays: past about 1300 solves per factorization its solves
    win back the setup.

30. **Decided: BoomerAMG on the GPU through hypre's own CUDA path** (2026-12-22). With
    `-device cuda` and a hypre built with CUDA (`HYPRE_USING_GPU` in its configuration),
    BoomerAMG sets up and solves in CUDA memory, as PCHYPRE does for `aijcusparse`.
    - The IJ matrix is built from device arrays: a kernel gathers the values into hypre's
      order, the pattern kept while the matrix's patterns stay. The vectors are lent as on the
      host.
    - Memory location and execution policy are set before each setup and solve, so host and
      device solvers coexist. hypre runs on its own streams; the device is synchronized before
      and after each call.
    - Defaults in CUDA memory are hypre's GPU ones, PMIS coarsening and l1-Jacobi, as PCHYPRE's;
      the host keeps HMIS and l1-Gauss-Seidel. Settings that hypre does not run on the GPU
      (Falgout, CLJP, and Ruge-Stüben coarsening; classical, standard, and ext+i-cc
      interpolation; Jacobi and CG smoothing) are refused with `Unsupported` instead of the
      crashes they caused. Double precision only.
    - ex2 matches PCHYPRE on C's CUDA build in 108 configurations on 1, 2, and 4 processes
      (`make compare-cuda-hypre`).

    The alternative was hypre on the host with copies at each application, or AmgX, which
    C does not use and which adds another dependency.

31. **Decided: multicolor Gauss-Seidel in CUDA memory** (2026-12-22). Gauss-Seidel is
    sequential; on the device the nodes of each process's diagonal block are colored so that
    nodes coupled either way differ (greedy, in node order, on the host once per pattern), and
    each color updates at once. A symmetric sweep runs the colors forward and back, the last
    color once: a 5-point grid takes three steps per sweep, a 9-point one seven.
    - Rows are copied in color order, both blocks together, so each color's step reads only
      its rows (the sweeps' GPU time on ex29 at 1025x1025 went from 21.0 to 17.3 ms); the
      copy's values are gathered on the device at each setup, the order kept while the
      pattern stays (`GaussSeidel::update`). One-row nodes take a kernel without the node
      block's local array (15.0 to 12.4 ms of kernel time).
    - Point and node-block sweeps (`-mg_point_blocks`) use the node block inverses formed on
      the device.
    - Iterations: on ex29, equal to C's sequential SOR in 31 of 45 runs and one more in the
      rest (`make compare-cuda` checks this); on a coupled 2-component Laplacian with smoothed aggregation, 1.2 to 1.5 times
      the host's.

    The alternatives were the host sweeps with two copies per application, which C's CUDA
    build does (it has no device SOR), and Jacobi-like relaxations (l1-Jacobi), which are
    Chebyshev's job. A single-block launch for small levels, to save launches, made no
    difference in wall time.

32. **Decided: LU and Cholesky in CUDA memory by kernels of our own** (2026-12-22),
    `-pc_factor_mat_solver_type oxpetsc` (`supernodal_cuda.rs`), the default for both.
    The host orders by our nested dissection (on threads, the same ordering for any count) and
    takes faer's supernodal symbolic factorization, of `A` or, for LU, of `A + A^T`; the device
    factors and solves.
    - Supernodes are dense column-major panels, cut into pieces of up to 32 columns. Each step
      updates 32-row tiles (one block per tile: every descendant's contribution at the
      supernode's first step, left-looking; the earlier pieces of the same supernode,
      right-looking), then factors the step's pieces: a warp for up to 8 columns, else a
      block for the diagonal block and blocks of 256 rows below it. One block owns a tile and
      adds in a fixed order, so factors repeat bit for bit.
    - LU keeps a `U^T` panel beside `L` with the same pattern. Pivots are static: one below
      `sqrt(eps)` times the largest entry is raised to it, without row exchanges, as
      SuperLU_DIST does; Krylov iterations correct the perturbation. Cholesky reports a pivot
      that is not positive as `ZeroPivot`.
    - The cost of static pivots: on a 40x30 grid whose even rows have zero diagonals, GMRES
      converges in 3 iterations, but the true residual stops at 2.5e-8 of the first, since
      the raised pivots make the factors ill-conditioned. cuDSS gets 2e-14 in one iteration
      from its matching, a row permutation that puts large entries on the diagonal before it
      factors; without matching it stops at 1.5e-2 in 6, with or without its pivoting within
      blocks. A threshold of 1e-4 times the largest entry gave us 4e-12 in 6 iterations.
      With our matching (decision 33), 1.2e-12 in one, no pivot raised.
    - Solves go by levels of the supernode tree: a warp per narrow supernode, a block with a
      shared diagonal tile per wide one, and the updates from rows outside a supernode as row
      products over copies of the panel rows.
    - On ex2 at 1000x1000 and 2000x2000, against cuDSS: setup 0.53 to 0.56 of its time,
      KSPSolve 0.40 to 0.56 (Cholesky at 1000x1000: setup 0.55 s against 1.03 s, KSPSolve
      22 ms against 55 ms). Cholesky's setup at 1000x1000: nested dissection 0.19 s on 16
      threads (0.42 s on one), symbolic 0.16 s, plan 0.12 s, numeric 0.1 s.

    LU defaults to ours too: cuDSS's pivoting is also local and perturbs tiny pivots (its edge
    on zero diagonals is its matching), and C's native LU does not pivot at all. The
    alternatives were cuDSS (decision 29, on request), a refactorization by cuDSS when a pivot
    was raised, and faer's factors solved on the device, whose solves (44 ms per application on
    the same matrix) serialize along the dense separators. The tile updates still dominate the factorization (63 ms of Cholesky's kernel
    time): each tile of a large supernode scans the whole descendant list of its piece. Lists
    per tile, and multi-block solves of the root supernodes (2 ms per application), are left
    for later.

33. **Decided: matchings for the solvers that do not exchange rows** (2026-12-23).
    `Matching` (oxpetsc-mat) computes MC64's maximum product matching of a process's matrix: a
    row permutation `P` and scalings with `B = Dr P A Dc` of unit diagonal and no larger
    entry. `Matched` (oxpetsc-ksp) runs ILU(0), Jacobi, or our LU in CUDA memory on `B` and
    applies `A^-1 = Dc B^-1 Dr P`, on the host or the device; block Jacobi and Schwarz blocks
    take it too. `-pc_matching none|auto|always`, `auto` by default: only when a diagonal
    entry is missing or under a hundredth of its row's largest, decided once per pattern, and
    not for faer's LU and cuDSS, which exchange rows, or Cholesky, which needs symmetry. C
    PETSc has none of its own (only through MUMPS or SuperLU_DIST).
    An identity matching is dropped for ILU(0) and Jacobi (`LocalPc::scale_invariant`: diagonal
    scalings change nothing there); ex19's weak diagonals triggered one, which cost 12 percent of
    PCApply and 5 percent of the run (ex19, 257x257: PCApply 0.80 to 0.91 of C's time, from 0.92
    to 1.05).
    - The matching is kept while the pattern stays and its diagonal entries are not weak
      (6 to 8 ms per check at a million rows), so the inner solver keeps its analysis of
      `B`; recomputing it each setup would redo our LU's ordering, symbolic factorization,
      and plan (0.47 of its 0.63 s at 1000x1000) whenever the permutation moved. Those of two
      patterns are kept, as Direct and ILU(0) keep two analyses: adjoints with recomputed
      steps (revolve, cams) alternate a Jacobian and its transpose.
    - The algorithm: MC64's starting duals, tight diagonals first, augmenting paths along
      tight edges by depth-first searches (Pothen and Fan), then Dijkstra searches from all
      free rows at once while that matches many rows (ties in the values make large tight
      regions, which per-row searches walk again and again: 9.8 s against 0.24 s), then one
      per row. On a 1000x1000 grid with a quarter of the diagonals zero: 0.18 to 0.24 s; with
      two thirds zero, 12 to 20 s.
    - Our LU on a grid whose even rows have zero diagonals: 1.2e-12 in one GMRES iteration,
      against 2.5e-8 in three with raised pivots alone.

    The alternatives were the matching inside our LU only, a permutation of the whole system
    at the Krylov level (which breaks symmetry, fields, hierarchies, and the layout, and needs
    a parallel matching), and the matching kept on the matrix to share between solvers, which
    saves little: reuse across setups is the gain. Gauss-Seidel smoothers do not take
    matchings, since they serve symmetric problems. A transpose's matching is in principle the
    inverse permutation of the matrix's, with the scalings swapped, but oxpetsc's adjoints
    solve with explicit transposes (no `PCApplyTranspose`), so each gets its own.

35. **Decided: LU and Cholesky on the host by supernodal factorizations of our own**
    (2026-12-24), `-pc_factor_mat_solver_type oxpetsc` (`supernodal.rs`), the default; faer's
    LU with row pivots and COLAMD, and faer's Cholesky, stay as `faer`. It shares the GPU LU's analysis (decision 32): nested
    dissection, faer's symbolic factorization of `A + A^T`, and static pivots raised to
    `sqrt(eps)` times the largest entry, with matchings (decision 33) for weak diagonals.
    - Each supernode holds an `L` and a `U^T` panel of the same pattern. The factorization is
      left-looking: each descendant's update is a product (faer's `matmul` when large,
      loops when small) scattered into the panels, then a blocked LU of the diagonal block and
      two triangular solves for the rows below. Transposed solves swap the panels' roles.
    - Cholesky keeps one panel, `A = L L^H`: the same left-looking updates on the lower
      triangle, a blocked `L L^H` of the diagonal block, and one triangular solve below it.
      A pivot that is not positive is a `ZeroPivot` error. Transposed solves conjugate, since
      `A^T = conj(A)`.
    - A symmetric matrix (exactly equal to its transpose, checked at every setup) factors as
      `A = L D L^T` with static pivots: one panel with D on its diagonal, the Cholesky updates
      scaled by D and no square roots or conjugation, so it also covers indefinite and
      complex-symmetric matrices. The values may change under a pattern: a matrix that stops
      being symmetric is analyzed again as LU. Setup takes 0.33 and 0.15 of C's time at 300x300
      and 1000x1000 (0.44 and 0.21 as LU). Solves read the factor twice, as LU's two panels do,
      so they take the same time. A symmetry attribute was not added: a wrong one would give
      wrong answers, and the check costs one pass over the entries.
    - Solves sweep columns forward and rows back; the back sweep's dot products keep eight
      partial sums, which vectorize (solves 0.83 of the time with one sum, at 1000x1000).
    - Supernodes of up to 4 columns solve without the gather buffer, updating the rows below
      in place (solves 0.95 of the time at 300x300, 0.95 at 1000x1000); 8 is the same, 16 slower.
    - Supernodes are not relaxed: merging them with explicit zeros sped the factorization by
      3 percent and slowed solves by 16 percent (ex2, 1000x1000). The GPU keeps faer's
      relaxation. For faer's Cholesky, relaxation made no difference to the solves.
    - On ex2 against `arch-leapfrog-double-opt`, one process: LU setup 0.33 of C's time at
      300x300 and 0.15 at 1000x1000 (as `L D L^T`; faer's LU 0.84 and 0.52), solves 1.02 and 0.75 (faer's
      1.7 to 1.8). Error norms are C's size: 2.8e-11 and 4.3e-10 against 3.5e-11
      and 3.4e-10. Cholesky setup 0.25 and 0.12 (faer's 0.28 and 0.14), solves 1.02 and 0.74
      (faer's 0.96 and 0.94).

    The alternatives were faer's LU in a symmetric order, which pivots across the order and
    filled more (decision 26), and a multifrontal factorization, whose frontal matrices cost
    copies that panels updated in place avoid. Small grids still pay per-supernode overhead in
    the solves: at 300x300, faer's relaxed Cholesky solves in 0.95 of our time, and relaxing
    ours helps there but slows 1000x1000 by 18 percent.

36. **Decided: a callback without GPU code runs on the host; debug builds say so** (2026-12-28).
    One rule for every component: when the program has a device and a user's callback (a SNES
    residual or Jacobian, a cost, or a model's Dirichlet values in a cost pass) has no GPU code, the library copies
    the state to the host, calls it, and copies the result back. The solver stays on the device.
    - Release builds say nothing. The copies show in `-log_view` as host-device copies per event.
      Debug builds print one line per callback on rank 0 (`oxpetsc_core::note_host_fallback`),
      so a fallback you did not mean to make is easy to find. The two builds compute the same
      result; only the message differs. There is no run-time option and no error mode: an error would
      make a program work in release and fail in debug.
    - Tried and works: `GridResidual` and `FeResidual` with no GPU code under `-device cuda`
      (snes-bratu-3d as it is; fe-poisson with its kernel load removed; 1 and 2 processes). The
      residual, and the AD Jacobian on the host, run on host copies; the matrix and the
      Krylov solver stay on the device. The iteration counts equal the host's, norms agree to
      about 8 digits.
    - Also works: grid TS models with no GPU code (`GridOde`, ts-grayscott with its kernel load
      removed: forward and adjoint, Crank-Nicolson and RK, 1 and 2 processes; the output is
      identical to the host's) and FE models (fe-heat, backward Euler).
      `GridOde` finds out once, at construction, that the model has no GPU code and then takes
      its host branches, with the stage's `z` copied to the host. `AdProduct` keeps its dual
      values on a host grid. The FE adjoint, tangents, Hessian products, and cost passes with
      no GPU code run too (gpu-fe-ts-check with its kernel loads removed: 8 runs on 1 and 2
      processes, a debug build notes each model and cost).
    - An error stays for what cannot run: a vector not in CUDA memory, a precondition that is
      not set up for the device, or a precision the kernels do not take. These are `Unsupported` or `ArgWrong`.
    - The alternatives were `-device_fallback host|warn|error`, which every component would
      read (the test could then ask for `error`), and a counter for tests. A test no longer
      proves that a registered cost stays on the device; `-log_view` shows its copies.
    - New fallbacks go through `note_host_fallback`, and nothing else adds an option, a warning,
      or a public function for GPU behavior without an entry here.

34. **Decided: FE assembly in CUDA memory, by atomic adds** (2026-12-23). With `-device
    cuda`, `FeResidual` evaluates the residual, the AD product, and the AD Jacobian on the
    device from the model compiled to PTX, as grids do (decision 20).
    - `FeModel`, `QuadPoint`, `FacetPoint`, and `Integrands` move to `oxpetsc-kernel` (no_std)
      and are re-exported from oxpetsc-fe; so is the per-cell core (geometry, interpolation,
      projection). `oxpetsc_build::fe_models(file, &[(name, C, D)])` compiles a model file;
      `dirichlet` stays on the host, called once at setup.
    - The space's tables (cell nodes, slots, geometry, tabulations, facets) go to the device
      once. One launch takes the cells in mesh order (RCM, decision 25) and adds atomically
      into the owned slots and the matrix values. A group of 1 to 32 threads takes a cell, a
      thread a quadrature point for the integrands and a row for the element matrix, which it
      sums in registers and merges into the CSR row through the cell's columns sorted in
      shared memory. Groups take a lane per value or point, rounded up to a power of two
      (4 for P1 tetrahedra, 8 for Q1 hexahedra, 16 for P2 tetrahedra, 32 for Q2 hexahedra),
      and no more blocks run than fit at once. The pattern is built on the host from the
      node graph and uploaded once.
    - Atomic sums vary in the last place from run to run. `-fe_device_assembly colors` repeats
      them: cells sorted by greedy colors (no two of a color share a node), a launch per
      color, each with the narrowest groups that fill the device. On ex12 (CG with Jacobi,
      one process), atomics take 0.21 to 0.74 of the colors' time for the Jacobian and 0.15 to
      0.62 for the residual; on a Q2 hexahedral mesh the Jacobian takes 2.7 ms against 12.8.
      Iterations do not change.
    - The Rust loops and the NVRTC kernels that call them are merged into one PTX module and
      compiled as a whole program, so ptxas inlines the loops. Linked separately (`cuLink`
      or nvJitLink compile each input on its own), each call saved 800 bytes of registers to
      local memory per thread: the P1 residual used 255 registers and took 4.3 ms on ex12's
      cube, and now uses 158 to 196 and takes 1.4 ms with colors (0.9 ms with atomics).
    - SNES first (ex12, ex17); then TS (ex45), whose models need `FeOde` on the device; then
      mixed spaces and field split (ex62).
    - As built for ex12 (2026-12-23): host and GPU take the same iterations on the test
      meshes (P1 and P2, all cell types, 1, 2, and 4 processes). On a Q2 hexahedral mesh
      (232k rows, 15M nonzeros, CG with Jacobi, one process) against C's CUDA build:
      SNESSolve 0.20 s against 3.67 s, the Jacobian 0.027 s, two residuals 0.018 s, KSPSolve
      0.12 s against 0.16 s. The Jacobian kernel takes 34 ms (57 before contraction and the
      merged rows); a register cap (96 to 168) did not help.
    - ex17, ex45, and ex62 followed: `FeOde` on the device, mixed spaces, and field split in
      CUDA memory (index sets, submatrices refilled in place, `Sum` for `selfp`). Element
      matrices larger than shared memory (Stokes on Q2 hexahedra) keep their rows in global
      memory.
    - Smoothed aggregation on Q2 elasticity (hexahedra, 757k rows) took 13.4 s to set up on
      the device, mostly cuSPARSE's SpGEMM. Its pattern is now our own: a row's columns hash
      into a 1024-slot shared table (a warp per row), an 8192-slot one (a block per row), or
      a global slab, each a count pass and a fill pass, then a warp sort per row. Values come
      from the product kernel, a block per row with atomic adds when A has 64 or more
      entries a row. The strength graph merges sorted runs instead of sorting pairs (0.85 to
      0.10 s), and `concat` builds patterns only. Setup takes 2.2 s, the whole solve 2.7 s.
    - Results on one RTX 3090 against C's CUDA build (`bench.py`, `GPU=1`, atomic adds): ex12
      totals 0.06 to 0.21 of C's time, SNESSolve 0.01 to 0.13, KSPSolve 0.35 to 0.80; ex17
      totals 0.05 to 0.17, SNESSolve 0.03 to 0.08, KSPSolve 0.72 to 0.87 (GAMG runs out of
      memory on the cube P2, Q2 quadrilateral, and Q2 hexahedral meshes, where ours takes 0.6
      to 2.7 s); ex45 totals 0.01 to 0.16, KSPSolve 0.65 to 0.80 in 2-D and 0.81 to 1.13 in
      3-D (1.08 to 2.28 before the merged module and atomics; the cube P2's 10 solves take
      0.06 s each; its 1.16 in a later run is accounting: the first wait in each solve absorbs
      the AD Jacobian kernel queued before it, 32 ms, which C assembles on the host outside
      KSPSolve; with `-log_view_gpu_time` on both, KSPSolve takes 0.69 of C's time, and nsys
      shows 199 microseconds per CG iteration, 149 of them in kernels); ex62 totals 0.16 to 0.39, SNESSolve 0.16 to 0.43, KSPSolve 0.63 to 0.97
      (0.80 to 1.21 before lane groups in products, below).

    The alternatives were assembly on the host with copies of the vector and the matrix, which
    C's CUDA build does (DMPlex assembles on the host), and atomic adds, which are faster per
    launch but change the order of the sums from run to run.

37. **Decided: more Krylov methods and two simple preconditioners, as PETSc's, with the GPU
    behavior of their parts** (2026-12-31). BiCGStab (`bcgs`), MINRES (`minres`), and
    Richardson (`richardson`, `-ksp_richardson_scale`), `-pc_type sor`, and `-pc_type icc`. The
    choice was by use, not by PETSc's list: PETSc has many more methods that few programs call.
    - The Krylov methods use only vector operations, products, and reductions, so they run
      in CUDA memory with no code of their own. Richardson tests the preconditioned norm, as PETSc's
      default. MINRES is Paige and Saunders'; PETSc's is MINRES-QLP, and the two agree on
      nonsingular systems (ex2, 1, 2, and 4 processes).
    - BiCGStab amplifies last-place differences: against C on a 100x50 grid, the residual norms
      agree to 12 digits at iteration 20 and to 3 digits at iteration 60, so iteration counts
      to convergence differ by up to 3 with point or no preconditioning. The compares stop
      those runs at 20 iterations; with ILU(0) and LU blocks they converge in the same number.
    - `-pc_type sor` is PETSc's default `PCSOR`: local symmetric sweeps on each process's
      diagonal block, relaxation 1, with the off-process values updated between sweeps
      (`-pc_sor_its`). `omega` and one-direction sweeps are left out. In CUDA memory the sweeps are
      multicolor (decision 31), so iteration counts differ from the host's (ex2 400x400, CG: 262
      on the host, 332 on the device, 1 process).
    - `-pc_type icc` is IC(0). For a symmetric matrix IC(0) is ILU(0) in another form, so it
      runs `Ilu0` (and its GPU kernels) and checks what makes it a Cholesky factorization: on the
      host, a symmetric matrix and positive pivots (an error otherwise; PETSc shifts the diagonal
      instead). The checks are skipped in CUDA memory. Like `ilu`, it needs one process or
      `bjacobi` and `asm` around it.
    - Left out: Chebyshev as a solver, which multigrid has as a smoother.
    - `-snes_type newtontr` (`SnesType`): Newton's method with a trust region, our own design
      rather than PETSc's `SNESNEWTONTR`. The linear solve gives the Newton step `y`, cut to
      the radius; the ratio of the actual reduction of `|F|^2 / 2` to the Gauss-Newton model's
      `s F . J y - s^2 |J y|^2 / 2` accepts the step (above 0.001), shrinks the radius to a
      quarter (below 0.25), or doubles it when a cut step gets above 0.75. The radius starts at
      the length of the first Newton step, so it has no units and the first step is the full one
      (PETSc's 0.2 is an absolute length); `-snes_tr_delta0` overrides it. The one option left
      is that one: PETSc's eta, t, and radius limits are constants here, and the solve fails
      with `DIVERGED_TR_DELTA` below 1e-12 of the first radius. One Jacobian product per
      Jacobian, no transpose, so it runs with matrix-free products and on the device. Also
      unlike PETSc, the radius does not stop the Krylov iteration, and grows whenever a good
      step was cut (PETSc grows only if the Krylov solver stopped on the boundary). Evidence,
      ex19 17x17 (debug build, iterations): line search 4, 11, 3 and trust region 4, 9, 3 on
      three lid and Grashof settings; C's `newtontr` stops with `DIVERGED_TR_DELTA` after 5 to
      13 steps on the same cases with GMRES, and with LU crawls (50 steps from 70.2 to 68.8).
      With growth off and LU its first 4 function norms agree with C's to 9 digits. Left out:
      A step below `-snes_stol` times `|x|` with `|F|` not converged is a stall at a minimum of
      `|F|`, and reports `DIVERGED_TR_DELTA` (ex19 at Grashof 1e6, lid 1000, LU: stalls at
      2.8e4 after 55 steps; with the line search, C and ours fail there too, so nothing is
      lost). Left out: Cauchy and dogleg fallbacks (they need `J^T F`), objective functions, the quasi-Newton
      model.

38. **Decided: `-pc_type ilut`, an incomplete LU with thresholds, our own** (2027-01-01).
    Saad's ILUT: each row is eliminated with the rows of `U` above it, entries below `tol` times
    the row's 2-norm are dropped as they appear, and after the elimination the `fill` largest
    entries of each of `L` and `U` stay. Two options, `-pc_ilut_tol` (default 1e-3) and
    `-pc_ilut_fill` (default 10); with `tol = 0` and `fill` at least the row length it is the
    exact LU (a test). C PETSc documents `-pc_factor_drop_tolerance dt,dtcol,maxrowcount`, but on ex2 (GMRES,
    200x200, 1 process, PETSc's optimized build) it changed nothing: 342 iterations, the same as
    ILU(0), with `1e-3,1,10` and `1e-4,1,20`. So the compares do not run ILUT; evidence is its
    own: tests for exactness, for the cap, and for monotone
    improvement with tol and fill, and solves. ex2, GMRES, 200x200, 1 process, one run: ILU(0)
    342 iterations and KSPSolve 0.181 s; ILUT with the defaults 44 iterations and 0.046 s
    (setup 17.9 ms against 3.4 ms); `-pc_ilut_fill 20 -pc_ilut_tol 1e-4` 20 iterations and
    0.034 s (setup 55.6 ms). On 300x300 with 2 and 4 processes, block Jacobi takes 760 and 743
    iterations with ILU(0) blocks and 139 and 146 with ILUT blocks; additive Schwarz with ILUT
    blocks 95 and 102.
    - The pattern depends on the values, so every setup analyzes and factors again; ILU(0)'s
      analysis is kept across setups, ILUT's cannot be. A zero pivot is an error, as in ILU(0)
      (no shift); `-pc_matching auto` applies to it as to ILU(0), since it is not scale
      invariant.
    - Host memory only: with `-device cuda` the preconditioner reports `Unsupported`. The
      solves are sequential triangular solves with no level structure, and the factors are
      built row by row; a device version needs a design of its own (section 15 first).
    - Left out: ILU(k) by levels of fill, which is ILU(0) on a matrix padded with the fill
      pattern and has value-independent analysis, and pivoting.

39. **Decided: composite and shell preconditioners** (2027-01-01).
    - `-pc_type composite` with `-pc_composite_pcs a,b,...` (none, jacobi, sor, icc, ilu, ilut,
      lu, cholesky) and `-pc_composite_type additive|multiplicative|symmetric_multiplicative`
      (default multiplicative). Additive sums the parts' actions; the multiplicative kinds
      apply the first part, then each later part to the residual `x - A y`, and the symmetric
      kind adds the reverse sweep. The parts take their options as usual (`-pc_ilut_tol`,
      `-pc_sor_its`).
    - `Composite` takes any `Pc`, and `Shell` wraps closures (`with_state`: setup builds state, apply reads it)
      as a `Pc`, so users combine their own preconditioners in code, not only by option.
    - Measured on ex2 (GMRES, 200x200, one process): ILUT alone 44 iterations, Jacobi plus ILUT
      multiplicative 44, additive 83; on 4 processes ILUT then SOR 58.
    - Host only, no `-pc_precision single`; a GPU part is `Unsupported` (decision 36).

40. **Decided: ILU(k) by levels of fill, as ILU(0) on a padded pattern** (2027-01-01).
    - `-pc_type ilu -pc_factor_levels k` (PETSc's option name; `-sub_pc_factor_levels` in block
      Jacobi and Schwarz blocks; default 0). `Iluk` finds the pattern of entries with level at
      most `k` once per `Csr::pattern_id`, pads the matrix with explicit zeros on it, and
      factors the padded matrix with `Ilu0`. Later setups copy values only.
    - So ILU(k) gets ILU(0)'s grouped rows, analysis reuse, and level-scheduled device kernels
      with no new GPU code; with `-device cuda` the padded block is built on the host and
      factored and applied on the device.
    - Measured on ex2 (GMRES, 200x200, one process): 342, 129, 95, and 44 iterations for
      `k` = 0, 1, 2, 4, with the same counts on the GPU. At 600x600: 2456 iterations and 14.5 s
      at `k` = 0, 586 and 4.1 s at `k` = 2 on the host; 4.9 s and 2.2 s on the GPU (one run
      each).
    - Not done: a device-side symbolic phase; the padded pattern is built on the host.

## 15. GPUs

NVIDIA GPUs come first, through CUDA. The design keeps the parts of PETSc and other libraries
that fit a solver's workload and avoids the parts that GPU support retrofitted onto a host API.
A solver runs vectors of fixed size through the same loop many times, across MPI ranks, and its
results must be reproducible. Designs made for changing shapes and many small operations, such
as PyTorch's, solve a different problem.

**Data has a single home.** Each vector and matrix lives in one memory space, the device of the
`Comm` it is created on (decision 8). There is no host mirror and no offload mask.

- PETSc keeps a host copy because `VecGetArray` must work on every vector. The mirror makes every
  operation check a coherence state, and copies happen that nobody asked for. Its one benefit,
  caching repeated host reads, rarely matters in a solver.
- Kernels run where the data lives. Mixing memory spaces in one operation is an error, not a
  silent copy. The memory space is part of the `Layout`, so the existing layout checks catch it.
- Crossing memory spaces is explicit: `copy_to_host`, `copy_from_host`, or a scoped
  `host_view()` or `host_view_mut()` that copies in when created and, if writable, back when
  dropped. Views are logged as transfers. `as_slice()` on a device vector is an error.
- Small solver state, such as the GMRES Hessenberg matrix and reduction results, stays on the
  host on purpose. Matrices are staged, not mirrored: assembled, uploaded, and the host copy
  dropped, unless a host preconditioner such as ILU or an external package needs it.
- On hardware with coherent shared memory, such as Grace Hopper, the device home can be managed
  memory and host views skip the copy, with no change to the API.

**The execution context is explicit.** A device and a CUDA stream travel with the objects inside
their `Comm`. There is no global current device or stream, and precision is chosen per object
(`-pc_precision single`), not by an ambient mode. PyTorch's thread-local current stream and
automatic precision make code behave differently depending on where it runs.

**Synchronization is visible.** Reductions return a pending value that the caller reads with a
visible call. No other operation waits for the device. A missing device kernel is an error, not
a silent fallback to the host. Hidden synchronizations in PyTorch (`.item()`, printing) and
hidden copies in PETSc are the same mistake in two forms.

**Solver iterations stay on the device.**

- Krylov methods use fused vector operations and pending reductions, so an iteration makes no
  host decision until its convergence test. Fewer reductions also mean fewer MPI all-reduces on
  the CPU.
- Device reductions across ranks use NCCL, whose collectives are queued on the stream like
  kernels. MPI is not stream-aware and forces a synchronization before each call. MPI stays for
  setup, host data, and the star forest, which passes device buffers to GPU-aware MPI.
- Several ranks may share a GPU, which helps when assembly, setup, or host preconditioners need
  more CPU cores than there are GPUs. NCCL refuses two ranks on one GPU, so then reductions use
  MPI on the host scalars, which the convergence test reads anyway; only stream queuing is lost.
  The ranks' kernels run concurrently only under NVIDIA's MPS, which the operator starts.
- With fixed buffers and no host decisions, one iteration is captured as a CUDA Graph and
  replayed, which removes launch overhead for small and medium problems. Solver workloads meet
  the graph's requirement of fixed shapes and addresses, which most of PyTorch's do not.

**Memory is allocated at setup.** Solvers already preallocate their work vectors. Temporaries come
from a small pool keyed by layout. A general caching allocator, as in PyTorch, is not needed,
because sizes do not change after setup. Buffers are freed in stream order (`cudaFreeAsync`),
and Rust lifetimes tie each buffer to the pending work of its stream, so memory is never reused
while a kernel reads it. PyTorch leaves that to the user (`record_stream`).

**Results are deterministic by default.** Reductions use a fixed order, and cuBLAS and cuSPARSE
algorithms are chosen among those documented as deterministic, which is checked per routine.
The comparisons with C PETSc need iteration counts that do not change from run to run. Faster
nondeterministic kernels are an option, and an operation without a deterministic version fails
instead of varying silently.

**User residuals are pointwise.** A residual is a function of one grid point and its stencil
neighbors, generic over `Scalar`. The library runs it as a CPU loop or as one GPU thread per
point. A function that loops over a region, as in M2, cannot run on a GPU without copying
vectors to the host at every evaluation, as `FormFunction` does in PETSc's CUDA runs.

- The Jacobian comes per point, by AD against the point's stencil, with no global coloring, and
  goes into known positions of the matrix.
- `Dual<T, 1>` on the pointwise residual gives the exact Jacobian-vector product, a matrix-free
  operator without a differencing step. It suits GPUs, as matrix-free operators do in MFEM and
  libCEED. It needs preconditioners that suit GPUs: Jacobi from an AD diagonal, Chebyshev,
  geometric multigrid on `Da`, and AMG through hypre or AmgX. ILU is slow on GPUs.

**Kernels.** Library kernels are CUDA C compiled at run time with NVRTC, through the `cudarc` crate.
Vector and matrix kernels sum in fixed orders, so they repeat exactly, and contract multiplies
and adds, so results differ from the CPU's in rounding (2026-12-22: speed comes before matching
the CPU's bits); cuBLAS and cuSPARSE can be added where they are faster. `cudarc` loads CUDA
at run time, so builds and `make check` need no CUDA, and the `cuda` feature costs nothing when off.
User pointwise kernels are the same generic Rust as on the CPU, compiled to PTX by stable Rust
(decision 7), so double precision and `Dual` work on the device without a second copy of the
residual.

**Debugging and testing.**

- A "separate memory" backend runs on the CPU but keeps device buffers apart from host memory and
  counts transfers. `make check` tests the single-home rules and copy counts without a GPU.
- `-device_sync_debug` synchronizes after every kernel, so an asynchronous error reports the
  operation that caused it. Errors name the event that failed.
- Log events are emitted as NVTX ranges, so Nsight shows them. `-log_view` reports GPU time from
  CUDA events and host-device copy counts and sizes, as PETSc does.
- Device buffers can later be exchanged without copies through DLPack, so a residual written in
  PyTorch or JAX could drive oxpetsc solvers.

**Order of work.**

1. CPU only, checked by `make compare`: memory space in `Layout`, allocation through a pool
   interface, no `as_slice()` in library code, fused vector operations and pending reductions in
   CG and GMRES, the separate-memory backend, and the pointwise residual API with ex19, ex14, and
   ex78 moved to it. The Rust kernel spike runs alongside.
2. CUDA backend: the device on `Comm` (decision 8), replacing `-vec_type` and
   `DaBuilder::mem_space`, then vectors, matrix products, star forest packing, NCCL
   reductions, Jacobi. ex2 with `-device cuda` matches C PETSc's CUDA build (`-vec_type cuda
   -mat_type aijcusparse`) and is timed against it.
3. Residuals, AD Jacobians, and the AD Jacobian-vector product on the device, assembly on the
   device, CUDA Graphs, and GPU preconditioners. Done, with fused smoother steps in place of
   CUDA Graphs (2026-12-17).

**Progress in G1.**

- `Reductions` combines dot products and norms into one all-reduce, as PETSc's `VecNormBegin()`
  and `VecDotEnd()` do. CG uses it for `||z||` and `z . r`: 2 all-reduces per iteration instead
  of 3, with the same results to the last printed digit. GMRES keeps 2, since merging its norm
  into the orthogonalization would change the rounding. Fused updates wait for the CUDA kernels,
  where they save launches.
- The memory space is part of `Layout`, chosen in G1 with `-vec_type (host|separate)` or
  `DaBuilder::mem_space` and since G2 by the `Comm`. Host code uses `as_slice()` only on host
  vectors, and `host_view()`, `host_view_mut()`, `copy_to_host()`, and `copy_from_host()` elsewhere, each logged as
  `VecCopyToHost` or `VecCopyFromHost`. Kernels use `Vector::cpu()`. In separate memory, ex2,
  ex19, ex14, and ex78 print the same output as in host memory. ex2 and ex78 make no copies, and
  ex19 and ex14 copy only their initial guess. `dm-check` runs every Jacobian in both spaces.
- The separate space still runs CPU kernels, including the user residual and ILU, so it checks
  the boundary between host code and data, not which kernels a GPU needs. The CUDA backend (G2)
  closes that gap.
- Each `Layout` has a pool of temporaries keyed by element type and length. `Layout::buffer`
  returns a `Buffer` in the layout's memory space that goes back to the pool when dropped. The
  matrix product's ghost values, the ghost update of `Da::global_to_local`, and the
  finite-difference coloring's scale factors use it. Objects that know their sizes, such as the
  single-precision preconditioner, allocate at setup. The star forest's message buffers and the
  small host vectors of `Reductions` still allocate per call. G2 replaces them with device pack
  buffers.
- Residuals are pointwise. `PointFunction` returns `f` at one point from a `Patch`, the values at
  the point and its stencil neighbors, which panics on reads outside the stencil or the grid.
  `Da::eval_points` runs it over the owned points on the CPU. ex19, ex14, ex78, and `dm-check` use
  it, and the region-based `LocalFunction` is gone. On ex19 at 257x257 an evaluation takes 65
  instructions per point against 58 for the region loop, from the reach and offset checks.
- `AdJacobian` differentiates each point against its stencil and adds the derivatives at
  positions found once per matrix, with no coloring. Offsets that wrap onto one point of a short
  periodic grid add up. On ex19 it takes 6 percent fewer instructions than the colored version.
- `AdProduct` gives exact Jacobian-vector products with `Dual<T, 1>`, packing `x` and the
  direction into one ghost update, and `-snes_jacobian ad_product` makes Newton's method use them. ex19
  with `-snes_jacobian ad_product` matches C's `-snes_mf` runs in Newton, linear, and line search steps
  in 18 configurations, with norms differing by the finite-difference error.
- Timing after G1 (`scripts/bench.py`). ex2: the solve takes 0.93 to 1.04 of the C time and the
  total 0.94 to 1.03. ex19: the total takes 0.79 to 0.99, the AD Jacobian 0.33 to 0.48 of C's
  finite-difference Jacobian, and the function evaluation 1.4 to 1.8 times C's.
- Before loops were aligned, CG in ex2 was 4 to 7 percent slower than in M2 on 1 process, with
  the same instruction count. Unrelated changes had moved the matrix product's inner loop across
  a fetch boundary, out of the loop stream detector. `.cargo/config.toml` now aligns loops to 64
  bytes, the fetch granule of current x86-64 and AArch64 cores, which restores the M2 times.
  PETSc has no such setting (`--with-memalign` aligns data) and relies on GCC's defaults.
- Kernel spike, outside the repository, on the RTX 3090 (double precision at 1/64 of the single
  rate):
  - Stable Rust compiles generic `Scalar` code, `Dual` included, to PTX with the
    `nvptx64-nvidia-cuda` target and the `llvm-bitcode-linker` component.
  - Kernel entry points need the unstable `ptx-kernel` ABI. A few lines of CUDA C compiled by
    NVRTC provide the entry and libdevice math such as `exp`, and the driver's JIT linker joins
    the two.
  - The 2-D Bratu residual gives the same bits as the CPU and as the same arithmetic in CUDA C.
    Its product with `Dual<f64, 1>` agrees to roundoff (1e-22).
  - On 4097x4097 points, a loop over points in Rust takes 1.58 ms against 1.43 ms in CUDA C,
    once loop-invariant coefficients are precomputed as oxpetsc residuals do. With one call from
    CUDA C per point, the call between modules makes Rust 1.2 times slower.
  - CubeCL needs kernels in its own dialect and Rust-CUDA needs nightly Rust and LLVM 7, so
    neither was tried.
  - Adopted as decision 7. It needs `Scalar` and `Dual` in a `no_std` crate and a build step
    for the PTX.

**Progress in G2.** G2 is done; NCCL reductions wait for a machine with several GPUs, since
this one has one. GPU-aware MPI came in G3.

- The device belongs to the `Comm` (decision 8). `Device` in `oxpetsc-core` holds the memory
  space and, for CUDA, the context. `Env` reads `-device (host|separate|cuda)` for the world and
  self communicators, `Comm::with_device` gives another, and `dup` and `split` keep it. `Layout`
  takes its space from its `Comm`, and `Comm::is_same` compares devices, so layout checks catch
  mixed spaces as before. `-vec_type`, `DaBuilder::mem_space`, and `Layout::in_space` are gone.
  With `-device separate`, the examples print the same output and make the same copies as before.
- With the `cuda` feature, `-device cuda` gives the ranks of each host its GPUs round-robin by
  rank on the host, and `Device::gpu_ranks` counts the ranks that share a GPU, by its UUID. Hosts
  are grouped by processor name (`Comm::split_node`): MPICH 5.0.0 with `ch4:ucx` here answers
  `MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)` with one rank per group, even though its launcher
  knows the local ranks. Rank 0 warns when ranks share a GPU and no MPS daemon is found.
- `Cuda` holds the context and one stream, so stream order alone orders kernels, copies, and
  frees, and cudarc's per-buffer event tracking is off. Kernels are CUDA C compiled with NVRTC on
  first use and cached per device. A missing driver or NVRTC library is a `Device` error, not a panic.
- Vectors in CUDA memory run every `Vector` operation and `Reductions` on the device. Entries
  are raw bytes, since cudarc has no device representation of `Complex`. Elementwise kernels
  were compiled without contracting multiplies and adds, to give the CPU's bits; since
  2026-12-22 they contract (`--fmad=true`), which saves 1 percent on ex2's CG and 3 to 5
  percent on ex19 and ex29. Pointwise functions in Rust contract too (since 2026-12-23). Reductions sum over a grid that depends only on the length, so
  they repeat exactly on any GPU, unlike cuBLAS, whose order depends on the number of SMs.
  Device allocation failure panics, as host allocation aborts; launch errors are recorded and
  returned by the next operation that returns a `Result`. `make check-cuda` runs the GPU tests.
- Matrix products use cuSPARSE with `CUSPARSE_SPMV_CSR_ALG2`, which NVIDIA documents as
  bit-wise repeatable; PETSc's default, `ALG1`, is up to 1.2 times faster but not documented so.
  `-device_mat_mult cpu_order` (`MatMultKernel` on the `Device`) uses instead a kernel with one
  thread per row, summing in column order as the CPU loop does (the CPU's bits until kernels
  contracted multiply-adds). Blocks under 2^20
  entries always use that kernel (G3): one launch against cuSPARSE's two or three, which makes
  ex29's W-cycles 0.72 of the time. Rows of 8 entries or more on average take a group of
  lanes each (a power of two up to 32, about a quarter of the mean), in products and in the
  Jacobi step, at any size: ex19's multigrid solve at 769x769 takes 0.236 s against 0.277 with
  cuSPARSE, ex17's Jacobi solves 0.77 to 0.90 of the time. Smoothed aggregation's restriction
  on ex62 (897 rows of about 2,200 entries) took 197 us a product with a thread a row and 21
  with groups. The dense coarse inverse takes 4 rows a block, its threads over the columns. The row partition of `ALG2` is made once per block
  (`cusparseSpMV_preprocess`), not at each product. cudarc has only raw
  cuSPARSE bindings, so small wrappers own the handle and descriptors. `Cuda` holds one
  cuSPARSE handle on its stream, made on first use and shared by the matrices of the process
  under a lock: the first handle takes 6 ms and each later one 0.8 ms, which clones and casts
  paid before. Processes that share a GPU through MPS each have their own. cuSPARSE loads
  complex scalars with aligned instructions, so `alpha` and `beta` are 16-byte aligned. Device row
  pointers are `LocalIndex`. Assembled matrices keep the host CSR arrays as the reference
  copy; matrices built on the device (G3) have only the device copy until something reads the
  host blocks, which downloads them once. The device copy is made at the first product, shared
  by clones since G3 (states are unique in the process), and its values are copied again when
  the matrix state changes (`MatCopyToDevice` in `-log_view`), so assembly, `blocks_mut`,
  `scale`, `shift`, and `set_diagonal` need no device code.
- The star forest packs roots on the device, sends them through host memory (or from device
  buffers with GPU-aware MPI, G3), and unpacks on the device (`Sf::bcast_device_begin`). Leaves
  in owner order, as matrix ghosts are, are copied in without a kernel, and a process without
  sends skips the copy to the host.
- Jacobi and the identity apply in CUDA memory through `LocalPc::setup_vectors` and
  `apply_vectors`. `-pc_precision single` runs on the device too (a single-precision copy of the
  operator and vectors); the examples take `-scalar f32|f64`, and pointwise and finite element
  kernels exist for both scalars (symbol suffix `_f32`; element tables stay in f64).
  `scripts/compare-single.py` runs ex29, ex19, ex12, ex17, ex45, and ex62 in f32 and in mixed
  mode against our own f64 GPU run, leaving out precision-sensitive configurations (`-rho`,
  Jacobi at large `-grashof`). `-pc_precision single` applies to local preconditioners (Jacobi,
  ILU, LU, Cholesky, block Jacobi, Schwarz); multigrid, smoothed aggregation, field split, and
  BoomerAMG refuse it and run in the solve's precision (`-scalar f32`). BoomerAMG in
  f32 needs a hypre built for mixed precision (`-DHYPRE_ENABLE_MIXED_PRECISION=ON`, which adds
  `_flt` and `_dbl` variants of every function; `build.rs` sets `hypre_mp` from its
  `HYPRE_config.h`); with a double-only hypre it returns `Unsupported` in f32. The binding
  holds one function table per precision (`Api<R>` in `boomeramg/ffi.rs`), and hypre runs in
  the solve's precision on the host and the GPU, so the f32 vectors need no copy. ex2 matches
  its own f64 GPU run in 54 f32 BoomerAMG configurations (`ONLY=boomeramg` with
  `HYPRE_DIR=... scripts/compare-single.sh`).
  Timing on the RTX 3090 (ex2, 1000 x 1000, one process, KSPSolve, best of 3), single against
  double precision, which the card runs at 1/64 of its single rate, so these solves are bound by
  memory: CG with Jacobi 0.36 s against 0.61 s (0.60, 1716 and 1715 iterations); CG with
  BoomerAMG 0.0175 s against 0.0279 s (0.63, 12 iterations each); GMRES with block Jacobi and
  ILU(0) in single precision inside the double solve 20.3 s against 24.7 s (0.82, 6700
  iterations each). Full single precision with ILU stagnates on this matrix (3600 iterations, error
  2.6), so only the mixed run counts there. The errors of f32 runs are single precision's
  (3e-3), not the f64 solve's.
- `oxpetsc_vec::cuda` (`oxpetsc::cuda`) gives other crates `DeviceArray`, `launch`, and the CUDA C
  header with the complex type, which the matrix kernels use.
- ex2 with CG, GMRES, or FGMRES and Jacobi or no preconditioner runs with `-device cuda` on 1 to
  4 processes with the iteration counts and error norms of host runs. Residual norms agree to
  2e-12, since only reductions sum in another order. `gpu-check` (`make check-cuda`) checks
  broadcasts, products, and CG on 1 to 4 processes. On the RTX 3090 here, 200 CG iterations with
  Jacobi on a 1000x1000 grid take 0.074 s, against 1.21 s on one CPU core.
- `-log_view` counts copies between host and device per event and, with `-log_view_gpu_time`,
  times each kernel with CUDA events, as PETSc does. Without it, GPU columns show `n/a`, since
  kernels run asynchronously and event times hold work queued earlier.
- NVRTC took 0.7 s per run for the vector and matrix kernels, so compiled PTX is kept on disk
  (`OXPETSC_CACHE_DIR`, default `~/.cache/oxpetsc`), keyed by a hash of the source, options,
  architecture, and NVRTC version. The driver caches the PTX it compiles to machine code.
- `make compare-cuda` runs ex2 on the GPU beside C PETSc's CUDA build (`-vec_type cuda -mat_type
  aijcusparse`): 108 configurations of CG, GMRES, and FGMRES with Jacobi, block Jacobi with
  Jacobi, or none on 1, 2, and 4 processes match in iterations and error norms.
- CG's norm and `z . r` on the device are one `mdot` of `z` with `[z, r]` (`z . z` is the squared norm): one kernel pair and one wait for the host, where two reductions took two. nsys showed 14 to 16 microseconds of idle GPU after every wait; ex45's cube P2 run's KSPSolve went from 0.591 to 0.558 s over 1670 iterations, 20 microseconds each (it also waits for the 0.32 s of Jacobian kernels queued before it).
- GPU ex2 after CG's single wait (`GPU=1 scripts/bench.py ex2`, 1 process, CONFIGS gmres+jac,
  gmres+none, cg+jacobi, gmres+ilu, 300 iterations): KSPSolve takes 0.73 to 0.89 of C's time with
  Jacobi or no preconditioner (CG 0.73 to 0.84) and 0.23 to 0.50 with ILU(0); whole runs 0.80 to
  0.84 and 0.26 to 0.51 (1.02 to 1.10 in the G2 run; the cause of the change is not measured). The other GPU ratios in the README are from earlier runs and not remeasured here.
- VecMAXPY adds up to 32 vectors in one pass over `y`, in the CPU's groups of four. VecMDot takes eight vectors per pass over `x` and copies all results to
  the host once. Dot kernels are compiled for 1, 2, 4, and 8 vectors, since accumulators and
  shared memory for eight lowered the occupancy of single products by a factor of three.
- Timing on one RTX 3090 (`GPU=1 scripts/bench.py ex2`), 300 iterations on 1000x1000 and
  2000x2000 grids: totals 1.00 to 1.09 of C, KSPSolve 0.82 to 0.89 with CG and 0.90 to 0.94
  with GMRES. With `-log_view_gpu_time` on both, VecMAXPY takes 0.87 to 0.89 of C's time and
  Jacobi and VecNorm less; VecMDot takes 1.07 to 1.15 (one process; reduction grids sized to what the device holds at once (the occupancy of each kernel) fill whole waves, which took dots8 from 95 to 86 microseconds on 1000x1000, 760 to 837 GB/s, and norms 20 percent less). MatMult takes 1.14 to 1.40, of which
  the first product, which starts cuSPARSE and copies the matrix, is most: without it, MatMult
  takes 1.05 of C's time on the 1000x1000 grid. C starts cuSPARSE with the device, outside
  MatMult. The CPU-order kernel took 1.26 to 1.37, since each thread reads its row's values with
  a stride of the row length.
- Timing after G2, at commit 53b88f1, for the README figures (`scripts/readme_figures.py`). ex2:
  the solve takes 0.93 to 1.04 of the C time and the total 0.93 to 1.03. ex19: the total takes
  0.78 to 0.99, the AD Jacobian 0.34 to 0.50 of C's finite-difference Jacobian, and the function
  evaluation 1.36 to 1.69 times C's. On the GPU, KSPSolve takes 0.82 to 0.94 and the total 1.02
  to 1.10.

**Progress in G3** (done 2026-12-17). Multigrid in CUDA memory (decision 19), GPU-aware MPI, and pointwise
residuals with AD Jacobians and products on the device (decision 20), grid matrices
assembled on the device, and fused smoother steps are done. CUDA Graphs are not done: once the
coarse solve stopped waiting on the host, launches were the limit, and fusing the smoother's
kernels halved them on any number of processes (chosen 2026-12-17).

- `Mg` and `-pc_type sa` set up and cycle in CUDA memory. The cycle runs Chebyshev with
  Jacobi or point-block Jacobi (`NodeBlocks::apply_vector`, one thread per row in the host's
  order) and the coarse solve on the device. Gauss-Seidel was refused there until decision 31.
- Matrices built on the device (`CsrMat::from_device_rows`, products, transposes) keep only
  the device copy; `blocks()` downloads the host blocks once on first use.
- First products: B's remote rows are gathered on the device, A's blocks and B's rows are
  joined into one CSR each, our symbolic SpGEMM gives the pattern, rows are split into the
  diagonal and off-diagonal blocks on the device (off-process columns numbered on the host),
  and our values kernel fills them in the host's order. Transposes: the diagonal block by
  csr2csc, the off-diagonal block through the host when it has entries.
- `Da` interpolations are written by a kernel per row. Smoothed aggregation on the device:
  the strength graph from node pairs, MIS aggregation with hashed priorities (states exchanged
  through the graph's star forest), tentative interpolation from per-aggregate Gram matrices,
  and smoothing with Jacobi or node-block scaling. Diagonal inverses and node-block inverses
  are computed there.
- The stream-ordered memory pool keeps freed memory: cuSPARSE's SpGEMM (used until decision
  34) asked for buffers of 1.5 GB at 2049x2049, and with the default release threshold the
  pool returned them at each synchronization, so mapping them again took 40 ms per product.
- Coarse solvers: each process's rows of the coarse inverse, from transposed faer solves and
  applied in one kernel (`DenseRows`, the default up to 4096 rows), cuSOLVER's dense LU
  (`dense-lu`), or the host LU (`lu`, the default above 4096 rows).
- `Product::update` on the device: one warp per row of the product and one lane per entry,
  each lane summing its entry over the row of A in the host's order, with B's rows found by
  binary search and remote rows uploaded sorted by product column. Values agree with the host
  to rounding (`gpu-check`). A 3-D, 3-component resetup takes 0.21 s against 1.10 s on the
  host.
- `CsrMat` clones share the device copy, and states are unique in the process, so the copy
  holds the values of the state it was last made current for. Before, multigrid's copy of the
  operator was uploaded again in the first cycle.
- `-gpu_aware_mpi auto|on|off`: `Comm::gpu_aware` asks MPI through `MPIX_Query_cuda_support`
  (MPICH, Open MPI) on every process. With it, the star forest packs on the device, waits on
  the stream, and passes device buffers to `Comm::exchange_raw`. MPICH 5.0.0 here reports CUDA
  support; on the one GPU, ex2 on 2 processes solves in about the same time either way. A
  process without messages skips the wait on the stream, which every product paid before
  (ex29's W-cycles took 1.23 times as long on one process).
- cuSPARSE's `CSR_ALG2` in CUDA 12.8 drops `y` from `y += A x` when one row of the block has
  entries, which the restriction's off-process blocks on 4 processes have. Such blocks use the
  row kernel; 3000 random blocks then agree with the host.
- `make compare-cuda` also runs ex29 against PCMG on C's CUDA build (`-dm_vec_type cuda
  -dm_mat_type aijcusparse`): 207 configurations (the 252 of the host comparison without
  Gauss-Seidel) on 1, 2, and 4 processes match; with multicolor Gauss-Seidel (decision 31),
  all 252, its 45 by converging in at most one more iteration than C's SOR.
- Timing on one RTX 3090 (`GPU=1 scripts/bench.py ex29`, 1025x1025 and 2049x2049): totals
  0.49 to 0.60 of C's, KSPSolve 0.80 to 0.81 with V-cycles and 0.56 to 0.57 with W-cycles
  (0.52 to 0.54 after the coarse gather on the device, below).
  With `-log_view_gpu_time`, PCSetUp takes 0.39 to 0.54 of C's time (0.29 s against 0.74 s
  at 2049x2049), and KSPSolve 0.74 to 0.77 and 0.66 to 0.67. With the setup on the host,
  PCSetUp took 1.48 to 1.88; before the row kernel on small blocks and the skipped stream
  wait, W-cycles took 1.14 to 1.18.
- ex2 with smoothed aggregation against GAMG on the GPU (`CONFIGS=cg+sa`), 1000x1000 and
  2000x2000: totals 0.32 to 0.45 of GAMG's time, KSPSolve 0.64 to 0.69; with
  `-log_view_gpu_time`, PCSetUp 0.17 to 0.29 (0.39 s against 2.23 s at 2000x2000), with 12 and 16
  iterations against 14 and 17. With the aggregation on the host, PCSetUp took 1.56 to 1.62.
- Pointwise functions on the device (decision 20). `oxpetsc-kernel` builds without the
  standard library for `nvptx64-nvidia-cuda`; `export_point_function!` instantiates the
  residual, the AD product (on `Dual<f64, 1>`), and the AD Jacobian passes as `extern "C"`
  functions, and `Cuda::linked_function` links them with CUDA C entry points and the math
  wrappers (`CUDA_WRAPPERS`, libdevice) by `cuLink`, cached on disk. The ghost update stays on
  the device: owned rows copied by a kernel, ghosts through the star forest. Stable Rust has
  no fused multiply-add, and LLVM writes `add.rn` and `mul.rn`, which forbid contraction;
  `oxpetsc-build` strips the rounding modes from the PTX so ptxas fuses them (FE Jacobians
  take 0.63 of the time), and the CUDA C entry points contract too. `gpu-check` finds
  residuals, Jacobians, and products equal to the host's to rounding (2-D box and star
  stencils of widths 1 to 3, periodic or not, and a 3-D grid, on 1 to 4 processes).
- Time stepping of grid models on the device. Time-dependent models register with
  `ode_models` and compile as `OdeFn<M, T>`; the host rewrites the function's bytes (time,
  stage shift, parameters, the stage's `z` as a device address) before each launch. Explicit
  RK, and the stage residuals, Jacobians, and products of implicit methods (CN, ARKIMEX, DIRK,
  BDF), run on the device, as do the error norms. The discrete adjoint runs there too, with
  its checkpoints and tape slots in host memory (`Offload`): they are copied down when stored
  and up when the adjoint reads them, so a long store-all run does not fill GPU memory. Host
  and GPU gradients of ex5adj are equal under store-all, revolve, and cams on 1 and 2
  processes. First-order tangents run on the device too (the product kernel with the
  parameters' tangent and the `z` tangent as arguments), reading offloaded tapes. Costs
  register like models (`ode_models_with_costs`; the cost is `CostFn<C>`, with a size-free
  window of `D` integrands per launch). Integrals and their gradients run on the device as
  products and Jacobians read through masks; a parameter gradient is the product with the
  tangent `e_k`. Hessian products of grid models run on the device: dual vectors cannot
  live in CUDA memory, so the kernel `oxp_<name>_jacobian_dual` works on the real pairs
  `[x, dx]` and writes the Jacobian and its derivative along the tangent as two real
  matrices, and `oxp_<name>_param_second` gives `dF/dp_k` and its tangent derivative with
  `p_k` seeded in the outer dual. Terminal costs still run on the host (`Da::on_host`).
  Hessian products of `FeOde` take states in CUDA memory; their dual Jacobian transposes run on
  the device: the time-model kernels are instantiated at `Dual<f64, 1>` pairs (`_dual`
  suffix, parameters `[p; dp]`), and `[x, dx]` are interleaved and split by `pair_device` and
  `unpair_device`. They fall back to the host when Dirichlet values depend on the parameters,
  in lumped mode, or in f32. The second-order parameter passes run on the device too
  (`_dual2` kernels at `Dual<Dual<f64, 1>, 1>`, `p_k` seeded in the outer number by
  `Scalar::from_seed`; the sums are dot products on the device). The cost passes run on the
  device too: `FeCost` lives in the kernel crate, a cost registers with
  `oxpetsc_build::fe_time_models_with_costs` (its own `DeviceFe`, built with the cost as the
  model and the model's Dirichlet values), the gradients are the time residual's loop with a
  `CostForm` (the integrand's `Dual<S, L>` lanes; `sel` picks the term), their derivatives
  the `_dual` instance, and the sums (one thread per owned cell, atomic adds) and their
  parameter derivatives the `csum` kernels at `_dual` and `_dual2`. A cost without GPU code,
  more than 8 terms, or Dirichlet values that depend on the parameters run on the host. On
  240k nodes (CN, 5 steps, one process) the cost passes take 0.08 s instead of 2.5 s, the
  adjoint 4.3 s and the Hessian product 8.0 s (host: 8.8 s and 27.5 s). `gpu-ts-check` (Brusselator, costs, parameters,
  checkpoints) and `gpu-fe-ts-check` (ex45's heat equation, P2, adjoint and tangent; a
  Brusselator with parameters and a cost, adjoint, tangent, and Hessian product; 1, 2, and
  4 processes) compare the device with the host to 1e-9. On 512x512 CN, 20 forward steps take
  1.70 s against 4.70 s on the host.
- ex19 runs its residual, AD Jacobian, and AD products on the device, also for rediscretized
  coarse Jacobians. Against C's CUDA build, with C's finite-difference Jacobian
  (`GPU=1 scripts/compare-snes.py ex19`): 126 configurations (Jacobi, block Jacobi, multigrid,
  matrix-free AD products; three grids; 1, 2, and 4 processes) match. C's point-block Jacobi
  with aijcusparse takes point Jacobi's iterations, so multigrid compares point Jacobi.
  Finite-difference Jacobians (`FdColoring`) are not ported to the device, by choice
  (2026-12-17), so `-snes_jacobian fd` fails with `-device cuda`: AD gives
  exact entries in 5 evaluations where coloring takes about 20, and C's coloring runs on the
  host too; the only gain would be a closer comparison with C.
- Timing (`GPU=1 scripts/bench.py ex19`, 193x193 to 769x769, Newton with FGMRES and
  multigrid): totals 0.43 to 0.67 of C's, SNESSolve 0.31 to 0.52. With `-log_view_gpu_time`,
  the function evaluation takes 0.02 to 0.26 of C's time, the Jacobian 0.11 to 0.17 (0.14 s
  against 1.30 s at 769x769, where C colors and evaluates on the host), KSPSolve 0.77 to 0.91,
  and PCSetUp 0.44 to 0.75. Both run out of memory on 1537x1537 (24 GB).
- Grid matrices are assembled on the device. On a communicator with a CUDA device,
  `Da::create_matrix` builds its rows there, one thread per owned point, from the numbering
  of `Da::index_of` in per-direction tables (each coordinate's process, offset, and length),
  and `CsrMat::from_device_rows` splits them; stencils of more than 125 points stay on the
  host. The AD Jacobian finds where each stencil point's entries lie in the rows by a kernel
  (binary searches in the device blocks), as `find_positions` on the host, so the matrix
  never passes through the host. `gpu-check` finds the host's rows and off-process columns
  (1-D to 3-D, star and box stencils, periodic directions the stencil wraps around). At
  769x769, the assembly takes 0.027 s (0.30 s on the host, C's DMCreateMatrix 0.28 s) and
  the upload is gone. Timing as above: totals 0.26 to 0.54 of C's, SNESSolve 0.27 to 0.44;
  with `-log_view_gpu_time`, the Jacobian 0.02 to 0.07 (0.027 s against 1.24 s at 769x769)
  and PCSetUp 0.44 to 0.69.
- Launch overhead (ex29 on one process, `nsys`, per CG iteration from runs of 10 and 30
  iterations): with V-cycles the GPU is busy 98 percent of the time on 1025x1025 and larger,
  70 to 77 percent on 257x257 and smaller (0.3 to 0.5 ms per iteration). W-cycles were busy
  76 to 83 percent on every grid: each coarse solve copied its right-hand side to the host and
  waited (515 waits per iteration at 2049x2049). The coarse solve now gathers the right-hand
  side in CUDA memory (`DeviceGather`: a copy on one process, a star forest on several), which
  leaves CG's 3 reductions as the only waits. W-cycles are then busy 83 to 91 percent and
  KSPSolve takes 0.52 to 0.54 of C's time (0.56 to 0.57 before). What remains is the launch
  rate: about 21000 launches per W-cycle iteration at 2049x2049, 2.8 us of host time each
  (mostly `cuLaunchKernel` in the driver) against 2.3 us of kernel time each.
- Smoother steps in one kernel. `CsrMat::jacobi_step` computes a Chebyshev step with point
  Jacobi, `out = a x0 + b x1 + c d (rhs - A x1)`, with the update in the row product kernel
  (on several processes, in the off-process block's kernel after the diagonal block's), in
  the order of the separate product, `aypx`, `pointwise_mult`, and `axpbypcz` (`gpu-check`); blocks that take cuSPARSE add one pointwise kernel. The
  step is logged as `MatJacobiStep`, so `MatMult` counts fewer products than C's. Point-block
  Jacobi and smoothers that remove a null space keep the separate operations. Launches per
  iteration halve (10380 per W-cycle iteration at 2049x2049), and W-cycle iterations take
  41.7 ms against 58.7 ms. Timing (`GPU=1 scripts/bench.py`): ex29 totals 0.46 to 0.59 of C's,
  KSPSolve 0.69 to 0.72 with V-cycles and 0.36 to 0.38 with W-cycles (with
  `-log_view_gpu_time` 0.58 to 0.66 and 0.37); ex19 totals 0.22 to 0.47, SNESSolve 0.23 to
  0.37 (with lane groups, section 15), KSPSolve 0.60 to 0.83 with GPU times; ex2 with smoothed aggregation against GAMG,
  totals 0.31 to 0.45, KSPSolve 0.59 to 0.63.

**Factors in CUDA memory** (2026-12-22, decision 28). Block Jacobi and additive Schwarz run
with `-device cuda`, with ILU(0), LU, or Cholesky on the blocks. C factors ILU(0) on the device
(`csrilu02`), LU and Cholesky on the host, and solves with `SpSV`.

- `gpu-check` finds ILU(0), LU, and Cholesky solves equal to the host's to rounding, in
  single, double, and complex precision, with one and two unknowns per point and long rows, on
  1 to 4 processes, with GPU-aware MPI or without.
- `make compare-cuda`: ex2 matches C's CUDA build in 189 configurations (81 more: ILU, block
  Jacobi with LU and Cholesky, Schwarz with ILU and LU) and ex19 in 162 (36 more).
- Timing (`GPU=1 GPU_TIME=1 scripts/bench.py ex2`, 300 GMRES iterations with ILU(0) or
  Schwarz, 1000x1000 and 2000x2000): totals 0.27 to 0.53 of C's time, KSPSolve 0.23 to 0.51,
  PCApply 0.20 to 0.46, PCSetUp 0.28 to 0.57 (0.29 to 0.55, 0.27 to 0.56, 0.24 to 0.51, and
  0.24 to 0.41 before the grouped units, contracted multiply-adds, and setups from device
  blocks).
- Direct solves, one process (`CONFIGS="cg+chol gmres+lu"`, 1000x1000 and 2000x2000): with our
  kernels (decision 32), whole runs take 0.04 to 0.10 of C's time, PCSetUp 0.03 to 0.08,
  KSPSolve 0.07 to 0.34 (C factors on the host and solves with `SpSV`). With cuDSS (decision
  29), LU set up in 0.15 of C's time and solved in 0.47 to 0.73; with faer, LU solves took
  0.73 of C's time and setup 2.3 times, Cholesky solves 1.17 times and setup 0.26.
- ex19 with Newton and ILU(0) on 193x193 to 769x769 grids (`CONFIGS="newton+ilu newton+mg"`):
  totals 0.17 to 0.24 of C's time; with multigrid 0.24 to 0.54.

**BoomerAMG in CUDA memory** (2026-12-22, decision 30). `make compare-cuda-hypre` matches
PCHYPRE on C's CUDA build in 108 configurations. Timing (`HYPRE=1 GPU=1 GPU_TIME=1
scripts/bench.py ex2`, CG and GMRES, 1000x1000 and 2000x2000, one process): totals 0.73 to 0.80
of C's time, PCSetUp 0.68 to 0.85, KSPSolve 0.90 to 1.01. hypre's kernels are the same on both
sides; the IJ assembly adds a sort of the entries that PETSc's direct conversion avoids. The
PCApply event reads 1.5 to 1.7 times C's because its synchronization charges it the queued
products before it.

**Gauss-Seidel in CUDA memory** (2026-12-22, decision 31). ex29 matches PCMG with SOR on C's
CUDA build in 45 configurations within one iteration (C's SOR runs on the host). With CG
(`GPU=1 scripts/bench.py ex29`, 1025x1025 and 2049x2049), 4 iterations against C's 3: whole
runs take 0.52 to 0.57 of C's time and KSPSolve 0.07 to 0.09. The sweeps take 0.17 ms of kernel time
per call at 1025x1025 (0.29 at first), against 0.036 ms for a fused Chebyshev step: a color's
step reads only its rows, but each sweep takes three to seven steps.

## 16. Unstructured meshes

The direction was chosen on 2026-12-11 and the choices below on 2026-12-12, choices 14 and 15
on 2026-12-13, 16 to 18 on 2026-12-18, 21 on 2026-12-19, and 22 on 2026-12-20 (decision 12).

**Direction.** Meshes come from outside: Gmsh files, or plain arrays of cell types,
connectivity, coordinates, and boundary labels. oxpetsc owns everything after that:
distribution, degree-of-freedom maps, the cell loop, quadrature, element geometry, and assembly.
The physics is written once over `Scalar`, as in decision 11, so Jacobians, adjoints, Hessian
products, and tangents come from AD as they do on `Da`. AD is lost only where another library
owns assembly, so oxpetsc does not link MFEM, deal.II, or Firedrake. They serve as sources of
meshes and as baselines run beside oxpetsc, as C PETSc is now. Multigrid is decision 14. Direct
solves use the pure-Rust faer crate now and MUMPS later, behind a feature.

**Layers.**

1. *Mesh.* Cell types, cell-to-vertex connectivity, coordinates, and labeled boundary regions.
   Faces and edges are derived on demand from sorted vertex tuples, not stored as a general
   topology as in DMPlex. Input is a native Gmsh `.msh` reader; output is VTU for ParaView.
2. *Distribution.* Cells are partitioned over processes with one layer of ghost cells. Each
   shared vertex or degree of freedom has one owner, and the star forest exchanges ghosts, as
   on `Da`.
3. *Spaces.* A map from mesh entities to degrees of freedom (the role of `PetscSection`), with
   global numbering through the star forest and Dirichlet values as constraints.
4. *Cell loop.* For each cell: gather its values, evaluate the solution and its gradient at
   quadrature points, call the model there, integrate against the test functions, and add into
   the residual. Finite volumes loop over faces with a numerical flux instead.
5. *Derivatives.* AD at each quadrature point gives element Jacobians, assembled into `CsrMat`
   with the pattern from cell adjacency and no coloring. `Dual<T, 1>` gives matrix-free
   products. Element geometry is computed over `Scalar` too, so coordinates can be parameters,
   which gives shape derivatives. The TS tape (decision 10) needs no change.
6. *Solvers.* faer for direct solves, coarse problems, and subdomains; ASM with faer subdomains.
   The scalable preconditioner is chosen after the mesh design.

**Comparisons.** C PETSc's SNES ex12 (Poisson, simplices, PetscFE), SNES ex17 (elasticity),
TS ex45 (heat equation), and TS ex11 (finite volumes) run on DMPlex beside oxpetsc on the same
Gmsh meshes. C has no adjoint example on DMPlex, so gradients are checked against finite
differences, as the Hessian products are.

**Choices.** Each was decided from the alternatives listed.

1. *Roadmap.* Unstructured meshes are M4, with faer; TAO moves to M5 (and was left out on
   2026-12-17). The alternative kept M4 for solvers (ASM, geometric multigrid on `Da`).
2. *Cell types.* Triangles and tetrahedra first: the least code, Gmsh's default, and SNES ex12's
   mesh. Quadrilaterals and hexahedra followed in M5 (choices 16 to 18), with full tensor Q1 and
   Q2 elements, Gauss tensor rules of degree + 1 points per direction, and Gmsh's (and VTK's)
   vertex order, as in C.
3. *Spaces.* P1 and P2 Lagrange first, compared with ex12, ex17, and ex45. Cell-centered finite
   volumes (ex11) follow.
4. *Form of the model.* PETSc's form: the residual is the integral of `f0(u, ∇u, x) v +
   f1(u, ∇u, x) · ∇v`, written over `Scalar`, and AD at each quadrature point replaces the
   hand-written `g0` to `g3`. It covers nonsymmetric and advective problems. An energy density
   `W(u, ∇u)`, turned into `f0`/`f1` by AD, can be added later. In TS, the time term `m(u) u'`
   becomes a mass matrix that couples neighbors.
5. *Partitioner.* A native Hilbert curve of cell centers, cut into equal pieces: no dependency.
   A native graph partitioner can follow. (Nested dissection for Cholesky came separately, from
   level structures: decision 26.)
   ParMETIS (non-commercial license) and PT-Scotch were the alternatives.
6. *Matrix-free products.* From the start: the cell loop runs on `Dual<T, 1>` for exact
   products without a matrix, which keeps the GPU path of section 15 open. Preconditioners use
   the assembled matrix.
7. *Model.* One method fills `f0` and `f1` at a quadrature point, so shared terms are computed
   once and one AD pass gives `g0` to `g3`. The alternatives were two methods, as in PETSc, and
   functions registered per field, which cannot be generic over `Scalar`.
8. *Dirichlet conditions.* Constrained degrees of freedom are left out of the global vector, as
   in PETSc, so symmetric problems stay symmetric and norms compare with C. The space names the
   constrained groups; the values come from a model method over `Scalar`, so boundary data can
   depend on parameters. Identity rows and closures on the space were the alternatives.
9. *Solver entry.* Decision 13: a problem binds the space and the model, and `Snes::solve` takes
   it.
10. *Parallel assembly.* Each process computes complete rows for what it owns from its cells and
    ghost cells: one forward exchange of ghost values per residual or product, no reverse sum,
    and Jacobian rows built without sending entries, as on `Da`. The ghost cells are computed
    twice, AD included. The alternative computed each cell once and summed contributions at the
    owners, as DMPlex does: less computation, but two exchanges per residual and matrix entries
    sent on every Jacobian.
11. *Distribution entry.* An explicit `Mesh::distribute()`; a mesh that is not distributed still
    runs correctly, on process 0. Partitioner choices become its options, not new methods.
    Distributing inside `read_gmsh` was the alternative; arrays would still need a separate
    path.
12. *Constrained components.* The space builder lists the components a group constrains
    (`dirichlet_components`), since the space numbers the unknowns when it is built; the model
    still gives the values. The alternative, a model method naming the components, would tie
    a space to one model.
13. *Natural boundary terms.* A default `FeModel::boundary` method over `Scalar`, with the
    facet point's normal, on groups the space names: models without boundary terms do not
    change, AD gives Jacobians of Robin and nonlinear flux terms, and parameters stay in one
    model. A separate boundary trait was the alternative.
14. *Time-dependent models.* A second trait, `FeTimeModel`, fills stiff and nonstiff
    integrands (`f0` and `f1` each) and a mass coefficient per component at `(t, p)`, so
    `M(u) u' = stiff + nonstiff` as with grid `Model`s: one model runs explicit, implicit, and
    IMEX methods, parameters give adjoint gradients, and `FeCost` gives integral costs. The
    alternatives were PETSc's implicit form, `f0(u, u_t, ∇u)` in `FeModel`, which needs a
    separate right-hand side for explicit and IMEX methods and has no parameters, and `FeModel`
    as the operator of `M u' + R(t, u) = 0`, which has no stiff and nonstiff split.
15. *Dirichlet values in time.* `FeTimeModel::dirichlet` takes `t` as a `Scalar`, so a dual
    number gives the values' time derivatives, which C asks for as a second function. Their
    coupling `M_fc g'` enters the consistent mass term with the stiff part, as in C's implicit
    form; the lumped mass is diagonal and leaves it out, as C does.
16. *Tensor cell geometry.* Quadrilaterals and hexahedra compute the Jacobian at each quadrature
    point from the cell's vertices; simplices keep their stored per-cell geometry, which is
    constant on a cell. Storing per-point Jacobians was the alternative: 27 points times 13
    numbers per hexahedron for Q2, read back on every residual, against a few dozen flops to
    recompute them.
17. *Mixed meshes.* One cell type per mesh; a file mixing types is an error. Batching cells by
    type was the alternative; it can follow without changing the space or the model.
18. *Test meshes.* Gmsh files from `.geo` scripts in `oxpetsc-dm/meshes` (recombined and
    subdivided, so cells are not parallelograms), which oxpetsc and C both read, so both run on
    the same mesh. A built-in box generator was the alternative; tests build distorted boxes
    from arrays where they need one.
19. *Faces.* `Mesh::faces` numbers the facets of the local cells, each with one or two cells,
    keyed by sorted vertex lists. Finite volumes read cell and face geometry from it
    (`Geometry`, as `DMPlexComputeGeometryFVM`): centroids, volumes, area-scaled normals.
20. *Finite volume ghosts.* `Mesh::distribute_faces(2)` gives each process as ghosts the
    cells within two face rings of its own, so one exchange of cell values per residual lets
    it reconstruct gradients on both sides of its cells' faces. Both owners of a face between
    processes compute its flux, each for its own cell. Sending fluxes to one owner was the
    alternative: half the flux work on those faces, for a second exchange.
21. *Mixed spaces.* Fields of lower degree live on the nodes of the highest degree, with
    their values only at vertices; the others are filled by the mean of their entity's
    vertices, the residual is folded back by the transpose, and cell matrices as `EᵀKE`.
    Values are numbered field by field on each process, so a split is a contiguous range.
    Separate node sets per field were the alternative; they need a second numbering path for
    each pair of degrees.
22. *Refinement.* A distributed mesh refines in place: each process splits its owned cells
    and the ghost cells that touch its own vertices, so the refined mesh has the same
    ghost rule (choice 10) without a second distribution. New vertices are keyed by their
    parent vertices and owned by the owner of one of them, picked by a hash of their global
    numbers (the lowest number sent every shared vertex to the lower process, 4.2 times the
    rows on rank 0 of 4 after 3 refinements); ghost
    copies get their numbers from the owners in one exchange. Triangles and tetrahedra split
    into 4 and 8 (the tetrahedron's interior diagonal joins the midpoints of edges 01 and 23,
    as DMPlex's), quadrilaterals and hexahedra into 4 and 8 at edge, face, and cell centers.
    Groups refine with their entities. A mesh distributed with face rings (choice 20) is not
    refined; such a mesh is refined before it is distributed. Refining before distributing and
    distributing again was the alternative; it moves the whole fine mesh. `-dm_refine` and
    `-dm_refine_hierarchy` add up (C's second count replaces the first), so a mesh can be
    refined before its levels are kept.
