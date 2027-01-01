# oxpetsc

oxpetsc is a Rust-native redesign of PETSc. The goal is a toolkit better than C PETSc, not a
port: C PETSc is the reference that oxpetsc is tested and benchmarked against. C API or ABI
compatibility and bit-for-bit agreement are non-goals.

Read before working:

- `docs/design.md`: design, decisions (section 14), roadmap (section 13), GPU design (section 15),
  and M1 and M2 results.
- `docs/conventions.md`: rules for code, doc comments, options, errors, and commits.
- `README.md`: crates and build commands. `docs/results.md`: every measured ratio against C.

## Rules

- The PETSc checkout is a read-only reference. Never modify it.
- The repository is public on GitHub (`caidao22/oxpetsc`). Push, open pull requests, or comment
  there only when the user asks. Do not contact the PETSc team; the user decides how oxpetsc is
  presented.
- Commit only when the user asks. Credit LLM assistance with an `Assisted-by:` trailer that names
  the tool and model, for example `Assisted-by: Claude Opus 5.5 <noreply@anthropic.com>`. Never
  use `Co-authored-by:` for an LLM.
- `PETSC_ARCH` is the user's choice. Pass `PETSC_DIR` and `PETSC_ARCH` explicitly on every
  command that uses C PETSc. Never infer or change the architecture.
- Keep the M1 results and status in `docs/design.md` and `README.md` current when measurements
  or features change.
- GPU work follows design decision 36: a callback without GPU code runs on the host (debug
  builds print one line through `note_host_fallback`, release builds are silent); an error is for
  what cannot run. Do not add an option, warning, or public function for GPU behavior without
  an entry in section 15 first.
- Do not run benchmarks at the same time as other heavy jobs, since they disturb the timing.

## Local setup

These names are specific to this machine. Remove this section before the repository is
published.

- PETSc checkout: `PETSC_DIR=/nfs/gce/projects/TSAdjoint/petsc`.
- Correctness comparisons: `PETSC_ARCH=arch-leapfrog-double-opt`, with oxpetsc in release.
  Never use a debug build of PETSc or oxpetsc for compares or timing.
- MPICH 5.0 here is built with CUDA and UCX: each launch spends 0.3 s on CUDA and InfiniBand
  unless `MPIR_CVAR_ENABLE_GPU=0 UCX_MODULES=^cuda,ib,rdmacm`. The compare scripts set both
  for CPU runs; set them by hand for CPU runs outside the scripts.
- Timing: `PETSC_ARCH=arch-leapfrog-double-opt`, built with `-O3` and the system OpenBLAS.
  Never `-march=native`, on either side: with AVX-512, PETSc's MatMult kernel and LLVM's
  vectorizer use gathers, which this CPU's Downfall microcode mitigation makes slow.
- GPU comparisons and timing: `PETSC_ARCH=arch-leapfrog-cuda-opt`.
- Parallel FE timing needs ParMETIS: `PETSC_ARCH=arch-leapfrog-cuda-opt` (the double archs
  have no partitioner).
- cuDSS (LU and Cholesky in CUDA memory): `CUDSS_DIR=$HOME/soft/cudss-1.0.0.35/nvidia/cu12`,
  from the `nvidia-cudss-cu12` wheel; it needs the CUDA lib64 on `LD_LIBRARY_PATH`.
- hypre comparisons and timing: `PETSC_ARCH=arch-leapfrog-cuda-opt` (hypre 3.2.1 built with
  CUDA; oxpetsc runs it on the host). `HYPRE_DIR` is the same directory.
- BoomerAMG in f32 (`scripts/compare-single.sh` with `ONLY=boomeramg`): `HYPRE_DIR=$HOME/soft/hypre-mp`,
  hypre 3.2.1 from the same source with `-DHYPRE_ENABLE_MIXED_PRECISION=ON -DHYPRE_ENABLE_CUDA=ON
  -DHYPRE_ENABLE_GPU_AWARE_MPI=ON -DHYPRE_ENABLE_UMPIRE=ON -DHYPRE_ENABLE_UMPIRE_DEVICE=ON
  -DHYPRE_ENABLE_UMPIRE_UM=ON`, built out of tree; f64 runs use either. Without Umpire, whole
  runs take 0.1 to 0.3 s more (allocation). `TPL_UMPIRE_INCLUDE_DIRS` must hold only the `umpire`,
  `camp`, and `fmt` headers (`$HOME/soft/umpire-inc`, links into the arch's include): the arch's
  own include has its hypre headers, which then replace the source's and break the build.

## Commands

The examples in `oxpetsc/examples` have descriptive names (`ksp-poisson`, `snes-cavity`, ...); the
compare and bench scripts take PETSc's tutorial names (`ex2`, `ex19`, ...) and map them with
`RUST` in `scripts/compare_util.py`. `oxpetsc/examples/README.md` lists both.

```sh
make check                                                     # fmt, clippy, docs, tests, with and without MPI
make docs                                                      # tests and builds the manual (mdbook)
make check-cuda                                                # GPU tests; needs the CUDA lib64 on LD_LIBRARY_PATH; CUDSS_DIR adds cuDSS
make compare PETSC_DIR=... PETSC_ARCH=...                      # quick tier: each configuration once, about 3 minutes
make compare-full PETSC_DIR=... PETSC_ARCH=...                 # every configuration, in parallel (JOBS, default the cores): ex2 (225), ex19 (324), ex14 (90), ex78 (30), ex12 (447), ex17 (332), ex62 (255), ex20adj (29), ex5adj (69), ex9adj (14), ex45 (344), ex11 (192), ex29 (252)
python3 scripts/compare-single.py ex29                         # f32 and mixed precision on the GPU against our f64 (GPU=1; ex29|ex19|ex12|ex17|ex45|ex62; ex2: compare-single.sh)
make compare-cuda PETSC_DIR=... PETSC_ARCH=...                 # ex2 (189), ex29 (252), and ex19 (162) on the GPU against C PETSc's CUDA build
make check-hypre HYPRE_DIR=...                                 # hypre feature; $HYPRE_DIR/lib on LD_LIBRARY_PATH
make compare-hypre PETSC_DIR=... PETSC_ARCH=...                # ex2 with BoomerAMG (126) against PCHYPRE; HYPRE_DIR defaults to the arch
make compare-cuda-hypre PETSC_DIR=... PETSC_ARCH=...           # ex2 with BoomerAMG on the GPU (108) against PCHYPRE on C's CUDA build
PETSC_DIR=... PETSC_ARCH=... python3 scripts/bench.py ex2      # timing (ex2|ex19|ex5adj|ex12|ex17|ex62|ex45|ex29|ex11; GMSH names gmsh); C_OPTS adds options to the C runs only; CONFIGS, GRIDS, and PROCS select runs
GPU=1 PETSC_DIR=... PETSC_ARCH=... python3 scripts/bench.py ex2  # GPU timing (ex2|ex19|ex29|ex12|ex17|ex45|ex62); GPU_TIME=1 adds -log_view_gpu_time
HYPRE=1 PETSC_DIR=... PETSC_ARCH=... python3 scripts/bench.py ex2  # BoomerAMG timing; with GPU=1, on the GPU
python3 scripts/readme_figures.py                              # README figures from the bench logs
cargo test -p oxpetsc-ksp                                      # one crate
```

`make check` runs the MPI tests through `oxpetsc-mpitest` with 1 to 4 processes. `MPIEXEC`
selects the launcher.

## Status

- M0, M1, and M2 are done. ex2 matches C PETSc in 162 configurations, ex19 in 162 (27 with the
  AD Jacobian, 27 matrix-free, 18 with AD products), ex14 (3-D) in 90, and ex78 (1-D periodic)
  in 30. Solve and total times are 0.78 to 1.04 of an optimized C PETSc on 1, 2, and 4
  processes. The AD Jacobian of ex19 takes 0.34 to 0.50 of the time of C's finite-difference
  Jacobian. Loops are aligned to 64 bytes (`.cargo/config.toml`), so timings do not shift with
  code placement.
- G1 is done: combined reductions, memory spaces with explicit host copies, a pool of
  temporaries per layout, and pointwise residuals with per-point AD Jacobians and AD products.
  User GPU kernels are stable Rust compiled to PTX (design decision 7). The device belongs to
  the `Comm`, not to individual objects (decision 8).
- G2 is done: the device on `Comm`, and vectors, matrix products, the star forest, and
  Jacobi in CUDA memory (`-device cuda`, `cuda` feature). ex2 runs its Krylov solvers on the GPU
  with the host's iteration counts and matches C PETSc's CUDA build in 108 configurations.
  KSPSolve takes 0.73 to 0.89 of C's time with Jacobi or no preconditioner. Products use cuSPARSE, or the CPU's order with
  `-device_mat_mult cpu_order`. VecMDot (1.07 to 1.15 on one process) is slower than C's. NCCL reductions
  are left for a machine with several GPUs.
- G3 is done (decision 19): multigrid in CUDA memory and GPU-aware MPI. Setup and
  cycle run on the device: Galerkin products (SpGEMM pattern, values in the host's order, bit
  for bit), transposes, `Da` interpolations, and smoothed aggregation; device-built matrices
  download host blocks only on use. The cycle: Chebyshev, point-block Jacobi, coarse inverse
  in one kernel or cuSOLVER LU, or multicolor Gauss-Seidel (decision 31).
  `-gpu_aware_mpi auto|on|off`. ex29 matches PCMG on C's CUDA build in 252 configurations
  (Gauss-Seidel's 45 within one iteration of C's SOR); totals 0.46 to 0.59 of C's, PCSetUp 0.39 to 0.54, KSPSolve
  0.69 to 0.72 with V-cycles and 0.36 to 0.38 with W-cycles (Chebyshev steps in one kernel
  with the row product, `CsrMat::jacobi_step`; the coarse right-hand side gathered on the
  device). Smoothed aggregation against GAMG on the GPU: totals 0.31 to 0.45, setup 0.17 to
  0.29, solves 0.59 to 0.63.
- Pointwise residuals, AD Jacobians, and AD products on the device are done (decision 20):
  `oxpetsc-kernel` (no_std on nvptx64), `oxpetsc-build` (build script compiles the residual's
  own file to PTX), `load_device_kernels(device_kernels!(file))`, linked with CUDA C at run
  time; bit for bit with the host. Grid matrices are assembled on the device
  (`Da::create_matrix`, and the AD Jacobian's positions). ex19 matches C's CUDA build in 126
  configurations; totals 0.22 to 0.47 of C's, SNESSolve 0.23 to 0.37, Jacobian 0.02 to 0.07.
  CUDA Graphs are not done: fused smoother steps cut the launches instead (design section 15).
- Known gaps: reductions dispatch to AVX2 at run time (16 lanes, plain adds) and match OpenBLAS in cache; VecMDot walks `x` in 8 KiB blocks and takes 0.91 to 1.01 of C's time (C uses gemv). The ex2 matrix product is 3 to 6 percent slower (ex2 1000x1000, rerun) on 2 and 4 processes. In ex19,
  the function evaluation is 1.2 to 1.5 times slower (257x257), under 1 percent of the time. The
  ghost update takes the same 2.2 ms as C's scatter; `Patch` checks cost a third before they
  skipped zero offsets, and the call not inlined 14 percent.
- M3 is done: `oxpetsc-ts` with models (decision 11), RK, DIRK, and ARKIMEX tableaux, BDF,
  PETSc's `basic` controller, and discrete adjoints from a per-step tape (decision 10), with
  store-all, revolve, and cams checkpoints. ex20adj matches C PETSc's gradients in 29
  configurations, ex5adj in 69 (1, 2, and 4 processes; DIRK and BDF forward only, since C's
  DIRK adjoint fails and C's BDF has none), and ex9adj (integral costs) in 14. Hessian-vector products (forward over
  reverse) match central differences; C has no comparable example. SNES takes models too
  (`GridResidual`, `-snes_jacobian`). ex5adj (forward and adjoint) takes 0.67 to 0.97 of
  C's time. ILU(0) factors rows with the same columns together and keeps its analysis while
  the pattern (`Csr::pattern_id`) stays; its setup takes 0.71 to 1.06 of C's time.
- The manual is in `book/` (mdBook; `make docs` tests and builds it; design section 12).
  `CHANGELOG.md` records changes
  users see.
- M4 started: sparse LU and Cholesky from the pure-Rust faer crate (`-pc_type lu|cholesky`,
  feature `faer`, on by default), alone on one process or as block Jacobi blocks. Setup takes
  0.13 to 0.84 of C's time. Cholesky orders by a native nested dissection (decision 26). LU
  and Cholesky are our own supernodal factorizations, LU with static pivots (decision 35;
  faer's with `-pc_factor_mat_solver_type faer`): LU setup 0.15 to 0.34 of C's time (symmetric matrices as `L D L^T`), solves
  0.75 to 1.02; Cholesky setup 0.12 to 0.25, solves 0.74 to 1.02.
- More Krylov methods and preconditioners are done (decision 37): `bcgs`, `minres`, `richardson`,
  `-pc_type sor`, and `-pc_type icc`, on the host and in CUDA memory; ex2 matches C PETSc in
  the configurations of `scripts/compare-ex2.sh` on 1, 2, and 4 processes (BiCGStab with point
  or no preconditioning stops at 20 iterations, where rounding differences grow).
- The trust-region Newton method is done (decision 37): `-snes_type newtontr`, our own design (radius starts
  at the first Newton step, one option `-snes_tr_delta0`). On ex19 it takes 4, 9, and 3 iterations where the line
  search takes 4, 11, and 3; C's `newtontr` diverges on the same cases.
- Additive Schwarz is done (decision 27): `-pc_type asm` with `-pc_asm_overlap`, `-pc_asm_type`,
  and `-sub_pc_type`, over `Overlap` (oxpetsc-mat). ex2 matches PCASM in 63 configurations and
  ex19 in 18. With ILU, whole runs take 0.92 to 0.96 of C's time, PCSetUp 0.61 to 0.64 on 2
  and 4 processes, PCApply 0.79 to 0.94; with LU, PCApply 0.57 to 0.76 (600x600, 2 and 4).
- Factors in CUDA memory are done (decision 28): block Jacobi and Schwarz with ILU(0), LU, or
  Cholesky blocks run with `-device cuda`. ILU(0) factors and solves on the device by
  level-scheduled kernels of our own (`factor_cuda.rs`), rows of a point together, refactoring
  from the device block; Schwarz builds its subdomain matrix on the device. ex2 with ILU or
  Schwarz: totals 0.27 to 0.53 of C's CUDA build, PCApply 0.20 to 0.46; ex19 with ILU 0.17 to
  0.24. LU and Cholesky factor and solve on the device by supernodal kernels of our own
  (decision 32; the default, `-pc_factor_mat_solver_type oxpetsc`; LU pivots
  statically): whole runs 0.04 to 0.10 of C's time, solves 0.07 to 0.34, setup 0.53 to 0.56
  and solves 0.40 to 0.56 of cuDSS's (decision 29, `CUDSS_DIR`, on request).
- Matchings are done (decision 33): MC64's maximum product matching (`Matching`, oxpetsc-mat)
  under ILU(0), Jacobi, and our GPU LU (`Matched`, `-pc_matching auto`), kept across setups
  while the pattern stays; on zero diagonals our LU then solves to 1.2e-12 in one iteration.
- The rest of the solvers run on the GPU too: BoomerAMG through hypre's CUDA path (decision
  30; ex2 matches PCHYPRE's GPU runs in 108 configurations, totals 0.73 to 0.80, setup 0.68 to
  0.85) and multigrid's Gauss-Seidel as multicolor sweeps (decision 31; ex29 within one
  iteration of C's SOR, totals 0.52 to 0.57). FV stays on the host.
- TS on the GPU is done (design section 15): grid models (`ode_models`) and FE models
  (`fe_time_models`, costs by `fe_time_models_with_costs`) run implicit stages, adjoints,
  tangents, Hessian-vector products, parameter gradients, and cost integrals on the device;
  checkpoints stay in host memory. FE on 240,000 nodes, 1 process: adjoint 4.3 s and Hessian
  product 8.0 s, against 8.8 s and 27.5 s on the host. A callback without GPU code runs on
  the host (decision 36). The 11.7 s first run is the driver's PTX JIT, cached in `~/.nv/ComputeCache` (a rerun
  takes 1.7 s; `CUDA_CACHE_MAXSIZE` raises the 256 MB default). Terminal
  costs of grid models run on the device too (a flag in `CostArgs`), and `Transposer` moves
  values in CUDA memory when no entry goes to another process (`MatCopyToHost` in the FE
  adjoint 5 times less, `MatTranspose` 1.8 times).
- FE on the GPU is done (decision 34): residuals, AD Jacobians, and AD products by atomic adds
  in one launch (`-fe_device_assembly colors` for repeatable sums), `FeOde`, mixed spaces,
  and field split in CUDA memory; sparse product patterns by our own
  hashed SpGEMM (no cuSPARSE). Against C's CUDA build: totals 0.05 to 0.21 (ex12, ex17), 0.01
  to 0.16 (ex45), 0.16 to 0.39 (ex62); C's GAMG runs out of GPU memory on ex17's largest
  meshes. ex45's 3-D solves take 0.81 to 1.13 of C's time, ex62's KSPSolve 0.63 to 0.97
  (lane groups per row in products).
- M4 step 1 is done: `Mesh` in `oxpetsc-dm` (triangles and tetrahedra, Gmsh MSH 2.2 and 4.1
  reader, VTU writer); test meshes are in `oxpetsc-dm/meshes`.
- Solvers take problems through traits (decision 13): `Snes::solve(&mut problem, &mut x)` with
  a `NonlinearProblem`, such as `GridResidual` (oxpetsc-dm) or `FeResidual` (oxpetsc-fe).
- M4 step 2 is done: `oxpetsc-fe` with symmetric quadrature, P1 and P2 Lagrange spaces,
  Dirichlet constraints from the model, and `FeModel` (`f0`/`f1`) with AD Jacobians and
  products. ex12 matches C PETSc in 68 configurations on one process.
- M4 step 3 is done: `Mesh::distribute` (Hilbert curve partition, ghost cells around owned
  vertices), owners compute their rows (design section 16, choices 10 and 11). ex12 matches C
  PETSc in 156 configurations on 1, 2, and 4 processes.
- M4 step 4 is done: Dirichlet conditions on some components (`dirichlet_components`) and
  natural boundary terms (`FeModel::boundary`, `natural`), design section 16, choices 12 and
  13. ex17 (elasticity) matches C PETSc in 144 configurations on 1, 2, and 4 processes.
- M4 step 5 is done: TS takes problems through `TimeProblem` and `TimeCost` (public with the
  `unstable-problem` feature), bound by `GridOde` (oxpetsc-ts) and `FeOde` (oxpetsc-fe, with
  `FeTimeModel` and `FeCost`; design section 16, choices 14 and 15). FE adjoints, tangents,
  and Hessian products match central differences. ex45 (heat equation) matches C PETSc in 172
  configurations on 1, 2, and 4 processes.
- M4 is done. FE residuals take 0.04 to 0.20 of C's time and AD Jacobians 0.08 to 0.54 (ex12,
  ex17, ex45 on 1, 2, and 4 processes; rerun on the ParMETIS build after quadrilaterals:
  0.07 to 0.22 and 0.15 to 0.59). With the owned nodes in RCM order (decision 25), Jacobi solves
  take 0.36 to 0.99 of C's time on one process (ex12; ex17 0.55 to 0.81) and 0.46 to 1.26 on 2 and
  4 (ex12 0.77 to 1.16, ex17 0.46 to 1.26; above 1.16 only on ex17's cube P1; cube P2 on
  4 processes 1.08 to 1.11, in the diagonal block of the product).
- M5 started (decision 14): native multigrid (geometric, p-multigrid, smoothed aggregation)
  with hypre's BoomerAMG beside it. BoomerAMG is done (`-pc_type boomeramg`, feature `hypre`,
  linked from `HYPRE_DIR`; oxpetsc's `-boomeramg_*` options and hypre's defaults, not PCHYPRE's,
  which the compare scripts translate); ex2 matches PCHYPRE in 126
  configurations on 1, 2, and 4 processes. PCSetUp takes 0.84 to 0.96 of C's time, PCApply
  0.98 to 1.03 (hypre works on oxpetsc's arrays through `HYPRE_IJVectorSetData`, hypre 2.33+).
- Geometric multigrid on `Da` is done (`-pc_type mg`, decision 15): a `Hierarchy` trait,
  Galerkin coarse operators from parallel sparse products, Chebyshev with (point-block) Jacobi, LU on the
  coarsest level, or Gauss-Seidel (PETSc's point SOR). ex29 matches PCMG in 180 configurations
  on 1, 2, and 4 processes and takes 0.67 to 0.91 of C's time (PCSetUp 0.57 to 1.16, PCApply
  0.82 to 1.17). SNES takes the
  hierarchy from the problem (`NonlinearProblem::hierarchy`, `GridResidual`); ex19 matches PCMG
  in 99 more configurations, and ex5adj's stage solves (TS) in 6. Rediscretized coarse
  operators (`-mg_coarse_operators rediscretize`): SNES injects the solution into the coarse
  grids and the problem gives their Jacobians (`NonlinearProblem::coarse_jacobians`, AD in
  `GridResidual`, finite differences with `-snes_jacobian fd`); linear solves use
  `Mg::set_operators`. Without AD: `Scalar::with_derivatives` (known derivatives),
  `CsrMat::set_block` (hand Jacobians in place). TS stage solves rediscretize
  too (the stage's `z` is injected with the state, on the host or the device). Smoothers work on node blocks by default (decision 18, `-mg_point_blocks`).
- Null spaces are done (decision 16): `NullSpace`, `Ksp::set_null_space` and
  `set_transpose_null_space` (PETSc's removal rules), `NonlinearProblem::null_space`, and
  `Pc::set_null_space`, with which multigrid borders its coarse LU. ex29 with `-bc_type neumann`
  matches PCMG in 72 more configurations (252).
- Smoothed aggregation is done (`-pc_type sa`, decision 17): no settings to tune, near-null
  spaces from the problem (rigid-body modes in FE, component constants in `GridResidual`),
  coarse levels on fewer processes, the same hierarchy on any process count for a fixed
  numbering, distance-4 aggregation on wide finest stencils (not below a hierarchy). Against GAMG on 1, 2, and 4
  processes: setup 0.21 to 0.94 of its time, solves 0.71 to 1.43; against BoomerAMG, setup
  0.27 to 0.82, solves 0.37 to 1.93 (BoomerAMG takes fewer iterations on Poisson). Our
  BoomerAMG takes 0.96 to 1.12 of PCHYPRE's time on ex12 and ex17. Galerkin products are kept
  across setups (`Product`): later setups recompute values only.
- p-multigrid is done (decision 21): with `-pc_type mg`, P2 problems (SNES and FE stage solves
  in TS) coarsen to P1 (`DegreeLevels` in oxpetsc-fe), then smoothed aggregation continues
  below any hierarchy whose coarsest level has more than 1000 rows (`-mg_aggregate_coarse`),
  up to the total that `-mg_levels` gives, at distance 2. On ex12 and ex17 P2: 9 to 14
  iterations against GAMG's 20 to 24; setup 0.06 to 0.44 of GAMG's time, solves 0.41 to 0.67,
  totals 0.17 to 0.45; against PCHYPRE, setup 0.19 to 0.40, solves 0.61 to 1.45 (above 1 on
  the squares only).
- Quadrilaterals and hexahedra are done (design section 16, choices 16 to 18): Q1 and Q2 with
  Gauss tensor rules, geometry recomputed at each quadrature point, one cell type per mesh,
  Gmsh test meshes `square-quad` and `cube-hex`. ex12, ex17, and ex45 match C PETSc in 312,
  240, and 344 configurations (ex17's CG runs leave quadrilaterals out: C's own norms differ
  between process counts there). On them, residuals take 0.08 to 0.30 of C's time, AD
  Jacobians 0.19 to 0.69, Jacobi solves 0.71 to 1.14; p-multigrid totals 0.13 to 0.45 of
  GAMG's. `-mg_levels` caps the levels, aggregation's included (`Hierarchy::max_levels`).
- Finite volumes are done (decision 22; section 16, choices 19 and 20): `oxpetsc-fv` with
  `FvModel` (fluxes and boundary states over the scalar, `rusanov`, `hll`), `FvOde` for TS
  (upwind or least squares with PETSc's limiters, AD Jacobians and adjoints), faces and two
  face rings of ghosts in oxpetsc-dm, and `-ts_type ssp`. ex11 (advection, shallow water)
  matches C PETSc in 192 configurations on 1, 2, and 4 processes. Limited runs match for 5
  steps: limiters amplify the last-place differences of C's least-squares weights. Whole runs
  take 0.13 to 0.28 of C's time, residuals 0.06 to 0.26 (shallow water, 1, 2, and 4 processes).
- Field split is done (decision 23; section 16, choice 21): `-pc_type fieldsplit` over named
  fields of one space (`SpaceBuilder::field`, Taylor-Hood P2-P1 and Q2-Q1), splits and the
  preconditioner matrix from the problem (`NonlinearProblem::splits`, `preconditioner_matrix`,
  `FeModel::eval_preconditioner` by AD). ex62 (Stokes) matches C PETSc in 215 configurations
  on 1, 2, and 4 processes. With Schur splits and smoothed aggregation on the velocity
  against GAMG, whole runs take 0.59 to 0.93 of C's time, KSPSolve 0.66 to 1.05.
- Refinement and multigrid on its levels are done (decision 24; section 16, choice 22):
  `Mesh::refine` in place on distributed Gmsh meshes (vertex ghosts only), `-dm_refine` and
  `-dm_refine_hierarchy` (which add up, unlike C's), `-pc_type mg` with Galerkin coarse
  operators, `Hierarchy::field` for field splits. ex12, ex17, and ex62 match PCMG on refined
  DMPlex meshes in 138, 92, and 40 more configurations; compares on refined meshes accept
  fewer linear iterations than C's. Whole runs take 0.11 to 0.30 of PCMG's time (ex12), 0.15
  to 0.29 (ex17), and 0.34 to 0.64 of GAMG's with the Stokes velocity on multigrid (ex62).
- FE spaces number their owned nodes in reverse Cuthill-McKee order (decision 25,
  `-fe_reorder rcm|none`): neighbors get nearby numbers, so products miss the cache less. Matrix
  products on ex17's P2 square take 0.41 of the time in C's order (C uses inodes there); Jacobi
  solves 0.36 to 0.99 of C's time on one process (ex12; ex17 0.55 to 0.81), 0.46 to 1.26 on 2 and
  4 (ex12 0.77 to 1.16, ex17 0.46 to 1.26; above 1.16 only on ex17's cube P1). The compares pass
  unchanged (ex12 447, ex17 332, ex62 255, ex45 344).
