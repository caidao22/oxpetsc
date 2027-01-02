# Changelog

Changes that users see. oxpetsc has not had a release yet.

## Unreleased

### Changed

- CG on the device waits for the host once per reduction pair instead of twice: the norm and `z . r` come from one kernel pair. ex45's cube P2 run saves 20 microseconds per iteration.
- `-pc_matching auto` no longer keeps a matching that leaves every row in place for ILU(0) or Jacobi, which it cannot change: ex19's ILU applies in 0.80 to 0.91 of C's time, from 0.92 to 1.05. `Patch` indexing skips the range check of zero offsets: grid residuals evaluate up to a third faster.
- `-mg_coarse_operators rediscretize` works in the implicit stage solves of TS on grids, on the host and in CUDA memory.
- The `ds` matrix-free step floors `|u . a|` at `||a||_1` times `-mat_mffd_utypical` (default 1, as in PETSc 3.27) instead of `-mat_mffd_umin` (default 1e-6, removed).
- GPU reductions (dots, norms) launch as many blocks as the device holds at once (from the occupancy of each kernel), so the last wave is not left part empty: VecMDot kernels take 0.9 of the time, norms 0.8. The order of the sums now depends on the GPU model, so results can differ in the last digits between models; on one GPU they are repeatable.
- Host VecMDot walks `x` in 8 KiB blocks, so `x` is read from memory once for any number of vectors: 0.91 to 1.01 of C's time on ex2 with GMRES, from up to 1.12. The order of its sums changes.
- Vector reductions (dot, norm, multiple dots) dispatch to AVX2 at run time on x86-64, with a fixed lane count, so results do not depend on the CPU.
- GPU kernels compile for Volta (`sm_70`) and later; Pascal is no longer supported, since current Rust's NVPTX backend dropped `sm_60`.
- The examples have descriptive names, grouped by prefix (`ksp-`, `snes-`, `ts-`, `fe-`, `fv-`), with an index in `oxpetsc/examples/README.md`. Each doc comment names the PETSc tutorial it ports; the compare and benchmark scripts still take PETSc's names (`ex2`, `ex19`, ...).

### Added

- `-pc_factor_levels k` makes `-pc_type ilu` an ILU(k) by levels of fill, on the host and in CUDA memory (`-sub_pc_factor_levels` for block Jacobi and Schwarz blocks). ex2 with GMRES on 200x200: 342, 129, 95, and 44 iterations for k = 0, 1, 2, 4.
- `-pc_type composite` (`-pc_composite_pcs`, `-pc_composite_type additive|multiplicative|symmetric_multiplicative`) combines preconditioners, and `Composite` and `Shell` do the same in code; `Shell` turns closures into a `Pc` (`Shell::with_state` keeps state that setup builds and apply reads).
- `-pc_type ilut`: incomplete LU with a drop tolerance and a cap on the fill (`-pc_ilut_tol`, `-pc_ilut_fill`), on one process and as block Jacobi and Schwarz blocks, on the host. ex2 with GMRES on 200x200: 44 iterations against ILU(0)'s 342.
- `-mg_sa_threshold` and `-mg_sa_distance` override smoothed aggregation's strength threshold and finest-level aggregation distance; without them both adapt as before.

- `-snes_type newtontr`: Newton's method with a trust region in place of the line search (our own rule, not PETSc's; `-snes_tr_delta0`). ex19 converges where C's `newtontr` diverges.
- `-pc_type sor` (symmetric Gauss-Seidel sweeps, `-pc_sor_its`; multicolor in CUDA memory) and `-pc_type icc` (IC(0) for symmetric positive definite matrices, on the GPU too). ex2 compares them with C's on 1, 2, and 4 processes.
- `-ksp_type bcgs` (BiCGStab), `minres`, and `richardson` (`-ksp_richardson_scale`), on the host and in CUDA memory; ex2 compares them with C's on 1, 2, and 4 processes.
- The example `ts-hessian`: a Hessian-vector product of an ODE's cost from one recorded run, checked against central differences.
- A SNES residual, a grid time-stepping model, or a cost without GPU code runs on the host; debug builds say so once per cost, release builds say nothing. Terminal costs of grid models run on the GPU, and the transposes of the adjoint stay in CUDA memory on one process.
- `DenseMat`: a dense matrix distributed by rows, with products, an LU solve, `transpose`, `matmul`, and `solve_mat` (many right-hand sides) on the host and in CUDA memory.
- Time stepping of grid models (`GridOde`) on the GPU with `-device cuda`: explicit and implicit
  methods, error norms, and the discrete adjoint. Time-dependent models register with
  `ode_models`. Checkpoints and the tape stay in host memory and go to the device when the
  adjoint reads them. First-order tangents, and the adjoints and tangents of finite element time
  stepping (`FeOde`), run on the device too. Hessian products of grid models run on the device
  too: one nested-dual AD Jacobian kernel gives the Jacobian and its tangent derivative. Costs
  and parameter gradients run on the device too (costs register with
  `oxpetsc_build::ode_models_with_costs`); terminal costs stay on the host. Hessian
  products of finite element time stepping take states in CUDA memory; the dual Jacobian
  transposes run on the device (the host when Dirichlet values depend on the parameters);
  so do the second-order parameter passes and the cost passes (costs register with
  `oxpetsc_build::fe_time_models_with_costs`; others run on the host).

### Documentation

- The manual (`book/`, mdBook): getting started, options, vectors and matrices, linear and
  nonlinear solvers, time stepping and adjoints, finite elements and volumes, GPUs, a guide for
  PETSc users, and an options index. `make docs` compiles and runs its code blocks.

### Core (M0)

- `Scalar::with_derivatives` applies a function known only in `f64`, such as a library call,
  through its first and second derivatives, so AD Jacobians, adjoints, and Hessian products
  stay exact.

- Communicators over MPI, or serial without system libraries (`--no-default-features`).
- An options database read from the command line and `OXPETSC_OPTIONS`. `-help` lists each
  option as it is read, and unused options get a warning with the closest known name.
- Errors with kinds, raised on one process and reported on all as `Remote`.
- `-log_view`: time, flops, and counts per event, reduced over processes.
- Scalars in single, double, and complex precision in one build, and dual numbers.

### Linear solvers (M1)

- `Ksp::set_monitor_fn` and `set_convergence_test` take closures of the iteration number and
  the residual norm. The test runs after the default rule and can only add a stop;
  `clear_hooks` removes both.

- Layouts, distributed vectors, and star forests for ghost communication.
- Distributed CSR matrices, assembled from entries given on any process without preallocation.
  `CsrMat::set_block` and `CsrMat::zero_entries` change owned entries in place, keeping the
  pattern, as for a Jacobian filled by hand.
- CG, GMRES, and FGMRES; no preconditioner, Jacobi, ILU(0), and block Jacobi.
- Additive Schwarz (`-pc_type asm`, PETSc's PCASM): one subdomain per process grown by
  `-pc_asm_overlap` steps of the matrix graph, `-pc_asm_type (basic|restrict|interpolate|none)`,
  and any block preconditioner on the subdomain (`-sub_pc_type`). `Overlap` gives the
  subdomain, its matrix, and its restriction and prolongation to other code.
- Null spaces of singular operators (`NullSpace`: the constants, vectors, or both).
  `Ksp::set_null_space` removes one from each preconditioned vector of CG and GMRES, as PETSc
  does, and `Ksp::set_transpose_null_space` from the right-hand side. SNES takes it from the
  problem (`NonlinearProblem::null_space`). Multigrid borders its coarse LU with it
  (`Pc::set_null_space`).
- Single precision on the GPU takes 0.60 to 0.63 of double's KSPSolve time on ex2's CG solves, and
  a single-precision ILU inside a double solve 0.82 (design section 15).
- BoomerAMG in single precision, on the host and the GPU, with a hypre built with
  `-DHYPRE_ENABLE_MIXED_PRECISION=ON`; a double-only hypre still works for f64.
- Preconditioners in single precision inside a double-precision solve (`-pc_precision single`),
  also on the GPU. Examples take `-scalar f32|f64`; pointwise and finite element GPU kernels
  run in single precision. `-pc_precision single` with multigrid, smoothed aggregation, field
  split, or BoomerAMG is an error instead of being ignored.
- Field split (`-pc_type fieldsplit`, PETSc's PCFIELDSPLIT): additive, multiplicative, and
  Schur splits (`diag`, `lower`, `upper`, `full`; `a11`, `selfp`, `self`), a matrix-free Schur
  complement, and `inner_` and `upper_` solvers; each split takes the near-null space
  restricted to its field. Problems name their fields
  (`NonlinearProblem::splits`, `Ksp::set_splits`), so options read `-fieldsplit_<name>_*`.
  A preconditioner matrix other than the operator (`NonlinearProblem::preconditioner_matrix`,
  `Pc::setup_with`, `-pc_use_amat`, `-pc_fieldsplit_off_diag_use_amat`).

### Direct solvers (M4)

- Sparse LU and Cholesky from the pure-Rust faer crate (`-pc_type (lu|cholesky)`, feature `faer`,
  on by default), on one process or as block Jacobi blocks (`-sub_pc_type lu`), for `f32`,
  `f64`, and their complex types. The analysis of a pattern is reused.
- Cholesky orders by nested dissection, as C PETSc does, in place of faer's AMD: its factors
  have 0.6 to 0.8 of the entries, and setups and solves are faster.
- LU on the host is our own supernodal factorization in nested dissection order with static
  pivots (`-pc_factor_mat_solver_type oxpetsc`, the default); faer's pivoting LU is
  `-pc_factor_mat_solver_type faer`. Symmetric matrices factor as `L D L^T`. Setup takes 0.15 to 0.34 of C PETSc's time, solves 0.75
  to 1.02, and matchings (`-pc_matching`) handle zero diagonals.
- Cholesky on the host is our own supernodal factorization too (faer's with
  `-pc_factor_mat_solver_type faer`): setup takes 0.12 to 0.25 of C PETSc's time and solves
  0.74 to 1.02.

### Multigrid (M5)

- hypre's BoomerAMG (`-pc_type boomeramg`, feature `hypre`), linked from `HYPRE_DIR`, for real
  scalars on any number of processes. `boomeramg::Config` holds the settings, which the
  `-boomeramg_*` options fill; the defaults are hypre's. hypre works on the vectors' arrays
  without copies; it needs hypre 2.33 or later. `ErrorKind::Library` reports errors from
  external libraries.
- Geometric multigrid (`-pc_type mg`, `Mg`) with V- and W-cycles, Galerkin coarse operators,
  Chebyshev smoothing with Jacobi or symmetric Gauss-Seidel (`-mg_smoother gauss-seidel`), and
  LU on the coarsest level. Grids come through the
  `Hierarchy` trait, which `Da` implements (`Ksp::set_hierarchy`), or as explicit
  interpolations. SNES takes it from the problem (`NonlinearProblem::hierarchy`), so
  `GridResidual` problems such as ex19 run with `-pc_type mg`. `Da` is now `Clone`.
- Rediscretized coarse operators (`-mg_coarse_operators rediscretize`). SNES injects the
  solution into each coarse grid (`Mg::restrict_state`, `Hierarchy::injections`) and asks the
  problem for the coarse Jacobians (`NonlinearProblem::coarse_jacobians`); `GridResidual` gives
  the AD Jacobians of its function on the coarse grids. Linear solves take operators from
  `Mg::set_operators`, reached through `Ksp::mg_mut`. With `-snes_jacobian fd` the coarse
  Jacobians are finite differences too (`JacobianMethod`; `FdColoring::step`, `parameters`).
  Point functions read the grid size from
  the patch (`Patch::mx`, `my`, `mz`). `AdJacobian` and `AdProduct` keep a copy of their grid
  and no longer have a lifetime parameter. `Da::injection` builds PETSc's DMDA injection.
- Smoothed aggregation (`-pc_type sa`, `Mg::set_aggregation`): interpolations from the matrix,
  fitted to a near-null space (`Ksp::set_near_null_space`, `NonlinearProblem::near_null_space`,
  `Pc::set_near_null_space`), with no settings to tune. `GridResidual` gives the constants of
  each component and FE problems the rigid-body modes (`Space::near_null_space`). Coarse levels
  move to fewer processes when small. `-mg_view` prints the levels and operator complexity.
- p-multigrid: with `-pc_type mg`, P2 finite element problems (SNES and TS stage solves)
  coarsen to P1 on the same mesh, then by smoothed aggregation. Aggregation continues below
  any hierarchy whose coarsest level has more than 1000 rows (`-mg_aggregate_coarse`, on by
  default), so P1 problems get it too. `-mg_levels` caps the levels in all, aggregation's
  included; a hierarchy that has fewer (`Hierarchy::max_levels`) leaves the rest to
  aggregation. `Mg::level_rows` gives
  the sizes of the levels built.
- Geometric multigrid on refined meshes: with `-pc_type mg`, a finite element space on a mesh
  that keeps its coarser meshes (`-dm_refine_hierarchy`) gets a level per mesh with the same
  degree and fields, Galerkin coarse operators, and smoothed aggregation below the coarsest.
  Field split gives each field's solvers that field's levels (`Hierarchy::field`), as for
  `-fieldsplit_velocity_pc_type mg` on Stokes.
- `Sf::bcast_blocks` and `Sf::reduce_blocks` move several values per root and combine leaves
  into roots.
- Point-block smoothing by default (`-mg_point_blocks`): multigrid's Jacobi and Gauss-Seidel
  invert node blocks (`CsrMat::nodes`, `NodeBlocks`, `GaussSeidel::with_node_blocks`). Smoothed
  aggregation smooths its interpolation with the same blocks, and aggregates the finest level
  at distance 4 when its stencil is wide (3-D, higher order), but not below a multigrid
  hierarchy.
- `Product` keeps a sparse product with what depends on its factors' patterns; `update`
  recomputes only the values while the patterns stay. Multigrid's Galerkin operators use it,
  so setups after the first (each Newton step) skip forming the coarse patterns.
- `Da::coarsen` and `Da::interpolation`; `CsrMat::matmul`, `CsrMat::ptap`,
  `CsrMat::mult_add`, and `CsrMat::from_rows` (owned rows with global columns, without
  assembly); `GaussSeidel` sweeps; `Vector::axpbypcz`. `CsrMat::transpose` no longer
  reassembles.

### Unstructured meshes (M4)

- `Mesh`: triangles and tetrahedra from Gmsh files (MSH 2.2 and 4.1, ASCII and binary) or
  arrays, with physical groups as `Group`s, and VTU output for ParaView (`Mesh::write_vtu`).
- `Mesh::distribute` partitions a mesh along a Hilbert curve, with ghost cells around each
  process's vertices. Spaces, `FeResidual`, and ex12 run on any number of processes.
  `Mesh::from_arrays` is now collective.
- `oxpetsc-fe`: P1 and P2 Lagrange spaces (`SpaceBuilder`) with Dirichlet conditions on mesh
  groups or the whole boundary, symmetric quadrature to degree 4, and `FeModel`, PETSc's
  `f0`/`f1` form written once over `Scalar`. `FeResidual` solves it with `Snes::solve`, with
  Jacobians and Jacobian-vector products by AD. `examples/ex12.rs` ports SNES ex12.
- Dirichlet conditions on some components (`SpaceBuilder::dirichlet_components`) and natural
  boundary terms on mesh groups (`SpaceBuilder::natural`, `FeModel::boundary` with
  `FacetPoint`). `examples/ex17.rs` ports SNES ex17 (linear elasticity).
- Quadrilaterals and hexahedra (`CellType::Quadrilateral`, `CellType::Hexahedron`) from Gmsh
  files or arrays, with Q1 and Q2 Lagrange spaces and Gauss tensor quadrature. Spaces, models,
  p-multigrid, and VTU output take them as they take simplices; a mesh holds one cell type.
  Test meshes `square-quad` and `cube-hex` (with `-fine` variants) are in `oxpetsc-dm/meshes`.
- Mixed spaces: `SpaceBuilder::field(name, components, degree)` gives each field its degree
  (Taylor-Hood P2-P1 and Q2-Q1), `FeModel::eval_preconditioner` a preconditioner term
  differentiated like the residual, and `FeResidual::set_constant_null_space` a field's
  constants. `FeResidual::l2_field_errors` gives each field's error. `FeOde`'s stage and
  adjoint solves split the fields as well. `examples/ex62.rs` ports SNES ex62 (Stokes).
- Time-dependent finite elements: `FeTimeModel` gives stiff and nonstiff integrands and a mass
  per component at `(t, p)`, and Dirichlet values as functions of time; `FeOde` binds it to a
  space for `Ts`, with the consistent mass (its own solver, prefix `mass_`) or the lumped mass
  (`lump_mass`). Adjoints, tangents, and Hessian products work as on grids, with integral
  costs from `FeCost`. `examples/ex45.rs` ports TS ex45 (heat equation).
- Finite volumes (`oxpetsc-fv`): `FvModel` gives a conservation law's numerical flux and
  boundary states over `Scalar`, with `rusanov` and `hll`; `FvOde` binds it to a mesh for `Ts`
  with upwind or least-squares reconstruction (`-fv_type`) and PETSc's limiters
  (`-fv_limiter`), with Jacobians and adjoints by AD. `Mesh::faces` and
  `Mesh::distribute_faces` give the faces and two rings of ghost cells. `examples/ex11.rs`
  ports TS ex11 (advection and shallow water); an annulus mesh is in `oxpetsc-dm/meshes`.
- Spaces number their owned nodes in reverse Cuthill-McKee order (`Reorder`,
  `SpaceBuilder::reorder`, `-fe_reorder rcm|none` through `SpaceBuilder::from_options`), so
  matrix products miss the cache less; `none` keeps the vertices-first order.
- `Mesh::refine` refines a distributed mesh in place (triangles and tetrahedra into 4 and 8,
  quadrilaterals and hexahedra at their centers), with its groups, and keeps the coarser mesh
  (`Mesh::coarser`, `Mesh::parent`). `-dm_refine` and `-dm_refine_hierarchy`
  (`Mesh::refine_from_options`) refine ex12, ex17, ex45, and ex62; unlike C's, the two
  counts add up.
- Shared vertices, and the nodes of shared edges, faces, and cells, go to one of their
  possible owners by a hash of their global vertex numbers (`Mesh::entity_owner`), not to the
  lowest process, so rows stay balanced after refinement.

### Nonlinear solvers (M2)

- Structured grids in 1, 2, and 3 dimensions with periodic boundaries.
- Newton's method with line searches, and matrix-free Newton.
- Jacobians by finite differences with coloring, or by automatic differentiation of a residual
  written once over `Scalar`; exact matrix-free products by AD.
- Eisenstat-Walker forcing terms (`-snes_ksp_ew`, versions 1 to 4, `Snes::set_eisenstat_walker`):
  each Newton step sets the linear solve's `rtol`, restored when the solve ends. ex19 matches
  C PETSc with it (`compare-snes.py`).

### GPU preparation (G1)

- Residuals given point by point, with per-point AD Jacobians and AD products.
- Fused vector operations and combined reductions in CG and GMRES.
- Memory spaces with explicit, logged host copies, and a pool of temporaries per layout.

### CUDA backend (G2)

- `-device (host|separate|cuda)` chooses where the vectors and matrices of a communicator live.
  The `cuda` feature loads CUDA at run time, so it builds without CUDA installed.
- Vectors, reductions, matrix products, star forests, Jacobi, and the identity run in CUDA
  memory. Elementwise kernels give the CPU's bits, and reductions repeat exactly on any GPU.
- Matrix products use cuSPARSE, or with `-device_mat_mult cpu_order` sum each row in the CPU's
  order, so they match host runs bit for bit.
- The ranks of a host take its GPUs round-robin, with a warning when they share a GPU without
  MPS.
- `-log_view` counts copies between host and device; `-log_view_gpu_time` times each kernel.
- Compiled kernels are cached on disk (`OXPETSC_CACHE_DIR`).

### Multigrid on GPUs (G3)

- Geometric multigrid and smoothed aggregation run in CUDA memory, setup and cycle:
  products (cuSPARSE's SpGEMM pattern, values in the host's order), transposes, `Da`
  interpolations, and the aggregation run on the device. `NodeBlocks::apply_vector` applies
  point-block Jacobi there.
- `CsrMat::from_device_rows` (`DeviceRows`), `with_device_blocks` (`DeviceBlock`),
  `with_device_values_mut`, `pattern_ids`, `diagonal_inverse`, `has_node_blocks`, and a
  public `column_sf`. Matrices built on the device download their host blocks on
  first use.
- `oxpetsc::cuda::exclusive_scan`. The CUDA memory pool keeps freed memory for reuse.
- `Product::update` recomputes values on the device for matrices in CUDA memory, bit for bit
  as on the host, so setups after the first form the Galerkin operators there.
- Coarse solvers: `-mg_coarse_solver inverse` (`DenseRows`, each process's rows of the coarse
  inverse in one kernel; the default in CUDA memory up to 4096 rows) and `dense-lu`
  (`DenseLu`, cuSOLVER). `Config::coarse_solver` is now an `Option`.
- `-gpu_aware_mpi (auto|on|off)`: the star forest passes device buffers to MPI when the library
  reports CUDA support (`Comm::gpu_aware`, `Device::with_gpu_aware_mpi`). `Comm::exchange_raw`
  sends between buffers the caller owns.
- `CsrMat::mult_add` adds on the device in one product; `CsrMat::sync_device` copies values
  ahead of the next product. `Direct::apply_transpose` solves with `A^T`.
- `CsrMat` clones share the device copy, so multigrid's copy of the operator is not uploaded
  again. `CsrMat::state` values are unique in the process, and clones keep them.
- Fixed: device products of blocks with one filled row lost `y` in `y += A x` (a cuSPARSE
  CSR_ALG2 fault, CUDA 12.8); such blocks now use the row kernel.
- Device products of blocks under 2^20 entries use the row kernel (one launch), and cuSPARSE's
  row partition is made once per block. With GPU-aware MPI, a process without messages no
  longer waits on the stream at each product. ex29's W-cycles take 0.57 of C's time.
- The coarse solve in CUDA memory gathers its right-hand side there (`DeviceGather`;
  `DenseRows::apply_device`, `DenseLu::solve_device`) instead of copying it to the host and
  waiting at every coarse visit. ex29's W-cycles take 0.52 to 0.54 of C's time.
- `CsrMat::jacobi_step` (`JacobiStep`): a Chebyshev step with point Jacobi, `out = a x0 + b x1
  + c d (rhs - A x1)`, in one kernel with the row product in CUDA memory (two on several
  processes), bit for bit as the separate operations; logged as `MatJacobiStep`. Chebyshev
  smoothers use it, which halves multigrid's launches: ex29's KSPSolve takes 0.69 to 0.72 of
  C's time with V-cycles and 0.36 to 0.38 with W-cycles.

### Residuals on GPUs (G3)

- Pointwise functions run on the GPU, with their AD Jacobians and AD products, bit for bit as
  on the host. The function lives in a file of its own, which the program includes as a module
  and the build script also compiles for GPUs with `oxpetsc_build::point_functions`; the program
  loads the result with `load_device_kernels(device_kernels!(file))`. `GridResidual` then runs
  on the communicator's device, including the coarse Jacobians of
  `-mg_coarse_operators rediscretize`. ex19 is now `examples/ex19/{main.rs,cavity.rs}`.
- New crates: `oxpetsc-kernel` holds `Scalar`, `Dual`, `Patch`, and `PointFunction`, which build
  without the standard library on GPUs (`oxpetsc-core` re-exports them as before);
  `oxpetsc-build` compiles functions for GPUs. The GPU build needs the `nvptx64-nvidia-cuda`
  target and the `llvm-bitcode-linker` component.
- `Dual` has C layout. `Cuda::linked_function` links Rust PTX with CUDA C at run time.
- `Da::create_matrix` builds its rows directly (`CsrMat::from_rows`), and `from_rows` no longer
  copies its entries: 0.6 of the time before.
- On a communicator with a CUDA device, `Da::create_matrix` builds the matrix in CUDA memory
  (stencils of up to 125 points), and the AD Jacobian finds its entries there, so the
  Jacobian never passes through the host.

### Factors on GPUs

- Block Jacobi and additive Schwarz run in CUDA memory with ILU(0), LU, or Cholesky on their
  blocks. ILU(0) factors and solves on the device, the rows of a point together. LU and
  Cholesky factor on the host and solve on the device. `LocalPc::setup_device` sets a block
  solver up for vectors in CUDA memory; `LocalPc::setup_device_block` takes the matrix, so ILU(0)
  refactors from its values in CUDA memory without a host copy.
- `Sf::reduce_add_device` adds leaves into roots in CUDA memory, in the host's order.
  `Overlap::restrict_device` and `prolong_device` move vectors in CUDA memory.
- LU and Cholesky in CUDA memory use NVIDIA's cuDSS when `libcudss.so.1` loads at run time
  (`CUDSS_DIR`): analysis, factorization, and solves on the device. Options
  `-pc_factor_mat_solver_type cudss|faer`, `-pc_factor_cudss_deterministic`, and
  `-pc_factor_threads`; `DirectConfig` and `Direct::with_config` in code.
- Additive Schwarz keeps its subdomain matrix in CUDA memory (`Overlap::update_device`,
  `Overlap::device_matrix`).
- With faer, LU in CUDA memory orders columns by nested dissection.
- LU and Cholesky in CUDA memory by kernels of our own (`-pc_factor_mat_solver_type oxpetsc`):
  supernodal factorization and level-scheduled solves on the device over a host analysis.
  The default for both, cuDSS on request; LU pivots statically (tiny pivots raised to `sqrt(eps)` times the
  largest entry).
- Nested dissection runs on threads, with the same ordering for any thread count.
- `Matching` (oxpetsc-mat): MC64's maximum product matching with scalings. `Matched` runs ILU(0),
  Jacobi, or LU with static pivots on the matched matrix, on the host or in CUDA memory, and
  keeps the matching across setups while it suits the values. `-pc_matching none|auto|always`
  (and `-sub_pc_matching`), `auto` by default: only for weak or missing diagonal entries.
- `LocalPc::pivots`: whether a local preconditioner exchanges rows itself.
- Multigrid keeps what it built (Galerkin products, aggregates, levels below a hierarchy,
  Gauss-Seidel colorings) for two matrix patterns, so adjoints that alternate a Jacobian and
  its transpose (revolve, cams) rebuild nothing on each switch.
- BoomerAMG runs in CUDA memory when hypre is built with CUDA: setup and solves on the device,
  with hypre's GPU defaults (PMIS coarsening, l1-Jacobi). `boomeramg::Config::coarsening` and
  `smoother` are now `Option`s, `None` for the default of the memory. Settings hypre does not
  run on the GPU are refused with `Unsupported`.
- Multigrid's Gauss-Seidel runs in CUDA memory as multicolor sweeps; iteration counts may
  differ from the host's. `GaussSeidel::update` rebuilds for new values, keeping the coloring;
  `GaussSeidel::colors` gives the number of colors.
- Node-block inverses form in CUDA memory whenever the matrix's communicator has a device.
- CUDA kernels contract multiplies and adds (`--fmad=true`): faster, and results differ from
  the CPU's in rounding. `-device_mat_mult cpu_order` keeps the CPU's order of summation, no
  longer its bits.
- Device products and Jacobi steps of blocks with 8 or more entries a row on average give
  each row a group of lanes, in place of cuSPARSE or a thread a row; the dense coarse inverse
  spreads each row over a block's threads. ex62's KSPSolve takes 0.63 to 0.97 of C's time
  (0.80 to 1.21 before), ex19's multigrid solve at 769x769 0.85 of its earlier time.

### Finite elements on GPUs

- With `-device cuda`, `FeResidual` and `FeOde` evaluate residuals, AD products, and AD
  Jacobians in CUDA memory from the model compiled to PTX: `oxpetsc_build::fe_models` and
  `fe_time_models` in the build script, `load_device_kernels(device_kernels!(file))` in the
  program. One launch adds the cells' terms atomically, a lane per value or quadrature point;
  `-fe_device_assembly colors` (`SpaceBuilder::device_assembly`) runs a launch per color of
  cells that share no node, so sums repeat from run to run. `FeModel`,
  `FeTimeModel`, and their point types move to `oxpetsc-kernel` and are re-exported.
- Mixed spaces (Taylor-Hood) run on the device too.
- Field split runs in CUDA memory: `Indices` with `Vector::gather` and `Vector::scatter`,
  `CsrMat::submatrix_map` and `refill_submatrix` (submatrices refilled in place while the
  pattern stays), `CsrMat::diagonal_scale`, and `Sum` (`X + aY` kept with its pattern) for
  `selfp`.
- Device kernels from Rust and the NVRTC kernels that call them are compiled as one PTX
  module, so their loops are inlined and no longer spill registers.
- `Cuda::max_shared`. When an element's matrix does not fit in shared memory (Stokes on Q2
  hexahedra), the GPU Jacobian keeps it in global memory.
- Sparse products in CUDA memory (Galerkin products, smoothed aggregation) find their pattern
  by hashing rows in shared memory, no longer by cuSPARSE's SpGEMM, and compute values a
  block per row when rows are long. Smoothed aggregation's setup on Q2 elasticity takes 0.17
  of its earlier time.

### Time integrators and adjoints (M3)

- `Model`: a time-dependent problem `m(u) u' = stiff + nonstiff` given point by point, written
  once over `Scalar`, with parameters. It replaces PETSc's `IFunction`, `IJacobian`,
  `RHSFunction`, `RHSJacobian`, and their parameter variants.
- `Ts`: explicit RK (`1fe` to `5dp`), DIRK (`beuler`, `cn`, and PETSc's `s212` to
  `es325sal`), and ARKIMEX (`1bee` to `3`) from tableaux that users can add (`register_rk`,
  `register_dirk`, `register_arkimex`), with PETSc's `basic` step controller, and
  variable-step BDF of order 1 to 6 (`-ts_type bdf`) with PETSc's start or a DIRK start.
- Strong stability preserving methods (`-ts_type ssp`): PETSc's `rks2`, `rks3`, and `rk104`
  (`-ts_ssp_type`, `-ts_ssp_num_stages`), with adjoints.
- Discrete adjoints of every integrator from a record of each step: `ts.solve_recorded(...)`
  then `rec.adjoint(&mut lambda, &mut mu)`, with gradients for the initial state and the
  parameters. Checkpoints store every step, or follow revolve or cams under a memory limit.
- Costs: a `Cost` gives terminal terms `φ(u(T), p)` and integrands `r(t, u, p)` point by
  point, and `rec.adjoint_with_cost(&cost, ...)` returns `Σ φ + ∫ r dt`, with the integral by
  the method's own quadrature, and its gradients.
- Hessian-vector products: `rec.hessian_product(...)` and
  `rec.hessian_product_with_cost(...)` return the gradients and `H (du0, dp)`, with second
  derivatives from nested dual numbers and no Hessian code from users. `rec.tangent(...)`
  gives forward sensitivities `du(T)` in one direction. A recording can be swept any number of
  times.
- `Scalar::sin` and `Scalar::cos`, with dual numbers, and `Scalar::from_tangent`.
- `Ts::solve` and `Ts::solve_recorded` take a problem: `GridOde::new(&da, &model, params)`
  binds a grid `Model`. The `TimeProblem` and `TimeCost` traits behind them are public with
  the `unstable-problem` feature.
- `Ts::solve_monitored` calls a monitor with the problem, step, time, and state at each step;
  `Ts::time_step` returns the step size; `-ts_type euler` is forward Euler.
- `Snes::solve` takes a `NonlinearProblem`: the residual and the derivatives it offers, among
  which `-snes_jacobian (ad|fd|ad_product)` chooses. `GridResidual` binds a function given point
  by point on a grid, with every derivative by AD. `Snes::solve_grid`, the `Jacobian` enum, and
  the examples' `-jacobian` option are gone.
- A `CsrMat` clone gets its own identifier, so solvers rebuild preconditioners for it.
- `CsrMat::transpose` and `Transposer`, for repeated transposes of one sparsity pattern.
- ILU(0) factors rows with the same columns together and reuses its analysis of a pattern,
  about 2.5 times faster than before. `Csr::pattern_id` and `Csr::groups` are new.

### Testing against PETSc

- `make compare` runs PETSc's ex2, ex19, ex14, ex78, ex12, ex17, ex62, ex20adj, ex5adj,
  ex9adj, ex45, ex11, and ex29 beside their ports in 2204 configurations on 1, 2, and 4
  processes; `make compare-cuda` runs ex2 on the GPU beside PETSc's CUDA build in 108, and
  `make compare-hypre` runs ex2 with BoomerAMG beside PCHYPRE in 126.
- `scripts/bench.py` times the ports against an optimized PETSc, on the CPU, with `GPU=1`, or with
  hypre (`HYPRE=1`);
  ex12, ex17, ex45, and ex11 run on meshes it generates with Gmsh.
