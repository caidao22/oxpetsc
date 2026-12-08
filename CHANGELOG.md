# Changelog

Changes that users see. oxpetsc has not had a release yet.

## Unreleased

### Core (M0)

- Communicators over MPI, or serial without system libraries (`--no-default-features`).
- An options database read from the command line and `OXPETSC_OPTIONS`. `-help` lists each
  option as it is read, and unused options get a warning with the closest known name.
- Errors with kinds, raised on one process and reported on all as `Remote`.
- `-log_view`: time, flops, and counts per event, reduced over processes.
- Scalars in single, double, and complex precision in one build, and dual numbers.

### Linear solvers (M1)

- Layouts, distributed vectors, and star forests for ghost communication.
- Distributed CSR matrices, assembled from entries given on any process without preallocation.
- CG, GMRES, and FGMRES; no preconditioner, Jacobi, ILU(0), and block Jacobi.
- Preconditioners in single precision inside a double-precision solve (`-pc_precision single`).

### Nonlinear solvers (M2)

- Structured grids in 1, 2, and 3 dimensions with periodic boundaries.
- Newton's method with line searches, and matrix-free Newton.
- Jacobians by finite differences with coloring, or by automatic differentiation of a residual
  written once over `Scalar`; exact matrix-free products by AD.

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

### Testing against PETSc

- `make compare` runs PETSc's ex2, ex19, ex14, and ex78 beside their ports in 417
  configurations on 1, 2, and 4 processes; `make compare-cuda` runs ex2 on the GPU beside PETSc's
  CUDA build in 108.
- `scripts/bench.py` times the ports against an optimized PETSc, on the CPU or with `GPU=1`.
