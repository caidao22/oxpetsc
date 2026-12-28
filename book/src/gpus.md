# GPUs

oxpetsc runs on NVIDIA GPUs through the `cuda` feature. The device belongs to the communicator,
so the program does not change. Choose the memory space of vectors and matrices at run time:

```sh
mpiexec -n 2 ./ex2 -device cuda -ksp_type cg -pc_type jacobi
```

Vectors and matrices then live in CUDA memory, and the Krylov methods, matrix products, and the
preconditioners listed below run there. Data moves to the host only when the program asks for it
(`host_view`, `host_view_mut`).

## What runs on the device

| Part | On the GPU |
|---|---|
| Vectors, products, reductions | yes; products use cuSPARSE, or the CPU's order with `-device_mat_mult cpu_order` |
| Jacobi, block Jacobi, Schwarz | yes, with ILU(0), LU, or Cholesky blocks |
| Sparse LU and Cholesky | yes, supernodal kernels of our own (`-pc_factor_mat_solver_type oxpetsc`, the default); cuDSS on request |
| Multigrid and smoothed aggregation | yes: setup, Galerkin products, and the cycle |
| BoomerAMG | through hypre's CUDA path |
| Residuals and Jacobians | yes: grid residuals and finite element residuals, with Jacobians by automatic differentiation |
| Finite volumes | no, on the host |

## Residuals on the device

A residual written as a `PointFunction` or `FeModel` is stable Rust. The build script
(`oxpetsc-build`) compiles the file that holds it to PTX, and the program loads it with
`load_device_kernels(device_kernels!(file))`. The same source runs on the host. See
`oxpetsc/examples/snes-cavity` for a complete program.

## Options

| Option | Meaning |
|---|---|
| `-device host\|cuda` | memory space of vectors and matrices |
| `-gpu_aware_mpi auto\|on\|off` | pass device buffers to MPI (default `auto`: when MPI reports CUDA support) |
| `-device_mat_mult library\|cpu_order` | kernel of matrix products |
| `-fe_device_assembly atomic\|colors` | finite element assembly by atomic adds, or by colors for the same sums on every run |
| `-ts_cost_device auto\|require` | a finite element cost without GPU code: warn and use the host (`auto`), or an error |
| `-log_view_gpu_time` | time each kernel in the `-log_view` summary |

The default for GPU assembly sums in whatever order the threads arrive, so floating-point results
can differ in the last digits between runs. Use `-fe_device_assembly colors` for repeatable sums.

Build and test with the CUDA library directory on `LD_LIBRARY_PATH`, using `make check-cuda`.
