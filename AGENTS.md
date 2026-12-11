# oxpetsc

oxpetsc is a Rust-native redesign of PETSc. The goal is a toolkit better than C PETSc, not a
port: C PETSc is the reference that oxpetsc is tested and benchmarked against. C API or ABI
compatibility and bit-for-bit agreement are non-goals.

Read before working:

- `docs/design.md`: design, decisions (section 14), roadmap (section 13), GPU design (section 15),
  and M1 and M2 results.
- `docs/conventions.md`: rules for code, doc comments, options, errors, and commits.
- `README.md`: crates and build commands.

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
- Do not run benchmarks at the same time as other heavy jobs, since they disturb the timing.

## Local setup

These names are specific to this machine. Remove this section before the repository is
published.

- PETSc checkout: `PETSC_DIR=/nfs/gce/projects/TSAdjoint/petsc`.
- Correctness comparisons: `PETSC_ARCH=arch-leapfrog-double-debug`.
- Timing: `PETSC_ARCH=arch-leapfrog-double-opt`, built with `-O3` and the system OpenBLAS.
- GPU comparisons and timing: `PETSC_ARCH=arch-leapfrog-cuda-opt`.

## Commands

```sh
make check                                                     # fmt, clippy, docs, tests, with and without MPI
make check-cuda                                                # GPU tests; needs the CUDA lib64 on LD_LIBRARY_PATH
make compare PETSC_DIR=... PETSC_ARCH=...                      # ex2 (144), ex19 (153), ex14 (90), ex78 (30) against C PETSc
make compare-cuda PETSC_DIR=... PETSC_ARCH=...                 # ex2 on the GPU (108) against C PETSc's CUDA build
PETSC_DIR=... PETSC_ARCH=... python3 scripts/bench.py ex2      # timing (ex2|ex19); C_OPTS adds options to the C runs only
GPU=1 PETSC_DIR=... PETSC_ARCH=... python3 scripts/bench.py ex2  # GPU timing; GPU_TIME=1 adds -log_view_gpu_time
python3 scripts/readme_figures.py                              # README figures from the bench logs
cargo test -p oxpetsc-ksp                                      # one crate
```

`make check` runs the MPI tests through `oxpetsc-mpitest` with 1 to 4 processes. `MPIEXEC`
selects the launcher.

## Status

- M0, M1, and M2 are done. ex2 matches C PETSc in 144 configurations, ex19 in 153 (27 with the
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
  KSPSolve takes 0.82 to 0.94 of C's time. Products use cuSPARSE, or the CPU's order with
  `-device_mat_mult cpu_order`. VecMDot (1.09 to 1.32) is slower than C's. NCCL reductions
  and GPU-aware MPI are left for a machine with several GPUs.
- Known gaps: VecNorm and VecMDot are up to 1.3 times slower than OpenBLAS (memory access, not
  vector width). The ex2 matrix product is up to 7 percent slower on 2 and 4 processes. In ex19,
  the ILU(0) factorization is 2.5 times slower and the function evaluation 1.4 to 1.7 times
  slower, under 4 percent of the time together.
- Not done: null spaces and the manual (design section 12). `CHANGELOG.md` records changes
  users see.
- Next: M3, time integrators with discrete adjoints from a tape of vector operations (design
  decision 10). Then M4 (GAMG or hypre, MUMPS), or step 3 of design section 15 (residuals, AD,
  and assembly on the device).
