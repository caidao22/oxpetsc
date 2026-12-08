# oxpetsc

Scalable solvers for partial differential equations, written in Rust. oxpetsc covers what PETSc
does and is designed to improve on it: every precision in one build, mixed precision, memory and
thread safety from the compiler, and run-time composition of solvers from options, as in PETSc.
It is a redesign, not a port. C PETSc is the reference that oxpetsc is tested against.

The design and its decisions are in [`docs/design.md`](docs/design.md). Conventions for code, documentation,
and commits are in [`docs/conventions.md`](docs/conventions.md).

## Status

Milestone M2: distributed vectors, the star forest for communication, assembled sparse matrices,
CG, GMRES, and FGMRES, the Jacobi, ILU(0), and block Jacobi preconditioners, structured grids in
1, 2, and 3 dimensions with periodic boundaries, Jacobians by finite differences with coloring or
by automatic differentiation, and Newton's method with line searches or matrix-free, in any scalar
type. Residuals are given point by point, so they can later run on GPUs. A residual written once
over `Scalar` also runs on dual numbers, which gives its exact Jacobian and exact matrix-free
products on stable Rust. Preconditioners can run in single precision inside a double-precision
solve (`-pc_precision single`). The CUDA backend (G2) runs vectors, matrix products, and Jacobi
on a GPU (`-device cuda`), and ex2 matches C PETSc's CUDA build in 108 configurations.

`make compare` runs four PETSc tutorials beside their ports on 1, 2, and 4 processes:

- `ex2` (`src/ksp/ksp/tutorials/ex2.c`), a linear solve, matches PETSc in iteration counts and
  error norms over 144 configurations. The residual histories agree to about 1e-11.
- `ex19` (`src/snes/tutorials/ex19.c`), the nonlinear driven cavity, matches PETSc in Newton,
  linear, and line search steps over 108 configurations, matrix-free ones included. The function
  norms agree to about 1e-7. With its exact Jacobian by AD (`-jacobian ad`), the steps still match
  C's finite-difference runs in 27 more configurations, and with exact matrix-free products by AD
  (`-jacobian ad_product`) C's `-snes_mf` runs in 18 more.
- `ex14` (`src/snes/tutorials/ex14.c`), the Bratu problem in 3-D, matches in 90 configurations.
- `ex78` (`src/snes/tutorials/ex78.c`), a periodic problem in 1-D, matches in 30 configurations.

Both run in 0.78 to 1.04 of the time of an optimized C PETSc (`scripts/bench.py`). The AD
Jacobian of ex19 takes about half the time of C's finite-difference Jacobian.

## Crates

| Crate | Contents |
| --- | --- |
| `oxpetsc` | re-exports the crates below |
| `oxpetsc-core` | communicators, options, errors, logging, scalars and dual numbers |
| `oxpetsc-vec` | layouts, distributed vectors, star forests |
| `oxpetsc-mat` | the `Operator` trait, sequential and distributed CSR matrices, assembly |
| `oxpetsc-ksp` | Krylov solvers and preconditioners |
| `oxpetsc-dm` | structured grids, Jacobians by automatic differentiation |
| `oxpetsc-snes` | Newton's method and line searches |
| `oxpetsc-mpitest` | programs that check oxpetsc under `mpiexec`, and the tests that run them |

## Building

```sh
cargo build                         # with MPI, found through mpicc or MPI_PKG_CONFIG
cargo build --no-default-features   # serial, needs no system libraries
make check                          # formatting, lints, and tests, with and without MPI
make check-cuda                     # tests that need a CUDA GPU
make compare PETSC_DIR=... PETSC_ARCH=...   # compare ex2, ex19, ex14, and ex78 with C PETSc
make compare-cuda PETSC_DIR=... PETSC_ARCH=...  # compare ex2 on the GPU with C PETSc's CUDA build
```

The MPI build uses the `mpi-sys` crate, which needs an MPI library and `libclang`. The tests run
the check programs under `mpiexec` with 1 to 4 processes. Set `MPIEXEC` to choose the launcher.

`.cargo/config.toml` aligns loops to 64 bytes on x86-64 and AArch64, so timings do not shift
with unrelated code changes. A program that uses oxpetsc as a dependency can set the same flag:
`RUSTFLAGS="-C llvm-args=-align-loops=64"`.

The `cuda` feature adds CUDA memory (`-device cuda`). It loads the CUDA driver and NVRTC at run
time, so it builds without CUDA installed. Running needs the CUDA `lib64` directory on
`LD_LIBRARY_PATH`. The ranks of a host take its GPUs round-robin. With more ranks than GPUs,
start NVIDIA's MPS (`nvidia-cuda-mps-control -d`) so that ranks sharing a GPU run their kernels
concurrently; oxpetsc warns when it finds no MPS daemon. Compiled kernels are cached in
`~/.cache/oxpetsc` (`OXPETSC_CACHE_DIR`; empty turns the cache off). `-log_view_gpu_time` times
each GPU kernel in the `-log_view` summary. Matrix products use cuSPARSE; `-device_mat_mult
cpu_order` sums each row in the CPU's order instead, so products match host runs bit for bit.

## A first program

```rust
use oxpetsc::{Env, ReduceOp, Result};

fn main() -> Result<()> {
    let env = Env::init()?;
    let world = env.world();
    let rtol = env.options().read("rtol", 1e-8, "relative tolerance")?;
    let n = world.all_reduce(1_u64, ReduceOp::Sum)?;
    if world.rank() == 0 {
        println!("{n} processes, rtol {rtol}");
    }
    env.finalize()
}
```

Run it with `mpiexec -n 4 ./program -rtol 1e-6 -log_view`. Options also come from the
`OXPETSC_OPTIONS` environment variable. `-help` lists each option as the program reads it, with
its value and description. At the end, oxpetsc warns about options that were never read and
suggests the closest known one; `-options_left false` turns the warning off. `-device
(host|separate|cuda)` chooses where vectors and matrices live. The crate
documentation of `oxpetsc-ksp`, `oxpetsc-snes`, and `oxpetsc-dm` lists their options.

## Solving a linear system

`oxpetsc/examples/ex2.rs` is the complete program. Its core:

```rust
let layout = Layout::from_global(comm, m * n)?;
let mut builder = MatBuilder::<f64>::square(&layout);
for row in layout.start()..layout.end() {
    builder.add(row, row, 4.0)?;
    // ... the other stencil entries; any process may add any entry
}
let a = builder.assemble()?;
let mut ksp = Ksp::new(comm);
ksp.set_from_options(env.options())?;
let info = ksp.solve(&a, &b, &mut x)?;
```

Run it with `cargo run --example ex2 -- -ksp_type cg -pc_type jacobi -ksp_monitor`.

## History

The repository started as an ABI-compatible drop-in port of three PETSc C files. That code is kept
at the tag `dropin-final`.

## License

BSD 2-Clause, the same as PETSc. See `LICENSE`.
