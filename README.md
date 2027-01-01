<p align="center">
  <img src="docs/img/hero.svg" width="100%" alt="oxpetsc: PETSc's solvers, redesigned in Rust">
</p>

<p align="center">
  <a href="https://github.com/caidao22/oxpetsc/actions/workflows/check.yml"><img src="https://github.com/caidao22/oxpetsc/actions/workflows/check.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/rust-1.85%2B-ff7a3d?logo=rust" alt="Rust 1.85+">
  <img src="https://img.shields.io/badge/MPI-1%E2%80%934%20processes%20tested-a78bfa" alt="MPI">
  <img src="https://img.shields.io/badge/CUDA-optional-2dd4bf?logo=nvidia" alt="CUDA optional">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--2--Clause-60a5fa" alt="BSD-2-Clause"></a>
</p>

**oxpetsc** redesigns [PETSc](https://petsc.org), the toolkit behind many large simulation
codes, in Rust. It has PETSc's model: distributed vectors and sparse matrices, Krylov solvers and
preconditioners, Newton's method, structured grids, and solvers composed at run time from
command-line options. It is not a port or a binding. Where Rust allows a better design, oxpetsc
takes it, and C PETSc is the reference it is tested and timed against, configuration by
configuration.

It is written for simulation codes that solve sparse linear and nonlinear systems, integrate
time-dependent models, or need gradients of their results, and that should run on CPUs and
GPUs from one source. The solver, preconditioner, precision, and device are run-time options:

```sh
cargo run --release --example snes-cavity -- -da_refine 5 -snes_jacobian ad -pc_type sa -snes_monitor
cargo run --release --features cuda --example snes-cavity -- -da_refine 7 -device cuda
```

Read the [manual](https://caidao22.github.io/oxpetsc/) and the
[API reference](https://caidao22.github.io/oxpetsc/api/oxpetsc/).

> [!NOTE]
> oxpetsc is young research software. It covers linear and nonlinear solvers and time
> integrators with discrete adjoints on structured grids and on unstructured meshes
> (simplices, quadrilaterals, hexahedra, refined in place) with finite elements and finite
> volumes, with geometric multigrid, p-multigrid, smoothed aggregation, and field split; the
> API will change.

## Faster than C PETSc

<p align="center"><img src="docs/img/highlights.svg" width="100%" alt="Speedup over C PETSc by area: Jacobians on the GPU 14 to 50 times, finite element residuals 3.3 to 25, direct solvers on the GPU 9.6 to 24, finite element Jacobians 1.4 to 12, multigrid on refined meshes 3.3 to 9.1, finite volumes 3.6 to 7.7, p-multigrid 2.2 to 7.7, finite elements on the GPU 4.8 to 20, nonlinear solves on the GPU 2.1 to 5.9, ILU and Schwarz on the GPU 1.9 to 3.7, smoothed aggregation on the GPU 2.2 to 3.2, Stokes 1.6 to 2.9, Jacobians on the CPU 2.0 to 2.9, geometric multigrid on the GPU 1.8 to 2.1, Krylov solves on the CPU on par"></p>

Every number is measured against an optimized C PETSc running PETSc's own tutorials on the
same machine, with the same answers: `make compare-full` checks iteration counts and norms in
more than 3,000 configurations, on the CPU and the GPU. The speed comes from the design, not
from tuning:

- **Exact derivatives are cheaper than approximate ones.** Jacobians by automatic
  differentiation of the residual beat C's finite differences, and C's hand-written finite
  element Jacobians, without the user writing a derivative.
- **Kernels the compiler can see through.** Finite element and finite volume residuals are
  generic Rust functions inlined into the assembly loop, not callbacks through function
  pointers.
- **Whole solvers on the GPU.** Residuals, AD Jacobians, matrix assembly, multigrid setup, and
  smoothers run on the device; in ex19, C PETSc computes the Jacobian on the host and copies it.
- **Better multigrid.** p-multigrid takes 9 to 14 iterations where GAMG takes 20 to 24, and
  smoothed aggregation sets up in a fraction of GAMG's time, with defaults that adapt to the
  problem.
- **Gradients for every integrator, on the GPU.** Discrete adjoints, tangents, Hessian-vector
  products, and cost integrals come from the one model function; implicit stages run on the
  device and checkpoints stay in host memory. On 240,000 finite element nodes the adjoint takes
  4.3 s and a Hessian product 8.0 s, against 8.8 s and 27.5 s on the host.
- **Direct solvers on the GPU.** LU and Cholesky factor and solve in CUDA memory with kernels
  of our own, and a matching (`-pc_matching`) handles zero diagonals in one iteration.
- **A trust-region Newton method with one option** (`-snes_type newtontr`), which converges
  on the driven-cavity cases where C's `newtontr` does not, and GPU solves of the largest
  finite element meshes, where C's GAMG runs out of GPU memory.

The table gives the speedup over C PETSc on the same problem (2 means half the time), over 1,
2, and 4 processes; the GPU column compares with C PETSc's CUDA build. `scripts/bench.py` runs
the configurations, and [`docs/results.md`](docs/results.md) lists every one, including those
where C is ahead, with a dot plot of all of them.

| Problem | On the CPU | On the GPU |
| --- | --- | --- |
| Poisson, Krylov with ILU(0) or Jacobi | 0.96 to 1.08 | 1.19 to 1.25 |
| Poisson, geometric multigrid | 1.1 to 1.5 | 1.7 to 2.2 |
| Poisson, smoothed aggregation against GAMG | setup 1.1 to 4.8 | setup 3.4 to 5.9, whole runs 2.2 to 3.2 |
| Direct solves, LU and Cholesky | setup 2.9 to 8.3 | whole runs 9.6 to 24 |
| Driven cavity, Newton with an exact Jacobian | 1.04 to 1.3 | 2.1 to 4.5 |
| Finite elements: Poisson, elasticity, heat | residuals 3.3 to 25 | whole runs 4.8 to 100 |
| Finite elements, p-multigrid on P2 and Q2 | 2.2 to 7.7 | |
| Stokes with field split | 1.1 to 1.7 | 2.6 to 6.3 |
| Finite volumes, shallow water | 3.6 to 7.7 | |
| Gray-Scott with adjoints | 1.0 to 1.5 | |

Exact Jacobians from automatic differentiation are 2.0 to 2.9 times faster than C's
finite-difference Jacobians on the driven cavity. LU and Cholesky on the GPU use kernels of our
own and take 1.8 to 2.5 times less time than cuDSS.

## What you get over C PETSc

| | C PETSc | oxpetsc |
| --- | --- | --- |
| **Scalar types** | one per build, fixed at configure time | `f32`, `f64`, and complex in one build |
| **Mixed precision** | no general option | a single-precision preconditioner in a double-precision solve: `-pc_precision single` |
| **Jacobians** | finite differences with coloring, or written by hand | exact, by automatic differentiation of the residual you already wrote, by default |
| **Matrix-free products** | finite differences | exact, by automatic differentiation: `-snes_jacobian ad_product` |
| **Time-dependent models** | `IFunction`, `IJacobian`, `RHSFunction`, `RHSJacobian`, and their parameter Jacobians, written by hand | one function with labeled stiff and nonstiff terms; every derivative comes from it |
| **Discrete adjoints** | written by hand for each integrator | derived for every integrator, including ones users add, from a record of its vector operations |
| **CUDA** | chosen at configure time | loaded at run time; the same binary runs on the CPU or the GPU: `-device cuda` |
| **GPU and CPU results** | differ in rounding | differ in rounding, since kernels take the fastest order and contract multiply-adds; reductions repeat exactly from run to run |
| **Memory and thread safety** | run-time tools: `-malloc_debug`, valgrind | checked by the compiler |
| **Errors** | an error on one process can leave the others waiting in a collective | raised on one process, reported on all, returned as `Result` |
| **Misspelled options** | listed as unused at the end | a warning that suggests the closest known name |

## Write the residual once

<p align="center"><img src="docs/img/ad.svg" width="100%" alt="One residual function runs on f64 to give F(x), and on dual numbers to give the exact Jacobian and exact Jacobian-vector products"></p>

A residual is a function of one grid point and its neighbors, generic over the scalar type.
Run on `f64`, it gives the residual. Run on dual numbers, it gives exact derivatives, with no
source transformation, no truncation error, and no extra code, on stable Rust. Newton's method
picks the Jacobian with an option:

```sh
cargo run --release --example snes-cavity -- -da_refine 5 -snes_monitor
```

Exact Jacobians are not just more accurate; they are faster than finite differences:

<p align="center"><img src="docs/img/jacobian.svg" width="100%" alt="Jacobian time in ex19: C PETSc's finite differences, oxpetsc's finite differences, and oxpetsc's automatic differentiation"></p>

## Gradients from the same model

<p align="center"><img src="docs/img/gradients.svg" width="100%" alt="One model function feeds solve_recorded, which gives the adjoint, cost integrals, tangents, and Hessian products; on the GPU the implicit stages run on the device and checkpoints stay in host memory"></p>

A time-dependent model is one function too. It fills labeled terms of
`m(u) u' = stiff + nonstiff`; implicit, explicit, and IMEX integrators all use it, and moving a
term between `stiff` and `nonstiff` is the only change between them:

```rust
impl Model<2> for VanDerPol {
    fn eval<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
        let [y, z] = *u.center();
        eq.nonstiff = [z, S::zero()];
        eq.stiff = [S::zero(), p.global(0) * ((S::one() - y * y) * z - y)];
    }
}

// -ts_type (cn|rk|arkimex|bdf)
let mut rec = ts.solve_recorded(&da, &VanDerPol, &[mu], &mut u)?;
rec.adjoint(&mut lambda, &mut mu_grad)?;  // d u(T) / d u(0) and d u(T) / d mu
```

The adjoint is derived, not written: each step's vector operations are recorded and replayed in
reverse, so every integrator, including tableaux users register, has an exact discrete adjoint.
Costs `φ(u(T), p) + ∫ r(t, u, p) dt` are given point by point as well, and the integral is
computed with the method's own stages (`rec.adjoint_with_cost`). Hessian-vector products come
from the same record (`rec.hessian_product`), with second derivatives from nested dual numbers,
and so do forward sensitivities (`rec.tangent`).
Under a memory limit, checkpoints follow revolve or cams (`-ts_trajectory_max_cps_ram`), and every
schedule gives the same gradient to the last bit.

<p align="center"><img src="docs/img/grayscott.png" width="420" alt="Gray-Scott pattern computed by oxpetsc: rings of spots on a periodic 128 by 128 grid"></p>

The Gray-Scott pattern above is the `v` field of `ts-grayscott`, the example whose adjoint gives
the derivative of the state at the center with respect to every grid value of the initial state:

```sh
cargo run --release --example ts-grayscott -- -forwardonly -da_grid_x 128 -da_grid_y 128 \
    -ts_max_time 2000 -ts_time_step 1 -save_field state.txt
```

## Compose the solver at run time

<p align="center"><img src="docs/img/stack.svg" width="100%" alt="A command line chooses the Krylov method, the preconditioner, the device, and the number of processes"></p>

As in PETSc, a program builds its objects and calls `set_from_options`; the command line picks
the method, preconditioner, tolerances, monitors, and where the data lives. `-help` lists every
option the program reads, with its value and description, and `-log_view` reports time, flops,
and host-device copies per event.

## Designed differently

<p align="center"><img src="docs/img/traits.svg" width="100%" alt="Grid, finite element, and finite volume problems implement NonlinearProblem or TimeProblem and use the same Snes and Ts solvers"></p>

- **One residual, host and GPU.** A grid residual is compiled twice from the same file: to
  machine code for the CPU, and to PTX for the GPU by a build script, in stable Rust. There is
  no CUDA C to write for it, and the AD Jacobian and Jacobian products run on the device too.
- **Problems are traits.** Newton's method, the time integrators, and multigrid take a
  problem through a small trait. Grids (`GridResidual`), finite elements (`FeResidual`), and
  finite volumes (`FvOde`) plug into the same solvers, so the adjoints, the GPU paths, and
  multigrid reach a new discretization without new solver code.
- **Defaults that adapt, with overrides.** Smoothed aggregation picks its aggregation
  distance from the stencil, halves its threshold per level, and takes the near-null space from
  the problem. The trust radius starts from the first Newton step. `-mg_sa_threshold` and
  `-mg_sa_distance` override the first two when you know better.
- **Library options are documented, and checked.** The [options index](https://caidao22.github.io/oxpetsc/options-index.html)
  is generated from the declarations in the code, and a test fails when a table is out of date.

## Tested against PETSc

`make compare` runs PETSc's own tutorials beside their oxpetsc ports, on 1, 2, and 4 processes,
and requires the same iteration counts and matching error or function norms. With multigrid
on refined meshes, oxpetsc may take fewer linear iterations than C. By default it runs a quick
tier, which covers each configuration once on some grid and process count, in about 3 minutes;
`make compare-full` runs all of them.

| Example (PETSc tutorial) | Problem | Configurations | What matches |
| --- | --- | ---: | --- |
| [`ksp-poisson`](oxpetsc/examples/ksp-poisson.rs) (`ex2`) | Poisson, linear solve | 225 on the CPU, 189 on the GPU, 126 with hypre's BoomerAMG, 108 with BoomerAMG on the GPU | iterations; error norms; residual histories to about 1e-11 |
| [`snes-cavity`](oxpetsc/examples/snes-cavity/main.rs) (`ex19`) | driven cavity, Newton | 324 on the CPU, 162 on the GPU | Newton, linear, and line search steps, with finite-difference, AD, and matrix-free Jacobians, and with multigrid (Galerkin or rediscretized coarse Jacobians) |
| [`snes-bratu-3d`](oxpetsc/examples/snes-bratu-3d.rs) (`ex14`) | Bratu problem in 3-D | 90 | all steps, with exact, finite-difference, AD, and matrix-free Jacobians |
| [`snes-periodic-1d`](oxpetsc/examples/snes-periodic-1d.rs) (`ex78`) | `u'' = f` on a periodic 1-D grid | 30 | all steps; periodic coupling and colorings |
| [`ts-vanderpol`](oxpetsc/examples/ts-vanderpol.rs) (`ex20adj`) | van der Pol, sensitivities | 29 | time steps, including adaptive RK and ARKIMEX; gradients for the initial state and `mu`, with every checkpoint schedule |
| [`ts-grayscott`](oxpetsc/examples/ts-grayscott/main.rs) (`ex5adj`) | Gray-Scott on a periodic 2-D grid | 69 | time steps, including adaptive DIRK and BDF and multigrid stage solves; the gradient for the initial state at every grid point |
| [`ts-generator`](oxpetsc/examples/ts-generator.rs) (`ex9adj`) | generator swing equation with a fault | 14 | an integral cost and its gradients for the initial state and a parameter |
| [`fe-poisson`](oxpetsc/examples/fe-poisson/main.rs) (`ex12`) | Poisson on unstructured meshes, P1, P2, Q1, and Q2 | 447 | Newton and linear steps, also with multigrid on refined meshes; error and residual at the exact solution |
| [`fe-elasticity`](oxpetsc/examples/fe-elasticity/main.rs) (`ex17`) | linear elasticity on unstructured meshes | 332 | linear steps, also with multigrid on refined meshes; error, residual, and Taylor test at the exact solution |
| [`fe-stokes`](oxpetsc/examples/fe-stokes/main.rs) (`ex62`) | Stokes with Taylor-Hood P2-P1 and Q2-Q1, field split | 255 | Newton and linear steps with additive, multiplicative, and Schur splits, and the velocity by multigrid on refined meshes; each field's error and the residual at the exact solution |
| [`fe-heat`](oxpetsc/examples/fe-heat/main.rs) (`ex45`) | heat equation on unstructured meshes | 344 | time steps with implicit and explicit methods, lumped and consistent mass; errors at each step |
| [`fv-advection`](oxpetsc/examples/fv-advection.rs) (`ex11`) | finite volumes: advection and shallow water | 192 | SSP time steps with upwind and limited least-squares reconstruction; the range and integral of each functional at every step |
| [`ksp-multigrid`](oxpetsc/examples/ksp-multigrid.rs) (`ex29`) | variable-coefficient Poisson, geometric multigrid | 252 on the CPU and the GPU | iterations; residual histories to 12 digits, V- and W-cycles, Chebyshev and Gauss-Seidel, Galerkin and rediscretized coarse operators, Neumann conditions with a null space |

## Quick start

```sh
git clone https://github.com/caidao22/oxpetsc && cd oxpetsc
cargo run --release --no-default-features --example ksp-poisson -- -ksp_type cg -pc_type jacobi -ksp_monitor
```

`--no-default-features` builds without MPI and needs no system libraries; it also leaves out the
sparse direct solvers (`-pc_type (lu|cholesky)`, built on the pure-Rust faer crate), which
`--features oxpetsc/faer` adds back. `--features oxpetsc/hypre` adds hypre's BoomerAMG
(`-pc_type boomeramg`) from the hypre 2.33 or later installation in `HYPRE_DIR`, whose `lib`
must be on `LD_LIBRARY_PATH` at run time (BoomerAMG in `f32` needs one built with
`-DHYPRE_ENABLE_MIXED_PRECISION=ON`). The default build uses MPI, found through `mpicc` or
`MPI_PKG_CONFIG`, and needs `libclang`:

```sh
cargo build --release --example snes-cavity
mpiexec -n 4 target/release/examples/snes-cavity -da_refine 6 -log_view
```

To use oxpetsc in your own crate (it is not on crates.io yet):

```toml
[dependencies]
oxpetsc = { git = "https://github.com/caidao22/oxpetsc" }               # with MPI
# oxpetsc = { git = "...", default-features = false }                 # serial
# oxpetsc = { git = "...", features = ["cuda"] }                      # with CUDA
```

### A first program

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
`OXPETSC_OPTIONS` environment variable. At the end, oxpetsc warns about options that were never
read; `-options_left false` turns the warning off.

### Solving a linear system

[`oxpetsc/examples/ksp-poisson.rs`](oxpetsc/examples/ksp-poisson.rs) is the complete program. Its core:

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

The [options index](https://caidao22.github.io/oxpetsc/options-index.html) lists every option
the library reads.

### On the GPU

The `cuda` feature adds CUDA memory (`-device cuda`). CUDA is loaded at run time, so the feature
builds without CUDA installed; running needs the CUDA `lib64` directory on `LD_LIBRARY_PATH`.
Vectors, reductions, matrix products, and ghost exchanges live on the device, and so do these
components:

- Krylov solvers, with Jacobi, ILU(0), additive Schwarz, and LU or Cholesky blocks; LU and
  Cholesky use supernodal kernels of our own, or NVIDIA's cuDSS on request (`CUDSS_DIR`).
  A matching (`-pc_matching`) handles weak diagonals; C PETSc offers one only through MUMPS or
  SuperLU_DIST.
- Geometric multigrid, p-multigrid, and smoothed aggregation: setup and cycle, including
  multicolor Gauss-Seidel. BoomerAMG runs on the device when hypre is built with CUDA.
- Grid and finite element residuals, AD Jacobians, AD products, and matrix assembly, compiled
  to PTX from the same model. A grid residual lives in a file of its own, which the program
  includes as a module and the build script also compiles for the GPU
  (`oxpetsc_build::point_functions`; see `oxpetsc/build.rs` and
  [`snes-cavity`](oxpetsc/examples/snes-cavity)). This needs `rustup target add
  nvptx64-nvidia-cuda` and `rustup component add llvm-bitcode-linker`.
- Time stepping: implicit stages, adjoints, tangents, Hessian-vector products, and cost
  integrals, for grid models (`oxpetsc_build::ode_models`) and finite element models
  (`fe_time_models`). A model or cost without GPU code runs on the host; a debug build prints
  one line.

Further settings: `-gpu_aware_mpi (auto|on|off)` passes device buffers to MPI when it reports
CUDA support, `-device_mat_mult cpu_order` sums each row in the CPU's order, and
`-log_view_gpu_time` times each kernel. The ranks of a host take its GPUs round-robin; with more
ranks than GPUs, start NVIDIA's MPS (`nvidia-cuda-mps-control -d`), and oxpetsc warns if it finds
none. Compiled kernels are cached in `~/.cache/oxpetsc` (`OXPETSC_CACHE_DIR`; empty disables it).
The [GPU chapter](https://caidao22.github.io/oxpetsc/gpus.html) of the manual has the details.

## Roadmap

```mermaid
flowchart LR
  M0["M0 · core<br/>MPI, options, errors, logging"] --> M1["M1 · linear solvers<br/>vectors, matrices, KSP, PC"]
  M1 --> M2["M2 · nonlinear solvers<br/>grids, Newton, AD Jacobians"]
  M2 --> G1["G1 · GPU-ready CPU<br/>fused ops, pointwise residuals"]
  G1 --> G2["G2 · CUDA backend<br/>vectors, cuSPARSE, Jacobi"]
  G2 --> M3["M3 · time integrators<br/>with discrete adjoints"]
  G2 --> G3["G3 · GPU multigrid, residuals,<br/>AD, assembly"]
  M3 --> M4["M4 · direct solvers,<br/>unstructured meshes"]
  M4 --> M5["M5 · multigrid, hypre,<br/>more cells, finite volumes"]
  classDef done fill:#2dd4bf,stroke:#0f766e,color:#0b1020
  classDef next fill:#fbbf24,stroke:#b45309,color:#0b1020
  class M0,M1,M2,G1,G2,G3,M3,M4 done
  class M5 next
```

The design, its decisions, and the GPU plan are in [`docs/design.md`](docs/design.md).
Conventions for code, documentation, and commits are in
[`docs/conventions.md`](docs/conventions.md).
User-visible changes are in [`CHANGELOG.md`](CHANGELOG.md).

## Building and testing

```sh
make check                                      # formatting, lints, docs, and tests, with and without MPI
make check-cuda                                 # tests that need a CUDA GPU
make docs                                       # the manual in book/: tests its code blocks (needs mdbook), builds book/book
make compare PETSC_DIR=... PETSC_ARCH=...       # ex2, ex19, ex14, ex78, ex12, ex17, ex62, ex45, ex11, ex29, and the TS adjoint examples against C PETSc (quick tier)
make compare-full PETSC_DIR=... PETSC_ARCH=...  # every configuration; JOBS caps the processes at once
make compare-cuda PETSC_DIR=... PETSC_ARCH=...  # ex2, ex29, and ex19 on the GPU against C PETSc's CUDA build
make compare-hypre PETSC_DIR=... PETSC_ARCH=... # ex2 with BoomerAMG against C PETSc's PCHYPRE
make compare-cuda-hypre PETSC_DIR=... PETSC_ARCH=...  # the same with hypre on the GPU
python3 scripts/bench.py ex2                    # timing against C PETSc (also ex19, ex5adj, ex29, ex11, ex12, ex17, ex45, ex62; GPU=1, HYPRE=1)
python3 scripts/readme_figures.py               # the figures in this README, from the bench logs
```

The tests run the check programs under `mpiexec` with 1 to 4 processes; `MPIEXEC` chooses the
launcher. `.cargo/config.toml` aligns loops to 64 bytes on x86-64 and AArch64, so timings do not
shift with unrelated code changes. A program that uses oxpetsc can set the same flag:
`RUSTFLAGS="-C llvm-args=-align-loops=64"`.

The crates and their contents are listed in the [API reference](https://caidao22.github.io/oxpetsc/api/oxpetsc/).

## License

BSD 2-Clause, the same as PETSc. See [`LICENSE`](LICENSE).
