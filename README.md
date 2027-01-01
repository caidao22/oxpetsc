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

Read the [manual](https://caidao22.github.io/oxpetsc/) and the
[API reference](https://caidao22.github.io/oxpetsc/api/oxpetsc/).

> [!NOTE]
> oxpetsc is young research software. It covers linear and nonlinear solvers and time
> integrators with discrete adjoints on structured grids and on unstructured meshes
> (simplices, quadrilaterals, hexahedra, refined in place) with finite elements and finite
> volumes, with geometric multigrid, p-multigrid, smoothed aggregation, and field split; the
> API will change.

## Faster than C PETSc

<p align="center"><img src="docs/img/highlights.svg" width="100%" alt="Speedup over C PETSc by area: Jacobians on the GPU 14 to 50 times, finite element residuals 3.3 to 25, direct solvers on the GPU 9.6 to 24, finite element Jacobians 1.4 to 12, multigrid on refined meshes 3.3 to 9.1, finite volumes 3.6 to 7.7, p-multigrid 2.2 to 7.7, nonlinear solves on the GPU 1.8 to 5.9, ILU and Schwarz on the GPU 1.9 to 3.7, smoothed aggregation on the GPU 2.2 to 3.2, Stokes 1.6 to 2.9, Jacobians on the CPU 2.0 to 2.9, geometric multigrid on the GPU 1.8 to 2.1, Krylov solves on the CPU on par"></p>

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
- **Time stepping on the GPU.** Grid and finite element models run their implicit stages,
  adjoints, tangents, Hessian-vector products, and cost integrals on the device; checkpoints
  stay in host memory.
- **Better multigrid.** p-multigrid takes 9 to 14 iterations where GAMG takes 20 to 24, and
  smoothed aggregation sets up in a fraction of GAMG's time with no settings to tune.

Where oxpetsc is not faster, the [details](#against-c-petsc-in-detail) say so.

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

## Compose the solver at run time

<p align="center"><img src="docs/img/stack.svg" width="100%" alt="A command line chooses the Krylov method, the preconditioner, the device, and the number of processes"></p>

As in PETSc, a program builds its objects and calls `set_from_options`; the command line picks
the method, preconditioner, tolerances, monitors, and where the data lives. `-help` lists every
option the program reads, with its value and description, and `-log_view` reports time, flops,
and host-device copies per event.

## Against C PETSc in detail

<p align="center"><img src="docs/img/speed.svg" width="100%" alt="oxpetsc time divided by C PETSc time for each benchmark configuration"></p>

Each dot is one configuration: solver, grid, and process count; the white tick is the median.
`scripts/bench.py` runs them against an optimized C PETSc, and `scripts/readme_figures.py` draws
this figure from its logs.

- ex2's linear solves take 0.93 to 1.04 of C's time, and ex19's Newton solves 0.76 to 0.96,
  where oxpetsc's ILU(0) solves are faster.
- LU and Cholesky on the host are supernodal factorizations of our own, LU with static pivots (`L D L^T` when symmetric):
  setup takes 0.12 to 0.34 of C's time and solves 0.74 to 1.02 on ex2, and additive Schwarz
  with LU or Cholesky blocks applies in 0.50 to 0.76 of C's time.
- ex5adj's forward run and adjoint take 0.67 to 0.97 of C's time, and its adjoint steps 0.66
  to 1.04.
- On the GPU, the Krylov solve takes 0.73 to 0.89 of C's time with Jacobi or no preconditioner,
  and whole runs 0.80 to 0.84 (ex2, 1 process, 1000x1000 and 2000x2000, 300 iterations). With geometric
  multigrid (ex29), whole runs take 0.46 to 0.59 of C's time, the setup 0.39 to 0.54, and the
  solve 0.69 to 0.72 with V-cycles and 0.36 to 0.38 with W-cycles. Smoothed aggregation against
  GAMG on ex2: whole runs 0.31 to 0.45, setup 0.17 to 0.29, solve 0.59 to 0.63. ILU(0) and
  additive Schwarz on ex2: whole runs 0.27 to 0.53, preconditioner 0.20 to 0.46. LU and
  Cholesky by our own supernodal kernels: whole runs 0.04 to 0.10 of C's time, solves 0.07 to
  0.34, and 0.40 to 0.56 of cuDSS's. hypre's BoomerAMG on the GPU: whole runs
  0.73 to 0.80, setup 0.68 to 0.85. Multigrid with multicolor Gauss-Seidel against C's SOR
  (which runs on the CPU): whole runs 0.52 to 0.57, solves 0.07 to 0.09. ex19 with its
  residual, AD Jacobian, and matrix assembly on the GPU: whole runs 0.22 to 0.47 of C's time,
  Newton solves 0.23 to 0.37, Jacobians 0.02 to 0.07 of C's finite-difference ones; with ILU(0),
  whole runs 0.17 to 0.24. Finite elements with residuals and AD Jacobians assembled on the
  GPU: whole runs 0.05 to 0.21 of C's time on ex12 and ex17, 0.01 to 0.16 on ex45, and 0.16
  to 0.39 on ex62 (Stokes, field split); C's GAMG runs out of GPU memory on ex17's largest
  meshes, where smoothed aggregation solves in 0.6 to 2.7 s.
- On unstructured meshes (ex12, ex17, ex45), finite element residuals take 0.04 to 0.20 of C's
  time and AD Jacobians 0.08 to 0.54 of C's hand-written ones; explicit steps of the heat equation
  take 0.13 to 0.29. Rerun on the ParMETIS build: residuals 0.07 to 0.22 and AD Jacobians 0.15 to
  0.59. On quadrilaterals and hexahedra (Q1 and Q2), residuals take 0.08 to 0.30 of C's time, AD
  Jacobians 0.19 to 0.69. With the owned nodes in reverse Cuthill-McKee order (the default),
  Jacobi solves take 0.36 to 0.99 of C's time on one process (ex12; ex17 0.55 to 0.81) and 0.46 to
  1.26 on 2 and 4 (ex12 0.77 to 1.16, ex17 0.46 to 1.26; above 1.16 only on ex17's cube P1; cube
  P2 on 4 processes 1.08 to 1.11, in the diagonal block of the product).
- With finite volumes (ex11, shallow water), whole runs take 0.13 to 0.28 of C's time and
  residuals 0.06 to 0.26.
- With field split (ex62, Stokes with Schur splits), whole runs take 0.59 to 0.93 of C's time,
  AD Jacobians 0.28 to 0.43, and solves 0.66 to 1.05.
- With hypre's BoomerAMG, preconditioner setup takes 0.84 to 0.96 of C's time on ex2 (0.97 to
  1.12 on ex12 and ex17) and applications 0.98 to 1.03; whole ex2 runs take 0.65 to 0.95.
- With geometric multigrid (ex29), whole runs take 0.67 to 0.91 of C's time, preconditioner
  setup 0.57 to 1.16, and applications 0.82 to 1.17.
- Smoothed aggregation (`-pc_type sa`) has no settings to tune. Against GAMG's defaults on
  ex12 and ex17 (1, 2, and 4 processes), it sets up in 0.21 to 0.94 of GAMG's time and solves
  in 0.71 to 1.43 (above 1.15 only on 3-D P1 Poisson solves of 11 to 24 milliseconds). Against hypre's BoomerAMG it sets up in 0.27 to 0.82 and solves in 0.37
  to 1.93 (BoomerAMG takes fewer iterations on Poisson problems).
- p-multigrid (`-pc_type mg` on P2 elements: P1 below, then smoothed aggregation) takes 9 to 14
  iterations against GAMG's 20 to 24 on ex12 and ex17. It sets up in 0.06 to 0.44 of GAMG's
  time and solves in 0.41 to 0.67; against hypre's BoomerAMG it sets up in 0.19 to 0.40 and
  solves in 0.61 to 1.45. Whole runs take 0.17 to 0.45 of C's time, and 0.13 to 0.45 of
  GAMG's on Q2 quadrilaterals and hexahedra.
- With geometric multigrid on refined Gmsh meshes (`-dm_refine_hierarchy 3`, against PCMG on
  DMPlex), whole runs take 0.11 to 0.30 of C's time on ex12 and 0.15 to 0.29 on ex17, with
  setup 0.04 to 0.22 and solves 0.10 to 0.84. ex62 with the Stokes velocity on multigrid
  takes 0.34 to 0.64 of the time of C's with GAMG.
- Known gaps: on the GPU, VecMDot takes 0.98 to 1.22 times C's time and MatMult 1.13 to 1.34
  (ex2, kernel times), and ex45's short solves in 3-D up to 1.13. Multicolor Gauss-Seidel can
  take an iteration more than C's sequential SOR. On the CPU, VecNorm matches OpenBLAS and VecMDot takes 0.91 to 1.01 of C's time (AVX2 dispatch at run time, `x` in cache blocks).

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

The crate documentation of `oxpetsc-ksp`, `oxpetsc-snes`, `oxpetsc-ts`, and `oxpetsc-dm` lists
their options.

### On the GPU

The `cuda` feature adds CUDA memory (`-device cuda`). Vectors, reductions, matrix products, ghost
exchanges, and preconditioners run on the device, so Krylov solvers run with their vectors
there. CUDA is loaded at run time, so the feature builds without CUDA installed; running needs
the CUDA `lib64` directory on `LD_LIBRARY_PATH`.

- Matrix products use cuSPARSE. `-device_mat_mult cpu_order` sums each row in the CPU's order.
- Geometric multigrid and smoothed aggregation set up and cycle on the device: Galerkin
  products, transposes, interpolations, and the aggregation run there, and the cycle applies
  Chebyshev smoothing and the coarse inverse in one kernel. Gauss-Seidel smoothing is
  multicolor there.
- Block Jacobi and additive Schwarz run on the device with ILU(0), LU, or Cholesky blocks.
  ILU(0) factors and solves there, the rows of a point together. LU and Cholesky factor and
  solve there by supernodal kernels of our own, or by NVIDIA's cuDSS on request
  (`CUDSS_DIR`). ILU(0), Jacobi, and our LU, which do not exchange rows, take a matching on
  weak diagonals (`-pc_matching`), which C PETSc has only through MUMPS or SuperLU_DIST.
  Schwarz keeps its subdomain matrices on the device.
- With a hypre built with CUDA, BoomerAMG sets up and solves on the device.
- Finite element residuals, AD Jacobians, and AD products run on the device, added
  atomically in one launch (or by cell colors, for sums that repeat), from the model compiled
  to PTX (`oxpetsc_build::fe_models`; see `oxpetsc/build.rs` and
  [`fe-poisson`](oxpetsc/examples/fe-poisson)), with field split in CUDA memory.
- Time stepping (`oxpetsc-ts`) runs on the device for grid models (`oxpetsc_build::ode_models`)
  and finite element models (`fe_time_models`, with costs through `fe_time_models_with_costs`):
  implicit stages, adjoints, tangents, Hessian-vector products, parameter gradients, and cost
  integrals. On a 240,000-node finite element model (1 process), the adjoint takes 4.3 s and a
  Hessian product 8.0 s, against 8.8 s and 27.5 s on the host. A model or cost without GPU code
  runs on the host; a debug build prints one line.
- Pointwise residuals run on the device with their AD Jacobians and products, bit for bit as
  on the CPU. The residual lives in a file of its own, which the program includes as a module
  and the build script also compiles for the GPU (`oxpetsc_build::point_functions`; see
  `oxpetsc/build.rs` and [`snes-cavity`](oxpetsc/examples/snes-cavity)); this needs `rustup target add
  nvptx64-nvidia-cuda` and `rustup component add llvm-bitcode-linker`.
- With an MPI that reports CUDA support, ghost exchanges pass device buffers to MPI
  (`-gpu_aware_mpi (auto|on|off)`).
- The ranks of a host take its GPUs round-robin. With more ranks than GPUs, start NVIDIA's MPS
  (`nvidia-cuda-mps-control -d`); oxpetsc warns when it finds no MPS daemon.
- Compiled kernels are cached in `~/.cache/oxpetsc` (`OXPETSC_CACHE_DIR`; empty turns the cache
  off).
- `-log_view_gpu_time` times each kernel in the `-log_view` summary.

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

| Crate | Contents |
| --- | --- |
| `oxpetsc` | re-exports the crates below |
| `oxpetsc-core` | communicators, options, errors, logging, scalars and dual numbers, devices |
| `oxpetsc-kernel` | scalars, dual numbers, and pointwise functions, which also build for GPUs |
| `oxpetsc-build` | compiles pointwise functions for GPUs from a build script |
| `oxpetsc-vec` | layouts, distributed vectors, star forests, CUDA vectors |
| `oxpetsc-mat` | the `Operator` trait, sequential and distributed CSR matrices, assembly |
| `oxpetsc-ksp` | Krylov solvers (CG, MINRES, BiCGStab, GMRES, FGMRES, Richardson), preconditioners (Jacobi, SOR, ILU(0), IC(0)), additive Schwarz, supernodal LU and Cholesky (on faer), geometric multigrid, p-multigrid, smoothed aggregation, hypre's BoomerAMG |
| `oxpetsc-dm` | structured grids, Jacobians by automatic differentiation, unstructured meshes (simplices, quadrilaterals, hexahedra) from Gmsh and their distribution |
| `oxpetsc-snes` | Newton's method with line searches or a trust region, the `NonlinearProblem` trait |
| `oxpetsc-ts` | time integrators, models, discrete adjoints, checkpoints |
| `oxpetsc-fe` | quadrature, P1, P2, Q1, and Q2 Lagrange spaces, finite element models with AD Jacobians, time-dependent models with adjoints |
| `oxpetsc-fv` | finite volume models (fluxes and boundary states), least-squares reconstruction with limiters, AD Jacobians and adjoints |
| `oxpetsc-mpitest` | programs that check oxpetsc under `mpiexec`, and the tests that run them |

## History

The repository started as an ABI-compatible drop-in port of three PETSc C files. That code is kept
at the tag `dropin-final`.

## License

BSD 2-Clause, the same as PETSc. See [`LICENSE`](LICENSE).
