# oxpetsc

Scalable solvers for partial differential equations, written in Rust. oxpetsc covers what PETSc
does and is designed to improve on it: every precision in one build, mixed precision, memory and
thread safety from the compiler, and run-time composition of solvers from options, as in PETSc.
It is a redesign, not a port. C PETSc is the reference that oxpetsc is tested against.

The design and its decisions are in [`docs/design.md`](docs/design.md). Conventions for code, documentation,
and commits are in [`docs/conventions.md`](docs/conventions.md).

## Status

Milestone M1: distributed vectors, the star forest for communication, assembled sparse matrices,
CG and GMRES, and the Jacobi, ILU(0), and block Jacobi preconditioners, in any scalar type.
Preconditioners can run in single precision inside a double-precision solve (`-pc_precision
single`).

The `ex2` example, a port of PETSc's `src/ksp/ksp/tutorials/ex2.c`, matches PETSc in iteration
counts and error norms over 117 configurations: CG and GMRES, four preconditioners, three grids,
and 1, 2, and 4 processes (`make compare`). The residual histories agree to about 1e-11.

## Crates

| Crate | Contents |
| --- | --- |
| `oxpetsc` | re-exports the crates below |
| `oxpetsc-core` | communicators, options, errors, logging |
| `oxpetsc-vec` | layouts, distributed vectors, star forests |
| `oxpetsc-mat` | the `Operator` trait, sequential and distributed CSR matrices, assembly |
| `oxpetsc-ksp` | Krylov solvers and preconditioners |
| `oxpetsc-mpitest` | programs that check oxpetsc under `mpiexec`, and the tests that run them |

## Building

```sh
cargo build                         # with MPI, found through mpicc or MPI_PKG_CONFIG
cargo build --no-default-features   # serial, needs no system libraries
make check                          # formatting, lints, and tests, with and without MPI
make compare PETSC_DIR=... PETSC_ARCH=...   # compare ex2 with C PETSc
```

The MPI build uses the `mpi-sys` crate, which needs an MPI library and `libclang`. The tests run
the check programs under `mpiexec` with 1 to 4 processes. Set `MPIEXEC` to choose the launcher.

## A first program

```rust
use oxpetsc::{Env, ReduceOp, Result};

fn main() -> Result<()> {
    let env = Env::init()?;
    let world = env.world();
    let rtol = env.options().get_or("rtol", 1e-8)?;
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
