# oxpetsc

Scalable solvers for partial differential equations, written in Rust. oxpetsc covers what PETSc
does and is designed to improve on it: every precision in one build, mixed precision, memory and
thread safety from the compiler, and run-time composition of solvers from options, as in PETSc.
It is a redesign, not a port. C PETSc is the reference that oxpetsc is tested against.

The design and its decisions are in [`docs/design.md`](docs/design.md).

## Status

Milestone M0: `oxpetsc-core` provides communicators (MPI and serial), the options database,
errors, and performance logging. Vectors, matrices, and solvers come in M1.

## Crates

| Crate | Contents |
| --- | --- |
| `oxpetsc` | re-exports the crates below |
| `oxpetsc-core` | communicators, options, errors, logging |
| `oxpetsc-mpitest` | programs that check oxpetsc under `mpiexec`, and the tests that run them |

## Building

```sh
cargo build                         # with MPI, found through mpicc or MPI_PKG_CONFIG
cargo build --no-default-features   # serial, needs no system libraries
make check                          # formatting, lints, and tests, with and without MPI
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

## History

The repository started as an ABI-compatible drop-in port of three PETSc C files. That code is kept
at the tag `dropin-final`.

## License

BSD 2-Clause, the same as PETSc. See `LICENSE`.
