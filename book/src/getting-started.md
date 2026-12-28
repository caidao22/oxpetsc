# Getting started

Add the crate to `Cargo.toml` (from a checkout of the repository):

```toml
[dependencies]
oxpetsc = { path = "oxpetsc" }
```

MPI is a default feature. Use `default-features = false` for a build without MPI.

## A first solve

This program assembles the five-point Laplacian on a grid and solves it with the default
solver. It is `oxpetsc/examples/ksp-poisson.rs`, shortened.

```rust
# extern crate oxpetsc;
use oxpetsc::{Env, Ksp, Layout, MatBuilder, NormType, Result, Vector};

# fn main() -> Result<()> {
let env = Env::init()?;
let comm = env.world();
let (m, n) = (8, 7);

// Rows are split over the processes of the communicator.
let layout = Layout::from_global(comm, m * n)?;
let mut builder = MatBuilder::<f64>::square(&layout);
for row in layout.start()..layout.end() {
    let (i, j) = (row / n, row % n);
    if i > 0 { builder.add(row, row - n, -1.0)?; }
    if i < m - 1 { builder.add(row, row + n, -1.0)?; }
    if j > 0 { builder.add(row, row - 1, -1.0)?; }
    if j < n - 1 { builder.add(row, row + 1, -1.0)?; }
    builder.add(row, row, 4.0)?;
}
let a = builder.assemble()?;

// The right-hand side is A times the vector of ones, so the solution is all ones.
let mut ones = Vector::new(&layout);
ones.set(1.0);
let mut b = Vector::new(&layout);
a.mult(&ones, &mut b)?;

let mut ksp = Ksp::new(comm);
ksp.set_rtol(1e-10)?;
ksp.set_from_options(env.options())?;
let mut x = Vector::new(&layout);
let info = ksp.solve(&a, &b, &mut x)?;

x.axpy(-1.0, &ones)?;
assert!(x.norm(NormType::Two)? < 1e-8);
assert!(info.reason.converged());
env.finalize()
# }
```

## Running in parallel

Run any program under the MPI launcher. The solver reads its options from the command line:

```sh
mpiexec -n 4 ./target/release/examples/ksp-poisson -m 200 -n 200 -ksp_type cg -pc_type asm -ksp_monitor
```

Build in release mode (`cargo build --release`) for any measurement. Debug builds are many
times slower.
