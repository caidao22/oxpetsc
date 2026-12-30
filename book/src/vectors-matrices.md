# Vectors and matrices

## Layouts

A `Layout` says how the rows of a distributed object are split over the processes of a
communicator. Each process owns the contiguous range `layout.start()..layout.end()`. Vectors and
matrices that share a layout are compatible.

```rust
# extern crate oxpetsc;
use oxpetsc::{Env, Layout, Result};

# fn main() -> Result<()> {
let env = Env::init()?;
let layout = Layout::from_global(env.world(), 100)?;
// On one process, the range is 0..100; on four, 0..25, 25..50, and so on.
assert!(layout.end() - layout.start() <= 100);
env.finalize()
# }
```

## Vectors

`Vector<T>` holds the owned entries of a distributed vector. The scalar `T` is `f64`, `f32`, or a
complex type. The operations are PETSc's: `set`, `scale`, `axpy`, `aypx`, `axpby`, `waxpy`,
`pointwise_mult`, `dot`, `norm`, and `maxpy` and `mdot` for several vectors at once (one
reduction instead of several). Reductions are collective.

```rust
# extern crate oxpetsc;
use oxpetsc::{Env, Layout, NormType, Result, Vector};

# fn main() -> Result<()> {
let env = Env::init()?;
let layout = Layout::from_global(env.world(), 10)?;
let mut x = Vector::<f64>::new(&layout);
x.set(3.0);
let mut y = x.duplicate();
y.set(1.0);
y.axpy(2.0, &x)?;                  // y = y + 2 x = 7
assert_eq!(y.norm(NormType::Infinity)?, 7.0);
assert_eq!(y.dot(&x)?, 210.0);     // ten entries of 7 * 3
env.finalize()
# }
```

`as_slice` and `as_mut_slice` give the owned entries as a slice, so loops over them are plain
Rust.

## Matrices

Assemble a matrix with a `MatBuilder`. Each process adds entries to its own rows; `assemble`
sorts them, sums duplicates, and builds the sparse matrix with the communication for products.

```rust
# extern crate oxpetsc;
use oxpetsc::{Env, Layout, MatBuilder, Result, Vector};

# fn main() -> Result<()> {
let env = Env::init()?;
let n = 10;
let layout = Layout::from_global(env.world(), n)?;
let mut builder = MatBuilder::<f64>::square(&layout);
for row in layout.start()..layout.end() {
    builder.add(row, row, 2.0)?;
    if row > 0 { builder.add(row, row - 1, -1.0)?; }
    if row < n - 1 { builder.add(row, row + 1, -1.0)?; }
}
let a = builder.assemble()?;

let mut x = Vector::new(&layout);
x.set(1.0);
let mut y = Vector::new(&layout);
a.mult(&x, &mut y)?;
# env.finalize()
# }
```

Matrices that come from a grid (`Da`) or a mesh are created for you, with their patterns known.
A matrix keeps its pattern across assemblies, so later setups of a solver recompute values only.

## Dense matrices

`DenseMat` holds a matrix that is dense: each process stores its rows in every column. It suits
small and medium sizes, such as a Schur complement, a reduced model, or a coarse operator.
Products gather the whole vector. `lu` factors the matrix by partial pivoting, and the factors
solve for any number of right-hand sides. With `-device cuda` the products and the factorization
run on the GPU (cuSOLVER), and the matrix is copied there on first use.

`transpose` returns the transposed matrix, and `matmul` the product of two dense matrices, each
as a new `DenseMat` (rows laid out like the first operand's rows, columns like the second's).
`matmul` passes the second matrix's row blocks around the processes, so none holds it whole, and with `-device cuda` it runs on the GPU
and leaves the result there. The factors from `lu` also solve for a whole matrix of right-hand
sides with `solve_mat`, which returns the solutions as a `DenseMat`; on the GPU that is one
cuSOLVER call for all columns.

```rust
# extern crate oxpetsc;
use oxpetsc::{DenseMat, Env, Layout, Operator, Result, Vector};

# fn main() -> Result<()> {
let env = Env::init()?;
let layout = Layout::from_global(env.world(), 4)?;
// The entry (i, j) is given by a function of the global indices.
let a = DenseMat::<f64>::from_fn(&layout, &layout, |i, j| {
    if i == j { 4.0 } else { 1.0 / (1.0 + i.abs_diff(j) as f64) }
})?;
let mut b = Vector::new(&layout);
b.set(1.0);
let mut x = Vector::new(&layout);
a.lu()?.solve(&b, &mut x)?;
let mut r = Vector::new(&layout);
a.apply(&x, &mut r)?;
# env.finalize()
# }
```

## Precision

Vectors and matrices are generic in the scalar, so a program runs in single precision by
choosing `f32`. A preconditioner can run in single precision inside a double precision solve:
`-pc_precision single`.
