# Linear solvers

`Ksp` solves `A x = b`. It combines a Krylov method (`KspType`) with a preconditioner (`PcType`).
Both are chosen from the command line, so one program tries any combination:

```sh
mpiexec -n 4 ./myprogram -ksp_type cg -pc_type asm -sub_pc_type lu -ksp_monitor
```

or in code:

```rust
# extern crate oxpetsc;
use oxpetsc::{Env, Ksp, KspType, Layout, MatBuilder, PcType, Result, Vector};

# fn main() -> Result<()> {
let env = Env::init()?;
let comm = env.world();
let n = 50;
let layout = Layout::from_global(comm, n)?;
let mut builder = MatBuilder::<f64>::square(&layout);
for row in layout.start()..layout.end() {
    builder.add(row, row, 2.0)?;
    if row > 0 { builder.add(row, row - 1, -1.0)?; }
    if row < n - 1 { builder.add(row, row + 1, -1.0)?; }
}
let a = builder.assemble()?;
let mut b = Vector::new(&layout);
b.set(1.0);

let mut ksp = Ksp::new(comm);
ksp.set_type(KspType::Cg);
ksp.set_default_pc_type(Some(PcType::Jacobi))?; // the default; -pc_type overrides it
ksp.set_rtol(1e-8)?;
ksp.set_from_options(env.options())?;
let mut x = Vector::new(&layout);
let info = ksp.solve(&a, &b, &mut x)?;
assert!(info.reason.converged());
env.finalize()
# }
```

`solve` returns a `SolveInfo` with the iteration count and the reason the solve stopped. A solve
that does not converge is not an error unless `-ksp_error_if_not_converged` is set.

## Krylov methods

`cg` for Hermitian positive definite problems, `minres` for symmetric indefinite ones (with a
positive definite preconditioner), `bcgs` (BiCGStab) for general matrices with fixed memory,
`gmres` and `fgmres` (flexible, for preconditioners that change between iterations),
`richardson` (`-ksp_richardson_scale`, default 1), and `preonly`, which applies the
preconditioner once. All of them run in CUDA memory with `-device cuda`. A direct solver is `-ksp_type preonly -pc_type lu`.

## Preconditioners

| `-pc_type` | What it is |
| --- | --- |
| `none`, `jacobi` | no preconditioning; the inverse of the diagonal |
| `ilu` | incomplete LU on one process's block, with no fill or with `-pc_factor_levels k` levels of fill (ILU(k)); on the host and in CUDA memory |
| `ilut` | incomplete LU with a drop tolerance and a cap on the fill (`-pc_ilut_tol`, `-pc_ilut_fill`), on the host; usually far fewer iterations than ILU(0) |
| `icc` | incomplete Cholesky without fill for symmetric positive definite matrices, on one process; fails on a pivot that is not positive |
| `sor` | symmetric Gauss-Seidel sweeps on each process's block (`-pc_sor_its`); multicolor in CUDA memory, so iteration counts differ from the host's |
| `bjacobi` | one block per process, each solved by `-sub_pc_type` |
| `asm` | additive Schwarz with `-pc_asm_overlap`, each subdomain solved by `-sub_pc_type` |
| `lu`, `cholesky` | sparse direct factorizations |
| `mg` | geometric multigrid on a grid, with p-multigrid and smoothed aggregation below it |
| `sa` | smoothed aggregation from the matrix and its near-null space |
| `boomeramg` | hypre's BoomerAMG (feature `hypre`) |
| `fieldsplit` | block preconditioning of a problem with named fields |
| `composite` | several preconditioners from `-pc_composite_pcs`, combined additively or multiplicatively (`-pc_composite_type`); in code, `Composite` and `Shell` (a closure as a preconditioner) |

### Direct solvers

LU and Cholesky are supernodal factorizations in nested dissection order. LU uses static pivots
raised to `sqrt(eps)` times the largest entry, so a matrix with zero diagonals needs a matching
(`-pc_matching auto`, the default for LU). A symmetric matrix factors as `L D L^T`. On many
processes they factor one block per process inside `bjacobi` or `asm`. `-pc_factor_mat_solver_type
faer` selects faer's pivoting LU instead.

### Schwarz and block Jacobi

Both factor blocks of the matrix on each process. The block solver is `-sub_pc_type`, and
`-sub_pc_precision single` runs it in single precision.

### Multigrid

`-pc_type mg` takes its hierarchy from the problem, so a grid or mesh problem has it without
further work. Smoothers are Chebyshev with Jacobi, or Gauss-Seidel; the coarse level is an LU.
The default Galerkin coarse operators are computed from parallel sparse products and kept across
setups.

## Transposed solves

`Ksp::solve_with` and the preconditioners support solves with `A^T`, for adjoints. A
preconditioner built for `A` solves with `A^T` too; multigrid reuses its hierarchy transposed.

## Null spaces

`Ksp::set_null_space` removes the null space of a singular problem, such as the pure Neumann
Laplacian, as PETSc does. `set_near_null_space` gives smoothed aggregation its modes.
