# Options

Krylov solver (KSP):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-ksp_type` | `(cg\|gmres\|fgmres)` | `gmres` | Krylov method |
| `-ksp_rtol` | `real` | `1e-05` | relative decrease in the residual norm for convergence |
| `-ksp_atol` | `real` | `1e-50` | residual norm for convergence |
| `-ksp_divtol` | `real` | `100000` | residual norm growth, relative to the initial norm, for divergence |
| `-ksp_max_it` | `int` | `10000` | maximum number of iterations |
| `-ksp_gmres_restart` | `int` | `30` | GMRES and FGMRES iterations before a restart |
| `-ksp_initial_guess_nonzero` | `bool` | `false` | start from the given x instead of zero |
| `-ksp_error_if_not_converged` | `bool` | `false` | return an error if the solve does not converge |
| `-ksp_monitor` | `bool` | `false` | print the residual norm of each iteration |
| `-ksp_converged_reason` | `bool` | `false` | print why the solve stopped |

Preconditioner (PC):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-pc_type` | `(none\|jacobi\|ilu\|bjacobi\|lu\|cholesky)` | `ilu on one process, bjacobi on more` | preconditioner |
| `-pc_precision` | `(same\|single)` | `same` | precision of the preconditioner inside the solve |
| `-sub_pc_type` | `(none\|jacobi\|ilu\|bjacobi\|lu\|cholesky)` | `ilu` | block preconditioner of bjacobi |
| `-sub_pc_precision` | `(same\|single)` | `the -pc_precision value` | precision of the block preconditioner |
