# Options

Nonlinear solver (SNES):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-snes_atol` | `real` | `1e-50` | function norm for convergence |
| `-snes_rtol` | `real` | `1e-08` | relative decrease in the function norm for convergence |
| `-snes_stol` | `real` | `1e-08` | step norm, relative to the solution norm, for convergence |
| `-snes_divergence_tolerance` | `real` | `10000` | function norm growth, relative to the initial norm, for divergence; negative for none |
| `-snes_max_it` | `int` | `50` | maximum number of Newton iterations |
| `-snes_max_funcs` | `int` | `10000` | maximum number of function evaluations |
| `-snes_max_fail` | `int` | `1` | line search failures before the solve stops |
| `-snes_max_linear_solve_fail` | `int` | `1` | linear solve failures before the solve stops |
| `-snes_ksp_ew` | `bool` | `false` | tolerance of each linear solve by Eisenstat and Walker's forcing term |
| `-snes_monitor` | `bool` | `false` | print the function norm of each iteration |
| `-snes_converged_reason` | `bool` | `false` | print why the solve stopped |
| `-snes_error_if_not_converged` | `bool` | `false` | return an error if the solve does not converge |
| `-snes_mf_operator` | `bool` | `false` | matrix-free Jacobian products, with the Jacobian matrix for the preconditioner |
| `-snes_mf` | `bool` | `false` | matrix-free Jacobian products and no Jacobian matrix |
| `-snes_jacobian` | `(ad\|fd\|ad_product)` | `ad` | which derivatives of the problem Newton's method uses |
| `-mat_mffd_type` | `(wp\|ds)` | `wp` | step rule of the matrix-free products |
| `-mat_mffd_err` | `real` | `square root of the machine epsilon` | relative error in the function, for the matrix-free step |
| `-mat_mffd_utypical` | `real` | `1` | smallest \|u . a\| relative to \|\|a\|\|_1 for the ds step |
| `-snes_type` | `(newtonls\|newtontr)` | `newtonls` | how a step is limited: a line search, or a trust region |

Trust region (SNESNEWTONTR):

| Option | Values | Default | Description |
| --- | --- | --- | --- |

Line search (SNESLineSearch):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-snes_linesearch_type` | `(bt\|basic\|none)` | `bt` | line search |
| `-snes_linesearch_order` | `int` | `3` | order of the bt interpolation: 1, 2, or 3 |
| `-snes_linesearch_alpha` | `real` | `0.0001` | fraction of the predicted decrease that bt requires |
| `-snes_linesearch_minlambda` | `real` | `1e-12` | smallest step bt tries |
| `-snes_linesearch_max_it` | `int` | `40` | maximum number of bt step reductions |
| `-snes_linesearch_damping` | `real` | `1` | the first step, or the step of basic |
| `-snes_linesearch_monitor` | `bool` | `false` | print the steps of the line search |

Finite-difference Jacobian (MatFDColoring):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-mat_fd_type` | `(wp\|ds)` | `wp` | step rule |
| `-mat_fd_coloring_err` | `real` | `square root of the machine epsilon` | relative error in the function |
| `-mat_fd_coloring_umin` | `real` | `100 times the square root of the machine epsilon` | smallest \|x_j\| for the ds step |
