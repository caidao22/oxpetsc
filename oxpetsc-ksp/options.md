# Options

Krylov solver (KSP):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-ksp_type` | `(cg\|bcgs\|minres\|richardson\|gmres\|fgmres\|preonly)` | `gmres` | Krylov method |
| `-ksp_rtol` | `real` | `1e-05` | relative decrease in the residual norm for convergence |
| `-ksp_atol` | `real` | `1e-50` | residual norm for convergence |
| `-ksp_divtol` | `real` | `100000` | residual norm growth, relative to the initial norm, for divergence |
| `-ksp_max_it` | `int` | `10000` | maximum number of iterations |
| `-ksp_gmres_restart` | `int` | `30` | GMRES and FGMRES iterations before a restart |
| `-ksp_richardson_scale` | `real` | `1` | the scale of Richardson iterations |
| `-ksp_initial_guess_nonzero` | `bool` | `false` | start from the given x instead of zero |
| `-ksp_error_if_not_converged` | `bool` | `false` | return an error if the solve does not converge |
| `-ksp_monitor` | `bool` | `false` | print the residual norm of each iteration |
| `-ksp_converged_reason` | `bool` | `false` | print why the solve stopped |

Preconditioner (PC):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-pc_type` | `(none\|jacobi\|sor\|icc\|ilu\|ilut\|bjacobi\|asm\|lu\|cholesky\|boomeramg\|mg\|sa\|fieldsplit\|composite)` | `ilu on one process, bjacobi on more` | preconditioner |
| `-pc_precision` | `(same\|single)` | `same` | precision of the preconditioner inside the solve |
| `-sub_pc_type` | `(none\|jacobi\|sor\|icc\|ilu\|ilut\|bjacobi\|asm\|lu\|cholesky\|boomeramg\|mg\|sa\|fieldsplit\|composite)` | `ilu` | block preconditioner of bjacobi and asm |
| `-sub_pc_precision` | `(same\|single)` | `the -pc_precision value` | precision of the block preconditioner |
| `-pc_matching` | `(none\|auto\|always)` | `auto` | row permutation to a large diagonal for ilu, jacobi, and lu without pivoting |
| `-sub_pc_matching` | `(none\|auto\|always)` | `the -pc_matching value` | row permutation of the block preconditioner |

BoomerAMG:

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-boomeramg_cycle` | `(v\|w)` | `v` | cycle |
| `-boomeramg_cycles` | `int` | `1` | cycles in each application |
| `-boomeramg_max_levels` | `int` | `25` | most levels |
| `-boomeramg_coarse_size` | `int` | `9` | largest coarsest level |
| `-boomeramg_coarsening` | `(cljp\|ruge-stueben\|falgout\|pmis\|hmis)` | `hmis in host memory, pmis in CUDA memory` | coarsening |
| `-boomeramg_strong_threshold` | `real` | `0.25` | fraction of the row's largest coupling that is strong |
| `-boomeramg_max_row_sum` | `real` | `0.9` | row sum, relative to the diagonal, above which a row is weakly coupled |
| `-boomeramg_aggressive_levels` | `int` | `0` | levels of aggressive coarsening |
| `-boomeramg_aggressive_paths` | `int` | `1` | paths that aggressive coarsening follows |
| `-boomeramg_interpolation` | `(classical\|direct\|multipass\|ext+i\|ext+i-cc\|standard\|ext\|ext+i-mm\|ext+e-mm)` | `ext+i` | interpolation |
| `-boomeramg_interp_max_entries` | `int` | `4` | most entries in a row of the interpolation (0 for no limit) |
| `-boomeramg_interp_trunc` | `real` | `0` | fraction of the row's largest below which interpolation entries are dropped |
| `-boomeramg_smoother` | `(jacobi\|l1-jacobi\|hybrid-gs\|hybrid-gs-backward\|hybrid-ssor\|l1-hybrid-ssor\|l1-gs\|l1-gs-backward\|chebyshev\|cg\|gaussian-elimination)` | `l1-gs in host memory, l1-jacobi in CUDA memory` | smoother before the coarse correction |
| `-boomeramg_post_smoother` | `(jacobi\|l1-jacobi\|hybrid-gs\|hybrid-gs-backward\|hybrid-ssor\|l1-hybrid-ssor\|l1-gs\|l1-gs-backward\|chebyshev\|cg\|gaussian-elimination)` | `the adjoint of the smoother` | smoother after the coarse correction |
| `-boomeramg_coarse_solver` | `(jacobi\|l1-jacobi\|hybrid-gs\|hybrid-gs-backward\|hybrid-ssor\|l1-hybrid-ssor\|l1-gs\|l1-gs-backward\|chebyshev\|cg\|gaussian-elimination)` | `gaussian-elimination` | solver on the coarsest level |
| `-boomeramg_sweeps` | `int` | `1` | sweeps of each smoother |
| `-boomeramg_coarse_sweeps` | `int` | `1` | sweeps of the coarse solver |
| `-boomeramg_cf_relaxation` | `bool` | `false` | smooth coarse points, then fine points |
| `-boomeramg_smoother_weight` | `real` | `1` | weight of Jacobi and hybrid smoothers |
| `-boomeramg_outer_weight` | `real` | `1` | outer weight of hybrid symmetric smoothers |
| `-boomeramg_components` | `int` | `1` | unknowns per point, coarsened separately |
| `-boomeramg_print_level` | `int` | `0` | hypre statistics (0 none, 1 setup, 3 also cycles) |

Additive Schwarz (ASM):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-pc_asm_overlap` | `int` | `1` | steps of the matrix graph in the overlap |
| `-pc_asm_type` | `(basic\|restrict\|interpolate\|none)` | `restrict` | restriction and prolongation |

Direct solves (LU, Cholesky):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-pc_factor_mat_solver_type` | `(faer\|cudss\|oxpetsc)` | `oxpetsc` | library that factors |
| `-pc_factor_cudss_deterministic` | `bool` | `true` | cuDSS factors and solves that repeat bit for bit |
| `-pc_factor_threads` | `int` | `the cores over the processes on the node` | host threads of the reordering |

Incomplete LU by levels of fill (ILU(k)):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-pc_factor_levels` | `int` | `0` | levels of fill kept by ilu; 0 keeps the matrix's pattern |
| `-sub_pc_factor_levels` | `int` | `0` | levels of fill kept by ilu; 0 keeps the matrix's pattern |

Incomplete LU with thresholds (ILUT):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-pc_ilut_tol` | `real` | `0.001` | drop entries below this times the row's norm |
| `-pc_ilut_fill` | `int` | `10` | most entries kept per row in each of L and U |

Composite preconditioner:

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-pc_composite_type` | `(additive\|multiplicative\|symmetric_multiplicative)` | `multiplicative` | how the preconditioners combine |
| `-pc_composite_pcs` | `string` | `` | comma-separated types: none, jacobi, sor, icc, ilu, ilut, lu, cholesky |

Multigrid (MG):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-mg_cycle` | `(v\|w)` | `v` | cycle |
| `-mg_cycles` | `int` | `1` | cycles in each application |
| `-mg_levels` | `int` | `the grid hierarchy's` | most levels, the finest included, smoothed aggregation's too |
| `-mg_coarse_operators` | `(galerkin\|rediscretize)` | `galerkin` | coarse operators |
| `-mg_smoother` | `(chebyshev\|gauss-seidel)` | `chebyshev` | smoother |
| `-mg_point_blocks` | `bool` | `true` | smooth the rows of each node (rows with the same columns) together |
| `-mg_sweeps` | `int` | `2` | smoother iterations before and after each coarse correction |
| `-mg_coarse_solver` | `(lu\|inverse\|dense-lu)` | `lu in host memory, inverse in CUDA memory up to 4096 rows` | solver on the coarsest level |
| `-mg_chebyshev_min` | `real` | `0.1` | lower end of the Chebyshev interval, relative to the largest eigenvalue |
| `-mg_chebyshev_max` | `real` | `1.1` | upper end of the Chebyshev interval, relative to the largest eigenvalue |
| `-mg_estimate_steps` | `int` | `10` | GMRES iterations that estimate the largest eigenvalue |
| `-mg_aggregate_coarse` | `bool` | `true` | continue below the coarsest level by smoothed aggregation |
| `-mg_sa_threshold` | `real` | `0.08` | strength threshold on the finest level of smoothed aggregation |
| `-mg_sa_distance` | `int` | `4 on wide stencils, else 2` | aggregation distance on the finest level of smoothed aggregation, 2 or 4 |
| `-mg_view` | `bool` | `false` | print the levels and the operator complexity after setup |

Field split (PCFIELDSPLIT):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-pc_fieldsplit_type` | `(additive\|multiplicative\|schur)` | `multiplicative` | how the field solvers combine |
| `-pc_use_amat` | `bool` | `false` | build the field operators from the operator, not the preconditioner matrix |
| `-pc_fieldsplit_diag_use_amat` | `bool` | `false` | build the diagonal blocks' operators from the operator |
| `-pc_fieldsplit_off_diag_use_amat` | `bool` | `false` | build the off-diagonal blocks from the operator |
| `-pc_fieldsplit_schur_fact_type` | `(diag\|lower\|upper\|full)` | `full` | factors of the Schur factorization |
| `-pc_fieldsplit_schur_precondition` | `(a11\|selfp\|self)` | `a11` | matrix of the Schur complement's preconditioner |
| `-pc_fieldsplit_schur_scale` | `real` | `-1` | factor of the Schur solve with the diag factorization |
