# Options

Time stepper (TS):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-ts_type` | `(euler\|beuler\|cn\|dirk\|rk\|arkimex\|bdf\|ssp)` | `rk` | integrator family |
| `-ts_rk_type` | `string` | `3bs` | RK method |
| `-ts_dirk_type` | `string` | `es213sal` | DIRK method |
| `-ts_arkimex_type` | `string` | `3` | ARKIMEX method |
| `-ts_bdf_order` | `int` | `2` | order of BDF, 1 to 6 |
| `-ts_bdf_start` | `(half\|dirk)` | `half` | start of BDF: half (PETSc's half step) or dirk |
| `-ts_bdf_initial_guess_extrapolate` | `bool` | `true` | BDF guesses each step by extrapolating the past states |
| `-ts_ssp_type` | `(rks2\|rks3\|rk104)` | `rks2` | SSP method |
| `-ts_ssp_num_stages` | `int` | `5 for rks2, 9 for rks3` | stages of the SSP method |
| `-ts_init_time` | `real` | `0` | initial time |
| `-ts_time_step` | `real` | `0.1` | initial step size |
| `-ts_max_time` | `real` | `5` | final time |
| `-ts_max_steps` | `int` | `none` | step limit |
| `-ts_exact_final_time` | `(matchstep\|stepover)` | `matchstep` | end at the final time or step over it |
| `-ts_max_reject` | `int` | `10` | rejected attempts of one step before the run stops |
| `-ts_max_snes_failures` | `int` | `1` | failed nonlinear solves before the run stops |
| `-ts_atol` | `real` | `0.0001` | absolute tolerance of adaptive steps |
| `-ts_rtol` | `real` | `0.0001` | relative tolerance of adaptive steps |
| `-ts_monitor` | `bool` | `false` | print each step |
| `-ts_adjoint_monitor` | `bool` | `false` | print each step of the adjoint |

Step size controller (TSAdapt):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-ts_adapt_type` | `(none\|basic)` | `basic with an embedded method, none otherwise` | step size controller |
| `-ts_adapt_safety` | `real` | `0.9` | safety factor of the new step |
| `-ts_adapt_reject_safety` | `real` | `0.5` | further safety factor after a rejection |
| `-ts_adapt_clip` | `list of real` | `0.1,10` | bounds of the step size change |
| `-ts_adapt_dt_min` | `real` | `1e-20` | smallest step |
| `-ts_adapt_dt_max` | `real` | `1e+20` | largest step |
| `-ts_adapt_scale_solve_failed` | `real` | `0.25` | step size factor after a failed nonlinear solve |

Trajectory and checkpoints (TSTrajectory):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-ts_trajectory_type` | `(memory)` | `memory` | where the trajectory is kept |
| `-ts_trajectory_solution_only` | `bool` | `false` | checkpoints hold states only, and the adjoint recomputes each step |
| `-ts_trajectory_max_cps_ram` | `int` | `all` | checkpoints in memory, counting the initial state |
| `-ts_trajectory_max_units_ram` | `int` | `all` | vectors in checkpoints, for the cams schedule |
| `-ts_trajectory_memory_type` | `(revolve\|cams)` | `revolve` | schedule under a memory limit |
