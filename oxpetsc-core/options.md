# Options

Program:

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-help` | `bool` | `false` | print the options as objects read them |
| `-log_view` | `bool` | `false` | print a summary of the time spent in each event |
| `-log_view_gpu_time` | `bool` | `false` | time each GPU kernel in the -log_view summary; waits for every kernel |
| `-device` | `(host\|separate\|cuda)` | `host` | memory space of vectors and matrices |
| `-device_mat_mult` | `(library\|cpu_order)` | `library` | kernel of matrix products on the device: library or cpu_order |
| `-gpu_aware_mpi` | `(auto\|on\|off)` | `auto` | pass device buffers to MPI: auto (when MPI reports CUDA support), on, or off |
| `-options_left` | `bool` | `true` | warn about options that were set but never read |
