//! Compiles gpu-check's pointwise functions for GPUs (with the cuda feature).

fn main() {
    oxpetsc_build::point_functions("src/kernels/coupled.rs", &[("Coupled", 2), ("Bratu3", 1)]);
    oxpetsc_build::fe_time_models("../oxpetsc/examples/ex45/heat.rs", &[("Heat", 1, 2)]);
    oxpetsc_build::ode_models("src/kernels/brusselator.rs", &[("Brusselator", 2)]);
}
