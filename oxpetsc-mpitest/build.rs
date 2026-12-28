//! Compiles gpu-check's pointwise functions for GPUs (with the cuda feature).

fn main() {
    oxpetsc_build::point_functions("src/kernels/coupled.rs", &[("Coupled", 2), ("Bratu3", 1)]);
    oxpetsc_build::fe_time_models("../oxpetsc/examples/fe-heat/heat.rs", &[("Heat", 1, 2)]);
    oxpetsc_build::fe_time_models_with_costs(
        "src/kernels/fe_bruss.rs",
        &[("FeBruss", 2, 2), ("FeBrussP", 2, 2)],
        &[("FeObjective", 2, 2)],
    );
    oxpetsc_build::ode_models_with_costs(
        "src/kernels/brusselator.rs",
        &[("Brusselator", 2)],
        &[("Objective", 2)],
    );
}
