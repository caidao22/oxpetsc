//! Compiles the examples' pointwise functions and finite element models for GPUs (with the
//! cuda feature).

fn main() {
    oxpetsc_build::point_functions("examples/snes-cavity/cavity.rs", &[("Cavity", 4)]);
    oxpetsc_build::ode_models("examples/ts-grayscott/grayscott.rs", &[("GrayScott", 2)]);
    oxpetsc_build::fe_models(
        "examples/fe-poisson/poisson.rs",
        &[("Poisson", 1, 2), ("Poisson", 1, 3)],
    );
    oxpetsc_build::fe_models(
        "examples/fe-elasticity/elasticity.rs",
        &[("Elasticity", 2, 2), ("Elasticity", 3, 3)],
    );
    oxpetsc_build::fe_models(
        "examples/fe-stokes/stokes.rs",
        &[("Stokes", 3, 2), ("Stokes", 4, 3)],
    );
    oxpetsc_build::fe_time_models(
        "examples/fe-heat/heat.rs",
        &[("Heat", 1, 2), ("Heat", 1, 3)],
    );
}
