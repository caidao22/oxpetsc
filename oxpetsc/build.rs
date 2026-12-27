//! Compiles the examples' pointwise functions and finite element models for GPUs (with the
//! cuda feature).

fn main() {
    oxpetsc_build::point_functions("examples/ex19/cavity.rs", &[("Cavity", 4)]);
    oxpetsc_build::ode_models("examples/ex5adj/grayscott.rs", &[("GrayScott", 2)]);
    oxpetsc_build::fe_models(
        "examples/ex12/poisson.rs",
        &[("Poisson", 1, 2), ("Poisson", 1, 3)],
    );
    oxpetsc_build::fe_models(
        "examples/ex17/elasticity.rs",
        &[("Elasticity", 2, 2), ("Elasticity", 3, 3)],
    );
    oxpetsc_build::fe_models(
        "examples/ex62/stokes.rs",
        &[("Stokes", 3, 2), ("Stokes", 4, 3)],
    );
    oxpetsc_build::fe_time_models("examples/ex45/heat.rs", &[("Heat", 1, 2), ("Heat", 1, 3)]);
}
