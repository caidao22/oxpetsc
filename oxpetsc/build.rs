//! Compiles the examples' pointwise functions for GPUs (with the cuda feature).

fn main() {
    oxpetsc_build::point_functions("examples/ex19/cavity.rs", &[("Cavity", 4)]);
}
