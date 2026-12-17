//! Compiles gpu-check's pointwise functions for GPUs (with the cuda feature).

fn main() {
    oxpetsc_build::point_functions("src/kernels/coupled.rs", &[("Coupled", 2), ("Bratu3", 1)]);
}
