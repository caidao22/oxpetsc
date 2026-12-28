//! Structured grids and unstructured meshes.
//!
//! A [`Da`] (PETSc's `DMDA`) distributes a logically rectangular grid over the processes. It
//! creates vectors and matrices for the grid, updates ghost points, and colors the grid for
//! Jacobians by finite differences. Residuals are given point by point as a [`PointFunction`],
//! which [`Da::eval_points`] evaluates, [`AdJacobian`] differentiates, and [`AdProduct`]
//! multiplies by its Jacobian. A [`GridResidual`] binds such a function to the nonlinear solver.
//!
//! A [`Mesh`] holds an unstructured mesh of triangles or tetrahedra, read from Gmsh
//! ([`Mesh::read_gmsh`]) or built from arrays, with [`Group`]s of tagged entities for boundary
//! conditions and regions. [`Mesh::distribute`] partitions it over the processes with ghost
//! cells, [`Mesh::refine`] refines it in place and keeps the coarser mesh for multigrid, and
//! [`Mesh::write_vtu`] writes it with fields for ParaView.
//!
#![doc = include_str!("../options.md")]

mod ad;
#[cfg(feature = "cuda")]
mod cuda;
mod da;
mod device;
mod distribute;
mod faces;
mod gmsh;
mod mesh;
mod ode;
mod point;
mod refine;
mod residual;
mod vtu;

pub use ad::{AdJacobian, AdProduct};
pub use da::{Boundary, Da, DaBuilder, GhostedView, GridPoint, OwnedViewMut, Region, Stencil};
pub use device::{DeviceKernels, load_device_kernels};
pub use faces::Faces;
pub use mesh::{CellType, Group, Mesh, TENSOR_CORNERS};
#[doc(hidden)]
pub use ode::DeviceFun;
pub use point::{Patch, PointFunction};
pub use residual::GridResidual;
pub use vtu::{Location, VtuField};
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use {
    cuda::{lift_device, pair_device, point_suffix, tail_device, unpair_device, zero_device},
    device::{find_fe, find_fe_time},
};

#[cfg(test)]
mod tests {
    /// The options table in the crate documentation matches the options the objects read. Run
    /// with `OXPETSC_BLESS=1` to rewrite it.
    #[test]
    fn options_table_is_current() {
        let options = oxpetsc_core::Options::new();
        let comm = oxpetsc_core::Comm::serial();
        crate::DaBuilder::new_3d(&comm, 4, 4, 4)
            .set_from_options(&options)
            .unwrap();
        let cells = vec![0, 1, 2];
        crate::Mesh::from_arrays(
            &comm,
            crate::CellType::Triangle,
            cells,
            vec![0., 0., 1., 0., 0., 1.],
            vec![],
        )
        .unwrap()
        .refine_from_options(&options)
        .unwrap();
        let table = options.table(&["Structured grid (DMDA)", "Unstructured mesh (DMPlex)"]);
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/options.md");
        if std::env::var_os("OXPETSC_BLESS").is_some() {
            std::fs::write(path, &table).unwrap();
        }
        let current = std::fs::read_to_string(path).unwrap_or_default();
        assert!(
            current == table,
            "options.md is out of date; run with OXPETSC_BLESS=1"
        );
    }
}
