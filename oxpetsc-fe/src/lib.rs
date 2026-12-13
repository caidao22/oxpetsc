//! Finite elements on unstructured meshes (design decision 12).
//!
//! A [`Space`] puts P1 or P2 Lagrange elements on a [`Mesh`](oxpetsc_dm::Mesh) of triangles or
//! tetrahedra, with Dirichlet constraints on groups of the mesh, of all components or some, and
//! groups with natural boundary terms. A [`FeModel`] gives PETSc's `f0` and `f1` at quadrature
//! points and boundary facets, written once over the scalar type, and a [`FeResidual`]
//! binds it to a space for [`Snes::solve`](oxpetsc_snes::Snes::solve), with Jacobians and
//! Jacobian-vector products by automatic differentiation.

mod element;
mod model;
mod quadrature;
mod residual;
mod space;

pub use model::{FacetPoint, FeModel, Integrands, QuadPoint};
pub use quadrature::Quadrature;
pub use residual::FeResidual;
pub use space::{BOUNDARY, Space, SpaceBuilder};
