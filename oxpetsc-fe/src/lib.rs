//! Finite elements on unstructured meshes (design decision 12).
//!
//! A [`Space`] puts P1 or P2 Lagrange elements on a [`Mesh`](oxpetsc_dm::Mesh) of triangles or
//! tetrahedra, with Dirichlet constraints on groups of the mesh, of all components or some, and
//! groups with natural boundary terms. A [`FeModel`] gives PETSc's `f0` and `f1` at quadrature
//! points and boundary facets, written once over the scalar type, and a [`FeResidual`]
//! binds it to a space for [`Snes::solve`](oxpetsc_snes::Snes::solve), with Jacobians and
//! Jacobian-vector products by automatic differentiation. A [`FeTimeModel`] gives
//! `M(u) u' = stiff + nonstiff` in the same form, and a [`FeOde`] binds it to a space for
//! [`Ts`](oxpetsc_ts::Ts), with adjoints, tangents, and Hessian products for [`FeCost`]s.
//!
#![doc = include_str!("../options.md")]

mod cell;
#[cfg(feature = "cuda")]
mod device;
mod element;
mod levels;
mod model;
mod ode;
mod quadrature;
mod residual;
mod space;
#[cfg(test)]
mod testmesh;

pub use model::{FacetPoint, FeCost, FeModel, FeTerms, FeTimeModel, Integrands, QuadPoint};
pub use ode::FeOde;
pub use quadrature::Quadrature;
pub use residual::FeResidual;
pub use space::{BOUNDARY, DeviceAssembly, Field, Reorder, Space, SpaceBuilder};
