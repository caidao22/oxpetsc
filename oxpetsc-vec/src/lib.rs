//! Distributed vectors.
//!
//! A [`Layout`] divides a global index range into contiguous parts, one per process. A
//! [`Vector`] stores its process's part. A star forest ([`Sf`]) moves values from the processes
//! that own them to the processes that need copies, for example the ghost values of a matrix
//! product.

#[cfg(feature = "cuda")]
pub mod cuda;
mod layout;
mod pool;
mod reduce;
mod sf;
mod vector;

pub use layout::Layout;
pub use pool::Buffer;
pub use reduce::{PendingDot, PendingNorm, Reduced, Reductions};
#[cfg(feature = "cuda")]
pub use sf::{DeviceGather, SfDeviceBcast, SfDeviceBuffers};
pub use sf::{Sf, SfBcast};
pub use vector::{HostView, HostViewMut, Indices, NormType, Vector};
