//! Communicators and the collective operations oxpetsc uses.
//!
//! A [`Comm`] is either the built-in serial communicator, which has one process and needs no MPI,
//! or an MPI communicator (feature `mpi`). Argument checks happen before the backend is called, so
//! both backends report the same errors.

#[cfg(feature = "mpi")]
mod mpi;

use crate::{Error, ErrorKind, Result, ensure};
use num_complex::Complex;
use std::fmt;
#[cfg(feature = "mpi")]
use std::sync::Arc;

/// Reduction operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    /// Sum. Not defined for `bool`.
    Sum,
    /// Product. Not defined for `bool`.
    Prod,
    /// Maximum. Defined for integers and reals.
    Max,
    /// Minimum. Defined for integers and reals.
    Min,
    /// Logical and. Defined for `bool`.
    And,
    /// Logical or. Defined for `bool`.
    Or,
}

/// The kind of value a [`CommData`] type holds. It decides which reductions apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataKind {
    /// `bool`.
    Bool,
    /// Signed and unsigned integers.
    Integer,
    /// `f32` and `f64`.
    Real,
    /// `Complex<f32>` and `Complex<f64>`.
    Complex,
}

impl ReduceOp {
    #[track_caller]
    fn check<T: CommData>(self) -> Result<()> {
        let defined = match self {
            ReduceOp::And | ReduceOp::Or => T::KIND == DataKind::Bool,
            ReduceOp::Sum | ReduceOp::Prod => T::KIND != DataKind::Bool,
            ReduceOp::Max | ReduceOp::Min => matches!(T::KIND, DataKind::Integer | DataKind::Real),
        };
        ensure!(
            defined,
            Unsupported,
            "reduction {self:?} is not defined for {}",
            std::any::type_name::<T>()
        );
        Ok(())
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Plain data that communicators send and reduce. This trait is sealed.
pub trait CommData: sealed::Sealed + Copy + Default + Send + Sync + 'static {
    /// The kind of value.
    const KIND: DataKind;

    /// The MPI datatype that describes `Self`.
    #[cfg(feature = "mpi")]
    #[doc(hidden)]
    fn mpi_datatype() -> mpi_sys::MPI_Datatype;
}

macro_rules! comm_data {
    ($($t:ty => $kind:ident, $datatype:ident;)*) => {$(
        impl sealed::Sealed for $t {}
        impl CommData for $t {
            const KIND: DataKind = DataKind::$kind;
            #[cfg(feature = "mpi")]
            fn mpi_datatype() -> mpi_sys::MPI_Datatype {
                // SAFETY: the rsmpi datatype constants are C globals that are never written.
                unsafe { mpi_sys::$datatype }
            }
        }
    )*};
}

comm_data! {
    bool => Bool, RSMPI_C_BOOL;
    i32 => Integer, RSMPI_INT32_T;
    i64 => Integer, RSMPI_INT64_T;
    u32 => Integer, RSMPI_UINT32_T;
    u64 => Integer, RSMPI_UINT64_T;
    f32 => Real, RSMPI_FLOAT;
    f64 => Real, RSMPI_DOUBLE;
    Complex<f32> => Complex, RSMPI_FLOAT_COMPLEX;
    Complex<f64> => Complex, RSMPI_DOUBLE_COMPLEX;
}

#[cfg(target_pointer_width = "64")]
comm_data! {
    usize => Integer, RSMPI_UINT64_T;
}

/// A communicator: a group of processes that take part in collective operations together.
///
/// Cloning a `Comm` gives another handle to the same communicator. [`Comm::dup`] creates a new
/// communicator with the same processes, whose messages cannot mix with the original's.
///
/// Every method except [`Comm::rank`] and [`Comm::size`] is collective: all processes of the
/// communicator must call it, in the same order.
#[derive(Clone)]
pub struct Comm(Backend);

#[derive(Clone)]
enum Backend {
    Serial,
    #[cfg(feature = "mpi")]
    Mpi(Arc<mpi::MpiComm>),
}

impl Comm {
    /// The built-in communicator with one process. It needs no MPI and no [`Env`](crate::Env).
    pub fn serial() -> Comm {
        Comm(Backend::Serial)
    }

    /// The rank of this process, from 0 to `size() - 1`.
    pub fn rank(&self) -> usize {
        match &self.0 {
            Backend::Serial => 0,
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.rank(),
        }
    }

    /// The number of processes.
    pub fn size(&self) -> usize {
        match &self.0 {
            Backend::Serial => 1,
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.size(),
        }
    }

    /// Waits until all processes reach this call.
    #[track_caller]
    pub fn barrier(&self) -> Result<()> {
        match &self.0 {
            Backend::Serial => Ok(()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.barrier(),
        }
    }

    /// Reduces `send` elementwise over all processes into `recv` on every process.
    #[track_caller]
    pub fn all_reduce_into<T: CommData>(
        &self,
        send: &[T],
        recv: &mut [T],
        op: ReduceOp,
    ) -> Result<()> {
        op.check::<T>()?;
        ensure!(
            send.len() == recv.len(),
            Incompatible,
            "send has {} values but recv has {}",
            send.len(),
            recv.len()
        );
        match &self.0 {
            Backend::Serial => {
                recv.copy_from_slice(send);
                Ok(())
            }
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.all_reduce(send, recv, op),
        }
    }

    /// Reduces `buf` elementwise over all processes, in place.
    #[track_caller]
    #[cfg_attr(not(feature = "mpi"), allow(unused_variables))]
    pub fn all_reduce_in_place<T: CommData>(&self, buf: &mut [T], op: ReduceOp) -> Result<()> {
        op.check::<T>()?;
        match &self.0 {
            Backend::Serial => Ok(()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(_) => {
                let send = buf.to_vec();
                self.all_reduce_into(&send, buf, op)
            }
        }
    }

    /// Reduces one value over all processes.
    #[track_caller]
    pub fn all_reduce<T: CommData>(&self, value: T, op: ReduceOp) -> Result<T> {
        let mut out = [T::default()];
        self.all_reduce_into(&[value], &mut out, op)?;
        Ok(out[0])
    }

    /// Copies `buf` from process `root` to all processes. `buf` must have the same length on all.
    #[track_caller]
    #[cfg_attr(not(feature = "mpi"), allow(unused_variables))]
    pub fn broadcast<T: CommData>(&self, buf: &mut [T], root: usize) -> Result<()> {
        self.check_rank(root)?;
        match &self.0 {
            Backend::Serial => Ok(()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.broadcast(buf, root),
        }
    }

    /// Gathers one value from each process, in rank order, on every process.
    #[track_caller]
    pub fn all_gather<T: CommData>(&self, value: T) -> Result<Vec<T>> {
        match &self.0 {
            Backend::Serial => Ok(vec![value]),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.all_gather(value),
        }
    }

    /// Returns the sum of `value` over the processes of lower rank. Rank 0 gets zero.
    ///
    /// This computes the start of each process's part of a distributed array.
    #[track_caller]
    #[cfg_attr(not(feature = "mpi"), allow(unused_variables))]
    pub fn exclusive_sum<T: CommData>(&self, value: T) -> Result<T> {
        ReduceOp::Sum.check::<T>()?;
        match &self.0 {
            Backend::Serial => Ok(T::default()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.exclusive_sum(value),
        }
    }

    /// Creates a new communicator with the same processes.
    #[track_caller]
    pub fn dup(&self) -> Result<Comm> {
        match &self.0 {
            Backend::Serial => Ok(Comm::serial()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => Ok(Comm(Backend::Mpi(Arc::new(c.dup()?)))),
        }
    }

    /// Splits the communicator. Processes with the same `color` form a new communicator, ordered
    /// by `key` and then by rank. A process that passes `None` gets `None`.
    #[track_caller]
    #[cfg_attr(not(feature = "mpi"), allow(unused_variables))]
    pub fn split(&self, color: Option<u32>, key: i32) -> Result<Option<Comm>> {
        if let Some(c) = color {
            ensure!(
                i32::try_from(c).is_ok(),
                OutOfRange,
                "color {c} is larger than {}",
                i32::MAX
            );
        }
        match &self.0 {
            Backend::Serial => Ok(color.map(|_| Comm::serial())),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => Ok(c
                .split(color, key)?
                .map(|s| Comm(Backend::Mpi(Arc::new(s))))),
        }
    }

    /// Makes a result collective: it is `Ok` on all processes only when it is `Ok` on all.
    ///
    /// A process whose own result is an error keeps that error. The other processes get an error
    /// of kind [`ErrorKind::Remote`] that names the lowest rank that failed.
    #[track_caller]
    pub fn all_ok<T>(&self, result: Result<T>) -> Result<T> {
        let size = self.size() as u64;
        let mine = if result.is_err() {
            self.rank() as u64
        } else {
            size
        };
        let first = match self.all_reduce(mine, ReduceOp::Min) {
            Ok(first) => first,
            Err(e) => return Err(result.err().unwrap_or(e)),
        };
        match result {
            Ok(_) if first < size => Err(Error::new(
                ErrorKind::Remote,
                format!("the operation failed on rank {first}"),
            )),
            other => other,
        }
    }

    #[track_caller]
    fn check_rank(&self, rank: usize) -> Result<()> {
        ensure!(
            rank < self.size(),
            OutOfRange,
            "rank {rank} is not in 0..{}",
            self.size()
        );
        Ok(())
    }
}

impl fmt::Debug for Comm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let backend = match &self.0 {
            Backend::Serial => "serial",
            #[cfg(feature = "mpi")]
            Backend::Mpi(_) => "mpi",
        };
        f.debug_struct("Comm")
            .field("backend", &backend)
            .field("rank", &self.rank())
            .field("size", &self.size())
            .finish()
    }
}

/// Initializes MPI and returns the world and self communicators and the provided thread level.
#[cfg(feature = "mpi")]
pub(crate) fn mpi_init(level: crate::ThreadLevel) -> Result<(Comm, Comm, crate::ThreadLevel)> {
    let env = mpi::MpiEnv::init(level)?;
    let world = mpi::MpiComm::dup_world(&env)?;
    let self_comm = mpi::MpiComm::dup_self(&env)?;
    Ok((
        Comm(Backend::Mpi(Arc::new(world))),
        Comm(Backend::Mpi(Arc::new(self_comm))),
        env.provided(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_collectives() -> Result<()> {
        let c = Comm::serial();
        assert_eq!((c.rank(), c.size()), (0, 1));
        assert_eq!(c.all_reduce(4_i64, ReduceOp::Sum)?, 4);
        assert_eq!(c.all_reduce(-2.5_f64, ReduceOp::Min)?, -2.5);
        assert!(c.all_reduce(true, ReduceOp::And)?);
        let z = Complex::new(1.0_f32, 2.0);
        assert_eq!(c.all_reduce(z, ReduceOp::Prod)?, z);
        let mut buf = [1_u32, 2, 3];
        c.all_reduce_in_place(&mut buf, ReduceOp::Max)?;
        assert_eq!(buf, [1, 2, 3]);
        c.broadcast(&mut buf, 0)?;
        assert_eq!(c.all_gather(7_usize)?, [7]);
        assert_eq!(c.exclusive_sum(5_i32)?, 0);
        assert_eq!(c.dup()?.size(), 1);
        assert!(c.split(None, 0)?.is_none());
        assert_eq!(c.all_ok(Ok(3))?, 3);
        c.barrier()
    }

    #[test]
    fn invalid_arguments() {
        let c = Comm::serial();
        let kind = |r: Result<()>| r.unwrap_err().kind();
        assert_eq!(
            kind(c.all_reduce(true, ReduceOp::Sum).map(drop)),
            ErrorKind::Unsupported
        );
        assert_eq!(
            kind(
                c.all_reduce(Complex::new(1.0, 0.0), ReduceOp::Max)
                    .map(drop)
            ),
            ErrorKind::Unsupported
        );
        assert_eq!(
            kind(c.all_reduce_into(&[1, 2], &mut [0], ReduceOp::Sum)),
            ErrorKind::Incompatible
        );
        assert_eq!(kind(c.broadcast(&mut [1], 1)), ErrorKind::OutOfRange);
        assert_eq!(
            kind(c.split(Some(u32::MAX), 0).map(drop)),
            ErrorKind::OutOfRange
        );
        let failed: Result<()> = Err(Error::new(ErrorKind::ArgWrong, "local failure"));
        assert_eq!(kind(c.all_ok(failed)), ErrorKind::ArgWrong);
    }
}
