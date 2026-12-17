//! Communicators and the collective operations oxpetsc uses.
//!
//! A [`Comm`] is either the built-in serial communicator, which has one process and needs no MPI,
//! or an MPI communicator (feature `mpi`). Argument checks happen before the backend is called, so
//! both backends report the same errors.

#[cfg(feature = "mpi")]
mod mpi;

use crate::{Device, Error, ErrorKind, Result, ensure};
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
    /// [`Dual`](crate::Dual) numbers, which are sent but not reduced.
    Dual,
}

impl ReduceOp {
    #[track_caller]
    fn check<T: CommData>(self) -> Result<()> {
        let defined = match self {
            ReduceOp::And | ReduceOp::Or => T::KIND == DataKind::Bool,
            ReduceOp::Sum | ReduceOp::Prod => {
                matches!(
                    T::KIND,
                    DataKind::Integer | DataKind::Real | DataKind::Complex
                )
            }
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

pub(crate) mod sealed {
    pub trait Sealed {}
}

#[cfg(feature = "mpi")]
pub(crate) use mpi::contiguous_datatype;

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
/// Constructors, accessors, builders, predicates, and point-to-point operations
/// ([`Comm::exchange`] and [`Comm::exchange_raw`]) are local. Every other method is collective:
/// all processes of the communicator must call it, in the same order.
#[derive(Clone)]
pub struct Comm {
    backend: Backend,
    device: Device,
}

#[derive(Clone)]
enum Backend {
    Serial,
    #[cfg(feature = "mpi")]
    Mpi(Arc<mpi::MpiComm>),
}

impl Comm {
    /// The built-in communicator with one process. It needs no MPI and no [`Env`](crate::Env).
    pub fn serial() -> Comm {
        Comm::new(Backend::Serial)
    }

    fn new(backend: Backend) -> Comm {
        Comm {
            backend,
            device: Device::host(),
        }
    }

    /// The same communicator with its vectors and matrices on `device`. Objects created on it
    /// live in the device's memory space.
    pub fn with_device(&self, device: Device) -> Comm {
        Comm {
            backend: self.backend.clone(),
            device,
        }
    }

    /// The device of the communicator's vectors and matrices.
    #[inline]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The rank of this process, from 0 to `size() - 1`.
    #[inline]
    pub fn rank(&self) -> usize {
        match &self.backend {
            Backend::Serial => 0,
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.rank(),
        }
    }

    /// The number of processes.
    #[inline]
    pub fn size(&self) -> usize {
        match &self.backend {
            Backend::Serial => 1,
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.size(),
        }
    }

    /// The MPI handle, for libraries such as hypre; `None` for [`Comm::serial`]. The handle stays
    /// valid while the `Comm` or a clone of it lives.
    #[cfg(feature = "mpi")]
    #[doc(hidden)]
    pub fn raw_mpi(&self) -> Option<mpi_sys::MPI_Comm> {
        match &self.backend {
            Backend::Serial => None,
            Backend::Mpi(c) => Some(c.raw()),
        }
    }

    /// Waits until all processes reach this call.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn barrier(&self) -> Result<()> {
        match &self.backend {
            Backend::Serial => Ok(()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.barrier(),
        }
    }

    /// Reduces `send` elementwise over all processes into `recv` on every process.
    ///
    /// # Errors
    ///
    /// - `Unsupported` if `op` is not defined for `T`, for example `Max` for complex numbers.
    /// - `Incompatible` if `send` and `recv` differ in length.
    /// - `Comm` if the communication library fails.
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
        match &self.backend {
            Backend::Serial => {
                recv.copy_from_slice(send);
                Ok(())
            }
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.all_reduce(send, recv, op),
        }
    }

    /// Reduces `buf` elementwise over all processes, in place.
    ///
    /// # Errors
    ///
    /// - `Unsupported` if `op` is not defined for `T`.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    #[cfg_attr(not(feature = "mpi"), allow(unused_variables))]
    pub fn all_reduce_in_place<T: CommData>(&self, buf: &mut [T], op: ReduceOp) -> Result<()> {
        op.check::<T>()?;
        match &self.backend {
            Backend::Serial => Ok(()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(_) => {
                let send = buf.to_vec();
                self.all_reduce_into(&send, buf, op)
            }
        }
    }

    /// Reduces one value over all processes.
    ///
    /// # Errors
    ///
    /// - `Unsupported` if `op` is not defined for `T`.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn all_reduce<T: CommData>(&self, value: T, op: ReduceOp) -> Result<T> {
        let mut out = [T::default()];
        self.all_reduce_into(&[value], &mut out, op)?;
        Ok(out[0])
    }

    /// Copies `buf` from process `root` to all processes. `buf` must have the same length on all.
    ///
    /// # Errors
    ///
    /// - `OutOfRange` if `root` is not a rank of the communicator.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    #[cfg_attr(not(feature = "mpi"), allow(unused_variables))]
    pub fn broadcast<T: CommData>(&self, buf: &mut [T], root: usize) -> Result<()> {
        self.check_rank(root)?;
        match &self.backend {
            Backend::Serial => Ok(()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.broadcast(buf, root),
        }
    }

    /// Gathers one value from each process, in rank order, on every process.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn all_gather<T: CommData>(&self, value: T) -> Result<Vec<T>> {
        match &self.backend {
            Backend::Serial => Ok(vec![value]),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.all_gather(value),
        }
    }

    /// Returns the sum of `value` over the processes of lower rank. Rank 0 gets zero.
    ///
    /// This computes the start of each process's part of a distributed array.
    ///
    /// # Errors
    ///
    /// - `Unsupported` if `T` cannot be summed.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    #[cfg_attr(not(feature = "mpi"), allow(unused_variables))]
    pub fn exclusive_sum<T: CommData>(&self, value: T) -> Result<T> {
        ReduceOp::Sum.check::<T>()?;
        match &self.backend {
            Backend::Serial => Ok(T::default()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.exclusive_sum(value),
        }
    }

    /// Creates a new communicator with the same processes.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn dup(&self) -> Result<Comm> {
        match &self.backend {
            Backend::Serial => Ok(self.clone()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => {
                Ok(Comm::new(Backend::Mpi(Arc::new(c.dup()?))).with_device(self.device.clone()))
            }
        }
    }

    /// Splits the communicator. Processes with the same `color` form a new communicator, ordered
    /// by `key` and then by rank. A process that passes `None` gets `None`.
    ///
    /// # Errors
    ///
    /// - `OutOfRange` if `color` exceeds `i32::MAX`.
    /// - `Comm` if the communication library fails.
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
        match &self.backend {
            Backend::Serial => Ok(color.map(|_| self.clone())),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => Ok(c
                .split(color, key)?
                .map(|s| Comm::new(Backend::Mpi(Arc::new(s))).with_device(self.device.clone()))),
        }
    }

    /// The processes of this communicator on the same host as this one, ordered by rank. The
    /// device is kept. Hosts are told apart by processor name, not by `MPI_Comm_split_type`,
    /// which some MPI builds answer with one process per group.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn split_node(&self) -> Result<Comm> {
        match &self.backend {
            Backend::Serial => Ok(self.clone()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => self.split_by_name(&c.processor_name()?),
        }
    }

    /// Splits by host name. Two independent hashes of it would have to collide for two hosts to
    /// share a group.
    #[cfg(feature = "mpi")]
    #[track_caller]
    fn split_by_name(&self, name: &[u8]) -> Result<Comm> {
        let mut comm = self.clone();
        for seed in [0xcbf2_9ce4_8422_2325_u64, 0x8422_2325_cbf2_9ce4] {
            let hash = name.iter().fold(seed, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            });
            let color = (hash >> 33) as u32;
            comm = comm
                .split(Some(color), comm.rank() as i32)?
                .expect("every process has a color");
        }
        Ok(comm)
    }

    /// Sends `send[r]` to process `r` and returns the value received from each process.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `send` does not hold one value per process.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn all_to_all<T: CommData>(&self, send: &[T]) -> Result<Vec<T>> {
        ensure!(
            send.len() == self.size(),
            Incompatible,
            "all_to_all needs one value per process ({}), not {}",
            self.size(),
            send.len()
        );
        match &self.backend {
            Backend::Serial => Ok(send.to_vec()),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => c.all_to_all(send),
        }
    }

    /// Starts point-to-point messages: each `(rank, data)` in `sends` goes to `rank`, and each
    /// `(rank, len)` in `recvs` receives `len` values from `rank`.
    ///
    /// Several messages between the same two processes match in the order they are listed. The
    /// messages complete in [`Exchange::wait`]. The caller can compute while they are in flight.
    ///
    /// # Errors
    ///
    /// - `OutOfRange` if a rank is not in the communicator.
    /// - `Incompatible` if the messages a process sends to itself do not match its receives from
    ///   itself.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn exchange<T: CommData>(
        &self,
        sends: Vec<(usize, Vec<T>)>,
        recvs: &[(usize, usize)],
    ) -> Result<Exchange<T>> {
        let rank = self.rank();
        for &r in sends
            .iter()
            .map(|(r, _)| r)
            .chain(recvs.iter().map(|(r, _)| r))
        {
            self.check_rank(r)?;
        }
        // Messages to this process skip the communication library.
        let mut own: std::collections::VecDeque<Vec<T>> = std::collections::VecDeque::new();
        let mut remote_sends = Vec::new();
        for (r, data) in sends {
            if r == rank {
                own.push_back(data);
            } else {
                remote_sends.push((r, data));
            }
        }
        let mut received: Vec<Option<Vec<T>>> = Vec::with_capacity(recvs.len());
        let mut remote_recvs = Vec::new();
        for (i, &(r, len)) in recvs.iter().enumerate() {
            if r == rank {
                let data = own.pop_front();
                ensure!(
                    data.as_ref().is_some_and(|d| d.len() == len),
                    Incompatible,
                    "a message from rank {rank} to itself does not match its receive of {len} values"
                );
                received.push(data);
            } else {
                received.push(None);
                remote_recvs.push((i, r, len));
            }
        }
        ensure!(
            own.is_empty(),
            Incompatible,
            "rank {rank} sends {} more messages to itself than it receives",
            own.len()
        );
        match &self.backend {
            Backend::Serial => Ok(Exchange {
                received,
                #[cfg(feature = "mpi")]
                pending: None,
            }),
            #[cfg(feature = "mpi")]
            Backend::Mpi(c) => {
                let pending = mpi::Pending::start(c, remote_sends, &remote_recvs)?;
                Ok(Exchange {
                    received,
                    pending: Some(pending),
                })
            }
        }
    }

    /// Starts point-to-point messages between buffers the caller owns, such as device memory
    /// for a GPU-aware MPI: each `(rank, address, len)` in `sends` goes to `rank`, and each in
    /// `recvs` receives from `rank`. Messages to this process go through MPI too. They complete
    /// in [`RawExchange::wait`].
    ///
    /// # Safety
    ///
    /// Every address with a nonzero length must be aligned and point to an allocation of at
    /// least that many values of `T`, in memory the communication library can reach. Send
    /// buffers must not be modified, and receive buffers must not be accessed, until the
    /// messages complete.
    ///
    /// # Errors
    ///
    /// - `OutOfRange` if a rank is not in the communicator.
    /// - `Unsupported` on the serial communicator.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub unsafe fn exchange_raw<T: CommData>(
        &self,
        sends: &[(usize, u64, usize)],
        recvs: &[(usize, u64, usize)],
    ) -> Result<RawExchange> {
        for &(r, _, _) in sends.iter().chain(recvs) {
            self.check_rank(r)?;
        }
        match &self.backend {
            Backend::Serial => {
                crate::bail!(Unsupported, "the serial communicator has no raw messages")
            }
            #[cfg(feature = "mpi")]
            // SAFETY: the caller guarantees the buffers.
            Backend::Mpi(c) => Ok(RawExchange(unsafe {
                mpi::RawPending::start::<T>(c, sends, recvs)?
            })),
        }
    }

    /// Whether the communication library reports that it reads and writes CUDA memory
    /// (`MPIX_Query_cuda_support`). False for the serial communicator and for MPI libraries
    /// without that query. The result is the same on all processes. Collective.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    pub fn gpu_aware(&self) -> Result<bool> {
        match &self.backend {
            Backend::Serial => Ok(false),
            #[cfg(feature = "mpi")]
            Backend::Mpi(_) => self.all_reduce(mpi::cuda_support(), ReduceOp::And),
        }
    }

    /// Returns whether both handles refer to the same communicator with the same device.
    pub fn is_same(&self, other: &Comm) -> bool {
        if self.device != other.device {
            return false;
        }
        match (&self.backend, &other.backend) {
            (Backend::Serial, Backend::Serial) => true,
            #[cfg(feature = "mpi")]
            (Backend::Mpi(a), Backend::Mpi(b)) => Arc::ptr_eq(a, b),
            #[cfg(feature = "mpi")]
            _ => false,
        }
    }

    /// Makes a result collective: it is `Ok` on all processes only when it is `Ok` on all.
    ///
    /// A process whose own result is an error keeps that error. The other processes get an error
    /// of kind [`ErrorKind::Remote`] that names the lowest rank that failed.
    ///
    /// # Errors
    ///
    /// - The error of this process, if its own result is an error.
    /// - `Remote` if another process failed.
    /// - `Comm` if the communication library fails.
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
        let backend = match &self.backend {
            Backend::Serial => "serial",
            #[cfg(feature = "mpi")]
            Backend::Mpi(_) => "mpi",
        };
        f.debug_struct("Comm")
            .field("backend", &backend)
            .field("rank", &self.rank())
            .field("size", &self.size())
            .field("device", &self.device.space())
            .finish()
    }
}

/// Point-to-point messages started by [`Comm::exchange`].
///
/// The exchange owns its buffers, so they stay valid while messages are in flight. Dropping an
/// exchange without [`Exchange::wait`] waits for the messages.
#[must_use = "messages complete in Exchange::wait()"]
pub struct Exchange<T: CommData> {
    received: Vec<Option<Vec<T>>>,
    #[cfg(feature = "mpi")]
    pending: Option<mpi::Pending<T>>,
}

impl<T: CommData> Exchange<T> {
    /// Waits for all messages and returns the received data, in the order of the receives.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn wait(mut self) -> Result<Vec<Vec<T>>> {
        #[cfg(feature = "mpi")]
        if let Some(pending) = self.pending.take() {
            for (i, data) in pending.wait()? {
                self.received[i] = Some(data);
            }
        }
        Ok(std::mem::take(&mut self.received)
            .into_iter()
            .map(|d| d.expect("every receive completed"))
            .collect())
    }
}

/// Point-to-point messages started by [`Comm::exchange_raw`]. Dropping it without
/// [`RawExchange::wait`] waits for the messages.
#[must_use = "messages complete in RawExchange::wait()"]
pub struct RawExchange(#[cfg(feature = "mpi")] mpi::RawPending);

impl RawExchange {
    /// Waits for all messages.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn wait(self) -> Result<()> {
        #[cfg(feature = "mpi")]
        return self.0.wait();
        #[cfg(not(feature = "mpi"))]
        Ok(())
    }
}

/// Initializes MPI and returns the world and self communicators and the provided thread level.
#[cfg(feature = "mpi")]
pub(crate) fn mpi_init(level: crate::ThreadLevel) -> Result<(Comm, Comm, crate::ThreadLevel)> {
    let env = mpi::MpiEnv::init(level)?;
    let world = mpi::MpiComm::dup_world(&env)?;
    let self_comm = mpi::MpiComm::dup_self(&env)?;
    Ok((
        Comm::new(Backend::Mpi(Arc::new(world))),
        Comm::new(Backend::Mpi(Arc::new(self_comm))),
        env.provided(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemSpace;

    #[test]
    fn devices_are_kept_and_compared() -> Result<()> {
        let host = Comm::serial();
        let separate = host.with_device(Device::new(MemSpace::Separate)?);
        assert_eq!(host.device().space(), MemSpace::Host);
        assert!(!host.is_same(&separate) && separate.is_same(&separate.clone()));
        assert_eq!(separate.dup()?.device(), separate.device());
        let split = separate
            .split(Some(0), 0)?
            .expect("color 0 gives a communicator");
        assert_eq!(split.device().space(), MemSpace::Separate);
        Ok(())
    }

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
    fn serial_point_to_point() -> Result<()> {
        let c = Comm::serial();
        assert_eq!(c.all_to_all(&[9_i32])?, [9]);
        let ex = c.exchange(vec![(0, vec![1.0, 2.0]), (0, vec![3.0])], &[(0, 2), (0, 1)])?;
        assert_eq!(ex.wait()?, [vec![1.0, 2.0], vec![3.0]]);
        let mismatch = c
            .exchange(vec![(0, vec![1_u32])], &[(0, 2)])
            .err()
            .map(|e| e.kind());
        assert_eq!(mismatch, Some(ErrorKind::Incompatible));
        assert!(c.is_same(&Comm::serial()));
        Ok(())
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
