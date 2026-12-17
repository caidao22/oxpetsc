//! MPI backend of [`Comm`](super::Comm).
//!
//! Every MPI call goes through [`MpiEnv::call`], which enforces the thread level MPI provided.
//! Communicators use `MPI_ERRORS_RETURN`, so MPI errors become [`Error`] values.

use super::{CommData, Primitive, ReduceOp};
use crate::{Error, ErrorKind, Result, ThreadLevel, ensure};
use mpi_sys as ffi;
use std::ffi::{c_char, c_int};
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, ThreadId};

/// MPI state shared by all communicators. MPI is finalized when the last reference drops.
pub(crate) struct MpiEnv {
    provided: ThreadLevel,
    main_thread: ThreadId,
    serialize: Mutex<()>,
    finalize: bool,
}

impl MpiEnv {
    /// Initializes MPI, or attaches to an MPI that the application initialized itself.
    #[track_caller]
    pub(crate) fn init(level: ThreadLevel) -> Result<Arc<MpiEnv>> {
        let (mut initialized, mut finalized) = (0, 0);
        // SAFETY: MPI_Initialized and MPI_Finalized may be called at any time.
        check("MPI_Initialized", unsafe {
            ffi::MPI_Initialized(&mut initialized)
        })?;
        // SAFETY: as above.
        check("MPI_Finalized", unsafe {
            ffi::MPI_Finalized(&mut finalized)
        })?;
        ensure!(
            finalized == 0,
            Unsupported,
            "MPI was already finalized and cannot be initialized again"
        );
        let mut provided = 0;
        if initialized == 0 {
            // SAFETY: MPI is not initialized, and MPI_Init_thread accepts null argc and argv.
            let rc = unsafe {
                ffi::MPI_Init_thread(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    level_to_raw(level),
                    &mut provided,
                )
            };
            check("MPI_Init_thread", rc)?;
        } else {
            // SAFETY: MPI is initialized.
            check("MPI_Query_thread", unsafe {
                ffi::MPI_Query_thread(&mut provided)
            })?;
        }
        Ok(Arc::new(MpiEnv {
            provided: level_from_raw(provided),
            main_thread: thread::current().id(),
            serialize: Mutex::new(()),
            finalize: initialized == 0,
        }))
    }

    /// The thread level MPI provided.
    pub(crate) fn provided(&self) -> ThreadLevel {
        self.provided
    }

    /// Makes an MPI call if the provided thread level allows it from this thread.
    #[track_caller]
    fn call(&self, name: &str, f: impl FnOnce() -> c_int) -> Result<()> {
        if self.provided <= ThreadLevel::Funneled {
            ensure!(
                thread::current().id() == self.main_thread,
                Unsupported,
                "{name}() called from a thread other than the one that initialized MPI; \
                 initialize with ThreadLevel::Serialized or ThreadLevel::Multiple"
            );
        }
        let _guard = (self.provided == ThreadLevel::Serialized).then(|| {
            self.serialize
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        });
        check(name, f())
    }
}

impl Drop for MpiEnv {
    fn drop(&mut self) {
        if !self.finalize {
            return;
        }
        if thread::current().id() != self.main_thread {
            eprintln!(
                "oxpetsc: MPI is not finalized: its last communicator was dropped on another thread"
            );
            return;
        }
        let mut finalized = 0;
        // SAFETY: MPI_Finalized may be called at any time. MPI_Finalize runs once, on the thread
        // that initialized MPI, after all communicators were freed.
        unsafe {
            ffi::MPI_Finalized(&mut finalized);
            if finalized == 0 {
                ffi::MPI_Finalize();
            }
        }
    }
}

/// An MPI communicator that oxpetsc created and frees.
pub(crate) struct MpiComm {
    raw: ffi::MPI_Comm,
    rank: usize,
    size: usize,
    env: Arc<MpiEnv>,
}

// SAFETY: a communicator handle is an opaque value. MpiEnv::call checks the thread level before
// every MPI call, and serializes calls when MPI provided ThreadLevel::Serialized.
unsafe impl Send for MpiComm {}
// SAFETY: as above.
unsafe impl Sync for MpiComm {}

impl MpiComm {
    /// Duplicates `MPI_COMM_WORLD`, so oxpetsc messages cannot mix with the application's.
    #[track_caller]
    pub(crate) fn dup_world(env: &Arc<MpiEnv>) -> Result<MpiComm> {
        // SAFETY: the rsmpi communicator constants are C globals that are never written.
        Self::dup_raw(env, unsafe { ffi::RSMPI_COMM_WORLD })
    }

    /// Duplicates `MPI_COMM_SELF`.
    #[track_caller]
    pub(crate) fn dup_self(env: &Arc<MpiEnv>) -> Result<MpiComm> {
        // SAFETY: as in dup_world().
        Self::dup_raw(env, unsafe { ffi::RSMPI_COMM_SELF })
    }

    #[track_caller]
    fn dup_raw(env: &Arc<MpiEnv>, parent: ffi::MPI_Comm) -> Result<MpiComm> {
        let mut raw = parent;
        // SAFETY: parent is a valid communicator and raw receives the new one.
        env.call("MPI_Comm_dup", || unsafe {
            ffi::MPI_Comm_dup(parent, &mut raw)
        })?;
        Self::own(env, raw)
    }

    /// Takes ownership of a new communicator and makes MPI return its errors.
    #[track_caller]
    fn own(env: &Arc<MpiEnv>, raw: ffi::MPI_Comm) -> Result<MpiComm> {
        let (mut rank, mut size) = (0, 0);
        // SAFETY: raw is a valid communicator, and the rsmpi constant is never written.
        env.call("MPI_Comm_set_errhandler", || unsafe {
            ffi::MPI_Comm_set_errhandler(raw, ffi::RSMPI_ERRORS_RETURN)
        })?;
        // SAFETY: raw is a valid communicator.
        env.call("MPI_Comm_rank", || unsafe {
            ffi::MPI_Comm_rank(raw, &mut rank)
        })?;
        // SAFETY: raw is a valid communicator.
        env.call("MPI_Comm_size", || unsafe {
            ffi::MPI_Comm_size(raw, &mut size)
        })?;
        Ok(MpiComm {
            raw,
            rank: rank as usize,
            size: size as usize,
            env: env.clone(),
        })
    }

    pub(crate) fn raw(&self) -> ffi::MPI_Comm {
        self.raw
    }

    #[inline]
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub(crate) fn size(&self) -> usize {
        self.size
    }

    #[track_caller]
    pub(crate) fn barrier(&self) -> Result<()> {
        // SAFETY: self.raw is a valid communicator.
        self.env
            .call("MPI_Barrier", || unsafe { ffi::MPI_Barrier(self.raw) })
    }

    #[track_caller]
    pub(crate) fn all_reduce<T: CommData>(
        &self,
        send: &[T],
        recv: &mut [T],
        op: ReduceOp,
    ) -> Result<()> {
        let n = count(send.len())?;
        // SAFETY: send and recv each hold n values of T, which datatype::<T>() describes. The
        // caller checked that op is defined for T.
        self.env.call("MPI_Allreduce", || unsafe {
            ffi::MPI_Allreduce(
                send.as_ptr().cast(),
                recv.as_mut_ptr().cast(),
                n,
                datatype::<T>(),
                raw_op(op),
                self.raw,
            )
        })
    }

    #[track_caller]
    pub(crate) fn broadcast<T: CommData>(&self, buf: &mut [T], root: usize) -> Result<()> {
        let n = count(buf.len())?;
        // SAFETY: buf holds n values of T, and the caller checked that root is a rank of self.
        self.env.call("MPI_Bcast", || unsafe {
            ffi::MPI_Bcast(
                buf.as_mut_ptr().cast(),
                n,
                datatype::<T>(),
                root as c_int,
                self.raw,
            )
        })
    }

    #[track_caller]
    pub(crate) fn all_gather<T: CommData>(&self, value: T) -> Result<Vec<T>> {
        let mut out = vec![T::default(); self.size];
        // SAFETY: value is one T, and out holds one T per process.
        self.env.call("MPI_Allgather", || unsafe {
            ffi::MPI_Allgather(
                (&value as *const T).cast(),
                1,
                datatype::<T>(),
                out.as_mut_ptr().cast(),
                1,
                datatype::<T>(),
                self.raw,
            )
        })?;
        Ok(out)
    }

    #[track_caller]
    pub(crate) fn exclusive_sum<T: CommData>(&self, value: T) -> Result<T> {
        let mut out = T::default();
        // SAFETY: value and out are one T each, and the caller checked that Sum is defined for T.
        self.env.call("MPI_Exscan", || unsafe {
            ffi::MPI_Exscan(
                (&value as *const T).cast(),
                (&mut out as *mut T).cast(),
                1,
                datatype::<T>(),
                raw_op(ReduceOp::Sum),
                self.raw,
            )
        })?;
        // MPI_Exscan leaves the result on rank 0 undefined.
        Ok(if self.rank == 0 { T::default() } else { out })
    }

    #[track_caller]
    pub(crate) fn dup(&self) -> Result<MpiComm> {
        Self::dup_raw(&self.env, self.raw)
    }

    #[track_caller]
    pub(crate) fn split(&self, color: Option<u32>, key: i32) -> Result<Option<MpiComm>> {
        // SAFETY: the rsmpi constant is a C global that is never written.
        let color = color.map_or(unsafe { ffi::RSMPI_UNDEFINED }, |c| c as c_int);
        let mut raw = self.raw;
        // SAFETY: self.raw is a valid communicator and raw receives the new one.
        self.env.call("MPI_Comm_split", || unsafe {
            ffi::MPI_Comm_split(self.raw, color, key, &mut raw)
        })?;
        // SAFETY: as above.
        if raw == unsafe { ffi::RSMPI_COMM_NULL } {
            return Ok(None);
        }
        Self::own(&self.env, raw).map(Some)
    }

    /// The name of this process's host, from `MPI_Get_processor_name`.
    #[track_caller]
    pub(crate) fn processor_name(&self) -> Result<Vec<u8>> {
        let mut name = vec![0 as std::os::raw::c_char; ffi::MPI_MAX_PROCESSOR_NAME as usize + 1];
        let mut len: c_int = 0;
        // SAFETY: name holds MPI_MAX_PROCESSOR_NAME characters and len receives the length.
        self.env.call("MPI_Get_processor_name", || unsafe {
            ffi::MPI_Get_processor_name(name.as_mut_ptr(), &mut len)
        })?;
        name.truncate(usize::try_from(len).unwrap_or(0));
        Ok(name.into_iter().map(|c| c as u8).collect())
    }
}

impl Drop for MpiComm {
    fn drop(&mut self) {
        let mut finalized = 0;
        // SAFETY: MPI_Finalized may be called at any time.
        unsafe { ffi::MPI_Finalized(&mut finalized) };
        if finalized != 0 {
            return;
        }
        let mut raw = self.raw;
        // A drop on a thread that the thread level does not allow leaks the communicator.
        // SAFETY: self owns raw, and nothing uses it after this call.
        let _ = self
            .env
            .call("MPI_Comm_free", || unsafe { ffi::MPI_Comm_free(&mut raw) });
    }
}

impl MpiComm {
    #[track_caller]
    pub(crate) fn all_to_all<T: CommData>(&self, send: &[T]) -> Result<Vec<T>> {
        let mut out = vec![T::default(); self.size];
        // SAFETY: send and out each hold one T per process, as the caller checked.
        self.env.call("MPI_Alltoall", || unsafe {
            ffi::MPI_Alltoall(
                send.as_ptr().cast(),
                1,
                datatype::<T>(),
                out.as_mut_ptr().cast(),
                1,
                datatype::<T>(),
                self.raw,
            )
        })?;
        Ok(out)
    }
}

/// Tag of the point-to-point messages of [`Pending`].
const EXCHANGE_TAG: c_int = 0x0ce;

/// Point-to-point messages in flight. It owns the buffers and the requests.
pub(crate) struct Pending<T: CommData> {
    comm: Arc<MpiComm>,
    requests: Vec<ffi::MPI_Request>,
    sends: Vec<Vec<T>>,
    recvs: Vec<(usize, Vec<T>)>,
}

impl<T: CommData> Pending<T> {
    /// Posts the receives, then the sends. `recvs` holds (result position, source, length).
    #[track_caller]
    pub(crate) fn start(
        comm: &Arc<MpiComm>,
        sends: Vec<(usize, Vec<T>)>,
        recvs: &[(usize, usize, usize)],
    ) -> Result<Pending<T>> {
        let mut pending = Pending {
            comm: comm.clone(),
            requests: Vec::with_capacity(sends.len() + recvs.len()),
            sends: Vec::with_capacity(sends.len()),
            recvs: Vec::with_capacity(recvs.len()),
        };
        for &(position, source, len) in recvs {
            let n = count(len)?;
            pending.recvs.push((position, vec![T::default(); len]));
            let buf = pending
                .recvs
                .last_mut()
                .expect("just pushed")
                .1
                .as_mut_ptr();
            // SAFETY: the rsmpi constant is a C global that is never written.
            let mut request = unsafe { ffi::RSMPI_REQUEST_NULL };
            // SAFETY: buf holds n values of T. Its heap allocation stays in `pending` until the
            // request completes in wait() or drop().
            comm.env.call("MPI_Irecv", || unsafe {
                ffi::MPI_Irecv(
                    buf.cast(),
                    n,
                    datatype::<T>(),
                    source as c_int,
                    EXCHANGE_TAG,
                    comm.raw,
                    &mut request,
                )
            })?;
            pending.requests.push(request);
        }
        for (dest, data) in sends {
            let n = count(data.len())?;
            pending.sends.push(data);
            let buf = pending.sends.last().expect("just pushed").as_ptr();
            // SAFETY: as above.
            let mut request = unsafe { ffi::RSMPI_REQUEST_NULL };
            // SAFETY: buf holds n values of T, kept alive in `pending` until the request completes.
            comm.env.call("MPI_Isend", || unsafe {
                ffi::MPI_Isend(
                    buf.cast(),
                    n,
                    datatype::<T>(),
                    dest as c_int,
                    EXCHANGE_TAG,
                    comm.raw,
                    &mut request,
                )
            })?;
            pending.requests.push(request);
        }
        Ok(pending)
    }

    /// Waits for all messages and returns the received buffers with their result positions.
    #[track_caller]
    pub(crate) fn wait(mut self) -> Result<Vec<(usize, Vec<T>)>> {
        self.wait_all()?;
        Ok(std::mem::take(&mut self.recvs))
    }

    /// Waits for the requests. After a failure the requests stay, so drop() leaks the buffers.
    #[track_caller]
    fn wait_all(&mut self) -> Result<()> {
        if self.requests.is_empty() {
            return Ok(());
        }
        let n = count(self.requests.len())?;
        let requests = self.requests.as_mut_ptr();
        // SAFETY: requests holds n active or null requests. The rsmpi constant is never written.
        self.comm.env.call("MPI_Waitall", || unsafe {
            ffi::MPI_Waitall(n, requests, ffi::RSMPI_STATUSES_IGNORE)
        })?;
        self.requests.clear();
        Ok(())
    }
}

impl<T: CommData> Drop for Pending<T> {
    fn drop(&mut self) {
        if self.requests.is_empty() {
            return;
        }
        if self.wait_all().is_err() {
            // MPI may still write the receive buffers, so they must never be freed.
            std::mem::forget(std::mem::take(&mut self.sends));
            std::mem::forget(std::mem::take(&mut self.recvs));
            eprintln!("oxpetsc: waiting for dropped messages failed; their buffers are leaked");
        }
    }
}

/// Point-to-point messages in flight between buffers the caller owns, such as device memory
/// that a GPU-aware MPI reads and writes.
pub(crate) struct RawPending {
    comm: Arc<MpiComm>,
    requests: Vec<ffi::MPI_Request>,
}

impl RawPending {
    /// Posts the receives, then the sends. Each message is `(rank, address, length)`.
    ///
    /// # Safety
    ///
    /// Every address with a nonzero length must be aligned and point to an allocation of at
    /// least that many values of `T`, in memory MPI can reach. Send buffers must not be
    /// modified, and receive buffers must not be accessed, until the messages complete.
    #[track_caller]
    pub(crate) unsafe fn start<T: CommData>(
        comm: &Arc<MpiComm>,
        sends: &[(usize, u64, usize)],
        recvs: &[(usize, u64, usize)],
    ) -> Result<RawPending> {
        let mut pending = RawPending {
            comm: comm.clone(),
            requests: Vec::with_capacity(sends.len() + recvs.len()),
        };
        for &(source, address, len) in recvs {
            let n = count(len)?;
            // SAFETY: the rsmpi constant is a C global that is never written.
            let mut request = unsafe { ffi::RSMPI_REQUEST_NULL };
            // SAFETY: the caller guarantees the buffer.
            comm.env.call("MPI_Irecv", || unsafe {
                ffi::MPI_Irecv(
                    address as *mut std::ffi::c_void,
                    n,
                    datatype::<T>(),
                    source as c_int,
                    EXCHANGE_TAG,
                    comm.raw,
                    &mut request,
                )
            })?;
            pending.requests.push(request);
        }
        for &(dest, address, len) in sends {
            let n = count(len)?;
            // SAFETY: as above.
            let mut request = unsafe { ffi::RSMPI_REQUEST_NULL };
            // SAFETY: as above.
            comm.env.call("MPI_Isend", || unsafe {
                ffi::MPI_Isend(
                    address as *const std::ffi::c_void,
                    n,
                    datatype::<T>(),
                    dest as c_int,
                    EXCHANGE_TAG,
                    comm.raw,
                    &mut request,
                )
            })?;
            pending.requests.push(request);
        }
        Ok(pending)
    }

    /// Waits for all messages.
    #[track_caller]
    pub(crate) fn wait(mut self) -> Result<()> {
        self.wait_all()
    }

    #[track_caller]
    fn wait_all(&mut self) -> Result<()> {
        if self.requests.is_empty() {
            return Ok(());
        }
        let n = count(self.requests.len())?;
        let requests = self.requests.as_mut_ptr();
        // SAFETY: requests holds n active or null requests. The rsmpi constant is never written.
        self.comm.env.call("MPI_Waitall", || unsafe {
            ffi::MPI_Waitall(n, requests, ffi::RSMPI_STATUSES_IGNORE)
        })?;
        self.requests.clear();
        Ok(())
    }
}

impl Drop for RawPending {
    fn drop(&mut self) {
        if self.wait_all().is_err() {
            eprintln!("oxpetsc: waiting for dropped messages failed");
        }
    }
}

/// Whether the MPI library reports that it reads and writes CUDA memory through
/// `MPIX_Query_cuda_support`. Returns false if the library does not provide the query.
pub(crate) fn cuda_support() -> bool {
    #[cfg(target_os = "linux")]
    {
        #[link(name = "dl")]
        unsafe extern "C" {
            fn dlsym(handle: *mut std::ffi::c_void, symbol: *const c_char)
            -> *mut std::ffi::c_void;
        }
        // SAFETY: a null handle is RTLD_DEFAULT on Linux, which searches the loaded libraries.
        let f = unsafe { dlsym(ptr::null_mut(), c"MPIX_Query_cuda_support".as_ptr()) };
        if f.is_null() {
            return false;
        }
        // SAFETY: MPICH and Open MPI declare it as int MPIX_Query_cuda_support(void), and MPI
        // is initialized.
        let query: unsafe extern "C" fn() -> c_int = unsafe { std::mem::transmute(f) };
        // SAFETY: as above.
        unsafe { query() == 1 }
    }
    #[cfg(not(target_os = "linux"))]
    false
}

/// The MPI datatype that describes `T`. MPI must be initialized.
fn datatype<T: CommData>() -> ffi::MPI_Datatype {
    // SAFETY: the rsmpi datatype constants are C globals that are never written.
    let base = unsafe {
        match T::PRIMITIVE {
            Primitive::Bool => ffi::RSMPI_C_BOOL,
            Primitive::I32 => ffi::RSMPI_INT32_T,
            Primitive::I64 => ffi::RSMPI_INT64_T,
            Primitive::U32 => ffi::RSMPI_UINT32_T,
            Primitive::U64 => ffi::RSMPI_UINT64_T,
            Primitive::F32 => ffi::RSMPI_FLOAT,
            Primitive::F64 => ffi::RSMPI_DOUBLE,
            Primitive::C32 => ffi::RSMPI_FLOAT_COMPLEX,
            Primitive::C64 => ffi::RSMPI_DOUBLE_COMPLEX,
        }
    };
    if T::COUNT == 1 {
        base
    } else {
        contiguous_datatype::<T>(base, T::COUNT)
    }
}

/// The committed MPI datatype of `count` contiguous `base` values that describes `T`, created on
/// first use. MPI must be initialized.
fn contiguous_datatype<T: 'static>(base: ffi::MPI_Datatype, count: usize) -> ffi::MPI_Datatype {
    struct Cached(std::any::TypeId, ffi::MPI_Datatype);
    // SAFETY: a datatype handle is an identifier that any thread may hold.
    unsafe impl Send for Cached {}
    static CACHE: Mutex<Vec<Cached>> = Mutex::new(Vec::new());
    let key = std::any::TypeId::of::<T>();
    let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(c) = cache.iter().find(|c| c.0 == key) {
        return c.1;
    }
    let mut datatype = std::mem::MaybeUninit::uninit();
    // SAFETY: base is a valid datatype and datatype receives the new handle. The cache lock keeps
    // other threads of this library out of these calls.
    let datatype = unsafe {
        let rc = ffi::MPI_Type_contiguous(count as c_int, base, datatype.as_mut_ptr());
        assert_eq!(rc, ffi::MPI_SUCCESS as c_int, "MPI_Type_contiguous failed");
        let rc = ffi::MPI_Type_commit(datatype.as_mut_ptr());
        assert_eq!(rc, ffi::MPI_SUCCESS as c_int, "MPI_Type_commit failed");
        datatype.assume_init()
    };
    cache.push(Cached(key, datatype));
    datatype
}

/// Converts an MPI return code into a `Result`.
#[track_caller]
fn check(name: &str, rc: c_int) -> Result<()> {
    if rc == ffi::MPI_SUCCESS as c_int {
        return Ok(());
    }
    let mut buf = [0 as c_char; ffi::MPI_MAX_ERROR_STRING as usize];
    let mut len = 0;
    // SAFETY: buf has the MPI_MAX_ERROR_STRING bytes that MPI_Error_string requires.
    let message = if unsafe { ffi::MPI_Error_string(rc, buf.as_mut_ptr(), &mut len) }
        == ffi::MPI_SUCCESS as c_int
    {
        let bytes: Vec<u8> = buf[..(len.max(0) as usize).min(buf.len())]
            .iter()
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    } else {
        format!("error code {rc}")
    };
    Err(Error::new(
        ErrorKind::Comm,
        format!("{name}() failed: {message}"),
    ))
}

/// Converts a buffer length into an MPI count.
#[track_caller]
fn count(len: usize) -> Result<c_int> {
    match c_int::try_from(len) {
        Ok(n) => Ok(n),
        Err(_) => Err(Error::new(
            ErrorKind::OutOfRange,
            format!("{len} values exceed the MPI count limit of {}", c_int::MAX),
        )),
    }
}

fn raw_op(op: ReduceOp) -> ffi::MPI_Op {
    // SAFETY: the rsmpi operation constants are C globals that are never written.
    unsafe {
        match op {
            ReduceOp::Sum => ffi::RSMPI_SUM,
            ReduceOp::Prod => ffi::RSMPI_PROD,
            ReduceOp::Max => ffi::RSMPI_MAX,
            ReduceOp::Min => ffi::RSMPI_MIN,
            ReduceOp::And => ffi::RSMPI_LAND,
            ReduceOp::Or => ffi::RSMPI_LOR,
        }
    }
}

fn level_to_raw(level: ThreadLevel) -> c_int {
    // SAFETY: the rsmpi thread-level constants are C globals that are never written.
    unsafe {
        match level {
            ThreadLevel::Single => ffi::RSMPI_THREAD_SINGLE,
            ThreadLevel::Funneled => ffi::RSMPI_THREAD_FUNNELED,
            ThreadLevel::Serialized => ffi::RSMPI_THREAD_SERIALIZED,
            ThreadLevel::Multiple => ffi::RSMPI_THREAD_MULTIPLE,
        }
    }
}

fn level_from_raw(raw: c_int) -> ThreadLevel {
    [
        ThreadLevel::Multiple,
        ThreadLevel::Serialized,
        ThreadLevel::Funneled,
    ]
    .into_iter()
    .find(|&level| raw >= level_to_raw(level))
    .unwrap_or(ThreadLevel::Single)
}
