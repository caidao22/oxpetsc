//! CUDA devices: a context, its one stream, and kernels compiled at run time.

use crate::{Error, ErrorKind, Result};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaStream, DriverError, sys,
};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// A CUDA device as oxpetsc uses it: one context and one stream, so stream order alone orders
/// every kernel, copy, and free. Kernels come from CUDA C compiled with NVRTC on first use.
pub struct Cuda {
    // The cuSPARSE and cuSOLVER handles, made on first use. Declared first, so they are
    // destroyed before the stream and context they use.
    cusparse: Mutex<Option<Cusparse>>,
    cusolver: Mutex<Option<Cusolver>>,
    cudss: Mutex<Option<crate::cudss::CudssHandle>>,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    arch: String,
    modules: Mutex<HashMap<&'static str, Arc<CudaModule>>>,
    functions: Mutex<HashMap<&'static str, HashMap<String, CudaFunction>>>,
    // Start and end events for timing kernels, made on first use.
    timer: Mutex<Option<[CudaEvent; 2]>>,
}

impl fmt::Debug for Cuda {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cuda")
            .field("ordinal", &self.ctx.ordinal())
            .field("arch", &self.arch)
            .finish_non_exhaustive()
    }
}

impl Cuda {
    /// The number of CUDA devices.
    ///
    /// # Errors
    ///
    /// `Device` if the CUDA driver cannot be loaded or fails.
    pub fn device_count() -> Result<usize> {
        // SAFETY: loading the library runs only its own initializers.
        let present = unsafe { cudarc::driver::sys::is_culib_present() };
        crate::ensure!(
            present,
            Device,
            "the CUDA driver library (libcuda) cannot be loaded"
        );
        let n = CudaContext::device_count().map_err(device_error)?;
        Ok(usize::try_from(n).unwrap_or(0))
    }

    /// Opens device `ordinal` and checks that NVRTC can compile for it.
    ///
    /// # Errors
    ///
    /// `Device` if the CUDA driver or NVRTC cannot be loaded, or the device does not exist.
    #[track_caller]
    pub fn new(ordinal: usize) -> Result<Arc<Cuda>> {
        let count = Cuda::device_count()?;
        crate::ensure!(
            ordinal < count,
            Device,
            "CUDA device {ordinal} does not exist; there are {count}"
        );
        // SAFETY: as in `device_count`.
        let nvrtc = unsafe { cudarc::nvrtc::sys::is_culib_present() };
        crate::ensure!(
            nvrtc,
            Device,
            "NVRTC (libnvrtc) cannot be loaded; add the CUDA lib64 directory to LD_LIBRARY_PATH"
        );
        let ctx = CudaContext::new(ordinal).map_err(device_error)?;
        // SAFETY: all work on this context goes through the one stream below, so stream order
        // already orders every use and free of a buffer, which is what event tracking ensures.
        unsafe { ctx.disable_event_tracking() };
        // Freed memory stays in the stream-ordered pool: by default the pool returns it at each
        // synchronization, and mapping it again makes large temporary buffers slow.
        {
            use cudarc::driver::sys;
            let mut pool = std::ptr::null_mut();
            let mut keep = u64::MAX;
            // SAFETY: the context is current on this thread after `new`; pool and keep are valid
            // pointers for the calls.
            let r = unsafe {
                ctx.bind_to_thread().map_err(device_error)?;
                let r = sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device());
                if r == sys::CUresult::CUDA_SUCCESS {
                    sys::cuMemPoolSetAttribute(
                        pool,
                        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                        (&raw mut keep).cast(),
                    )
                } else {
                    r
                }
            };
            r.result().map_err(device_error)?;
        }
        let stream = ctx.new_stream().map_err(device_error)?;
        let (major, minor) = ctx.compute_capability().map_err(device_error)?;
        let cuda = Cuda {
            cusparse: Mutex::default(),
            cusolver: Mutex::default(),
            cudss: Mutex::default(),
            ctx,
            stream,
            arch: format!("sm_{major}{minor}"),
            modules: Mutex::default(),
            functions: Mutex::default(),
            timer: Mutex::default(),
        };
        cuda.function(
            "oxpetsc_probe",
            "extern \"C\" __global__ void probe() {}",
            "probe",
        )?;
        Ok(Arc::new(cuda))
    }

    /// The device ordinal.
    pub fn ordinal(&self) -> usize {
        self.ctx.ordinal()
    }

    /// The most shared memory a block can take by opt-in, in bytes.
    ///
    /// # Errors
    ///
    /// `Device` if the driver fails.
    #[track_caller]
    pub fn max_shared(&self) -> Result<usize> {
        use cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN as A;
        Ok(self.result(self.ctx.attribute(A))? as usize)
    }

    /// The multiprocessors of the device.
    ///
    /// # Errors
    ///
    /// `Device` if the driver fails.
    #[track_caller]
    pub fn multiprocessors(&self) -> Result<usize> {
        use cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT as A;
        Ok(self.result(self.ctx.attribute(A))? as usize)
    }

    /// The device memory free now, in bytes.
    ///
    /// # Errors
    ///
    /// `Device` if the driver fails.
    #[track_caller]
    pub fn free_memory(&self) -> Result<usize> {
        self.ctx.bind_to_thread().map_err(device_error)?;
        Ok(self.result(cudarc::driver::result::mem_get_info())?.0)
    }

    /// The device's UUID, which names the physical GPU across processes.
    ///
    /// # Errors
    ///
    /// `Device` if the driver fails.
    #[track_caller]
    pub fn uuid(&self) -> Result<[u8; 16]> {
        let uuid = self.ctx.uuid().map_err(device_error)?;
        Ok(uuid.bytes.map(|b| b as u8))
    }

    /// Whether an MPS control daemon appears to run on this node, judged by its pipe in
    /// `CUDA_MPS_PIPE_DIRECTORY` or `/tmp/nvidia-mps`. With MPS, processes that share a GPU run
    /// their kernels concurrently instead of taking turns.
    pub fn mps_running() -> bool {
        let dir = std::env::var_os("CUDA_MPS_PIPE_DIRECTORY")
            .map_or_else(|| "/tmp/nvidia-mps".into(), std::path::PathBuf::from);
        dir.join("control").exists()
    }

    /// Waits for all work on the device, on every stream, including libraries' own (hypre's).
    ///
    /// # Errors
    ///
    /// `Device` if the device reports an error.
    #[track_caller]
    pub fn synchronize(&self) -> Result<()> {
        self.ctx.synchronize().map_err(device_error)
    }

    /// The stream that all work on the device goes through.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The kernel `name` from the CUDA C `source` of module `module`, compiled for this device on
    /// first use with multiplies and adds contracted, so results agree with the CPU's to rounding.
    ///
    /// Compiled modules are kept on disk (see [`cache_dir`]), since NVRTC takes most of a second
    /// for the vector kernels.
    ///
    /// # Errors
    ///
    /// `Device` if NVRTC or the driver rejects the module or it has no such kernel.
    #[track_caller]
    pub fn function(&self, module: &'static str, source: &str, name: &str) -> Result<CudaFunction> {
        self.function_with(module, name, || self.load(module, source))
    }

    /// The kernel `name` of module `module`, linked on first use from the PTX `ptx`, such as
    /// Rust compiled for `nvptx64-nvidia-cuda`, and the CUDA C `source`, compiled by NVRTC for
    /// separate linking, so each can call the other's `extern "C"` device functions. Both
    /// contract multiplies and adds. Linked modules are kept on disk as [`Cuda::function`]'s.
    ///
    /// # Errors
    ///
    /// `Device` if NVRTC, the linker, or the driver rejects the code or it has no such kernel.
    #[track_caller]
    pub fn linked_function(
        &self,
        module: &'static str,
        ptx: &str,
        source: &str,
        name: &str,
    ) -> Result<CudaFunction> {
        self.function_with(module, name, || self.link(module, ptx, source))
    }

    /// The kernel `name` of module `module`, loading the module with `load` on first use.
    #[track_caller]
    fn function_with(
        &self,
        module: &'static str,
        name: &str,
        load: impl FnOnce() -> Result<Arc<CudaModule>>,
    ) -> Result<CudaFunction> {
        let mut functions = self.functions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = functions.get(module).and_then(|m| m.get(name)) {
            return Ok(f.clone());
        }
        let m = {
            let mut modules = self.modules.lock().unwrap_or_else(|e| e.into_inner());
            match modules.get(module) {
                Some(m) => m.clone(),
                None => {
                    let m = load()?;
                    modules.insert(module, m.clone());
                    m
                }
            }
        };
        let f = m.load_function(name).map_err(device_error)?;
        functions
            .entry(module)
            .or_default()
            .insert(name.to_owned(), f.clone());
        Ok(f)
    }

    /// Runs `f` with the device's cuSPARSE handle, which is made on first use, works on the
    /// device's stream, and is shared by all users in the process. `f` holds a lock on it, since
    /// a handle may not be used by two threads at once.
    ///
    /// # Errors
    ///
    /// - `Device` if cuSPARSE cannot be loaded or fails to start.
    /// - The error of `f`.
    #[track_caller]
    pub fn with_cusparse<R>(
        &self,
        f: impl FnOnce(cudarc::cusparse::sys::cusparseHandle_t) -> Result<R>,
    ) -> Result<R> {
        let mut slot = self.cusparse.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(Cusparse::new(&self.stream)?);
        }
        f(slot.as_ref().expect("made above").0)
    }

    /// Runs `f` with the device's dense cuSOLVER handle, made on first use, as
    /// [`Cuda::with_cusparse`].
    ///
    /// # Errors
    ///
    /// - `Device` if cuSOLVER cannot be loaded or fails to start.
    /// - The error of `f`.
    #[track_caller]
    pub fn with_cusolver<R>(
        &self,
        f: impl FnOnce(cudarc::cusolver::sys::cusolverDnHandle_t) -> Result<R>,
    ) -> Result<R> {
        let mut slot = self.cusolver.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(Cusolver::new(&self.stream)?);
        }
        f(slot.as_ref().expect("made above").0)
    }

    /// Runs `f` with cuDSS, the device's cuDSS handle (made on first use, bound to the stream),
    /// and whether the handle can use host threads, as [`Cuda::with_cusparse`].
    ///
    /// # Errors
    ///
    /// - `Device` if cuDSS cannot be loaded or fails to start.
    /// - The error of `f`.
    #[track_caller]
    pub fn with_cudss<R>(
        &self,
        f: impl FnOnce(&'static crate::cudss::Api, crate::cudss::Handle, bool) -> Result<R>,
    ) -> Result<R> {
        self.ctx.bind_to_thread().map_err(device_error)?;
        let mut slot = self.cudss.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            let stream = self.stream.cu_stream() as *mut std::ffi::c_void;
            *slot = Some(crate::cudss::CudssHandle::new(stream)?);
        }
        let h = slot.as_ref().expect("made above");
        f(crate::cudss::api()?, h.0, h.1)
    }

    /// Runs `launch`, which queues work on the stream. With [`log::gpu_timing`](crate::log::gpu_timing)
    /// on, also waits for the work and adds its GPU time to the log.
    ///
    /// # Errors
    ///
    /// The error of `launch`, or of the timing events.
    pub fn timed<R>(
        &self,
        launch: impl FnOnce() -> std::result::Result<R, DriverError>,
    ) -> std::result::Result<R, DriverError> {
        if !crate::log::gpu_timing() {
            return launch();
        }
        let mut timer = self.timer.lock().unwrap_or_else(|e| e.into_inner());
        if timer.is_none() {
            let event = || {
                self.ctx
                    .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
            };
            *timer = Some([event()?, event()?]);
        }
        let [start, end] = timer.as_ref().expect("made above");
        start.record(&self.stream)?;
        let r = launch()?;
        end.record(&self.stream)?;
        let ms = start.elapsed_ms(end)?;
        crate::log::add_gpu_time(f64::from(ms) / 1e3);
        Ok(r)
    }

    /// Loads module `module` from the disk cache, or compiles `source` and caches it.
    #[track_caller]
    fn load(&self, module: &str, source: &str) -> Result<Arc<CudaModule>> {
        let arch = format!("--gpu-architecture={}", self.arch);
        let key = [
            source,
            "--fmad=true",
            &arch,
            &nvrtc_version(),
            &driver_version(),
        ];
        // A cubin, since loading PTX compiles it again on each run (tens of milliseconds).
        let path = cache_dir().map(|d| d.join(format!("{module}-{}.cubin", hash_hex(&key))));
        if let Some(bin) = path.as_ref().and_then(|p| std::fs::read(p).ok()) {
            if let Ok(m) = self.ctx.load_module(Ptx::from_binary(bin)) {
                return Ok(m);
            }
        }
        // Contracted multiply-adds: faster, and closer to the exact result.
        let options = CompileOptions {
            fmad: Some(true),
            options: vec![arch],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(source, options).map_err(|e| {
            Error::new(
                ErrorKind::Device,
                format!("NVRTC failed on {module}: {e:?}"),
            )
        })?;
        let cubin = self.link_ptx(&[(&ptx.to_src(), module)])?;
        if let Some(p) = path {
            store_bytes(&p, &cubin);
        }
        self.ctx
            .load_module(Ptx::from_binary(cubin))
            .map_err(device_error)
    }

    /// Links module `module` from `ptx` and `source` ([`Cuda::linked_function`]), or loads it
    /// from the disk cache.
    #[track_caller]
    fn link(&self, module: &str, ptx: &str, source: &str) -> Result<Arc<CudaModule>> {
        let arch = format!("--gpu-architecture={}", self.arch);
        let driver = driver_version();
        let key = [
            ptx,
            source,
            "-rdc=true --fmad=true merged",
            &arch,
            &nvrtc_version(),
            &driver,
        ];
        let file: String = module
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let hash = hash_hex(&key);
        let path = cache_dir().map(|d| d.join(format!("{file}-{hash}.cubin")));
        let merged_path = cache_dir().map(|d| d.join(format!("{file}-{hash}.ptx")));
        // The merged PTX, compiled by the driver (whose own cache keeps the result).
        if let Some(text) = merged_path
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
        {
            if let Ok(m) = self.ctx.load_module(Ptx::from_src(text)) {
                return Ok(m);
            }
        }
        if let Some(bin) = path.as_ref().and_then(|p| std::fs::read(p).ok()) {
            if let Ok(m) = self.ctx.load_module(Ptx::from_binary(bin)) {
                return Ok(m);
            }
        }
        // Contracted like the Rust PTX (oxpetsc-build strips its rounding modes).
        let options = CompileOptions {
            fmad: Some(true),
            options: vec![arch, "-rdc=true".into()],
            ..Default::default()
        };
        let wrapper = compile_ptx_with_opts(source, options).map_err(|e| {
            Error::new(
                ErrorKind::Device,
                format!("NVRTC failed on {module}: {e:?}"),
            )
        })?;
        let wrapper = wrapper.to_src();
        // One module, compiled as a whole program: ptxas then inlines the Rust loops into the
        // kernels. Linked separately, each loop saves its registers to local memory per thread.
        if let Some(text) = merge_ptx(ptx, &wrapper) {
            if let Ok(m) = self.ctx.load_module(Ptx::from_src(text.clone())) {
                if let Some(p) = merged_path {
                    store_bytes(&p, text.as_bytes());
                }
                return Ok(m);
            }
        }
        let cubin = self.link_ptx(&[(ptx, "rust"), (&wrapper, "wrapper")])?;
        if let Some(p) = path {
            store_bytes(&p, &cubin);
        }
        self.ctx
            .load_module(Ptx::from_binary(cubin))
            .map_err(device_error)
    }

    /// Links PTX modules, given with names for messages, into a cubin.
    #[track_caller]
    fn link_ptx(&self, parts: &[(&str, &str)]) -> Result<Vec<u8>> {
        use std::ffi::{CString, c_char, c_uint, c_void};
        self.ctx.bind_to_thread().map_err(device_error)?;
        // The linker's error log, for messages.
        let mut log = vec![0 as c_char; 1 << 14];
        let mut options = [
            sys::CUjit_option::CU_JIT_ERROR_LOG_BUFFER,
            sys::CUjit_option::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut values: [*mut c_void; 2] = [log.as_mut_ptr().cast(), log.len() as *mut c_void];
        let mut link = std::ptr::null_mut();
        let failed = |r: sys::CUresult, log: &[c_char]| {
            // SAFETY: the linker writes a nul-terminated log within the buffer, which starts
            // zeroed.
            let text = unsafe { std::ffi::CStr::from_ptr(log.as_ptr()) }.to_string_lossy();
            Error::new(
                ErrorKind::Device,
                format!("linking GPU code failed ({r:?}): {text}"),
            )
        };
        // SAFETY: the options and values arrays have two entries and outlive the link state.
        let r = unsafe {
            sys::cuLinkCreate_v2(
                options.len() as c_uint,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
                &mut link,
            )
        };
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(failed(r, &log));
        }
        let result = (|| {
            for &(src, name) in parts {
                let src = CString::new(src).map_err(|_| failed(r, &log))?;
                let name = CString::new(name).expect("names have no nul");
                // SAFETY: the source and name are nul-terminated and live through the call,
                // which copies them.
                let r = unsafe {
                    sys::cuLinkAddData_v2(
                        link,
                        sys::CUjitInputType::CU_JIT_INPUT_PTX,
                        src.as_ptr() as *mut c_void,
                        src.as_bytes_with_nul().len(),
                        name.as_ptr(),
                        0,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    )
                };
                if r != sys::CUresult::CUDA_SUCCESS {
                    return Err(failed(r, &log));
                }
            }
            let (mut cubin, mut size) = (std::ptr::null_mut(), 0usize);
            // SAFETY: the link state holds the inputs added above.
            let r = unsafe { sys::cuLinkComplete(link, &mut cubin, &mut size) };
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(failed(r, &log));
            }
            // SAFETY: the cubin has size bytes and lives until the link state is destroyed.
            Ok(unsafe { std::slice::from_raw_parts(cubin as *const u8, size) }.to_vec())
        })();
        // SAFETY: the link state was created above and is destroyed once.
        unsafe { sys::cuLinkDestroy(link) };
        result
    }

    /// Records the error of an operation that cannot return one. [`Cuda::check`] reports it.
    pub fn record<T>(&self, result: std::result::Result<T, DriverError>) {
        self.ctx.record_err(result);
    }

    /// Reports an error recorded by [`Cuda::record`] or by the driver since the last check.
    ///
    /// # Errors
    ///
    /// `Device` if an error was recorded.
    #[track_caller]
    pub fn check(&self) -> Result<()> {
        self.ctx.check_err().map_err(device_error)
    }

    /// Converts a driver result, after reporting any recorded error first.
    ///
    /// # Errors
    ///
    /// `Device` if an error was recorded or `result` is an error.
    #[track_caller]
    pub fn result<T>(&self, result: std::result::Result<T, DriverError>) -> Result<T> {
        self.check()?;
        result.map_err(device_error)
    }
}

/// A cuSPARSE handle bound to a stream.
struct Cusparse(cudarc::cusparse::sys::cusparseHandle_t);

// SAFETY: the handle is used by one thread at a time, under the mutex of its `Cuda`.
unsafe impl Send for Cusparse {}

impl Cusparse {
    #[track_caller]
    fn new(stream: &CudaStream) -> Result<Cusparse> {
        use cudarc::cusparse::{result, sys as cs};
        // SAFETY: loading the library runs only its own initializers.
        let present = unsafe { cs::is_culib_present() };
        crate::ensure!(
            present,
            Device,
            "cuSPARSE (libcusparse) cannot be loaded; add the CUDA lib64 directory to \
             LD_LIBRARY_PATH, or use -device_mat_mult cpu_order"
        );
        let handle = result::create()
            .map_err(|e| Error::new(ErrorKind::Device, format!("cuSPARSE: {:?}", e.0)))?;
        let handle = Cusparse(handle);
        // SAFETY: the handle is live, and the stream outlives it, since `Cuda` drops the handle
        // first.
        unsafe { cs::cusparseSetStream(handle.0, stream.cu_stream() as cs::cudaStream_t) }
            .result()
            .map_err(|e| Error::new(ErrorKind::Device, format!("cuSPARSE: {:?}", e.0)))?;
        Ok(handle)
    }
}

impl Drop for Cusparse {
    fn drop(&mut self) {
        // SAFETY: the handle is live and dropped once.
        let _ = unsafe { cudarc::cusparse::result::destroy(self.0) };
    }
}

/// A dense cuSOLVER handle bound to a stream.
struct Cusolver(cudarc::cusolver::sys::cusolverDnHandle_t);

// SAFETY: the handle is used by one thread at a time, under the mutex of its `Cuda`.
unsafe impl Send for Cusolver {}

impl Cusolver {
    #[track_caller]
    fn new(stream: &CudaStream) -> Result<Cusolver> {
        use cudarc::cusolver::sys as cs;
        // SAFETY: loading the library runs only its own initializers.
        let present = unsafe { cs::is_culib_present() };
        crate::ensure!(
            present,
            Device,
            "cuSOLVER (libcusolver) cannot be loaded; add the CUDA lib64 directory to \
             LD_LIBRARY_PATH"
        );
        let status = |s: cs::cusolverStatus_t| {
            if s == cs::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
                Ok(())
            } else {
                Err(Error::new(ErrorKind::Device, format!("cuSOLVER: {s:?}")))
            }
        };
        let mut handle = std::ptr::null_mut();
        // SAFETY: the call writes a new handle.
        status(unsafe { cs::cusolverDnCreate(&mut handle) })?;
        let handle = Cusolver(handle);
        // SAFETY: the handle is live, and the stream outlives it, since `Cuda` drops the handle
        // first.
        status(unsafe {
            cs::cusolverDnSetStream(handle.0, stream.cu_stream() as cs::cudaStream_t)
        })?;
        Ok(handle)
    }
}

impl Drop for Cusolver {
    fn drop(&mut self) {
        // SAFETY: the handle is live and dropped once.
        let _ = unsafe { cudarc::cusolver::sys::cusolverDnDestroy(self.0) };
    }
}

/// The directory of compiled kernels: `OXPETSC_CACHE_DIR`, else `oxpetsc` in `XDG_CACHE_HOME` or
/// `~/.cache`. An empty `OXPETSC_CACHE_DIR` turns the cache off.
pub fn cache_dir() -> Option<PathBuf> {
    let base = match std::env::var_os("OXPETSC_CACHE_DIR") {
        Some(d) if d.is_empty() => return None,
        Some(d) => PathBuf::from(d),
        None => std::env::var_os("XDG_CACHE_HOME")
            .filter(|d| !d.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?
            .join("oxpetsc"),
    };
    Some(base.join("cuda"))
}

/// Writes `bytes` to `path` through a temporary file, so processes that compile the same module
/// at once never read a partial file. Failures leave the cache without the entry.
fn store_bytes(path: &std::path::Path, bytes: &[u8]) {
    let Some(dir) = path.parent() else { return };
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let ok = std::fs::create_dir_all(dir).is_ok() && std::fs::write(&tmp, bytes).is_ok();
    if !ok || std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// The function that a PTX declaration or definition line names, if the line starts one with the
/// linkage `linkage` (`.extern`, `.visible`).
fn ptx_function<'a>(line: &'a str, linkage: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(linkage)?.trim_start();
    let rest = rest
        .strip_prefix(".func")
        .or_else(|| rest.strip_prefix(".entry"))?
        .trim_start();
    // The return value, as in `(.param .b64 func_retval0) name`.
    let rest = match rest.strip_prefix('(') {
        Some(r) => r.split_once(')')?.1.trim_start(),
        None => rest,
    };
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
        .unwrap_or(rest.len());
    (end > 0).then(|| &rest[..end])
}

/// One PTX module from the Rust PTX `rust` and the NVRTC PTX `wrapper` (with `-rdc`), each
/// calling the other's functions: the wrapper's header, its code with its declarations of the
/// Rust functions made visible, then the Rust code without its declarations of the wrapper's.
/// `None` if the Rust code calls a function that neither defines.
fn merge_ptx(rust: &str, wrapper: &str) -> Option<String> {
    let header = |l: &str| {
        let l = l.trim_start();
        [".version", ".target", ".address_size"]
            .iter()
            .any(|h| l.starts_with(h))
    };
    let defined = |text: &str| -> std::collections::HashSet<String> {
        text.lines()
            .filter(|l| !l.trim_end().ends_with(';'))
            .filter_map(|l| ptx_function(l, ".visible"))
            .map(str::to_owned)
            .collect()
    };
    let (in_rust, in_wrapper) = (defined(rust), defined(wrapper));
    let mut out = String::with_capacity(rust.len() + wrapper.len());
    for l in wrapper.lines() {
        if header(l) && !l.trim_start().starts_with(".version") {
            out += l;
            out.push('\n');
        }
    }
    // The higher of the two PTX versions.
    let version = |text: &str| {
        text.lines().find_map(|l| {
            let v = l.trim_start().strip_prefix(".version")?.trim();
            let (a, b) = v.split_once('.')?;
            Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?))
        })
    };
    let (a, b) = version(rust)?.max(version(wrapper)?);
    out.insert_str(0, &format!(".version {a}.{b}\n"));
    for l in wrapper.lines().filter(|l| !header(l)) {
        match ptx_function(l, ".extern") {
            Some(name) if in_rust.contains(name) => {
                out += ".visible";
                out += &l[".extern".len()..];
            }
            _ => out += l,
        }
        out.push('\n');
    }
    let mut skipping = false;
    for l in rust.lines().filter(|l| !header(l)) {
        if !skipping {
            match ptx_function(l, ".extern") {
                Some(name) if in_wrapper.contains(name) => skipping = true,
                Some(_) => return None,
                None => {}
            }
        }
        if skipping {
            skipping = !l.trim_end().ends_with(';');
            continue;
        }
        out += l;
        out.push('\n');
    }
    Some(out)
}

/// The driver version, whose linker writes the cubins.
fn driver_version() -> String {
    let mut driver = 0;
    // SAFETY: the call writes one integer.
    unsafe { sys::cuDriverGetVersion(&mut driver) };
    format!("driver {driver}")
}

/// The NVRTC version, which changes the code it generates.
fn nvrtc_version() -> String {
    let (mut major, mut minor) = (0, 0);
    // SAFETY: the library was checked to load in `Cuda::new`; the call writes two integers.
    unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor) };
    format!("nvrtc {major}.{minor}")
}

/// A 128-bit FNV-1a hash of the parts, in hexadecimal.
fn hash_hex(parts: &[&str]) -> String {
    let hash = |seed: u64| {
        parts
            .iter()
            .flat_map(|p| p.bytes().chain([0]))
            .fold(seed, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            })
    };
    format!(
        "{:016x}{:016x}",
        hash(0xcbf2_9ce4_8422_2325),
        hash(0x8422_2325_cbf2_9ce4)
    )
}

#[track_caller]
fn device_error(e: DriverError) -> Error {
    Error::new(ErrorKind::Device, format!("CUDA driver: {e}"))
}

#[cfg(test)]
mod tests {
    use super::merge_ptx;

    const RUST: &str = ".version 6.0\n.target sm_60\n.address_size 64\n\
        .extern .func  (.param .b64 func_retval0) oxp_sqrt\n(\n\t.param .b64 p\n)\n;\n\
        .visible .func oxp_loop(\n\t.param .b64 a\n)\n{\n\tret;\n}\n";
    const WRAPPER: &str = ".version 8.7\n.target sm_86\n.address_size 64\n\
        .extern .func oxp_loop\n(\n\t.param .b64 a\n)\n;\n\
        .visible .func  (.param .b64 func_retval0) oxp_sqrt(\n\t.param .b64 p\n)\n{\n\tret;\n}\n\
        .visible .entry k(\n)\n{\n\tret;\n}\n";

    #[test]
    fn merges_into_one_module() {
        let m = merge_ptx(RUST, WRAPPER).expect("every call is defined");
        assert!(m.starts_with(".version 8.7\n.target sm_86\n.address_size 64\n"));
        assert_eq!(m.matches(".version").count(), 1);
        assert!(!m.contains(".extern"));
        assert!(m.contains(".visible .func oxp_loop\n(\n\t.param .b64 a\n)\n;"));
        assert_eq!(m.matches("oxp_sqrt").count(), 1);
    }

    #[test]
    fn leaves_unknown_calls_to_the_linker() {
        let rust = RUST.replace("oxp_sqrt", "oxp_other");
        assert!(merge_ptx(&rust, WRAPPER).is_none());
    }
}
