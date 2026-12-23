//! NVIDIA's cuDSS sparse direct solver, loaded at run time from `libcudss.so.1`: first from
//! `$CUDSS_DIR/lib`, then from the loader's path. cuDSS needs the CUDA lib64 directory (cuBLAS)
//! on `LD_LIBRARY_PATH`.

use crate::{Error, ErrorKind, Result};
use std::ffi::{c_char, c_int, c_void};
use std::sync::OnceLock;

/// A cuDSS library handle.
pub type Handle = *mut c_void;
/// A cuDSS solver configuration.
pub type Config = *mut c_void;
/// The data of one factorization.
pub type Data = *mut c_void;
/// A cuDSS matrix: sparse or dense.
pub type Matrix = *mut c_void;
type Status = c_int;

/// `cudssConfigParam_t`: the reordering algorithm.
pub const CONFIG_REORDERING_ALG: c_int = 0;
/// `cudssConfigParam_t`: the threads of the host's reordering.
pub const CONFIG_HOST_NTHREADS: c_int = 14;
/// `cudssConfigParam_t`: deterministic factorization and solves.
pub const CONFIG_DETERMINISTIC_MODE: c_int = 24;
/// `cudssDataParam_t`: the error indicator, nonzero for a matrix that is not positive definite.
pub const DATA_INFO: c_int = 0;
/// `cudssDataParam_t`: the entries of the factors.
pub const DATA_LU_NNZ: c_int = 1;
/// Reordering and symbolic factorization.
pub const PHASE_ANALYSIS: c_int = 3;
/// Numeric factorization.
pub const PHASE_FACTORIZATION: c_int = 4;
/// Numeric factorization with the pattern of the last one.
pub const PHASE_REFACTORIZATION: c_int = 8;
/// The solve, permutations included.
pub const PHASE_SOLVE: c_int = 1008;
/// `cudssMatrixType_t`: general.
pub const MTYPE_GENERAL: c_int = 0;
/// `cudssMatrixType_t`: symmetric positive definite.
pub const MTYPE_SPD: c_int = 3;
/// `cudssMatrixType_t`: Hermitian positive definite.
pub const MTYPE_HPD: c_int = 4;
/// `cudaDataType_t` of `f32`.
pub const R_32F: c_int = 0;
/// `cudaDataType_t` of `f64`.
pub const R_64F: c_int = 1;
/// `cudaDataType_t` of `Complex<f32>`.
pub const C_32F: c_int = 4;
/// `cudaDataType_t` of `Complex<f64>`.
pub const C_64F: c_int = 5;
/// `cudaDataType_t` of `i32`.
pub const R_32I: c_int = 10;
/// `cudaDataType_t` of `i64`.
pub const R_64I: c_int = 24;

/// The functions of cuDSS that oxpetsc calls.
#[allow(missing_docs)]
pub struct Api {
    pub create: unsafe extern "C" fn(*mut Handle) -> Status,
    pub destroy: unsafe extern "C" fn(Handle) -> Status,
    pub set_stream: unsafe extern "C" fn(Handle, *mut c_void) -> Status,
    pub set_threading_layer: unsafe extern "C" fn(Handle, *const c_char) -> Status,
    pub config_create: unsafe extern "C" fn(*mut Config) -> Status,
    pub config_destroy: unsafe extern "C" fn(Config) -> Status,
    pub config_set: unsafe extern "C" fn(Config, c_int, *const c_void, usize) -> Status,
    pub data_create: unsafe extern "C" fn(Handle, *mut Data) -> Status,
    pub data_destroy: unsafe extern "C" fn(Handle, Data) -> Status,
    pub data_get:
        unsafe extern "C" fn(Handle, Data, c_int, *mut c_void, usize, *mut usize) -> Status,
    #[allow(clippy::type_complexity)]
    pub matrix_create_csr: unsafe extern "C" fn(
        *mut Matrix,
        i64,
        i64,
        i64,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> Status,
    pub matrix_create_dn:
        unsafe extern "C" fn(*mut Matrix, i64, i64, i64, *const c_void, c_int, c_int) -> Status,
    pub matrix_destroy: unsafe extern "C" fn(Matrix) -> Status,
    pub matrix_set_values: unsafe extern "C" fn(Matrix, *const c_void) -> Status,
    pub execute:
        unsafe extern "C" fn(Handle, c_int, Config, Data, Matrix, Matrix, Matrix) -> Status,
    _lib: libloading::Library,
}

/// The library, loaded on first use.
///
/// # Errors
///
/// `Device` if `libcudss.so.1` cannot be loaded or lacks a function.
#[track_caller]
pub fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(load)
        .as_ref()
        .map_err(|e| Error::new(ErrorKind::Device, e.clone()))
}

fn load() -> std::result::Result<Api, String> {
    let mut names = Vec::new();
    if let Some(dir) = std::env::var_os("CUDSS_DIR") {
        names.push(std::path::PathBuf::from(dir).join("lib/libcudss.so.1"));
    }
    names.push("libcudss.so.1".into());
    // SAFETY: loading cuDSS runs only its own initializers.
    let lib = names
        .iter()
        .find_map(|n| unsafe { libloading::Library::new(n) }.ok())
        .ok_or("cuDSS (libcudss.so.1) cannot be loaded; set CUDSS_DIR or LD_LIBRARY_PATH")?;
    macro_rules! get {
        ($name:literal) => {
            // SAFETY: the symbol is cuDSS's function of this name, whose C signature the field
            // declares.
            *unsafe { lib.get(concat!($name, "\0").as_bytes()) }
                .map_err(|e| format!("cuDSS has no {}: {e}", $name))?
        };
    }
    Ok(Api {
        create: get!("cudssCreate"),
        destroy: get!("cudssDestroy"),
        set_stream: get!("cudssSetStream"),
        set_threading_layer: get!("cudssSetThreadingLayer"),
        config_create: get!("cudssConfigCreate"),
        config_destroy: get!("cudssConfigDestroy"),
        config_set: get!("cudssConfigSet"),
        data_create: get!("cudssDataCreate"),
        data_destroy: get!("cudssDataDestroy"),
        data_get: get!("cudssDataGet"),
        matrix_create_csr: get!("cudssMatrixCreateCsr"),
        matrix_create_dn: get!("cudssMatrixCreateDn"),
        matrix_destroy: get!("cudssMatrixDestroy"),
        matrix_set_values: get!("cudssMatrixSetValues"),
        execute: get!("cudssExecute"),
        _lib: lib,
    })
}

/// Turns a cuDSS status into an error naming `what`.
///
/// # Errors
///
/// `Device` for a status other than success.
#[track_caller]
pub fn check(status: c_int, what: &str) -> Result<()> {
    const NAMES: [&str; 8] = [
        "success",
        "not initialized",
        "allocation failed",
        "invalid value",
        "not supported",
        "execution failed",
        "internal error",
        "iterative refinement failed",
    ];
    if status == 0 {
        return Ok(());
    }
    let name = usize::try_from(status)
        .ok()
        .and_then(|s| NAMES.get(s))
        .unwrap_or(&"unknown status");
    Err(Error::new(
        ErrorKind::Device,
        format!("cuDSS {what}: {name}"),
    ))
}

/// A cuDSS handle bound to a stream, and whether its threading layer loaded.
pub(crate) struct CudssHandle(pub(crate) Handle, pub(crate) bool);

// SAFETY: the handle is used by one thread at a time, under the mutex of its `Cuda`.
unsafe impl Send for CudssHandle {}

impl CudssHandle {
    #[track_caller]
    pub(crate) fn new(stream: *mut c_void) -> Result<CudssHandle> {
        let api = api()?;
        let mut h = std::ptr::null_mut();
        // SAFETY: the call writes a new handle.
        check(unsafe { (api.create)(&mut h) }, "create")?;
        let mut h = CudssHandle(h, false);
        // SAFETY: the handle is live, and the stream outlives it, since `Cuda` drops the handle
        // first.
        check(unsafe { (api.set_stream)(h.0, stream) }, "set stream")?;
        // Threads for the host's reordering; without the layer, cuDSS reorders on one thread.
        // SAFETY: the name is a NUL-terminated string, which cuDSS loads beside itself.
        h.1 =
            unsafe { (api.set_threading_layer)(h.0, c"libcudss_mtlayer_gomp.so.1".as_ptr()) } == 0;
        Ok(h)
    }
}

impl Drop for CudssHandle {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            // SAFETY: the handle is live and dropped once.
            let _ = unsafe { (api.destroy)(self.0) };
        }
    }
}
