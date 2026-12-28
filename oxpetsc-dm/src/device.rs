//! Pointwise functions compiled for GPUs by `oxpetsc-build` (decision 20 in `docs/design.md`).

use std::any::TypeId;
use std::sync::{Arc, Mutex};

/// The GPU code of the pointwise functions of one file, as `oxpetsc_build::point_functions`
/// compiled it. [`device_kernels!`](crate::device_kernels) makes it and
/// [`load_device_kernels`] makes it known, after which [`GridResidual`](crate::GridResidual)
/// runs those functions, their AD Jacobians, and their AD products on the communicator's CUDA
/// device (`-device cuda`).
#[derive(Debug)]
pub struct DeviceKernels {
    pub(crate) module: &'static str,
    pub(crate) ptx: &'static str,
    unavailable: &'static str,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) entries: Vec<Entry>,
    // The CUDA C half of the module, made on first use.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) source: std::sync::OnceLock<String>,
}

/// One compiled function: its type, symbol name, values per point (or components of a finite
/// element model), dimension (0 for pointwise functions), size, alignment, and whether a finite
/// element model is time-dependent.
#[derive(Debug)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Entry {
    key: TypeId,
    pub(crate) name: &'static str,
    dof: usize,
    pub(crate) dim: usize,
    pub(crate) size: usize,
    align: usize,
    pub(crate) time: bool,
    /// Whether the function has the second-order parameter kernel (models and costs).
    pub(crate) seeded: bool,
}

type Item = (TypeId, &'static str, usize, usize, usize, usize, bool, bool);

impl DeviceKernels {
    /// The code `ptx` of module `module`, or none and why in `unavailable`, with `entries` of
    /// type, name, values per point, dimension, size, alignment, and time dependence. Called by
    /// [`device_kernels!`](crate::device_kernels).
    #[doc(hidden)]
    pub fn new<const N: usize>(
        module: &'static str,
        (ptx, unavailable, entries): (&'static str, &'static str, [Item; N]),
    ) -> Self {
        let entries = entries
            .into_iter()
            .map(|(key, name, dof, dim, size, align, time, seeded)| Entry {
                key,
                name,
                dof,
                dim,
                size,
                align,
                time,
                seeded,
            })
            .collect();
        DeviceKernels {
            module,
            ptx,
            unavailable,
            entries,
            source: std::sync::OnceLock::new(),
        }
    }

    /// Whether the functions were compiled for GPUs.
    ///
    /// # Errors
    ///
    /// Why they were not, as the build script said, such as a missing `nvptx64-nvidia-cuda`
    /// target.
    pub fn available(&self) -> std::result::Result<(), &str> {
        if self.ptx.is_empty() {
            Err(self.unavailable)
        } else {
            Ok(())
        }
    }
}

/// The GPU code of the pointwise functions of `file.rs`, a module of the calling program that
/// the build script compiled with `oxpetsc_build::point_functions`. Pass it to
/// [`load_device_kernels`].
///
/// ```ignore
/// mod cavity;
///
/// oxpetsc::load_device_kernels(oxpetsc::device_kernels!(cavity));
/// ```
#[macro_export]
macro_rules! device_kernels {
    ($file:ident) => {
        $crate::DeviceKernels::new(
            concat!(module_path!(), "::", stringify!($file)),
            include!(concat!(
                env!("OUT_DIR"),
                "/oxpetsc_kernels_",
                stringify!($file),
                ".rs"
            )),
        )
    };
}

static LOADED: Mutex<Vec<Arc<DeviceKernels>>> = Mutex::new(Vec::new());

/// Makes the GPU code of `kernels` known to the process, so grid functions of its types run on
/// CUDA devices. Without code ([`DeviceKernels::available`]), solvers on a device report why.
pub fn load_device_kernels(kernels: DeviceKernels) {
    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    if !loaded.iter().any(|k| k.module == kernels.module) {
        loaded.push(Arc::new(kernels));
    }
}

/// The GPU code of `F` with `D` values per point: its kernels and the entry's index; or `Err`
/// with why it has none if it was loaded without code; or `Ok(None)` if it was not loaded.
#[cfg(feature = "cuda")]
pub(crate) fn find<F, const D: usize>()
-> std::result::Result<Option<(Arc<DeviceKernels>, usize)>, String> {
    find_in::<F, D>(false)
}

/// As [`find`] for a model of `oxpetsc_build::ode_models` if `ode`.
#[cfg(feature = "cuda")]
pub(crate) fn find_in<F, const D: usize>(
    ode: bool,
) -> std::result::Result<Option<(Arc<DeviceKernels>, usize)>, String> {
    let key = type_key::<F>();
    let loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    for k in loaded.iter() {
        let Some(at) = k
            .entries
            .iter()
            .position(|e| e.key == key && e.dim == 0 && e.time == ode)
        else {
            continue;
        };
        let e = &k.entries[at];
        if e.dof != D || e.size != size_of::<F>() || e.align > 8 {
            return Err(format!(
                "{} is registered with {} values per point, size {}, and alignment {}; \
                 the GPU needs {D}, {}, and at most 8",
                e.name,
                e.dof,
                e.size,
                e.align,
                size_of::<F>()
            ));
        }
        if let Err(why) = k.available() {
            return Err(format!("{} has no GPU code: {why}", e.name));
        }
        return Ok(Some((k.clone(), at)));
    }
    Ok(None)
}

/// The GPU code of the finite element model `M` with `C` components in `D` dimensions, as
/// [`find`]: its kernels and the entry's name.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn find_fe<M, const C: usize, const D: usize>()
-> std::result::Result<Option<(Arc<DeviceKernels>, &'static str)>, String> {
    find_model::<M, C, D>(false)
}

/// As [`find_fe`], for a time-dependent model.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn find_fe_time<M, const C: usize, const D: usize>()
-> std::result::Result<Option<(Arc<DeviceKernels>, &'static str)>, String> {
    find_model::<M, C, D>(true)
}

#[cfg(feature = "cuda")]
fn find_model<M, const C: usize, const D: usize>(
    time: bool,
) -> std::result::Result<Option<(Arc<DeviceKernels>, &'static str)>, String> {
    let key = type_key::<M>();
    let loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    for k in loaded.iter() {
        let Some(e) = k
            .entries
            .iter()
            .find(|e| e.key == key && e.dof == C && e.dim == D && e.time == time)
        else {
            continue;
        };
        if e.size != size_of::<M>() || e.align > 8 {
            return Err(format!(
                "{} is registered with size {} and alignment {}; the GPU needs {} and at most 8",
                e.name,
                e.size,
                e.align,
                size_of::<M>()
            ));
        }
        if let Err(why) = k.available() {
            return Err(format!("{} has no GPU code: {why}", e.name));
        }
        return Ok(Some((k.clone(), e.name)));
    }
    Ok(None)
}

#[cfg(feature = "cuda")]
impl DeviceKernels {
    /// Launches the kernel `kernel` of the module with one thread per entry for `len` entries.
    ///
    /// # Safety
    ///
    /// As `oxpetsc_vec::cuda::launch_linked`.
    #[doc(hidden)]
    #[track_caller]
    pub unsafe fn launch(
        &self,
        cuda: &oxpetsc_vec::cuda::Cuda,
        kernel: &str,
        len: usize,
        args: &[oxpetsc_vec::cuda::KernelArg],
    ) -> oxpetsc_core::Result<()> {
        // SAFETY: by the caller's contract.
        unsafe {
            oxpetsc_vec::cuda::launch_linked(
                cuda,
                self.module,
                self.ptx,
                self.source(),
                kernel,
                len,
                args,
            )
        }
    }

    /// Launches `kernel` with `(blocks, threads, shared bytes)`.
    ///
    /// # Safety
    ///
    /// As `oxpetsc_vec::cuda::launch_linked_shared`.
    #[doc(hidden)]
    #[track_caller]
    pub unsafe fn launch_shared(
        &self,
        cuda: &oxpetsc_vec::cuda::Cuda,
        kernel: &str,
        config: (u32, u32, u32),
        args: &[oxpetsc_vec::cuda::KernelArg],
    ) -> oxpetsc_core::Result<()> {
        // SAFETY: by the caller's contract.
        unsafe {
            oxpetsc_vec::cuda::launch_linked_shared(
                cuda,
                self.module,
                self.ptx,
                self.source(),
                kernel,
                config,
                args,
            )
        }
    }

    /// [`oxpetsc_vec::cuda::resident_blocks`] for kernel `kernel`.
    ///
    /// # Errors
    ///
    /// `Device` if linking or the driver fails.
    pub fn resident_blocks(
        &self,
        cuda: &oxpetsc_vec::cuda::Cuda,
        kernel: &str,
        threads: u32,
        shared: u32,
    ) -> oxpetsc_core::Result<u32> {
        oxpetsc_vec::cuda::resident_blocks(
            cuda,
            self.module,
            self.ptx,
            self.source(),
            kernel,
            threads,
            shared,
        )
    }
}

/// The type identifier of `T` without its lifetimes, which do not change its layout, so that
/// functions that borrow data find their code.
#[cfg(feature = "cuda")]
fn type_key<T: ?Sized>() -> TypeId {
    trait Key {
        fn key(&self) -> TypeId
        where
            Self: 'static;
    }
    impl<T: ?Sized> Key for std::marker::PhantomData<T> {
        fn key(&self) -> TypeId
        where
            Self: 'static,
        {
            TypeId::of::<T>()
        }
    }
    let p = std::marker::PhantomData::<T>;
    let k: &dyn Key = &p;
    // SAFETY: only the trait object's lifetime bound changes; `key` reads no data of type T,
    // and type identifiers do not depend on lifetimes (the `typeid` crate's method).
    let k: &(dyn Key + 'static) = unsafe { std::mem::transmute(k) };
    k.key()
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn keys_ignore_lifetimes() {
        struct Borrows<'a>(#[allow(dead_code)] &'a f64);
        let x = 1.0;
        fn key_of<T>(_: &T) -> TypeId {
            type_key::<T>()
        }
        assert_eq!(key_of(&Borrows(&x)), TypeId::of::<Borrows<'static>>());
        assert_ne!(type_key::<f64>(), type_key::<f32>());
    }
}
