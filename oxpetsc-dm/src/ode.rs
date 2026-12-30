//! A model's function on the GPU, whose bytes change at each launch (`oxpetsc-ts`'s `GridOde`).

use crate::Da;
use oxpetsc_core::{Result, bail};
use oxpetsc_kernel::RealScalar;
use oxpetsc_vec::Vector;
use std::marker::PhantomData;

/// A model compiled by `oxpetsc_build::ode_models`, bound to a grid on the communicator's CUDA
/// device: its code, its parameters, and the bytes of the function, which `GridOde` rewrites
/// before each launch. The type is a detail of that binding.
#[doc(hidden)]
pub struct DeviceFun<R: RealScalar> {
    #[cfg(feature = "cuda")]
    inner: Box<Inner<R>>,
    _r: PhantomData<R>,
}

#[cfg(feature = "cuda")]
struct Inner<R: RealScalar> {
    points: crate::cuda::DevicePoints<R>,
    params: oxpetsc_vec::cuda::DeviceArray<f64>,
    dp: oxpetsc_vec::cuda::DeviceArray<f64>,
}

impl<R: RealScalar> DeviceFun<R> {
    /// The function of model `M` with `D` values per point, `words` its bytes as 8-byte words,
    /// on `da`'s device with `params`; `None` without a device.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the communicator has a device but `M` has no GPU code
    /// (`oxpetsc_build::ode_models`, `load_device_kernels`).
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn new<M: 'static, const D: usize>(
        da: &Da,
        words: &[u64],
        params: &[f64],
        flops: f64,
    ) -> Result<Option<Self>> {
        #[cfg(feature = "cuda")]
        {
            let Some(cuda) = da.comm().device().cuda() else {
                return Ok(None);
            };
            match crate::device::find_in::<M, D>(true) {
                Ok(Some(found)) => Self::bind(cuda, da, words, params, flops, found).map(Some),
                Ok(None) => bail!(
                    Unsupported,
                    "{} has no GPU code; compile it with oxpetsc_build::ode_models and load it \
                     with load_device_kernels",
                    std::any::type_name::<M>()
                ),
                Err(why) => bail!(Unsupported, "{why}"),
            }
        }
        #[cfg(not(feature = "cuda"))]
        Ok(None)
    }

    /// Whether the program has a device but model `M` has no GPU code, so that the model runs
    /// on the host (with a debug note).
    #[must_use]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn runs_on_host<M: 'static, const D: usize>(da: &Da) -> bool {
        #[cfg(feature = "cuda")]
        if da.comm().device().cuda().is_some() {
            match crate::device::find_in::<M, D>(true) {
                Ok(Some(_)) => return false,
                Ok(None) => oxpetsc_core::note_host_fallback(
                    da.comm(),
                    &format!("the model {} has no GPU code", std::any::type_name::<M>()),
                ),
                Err(why) => oxpetsc_core::note_host_fallback(da.comm(), &why),
            }
            return true;
        }
        false
    }

    /// As [`new`](Self::new) for the cost `C` (`oxpetsc_build::ode_models_with_costs`), with
    /// `words` the bytes of its `CostFn`; `None` also if `C` has no GPU code, where the host
    /// evaluates it.
    ///
    /// # Errors
    ///
    /// `Unsupported` if `C` is registered with another layout.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn new_cost<C, const D: usize>(
        da: &Da,
        words: &[u64],
        params: &[f64],
    ) -> Result<Option<Self>> {
        #[cfg(feature = "cuda")]
        {
            let Some(cuda) = da.comm().device().cuda() else {
                return Ok(None);
            };
            match crate::device::find_in::<C, D>(false) {
                Ok(Some(found)) => Self::bind(cuda, da, words, params, 0.0, found).map(Some),
                Ok(None) => {
                    oxpetsc_core::note_host_fallback(
                        da.comm(),
                        &format!("the cost {} has no GPU code", std::any::type_name::<C>()),
                    );
                    Ok(None)
                }
                Err(why) => bail!(Unsupported, "{why}"),
            }
        }
        #[cfg(not(feature = "cuda"))]
        Ok(None)
    }

    #[cfg(feature = "cuda")]
    fn bind(
        cuda: &std::sync::Arc<oxpetsc_core::cuda::Cuda>,
        da: &Da,
        words: &[u64],
        params: &[f64],
        flops: f64,
        (kernels, at): (std::sync::Arc<crate::DeviceKernels>, usize),
    ) -> Result<Self> {
        use oxpetsc_vec::cuda::DeviceArray;
        let fun = DeviceArray::from_host(cuda, words)?;
        let points = crate::cuda::DevicePoints::with_function(cuda, da, fun, flops, kernels, at)?;
        let params = DeviceArray::from_host(cuda, &pad(params))?;
        let dp = DeviceArray::zeros(cuda, params.len())?;
        Ok(DeviceFun {
            inner: Box::new(Inner { points, params, dp }),
            _r: PhantomData,
        })
    }

    /// The same model on another grid, such as a coarse grid of multigrid, with `words` its
    /// bytes there.
    ///
    /// # Errors
    ///
    /// `Device` if an allocation or copy fails; `Unsupported` without the `cuda` feature.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn on_grid(&self, da: &Da, words: &[u64], params: &[f64]) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let Some(cuda) = da.comm().device().cuda() else {
                bail!(Unsupported, "the communicator has no device");
            };
            let (kernels, at, flops) = self.inner.points.binding();
            Self::bind(cuda, da, words, params, flops, (kernels, at))
        }
        #[cfg(not(feature = "cuda"))]
        bail!(Unsupported, "oxpetsc was built without the cuda feature")
    }

    /// The device address of the parameters.
    pub fn params_ptr(&self) -> u64 {
        #[cfg(feature = "cuda")]
        return self.inner.params.ptr();
        #[cfg(not(feature = "cuda"))]
        0
    }

    /// Uploads the tangents `dp` of the parameters, and returns their device address.
    ///
    /// # Errors
    ///
    /// `Device` if the copy fails.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn dp_ptr(&mut self, dp: &[f64]) -> Result<u64> {
        #[cfg(feature = "cuda")]
        {
            self.inner.dp.copy_from_host(&pad(dp))?;
            Ok(self.inner.dp.ptr())
        }
        #[cfg(not(feature = "cuda"))]
        Ok(0)
    }

    /// Replaces the function's bytes for the next launches.
    ///
    /// # Errors
    ///
    /// `Device` if the copy fails.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn set_function(&mut self, words: &[u64]) -> Result<()> {
        #[cfg(feature = "cuda")]
        return self.inner.points.set_function(words);
        #[cfg(not(feature = "cuda"))]
        Ok(())
    }

    /// `f = F(x)` for the function as set. Collective.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the vectors are not in CUDA memory.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn residual(&mut self, da: &Da, x: &Vector<R>, f: &mut Vector<R>) -> Result<()> {
        #[cfg(feature = "cuda")]
        return self.inner.points.residual(da, x, f);
        #[cfg(not(feature = "cuda"))]
        bail!(Unsupported, "oxpetsc was built without the cuda feature")
    }
}

impl<R: RealScalar> DeviceFun<R> {
    /// `y = J(x) a` for the function as set, as `AdProduct::apply`. Collective.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the vectors are not in CUDA memory.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn product(
        &mut self,
        da: &Da,
        x: &Vector<R>,
        a: &Vector<R>,
        y: &mut Vector<R>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        return self.inner.points.product(da, x, a, y);
        #[cfg(not(feature = "cuda"))]
        bail!(Unsupported, "oxpetsc was built without the cuda feature")
    }

    /// `a = dF/dp_k` and `b`, its derivative along the tangent `dx`, for the parameter `k` of
    /// the function as set (its `dp` is the parameter tangent). Collective.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the vectors are not in CUDA memory.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn param_second(
        &mut self,
        da: &Da,
        x: &Vector<R>,
        dx: &Vector<R>,
        k: usize,
        a: &mut Vector<R>,
        b: &mut Vector<R>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        return self.inner.points.param_second(da, x, dx, k, a, b);
        #[cfg(not(feature = "cuda"))]
        bail!(Unsupported, "oxpetsc was built without the cuda feature")
    }

    /// Fills `mat` with the Jacobian of the function as set at `x`, as `AdJacobian::compute`.
    /// Collective.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the vectors are not in CUDA memory.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn jacobian<const D: usize>(
        &mut self,
        ad: &crate::AdJacobian<R>,
        x: &Vector<R>,
        mat: &mut oxpetsc_mat::CsrMat<R>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        return self.inner.points.jacobian::<D>(ad, x, mat);
        #[cfg(not(feature = "cuda"))]
        bail!(Unsupported, "oxpetsc was built without the cuda feature")
    }

    /// Fills `mat` with the Jacobian at `x` and `mdot` with its derivative along the tangent
    /// `dx`, by nested dual numbers. Collective.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the vectors are not in CUDA memory.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn jacobian_dual<const D: usize>(
        &mut self,
        ad: &crate::AdJacobian<R>,
        x: &Vector<R>,
        dx: &Vector<R>,
        mat: &mut oxpetsc_mat::CsrMat<R>,
        mdot: &mut oxpetsc_mat::CsrMat<R>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        return self.inner.points.jacobian_dual::<D>(ad, x, dx, mat, mdot);
        #[cfg(not(feature = "cuda"))]
        bail!(Unsupported, "oxpetsc was built without the cuda feature")
    }
}

/// `values`, or one zero if there are none: device arrays are not empty.
#[cfg(feature = "cuda")]
fn pad(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        vec![0.0]
    } else {
        values.to_vec()
    }
}
