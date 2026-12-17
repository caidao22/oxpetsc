//! A function given point by point on a grid, bound to the nonlinear solver.

use crate::{AdJacobian, AdProduct, Da, PointFunction};
use oxpetsc_core::{RealScalar, Result, ensure};
use oxpetsc_ksp::Hierarchy;
use oxpetsc_mat::{CsrMat, FdColoring};
use oxpetsc_snes::{JacobianMethod, NonlinearProblem};
use oxpetsc_vec::{Layout, Vector};
use std::cell::RefCell;
use std::sync::Arc;

/// `F(x) = 0` for a function given point by point on a grid, with every derivative by automatic
/// differentiation: the Jacobian matrix with [`AdJacobian`], Jacobian-vector products with
/// [`AdProduct`], and the grid's coloring for finite differences.
///
/// The Jacobian matrix and the derivatives' work space are created when first needed and kept,
/// so a problem solved repeatedly sets up once.
///
/// The grid is the hierarchy for multigrid. With `-mg_coarse_operators rediscretize`, the
/// Jacobians of the coarse levels are those of the same function on the coarse grids, by AD or,
/// with `-snes_jacobian fd`, by finite differences, so the
/// function must take the grid size from the patch ([`Patch::mx`](crate::Patch::mx)).
///
/// # Examples
///
/// Solves `x_i^2 = 2` at every point of a grid.
///
/// ```
/// use oxpetsc_core::{Comm, Scalar};
/// use oxpetsc_dm::{DaBuilder, GridResidual, Patch, PointFunction};
/// use oxpetsc_snes::Snes;
///
/// struct F;
/// impl PointFunction<1> for F {
///     fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
///         let [u] = x[0];
///         [u * u - S::from_f64(2.0)]
///     }
/// }
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let da = DaBuilder::new_1d(&Comm::serial(), 3).build()?;
/// let mut x = da.global_vector::<f64>();
/// x.set(1.0);
/// let info = Snes::new(da.comm()).solve(&mut GridResidual::new(&da, &F)?, &mut x)?;
/// assert!(info.reason.converged());
/// assert!((x.as_slice()[0] - 2.0_f64.sqrt()).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
pub struct GridResidual<'a, T: RealScalar, F, const D: usize> {
    da: &'a Da,
    fun: &'a F,
    local: RefCell<Vec<T>>,
    matrix: Option<CsrMat<T>>,
    ad: Option<AdJacobian<T>>,
    product: RefCell<Option<AdProduct<T>>>,
    // The coarse grids of multigrid, coarsest first, with their Jacobians' work space.
    coarse: Vec<Coarse<T>>,
    // The function on the communicator's CUDA device, if it has GPU code there.
    #[cfg(feature = "cuda")]
    device: RefCell<OnDevice>,
}

/// Whether a function runs on the device: not yet known, no device, yes, or not, and why.
#[cfg(feature = "cuda")]
enum OnDevice {
    Unknown,
    No,
    Yes(Box<crate::cuda::DevicePoints>),
    Unavailable(String),
}

/// A coarse grid's Jacobian work space: AD, or finite differences with `F` at the state.
struct Coarse<T: RealScalar> {
    ad: AdJacobian<T>,
    fd: Option<(FdColoring<T>, Vector<T>, Vec<T>)>,
    // The function on the coarse grid on the device, when the fine grid's runs there.
    #[cfg(feature = "cuda")]
    device: Option<crate::cuda::DevicePoints>,
}

impl<'a, T: RealScalar, F: PointFunction<D>, const D: usize> GridResidual<'a, T, F, D> {
    /// Binds `fun` to `da`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `D` is not the grid's number of degrees of freedom.
    #[track_caller]
    pub fn new(da: &'a Da, fun: &'a F) -> Result<Self> {
        ensure!(
            D == da.dof(),
            Incompatible,
            "a function with {D} values per point on a grid with {} degrees of freedom",
            da.dof()
        );
        Ok(GridResidual {
            da,
            fun,
            local: RefCell::new(da.local_vec()),
            matrix: None,
            ad: None,
            product: RefCell::new(None),
            coarse: Vec::new(),
            #[cfg(feature = "cuda")]
            device: RefCell::new(OnDevice::Unknown),
        })
    }

    /// The function on the communicator's CUDA device, or `None` without a device.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the communicator has a device but the function has no GPU code there
    /// ([`load_device_kernels`](crate::load_device_kernels)), or `T` is not `f64`.
    #[cfg(feature = "cuda")]
    #[track_caller]
    fn device(&self) -> Result<Option<std::cell::RefMut<'_, crate::cuda::DevicePoints>>> {
        let mut state = self.device.borrow_mut();
        if let OnDevice::Unknown = *state {
            *state = match self.da.comm().device().cuda() {
                None => OnDevice::No,
                Some(_) if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f64>() => {
                    OnDevice::Unavailable("pointwise functions run on GPUs in f64 only".into())
                }
                Some(cuda) => match crate::device::find::<F, D>() {
                    Ok(Some((kernels, at))) => {
                        let flops = self.fun.flops();
                        let points = crate::cuda::DevicePoints::new(
                            cuda, self.da, self.fun, flops, kernels, at,
                        )?;
                        OnDevice::Yes(Box::new(points))
                    }
                    Ok(None) => OnDevice::Unavailable(format!(
                        "{} has no GPU code; compile it with oxpetsc_build::point_functions and \
                         load it with load_device_kernels",
                        std::any::type_name::<F>()
                    )),
                    Err(why) => OnDevice::Unavailable(why),
                },
            };
        }
        if let OnDevice::Unavailable(why) = &*state {
            oxpetsc_core::bail!(Unsupported, "{why}");
        }
        Ok(std::cell::RefMut::filter_map(state, |s| match s {
            OnDevice::Yes(p) => Some(&mut **p),
            _ => None,
        })
        .ok())
    }
}

/// `v` as a vector of `f64`, which it is when the device runs the function.
#[cfg(feature = "cuda")]
fn as_f64<T: RealScalar>(v: &Vector<T>) -> &Vector<f64> {
    (v as &dyn std::any::Any)
        .downcast_ref()
        .expect("the device runs functions of f64")
}

/// As [`as_f64`], for writing.
#[cfg(feature = "cuda")]
fn as_f64_mut<T: RealScalar>(v: &mut Vector<T>) -> &mut Vector<f64> {
    (v as &mut dyn std::any::Any)
        .downcast_mut()
        .expect("the device runs functions of f64")
}

impl<T: RealScalar, F: PointFunction<D>, const D: usize> NonlinearProblem<T>
    for GridResidual<'_, T, F, D>
{
    fn layout(&self) -> &Arc<Layout> {
        self.da.layout()
    }

    fn residual(&self, x: &Vector<T>, f: &mut Vector<T>) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(mut d) = self.device()? {
            return d.residual(self.da, as_f64(x), as_f64_mut(f));
        }
        self.da
            .eval_points(self.fun, x, f, &mut self.local.borrow_mut())
    }

    fn create_matrix(&mut self) -> Result<()> {
        if self.matrix.is_none() {
            self.matrix = Some(self.da.create_matrix()?);
        }
        Ok(())
    }

    fn matrix(&self) -> Option<&CsrMat<T>> {
        self.matrix.as_ref()
    }

    fn jacobian(&mut self, x: &Vector<T>) -> Result<()> {
        self.create_matrix()?;
        let da = self.da;
        #[cfg(feature = "cuda")]
        drop(self.device()?);
        let ad = self.ad.get_or_insert_with(|| AdJacobian::new(da));
        #[cfg(feature = "cuda")]
        {
            if let OnDevice::Yes(d) = self.device.get_mut() {
                let j = self.matrix.as_mut().expect("created above");
                let ad = (ad as &mut dyn std::any::Any)
                    .downcast_mut()
                    .expect("the device runs functions of f64");
                let j = (j as &mut dyn std::any::Any)
                    .downcast_mut()
                    .expect("the device runs functions of f64");
                return d.jacobian::<D>(ad, as_f64(x), j);
            }
        }
        let j = self.matrix.as_mut().expect("created above");
        ad.compute(self.fun, x, j)
    }

    fn coloring(&self) -> Option<Vec<u32>> {
        Some(self.da.coloring())
    }

    /// The constants of each component.
    fn near_null_space(&self) -> Option<oxpetsc_ksp::NullSpace<T>> {
        let layout = self.da.layout();
        let dof = self.da.dof();
        let vectors = (0..dof)
            .map(|c| {
                let values = (0..layout.local_size())
                    .map(|i| if i % dof == c { T::one() } else { T::zero() })
                    .collect();
                Vector::from_vec(layout, values)
            })
            .collect::<Result<Vec<_>>>()
            .ok()?;
        oxpetsc_ksp::NullSpace::new(layout, false, vectors).ok()
    }

    fn product(&self, x: &Vector<T>, a: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(mut d) = self.device()? {
            return d.product(self.da, as_f64(x), as_f64(a), as_f64_mut(y));
        }
        let da = self.da;
        self.product
            .borrow_mut()
            .get_or_insert_with(|| AdProduct::new(da))
            .apply(self.fun, x, a, y)
    }

    fn hierarchy(&self) -> Option<Arc<dyn Hierarchy<T>>> {
        Some(Arc::new(self.da.clone()))
    }

    fn coarse_jacobians(
        &mut self,
        states: &[Vector<T>],
        method: JacobianMethod,
        jacobians: &mut Vec<CsrMat<T>>,
    ) -> Result<()> {
        let fits = |c: &[Coarse<T>]| {
            c.len() == states.len()
                && c.iter()
                    .zip(states)
                    .all(|(c, s)| c.ad.da().layout().same(s.layout()))
        };
        if !fits(&self.coarse) {
            let mut grids = Vec::with_capacity(states.len());
            for _ in states {
                grids.push(grids.last().unwrap_or(self.da).coarsen()?);
            }
            grids.reverse();
            #[cfg(feature = "cuda")]
            drop(self.device()?);
            let mut coarse = Vec::with_capacity(grids.len());
            for g in &grids {
                coarse.push(Coarse {
                    ad: AdJacobian::new(g),
                    fd: None,
                    #[cfg(feature = "cuda")]
                    device: match self.device.get_mut() {
                        OnDevice::Yes(d) => Some(d.on_grid(g, self.fun)?),
                        _ => None,
                    },
                });
            }
            self.coarse = coarse;
            ensure!(
                fits(&self.coarse),
                Incompatible,
                "the states do not have the layouts of the coarsened grids"
            );
        }
        if jacobians.len() != states.len()
            || jacobians
                .iter()
                .zip(states)
                .any(|(j, s)| !j.rows().same(s.layout()))
        {
            jacobians.clear();
            for c in &self.coarse {
                jacobians.push(c.ad.da().create_matrix()?);
            }
        }
        for ((c, s), j) in self.coarse.iter_mut().zip(states).zip(jacobians) {
            let JacobianMethod::Fd {
                step,
                error_rel,
                umin,
            } = method
            else {
                #[cfg(feature = "cuda")]
                if let Some(d) = &mut c.device {
                    let ad = (&mut c.ad as &mut dyn std::any::Any)
                        .downcast_mut()
                        .expect("the device runs functions of f64");
                    let j = (j as &mut dyn std::any::Any)
                        .downcast_mut()
                        .expect("the device runs functions of f64");
                    d.jacobian::<D>(ad, as_f64(s), j)?;
                    continue;
                }
                c.ad.compute(self.fun, s, j)?;
                continue;
            };
            let da = c.ad.da();
            if c.fd.is_none() {
                let fd = FdColoring::new(da.create_matrix()?, &da.coloring())?;
                c.fd = Some((fd, da.global_vector(), da.local_vec()));
            }
            let (fd, fx, local) = c.fd.as_mut().expect("created above");
            fd.set_step(step).set_parameters(error_rel, umin)?;
            da.eval_points(self.fun, s, fx, local)?;
            let mut f = |a: &Vector<T>, b: &mut Vector<T>| da.eval_points(self.fun, a, b, local);
            fd.compute(&mut f, s, fx)?;
            let (diag, offd) = j.blocks_mut();
            diag.values_mut()
                .copy_from_slice(fd.matrix().diag_block().values());
            offd.values_mut()
                .copy_from_slice(fd.matrix().offd_block().values());
        }
        Ok(())
    }
}

impl<T: RealScalar, F, const D: usize> std::fmt::Debug for GridResidual<'_, T, F, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GridResidual")
            .field("dof", &D)
            .finish_non_exhaustive()
    }
}
