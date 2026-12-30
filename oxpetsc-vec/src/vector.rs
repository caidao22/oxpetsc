//! Distributed vectors (PETSc's `Vec`).

use crate::Layout;
use oxpetsc_core::{MemSpace, RealScalar, ReduceOp, Result, Scalar, bail, ensure, log, log_event};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// Vector norms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormType {
    /// Sum of absolute values.
    One,
    /// Euclidean norm.
    Two,
    /// Largest absolute value.
    Infinity,
}

/// A distributed vector. Each process stores the entries its [`Layout`] assigns to it, in the
/// layout's [`MemSpace`].
///
/// Operations that combine vectors require the same layout. Reductions such as
/// [`Vector::dot`] and [`Vector::norm`] are collective. Elementwise operations are local.
///
/// Host code reads and writes the entries of a host vector with [`Vector::as_slice`] and
/// [`Vector::as_mut_slice`]. In other memory spaces it copies them explicitly, with
/// [`Vector::host_view`], [`Vector::host_view_mut`], [`Vector::copy_to_host`], and
/// [`Vector::copy_from_host`]. Kernels, which run in the vector's memory space, use
/// [`Vector::cpu`] and [`Vector::cpu_mut`].
///
/// # Examples
///
/// ```
/// use oxpetsc_core::Comm;
/// use oxpetsc_vec::{Layout, NormType, Vector};
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// // A parallel program passes `env.world()` instead of the serial communicator.
/// let layout = Layout::from_global(&Comm::serial(), 3)?;
/// let x = Vector::<f64>::from_vec(&layout, vec![3.0, 0.0, 4.0])?;
/// let mut y = x.duplicate();
/// y.set(1.0);
/// y.axpy(2.0, &x)?;
/// assert_eq!(y.as_slice(), [7.0, 1.0, 9.0]);
/// assert_eq!(x.norm(NormType::Two)?, 5.0);
/// assert_eq!(x.dot(&y)?, 57.0);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Vector<T: Scalar> {
    layout: Arc<Layout>,
    // The entries in host or separate memory; empty in CUDA memory.
    data: Vec<T>,
    #[cfg(feature = "cuda")]
    dev: Option<DevVec>,
}

#[cfg(feature = "cuda")]
use crate::cuda::DevVec;

/// Local indices for [`Vector::gather`] and [`Vector::scatter`], copied to the memory space of
/// the communicator's device.
#[derive(Debug)]
pub struct Indices {
    host: Vec<usize>,
    // One past the largest index, or 0.
    bound: usize,
    space: MemSpace,
    #[cfg(feature = "cuda")]
    dev: Option<crate::cuda::DeviceArray<u64>>,
}

impl Indices {
    /// The indices `idx` for vectors on `comm`.
    ///
    /// # Errors
    ///
    /// `Device` if the copy to CUDA memory fails.
    #[track_caller]
    pub fn new(comm: &oxpetsc_core::Comm, idx: Vec<usize>) -> Result<Indices> {
        let bound = idx.iter().max().map_or(0, |&m| m + 1);
        #[cfg(feature = "cuda")]
        let dev = match comm.device().cuda() {
            Some(c) => {
                let wide: Vec<u64> = idx.iter().map(|&i| i as u64).collect();
                Some(crate::cuda::DeviceArray::from_host(c, &wide)?)
            }
            None => None,
        };
        Ok(Indices {
            host: idx,
            bound,
            space: comm.device().space(),
            #[cfg(feature = "cuda")]
            dev,
        })
    }

    /// The indices.
    pub fn as_slice(&self) -> &[usize] {
        &self.host
    }

    #[track_caller]
    fn check<T: Scalar>(&self, n: usize, x: &Vector<T>) -> Result<()> {
        ensure!(
            self.host.len() == n && self.bound <= x.local_len() && self.space == x.layout.space(),
            Incompatible,
            "{} indices below {} in {:?} memory for {n} entries from {} in {:?} memory",
            self.host.len(),
            self.bound,
            self.space,
            x.local_len(),
            x.layout.space()
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn device_ptr(&self) -> u64 {
        self.dev.as_ref().expect("checked: CUDA memory").ptr()
    }
}

/// The device entries of a vector whose layout matched one in CUDA memory.
#[cfg(feature = "cuda")]
fn dev<U: Scalar>(v: &Vector<U>) -> &DevVec {
    v.dev
        .as_ref()
        .expect("vectors with the same layout share a memory space")
}

/// Partial sums per SIMD lane, so the compiler can vectorize reductions without reordering
/// floating-point additions itself. The sums of one or two vectors take 128 bytes of lanes
/// (16 doubles): AVX2 adds have a latency of 4 cycles and issue 2 per cycle, so 4 or more
/// accumulators keep them busy. More vectors take 64 bytes each, to stay within 16 registers.
/// The lane count, not the instruction set, fixes the order of the sums, so every CPU gets
/// the same result.
fn lane_bytes(vectors: usize) -> usize {
    if vectors <= 2 { 128 } else { 64 }
}

/// Calls `$f::<..., L>($args)` with `L` lanes of `$bytes` bytes of the entry size `$size`.
macro_rules! with_lanes {
    ($bytes:expr, $size:expr, $f:ident::<$($g:ty),*>($($a:expr),*)) => {
        match $bytes / $size {
            32 => $f::<$($g,)* 32>($($a),*),
            16 => $f::<$($g,)* 16>($($a),*),
            4 => $f::<$($g,)* 4>($($a),*),
            _ => $f::<$($g,)* 8>($($a),*),
        }
    };
}

/// Bytes of `x` per block in [`Vector::mdot`].
const MDOT_BLOCK_BYTES: usize = 8192;

/// `out += d`.
fn add<T: Scalar, const N: usize>(out: &mut [T], d: [T; N]) {
    out.iter_mut().zip(d).for_each(|(o, d)| *o += d);
}

/// The products `sum_i x[i] conj(y[i])` for `N` vectors in one pass over `x`.
pub(crate) fn dots<T: Scalar, const N: usize>(x: &[T], ys: [&[T]; N]) -> [T; N] {
    assert!(ys.iter().all(|y| y.len() == x.len()));
    with_lanes!(
        lane_bytes(N),
        std::mem::size_of::<T>(),
        dots_dispatch::<T, N>(x, ys)
    )
}

fn dots_dispatch<T: Scalar, const N: usize, const L: usize>(x: &[T], ys: [&[T]; N]) -> [T; N] {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return unsafe { dots_avx2::<T, N, L>(x, ys) };
    }
    dots_kernel::<T, N, L>(x, ys)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dots_avx2<T: Scalar, const N: usize, const L: usize>(x: &[T], ys: [&[T]; N]) -> [T; N] {
    dots_kernel::<T, N, L>(x, ys)
}

#[inline(always)]
fn dots_kernel<T: Scalar, const N: usize, const L: usize>(x: &[T], ys: [&[T]; N]) -> [T; N] {
    let mut acc = [[T::zero(); L]; N];
    let body = x.len() - x.len() % L;
    for i in (0..body).step_by(L) {
        let c = &x[i..i + L];
        for (a, y) in acc.iter_mut().zip(&ys) {
            let y = &y[i..i + L];
            for l in 0..L {
                a[l] += c[l] * y[l].conj();
            }
        }
    }
    let mut sums = [T::zero(); N];
    for ((s, a), y) in sums.iter_mut().zip(&acc).zip(&ys) {
        *s = lanes_sum(a);
        for i in body..x.len() {
            *s += x[i] * y[i].conj();
        }
    }
    sums
}

/// `sum_i |x[i]|^2`, with partial sums per lane as [`dots`].
pub(crate) fn sum_sqr<T: Scalar>(x: &[T]) -> T::Real {
    with_lanes!(
        lane_bytes(1),
        std::mem::size_of::<T::Real>(),
        sum_sqr_dispatch::<T>(x)
    )
}

fn sum_sqr_dispatch<T: Scalar, const L: usize>(x: &[T]) -> T::Real {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return unsafe { sum_sqr_avx2::<T, L>(x) };
    }
    sum_sqr_kernel::<T, L>(x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_sqr_avx2<T: Scalar, const L: usize>(x: &[T]) -> T::Real {
    sum_sqr_kernel::<T, L>(x)
}

#[inline(always)]
fn sum_sqr_kernel<T: Scalar, const L: usize>(x: &[T]) -> T::Real {
    let mut acc = [<T::Real as Scalar>::zero(); L];
    let chunks = x.chunks_exact(L);
    let rest = chunks.remainder();
    for c in chunks {
        for l in 0..L {
            acc[l] += c[l].abs_sqr();
        }
    }
    let mut s = lanes_sum(&acc);
    for v in rest {
        s += v.abs_sqr();
    }
    s
}

/// `max_i |x[i]|`, NaN if an entry is NaN.
pub(crate) fn max_abs<T: Scalar>(x: &[T]) -> T::Real {
    use oxpetsc_core::RealScalar;
    x.iter().fold(<T::Real as Scalar>::zero(), |m, v| {
        let a = v.abs();
        if a.is_nan() || m.is_nan() {
            a + m
        } else {
            m.max(a)
        }
    })
}

/// Pairwise sum of the lanes.
#[inline(always)]
fn lanes_sum<T: Scalar, const L: usize>(a: &[T; L]) -> T {
    let mut v = *a;
    let mut w = L;
    while w > 1 {
        w /= 2;
        for l in 0..w {
            let u = v[l + w];
            v[l] += u;
        }
    }
    v[0]
}

pub(crate) fn flops(n: usize) {
    log::add_flops(n as f64);
}

impl<T: Scalar> Vector<T> {
    /// Creates a vector of zeros.
    pub fn new(layout: &Arc<Layout>) -> Self {
        #[cfg(feature = "cuda")]
        if let Some(c) = layout.comm().device().cuda() {
            return Vector {
                layout: layout.clone(),
                data: Vec::new(),
                dev: Some(DevVec::zeros::<T>(c, layout.local_size())),
            };
        }
        Vector {
            layout: layout.clone(),
            data: vec![T::zero(); layout.local_size()],
            #[cfg(feature = "cuda")]
            dev: None,
        }
    }

    /// Creates a vector from this process's entries, copied to the layout's memory space.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `data` does not have the local size of `layout`.
    #[track_caller]
    pub fn from_vec(layout: &Arc<Layout>, data: Vec<T>) -> Result<Self> {
        ensure!(
            data.len() == layout.local_size(),
            Incompatible,
            "{} local values do not match the local size {}",
            data.len(),
            layout.local_size()
        );
        let _e = (layout.space() != MemSpace::Host).then(|| log_event!("VecCopyFromHost"));
        #[cfg(feature = "cuda")]
        if let Some(c) = layout.comm().device().cuda() {
            return Ok(Vector {
                layout: layout.clone(),
                data: Vec::new(),
                dev: Some(DevVec::from_host(c, &data)),
            });
        }
        Ok(Vector {
            layout: layout.clone(),
            data,
            #[cfg(feature = "cuda")]
            dev: None,
        })
    }

    /// A vector of zeros with the same layout.
    pub fn duplicate(&self) -> Self {
        Vector::new(&self.layout)
    }

    /// The device address of the entries in CUDA memory, for kernels started with
    /// [`crate::cuda::launch`]; `None` in other memory.
    #[cfg(feature = "cuda")]
    pub fn device_ptr(&self) -> Option<u64> {
        self.dev.as_ref().map(DevVec::address)
    }

    /// As [`Vector::device_ptr`], for kernels that write the entries.
    #[cfg(feature = "cuda")]
    pub fn device_ptr_mut(&mut self) -> Option<u64> {
        self.dev.as_ref().map(DevVec::address)
    }

    /// The layout.
    pub fn layout(&self) -> &Arc<Layout> {
        &self.layout
    }

    /// The communicator.
    pub fn comm(&self) -> &oxpetsc_core::Comm {
        self.layout.comm()
    }

    #[track_caller]
    fn assert_host(&self) {
        assert!(
            self.layout.space() == MemSpace::Host,
            "the vector is in {:?} memory; use host_view() or copy_to_host()",
            self.layout.space()
        );
    }

    /// This process's entries.
    ///
    /// # Panics
    ///
    /// If the vector is not in host memory.
    #[track_caller]
    pub fn as_slice(&self) -> &[T] {
        self.assert_host();
        &self.data
    }

    /// This process's entries, for writing.
    ///
    /// # Panics
    ///
    /// If the vector is not in host memory.
    #[track_caller]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.assert_host();
        &mut self.data
    }

    /// Returns this process's entries, copied to host memory.
    ///
    /// # Panics
    ///
    /// If copying from the device fails.
    pub fn into_vec(self) -> Vec<T> {
        let _e = (self.layout.space() != MemSpace::Host).then(|| log_event!("VecCopyToHost"));
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            return d.to_host().unwrap_or_else(|e| panic!("{e}"));
        }
        self.data
    }

    /// The number of entries this process stores.
    fn local_len(&self) -> usize {
        self.layout.local_size()
    }

    /// This process's entries for a kernel that runs on the CPU, which reaches host and
    /// separate memory.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the memory space has no CPU kernels.
    #[track_caller]
    pub fn cpu(&self) -> Result<&[T]> {
        match self.layout.space() {
            MemSpace::Host | MemSpace::Separate => Ok(&self.data),
            #[allow(unreachable_patterns)]
            space => bail!(Unsupported, "no CPU kernel for {space:?} memory"),
        }
    }

    /// This process's entries for writing by a kernel that runs on the CPU, as [`Vector::cpu`].
    ///
    /// # Errors
    ///
    /// `Unsupported` if the memory space has no CPU kernels.
    #[track_caller]
    pub fn cpu_mut(&mut self) -> Result<&mut [T]> {
        self.cpu()?;
        Ok(&mut self.data)
    }

    /// The entries in host memory, for reading: borrowed for a host vector, copied otherwise.
    ///
    /// # Panics
    ///
    /// If copying from the device fails.
    pub fn host_view(&self) -> HostView<'_, T> {
        if self.layout.space() == MemSpace::Host {
            return HostView(std::borrow::Cow::Borrowed(&self.data));
        }
        let _e = log_event!("VecCopyToHost");
        HostView(std::borrow::Cow::Owned(self.host_copy()))
    }

    /// A copy of the entries in host memory.
    fn host_copy(&self) -> Vec<T> {
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            return d.to_host().unwrap_or_else(|e| panic!("{e}"));
        }
        self.data.clone()
    }

    /// The entries in host memory, for writing. For a vector in another memory space the
    /// entries are copied in now and copied back when the view is dropped.
    ///
    /// # Panics
    ///
    /// If copying from the device fails.
    pub fn host_view_mut(&mut self) -> HostViewMut<'_, T> {
        let copy = (self.layout.space() != MemSpace::Host).then(|| {
            let _e = log_event!("VecCopyToHost");
            self.host_copy()
        });
        HostViewMut { vector: self, copy }
    }

    /// Copies this process's entries into `out`.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `out` does not have the local size.
    /// - `Device` if copying from the device fails.
    #[track_caller]
    pub fn copy_to_host(&self, out: &mut [T]) -> Result<()> {
        ensure!(
            out.len() == self.local_len(),
            Incompatible,
            "{} values do not match the local size {}",
            out.len(),
            self.local_len()
        );
        let _e = log_event!("VecCopyToHost");
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            return d.copy_to_host(out);
        }
        out.copy_from_slice(&self.data);
        Ok(())
    }

    /// Sets this process's entries from `src`, in host memory.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `src` does not have the local size.
    #[track_caller]
    pub fn copy_from_host(&mut self, src: &[T]) -> Result<()> {
        ensure!(
            src.len() == self.local_len(),
            Incompatible,
            "{} values do not match the local size {}",
            src.len(),
            self.local_len()
        );
        let _e = log_event!("VecCopyFromHost");
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            d.copy_from_host(src);
            return Ok(());
        }
        self.data.copy_from_slice(src);
        Ok(())
    }

    #[track_caller]
    fn check<U: Scalar>(&self, other: &Vector<U>) -> Result<()> {
        ensure!(
            self.layout.same(&other.layout),
            Incompatible,
            "vector layouts differ: global sizes {} and {}",
            self.layout.global_size(),
            other.layout.global_size()
        );
        Ok(())
    }

    /// Sets every entry to `a`.
    pub fn set(&mut self, a: T) {
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            return d.set(a);
        }
        self.data.fill(a);
    }

    /// Copies the entries of `x`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn copy_from(&mut self, x: &Vector<T>) -> Result<()> {
        self.check(x)?;
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            d.copy_from(dev(x));
            return Ok(());
        }
        self.data.copy_from_slice(&x.data);
        Ok(())
    }

    /// `self = a * self`.
    pub fn scale(&mut self, a: T) {
        let _e = log_event!("VecScale");
        flops(self.local_len());
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            return d.scale(a);
        }
        self.data.iter_mut().for_each(|v| *v *= a);
    }

    /// `self = self + a * x`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn axpy(&mut self, a: T, x: &Vector<T>) -> Result<()> {
        self.check(x)?;
        let _e = log_event!("VecAXPY");
        flops(2 * self.local_len());
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            d.axpy("axpy", a, dev(x));
            return Ok(());
        }
        self.data
            .iter_mut()
            .zip(&x.data)
            .for_each(|(s, &xi)| *s += a * xi);
        Ok(())
    }

    /// `self = x + a * self`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn aypx(&mut self, a: T, x: &Vector<T>) -> Result<()> {
        self.check(x)?;
        let _e = log_event!("VecAYPX");
        flops(2 * self.local_len());
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            d.axpy("aypx", a, dev(x));
            return Ok(());
        }
        self.data
            .iter_mut()
            .zip(&x.data)
            .for_each(|(s, &xi)| *s = xi + a * *s);
        Ok(())
    }

    /// `self = a * x + b * self`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn axpby(&mut self, a: T, b: T, x: &Vector<T>) -> Result<()> {
        self.check(x)?;
        let _e = log_event!("VecAXPBY");
        flops(3 * self.local_len());
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            d.axpby(a, b, dev(x));
            return Ok(());
        }
        self.data
            .iter_mut()
            .zip(&x.data)
            .for_each(|(s, &xi)| *s = a * xi + b * *s);
        Ok(())
    }

    /// `self = a * x + b * y + c * self`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` or `y` has a different layout.
    #[track_caller]
    pub fn axpbypcz(&mut self, a: T, b: T, c: T, x: &Vector<T>, y: &Vector<T>) -> Result<()> {
        self.check(x)?;
        self.check(y)?;
        let _e = log_event!("VecAXPBYPCZ");
        flops(5 * self.local_len());
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            d.axpbypcz(a, b, c, dev(x), dev(y));
            return Ok(());
        }
        for ((s, &xi), &yi) in self.data.iter_mut().zip(&x.data).zip(&y.data) {
            *s = a * xi + b * yi + c * *s;
        }
        Ok(())
    }

    /// `self = a * x + y`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` or `y` has a different layout.
    #[track_caller]
    pub fn waxpy(&mut self, a: T, x: &Vector<T>, y: &Vector<T>) -> Result<()> {
        self.check(x)?;
        self.check(y)?;
        let _e = log_event!("VecWAXPY");
        flops(2 * self.local_len());
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            d.waxpy(a, dev(x), dev(y));
            return Ok(());
        }
        for ((s, &xi), &yi) in self.data.iter_mut().zip(&x.data).zip(&y.data) {
            *s = a * xi + yi;
        }
        Ok(())
    }

    /// `self = self + sum_j alphas[j] * xs[j]`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `alphas` and `xs` differ in length, or if a vector in `xs` has a different
    /// layout.
    #[track_caller]
    pub fn maxpy(&mut self, alphas: &[T], xs: &[&Vector<T>]) -> Result<()> {
        ensure!(
            alphas.len() == xs.len(),
            Incompatible,
            "{} coefficients for {} vectors",
            alphas.len(),
            xs.len()
        );
        for x in xs {
            self.check(x)?;
        }
        let _e = log_event!("VecMAXPY");
        flops(2 * self.local_len() * xs.len());
        // As in PETSc, the first len % 4 vectors go in one pass, then four per pass.
        let split = xs.len() % 4;
        let groups = std::iter::once((&alphas[..split], &xs[..split]))
            .chain(alphas[split..].chunks(4).zip(xs[split..].chunks(4)));
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            let x: Vec<&DevVec> = xs.iter().map(|x| dev(x)).collect();
            d.maxpy(alphas, &x, split);
            return Ok(());
        }
        let d = &mut self.data;
        for group in groups {
            match group {
                ([], []) => {}
                (&[a], [x]) => {
                    for (s, &x) in d.iter_mut().zip(&x.data) {
                        *s += a * x;
                    }
                }
                (&[a, b], [x, y]) => {
                    for ((s, &x), &y) in d.iter_mut().zip(&x.data).zip(&y.data) {
                        *s += a * x + b * y;
                    }
                }
                (&[a, b, c], [x, y, z]) => {
                    for (((s, &x), &y), &z) in d.iter_mut().zip(&x.data).zip(&y.data).zip(&z.data) {
                        *s += a * x + b * y + c * z;
                    }
                }
                (&[a, b, c, e], [x, y, z, w]) => {
                    let it = d.iter_mut().zip(&x.data).zip(&y.data).zip(&z.data);
                    for ((((s, &x), &y), &z), &w) in it.zip(&w.data) {
                        *s += a * x + b * y + c * z + e * w;
                    }
                }
                _ => unreachable!("groups hold at most four vectors"),
            }
        }
        Ok(())
    }

    /// `self[i] = x[i] * y[i]`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` or `y` has a different layout.
    #[track_caller]
    pub fn pointwise_mult(&mut self, x: &Vector<T>, y: &Vector<T>) -> Result<()> {
        self.check(x)?;
        self.check(y)?;
        flops(self.local_len());
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            d.pointwise("pmult", dev(x), dev(y));
            return Ok(());
        }
        for ((s, &xi), &yi) in self.data.iter_mut().zip(&x.data).zip(&y.data) {
            *s = xi * yi;
        }
        Ok(())
    }

    /// `self[i] = x[i] / y[i]`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` or `y` has a different layout.
    #[track_caller]
    pub fn pointwise_divide(&mut self, x: &Vector<T>, y: &Vector<T>) -> Result<()> {
        self.check(x)?;
        self.check(y)?;
        flops(self.local_len());
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            d.pointwise("pdiv", dev(x), dev(y));
            return Ok(());
        }
        for ((s, &xi), &yi) in self.data.iter_mut().zip(&x.data).zip(&y.data) {
            *s = xi / yi;
        }
        Ok(())
    }

    /// The inner product `sum_i self[i] * conj(y[i])`, as PETSc's `VecDot(self, y)`. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `y` has a different layout.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn dot(&self, y: &Vector<T>) -> Result<T> {
        self.check(y)?;
        let _e = log_event!("VecDot");
        flops((2 * self.local_len()).saturating_sub(1));
        let local = self.local_dot(y)?;
        self.comm().all_reduce(local, ReduceOp::Sum)
    }

    /// This process's part of [`Vector::dot`].
    pub(crate) fn local_dot(&self, y: &Vector<T>) -> Result<T> {
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            return Ok(d.dots::<T>(&[dev(y)])?[0]);
        }
        let [local] = dots(&self.data, [&y.data]);
        Ok(local)
    }

    /// The inner products with several vectors, in one reduction. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if a vector in `ys` has a different layout.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn mdot(&self, ys: &[&Vector<T>]) -> Result<Vec<T>> {
        for y in ys {
            self.check(y)?;
        }
        let _e = log_event!("VecMDot");
        flops((2 * self.local_len()).saturating_sub(1) * ys.len());
        let mut local = Vec::with_capacity(ys.len());
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            let ys: Vec<&DevVec> = ys.iter().map(|y| dev(y)).collect();
            local = d.dots::<T>(&ys)?;
            self.comm().all_reduce_in_place(&mut local, ReduceOp::Sum)?;
            return Ok(local);
        }
        // Blocks of x stay in cache while every group of vectors passes over them, so x is read
        // from memory once.
        local.resize(ys.len(), T::zero());
        let n = self.data.len();
        let block = (MDOT_BLOCK_BYTES / std::mem::size_of::<T>()).max(1);
        let data: Vec<&[T]> = ys.iter().map(|y| &y.data[..]).collect();
        for start in (0..n).step_by(block) {
            let end = (start + block).min(n);
            let x = &self.data[start..end];
            let r = |k: usize| &data[k][start..end];
            for (g, out) in local.chunks_mut(4).enumerate() {
                let k = 4 * g;
                match out.len() {
                    1 => out[0] += dots(x, [r(k)])[0],
                    2 => add(out, dots(x, [r(k), r(k + 1)])),
                    3 => add(out, dots(x, [r(k), r(k + 1), r(k + 2)])),
                    _ => add(out, dots(x, [r(k), r(k + 1), r(k + 2), r(k + 3)])),
                }
            }
        }
        self.comm().all_reduce_in_place(&mut local, ReduceOp::Sum)?;
        Ok(local)
    }

    /// A norm. Collective.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn norm(&self, kind: NormType) -> Result<T::Real> {
        let _e = log_event!("VecNorm");
        let comm = self.comm();
        let local = self.local_norm(kind)?;
        match kind {
            NormType::One => comm.all_reduce(local, ReduceOp::Sum),
            NormType::Two => Ok(comm.all_reduce(local, ReduceOp::Sum)?.sqrt()),
            NormType::Infinity => comm.all_reduce(local, ReduceOp::Max),
        }
    }

    /// This process's part of a norm: the sum of the absolute values, of their squares for the
    /// 2-norm, or their maximum.
    pub(crate) fn local_norm(&self, kind: NormType) -> Result<T::Real> {
        let n = self.local_len();
        match kind {
            NormType::One => flops(n),
            NormType::Two => flops(2 * n),
            NormType::Infinity => {}
        }
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            return d.norm_part::<T>(kind);
        }
        Ok(match kind {
            NormType::One => self.data.iter().map(|v| v.abs()).sum(),
            NormType::Two => sum_sqr(&self.data),
            NormType::Infinity => max_abs(&self.data),
        })
    }

    /// The sum over this process's entries of `(|y - x| / (atol + rtol max(|x|, |y|)))^2`, with
    /// `x` this vector, and the number of entries counted (those with a positive tolerance), for
    /// weighted RMS error norms. On the device, for `atol > 0`, in one kernel and no copies.
    ///
    /// # Errors
    ///
    /// `Incompatible` if the vectors differ in layout or memory space.
    #[track_caller]
    pub fn local_wrms_sums(&self, y: &Vector<T>, atol: f64, rtol: f64) -> Result<(f64, f64)> {
        ensure!(
            self.layout.local_size() == y.layout.local_size()
                && self.layout.space() == y.layout.space(),
            Incompatible,
            "vectors of other layouts or memory spaces"
        );
        flops(5 * self.local_len());
        #[cfg(feature = "cuda")]
        if let (Some(d), Some(e)) = (&self.dev, &y.dev) {
            if atol > 0.0 {
                let sum = d.wrms_part::<T>(e, atol, rtol)?;
                return Ok((sum.to_f64(), self.local_len() as f64));
            }
        }
        let (u, v) = (self.host_view(), y.host_view());
        let mut sums = (0.0, 0.0);
        for (&u, &y) in u.iter().zip(v.iter()) {
            let err = (y - u).abs().to_f64();
            let tol = atol + rtol * u.abs().to_f64().max(y.abs().to_f64());
            if tol > 0.0 {
                sums.0 += (err / tol).powi(2);
                sums.1 += 1.0;
            }
        }
        Ok(sums)
    }

    /// Scales the vector to unit 2-norm and returns the norm it had. Collective. A zero vector
    /// stays zero.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn normalize(&mut self) -> Result<T::Real> {
        let norm = self.norm(NormType::Two)?;
        if norm != <T::Real as Scalar>::zero() {
            self.scale(T::from_real(<T::Real as Scalar>::one() / norm));
        }
        Ok(norm)
    }

    /// `self[k] = x[idx[k]]`, or with `add` `self[k] += x[idx[k]]`.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `idx` does not have one index per entry, reaches past `x`, or is in
    /// another memory space.
    #[track_caller]
    pub fn gather(&mut self, x: &Vector<T>, idx: &Indices, add: bool) -> Result<()> {
        idx.check(self.local_len(), x)?;
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            let k = if add { "gadd" } else { "gather" };
            d.indexed(k, dev(x), idx.device_ptr());
            return Ok(());
        }
        for (v, &i) in self.data.iter_mut().zip(&idx.host) {
            *v = if add { *v + x.data[i] } else { x.data[i] };
        }
        Ok(())
    }

    /// `y[idx[k]] = self[k]`.
    ///
    /// # Errors
    ///
    /// As [`Vector::gather`], with `y` for `x`.
    #[track_caller]
    pub fn scatter(&self, idx: &Indices, y: &mut Vector<T>) -> Result<()> {
        idx.check(self.local_len(), y)?;
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            d.indexed("scatter", dev(y), idx.device_ptr());
            return Ok(());
        }
        for (&v, &i) in self.data.iter().zip(&idx.host) {
            y.data[i] = v;
        }
        Ok(())
    }

    /// The sum of all entries. Collective.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn sum(&self) -> Result<T> {
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            return self.comm().all_reduce(d.sum::<T>()?, ReduceOp::Sum);
        }
        let local: T = self.data.iter().copied().sum();
        self.comm().all_reduce(local, ReduceOp::Sum)
    }

    /// A copy converted to another scalar type, rounded to its precision.
    pub fn cast<U: Scalar>(&self) -> Vector<U> {
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            return Vector {
                layout: self.layout.clone(),
                data: Vec::new(),
                dev: Some(d.cast::<U>()),
            };
        }
        Vector {
            layout: self.layout.clone(),
            data: self.data.iter().map(|v| v.cast()).collect(),
            #[cfg(feature = "cuda")]
            dev: None,
        }
    }

    /// Converts the entries of `x` into this vector.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn cast_from<U: Scalar>(&mut self, x: &Vector<U>) -> Result<()> {
        self.check(x)?;
        #[cfg(feature = "cuda")]
        if let Some(d) = &mut self.dev {
            dev(x).cast_into(d);
            return Ok(());
        }
        self.data
            .iter_mut()
            .zip(&x.data)
            .for_each(|(s, &xi)| *s = xi.cast());
        Ok(())
    }
}

/// A vector's entries in host memory, from [`Vector::host_view`].
#[derive(Debug)]
pub struct HostView<'a, T: Clone>(std::borrow::Cow<'a, [T]>);

impl<T: Clone> Deref for HostView<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

/// A vector's entries in host memory for writing, from [`Vector::host_view_mut`]. Dropping it
/// copies the entries back to the vector's memory space.
#[derive(Debug)]
pub struct HostViewMut<'a, T: Scalar> {
    vector: &'a mut Vector<T>,
    copy: Option<Vec<T>>,
}

impl<T: Scalar> Deref for HostViewMut<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.copy.as_deref().unwrap_or(&self.vector.data)
    }
}

impl<T: Scalar> DerefMut for HostViewMut<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        match &mut self.copy {
            Some(c) => c,
            None => &mut self.vector.data,
        }
    }
}

impl<T: Scalar> Drop for HostViewMut<'_, T> {
    fn drop(&mut self) {
        if let Some(c) = self.copy.take() {
            let _e = log_event!("VecCopyFromHost");
            #[cfg(feature = "cuda")]
            if let Some(d) = &mut self.vector.dev {
                return d.copy_from_host(&c);
            }
            self.vector.data = c;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::{Comm, Complex, ErrorKind};

    fn layout(n: i64) -> Arc<Layout> {
        Layout::from_global(&Comm::serial(), n).unwrap()
    }

    #[test]
    fn arithmetic() -> Result<()> {
        let l = layout(3);
        let mut x = Vector::<f64>::from_vec(&l, vec![1.0, 2.0, 3.0])?;
        let mut y = x.duplicate();
        y.set(1.0);
        y.axpy(2.0, &x)?;
        assert_eq!(y.as_slice(), [3.0, 5.0, 7.0]);
        y.aypx(0.5, &x)?;
        assert_eq!(y.as_slice(), [2.5, 4.5, 6.5]);
        y.axpby(2.0, -1.0, &x)?;
        assert_eq!(y.as_slice(), [-0.5, -0.5, -0.5]);
        let w = x.clone();
        x.waxpy(-1.0, &w, &y)?;
        assert_eq!(x.as_slice(), [-1.5, -2.5, -3.5]);
        x.maxpy(&[1.0, 2.0], &[&w, &y])?;
        assert_eq!(x.as_slice(), [-1.5, -1.5, -1.5]);
        x.pointwise_mult(&w, &w)?;
        assert_eq!(x.as_slice(), [1.0, 4.0, 9.0]);
        x.pointwise_divide(&x.clone(), &w)?;
        assert_eq!(x.as_slice(), [1.0, 2.0, 3.0]);
        assert_eq!(x.dot(&w)?, 14.0);
        assert_eq!(x.mdot(&[&w, &y])?, [14.0, -3.0]);
        assert_eq!(x.norm(NormType::One)?, 6.0);
        assert_eq!(x.norm(NormType::Infinity)?, 3.0);
        assert_eq!(x.sum()?, 6.0);
        let mut z = w.clone();
        z.axpbypcz(1.0, 2.0, -1.0, &w, &y)?;
        assert_eq!(z.as_slice(), [-1.0, -1.0, -1.0]);
        let n = x.normalize()?;
        assert_eq!(n, 14.0_f64.sqrt());
        assert!((x.norm(NormType::Two)? - 1.0).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn complex_dot_conjugates_second() -> Result<()> {
        let l = layout(1);
        let x = Vector::from_vec(&l, vec![Complex::<f64>::new(0.0, 1.0)])?;
        let y = Vector::from_vec(&l, vec![Complex::new(1.0, 1.0)])?;
        // i * conj(1 + i) = i * (1 - i) = 1 + i
        assert_eq!(x.dot(&y)?, Complex::new(1.0, 1.0));
        assert_eq!(x.norm(NormType::Two)?, 1.0);
        Ok(())
    }

    #[test]
    fn separate_memory_needs_explicit_copies() -> Result<()> {
        let comm = Comm::serial().with_device(oxpetsc_core::Device::new(MemSpace::Separate)?);
        let l = Layout::from_global(&comm, 3)?;
        let mut x = Vector::from_vec(&l, vec![1.0, 2.0, 3.0])?;
        x.scale(2.0);
        assert_eq!(&*x.host_view(), [2.0, 4.0, 6.0]);
        x.host_view_mut()[0] = -1.0;
        let mut out = [0.0; 3];
        x.copy_to_host(&mut out)?;
        assert_eq!(out, [-1.0, 4.0, 6.0]);
        assert!(std::panic::catch_unwind(|| x.as_slice()[0]).is_err());
        let host = Vector::<f64>::new(&layout(3));
        assert_eq!(x.dot(&host).unwrap_err().kind(), ErrorKind::Incompatible);
        Ok(())
    }

    #[test]
    fn nan_propagates_in_infinity_norm() -> Result<()> {
        let x = Vector::from_vec(&layout(2), vec![f64::NAN, 1.0])?;
        assert!(x.norm(NormType::Infinity)?.is_nan());
        Ok(())
    }

    #[test]
    fn casts_and_layout_checks() -> Result<()> {
        let x = Vector::from_vec(&layout(2), vec![0.1_f64, 2.0])?;
        let single: Vector<f32> = x.cast();
        assert_eq!(single.as_slice(), [0.1_f32, 2.0]);
        let mut back = x.duplicate();
        back.cast_from(&single)?;
        assert_eq!(back.as_slice()[1], 2.0);
        let other = Vector::<f64>::new(&layout(3));
        let e = back.copy_from(&other).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Incompatible);
        assert_eq!(
            Vector::<f64>::from_vec(&layout(2), vec![1.0])
                .unwrap_err()
                .kind(),
            ErrorKind::Incompatible
        );
        Ok(())
    }
}
