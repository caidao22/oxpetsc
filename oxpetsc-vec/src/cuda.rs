//! Vectors in CUDA memory: storage and kernels, and the device arrays and kernel launches that
//! other crates build on.
//!
//! Entries are stored as raw bytes, since `Complex` has no device representation in cudarc, and
//! kernels are CUDA C compiled with NVRTC. Elementwise kernels round as the CPU loops do.
//! Reductions sum over a fixed grid, so their results do not depend on the GPU.

use crate::NormType;
use cudarc::driver::{
    CudaFunction, CudaSlice, DevicePtr, DeviceRepr, DriverError, LaunchConfig, PushKernelArg,
};
pub use oxpetsc_core::cuda::Cuda;
use oxpetsc_core::{Complex, RealScalar, Result, Scalar, log};
use std::any::TypeId;
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock};

const MODULE: &str = "oxpetsc_vec";
/// Threads per block.
const NT: u32 = 256;
/// Vectors in one pass of `dots` and of `maxpy`, as `DOTS` and `MAXPY` in the kernels.
const DOTS: usize = 8;
const MAXPY: usize = 32;

/// The vectors of `dots`, passed by value.
#[repr(C)]
#[derive(Clone, Copy)]
struct DotArgs {
    y: [u64; DOTS],
}

/// The coefficients, as real and imaginary parts, and the vectors of `maxpy`, passed by value.
#[repr(C)]
#[derive(Clone, Copy)]
struct MaxpyArgs<R> {
    a: [R; 2 * MAXPY],
    x: [u64; MAXPY],
}

// SAFETY: both are plain repr(C) data that match the kernels' structs: pointers are 64 bits and
// `2 * MAXPY` reals keep the pointers 8-byte aligned in single precision too.
unsafe impl DeviceRepr for DotArgs {}
// SAFETY: as above.
unsafe impl<R: Copy> DeviceRepr for MaxpyArgs<R> {}

/// CUDA C shared by oxpetsc kernels: a complex type `cx<R>` with `+`, `*`, and `/` rounded as
/// `num_complex`, `mk<T>(re, im)`, `re_of`, `im_of`, `conjv`, `abs2`, `absv`, `nanmax`, `u64`,
/// and the grid-stride loop `LOOP(i, n)`.
pub const HEADER: &str = r#"
template <class R> struct cx { R re, im; };
template <class R> __device__ __forceinline__ cx<R> operator+(cx<R> a, cx<R> b) {
  cx<R> c; c.re = a.re + b.re; c.im = a.im + b.im; return c;
}
template <class R> __device__ __forceinline__ cx<R> operator-(cx<R> a, cx<R> b) {
  cx<R> c; c.re = a.re - b.re; c.im = a.im - b.im; return c;
}
template <class R> __device__ __forceinline__ cx<R> operator*(cx<R> a, cx<R> b) {
  cx<R> c; c.re = a.re * b.re - a.im * b.im; c.im = a.re * b.im + a.im * b.re; return c;
}
template <class R> __device__ __forceinline__ cx<R> operator/(cx<R> a, cx<R> b) {
  R n = b.re * b.re + b.im * b.im;
  cx<R> c; c.re = (a.re * b.re + a.im * b.im) / n; c.im = (a.im * b.re - a.re * b.im) / n; return c;
}
template <class T> struct real_of { typedef T type; };
template <class R> struct real_of<cx<R> > { typedef R type; };
template <class T> __device__ __forceinline__ T mk(typename real_of<T>::type re, typename real_of<T>::type im) { return re; }
template <> __device__ __forceinline__ cx<float> mk<cx<float> >(float re, float im) { cx<float> c; c.re = re; c.im = im; return c; }
template <> __device__ __forceinline__ cx<double> mk<cx<double> >(double re, double im) { cx<double> c; c.re = re; c.im = im; return c; }
__device__ __forceinline__ float re_of(float x) { return x; }
__device__ __forceinline__ double re_of(double x) { return x; }
template <class R> __device__ __forceinline__ R re_of(cx<R> x) { return x.re; }
__device__ __forceinline__ float im_of(float) { return 0.0f; }
__device__ __forceinline__ double im_of(double) { return 0.0; }
template <class R> __device__ __forceinline__ R im_of(cx<R> x) { return x.im; }
__device__ __forceinline__ float conjv(float x) { return x; }
__device__ __forceinline__ double conjv(double x) { return x; }
template <class R> __device__ __forceinline__ cx<R> conjv(cx<R> x) { x.im = -x.im; return x; }
__device__ __forceinline__ float abs2(float x) { return x * x; }
__device__ __forceinline__ double abs2(double x) { return x * x; }
template <class R> __device__ __forceinline__ R abs2(cx<R> x) { return x.re * x.re + x.im * x.im; }
__device__ __forceinline__ float absv(float x) { return fabsf(x); }
__device__ __forceinline__ double absv(double x) { return fabs(x); }
__device__ __forceinline__ float absv(cx<float> x) { return hypotf(x.re, x.im); }
__device__ __forceinline__ double absv(cx<double> x) { return hypot(x.re, x.im); }
// The maximum, NaN if either is NaN, as the CPU loop.
template <class R> __device__ __forceinline__ R nanmax(R m, R a) { return (isnan(a) || isnan(m)) ? a + m : fmax(m, a); }

typedef unsigned long long u64;
#define NT 256
#define LOOP(i, n) for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)blockDim.x * gridDim.x)

// Sums sh[k][0..NT] into sh[k][0] in a fixed order.
#define TREE(sh, k, op) \
  __syncthreads(); \
  for (int s = NT / 2; s > 0; s >>= 1) { \
    if (threadIdx.x < s) for (int j = 0; j < k; j++) sh[j][threadIdx.x] = op(sh[j][threadIdx.x], sh[j][threadIdx.x + s]); \
    __syncthreads(); \
  }
template <class T> __device__ __forceinline__ T add(T a, T b) { return a + b; }
// Adds each thread's v to *out, one atomic per warp. Every thread of the warp must call it.
__device__ __forceinline__ void add_count(u64* out, u64 v) {
  for (int s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
  if ((threadIdx.x & 31) == 0 && v) atomicAdd(out, v);
}
"#;

const KERNELS: &str = r#"
// Products with up to DOTS vectors in one pass, and sums of up to MAXPY vectors in one pass.
#define DOTS 8
#define MAXPY 32
struct DotArgs { const void* y[DOTS]; };
template <class R> struct MaxpyArgs { R a[2 * MAXPY]; const void* x[MAXPY]; };

// Products of x with k <= K vectors; partials go to part[j * gridDim.x + blockIdx.x]. K sizes the
// accumulators and shared memory, so few vectors keep the occupancy of a single product.
template <int K, class T> __device__ __forceinline__ void dots_k(const T* x, int k, DotArgs p, u64 n, T* part) {
  __shared__ T sh[K][NT];
  T a[K];
  for (int j = 0; j < K; j++) a[j] = mk<T>(0, 0);
  const u64 st = (u64)blockDim.x * gridDim.x;
  u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x;
  for (; i < n; i += st) {
    T xi = x[i];
#pragma unroll
    for (int j = 0; j < K; j++) if (j < k) a[j] = a[j] + xi * conjv(((const T*)p.y[j])[i]);
  }
  for (int j = 0; j < K; j++) sh[j][threadIdx.x] = a[j];
  TREE(sh, k, add)
  if (threadIdx.x == 0) for (int j = 0; j < k; j++) part[j * gridDim.x + blockIdx.x] = sh[j][0];
}

#define KERNELS(S, T, R) \
extern "C" __global__ void set_##S(T* y, R ar, R ai, u64 n) { T a = mk<T>(ar, ai); LOOP(i, n) y[i] = a; } \
extern "C" __global__ void scale_##S(T* y, R ar, R ai, u64 n) { T a = mk<T>(ar, ai); LOOP(i, n) y[i] = y[i] * a; } \
extern "C" __global__ void axpy_##S(T* y, R ar, R ai, const T* x, u64 n) { T a = mk<T>(ar, ai); LOOP(i, n) y[i] = y[i] + a * x[i]; } \
extern "C" __global__ void aypx_##S(T* y, R ar, R ai, const T* x, u64 n) { T a = mk<T>(ar, ai); LOOP(i, n) y[i] = x[i] + a * y[i]; } \
extern "C" __global__ void axpby_##S(T* y, R ar, R ai, R br, R bi, const T* x, u64 n) { \
  T a = mk<T>(ar, ai), b = mk<T>(br, bi); LOOP(i, n) y[i] = a * x[i] + b * y[i]; } \
extern "C" __global__ void axpbypcz_##S(T* z, R ar, R ai, R br, R bi, R cr, R ci, const T* x, const T* y, u64 n) { \
  T a = mk<T>(ar, ai), b = mk<T>(br, bi), c = mk<T>(cr, ci); LOOP(i, n) z[i] = a * x[i] + b * y[i] + c * z[i]; } \
extern "C" __global__ void waxpy_##S(T* w, R ar, R ai, const T* x, const T* y, u64 n) { T a = mk<T>(ar, ai); LOOP(i, n) w[i] = a * x[i] + y[i]; } \
extern "C" __global__ void maxpy_##S(T* y, int k, int first, MaxpyArgs<R> p, u64 n) { \
  LOOP(i, n) { \
    T yi = y[i]; \
    for (int g = 0, m = first > 0 ? first : 4; g < k; g += m, m = 4) { \
      T s = mk<T>(p.a[2 * g], p.a[2 * g + 1]) * ((const T*)p.x[g])[i]; \
      for (int j = g + 1; j < g + m; j++) s = s + mk<T>(p.a[2 * j], p.a[2 * j + 1]) * ((const T*)p.x[j])[i]; \
      yi = yi + s; \
    } \
    y[i] = yi; \
  } } \
extern "C" __global__ void pmult_##S(T* w, const T* x, const T* y, u64 n) { LOOP(i, n) w[i] = x[i] * y[i]; } \
extern "C" __global__ void gather_##S(const T* x, const u64* idx, u64 n, T* out) { LOOP(i, n) out[i] = x[idx[i]]; } \
extern "C" __global__ void scatter_##S(const T* in, const u64* idx, u64 n, T* out) { LOOP(i, n) out[idx[i]] = in[i]; } \
extern "C" __global__ void gadd_##S(const T* x, const u64* idx, u64 n, T* out) { LOOP(i, n) out[i] = out[i] + x[idx[i]]; } \
extern "C" __global__ void radd_##S(const T* in, const u64* roots, const u64* ptr, const u64* pos, u64 n, T* y) { \
  LOOP(u, n) { u64 r = roots[u]; T v = y[r]; for (u64 p = ptr[u]; p < ptr[u + 1]; p++) v = v + in[pos[p]]; y[r] = v; } } \
extern "C" __global__ void pdiv_##S(T* w, const T* x, const T* y, u64 n) { LOOP(i, n) w[i] = x[i] / y[i]; } \
extern "C" __global__ void dots1_##S(const T* x, int k, DotArgs p, u64 n, T* part) { dots_k<1>(x, k, p, n, part); } \
extern "C" __global__ void dots2_##S(const T* x, int k, DotArgs p, u64 n, T* part) { dots_k<2>(x, k, p, n, part); } \
extern "C" __global__ void dots4_##S(const T* x, int k, DotArgs p, u64 n, T* part) { dots_k<4>(x, k, p, n, part); } \
extern "C" __global__ void dots8_##S(const T* x, int k, DotArgs p, u64 n, T* part) { dots_k<8>(x, k, p, n, part); } \
extern "C" __global__ void vsum_##S(const T* x, u64 n, T* part) { \
  __shared__ T sh[1][NT]; \
  T a = mk<T>(0, 0); \
  LOOP(i, n) a = a + x[i]; \
  sh[0][threadIdx.x] = a; \
  TREE(sh, 1, add) \
  if (threadIdx.x == 0) part[blockIdx.x] = sh[0][0]; \
} \
extern "C" __global__ void rsum_##S(const T* part, int g, T* out) { \
  __shared__ T sh[1][NT]; \
  T a = mk<T>(0, 0); \
  for (int t = threadIdx.x; t < g; t += NT) a = a + part[blockIdx.x * g + t]; \
  sh[0][threadIdx.x] = a; \
  TREE(sh, 1, add) \
  if (threadIdx.x == 0) out[blockIdx.x] = sh[0][0]; \
} \
extern "C" __global__ void wrms_##S(const T* x, const T* y, R atol, R rtol, u64 n, R* part) { \
  __shared__ R sh[1][NT]; \
  R a = 0; \
  LOOP(i, n) { R tol = atol + rtol * nanmax(absv(x[i]), absv(y[i])); R e = absv(y[i] - x[i]) / tol; a = a + e * e; } \
  sh[0][threadIdx.x] = a; \
  TREE(sh, 1, add) \
  if (threadIdx.x == 0) part[blockIdx.x] = sh[0][0]; \
} \
extern "C" __global__ void norm_##S(const T* x, int kind, u64 n, R* part) { \
  __shared__ R sh[1][NT]; \
  R a = 0; \
  if (kind == 0) { LOOP(i, n) a = a + absv(x[i]); } \
  else if (kind == 1) { LOOP(i, n) a = a + abs2(x[i]); } \
  else { LOOP(i, n) a = nanmax(a, absv(x[i])); } \
  sh[0][threadIdx.x] = a; \
  if (kind < 2) { TREE(sh, 1, add) } else { TREE(sh, 1, nanmax) } \
  if (threadIdx.x == 0) part[blockIdx.x] = sh[0][0]; \
}
// rnorm reduces norm partials; it depends only on R, so the real kernels define it.
#define RNORM(S, R) \
extern "C" __global__ void rnorm_##S(const R* part, int kind, int g, R* out) { \
  __shared__ R sh[1][NT]; \
  R a = 0; \
  for (int t = threadIdx.x; t < g; t += NT) a = kind < 2 ? a + part[t] : nanmax(a, part[t]); \
  sh[0][threadIdx.x] = a; \
  if (kind < 2) { TREE(sh, 1, add) } else { TREE(sh, 1, nanmax) } \
  if (threadIdx.x == 0) out[0] = sh[0][0]; \
}
#define CAST(S, T, D, U) \
extern "C" __global__ void cast_##S##D(const T* x, U* y, u64 n) { \
  typedef typename real_of<U>::type V; \
  LOOP(i, n) y[i] = mk<U>((V)re_of(x[i]), (V)im_of(x[i])); }
#define CASTS(S, T) CAST(S, T, s, float) CAST(S, T, d, double) CAST(S, T, c, cx<float>) CAST(S, T, z, cx<double>)

KERNELS(s, float, float)
KERNELS(d, double, double)
KERNELS(c, cx<float>, float)
KERNELS(z, cx<double>, double)
RNORM(s, float)
RNORM(d, double)
CASTS(s, float)
CASTS(d, double)
CASTS(c, cx<float>)
CASTS(z, cx<double>)
"#;

/// The vector kernels with their header.
fn source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| format!("{HEADER}{KERNELS}"))
}

/// The scalar types that device vectors hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    F32,
    F64,
    C32,
    C64,
}

impl Kind {
    fn of<T: 'static>() -> Option<Kind> {
        let t = TypeId::of::<T>();
        [
            (TypeId::of::<f32>(), Kind::F32),
            (TypeId::of::<f64>(), Kind::F64),
            (TypeId::of::<Complex<f32>>(), Kind::C32),
            (TypeId::of::<Complex<f64>>(), Kind::C64),
        ]
        .into_iter()
        .find_map(|(id, k)| (id == t).then_some(k))
    }

    /// The suffix of the kernel names, as in BLAS.
    fn suffix(self) -> char {
        match self {
            Kind::F32 => 's',
            Kind::F64 => 'd',
            Kind::C32 => 'c',
            Kind::C64 => 'z',
        }
    }

    fn single(self) -> bool {
        matches!(self, Kind::F32 | Kind::C32)
    }
}

/// A kernel argument. Pointers are `U64` device addresses.
#[derive(Clone, Copy, Debug)]
pub enum KernelArg {
    /// A device address, length, or other 64-bit unsigned value.
    U64(u64),
    /// A 32-bit integer.
    I32(i32),
    /// A single-precision value.
    F32(f32),
    /// A double-precision value.
    F64(f64),
}

use KernelArg as Arg;

/// The kernel name suffix for `T`, as in BLAS: `s`, `d`, `c`, or `z`. `None` for other types.
pub fn suffix<T: 'static>() -> Option<char> {
    Kind::of::<T>().map(Kind::suffix)
}

/// The real and imaginary parts of `a` as kernel arguments, in the precision of `T`.
pub fn scalar_args<T: Scalar>(a: T) -> [KernelArg; 2] {
    let (re, im) = (a.re().to_f64(), a.im().to_f64());
    if Kind::of::<T>().is_some_and(Kind::single) {
        [Arg::F32(re as f32), Arg::F32(im as f32)]
    } else {
        [Arg::F64(re), Arg::F64(im)]
    }
}

/// Launches `kernel` of module `module` from `source` with `blocks` blocks of 256 threads.
fn run(
    cuda: &Cuda,
    f: &CudaFunction,
    blocks: u32,
    args: &[Arg],
) -> std::result::Result<(), DriverError> {
    run_shared(cuda, f, blocks, NT, 0, args)
}

/// Launches `f` with `blocks` blocks of `threads` threads and `shared` bytes of dynamic shared
/// memory per block.
fn run_shared(
    cuda: &Cuda,
    f: &CudaFunction,
    blocks: u32,
    threads: u32,
    shared: u32,
    args: &[Arg],
) -> std::result::Result<(), DriverError> {
    let mut b = cuda.stream().launch_builder(f);
    for a in args {
        match a {
            Arg::U64(v) => b.arg(v),
            Arg::F32(v) => b.arg(v),
            Arg::F64(v) => b.arg(v),
            Arg::I32(v) => b.arg(v),
        };
    }
    let cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: shared,
    };
    // SAFETY: callers pass the arguments the kernel declares, with every address naming a live
    // buffer that holds the entries the kernel touches; the one stream orders the launch after
    // earlier writes and before any free.
    cuda.timed(|| unsafe { b.launch(cfg) }.map(|_| ()))
}

/// Launches a kernel with one thread per entry for `len` entries, in grid-stride loops.
///
/// # Safety
///
/// `args` must match the kernel's parameters, and every address must name a live device buffer
/// on `cuda` that holds the entries the kernel reads or writes.
///
/// # Errors
///
/// `Device` if the kernel does not compile or the launch fails.
pub unsafe fn launch(
    cuda: &Cuda,
    module: &'static str,
    source: &str,
    kernel: &str,
    len: usize,
    args: &[KernelArg],
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let f = cuda.function(module, source, kernel)?;
    let blocks = (len as u64).div_ceil(u64::from(NT)).min(65535) as u32;
    cuda.result(run(cuda, &f, blocks, args))
}

/// The number of threads that [`launch`] and [`launch_linked`] start for `len` entries: blocks
/// of 256 threads, at most 65535 blocks.
pub fn launch_threads(len: usize) -> usize {
    (len as u64).div_ceil(u64::from(NT)).min(65535) as usize * NT as usize
}

/// As [`launch`], for a kernel of a module linked from PTX and CUDA C
/// ([`Cuda::linked_function`]).
///
/// # Safety
///
/// As [`launch`].
///
/// # Errors
///
/// `Device` if the module does not link or the launch fails.
pub unsafe fn launch_linked(
    cuda: &Cuda,
    module: &'static str,
    ptx: &str,
    source: &str,
    kernel: &str,
    len: usize,
    args: &[KernelArg],
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let f = cuda.linked_function(module, ptx, source, kernel)?;
    let blocks = (launch_threads(len) / NT as usize) as u32;
    cuda.result(run(cuda, &f, blocks, args))
}

/// As [`launch_linked`], with `blocks` blocks of `threads` threads and `shared` bytes of dynamic
/// shared memory per block.
///
/// # Safety
///
/// As [`launch`]; the kernel must use at most `shared` bytes of its dynamic shared memory.
///
/// # Errors
///
/// `Device` if the module does not link, the device lacks the shared memory, or the launch
/// fails.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_linked_shared(
    cuda: &Cuda,
    module: &'static str,
    ptx: &str,
    source: &str,
    kernel: &str,
    (blocks, threads, shared): (u32, u32, u32),
    args: &[KernelArg],
) -> Result<()> {
    if blocks == 0 {
        return Ok(());
    }
    let f = cuda.linked_function(module, ptx, source, kernel)?;
    if shared > 48 * 1024 {
        use cudarc::driver::sys::CUfunction_attribute_enum as A;
        let attr = A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
        cuda.result(f.set_attribute(attr, shared as i32))?;
    }
    cuda.result(run_shared(cuda, &f, blocks, threads, shared, args))
}

/// The blocks of `threads` threads and `shared` bytes that the device runs at once for kernel
/// `kernel` of [`launch_linked_shared`]'s module. Grid-stride kernels launched with no more
/// pay the Rust loop's register saves once per thread, not once per item.
///
/// # Errors
///
/// `Device` if linking or the driver fails.
#[track_caller]
pub fn resident_blocks(
    cuda: &Cuda,
    module: &'static str,
    ptx: &str,
    source: &str,
    kernel: &str,
    threads: u32,
    shared: u32,
) -> Result<u32> {
    let f = cuda.linked_function(module, ptx, source, kernel)?;
    let per_sm = cuda.result(f.occupancy_max_active_blocks_per_multiprocessor(
        threads,
        shared as usize,
        None,
    ))?;
    Ok(per_sm.max(1) * cuda.multiprocessors()? as u32)
}

/// Whether `T` is plain data that device buffers may hold: the vector scalar types and the
/// index types.
fn plain<T: 'static>() -> bool {
    let t = TypeId::of::<T>();
    Kind::of::<T>().is_some()
        || [
            TypeId::of::<i32>(),
            TypeId::of::<u32>(),
            TypeId::of::<i64>(),
            TypeId::of::<u64>(),
            TypeId::of::<usize>(),
        ]
        .contains(&t)
}

/// An array of plain data in CUDA memory, such as the index and value arrays of a matrix.
pub struct DeviceArray<T> {
    data: CudaSlice<u8>,
    len: usize,
    cuda: Arc<Cuda>,
    _t: PhantomData<T>,
}

impl<T> std::fmt::Debug for DeviceArray<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DeviceArray {{ len: {} }}", self.len)
    }
}

impl<T: Copy + Default + 'static> DeviceArray<T> {
    /// `len` zeros.
    ///
    /// # Errors
    ///
    /// - `Unsupported` if `T` is not a scalar or index type.
    /// - `Device` if allocation fails.
    #[track_caller]
    pub fn zeros(cuda: &Arc<Cuda>, len: usize) -> Result<Self> {
        oxpetsc_core::ensure!(
            plain::<T>(),
            Unsupported,
            "{} cannot live in CUDA memory",
            std::any::type_name::<T>()
        );
        let data = cuda.result(
            cuda.stream()
                .alloc_zeros::<u8>(len * std::mem::size_of::<T>()),
        )?;
        Ok(DeviceArray {
            data,
            len,
            cuda: cuda.clone(),
            _t: PhantomData,
        })
    }

    /// A copy of `src` in CUDA memory.
    ///
    /// # Errors
    ///
    /// As [`DeviceArray::zeros`].
    #[track_caller]
    pub fn from_host(cuda: &Arc<Cuda>, src: &[T]) -> Result<Self> {
        let mut a = DeviceArray::zeros(cuda, src.len())?;
        a.copy_from_host(src)?;
        Ok(a)
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the array is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The device the array lives on.
    pub fn cuda(&self) -> &Arc<Cuda> {
        &self.cuda
    }

    /// The device address of the first entry, for kernel arguments.
    pub fn ptr(&self) -> u64 {
        self.data.device_ptr(self.cuda.stream()).0
    }

    /// Overwrites the entries from host memory.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `src` has another length.
    /// - `Device` if the copy fails.
    #[track_caller]
    pub fn copy_from_host(&mut self, src: &[T]) -> Result<()> {
        oxpetsc_core::ensure!(
            src.len() == self.len,
            Incompatible,
            "{} values for {}",
            src.len(),
            self.len
        );
        if src.is_empty() {
            return Ok(());
        }
        log::add_copy_to_device(size_of_val(src));
        let r = self.cuda.stream().memcpy_htod(bytes(src), &mut self.data);
        self.cuda.result(r)
    }

    /// Overwrites the entries with those of `src`, on the device.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `src` has another length.
    /// - `Device` if the copy fails.
    #[track_caller]
    pub fn copy_from_device(&mut self, src: &DeviceArray<T>) -> Result<()> {
        oxpetsc_core::ensure!(
            src.len == self.len,
            Incompatible,
            "{} values for {}",
            src.len,
            self.len
        );
        if self.len == 0 {
            return Ok(());
        }
        let r = self.cuda.stream().memcpy_dtod(&src.data, &mut self.data);
        self.cuda.result(r)
    }

    /// Copies `len` entries from device address `src` to entries `at..at + len`, queued on the
    /// stream.
    ///
    /// # Safety
    ///
    /// `src` must address `len` entries of `T` in live CUDA memory of this device.
    ///
    /// # Errors
    ///
    /// `Device` if the copy fails.
    #[track_caller]
    pub unsafe fn copy_in(&mut self, at: usize, src: u64, len: usize) -> Result<()> {
        assert!(
            at + len <= self.len,
            "a copy past the end of a device array"
        );
        if len == 0 {
            return Ok(());
        }
        let size = std::mem::size_of::<T>();
        // SAFETY: the destination lies in this array, the source by the caller's contract.
        let r = unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                self.ptr() + (at * size) as u64,
                src,
                len * size,
                self.cuda.stream().cu_stream(),
            )
        };
        self.cuda.result(r)
    }

    /// Waits for the work queued on the device, so that MPI can read what it wrote.
    ///
    /// # Errors
    ///
    /// `Device` if the device failed.
    pub(crate) fn synchronize(&self) -> Result<()> {
        let r = self.cuda.stream().synchronize();
        self.cuda.result(r)
    }

    /// Copies the entries to host memory and waits for the copy.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `out` has another length.
    /// - `Device` if the copy fails.
    #[track_caller]
    pub fn copy_to_host(&self, out: &mut [T]) -> Result<()> {
        oxpetsc_core::ensure!(
            out.len() == self.len,
            Incompatible,
            "{} values for {}",
            out.len(),
            self.len
        );
        if out.is_empty() {
            return Ok(());
        }
        let stream = self.cuda.stream();
        log::add_copy_to_host(size_of_val(out));
        let r = stream.memcpy_dtoh(&self.data, bytes_mut(out));
        self.cuda.result(r.and_then(|()| stream.synchronize()))
    }
}

/// The vector module's kernel `name` for `T`, as used by the star forest.
pub(crate) fn vector_kernel_name<T: 'static>(name: &str) -> Option<String> {
    suffix::<T>().map(|s| format!("{name}_{s}"))
}

/// Launches a vector-module kernel over `len` entries.
///
/// # Safety
///
/// As [`launch`].
pub(crate) unsafe fn launch_vector_kernel(
    cuda: &Cuda,
    kernel: &str,
    len: usize,
    args: &[KernelArg],
) -> Result<()> {
    // SAFETY: passed on from the caller.
    unsafe { launch(cuda, MODULE, source(), kernel, len, args) }
}

/// `x` viewed as bytes. `T` must be plain data.
fn bytes<T: 'static>(x: &[T]) -> &[u8] {
    assert!(plain::<T>());
    // SAFETY: T is an integer, f32, f64, or a repr(C) Complex of one, without padding bytes.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}

impl DeviceArray<u64> {
    /// The bytes of `value`, padding included, in CUDA memory as words, for kernels that read
    /// a `repr(C)` struct by address.
    ///
    /// # Errors
    ///
    /// `Device` if allocation or the copy fails.
    #[track_caller]
    pub fn from_bytes_of<V>(cuda: &Arc<Cuda>, value: &V) -> Result<Self> {
        let size = size_of::<V>();
        let a = DeviceArray::<u64>::zeros(cuda, size.div_ceil(8).max(1))?;
        if size > 0 {
            log::add_copy_to_device(size);
            // SAFETY: the array holds at least `size` bytes. The driver reads the bytes of
            // `value` before returning, since they are in pageable memory, and forms no Rust
            // values from them, so padding bytes may be uninitialized.
            let r = unsafe {
                cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                    a.ptr(),
                    (value as *const V).cast(),
                    size,
                    cuda.stream().cu_stream(),
                )
            };
            cuda.result(r.result())?;
        }
        Ok(a)
    }
}

/// `x` viewed as bytes for writing, as [`bytes`].
fn bytes_mut<T: 'static>(x: &mut [T]) -> &mut [u8] {
    assert!(plain::<T>());
    // SAFETY: as in `bytes`; any bytes form a valid value of these types.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), std::mem::size_of_val(x)) }
}

/// The entries of a vector in CUDA memory.
pub(crate) struct DevVec {
    data: CudaSlice<u8>,
    len: usize,
    kind: Kind,
    cuda: Arc<Cuda>,
}

impl std::fmt::Debug for DevVec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let device = self.cuda.ordinal();
        write!(
            f,
            "DevVec {{ len: {}, kind: {:?}, device: {device} }}",
            self.len, self.kind
        )
    }
}

impl Clone for DevVec {
    fn clone(&self) -> Self {
        let data = self.cuda.stream().clone_dtod(&self.data);
        DevVec {
            data: data.unwrap_or_else(|e| panic!("copying a vector in CUDA memory failed: {e}")),
            len: self.len,
            kind: self.kind,
            cuda: self.cuda.clone(),
        }
    }
}

impl DevVec {
    /// `len` zeros of type `T`.
    ///
    /// # Panics
    ///
    /// If `T` cannot live in CUDA memory, or if the device is out of memory, as host allocation
    /// aborts when the host is.
    pub(crate) fn zeros<T: Scalar>(cuda: &Arc<Cuda>, len: usize) -> DevVec {
        let kind = Kind::of::<T>().unwrap_or_else(|| {
            panic!(
                "vectors of {} cannot live in CUDA memory",
                std::any::type_name::<T>()
            )
        });
        let data = cuda
            .stream()
            .alloc_zeros::<u8>(len * std::mem::size_of::<T>());
        DevVec {
            data: data.unwrap_or_else(|e| panic!("allocating a vector in CUDA memory failed: {e}")),
            len,
            kind,
            cuda: cuda.clone(),
        }
    }

    pub(crate) fn from_host<T: Scalar>(cuda: &Arc<Cuda>, src: &[T]) -> DevVec {
        let mut v = DevVec::zeros::<T>(cuda, src.len());
        v.copy_from_host(src);
        v
    }

    fn ptr(&self) -> Arg {
        Arg::U64(self.data.device_ptr(self.cuda.stream()).0)
    }

    fn n(&self) -> Arg {
        Arg::U64(self.len as u64)
    }

    /// The parts of a scalar, in the precision of the entries.
    fn scalar<T: Scalar>(&self, a: T) -> [Arg; 2] {
        scalar_args(a)
    }

    /// The device address of the entries.
    pub(crate) fn address(&self) -> u64 {
        self.data.device_ptr(self.cuda.stream()).0
    }

    /// The kernel `name` for the entries' type.
    ///
    /// # Panics
    ///
    /// If the kernels do not compile, which is a bug in `SOURCE`.
    fn kernel(&self, name: &str) -> CudaFunction {
        let full = format!("{name}_{}", self.kind.suffix());
        self.cuda
            .function(MODULE, source(), &full)
            .unwrap_or_else(|e| panic!("vector kernel {full}: {e}"))
    }

    fn run(
        &self,
        f: &CudaFunction,
        blocks: u32,
        args: &[Arg],
    ) -> std::result::Result<(), DriverError> {
        run(&self.cuda, f, blocks, args)
    }

    /// Launches the elementwise kernel `name` over the entries. Errors are recorded.
    fn elementwise(&self, name: &str, args: &[Arg]) {
        if self.len == 0 {
            return;
        }
        let blocks = (self.len as u64).div_ceil(u64::from(NT)).min(65535) as u32;
        let r = self.run(&self.kernel(name), blocks, args);
        self.cuda.record(r);
    }

    pub(crate) fn copy_from_host<T: Scalar>(&mut self, src: &[T]) {
        if src.is_empty() {
            return;
        }
        log::add_copy_to_device(size_of_val(src));
        let r = self.cuda.stream().memcpy_htod(bytes(src), &mut self.data);
        self.cuda.record(r);
    }

    /// Copies the entries into `out` and waits for the copy.
    pub(crate) fn copy_to_host<T: Scalar>(&self, out: &mut [T]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let stream = self.cuda.stream();
        log::add_copy_to_host(size_of_val(out));
        let r = stream.memcpy_dtoh(&self.data, bytes_mut(out));
        self.cuda.result(r.and_then(|()| stream.synchronize()))
    }

    pub(crate) fn to_host<T: Scalar>(&self) -> Result<Vec<T>> {
        let mut out = vec![T::zero(); self.len];
        self.copy_to_host(&mut out)?;
        Ok(out)
    }

    pub(crate) fn copy_from(&mut self, x: &DevVec) {
        let r = self.cuda.stream().memcpy_dtod(&x.data, &mut self.data);
        self.cuda.record(r);
    }

    pub(crate) fn set<T: Scalar>(&mut self, a: T) {
        let [ar, ai] = self.scalar(a);
        self.elementwise("set", &[self.ptr(), ar, ai, self.n()]);
    }

    pub(crate) fn scale<T: Scalar>(&mut self, a: T) {
        let [ar, ai] = self.scalar(a);
        self.elementwise("scale", &[self.ptr(), ar, ai, self.n()]);
    }

    /// `self = self + a x` (`axpy`) or `self = x + a self` (`aypx`).
    pub(crate) fn axpy<T: Scalar>(&mut self, name: &str, a: T, x: &DevVec) {
        let [ar, ai] = self.scalar(a);
        self.elementwise(name, &[self.ptr(), ar, ai, x.ptr(), self.n()]);
    }

    pub(crate) fn axpby<T: Scalar>(&mut self, a: T, b: T, x: &DevVec) {
        let ([ar, ai], [br, bi]) = (self.scalar(a), self.scalar(b));
        self.elementwise("axpby", &[self.ptr(), ar, ai, br, bi, x.ptr(), self.n()]);
    }

    pub(crate) fn axpbypcz<T: Scalar>(&mut self, a: T, b: T, c: T, x: &DevVec, y: &DevVec) {
        let ([ar, ai], [br, bi], [cr, ci]) = (self.scalar(a), self.scalar(b), self.scalar(c));
        let args = [
            self.ptr(),
            ar,
            ai,
            br,
            bi,
            cr,
            ci,
            x.ptr(),
            y.ptr(),
            self.n(),
        ];
        self.elementwise("axpbypcz", &args);
    }

    pub(crate) fn waxpy<T: Scalar>(&mut self, a: T, x: &DevVec, y: &DevVec) {
        let [ar, ai] = self.scalar(a);
        self.elementwise("waxpy", &[self.ptr(), ar, ai, x.ptr(), y.ptr(), self.n()]);
    }

    /// `self = self + sum_j alphas[j] xs[j]`, in groups as [`crate::Vector::maxpy`]: `first`
    /// vectors, if any, then four at a time, each group summed before it is added. Reads and
    /// writes `self` once per 32 vectors.
    pub(crate) fn maxpy<T: Scalar>(&mut self, alphas: &[T], xs: &[&DevVec], first: usize) {
        assert!(alphas.len() == xs.len() && first < 4);
        let (mut start, mut lead) = (0, first);
        while start < xs.len() {
            // Whole groups: the leading group, then fours, up to MAXPY vectors.
            let len = (lead + (MAXPY - lead) / 4 * 4).min(xs.len() - start);
            let (a, x) = (&alphas[start..start + len], &xs[start..start + len]);
            if self.kind.single() {
                self.maxpy_pass::<T, f32>(a, x, lead, |v| v as f32);
            } else {
                self.maxpy_pass::<T, f64>(a, x, lead, |v| v);
            }
            (start, lead) = (start + len, 0);
        }
    }

    fn maxpy_pass<T: Scalar, R: Copy + Default>(
        &mut self,
        alphas: &[T],
        xs: &[&DevVec],
        first: usize,
        real: impl Fn(f64) -> R,
    ) {
        if self.len == 0 || xs.is_empty() {
            return;
        }
        let mut p = MaxpyArgs {
            a: [R::default(); 2 * MAXPY],
            x: [0; MAXPY],
        };
        for (j, (a, x)) in alphas.iter().zip(xs).enumerate() {
            p.a[2 * j] = real(a.re().to_f64());
            p.a[2 * j + 1] = real(a.im().to_f64());
            p.x[j] = x.address();
        }
        let f = self.kernel("maxpy");
        let (y, k, first, n) = (
            self.address(),
            xs.len() as i32,
            first as i32,
            self.len as u64,
        );
        let mut b = self.cuda.stream().launch_builder(&f);
        b.arg(&y).arg(&k).arg(&first).arg(&p).arg(&n);
        let cfg = LaunchConfig {
            grid_dim: (
                (self.len as u64).div_ceil(u64::from(NT)).min(65535) as u32,
                1,
                1,
            ),
            block_dim: (NT, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: maxpy_S(y, k, first, p, n) reads the first k vectors of p, each of n entries
        // like y, and reads and writes y.
        let r = self.cuda.timed(|| unsafe { b.launch(cfg) }.map(|_| ()));
        self.cuda.record(r);
    }

    /// `self[k] = x[idx[k]]` (`gather`), `self[k] += x[idx[k]]` (`gadd`), or
    /// `x[idx[k]] = self[k]` (`scatter`), with `idx` the address of `self.len` indices into `x`.
    pub(crate) fn indexed(&self, name: &str, x: &DevVec, idx: u64) {
        let (a, b) = match name {
            "scatter" => (self.ptr(), x.ptr()),
            _ => (x.ptr(), self.ptr()),
        };
        self.elementwise(name, &[a, Arg::U64(idx), self.n(), b]);
    }

    /// `self[i] = x[i] op y[i]`, with the product for `pmult` and the quotient for `pdiv`.
    pub(crate) fn pointwise(&mut self, name: &str, x: &DevVec, y: &DevVec) {
        self.elementwise(name, &[self.ptr(), x.ptr(), y.ptr(), self.n()]);
    }

    /// A copy converted to `U`, as [`Scalar::cast`].
    pub(crate) fn cast<U: Scalar>(&self) -> DevVec {
        let mut out = DevVec::zeros::<U>(&self.cuda, self.len);
        self.cast_into(&mut out);
        out
    }

    /// Converts the entries into `out`, which has the same length.
    pub(crate) fn cast_into(&self, out: &mut DevVec) {
        assert_eq!(self.len, out.len, "cast_into needs equal lengths");
        let name = format!("cast_{}{}", self.kind.suffix(), out.kind.suffix());
        let f = self
            .cuda
            .function(MODULE, source(), &name)
            .unwrap_or_else(|e| panic!("vector kernel {name}: {e}"));
        if self.len > 0 {
            let blocks = (self.len as u64).div_ceil(u64::from(NT)).min(65535) as u32;
            let r = self.run(&f, blocks, &[self.ptr(), out.ptr(), self.n()]);
            self.cuda.record(r);
        }
    }

    /// The number of blocks of a reduction with the kernel `f`: no more than the device holds at
    /// once, so that no last wave is left part empty, and no more than the length needs.
    fn reduce_blocks(&self, f: &CudaFunction) -> u32 {
        let per = f
            .occupancy_max_active_blocks_per_multiprocessor(NT, 0, None)
            .map_or(4, |b| u64::from(b.max(1)));
        let most = self.cuda.multiprocessors().unwrap_or(64) as u64 * per;
        (self.len as u64).div_ceil(u64::from(NT)).clamp(1, most) as u32
    }

    /// Runs `first`, which writes `k` rows of partials of type `S` at the address it gets, one
    /// per block of [`DevVec::reduce_blocks`] for the kernel `f`, reduces each row with `second` into one value, and
    /// copies the values to the host.
    fn reduce<S: Copy + Default>(
        &self,
        f: &CudaFunction,
        first: impl FnOnce(u64, u32) -> std::result::Result<(), DriverError>,
        second: &str,
        second_args: impl FnOnce(Arg, i32, Arg) -> Vec<Arg>,
        k: usize,
        to_host: impl FnOnce(&CudaSlice<u8>) -> std::result::Result<Vec<S>, DriverError>,
    ) -> Result<Vec<S>> {
        let g = self.reduce_blocks(f);
        let stream = self.cuda.stream();
        let size = std::mem::size_of::<S>();
        // SAFETY: the kernels write the partials and the results before anything reads them.
        let part = self
            .cuda
            .result(unsafe { stream.alloc::<u8>(k * g as usize * size) })?;
        // SAFETY: as for the partials.
        let out = self.cuda.result(unsafe { stream.alloc::<u8>(k * size) })?;
        self.cuda.result(first(part.device_ptr(stream).0, g))?;
        let part_ptr = Arg::U64(part.device_ptr(stream).0);
        let out_ptr = Arg::U64(out.device_ptr(stream).0);
        let rargs = second_args(part_ptr, g as i32, out_ptr);
        let f = self
            .cuda
            .function(MODULE, source(), second)
            .unwrap_or_else(|e| panic!("vector kernel {second}: {e}"));
        self.cuda.result(self.run(&f, k as u32, &rargs))?;
        let values = to_host(&out).and_then(|v| stream.synchronize().map(|()| v));
        self.cuda.result(values)
    }

    /// Copies `k` values of type `T` from device bytes.
    fn values<T: Scalar>(
        &self,
        out: &CudaSlice<u8>,
        k: usize,
    ) -> std::result::Result<Vec<T>, DriverError> {
        let mut v = vec![T::zero(); k];
        self.cuda.stream().memcpy_dtoh(out, bytes_mut(&mut v))?;
        Ok(v)
    }

    /// The local sums of the partials that `first` writes, `k` of them.
    fn sums<T: Scalar>(
        &self,
        f: &CudaFunction,
        first: impl FnOnce(u64, u32) -> std::result::Result<(), DriverError>,
        k: usize,
    ) -> Result<Vec<T>> {
        let second = format!("rsum_{}", self.kind.suffix());
        self.reduce(
            f,
            first,
            &second,
            |p, g, o| vec![p, Arg::I32(g), o],
            k,
            |out| self.values::<T>(out, k),
        )
    }

    /// The local products `sum_i self[i] conj(ys[j][i])`, eight vectors per pass over `self`,
    /// with one copy of the results to the host.
    pub(crate) fn dots<T: Scalar>(&self, ys: &[&DevVec]) -> Result<Vec<T>> {
        if ys.is_empty() {
            return Ok(Vec::new());
        }
        let size = std::mem::size_of::<T>() as u64;
        // The grid is that of the widest kernel for any number of vectors, so that a product
        // gives the same value alone or in a group.
        let widest = self.kernel(&format!("dots{DOTS}"));
        self.sums(
            &widest,
            |part, g| {
                for (c, group) in ys.chunks(DOTS).enumerate() {
                    let mut p = DotArgs { y: [0; DOTS] };
                    for (slot, y) in p.y.iter_mut().zip(group) {
                        *slot = y.address();
                    }
                    let out = part + (c * DOTS) as u64 * u64::from(g) * size;
                    let (x, k, n) = (self.address(), group.len() as i32, self.len as u64);
                    let f = self.kernel(&format!("dots{}", group.len().next_power_of_two()));
                    let mut b = self.cuda.stream().launch_builder(&f);
                    b.arg(&x).arg(&k).arg(&p).arg(&n).arg(&out);
                    let cfg = LaunchConfig {
                        grid_dim: (g, 1, 1),
                        block_dim: (NT, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    // SAFETY: dots_S(x, k, p, n, part) reads n entries of x and of the first k
                    // vectors of p, and writes k rows of g partials from `out`, inside the
                    // k * g partials of all groups.
                    self.cuda.timed(|| unsafe { b.launch(cfg) }.map(|_| ()))?;
                }
                Ok(())
            },
            ys.len(),
        )
    }

    /// The local sum of the entries.
    pub(crate) fn sum<T: Scalar>(&self) -> Result<T> {
        let args = vec![self.ptr(), self.n()];
        let f = self.kernel("vsum");
        let first = |part, g| {
            let mut a = args;
            a.push(Arg::U64(part));
            self.run(&f, g, &a)
        };
        Ok(self.sums::<T>(&f, first, 1)?[0])
    }

    /// The sum over the entries of `(|y - x| / (atol + rtol max(|x|, |y|)))^2`.
    pub(crate) fn wrms_part<T: Scalar>(&self, y: &DevVec, atol: f64, rtol: f64) -> Result<T::Real> {
        let real = if self.kind.single() { 's' } else { 'd' };
        let second = format!("rnorm_{real}");
        let f = self.kernel("wrms");
        let (a, r) = if self.kind.single() {
            (Arg::F32(atol as f32), Arg::F32(rtol as f32))
        } else {
            (Arg::F64(atol), Arg::F64(rtol))
        };
        let first = |part, g| {
            self.run(
                &f,
                g,
                &[self.ptr(), y.ptr(), a, r, self.n(), Arg::U64(part)],
            )
        };
        let rargs = |p, g, o| vec![p, Arg::I32(1), Arg::I32(g), o];
        let v = self.reduce::<T::Real>(&f, first, &second, rargs, 1, |out| {
            self.values::<T::Real>(out, 1)
        })?;
        Ok(v[0])
    }

    /// The local part of a norm: the sum of the absolute values, of their squares for the
    /// 2-norm, or their maximum.
    pub(crate) fn norm_part<T: Scalar>(&self, kind: NormType) -> Result<T::Real> {
        let code = match kind {
            NormType::One => 0,
            NormType::Two => 1,
            NormType::Infinity => 2,
        };
        let real = if self.kind.single() { 's' } else { 'd' };
        let second = format!("rnorm_{real}");
        let f = self.kernel("norm");
        let first = |part, g| {
            self.run(
                &f,
                g,
                &[self.ptr(), Arg::I32(code), self.n(), Arg::U64(part)],
            )
        };
        let rargs = |p, g, o| vec![p, Arg::I32(code), Arg::I32(g), o];
        let v = self.reduce::<T::Real>(&f, first, &second, rargs, 1, |out| {
            self.values::<T::Real>(out, 1)
        })?;
        Ok(v[0])
    }
}

// Exclusive prefix sums of local indices in chunks of NT threads of 8 entries.
const SCAN: &str = r#"
#define CHUNK 2048

// part[b] = the sum of counts in chunk b.
extern "C" __global__ void scan_sums(u64 n, u64 nb, const idx* c, u64* part) {
  __shared__ u64 sh[NT];
  for (u64 b = blockIdx.x; b < nb; b += gridDim.x) {
    u64 s = 0;
    for (u64 j = threadIdx.x; j < CHUNK; j += NT) { u64 i = b * CHUNK + j; if (i < n) s += (u64)c[i]; }
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = NT / 2; k > 0; k >>= 1) {
      if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
      __syncthreads();
    }
    if (threadIdx.x == 0) part[b] = sh[0];
    __syncthreads();
  }
}

// out[0..=n] = the exclusive prefix sums of c, chunk b starting at offs[b].
extern "C" __global__ void scan_apply(u64 n, u64 nb, const idx* c, const u64* offs, idx* out) {
  __shared__ u64 sh[NT];
  for (u64 b = blockIdx.x; b < nb; b += gridDim.x) {
    u64 base = b * CHUNK + threadIdx.x * 8, v[8], s = 0;
    for (int j = 0; j < 8; j++) { u64 i = base + j; v[j] = i < n ? (u64)c[i] : 0; s += v[j]; }
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = 1; k < NT; k <<= 1) {
      u64 t = threadIdx.x >= k ? sh[threadIdx.x - k] : 0;
      __syncthreads();
      sh[threadIdx.x] += t;
      __syncthreads();
    }
    u64 run = offs[b] + sh[threadIdx.x] - s;
    for (int j = 0; j < 8; j++) {
      u64 i = base + j;
      if (i < n) { out[i] = (idx)run; run += v[j]; if (i == n - 1) out[n] = (idx)run; }
    }
    __syncthreads();
  }
}
"#;

/// The exclusive prefix sums of the nonnegative `counts`, `counts.len() + 1` of them, and their
/// total, for laying out rows that kernels counted.
///
/// # Errors
///
/// - `OutOfRange` if the total exceeds the local index limit.
/// - `Device` if a kernel or copy fails.
#[track_caller]
pub fn exclusive_scan(
    cuda: &Arc<Cuda>,
    counts: &DeviceArray<oxpetsc_core::LocalIndex>,
) -> Result<(DeviceArray<oxpetsc_core::LocalIndex>, usize)> {
    use oxpetsc_core::LocalIndex;
    static SOURCE: OnceLock<String> = OnceLock::new();
    let source = SOURCE.get_or_init(|| {
        let idx = if size_of::<LocalIndex>() == 4 {
            "int"
        } else {
            "long long"
        };
        format!("{HEADER}typedef {idx} idx;\n{SCAN}")
    });
    const CHUNK: usize = 2048;
    let n = counts.len();
    let out = DeviceArray::zeros(cuda, n + 1)?;
    if n == 0 {
        return Ok((out, 0));
    }
    let nb = n.div_ceil(CHUNK);
    let part = DeviceArray::<u64>::zeros(cuda, nb)?;
    let lens = [Arg::U64(n as u64), Arg::U64(nb as u64)];
    // SAFETY: scan_sums reads counts[0..n] and writes part[0..nb].
    unsafe {
        launch(
            cuda,
            "oxpetsc_scan",
            source,
            "scan_sums",
            nb * NT as usize,
            &[
                lens[0],
                lens[1],
                Arg::U64(counts.ptr()),
                Arg::U64(part.ptr()),
            ],
        )?
    };
    let mut sums = vec![0; nb];
    part.copy_to_host(&mut sums)?;
    let mut offs = Vec::with_capacity(nb);
    let mut total = 0u64;
    for s in sums {
        offs.push(total);
        total += s;
    }
    oxpetsc_core::ensure!(
        total <= LocalIndex::MAX as u64,
        OutOfRange,
        "{total} entries exceed the local index limit"
    );
    let offs = DeviceArray::from_host(cuda, &offs)?;
    // SAFETY: scan_apply reads counts[0..n] and offs[0..nb] and writes out[0..=n].
    unsafe {
        launch(
            cuda,
            "oxpetsc_scan",
            source,
            "scan_apply",
            nb * NT as usize,
            &[
                lens[0],
                lens[1],
                Arg::U64(counts.ptr()),
                Arg::U64(offs.ptr()),
                Arg::U64(out.ptr()),
            ],
        )?
    };
    Ok((out, total as usize))
}

#[cfg(test)]
mod tests {
    use super::{DeviceArray, exclusive_scan};
    use crate::{Layout, NormType, Reductions, Vector};
    use oxpetsc_core::{Comm, Complex, Device, ErrorKind, MemSpace, RealScalar, Result, Scalar};

    fn values<T: Scalar>(n: usize, seed: f64) -> Vec<T> {
        (0..n)
            .map(|i| {
                let t = seed + i as f64;
                T::from_parts((0.37 * t).sin() * 3.0, (0.11 * t).cos())
            })
            .collect()
    }

    fn close<R: RealScalar>(a: R, b: R, tol: f64) -> bool {
        (a - b).abs().to_f64() <= tol * (1.0 + b.abs().to_f64())
    }

    /// Real and imaginary parts close relative to the modulus.
    fn close_c<T: Scalar>(a: T, b: T, tol: f64) -> bool {
        (a - b).abs().to_f64() <= tol * (1.0 + b.abs().to_f64())
    }

    /// Runs every vector operation in CUDA and host memory on the same data.
    fn same_as_host<T: Scalar>(n: usize, tol: f64) -> Result<()> {
        let gpu = Comm::serial().with_device(Device::new(MemSpace::Cuda)?);
        let (lh, ld) = (
            Layout::from_global(&Comm::serial(), n as i64)?,
            Layout::from_global(&gpu, n as i64)?,
        );
        let make = |seed| -> Result<(Vector<T>, Vector<T>)> {
            let v = values::<T>(n, seed);
            Ok((Vector::from_vec(&lh, v.clone())?, Vector::from_vec(&ld, v)?))
        };
        let ((mut yh, mut yd), (xh, xd), (zh, zd)) = (make(0.0)?, make(5.0)?, make(9.0)?);
        let (a, b) = (T::from_parts(0.7, -0.2), T::from_parts(-1.3, 0.4));
        // Elementwise operations agree to rounding (the device contracts multiply-adds).
        type Op<'a, T> = &'a dyn Fn(&mut Vector<T>, &Vector<T>, &Vector<T>) -> Result<()>;
        // 37 vectors: a leading group of one, and more than one pass of 32.
        let many: Vec<T> = (0..37)
            .map(|j| T::from_parts(0.01 * j as f64 - 0.2, 0.003 * j as f64))
            .collect();
        let ops: [Op<T>; 10] = [
            &|y, x, _| y.axpy(a, x),
            &|y, x, z| y.axpbypcz(a, b, a, x, z),
            &|y, x, _| y.aypx(b, x),
            &|y, x, _| y.axpby(a, b, x),
            &|y, x, z| y.waxpy(a, x, z),
            &|y, x, z| y.maxpy(&[a, b, a, b, a, b, b], &[x, z, x, x, z, x, z]),
            &|y, x, z| {
                let xs: Vec<&Vector<T>> = (0..37).map(|j| if j % 3 == 0 { z } else { x }).collect();
                y.maxpy(&many, &xs)
            },
            &|y, x, z| y.pointwise_mult(x, z),
            &|y, x, z| y.pointwise_divide(x, z),
            &|y, _, _| {
                y.scale(b);
                Ok(())
            },
        ];
        for (k, op) in ops.iter().enumerate() {
            op(&mut yh, &xh, &zh)?;
            op(&mut yd, &xd, &zd)?;
            for (d, h) in yd.host_view().iter().zip(yh.as_slice()) {
                assert!(close_c(*d, *h, tol), "operation {k}, n = {n}: {d} {h}");
            }
        }
        // Reductions agree to rounding and repeat exactly.
        let dh = yh.mdot(&[&xh, &zh, &yh, &xh, &zh])?;
        let dd = yd.mdot(&[&xd, &zd, &yd, &xd, &zd])?;
        for (h, d) in dh.iter().zip(&dd) {
            assert!(close_c(*d, *h, tol), "{h} {d}");
        }
        assert_eq!(dd, yd.mdot(&[&xd, &zd, &yd, &xd, &zd])?);
        // More than one pass of eight gives the products one at a time would.
        let ys: Vec<&Vector<T>> = (0..11).map(|j| [&xd, &zd, &yd][j % 3]).collect();
        let one: Vec<T> = ys.iter().map(|v| yd.dot(v)).collect::<Result<_>>()?;
        assert_eq!(yd.mdot(&ys)?, one);
        assert!(close(yh.dot(&xh)?.re(), yd.dot(&xd)?.re(), tol));
        assert!(close(yh.sum()?.re(), yd.sum()?.re(), tol));
        for kind in [NormType::One, NormType::Two, NormType::Infinity] {
            assert!(close(yh.norm(kind)?, yd.norm(kind)?, tol), "{kind:?}");
            let mut r = Reductions::new(&ld);
            let p = r.norm(&yd, kind)?;
            assert_eq!(r.finish()?.norm(p), yd.norm(kind)?);
        }
        // Copies, sets, and casts.
        let mut w = yd.duplicate();
        w.copy_from(&xd)?;
        assert!(w.into_vec() == xh.as_slice());
        yd.set(a);
        yh.set(a);
        assert!(yd.host_view()[..] == yh.as_slice()[..]);
        let single: Vector<Complex<f32>> = xd.cast();
        assert!(single.host_view()[..] == xh.cast::<Complex<f32>>().as_slice()[..]);
        let mut back = xd.duplicate();
        back.cast_from(&single)?;
        assert!(back.host_view()[..] == xh.cast::<Complex<f32>>().cast::<T>().as_slice()[..]);
        {
            let mut v = yd.host_view_mut();
            if n > 0 {
                v[0] = b;
            }
        }
        let mut out = vec![T::zero(); n];
        yd.copy_to_host(&mut out)?;
        assert!(n == 0 || out[0] == b);
        // Host and device vectors do not mix.
        assert_eq!(yd.axpy(a, &xh).unwrap_err().kind(), ErrorKind::Incompatible);
        Ok(())
    }

    #[test]
    fn scans_match_host() -> Result<()> {
        let cuda = Device::on(&Comm::serial(), MemSpace::Cuda)?
            .cuda()
            .expect("cuda")
            .clone();
        for n in [0, 1, 2047, 2048, 5000, 300_001] {
            let counts: Vec<oxpetsc_core::LocalIndex> = (0..n).map(|i| (i * 7 % 5) as _).collect();
            let (out, total) = exclusive_scan(&cuda, &DeviceArray::from_host(&cuda, &counts)?)?;
            let mut got = vec![0; n + 1];
            out.copy_to_host(&mut got)?;
            let mut want = vec![0];
            for &c in &counts {
                want.push(want.last().copied().unwrap_or(0) + c);
            }
            assert_eq!(got, want);
            assert_eq!(total, want[n] as usize);
        }
        Ok(())
    }

    #[test]
    fn vectors_in_cuda_memory_match_host_vectors() -> Result<()> {
        for n in [0, 1, 1000, 300_001] {
            same_as_host::<f64>(n, 1e-13)?;
            same_as_host::<Complex<f64>>(n, 1e-13)?;
            same_as_host::<f32>(n, 1e-4)?;
        }
        Ok(())
    }
}
