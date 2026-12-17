//! Elementary functions: the standard library's on the host, libdevice's on the GPU, through
//! wrappers in the CUDA C entry point (decision 7).

#[cfg(target_arch = "nvptx64")]
unsafe extern "C" {
    pub(crate) fn oxp_trap() -> !;
    fn oxp_sqrt(x: f64) -> f64;
    fn oxp_exp(x: f64) -> f64;
    fn oxp_log(x: f64) -> f64;
    fn oxp_sin(x: f64) -> f64;
    fn oxp_cos(x: f64) -> f64;
    fn oxp_sqrtf(x: f32) -> f32;
    fn oxp_expf(x: f32) -> f32;
    fn oxp_logf(x: f32) -> f32;
    fn oxp_sinf(x: f32) -> f32;
    fn oxp_cosf(x: f32) -> f32;
}

/// The elementary functions of a real type.
pub(crate) trait Elementary: Sized {
    fn sqrt_(self) -> Self;
    fn exp_(self) -> Self;
    fn ln_(self) -> Self;
    fn sin_(self) -> Self;
    fn cos_(self) -> Self;
}

macro_rules! elementary {
    ($t:ident, $sqrt:ident, $exp:ident, $log:ident, $sin:ident, $cos:ident) => {
        #[cfg(not(target_arch = "nvptx64"))]
        impl Elementary for $t {
            #[inline(always)]
            fn sqrt_(self) -> Self {
                $t::sqrt(self)
            }
            #[inline(always)]
            fn exp_(self) -> Self {
                $t::exp(self)
            }
            #[inline(always)]
            fn ln_(self) -> Self {
                $t::ln(self)
            }
            #[inline(always)]
            fn sin_(self) -> Self {
                $t::sin(self)
            }
            #[inline(always)]
            fn cos_(self) -> Self {
                $t::cos(self)
            }
        }

        // SAFETY (each call): the entry point's CUDA C defines the wrapper with this signature.
        #[cfg(target_arch = "nvptx64")]
        impl Elementary for $t {
            #[inline(always)]
            fn sqrt_(self) -> Self {
                // SAFETY: as above.
                unsafe { $sqrt(self) }
            }
            #[inline(always)]
            fn exp_(self) -> Self {
                // SAFETY: as above.
                unsafe { $exp(self) }
            }
            #[inline(always)]
            fn ln_(self) -> Self {
                // SAFETY: as above.
                unsafe { $log(self) }
            }
            #[inline(always)]
            fn sin_(self) -> Self {
                // SAFETY: as above.
                unsafe { $sin(self) }
            }
            #[inline(always)]
            fn cos_(self) -> Self {
                // SAFETY: as above.
                unsafe { $cos(self) }
            }
        }
    };
}

elementary!(f64, oxp_sqrt, oxp_exp, oxp_log, oxp_sin, oxp_cos);
elementary!(f32, oxp_sqrtf, oxp_expf, oxp_logf, oxp_sinf, oxp_cosf);

/// The CUDA C that defines the wrappers above, for entry points to include.
pub const CUDA_WRAPPERS: &str = r#"
extern "C" __device__ void oxp_trap() { __trap(); }
extern "C" __device__ double oxp_sqrt(double x) { return sqrt(x); }
extern "C" __device__ double oxp_exp(double x) { return exp(x); }
extern "C" __device__ double oxp_log(double x) { return log(x); }
extern "C" __device__ double oxp_sin(double x) { return sin(x); }
extern "C" __device__ double oxp_cos(double x) { return cos(x); }
extern "C" __device__ float oxp_sqrtf(float x) { return sqrtf(x); }
extern "C" __device__ float oxp_expf(float x) { return expf(x); }
extern "C" __device__ float oxp_logf(float x) { return logf(x); }
extern "C" __device__ float oxp_sinf(float x) { return sinf(x); }
extern "C" __device__ float oxp_cosf(float x) { return cosf(x); }
"#;
