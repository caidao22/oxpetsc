//! The part of hypre's C interface that BoomerAMG needs. Types follow HYPRE_config.h (build.rs).

#![allow(non_camel_case_types, non_snake_case)]

use oxpetsc_core::mpi_sys::MPI_Comm;
use std::ffi::{c_char, c_void};

#[cfg(hypre_bigint)]
pub(crate) type HYPRE_Int = i64;
#[cfg(not(hypre_bigint))]
pub(crate) type HYPRE_Int = i32;
#[cfg(any(hypre_bigint, hypre_mixedint))]
pub(crate) type HYPRE_BigInt = i64;
#[cfg(not(any(hypre_bigint, hypre_mixedint)))]
pub(crate) type HYPRE_BigInt = i32;

#[repr(C)]
pub(crate) struct Opaque {
    _private: [u8; 0],
}
pub(crate) type HYPRE_Solver = *mut Opaque;
pub(crate) type HYPRE_IJMatrix = *mut Opaque;
pub(crate) type HYPRE_IJVector = *mut Opaque;
pub(crate) type HYPRE_ParCSRMatrix = *mut Opaque;
pub(crate) type HYPRE_ParVector = *mut Opaque;

pub(crate) const HYPRE_PARCSR: HYPRE_Int = 5555;
pub(crate) const HYPRE_MEMORY_HOST: i32 = 0;
pub(crate) const HYPRE_MEMORY_DEVICE: i32 = 1;
pub(crate) const HYPRE_EXEC_HOST: i32 = 0;
pub(crate) const HYPRE_EXEC_DEVICE: i32 = 1;
pub(crate) const HYPRE_ERROR_CONV: HYPRE_Int = 256;

unsafe extern "C" {
    pub(crate) fn HYPRE_Initialize() -> HYPRE_Int;
    pub(crate) fn HYPRE_Initialized() -> HYPRE_Int;
    pub(crate) fn HYPRE_SetMemoryLocation(location: i32) -> HYPRE_Int;
    pub(crate) fn HYPRE_SetExecutionPolicy(policy: i32) -> HYPRE_Int;
    #[cfg(all(feature = "cuda", hypre_gpu))]
    pub(crate) fn HYPRE_SetGpuAwareMPI(use_gpu_aware_mpi: HYPRE_Int) -> HYPRE_Int;
    #[cfg(all(feature = "cuda", hypre_gpu))]
    pub(crate) fn HYPRE_SetSpGemmUseVendor(use_vendor: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_DescribeError(code: HYPRE_Int, descr: *mut c_char);
    pub(crate) fn HYPRE_ClearAllErrors() -> HYPRE_Int;
}

/// A real type hypre computes in: `f64` always, and `f32` when hypre is built with mixed
/// precision (`hypre_mp`), which gives every function `_flt` and `_dbl` variants.
pub(crate) trait HypreReal: Copy + Default + 'static {
    /// The functions of hypre in this precision.
    const API: Option<&'static Api<Self>>;
    fn from_f64(v: f64) -> Self;
}

impl HypreReal for f64 {
    const API: Option<&'static Api<f64>> = Some(&dbl::API);
    fn from_f64(v: f64) -> f64 {
        v
    }
}

impl HypreReal for f32 {
    #[cfg(hypre_mp)]
    const API: Option<&'static Api<f32>> = Some(&flt::API);
    #[cfg(not(hypre_mp))]
    const API: Option<&'static Api<f32>> = None;
    fn from_f64(v: f64) -> f32 {
        v as f32
    }
}

macro_rules! hypre_api {
    ($($name:ident = $sym:literal ($($arg:ty),*);)*) => {
        /// The functions that depend on hypre's precision `R`.
        pub(crate) struct Api<R: 'static> {
            $(pub(crate) $name: unsafe extern "C" fn($($arg),*) -> HYPRE_Int,)*
        }

        mod dbl {
            use super::*;
            type R = f64;
            unsafe extern "C" {
                $(
                    #[cfg_attr(hypre_mp, link_name = concat!($sym, "_dbl"))]
                    #[cfg_attr(not(hypre_mp), link_name = $sym)]
                    fn $name($(_: $arg),*) -> HYPRE_Int;
                )*
            }
            pub(super) static API: Api<f64> = Api { $($name,)* };
        }

        #[cfg(hypre_mp)]
        mod flt {
            use super::*;
            type R = f32;
            unsafe extern "C" {
                $(
                    #[link_name = concat!($sym, "_flt")]
                    fn $name($(_: $arg),*) -> HYPRE_Int;
                )*
            }
            pub(super) static API: Api<f32> = Api { $($name,)* };
        }
    };
}

hypre_api! {
    IJMatrixCreate = "HYPRE_IJMatrixCreate"(MPI_Comm, HYPRE_BigInt, HYPRE_BigInt, HYPRE_BigInt, HYPRE_BigInt, *mut HYPRE_IJMatrix);
    IJMatrixDestroy = "HYPRE_IJMatrixDestroy"(HYPRE_IJMatrix);
    IJMatrixSetObjectType = "HYPRE_IJMatrixSetObjectType"(HYPRE_IJMatrix, HYPRE_Int);
    IJMatrixSetDiagOffdSizes = "HYPRE_IJMatrixSetDiagOffdSizes"(HYPRE_IJMatrix, *const HYPRE_Int, *const HYPRE_Int);
    IJMatrixInitialize_v2 = "HYPRE_IJMatrixInitialize_v2"(HYPRE_IJMatrix, i32);
    IJMatrixSetValues = "HYPRE_IJMatrixSetValues"(HYPRE_IJMatrix, HYPRE_Int, *mut HYPRE_Int, *const HYPRE_BigInt, *const HYPRE_BigInt, *const R);
    IJMatrixAssemble = "HYPRE_IJMatrixAssemble"(HYPRE_IJMatrix);
    IJMatrixGetObject = "HYPRE_IJMatrixGetObject"(HYPRE_IJMatrix, *mut *mut c_void);
    IJVectorCreate = "HYPRE_IJVectorCreate"(MPI_Comm, HYPRE_BigInt, HYPRE_BigInt, *mut HYPRE_IJVector);
    IJVectorDestroy = "HYPRE_IJVectorDestroy"(HYPRE_IJVector);
    IJVectorSetObjectType = "HYPRE_IJVectorSetObjectType"(HYPRE_IJVector, HYPRE_Int);
    IJVectorInitializeShell = "HYPRE_IJVectorInitializeShell"(HYPRE_IJVector);
    IJVectorSetData = "HYPRE_IJVectorSetData"(HYPRE_IJVector, *mut R);
    IJVectorGetObject = "HYPRE_IJVectorGetObject"(HYPRE_IJVector, *mut *mut c_void);
    BoomerAMGCreate = "HYPRE_BoomerAMGCreate"(*mut HYPRE_Solver);
    BoomerAMGDestroy = "HYPRE_BoomerAMGDestroy"(HYPRE_Solver);
    BoomerAMGSetup = "HYPRE_BoomerAMGSetup"(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector, HYPRE_ParVector);
    BoomerAMGSolve = "HYPRE_BoomerAMGSolve"(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector, HYPRE_ParVector);
    BoomerAMGSetCycleType = "HYPRE_BoomerAMGSetCycleType"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetMaxLevels = "HYPRE_BoomerAMGSetMaxLevels"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetMaxIter = "HYPRE_BoomerAMGSetMaxIter"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetTol = "HYPRE_BoomerAMGSetTol"(HYPRE_Solver, R);
    BoomerAMGSetTruncFactor = "HYPRE_BoomerAMGSetTruncFactor"(HYPRE_Solver, R);
    BoomerAMGSetStrongThreshold = "HYPRE_BoomerAMGSetStrongThreshold"(HYPRE_Solver, R);
    BoomerAMGSetMaxRowSum = "HYPRE_BoomerAMGSetMaxRowSum"(HYPRE_Solver, R);
    BoomerAMGSetAggNumLevels = "HYPRE_BoomerAMGSetAggNumLevels"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetPMaxElmts = "HYPRE_BoomerAMGSetPMaxElmts"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetNumPaths = "HYPRE_BoomerAMGSetNumPaths"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetCycleNumSweeps = "HYPRE_BoomerAMGSetCycleNumSweeps"(HYPRE_Solver, HYPRE_Int, HYPRE_Int);
    BoomerAMGSetMaxCoarseSize = "HYPRE_BoomerAMGSetMaxCoarseSize"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetCoarsenType = "HYPRE_BoomerAMGSetCoarsenType"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetRelaxOrder = "HYPRE_BoomerAMGSetRelaxOrder"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetInterpType = "HYPRE_BoomerAMGSetInterpType"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetCycleRelaxType = "HYPRE_BoomerAMGSetCycleRelaxType"(HYPRE_Solver, HYPRE_Int, HYPRE_Int);
    BoomerAMGSetNumFunctions = "HYPRE_BoomerAMGSetNumFunctions"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetRelaxWt = "HYPRE_BoomerAMGSetRelaxWt"(HYPRE_Solver, R);
    BoomerAMGSetOuterWt = "HYPRE_BoomerAMGSetOuterWt"(HYPRE_Solver, R);
    BoomerAMGSetPrintLevel = "HYPRE_BoomerAMGSetPrintLevel"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetKeepTranspose = "HYPRE_BoomerAMGSetKeepTranspose"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetModuleRAP2 = "HYPRE_BoomerAMGSetModuleRAP2"(HYPRE_Solver, HYPRE_Int);
    BoomerAMGSetAggInterpType = "HYPRE_BoomerAMGSetAggInterpType"(HYPRE_Solver, HYPRE_Int);
}
