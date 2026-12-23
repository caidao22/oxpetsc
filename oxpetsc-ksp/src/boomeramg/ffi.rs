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
pub(crate) type HYPRE_Real = f64;
pub(crate) type HYPRE_Complex = f64;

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

    pub(crate) fn HYPRE_IJMatrixCreate(
        comm: MPI_Comm,
        ilower: HYPRE_BigInt,
        iupper: HYPRE_BigInt,
        jlower: HYPRE_BigInt,
        jupper: HYPRE_BigInt,
        matrix: *mut HYPRE_IJMatrix,
    ) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJMatrixDestroy(matrix: HYPRE_IJMatrix) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJMatrixSetObjectType(matrix: HYPRE_IJMatrix, ty: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJMatrixSetDiagOffdSizes(
        matrix: HYPRE_IJMatrix,
        diag_sizes: *const HYPRE_Int,
        offd_sizes: *const HYPRE_Int,
    ) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJMatrixInitialize_v2(matrix: HYPRE_IJMatrix, location: i32) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJMatrixSetValues(
        matrix: HYPRE_IJMatrix,
        nrows: HYPRE_Int,
        ncols: *mut HYPRE_Int,
        rows: *const HYPRE_BigInt,
        cols: *const HYPRE_BigInt,
        values: *const HYPRE_Complex,
    ) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJMatrixAssemble(matrix: HYPRE_IJMatrix) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJMatrixGetObject(
        matrix: HYPRE_IJMatrix,
        object: *mut *mut c_void,
    ) -> HYPRE_Int;

    pub(crate) fn HYPRE_IJVectorCreate(
        comm: MPI_Comm,
        jlower: HYPRE_BigInt,
        jupper: HYPRE_BigInt,
        vector: *mut HYPRE_IJVector,
    ) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJVectorDestroy(vector: HYPRE_IJVector) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJVectorSetObjectType(vector: HYPRE_IJVector, ty: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJVectorInitializeShell(vector: HYPRE_IJVector) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJVectorSetData(
        vector: HYPRE_IJVector,
        data: *mut HYPRE_Complex,
    ) -> HYPRE_Int;
    pub(crate) fn HYPRE_IJVectorGetObject(
        vector: HYPRE_IJVector,
        object: *mut *mut c_void,
    ) -> HYPRE_Int;

    pub(crate) fn HYPRE_BoomerAMGCreate(solver: *mut HYPRE_Solver) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGDestroy(solver: HYPRE_Solver) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetup(
        solver: HYPRE_Solver,
        a: HYPRE_ParCSRMatrix,
        b: HYPRE_ParVector,
        x: HYPRE_ParVector,
    ) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSolve(
        solver: HYPRE_Solver,
        a: HYPRE_ParCSRMatrix,
        b: HYPRE_ParVector,
        x: HYPRE_ParVector,
    ) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetCycleType(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetMaxLevels(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetMaxIter(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetTol(s: HYPRE_Solver, v: HYPRE_Real) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetTruncFactor(s: HYPRE_Solver, v: HYPRE_Real) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetStrongThreshold(s: HYPRE_Solver, v: HYPRE_Real) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetMaxRowSum(s: HYPRE_Solver, v: HYPRE_Real) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetAggNumLevels(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetPMaxElmts(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetNumPaths(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetCycleNumSweeps(
        s: HYPRE_Solver,
        v: HYPRE_Int,
        k: HYPRE_Int,
    ) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetMaxCoarseSize(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetCoarsenType(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetRelaxOrder(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetInterpType(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetCycleRelaxType(
        s: HYPRE_Solver,
        v: HYPRE_Int,
        k: HYPRE_Int,
    ) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetNumFunctions(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetRelaxWt(s: HYPRE_Solver, v: HYPRE_Real) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetOuterWt(s: HYPRE_Solver, v: HYPRE_Real) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetPrintLevel(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetKeepTranspose(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetModuleRAP2(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
    pub(crate) fn HYPRE_BoomerAMGSetAggInterpType(s: HYPRE_Solver, v: HYPRE_Int) -> HYPRE_Int;
}
