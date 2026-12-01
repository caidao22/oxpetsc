//! Rust forms of `PetscMalloc1()` and `PetscArraycpy()`.
//!
//! Allocations go through `PetscMallocA()`, so PETSc memory tracking and `-malloc_debug` see them.

use crate::error::{PetscError, comm_self, seterrq_return};
use crate::{
    PETSC_ERR_ARG_INCOMP, PETSC_ERR_ARG_NULL, PETSC_ERROR_INITIAL, PETSC_SUCCESS, PETSC_USE_DEBUG,
    PetscBool, PetscErrorCode,
};
use core::ffi::{CStr, c_char, c_int, c_void};

unsafe extern "C" {
    pub fn PetscMallocA(
        n: c_int,
        clear: PetscBool,
        lineno: c_int,
        function: *const c_char,
        filename: *const c_char,
        bytes0: usize,
        ptr0: *mut c_void,
        ...
    ) -> PetscErrorCode;
}

const OVERLAP_FMT: &CStr = crate::cstr!(
    "Memory regions overlap: either use PetscMemmove(), or make sure your copy regions and lengths are correct. Length (bytes) %zu first address %",
    prixptr!(),
    " second address %",
    prixptr!()
);

/// `PetscMalloc1(n, ptr)` in the function `func` at `file:line`.
///
/// # Safety
/// `ptr` must be valid for writes.
pub unsafe fn malloc1<T>(
    n: usize,
    ptr: *mut *mut T,
    func: &CStr,
    file: &CStr,
    line: u32,
) -> PetscErrorCode {
    unsafe {
        PetscMallocA(
            1,
            false,
            line as c_int,
            func.as_ptr(),
            file.as_ptr(),
            n.wrapping_mul(size_of::<T>()),
            ptr.cast::<c_void>(),
        )
    }
}

/// `PetscMemcpy(a, b, n)`: in debug builds, checks for NULL and overlapping regions.
/// Errors are raised as from `PetscMemcpy()` at `file:line`.
///
/// # Safety
/// `a` and `b` must be valid for `n` bytes.
pub unsafe fn memcpy(
    a: *mut c_void,
    b: *const c_void,
    n: usize,
    file: &CStr,
    line: u32,
) -> PetscErrorCode {
    if n == 0 || a.cast_const() == b {
        return PETSC_SUCCESS;
    }
    if PETSC_USE_DEBUG {
        let (al, bl) = (a as usize, b as usize);
        let raise = |code: PetscErrorCode, fmt: &CStr| unsafe {
            seterrq_return(PetscError(
                comm_self(),
                line as c_int,
                c"PetscMemcpy".as_ptr(),
                file.as_ptr(),
                code,
                PETSC_ERROR_INITIAL,
                fmt.as_ptr(),
                n,
                al,
                bl,
            ))
        };
        if a.is_null() {
            return raise(
                PETSC_ERR_ARG_NULL,
                c"Trying to copy %zu bytes to a null pointer (Argument #1)",
            );
        }
        if b.is_null() {
            return raise(
                PETSC_ERR_ARG_NULL,
                c"Trying to copy %zu bytes from a null pointer (Argument #2)",
            );
        }
        if (al > bl && al - bl < n) || bl.wrapping_sub(al) < n {
            return raise(PETSC_ERR_ARG_INCOMP, OVERLAP_FMT);
        }
    }
    unsafe { core::ptr::copy_nonoverlapping(b.cast::<u8>(), a.cast::<u8>(), n) };
    PETSC_SUCCESS
}

/// `PetscArraycpy(dst, src, count)`.
///
/// # Safety
/// `dst` and `src` must be valid for `count` elements.
pub unsafe fn arraycpy<T>(
    dst: *mut T,
    src: *const T,
    count: usize,
    file: &CStr,
    line: u32,
) -> PetscErrorCode {
    unsafe {
        memcpy(
            dst.cast(),
            src.cast(),
            count.wrapping_mul(size_of::<T>()),
            file,
            line,
        )
    }
}

/// `PetscCall(PetscMalloc1(n, ptr))` in the function `func`. `n` converts like C `(size_t)n`.
#[macro_export]
macro_rules! petsc_malloc1 {
    ($func:expr, $n:expr, $ptr:expr) => {
        $crate::petsc_call!($func, unsafe {
            $crate::mem::malloc1($n as usize, $ptr, $func, $crate::cstr!(file!()), line!())
        })
    };
}

/// `PetscCall(PetscArraycpy(dst, src, count))` in the function `func`.
#[macro_export]
macro_rules! petsc_array_copy {
    ($func:expr, $dst:expr, $src:expr, $count:expr) => {
        $crate::petsc_call!($func, unsafe {
            $crate::mem::arraycpy($dst, $src, $count as usize, $crate::cstr!(file!()), line!())
        })
    };
}
