//! Rust forms of `SETERRQ()`, `PetscCheck()`, `PetscCall()`, `PetscAssertPointer()`, and `PetscIntCast()`.
//!
//! Errors go through `PetscError()`, so PETSc error handlers and tracebacks see them as from C code.
//! Message formats are `&CStr` C format strings, such as `c"..."` or `cstr!("%", petsc_int_fmt!())`.
//! Their arguments must have C-promoted types (`c_int`, `f64`, `*const c_char`).

use crate::{
    MPI_Comm, PETSC_CHAR, PETSC_DOUBLE, PETSC_ERR_ARG_OUTOFRANGE, PETSC_ERR_RETURN,
    PETSC_ERROR_INITIAL, PETSC_FLOAT, PETSC_INT32, PETSC_INT64, PETSC_SHORT, PetscBool,
    PetscDataType, PetscErrorCode, PetscErrorType, PetscInt64,
};
use core::ffi::{CStr, c_char, c_int, c_void};

unsafe extern "C" {
    pub fn PetscError(
        comm: MPI_Comm,
        line: c_int,
        func: *const c_char,
        file: *const c_char,
        n: PetscErrorCode,
        p: PetscErrorType,
        mess: *const c_char,
        ...
    ) -> PetscErrorCode;
    fn petscrs_comm_self() -> MPI_Comm;
    fn petscrs_check_pointer(ptr: *const c_void, dtype: PetscDataType) -> PetscBool;
}

pub fn comm_self() -> MPI_Comm {
    unsafe { petscrs_comm_self() }
}

/// The value `SETERRQ()` returns after `PetscError()` returned `ierr`.
pub fn seterrq_return(ierr: PetscErrorCode) -> PetscErrorCode {
    if ierr != 0 { ierr } else { PETSC_ERR_RETURN }
}

/// The `PetscDataType` and type name that `PetscAssertPointer()` uses for a pointee type.
pub trait PointeeType {
    const DTYPE: PetscDataType;
    const NAME: &'static CStr;
}

macro_rules! pointee_type {
    ($($t:ty => $dtype:expr, $name:literal;)*) => {
        $(impl PointeeType for $t {
            const DTYPE: PetscDataType = $dtype;
            const NAME: &'static CStr = $name;
        })*
    };
}

pointee_type! {
    i8 => PETSC_CHAR, c"char";
    u8 => PETSC_CHAR, c"unsigned char";
    i16 => PETSC_SHORT, c"short";
    u16 => PETSC_SHORT, c"unsigned short";
    f32 => PETSC_FLOAT, c"float";
    f64 => PETSC_DOUBLE, c"double";
    i32 => PETSC_INT32, c"int32_t";
    u32 => PETSC_INT32, c"uint32_t";
    i64 => PETSC_INT64, c"int64_t";
    u64 => PETSC_INT64, c"uint64_t";
    bool => PETSC_CHAR, c"memory";
}

impl<T> PointeeType for *const T {
    const DTYPE: PetscDataType = PETSC_CHAR;
    const NAME: &'static CStr = c"memory";
}

impl<T> PointeeType for *mut T {
    const DTYPE: PetscDataType = PETSC_CHAR;
    const NAME: &'static CStr = c"memory";
}

pub fn check_pointer<T: PointeeType>(ptr: *const T) -> bool {
    unsafe { petscrs_check_pointer(ptr.cast(), T::DTYPE) }
}

pub fn pointee_name<T: PointeeType>(_: *const T) -> *const c_char {
    T::NAME.as_ptr()
}

const INT_CAST_FMT: &CStr = crate::cstr!(
    "%",
    petsc_int64_fmt!(),
    " is too big for PetscInt, you may need to ./configure using --with-64-bit-indices"
);

/// Raises the error of a failed `PetscIntCast()` and returns its error code.
#[cold]
pub fn int_cast_error(a: PetscInt64, file: &CStr, line: u32) -> PetscErrorCode {
    let ierr = unsafe {
        PetscError(
            comm_self(),
            line as c_int,
            c"PetscIntCast".as_ptr(),
            file.as_ptr(),
            PETSC_ERR_ARG_OUTOFRANGE,
            PETSC_ERROR_INITIAL,
            INT_CAST_FMT.as_ptr(),
            a,
        )
    };
    seterrq_return(ierr)
}

/// A `&'static CStr` from string literals or macros that expand to them.
#[macro_export]
macro_rules! cstr {
    ($($s:tt)+) => {
        const {
            match ::core::ffi::CStr::from_bytes_with_nul(concat!($($s)+, "\0").as_bytes()) {
                Ok(s) => s,
                Err(_) => panic!("string contains NUL"),
            }
        }
    };
}

/// `SETERRQ(PETSC_COMM_SELF, code, fmt, ...)` in the function named `func`.
#[macro_export]
macro_rules! seterrq {
    ($func:expr, $code:expr, $fmt:expr $(, $arg:expr)* $(,)?) => {{
        let func: &::core::ffi::CStr = $func;
        let fmt: &::core::ffi::CStr = $fmt;
        let ierr = unsafe {
            $crate::error::PetscError(
                $crate::error::comm_self(),
                line!() as ::core::ffi::c_int,
                func.as_ptr(),
                $crate::cstr!(file!()).as_ptr(),
                $code,
                $crate::PETSC_ERROR_INITIAL,
                fmt.as_ptr()
                $(, $arg)*
            )
        };
        return $crate::error::seterrq_return(ierr);
    }};
}

/// `PetscCheck(cond, PETSC_COMM_SELF, code, fmt, ...)`.
#[macro_export]
macro_rules! petsc_check {
    ($cond:expr, $func:expr, $code:expr, $fmt:expr $(, $arg:expr)* $(,)?) => {
        if !($cond) {
            $crate::seterrq!($func, $code, $fmt $(, $arg)*);
        }
    };
}

/// `PetscCall(expr)`: on error, adds this function to the traceback and returns the error.
#[macro_export]
macro_rules! petsc_call {
    ($func:expr, $e:expr) => {{
        let ierr: $crate::PetscErrorCode = $e;
        if ierr != $crate::PETSC_SUCCESS {
            let func: &::core::ffi::CStr = $func;
            return unsafe {
                $crate::error::PetscError(
                    $crate::error::comm_self(),
                    line!() as ::core::ffi::c_int,
                    func.as_ptr(),
                    $crate::cstr!(file!()).as_ptr(),
                    ierr,
                    $crate::PETSC_ERROR_REPEAT,
                    c" ".as_ptr(),
                )
            };
        }
    }};
}

/// `PetscAssertPointer(ptr, arg)`: checks `ptr` in debug builds of PETSc only.
#[macro_export]
macro_rules! petsc_assert_pointer {
    ($func:expr, $ptr:ident, $arg:expr) => {
        if $crate::PETSC_USE_DEBUG {
            let ptr: *const _ = $ptr;
            $crate::petsc_check!(
                !ptr.is_null(),
                $func,
                $crate::PETSC_ERR_ARG_NULL,
                c"Null Pointer: Parameter # %d",
                $arg as ::core::ffi::c_int
            );
            $crate::petsc_check!(
                $crate::error::check_pointer(ptr),
                $func,
                $crate::PETSC_ERR_ARG_BADPTR,
                c"Invalid Pointer to %s: Argument '%s' (parameter # %d)",
                $crate::error::pointee_name(ptr),
                $crate::cstr!(stringify!($ptr)).as_ptr(),
                $arg as ::core::ffi::c_int
            );
        }
    };
}

/// `PetscIntCast(a, &b)` inside `PetscCall()`: evaluates to `b`, or returns the error.
#[macro_export]
macro_rules! petsc_int_cast {
    ($func:expr, $a:expr) => {{
        let a: $crate::PetscInt64 = $a as $crate::PetscInt64;
        match $crate::PetscInt::try_from(a) {
            Ok(b) => b,
            Err(_) => {
                $crate::petsc_call!(
                    $func,
                    $crate::error::int_cast_error(a, $crate::cstr!(file!()), line!())
                );
                unreachable!()
            }
        }
    }};
}
