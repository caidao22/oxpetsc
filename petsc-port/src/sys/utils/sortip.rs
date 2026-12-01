//! Port of `src/sys/utils/sortip.c`: permutations that sort `PetscInt`, `PetscReal`, or strings.
//!
//! The quicksorts keep the C pivot choice and swap order, so equal keys give the C permutation.
//! Values are read through `idx` with raw pointer reads. As in C, `i[]` may then have more than `n`
//! entries when an optimized build passes an `idx` that is not the identity.
//!
//! # Safety
//!
//! Each exported function has the contract of the C function of the same name.

use core::ffi::{CStr, c_char, c_int};
use core::slice;
use petsc_sys::{
    PETSC_ERR_ARG_WRONG, PETSC_SUCCESS, PETSC_USE_DEBUG, PetscErrorCode, PetscInt, PetscReal, cstr,
    petsc_assert_pointer, petsc_check, petsc_int_fmt,
};

unsafe extern "C" {
    fn strcmp(a: *const c_char, b: *const c_char) -> c_int;
}

const IDENTITY_FMT: &CStr = cstr!(
    "Input array needs to be initialized to 0:%",
    petsc_int_fmt!()
);

/// `PetscCheckIdentity()`: in debug builds, `idx` must be `0, 1, ..., n - 1`.
macro_rules! check_identity {
    ($func:expr, $idx:expr) => {
        if PETSC_USE_DEBUG {
            for (k, &v) in $idx.iter().enumerate() {
                petsc_check!(
                    v == k as PetscInt,
                    $func,
                    PETSC_ERR_ARG_WRONG,
                    IDENTITY_FMT,
                    $idx.len() as PetscInt - 1
                );
            }
        }
    };
}

/// `PetscStrgrt()`: whether string `a` is greater than `b`. NULL is less than any string.
unsafe fn str_gt(a: *const c_char, b: *const c_char) -> bool {
    match (a.is_null(), b.is_null()) {
        (true, _) => false,
        (false, true) => true,
        (false, false) => unsafe { strcmp(a, b) > 0 },
    }
}

/// `PetscSort*WithPermutation_Private()`: quicksort of `vdx`, where `gt(a, b)` compares the values at `a` and `b`.
fn sort_perm_private(vdx: &mut [PetscInt], gt: &impl Fn(PetscInt, PetscInt) -> bool) {
    let n = vdx.len();
    if n <= 2 {
        if n == 2 && gt(vdx[0], vdx[1]) {
            vdx.swap(0, 1);
        }
        return;
    }
    let right = n - 1;
    vdx.swap(0, right / 2);
    let pivot = vdx[0];
    let mut last = 0;
    for i in 1..=right {
        if gt(pivot, vdx[i]) {
            last += 1;
            vdx.swap(last, i);
        }
    }
    vdx.swap(0, last);
    let (lo, hi) = vdx.split_at_mut(last);
    sort_perm_private(lo, gt);
    sort_perm_private(&mut hi[1..], gt);
}

/// Selection sort for fewer than 8 entries, else quicksort, as in `PetscSort*WithPermutation()`.
fn sort_perm(idx: &mut [PetscInt], gt: &impl Fn(PetscInt, PetscInt) -> bool) {
    if idx.len() >= 8 {
        sort_perm_private(idx, gt);
        return;
    }
    for k in 0..idx.len() {
        for j in k + 1..idx.len() {
            if gt(idx[k], idx[j]) {
                idx.swap(k, j);
            }
        }
    }
}

/// # Safety
/// `i` must hold the values that `idx` indexes, and `idx` must point to `n` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PetscSortIntWithPermutation(
    n: PetscInt,
    i: *const PetscInt,
    idx: *mut PetscInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortIntWithPermutation";
    if n <= 0 {
        return PETSC_SUCCESS;
    }
    petsc_assert_pointer!(FUNC, i, 2);
    petsc_assert_pointer!(FUNC, idx, 3);
    let idx = unsafe { slice::from_raw_parts_mut(idx, n as usize) };
    check_identity!(FUNC, idx);
    sort_perm(idx, &|a, b| unsafe {
        *i.offset(a as isize) > *i.offset(b as isize)
    });
    PETSC_SUCCESS
}

/// # Safety
/// `i` must hold the values that `idx` indexes, and `idx` must point to `n` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PetscSortRealWithPermutation(
    n: PetscInt,
    i: *const PetscReal,
    idx: *mut PetscInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortRealWithPermutation";
    if n <= 0 {
        return PETSC_SUCCESS;
    }
    petsc_assert_pointer!(FUNC, i, 2);
    petsc_assert_pointer!(FUNC, idx, 3);
    let idx = unsafe { slice::from_raw_parts_mut(idx, n as usize) };
    check_identity!(FUNC, idx);
    sort_perm(idx, &|a, b| unsafe {
        *i.offset(a as isize) > *i.offset(b as isize)
    });
    PETSC_SUCCESS
}

/// # Safety
/// `i` must hold the strings (or NULL) that `idx` indexes, and `idx` must point to `n` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PetscSortStrWithPermutation(
    n: PetscInt,
    i: *const *const c_char,
    idx: *mut PetscInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortStrWithPermutation";
    if n <= 0 {
        return PETSC_SUCCESS;
    }
    petsc_assert_pointer!(FUNC, i, 2);
    petsc_assert_pointer!(FUNC, idx, 3);
    let idx = unsafe { slice::from_raw_parts_mut(idx, n as usize) };
    check_identity!(FUNC, idx);
    sort_perm(idx, &|a, b| unsafe {
        str_gt(*i.offset(a as isize), *i.offset(b as isize))
    });
    PETSC_SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutation_sorts_values() {
        let mut seed: u64 = 3;
        for n in 1..200usize {
            let v: Vec<PetscInt> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 33) % 9) as PetscInt
                })
                .collect();
            let mut idx: Vec<PetscInt> = (0..n as PetscInt).collect();
            sort_perm(&mut idx, &|a, b| v[a as usize] > v[b as usize]);
            assert!(idx.windows(2).all(|w| v[w[0] as usize] <= v[w[1] as usize]));
            let mut seen = idx.clone();
            seen.sort();
            assert!(seen.iter().enumerate().all(|(k, &x)| x == k as PetscInt));
        }
    }

    #[test]
    fn null_strings_sort_first() {
        let s = [c"b".as_ptr(), core::ptr::null(), c"a".as_ptr()];
        unsafe {
            assert!(str_gt(s[0], s[2]) && str_gt(s[2], s[1]) && !str_gt(s[1], s[1]));
        }
    }
}
