//! Port of `src/sys/utils/sortd.c`: sorting and searching arrays of `PetscReal`.
//!
//! The quicksorts are not stable, so each keeps the C pivot choice and swap order.
//! Equal keys and NaNs then end in the same positions as with the C code.
//!
//! # Safety
//!
//! Each exported function has the contract of the C function of the same name.

use core::ffi::CStr;
use core::slice;
use petsc_sys::{
    PETSC_ERR_ARG_WRONG, PETSC_FALSE, PETSC_SUCCESS, PETSC_TRUE, PETSC_USE_DEBUG, PetscBool,
    PetscCount, PetscErrorCode, PetscInt, PetscReal, PetscScalar, petsc_assert_pointer, petsc_call,
    petsc_check, petsc_int_cast,
};

/// Quicksort from Kernighan and Ritchie, page 87, as in `PetscSortReal_Private()`.
fn sort_real_private(v: &mut [PetscReal]) {
    let n = v.len();
    if n <= 2 {
        if n == 2 && v[0] > v[1] {
            v.swap(0, 1);
        }
        return;
    }
    let right = n - 1;
    v.swap(0, right / 2);
    let vl = v[0];
    let mut last = 0;
    for i in 1..=right {
        if v[i] < vl {
            last += 1;
            v.swap(last, i);
        }
    }
    v.swap(0, last);
    let (lo, hi) = v.split_at_mut(last);
    sort_real_private(lo);
    sort_real_private(&mut hi[1..]);
}

/// Selection sort for short arrays, as in `PetscSortReal()`.
fn sort_real_short(v: &mut [PetscReal]) {
    for k in 0..v.len() {
        let mut vk = v[k];
        for j in k + 1..v.len() {
            if vk > v[j] {
                v.swap(k, j);
                vk = v[k];
            }
        }
    }
}

/// `PetscSortRealWithArrayInt_Private()`: `sort_real_private()` that applies each swap to `w` too.
fn sort_real_with_array_int_private(v: &mut [PetscReal], w: &mut [PetscInt]) {
    let n = v.len();
    if n <= 2 {
        if n == 2 && v[0] > v[1] {
            v.swap(0, 1);
            w.swap(0, 1);
        }
        return;
    }
    let right = n - 1;
    v.swap(0, right / 2);
    w.swap(0, right / 2);
    let rvl = v[0];
    let mut last = 0;
    for i in 1..=right {
        if v[i] < rvl {
            last += 1;
            v.swap(last, i);
            w.swap(last, i);
        }
    }
    v.swap(0, last);
    w.swap(0, last);
    let (vlo, vhi) = v.split_at_mut(last);
    let (wlo, whi) = w.split_at_mut(last);
    sort_real_with_array_int_private(vlo, wlo);
    sort_real_with_array_int_private(&mut vhi[1..], &mut whi[1..]);
}

/// Quick-sort split by absolute value, shared by `PetscSortSplit()` and `PetscSortSplitReal()`.
/// The caller guarantees `ncut < a.len()`.
fn sort_split(ncut: usize, a: &mut [PetscReal], idx: &mut [PetscInt]) {
    let mut first = 0;
    let mut last = a.len() - 1;
    loop {
        let mut mid = first;
        let abskey = a[mid].abs();
        for j in first + 1..=last {
            if a[j].abs() >= abskey {
                mid += 1;
                a.swap(mid, j);
                idx.swap(mid, j);
            }
        }
        a.swap(mid, first);
        idx.swap(mid, first);
        if mid == ncut {
            break;
        } else if mid > ncut {
            last = mid - 1;
        } else {
            first = mid + 1;
        }
    }
}

/// # Safety
/// `X` must point to `n` values when `n > 1`, and `sorted` must be valid.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortedReal(
    n: PetscCount,
    X: *const PetscReal,
    sorted: *mut PetscBool,
) -> PetscErrorCode {
    let mut s = PETSC_TRUE;
    for i in 1..n.max(1) {
        if unsafe { *X.offset(i as isize) < *X.offset(i as isize - 1) } {
            s = PETSC_FALSE;
            break;
        }
    }
    unsafe { *sorted = s };
    PETSC_SUCCESS
}

/// # Safety
/// `v` must point to `n` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PetscSortReal(n: PetscCount, v: *mut PetscReal) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortReal";
    petsc_assert_pointer!(FUNC, v, 2);
    if n <= 0 {
        return PETSC_SUCCESS;
    }
    if n < 8 {
        sort_real_short(unsafe { slice::from_raw_parts_mut(v, n as usize) });
    } else {
        let len = petsc_int_cast!(FUNC, n);
        sort_real_private(unsafe { slice::from_raw_parts_mut(v, len as usize) });
    }
    PETSC_SUCCESS
}

/// # Safety
/// `r` and `Ii` must each point to `n` values.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortRealWithArrayInt(
    n: PetscCount,
    r: *mut PetscReal,
    Ii: *mut PetscInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortRealWithArrayInt";
    petsc_assert_pointer!(FUNC, r, 2);
    petsc_assert_pointer!(FUNC, Ii, 3);
    if n <= 0 {
        return PETSC_SUCCESS;
    }
    let r = unsafe { slice::from_raw_parts_mut(r, n as usize) };
    let ii = unsafe { slice::from_raw_parts_mut(Ii, n as usize) };
    if n < 8 {
        for k in 0..r.len() {
            let mut rk = r[k];
            for j in k + 1..r.len() {
                if rk > r[j] {
                    r.swap(k, j);
                    ii.swap(k, j);
                    rk = r[k];
                }
            }
        }
    } else {
        sort_real_with_array_int_private(r, ii);
    }
    PETSC_SUCCESS
}

/// # Safety
/// `t` must point to `n` sorted values, and `loc` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PetscFindReal(
    key: PetscReal,
    n: PetscCount,
    t: *const PetscReal,
    eps: PetscReal,
    loc: *mut PetscInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscFindReal";
    petsc_assert_pointer!(FUNC, loc, 5);
    if n == 0 {
        unsafe { *loc = -1 };
        return PETSC_SUCCESS;
    }
    petsc_assert_pointer!(FUNC, t, 3);
    let at = |i: PetscInt| unsafe { *t.offset(i as isize) };
    let mut lo: PetscInt = 0;
    let mut hi = petsc_int_cast!(FUNC, n);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if PETSC_USE_DEBUG {
            petsc_check!(
                at(lo) <= at(mid) && at(mid) <= at(hi - 1),
                FUNC,
                PETSC_ERR_ARG_WRONG,
                c"Input array was not sorted: (%g, %g, %g)",
                at(lo) as f64,
                at(mid) as f64,
                at(hi - 1) as f64
            );
        }
        if key < at(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let tlo = at(lo);
    let found = if (key - tlo).abs() < eps {
        lo
    } else {
        -(lo + PetscInt::from(key > tlo) + 1)
    };
    unsafe { *loc = found };
    PETSC_SUCCESS
}

/// # Safety
/// `n` must be valid, and `v` must point to `*n` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PetscSortRemoveDupsReal(
    n: *mut PetscInt,
    v: *mut PetscReal,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortRemoveDupsReal";
    let len = unsafe { *n };
    petsc_call!(FUNC, unsafe { PetscSortReal(len as PetscCount, v) });
    let mut s = 0;
    if len > 0 {
        let v = unsafe { slice::from_raw_parts_mut(v, len as usize) };
        let mut b = 0;
        for _ in 0..len - 1 {
            if v[b + s + 1] != v[b] {
                v[b + 1] = v[b + s + 1];
                b += 1;
            } else {
                s += 1;
            }
        }
    }
    unsafe { *n = len - s as PetscInt };
    PETSC_SUCCESS
}

/// # Safety
/// `a` and `idx` must each point to `n` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PetscSortSplit(
    ncut: PetscInt,
    n: PetscInt,
    a: *mut PetscScalar,
    idx: *mut PetscInt,
) -> PetscErrorCode {
    unsafe { PetscSortSplitReal(ncut, n, a, idx) }
}

/// # Safety
/// `a` and `idx` must each point to `n` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PetscSortSplitReal(
    ncut: PetscInt,
    n: PetscInt,
    a: *mut PetscReal,
    idx: *mut PetscInt,
) -> PetscErrorCode {
    if ncut < 0 || ncut > n - 1 {
        return PETSC_SUCCESS;
    }
    let a = unsafe { slice::from_raw_parts_mut(a, n as usize) };
    let idx = unsafe { slice::from_raw_parts_mut(idx, n as usize) };
    sort_split(ncut as usize, a, idx);
    PETSC_SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> PetscReal {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) % 17) as PetscReal - 8.0
    }

    #[test]
    fn sorts_ascending() {
        let mut seed = 1;
        for n in 0..200 {
            let mut v: Vec<PetscReal> = (0..n).map(|_| lcg(&mut seed)).collect();
            let mut w: Vec<PetscInt> = (0..n as PetscInt).collect();
            let orig = v.clone();
            let mut u = v.clone();
            sort_real_private(&mut u);
            sort_real_with_array_int_private(&mut v, &mut w);
            assert!(u.is_sorted() && u == v);
            assert!(w.iter().zip(&v).all(|(&i, &x)| orig[i as usize] == x));
        }
    }

    #[test]
    fn split_partitions_by_magnitude() {
        let mut seed = 7;
        for n in 1..100usize {
            for ncut in [0, n / 2, n - 1] {
                let mut a: Vec<PetscReal> = (0..n).map(|_| lcg(&mut seed)).collect();
                let mut idx: Vec<PetscInt> = (0..n as PetscInt).collect();
                sort_split(ncut, &mut a, &mut idx);
                let key = a[ncut].abs();
                assert!(a[..ncut].iter().all(|x| x.abs() >= key));
                assert!(a[ncut..].iter().all(|x| x.abs() <= key));
            }
        }
    }
}
