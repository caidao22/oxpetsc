//! Port of `src/sys/utils/sorti.c`: sorting, searching, and merging integer arrays.
//!
//! The quicksorts keep the C median-of-three pivot and two-way partition, so companion arrays
//! of equal keys end in the same order as with the C code.
//! `PetscProcessTree()` and `PetscParallelSortedInt()` remain in C.
//!
//! # Safety
//!
//! Each exported function has the contract of the C function of the same name.

use core::ffi::{CStr, c_void};
use core::hash::{BuildHasherDefault, Hasher};
use core::slice;
use petsc_sys::{
    PETSC_ERR_ARG_WRONG, PETSC_FALSE, PETSC_SUCCESS, PETSC_USE_DEBUG, PetscBool, PetscCount,
    PetscErrorCode, PetscInt, PetscInt64, PetscMPIInt, PetscScalar, cstr, petsc_array_copy,
    petsc_assert_pointer, petsc_call, petsc_check, petsc_count_fmt, petsc_int_cast, petsc_int_fmt,
    petsc_malloc1,
};
use std::collections::HashSet;

/// Arrays permuted along with the keys of a sort.
trait Companions: Sized {
    fn swap_pair(&mut self, i: usize, j: usize);
    fn split_off_at(self, mid: usize) -> (Self, Self);
}

impl Companions for () {
    fn swap_pair(&mut self, _: usize, _: usize) {}
    fn split_off_at(self, _: usize) -> (Self, Self) {
        ((), ())
    }
}

impl<A> Companions for &mut [A] {
    fn swap_pair(&mut self, i: usize, j: usize) {
        self.swap(i, j);
    }
    fn split_off_at(self, mid: usize) -> (Self, Self) {
        self.split_at_mut(mid)
    }
}

impl<A: Companions, B: Companions> Companions for (A, B) {
    fn swap_pair(&mut self, i: usize, j: usize) {
        self.0.swap_pair(i, j);
        self.1.swap_pair(i, j);
    }
    fn split_off_at(self, mid: usize) -> (Self, Self) {
        let (a0, a1) = self.0.split_off_at(mid);
        let (b0, b1) = self.1.split_off_at(mid);
        ((a0, b0), (a1, b1))
    }
}

/// `MEDIAN3()`: the index of the median of `v[a]`, `v[b]`, and `v[c]`.
fn median3<T: PartialOrd>(v: &[T], a: usize, b: usize, c: usize) -> usize {
    if v[a] < v[b] {
        if v[b] < v[c] {
            b
        } else if v[a] < v[c] {
            c
        } else {
            a
        }
    } else if v[c] < v[b] {
        b
    } else if v[a] < v[c] {
        a
    } else {
        c
    }
}

/// Whether `a` sorts strictly before `b`, in increasing order or, if `REV`, decreasing order.
#[inline]
fn before<const REV: bool, T: PartialOrd>(a: T, b: T) -> bool {
    if REV { a > b } else { a < b }
}

/// `QuickSort1()`, `QuickSort2()`, `QuickSort3()`, and, if `REV`, `QuickSortReverse1()`.
fn quick_sort<const REV: bool, T: Copy + PartialOrd, C: Companions>(x: &mut [T], mut c: C) {
    let n = x.len();
    if n < 8 {
        for i in 0..n {
            let mut pivot = x[i];
            for j in i + 1..n {
                if before::<REV, T>(x[j], pivot) {
                    x.swap(i, j);
                    c.swap_pair(i, j);
                    pivot = x[i];
                }
            }
        }
        return;
    }
    let hi = n - 1;
    let pivot = x[median3(x, hi / 4, hi / 2, hi / 4 * 3)];
    let (mut l, mut r) = (0, hi);
    loop {
        while before::<REV, T>(x[l], pivot) {
            l += 1;
        }
        while before::<REV, T>(pivot, x[r]) {
            r -= 1;
        }
        if l >= r {
            r += 1;
            break;
        }
        x.swap(l, r);
        c.swap_pair(l, r);
        l += 1;
        r -= 1;
    }
    let (xl, xr) = x.split_at_mut(r);
    let (cl, cr) = c.split_off_at(r);
    quick_sort::<REV, T, C>(&mut xl[..l], cl.split_off_at(l).0);
    quick_sort::<REV, T, C>(xr, cr);
}

/// A mutable slice of `n` entries at `p`, empty when `n <= 0`.
unsafe fn array<'a, T>(p: *mut T, n: PetscCount) -> &'a mut [T] {
    if n <= 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(p, n as usize) }
    }
}

/// `PetscSorted()`: whether `x[0], ..., x[n - 1]` is in increasing order.
unsafe fn is_sorted<T: PartialOrd>(n: PetscCount, x: *const T) -> bool {
    (1..n.max(1)).all(|i| unsafe { *x.offset(i as isize) >= *x.offset(i as isize - 1) })
}

/// `PetscCheckSorted()`: checks the order in debug builds only.
macro_rules! check_sorted {
    ($func:expr, $n:expr, $x:expr) => {
        if PETSC_USE_DEBUG {
            petsc_check!(
                unsafe { is_sorted($n as PetscCount, $x) },
                $func,
                PETSC_ERR_ARG_WRONG,
                c"Input array needs to be sorted"
            );
        }
    };
}

/// # Safety
/// `X` must point to `n` values, and `sorted` must be valid.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortedInt(
    n: PetscCount,
    X: *const PetscInt,
    sorted: *mut PetscBool,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortedInt";
    if n != 0 {
        petsc_assert_pointer!(FUNC, X, 2);
    }
    petsc_assert_pointer!(FUNC, sorted, 3);
    unsafe { *sorted = is_sorted(n, X) };
    PETSC_SUCCESS
}

/// # Safety
/// `X` must point to `n` values, and `sorted` must be valid.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortedInt64(
    n: PetscCount,
    X: *const PetscInt64,
    sorted: *mut PetscBool,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortedInt64";
    if n != 0 {
        petsc_assert_pointer!(FUNC, X, 2);
    }
    petsc_assert_pointer!(FUNC, sorted, 3);
    unsafe { *sorted = is_sorted(n, X) };
    PETSC_SUCCESS
}

/// # Safety
/// `X` must point to `n` values, and `sorted` must be valid.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortedMPIInt(
    n: PetscCount,
    X: *const PetscMPIInt,
    sorted: *mut PetscBool,
) -> PetscErrorCode {
    unsafe { *sorted = is_sorted(n, X) };
    PETSC_SUCCESS
}

/// Body of `PetscSortInt()`, also called by `PetscSortRemoveDupsInt()`.
#[allow(non_snake_case)]
unsafe fn sort_int(n: PetscCount, X: *mut PetscInt) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortInt";
    if n != 0 {
        petsc_assert_pointer!(FUNC, X, 2);
    }
    let len = petsc_int_cast!(FUNC, n);
    quick_sort::<false, _, _>(unsafe { array(X, len as PetscCount) }, ());
    PETSC_SUCCESS
}

/// # Safety
/// `X` must point to `n` values.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortInt(n: PetscCount, X: *mut PetscInt) -> PetscErrorCode {
    unsafe { sort_int(n, X) }
}

/// # Safety
/// `X` must point to `n` values.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortInt64(n: PetscCount, X: *mut PetscInt64) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortInt64";
    if n != 0 {
        petsc_assert_pointer!(FUNC, X, 2);
    }
    quick_sort::<false, _, _>(unsafe { array(X, n) }, ());
    PETSC_SUCCESS
}

/// # Safety
/// `X` must point to `n` values.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortCount(n: PetscCount, X: *mut PetscCount) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortCount";
    if n != 0 {
        petsc_assert_pointer!(FUNC, X, 2);
    }
    quick_sort::<false, _, _>(unsafe { array(X, n) }, ());
    PETSC_SUCCESS
}

/// # Safety
/// `X` must point to `n` values.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortReverseInt(n: PetscCount, X: *mut PetscInt) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortReverseInt";
    if n != 0 {
        petsc_assert_pointer!(FUNC, X, 2);
    }
    quick_sort::<true, _, _>(unsafe { array(X, n) }, ());
    PETSC_SUCCESS
}

/// # Safety
/// `X` must point to `n` values.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortMPIInt(n: PetscCount, X: *mut PetscMPIInt) -> PetscErrorCode {
    quick_sort::<false, _, _>(unsafe { array(X, n) }, ());
    PETSC_SUCCESS
}

/// Removes repeated values from the sorted `x[0], ..., x[*n - 1]` and updates `*n`.
unsafe fn remove_sorted_dups<T: PartialEq + Copy>(n: *mut PetscInt, x: *mut T) {
    let len = unsafe { *n };
    let v = unsafe { array(x, len as PetscCount) };
    let (mut b, mut s) = (0, 0);
    for _ in 1..len {
        if v[b + s + 1] != v[b] {
            v[b + 1] = v[b + s + 1];
            b += 1;
        } else {
            s += 1;
        }
    }
    unsafe { *n = len - s as PetscInt };
}

/// Body of `PetscSortedRemoveDupsInt()`, also called by `PetscSortRemoveDupsInt()`.
#[allow(non_snake_case)]
unsafe fn sorted_remove_dups_int(n: *mut PetscInt, X: *mut PetscInt) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortedRemoveDupsInt";
    petsc_assert_pointer!(FUNC, n, 1);
    let len = unsafe { *n };
    check_sorted!(FUNC, len, X.cast_const());
    unsafe { remove_sorted_dups(n, X) };
    PETSC_SUCCESS
}

/// # Safety
/// `n` must be valid, and `X` must point to `*n` sorted values.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortedRemoveDupsInt(
    n: *mut PetscInt,
    X: *mut PetscInt,
) -> PetscErrorCode {
    unsafe { sorted_remove_dups_int(n, X) }
}

/// # Safety
/// `n` must be valid, and `X` must point to `*n` values.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortRemoveDupsInt(
    n: *mut PetscInt,
    X: *mut PetscInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortRemoveDupsInt";
    petsc_assert_pointer!(FUNC, n, 1);
    petsc_call!(FUNC, unsafe { sort_int(*n as PetscCount, X) });
    petsc_call!(FUNC, unsafe { sorted_remove_dups_int(n, X) });
    PETSC_SUCCESS
}

/// # Safety
/// `n` must be valid, and `X` must point to `*n` values.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortRemoveDupsMPIInt(
    n: *mut PetscInt,
    X: *mut PetscMPIInt,
) -> PetscErrorCode {
    unsafe {
        quick_sort::<false, _, _>(array(X, *n as PetscCount), ());
        remove_sorted_dups(n, X);
    }
    PETSC_SUCCESS
}

/// Whether the sorted `x[0], ..., x[n - 1]` has repeated values.
unsafe fn has_sorted_dups<T: PartialEq>(n: PetscCount, x: *const T) -> bool {
    (0..n - 1).any(|i| unsafe { *x.offset(i as isize + 1) == *x.offset(i as isize) })
}

/// # Safety
/// `X` must point to `n` sorted values, and `flg` must be valid.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortedCheckDupsInt(
    n: PetscCount,
    X: *const PetscInt,
    flg: *mut PetscBool,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortedCheckDupsInt";
    check_sorted!(FUNC, n, X);
    unsafe { *flg = has_sorted_dups(n, X) };
    PETSC_SUCCESS
}

/// # Safety
/// `X` must point to `n` sorted values, and `flg` must be valid.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortedCheckDupsCount(
    n: PetscCount,
    X: *const PetscCount,
    flg: *mut PetscBool,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortedCheckDupsCount";
    check_sorted!(FUNC, n, X);
    unsafe { *flg = has_sorted_dups(n, X) };
    PETSC_SUCCESS
}

/// Multiplicative hash for integer keys.
#[derive(Default)]
struct IntHasher(u64);

impl Hasher for IntHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_i32(&mut self, v: i32) {
        self.write_i64(i64::from(v));
    }
    fn write_i64(&mut self, v: i64) {
        self.0 = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// # Safety
/// `X` must point to `n` values, and `dups` must be valid.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscCheckDupsInt(
    n: PetscInt,
    X: *const PetscInt,
    dups: *mut PetscBool,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscCheckDupsInt";
    if n != 0 {
        petsc_assert_pointer!(FUNC, X, 2);
    }
    petsc_assert_pointer!(FUNC, dups, 3);
    let mut found = PETSC_FALSE;
    if n > 1 {
        let mut seen = HashSet::with_capacity_and_hasher(
            n as usize,
            BuildHasherDefault::<IntHasher>::default(),
        );
        found = unsafe { slice::from_raw_parts(X, n as usize) }
            .iter()
            .any(|&v| !seen.insert(v));
    }
    unsafe { *dups = found };
    PETSC_SUCCESS
}

const FIND_INT_FMT: &CStr = cstr!(
    "Input array was not sorted: (%",
    petsc_int_fmt!(),
    ", %",
    petsc_int_fmt!(),
    ", %",
    petsc_int_fmt!(),
    ")"
);

const FIND_COUNT_FMT: &CStr = cstr!(
    "Input array was not sorted: (%",
    petsc_count_fmt!(),
    ", %",
    petsc_count_fmt!(),
    ", %",
    petsc_count_fmt!(),
    ")"
);

/// # Safety
/// `X` must point to `n` sorted values, and `loc` must be valid.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscFindInt(
    key: PetscInt,
    n: PetscCount,
    X: *const PetscInt,
    loc: *mut PetscInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscFindInt";
    petsc_assert_pointer!(FUNC, loc, 4);
    if n == 0 {
        unsafe { *loc = -1 };
        return PETSC_SUCCESS;
    }
    petsc_assert_pointer!(FUNC, X, 3);
    let at = |i: PetscInt| unsafe { *X.offset(i as isize) };
    let mut lo: PetscInt = 0;
    let mut hi = petsc_int_cast!(FUNC, n);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if PETSC_USE_DEBUG {
            petsc_check!(
                at(lo) <= at(mid) && at(mid) <= at(hi - 1),
                FUNC,
                PETSC_ERR_ARG_WRONG,
                FIND_INT_FMT,
                at(lo),
                at(mid),
                at(hi - 1)
            );
        }
        if key < at(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let found = if key == at(lo) {
        lo
    } else {
        -(lo + PetscInt::from(key > at(lo)) + 1)
    };
    unsafe { *loc = found };
    PETSC_SUCCESS
}

/// # Safety
/// `X` must point to `n` sorted values, and `loc` must be valid.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscFindCount(
    key: PetscCount,
    n: PetscCount,
    X: *const PetscCount,
    loc: *mut PetscCount,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscFindCount";
    petsc_assert_pointer!(FUNC, loc, 4);
    if n == 0 {
        unsafe { *loc = -1 };
        return PETSC_SUCCESS;
    }
    petsc_assert_pointer!(FUNC, X, 3);
    let at = |i: PetscCount| unsafe { *X.offset(i as isize) };
    let (mut lo, mut hi): (PetscCount, PetscCount) = (0, n);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if PETSC_USE_DEBUG {
            petsc_check!(
                at(lo) <= at(mid) && at(mid) <= at(hi - 1),
                FUNC,
                PETSC_ERR_ARG_WRONG,
                FIND_COUNT_FMT,
                at(lo),
                at(mid),
                at(hi - 1)
            );
        }
        if key < at(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let found = if key == at(lo) {
        lo
    } else {
        -(lo + PetscCount::from(key > at(lo)) + 1)
    };
    unsafe { *loc = found };
    PETSC_SUCCESS
}

/// # Safety
/// `X` must point to `n` sorted values, and `loc` must be valid.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscFindMPIInt(
    key: PetscMPIInt,
    n: PetscCount,
    X: *const PetscMPIInt,
    loc: *mut PetscInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscFindMPIInt";
    petsc_assert_pointer!(FUNC, loc, 4);
    if n == 0 {
        unsafe { *loc = -1 };
        return PETSC_SUCCESS;
    }
    petsc_assert_pointer!(FUNC, X, 3);
    let at = |i: PetscCount| unsafe { *X.offset(i as isize) };
    let (mut lo, mut hi): (PetscCount, PetscCount) = (0, n);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if PETSC_USE_DEBUG {
            petsc_check!(
                at(lo) <= at(mid) && at(mid) <= at(hi - 1),
                FUNC,
                PETSC_ERR_ARG_WRONG,
                c"Input array was not sorted: (%d, %d, %d)",
                at(lo),
                at(mid),
                at(hi - 1)
            );
        }
        if key < at(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let found = if key == at(lo) {
        lo
    } else {
        -(lo + PetscCount::from(key > at(lo)) + 1)
    };
    let found = petsc_int_cast!(FUNC, found);
    unsafe { *loc = found };
    PETSC_SUCCESS
}

macro_rules! sort_with_arrays {
    ($(#[doc = $doc:literal])* $name:ident($x:ty $(, $y:ident: $yt:ty)+)) => {
        $(#[doc = $doc])*
        /// # Safety
        /// Each array must point to `n` values.
        #[unsafe(no_mangle)]
        #[allow(non_snake_case)]
        pub unsafe extern "C" fn $name(n: PetscCount, X: *mut $x $(, $y: *mut $yt)+) -> PetscErrorCode {
            unsafe { quick_sort::<false, _, _>(array(X, n), sort_with_arrays!(@companions n $(, $y)+)) };
            PETSC_SUCCESS
        }
    };
    (@companions $n:ident, $y:ident) => { array($y, $n) };
    (@companions $n:ident, $y:ident, $z:ident) => { (array($y, $n), array($z, $n)) };
}

sort_with_arrays!(PetscSortIntWithArray(PetscInt, Y: PetscInt));
sort_with_arrays!(PetscSortIntWithArrayPair(PetscInt, Y: PetscInt, Z: PetscInt));
sort_with_arrays!(PetscSortIntWithMPIIntArray(PetscInt, Y: PetscMPIInt));
sort_with_arrays!(PetscSortIntWithCountArray(PetscInt, Y: PetscCount));
sort_with_arrays!(PetscSortIntWithIntCountArrayPair(PetscInt, Y: PetscInt, Z: PetscCount));
sort_with_arrays!(PetscSortMPIIntWithArray(PetscMPIInt, Y: PetscMPIInt));
sort_with_arrays!(PetscSortMPIIntWithIntArray(PetscMPIInt, Y: PetscInt));
sort_with_arrays!(PetscSortIntWithScalarArray(PetscInt, Y: PetscScalar));

/// Recursion of `PetscSortIntWithDataArray()`: entry `i` of `y` is `size` bytes at `y + size * i`.
unsafe fn sort_int_with_data_array(
    x: &mut [PetscInt],
    y: *mut u8,
    size: usize,
    t2: *mut c_void,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscSortIntWithDataArray";
    let row = |i: usize| y.wrapping_add(size.wrapping_mul(i)).cast::<c_void>();
    // SWAP2Data(): swaps keys i and j and their data through the workspace t2.
    macro_rules! swap2data {
        ($i:expr, $j:expr) => {{
            let (i, j) = ($i, $j);
            x.swap(i, j);
            petsc_array_copy!(
                FUNC,
                t2.cast::<u8>(),
                row(i).cast::<u8>().cast_const(),
                size
            );
            petsc_array_copy!(
                FUNC,
                row(i).cast::<u8>(),
                row(j).cast::<u8>().cast_const(),
                size
            );
            petsc_array_copy!(
                FUNC,
                row(j).cast::<u8>(),
                t2.cast::<u8>().cast_const(),
                size
            );
        }};
    }
    let n = x.len();
    if n < 8 {
        for i in 0..n {
            let mut pivot = x[i];
            for j in i + 1..n {
                if pivot > x[j] {
                    swap2data!(i, j);
                    pivot = x[i];
                }
            }
        }
        return PETSC_SUCCESS;
    }
    let hi = n - 1;
    let pivot = x[median3(x, hi / 4, hi / 2, hi / 4 * 3)];
    let (mut l, mut r) = (0, hi);
    loop {
        while x[l] < pivot {
            l += 1;
        }
        while x[r] > pivot {
            r -= 1;
        }
        if l >= r {
            r += 1;
            break;
        }
        swap2data!(l, r);
        l += 1;
        r -= 1;
    }
    let (xl, xr) = x.split_at_mut(r);
    petsc_call!(FUNC, unsafe {
        sort_int_with_data_array(&mut xl[..l], y, size, t2)
    });
    petsc_call!(FUNC, unsafe {
        sort_int_with_data_array(xr, row(r).cast::<u8>(), size, t2)
    });
    PETSC_SUCCESS
}

/// # Safety
/// `X` must point to `n` values, `Y` to `n` entries of `size` bytes, and `t2` to `size` bytes.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscSortIntWithDataArray(
    n: PetscCount,
    X: *mut PetscInt,
    Y: *mut c_void,
    size: usize,
    t2: *mut c_void,
) -> PetscErrorCode {
    unsafe { sort_int_with_data_array(array(X, n), Y.cast(), size, t2) }
}

/// # Safety
/// `aI` and `bI` must point to `an` and `bn` sorted values, `n` and `L` must be valid,
/// and a non-NULL `*L` must have room for the merged values.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscMergeIntArray(
    an: PetscInt,
    aI: *const PetscInt,
    bn: PetscInt,
    bI: *const PetscInt,
    n: *mut PetscInt,
    L: *mut *mut PetscInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscMergeIntArray";
    let mut l = unsafe { *L };
    if l.is_null() {
        petsc_malloc1!(FUNC, an + bn, L);
        l = unsafe { *L };
    }
    let a = |i: PetscInt| unsafe { *aI.offset(i as isize) };
    let b = |i: PetscInt| unsafe { *bI.offset(i as isize) };
    let (mut k, mut ak, mut bk): (PetscInt, PetscInt, PetscInt) = (0, 0, 0);
    while ak < an && bk < bn {
        let v = if a(ak) == b(bk) {
            ak += 1;
            bk += 1;
            a(ak - 1)
        } else if a(ak) < b(bk) {
            ak += 1;
            a(ak - 1)
        } else {
            bk += 1;
            b(bk - 1)
        };
        unsafe { *l.offset(k as isize) = v };
        k += 1;
    }
    if ak < an {
        petsc_array_copy!(
            FUNC,
            l.wrapping_offset(k as isize),
            aI.wrapping_offset(ak as isize),
            an - ak
        );
        k += an - ak;
    }
    if bk < bn {
        petsc_array_copy!(
            FUNC,
            l.wrapping_offset(k as isize),
            bI.wrapping_offset(bk as isize),
            bn - bk
        );
        k += bn - bk;
    }
    unsafe { *n = k };
    PETSC_SUCCESS
}

/// # Safety
/// `aI`, `aJ` and `bI`, `bJ` must point to `an` and `bn` values, `aI` and `bI` sorted. `n`, `L`,
/// and `J` must be valid, and non-NULL `*L` and `*J` must have room for `an + bn` values.
#[unsafe(no_mangle)]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe extern "C" fn PetscMergeIntArrayPair(
    an: PetscInt,
    aI: *const PetscInt,
    aJ: *const PetscInt,
    bn: PetscInt,
    bI: *const PetscInt,
    bJ: *const PetscInt,
    n: *mut PetscInt,
    L: *mut *mut PetscInt,
    J: *mut *mut PetscInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscMergeIntArrayPair";
    petsc_assert_pointer!(FUNC, L, 8);
    petsc_assert_pointer!(FUNC, J, 9);
    let total = an + bn;
    unsafe { *n = total };
    if unsafe { *L }.is_null() {
        petsc_malloc1!(FUNC, total, L);
    }
    let l = unsafe { *L };
    if unsafe { *J }.is_null() {
        petsc_malloc1!(FUNC, total, J);
    }
    let j = unsafe { *J };
    let get = |p: *const PetscInt, i: PetscInt| unsafe { *p.offset(i as isize) };
    let (mut k, mut ak, mut bk): (PetscInt, PetscInt, PetscInt) = (0, 0, 0);
    while ak < an && bk < bn {
        let (vi, vj) = if get(aI, ak) <= get(bI, bk) {
            ak += 1;
            (get(aI, ak - 1), get(aJ, ak - 1))
        } else {
            bk += 1;
            (get(bI, bk - 1), get(bJ, bk - 1))
        };
        unsafe {
            *l.offset(k as isize) = vi;
            *j.offset(k as isize) = vj;
        }
        k += 1;
    }
    if ak < an {
        let (dl, dj) = (l.wrapping_offset(k as isize), j.wrapping_offset(k as isize));
        petsc_array_copy!(FUNC, dl, aI.wrapping_offset(ak as isize), an - ak);
        petsc_array_copy!(FUNC, dj, aJ.wrapping_offset(ak as isize), an - ak);
        k += an - ak;
    }
    if bk < bn {
        let (dl, dj) = (l.wrapping_offset(k as isize), j.wrapping_offset(k as isize));
        petsc_array_copy!(FUNC, dl, bI.wrapping_offset(bk as isize), bn - bk);
        petsc_array_copy!(FUNC, dj, bJ.wrapping_offset(bk as isize), bn - bk);
    }
    PETSC_SUCCESS
}

/// # Safety
/// `aI` and `bI` must point to `an` and `bn` sorted values, `n` and `L` must be valid,
/// and a non-NULL `*L` must have room for the merged values.
///
/// Where the C code reads one entry past the end of an exhausted `aI` or `bI`, this treats the
/// exhausted array as larger than any value. Both give the same result on all other inputs.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "C" fn PetscMergeMPIIntArray(
    an: PetscInt,
    aI: *const PetscMPIInt,
    bn: PetscInt,
    bI: *const PetscMPIInt,
    n: *mut PetscInt,
    L: *mut *mut PetscMPIInt,
) -> PetscErrorCode {
    const FUNC: &CStr = c"PetscMergeMPIIntArray";
    if unsafe { *L }.is_null() {
        petsc_malloc1!(FUNC, an + bn, L);
    }
    let l = unsafe { *L };
    let a = |i: PetscInt| unsafe { *aI.offset(i as isize) };
    let b = |i: PetscInt| unsafe { *bI.offset(i as isize) };
    let (mut ai, mut bi, mut k): (PetscInt, PetscInt, PetscInt) = (0, 0, 0);
    while ai < an || bi < bn {
        let mut t: PetscInt = -1;
        while ai < an && (bn == 0 || (bn > 0 && bi >= bn) || a(ai) <= b(bi)) {
            t = PetscInt::from(a(ai));
            unsafe { *l.offset(k as isize) = a(ai) };
            k += 1;
            ai += 1;
        }
        while bi < bn && PetscInt::from(b(bi)) == t {
            bi += 1;
        }
        while bi < bn && (an == 0 || (an > 0 && ai >= an) || b(bi) <= a(ai)) {
            t = PetscInt::from(b(bi));
            unsafe { *l.offset(k as isize) = b(bi) };
            k += 1;
            bi += 1;
        }
        while ai < an && PetscInt::from(a(ai)) == t {
            ai += 1;
        }
    }
    unsafe { *n = k };
    PETSC_SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(seed: &mut u64, n: usize, range: u64) -> Vec<PetscInt> {
        (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((*seed >> 33) % range) as PetscInt
            })
            .collect()
    }

    #[test]
    fn sorts_with_companions() {
        let mut seed = 11;
        for n in 0..300 {
            let x0 = values(&mut seed, n, 13);
            let mut x = x0.clone();
            let mut y: Vec<PetscInt> = (0..n as PetscInt).collect();
            quick_sort::<false, _, _>(&mut x, &mut y[..]);
            assert!(x.is_sorted());
            assert!(y.iter().zip(&x).all(|(&i, &v)| x0[i as usize] == v));
            let mut r = x0.clone();
            quick_sort::<true, _, _>(&mut r, ());
            assert!(r.iter().rev().is_sorted());
        }
    }

    #[test]
    fn merges_like_set_union() {
        let mut seed = 5;
        for (an, bn) in [(0, 0), (0, 5), (5, 0), (7, 3), (3, 7), (40, 40)] {
            let mut a: Vec<PetscMPIInt> = values(&mut seed, an, 20)
                .into_iter()
                .map(|v| v as PetscMPIInt)
                .collect();
            let mut b: Vec<PetscMPIInt> = values(&mut seed, bn, 20)
                .into_iter()
                .map(|v| v as PetscMPIInt)
                .collect();
            a.sort();
            a.dedup();
            b.sort();
            b.dedup();
            let mut out = vec![0; a.len() + b.len()];
            let (mut n, mut l) = (0, out.as_mut_ptr());
            unsafe {
                PetscMergeMPIIntArray(
                    a.len() as PetscInt,
                    a.as_ptr(),
                    b.len() as PetscInt,
                    b.as_ptr(),
                    &mut n,
                    &mut l,
                );
            }
            let mut want: Vec<PetscMPIInt> = a.iter().chain(&b).copied().collect();
            want.sort();
            want.dedup();
            assert_eq!(&out[..n as usize], &want[..]);
        }
    }
}
