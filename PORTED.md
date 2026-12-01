# Ported C files

Verified with PETSc 3.26.1, `PETSC_ARCH` with 32-bit `PetscInt`, double `PetscReal`, real
`PetscScalar`, debug build, MPICH. The default `PETSC_TESTS` set runs 1087 harness tests that pass
(4 skipped because they need `DATAFILESPATH`).

| C file | Rust module | Functions | difftest | Not called by the harness tests |
| --- | --- | --- | --- | --- |
| `src/sys/utils/sortd.c` | `petsc-port/src/sys/utils/sortd.rs` | All 7: `PetscSortedReal()`, `PetscSortReal()`, `PetscSortRealWithArrayInt()`, `PetscFindReal()`, `PetscSortRemoveDupsReal()`, `PetscSortSplit()`, `PetscSortSplitReal()` | 191665 cases, 0 mismatches | `PetscSortRemoveDupsReal()`, `PetscSortSplit()`, `PetscSortSplitReal()` |
| `src/sys/utils/sortip.c` | `petsc-port/src/sys/utils/sortip.rs` | All 3: `PetscSortIntWithPermutation()`, `PetscSortRealWithPermutation()`, `PetscSortStrWithPermutation()` | 7263 cases, 0 mismatches | `PetscSortStrWithPermutation()` |
| `src/sys/utils/sorti.c` | `petsc-port/src/sys/utils/sorti.rs` | 29 of 31; `PetscProcessTree()` and `PetscParallelSortedInt()` stay in C | 204829 cases, 0 mismatches | `PetscMergeIntArray()`, `PetscMergeIntArrayPair()`, `PetscSortedMPIInt()`, `PetscSortIntWithCountArray()`, `PetscSortIntWithMPIIntArray()`, `PetscSortRemoveDupsMPIInt()` |
