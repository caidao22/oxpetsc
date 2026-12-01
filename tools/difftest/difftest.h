/*
  Helpers for programs that compare Rust ports with the C originals, bit for bit.

  The C functions come from libpetsc. The Rust functions come from dlopen() with RTLD_LOCAL,
  so they do not interpose libpetsc here. Resolve() confirms that each Rust symbol is from libpetsc_rs.
*/
#pragma once
#define _GNU_SOURCE
#include <petscsys.h>
#include <dlfcn.h>

#define NPATTERN 8

static PetscInt ncases, nmismatch;
static uint64_t rng = 0x9E3779B97F4A7C15ULL;

static inline uint64_t Next(void)
{
  rng ^= rng >> 12;
  rng ^= rng << 25;
  rng ^= rng >> 27;
  return rng * 0x2545F4914F6CDD1DULL;
}

static inline PetscReal Uniform(void)
{
  return (PetscReal)((Next() >> 11) * 0x1.0p-53) * 2 - 1;
}

/* Patterns: random, few values, ascending, descending, constant, organ pipe, specials, small signed integers */
static inline void FillReal(PetscReal v[], PetscInt n, int pattern)
{
  const PetscReal specials[] = {NAN, -0.0, 0.0, INFINITY, -INFINITY, 1.0, -1.0};

  for (PetscInt i = 0; i < n; i++) {
    switch (pattern) {
    case 0:
      v[i] = Uniform();
      break;
    case 1:
      v[i] = (PetscReal)(Next() % 4);
      break;
    case 2:
      v[i] = (PetscReal)i;
      break;
    case 3:
      v[i] = (PetscReal)(n - i);
      break;
    case 4:
      v[i] = 1.0;
      break;
    case 5:
      v[i] = (PetscReal)PetscMin(i, n - 1 - i);
      break;
    case 6:
      v[i] = Next() % 2 ? specials[Next() % PETSC_STATIC_ARRAY_LENGTH(specials)] : Uniform();
      break;
    default:
      v[i] = (PetscReal)((PetscInt)(Next() % 7) - 3);
    }
  }
}

/* The FillReal() patterns, with full-range random values for patterns 0 and 6 */
static inline void FillInt(PetscInt v[], PetscInt n, int pattern)
{
  for (PetscInt i = 0; i < n; i++) {
    switch (pattern) {
    case 0:
    case 6:
      v[i] = (PetscInt)Next();
      break;
    case 1:
      v[i] = (PetscInt)(Next() % 4);
      break;
    case 2:
      v[i] = i;
      break;
    case 3:
      v[i] = n - i;
      break;
    case 4:
      v[i] = 1;
      break;
    case 5:
      v[i] = PetscMin(i, n - 1 - i);
      break;
    default:
      v[i] = (PetscInt)(Next() % 7) - 3;
    }
  }
}

/* PETSc quicksorts take quadratic time and stack depth on these patterns, so large sizes skip them */
static inline PetscBool SkipLarge(PetscInt n, int pattern)
{
  return (PetscBool)(n > 4097 && (pattern == 1 || pattern == 4 || pattern == 7));
}

static inline void Iota(PetscInt v[], PetscInt n)
{
  for (PetscInt i = 0; i < n; i++) v[i] = i;
}

static inline void Check(PetscBool same, const char *fn, PetscInt n, int pattern, const char *what)
{
  ncases++;
  if (same) return;
  if (nmismatch++ < 20) (void)PetscPrintf(PETSC_COMM_SELF, "MISMATCH %s n=%" PetscInt_FMT " pattern=%d: %s\n", fn, n, pattern, what);
}

static inline PetscBool Same(const void *a, const void *b, size_t bytes)
{
  return (PetscBool)(bytes == 0 || !memcmp(a, b, bytes));
}

static inline PetscErrorCode Resolve(void *lib, const char *name, void **fn)
{
  Dl_info info;

  PetscFunctionBeginUser;
  *fn = dlsym(lib, name);
  PetscCheck(*fn, PETSC_COMM_SELF, PETSC_ERR_LIB, "%s not found: %s", name, dlerror());
  PetscCheck(dladdr(*fn, &info) && strstr(info.dli_fname, "libpetsc_rs"), PETSC_COMM_SELF, PETSC_ERR_LIB, "%s resolves to %s, not libpetsc_rs", name, info.dli_fname);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static inline PetscErrorCode OpenRustLib(int argc, char **argv, void **lib)
{
  PetscFunctionBeginUser;
  PetscCheck(argc > 1 && argv[1][0] != '-', PETSC_COMM_SELF, PETSC_ERR_USER, "Usage: %s path/to/libpetsc_rs.so", argv[0]);
  *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  PetscCheck(*lib, PETSC_COMM_SELF, PETSC_ERR_LIB, "dlopen failed: %s", dlerror());
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Sizes 0 to 70, sizes near powers of 2, and large sizes; returns the number of sizes */
static inline PetscInt TestSizes(PetscInt sizes[], PetscInt maxn)
{
  const PetscInt big[] = {100, 127, 128, 129, 1000, 4097};
  PetscInt       nsizes = 0;

  for (PetscInt n = 0; n <= 70; n++) sizes[nsizes++] = n;
  for (size_t k = 0; k < PETSC_STATIC_ARRAY_LENGTH(big); k++) sizes[nsizes++] = big[k];
  sizes[nsizes++] = maxn;
  return nsizes;
}
