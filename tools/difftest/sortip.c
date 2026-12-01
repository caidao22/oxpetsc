static char help[] = "Compares the Rust port of src/sys/utils/sortip.c with the C original, bit for bit.\n\
Usage: sortip path/to/libpetsc_rs.so\n\n";

#include "difftest.h"

typedef PetscErrorCode (*SortIntWithPermutationFn)(PetscInt, const PetscInt[], PetscInt[]);
typedef PetscErrorCode (*SortRealWithPermutationFn)(PetscInt, const PetscReal[], PetscInt[]);
typedef PetscErrorCode (*SortStrWithPermutationFn)(PetscInt, const char *[], PetscInt[]);

#define MAXN 65536

/* Pattern p draws from the first p + 2 strings: NULL, the empty string, prefixes, and bytes above 127 */
static void FillStr(const char *v[], PetscInt n, int pattern)
{
  static const char *pool[] = {"a", NULL, "", "b", "ab", "ba", "aa", "abc", "\xff", "a\xff"};

  for (PetscInt i = 0; i < n; i++) v[i] = pool[Next() % (uint64_t)(pattern + 2)];
}

int main(int argc, char **argv)
{
  SortIntWithPermutationFn  rsInt;
  SortRealWithPermutationFn rsReal;
  SortStrWithPermutationFn  rsStr;
  PetscInt                 *vi, *ia, *ib, sizes[96], nsizes;
  PetscReal                *vr;
  const char              **vs;
  void                     *lib;

  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(OpenRustLib(argc, argv, &lib));
  PetscCall(Resolve(lib, "PetscSortIntWithPermutation", (void **)&rsInt));
  PetscCall(Resolve(lib, "PetscSortRealWithPermutation", (void **)&rsReal));
  PetscCall(Resolve(lib, "PetscSortStrWithPermutation", (void **)&rsStr));
  nsizes = TestSizes(sizes, MAXN);
  PetscCall(PetscMalloc5(MAXN, &vi, MAXN, &vr, MAXN, &vs, MAXN, &ia, MAXN, &ib));

  for (PetscInt s = 0; s < nsizes; s++) {
    PetscInt n = sizes[s], reps = n <= 129 ? 4 : 1;

    for (int p = 0; p < NPATTERN; p++) {
      for (PetscInt r = 0; r < reps && !SkipLarge(n, p); r++) {
        PetscErrorCode ec, er;

        FillInt(vi, n, p);
        Iota(ia, n);
        Iota(ib, n);
        ec = PetscSortIntWithPermutation(n, vi, ia);
        er = rsInt(n, vi, ib);
        Check((PetscBool)(ec == er && Same(ia, ib, n * sizeof(*ia))), "PetscSortIntWithPermutation", n, p, "permutation");

        FillReal(vr, n, p);
        Iota(ia, n);
        Iota(ib, n);
        ec = PetscSortRealWithPermutation(n, vr, ia);
        er = rsReal(n, vr, ib);
        Check((PetscBool)(ec == er && Same(ia, ib, n * sizeof(*ia))), "PetscSortRealWithPermutation", n, p, "permutation");

        FillStr(vs, n, p);
        Iota(ia, n);
        Iota(ib, n);
        ec = PetscSortStrWithPermutation(n, vs, ia);
        er = rsStr(n, vs, ib);
        Check((PetscBool)(ec == er && Same(ia, ib, n * sizeof(*ia))), "PetscSortStrWithPermutation", n, p, "permutation");
      }
    }
  }
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "sortip: %" PetscInt_FMT " cases, %" PetscInt_FMT " mismatches\n", ncases, nmismatch));
  PetscCall(PetscFree5(vi, vr, vs, ia, ib));
  PetscCall(PetscFinalize());
  return nmismatch ? 1 : 0;
}
