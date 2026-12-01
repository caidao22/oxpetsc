static char help[] = "Compares the Rust port of src/sys/utils/sortd.c with the C original, bit for bit.\n\
Usage: sortd path/to/libpetsc_rs.so [-bench_n n]\n\n";

#include "difftest.h"
#include <petsctime.h>

typedef PetscErrorCode (*SortedRealFn)(PetscCount, const PetscReal[], PetscBool *);
typedef PetscErrorCode (*SortRealFn)(PetscCount, PetscReal[]);
typedef PetscErrorCode (*SortRealWithArrayIntFn)(PetscCount, PetscReal[], PetscInt[]);
typedef PetscErrorCode (*FindRealFn)(PetscReal, PetscCount, const PetscReal[], PetscReal, PetscInt *);
typedef PetscErrorCode (*SortRemoveDupsRealFn)(PetscInt *, PetscReal[]);
typedef PetscErrorCode (*SortSplitFn)(PetscInt, PetscInt, PetscScalar[], PetscInt[]);
typedef PetscErrorCode (*SortSplitRealFn)(PetscInt, PetscInt, PetscReal[], PetscInt[]);

#define MAXN 65536

int main(int argc, char **argv)
{
  SortedRealFn           rsSorted;
  SortRealFn             rsSort;
  SortRealWithArrayIntFn rsSortWithArrayInt;
  FindRealFn             rsFind;
  SortRemoveDupsRealFn   rsRemoveDups;
  SortSplitFn            rsSplit;
  SortSplitRealFn        rsSplitReal;
  PetscReal             *a, *b, *t;
  PetscInt              *ia, *ib, sizes[96], nsizes, bench_n = 1000000;
  PetscLogDouble         t0, t1, tc = PETSC_MAX_REAL, trs = PETSC_MAX_REAL;
  void                  *lib;
  const PetscReal        eps[] = {0.0, 1e-12, 1e-6, 0.3};

  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(OpenRustLib(argc, argv, &lib));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-bench_n", &bench_n, NULL));
  PetscCall(Resolve(lib, "PetscSortedReal", (void **)&rsSorted));
  PetscCall(Resolve(lib, "PetscSortReal", (void **)&rsSort));
  PetscCall(Resolve(lib, "PetscSortRealWithArrayInt", (void **)&rsSortWithArrayInt));
  PetscCall(Resolve(lib, "PetscFindReal", (void **)&rsFind));
  PetscCall(Resolve(lib, "PetscSortRemoveDupsReal", (void **)&rsRemoveDups));
  PetscCall(Resolve(lib, "PetscSortSplit", (void **)&rsSplit));
  PetscCall(Resolve(lib, "PetscSortSplitReal", (void **)&rsSplitReal));

  nsizes = TestSizes(sizes, MAXN);
  PetscCall(PetscMalloc5(PetscMax(MAXN, bench_n), &a, PetscMax(MAXN, bench_n), &b, MAXN, &t, PetscMax(MAXN, bench_n), &ia, PetscMax(MAXN, bench_n), &ib));

  for (PetscInt s = 0; s < nsizes; s++) {
    PetscInt n = sizes[s], reps = n <= 129 ? 4 : 1;

    for (int p = 0; p < NPATTERN; p++) {
      for (PetscInt r = 0; r < reps && !SkipLarge(n, p); r++) {
        PetscErrorCode ec, er;
        PetscBool      fc, fr;
        PetscInt       nc, nr, ncuts[7] = {-1, 0, 1, n / 2, n - 1, n, n ? (PetscInt)(Next() % (uint64_t)n) : 0};

        FillReal(a, n, p);
        ec = PetscSortedReal(n, a, &fc);
        er = rsSorted(n, a, &fr);
        Check((PetscBool)(ec == er && fc == fr), "PetscSortedReal", n, p, "flag");

        PetscCall(PetscArraycpy(b, a, n));
        ec = PetscSortReal(n, a);
        er = rsSort(n, b);
        Check((PetscBool)(ec == er && Same(a, b, n * sizeof(*a))), "PetscSortReal", n, p, "values");
        ec = PetscSortedReal(n, a, &fc);
        er = rsSorted(n, a, &fr);
        Check((PetscBool)(ec == er && fc == fr), "PetscSortedReal", n, p, "flag of sorted array");

        FillReal(a, n, p);
        PetscCall(PetscArraycpy(b, a, n));
        Iota(ia, n);
        Iota(ib, n);
        ec = PetscSortRealWithArrayInt(n, a, ia);
        er = rsSortWithArrayInt(n, b, ib);
        Check((PetscBool)(ec == er && Same(a, b, n * sizeof(*a)) && Same(ia, ib, n * sizeof(*ia))), "PetscSortRealWithArrayInt", n, p, "values or companion array");

        if (p != 6) {
          FillReal(t, n, p);
          PetscCall(PetscSortReal(n, t));
          for (PetscInt k = 0; k < PetscMin(n, 16) + 3; k++) {
            PetscReal key = k < n ? t[(k * 7919) % n] + (PetscReal)((PetscInt)(Next() % 3) - 1) * 1e-9 : (k == n ? -2 : k == n + 1 ? 2 : Uniform());

            for (size_t e = 0; e < PETSC_STATIC_ARRAY_LENGTH(eps); e++) {
              nc = nr = 12345;
              ec = PetscFindReal(key, n, t, eps[e], &nc);
              er = rsFind(key, n, t, eps[e], &nr);
              Check((PetscBool)(ec == er && nc == nr), "PetscFindReal", n, p, "location");
            }
          }
        }

        FillReal(a, n, p);
        PetscCall(PetscArraycpy(b, a, n));
        nc = nr = n;
        ec = PetscSortRemoveDupsReal(&nc, a);
        er = rsRemoveDups(&nr, b);
        Check((PetscBool)(ec == er && nc == nr && Same(a, b, n * sizeof(*a))), "PetscSortRemoveDupsReal", n, p, "count or values");

        /* Splits take quadratic time on arrays with many ties */
        for (size_t c = 0; n <= 4097 && c < PETSC_STATIC_ARRAY_LENGTH(ncuts); c++) {
          FillReal(a, n, p);
          PetscCall(PetscArraycpy(b, a, n));
          Iota(ia, n);
          Iota(ib, n);
          ec = PetscSortSplitReal(ncuts[c], n, a, ia);
          er = rsSplitReal(ncuts[c], n, b, ib);
          Check((PetscBool)(ec == er && Same(a, b, n * sizeof(*a)) && Same(ia, ib, n * sizeof(*ia))), "PetscSortSplitReal", n, p, "values or index");

          FillReal(a, n, p);
          PetscCall(PetscArraycpy(b, a, n));
          Iota(ia, n);
          Iota(ib, n);
          ec = PetscSortSplit(ncuts[c], n, a, ia);
          er = rsSplit(ncuts[c], n, b, ib);
          Check((PetscBool)(ec == er && Same(a, b, n * sizeof(*a)) && Same(ia, ib, n * sizeof(*ia))), "PetscSortSplit", n, p, "values or index");
        }
      }
    }
  }
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "sortd: %" PetscInt_FMT " cases, %" PetscInt_FMT " mismatches\n", ncases, nmismatch));

  for (int r = 0; r < 5; r++) {
    FillReal(a, bench_n, 0);
    PetscCall(PetscArraycpy(b, a, bench_n));
    PetscCall(PetscTime(&t0));
    PetscCall(PetscSortReal(bench_n, a));
    PetscCall(PetscTime(&t1));
    tc = PetscMin(tc, t1 - t0);
    PetscCall(PetscTime(&t0));
    PetscCall(rsSort(bench_n, b));
    PetscCall(PetscTime(&t1));
    trs = PetscMin(trs, t1 - t0);
  }
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "PetscSortReal n=%" PetscInt_FMT " best of 5: C %.4f s, Rust %.4f s\n", bench_n, tc, trs));
  PetscCall(PetscFree5(a, b, t, ia, ib));
  PetscCall(PetscFinalize());
  return nmismatch ? 1 : 0;
}
