static char help[] = "Compares the Rust port of src/sys/utils/sorti.c with the C original, bit for bit.\n\
Usage: sorti path/to/libpetsc_rs.so\n\n";

#include "difftest.h"

#define MAXN 65536

/* Rust function pointers, named rs<Name> for the PETSc function Petsc<Name> */
#define RS(name) __typeof__(&Petsc##name) rs##name
#define RESOLVE(name) PetscCall(Resolve(lib, "Petsc" #name, (void **)&rs##name))

static void FillInt64(PetscInt64 v[], PetscInt n, int pattern, PetscInt *work)
{
  FillInt(work, n, pattern);
  for (PetscInt i = 0; i < n; i++) v[i] = pattern == 0 ? (PetscInt64)Next() : (PetscInt64)work[i];
}

static void FillMPIInt(PetscMPIInt v[], PetscInt n, int pattern, PetscInt *work)
{
  FillInt(work, n, pattern);
  for (PetscInt i = 0; i < n; i++) v[i] = (PetscMPIInt)work[i];
}

static void Bytes(void *v, size_t bytes)
{
  unsigned char *c = (unsigned char *)v;

  for (size_t i = 0; i < bytes; i++) c[i] = (unsigned char)Next();
}

int main(int argc, char **argv)
{
  RS(SortedInt);
  RS(SortedInt64);
  RS(SortedMPIInt);
  RS(SortInt);
  RS(SortInt64);
  RS(SortCount);
  RS(SortReverseInt);
  RS(SortMPIInt);
  RS(SortedRemoveDupsInt);
  RS(SortRemoveDupsInt);
  RS(SortRemoveDupsMPIInt);
  RS(SortedCheckDupsInt);
  RS(SortedCheckDupsCount);
  RS(CheckDupsInt);
  RS(FindInt);
  RS(FindCount);
  RS(FindMPIInt);
  RS(SortIntWithArray);
  RS(SortIntWithArrayPair);
  RS(SortIntWithMPIIntArray);
  RS(SortIntWithCountArray);
  RS(SortIntWithIntCountArrayPair);
  RS(SortMPIIntWithArray);
  RS(SortMPIIntWithIntArray);
  RS(SortIntWithScalarArray);
  RS(SortIntWithDataArray);
  RS(MergeIntArray);
  RS(MergeIntArrayPair);
  RS(MergeMPIIntArray);
  PetscInt     *xa, *xb, *ya, *yb, *za, *zb, *work, sizes[96], nsizes;
  PetscInt64   *la, *lb;
  PetscCount   *ca, *cb, *da, *db;
  PetscMPIInt  *ma, *mb, *na, *nb;
  PetscScalar  *sa, *sb;
  unsigned char ta[16], tb[16];
  void         *lib;

  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(OpenRustLib(argc, argv, &lib));
  RESOLVE(SortedInt);
  RESOLVE(SortedInt64);
  RESOLVE(SortedMPIInt);
  RESOLVE(SortInt);
  RESOLVE(SortInt64);
  RESOLVE(SortCount);
  RESOLVE(SortReverseInt);
  RESOLVE(SortMPIInt);
  RESOLVE(SortedRemoveDupsInt);
  RESOLVE(SortRemoveDupsInt);
  RESOLVE(SortRemoveDupsMPIInt);
  RESOLVE(SortedCheckDupsInt);
  RESOLVE(SortedCheckDupsCount);
  RESOLVE(CheckDupsInt);
  RESOLVE(FindInt);
  RESOLVE(FindCount);
  RESOLVE(FindMPIInt);
  RESOLVE(SortIntWithArray);
  RESOLVE(SortIntWithArrayPair);
  RESOLVE(SortIntWithMPIIntArray);
  RESOLVE(SortIntWithCountArray);
  RESOLVE(SortIntWithIntCountArrayPair);
  RESOLVE(SortMPIIntWithArray);
  RESOLVE(SortMPIIntWithIntArray);
  RESOLVE(SortIntWithScalarArray);
  RESOLVE(SortIntWithDataArray);
  RESOLVE(MergeIntArray);
  RESOLVE(MergeIntArrayPair);
  RESOLVE(MergeMPIIntArray);
  nsizes = TestSizes(sizes, MAXN);
  /* One spare entry for the sentinel that PetscMergeMPIIntArray() reads, and 2 * MAXN for merged arrays */
  PetscCall(PetscMalloc7(2 * MAXN + 1, &xa, 2 * MAXN + 1, &xb, 2 * MAXN, &ya, 2 * MAXN, &yb, 2 * MAXN, &za, 2 * MAXN, &zb, MAXN, &work));
  PetscCall(PetscMalloc6(MAXN, &la, MAXN, &lb, MAXN, &ca, MAXN, &cb, MAXN, &da, MAXN, &db));
  PetscCall(PetscMalloc6(MAXN + 1, &ma, MAXN + 1, &mb, 2 * MAXN, &na, 2 * MAXN, &nb, MAXN, &sa, MAXN, &sb));

  for (PetscInt s = 0; s < nsizes; s++) {
    PetscInt n = sizes[s], reps = n <= 129 ? 4 : 1;

    for (int p = 0; p < NPATTERN; p++) {
      for (PetscInt r = 0; r < reps && !SkipLarge(n, p); r++) {
        PetscErrorCode ec, er;
        PetscBool      fc, fr;
        PetscInt       nc, nr, lc, lr, half = n / 2;
        PetscCount     kc, kr;

        /* PetscSorted*() on unsorted and sorted input */
        FillInt(xa, n, p);
        FillInt64(la, n, p, work);
        FillMPIInt(ma, n, p, work);
        for (int sorted = 0; sorted < 2; sorted++) {
          ec = PetscSortedInt(n, xa, &fc);
          er = rsSortedInt(n, xa, &fr);
          Check((PetscBool)(ec == er && fc == fr), "PetscSortedInt", n, p, "flag");
          ec = PetscSortedInt64(n, la, &fc);
          er = rsSortedInt64(n, la, &fr);
          Check((PetscBool)(ec == er && fc == fr), "PetscSortedInt64", n, p, "flag");
          ec = PetscSortedMPIInt(n, ma, &fc);
          er = rsSortedMPIInt(n, ma, &fr);
          Check((PetscBool)(ec == er && fc == fr), "PetscSortedMPIInt", n, p, "flag");
          PetscCall(PetscSortInt(n, xa));
          PetscCall(PetscSortInt64(n, la));
          PetscCall(PetscSortMPIInt(n, ma));
        }

        /* Sorts of a single array */
        FillInt(xa, n, p);
        PetscCall(PetscArraycpy(xb, xa, n));
        ec = PetscSortInt(n, xa);
        er = rsSortInt(n, xb);
        Check((PetscBool)(ec == er && Same(xa, xb, n * sizeof(*xa))), "PetscSortInt", n, p, "values");
        FillInt(xa, n, p);
        PetscCall(PetscArraycpy(xb, xa, n));
        ec = PetscSortReverseInt(n, xa);
        er = rsSortReverseInt(n, xb);
        Check((PetscBool)(ec == er && Same(xa, xb, n * sizeof(*xa))), "PetscSortReverseInt", n, p, "values");
        FillInt64(la, n, p, work);
        PetscCall(PetscArraycpy(lb, la, n));
        ec = PetscSortInt64(n, la);
        er = rsSortInt64(n, lb);
        Check((PetscBool)(ec == er && Same(la, lb, n * sizeof(*la))), "PetscSortInt64", n, p, "values");
        FillInt64(ca, n, p, work);
        PetscCall(PetscArraycpy(cb, ca, n));
        ec = PetscSortCount(n, ca);
        er = rsSortCount(n, cb);
        Check((PetscBool)(ec == er && Same(ca, cb, n * sizeof(*ca))), "PetscSortCount", n, p, "values");
        FillMPIInt(ma, n, p, work);
        PetscCall(PetscArraycpy(mb, ma, n));
        ec = PetscSortMPIInt(n, ma);
        er = rsSortMPIInt(n, mb);
        Check((PetscBool)(ec == er && Same(ma, mb, n * sizeof(*ma))), "PetscSortMPIInt", n, p, "values");

        /* Duplicates */
        FillInt(xa, n, p);
        PetscCall(PetscArraycpy(xb, xa, n));
        nc = nr = n;
        ec = PetscSortRemoveDupsInt(&nc, xa);
        er = rsSortRemoveDupsInt(&nr, xb);
        Check((PetscBool)(ec == er && nc == nr && Same(xa, xb, n * sizeof(*xa))), "PetscSortRemoveDupsInt", n, p, "count or values");
        FillMPIInt(ma, n, p, work);
        PetscCall(PetscArraycpy(mb, ma, n));
        nc = nr = n;
        ec = PetscSortRemoveDupsMPIInt(&nc, ma);
        er = rsSortRemoveDupsMPIInt(&nr, mb);
        Check((PetscBool)(ec == er && nc == nr && Same(ma, mb, n * sizeof(*ma))), "PetscSortRemoveDupsMPIInt", n, p, "count or values");
        FillInt(xa, n, p);
        PetscCall(PetscSortInt(n, xa));
        PetscCall(PetscArraycpy(xb, xa, n));
        ec = PetscSortedCheckDupsInt(n, xa, &fc);
        er = rsSortedCheckDupsInt(n, xa, &fr);
        Check((PetscBool)(ec == er && fc == fr), "PetscSortedCheckDupsInt", n, p, "flag");
        ec = PetscCheckDupsInt(n, xa, &fc);
        er = rsCheckDupsInt(n, xa, &fr);
        Check((PetscBool)(ec == er && fc == fr), "PetscCheckDupsInt", n, p, "flag of sorted array");
        nc = nr = n;
        ec = PetscSortedRemoveDupsInt(&nc, xa);
        er = rsSortedRemoveDupsInt(&nr, xb);
        Check((PetscBool)(ec == er && nc == nr && Same(xa, xb, n * sizeof(*xa))), "PetscSortedRemoveDupsInt", n, p, "count or values");
        FillInt(xa, n, p);
        ec = PetscCheckDupsInt(n, xa, &fc);
        er = rsCheckDupsInt(n, xa, &fr);
        Check((PetscBool)(ec == er && fc == fr), "PetscCheckDupsInt", n, p, "flag");
        FillInt64(ca, n, p, work);
        PetscCall(PetscSortCount(n, ca));
        ec = PetscSortedCheckDupsCount(n, ca, &fc);
        er = rsSortedCheckDupsCount(n, ca, &fr);
        Check((PetscBool)(ec == er && fc == fr), "PetscSortedCheckDupsCount", n, p, "flag");

        /* Searches in sorted arrays, for entries, near misses, and values outside the range */
        FillInt(xa, n, p);
        PetscCall(PetscSortInt(n, xa));
        FillMPIInt(ma, n, p, work);
        PetscCall(PetscSortMPIInt(n, ma));
        FillInt64(ca, n, p, work);
        PetscCall(PetscSortCount(n, ca));
        for (PetscInt k = 0; k < PetscMin(n, 16) + 3; k++) {
          PetscInt d = (PetscInt)(Next() % 3) - 1, i = n ? (k * 7919) % n : 0;

          lc = lr = 12345;
          ec = PetscFindInt(k < n ? xa[i] + d : (k == n ? PETSC_INT_MIN : PETSC_INT_MAX), n, xa, &lc);
          er = rsFindInt(k < n ? xa[i] + d : (k == n ? PETSC_INT_MIN : PETSC_INT_MAX), n, xa, &lr);
          Check((PetscBool)(ec == er && lc == lr), "PetscFindInt", n, p, "location");
          lc = lr = 12345;
          ec = PetscFindMPIInt(k < n ? ma[i] + (PetscMPIInt)d : (k == n ? PETSC_MPI_INT_MIN : PETSC_MPI_INT_MAX), n, ma, &lc);
          er = rsFindMPIInt(k < n ? ma[i] + (PetscMPIInt)d : (k == n ? PETSC_MPI_INT_MIN : PETSC_MPI_INT_MAX), n, ma, &lr);
          Check((PetscBool)(ec == er && lc == lr), "PetscFindMPIInt", n, p, "location");
          kc = kr = 12345;
          ec = PetscFindCount(k < n ? ca[i] + d : (k == n ? PETSC_COUNT_MIN : PETSC_COUNT_MAX), n, ca, &kc);
          er = rsFindCount(k < n ? ca[i] + d : (k == n ? PETSC_COUNT_MIN : PETSC_COUNT_MAX), n, ca, &kr);
          Check((PetscBool)(ec == er && kc == kr), "PetscFindCount", n, p, "location");
        }

        /* Sorts with companion arrays, which start as 0, 1, ..., n - 1 to show their permutation */
#define SORT_WITH(name, X, Y, Z, fillx) \
  do { \
    fillx; \
    PetscCall(PetscArraycpy(X##b, X##a, n)); \
    for (PetscInt i = 0; i < n; i++) Y##a[i] = Y##b[i] = Z##a[i] = Z##b[i] = i; \
    ec = Petsc##name(n, X##a, Y##a SORT_Z_##name(Z##a)); \
    er = rs##name(n, X##b, Y##b SORT_Z_##name(Z##b)); \
    Check((PetscBool)(ec == er && Same(X##a, X##b, n * sizeof(*X##a)) && Same(Y##a, Y##b, n * sizeof(*Y##a)) && Same(Z##a, Z##b, n * sizeof(*Z##a))), "Petsc" #name, n, p, "values or companions"); \
  } while (0)
#define SORT_Z_SortIntWithArray(z)
#define SORT_Z_SortIntWithMPIIntArray(z)
#define SORT_Z_SortIntWithCountArray(z)
#define SORT_Z_SortMPIIntWithArray(z)
#define SORT_Z_SortMPIIntWithIntArray(z)
#define SORT_Z_SortIntWithScalarArray(z)
#define SORT_Z_SortIntWithArrayPair(z)          , z
#define SORT_Z_SortIntWithIntCountArrayPair(z)  , z
        SORT_WITH(SortIntWithArray, x, y, z, FillInt(xa, n, p));
        SORT_WITH(SortIntWithArrayPair, x, y, z, FillInt(xa, n, p));
        SORT_WITH(SortIntWithMPIIntArray, x, n, z, FillInt(xa, n, p));
        SORT_WITH(SortIntWithCountArray, x, c, z, FillInt(xa, n, p));
        SORT_WITH(SortIntWithIntCountArrayPair, x, y, d, FillInt(xa, n, p));
        SORT_WITH(SortMPIIntWithArray, m, n, z, FillMPIInt(ma, n, p, work));
        SORT_WITH(SortMPIIntWithIntArray, m, y, z, FillMPIInt(ma, n, p, work));
        SORT_WITH(SortIntWithScalarArray, x, s, z, FillInt(xa, n, p));

        /* Data rows of 12 bytes, and the workspace left after the sort */
        FillInt(xa, n, p);
        PetscCall(PetscArraycpy(xb, xa, n));
        Bytes(ya, 12 * (size_t)PetscMin(n, MAXN / 2));
        if (n <= MAXN / 2) {
          PetscCall(PetscMemcpy(yb, ya, 12 * (size_t)n));
          Bytes(ta, sizeof(ta));
          PetscCall(PetscArraycpy(tb, ta, sizeof(ta)));
          ec = PetscSortIntWithDataArray(n, xa, ya, 12, ta);
          er = rsSortIntWithDataArray(n, xb, yb, 12, tb);
          Check((PetscBool)(ec == er && Same(xa, xb, n * sizeof(*xa)) && Same(ya, yb, 12 * (size_t)n) && Same(ta, tb, sizeof(ta))), "PetscSortIntWithDataArray", n, p, "values, data, or workspace");
        }

        /* Merges of sorted arrays of sizes half and n - half, into given and allocated arrays */
        FillInt(xa, n, p);
        PetscCall(PetscSortInt(half, xa));
        PetscCall(PetscSortInt(n - half, xa + half));
        for (int alloc = 0; alloc < 2; alloc++) {
          PetscInt *lca = alloc ? NULL : ya, *lcb = alloc ? NULL : yb, *jca = alloc ? NULL : za, *jcb = alloc ? NULL : zb;

          ec = PetscMergeIntArray(half, xa, n - half, xa + half, &nc, &lca);
          er = rsMergeIntArray(half, xa, n - half, xa + half, &nr, &lcb);
          Check((PetscBool)(ec == er && nc == nr && Same(lca, lcb, nc * sizeof(*lca))), "PetscMergeIntArray", n, p, alloc ? "count or allocated values" : "count or values");
          if (alloc) PetscCall(PetscFree(lca));
          if (alloc) PetscCall(PetscFree(lcb));
          lca = alloc ? NULL : ya;
          lcb = alloc ? NULL : yb;
          FillInt(work, n, 0);
          ec = PetscMergeIntArrayPair(half, xa, work, n - half, xa + half, work + half, &nc, &lca, &jca);
          er = rsMergeIntArrayPair(half, xa, work, n - half, xa + half, work + half, &nr, &lcb, &jcb);
          Check((PetscBool)(ec == er && nc == nr && Same(lca, lcb, nc * sizeof(*lca)) && Same(jca, jcb, nc * sizeof(*jca))), "PetscMergeIntArrayPair", n, p, "count or values");
          if (alloc) PetscCall(PetscFree(lca));
          if (alloc) PetscCall(PetscFree(jca));
          if (alloc) PetscCall(PetscFree(lcb));
          if (alloc) PetscCall(PetscFree(jcb));
        }
        /* PetscMergeMPIIntArray() reads one entry past the end of an exhausted array: give it a sentinel */
        FillMPIInt(ma, half, p, work);
        FillMPIInt(mb, n - half, p, work);
        lc = n - half;
        PetscCall(PetscSortMPIInt(half, ma));
        PetscCall(PetscSortMPIInt(lc, mb));
        ma[half] = mb[lc] = PETSC_MPI_INT_MAX;
        for (int alloc = 0; alloc < 2; alloc++) {
          PetscMPIInt *mca = alloc ? NULL : na, *mcb = alloc ? NULL : nb;

          ec = PetscMergeMPIIntArray(half, ma, lc, mb, &nc, &mca);
          er = rsMergeMPIIntArray(half, ma, lc, mb, &nr, &mcb);
          Check((PetscBool)(ec == er && nc == nr && Same(mca, mcb, nc * sizeof(*mca))), "PetscMergeMPIIntArray", n, p, "count or values");
          if (alloc) PetscCall(PetscFree(mca));
          if (alloc) PetscCall(PetscFree(mcb));
        }
      }
    }
  }
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "sorti: %" PetscInt_FMT " cases, %" PetscInt_FMT " mismatches\n", ncases, nmismatch));
  PetscCall(PetscFree7(xa, xb, ya, yb, za, zb, work));
  PetscCall(PetscFree6(la, lb, ca, cb, da, db));
  PetscCall(PetscFree6(ma, mb, na, nb, sa, sb));
  PetscCall(PetscFinalize());
  return nmismatch ? 1 : 0;
}
