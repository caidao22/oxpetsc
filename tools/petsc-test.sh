#!/usr/bin/env bash
# Usage: petsc-test.sh rust_lib_dir testdir 'pattern[,pattern...]'
# Runs PETSc harness tests in testdir, with executables linked to libpetsc_rs ahead of libpetsc.
# Fails when a test fails. Needs PETSC_DIR and PETSC_ARCH in the environment.
set -euo pipefail
set -f
libdir=$1
testdir=$2
patterns=$3
# libpetsc_rs comes first, so its symbols also win for calls inside libpetsc.
link="-Wl,--no-as-needed -L$libdir -Wl,-rpath,$libdir -lpetsc_rs -Wl,--as-needed \$(PETSC_LIB)"
mkdir -p "$testdir"
log=$testdir/petsc-test.log
: > "$log"
# The harness uses only the first glob of a comma-separated search, so run one search per glob.
for s in ${patterns//,/ }; do
  make -C "$PETSC_DIR" -f gmakefile.test test PETSC_ARCH="$PETSC_ARCH" TESTDIR="$testdir" \
    "PETSC_TEST_LIB=$link" search="$s" 2>&1 | grep -vE '^ +(CC|CLINKER|FC|CXX) ' | tee -a "$log"
done
ok=$(grep -cE '^ *ok [^d]' "$log" || true)
skip=$(grep -cE '^ *ok .*# SKIP' "$log" || true)
failed=$(grep -cE '^ *not ok' "$log" || true)
echo "PETSc tests: $ok ok ($skip skipped), $failed failed; log in $log"
[ "$failed" -eq 0 ]
