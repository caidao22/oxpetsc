#!/usr/bin/env bash
# Compares oxpetsc's ex2 with PETSc's src/ksp/ksp/tutorials/ex2.c over solver configurations.
# Needs PETSC_DIR and PETSC_ARCH. Builds the C example in target/petsc-ref, outside PETSC_DIR.
# A configuration passes when the iteration counts agree and the error norms agree to RTOL, or
# both are below ATOL, where only rounding is left (exact solves with LU or Cholesky reach 2e-12).
# With GPU=1, both run on the GPU (C with -vec_type cuda -mat_type aijcusparse, oxpetsc with
# -device cuda) over the configurations whose preconditioners run there; PETSC_ARCH must have CUDA.
set -euo pipefail
: "${PETSC_DIR:?set PETSC_DIR}" "${PETSC_ARCH:?set PETSC_ARCH}"
RTOL=${RTOL:-1e-3}
ATOL=${ATOL:-1e-11}
GPU=${GPU:-0}
root=$(cd "$(dirname "$0")/.." && pwd)
out=$root/target/petsc-ref
mkdir -p "$out"
prefix=$PETSC_DIR/$PETSC_ARCH
vars=$prefix/lib/petsc/conf/petscvariables
cc=$(sed -n 's/^CC = //p' "$vars")
mpiexec=${MPIEXEC:-$(sed -n 's/^MPIEXEC = //p' "$vars")}
"$cc" -O1 -I"$PETSC_DIR/include" -I"$prefix/include" "$PETSC_DIR/src/ksp/ksp/tutorials/ex2.c" \
  -o "$out/ex2" -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" -lpetsc -lm
c_opts=()
ox_opts=()
features=()
if [[ $GPU == 1 ]]; then
  c_opts=(-vec_type cuda -mat_type aijcusparse)
  ox_opts=(-device cuda)
  features=(--features oxpetsc/cuda)
fi
(cd "$root" && cargo build -q --example ex2 "${features[@]}")
ox=$root/target/debug/examples/ex2

configs=(
  ""
  "-ksp_type cg"
  "-pc_type jacobi"
  "-pc_type none"
  "-ksp_type cg -pc_type jacobi"
  "-ksp_type cg -pc_type none"
  "-pc_type bjacobi -sub_pc_type jacobi"
  "-ksp_gmres_restart 5"
  "-ksp_gmres_restart 5 -pc_type none"
  "-ksp_rtol 1e-10"
  "-ksp_type cg -ksp_rtol 1e-10"
  "-ksp_max_it 3"
  "-ksp_initial_guess_nonzero"
  "-ksp_type fgmres"
  "-ksp_type fgmres -ksp_gmres_restart 5 -pc_type jacobi"
  "-ksp_type fgmres -ksp_initial_guess_nonzero"
  "-pc_type bjacobi -sub_pc_type lu"
  "-ksp_type cg -pc_type bjacobi -sub_pc_type cholesky"
)
if [[ $GPU == 1 ]]; then
  configs=(
    "-pc_type jacobi"
    "-pc_type none"
    "-ksp_type cg -pc_type jacobi"
    "-ksp_type cg -pc_type none"
    "-pc_type bjacobi -sub_pc_type jacobi"
    "-ksp_gmres_restart 5 -pc_type none"
    "-ksp_type cg -pc_type jacobi -ksp_rtol 1e-10"
    "-pc_type jacobi -ksp_max_it 3"
    "-pc_type jacobi -ksp_initial_guess_nonzero"
    "-ksp_type fgmres -pc_type jacobi"
    "-ksp_type fgmres -ksp_gmres_restart 5 -pc_type jacobi"
    "-ksp_type fgmres -pc_type none -ksp_initial_guess_nonzero"
  )
fi
grids=("8 7" "32 32" "100 50")
procs=(1 2 4)
fail=0
printf '%-3s %-8s %-40s %6s %6s %-12s %-12s %s\n' np grid options its_c its_ox err_c err_ox result
for np in "${procs[@]}"; do
  for grid in "${grids[@]}"; do
    read -r m n <<<"$grid"
    for cfg in "${configs[@]}"; do
      # shellcheck disable=SC2086
      c=$("$mpiexec" -n "$np" "$out/ex2" -m "$m" -n "$n" $cfg "${c_opts[@]}")
      # shellcheck disable=SC2086
      o=$("$mpiexec" -n "$np" "$ox" -m "$m" -n "$n" $cfg "${ox_opts[@]}")
      read -r ec ic < <(sed -n 's/^Norm of error \(.*\) iterations \(.*\)$/\1 \2/p' <<<"$c")
      read -r eo io < <(sed -n 's/^Norm of error \(.*\) iterations \(.*\)$/\1 \2/p' <<<"$o")
      ok=$(awk -v a="$ec" -v b="$eo" -v t="$RTOL" -v z="$ATOL" -v i="$ic" -v j="$io" \
        'BEGIN { d = a - b; if (d < 0) d = -d; s = (a < 0 ? -a : a); print (i == j && (d <= t * s + 1e-300 || (a < z && b < z))) ? "ok" : "MISMATCH" }')
      [[ $ok == ok ]] || fail=1
      printf '%-3s %-8s %-40s %6s %6s %-12s %-12s %s\n' "$np" "${m}x$n" "${cfg:-(default)}" "$ic" "$io" "$ec" "$eo" "$ok"
    done
  done
done
exit $fail
