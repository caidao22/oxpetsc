#!/usr/bin/env bash
# Runs ex2's GPU configurations in single precision (-scalar f32) and in mixed precision
# (-scalar f64 with the preconditioner in single) against oxpetsc's own double run on the GPU.
# C PETSc's architecture here is double, so it is no reference. A run passes when its iteration
# count is within max(3, 30%) of double's (twice that with LU or Cholesky blocks: single factors lose accuracy on the host too) and its error is below 20 times double's plus ATOL
# (single precision's floor). Needs the CUDA lib64 on LD_LIBRARY_PATH and MPICH's mpiexec.
# ONLY=text keeps the configurations containing it. With HYPRE_DIR set, BoomerAMG runs too (f32 only: -pc_precision does not apply), and that
# hypre must be built for GPUs and for mixed precision (-DHYPRE_ENABLE_MIXED_PRECISION=ON).
set -euo pipefail
ATOL=${ATOL:-1e-3}
root=$(cd "$(dirname "$0")/.." && pwd)
mpiexec=${MPIEXEC:-mpiexec}
features=oxpetsc/cuda
[[ -n ${HYPRE_DIR:-} ]] && features+=,oxpetsc/hypre
(cd "$root" && cargo build -q --release --example ksp-poisson --features "$features")
ox=$root/target/release/examples/ksp-poisson
configs=(
  "-pc_type jacobi" "-pc_type none" "-ksp_type cg -pc_type jacobi" "-ksp_type cg -pc_type none"
  "-pc_type bjacobi -sub_pc_type jacobi" "-ksp_gmres_restart 5 -pc_type none"
  "-ksp_type cg -pc_type jacobi -ksp_rtol 1e-6" "-pc_type jacobi -ksp_max_it 3"
  "-pc_type jacobi -ksp_initial_guess_nonzero" "-ksp_type fgmres -pc_type jacobi"
  "-ksp_type fgmres -ksp_gmres_restart 5 -pc_type jacobi" "" "-ksp_type fgmres -ksp_gmres_restart 5"
  "-pc_type bjacobi -sub_pc_type lu" "-ksp_type cg -pc_type bjacobi -sub_pc_type cholesky"
  "-pc_type asm" "-pc_type asm -pc_asm_overlap 2" "-pc_type asm -pc_asm_type basic"
  "-pc_type asm -pc_asm_type interpolate" "-pc_type asm -sub_pc_type lu -pc_asm_overlap 3"
)
if [[ -n ${HYPRE_DIR:-} ]]; then
  configs+=("-pc_type boomeramg" "-ksp_type cg -pc_type boomeramg" "-ksp_type fgmres -pc_type boomeramg"
    "-pc_type boomeramg -boomeramg_cycle w" "-pc_type boomeramg -boomeramg_coarsening pmis -boomeramg_aggressive_levels 1"
    "-ksp_type cg -pc_type boomeramg -boomeramg_smoother l1-jacobi")
fi
run() { "$mpiexec" -n "$1" "$ox" -m "$2" -n "$3" -device cuda "${@:4}" 2>&1 | sed -n 's/^Norm of error \(.*\) iterations \(.*\)$/\1 \2/p; s/^.*unsupported.*$/ERR ERR/p' | head -1; }
fail=0
printf '%-3s %-8s %-6s %-48s %5s %5s %-11s %-11s %s\n' np grid mode options its_d its_s err_d err_s result
for np in 1 2 4; do for grid in "8 7" "32 32" "100 50"; do
  read -r m n <<<"$grid"
  for cfg in "${configs[@]}"; do
    [[ -z ${ONLY:-} || $cfg == *$ONLY* ]] || continue
    read -r ed id < <(run "$np" "$m" "$n" $cfg -scalar f64)
    case $cfg in *bjacobi*|*asm*) mixed="-sub_pc_precision single";; *) mixed="-pc_precision single";; esac
    for mode in f32 mixed; do
      [[ $mode == mixed && $cfg == *boomeramg* ]] && continue
      if [[ $mode == f32 ]]; then extra="-scalar f32"; else extra="-scalar f64 $mixed"; fi
      read -r es is < <(run "$np" "$m" "$n" $cfg $extra || true)
      ok=$(awk -v a="$ed" -v b="$es" -v i="$id" -v j="$is" -v z="$ATOL" -v f="$cfg" 'BEGIN {
        d = i - j; if (d < 0) d = -d; t = i * 0.3; if (t < 3) t = 3; if (f ~ /lu|cholesky/) t = 2 * i;
        print (b != "ERR" && j != "" && d <= t && b <= 20 * a + z) ? "ok" : "MISMATCH" }')
      [[ $ok == ok ]] || fail=1
      printf '%-3s %-8s %-6s %-48s %5s %5s %-11s %-11s %s\n' "$np" "${m}x$n" "$mode" "${cfg:-(default)}" "$id" "$is" "$ed" "$es" "$ok"
    done
  done
done; done
exit $fail
