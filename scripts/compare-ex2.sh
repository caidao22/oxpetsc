#!/usr/bin/env bash
# Compares oxpetsc's ex2 with PETSc's src/ksp/ksp/tutorials/ex2.c over solver configurations.
# Needs PETSC_DIR and PETSC_ARCH. Builds the C example in target/petsc-ref, outside PETSC_DIR.
# A configuration passes when the iteration counts agree and the error norms agree to RTOL, or
# both are below ATOL, where only rounding is left (exact solves with LU or Cholesky reach 2e-12).
# With GPU=1, both run on the GPU (C with -vec_type cuda -mat_type aijcusparse, oxpetsc with
# -device cuda) over the configurations whose preconditioners run there; PETSC_ARCH must have CUDA.
# With HYPRE=1, both use hypre's BoomerAMG; PETSC_ARCH must have hypre, which oxpetsc links from
# HYPRE_DIR (default $PETSC_DIR/$PETSC_ARCH). A configuration "ox|C" gives oxpetsc's options and
# PCHYPRE's equivalent; PCHYPRE's differ from hypre's defaults, which oxpetsc keeps, so C gets
# hypre's defaults spelled out. With both, BoomerAMG runs on the GPU with hypre's GPU defaults
# (PMIS, l1 Jacobi) on both sides, over the settings hypre supports there; oxpetsc builds in
# target/hypre.
set -euo pipefail
: "${PETSC_DIR:?set PETSC_DIR}" "${PETSC_ARCH:?set PETSC_ARCH}"
RTOL=${RTOL:-1e-3}
ATOL=${ATOL:-1e-11}
GPU=${GPU:-0}
HYPRE=${HYPRE:-0}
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
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ $GPU != 1 ]]; then
  # MPICH's CUDA support and UCX's CUDA and InfiniBand modules cost 0.3 s per launch.
  export MPIR_CVAR_ENABLE_GPU=${MPIR_CVAR_ENABLE_GPU:-0} UCX_MODULES=${UCX_MODULES:-^cuda,ib,rdmacm}
fi
if [[ $GPU == 1 ]]; then
  c_opts=(-vec_type cuda -mat_type aijcusparse)
  ox_opts=(-device cuda)
  features=(--features oxpetsc/cuda)
fi
target=$root/target
if [[ $HYPRE == 1 ]]; then
  export HYPRE_DIR=${HYPRE_DIR:-$prefix}
  export LD_LIBRARY_PATH=$HYPRE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  features=(--features oxpetsc/hypre)
  [[ $GPU == 1 ]] && features=(--features oxpetsc/hypre,oxpetsc/cuda)
  target=$root/target/hypre
fi
(cd "$root" && CARGO_TARGET_DIR=$target cargo build -q --release --example ksp-poisson "${features[@]}")
ox=$target/release/examples/ksp-poisson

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
  "-ksp_type bcgs"
  # BiCGStab with point or no preconditioning amplifies last-place differences: residual
  # histories agree to 12 digits at iteration 20 and to 3 by iteration 60, so these stop at 20.
  "-ksp_type bcgs -pc_type jacobi -ksp_max_it 20"
  "-ksp_type bcgs -pc_type none -ksp_initial_guess_nonzero -ksp_max_it 20"
  "-ksp_type bcgs -pc_type bjacobi -sub_pc_type lu"
  "-ksp_type minres -pc_type jacobi"
  "-ksp_type minres -pc_type none -ksp_initial_guess_nonzero"
  "-ksp_type minres -pc_type bjacobi -sub_pc_type cholesky"
  "-ksp_type richardson -pc_type jacobi -ksp_richardson_scale 0.8"
  "-ksp_type richardson -pc_type bjacobi -sub_pc_type ilu -ksp_richardson_scale 0.9"
  "-ksp_type richardson -pc_type jacobi -ksp_initial_guess_nonzero"
  "-ksp_type cg -pc_type sor"
  "-ksp_type cg -pc_type sor -pc_sor_its 3"
  "-ksp_type gmres -pc_type sor -ksp_initial_guess_nonzero"
  "-ksp_type bcgs -pc_type sor -ksp_max_it 20"
  "-pc_type bjacobi -sub_pc_type lu"
  "-ksp_type cg -pc_type bjacobi -sub_pc_type cholesky"
  "-ksp_type cg -pc_type bjacobi -sub_pc_type icc"
  "-ksp_type cg -pc_type asm -sub_pc_type icc"
  "-pc_type asm"
  "-pc_type asm -pc_asm_overlap 2"
  "-pc_type asm -pc_asm_type basic"
  "-pc_type asm -pc_asm_type interpolate"
  "-pc_type asm -pc_asm_type none"
  "-ksp_type cg -pc_type asm -pc_asm_type basic -sub_pc_type cholesky"
  "-pc_type asm -sub_pc_type lu -pc_asm_overlap 3"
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
    "-ksp_type bcgs -pc_type jacobi -ksp_max_it 20"
    "-ksp_type minres -pc_type jacobi"
    "-ksp_type minres -pc_type none -ksp_initial_guess_nonzero"
    "-ksp_type richardson -pc_type jacobi -ksp_richardson_scale 0.8"
    ""
    "-ksp_type fgmres -ksp_gmres_restart 5"
    "-pc_type bjacobi -sub_pc_type lu"
    "-ksp_type cg -pc_type bjacobi -sub_pc_type cholesky"
    "-ksp_type cg -pc_type bjacobi -sub_pc_type icc"
    "-ksp_type cg -pc_type asm -sub_pc_type icc"
    "-pc_type asm"
    "-pc_type asm -pc_asm_overlap 2"
    "-pc_type asm -pc_asm_type basic"
    "-pc_type asm -pc_asm_type interpolate"
    "-pc_type asm -sub_pc_type lu -pc_asm_overlap 3"
  )
fi
if [[ $HYPRE == 1 ]]; then
  p=-pc_hypre_boomeramg
  # hypre's defaults in PCHYPRE's options: coarsening and interpolation (cc), smoothers (cs).
  cc="-pc_type hypre ${p}_coarsen_type HMIS ${p}_interp_type ext+i ${p}_P_max 4 ${p}_min_coarse_size 0"
  cs="${p}_relax_type_down l1-Gauss-Seidel ${p}_relax_type_up backward-l1-Gauss-Seidel"
  h="$cc $cs ${p}_no_CF"
  a=-boomeramg
  configs=(
    "-pc_type boomeramg|$h"
    "-ksp_type cg -pc_type boomeramg|-ksp_type cg $h"
    "-pc_type boomeramg ${a}_cycle w|$h ${p}_cycle_type W"
    "-pc_type boomeramg ${a}_coarsening falgout ${a}_interpolation classical ${a}_interp_max_entries 0 ${a}_smoother hybrid-ssor ${a}_cf_relaxation|-pc_type hypre ${p}_min_coarse_size 0"
    "-pc_type boomeramg ${a}_coarsening pmis ${a}_aggressive_levels 1|$h ${p}_coarsen_type PMIS ${p}_agg_nl 1"
    "-pc_type boomeramg ${a}_coarsening cljp ${a}_interpolation standard|$h ${p}_coarsen_type CLJP ${p}_interp_type standard"
    "-ksp_type cg -pc_type boomeramg ${a}_smoother l1-jacobi|-ksp_type cg $cc ${p}_no_CF ${p}_relax_type_all l1scaled-Jacobi"
    "-pc_type boomeramg ${a}_smoother jacobi ${a}_smoother_weight 0.8|$cc ${p}_no_CF ${p}_relax_type_all Jacobi ${p}_relax_weight_all 0.8"
    "-pc_type boomeramg ${a}_cycles 2 ${a}_sweeps 2|$h ${p}_max_iter 2 ${p}_grid_sweeps_down 2 ${p}_grid_sweeps_up 2"
    "-pc_type boomeramg ${a}_strong_threshold 0.5 ${a}_cf_relaxation|$cc $cs ${p}_strong_threshold 0.5"
    "-ksp_type fgmres -pc_type boomeramg ${a}_smoother hybrid-gs|-ksp_type fgmres $cc ${p}_no_CF ${p}_relax_type_down SOR/Jacobi ${p}_relax_type_up backward-SOR/Jacobi"
    "-pc_type boomeramg ${a}_post_smoother l1-gs|$cc ${p}_no_CF ${p}_relax_type_all l1-Gauss-Seidel"
    "-pc_type boomeramg ${a}_max_levels 2 ${a}_coarse_solver hybrid-ssor|$h ${p}_max_levels 2 ${p}_relax_type_coarse symmetric-SOR/Jacobi"
    "-pc_type boomeramg ${a}_interp_trunc 0.3 ${a}_coarse_size 20|$h ${p}_truncfactor 0.3 ${p}_max_coarse_size 20"
  )
  if [[ $GPU == 1 ]]; then
    # PCHYPRE's GPU defaults are hypre's but for the interpolation's entries.
    g="-pc_type hypre ${p}_P_max 4 ${p}_min_coarse_size 0"
    configs=(
      "-pc_type boomeramg|$g"
      "-ksp_type cg -pc_type boomeramg|-ksp_type cg $g"
      "-pc_type boomeramg ${a}_cycle w|$g ${p}_cycle_type W"
      "-pc_type boomeramg ${a}_aggressive_levels 1|$g ${p}_agg_nl 1"
      "-pc_type boomeramg ${a}_cycles 2 ${a}_sweeps 2|$g ${p}_max_iter 2 ${p}_grid_sweeps_down 2 ${p}_grid_sweeps_up 2"
      "-pc_type boomeramg ${a}_strong_threshold 0.5|$g ${p}_strong_threshold 0.5"
      "-pc_type boomeramg ${a}_interp_trunc 0.3 ${a}_coarse_size 20|$g ${p}_truncfactor 0.3 ${p}_max_coarse_size 20"
      "-pc_type boomeramg ${a}_interpolation ext+i-mm|$g ${p}_interp_type ext+i-mm"
      "-pc_type boomeramg ${a}_interpolation direct|$g ${p}_interp_type direct"
      "-ksp_type cg -pc_type boomeramg ${a}_smoother chebyshev|-ksp_type cg $g ${p}_relax_type_all Chebyshev"
      "-pc_type boomeramg ${a}_smoother hybrid-gs|$g ${p}_relax_type_down SOR/Jacobi ${p}_relax_type_up backward-SOR/Jacobi"
      "-pc_type boomeramg ${a}_coarsening hmis|$g ${p}_coarsen_type HMIS"
    )
  fi
fi
grids=("8 7" "32 32" "100 50")
procs=(1 2 4)
fail=0
printf '%-3s %-8s %-40s %6s %6s %-12s %-12s %s\n' np grid options its_c its_ox err_c err_ox result
for np in "${procs[@]}"; do
  for grid in "${grids[@]}"; do
    read -r m n <<<"$grid"
    for both in "${configs[@]}"; do
      cfg=${both%%|*}
      ccfg=${both#*|}
      # shellcheck disable=SC2086
      c=$("$mpiexec" -n "$np" "$out/ex2" -m "$m" -n "$n" $ccfg "${c_opts[@]}")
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
