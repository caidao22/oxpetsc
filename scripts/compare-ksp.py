#!/usr/bin/env python3
"""Compares oxpetsc's linear examples with PETSc's src/ksp/ksp/tutorials over solver configurations.

Usage: compare-ksp.py ex29

Needs PETSC_DIR and PETSC_ARCH. Builds the C example in target/petsc-ref, outside PETSC_DIR.
Both runs print the KSP monitor and the converged reason. A configuration passes when the
reasons and iteration counts agree and each residual norm agrees to RTOL relative to itself plus
KSP_RTOL relative to the initial norm, which allows roundoff below the solver's tolerance.
A configuration "common | ox | c" gives options to both runs, to oxpetsc only, and to C only.
With -pc_type mg, C also gets the settings oxpetsc's multigrid defaults to: Galerkin coarse
operators and Jacobi inside Chebyshev (PCMG's defaults are rediscretization and SOR); options
for C only come after them. oxpetsc's Gauss-Seidel is PETSc's point SOR, which C uses only
without inodes (-mat_no_inode): with them, rows that share columns get block Gauss-Seidel.
With GPU=1, both run on the GPU (C with -dm_vec_type cuda -dm_mat_type aijcusparse, oxpetsc with
-device cuda); PETSC_ARCH must have CUDA. oxpetsc's Gauss-Seidel is multicolor there (C's SOR
stays sequential, on the host), so those configurations pass when both converge and oxpetsc takes
at most one more iteration. The oxpetsc example is then built in target/gpu, so that builds
without the feature leave it alone.
PROCS (for example "1 2") selects process counts.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import compare_util

RTOL = float(os.environ.get("RTOL", "1e-6"))
GPU = os.environ.get("GPU") == "1"
KSP_RTOL = 1e-10
MONITOR = "-ksp_monitor -ksp_converged_reason"
MG_C = "-pc_mg_galerkin pmat -mg_levels_pc_type jacobi"
MG = "-pc_type mg"
SOR_C = "-mg_levels_ksp_type richardson -mg_levels_pc_type sor -mat_no_inode"
# Each coarse grid assembles its own operator; C's options come after MG_C and override it.
RE = "-mg_coarse_operators rediscretize"
RE_C = "-pc_mg_galerkin none"
# Neumann conditions: oxpetsc borders the coarse LU with the null space, C shifts zero pivots (in
# its redundant solve on several processes). With -rho the matrix is not symmetric, the constants
# are not its left null space, and there is no solution, so -rho stays 1.
NEU = "-bc_type neumann"
NEU_C = ("-mg_coarse_pc_factor_shift_type nonzero -mg_coarse_redundant_pc_factor_shift_type nonzero"
         " -options_left no")
EX29 = [
    MG,
    f"{MG} -ksp_type cg",
    f"{MG} -ksp_type fgmres",
    f"{MG} | -mg_cycle w | -pc_mg_cycle_type w",
    f"{MG} | -mg_sweeps 1 | -mg_levels_ksp_max_it 1",
    f"{MG} | -mg_sweeps 3 | -mg_levels_ksp_max_it 3",
    f"{MG} | -mg_levels 3 | -pc_mg_levels 3",
    f"{MG} | -mg_cycles 2 | -pc_mg_multiplicative_cycles 2",
    f"{MG} | -mg_chebyshev_min 0.2 -mg_chebyshev_max 1.05 "
    "| -mg_levels_ksp_chebyshev_esteig 0,0.2,0,1.05",
    f"{MG} | -mg_estimate_steps 5 | -mg_levels_ksp_chebyshev_esteig_steps 5",
    f"{MG} -rho 100",
    f"{MG} -nu 0.01 -ksp_type cg",
    f"{MG} -ksp_rtol 1e-10",
    f"{MG} -ksp_type cg | -mg_cycle w -mg_sweeps 1 | -pc_mg_cycle_type w -mg_levels_ksp_max_it 1",
    f"{MG} | -mg_smoother gauss-seidel | {SOR_C}",
    f"{MG} -ksp_type cg | -mg_smoother gauss-seidel | {SOR_C}",
    f"{MG} | -mg_smoother gauss-seidel -mg_cycle w -mg_sweeps 3 "
    f"| {SOR_C} -pc_mg_cycle_type w -mg_levels_ksp_max_it 3",
    f"{MG} | {RE} | {RE_C}",
    f"{MG} -ksp_type cg -rho 100 | {RE} | {RE_C}",
    f"{MG} | {RE} -mg_smoother gauss-seidel -mg_cycle w | {RE_C} {SOR_C} -pc_mg_cycle_type w",
    f"{MG} {NEU} | | {NEU_C}",
    f"{MG} {NEU} -ksp_type cg | | {NEU_C}",
    f"{MG} {NEU} -ksp_type fgmres | | {NEU_C}",
    f"{MG} {NEU} -ksp_rtol 1e-10 | | {NEU_C}",
    f"{MG} {NEU} | -mg_cycle w -mg_levels 3 | {NEU_C} -pc_mg_cycle_type w -pc_mg_levels 3",
    f"{MG} {NEU} | -mg_smoother gauss-seidel | {NEU_C} {SOR_C}",
    f"{MG} {NEU} | {RE} | {NEU_C} {RE_C}",
    f"{MG} {NEU} -ksp_type cg | {RE} -mg_cycle w | {NEU_C} {RE_C} -pc_mg_cycle_type w",
]
# Each example: configurations, grids, processes.
EXAMPLES = {
    "ex29": (EX29, ["-da_refine 3", "-da_refine 6", "-da_grid_x 5 -da_grid_y 9 -da_refine 4"],
             [1, 2, 4]),
}


def parse(out):
    """The residual norms and the other lines."""
    norms, lines = [], []
    for line in out.splitlines():
        m = re.match(r"\s*\d+ KSP Residual norm (\S+)", line)
        if m:
            norms.append(float(m.group(1)))
        elif line.strip():
            lines.append(line.strip())
    return norms, lines


def main():
    example = sys.argv[1] if len(sys.argv) > 1 else "ex29"
    configs, grids, procs = EXAMPLES[example]
    if os.environ.get("PROCS"):
        procs = [int(p) for p in os.environ["PROCS"].split()]
    petsc_dir, arch = os.environ["PETSC_DIR"], os.environ["PETSC_ARCH"]
    root = Path(__file__).resolve().parent.parent
    out = root / "target" / "petsc-ref"
    out.mkdir(parents=True, exist_ok=True)
    prefix = Path(petsc_dir) / arch
    variables = (prefix / "lib/petsc/conf/petscvariables").read_text()
    cc = re.search(r"^CC = (.*)$", variables, re.M).group(1)
    mpiexec = os.environ.get("MPIEXEC") or re.search(r"^MPIEXEC = (.*)$", variables, re.M).group(1)
    subprocess.run(
        [cc, "-O1", f"-I{petsc_dir}/include", f"-I{prefix}/include",
         f"{petsc_dir}/src/ksp/ksp/tutorials/{example}.c", "-o", str(out / example),
         f"-L{prefix}/lib", f"-Wl,-rpath,{prefix}/lib", "-lpetsc", "-lm"],
        check=True)
    target = root / "target" / ("gpu" if GPU else "")
    features = ["--features", "oxpetsc/cuda"] if GPU else []
    subprocess.run(["cargo", "build", "-q", "--release", "--example", compare_util.RUST[example], "--target-dir",
                    str(target), *features], cwd=root, check=True)
    c_gpu, ox_gpu = ("-dm_vec_type cuda -dm_mat_type aijcusparse", "-device cuda") if GPU else ("", "")
    ox = target / "release" / "examples" / compare_util.RUST[example]

    def run(program, np, options):
        cmd = [mpiexec, "-n", str(np), str(program)] + options.split()
        return subprocess.run(cmd, check=True, capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, env=compare_util.mpi_env()).stdout

    def check(case):
        np, grid, cfg = case
        common, ox_only, c_only = (cfg.split("|") + ["", ""])[:3]
        if "-pc_type mg" in common:
            c_only = MG_C + " " + c_only
        options = f"{grid} {common} {MONITOR}"
        c_norms, c_lines = parse(run(out / example, np, f"{options} {c_only} {c_gpu}"))
        o_norms, o_lines = parse(run(ox, np, f"{options} {ox_only} {ox_gpu}"))
        ok = c_lines == o_lines and len(c_norms) == len(o_norms) and bool(c_norms)
        worst = 0.0
        if GPU and "gauss-seidel" in cfg:
            def converged(lines):
                return any("converged due to CONVERGED" in line for line in lines)
            ok = (converged(c_lines) and converged(o_lines) and bool(c_norms)
                  and len(o_norms) <= len(c_norms) + 1)
        elif ok:
            for a, b in zip(c_norms, o_norms):
                d = abs(a - b)
                worst = max(worst, d / max(abs(a), 1e-300))
                ok = ok and d <= RTOL * abs(a) + KSP_RTOL * c_norms[0]
        label = " ".join(cfg.replace("|", " ").split())
        text = (f"{np:<3} {grid:<36} {label:<56} {len(c_norms) - 1:>4} "
                f"{worst:>12.2e} {'ok' if ok else 'MISMATCH'}")
        if not ok and os.environ.get("VERBOSE"):
            text += "".join(f"\n    C:  {a}\n    ox: {b}"
                            for a, b in zip(c_lines, o_lines) if a != b)
        return ok, text

    print(example)
    print(f"{'np':<3} {'grid':<36} {'options':<56} {'its':>4} {'max rel diff':>12} result")
    cases = compare_util.select([(np, g, c) for np in procs for g in grids for c in configs],
                                lambda c: (c[2], (c[0], c[1])))
    failures = 0
    for ok, text in compare_util.run_all(cases, lambda c: c[0], check):
        failures += not ok
        print(text, flush=True)
    print(f"{failures} mismatches in {len(cases)} configurations")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
