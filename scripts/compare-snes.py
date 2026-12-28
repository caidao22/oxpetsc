#!/usr/bin/env python3
"""Compares oxpetsc's nonlinear examples with PETSc's src/snes/tutorials over solver configurations.

Usage: [GPU=1] compare-snes.py (ex19|ex14|ex78|ex12|ex17|ex62)

Needs PETSC_DIR and PETSC_ARCH. Builds the C example in target/petsc-ref, outside PETSC_DIR.
Both runs print the SNES monitor, the line search monitor, and the converged reasons. A
configuration passes when the converged reasons, the iteration counts, and the line search steps
agree, and each function norm agrees to RTOL relative to itself plus SNES_RTOL relative to the
initial norm. The second term allows roundoff-level differences below the solver's tolerance.
Discretization checks ("L_2 Error: ...") are compared like norms, with values below 1e-10 taken
as zero, as PETSc's VecFilter does.
A configuration "common | ox | c" gives options to both runs, to oxpetsc only, and to C only, for
example oxpetsc's exact Jacobian by AD against C's finite-difference Jacobian. A configuration
without "|" gives oxpetsc the example's default options, which choose the Jacobian C uses. Configurations
with such options also allow JAC_RTOL relative to the previous norm, since the truncation error of
the finite differences changes each Newton step by that much.
Multigrid on refined meshes allows JAC_RTOL too (see EX12_MG), and fewer iterations than C's
("fewer": linear iterations, or Newton steps with no more linear iterations in all): Chebyshev's
noise differs from C's, and we aim to be better, not the same. With
-pc_type mg, C also gets oxpetsc's multigrid defaults: Galerkin coarse operators and point-block
Jacobi inside Chebyshev. A configuration's C options come after these, so -pc_mg_galerkin none
overrides. On meshes, oxpetsc stops at the coarsest mesh (-mg_aggregate_coarse false), as C does.
With GPU=1, ex19 runs on the GPU (C with -dm_vec_type cuda -dm_mat_type aijcusparse, oxpetsc with
-device cuda) with preconditioners that run there; oxpetsc's residual and AD Jacobian run on the
device against C's finite differences, so every configuration allows JAC_RTOL. PETSC_ARCH must
have CUDA. The oxpetsc example is then built in target/gpu. FULL=1 runs every configuration
and JOBS caps the processes at once (compare_util.py).
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import compare_util

RTOL = float(os.environ.get("RTOL", "1e-5"))
SNES_RTOL = 1e-8
JAC_RTOL = 1e-4
MONITOR = "-snes_monitor -snes_linesearch_monitor -ksp_converged_reason -snes_converged_reason"
EX19 = [
    "",
    "-snes_linesearch_type basic",
    "-mat_fd_type ds",
    "-ksp_type fgmres",
    "-snes_ksp_ew",
    "-snes_ksp_ew -snes_ksp_ew_version 1",
    "-snes_ksp_ew -snes_ksp_ew_version 3",
    "-snes_ksp_ew -snes_ksp_ew_version 4",
    "-snes_ksp_ew -ksp_type fgmres -grashof 1e4 -lidvelocity 10",
    "-pc_type jacobi -ksp_gmres_restart 10",
    "-pc_type bjacobi -sub_pc_type jacobi",
    "-pc_type bjacobi -sub_pc_type lu",
    "-pc_type asm",
    "-pc_type asm -pc_asm_overlap 2 -sub_pc_type lu",
    "-grashof 1e4 -lidvelocity 10",
    "-grashof 1e4 -lidvelocity 10 -snes_linesearch_order 2",
    # The weak diagonals make -pc_matching auto permute ILU's rows (80 linear iterations against
    # C's 106); C has no matching.
    "-grashof 1e5 -lidvelocity 100 -snes_max_it 12 | -snes_jacobian fd -pc_matching none",
    "-snes_mf",
    "-snes_mf_operator",
    "-snes_mf_operator -mat_mffd_type ds -ksp_type fgmres",
    "| -snes_jacobian ad",
    "-ksp_type fgmres | -snes_jacobian ad",
    "-grashof 1e4 -lidvelocity 10 | -snes_jacobian ad",
    "| -snes_jacobian ad_product | -snes_mf",
    "-grashof 1e4 -lidvelocity 10 | -snes_jacobian ad_product | -snes_mf",
]
# Multigrid on grids that coarsen to the 4x4 or 5x9 grid; the Jacobians of the coarse levels are
# Galerkin products of the fine one.
EX19_MG = [
    "-pc_type mg",
    "-pc_type mg -ksp_type fgmres",
    "-pc_type mg -grashof 1e4 -lidvelocity 10",
    "-pc_type mg -snes_linesearch_type basic",
    "-pc_type mg | -snes_jacobian fd -mg_cycle w | -pc_mg_cycle_type w",
    "-pc_type mg | -snes_jacobian ad",
    # C's SOR on AIJ is pointwise.
    "-pc_type mg | -snes_jacobian fd -mg_smoother gauss-seidel -mg_point_blocks false "
    "| -mg_levels_ksp_type richardson -mg_levels_pc_type sor -mat_no_inode",
    # Coarse Jacobians of the same function on the coarse grids at the injected solution, by
    # finite differences as the fine one, or by AD here against finite differences in C.
    "-pc_type mg | -snes_jacobian fd -mg_coarse_operators rediscretize | -pc_mg_galerkin none",
    "-pc_type mg | -mg_coarse_operators rediscretize | -pc_mg_galerkin none",
    "-pc_type mg -grashof 1e4 -lidvelocity 10 "
    "| -snes_jacobian fd -mg_coarse_operators rediscretize | -pc_mg_galerkin none",
    "-pc_type mg -snes_mf_operator "
    "| -snes_jacobian fd -mg_coarse_operators rediscretize | -pc_mg_galerkin none",
]
MG_C = "-pc_mg_galerkin pmat -mg_levels_pc_type pbjacobi"
# On the GPU, oxpetsc's residual and AD Jacobian run on the device, with preconditioners that run
# there too. Plain -snes_mf is left out: its unpreconditioned GMRES takes 150 iterations on the
# 20x11 grid, and roundoff changes the count (C's host and GPU runs differ as well).
EX19_GPU = [
    "",
    "-snes_linesearch_type basic",
    "-pc_type asm",
    "-pc_type asm -pc_asm_overlap 2 -sub_pc_type lu",
    "-pc_type jacobi -ksp_gmres_restart 10",
    "-pc_type jacobi -snes_linesearch_type basic",
    "-pc_type jacobi -ksp_type fgmres",
    "-pc_type bjacobi -sub_pc_type jacobi",
    "-pc_type jacobi -grashof 1e4 -lidvelocity 10",
    "| -snes_jacobian ad_product | -snes_mf",
    "-grashof 1e4 -lidvelocity 10 | -snes_jacobian ad_product | -snes_mf",
]
EX19_GPU_MG = [
    "-pc_type mg",
    "-pc_type mg -ksp_type fgmres",
    "-pc_type mg -grashof 1e4 -lidvelocity 10",
    "-pc_type mg -snes_linesearch_type basic",
    "-pc_type mg | -mg_cycle w | -pc_mg_cycle_type w",
    "-pc_type mg | -mg_coarse_operators rediscretize | -pc_mg_galerkin none",
    "-pc_type mg -grashof 1e4 -lidvelocity 10 | -mg_coarse_operators rediscretize "
    "| -pc_mg_galerkin none",
]
EX14 = [
    "",
    "-snes_linesearch_type basic",
    "-ksp_type fgmres -pc_type jacobi",
    "-pc_type bjacobi -sub_pc_type jacobi",
    "-par 3",
    "-snes_mf",
    "-snes_mf_operator",
    "| -snes_jacobian fd | -fdcoloring",
    "-mat_fd_type ds | -snes_jacobian fd | -fdcoloring",
    "-pc_type none",
]
# The source is an eigenvector of the periodic Laplacian, so one Krylov step solves each system.
EX78 = [
    "-pc_type jacobi",
    "-pc_type none -ksp_type cg",
    "-snes_mf",
    "-pc_type none -ksp_type cg | -snes_jacobian ad_product | -snes_mf",
    "-pc_type jacobi | -snes_jacobian fd",
]
# ex12 on unstructured meshes. The degrees of freedom are numbered and partitioned differently
# from DMPlex's, so the solvers are ones whose iterations depend on neither. LU runs on one
# process. Long CG runs drift apart by roundoff, so they run on the coarse meshes only.
# "-run_type test" prints the discretization error and residuals at the exact solution, compared
# like function norms. C's 4-Laplacian ("nonlinear") has a singular Jacobian at the zero initial
# guess, so it runs in test mode only.
EX12_LU = [
    "-pc_type lu",
    "-pc_type lu -variable_coefficient analytic",
    "-pc_type lu -variable_coefficient ball",
]
EX12_TEST = [
    "-run_type test",
    "-run_type test -variable_coefficient analytic",
    "-run_type test -variable_coefficient nonlinear",
    "-run_type test -variable_coefficient ball",
]
EX12_COARSE = [
    "-ksp_type cg -pc_type jacobi",
    "-ksp_type cg -pc_type jacobi -variable_coefficient analytic",
    "-ksp_type cg -pc_type jacobi -variable_coefficient ball",
]
# Refined meshes, and multigrid on their levels with Galerkin coarse operators (C's
# -pc_mg_galerkin pmat). Chebyshev estimates eigenvalues from noise by global index, and DMPlex
# numbers differently, so multigrid norms may differ by JAC_RTOL relative to the previous norm.
# oxpetsc refines by -dm_refine and then keeps -dm_refine_hierarchy levels; C takes the second
# count only, so it refines first by -dm_refine_pre.
EX12_MG = [
    "-dm_refine 1 -ksp_type cg -pc_type jacobi",
    "-dm_refine_hierarchy 1 -pc_type mg",
    "-dm_refine_hierarchy 2 -pc_type mg",
    "-dm_refine_hierarchy 2 -pc_type mg -ksp_type cg -ksp_rtol 1e-8",
    "-dm_refine_hierarchy 1 -pc_type mg -variable_coefficient analytic | -dm_refine 1 "
    "| -dm_refine_pre 1",
    "-dm_refine_hierarchy 2 -pc_type mg | -mg_cycle w | -pc_mg_cycle_type w",
]
MESHES = Path(__file__).resolve().parent.parent / "oxpetsc-dm" / "meshes"


def ex12_meshes(names, prefix=""):
    return [f"-dm_plex_filename {MESHES}/{m}.msh -{prefix}petscspace_degree {k}"
            for m in names for k in [1, 2]]


# The fine meshes come from the .geo files: gmsh -2 square.geo -clscale 0.2 -format msh41 -bin -o
# square-fine.msh, and gmsh -3 cube.geo -clscale 0.4 ... -o cube-fine.msh; for quadrilaterals and
# hexahedra square-quad.geo with -clscale 0.175 and cube-hex.geo with -clscale 0.35.
COARSE_MESHES = ["square-4.1-ascii", "cube-4.1-ascii", "square-quad", "cube-hex"]
FINE_MESHES = ["square-fine", "cube-fine", "square-quad-fine", "cube-hex-fine"]
COARSE = ex12_meshes(COARSE_MESHES)
ALL = COARSE + ex12_meshes(FINE_MESHES)
# C's interpolation between refined cube P1 meshes fails on 4 processes (a new nonzero in
# DMPlexComputeInterpolatorNested), in ex12 and ex17.
EX12_MG_4 = [g for g in COARSE if not ("cube-4.1" in g and g.endswith("degree 1"))]
# On square-quad P2, CG with Jacobi takes 28 iterations in C's second solve on 2 processes and
# 29 on 1 and 4 (rounding from iteration 26), so that mesh runs on 1 and 4 only.
EX12_COARSE_2 = [g for g in COARSE if not ("square-quad" in g and g.endswith("degree 2"))]
EX12 = [(ALL, EX12_LU, [1]), (ALL, EX12_TEST, [1, 2, 4]), (COARSE, EX12_COARSE, [1, 4]),
        (EX12_COARSE_2, EX12_COARSE, [2]), (COARSE, EX12_MG, [1, 2]),
        (EX12_MG_4, EX12_MG, [4])]
# ex17 (elasticity) with the exact solution on the whole boundary; -dmsnes_check prints the
# discretization error, the residual, and the Taylor test at the exact solution before the solve.
EX17_SOLS = ["vlap_quad", "elas_quad", "vlap_trig", "elas_trig", "elas_uniform_strain", "mass_quad"]
EX17_LU = [f"-sol_type {s} -dmsnes_check -pc_type lu" for s in EX17_SOLS]
EX17_CG = [f"-sol_type {s} -dmsnes_check -ksp_type cg -pc_type jacobi" for s in EX17_SOLS + [
    "elas_quad -mu 0.5 -lambda 10", "elas_trig -mu 2 -lambda 0.1"]]
EX17_COARSE = ex12_meshes(COARSE_MESHES, "displacement_")
EX17_ALL = EX17_COARSE + ex12_meshes(FINE_MESHES, "displacement_")
# On quadrilaterals CG nearly exhausts the space, and C's own norms differ between 1, 2, and 4
# processes in 5 of these 16 configurations, so they run on the other coarse meshes.
EX17_CG_MESHES = ex12_meshes([m for m in COARSE_MESHES if m != "square-quad"], "displacement_")
# Multigrid solves to 1e-10 so that one Newton step converges: a second starts from the first's
# residual, which Chebyshev's noise changes, and may take one iteration more or less.
EX17_MG = [f"-sol_type {s} -dm_refine_hierarchy 2 -pc_type mg -ksp_rtol 1e-10{k}"
           for s in ["elas_quad", "elas_trig"] for k in ["", " -ksp_type cg"]]
EX17_MG_4 = [g for g in EX17_COARSE if not ("cube-4.1" in g and g.endswith("degree 1"))]
EX17 = [(EX17_ALL, EX17_LU, [1]), (EX17_CG_MESHES, EX17_CG, [1, 2, 4]),
        (EX17_COARSE, EX17_MG, [1, 2]), (EX17_MG_4, EX17_MG, [4])]
# ex62 (Stokes) with Taylor-Hood elements and ex62's field splits. The preconditioner matrix has
# the pressure mass matrix unless -petscds_jac_pre 0. Velocity LU runs on one process; on more,
# GMRES with Jacobi solves the velocity block.
EX62_MESHES = [f"-dm_plex_filename {MESHES}/{m}.msh -vel_petscspace_degree 2 "
               "-pres_petscspace_degree 1" for m in COARSE_MESHES]
EX62_FINE = [f"-dm_plex_filename {MESHES}/{m}.msh -vel_petscspace_degree 2 "
             "-pres_petscspace_degree 1" for m in ["square-fine", "square-quad-fine"]]
FS = "-ksp_type fgmres -ksp_gmres_restart 100 -ksp_error_if_not_converged -pc_type fieldsplit"
# Tolerances keep counts off roundoff: the trig solution leaves a pressure constant, so 3-D
# residuals stall near 4e-6 relative (6e-5 with -mu 0.1), and the additive, multiplicative,
# and SIMPLE solves (Jacobi on a zero block, inner Krylov solves) drift by roundoff after
# about 100 iterations, where a second Newton step would compare noise.
SCHUR = (f"{FS} -pc_use_amat -pc_fieldsplit_type schur "
         "-pc_fieldsplit_off_diag_use_amat -fieldsplit_pressure_ksp_rtol 1e-10 "
         "-fieldsplit_pressure_pc_type jacobi")
SIMPLE = (f"-petscds_jac_pre 0 {FS} -ksp_rtol 1e-8 -pc_fieldsplit_type schur "
          "-pc_fieldsplit_schur_factorization_type full -fieldsplit_pressure_ksp_rtol 1e-10 "
          "-fieldsplit_pressure_pc_type jacobi -fieldsplit_pressure_inner_ksp_type preonly "
          "-fieldsplit_pressure_inner_pc_type jacobi -fieldsplit_pressure_upper_ksp_type preonly "
          "-fieldsplit_pressure_upper_pc_type jacobi")


def ex62(velocity):
    return [
        f"-dmsnes_check -petscds_jac_pre 0 {FS} -snes_rtol 1e-3 -ksp_rtol 1e-4 "
        f"-pc_fieldsplit_type additive {velocity} -fieldsplit_pressure_pc_type jacobi",
        f"-petscds_jac_pre 0 {FS} -snes_rtol 1e-5 -ksp_rtol 1e-6 "
        f"-pc_fieldsplit_type multiplicative {velocity} -fieldsplit_pressure_pc_type jacobi",
        *[f"{SCHUR} -ksp_rtol 1e-9 -pc_fieldsplit_schur_factorization_type {t} {velocity}"
          for t in ["diag", "upper", "lower", "full"]],
        f"{SCHUR} -ksp_rtol 1e-9 -pc_fieldsplit_schur_factorization_type diag "
        f"-pc_fieldsplit_schur_scale 1 {velocity}",
        f"{SCHUR} -ksp_rtol 1e-9 -pc_fieldsplit_schur_precondition selfp {velocity}",
        f"{SCHUR} -ksp_rtol 1e-9 -pc_fieldsplit_schur_precondition self "
        f"-fieldsplit_pressure_pc_type none {velocity}",
        f"{SIMPLE} {velocity}",
        f"-sol trig -dmsnes_check {SCHUR} -snes_rtol 1e-4 -ksp_rtol 1e-5 "
        f"-pc_fieldsplit_schur_precondition a11 {velocity}",
        f"-sol trig -mu 0.1 {SCHUR} -snes_rtol 1e-3 -ksp_rtol 1e-4 {velocity}",
    ]


EX62_LU = ex62("-fieldsplit_velocity_pc_type lu")
EX62_KRYLOV = ex62("-fieldsplit_velocity_ksp_type gmres -fieldsplit_velocity_ksp_rtol 1e-12 "
                   "-fieldsplit_velocity_pc_type jacobi")
# Multigrid on the velocity of refined meshes (C's needs subDM hooks ex62 lacks): to 1e-12 it
# takes the outer iterations of C's GAMG.
TIGHT = "-fieldsplit_velocity_ksp_type gmres -fieldsplit_velocity_ksp_rtol 1e-12"
EX62_MG = [f"{c} | -dm_refine_hierarchy 1 -fieldsplit_velocity_pc_type mg | -dm_refine 1 "
           "-fieldsplit_velocity_pc_type gamg" for c in [ex62(TIGHT)[i] for i in [1, 2, 3, 7]]]
# Refined hexahedra in parallel take most of the time, so they run on one process.
EX62_MG_PAR = [m for m in EX62_MESHES if "cube-hex" not in m]
# Multiplicative with velocity LU leaves square-quad out: C's own count there changes (12 to 13)
# when GMRES to 1e-12 replaces LU, so LU's roundoff decides the norms.
EX62_QUAD = [m for m in EX62_MESHES if "square-quad." in m]
EX62 = [([m for m in EX62_MESHES + EX62_FINE if m not in EX62_QUAD], EX62_LU, [1]),
        (EX62_QUAD, [c for c in EX62_LU if "multiplicative" not in c], [1]),
        (EX62_MESHES, EX62_KRYLOV, [1, 2, 4]), (EX62_MESHES, EX62_MG, [1]),
        (EX62_MG_PAR, EX62_MG, [2, 4])]
# C's ex19 uses finite differences with coloring, and ex14, ex78, and ex12 an exact Jacobian like
# AD. Each example: configurations, grids, oxpetsc's default options, C's options, processes.
EXAMPLES = {
    "ex19": ([(["", "-da_refine 2", "-da_grid_x 20 -da_grid_y 11"], EX19, [1, 2, 4]),
              (["-da_refine 2", "-da_refine 3", "-da_grid_x 5 -da_grid_y 9 -da_refine 2"], EX19_MG,
               [1, 2, 4])], None, "-snes_jacobian fd", "", [1, 2, 4]),
    "ex19-gpu": ([(["", "-da_refine 2", "-da_grid_x 20 -da_grid_y 11"], EX19_GPU, [1, 2, 4]),
                  (["-da_refine 2", "-da_refine 3", "-da_grid_x 5 -da_grid_y 9 -da_refine 2"],
                   EX19_GPU_MG, [1, 2, 4])], None, "-snes_jacobian ad", "", [1, 2, 4]),
    "ex14": (EX14, ["", "-da_refine 1", "-da_grid_x 9 -da_grid_y 7 -da_grid_z 6"], "", "",
             [1, 2, 4]),
    "ex78": (EX78, ["-da_refine 3", "-n 7 -da_refine 2"], "", "", [1, 2, 4]),
    "ex12": (EX12, None, "", "-dm_plex_boundary_label marker -quiet", [1, 2, 4]),
    "ex17": (EX17, None, "", "-dm_plex_boundary_label marker", [1, 2, 4]),
    "ex62": (EX62, None, "", "-dm_plex_boundary_label marker", [1, 2, 4]),
}

NUMBER = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def parse(out):
    """The norms, the initial function norm (or the first norm), and every other line with its
    numbers masked, except iteration counts."""
    norms, lines, initial = [], [], None
    for line in out.splitlines():
        m = re.match(r"\s*\d+ SNES Function norm (\S+)", line)
        t = re.match(r"(Linear )?L_2 (Error|Residual): \[?([-+.\de, ]+)\]?$", line.strip())
        if m:
            norms.append(float(m.group(1)))
            initial = norms[-1] if initial is None else initial
        elif t:
            lines.append(line.split(":")[0])
            for value in map(float, t.group(3).split(",")):
                norms.append(value if value >= 1e-10 else 0.0)
        elif "Line search:" in line:
            lines.append(NUMBER.sub("#", line.strip()))
        elif line.strip():
            # GMRES reports CONVERGED_ATOL when a happy breakdown makes the residual estimate
            # exactly zero, which depends on roundoff when one step solves the system.
            line = line.strip().replace("CONVERGED_ATOL", "CONVERGED_RTOL")
            # SNES reports CONVERGED_FNORM_ABS only when a step leaves the residual exactly zero.
            line = line.replace("CONVERGED_FNORM_ABS", "CONVERGED_FNORM_RELATIVE")
            lines.append(re.sub(r"fnorm \S+", "fnorm #", line))
    return norms, initial if initial is not None else (norms[0] if norms else 0.0), lines


def fewer_iterations(c_lines, o_lines):
    """Whether oxpetsc converges the same way with no more iterations than C: fewer linear
    iterations per solve, or fewer Newton steps with no more linear iterations in all."""
    count = re.compile(r"(.*iterations )(\d+)$")
    if c_lines == o_lines or not (c_lines and o_lines):
        return False
    if len(c_lines) == len(o_lines):
        for a, b in zip(c_lines, o_lines):
            ma, mb = count.match(a), count.match(b)
            if a != b and not (ma and mb and ma[1] == mb[1] and int(mb[2]) <= int(ma[2])):
                return False
        return True
    ca, cb = count.match(c_lines[-1]), count.match(o_lines[-1])
    if not (ca and cb and ca[1] == cb[1] and int(cb[2]) < int(ca[2])):
        return False
    linear = lambda lines: sum(int(m[2]) for m in map(count.match, lines[:-1]) if m)
    known = lambda line: count.match(line) or line.startswith("Line search:")
    return all(map(known, c_lines + o_lines)) and linear(o_lines) <= linear(c_lines)


def main():
    example = sys.argv[1] if len(sys.argv) > 1 else "ex19"
    gpu = os.environ.get("GPU") == "1"
    if gpu and example != "ex19":
        sys.exit(f"{example} has no GPU configurations")
    configs, grids, ox_default, c_default, procs = EXAMPLES[example + ("-gpu" if gpu else "")]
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
         f"{petsc_dir}/src/snes/tutorials/{example}.c", "-o", str(out / example),
         f"-L{prefix}/lib", f"-Wl,-rpath,{prefix}/lib", "-lpetsc", "-lm"],
        check=True)
    target = root / "target" / ("gpu" if gpu else "")
    features = ["--features", "oxpetsc/cuda"] if gpu else []
    subprocess.run(["cargo", "build", "-q", "--release", "--example", compare_util.RUST[example], "--target-dir",
                    str(target), *features], cwd=root, check=True)
    ox = target / "release" / "examples" / compare_util.RUST[example]
    c_gpu, ox_gpu = ("-dm_vec_type cuda -dm_mat_type aijcusparse", "-device cuda") if gpu else ("", "")

    def run(program, np, options):
        cmd = [mpiexec, "-n", str(np), str(program)] + options.split()
        return subprocess.run(cmd, check=True, capture_output=True, text=True,
                              env=compare_util.mpi_env()).stdout

    def check(case):
        np, grid, cfg = case
        common, ox_only, c_only = (cfg.split("|") + ["", ""])[:3]
        if "|" not in cfg:
            ox_only = ox_default
        if "-pc_type mg" in common:
            c_only = MG_C + " " + c_only
            if gpu:
                # C's point-block Jacobi with aijcusparse takes point Jacobi's iterations
                # (and fails on 2 processes), so both use point Jacobi.
                c_only += " -mg_levels_pc_type jacobi"
                ox_only += " -mg_point_blocks false"
            if "plex" in grid:
                # C's PCMG does not continue below the coarsest mesh by aggregation.
                ox_only += " -mg_aggregate_coarse false"
        options = f"{grid} {common} {MONITOR}"
        c_norms, c_initial, c_lines = parse(run(out / example, np,
                                                f"{options} {c_only} {c_default} {c_gpu}"))
        o_norms, _, o_lines = parse(run(ox, np, f"{options} {ox_only} {ox_gpu}"))
        mg_mesh = "-pc_type mg" in common and "plex" in grid
        fewer = mg_mesh and fewer_iterations(c_lines, o_lines)
        its = len(c_norms) - 1
        if fewer and len(c_lines) != len(o_lines):
            # Fewer Newton steps: compare the initial norm and the errors after the steps.
            steps = lambda lines: int(lines[-1].split()[-1]) + 1
            c_norms = c_norms[:1] + c_norms[steps(c_lines):]
            o_norms = o_norms[:1] + o_norms[steps(o_lines):]
        ok = (c_lines == o_lines or fewer) and len(c_norms) == len(o_norms) and bool(c_norms)
        worst = 0.0
        if ok:
            previous = [0.0] + c_norms[:-1]
            for a, b, p in zip(c_norms, o_norms, previous):
                d = abs(a - b)
                worst = max(worst, d / max(abs(a), 1e-300))
                tol = RTOL * abs(a) + SNES_RTOL * c_initial
                loose = "|" in cfg or gpu or mg_mesh
                ok = ok and d <= tol + (JAC_RTOL * p if loose else 0.0)
        label = re.sub(r"-dm_plex_filename \S*/|-4\.1-ascii|\.msh", "", grid)
        label = re.sub(r"-vel_petscspace_degree 2 -pres_petscspace_degree 1", "TH", label)
        label = re.sub(r"-(displacement_)?petscspace_degree ", "P", label)
        text = (f"{np:<3} {label or '(default)':<28} {cfg or '(default)':<52} {its:>4} "
                f"{worst:>12.2e} {('fewer' if fewer else 'ok') if ok else 'MISMATCH'}")
        if not ok and os.environ.get("VERBOSE"):
            text += "".join(f"\n    C:  {a}\n    ox: {b}"
                            for a, b in zip(c_lines, o_lines) if a != b)
        return ok, text

    print(example)
    print(f"{'np':<3} {'grid':<28} {'options':<52} {'its':>4} {'max rel diff':>12} result")
    # Configurations are a list, or blocks of (grids, configurations, processes).
    blocks = configs if isinstance(configs[0], tuple) else [(grids, configs, procs)]
    cases = [(np, g, c) for np in procs for gs, cs, ps in blocks if np in ps
             for g in gs for c in cs]
    cases = compare_util.select(cases, lambda c: (c[2], (c[0], c[1])))
    failures = 0
    for ok, text in compare_util.run_all(cases, lambda c: c[0], check):
        failures += not ok
        print(text, flush=True)
    print(f"{failures} mismatches in {len(cases)} configurations")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
