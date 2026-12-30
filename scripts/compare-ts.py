#!/usr/bin/env python3
"""Compares oxpetsc's time integration examples and their adjoints with PETSc's src/ts/tutorials.

Usage: compare-ts.py (ex20adj|ex5adj|ex9adj|ex45|ex11)

Needs PETSC_DIR and PETSC_ARCH. Builds the C example in target/petsc-ref, outside PETSC_DIR.
Both runs print the forward steps (-ts_monitor) and the gradients. A configuration passes when
the steps agree, every other line agrees with its numbers masked, and each number agrees to RTOL
relative to itself or ATOL relative to the largest number of its block. A configuration
"common | ox | c" gives options to both runs, to oxpetsc only, and to C only, for example a
checkpoint schedule that the C build lacks: every schedule must give the gradients of storing
every step.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import compare_util

RTOL = float(os.environ.get("RTOL", "1e-5"))
ATOL = 1e-8
CN15 = "-ts_type cn -mu 100000 -ts_max_steps 15"
EX20ADJ = [
    "",
    "-ts_type cn -mu 100000",
    "-ts_type cn -ts_max_steps 100",
    "-ts_type beuler -mu 100000 -ts_max_steps 15",
    f"{CN15} -ts_trajectory_solution_only",
    f"{CN15} -ts_trajectory_solution_only 0",
    f"{CN15} | -ts_trajectory_max_cps_ram 5 -ts_trajectory_solution_only",
    f"{CN15} | -ts_trajectory_max_cps_ram 5 -ts_trajectory_solution_only 0",
    f"{CN15} | -ts_trajectory_max_cps_ram 3",
    f"{CN15} | -ts_trajectory_memory_type cams -ts_trajectory_max_units_ram 5 "
    "-ts_trajectory_solution_only",
    f"{CN15} | -ts_trajectory_memory_type cams -ts_trajectory_max_units_ram 5 "
    "-ts_trajectory_solution_only 0",
    "-ts_type cn | -snes_jacobian fd",
    "-implicitform 0",
    "-implicitform 0 -ts_rk_type 5dp",
    "-implicitform 0 -ts_rk_type 5f -ts_trajectory_solution_only",
    "-implicitform 0 -ts_rk_type 4 -mu 10 -ts_max_steps 100",
    "-implicitform 0 -ts_rk_type 2a -ts_adapt_type none -mu 10 -ts_max_steps 100",
    "-imexform -ts_max_steps 15",
    "-imexform",
    "-imexform -ts_arkimex_type 2e",
    "-imexform -ts_arkimex_type l2",
    "-imexform -ts_arkimex_type ars122",
    "-imexform -ts_arkimex_type a2",
    "-imexform -ts_arkimex_type 2c",
    "-imexform -ts_arkimex_type 2d",
    "-imexform -ts_arkimex_type prssp2",
    "-imexform -ts_arkimex_type 1bee",
    "-imexform -ts_adapt_type none -ts_max_steps 30",
    "-imexform -ts_trajectory_solution_only",
]
G20 = "-da_grid_x 20 -da_grid_y 20"
MG_C = "-pc_mg_galerkin pmat -mg_levels_pc_type pbjacobi"
EX5ADJ = [
    f"-ts_max_steps 10 {G20}",
    f"-ts_max_steps 10 -ts_time_step 10 {G20}",
    f"-ts_max_steps 10 -implicitform 0 -ts_rk_type 4 {G20}",
    f"-ts_max_steps 10 -implicitform 0 {G20}",
    f"-ts_max_steps 10 -ts_type beuler {G20}",
    # C's DIRK adjoint fails (ADJOINT_DIVERGED_LINEAR_SOLVE), so only the adaptive steps.
    f"-forwardonly -ts_max_steps 15 -ts_type dirk {G20}",
    f"-forwardonly -ts_max_steps 15 -ts_type dirk -ts_dirk_type s212 {G20}",
    f"-forwardonly -ts_max_steps 15 -ts_type dirk -ts_dirk_type es324sal {G20}",
    # C's BDF has no adjoint: the adaptive steps.
    f"-forwardonly -ts_max_steps 15 -ts_type bdf {G20}",
    f"-forwardonly -ts_max_steps 15 -ts_type bdf -ts_bdf_order 3 {G20}",
    f"-forwardonly -ts_max_steps 15 -ts_type bdf -ts_bdf_order 4 {G20}",
    f"-forwardonly -ts_max_steps 15 -ts_type bdf -ts_bdf_order 6 {G20}",
    f"-forwardonly -ts_max_steps 15 -ts_type bdf -ts_bdf_order 3 "
    f"-ts_bdf_initial_guess_extrapolate 0 {G20}",
    f"-forwardonly -ts_max_steps 15 -ts_type bdf -ts_bdf_order 3 -ts_rtol 1e-6 -ts_atol 1e-6 "
    f"{G20}",
    f"-ts_max_steps 10 -pc_type jacobi -ts_trajectory_solution_only {G20}",
    f"-ts_max_steps 10 -pc_type bjacobi -sub_pc_type lu {G20}",
    f"-ts_max_steps 10 {G20} | -snes_jacobian fd | -snes_fd_color",
    f"-ts_max_steps 20 {G20} | -ts_trajectory_max_cps_ram 4",
    "-ts_max_steps 4",
    # Multigrid on the periodic grid, coarsened to 10x10 and 5x5. C's adjoint applies the
    # transpose of the forward preconditioner, and oxpetsc's builds one for J^T, with its own
    # Chebyshev bounds; tight solves give both the same gradient.
    f"-ts_max_steps 10 -pc_type mg -ksp_rtol 1e-10 {G20} | -mg_levels 3 | -pc_mg_levels 3 {MG_C}",
    f"-forwardonly -ts_max_steps 15 -ts_type bdf -pc_type mg {G20} | -mg_levels 3 -mg_cycle w "
    f"| -pc_mg_levels 3 -pc_mg_cycle_type w {MG_C}",
    # Coarse operators rediscretized at each stage's state.
    f"-ts_max_steps 10 -pc_type mg -ksp_rtol 1e-10 {G20} | -mg_levels 3 "
    f"-mg_coarse_operators rediscretize | -pc_mg_levels 3 -pc_mg_galerkin none "
    f"-mg_levels_pc_type pbjacobi",
    f"-forwardonly -ts_max_steps 15 -ts_type bdf -pc_type mg {G20} | -mg_levels 3 "
    f"-mg_coarse_operators rediscretize | -pc_mg_levels 3 -pc_mg_galerkin none "
    f"-mg_levels_pc_type pbjacobi",
]
# Integral costs.
EX9ADJ = [
    "-ts_adapt_type none",
    "",
    "-ts_adapt_dt_max 0.01",
    "-ts_adapt_type none -ts_rk_type 4",
    "-ts_adapt_type none -ts_rk_type 2a",
    "-ts_rk_type 5dp -ts_adapt_dt_max 0.01",
    "-ts_adapt_type none -ts_trajectory_solution_only",
    "-ts_adapt_type none -Pm 1.0 -tcl 0.25",
    "-ts_adapt_type none -du 0.01,0",
    "-ts_adapt_type none -ts_type cn -pc_type lu",
    "-ts_adapt_type none -ts_type beuler -pc_type lu",
    "-ts_adapt_type none -ts_type cn -ts_trajectory_solution_only -pc_type lu",
    "-ts_adapt_type none -ts_max_steps 300 | -ts_trajectory_max_cps_ram 4",
    "-ts_adapt_type none -ts_max_steps 300 | -ts_trajectory_memory_type cams "
    "-ts_trajectory_max_units_ram 6",
]
# The heat equation on unstructured meshes (src/ts/tutorials/ex45.c). -dmts_check prints the
# discretization error, the residual, and the Taylor test at the exact solution before and after
# the run. Solvers whose iterations depend neither on the numbering nor on the partition run on
# several processes; LU on one. Explicit runs lump the mass as C does; with the consistent mass,
# C's explicit slopes leave out the Dirichlet values' time derivatives, which oxpetsc keeps, so
# those run on trig_trig only, which has no Dirichlet conditions. trig_linear has no explicit
# form in C, and P2 elements no lumped mass.
MESHES = Path(__file__).resolve().parent.parent / "oxpetsc-dm" / "meshes"
SOLS = ["quadratic_linear", "quadratic_trig", "trig_linear", "trig_trig"]
IMPLICIT = "-dmts_check -ts_max_steps 5 -ts_time_step 0.1"
EXPLICIT = "-explicit -ts_max_steps 10 -ts_time_step 1e-4 -ts_monitor_error"
CG = "-ksp_type cg -pc_type jacobi"
MASS_CG = "-lumped 0 -mass_ksp_type cg -mass_pc_type jacobi -mass_ksp_rtol 1e-12"


def ex45_meshes(names, degrees):
    return [f"-dm_plex_filename {MESHES}/{m}.msh -temp_petscspace_degree {k}"
            for m in names for k in degrees]


COARSE = ["square-4.1-ascii", "cube-4.1-ascii", "square-quad", "cube-hex"]
FINE = ["square-fine", "cube-fine", "square-quad-fine", "cube-hex-fine"]
EX45_LU = [f"-sol_type {s} {IMPLICIT} -ts_type {t} -pc_type lu" for s in SOLS
           for t in ["beuler", "cn"]]
EX45_CG = [f"-sol_type {s} {IMPLICIT} -ts_type beuler {CG}" for s in SOLS] + [
    f"-sol_type quadratic_trig {IMPLICIT} -ts_type cn {CG}"]
EX45_EXP = [f"-sol_type {s} {EXPLICIT} -ts_type {t}" for s in
            ["quadratic_linear", "quadratic_trig", "trig_trig"] for t in ["euler", "rk -ts_rk_type 4"]]
EX45_MASS = [f"-sol_type trig_trig {EXPLICIT} -ts_type euler {MASS_CG}"]
EX45 = [
    (ex45_meshes(COARSE + FINE, [1, 2]), EX45_LU, [1]),
    (ex45_meshes(COARSE, [1, 2]), EX45_CG, [1, 2, 4]),
    (ex45_meshes(COARSE, [1]), EX45_EXP, [1, 2, 4]),
    (ex45_meshes(COARSE, [1, 2]), EX45_MASS, [1, 2, 4]),
]
# Finite volumes (src/ts/tutorials/ex11.c): advection and shallow water on the Gmsh meshes and a
# box. Limiters amplify roundoff about twentyfold a step, since C's least-squares weights and
# geometry round differently, so limited runs take 5 steps. The box has more than one cell per
# process: C distributes before it refines.
FV = {"upwind": "| -fv_type upwind | -petscfv_type upwind",
      "none": "| -fv_type leastsquares -fv_limiter none | "
              "-petscfv_type leastsquares -petsclimiter_type none"}
LIMITERS = ["zero", "minmod", "sin", "superbee", "mc", "vanleer", "vanalbada"]
for lim in LIMITERS:
    FV[lim] = (f"| -fv_type leastsquares -fv_limiter {lim} | "
               f"-petscfv_type leastsquares -petsclimiter_type {lim}")
EX11_MESHES = [
    # (mesh, advection boundaries, walls, bump)
    (f"-dm_plex_filename {MESHES}/square-fine.msh", "-bc_inflow 11 -bc_outflow 12",
     "-bc_wall 11,12", "0.5,0.5"),
    (f"-dm_plex_filename {MESHES}/square-quad-fine.msh", "-bc_inflow 1,2,4 -bc_outflow 3",
     "-bc_wall 1,2,3,4", "0.5,0.5"),
    (f"-dm_plex_filename {MESHES}/annulus.msh", "-bc_inflow 100 -bc_outflow 101",
     "-bc_wall 100,101", "2,0"),
    ("-dm_plex_simplex 0 -dm_plex_box_faces 16,16", "-bc_inflow 1,2,4 -bc_outflow 3",
     "-bc_wall 1,2,3,4", "0.5,0.5"),
]


def ex11_configs(advect, wall, bump):
    adv = f"{advect} -monitor solution,error -ts_max_steps 10"
    bmp = (f"{advect} -advect_sol_type bump -advect_bump_center {bump} "
           "-advect_bump_radius 0.2 -monitor solution -ts_max_steps 5")
    sw = f"-physics sw {wall} -monitor height,speed,energy"
    hll = f"{sw} -sw_riemann hll"
    return [
        f"{adv} {FV['upwind']}", f"{adv} {FV['none']}", f"{bmp} {FV['sin']}",
        f"{bmp} {FV['minmod']}", f"{sw} -ts_max_steps 10 {FV['upwind']}",
        f"{hll} -ts_max_steps 10 {FV['upwind']}",
        f"{sw} -ts_max_steps 10 -ufv_cfl 1 {FV['none']}",
        f"{sw} -ts_max_steps 10 -ts_ssp_type rks3 -ts_ssp_num_stages 4 -ufv_cfl 2 {FV['upwind']}",
        f"{sw} -ts_max_steps 10 -ts_ssp_type rk104 {FV['upwind']}",
    ] + [f"{hll} -ts_max_steps 5 {FV[lim]}" for lim in LIMITERS]


EX11 = [([""], [f"{m} {c}" for m, a, w, b in EX11_MESHES for c in ex11_configs(a, w, b)],
         [1, 2, 4])]
EXAMPLES = {
    # Uniprocessor; C's default trajectory type writes files.
    "ex20adj": (EX20ADJ, [1], "-ts_trajectory_type memory"),
    "ex5adj": (EX5ADJ, [1, 2, 4], "-ts_trajectory_type memory -ts_adjoint_view_solution"),
    "ex9adj": (EX9ADJ, [1], "-ts_trajectory_type memory"),
    "ex45": (EX45, None, "-snes_monitor -ksp_converged_reason"),
    "ex11": (EX11, None, "-ufv_vtk_interval 0"),
}
# Options for C only.
C_DEFAULTS = {"ex45": "-dm_plex_boundary_label marker",
              "ex11": "-dm_plex_separate_marker -dm_plex_adj_cone -dm_plex_adj_closure 0 "
                      "-dm_distribute_overlap 1"}

UNUSED = re.compile(r"WARNING! |There (is|are) (\d+|one) unused|Option left: ")
NUMBER = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def parse(out):
    """The forward step lines, and the other lines with their numbers. C also prints the steps it
    computes again for the adjoint, and its warnings about unused options, which are skipped."""
    steps, lines, numbers = [], [], []
    for line in out.splitlines():
        line = line.strip()
        if UNUSED.match(line):
            continue
        m = re.match(r"(\d+) TS dt ", line)
        if m:
            if int(m.group(1)) == len(steps):
                steps.append(line)
        elif line:
            # CG and GMRES report CONVERGED_ATOL when a breakdown makes the residual estimate
            # exactly zero, which depends on roundoff when one step solves the system.
            line = line.replace("CONVERGED_ATOL", "CONVERGED_RTOL")
            lines.append(" ".join(NUMBER.sub("#", line).split()))
            numbers.append([m.group(0) for m in NUMBER.finditer(line)])
    return steps, lines, numbers


def last_digit(text):
    """One unit in the last printed digit of a number: printed ties may round either way."""
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.partition(".")[2])
    return 10.0 ** (int(exponent or 0) - decimals)


def close(a, b):
    """Whether two step lines agree to RTOL."""
    na = [float(m.group(0)) for m in NUMBER.finditer(a)]
    nb = [float(m.group(0)) for m in NUMBER.finditer(b)]
    return len(na) == len(nb) and all(abs(x - y) <= RTOL * abs(x) for x, y in zip(na, nb))


def main():
    example = sys.argv[1] if len(sys.argv) > 1 else "ex20adj"
    configs, procs, common_default = EXAMPLES[example]
    petsc_dir, arch = os.environ["PETSC_DIR"], os.environ["PETSC_ARCH"]
    root = Path(__file__).resolve().parent.parent
    out = root / "target" / "petsc-ref"
    out.mkdir(parents=True, exist_ok=True)
    prefix = Path(petsc_dir) / arch
    variables = (prefix / "lib/petsc/conf/petscvariables").read_text()
    cc = re.search(r"^CC = (.*)$", variables, re.M).group(1)
    mpiexec = os.environ.get("MPIEXEC") or re.search(r"^MPIEXEC = (.*)$", variables, re.M).group(1)
    source = next(Path(petsc_dir, "src/ts/tutorials").rglob(f"{example}.c"))
    extra = [f"-I{source.parent}"]
    if example == "ex5adj":
        extra.append(str(source.parent / "reaction_diffusion.c"))
    subprocess.run(
        [cc, "-O1", f"-I{petsc_dir}/include", f"-I{prefix}/include", str(source), *extra,
         "-o", str(out / example), f"-L{prefix}/lib", f"-Wl,-rpath,{prefix}/lib", "-lpetsc",
         "-lm"],
        check=True)
    subprocess.run(["cargo", "build", "-q", "--release", "--example", compare_util.RUST[example]], cwd=root, check=True)
    ox = root / "target" / "release" / "examples" / compare_util.RUST[example]

    def run(program, np, options):
        cmd = [mpiexec, "-n", str(np), str(program)] + options.split()
        return subprocess.run(cmd, check=True, capture_output=True, text=True,
                              env=compare_util.mpi_env()).stdout

    c_default = C_DEFAULTS.get(example, "")

    def check(case):
        np, cfg = case
        common, ox_only, c_only = (cfg.split("|") + ["", ""])[:3]
        options = f"{common_default} {common} -ts_monitor"
        c_steps, c_lines, c_nums = parse(run(out / example, np,
                                             f"{options} {c_only} {c_default}"))
        o_steps, o_lines, o_nums = parse(run(ox, np, f"{options} {ox_only}"))
        ok = c_lines == o_lines and len(c_steps) == len(o_steps)
        ok = ok and all(a == b or close(a, b) for a, b in zip(c_steps, o_steps))
        worst = 0.0
        if ok:
            scale = max((abs(float(x)) for row in c_nums for x in row), default=1.0)
            for ra, rb in zip(c_nums, o_nums):
                for ta, tb in zip(ra, rb):
                    a, b = float(ta), float(tb)
                    d = abs(a - b)
                    if d > last_digit(ta):
                        worst = max(worst, d / max(abs(a), 1e-300))
                    ok = ok and d <= RTOL * abs(a) + ATOL * scale + last_digit(ta)
        label = re.sub(r"-dm_plex_filename \S*/|-4\.1-ascii|\.msh", "", " ".join(cfg.split()))
        label = re.sub(r"-petscfv_type \S+|-petsclimiter_type \S+|\|", "", label)
        label = " ".join(label.split())
        label = re.sub(r"-temp_petscspace_degree ", "P", label)
        return ok, (f"{np:<3} {label:<100} {len(c_steps) - 1:>5} {worst:>12.2e} "
                    f"{'ok' if ok else 'MISMATCH'}")

    print(example)
    print(f"{'np':<3} {'options':<100} {'steps':>5} {'max rel diff':>12} result")
    # Configurations are a list, or blocks of (meshes, configurations, processes); the quick
    # tier covers each configuration and each mesh on each process count.
    blocks = [([""], configs, procs)] if procs else configs
    cases = [(np, g, c) for np in sorted({n for _, _, ps in blocks for n in ps})
             for gs, cs, ps in blocks if np in ps for g in gs for c in cs]
    cases = [(np, f"{g} {c}".strip())
             for np, g, c in compare_util.select(cases, lambda c: (c[2], (c[0], c[1])))]
    failures = 0
    for ok, text in compare_util.run_all(cases, lambda c: c[0], check):
        failures += not ok
        print(text, flush=True)
    print(f"{failures} mismatches in {len(cases)} configurations")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
