#!/usr/bin/env python3
"""Times an oxpetsc example (release build) against its PETSc tutorial with -log_view.

Usage: bench.py (ex2|ex19|ex5adj|ex12|ex17|ex62|ex45|ex11|ex29)

Needs PETSC_DIR and PETSC_ARCH (an optimized PETSc build). Builds the C tutorial in
target/petsc-bench. Reports the best of REPEAT runs of each configuration, or one run when it
takes more than 30 seconds. Times are the maximum over processes, and iteration counts the sum
over the run's solves. C_OPTS adds options to the C runs only, for example
"-vec_mdot_use_gemv 0".
Options after "|" in a configuration go to oxpetsc only, for example ex19's AD Jacobian; a third
entry gives C's options when they differ, as for BoomerAMG.
BLAS runs single-threaded, so it does not oversubscribe the MPI processes.

The finite element examples run on meshes that Gmsh (GMSH, default gmsh) generates from
oxpetsc-dm/meshes/*.geo into target/petsc-bench/meshes on first use: triangles and tetrahedra
(square, cube) and quadrilaterals and hexahedra (quad, hex); MESHES selects some, for example
MESHES="quad hex".

With GPU=1, both run on the GPU: C with -vec_type cuda -mat_type aijcusparse (or the example's
c_gpu options), oxpetsc with -device cuda, on PROCS processes (default 1). GPU kernels run
asynchronously, so only the totals are meaningful; GPU_TIME=1 adds -log_view_gpu_time to both, which times each kernel and makes the
event times meaningful at some cost.

With HYPRE=1, ex2 runs with hypre's BoomerAMG; PETSC_ARCH must have hypre, which oxpetsc links
from HYPRE_DIR (default $PETSC_DIR/$PETSC_ARCH). With GPU=1 as well, hypre runs on the GPU with
its GPU defaults (PMIS, l1-Jacobi), which PCHYPRE takes but for the interpolation's entries.
"""

import os
import re
import subprocess
import sys
import time

import compare_util

REPEAT = int(os.environ.get("REPEAT", "3"))
SLOW = 30.0  # seconds; a run this long is not repeated
C_OPTS = os.environ.get("C_OPTS", "").split()
GPU = os.environ.get("GPU") == "1"
HYPRE = os.environ.get("HYPRE") == "1"
PROCS = [int(p) for p in os.environ.get("PROCS", "1" if GPU else "1 2 4").split()]
CONFIGS = os.environ.get("CONFIGS", "").split()  # only these configurations, if given
GRIDS = os.environ.get("GRIDS", "").split()  # only these grids, if given
GPU_TIME = ["-log_view_gpu_time"] if os.environ.get("GPU_TIME") == "1" else []
# PCHYPRE on the GPU takes hypre's GPU defaults but for these.
HYPRE_GPU = "-pc_type hypre -pc_hypre_boomeramg_P_max 4 -pc_hypre_boomeramg_min_coarse_size 0"
# hypre's BoomerAMG defaults, which oxpetsc keeps, in PCHYPRE's options.
HYPRE_DEFAULTS = ("-pc_type hypre -pc_hypre_boomeramg_coarsen_type HMIS "
                  "-pc_hypre_boomeramg_interp_type ext+i -pc_hypre_boomeramg_P_max 4 "
                  "-pc_hypre_boomeramg_min_coarse_size 0 -pc_hypre_boomeramg_no_CF "
                  "-pc_hypre_boomeramg_relax_type_down l1-Gauss-Seidel "
                  "-pc_hypre_boomeramg_relax_type_up backward-l1-Gauss-Seidel")
# PCMG with oxpetsc's multigrid defaults.
MG_C = "-pc_type mg -pc_mg_galerkin pmat -mg_levels_pc_type jacobi -ksp_converged_reason"
# For each example: the C source, the events to report, the configurations, the grids as a name
# and options, and the pattern of the iteration count in the output.
# ex62's Schur splits: the pressure mass preconditions the Schur complement.
EX62_SCHUR = ("-ksp_type fgmres -ksp_rtol 1e-8 -pc_type fieldsplit -pc_use_amat "
              "-pc_fieldsplit_type schur -pc_fieldsplit_off_diag_use_amat "
              "-fieldsplit_pressure_ksp_rtol 1e-5 -fieldsplit_pressure_pc_type jacobi")
# Multigrid on meshes refined 3 times, as coarse as the bench mesh is fine, with Galerkin
# coarse operators and point-block Jacobi in Chebyshev on both sides.
GMG = "-dm_refine_hierarchy 3"
GMG_C = "-pc_mg_galerkin pmat -mg_levels_pc_type pbjacobi"
EXAMPLES = {
    "ex2": {
        "source": "src/ksp/ksp/tutorials/ex2.c",
        "events": ["KSPSolve", "MatMult", "PCSetUp", "PCApply", "VecMDot", "VecMAXPY", "VecNorm"],
        "configs": [
            ("gmres+ilu", ""),
            ("cg+jacobi", "-ksp_type cg -pc_type jacobi"),
            ("gmres+none", "-pc_type none"),
            ("gmres+asm", "-pc_type asm"),
            ("asm+lu", "-pc_type asm -sub_pc_type lu"),
        ],
        "grids": [("300x300", "-m 300 -n 300"), ("1000x1000", "-m 1000 -n 1000 -ksp_max_it 300")],
        "iterations": r"iterations (\d+)",
        # The configurations and grids on the GPU.
        "gpu_configs": [
            ("gmres+ilu", ""),
            ("gmres+asm", "-pc_type asm"),
            ("cg+jacobi", "-ksp_type cg -pc_type jacobi"),
            ("gmres+jac", "-pc_type jacobi"),
            ("gmres+none", "-pc_type none"),
            ("cg+sa", "-ksp_type cg -pc_type sa", "-ksp_type cg -pc_type gamg"),
            ("cg+chol", "-ksp_type cg -pc_type cholesky"),
            ("gmres+lu", "-pc_type lu -pc_factor_mat_solver_type oxpetsc", "-pc_type lu"),
        ],
        "gpu_events": ["KSPSolve", "PCSetUp", "PCApply", "MatMult", "VecMDot", "VecNorm"],
        "gpu_grids": [("1000x1000", "-m 1000 -n 1000 -ksp_max_it 300"),
                      ("2000x2000", "-m 2000 -n 2000 -ksp_max_it 300")],
        # BoomerAMG with hypre's defaults, and with PCHYPRE's; each as (name, oxpetsc, C).
        "hypre_events": ["KSPSolve", "PCSetUp", "PCApply", "MatMult"],
        "hypre_configs": [
            ("cg+amg", "-ksp_type cg -pc_type boomeramg", f"-ksp_type cg {HYPRE_DEFAULTS}"),
            ("gmres+amg", "-pc_type boomeramg", HYPRE_DEFAULTS),
            ("cg+petsc", "-ksp_type cg -pc_type boomeramg -boomeramg_coarsening falgout "
             "-boomeramg_interpolation classical -boomeramg_interp_max_entries 0 "
             "-boomeramg_smoother hybrid-ssor -boomeramg_cf_relaxation",
             "-ksp_type cg -pc_type hypre -pc_hypre_boomeramg_min_coarse_size 0"),
        ],
        "hypre_grids": [("1000x1000", "-m 1000 -n 1000"), ("2000x2000", "-m 2000 -n 2000")],
        "gpu_hypre_configs": [
            ("cg+amg", "-ksp_type cg -pc_type boomeramg", f"-ksp_type cg {HYPRE_GPU}"),
            ("gmres+amg", "-pc_type boomeramg", HYPRE_GPU),
        ],
    },
    # Geometric multigrid; C forms the matrix inside KSPSolve (KSPSetComputeOperators), so
    # PCSetUp and PCApply are the comparable events.
    "ex29": {
        "source": "src/ksp/ksp/tutorials/ex29.c",
        "events": ["KSPSolve", "PCSetUp", "PCApply", "MatMult"],
        "configs": [
            ("gmres+mg", "-pc_type mg -ksp_converged_reason", MG_C),
            ("cg+mg", "-ksp_type cg -pc_type mg -ksp_converged_reason", f"-ksp_type cg {MG_C}"),
            ("cg+mg(w)", "-ksp_type cg -pc_type mg -mg_cycle w -ksp_converged_reason",
             f"-ksp_type cg -pc_mg_cycle_type w {MG_C}"),
            ("cg+mg(gs)", "-ksp_type cg -pc_type mg -mg_smoother gauss-seidel -ksp_converged_reason",
             f"-ksp_type cg {MG_C} -mg_levels_ksp_type richardson -mg_levels_pc_type sor "
             "-mat_no_inode"),
        ],
        "grids": [("513x513", "-da_refine 8"), ("1025x1025", "-da_refine 9")],
        "iterations": r"iterations (\d+)",
        # On the GPU; oxpetsc's Gauss-Seidel is multicolor there, C's SOR runs on the host.
        "gpu_configs": [
            ("gmres+mg", "-pc_type mg -ksp_converged_reason", MG_C),
            ("cg+mg", "-ksp_type cg -pc_type mg -ksp_converged_reason", f"-ksp_type cg {MG_C}"),
            ("cg+mg(w)", "-ksp_type cg -pc_type mg -mg_cycle w -ksp_converged_reason",
             f"-ksp_type cg -pc_mg_cycle_type w {MG_C}"),
            ("cg+mg(gs)", "-ksp_type cg -pc_type mg -mg_smoother gauss-seidel -ksp_converged_reason",
             f"-ksp_type cg {MG_C} -mg_levels_ksp_type richardson -mg_levels_pc_type sor "
             "-mat_no_inode"),
        ],
        "gpu_grids": [("1025x1025", "-da_refine 9"), ("2049x2049", "-da_refine 10")],
        "c_gpu": "-dm_vec_type cuda -dm_mat_type aijcusparse",
    },
    "ex19": {
        "source": "src/snes/tutorials/ex19.c",
        "events": ["SNESSolve", "SNESFunctionEval", "SNESJacobianEval", "KSPSolve", "MatMult",
                   "PCSetUp", "PCApply"],
        "configs": [
            ("newton+ilu", "| -snes_jacobian fd"),
            ("fgmres", "-ksp_type fgmres | -snes_jacobian fd"),
            ("newton+ad", "| -snes_jacobian ad"),
        ],
        "grids": [("129x129", "-da_refine 5"), ("257x257", "-da_refine 6")],
        "iterations": r"Number of SNES iterations = (\d+)",
        # On the GPU: oxpetsc's residual and AD Jacobian on the device against C's
        # finite-difference Jacobian, with multigrid and point Jacobi (C's point-block Jacobi
        # with aijcusparse takes point Jacobi's iterations), and with ILU(0). Both run out of memory
        # on 1537x1537.
        "gpu_configs": [
            ("newton+mg", "-ksp_type fgmres -pc_type mg -mg_point_blocks false -snes_jacobian ad",
             "-ksp_type fgmres -pc_type mg -pc_mg_galerkin pmat -mg_levels_pc_type jacobi"),
            ("newton+ilu", "| -snes_jacobian ad"),
        ],
        "gpu_grids": [("193x193", "-da_refine 6"), ("385x385", "-da_refine 7"),
                      ("769x769", "-da_refine 8")],
        "c_gpu": "-dm_vec_type cuda -dm_mat_type aijcusparse",
    },
    # The forward run and the adjoint. oxpetsc's TSStep times also include the steps the adjoint
    # computes again, and its TSAdjointStep the explicit transposes.
    "ex5adj": {
        "source": "src/ts/tutorials/advection-diffusion-reaction/ex5adj.c",
        "extra": ["src/ts/tutorials/advection-diffusion-reaction/reaction_diffusion.c"],
        "events": ["TSStep", "TSAdjointStep", "SNESSolve", "KSPSolve", "PCSetUp"],
        "configs": [
            ("cn", "-ts_trajectory_type memory"),
            ("cn+states", "-ts_trajectory_type memory -ts_trajectory_solution_only"),
            ("rk4", "-ts_trajectory_type memory -implicitform 0 -ts_rk_type 4"),
        ],
        "grids": [("64x64", "-ts_max_steps 100"),
                  ("256x256", "-da_grid_x 256 -da_grid_y 256 -ts_max_steps 20")],
        "iterations": None,
    },
    # Finite elements: the residual and Jacobian assembly (C: DMPlexResidualFE and
    # DMPlexJacobianFE inside the SNES events; oxpetsc: AD Jacobians) and the distribution.
    "ex12": {
        "source": "src/snes/tutorials/ex12.c",
        "c_opts": "-dm_plex_boundary_label marker -quiet",
        "events": ["SNESSolve", "SNESFunctionEval", "SNESJacobianEval", "KSPSolve", "PCSetUp"],
        # Jacobi solves stop at 300 iterations, as on ex2's large grid, so they compare the time
        # per iteration.
        "configs": [("cg+jacobi", "-ksp_type cg -pc_type jacobi -ksp_rtol 1e-8 -ksp_max_it 300"),
                    ("cg+sa", "-ksp_type cg -pc_type sa -ksp_rtol 1e-8",
                     "-ksp_type cg -pc_type gamg -ksp_rtol 1e-8"),
                    # p-multigrid (P2 only): P1, then smoothed aggregation.
                    ("cg+pmg", "-ksp_type cg -pc_type mg -ksp_rtol 1e-8",
                     "-ksp_type cg -pc_type gamg -ksp_rtol 1e-8"),
                    # Geometric multigrid on refined meshes against PCMG on DMPlex.
                    ("cg+gmg", f"-ksp_type cg -pc_type mg -ksp_rtol 1e-8 {GMG}",
                     f"-ksp_type cg -pc_type mg -ksp_rtol 1e-8 {GMG} {GMG_C}")],
        "grids": "petscspace_degree",
        "gpu_grids": "petscspace_degree",
        "c_gpu": "-dm_vec_type cuda -dm_mat_type aijcusparse",
        "iterations": r"iterations (\d+)",
        # oxpetsc's BoomerAMG and smoothed aggregation against PCHYPRE.
        "hypre_events": ["SNESSolve", "KSPSolve", "PCSetUp", "PCApply"],
        "hypre_configs": [
            ("cg+amg", "-ksp_type cg -pc_type boomeramg -ksp_rtol 1e-8",
             f"-ksp_type cg -ksp_rtol 1e-8 {HYPRE_DEFAULTS}"),
            # SA on the P2 matrix itself: kept to show why pmg/amg is the P2 choice.
            ("sa/amg", "-ksp_type cg -pc_type sa -ksp_rtol 1e-8",
             f"-ksp_type cg -ksp_rtol 1e-8 {HYPRE_DEFAULTS}"),
            ("pmg/amg", "-ksp_type cg -pc_type mg -ksp_rtol 1e-8",
             f"-ksp_type cg -ksp_rtol 1e-8 {HYPRE_DEFAULTS}"),
        ],
        "hypre_grids": "petscspace_degree",
    },
    "ex17": {
        "source": "src/snes/tutorials/ex17.c",
        "c_opts": "-dm_plex_boundary_label marker",
        "events": ["SNESSolve", "SNESFunctionEval", "SNESJacobianEval", "KSPSolve", "PCSetUp"],
        "configs": [("elas+cg", "-sol_type elas_quad -ksp_type cg -pc_type jacobi -ksp_rtol 1e-8 "
                     "-ksp_max_it 300"),
                    ("elas+sa", "-sol_type elas_quad -ksp_type cg -pc_type sa -ksp_rtol 1e-8",
                     "-sol_type elas_quad -ksp_type cg -pc_type gamg -ksp_rtol 1e-8"),
                    ("elas+pmg", "-sol_type elas_quad -ksp_type cg -pc_type mg -ksp_rtol 1e-8",
                     "-sol_type elas_quad -ksp_type cg -pc_type gamg -ksp_rtol 1e-8"),
                    ("elas+gmg", f"-sol_type elas_quad -ksp_type cg -pc_type mg -ksp_rtol 1e-8 "
                     f"{GMG}", f"-sol_type elas_quad -ksp_type cg -pc_type mg -ksp_rtol 1e-8 "
                     f"{GMG} {GMG_C}")],
        "grids": "displacement_petscspace_degree",
        "gpu_grids": "displacement_petscspace_degree",
        "c_gpu": "-dm_vec_type cuda -dm_mat_type aijcusparse",
        "iterations": r"iterations (\d+)",
        # PCHYPRE takes the components from the matrix's block size; oxpetsc from {dim}.
        "hypre_events": ["SNESSolve", "KSPSolve", "PCSetUp", "PCApply"],
        "hypre_configs": [
            ("elas+amg", "-sol_type elas_quad -ksp_type cg -pc_type boomeramg -ksp_rtol 1e-8 "
             "-boomeramg_components {dim}",
             f"-sol_type elas_quad -ksp_type cg -ksp_rtol 1e-8 {HYPRE_DEFAULTS}"),
            ("elas+sa/amg", "-sol_type elas_quad -ksp_type cg -pc_type sa -ksp_rtol 1e-8",
             f"-sol_type elas_quad -ksp_type cg -ksp_rtol 1e-8 {HYPRE_DEFAULTS}"),
            ("elas+pmg/amg", "-sol_type elas_quad -ksp_type cg -pc_type mg -ksp_rtol 1e-8",
             f"-sol_type elas_quad -ksp_type cg -ksp_rtol 1e-8 {HYPRE_DEFAULTS}"),
        ],
        "hypre_grids": "displacement_petscspace_degree",
    },
    # Stokes with Taylor-Hood elements on meshes twice as coarse: Schur splits with the
    # pressure mass (-pc_use_amat), the velocity by smoothed aggregation against GAMG.
    "ex62": {
        "source": "src/snes/tutorials/ex62.c",
        "c_opts": "-dm_plex_boundary_label marker",
        "events": ["SNESSolve", "SNESJacobianEval", "KSPSolve", "PCSetUp", "PCApply"],
        "configs": [(f"{t}+sa", f"{EX62_SCHUR} -pc_fieldsplit_schur_factorization_type {t} "
                     "-fieldsplit_velocity_pc_type sa",
                     f"{EX62_SCHUR} -pc_fieldsplit_schur_factorization_type {t} "
                     "-fieldsplit_velocity_pc_type gamg") for t in ["full", "lower"]]
        + [("full+gmg", f"{EX62_SCHUR} -pc_fieldsplit_schur_factorization_type full "
            "-fieldsplit_velocity_pc_type mg -dm_refine_hierarchy 2",
            f"{EX62_SCHUR} -pc_fieldsplit_schur_factorization_type full "
            "-fieldsplit_velocity_pc_type gamg -dm_refine 2")],
        "grids": "taylor-hood",
        "gpu_grids": "taylor-hood",
        "c_gpu": "-dm_vec_type cuda -dm_mat_type aijcusparse",
        "coarsen": 2,
        "iterations": r"iterations (\d+)",
    },
    # Ten implicit steps reassemble the Jacobian each step; explicit steps divide by the lumped
    # mass (P1 only) and are timed as TSStep.
    "ex45": {
        "source": "src/ts/tutorials/ex45.c",
        "c_opts": "-dm_plex_boundary_label marker",
        "events": ["TSStep", "SNESFunctionEval", "SNESJacobianEval", "KSPSolve", "TSFunctionEval"],
        "configs": [
            ("beuler+cg", "-ts_type beuler -ts_max_steps 10 -ts_time_step 0.01 -ksp_type cg "
             "-pc_type jacobi -ksp_rtol 1e-8"),
            ("euler+lump", "-explicit -ts_type euler -ts_max_steps 100 -ts_time_step 1e-7"),
        ],
        "grids": "temp_petscspace_degree",
        "gpu_grids": "temp_petscspace_degree",
        "c_gpu": "-dm_vec_type cuda -dm_mat_type aijcusparse",
        "iterations": r"iterations (\d+)",
    },
    # Finite volumes: shallow water with walls, 20 SSP steps (rks2, 5 stages) at cfl 3.6. The
    # residual is C's TSFunctionEval and oxpetsc's FVResidual.
    "ex11": {
        "source": "src/ts/tutorials/ex11.c",
        "c_opts": "-dm_plex_separate_marker -dm_plex_adj_cone -dm_plex_adj_closure 0 "
                  "-dm_distribute_overlap 1",
        "events": ["TSStep", "TSFunctionEval"],
        "ox_events": {"FVResidual": "TSFunctionEval"},
        "configs": [
            ("upwind", "-physics sw -ts_max_steps 20 -ufv_vtk_interval 0 "
             "-petscfv_type upwind | -fv_type upwind"),
            ("minmod", "-physics sw -ts_max_steps 20 -ufv_vtk_interval 0 "
             "-petscfv_type leastsquares -petsclimiter_type minmod | -fv_type leastsquares "
             "-fv_limiter minmod"),
            ("hll+mm", "-physics sw -sw_riemann hll -ts_max_steps 20 -ufv_vtk_interval 0 "
             "-petscfv_type leastsquares -petsclimiter_type minmod | -fv_type leastsquares "
             "-fv_limiter minmod"),
        ],
        "grids": None,
        "iterations": None,
    },
}
# On the GPU, the finite element examples run Jacobi and smoothed aggregation (against GAMG).
for _name, _keep in [("ex12", "cg+jacobi cg+sa"), ("ex17", "elas+cg elas+sa"),
                     ("ex45", "beuler+cg euler+lump"), ("ex62", "full+sa lower+sa")]:
    EXAMPLES[_name]["gpu_configs"] = [c for c in EXAMPLES[_name]["configs"]
                                      if c[0] in _keep.split()]
# Meshes for the finite element examples: a name, the .geo file, and Gmsh's size factor. The
# square has about 190,000 triangles and the cube about 330,000 tetrahedra; the quadrilateral and
# hexahedral meshes have about as many degree-1 unknowns (183,000 and 32,000). MESHES selects
# some by name.
ALL_MESHES = [("square", "square.geo", "-2", "0.01"), ("cube", "cube.geo", "-3", "0.06"),
              ("quad", "square-quad.geo", "-2", "0.01"), ("hex", "cube-hex.geo", "-3", "0.09")]
MESHES = [m for m in ALL_MESHES
          if m[0] in os.environ.get("MESHES", "square cube quad hex").split()]


def fe_grids(root, degree_option, opts, coarsen=1):
    """The meshes as grids, generated on first use and coarsened by `coarsen`; P2 has no lumped
    mass, and p-multigrid needs P2. Refined meshes start coarser by 2 per refinement. Without a
    degree option (finite volumes), the 2-D meshes with walls; with "taylor-hood", P2-P1 or
    Q2-Q1."""
    out = os.path.join(root, "target/petsc-bench/meshes")
    os.makedirs(out, exist_ok=True)
    grids = []
    refine = re.search(r"-dm_refine_hierarchy (\d+)", opts)
    if refine:
        coarsen *= 2 ** int(refine.group(1))
    for name, geo, dim, scale in MESHES:
        scale = f"{float(scale) * coarsen:g}"
        path = os.path.join(out, f"{name}-{scale}.msh")
        if not os.path.exists(path):
            subprocess.run([os.environ.get("GMSH", "gmsh"), dim,
                            os.path.join(root, "oxpetsc-dm/meshes", geo), "-clscale", scale,
                            "-format", "msh41", "-bin", "-o", path],
                           check=True, capture_output=True)
        letter = "P" if name in ("square", "cube") else "Q"
        if degree_option is None:
            if dim == "-2":
                walls = "11,12" if name == "square" else "1,2,3,4"
                grids.append((name, f"-dm_plex_filename {path} -bc_wall {walls}"))
            continue
        if degree_option == "taylor-hood":
            grids.append((f"{name} TH", f"-dm_plex_filename {path} "
                          "-vel_petscspace_degree 2 -pres_petscspace_degree 1", dim[1:]))
            continue
        p2_only = "-pc_type mg" in opts and not refine
        for k in [1] if "-explicit" in opts else [2] if p2_only else [1, 2]:
            grids.append((f"{name} {letter}{k}", f"-dm_plex_filename {path} -{degree_option} {k}",
                          dim[1:]))
    return grids


ENV = compare_util.mpi_env()  # one thread, and no CUDA in CPU launches
ALIASES = {}  # oxpetsc's event names for C's


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=ENV).stdout


def parse_c(out, events):
    times = {}
    for line in out.splitlines():
        f = line.split()
        # GPU events show n/a for their time without -log_view_gpu_time.
        if len(f) > 4 and f[0] in events and re.fullmatch(r"\d+", f[1]) and f[3] != "n/a":
            times[f[0]] = float(f[3])
        # oxpetsc's KSPSolve also counts the transposed solves, its PCSetUp the setup of block
        # Jacobi's blocks, and its MatMult multigrid's restrictions.
        for part, event in [("KSPSolveTranspos", "KSPSolve"), ("PCSetUpOnBlocks", "PCSetUp"),
                            ("MatMultTranspose", "MatMult")]:
            if len(f) > 4 and f[0] == part and event in events and f[3] != "n/a":
                times[event] = times.get(event, 0.0) + float(f[3])
        if line.startswith("Time (sec):"):
            times["total"] = float(f[2])
    return times


def parse_ox(out, events):
    times = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) in (6, 12) and ALIASES.get(f[0], f[0]) in events:
            times[ALIASES.get(f[0], f[0])] = float(f[2])
        m = re.match(r"oxpetsc performance summary: \d+ processes, (\S+) s", line)
        if m:
            times["total"] = float(m.group(1))
    return times


def best(cmd, parse, pattern):
    runs = []
    for _ in range(REPEAT):
        start = time.monotonic()
        out = run(cmd)
        slow = time.monotonic() - start > SLOW
        # The sum over the solves, so an extra Newton step shows.
        its = sum(int(i) for i in re.findall(pattern, out)) if pattern else 0
        runs.append((its, parse(out)))
        if slow:
            break
    # Atomic adds on the GPU can move the count by a few in a thousand.
    its = [r[0] for r in runs]
    assert max(its) - min(its) <= max(1, min(its) // 500), f"iterations vary: {set(its)}"
    keys = runs[0][1].keys()
    return min(its), {k: min(r[1][k] for r in runs) for k in keys}


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in EXAMPLES:
        sys.exit(f"usage: {sys.argv[0]} ({'|'.join(EXAMPLES)})")
    name = sys.argv[1]
    ex = EXAMPLES[name]
    ALIASES.update(ex.get("ox_events", {}))
    if HYPRE and "hypre_configs" not in ex:
        sys.exit(f"{name} has no hypre configurations")
    events = ex["hypre_events"] if HYPRE else ex.get("gpu_events", ex["events"]) if GPU else \
        ex["events"]
    petsc_dir, arch = os.environ["PETSC_DIR"], os.environ["PETSC_ARCH"]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prefix = os.path.join(petsc_dir, arch)
    if HYPRE:
        hypre_dir = ENV.setdefault("HYPRE_DIR", prefix)
        ENV["LD_LIBRARY_PATH"] = ":".join(
            p for p in [os.path.join(hypre_dir, "lib"), ENV.get("LD_LIBRARY_PATH")] if p)
    variables = open(os.path.join(prefix, "lib/petsc/conf/petscvariables")).read()
    cc = re.search(r"^CC = (.*)$", variables, re.M).group(1)
    cflags = re.search(r"^CC_FLAGS = (.*)$", variables, re.M).group(1).split()
    mpiexec = os.environ.get("MPIEXEC") or re.search(r"^MPIEXEC = (.*)$", variables, re.M).group(1)
    out = os.path.join(root, "target/petsc-bench")
    os.makedirs(out, exist_ok=True)
    c_ex = os.path.join(out, name)
    source = os.path.join(petsc_dir, ex["source"])
    extra = [os.path.join(petsc_dir, e) for e in ex.get("extra", [])]
    run([cc, *cflags, f"-I{petsc_dir}/include", f"-I{prefix}/include",
         f"-I{os.path.dirname(source)}", source, *extra, "-o", c_ex, f"-L{prefix}/lib",
         f"-Wl,-rpath,{prefix}/lib", "-lpetsc", "-lm"])
    features = ["--features", "oxpetsc/cuda"] if GPU else []
    if HYPRE:
        features = ["--features", "oxpetsc/hypre,oxpetsc/cuda" if GPU else "oxpetsc/hypre"]
    subprocess.run(["cargo", "build", "-q", "--release", "--example", compare_util.RUST[name], *features], cwd=root,
                   check=True, env=ENV)
    if GPU and "gpu_configs" not in ex:
        sys.exit(f"{name} has no GPU configurations")
    configs, grids = (ex["gpu_configs"], ex["gpu_grids"]) if GPU else (ex["configs"], ex["grids"])
    if HYPRE:
        configs, grids = ex["gpu_hypre_configs" if GPU else "hypre_configs"], ex["hypre_grids"]
    if CONFIGS:
        configs = [c for c in configs if c[0] in CONFIGS]
    if GRIDS and isinstance(grids, list):
        grids = [g for g in grids if g[0] in GRIDS]
    c_opts = ex.get("c_opts", "").split()
    # One linear solve to -ksp_rtol 1e-8 leaves the function norm near 1e-8 of the first, so
    # with the default -snes_rtol 1e-8 roundoff decided whether Newton took a second step.
    fe_opts = [] if isinstance(grids, list) or grids is None else \
        ["-ksp_converged_reason", "-snes_rtol", "1e-6"]
    c_gpu = [*ex.get("c_gpu", "-vec_type cuda -mat_type aijcusparse").split(),
             *GPU_TIME] if GPU else []
    ox_gpu = ["-device", "cuda", *GPU_TIME] if GPU else []
    ox_ex = os.path.join(root, "target/release/examples", compare_util.RUST[name])

    def parse_c_ex(out):
        return parse_c(out, events)

    def parse_ox_ex(out):
        return parse_ox(out, events)

    cols = ["total", *events]
    print(f"{'np':>2} {'grid':>9} {'config':<10} {'its':>4}  " +
          "  ".join(f"{c:>17}" for c in cols))
    print(f"{'':>30}" + "  ".join(f"{'C / ox / ox:C':>17}" for _ in cols))
    cases = [(g, c) for g in grids for c in configs] if isinstance(grids, list) else [
        (g, c) for c in configs for g in fe_grids(root, grids, c[1], ex.get("coarsen", 1))]
    for np in PROCS:
        for (grid, grid_opts, *dim), (config, opts, *c_only) in cases:
                opts = opts.replace("{dim}", dim[0] if dim else "")
                common, _, ox_only = opts.partition("|")
                if c_only:  # separate options for each side
                    common, ox_only, c_only = "", common, c_only[0].split()
                args = [*grid_opts.split(), *common.split(), "-log_view", *fe_opts]
                try:
                    ic, c = best([mpiexec, "-n", str(np), c_ex, *args, *c_only, *c_gpu, *c_opts,
                                  *C_OPTS], parse_c_ex, ex["iterations"])
                except subprocess.CalledProcessError:  # C fails (GAMG runs out of GPU memory)
                    ic, c = "-", {}
                io, o = best([mpiexec, "-n", str(np), ox_ex, *args, *ox_gpu, *ox_only.split()],
                             parse_ox_ex, ex["iterations"])
                its = str(ic) if ic == io else f"{ic}/{io}"
                cells = []
                for k in cols:
                    if k in c and k in o:
                        cells.append(f"{c[k]:6.3f} {o[k]:6.3f} {o[k] / c[k]:4.2f}")
                    elif k in o and not c:
                        cells.append(f"{'-':>6} {o[k]:6.3f} {'-':>4}")
                    else:
                        cells.append(f"{'-':>17}")
                print(f"{np:>2} {grid:>9} {config:<10} {its:>4}  " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    sys.exit(main())
