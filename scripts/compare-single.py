#!/usr/bin/env python3
"""Runs ex29's GPU configurations in single precision (-scalar f32) and in mixed precision
(-scalar f64 -pc_precision single) against oxpetsc's own double run on the GPU.

Usage: [FULL=1] compare-single.py (ex29|ex19|ex12|ex17|ex62|ex45)

C PETSc's architecture here is double, so it is no reference. A run passes when it converges
whenever double does, in at most max(2, 30%) more iterations.
are sensitive to precision are left out (-rho 100: an indefinite operator, on which GMRES in
single precision stagnates on the host too). A tolerance of 1e-10 is single
precision's to miss, so tolerances below 1e-5 (1e-4 for SNES) become that in all three runs;
-dmsnes_check and -dmts_check, which run in double, are dropped, and the finite element
examples run a sampled cover of their configurations unless FULL=1. Needs the CUDA lib64 on
LD_LIBRARY_PATH and MPICH's mpiexec (MPIEXEC). PROCS selects process counts.
"""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import compare_util

root = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ksp", root / "scripts" / "compare-ksp.py")
ksp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ksp)
spec = importlib.util.spec_from_file_location("snes", root / "scripts" / "compare-snes.py")
snes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snes)
spec = importlib.util.spec_from_file_location("ts", root / "scripts" / "compare-ts.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)

FE = ("ex12", "ex17", "ex62", "ex45")

# SNES tolerances that single precision can meet (the default 1e-8 is below its floor).
SNES_SINGLE = "-snes_rtol 1e-4 -snes_stol 1e-5 -snes_jacobian ad"


def ex19_cases():
    """ex19's GPU configurations; plain -snes_mf is left out (unpreconditioned GMRES breaks
    down in single precision, on the host too)."""
    blocks = snes.EXAMPLES["ex19-gpu"][0]
    return [(g, c, ps) for gs, cs, ps in blocks for g in gs for c in cs]


def loosen(opts):
    """`opts` with the tolerances single precision cannot meet raised, and the checks that run
    in double dropped."""
    opts = opts.replace("-dmsnes_check", "").replace("-dmts_check", "")
    opts = re.sub(r"(-\w*ksp_rtol) 1e-(\d+)",
                  lambda m: f"{m[1]} 1e-{min(int(m[2]), 5)}", opts)
    return re.sub(r"(-snes_rtol) 1e-(\d+)", lambda m: f"{m[1]} 1e-{min(int(m[2]), 4)}", opts)


def fe_cases(example):
    """The finite element examples' configurations: C's lists, without the checks at the exact
    solution (-run_type test), as a sampled cover unless FULL=1."""
    blocks = (ts if example == "ex45" else snes).EXAMPLES[example][0]
    cases = [(g, c, ps) for gs, cs, ps in blocks for g in gs for c in cs
             if "-run_type test" not in c]
    cases = compare_util.select(cases, lambda c: (c[0], c[1]))
    # Smoothed aggregation, which the lists leave to C's GAMG in the benchmarks.
    sa = {"ex12": "-ksp_type cg -pc_type sa", "ex17": "-sol_type elas_quad -ksp_type cg -pc_type sa"}
    if example in sa:
        grids = list(dict.fromkeys(g for g, _, _ in cases))[::3]
        cases += [(g, sa[example], [1, 2, 4]) for g in grids]
    return cases


def main():
    example = sys.argv[1] if len(sys.argv) > 1 else "ex29"
    if example == "ex19":
        cases = ex19_cases()
        procs = [1, 2, 4]
    elif example in FE:
        cases = fe_cases(example)
        procs = [1, 2, 4]
    else:
        configs, grids, procs = ksp.EXAMPLES[example]
        cases = [(g, c, procs) for g in grids for c in configs]
        if example == "ex29":
            # Smoothed aggregation has no C counterpart in the ex29 lists.
            cases += [(g, f"-pc_type sa {c}", procs) for g in grids
                      for c in ("", "-ksp_type cg", "-ksp_type fgmres", "-bc_type neumann -ksp_type cg")]
    if os.environ.get("PROCS"):
        procs = [int(p) for p in os.environ["PROCS"].split()]
    mpiexec = os.environ.get("MPIEXEC", "mpiexec")
    subprocess.run(["cargo", "build", "-q", "--release", "--example", compare_util.RUST[example], "--features",
                    "oxpetsc/cuda"], cwd=root, check=True)
    ox = root / "target" / "release" / "examples" / compare_util.RUST[example]

    def run(np, options):
        cmd = [mpiexec, "-n", str(np), str(ox)] + options.split()
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                  env=compare_util.mpi_env(), timeout=120)
        except subprocess.TimeoutExpired:
            return ("TIMEOUT", 0)
        # ex19 reports the SNES line last; ex29 has one KSP line; explicit steps have none.
        found = re.findall(r"converged due to (\w+) iterations (\d+)", done.stdout)
        if done.returncode:
            return ("FAILED", 0)
        return (found[-1][0], int(found[-1][1])) if found else ("CONVERGED_NONE", 0)

    fail = 0
    print(f"{'np':<3} {'grid':<38} {'mode':<6} {'options':<60} its_d its_s result")
    for np in procs:
        for grid, cfg, ps in cases:
            # Precision-sensitive: -rho (ex29) is indefinite; Jacobi at -grashof 1e4 needs
            # thousands of GMRES iterations, which single precision does not reach, and so does
            # unpreconditioned matrix-free GMRES (ad_product) there.
            if (np not in ps or "-rho" in cfg or "jacobi -grashof" in cfg
                    or ("-grashof" in cfg and "ad_product" in cfg)):
                continue
            common, ox_only = (cfg.split("|") + [""])[:2]
            opts = f"{grid} {common} {ox_only} -ksp_converged_reason -device cuda"
            if example == "ex19":
                opts += " -snes_converged_reason " + SNES_SINGLE
            elif example in FE:
                opts += " -snes_rtol 1e-4 -snes_stol 1e-5 -snes_atol 1e-4"
                if example != "ex45":
                    opts += " -snes_converged_reason"
            opts = loosen(opts)
            slack = 2
            reason_d, its_d = run(np, opts + " -scalar f64")
            modes = [("f32", "-scalar f32")]
            # -pc_precision single is for local preconditioners; multigrid, field split, and
            # BoomerAMG run in the solve's precision (the library refuses the option).
            if not re.search(r"-pc_type (mg|sa|fieldsplit|boomeramg)", opts):
                modes.append(("mixed", "-scalar f64 -pc_precision single"))
            for mode, extra in modes:
                reason, its = run(np, f"{opts} {extra}")
                ok = (reason_d == "FAILED" or (reason != "FAILED" and reason.startswith("CONVERGED")
                      and its - its_d <= max(slack, 0.3 * its_d)))
                fail |= not ok
                print(f"{np:<3} {grid:<38} {mode:<6} {(common + ox_only).strip():<60} "
                      f"{its_d:>5} {its:>5} {'ok' if ok else 'MISMATCH'}", flush=True)
    sys.exit(fail)


main()
