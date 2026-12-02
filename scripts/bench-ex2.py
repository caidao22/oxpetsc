#!/usr/bin/env python3
"""Times oxpetsc's ex2 (release build) against PETSc's ex2.c with -log_view.

Needs PETSC_DIR and PETSC_ARCH (an optimized PETSc build). Builds ex2.c in target/petsc-bench.
Reports the best of REPEAT runs of each configuration. Times are the maximum over processes.
C_OPTS adds options to the C runs only, for example "-vec_mdot_use_gemv 0".
BLAS runs single-threaded, so it does not oversubscribe the MPI processes.
"""

import os
import re
import subprocess
import sys

REPEAT = int(os.environ.get("REPEAT", "3"))
C_OPTS = os.environ.get("C_OPTS", "").split()
EVENTS = ["KSPSolve", "MatMult", "PCApply", "VecMDot", "VecMAXPY", "VecNorm"]
CONFIGS = [
    ("gmres+ilu", ""),
    ("cg+jacobi", "-ksp_type cg -pc_type jacobi"),
    ("gmres+none", "-pc_type none"),
]
GRIDS = [(300, 300, ""), (1000, 1000, "-ksp_max_it 300")]
PROCS = [1, 2, 4]


ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=ENV).stdout


def parse_c(out):
    times = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) > 4 and f[0] in EVENTS and re.fullmatch(r"\d+", f[1]):
            times[f[0]] = float(f[3])
        if line.startswith("Time (sec):"):
            times["total"] = float(f[2])
    return times


def parse_ox(out):
    times = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) == 6 and f[0] in EVENTS:
            times[f[0]] = float(f[2])
        m = re.match(r"oxpetsc performance summary: \d+ processes, (\S+) s", line)
        if m:
            times["total"] = float(m.group(1))
    return times


def iterations(out):
    return int(re.search(r"iterations (\d+)", out).group(1))


def best(cmd, parse):
    runs = []
    for _ in range(REPEAT):
        out = run(cmd)
        runs.append((iterations(out), parse(out)))
    its = {r[0] for r in runs}
    assert len(its) == 1, f"iterations vary: {its}"
    keys = runs[0][1].keys()
    return its.pop(), {k: min(r[1][k] for r in runs) for k in keys}


def main():
    petsc_dir, arch = os.environ["PETSC_DIR"], os.environ["PETSC_ARCH"]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prefix = os.path.join(petsc_dir, arch)
    variables = open(os.path.join(prefix, "lib/petsc/conf/petscvariables")).read()
    cc = re.search(r"^CC = (.*)$", variables, re.M).group(1)
    cflags = re.search(r"^CC_FLAGS = (.*)$", variables, re.M).group(1).split()
    mpiexec = os.environ.get("MPIEXEC") or re.search(r"^MPIEXEC = (.*)$", variables, re.M).group(1)
    out = os.path.join(root, "target/petsc-bench")
    os.makedirs(out, exist_ok=True)
    c_ex2 = os.path.join(out, "ex2")
    run([cc, *cflags, f"-I{petsc_dir}/include", f"-I{prefix}/include",
         f"{petsc_dir}/src/ksp/ksp/tutorials/ex2.c", "-o", c_ex2, f"-L{prefix}/lib",
         f"-Wl,-rpath,{prefix}/lib", "-lpetsc", "-lm"])
    subprocess.run(["cargo", "build", "-q", "--release", "--example", "ex2"], cwd=root, check=True)
    ox_ex2 = os.path.join(root, "target/release/examples/ex2")

    cols = ["total", *EVENTS]
    print(f"{'np':>2} {'grid':>9} {'config':<10} {'its':>4}  " +
          "  ".join(f"{c:>17}" for c in cols))
    print(f"{'':>30}" + "  ".join(f"{'C / ox / ox:C':>17}" for _ in cols))
    for np in PROCS:
        for m, n, extra in GRIDS:
            for name, opts in CONFIGS:
                args = ["-m", str(m), "-n", str(n), *opts.split(), *extra.split(), "-log_view"]
                ic, c = best([mpiexec, "-n", str(np), c_ex2, *args, *C_OPTS], parse_c)
                io, o = best([mpiexec, "-n", str(np), ox_ex2, *args], parse_ox)
                its = str(ic) if ic == io else f"{ic}/{io}"
                cells = []
                for k in cols:
                    if k in c and k in o:
                        cells.append(f"{c[k]:6.3f} {o[k]:6.3f} {o[k] / c[k]:4.2f}")
                    else:
                        cells.append(f"{'-':>17}")
                print(f"{np:>2} {m:>4}x{n:<4} {name:<10} {its:>4}  " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    sys.exit(main())
