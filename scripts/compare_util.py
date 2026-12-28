"""Shared by the compare scripts: the MPI environment, the quick tier, and parallel runs.

FULL=1 runs every configuration; otherwise the quick tier runs the fewest that cover each
configuration once and each grid on each process count. JOBS caps the processes running at
once (default: the cores, or 1 with GPU=1).
"""
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor

GPU = os.environ.get("GPU") == "1"
FULL = os.environ.get("FULL") == "1"
JOBS = int(os.environ.get("JOBS") or (1 if GPU else os.cpu_count()))

# The scripts name each case after PETSc's tutorial; oxpetsc's example has a descriptive name.
RUST = {"ex2": "ksp-poisson", "ex29": "ksp-multigrid", "ex19": "snes-cavity",
        "ex14": "snes-bratu-3d", "ex78": "snes-periodic-1d", "ex20adj": "ts-vanderpol",
        "ex5adj": "ts-grayscott", "ex9adj": "ts-generator", "ex11": "fv-advection",
        "ex12": "fe-poisson", "ex17": "fe-elasticity", "ex62": "fe-stokes", "ex45": "fe-heat"}


def mpi_env():
    """The environment for MPI runs: one BLAS thread, and on the CPU no GPU or network setup in
    MPICH and UCX, which takes most of a short run's time."""
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if not GPU:
        env.setdefault("MPIR_CVAR_ENABLE_GPU", "0")
        env.setdefault("UCX_MODULES", "^cuda,ib,rdmacm")
    return env


def select(cases, keys):
    """The cases to run, in order: all with FULL=1, else a cover of every value of each key.
    `keys(case)` gives a tuple of values; a fixed shuffle spreads the cover over the cases."""
    if FULL:
        return cases
    order = list(range(len(cases)))
    random.Random(0).shuffle(order)
    seen, keep = set(), set()
    for i in order:
        new = set(enumerate(keys(cases[i]))) - seen
        if new:
            seen |= new
            keep.add(i)
    return [c for i, c in enumerate(cases) if i in keep]


def run_all(cases, procs, work):
    """Yields work(case) for each case in order, running cases at once while their process
    counts, `procs(case)`, add up to at most JOBS."""
    free = [JOBS]
    cv = threading.Condition()

    def task(case):
        n = min(procs(case), JOBS)
        with cv:
            cv.wait_for(lambda: free[0] >= n)
            free[0] -= n
        try:
            return work(case)
        finally:
            with cv:
                free[0] += n
                cv.notify_all()

    with ThreadPoolExecutor(JOBS) as pool:
        yield from pool.map(task, cases)
