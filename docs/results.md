# Measured results against C PETSc

Every ratio is oxpetsc's time divided by an optimized C PETSc's, on the same machine, for the
configurations that `scripts/bench.py` runs (see the README for the summary and
`docs/design.md` for the method). Below 1 means oxpetsc is faster.

<p align="center"><img src="img/speed.svg" width="100%" alt="oxpetsc time divided by C PETSc time for each benchmark configuration"></p>

Each dot is one configuration: solver, grid, and process count; the white tick is the median.
`scripts/readme_figures.py` draws this figure from the bench logs.

- ex2's linear solves take 0.93 to 1.04 of C's time, and ex19's Newton solves 0.76 to 0.96,
  where oxpetsc's ILU(0) solves are faster.
- LU and Cholesky on the host are supernodal factorizations of our own, LU with static pivots (`L D L^T` when symmetric):
  setup takes 0.12 to 0.34 of C's time and solves 0.74 to 1.02 on ex2, and additive Schwarz
  with LU or Cholesky blocks applies in 0.50 to 0.76 of C's time.
- ex5adj's forward run and adjoint take 0.67 to 0.97 of C's time, and its adjoint steps 0.66
  to 1.04.
- On the GPU, the Krylov solve takes 0.73 to 0.89 of C's time with Jacobi or no preconditioner,
  and whole runs 0.80 to 0.84 (ex2, 1 process, 1000x1000 and 2000x2000, 300 iterations). With geometric
  multigrid (ex29), whole runs take 0.46 to 0.59 of C's time, the setup 0.39 to 0.54, and the
  solve 0.69 to 0.72 with V-cycles and 0.36 to 0.38 with W-cycles. Smoothed aggregation against
  GAMG on ex2: whole runs 0.31 to 0.45, setup 0.17 to 0.29, solve 0.59 to 0.63. ILU(0) and
  additive Schwarz on ex2: whole runs 0.27 to 0.53, preconditioner 0.20 to 0.46. LU and
  Cholesky by our own supernodal kernels: whole runs 0.04 to 0.10 of C's time, solves 0.07 to
  0.34, and 0.40 to 0.56 of cuDSS's. hypre's BoomerAMG on the GPU: whole runs
  0.73 to 0.80, setup 0.68 to 0.85. Multigrid with multicolor Gauss-Seidel against C's SOR
  (which runs on the CPU): whole runs 0.52 to 0.57, solves 0.07 to 0.09. ex19 with its
  residual, AD Jacobian, and matrix assembly on the GPU: whole runs 0.22 to 0.47 of C's time,
  Newton solves 0.23 to 0.37, Jacobians 0.02 to 0.07 of C's finite-difference ones; with ILU(0),
  whole runs 0.17 to 0.24. Finite elements with residuals and AD Jacobians assembled on the
  GPU: whole runs 0.05 to 0.21 of C's time on ex12 and ex17, 0.01 to 0.16 on ex45, and 0.16
  to 0.39 on ex62 (Stokes, field split); C's GAMG runs out of GPU memory on ex17's largest
  meshes, where smoothed aggregation solves in 0.6 to 2.7 s.
- On unstructured meshes (ex12, ex17, ex45), finite element residuals take 0.04 to 0.20 of C's
  time and AD Jacobians 0.08 to 0.54 of C's hand-written ones; explicit steps of the heat equation
  take 0.13 to 0.29. Rerun on the ParMETIS build: residuals 0.07 to 0.22 and AD Jacobians 0.15 to
  0.59. On quadrilaterals and hexahedra (Q1 and Q2), residuals take 0.08 to 0.30 of C's time, AD
  Jacobians 0.19 to 0.69. With the owned nodes in reverse Cuthill-McKee order (the default),
  Jacobi solves take 0.36 to 0.99 of C's time on one process (ex12; ex17 0.55 to 0.81) and 0.46 to
  1.26 on 2 and 4 (ex12 0.77 to 1.16, ex17 0.46 to 1.26; above 1.16 only on ex17's cube P1; cube
  P2 on 4 processes 1.08 to 1.11, in the diagonal block of the product).
- With finite volumes (ex11, shallow water), whole runs take 0.13 to 0.28 of C's time and
  residuals 0.06 to 0.26.
- With field split (ex62, Stokes with Schur splits), whole runs take 0.59 to 0.93 of C's time,
  AD Jacobians 0.28 to 0.43, and solves 0.66 to 1.05.
- With hypre's BoomerAMG, preconditioner setup takes 0.84 to 0.96 of C's time on ex2 (0.97 to
  1.12 on ex12 and ex17) and applications 0.98 to 1.03; whole ex2 runs take 0.65 to 0.95.
- With geometric multigrid (ex29), whole runs take 0.67 to 0.91 of C's time, preconditioner
  setup 0.57 to 1.16, and applications 0.82 to 1.17.
- Smoothed aggregation (`-pc_type sa`) has no settings to tune. Against GAMG's defaults on
  ex12 and ex17 (1, 2, and 4 processes), it sets up in 0.21 to 0.94 of GAMG's time and solves
  in 0.71 to 1.43 (above 1.15 only on 3-D P1 Poisson solves of 11 to 24 milliseconds). Against hypre's BoomerAMG it sets up in 0.27 to 0.82 and solves in 0.37
  to 1.93 (BoomerAMG takes fewer iterations on Poisson problems).
- p-multigrid (`-pc_type mg` on P2 elements: P1 below, then smoothed aggregation) takes 9 to 14
  iterations against GAMG's 20 to 24 on ex12 and ex17. It sets up in 0.06 to 0.44 of GAMG's
  time and solves in 0.41 to 0.67; against hypre's BoomerAMG it sets up in 0.19 to 0.40 and
  solves in 0.61 to 1.45. Whole runs take 0.17 to 0.45 of C's time, and 0.13 to 0.45 of
  GAMG's on Q2 quadrilaterals and hexahedra.
- With geometric multigrid on refined Gmsh meshes (`-dm_refine_hierarchy 3`, against PCMG on
  DMPlex), whole runs take 0.11 to 0.30 of C's time on ex12 and 0.15 to 0.29 on ex17, with
  setup 0.04 to 0.22 and solves 0.10 to 0.84. ex62 with the Stokes velocity on multigrid
  takes 0.34 to 0.64 of the time of C's with GAMG.
- Known gaps: on the GPU, VecMDot takes 0.98 to 1.22 times C's time and MatMult 1.13 to 1.34
  (ex2, kernel times), and ex45's short solves in 3-D up to 1.13. Multicolor Gauss-Seidel can
  take an iteration more than C's sequential SOR. On the CPU, VecNorm matches OpenBLAS and VecMDot takes 0.91 to 1.01 of C's time (AVX2 dispatch at run time, `x` in cache blocks).
