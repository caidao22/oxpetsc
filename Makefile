# Usage: make check
#   Checks formatting, lints, documentation, and tests, with MPI and without (--no-default-features).
# Usage: make check-cuda
#   Runs the tests that need a CUDA GPU. NVRTC must be on LD_LIBRARY_PATH. With CUDSS_DIR (or
#   libcudss.so.1 on LD_LIBRARY_PATH), direct solves are checked with cuDSS too.
# Usage: make check-hypre HYPRE_DIR=...
#   Lints and tests the hypre feature. $HYPRE_DIR/lib must be on LD_LIBRARY_PATH.
# Usage: make compare PETSC_DIR=... PETSC_ARCH=...
#   Compares the examples ex2, ex19, ex14, ex78, ex12, ex17, ex62, ex20adj, ex5adj, ex9adj, ex45,
#   ex11, and ex29 with their PETSc originals over solver configurations and process counts. A
#   quick tier covers each configuration once; compare-full runs them all. JOBS caps the
#   processes at once (default: the cores).
# Usage: make compare-cuda PETSC_DIR=... PETSC_ARCH=...
#   Compares ex2, ex29 (multigrid), and ex19 (residual and AD Jacobian on the device) on the
#   GPU with PETSc's CUDA build (-vec_type cuda -mat_type aijcusparse).
# Usage: make compare-hypre PETSC_DIR=... PETSC_ARCH=...
#   Compares ex2 with BoomerAMG against PETSc's PCHYPRE; PETSC_ARCH must have hypre.
# Usage: make compare-cuda-hypre PETSC_DIR=... PETSC_ARCH=...
#   The same on the GPU; PETSC_ARCH must have CUDA and hypre built for it.

.PHONY: check check-cuda check-hypre compare compare-full compare-cuda compare-hypre compare-cuda-hypre

check:
	cargo fmt --check
	cargo clippy --workspace --all-targets -- -D warnings
	cargo clippy --workspace --all-targets --no-default-features -- -D warnings
	cargo clippy --workspace --all-targets --features oxpetsc-mpitest/cuda -- -D warnings
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --features oxpetsc-mpitest/cuda
	cargo test --workspace
	cargo test --workspace --no-default-features

check-cuda:
	cargo test -p oxpetsc-vec --features cuda
	cargo test -p oxpetsc-mpitest --features cuda gpu_

check-hypre:
	cargo clippy --workspace --all-targets --features oxpetsc-mpitest/hypre -- -D warnings
	cargo test -p oxpetsc-mpitest --features hypre hypre_check

compare:
	scripts/compare-ex2.sh
	scripts/compare-snes.py ex19
	scripts/compare-snes.py ex14
	scripts/compare-snes.py ex78
	scripts/compare-snes.py ex12
	scripts/compare-snes.py ex17
	scripts/compare-snes.py ex62
	scripts/compare-ts.py ex20adj
	scripts/compare-ts.py ex5adj
	scripts/compare-ts.py ex9adj
	scripts/compare-ts.py ex45
	scripts/compare-ts.py ex11
	scripts/compare-ksp.py ex29

compare-full:
	FULL=1 scripts/compare-ex2.sh
	FULL=1 scripts/compare-snes.py ex19
	FULL=1 scripts/compare-snes.py ex14
	FULL=1 scripts/compare-snes.py ex78
	FULL=1 scripts/compare-snes.py ex12
	FULL=1 scripts/compare-snes.py ex17
	FULL=1 scripts/compare-snes.py ex62
	FULL=1 scripts/compare-ts.py ex20adj
	FULL=1 scripts/compare-ts.py ex5adj
	FULL=1 scripts/compare-ts.py ex9adj
	FULL=1 scripts/compare-ts.py ex45
	FULL=1 scripts/compare-ts.py ex11
	FULL=1 scripts/compare-ksp.py ex29

compare-cuda:
	GPU=1 scripts/compare-ex2.sh
	GPU=1 scripts/compare-ksp.py ex29
	GPU=1 scripts/compare-snes.py ex19

compare-hypre:
	HYPRE=1 scripts/compare-ex2.sh

compare-cuda-hypre:
	GPU=1 HYPRE=1 scripts/compare-ex2.sh

# Usage: make docs
#   Builds the manual and tests its code blocks against the workspace.
.PHONY: docs
docs: MPI_LIB ?= $(abspath $(dir $(shell command -v mpiexec))/../lib)
docs:
	CARGO_PROFILE_DEV_PANIC=unwind cargo build -p oxpetsc --target-dir target/book
	libs=$$(find target/book/debug -type d \( -name deps -o -name out \) | paste -sd,); \
	MPIR_CVAR_ENABLE_GPU=0 UCX_MODULES='^cuda,ib,rdmacm' mdbook test book -L $$libs,$(MPI_LIB)
	mdbook build book
