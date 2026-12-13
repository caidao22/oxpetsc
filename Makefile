# Usage: make check
#   Checks formatting, lints, documentation, and tests, with MPI and without (--no-default-features).
# Usage: make check-cuda
#   Runs the tests that need a CUDA GPU. NVRTC must be on LD_LIBRARY_PATH.
# Usage: make compare PETSC_DIR=... PETSC_ARCH=...
#   Compares the examples ex2, ex19, ex14, ex78, ex12, ex17, ex20adj, ex5adj, ex9adj, and ex45 with
#   their PETSc originals over solver configurations and process counts.
# Usage: make compare-cuda PETSC_DIR=... PETSC_ARCH=...
#   Compares ex2 on the GPU with PETSc's CUDA build (-vec_type cuda -mat_type aijcusparse).

.PHONY: check check-cuda compare compare-cuda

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
	cargo test -p oxpetsc-mpitest --features cuda gpu_check

compare:
	scripts/compare-ex2.sh
	scripts/compare-snes.py ex19
	scripts/compare-snes.py ex14
	scripts/compare-snes.py ex78
	scripts/compare-snes.py ex12
	scripts/compare-snes.py ex17
	scripts/compare-ts.py ex20adj
	scripts/compare-ts.py ex5adj
	scripts/compare-ts.py ex9adj
	scripts/compare-ts.py ex45

compare-cuda:
	GPU=1 scripts/compare-ex2.sh
