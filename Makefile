# Usage: make check
#   Checks formatting, lints, documentation, and tests, with MPI and without (--no-default-features).
# Usage: make compare PETSC_DIR=... PETSC_ARCH=...
#   Compares the ex2 example with PETSc's ex2.c over solver configurations and process counts.

.PHONY: check compare

check:
	cargo fmt --check
	cargo clippy --workspace --all-targets -- -D warnings
	cargo clippy --workspace --all-targets --no-default-features -- -D warnings
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
	cargo test --workspace
	cargo test --workspace --no-default-features

compare:
	scripts/compare-ex2.sh
