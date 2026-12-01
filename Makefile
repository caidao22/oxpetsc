# Usage: make check
#   Checks formatting, lints, documentation, and tests, with MPI and without (--no-default-features).

.PHONY: check

check:
	cargo fmt --check
	cargo clippy --workspace --all-targets -- -D warnings
	cargo clippy --workspace --all-targets --no-default-features -- -D warnings
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
	cargo test --workspace
	cargo test --workspace --no-default-features
