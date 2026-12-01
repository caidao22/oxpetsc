# Usage: make <target> PETSC_DIR=/path/to/petsc PETSC_ARCH=arch-name
#   lib         build target/$PETSC_ARCH/release/libpetsc_rs.so
#   check       cargo fmt, clippy, unit tests, and no PLT calls to its own functions
#   difftest    compare each ported function with the C original, bit for bit
#   petsc-test  run PETSc harness tests linked with libpetsc_rs ahead of libpetsc
#   gate        check, difftest, and petsc-test
ifndef PETSC_DIR
$(error Set PETSC_DIR)
endif
ifndef PETSC_ARCH
$(error Set PETSC_ARCH)
endif
export PETSC_DIR PETSC_ARCH
include $(PETSC_DIR)/$(PETSC_ARCH)/lib/petsc/conf/petscvariables

# One Cargo target directory per PETSC_ARCH: the library holds that arch's ABI and rpath.
export CARGO_TARGET_DIR := $(CURDIR)/target/$(PETSC_ARCH)
RUST_LIB_DIR := $(CARGO_TARGET_DIR)/release
RUST_LIB     := $(RUST_LIB_DIR)/libpetsc_rs.so
BUILD        := $(CURDIR)/build/$(PETSC_ARCH)
DIFFTESTS    := $(patsubst tools/difftest/%.c,%,$(wildcard tools/difftest/*.c))

# Harness test directory. On NFS, PetscRMTree() can fail on silly-renamed .nfs files, so default to local disk.
PETSC_TEST_DIR ?= $(or $(TMPDIR),/tmp)/petsc-rs-$(USER)/$(PETSC_ARCH)/petsc-tests

# PETSc tests that call ported functions; override with PETSC_TESTS='pattern,pattern'
PETSC_TESTS ?= sys_tests-*,vec_is_*,ts_event_tests-*,ts_tests-ex13*,ts_tutorials-ex30*,ksp_ksp_utils_lmvm_tests-ex1_*,mat_tests-ex183*,ksp_ksp_tests-ex85*,ksp_ksp_tests-ex48*

.PHONY: all lib check difftest petsc-test gate clean

all: lib

lib:
	cargo build --release

check: lib
	cargo fmt --check
	cargo clippy --release --all-targets -- -D warnings
	cargo test --release
	tools/check-self-calls.sh $(RUST_LIB)

$(BUILD)/difftest/%: tools/difftest/%.c tools/difftest/difftest.h lib
	@mkdir -p $(@D)
	$(CC) $(PETSC_CC_INCLUDES) -O2 $< -o $@ $(PETSC_WITH_EXTERNAL_LIB) -ldl

difftest: $(DIFFTESTS:%=$(BUILD)/difftest/%)
	@for t in $^; do $$t $(RUST_LIB) || exit 1; done

petsc-test: lib
	tools/check-binding.sh $(RUST_LIB) tools/petsc-test.sh $(RUST_LIB_DIR) $(PETSC_TEST_DIR) '$(PETSC_TESTS)'

gate: check difftest petsc-test

clean:
	cargo clean
	rm -rf build
