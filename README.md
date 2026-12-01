# petsc-rs

A file-by-file port of PETSc to Rust. Each ported C function is replaced by a Rust function with
the same name and C ABI, so existing C, Fortran, and Python callers and PETSc itself use it unchanged.

## How the drop-in works

`libpetsc_rs.so` exports the ported functions and depends on `libpetsc.so` for everything else.
An executable linked with `-lpetsc_rs` ahead of `-lpetsc` resolves the ported symbols to Rust.
This includes calls inside `libpetsc.so`, because PETSc calls its public functions through the PLT.
No PETSc source changes are needed. A C file can be ported in part: functions not yet in Rust
stay in `libpetsc.so`.

`libpetsc_rs.so` is linked with `-Bsymbolic-functions`, so calls between ported functions stay in
Rust even when `libpetsc.so` comes first in a lookup scope.

The library is built for one `PETSC_ARCH`. At build time, `petsc-sys/build.rs` compiles a probe
against that arch's headers. The probe generates the Rust types (`PetscInt`, `PetscReal`,
`PetscBool`, ...), the error codes, and the PETSc configuration flags. Unsupported configurations
fail at compile time.

## Usage

```sh
make lib        PETSC_DIR=/path/to/petsc PETSC_ARCH=arch   # target/$PETSC_ARCH/release/libpetsc_rs.so
make gate       PETSC_DIR=/path/to/petsc PETSC_ARCH=arch   # all checks below
make check      ...   # cargo fmt, clippy -D warnings, unit tests, no PLT/GOT calls to own exports
make difftest   ...   # each ported function against the C original, bit for bit
make petsc-test ...   # PETSc harness tests, linked with libpetsc_rs first
```

To use the port in an application, link with
`-L$DIR -Wl,-rpath,$DIR -Wl,--no-as-needed -lpetsc_rs -Wl,--as-needed` ahead of the PETSc libraries.

## Checks

- **`difftest`.** `tools/difftest/<file>.c` loads `libpetsc_rs` with `RTLD_LOCAL`. It calls the
  C and Rust versions of each function on the same generated inputs, including NaN, ±0, and
  infinities, and compares the outputs bit for bit.
- **`petsc-test`.** Runs PETSc harness tests in `PETSC_TEST_DIR`, by default
  `$TMPDIR/petsc-rs-$USER/$PETSC_ARCH/petsc-tests`. It does not touch
  `$PETSC_DIR/$PETSC_ARCH/tests`. Keep `PETSC_TEST_DIR` on local disk: on NFS,
  `TSTrajectoryDestroy()` can fail to remove its data directory because the NFS client leaves
  `.nfs*` files, for example in `ts_tests-ex13_3`. This happens with plain PETSc too.
  `tools/check-binding.sh` runs the tests with
  `LD_DEBUG=bindings`. It reports which library each ported function's calls bound to. It fails if
  any call bound to `libpetsc.so`. PLT calls bind lazily, so the report also shows which functions
  the tests called. A function whose address another library takes binds at load time, without a call.

## Porting a C file

1. Add `petsc-port/src/<path>.rs` to mirror `src/<path>.c` and register it in the parent `mod.rs`.
2. Keep the algorithm step for step where results can depend on it, for example unstable sorts.
3. Use the `petsc-sys` macros for PETSc behavior: `petsc_check!` (`PetscCheck()`),
   `petsc_call!` (`PetscCall()`), `petsc_assert_pointer!` (`PetscAssertPointer()`),
   `petsc_int_cast!` (`PetscIntCast()`), `seterrq!` (`SETERRQ()`), `petsc_malloc1!`
   (`PetscMalloc1()`), and `petsc_array_copy!` (`PetscArraycpy()`). Error formats are C strings:
   `c"..."`, or `cstr!("%", petsc_int_fmt!())` for formats with `PetscInt_FMT`.
4. When one ported function calls another, call a private Rust function that holds the body. Its
   errors then name the same function as in C.
5. Add `tools/difftest/<file>.c`, and add tests that call the functions to `PETSC_TESTS` in the `Makefile`.
6. Run `make gate`, and update `PORTED.md`.

## Known limitations

- Rust functions do not push frames on the PETSc debug stack (`PetscFunctionBegin`). Error
  tracebacks are complete because they come from `PetscError()`, but `PetscStackView()` omits
  Rust frames. File and line numbers in tracebacks refer to the Rust source.
- Complex `PetscScalar` and `__float128` or `__fp16` `PetscReal` are not supported yet.
- `rust-anything` cannot bridge PETSc functions: its C bridge rejects PETSc scalar typedefs and
  pointer arguments. The checks above replace its `record` and `gate` steps.

## License

BSD 2-Clause, the same as PETSc. See `LICENSE`.
