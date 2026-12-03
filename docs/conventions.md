# oxpetsc conventions

Rules for code, documentation, and commits. `make check` enforces the ones a tool can check.

## Doc comments

Every public item has a doc comment (`missing_docs`). Its first sentence says what the item is or
does.

- **Collective operations.** If all processes of the communicator must call a function, its first
  paragraph contains `Collective.` Functions without the word are local. A type whose methods
  are all collective may say so once in its own documentation, as `Comm` does.
- **Errors.** A function that returns `Result` has an `# Errors` section (`missing_errors_doc`).
  Name the `ErrorKind` variants in code font, one kind per bullet, with the condition that
  causes each. Put `Comm` last. A section with one kind needs no bullet. A function that only
  forwards may write ``As [`Other::function`].``

  ```rust
  /// # Errors
  ///
  /// - `Incompatible` if `y` has a different layout.
  /// - `Comm` if the communication library fails.
  ```

- **Examples.** Main entry points (`Vector`, `MatBuilder`, `Ksp`, and later `Snes` and `Ts`)
  have an `# Examples` section. Doctests run on one process: use `Comm::serial()`, and hide the
  `main` wrapper with `#` lines. MPI behavior goes in `examples/` and `oxpetsc-mpitest`.
- **PETSc counterparts.** Name the PETSc type or function the item corresponds to, for example
  "A Krylov solver (PETSc's `KSP`)."
- **Links.** Refer to oxpetsc items with intra-doc links, such as ``[`Ksp::solve`]``, so that
  a rename breaks the documentation build. Write PETSc names in code font without links.
- **Prose.** Present tense, active voice, short sentences, no semicolons.

## Options

- Keys are lowercase with underscores and mirror PETSc where the meaning is the same, for example
  `-ksp_rtol`.
- In documentation, write choices as `(a|b|c)` and free arguments as plain words, for example
  `-ksp_type (cg|gmres)` and `-ksp_max_it count`. Never `<a, b>` or `{a, b}`.
- Put options in code font in documentation prose: `-pc_type jacobi`.

## Errors and panics

- Fallible functions return `oxpetsc_core::Result`. Check arguments with `ensure!` and return
  with `bail!`, which record the caller's location.
- A panic is a bug. Use `expect` with the reason the value must exist, never for user input.
- An error on one process does not stop the others. Where the algorithm needs agreement, call
  `comm.all_ok(result)`. The other processes then get `Remote`.

## Code

- Format with `cargo fmt`. Clippy runs with `-D warnings` on both feature sets.
- Every `unsafe` block has a `// SAFETY:` comment.
- The minimum Rust version is 1.85, so `if let` chains are not available.
- Kernels are generic over the scalar type. Solvers and preconditioners connect through trait
  objects (`dyn Pc<T>`). Index types are fixed: `LocalIndex`, `GlobalIndex`, and `usize` offsets.
- Tests go in the crate whose code they test. Behavior on several processes goes in
  `oxpetsc-mpitest`.

## Commits

- The subject is one line of about 50 characters, at most 72, in the imperative mood.
- The body lists significant changes as bullets, wrapped at 72 characters.
- Credit LLM assistance with an `Assisted-by:` trailer that names the tool and model.
- Run `make check` before committing. Run `make compare` when solver output can change.
