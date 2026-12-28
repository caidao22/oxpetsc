# Options

Solvers and grids are configured at run time from the command line, as in PETSc:
`-ksp_type cg -pc_type mg -ksp_rtol 1e-8`. A flag takes the next word as its value, and a
boolean flag with no value means true.

`Env::init` collects the options of the process. `Env::options` returns them, and objects read
theirs with `set_from_options`:

```rust
# extern crate oxpetsc;
use oxpetsc::{Comm, Ksp, Options, Result};

fn configure(comm: &Comm, options: &Options) -> Result<Ksp<f64>> {
    let mut ksp = Ksp::new(comm);
    ksp.set_rtol(1e-6)?;          // the program's default
    ksp.set_from_options(options)?; // the command line overrides it
    Ok(ksp)
}
# fn main() {}
```

## Options of your own

`Options::read` declares an option, with a default and a description, and returns its value.
Declared options appear in the `-help` output, and an option that nothing reads is reported as
unused with a suggestion if it looks like a misspelling.

```rust
# extern crate oxpetsc;
use oxpetsc::{Options, Result};

fn grid_size(options: &Options) -> Result<(i64, i64)> {
    options.section("my program");
    let m = options.read("m", 8, "grid points in x")?;
    let n = options.read("n", 7, "grid points in y")?;
    Ok((m, n))
}
# fn main() {}
```

Choices (`-scalar f64`) are enums declared with `oxpetsc::option_choices!`; `ksp-poisson.rs` shows one.

## Prefixes

`Ksp::set_options_prefix` gives an object its own namespace, so that `-fieldsplit_0_ksp_type`
reaches one solver among several.

The [options index](options-index.md) lists every option.
