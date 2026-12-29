//! Compiles oxpetsc pointwise functions and finite element models for GPUs from a build script (decision 20 in
//! `docs/design.md`).
//!
//! A pointwise function that runs on a GPU lives in a file of its own that uses only
//! `oxpetsc-kernel` items (through `oxpetsc::`, `oxpetsc_core::`, or `oxpetsc_dm::` paths). The
//! program includes it as a module, and its build script compiles it again for
//! `nvptx64-nvidia-cuda`:
//!
//! ```no_run
//! // build.rs
//! oxpetsc_build::point_functions("examples/snes-cavity/cavity.rs", &[("Cavity", 4)]);
//! ```
//!
//! Next to `mod cavity;`, the program gets the compiled code with
//! `oxpetsc_dm::device_kernels!(cavity)` and loads it with `oxpetsc_dm::load_device_kernels`.
//!
//! The GPU build runs only with the package's `cuda` feature, and needs the `nvptx64-nvidia-cuda`
//! target and the `llvm-bitcode-linker` component (`rustup target add nvptx64-nvidia-cuda`,
//! `rustup component add llvm-bitcode-linker`). Without them, the build script prints a warning,
//! the functions run on the host, and solves on a GPU report that they have no GPU code.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The oxpetsc-kernel sources in the workspace, which the generated crate depends on.
const KERNEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../oxpetsc-kernel");

/// Compiles the pointwise functions `items`, each a type name and its values per point, of
/// `file` (relative to the package) for GPUs. Call it from a build script.
///
/// It writes `oxpetsc_kernels_<stem>.rs` to `OUT_DIR`, where `<stem>` is the file's name
/// without `.rs`, for `oxpetsc_dm::device_kernels!(<stem>)`.
///
/// # Panics
///
/// If it does not run in a build script, the file is missing, or its GPU build fails.
pub fn point_functions(file: &str, items: &[(&str, usize)]) {
    let items: Vec<Item> = items
        .iter()
        .map(|&(name, dof)| Item {
            ty: name.to_owned(),
            symbol: name.to_owned(),
            dof,
            dim: 0,
            time: false,
            cost: false,
        })
        .collect();
    build(file, &items);
}

/// Compiles the models (`Model`) `items` of `file` for GPUs, each a type name and its values per
/// point, as [`point_functions`] does. The model must be plain data. `oxpetsc_ts::GridOde` runs
/// them on the device.
///
/// ```no_run
/// // build.rs
/// oxpetsc_build::ode_models("examples/ts-grayscott/grayscott.rs", &[("GrayScott", 2)]);
/// ```
///
/// # Panics
///
/// As [`point_functions`].
pub fn ode_models(file: &str, items: &[(&str, usize)]) {
    let items: Vec<Item> = items
        .iter()
        .map(|&(name, dof)| Item {
            ty: name.to_owned(),
            symbol: name.to_owned(),
            dof,
            dim: 0,
            time: true,
            cost: false,
        })
        .collect();
    build(file, &items);
}

/// Compiles the models `models` as [`ode_models`] does, and the costs (`Cost`) `costs` of the
/// same file, each a type name and the values per point of the grid they run on. The cost must
/// be plain data. `oxpetsc_ts::GridOde` runs the integrands of a registered cost, and their
/// derivatives, on the device; terminal terms run on the host.
///
/// ```no_run
/// // build.rs
/// oxpetsc_build::ode_models_with_costs(
///     "examples/ts-grayscott/grayscott.rs",
///     &[("GrayScott", 2)],
///     &[("Objective", 2)],
/// );
/// ```
///
/// # Panics
///
/// As [`point_functions`].
pub fn ode_models_with_costs(file: &str, models: &[(&str, usize)], costs: &[(&str, usize)]) {
    let mut items: Vec<Item> = models
        .iter()
        .map(|&(name, dof)| Item {
            ty: name.to_owned(),
            symbol: name.to_owned(),
            dof,
            dim: 0,
            time: true,
            cost: false,
        })
        .collect();
    items.extend(costs.iter().map(|&(name, dof)| Item {
        ty: name.to_owned(),
        symbol: format!("{name}_cost"),
        dof,
        dim: 0,
        time: false,
        cost: true,
    }));
    build(file, &items);
}

/// Compiles the finite element models `items`, each a type name, its components, and the
/// dimension, of `file` for GPUs, as [`point_functions`] does. A model generic in the dimension
/// takes one item per dimension it runs in.
///
/// ```no_run
/// // build.rs
/// oxpetsc_build::fe_models("examples/fe-poisson/poisson.rs", &[("Poisson", 1, 2), ("Poisson", 1, 3)]);
/// ```
///
/// # Panics
///
/// As [`point_functions`].
pub fn fe_models(file: &str, items: &[(&str, usize, usize)]) {
    fe(file, items, false);
}

/// Compiles the time-dependent finite element models (`FeTimeModel`) `items` of `file` for GPUs,
/// as [`fe_models`] does.
///
/// ```no_run
/// // build.rs
/// oxpetsc_build::fe_time_models("examples/fe-heat/heat.rs", &[("Heat", 1, 2), ("Heat", 1, 3)]);
/// ```
///
/// # Panics
///
/// As [`point_functions`].
pub fn fe_time_models(file: &str, items: &[(&str, usize, usize)]) {
    fe(file, items, true);
}

/// Compiles the time-dependent finite element models `models` of `file` and the costs
/// (`FeCost`) `costs` of the same file for GPUs, each a type name, its components, and the
/// dimension, as [`fe_models`] does. A cost must be plain data. `oxpetsc_fe::FeOde` runs the
/// sums of a registered cost, and their derivatives, on the device; a cost without GPU code runs
/// on the host. A file takes one call, so one with costs uses this instead of [`fe_time_models`].
///
/// ```no_run
/// // build.rs
/// oxpetsc_build::fe_time_models_with_costs(
///     "examples/fe-heat/heat.rs",
///     &[("Heat", 1, 2)],
///     &[("Objective", 1, 2)],
/// );
/// ```
///
/// # Panics
///
/// As [`point_functions`].
pub fn fe_time_models_with_costs(
    file: &str,
    models: &[(&str, usize, usize)],
    costs: &[(&str, usize, usize)],
) {
    let item = |&(name, c, d): &(&str, usize, usize), cost: bool| Item {
        ty: name.to_owned(),
        symbol: format!("{name}_{c}_{d}{}", if cost { "_cost" } else { "" }),
        dof: c,
        dim: d,
        time: true,
        cost,
    };
    let items: Vec<Item> = models
        .iter()
        .map(|m| item(m, false))
        .chain(costs.iter().map(|c| item(c, true)))
        .collect();
    build(file, &items);
}

fn fe(file: &str, items: &[(&str, usize, usize)], time: bool) {
    let items: Vec<Item> = items
        .iter()
        .map(|&(name, c, d)| Item {
            ty: name.to_owned(),
            symbol: format!("{name}_{c}_{d}"),
            dof: c,
            dim: d,
            time,
            cost: false,
        })
        .collect();
    build(file, &items);
}

/// A type to compile: its name, its symbol prefix, values per point (or components), and the
/// dimension of a finite element model (0 for pointwise functions and models), and whether the
/// model is time-dependent (with dimension 0, a `Model`).
struct Item {
    ty: String,
    symbol: String,
    dof: usize,
    dim: usize,
    time: bool,
    cost: bool,
}

fn build(file: &str, items: &[Item]) {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("run from a build script"));
    let out = PathBuf::from(env::var("OUT_DIR").expect("run from a build script"));
    let source = manifest.join(file);
    assert!(source.exists(), "{} does not exist", source.display());
    let stem = source
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("a file name")
        .to_owned();
    println!("cargo::rerun-if-changed={}", source.display());
    println!("cargo::rerun-if-changed={KERNEL_DIR}/src");
    let ptx = if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        Err("the cuda feature is off".to_owned())
    } else {
        compile(&out, &source, &stem, items)
    };
    let (ptx, reason) = match ptx {
        Ok(path) => (path.display().to_string(), String::new()),
        Err(reason) => {
            if env::var_os("CARGO_FEATURE_CUDA").is_some() {
                println!("cargo::warning={stem}.rs runs on the host only: {reason}");
            }
            (String::new(), reason)
        }
    };
    let mut entries = String::new();
    for Item {
        ty,
        symbol,
        dof,
        dim,
        time,
        cost,
    } in items
    {
        let seeded = *cost || (*dim == 0 && *time);
        writeln!(
            entries,
            "        (::core::any::TypeId::of::<{stem}::{ty}>(), \"{symbol}\", {dof}, {dim}, \
             ::core::mem::size_of::<{stem}::{ty}>(), \
             ::core::mem::align_of::<{stem}::{ty}>(), {time}, {seeded}),"
        )
        .expect("writing to a string");
    }
    let ptx_expr = if ptx.is_empty() {
        "\"\"".to_owned()
    } else {
        format!("include_str!({ptx:?})")
    };
    let generated = format!(
        "// Generated by oxpetsc-build from {file}.\n(\n    {ptx_expr},\n    {reason:?},\n    \
         [\n{entries}    ],\n)\n"
    );
    fs::write(out.join(format!("oxpetsc_kernels_{stem}.rs")), generated)
        .expect("writing to OUT_DIR");
}

/// Builds the file for `nvptx64-nvidia-cuda` in a crate of its own, and returns the PTX path.
fn compile(out: &Path, source: &Path, stem: &str, items: &[Item]) -> Result<PathBuf, String> {
    let dir = out.join(format!("ptx-{stem}"));
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let kernel = fs::canonicalize(KERNEL_DIR).map_err(|e| format!("{KERNEL_DIR}: {e}"))?;
    let crate_name = format!("oxpetsc_ptx_{stem}");
    fs::write(
        dir.join("Cargo.toml"),
        format!(
            "[package]\nname = \"{crate_name}\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n\
             [lib]\npath = \"lib.rs\"\ncrate-type = [\"cdylib\"]\n\n\
             [dependencies]\noxpetsc-kernel = {{ path = {:?} }}\n\n\
             [profile.release]\nopt-level = 3\npanic = \"abort\"\n\n[workspace]\n",
            kernel.display().to_string()
        ),
    )
    .map_err(|e| e.to_string())?;
    let mut lib = format!(
        "#![no_std]\n#![allow(missing_docs, dead_code)]\n\
         extern crate oxpetsc_kernel as oxpetsc;\n\
         extern crate oxpetsc_kernel as oxpetsc_core;\n\
         extern crate oxpetsc_kernel as oxpetsc_dm;\n\
         extern crate oxpetsc_kernel as oxpetsc_fe;\n\
         extern crate oxpetsc_kernel as oxpetsc_ts;\n\n\
         #[path = {:?}]\nmod {stem};\n\n",
        source.display().to_string()
    );
    for Item {
        ty,
        symbol,
        dof,
        dim,
        time,
        cost,
    } in items
    {
        let line = if *cost && *dim > 0 {
            format!("oxpetsc_kernel::export_fe_cost!({stem}::{ty}, {dof}, {dim}, {symbol});")
        } else if *cost {
            format!("oxpetsc_kernel::export_cost!({stem}::{ty}, {dof}, {symbol});")
        } else if *dim == 0 && *time {
            format!("oxpetsc_kernel::export_ode_model!({stem}::{ty}, {dof}, {symbol});")
        } else if *dim == 0 {
            format!("oxpetsc_kernel::export_point_function!({stem}::{ty}, {dof}, {symbol});")
        } else if *time {
            format!("oxpetsc_kernel::export_fe_time_model!({stem}::{ty}, {dof}, {dim}, {symbol});")
        } else {
            format!("oxpetsc_kernel::export_fe_model!({stem}::{ty}, {dof}, {dim}, {symbol});")
        };
        writeln!(lib, "{line}").expect("writing to a string");
    }
    fs::write(dir.join("lib.rs"), lib).map_err(|e| e.to_string())?;
    // The program's lock file keeps the dependencies' versions.
    let workspace_lock = env::var("CARGO_MANIFEST_DIR")
        .ok()
        .map(PathBuf::from)
        .into_iter()
        .flat_map(|d| d.ancestors().map(Path::to_path_buf).collect::<Vec<_>>())
        .map(|d| d.join("Cargo.lock"))
        .find(|p| p.exists());
    if let Some(lock) = workspace_lock {
        let _ = fs::copy(lock, dir.join("Cargo.lock"));
    }
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let output = Command::new(cargo)
        .args(["build", "--release", "--target", "nvptx64-nvidia-cuda"])
        .arg("--manifest-path")
        .arg(dir.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(out.join("ptx-target"))
        .current_dir(&dir)
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("CARGO_BUILD_TARGET")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        // PTX for Volta and later, which the driver compiles for the device at run time; ISA
        // 7.0 for the jump tables of matches.
        .env(
            "CARGO_ENCODED_RUSTFLAGS",
            "-Ctarget-cpu=sm_70\x1f-Ctarget-feature=+ptx70\x1f-Cunsafe-allow-abi-mismatch=target-cpu",
        )
        .output()
        .map_err(|e| format!("cannot run cargo: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("nvptx64-nvidia-cuda") && stderr.contains("target may not be installed")
        {
            return Err("the nvptx64-nvidia-cuda target is not installed".to_owned());
        }
        if stderr.contains("llvm-bitcode-linker") {
            return Err("the llvm-bitcode-linker component is not installed".to_owned());
        }
        panic!("the GPU build of {} failed:\n{stderr}", source.display());
    }
    let ptx = out
        .join("ptx-target/nvptx64-nvidia-cuda/release")
        .join(format!("{crate_name}.ptx"));
    if !ptx.exists() {
        return Err(format!("the GPU build gave no {}", ptx.display()));
    }
    // Stable Rust has no fused multiply-add in core, and LLVM marks each multiply and add
    // round-to-nearest (`.rn`), which forbids contraction. Without the mode ptxas fuses them.
    let text = fs::read_to_string(&ptx).map_err(|e| format!("cannot read the PTX: {e}"))?;
    let mut fused = text;
    for op in ["add", "sub", "mul"] {
        for ty in ["f32", "f64"] {
            fused = fused.replace(&format!("{op}.rn.{ty}"), &format!("{op}.{ty}"));
        }
    }
    let path = out.join(format!("{crate_name}.ptx"));
    fs::write(&path, fused).map_err(|e| format!("cannot write the PTX: {e}"))?;
    Ok(path)
}
