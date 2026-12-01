//! Probes the PETSc ABI of `$PETSC_DIR/$PETSC_ARCH` and compiles the C shim.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn petsc_variables(path: &Path) -> HashMap<String, String> {
    let text =
        fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    text.lines()
        .filter_map(|line| line.split_once(" ="))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .collect()
}

fn run(cmd: &mut Command) -> Vec<u8> {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("cannot run {cmd:?}: {e}"));
    assert!(
        out.status.success(),
        "{cmd:?} failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn main() {
    println!("cargo::rerun-if-env-changed=PETSC_DIR");
    println!("cargo::rerun-if-env-changed=PETSC_ARCH");
    println!("cargo::rerun-if-changed=csrc");
    let petsc_dir = PathBuf::from(env::var("PETSC_DIR").expect("set PETSC_DIR"));
    let petsc_arch = env::var("PETSC_ARCH").expect("set PETSC_ARCH");
    let arch_dir = petsc_dir.join(&petsc_arch);
    let lib_dir = arch_dir.join("lib");
    let conf = arch_dir.join("lib/petsc/conf/petscvariables");
    println!("cargo::rerun-if-changed={}", conf.display());
    println!(
        "cargo::rerun-if-changed={}",
        arch_dir.join("include/petscconf.h").display()
    );

    let vars = petsc_variables(&conf);
    let cc = &vars["CC"];
    let includes: Vec<&str> = vars["PETSC_CC_INCLUDES"].split_whitespace().collect();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());

    let probe = out_dir.join("probe");
    run(Command::new(cc)
        .args(&includes)
        .arg(manifest.join("csrc/probe.c"))
        .arg("-o")
        .arg(&probe));
    fs::write(out_dir.join("abi.rs"), run(&mut Command::new(&probe))).unwrap();

    let shim_o = out_dir.join("shim.o");
    run(Command::new(cc)
        .args(&includes)
        .args(["-fPIC", "-O2", "-c"])
        .arg(manifest.join("csrc/shim.c"))
        .arg("-o")
        .arg(&shim_o));
    run(Command::new("ar")
        .arg("crs")
        .arg(out_dir.join("libpetscrs_shim.a"))
        .arg(&shim_o));

    println!("cargo::rustc-link-search=native={}", out_dir.display());
    println!("cargo::rustc-link-lib=static=petscrs_shim");
    println!("cargo::rustc-link-search=native={}", lib_dir.display());
    println!("cargo::rustc-link-lib=dylib=petsc");
    println!("cargo::metadata=libdir={}", lib_dir.display());
}
