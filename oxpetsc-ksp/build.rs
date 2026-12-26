//! Links hypre when the `hypre` feature is on. HYPRE_DIR names an installation with include/ and
//! lib/; its HYPRE_config.h decides the integer types the bindings use.

use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(hypre_bigint, hypre_mixedint, hypre_gpu, hypre_mp)");
    println!("cargo::rerun-if-env-changed=HYPRE_DIR");
    if std::env::var_os("CARGO_FEATURE_HYPRE").is_none() {
        return;
    }
    let Some(dir) = std::env::var_os("HYPRE_DIR").map(PathBuf::from) else {
        panic!("the hypre feature needs HYPRE_DIR, a hypre installation with include/ and lib/");
    };
    let config = dir.join("include/HYPRE_config.h");
    println!("cargo::rerun-if-changed={}", config.display());
    let text = std::fs::read_to_string(&config)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", config.display()));
    let defined = |name: &str| {
        text.lines().any(|l| {
            let mut w = l.split_whitespace();
            w.next() == Some("#define") && w.next() == Some(name)
        })
    };
    // A mixed-precision hypre has every function in `_flt` and `_dbl` variants.
    for name in ["HYPRE_SINGLE", "HYPRE_LONG_DOUBLE", "HYPRE_COMPLEX"] {
        assert!(
            !defined(name),
            "oxpetsc needs hypre with double real scalars (or mixed precision), but {} defines \
             {name}",
            config.display()
        );
    }
    if defined("HYPRE_MIXED_PRECISION") {
        println!("cargo::rustc-cfg=hypre_mp");
    }
    // HYPRE_IJVectorSetData, which lends oxpetsc's vectors to hypre, came in 2.33.
    let release = text.lines().find_map(|l| {
        let mut w = l.split_whitespace();
        (w.next() == Some("#define") && w.next() == Some("HYPRE_RELEASE_NUMBER"))
            .then(|| w.next().and_then(|v| v.parse::<u32>().ok()))
            .flatten()
    });
    assert!(
        release.is_some_and(|r| r >= 23300),
        "oxpetsc needs hypre 2.33 or later, but {} gives HYPRE_RELEASE_NUMBER {release:?}",
        config.display()
    );
    // hypre built for GPUs runs BoomerAMG on matrices in CUDA memory.
    if defined("HYPRE_USING_GPU") {
        println!("cargo::rustc-cfg=hypre_gpu");
    }
    if defined("HYPRE_BIGINT") {
        println!("cargo::rustc-cfg=hypre_bigint");
    } else if defined("HYPRE_MIXEDINT") {
        println!("cargo::rustc-cfg=hypre_mixedint");
    }
    println!(
        "cargo::rustc-link-search=native={}",
        dir.join("lib").display()
    );
    println!("cargo::rustc-link-lib=dylib=HYPRE");
}
