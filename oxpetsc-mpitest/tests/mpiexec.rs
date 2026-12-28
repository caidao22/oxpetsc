//! Runs the check programs with several process counts.
//!
//! `MPIEXEC` selects the MPI launcher. The default is `mpiexec` from `PATH`.

use std::process::{Command, Output};

fn process_counts() -> &'static [usize] {
    if cfg!(feature = "mpi") {
        &[1, 2, 3, 4]
    } else {
        &[1]
    }
}

fn run(program: &str, n: usize) -> Output {
    let mut command = if cfg!(feature = "mpi") {
        let launcher = std::env::var("MPIEXEC").unwrap_or_else(|_| "mpiexec".to_owned());
        let mut c = Command::new(launcher);
        c.args(["-n", &n.to_string(), program]);
        c
    } else {
        Command::new(program)
    };
    let output = command
        .env_remove("OXPETSC_OPTIONS")
        .output()
        .unwrap_or_else(|e| {
            panic!("cannot start {program}: {e}. Set MPIEXEC, or test with --no-default-features")
        });
    assert!(
        output.status.success(),
        "{program} on {n} processes failed with {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn comm_check() {
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_comm-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(stdout.trim(), format!("comm-check: ok on {n} processes"));
    }
}

#[test]
fn env_check() {
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_env-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stdout.contains(&format!("summary: {n} processes")),
            "{stdout}"
        );
        let line = stdout
            .lines()
            .find(|l| l.starts_with("CheckWork"))
            .expect("event in summary");
        let fields: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(fields[1], "3", "{stdout}");
        assert_eq!(
            fields[4].parse::<f64>().unwrap(),
            3e6 * n as f64,
            "{stdout}"
        );
        assert_eq!(stderr.matches("-unused_option x").count(), 1, "{stderr}");
    }
}

#[test]
fn solver_check() {
    let mut iterations = Vec::new();
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_solver-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let prefix = format!("solver-check: ok on {n} processes, cg iterations ");
        let its = stdout
            .trim()
            .strip_prefix(&prefix)
            .unwrap_or_else(|| panic!("{stdout}"));
        iterations.push(its.to_owned());
    }
    assert!(
        iterations.windows(2).all(|w| w[0] == w[1]),
        "{iterations:?}"
    );
}

#[test]
fn dm_check() {
    let mut iterations = Vec::new();
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_dm-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let prefix = format!("dm-check: ok on {n} processes, newton iterations ");
        let its = stdout
            .trim()
            .strip_prefix(&prefix)
            .unwrap_or_else(|| panic!("{stdout}"));
        iterations.push(its.to_owned());
    }
    assert!(
        iterations.windows(2).all(|w| w[0] == w[1]),
        "{iterations:?}"
    );
}

#[cfg(feature = "faer")]
#[test]
fn mg_check() {
    let mut iterations = Vec::new();
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_mg-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let prefix = format!("mg-check: ok on {n} processes, iterations ");
        let its = stdout
            .trim()
            .strip_prefix(&prefix)
            .unwrap_or_else(|| panic!("{stdout}"));
        iterations.push(its.to_owned());
    }
    assert!(
        iterations.windows(2).all(|w| w[0] == w[1]),
        "{iterations:?}"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_ts_check() {
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_gpu-ts-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.starts_with(&format!("gpu-ts-check: ok on {n} processes")),
            "{stdout}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_fe_ts_check() {
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_gpu-fe-ts-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.starts_with(&format!("gpu-fe-ts-check: ok on {n} processes")),
            "{stdout}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_check() {
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_gpu-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.starts_with(&format!("gpu-check: ok on {n} processes")),
            "{stdout}"
        );
    }
}

#[cfg(feature = "hypre")]
#[test]
fn hypre_check() {
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_hypre-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.starts_with(&format!("hypre-check: ok on {n} processes")),
            "{stdout}"
        );
    }
}

#[test]
fn mesh_check() {
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_mesh-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(stdout.trim(), format!("mesh-check: ok on {n} processes"));
    }
}

#[test]
fn fe_check() {
    let mut runs: Vec<Vec<f64>> = Vec::new();
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_fe-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let prefix = format!("fe-check: ok on {n} processes, norms ");
        let norms = stdout
            .trim()
            .strip_prefix(&prefix)
            .unwrap_or_else(|| panic!("{stdout}"));
        runs.push(norms.split(' ').map(|v| v.parse().unwrap()).collect());
    }
    // Sums in a different order, and solver tolerances, change the last digits.
    for run in &runs[1..] {
        let close = run.iter().zip(&runs[0]);
        assert!(
            run.len() == runs[0].len()
                && close
                    .into_iter()
                    .all(|(a, b)| (a - b).abs() <= 1e-9 * b.abs()),
            "{runs:?}"
        );
    }
}

#[test]
fn ts_check() {
    let mut products = Vec::new();
    for &n in process_counts() {
        let out = run(env!("CARGO_BIN_EXE_ts-check"), n);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let prefix = format!("ts-check: ok on {n} processes, hp ");
        let hp = stdout
            .trim()
            .strip_prefix(&prefix)
            .unwrap_or_else(|| panic!("{stdout}"));
        products.push(hp.to_owned());
    }
    assert!(products.windows(2).all(|w| w[0] == w[1]), "{products:?}");
}
