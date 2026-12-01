//! Solves the 2-D Laplacian with the five-point stencil in parallel, as PETSc's
//! src/ksp/ksp/tutorials/ex2.c. The exact solution is all ones.
//!
//! Options: -m and -n set the grid (default 8 by 7), -scalar (f64|f32) the scalar type, and the
//! solver reads the -ksp_ and -pc_ options. For example:
//!
//!   mpiexec -n 2 ex2 -m 32 -n 32 -ksp_type cg -pc_precision single -ksp_monitor

use oxpetsc::{
    Comm, Env, FromOption, GlobalIndex, Ksp, Layout, MatBuilder, NormType, Options, RealScalar,
    Result, Scalar, Vector, cfmt, ensure, options::parse_choice,
};

#[derive(Clone, Copy)]
enum ScalarType {
    F64,
    F32,
}

impl FromOption for ScalarType {
    fn parse_option(value: &str) -> std::result::Result<Self, String> {
        parse_choice(value, &[("f64", ScalarType::F64), ("f32", ScalarType::F32)])
    }
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    let m: GlobalIndex = options.get_or("m", 8)?;
    let n: GlobalIndex = options.get_or("n", 7)?;
    ensure!(m > 0 && n > 0, Options, "-m and -n must be positive");
    match options.get_or("scalar", ScalarType::F64)? {
        ScalarType::F64 => run::<f64>(env.world(), options, m, n)?,
        ScalarType::F32 => run::<f32>(env.world(), options, m, n)?,
    }
    env.finalize()
}

fn run<T: Scalar>(comm: &Comm, options: &Options, m: GlobalIndex, n: GlobalIndex) -> Result<()> {
    let layout = Layout::from_global(comm, m * n)?;
    let mut builder = MatBuilder::<T>::square(&layout);
    let (minus_one, four) = (-T::one(), T::from_f64(4.0));
    for row in layout.start()..layout.end() {
        let (i, j) = (row / n, row % n);
        if i > 0 {
            builder.add(row, row - n, minus_one)?;
        }
        if i < m - 1 {
            builder.add(row, row + n, minus_one)?;
        }
        if j > 0 {
            builder.add(row, row - 1, minus_one)?;
        }
        if j < n - 1 {
            builder.add(row, row + 1, minus_one)?;
        }
        builder.add(row, row, four)?;
    }
    let a = builder.assemble()?;

    let mut u = Vector::new(&layout);
    u.set(T::one());
    let mut b = Vector::new(&layout);
    a.mult(&u, &mut b)?;

    let mut ksp = Ksp::new(comm);
    ksp.set_rtol(1e-2 / ((m + 1) * (n + 1)) as f64)?
        .set_atol(1e-50)?;
    ksp.set_from_options(options)?;
    let mut x = Vector::new(&layout);
    let info = ksp.solve(&a, &b, &mut x)?;

    x.axpy(-T::one(), &u)?;
    let norm = x.norm(NormType::Two)?.to_f64();
    if comm.rank() == 0 {
        println!(
            "Norm of error {} iterations {}",
            cfmt::fmt_g(norm),
            info.iterations
        );
    }
    Ok(())
}
