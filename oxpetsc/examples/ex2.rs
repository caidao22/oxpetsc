//! Solves the 2-D Laplacian with the five-point stencil in parallel, as PETSc's
//! src/ksp/ksp/tutorials/ex2.c. The exact solution is all ones.
//!
//! Options: -m and -n set the grid (default 8 by 7), -scalar (f64|f32) the scalar type, and the
//! solver reads the -ksp_ and -pc_ options. For example:
//!
//!   mpiexec -n 2 ex2 -m 32 -n 32 -ksp_type cg -pc_precision single -ksp_monitor

use oxpetsc::{
    Comm, Env, GlobalIndex, Ksp, Layout, MatBuilder, MemSpace, NormType, Options, RealScalar,
    Result, Scalar, Vector, cfmt, ensure,
};

#[derive(Clone, Copy, PartialEq)]
enum ScalarType {
    F64,
    F32,
}

oxpetsc::option_choices!(ScalarType {
    "f64" => ScalarType::F64,
    "f32" => ScalarType::F32,
});

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    options.section("ex2");
    let m: GlobalIndex = options.read("m", 8, "grid points in x")?;
    let n: GlobalIndex = options.read("n", 7, "grid points in y")?;
    ensure!(m > 0 && n > 0, Options, "-m and -n must be positive");
    match options.read("scalar", ScalarType::F64, "scalar type")? {
        ScalarType::F64 => run::<f64>(env.world(), options, m, n)?,
        ScalarType::F32 => run::<f32>(env.world(), options, m, n)?,
    }
    env.finalize()
}

fn run<T: Scalar>(comm: &Comm, options: &Options, m: GlobalIndex, n: GlobalIndex) -> Result<()> {
    options.section("Vectors (Vec)");
    let space = MemSpace::read(options, MemSpace::Host)?;
    let layout = Layout::from_global(comm, m * n)?.in_space(space);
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
