//! Checks hypre's BoomerAMG on the 2-D Laplacian: CG converges in a few iterations in double and
//! single precision (with a mixed-precision hypre), setup repeats after the matrix changes, settings are checked, and complex
//! scalars are refused.
//! Run it with any number of processes.

use oxpetsc::boomeramg::{Config, Cycle, Smoother};
use oxpetsc::{
    BoomerAmg, Complex, Env, ErrorKind, GlobalIndex, Ksp, Layout, MatBuilder, NormType, Options,
    RealScalar, Result, Scalar, Vector, ensure,
};

/// The five-point Laplacian on an n by n grid, plus `shift` on the diagonal.
fn laplacian<T: Scalar>(
    layout: &std::sync::Arc<Layout>,
    n: GlobalIndex,
    shift: f64,
) -> Result<oxpetsc::CsrMat<T>> {
    let mut b = MatBuilder::<T>::square(layout);
    for row in layout.start()..layout.end() {
        let (i, j) = (row / n, row % n);
        for (ok, col) in [
            (i > 0, row - n),
            (i < n - 1, row + n),
            (j > 0, row - 1),
            (j < n - 1, row + 1),
        ] {
            if ok {
                b.add(row, col, -T::one())?;
            }
        }
        b.add(row, row, T::from_f64(4.0 + shift))?;
    }
    b.assemble()
}

/// Solves A x = A 1 with CG and BoomerAMG; returns the iterations and the error norm.
fn solve<T: Scalar>(ksp: &mut Ksp<T>, a: &oxpetsc::CsrMat<T>) -> Result<(usize, f64)> {
    let layout = a.rows().clone();
    let mut u = Vector::new(&layout);
    u.set(T::one());
    let mut b = Vector::new(&layout);
    a.mult(&u, &mut b)?;
    let mut x = Vector::new(&layout);
    let info = ksp.solve(a, &b, &mut x)?;
    x.axpy(-T::one(), &u)?;
    let err = x.norm(NormType::Two)?.to_f64();
    Ok((info.iterations, err))
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let comm = env.world();
    let n = 64;
    let layout = Layout::from_global(comm, n * n)?;
    let options = Options::new();
    options.parse_str("-ksp_type cg -ksp_rtol 1e-10 -pc_type boomeramg");

    let mut ksp = Ksp::<f64>::new(comm);
    ksp.set_from_options(&options)?;
    let a = laplacian::<f64>(&layout, n, 0.0)?;
    let (its, err) = solve(&mut ksp, &a)?;
    ensure!(
        its <= 12 && err < 1e-6,
        NotConverged,
        "f64: {its} iterations, error {err:e}"
    );
    // A new matrix sets the preconditioner up again; the shift makes it easier.
    let shifted = laplacian::<f64>(&layout, n, 1.0)?;
    let (its_shifted, err) = solve(&mut ksp, &shifted)?;
    ensure!(
        its_shifted <= its && err < 1e-6,
        NotConverged,
        "shifted: {its_shifted} iterations, error {err:e}"
    );

    // A W-cycle with hybrid Gauss-Seidel, backward after the coarse correction.
    let mut config = Config::default();
    config.cycle = Cycle::W;
    config.smoother = Some(Smoother::HybridGs);
    let mut ksp = Ksp::<f32>::new(comm);
    ksp.set_rtol(1e-5)?.set_pc(Box::new(BoomerAmg::new(config)));
    // hypre in single precision needs a mixed-precision build; without one, f32 is refused.
    let its32 = match solve(&mut ksp, &laplacian::<f32>(&layout, n, 0.0)?) {
        Ok((its32, err)) => {
            ensure!(
                its32 <= 40 && err < 1e-2,
                NotConverged,
                "f32: {its32} iterations, error {err:e}"
            );
            its32
        }
        Err(e) if e.kind() == ErrorKind::Unsupported => 0,
        Err(e) => return Err(e),
    };

    config.cycles = 0;
    let mut ksp = Ksp::<f64>::new(comm);
    ksp.set_pc(Box::new(BoomerAmg::new(config)));
    let r = solve(&mut ksp, &a);
    ensure!(
        matches!(&r, Err(e) if e.kind() == ErrorKind::ArgWrong),
        ArgWrong,
        "zero cycles must be refused"
    );

    let mut ksp = Ksp::<Complex<f64>>::new(comm);
    ksp.set_pc(Box::new(BoomerAmg::default()));
    let r = solve(&mut ksp, &laplacian::<Complex<f64>>(&layout, n, 0.0)?);
    ensure!(
        matches!(&r, Err(e) if e.kind() == ErrorKind::Unsupported),
        ArgWrong,
        "complex scalars must be refused"
    );

    if comm.rank() == 0 {
        println!(
            "hypre-check: ok on {} processes, iterations {its} {its_shifted} {its32} (0: no f32)",
            comm.size()
        );
    }
    env.finalize()
}
