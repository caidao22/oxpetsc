//! Checks parallel matrix products, grid interpolation, and geometric multigrid: interpolation
//! keeps constants, PtAP agrees with three products, and CG with multigrid converges in a few
//! iterations from a grid hierarchy or from explicit interpolations, and with Gauss-Seidel.
//! Run it with any number of processes.

use oxpetsc::mg::{Config, Cycle, Smoother};
use oxpetsc::{
    Boundary, CsrMat, Da, DaBuilder, Env, ErrorKind, Ksp, MatBuilder, Mg, NormType, Options,
    Result, Vector, ensure,
};
use std::sync::Arc;

/// A vector with entry `r` equal to `f(r)` for global index `r`.
fn indexed(layout: &Arc<oxpetsc::Layout>, f: impl Fn(f64) -> f64) -> Vector<f64> {
    let mut v = Vector::new(layout);
    let start = layout.start();
    for (k, x) in v.as_mut_slice().iter_mut().enumerate() {
        *x = f((start + k as oxpetsc::GlobalIndex) as f64);
    }
    v
}

/// `|a - b| / |b|`.
fn rel_diff(a: &Vector<f64>, b: &Vector<f64>) -> Result<f64> {
    let mut d = a.clone();
    d.axpy(-1.0, b)?;
    Ok(d.norm(NormType::Two)? / b.norm(NormType::Two)?)
}

/// A banded matrix whose columns reach rows on other processes.
fn banded(layout: &Arc<oxpetsc::Layout>) -> Result<CsrMat<f64>> {
    let n = layout.global_size();
    let mut b = MatBuilder::<f64>::square(layout);
    for row in layout.start()..layout.end() {
        for (off, v) in [(-7, -0.5), (-1, -1.0), (0, 3.0), (1, -1.25), (7, -0.25)] {
            let col = row + off;
            if (0..n).contains(&col) {
                b.add(row, col, v + 0.01 * row as f64)?;
            }
        }
    }
    b.assemble()
}

/// Interpolation from `fine.coarsen()` keeps constants, and PtAP agrees with P^T (A (P x)).
fn check_transfer(fine: &Da, name: &str) -> Result<()> {
    let coarse = fine.coarsen()?;
    let p = fine.interpolation::<f64>(&coarse)?;
    let ones_c = indexed(coarse.layout(), |_| 1.0);
    let mut y = fine.global_vector::<f64>();
    p.mult(&ones_c, &mut y)?;
    let ones = indexed(fine.layout(), |_| 1.0);
    let err = rel_diff(&y, &ones)?;
    ensure!(err < 1e-14, NotConverged, "{name}: P 1 differs by {err:e}");

    let a = banded(fine.layout())?;
    let pap = a.ptap(&p)?;
    let x = indexed(coarse.layout(), |r| (0.37 * r).sin() + 1.0);
    let (mut px, mut apx) = (fine.global_vector(), fine.global_vector());
    p.mult(&x, &mut px)?;
    a.mult(&px, &mut apx)?;
    let (mut want, mut got) = (coarse.global_vector(), coarse.global_vector());
    p.transpose()?.mult(&apx, &mut want)?;
    pap.mult(&x, &mut got)?;
    let err = rel_diff(&got, &want)?;
    ensure!(err < 1e-13, NotConverged, "{name}: PtAP differs by {err:e}");
    Ok(())
}

/// The five-point Laplacian on a 2-D grid, symmetric, with Dirichlet rows on the boundary.
fn laplacian(da: &Da) -> Result<CsrMat<f64>> {
    let (mx, my) = (da.mx(), da.my());
    let boundary = |i, j| i == 0 || j == 0 || i == mx - 1 || j == my - 1;
    let mut b = MatBuilder::<f64>::square(da.layout());
    let r = da.owned();
    for j in r.ys..r.ye {
        for i in r.xs..r.xe {
            let row = da.global_index((i, j), 0);
            b.add(row, row, 4.0)?;
            if boundary(i, j) {
                continue;
            }
            for (p, q) in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] {
                if !boundary(p, q) {
                    b.add(row, da.global_index((p, q), 0), -1.0)?;
                }
            }
        }
    }
    b.assemble()
}

/// Solves A x = A u for a smooth u with CG; returns the iterations.
fn solve(ksp: &mut Ksp<f64>, a: &CsrMat<f64>) -> Result<usize> {
    let u = indexed(a.rows(), |r| (0.01 * r).cos());
    let mut b = Vector::new(a.rows());
    a.mult(&u, &mut b)?;
    let mut x = Vector::new(a.rows());
    let info = ksp.solve(a, &b, &mut x)?;
    let err = rel_diff(&x, &u)?;
    ensure!(err < 1e-6, NotConverged, "error {err:e}");
    Ok(info.iterations)
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let comm = env.world();

    check_transfer(&DaBuilder::new_1d(comm, 33).build()?, "1-D")?;
    check_transfer(&DaBuilder::new_2d(comm, 17, 9).dof(2).build()?, "2-D dof 2")?;
    let periodic = [Boundary::Periodic, Boundary::None];
    check_transfer(
        &DaBuilder::new_2d(comm, 16, 9).boundary(&periodic).build()?,
        "periodic",
    )?;
    check_transfer(&DaBuilder::new_3d(comm, 9, 9, 9).build()?, "3-D")?;
    let coarse3 = DaBuilder::new_3d(comm, 3, 3, 5).build()?;
    let fine3 = DaBuilder::new_3d(comm, 3, 3, 5)
        .refine(1, [3, 2, 2])
        .build()?;
    check_transfer(&fine3, "3-D ratios 3 2 2")?;
    ensure!(
        fine3.coarsen()?.mz() == coarse3.mz(),
        NotConverged,
        "coarsened size"
    );

    let fine = DaBuilder::new_1d(comm, 9).build()?;
    let r = fine.interpolation::<f64>(&DaBuilder::new_1d(comm, 4).build()?);
    ensure!(
        matches!(&r, Err(e) if e.kind() == ErrorKind::Incompatible),
        ArgWrong,
        "9 points over 4 must be refused"
    );

    let da = Arc::new(DaBuilder::new_2d(comm, 9, 9).refine(3, [2; 3]).build()?);
    let a = laplacian(&da)?;
    let options = Options::new();
    options.parse_str("-ksp_type cg -ksp_rtol 1e-10 -pc_type mg");
    let mut ksp = Ksp::<f64>::new(comm);
    ksp.set_hierarchy(da.clone())?.set_from_options(&options)?;
    let its = solve(&mut ksp, &a)?;
    ensure!(its <= 12, NotConverged, "V-cycle: {its} iterations");

    // The same hierarchy from explicit interpolations, coarsest first, with a W-cycle.
    let mut grids = vec![da.coarsen()?];
    grids.push(grids[0].coarsen()?);
    let interpolations = vec![
        grids[0].interpolation(&grids[1])?,
        da.interpolation(&grids[0])?,
    ];
    let mut config = Config::default();
    config.cycle = Cycle::W;
    let mut mg = Mg::new(config);
    mg.set_interpolations(interpolations);
    let mut ksp = Ksp::<f64>::new(comm);
    ksp.set_rtol(1e-10)?.set_pc(Box::new(mg));
    let its_w = solve(&mut ksp, &a)?;
    ensure!(its_w <= its, NotConverged, "W-cycle: {its_w} iterations");

    // Gauss-Seidel sweeps are local to each process, so iterations depend on their number.
    let mut config = Config::default();
    config.smoother = Smoother::GaussSeidel;
    let mut mg = Mg::new(config);
    mg.set_hierarchy(da.clone());
    let mut ksp = Ksp::<f64>::new(comm);
    ksp.set_type(oxpetsc::KspType::Cg)
        .set_rtol(1e-10)?
        .set_pc(Box::new(mg));
    let its_gs = solve(&mut ksp, &a)?;
    ensure!(
        its_gs <= 12,
        NotConverged,
        "Gauss-Seidel: {its_gs} iterations"
    );

    if comm.rank() == 0 {
        println!(
            "mg-check: ok on {} processes, iterations {its} {its_w}",
            comm.size()
        );
    }
    env.finalize()
}
