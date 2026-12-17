//! Checks parallel matrix products, grid transfers, and geometric multigrid: interpolation
//! keeps constants, injection undoes it, PtAP agrees with three products, and CG with multigrid
//! converges in a few iterations from a grid hierarchy or from explicit interpolations, with
//! Gauss-Seidel, and with rediscretized coarse operators. Newton with rediscretized coarse
//! Jacobians, by AD or finite differences, agrees with Galerkin ones. Singular Neumann problems
//! converge with their null space, given to the linear solver or by the nonlinear problem.
//! Smoothed aggregation solves in the same iterations on any number of processes as on one, and
//! uses a near-null space for systems. Run it with any number of processes.

use oxpetsc::mg::{CoarseOperators, Config, Cycle, Smoother};
use oxpetsc::{
    Boundary, CsrMat, Da, DaBuilder, Env, ErrorKind, GridResidual, Hierarchy, Ksp, Layout,
    MatBuilder, Mg, NonlinearProblem, NormType, NullSpace, Options, Patch, PointFunction, Result,
    Scalar, Snes, Vector, ensure,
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
    let x = indexed(coarse.layout(), |r| (0.37 * r).sin() + 1.0);
    p.mult(&x, &mut y)?;
    let mut back = coarse.global_vector();
    fine.injection::<f64>(&coarse)?.mult(&y, &mut back)?;
    ensure!(
        back.as_slice() == x.as_slice(),
        NotConverged,
        "{name}: injection does not undo interpolation"
    );

    let a = banded(fine.layout())?;
    let pap = a.ptap(&p)?;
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

/// The five-point Laplacian with Neumann conditions: the constants are its null space.
fn neumann(da: &Da) -> Result<CsrMat<f64>> {
    let (mx, my) = (da.mx(), da.my());
    let mut b = MatBuilder::<f64>::square(da.layout());
    let r = da.owned();
    for j in r.ys..r.ye {
        for i in r.xs..r.xe {
            let row = da.global_index((i, j), 0);
            for (p, q) in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] {
                if (0..mx).contains(&p) && (0..my).contains(&q) {
                    b.add(row, da.global_index((p, q), 0), -1.0)?;
                    b.add(row, row, 1.0)?;
                }
            }
        }
    }
    b.assemble()
}

/// Solves the Neumann problem A x = A u + c 1, with the constants removed from the right side
/// when `c` is not zero; returns the iterations. x is u less its mean.
fn solve_singular(ksp: &mut Ksp<f64>, a: &CsrMat<f64>, c: f64) -> Result<usize> {
    let constants = NullSpace::constant(a.rows());
    let mut u = indexed(a.rows(), |r| (0.01 * r).cos());
    let mut b = Vector::new(a.rows());
    a.mult(&u, &mut b)?;
    b.axpy(c, &indexed(a.rows(), |_| 1.0))?;
    if c != 0.0 {
        ksp.set_transpose_null_space(Some(constants.clone()));
    }
    let mut x = Vector::new(a.rows());
    let info = ksp.solve(a, &b, &mut x)?;
    ensure!(info.reason.converged(), NotConverged, "{:?}", info.reason);
    constants.remove(&mut u)?;
    let err = rel_diff(&x, &u)?;
    ensure!(err < 1e-6, NotConverged, "error {err:e}");
    Ok(info.iterations)
}

/// The linear Neumann problem F(x) = A x - b as a nonlinear problem with its null space.
struct Singular {
    a: CsrMat<f64>,
    b: Vector<f64>,
    da: Arc<Da>,
}

impl NonlinearProblem<f64> for Singular {
    fn layout(&self) -> &Arc<Layout> {
        self.a.rows()
    }

    fn residual(&self, x: &Vector<f64>, f: &mut Vector<f64>) -> Result<()> {
        self.a.mult(x, f)?;
        f.axpy(-1.0, &self.b)
    }

    fn matrix(&self) -> Option<&CsrMat<f64>> {
        Some(&self.a)
    }

    fn jacobian(&mut self, _: &Vector<f64>) -> Result<()> {
        Ok(())
    }

    fn hierarchy(&self) -> Option<Arc<dyn Hierarchy<f64>>> {
        Some(self.da.clone())
    }

    fn null_space(&self) -> Option<NullSpace<f64>> {
        Some(NullSpace::constant(self.a.rows()))
    }
}

/// The five-point Laplacian on an `m` by `m` grid numbered row by row, so its numbering does not
/// depend on the processes; `dof` copies interleaved, uncoupled or, with `coupled`, its
/// Kronecker product with `[2 -1; -1 2]`; Dirichlet rows held to the diagonal on the
/// boundary, symmetrically.
fn grid_laplacian(comm: &oxpetsc::Comm, m: i64, dof: i64, coupled: bool) -> Result<CsrMat<f64>> {
    // Whole points on each process, as grids and meshes have.
    let points = Layout::from_global(comm, m * m)?;
    let layout = Layout::from_local(comm, points.local_size() * dof as usize)?;
    let mut b = MatBuilder::<f64>::square(&layout);
    let boundary = |i: i64, j: i64| i == 0 || j == 0 || i == m - 1 || j == m - 1;
    let comps = |c: i64| {
        (0..dof).filter_map(move |d| match (coupled, c == d) {
            (_, true) => Some((d, if coupled { 2.0 } else { 1.0 })),
            (true, false) => Some((d, -1.0)),
            (false, false) => None,
        })
    };
    for row in layout.start()..layout.end() {
        let (point, c) = (row / dof, row % dof);
        let (i, j) = (point % m, point / m);
        for (d, k) in comps(c) {
            b.add(row, point * dof + d, 4.0 * k)?;
        }
        if boundary(i, j) {
            continue;
        }
        for (p, q) in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] {
            if !boundary(p, q) {
                for (d, k) in comps(c) {
                    b.add(row, (q * m + p) * dof + d, -k)?;
                }
            }
        }
    }
    b.assemble()
}

/// A graph Laplacian on an `m` by `m` grid numbered row by row, each point coupled to the 24
/// others of its 5 by 5 neighborhood, Dirichlet rows held to the diagonal on the boundary.
fn wide_laplacian(comm: &oxpetsc::Comm, m: i64) -> Result<CsrMat<f64>> {
    let layout = Layout::from_global(comm, m * m)?;
    let mut b = MatBuilder::<f64>::square(&layout);
    let boundary = |i: i64, j: i64| i <= 0 || j <= 0 || i >= m - 1 || j >= m - 1;
    for row in layout.start()..layout.end() {
        let (i, j) = (row % m, row / m);
        b.add(row, row, 24.0)?;
        if boundary(i, j) {
            continue;
        }
        for (di, dj) in (-2..=2).flat_map(|a| (-2..=2).map(move |b| (a, b))) {
            if (di, dj) != (0, 0) && !boundary(i + di, j + dj) {
                b.add(row, (j + dj) * m + i + di, -1.0)?;
            }
        }
    }
    b.assemble()
}

/// Solves `A x = A u` with CG and smoothed aggregation; returns the iterations and the final
/// residual norm.
fn solve_sa(a: &CsrMat<f64>, near: Option<NullSpace<f64>>) -> Result<(usize, f64)> {
    let options = Options::new();
    options.parse_str("-ksp_type cg -ksp_rtol 1e-10 -pc_type sa");
    let mut ksp = Ksp::<f64>::new(a.comm());
    ksp.set_from_options(&options)?;
    ksp.set_near_null_space(near);
    let u = indexed(a.rows(), |r| (0.01 * r).cos());
    let mut b = Vector::new(a.rows());
    a.mult(&u, &mut b)?;
    let mut x = Vector::new(a.rows());
    let info = ksp.solve(a, &b, &mut x)?;
    ensure!(info.reason.converged(), NotConverged, "{:?}", info.reason);
    let err = rel_diff(&x, &u)?;
    ensure!(
        err < 1e-6,
        NotConverged,
        "smoothed aggregation: error {err:e}"
    );
    Ok((info.iterations, info.residual_norm))
}

/// The Bratu problem `-lap(u) = exp(u)` scaled by the cell area, zero on the boundary, with
/// the spacing from the patch.
struct Bratu;

impl PointFunction<1> for Bratu {
    fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
        let (i, j, mx, my) = (x.i(), x.j(), x.mx(), x.my());
        let [u] = x[(0, 0)];
        if i == 0 || j == 0 || i == mx - 1 || j == my - 1 {
            return [u];
        }
        let (hx, hy) = (1.0 / (mx - 1) as f64, 1.0 / (my - 1) as f64);
        let (sx, sy) = (S::from_f64(hy / hx), S::from_f64(hx / hy));
        let two = S::from_f64(2.0);
        let uxx = (two * u - x[(-1, 0)][0] - x[(1, 0)][0]) * sx;
        let uyy = (two * u - x[(0, -1)][0] - x[(0, 1)][0]) * sy;
        [uxx + uyy - S::from_f64(hx * hy) * u.exp()]
    }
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

    // Each coarse grid's own Laplacian.
    let mut config = Config::default();
    config.coarse_operators = CoarseOperators::Rediscretize;
    let mut mg = Mg::new(config);
    mg.set_hierarchy(da.clone());
    mg.set_operators(vec![
        laplacian(&grids[1].coarsen()?)?,
        laplacian(&grids[1])?,
        laplacian(&grids[0])?,
    ]);
    let mut ksp = Ksp::<f64>::new(comm);
    ksp.set_type(oxpetsc::KspType::Cg)
        .set_rtol(1e-10)?
        .set_pc(Box::new(mg));
    let its_re = solve(&mut ksp, &a)?;
    ensure!(
        its_re <= 16,
        NotConverged,
        "rediscretized: {its_re} iterations"
    );

    // States restricted by injection, or by scaled restriction without a hierarchy, keep
    // constants.
    let mut states = Vec::new();
    let ones = indexed(da.layout(), |_| 1.0);
    let mut mg = Mg::<f64>::new(Config::default());
    mg.set_hierarchy(da.clone());
    mg.restrict_state(&ones, &mut states)?;
    let mut mg = Mg::<f64>::new(Config::default());
    mg.set_interpolations(vec![da.interpolation(&grids[0])?]);
    let mut more = Vec::new();
    mg.restrict_state(&ones, &mut more)?;
    for s in states.iter().chain(&more) {
        let err = rel_diff(s, &indexed(s.layout(), |_| 1.0))?;
        ensure!(
            err < 1e-14,
            NotConverged,
            "restricted constant differs by {err:e}"
        );
    }

    // Newton with coarse Jacobians of the same function, by AD or finite differences, agrees
    // with Galerkin ones.
    let bratu = DaBuilder::new_2d(comm, 5, 5).refine(2, [2; 3]).build()?;
    let newton = |coarse: &str| -> Result<Vector<f64>> {
        let options = Options::new();
        options.parse_str(&format!(
            "-snes_rtol 1e-12 -ksp_rtol 1e-12 -pc_type mg -mg_coarse_operators {coarse}"
        ));
        let mut snes = Snes::<f64>::new(comm);
        snes.set_from_options(&options)?;
        let mut x = bratu.global_vector();
        let info = snes.solve(&mut GridResidual::new(&bratu, &Bratu)?, &mut x)?;
        ensure!(info.reason.converged(), NotConverged, "Bratu with {coarse}");
        Ok(x)
    };
    let galerkin = newton("galerkin")?;
    for coarse in ["rediscretize", "rediscretize -snes_jacobian fd"] {
        let err = rel_diff(&newton(coarse)?, &galerkin)?;
        ensure!(
            err < 1e-9,
            NotConverged,
            "Bratu with {coarse} differs by {err:e}"
        );
    }

    // Neumann conditions: the constants are removed in the finest smoother and border the
    // coarse LU, as constants or as a vector, and from an inconsistent right side.
    let a = neumann(&da)?;
    let residual = NullSpace::constant(da.layout()).residual(&a)?;
    ensure!(residual < 1e-14, NotConverged, "A 1 = {residual:e}");
    let options = Options::new();
    options.parse_str("-ksp_type cg -ksp_rtol 1e-10 -pc_type mg");
    let ones = indexed(da.layout(), |_| 1.0);
    for space in [
        NullSpace::constant(da.layout()),
        NullSpace::new(da.layout(), false, vec![ones])?,
    ] {
        for c in [0.0, 0.5] {
            let mut ksp = Ksp::<f64>::new(comm);
            ksp.set_hierarchy(da.clone())?.set_from_options(&options)?;
            ksp.set_null_space(Some(space.clone()));
            let its = solve_singular(&mut ksp, &a, c)?;
            ensure!(its <= 12, NotConverged, "Neumann: {its} iterations");
        }
    }
    // Rediscretized: each level removes the constants.
    let mut config = Config::default();
    config.coarse_operators = CoarseOperators::Rediscretize;
    let mut mg = Mg::new(config);
    mg.set_hierarchy(da.clone());
    mg.set_operators(vec![
        neumann(&grids[1].coarsen()?)?,
        neumann(&grids[1])?,
        neumann(&grids[0])?,
    ]);
    let mut ksp = Ksp::<f64>::new(comm);
    ksp.set_type(oxpetsc::KspType::Cg)
        .set_rtol(1e-10)?
        .set_pc(Box::new(mg))
        .set_null_space(Some(NullSpace::constant(da.layout())));
    let its_re = solve_singular(&mut ksp, &a, 0.0)?;
    ensure!(
        its_re <= 16,
        NotConverged,
        "Neumann rediscretized: {its_re} iterations"
    );
    // Newton takes the null space from the problem.
    let mut b = Vector::new(a.rows());
    a.mult(&indexed(a.rows(), |r| (0.01 * r).sin()), &mut b)?;
    let mut problem = Singular {
        a,
        b,
        da: da.clone(),
    };
    let options = Options::new();
    options.parse_str("-snes_rtol 1e-10 -ksp_type cg -ksp_rtol 1e-12 -pc_type mg");
    let mut snes = Snes::<f64>::new(comm);
    snes.set_from_options(&options)?;
    let mut x = da.global_vector();
    let info = snes.solve(&mut problem, &mut x)?;
    ensure!(
        info.reason.converged() && snes.ksp().null_space().is_some(),
        NotConverged,
        "Newton on the Neumann problem: {:?}",
        info.reason
    );

    // Smoothed aggregation: the same hierarchy on these processes as on one, so the same
    // iterations and residual to roundoff.
    let a = grid_laplacian(comm, 80, 1, false)?;
    let (its_sa, res) = solve_sa(&a, None)?;
    let serial = grid_laplacian(&oxpetsc::Comm::serial(), 80, 1, false)?;
    let (its_one, res_one) = solve_sa(&serial, None)?;
    ensure!(
        its_sa == its_one && (res - res_one).abs() <= 1e-6 * res_one,
        NotConverged,
        "smoothed aggregation: {its_sa} iterations, residual {res:e}; on one process \
         {its_one}, {res_one:e}"
    );
    ensure!(
        its_sa <= 15,
        NotConverged,
        "smoothed aggregation: {its_sa} iterations"
    );
    // Two uncoupled components: the constants of each as the near-null space keep the
    // iterations of one.
    let a2 = grid_laplacian(comm, 80, 2, false)?;
    let components = (0..2)
        .map(|c| indexed(a2.rows(), |r| if r as i64 % 2 == c { 1.0 } else { 0.0 }))
        .collect();
    let near = NullSpace::new(a2.rows(), false, components)?;
    let (its2, _) = solve_sa(&a2, Some(near))?;
    ensure!(
        its2 <= its_sa + 1,
        NotConverged,
        "two components: {its2} iterations, one: {its_sa}"
    );
    // Coupled components: each aggregate's basis has two columns with equal norms, which must
    // not turn with roundoff, so the hierarchy is again the one on one process. Point-block
    // smoothing keeps the iterations of one component (point Jacobi takes twice as many).
    let coupled = |comm: &oxpetsc::Comm| -> Result<(usize, f64)> {
        let a = grid_laplacian(comm, 80, 2, true)?;
        let components = (0..2)
            .map(|c| indexed(a.rows(), |r| if r as i64 % 2 == c { 1.0 } else { 0.0 }))
            .collect();
        solve_sa(&a, Some(NullSpace::new(a.rows(), false, components)?))
    };
    let ((its_c, res_c), (its_c1, res_c1)) = (coupled(comm)?, coupled(&oxpetsc::Comm::serial())?);
    ensure!(
        its_c == its_c1 && (res_c - res_c1).abs() <= 1e-6 * res_c1 && its_c <= 15,
        NotConverged,
        "coupled components: {its_c} iterations, residual {res_c:e}; on one process \
         {its_c1}, {res_c1:e}"
    );
    // A wide stencil aggregates the finest level at distance 4, again as on one process.
    let (its_w4, res_w4) = solve_sa(&wide_laplacian(comm, 80)?, None)?;
    let (its_w1, res_w1) = solve_sa(&wide_laplacian(&oxpetsc::Comm::serial(), 80)?, None)?;
    ensure!(
        its_w4 == its_w1 && (res_w4 - res_w1).abs() <= 1e-6 * res_w1 && its_w4 <= 20,
        NotConverged,
        "wide stencil: {its_w4} iterations, residual {res_w4:e}; on one process \
         {its_w1}, {res_w1:e}"
    );
    // A Neumann problem: the null space joins the near-null space and borders the coarse LU.
    let mut ksp = Ksp::<f64>::new(comm);
    let options = Options::new();
    options.parse_str("-ksp_type cg -ksp_rtol 1e-10 -pc_type sa");
    ksp.set_from_options(&options)?;
    ksp.set_null_space(Some(NullSpace::constant(da.layout())));
    let its_neu = solve_singular(&mut ksp, &neumann(&da)?, 0.5)?;
    ensure!(
        its_neu <= 15,
        NotConverged,
        "Neumann with sa: {its_neu} iterations"
    );

    // Da numbers points by process, so its_neu may change with the process count; it is not
    // printed.
    if comm.rank() == 0 {
        println!(
            "mg-check: ok on {} processes, iterations {its} {its_w}, smoothed aggregation \
             {its_sa} {its2} {its_c} {its_w4}",
            comm.size()
        );
    }
    env.finalize()
}
