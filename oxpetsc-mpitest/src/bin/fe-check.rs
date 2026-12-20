//! Checks finite elements on distributed meshes of simplices, quadrilaterals, and hexahedra: AD
//! Jacobians against AD products and colored finite differences, and a solve, with constraints on
//! the whole boundary or on some components and boundary terms; p-multigrid on degree 2; Stokes
//! flow with field splits; and time steps with their gradients, Hessian products, and tangents,
//! with the gradients against central differences. Prints norms that must not depend on the
//! number of processes. Run it with any number of processes.

use oxpetsc::{
    CellType, Env, FacetPoint, FdColoring, FeCost, FeModel, FeOde, FeResidual, FeTerms,
    FeTimeModel, HessianProduct, Integrands, Mesh, NonlinearProblem, NormType, Options, Params,
    QuadPoint, Result, Scalar, Snes, Space, SpaceBuilder, Ts, Vector,
};

/// `C` coupled components: f0 = u_c^3 + u_0 u_c + sin(x . 1), f1 = (1 + u_c^2) grad u_c +
/// u_0 grad u_{c+1}.
struct Nonlinear;
impl<const C: usize, const D: usize> FeModel<C, D> for Nonlinear {
    fn eval<S: Scalar>(&self, p: &QuadPoint<S, C, D>, r: &mut Integrands<S, C, D>) {
        let s = p.x.iter().fold(S::zero(), |a, &x| a + x).sin();
        for c in 0..C {
            let u = p.u[c];
            r.f0[c] = u * u * u + p.u[0] * u + s;
            for d in 0..D {
                r.f1[c][d] = (S::one() + u * u) * p.grad[c][d] + p.u[0] * p.grad[(c + 1) % C][d];
            }
        }
    }
    fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; D]) -> [S; C] {
        std::array::from_fn(|c| x[0] + S::from_f64(c as f64))
    }
    // f0 = u_c^2 n_0 + x . n, f1 = u_c n.
    fn boundary<S: Scalar>(
        &self,
        _group: &str,
        p: &FacetPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) {
        let xn = (0..D).fold(S::zero(), |a, d| a + p.x[d] * p.n[d]);
        for c in 0..C {
            r.f0[c] = p.u[c] * p.u[c] * p.n[0] + xn;
            r.f1[c] = p.n.map(|n| p.u[c] * n);
        }
    }
}

/// Returns the norms of F(u), J a, and the solution for one space: constrained on the whole
/// boundary, or for the box, on some components of two sides with boundary terms on two.
fn check<const C: usize, const D: usize>(
    mesh: &Mesh,
    degree: usize,
    box_sides: bool,
) -> Result<[f64; 3]> {
    let builder = SpaceBuilder::new(mesh).degree(degree).components(C);
    let space = if box_sides {
        builder
            .dirichlet_components("left", &[0])
            .dirichlet_components("bottom", &[C - 1])
            .natural("right")
            .natural("bottom")
    } else {
        builder.dirichlet_boundary()
    }
    .build()?;
    let mut p: FeResidual<f64, _, C, D> = FeResidual::new(&space, &Nonlinear)?;
    let wave = |x: &[f64], s: f64| -> Vec<f64> {
        (0..C)
            .map(|c| 0.5 + 0.3 * (s * x.iter().sum::<f64>() + c as f64).sin())
            .collect()
    };
    let (mut u, mut a) = (space.global_vector(), space.global_vector());
    space.interpolate(|x| wave(x, 1.3), &mut u)?;
    space.interpolate(|x| wave(x, 2.1), &mut a)?;
    let mut f = space.global_vector();
    p.residual(&u, &mut f)?;
    p.jacobian(&u)?;
    let j = p.matrix().expect("the jacobian fills the matrix");
    let (mut ja, mut prod) = (space.global_vector(), space.global_vector());
    j.mult(&a, &mut ja)?;
    p.product(&u, &a, &mut prod)?;
    let scale = ja.norm(NormType::Infinity)?;
    prod.axpy(-1.0, &ja)?;
    assert!(prod.norm(NormType::Infinity)? <= 1e-12 * scale);
    // Colored finite differences give the same matrix.
    let colors = p.coloring().expect("the matrix exists");
    let mut fd = FdColoring::new(j.clone(), &colors)?;
    fd.compute(&mut |x, y| p.residual(x, y), &u, &f)?;
    let mut fda = space.global_vector();
    fd.matrix().mult(&a, &mut fda)?;
    fda.axpy(-1.0, &ja)?;
    assert!(fda.norm(NormType::Infinity)? <= 1e-6 * scale);
    // A solve from the interpolant.
    let mut snes = Snes::new(mesh.comm());
    snes.set_tolerances(1e-12, 1e-10, 1e-12)?;
    let info = snes.solve(&mut p, &mut u)?;
    assert!(info.reason.converged(), "{info:?}");
    Ok([
        f.norm(NormType::Two)?,
        ja.norm(NormType::Two)?,
        u.norm(NormType::Two)?,
    ])
}

/// p-multigrid on degree 2 with `C` components: degree 1 below, then smoothed aggregation
/// once degree 1 has more than 1000 rows. Returns the solution's norm, after checking it against
/// the default solver's, and the levels and iterations. The coarsest level's LU needs faer.
#[cfg(feature = "faer")]
fn mg_check<const C: usize>(mesh: &Mesh) -> Result<f64> {
    let space = SpaceBuilder::new(mesh)
        .degree(2)
        .components(C)
        .dirichlet_boundary()
        .build()?;
    let mut p: FeResidual<f64, _, C, 2> = FeResidual::new(&space, &Nonlinear)?;
    let solve = |p: &mut FeResidual<f64, _, C, 2>, opts: &str| -> Result<_> {
        let mut u = space.global_vector();
        space.interpolate(|x| vec![0.5 + 0.3 * x[0]; C], &mut u)?;
        let options = Options::new();
        options.parse_str(opts);
        let mut snes = Snes::new(mesh.comm());
        snes.set_from_options(&options)?;
        snes.set_tolerances(1e-12, 1e-10, 1e-12)?;
        let info = snes.solve(p, &mut u)?;
        assert!(info.reason.converged(), "{opts}: {info:?}");
        Ok((u.norm(NormType::Two)?, info, snes))
    };
    let (reference, _, _) = solve(&mut p, "-ksp_rtol 1e-10")?;
    let (norm, info, snes) = solve(&mut p, "-ksp_type gmres -ksp_rtol 1e-10 -pc_type mg")?;
    let rows = snes.ksp().mg().expect("multigrid").level_rows();
    assert!(rows.len() >= 3 && rows[1] > 1000, "levels {rows:?}");
    assert!(
        info.linear_iterations <= 12 * info.iterations,
        "{info:?} on levels {rows:?}"
    );
    assert!(
        (norm - reference).abs() <= 1e-9 * norm,
        "{norm} against {reference}"
    );
    // -mg_levels caps the levels, aggregation's included.
    for levels in [2, 3] {
        let opts = format!("-ksp_type gmres -ksp_rtol 1e-10 -pc_type mg -mg_levels {levels}");
        let (capped, _, snes) = solve(&mut p, &opts)?;
        let rows = snes.ksp().mg().expect("multigrid").level_rows();
        assert_eq!(rows.len(), levels, "{opts}: levels {rows:?}");
        assert!(
            (capped - reference).abs() <= 1e-9 * capped,
            "{opts}: {capped} against {reference}"
        );
    }
    Ok(norm)
}

/// Stokes flow with the quadratic velocity and linear pressure of PETSc's SNES ex62: u = (x^2 +
/// y^2, 2x^2 - 2xy), p = x + y - 1. The preconditioner matrix has the pressure mass matrix.
struct Stokes;
impl FeModel<3, 2> for Stokes {
    fn eval_preconditioner<S: Scalar>(
        &self,
        p: &QuadPoint<S, 3, 2>,
        r: &mut Integrands<S, 3, 2>,
    ) -> bool {
        for c in 0..2 {
            for d in 0..2 {
                r.f1[c][d] = p.grad[c][d] + p.grad[d][c];
            }
        }
        r.f0[2] = p.u[2];
        true
    }
    fn eval<S: Scalar>(&self, p: &QuadPoint<S, 3, 2>, r: &mut Integrands<S, 3, 2>) {
        for c in 0..2 {
            r.f0[c] = S::from_f64(3.0);
            for d in 0..2 {
                r.f1[c][d] = p.grad[c][d] + p.grad[d][c];
            }
            r.f1[c][c] -= p.u[2];
        }
        r.f0[2] = -(p.grad[0][0] + p.grad[1][1]);
    }
    fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; 2]) -> [S; 3] {
        let (a, b) = (x[0], x[1]);
        let two = S::from_f64(2.0);
        [a * a + b * b, two * a * a - two * a * b, S::zero()]
    }
}

/// Taylor-Hood elements with Schur field splits on distributed fields: the velocity is exact,
/// and with exact block solves the full factorization takes one iteration, the lower two.
fn stokes_check(mesh: &Mesh) -> Result<()> {
    let space = SpaceBuilder::new(mesh)
        .field("velocity", 2, 2)
        .field("pressure", 1, 1)
        .dirichlet_boundary_components(&[0, 1])
        .build()?;
    let mut p: FeResidual<f64, _, 3, 2> = FeResidual::new(&space, &Stokes)?;
    p.set_constant_null_space("pressure")?;
    let schur = "-ksp_type fgmres -ksp_rtol 1e-11 -pc_type fieldsplit -pc_use_amat \
                 -pc_fieldsplit_type schur -pc_fieldsplit_off_diag_use_amat \
                 -fieldsplit_velocity_ksp_type gmres -fieldsplit_velocity_ksp_rtol 1e-13 \
                 -fieldsplit_velocity_pc_type jacobi -fieldsplit_velocity_ksp_gmres_restart 200 \
                 -fieldsplit_pressure_ksp_rtol 1e-13 -fieldsplit_pressure_pc_type jacobi";
    for (fact, its) in [("full", 1), ("lower", 2)] {
        let options = Options::new();
        options.parse_str(&format!("{schur} -pc_fieldsplit_schur_fact_type {fact}"));
        let mut snes = Snes::new(mesh.comm());
        snes.set_from_options(&options)?;
        snes.set_tolerances(1e-14, 1e-9, 1e-14)?;
        let mut u = space.global_vector();
        let info = snes.solve(&mut p, &mut u)?;
        assert!(info.reason.converged(), "{fact}: {info:?}");
        assert_eq!(
            info.linear_iterations,
            its * info.iterations,
            "{fact}: {info:?}"
        );
        let errors = p.l2_field_errors(&u, |x| {
            vec![x[0] * x[0] + x[1] * x[1], 2.0 * x[0] * (x[0] - x[1]), 0.0]
        })?;
        assert!(errors[0] < 1e-9, "{fact}: {errors:?}");
    }
    Ok(())
}

/// A Brusselator with diffusion, `p = [a, b]`: nonlinear mass, diffusion, reaction, boundary
/// terms, and Dirichlet values that move with time and `a`.
struct Bruss;
impl FeTimeModel<2, 2> for Bruss {
    fn eval<S: Scalar>(
        &self,
        _t: f64,
        q: &QuadPoint<S, 2, 2>,
        p: &Params<S>,
        eq: &mut FeTerms<S, 2, 2>,
    ) {
        let c = S::from_f64;
        let [u, v] = q.u;
        let (a, b) = (p.global(0), p.global(1));
        let k0 = c(0.05) * (S::one() + u * u);
        eq.stiff.f1 = [q.grad[0].map(|g| -k0 * g), q.grad[1].map(|g| -c(0.05) * g)];
        eq.nonstiff.f0 = [a - (b + S::one()) * u + u * u * v, b * u - u * u * v];
        eq.mass = [S::one() + c(0.5) * u * u, c(2.0)];
    }
    fn dirichlet<S: Scalar>(&self, _: &str, t: S, x: &[S; 2], p: &Params<S>) -> [S; 2] {
        let c = S::from_f64;
        [
            S::one() + c(0.1) * p.global(0) * t + c(0.1) * x[1],
            c(3.0) + t.sin(),
        ]
    }
    fn boundary<S: Scalar>(
        &self,
        _: &str,
        _t: f64,
        f: &FacetPoint<S, 2, 2>,
        p: &Params<S>,
        eq: &mut FeTerms<S, 2, 2>,
    ) {
        let c = S::from_f64;
        eq.stiff.f0 = [-c(0.1) * (f.u[0] * f.u[1] - p.global(1)), S::zero()];
    }
}

/// `∫ b u^2 dx` at the end and `∫∫ u v + a v^2 / 100 dx dt`.
struct Objective;
impl FeCost<2, 2> for Objective {
    fn costs(&self) -> usize {
        1
    }
    fn integrand<S: Scalar>(&self, _t: f64, q: &QuadPoint<S, 2, 2>, p: &Params<S>, r: &mut [S]) {
        let [u, v] = q.u;
        r[0] = u * v + S::from_f64(0.01) * p.global(0) * v * v;
    }
    fn terminal<S: Scalar>(&self, _t: f64, q: &QuadPoint<S, 2, 2>, p: &Params<S>, phi: &mut [S]) {
        phi[0] = p.global(1) * q.u[0] * q.u[0];
    }
}

/// The cost and, with a direction `(du, dp)`, the gradient along it, `mu`, the Hessian
/// product, and the tangent's norm.
fn ts_run(
    space: &Space<'_>,
    options: &Options,
    u0: &Vector<f64>,
    p: &[f64],
    dir: Option<(&Vector<f64>, &[f64])>,
) -> Result<Vec<f64>> {
    let mut ts = Ts::<f64>::new(space.layout().comm());
    ts.set_from_options(options)?;
    let mut ode = FeOde::new(space, &Bruss, p)?;
    ode.set_from_options(options)?;
    ode.lump_mass(options.read("lumped", false, "lump the mass")?);
    let mut u = u0.clone();
    let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
    let (mut lambda, mut mu, mut j) = ([u0.duplicate()], vec![vec![0.0; 2]], [0.0]);
    let Some((du0, dp)) = dir else {
        rec.adjoint_with_cost(&Objective, &mut lambda, &mut mu, &mut j)?;
        return Ok(vec![j[0]]);
    };
    let (mut hu, mut hp) = ([u0.duplicate()], vec![vec![0.0; 2]]);
    let hv = HessianProduct {
        du0,
        dp,
        hu: &mut hu,
        hp: &mut hp,
    };
    rec.hessian_product_with_cost(&Objective, &mut lambda, &mut mu, &mut j, hv)?;
    let mut du = u0.duplicate();
    rec.tangent(du0, dp, &mut du)?;
    let g = lambda[0].dot(du0)? + mu[0][0] * dp[0] + mu[0][1] * dp[1];
    Ok(vec![
        j[0],
        g,
        mu[0][0],
        mu[0][1],
        hu[0].norm(NormType::Two)?,
        hp[0][0],
        hp[0][1],
        du.norm(NormType::Two)?,
    ])
}

/// Time steps of implicit, IMEX, and explicit methods on the box with constraints on one side
/// and boundary terms on another: the values of [`ts_run`], with the gradient against central
/// differences.
fn ts_check(mesh: &Mesh) -> Result<Vec<f64>> {
    let space = SpaceBuilder::new(mesh)
        .components(2)
        .dirichlet("left")
        .natural("right")
        .build()?;
    let wave = |s: f64, a: f64| {
        move |x: &[f64]| {
            vec![
                1.0 + a * (s * x[0] + x[1]).sin(),
                3.0 + a * (s * x[1]).cos(),
            ]
        }
    };
    let (mut u0, mut du) = (space.global_vector(), space.global_vector());
    space.interpolate(wave(3.0, 0.5), &mut u0)?;
    space.interpolate(wave(5.0, 0.1), &mut du)?;
    let (p0, dp) = ([1.0, 3.0], [0.3, -0.2]);
    let mut out = Vec::new();
    for opts in [
        "-ts_type beuler",
        "-ts_type arkimex -ts_arkimex_type 2e",
        "-ts_type rk -ts_rk_type 4 -ts_time_step 0.005 -lumped",
        "-ts_type rk -ts_rk_type 4 -ts_time_step 0.005",
    ] {
        let options = Options::new();
        options.parse_str(&format!(
            "-ts_time_step 0.02 -ts_max_time 0.1 -ts_adapt_type none -snes_rtol 1e-13 \
             -snes_atol 1e-14 -ksp_rtol 1e-14 -pc_type jacobi -mass_ksp_type cg \
             -mass_pc_type jacobi -mass_ksp_rtol 1e-14 {opts}"
        ));
        let values = ts_run(&space, &options, &u0, &p0, Some((&du, &dp)))?;
        let h = 1e-5;
        let shifted = |s: f64| -> Result<f64> {
            let mut u = u0.clone();
            u.axpy(s * h, &du)?;
            let p = [p0[0] + s * h * dp[0], p0[1] + s * h * dp[1]];
            Ok(ts_run(&space, &options, &u, &p, None)?[0])
        };
        let fd = (shifted(1.0)? - shifted(-1.0)?) / (2.0 * h);
        assert!(
            (fd - values[1]).abs() < 1e-7 * fd.abs().max(1.0),
            "{opts}: gradient {} fd {fd}",
            values[1]
        );
        out.extend(values);
    }
    Ok(out)
}

/// The unit cube of `n^3` hexahedra, distorted inside so they are not parallelepipeds, on
/// process 0. Collective.
fn hex_box(world: &oxpetsc::Comm, n: usize) -> Result<Mesh> {
    let (mut coords, mut cells) = (Vec::new(), Vec::new());
    if world.rank() == 0 {
        let m = n + 1;
        for k in 0..m {
            for j in 0..m {
                for i in 0..m {
                    let x = [i, j, k].map(|a| a as f64 / n as f64);
                    let bump: f64 = x
                        .iter()
                        .map(|&t| (std::f64::consts::PI * t).sin())
                        .product();
                    coords.extend([x[0] + 0.08 * bump, x[1] - 0.04 * bump, x[2] + 0.06 * bump]);
                }
            }
        }
        let id = |i: usize, j: usize, k: usize| (i + m * (j + m * k)) as i32;
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    for z in [k, k + 1] {
                        cells.extend([id(i, j, z), id(i + 1, j, z), id(i + 1, j + 1, z)]);
                        cells.push(id(i, j + 1, z));
                    }
                }
            }
        }
    }
    Mesh::from_arrays(world, CellType::Hexahedron, cells, coords, Vec::new())
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let world = env.world();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../oxpetsc-dm/meshes");
    let square = Mesh::read_gmsh(world, format!("{dir}/square-4.1-bin.msh"))?.distribute()?;
    let cube = Mesh::read_gmsh(world, format!("{dir}/cube-2.2-ascii.msh"))?.distribute()?;
    let sides = Mesh::read_gmsh(world, format!("{dir}/box.msh"))?.distribute()?;
    let quads = Mesh::read_gmsh(world, format!("{dir}/square-quad.msh"))?.distribute()?;
    let hexes = hex_box(world, 4)?.distribute()?;
    let mut norms = Vec::new();
    for degree in [1, 2] {
        norms.extend(check::<1, 2>(&square, degree, false)?);
        norms.extend(check::<2, 2>(&square, degree, false)?);
        norms.extend(check::<1, 3>(&cube, degree, false)?);
        norms.extend(check::<3, 3>(&cube, degree, false)?);
        norms.extend(check::<2, 2>(&sides, degree, true)?);
        norms.extend(check::<2, 2>(&quads, degree, false)?);
        norms.extend(check::<2, 2>(&quads, degree, true)?);
        // One component on Q2 hexahedra, whose AD Jacobians and colorings are long for three.
        if degree == 1 {
            norms.extend(check::<3, 3>(&hexes, degree, false)?);
        } else {
            norms.extend(check::<1, 3>(&hexes, degree, false)?);
        }
    }
    #[cfg(feature = "faer")]
    for (file, components) in [("square-fine", 3), ("square-quad-fine", 2)] {
        let fine = Mesh::read_gmsh(world, format!("{dir}/{file}.msh"))?.distribute()?;
        norms.push(match components {
            3 => mg_check::<3>(&fine)?,
            _ => mg_check::<2>(&fine)?,
        });
    }
    stokes_check(&square)?;
    stokes_check(&quads)?;
    norms.extend(ts_check(&sides)?);
    if world.rank() == 0 {
        let norms: Vec<String> = norms.iter().map(|n| format!("{n:.15e}")).collect();
        println!(
            "fe-check: ok on {} processes, norms {}",
            world.size(),
            norms.join(" ")
        );
    }
    Ok(())
}
