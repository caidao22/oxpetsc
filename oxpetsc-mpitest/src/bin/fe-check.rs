//! Checks finite elements on a distributed mesh: AD Jacobians against AD products and colored
//! finite differences, and a solve, with constraints on the whole boundary or on some components
//! and boundary terms. Prints norms that must not depend on the number of
//! processes. Run it with any number of processes.

use oxpetsc::{
    Env, FacetPoint, FdColoring, FeModel, FeResidual, Integrands, Mesh, NonlinearProblem, NormType,
    QuadPoint, Result, Scalar, Snes, SpaceBuilder,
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

fn main() -> Result<()> {
    let env = Env::init()?;
    let world = env.world();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../oxpetsc-dm/meshes");
    let square = Mesh::read_gmsh(world, format!("{dir}/square-4.1-bin.msh"))?.distribute()?;
    let cube = Mesh::read_gmsh(world, format!("{dir}/cube-2.2-ascii.msh"))?.distribute()?;
    let sides = Mesh::read_gmsh(world, format!("{dir}/box.msh"))?.distribute()?;
    let mut norms = Vec::new();
    for degree in [1, 2] {
        norms.extend(check::<1, 2>(&square, degree, false)?);
        norms.extend(check::<2, 2>(&square, degree, false)?);
        norms.extend(check::<1, 3>(&cube, degree, false)?);
        norms.extend(check::<3, 3>(&cube, degree, false)?);
        norms.extend(check::<2, 2>(&sides, degree, true)?);
    }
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
