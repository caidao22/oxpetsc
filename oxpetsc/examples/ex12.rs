//! Poisson's equation on an unstructured mesh, as PETSc's src/snes/tutorials/ex12.c with
//! Dirichlet conditions on the whole boundary.
//!
//! `-div(nu grad u) + f = 0` with P1 or P2 elements on a Gmsh mesh of triangles or tetrahedra.
//! The model gives `f0` and `f1` only; Newton's method gets the Jacobian by automatic
//! differentiation, where C PETSc's ex12 has hand-written `g3` functions.
//!
//! Options: -dm_plex_filename names the mesh, -petscspace_degree sets the degree (1 or 2),
//! -variable_coefficient chooses the problem (none, analytic, nonlinear, or ball), and -run_type
//! test checks the discretization at the exact solution instead of solving. The solver reads the
//! -snes_, -ksp_, and -pc_ options. The mesh is partitioned over the processes. For example:
//!
//!   ex12 -dm_plex_filename square.msh -petscspace_degree 2 -snes_monitor -pc_type lu
//!   mpiexec -n 4 ex12 -dm_plex_filename cube.msh -ksp_type cg -pc_type jacobi

use oxpetsc::{
    Env, FeModel, FeResidual, Integrands, Mesh, NonlinearProblem, NormType, QuadPoint, RealScalar,
    Result, Scalar, Snes, SpaceBuilder, Vector, bail, cfmt,
};

#[derive(Clone, Copy, PartialEq)]
enum Coefficient {
    /// `nu = 1`, `u = |x|^2`, `f = 4`.
    None,
    /// `nu = x + y`, `u = x^2 + y^2`, `f = 6 (x + y)`.
    Analytic,
    /// `nu = |grad u|^2 / 2` (the 4-Laplacian), `u = x^2 + y^2`, `f = 16 (x^2 + y^2)`.
    Nonlinear,
    /// `nu = 1` and a steep ball `u = tanh(500 (0.15^2 - |x - 1/2|^2)) + 1`.
    Ball,
}

struct Poisson(Coefficient);

const ALPHA: f64 = 500.0;
const RADIUS2: f64 = 0.15 * 0.15;

/// `tanh(xi)` from the exponential.
fn tanh<S: Scalar>(xi: S) -> S {
    let e = (S::from_f64(2.0) * xi).exp();
    (e - S::one()) / (e + S::one())
}

impl Poisson {
    fn exact(&self, x: &[f64]) -> f64 {
        let r2: f64 = x.iter().map(|&v| v * v).sum();
        // As in C's ex12, every problem but the ball takes 2/3 |x|^2 in 3-D.
        match self.0 {
            Coefficient::Ball => {
                let r2: f64 = x.iter().map(|&v| (v - 0.5) * (v - 0.5)).sum();
                (ALPHA * (RADIUS2 - r2)).tanh() + 1.0
            }
            _ if x.len() == 3 => 2.0 * r2 / 3.0,
            _ => r2,
        }
    }
}

impl<const D: usize> FeModel<1, D> for Poisson {
    fn eval<S: Scalar>(&self, p: &QuadPoint<S, 1, D>, r: &mut Integrands<S, 1, D>) {
        let g = p.grad[0];
        match self.0 {
            Coefficient::None => {
                r.f0 = [S::from_f64(4.0)];
                r.f1 = [g];
            }
            Coefficient::Analytic => {
                let nu = p.x[0] + p.x[1];
                r.f0 = [S::from_f64(6.0) * nu];
                r.f1 = [g.map(|gd| nu * gd)];
            }
            Coefficient::Nonlinear => {
                let nu = g.iter().fold(S::zero(), |a, &gd| a + gd * gd);
                r.f0 = [S::from_f64(16.0) * (p.x[0] * p.x[0] + p.x[1] * p.x[1])];
                r.f1 = [g.map(|gd| S::from_f64(0.5) * nu * gd)];
            }
            Coefficient::Ball => {
                let half = S::from_f64(0.5);
                let r2 =
                    p.x.iter()
                        .fold(S::zero(), |a, &x| a + (x - half) * (x - half));
                let alpha = S::from_f64(ALPHA);
                let t = tanh(alpha * (S::from_f64(RADIUS2) - r2));
                let sech2 = S::one() - t * t;
                let c = S::from_f64(-2.0 * D as f64 * ALPHA)
                    - S::from_f64(8.0) * alpha * alpha * r2 * t;
                r.f0 = [c * sech2];
                r.f1 = [g];
            }
        }
    }

    fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; D]) -> [S; 1] {
        let x: Vec<f64> = x.iter().map(|v| v.re().to_f64()).collect();
        [S::from_f64(self.exact(&x))]
    }
}

/// The 2-norm of `v` after entries below `1e-10` in magnitude are dropped (PETSc's
/// `VecFilter`).
fn filtered_norm(v: &mut Vector<f64>) -> Result<f64> {
    for x in v.as_mut_slice() {
        if x.abs() < 1e-10 {
            *x = 0.0;
        }
    }
    v.norm(NormType::Two)
}

fn run<const D: usize>(
    env: &Env,
    mesh: &Mesh,
    degree: usize,
    model: &Poisson,
    test: bool,
) -> Result<()> {
    let comm = env.world();
    let space = SpaceBuilder::new(mesh)
        .degree(degree)
        .dirichlet_boundary()
        .from_options(env.options())?
        .build()?;
    let mut residual: FeResidual<f64, _, 1, D> = FeResidual::new(&space, model)?;
    let mut u = space.global_vector();
    let mut snes = Snes::<f64>::new(comm);
    snes.set_from_options(env.options())?;
    let exact = |x: &[f64]| vec![model.exact(x)];
    let root = comm.rank() == 0;
    if !test {
        snes.solve(&mut residual, &mut u)?;
        return Ok(());
    }
    // The discretization at the interpolant of the exact solution.
    space.interpolate(exact, &mut u)?;
    let error = residual.l2_error(&u, exact)?;
    let mut r = space.global_vector();
    residual.residual(&u, &mut r)?;
    let rnorm = filtered_norm(&mut r)?;
    // J u + F(0), zero for a linear problem.
    residual.jacobian(&u)?;
    let mut f0 = space.global_vector();
    residual.residual(&space.global_vector(), &mut f0)?;
    let j = residual.matrix().expect("the jacobian fills the matrix");
    j.mult(&u, &mut r)?;
    r.axpy(1.0, &f0)?;
    let linear = filtered_norm(&mut r)?;
    if root {
        println!("Initial guess");
        if error < 1e-11 {
            println!("L_2 Error: < 1.0e-11");
        } else {
            println!("L_2 Error: {}", cfmt::fmt_g(error));
        }
        println!("Initial Residual");
        println!("L_2 Residual: {}", cfmt::fmt_g(rnorm));
        println!("Au - b = Au + F(0)");
        println!("Linear L_2 Residual: {}", cfmt::fmt_g(linear));
    }
    Ok(())
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    let comm = env.world();
    options.section("ex12");
    let file: String = options.read("dm_plex_filename", String::new(), "Gmsh mesh file")?;
    let degree = options.read("petscspace_degree", 1, "polynomial degree (1 or 2)")?;
    let run_type: String = options.read("run_type", "full".to_owned(), "full or test")?;
    let coefficient: String = options.read(
        "variable_coefficient",
        "none".to_owned(),
        "none, analytic, nonlinear, or ball",
    )?;
    let coefficient = match coefficient.as_str() {
        "none" => Coefficient::None,
        "analytic" => Coefficient::Analytic,
        "nonlinear" => Coefficient::Nonlinear,
        "ball" => Coefficient::Ball,
        c => bail!(Options, "unknown -variable_coefficient {c}"),
    };
    let test = match run_type.as_str() {
        "full" => false,
        "test" => true,
        t => bail!(Options, "unknown -run_type {t}"),
    };
    if file.is_empty() {
        bail!(Options, "give a mesh with -dm_plex_filename");
    }
    let mesh = Mesh::read_gmsh(comm, &file)?.distribute()?;
    let mesh = mesh.refine_from_options(options)?;
    let model = Poisson(coefficient);
    match mesh.dim() {
        2 => run::<2>(&env, &mesh, degree, &model, test)?,
        3 => run::<3>(&env, &mesh, degree, &model, test)?,
        d => bail!(Unsupported, "ex12 runs on 2-D and 3-D meshes, not {d}-D"),
    }
    env.finalize()
}
