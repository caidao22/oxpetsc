//! Linear elasticity on an unstructured mesh, as PETSc's src/snes/tutorials/ex17.c.
//!
//! The displacement `u` has one component per dimension. The model gives `f0` and `f1` only;
//! Newton's method gets the Jacobian by automatic differentiation, where C PETSc's ex17 has
//! hand-written `g0` and `g3` functions.
//!
//! Options: -dm_plex_filename names the mesh, -displacement_petscspace_degree sets the degree (1
//! or 2), -sol_type chooses the problem, -mu and -lambda set the Lamé parameters, -N the
//! traction of the axial problem, and -dmsnes_check checks the discretization at the exact
//! solution before the solve. The solver reads the -snes_, -ksp_, and -pc_ options.
//!
//! The axial problem (`elas_axial_disp`, 2-D) needs a mesh whose sides are the groups "left",
//! "right", "bottom", and "top", such as oxpetsc-dm/meshes/box.msh: the left side has `u_x = 0`,
//! the bottom `u_y = 0`, and the right side a traction `-N e_x`. Its solution is the plane
//! strain uniaxial state; C's ex17 states it with the other sign of `u_x` and is not compared.
//! The other problems have the exact solution on the whole boundary. For example:
//!
//!   ex17 -dm_plex_filename square.msh -sol_type elas_quad -displacement_petscspace_degree 2
//!   ex17 -dm_plex_filename box.msh -sol_type elas_axial_disp -pc_type lu -dmsnes_check

use oxpetsc::{
    Env, FacetPoint, FeModel, FeResidual, Integrands, Mesh, NonlinearProblem, NormType, QuadPoint,
    RealScalar, Result, Scalar, Snes, SpaceBuilder, Vector, bail, cfmt,
};
use std::f64::consts::PI;

#[derive(Clone, Copy, PartialEq)]
enum Solution {
    VlapQuad,
    ElasQuad,
    VlapTrig,
    ElasTrig,
    AxialDisp,
    UniformStrain,
    MassQuad,
}

struct Elasticity {
    sol: Solution,
    mu: f64,
    lambda: f64,
    n: f64,
}

impl Elasticity {
    fn exact(&self, x: &[f64]) -> Vec<f64> {
        let d = x.len();
        let (mu, lambda, n) = (self.mu, self.lambda, self.n);
        let mut u = vec![0.0; d];
        match self.sol {
            Solution::VlapQuad | Solution::ElasQuad | Solution::MassQuad => {
                u[0] = x[0] * x[0];
                for i in 1..d {
                    u[i] = x[i] * x[i] - 2.0 * x[i - 1] * x[i];
                }
            }
            Solution::VlapTrig | Solution::ElasTrig => {
                u[0] = (2.0 * PI * x[0]).sin();
                for i in 1..d {
                    u[i] = (2.0 * PI * x[i]).sin() - 2.0 * x[i - 1] * x[i];
                }
            }
            Solution::AxialDisp => {
                let s = 4.0 * mu * (lambda + mu);
                u[0] = -(lambda + 2.0 * mu) / s * n * x[0];
                u[1] = lambda / s * n * x[1];
            }
            Solution::UniformStrain => {
                u[0] = 0.1 * x[0] + 0.3 * x[1];
                u[1] = 0.3 * x[0] + 0.25 * x[1];
            }
        }
        u
    }
}

impl<const D: usize> FeModel<D, D> for Elasticity {
    fn eval<S: Scalar>(&self, p: &QuadPoint<S, D, D>, r: &mut Integrands<S, D, D>) {
        let (mu, lambda) = (S::from_f64(self.mu), S::from_f64(self.lambda));
        let g = &p.grad;
        let two_pi = S::from_f64(2.0 * PI);
        let fact = S::from_f64(4.0 * PI * PI);
        match self.sol {
            Solution::VlapQuad | Solution::VlapTrig => r.f1 = *g,
            Solution::MassQuad => {
                let x: Vec<f64> = p.x.iter().map(|v| v.re().to_f64()).collect();
                let e = self.exact(&x);
                r.f0 = std::array::from_fn(|c| p.u[c] - S::from_f64(e[c]));
            }
            _ => {
                let div = (0..D).fold(S::zero(), |a, d| a + g[d][d]);
                r.f1 = std::array::from_fn(|c| {
                    std::array::from_fn(|d| {
                        let s = mu * (g[c][d] + g[d][c]);
                        if c == d { s + lambda * div } else { s }
                    })
                });
            }
        }
        for d in 0..D {
            let last = d == D - 1;
            r.f0[d] += match self.sol {
                Solution::VlapQuad => S::from_f64(2.0),
                Solution::ElasQuad if last => S::from_f64(2.0) * lambda + S::from_f64(4.0) * mu,
                Solution::ElasQuad => S::from_f64(2.0) * mu,
                Solution::VlapTrig => -fact * (two_pi * p.x[d]).sin(),
                Solution::ElasTrig => {
                    let s = -(S::from_f64(2.0) * mu + lambda) * fact * (two_pi * p.x[d]).sin();
                    if last {
                        s
                    } else {
                        s - S::from_f64(2.0) * (mu + lambda)
                    }
                }
                _ => S::zero(),
            };
        }
    }

    fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; D]) -> [S; D] {
        let x: Vec<f64> = x.iter().map(|v| v.re().to_f64()).collect();
        let e = self.exact(&x);
        std::array::from_fn(|c| S::from_f64(e[c]))
    }

    fn boundary<S: Scalar>(
        &self,
        _group: &str,
        _p: &FacetPoint<S, D, D>,
        r: &mut Integrands<S, D, D>,
    ) {
        // The traction -N e_x on the right side.
        r.f0[0] = S::from_f64(self.n);
    }
}

/// Prints PETSc's -dmsnes_check lines: the error and residual of the interpolant of the exact
/// solution, and the Taylor test of the Jacobian there.
fn check<const D: usize>(
    problem: &mut FeResidual<f64, Elasticity, D, D>,
    model: &Elasticity,
) -> Result<()> {
    let space = problem.space();
    let comm = space.layout().comm().clone();
    let mut u = space.global_vector();
    space.interpolate(|x| model.exact(x), &mut u)?;
    let error = problem.l2_error(&u, |x| model.exact(x))?;
    let mut r = space.global_vector();
    problem.residual(&u, &mut r)?;
    let rnorm = r.norm(NormType::Two)?;
    // A fixed direction stands in for C's random one; the problems are linear.
    let start = space.layout().start() as usize;
    let du: Vec<f64> = (0..space.layout().local_size())
        .map(|i| ((start + i) as f64 * 0.7).sin())
        .collect();
    let du = Vector::from_vec(space.layout(), du)?;
    problem.jacobian(&u)?;
    let mut jdu = space.global_vector();
    problem
        .matrix()
        .expect("the jacobian fills the matrix")
        .mult(&du, &mut jdu)?;
    let (mut hs, mut es) = (Vec::new(), Vec::new());
    let mut linear = true;
    let mut h = 1.0;
    while h >= 1e-6 {
        let mut uh = u.clone();
        uh.axpy(h, &du)?;
        let mut rh = space.global_vector();
        problem.residual(&uh, &mut rh)?;
        rh.axpy(-1.0, &r)?;
        rh.axpy(-h, &jdu)?;
        let e = rh.norm(NormType::Two)?;
        linear &= e <= 1e-10;
        hs.push(h.log10());
        es.push(if e == 0.0 { -16.0 } else { e.log10() });
        h *= 0.1;
    }
    let n = hs.len() as f64;
    let (mh, me) = (hs.iter().sum::<f64>() / n, es.iter().sum::<f64>() / n);
    let slope = hs
        .iter()
        .zip(&es)
        .map(|(h, e)| (h - mh) * (e - me))
        .sum::<f64>()
        / hs.iter().map(|h| (h - mh) * (h - mh)).sum::<f64>();
    if comm.rank() == 0 {
        println!("L_2 Error: {}", cfmt::fmt_g(error));
        println!("L_2 Residual: {}", cfmt::fmt_g(rnorm));
        if linear {
            println!("Function appears to be linear");
        } else {
            println!("Taylor approximation converging at order {slope:.2}");
        }
    }
    Ok(())
}

fn run<const D: usize>(
    env: &Env,
    mesh: &Mesh,
    degree: usize,
    model: &Elasticity,
    checks: bool,
) -> Result<()> {
    let mut builder = SpaceBuilder::new(mesh).degree(degree).components(D);
    builder = if model.sol == Solution::AxialDisp {
        builder
            .dirichlet_components("left", &[0])
            .dirichlet_components("bottom", &[1])
            .natural("right")
    } else {
        builder.dirichlet_boundary()
    };
    let space = builder.from_options(env.options())?.build()?;
    let mut problem: FeResidual<f64, _, D, D> = FeResidual::new(&space, model)?;
    if checks {
        check(&mut problem, model)?;
    }
    let mut u = space.global_vector();
    let mut snes = Snes::<f64>::new(env.world());
    snes.set_from_options(env.options())?;
    snes.solve(&mut problem, &mut u)?;
    Ok(())
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    options.section("ex17");
    let file: String = options.read("dm_plex_filename", String::new(), "Gmsh mesh file")?;
    let degree = options.read(
        "displacement_petscspace_degree",
        1,
        "polynomial degree (1 or 2)",
    )?;
    let sol: String = options.read(
        "sol_type",
        "vlap_quad".to_owned(),
        "vlap_quad, elas_quad, vlap_trig, elas_trig, elas_axial_disp, elas_uniform_strain, or mass_quad",
    )?;
    let sol = match sol.as_str() {
        "vlap_quad" => Solution::VlapQuad,
        "elas_quad" => Solution::ElasQuad,
        "vlap_trig" => Solution::VlapTrig,
        "elas_trig" => Solution::ElasTrig,
        "elas_axial_disp" => Solution::AxialDisp,
        "elas_uniform_strain" => Solution::UniformStrain,
        "mass_quad" => Solution::MassQuad,
        s => bail!(Options, "unknown -sol_type {s}"),
    };
    let model = Elasticity {
        sol,
        mu: options.read("mu", 1.0, "shear modulus")?,
        lambda: options.read("lambda", 1.0, "Lamé's first parameter")?,
        n: options.read("N", -1.0, "tension on the right side")?,
    };
    let checks = options.read("dmsnes_check", false, "check the discretization first")?;
    if file.is_empty() {
        bail!(Options, "give a mesh with -dm_plex_filename");
    }
    let mesh = Mesh::read_gmsh(env.world(), &file)?.distribute()?;
    let mesh = mesh.refine_from_options(env.options())?;
    match mesh.dim() {
        2 => run::<2>(&env, &mesh, degree, &model, checks)?,
        3 if sol != Solution::AxialDisp => run::<3>(&env, &mesh, degree, &model, checks)?,
        d => bail!(
            Unsupported,
            "ex17 runs this problem on 2-D meshes, not {d}-D"
        ),
    }
    env.finalize()
}
