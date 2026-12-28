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
//!   fe-elasticity -dm_plex_filename square.msh -sol_type elas_quad -displacement_petscspace_degree 2
//!   fe-elasticity -dm_plex_filename box.msh -sol_type elas_axial_disp -pc_type lu -dmsnes_check
//!
//! With `-device cuda` (feature `cuda`), the model in `elasticity.rs`, which `build.rs` also
//! compiles for GPUs, assembles residuals, Jacobians, and products on the device.

mod elasticity;

use elasticity::{Elasticity, Solution};
use oxpetsc::{
    Env, FeResidual, Mesh, NonlinearProblem, NormType, RealScalar, Result, Snes, SpaceBuilder,
    Vector, bail, cfmt,
};

/// The exact solution at `x`, on the host.
fn exact(model: &Elasticity, x: &[f64]) -> Vec<f64> {
    match *x {
        [a, b] => model.exact(&[a, b]).to_vec(),
        [a, b, c] => model.exact(&[a, b, c]).to_vec(),
        _ => unreachable!("2-D and 3-D meshes"),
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
    space.interpolate(|x| exact(model, x), &mut u)?;
    let error = problem.l2_error(&u, |x| exact(model, x))?;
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

#[derive(Clone, Copy, PartialEq)]
enum ScalarType {
    F64,
    F32,
}

oxpetsc::option_choices!(ScalarType {
    "f64" => ScalarType::F64,
    "f32" => ScalarType::F32,
});

/// The checks of `-dmsnes_check`, which run in `f64` only.
type Check<T, const D: usize> = fn(&mut FeResidual<T, Elasticity, D, D>, &Elasticity) -> Result<()>;

fn no_check<T: RealScalar, const D: usize>(
    _: &mut FeResidual<T, Elasticity, D, D>,
    _: &Elasticity,
) -> Result<()> {
    bail!(Unsupported, "-dmsnes_check runs with -scalar f64")
}

fn run<T: RealScalar, const D: usize>(
    env: &Env,
    mesh: &Mesh,
    degree: usize,
    model: &Elasticity,
    checks: bool,
    check: Check<T, D>,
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
    let mut problem: FeResidual<T, _, D, D> = FeResidual::new(&space, model)?;
    if checks {
        check(&mut problem, model)?;
    }
    let mut u = space.global_vector();
    let mut snes = Snes::<T>::new(env.world());
    snes.set_from_options(env.options())?;
    snes.solve(&mut problem, &mut u)?;
    Ok(())
}

fn main() -> Result<()> {
    let env = Env::init()?;
    // The model's GPU code, for -device cuda.
    oxpetsc::load_device_kernels(oxpetsc::device_kernels!(elasticity));
    let options = env.options();
    options.section("fe-elasticity");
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
    let scalar = options.read("scalar", ScalarType::F64, "scalar type")?;
    match (scalar, mesh.dim()) {
        (ScalarType::F64, 2) => run::<f64, 2>(&env, &mesh, degree, &model, checks, check)?,
        (ScalarType::F32, 2) => run::<f32, 2>(&env, &mesh, degree, &model, checks, no_check)?,
        (ScalarType::F64, 3) if sol != Solution::AxialDisp => {
            run::<f64, 3>(&env, &mesh, degree, &model, checks, check)?
        }
        (ScalarType::F32, 3) if sol != Solution::AxialDisp => {
            run::<f32, 3>(&env, &mesh, degree, &model, checks, no_check)?
        }
        (_, d) => bail!(
            Unsupported,
            "fe-elasticity runs this problem on 2-D meshes, not {d}-D"
        ),
    }
    env.finalize()
}
