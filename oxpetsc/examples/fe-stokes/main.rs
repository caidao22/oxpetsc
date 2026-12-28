//! Stokes flow on an unstructured mesh, as PETSc's src/snes/tutorials/ex62.c with the exact
//! velocity on the whole boundary.
//!
//! `-div(mu (grad u + grad u^T)) + grad p = f` and `div u = 0` with Taylor-Hood elements: P2-P1
//! on triangles and tetrahedra, Q2-Q1 on quadrilaterals and hexahedra. One space holds both
//! fields, `velocity` and `pressure`, so field splits read `-fieldsplit_velocity_` and
//! `-fieldsplit_pressure_` options. The pressure is determined up to a constant, the null space
//! of the Jacobian and of the pressure block. The preconditioner matrix has the viscous block
//! and the pressure mass matrix scaled by `1/mu` in place of the zero block, unless
//! -petscds_jac_pre false makes it the Jacobian. Both come by automatic differentiation.
//!
//! Options: -dm_plex_filename names the mesh, -sol chooses the solution (quadratic or trig),
//! -mu sets the viscosity, and -dmsnes_check checks the discretization at the exact solution
//! before the solve. The solver reads the -snes_, -ksp_, and -pc_ options. For example:
//!
//!   fe-stokes -dm_plex_filename square.msh -ksp_type fgmres -pc_use_amat -pc_type fieldsplit
//!     -pc_fieldsplit_type schur -pc_fieldsplit_off_diag_use_amat
//!     -fieldsplit_velocity_pc_type lu -fieldsplit_pressure_ksp_rtol 1e-10
//!     -fieldsplit_pressure_pc_type jacobi

mod stokes;

use oxpetsc::{
    Env, FeResidual, Mesh, NonlinearProblem, NormType, RealScalar, Result, Snes, SpaceBuilder,
    Vector, bail, cfmt,
};
use stokes::{Solution, Stokes};

/// The exact velocity and pressure at `x`.
fn exact(model: &Stokes, x: &[f64]) -> Vec<f64> {
    match x.len() {
        2 => model.exact::<f64, 3, 2>(&[x[0], x[1]]).to_vec(),
        _ => model.exact::<f64, 4, 3>(&[x[0], x[1], x[2]]).to_vec(),
    }
}

/// Prints PETSc's -dmsnes_check lines: the error of each field and the residual of the
/// interpolant of the exact solution, and the Taylor test of the Jacobian there.
fn check<const C: usize, const D: usize>(
    problem: &mut FeResidual<f64, Stokes, C, D>,
    model: &Stokes,
) -> Result<()> {
    let space = problem.space();
    let comm = space.layout().comm().clone();
    let mut u = space.global_vector();
    space.interpolate(|x| exact(model, x), &mut u)?;
    let errors = problem.l2_field_errors(&u, |x| exact(model, x))?;
    let mut r = space.global_vector();
    problem.residual(&u, &mut r)?;
    let rnorm = r.norm(NormType::Two)?;
    // A fixed direction stands in for C's random one; the problem is linear.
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
    let mut uh = u.clone();
    uh.axpy(1.0, &du)?;
    let mut rh = space.global_vector();
    problem.residual(&uh, &mut rh)?;
    rh.axpy(-1.0, &r)?;
    rh.axpy(-1.0, &jdu)?;
    let linear = rh.norm(NormType::Two)? <= 1e-10;
    if comm.rank() == 0 {
        let errors: Vec<String> = errors.iter().map(|&e| cfmt::fmt_g(e)).collect();
        println!("L_2 Error: [{}]", errors.join(", "));
        println!("L_2 Residual: {}", cfmt::fmt_g(rnorm));
        if linear {
            println!("Function appears to be linear");
        } else {
            println!("Function is not linear");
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
type Check<T, const C: usize, const D: usize> =
    fn(&mut FeResidual<T, Stokes, C, D>, &Stokes) -> Result<()>;

fn no_check<T: RealScalar, const C: usize, const D: usize>(
    _: &mut FeResidual<T, Stokes, C, D>,
    _: &Stokes,
) -> Result<()> {
    bail!(Unsupported, "-dmsnes_check runs with -scalar f64")
}

fn run<T: RealScalar, const C: usize, const D: usize>(
    env: &Env,
    mesh: &Mesh,
    model: &Stokes,
    checks: bool,
    check: Check<T, C, D>,
) -> Result<()> {
    let options = env.options();
    let vel = options.read("vel_petscspace_degree", 2, "velocity degree")?;
    let pres = options.read("pres_petscspace_degree", 1, "pressure degree")?;
    if (vel, pres) != (2, 1) {
        bail!(
            Unsupported,
            "fe-stokes has Taylor-Hood elements (degrees 2 and 1), not {vel} and {pres}"
        );
    }
    let space = SpaceBuilder::new(mesh)
        .field("velocity", D, vel)
        .field("pressure", 1, pres)
        .dirichlet_boundary_components(&(0..D).collect::<Vec<_>>())
        .from_options(env.options())?
        .build()?;
    let mut problem: FeResidual<T, _, C, D> = FeResidual::new(&space, model)?;
    problem.set_constant_null_space("pressure")?;
    if checks {
        check(&mut problem, model)?;
    }
    let mut u = space.global_vector();
    let mut snes = Snes::<T>::new(env.world());
    snes.set_from_options(options)?;
    snes.solve(&mut problem, &mut u)?;
    Ok(())
}

fn main() -> Result<()> {
    let env = Env::init()?;
    oxpetsc::load_device_kernels(oxpetsc::device_kernels!(stokes));
    let options = env.options();
    options.section("fe-stokes");
    let file: String = options.read("dm_plex_filename", String::new(), "Gmsh mesh file")?;
    let sol: String = options.read("sol", "quadratic".to_owned(), "quadratic or trig")?;
    let sol = match sol.as_str() {
        "quadratic" => Solution::Quadratic,
        "trig" => Solution::Trig,
        s => bail!(Options, "unknown -sol {s}"),
    };
    let model = Stokes {
        sol,
        mu: options.read("mu", 1.0, "dynamic shear viscosity")?,
        pre: options.read(
            "petscds_jac_pre",
            true,
            "precondition with the pressure mass matrix",
        )?,
    };
    let checks = options.read("dmsnes_check", false, "check the discretization first")?;
    if file.is_empty() {
        bail!(Options, "give a mesh with -dm_plex_filename");
    }
    let mesh = Mesh::read_gmsh(env.world(), &file)?.distribute()?;
    let mesh = mesh.refine_from_options(env.options())?;
    let scalar = options.read("scalar", ScalarType::F64, "scalar type")?;
    match (scalar, mesh.dim()) {
        (ScalarType::F64, 2) => run::<f64, 3, 2>(&env, &mesh, &model, checks, check)?,
        (ScalarType::F64, 3) => run::<f64, 4, 3>(&env, &mesh, &model, checks, check)?,
        (ScalarType::F32, 2) => run::<f32, 3, 2>(&env, &mesh, &model, checks, no_check)?,
        (ScalarType::F32, 3) => run::<f32, 4, 3>(&env, &mesh, &model, checks, no_check)?,
        (_, d) => bail!(
            Unsupported,
            "fe-stokes runs on 2-D and 3-D meshes, not {d}-D"
        ),
    }
    env.finalize()
}
