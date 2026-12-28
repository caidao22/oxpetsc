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
//!   fe-poisson -dm_plex_filename square.msh -petscspace_degree 2 -snes_monitor -pc_type lu
//!   mpiexec -n 4 fe-poisson -dm_plex_filename cube.msh -ksp_type cg -pc_type jacobi

//!
//! With `-device cuda` (feature `cuda`), the model in `poisson.rs`, which `build.rs` also
//! compiles for GPUs, assembles residuals, Jacobians, and products on the device.

mod poisson;

use oxpetsc::{
    Env, FeResidual, Mesh, NonlinearProblem, NormType, RealScalar, Result, Snes, SpaceBuilder,
    Vector, bail, cfmt,
};
use poisson::{Coefficient, Poisson};

/// The 2-norm of `v` after entries below `1e-10` in magnitude are dropped (PETSc's
/// `VecFilter`).
fn filtered_norm<T: RealScalar>(v: &mut Vector<T>) -> Result<f64> {
    for x in v.host_view_mut().iter_mut() {
        if x.to_f64().abs() < 1e-10 {
            *x = T::ZERO;
        }
    }
    Ok(v.norm(NormType::Two)?.to_f64())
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

fn run<T: RealScalar, const D: usize>(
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
    let mut residual: FeResidual<T, _, 1, D> = FeResidual::new(&space, model)?;
    let mut u = space.global_vector();
    let mut snes = Snes::<T>::new(comm);
    snes.set_from_options(env.options())?;
    let exact = |x: &[f64]| vec![model.exact::<f64, D>(x.try_into().expect("D coordinates"))];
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
    r.axpy(T::one(), &f0)?;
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
    // The model's GPU code, for -device cuda.
    oxpetsc::load_device_kernels(oxpetsc::device_kernels!(poisson));
    let options = env.options();
    let comm = env.world();
    options.section("fe-poisson");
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
    let scalar = options.read("scalar", ScalarType::F64, "scalar type")?;
    match (scalar, mesh.dim()) {
        (ScalarType::F64, 2) => run::<f64, 2>(&env, &mesh, degree, &model, test)?,
        (ScalarType::F64, 3) => run::<f64, 3>(&env, &mesh, degree, &model, test)?,
        (ScalarType::F32, 2) => run::<f32, 2>(&env, &mesh, degree, &model, test)?,
        (ScalarType::F32, 3) => run::<f32, 3>(&env, &mesh, degree, &model, test)?,
        (_, d) => bail!(
            Unsupported,
            "fe-poisson runs on 2-D and 3-D meshes, not {d}-D"
        ),
    }
    env.finalize()
}
