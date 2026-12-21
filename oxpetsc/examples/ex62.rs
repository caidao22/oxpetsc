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
//!   ex62 -dm_plex_filename square.msh -ksp_type fgmres -pc_use_amat -pc_type fieldsplit
//!     -pc_fieldsplit_type schur -pc_fieldsplit_off_diag_use_amat
//!     -fieldsplit_velocity_pc_type lu -fieldsplit_pressure_ksp_rtol 1e-10
//!     -fieldsplit_pressure_pc_type jacobi

use oxpetsc::{
    Env, FeModel, FeResidual, Integrands, Mesh, NonlinearProblem, NormType, QuadPoint, RealScalar,
    Result, Scalar, Snes, SpaceBuilder, Vector, bail, cfmt,
};
use std::f64::consts::PI;

#[derive(Clone, Copy, PartialEq)]
enum Solution {
    /// `u = ((d-1) x^2 + sum_c x_c^2, 2x^2 - 2x x_c)`, `p = sum_d x_d - d/2`.
    Quadratic,
    /// `u = ((d-1) sin(pi x) + sum_c sin(pi x_c), -pi cos(pi x) x_c)`, `p = sum_d sin(2 pi x_d)`.
    Trig,
}

struct Stokes {
    sol: Solution,
    mu: f64,
    pre: bool,
}

impl Stokes {
    /// The velocity, then the pressure.
    fn exact(&self, x: &[f64]) -> Vec<f64> {
        let d = x.len();
        let mut u = vec![0.0; d + 1];
        match self.sol {
            Solution::Quadratic => {
                u[0] = (d - 1) as f64 * x[0] * x[0];
                for c in 1..d {
                    u[0] += x[c] * x[c];
                    u[c] = 2.0 * x[0] * x[0] - 2.0 * x[0] * x[c];
                }
                u[d] = x.iter().sum::<f64>() - 0.5 * d as f64;
            }
            Solution::Trig => {
                u[0] = (d - 1) as f64 * (PI * x[0]).sin();
                for c in 1..d {
                    u[0] += (PI * x[c]).sin();
                    u[c] = -PI * (PI * x[0]).cos() * x[c];
                }
                u[d] = x.iter().map(|&v| (2.0 * PI * v).sin()).sum();
            }
        }
        u
    }

    /// `mu (grad u + grad u^T)`, the viscous stress.
    fn viscous<S: Scalar, const C: usize, const D: usize>(
        &self,
        p: &QuadPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) {
        let mu = S::from_f64(self.mu);
        for c in 0..D {
            for d in 0..D {
                r.f1[c][d] = mu * (p.grad[c][d] + p.grad[d][c]);
            }
        }
    }
}

/// The components are the velocity and then the pressure, `C = D + 1`.
impl<const C: usize, const D: usize> FeModel<C, D> for Stokes {
    fn eval<S: Scalar>(&self, p: &QuadPoint<S, C, D>, r: &mut Integrands<S, C, D>) {
        self.viscous(p, r);
        for c in 0..D {
            r.f1[c][c] -= p.u[D];
        }
        let mu = S::from_f64(self.mu);
        let dm1 = S::from_f64((D - 1) as f64);
        match self.sol {
            Solution::Quadratic => {
                let four = S::from_f64(4.0);
                r.f0[0] = dm1 * four * mu - S::one();
                for c in 1..D {
                    r.f0[c] = four * mu - S::one();
                }
            }
            Solution::Trig => {
                let pi = S::from_f64(PI);
                let two_pi = S::from_f64(2.0 * PI);
                let x = p.x;
                r.f0[0] = -two_pi * (two_pi * x[0]).cos() - dm1 * mu * pi * pi * (pi * x[0]).sin();
                for c in 1..D {
                    r.f0[0] -= mu * pi * pi * (pi * x[c]).sin();
                    r.f0[c] = -two_pi * (two_pi * x[c]).cos()
                        + mu * pi * pi * pi * (pi * x[0]).cos() * x[c];
                }
            }
        }
        r.f0[D] = S::zero();
        for d in 0..D {
            r.f0[D] -= p.grad[d][d];
        }
    }

    fn eval_preconditioner<S: Scalar>(
        &self,
        p: &QuadPoint<S, C, D>,
        r: &mut Integrands<S, C, D>,
    ) -> bool {
        self.viscous(p, r);
        r.f0[D] = p.u[D] / S::from_f64(self.mu);
        self.pre
    }

    fn dirichlet<S: Scalar>(&self, _group: &str, x: &[S; D]) -> [S; C] {
        let x: Vec<f64> = x.iter().map(|v| v.re().to_f64()).collect();
        let e = self.exact(&x);
        std::array::from_fn(|c| S::from_f64(e[c]))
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
    space.interpolate(|x| model.exact(x), &mut u)?;
    let errors = problem.l2_field_errors(&u, |x| model.exact(x))?;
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

fn run<const C: usize, const D: usize>(
    env: &Env,
    mesh: &Mesh,
    model: &Stokes,
    checks: bool,
) -> Result<()> {
    let options = env.options();
    let vel = options.read("vel_petscspace_degree", 2, "velocity degree")?;
    let pres = options.read("pres_petscspace_degree", 1, "pressure degree")?;
    if (vel, pres) != (2, 1) {
        bail!(
            Unsupported,
            "ex62 has Taylor-Hood elements (degrees 2 and 1), not {vel} and {pres}"
        );
    }
    let space = SpaceBuilder::new(mesh)
        .field("velocity", D, vel)
        .field("pressure", 1, pres)
        .dirichlet_boundary_components(&(0..D).collect::<Vec<_>>())
        .from_options(env.options())?
        .build()?;
    let mut problem: FeResidual<f64, _, C, D> = FeResidual::new(&space, model)?;
    problem.set_constant_null_space("pressure")?;
    if checks {
        check(&mut problem, model)?;
    }
    let mut u = space.global_vector();
    let mut snes = Snes::<f64>::new(env.world());
    snes.set_from_options(options)?;
    snes.solve(&mut problem, &mut u)?;
    Ok(())
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    options.section("ex62");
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
    match mesh.dim() {
        2 => run::<3, 2>(&env, &mesh, &model, checks)?,
        3 => run::<4, 3>(&env, &mesh, &model, checks)?,
        d => bail!(Unsupported, "ex62 runs on 2-D and 3-D meshes, not {d}-D"),
    }
    env.finalize()
}
