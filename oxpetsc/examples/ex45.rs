//! The heat equation on an unstructured mesh, as PETSc's src/ts/tutorials/ex45.c.
//!
//! `u_t = lap u - f` with an exact solution. The model gives the right-hand side and the
//! Dirichlet values as functions of time; the time derivatives of the Dirichlet values and every
//! Jacobian come from automatic differentiation, where C's ex45 has hand-written `g0`, `g3`, and
//! `*_t` functions.
//!
//! Options: -dm_plex_filename names the mesh, -temp_petscspace_degree sets the degree (1 or 2),
//! -sol_type chooses the solution, -explicit with -lumped (default) divides explicit slopes by
//! the lumped mass, and -lumped 0 solves with the consistent mass (options prefix `mass_`).
//! -dmts_check checks the discretization at the exact solution before and after the run, and
//! -ts_monitor_error prints the error at each step. The run reads the -ts_, -snes_, -ksp_, and
//! -pc_ options; it ends at time 1 unless -ts_max_time or -ts_max_steps says otherwise. For
//! example:
//!
//!   ex45 -dm_plex_filename square.msh -ts_type beuler -ts_time_step 0.1 -ts_max_steps 5 -dmts_check
//!   ex45 -dm_plex_filename square.msh -explicit -ts_type euler -ts_time_step 1e-3 -ts_monitor_error

use oxpetsc::{
    Env, ExactFinalTime, FeOde, FeTerms, FeTimeModel, Mesh, NormType, Params, QuadPoint, Result,
    Scalar, SpaceBuilder, Ts, Vector, bail, cfmt,
};
use std::f64::consts::PI;

#[derive(Clone, Copy, PartialEq)]
enum Solution {
    QuadraticLinear,
    QuadraticTrig,
    TrigLinear,
    TrigTrig,
}

struct Heat {
    sol: Solution,
}

impl Heat {
    /// The exact solution at time `t` and position `x`.
    fn exact<S: Scalar>(&self, t: S, x: &[S]) -> S {
        let d = S::from_f64(x.len() as f64);
        let pi = S::from_f64(PI);
        let quad = x.iter().fold(S::zero(), |a, &xi| a + xi * xi);
        let trig = x.iter().fold(S::zero(), |a, &xi| a + (pi * xi).cos());
        match self.sol {
            Solution::QuadraticLinear => d * t + quad,
            Solution::QuadraticTrig => d * t.cos() + quad,
            Solution::TrigLinear => d * pi * pi * t + trig,
            Solution::TrigTrig => pi * pi * t.cos() + trig,
        }
    }

    /// The exact solution's time derivative.
    fn exact_t(&self, t: f64, d: usize) -> f64 {
        let d = d as f64;
        match self.sol {
            Solution::QuadraticLinear => d,
            Solution::QuadraticTrig => -d * t.sin(),
            Solution::TrigLinear => d * PI * PI,
            Solution::TrigTrig => -PI * PI * t.sin(),
        }
    }

    fn solution(&self, t: f64) -> impl Fn(&[f64]) -> Vec<f64> + '_ {
        move |x| vec![self.exact(t, x)]
    }
}

impl<const D: usize> FeTimeModel<1, D> for Heat {
    fn eval<S: Scalar>(
        &self,
        t: f64,
        p: &QuadPoint<S, 1, D>,
        _: &Params<S>,
        eq: &mut FeTerms<S, 1, D>,
    ) {
        let d = D as f64;
        let pi2 = S::from_f64(PI * PI);
        let cos =
            p.x.iter()
                .fold(S::zero(), |a, &xi| a + (S::from_f64(PI) * xi).cos());
        eq.stiff.f0[0] = match self.sol {
            Solution::QuadraticLinear => S::from_f64(-d),
            Solution::QuadraticTrig => S::from_f64(-d * (t.sin() + 2.0)),
            Solution::TrigLinear => pi2 * (S::from_f64(d) - cos),
            Solution::TrigTrig => pi2 * (cos - S::from_f64(t.sin())),
        };
        eq.stiff.f1[0] = p.grad[0].map(|g| -g);
    }

    fn dirichlet<S: Scalar>(&self, _: &str, t: S, x: &[S; D], _: &Params<S>) -> [S; 1] {
        [self.exact(t, x)]
    }

    fn flops(&self) -> f64 {
        4.0 * D as f64
    }
}

/// Prints PETSc's -dmts_check lines at time `t`: the error of the interpolant of the exact
/// solution, the implicit residual there with the interpolant of its time derivative, and the
/// Taylor test of the implicit Jacobian with the shift `1/dt`.
fn check<const D: usize>(ode: &mut FeOde<f64, Heat, 1, D>, t: f64, dt: f64) -> Result<()> {
    let (space, model) = (ode.space(), ode.model());
    let comm = space.layout().comm().clone();
    let mut u = space.global_vector();
    space.interpolate(model.solution(t), &mut u)?;
    let error = ode.l2_error(t, &u, model.solution(t))?;
    let mut u_t = space.global_vector();
    space.interpolate(|_| vec![model.exact_t(t, D)], &mut u_t)?;
    let mut r = space.global_vector();
    ode.implicit_residual(t, &u, &u_t, &mut r)?;
    let rnorm = r.norm(NormType::Two)?;
    // A fixed direction stands in for C's random one; the problems are linear.
    let start = space.layout().start() as usize;
    let du: Vec<f64> = (0..space.layout().local_size())
        .map(|i| ((start + i) as f64 * 0.7).sin())
        .collect();
    let du = Vector::from_vec(space.layout(), du)?;
    let shift = 1.0 / dt;
    let mut jdu = space.global_vector();
    ode.implicit_jacobian(t, &u, &u_t, shift)?
        .mult(&du, &mut jdu)?;
    let (mut hs, mut es) = (Vec::new(), Vec::new());
    let mut linear = true;
    let mut h = 1.0;
    while h >= 1e-6 {
        let (mut uh, mut uh_t) = (u.clone(), u_t.clone());
        uh.axpy(h, &du)?;
        uh_t.axpy(h * shift, &du)?;
        let mut rh = space.global_vector();
        ode.implicit_residual(t, &uh, &uh_t, &mut rh)?;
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

fn run<const D: usize>(env: &Env, mesh: &Mesh, degree: usize, model: &Heat) -> Result<()> {
    let options = env.options();
    let explicit = options.read("explicit", false, "step explicitly")?;
    let lumped = options.read("lumped", true, "lump the mass of explicit steps")?;
    let checks = options.read("dmts_check", false, "check the discretization")?;
    let errors = options.read("ts_monitor_error", false, "print the error at each step")?;
    let mut builder = SpaceBuilder::new(mesh).degree(degree);
    if model.sol != Solution::TrigTrig {
        builder = builder.dirichlet_boundary();
    }
    let space = builder.from_options(env.options())?.build()?;
    let mut ode: FeOde<f64, _, 1, D> = FeOde::new(&space, model, &[])?;
    ode.lump_mass(explicit && lumped)
        .set_from_options(options)?;
    let mut ts = Ts::<f64>::new(env.world());
    ts.set_max_time(1.0)
        .set_exact_final_time(ExactFinalTime::MatchStep);
    ts.set_from_options(options)?;
    let mut u = space.global_vector();
    if checks {
        check(&mut ode, 0.0, ts.time_step())?;
    }
    space.interpolate(model.solution(0.0), &mut u)?;
    let rank0 = env.world().rank() == 0;
    let info = ts.solve_monitored(&mut ode, &mut u, |ode, step, t, u| {
        if errors {
            let e = ode.l2_error(t, u, ode.model().solution(t))?;
            if rank0 {
                println!(
                    "Timestep: {step:04} time = {:<8} \t L_2 Error: [{}]",
                    cfmt::fmt_g_prec(t, 4),
                    cfmt::fmt_g_prec(e, 3)
                );
            }
        }
        Ok(())
    })?;
    if checks {
        check(&mut ode, info.time, ts.time_step())?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    options.section("ex45");
    let file: String = options.read("dm_plex_filename", String::new(), "Gmsh mesh file")?;
    let degree = options.read("temp_petscspace_degree", 1, "polynomial degree (1 or 2)")?;
    let sol: String = options.read(
        "sol_type",
        "quadratic_linear".to_owned(),
        "quadratic_linear, quadratic_trig, trig_linear, or trig_trig",
    )?;
    let sol = match sol.as_str() {
        "quadratic_linear" => Solution::QuadraticLinear,
        "quadratic_trig" => Solution::QuadraticTrig,
        "trig_linear" => Solution::TrigLinear,
        "trig_trig" => Solution::TrigTrig,
        s => bail!(Options, "unknown -sol_type {s}"),
    };
    if file.is_empty() {
        bail!(Options, "give a mesh with -dm_plex_filename");
    }
    let mesh = Mesh::read_gmsh(env.world(), &file)?.distribute()?;
    let mesh = mesh.refine_from_options(env.options())?;
    let model = Heat { sol };
    match mesh.dim() {
        2 => run::<2>(&env, &mesh, degree, &model)?,
        3 => run::<3>(&env, &mesh, degree, &model)?,
        d => bail!(Unsupported, "ex45 runs on 2-D and 3-D meshes, not {d}-D"),
    }
    env.finalize()
}
