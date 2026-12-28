//! Sensitivities of the van der Pol oscillator, as PETSc's src/ts/tutorials/ex20adj.c.
//!
//! `y' = z`, `z' = mu ((1 - y^2) z - y)` from `y(0) = 2` and a `z(0)` that depends on `mu`. The
//! adjoint gives the derivatives of `y` and `z` at the final time with respect to the initial
//! state and to `mu`. The model is written once; C's three forms (implicit, explicit, IMEX)
//! become the integrator choice, and the term labeled stiff is the one IMEX methods treat
//! implicitly.
//!
//! Options: -mu (default 1000), -implicitform (default true: Crank-Nicolson; false: RK),
//! -imexform (ARKIMEX), and the -ts_, -snes_, -ksp_, and -pc_ options. For example:
//!
//!   ts-vanderpol -ts_type cn -ts_time_step 0.001 -mu 100000 -ts_max_steps 15

use oxpetsc::cfmt::fmt_g_point;
use oxpetsc::{Env, GridOde, Model, Params, Patch, Result, Scalar, Terms, Ts, TsType, bail};

/// The van der Pol oscillator with `mu` as parameter 0.
struct VanDerPol;

impl Model<2> for VanDerPol {
    fn eval<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
        let [y, z] = *u.center();
        eq.nonstiff = [z, S::zero()];
        eq.stiff = [S::zero(), p.global(0) * ((S::one() - y * y) * z - y)];
    }
}

fn view(v: &[f64]) {
    println!("Vec Object: 1 MPI process\n  type: seq");
    for x in v {
        println!("{}", fmt_g_point(*x));
    }
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    let comm = env.world();
    options.section("ts-vanderpol");
    let mu = options.read("mu", 1.0e3, "stiffness parameter")?;
    let implicit = options.read("implicitform", true, "Crank-Nicolson, or RK if false")?;
    let imex = options.read("imexform", false, "ARKIMEX")?;
    if options.read("monitor", false, "output at multiples of 0.1 (not offered)")? {
        bail!(
            Unsupported,
            "-monitor needs TSInterpolate, which oxpetsc does not offer"
        );
    }

    let da = Ts::<f64>::system_grid(comm, 2)?;
    let mut ts = Ts::<f64>::new(comm);
    ts.set_type(match (imex, implicit) {
        (true, _) => TsType::Arkimex,
        (false, true) => TsType::Cn,
        (false, false) => TsType::Rk,
    });
    ts.set_max_time(0.5).set_time_step(0.001);
    ts.set_from_options(options)?;

    let mut u = da.global_vector::<f64>();
    u.as_mut_slice().copy_from_slice(&[
        2.0,
        -2.0 / 3.0 + 10.0 / (81.0 * mu) - 292.0 / (2187.0 * mu * mu),
    ]);
    let params = [mu];
    let mut ode = GridOde::new(&da, &VanDerPol, &params)?;
    let mut rec = ts.solve_recorded(&mut ode, &mut u)?;

    let mut lambda = [da.global_vector::<f64>(), da.global_vector::<f64>()];
    lambda[0].as_mut_slice().copy_from_slice(&[1.0, 0.0]);
    lambda[1].as_mut_slice().copy_from_slice(&[0.0, 1.0]);
    let mut mup = vec![vec![0.0], vec![0.0]];
    rec.adjoint(&mut lambda, &mut mup)?;

    let dz0 = -10.0 / (81.0 * mu * mu) + 2.0 * 292.0 / (2187.0 * mu * mu * mu);
    let names = ["y", "z"];
    for (c, name) in names.iter().enumerate() {
        println!("\n sensitivity wrt initial conditions: d[{name}(tf)]/d[y0]  d[{name}(tf)]/d[z0]");
        view(lambda[c].as_slice());
    }
    for (c, name) in names.iter().enumerate() {
        // C's output spells the second heading this way.
        let word = if c == 0 { "sensitivity" } else { "sensivitity" };
        let derp = lambda[c].as_slice()[1] * dz0 + mup[c][0];
        println!(
            "\n {word} wrt parameters: d[{name}(tf)]/d[mu]\n{}",
            fmt_g_point(derp)
        );
    }
    env.finalize()
}
