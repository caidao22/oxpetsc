//! Sensitivities of an integral cost of a generator's swing equation, as PETSc's
//! src/ts/tutorials/power_grid/ex9adj.c.
//!
//! `theta' = omega_b (omega - omega_s)` and
//! `omega' = (Pm - Pmax sin(theta) - D (omega - omega_s)) omega_s / (2 H)`, with a fault that sets
//! `Pmax = 0` for `tf < t < tcl`. The cost `∫ c max(0, theta - u_s)^beta dt - Pm` penalizes the
//! rotor angle leaving its limit. The adjoint gives its derivatives with respect to the initial
//! state and to `Pm`, parameter 0, with the integral evaluated by the integrator's quadrature.
//!
//! Options: -Inertia, -D, -Pmax, -Pm, -tf, -tcl, -u (initial state), -du (perturbation of it),
//! and the -ts_ options. For example:
//!
//!   ts-generator -ts_adapt_type none -ts_type cn

use oxpetsc::cfmt::{fmt_g, fmt_g_point};
use oxpetsc::{
    Cost, Env, GridOde, Model, Params, Patch, RealScalar, Result, Scalar, Terms, Ts, bail,
};

/// The swing equation with `Pm` as parameter 0.
struct Swing {
    h: f64,
    d: f64,
    omega_b: f64,
    omega_s: f64,
    pmax: f64,
    tf: f64,
    tcl: f64,
}

impl Model<2> for Swing {
    fn eval<S: Scalar>(&self, t: f64, u: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
        let c = S::from_f64;
        let [theta, omega] = *u.center();
        // A short circuit at the generator terminal drives the electrical output to 0.
        let pmax = if t > self.tf && t < self.tcl {
            0.0
        } else {
            self.pmax
        };
        let dw = omega - c(self.omega_s);
        eq.nonstiff = [
            c(self.omega_b) * dw,
            (p.global(0) - c(pmax) * theta.sin() - c(self.d) * dw)
                * c(self.omega_s / (2.0 * self.h)),
        ];
    }
}

/// `c max(0, theta - u_s)^beta`.
struct Excess {
    c: f64,
    u_s: f64,
    beta: u32,
}

impl Cost<2> for Excess {
    const TERMINAL: bool = false;

    fn costs(&self) -> usize {
        1
    }

    fn integrand<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, _p: &Params<S>, r: &mut [S]) {
        let d = u.center()[0] - S::from_f64(self.u_s);
        if d.re().to_f64() > 0.0 {
            r[0] = S::from_f64(self.c) * (0..self.beta).fold(S::one(), |a, _| a * d);
        }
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
    options.section("ts-generator");
    let h = options.read("Inertia", 5.0, "inertia H")?;
    let d = options.read("D", 5.0, "damping D")?;
    let pmax = options.read("Pmax", 1.1378 / 0.545, "maximum electrical power")?;
    let pm = options.read("Pm", 1.1, "mechanical power")?;
    let mut tf = options.read("tf", 0.1, "time to start fault")?;
    let mut tcl = options.read("tcl", 0.2, "time to end fault")?;
    if options.read(
        "ensemble",
        false,
        "ensemble of initial states (not offered)",
    )? {
        bail!(Unsupported, "-ensemble is not ported");
    }
    let mut u0 = vec![f64::asin(pm / pmax), 1.0];
    let given = options.contains("u") || options.contains("du");
    u0 = options.read("u", u0, "initial state")?;
    let du = options.read("du", vec![0.0, 0.0], "perturbation of the initial state")?;
    if u0.len() != 2 || du.len() != 2 {
        bail!(Options, "-u and -du need two values");
    }
    if given {
        (tf, tcl) = (-1.0, -1.0);
    }
    let model = Swing {
        h,
        d,
        omega_b: 120.0 * std::f64::consts::PI,
        omega_s: 1.0,
        pmax,
        tf,
        tcl,
    };
    let cost = Excess {
        c: 10000.0,
        u_s: 1.0,
        beta: 2,
    };

    let da = Ts::<f64>::system_grid(comm, 2)?;
    let mut ts = Ts::<f64>::new(comm);
    ts.set_max_time(10.0).set_time_step(0.01);
    ts.set_from_options(options)?;
    let mut u = da.global_vector::<f64>();
    u.as_mut_slice()
        .copy_from_slice(&[u0[0] + du[0], u0[1] + du[1]]);
    let params = [pm];
    let mut ode = GridOde::new(&da, &model, &params)?;
    let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
    view(u.as_slice());

    let mut lambda = [da.global_vector::<f64>()];
    let mut mu = vec![vec![-1.0]];
    let mut q = [0.0];
    rec.adjoint_with_cost(&cost, &mut lambda, &mut mu, &mut q)?;

    println!("\n sensitivity wrt initial conditions: d[Psi(tf)]/d[phi0]  d[Psi(tf)]/d[omega0]");
    view(lambda[0].as_slice());
    view(&mu[0]);
    view(&q);
    println!("\n cost function={}", fmt_g(q[0] - pm));
    // theta(0) = asin(Pm / Pmax) also depends on Pm.
    let dtheta0 = 1.0 / (1.0 - (pm / pmax) * (pm / pmax)).sqrt() / pmax;
    let sensip = dtheta0 * lambda[0].as_slice()[0] + mu[0][0];
    println!("\n sensitivity wrt parameter pm: {sensip:.7} ");
    env.finalize()
}
