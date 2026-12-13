//! Checks tangents, adjoints, and Hessian-vector products of time integrators against central
//! differences. Run it with any number of processes.

use oxpetsc::{
    Boundary, Cost, DaBuilder, Env, GridOde, HessianProduct, Model, NormType, Options, Params,
    Patch, Result, Scalar, Terms, Ts, Vector,
};

const N: i64 = 16;

/// The gradients for the initial state and the parameters, and their Hessian products.
type Derivatives = (Vector<f64>, Vec<f64>, Vector<f64>, Vec<f64>);

/// The Brusselator with diffusion and the mass `[1 + u^2 / 2, 2]`, `p = [a, b]`.
struct Brusselator;

impl Model<2> for Brusselator {
    fn eval<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
        let c = S::from_f64;
        let [u, v] = x[0];
        let (w, e) = (x[-1], x[1]);
        let s = c(0.02 * (N * N) as f64);
        eq.stiff = [
            (w[0] - c(2.0) * u + e[0]) * s,
            (w[1] - c(2.0) * v + e[1]) * s,
        ];
        let (a, b) = (p.global(0), p.global(1));
        eq.nonstiff = [a - (b + S::one()) * u + u * u * v, b * u - u * u * v];
        eq.mass = [S::one() + c(0.5) * u * u, c(2.0)];
    }
}

/// `b u_11(T)^2 + ∫ sum of u_i u_{i+1} + a v_i^2 dt`.
struct Objective;

impl Cost<2> for Objective {
    fn costs(&self) -> usize {
        1
    }

    fn integrand<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, p: &Params<S>, r: &mut [S]) {
        let [u, v] = x[0];
        r[0] = u * x[1][0] + p.global(0) * v * v;
    }

    fn terminal<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, p: &Params<S>, phi: &mut [S]) {
        if x.i() == 11 {
            phi[0] = p.global(1) * x[0][0] * x[0][0];
        }
    }
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let world = env.world();
    let da = DaBuilder::new_1d(world, N)
        .boundary(&[Boundary::Periodic])
        .dof(2)
        .build()?;
    let xs = da.owned().xs;
    let fill = |f: &dyn Fn(f64, usize) -> f64| {
        let mut v = da.global_vector::<f64>();
        for (k, x) in v.as_mut_slice().iter_mut().enumerate() {
            *x = f((xs + k as i64 / 2) as f64, k % 2);
        }
        v
    };
    let u0 = fill(&|i, c| {
        if c == 0 {
            1.0 + 0.5 * (0.5 * i).sin()
        } else {
            3.0
        }
    });
    let du = fill(&|i, c| 0.1 * ((2.0 * i + c as f64) * 0.7).cos());
    let dp = [0.3, -0.2];
    let p0 = [1.0, 3.0];
    let mut out = String::new();
    for opts in [
        "-ts_type cn",
        "-ts_type rk -ts_rk_type 4 -ts_trajectory_max_cps_ram 3",
    ] {
        let options = Options::new();
        options.parse_str(&format!(
            "-ts_time_step 0.01 -ts_max_time 0.1 -snes_rtol 1e-13 -snes_atol 1e-14 \
             -ksp_rtol 1e-14 {opts}"
        ));
        // The gradient of the cost, and with a direction its Hessian product.
        let run = |u0: &Vector<f64>, p: &[f64], dir: bool| -> Result<Derivatives> {
            let mut ts = Ts::new(world);
            ts.set_from_options(&options)?;
            let mut u = u0.clone();
            let mut ode = GridOde::new(&da, &Brusselator, p)?;
            let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
            let mut lambda = [da.global_vector::<f64>()];
            let mut mu = vec![vec![0.0; 2]];
            let mut q = [0.0];
            let mut hu = [da.global_vector::<f64>()];
            let mut hp = vec![vec![0.0; 2]];
            if dir {
                let hv = HessianProduct {
                    du0: &du,
                    dp: &dp,
                    hu: &mut hu,
                    hp: &mut hp,
                };
                rec.hessian_product_with_cost(&Objective, &mut lambda, &mut mu, &mut q, hv)?;
            } else {
                rec.adjoint_with_cost(&Objective, &mut lambda, &mut mu, &mut q)?;
            }
            let [l] = lambda;
            let [h] = hu;
            Ok((l, mu.remove(0), h, hp.remove(0)))
        };
        let (_, _, hu, hp) = run(&u0, &p0, true)?;
        let h = 1e-4;
        let shifted = |s: f64| {
            let mut u = u0.clone();
            u.axpy(s * h, &du)?;
            run(&u, &[p0[0] + s * h * dp[0], p0[1] + s * h * dp[1]], false)
        };
        let ((mut fu, fp), (gm, gpm)) = {
            let (lp, mp, _, _) = shifted(1.0)?;
            let (lm, mm, _, _) = shifted(-1.0)?;
            ((lp, mp), (lm, mm))
        };
        fu.axpy(-1.0, &gm)?;
        fu.scale(1.0 / (2.0 * h));
        fu.axpy(-1.0, &hu)?;
        let err = fu.norm(NormType::Infinity)? / hu.norm(NormType::Infinity)?;
        assert!(
            err < 1e-8,
            "{opts}: hu differs from central differences by {err:e}"
        );
        for k in 0..2 {
            let f = (fp[k] - gpm[k]) / (2.0 * h);
            assert!(
                (f - hp[k]).abs() < 1e-9 * f.abs().max(1.0),
                "{opts}: hp[{k}] {} fd {f}",
                hp[k]
            );
        }
        // The tangent of the final state against central differences of the forward run.
        let final_state = |s: f64| -> Result<Vector<f64>> {
            let mut ts = Ts::new(world);
            ts.set_from_options(&options)?;
            let mut u = u0.clone();
            u.axpy(s * h, &du)?;
            let p = [p0[0] + s * h * dp[0], p0[1] + s * h * dp[1]];
            ts.solve(&mut GridOde::new(&da, &Brusselator, &p)?, &mut u)?;
            Ok(u)
        };
        let mut fd = final_state(1.0)?;
        fd.axpy(-1.0, &final_state(-1.0)?)?;
        fd.scale(1.0 / (2.0 * h));
        let mut ts = Ts::new(world);
        ts.set_from_options(&options)?;
        let mut u = u0.clone();
        let mut ode = GridOde::new(&da, &Brusselator, &p0)?;
        let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
        let mut dt = da.global_vector::<f64>();
        rec.tangent(&du, &dp, &mut dt)?;
        fd.axpy(-1.0, &dt)?;
        let err = fd.norm(NormType::Infinity)? / dt.norm(NormType::Infinity)?;
        assert!(
            err < 1e-7,
            "{opts}: du(T) differs from central differences by {err:e}"
        );
        out += &format!(" {:.8e} {:.8e}", hp[0], hp[1]);
    }
    if world.rank() == 0 {
        println!("ts-check: ok on {} processes, hp{out}", world.size());
    }
    Ok(())
}
