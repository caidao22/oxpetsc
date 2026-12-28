//! Checks that time stepping and adjoints of a grid model in CUDA memory agree with the host's,
//! with parameters and integral costs. Run it with any number of processes.

use oxpetsc::{
    Boundary, Comm, Cost, DaBuilder, Device, Env, GridOde, HessianProduct, MemSpace, Options,
    Params, Patch, Result, Scalar, Ts, Vector,
};

#[path = "../kernels/brusselator.rs"]
mod brusselator;
use brusselator::{Brusselator, N};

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

/// The final state, the gradients of the cost with respect to the initial state and the
/// parameters, the cost, and the tangent of the final state, in host memory.
struct Results {
    u: Vec<f64>,
    lambda: Vec<f64>,
    mu: Vec<f64>,
    q: f64,
    tangent: Vec<f64>,
    // The Hessian product of the cost along the direction (du, dp), with a cost only.
    hu: Vec<f64>,
    hp: Vec<f64>,
}

fn run(comm: &Comm, options: &Options, cost: bool) -> Result<Results> {
    let da = DaBuilder::new_1d(comm, N)
        .boundary(&[Boundary::Periodic])
        .dof(2)
        .build()?;
    let xs = da.owned().xs;
    let fill = |f: &dyn Fn(f64, usize) -> f64| -> Result<Vector<f64>> {
        let mut v = da.global_vector::<f64>();
        for (k, x) in v.host_view_mut().iter_mut().enumerate() {
            *x = f((xs + k as i64 / 2) as f64, k % 2);
        }
        Ok(v)
    };
    let mut u = fill(&|i, c| {
        if c == 0 {
            1.0 + 0.5 * (0.5 * i).sin()
        } else {
            3.0
        }
    })?;
    let du = fill(&|i, c| 0.1 * ((2.0 * i + c as f64) * 0.7).cos())?;
    let p = [1.0, 3.0];
    let model = Brusselator::new();
    let mut ts = Ts::new(comm);
    ts.set_from_options(options)?;
    let mut ode = GridOde::new(&da, &model, &p)?;
    let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
    let mut lambda = [da.global_vector::<f64>()];
    let mut mu = vec![vec![0.0; 2]];
    let mut q = [0.0];
    if cost {
        rec.adjoint_with_cost(&Objective, &mut lambda, &mut mu, &mut q)?;
    } else {
        lambda[0].host_view_mut()[xs as usize % 2] = 1.0;
        rec.adjoint(&mut lambda, &mut mu)?;
    }
    let mut dt = da.global_vector::<f64>();
    rec.tangent(&du, &[0.3, -0.2], &mut dt)?;
    let (mut hu, mut hp) = ([da.global_vector::<f64>()], vec![vec![0.0; 2]]);
    if cost {
        let mut l2 = [da.global_vector::<f64>()];
        let (mut m2, mut q2) = (vec![vec![0.0; 2]], [0.0]);
        let hv = HessianProduct {
            du0: &du,
            dp: &[0.3, -0.2],
            hu: &mut hu,
            hp: &mut hp,
        };
        rec.hessian_product_with_cost(&Objective, &mut l2, &mut m2, &mut q2, hv)?;
    }
    Ok(Results {
        u: u.host_view().to_vec(),
        lambda: lambda[0].host_view().to_vec(),
        mu: mu.remove(0),
        q: q[0],
        tangent: dt.host_view().to_vec(),
        hu: hu[0].host_view().to_vec(),
        hp: hp.remove(0),
    })
}

fn close(what: &str, a: &[f64], b: &[f64]) {
    let scale = b.iter().fold(1e-300_f64, |m, x| m.max(x.abs()));
    let diff = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(
        a.len() == b.len() && diff <= 1e-9 * scale,
        "{what}: the device differs from the host by {diff:e} (scale {scale:e})"
    );
}

fn main() -> Result<()> {
    let env = Env::init()?;
    oxpetsc::load_device_kernels(oxpetsc::device_kernels!(brusselator));
    let world = env.world();
    let gpu = world.with_device(Device::on(world, MemSpace::Cuda)?);
    let mut checked = 0;
    for opts in [
        "-ts_type cn",
        "-ts_type rk -ts_rk_type 4",
        "-ts_type rk -ts_rk_type 4 -ts_trajectory_max_cps_ram 3",
        "-ts_type cn -ts_trajectory_max_cps_ram 4 -ts_trajectory_memory_type revolve",
    ] {
        let options = Options::new();
        options.parse_str(&format!(
            "-ts_time_step 0.01 -ts_max_time 0.1 -snes_rtol 1e-13 -snes_atol 1e-14 \
             -ksp_rtol 1e-14 {opts}"
        ));
        for cost in [true, false] {
            let host = run(world, &options, cost)?;
            let dev = run(&gpu, &options, cost)?;
            let what = format!("{opts} (cost {cost})");
            close(&format!("{what} u"), &dev.u, &host.u);
            close(&format!("{what} lambda"), &dev.lambda, &host.lambda);
            close(&format!("{what} mu"), &dev.mu, &host.mu);
            close(&format!("{what} q"), &[dev.q], &[host.q]);
            close(&format!("{what} tangent"), &dev.tangent, &host.tangent);
            close(&format!("{what} hu"), &dev.hu, &host.hu);
            close(&format!("{what} hp"), &dev.hp, &host.hp);
            checked += 1;
        }
    }
    if world.rank() == 0 {
        println!(
            "gpu-ts-check: ok on {} processes, {checked} runs",
            world.size()
        );
    }
    Ok(())
}
