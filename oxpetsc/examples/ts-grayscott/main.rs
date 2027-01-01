//! Sensitivity of a reaction-diffusion system to its initial state, as PETSc's
//! src/ts/tutorials/advection-diffusion-reaction/ex5adj.c.
//!
//! The Gray-Scott equations on a periodic 2-D grid,
//! `u' = D1 lap u - u v^2 + gamma (1 - u)` and `v' = D2 lap v + u v^2 - (gamma + kappa) v`.
//! The adjoint gives the derivative of `u + v` at the center at the final time with respect to
//! the initial state. Diffusion is labeled stiff and reaction nonstiff, so IMEX methods treat
//! diffusion implicitly; Crank-Nicolson and RK use both terms.
//!
//! Options: -forwardonly, -implicitform (default true: Crank-Nicolson; false: RK),
//! -ts_adjoint_view_solution (print the gradient), -save_field (write the final state to a file), the -da_ options, and the -ts_, -snes_,
//! -ksp_, and -pc_ options. For example:
//!
//!   mpiexec -n 2 ts-grayscott -ts_max_steps 10 -ts_monitor -ts_adjoint_monitor -da_grid_x 20 -da_grid_y 20

use oxpetsc::cfmt::fmt_g_point;
use oxpetsc::{
    Boundary, Da, DaBuilder, Env, GlobalIndex, GridOde, ReduceOp, Result, Stencil, Ts, TsType,
    Vector,
};
use std::f64::consts::PI;

mod grayscott;
use grayscott::GrayScott;

fn initial_conditions(da: &Da, u: &mut Vector<f64>) -> Result<()> {
    let (hx, hy) = (2.5 / da.mx() as f64, 2.5 / da.my() as f64);
    let r = da.owned();
    let mut host = u.host_view_mut();
    let mut view = da.owned_view::<f64, 2>(&mut host)?;
    // PETSc's PetscApproximateGTE() and PetscApproximateLTE().
    let inside = |z: f64| (1.0 - 1e-10..=1.5 + 1e-10).contains(&z);
    for j in r.ys..r.ye {
        let y = j as f64 * hy;
        for i in r.xs..r.xe {
            let x = i as f64 * hx;
            let v = if inside(x) && inside(y) {
                (4.0 * PI * x).sin().powf(2.0) * (4.0 * PI * y).sin().powf(2.0) / 4.0
            } else {
                0.0
            };
            view[(i, j)] = [1.0 - 2.0 * v, v];
        }
    }
    Ok(())
}

/// Gathers a two-component grid vector on every process, in the natural ordering, and returns it
/// with the number of values each process owned.
fn gather(da: &Da, v: &Vector<f64>) -> Result<(Vec<f64>, Vec<f64>)> {
    let comm = da.comm();
    let (mx, my) = (da.mx() as usize, da.my() as usize);
    let mut all = vec![0.0; mx * my * 2];
    let r = da.owned();
    let host = v.host_view();
    let mut local = host.iter();
    for j in r.ys..r.ye {
        for i in r.xs..r.xe {
            for c in 0..2 {
                all[(j as usize * mx + i as usize) * 2 + c] = *local.next().expect("owned values");
            }
        }
    }
    comm.all_reduce_in_place(&mut all, ReduceOp::Sum)?;
    let mut sizes = vec![0.0; comm.size()];
    sizes[comm.rank()] = v.layout().local_size() as f64;
    comm.all_reduce_in_place(&mut sizes, ReduceOp::Sum)?;
    Ok((all, sizes))
}

/// Prints a grid vector in the natural ordering, as PETSc's `VecView()` of a DMDA vector.
fn view(da: &Da, v: &Vector<f64>) -> Result<()> {
    let comm = da.comm();
    let (all, sizes) = gather(da, v)?;
    if comm.rank() == 0 {
        let n = comm.size();
        let procs = if n == 1 { "process" } else { "processes" };
        let kind = if n == 1 { "seq" } else { "mpi" };
        println!("Vec Object: {n} MPI {procs}\n  type: {kind}");
        let mut start = 0;
        for (p, &size) in sizes.iter().enumerate() {
            if n > 1 {
                println!("Process [{p}]");
            }
            for x in &all[start..start + size as usize] {
                println!("{}", fmt_g_point(*x));
            }
            start += size as usize;
        }
    }
    Ok(())
}

/// Writes the grid vector to a text file, one row per grid point: `i j u v`.
fn save(da: &Da, v: &Vector<f64>, path: &str) -> Result<()> {
    let (all, _) = gather(da, v)?;
    if da.comm().rank() == 0 {
        let mx = da.mx() as usize;
        let text: String = all
            .chunks(2)
            .enumerate()
            .map(|(k, uv)| format!("{} {} {:e} {:e}\n", k % mx, k / mx, uv[0], uv[1]))
            .collect();
        std::fs::write(path, text)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let env = Env::init()?;
    // The model's GPU code, for -device cuda.
    oxpetsc::load_device_kernels(oxpetsc::device_kernels!(grayscott));
    let options = env.options();
    let comm = env.world();
    options.section("ts-grayscott");
    let forward_only = options.read("forwardonly", false, "no adjoint")?;
    let implicit = options.read("implicitform", true, "Crank-Nicolson, or RK if false")?;
    let view_gradient = options.read("ts_adjoint_view_solution", false, "print the gradient")?;
    let save_field: String = options.read(
        "save_field",
        String::new(),
        "write the final state to this file, one row per grid point: i j u v",
    )?;
    let da = DaBuilder::new_2d(comm, 64, 64)
        .boundary(&[Boundary::Periodic, Boundary::Periodic])
        .stencil(Stencil::Star)
        .stencil_width(1)
        .dof(2)
        .set_from_options(options)?
        .build()?;
    let (hx, hy) = (2.5 / da.mx() as f64, 2.5 / da.my() as f64);
    let model = GrayScott::new(1.0 / (hx * hx), 1.0 / (hy * hy));

    let mut ts = Ts::<f64>::new(comm);
    ts.set_type(if implicit { TsType::Cn } else { TsType::Rk });
    ts.set_max_time(200.0).set_time_step(0.5);
    ts.set_from_options(options)?;

    let mut u = da.global_vector::<f64>();
    initial_conditions(&da, &mut u)?;
    if forward_only {
        ts.solve(&mut GridOde::new(&da, &model, &[])?, &mut u)?;
        if !save_field.is_empty() {
            save(&da, &u, &save_field)?;
        }
        return env.finalize();
    }
    let mut ode = GridOde::new(&da, &model, &[])?;
    let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
    if !save_field.is_empty() {
        save(&da, &u, &save_field)?;
    }
    let mut lambda = [da.global_vector::<f64>()];
    let center = |m: GlobalIndex| (0.5 * (m - 1) as f64) as GlobalIndex;
    let (ic, jc) = (center(da.mx()), center(da.my()));
    if da.owned().contains((ic, jc)) {
        let mut host = lambda[0].host_view_mut();
        da.owned_view::<f64, 2>(&mut host)?[(ic, jc)] = [1.0, 1.0];
    }
    rec.adjoint(&mut lambda, &mut [])?;
    if view_gradient {
        view(&da, &lambda[0])?;
    }
    env.finalize()
}
