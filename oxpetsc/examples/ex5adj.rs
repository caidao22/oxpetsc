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
//! -ts_adjoint_view_solution (print the gradient), the -da_ options, and the -ts_, -snes_,
//! -ksp_, and -pc_ options. For example:
//!
//!   mpiexec -n 2 ex5adj -ts_max_steps 10 -ts_monitor -ts_adjoint_monitor -da_grid_x 20 -da_grid_y 20

use oxpetsc::cfmt::fmt_g_point;
use oxpetsc::{
    Boundary, Da, DaBuilder, Env, GlobalIndex, GridOde, Model, Params, Patch, ReduceOp, Result,
    Scalar, Stencil, Terms, Ts, TsType, Vector,
};
use std::f64::consts::PI;

struct GrayScott {
    sx: f64,
    sy: f64,
}

const D1: f64 = 8.0e-5;
const D2: f64 = 4.0e-5;
const GAMMA: f64 = 0.024;
const KAPPA: f64 = 0.06;

impl Model<2> for GrayScott {
    #[inline]
    fn eval<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, _p: &Params<S>, eq: &mut Terms<S, 2>) {
        let c = S::from_f64;
        let (sx, sy, two) = (c(self.sx), c(self.sy), c(2.0));
        let [uc, vc] = x[(0, 0)];
        let (w, e, s, n) = (x[(-1, 0)], x[(1, 0)], x[(0, -1)], x[(0, 1)]);
        let uxx = (-two * uc + w[0] + e[0]) * sx;
        let uyy = (-two * uc + s[0] + n[0]) * sy;
        let vxx = (-two * vc + w[1] + e[1]) * sx;
        let vyy = (-two * vc + s[1] + n[1]) * sy;
        eq.stiff = [c(D1) * (uxx + uyy), c(D2) * (vxx + vyy)];
        let uvv = uc * vc * vc;
        eq.nonstiff = [
            -uvv + c(GAMMA) * (S::one() - uc),
            uvv - c(GAMMA + KAPPA) * vc,
        ];
    }

    fn flops(&self) -> f64 {
        16.0
    }
}

fn initial_conditions(da: &Da, u: &mut Vector<f64>) -> Result<()> {
    let (hx, hy) = (2.5 / da.mx() as f64, 2.5 / da.my() as f64);
    let r = da.owned();
    let mut view = da.owned_view_mut::<f64, 2>(u)?;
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

/// Prints a grid vector in the natural ordering, as PETSc's `VecView()` of a DMDA vector.
fn view(da: &Da, v: &Vector<f64>) -> Result<()> {
    let comm = da.comm();
    let (mx, my) = (da.mx() as usize, da.my() as usize);
    let mut all = vec![0.0; mx * my * 2];
    let r = da.owned();
    let mut local = v.as_slice().iter();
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

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    let comm = env.world();
    options.section("ex5adj");
    let forward_only = options.read("forwardonly", false, "no adjoint")?;
    let implicit = options.read("implicitform", true, "Crank-Nicolson, or RK if false")?;
    let view_gradient = options.read("ts_adjoint_view_solution", false, "print the gradient")?;
    let da = DaBuilder::new_2d(comm, 64, 64)
        .boundary(&[Boundary::Periodic, Boundary::Periodic])
        .stencil(Stencil::Star)
        .stencil_width(1)
        .dof(2)
        .set_from_options(options)?
        .build()?;
    let (hx, hy) = (2.5 / da.mx() as f64, 2.5 / da.my() as f64);
    let model = GrayScott {
        sx: 1.0 / (hx * hx),
        sy: 1.0 / (hy * hy),
    };

    let mut ts = Ts::<f64>::new(comm);
    ts.set_type(if implicit { TsType::Cn } else { TsType::Rk });
    ts.set_max_time(200.0).set_time_step(0.5);
    ts.set_from_options(options)?;

    let mut u = da.global_vector::<f64>();
    initial_conditions(&da, &mut u)?;
    if forward_only {
        ts.solve(&mut GridOde::new(&da, &model, &[])?, &mut u)?;
        return env.finalize();
    }
    let mut ode = GridOde::new(&da, &model, &[])?;
    let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
    let mut lambda = [da.global_vector::<f64>()];
    let center = |m: GlobalIndex| (0.5 * (m - 1) as f64) as GlobalIndex;
    let (ic, jc) = (center(da.mx()), center(da.my()));
    if da.owned().contains((ic, jc)) {
        da.owned_view_mut::<f64, 2>(&mut lambda[0])?[(ic, jc)] = [1.0, 1.0];
    }
    rec.adjoint(&mut lambda, &mut [])?;
    if view_gradient {
        view(&da, &lambda[0])?;
    }
    env.finalize()
}
