//! Checks adjoints and tangents of finite element time stepping in CUDA memory against the host:
//! the heat equation of ex45 on a mesh, with implicit and explicit steps and checkpoints.

use oxpetsc::{
    Comm, Device, Env, FeOde, MemSpace, Mesh, Options, Result, SpaceBuilder, Ts, Vector,
};

#[path = "../../../oxpetsc/examples/ex45/heat.rs"]
#[allow(dead_code)]
mod heat;
use heat::{Heat, Solution};

fn run(
    comm: &Comm,
    options: &Options,
    mesh_file: &str,
    on: MemSpace,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let mesh = Mesh::read_gmsh(comm, mesh_file)?.distribute()?;
    let space = SpaceBuilder::new(&mesh)
        .degree(2)
        .dirichlet_boundary()
        .build()?;
    let model = Heat {
        sol: Solution::QuadraticTrig,
    };
    let mut ode: FeOde<f64, _, 1, 2> = FeOde::new(&space, &model, &[])?;
    let mut ts = Ts::<f64>::new(comm);
    ts.set_from_options(options)?;
    let mut u = space.global_vector::<f64>();
    space.interpolate(
        |x: &[f64]| vec![1.0 + x[0] * x[0] + 0.5 * (3.0 * x[1]).sin()],
        &mut u,
    )?;
    assert_eq!(u.layout().space(), on);
    let mut du = space.global_vector::<f64>();
    for (k, v) in du.host_view_mut().iter_mut().enumerate() {
        *v = 0.1 * (0.37 * k as f64).cos();
    }
    let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
    let mut lambda = [space.global_vector::<f64>()];
    for (k, v) in lambda[0].host_view_mut().iter_mut().enumerate() {
        *v = (0.21 * k as f64).sin();
    }
    rec.adjoint(&mut lambda, &mut [])?;
    let mut dt: Vector<f64> = space.global_vector();
    rec.tangent(&du, &[], &mut dt)?;
    Ok((
        u.host_view().to_vec(),
        lambda[0].host_view().to_vec(),
        dt.host_view().to_vec(),
    ))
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
    oxpetsc::load_device_kernels(oxpetsc::device_kernels!(heat));
    let world = env.world();
    let gpu = world.with_device(Device::on(world, MemSpace::Cuda)?);
    let mesh = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../oxpetsc-dm/meshes/square-2.2-ascii.msh"
    );
    let mut checked = 0;
    for opts in [
        "-ts_type beuler",
        "-ts_type cn",
        "-ts_type rk -ts_rk_type 4",
        "-ts_type beuler -ts_trajectory_max_cps_ram 3",
    ] {
        let options = Options::new();
        options.parse_str(&format!(
            "-ts_time_step 0.02 -ts_max_time 0.2 -snes_rtol 1e-13 -snes_atol 1e-14 \
             -ksp_rtol 1e-14 -ksp_type cg -pc_type jacobi {opts}"
        ));
        let host = run(world, &options, mesh, MemSpace::Host)?;
        let dev = run(&gpu, &options, mesh, MemSpace::Cuda)?;
        close(&format!("{opts} u"), &dev.0, &host.0);
        close(&format!("{opts} lambda"), &dev.1, &host.1);
        close(&format!("{opts} tangent"), &dev.2, &host.2);
        checked += 1;
    }
    if world.rank() == 0 {
        println!(
            "gpu-fe-ts-check: ok on {} processes, {checked} runs",
            world.size()
        );
    }
    env.finalize()
}
