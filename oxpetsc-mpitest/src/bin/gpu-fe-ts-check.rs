//! Checks adjoints and tangents of finite element time stepping in CUDA memory against the host:
//! the heat equation of ex45 on a mesh, with implicit and explicit steps and checkpoints.

use oxpetsc::{
    Comm, Device, Env, FeOde, FeTimeModel, HessianProduct, MemSpace, Mesh, Options, Result,
    SpaceBuilder, Ts, Vector,
};

#[path = "../../../oxpetsc/examples/fe-heat/heat.rs"]
#[allow(dead_code)]
mod heat;
use heat::{Heat, Solution};

#[path = "../kernels/fe_bruss.rs"]
#[allow(dead_code)]
mod fe_bruss;
use fe_bruss::{FeBruss, FeBrussP, FeObjective};

/// Everything the second-order run returns.
type Second = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// The Brusselator with parameters and a cost: the gradient, the tangent, and the Hessian product.
fn run_second<M: FeTimeModel<2, 2>>(
    comm: &Comm,
    model: &M,
    options: &Options,
    mesh_file: &str,
    on: MemSpace,
) -> Result<Second> {
    let mesh = Mesh::read_gmsh(comm, mesh_file)?.distribute()?;
    let space = SpaceBuilder::new(&mesh)
        .components(2)
        .dirichlet_boundary()
        .build()?;
    let p = [1.0, 3.0];
    let mut ode: FeOde<f64, _, 2, 2> = FeOde::new(&space, model, &p)?;
    ode.set_from_options(options)?;
    let mut ts = Ts::<f64>::new(comm);
    ts.set_from_options(options)?;
    let mut u = space.global_vector::<f64>();
    space.interpolate(|x: &[f64]| vec![1.0 + 0.5 * x[0], 3.0 + 0.2 * x[1]], &mut u)?;
    assert_eq!(u.layout().space(), on);
    let mut du = space.global_vector::<f64>();
    for (k, v) in du.host_view_mut().iter_mut().enumerate() {
        *v = 0.1 * (0.37 * k as f64).cos();
    }
    let mut rec = ts.solve_recorded(&mut ode, &mut u)?;
    let mut lambda = [space.global_vector::<f64>(), space.global_vector::<f64>()];
    let mut mu = vec![vec![0.0; 2]; 2];
    let mut q = [0.0; 2];
    rec.adjoint_with_cost(&FeObjective, &mut lambda, &mut mu, &mut q)?;
    let mut dt: Vector<f64> = space.global_vector();
    rec.tangent(&du, &[0.3, -0.2], &mut dt)?;
    let mut hu = [space.global_vector::<f64>(), space.global_vector::<f64>()];
    let mut hp = vec![vec![0.0; 2]; 2];
    let mut l2 = [space.global_vector::<f64>(), space.global_vector::<f64>()];
    let (mut m2, mut q2) = (vec![vec![0.0; 2]; 2], [0.0; 2]);
    let hv = HessianProduct {
        du0: &du,
        dp: &[0.3, -0.2],
        hu: &mut hu,
        hp: &mut hp,
    };
    rec.hessian_product_with_cost(&FeObjective, &mut l2, &mut m2, &mut q2, hv)?;
    Ok((
        lambda.iter().flat_map(|l| l.host_view().to_vec()).collect(),
        mu.concat(),
        dt.host_view().to_vec(),
        hu.iter().flat_map(|l| l.host_view().to_vec()).collect(),
        hp.concat(),
        u.host_view().to_vec(),
    ))
}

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
    oxpetsc::load_device_kernels(oxpetsc::device_kernels!(fe_bruss));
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
            "-ts_cost_device require -ts_time_step 0.02 -ts_max_time 0.2 -snes_rtol 1e-13 -snes_atol 1e-14 \
             -ksp_rtol 1e-14 -ksp_type cg -pc_type jacobi {opts}"
        ));
        let host = run(world, &options, mesh, MemSpace::Host)?;
        let dev = run(&gpu, &options, mesh, MemSpace::Cuda)?;
        close(&format!("{opts} u"), &dev.0, &host.0);
        close(&format!("{opts} lambda"), &dev.1, &host.1);
        close(&format!("{opts} tangent"), &dev.2, &host.2);
        checked += 1;
    }
    for opts in [
        "-ts_type beuler",
        "-ts_type cn",
        "-ts_type rk -ts_rk_type 4",
    ] {
        let options = Options::new();
        options.parse_str(&format!(
            "-ts_time_step 0.02 -ts_max_time 0.1 -snes_rtol 1e-13 -snes_atol 1e-14 \
             -ksp_rtol 1e-14 -ksp_type cg -pc_type jacobi {opts}"
        ));
        let host = run_second(world, &FeBruss, &options, mesh, MemSpace::Host)?;
        let dev = run_second(&gpu, &FeBruss, &options, mesh, MemSpace::Cuda)?;
        close(&format!("{opts} cost lambda"), &dev.0, &host.0);
        close(&format!("{opts} cost mu"), &dev.1, &host.1);
        close(&format!("{opts} cost tangent"), &dev.2, &host.2);
        close(&format!("{opts} hessian hu"), &dev.3, &host.3);
        close(&format!("{opts} hessian hp"), &dev.4, &host.4);
        checked += 1;
    }
    // Dirichlet values that depend on a parameter: the cost passes run on the host.
    let options = Options::new();
    options.parse_str(
        "-ts_time_step 0.02 -ts_max_time 0.1 -snes_rtol 1e-13 -snes_atol 1e-14 \
         -ksp_rtol 1e-14 -ksp_type cg -pc_type jacobi -ts_type cn",
    );
    let host = run_second(world, &FeBrussP, &options, mesh, MemSpace::Host)?;
    let dev = run_second(&gpu, &FeBrussP, &options, mesh, MemSpace::Cuda)?;
    close("p-dependent bc lambda", &dev.0, &host.0);
    close("p-dependent bc mu", &dev.1, &host.1);
    close("p-dependent bc hessian hp", &dev.4, &host.4);
    checked += 1;
    if world.rank() == 0 {
        println!(
            "gpu-fe-ts-check: ok on {} processes, {checked} runs",
            world.size()
        );
    }
    env.finalize()
}
