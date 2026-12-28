//! Nonlinear driven cavity in 2-D, as PETSc's src/snes/tutorials/ex19.c.
//!
//! The velocity-vorticity formulation couples the velocity (u, v), the vorticity omega, and the
//! temperature T on the unit square:
//!
//!   - lap(u) - d(omega)/dy = 0
//!   - lap(v) + d(omega)/dx = 0
//!   - lap(omega) + div([u omega, v omega]) - Gr dT/dx = 0
//!   - lap(T) + Pr div([u T, v T]) = 0
//!
//! The lid moves with velocity -lidvelocity, and buoyancy drives the flow with the Grashof
//! number. Five-point finite differences with upwinding for convection give the residual. Newton's
//! method solves it with the exact Jacobian, which the solver derives from the same residual code
//! by automatic differentiation. `-snes_jacobian fd` uses finite differences with coloring, as C
//! PETSc's example does, and `-snes_jacobian ad_product` is matrix-free with exact products.
//! With `-device cuda` (feature `cuda`), the residual in `cavity.rs`, which `build.rs` also
//! compiles for GPUs, runs on the GPU with its AD Jacobian and products.
//!
//! Options: -lidvelocity, -prandtl, and -grashof set the parameters, -scalar (f64|f32) the scalar
//! type, the grid reads the -da_ options (default 4 by 4, refine with -da_refine), and the solver
//! reads the -snes_, -ksp_, and -pc_ options. For example:
//!
//!   mpiexec -n 2 snes-cavity -da_refine 3 -snes_monitor -ksp_type fgmres

use oxpetsc::{
    Comm, Da, DaBuilder, Env, GridResidual, Options, RealScalar, Result, Scalar, Snes, Stencil,
    Vector, cfmt,
};

mod cavity;

use cavity::Cavity;

#[derive(Clone, Copy, PartialEq)]
enum ScalarType {
    F64,
    F32,
}

oxpetsc::option_choices!(ScalarType {
    "f64" => ScalarType::F64,
    "f32" => ScalarType::F32,
});

struct Params {
    lid: f64,
    prandtl: f64,
    grashof: f64,
}

fn main() -> Result<()> {
    let env = Env::init()?;
    // The residual's GPU code, for -device cuda.
    oxpetsc::load_device_kernels(oxpetsc::device_kernels!(cavity));
    let options = env.options();
    options.section("snes-cavity");
    match options.read("scalar", ScalarType::F64, "scalar type")? {
        ScalarType::F64 => run::<f64>(env.world(), options)?,
        ScalarType::F32 => run::<f32>(env.world(), options)?,
    }
    env.finalize()
}

fn run<T: RealScalar>(comm: &Comm, options: &Options) -> Result<()> {
    let da = DaBuilder::new_2d(comm, 4, 4)
        .dof(4)
        .stencil(Stencil::Star)
        .stencil_width(1)
        .set_from_options(options)?
        .build()?;
    let params = Params {
        lid: options
            .read_optional("lidvelocity", "1/(mx my)", "lid velocity")?
            .unwrap_or(1.0 / (da.mx() * da.my()) as f64),
        prandtl: options.read("prandtl", 1.0, "Prandtl number")?,
        grashof: options.read("grashof", 1.0, "Grashof number")?,
    };
    options.read(
        "contours",
        false,
        "draw contour plots (not supported, ignored)",
    )?;

    let mut snes = Snes::<T>::new(comm);
    snes.set_from_options(options)?;
    if comm.rank() == 0 {
        println!(
            "lid velocity = {}, prandtl # = {}, grashof # = {}",
            cfmt::fmt_g_point(params.lid),
            cfmt::fmt_g_point(params.prandtl),
            cfmt::fmt_g_point(params.grashof)
        );
    }

    let mut x = da.global_vector();
    initial_guess(&params, &da, &mut x)?;
    let cavity = Cavity::new(params.lid, params.prandtl, params.grashof);
    let info = snes.solve(&mut GridResidual::new(&da, &cavity)?, &mut x)?;
    if comm.rank() == 0 {
        println!("Number of SNES iterations = {}", info.iterations);
    }
    Ok(())
}

/// Motionless fluid and the equilibrium temperature.
fn initial_guess<T: Scalar>(p: &Params, da: &Da, x: &mut Vector<T>) -> Result<()> {
    let dx = 1.0 / (da.mx() - 1) as f64;
    let heated = if p.grashof > 0.0 { 1.0 } else { 0.0 };
    let r = da.owned();
    // A host view works in any memory space, with a copy where the vector is not on the host.
    let mut host = x.host_view_mut();
    let mut x = da.owned_view::<T, 4>(&mut host)?;
    for j in r.ys..r.ye {
        for i in r.xs..r.xe {
            x[(i, j)] = [
                T::zero(),
                T::zero(),
                T::zero(),
                T::from_f64(heated * i as f64 * dx),
            ];
        }
    }
    Ok(())
}
