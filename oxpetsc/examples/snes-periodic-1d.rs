//! `u'' = f` with periodic boundaries in 1-D, as PETSc's src/snes/tutorials/ex78.c.
//!
//! The problem is linear but solved by Newton's method, to show periodic grids: the stencil at
//! point 0 reads the ghost point -1, which holds point `m - 1`. The source `sin(2 pi x)` has mean
//! zero, so the singular system is consistent; the constants, its null space, are given to the
//! linear solver as in C.
//!
//! Options: -n sets the number of points (default 5), the grid reads the -da_ options, and the
//! solver reads the -snes_, -ksp_, and -pc_ options. For example:
//!
//!   mpiexec -n 2 snes-periodic-1d -da_refine 3 -pc_type jacobi -snes_monitor

use oxpetsc::{
    Boundary, DaBuilder, Env, GlobalIndex, GridResidual, NullSpace, Patch, PointFunction, Result,
    Scalar, Snes,
};
use std::f64::consts::PI;

/// `f_i = (u_{i-1} - 2 u_i + u_{i+1}) / h^2 - sin(2 pi i h)`.
struct Periodic {
    m: GlobalIndex,
}

impl PointFunction<1> for Periodic {
    fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
        let h = 1.0 / self.m as f64;
        let (two, scale) = (S::from_f64(2.0), S::from_f64(1.0 / (h * h)));
        let source = S::from_f64((2.0 * PI * x.i() as f64 * h).sin());
        [(x[-1][0] - two * x[0][0] + x[1][0]) * scale - source]
    }
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    let comm = env.world();
    options.section("snes-periodic-1d");
    let n = options.read("n", 5, "number of grid points before refinement")?;
    let da = DaBuilder::new_1d(comm, n)
        .boundary(&[Boundary::Periodic])
        .set_from_options(options)?
        .build()?;
    let fun = Periodic { m: da.mx() };
    let mut snes = Snes::<f64>::new(comm);
    snes.set_from_options(options)?;
    snes.ksp_mut()
        .set_null_space(Some(NullSpace::constant(da.layout())));

    let mut x = da.global_vector();
    snes.solve(&mut GridResidual::new(&da, &fun)?, &mut x)?;
    env.finalize()
}
