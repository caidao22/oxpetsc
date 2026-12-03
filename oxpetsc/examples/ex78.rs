//! `u'' = f` with periodic boundaries in 1-D, as PETSc's src/snes/tutorials/ex78.c.
//!
//! The problem is linear but solved by Newton's method, to show periodic grids: the stencil at
//! point 0 reads the ghost point -1, which holds point `m - 1`. The source `sin(2 pi x)` has mean
//! zero, so the singular system is consistent.
//!
//! Options: -n sets the number of points (default 5), -jacobian (exact|fd|ad) the Jacobian, the
//! grid reads the -da_ options, and the solver reads the -snes_, -ksp_, and -pc_ options. For
//! example:
//!
//!   mpiexec -n 2 ex78 -da_refine 3 -pc_type jacobi -snes_monitor

use oxpetsc::{
    AdJacobian, Boundary, CsrMat, Da, DaBuilder, Env, FdColoring, GhostedView, GlobalIndex,
    Jacobian, LocalFunction, MatBuilder, OwnedViewMut, Result, Scalar, Snes, Vector,
};
use std::f64::consts::PI;

#[derive(Clone, Copy, PartialEq)]
enum JacobianType {
    Exact,
    Fd,
    Ad,
}

oxpetsc::option_choices!(JacobianType {
    "exact" => JacobianType::Exact,
    "fd" => JacobianType::Fd,
    "ad" => JacobianType::Ad,
});

/// `f_i = (u_{i-1} - 2 u_i + u_{i+1}) / h^2 - sin(2 pi i h)`.
struct Periodic {
    m: GlobalIndex,
}

impl LocalFunction<1> for Periodic {
    fn eval<S: Scalar>(&self, x: &GhostedView<S, 1>, f: &mut OwnedViewMut<S, 1>) -> Result<()> {
        let h = 1.0 / self.m as f64;
        let (two, scale) = (S::from_f64(2.0), S::from_f64(1.0 / (h * h)));
        let r = f.region();
        for i in r.xs..r.xe {
            let source = S::from_f64((2.0 * PI * i as f64 * h).sin());
            f[i] = [(x[i - 1][0] - two * x[i][0] + x[i + 1][0]) * scale - source];
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    let comm = env.world();
    options.section("ex78");
    let n = options.read("n", 5, "number of grid points before refinement")?;
    let jacobian = options.read(
        "jacobian",
        JacobianType::Exact,
        "Jacobian: exact formula, finite differences, or AD",
    )?;
    let da = DaBuilder::new_1d(comm, n)
        .boundary(&[Boundary::Periodic])
        .set_from_options(options)?
        .build()?;
    let fun = Periodic { m: da.mx() };
    let mut snes = Snes::<f64>::new(comm);
    snes.set_from_options(options)?;

    let mut x = da.global_vector();
    let mut local = da.local_vec();
    let residual = |x: &Vector<f64>, f: &mut Vector<f64>| da.eval_local(&fun, x, f, &mut local);
    match jacobian {
        JacobianType::Exact => {
            let mut j = da.create_matrix()?;
            let mut compute = |_: &Vector<f64>, j: &mut CsrMat<f64>| exact_jacobian(&da, j);
            snes.solve(residual, Jacobian::Matrix(&mut j, &mut compute), &mut x)?
        }
        JacobianType::Fd => {
            let mut fd = FdColoring::new(da.create_matrix()?, &da.coloring())?;
            snes.solve(residual, Jacobian::Coloring(&mut fd), &mut x)?
        }
        JacobianType::Ad => {
            let mut ad = AdJacobian::new(&da);
            let mut j = da.create_matrix()?;
            let mut compute = |x: &Vector<f64>, j: &mut CsrMat<f64>| ad.compute(&fun, x, j);
            snes.solve(residual, Jacobian::Matrix(&mut j, &mut compute), &mut x)?
        }
    };
    env.finalize()
}

/// The constant Jacobian. Entries add up, as when the grid has fewer than 3 points.
fn exact_jacobian(da: &Da, j: &mut CsrMat<f64>) -> Result<()> {
    let h = 1.0 / da.mx() as f64;
    let mut builder = MatBuilder::square(da.layout());
    let r = da.owned();
    for i in r.xs..r.xe {
        let row = da.global_index(i, 0);
        for (di, v) in [(-1, 1.0), (0, -2.0), (1, 1.0)] {
            builder.add(row, da.global_index(i + di, 0), v / (h * h))?;
        }
    }
    *j = builder.assemble()?;
    Ok(())
}
