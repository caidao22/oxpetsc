//! Solves the 2-D Laplacian with a variable coefficient, -div(rho grad u) = f, on the unit square
//! as PETSc's src/ksp/ksp/tutorials/ex29.c. The source is f = exp(-x^2 / nu) exp(-y^2 / nu), and
//! rho is `-rho` in the middle ninth and 1 elsewhere. The conditions are Dirichlet, or Neumann
//! with `-bc_type neumann`: then the constants are the null space, removed from f.
//!
//! The grid gives multigrid its levels: start from 3 by 3 points (`-da_grid_x`, `-da_grid_y`)
//! and refine with `-da_refine`. With `-mg_coarse_operators rediscretize`, each coarse grid
//! assembles its own operator. For example:
//!
//!   mpiexec -n 2 ksp-multigrid -da_refine 5 -pc_type mg -ksp_monitor

use oxpetsc::mg::CoarseOperators;
use oxpetsc::{
    Comm, Da, DaBuilder, Env, GlobalIndex, Ksp, MatBuilder, NullSpace, Options, Result, Scalar,
    Vector, bail,
};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq)]
enum ScalarType {
    F64,
    F32,
}

oxpetsc::option_choices!(ScalarType {
    "f64" => ScalarType::F64,
    "f32" => ScalarType::F32,
});

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    options.section("ksp-multigrid");
    match options.read("scalar", ScalarType::F64, "scalar type")? {
        ScalarType::F64 => run::<f64>(env.world(), options)?,
        ScalarType::F32 => run::<f32>(env.world(), options)?,
    }
    env.finalize()
}

fn run<T: Scalar>(comm: &Comm, options: &Options) -> Result<()> {
    let rho = options.read("rho", 1.0, "conductivity in the middle")?;
    let nu = options.read("nu", 0.1, "width of the Gaussian source")?;
    let bc: String = options.read("bc_type", "dirichlet".to_owned(), "dirichlet or neumann")?;
    let neumann = match bc.as_str() {
        "dirichlet" => false,
        "neumann" => true,
        b => bail!(Options, "unknown -bc_type {b}"),
    };
    let da = DaBuilder::new_2d(comm, 3, 3)
        .set_from_options(options)?
        .build()?;
    let da = Arc::new(da);
    let a = MatBuilder::assemble(matrix::<T>(&da, rho, neumann)?)?;
    let mut b = rhs::<T>(&da, nu, neumann)?;
    let mut ksp = Ksp::<T>::new(comm);
    if neumann {
        // f is not in the range of the operator, so remove the constants from it.
        let constants = NullSpace::constant(da.layout());
        constants.remove(&mut b)?;
        ksp.set_null_space(Some(constants));
    }
    ksp.set_hierarchy(da.clone())?;
    ksp.set_from_options(options)?;
    if let Some(mg) = ksp
        .mg_mut()
        .filter(|mg| mg.config().coarse_operators == CoarseOperators::Rediscretize)
    {
        let mut grids: Vec<Da> = Vec::new();
        for _ in 1..mg.levels() {
            grids.push(grids.last().unwrap_or(&da).coarsen()?);
        }
        let mut operators = Vec::with_capacity(grids.len());
        for g in grids.iter().rev() {
            operators.push(MatBuilder::assemble(matrix::<T>(g, rho, neumann)?)?);
        }
        mg.set_operators(operators);
    }
    let mut x = da.global_vector();
    ksp.solve(&a, &b, &mut x)?;
    Ok(())
}

/// The spacing in x and y, and their ratios.
fn spacing(da: &Da) -> (f64, f64, f64, f64) {
    let hx = 1.0 / (da.mx() - 1) as f64;
    let hy = 1.0 / (da.my() - 1) as f64;
    (hx, hy, hx / hy, hy / hx)
}

/// The five-point operator, scaled by the cell area. Rows of the boundary points hold only their
/// diagonal (Dirichlet), or the neighbors inside the grid (Neumann).
fn matrix<T: Scalar>(da: &Da, center: f64, neumann: bool) -> Result<MatBuilder<T>> {
    let (mx, my) = (da.mx(), da.my());
    let (_, _, hxdhy, hydhx) = spacing(da);
    let inside = |i: GlobalIndex, m: GlobalIndex| {
        i as f64 > m as f64 / 3.0 && (i as f64) < 2.0 * m as f64 / 3.0
    };
    let mut b = MatBuilder::square(da.layout());
    let r = da.owned();
    for j in r.ys..r.ye {
        for i in r.xs..r.xe {
            let rho = if inside(i, mx) && inside(j, my) {
                center
            } else {
                1.0
            };
            let row = da.global_index((i, j), 0);
            let boundary = i == 0 || j == 0 || i == mx - 1 || j == my - 1;
            if boundary && !neumann {
                b.insert(row, row, T::from_f64(2.0 * rho * (hxdhy + hydhx)))?;
                continue;
            }
            if boundary {
                // Neighbors in x and in y, counted as in C.
                let (mut nx, mut ny) = (0.0, 0.0);
                for ((di, dj), v) in [
                    ((0, -1), -rho * hxdhy),
                    ((-1, 0), -rho * hydhx),
                    ((1, 0), -rho * hydhx),
                    ((0, 1), -rho * hxdhy),
                ] {
                    let (ni, nj) = (i + di, j + dj);
                    if (0..mx).contains(&ni) && (0..my).contains(&nj) {
                        b.insert(row, da.global_index((ni, nj), 0), T::from_f64(v))?;
                        *(if di == 0 { &mut ny } else { &mut nx }) += 1.0;
                    }
                }
                b.insert(row, row, T::from_f64(nx * rho * hydhx + ny * rho * hxdhy))?;
                continue;
            }
            for ((di, dj), v) in [
                ((0, -1), -rho * hxdhy),
                ((-1, 0), -rho * hydhx),
                ((0, 0), 2.0 * rho * (hxdhy + hydhx)),
                ((1, 0), -rho * hydhx),
                ((0, 1), -rho * hxdhy),
            ] {
                b.insert(row, da.global_index((i + di, j + dj), 0), T::from_f64(v))?;
            }
        }
    }
    Ok(b)
}

/// The source scaled by the cell area, and with Dirichlet conditions the boundary values scaled
/// as the boundary rows.
fn rhs<T: Scalar>(da: &Da, nu: f64, neumann: bool) -> Result<Vector<T>> {
    let (mx, my) = (da.mx(), da.my());
    let (hx, hy, hxdhy, hydhx) = spacing(da);
    let mut b = da.global_vector();
    let r = da.owned();
    {
        // Filled in host memory, then copied to the device with -device cuda.
        let mut host = b.host_view_mut();
        let mut v = da.owned_view::<T, 1>(&mut host)?;
        for j in r.ys..r.ye {
            for i in r.xs..r.xe {
                let (x, y) = (i as f64 * hx, j as f64 * hy);
                let f = (-x * x / nu).exp() * (-y * y / nu).exp();
                v[(i, j)] = if !neumann && (i == 0 || j == 0 || i == mx - 1 || j == my - 1) {
                    [T::from_f64(f * 2.0 * (hxdhy + hydhx))]
                } else {
                    [T::from_f64(f * hx * hy)]
                };
            }
        }
    }
    Ok(b)
}
