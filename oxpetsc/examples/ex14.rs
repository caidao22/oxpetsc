//! Bratu problem in 3-D, as PETSc's src/snes/tutorials/ex14.c.
//!
//! Solves `-lap(u) - lambda e^u = 0` on the unit cube with `u = 0` on the boundary, by finite
//! differences on a 7-point stencil and Newton's method.
//!
//! Options: -par sets lambda (0 < lambda < 6.81), -jacobian (exact|fd|ad) the Jacobian, the grid
//! reads the -da_ options (default 4 by 4 by 4), and the solver reads the -snes_, -ksp_, and -pc_
//! options. For example:
//!
//!   mpiexec -n 4 ex14 -da_refine 2 -snes_monitor -jacobian ad

use oxpetsc::{
    AdJacobian, CsrMat, Da, DaBuilder, Env, FdColoring, GhostedView, GlobalIndex, Jacobian,
    LocalFunction, MatBuilder, NormType, OwnedViewMut, Result, Scalar, Snes, Stencil, Vector, cfmt,
    ensure,
};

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

/// The residual, scaled by the cell volume.
struct Bratu {
    lambda: f64,
    m: [GlobalIndex; 3],
}

impl Bratu {
    /// The mesh widths and the coefficients `hy hz / hx`, `hx hz / hy`, `hx hy / hz`, and `hx hy
    /// hz lambda`.
    fn coefficients(&self) -> [f64; 4] {
        let [hx, hy, hz] = self.m.map(|m| 1.0 / (m - 1) as f64);
        [
            hy * hz / hx,
            hx * hz / hy,
            hx * hy / hz,
            hx * hy * hz * self.lambda,
        ]
    }

    fn on_boundary(&self, p: [GlobalIndex; 3]) -> bool {
        (0..3).any(|d| p[d] == 0 || p[d] == self.m[d] - 1)
    }
}

impl LocalFunction<1> for Bratu {
    fn eval<S: Scalar>(&self, x: &GhostedView<S, 1>, f: &mut OwnedViewMut<S, 1>) -> Result<()> {
        let [cx, cy, cz, sc] = self.coefficients().map(S::from_f64);
        let two = S::from_f64(2.0);
        let r = f.region();
        for k in r.zs..r.ze {
            for j in r.ys..r.ye {
                for i in r.xs..r.xe {
                    let [u] = x[(i, j, k)];
                    f[(i, j, k)] = [if self.on_boundary([i, j, k]) {
                        u
                    } else {
                        let uxx = (two * u - x[(i - 1, j, k)][0] - x[(i + 1, j, k)][0]) * cx;
                        let uyy = (two * u - x[(i, j - 1, k)][0] - x[(i, j + 1, k)][0]) * cy;
                        let uzz = (two * u - x[(i, j, k - 1)][0] - x[(i, j, k + 1)][0]) * cz;
                        uxx + uyy + uzz - sc * u.exp()
                    }];
                }
            }
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    let comm = env.world();
    options.section("ex14");
    let lambda = options.read("par", 6.0, "Bratu parameter lambda, in (0, 6.81)")?;
    ensure!(
        lambda > 0.0 && lambda < 6.81,
        OutOfRange,
        "Lambda is out of range"
    );
    let jacobian = options.read(
        "jacobian",
        JacobianType::Exact,
        "Jacobian: exact formula, finite differences, or AD",
    )?;
    let da = DaBuilder::new_3d(comm, 4, 4, 4)
        .stencil(Stencil::Star)
        .set_from_options(options)?
        .build()?;
    let bratu = Bratu {
        lambda,
        m: [da.mx(), da.my(), da.mz()],
    };
    let mut snes = Snes::<f64>::new(comm);
    snes.set_from_options(options)?;

    let mut x = da.global_vector();
    initial_guess(&bratu, &da, &mut x)?;
    let mut local = da.local_vec();
    let mut residual =
        |x: &Vector<f64>, f: &mut Vector<f64>| da.eval_local(&bratu, x, f, &mut local);
    let info = match jacobian {
        JacobianType::Exact => {
            let mut j = da.create_matrix()?;
            let mut compute =
                |x: &Vector<f64>, j: &mut CsrMat<f64>| exact_jacobian(&da, &bratu, x, j);
            snes.solve(
                &mut residual,
                Jacobian::Matrix(&mut j, &mut compute),
                &mut x,
            )?
        }
        JacobianType::Fd => {
            let mut fd = FdColoring::new(da.create_matrix()?, &da.coloring())?;
            snes.solve(&mut residual, Jacobian::Coloring(&mut fd), &mut x)?
        }
        JacobianType::Ad => {
            let mut ad = AdJacobian::new(&da);
            let mut j = da.create_matrix()?;
            let mut compute = |x: &Vector<f64>, j: &mut CsrMat<f64>| ad.compute(&bratu, x, j);
            snes.solve(
                &mut residual,
                Jacobian::Matrix(&mut j, &mut compute),
                &mut x,
            )?
        }
    };
    let mut f = da.global_vector();
    residual(&x, &mut f)?;
    let fnorm = f.norm(NormType::Two)?;
    if comm.rank() == 0 {
        println!(
            "Number of SNES iterations = {} fnorm {}",
            info.iterations,
            cfmt::fmt_g(fnorm)
        );
    }
    env.finalize()
}

/// `u = lambda / (lambda + 1) sqrt(d)` with `d` the distance to the boundary, capped by the
/// distances in y and z.
fn initial_guess(p: &Bratu, da: &Da, x: &mut Vector<f64>) -> Result<()> {
    let [mx, my, mz] = p.m;
    let [hx, hy, hz] = p.m.map(|m| 1.0 / (m - 1) as f64);
    let scale = p.lambda / (p.lambda + 1.0);
    let r = da.owned();
    let mut host = x.host_view_mut();
    let mut x = da.owned_view::<f64, 1>(&mut host)?;
    for k in r.zs..r.ze {
        let tk = k.min(mz - k - 1) as f64 * hz;
        for j in r.ys..r.ye {
            let tj = (j.min(my - j - 1) as f64 * hy).min(tk);
            for i in r.xs..r.xe {
                x[(i, j, k)] = [if p.on_boundary([i, j, k]) {
                    0.0
                } else {
                    scale * (i.min(mx - i - 1) as f64 * hx).min(tj).sqrt()
                }];
            }
        }
    }
    Ok(())
}

/// The Jacobian by its formula, in the pattern of [`Da::create_matrix`].
fn exact_jacobian(da: &Da, p: &Bratu, x: &Vector<f64>, j: &mut CsrMat<f64>) -> Result<()> {
    let mut local = da.local_vec();
    da.global_to_local(x, &mut local)?;
    let u = da.ghosted_view::<f64, 1>(&local)?;
    let [cx, cy, cz, sc] = p.coefficients();
    let mut builder = MatBuilder::square(da.layout());
    let r = da.owned();
    for k in r.zs..r.ze {
        for jj in r.ys..r.ye {
            for i in r.xs..r.xe {
                let row = da.global_index((i, jj, k), 0);
                let boundary = p.on_boundary([i, jj, k]);
                let diag = 2.0 * (cx + cy + cz) - sc * u[(i, jj, k)][0].exp();
                builder.insert(row, row, if boundary { 1.0 } else { diag })?;
                for (d, w) in [(0, cx), (1, cy), (2, cz)] {
                    for s in [-1, 1] {
                        let mut q = [i, jj, k];
                        q[d] += s;
                        // Boundary rows keep the stencil's pattern with zeros, as in PETSc.
                        if (0..p.m[d]).contains(&q[d]) {
                            let col = da.global_index((q[0], q[1], q[2]), 0);
                            builder.insert(row, col, if boundary { 0.0 } else { -w })?;
                        }
                    }
                }
            }
        }
    }
    *j = builder.assemble()?;
    Ok(())
}
