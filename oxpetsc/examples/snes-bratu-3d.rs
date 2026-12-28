//! Bratu problem in 3-D, as PETSc's src/snes/tutorials/ex14.c.
//!
//! Solves `-lap(u) - lambda e^u = 0` on the unit cube with `u = 0` on the boundary, by finite
//! differences on a 7-point stencil and Newton's method.
//!
//! The solver derives the exact Jacobian from the residual by automatic differentiation, where C
//! PETSc's example codes it by hand.
//!
//! Options: -par sets lambda (0 < lambda < 6.81), the grid reads the -da_ options (default 4 by 4
//! by 4), and the solver reads the -snes_, -ksp_, and -pc_ options. For example:
//!
//!   mpiexec -n 4 snes-bratu-3d -da_refine 2 -snes_monitor

use oxpetsc::{
    Da, DaBuilder, Env, GlobalIndex, GridResidual, NormType, Patch, PointFunction, Result, Scalar,
    Snes, Stencil, Vector, cfmt, ensure,
};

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

impl PointFunction<1> for Bratu {
    fn eval<S: Scalar>(&self, x: &Patch<S, 1>) -> [S; 1] {
        let [u] = x[(0, 0, 0)];
        if self.on_boundary([x.i(), x.j(), x.k()]) {
            return [u];
        }
        let [cx, cy, cz, sc] = self.coefficients().map(S::from_f64);
        let two = S::from_f64(2.0);
        let uxx = (two * u - x[(-1, 0, 0)][0] - x[(1, 0, 0)][0]) * cx;
        let uyy = (two * u - x[(0, -1, 0)][0] - x[(0, 1, 0)][0]) * cy;
        let uzz = (two * u - x[(0, 0, -1)][0] - x[(0, 0, 1)][0]) * cz;
        [uxx + uyy + uzz - sc * u.exp()]
    }
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    let comm = env.world();
    options.section("snes-bratu-3d");
    let lambda = options.read("par", 6.0, "Bratu parameter lambda, in (0, 6.81)")?;
    ensure!(
        lambda > 0.0 && lambda < 6.81,
        OutOfRange,
        "Lambda is out of range"
    );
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
    let info = snes.solve(&mut GridResidual::new(&da, &bratu)?, &mut x)?;
    let mut f = da.global_vector();
    da.eval_points(&bratu, &x, &mut f, &mut da.local_vec())?;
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
