//! Checks structured grids, ghost updates, Jacobians by finite differences, automatic
//! differentiation (with a function given by its derivatives), and by hand in place, and
//! Newton's method. Run it with any number of processes.

use oxpetsc::InsertMode::Insert;
use oxpetsc::{
    AdJacobian, Boundary, CsrMat, Da, DaBuilder, Device, Env, GhostedView, GlobalIndex,
    GridResidual, Layout, MemSpace, NonlinearProblem, Options, Patch, PointFunction, Result,
    Scalar, Snes, SnesConvergedReason, Stencil, Vector,
};
use std::cell::RefCell;
use std::sync::Arc;

/// The value at point `p`, wrapped into the grid, and degree of freedom `c`.
fn value(p: [GlobalIndex; 3], c: usize) -> f64 {
    (10000 * p[2] + 100 * p[1] + p[0]) as f64 + 0.25 * c as f64
}

/// The values at point `p` of a view with 2 degrees of freedom on a grid of `dim` dimensions.
fn at(v: &GhostedView<f64, 2>, dim: usize, [i, j, k]: [GlobalIndex; 3]) -> [f64; 2] {
    match dim {
        1 => v[i],
        2 => v[(i, j)],
        _ => v[(i, j, k)],
    }
}

/// Checks ghost updates and the matrix pattern of one grid against direct counts.
fn check_grid(
    world: &oxpetsc::Comm,
    sizes: &[GlobalIndex],
    periodic: &[bool],
    stencil: Stencil,
    width: usize,
) -> Result<()> {
    let dim = sizes.len();
    let builder = match *sizes {
        [mx] => DaBuilder::new_1d(world, mx),
        [mx, my] => DaBuilder::new_2d(world, mx, my),
        [mx, my, mz] => DaBuilder::new_3d(world, mx, my, mz),
        _ => unreachable!(),
    };
    let boundary: Vec<Boundary> = periodic
        .iter()
        .map(|&p| {
            if p {
                Boundary::Periodic
            } else {
                Boundary::None
            }
        })
        .collect();
    let da = builder
        .boundary(&boundary)
        .dof(2)
        .stencil(stencil)
        .stencil_width(width)
        .build()?;
    let name = format!("{sizes:?} {periodic:?} {stencil:?} {width}");
    assert_eq!(da.processes().iter().product::<usize>(), world.size());
    let total: GlobalIndex = sizes.iter().product();
    let m = [0, 1, 2].map(|d| sizes.get(d).copied().unwrap_or(1));
    let wrap = |p: [GlobalIndex; 3]| [0, 1, 2].map(|d| p[d].rem_euclid(m[d]));
    let points = |r: oxpetsc::Region| {
        (r.zs..r.ze)
            .flat_map(move |k| (r.ys..r.ye).flat_map(move |j| (r.xs..r.xe).map(move |i| [i, j, k])))
    };

    // Every ghost point inside the stencil holds its owner's value.
    let mut x = da.global_vector::<f64>();
    let r = da.owned();
    for (n, p) in points(r).enumerate() {
        for c in 0..2 {
            x.as_mut_slice()[2 * n + c] = value(p, c);
        }
        let index = match dim {
            1 => da.global_index(p[0], 1),
            2 => da.global_index((p[0], p[1]), 1),
            _ => da.global_index((p[0], p[1], p[2]), 1),
        };
        assert_eq!(
            index,
            da.layout().start() + 2 * n as GlobalIndex + 1,
            "{name}"
        );
    }
    let mut local = da.local_vec();
    da.global_to_local(&x, &mut local)?;
    let view = da.ghosted_view::<f64, 2>(&local)?;
    let (lo, hi) = ([r.xs, r.ys, r.zs], [r.xe, r.ye, r.ze]);
    for p in points(da.ghosted()) {
        let outside = (0..3).filter(|&d| !(lo[d]..hi[d]).contains(&p[d])).count();
        if stencil == Stencil::Box || outside <= 1 {
            let q = wrap(p);
            assert_eq!(
                at(&view, dim, p),
                [value(q, 0), value(q, 1)],
                "{name}: {p:?}"
            );
        }
    }

    // The pattern couples the 2 x 2 degrees of freedom of each pair of points in a stencil.
    let a = da.create_matrix::<f64>()?;
    let nnz = world.all_reduce(a.local_nnz(), oxpetsc::ReduceOp::Sum)?;
    let s = width as GlobalIndex;
    let reach = |d: usize| if d < dim { -s..=s } else { 0..=0 };
    let mut expected = 0;
    for p in points(oxpetsc::Region {
        xs: 0,
        xe: m[0],
        ys: 0,
        ye: m[1],
        zs: 0,
        ze: m[2],
    }) {
        let mut cols = Vec::new();
        for dk in reach(2) {
            for dj in reach(1) {
                for di in reach(0) {
                    let delta = [di, dj, dk];
                    let star = delta.iter().filter(|&&d| d != 0).count() <= 1;
                    let q = [0, 1, 2].map(|d| p[d] + delta[d]);
                    let inside = (0..dim).all(|d| periodic[d] || (0..m[d]).contains(&q[d]));
                    if (stencil == Stencil::Box || star) && inside {
                        cols.push(wrap(q));
                    }
                }
            }
        }
        cols.sort_unstable();
        cols.dedup();
        expected += cols.len();
    }
    assert_eq!(nnz, 4 * expected, "{name}");
    assert_eq!(
        world.all_reduce(r.len(), oxpetsc::ReduceOp::Sum)?,
        total as usize
    );
    Ok(())
}

/// The Bratu problem with its exact Jacobian.
struct ExactBratu<'a> {
    da: &'a Da,
    bratu: &'a Bratu,
    local: RefCell<Vec<f64>>,
    matrix: CsrMat<f64>,
}

impl NonlinearProblem<f64> for ExactBratu<'_> {
    fn layout(&self) -> &Arc<Layout> {
        self.da.layout()
    }

    fn residual(&self, x: &Vector<f64>, f: &mut Vector<f64>) -> Result<()> {
        self.da
            .eval_points(self.bratu, x, f, &mut self.local.borrow_mut())
    }

    fn matrix(&self) -> Option<&CsrMat<f64>> {
        Some(&self.matrix)
    }

    fn jacobian(&mut self, x: &Vector<f64>) -> Result<()> {
        bratu_jacobian(self.da, self.bratu, x, &mut self.matrix)
    }
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let world = env.world();
    let size = world.size();

    for stencil in [Stencil::Star, Stencil::Box] {
        check_grid(world, &[9, 7], &[false, false], stencil, 1)?;
        check_grid(world, &[10, 7], &[true, false], stencil, 1)?;
        check_grid(world, &[7, 6, 5], &[false, false, false], stencil, 1)?;
        check_grid(world, &[8, 6, 8], &[true, true, true], stencil, 1)?;
        check_grid(world, &[8, 8, 4], &[false, true, false], stencil, 2)?;
    }
    check_grid(world, &[11], &[false], Stencil::Star, 2)?;
    check_grid(world, &[11], &[true], Stencil::Star, 2)?;
    check_grid(world, &[4], &[true], Stencil::Star, 1)?;

    // On a periodic grid, the AD Jacobian equals the exact one.
    check_periodic_ad(world)?;

    // Newton's method for the Bratu problem -lap(u) - lambda e^u = 0 with u = 0 on the boundary,
    // with Jacobians from coloring and both step rules, from the exact formula, and from AD.
    let da = DaBuilder::new_2d(world, 17, 13).build()?;
    let bratu = Bratu {
        lambda: 6.0,
        mx: da.mx(),
        my: da.my(),
        known_exp: false,
    };

    // The AD Jacobian equals the exact one to roundoff.
    let mut x = da.global_vector::<f64>();
    let start = da.layout().start();
    for (k, v) in x.as_mut_slice().iter_mut().enumerate() {
        *v = 0.1 * ((start + k as GlobalIndex) % 7) as f64;
    }
    let mut exact = da.create_matrix()?;
    bratu_jacobian(&da, &bratu, &x, &mut exact)?;
    let mut ad = da.create_matrix()?;
    AdJacobian::new(&da).compute(&bratu, &x, &mut ad)?;
    // exp given by its derivatives gives the same Jacobian.
    let known = Bratu {
        known_exp: true,
        ..bratu
    };
    let mut ad_known = da.create_matrix()?;
    AdJacobian::new(&da).compute(&known, &x, &mut ad_known)?;
    for i in 0..da.layout().local_size() {
        assert_eq!(ad.row(i), ad_known.row(i), "row {i}");
        let mut ad_row = ad.row(i);
        ad_row.retain(|&(_, v)| v != 0.0);
        let mut exact_row = exact.row(i);
        exact_row.retain(|&(_, v)| v != 0.0);
        assert_eq!(ad_row.len(), exact_row.len(), "row {i}");
        for ((ca, va), (ce, ve)) in ad_row.into_iter().zip(exact_row) {
            assert!(ca == ce && (va - ve).abs() <= 1e-14 * ve.abs(), "row {i}");
        }
    }

    // Each Jacobian, with data in host memory and in separate memory, where host access would
    // panic: the solvers need no host copies.
    let mut its = Vec::new();
    let separate =
        DaBuilder::new_2d(&world.with_device(Device::new(MemSpace::Separate)?), 17, 13).build()?;
    let kinds = ["wp", "ds", "exact", "ad", "mf", "product"];
    for (kind, da) in kinds.iter().flat_map(|k| [(*k, &da), (*k, &separate)]) {
        let mut x = da.global_vector::<f64>();
        let mut snes = Snes::new(world);
        snes.set_tolerances(1e-50, 1e-10, 1e-12)?;
        let options = Options::new();
        options.parse_str(match kind {
            "wp" | "ds" => "-snes_jacobian fd",
            "mf" => "-snes_mf",
            "product" => "-snes_jacobian ad_product",
            _ => "",
        });
        if kind == "ds" {
            options.parse_str("-mat_fd_type ds");
        }
        snes.set_from_options(&options)?;
        let info = if kind == "exact" {
            let mut problem = ExactBratu {
                da,
                bratu: &bratu,
                local: RefCell::new(da.local_vec()),
                matrix: da.create_matrix()?,
            };
            snes.solve(&mut problem, &mut x)?
        } else {
            snes.solve(&mut GridResidual::new(da, &bratu)?, &mut x)?
        };
        assert_eq!(
            info.reason,
            SnesConvergedReason::ConvergedFnormRelative,
            "{info:?}"
        );
        its.push(info.iterations);
    }
    assert!(its.iter().all(|&n| n == its[0]), "{its:?}");

    if world.rank() == 0 {
        println!(
            "dm-check: ok on {size} processes, newton iterations {}",
            its[0]
        );
    }
    env.finalize()
}

/// The Bratu residual, scaled by the cell area, with exp given by its derivatives if
/// `known_exp`.
#[derive(Clone, Copy)]
struct Bratu {
    lambda: f64,
    mx: GlobalIndex,
    my: GlobalIndex,
    known_exp: bool,
}

impl PointFunction<1> for Bratu {
    fn eval<S: Scalar>(&self, u: &Patch<S, 1>) -> [S; 1] {
        let (mx, my) = (self.mx, self.my);
        let (i, j) = (u.i(), u.j());
        let [c] = u[(0, 0)];
        if i == 0 || j == 0 || i == mx - 1 || j == my - 1 {
            return [c];
        }
        let (hx, hy) = (1.0 / (mx - 1) as f64, 1.0 / (my - 1) as f64);
        let (two, sx, sy, sl) = (
            S::from_f64(2.0),
            S::from_f64(hy / hx),
            S::from_f64(hx / hy),
            S::from_f64(hx * hy * self.lambda),
        );
        let uxx = (two * c - u[(-1, 0)][0] - u[(1, 0)][0]) * sx;
        let uyy = (two * c - u[(0, -1)][0] - u[(0, 1)][0]) * sy;
        let e = if self.known_exp {
            c.with_derivatives(|t| [t.exp(); 3])
        } else {
            c.exp()
        };
        [uxx + uyy - sl * e]
    }
}

fn bratu_jacobian(da: &Da, p: &Bratu, x: &Vector<f64>, j: &mut CsrMat<f64>) -> Result<()> {
    let mut local = da.local_vec();
    da.global_to_local(x, &mut local)?;
    let u = da.ghosted_view::<f64, 1>(&local)?;
    let (mx, my) = (p.mx, p.my);
    let (hx, hy) = (1.0 / (mx - 1) as f64, 1.0 / (my - 1) as f64);
    // In place, on the grid's pattern; boundary rows keep zeros off the diagonal.
    j.zero_entries();
    let r = da.owned();
    for jj in r.ys..r.ye {
        for i in r.xs..r.xe {
            let row = da.global_index((i, jj), 0);
            if i == 0 || jj == 0 || i == mx - 1 || jj == my - 1 {
                j.set_block(Insert, &[row], &[row], &[1.0])?;
                continue;
            }
            let diag = 2.0 * (hy / hx + hx / hy) - hx * hy * p.lambda * u[(i, jj)][0].exp();
            let cols = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
                .map(|(di, dj)| da.global_index((i + di, jj + dj), 0));
            let (wx, wy) = (hy / hx, hx / hy);
            j.set_block(Insert, &[row], &cols, &[diag, -wx, -wx, -wy, -wy])?;
        }
    }
    Ok(())
}

/// `f_i = u_{i-2} + u_{i-1} u_i^2 - exp(u_{i+1})` on a periodic 1-D grid.
struct Periodic;

impl PointFunction<1> for Periodic {
    fn eval<S: Scalar>(&self, u: &Patch<S, 1>) -> [S; 1] {
        let [c] = u[0];
        [u[-2][0] + u[-1][0] * c * c - u[1][0].exp()]
    }
}

fn check_periodic_ad(world: &oxpetsc::Comm) -> Result<()> {
    let m = 11;
    let da = DaBuilder::new_1d(world, m)
        .boundary(&[Boundary::Periodic])
        .stencil_width(2)
        .build()?;
    let u = |i: GlobalIndex| 0.1 * (i.rem_euclid(m) % 5) as f64 - 0.15;
    let mut x = da.global_vector::<f64>();
    let r = da.owned();
    for (k, i) in (r.xs..r.xe).enumerate() {
        x.as_mut_slice()[k] = u(i);
    }
    let mut j = da.create_matrix()?;
    AdJacobian::new(&da).compute(&Periodic, &x, &mut j)?;
    for (k, i) in (r.xs..r.xe).enumerate() {
        let mut exact = vec![
            (da.global_index(i - 2, 0), 1.0),
            (da.global_index(i - 1, 0), u(i) * u(i)),
            (da.global_index(i, 0), 2.0 * u(i - 1) * u(i)),
            (da.global_index(i + 1, 0), -u(i + 1).exp()),
            (da.global_index(i + 2, 0), 0.0),
        ];
        exact.sort_by_key(|e| e.0);
        let row = j.row(k);
        assert_eq!(row.len(), 5);
        for ((ca, va), (ce, ve)) in row.into_iter().zip(exact) {
            assert!(
                ca == ce && (va - ve).abs() <= 1e-15,
                "row {i}: {va} != {ve}"
            );
        }
    }
    Ok(())
}
