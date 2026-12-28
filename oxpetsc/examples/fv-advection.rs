//! Finite volumes for 2-D conservation laws, as PETSc's src/ts/tutorials/ex11.c: advection
//! (`-physics advect`) and shallow water (`-physics sw`, Rusanov or HLL fluxes).
//!
//! The mesh is a Gmsh file (-dm_plex_filename) or a box of quadrilaterals (-dm_plex_simplex 0
//! -dm_plex_box_faces, -dm_plex_box_lower and _upper, -dm_refine, -grid_bounds), whose sides
//! are the groups bottom, right, top, and left with tags 1 to 4. -bc_inflow, -bc_outflow, and
//! -bc_wall list the tags of the boundary groups. The step is -ufv_cfl times the smallest
//! distance from a cell centroid to its faces over the largest wave speed; -monitor lists the
//! functionals to print at each step. The run reads the -fv_ and -ts_ options; it uses SSP and
//! ends at time 2 unless they say otherwise. For example:
//!
//!   fv-advection -physics sw -sw_riemann hll -bc_wall 1,2,3,4 -dm_plex_simplex 0 -dm_plex_box_faces 25,25
//!     -grid_bounds 0,5,0,5 -fv_type leastsquares -ts_max_steps 5 -monitor height,energy

use oxpetsc::{
    CellType, Env, ExactFinalTime, FvModel, FvOde, Group, LocalIndex, Mesh, NormType, Params,
    RealScalar, Reconstruction, ReduceOp, Result, Ts, TsConvergedReason, TsType, bail, cfmt, hll,
    rusanov,
};

/// The condition on a boundary group.
#[derive(Clone, Copy, PartialEq)]
enum Bc {
    Inflow,
    Outflow,
    Wall,
}

/// The parts of a physics model the driver needs beyond its flux and boundary states.
trait Physics<const C: usize>: FvModel<C, 2> {
    /// The largest wave speed, for the step.
    fn max_speed(&self) -> f64;
    /// The state at time `t`.
    fn solution(&self, t: f64, x: &[f64; 2]) -> [f64; C];
    /// The names of the functionals.
    fn functionals(&self) -> &'static [&'static str];
    /// The functionals of the state `u` at `x` and time `t`.
    fn eval_functionals(&self, t: f64, x: &[f64; 2], u: &[f64; C]) -> Vec<f64>;
}

/// The condition of the boundary group `group`.
fn bc(bcs: &[(String, Bc)], group: &str) -> Bc {
    bcs.iter()
        .find(|(g, _)| g == group)
        .map_or(Bc::Outflow, |&(_, b)| b)
}

#[derive(Clone, Copy, PartialEq)]
enum AdvectSol {
    Tilted {
        wind: [f64; 2],
    },
    Bump {
        center: [f64; 2],
        radius: f64,
        cone: bool,
    },
}

struct Advect {
    sol: AdvectSol,
    inflow: f64,
    bcs: Vec<(String, Bc)>,
}

impl FvModel<1, 2> for Advect {
    fn flux<S: RealScalar>(
        &self,
        _: f64,
        x: &[f64; 2],
        n: &[f64; 2],
        ul: &[S; 1],
        ur: &[S; 1],
        _: &Params<S>,
    ) -> [S; 1] {
        let wind = match self.sol {
            AdvectSol::Tilted { wind } => wind,
            AdvectSol::Bump { .. } => [-x[1], x[0]],
        };
        let wn = wind[0] * n[0] + wind[1] * n[1];
        [(if wn > 0.0 { ul[0] } else { ur[0] }) * S::from_f64(wn)]
    }

    fn boundary<S: RealScalar>(
        &self,
        group: &str,
        _: f64,
        _: &[f64; 2],
        _: &[f64; 2],
        u: &[S; 1],
        _: &Params<S>,
    ) -> [S; 1] {
        match bc(&self.bcs, group) {
            Bc::Inflow => [S::from_f64(self.inflow)],
            _ => *u,
        }
    }
}

impl Physics<1> for Advect {
    fn max_speed(&self) -> f64 {
        match self.sol {
            AdvectSol::Tilted { wind } => wind[0].hypot(wind[1]),
            // C's estimate of the mesh radius.
            AdvectSol::Bump { .. } => 3.0,
        }
    }

    fn solution(&self, t: f64, x: &[f64; 2]) -> [f64; 1] {
        match self.sol {
            AdvectSol::Tilted { wind } => {
                let y0 = x[1] - t * wind[1];
                [if y0 > 0.0 {
                    x[0] + 3.0 * x[1]
                } else {
                    self.inflow
                }]
            }
            AdvectSol::Bump {
                center,
                radius,
                cone,
            } => {
                let (c, s) = (t.cos(), t.sin());
                let x0 = [c * x[0] + s * x[1], -s * x[0] + c * x[1]];
                let r = (x0[0] - center[0]).hypot(x0[1] - center[1]);
                [if cone {
                    (1.0 - r / radius).max(0.0)
                } else {
                    0.5 + 0.5 * ((r / radius).min(1.0) * std::f64::consts::PI).cos()
                }]
            }
        }
    }

    fn functionals(&self) -> &'static [&'static str] {
        &["Solution", "Error"]
    }

    fn eval_functionals(&self, t: f64, x: &[f64; 2], u: &[f64; 1]) -> Vec<f64> {
        vec![u[0], (u[0] - self.solution(t, x)[0]).abs()]
    }
}

/// Shallow water, `h_t + div(uh) = 0` and `(uh)_t + div(u uh + g h^2 I) = 0` as C's ex11 writes
/// the pressure.
struct Water {
    g: f64,
    hll: bool,
}

impl Water {
    fn flux<S: RealScalar>(&self, u: &[S; 3], n: &[f64; 2]) -> [S; 3] {
        let (n0, n1) = (S::from_f64(n[0]), S::from_f64(n[1]));
        let uhn = u[1] * n0 + u[2] * n1;
        let p = S::from_f64(self.g) * u[0] * u[0];
        [uhn, u[1] / u[0] * uhn + p * n0, u[2] / u[0] * uhn + p * n1]
    }

    /// The normal velocity and the gravity wave speed.
    fn speeds<S: RealScalar>(&self, u: &[S; 3], n: &[f64; 2]) -> (S, S) {
        let un = (u[1] * S::from_f64(n[0]) + u[2] * S::from_f64(n[1])) / u[0];
        (un, (S::from_f64(self.g) * u[0]).sqrt())
    }
}

impl FvModel<3, 2> for Water {
    fn flux<S: RealScalar>(
        &self,
        _: f64,
        _: &[f64; 2],
        n: &[f64; 2],
        ul: &[S; 3],
        ur: &[S; 3],
        _: &Params<S>,
    ) -> [S; 3] {
        let zero = S::zero();
        if self.hll {
            if ul[0] <= zero || ur[0] <= zero {
                return [zero; 3];
            }
            hll(
                n,
                ul,
                ur,
                |u, n| self.flux(u, n),
                |u, n| {
                    let (un, a) = self.speeds(u, n);
                    (un - a, un + a)
                },
            )
        } else {
            if ul[0] < zero || ur[0] < zero {
                return [S::from_f64(f64::NAN); 3];
            }
            rusanov(
                n,
                ul,
                ur,
                |u, n| self.flux(u, n),
                |u, n| {
                    let (un, a) = self.speeds(u, n);
                    un.abs() + a
                },
            )
        }
    }

    fn boundary<S: RealScalar>(
        &self,
        _: &str,
        _: f64,
        _: &[f64; 2],
        _: &[f64; 2],
        u: &[S; 3],
        _: &Params<S>,
    ) -> [S; 3] {
        [u[0], -u[1], -u[2]]
    }
}

impl Physics<3> for Water {
    fn max_speed(&self) -> f64 {
        (2.0 * self.g).sqrt()
    }

    fn solution(&self, _: f64, x: &[f64; 2]) -> [f64; 3] {
        let r = (x[0] - 1.5).hypot(x[1] - 1.0);
        let sigma: f64 = 0.5;
        [1.0 + 2.0 * (-r * r / (2.0 * sigma * sigma)).exp(), 0.0, 0.0]
    }

    fn functionals(&self) -> &'static [&'static str] {
        &["Height", "Speed", "Energy"]
    }

    fn eval_functionals(&self, _: f64, _: &[f64; 2], u: &[f64; 3]) -> Vec<f64> {
        let h = u[0];
        let v = [u[1] / h, u[2] / h];
        vec![
            h,
            v[0].hypot(v[1]) + (self.g * h).sqrt(),
            0.5 * (u[1] * v[0] + u[2] * v[1] + self.g * h * h),
        ]
    }
}

/// A box of `n[0]` by `n[1]` quadrilaterals on process 0, with groups for its sides.
fn box_mesh(env: &Env, n: [usize; 2], lower: [f64; 2], upper: [f64; 2]) -> Result<Mesh> {
    let (mut cells, mut coords) = (Vec::new(), Vec::new());
    let mut sides = vec![Vec::new(); 4];
    if env.world().rank() == 0 {
        let id = |i: usize, j: usize| (j * (n[0] + 1) + i) as LocalIndex;
        for j in 0..=n[1] {
            for i in 0..=n[0] {
                coords.push(lower[0] + (upper[0] - lower[0]) * i as f64 / n[0] as f64);
                coords.push(lower[1] + (upper[1] - lower[1]) * j as f64 / n[1] as f64);
            }
        }
        for j in 0..n[1] {
            for i in 0..n[0] {
                cells.extend([id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        for i in 0..n[0] {
            sides[0].extend([id(i, 0), id(i + 1, 0)]);
            sides[2].extend([id(i, n[1]), id(i + 1, n[1])]);
        }
        for j in 0..n[1] {
            sides[1].extend([id(n[0], j), id(n[0], j + 1)]);
            sides[3].extend([id(0, j), id(0, j + 1)]);
        }
    }
    let groups = ["bottom", "right", "top", "left"]
        .iter()
        .zip(sides)
        .zip(1..)
        .map(|((name, v), tag)| Group::new(Some((*name).to_owned()), tag, 1, v))
        .collect();
    Mesh::from_arrays(env.world(), CellType::Quadrilateral, cells, coords, groups)
}

/// The mesh the options give, rescaled by -grid_bounds and distributed with two face rings.
fn mesh(env: &Env) -> Result<Mesh> {
    let options = env.options();
    let file: String = options.read("dm_plex_filename", String::new(), "Gmsh mesh file")?;
    let faces: Vec<usize> = options.read("dm_plex_box_faces", vec![1, 1], "box cells per side")?;
    let lower: Vec<f64> = options.read("dm_plex_box_lower", vec![0.0, 0.0], "box lower corner")?;
    let upper: Vec<f64> = options.read("dm_plex_box_upper", vec![1.0, 1.0], "box upper corner")?;
    let simplex = options.read("dm_plex_simplex", true, "box of triangles")?;
    let refine: u32 = options.read("dm_refine", 0, "box refinements")?;
    let bounds: Vec<f64> = options.read("grid_bounds", Vec::new(), "x_min,x_max,y_min,y_max")?;
    let mesh = if file.is_empty() {
        if simplex {
            bail!(
                Unsupported,
                "boxes are quadrilaterals: give -dm_plex_simplex 0"
            );
        }
        let get = |v: &[f64], i: usize, d: f64| v.get(i).copied().unwrap_or(d);
        let mut n = [
            faces.first().copied().unwrap_or(1),
            faces.get(1).copied().unwrap_or(1),
        ];
        n = n.map(|m| m << refine);
        let mut lo = [get(&lower, 0, 0.0), get(&lower, 1, 0.0)];
        let mut hi = [get(&upper, 0, 1.0), get(&upper, 1, 1.0)];
        if bounds.len() == 4 {
            for d in 0..2 {
                let (a, b) = (bounds[2 * d], bounds[2 * d + 1]);
                (lo[d], hi[d]) = (a + lo[d] * (b - a), a + hi[d] * (b - a));
            }
        }
        box_mesh(env, n, lo, hi)?
    } else {
        if !bounds.is_empty() {
            bail!(Unsupported, "-grid_bounds applies to boxes only");
        }
        Mesh::read_gmsh(env.world(), &file)?
    };
    if mesh.dim() != 2 {
        bail!(
            Unsupported,
            "fv-advection runs on 2-D meshes, not {}-D",
            mesh.dim()
        );
    }
    mesh.distribute_faces(2)
}

/// The groups of faces with the tags of `-bc_<name>`, by name.
fn boundary(
    env: &Env,
    mesh: &Mesh,
    name: &str,
    tags: Vec<i32>,
    kind: Bc,
) -> Result<Vec<(String, Bc)>> {
    let tags: Vec<i32> =
        env.options()
            .read(&format!("bc_{name}"), tags, "tags of the boundary groups")?;
    let mut out = Vec::new();
    for tag in tags {
        if let Some(g) = mesh.group_by_tag(1, tag) {
            let Some(group) = g.name() else {
                bail!(ArgWrong, "the group with tag {tag} has no name");
            };
            out.push((group.to_owned(), kind));
        }
    }
    Ok(out)
}

fn reason(reason: Option<TsConvergedReason>) -> &'static str {
    match reason {
        Some(TsConvergedReason::Time) => "CONVERGED_TIME",
        Some(TsConvergedReason::Its) | None => "CONVERGED_ITS",
    }
}

fn run<const C: usize, M: Physics<C>>(
    env: &Env,
    mesh: &Mesh,
    model: &M,
    bcs: &[(String, Bc)],
) -> Result<()> {
    let options = env.options();
    let comm = env.world();
    let cfl = options.read("ufv_cfl", 3.6, "CFL number per step")?;
    let _: i64 = options.read("ufv_vtk_interval", 0, "ignored: no VTK output")?;
    let monitor: Vec<String> = options.read("monitor", Vec::new(), "functionals to monitor")?;
    let names = model.functionals();
    let mut monitored = Vec::new();
    for m in &monitor {
        let Some(i) = names.iter().position(|n| n.eq_ignore_ascii_case(m)) else {
            bail!(Options, "no functional {m}: choose from {names:?}");
        };
        monitored.push(i);
    }
    let groups: Vec<&str> = bcs.iter().map(|(g, _)| g.as_str()).collect();
    let mut ode: FvOde<f64, M, C, 2> = FvOde::new(mesh, model, &[], &groups)?;
    // PetscFV's default.
    ode.set_reconstruction(Reconstruction::Upwind)?;
    ode.set_from_options(options)?;
    let mut u = ode.cell_values(|x| model.solution(0.0, x))?;
    let dt = cfl * ode.geometry().min_radius() / model.max_speed();
    let mut ts = Ts::<f64>::new(comm);
    ts.set_type(TsType::Ssp)
        .set_max_time(2.0)
        .set_exact_final_time(ExactFinalTime::StepOver)
        .set_time_step(dt);
    ts.set_from_options(options)?;
    let rank0 = comm.rank() == 0;
    let nf = names.len();
    let info = ts.solve_monitored(&mut ode, &mut u, |ode, step, t, u| {
        let xnorm = u.norm(NormType::Infinity)?;
        let geo = ode.geometry();
        let x = u.cpu()?;
        let (mut lo, mut hi, mut int) = (vec![f64::MAX; nf], vec![f64::MIN; nf], vec![0.0; nf]);
        for c in 0..geo.num_owned_cells() {
            let uc: [f64; C] = std::array::from_fn(|k| x[c * C + k]);
            let f = model.eval_functionals(t, geo.centroid(c), &uc);
            for i in 0..nf {
                lo[i] = lo[i].min(f[i]);
                hi[i] = hi[i].max(f[i]);
                int[i] += geo.volume(c) * f[i];
            }
        }
        comm.all_reduce_in_place(&mut lo, ReduceOp::Min)?;
        comm.all_reduce_in_place(&mut hi, ReduceOp::Max)?;
        comm.all_reduce_in_place(&mut int, ReduceOp::Sum)?;
        let mut table = String::new();
        for (k, &i) in monitored.iter().enumerate() {
            if k % 3 != 0 {
                table.push_str("  ");
            } else if k > 0 {
                table.push('\n');
            }
            let g = |v: f64| cfmt::fmt_g_prec(v, 7);
            table.push_str(&format!(
                "{:>12} [{:>10},{:>10}] int {:>10}",
                names[i],
                g(lo[i]),
                g(hi[i]),
                g(int[i])
            ));
        }
        if rank0 {
            let g4 = |v: f64| cfmt::fmt_g_prec(v, 4);
            println!(
                " {step:>2}  time {:>8}  |x| {:>8}  {table}",
                g4(t),
                g4(xnorm)
            );
        }
        Ok(())
    })?;
    if rank0 {
        println!(
            "{} at time {} after {} steps",
            reason(info.reason),
            cfmt::fmt_g_point(info.time),
            info.steps
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    options.section("fv-advection");
    let physics: String = options.read("physics", "advect".to_owned(), "advect or sw")?;
    let mesh = mesh(&env)?;
    match physics.as_str() {
        "advect" => {
            let sol: String =
                options.read("advect_sol_type", "tilted".to_owned(), "tilted or bump")?;
            let (sol, inflow) = match sol.as_str() {
                "tilted" => {
                    let w: Vec<f64> = options.read("advect_tilted_wind", vec![0.0, 1.0], "wind")?;
                    let inflow = options.read("advect_tilted_inflow", -2.0, "inflow state")?;
                    (AdvectSol::Tilted { wind: [w[0], w[1]] }, inflow)
                }
                "bump" => {
                    let c: Vec<f64> =
                        options.read("advect_bump_center", vec![2.0, 0.0], "center")?;
                    let radius = options.read("advect_bump_radius", 0.9, "radius")?;
                    let kind: String =
                        options.read("advect_bump_type", "cone".to_owned(), "cone or cos")?;
                    let cone = match kind.as_str() {
                        "cone" => true,
                        "cos" => false,
                        s => bail!(Options, "unknown -advect_bump_type {s}"),
                    };
                    (
                        AdvectSol::Bump {
                            center: [c[0], c[1]],
                            radius,
                            cone,
                        },
                        0.0,
                    )
                }
                s => bail!(Options, "unknown -advect_sol_type {s}"),
            };
            let mut bcs = boundary(&env, &mesh, "inflow", vec![100, 200, 300], Bc::Inflow)?;
            bcs.extend(boundary(&env, &mesh, "outflow", vec![101], Bc::Outflow)?);
            let model = Advect {
                sol,
                inflow,
                bcs: bcs.clone(),
            };
            run(&env, &mesh, &model, &bcs)?;
        }
        "sw" => {
            let g = options.read("sw_gravity", 1.0, "gravitational constant")?;
            let riemann: String =
                options.read("sw_riemann", "rusanov".to_owned(), "rusanov or hll")?;
            let hll = match riemann.as_str() {
                "rusanov" => false,
                "hll" => true,
                s => bail!(Options, "unknown -sw_riemann {s}"),
            };
            let bcs = boundary(&env, &mesh, "wall", vec![100, 101, 200, 300], Bc::Wall)?;
            run(&env, &mesh, &Water { g, hll }, &bcs)?;
        }
        s => bail!(Options, "unknown -physics {s}"),
    }
    env.finalize()
}
