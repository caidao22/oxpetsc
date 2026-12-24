//! Finite volumes on unstructured meshes (design decision 22).
//!
//! A [`FvModel`] gives the numerical flux through a face and the states outside boundary
//! faces of a conservation law, written once over the scalar type; [`rusanov`] and [`hll`] build
//! fluxes from a physical flux and wave speeds. A [`FvOde`] binds a model to a
//! [`Mesh`](oxpetsc_dm::Mesh) of cell averages for [`Ts`](oxpetsc_ts::Ts), with first-order
//! (upwind) or least-squares reconstruction and PETSc's slope limiters, and with Jacobians,
//! tangents, and adjoints by automatic differentiation. [`Geometry`] holds the cell and face
//! geometry, as PETSc's `DMPlexComputeGeometryFVM`.
//!
#![doc = include_str!("../options.md")]

mod geometry;
mod limiter;
mod model;
mod ode;

pub use geometry::{Face, Geometry, Side};
pub use limiter::{Limiter, Reconstruction};
pub use model::{FvModel, hll, rusanov};
pub use ode::FvOde;

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::{Comm, LocalIndex, Options, RealScalar, Result};
    use oxpetsc_dm::{CellType, Group, Mesh};
    use oxpetsc_ts::{Fun, Params, Part, Stage, Tangent, TimeProblem};
    use oxpetsc_vec::{NormType, Vector};

    /// Shallow water with a wall on every side, Rusanov's flux, and the gravity a parameter.
    struct Water;

    fn sw_flux<S: RealScalar>(g: S, u: &[S; 3], n: &[f64; 2]) -> [S; 3] {
        let (n0, n1) = (S::from_f64(n[0]), S::from_f64(n[1]));
        let uhn = u[1] * n0 + u[2] * n1;
        let p = g * u[0] * u[0] * S::from_f64(0.5);
        [uhn, u[1] / u[0] * uhn + p * n0, u[2] / u[0] * uhn + p * n1]
    }

    impl FvModel<3, 2> for Water {
        fn flux<S: RealScalar>(
            &self,
            _t: f64,
            _x: &[f64; 2],
            n: &[f64; 2],
            ul: &[S; 3],
            ur: &[S; 3],
            p: &Params<S>,
        ) -> [S; 3] {
            let g = p.global(0);
            rusanov(
                n,
                ul,
                ur,
                |u, n| sw_flux(g, u, n),
                |u, n| {
                    let un = (u[1] * S::from_f64(n[0]) + u[2] * S::from_f64(n[1])) / u[0];
                    un.abs() + (g * u[0]).sqrt()
                },
            )
        }

        fn boundary<S: RealScalar>(
            &self,
            _group: &str,
            _t: f64,
            _x: &[f64; 2],
            _n: &[f64; 2],
            u: &[S; 3],
            _p: &Params<S>,
        ) -> [S; 3] {
            [u[0], -u[1], -u[2]]
        }
    }

    /// The unit square in `m` by `m` quadrilaterals with the group `wall` around it.
    fn square(comm: &Comm, m: usize) -> Result<Mesh> {
        let (mut cells, mut coords, mut wall) = (Vec::new(), Vec::new(), Vec::new());
        let id = |i: usize, j: usize| (j * (m + 1) + i) as LocalIndex;
        for j in 0..=m {
            for i in 0..=m {
                // Perturbed interior vertices.
                let s = if i % m != 0 && j % m != 0 {
                    0.1 / m as f64
                } else {
                    0.0
                };
                let a = (i * 7 + j * 3) as f64;
                coords.push(i as f64 / m as f64 + s * a.sin());
                coords.push(j as f64 / m as f64 + s * a.cos());
            }
        }
        for j in 0..m {
            for i in 0..m {
                cells.extend([id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        for k in 0..m {
            wall.extend([id(k, 0), id(k + 1, 0), id(k, m), id(k + 1, m)]);
            wall.extend([id(0, k), id(0, k + 1), id(m, k), id(m, k + 1)]);
        }
        let groups = vec![Group::new(Some("wall".into()), 1, 1, wall)];
        let mesh = Mesh::from_arrays(comm, CellType::Quadrilateral, cells, coords, groups)?;
        mesh.distribute_faces(2)
    }

    fn hump(x: &[f64; 2]) -> [f64; 3] {
        let r2 = (x[0] - 0.4).powi(2) + (x[1] - 0.6).powi(2);
        [1.0 + (-r2 / 0.05).exp(), 0.1 * x[1], -0.2 * x[0]]
    }

    fn stage(z: &Vector<f64>, shift: f64) -> Stage<'_, f64> {
        Stage {
            part: Part::Full,
            shift,
            z,
        }
    }

    #[test]
    fn options_table_is_current() {
        let options = Options::new();
        let comm = Comm::serial();
        let mesh = square(&comm, 2).unwrap();
        let mut ode = FvOde::<f64, _, 3, 2>::new(&mesh, &Water, &[1.0], &["wall"]).unwrap();
        ode.set_from_options(&options).unwrap();
        let table = options.table(&["Finite volumes (FV)"]);
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/options.md");
        if std::env::var_os("OXPETSC_BLESS").is_some() {
            std::fs::write(path, &table).unwrap();
        }
        let current = std::fs::read_to_string(path).unwrap_or_default();
        assert!(
            current == table,
            "options.md is out of date; run with OXPETSC_BLESS=1"
        );
    }

    #[test]
    fn walls_conserve_mass_and_keep_rest() {
        let comm = Comm::serial();
        let mesh = square(&comm, 6).unwrap();
        for limiter in [Limiter::Sin, Limiter::Minmod, Limiter::None] {
            let mut ode = FvOde::<f64, _, 3, 2>::new(&mesh, &Water, &[1.0], &["wall"]).unwrap();
            ode.set_limiter(limiter);
            let u = ode.cell_values(hump).unwrap();
            let mut s = u.duplicate();
            ode.eval(0.0, Fun::Slope(Part::Full), &u, &mut s).unwrap();
            let geo = ode.geometry();
            let mass: f64 = (0..geo.num_owned_cells())
                .map(|c| geo.volume(c) * s.cpu().unwrap()[3 * c])
                .sum();
            assert!(mass.abs() < 1e-12, "{limiter:?}: mass changes at {mass}");
            assert!(s.norm(NormType::Infinity).unwrap() > 1e-3);
            let rest = ode.cell_values(|_| [2.0, 0.0, 0.0]).unwrap();
            ode.eval(0.0, Fun::Slope(Part::Full), &rest, &mut s)
                .unwrap();
            let r = s.norm(NormType::Infinity).unwrap();
            assert!(r < 1e-12, "{limiter:?}: a lake at rest moves at {r}");
        }
    }

    #[test]
    fn jacobians_and_adjoints_match_differences() {
        let comm = Comm::serial();
        let mesh = square(&comm, 5).unwrap();
        for recon in [Reconstruction::Upwind, Reconstruction::LeastSquares] {
            let mut ode = FvOde::<f64, _, 3, 2>::new(&mesh, &Water, &[1.0], &["wall"]).unwrap();
            ode.set_reconstruction(recon).unwrap();
            // Van Albada's limiter; the small step below stays off the kinks of min and max.
            ode.set_limiter(Limiter::VanAlbada);
            let u = ode.cell_values(hump).unwrap();
            let n = u.cpu().unwrap().len();
            let dir: Vec<f64> = (0..n)
                .map(|i| ((i * 37 % 11) as f64 - 5.0) * 1e-2)
                .collect();
            let mut du = u.duplicate();
            du.cpu_mut().unwrap().copy_from_slice(&dir);
            let mut z = u.duplicate();
            z.set(0.0);
            let shift = 3.0;
            // Central differences of the stage residual along du.
            let h = 1e-7;
            let g = |ode: &mut FvOde<f64, Water, 3, 2>, s: f64| {
                let mut x = u.duplicate();
                for (x, (&u, &d)) in x
                    .cpu_mut()
                    .unwrap()
                    .iter_mut()
                    .zip(u.cpu().unwrap().iter().zip(&dir))
                {
                    *x = u + s * d;
                }
                let mut r = u.duplicate();
                ode.eval(0.0, Fun::Stage(stage(&z, shift)), &x, &mut r)
                    .unwrap();
                r.cpu().unwrap().to_vec()
            };
            let (gp, gm) = (g(&mut ode, h), g(&mut ode, -h));
            let fd: Vec<f64> = gp
                .iter()
                .zip(&gm)
                .map(|(a, b)| (a - b) / (2.0 * h))
                .collect();
            let j = ode.jacobian(0.0, stage(&z, shift), &u).unwrap();
            let mut jv = u.duplicate();
            j.mult(&du, &mut jv).unwrap();
            let mut tv = u.duplicate();
            let tan = Tangent {
                dp: &[0.0],
                dz: None,
            };
            ode.tangent_eval(0.0, Fun::Stage(stage(&z, shift)), tan, &u, &du, &mut tv)
                .unwrap();
            let scale = fd.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for ((a, b), c) in fd.iter().zip(jv.cpu().unwrap()).zip(tv.cpu().unwrap()) {
                assert!(
                    (a - c).abs() < 1e-6 * scale,
                    "{recon:?}: tangent {c} against {a}"
                );
                assert!(
                    (a - b).abs() < 1e-6 * scale,
                    "{recon:?}: J v {b} against {a}"
                );
            }
            // w^T (dF/dx) v and w^T dF/dp from the adjoint against differences.
            let mut w = u.duplicate();
            for (i, w) in w.cpu_mut().unwrap().iter_mut().enumerate() {
                *w = ((i * 13 % 7) as f64 - 3.0) * 0.1;
            }
            let mut xbar = [u.duplicate()];
            let mut mu = vec![vec![0.0]];
            ode.slope_adjoint(0.0, Part::Full, &u, &[Some(&w)], Some(&mut xbar), &mut mu)
                .unwrap();
            let slope = |ode: &mut FvOde<f64, Water, 3, 2>, x: &Vector<f64>| {
                let mut s = x.duplicate();
                ode.eval(0.0, Fun::Slope(Part::Full), x, &mut s).unwrap();
                s.dot(&w).unwrap()
            };
            let mut xp = u.duplicate();
            let mut xm = u.duplicate();
            for (i, &di) in dir.iter().enumerate().take(n) {
                xp.cpu_mut().unwrap()[i] = u.cpu().unwrap()[i] + h * di;
                xm.cpu_mut().unwrap()[i] = u.cpu().unwrap()[i] - h * di;
            }
            let fd = (slope(&mut ode, &xp) - slope(&mut ode, &xm)) / (2.0 * h);
            let ad = xbar[0].dot(&du).unwrap();
            assert!(
                (fd - ad).abs() < 1e-6 * fd.abs(),
                "{recon:?}: {ad} against {fd}"
            );
            let params = |g: f64| {
                let p = [g];
                let mut o = FvOde::<f64, _, 3, 2>::new(&mesh, &Water, &p, &["wall"]).unwrap();
                o.set_reconstruction(recon).unwrap();
                o.set_limiter(Limiter::VanAlbada);
                let mut s = u.duplicate();
                o.eval(0.0, Fun::Slope(Part::Full), &u, &mut s).unwrap();
                s.dot(&w).unwrap()
            };
            let fd = (params(1.0 + h) - params(1.0 - h)) / (2.0 * h);
            assert!(
                (fd - mu[0][0]).abs() < 1e-6 * fd.abs(),
                "{recon:?}: {} against {fd}",
                mu[0][0]
            );
        }
    }
}
