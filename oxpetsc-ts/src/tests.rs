//! Adjoints against finite differences, and checkpoint schedules against storing every step.

use crate::{Cost, GridOde, Model, Params, Terms, Ts};
use oxpetsc_core::{Comm, Options, Scalar};
use oxpetsc_dm::{Boundary, Da, DaBuilder, Patch};
use oxpetsc_vec::Vector;

/// The Brusselator on a periodic 1-D grid: diffusion stiff, reaction nonstiff, `p = [a, b]`;
/// with `mass`, the mass `[1 + u^2 / 2, 2]`.
struct Brusselator {
    mass: bool,
}

impl Model<2> for Brusselator {
    fn eval<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
        let c = S::from_f64;
        let [u, v] = x[0];
        let (w, e) = (x[-1], x[1]);
        let s = c(0.02 * 12.0 * 12.0);
        eq.stiff = [
            (w[0] - c(2.0) * u + e[0]) * s,
            (w[1] - c(2.0) * v + e[1]) * s,
        ];
        let (a, b) = (p.global(0), p.global(1));
        eq.nonstiff = [a - (b + S::one()) * u + u * u * v, b * u - u * u * v];
        if self.mass {
            eq.mass = [S::one() + c(0.5) * u * u, c(2.0)];
        }
    }
}

const PARAMS: [f64; 2] = [1.0, 3.0];

fn grid() -> Da {
    DaBuilder::new_1d(&Comm::serial(), 12)
        .boundary(&[Boundary::Periodic])
        .dof(2)
        .build()
        .unwrap()
}

fn initial(da: &Da) -> Vector<f64> {
    let mut u = da.global_vector::<f64>();
    for (k, x) in u.as_mut_slice().iter_mut().enumerate() {
        let i = (k / 2) as f64;
        *x = if k % 2 == 0 {
            1.0 + 0.5 * (i * 0.5).sin()
        } else {
            3.0
        };
    }
    u
}

/// The model and the options of a test case; `+mass` selects the mass.
fn case(opts: &str) -> (Brusselator, String) {
    let mass = opts.contains("+mass");
    (Brusselator { mass }, opts.replace("+mass", ""))
}

fn stepper(opts: &str) -> Ts<f64> {
    let options = Options::new();
    options.parse_str(&format!(
        "-ts_time_step 0.01 -ts_max_time 0.2 -snes_rtol 1e-13 -snes_atol 1e-14 -ksp_rtol 1e-14 {opts}"
    ));
    let mut ts = Ts::new(&Comm::serial());
    ts.set_from_options(&options).unwrap();
    ts
}

/// The gradients of `u_0(T)` with respect to the initial state and the parameters.
fn gradient(opts: &str, params: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let da = grid();
    let mut u = initial(&da);
    let (model, opts) = case(opts);
    let mut ts = stepper(&opts);
    let mut ode = GridOde::new(&da, &model, params).unwrap();
    let mut rec = ts.solve_recorded(&mut ode, &mut u).unwrap();
    let mut lambda = [da.global_vector::<f64>()];
    lambda[0].as_mut_slice()[0] = 1.0;
    let mut mu = vec![vec![0.0; params.len()]];
    rec.adjoint(&mut lambda, &mut mu).unwrap();
    (lambda[0].as_slice().to_vec(), mu.remove(0))
}

fn final_value(opts: &str, u0: &Vector<f64>, params: &[f64]) -> f64 {
    let da = grid();
    let mut u = da.global_vector::<f64>();
    u.copy_from(u0).unwrap();
    let (model, opts) = case(opts);
    stepper(&opts)
        .solve(&mut GridOde::new(&da, &model, params).unwrap(), &mut u)
        .unwrap();
    u.as_slice()[0]
}

const METHODS: [&str; 18] = [
    "-ts_type cn",
    "-ts_type beuler",
    "-ts_type dirk -ts_adapt_type none",
    "-ts_type dirk -ts_dirk_type s212 -ts_adapt_type none",
    "-ts_type dirk -ts_dirk_type es325sal -ts_adapt_type none",
    "-ts_type cn +mass",
    "-ts_type dirk -ts_dirk_type s212 -ts_adapt_type none +mass",
    "-ts_type rk -ts_rk_type 4",
    "-ts_type rk -ts_adapt_type none",
    "-ts_type arkimex -ts_adapt_type none",
    "-ts_type arkimex -ts_arkimex_type 2e -ts_adapt_type none",
    "-ts_type bdf -ts_adapt_type none",
    "-ts_type bdf -ts_bdf_order 4 -ts_adapt_type none +mass",
    "-ts_type bdf -ts_bdf_order 3 -ts_bdf_start dirk -ts_adapt_type none",
    "-ts_type bdf -ts_bdf_order 6 -ts_bdf_initial_guess_extrapolate 0 -ts_adapt_type none",
    "-ts_type ssp",
    "-ts_type ssp -ts_ssp_type rks3 -ts_ssp_num_stages 4",
    "-ts_type ssp -ts_ssp_type rk104",
];

/// The adjoint of every method matches central differences of the forward run.
#[test]
fn adjoint_matches_finite_differences() {
    let da = grid();
    for opts in METHODS {
        let (lambda, mu) = gradient(opts, &PARAMS);
        let h = 1e-6;
        for k in [0, 1, 6, 23] {
            let mut plus = initial(&da);
            plus.as_mut_slice()[k] += h;
            let mut minus = initial(&da);
            minus.as_mut_slice()[k] -= h;
            let fd = (final_value(opts, &plus, &PARAMS) - final_value(opts, &minus, &PARAMS))
                / (2.0 * h);
            assert!(
                (fd - lambda[k]).abs() < 1e-6,
                "{opts}: u0[{k}] adjoint {} fd {fd}",
                lambda[k]
            );
        }
        for k in 0..2 {
            let (mut plus, mut minus) = (PARAMS, PARAMS);
            plus[k] += h;
            minus[k] -= h;
            let u0 = initial(&da);
            let fd = (final_value(opts, &u0, &plus) - final_value(opts, &u0, &minus)) / (2.0 * h);
            assert!(
                (fd - mu[k]).abs() < 1e-6,
                "{opts}: p[{k}] adjoint {} fd {fd}",
                mu[k]
            );
        }
    }
}

/// Every checkpoint schedule gives the gradients of storing every step's record, to the bit.
#[test]
fn schedules_match_store_all() {
    for opts in METHODS {
        let reference = gradient(opts, &PARAMS);
        for schedule in [
            "-ts_trajectory_solution_only",
            "-ts_trajectory_max_cps_ram 1",
            "-ts_trajectory_max_cps_ram 3 -ts_trajectory_solution_only",
            "-ts_trajectory_max_cps_ram 4",
            "-ts_trajectory_memory_type cams -ts_trajectory_max_units_ram 4",
            "-ts_trajectory_memory_type cams -ts_trajectory_max_units_ram 9",
        ] {
            let g = gradient(&format!("{opts} {schedule}"), &PARAMS);
            assert!(g == reference, "{opts} {schedule}");
        }
    }
    // Adaptive runs store every step.
    for opts in [
        "-ts_type rk -ts_rk_type 5dp",
        "-ts_type arkimex",
        "-ts_type dirk",
        "-ts_type bdf -ts_bdf_order 3",
    ] {
        let reference = gradient(opts, &PARAMS);
        let g = gradient(&format!("{opts} -ts_trajectory_solution_only"), &PARAMS);
        assert!(g == reference, "{opts}");
    }
}

/// Two costs: `a u_2(T)^2 + v_5(T)^3 + ∫ sum of u_i u_{i+1} + a v_i^2`, and `∫ sin(t) v` at
/// point 3 only. The tests add `u_0(T)` to the first through `lambda`.
struct Costs;

impl Cost<2> for Costs {
    fn costs(&self) -> usize {
        2
    }

    fn integrand<S: Scalar>(&self, t: f64, x: &Patch<S, 2>, p: &Params<S>, r: &mut [S]) {
        let [u, v] = x[0];
        r[0] = u * x[1][0] + p.global(0) * v * v;
        if x.i() == 3 {
            r[1] = S::from_f64(t.sin()) * v;
        }
    }

    fn terminal<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, p: &Params<S>, phi: &mut [S]) {
        let [u, v] = x[0];
        match x.i() {
            2 => phi[0] = p.global(0) * u * u,
            5 => phi[0] = v * v * v,
            _ => {}
        }
    }
}

/// The integrands of [`Costs`] alone.
struct IntegralsOf(Costs);

impl Cost<2> for IntegralsOf {
    const TERMINAL: bool = false;

    fn costs(&self) -> usize {
        2
    }

    fn integrand<S: Scalar>(&self, t: f64, x: &Patch<S, 2>, p: &Params<S>, r: &mut [S]) {
        self.0.integrand(t, x, p, r);
    }
}

/// The terminal terms of the costs enter their values and gradients: against the costs without
/// them, the value gains `phi(u(T))` and `lambda` its gradient.
#[test]
fn terminal_terms_are_counted() {
    let da = grid();
    let (model, opts) = case("-ts_type cn +mass");
    let mut u = initial(&da);
    let mut ts = stepper(&opts);
    let mut ode = GridOde::new(&da, &model, &PARAMS).unwrap();
    let mut rec = ts.solve_recorded(&mut ode, &mut u).unwrap();
    let run = |rec: &mut crate::Recording<'_, f64, GridOde<'_, f64, Brusselator, 2>>,
               full: bool| {
        let mut lambda = [da.global_vector::<f64>(), da.global_vector::<f64>()];
        let mut mu = vec![vec![0.0; 2]; 2];
        let mut value = [0.0; 2];
        if full {
            rec.adjoint_with_cost(&Costs, &mut lambda, &mut mu, &mut value)
        } else {
            rec.adjoint_with_cost(&IntegralsOf(Costs), &mut lambda, &mut mu, &mut value)
        }
        .unwrap();
        (value, lambda, mu)
    };
    let (full, lf, mf) = run(&mut rec, true);
    let (part, lp, mp) = run(&mut rec, false);
    let x = u.as_slice();
    let (u2, v5) = (x[4], x[11]);
    let phi = PARAMS[0] * u2 * u2 + v5 * v5 * v5;
    assert!(
        (full[0] - part[0] - phi).abs() < 1e-12 * phi.abs(),
        "{full:?} {part:?} {phi}"
    );
    assert_eq!(full[1], part[1]);
    // The terminal gradient reaches lambda through the run, so compare with dphi/dp only.
    assert!((mf[0][0] - mp[0][0]).abs() > 0.0 && (mf[1][0] - mp[1][0]).abs() == 0.0);
    assert!(lf[0].as_slice() != lp[0].as_slice() && lf[1].as_slice() == lp[1].as_slice());
}

/// The values and the gradients of both costs with respect to the initial state and the
/// parameters.
fn integral_gradient(
    opts: &str,
    u0: &Vector<f64>,
    params: &[f64],
) -> [(f64, Vec<f64>, Vec<f64>); 2] {
    let da = grid();
    let mut u = u0.clone();
    let (model, opts) = case(opts);
    let mut ts = stepper(&opts);
    let mut ode = GridOde::new(&da, &model, params).unwrap();
    let mut rec = ts.solve_recorded(&mut ode, &mut u).unwrap();
    let final_u0 = u.as_slice()[0];
    let mut lambda = [da.global_vector::<f64>(), da.global_vector::<f64>()];
    lambda[0].as_mut_slice()[0] = 1.0;
    let mut mu = vec![vec![0.0; params.len()]; 2];
    let mut integral = [0.0; 2];
    rec.adjoint_with_cost(&Costs, &mut lambda, &mut mu, &mut integral)
        .unwrap();
    let [l0, l1] = lambda;
    let [m0, m1]: [Vec<f64>; 2] = mu.try_into().unwrap();
    [
        (final_u0 + integral[0], l0.as_slice().to_vec(), m0),
        (integral[1], l1.as_slice().to_vec(), m1),
    ]
}

/// Costs: their adjoint gradients match central differences of their values.
#[test]
fn integral_costs_match_finite_differences() {
    let da = grid();
    for opts in [
        "-ts_type rk -ts_rk_type 4",
        "-ts_type cn",
        "-ts_type dirk -ts_dirk_type es324sal -ts_adapt_type none +mass",
        "-ts_type arkimex -ts_adapt_type none",
        "-ts_type bdf -ts_bdf_order 3 -ts_adapt_type none",
        "-ts_type ssp -ts_ssp_type rks3",
    ] {
        let base = initial(&da);
        let g = integral_gradient(opts, &base, &PARAMS);
        let h = 1e-6;
        for k in [0, 1, 6, 7, 23] {
            let (mut plus, mut minus) = (initial(&da), initial(&da));
            plus.as_mut_slice()[k] += h;
            minus.as_mut_slice()[k] -= h;
            let (gp, gm) = (
                integral_gradient(opts, &plus, &PARAMS),
                integral_gradient(opts, &minus, &PARAMS),
            );
            for c in 0..2 {
                let fd = (gp[c].0 - gm[c].0) / (2.0 * h);
                assert!(
                    (fd - g[c].1[k]).abs() < 1e-6 * fd.abs().max(1.0),
                    "{opts}: cost {c} u0[{k}] adjoint {} fd {fd}",
                    g[c].1[k]
                );
            }
        }
        for k in 0..2 {
            let (mut plus, mut minus) = (PARAMS, PARAMS);
            plus[k] += h;
            minus[k] -= h;
            let (gp, gm) = (
                integral_gradient(opts, &base, &plus),
                integral_gradient(opts, &base, &minus),
            );
            for c in 0..2 {
                let fd = (gp[c].0 - gm[c].0) / (2.0 * h);
                assert!(
                    (fd - g[c].2[k]).abs() < 1e-6 * fd.abs().max(1.0),
                    "{opts}: cost {c} p[{k}] adjoint {} fd {fd}",
                    g[c].2[k]
                );
            }
        }
    }
    // The quadrature has the method's order: RK4 with half the step changes the integral by
    // O(h^4), where the trapezoidal rule on steps would change it by O(h^2).
    let h1 = integral_gradient("-ts_type rk -ts_rk_type 4", &initial(&da), &PARAMS);
    let h2 = integral_gradient(
        "-ts_type rk -ts_rk_type 4 -ts_time_step 0.005",
        &initial(&da),
        &PARAMS,
    );
    let diff = (h1[1].0 - h2[1].0).abs() / h1[1].0.abs();
    assert!(diff > 0.0 && diff < 1e-8, "{diff}");
    // BDF integrates its interpolating polynomial: order 3 with BDF3, though the integrand
    // changes sign.
    let exact = integral_gradient(
        "-ts_type rk -ts_rk_type 4 -ts_time_step 1e-4",
        &initial(&da),
        &PARAMS,
    );
    let bdf = |dt: f64| {
        let opts = format!(
            "-ts_type bdf -ts_bdf_order 3 -ts_bdf_start dirk -ts_adapt_type none -ts_time_step {dt}"
        );
        (integral_gradient(&opts, &initial(&da), &PARAMS)[1].0 - exact[1].0).abs()
    };
    let rate = (bdf(0.01) / bdf(0.005)).log2();
    assert!(rate > 2.8, "BDF3 quadrature rate {rate}");
}

/// Gradients and Hessian-vector products of a run: with `integral`, of the two costs of
/// [`Costs`], else of `u_0(T)` alone; per cost `(lambda, mu, hu, hp)`.
type Second = Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)>;

fn direction(da: &Da) -> (Vector<f64>, [f64; 2]) {
    let mut du = da.global_vector::<f64>();
    for (k, x) in du.as_mut_slice().iter_mut().enumerate() {
        *x = 0.1 * (k as f64 * 0.7).cos();
    }
    (du, [0.3, -0.2])
}

fn second_order(opts: &str, u0: &Vector<f64>, params: &[f64], integral: bool, hv: bool) -> Second {
    let da = grid();
    let mut u = u0.clone();
    let (model, opts) = case(opts);
    let mut ts = stepper(&opts);
    let mut ode = GridOde::new(&da, &model, params).unwrap();
    let mut rec = ts.solve_recorded(&mut ode, &mut u).unwrap();
    let nc = if integral { 2 } else { 1 };
    let mut out = Vec::new();
    // Twice, to check that the recording can be used again.
    for _ in 0..2 {
        let mut lambda: Vec<_> = (0..nc).map(|_| da.global_vector::<f64>()).collect();
        lambda[0].as_mut_slice()[0] = 1.0;
        let mut mu = vec![vec![0.0; params.len()]; nc];
        let mut q = vec![0.0; nc];
        let mut hu: Vec<_> = (0..nc).map(|_| da.global_vector::<f64>()).collect();
        let mut hp = vec![vec![0.0; params.len()]; nc];
        let (du, dp) = direction(&da);
        let prod = crate::HessianProduct {
            du0: &du,
            dp: &dp,
            hu: &mut hu,
            hp: &mut hp,
        };
        match (integral, hv) {
            (false, false) => rec.adjoint(&mut lambda, &mut mu),
            (true, false) => rec.adjoint_with_cost(&Costs, &mut lambda, &mut mu, &mut q),
            (false, true) => rec.hessian_product(&mut lambda, &mut mu, prod),
            (true, true) => {
                rec.hessian_product_with_cost(&Costs, &mut lambda, &mut mu, &mut q, prod)
            }
        }
        .unwrap();
        let run: Second = (0..nc)
            .map(|c| {
                let v = |x: &Vector<f64>| x.as_slice().to_vec();
                (v(&lambda[c]), mu[c].clone(), v(&hu[c]), hp[c].clone())
            })
            .collect();
        if out.is_empty() {
            out = run;
        } else {
            assert!(out == run, "{opts}: a second sweep differs");
        }
    }
    out
}

/// Hessian-vector products match central differences of the adjoint gradients along the
/// direction, and their gradients match the first-order adjoint.
#[test]
fn hessian_products_match_finite_differences() {
    let da = grid();
    let (du, dp) = direction(&da);
    for (opts, integral) in [
        ("-ts_type cn", false),
        ("-ts_type rk -ts_rk_type 4", false),
        (
            "-ts_type dirk -ts_dirk_type s212 -ts_adapt_type none +mass",
            false,
        ),
        ("-ts_type arkimex -ts_adapt_type none", false),
        ("-ts_type rk -ts_rk_type 4", true),
        ("-ts_type cn +mass", true),
        (
            "-ts_type dirk -ts_dirk_type es324sal -ts_adapt_type none",
            true,
        ),
        (
            "-ts_type arkimex -ts_arkimex_type 2e -ts_adapt_type none",
            true,
        ),
        (
            "-ts_type bdf -ts_bdf_order 4 -ts_adapt_type none +mass",
            true,
        ),
        ("-ts_type bdf -ts_bdf_start dirk -ts_adapt_type none", false),
    ] {
        let base = initial(&da);
        let s = second_order(opts, &base, &PARAMS, integral, true);
        let g = second_order(opts, &base, &PARAMS, integral, false);
        let h = 1e-4;
        let shifted = |sign: f64| {
            let mut u = base.clone();
            u.axpy(sign * h, &du).unwrap();
            let p = [PARAMS[0] + sign * h * dp[0], PARAMS[1] + sign * h * dp[1]];
            second_order(opts, &u, &p, integral, false)
        };
        let (gp, gm) = (shifted(1.0), shifted(-1.0));
        for c in 0..s.len() {
            let close = |a: &[f64], b: &[f64], tol: f64| {
                a.iter()
                    .zip(b)
                    .all(|(x, y)| (x - y).abs() <= tol * y.abs().max(1.0))
            };
            assert!(close(&s[c].0, &g[c].0, 1e-12), "{opts}: cost {c} lambda");
            assert!(close(&s[c].1, &g[c].1, 1e-12), "{opts}: cost {c} mu");
            let fd = |k: usize| -> Vec<f64> {
                let (p, m) = match k {
                    0 => (&gp[c].0, &gm[c].0),
                    _ => (&gp[c].1, &gm[c].1),
                };
                p.iter().zip(m).map(|(a, b)| (a - b) / (2.0 * h)).collect()
            };
            let (fu, fp) = (fd(0), fd(1));
            for (k, (a, b)) in s[c].2.iter().zip(&fu).enumerate() {
                assert!(
                    (a - b).abs() < 1e-9 * b.abs().max(1.0),
                    "{opts}: cost {c} hu[{k}] {a} fd {b}"
                );
            }
            for (k, (a, b)) in s[c].3.iter().zip(&fp).enumerate() {
                assert!(
                    (a - b).abs() < 1e-9 * b.abs().max(1.0),
                    "{opts}: cost {c} hp[{k}] {a} fd {b}"
                );
            }
        }
    }
}

/// Every checkpoint schedule gives the Hessian-vector products of storing every record, to
/// the bit, and so does a recording used for a second sweep.
#[test]
fn hessian_schedules_match_store_all() {
    let da = grid();
    for opts in [
        "-ts_type cn",
        "-ts_type rk -ts_rk_type 4",
        "-ts_type dirk -ts_dirk_type s212 -ts_adapt_type none +mass",
        "-ts_type bdf -ts_bdf_order 3 -ts_adapt_type none +mass",
    ] {
        let reference = second_order(opts, &initial(&da), &PARAMS, true, true);
        for schedule in [
            "-ts_trajectory_solution_only",
            "-ts_trajectory_max_cps_ram 1",
            "-ts_trajectory_max_cps_ram 3 -ts_trajectory_solution_only",
            "-ts_trajectory_max_cps_ram 4",
            "-ts_trajectory_memory_type cams -ts_trajectory_max_units_ram 4",
        ] {
            let s = second_order(
                &format!("{opts} {schedule}"),
                &initial(&da),
                &PARAMS,
                true,
                true,
            );
            assert!(s == reference, "{opts} {schedule}");
        }
    }
}

/// `u_0(T)^2` as a terminal term.
struct Square;

impl Cost<2> for Square {
    const INTEGRAND: bool = false;

    fn costs(&self) -> usize {
        1
    }

    fn terminal<S: Scalar>(&self, _t: f64, x: &Patch<S, 2>, _p: &Params<S>, phi: &mut [S]) {
        if x.i() == 0 {
            phi[0] = x[0][0] * x[0][0];
        }
    }
}

/// Second-order terminal terms given on entry give the products of the same cost given point by
/// point, with `du(T)` from the recording's tangent.
#[test]
fn terminal_seeds_on_entry_match_point_terms() {
    let da = grid();
    let (du, dp) = direction(&da);
    let opts = "-ts_type dirk -ts_dirk_type s212 -ts_adapt_type none";
    let mut u = initial(&da);
    let model = Brusselator { mass: false };
    let mut ts = stepper(opts);
    let mut ode = GridOde::new(&da, &model, &PARAMS).unwrap();
    let mut rec = ts.solve_recorded(&mut ode, &mut u).unwrap();
    let mut tangent = da.global_vector::<f64>();
    rec.tangent(&du, &dp, &mut tangent).unwrap();
    let du_t = tangent.as_slice()[0];
    let u_t = u.as_slice()[0];
    let mut run = |entry: bool| {
        let mut lambda = [da.global_vector::<f64>()];
        let mut hu = [da.global_vector::<f64>()];
        let (mut mu, mut hp) = (vec![vec![0.0; 2]], vec![vec![0.0; 2]]);
        if entry {
            lambda[0].as_mut_slice()[0] = 2.0 * u_t;
            hu[0].as_mut_slice()[0] = 2.0 * du_t;
        }
        let hv = crate::HessianProduct {
            du0: &du,
            dp: &dp,
            hu: &mut hu,
            hp: &mut hp,
        };
        if entry {
            rec.hessian_product(&mut lambda, &mut mu, hv).unwrap();
        } else {
            rec.hessian_product_with_cost(&Square, &mut lambda, &mut mu, &mut [0.0], hv)
                .unwrap();
        }
        let [h] = hu;
        (h.as_slice().to_vec(), hp.remove(0))
    };
    let (au, ap) = run(false);
    let (eu, ep) = run(true);
    for (a, e) in au.iter().zip(&eu).chain(ap.iter().zip(&ep)) {
        assert!((a - e).abs() < 1e-12 * a.abs().max(1.0), "{a} {e}");
    }
}

/// Tangents of the final state match central differences of the forward run, with every
/// schedule, and before and after an adjoint sweep.
#[test]
fn tangents_match_finite_differences() {
    let da = grid();
    let (du, dp) = direction(&da);
    for opts in [
        "-ts_type cn +mass",
        "-ts_type rk -ts_rk_type 4",
        "-ts_type dirk -ts_dirk_type es324sal -ts_adapt_type none",
        "-ts_type arkimex -ts_adapt_type none",
        "-ts_type bdf -ts_bdf_order 3 -ts_adapt_type none +mass",
    ] {
        let (model, base) = case(opts);
        let final_state = |s: f64| {
            let mut u = initial(&da);
            u.axpy(s, &du).unwrap();
            let p = [PARAMS[0] + s * dp[0], PARAMS[1] + s * dp[1]];
            stepper(&base)
                .solve(&mut GridOde::new(&da, &model, &p).unwrap(), &mut u)
                .unwrap();
            u
        };
        let h = 1e-6;
        let mut fd = final_state(h);
        fd.axpy(-1.0, &final_state(-h)).unwrap();
        fd.scale(1.0 / (2.0 * h));
        let mut reference = None;
        for schedule in [
            "",
            "-ts_trajectory_solution_only",
            "-ts_trajectory_max_cps_ram 3",
            "-ts_trajectory_memory_type cams -ts_trajectory_max_units_ram 4",
        ] {
            let mut u = initial(&da);
            let mut ts = stepper(&format!("{base} {schedule}"));
            let mut ode = GridOde::new(&da, &model, &PARAMS).unwrap();
            let mut rec = ts.solve_recorded(&mut ode, &mut u).unwrap();
            let mut dt = da.global_vector::<f64>();
            rec.tangent(&du, &dp, &mut dt).unwrap();
            let mut lambda = [da.global_vector::<f64>()];
            rec.adjoint(&mut lambda, &mut []).unwrap();
            let mut again = da.global_vector::<f64>();
            rec.tangent(&du, &dp, &mut again).unwrap();
            let t = dt.as_slice().to_vec();
            assert!(
                again.as_slice() == t,
                "{opts} {schedule}: a second tangent differs"
            );
            for (k, (a, b)) in t.iter().zip(fd.as_slice()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-8 * b.abs().max(1.0),
                    "{opts} {schedule}: du[{k}] {a} fd {b}"
                );
            }
            match &reference {
                None => reference = Some(t),
                Some(r) => assert!(*r == t, "{opts} {schedule}"),
            }
        }
    }
}

/// BDF has its order with fixed steps: with the DIRK start up to order 4, and with PETSc's half
/// step start up to order 2.
#[test]
fn bdf_has_its_order() {
    let da = grid();
    let model = Brusselator { mass: false };
    let run = |opts: &str| {
        let mut u = initial(&da);
        let options = Options::new();
        options.parse_str(&format!(
            "-ts_max_time 0.4 -snes_rtol 1e-14 -snes_atol 1e-15 -ksp_rtol 1e-15 {opts}"
        ));
        let mut ts = Ts::new(&Comm::serial());
        ts.set_from_options(&options).unwrap();
        ts.solve(&mut GridOde::new(&da, &model, &PARAMS).unwrap(), &mut u)
            .unwrap();
        u
    };
    let exact = run("-ts_type rk -ts_rk_type 4 -ts_adapt_type none -ts_time_step 1e-4");
    let error = |opts: &str, dt: f64| {
        let mut u = run(&format!("{opts} -ts_adapt_type none -ts_time_step {dt}"));
        u.axpy(-1.0, &exact).unwrap();
        u.norm(oxpetsc_vec::NormType::Infinity).unwrap()
    };
    for (k, start, min) in [
        (1, "half", 0.9),
        (2, "half", 1.9),
        (3, "half", 1.8), // the half step limits the start to order 2
        (2, "dirk", 1.9),
        (3, "dirk", 2.9),
        (4, "dirk", 3.8),
    ] {
        let opts = format!("-ts_type bdf -ts_bdf_order {k} -ts_bdf_start {start}");
        let (e1, e2) = (error(&opts, 0.01), error(&opts, 0.005));
        let rate = (e1 / e2).log2();
        assert!(
            rate > min,
            "bdf {k} {start}: errors {e1:e} {e2:e}, rate {rate}"
        );
    }
}

/// The SSP methods have their orders, and their quadratures of integral costs too.
#[test]
fn ssp_has_its_order() {
    let da = grid();
    let model = Brusselator { mass: false };
    let run = |opts: &str| {
        let mut u = initial(&da);
        let options = Options::new();
        options.parse_str(&format!("-ts_max_time 0.4 {opts}"));
        let mut ts = Ts::new(&Comm::serial());
        ts.set_from_options(&options).unwrap();
        ts.solve(&mut GridOde::new(&da, &model, &PARAMS).unwrap(), &mut u)
            .unwrap();
        u
    };
    let exact = run("-ts_type rk -ts_rk_type 4 -ts_adapt_type none -ts_time_step 1e-4");
    let reference = integral_gradient(
        "-ts_type rk -ts_rk_type 4 -ts_time_step 1e-4",
        &initial(&da),
        &PARAMS,
    );
    for (opts, min) in [
        ("-ts_ssp_type rks2", 1.9),
        ("-ts_ssp_type rks2 -ts_ssp_num_stages 2", 1.9),
        ("-ts_ssp_type rks3", 2.9),
        ("-ts_ssp_type rks3 -ts_ssp_num_stages 16", 2.9),
        ("-ts_ssp_type rk104", 3.8),
    ] {
        let opts = format!("-ts_type ssp {opts}");
        let error = |dt: f64| {
            let mut u = run(&format!("{opts} -ts_time_step {dt}"));
            u.axpy(-1.0, &exact).unwrap();
            u.norm(oxpetsc_vec::NormType::Infinity).unwrap()
        };
        let rate = (error(0.04) / error(0.02)).log2();
        assert!(rate > min, "{opts}: rate {rate}");
        let quad = |dt: f64| {
            let g = integral_gradient(
                &format!("{opts} -ts_time_step {dt}"),
                &initial(&da),
                &PARAMS,
            );
            (g[1].0 - reference[1].0).abs()
        };
        let rate = (quad(0.04) / quad(0.02)).log2();
        assert!(rate > min, "{opts}: quadrature rate {rate}");
    }
}
