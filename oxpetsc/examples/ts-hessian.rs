//! Second-order adjoints: a Hessian-vector product of the van der Pol oscillator, checked
//! against central differences of the gradient.
//!
//! The cost is `y(T)`. One recorded forward run gives the gradient with respect to the initial
//! state `(y0, z0)` and the stiffness `mu` (the adjoint), and the product of the Hessian with a
//! direction `(dy0, dz0, dmu)` (forward over reverse). The product costs about as much as one
//! adjoint and one tangent, where finite differences need two more forward and adjoint runs for
//! each direction. The example prints both.
//!
//! Options: -mu (default 1), -dy0, -dz0, -dmu (the direction), -eps (the difference step), and
//! the -ts_, -snes_, -ksp_, and -pc_ options. For example:
//!
//!   ts-hessian -ts_type cn -ts_time_step 0.01 -ts_max_time 2

use oxpetsc::{
    Comm, Env, GridOde, HessianProduct, Model, Params, Patch, Result, Scalar, Terms, Ts, TsType,
};

/// The van der Pol oscillator with `mu` as parameter 0.
struct VanDerPol;

impl Model<2> for VanDerPol {
    fn eval<S: Scalar>(&self, _t: f64, u: &Patch<S, 2>, p: &Params<S>, eq: &mut Terms<S, 2>) {
        let [y, z] = *u.center();
        eq.nonstiff = [z, S::zero()];
        eq.stiff = [S::zero(), p.global(0) * ((S::one() - y * y) * z - y)];
    }
}

/// The gradient of `y(T)` with respect to `(y0, z0, mu)`, and its product with `dir` when given.
fn gradient(
    comm: &Comm,
    ts: &mut Ts<f64>,
    y0: [f64; 2],
    mu: f64,
    dir: Option<[f64; 3]>,
) -> Result<([f64; 3], Option<[f64; 3]>)> {
    let da = Ts::<f64>::system_grid(comm, 2)?;
    let mut u = da.global_vector::<f64>();
    u.as_mut_slice().copy_from_slice(&y0);
    let params = [mu];
    let mut ode = GridOde::new(&da, &VanDerPol, &params)?;
    let mut rec = ts.solve_recorded(&mut ode, &mut u)?;

    let mut lambda = [da.global_vector::<f64>()];
    lambda[0].as_mut_slice().copy_from_slice(&[1.0, 0.0]);
    let mut dmu = vec![vec![0.0]];
    let Some(d) = dir else {
        rec.adjoint(&mut lambda, &mut dmu)?;
        let l = lambda[0].as_slice();
        return Ok(([l[0], l[1], dmu[0][0]], None));
    };
    let mut du0 = da.global_vector::<f64>();
    du0.as_mut_slice().copy_from_slice(&d[..2]);
    let mut hu = [da.global_vector::<f64>()];
    let mut hp = vec![vec![0.0]];
    let hv = HessianProduct {
        du0: &du0,
        dp: &d[2..],
        hu: &mut hu,
        hp: &mut hp,
    };
    rec.hessian_product(&mut lambda, &mut dmu, hv)?;
    let (l, h) = (lambda[0].as_slice(), hu[0].as_slice());
    Ok(([l[0], l[1], dmu[0][0]], Some([h[0], h[1], hp[0][0]])))
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    options.section("ts-hessian");
    let mu = options.read("mu", 1.0, "stiffness parameter")?;
    let eps = options.read("eps", 1e-5, "step of the central differences")?;
    let dir = [
        options.read("dy0", 1.0, "direction in y0")?,
        options.read("dz0", 0.5, "direction in z0")?,
        options.read("dmu", 0.3, "direction in mu")?,
    ];

    let comm = env.world();
    let mut ts = Ts::<f64>::new(comm);
    ts.set_type(TsType::Cn);
    ts.set_max_time(2.0).set_time_step(0.01);
    ts.set_from_options(options)?;

    let y0 = [2.0, -2.0 / 3.0];
    let (g, hv) = gradient(comm, &mut ts, y0, mu, Some(dir))?;
    let hv = hv.expect("a direction was given");
    let mut at = |s: f64| {
        let x = [y0[0] + s * dir[0], y0[1] + s * dir[1]];
        gradient(comm, &mut ts, x, mu + s * dir[2], None).map(|r| r.0)
    };
    let (gp, gm) = (at(eps)?, at(-eps)?);

    println!(
        "gradient of y(T) wrt (y0, z0, mu): {:.8} {:.8} {:.8}",
        g[0], g[1], g[2]
    );
    println!(
        "{:>12} {:>16} {:>16}",
        "component", "Hessian product", "finite difference"
    );
    for (k, name) in ["y0", "z0", "mu"].iter().enumerate() {
        let fd = (gp[k] - gm[k]) / (2.0 * eps);
        println!("{name:>12} {:>16.8} {fd:>16.8}", hv[k]);
    }
    env.finalize()
}
