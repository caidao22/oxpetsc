//! Nonlinear driven cavity in 2-D, as PETSc's src/snes/tutorials/ex19.c.
//!
//! The velocity-vorticity formulation couples the velocity (u, v), the vorticity omega, and the
//! temperature T on the unit square:
//!
//!   - lap(u) - d(omega)/dy = 0
//!   - lap(v) + d(omega)/dx = 0
//!   - lap(omega) + div([u omega, v omega]) - Gr dT/dx = 0
//!   - lap(T) + Pr div([u T, v T]) = 0
//!
//! The lid moves with velocity -lidvelocity, and buoyancy drives the flow with the Grashof
//! number. Five-point finite differences with upwinding for convection give the residual. Newton's
//! method solves it with a Jacobian from finite differences with coloring, or with -jacobian ad
//! from automatic differentiation of the same residual code, or matrix-free with -jacobian
//! ad_product, where automatic differentiation gives exact Jacobian-vector products.
//!
//! Options: -lidvelocity, -prandtl, and -grashof set the parameters, -scalar (f64|f32) the scalar
//! type, -jacobian (fd|ad|ad_product) the Jacobian, the grid reads the -da_ options (default 4 by
//! 4, refine with -da_refine), and the solver reads the -snes_, -ksp_, and -pc_ options. For
//! example:
//!
//!   mpiexec -n 2 ex19 -da_refine 3 -snes_monitor -ksp_type fgmres

use oxpetsc::{
    AdJacobian, AdProduct, Comm, CsrMat, Da, DaBuilder, Env, FdColoring, GlobalIndex, Jacobian,
    Options, Patch, PointFunction, RealScalar, Result, Scalar, Snes, Stencil, Vector, cfmt,
};

const U: usize = 0;
const V: usize = 1;
const OMEGA: usize = 2;
const TEMP: usize = 3;

#[derive(Clone, Copy, PartialEq)]
enum ScalarType {
    F64,
    F32,
}

oxpetsc::option_choices!(ScalarType {
    "f64" => ScalarType::F64,
    "f32" => ScalarType::F32,
});

#[derive(Clone, Copy, PartialEq)]
enum JacobianType {
    Fd,
    Ad,
    AdProduct,
}

oxpetsc::option_choices!(JacobianType {
    "fd" => JacobianType::Fd,
    "ad" => JacobianType::Ad,
    "ad_product" => JacobianType::AdProduct,
});

struct Params {
    lid: f64,
    prandtl: f64,
    grashof: f64,
}

/// The residual at one point, for any scalar type. The difference formulas are scaled by the cell
/// area `hx * hy`, so the coefficients are of order one.
struct Cavity {
    m: [GlobalIndex; 2],
    lid: f64,
    heated: f64,
    half_grashof: f64,
    prandtl: f64,
    // 1 / hx, 1 / hy, hx, hy, hx / hy, and hy / hx.
    h: [f64; 6],
}

impl Cavity {
    fn new(p: &Params, da: &Da) -> Self {
        let (dhx, dhy) = ((da.mx() - 1) as f64, (da.my() - 1) as f64);
        let (hx, hy) = (1.0 / dhx, 1.0 / dhy);
        Cavity {
            m: [da.mx(), da.my()],
            lid: p.lid,
            heated: if p.grashof > 0.0 { 1.0 } else { 0.0 },
            half_grashof: 0.5 * p.grashof,
            prandtl: p.prandtl,
            h: [dhx, dhy, hx, hy, hx * dhy, hy * dhx],
        }
    }
}

impl PointFunction<4> for Cavity {
    fn eval<T: Scalar>(&self, x: &Patch<T, 4>) -> [T; 4] {
        let c = T::from_f64;
        let [dhx, dhy, hx, hy, hxdhy, hydhx] = self.h.map(c);
        let (i, j) = (x.i(), x.j());
        let [mx, my] = self.m;
        let q = x[(0, 0)];
        // The x edges come last in PETSc, so they win at the corners.
        if i == 0 {
            let e = x[(1, 0)];
            return [q[U], q[V], q[OMEGA] - (e[V] - q[V]) * dhx, q[TEMP]];
        }
        if i == mx - 1 {
            let w = x[(-1, 0)];
            let t = q[TEMP] - c(self.heated);
            return [q[U], q[V], q[OMEGA] - (q[V] - w[V]) * dhx, t];
        }
        if j == 0 {
            let n = x[(0, 1)];
            return [
                q[U],
                q[V],
                q[OMEGA] + (n[U] - q[U]) * dhy,
                q[TEMP] - n[TEMP],
            ];
        }
        if j == my - 1 {
            let s = x[(0, -1)];
            let u = q[U] - c(self.lid);
            return [u, q[V], q[OMEGA] + (q[U] - s[U]) * dhy, q[TEMP] - s[TEMP]];
        }

        let (two, half) = (c(2.0), c(0.5));
        let (w, e, s, n) = (x[(-1, 0)], x[(1, 0)], x[(0, -1)], x[(0, 1)]);
        // Convective coefficients for upwinding.
        let vx = q[U];
        let avx = T::from_real(vx.abs());
        let (vxp, vxm) = (half * (vx + avx), half * (vx - avx));
        let vy = q[V];
        let avy = T::from_real(vy.abs());
        let (vyp, vym) = (half * (vy + avy), half * (vy - avy));
        let lap = |k: usize| {
            let u = q[k];
            (two * u - w[k] - e[k]) * hydhx + (two * u - s[k] - n[k]) * hxdhy
        };
        let fu = lap(U) - half * (n[OMEGA] - s[OMEGA]) * hx;
        let fv = lap(V) + half * (e[OMEGA] - w[OMEGA]) * hy;
        let u = q[OMEGA];
        let fomega = lap(OMEGA)
            + (vxp * (u - w[OMEGA]) + vxm * (e[OMEGA] - u)) * hy
            + (vyp * (u - s[OMEGA]) + vym * (n[OMEGA] - u)) * hx
            - c(self.half_grashof) * (e[TEMP] - w[TEMP]) * hy;
        let u = q[TEMP];
        let ftemp = lap(TEMP)
            + c(self.prandtl)
                * ((vxp * (u - w[TEMP]) + vxm * (e[TEMP] - u)) * hy
                    + (vyp * (u - s[TEMP]) + vym * (n[TEMP] - u)) * hx);
        [fu, fv, fomega, ftemp]
    }

    fn flops(&self) -> f64 {
        84.0
    }
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let options = env.options();
    options.section("ex19");
    match options.read("scalar", ScalarType::F64, "scalar type")? {
        ScalarType::F64 => run::<f64>(env.world(), options)?,
        ScalarType::F32 => run::<f32>(env.world(), options)?,
    }
    env.finalize()
}

fn run<T: RealScalar>(comm: &Comm, options: &Options) -> Result<()> {
    let da = DaBuilder::new_2d(comm, 4, 4)
        .dof(4)
        .stencil(Stencil::Star)
        .stencil_width(1)
        .set_from_options(options)?
        .build()?;
    let params = Params {
        lid: options
            .read_optional("lidvelocity", "1/(mx my)", "lid velocity")?
            .unwrap_or(1.0 / (da.mx() * da.my()) as f64),
        prandtl: options.read("prandtl", 1.0, "Prandtl number")?,
        grashof: options.read("grashof", 1.0, "Grashof number")?,
    };
    options.read(
        "contours",
        false,
        "draw contour plots (not supported, ignored)",
    )?;
    let jacobian = options.read(
        "jacobian",
        JacobianType::Fd,
        "Jacobian: finite differences, AD, or matrix-free AD products",
    )?;

    let mut snes = Snes::<T>::new(comm);
    snes.set_from_options(options)?;
    if comm.rank() == 0 {
        println!(
            "lid velocity = {}, prandtl # = {}, grashof # = {}",
            cfmt::fmt_g_point(params.lid),
            cfmt::fmt_g_point(params.prandtl),
            cfmt::fmt_g_point(params.grashof)
        );
    }

    let mut x = da.global_vector();
    initial_guess(&params, &da, &mut x)?;
    let cavity = Cavity::new(&params, &da);
    let mut local = da.local_vec();
    let residual = |x: &Vector<T>, f: &mut Vector<T>| da.eval_points(&cavity, x, f, &mut local);
    let info = match jacobian {
        JacobianType::Fd => {
            let mut fd = FdColoring::new(da.create_matrix()?, &da.coloring())?;
            snes.solve(residual, Jacobian::Coloring(&mut fd), &mut x)?
        }
        JacobianType::Ad => {
            let mut ad = AdJacobian::new(&da);
            let mut j = da.create_matrix()?;
            let mut compute = |x: &Vector<T>, j: &mut CsrMat<T>| ad.compute(&cavity, x, j);
            snes.solve(residual, Jacobian::Matrix(&mut j, &mut compute), &mut x)?
        }
        JacobianType::AdProduct => {
            let mut ad = AdProduct::new(&da);
            let mut product =
                |x: &Vector<T>, a: &Vector<T>, y: &mut Vector<T>| ad.apply(&cavity, x, a, y);
            snes.solve(residual, Jacobian::Product(&mut product), &mut x)?
        }
    };
    if comm.rank() == 0 {
        println!("Number of SNES iterations = {}", info.iterations);
    }
    Ok(())
}

/// Motionless fluid and the equilibrium temperature.
fn initial_guess<T: Scalar>(p: &Params, da: &Da, x: &mut Vector<T>) -> Result<()> {
    let dx = 1.0 / (da.mx() - 1) as f64;
    let heated = if p.grashof > 0.0 { 1.0 } else { 0.0 };
    let r = da.owned();
    // A host view works in any memory space, with a copy where the vector is not on the host.
    let mut host = x.host_view_mut();
    let mut x = da.owned_view::<T, 4>(&mut host)?;
    for j in r.ys..r.ye {
        for i in r.xs..r.xe {
            x[(i, j)] = [
                T::zero(),
                T::zero(),
                T::zero(),
                T::from_f64(heated * i as f64 * dx),
            ];
        }
    }
    Ok(())
}
