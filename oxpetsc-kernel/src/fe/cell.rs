//! The per-cell core of finite element assembly, which the host and the GPU share (decision 34):
//! geometry, interpolation, projection, and the cell residual and matrix of a model.

use super::{FacetPoint, FeModel, Integrands, QuadPoint};
use crate::{Dual, LocalIndex, RealScalar, Scalar};

/// The most nodes of a tensor cell: a Q2 hexahedron.
pub const MAX_NODES: usize = 27;

/// The most nodes of a simplex: a P2 tetrahedron.
pub const SIMPLEX_NODES: usize = 10;

/// A facet of a natural group: the local facet it is of its cell, the group, and on simplices
/// its measure times the reference factor and its outward unit normal.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Facet {
    pub skip: u32,
    pub group: u32,
    pub scale: f64,
    pub normal: [f64; 3],
}

/// Basis values `values[q * nodes + n]` and reference gradients `grads[(q * nodes + n) * D + d]`.
#[derive(Clone, Copy, Debug)]
pub struct Tab<'t> {
    pub values: &'t [f64],
    pub grads: &'t [f64],
}

/// The tables of a space that the cell loops read.
#[derive(Clone, Copy, Debug)]
pub struct Tables<'t> {
    /// Basis nodes per cell.
    pub nodes: usize,
    /// The vertices of each cell, `verts` per cell, and their coordinates.
    pub verts: usize,
    pub cells: &'t [LocalIndex],
    pub coords: &'t [f64],
    /// The cell rule: weights, and on simplices D + 1 barycentric coordinates per point.
    pub weights: &'t [f64],
    pub bary: &'t [f64],
    pub tab: Tab<'t>,
    /// Simplices: det J and J^{-T} row by row, `1 + D^2` per cell.
    pub geometry: &'t [f64],
    /// Tensor cells: the multilinear map at the cell points, `verts` nodes.
    pub geo: Option<Tab<'t>>,
    /// The facet rule, and the basis and multilinear map at its points on each local facet,
    /// facet after facet.
    pub facet_weights: &'t [f64],
    pub facet_bary: &'t [f64],
    pub facet_tab: Tab<'t>,
    pub geo_facet_tab: Tab<'t>,
    /// The natural facets of cell `c`: `facets[facet_ptr[c]..facet_ptr[c + 1]]`.
    pub facet_ptr: &'t [u32],
    pub facets: &'t [Facet],
}

/// A quadrature point of a cell or facet: basis values, physical basis gradients, weight times
/// measure, position, and on a facet the outward unit normal. `N` bounds the nodes.
pub struct Point<'t, const D: usize, const N: usize> {
    pub phi: &'t [f64],
    pub g: [[f64; D]; N],
    pub w: f64,
    pub x: [f64; D],
    pub n: [f64; 3],
}

/// The position in simplex `c` with barycentric coordinates `l`.
#[inline(always)]
fn position<const D: usize>(t: &Tables<'_>, c: usize, l: &[f64]) -> [f64; D] {
    let v = &t.cells[c * t.verts..][..t.verts];
    core::array::from_fn(|d| {
        let mut x = 0.0;
        for i in 0..=D {
            x += l[i] * t.coords[v[i] as usize * D + d];
        }
        x
    })
}

/// The physical gradients of basis functions with reference gradients `gref`, for the inverse
/// transposed Jacobian `jit` (row by row).
#[inline(always)]
fn gradients<const D: usize, const N: usize>(
    nodes: usize,
    jit: &[f64],
    gref: &[f64],
) -> [[f64; D]; N] {
    debug_assert!(nodes <= N);
    let mut g = [[0.0; D]; N];
    for (n, gn) in g.iter_mut().enumerate().take(nodes) {
        for (d, gnd) in gn.iter_mut().enumerate() {
            let mut s = 0.0;
            for k in 0..D {
                s += jit[d * D + k] * gref[n * D + k];
            }
            *gnd = s;
        }
    }
    g
}

/// The multilinear map of quadrilateral or hexahedron `c` at point `q` of the geometric
/// tabulation `geo`: the position, det J, and J^{-T} row by row.
#[inline(always)]
fn tensor_map<const D: usize>(
    t: &Tables<'_>,
    geo: &Tab<'_>,
    c: usize,
    q: usize,
) -> ([f64; D], f64, [f64; 9]) {
    let nv = t.verts;
    let (mut x, mut j) = ([0.0; D], [[0.0; D]; D]);
    for (i, &v) in t.cells[c * nv..][..nv].iter().enumerate() {
        let xv = &t.coords[v as usize * D..][..D];
        let phi = geo.values[q * nv + i];
        let gref = &geo.grads[(q * nv + i) * D..][..D];
        for d in 0..D {
            x[d] += phi * xv[d];
            for k in 0..D {
                j[d][k] += xv[d] * gref[k];
            }
        }
    }
    let mut jit = [0.0; 9];
    let det = if D == 2 {
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        jit[..4].copy_from_slice(&[j[1][1] / det, -j[1][0] / det, -j[0][1] / det, j[0][0] / det]);
        det
    } else {
        let cof = |i: usize, k: usize| {
            let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
            let (c0, c1) = ((k + 1) % 3, (k + 2) % 3);
            j[r0][c0] * j[r1][c1] - j[r0][c1] * j[r1][c0]
        };
        let det = j[0][0] * cof(0, 0) + j[0][1] * cof(0, 1) + j[0][2] * cof(0, 2);
        for i in 0..3 {
            for k in 0..3 {
                jit[i * 3 + k] = cof(i, k) / det;
            }
        }
        det
    };
    (x, det, jit)
}

/// A quadrature point with reference gradients: basis values, reference gradients
/// `gref[n * D + d]`, J^{-T} row by row, weight times measure, position, and on a facet the
/// outward unit normal.
pub struct RefPoint<'t, const D: usize> {
    pub phi: &'t [f64],
    pub gref: &'t [f64],
    pub jit: [f64; 9],
    pub w: f64,
    pub x: [f64; D],
    pub n: [f64; 3],
}

impl<'t, const D: usize> RefPoint<'t, D> {
    /// The point with physical basis gradients.
    #[inline(always)]
    fn physical<const N: usize>(self) -> Point<'t, D, N> {
        Point {
            phi: self.phi,
            g: gradients(self.phi.len(), &self.jit[..D * D], self.gref),
            w: self.w,
            x: self.x,
            n: self.n,
        }
    }
}

/// Point `q` of cell `c`, with reference gradients.
#[inline(always)]
pub fn cell_ref_point<'t, const D: usize, const N: usize>(
    t: &Tables<'t>,
    c: usize,
    q: usize,
) -> RefPoint<'t, D> {
    let nn = t.nodes;
    let phi = &t.tab.values[q * nn..][..nn];
    let gref = &t.tab.grads[q * nn * D..][..nn * D];
    if N == MAX_NODES {
        let geo = t
            .geo
            .as_ref()
            .expect("a tensor cell's geometric tabulation");
        let (x, det, jit) = tensor_map::<D>(t, geo, c, q);
        return RefPoint {
            phi,
            gref,
            jit,
            w: t.weights[q] * det,
            x,
            n: [0.0; 3],
        };
    }
    let stride = 1 + D * D;
    let geometry = &t.geometry[c * stride..][..stride];
    let mut jit = [0.0; 9];
    jit[..D * D].copy_from_slice(&geometry[1..]);
    RefPoint {
        phi,
        gref,
        jit,
        w: t.weights[q] * geometry[0],
        x: position(t, c, &t.bary[q * (D + 1)..][..D + 1]),
        n: [0.0; 3],
    }
}

/// Point `q` of facet `f` of cell `c`, with reference gradients.
#[inline(always)]
pub fn facet_ref_point<'t, const D: usize, const N: usize>(
    t: &Tables<'t>,
    c: usize,
    f: &Facet,
    q: usize,
) -> RefPoint<'t, D> {
    let (nn, nq, skip) = (t.nodes, t.facet_weights.len(), f.skip as usize);
    let at = skip * nq + q;
    let phi = &t.facet_tab.values[at * nn..][..nn];
    let gref = &t.facet_tab.grads[at * nn * D..][..nn * D];
    if N == MAX_NODES {
        // Nanson's formula: the outward normal is J^{-T} N for the reference normal N = ±e_a,
        // and the facet measure grows by det J |J^{-T} N|.
        let (x, det, jit) = tensor_map::<D>(t, &t.geo_facet_tab, c, at);
        let (axis, sign) = (skip / 2, if skip % 2 == 1 { 1.0 } else { -1.0 });
        let mut n = [0.0; 3];
        for (d, nd) in n.iter_mut().enumerate().take(D) {
            *nd = sign * jit[d * D + axis];
        }
        let len = Scalar::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        n.iter_mut().for_each(|v| *v /= len);
        return RefPoint {
            phi,
            gref,
            jit,
            w: t.facet_weights[q] * det * len,
            x,
            n,
        };
    }
    let lf = &t.facet_bary[q * D..][..D];
    let l: [f64; 4] = core::array::from_fn(|i| match i.cmp(&skip) {
        core::cmp::Ordering::Less => lf[i],
        core::cmp::Ordering::Equal => 0.0,
        core::cmp::Ordering::Greater => lf.get(i - 1).copied().unwrap_or(0.0),
    });
    let stride = 1 + D * D;
    let geometry = &t.geometry[c * stride..][..stride];
    let mut jit = [0.0; 9];
    jit[..D * D].copy_from_slice(&geometry[1..]);
    RefPoint {
        phi,
        gref,
        jit,
        w: t.facet_weights[q] * f.scale,
        x: position(t, c, &l),
        n: f.normal,
    }
}

/// Point `q` of cell `c`.
#[inline(always)]
pub fn cell_point<'t, const D: usize, const N: usize>(
    t: &Tables<'t>,
    c: usize,
    q: usize,
) -> Point<'t, D, N> {
    cell_ref_point::<D, N>(t, c, q).physical()
}

/// Point `q` of facet `f` of cell `c`.
#[inline(always)]
pub fn facet_point<'t, const D: usize, const N: usize>(
    t: &Tables<'t>,
    c: usize,
    f: &Facet,
    q: usize,
) -> Point<'t, D, N> {
    facet_ref_point::<D, N>(t, c, f, q).physical()
}

/// The natural facets of cell `c`.
#[inline(always)]
pub fn facets<'t>(t: &Tables<'t>, c: usize) -> &'t [Facet] {
    &t.facets[t.facet_ptr[c] as usize..t.facet_ptr[c + 1] as usize]
}

/// The solution and its gradient at `p` from the cell values `ue`.
#[inline(always)]
pub fn interpolate<S: Scalar, const C: usize, const D: usize, const N: usize>(
    p: &Point<'_, D, N>,
    ue: &[S],
) -> ([S; C], [[S; D]; C]) {
    let (mut u, mut grad) = ([S::zero(); C], [[S::zero(); D]; C]);
    for (n, &phi) in p.phi.iter().enumerate() {
        for k in 0..C {
            let v = ue[n * C + k];
            u[k] += S::from_f64(phi) * v;
            for (gk, &gd) in grad[k].iter_mut().zip(&p.g[n]) {
                *gk += S::from_f64(gd) * v;
            }
        }
    }
    (u, grad)
}

/// The values `ve` at `p`.
#[inline(always)]
pub fn values<S: Scalar, const C: usize, const D: usize, const N: usize>(
    p: &Point<'_, D, N>,
    ve: &[S],
) -> [S; C] {
    let mut v = [S::zero(); C];
    for (n, &phi) in p.phi.iter().enumerate() {
        for (k, vk) in v.iter_mut().enumerate() {
            *vk += S::from_f64(phi) * ve[n * C + k];
        }
    }
    v
}

/// The quadrature point of `p` with the solution `u` and its gradient.
#[inline(always)]
pub fn quad_point<S: Scalar, const C: usize, const D: usize, const N: usize>(
    p: &Point<'_, D, N>,
    (u, grad): ([S; C], [[S; D]; C]),
) -> QuadPoint<S, C, D> {
    QuadPoint::new(u, grad, p.x.map(S::from_f64))
}

/// Adds the integrands `r` at `p` against the test functions to `re`.
#[inline(always)]
pub fn project<S: Scalar, const C: usize, const D: usize, const N: usize>(
    p: &Point<'_, D, N>,
    r: &Integrands<S, C, D>,
    re: &mut [S],
) {
    for (n, &phi) in p.phi.iter().enumerate() {
        for k in 0..C {
            let mut t = S::from_f64(p.w * phi) * r.f0[k];
            for (&gd, &f) in p.g[n].iter().zip(&r.f1[k]) {
                t += S::from_f64(p.w * gd) * f;
            }
            re[n * C + k] += t;
        }
    }
}

/// The facet point with normal `n` at the quadrature point `p`.
#[inline(always)]
pub fn facet_point_of<S: Scalar, const C: usize, const D: usize>(
    p: &QuadPoint<S, C, D>,
    n: &[f64; 3],
) -> FacetPoint<S, C, D> {
    FacetPoint::new(
        p.u,
        p.grad,
        p.x,
        core::array::from_fn(|d| S::from_f64(n[d])),
    )
}

/// Adds the integrands `eval` gives at `p` against the test functions to `re`.
#[inline(always)]
fn residual_at<S: Scalar, const C: usize, const D: usize, const N: usize>(
    p: &Point<'_, D, N>,
    ue: &[S],
    re: &mut [S],
    eval: impl FnOnce(&QuadPoint<S, C, D>, &mut Integrands<S, C, D>),
) {
    let qp = quad_point(p, interpolate(p, ue));
    let mut r = Integrands::new();
    eval(&qp, &mut r);
    project(p, &r, re);
}

/// Adds the residual of `model` on cell `c` and its natural facets, with values `ue` (node by
/// node), to `re`; `group` names the natural groups.
#[inline(always)]
pub fn cell_residual<'n, S, M, const C: usize, const D: usize, const N: usize>(
    t: &Tables<'_>,
    model: &M,
    group: impl Fn(u32) -> &'n str,
    c: usize,
    ue: &[S],
    re: &mut [S],
) where
    S: Scalar,
    M: FeModel<C, D>,
{
    for q in 0..t.weights.len() {
        let p = cell_point::<D, N>(t, c, q);
        residual_at(&p, ue, re, |qp, r| model.eval(qp, r));
    }
    for f in facets(t, c) {
        let name = group(f.group);
        for q in 0..t.facet_weights.len() {
            let p = facet_point::<D, N>(t, c, f, q);
            residual_at(&p, ue, re, |qp, r| {
                model.boundary(name, &facet_point_of(qp, &p.n), r)
            });
        }
    }
}

/// Adds the rows of the nodes `rows` of the cell matrix of the integrands `eval` gives at `p`, at
/// values `ue`, to `ke` (row by row, from the first of `rows`), with derivatives in `L` dual lanes.
#[inline(always)]
pub fn jacobian_at<
    T: RealScalar,
    const C: usize,
    const D: usize,
    const L: usize,
    const N: usize,
>(
    p: &Point<'_, D, N>,
    ue: &[T],
    rows: core::ops::Range<usize>,
    ke: &mut [T],
    eval: impl FnOnce(&QuadPoint<Dual<T, L>, C, D>, &mut Integrands<Dual<T, L>, C, D>),
) {
    let (u, grad) = interpolate::<T, C, D, N>(p, ue);
    // Inputs: u[k] in lane k, grad[k][d] in lane C + k D + d.
    let qp = QuadPoint::new(
        core::array::from_fn(|k| Dual::<T, L>::variable(u[k], k)),
        core::array::from_fn(|k| {
            core::array::from_fn(|d| Dual::variable(grad[k][d], C + k * D + d))
        }),
        p.x.map(|x| Dual::constant(T::from_f64(x))),
    );
    let mut r = Integrands::new();
    eval(&qp, &mut r);
    let (phi, g, w) = (p.phi, &p.g, T::from_f64(p.w));
    let nn = phi.len();
    let ncols = nn * C;
    for n in 0..nn {
        for b in 0..C {
            // The trial function (n, b) in the inputs: phi_n in lane b, its gradient in the
            // lanes of grad[b].
            let trial = |dv: &[T; L]| {
                let mut t = dv[b] * T::from_f64(phi[n]);
                for e in 0..D {
                    t += dv[C + b * D + e] * T::from_f64(g[n][e]);
                }
                t
            };
            for a in 0..C {
                let a0 = trial(r.f0[a].derivatives()) * w;
                let a1: [T; D] = core::array::from_fn(|d| trial(r.f1[a][d].derivatives()) * w);
                for m in rows.clone() {
                    let mut v = a0 * T::from_f64(phi[m]);
                    for d in 0..D {
                        v += a1[d] * T::from_f64(g[m][d]);
                    }
                    ke[((m - rows.start) * C + a) * ncols + n * C + b] += v;
                }
            }
        }
    }
}

/// Adds the rows of the nodes `rows` of the matrix of `model` on cell `c` and its natural facets at
/// values `ue` to `ke`, from [`FeModel::eval_preconditioner`] if `pre`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn cell_jacobian<'n, T, M, const C: usize, const D: usize, const L: usize, const N: usize>(
    t: &Tables<'_>,
    model: &M,
    group: impl Fn(u32) -> &'n str,
    c: usize,
    ue: &[T],
    rows: core::ops::Range<usize>,
    ke: &mut [T],
    pre: bool,
) where
    T: RealScalar,
    M: FeModel<C, D>,
{
    for q in 0..t.weights.len() {
        let p = cell_point::<D, N>(t, c, q);
        if pre {
            jacobian_at::<T, C, D, L, N>(&p, ue, rows.clone(), ke, |qp, r| {
                model.eval_preconditioner(qp, r);
            });
        } else {
            jacobian_at::<T, C, D, L, N>(&p, ue, rows.clone(), ke, |qp, r| model.eval(qp, r));
        }
    }
    for f in facets(t, c) {
        let name = group(f.group);
        for q in 0..t.facet_weights.len() {
            let p = facet_point::<D, N>(t, c, f, q);
            jacobian_at::<T, C, D, L, N>(&p, ue, rows.clone(), ke, |qp, r| {
                model.boundary(name, &facet_point_of(qp, &p.n), r)
            });
        }
    }
}
