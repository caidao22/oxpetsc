//! Geometry, interpolation, and matrix patterns shared by the bindings of a space.

use crate::element::Tabulation;
use crate::space::Facet;
use crate::{FacetPoint, Integrands, QuadPoint, Space};
use oxpetsc_core::{LocalIndex, Result, Scalar, bail};
use oxpetsc_mat::{CsrMat, MatBuilder};

/// The most nodes of a tensor cell: a Q2 hexahedron.
pub(crate) const MAX_NODES: usize = 27;

/// The most nodes of a simplex: a P2 tetrahedron.
pub(crate) const SIMPLEX_NODES: usize = 10;

/// Evaluates `$body` with the const `$n` bounding the nodes of `$space`'s cells: `MAX_NODES` on
/// tensor cells, `SIMPLEX_NODES` on simplices. Points take their geometry from `$n` at compile
/// time, and their gradients fit the cell (27 rows made simplex residuals 1.5 times slower).
macro_rules! with_nodes {
    ($space:expr, $n:ident => $body:expr) => {
        if $space.geo_tab.is_some() {
            const $n: usize = $crate::cell::MAX_NODES;
            $body
        } else {
            const $n: usize = $crate::cell::SIMPLEX_NODES;
            $body
        }
    };
}
pub(crate) use with_nodes;

/// A quadrature point of a cell or facet: basis values, physical basis gradients, weight times
/// measure, position, and on a facet the outward unit normal.
/// `N` bounds the nodes.
pub(crate) struct Point<'t, const D: usize, const N: usize> {
    pub(crate) phi: &'t [f64],
    pub(crate) g: [[f64; D]; N],
    pub(crate) w: f64,
    pub(crate) x: [f64; D],
    pub(crate) n: [f64; 3],
}

/// The position in simplex `c` with barycentric coordinates `l`.
fn position<const D: usize>(s: &Space<'_>, c: usize, l: &[f64]) -> [f64; D] {
    let mesh = s.mesh();
    let v = mesh.cell(c);
    std::array::from_fn(|d| (0..=D).map(|i| l[i] * mesh.vertex(v[i] as usize)[d]).sum())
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
            *gnd = (0..D).map(|k| jit[d * D + k] * gref[n * D + k]).sum();
        }
    }
    g
}

/// The multilinear map of quadrilateral or hexahedron `c` at point `q` of the geometric
/// tabulation `geo`: the position, det J, and J^{-T} row by row.
#[inline(always)]
fn tensor_map<const D: usize>(
    s: &Space<'_>,
    geo: &Tabulation,
    c: usize,
    q: usize,
) -> ([f64; D], f64, [f64; 9]) {
    let mesh = s.mesh();
    let nv = geo.nodes;
    let (mut x, mut j) = ([0.0; D], [[0.0; D]; D]);
    for (i, &v) in mesh.cell(c).iter().enumerate() {
        let xv = mesh.vertex(v as usize);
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
        let det: f64 = (0..3).map(|k| j[0][k] * cof(0, k)).sum();
        for i in 0..3 {
            for k in 0..3 {
                jit[i * 3 + k] = cof(i, k) / det;
            }
        }
        det
    };
    (x, det, jit)
}

/// Point `q` of cell `c`.
#[inline(always)]
pub(crate) fn cell_point<'s, const D: usize, const N: usize>(
    s: &'s Space<'_>,
    c: usize,
    q: usize,
) -> Point<'s, D, N> {
    let (tab, quad, nn) = (&s.tab, s.quadrature(), s.tab.nodes);
    let gref = &tab.grads[q * nn * D..][..nn * D];
    if N == MAX_NODES {
        let geo = s
            .geo_tab
            .as_ref()
            .expect("a tensor cell's geometric tabulation");
        let (x, det, jit) = tensor_map::<D>(s, geo, c, q);
        return Point {
            phi: &tab.values[q * nn..][..nn],
            g: gradients(nn, &jit[..D * D], gref),
            w: quad.weights()[q] * det,
            x,
            n: [0.0; 3],
        };
    }
    let geometry = &s.geometry[c * s.cell_stride()..][..s.cell_stride()];
    Point {
        phi: &tab.values[q * nn..][..nn],
        g: gradients(nn, &geometry[1..], gref),
        w: quad.weights()[q] * geometry[0],
        x: position(s, c, quad.barycentric(q)),
        n: [0.0; 3],
    }
}

/// Point `q` of facet `f` of cell `c`.
#[inline(always)]
pub(crate) fn facet_point<'s, const D: usize, const N: usize>(
    s: &'s Space<'_>,
    c: usize,
    f: &Facet,
    q: usize,
) -> Point<'s, D, N> {
    let (tab, nn) = (&s.facet_tabs[f.skip], s.tab.nodes);
    let gref = &tab.grads[q * nn * D..][..nn * D];
    if N == MAX_NODES {
        // Nanson's formula: the outward normal is J^{-T} N for the reference normal N = ±e_a,
        // and the facet measure grows by det J |J^{-T} N|.
        let (x, det, jit) = tensor_map::<D>(s, &s.geo_facet_tabs[f.skip], c, q);
        let (axis, sign) = (f.skip / 2, if f.skip % 2 == 1 { 1.0 } else { -1.0 });
        let mut n = [0.0; 3];
        for (d, nd) in n.iter_mut().enumerate().take(D) {
            *nd = sign * jit[d * D + axis];
        }
        let len = n.iter().map(|v| v * v).sum::<f64>().sqrt();
        n.iter_mut().for_each(|v| *v /= len);
        return Point {
            phi: &tab.values[q * nn..][..nn],
            g: gradients(nn, &jit[..D * D], gref),
            w: s.facet_quad.weights()[q] * det * len,
            x,
            n,
        };
    }
    let lf = s.facet_quad.barycentric(q);
    let l: [f64; 4] = std::array::from_fn(|i| match i.cmp(&f.skip) {
        std::cmp::Ordering::Less => lf[i],
        std::cmp::Ordering::Equal => 0.0,
        std::cmp::Ordering::Greater => lf.get(i - 1).copied().unwrap_or(0.0),
    });
    let geometry = &s.geometry[c * s.cell_stride()..][..s.cell_stride()];
    Point {
        phi: &tab.values[q * nn..][..nn],
        g: gradients(nn, &geometry[1..], gref),
        w: s.facet_quad.weights()[q] * f.scale,
        x: position(s, c, &l),
        n: f.normal,
    }
}

/// The natural facets of cell `c`.
pub(crate) fn facets<'s>(s: &'s Space<'_>, c: usize) -> &'s [Facet] {
    &s.facets[s.facet_ptr[c]..s.facet_ptr[c + 1]]
}

/// The solution and its gradient at `p` from the cell values `ue`.
#[inline(always)]
pub(crate) fn interpolate<S: Scalar, const C: usize, const D: usize, const N: usize>(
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
pub(crate) fn values<S: Scalar, const C: usize, const D: usize, const N: usize>(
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
pub(crate) fn quad_point<S: Scalar, const C: usize, const D: usize, const N: usize>(
    p: &Point<'_, D, N>,
    (u, grad): ([S; C], [[S; D]; C]),
) -> QuadPoint<S, C, D> {
    QuadPoint {
        u,
        grad,
        x: p.x.map(S::from_f64),
    }
}

/// Adds the integrands `r` at `p` against the test functions to `re`.
#[inline(always)]
pub(crate) fn project<S: Scalar, const C: usize, const D: usize, const N: usize>(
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
pub(crate) fn facet_point_of<S: Scalar, const C: usize, const D: usize>(
    p: &QuadPoint<S, C, D>,
    n: &[f64; 3],
) -> FacetPoint<S, C, D> {
    FacetPoint {
        u: p.u,
        grad: p.grad,
        x: p.x,
        n: std::array::from_fn(|d| S::from_f64(n[d])),
    }
}

/// The matrix of the free values' coupling through cells, and the off-diagonal column of each
/// ghost value (or -1).
pub(crate) fn create_matrix<T: Scalar>(s: &Space<'_>) -> Result<(CsrMat<T>, Vec<LocalIndex>)> {
    let nc = s.components();
    let (start, owned) = (s.layout().start(), s.owned_free as i64);
    let global = |slot: i64| {
        if slot < owned {
            start + slot
        } else {
            s.ghosts()[(slot - owned) as usize]
        }
    };
    let mut b = MatBuilder::square(s.layout());
    let (mut rows, mut cols) = (Vec::new(), Vec::new());
    for c in 0..s.mesh().num_cells() {
        rows.clear();
        cols.clear();
        for &n in s.cell_nodes(c) {
            for &slot in &s.slots[n as usize * nc..(n as usize + 1) * nc] {
                if slot >= 0 {
                    cols.push(global(slot));
                    if slot < owned {
                        rows.push(global(slot));
                    }
                }
            }
        }
        for &i in &rows {
            for &j in &cols {
                b.insert(i, j, T::zero())?;
            }
        }
    }
    let matrix = b.assemble()?;
    let ghost_cols = s
        .ghosts()
        .iter()
        .map(|g| {
            matrix
                .garray()
                .binary_search(g)
                .map_or(-1, |k| k as LocalIndex)
        })
        .collect();
    Ok((matrix, ghost_cols))
}

/// The rows and columns of the values of cell `c`: owned rows, or -1; columns in the diagonal
/// block (>= 0), the off-diagonal block (`-2 - k`), or none (-1).
pub(crate) fn rows_cols(
    s: &Space<'_>,
    ghost_cols: &[LocalIndex],
    c: usize,
    rows: &mut [i64],
    cols: &mut [i64],
) {
    let nc = s.components();
    let owned = s.owned_free as i64;
    for (i, &node) in s.cell_nodes(c).iter().enumerate() {
        for k in 0..nc {
            let slot = s.slots[node as usize * nc + k];
            rows[i * nc + k] = if (0..owned).contains(&slot) { slot } else { -1 };
            cols[i * nc + k] = match slot {
                _ if slot < 0 => -1,
                _ if slot < owned => slot,
                _ => -2 - ghost_cols[(slot - owned) as usize] as i64,
            };
        }
    }
}

/// Calls `add(offd, k, a * n + b)` for each entry `(a, b)` of a cell matrix of order `n` that
/// the process owns, where `k` is its position in the values of the diagonal or off-diagonal
/// block of a matrix with the patterns `diag` and `offd` (row pointers and columns).
pub(crate) fn scatter(
    diag: (&[usize], &[LocalIndex]),
    offd: (&[usize], &[LocalIndex]),
    rows: &[i64],
    cols: &[i64],
    mut add: impl FnMut(bool, usize, usize),
) -> Result<()> {
    let n = cols.len();
    for (a, &row) in rows.iter().enumerate() {
        if row < 0 {
            continue;
        }
        let r = row as usize;
        for (b, &col) in cols.iter().enumerate() {
            let (rowptr, cols, col, off) = match col {
                -1 => continue,
                0.. => (diag.0, diag.1, col, false),
                _ => (offd.0, offd.1, -2 - col, true),
            };
            let row_cols = &cols[rowptr[r]..rowptr[r + 1]];
            let Ok(k) = row_cols.binary_search(&(col as LocalIndex)) else {
                bail!(Incompatible, "the matrix does not have the space's pattern")
            };
            add(off, rowptr[r] + k, a * n + b);
        }
    }
    Ok(())
}

/// A distance-2 coloring of the columns of the symmetric pattern of `m` for finite
/// differences: interior colors are shared, and colors of columns with off-process entries are
/// offset by them and differ by process.
pub(crate) fn coloring<T: Scalar>(m: &CsrMat<T>) -> Option<Vec<u32>> {
    let (diag, offd) = (m.diag_block(), m.offd_block());
    let (rowptr, cols) = (diag.rowptr(), diag.col_indices());
    let (orowptr, ocols) = (offd.rowptr(), offd.col_indices());
    let n = diag.ncols();
    // Columns with off-process entries in their (symmetric) rows are boundary columns. They
    // also share rows of other processes when their rows share an off-process column.
    let boundary: Vec<bool> = (0..n).map(|j| orowptr[j + 1] > orowptr[j]).collect();
    let mut by_ghost = vec![Vec::new(); offd.ncols()];
    for j in 0..n {
        for &o in &ocols[orowptr[j]..orowptr[j + 1]] {
            by_ghost[o as usize].push(j);
        }
    }
    // Greedy distance-2 coloring within each class.
    let mut colors = vec![u32::MAX; n];
    let mut seen: Vec<usize> = Vec::new();
    for j in 0..n {
        let mut mark = |k: usize| {
            let ck = colors[k];
            if ck != u32::MAX && boundary[k] == boundary[j] {
                if seen.len() <= ck as usize {
                    seen.resize(ck as usize + 1, usize::MAX);
                }
                seen[ck as usize] = j;
            }
        };
        for &i in &cols[rowptr[j]..rowptr[j + 1]] {
            for &k in &cols[rowptr[i as usize]..rowptr[i as usize + 1]] {
                mark(k as usize);
            }
        }
        for &o in &ocols[orowptr[j]..orowptr[j + 1]] {
            for &k in &by_ghost[o as usize] {
                mark(k);
            }
        }
        colors[j] = seen.iter().position(|&s| s != j).unwrap_or(seen.len()) as u32;
    }
    let comm = m.comm();
    let interior = (0..n)
        .filter(|&j| !boundary[j])
        .map(|j| colors[j] + 1)
        .max()
        .unwrap_or(0);
    let interior = comm
        .all_reduce(interior, oxpetsc_core::ReduceOp::Max)
        .ok()?;
    let (rank, size) = (comm.rank() as u32, comm.size() as u32);
    for j in (0..n).filter(|&j| boundary[j]) {
        colors[j] = interior + colors[j] * size + rank;
    }
    Some(colors)
}

/// The L2 norm of `u - exact` over the owned cells, where `value(slot)` gives the values with
/// the space's slots. Collective.
pub(crate) fn l2_error<const C: usize, const D: usize>(
    s: &Space<'_>,
    value: impl Fn(i64) -> f64,
    exact: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<f64> {
    let e = l2_field_errors::<C, D>(s, value, exact)?;
    Ok(e.iter().map(|e| e * e).sum::<f64>().sqrt())
}

/// The L2 norm of `u - exact` over each field.
pub(crate) fn l2_field_errors<const C: usize, const D: usize>(
    s: &Space<'_>,
    value: impl Fn(i64) -> f64,
    exact: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<f64>> {
    let quad = s.quadrature();
    let mut sum = [0.0; C];
    let mut ue = vec![0.0; s.nodes_per_cell() * C];
    with_nodes!(s, N => {
        for c in 0..s.mesh().num_owned_cells() {
            s.cell_values(c, &value, &mut ue);
            for q in 0..quad.len() {
                let p = cell_point::<D, N>(s, c, q);
                let want = exact(&p.x);
                for (k, want) in want.iter().enumerate().take(C) {
                    let mut uh = 0.0;
                    for (n, &phi) in p.phi.iter().enumerate() {
                        uh += phi * ue[n * C + k];
                    }
                    sum[k] += p.w * (uh - want) * (uh - want);
                }
            }
        }
    });
    let mut fields: Vec<f64> = s
        .fields()
        .iter()
        .map(|f| sum[f.components.clone()].iter().sum())
        .collect();
    s.layout()
        .comm()
        .all_reduce_in_place(&mut fields, oxpetsc_core::ReduceOp::Sum)?;
    Ok(fields.into_iter().map(f64::sqrt).collect())
}
