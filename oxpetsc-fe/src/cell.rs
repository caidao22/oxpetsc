//! Geometry, interpolation, and matrix patterns shared by the bindings of a space.

use crate::Space;
use crate::space::Facet;
use oxpetsc_core::{LocalIndex, Result, Scalar, bail};
use oxpetsc_mat::CsrMat;

use oxpetsc_kernel::fe::cell as core;
pub(crate) use oxpetsc_kernel::fe::cell::{
    Point, facet_point_of, interpolate, project, quad_point, values,
};

/// Evaluates `$body` with the const `$n` bounding the nodes of `$space`'s cells: `MAX_NODES` on
/// tensor cells, `SIMPLEX_NODES` on simplices. Points take their geometry from `$n` at compile
/// time, and their gradients fit the cell (27 rows made simplex residuals 1.5 times slower).
macro_rules! with_nodes {
    ($space:expr, $n:ident => $body:expr) => {
        if $space.geo_tab.is_some() {
            const $n: usize = oxpetsc_kernel::fe::cell::MAX_NODES;
            $body
        } else {
            const $n: usize = oxpetsc_kernel::fe::cell::SIMPLEX_NODES;
            $body
        }
    };
}
pub(crate) use with_nodes;

/// Point `q` of cell `c`.
#[inline(always)]
pub(crate) fn cell_point<'s, const D: usize, const N: usize>(
    s: &'s Space<'_>,
    c: usize,
    q: usize,
) -> Point<'s, D, N> {
    core::cell_point(&s.tables(), c, q)
}

/// Point `q` of facet `f` of cell `c`.
#[inline(always)]
pub(crate) fn facet_point<'s, const D: usize, const N: usize>(
    s: &'s Space<'_>,
    c: usize,
    f: &Facet,
    q: usize,
) -> Point<'s, D, N> {
    core::facet_point(&s.tables(), c, f, q)
}

/// The natural facets of cell `c`.
pub(crate) fn facets<'s>(s: &'s Space<'_>, c: usize) -> &'s [Facet] {
    core::facets(&s.tables(), c)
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
    // The cells of each node, and the node of each owned value.
    let (nnodes, ncells) = (s.num_nodes(), s.mesh().num_cells());
    let mut ptr = vec![0usize; nnodes + 1];
    for c in 0..ncells {
        for &n in s.cell_nodes(c) {
            ptr[n as usize + 1] += 1;
        }
    }
    for i in 0..nnodes {
        ptr[i + 1] += ptr[i];
    }
    let mut next = ptr.clone();
    let mut node_cells = vec![0u32; ptr[nnodes]];
    for c in 0..ncells {
        for &n in s.cell_nodes(c) {
            node_cells[next[n as usize]] = c as u32;
            next[n as usize] += 1;
        }
    }
    let mut node_of = vec![0u32; owned as usize];
    for (i, &slot) in s.slots.iter().enumerate() {
        if (0..owned).contains(&slot) {
            node_of[slot as usize] = (i / nc) as u32;
        }
    }
    // Each owned row: the free values of the nodes that share a cell with its node, sorted.
    // A fresh stamp per row computed, since one node's rows need not be adjacent.
    let (mut seen, mut stamp) = (vec![0usize; nnodes], 0);
    let (mut rowptr, mut columns) = (vec![0usize], Vec::new());
    let (mut last, mut row) = (u32::MAX, Vec::new());
    for &node in &node_of {
        if node != last {
            last = node;
            stamp += 1;
            row.clear();
            for &c in &node_cells[ptr[node as usize]..ptr[node as usize + 1]] {
                for &n in s.cell_nodes(c as usize) {
                    if seen[n as usize] != stamp {
                        seen[n as usize] = stamp;
                        let free = &s.slots[n as usize * nc..][..nc];
                        row.extend(free.iter().filter(|&&v| v >= 0).map(|&v| global(v)));
                    }
                }
            }
            row.sort_unstable();
        }
        columns.extend_from_slice(&row);
        rowptr.push(columns.len());
    }
    let values = vec![T::zero(); columns.len()];
    let matrix = CsrMat::from_rows(s.layout(), s.layout(), rowptr, columns, values)?;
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
