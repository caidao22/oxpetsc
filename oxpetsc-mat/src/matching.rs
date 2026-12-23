//! Row permutations that put large entries on the diagonal: MC64's maximum product matching
//! (Duff and Koster), by shortest augmenting paths, with its scalings.

use crate::Csr;
use oxpetsc_core::{LocalIndex, RealScalar, Scalar};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// A row permutation `P` and scalings `Dr`, `Dc` of a square matrix `A` such that
/// `B = Dr P A Dc` has diagonal entries of magnitude 1 and no entry larger: the product of the
/// diagonal's magnitudes is the largest any row permutation gives.
///
/// Preconditioners that cannot exchange rows (ILU, Jacobi, LU with static pivots) work on `B`
/// and apply `A^-1 = Dc B^-1 Dr P`.
#[derive(Clone, Debug, PartialEq)]
pub struct Matching {
    // Row j of B is row rows[j] of A.
    rows: Vec<usize>,
    // By rows of B, and by columns.
    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
}

const NONE: usize = usize::MAX;

/// The magnitude of a value as `f64`.
fn mag<T: Scalar>(v: T) -> f64 {
    v.abs().to_f64()
}

/// Whether some row of the square matrix `a` has a diagonal entry missing or smaller than
/// `ratio` times the largest magnitude in the row: a matrix that a matching may help.
pub fn weak_diagonal<T: Scalar>(a: &Csr<T>, ratio: f64) -> bool {
    (0..a.nrows()).any(|i| {
        let (cols, vals) = a.row(i);
        let max = vals.iter().map(|&v| mag(v)).fold(0.0, f64::max);
        let diag = cols
            .binary_search(&(i as LocalIndex))
            .map_or(0.0, |p| mag(vals[p]));
        !(diag > 0.0 && diag >= ratio * max)
    })
}

/// Reduced costs below this count as zero: costs are logarithms of magnitudes, of order 1 to
/// 100, and the dual updates round.
const TIGHT: f64 = 1e-12;

/// Assignment state: duals, matching, and the costs of the entries.
struct Assign<'a> {
    rowptr: &'a [usize],
    cols: &'a [LocalIndex],
    cost: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    row_of: Vec<usize>,
    edge_of: Vec<usize>,
}

impl Assign<'_> {
    fn reduced(&self, i: usize, e: usize) -> f64 {
        self.cost[e] - self.u[i] - self.v[self.cols[e] as usize]
    }

    fn tight(&self, i: usize, e: usize) -> bool {
        self.reduced(i, e) <= TIGHT
    }

    fn assign(&mut self, i: usize, e: usize) {
        self.row_of[self.cols[e] as usize] = i;
        self.edge_of[i] = e;
    }

    /// Augmenting paths along tight edges, by depth-first searches with lookahead (Pothen and
    /// Fan), in passes until one finds none; each column is visited once per pass.
    fn tight_paths(&mut self) {
        let (rowptr, cols, n) = (self.rowptr, self.cols, self.u.len());
        let mut look: Vec<usize> = rowptr[..n].to_vec();
        let mut visited = vec![0_u32; n];
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let mut path: Vec<usize> = Vec::new();
        for pass in 1_u32.. {
            let mut grew = false;
            for i0 in 0..n {
                if self.edge_of[i0] != NONE {
                    continue;
                }
                stack.clear();
                path.clear();
                stack.push((i0, rowptr[i0]));
                while let Some(&(i, pos)) = stack.last() {
                    // A free tight column of row i ends the path.
                    let mut end = None;
                    while look[i] < rowptr[i + 1] {
                        let e = look[i];
                        look[i] += 1;
                        if self.row_of[cols[e] as usize] == NONE && self.tight(i, e) {
                            end = Some(e);
                            break;
                        }
                    }
                    // Else a tight edge to a column not visited in this pass.
                    let mut next = None;
                    let mut p = pos;
                    while end.is_none() && p < rowptr[i + 1] {
                        let e = p;
                        p += 1;
                        let j = cols[e] as usize;
                        if visited[j] != pass && self.tight(i, e) {
                            visited[j] = pass;
                            if self.row_of[j] == NONE {
                                end = Some(e);
                            } else {
                                next = Some(e);
                            }
                            break;
                        }
                    }
                    if let Some(e) = end {
                        path.push(e);
                        for t in 0..stack.len() {
                            self.assign(stack[t].0, path[t]);
                        }
                        grew = true;
                        break;
                    }
                    stack.last_mut().expect("not empty").1 = p;
                    if let Some(e) = next {
                        path.push(e);
                        let k = self.row_of[cols[e] as usize];
                        stack.push((k, rowptr[k]));
                    } else {
                        stack.pop();
                        path.pop();
                    }
                }
            }
            if !grew {
                break;
            }
        }
    }

    /// Offers the columns of row `i`, reached at distance `base`, to a search.
    fn relax(&self, i: usize, base: f64, w: &mut Work) {
        let r = self.rowptr[i]..self.rowptr[i + 1];
        for (e, &k) in r.clone().zip(&self.cols[r]) {
            let k = k as usize;
            if w.done[k] || self.cost[e] == f64::INFINITY {
                continue;
            }
            // Distances are not negative, so their bits sort as they do; at equal distances
            // free columns come first, which ends the search.
            let h = (base + self.reduced(i, e)).max(0.0);
            if h < w.dist[k] {
                if w.dist[k] == f64::INFINITY {
                    w.touched.push(k);
                }
                w.dist[k] = h;
                w.pred[k] = (i, e);
                w.heap
                    .push(Reverse((h.to_bits(), self.row_of[k] != NONE, k)));
            }
        }
    }

    /// A Dijkstra search on reduced costs from the free rows `from` to the nearest free
    /// column, at distance `mu`; the duals then change so that every path of length `mu` from
    /// them is tight. Returns the column, or `None` if none can be reached.
    fn search(&mut self, from: &[usize], w: &mut Work) -> Option<usize> {
        for &i in from {
            self.relax(i, 0.0, w);
        }
        let (free, mu) = loop {
            let Reverse((bits, _, j)) = w.heap.pop()?;
            let d = f64::from_bits(bits);
            if w.done[j] || d > w.dist[j] {
                continue;
            }
            w.done[j] = true;
            w.ready.push(j);
            let i = self.row_of[j];
            if i == NONE {
                break (j, d);
            }
            self.relax(i, d, w);
        };
        for &i in from {
            self.u[i] += mu;
        }
        for &k in &w.ready {
            let up = mu - w.dist[k];
            self.v[k] -= up;
            if self.row_of[k] != NONE {
                self.u[self.row_of[k]] += up;
            }
        }
        Some(free)
    }

    /// From all free rows at once: makes new tight edges. False if no free column can be
    /// reached.
    fn raise(&mut self, w: &mut Work) -> bool {
        let n = self.u.len();
        let free: Vec<usize> = (0..n).filter(|&i| self.edge_of[i] == NONE).collect();
        let found = self.search(&free, w).is_some();
        w.clear();
        found
    }

    /// The shortest augmenting path from the free row `i0`, made tight and flipped. False if
    /// there is none.
    fn augment(&mut self, i0: usize, w: &mut Work) -> bool {
        let found = self.search(&[i0], w);
        if let Some(mut j) = found {
            loop {
                let (i, e) = w.pred[j];
                let next = self.edge_of[i];
                self.assign(i, e);
                if i == i0 {
                    break;
                }
                j = self.cols[next] as usize;
            }
        }
        w.clear();
        found.is_some()
    }
}

impl Work {
    fn clear(&mut self) {
        for &k in &self.touched {
            self.dist[k] = f64::INFINITY;
            self.done[k] = false;
        }
        self.touched.clear();
        self.ready.clear();
        self.heap.clear();
    }
}

/// Buffers of the searches, sized by columns.
struct Work {
    dist: Vec<f64>,
    pred: Vec<(usize, usize)>,
    done: Vec<bool>,
    touched: Vec<usize>,
    ready: Vec<usize>,
    heap: BinaryHeap<Reverse<(u64, bool, usize)>>,
}

impl Matching {
    /// Computes the matching of the square matrix `a`, or `None` if no row permutation gives a
    /// diagonal without zeros (the matrix is structurally singular).
    pub fn new<T: Scalar>(a: &Csr<T>) -> Option<Matching> {
        let n = a.nrows();
        assert_eq!(n, a.ncols(), "a matching needs a square matrix");
        let (rowptr, cols, vals) = (a.rowptr(), a.col_indices(), a.values());
        // Costs c_ij = ln(max_k |a_ik|) - ln|a_ij| >= 0; zeros are not entries.
        let mut cost = vec![f64::INFINITY; vals.len()];
        let mut row_max = vec![0.0; n];
        for i in 0..n {
            let r = rowptr[i]..rowptr[i + 1];
            let max = vals[r.clone()].iter().map(|&v| mag(v)).fold(0.0, f64::max);
            if max == 0.0 || !max.is_finite() {
                return None;
            }
            row_max[i] = max;
            let lmax = max.ln();
            for e in r {
                let m = mag(vals[e]);
                if m > 0.0 {
                    cost[e] = (lmax - m.ln()).max(0.0);
                }
            }
        }
        // Duals as MC64 starts them: v_j the least cost in column j, u_i the least c_ij - v_j
        // in row i.
        let mut v = vec![f64::INFINITY; n];
        for (e, &c) in cost.iter().enumerate() {
            let j = cols[e] as usize;
            v[j] = v[j].min(c);
        }
        if v.contains(&f64::INFINITY) {
            return None;
        }
        let u = (0..n)
            .map(|i| {
                (rowptr[i]..rowptr[i + 1])
                    .map(|e| cost[e] - v[cols[e] as usize])
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let mut s = Assign {
            rowptr,
            cols,
            cost,
            u,
            v,
            row_of: vec![NONE; n],
            edge_of: vec![NONE; n],
        };
        // Tight diagonals first, so that other rows do not take their columns.
        for i in 0..n {
            if let Ok(p) = cols[rowptr[i]..rowptr[i + 1]].binary_search(&(i as LocalIndex)) {
                if s.tight(i, rowptr[i] + p) {
                    s.assign(i, rowptr[i] + p);
                }
            }
        }
        let mut w = Work {
            dist: vec![f64::INFINITY; n],
            pred: vec![(NONE, NONE); n],
            done: vec![false; n],
            touched: Vec::new(),
            ready: Vec::new(),
            heap: BinaryHeap::new(),
        };
        // Searches from all free rows at once, then tight paths, while that matches many rows:
        // ties in the values make large tight regions, which one search per row would walk
        // again and again. Then one search per row.
        s.tight_paths();
        loop {
            let free = s.edge_of.iter().filter(|&&e| e == NONE).count();
            if free == 0 {
                break;
            }
            if !s.raise(&mut w) {
                return None;
            }
            s.tight_paths();
            let left = s.edge_of.iter().filter(|&&e| e == NONE).count();
            if (free - left) * 64 < free {
                break;
            }
        }
        for i in 0..n {
            if s.edge_of[i] == NONE && !s.augment(i, &mut w) {
                return None;
            }
        }
        // |a_ij| exp(u_i + v_j) / max_i = exp(u_i + v_j - c_ij) <= 1, equal on the matching.
        let row_scale = (0..n)
            .map(|j| {
                let i = s.row_of[j];
                s.u[i].exp() / row_max[i]
            })
            .collect();
        let col_scale = s.v.iter().map(|&x| x.exp()).collect();
        Some(Matching {
            rows: s.row_of,
            row_scale,
            col_scale,
        })
    }

    /// The row of `A` that becomes each row of `B`.
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }

    /// The scaling of each row of `B`.
    pub fn row_scale(&self) -> &[f64] {
        &self.row_scale
    }

    /// The scaling of each column.
    pub fn col_scale(&self) -> &[f64] {
        &self.col_scale
    }

    /// Whether the permutation leaves every row in place.
    pub fn is_identity(&self) -> bool {
        self.rows.iter().enumerate().all(|(j, &i)| i == j)
    }

    /// Whether the matching still suits `a`, a matrix of the pattern it was computed for with
    /// new values: in every row of `B`, the diagonal entry is at least `ratio` times the largest.
    pub fn holds<T: Scalar>(&self, a: &Csr<T>, ratio: f64) -> bool {
        self.rows.iter().enumerate().all(|(j, &i)| {
            let (cols, vals) = a.row(i);
            let mut max = 0.0_f64;
            let mut diag = 0.0;
            for (&c, &x) in cols.iter().zip(vals) {
                let m = mag(x) * self.col_scale[c as usize];
                max = max.max(m);
                if c as usize == j {
                    diag = m;
                }
            }
            diag > 0.0 && diag >= ratio * max
        })
    }

    /// `B = Dr P A Dc` for `a`.
    pub fn apply<T: Scalar>(&self, a: &Csr<T>) -> Csr<T> {
        let n = a.nrows();
        let mut rowptr = Vec::with_capacity(n + 1);
        rowptr.push(0);
        let mut cols = Vec::with_capacity(a.nnz());
        for &i in &self.rows {
            cols.extend_from_slice(a.row(i).0);
            rowptr.push(cols.len());
        }
        let mut b = Csr::from_parts(n, n, rowptr, cols, vec![T::zero(); a.nnz()]);
        self.refresh(a, &mut b);
        b
    }

    /// Copies the values of `a` into `b`, made by [`Matching::apply`] from a matrix of the same
    /// pattern, keeping its pattern identifier.
    pub fn refresh<T: Scalar>(&self, a: &Csr<T>, b: &mut Csr<T>) {
        let (rowptr, cols, vals) = b.pattern_values_mut();
        for (j, &i) in self.rows.iter().enumerate() {
            let r = T::from_f64(self.row_scale[j]);
            let src = a.row(i).1;
            for (e, &x) in (rowptr[j]..rowptr[j + 1]).zip(src) {
                vals[e] = r * x * T::from_f64(self.col_scale[cols[e] as usize]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csr(n: usize, entries: &[(usize, usize, f64)]) -> Csr<f64> {
        let mut e = entries.to_vec();
        e.sort_by_key(|&(i, j, _)| (i, j));
        let mut rowptr = vec![0; n + 1];
        for &(i, _, _) in &e {
            rowptr[i + 1] += 1;
        }
        for i in 0..n {
            rowptr[i + 1] += rowptr[i];
        }
        let cols = e.iter().map(|&(_, j, _)| j as LocalIndex).collect();
        let vals = e.iter().map(|&(_, _, v)| v).collect();
        Csr::new(n, n, rowptr, cols, vals).unwrap()
    }

    /// The largest product of |a_{p(j) j}| over all permutations, by brute force.
    fn best_product(a: &Csr<f64>) -> f64 {
        let n = a.nrows();
        let mut dense = vec![0.0; n * n];
        for i in 0..n {
            let (c, v) = a.row(i);
            for (&j, &x) in c.iter().zip(v) {
                dense[i * n + j as usize] = x.abs();
            }
        }
        fn go(d: &[f64], n: usize, j: usize, used: &mut Vec<bool>) -> f64 {
            if j == n {
                return 1.0;
            }
            let mut best = 0.0_f64;
            for i in 0..n {
                if !used[i] && d[i * n + j] > 0.0 {
                    used[i] = true;
                    best = best.max(d[i * n + j] * go(d, n, j + 1, used));
                    used[i] = false;
                }
            }
            best
        }
        go(&dense, n, 0, &mut vec![false; n])
    }

    #[test]
    fn matches_brute_force_and_scales() {
        // Pseudo-random sparse 7x7 matrices, a few entries per row.
        let mut seed = 12345_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        let n = 7;
        for _ in 0..200 {
            let mut entries = Vec::new();
            for i in 0..n {
                for j in 0..n {
                    if next() < 0.4 {
                        entries.push((i, j, (next() - 0.5) * 10f64.powf(4.0 * next() - 2.0)));
                    }
                }
            }
            let a = csr(n, &entries);
            let best = best_product(&a);
            let Some(m) = Matching::new(&a) else {
                assert_eq!(best, 0.0);
                continue;
            };
            let got: f64 = (0..n)
                .map(|j| {
                    let (c, v) = a.row(m.rows()[j]);
                    v[c.binary_search(&(j as LocalIndex)).unwrap()].abs()
                })
                .product();
            assert!((got - best).abs() <= 1e-12 * best, "{got} {best}");
            let b = m.apply(&a);
            for j in 0..n {
                let (c, v) = b.row(j);
                for (&k, &x) in c.iter().zip(v) {
                    assert!(x.abs() <= 1.0 + 1e-12);
                    if k as usize == j {
                        assert!((x.abs() - 1.0).abs() <= 1e-12);
                    }
                }
            }
            assert!(m.holds(&a, 0.999));
        }
    }

    #[test]
    fn keeps_a_strong_diagonal_and_finds_swaps() {
        let lap = csr(
            3,
            &[
                (0, 0, 2.0),
                (0, 1, -1.0),
                (1, 0, -1.0),
                (1, 1, 2.0),
                (1, 2, -1.0),
                (2, 1, -1.0),
                (2, 2, 2.0),
            ],
        );
        assert!(!weak_diagonal(&lap, 1e-2));
        assert!(Matching::new(&lap).unwrap().is_identity());
        let swap = csr(2, &[(0, 0, 0.0), (0, 1, 3.0), (1, 0, 2.0)]);
        assert!(weak_diagonal(&swap, 1e-2));
        let m = Matching::new(&swap).unwrap();
        assert_eq!(m.rows(), &[1, 0]);
        let singular = csr(2, &[(0, 0, 1.0), (1, 0, 1.0)]);
        assert!(Matching::new(&singular).is_none());
    }
}
