//! Supernodal LU with static pivots on the host, and the analysis it shares with the device.

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_unit_lower_triangular_in_place,
};
use faer::reborrow::{Reborrow, ReborrowMut};
use faer::sparse::SymbolicSparseColMatRef;
use faer::sparse::linalg::{SupernodalThreshold, SymbolicSupernodalParams, cholesky};
use faer::traits::ComplexField;
use faer::{Accum, MatMut, MatRef, Par, Side};
use oxpetsc_core::{RealScalar, Result, Scalar, bail};

/// The ordering and supernodes of a factorization: nested dissection, then the symbolic
/// Cholesky factor of the pattern (LU: of `A + A^T` with the diagonal, whose transpose holds U).
pub(crate) struct Analysis {
    /// The order, `fwd[new] = old`, and its inverse.
    pub fwd: Vec<usize>,
    pub inv: Vec<usize>,
    /// The columns `begin[k]..end[k]` of each supernode, in the new order.
    pub begin: Vec<usize>,
    pub end: Vec<usize>,
    /// The rows of supernode `k` below its diagonal block, `rows[rowp[k]..rowp[k + 1]]`, sorted.
    pub rowp: Vec<usize>,
    pub rows: Vec<usize>,
}

fn faer_error(e: faer::sparse::FaerError) -> oxpetsc_core::Error {
    oxpetsc_core::Error::new(
        oxpetsc_core::ErrorKind::OutOfRange,
        format!("the symbolic factorization failed: {e:?}"),
    )
}

impl Analysis {
    /// Orders the pattern by nested dissection on `threads` and finds its supernodes, merged
    /// into wider ones with explicit zeros with `relax` (faer's thresholds).
    #[track_caller]
    pub(crate) fn new(
        n: usize,
        rowptr: &[usize],
        cols: &[usize],
        threads: usize,
        lu: bool,
        relax: bool,
    ) -> Result<Analysis> {
        let fwd = crate::order::nested_dissection_with(n, rowptr, cols, threads);
        let mut inv = vec![0; n];
        for (new, &old) in fwd.iter().enumerate() {
            inv[old] = new;
        }
        let (sym_ptr, sym_cols);
        let (rp, cs) = if lu {
            let (ptr, adj) = crate::order::symmetric_graph(n, rowptr, cols, threads);
            let mut c = Vec::with_capacity(adj.len() + n);
            let mut p = Vec::with_capacity(n + 1);
            p.push(0);
            for i in 0..n {
                let row = &adj[ptr[i]..ptr[i + 1]];
                let at = row.partition_point(|&j| (j as usize) < i);
                c.extend(row[..at].iter().map(|&j| j as usize));
                c.push(i);
                c.extend(row[at..].iter().map(|&j| j as usize));
                p.push(c.len());
            }
            (sym_ptr, sym_cols) = (p, c);
            (&sym_ptr[..], &sym_cols[..])
        } else {
            (rowptr, cols)
        };
        let pattern = SymbolicSparseColMatRef::new_checked(n, n, rp, None, cs);
        let params = cholesky::CholeskySymbolicParams {
            supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SUPERNODAL,
            ..Default::default()
        };
        let mut params = params;
        if !relax {
            params.supernodal_params = SymbolicSupernodalParams { relax: None };
        }
        let ordering =
            cholesky::SymmetricOrdering::Custom(faer::perm::PermRef::new_checked(&fwd, &inv, n));
        let symbolic =
            cholesky::factorize_symbolic_cholesky(pattern, Side::Lower, ordering, params)
                .map_err(faer_error)?;
        let cholesky::SymbolicCholeskyRaw::Supernodal(sym) = symbolic.raw() else {
            bail!(
                Library,
                "faer made simplicial factors where supernodal were asked"
            )
        };
        let rowp = sym.col_ptr_for_row_idx().to_vec();
        let mut rows = sym.row_idx().to_vec();
        for k in 0..sym.n_supernodes() {
            let r = &mut rows[rowp[k]..rowp[k + 1]];
            if !r.is_sorted() {
                r.sort_unstable();
            }
        }
        Ok(Analysis {
            fwd,
            inv,
            begin: sym.supernode_begin().to_vec(),
            end: sym.supernode_end().to_vec(),
            rowp,
            rows,
        })
    }

    pub(crate) fn n_supernodes(&self) -> usize {
        self.begin.len()
    }

    /// The columns of supernode `k`.
    pub(crate) fn width(&self, k: usize) -> usize {
        self.end[k] - self.begin[k]
    }

    /// The rows of the panels of supernode `k`: its columns, then the rows below.
    pub(crate) fn nrows(&self, k: usize) -> usize {
        self.width(k) + self.rowp[k + 1] - self.rowp[k]
    }

    /// The rows of supernode `k` below its diagonal block.
    pub(crate) fn below(&self, k: usize) -> &[usize] {
        &self.rows[self.rowp[k]..self.rowp[k + 1]]
    }
}

/// Updates below this many multiply-adds skip the dense product.
const SMALL_UPDATE: usize = 512;

/// The block size of the diagonal blocks' LU.
const BLOCK: usize = 32;

/// `P A P^T = L U` with static pivots, supernode by supernode (left-looking).
///
/// Each supernode keeps two column-major panels of its rows by its columns: L, its diagonal
/// block holding U's diagonal (L's is one), and `U^T`. No rows are exchanged: pivots below
/// `sqrt(eps)` times the largest entry are raised to that size.
pub(crate) struct SupernodalLu<F> {
    a: Analysis,
    // The panels of supernode k start at valp[k], those of U^T at len + valp[k].
    valp: Vec<usize>,
    len: usize,
    // The position of each entry of the matrix in the panels.
    map: Vec<usize>,
    // The updates of each supernode: (descendant, first, end) of the descendant's rows below
    // that fall among its columns.
    dptr: Vec<usize>,
    desc: Vec<[u32; 3]>,
    values: Vec<F>,
    inv_diag: Vec<F>,
    perturbed: usize,
    // A supernode's position of each row, a product, and a diagonal block.
    pos: Vec<usize>,
    prod: Vec<F>,
    block: Vec<F>,
}

impl<F: Scalar + ComplexField> SupernodalLu<F> {
    /// Analyzes the pattern of a CSR matrix with `threads` for the ordering.
    #[track_caller]
    pub(crate) fn new(
        n: usize,
        rowptr: &[usize],
        cols: &[usize],
        threads: usize,
    ) -> Result<SupernodalLu<F>> {
        // Unrelaxed: the explicit zeros of merged supernodes slow solves more than they speed
        // the factorization.
        let a = Analysis::new(n, rowptr, cols, threads, true, false)?;
        let ns = a.n_supernodes();
        let mut owner = vec![0_u32; n];
        let mut valp = Vec::with_capacity(ns + 1);
        valp.push(0);
        for k in 0..ns {
            owner[a.begin[k]..a.end[k]].fill(k as u32);
            valp.push(valp[k] + a.width(k) * a.nrows(k));
        }
        let len = valp[ns];
        let position = |row: usize, col: usize| -> Option<usize> {
            let k = owner[col] as usize;
            let ri = if row < a.end[k] {
                row - a.begin[k]
            } else {
                a.width(k) + a.below(k).binary_search(&row).ok()?
            };
            Some(valp[k] + (col - a.begin[k]) * a.nrows(k) + ri)
        };
        let mut map = vec![0; cols.len()];
        for r in 0..n {
            for e in rowptr[r]..rowptr[r + 1] {
                let (i, j) = (a.inv[r], a.inv[cols[e]]);
                let at = if i >= j {
                    position(i, j)
                } else {
                    position(j, i).map(|p| p + len)
                };
                let Some(at) = at else {
                    bail!(
                        Library,
                        "entry ({r}, {}) is outside the symbolic factor",
                        cols[e]
                    );
                };
                map[e] = at;
            }
        }
        // Descendants by the supernodes their rows below fall in.
        let mut list: Vec<(usize, [u32; 3])> = Vec::new();
        for u in 0..ns {
            let below = a.below(u);
            let mut p0 = 0;
            while p0 < below.len() {
                let s = owner[below[p0]] as usize;
                let p1 = p0 + below[p0..].partition_point(|&r| r < a.end[s]);
                list.push((s, [u as u32, p0 as u32, p1 as u32]));
                p0 = p1;
            }
        }
        let mut dptr = vec![0; ns + 1];
        for &(s, _) in &list {
            dptr[s + 1] += 1;
        }
        for k in 0..ns {
            dptr[k + 1] += dptr[k];
        }
        let mut next = dptr.clone();
        let mut desc = vec![[0; 3]; list.len()];
        for (s, d) in list {
            desc[next[s]] = d;
            next[s] += 1;
        }
        let widest = (0..ns).map(|k| a.width(k)).max().unwrap_or(0);
        Ok(SupernodalLu {
            valp,
            len,
            map,
            dptr,
            desc,
            values: vec![F::zero(); 2 * len],
            inv_diag: vec![F::zero(); n],
            perturbed: 0,
            pos: vec![0; n],
            prod: Vec::new(),
            block: vec![F::zero(); widest * widest],
            a,
        })
    }

    /// The entries of both factors, U's diagonal once.
    pub(crate) fn nnz(&self) -> usize {
        let a = &self.a;
        (0..a.n_supernodes())
            .map(|k| {
                let (w, m) = (a.width(k), a.nrows(k));
                w * (w - 1) + 2 * w * (m - w) + w
            })
            .sum()
    }

    /// The pivots raised by the last factorization.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn perturbed(&self) -> usize {
        self.perturbed
    }

    /// Factors the values of the analyzed pattern, in CSR order.
    pub(crate) fn factor(&mut self, entries: &[F]) {
        self.values.fill(F::zero());
        let mut amax = 0.0_f64;
        for (&at, &v) in self.map.iter().zip(entries) {
            self.values[at] = v;
            amax = amax.max(Scalar::abs(v).to_f64());
        }
        let eps = <<F as Scalar>::Real as RealScalar>::EPSILON.to_f64();
        let tau = eps.sqrt() * amax;
        self.perturbed = 0;
        for s in 0..self.a.n_supernodes() {
            self.update(s);
            self.factor_diagonal(s, tau);
        }
    }

    /// Subtracts the products of the descendants of supernode `s` from its panels.
    fn update(&mut self, s: usize) {
        let a = &self.a;
        let (b, w, m) = (a.begin[s], a.width(s), a.nrows(s));
        for i in 0..w {
            self.pos[b + i] = i;
        }
        for (k, &r) in a.below(s).iter().enumerate() {
            self.pos[r] = w + k;
        }
        // Descendants come first, so their panels lie before those of s.
        let (lv, uv) = self.values.split_at_mut(self.len);
        let (l_lo, lv) = lv.split_at_mut(self.valp[s]);
        let (u_lo, uv) = uv.split_at_mut(self.valp[s]);
        let (ls, us) = (0, 0);
        for &[u, p0, p1] in &self.desc[self.dptr[s]..self.dptr[s + 1]] {
            let (u, p0, p1) = (u as usize, p0 as usize, p1 as usize);
            let (wu, mu) = (a.width(u), a.nrows(u));
            let rows = a.below(u);
            let below = rows.len();
            let (lu, uu) = (
                &l_lo[self.valp[u]..][..wu * mu],
                &u_lo[self.valp[u]..][..wu * mu],
            );
            let (nr, nc) = (below - p0, p1 - p0);
            // A row of the update and a column of s's panels: L when the row is below or on
            // the diagonal, else U^T with the two swapped.
            let col = |jj: usize| rows[p0 + jj] - b;
            if wu * nr * nc < SMALL_UPDATE {
                for jj in 0..nc {
                    let j = col(jj);
                    for ii in 0..nr {
                        let r = self.pos[rows[p0 + ii]];
                        let mut sl = F::zero();
                        let mut su = F::zero();
                        for k in 0..wu {
                            let (lik, uik) = (lu[k * mu + wu + p0 + ii], uu[k * mu + wu + p0 + ii]);
                            sl += lik * uu[k * mu + wu + p0 + jj];
                            su += uik * lu[k * mu + wu + p0 + jj];
                        }
                        if r >= j {
                            lv[ls + j * m + r] -= sl;
                        } else {
                            uv[us + r * m + j] -= sl;
                        }
                        if ii >= nc {
                            uv[us + j * m + r] -= su;
                        }
                    }
                }
                continue;
            }
            let lref = MatRef::from_column_major_slice_with_stride(&lu[wu..], below, wu, mu);
            let uref = MatRef::from_column_major_slice_with_stride(&uu[wu..], below, wu, mu);
            self.prod.resize(nr * nc, F::zero());
            // L rows p0.. against U^T rows p0..p1.
            let mut prod = MatMut::from_column_major_slice_mut(&mut self.prod[..], nr, nc);
            matmul(
                prod.rb_mut(),
                Accum::Replace,
                lref.subrows(p0, nr),
                uref.subrows(p0, nc).transpose(),
                F::one(),
                Par::Seq,
            );
            for jj in 0..nc {
                let j = col(jj);
                let pc = &self.prod[jj * nr..][..nr];
                for (ii, &v) in pc.iter().enumerate() {
                    let r = self.pos[rows[p0 + ii]];
                    if r >= j {
                        lv[ls + j * m + r] -= v;
                    } else {
                        uv[us + r * m + j] -= v;
                    }
                }
            }
            // U^T rows p1.. against L rows p0..p1.
            let nr = below - p1;
            if nr == 0 {
                continue;
            }
            self.prod.resize(nr * nc, F::zero());
            let prod = MatMut::from_column_major_slice_mut(&mut self.prod[..nr * nc], nr, nc);
            matmul(
                prod,
                Accum::Replace,
                uref.subrows(p1, nr),
                lref.subrows(p0, nc).transpose(),
                F::one(),
                Par::Seq,
            );
            for jj in 0..nc {
                let j = col(jj);
                let pc = &self.prod[jj * nr..][..nr];
                for (ii, &v) in pc.iter().enumerate() {
                    let r = self.pos[rows[p1 + ii]];
                    uv[us + j * m + r] -= v;
                }
            }
        }
    }

    /// Factors the diagonal block of supernode `s` and solves for the panels' rows below.
    fn factor_diagonal(&mut self, s: usize, tau: f64) {
        let a = &self.a;
        let (b, w, m) = (a.begin[s], a.width(s), a.nrows(s));
        let (lv, uv) = self.values.split_at_mut(self.len);
        let lp = &mut lv[self.valp[s]..][..w * m];
        let up = &mut uv[self.valp[s]..][..w * m];
        let blk = &mut self.block[..w * w];
        for j in 0..w {
            for i in 0..w {
                blk[j * w + i] = if i >= j { lp[j * m + i] } else { up[i * m + j] };
            }
        }
        let mut f = MatMut::from_column_major_slice_mut(blk, w, w);
        self.perturbed += lu_in_place(f.rb_mut(), tau);
        for j in 0..w {
            for i in 0..w {
                let v = f[(i, j)];
                if i >= j {
                    lp[j * m + i] = v;
                }
                if i <= j {
                    up[i * m + j] = v;
                }
            }
            self.inv_diag[b + j] = F::one() / f[(j, j)];
        }
        if m > w {
            // L below: X U = B; U^T below: X L^T = B, L unit.
            let lo = MatMut::from_column_major_slice_with_stride_mut(&mut lp[w..], m - w, w, m);
            solve_lower_triangular_in_place(f.rb().transpose(), lo.transpose_mut(), Par::Seq);
            let uo = MatMut::from_column_major_slice_with_stride_mut(&mut up[w..], m - w, w, m);
            solve_unit_lower_triangular_in_place(f.rb(), uo.transpose_mut(), Par::Seq);
        }
    }

    /// Solves `A y = x`, or `A^T y = x` with `transpose`, with `z` of n entries as workspace.
    pub(crate) fn solve<T: Scalar>(
        &self,
        x: &[T],
        y: &mut [T],
        transpose: bool,
        z: &mut [F],
        t: &mut Vec<F>,
    ) {
        for (zi, &old) in z.iter_mut().zip(&self.a.fwd) {
            *zi = x[old].cast();
        }
        // A = L U: L forward (unit), U back; A^T = U^T L^T: U^T forward, L^T back (unit).
        let (lower, upper) = if transpose {
            (self.len, 0)
        } else {
            (0, self.len)
        };
        self.forward(lower, !transpose, z, t);
        self.backward(upper, transpose, z, t);
        for (zi, &old) in z.iter().zip(&self.a.fwd) {
            y[old] = zi.cast();
        }
    }

    /// Solves with the lower triangle of the panels at `base`: column sweeps, the rows below
    /// gathered.
    fn forward(&self, base: usize, unit: bool, z: &mut [F], t: &mut Vec<F>) {
        let a = &self.a;
        for s in 0..a.n_supernodes() {
            let (b, w, m) = (a.begin[s], a.width(s), a.nrows(s));
            let p = &self.values[base + self.valp[s]..][..w * m];
            t.clear();
            t.resize(m - w, F::zero());
            for j in 0..w {
                let col = &p[j * m..][..m];
                let mut zj = z[b + j];
                if !unit {
                    zj *= self.inv_diag[b + j];
                }
                z[b + j] = zj;
                for (i, &l) in col.iter().enumerate().take(w).skip(j + 1) {
                    z[b + i] -= l * zj;
                }
                for (ti, &l) in t.iter_mut().zip(&col[w..]) {
                    *ti += l * zj;
                }
            }
            for (&r, &ti) in a.below(s).iter().zip(t.iter()) {
                z[r] -= ti;
            }
        }
    }

    /// Solves with the transpose of the lower triangle of the panels at `base`: row sweeps.
    fn backward(&self, base: usize, unit: bool, z: &mut [F], t: &mut Vec<F>) {
        let a = &self.a;
        for s in (0..a.n_supernodes()).rev() {
            let (b, w, m) = (a.begin[s], a.width(s), a.nrows(s));
            let p = &self.values[base + self.valp[s]..][..w * m];
            t.clear();
            t.extend(a.below(s).iter().map(|&r| z[r]));
            for j in (0..w).rev() {
                let col = &p[j * m..][..m];
                let mut sum = z[b + j];
                for (i, &l) in col.iter().enumerate().take(w).skip(j + 1) {
                    sum -= l * z[b + i];
                }
                for (&ti, &l) in t.iter().zip(&col[w..]) {
                    sum -= l * ti;
                }
                z[b + j] = if unit {
                    sum
                } else {
                    sum * self.inv_diag[b + j]
                };
            }
        }
    }
}

/// A pivot of magnitude below `tau` moved to `tau`; whether it moved.
fn perturb<F: Scalar>(d: F, tau: f64) -> (F, bool) {
    let a = Scalar::abs(d).to_f64();
    if a >= tau {
        (d, false)
    } else if a == 0.0 {
        (F::from_parts(tau, 0.0), true)
    } else {
        (d * F::from_parts(tau / a, 0.0), true)
    }
}

/// Dense `L U` in place without row exchanges, pivots raised to `tau`; the pivots raised.
fn lu_in_place<F: Scalar + ComplexField>(mut f: MatMut<'_, F>, tau: f64) -> usize {
    let w = f.nrows();
    let mut raised = 0;
    for k0 in (0..w).step_by(BLOCK) {
        let k1 = (k0 + BLOCK).min(w);
        for k in k0..k1 {
            let (d, moved) = perturb(f[(k, k)], tau);
            raised += usize::from(moved);
            f[(k, k)] = d;
            let inv = F::one() / d;
            for i in k + 1..w {
                f[(i, k)] *= inv;
            }
            for j in k + 1..k1 {
                let ukj = f[(k, j)];
                for i in k + 1..w {
                    f[(i, j)] = f[(i, j)] - f[(i, k)] * ukj;
                }
            }
        }
        if k1 < w {
            let (tl, tr, bl, br) = f.rb_mut().split_at_mut(k1, k1);
            let nb = k1 - k0;
            let l11 = tl.rb().submatrix(k0, k0, nb, nb);
            let mut a12 = tr.submatrix_mut(k0, 0, nb, w - k1);
            solve_unit_lower_triangular_in_place(l11, a12.rb_mut(), Par::Seq);
            let l21 = bl.rb().submatrix(0, k0, w - k1, nb);
            matmul(br, Accum::Add, l21, a12.rb(), -F::one(), Par::Seq);
        }
    }
    raised
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_pivots_are_raised() {
        // [[0, 1], [1, 0]]: the first pivot is zero in either order.
        let mut lu = SupernodalLu::<f64>::new(2, &[0, 2, 4], &[0, 1, 0, 1], 1).unwrap();
        lu.factor(&[0.0, 1.0, 1.0, 0.0]);
        assert!(lu.perturbed() > 0);
        let (mut y, mut z, mut t) = (vec![0.0; 2], vec![0.0; 2], Vec::new());
        lu.solve(&[1.0, 2.0], &mut y, false, &mut z, &mut t);
        assert!(y.iter().all(|v| v.is_finite()));
    }
}
