//! Supernodal LU with static pivots and Cholesky on the host, and the analysis they share with
//! the device.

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

/// `P A P^T = L U` with static pivots, or `L L^H`, supernode by supernode (left-looking).
///
/// Each supernode keeps column-major panels of its rows by its columns: L and, for LU, `U^T`,
/// L's diagonal block holding U's diagonal (L's is one). LU exchanges no rows: pivots below
/// `sqrt(eps)` times the largest entry are raised to that size.
pub(crate) struct Supernodal<F> {
    a: Analysis,
    lu: bool,
    // A symmetric matrix by `L D L^T` (one panel, D on its diagonal), with static pivots.
    ldl: bool,
    // The panels of supernode k start at valp[k], those of U^T at len + valp[k].
    valp: Vec<usize>,
    len: usize,
    // The position of each entry of the matrix in the panels (Cholesky: `usize::MAX` above the
    // diagonal, which it does not read).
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
    scaled: Vec<F>,
    block: Vec<F>,
}

impl<F: Scalar + ComplexField> Supernodal<F> {
    /// Analyzes the pattern of a CSR matrix with `threads` for the ordering, for LU or for
    /// Cholesky of a Hermitian matrix.
    #[track_caller]
    pub(crate) fn new(
        n: usize,
        rowptr: &[usize],
        cols: &[usize],
        threads: usize,
        lu: bool,
        sym: bool,
    ) -> Result<Supernodal<F>> {
        // A symmetric LU is `L D L^T`: one panel, like Cholesky's.
        let ldl = lu && sym;
        let lu = lu && !sym;
        // Unrelaxed: the explicit zeros of merged supernodes slow solves more than they speed
        // the factorization.
        let a = Analysis::new(n, rowptr, cols, threads, lu, false)?;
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
                } else if lu {
                    position(j, i).map(|p| p + len)
                } else {
                    Some(usize::MAX)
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
        Ok(Supernodal {
            lu,
            ldl,
            valp,
            len,
            map,
            dptr,
            desc,
            values: vec![F::zero(); if lu { 2 * len } else { len }],
            inv_diag: vec![F::zero(); n],
            perturbed: 0,
            pos: vec![0; n],
            prod: Vec::new(),
            scaled: Vec::new(),
            block: vec![F::zero(); widest * widest],
            a,
        })
    }

    /// The entries of the factors, U's diagonal once.
    pub(crate) fn nnz(&self) -> usize {
        let a = &self.a;
        let both = usize::from(self.lu) + 1;
        (0..a.n_supernodes())
            .map(|k| {
                let (w, m) = (a.width(k), a.nrows(k));
                both * (w * (w - 1) / 2 + w * (m - w)) + w
            })
            .sum()
    }

    /// The pivots raised by the last factorization.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn perturbed(&self) -> usize {
        self.perturbed
    }

    /// Factors the values of the analyzed pattern, in CSR order.
    ///
    /// # Errors
    ///
    /// `ZeroPivot` if a Cholesky pivot is not positive.
    #[track_caller]
    pub(crate) fn factor(&mut self, entries: &[F]) -> Result<()> {
        self.values.fill(F::zero());
        let mut amax = 0.0_f64;
        for (&at, &v) in self.map.iter().zip(entries) {
            if at != usize::MAX {
                self.values[at] = v;
                amax = amax.max(Scalar::abs(v).to_f64());
            }
        }
        let eps = <<F as Scalar>::Real as RealScalar>::EPSILON.to_f64();
        let tau = eps.sqrt() * amax;
        self.perturbed = 0;
        for s in 0..self.a.n_supernodes() {
            if self.ldl {
                self.update_ldl(s);
                self.factor_diagonal_ldl(s, tau);
            } else if self.lu {
                self.update(s);
                self.factor_diagonal(s, tau);
            } else {
                self.update_cholesky(s);
                if let Err(k) = self.factor_diagonal_cholesky(s) {
                    let row = self.a.fwd[self.a.begin[s] + k];
                    bail!(
                        ZeroPivot,
                        "the matrix is not positive definite (pivot at row {row}); use pc_type lu"
                    );
                }
            }
        }
        Ok(())
    }

    /// Subtracts `L_u L_u^H` of the descendants of supernode `s` from its panel.
    fn update_cholesky(&mut self, s: usize) {
        let a = &self.a;
        let (b, w, m) = (a.begin[s], a.width(s), a.nrows(s));
        for i in 0..w {
            self.pos[b + i] = i;
        }
        for (k, &r) in a.below(s).iter().enumerate() {
            self.pos[r] = w + k;
        }
        let (l_lo, lv) = self.values.split_at_mut(self.valp[s]);
        for &[u, p0, p1] in &self.desc[self.dptr[s]..self.dptr[s + 1]] {
            let (u, p0, p1) = (u as usize, p0 as usize, p1 as usize);
            let (wu, mu) = (a.width(u), a.nrows(u));
            let rows = a.below(u);
            let below = rows.len();
            let lu = &l_lo[self.valp[u]..][..wu * mu];
            let (nr, nc) = (below - p0, p1 - p0);
            let col = |jj: usize| rows[p0 + jj] - b;
            if wu * nr * nc < SMALL_UPDATE {
                for jj in 0..nc {
                    let j = col(jj);
                    for ii in jj..nr {
                        let r = self.pos[rows[p0 + ii]];
                        let mut sl = F::zero();
                        for k in 0..wu {
                            let lk = &lu[k * mu + wu + p0..];
                            sl += lk[ii] * Scalar::conj(lk[jj]);
                        }
                        lv[j * m + r] -= sl;
                    }
                }
                continue;
            }
            let lref = MatRef::from_column_major_slice_with_stride(&lu[wu..], below, wu, mu);
            self.prod.resize(nr * nc, F::zero());
            let prod = MatMut::from_column_major_slice_mut(&mut self.prod[..], nr, nc);
            matmul(
                prod,
                Accum::Replace,
                lref.subrows(p0, nr),
                lref.subrows(p0, nc).adjoint(),
                F::one(),
                Par::Seq,
            );
            for jj in 0..nc {
                let j = col(jj);
                let pc = &self.prod[jj * nr..][..nr];
                // Rows are sorted, so the lower triangle starts at jj.
                for (ii, &v) in pc.iter().enumerate().skip(jj) {
                    lv[j * m + self.pos[rows[p0 + ii]]] -= v;
                }
            }
        }
    }

    /// Factors the diagonal block of supernode `s` by Cholesky and solves for the rows below;
    /// the offset of a pivot that is not positive.
    fn factor_diagonal_cholesky(&mut self, s: usize) -> std::result::Result<(), usize> {
        let a = &self.a;
        let (b, w, m) = (a.begin[s], a.width(s), a.nrows(s));
        let lp = &mut self.values[self.valp[s]..][..w * m];
        let blk = &mut self.block[..w * w];
        for j in 0..w {
            blk[j * w + j..(j + 1) * w].copy_from_slice(&lp[j * m + j..j * m + w]);
        }
        let mut f = MatMut::from_column_major_slice_mut(blk, w, w);
        llt_in_place(f.rb_mut())?;
        for j in 0..w {
            for i in j..w {
                lp[j * m + i] = f[(i, j)];
            }
            self.inv_diag[b + j] = F::one() / f[(j, j)];
        }
        if m > w {
            // X L^H = B, so conj(L) X^T = B^T.
            let lo = MatMut::from_column_major_slice_with_stride_mut(&mut lp[w..], m - w, w, m);
            solve_lower_triangular_in_place(f.rb().conjugate(), lo.transpose_mut(), Par::Seq);
        }
        Ok(())
    }

    /// Subtracts `L_u D_u L_u^T` of the descendants of supernode `s` from its panel.
    fn update_ldl(&mut self, s: usize) {
        let a = &self.a;
        let (b, w, m) = (a.begin[s], a.width(s), a.nrows(s));
        for i in 0..w {
            self.pos[b + i] = i;
        }
        for (k, &r) in a.below(s).iter().enumerate() {
            self.pos[r] = w + k;
        }
        let (l_lo, lv) = self.values.split_at_mut(self.valp[s]);
        for &[u, p0, p1] in &self.desc[self.dptr[s]..self.dptr[s + 1]] {
            let (u, p0, p1) = (u as usize, p0 as usize, p1 as usize);
            let (wu, mu) = (a.width(u), a.nrows(u));
            let rows = a.below(u);
            let below = rows.len();
            let lu = &l_lo[self.valp[u]..][..wu * mu];
            let (nr, nc) = (below - p0, p1 - p0);
            let col = |jj: usize| rows[p0 + jj] - b;
            if wu * nr * nc < SMALL_UPDATE {
                for jj in 0..nc {
                    let j = col(jj);
                    for ii in jj..nr {
                        let r = self.pos[rows[p0 + ii]];
                        let mut sl = F::zero();
                        for k in 0..wu {
                            let lk = &lu[k * mu + wu + p0..];
                            sl += lk[ii] * lu[k * mu + k] * lk[jj];
                        }
                        lv[j * m + r] -= sl;
                    }
                }
                continue;
            }
            // The rows of the columns, scaled by D.
            self.scaled.resize(nc * wu, F::zero());
            for k in 0..wu {
                let d = lu[k * mu + k];
                let lk = &lu[k * mu + wu + p0..][..nc];
                for (o, &l) in self.scaled[k * nc..][..nc].iter_mut().zip(lk) {
                    *o = l * d;
                }
            }
            let lref = MatRef::from_column_major_slice_with_stride(&lu[wu..], below, wu, mu);
            let sref = MatRef::from_column_major_slice(&self.scaled[..nc * wu], nc, wu);
            self.prod.resize(nr * nc, F::zero());
            let prod = MatMut::from_column_major_slice_mut(&mut self.prod[..], nr, nc);
            matmul(
                prod,
                Accum::Replace,
                lref.subrows(p0, nr),
                sref.transpose(),
                F::one(),
                Par::Seq,
            );
            for jj in 0..nc {
                let j = col(jj);
                let pc = &self.prod[jj * nr..][..nr];
                for (ii, &v) in pc.iter().enumerate().skip(jj) {
                    lv[j * m + self.pos[rows[p0 + ii]]] -= v;
                }
            }
        }
    }

    /// Factors the diagonal block of supernode `s` as `L D L^T` and solves for the rows below.
    fn factor_diagonal_ldl(&mut self, s: usize, tau: f64) {
        let a = &self.a;
        let (b, w, m) = (a.begin[s], a.width(s), a.nrows(s));
        let lp = &mut self.values[self.valp[s]..][..w * m];
        let blk = &mut self.block[..w * w];
        for j in 0..w {
            blk[j * w + j..(j + 1) * w].copy_from_slice(&lp[j * m + j..j * m + w]);
        }
        let mut f = MatMut::from_column_major_slice_mut(blk, w, w);
        self.perturbed += ldlt_in_place(f.rb_mut(), tau);
        for j in 0..w {
            for i in j..w {
                lp[j * m + i] = f[(i, j)];
            }
            self.inv_diag[b + j] = F::one() / f[(j, j)];
        }
        if m > w {
            // X D L^T = B: solve X' L^T = B, then scale the columns by 1/D.
            let mut lo = MatMut::from_column_major_slice_with_stride_mut(&mut lp[w..], m - w, w, m);
            solve_unit_lower_triangular_in_place(f.rb(), lo.rb_mut().transpose_mut(), Par::Seq);
            for j in 0..w {
                let inv = self.inv_diag[b + j];
                for i in 0..m - w {
                    lo[(i, j)] *= inv;
                }
            }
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
        if self.ldl {
            // A = L D L^T = A^T.
            for (zi, &old) in z.iter_mut().zip(&self.a.fwd) {
                *zi = x[old].cast();
            }
            self.forward(0, true, z, t);
            for (zi, &d) in z.iter_mut().zip(&self.inv_diag) {
                *zi *= d;
            }
            self.backward::<false>(0, true, z, t);
            for (zi, &old) in z.iter().zip(&self.a.fwd) {
                y[old] = zi.cast();
            }
            return;
        }
        if !self.lu {
            // A = L L^H; A^T = conj(A), so A^T y = x is A conj(y) = conj(x).
            let c = |v: F| if transpose { Scalar::conj(v) } else { v };
            for (zi, &old) in z.iter_mut().zip(&self.a.fwd) {
                *zi = c(x[old].cast());
            }
            self.forward(0, false, z, t);
            self.backward::<true>(0, false, z, t);
            for (zi, &old) in z.iter().zip(&self.a.fwd) {
                y[old] = c(*zi).cast();
            }
            return;
        }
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
        self.backward::<false>(upper, transpose, z, t);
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
            if w <= NARROW {
                // No buffer: the rows below are updated in place.
                let below = a.below(s);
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
                    for (&r, &l) in below.iter().zip(&col[w..]) {
                        z[r] -= l * zj;
                    }
                }
                continue;
            }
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

    /// Solves with the transpose of the lower triangle of the panels at `base` (with `CONJ`, its
    /// conjugate transpose): row sweeps.
    fn backward<const CONJ: bool>(&self, base: usize, unit: bool, z: &mut [F], t: &mut Vec<F>) {
        let c = |v: F| if CONJ { Scalar::conj(v) } else { v };
        let a = &self.a;
        for s in (0..a.n_supernodes()).rev() {
            let (b, w, m) = (a.begin[s], a.width(s), a.nrows(s));
            let p = &self.values[base + self.valp[s]..][..w * m];
            if w <= NARROW {
                let below = a.below(s);
                for j in (0..w).rev() {
                    let col = &p[j * m..][..m];
                    let mut sum = z[b + j];
                    for (i, &l) in col.iter().enumerate().take(w).skip(j + 1) {
                        sum -= c(l) * z[b + i];
                    }
                    for (&r, &l) in below.iter().zip(&col[w..]) {
                        sum -= c(l) * z[r];
                    }
                    z[b + j] = if unit {
                        sum
                    } else {
                        sum * c(self.inv_diag[b + j])
                    };
                }
                continue;
            }
            t.clear();
            t.extend(a.below(s).iter().map(|&r| z[r]));
            for j in (0..w).rev() {
                let col = &p[j * m..][..m];
                let mut sum = z[b + j];
                for (i, &l) in col.iter().enumerate().take(w).skip(j + 1) {
                    sum -= c(l) * z[b + i];
                }
                sum -= dot::<F, CONJ>(&col[w..], t);
                z[b + j] = if unit {
                    sum
                } else {
                    sum * c(self.inv_diag[b + j])
                };
            }
        }
    }
}

/// Supernodes this narrow or narrower solve without the gather buffer.
const NARROW: usize = 4;

/// `sum l_i x_i` (with `CONJ`, over `conj(l_i)`) in eight partial sums, which vectorize.
#[inline]
fn dot<F: Scalar, const CONJ: bool>(l: &[F], x: &[F]) -> F {
    let c = |v: F| if CONJ { Scalar::conj(v) } else { v };
    let mut acc = [F::zero(); 8];
    let (lc, xc) = (l.chunks_exact(8), x[..l.len()].chunks_exact(8));
    let (lr, xr) = (lc.remainder(), xc.remainder());
    for (lk, xk) in lc.zip(xc) {
        for k in 0..8 {
            acc[k] += c(lk[k]) * xk[k];
        }
    }
    for (k, (&lv, &xv)) in lr.iter().zip(xr).enumerate() {
        acc[k] += c(lv) * xv;
    }
    let (a, b) = acc.split_at(4);
    (a[0] + b[0] + (a[2] + b[2])) + (a[1] + b[1] + (a[3] + b[3]))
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

/// Dense `L D L^T` in place (no conjugation) of the lower triangle, L unit with D on the
/// diagonal, pivots raised to `tau`; the pivots raised.
fn ldlt_in_place<F: Scalar + ComplexField>(mut f: MatMut<'_, F>, tau: f64) -> usize {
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
                let ljd = f[(j, k)] * d;
                for i in j..w {
                    f[(i, j)] = f[(i, j)] - f[(i, k)] * ljd;
                }
            }
        }
        if k1 < w {
            let nb = k1 - k0;
            let rows = w - k1;
            let mut scaled = vec![F::zero(); rows * nb];
            for k in 0..nb {
                let d = f[(k0 + k, k0 + k)];
                for i in 0..rows {
                    scaled[k * rows + i] = f[(k1 + i, k0 + k)] * d;
                }
            }
            let (_, _, bl, br) = f.rb_mut().split_at_mut(k1, k1);
            let l21 = bl.rb().subcols(k0, nb);
            let sref = MatRef::from_column_major_slice(&scaled, rows, nb);
            matmul(br, Accum::Add, l21, sref.transpose(), -F::one(), Par::Seq);
        }
    }
    raised
}

/// Dense `L L^H` in place, read from and written to the lower triangle; the offset of a pivot
/// that is not positive.
fn llt_in_place<F: Scalar + ComplexField>(mut f: MatMut<'_, F>) -> std::result::Result<(), usize> {
    let w = f.nrows();
    for k0 in (0..w).step_by(BLOCK) {
        let k1 = (k0 + BLOCK).min(w);
        for k in k0..k1 {
            let d = Scalar::re(f[(k, k)]).to_f64();
            // NaN fails too.
            if d.is_nan() || d <= 0.0 {
                return Err(k);
            }
            let l = d.sqrt();
            f[(k, k)] = F::from_parts(l, 0.0);
            let inv = F::from_parts(1.0 / l, 0.0);
            for i in k + 1..w {
                f[(i, k)] *= inv;
            }
            for j in k + 1..k1 {
                let ljk = Scalar::conj(f[(j, k)]);
                for i in j..w {
                    f[(i, j)] = f[(i, j)] - f[(i, k)] * ljk;
                }
            }
        }
        if k1 < w {
            let (_, _, bl, br) = f.rb_mut().split_at_mut(k1, k1);
            let l21 = bl.rb().subcols(k0, k1 - k0);
            matmul(br, Accum::Add, l21, l21.adjoint(), -F::one(), Par::Seq);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_pivots_are_raised() {
        // [[0, 1], [1, 0]]: the first pivot is zero in either order.
        let mut lu = Supernodal::<f64>::new(2, &[0, 2, 4], &[0, 1, 0, 1], 1, true, false).unwrap();
        lu.factor(&[0.0, 1.0, 1.0, 0.0]).unwrap();
        assert!(lu.perturbed() > 0);
        let (mut y, mut z, mut t) = (vec![0.0; 2], vec![0.0; 2], Vec::new());
        lu.solve(&[1.0, 2.0], &mut y, false, &mut z, &mut t);
        assert!(y.iter().all(|v| v.is_finite()));
    }
}
