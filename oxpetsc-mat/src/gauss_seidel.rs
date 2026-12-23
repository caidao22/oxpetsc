//! Symmetric Gauss-Seidel sweeps local to each process.

use crate::node_blocks::multiply;
use crate::{Csr, CsrMat, NodeBlocks};
use oxpetsc_core::{ReduceOp, Result, Scalar, ensure, log, log_event};
use oxpetsc_vec::Vector;
#[cfg(feature = "cuda")]
use {oxpetsc_core::LocalIndex, oxpetsc_vec::cuda::DeviceArray, std::sync::Arc};

/// Symmetric Gauss-Seidel sweeps on each process's diagonal block, a forward then a backward
/// sweep, with the off-process values of `x` updated between sweeps (PETSc's `MatSOR` with
/// `SOR_LOCAL_SYMMETRIC_SWEEP` and relaxation 1). Holds the inverted diagonal of the matrix it
/// was built from, or its inverted node blocks ([`GaussSeidel::with_node_blocks`]).
///
/// In CUDA memory the sweeps are multicolor: nodes coupled in the diagonal block get different
/// colors, and each color updates at once, forward through the colors and back. The order
/// differs from the host's, so iteration counts may too. There a zero diagonal entry is
/// replaced by one, as point Jacobi does, instead of failing.
#[derive(Debug)]
pub struct GaussSeidel<T: Scalar> {
    // The position of each row's diagonal entry, and its inverse.
    diag: Vec<usize>,
    idiag: Vec<T>,
    // Point-block sweeps: the inverted node blocks.
    blocks: Option<NodeBlocks<T>>,
    // Built by `with_node_blocks`.
    node_blocks: bool,
    id: u64,
    state: u64,
    #[cfg(feature = "cuda")]
    device: Option<Box<DeviceSweeps<T>>>,
}

/// The node blocks, coloring, and values in color order of multicolor sweeps in CUDA memory.
#[cfg(feature = "cuda")]
#[derive(Debug)]
struct DeviceSweeps<T: Scalar> {
    blocks: NodeBlocks<T>,
    colors: Arc<Colors>,
    values: DeviceArray<T>,
}

/// For the matrix pattern and nodes of `key`: the nodes of color `c` at
/// `order[ptr[c]..ptr[c + 1]]`, increasing, and the local rows in that order (node `order[t]`'s
/// first at `prow[t]`), both blocks' entries in each, off-diagonal columns after the `n` local
/// ones; entry `k` is the blocks' entry `src[k]` (the off-diagonal block's after the diagonal's).
/// Each color's sweep then reads only its own rows.
#[cfg(feature = "cuda")]
#[derive(Debug)]
struct Colors {
    key: (u64, u64, usize, bool),
    order: DeviceArray<LocalIndex>,
    ptr: Vec<usize>,
    prow: DeviceArray<LocalIndex>,
    rowptr: DeviceArray<LocalIndex>,
    cols: DeviceArray<LocalIndex>,
    src: DeviceArray<u64>,
}

#[cfg(feature = "cuda")]
impl Colors {
    /// Colors the nodes `ptr` of `a` and orders its rows by color.
    fn new<T: Scalar>(
        cuda: &Arc<oxpetsc_core::cuda::Cuda>,
        a: &CsrMat<T>,
        ptr: &[usize],
        key: (u64, u64, usize, bool),
    ) -> Result<Self> {
        let (d, o) = (a.diag_block(), a.offd_block());
        let (order, cptr) = color_nodes(d, ptr);
        let (n, nd) = (d.nrows(), d.nnz());
        let mut prow = Vec::with_capacity(order.len());
        let mut rowptr = Vec::with_capacity(n + 1);
        let mut cols = Vec::with_capacity(d.nnz() + o.nnz());
        let mut src = Vec::with_capacity(d.nnz() + o.nnz());
        rowptr.push(0);
        for &u in &order {
            prow.push((rowptr.len() - 1) as LocalIndex);
            for i in ptr[u]..ptr[u + 1] {
                for k in d.rowptr()[i]..d.rowptr()[i + 1] {
                    cols.push(d.col_indices()[k]);
                    src.push(k as u64);
                }
                for k in o.rowptr()[i]..o.rowptr()[i + 1] {
                    cols.push(n as LocalIndex + o.col_indices()[k]);
                    src.push((nd + k) as u64);
                }
                rowptr.push(cols.len() as LocalIndex);
            }
        }
        let order: Vec<LocalIndex> = order.into_iter().map(|u| u as LocalIndex).collect();
        Ok(Colors {
            key,
            order: DeviceArray::from_host(cuda, &order)?,
            ptr: cptr,
            prow: DeviceArray::from_host(cuda, &prow)?,
            rowptr: DeviceArray::from_host(cuda, &rowptr)?,
            cols: DeviceArray::from_host(cuda, &cols)?,
            src: DeviceArray::from_host(cuda, &src)?,
        })
    }
}

impl<T: Scalar> GaussSeidel<T> {
    /// Inverts the diagonal of `a`, which must be square.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `a` is not square with equal layouts.
    /// - `ZeroPivot` if a diagonal entry is missing or zero.
    #[track_caller]
    pub fn new(a: &CsrMat<T>) -> Result<Self> {
        ensure!(
            a.rows().same(a.cols()),
            Incompatible,
            "Gauss-Seidel needs a square matrix with equal row and column layouts"
        );
        #[cfg(feature = "cuda")]
        if let Some(cuda) = a.comm().device().cuda() {
            return Self::on_device(cuda, a, false, None);
        }
        let d = a.diag_block();
        let mut diag = Vec::with_capacity(d.nrows());
        let mut idiag = Vec::with_capacity(d.nrows());
        let mut bad = None;
        for (i, p) in d.diagonal_positions().into_iter().enumerate() {
            match p {
                Some(k) if d.values()[k] != T::zero() => {
                    diag.push(k);
                    idiag.push(T::one() / d.values()[k]);
                }
                _ => {
                    bad.get_or_insert(i);
                    diag.push(d.rowptr()[i]);
                    idiag.push(T::zero());
                }
            }
        }
        ensure!(
            bad.is_none(),
            ZeroPivot,
            "local row {} has a zero or missing diagonal entry",
            bad.unwrap_or(0)
        );
        Ok(GaussSeidel {
            diag,
            idiag,
            blocks: None,
            node_blocks: false,
            id: a.id(),
            state: a.state(),
            #[cfg(feature = "cuda")]
            device: None,
        })
    }

    /// Point-block Gauss-Seidel: each sweep solves for a node's rows together, with the
    /// inverse of its diagonal block ([`NodeBlocks`]). With one-row nodes on every process, as
    /// [`GaussSeidel::new`]. Collective.
    ///
    /// # Errors
    ///
    /// As [`GaussSeidel::new`] when every node has one row; else `Incompatible` if `a` is not
    /// square with equal layouts.
    #[track_caller]
    pub fn with_node_blocks(a: &CsrMat<T>) -> Result<Self> {
        ensure!(
            a.rows().same(a.cols()),
            Incompatible,
            "Gauss-Seidel needs a square matrix with equal row and column layouts"
        );
        #[cfg(feature = "cuda")]
        if let Some(cuda) = a.comm().device().cuda() {
            return Self::on_device(cuda, a, true, None);
        }
        let blocks = NodeBlocks::new(a);
        let several = u64::from(!blocks.is_pointwise());
        if a.comm().all_reduce(several, ReduceOp::Max)? == 0 {
            let mut g = Self::new(a)?;
            g.node_blocks = true;
            return Ok(g);
        }
        Ok(GaussSeidel {
            diag: Vec::new(),
            idiag: Vec::new(),
            blocks: Some(blocks),
            node_blocks: true,
            id: a.id(),
            state: a.state(),
            #[cfg(feature = "cuda")]
            device: None,
        })
    }

    /// Rebuilds for `a`, new values or a new matrix, as the constructor this was made with. In
    /// CUDA memory, keeps the coloring if `a` has the pattern it was made for. Collective.
    ///
    /// # Errors
    ///
    /// As the constructor.
    #[track_caller]
    pub fn update(&mut self, a: &CsrMat<T>) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = a.comm().device().cuda() {
            let reuse = self.device.as_ref().map(|d| d.colors.clone());
            *self = Self::on_device(cuda, a, self.node_blocks, reuse)?;
            return Ok(());
        }
        *self = if self.node_blocks {
            Self::with_node_blocks(a)?
        } else {
            Self::new(a)?
        };
        Ok(())
    }

    /// Multicolor sweeps in CUDA memory, with `reuse`'s coloring if it is for `a`'s pattern.
    #[cfg(feature = "cuda")]
    #[track_caller]
    fn on_device(
        cuda: &Arc<oxpetsc_core::cuda::Cuda>,
        a: &CsrMat<T>,
        node_blocks: bool,
        reuse: Option<Arc<Colors>>,
    ) -> Result<Self> {
        ensure!(
            a.rows().same(a.cols()),
            Incompatible,
            "Gauss-Seidel needs a square matrix with equal row and column layouts"
        );
        let blocks = if node_blocks {
            NodeBlocks::new(a)
        } else {
            NodeBlocks::pointwise(a)
        };
        let (dp, op) = a.pattern_ids();
        let key = (dp, op, blocks.nodes().len(), node_blocks);
        let colors = match reuse {
            Some(c) if c.key == key => c,
            _ => Arc::new(Colors::new(cuda, a, blocks.nodes(), key)?),
        };
        let values = DeviceArray::<T>::zeros(cuda, colors.src.len())?;
        // SAFETY: the sources index the blocks' entries, and values holds one per source.
        unsafe { a.gather_device_values(&colors.src, values.ptr())? };
        Ok(GaussSeidel {
            diag: Vec::new(),
            idiag: Vec::new(),
            blocks: None,
            node_blocks,
            id: a.id(),
            state: a.state(),
            device: Some(Box::new(DeviceSweeps {
                blocks,
                colors,
                values,
            })),
        })
    }

    /// Whether this was built by [`GaussSeidel::with_node_blocks`].
    pub fn node_blocks(&self) -> bool {
        self.node_blocks
    }

    /// The number of colors of the sweeps in CUDA memory, or `None` in host memory.
    pub fn colors(&self) -> Option<usize> {
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.device {
            return Some(d.colors.ptr.len().saturating_sub(1));
        }
        None
    }

    /// Runs `sweeps` symmetric sweeps for `a x = b`, from `x` or from zero if `zero`. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `a` is not the matrix this was built from, unchanged, or the vectors
    ///   do not have its layout.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn sweep(
        &self,
        a: &CsrMat<T>,
        b: &Vector<T>,
        x: &mut Vector<T>,
        zero: bool,
        sweeps: usize,
    ) -> Result<()> {
        ensure!(
            a.id() == self.id && a.state() == self.state,
            Incompatible,
            "Gauss-Seidel sweeps need the matrix they were set up with, unchanged"
        );
        ensure!(
            a.rows().same(b.layout()) && a.rows().same(x.layout()),
            Incompatible,
            "b and x need the layout of the matrix"
        );
        if sweeps == 0 {
            return Ok(());
        }
        let _e = log_event!("MatSOR");
        let nnz = a.block_nnz()[0] as f64;
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.device {
            let Some(cuda) = a.comm().device().cuda() else {
                oxpetsc_core::bail!(Incompatible, "the matrix's communicator has no CUDA device");
            };
            if zero {
                x.set(T::zero());
            }
            let (copy, parts) = a.device_parts();
            let fetch = a.comm().size() > 1;
            let c = &d.colors;
            d.blocks.with_device_blocks(cuda, |p, o, i| {
                let colored = crate::cuda::ColorSweep {
                    order: c.order.ptr(),
                    cptr: &c.ptr,
                    prow: c.prow.ptr(),
                    rowptr: c.rowptr.ptr(),
                    cols: c.cols.ptr(),
                    values: d.values.ptr(),
                    blocks: (p, o, i),
                    pointwise: d.blocks.is_pointwise(),
                };
                copy.gs_sweeps(cuda, parts, &colored, b, x, zero, sweeps, fetch)
            })?;
            log::add_flops(2.0 * nnz * sweeps as f64);
            return Ok(());
        }
        let n = a.rows().local_size();
        let (b, x) = (b.cpu()?, x.cpu_mut()?);
        let mut t = a.rows().buffer::<T>(n);
        let t = t.cpu_mut()?;
        let parallel = a.comm().size() > 1;
        let mut rest = sweeps;
        if zero {
            self.zero_sweep(a, b, x, t);
            rest -= 1;
        }
        if rest > 0 && parallel {
            let (offd, garray) = (a.offd_block(), a.garray());
            let mut ghosts = a.cols().buffer::<T>(garray.len());
            let mut rhs = a.rows().buffer::<T>(n);
            let rhs = rhs.cpu_mut()?;
            for _ in 0..rest {
                // rhs = b - B x, with the off-process values of x.
                let pending = a.column_sf().bcast_begin(x)?;
                let g = ghosts.cpu_mut()?;
                pending.end(g)?;
                g.iter_mut().for_each(|v| *v = -*v);
                for (i, r) in rhs.iter_mut().enumerate() {
                    let (cols, vals) = offd.row(i);
                    let mut sum = b[i];
                    for (&c, &v) in cols.iter().zip(vals) {
                        sum += v * g[c as usize];
                    }
                    *r = sum;
                }
                self.full_sweep(a, rhs, x, t);
            }
        } else {
            for _ in 0..rest {
                self.full_sweep(a, b, x, t);
            }
        }
        log::add_flops(2.0 * nnz * sweeps as f64);
        Ok(())
    }

    /// A symmetric sweep from zero, ignoring off-process values: the forward sweep saves
    /// `b - L x` in `t` for the backward one.
    fn zero_sweep(&self, a: &CsrMat<T>, b: &[T], x: &mut [T], t: &mut [T]) {
        if let Some(blocks) = &self.blocks {
            return block_sweep(blocks, a, b, x, t, true);
        }
        let d = a.diag_block();
        let (ptr, cols, vals) = (d.rowptr(), d.col_indices(), d.values());
        for i in 0..self.diag.len() {
            let mut sum = b[i];
            for k in ptr[i]..self.diag[i] {
                sum -= vals[k] * x[cols[k] as usize];
            }
            t[i] = sum;
            x[i] = sum * self.idiag[i];
        }
        for i in (0..self.diag.len()).rev() {
            let mut sum = t[i];
            for k in self.diag[i] + 1..ptr[i + 1] {
                sum -= vals[k] * x[cols[k] as usize];
            }
            x[i] = sum * self.idiag[i];
        }
    }

    /// A symmetric sweep from `x` for the right side `b`.
    fn full_sweep(&self, a: &CsrMat<T>, b: &[T], x: &mut [T], t: &mut [T]) {
        if let Some(blocks) = &self.blocks {
            return block_sweep(blocks, a, b, x, t, false);
        }
        let d = a.diag_block();
        let (ptr, cols, vals) = (d.rowptr(), d.col_indices(), d.values());
        for i in 0..self.diag.len() {
            let mut sum = b[i];
            for k in ptr[i]..self.diag[i] {
                sum -= vals[k] * x[cols[k] as usize];
            }
            t[i] = sum;
            for k in self.diag[i] + 1..ptr[i + 1] {
                sum -= vals[k] * x[cols[k] as usize];
            }
            x[i] = sum * self.idiag[i];
        }
        for i in (0..self.diag.len()).rev() {
            let mut sum = t[i];
            for k in self.diag[i] + 1..ptr[i + 1] {
                sum -= vals[k] * x[cols[k] as usize];
            }
            x[i] = sum * self.idiag[i];
        }
    }
}

/// A symmetric point-block sweep, from zero (ignoring `x` above the diagonal) or from `x`; the
/// forward sweep saves `b - L x` in `t` for the backward one, `L` the blocks below the diagonal.
fn block_sweep<T: Scalar>(
    blocks: &NodeBlocks<T>,
    a: &CsrMat<T>,
    b: &[T],
    x: &mut [T],
    t: &mut [T],
    zero: bool,
) {
    let d = a.diag_block();
    let ptr = blocks.nodes();
    let mut s = Vec::new();
    for n in 0..ptr.len() - 1 {
        let (lo, hi) = (ptr[n], ptr[n + 1]);
        s.clear();
        for i in lo..hi {
            let (cols, vals) = d.row(i);
            let mut sum = b[i];
            let (mut lower, mut upper) = (T::zero(), T::zero());
            for (&c, &v) in cols.iter().zip(vals) {
                let c = c as usize;
                if c < lo {
                    lower += v * x[c];
                } else if c >= hi && !zero {
                    upper += v * x[c];
                }
            }
            sum -= lower;
            t[i] = sum;
            s.push(sum - upper);
        }
        multiply(blocks.inverse(n), &s, &mut x[lo..hi]);
    }
    for n in (0..ptr.len() - 1).rev() {
        let (lo, hi) = (ptr[n], ptr[n + 1]);
        s.clear();
        for (i, &ti) in t.iter().enumerate().take(hi).skip(lo) {
            let (cols, vals) = d.row(i);
            let mut sum = ti;
            for (&c, &v) in cols.iter().zip(vals) {
                if c as usize >= hi {
                    sum -= v * x[c as usize];
                }
            }
            s.push(sum);
        }
        multiply(blocks.inverse(n), &s, &mut x[lo..hi]);
    }
}

/// A greedy coloring of the nodes (`ptr`, rows of a node with the same columns) of the square
/// block `d`, in node order: nodes coupled either way get different colors. Returns the nodes
/// by color, increasing within each, and the color offsets.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn color_nodes<T: Scalar>(d: &Csr<T>, ptr: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let nn = ptr.len().saturating_sub(1);
    let mut node = vec![0; d.nrows()];
    for u in 0..nn {
        node[ptr[u]..ptr[u + 1]].fill(u);
    }
    // The nodes each node's first row reaches, and the transpose.
    let mut out_ptr = Vec::with_capacity(nn + 1);
    let mut out = Vec::new();
    out_ptr.push(0);
    for u in 0..nn {
        for &c in d.row(ptr[u]).0 {
            // Columns increase, so repeated nodes are adjacent.
            let v = node[c as usize];
            if v != u && out[out_ptr[u]..].last() != Some(&v) {
                out.push(v);
            }
        }
        out_ptr.push(out.len());
    }
    let mut in_ptr = vec![0; nn + 1];
    for &v in &out {
        in_ptr[v + 1] += 1;
    }
    for u in 0..nn {
        in_ptr[u + 1] += in_ptr[u];
    }
    let mut next = in_ptr.clone();
    let mut inn = vec![0; out.len()];
    for u in 0..nn {
        for &v in &out[out_ptr[u]..out_ptr[u + 1]] {
            inn[next[v]] = u;
            next[v] += 1;
        }
    }
    let mut color = vec![usize::MAX; nn];
    // seen[c] == u: color c is taken by a neighbor of u.
    let mut seen: Vec<usize> = Vec::new();
    for u in 0..nn {
        let around = out[out_ptr[u]..out_ptr[u + 1]]
            .iter()
            .chain(&inn[in_ptr[u]..in_ptr[u + 1]]);
        for &v in around {
            let c = color[v];
            if c != usize::MAX {
                if c >= seen.len() {
                    seen.resize(c + 1, usize::MAX);
                }
                seen[c] = u;
            }
        }
        color[u] = (0..)
            .find(|&c| seen.get(c) != Some(&u))
            .expect("a free color");
    }
    let colors = color.iter().max().map_or(0, |&m| m + 1);
    let mut cptr = vec![0; colors + 1];
    for &c in &color {
        cptr[c + 1] += 1;
    }
    for c in 0..colors {
        cptr[c + 1] += cptr[c];
    }
    let mut next = cptr.clone();
    let mut order = vec![0; nn];
    for (u, &c) in color.iter().enumerate() {
        order[next[c]] = u;
        next[c] += 1;
    }
    (order, cptr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MatBuilder;
    use oxpetsc_core::{Comm, ErrorKind};
    use oxpetsc_vec::Layout;

    #[test]
    fn sweeps_converge_and_match_by_hand() -> Result<()> {
        let l = Layout::from_global(&Comm::serial(), 3)?;
        let mut m = MatBuilder::square(&l);
        for i in 0..3 {
            m.add(i, i, 4.0)?;
            if i > 0 {
                m.add(i, i - 1, -1.0)?;
                m.add(i - 1, i, -1.0)?;
            }
        }
        let a = m.assemble()?;
        let gs = GaussSeidel::new(&a)?;
        let b = Vector::from_vec(&l, vec![4.0, 8.0, 4.0])?;
        let mut x = Vector::new(&l);
        // Forward: 1, 9/4, 25/16; backward from b - L x: x2 = 25/16, x1 = (8 + 1 + 25/16)/4,
        // x0 = (4 + x1)/4.
        gs.sweep(&a, &b, &mut x, true, 1)?;
        let x1 = (8.0 + 1.0 + 25.0 / 16.0) / 4.0;
        assert_eq!(x.as_slice(), [(4.0 + x1) / 4.0, x1, 25.0 / 16.0]);
        // The solution is (12, 20, 12) / 7.
        gs.sweep(&a, &b, &mut x, false, 20)?;
        for (v, w) in x
            .as_slice()
            .iter()
            .zip([12.0 / 7.0, 20.0 / 7.0, 12.0 / 7.0])
        {
            assert!((v - w).abs() < 1e-14);
        }
        // From zero and from a zero vector agree bit for bit.
        let (mut y, mut z) = (Vector::new(&l), Vector::new(&l));
        gs.sweep(&a, &b, &mut y, true, 3)?;
        gs.sweep(&a, &b, &mut z, false, 3)?;
        assert_eq!(y.as_slice(), z.as_slice());

        let mut m = MatBuilder::square(&l);
        m.add(0, 1, 1.0)?;
        let r = GaussSeidel::new(&m.assemble()?);
        assert_eq!(r.unwrap_err().kind(), ErrorKind::ZeroPivot);
        Ok(())
    }

    #[test]
    fn colorings_separate_coupled_nodes() -> Result<()> {
        // A 5-point grid colors red-black; a one-sided coupling still separates the nodes.
        let (m, n) = (4_i64, 5_i64);
        let l = Layout::from_global(&Comm::serial(), m * n)?;
        let mut b = MatBuilder::square(&l);
        for i in 0..m {
            for j in 0..n {
                let r = i * n + j;
                b.add(r, r, 4.0)?;
                for (p, q) in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] {
                    if (0..m).contains(&p) && (0..n).contains(&q) {
                        b.add(r, p * n + q, -1.0)?;
                    }
                }
            }
        }
        b.add(0, 2, 1.0)?;
        let a = b.assemble()?;
        let d = a.diag_block();
        let ptr: Vec<usize> = (0..=(m * n) as usize).collect();
        let (order, cptr) = color_nodes(d, &ptr);
        let mut color = vec![0; order.len()];
        for c in 0..cptr.len() - 1 {
            for &u in &order[cptr[c]..cptr[c + 1]] {
                color[u] = c;
            }
        }
        assert_eq!(cptr.len() - 1, 3);
        for i in 0..d.nrows() {
            for &c in d.row(i).0 {
                assert!(c as usize == i || color[c as usize] != color[i]);
            }
        }
        Ok(())
    }

    #[test]
    fn block_sweeps_solve_coupled_pairs() -> Result<()> {
        // Four points of two coupled components, the Kronecker product of the 1-D Laplacian
        // [2 -1; -1 2] stencil with [2 -1; -1 2]: nodes of two rows.
        let (points, k) = (4_i64, [[2.0, -1.0], [-1.0, 2.0]]);
        let l = Layout::from_global(&Comm::serial(), 2 * points)?;
        let mut m = MatBuilder::square(&l);
        for p in 0..points {
            for (q, w) in [(p - 1, -1.0), (p, 2.0), (p + 1, -1.0)] {
                if (0..points).contains(&q) {
                    for c in 0..2 {
                        for d in 0..2 {
                            m.add(2 * p + c, 2 * q + d, w * k[c as usize][d as usize])?;
                        }
                    }
                }
            }
        }
        let a = m.assemble()?;
        let gs = GaussSeidel::with_node_blocks(&a)?;
        assert!(gs.blocks.is_some());
        let u: Vec<f64> = (0..2 * points).map(|i| 1.0 + i as f64).collect();
        let u = Vector::from_vec(&l, u)?;
        let mut b = Vector::new(&l);
        a.mult(&u, &mut b)?;
        let mut x = Vector::new(&l);
        gs.sweep(&a, &b, &mut x, true, 60)?;
        for (v, w) in x.as_slice().iter().zip(u.as_slice()) {
            assert!((v - w).abs() < 1e-10, "{v} {w}");
        }
        // One-row nodes give point sweeps.
        let mut m = MatBuilder::square(&l);
        for i in 0..2 * points {
            m.add(i, i, 2.0)?;
        }
        assert!(
            GaussSeidel::with_node_blocks(&m.assemble()?)?
                .blocks
                .is_none()
        );
        Ok(())
    }
}
