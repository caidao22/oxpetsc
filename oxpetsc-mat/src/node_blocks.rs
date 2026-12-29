//! Nodes of a matrix and the inverses of its diagonal node blocks, for point-block smoothers.

use crate::CsrMat;
use oxpetsc_core::{RealScalar, Result, Scalar, ensure, log};
use oxpetsc_vec::Vector;
use std::sync::OnceLock;

/// Runs of rows longer than this are split into nodes of this size.
const MAX_NODE: usize = 32;

impl<T: Scalar> CsrMat<T> {
    /// The nodes: runs of consecutive owned rows with the same columns, such as the components
    /// of a grid point, at most 32 rows each. Node `n` holds the local rows `ptr[n]..ptr[n + 1]`.
    pub fn nodes(&self) -> Vec<usize> {
        let same = self.same_rows(true).1;
        let n = self.rows().local_size();
        let mut ptr = vec![0];
        for (i, &s) in same.iter().enumerate().skip(1) {
            if !s || i - ptr.last().expect("starts at 0") == MAX_NODE {
                ptr.push(i);
            }
        }
        if n > 0 {
            ptr.push(n);
        }
        ptr
    }

    /// Whether some node has several rows ([`CsrMat::nodes`]), without copying a matrix from
    /// CUDA memory.
    pub fn has_node_blocks(&self) -> bool {
        self.same_rows(false).0 > 0
    }

    /// The number of rows (after the first) with the columns of the row before, and with
    /// `flags`, whether each row does.
    fn same_rows(&self, flags: bool) -> (usize, Vec<bool>) {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.comm().device().cuda().filter(|_| !self.on_host()) {
            let (copy, parts) = self.device_parts();
            let (count, f) = copy
                .same_rows(cuda, &parts, flags)
                .unwrap_or_else(|e| panic!("comparing rows in CUDA memory failed: {e}"));
            return (count, f.into_iter().map(|v| v != 0).collect());
        }
        let (d, o) = (self.diag_block(), self.offd_block());
        let n = d.nrows();
        let same: Vec<bool> = (0..n)
            .map(|i| i > 0 && d.row(i).0 == d.row(i - 1).0 && o.row(i).0 == o.row(i - 1).0)
            .collect();
        let count = same.iter().filter(|&&s| s).count();
        (count, if flags { same } else { Vec::new() })
    }
}

/// The inverses of the diagonal blocks of a matrix's nodes ([`CsrMat::nodes`]), the diagonal
/// of point-block Jacobi and Gauss-Seidel. A singular block is replaced by the inverse of its
/// diagonal, with 1 for zero entries, as point Jacobi does.
#[derive(Clone, Debug)]
pub struct NodeBlocks<T> {
    ptr: Vec<usize>,
    // Where each node's inverse starts in `inverse`, row-major, and the total.
    offset: Vec<usize>,
    entries: usize,
    // In host memory; copied from the device when the inverses were formed there.
    inverse: OnceLock<Vec<T>>,
    #[cfg(feature = "cuda")]
    device: crate::cuda::DeviceBlocks<T>,
}

impl<T: Scalar> NodeBlocks<T> {
    /// Inverts the diagonal node blocks of the square matrix `a`, in CUDA memory if its
    /// communicator has a CUDA device.
    pub fn new(a: &CsrMat<T>) -> Self {
        Self::with_nodes(a, a.nodes())
    }

    /// One-row nodes: the inverted diagonal, as [`NodeBlocks::new`] forms it.
    #[cfg(feature = "cuda")]
    pub(crate) fn pointwise(a: &CsrMat<T>) -> Self {
        Self::with_nodes(a, (0..=a.rows().local_size()).collect())
    }

    fn with_nodes(a: &CsrMat<T>, ptr: Vec<usize>) -> Self {
        let mut offset = Vec::with_capacity(ptr.len());
        let mut entries = 0;
        for w in ptr.windows(2) {
            offset.push(entries);
            entries += (w[1] - w[0]) * (w[1] - w[0]);
        }
        #[cfg(feature = "cuda")]
        if let Some(cuda) = (a.comm().device().cuda())
            .filter(|_| matches!(oxpetsc_vec::cuda::suffix::<T>(), Some('s' | 'd')))
        {
            let (copy, parts) = a.device_parts();
            let device = copy
                .node_blocks(cuda, &parts, &ptr, &offset, entries)
                .unwrap_or_else(|e| panic!("inverting node blocks in CUDA memory failed: {e}"));
            return NodeBlocks {
                ptr,
                offset,
                entries,
                inverse: OnceLock::new(),
                device,
            };
        }
        let d = a.diag_block();
        let mut inverse = Vec::with_capacity(entries);
        let mut block = Vec::new();
        for w in ptr.windows(2) {
            let (lo, hi) = (w[0], w[1]);
            let k = hi - lo;
            block.clear();
            block.resize(k * k, T::zero());
            for i in lo..hi {
                let (cols, vals) = d.row(i);
                let first = cols.partition_point(|&c| (c as usize) < lo);
                for (&c, &v) in cols[first..].iter().zip(&vals[first..]) {
                    if c as usize >= hi {
                        break;
                    }
                    block[(i - lo) * k + c as usize - lo] = v;
                }
            }
            if !invert(&mut block, k) {
                block.clear();
                block.resize(k * k, T::zero());
                for (j, i) in (lo..hi).enumerate() {
                    let (cols, vals) = d.row(i);
                    let v = cols.binary_search(&(i as _)).map_or(T::zero(), |p| vals[p]);
                    block[j * k + j] = if v == T::zero() {
                        T::one()
                    } else {
                        T::one() / v
                    };
                }
            }
            inverse.extend_from_slice(&block);
        }
        NodeBlocks {
            ptr,
            offset,
            entries,
            inverse: OnceLock::from(inverse),
            #[cfg(feature = "cuda")]
            device: Default::default(),
        }
    }

    /// The inverses in host memory, copied from the device if formed there.
    fn host_inverse(&self) -> &[T] {
        self.inverse.get_or_init(|| {
            #[cfg(feature = "cuda")]
            return self
                .device
                .download(self.entries)
                .unwrap_or_else(|e| panic!("copying node blocks from CUDA memory failed: {e}"));
            #[cfg(not(feature = "cuda"))]
            unreachable!("without CUDA, the inverses are formed in host memory")
        })
    }

    /// Runs `f` with the device addresses of the node offsets (`LocalIndex`, one per node plus
    /// one), where each inverse starts (`u64`), and the row-major inverses, copied to CUDA
    /// memory first if needed.
    ///
    /// # Errors
    ///
    /// - `Unsupported` if `T` has no CUDA kernels.
    /// - Errors of `f`, and `Device` if a copy fails.
    #[cfg(feature = "cuda")]
    pub fn with_device_blocks<R>(
        &self,
        cuda: &std::sync::Arc<oxpetsc_core::cuda::Cuda>,
        f: impl FnOnce(u64, u64, u64) -> Result<R>,
    ) -> Result<R> {
        let d = self
            .device
            .get(cuda, &self.ptr, &self.offset, || self.host_inverse())?;
        f(d.0, d.1, d.2)
    }

    /// The nodes, as [`CsrMat::nodes`].
    pub fn nodes(&self) -> &[usize] {
        &self.ptr
    }

    /// Whether every node has one row, so the blocks are the diagonal.
    pub fn is_pointwise(&self) -> bool {
        self.entries == self.offset.len()
    }

    /// The inverse of node `n`'s block, row-major.
    pub fn inverse(&self, n: usize) -> &[T] {
        let k = self.ptr[n + 1] - self.ptr[n];
        &self.host_inverse()[self.offset[n]..self.offset[n] + k * k]
    }

    /// `y = D^-1 x` on the owned rows, with `D` the block diagonal.
    pub fn apply(&self, x: &[T], y: &mut [T]) {
        for n in 0..self.offset.len() {
            let (lo, hi) = (self.ptr[n], self.ptr[n + 1]);
            multiply(self.inverse(n), &x[lo..hi], &mut y[lo..hi]);
        }
        log::add_flops(2.0 * self.entries as f64);
    }

    /// `y = D^-1 x` on the owned rows of vectors in host or CUDA memory. The blocks are copied
    /// to the device on first use there.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the vectors do not have one entry per row of the blocks.
    /// - `Unsupported` if the vectors are in CUDA memory and `T` has no CUDA kernels.
    /// - `Device` if a copy or kernel fails.
    #[track_caller]
    pub fn apply_vector(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let n = self.ptr.last().copied().unwrap_or(0);
        ensure!(
            x.layout().local_size() == n && y.layout().local_size() == n,
            Incompatible,
            "the vectors need {n} local entries"
        );
        #[cfg(feature = "cuda")]
        if let Some(cuda) = x.comm().device().cuda() {
            self.device
                .apply(cuda, &self.ptr, &self.offset, || self.host_inverse(), x, y)?;
            log::add_flops(2.0 * self.entries as f64);
            return Ok(());
        }
        self.apply(x.cpu()?, y.cpu_mut()?);
        Ok(())
    }
}

/// `y = b x` for a `k` by `k` row-major `b`, `k` the length of `x`.
pub(crate) fn multiply<T: Scalar>(b: &[T], x: &[T], y: &mut [T]) {
    let k = x.len();
    for (r, yr) in y.iter_mut().enumerate() {
        let mut sum = T::zero();
        for (s, &xs) in x.iter().enumerate() {
            sum += b[r * k + s] * xs;
        }
        *yr = sum;
    }
}

/// Inverts the `k` by `k` row-major `a` in place by Gauss-Jordan elimination with partial
/// pivoting; false, with `a` destroyed, if a pivot is below 1e-14 of the largest entry.
fn invert<T: Scalar>(a: &mut [T], k: usize) -> bool {
    let scale = a.iter().map(|v| v.abs().to_f64()).fold(0.0, f64::max);
    if scale == 0.0 {
        return false;
    }
    let mut swaps = vec![0; k];
    for c in 0..k {
        let p = (c..k)
            .max_by(|&i, &j| {
                a[i * k + c]
                    .abs()
                    .to_f64()
                    .total_cmp(&a[j * k + c].abs().to_f64())
            })
            .expect("rows remain");
        if a[p * k + c].abs().to_f64() <= 1e-14 * scale {
            return false;
        }
        swaps[c] = p;
        if p != c {
            for j in 0..k {
                a.swap(p * k + j, c * k + j);
            }
        }
        let inv = T::one() / a[c * k + c];
        a[c * k + c] = T::one();
        for j in 0..k {
            a[c * k + j] *= inv;
        }
        for i in (0..k).filter(|&i| i != c) {
            let f = a[i * k + c];
            if f != T::zero() {
                a[i * k + c] = T::zero();
                for j in 0..k {
                    let v = a[c * k + j];
                    a[i * k + j] -= f * v;
                }
            }
        }
    }
    // This is the inverse of the row-swapped matrix; its columns swap back in reverse order.
    for c in (0..k).rev() {
        if swaps[c] != c {
            for i in 0..k {
                a.swap(i * k + c, i * k + swaps[c]);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MatBuilder;
    use oxpetsc_core::{Comm, Result};
    use oxpetsc_vec::Layout;

    #[test]
    fn inverse_with_pivoting() {
        // Needs a row swap: the first pivot is zero.
        let mut a = [0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0];
        let orig = a;
        assert!(invert(&mut a, 3));
        for i in 0..3 {
            for j in 0..3 {
                let v: f64 = (0..3).map(|l| orig[i * 3 + l] * a[l * 3 + j]).sum();
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
        assert!(!invert(&mut [1.0, 2.0, 2.0, 4.0], 2));
    }

    #[test]
    fn nodes_and_blocks() -> Result<()> {
        // Two nodes of two rows (the second couples to row 4 too), then a lone row.
        let l = Layout::from_global(&Comm::serial(), 5)?;
        let mut m = MatBuilder::square(&l);
        for (i, j, v) in [
            (0, 0, 2.0),
            (0, 1, 1.0),
            (1, 0, 1.0),
            (1, 1, 3.0),
            (0, 2, -1.0),
            (1, 2, -1.0),
            (0, 3, 0.0),
            (1, 3, 0.0),
            (2, 2, 4.0),
            (2, 3, 1.0),
            (3, 2, 1.0),
            (3, 3, 4.0),
            (2, 0, -1.0),
            (2, 1, 0.0),
            (3, 0, 0.0),
            (3, 1, -1.0),
            (2, 4, 0.0),
            (3, 4, 0.0),
            (4, 4, 5.0),
        ] {
            m.insert(i, j, v)?;
        }
        let a = m.assemble()?;
        assert_eq!(a.nodes(), [0, 2, 4, 5]);
        let blocks = NodeBlocks::new(&a);
        assert!(!blocks.is_pointwise());
        let mut y = [0.0; 5];
        blocks.apply(&[2.0, 1.0, 4.0, 1.0, 5.0], &mut y);
        // [2 1; 1 3] y = [2; 1] gives y = [1; 0]; [4 1; 1 4] y = [4; 1] gives [1; 0].
        for (got, want) in y.iter().zip([1.0, 0.0, 1.0, 0.0, 1.0]) {
            assert!((got - want).abs() < 1e-14);
        }
        Ok(())
    }
}
