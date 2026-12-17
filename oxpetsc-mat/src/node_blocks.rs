//! Nodes of a matrix and the inverses of its diagonal node blocks, for point-block smoothers.

use crate::CsrMat;
use oxpetsc_core::{RealScalar, Scalar, log};

/// Runs of rows longer than this are split into nodes of this size.
const MAX_NODE: usize = 32;

impl<T: Scalar> CsrMat<T> {
    /// The nodes: runs of consecutive owned rows with the same columns, such as the components
    /// of a grid point, at most 32 rows each. Node `n` holds the local rows `ptr[n]..ptr[n + 1]`.
    pub fn nodes(&self) -> Vec<usize> {
        let (d, o) = (self.diag_block(), self.offd_block());
        let n = d.nrows();
        let mut ptr = vec![0];
        for i in 1..n {
            let same = d.row(i).0 == d.row(i - 1).0 && o.row(i).0 == o.row(i - 1).0;
            if !same || i - ptr.last().expect("starts at 0") == MAX_NODE {
                ptr.push(i);
            }
        }
        if n > 0 {
            ptr.push(n);
        }
        ptr
    }
}

/// The inverses of the diagonal blocks of a matrix's nodes ([`CsrMat::nodes`]), the diagonal
/// of point-block Jacobi and Gauss-Seidel. A singular block is replaced by the inverse of its
/// diagonal, with 1 for zero entries, as point Jacobi does.
#[derive(Clone, Debug)]
pub struct NodeBlocks<T> {
    ptr: Vec<usize>,
    // Where each node's inverse starts in `inverse`, row-major.
    offset: Vec<usize>,
    inverse: Vec<T>,
}

impl<T: Scalar> NodeBlocks<T> {
    /// Inverts the diagonal node blocks of the square matrix `a`.
    pub fn new(a: &CsrMat<T>) -> Self {
        let ptr = a.nodes();
        let d = a.diag_block();
        let mut offset = Vec::with_capacity(ptr.len());
        let mut inverse = Vec::new();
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
            offset.push(inverse.len());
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
            inverse,
        }
    }

    /// The nodes, as [`CsrMat::nodes`].
    pub fn nodes(&self) -> &[usize] {
        &self.ptr
    }

    /// Whether every node has one row, so the blocks are the diagonal.
    pub fn is_pointwise(&self) -> bool {
        self.ptr.len() == self.offset.len() + 1 && self.inverse.len() == self.offset.len()
    }

    /// The inverse of node `n`'s block, row-major.
    pub fn inverse(&self, n: usize) -> &[T] {
        let k = self.ptr[n + 1] - self.ptr[n];
        &self.inverse[self.offset[n]..self.offset[n] + k * k]
    }

    /// `y = D^-1 x` on the owned rows, with `D` the block diagonal.
    pub fn apply(&self, x: &[T], y: &mut [T]) {
        for n in 0..self.offset.len() {
            let (lo, hi) = (self.ptr[n], self.ptr[n + 1]);
            multiply(self.inverse(n), &x[lo..hi], &mut y[lo..hi]);
        }
        log::add_flops(2.0 * self.inverse.len() as f64);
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
