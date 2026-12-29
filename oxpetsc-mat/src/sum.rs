//! Sums of distributed sparse matrices kept with their pattern.

use crate::CsrMat;
use oxpetsc_core::{GlobalIndex, LocalIndex, ReduceOp, Result, Scalar, ensure};
use std::sync::Arc;

/// `S = X + a Y` for matrices of the same layouts, kept with the union of their patterns so
/// that new values of `X` and `Y` only recompute the values, on the device for matrices in
/// CUDA memory.
#[derive(Debug)]
pub struct Sum<T: Scalar> {
    s: Arc<CsrMat<T>>,
    // Per operand and block, the position in S's same block of each entry.
    maps: [[Vec<u64>; 2]; 2],
    patterns: [u64; 4],
    #[cfg(feature = "cuda")]
    device: Option<[[oxpetsc_vec::cuda::DeviceArray<u64>; 2]; 2]>,
}

impl<T: Scalar> Sum<T> {
    /// Forms `x + a y`. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the layouts differ.
    /// - As [`CsrMat::from_rows`].
    #[track_caller]
    pub fn new(x: &CsrMat<T>, a: T, y: &CsrMat<T>) -> Result<Self> {
        ensure!(
            x.rows().same(y.rows()) && x.cols().same(y.cols()),
            Incompatible,
            "a sum needs matrices of the same layouts"
        );
        let n = x.rows().local_size();
        let (mut rowptr, mut cols) = (vec![0], Vec::<GlobalIndex>::new());
        for i in 0..n {
            let (r, s) = (x.row(i), y.row(i));
            let (mut p, mut q) = (0, 0);
            while p < r.len() || q < s.len() {
                let take_r = q == s.len() || (p < r.len() && r[p].0 <= s[q].0);
                let take_s = p == r.len() || (q < s.len() && s[q].0 <= r[p].0);
                cols.push(if take_r { r[p].0 } else { s[q].0 });
                p += usize::from(take_r);
                q += usize::from(take_s);
            }
            rowptr.push(cols.len());
        }
        let values = vec![T::zero(); cols.len()];
        let s = CsrMat::from_rows(x.rows(), x.cols(), rowptr, cols, values)?;
        let maps = [x, y].map(|m| positions(m, &s));
        let mut sum = Sum {
            s: Arc::new(s),
            maps,
            patterns: patterns(x, y),
            #[cfg(feature = "cuda")]
            device: None,
        };
        sum.update(x, a, y)?;
        Ok(sum)
    }

    /// The sum.
    pub fn matrix(&self) -> &Arc<CsrMat<T>> {
        &self.s
    }

    /// Recomputes the sum for new values of `x` and `y`: in the same pattern while theirs
    /// stay, else formed anew. The matrix is changed in place unless it is shared, when it is
    /// copied first. Collective.
    ///
    /// # Errors
    ///
    /// As [`Sum::new`], and `Device` if a kernel in CUDA memory fails.
    #[track_caller]
    pub fn update(&mut self, x: &CsrMat<T>, a: T, y: &CsrMat<T>) -> Result<()> {
        let fits = x.rows().same(self.s.rows())
            && x.cols().same(self.s.cols())
            && patterns(x, y) == self.patterns;
        if x.comm().all_reduce(u64::from(!fits), ReduceOp::Max)? > 0 {
            *self = Sum::new(x, a, y)?;
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if let Some(cuda) =
            (x.comm().device().cuda()).filter(|_| oxpetsc_vec::cuda::suffix::<T>().is_some())
        {
            return self.update_device(&cuda.clone(), x, a, y);
        }
        let s = Arc::make_mut(&mut self.s);
        s.zero_entries();
        let (sd, so) = s.blocks_mut();
        for (m, (op, scale)) in self.maps.iter().zip([(x, T::one()), (y, a)]) {
            let src = [op.diag_block().values(), op.offd_block().values()];
            for ((dst, map), src) in [&mut *sd, &mut *so].into_iter().zip(m).zip(src) {
                let dv = dst.values_mut();
                for (&k, &v) in map.iter().zip(src) {
                    dv[k as usize] += scale * v;
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[track_caller]
    fn update_device(
        &mut self,
        cuda: &Arc<oxpetsc_core::cuda::Cuda>,
        x: &CsrMat<T>,
        a: T,
        y: &CsrMat<T>,
    ) -> Result<()> {
        use oxpetsc_vec::cuda::{DeviceArray, KernelArg, scalar_args};
        if self.device.is_none() {
            let up = |m: &[Vec<u64>; 2]| -> Result<[DeviceArray<u64>; 2]> {
                Ok([
                    DeviceArray::from_host(cuda, &m[0])?,
                    DeviceArray::from_host(cuda, &m[1])?,
                ])
            };
            self.device = Some([up(&self.maps[0])?, up(&self.maps[1])?]);
        }
        let maps = self.device.as_ref().expect("uploaded above");
        let s = Arc::make_mut(&mut self.s);
        s.with_device_values_mut(|sd, so| {
            for b in [sd, so] {
                let args = [KernelArg::U64(b.nnz as u64), KernelArg::U64(b.values)];
                // SAFETY: zero_S writes b.nnz values at b.values.
                unsafe { crate::cuda::overlap_kernel::<T>(cuda, "zero", b.nnz, &args)? };
            }
            for ((op, scale), m) in [(x, T::one()), (y, a)].into_iter().zip(maps) {
                op.with_device_blocks(|xd, xo| {
                    for ((src, dst), map) in [(xd, sd), (xo, so)].into_iter().zip(m) {
                        let [ar, ai] = scalar_args(scale);
                        let args = [
                            KernelArg::U64(src.nnz as u64),
                            KernelArg::U64(map.ptr()),
                            KernelArg::U64(src.values),
                            ar,
                            ai,
                            KernelArg::U64(dst.values),
                        ];
                        // SAFETY: addmap_S reads src.nnz values and positions, each below the
                        // entries of dst, the same block of S, whose pattern holds the
                        // operand's; within one operand the positions are distinct.
                        unsafe {
                            crate::cuda::overlap_kernel::<T>(cuda, "addmap", src.nnz, &args)?
                        };
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })
    }
}

fn patterns<T: Scalar>(x: &CsrMat<T>, y: &CsrMat<T>) -> [u64; 4] {
    let (a, b) = (x.pattern_ids(), y.pattern_ids());
    [a.0, a.1, b.0, b.1]
}

/// The position in `s`'s same block of each entry of `m`, whose pattern `s`'s holds.
fn positions<T: Scalar>(m: &CsrMat<T>, s: &CsrMat<T>) -> [Vec<u64>; 2] {
    let (md, mo) = (m.diag_block(), m.offd_block());
    let (sd, so) = (s.diag_block(), s.offd_block());
    let mut out = [Vec::with_capacity(md.nnz()), Vec::with_capacity(mo.nnz())];
    let find = |cols: &[LocalIndex], start: usize, c: LocalIndex| {
        (start
            + cols
                .binary_search(&c)
                .expect("the sum's pattern holds each operand's")) as u64
    };
    let starts = sd.rowptr().iter().zip(so.rowptr());
    for (i, (&d0, &o0)) in starts.take(md.nrows()).enumerate() {
        let (cols, _) = md.row(i);
        let (scols, _) = sd.row(i);
        out[0].extend(cols.iter().map(|&c| find(scols, d0, c)));
        let (cols, _) = mo.row(i);
        let (scols, _) = so.row(i);
        out[1].extend(cols.iter().map(|&c| {
            let g = m.garray()[c as usize];
            let local = s.garray().binary_search(&g).expect("in the sum's columns");
            find(scols, o0, local as LocalIndex)
        }));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::Sum;
    use crate::MatBuilder;
    use oxpetsc_core::{Comm, Result};
    use oxpetsc_vec::{Layout, Vector};

    #[test]
    fn sums_keep_the_union_pattern() -> Result<()> {
        let l = Layout::from_global(&Comm::serial(), 2)?;
        let build = |entries: &[(u64, u64, f64)]| -> Result<_> {
            let mut b = MatBuilder::square(&l);
            for &(i, j, v) in entries {
                b.insert(i as _, j as _, v)?;
            }
            b.assemble()
        };
        let x = build(&[(0, 0, 1.0), (1, 1, 2.0)])?;
        let mut y = build(&[(0, 1, 3.0), (1, 1, 1.0)])?;
        let mut s = Sum::new(&x, -2.0, &y)?;
        assert_eq!(s.matrix().row(0), [(0, 1.0), (1, -6.0)]);
        assert_eq!(s.matrix().row(1), [(1, 0.0)]);
        y.diagonal_scale(&Vector::from_vec(&l, vec![2.0, 1.0])?)?;
        s.update(&x, -1.0, &y)?;
        assert_eq!(s.matrix().row(0), [(0, 1.0), (1, -6.0)]);
        assert_eq!(s.matrix().row(1), [(1, 1.0)]);
        Ok(())
    }
}
