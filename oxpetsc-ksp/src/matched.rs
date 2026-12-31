//! A local preconditioner applied to the matrix with large entries matched to the diagonal.

use crate::LocalPc;
use oxpetsc_core::{Result, Scalar};
use oxpetsc_mat::{Csr, CsrMat, Matching, weak_diagonal};
use oxpetsc_vec::{Layout, Vector};
use std::sync::{Arc, Mutex};

/// When [`Matched`] permutes rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatchingMode {
    /// Never.
    None,
    /// When a diagonal entry is missing or under a hundredth of the largest in its row, decided
    /// once per pattern, and not for preconditioners that exchange rows themselves.
    #[default]
    Auto,
    /// Always, but for preconditioners that exchange rows themselves.
    Always,
}

oxpetsc_core::option_choices!(MatchingMode {
    "none" => MatchingMode::None,
    "auto" => MatchingMode::Auto,
    "always" => MatchingMode::Always,
});

/// A diagonal entry under this fraction of the largest in its row is weak; a matching is kept
/// while its diagonal entries are not weak.
const RATIO: f64 = 1e-2;

/// Runs a local preconditioner on `B = Dr P A Dc` ([`Matching`]): a row permutation that puts
/// large entries on the diagonal, and scalings. ILU, Jacobi, and LU with static pivots, which
/// do not exchange rows, then meet no zero pivots on matrices such as saddle points.
///
/// The matching is kept while the pattern stays and its diagonal entries are not weak, so the
/// inner preconditioner keeps its analysis of `B`'s pattern. Those of two patterns are kept,
/// for solvers that alternate between a matrix and its transpose, as adjoints do.
pub struct Matched<T: Scalar> {
    inner: Box<dyn LocalPc<T>>,
    mode: MatchingMode,
    // The latest pattern first.
    slots: Vec<Slot<T>>,
    work: Mutex<Vec<T>>,
    #[cfg(feature = "cuda")]
    device: Option<OnDevice<T>>,
}

/// The matching of one pattern, or none, and the matrix it gave.
struct Slot<T: Scalar> {
    pattern: u64,
    matching: Option<Matching>,
    permuted: Option<Csr<T>>,
    row_scale: Vec<T>,
    col_scale: Vec<T>,
}

impl<T: Scalar> Slot<T> {
    /// The matching and the scalings, if the slot permutes.
    fn active(&self) -> Option<(&Matching, &Csr<T>)> {
        self.matching.as_ref().zip(self.permuted.as_ref())
    }

    fn drop_matching(&mut self) {
        self.matching = None;
        self.permuted = None;
    }
}

impl<T: Scalar> Matched<T> {
    /// Wraps `inner`.
    pub fn new(inner: Box<dyn LocalPc<T>>, mode: MatchingMode) -> Self {
        Matched {
            inner,
            mode,
            slots: Vec::new(),
            work: Mutex::new(Vec::new()),
            #[cfg(feature = "cuda")]
            device: None,
        }
    }

    /// The matching in use, if the last setup made or kept one.
    pub fn matching(&self) -> Option<&Matching> {
        self.current().map(|(m, _)| m)
    }

    fn current(&self) -> Option<(&Matching, &Csr<T>)> {
        self.slots.first().and_then(Slot::active)
    }

    /// Moves the slot of `pattern` first, made empty if new; true if new.
    fn select(&mut self, pattern: u64) -> bool {
        if let Some(p) = self.slots.iter().position(|s| s.pattern == pattern) {
            let slot = self.slots.remove(p);
            self.slots.insert(0, slot);
            return false;
        }
        self.slots.insert(
            0,
            Slot {
                pattern,
                matching: None,
                permuted: None,
                row_scale: Vec::new(),
                col_scale: Vec::new(),
            },
        );
        self.slots.truncate(2);
        true
    }

    /// Whether a setup of `pattern` goes without a matching, known without reading values.
    fn skips(&self, pattern: u64, device: bool) -> bool {
        self.mode == MatchingMode::None
            || self.inner.pivots(device)
            || (self.mode == MatchingMode::Auto
                && self
                    .slots
                    .iter()
                    .any(|s| s.pattern == pattern && s.matching.is_none()))
    }

    /// Keeps, makes, or drops the matching for `a`, and fills `B`.
    fn update(&mut self, a: &Csr<T>, device: bool) {
        let skip = self.skips(a.pattern_id(), device);
        let new = self.select(a.pattern_id());
        let auto = self.mode == MatchingMode::Auto;
        let s = &mut self.slots[0];
        if skip {
            s.drop_matching();
            return;
        }
        if let (Some(m), Some(b)) = (&s.matching, &mut s.permuted) {
            if m.holds(a, RATIO) {
                m.refresh(a, b);
                return;
            }
        } else if auto && (!new || !weak_diagonal(a, RATIO)) {
            return;
        }
        let Some(m) = Matching::new(a) else {
            // Structurally singular: the inner preconditioner reports it.
            s.drop_matching();
            return;
        };
        // Without a permutation, diagonal scalings change nothing for ILU(0) and Jacobi.
        if auto && m.is_identity() && self.inner.scale_invariant() {
            s.drop_matching();
            return;
        }
        // The same permutation keeps B's pattern, and the inner preconditioner its analysis.
        match (&s.matching, &mut s.permuted) {
            (Some(old), Some(b)) if old.rows() == m.rows() => m.refresh(a, b),
            _ => s.permuted = Some(m.apply(a)),
        }
        s.row_scale = m.row_scale().iter().map(|&x| T::from_f64(x)).collect();
        s.col_scale = m.col_scale().iter().map(|&x| T::from_f64(x)).collect();
        s.matching = Some(m);
    }
}

impl<T: Scalar> LocalPc<T> for Matched<T> {
    fn setup(&mut self, a: &Csr<T>) -> Result<()> {
        self.update(a, false);
        #[cfg(feature = "cuda")]
        {
            self.device = None;
        }
        match self.slots.first().and_then(Slot::active) {
            Some((_, b)) => self.inner.setup(b),
            None => self.inner.setup(a),
        }
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        let Some(s) = self.slots.first().filter(|s| s.active().is_some()) else {
            return self.inner.apply(x, y);
        };
        let m = s.matching.as_ref().expect("active");
        let mut w = self.work.lock().unwrap_or_else(|e| e.into_inner());
        w.clear();
        w.extend(m.rows().iter().zip(&s.row_scale).map(|(&i, &r)| r * x[i]));
        self.inner.apply(&w, y);
        for (yi, &c) in y.iter_mut().zip(&s.col_scale) {
            *yi = c * *yi;
        }
    }

    fn needs_matrix(&self) -> bool {
        self.inner.needs_matrix()
    }

    fn pivots(&self, device: bool) -> bool {
        self.inner.pivots(device)
    }

    fn setup_vectors(&mut self, layout: &Arc<Layout>) -> Result<()> {
        self.inner.setup_vectors(layout)?;
        self.prepare(layout)
    }

    fn setup_device(&mut self, a: &Csr<T>, layout: &Arc<Layout>) -> Result<()> {
        self.update(a, true);
        match self.slots.first().and_then(Slot::active) {
            Some((_, b)) => self.inner.setup_device(b, layout)?,
            None => self.inner.setup_device(a, layout)?,
        }
        self.prepare(layout)
    }

    fn setup_device_block(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        // Without a matching, the inner preconditioner reads the block in CUDA memory.
        let pattern = pmat.pattern_ids().0;
        let fresh =
            self.mode == MatchingMode::Auto && !self.slots.iter().any(|s| s.pattern == pattern);
        if self.skips(pattern, true) || (fresh && !pmat.weak_diagonal(RATIO)?) {
            // A strong diagonal on a new pattern: the slot without a matching skips it later.
            self.select(pattern);
            self.slots[0].drop_matching();
        } else {
            self.update(pmat.diag_block(), true);
        }
        match self.slots.first().and_then(Slot::active) {
            Some((_, b)) => self.inner.setup_device(b, pmat.rows())?,
            None => self.inner.setup_device_block(pmat)?,
        }
        self.prepare(pmat.rows())
    }

    fn apply_vectors(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.device {
            return d.apply(&*self.inner, x, y);
        }
        self.inner.apply_vectors(x, y)
    }
}

impl<T: Scalar> Matched<T> {
    /// Copies the permutation and scalings to CUDA memory for vectors of `layout`.
    #[cfg_attr(
        not(feature = "cuda"),
        allow(clippy::unnecessary_wraps, unused_variables)
    )]
    fn prepare(&mut self, layout: &Arc<Layout>) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.device = None;
            if let Some(s) = self.slots.first().filter(|s| s.active().is_some()) {
                let m = s.matching.as_ref().expect("active");
                self.device = Some(OnDevice::new(layout, m.rows(), &s.row_scale, &s.col_scale)?);
            }
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
use cuda::OnDevice;

#[cfg(feature = "cuda")]
mod cuda {
    use super::LocalPc;
    use oxpetsc_core::cuda::Cuda;
    use oxpetsc_core::{LocalIndex, Result, Scalar, bail};
    use oxpetsc_vec::cuda::{DeviceArray, HEADER, KernelArg, launch, suffix};
    use oxpetsc_vec::{Layout, Vector};
    use std::sync::{Arc, Mutex, OnceLock};

    const MODULE: &str = "oxpetsc_matched";

    const KERNELS: &str = r#"
#define MATCHED(S, T) \
extern "C" __global__ void mgs_##S(const T* x, const idx* p, const T* r, u64 n, T* y) { \
  LOOP(i, n) y[i] = r[i] * x[p[i]]; } \
extern "C" __global__ void msc_##S(const T* s, u64 n, T* y) { LOOP(i, n) y[i] = s[i] * y[i]; }
MATCHED(s, float)
MATCHED(d, double)
MATCHED(c, cx<float>)
MATCHED(z, cx<double>)
"#;

    fn source() -> &'static str {
        static SOURCE: OnceLock<String> = OnceLock::new();
        SOURCE.get_or_init(|| {
            let index = if size_of::<LocalIndex>() == 4 {
                "int"
            } else {
                "long long"
            };
            format!("{HEADER}typedef {index} idx;\n{KERNELS}")
        })
    }

    /// The permutation and scalings in CUDA memory, and the permuted input.
    pub(super) struct OnDevice<T: Scalar> {
        cuda: Arc<Cuda>,
        rows: DeviceArray<LocalIndex>,
        row_scale: DeviceArray<T>,
        col_scale: DeviceArray<T>,
        work: Mutex<Vector<T>>,
    }

    impl<T: Scalar> OnDevice<T> {
        pub(super) fn new(
            layout: &Arc<Layout>,
            rows: &[usize],
            row_scale: &[T],
            col_scale: &[T],
        ) -> Result<Self> {
            let Some(cuda) = layout.comm().device().cuda() else {
                bail!(Unsupported, "the layout's communicator has no CUDA device");
            };
            if suffix::<T>().is_none() {
                bail!(
                    Unsupported,
                    "matchings in CUDA memory need f32, f64, or their complex types"
                );
            }
            let rows: Vec<LocalIndex> = rows.iter().map(|&i| i as LocalIndex).collect();
            Ok(OnDevice {
                cuda: cuda.clone(),
                rows: DeviceArray::from_host(cuda, &rows)?,
                row_scale: DeviceArray::from_host(cuda, row_scale)?,
                col_scale: DeviceArray::from_host(cuda, col_scale)?,
                work: Mutex::new(Vector::new(layout)),
            })
        }

        pub(super) fn apply(
            &self,
            inner: &dyn LocalPc<T>,
            x: &Vector<T>,
            y: &mut Vector<T>,
        ) -> Result<()> {
            let s = suffix::<T>().expect("checked when made");
            let n = self.rows.len();
            let mut w = self.work.lock().unwrap_or_else(|e| e.into_inner());
            let (Some(src), Some(tmp)) = (x.device_ptr(), w.device_ptr_mut()) else {
                bail!(Unsupported, "the vectors are not in CUDA memory");
            };
            // SAFETY: x and the work vector hold n entries in CUDA memory, and the permutation's
            // indices are below n.
            unsafe {
                launch(
                    &self.cuda,
                    MODULE,
                    source(),
                    &format!("mgs_{s}"),
                    n,
                    &[
                        KernelArg::U64(src),
                        KernelArg::U64(self.rows.ptr()),
                        KernelArg::U64(self.row_scale.ptr()),
                        KernelArg::U64(n as u64),
                        KernelArg::U64(tmp),
                    ],
                )?;
            }
            inner.apply_vectors(&w, y)?;
            let Some(dst) = y.device_ptr_mut() else {
                bail!(Unsupported, "the vectors are not in CUDA memory");
            };
            // SAFETY: y holds n entries in CUDA memory.
            unsafe {
                launch(
                    &self.cuda,
                    MODULE,
                    source(),
                    &format!("msc_{s}"),
                    n,
                    &[
                        KernelArg::U64(self.col_scale.ptr()),
                        KernelArg::U64(n as u64),
                        KernelArg::U64(dst),
                    ],
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Ilu0, Jacobi};
    use oxpetsc_core::{ErrorKind, LocalIndex};

    /// A 1-D Laplacian whose even rows lose their diagonal: ILU(0) meets a zero pivot.
    fn saddle(n: usize) -> Csr<f64> {
        let mut rowptr = vec![0];
        let (mut cols, mut vals) = (Vec::new(), Vec::new());
        for i in 0..n {
            for (j, v) in [(i.wrapping_sub(1), -1.0), (i, 2.0), (i + 1, -1.5)] {
                if j < n {
                    cols.push(j as LocalIndex);
                    vals.push(if i == j && i % 2 == 0 { 0.0 } else { v });
                }
            }
            rowptr.push(cols.len());
        }
        Csr::new(n, n, rowptr, cols, vals).unwrap()
    }

    #[test]
    fn matching_rescues_ilu_and_keeps_it() -> Result<()> {
        let a = saddle(8);
        let mut plain = Ilu0::new();
        assert_eq!(plain.setup(&a).unwrap_err().kind(), ErrorKind::ZeroPivot);
        let mut pc = Matched::new(Box::new(Ilu0::new()), MatchingMode::Auto);
        pc.setup(&a)?;
        let rows = pc.matching().expect("matched").rows().to_vec();
        // The matched matrix is tridiagonal after the swaps, so ILU(0) is exact.
        let x: Vec<f64> = (0..8).map(|i| 1.0 + 0.1 * i as f64).collect();
        let mut b = vec![0.0; 8];
        a.mult(&x, &mut b)?;
        let mut y = vec![0.0; 8];
        pc.apply(&b, &mut y);
        let mut r = vec![0.0; 8];
        a.mult(&y, &mut r)?;
        let err = r
            .iter()
            .zip(&b)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-12, "{err}");
        // New values on the same pattern keep the matching.
        let mut a2 = a.clone();
        for v in a2.values_mut() {
            *v *= 1.5;
        }
        pc.setup(&a2)?;
        assert_eq!(pc.matching().unwrap().rows(), rows);
        Ok(())
    }

    #[test]
    fn an_identity_matching_is_dropped_for_ilu_but_not_when_always() -> Result<()> {
        // Weak diagonals, but only row 0 can take column 0: the matching leaves every row.
        let n = 6;
        let mut rowptr = vec![0];
        let (mut cols, mut vals) = (Vec::new(), Vec::new());
        for i in 0..n {
            if i > 0 {
                cols.push(0);
                vals.push(150.0);
            }
            cols.push(i as LocalIndex);
            vals.push(1.0);
            rowptr.push(cols.len());
        }
        let a = Csr::new(n, n, rowptr, cols, vals)?;
        let mut pc = Matched::new(Box::new(Ilu0::new()), MatchingMode::Auto);
        pc.setup(&a)?;
        assert!(pc.matching().is_none());
        let mut pc = Matched::new(Box::new(Ilu0::new()), MatchingMode::Always);
        pc.setup(&a)?;
        assert!(pc.matching().expect("always").is_identity());
        Ok(())
    }

    #[test]
    fn keeps_the_matchings_of_two_patterns() -> Result<()> {
        // A matrix and its transpose, alternately, as adjoints with recomputed steps solve.
        let a = saddle(8);
        let mut at = a.clone();
        let (rowptr, cols, vals) = at.pattern_values_mut();
        // The pattern is symmetric: entry (i, j) of the transpose is (j, i).
        for i in 0..8 {
            for e in rowptr[i]..rowptr[i + 1] {
                let (c, v) = a.row(cols[e] as usize);
                vals[e] = v[c.binary_search(&(i as LocalIndex)).unwrap()];
            }
        }
        // A clone shares the pattern identifier; the transpose needs its own.
        let at = Csr::new(8, 8, rowptr.to_vec(), cols.to_vec(), vals.to_vec())?;
        let mut pc = Matched::new(Box::new(Ilu0::new()), MatchingMode::Auto);
        pc.setup(&a)?;
        let (ma, ba) = pc
            .current()
            .map(|(m, b)| (m.clone(), b.pattern_id()))
            .unwrap();
        pc.setup(&at)?;
        let bt = pc.current().unwrap().1.pattern_id();
        assert_ne!(ba, bt);
        pc.setup(&a)?;
        let (m2, b2) = pc
            .current()
            .map(|(m, b)| (m.clone(), b.pattern_id()))
            .unwrap();
        assert_eq!((m2, b2), (ma, ba));
        pc.setup(&at)?;
        assert_eq!(pc.current().unwrap().1.pattern_id(), bt);
        Ok(())
    }

    #[test]
    fn auto_skips_strong_diagonals() -> Result<()> {
        let mut a = saddle(6);
        for (i, p) in a.diagonal_positions().into_iter().enumerate() {
            a.values_mut()[p.unwrap()] = 4.0 + i as f64;
        }
        let mut pc = Matched::new(Box::new(Jacobi::new()), MatchingMode::Auto);
        pc.setup(&a)?;
        assert!(pc.matching().is_none());
        let mut pc = Matched::new(Box::new(Jacobi::new()), MatchingMode::Always);
        pc.setup(&a)?;
        assert!(pc.matching().is_some());
        Ok(())
    }
}
