//! Reductions combined into one all-reduce (PETSc's `VecDotBegin()`, `VecNormBegin()`, and
//! `VecDotEnd()`).

use crate::vector::{dots, flops, sum_sqr};
use crate::{Layout, NormType, Vector};
use oxpetsc_core::{ReduceOp, Result, Scalar, ensure, log_event};
use std::sync::Arc;

/// Collects the local parts of several dot products and norms over vectors of one layout, and
/// combines them in one all-reduce at [`Reductions::finish`].
///
/// The results equal those of [`Vector::dot`] and [`Vector::norm`] bit for bit. Only the number
/// of messages changes. Infinity norms take a second all-reduce, since they combine by maximum.
///
/// # Examples
///
/// ```
/// use oxpetsc_core::Comm;
/// use oxpetsc_vec::{Layout, NormType, Reductions, Vector};
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let layout = Layout::from_global(&Comm::serial(), 2)?;
/// let x = Vector::<f64>::from_vec(&layout, vec![3.0, 4.0])?;
/// let y = Vector::<f64>::from_vec(&layout, vec![1.0, 2.0])?;
/// let mut r = Reductions::new(&layout);
/// let norm = r.norm(&x, NormType::Two)?;
/// let dot = r.dot(&x, &y)?;
/// let done = r.finish()?;
/// assert_eq!((done.norm(norm), done.dot(dot)), (5.0, 11.0));
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Reductions<T: Scalar> {
    layout: Arc<Layout>,
    sums: Vec<T>,
    maxes: Vec<T::Real>,
}

/// A dot product queued in [`Reductions`].
#[derive(Clone, Copy, Debug)]
pub struct PendingDot(usize);

/// A norm queued in [`Reductions`].
#[derive(Clone, Copy, Debug)]
pub struct PendingNorm {
    index: usize,
    kind: NormType,
}

/// The results of [`Reductions::finish`].
#[derive(Debug)]
pub struct Reduced<T: Scalar> {
    sums: Vec<T>,
    maxes: Vec<T::Real>,
}

impl<T: Scalar> Reductions<T> {
    /// Starts an empty set of reductions over vectors with the given layout.
    pub fn new(layout: &Arc<Layout>) -> Self {
        Reductions {
            layout: layout.clone(),
            sums: Vec::new(),
            maxes: Vec::new(),
        }
    }

    #[track_caller]
    fn check(&self, x: &Vector<T>) -> Result<()> {
        ensure!(
            x.layout().same(&self.layout),
            Incompatible,
            "the vector does not have the layout of the reductions"
        );
        Ok(())
    }

    /// Queues the inner product `sum_i x[i] * conj(y[i])`, as [`Vector::dot`].
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` or `y` has a different layout.
    #[track_caller]
    pub fn dot(&mut self, x: &Vector<T>, y: &Vector<T>) -> Result<PendingDot> {
        self.check(x)?;
        self.check(y)?;
        let _e = log_event!("VecReduceArith");
        let [local] = dots(x.cpu()?, [y.cpu()?]);
        flops((2 * x.cpu()?.len()).saturating_sub(1));
        self.sums.push(local);
        Ok(PendingDot(self.sums.len() - 1))
    }

    /// Queues a norm, as [`Vector::norm`].
    ///
    /// # Errors
    ///
    /// `Incompatible` if `x` has a different layout.
    #[track_caller]
    pub fn norm(&mut self, x: &Vector<T>, kind: NormType) -> Result<PendingNorm> {
        self.check(x)?;
        let _e = log_event!("VecReduceArith");
        let data = x.cpu()?;
        let index = match kind {
            NormType::One => {
                let local: T::Real = data.iter().map(|v| v.abs()).sum();
                flops(data.len());
                self.sums.push(T::from_real(local));
                self.sums.len() - 1
            }
            NormType::Two => {
                flops(2 * data.len());
                self.sums.push(T::from_real(sum_sqr(data)));
                self.sums.len() - 1
            }
            NormType::Infinity => {
                self.maxes.push(crate::vector::max_abs(data));
                self.maxes.len() - 1
            }
        };
        Ok(PendingNorm { index, kind })
    }

    /// Combines the queued reductions over all processes. Collective.
    ///
    /// # Errors
    ///
    /// `Comm` if the communication library fails.
    #[track_caller]
    pub fn finish(mut self) -> Result<Reduced<T>> {
        let _e = log_event!("VecReduceComm");
        let comm = self.layout.comm();
        if !self.sums.is_empty() {
            comm.all_reduce_in_place(&mut self.sums, ReduceOp::Sum)?;
        }
        if !self.maxes.is_empty() {
            comm.all_reduce_in_place(&mut self.maxes, ReduceOp::Max)?;
        }
        Ok(Reduced {
            sums: self.sums,
            maxes: self.maxes,
        })
    }
}

impl<T: Scalar> Reduced<T> {
    /// The value of a queued dot product.
    pub fn dot(&self, p: PendingDot) -> T {
        self.sums[p.0]
    }

    /// The value of a queued norm.
    pub fn norm(&self, p: PendingNorm) -> T::Real {
        match p.kind {
            NormType::One => self.sums[p.index].re(),
            NormType::Two => self.sums[p.index].re().sqrt(),
            NormType::Infinity => self.maxes[p.index],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::{Comm, Complex, ErrorKind};

    #[test]
    fn combined_reductions_equal_separate_ones() -> Result<()> {
        let layout = Layout::from_global(&Comm::serial(), 21)?;
        let data = (0..21).map(|i| Complex::new(0.1 * i as f64, 1.0 / (i + 1) as f64));
        let x = Vector::from_vec(&layout, data.collect())?;
        let mut y = x.duplicate();
        y.set(Complex::new(0.3, -0.7));
        y.axpy(Complex::new(1.1, 0.0), &x)?;
        let mut r = Reductions::new(&layout);
        let d = r.dot(&x, &y)?;
        let norms = [NormType::One, NormType::Two, NormType::Infinity].map(|k| r.norm(&x, k));
        let done = r.finish()?;
        assert_eq!(done.dot(d), x.dot(&y)?);
        for (p, k) in norms
            .into_iter()
            .zip([NormType::One, NormType::Two, NormType::Infinity])
        {
            assert_eq!(done.norm(p?), x.norm(k)?);
        }
        let other = Vector::<Complex<f64>>::new(&Layout::from_global(&Comm::serial(), 2)?);
        let mut r = Reductions::new(&layout);
        assert_eq!(
            r.dot(&x, &other).unwrap_err().kind(),
            ErrorKind::Incompatible
        );
        Ok(())
    }
}
