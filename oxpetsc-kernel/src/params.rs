//! The parameters of time-dependent models.

use crate::Scalar;

/// The parameters of a model, in the model's scalar type.
///
/// The parameters are a few values replicated on every process. Derivatives with respect
/// to them come from dual numbers, one pass per parameter.
#[derive(Clone, Copy, Debug)]
pub struct Params<'a, S> {
    values: &'a [f64],
    seed: Option<(usize, S)>,
    // Tangents of all parameters, in the innermost dual number.
    tangent: Option<&'a [f64]>,
}

impl<'a, S: Scalar> Params<'a, S> {
    /// Parameters with the given values and no derivatives.
    pub fn new(values: &'a [f64]) -> Self {
        Params {
            values,
            seed: None,
            tangent: None,
        }
    }

    /// Parameters with `value` in place of parameter `i`, for example a dual number seeded with
    /// a derivative.
    pub fn with_seed(values: &'a [f64], i: usize, value: S) -> Self {
        Params {
            values,
            seed: Some((i, value)),
            tangent: None,
        }
    }

    /// The same parameters with tangents `dp` in the innermost dual number, for second
    /// derivatives.
    pub fn with_tangent(mut self, dp: &'a [f64]) -> Self {
        self.tangent = Some(dp);
        self
    }

    /// The same parameters in a wider scalar type, with the seed mapped by `f`, such as
    /// `Dual::constant` for a derivative in a further variable.
    pub fn lift<U: Scalar>(&self, f: impl Fn(S) -> U) -> Params<'a, U> {
        Params {
            values: self.values,
            seed: self.seed.map(|(k, v)| (k, f(v))),
            tangent: self.tangent,
        }
    }

    /// Replicated parameter `i`. Panics if there is no such parameter.
    #[inline(always)]
    pub fn global(&self, i: usize) -> S {
        match (self.seed, self.tangent) {
            (Some((k, v)), _) if k == i => v,
            (_, Some(dp)) => S::from_tangent(self.values[i], dp[i]),
            _ => S::from_f64(self.values[i]),
        }
    }

    /// The number of replicated parameters.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether there are no parameters.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}
