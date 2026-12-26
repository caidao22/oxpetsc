//! Eisenstat-Walker forcing terms: the relative tolerance of each Newton step's linear solve.

/// Eisenstat and Walker's choice of the linear solver's relative tolerance at each Newton step
/// (`-snes_ksp_ew`), so that early steps are solved loosely and later ones tightly. The
/// fields and defaults are PETSc's. See [`Snes::set_eisenstat_walker`](crate::Snes).
#[derive(Clone, Debug, PartialEq)]
pub struct EisenstatWalker {
    /// The formula, 1 to 4. Versions 1 and 4 compute the true linear residual with one more
    /// product per step.
    pub version: u8,
    /// The tolerance of the first step, and the cap of version 3.
    pub rtol_0: f64,
    /// No step gets a tolerance above this.
    pub rtol_max: f64,
    /// A factor in versions 2 and 3.
    pub gamma: f64,
    /// The exponent of versions 2 and 3.
    pub alpha: f64,
    /// The exponent of version 1.
    pub alpha2: f64,
    /// The previous tolerance counts as a lower bound only above this.
    pub threshold: f64,
    /// Version 4: below this ratio of actual to predicted decrease, the tolerance is `1 - 2 p1`.
    pub p1: f64,
    /// Version 4: below this ratio, the tolerance stays.
    pub p2: f64,
    /// Version 4: below this ratio, the tolerance is multiplied by `m1`; above, by `m2`.
    pub p3: f64,
    /// Version 4: the factor between `p2` and `p3`.
    pub m1: f64,
    /// Version 4: the factor above `p3`.
    pub m2: f64,
    /// Version 4: two small tolerances in a row with poor decrease trigger `m4`.
    pub m3: f64,
    /// Version 4: the factor of that case.
    pub m4: f64,
    rtol_last: f64,
    rtol_last_2: f64,
    norm_first: f64,
    norm_last: f64,
    lresid_last: f64,
    rk_last: f64,
    rk_last_2: f64,
}

impl Default for EisenstatWalker {
    fn default() -> Self {
        let alpha = 0.5 * (1.0 + 5.0_f64.sqrt());
        EisenstatWalker {
            version: 2,
            rtol_0: 0.3,
            rtol_max: 0.9,
            gamma: 1.0,
            alpha,
            alpha2: alpha,
            threshold: 0.1,
            p1: 0.1,
            p2: 0.4,
            p3: 0.7,
            m1: 0.8,
            m2: 0.5,
            m3: 0.1,
            m4: 0.5,
            rtol_last: 0.0,
            rtol_last_2: 0.0,
            norm_first: 0.0,
            norm_last: 0.0,
            lresid_last: 0.0,
            rk_last: 0.0,
            rk_last_2: 0.0,
        }
    }
}

impl EisenstatWalker {
    /// Forgets the last solve.
    pub(crate) fn reset(&mut self) {
        let fresh = EisenstatWalker::default();
        (self.rtol_last, self.rtol_last_2) = (fresh.rtol_last, fresh.rtol_last_2);
        (self.norm_first, self.norm_last) = (fresh.norm_first, fresh.norm_last);
        (self.lresid_last, self.rk_last, self.rk_last_2) =
            (fresh.lresid_last, fresh.rk_last, fresh.rk_last_2);
    }

    /// Whether [`EisenstatWalker::finish`] needs the true linear residual norm.
    pub(crate) fn needs_residual(&self) -> bool {
        self.version == 1 || self.version == 4
    }

    /// The tolerance for the linear solve of Newton step `iteration`, whose function norm is
    /// `norm`; `snes_rtol` is the nonlinear solver's.
    pub(crate) fn rtol(&mut self, iteration: usize, norm: f64, snes_rtol: f64) -> f64 {
        let mut rtol;
        if iteration == 0 {
            rtol = self.rtol_0;
            self.norm_first = norm;
        } else {
            let ratio = norm / self.norm_last;
            match self.version {
                1 => {
                    rtol = (norm - self.lresid_last).abs() / self.norm_last;
                    let stol = self.rtol_last.powf(self.alpha2);
                    if stol > self.threshold {
                        rtol = rtol.max(stol);
                    }
                }
                2 => {
                    rtol = self.gamma * ratio.powf(self.alpha);
                    let stol = self.gamma * self.rtol_last.powf(self.alpha);
                    if stol > self.threshold {
                        rtol = rtol.max(stol);
                    }
                }
                3 => {
                    rtol = self.gamma * ratio.powf(self.alpha);
                    let stol = self.gamma * self.rtol_last.powf(self.alpha);
                    rtol = self.rtol_0.min(rtol.max(stol));
                    let stol = self.gamma * (self.norm_first * snes_rtol) / norm;
                    rtol = self.rtol_0.min(rtol.max(stol));
                }
                _ => {
                    let ared = (self.norm_last - norm).abs();
                    let pred = (self.norm_last - self.lresid_last).abs();
                    let rk = ared / pred;
                    rtol = if rk < self.p1 {
                        1.0 - 2.0 * self.p1
                    } else if rk < self.p2 {
                        self.rtol_last
                    } else if rk < self.p3 {
                        self.m1 * self.rtol_last
                    } else {
                        self.m2 * self.rtol_last
                    };
                    if self.rtol_last_2 > self.m3
                        && self.rtol_last > self.m3
                        && self.rk_last_2 < self.p1
                        && self.rk_last < self.p1
                    {
                        rtol = self.m4 * self.rtol_last;
                    }
                    self.rtol_last_2 = self.rtol_last;
                    self.rk_last_2 = self.rk_last;
                    self.rk_last = rk;
                }
            }
        }
        // NaN (a zero predicted decrease) falls to the cap.
        rtol.min(self.rtol_max).max(0.0)
    }

    /// Records the tolerance used, the function norm before the step, and the true linear
    /// residual norm after the solve (when [`EisenstatWalker::needs_residual`]).
    pub(crate) fn finish(&mut self, rtol: f64, norm: f64, linear_residual: f64) {
        self.rtol_last = rtol;
        self.norm_last = norm;
        self.lresid_last = linear_residual;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_2_follows_the_residual_ratio() {
        let mut ew = EisenstatWalker::default();
        assert_eq!(ew.rtol(0, 1.0, 1e-8), 0.3);
        ew.finish(0.3, 1.0, 0.0);
        // gamma (0.1)^phi is about 0.024 and 0.3^phi about 0.14, which counts above 0.1.
        let r = ew.rtol(1, 0.1, 1e-8);
        let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
        assert!((r - 0.3_f64.powf(phi)).abs() < 1e-15);
        ew.finish(r, 0.1, 0.0);
        // Below the threshold the previous tolerance no longer bounds the next.
        let r = ew.rtol(2, 0.001, 1e-8);
        assert!((r - 0.01_f64.powf(phi)).abs() < 1e-15);
    }

    #[test]
    fn tolerance_is_capped() {
        let mut ew = EisenstatWalker::default();
        ew.rtol(0, 1.0, 1e-8);
        ew.finish(0.3, 1.0, 0.0);
        assert_eq!(ew.rtol(1, 10.0, 1e-8), 0.9);
    }
}
