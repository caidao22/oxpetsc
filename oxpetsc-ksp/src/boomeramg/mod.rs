//! hypre's BoomerAMG, algebraic multigrid for scalar problems (`-pc_type boomeramg`).
//!
//! [`Config`] holds the settings; the defaults are hypre's: HMIS coarsening, extended+i
//! interpolation with at most four entries per row, and l1-Gauss-Seidel smoothing, forward
//! before the coarse correction and backward after, so the cycle is symmetric and suits CG.
//! In CUDA memory (hypre built for GPUs) they are hypre's for GPUs: PMIS coarsening and l1
//! Jacobi smoothing. The preconditioner, `BoomerAmg`, needs the `hypre` feature.

#[cfg(feature = "hypre")]
mod amg;
#[cfg(feature = "hypre")]
mod ffi;

#[cfg(feature = "hypre")]
pub use amg::BoomerAmg;

use oxpetsc_core::{Prefixed, Result, ensure, option_choices};

pub use crate::mg::Cycle;

/// How BoomerAMG chooses the coarse points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Coarsening {
    /// Cleary-Luby-Jones-Plassmann, parallel and independent of the partition.
    Cljp,
    /// Classical Ruge-Stüben on each process.
    RugeStueben,
    /// Ruge-Stüben on each process, then CLJP on the process boundaries.
    Falgout,
    /// Parallel modified independent sets: the fewest coarse points.
    Pmis,
    /// Hybrid modified independent sets: Ruge-Stüben's first pass with PMIS.
    Hmis,
}

option_choices!(Coarsening {
    "cljp" => Coarsening::Cljp,
    "ruge-stueben" => Coarsening::RugeStueben,
    "falgout" => Coarsening::Falgout,
    "pmis" => Coarsening::Pmis,
    "hmis" => Coarsening::Hmis,
});

/// How BoomerAMG interpolates from the coarse points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Interpolation {
    /// Classical modified interpolation, for Ruge-Stüben and Falgout coarsening.
    Classical,
    /// Direct interpolation.
    Direct,
    /// Multipass interpolation.
    Multipass,
    /// Extended+i interpolation, for PMIS and HMIS coarsening.
    ExtI,
    /// Extended+i interpolation, with C points interpolating among themselves.
    ExtICc,
    /// Standard interpolation.
    Standard,
    /// Extended interpolation.
    Ext,
    /// Extended+i interpolation by matrix products, faster to set up.
    ExtIMm,
    /// Extended+e interpolation by matrix products.
    ExtEMm,
}

option_choices!(Interpolation {
    "classical" => Interpolation::Classical,
    "direct" => Interpolation::Direct,
    "multipass" => Interpolation::Multipass,
    "ext+i" => Interpolation::ExtI,
    "ext+i-cc" => Interpolation::ExtICc,
    "standard" => Interpolation::Standard,
    "ext" => Interpolation::Ext,
    "ext+i-mm" => Interpolation::ExtIMm,
    "ext+e-mm" => Interpolation::ExtEMm,
});

/// Smoothers and coarse solvers. "Hybrid" methods are Gauss-Seidel within a process and Jacobi
/// between processes; "l1" methods add the off-process row sums to the diagonal, which keeps
/// them convergent on any number of processes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Smoother {
    /// Jacobi.
    Jacobi,
    /// l1-Jacobi.
    L1Jacobi,
    /// Hybrid Gauss-Seidel, forward.
    HybridGs,
    /// Hybrid Gauss-Seidel, backward.
    HybridGsBackward,
    /// Hybrid symmetric Gauss-Seidel.
    HybridSsor,
    /// Hybrid symmetric Gauss-Seidel with l1 scaling.
    L1HybridSsor,
    /// l1-Gauss-Seidel, forward.
    L1Gs,
    /// l1-Gauss-Seidel, backward.
    L1GsBackward,
    /// Chebyshev polynomials.
    Chebyshev,
    /// Conjugate gradients, which makes the preconditioner nonlinear.
    Cg,
    /// Gaussian elimination, as a coarse solver.
    GaussianElimination,
}

option_choices!(Smoother {
    "jacobi" => Smoother::Jacobi,
    "l1-jacobi" => Smoother::L1Jacobi,
    "hybrid-gs" => Smoother::HybridGs,
    "hybrid-gs-backward" => Smoother::HybridGsBackward,
    "hybrid-ssor" => Smoother::HybridSsor,
    "l1-hybrid-ssor" => Smoother::L1HybridSsor,
    "l1-gs" => Smoother::L1Gs,
    "l1-gs-backward" => Smoother::L1GsBackward,
    "chebyshev" => Smoother::Chebyshev,
    "cg" => Smoother::Cg,
    "gaussian-elimination" => Smoother::GaussianElimination,
});

impl Smoother {
    /// The smoother that makes a cycle symmetric when it follows `self`: the backward sweep
    /// for a forward one.
    pub fn adjoint(self) -> Smoother {
        match self {
            Smoother::HybridGs => Smoother::HybridGsBackward,
            Smoother::HybridGsBackward => Smoother::HybridGs,
            Smoother::L1Gs => Smoother::L1GsBackward,
            Smoother::L1GsBackward => Smoother::L1Gs,
            s => s,
        }
    }

    #[cfg_attr(not(feature = "hypre"), allow(dead_code))]
    fn code(self) -> i32 {
        match self {
            Smoother::Jacobi => 0,
            Smoother::HybridGs => 3,
            Smoother::HybridGsBackward => 4,
            Smoother::HybridSsor => 6,
            Smoother::L1HybridSsor => 8,
            Smoother::GaussianElimination => 9,
            Smoother::L1Gs => 13,
            Smoother::L1GsBackward => 14,
            Smoother::Cg => 15,
            Smoother::Chebyshev => 16,
            Smoother::L1Jacobi => 18,
        }
    }
}

#[cfg_attr(not(feature = "hypre"), allow(dead_code))]
impl Coarsening {
    fn code(self) -> i32 {
        match self {
            Coarsening::Cljp => 0,
            Coarsening::RugeStueben => 1,
            Coarsening::Falgout => 6,
            Coarsening::Pmis => 8,
            Coarsening::Hmis => 10,
        }
    }
}

#[cfg_attr(not(feature = "hypre"), allow(dead_code))]
impl Interpolation {
    fn code(self) -> i32 {
        match self {
            Interpolation::Classical => 0,
            Interpolation::Direct => 3,
            Interpolation::Multipass => 4,
            Interpolation::ExtI => 6,
            Interpolation::ExtICc => 7,
            Interpolation::Standard => 8,
            Interpolation::Ext => 14,
            Interpolation::ExtIMm => 17,
            Interpolation::ExtEMm => 18,
        }
    }
}

/// BoomerAMG's settings. Start from [`Config::default`], hypre's defaults, and change fields.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Config {
    /// The cycle.
    pub cycle: Cycle,
    /// Cycles in each application of the preconditioner.
    pub cycles: u32,
    /// The most levels, at least 2.
    pub max_levels: u32,
    /// The largest coarsest level.
    pub coarse_size: u32,
    /// The coarsening; `None` for HMIS in host memory and PMIS in CUDA memory, hypre's
    /// defaults there.
    pub coarsening: Option<Coarsening>,
    /// Couplings at least this fraction of the row's largest are strong.
    pub strong_threshold: f64,
    /// Rows whose sum exceeds this fraction of their diagonal are treated as weakly coupled;
    /// 1 turns this off.
    pub max_row_sum: f64,
    /// Levels of aggressive coarsening, from the finest.
    pub aggressive_levels: u32,
    /// Paths of strong couplings that aggressive coarsening follows.
    pub aggressive_paths: u32,
    /// The interpolation.
    pub interpolation: Interpolation,
    /// The most entries in a row of the interpolation; 0 for no limit.
    pub interp_max_entries: u32,
    /// Interpolation entries below this fraction of their row's largest are dropped.
    pub interp_trunc: f64,
    /// The smoother before the coarse correction; `None` for l1 Gauss-Seidel in host memory
    /// and l1 Jacobi in CUDA memory, hypre's defaults there.
    pub smoother: Option<Smoother>,
    /// The smoother after the coarse correction; `None` for the adjoint of `smoother`.
    pub post_smoother: Option<Smoother>,
    /// The solver on the coarsest level.
    pub coarse_solver: Smoother,
    /// Sweeps of each smoother on each level.
    pub sweeps: u32,
    /// Sweeps of the coarse solver.
    pub coarse_sweeps: u32,
    /// Smooth the coarse points, then the fine points, instead of all together.
    pub cf_relaxation: bool,
    /// The weight of Jacobi and the hybrid smoothers; `None` for 1.
    pub smoother_weight: Option<f64>,
    /// The outer weight of the hybrid symmetric smoothers; `None` for 1.
    pub outer_weight: Option<f64>,
    /// Unknowns per point, coarsened separately; `None` for 1.
    pub components: Option<u32>,
    /// hypre's statistics output: 0 for none, 1 after setup, 3 also after each cycle.
    pub print_level: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            cycle: Cycle::V,
            cycles: 1,
            max_levels: 25,
            coarse_size: 9,
            coarsening: None,
            strong_threshold: 0.25,
            max_row_sum: 0.9,
            aggressive_levels: 0,
            aggressive_paths: 1,
            interpolation: Interpolation::ExtI,
            interp_max_entries: 4,
            interp_trunc: 0.0,
            smoother: None,
            post_smoother: None,
            coarse_solver: Smoother::GaussianElimination,
            sweeps: 1,
            coarse_sweeps: 1,
            cf_relaxation: false,
            smoother_weight: None,
            outer_weight: None,
            components: None,
            print_level: 0,
        }
    }
}

impl Config {
    /// Reads the `-boomeramg_*` options, starting from `self`.
    ///
    /// # Errors
    ///
    /// `Options` if an option has an invalid value, and `ArgWrong` if the settings are out of
    /// range, as [`Config::check`].
    pub fn read(mut self, opts: &Prefixed) -> Result<Config> {
        opts.section("BoomerAMG");
        let o = opts.with_prefix("boomeramg_");
        self.cycle = o.read("cycle", self.cycle, "cycle")?;
        let cycles = "cycles in each application";
        self.cycles = o.read("cycles", self.cycles, cycles)?;
        self.max_levels = o.read("max_levels", self.max_levels, "most levels")?;
        let coarse = "largest coarsest level";
        self.coarse_size = o.read("coarse_size", self.coarse_size, coarse)?;
        let coarsening = "hmis in host memory, pmis in CUDA memory";
        if let Some(c) = o.read_optional("coarsening", coarsening, "coarsening")? {
            self.coarsening = Some(c);
        }
        let strong = "fraction of the row's largest coupling that is strong";
        self.strong_threshold = o.read("strong_threshold", self.strong_threshold, strong)?;
        let row_sum = "row sum, relative to the diagonal, above which a row is weakly coupled";
        self.max_row_sum = o.read("max_row_sum", self.max_row_sum, row_sum)?;
        let aggressive = "levels of aggressive coarsening";
        self.aggressive_levels = o.read("aggressive_levels", self.aggressive_levels, aggressive)?;
        let paths = "paths that aggressive coarsening follows";
        self.aggressive_paths = o.read("aggressive_paths", self.aggressive_paths, paths)?;
        let interp = "interpolation";
        self.interpolation = o.read("interpolation", self.interpolation, interp)?;
        let entries = "most entries in a row of the interpolation (0 for no limit)";
        self.interp_max_entries = o.read("interp_max_entries", self.interp_max_entries, entries)?;
        let trunc = "fraction of the row's largest below which interpolation entries are dropped";
        self.interp_trunc = o.read("interp_trunc", self.interp_trunc, trunc)?;
        let pre = "smoother before the coarse correction";
        let smoother = "l1-gs in host memory, l1-jacobi in CUDA memory";
        if let Some(sm) = o.read_optional("smoother", smoother, pre)? {
            self.smoother = Some(sm);
        }
        let post = "smoother after the coarse correction";
        if let Some(s) = o.read_optional("post_smoother", "the adjoint of the smoother", post)? {
            self.post_smoother = Some(s);
        }
        let coarse = "solver on the coarsest level";
        self.coarse_solver = o.read("coarse_solver", self.coarse_solver, coarse)?;
        self.sweeps = o.read("sweeps", self.sweeps, "sweeps of each smoother")?;
        let coarse = "sweeps of the coarse solver";
        self.coarse_sweeps = o.read("coarse_sweeps", self.coarse_sweeps, coarse)?;
        let cf = "smooth coarse points, then fine points";
        self.cf_relaxation = o.read("cf_relaxation", self.cf_relaxation, cf)?;
        let weight = "weight of Jacobi and hybrid smoothers";
        if let Some(w) = o.read_optional("smoother_weight", "1", weight)? {
            self.smoother_weight = Some(w);
        }
        let outer = "outer weight of hybrid symmetric smoothers";
        if let Some(w) = o.read_optional("outer_weight", "1", outer)? {
            self.outer_weight = Some(w);
        }
        let components = "unknowns per point, coarsened separately";
        if let Some(c) = o.read_optional("components", "1", components)? {
            self.components = Some(c);
        }
        let print = "hypre statistics (0 none, 1 setup, 3 also cycles)";
        self.print_level = o.read("print_level", self.print_level, print)?;
        self.check()?;
        Ok(self)
    }

    /// Checks that the settings are in range.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if `cycles`, `sweeps`, `coarse_sweeps`, `aggressive_paths`, or `components`
    /// is 0, `max_levels` is below 2 or below `aggressive_levels`, `max_row_sum` is outside
    /// (0, 1], or `strong_threshold` or `interp_trunc` is outside [0, 1).
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.cycles > 0
                && self.sweeps > 0
                && self.coarse_sweeps > 0
                && self.aggressive_paths > 0
                && self.components != Some(0),
            ArgWrong,
            "cycles, sweeps, coarse_sweeps, aggressive_paths, and components must be positive"
        );
        ensure!(
            self.max_levels >= 2 && self.aggressive_levels <= self.max_levels,
            ArgWrong,
            "max_levels must be at least 2 and at least aggressive_levels"
        );
        ensure!(
            self.max_row_sum > 0.0 && self.max_row_sum <= 1.0,
            ArgWrong,
            "max_row_sum must be in (0, 1]"
        );
        ensure!(
            (0.0..1.0).contains(&self.strong_threshold) && (0.0..1.0).contains(&self.interp_trunc),
            ArgWrong,
            "strong_threshold and interp_trunc must be in [0, 1)"
        );
        Ok(())
    }
}
