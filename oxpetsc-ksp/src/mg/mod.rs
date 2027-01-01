//! Native multigrid (`-pc_type mg`).
//!
//! [`Mg`] runs V- or W-cycles over levels whose interpolations come from a [`Hierarchy`], such
//! as a structured grid's, or from a list of matrices. The coarse operators are Galerkin
//! products `R A P` with `R = P^T`, or operators the problem computes on each coarse grid
//! ([`Mg::set_operators`]). The defaults are two Chebyshev iterations with Jacobi on each
//! level, targeting `[0.1, 1.1]` times the largest eigenvalue that ten GMRES iterations estimate,
//! and an LU factorization of the coarsest level. With Chebyshev, the cycle uses only matrix
//! products and vector operations above the coarsest level, so it does not depend on how the
//! levels are divided among processes. Symmetric Gauss-Seidel on each process is the other
//! smoother, multicolor in CUDA memory.
//!
//! Smoothed aggregation (`-pc_type sa`, [`Mg::set_aggregation`]) builds the interpolations from
//! the matrix instead, fitting a near-null space such as the rigid-body modes of elasticity, and
//! needs no settings of its own: the strength threshold, the number of levels, and the processes
//! that hold coarse levels are chosen as it goes. When the hierarchy chooses the number of
//! levels and its coarsest Galerkin operator still has more than 1000 rows, smoothed
//! aggregation continues below it (`-mg_aggregate_coarse`), so a P2 discretization coarsens to
//! P1 by degree and then by aggregation. `-mg_levels` caps the levels, aggregation's included:
//! a grid hierarchy builds them all, a degree hierarchy its two and aggregation the rest.
//! `-mg_view` prints the levels.

mod aggregation;
mod chebyshev;
mod coarse;
mod eig;

use crate::{NullSpace, Pc};
use chebyshev::Chebyshev;
use coarse::CoarseLu;
use oxpetsc_core::{
    GlobalIndex, Prefixed, Result, Scalar, bail, ensure, log_event, option_choices,
};
use oxpetsc_mat::{CsrMat, GaussSeidel, Product};
use oxpetsc_vec::{Layout, Vector};
use std::sync::{Arc, Mutex};

/// The multigrid cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cycle {
    /// One coarse correction per level.
    V,
    /// Two coarse corrections per level.
    W,
}

option_choices!(Cycle { "v" => Cycle::V, "w" => Cycle::W });

/// The smoother on each level above the coarsest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Smoother {
    /// Chebyshev polynomials of the first kind with a Jacobi preconditioner.
    Chebyshev,
    /// Symmetric Gauss-Seidel on each process, a forward then a backward sweep per iteration;
    /// multicolor in CUDA memory ([`GaussSeidel`]).
    GaussSeidel,
}

option_choices!(Smoother {
    "chebyshev" => Smoother::Chebyshev,
    "gauss-seidel" => Smoother::GaussSeidel,
});

/// The solver on the coarsest level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoarseSolver {
    /// Sparse LU of the whole coarse matrix on every process (feature `faer`), solved in host
    /// memory.
    Lu,
    /// Each process's rows of the inverse of the coarse matrix, from the LU factors, applied as
    /// a dense product: one kernel in CUDA memory.
    Inverse,
    /// Dense LU of the whole coarse matrix on every process by cuSOLVER, in CUDA memory.
    DenseLu,
}

option_choices!(CoarseSolver {
    "lu" => CoarseSolver::Lu,
    "inverse" => CoarseSolver::Inverse,
    "dense-lu" => CoarseSolver::DenseLu,
});

/// How the coarse operators are formed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoarseOperators {
    /// The Galerkin product `P^T A P` of the next finer operator.
    Galerkin,
    /// The problem's operator on each coarse grid, from [`Mg::set_operators`]. A nonlinear
    /// solver computes them at its state restricted to each grid ([`Mg::restrict_state`]).
    Rediscretize,
}

option_choices!(CoarseOperators {
    "galerkin" => CoarseOperators::Galerkin,
    "rediscretize" => CoarseOperators::Rediscretize,
});

/// The multigrid settings. Start from [`Config::default`] and change fields.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Config {
    /// The cycle.
    pub cycle: Cycle,
    /// Cycles in each application of the preconditioner.
    pub cycles: u32,
    /// The most levels, the finest included, smoothed aggregation's below the hierarchy too;
    /// `None` for the hierarchy's, and aggregation's below it.
    pub levels: Option<u32>,
    /// The coarse operators.
    pub coarse_operators: CoarseOperators,
    /// The smoother.
    pub smoother: Smoother,
    /// Smooth the rows of each node (consecutive rows with the same columns, such as a grid
    /// point's components) together, with the inverses of the node blocks.
    pub point_blocks: bool,
    /// Smoother iterations before and after each coarse correction.
    pub sweeps: u32,
    /// The coarse solver. `None` selects LU in host memory, or the inverse in CUDA memory for
    /// up to 4096 rows.
    pub coarse_solver: Option<CoarseSolver>,
    /// The ends of the Chebyshev interval, as fractions of the largest estimated eigenvalue of
    /// the Jacobi-preconditioned operator.
    pub chebyshev_range: (f64, f64),
    /// GMRES iterations that estimate the largest eigenvalue.
    pub estimate_steps: u32,
    /// Below the coarsest level of the hierarchy, while it has more than 1000 rows, build
    /// more levels by smoothed aggregation, as on a mesh whose finest grid is the only one,
    /// up to `levels` in all. Needs Galerkin coarse operators.
    pub aggregate_coarse: bool,
    /// Smoothed aggregation's strength threshold on the finest level, halved on each coarser
    /// one and lowered while aggregates come out too small; `None` starts at 0.08.
    pub sa_threshold: Option<f64>,
    /// Smoothed aggregation's aggregation distance on the finest level, 2 or 4; `None` takes
    /// 4 when the nodes average more than 8 neighbors.
    pub sa_distance: Option<u32>,
    /// Print each level's rows and nonzeros and the operator complexity after setup.
    pub view: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            cycle: Cycle::V,
            cycles: 1,
            levels: None,
            coarse_operators: CoarseOperators::Galerkin,
            smoother: Smoother::Chebyshev,
            point_blocks: true,
            sweeps: 2,
            coarse_solver: None,
            chebyshev_range: (0.1, 1.1),
            estimate_steps: 10,
            aggregate_coarse: true,
            sa_threshold: None,
            sa_distance: None,
            view: false,
        }
    }
}

impl Config {
    /// Reads the `-mg_*` options, starting from `self`.
    ///
    /// # Errors
    ///
    /// `Options` if an option has an invalid value, and `ArgWrong` if the settings are out of
    /// range, as [`Config::check`].
    pub fn read(mut self, opts: &Prefixed) -> Result<Config> {
        opts.section("Multigrid (MG)");
        let o = opts.with_prefix("mg_");
        self.cycle = o.read("cycle", self.cycle, "cycle")?;
        let cycles = "cycles in each application";
        self.cycles = o.read("cycles", self.cycles, cycles)?;
        let levels = "most levels, the finest included, smoothed aggregation's too";
        if let Some(l) = o.read_optional("levels", "the grid hierarchy's", levels)? {
            self.levels = Some(l);
        }
        let ops = "coarse operators";
        self.coarse_operators = o.read("coarse_operators", self.coarse_operators, ops)?;
        self.smoother = o.read("smoother", self.smoother, "smoother")?;
        let blocks = "smooth the rows of each node (rows with the same columns) together";
        self.point_blocks = o.read("point_blocks", self.point_blocks, blocks)?;
        let sweeps = "smoother iterations before and after each coarse correction";
        self.sweeps = o.read("sweeps", self.sweeps, sweeps)?;
        let coarse = "solver on the coarsest level";
        let default = "lu in host memory, inverse in CUDA memory up to 4096 rows";
        if let Some(c) = o.read_optional("coarse_solver", default, coarse)? {
            self.coarse_solver = Some(c);
        }
        let low = "lower end of the Chebyshev interval, relative to the largest eigenvalue";
        self.chebyshev_range.0 = o.read("chebyshev_min", self.chebyshev_range.0, low)?;
        let high = "upper end of the Chebyshev interval, relative to the largest eigenvalue";
        self.chebyshev_range.1 = o.read("chebyshev_max", self.chebyshev_range.1, high)?;
        let steps = "GMRES iterations that estimate the largest eigenvalue";
        self.estimate_steps = o.read("estimate_steps", self.estimate_steps, steps)?;
        let below = "continue below the coarsest level by smoothed aggregation";
        self.aggregate_coarse = o.read("aggregate_coarse", self.aggregate_coarse, below)?;
        let theta = "strength threshold on the finest level of smoothed aggregation";
        if let Some(t) = o.read_optional("sa_threshold", "0.08", theta)? {
            self.sa_threshold = Some(t);
        }
        let dist = "aggregation distance on the finest level of smoothed aggregation, 2 or 4";
        if let Some(d) = o.read_optional("sa_distance", "4 on wide stencils, else 2", dist)? {
            self.sa_distance = Some(d);
        }
        let view = "print the levels and the operator complexity after setup";
        self.view = o.read("view", self.view, view)?;
        self.check()?;
        Ok(self)
    }

    /// Smoothed aggregation's overrides.
    fn aggregation(&self) -> aggregation::Tuning {
        aggregation::Tuning {
            threshold: self.sa_threshold,
            distance: self.sa_distance,
        }
    }

    /// Checks that the settings are in range.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if `cycles`, `levels`, or `estimate_steps` is 0, or the Chebyshev interval is
    /// not `0 <= min < max`.
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.cycles > 0 && self.levels != Some(0) && self.estimate_steps > 0,
            ArgWrong,
            "cycles, levels, and estimate_steps must be positive"
        );
        ensure!(
            self.sa_threshold.is_none_or(|t| (0.0..1.0).contains(&t)),
            ArgWrong,
            "sa_threshold needs 0 <= threshold < 1"
        );
        ensure!(
            self.sa_distance.is_none_or(|d| d == 2 || d == 4),
            ArgWrong,
            "sa_distance must be 2 or 4"
        );
        let (lo, hi) = self.chebyshev_range;
        ensure!(
            lo >= 0.0 && lo < hi,
            ArgWrong,
            "the Chebyshev interval [{lo}, {hi}] needs 0 <= min < max"
        );
        Ok(())
    }
}

/// Levels of grids for multigrid: the interpolation between each grid and the next finer one.
/// A structured grid ([`Da`](../../oxpetsc_dm/struct.Da.html)) provides one by coarsening.
pub trait Hierarchy<T: Scalar>: Send + Sync {
    /// The number of levels when the settings give none, the finest included.
    fn default_levels(&self) -> usize;

    /// The most levels it can build, the finest included, or `None` (the default) without a
    /// known limit. Smoothed aggregation builds the rest of the levels the settings give.
    fn max_levels(&self) -> Option<usize> {
        None
    }

    /// The interpolations for `levels` levels, coarsest first: the last one maps onto the
    /// finest grid, whose layout is the operator's. Collective.
    ///
    /// # Errors
    ///
    /// Errors of building the coarse grids or the interpolations, such as a grid that cannot
    /// be coarsened `levels - 1` times.
    fn interpolations(&self, levels: usize) -> Result<Vec<CsrMat<T>>>;

    /// Matrices that inject a state into each coarser grid at the points they share, coarsest
    /// first, with the coarse grid's rows; or `None` (the default), and states are restricted
    /// by the transposed interpolations scaled by their row sums ([`Mg::restrict_state`]).
    /// Collective.
    ///
    /// # Errors
    ///
    /// As [`Hierarchy::interpolations`].
    fn injections(&self, levels: usize) -> Result<Option<Vec<CsrMat<T>>>> {
        let _ = levels;
        Ok(None)
    }

    /// The levels of the field `name` of a field split ([`Split::name`](crate::Split::name)),
    /// with the field's unknowns on each level, or `None` (the default). A field split gives
    /// them to the field's solvers.
    fn field(&self, name: &str) -> Option<Arc<dyn Hierarchy<T>>> {
        let _ = name;
        None
    }
}

/// Where the interpolations come from.
enum Source<T: Scalar> {
    None,
    Hierarchy(Arc<dyn Hierarchy<T>>),
    Matrices(Vec<CsrMat<T>>),
    Aggregation(Aggregated<T>),
}

/// What smoothed aggregation built from: the matrix's layout and pattern, and the null and
/// near-null spaces. Interpolations are rebuilt when it changes.
struct Aggregated<T: Scalar> {
    key: Option<(Arc<Layout>, u64, u64, usize, usize)>,
    // The null space on the coarsest level.
    null: Vec<Vector<T>>,
}

/// Levels that smoothed aggregation built below the hierarchy's coarsest, from its operator:
/// what they were built from, the transfers and Galerkin products, coarsest first, and the null
/// space on the coarsest.
struct Below<T: Scalar> {
    key: (Arc<Layout>, u64, u64, usize, usize),
    #[allow(clippy::type_complexity)]
    transfers: Vec<(Arc<CsrMat<T>>, Arc<CsrMat<T>>)>,
    products: Vec<(Product<T>, Product<T>)>,
    null: Vec<Vector<T>>,
}

/// How states move to coarser levels: by injection, or by restriction divided by its row sums.
enum StateTransfer<T: Scalar> {
    Inject(Vec<CsrMat<T>>),
    Scaled(Vec<Vector<T>>),
}

/// One level above the coarsest: its operator, the interpolation onto it, the restriction from
/// it, and its smoother.
struct Level<T: Scalar> {
    a: Arc<CsrMat<T>>,
    p: Arc<CsrMat<T>>,
    r: Arc<CsrMat<T>>,
    smoother: LevelSmoother<T>,
}

/// A level's smoother.
enum LevelSmoother<T: Scalar> {
    Chebyshev(Chebyshev<T>),
    GaussSeidel(GaussSeidel<T>, usize),
}

impl<T: Scalar> LevelSmoother<T> {
    fn smooth(
        &self,
        a: &CsrMat<T>,
        b: &Vector<T>,
        x: &mut Vector<T>,
        zero: bool,
        w: &mut [Vector<T>],
    ) -> Result<()> {
        match self {
            LevelSmoother::Chebyshev(c) => {
                let w = w
                    .try_into()
                    .expect("Chebyshev levels have three work vectors");
                c.smooth(a, b, x, zero, w)
            }
            LevelSmoother::GaussSeidel(g, sweeps) => g.sweep(a, b, x, zero, *sweeps),
        }
    }
}

/// Vectors of one level.
struct Work<T: Scalar> {
    // Right-hand side and solution, on coarse levels.
    b: Option<Vector<T>>,
    x: Option<Vector<T>>,
    r: Vector<T>,
    // The smoother's: three for Chebyshev, none for Gauss-Seidel.
    smooth: Vec<Vector<T>>,
}

struct State<T: Scalar> {
    layout: Arc<Layout>,
    // Levels 1.. (coarsest excluded), coarsest first.
    levels: Vec<Level<T>>,
    coarse: CoarseLu<T>,
    work: Mutex<(Vec<Work<T>>, Vec<T>)>,
}

/// Multigrid as a preconditioner (`-pc_type mg`). See the [module documentation](self).
pub struct Mg<T: Scalar> {
    config: Config,
    source: Source<T>,
    // Interpolations and restrictions kept across setups, with the number of levels.
    #[allow(clippy::type_complexity)]
    transfers: Option<(usize, Vec<(Arc<CsrMat<T>>, Arc<CsrMat<T>>)>)>,
    // How states move to coarser levels, built when first needed.
    state_transfer: Option<StateTransfer<T>>,
    // The coarse operators, coarsest first, when they are rediscretized.
    operators: Vec<CsrMat<T>>,
    // The products `A P` and `P^T (A P)` of the Galerkin operators, coarsest first, kept so
    // that new values with the same patterns recompute only the values.
    products: Vec<(Product<T>, Product<T>)>,
    // The operator's null space: removed in the Chebyshev iterations, as in PETSc, and
    // bordering the coarsest level's LU.
    null_space: Option<Arc<NullSpace<T>>>,
    // The near-null space of smoothed aggregation.
    near_null: Option<Arc<NullSpace<T>>>,
    // Smoothed aggregation below the hierarchy (`Config::aggregate_coarse`).
    below: Option<Below<T>>,
    state: Option<State<T>>,
    // The finest operator's block patterns, and what was built for one other pattern.
    pattern: Option<(u64, u64)>,
    spare: Option<Spare<T>>,
}

/// What a setup built that depends on the finest operator's pattern, kept for a second pattern:
/// solvers that alternate between a matrix and its transpose, as adjoints with recomputed
/// steps do, then keep both.
struct Spare<T: Scalar> {
    pattern: (u64, u64),
    products: Vec<(Product<T>, Product<T>)>,
    below: Option<Below<T>>,
    // The levels, for their Gauss-Seidel colorings.
    state: Option<State<T>>,
    aggregated: Option<Aggregate<T>>,
}

/// Smoothed aggregation's build for a pattern.
struct Aggregate<T: Scalar> {
    built: Aggregated<T>,
    #[allow(clippy::type_complexity)]
    transfers: Option<(usize, Vec<(Arc<CsrMat<T>>, Arc<CsrMat<T>>)>)>,
    state_transfer: Option<StateTransfer<T>>,
}

impl<T: Scalar> Mg<T> {
    /// Puts aside what was built for the last pattern and takes back what was built for
    /// `pattern`, if anything.
    fn switch_pattern(&mut self, pattern: (u64, u64)) {
        if self.pattern == Some(pattern) {
            return;
        }
        if let Some(old) = self.pattern {
            let aggregated = match &mut self.source {
                Source::Aggregation(sa) => Some(Aggregate {
                    built: Aggregated {
                        key: sa.key.take(),
                        null: std::mem::take(&mut sa.null),
                    },
                    transfers: self.transfers.take(),
                    state_transfer: self.state_transfer.take(),
                }),
                _ => None,
            };
            let current = Spare {
                pattern: old,
                products: std::mem::take(&mut self.products),
                below: self.below.take(),
                state: self.state.take(),
                aggregated,
            };
            if let Some(s) = self.spare.take().filter(|s| s.pattern == pattern) {
                self.products = s.products;
                self.below = s.below;
                self.state = s.state;
                if let (Source::Aggregation(sa), Some(a)) = (&mut self.source, s.aggregated) {
                    *sa = a.built;
                    self.transfers = a.transfers;
                    self.state_transfer = a.state_transfer;
                }
            }
            self.spare = Some(current);
        }
        self.pattern = Some(pattern);
    }

    /// Forgets what was built for other interpolations.
    fn forget_patterns(&mut self) {
        self.pattern = None;
        self.spare = None;
    }

    /// Multigrid with `config`, which [`Config::check`] checks at setup. It needs
    /// interpolations from [`Mg::set_hierarchy`] or [`Mg::set_interpolations`].
    pub fn new(config: Config) -> Self {
        Mg {
            config,
            source: Source::None,
            transfers: None,
            state_transfer: None,
            operators: Vec::new(),
            products: Vec::new(),
            null_space: None,
            near_null: None,
            below: None,
            state: None,
            pattern: None,
            spare: None,
        }
    }

    /// Takes the interpolations from `hierarchy`.
    pub fn set_hierarchy(&mut self, hierarchy: Arc<dyn Hierarchy<T>>) -> &mut Self {
        self.source = Source::Hierarchy(hierarchy);
        self.transfers = None;
        self.forget_patterns();
        self
    }

    /// Uses `interpolations`, coarsest first, for `interpolations.len() + 1` levels.
    pub fn set_interpolations(&mut self, interpolations: Vec<CsrMat<T>>) -> &mut Self {
        self.source = Source::Matrices(interpolations);
        self.transfers = None;
        self.forget_patterns();
        self
    }

    /// Builds the levels from the matrix by smoothed aggregation (`-pc_type sa`) at setup,
    /// fitting the near-null space ([`Ksp::set_near_null_space`](crate::Ksp::set_near_null_space),
    /// else the constants). The interpolations are kept while the matrix's pattern and the null
    /// spaces stay. The number of levels in the settings is a maximum.
    pub fn set_aggregation(&mut self) -> &mut Self {
        self.source = Source::Aggregation(Aggregated {
            key: None,
            null: Vec::new(),
        });
        self.transfers = None;
        self.forget_patterns();
        self
    }

    /// Uses `operators` on the levels below the finest, coarsest first, with
    /// `-mg_coarse_operators rediscretize`. Each has the layout of the columns of its level's
    /// interpolation.
    pub fn set_operators(&mut self, operators: Vec<CsrMat<T>>) -> &mut Self {
        self.operators = operators;
        self
    }

    /// The operators of [`Mg::set_operators`], for the caller to fill again.
    pub fn operators_mut(&mut self) -> &mut Vec<CsrMat<T>> {
        &mut self.operators
    }

    /// The settings.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The number of levels from the hierarchy or the interpolations, the finest included: the
    /// settings' up to [`Hierarchy::max_levels`] or one more than the interpolations, else the
    /// hierarchy's default or one more than the interpolations. Smoothed aggregation below them
    /// is not counted.
    pub fn levels(&self) -> usize {
        let max = match &self.source {
            Source::Hierarchy(h) => h.max_levels().unwrap_or(usize::MAX),
            Source::Matrices(m) => m.len() + 1,
            _ => usize::MAX,
        };
        match (&self.source, self.config.levels) {
            (Source::Aggregation(_), _) => self.transfers.as_ref().map_or(1, |t| t.0),
            (_, Some(l)) => max.min(l as usize),
            (Source::Hierarchy(h), None) => h.default_levels(),
            (Source::Matrices(m), None) => m.len() + 1,
            (Source::None, None) => 1,
        }
    }

    /// The rows of each level the cycle visits, finest first, levels built by smoothed
    /// aggregation below the hierarchy included; empty before setup.
    pub fn level_rows(&self) -> Vec<GlobalIndex> {
        let Some(s) = &self.state else {
            return Vec::new();
        };
        let coarsest = s.levels.first().map_or(&s.layout, |l| l.p.cols());
        let above = s.levels.iter().rev().map(|l| l.a.rows().global_size());
        above.chain([coarsest.global_size()]).collect()
    }

    /// Moves the state `x` to each level below the finest, coarsest first, into `states`, as
    /// PETSc's SNES does: by the hierarchy's injections, else by the transposed interpolations
    /// scaled by their row sums. Collective.
    ///
    /// # Errors
    ///
    /// As setup for building the interpolations, and as [`Hierarchy::injections`].
    #[track_caller]
    pub fn restrict_state(&mut self, x: &Vector<T>, states: &mut Vec<Vector<T>>) -> Result<()> {
        let levels = self.levels();
        self.transfers(x.layout())?;
        let t = &self.transfers.as_ref().expect("set by transfers").1;
        if self.state_transfer.is_none() {
            let injections = match &self.source {
                Source::Hierarchy(h) if levels > 1 => h.injections(levels)?,
                _ => None,
            };
            self.state_transfer = Some(match injections {
                Some(ms) => {
                    ensure!(
                        ms.len() == t.len()
                            && ms.iter().zip(t).all(|(m, (p, r))| {
                                m.rows().same(r.rows()) && m.cols().same(p.rows())
                            }),
                        Incompatible,
                        "the injections do not match the interpolations"
                    );
                    StateTransfer::Inject(ms)
                }
                None => {
                    let mut weights = Vec::with_capacity(t.len());
                    for (p, r) in t {
                        let mut ones = Vector::new(p.rows());
                        ones.set(T::one());
                        let mut w = Vector::new(r.rows());
                        r.mult(&ones, &mut w)?;
                        weights.push(w);
                    }
                    StateTransfer::Scaled(weights)
                }
            });
        }
        if states.len() != t.len()
            || states
                .iter()
                .zip(t)
                .any(|(s, (_, r))| !s.layout().same(r.rows()))
        {
            *states = t.iter().map(|(_, r)| Vector::new(r.rows())).collect();
        }
        let transfer = self.state_transfer.as_ref().expect("set above");
        for k in (0..t.len()).rev() {
            let (coarse, finer) = states.split_at_mut(k + 1);
            let (fine, coarse) = (finer.first().unwrap_or(x), &mut coarse[k]);
            match transfer {
                StateTransfer::Inject(ms) => ms[k].mult(fine, coarse)?,
                StateTransfer::Scaled(weights) => {
                    let mut restricted = coarse.duplicate();
                    t[k].1.mult(fine, &mut restricted)?;
                    coarse.pointwise_divide(&restricted, &weights[k])?;
                }
            }
        }
        Ok(())
    }

    /// The Chebyshev interval of each level above the coarsest, coarsest first, after setup;
    /// empty with another smoother.
    pub fn chebyshev_intervals(&self) -> Vec<(f64, f64)> {
        let interval = |l: &Level<T>| match &l.smoother {
            LevelSmoother::Chebyshev(c) => Some(c.interval()),
            LevelSmoother::GaussSeidel(..) => None,
        };
        self.state
            .as_ref()
            .map_or_else(Vec::new, |s| s.levels.iter().filter_map(interval).collect())
    }

    /// The interpolations and restrictions for the levels the settings ask for.
    #[track_caller]
    #[allow(clippy::type_complexity)]
    fn transfers(&mut self, fine: &Arc<Layout>) -> Result<&[(Arc<CsrMat<T>>, Arc<CsrMat<T>>)]> {
        if let Source::Aggregation(_) = self.source {
            ensure!(
                self.transfers.is_some(),
                ArgWrong,
                "smoothed aggregation builds its levels at setup"
            );
            return Ok(&self.transfers.as_ref().expect("checked").1);
        }
        let levels = self.levels();
        let fresh = self.transfers.as_ref().is_none_or(|(n, t)| {
            *n != levels || t.last().is_some_and(|(p, _)| !p.rows().same(fine))
        });
        if fresh {
            self.transfers = None;
            self.state_transfer = None;
            let ps = match &self.source {
                _ if levels == 1 => Vec::new(),
                Source::Hierarchy(h) => h.interpolations(levels)?,
                Source::Matrices(m) => {
                    ensure!(
                        m.len() + 1 >= levels,
                        ArgWrong,
                        "{levels} levels need {} interpolations, not {}",
                        levels - 1,
                        m.len()
                    );
                    m[m.len() + 1 - levels..].to_vec()
                }
                Source::None => bail!(
                    ArgWrong,
                    "multigrid needs a grid hierarchy (Ksp::set_hierarchy) or interpolations"
                ),
                Source::Aggregation(_) => unreachable!("returned above"),
            };
            ensure!(
                ps.len() + 1 == levels,
                ArgWrong,
                "the hierarchy gave {} interpolations for {levels} levels",
                ps.len()
            );
            for (k, p) in ps.iter().enumerate() {
                let onto = ps.get(k + 1).map_or(fine, |q| q.cols());
                ensure!(
                    p.rows().same(onto),
                    Incompatible,
                    "interpolation {k} does not map onto the layout of the next finer level"
                );
            }
            let mut t = Vec::with_capacity(ps.len());
            for p in ps {
                let r = p.transpose()?;
                t.push((Arc::new(p), Arc::new(r)));
            }
            self.transfers = Some((levels, t));
        }
        Ok(&self.transfers.as_ref().expect("set above").1)
    }
}

impl<T: Scalar> Pc<T> for Mg<T> {
    /// The null space is removed in the Chebyshev iterations of the finest level, or of every
    /// level with rediscretized operators, as in PETSc, and borders the coarsest level's LU.
    fn set_null_space(&mut self, null_space: Option<Arc<NullSpace<T>>>) {
        self.null_space = null_space;
    }

    fn set_near_null_space(&mut self, near_null: Option<Arc<NullSpace<T>>>) {
        self.near_null = near_null;
    }

    #[track_caller]
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        ensure!(
            pmat.rows().same(pmat.cols()),
            Incompatible,
            "a preconditioner needs a square matrix with equal row and column layouts"
        );
        ensure!(
            !T::IS_COMPLEX && !T::IS_DUAL,
            Unsupported,
            "multigrid needs real scalars, not {}",
            T::NAME
        );
        self.config.check()?;
        let _e = log_event!("PCSetUp");
        self.switch_pattern(pmat.pattern_ids());
        // Gauss-Seidel smoothers keep their colorings in CUDA memory on the same patterns.
        let mut previous: Vec<Option<GaussSeidel<T>>> = match self.state.take() {
            Some(s) => s
                .levels
                .into_iter()
                .map(|l| match l.smoother {
                    LevelSmoother::GaussSeidel(g, _) => Some(g),
                    LevelSmoother::Chebyshev(_) => None,
                })
                .collect(),
            None => Vec::new(),
        };
        let config = self.config;
        if let Some(ns) = &self.null_space {
            ensure!(
                ns.layout().same(pmat.rows()),
                Incompatible,
                "the null space does not have the layout of the matrix"
            );
        }
        // Smoothed aggregation builds the interpolations from the matrix, unless the pattern and
        // the null spaces are those of the last build. Its coarse operators and eigenvalue
        // estimates come with them.
        let (mut fresh, mut fresh_emax, mut sa_border) = (false, Vec::new(), None);
        if let Source::Aggregation(sa) = &mut self.source {
            ensure!(
                config.coarse_operators == CoarseOperators::Galerkin,
                ArgWrong,
                "smoothed aggregation needs Galerkin coarse operators"
            );
            let address =
                |n: &Option<Arc<NullSpace<T>>>| n.as_ref().map_or(0, |n| Arc::as_ptr(n) as usize);
            let key = (
                pmat.rows().clone(),
                pmat.pattern_ids().0,
                pmat.pattern_ids().1,
                address(&self.null_space),
                address(&self.near_null),
            );
            let same = sa.key.as_ref().is_some_and(|k| {
                Arc::ptr_eq(&k.0, &key.0) && (k.1, k.2, k.3, k.4) == (key.1, key.2, key.3, key.4)
            });
            if !same || self.transfers.is_none() {
                let max = config.levels.map_or(usize::MAX, |l| l as usize);
                let built = aggregation::build(
                    pmat,
                    self.null_space.as_deref(),
                    self.near_null.as_deref(),
                    max,
                    config.point_blocks,
                    false,
                    config.aggregation(),
                )?;
                let mut t = Vec::with_capacity(built.interpolations.len());
                for (p, r) in built.interpolations {
                    t.push((Arc::new(p), Arc::new(r)));
                }
                self.transfers = Some((t.len() + 1, t));
                self.state_transfer = None;
                sa.key = Some(key);
                sa.null = built.null;
                self.products = built.products;
                fresh = true;
                fresh_emax = built.emax;
            }
            sa_border = self.null_space.as_ref().map(|_| (false, sa.null.clone()));
        }
        // The null space moved to each level below the finest, coarsest first, by
        // `restrict_state`: the coarsest borders its LU.
        let mut moved: Vec<Vec<Vector<T>>> = Vec::new();
        if let Some(ns) = self.null_space.clone().filter(|_| sa_border.is_none()) {
            moved = vec![Vec::new(); self.levels() - 1];
            let mut states = Vec::new();
            for v in ns.vectors() {
                self.restrict_state(v, &mut states)?;
                for (m, s) in moved.iter_mut().zip(states.drain(..)) {
                    m.push(s);
                }
            }
        }
        // Smoothed aggregation may continue below the hierarchy's coarsest level, fitting the
        // near-null space moved there, up to the levels the settings give.
        let room = config
            .levels
            .map_or(usize::MAX, |l| (l as usize).saturating_sub(self.levels()));
        let may_extend = config.aggregate_coarse
            && room > 0
            && config.coarse_operators == CoarseOperators::Galerkin
            && !matches!(self.source, Source::Aggregation(_));
        let mut near_moved: Vec<Vector<T>> = Vec::new();
        if let Some(near) = self
            .near_null
            .clone()
            .filter(|_| may_extend && self.levels() > 1)
        {
            let mut states = Vec::new();
            for v in near.vectors() {
                self.restrict_state(v, &mut states)?;
                near_moved.extend(states.drain(..1));
            }
        }
        let border = sa_border.or_else(|| {
            self.null_space.as_ref().map(|ns| {
                let coarsest = moved
                    .first()
                    .cloned()
                    .unwrap_or_else(|| ns.vectors().to_vec());
                (ns.has_constant(), coarsest)
            })
        });
        self.transfers(pmat.rows())?;
        let transfers = &self.transfers.as_ref().expect("set by transfers").1;
        // Operators, coarsest first.
        let ops: Vec<Arc<CsrMat<T>>> = match config.coarse_operators {
            CoarseOperators::Galerkin => {
                if self.products.len() != transfers.len() {
                    self.products.clear();
                }
                // Products from the levels' last setup, or smoothed aggregation's for `pmat`.
                let kept = !self.products.is_empty();
                let mut ops = vec![Arc::new(pmat.clone())];
                let mut made = Vec::new();
                for (k, (p, r)) in transfers.iter().enumerate().rev() {
                    let a = ops.last().expect("the finest is there").clone();
                    let rap = if kept {
                        let (ap, rap) = &mut self.products[k];
                        if !fresh {
                            ap.update(&a, p)?;
                            rap.update(r, ap.matrix())?;
                        }
                        rap.matrix().clone()
                    } else {
                        let ap = Product::new(&a, p)?;
                        let rap = Product::new(r, ap.matrix())?;
                        let c = rap.matrix().clone();
                        made.push((ap, rap));
                        c
                    };
                    ops.push(rap);
                }
                if !kept {
                    made.reverse();
                    self.products = made;
                }
                ops.reverse();
                ops
            }
            CoarseOperators::Rediscretize => {
                ensure!(
                    self.operators.len() == transfers.len(),
                    ArgWrong,
                    "{} levels need {} coarse operators, not {}",
                    transfers.len() + 1,
                    transfers.len(),
                    self.operators.len()
                );
                for (k, (a, (p, _))) in self.operators.iter().zip(transfers).enumerate() {
                    ensure!(
                        a.rows().same(p.cols()) && a.cols().same(p.cols()),
                        Incompatible,
                        "coarse operator {k} does not have the layout of its level"
                    );
                }
                let mut ops: Vec<_> = self.operators.iter().cloned().map(Arc::new).collect();
                ops.push(Arc::new(pmat.clone()));
                ops
            }
        };
        let mut all = transfers.clone();
        let mut emax: Vec<Option<f64>> =
            (0..all.len()).map(|k| fresh_emax.get(k).copied()).collect();
        let (mut ops, mut border) = (ops, border);
        if may_extend && ops[0].rows().global_size() > aggregation::COARSE_ROWS {
            let a = ops[0].clone();
            let address =
                |n: &Option<Arc<NullSpace<T>>>| n.as_ref().map_or(0, |n| Arc::as_ptr(n) as usize);
            let key = (
                a.rows().clone(),
                a.pattern_ids().0,
                a.pattern_ids().1,
                address(&self.null_space),
                address(&self.near_null),
            );
            let same = self.below.as_ref().is_some_and(|b| {
                Arc::ptr_eq(&b.key.0, &key.0)
                    && (b.key.1, b.key.2, b.key.3, b.key.4) == (key.1, key.2, key.3, key.4)
            });
            let below_emax = if same {
                // New values on the same pattern: recompute the Galerkin products' values.
                let b = self.below.as_mut().expect("checked above");
                for k in (0..b.products.len()).rev() {
                    let (lower, upper) = b.products.split_at_mut(k + 1);
                    let fine = upper.first().map_or(&a, |(_, rap)| rap.matrix());
                    let (ap, rap) = &mut lower[k];
                    ap.update(fine, &b.transfers[k].0)?;
                    rap.update(&b.transfers[k].1, ap.matrix())?;
                }
                vec![None; b.transfers.len()]
            } else {
                let on_coarsest = |ns: &Arc<NullSpace<T>>, moved: &[Vector<T>], constant| {
                    if all.is_empty() {
                        Ok(ns.clone())
                    } else {
                        NullSpace::new(a.rows(), constant, moved.to_vec()).map(Arc::new)
                    }
                };
                let null = match &self.null_space {
                    Some(ns) => Some(on_coarsest(
                        ns,
                        moved.first().map_or(&[][..], |m| &m[..]),
                        ns.has_constant(),
                    )?),
                    None => None,
                };
                let near = match &self.near_null {
                    Some(ns) => Some(on_coarsest(ns, &near_moved, ns.has_constant())?),
                    None => None,
                };
                let built = aggregation::build(
                    &a,
                    null.as_deref(),
                    near.as_deref(),
                    room.saturating_add(1),
                    config.point_blocks,
                    true,
                    config.aggregation(),
                )?;
                let transfers = built
                    .interpolations
                    .into_iter()
                    .map(|(p, r)| (Arc::new(p), Arc::new(r)))
                    .collect();
                self.below = Some(Below {
                    key,
                    transfers,
                    products: built.products,
                    null: built.null,
                });
                built.emax.into_iter().map(Some).collect()
            };
            let b = self.below.as_ref().expect("set above");
            if !b.transfers.is_empty() {
                let below_ops = b.products.iter().map(|(_, rap)| rap.matrix().clone());
                ops = below_ops.chain(ops).collect();
                all = b.transfers.iter().cloned().chain(all).collect();
                emax = below_emax.into_iter().chain(emax).collect();
                if self.null_space.is_some() {
                    border = Some((false, b.null.clone()));
                }
            }
        } else {
            self.below = None;
        }
        let transfers = &all;
        let mut ops = ops.into_iter();
        let coarse_op = ops.next().expect("at least one level");
        let coarse = CoarseLu::new(&coarse_op, border.as_ref(), config.coarse_solver)?;
        let range = config.chebyshev_range;
        let mut levels = Vec::with_capacity(transfers.len());
        let finest = transfers.len();
        // Each level's null space, for its smoother. As in PETSc, where users attach null spaces
        // to the operators they rediscretize: every level then, else only the finest.
        let mut spaces = Vec::with_capacity(finest);
        for k in 1..=finest {
            let space = match &self.null_space {
                Some(ns) if k == finest => Some(ns.clone()),
                Some(ns) if config.coarse_operators == CoarseOperators::Rediscretize => {
                    let layout = transfers[k - 1].0.rows();
                    let vectors = moved[k].clone();
                    Some(Arc::new(NullSpace::new(
                        layout,
                        ns.has_constant(),
                        vectors,
                    )?))
                }
                _ => None,
            };
            spaces.push(space);
        }
        for (k, ((a, (p, r)), space)) in ops.zip(transfers).zip(spaces).enumerate() {
            // In CUDA memory, the copies happen here rather than in the first cycle.
            for m in [&a, p, r] {
                m.sync_device()?;
            }
            let smoother = match config.smoother {
                Smoother::Chebyshev => LevelSmoother::Chebyshev(Chebyshev::new(
                    &a,
                    config.sweeps as usize,
                    range,
                    config.estimate_steps as usize,
                    space,
                    emax[k],
                    config.point_blocks,
                )?),
                Smoother::GaussSeidel => {
                    let gs = match previous.get_mut(k).and_then(Option::take) {
                        Some(mut g) if g.node_blocks() == config.point_blocks => {
                            g.update(&a)?;
                            g
                        }
                        _ if config.point_blocks => GaussSeidel::with_node_blocks(&a)?,
                        _ => GaussSeidel::new(&a)?,
                    };
                    LevelSmoother::GaussSeidel(gs, config.sweeps as usize)
                }
            };
            levels.push(Level {
                a,
                p: p.clone(),
                r: r.clone(),
                smoother,
            });
        }
        let mut work = Vec::with_capacity(levels.len() + 1);
        let new = |l: &Arc<Layout>, smooth: usize| Work {
            b: Some(Vector::new(l)),
            x: Some(Vector::new(l)),
            r: Vector::new(l),
            smooth: (0..smooth).map(|_| Vector::new(l)).collect(),
        };
        work.push(new(coarse_op.rows(), 0));
        for l in &levels {
            let smooth = match l.smoother {
                LevelSmoother::Chebyshev(_) => 3,
                LevelSmoother::GaussSeidel(..) => 0,
            };
            work.push(new(l.a.rows(), smooth));
        }
        if let Some(w) = work.last_mut() {
            (w.b, w.x) = (None, None);
        }
        if config.view {
            view(&coarse_op, &levels)?;
        }
        self.state = Some(State {
            layout: pmat.rows().clone(),
            levels,
            coarse,
            work: Mutex::new((work, Vec::new())),
        });
        Ok(())
    }

    #[track_caller]
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let Some(s) = &self.state else {
            bail!(ArgWrong, "the preconditioner is not set up");
        };
        ensure!(
            s.layout.same(x.layout()) && s.layout.same(y.layout()),
            Incompatible,
            "the vectors need the layout of the preconditioner matrix"
        );
        let _e = log_event!("PCApply");
        let mut guard = s
            .work
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (work, full) = &mut *guard;
        y.set(T::zero());
        let cycles = match self.config.cycle {
            Cycle::V => 1,
            Cycle::W => 2,
        };
        for c in 0..self.config.cycles {
            cycle(s, work, full, s.levels.len(), x, y, c == 0, cycles)?;
        }
        Ok(())
    }
}

/// Prints each level's rows and nonzeros, finest first, and the operator complexity: the
/// nonzeros of all levels over the finest's. Collective.
fn view<T: Scalar>(coarse: &CsrMat<T>, levels: &[Level<T>]) -> Result<()> {
    let comm = coarse.comm();
    let mut sizes = Vec::with_capacity(levels.len() + 1);
    for a in levels
        .iter()
        .rev()
        .map(|l| &*l.a)
        .chain(std::iter::once(coarse))
    {
        let nnz = comm.all_reduce(a.local_nnz() as u64, oxpetsc_core::ReduceOp::Sum)?;
        sizes.push((a.rows().global_size(), nnz));
    }
    if comm.rank() == 0 {
        let total: u64 = sizes.iter().map(|s| s.1).sum();
        println!(
            "Multigrid: {} levels, operator complexity {:.3}",
            sizes.len(),
            total as f64 / sizes[0].1.max(1) as f64
        );
        for (k, (rows, nnz)) in sizes.iter().enumerate() {
            println!("  level {k}: {rows} rows, {nnz} nonzeros");
        }
    }
    Ok(())
}

/// One cycle on level `l` for `A_l x = b` from `x`, or from zero if `zero`: smooth, correct
/// from the coarser level `cycles` times (once above the coarsest), and smooth again.
#[allow(clippy::too_many_arguments)]
fn cycle<T: Scalar>(
    s: &State<T>,
    work: &mut [Work<T>],
    full: &mut Vec<T>,
    l: usize,
    b: &Vector<T>,
    x: &mut Vector<T>,
    zero: bool,
    cycles: usize,
) -> Result<()> {
    if l == 0 {
        return s.coarse.solve(b, x, full);
    }
    let level = &s.levels[l - 1];
    let (lower, here) = work.split_at_mut(l);
    let w = &mut here[0];
    level.smoother.smooth(&level.a, b, x, zero, &mut w.smooth)?;
    level.a.mult(x, &mut w.r)?;
    w.r.aypx(-T::one(), b)?;
    let below = &mut lower[l - 1];
    let (mut bc, mut xc) = (
        below.b.take().expect("coarse levels keep b"),
        below.x.take().expect("coarse levels keep x"),
    );
    let result = (|| {
        level.r.mult(&w.r, &mut bc)?;
        xc.set(T::zero());
        let n = if l == 1 { 1 } else { cycles };
        for k in 0..n {
            cycle(s, lower, full, l - 1, &bc, &mut xc, k == 0, cycles)?;
        }
        level.p.mult_add(&xc, x)
    })();
    let below = &mut lower[l - 1];
    (below.b, below.x) = (Some(bc), Some(xc));
    result?;
    level
        .smoother
        .smooth(&level.a, b, x, false, &mut here[0].smooth)
}

// The coarse LU needs faer.
#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::*;
    use oxpetsc_core::Comm;
    use oxpetsc_mat::MatBuilder;

    /// A 2-D convection-diffusion operator on an `m` by `m` grid: not symmetric.
    fn convection(m: i64) -> CsrMat<f64> {
        let layout = Layout::from_global(&Comm::serial(), m * m).unwrap();
        let mut b = MatBuilder::<f64>::square(&layout);
        for row in 0..m * m {
            let (i, j) = (row / m, row % m);
            b.add(row, row, 4.0).unwrap();
            for (r, c, v) in [
                (i - 1, j, -1.3),
                (i + 1, j, -0.7),
                (i, j - 1, -1.2),
                (i, j + 1, -0.8),
            ] {
                if (0..m).contains(&r) && (0..m).contains(&c) {
                    b.add(row, r * m + c, v).unwrap();
                }
            }
        }
        b.assemble().unwrap()
    }

    fn interpolation(mg: &Mg<f64>) -> Arc<CsrMat<f64>> {
        mg.transfers.as_ref().unwrap().1[0].0.clone()
    }

    #[test]
    fn keeps_what_two_patterns_built() -> Result<()> {
        // A matrix and its transpose, alternately, as adjoints with recomputed steps solve.
        let a = convection(40);
        let at = a.transpose()?;
        let mut mg = Mg::<f64>::new(Config::default());
        mg.set_aggregation();
        mg.setup(&a)?;
        let pa = interpolation(&mg);
        mg.setup(&at)?;
        let pt = interpolation(&mg);
        assert!(!Arc::ptr_eq(&pa, &pt));
        mg.setup(&a)?;
        assert!(Arc::ptr_eq(&interpolation(&mg), &pa));
        mg.setup(&at)?;
        assert!(Arc::ptr_eq(&interpolation(&mg), &pt));
        // New values on a kept pattern keep its build.
        let mut a2 = a.clone();
        a2.shift(1.0)?;
        mg.setup(&a2)?;
        assert!(Arc::ptr_eq(&interpolation(&mg), &pa));
        Ok(())
    }
}
