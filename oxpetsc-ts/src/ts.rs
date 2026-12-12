//! The time stepper: forward runs, recorded runs, and their discrete adjoints.

use crate::checkpoint::{Cams, Kind as CpKind, Revolve, Schedule, StoreAll};
use crate::methods::{Arkimex, Bdf, BdfStart, Dirk, Rk};
use crate::model::{Cost, Model, Part, TerminalOf};
use crate::problem::{Kind, Problem, Tan};
use crate::tableau;
use crate::tape::{Eval, Method, Op, Ops, StepContext, Tape, Window, take};
use oxpetsc_core::{Comm, Options, RealScalar, ReduceOp, Result, bail, cfmt, ensure, log_event};
use oxpetsc_dm::{Da, DaBuilder};
use oxpetsc_mat::CsrMat;
use oxpetsc_snes::Snes;
use oxpetsc_vec::Vector;

/// The integrator families (`-ts_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TsType {
    /// Backward Euler, the DIRK tableau `beuler`.
    Beuler,
    /// Crank-Nicolson, the DIRK tableau `cn`.
    Cn,
    /// Diagonally implicit Runge-Kutta, with `-ts_dirk_type`.
    Dirk,
    /// Explicit Runge-Kutta, with `-ts_rk_type`.
    Rk,
    /// Additive Runge-Kutta IMEX, with `-ts_arkimex_type`.
    Arkimex,
    /// Variable-step BDF, with `-ts_bdf_order`.
    Bdf,
}

oxpetsc_core::option_choices!(TsType {
    "beuler" => TsType::Beuler,
    "cn" => TsType::Cn,
    "dirk" => TsType::Dirk,
    "rk" => TsType::Rk,
    "arkimex" => TsType::Arkimex,
    "bdf" => TsType::Bdf,
});

oxpetsc_core::option_choices!(BdfStart {
    "half" => BdfStart::Half,
    "dirk" => BdfStart::Dirk,
});

/// The step size controllers (`-ts_adapt_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptType {
    /// Fixed steps.
    None,
    /// PETSc's `basic` controller from an embedded error estimate.
    Basic,
}

oxpetsc_core::option_choices!(AdaptType {
    "none" => AdaptType::None,
    "basic" => AdaptType::Basic,
});

/// How the run ends at the final time (`-ts_exact_final_time`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactFinalTime {
    /// Steps shrink so that the last one ends at the final time.
    MatchStep,
    /// The last step may pass the final time.
    StepOver,
}

oxpetsc_core::option_choices!(ExactFinalTime {
    "matchstep" => ExactFinalTime::MatchStep,
    "stepover" => ExactFinalTime::StepOver,
});

/// Where a recorded run keeps its trajectory (`-ts_trajectory_type`). Only memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrajectoryType {
    /// In memory.
    Memory,
}

oxpetsc_core::option_choices!(TrajectoryType { "memory" => TrajectoryType::Memory });

/// The schedule of a memory limit (`-ts_trajectory_memory_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointSchedule {
    /// Binomial checkpointing with `-ts_trajectory_max_cps_ram` checkpoints of one kind.
    Revolve,
    /// Checkpoints of both kinds within `-ts_trajectory_max_units_ram` vectors.
    Cams,
}

oxpetsc_core::option_choices!(CheckpointSchedule {
    "revolve" => CheckpointSchedule::Revolve,
    "cams" => CheckpointSchedule::Cams,
});

/// Why a run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TsConvergedReason {
    /// The step limit was reached.
    Its,
    /// The final time was reached.
    Time,
}

/// Statistics of a forward run.
#[derive(Clone, Copy, Debug, Default)]
pub struct TsInfo {
    /// The accepted steps.
    pub steps: usize,
    /// The rejected step attempts.
    pub rejected: usize,
    /// The failed nonlinear solves.
    pub snes_failures: usize,
    /// The Newton iterations.
    pub nonlinear_iterations: usize,
    /// The linear iterations of the Newton steps.
    pub linear_iterations: usize,
    /// The time at the end.
    pub time: f64,
    /// Why the run stopped; `None` for no steps.
    pub reason: Option<TsConvergedReason>,
}

/// Statistics of a sweep over a recording: an adjoint, a Hessian product, or a tangent.
#[derive(Clone, Copy, Debug, Default)]
pub struct AdjointInfo {
    /// The steps swept.
    pub steps: usize,
    /// The forward steps computed again.
    pub recomputed: usize,
    /// The transposed linear solves.
    pub transposed_solves: usize,
    /// The linear solves for tangents.
    pub tangent_solves: usize,
    /// Their linear iterations.
    pub linear_iterations: usize,
}

#[derive(Clone, Copy, Debug)]
struct Adapt {
    kind: Option<AdaptType>,
    safety: f64,
    reject_safety: f64,
    clip: [f64; 2],
    dt_min: f64,
    dt_max: f64,
    scale_solve_failed: f64,
    matchstep: [f64; 2],
}

impl Adapt {
    /// PETSc's `TSAdaptChoose_Basic()`: whether to accept a step of size `h` and the next size.
    fn choose(&self, h: f64, enorm: Option<f64>, order: usize, last_accepted: bool) -> (bool, f64) {
        let Some(enorm) = enorm else {
            return (true, h);
        };
        let mut safety = self.safety;
        let accept = if enorm > 1.0 {
            if !last_accepted {
                safety *= self.reject_safety;
            }
            h < (1.0 + f64::EPSILON.sqrt()) * self.dt_min
        } else {
            true
        };
        let hfac = if enorm > 0.0 {
            safety * enorm.powf(-1.0 / order as f64)
        } else {
            f64::INFINITY
        };
        let h_lte = h * clip(hfac, self.clip[0], self.clip[1]);
        (accept, clip(h_lte, self.dt_min, self.dt_max))
    }
}

/// PETSc's `PetscClipInterval()`.
fn clip(x: f64, a: f64, b: f64) -> f64 {
    a.max(x.min(b))
}

#[derive(Clone, Copy, Debug)]
struct Config {
    ts_type: TsType,
    t0: f64,
    dt: f64,
    max_time: f64,
    max_steps: usize,
    exact_final_time: ExactFinalTime,
    max_reject: usize,
    max_snes_failures: usize,
    atol: f64,
    rtol: f64,
    adapt: Adapt,
    monitor: bool,
    adjoint_monitor: bool,
    solution_only: bool,
    max_cps: Option<usize>,
    max_units: Option<usize>,
    schedule: CheckpointSchedule,
}

impl Config {
    /// The first step, shortened to end at the final time as PETSc's `TSSolve()` does.
    fn first_dt(&self, t: f64) -> f64 {
        let dt = self.dt;
        if self.exact_final_time != ExactFinalTime::MatchStep {
            return dt;
        }
        let maxdt = self.max_time - t;
        let close = (dt - maxdt).abs() <= 10.0 * f64::EPSILON * dt.abs().max(maxdt.abs());
        if dt >= maxdt || close { maxdt } else { dt }
    }

    /// The next step after an accepted one ending at `t`, as PETSc's `TSAdaptChoose()` adjusts it
    /// near the final time.
    fn match_step(&self, t: f64, h1: f64) -> f64 {
        if self.exact_final_time != ExactFinalTime::MatchStep {
            return h1;
        }
        let (a, b) = (1.0 + self.adapt.matchstep[0], self.adapt.matchstep[1]);
        let tmax = self.max_time;
        let (tend, hmax) = (t + h1, tmax - t);
        let mut next = h1;
        if t < tmax && tend > tmax {
            next = hmax;
        }
        if t < tmax && tend < tmax && h1 * b > hmax {
            next = hmax / 2.0;
        }
        if t < tmax && tend < tmax && h1 * a > hmax {
            next = hmax;
        }
        next
    }

    fn done(&self, steps: usize, t: f64) -> Option<TsConvergedReason> {
        if steps >= self.max_steps {
            Some(TsConvergedReason::Its)
        } else if t >= self.max_time {
            Some(TsConvergedReason::Time)
        } else {
            None
        }
    }
}

/// A time stepper for models given point by point on a grid (PETSc's `TS`), with discrete
/// adjoints from a record of each step's vector operations (design decision 10).
///
/// [`Ts::solve`] integrates a [`Model`] from an initial state. [`Ts::solve_recorded`] also keeps
/// what its adjoint needs, and [`Recording::adjoint`] then computes gradients of functions of the
/// final state with respect to the initial state and the parameters.
///
/// The defaults are PETSc's where it has one: a step of 0.1, a final time of 5, tolerances
/// `atol = rtol = 1e-4` for adaptive steps, and the steps matched to the final time. The default
/// type is `rk` with `3bs`.
///
/// # Examples
///
/// Exponential decay `u' = -p u` on a single point, and the gradient of `u(1)`.
///
/// ```
/// use oxpetsc_core::{Comm, Scalar};
/// use oxpetsc_dm::Patch;
/// use oxpetsc_ts::{Model, Params, Terms, Ts, TsType};
///
/// struct Decay;
/// impl Model<1> for Decay {
///     fn eval<S: Scalar>(&self, _t: f64, u: &Patch<S, 1>, p: &Params<S>, eq: &mut Terms<S, 1>) {
///         eq.stiff = [-p.global(0) * u.center()[0]];
///     }
/// }
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let comm = Comm::serial();
/// let da = Ts::<f64>::system_grid(&comm, 1)?;
/// let mut u = da.global_vector::<f64>();
/// u.set(1.0);
/// let mut ts = Ts::<f64>::new(&comm);
/// ts.set_type(TsType::Cn).set_time_step(0.01).set_max_time(1.0);
/// let mut rec = ts.solve_recorded(&da, &Decay, &[2.0], &mut u)?;
/// let mut lambda = vec![da.global_vector::<f64>()];
/// lambda[0].set(1.0);
/// let mut mu = vec![vec![0.0]];
/// rec.adjoint(&mut lambda, &mut mu)?;
/// // u(1) = exp(-2): du(1)/du(0) = exp(-2), du(1)/dp = -exp(-2).
/// assert!((lambda[0].as_slice()[0] - (-2.0_f64).exp()).abs() < 1e-4);
/// assert!((mu[0][0] + (-2.0_f64).exp()).abs() < 1e-4);
/// # Ok(())
/// # }
/// ```
pub struct Ts<T: RealScalar> {
    comm: Comm,
    prefix: String,
    cfg: Config,
    rk_type: String,
    dirk_type: String,
    arkimex_type: String,
    bdf: (usize, BdfStart, bool),
    snes: Snes<T>,
    method: Option<Box<dyn Method<T>>>,
    custom: bool,
}

impl<T: RealScalar> Ts<T> {
    /// Creates a time stepper with the default settings.
    pub fn new(comm: &Comm) -> Self {
        Ts {
            comm: comm.clone(),
            prefix: String::new(),
            cfg: Config {
                ts_type: TsType::Rk,
                t0: 0.0,
                dt: 0.1,
                max_time: 5.0,
                max_steps: usize::MAX,
                exact_final_time: ExactFinalTime::MatchStep,
                max_reject: 10,
                max_snes_failures: 1,
                atol: 1e-4,
                rtol: 1e-4,
                adapt: Adapt {
                    kind: None,
                    safety: 0.9,
                    reject_safety: 0.5,
                    clip: [0.1, 10.0],
                    dt_min: 1e-20,
                    dt_max: 1e20,
                    scale_solve_failed: 0.25,
                    matchstep: [0.01, 2.0],
                },
                monitor: false,
                adjoint_monitor: false,
                solution_only: false,
                max_cps: None,
                max_units: None,
                schedule: CheckpointSchedule::Revolve,
            },
            rk_type: "3bs".to_owned(),
            dirk_type: "es213sal".to_owned(),
            arkimex_type: "3".to_owned(),
            bdf: (2, BdfStart::Half, true),
            snes: Snes::new(comm),
            method: None,
            custom: false,
        }
    }

    /// A grid of one point with `n` values, for a system of a few unknowns on one process.
    ///
    /// # Errors
    ///
    /// `Unsupported` on more than one process, and errors of [`Da`] construction.
    #[track_caller]
    pub fn system_grid(comm: &Comm, n: usize) -> Result<Da> {
        ensure!(
            comm.size() == 1,
            Unsupported,
            "a system on a grid of one point runs on one process, not {}",
            comm.size()
        );
        DaBuilder::new_1d(comm, 1).dof(n).stencil_width(0).build()
    }

    /// Sets the prefix of the options [`Ts::set_from_options`] reads, for this stepper and its
    /// solvers.
    pub fn set_options_prefix(&mut self, prefix: &str) -> &mut Self {
        self.prefix = prefix.trim_start_matches('-').to_owned();
        self.snes.set_options_prefix(&self.prefix);
        self
    }

    /// Sets the integrator family.
    pub fn set_type(&mut self, ts_type: TsType) -> &mut Self {
        self.cfg.ts_type = ts_type;
        self.custom = false;
        self
    }

    /// Sets the RK method by its registered name.
    pub fn set_rk_type(&mut self, name: &str) -> &mut Self {
        name.clone_into(&mut self.rk_type);
        self
    }

    /// Sets the DIRK method by its registered name.
    pub fn set_dirk_type(&mut self, name: &str) -> &mut Self {
        name.clone_into(&mut self.dirk_type);
        self
    }

    /// Sets the ARKIMEX method by its registered name.
    pub fn set_arkimex_type(&mut self, name: &str) -> &mut Self {
        name.clone_into(&mut self.arkimex_type);
        self
    }

    /// Sets the order of BDF, 1 to 6, and how it starts.
    pub fn set_bdf_order(&mut self, order: usize, start: BdfStart) -> &mut Self {
        self.bdf.0 = order;
        self.bdf.1 = start;
        self
    }

    /// Sets the initial time.
    pub fn set_time(&mut self, t: f64) -> &mut Self {
        self.cfg.t0 = t;
        self
    }

    /// Sets the (initial) step size.
    pub fn set_time_step(&mut self, dt: f64) -> &mut Self {
        self.cfg.dt = dt;
        self
    }

    /// Sets the final time.
    pub fn set_max_time(&mut self, t: f64) -> &mut Self {
        self.cfg.max_time = t;
        self
    }

    /// Sets the step limit.
    pub fn set_max_steps(&mut self, steps: usize) -> &mut Self {
        self.cfg.max_steps = steps;
        self
    }

    /// Sets how the run ends at the final time.
    pub fn set_exact_final_time(&mut self, mode: ExactFinalTime) -> &mut Self {
        self.cfg.exact_final_time = mode;
        self
    }

    /// Sets the step controller; the default is `basic` for methods with an embedded method
    /// and `none` otherwise, as in PETSc.
    pub fn set_adapt_type(&mut self, adapt: AdaptType) -> &mut Self {
        self.cfg.adapt.kind = Some(adapt);
        self
    }

    /// Sets the absolute and relative tolerances of adaptive steps.
    pub fn set_tolerances(&mut self, atol: f64, rtol: f64) -> &mut Self {
        (self.cfg.atol, self.cfg.rtol) = (atol, rtol);
        self
    }

    /// The nonlinear solver of implicit stages, whose linear solver also solves the transposed
    /// systems of the adjoint.
    pub fn snes_mut(&mut self) -> &mut Snes<T> {
        &mut self.snes
    }

    /// Uses an integrator of the caller's, in place of [`TsType`].
    #[cfg(feature = "unstable-method")]
    pub fn set_method(&mut self, method: Box<dyn Method<T>>) -> &mut Self {
        self.method = Some(method);
        self.custom = true;
        self
    }

    /// Reads the options listed in the [crate documentation](crate#options), and those of
    /// [`Snes::set_from_options`].
    ///
    /// # Errors
    ///
    /// - `Options` if an option has an invalid value.
    /// - Errors of [`Snes::set_from_options`].
    pub fn set_from_options(&mut self, options: &Options) -> Result<()> {
        let o = options.with_prefix(&self.prefix);
        let c = &mut self.cfg;
        o.section("Time stepper (TS)");
        let ts_type = o.read("ts_type", c.ts_type, "integrator family")?;
        if ts_type != c.ts_type || o.contains("ts_type") {
            c.ts_type = ts_type;
            self.custom = false;
        }
        self.rk_type = o.read("ts_rk_type", self.rk_type.clone(), "RK method")?;
        self.dirk_type = o.read("ts_dirk_type", self.dirk_type.clone(), "DIRK method")?;
        let ark = "ARKIMEX method";
        self.arkimex_type = o.read("ts_arkimex_type", self.arkimex_type.clone(), ark)?;
        self.bdf.0 = o.read("ts_bdf_order", self.bdf.0, "order of BDF, 1 to 6")?;
        let start = "start of BDF: half (PETSc's half step) or dirk";
        self.bdf.1 = o.read("ts_bdf_start", self.bdf.1, start)?;
        let ex = "BDF guesses each step by extrapolating the past states";
        self.bdf.2 = o.read("ts_bdf_initial_guess_extrapolate", self.bdf.2, ex)?;
        c.t0 = o.read("ts_init_time", c.t0, "initial time")?;
        c.dt = o.read("ts_time_step", c.dt, "initial step size")?;
        c.max_time = o.read("ts_max_time", c.max_time, "final time")?;
        let max_steps = o.read_optional::<usize>("ts_max_steps", "none", "step limit")?;
        c.max_steps = max_steps.unwrap_or(c.max_steps);
        let exact = "end at the final time or step over it";
        c.exact_final_time = o.read("ts_exact_final_time", c.exact_final_time, exact)?;
        let rejects = "rejected attempts of one step before the run stops";
        c.max_reject = o.read("ts_max_reject", c.max_reject, rejects)?;
        let failures = "failed nonlinear solves before the run stops";
        c.max_snes_failures = o.read("ts_max_snes_failures", c.max_snes_failures, failures)?;
        c.atol = o.read("ts_atol", c.atol, "absolute tolerance of adaptive steps")?;
        c.rtol = o.read("ts_rtol", c.rtol, "relative tolerance of adaptive steps")?;
        c.monitor = o.read("ts_monitor", c.monitor, "print each step")?;
        let adj = "print each step of the adjoint";
        c.adjoint_monitor = o.read("ts_adjoint_monitor", c.adjoint_monitor, adj)?;
        o.section("Step size controller (TSAdapt)");
        let default = "basic with an embedded method, none otherwise";
        let kind = o.read_optional("ts_adapt_type", default, "step size controller")?;
        c.adapt.kind = kind.or(c.adapt.kind);
        let a = &mut c.adapt;
        a.safety = o.read("ts_adapt_safety", a.safety, "safety factor of the new step")?;
        let rs = "further safety factor after a rejection";
        a.reject_safety = o.read("ts_adapt_reject_safety", a.reject_safety, rs)?;
        let clip = "bounds of the step size change";
        let cl = o.read("ts_adapt_clip", a.clip.to_vec(), clip)?;
        ensure!(cl.len() == 2, Options, "-ts_adapt_clip needs two values");
        a.clip = [cl[0], cl[1]];
        a.dt_min = o.read("ts_adapt_dt_min", a.dt_min, "smallest step")?;
        a.dt_max = o.read("ts_adapt_dt_max", a.dt_max, "largest step")?;
        let sf = "step size factor after a failed nonlinear solve";
        a.scale_solve_failed = o.read("ts_adapt_scale_solve_failed", a.scale_solve_failed, sf)?;
        o.section("Trajectory and checkpoints (TSTrajectory)");
        o.read(
            "ts_trajectory_type",
            TrajectoryType::Memory,
            "where the trajectory is kept",
        )?;
        let so = "checkpoints hold states only, and the adjoint recomputes each step";
        c.solution_only = o.read("ts_trajectory_solution_only", c.solution_only, so)?;
        let cps = "checkpoints in memory, counting the initial state";
        c.max_cps = o.read_optional("ts_trajectory_max_cps_ram", "all", cps)?;
        let units = "vectors in checkpoints, for the cams schedule";
        c.max_units = o.read_optional("ts_trajectory_max_units_ram", "all", units)?;
        let sched = "schedule under a memory limit";
        c.schedule = o.read("ts_trajectory_memory_type", c.schedule, sched)?;
        self.snes.set_from_options(options)
    }

    /// Builds the integrator from the settings.
    fn setup(&mut self) -> Result<()> {
        if self.custom {
            return Ok(());
        }
        let c = &self.cfg;
        let dirk = |name| -> Result<Box<dyn Method<T>>> {
            Ok(Box::new(Dirk {
                tab: tableau::dirk(name)?,
            }))
        };
        self.method = Some(match c.ts_type {
            TsType::Beuler => dirk("beuler")?,
            TsType::Cn => dirk("cn")?,
            TsType::Dirk => dirk(&self.dirk_type)?,
            TsType::Rk => Box::new(Rk {
                tab: tableau::rk(&self.rk_type)?,
            }),
            TsType::Arkimex => Box::new(Arkimex {
                tab: tableau::arkimex(&self.arkimex_type)?,
            }),
            TsType::Bdf => {
                let (order, start, extrapolate) = self.bdf;
                ensure!(
                    (1..=6).contains(&order),
                    ArgWrong,
                    "BDF order {order} is not implemented; use 1 to 6"
                );
                Box::new(Bdf {
                    order,
                    start,
                    extrapolate,
                    dirk: Dirk {
                        tab: tableau::dirk("es324sal")?,
                    },
                })
            }
        });
        Ok(())
    }

    /// The configuration with the controller resolved.
    fn resolved(&self) -> Result<Config> {
        let mut cfg = self.cfg;
        let method = self.method.as_deref().expect("set up");
        let kind = cfg.adapt.kind.unwrap_or(if method.has_error_estimate() {
            AdaptType::Basic
        } else {
            AdaptType::None
        });
        ensure!(
            kind == AdaptType::None || method.has_error_estimate(),
            Unsupported,
            "adaptive steps need an embedded method, which {} does not have",
            method.name()
        );
        cfg.adapt.kind = Some(kind);
        if cfg.ts_type == TsType::Bdf && !self.custom {
            // As PETSc's TSSetUp_BDF: steps grow at most twofold.
            cfg.adapt.clip[1] = cfg.adapt.clip[1].min(2.0);
        }
        ensure!(
            cfg.dt > 0.0,
            ArgWrong,
            "the step size {} must be positive",
            cfg.dt
        );
        Ok(cfg)
    }

    fn start<'a, M: Model<D>, const D: usize>(
        &'a mut self,
        da: &'a Da,
        model: &'a M,
        params: &'a [f64],
        u: &Vector<T>,
    ) -> Result<(Run<'a, T, M, D>, Config)> {
        ensure!(
            da.dof() == D && u.layout().same(da.layout()),
            Incompatible,
            "the model has {D} values per point and the state needs the grid's layout; the grid \
             has {}",
            da.dof()
        );
        self.setup()?;
        let cfg = self.resolved()?;
        let mut run = Run {
            problem: Problem::new(da, model, params)?,
            snes: &mut self.snes,
            method: self.method.as_deref_mut().expect("set up"),
            pool: Vec::new(),
            tol: (cfg.atol, cfg.rtol),
            stats: TsInfo::default(),
        };
        if cfg.ts_type == TsType::Arkimex && !self.custom {
            run.check_unit_mass(cfg.t0, u)?;
        }
        Ok((run, cfg))
    }

    /// Integrates `model` with `params` from the state `u` at the initial time, leaving the final
    /// state in `u`. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `u` and the grid do not match the model.
    /// - `Unsupported` for adaptive steps without an embedded method.
    /// - `NotConverged` if a stage solve fails more often than `-ts_max_snes_failures` allows or
    ///   a step is rejected more often than `-ts_max_reject` allows.
    /// - Errors of the solvers.
    pub fn solve<M: Model<D>, const D: usize>(
        &mut self,
        da: &Da,
        model: &M,
        params: &[f64],
        u: &mut Vector<T>,
    ) -> Result<TsInfo> {
        let rank0 = self.comm.rank() == 0;
        let (mut run, cfg) = self.start(da, model, params, u)?;
        run.forward(&cfg, rank0, u, None)
    }

    /// Integrates as [`Ts::solve`] and keeps what the adjoint needs, under the memory limit of
    /// the trajectory options. Collective.
    ///
    /// # Errors
    ///
    /// As [`Ts::solve`], and `Unsupported` for a memory limit with adaptive steps.
    pub fn solve_recorded<'a, M: Model<D>, const D: usize>(
        &'a mut self,
        da: &'a Da,
        model: &'a M,
        params: &'a [f64],
        u: &mut Vector<T>,
    ) -> Result<Recording<'a, T, M, D>> {
        let rank0 = self.comm.rank() == 0;
        let (mut run, cfg) = self.start(da, model, params, u)?;
        let kind = if cfg.solution_only {
            CpKind::State
        } else {
            CpKind::Tape
        };
        let fixed = cfg.adapt.kind == Some(AdaptType::None);
        let limited = cfg.max_cps.is_some() || cfg.max_units.is_some();
        ensure!(
            fixed || !limited,
            Unsupported,
            "a checkpoint memory limit needs fixed steps; adaptive runs store every step"
        );
        let mut rec = RecState {
            plan: Plan::All(kind),
            pending_cams: None,
            cams: None,
            cps: Vec::new(),
            times: Vec::new(),
            dts: Vec::new(),
            last: None,
        };
        let mut schedule: Box<dyn Schedule> = Box::new(StoreAll(kind));
        let mut free = usize::MAX;
        if limited {
            let n = cfg.count_steps();
            match (cfg.schedule, cfg.max_cps, cfg.max_units) {
                (CheckpointSchedule::Cams, _, Some(units)) => {
                    ensure!(
                        units >= 1,
                        ArgWrong,
                        "-ts_trajectory_max_units_ram must be positive"
                    );
                    rec.pending_cams = Some((n, units));
                    rec.plan = Plan::At(vec![Some(CpKind::State)]);
                }
                (CheckpointSchedule::Cams, _, None) => bail!(
                    Options,
                    "the cams schedule needs -ts_trajectory_max_units_ram"
                ),
                (CheckpointSchedule::Revolve, Some(cps), _) => {
                    ensure!(
                        cps >= 1,
                        ArgWrong,
                        "-ts_trajectory_max_cps_ram must be positive"
                    );
                    if cps - 1 < n.saturating_sub(1) {
                        schedule = Box::new(Revolve(kind));
                        free = cps - 1;
                        rec.plan = Plan::At(spine(&mut *schedule, n, free, kind));
                    }
                }
                (CheckpointSchedule::Revolve, None, _) => bail!(
                    Options,
                    "the revolve schedule needs -ts_trajectory_max_cps_ram"
                ),
            }
        }
        let mut u0 = u.duplicate();
        u0.copy_from(u)?;
        let w0 = Window {
            t: cfg.t0,
            u: u0,
            past: Vec::new(),
        };
        let info = run.forward(&cfg, rank0, u, Some(&mut rec))?;
        if let Some((sched, f)) = rec.cams.take() {
            schedule = sched;
            free = f;
        }
        Ok(Recording {
            run,
            cfg,
            rec,
            schedule,
            free,
            info,
            rank0,
            w0,
            spent: false,
            tan: Vec::new(),
        })
    }
}

impl Config {
    /// The number of steps of a run with fixed steps.
    fn count_steps(&self) -> usize {
        let mut t = self.t0;
        let mut dt = self.first_dt(t);
        let mut steps = 0;
        while self.done(steps, t).is_none() {
            let next = self.match_step(t + dt, dt);
            t += dt;
            dt = next;
            steps += 1;
        }
        steps
    }
}

/// The checkpoints a forward run stores for a schedule: those along the right edge of the
/// reversal's recursion.
fn spine(schedule: &mut dyn Schedule, n: usize, free: usize, kind0: CpKind) -> Vec<Option<CpKind>> {
    let mut plan = vec![None; n.max(1)];
    plan[0] = Some(kind0);
    let (mut pos, mut free, mut tape) = (0, free, kind0 == CpKind::Tape);
    while n - pos > 1 {
        match schedule.split(n - pos, free, tape) {
            Some((m, k)) if m >= 1 && m < n - pos => {
                pos += m;
                plan[pos] = Some(k);
                free = free.saturating_sub(schedule.units(k));
                tape = k == CpKind::Tape;
            }
            _ => break,
        }
    }
    plan
}

enum Plan {
    All(CpKind),
    At(Vec<Option<CpKind>>),
}

enum Checkpoint<T: RealScalar> {
    State(Window<T>),
    Tape(Tape<T>),
}

struct RecState<T: RealScalar> {
    plan: Plan,
    // Steps and units of a cams schedule, built when the first record shows its size.
    pending_cams: Option<(usize, usize)>,
    cams: Option<(Box<dyn Schedule>, usize)>,
    cps: Vec<Option<Checkpoint<T>>>,
    times: Vec<f64>,
    dts: Vec<f64>,
    // The record of the latest step, kept for the first step of the adjoint.
    last: Option<Tape<T>>,
}

impl<T: RealScalar> RecState<T> {
    fn kind_at(&self, p: usize) -> Option<CpKind> {
        match &self.plan {
            Plan::All(k) => Some(*k),
            Plan::At(v) => v.get(p).copied().flatten(),
        }
    }

    fn set(&mut self, p: usize, cp: Checkpoint<T>, pool: &mut Vec<Vector<T>>) {
        while self.cps.len() <= p {
            self.cps.push(None);
        }
        if let Some(old) = self.cps[p].replace(cp) {
            recycle(old, pool);
        }
    }
}

fn recycle<T: RealScalar>(cp: Checkpoint<T>, pool: &mut Vec<Vector<T>>) {
    match cp {
        Checkpoint::State(w) => w.recycle(pool),
        Checkpoint::Tape(t) => t.recycle(pool),
    }
}

/// An accepted attempt at a step: its record, error estimate, and the estimate's order.
type Attempt<T> = (Tape<T>, Option<f64>, usize);

/// The tangents of a window's states, in a second-order sweep.
type WindowTangents<T> = Option<Vec<Vector<T>>>;

/// The model, solvers, and integrator of a run.
struct Run<'a, T: RealScalar, M, const D: usize> {
    problem: Problem<'a, T, M, D>,
    snes: &'a mut Snes<T>,
    method: &'a mut dyn Method<T>,
    pool: Vec<Vector<T>>,
    tol: (f64, f64),
    stats: TsInfo,
}

/// The model and solvers as [`Ops`] for one step.
struct StepOps<'p, 'a, T: RealScalar, M, const D: usize> {
    problem: &'p mut Problem<'a, T, M, D>,
    snes: &'p mut Snes<T>,
    tol: (f64, f64),
    stats: &'p mut TsInfo,
}

impl<T: RealScalar, M: Model<D>, const D: usize> Ops<T> for StepOps<'_, '_, T, M, D> {
    fn eval(&mut self, t: f64, eval: Eval, x: &Vector<T>, out: &mut Vector<T>) -> Result<()> {
        self.problem.eval(t, eval_kind(eval), x, out)
    }

    fn newton(
        &mut self,
        t: f64,
        part: Part,
        shift: f64,
        z: &Vector<T>,
        x: &mut Vector<T>,
    ) -> Result<bool> {
        let kind = Kind::Stage(part, shift, z.cpu()?);
        let info = self.problem.solve_stage(self.snes, t, kind, x)?;
        self.stats.nonlinear_iterations += info.iterations;
        self.stats.linear_iterations += info.linear_iterations;
        Ok(info.reason.converged())
    }

    fn error_norm(&self, u: &Vector<T>, y: &Vector<T>) -> Result<f64> {
        let (atol, rtol) = self.tol;
        let mut sums = [0.0, 0.0];
        for (&u, &y) in u.cpu()?.iter().zip(y.cpu()?) {
            let err = (y - u).abs().to_f64();
            let tol = atol + rtol * u.abs().to_f64().max(y.abs().to_f64());
            if tol > 0.0 {
                sums[0] += (err / tol).powi(2);
                sums[1] += 1.0;
            }
        }
        u.comm().all_reduce_in_place(&mut sums, ReduceOp::Sum)?;
        Ok((sums[0] / sums[1]).sqrt())
    }
}

fn eval_kind<'v, T>(eval: Eval) -> Kind<'v, T> {
    match eval {
        Eval::Terms(p) => Kind::Rhs(p),
        Eval::Explicit => Kind::Explicit,
    }
}

impl<'a, T: RealScalar, M: Model<D>, const D: usize> Run<'a, T, M, D> {
    /// One attempt at a step: its record and error estimate, or `None` if a stage solve failed.
    fn attempt(
        &mut self,
        w: &Window<T>,
        t: f64,
        dt: f64,
        estimate: bool,
        retry: bool,
    ) -> Result<Option<Attempt<T>>> {
        let _e = log_event!("TSStep");
        let mut ops = StepOps {
            problem: &mut self.problem,
            snes: &mut *self.snes,
            tol: self.tol,
            stats: &mut self.stats,
        };
        let mut cx = StepContext::new(&mut ops, &mut self.pool, w, estimate, retry)?;
        match self.method.step(&mut cx, t, dt)? {
            None => {
                cx.discard();
                Ok(None)
            }
            Some(step) => {
                let (error, order) = (step.error, step.order);
                Ok(Some((cx.finish(step), error, order)))
            }
        }
    }

    /// The record of a step with a known size, as the adjoint replays it.
    fn replay(&mut self, w: &Window<T>, t: f64, dt: f64) -> Result<Tape<T>> {
        match self.attempt(w, t, dt, false, false)? {
            Some((tape, _, _)) => Ok(tape),
            None => bail!(
                NotConverged,
                "a stage solve failed when step at time {t} was replayed"
            ),
        }
    }

    /// ARKIMEX needs unit mass, as PETSc's checks in debug builds.
    fn check_unit_mass(&mut self, t: f64, u: &Vector<T>) -> Result<()> {
        let mut m = u.duplicate();
        self.problem.eval(t, Kind::Mass, u, &mut m)?;
        let mut bad = [m.cpu()?.iter().filter(|&&v| v != T::one()).count() as f64];
        u.comm().all_reduce_in_place(&mut bad, ReduceOp::Sum)?;
        ensure!(
            bad[0] == 0.0,
            Unsupported,
            "ARKIMEX needs unit mass; use dirk, beuler, or cn for a model with mass"
        );
        Ok(())
    }

    /// The time loop of PETSc's `TSSolve()`.
    fn forward(
        &mut self,
        cfg: &Config,
        rank0: bool,
        u: &mut Vector<T>,
        mut rec: Option<&mut RecState<T>>,
    ) -> Result<TsInfo> {
        let adaptive = cfg.adapt.kind == Some(AdaptType::Basic);
        let mut t = cfg.t0;
        let mut w = Window {
            t,
            u: take(&mut self.pool, u),
            past: Vec::new(),
        };
        w.u.copy_from(u)?;
        let mut dt = cfg.first_dt(t);
        let mut steps = 0;
        let monitor = |steps: usize, t: f64, dt: f64| {
            if cfg.monitor && rank0 {
                println!(
                    "{steps} TS dt {} time {}",
                    cfmt::fmt_g_point(dt),
                    cfmt::fmt_g_point(t)
                );
            }
        };
        let mut reason = cfg.done(steps, t);
        while reason.is_none() {
            monitor(steps, t, dt);
            let mut last_accepted = true;
            let mut rejections = 0;
            let (tape, next) = loop {
                let mut reject = |dt: &mut f64, next: f64, stats: &mut TsInfo| -> Result<()> {
                    stats.rejected += 1;
                    rejections += 1;
                    *dt = next;
                    ensure!(
                        rejections <= cfg.max_reject,
                        NotConverged,
                        "step {steps} was rejected {rejections} times (DIVERGED_STEP_REJECTED)"
                    );
                    Ok(())
                };
                match self.attempt(&w, t, dt, adaptive, !last_accepted)? {
                    None => {
                        self.stats.snes_failures += 1;
                        ensure!(
                            self.stats.snes_failures < cfg.max_snes_failures,
                            NotConverged,
                            "step {steps} failed due to DIVERGED_NONLINEAR_SOLVE; increase \
                             -ts_max_snes_failures to attempt recovery"
                        );
                        let next = dt * cfg.adapt.scale_solve_failed;
                        reject(&mut dt, next, &mut self.stats)?;
                    }
                    Some((tape, err, order)) => {
                        let err = if adaptive { err } else { None };
                        let (accept, next) = cfg.adapt.choose(dt, err, order, last_accepted);
                        if accept {
                            break (tape, cfg.match_step(t + dt, next));
                        }
                        tape.recycle(&mut self.pool);
                        reject(&mut dt, next, &mut self.stats)?;
                    }
                }
                last_accepted = false;
            };
            if let Some(rec) = rec.as_deref_mut() {
                if rec.kind_at(steps) == Some(CpKind::State) {
                    let v = w.copy(&mut self.pool)?;
                    rec.set(steps, Checkpoint::State(v), &mut self.pool);
                }
            }
            let next_w = Window::after(&tape, t + dt, &mut self.pool)?;
            std::mem::replace(&mut w, next_w).recycle(&mut self.pool);
            match rec.as_deref_mut() {
                Some(rec) => self.keep(rec, steps, t, dt, tape)?,
                None => tape.recycle(&mut self.pool),
            }
            t += dt;
            dt = next;
            steps += 1;
            reason = cfg.done(steps, t);
        }
        monitor(steps, t, dt);
        u.copy_from(&w.u)?;
        w.recycle(&mut self.pool);
        if let Some(rec) = rec {
            rec.times.push(t);
            if let Some(last) = rec.last.take() {
                rec.set(steps - 1, Checkpoint::Tape(last), &mut self.pool);
            }
        }
        self.stats.steps = steps;
        self.stats.time = t;
        self.stats.reason = reason;
        Ok(self.stats)
    }

    /// Stores the record of accepted step `p` as the plan says, or keeps it as the latest.
    fn keep(
        &mut self,
        rec: &mut RecState<T>,
        p: usize,
        t: f64,
        dt: f64,
        mut tape: Tape<T>,
    ) -> Result<()> {
        rec.times.push(t);
        rec.dts.push(dt);
        tape.compact(&mut self.pool);
        if let Some((n, units)) = rec.pending_cams.take() {
            let tape_units = tape.units();
            let cams = Cams::new(n, units - 1, tape_units);
            let (sched, free): (Box<dyn Schedule>, usize) = match cams {
                Some(c) => (Box::new(c), units - 1),
                None => (Box::new(Revolve(CpKind::State)), units - 1),
            };
            let mut sched = sched;
            rec.plan = Plan::At(spine(&mut *sched, n, free, CpKind::State));
            rec.cams = Some((sched, free));
        }
        if let Some(old) = rec.last.take() {
            old.recycle(&mut self.pool);
        }
        if rec.kind_at(p) == Some(CpKind::Tape) {
            rec.set(p, Checkpoint::Tape(tape), &mut self.pool);
        } else {
            rec.last = Some(tape);
        }
        Ok(())
    }

    /// The tangents of a step's slots for the tangents `dw` of its input window and `dp` of the
    /// parameters, in the order the step computed them. Collective.
    fn tangents(
        &mut self,
        tape: &Tape<T>,
        dw: &[Vector<T>],
        dp: &[f64],
        info: &mut AdjointInfo,
    ) -> Result<Vec<Option<Vector<T>>>> {
        let pool = &mut self.pool;
        let problem = &mut self.problem;
        let du = &dw[0];
        let mut tg: Vec<Option<Vector<T>>> = (0..tape.slots.len()).map(|_| None).collect();
        for (k, d) in dw.iter().enumerate().take(tape.inputs) {
            let mut v = take(pool, d);
            v.copy_from(d)?;
            tg[k] = Some(v);
        }
        fn get<T: RealScalar>(tg: &[Option<Vector<T>>], s: usize) -> &Vector<T> {
            tg[s].as_ref().expect("inputs come before outputs")
        }
        for op in &tape.ops {
            let mut y = take(pool, du);
            let out = match op {
                Op::Lin { out, terms } => {
                    y.set(T::zero());
                    for &(a, s) in terms {
                        y.axpy(T::from_f64(a), get(&tg, s))?;
                    }
                    *out
                }
                Op::Eval {
                    out,
                    t,
                    input,
                    eval,
                } => {
                    let tan = Tan { dp, dz: None };
                    let x = tape.value(*input);
                    problem.tangent_eval(*t, eval_kind(*eval), tan, x, get(&tg, *input), &mut y)?;
                    *out
                }
                Op::Newton {
                    out,
                    t,
                    z,
                    shift,
                    part,
                } => {
                    // G(x, z, p) = 0 gives G_x xdot = -(G_z zdot + G_p pdot).
                    let x = tape.value(*out);
                    let kind = Kind::Stage(*part, *shift, tape.value(*z).cpu()?);
                    let tan = Tan {
                        dp,
                        dz: Some(get(&tg, *z).cpu()?),
                    };
                    let mut rhs = take(pool, du);
                    y.set(T::zero());
                    problem.tangent_eval(*t, kind, tan, x, &y, &mut rhs)?;
                    rhs.scale(-T::one());
                    let j = problem.jacobian(*t, kind, x)?;
                    let solve = self.snes.ksp_mut().solve(j, &rhs, &mut y)?;
                    pool.push(rhs);
                    info.tangent_solves += 1;
                    info.linear_iterations += solve.iterations;
                    ensure!(
                        solve.reason.converged(),
                        NotConverged,
                        "the tangent linear solve at time {t} did not converge due to {:?}",
                        solve.reason
                    );
                    *out
                }
            };
            tg[out] = Some(y);
        }
        Ok(tg)
    }

    /// The tangents of a step's output window from the tangents of its slots, which go back to
    /// the pool.
    fn window_tangents(
        &mut self,
        tape: &Tape<T>,
        mut tg: Vec<Option<Vector<T>>>,
    ) -> Vec<Vector<T>> {
        let mut out = Vec::with_capacity(1 + tape.history.len());
        for s in std::iter::once(tape.output).chain(tape.history.iter().map(|h| h.1)) {
            let v = tg[s].as_ref().expect("every slot has a tangent");
            let mut c = take(&mut self.pool, v);
            c.copy_from(v).expect("same layout");
            out.push(c);
        }
        self.pool.extend(tg.drain(..).flatten());
        out
    }
}

/// The adjoint variables and costs of one adjoint run.
struct Adj<'x, T: RealScalar, I> {
    lambda: &'x mut [Vector<T>],
    mu: &'x mut [Vec<f64>],
    cost: Option<&'x I>,
    value: &'x mut [f64],
    second: Option<HessianProduct<'x, T>>,
    // The adjoints of the past states of a multistep method, per cost, and their tangents.
    past: Vec<Vec<Option<Vector<T>>>>,
    past_dot: Vec<Vec<Option<Vector<T>>>>,
}

/// No cost beyond the linear terminal terms of `lambda`.
struct NoCost;

impl<const D: usize> Cost<D> for NoCost {
    const INTEGRAND: bool = false;
    const TERMINAL: bool = false;

    fn costs(&self) -> usize {
        0
    }
}

/// A direction `(du0, dp)` for Hessian-vector products of the costs with respect to the initial
/// state and the parameters, and where the products go.
///
/// A [`Cost`] may be nonlinear in the state and the parameters, and its second derivatives come
/// from dual numbers. The terminal terms that `lambda` and `mu` give on entry are linear; for a
/// terminal cost that is not given point by point, `hu` and `hp` hold its second-order terms on
/// entry, `d/deps dphi/du` and `d/deps dphi/dp` along the direction, with `du(T)` from
/// [`Recording::tangent`].
pub struct HessianProduct<'x, T: RealScalar> {
    /// The direction in the initial state.
    pub du0: &'x Vector<T>,
    /// The direction in the parameters, one value per parameter.
    pub dp: &'x [f64],
    /// On entry, zero or the second-order terms of a terminal cost that is not point by point; on
    /// return, the initial-state part of `H_c (du0, dp)`, one vector per cost.
    pub hu: &'x mut [Vector<T>],
    /// On entry, zero or as `hu`; on return, the parameter part of `H_c (du0, dp)`, one vector of
    /// values per cost. May be empty.
    pub hp: &'x mut [Vec<f64>],
}

/// A recorded run, ready for any number of adjoints and Hessian-vector products.
pub struct Recording<'a, T: RealScalar, M, const D: usize> {
    run: Run<'a, T, M, D>,
    cfg: Config,
    rec: RecState<T>,
    schedule: Box<dyn Schedule>,
    free: usize,
    info: TsInfo,
    rank0: bool,
    // The initial state, from which the checkpoints of a memory limit are rebuilt.
    w0: Window<T>,
    // Whether an adjoint under a memory limit has used up the forward run's checkpoints.
    spent: bool,
    // Tangents of the windows at the checkpoints, during a Hessian-vector product.
    tan: Vec<Option<Vec<Vector<T>>>>,
}

impl<'a, T: RealScalar, M: Model<D>, const D: usize> Recording<'a, T, M, D> {
    /// The statistics of the forward run.
    pub fn info(&self) -> &TsInfo {
        &self.info
    }

    /// The discrete adjoint of the recorded run. On entry `lambda[c]` holds the derivative of
    /// a function of the final state with respect to it; on return, its derivative with respect
    /// to the initial state. `mu[c]`, one value per parameter, gains the derivative with
    /// respect to the parameters; `mu` may be empty. The recording stays usable: under a memory
    /// limit, the next call first computes the forward run's checkpoints again. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if a vector does not have the grid's layout or `mu` has the wrong sizes.
    /// - `NotConverged` if a transposed solve or a replayed step fails.
    /// - Errors of the solvers.
    pub fn adjoint(
        &mut self,
        lambda: &mut [Vector<T>],
        mu: &mut [Vec<f64>],
    ) -> Result<AdjointInfo> {
        self.run_adjoint(Adj {
            lambda,
            mu,
            cost: None::<&NoCost>,
            value: &mut [],
            second: None,
            past: Vec::new(),
            past_dot: Vec::new(),
        })
    }

    /// The discrete adjoint of the recorded run for the costs `J_c` of `cost`, terminal terms and
    /// integrals, with the integrals by the method's quadrature over its stages. On entry
    /// `lambda[c]` and `mu[c]` hold the derivatives of further terminal terms that are linear, or
    /// zero; on return, the derivatives of `J_c` and those terms with respect to the initial
    /// state and the parameters. `value[c]` gains `J_c`. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `cost`, `lambda`, and `value` differ in the number of costs.
    /// - The errors of [`Recording::adjoint`].
    pub fn adjoint_with_cost<I: Cost<D>>(
        &mut self,
        cost: &I,
        lambda: &mut [Vector<T>],
        mu: &mut [Vec<f64>],
        value: &mut [f64],
    ) -> Result<AdjointInfo> {
        self.run_adjoint(Adj {
            lambda,
            mu,
            cost: Some(cost),
            value,
            second: None,
            past: Vec::new(),
            past_dot: Vec::new(),
        })
    }

    /// The tangent of the final state, `du(T) = (du(T)/du0) du0 + (du(T)/dp) dp`, from the
    /// steps' records: forward sensitivities in one direction, with a linear solve per implicit
    /// stage. Steps the recording does not keep are computed again. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `du0` or `du` does not have the grid's layout or `dp` has the wrong
    ///   size.
    /// - `NotConverged` if a tangent solve or a replayed step fails.
    pub fn tangent(
        &mut self,
        du0: &Vector<T>,
        dp: &[f64],
        du: &mut Vector<T>,
    ) -> Result<AdjointInfo> {
        let layout = self.run.problem.da.layout();
        let np = self.run.problem.params.len();
        ensure!(
            du0.layout().same(layout) && du.layout().same(layout) && dp.len() == np,
            Incompatible,
            "a tangent needs vectors with the grid's layout and {np} parameter values"
        );
        let mut info = AdjointInfo::default();
        let n = self.rec.dts.len();
        let dw = self.forward_tangent(du0, dp, n, false, &mut info)?;
        du.copy_from(&dw[0])?;
        self.run.pool.extend(dw);
        info.steps = n;
        Ok(info)
    }

    /// The adjoint of [`Recording::adjoint`] and the Hessian-vector products of the costs in
    /// the direction of `hv`, from one second-order sweep (forward over reverse): the tangent of
    /// each step comes from its record, and second derivatives from nested dual numbers.
    /// Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the direction or the products have the wrong sizes.
    /// - `NotConverged` if a tangent or transposed solve fails.
    /// - The errors of [`Recording::adjoint`].
    pub fn hessian_product(
        &mut self,
        lambda: &mut [Vector<T>],
        mu: &mut [Vec<f64>],
        hv: HessianProduct<'_, T>,
    ) -> Result<AdjointInfo> {
        self.run_adjoint(Adj {
            lambda,
            mu,
            cost: None::<&NoCost>,
            value: &mut [],
            second: Some(hv),
            past: Vec::new(),
            past_dot: Vec::new(),
        })
    }

    /// [`Recording::hessian_product`] for the costs of `cost`, as in
    /// [`Recording::adjoint_with_cost`].
    ///
    /// # Errors
    ///
    /// The errors of [`Recording::hessian_product`] and [`Recording::adjoint_with_cost`].
    pub fn hessian_product_with_cost<I: Cost<D>>(
        &mut self,
        cost: &I,
        lambda: &mut [Vector<T>],
        mu: &mut [Vec<f64>],
        value: &mut [f64],
        hv: HessianProduct<'_, T>,
    ) -> Result<AdjointInfo> {
        self.run_adjoint(Adj {
            lambda,
            mu,
            cost: Some(cost),
            value,
            second: Some(hv),
            past: Vec::new(),
            past_dot: Vec::new(),
        })
    }

    fn run_adjoint<I: Cost<D>>(&mut self, mut adj: Adj<'_, T, I>) -> Result<AdjointInfo> {
        let np = self.run.problem.params.len();
        let layout = self.run.problem.da.layout().clone();
        let nc = adj.lambda.len();
        ensure!(
            adj.lambda.iter().all(|l| l.layout().same(&layout)),
            Incompatible,
            "the adjoint variables need the grid's layout"
        );
        ensure!(
            adj.mu.is_empty() || (adj.mu.len() == nc && adj.mu.iter().all(|m| m.len() == np)),
            Incompatible,
            "mu needs one vector of {np} values per adjoint variable, or none"
        );
        if let Some(cost) = adj.cost {
            ensure!(
                cost.costs() == nc && adj.value.len() == nc,
                Incompatible,
                "{} costs need as many adjoint variables and values, not {nc} and {}",
                cost.costs(),
                adj.value.len()
            );
        }
        if let Some(hv) = &adj.second {
            ensure!(
                hv.du0.layout().same(&layout)
                    && hv.dp.len() == np
                    && hv.hu.len() == nc
                    && hv.hu.iter().all(|h| h.layout().same(&layout))
                    && (hv.hp.is_empty()
                        || (hv.hp.len() == nc && hv.hp.iter().all(|h| h.len() == np))),
                Incompatible,
                "a Hessian product needs a direction with the grid's layout and {np} parameter \
                 values, and one product per cost"
            );
        }
        let mut info = AdjointInfo::default();
        let n = self.rec.dts.len();
        if n > 0 {
            if self.spent {
                self.rebuild(&mut info)?;
            }
            // A failed sweep leaves partial checkpoints, so the next one starts afresh.
            self.spent = true;
            if let Some(hv) = &adj.second {
                self.tangents_at_checkpoints(hv.du0, hv.dp, &mut info)?;
            }
            self.reverse(0, n, self.free, &mut adj, &mut info)?;
            self.monitor(0, -self.rec.dts[0], self.rec.times[0]);
            self.spent = !self.keeps_all();
            let pool = &mut self.run.pool;
            pool.extend(self.tan.drain(..).flatten().flatten());
            let past = adj.past.drain(..).chain(adj.past_dot.drain(..));
            pool.extend(past.flatten().flatten());
        }
        info.steps = n;
        Ok(info)
    }

    /// Whether every step's checkpoint is stored, so the sweep keeps them for the next one.
    fn keeps_all(&self) -> bool {
        self.free == usize::MAX
    }

    /// Computes again the checkpoints of the forward run, which an adjoint under a memory limit
    /// used up.
    fn rebuild(&mut self, info: &mut AdjointInfo) -> Result<()> {
        let n = self.rec.dts.len();
        let pool = &mut self.run.pool;
        for cp in self.rec.cps.iter_mut().filter_map(Option::take) {
            recycle(cp, pool);
        }
        let mut w = self.w0.copy(pool)?;
        for i in 0..n {
            // The forward run keeps the record of the last step.
            let kind = if i + 1 == n {
                Some(CpKind::Tape)
            } else {
                self.rec.kind_at(i)
            };
            if kind == Some(CpKind::State) {
                let v = w.copy(&mut self.run.pool)?;
                self.rec.set(i, Checkpoint::State(v), &mut self.run.pool);
            }
            let mut tape = self.run.replay(&w, self.rec.times[i], self.rec.dts[i])?;
            info.recomputed += 1;
            let next = Window::after(&tape, self.rec.times[i + 1], &mut self.run.pool)?;
            std::mem::replace(&mut w, next).recycle(&mut self.run.pool);
            if kind == Some(CpKind::Tape) {
                tape.compact(&mut self.run.pool);
                self.rec.set(i, Checkpoint::Tape(tape), &mut self.run.pool);
            } else {
                tape.recycle(&mut self.run.pool);
            }
        }
        w.recycle(&mut self.run.pool);
        self.spent = false;
        Ok(())
    }

    /// The tangents at the stored checkpoints for the direction `(du0, dp)`, from a forward
    /// tangent sweep.
    fn tangents_at_checkpoints(
        &mut self,
        du0: &Vector<T>,
        dp: &[f64],
        info: &mut AdjointInfo,
    ) -> Result<()> {
        let n = self.rec.dts.len();
        self.tan = (0..n).map(|_| None).collect();
        let stored = |cps: &[Option<Checkpoint<T>>], i: usize| matches!(cps.get(i), Some(Some(_)));
        if let Some(last) = (0..n).rev().find(|&i| stored(&self.rec.cps, i)) {
            let dw = self.forward_tangent(du0, dp, last, true, &mut *info)?;
            self.run.pool.extend(dw);
        }
        Ok(())
    }

    /// The tangents of the window at the start of step `end` for the direction `(du0, dp)`, from
    /// the steps' records or replays; with `store`, also kept at the stored checkpoints.
    fn forward_tangent(
        &mut self,
        du0: &Vector<T>,
        dp: &[f64],
        end: usize,
        store: bool,
        info: &mut AdjointInfo,
    ) -> Result<Vec<Vector<T>>> {
        let pool = &mut self.run.pool;
        let mut w = self.w0.copy(pool)?;
        let mut du = take(pool, du0);
        du.copy_from(du0)?;
        let mut dw = vec![du];
        let copy = |dw: &[Vector<T>], pool: &mut Vec<Vector<T>>| -> Result<Vec<Vector<T>>> {
            dw.iter()
                .map(|d| {
                    let mut v = take(pool, d);
                    v.copy_from(d)?;
                    Ok(v)
                })
                .collect()
        };
        for i in 0..end {
            if store && matches!(self.rec.cps.get(i), Some(Some(_))) {
                self.tan[i] = Some(copy(&dw, &mut self.run.pool)?);
            }
            let replayed = match self.rec.cps.get(i) {
                Some(Some(Checkpoint::Tape(_))) => None,
                _ => {
                    info.recomputed += 1;
                    Some(self.run.replay(&w, self.rec.times[i], self.rec.dts[i])?)
                }
            };
            let tape = match (&replayed, self.rec.cps.get(i)) {
                (Some(t), _) | (None, Some(Some(Checkpoint::Tape(t)))) => t,
                _ => unreachable!("replayed above"),
            };
            let tg = self.run.tangents(tape, &dw, dp, info)?;
            let next = self.run.window_tangents(tape, tg);
            self.run.pool.extend(std::mem::replace(&mut dw, next));
            if i + 1 < end {
                let next = Window::after(tape, self.rec.times[i + 1], &mut self.run.pool)?;
                std::mem::replace(&mut w, next).recycle(&mut self.run.pool);
            }
            if let Some(t) = replayed {
                t.recycle(&mut self.run.pool);
            }
        }
        if store && end < self.tan.len() && matches!(self.rec.cps.get(end), Some(Some(_))) {
            self.tan[end] = Some(copy(&dw, &mut self.run.pool)?);
        }
        w.recycle(&mut self.run.pool);
        Ok(dw)
    }

    fn monitor(&self, step: usize, dt: f64, t: f64) {
        if self.cfg.adjoint_monitor && self.rank0 {
            println!(
                "{step} TS dt {} time {}",
                cfmt::fmt_g_point(dt),
                cfmt::fmt_g_point(t)
            );
        }
    }

    /// The adjoint of steps `a..b` with `free` checkpoints to spare. The schedule's checkpoints
    /// along the right edge come first, then each segment left of one, so the recursion's depth
    /// is that of the left segments, not the number of steps.
    fn reverse<I: Cost<D>>(
        &mut self,
        a: usize,
        b: usize,
        free: usize,
        adj: &mut Adj<'_, T, I>,
        info: &mut AdjointInfo,
    ) -> Result<()> {
        let second = adj.second.as_ref().map(|h| h.dp);
        let (mut a, mut free) = (a, free);
        let mut left = Vec::new();
        while b - a > 1 {
            let tape_at_a = matches!(self.rec.cps.get(a), Some(Some(Checkpoint::Tape(_))));
            let Some((m, k)) = self.schedule.split(b - a, free, tape_at_a) else {
                break;
            };
            if m < 1 || m >= b - a {
                break;
            }
            let p = a + m;
            if self.rec.cps.get(p).is_none_or(Option::is_none) {
                let (cp, du) = match k {
                    CpKind::State => {
                        let (u, du) = self.state_at(p, second, info)?;
                        (Checkpoint::State(u), du)
                    }
                    CpKind::Tape => {
                        let (mut tape, du) = self.record(p, second, info)?;
                        tape.compact(&mut self.run.pool);
                        (Checkpoint::Tape(tape), du)
                    }
                };
                self.rec.set(p, cp, &mut self.run.pool);
                if let Some(du) = du {
                    if let Some(old) = self.tan[p].replace(du) {
                        self.run.pool.extend(old);
                    }
                }
            }
            left.push((a, p, free));
            free = free.saturating_sub(self.schedule.units(k));
            a = p;
        }
        self.reverse_steps(a, b, adj, info)?;
        while let Some((a, p, free)) = left.pop() {
            self.reverse(a, p, free, adj, info)?;
        }
        Ok(())
    }

    /// The adjoint of steps `a..b`, each from its record or computed again from a checkpoint.
    fn reverse_steps<I: Cost<D>>(
        &mut self,
        a: usize,
        b: usize,
        adj: &mut Adj<'_, T, I>,
        info: &mut AdjointInfo,
    ) -> Result<()> {
        let second = adj.second.as_ref().map(|h| h.dp);
        let keep = self.keeps_all();
        for i in (a..b).rev() {
            let (tape, stored, du) = match self.rec.cps.get_mut(i).and_then(Option::take) {
                Some(Checkpoint::Tape(tape)) => {
                    let du = second.map(|_| self.tan[i].take().expect("checkpoints have tangents"));
                    (tape, true, du)
                }
                other => {
                    if let Some(cp) = other {
                        self.rec.cps[i] = Some(cp);
                    }
                    let (tape, du) = self.record(i, second, info)?;
                    (tape, false, du)
                }
            };
            self.monitor(i + 1, -self.rec.dts[i], self.rec.times[i + 1]);
            let end = (i + 1 == self.rec.dts.len()).then(|| self.rec.times[i + 1]);
            match (second, du) {
                (Some(dp), Some(du)) => {
                    let tg = self.run.tangents(&tape, &du, dp, info)?;
                    self.adjoint_step(&tape, Some(&tg), end, adj, info)?;
                    self.run.pool.extend(tg.into_iter().flatten());
                    self.run.pool.extend(du);
                }
                _ => self.adjoint_step(&tape, None, end, adj, info)?,
            }
            if stored && keep {
                self.rec.cps[i] = Some(Checkpoint::Tape(tape));
            } else {
                tape.recycle(&mut self.run.pool);
                if !keep {
                    if let Some(Some(cp)) = self.rec.cps.get_mut(i).map(Option::take) {
                        recycle(cp, &mut self.run.pool);
                    }
                }
            }
            if let Some(Some(v)) = self.tan.get_mut(i).map(Option::take) {
                self.run.pool.extend(v);
            }
        }
        Ok(())
    }

    /// The window at the start of step `p`, from the nearest checkpoint before it, and its
    /// tangents for parameter tangents `dp`.
    fn state_at(
        &mut self,
        p: usize,
        dp: Option<&[f64]>,
        info: &mut AdjointInfo,
    ) -> Result<(Window<T>, WindowTangents<T>)> {
        let cps = &self.rec.cps;
        let j = (0..=p)
            .rev()
            .find(|&j| match cps.get(j) {
                Some(Some(Checkpoint::State(_))) => true,
                Some(Some(Checkpoint::Tape(_))) => j < p,
                _ => false,
            })
            .expect("the initial state is kept until the adjoint passes it");
        let mut dw = match dp {
            Some(_) => {
                let t = self.tan[j].as_ref().expect("checkpoints have tangents");
                let mut c = Vec::with_capacity(t.len());
                for d in t {
                    let mut v = take(&mut self.run.pool, d);
                    v.copy_from(d)?;
                    c.push(v);
                }
                Some(c)
            }
            None => None,
        };
        let (mut w, mut i) = match &self.rec.cps[j] {
            Some(Checkpoint::State(v)) => (v.copy(&mut self.run.pool)?, j),
            Some(Checkpoint::Tape(t)) => {
                if let (Some(dp), Some(d)) = (dp, dw.as_mut()) {
                    let tg = self.run.tangents(t, d, dp, info)?;
                    let next = self.run.window_tangents(t, tg);
                    self.run.pool.extend(std::mem::replace(d, next));
                }
                let next = Window::after(t, self.rec.times[j + 1], &mut self.run.pool)?;
                (next, j + 1)
            }
            None => unreachable!("found above"),
        };
        while i < p {
            let tape = self.run.replay(&w, self.rec.times[i], self.rec.dts[i])?;
            if let (Some(dp), Some(d)) = (dp, dw.as_mut()) {
                let tg = self.run.tangents(&tape, d, dp, info)?;
                let next = self.run.window_tangents(&tape, tg);
                self.run.pool.extend(std::mem::replace(d, next));
            }
            let next = Window::after(&tape, self.rec.times[i + 1], &mut self.run.pool)?;
            std::mem::replace(&mut w, next).recycle(&mut self.run.pool);
            tape.recycle(&mut self.run.pool);
            info.recomputed += 1;
            i += 1;
        }
        Ok((w, dw))
    }

    /// The record of step `p`, computed again, and the tangents of its window.
    fn record(
        &mut self,
        p: usize,
        dp: Option<&[f64]>,
        info: &mut AdjointInfo,
    ) -> Result<(Tape<T>, WindowTangents<T>)> {
        let (w, dw) = self.state_at(p, dp, info)?;
        let tape = self.run.replay(&w, self.rec.times[p], self.rec.dts[p])?;
        w.recycle(&mut self.run.pool);
        info.recomputed += 1;
        Ok((tape, dw))
    }

    /// The adjoint of one step, from its record: `lambda` from the end of the step to its start.
    /// With the slots' tangents `tg`, also the tangents of the adjoint variables (forward over
    /// reverse): each transposed product `J^T w` gains `J^T wdot + Jdot^T w`.
    fn adjoint_step<I: Cost<D>>(
        &mut self,
        tape: &Tape<T>,
        tg: Option<&[Option<Vector<T>>]>,
        end: Option<f64>,
        adj: &mut Adj<'_, T, I>,
        info: &mut AdjointInfo,
    ) -> Result<()> {
        let _e = log_event!("TSAdjointStep");
        let Adj {
            lambda,
            mu,
            cost,
            value,
            second,
            past,
            past_dot,
        } = adj;
        let np = self.run.problem.params.len();
        let nc = lambda.len();
        let ns = tape.slots.len();
        let live = tape.live();
        let pool = &mut self.run.pool;
        let slots = || -> Vec<Vec<Option<Vector<T>>>> {
            (0..nc).map(|_| (0..ns).map(|_| None).collect()).collect()
        };
        // The adjoints of the output window: the new state's, and those of the past states kept.
        let seed = |from: &[Vector<T>],
                    past: &mut Vec<Vec<Option<Vector<T>>>>,
                    pool: &mut Vec<Vector<T>>| {
            let mut b = slots();
            for (c, l) in from.iter().enumerate() {
                let mut v = take(pool, l);
                v.copy_from(l)?;
                b[c][tape.output] = Some(v);
                for (j, p) in past.get_mut(c).into_iter().flatten().enumerate() {
                    if let Some(p) = p.take() {
                        accumulate(&mut b[c][tape.history[j].1], 1.0, &p, pool)?;
                        pool.push(p);
                    }
                }
            }
            Ok::<_, oxpetsc_core::Error>(b)
        };
        let mut bar = seed(lambda, past, pool)?;
        // Second order: the adjoint tangents, and parameter sums that the caller left empty.
        let (tg, dp, mut bard, mut hp_own, mut mu_own) = match (tg, second.as_mut()) {
            (Some(tg), Some(hv)) => {
                let zeros = || vec![vec![0.0; np]; nc];
                let (hp_own, mu_own) = match (mu.is_empty(), hv.hp.is_empty()) {
                    (true, false) => (None, Some(zeros())),
                    (false, true) => (Some(zeros()), None),
                    _ => (None, None),
                };
                (
                    tg,
                    hv.dp,
                    Some(seed(hv.hu, past_dot, pool)?),
                    hp_own,
                    mu_own,
                )
            }
            _ => (&[][..], &[][..], None, None, None),
        };
        let mu: &mut [Vec<f64>] = match mu_own.as_mut() {
            Some(m) => m,
            None => mu,
        };
        let mut hp: Option<&mut [Vec<f64>]> = match (hp_own.as_mut(), second.as_mut()) {
            (Some(h), _) => Some(h),
            (None, Some(hv)) if bard.is_some() => Some(&mut *hv.hp),
            _ => None,
        };
        let has_params = !mu.is_empty() && np > 0;
        let tan_of = |s: usize| tg[s].as_ref().expect("every slot has a tangent");
        let problem = &mut self.run.problem;
        let snes = &mut *self.run.snes;
        // The costs' integrands at the quadrature nodes, and their terminal terms at the end.
        if let Some(cost) = *cost {
            let second = bard.is_some();
            let mut sums = Sums {
                bar: &mut bar,
                bard: bard.as_deref_mut(),
                mu: &mut *mu,
                hp: hp.as_deref_mut(),
                value,
                pool: &mut *pool,
            };
            let dx = |s: usize| second.then(|| (tan_of(s), dp));
            if I::INTEGRAND {
                for &(w, t, s) in &tape.quadrature {
                    let x = tape.value(s);
                    cost_node(problem, cost, &mut sums, (w, t, s), x, dx(s), live[s])?;
                }
            }
            if let (Some(t), true) = (end, I::TERMINAL) {
                let (s, x) = (tape.output, tape.output());
                cost_node(
                    problem,
                    &TerminalOf(cost),
                    &mut sums,
                    (1.0, t, s),
                    x,
                    dx(s),
                    true,
                )?;
            }
        }
        for op in tape.ops.iter().rev() {
            let out = match op {
                Op::Lin { out, .. } | Op::Eval { out, .. } | Op::Newton { out, .. } => *out,
            };
            let wo: Vec<Option<Vector<T>>> = bar.iter_mut().map(|b| b[out].take()).collect();
            let wd: Option<Vec<Option<Vector<T>>>> = bard
                .as_mut()
                .map(|b| b.iter_mut().map(|b| b[out].take()).collect());
            if wo.iter().all(Option::is_none) {
                pool.extend(wd.into_iter().flatten().flatten());
                continue;
            }
            // The adjoint tangent of cost c at the output, if any.
            let wdot = |c: usize| wd.as_ref().and_then(|wd| wd[c].as_ref());
            match op {
                Op::Lin { terms, .. } => {
                    for &(a, s) in terms {
                        if live[s] {
                            for c in 0..nc {
                                if let Some(w) = &wo[c] {
                                    accumulate(&mut bar[c][s], a, w, pool)?;
                                }
                                if let (Some(b), Some(w)) = (bard.as_mut(), wdot(c)) {
                                    accumulate(&mut b[c][s], a, w, pool)?;
                                }
                            }
                        }
                    }
                }
                Op::Eval { t, input, eval, .. } => {
                    let kind = eval_kind(*eval);
                    let x = tape.value(*input);
                    let tan = Tan { dp, dz: None };
                    if live[*input] {
                        match bard.as_mut() {
                            None => {
                                let jt = problem.transposed_jacobian(*t, kind, x)?;
                                for (c, w) in wo.iter().enumerate() {
                                    if let Some(w) = w {
                                        add_product(&mut bar[c][*input], jt, w, pool)?;
                                    }
                                }
                            }
                            Some(bard) => {
                                let (jt, jdt) = problem.dual_transposed_jacobians(
                                    *t,
                                    kind,
                                    tan,
                                    x,
                                    tan_of(*input),
                                )?;
                                for (c, w) in wo.iter().enumerate() {
                                    let Some(w) = w else { continue };
                                    add_product(&mut bar[c][*input], jt, w, pool)?;
                                    add_product(&mut bard[c][*input], jdt, w, pool)?;
                                    if let Some(wd) = wdot(c) {
                                        add_product(&mut bard[c][*input], jt, wd, pool)?;
                                    }
                                }
                            }
                        }
                    }
                    if has_params {
                        for (c, w) in wo.iter().enumerate() {
                            let Some(w) = w else { continue };
                            match hp.as_deref_mut() {
                                None => {
                                    problem.param_product_add(*t, kind, x, 1.0, w, &mut mu[c])?
                                }
                                Some(hp) => {
                                    let zero;
                                    let wd = match wdot(c) {
                                        Some(v) => v,
                                        None => {
                                            zero = zeros_like(w, pool);
                                            &zero
                                        }
                                    };
                                    problem.param_products_dual(
                                        *t,
                                        kind,
                                        tan,
                                        x,
                                        tan_of(*input),
                                        1.0,
                                        (w, wd),
                                        (&mut mu[c], &mut hp[c]),
                                    )?;
                                }
                            }
                        }
                    }
                }
                Op::Newton {
                    out,
                    t,
                    z,
                    shift,
                    part,
                } => {
                    let x = tape.value(*out);
                    let kind = Kind::Stage(*part, *shift, tape.value(*z).cpu()?);
                    let tan = match bard {
                        Some(_) => Tan {
                            dp,
                            dz: Some(tan_of(*z).cpu()?),
                        },
                        None => Tan { dp, dz: None },
                    };
                    // The mass, and with tangents its derivative along them.
                    let mut mass = None;
                    if live[*z] {
                        let mut m = take(pool, x);
                        problem.eval(*t, Kind::Mass, x, &mut m)?;
                        let mdot = match bard {
                            Some(_) => {
                                let mut md = take(pool, x);
                                let notz = Tan { dp, dz: None };
                                problem.tangent_eval(
                                    *t,
                                    Kind::Mass,
                                    notz,
                                    x,
                                    tan_of(*out),
                                    &mut md,
                                )?;
                                Some(md)
                            }
                            None => None,
                        };
                        mass = Some((m, mdot));
                    }
                    // The implicit function theorem: (dG/dx)^T w = xbar, and its tangent
                    // (dG/dx)^T wdot = xbar_dot - (dG/dx)_dot^T w.
                    let (jt, jdt) = match bard {
                        Some(_) => {
                            let (jt, jdt) = problem.dual_transposed_jacobians(
                                *t,
                                kind,
                                tan,
                                x,
                                tan_of(*out),
                            )?;
                            (jt, Some(jdt))
                        }
                        None => (problem.transposed_jacobian(*t, kind, x)?, None),
                    };
                    let mut solve = |b: &Vector<T>, pool: &mut Vec<Vector<T>>| {
                        let mut w = take(pool, b);
                        let solve = snes.ksp_mut().solve(jt, b, &mut w)?;
                        info.transposed_solves += 1;
                        info.linear_iterations += solve.iterations;
                        ensure!(
                            solve.reason.converged(),
                            NotConverged,
                            "the transposed linear solve at time {t} did not converge due to {:?}",
                            solve.reason
                        );
                        Ok::<_, oxpetsc_core::Error>(w)
                    };
                    let mut ws = Vec::with_capacity(nc);
                    for (c, wbar) in wo.iter().enumerate() {
                        let Some(wbar) = wbar else {
                            ws.push(None);
                            continue;
                        };
                        let w = solve(wbar, pool)?;
                        let wd = match jdt {
                            Some(jdt) => {
                                let mut r = take(pool, wbar);
                                jdt.mult(&w, &mut r)?;
                                r.scale(-T::one());
                                if let Some(v) = wdot(c) {
                                    r.axpy(T::one(), v)?;
                                }
                                let wd = solve(&r, pool)?;
                                pool.push(r);
                                Some(wd)
                            }
                            None => None,
                        };
                        ws.push(Some((w, wd)));
                    }
                    for (c, ww) in ws.iter().enumerate() {
                        let Some((w, wd)) = ww else { continue };
                        if let Some((m, mdot)) = &mass {
                            let mut y = take(pool, w);
                            y.pointwise_mult(m, w)?;
                            accumulate(&mut bar[c][*z], *shift, &y, pool)?;
                            if let (Some(b), Some(wd), Some(md)) = (bard.as_mut(), wd, mdot) {
                                // zbar_dot += shift (m wdot + mdot w).
                                y.pointwise_mult(m, wd)?;
                                accumulate(&mut b[c][*z], *shift, &y, pool)?;
                                y.pointwise_mult(md, w)?;
                                accumulate(&mut b[c][*z], *shift, &y, pool)?;
                            }
                            pool.push(y);
                        }
                        if has_params {
                            match (hp.as_deref_mut(), wd) {
                                (Some(hp), Some(wd)) => problem.param_products_dual(
                                    *t,
                                    kind,
                                    tan,
                                    x,
                                    tan_of(*out),
                                    -1.0,
                                    (w, wd),
                                    (&mut mu[c], &mut hp[c]),
                                )?,
                                _ => problem.param_product_add(*t, kind, x, -1.0, w, &mut mu[c])?,
                            }
                        }
                    }
                    for (w, wd) in ws.into_iter().flatten() {
                        pool.push(w);
                        pool.extend(wd);
                    }
                    if let Some((m, md)) = mass {
                        pool.push(m);
                        pool.extend(md);
                    }
                }
            }
            pool.extend(wo.into_iter().flatten());
            pool.extend(wd.into_iter().flatten().flatten());
        }
        // The adjoints of the input window: the start state's, and the past states'.
        let inputs = tape.inputs;
        let finish = |to: &mut [Vector<T>],
                      b: &mut Vec<Vec<Option<Vector<T>>>>,
                      past: &mut Vec<Vec<Option<Vector<T>>>>,
                      pool: &mut Vec<Vector<T>>| {
            past.resize_with(to.len(), Vec::new);
            for (c, l) in to.iter_mut().enumerate() {
                pool.extend(past[c].drain(..).flatten());
                past[c].extend((1..inputs).map(|j| b[c][j].take()));
                match b[c][0].take() {
                    Some(v) => {
                        l.copy_from(&v)?;
                        pool.push(v);
                    }
                    None => l.set(T::zero()),
                }
                pool.extend(b[c].iter_mut().filter_map(Option::take));
            }
            Ok::<_, oxpetsc_core::Error>(())
        };
        finish(lambda, &mut bar, past, pool)?;
        if let (Some(b), Some(hv)) = (bard.as_mut(), second.as_mut()) {
            finish(hv.hu, b, past_dot, pool)?;
        }
        Ok(())
    }
}

/// `y += a x`, with `y` created as `a x` if absent.
fn accumulate<T: RealScalar>(
    y: &mut Option<Vector<T>>,
    a: f64,
    x: &Vector<T>,
    pool: &mut Vec<Vector<T>>,
) -> Result<()> {
    match y {
        Some(y) => y.axpy(T::from_f64(a), x),
        None => {
            let mut v = take(pool, x);
            v.copy_from(x)?;
            if a != 1.0 {
                v.scale(T::from_f64(a));
            }
            *y = Some(v);
            Ok(())
        }
    }
}

/// `y += a x` for a matrix `a`, with `y` created if absent.
fn add_product<T: RealScalar>(
    y: &mut Option<Vector<T>>,
    a: &CsrMat<T>,
    x: &Vector<T>,
    pool: &mut Vec<Vector<T>>,
) -> Result<()> {
    let mut ax = take(pool, x);
    a.mult(x, &mut ax)?;
    accumulate(y, 1.0, &ax, pool)?;
    pool.push(ax);
    Ok(())
}

/// The sums a cost adds to at its nodes.
struct Sums<'s, T: RealScalar> {
    bar: &'s mut [Vec<Option<Vector<T>>>],
    bard: Option<&'s mut [Vec<Option<Vector<T>>>]>,
    mu: &'s mut [Vec<f64>],
    hp: Option<&'s mut [Vec<f64>]>,
    value: &'s mut [f64],
    pool: &'s mut Vec<Vector<T>>,
}

/// Adds `w` times the integrands of `cost` at time `t` and the value `x` of slot `s`: to the
/// costs' values, to the slot's adjoint if `live`, and to the parameter derivatives; with the
/// tangents `dx` of the slot and of the parameters, also to the second-order sums.
fn cost_node<T: RealScalar, M: Model<D>, C: Cost<D>, const D: usize>(
    problem: &mut Problem<'_, T, M, D>,
    cost: &C,
    sums: &mut Sums<'_, T>,
    (w, t, s): (f64, f64, usize),
    x: &Vector<T>,
    dx: Option<(&Vector<T>, &[f64])>,
    live: bool,
) -> Result<()> {
    let nc = sums.bar.len();
    let pool = &mut *sums.pool;
    let has_params = !sums.mu.is_empty() && !problem.params.is_empty();
    problem.integral_add(cost, t, x, w, sums.value)?;
    let mut g: Vec<Vector<T>> = (0..nc).map(|_| take(pool, x)).collect();
    match (dx, sums.bard.as_deref_mut()) {
        (Some((dx, dp)), Some(bard)) => {
            if live {
                let mut gd: Vec<Vector<T>> = (0..nc).map(|_| take(pool, x)).collect();
                problem.integrand_gradients_dual(cost, t, x, dx, dp, (&mut g, &mut gd))?;
                for c in 0..nc {
                    accumulate(&mut sums.bar[c][s], w, &g[c], pool)?;
                    accumulate(&mut bard[c][s], w, &gd[c], pool)?;
                }
                pool.extend(gd);
            }
            if has_params {
                let hp = sums.hp.as_deref_mut().expect("second order");
                problem.integrand_param_dual(cost, t, x, dx, dp, w, (&mut *sums.mu, hp))?;
            }
        }
        _ => {
            if live {
                problem.integrand_gradients(cost, t, x, &mut g)?;
                for (c, g) in g.iter().enumerate() {
                    accumulate(&mut sums.bar[c][s], w, g, pool)?;
                }
            }
            if has_params {
                problem.integrand_param_add(cost, t, x, w, sums.mu)?;
            }
        }
    }
    pool.extend(g);
    Ok(())
}

/// A zero vector with the layout of `like`.
fn zeros_like<T: RealScalar>(like: &Vector<T>, pool: &mut Vec<Vector<T>>) -> Vector<T> {
    let mut v = take(pool, like);
    v.set(T::zero());
    v
}
