//! Time integrators with discrete adjoints.
//!
//! A [`Model`] gives `m(u) u' = stiff(t, u, p) + nonstiff(t, u, p)` point by point on a grid,
//! written once over the scalar type, and [`GridOde`] binds it to the grid. [`Ts`] integrates
//! such a problem with explicit, diagonally implicit, or additive IMEX Runge-Kutta methods, or
//! BDF, and derives every derivative the solvers need from the model with dual numbers. Ts takes
//! problems through a trait (design decision 13), so oxpetsc-fe's finite element models on
//! meshes run with the same integrators and adjoints. [`Ts::solve_recorded`] keeps a record of each step's vector
//! operations, and [`Recording::adjoint`] reverses it: the discrete adjoint of any integrator
//! comes from that record, without code of its own (design decision 10). Under a memory limit,
//! checkpoints follow the revolve or cams schedules, and the adjoint computes steps again.
//! [`Recording::hessian_product`] adds Hessian-vector products from the same record, with
//! second derivatives from nested dual numbers, and [`Recording::tangent`] forward sensitivities.
//!
//! Users add methods of the three families by their tableaux ([`register_rk`],
//! [`register_dirk`], [`register_arkimex`]). New families of integrators implement `Method`, public with the
//! `unstable-method` feature.
//!
#![doc = include_str!("../options.md")]

mod checkpoint;
mod grid;
mod methods;
mod model;
mod problem;
mod tableau;
mod tape;
#[cfg(test)]
mod tests;
mod ts;

pub use grid::GridOde;
pub use methods::BdfStart;
pub use model::{Cost, Model, Params, Part, Terms};
#[cfg(feature = "unstable-problem")]
pub use problem::{Fun, Stage, Tangent, TimeCost, TimeProblem};
pub use tableau::{
    ArkTableau, DirkTableau, RkTableau, register_arkimex, register_dirk, register_rk,
};
#[cfg(feature = "unstable-method")]
pub use tape::{Method, Slot, Step, StepContext};
pub use ts::{
    AdaptType, AdjointInfo, CheckpointSchedule, ExactFinalTime, HessianProduct, Recording, SspType,
    TrajectoryType, Ts, TsConvergedReason, TsInfo, TsType,
};

#[cfg(test)]
mod options_table {
    /// The options table in the crate documentation matches the options the objects read. Run
    /// with `OXPETSC_BLESS=1` to rewrite it.
    #[test]
    fn options_table_is_current() {
        let options = oxpetsc_core::Options::new();
        let mut ts = crate::Ts::<f64>::new(&oxpetsc_core::Comm::serial());
        ts.set_from_options(&options).unwrap();
        let table = options.table(&[
            "Time stepper (TS)",
            "Step size controller (TSAdapt)",
            "Trajectory and checkpoints (TSTrajectory)",
        ]);
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/options.md");
        if std::env::var_os("OXPETSC_BLESS").is_some() {
            std::fs::write(path, &table).unwrap();
        }
        let current = std::fs::read_to_string(path).unwrap_or_default();
        assert!(
            current == table,
            "options.md is out of date; run with OXPETSC_BLESS=1"
        );
    }
}
