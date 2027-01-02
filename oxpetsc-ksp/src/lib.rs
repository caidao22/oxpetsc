//! Krylov solvers and preconditioners.
//!
//! A [`Ksp`] solves `A x = b` with CG or GMRES, preconditioned by a [`Pc`]. The preconditioner
//! is built from a [`CsrMat`](oxpetsc_mat::CsrMat) and rebuilt only when that matrix changes.
//!
#![doc = include_str!("../options.md")]

mod asm;
mod bicgstab;
pub mod boomeramg;
mod cg;
mod composite;
#[cfg(all(feature = "cuda", feature = "faer"))]
mod cudss;
#[cfg(feature = "faer")]
mod direct;
#[cfg(feature = "cuda")]
mod factor_cuda;
mod fieldsplit;
mod gmres;
mod iluk;
mod ilut;
mod ksp;
mod matched;
pub mod mg;
mod minres;
mod null_space;
#[cfg(feature = "faer")]
mod order;
mod pc;
mod richardson;
mod sor;
#[cfg(feature = "faer")]
mod supernodal;
#[cfg(all(feature = "cuda", feature = "faer"))]
mod supernodal_cuda;

pub use asm::{Asm, AsmConfig, AsmType};
#[cfg(feature = "hypre")]
pub use boomeramg::BoomerAmg;
pub use composite::{Composite, CompositeType, Shell};
#[cfg(feature = "faer")]
pub use direct::{Direct, DirectConfig, FactorSolver, Factorization};
pub use fieldsplit::{FieldSplit, SchurFactType, SchurPre, Split, SplitType};
pub use iluk::Iluk;
pub use ilut::{Ilut, IlutConfig};
pub use ksp::{ConvergedReason, Ksp, KspType, SolveInfo};
pub use matched::{Matched, MatchingMode};
pub use mg::{Hierarchy, Mg};
pub use null_space::NullSpace;
pub use pc::{BlockPc, Icc, Ilu0, Jacobi, LocalPc, Pc, PcNone, PcType, Precision, SinglePrecision};
pub use sor::Sor;

#[cfg(test)]
mod tests {
    /// The options table in the crate documentation matches the options the objects read. Run
    /// with `OXPETSC_BLESS=1` to rewrite it.
    // The table lists the direct solvers' options, which need faer.
    #[cfg(feature = "faer")]
    #[test]
    fn options_table_is_current() {
        let options = oxpetsc_core::Options::new();
        let mut ksp = crate::Ksp::<f64>::new(&oxpetsc_core::Comm::serial());
        ksp.set_from_options(&options).unwrap();
        let mut table = options.table(&["Krylov solver (KSP)", "Preconditioner (PC)"]);
        let hypre = oxpetsc_core::Options::new();
        hypre.parse_str("-pc_type boomeramg");
        crate::pc::PcConfig::read(&hypre.with_prefix("")).unwrap();
        let amg = hypre.table(&["BoomerAMG"]);
        table.push_str(amg.trim_start_matches("# Options\n"));
        let asm = oxpetsc_core::Options::new();
        asm.parse_str("-pc_type asm");
        crate::pc::PcConfig::read(&asm.with_prefix("")).unwrap();
        table.push_str(
            asm.table(&["Additive Schwarz (ASM)"])
                .trim_start_matches("# Options\n"),
        );
        let lu = oxpetsc_core::Options::new();
        lu.parse_str("-pc_type lu");
        crate::pc::PcConfig::read(&lu.with_prefix("")).unwrap();
        table.push_str(
            lu.table(&["Direct solves (LU, Cholesky)"])
                .trim_start_matches("# Options\n"),
        );
        let iluk = oxpetsc_core::Options::new();
        iluk.parse_str("-pc_type ilu");
        crate::pc::PcConfig::read(&iluk.with_prefix("")).unwrap();
        table.push_str(
            iluk.table(&["Incomplete LU by levels of fill (ILU(k))"])
                .trim_start_matches("# Options\n"),
        );
        let ilut = oxpetsc_core::Options::new();
        ilut.parse_str("-pc_type ilut");
        crate::pc::PcConfig::read(&ilut.with_prefix("")).unwrap();
        table.push_str(
            ilut.table(&["Incomplete LU with thresholds (ILUT)"])
                .trim_start_matches("# Options\n"),
        );
        let composite = oxpetsc_core::Options::new();
        composite.parse_str("-pc_type composite -pc_composite_pcs jacobi,ilut");
        crate::pc::PcConfig::read(&composite.with_prefix("")).unwrap();
        table.push_str(
            composite
                .table(&["Composite preconditioner"])
                .trim_start_matches("# Options\n"),
        );
        let mg = oxpetsc_core::Options::new();
        mg.parse_str("-pc_type mg");
        crate::pc::PcConfig::read(&mg.with_prefix("")).unwrap();
        table.push_str(
            mg.table(&["Multigrid (MG)"])
                .trim_start_matches("# Options\n"),
        );
        let split = oxpetsc_core::Options::new();
        split.parse_str("-pc_type fieldsplit -pc_fieldsplit_type schur");
        crate::pc::PcConfig::read(&split.with_prefix("")).unwrap();
        table.push_str(
            split
                .table(&["Field split (PCFIELDSPLIT)"])
                .trim_start_matches("# Options\n"),
        );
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
