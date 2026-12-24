//! Field split preconditioners (PETSc's `PCFIELDSPLIT`): a solver for each field of the
//! unknowns, combined additively, multiplicatively, or through a Schur complement.

use crate::{Hierarchy, Ksp, KspType, NullSpace, Pc, PcType};
use oxpetsc_core::{Options, Prefixed, ReduceOp, Result, Scalar, ensure, log_event};
use oxpetsc_mat::{CsrMat, Operator, Product, SubmatrixMap, Sum};
use oxpetsc_vec::{Indices, Layout, Vector};
use std::sync::{Arc, Mutex, PoisonError};

/// A field of the unknowns: a name for its options (`-fieldsplit_<name>_pc_type`) and the
/// local indices of its unknowns on this process, strictly increasing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    name: String,
    indices: Vec<usize>,
    constant: bool,
}

impl Split {
    /// A field with the local indices `indices`, strictly increasing.
    pub fn new(name: impl Into<String>, indices: Vec<usize>) -> Self {
        Split {
            name: name.into(),
            indices,
            constant: false,
        }
    }

    /// Marks the constants as the null space of the field's block, as for the pressure of
    /// enclosed flow. The solvers of the field remove them.
    pub fn with_constant_null_space(mut self) -> Self {
        self.constant = true;
        self
    }

    /// The name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The local indices.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// Whether the constants are the null space of the field's block.
    pub fn has_constant_null_space(&self) -> bool {
        self.constant
    }
}

/// How the field solvers combine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitType {
    /// Each field solves its block independently (block Jacobi).
    Additive,
    /// Each field solves its block in turn, with the residual of the fields before it (block
    /// Gauss-Seidel).
    Multiplicative,
    /// A factorization of two fields through the Schur complement of the first.
    Schur,
}

oxpetsc_core::option_choices!(SplitType {
    "additive" => SplitType::Additive,
    "multiplicative" => SplitType::Multiplicative,
    "schur" => SplitType::Schur,
});

/// The factors of `[A00 A01; A10 A11]` a Schur split applies, with `S = A11 - A10 A00^-1 A01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchurFactType {
    /// `[A00 0; 0 -S]`, the Schur solve scaled by `-pc_fieldsplit_schur_scale`.
    Diag,
    /// `[A00 0; A10 S]`.
    Lower,
    /// `[A00 A01; 0 S]`.
    Upper,
    /// The whole factorization, an exact inverse when the solves are exact.
    Full,
}

oxpetsc_core::option_choices!(SchurFactType {
    "diag" => SchurFactType::Diag,
    "lower" => SchurFactType::Lower,
    "upper" => SchurFactType::Upper,
    "full" => SchurFactType::Full,
});

/// The matrix the Schur complement's preconditioner is built from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchurPre {
    /// `A11` of the preconditioner matrix.
    A11,
    /// `A11 - A10 diag(A00)^-1 A01`, assembled.
    Selfp,
    /// None: the Schur complement itself, which only `-pc_type none` can use.
    SelfOp,
}

oxpetsc_core::option_choices!(SchurPre {
    "a11" => SchurPre::A11,
    "selfp" => SchurPre::Selfp,
    "self" => SchurPre::SelfOp,
});

/// The field split options.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    ty: SplitType,
    fact: SchurFactType,
    pre: SchurPre,
    scale: f64,
    diag_use_amat: bool,
    off_diag_use_amat: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            ty: SplitType::Multiplicative,
            fact: SchurFactType::Full,
            pre: SchurPre::A11,
            scale: -1.0,
            diag_use_amat: false,
            off_diag_use_amat: false,
        }
    }
}

impl Config {
    /// Reads the `-pc_fieldsplit_*` options and `-pc_use_amat`.
    pub(crate) fn read(mut self, opts: &Prefixed) -> Result<Config> {
        opts.section("Field split (PCFIELDSPLIT)");
        self.ty = opts.read(
            "pc_fieldsplit_type",
            self.ty,
            "how the field solvers combine",
        )?;
        let amat = "build the field operators from the operator, not the preconditioner matrix";
        let use_amat = opts.read("pc_use_amat", false, amat)?;
        let diag = "build the diagonal blocks' operators from the operator";
        self.diag_use_amat = opts.read("pc_fieldsplit_diag_use_amat", use_amat, diag)?;
        let off = "build the off-diagonal blocks from the operator";
        self.off_diag_use_amat = opts.read("pc_fieldsplit_off_diag_use_amat", use_amat, off)?;
        if self.ty == SplitType::Schur {
            // PETSc's older name first.
            let fact = opts
                .get::<SchurFactType>("pc_fieldsplit_schur_factorization_type")?
                .unwrap_or(self.fact);
            let help = "factors of the Schur factorization";
            self.fact = opts.read("pc_fieldsplit_schur_fact_type", fact, help)?;
            let help = "matrix of the Schur complement's preconditioner";
            self.pre = opts.read("pc_fieldsplit_schur_precondition", self.pre, help)?;
            let help = "factor of the Schur solve with the diag factorization";
            self.scale = opts.read("pc_fieldsplit_schur_scale", self.scale, help)?;
        }
        Ok(self)
    }
}

/// A field split preconditioner (`-pc_type fieldsplit`). The fields come from
/// [`Ksp::set_splits`]; field `i` solves with a [`Ksp`] whose options have the prefix
/// `fieldsplit_<name>_`, by default `preonly`. A Schur split takes two fields: the first solves
/// `A00` (`gmres` by default), and a solver with the second field's prefix solves the Schur
/// complement, which it applies without assembling it; with options of the prefixes
/// `fieldsplit_<name>_inner_` and `fieldsplit_<name>_upper_`, separate solvers apply `A00^-1`
/// inside the Schur complement and in the upper factor.
pub struct FieldSplit<T: Scalar> {
    config: Config,
    options: Options,
    prefix: String,
    splits: Option<Arc<[Split]>>,
    near_null: Option<Arc<NullSpace<T>>>,
    hierarchy: Option<Arc<dyn Hierarchy<T>>>,
    tab_level: usize,
    error_if_not_converged: bool,
    state: Option<State<T>>,
}

/// The first field's operators, for the inner solver's default preconditioner.
type Ops<T> = Arc<Mutex<Option<(Arc<CsrMat<T>>, Arc<CsrMat<T>>)>>>;

/// What a setup builds.
struct State<T: Scalar> {
    splits: Arc<[Split]>,
    layout: Arc<Layout>,
    layouts: Vec<Arc<Layout>>,
    // The indices of each field, in the vectors' memory.
    idx: Vec<Indices>,
    ksps: Vec<Arc<Mutex<Ksp<T>>>>,
    schur: Option<Schur<T>>,
    // The near-null space the solvers have, by address.
    near_null: Option<usize>,
    // Set by each setup: the diagonal blocks of the preconditioner matrix and, if they differ,
    // of the operator, and the rows of each field after the first (multiplicative).
    pmats: Vec<Kept<T>>,
    mats: Option<Vec<Kept<T>>>,
    rows: Vec<Kept<T>>,
    // The restriction of x and y to each field.
    work: Mutex<Vec<[Vector<T>; 2]>>,
}

/// The solvers and blocks of a Schur split.
struct Schur<T: Scalar> {
    inner: Arc<Mutex<Ksp<T>>>,
    upper: Arc<Mutex<Ksp<T>>>,
    solver: Mutex<Ksp<T>>,
    head: Ops<T>,
    // A01, A10, and the assembled approximation, set by each setup.
    b: Kept<T>,
    c: Kept<T>,
    selfp: Option<Selfp<T>>,
    // Workspace of the first field: two for the Schur complement, one for the upper solve.
    work: Mutex<[Vector<T>; 3]>,
}

impl<T: Scalar> FieldSplit<T> {
    /// A field split with the options of `options` under `prefix`. The solvers of each field
    /// take its levels of `hierarchy` ([`Hierarchy::field`]).
    pub(crate) fn new(
        config: Config,
        options: Options,
        prefix: &str,
        hierarchy: Option<Arc<dyn Hierarchy<T>>>,
    ) -> Self {
        FieldSplit {
            config,
            options,
            prefix: prefix.to_owned(),
            splits: None,
            near_null: None,
            hierarchy,
            tab_level: 0,
            error_if_not_converged: false,
            state: None,
        }
    }

    /// A solver of the field `field` with the options under `prefix` (after this one's),
    /// reading them after `configure`.
    fn ksp(
        &self,
        comm: &oxpetsc_core::Comm,
        field: &str,
        prefix: &str,
        tab: usize,
        configure: impl FnOnce(&mut Ksp<T>),
    ) -> Result<Ksp<T>> {
        let mut ksp = Ksp::new(comm);
        ksp.set_options_prefix(&format!("{}{prefix}", self.prefix))
            .set_tab_level(self.tab_level + tab)
            .set_error_if_not_converged(self.error_if_not_converged);
        configure(&mut ksp);
        ksp.set_from_options(&self.options)?;
        if let Some(h) = self.hierarchy.as_ref().and_then(|h| h.field(field)) {
            ksp.set_hierarchy(h)?;
        }
        Ok(ksp)
    }

    /// Builds the layouts and solvers for `splits`.
    fn build(&self, layout: &Arc<Layout>, splits: Arc<[Split]>) -> Result<State<T>> {
        let comm = layout.comm();
        let n = layout.local_size();
        let mut owner = vec![usize::MAX; n];
        let mut ok = true;
        for (f, s) in splits.iter().enumerate() {
            ok &= s.indices.windows(2).all(|w| w[0] < w[1]);
            for &i in &s.indices {
                ok &= i < n && owner[i] == usize::MAX;
                if i < n {
                    owner[i] = f;
                }
            }
        }
        ok &= owner.iter().all(|&f| f != usize::MAX);
        let schur = self.config.ty == SplitType::Schur;
        ok &= !splits.is_empty() && (!schur || splits.len() == 2);
        comm.all_ok(if ok {
            Ok(())
        } else {
            Err(oxpetsc_core::Error::new(
                oxpetsc_core::ErrorKind::ArgWrong,
                "fieldsplit needs fields whose increasing local indices cover each unknown once, \
                 two of them for a Schur split",
            ))
        })?;
        let layouts = splits
            .iter()
            .map(|s| Layout::from_local(comm, s.indices.len()))
            .collect::<Result<Vec<_>>>()?;
        let null_space = |f: usize| splits[f].constant.then(|| NullSpace::constant(&layouts[f]));
        let mut ksps = Vec::new();
        for (f, s) in splits.iter().enumerate() {
            let prefix = format!("fieldsplit_{}_", s.name);
            // The first field of a Schur split solves A00 inside the Schur complement too,
            // unless an inner solver does: GMRES keeps that solve accurate.
            let inner = schur && f == 0 && self.has(&format!("{prefix}inner_"));
            let ty = if schur && f == 0 && !inner {
                KspType::Gmres
            } else {
                KspType::Preonly
            };
            let ksp = self.ksp(comm, &s.name, &prefix, 1, |k| {
                k.set_type(ty).set_null_space(null_space(f));
            })?;
            ksps.push(Arc::new(Mutex::new(ksp)));
        }
        let schur = if schur {
            let (velocity, pressure) = (&splits[0].name, &splits[1].name);
            let head: Ops<T> = Arc::new(Mutex::new(None));
            let inner_prefix = format!("fieldsplit_{pressure}_inner_");
            let inner = if self.has(&inner_prefix) {
                let mut ksp = self.ksp(comm, velocity, &inner_prefix, 2, |k| {
                    k.set_error_if_not_converged(false);
                })?;
                // PETSc's PCKSP: the first field's solver, unless the options choose another.
                if !self.has(&format!("{inner_prefix}pc_type")) {
                    ksp.set_pc(Box::new(KspPc {
                        ksp: ksps[0].clone(),
                        ops: head.clone(),
                    }));
                }
                Arc::new(Mutex::new(ksp))
            } else {
                ksps[0].clone()
            };
            let upper_prefix = format!("fieldsplit_{pressure}_upper_");
            let upper = if self.has(&upper_prefix) {
                Arc::new(Mutex::new(self.ksp(
                    comm,
                    velocity,
                    &upper_prefix,
                    1,
                    |_| {},
                )?))
            } else {
                ksps[0].clone()
            };
            let pre = self.config.pre;
            let solver = self.ksp(comm, pressure, &format!("fieldsplit_{pressure}_"), 1, |k| {
                k.set_null_space(null_space(1));
                if pre == SchurPre::SelfOp {
                    k.set_default_pc_type(Some(PcType::None))
                        .expect("pc_type none needs no setup");
                }
            })?;
            let v = Vector::new(&layouts[0]);
            Some(Schur {
                inner,
                upper,
                solver: Mutex::new(solver),
                head,
                b: Kept(None),
                c: Kept(None),
                selfp: None,
                work: Mutex::new([v.duplicate(), v.duplicate(), v]),
            })
        } else {
            None
        };
        let work = layouts
            .iter()
            .map(|l| [Vector::new(l), Vector::new(l)])
            .collect();
        let idx = splits
            .iter()
            .map(|s| Indices::new(comm, s.indices.clone()))
            .collect::<Result<_>>()?;
        Ok(State {
            splits,
            layout: layout.clone(),
            layouts,
            idx,
            ksps,
            schur,
            near_null: None,
            pmats: Vec::new(),
            mats: None,
            rows: Vec::new(),
            work: Mutex::new(work),
        })
    }

    /// Whether an option under this preconditioner's prefix and `prefix` is set.
    fn has(&self, prefix: &str) -> bool {
        self.options.has_prefix(&format!("{}{prefix}", self.prefix))
    }
}

impl<T: Scalar> Pc<T> for FieldSplit<T> {
    fn setup(&mut self, pmat: &CsrMat<T>) -> Result<()> {
        self.setup_with(None, pmat)
    }

    #[track_caller]
    fn setup_with(&mut self, amat: Option<&CsrMat<T>>, pmat: &CsrMat<T>) -> Result<()> {
        let _e = log_event!("PCSetUp");
        let Some(splits) = self.splits.clone() else {
            oxpetsc_core::bail!(
                ArgWrong,
                "fieldsplit needs the fields: give them with Ksp::set_splits or from the problem"
            );
        };
        ensure!(
            pmat.rows().same(pmat.cols()),
            Incompatible,
            "fieldsplit needs a square matrix"
        );
        let rebuild = self
            .state
            .as_ref()
            .is_none_or(|s| !Arc::ptr_eq(&s.splits, &splits) || !s.layout.same(pmat.rows()));
        if rebuild {
            self.state = None;
            self.state = Some(self.build(pmat.rows(), splits)?);
        }
        let config = self.config;
        let state = self.state.as_mut().expect("built above");
        let near_key = self.near_null.as_ref().map(|n| Arc::as_ptr(n) as usize);
        if rebuild || state.near_null != near_key {
            // Each field's solvers take the near-null vectors restricted to the field.
            for f in 0..state.splits.len() {
                let near = match &self.near_null {
                    Some(ns) => restrict(ns, &state.idx[f], &state.layouts[f])?,
                    None => None,
                };
                let mut ksps = vec![state.ksps[f].clone()];
                if let (Some(schur), 0) = (&state.schur, f) {
                    ksps.extend([schur.inner.clone(), schur.upper.clone()]);
                }
                ksps.dedup_by(|a, b| Arc::ptr_eq(a, b));
                for k in &ksps {
                    lock(k).set_near_null_space(near.clone());
                }
                if let (Some(schur), 1) = (&state.schur, f) {
                    lock(&schur.solver).set_near_null_space(near);
                }
            }
            state.near_null = near_key;
        }
        let amat = amat.filter(|a| a.rows().same(pmat.rows()) && a.cols().same(pmat.cols()));
        let diag = if config.diag_use_amat {
            amat.unwrap_or(pmat)
        } else {
            pmat
        };
        let off = if config.off_diag_use_amat {
            amat.unwrap_or(pmat)
        } else {
            pmat
        };
        let (splits, layouts) = (&state.splits, &state.layouts);
        let n = splits.len();
        let all: Vec<usize> = (0..pmat.rows().local_size()).collect();
        let sub = |kept: &mut Kept<T>, m: &CsrMat<T>, i: usize, j: Option<usize>| {
            let (cols, cl) = match j {
                Some(j) => (splits[j].indices.as_slice(), &layouts[j]),
                None => (all.as_slice(), pmat.cols()),
            };
            kept.update(m, &splits[i].indices, &layouts[i], cols, cl)
        };
        // The solvers' references go first, so that refills change the blocks in place.
        if let Some(schur) = &state.schur {
            *lock(&schur.head) = None;
        }
        state.pmats.resize_with(n, || Kept(None));
        for (i, k) in state.pmats.iter_mut().enumerate() {
            sub(k, pmat, i, Some(i))?;
        }
        if std::ptr::eq(diag, pmat) {
            state.mats = None;
        } else {
            let mats = state.mats.get_or_insert_with(Vec::new);
            mats.resize_with(n, || Kept(None));
            for (i, k) in mats.iter_mut().enumerate() {
                sub(k, diag, i, Some(i))?;
            }
        }
        if config.ty == SplitType::Multiplicative {
            state.rows.resize_with(n, || Kept(None));
            for (i, k) in state.rows.iter_mut().enumerate().skip(1) {
                sub(k, off, i, None)?;
            }
        } else {
            state.rows.clear();
        }
        if let Some(schur) = &mut state.schur {
            sub(&mut schur.b, off, 0, Some(1))?;
            sub(&mut schur.c, off, 1, Some(0))?;
            let mats = state.mats.as_ref().unwrap_or(&state.pmats);
            let (a, d) = (mats[0].get(), mats[1].get());
            match config.pre {
                SchurPre::Selfp => {
                    let (b, c) = (schur.b.get(), schur.c.get());
                    match &mut schur.selfp {
                        Some(p) => p.update(a, b, c, d)?,
                        None => schur.selfp = Some(Selfp::new(a, b, c, d)?),
                    }
                }
                _ => schur.selfp = None,
            }
            *lock(&schur.head) = Some((a.clone(), state.pmats[0].get().clone()));
        }
        Ok(())
    }

    #[track_caller]
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let Some(state) = &self.state else {
            oxpetsc_core::bail!(ArgWrong, "the field split is not set up");
        };
        ensure!(
            x.layout().same(&state.layout) && y.layout().same(&state.layout),
            Incompatible,
            "x and y need the layout of the matrix of the setup"
        );
        let _e = log_event!("PCApply");
        let mut work = state.work.lock().unwrap_or_else(PoisonError::into_inner);
        let idx = |f: usize| &state.idx[f];
        let solve = |f: usize, b: &Vector<T>, x: &mut Vector<T>| {
            lock(&state.ksps[f])
                .solve_with(&**state.mat(f), Some(state.pmat(f)), b, x)
                .map(|_| ())
        };
        match (&state.schur, self.config.ty) {
            (None, SplitType::Additive) => {
                for (f, [xf, yf]) in work.iter_mut().enumerate() {
                    xf.gather(x, idx(f), false)?;
                    solve(f, xf, yf)?;
                    yf.scatter(idx(f), y)?;
                }
            }
            (None, _) => {
                y.set(T::zero());
                for (f, [xf, yf]) in work.iter_mut().enumerate() {
                    match f {
                        0 => xf.gather(x, idx(f), false)?,
                        _ => {
                            state.rows[f].get().mult(y, xf)?;
                            xf.scale(-T::one());
                            xf.gather(x, idx(f), true)?;
                        }
                    }
                    solve(f, xf, yf)?;
                    yf.scatter(idx(f), y)?;
                }
            }
            (Some(schur), _) => {
                let [a, d] = &mut work[..] else {
                    unreachable!("a Schur split has two fields")
                };
                let ([xa, ya], [xd, yd]) = (a, d);
                self.apply_schur(state, schur, x, xa, ya, xd, yd)?;
                ya.scatter(idx(0), y)?;
                yd.scatter(idx(1), y)?;
            }
        }
        Ok(())
    }

    fn set_splits(&mut self, splits: Option<Arc<[Split]>>) {
        self.splits = splits;
    }

    fn set_near_null_space(&mut self, near_null: Option<Arc<NullSpace<T>>>) {
        self.near_null = near_null;
    }

    fn set_nesting(&mut self, tab_level: usize, error_if_not_converged: bool) {
        if (tab_level, error_if_not_converged) != (self.tab_level, self.error_if_not_converged) {
            (self.tab_level, self.error_if_not_converged) = (tab_level, error_if_not_converged);
            self.state = None;
        }
    }
}

impl<T: Scalar> FieldSplit<T> {
    /// The Schur factorization's solves, in PETSc's order, from `x` to `ya` and `yd`.
    #[allow(clippy::too_many_arguments)]
    fn apply_schur(
        &self,
        state: &State<T>,
        schur: &Schur<T>,
        x: &Vector<T>,
        xa: &mut Vector<T>,
        ya: &mut Vector<T>,
        xd: &mut Vector<T>,
        yd: &mut Vector<T>,
    ) -> Result<()> {
        let (ia, id) = (&state.idx[0], &state.idx[1]);
        let (b, c) = (&**schur.b.get(), &**schur.c.get());
        let solve_a = |ksp: &Mutex<Ksp<T>>, rhs: &Vector<T>, out: &mut Vector<T>| {
            lock(ksp)
                .solve_with(&**state.mat(0), Some(state.pmat(0)), rhs, out)
                .map(|_| ())
        };
        let op = Complement {
            a: state.mat(0),
            ap: state.pmat(0),
            b,
            c,
            d: state.mat(1),
            inner: &schur.inner,
            work: &schur.work,
        };
        let pre = match self.config.pre {
            SchurPre::A11 => Some(&**state.pmat(1)),
            SchurPre::Selfp => schur.selfp.as_ref().map(|p| &**p.sum.matrix()),
            SchurPre::SelfOp => None,
        };
        let solve_s = |rhs: &Vector<T>, out: &mut Vector<T>| {
            lock(&schur.solver)
                .solve_with(&op, pre, rhs, out)
                .map(|_| ())
        };
        let ksp_a = &state.ksps[0];
        // xd = xd - C ya, as -(C ya) + xd.
        let lower = |ya: &Vector<T>, xd: &mut Vector<T>| -> Result<()> {
            c.mult(ya, xd)?;
            xd.scale(-T::one());
            xd.gather(x, id, true)
        };
        match self.config.fact {
            SchurFactType::Diag => {
                xa.gather(x, ia, false)?;
                solve_a(ksp_a, xa, ya)?;
                xd.gather(x, id, false)?;
                solve_s(xd, yd)?;
                yd.scale(T::from_f64(self.config.scale));
            }
            SchurFactType::Lower => {
                xa.gather(x, ia, false)?;
                solve_a(ksp_a, xa, ya)?;
                lower(ya, xd)?;
                solve_s(xd, yd)?;
            }
            SchurFactType::Upper => {
                xd.gather(x, id, false)?;
                solve_s(xd, yd)?;
                b.mult(yd, xa)?;
                xa.scale(-T::one());
                xa.gather(x, ia, true)?;
                solve_a(ksp_a, xa, ya)?;
            }
            SchurFactType::Full => {
                xa.gather(x, ia, false)?;
                solve_a(ksp_a, xa, ya)?;
                lower(ya, xd)?;
                solve_s(xd, yd)?;
                if Arc::ptr_eq(&schur.upper, ksp_a) {
                    b.mult(yd, ya)?;
                    xa.axpy(-T::one(), ya)?;
                    solve_a(ksp_a, xa, ya)?;
                } else {
                    let mut w = schur.work.lock().unwrap_or_else(PoisonError::into_inner);
                    b.mult(yd, xa)?;
                    solve_a(&schur.upper, xa, &mut w[2])?;
                    ya.axpy(-T::one(), &w[2])?;
                }
            }
        }
        Ok(())
    }
}

/// The Schur complement `S = A11 - A10 A00^-1 A01`, applied without assembling it
/// (PETSc's `MATSCHURCOMPLEMENT`).
struct Complement<'a, T: Scalar> {
    a: &'a CsrMat<T>,
    ap: &'a CsrMat<T>,
    b: &'a CsrMat<T>,
    c: &'a CsrMat<T>,
    d: &'a CsrMat<T>,
    inner: &'a Mutex<Ksp<T>>,
    work: &'a Mutex<[Vector<T>; 3]>,
}

impl<T: Scalar> Operator<T> for Complement<'_, T> {
    fn rows(&self) -> &Arc<Layout> {
        self.d.rows()
    }

    fn cols(&self) -> &Arc<Layout> {
        self.d.cols()
    }

    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let mut w = self.work.lock().unwrap_or_else(PoisonError::into_inner);
        let [t, z, _] = &mut *w;
        self.b.mult(x, t)?;
        lock(self.inner).solve_with(self.a, Some(self.ap), t, z)?;
        self.c.mult(z, y)?;
        y.scale(-T::one());
        self.d.mult_add(x, y)
    }
}

/// PETSc's PCKSP: a preconditioner that solves with another solver, here the first field's.
struct KspPc<T: Scalar> {
    ksp: Arc<Mutex<Ksp<T>>>,
    ops: Ops<T>,
}

impl<T: Scalar> Pc<T> for KspPc<T> {
    fn setup(&mut self, _pmat: &CsrMat<T>) -> Result<()> {
        Ok(())
    }

    #[track_caller]
    fn apply(&self, x: &Vector<T>, y: &mut Vector<T>) -> Result<()> {
        let ops = self.ops.lock().unwrap_or_else(PoisonError::into_inner);
        let Some((a, p)) = &*ops else {
            oxpetsc_core::bail!(ArgWrong, "the field split is not set up");
        };
        lock(&self.ksp).solve_with(&**a, Some(p), x, y).map(|_| ())
    }
}

/// A submatrix kept with where its values come from, refilled in place while the source's
/// patterns stay.
struct Kept<T: Scalar>(Option<(Arc<CsrMat<T>>, SubmatrixMap)>);

impl<T: Scalar> Kept<T> {
    fn get(&self) -> &Arc<CsrMat<T>> {
        &self.0.as_ref().expect("set up").0
    }

    /// Sets the submatrix of `m` with the given rows and columns. Collective.
    fn update(
        &mut self,
        m: &CsrMat<T>,
        rows: &[usize],
        row_layout: &Arc<Layout>,
        cols: &[usize],
        col_layout: &Arc<Layout>,
    ) -> Result<()> {
        let fits = self.0.as_ref().is_some_and(|(_, map)| map.fits(m));
        if m.comm().all_reduce(u64::from(!fits), ReduceOp::Max)? == 0 {
            let (sub, map) = self.0.as_mut().expect("fits");
            return m.refill_submatrix(Arc::make_mut(sub), map);
        }
        self.0 = None;
        let (sub, map) = m.submatrix_map(rows, row_layout, cols, col_layout)?;
        self.0 = Some((Arc::new(sub), map));
        Ok(())
    }
}

/// `A11 - A10 diag(A00)^-1 A01`, assembled, kept with its patterns.
struct Selfp<T: Scalar> {
    product: Product<T>,
    sum: Sum<T>,
}

impl<T: Scalar> Selfp<T> {
    fn new(a: &CsrMat<T>, b: &CsrMat<T>, c: &CsrMat<T>, d: &CsrMat<T>) -> Result<Self> {
        let product = Product::new(c, &scaled(a, b)?)?;
        let sum = Sum::new(d, -T::one(), product.matrix())?;
        Ok(Selfp { product, sum })
    }

    fn update(&mut self, a: &CsrMat<T>, b: &CsrMat<T>, c: &CsrMat<T>, d: &CsrMat<T>) -> Result<()> {
        self.product.update(c, &scaled(a, b)?)?;
        self.sum.update(d, -T::one(), self.product.matrix())
    }
}

/// `diag(a)^-1 b`.
fn scaled<T: Scalar>(a: &CsrMat<T>, b: &CsrMat<T>) -> Result<CsrMat<T>> {
    let mut s = b.clone();
    s.diagonal_scale(&a.diagonal_inverse()?)?;
    Ok(s)
}

impl<T: Scalar> State<T> {
    /// The operator's diagonal block of field `f`.
    fn mat(&self, f: usize) -> &Arc<CsrMat<T>> {
        self.mats.as_ref().unwrap_or(&self.pmats)[f].get()
    }

    /// The preconditioner matrix's diagonal block of field `f`.
    fn pmat(&self, f: usize) -> &Arc<CsrMat<T>> {
        self.pmats[f].get()
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The near-null space restricted to the field with indices `idx`: the vectors that stay
/// independent there, or `None` if none does. Collective.
fn restrict<T: Scalar>(
    ns: &NullSpace<T>,
    idx: &Indices,
    layout: &Arc<Layout>,
) -> Result<Option<NullSpace<T>>> {
    let mut ones = Vector::new(ns.layout());
    ones.set(T::one());
    let full = ns.has_constant().then_some(&ones).into_iter();
    let mut kept: Vec<Vector<T>> = Vec::new();
    for v in full.chain(ns.vectors()) {
        let mut vf = Vector::new(layout);
        vf.gather(v, idx, false)?;
        kept.push(vf);
        match NullSpace::new(layout, false, kept.clone()) {
            Ok(_) => {}
            Err(e) if e.kind() == oxpetsc_core::ErrorKind::ArgWrong => {
                kept.pop();
            }
            Err(e) => return Err(e),
        }
    }
    match kept.is_empty() {
        true => Ok(None),
        false => NullSpace::new(layout, false, kept).map(Some),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::{Comm, ErrorKind};
    use oxpetsc_mat::MatBuilder;

    /// A saddle point system on 11 unknowns with the pressure at 2, 5, and 9: a nonsymmetric
    /// A00, A10 = A01^T, and A11 = -eps I.
    fn system(eps: f64) -> Result<(CsrMat<f64>, Vec<Split>)> {
        let p = [2, 5, 9];
        let v: Vec<usize> = (0..11).filter(|i| !p.contains(i)).collect();
        let layout = Layout::from_global(&Comm::serial(), 11)?;
        let mut m = MatBuilder::square(&layout);
        let g = |i: usize| i as oxpetsc_core::GlobalIndex;
        for (k, &i) in v.iter().enumerate() {
            m.add(g(i), g(i), 4.0)?;
            if k > 0 {
                m.add(g(i), g(v[k - 1]), -1.3)?;
            }
            if k + 1 < v.len() {
                m.add(g(i), g(v[k + 1]), -0.7)?;
            }
        }
        for (q, &j) in p.iter().enumerate() {
            m.add(g(j), g(j), -eps)?;
            for (k, &i) in v.iter().enumerate() {
                let b = ((k + 2 * q) as f64).sin();
                if b.abs() > 0.3 {
                    m.add(g(i), g(j), b)?;
                    m.add(g(j), g(i), b)?;
                }
            }
        }
        let splits = vec![
            Split::new("velocity", v),
            Split::new("pressure", p.to_vec()),
        ];
        Ok((m.assemble()?, splits))
    }

    /// Solves with the options `opts` and returns the iterations and the error.
    #[cfg(feature = "faer")]
    fn solve(opts: &str, eps: f64) -> Result<(usize, f64)> {
        let (a, splits) = system(eps)?;
        let options = Options::default();
        options.parse_str(&format!("-pc_type fieldsplit -ksp_rtol 1e-12 {opts}"));
        let mut ksp = Ksp::new(&Comm::serial());
        ksp.set_from_options(&options)?;
        ksp.set_splits(Some(splits));
        let exact: Vec<f64> = (0..11).map(|i| (0.7 * i as f64).cos()).collect();
        let exact = Vector::from_vec(a.rows(), exact)?;
        let mut b = Vector::new(a.rows());
        a.mult(&exact, &mut b)?;
        let mut x = Vector::new(a.rows());
        let info = ksp.solve(&a, &b, &mut x)?;
        assert!(info.reason.converged(), "{opts}: {info:?}");
        x.axpy(-1.0, &exact)?;
        Ok((info.iterations, x.norm(oxpetsc_vec::NormType::Two)?))
    }

    #[test]
    #[cfg(feature = "faer")]
    fn exact_factorizations_converge_at_once() -> Result<()> {
        let exact = "-pc_fieldsplit_type schur -fieldsplit_velocity_pc_type lu \
                     -fieldsplit_velocity_ksp_rtol 1e-14 -fieldsplit_pressure_ksp_rtol 1e-14 \
                     -fieldsplit_pressure_pc_type jacobi -ksp_type fgmres";
        let cases = [
            ("full", 1, 0.0),
            ("lower", 2, 0.0),
            ("upper", 2, 0.0),
            // [A00 0; 0 -S] has the three eigenvalues 1 and (1 +- sqrt 5) / 2.
            ("diag", 3, 0.0),
            ("full", 1, 0.2),
        ];
        for (fact, its, eps) in cases {
            let opts = format!("{exact} -pc_fieldsplit_schur_fact_type {fact}");
            let (n, err) = solve(&opts, eps)?;
            assert_eq!(n, its, "{fact}");
            assert!(err < 1e-9, "{fact}: {err}");
        }
        // PETSc's older name, and each preconditioner of the Schur complement.
        for extra in [
            "-pc_fieldsplit_schur_factorization_type full",
            "-pc_fieldsplit_schur_precondition selfp",
            "-pc_fieldsplit_schur_precondition self -fieldsplit_pressure_pc_type none",
            "-fieldsplit_pressure_inner_ksp_type gmres -fieldsplit_pressure_inner_ksp_rtol 1e-14",
            "-fieldsplit_pressure_upper_ksp_type preonly -fieldsplit_pressure_upper_pc_type lu",
        ] {
            let (n, err) = solve(&format!("{exact} {extra}"), 0.2)?;
            assert_eq!(n, 1, "{extra}");
            assert!(err < 1e-9, "{extra}: {err}");
        }
        Ok(())
    }

    #[test]
    #[cfg(feature = "faer")]
    fn block_relaxations_converge() -> Result<()> {
        let lu = "-fieldsplit_velocity_pc_type lu -fieldsplit_pressure_pc_type lu";
        let (additive, err) = solve(&format!("-pc_fieldsplit_type additive {lu}"), 0.5)?;
        assert!(err < 1e-9, "{err}");
        let (gs, err) = solve(&format!("-pc_fieldsplit_type multiplicative {lu}"), 0.5)?;
        assert!(err < 1e-9, "{err}");
        // Block Gauss-Seidel solves the lower triangle exactly.
        assert!(gs < additive, "{gs} {additive}");
        Ok(())
    }

    #[test]
    fn fields_must_cover_the_unknowns() -> Result<()> {
        let (a, mut splits) = system(0.5)?;
        let b = Vector::new(a.rows());
        let mut x = Vector::new(a.rows());
        let options = Options::default();
        options.parse_str("-pc_type fieldsplit");
        let mut ksp = Ksp::new(&Comm::serial());
        ksp.set_from_options(&options)?;
        let err = ksp.solve(&a, &b, &mut x).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ArgWrong);
        splits[1] = Split::new("pressure", vec![2, 5]);
        ksp.set_splits(Some(splits));
        let err = ksp.solve(&a, &b, &mut x).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ArgWrong);
        Ok(())
    }

    #[test]
    fn near_null_vectors_restrict_to_each_field() -> Result<()> {
        // Component constants on 6 unknowns: x at 0, 3; y at 1, 4; p at 2, 5.
        let layout = Layout::from_local(&Comm::serial(), 6)?;
        let comp = |c: usize| {
            let mut v = Vector::new(&layout);
            v.cpu_mut()?
                .iter_mut()
                .skip(c)
                .step_by(3)
                .for_each(|x| *x = 1.0);
            Ok::<_, oxpetsc_core::Error>(v)
        };
        let ns = NullSpace::new(&layout, false, vec![comp(0)?, comp(1)?, comp(2)?])?;
        let velocity = Layout::from_local(&Comm::serial(), 4)?;
        let iv = Indices::new(&Comm::serial(), vec![0, 1, 3, 4])?;
        let ip = Indices::new(&Comm::serial(), vec![2, 5])?;
        let near = restrict(&ns, &iv, &velocity)?.expect("velocity keeps two");
        assert_eq!(near.vectors().len(), 2);
        let pressure = Layout::from_local(&Comm::serial(), 2)?;
        assert_eq!(
            restrict(&ns, &ip, &pressure)?.map(|n| n.vectors().len()),
            Some(1)
        );
        // The constants restrict to one vector on each field.
        let ones = NullSpace::<f64>::constant(&layout);
        assert_eq!(
            restrict(&ones, &iv, &velocity)?.map(|n| n.vectors().len()),
            Some(1)
        );
        Ok(())
    }
}
