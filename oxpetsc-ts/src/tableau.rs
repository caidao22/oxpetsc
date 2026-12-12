//! Butcher tableaux of explicit, diagonally implicit, and additive (IMEX) Runge-Kutta methods.

use oxpetsc_core::{Result, bail, ensure};
use std::sync::{Arc, Mutex, OnceLock};

/// An explicit Runge-Kutta method (PETSc's `TSRK` tableaux).
#[derive(Clone, Debug)]
pub struct RkTableau {
    /// The name that `-ts_rk_type` selects.
    pub name: String,
    /// The order of accuracy.
    pub order: usize,
    /// The stage coefficients, `s` by `s` and strictly lower triangular, row by row.
    pub a: Vec<f64>,
    /// The weights of the solution.
    pub b: Vec<f64>,
    /// The stage times.
    pub c: Vec<f64>,
    /// The weights of an embedded method of order `order - 1`, for error estimates.
    pub bembed: Option<Vec<f64>>,
}

impl RkTableau {
    /// A tableau from its coefficients. `c` defaults to the row sums of `a`, as in PETSc's
    /// `TSRKRegister()`.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if the sizes do not match or `a` is not strictly lower triangular.
    #[track_caller]
    pub fn new(
        name: &str,
        order: usize,
        a: &[f64],
        b: &[f64],
        c: Option<&[f64]>,
        bembed: Option<&[f64]>,
    ) -> Result<Self> {
        let s = b.len();
        ensure!(
            s > 0 && a.len() == s * s && c.is_none_or(|c| c.len() == s),
            ArgWrong,
            "a tableau of {s} stages needs {} values in a and {s} in c",
            s * s
        );
        ensure!(
            bembed.is_none_or(|e| e.len() == s),
            ArgWrong,
            "the embedded weights need {s} values"
        );
        ensure!(
            (0..s).all(|i| (i..s).all(|j| a[i * s + j] == 0.0)),
            ArgWrong,
            "an explicit method needs a strictly lower triangular a"
        );
        let c = match c {
            Some(c) => c.to_vec(),
            None => (0..s).map(|i| (0..s).map(|j| a[i * s + j]).sum()).collect(),
        };
        Ok(RkTableau {
            name: name.to_owned(),
            order,
            a: a.to_vec(),
            b: b.to_vec(),
            c,
            bembed: bembed.map(<[f64]>::to_vec),
        })
    }

    /// The number of stages.
    pub fn stages(&self) -> usize {
        self.b.len()
    }
}

/// A diagonally implicit Runge-Kutta method (PETSc's `TSDIRK` tableaux). The first stage may
/// be explicit; the others are implicit.
#[derive(Clone, Debug)]
pub struct DirkTableau {
    /// The name that `-ts_dirk_type` selects.
    pub name: String,
    /// The order of accuracy.
    pub order: usize,
    /// The stage coefficients, `s` by `s` and lower triangular, row by row.
    pub a: Vec<f64>,
    /// The weights of the solution.
    pub b: Vec<f64>,
    /// The stage times, the row sums of `a`.
    pub c: Vec<f64>,
    /// The weights of an embedded method of order `order - 1`, for error estimates.
    pub bembed: Option<Vec<f64>>,
}

impl DirkTableau {
    /// A tableau from its coefficients; `b` defaults to the last row of `a`, as in PETSc's
    /// `TSDIRKRegister()`.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if the sizes do not match, `a` is not lower triangular, or a stage other than
    /// the first is explicit.
    #[track_caller]
    pub fn new(
        name: &str,
        order: usize,
        a: &[f64],
        b: Option<&[f64]>,
        bembed: Option<&[f64]>,
    ) -> Result<Self> {
        let s = (a.len() as f64).sqrt() as usize;
        ensure!(
            s > 0 && a.len() == s * s,
            ArgWrong,
            "the tableau needs s * s values"
        );
        let sized = |v: Option<&[f64]>| v.is_none_or(|v| v.len() == s);
        ensure!(
            sized(b) && sized(bembed),
            ArgWrong,
            "the weights need {s} values"
        );
        ensure!(
            (0..s).all(|i| (i + 1..s).all(|j| a[i * s + j] == 0.0)),
            ArgWrong,
            "a diagonally implicit method needs a lower triangular a"
        );
        ensure!(
            (1..s).all(|i| a[i * s + i] != 0.0),
            ArgWrong,
            "only the first stage of a diagonally implicit method may be explicit"
        );
        let b = b.map_or_else(|| a[(s - 1) * s..].to_vec(), <[f64]>::to_vec);
        Ok(DirkTableau {
            name: name.to_owned(),
            order,
            c: (0..s).map(|i| (0..s).map(|j| a[i * s + j]).sum()).collect(),
            a: a.to_vec(),
            b,
            bembed: bembed.map(<[f64]>::to_vec),
        })
    }

    /// The number of stages.
    pub fn stages(&self) -> usize {
        self.b.len()
    }

    /// Whether the solution is the last stage (`b` is the last row of `a`).
    pub fn stiffly_accurate(&self) -> bool {
        let s = self.stages();
        self.b == self.a[(s - 1) * s..]
    }
}

/// An additive Runge-Kutta method (PETSc's `TSARKIMEX` tableaux): a diagonally implicit
/// tableau for the stiff term and an explicit one for the nonstiff term.
#[derive(Clone, Debug)]
pub struct ArkTableau {
    /// The name that `-ts_arkimex_type` selects.
    pub name: String,
    /// The order of accuracy.
    pub order: usize,
    /// The implicit stage coefficients, lower triangular, row by row.
    pub at: Vec<f64>,
    /// The implicit weights.
    pub bt: Vec<f64>,
    /// The implicit stage times.
    pub ct: Vec<f64>,
    /// The explicit stage coefficients, strictly lower triangular.
    pub a: Vec<f64>,
    /// The explicit weights.
    pub b: Vec<f64>,
    /// The explicit stage times.
    pub c: Vec<f64>,
    /// The implicit and explicit weights of an embedded method of order `order - 1`.
    pub bembed: Option<(Vec<f64>, Vec<f64>)>,
}

impl ArkTableau {
    /// A tableau from its coefficients, with PETSc's defaults (`TSARKIMEXRegister()`): `bt` is
    /// the last row of `at`, `b` is `bt`, the stage times are row sums, and the explicit
    /// embedded weights equal the implicit ones.
    ///
    /// # Errors
    ///
    /// `ArgWrong` if the sizes do not match or the tableaux have the wrong shape.
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        order: usize,
        at: &[f64],
        bt: Option<&[f64]>,
        a: &[f64],
        b: Option<&[f64]>,
        bembedt: Option<&[f64]>,
        bembed: Option<&[f64]>,
    ) -> Result<Self> {
        let s = (at.len() as f64).sqrt() as usize;
        ensure!(
            s > 0 && at.len() == s * s && a.len() == s * s,
            ArgWrong,
            "the tableaux need s * s values each"
        );
        let sized = |v: Option<&[f64]>| v.is_none_or(|v| v.len() == s);
        ensure!(
            sized(bt) && sized(b) && sized(bembedt) && sized(bembed),
            ArgWrong,
            "the weights need {s} values"
        );
        ensure!(
            (0..s).all(|i| (i + 1..s).all(|j| at[i * s + j] == 0.0))
                && (0..s).all(|i| (i..s).all(|j| a[i * s + j] == 0.0)),
            ArgWrong,
            "an IMEX method needs a lower triangular implicit and a strictly lower triangular \
             explicit tableau"
        );
        let bt = bt.map_or_else(|| at[(s - 1) * s..].to_vec(), <[f64]>::to_vec);
        let b = b.map_or_else(|| bt.clone(), <[f64]>::to_vec);
        let sums = |m: &[f64]| (0..s).map(|i| (0..s).map(|j| m[i * s + j]).sum()).collect();
        let bembed = bembedt.map(|e| (e.to_vec(), bembed.unwrap_or(e).to_vec()));
        Ok(ArkTableau {
            name: name.to_owned(),
            order,
            ct: sums(at),
            c: sums(a),
            at: at.to_vec(),
            bt,
            a: a.to_vec(),
            b,
            bembed,
        })
    }

    /// The number of stages.
    pub fn stages(&self) -> usize {
        self.bt.len()
    }

    /// Whether the first stage is explicit.
    pub fn explicit_first_stage(&self) -> bool {
        let s = self.stages();
        self.at[..s].iter().all(|&v| v == 0.0)
    }
}

fn rk_registry() -> &'static Mutex<Vec<Arc<RkTableau>>> {
    static REGISTRY: OnceLock<Mutex<Vec<Arc<RkTableau>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(builtin_rk()))
}

fn dirk_registry() -> &'static Mutex<Vec<Arc<DirkTableau>>> {
    static REGISTRY: OnceLock<Mutex<Vec<Arc<DirkTableau>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(builtin_dirk()))
}

fn ark_registry() -> &'static Mutex<Vec<Arc<ArkTableau>>> {
    static REGISTRY: OnceLock<Mutex<Vec<Arc<ArkTableau>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(builtin_ark()))
}

/// Adds an explicit Runge-Kutta method that `-ts_rk_type` can select (PETSc's
/// `TSRKRegister()`). Its discrete adjoint needs no further code.
///
/// # Errors
///
/// `ArgWrong` if a method of that name exists.
#[track_caller]
pub fn register_rk(tableau: RkTableau) -> Result<()> {
    let mut list = rk_registry().lock().expect("the registry is not poisoned");
    if list.iter().any(|t| t.name == tableau.name) {
        bail!(ArgWrong, "an RK method named {} exists", tableau.name);
    }
    list.push(Arc::new(tableau));
    Ok(())
}

/// Adds a diagonally implicit method that `-ts_dirk_type` can select (PETSc's
/// `TSDIRKRegister()`). Its discrete adjoint needs no further code.
///
/// # Errors
///
/// `ArgWrong` if a method of that name exists.
#[track_caller]
pub fn register_dirk(tableau: DirkTableau) -> Result<()> {
    let mut list = dirk_registry()
        .lock()
        .expect("the registry is not poisoned");
    if list.iter().any(|t| t.name == tableau.name) {
        bail!(ArgWrong, "a DIRK method named {} exists", tableau.name);
    }
    list.push(Arc::new(tableau));
    Ok(())
}

/// Adds an IMEX method that `-ts_arkimex_type` can select (PETSc's `TSARKIMEXRegister()`).
///
/// # Errors
///
/// `ArgWrong` if a method of that name exists.
#[track_caller]
pub fn register_arkimex(tableau: ArkTableau) -> Result<()> {
    let mut list = ark_registry().lock().expect("the registry is not poisoned");
    if list.iter().any(|t| t.name == tableau.name) {
        bail!(ArgWrong, "an ARKIMEX method named {} exists", tableau.name);
    }
    list.push(Arc::new(tableau));
    Ok(())
}

/// The RK method of that name.
pub(crate) fn rk(name: &str) -> Result<Arc<RkTableau>> {
    let list = rk_registry().lock().expect("the registry is not poisoned");
    match list.iter().find(|t| t.name == name) {
        Some(t) => Ok(t.clone()),
        None => {
            let names: Vec<&str> = list.iter().map(|t| t.name.as_str()).collect();
            bail!(
                Options,
                "unknown RK method {name}; known: {}",
                names.join(", ")
            )
        }
    }
}

/// The DIRK method of that name.
pub(crate) fn dirk(name: &str) -> Result<Arc<DirkTableau>> {
    let list = dirk_registry()
        .lock()
        .expect("the registry is not poisoned");
    match list.iter().find(|t| t.name == name) {
        Some(t) => Ok(t.clone()),
        None => {
            let names: Vec<&str> = list.iter().map(|t| t.name.as_str()).collect();
            bail!(
                Options,
                "unknown DIRK method {name}; known: {}",
                names.join(", ")
            )
        }
    }
}

/// The ARKIMEX method of that name.
pub(crate) fn arkimex(name: &str) -> Result<Arc<ArkTableau>> {
    let list = ark_registry().lock().expect("the registry is not poisoned");
    match list.iter().find(|t| t.name == name) {
        Some(t) => Ok(t.clone()),
        None => {
            let names: Vec<&str> = list.iter().map(|t| t.name.as_str()).collect();
            bail!(
                Options,
                "unknown ARKIMEX method {name}; known: {}",
                names.join(", ")
            )
        }
    }
}

/// PETSc's explicit tableaux, with its coefficients.
fn builtin_rk() -> Vec<Arc<RkTableau>> {
    let rk = |name: &str, order, a: &[f64], b: &[f64], e: Option<&[f64]>| {
        Arc::new(RkTableau::new(name, order, a, b, None, e).expect("built-in tableaux are valid"))
    };
    vec![
        rk("1fe", 1, &[0.0], &[1.0], None),
        rk(
            "2a",
            2,
            &[0.0, 0.0, 1.0, 0.0],
            &[0.5, 0.5],
            Some(&[1.0, 0.0]),
        ),
        rk("2b", 2, &[0.0, 0.0, 0.5, 0.0], &[0.0, 1.0], None),
        rk(
            "3",
            3,
            &[0.0, 0.0, 0.0, 2.0 / 3.0, 0.0, 0.0, -1.0 / 3.0, 1.0, 0.0],
            &[0.25, 0.5, 0.25],
            None,
        ),
        rk(
            "3bs",
            3,
            &[
                0.0,
                0.0,
                0.0,
                0.0,
                1.0 / 2.0,
                0.0,
                0.0,
                0.0,
                0.0,
                3.0 / 4.0,
                0.0,
                0.0,
                2.0 / 9.0,
                1.0 / 3.0,
                4.0 / 9.0,
                0.0,
            ],
            &[2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0],
            Some(&[7.0 / 24.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 8.0]),
        ),
        rk(
            "4",
            4,
            &[
                0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            ],
            &[1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
            None,
        ),
        rk(
            "5f",
            5,
            &[
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.25,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                3.0 / 32.0,
                9.0 / 32.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1932.0 / 2197.0,
                -7200.0 / 2197.0,
                7296.0 / 2197.0,
                0.0,
                0.0,
                0.0,
                439.0 / 216.0,
                -8.0,
                3680.0 / 513.0,
                -845.0 / 4104.0,
                0.0,
                0.0,
                -8.0 / 27.0,
                2.0,
                -3544.0 / 2565.0,
                1859.0 / 4104.0,
                -11.0 / 40.0,
                0.0,
            ],
            &[
                16.0 / 135.0,
                0.0,
                6656.0 / 12825.0,
                28561.0 / 56430.0,
                -9.0 / 50.0,
                2.0 / 55.0,
            ],
            Some(&[
                25.0 / 216.0,
                0.0,
                1408.0 / 2565.0,
                2197.0 / 4104.0,
                -1.0 / 5.0,
                0.0,
            ]),
        ),
        rk(
            "5dp",
            5,
            &[
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0 / 5.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                3.0 / 40.0,
                9.0 / 40.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                44.0 / 45.0,
                -56.0 / 15.0,
                32.0 / 9.0,
                0.0,
                0.0,
                0.0,
                0.0,
                19372.0 / 6561.0,
                -25360.0 / 2187.0,
                64448.0 / 6561.0,
                -212.0 / 729.0,
                0.0,
                0.0,
                0.0,
                9017.0 / 3168.0,
                -355.0 / 33.0,
                46732.0 / 5247.0,
                49.0 / 176.0,
                -5103.0 / 18656.0,
                0.0,
                0.0,
                35.0 / 384.0,
                0.0,
                500.0 / 1113.0,
                125.0 / 192.0,
                -2187.0 / 6784.0,
                11.0 / 84.0,
                0.0,
            ],
            &[
                35.0 / 384.0,
                0.0,
                500.0 / 1113.0,
                125.0 / 192.0,
                -2187.0 / 6784.0,
                11.0 / 84.0,
                0.0,
            ],
            Some(&[
                5179.0 / 57600.0,
                0.0,
                7571.0 / 16695.0,
                393.0 / 640.0,
                -92097.0 / 339200.0,
                187.0 / 2100.0,
                1.0 / 40.0,
            ]),
        ),
    ]
}

/// Backward Euler, Crank-Nicolson (the trapezoidal rule), and PETSc's diagonally implicit
/// tableaux of orders 1 to 3, with its coefficients.
fn builtin_dirk() -> Vec<Arc<DirkTableau>> {
    let s2 = std::f64::consts::SQRT_2;
    let us2 = 0.292_893_218_813_452_5_f64;
    let dirk = |name: &str, order, a: &[f64], b: Option<&[f64]>, e: Option<&[f64]>| {
        Arc::new(DirkTableau::new(name, order, a, b, e).expect("built-in tableaux are valid"))
    };
    // ESDIRK3(2I)4L[2]SA of Kennedy and Carpenter with c3 = 1.
    let g = 0.435_866_521_508_459_f64;
    let a32 = (1.0 - 2.0 * g) / (4.0 * g);
    let b2 = (-2.0 + 3.0) / (12.0 * g * (1.0 - 2.0 * g));
    let b3 = (1.0 - 6.0 * g + 6.0 * g * g) / (3.0 * (1.0 - 2.0 * g));
    let b1 = 1.0 - b2 - b3 - g;
    vec![
        dirk("beuler", 1, &[1.0], None, None),
        dirk("cn", 2, &[0.0, 0.0, 0.5, 0.5], None, None),
        dirk(
            "s212",
            2,
            &[1.0, 0.0, -1.0, 1.0],
            Some(&[0.5, 0.5]),
            Some(&[1.0, 0.0]),
        ),
        dirk(
            "es122sal",
            1,
            &[0.0, 0.0, 0.0, 1.0],
            None,
            Some(&[0.5, 0.5]),
        ),
        dirk(
            "es213sal",
            2,
            &[0.0, 0.0, 0.0, us2, us2, 0.0, s2 / 4.0, s2 / 4.0, us2],
            None,
            Some(&[
                (1.0 - s2 / 4.0) / 3.0,
                (3.0 * s2 / 4.0 + 1.0) / 3.0,
                us2 / 3.0,
            ]),
        ),
        dirk(
            "es324sal",
            3,
            &[
                0.0,
                0.0,
                0.0,
                0.0,
                g,
                g,
                0.0,
                0.0,
                1.0 - a32 - g,
                a32,
                g,
                0.0,
                b1,
                b2,
                b3,
                g,
            ],
            None,
            Some(&[1.0 - a32 - g, a32, g, 0.0]),
        ),
        dirk(
            "es325sal",
            3,
            &[
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                9.0 / 40.0,
                9.0 / 40.0,
                0.0,
                0.0,
                0.0,
                19.0 / 72.0,
                14.0 / 45.0,
                9.0 / 40.0,
                0.0,
                0.0,
                3337.0 / 11520.0,
                233.0 / 720.0,
                207.0 / 1280.0,
                9.0 / 40.0,
                0.0,
                7415.0 / 34776.0,
                9920.0 / 30429.0,
                4845.0 / 9016.0,
                -5827.0 / 19320.0,
                9.0 / 40.0,
            ],
            None,
            Some(&[
                23705.0 / 104328.0,
                29720.0 / 91287.0,
                4225.0 / 9016.0,
                -69304987.0 / 337732920.0,
                42843.0 / 233080.0,
            ]),
        ),
    ]
}

/// PETSc's additive tableaux, with its coefficients.
fn builtin_ark() -> Vec<Arc<ArkTableau>> {
    let s2 = std::f64::consts::SQRT_2;
    let us2 = 0.292_893_218_813_452_5_f64;
    #[allow(clippy::too_many_arguments)]
    let ark = |name: &str,
               order,
               at: &[f64],
               bt: Option<&[f64]>,
               a: &[f64],
               b: Option<&[f64]>,
               e: Option<&[f64]>| {
        Arc::new(
            ArkTableau::new(name, order, at, bt, a, b, e, None)
                .expect("built-in tableaux are valid"),
        )
    };
    let second = [
        0.0,
        0.0,
        0.0,
        1.0 - 1.0 / s2,
        1.0 - 1.0 / s2,
        0.0,
        1.0 / (2.0 * s2),
        1.0 / (2.0 * s2),
        1.0 - 1.0 / s2,
    ];
    let second_embed = [(4. - s2) / 8., (4. - s2) / 8., 1.0 / (2. * s2)];
    vec![
        ark(
            "1bee",
            2,
            &[1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.5],
            Some(&[0.0, 0.5, 0.5]),
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0],
            Some(&[0.0, 0.5, 0.5]),
            Some(&[1.0, 0.0, 0.0]),
        ),
        ark(
            "ars122",
            2,
            &[0.0, 0.0, 0.0, 0.5],
            Some(&[0.0, 1.0]),
            &[0.0, 0.0, 0.5, 0.0],
            Some(&[0.0, 1.0]),
            Some(&[0.5, 0.5]),
        ),
        ark(
            "a2",
            2,
            &[0.0, 0.0, 0.5, 0.5],
            Some(&[0.5, 0.5]),
            &[0.0, 0.0, 1.0, 0.0],
            Some(&[0.5, 0.5]),
            Some(&[0.0, 1.0]),
        ),
        ark(
            "l2",
            2,
            &[us2, 0.0, 1.0 - 2.0 * us2, us2],
            Some(&[0.5, 0.5]),
            &[0.0, 0.0, 1.0, 0.0],
            Some(&[0.5, 0.5]),
            Some(&[0.0, 1.0]),
        ),
        ark(
            "2c",
            2,
            &second,
            None,
            &[0.0, 0.0, 0.0, 2.0 - s2, 0.0, 0.0, 0.5, 0.5, 0.0],
            None,
            Some(&second_embed),
        ),
        ark(
            "2d",
            2,
            &second,
            None,
            &[0.0, 0.0, 0.0, 2.0 - s2, 0.0, 0.0, 0.75, 0.25, 0.0],
            None,
            Some(&second_embed),
        ),
        ark(
            "2e",
            2,
            &second,
            None,
            &[
                0.0,
                0.0,
                0.0,
                2.0 - s2,
                0.0,
                0.0,
                (3.0 - 2.0 * s2) / 6.0,
                (3.0 + 2.0 * s2) / 6.0,
                0.0,
            ],
            None,
            Some(&second_embed),
        ),
        ark(
            "prssp2",
            2,
            &[0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 1. / 3., 1. / 3., 1. / 3.],
            None,
            &[0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0],
            None,
            None,
        ),
        ark(
            "3",
            3,
            &[
                0.0,
                0.0,
                0.0,
                0.0,
                1767732205903. / 4055673282236.,
                1767732205903. / 4055673282236.,
                0.0,
                0.0,
                2746238789719. / 10658868560708.,
                -640167445237. / 6845629431997.,
                1767732205903. / 4055673282236.,
                0.0,
                1471266399579. / 7840856788654.,
                -4482444167858. / 7529755066697.,
                11266239266428. / 11593286722821.,
                1767732205903. / 4055673282236.,
            ],
            None,
            &[
                0.0,
                0.0,
                0.0,
                0.0,
                1767732205903. / 2027836641118.,
                0.0,
                0.0,
                0.0,
                5535828885825. / 10492691773637.,
                788022342437. / 10882634858940.,
                0.0,
                0.0,
                6485989280629. / 16251701735622.,
                -4246266847089. / 9704473918619.,
                10755448449292. / 10357097424841.,
                0.0,
            ],
            None,
            Some(&[
                2756255671327. / 12835298489170.,
                -10771552573575. / 22201958757719.,
                9247589265047. / 10645013368117.,
                2193209047091. / 5459859503100.,
            ]),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tableaux_are_consistent() {
        // Weights sum to 1, and the stage times are the row sums.
        for t in builtin_rk() {
            let sum: f64 = t.b.iter().sum();
            assert!((sum - 1.0).abs() < 1e-14, "{}: {sum}", t.name);
        }
        for t in builtin_ark() {
            let (sb, sbt): (f64, f64) = (t.b.iter().sum(), t.bt.iter().sum());
            assert!(
                (sb - 1.0).abs() < 1e-12 && (sbt - 1.0).abs() < 1e-12,
                "{}",
                t.name
            );
        }
        for t in builtin_dirk() {
            let (sb, s) = (t.b.iter().sum::<f64>(), t.stages());
            assert!((sb - 1.0).abs() < 1e-12, "{}", t.name);
            if let Some(e) = &t.bembed {
                assert!((e.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{}", t.name);
            }
            // Order 2: b . c = 1/2; order 3 also b . c^2 = 1/3 and b . A c = 1/6.
            let bc: f64 = (0..s).map(|i| t.b[i] * t.c[i]).sum();
            assert!(t.order < 2 || (bc - 0.5).abs() < 1e-12, "{}", t.name);
            let bcc: f64 = (0..s).map(|i| t.b[i] * t.c[i] * t.c[i]).sum();
            let bac: f64 = (0..s)
                .map(|i| t.b[i] * (0..s).map(|j| t.a[i * s + j] * t.c[j]).sum::<f64>())
                .sum();
            assert!(
                t.order < 3 || ((bcc - 1.0 / 3.0).abs() < 1e-12 && (bac - 1.0 / 6.0).abs() < 1e-12),
                "{}",
                t.name
            );
        }
        assert!(dirk("es213sal").unwrap().stiffly_accurate());
        assert!(!dirk("s212").unwrap().stiffly_accurate());
        assert!(DirkTableau::new("x", 1, &[1.0, 0.0, 0.0, 0.0], None, None).is_err());
        assert!(arkimex("3").unwrap().explicit_first_stage());
        assert!(!arkimex("1bee").unwrap().explicit_first_stage());
        assert!(rk("nope").is_err());
    }
}
