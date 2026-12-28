//! Distributed structured grids (PETSc's `DMDA`) in one, two, and three dimensions.

use oxpetsc_core::{Comm, GlobalIndex, MemSpace, Options, Result, Scalar, ensure, log_event};
use oxpetsc_mat::CsrMat;
use oxpetsc_vec::{Layout, Sf, Vector};
use std::fmt::Debug;
use std::ops::{Index, IndexMut};
use std::sync::Arc;

/// The shape of the stencil, which decides the ghost points and the matrix pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stencil {
    /// Points along the axes only: the 3-, 5-, or 7-point stencil for width 1.
    Star,
    /// All points of the box: the 3-, 9-, or 27-point stencil for width 1.
    Box,
}

oxpetsc_core::option_choices!(Stencil {
    "star" => Stencil::Star,
    "box" => Stencil::Box,
});

/// What lies past the edge of the grid in one direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Nothing: the grid ends.
    None,
    /// The grid wraps around: point `-1` is point `m - 1`, and point `m` is point `0`.
    Periodic,
}

pub use oxpetsc_kernel::GridPoint;

/// A box of grid points `xs..xe` by `ys..ye` by `zs..ze`, in global grid coordinates. Unused
/// dimensions have the range `0..1`. The ghosted region of a periodic grid extends past its edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// The first point in x.
    pub xs: GlobalIndex,
    /// One past the last point in x.
    pub xe: GlobalIndex,
    /// The first point in y.
    pub ys: GlobalIndex,
    /// One past the last point in y.
    pub ye: GlobalIndex,
    /// The first point in z.
    pub zs: GlobalIndex,
    /// One past the last point in z.
    pub ze: GlobalIndex,
}

impl Region {
    /// The number of points in x.
    pub fn xm(&self) -> usize {
        (self.xe - self.xs) as usize
    }

    /// The number of points in y.
    pub fn ym(&self) -> usize {
        (self.ye - self.ys) as usize
    }

    /// The number of points in z.
    pub fn zm(&self) -> usize {
        (self.ze - self.zs) as usize
    }

    /// The number of points.
    pub fn len(&self) -> usize {
        self.xm() * self.ym() * self.zm()
    }

    /// Whether the region has no points.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the point is in the region.
    pub fn contains<P: GridPoint>(&self, p: P) -> bool {
        let [i, j, k] = p.coords();
        (self.xs..self.xe).contains(&i)
            && (self.ys..self.ye).contains(&j)
            && (self.zs..self.ze).contains(&k)
    }

    /// The position of a point in the region, x fastest. The point has the region's dimension.
    #[inline(always)]
    pub(crate) fn offset<P: GridPoint>(&self, p: P) -> usize {
        let [i, j, k] = p.coords();
        let inside = (self.xs..self.xe).contains(&i)
            && (P::DIM < 2 || (self.ys..self.ye).contains(&j))
            && (P::DIM < 3 || (self.zs..self.ze).contains(&k));
        assert!(inside, "point {p:?} is outside the region {self:?}");
        let mut at = (i - self.xs) as usize;
        if P::DIM >= 2 {
            at += (j - self.ys) as usize * self.xm();
        }
        if P::DIM >= 3 {
            at += (k - self.zs) as usize * self.xm() * self.ym();
        }
        at
    }
}

const AXES: [&str; 3] = ["x", "y", "z"];

/// Builds a [`Da`].
///
/// The defaults are one degree of freedom per point, a star stencil of width 1, no periodic
/// directions, and a process grid chosen by the same rule as PETSc.
#[derive(Clone, Debug)]
pub struct DaBuilder {
    comm: Comm,
    dim: usize,
    sizes: [GlobalIndex; 3],
    boundary: Vec<Boundary>,
    dof: usize,
    width: usize,
    stencil: Stencil,
    procs: Vec<Option<usize>>,
    // The number of refinements and the factor in each direction, applied by `build`.
    refine: (usize, [GlobalIndex; 3]),
    // The first point of each process in each direction, as `Da::coarsen` sets them.
    starts: Option<[Vec<GlobalIndex>; 3]>,
    // How many times the grid was refined from the one the user gave.
    level: usize,
}

impl DaBuilder {
    fn new(comm: &Comm, dim: usize, sizes: [GlobalIndex; 3]) -> Self {
        DaBuilder {
            comm: comm.clone(),
            dim,
            sizes,
            boundary: vec![Boundary::None; dim],
            dof: 1,
            width: 1,
            stencil: Stencil::Star,
            procs: vec![None; dim],
            refine: (0, [2; 3]),
            starts: None,
            level: 0,
        }
    }

    /// Starts a 1-D grid of `mx` points.
    pub fn new_1d(comm: &Comm, mx: GlobalIndex) -> Self {
        Self::new(comm, 1, [mx, 1, 1])
    }

    /// Starts a 2-D grid of `mx` by `my` points.
    pub fn new_2d(comm: &Comm, mx: GlobalIndex, my: GlobalIndex) -> Self {
        Self::new(comm, 2, [mx, my, 1])
    }

    /// Starts a 3-D grid of `mx` by `my` by `mz` points.
    pub fn new_3d(comm: &Comm, mx: GlobalIndex, my: GlobalIndex, mz: GlobalIndex) -> Self {
        Self::new(comm, 3, [mx, my, mz])
    }

    /// Sets the number of degrees of freedom per point.
    pub fn dof(mut self, dof: usize) -> Self {
        self.dof = dof;
        self
    }

    /// Sets the stencil width: how many points the stencil reaches in each direction.
    pub fn stencil_width(mut self, width: usize) -> Self {
        self.width = width;
        self
    }

    /// Sets the stencil shape.
    pub fn stencil(mut self, stencil: Stencil) -> Self {
        self.stencil = stencil;
        self
    }

    /// Sets the boundary in each direction, one entry per dimension.
    pub fn boundary(mut self, boundary: &[Boundary]) -> Self {
        self.boundary = boundary.to_vec();
        self
    }

    /// Sets the number of processes in each direction, one entry per dimension. `None` lets the
    /// grid choose.
    pub fn processes(mut self, procs: &[Option<usize>]) -> Self {
        self.procs = procs.to_vec();
        self
    }

    /// Refines the grid `times` times when it is built. Each refinement turns `m` points into `r
    /// (m - 1) + 1`, or `r m` in a periodic direction, with the factor `r` of each direction.
    pub fn refine(mut self, times: usize, factors: [GlobalIndex; 3]) -> Self {
        self.refine = (times, factors);
        self
    }

    /// Reads the grid options, listed in the [crate documentation](crate#options), for the
    /// directions the grid has. `-da_refine` refines as [`DaBuilder::refine`].
    ///
    /// # Errors
    ///
    /// `Options` if an option has an invalid value.
    pub fn set_from_options(mut self, options: &Options) -> Result<Self> {
        options.section("Structured grid (DMDA)");
        let axes = &AXES[..self.dim];
        for (d, a) in axes.iter().enumerate() {
            let help = format!("number of grid points in {a}");
            self.sizes[d] = options.read(&format!("da_grid_{a}"), self.sizes[d], &help)?;
        }
        for (d, a) in axes.iter().enumerate() {
            let shown = self.procs.get(d).copied().flatten();
            let shown = shown.map_or("decide".to_owned(), |p| p.to_string());
            let help = format!("number of processes in {a}");
            let key = format!("da_processors_{a}");
            if let Some(p) = options.read_optional(&key, &shown, &help)? {
                self.procs.resize(self.dim, None);
                self.procs[d] = Some(p);
            }
        }
        self.stencil = options.read("da_stencil_type", self.stencil, "stencil shape")?;
        self.width = options.read("da_stencil_width", self.width, "stencil width")?;
        let (times, mut factors) = self.refine;
        let times = options.read("da_refine", times, "number of times to refine the grid")?;
        for (d, a) in axes.iter().enumerate() {
            let key = format!("da_refine_{a}");
            let help = format!("refinement factor in {a}");
            factors[d] = options.read(&key, factors[d], &help)?;
            ensure!(factors[d] >= 1, Options, "-{key} must be at least 1");
        }
        self.refine = (times, factors);
        Ok(self)
    }

    /// Creates the grid. Collective.
    ///
    /// # Errors
    ///
    /// - `ArgWrong` if a size, the number of degrees of freedom, or a number of processes is not
    ///   positive, if the boundaries or process counts do not have one entry per dimension, or
    ///   if the process grid does not match the number of processes.
    /// - `OutOfRange` if a process gets fewer points in a direction than the stencil width, or
    ///   more points than the local index limit.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn build(self) -> Result<Da> {
        let dim = self.dim;
        let size = self.comm.size();
        ensure!(
            self.boundary.len() == dim && self.procs.len() == dim,
            ArgWrong,
            "a {dim}-D grid needs {dim} boundaries and process counts, not {} and {}",
            self.boundary.len(),
            self.procs.len()
        );
        let mut boundary = [Boundary::None; 3];
        boundary[..dim].copy_from_slice(&self.boundary);
        let (times, factors) = self.refine;
        ensure!(
            self.sizes.iter().all(|&m| m >= 1) && factors.iter().all(|&r| r >= 1),
            ArgWrong,
            "the grid size {:?} and refinement factors {factors:?} must be positive",
            &self.sizes[..dim]
        );
        let mut sizes = self.sizes;
        for d in 0..dim {
            for _ in 0..times {
                let (m, r) = (sizes[d], factors[d]);
                sizes[d] = if boundary[d] == Boundary::Periodic {
                    r * m
                } else {
                    r * (m - 1) + 1
                };
            }
        }
        ensure!(self.dof >= 1, ArgWrong, "dof must be at least 1");
        let (procs, starts) = match self.starts {
            Some(starts) => (starts.clone().map(|s| s.len() - 1), starts),
            None => {
                let mut given = [None; 3];
                given[..dim].copy_from_slice(&self.procs);
                let procs = process_grid(dim, sizes, size, given)?;
                (procs, [0, 1, 2].map(|d| split(sizes[d], procs[d])))
            }
        };
        let s = self.width as GlobalIndex;
        for d in 0..dim {
            let (m, p, a) = (sizes[d], procs[d], AXES[d]);
            ensure!(
                m >= p as GlobalIndex,
                OutOfRange,
                "{m} grid points in {a} cannot be divided over {p} processes"
            );
            let narrow = starts[d].windows(2).any(|w| w[1] - w[0] < s);
            ensure!(
                !narrow || (p == 1 && boundary[d] == Boundary::None),
                OutOfRange,
                "a process has fewer grid points in {a} than the stencil width {s}"
            );
        }
        let rank = self.comm.rank();
        let r = [
            rank % procs[0],
            rank / procs[0] % procs[1],
            rank / (procs[0] * procs[1]),
        ];
        let lo = |d: usize| starts[d][r[d]];
        let hi = |d: usize| starts[d][r[d] + 1];
        let owned = Region {
            xs: lo(0),
            xe: hi(0),
            ys: lo(1),
            ye: hi(1),
            zs: lo(2),
            ze: hi(2),
        };
        let ghost = |d: usize| match boundary[d] {
            _ if d >= dim => (0, 1),
            Boundary::Periodic => (lo(d) - s, hi(d) + s),
            Boundary::None => ((lo(d) - s).max(0), (hi(d) + s).min(sizes[d])),
        };
        let ((xs, xe), (ys, ye), (zs, ze)) = (ghost(0), ghost(1), ghost(2));
        let ghosted = Region {
            xs,
            xe,
            ys,
            ye,
            zs,
            ze,
        };
        let layout = Layout::from_local(&self.comm, owned.len() * self.dof)?;
        let (periods, five_point) = color_periods(dim, sizes, boundary, self.width, self.stencil);
        let mut da = Da {
            comm: self.comm,
            dim,
            sizes,
            boundary,
            dof: self.dof,
            width: self.width,
            stencil: self.stencil,
            procs,
            starts,
            owned,
            ghosted,
            layout,
            periods,
            five_point,
            ghost_sf: None,
            ghost_positions: Arc::new(Vec::new()),
            factors,
            level: self.level + times,
        };
        da.setup_ghosts()?;
        Ok(da)
    }
}

/// The process grid: the user's choice, or PETSc's rule for a squarish division.
#[track_caller]
fn process_grid(
    dim: usize,
    sizes: [GlobalIndex; 3],
    size: usize,
    procs: [Option<usize>; 3],
) -> Result<[usize; 3]> {
    let [mx, my, mz] = sizes.map(|m| m as f64);
    let sz = size as f64;
    // The largest count from `start` down for which `rest` divides the processes evenly.
    let fit = |start: f64, rest: &dyn Fn(usize) -> usize| {
        let mut m = (start as usize).max(1);
        while m > 0 && m * rest(m) != size {
            m -= 1;
        }
        m
    };
    let quotient = |d: usize| size.checked_div(d).unwrap_or(0);
    let [m, n, p] = match (dim, procs) {
        (1, [m, ..]) => [m.unwrap_or(size), 1, 1],
        (2, [Some(m), Some(n), _]) => [m, n, 1],
        (2, [None, Some(n), _]) => [quotient(n), n, 1],
        (2, [Some(m), None, _]) => [m, quotient(m), 1],
        (2, [None, None, _]) => {
            let m = fit(0.5 + (mx * sz / my).sqrt(), &|m| size / m);
            let n = quotient(m);
            if mx > my && m < n {
                [n, m, 1]
            } else {
                [m, n, 1]
            }
        }
        (_, [Some(m), Some(n), Some(p)]) => [m, n, p],
        (_, [None, Some(n), Some(p)]) => [quotient(n * p), n, p],
        (_, [Some(m), None, Some(p)]) => [m, quotient(m * p), p],
        (_, [Some(m), Some(n), None]) => [m, n, quotient(m * n)],
        (_, [None, None, Some(p)]) => {
            let m = fit(0.5 + (mx * sz / (my * p as f64)).sqrt(), &|m| {
                quotient(m * p) * p
            });
            let n = quotient(m * p);
            if mx > my && m < n {
                [n, m, p]
            } else {
                [m, n, p]
            }
        }
        (_, [None, Some(n), None]) => {
            let m = fit(0.5 + (mx * sz / (mz * n as f64)).sqrt(), &|m| {
                quotient(m * n) * n
            });
            let p = quotient(m * n);
            if mx > mz && m < p {
                [p, n, m]
            } else {
                [m, n, p]
            }
        }
        (_, [Some(m), None, None]) => {
            let n = fit(0.5 + (my * sz / (mz * m as f64)).sqrt(), &|n| {
                quotient(m * n) * m
            });
            let p = quotient(m * n);
            if my > mz && n < p {
                [m, p, n]
            } else {
                [m, n, p]
            }
        }
        (_, [None, None, None]) => {
            let n = fit(0.5 + (my * my * sz / (mz * mx)).powf(1.0 / 3.0), &|n| {
                size / n
            })
            .max(1);
            let m = fit(0.5 + (mx * sz / (mz * n as f64)).sqrt(), &|m| {
                quotient(m * n) * n
            });
            let p = quotient(m * n);
            if mx > mz && m < p {
                [p, n, m]
            } else {
                [m, n, p]
            }
        }
    };
    ensure!(
        m >= 1 && n >= 1 && p >= 1 && m * n * p == size,
        ArgWrong,
        "a {} process grid does not match {size} processes",
        [m, n, p][..dim]
            .iter()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(" x ")
    );
    Ok([m, n, p])
}

impl<T: Scalar> oxpetsc_ksp::Hierarchy<T> for Da {
    /// The grids from the one first given to this one: [`Da::refine_level`] plus one.
    fn default_levels(&self) -> usize {
        self.level + 1
    }

    /// Coarsens `levels - 1` times and interpolates between the grids.
    fn interpolations(&self, levels: usize) -> Result<Vec<CsrMat<T>>> {
        self.between_levels(levels, Da::interpolation)
    }

    /// Coarsens `levels - 1` times and injects between the grids.
    fn injections(&self, levels: usize) -> Result<Option<Vec<CsrMat<T>>>> {
        self.between_levels(levels, Da::injection).map(Some)
    }
}

impl Da {
    /// `f(fine, coarse)` for each grid and the next coarser one, `levels - 1` times, coarsest
    /// first.
    fn between_levels<T: Scalar>(
        &self,
        levels: usize,
        f: impl Fn(&Da, &Da) -> Result<CsrMat<T>>,
    ) -> Result<Vec<CsrMat<T>>> {
        let mut ms = Vec::with_capacity(levels.saturating_sub(1));
        let mut fine: Option<Da> = None;
        for _ in 1..levels {
            let finer = fine.as_ref().unwrap_or(self);
            let coarse = finer.coarsen()?;
            ms.push(f(finer, &coarse)?);
            fine = Some(coarse);
        }
        ms.reverse();
        Ok(ms)
    }
}

/// The coarse points of each process in one direction, from its fine points `fine`, so that each
/// process's coarse points lie under its fine points within the stencil width `s` (PETSc's
/// `DMDACoarsenOwnershipRanges()`).
#[track_caller]
fn coarsen_counts(
    fine: &[GlobalIndex],
    periodic: bool,
    s: GlobalIndex,
    r: GlobalIndex,
) -> Result<Vec<GlobalIndex>> {
    if r == 1 {
        return Ok(fine.to_vec());
    }
    let m = fine.len();
    let edge = GlobalIndex::from(!periodic);
    let total: GlobalIndex = fine.iter().sum();
    let mut remaining = edge + (total - edge) / r;
    let (mut startc, mut startf) = (0, 0);
    let mut coarse = Vec::with_capacity(m);
    for (i, &f) in fine.iter().enumerate() {
        let left = (m - i) as GlobalIndex;
        let mut want = remaining / left + GlobalIndex::from(remaining % left != 0);
        if i + 1 < m {
            let nextf = startf + f;
            // The next process's first coarse point stays within a stencil width of its first
            // fine point, and this process's last coarse point within one of its last.
            while nextf / r < startc + want - s {
                want -= 1;
            }
            while (nextf - 1 + r - 1) / r > startc + want - 1 + s {
                want += 1;
            }
            ensure!(
                want >= 0
                    && want <= remaining
                    && nextf / r >= startc + want - s
                    && (nextf - 1 + r - 1) / r <= startc + want - 1 + s,
                OutOfRange,
                "no coarse ownership fits the fine ownership"
            );
        }
        coarse.push(want);
        startc += want;
        startf += f;
        remaining -= want;
    }
    Ok(coarse)
}

/// The coarse points around a fine point and their Q1 weights, as offsets from the coarse point
/// at or below it. `t` is the fine point's position in its coarse cell and `off[d]` whether it
/// lies strictly inside the cell in direction `d`. The formulas are PETSc's, so the weights
/// round alike.
fn q1_weights(
    dim: usize,
    t: [f64; 3],
    off: [bool; 3],
    cols: &mut Vec<[GlobalIndex; 3]>,
    weights: &mut Vec<f64>,
) {
    cols.clear();
    weights.clear();
    let [x, y, z] = t;
    let mut push = |c: [GlobalIndex; 3], w: f64| {
        cols.push(c);
        weights.push(w);
    };
    match dim {
        1 => {
            push([0, 0, 0], -x + 1.0);
            if off[0] {
                push([1, 0, 0], x);
            }
        }
        2 => {
            push([0, 0, 0], x * y - x - y + 1.0);
            if off[0] {
                push([1, 0, 0], -x * y + x);
            }
            if off[1] {
                push([0, 1, 0], -x * y + y);
            }
            if off[0] && off[1] {
                push([1, 1, 0], x * y);
            }
        }
        _ => {
            let (a, b, c) = (2.0 * x - 1.0, 2.0 * y - 1.0, 2.0 * z - 1.0);
            let w = |sa: f64, sb: f64, sc: f64| {
                0.125 * (1.0 + sa * a) * (1.0 + sb * b) * (1.0 + sc * c)
            };
            push([0, 0, 0], w(-1.0, -1.0, -1.0));
            if off[0] {
                push([1, 0, 0], w(1.0, -1.0, -1.0));
            }
            if off[1] {
                push([0, 1, 0], w(-1.0, 1.0, -1.0));
            }
            if off[2] {
                push([0, 0, 1], w(-1.0, -1.0, 1.0));
            }
            if off[0] && off[1] {
                push([1, 1, 0], w(1.0, 1.0, -1.0));
            }
            if off[1] && off[2] {
                push([0, 1, 1], w(-1.0, 1.0, 1.0));
            }
            if off[0] && off[2] {
                push([1, 0, 1], w(1.0, -1.0, 1.0));
            }
            if off[0] && off[1] && off[2] {
                push([1, 1, 1], w(1.0, 1.0, 1.0));
            }
        }
    }
}

/// The first point of each of `parts` parts of `0..n`, and `n`: the first `n % parts` parts get
/// one point more.
fn split(n: GlobalIndex, parts: usize) -> Vec<GlobalIndex> {
    let p = parts as GlobalIndex;
    (0..=p).map(|r| r * (n / p) + r.min(n % p)).collect()
}

/// The coloring's period in each direction, and whether the 5-point coloring applies. A
/// periodic direction needs a period that divides its size.
fn color_periods(
    dim: usize,
    sizes: [GlobalIndex; 3],
    boundary: [Boundary; 3],
    width: usize,
    stencil: Stencil,
) -> ([GlobalIndex; 3], bool) {
    let periodic = |d: usize| boundary[d] == Boundary::Periodic;
    let five_point = dim == 2
        && stencil == Stencil::Star
        && width == 1
        && (0..2).all(|d| !periodic(d) || sizes[d] % 5 == 0);
    let col = 2 * width as GlobalIndex + 1;
    let periods = [0, 1, 2].map(|d| {
        let m = sizes[d];
        if d >= dim {
            1
        } else if !periodic(d) {
            col
        } else if m <= col {
            m
        } else {
            (col..=m).find(|c| m % c == 0).unwrap_or(m)
        }
    });
    (periods, five_point)
}

/// A structured grid in one, two, or three dimensions, distributed over processes (PETSc's
/// `DMDA`).
///
/// Each process owns a box of points. The global vector holds the points of process 0 first,
/// then process 1, and so on, with processes numbered x fastest. Within a process, points are
/// ordered by `k`, then `j`, then `i`, and the degrees of freedom of a point are adjacent. This is
/// PETSc's ordering, so solvers see the same matrices as in PETSc.
///
/// A local vector holds the owned points and the ghost points around them, up to the stencil
/// width. [`Da::global_to_local`] fills it. In a periodic direction the ghost points continue
/// past the edge: on the process that owns point `0`, point `-1` is a ghost of point `m - 1`.
///
/// Views take points as `i`, `(i, j)`, or `(i, j, k)`, matching the grid's dimension.
///
/// # Examples
///
/// ```
/// use oxpetsc_core::Comm;
/// use oxpetsc_dm::{Boundary, DaBuilder};
///
/// # fn main() -> oxpetsc_core::Result<()> {
/// let da = DaBuilder::new_2d(&Comm::serial(), 4, 3).dof(2).build()?;
/// let mut x = da.global_vector::<f64>();
/// let r = da.owned();
/// let mut v = da.owned_view_mut::<f64, 2>(&mut x)?;
/// for j in r.ys..r.ye {
///     for i in r.xs..r.xe {
///         v[(i, j)] = [i as f64, j as f64];
///     }
/// }
/// let mut local = da.local_vec();
/// da.global_to_local(&x, &mut local)?;
/// let g = da.ghosted_view::<f64, 2>(&local)?;
/// assert_eq!(g[(3, 2)], [3.0, 2.0]);
///
/// // A periodic 1-D grid: the ghost point -1 holds the value of point 4.
/// let da = DaBuilder::new_1d(&Comm::serial(), 5)
///     .boundary(&[Boundary::Periodic])
///     .build()?;
/// let mut x = da.global_vector::<f64>();
/// x.as_mut_slice().copy_from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0]);
/// let mut local = da.local_vec();
/// da.global_to_local(&x, &mut local)?;
/// let g = da.ghosted_view::<f64, 1>(&local)?;
/// assert_eq!((g[-1], g[5]), ([4.0], [0.0]));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Da {
    comm: Comm,
    dim: usize,
    sizes: [GlobalIndex; 3],
    boundary: [Boundary; 3],
    dof: usize,
    width: usize,
    stencil: Stencil,
    procs: [usize; 3],
    starts: [Vec<GlobalIndex>; 3],
    owned: Region,
    ghosted: Region,
    layout: Arc<Layout>,
    periods: [GlobalIndex; 3],
    five_point: bool,
    // Ghost update: leaves are the ghost values, stored at `ghost_positions` in a local vector.
    ghost_sf: Option<Arc<Sf>>,
    ghost_positions: Arc<Vec<usize>>,
    // The refinement factor in each direction, which coarsening divides by.
    factors: [GlobalIndex; 3],
    // How many times the grid was refined from the one the user gave.
    level: usize,
}

impl Da {
    /// The communicator.
    pub fn comm(&self) -> &Comm {
        &self.comm
    }

    /// The same grid with its vectors and matrices in host memory, for values that cannot live
    /// on a device, such as dual numbers.
    ///
    /// # Errors
    ///
    /// Those of the layout and ghost setup.
    pub fn on_host(&self) -> Result<Da> {
        let mut da = self.clone();
        da.comm = self.comm.with_device(oxpetsc_core::Device::host());
        da.layout = Layout::from_local(&da.comm, self.owned.len() * self.dof)?;
        da.setup_ghosts()?;
        Ok(da)
    }

    /// The number of dimensions: 1, 2, or 3.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The number of points in x.
    pub fn mx(&self) -> GlobalIndex {
        self.sizes[0]
    }

    /// The number of points in y, 1 for a 1-D grid.
    pub fn my(&self) -> GlobalIndex {
        self.sizes[1]
    }

    /// The number of points in z, 1 for a 1-D or 2-D grid.
    pub fn mz(&self) -> GlobalIndex {
        self.sizes[2]
    }

    /// The boundary in each direction, one entry per dimension.
    pub fn boundary(&self) -> &[Boundary] {
        &self.boundary[..self.dim]
    }

    /// The number of degrees of freedom per point.
    pub fn dof(&self) -> usize {
        self.dof
    }

    /// The stencil width.
    pub fn stencil_width(&self) -> usize {
        self.width
    }

    /// The stencil shape.
    pub fn stencil(&self) -> Stencil {
        self.stencil
    }

    /// The number of processes in x, y, and z, 1 in the unused directions.
    pub fn processes(&self) -> [usize; 3] {
        self.procs
    }

    /// The points this process owns.
    pub fn owned(&self) -> Region {
        self.owned
    }

    /// The points of this process's local vectors: the owned points and the ghost points.
    pub fn ghosted(&self) -> Region {
        self.ghosted
    }

    /// The layout of global vectors.
    pub fn layout(&self) -> &Arc<Layout> {
        &self.layout
    }

    /// A global vector of zeros.
    pub fn global_vector<T: Scalar>(&self) -> Vector<T> {
        Vector::new(&self.layout)
    }

    /// A local vector of zeros: the values of the ghosted region, by point.
    pub fn local_vec<T: Scalar>(&self) -> Vec<T> {
        vec![T::zero(); self.ghosted.len() * self.dof]
    }

    /// The global index of degree of freedom `c` at a point, which may belong to any process. In
    /// a periodic direction the point may lie past the edge.
    ///
    /// # Panics
    ///
    /// If the point does not have the grid's dimension or lies outside a non-periodic direction.
    pub fn global_index<P: GridPoint>(&self, p: P, c: usize) -> GlobalIndex {
        assert_eq!(P::DIM, self.dim, "point {p:?} on a {}-D grid", self.dim);
        self.index_of(p.coords(), c)
    }

    /// The point in the grid of `p`: wraps periodic directions and checks the others.
    pub(crate) fn wrap(&self, p: [GlobalIndex; 3]) -> [GlobalIndex; 3] {
        let mut q = p;
        for d in 0..3 {
            let m = self.sizes[d];
            if self.boundary[d] == Boundary::Periodic {
                q[d] = p[d].rem_euclid(m);
            }
            assert!((0..m).contains(&q[d]), "point {p:?} is outside the grid");
        }
        q
    }

    pub(crate) fn index_of(&self, p: [GlobalIndex; 3], c: usize) -> GlobalIndex {
        let q = self.wrap(p);
        // Per direction: the process coordinate, the offset in its box, and the box's length.
        let (mut r, mut off, mut len) = ([0; 3], [0; 3], [0; 3]);
        for d in 0..3 {
            let s = &self.starts[d];
            let k = s.partition_point(|&x| x <= q[d]) - 1;
            (r[d], off[d], len[d]) = (k, q[d] - s[k], s[k + 1] - s[k]);
        }
        let rank = r[0] + self.procs[0] * (r[1] + self.procs[1] * r[2]);
        let point = (off[2] * len[1] + off[1]) * len[0] + off[0];
        self.layout.ranges()[rank] + point * self.dof as GlobalIndex + c as GlobalIndex
    }

    /// Whether the stencil contains the offset `delta`, ignoring the boundary.
    fn in_stencil(&self, delta: [GlobalIndex; 3]) -> bool {
        let s = self.width as GlobalIndex;
        delta.iter().all(|d| d.abs() <= s)
            && (self.stencil == Stencil::Box || delta.iter().filter(|&&d| d != 0).count() <= 1)
    }

    /// The points of a region, x fastest.
    fn points(r: Region) -> impl Iterator<Item = [GlobalIndex; 3]> {
        (r.zs..r.ze)
            .flat_map(move |k| (r.ys..r.ye).flat_map(move |j| (r.xs..r.xe).map(move |i| [i, j, k])))
    }

    fn setup_ghosts(&mut self) -> Result<()> {
        let (o, g, dof) = (self.owned, self.ghosted, self.dof);
        let lo = [o.xs, o.ys, o.zs];
        let hi = [o.xe, o.ye, o.ze];
        let mut leaves = Vec::new();
        let mut positions = Vec::new();
        for (at, p) in Self::points(g).enumerate() {
            let outside = (0..3).filter(|&d| !(lo[d]..hi[d]).contains(&p[d])).count();
            // A star stencil needs only the ghosts outside the owned box in one direction.
            if outside == 0 || (self.stencil == Stencil::Star && outside > 1) {
                continue;
            }
            for c in 0..dof {
                leaves.push(self.index_of(p, c));
                positions.push(at * dof + c);
            }
        }
        self.ghost_sf = Some(Arc::new(Sf::from_global_indices(&self.layout, &leaves)?));
        self.ghost_positions = Arc::new(positions);
        Ok(())
    }

    /// Copies the owned values of `global` into `local` and fills the ghost values from the
    /// processes that own them. Collective (PETSc's `DMGlobalToLocal()`).
    ///
    /// With a star stencil, the ghost points outside the stencil keep their values.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `global` does not have the grid's layout, or `local` does not have the
    ///   size of [`Da::local_vec`].
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn global_to_local<T: Scalar>(&self, global: &Vector<T>, local: &mut [T]) -> Result<()> {
        let (o, g, dof) = (self.owned, self.ghosted, self.dof);
        ensure!(
            global.layout().same(&self.layout) && local.len() == g.len() * dof,
            Incompatible,
            "the vectors do not belong to this grid"
        );
        let _e = log_event!("DMGlobalToLocal");
        let sf = self.ghost_sf.as_ref().expect("build() sets up the ghosts");
        let global = global.host_view();
        let pending = sf.bcast_begin(&global)?;
        let row = o.xm() * dof;
        let rows = (o.zs..o.ze).flat_map(|k| (o.ys..o.ye).map(move |j| (j, k)));
        for (n, (j, k)) in rows.enumerate() {
            let at = g.offset((o.xs, j, k)) * dof;
            local[at..at + row].copy_from_slice(&global[n * row..(n + 1) * row]);
        }
        let mut ghosts = vec![T::zero(); self.ghost_positions.len()];
        pending.end(&mut ghosts)?;
        for (&p, &v) in self.ghost_positions.iter().zip(&ghosts) {
            local[p] = v;
        }
        Ok(())
    }

    /// The ghost update: its star forest, and where each leaf goes in a local vector.
    #[cfg(feature = "cuda")]
    pub(crate) fn ghost_update(&self) -> (&Sf, &[usize]) {
        let sf = self.ghost_sf.as_ref().expect("build() sets up the ghosts");
        (sf, &self.ghost_positions)
    }

    /// The numbering of `Da::index_of` for device kernels.
    #[cfg(feature = "cuda")]
    pub(crate) fn numbering(&self) -> crate::cuda::Numbering<'_> {
        let o = self.owned;
        let lens = [o.xm(), o.ym(), o.zm()].map(|l| l as GlobalIndex);
        let mut axes = [Vec::new(), Vec::new(), Vec::new()];
        let at = self.starts.each_ref().map(|s| {
            let first = axes[0].len() as GlobalIndex;
            for (k, w) in s.windows(2).enumerate() {
                for q in w[0]..w[1] {
                    axes[0].push(k as GlobalIndex);
                    axes[1].push(q - w[0]);
                    axes[2].push(w[1] - w[0]);
                }
            }
            first
        });
        let periodic = self
            .boundary
            .map(|b| GlobalIndex::from(b == Boundary::Periodic));
        let mut params = [0; crate::cuda::NUMBERING_PARAMS];
        params[0..3].copy_from_slice(&[o.xs, o.ys, o.zs]);
        params[3..6].copy_from_slice(&lens);
        params[6..9].copy_from_slice(&self.sizes);
        params[9..12].copy_from_slice(&periodic);
        params[12..15].copy_from_slice(&at);
        params[15] = self.procs[0] as GlobalIndex;
        params[16] = self.procs[1] as GlobalIndex;
        params[17] = self.dof as GlobalIndex;
        params[18] = axes[0].len() as GlobalIndex;
        crate::cuda::Numbering {
            params,
            tables: axes.concat(),
            ranges: self.layout.ranges(),
            points: o.len(),
        }
    }

    /// A view of a local vector by point, `D` values per point. `view[p]` is point `p` of the
    /// ghosted region.
    ///
    /// # Errors
    ///
    /// `Incompatible` if `D` is not the number of degrees of freedom, or `local` does not have the
    /// size of [`Da::local_vec`].
    #[track_caller]
    pub fn ghosted_view<'a, T: Scalar, const D: usize>(
        &self,
        local: &'a [T],
    ) -> Result<GhostedView<'a, T, D>> {
        self.check_view::<D>(local.len(), self.ghosted)?;
        Ok(GhostedView {
            data: local,
            region: self.ghosted,
            dim: self.dim,
        })
    }

    /// A view of the owned values of a global vector in host memory by point, `D` values per
    /// point, for reading and writing. For a vector in another memory space, take
    /// [`Vector::host_view_mut`] and pass it to [`Da::owned_view`].
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `D` is not the number of degrees of freedom, or `global` does not have
    ///   the grid's layout.
    /// - `Unsupported` if `global` is not in host memory.
    #[track_caller]
    pub fn owned_view_mut<'a, T: Scalar, const D: usize>(
        &self,
        global: &'a mut Vector<T>,
    ) -> Result<OwnedViewMut<'a, T, D>> {
        ensure!(
            global.layout().same(&self.layout),
            Incompatible,
            "the vector does not belong to this grid"
        );
        ensure!(
            self.layout.space() == MemSpace::Host,
            Unsupported,
            "the vector is in {:?} memory; view its host_view_mut() with owned_view()",
            self.layout.space()
        );
        self.owned_view(global.as_mut_slice())
    }

    #[track_caller]
    pub(crate) fn check_view<const D: usize>(&self, len: usize, region: Region) -> Result<()> {
        ensure!(
            D == self.dof && len == region.len() * D,
            Incompatible,
            "a view with {D} values per point of {len} values does not fit a grid with {} degrees of freedom and {} points",
            self.dof,
            region.len()
        );
        Ok(())
    }

    /// A matrix with the stencil's sparsity pattern and zero values (PETSc's `DMCreateMatrix()`).
    /// Each degree of freedom couples to all degrees of freedom of the points in its stencil.
    /// On a communicator with a CUDA device, the matrix is built in CUDA memory. Collective.
    ///
    /// # Errors
    ///
    /// As [`CsrMat::from_rows`], or on a CUDA device, `CsrMat::from_device_rows`.
    pub fn create_matrix<T: Scalar>(&self) -> Result<CsrMat<T>> {
        let s = self.width as GlobalIndex;
        let reach = |d: usize| if d < self.dim { -s..=s } else { 0..=0 };
        let mut deltas = Vec::new();
        for dk in reach(2) {
            for dj in reach(1) {
                for di in reach(0) {
                    if self.in_stencil([di, dj, dk]) {
                        deltas.push([di, dj, dk]);
                    }
                }
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.layout.comm().device().cuda() {
            let _e = log_event!("MatAssembly");
            let rows = crate::cuda::grid_rows::<T>(cuda, &self.numbering(), &deltas);
            if let Some(rows) = self.layout.comm().all_ok(rows)? {
                return CsrMat::from_device_rows(&self.layout, &self.layout, &rows);
            }
        }
        let inside = |q: [GlobalIndex; 3]| {
            (0..3).all(|d| {
                self.boundary[d] == Boundary::Periodic || (0..self.sizes[d]).contains(&q[d])
            })
        };
        // Owned points come in the order of their rows, so the rows go straight to the matrix.
        let rows = self.owned.len() * self.dof;
        let mut rowptr = Vec::with_capacity(rows + 1);
        rowptr.push(0);
        let mut columns = Vec::with_capacity(rows * deltas.len() * self.dof);
        let mut cols = Vec::new();
        for p in Self::points(self.owned) {
            cols.clear();
            for delta in &deltas {
                let q = [0, 1, 2].map(|d| p[d] + delta[d]);
                if inside(q) {
                    let first = self.index_of(q, 0);
                    cols.extend(first..first + self.dof as GlobalIndex);
                }
            }
            // A periodic direction shorter than the stencil reaches some points twice.
            cols.sort_unstable();
            cols.dedup();
            for _ in 0..self.dof {
                columns.extend_from_slice(&cols);
                rowptr.push(columns.len());
            }
        }
        let values = vec![T::zero(); columns.len()];
        CsrMat::from_rows(&self.layout, &self.layout, rowptr, columns, values)
    }

    /// How many times the grid was refined from the one first given ([`DaBuilder::refine`],
    /// `-da_refine`). Coarsening lowers it by one.
    pub fn refine_level(&self) -> usize {
        self.level
    }

    /// The grid coarsened once by the refinement factors (PETSc's `DMCoarsen()`): `m` points
    /// become `(m - 1) / r + 1`, or `m / r` in a periodic direction. Each process owns the
    /// coarse points under its fine points, within a stencil width. Collective.
    ///
    /// # Errors
    ///
    /// - `OutOfRange` if no ownership fits, or the coarse grid is too small for the processes.
    /// - Errors of [`DaBuilder::build`].
    #[track_caller]
    pub fn coarsen(&self) -> Result<Da> {
        let _e = log_event!("DMCoarsen");
        let mut sizes = self.sizes;
        let mut starts = self.starts.clone();
        for d in 0..self.dim {
            let (m, r) = (self.sizes[d], self.factors[d]);
            let periodic = self.boundary[d] == Boundary::Periodic;
            sizes[d] = if periodic { m / r } else { 1 + (m - 1) / r };
            let counts: Vec<GlobalIndex> = self.starts[d].windows(2).map(|w| w[1] - w[0]).collect();
            let coarse = coarsen_counts(&counts, periodic, self.width as GlobalIndex, r)?;
            starts[d] = std::iter::once(0)
                .chain(coarse.iter().scan(0, |s, &c| {
                    *s += c;
                    Some(*s)
                }))
                .collect();
        }
        let mut b = DaBuilder::new(&self.comm, self.dim, sizes)
            .dof(self.dof)
            .stencil_width(self.width)
            .stencil(self.stencil)
            .boundary(&self.boundary[..self.dim]);
        b.refine = (0, self.factors);
        b.starts = Some(starts);
        b.level = self.level.saturating_sub(1);
        b.build()
    }

    /// The interpolation from `coarse` to this grid by multilinear (Q1) functions, as PETSc's
    /// `DMCreateInterpolation()` for `DMDA`. Each degree of freedom interpolates from the same
    /// degree of freedom. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the grids differ in dimension, degrees of freedom, or boundaries, or
    ///   the sizes are not in an integer ratio: `m - 1 = r (M - 1)`, or `m = r M` periodic.
    /// - Errors of [`MatBuilder::assemble`](oxpetsc_mat::MatBuilder::assemble).
    #[track_caller]
    pub fn interpolation<T: Scalar>(&self, coarse: &Da) -> Result<CsrMat<T>> {
        let ratio = self.ratio(coarse)?;
        let _e = log_event!("DMCreateInterp");
        // Per direction: each owned fine coordinate's coarse coordinate below (relative to the
        // first), offset, and whether it lies between coarse points; and each coarse
        // coordinate's process, offset in that process, and length there.
        let o = self.owned;
        let (lo, hi) = ([o.xs, o.ys, o.zs], [o.xe, o.ye, o.ze]);
        let mut fine: [Vec<(usize, f64, bool)>; 3] = Default::default();
        let mut axes: [Vec<(usize, GlobalIndex, GlobalIndex)>; 3] = Default::default();
        for d in 0..3 {
            let r = ratio[d];
            let first = lo[d] / r;
            fine[d] = (lo[d]..hi[d])
                .map(|p| {
                    let pc = p / r;
                    (
                        (pc - first) as usize,
                        (p - pc * r) as f64 / r as f64,
                        p != pc * r,
                    )
                })
                .collect();
            let mut last = (hi[d] - 1) / r + 1;
            if coarse.boundary[d] == Boundary::None {
                last = last.min(coarse.sizes[d] - 1);
            }
            axes[d] = (first..=last)
                .map(|q| {
                    let q = q.rem_euclid(coarse.sizes[d]);
                    let s = &coarse.starts[d];
                    let k = s.partition_point(|&x| x <= q) - 1;
                    (k, q - s[k], s[k + 1] - s[k])
                })
                .collect();
        }
        let [p0, p1, _] = coarse.procs;
        let (ranges, dof) = (coarse.layout.ranges(), self.dof as GlobalIndex);
        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.layout.comm().device().cuda() {
            let tables = crate::cuda::InterpTables {
                dim: self.dim,
                dof,
                fine: &fine,
                axes: &axes,
                ranges,
                procs: [p0, p1],
            };
            if let Some(rows) = crate::cuda::interpolation_rows::<T>(cuda, &tables)? {
                return CsrMat::from_device_rows(&self.layout, &coarse.layout, &rows);
            }
        }
        let n = self.layout.local_size();
        let mut rowptr = Vec::with_capacity(n + 1);
        rowptr.push(0);
        let (mut columns, mut values) = (Vec::with_capacity(4 * n), Vec::with_capacity(4 * n));
        let (mut cols, mut weights) = (Vec::with_capacity(8), Vec::with_capacity(8));
        let mut row: Vec<(GlobalIndex, f64)> = Vec::with_capacity(8);
        for fz in &fine[2] {
            for fy in &fine[1] {
                for fx in &fine[0] {
                    let (base, t, off) =
                        ([fx.0, fy.0, fz.0], [fx.1, fy.1, fz.1], [fx.2, fy.2, fz.2]);
                    q1_weights(self.dim, t, off, &mut cols, &mut weights);
                    for c in 0..dof {
                        row.clear();
                        for (o, &w) in cols.iter().zip(&weights) {
                            let a = |d: usize| axes[d][base[d] + o[d] as usize];
                            let (x, y, z) = (a(0), a(1), a(2));
                            let start = ranges[x.0 + p0 * (y.0 + p1 * z.0)];
                            row.push((start + ((z.1 * y.2 + y.1) * x.2 + x.1) * dof + c, w));
                        }
                        // Owners of different coarse points can number them out of order, and a
                        // periodic direction of one coarse point repeats it.
                        row.sort_unstable_by_key(|e| e.0);
                        let mut last = None;
                        for &(col, w) in &row {
                            if last == Some(col) {
                                *values.last_mut().expect("a previous entry") += T::from_f64(w);
                            } else {
                                columns.push(col);
                                values.push(T::from_f64(w));
                                last = Some(col);
                            }
                        }
                        rowptr.push(columns.len());
                    }
                }
            }
        }
        CsrMat::from_rows(&self.layout, &coarse.layout, rowptr, columns, values)
    }

    /// The injection of this grid's values into `coarse` at the points they share, as PETSc's
    /// `DMCreateInjection()` for `DMDA`: each row of a coarse point takes the fine point at the
    /// same place. Collective.
    ///
    /// # Errors
    ///
    /// As [`Da::interpolation`].
    #[track_caller]
    pub fn injection<T: Scalar>(&self, coarse: &Da) -> Result<CsrMat<T>> {
        let ratio = self.ratio(coarse)?;
        let n = coarse.layout.local_size();
        let mut columns = Vec::with_capacity(n);
        for p in Self::points(coarse.owned) {
            let q = [p[0] * ratio[0], p[1] * ratio[1], p[2] * ratio[2]];
            columns.extend((0..self.dof).map(|c| self.index_of(q, c)));
        }
        let rowptr = (0..=n).collect();
        CsrMat::from_rows(
            &coarse.layout,
            &self.layout,
            rowptr,
            columns,
            vec![T::one(); n],
        )
    }

    /// The refinement ratio from `coarse` to this grid in each direction.
    #[track_caller]
    fn ratio(&self, coarse: &Da) -> Result<[GlobalIndex; 3]> {
        ensure!(
            self.dim == coarse.dim && self.dof == coarse.dof && self.boundary == coarse.boundary,
            Incompatible,
            "the coarse grid needs the dimension, degrees of freedom, and boundaries of the fine grid"
        );
        let mut ratio = [1; 3];
        for d in 0..self.dim {
            let (m, mc) = (self.sizes[d], coarse.sizes[d]);
            let r = match self.boundary[d] {
                Boundary::Periodic if mc > 0 => m / mc,
                Boundary::None if mc > 1 => (m - 1) / (mc - 1),
                _ => 0,
            };
            let exact = match self.boundary[d] {
                Boundary::Periodic => r * mc == m,
                Boundary::None => r * (mc - 1) == m - 1,
            };
            ensure!(
                r >= 1 && exact,
                Incompatible,
                "{m} fine points in {} are not an integer refinement of {mc} coarse points",
                AXES[d]
            );
            ratio[d] = r;
        }
        Ok(ratio)
    }

    /// Colors the owned degrees of freedom so that no two columns of the same color share a row
    /// of the matrix from [`Da::create_matrix`], for [`FdColoring`](oxpetsc_mat::FdColoring).
    /// The colors are those of PETSc's `DMCreateColoring()`: five per degree of freedom for a
    /// 2-D star stencil of width 1, and `(2 s + 1)^d` per degree of freedom otherwise. A periodic
    /// direction whose size `2 s + 1` does not divide, where PETSc stops, gets the smallest
    /// period above `2 s + 1` that does.
    pub fn coloring(&self) -> Vec<u32> {
        let mut colors = Vec::with_capacity(self.owned.len() * self.dof);
        for p in Self::points(self.owned) {
            colors.extend((0..self.dof).map(|c| self.color(p, c)));
        }
        colors
    }

    /// The color of degree of freedom `c` at any point, as in [`Da::coloring`]. Ghost points of
    /// a periodic direction get the color of the point they copy.
    fn color(&self, p: [GlobalIndex; 3], c: usize) -> u32 {
        let [i, j, k] = p;
        let point = if self.five_point {
            (3 * j + i).rem_euclid(5)
        } else {
            let [cx, cy, cz] = self.periods;
            i.rem_euclid(cx) + cx * (j.rem_euclid(cy) + cy * k.rem_euclid(cz))
        };
        (c as GlobalIndex + self.dof as GlobalIndex * point) as u32
    }

    /// A view by point of `data`, which holds `D` values for each owned point in the order of
    /// global vectors, for example a [`Vector::host_view_mut`].
    ///
    /// # Errors
    ///
    /// `Incompatible` if `D` is not the number of degrees of freedom or `data` does not hold `D`
    /// values per owned point.
    #[track_caller]
    pub fn owned_view<'a, T, const D: usize>(
        &self,
        data: &'a mut [T],
    ) -> Result<OwnedViewMut<'a, T, D>> {
        self.check_view::<D>(data.len(), self.owned)?;
        Ok(OwnedViewMut {
            data,
            region: self.owned,
            dim: self.dim,
        })
    }
}

/// The position of point `p` in a view's data, checking its dimension.
#[inline(always)]
fn view_offset<P: GridPoint, const D: usize>(region: &Region, dim: usize, p: P) -> usize {
    assert!(P::DIM == dim, "point {p:?} in a view of a {dim}-D grid");
    region.offset(p) * D
}

/// Values of a local vector by grid point (PETSc's `DMDAVecGetArrayRead()` on a local vector).
#[derive(Clone, Copy, Debug)]
pub struct GhostedView<'a, T, const D: usize> {
    data: &'a [T],
    region: Region,
    dim: usize,
}

impl<T, const D: usize> GhostedView<'_, T, D> {
    /// The points of the view.
    pub fn region(&self) -> Region {
        self.region
    }
}

impl<T, P: GridPoint, const D: usize> Index<P> for GhostedView<'_, T, D> {
    type Output = [T; D];

    /// The values at a point. Panics if the point is outside the ghosted region.
    #[inline(always)]
    fn index(&self, p: P) -> &[T; D] {
        let k = view_offset::<P, D>(&self.region, self.dim, p);
        self.data[k..k + D]
            .try_into()
            .expect("the slice holds D values")
    }
}

/// The owned values of a global vector by grid point (PETSc's `DMDAVecGetArray()`).
#[derive(Debug)]
pub struct OwnedViewMut<'a, T, const D: usize> {
    data: &'a mut [T],
    region: Region,
    dim: usize,
}

impl<T, const D: usize> OwnedViewMut<'_, T, D> {
    /// The points of the view.
    pub fn region(&self) -> Region {
        self.region
    }
}

impl<T, P: GridPoint, const D: usize> Index<P> for OwnedViewMut<'_, T, D> {
    type Output = [T; D];

    /// The values at a point. Panics if the point is not owned.
    #[inline(always)]
    fn index(&self, p: P) -> &[T; D] {
        let k = view_offset::<P, D>(&self.region, self.dim, p);
        self.data[k..k + D]
            .try_into()
            .expect("the slice holds D values")
    }
}

impl<T, P: GridPoint, const D: usize> IndexMut<P> for OwnedViewMut<'_, T, D> {
    /// The values at a point. Panics if the point is not owned.
    #[inline(always)]
    fn index_mut(&mut self, p: P) -> &mut [T; D] {
        let k = view_offset::<P, D>(&self.region, self.dim, p);
        (&mut self.data[k..k + D])
            .try_into()
            .expect("the slice holds D values")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::ErrorKind;

    fn grid(dim: usize, sizes: [GlobalIndex; 3], size: usize) -> Result<[usize; 3]> {
        process_grid(dim, sizes, size, [None; 3])
    }

    #[test]
    fn process_grids_follow_petsc() -> Result<()> {
        assert_eq!(grid(1, [10, 1, 1], 3)?, [3, 1, 1]);
        assert_eq!(grid(2, [4, 4, 1], 1)?, [1, 1, 1]);
        assert_eq!(grid(2, [4, 4, 1], 2)?, [1, 2, 1]);
        assert_eq!(grid(2, [4, 4, 1], 4)?, [2, 2, 1]);
        assert_eq!(grid(2, [100, 10, 1], 4)?, [4, 1, 1]);
        assert_eq!(grid(2, [10, 100, 1], 6)?, [1, 6, 1]);
        assert_eq!(grid(3, [4, 4, 4], 2)?, [1, 1, 2]);
        assert_eq!(grid(3, [4, 4, 4], 4)?, [1, 2, 2]);
        assert_eq!(grid(3, [4, 4, 4], 8)?, [2, 2, 2]);
        assert_eq!(grid(3, [100, 10, 10], 4)?, [4, 1, 1]);
        let given = |procs| process_grid(2, [4, 4, 1], 6, procs);
        assert_eq!(given([Some(3), None, None])?, [3, 2, 1]);
        assert_eq!(
            given([Some(4), None, None]).unwrap_err().kind(),
            ErrorKind::ArgWrong
        );
        let given = |procs| process_grid(3, [8, 8, 8], 8, procs);
        assert_eq!(given([None, None, Some(2)])?, [2, 2, 2]);
        assert_eq!(given([Some(1), None, None])?, [1, 2, 4]);
        assert_eq!(split(10, 3), [0, 4, 7, 10]);
        Ok(())
    }

    #[test]
    fn serial_grid() -> Result<()> {
        let da = DaBuilder::new_2d(&Comm::serial(), 5, 4)
            .dof(3)
            .stencil(Stencil::Box)
            .build()?;
        assert_eq!(da.owned(), da.ghosted());
        assert_eq!(da.global_index((2, 1), 1), (5 + 2) * 3 + 1);
        let a = da.create_matrix::<f64>()?;
        // Interior points couple to 9 points, edges to 6, corners to 4.
        let points = 9 * 3 * 2 + 6 * (2 * 3 + 2 * 2) + 4 * 4;
        assert_eq!(a.local_nnz(), points * 3 * 3);
        Ok(())
    }

    #[test]
    fn grids_in_one_and_three_dimensions() -> Result<()> {
        let da = DaBuilder::new_3d(&Comm::serial(), 4, 3, 5).build()?;
        assert_eq!(da.global_index((1, 2, 3), 0), (3 * 3 + 2) * 4 + 1);
        // Interior points couple to 7 points; each face point loses one neighbor.
        let a = da.create_matrix::<f64>()?;
        let faces = 2 * (3 * 5 + 4 * 5 + 4 * 3);
        assert_eq!(a.local_nnz(), 7 * 60 - faces);
        assert_eq!(da.coloring().iter().max(), Some(&26));

        let da = DaBuilder::new_1d(&Comm::serial(), 6)
            .boundary(&[Boundary::Periodic])
            .stencil_width(2)
            .build()?;
        assert_eq!(da.ghosted().xs..da.ghosted().xe, -2..8);
        assert_eq!(da.global_index(-1, 0), 5);
        // Every point couples to 5 points, across the ends too; the period is 6 for 5 colors.
        let a = da.create_matrix::<f64>()?;
        assert_eq!(
            a.row(0).iter().map(|e| e.0).collect::<Vec<_>>(),
            [0, 1, 2, 4, 5]
        );
        assert_eq!(da.coloring().iter().max(), Some(&5));
        Ok(())
    }

    #[test]
    fn refinement_keeps_periodic_spacing() -> Result<()> {
        let options = Options::new();
        options.parse_str("-da_refine 2");
        // The options come first and the boundary later, as refinement waits for build().
        let da = DaBuilder::new_2d(&Comm::serial(), 5, 5)
            .set_from_options(&options)?
            .boundary(&[Boundary::Periodic, Boundary::None])
            .build()?;
        assert_eq!((da.mx(), da.my()), (20, 17));
        Ok(())
    }

    #[test]
    fn colorings_are_valid() -> Result<()> {
        let periodic = [Boundary::Periodic; 3];
        let none = [Boundary::None; 3];
        for (dim, sizes, boundary, stencil, width, ncolors) in [
            (2, [11, 9, 1], none, Stencil::Star, 1, 5),
            (2, [11, 9, 1], none, Stencil::Box, 1, 9),
            (2, [11, 9, 1], none, Stencil::Star, 2, 25),
            (2, [10, 15, 1], periodic, Stencil::Star, 1, 5),
            (2, [11, 8, 1], periodic, Stencil::Star, 1, 44),
            (1, [7, 1, 1], periodic, Stencil::Star, 1, 7),
            (1, [2, 1, 1], periodic, Stencil::Star, 1, 2),
            (3, [5, 4, 6], none, Stencil::Box, 1, 27),
            (3, [5, 4, 6], periodic, Stencil::Star, 1, 5 * 4 * 3),
        ] {
            let da = DaBuilder::new(&Comm::serial(), dim, sizes)
                .boundary(&boundary[..dim])
                .dof(2)
                .stencil(stencil)
                .stencil_width(width)
                .build()?;
            let colors = da.coloring();
            assert_eq!(
                colors.iter().max().map(|&c| c as usize + 1),
                Some(2 * ncolors),
                "{sizes:?} {boundary:?} {stencil:?} {width}"
            );
            let a = da.create_matrix::<f64>()?;
            let csr = a.diag_block();
            for i in 0..csr.nrows() {
                let mut seen: Vec<u32> = csr.row(i).0.iter().map(|&c| colors[c as usize]).collect();
                seen.sort_unstable();
                let n = seen.len();
                seen.dedup();
                assert_eq!(
                    seen.len(),
                    n,
                    "{sizes:?} {boundary:?}: row {i} has two columns of one color"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn views_check_their_shape() -> Result<()> {
        let da = DaBuilder::new_2d(&Comm::serial(), 3, 3).dof(2).build()?;
        let local = da.local_vec::<f64>();
        assert_eq!(
            da.ghosted_view::<f64, 3>(&local).unwrap_err().kind(),
            ErrorKind::Incompatible
        );
        let mut x = da.global_vector::<f64>();
        let mut v = da.owned_view_mut::<f64, 2>(&mut x)?;
        v[(2, 1)] = [1.0, 2.0];
        assert_eq!(x.as_slice()[(3 + 2) * 2 + 1], 2.0);
        let g = da.ghosted_view::<f64, 2>(&local)?;
        let wrong_dim = std::panic::catch_unwind(|| g[1]);
        assert!(wrong_dim.is_err());
        Ok(())
    }
}
