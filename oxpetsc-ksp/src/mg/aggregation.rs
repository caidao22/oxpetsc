//! Smoothed aggregation: interpolations built from the matrix (`-pc_type sa`).
//!
//! Each level groups the rows of a node (consecutive rows with the same columns, such as the
//! components of a grid point), measures the strength of the coupling between nodes, and
//! aggregates nodes around roots chosen by a distance-2 maximal independent set (distance 4 on
//! the problem's finest level of wide stencils, not below a multigrid hierarchy). Root
//! priorities are a hash of the global node number, so the aggregates do not depend on the
//! number of processes. The tentative interpolation fits the near-null space on each
//! aggregate; one Jacobi step smooths it. Nothing needs tuning: the strength threshold falls
//! when aggregates come out too small, and coarse levels move to fewer processes when they get
//! small.

#[cfg(feature = "cuda")]
#[path = "aggregation_cuda.rs"]
mod cuda;

use super::chebyshev;
use crate::NullSpace;
use oxpetsc_core::{Comm, GlobalIndex, RealScalar, ReduceOp, Result, Scalar, log_event};
use oxpetsc_mat::{CsrMat, NodeBlocks, Product};
use oxpetsc_vec::{Layout, NormType, Sf, Vector};
use std::sync::Arc;

/// Levels with at most this many rows are solved directly.
pub(crate) const COARSE_ROWS: GlobalIndex = 1000;
/// Coarse levels keep at least this many rows on each process that has rows.
const ROWS_PER_PROCESS: GlobalIndex = 1000;
/// The strength threshold on the finest level, halved on each coarser one (Vanek, Mandel, and
/// Brezina).
const THETA: f64 = 0.08;
/// Aggregates averaging fewer nodes than this make the threshold fall.
const MIN_NODES_PER_AGGREGATE: f64 = 2.0;
/// Finest levels whose nodes average more neighbors than this (3-D, higher order) aggregate at
/// distance 4 instead of 2, as GAMG's aggressive coarsening: fewer, larger aggregates and a
/// sparser coarse operator, for somewhat more iterations.
const WIDE_STENCIL: f64 = 8.0;
/// Strengths this close, relatively, are equal when nodes choose an aggregate.
const TIE: f64 = 1e-8;
/// GMRES iterations that estimate the largest eigenvalue for smoothing the interpolation.
const ESTIMATE_STEPS: usize = 10;

/// Overrides of smoothed aggregation's automatic choices; `None` keeps the automatic one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Tuning {
    /// The strength threshold on the finest level (default 0.08, halved on each coarser one);
    /// it still falls when aggregates come out too small.
    pub threshold: Option<f64>,
    /// The aggregation distance on the finest level of a hierarchy, 2 or 4 (default: 4 when
    /// the nodes average more than 8 neighbors, else 2).
    pub distance: Option<u32>,
}

impl Tuning {
    /// The threshold of `level` and the floor below which it drops to zero.
    pub(super) fn theta(self, level: usize) -> (f64, f64) {
        let base = self.threshold.unwrap_or(THETA);
        (base * 0.5_f64.powi(level as i32), base * 1e-3)
    }

    /// Half the aggregation distance: 2 for distance 4. `wide_stencil` says whether the nodes
    /// average more than `WIDE_STENCIL` neighbors; it is asked only when it decides.
    pub(super) fn radius(
        self,
        finest: bool,
        wide_stencil: impl FnOnce() -> Result<bool>,
    ) -> Result<usize> {
        Ok(match (finest, self.distance) {
            (false, _) | (_, Some(2)) => 1,
            (true, Some(_)) => 2,
            (true, None) => 1 + usize::from(wide_stencil()?),
        })
    }
}

/// The levels smoothed aggregation builds.
pub(crate) struct Levels<T: Scalar> {
    /// The interpolations and their transposes, coarsest first.
    pub interpolations: Vec<(CsrMat<T>, CsrMat<T>)>,
    /// The products `A P` and `P^T (A P)` that form the Galerkin operators below the finest,
    /// coarsest first.
    pub products: Vec<(Product<T>, Product<T>)>,
    /// The largest eigenvalue of the Jacobi-preconditioned operator of each level above the
    /// coarsest, coarsest first, as estimated for smoothing.
    pub emax: Vec<f64>,
    /// The null space on the coarsest level, moved down by the interpolations.
    pub null: Vec<Vector<T>>,
}

/// A level's nodes and near-null space.
struct Nodes<T> {
    // Node n holds the owned rows ptr[n]..ptr[n + 1].
    ptr: Vec<usize>,
    // The near-null space, `k` values per owned row.
    b: Vec<T>,
}

/// Builds the levels for `a`, at most `max_levels` with the finest. The near-null space is
/// the null space's basis followed by the near-null vectors, or the constants without them.
/// `below` says `a` is the coarsest level of a hierarchy, which aggregates at distance 2 even
/// with a wide stencil. Collective.
#[track_caller]
pub(crate) fn build<T: Scalar>(
    a: &CsrMat<T>,
    null: Option<&NullSpace<T>>,
    near: Option<&NullSpace<T>>,
    max_levels: usize,
    blocks: bool,
    below: bool,
    tune: Tuning,
) -> Result<Levels<T>> {
    let _e = log_event!("PCSetUp_SA");
    let (basis, m) = basis(a.rows(), null, near)?;
    let k = basis.len();
    let n = a.rows().local_size();
    let mut b = vec![T::zero(); n * k];
    for (j, v) in basis.iter().enumerate() {
        for (i, &x) in v.host_view().iter().enumerate() {
            b[i * k + j] = x;
        }
    }
    let mut nodes = Nodes { ptr: a.nodes(), b };
    let (mut ps, mut products, mut emax) = (Vec::new(), Vec::new(), Vec::new());
    loop {
        let al = products
            .last()
            .map_or(a, |(_, rap): &(Product<T>, Product<T>)| &**rap.matrix());
        let nfine = al.rows().global_size();
        let wide = !below && ps.is_empty();
        if ps.len() + 1 >= max_levels || nfine <= COARSE_ROWS {
            break;
        }
        #[cfg(feature = "cuda")]
        let level = if cuda::applies(al, k) {
            cuda::coarsen(al, &nodes, k, ps.len(), wide, blocks, tune)?
        } else {
            coarsen(al, &nodes, k, ps.len(), wide, blocks, tune)?
        };
        #[cfg(not(feature = "cuda"))]
        let level = coarsen(al, &nodes, k, ps.len(), wide, blocks, tune)?;
        let Some((p, coarse, e)) = level else {
            break;
        };
        let nc = p.cols().global_size();
        // Stop when coarsening stalls.
        if nc == 0 || 10 * nc > 9 * nfine {
            break;
        }
        let _e = log_event!("SAGalerkin");
        let r = p.transpose()?;
        let ap = Product::new(al, &p)?;
        let rap = Product::new(&r, ap.matrix())?;
        ps.push((p, r));
        products.push((ap, rap));
        emax.push(e);
        nodes = coarse;
    }
    let layout = products
        .last()
        .map_or(a, |(_, rap)| &**rap.matrix())
        .rows()
        .clone();
    let null = (0..m)
        .map(|j| {
            let values = nodes.b.iter().skip(j).step_by(k.max(1)).copied().collect();
            Vector::from_vec(&layout, values)
        })
        .collect::<Result<_>>()?;
    ps.reverse();
    products.reverse();
    emax.reverse();
    Ok(Levels {
        interpolations: ps,
        products,
        emax,
        null,
    })
}

/// The near-null basis: the null space's vectors, then the near-null vectors (the constants
/// without them) orthogonalized against them, dropping dependent ones. Returns the basis and
/// how many vectors come from the null space. Collective.
fn basis<T: Scalar>(
    layout: &Arc<Layout>,
    null: Option<&NullSpace<T>>,
    near: Option<&NullSpace<T>>,
) -> Result<(Vec<Vector<T>>, usize)> {
    let ones = || {
        let mut v = Vector::new(layout);
        v.set(T::one());
        v
    };
    let members = |ns: &NullSpace<T>| {
        let mut out = Vec::new();
        if ns.has_constant() {
            out.push(ones());
        }
        out.extend(ns.vectors().iter().cloned());
        out
    };
    let from_null = null.map(members).unwrap_or_default();
    let mut candidates = from_null.clone();
    // Without a near-null space the constants join, dropped if the null space spans them.
    match near {
        Some(ns) => candidates.extend(members(ns)),
        None => candidates.push(ones()),
    }
    let mut basis: Vec<Vector<T>> = Vec::new();
    let mut m = 0;
    for (i, mut v) in candidates.into_iter().enumerate() {
        let before = v.norm(NormType::Two)?.to_f64();
        for _ in 0..2 {
            if !basis.is_empty() {
                let refs: Vec<&Vector<T>> = basis.iter().collect();
                let mut alphas = v.mdot(&refs)?;
                alphas.iter_mut().for_each(|a| *a = -*a);
                v.maxpy(&alphas, &refs)?;
            }
        }
        let after = v.norm(NormType::Two)?.to_f64();
        if after > 1e-8 * before && after > 0.0 {
            v.scale(T::from_f64(1.0 / after));
            basis.push(v);
            if i < from_null.len() {
                m += 1;
            }
        }
    }
    Ok((basis, m))
}

/// A bijective hash of a global node number: the priority of the node as a root.
fn priority(g: GlobalIndex) -> u64 {
    let mut z = (g as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The strength graph of the nodes: for each owned node, its neighbors' global numbers in
/// increasing order with the symmetrized strength `|A_IJ| / sqrt(|A_II| |A_JJ|)` (Frobenius
/// norms of the node blocks).
struct Graph {
    ptr: Vec<usize>,
    nbr: Vec<GlobalIndex>,
    strength: Vec<f64>,
}

/// Coarsens one level: returns the smoothed interpolation, the coarse nodes and near-null
/// space, and the eigenvalue estimate; `None` if no node has a neighbor. A wide stencil
/// aggregates at distance 4 if `wide`. Collective.
#[allow(clippy::type_complexity)]
fn coarsen<T: Scalar>(
    a: &CsrMat<T>,
    nodes: &Nodes<T>,
    k: usize,
    level: usize,
    wide: bool,
    blocks: bool,
    tune: Tuning,
) -> Result<Option<(CsrMat<T>, Nodes<T>, f64)>> {
    let comm = a.comm();
    let nl = nodes.ptr.len().saturating_sub(1);
    let node_layout = Layout::from_local(comm, nl)?;
    let graph = {
        let _e = log_event!("SAGraph");
        graph(a, &nodes.ptr, &node_layout)?
    };
    // Lower the threshold while aggregates come out too small or not at all.
    let (mut theta, floor) = tune.theta(level);
    // Wide stencils aggregate the finest level at distance 4, which keeps its coarse operator
    // from filling in.
    let radius = tune.radius(wide, || {
        let edges = comm.all_reduce(graph.nbr.len() as u64, ReduceOp::Sum)?;
        let total = comm.all_reduce(nl as u64, ReduceOp::Sum)?;
        Ok(edges as f64 > WIDE_STENCIL * total as f64)
    })?;
    let agg = loop {
        let _e = log_event!("SAAggregate");
        let (agg, roots, members) = aggregate(&graph, &node_layout, theta, radius)?;
        if roots == 0 && theta == 0.0 {
            return Ok(None);
        }
        if roots > 0 && (theta == 0.0 || members as f64 >= MIN_NODES_PER_AGGREGATE * roots as f64) {
            break join_weak(&graph, &node_layout, agg)?;
        }
        theta = if theta > floor { theta / 4.0 } else { 0.0 };
    };
    let (p0, coarse) = {
        let _e = log_event!("SATentative");
        tentative(a, nodes, k, &node_layout, &agg)?
    };
    // The smoothers' Jacobi, so that its eigenvalue estimate serves them too.
    let jacobi = chebyshev::jacobi(a, blocks)?;
    let emax = {
        let _e = log_event!("SAEstimate");
        chebyshev::estimate(a, &jacobi, ESTIMATE_STEPS, None)?
    };
    let p = {
        let _e = log_event!("SASmooth");
        let node_blocks = match &jacobi {
            chebyshev::LevelJacobi::Blocks(b) => Some(b),
            chebyshev::LevelJacobi::Point(_) | chebyshev::LevelJacobi::Diagonal(_) => None,
        };
        smooth(a, &p0, 4.0 / (3.0 * emax), node_blocks)?
    };
    let (p, coarse) = reduce_processes(p, coarse, k)?;
    Ok(Some((p, coarse, emax)))
}

/// The symmetrized strength graph of the nodes. Collective.
fn graph<T: Scalar>(a: &CsrMat<T>, ptr: &[usize], node_layout: &Arc<Layout>) -> Result<Graph> {
    let comm = a.comm();
    let nl = ptr.len().saturating_sub(1);
    let start = node_layout.start();
    let (d, o) = (a.diag_block(), a.offd_block());
    // Each owned row's node, and each ghost column's node by its owner.
    let mut row_node = vec![0_usize; d.nrows()];
    for n in 0..nl {
        row_node[ptr[n]..ptr[n + 1]].fill(n);
    }
    let owned: Vec<GlobalIndex> = row_node.iter().map(|&n| start + n as GlobalIndex).collect();
    let mut ghost_node = vec![0 as GlobalIndex; a.garray().len()];
    Sf::from_global_indices(a.cols(), a.garray())?.bcast(&owned, &mut ghost_node)?;
    let mut ghosts: Vec<GlobalIndex> = ghost_node.clone();
    ghosts.sort_unstable();
    ghosts.dedup();
    let ghost_index: Vec<usize> = ghost_node
        .iter()
        .map(|g| nl + ghosts.binary_search(g).expect("collected above"))
        .collect();
    // Squared Frobenius norms of the diagonal node blocks, owned then ghost.
    let mut diag = vec![0.0_f64; nl + ghosts.len()];
    for i in 0..d.nrows() {
        let n = row_node[i];
        let (cols, vals) = d.row(i);
        for (&c, &v) in cols.iter().zip(vals) {
            if row_node[c as usize] == n {
                diag[n] += v.abs().to_f64().powi(2);
            }
        }
    }
    let sf = Sf::from_global_indices(node_layout, &ghosts)?;
    let (own, ghost) = diag.split_at_mut(nl);
    sf.bcast(own, ghost)?;
    let diag: Vec<f64> = diag.iter().map(|x| x.sqrt()).collect();
    // Each node's coupling to the others, accumulated sparsely, by neighbor in global order.
    let gid_of = |t: usize| {
        if t < nl {
            start + t as GlobalIndex
        } else {
            ghosts[t - nl]
        }
    };
    let mut acc = vec![0.0_f64; nl + ghosts.len()];
    let mut seen = vec![usize::MAX; nl + ghosts.len()];
    let mut touched = Vec::new();
    let mut own_ptr = Vec::with_capacity(nl + 1);
    own_ptr.push(0);
    let (mut own_nbr, mut own_s) = (Vec::new(), Vec::new());
    let mut reverse_count = vec![0_usize; nl + 1];
    let mut remote: Vec<(usize, [u64; 3])> = Vec::new();
    for n in 0..nl {
        touched.clear();
        for i in ptr[n]..ptr[n + 1] {
            let (cols, vals) = d.row(i);
            let targets = cols.iter().map(|&c| row_node[c as usize]);
            let (ocols, ovals) = o.row(i);
            let otargets = ocols.iter().map(|&c| ghost_index[c as usize]);
            for (t, &v) in targets.chain(otargets).zip(vals.iter().chain(ovals)) {
                if t == n {
                    continue;
                }
                if seen[t] != n {
                    seen[t] = n;
                    acc[t] = 0.0;
                    touched.push(t);
                }
                acc[t] += v.abs().to_f64().powi(2);
            }
        }
        touched.sort_unstable_by_key(|&t| gid_of(t));
        let gid = start + n as GlobalIndex;
        for &t in &touched {
            let scale = diag[n] * diag[t];
            if scale <= 0.0 || acc[t] <= 0.0 {
                continue;
            }
            let s = acc[t].sqrt() / scale.sqrt();
            own_nbr.push(t);
            own_s.push(s);
            if t < nl {
                reverse_count[t + 1] += 1;
            } else {
                let tg = ghosts[t - nl];
                let owner = node_layout.owner(tg).expect("ghosts have owners");
                remote.push((owner, [tg as u64, gid as u64, s.to_bits()]));
            }
        }
        own_ptr.push(own_nbr.len());
    }
    // The couplings seen from the other side: owned ones by a counting sort, which keeps the
    // sources in order, and those from other processes sorted.
    for t in 0..nl {
        reverse_count[t + 1] += reverse_count[t];
    }
    let mut fill = reverse_count.clone();
    let mut reverse = vec![(0 as GlobalIndex, 0.0_f64); reverse_count[nl]];
    for n in 0..nl {
        for e in own_ptr[n]..own_ptr[n + 1] {
            let t = own_nbr[e];
            if t < nl {
                reverse[fill[t]] = (start + n as GlobalIndex, own_s[e]);
                fill[t] += 1;
            }
        }
    }
    let mut far: Vec<(usize, GlobalIndex, f64)> = send_to_owners(comm, remote)?
        .into_iter()
        .map(|[t, from, s]| {
            (
                (t as GlobalIndex - start) as usize,
                from as GlobalIndex,
                f64::from_bits(s),
            )
        })
        .collect();
    far.sort_unstable_by_key(|e| (e.0, e.1));
    // Merge the three lists of each node, keeping the larger strength of a pair.
    let mut graph = Graph {
        ptr: Vec::with_capacity(nl + 1),
        nbr: Vec::with_capacity(own_nbr.len() + reverse.len()),
        strength: Vec::with_capacity(own_nbr.len() + reverse.len()),
    };
    graph.ptr.push(0);
    let mut f = 0;
    for n in 0..nl {
        let own = own_ptr[n]..own_ptr[n + 1];
        let mut a = own_nbr[own.clone()]
            .iter()
            .map(|&t| gid_of(t))
            .zip(own_s[own].iter().copied())
            .peekable();
        let mut b = reverse[reverse_count[n]..reverse_count[n + 1]]
            .iter()
            .copied()
            .peekable();
        let f0 = f;
        while f < far.len() && far[f].0 == n {
            f += 1;
        }
        let mut c = far[f0..f].iter().map(|e| (e.1, e.2)).peekable();
        let first = graph.nbr.len();
        loop {
            let next = [a.peek(), b.peek(), c.peek()]
                .into_iter()
                .flatten()
                .map(|e| e.0)
                .min();
            let Some(g) = next else { break };
            let mut best = 0.0_f64;
            while a.peek().is_some_and(|e| e.0 == g) {
                best = best.max(a.next().expect("peeked").1);
            }
            while b.peek().is_some_and(|e| e.0 == g) {
                best = best.max(b.next().expect("peeked").1);
            }
            while c.peek().is_some_and(|e| e.0 == g) {
                best = best.max(c.next().expect("peeked").1);
            }
            debug_assert!(graph.nbr.len() == first || graph.nbr[graph.nbr.len() - 1] < g);
            graph.nbr.push(g);
            graph.strength.push(best);
        }
        graph.ptr.push(graph.nbr.len());
    }
    Ok(graph)
}

/// Sends each item to the process given with it; returns the items this process receives, by
/// sending process in rank order. Collective.
fn send_to_owners(comm: &Comm, items: Vec<(usize, [u64; 3])>) -> Result<Vec<[u64; 3]>> {
    let size = comm.size();
    let mut by_rank: Vec<Vec<u64>> = vec![Vec::new(); size];
    for (r, item) in items {
        by_rank[r].extend_from_slice(&item);
    }
    let counts: Vec<u64> = by_rank.iter().map(|v| v.len() as u64).collect();
    let incoming = comm.all_to_all(&counts)?;
    let sends = by_rank
        .into_iter()
        .enumerate()
        .filter(|(_, v)| !v.is_empty())
        .collect();
    let recvs: Vec<(usize, usize)> = (0..size)
        .filter(|&r| incoming[r] > 0)
        .map(|r| (r, incoming[r] as usize))
        .collect();
    let parts = comm.exchange(sends, &recvs)?.wait()?;
    Ok(parts
        .into_iter()
        .flat_map(|p| {
            p.chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect::<Vec<_>>()
        })
        .collect())
}

const UNDECIDED: u32 = 0;
const ROOT: u32 = 1;
const REMOVED: u32 = 2;
const ISOLATED: u32 = 3;

/// Aggregates the nodes over the couplings of strength at least `theta`: roots form a
/// distance-`2 radius` maximal independent set by priority, each root takes its neighbors, and
/// the remaining nodes join the neighboring aggregate they couple to most strongly, in
/// `2 radius - 1` rounds; those still left start their own. Nodes without strong couplings stay
/// out. Returns each owned node's aggregate (its root's global number, or -1), the number of
/// aggregates, and the number of aggregated nodes. Collective.
fn aggregate(
    graph: &Graph,
    node_layout: &Arc<Layout>,
    theta: f64,
    radius: usize,
) -> Result<(Vec<GlobalIndex>, GlobalIndex, GlobalIndex)> {
    let comm = node_layout.comm();
    let nl = graph.ptr.len() - 1;
    let start = node_layout.start();
    // The strong couplings, numbered owned then ghost.
    let mut ghosts: Vec<GlobalIndex> = Vec::new();
    for (&g, &s) in graph.nbr.iter().zip(&graph.strength) {
        if s >= theta && !node_layout.owns(g) {
            ghosts.push(g);
        }
    }
    ghosts.sort_unstable();
    ghosts.dedup();
    let index = |g: GlobalIndex| {
        if node_layout.owns(g) {
            (g - start) as usize
        } else {
            nl + ghosts.binary_search(&g).expect("collected above")
        }
    };
    let mut ptr = vec![0];
    let (mut adj, mut weight) = (Vec::new(), Vec::new());
    for n in 0..nl {
        for e in graph.ptr[n]..graph.ptr[n + 1] {
            if graph.strength[e] >= theta {
                adj.push(index(graph.nbr[e]));
                weight.push(graph.strength[e]);
            }
        }
        ptr.push(adj.len());
    }
    let gid = |i: usize| {
        if i < nl {
            start + i as GlobalIndex
        } else {
            ghosts[i - nl]
        }
    };
    let pri: Vec<u64> = (0..nl + ghosts.len()).map(|i| priority(gid(i))).collect();
    let sf = Sf::from_global_indices(node_layout, &ghosts)?;
    let exchange = |v: &mut Vec<u64>| -> Result<()> {
        let (own, ghost) = v.split_at_mut(nl);
        sf.bcast(own, ghost)
    };
    let mut state: Vec<u64> = (0..nl + ghosts.len())
        .map(|i| {
            if i < nl && ptr[i] == ptr[i + 1] {
                ISOLATED as u64
            } else {
                UNDECIDED as u64
            }
        })
        .collect();
    exchange(&mut state)?;
    // The largest value within distance 1 of each node, `times` times over.
    let top = |i: usize, v: &[u64]| {
        adj[ptr[i]..ptr[i + 1]]
            .iter()
            .fold(v[i], |m, &j| m.max(v[j]))
    };
    let spread = |v: &mut Vec<u64>, times: usize| -> Result<()> {
        for _ in 0..times {
            let old = v.clone();
            for (i, x) in v[..nl].iter_mut().enumerate() {
                *x = top(i, &old);
            }
            exchange(v)?;
        }
        Ok(())
    };
    let undecided = UNDECIDED as u64;
    loop {
        let left = state[..nl].iter().filter(|&&s| s == undecided).count() as u64;
        if comm.all_reduce(left, ReduceOp::Sum)? == 0 {
            break;
        }
        // Roots: the largest undecided priority within distance 2 radius.
        let mut m: Vec<u64> = (0..state.len())
            .map(|j| if state[j] == undecided { pri[j] } else { 0 })
            .collect();
        spread(&mut m, 2 * radius)?;
        for i in 0..nl {
            if state[i] == undecided && m[i] == pri[i] {
                state[i] = ROOT as u64;
            }
        }
        exchange(&mut state)?;
        // Nodes within that distance of a root cannot be roots.
        let mut near: Vec<u64> = state.iter().map(|&s| u64::from(s == ROOT as u64)).collect();
        spread(&mut near, 2 * radius)?;
        for (s, &n) in state[..nl].iter_mut().zip(&near) {
            if *s == undecided && n == 1 {
                *s = REMOVED as u64;
            }
        }
        exchange(&mut state)?;
    }
    // Roots take their neighbors, which no other root neighbors.
    let unassigned = u64::MAX;
    let mut agg = vec![unassigned; nl + ghosts.len()];
    for i in 0..nl {
        if state[i] == ROOT as u64 {
            agg[i] = gid(i) as u64;
        } else if state[i] == REMOVED as u64 {
            if let Some(&r) = adj[ptr[i]..ptr[i + 1]]
                .iter()
                .find(|&&j| state[j] == ROOT as u64)
            {
                agg[i] = gid(r) as u64;
            }
        }
    }
    exchange(&mut agg)?;
    // The others join the aggregate of their strongest assigned neighbor, ties to the lower
    // root, round by round.
    for _ in 0..2 * radius - 1 {
        let old = agg.clone();
        for i in 0..nl {
            if state[i] == ISOLATED as u64 || old[i] != unassigned {
                continue;
            }
            let mut best: Option<(f64, u64)> = None;
            for e in ptr[i]..ptr[i + 1] {
                let a = old[adj[e]];
                if a == unassigned {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((s, b)) => {
                        let w = weight[e];
                        // Strengths within roundoff tie, so that sums in another order agree.
                        let tie = (w - s).abs() <= TIE * w.max(s);
                        (w > s && !tie) || (tie && a < b)
                    }
                };
                if better {
                    best = Some((weight[e], a));
                }
            }
            if let Some((_, a)) = best {
                agg[i] = a;
            }
        }
        exchange(&mut agg)?;
    }
    // Those still left start their own.
    let out: Vec<GlobalIndex> = (0..nl)
        .map(|i| match (state[i] == ISOLATED as u64, agg[i]) {
            (true, _) => -1,
            (false, a) if a == unassigned => gid(i),
            (false, a) => a as GlobalIndex,
        })
        .collect();
    let roots = (0..nl).filter(|&i| out[i] == gid(i)).count() as GlobalIndex;
    let members = out.iter().filter(|&&a| a >= 0).count() as GlobalIndex;
    Ok((
        out,
        comm.all_reduce(roots, ReduceOp::Sum)?,
        comm.all_reduce(members, ReduceOp::Sum)?,
    ))
}

/// Nodes left out for coupling only weakly join the aggregate of the neighbor they couple to
/// most strongly (ties to the lower root), so that the interpolation reproduces the near-null
/// space wherever the matrix couples. Collective.
fn join_weak(
    graph: &Graph,
    node_layout: &Arc<Layout>,
    agg: Vec<GlobalIndex>,
) -> Result<Vec<GlobalIndex>> {
    let comm = node_layout.comm();
    let start = node_layout.start();
    let nl = agg.len();
    let weak = (0..nl)
        .filter(|&i| agg[i] < 0 && graph.ptr[i] < graph.ptr[i + 1])
        .count() as u64;
    if comm.all_reduce(weak, ReduceOp::Sum)? == 0 {
        return Ok(agg);
    }
    let mut ghosts: Vec<GlobalIndex> = graph
        .nbr
        .iter()
        .copied()
        .filter(|&g| !node_layout.owns(g))
        .collect();
    ghosts.sort_unstable();
    ghosts.dedup();
    let mut ghost_agg = vec![-1 as GlobalIndex; ghosts.len()];
    Sf::from_global_indices(node_layout, &ghosts)?.bcast(&agg, &mut ghost_agg)?;
    let of = |g: GlobalIndex| {
        if node_layout.owns(g) {
            agg[(g - start) as usize]
        } else {
            ghost_agg[ghosts.binary_search(&g).expect("collected above")]
        }
    };
    let mut out = agg.clone();
    for (i, o) in out.iter_mut().enumerate().filter(|(i, _)| agg[*i] < 0) {
        let mut best: Option<(f64, GlobalIndex)> = None;
        for e in graph.ptr[i]..graph.ptr[i + 1] {
            let (a, w) = (of(graph.nbr[e]), graph.strength[e]);
            if a < 0 {
                continue;
            }
            let better = best.is_none_or(|(s, b)| {
                let tie = (w - s).abs() <= TIE * w.max(s);
                (w > s && !tie) || (tie && a < b)
            });
            if better {
                best = Some((w, a));
            }
        }
        if let Some((_, a)) = best {
            *o = a;
        }
    }
    Ok(out)
}

/// The tentative interpolation, which reproduces the near-null space on each aggregate, and the
/// coarse nodes (one per aggregate) with their near-null space. Each aggregate's block of the
/// near-null space is orthonormalized through its Gram matrix, twice for accuracy, dropping
/// directions it does not span. Collective.
fn tentative<T: Scalar>(
    a: &CsrMat<T>,
    nodes: &Nodes<T>,
    k: usize,
    node_layout: &Arc<Layout>,
    agg: &[GlobalIndex],
) -> Result<(CsrMat<T>, Nodes<T>)> {
    let comm = a.comm();
    let nl = agg.len();
    let start = node_layout.start();
    let kk = k * k;
    let leaves: Vec<usize> = (0..nl).filter(|&n| agg[n] >= 0).collect();
    let leaf_aggs: Vec<GlobalIndex> = leaves.iter().map(|&n| agg[n]).collect();
    let sf = Sf::from_global_indices(node_layout, &leaf_aggs)?;
    let is_root = |n: usize| agg[n] == start + n as GlobalIndex;
    // Adds to `g` the Gram matrix of a node's rows of `b` times `m`; `q` is scratch.
    let gram = |n: usize, m: &[f64], g: &mut [f64], q: &mut [f64]| {
        for row in nodes.ptr[n]..nodes.ptr[n + 1] {
            let b = &nodes.b[row * k..(row + 1) * k];
            for (j, qj) in q.iter_mut().enumerate() {
                *qj = (0..k).map(|i| b[i].re().to_f64() * m[i * k + j]).sum();
            }
            for i in 0..k {
                for j in 0..k {
                    g[i * k + j] += q[i] * q[j];
                }
            }
        }
    };
    let identity: Vec<f64> = (0..kk)
        .map(|e| {
            if e / k.max(1) == e % k.max(1) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let mut leaf_m: Vec<f64> = identity.repeat(leaves.len());
    let mut root_m = vec![0.0_f64; nl * kk];
    let mut root_r = identity.repeat(nl);
    let mut rank = vec![0_usize; nl];
    let mut contributions = vec![0.0_f64; leaves.len() * kk];
    let mut q = vec![0.0_f64; k];
    for _ in 0..2 {
        contributions.fill(0.0);
        for (l, &n) in leaves.iter().enumerate() {
            let range = l * kk..(l + 1) * kk;
            gram(n, &leaf_m[range.clone()], &mut contributions[range], &mut q);
        }
        let mut sums = vec![0.0_f64; nl * kk];
        sf.reduce_blocks(&contributions, &mut sums, kk, |r, v| *r += v)?;
        for n in (0..nl).filter(|&n| is_root(n)) {
            let (m2, r2, r) = orthonormalize(&sums[n * kk..(n + 1) * kk], k);
            let previous = &root_m[n * kk..(n + 1) * kk];
            let m1 = if previous.iter().all(|&x| x == 0.0) {
                identity.as_slice()
            } else {
                previous
            };
            let m = matmul(m1, &m2, k);
            root_m[n * kk..(n + 1) * kk].copy_from_slice(&m);
            let r1 = root_r[n * kk..(n + 1) * kk].to_vec();
            root_r[n * kk..(n + 1) * kk].copy_from_slice(&matmul(&r2, &r1, k));
            rank[n] = r;
        }
        sf.bcast_blocks(&root_m, &mut leaf_m, kk)?;
    }
    // Coarse rows: each owned aggregate's rank, in node order.
    let ncoarse: usize = (0..nl).filter(|&n| is_root(n)).map(|n| rank[n]).sum();
    let coarse_layout = Layout::from_local(comm, ncoarse)?;
    let mut place = vec![0 as GlobalIndex; nl * 2];
    let mut next = coarse_layout.start();
    let mut coarse = Nodes {
        ptr: vec![0],
        b: Vec::with_capacity(ncoarse * k),
    };
    for n in (0..nl).filter(|&n| is_root(n)) {
        place[2 * n] = next;
        place[2 * n + 1] = rank[n] as GlobalIndex;
        next += rank[n] as GlobalIndex;
        let r = &root_r[n * kk..(n + 1) * kk];
        coarse
            .b
            .extend(r[..rank[n] * k].iter().map(|&x| T::from_f64(x)));
        // An aggregate on which the near-null space vanishes gives no coarse node.
        if rank[n] > 0 {
            coarse
                .ptr
                .push(coarse.ptr.last().expect("starts at 0") + rank[n]);
        }
    }
    let mut leaf_place = vec![0 as GlobalIndex; leaves.len() * 2];
    sf.bcast_blocks(&place, &mut leaf_place, 2)?;
    let mut leaf_of = vec![usize::MAX; nl];
    for (l, &n) in leaves.iter().enumerate() {
        leaf_of[n] = l;
    }
    let nrows = a.rows().local_size();
    let mut rowptr = Vec::with_capacity(nrows + 1);
    rowptr.push(0);
    let (mut cols, mut vals) = (Vec::new(), Vec::new());
    for (n, &l) in leaf_of.iter().enumerate() {
        for row in nodes.ptr[n]..nodes.ptr[n + 1] {
            if l != usize::MAX {
                let (first, r) = (leaf_place[2 * l], leaf_place[2 * l + 1] as usize);
                let m = &leaf_m[l * kk..(l + 1) * kk];
                let b = &nodes.b[row * k..(row + 1) * k];
                for j in 0..r {
                    let v: f64 = (0..k).map(|i| b[i].re().to_f64() * m[i * k + j]).sum();
                    cols.push(first + j as GlobalIndex);
                    vals.push(T::from_f64(v));
                }
            }
            rowptr.push(cols.len());
        }
    }
    let p0 = CsrMat::from_rows(a.rows(), &coarse_layout, rowptr, cols, vals)?;
    Ok((p0, coarse))
}

/// `a b` for `k` by `k` row-major matrices.
fn matmul(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let mut c = vec![0.0; k * k];
    for i in 0..k {
        for l in 0..k {
            let x = a[i * k + l];
            if x != 0.0 {
                for j in 0..k {
                    c[i * k + j] += x * b[l * k + j];
                }
            }
        }
    }
    c
}

/// For a Gram matrix `g = B^T B` (`k` by `k`), `m` and `r` with `B m` orthonormal and
/// `B m r = B` on the directions `B` spans, and their number. The columns of `m` and rows of `r`
/// past it are zero. A Cholesky factorization of the scaled Gram matrix in column order, which
/// changes continuously with `B` and keeps the null space's columns first, skips columns whose
/// remainder is below 1e-12 of their norm, squared.
fn orthonormalize(g: &[f64], k: usize) -> (Vec<f64>, Vec<f64>, usize) {
    let scale: Vec<f64> = (0..k)
        .map(|i| {
            let d = g[i * k + i];
            if d > 0.0 { d.sqrt() } else { 0.0 }
        })
        .collect();
    let s = |i: usize, j: usize| g[i * k + j] / (scale[i] * scale[j]);
    // Rows of the upper triangular factor (row l pivots on column pivot[l]).
    let mut u = vec![0.0; k * k];
    let mut pivot: Vec<usize> = Vec::new();
    for j in (0..k).filter(|&j| scale[j] > 0.0) {
        for (l, &c) in pivot.iter().enumerate() {
            let dot: f64 = (0..l).map(|q| u[q * k + c] * u[q * k + j]).sum();
            u[l * k + j] = (s(c, j) - dot) / u[l * k + c];
        }
        let rank = pivot.len();
        let rest = s(j, j) - (0..rank).map(|l| u[l * k + j].powi(2)).sum::<f64>();
        if rest > 1e-12 {
            u[rank * k + j] = rest.sqrt();
            pivot.push(j);
        }
    }
    let rank = pivot.len();
    // m: the inverse of the pivot columns' triangle, by back substitution, unscaled.
    let mut m = vec![0.0; k * k];
    for c in 0..rank {
        for a in (0..=c).rev() {
            let sum: f64 = (a + 1..=c)
                .map(|b| u[a * k + pivot[b]] * m[pivot[b] * k + c] * scale[pivot[b]])
                .sum();
            let rhs = if a == c { 1.0 } else { 0.0 };
            m[pivot[a] * k + c] = (rhs - sum) / u[a * k + pivot[a]] / scale[pivot[a]];
        }
    }
    let mut r = vec![0.0; k * k];
    for l in 0..rank {
        for i in 0..k {
            r[l * k + i] = u[l * k + i] * scale[i];
        }
    }
    (m, r, rank)
}

/// `(I - omega D^-1 A) p0`, formed in place in `A p0`, whose pattern holds `p0`'s where `A`
/// has its diagonal; `D` is the diagonal, or the node blocks if given, whose rows have the same
/// pattern in `A p0` since they have in `A`. Collective.
fn smooth<T: Scalar>(
    a: &CsrMat<T>,
    p0: &CsrMat<T>,
    omega: f64,
    blocks: Option<&NodeBlocks<T>>,
) -> Result<CsrMat<T>> {
    let mut ap = a.matmul(p0)?;
    let diag = a.diagonal()?;
    let weights: Vec<T> = diag
        .host_view()
        .iter()
        .map(|&d| {
            if d == T::zero() {
                T::zero()
            } else {
                T::from_f64(-omega) / d
            }
        })
        .collect();
    let garray = ap.garray().to_vec();
    let (pd, po) = (p0.diag_block(), p0.offd_block());
    let pg = p0.garray();
    let (d, o) = ap.blocks_mut();
    let mut missing = false;
    let mut rows = Vec::new();
    for (block, p, offd) in [(d, pd, false), (o, po, true)] {
        let (rowptr, cols, vals) = block.pattern_values_mut();
        if let Some(b) = blocks {
            let ptr = b.nodes();
            for n in 0..ptr.len() - 1 {
                let (r0, r1) = (ptr[n], ptr[n + 1]);
                let (k, len) = (r1 - r0, rowptr[r0 + 1] - rowptr[r0]);
                if (r0..r1).any(|r| rowptr[r + 1] - rowptr[r] != len) {
                    missing = true;
                    continue;
                }
                let inverse = b.inverse(n);
                rows.clear();
                rows.resize(k * len, T::zero());
                for r in 0..k {
                    for q in 0..k {
                        let f = T::from_f64(-omega) * inverse[r * k + q];
                        let from = rowptr[r0 + q];
                        for e in 0..len {
                            rows[r * len + e] += f * vals[from + e];
                        }
                    }
                }
                for r in 0..k {
                    let to = rowptr[r0 + r];
                    vals[to..to + len].copy_from_slice(&rows[r * len..(r + 1) * len]);
                }
            }
        }
        for (i, &w) in weights.iter().enumerate() {
            let (lo, hi) = (rowptr[i], rowptr[i + 1]);
            if blocks.is_none() {
                vals[lo..hi].iter_mut().for_each(|v| *v *= w);
            }
            let (pc, pv) = p.row(i);
            for (&c, &v) in pc.iter().zip(pv) {
                let c = if offd {
                    match garray.binary_search(&pg[c as usize]) {
                        Ok(k) => k as oxpetsc_core::LocalIndex,
                        Err(_) => {
                            missing = true;
                            continue;
                        }
                    }
                } else {
                    c
                };
                match cols[lo..hi].binary_search(&c) {
                    Ok(at) => vals[lo + at] += v,
                    Err(_) => missing = true,
                }
            }
        }
    }
    a.comm().all_ok(if missing {
        Err(oxpetsc_core::Error::new(
            oxpetsc_core::ErrorKind::ArgWrong,
            "smoothed aggregation needs the diagonal in the matrix's pattern, and node rows with \
             the same pattern",
        ))
    } else {
        Ok(())
    })?;
    Ok(ap)
}

/// Moves a coarse level to fewer processes when it has fewer than [`ROWS_PER_PROCESS`] rows
/// per process that has rows: the global order stays, whole nodes go to every `size / active`th
/// process, and the interpolation's columns follow. Collective.
fn reduce_processes<T: Scalar>(
    p: CsrMat<T>,
    coarse: Nodes<T>,
    k: usize,
) -> Result<(CsrMat<T>, Nodes<T>)> {
    let layout = p.cols().clone();
    let comm = layout.comm().clone();
    let size = comm.size();
    let n = layout.global_size();
    let holding = comm.all_reduce(u64::from(layout.local_size() > 0), ReduceOp::Sum)?;
    let active = ((n / ROWS_PER_PROCESS).max(1) as usize).min(size);
    if active as u64 >= holding {
        return Ok((p, coarse));
    }
    let nl = coarse.ptr.len().saturating_sub(1);
    let first = comm.exclusive_sum(nl as u64)?;
    let total = comm.all_reduce(nl as u64, ReduceOp::Sum)?;
    let mut counts = vec![0_u64; active];
    for i in 0..nl {
        let chunk = ((first + i as u64) as u128 * active as u128 / total.max(1) as u128) as usize;
        counts[chunk] += (coarse.ptr[i + 1] - coarse.ptr[i]) as u64;
    }
    comm.all_reduce_in_place(&mut counts, ReduceOp::Sum)?;
    let stride = size / active;
    let rank = comm.rank();
    let mine = if rank % stride == 0 && rank / stride < active {
        counts[rank / stride] as usize
    } else {
        0
    };
    let new = Layout::from_local(&comm, mine)?;
    let start = layout.start();
    let m = layout.local_size();
    let q = CsrMat::from_rows(
        &layout,
        &new,
        (0..=m).collect(),
        (0..m).map(|i| start + i as GlobalIndex).collect(),
        vec![T::one(); m],
    )?;
    let p = p.matmul(&q)?;
    // The near-null space and the node sizes (at each node's first row) move by Q^T.
    let qt = q.transpose()?;
    let mut moved = Vec::with_capacity(k + 1);
    let mut sizes = vec![T::zero(); m];
    for i in 0..nl {
        sizes[coarse.ptr[i]] = T::from_f64((coarse.ptr[i + 1] - coarse.ptr[i]) as f64);
    }
    let columns = (0..k)
        .map(|j| coarse.b.iter().skip(j).step_by(k.max(1)).copied().collect())
        .chain(std::iter::once(sizes));
    for values in columns {
        let x = Vector::from_vec(&layout, values)?;
        let mut y = Vector::new(&new);
        qt.mult(&x, &mut y)?;
        moved.push(y.into_vec());
    }
    let sizes = moved.pop().expect("pushed last");
    let mut ptr = vec![0];
    let mut i = 0;
    let mut lost = false;
    while i < mine {
        let s = sizes[i].re().to_f64() as usize;
        if s == 0 {
            lost = true;
            break;
        }
        i += s;
        ptr.push(i);
    }
    comm.all_ok(if lost {
        Err(oxpetsc_core::Error::new(
            oxpetsc_core::ErrorKind::ArgWrong,
            "a moved coarse node lost its size",
        ))
    } else {
        Ok(())
    })?;
    let mut b = vec![T::zero(); mine * k];
    for (j, col) in moved.iter().enumerate() {
        for (i, &v) in col.iter().enumerate() {
            b[i * k + j] = v;
        }
    }
    Ok((p, Nodes { ptr, b }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthonormalize_drops_dependent_directions() {
        // Columns (1, 1, 0), (1, 1, 0), (0, 0, 2) of B: rank 2.
        let g = [2.0, 2.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 4.0];
        let (m, r, rank) = orthonormalize(&g, 3);
        assert_eq!(rank, 2);
        // m^T g m = I on the kept directions, and r reproduces g = r^T r.
        let mtgm = matmul(&matmul(&transpose(&m, 3), &g, 3), &m, 3);
        let rtr = matmul(&transpose(&r, 3), &r, 3);
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j && i < 2 { 1.0 } else { 0.0 };
                assert!((mtgm[i * 3 + j] - want).abs() < 1e-12);
                assert!((rtr[i * 3 + j] - g[i * 3 + j]).abs() < 1e-12);
            }
        }
    }

    fn transpose(a: &[f64], k: usize) -> Vec<f64> {
        (0..k * k).map(|e| a[(e % k) * k + e / k]).collect()
    }

    #[test]
    fn tuning_defaults_are_automatic_and_overrides_apply() {
        let auto = Tuning::default();
        assert_eq!(auto.theta(0).0, THETA);
        assert_eq!(auto.theta(2).0, THETA / 4.0);
        assert_eq!(auto.radius(true, || Ok(true)).unwrap(), 2);
        assert_eq!(auto.radius(true, || Ok(false)).unwrap(), 1);
        assert_eq!(auto.radius(false, || Ok(true)).unwrap(), 1);
        let t = Tuning {
            threshold: Some(0.2),
            distance: Some(4),
        };
        assert_eq!(t.theta(1).0, 0.1);
        assert_eq!(t.radius(true, || panic!("not asked")).unwrap(), 2);
        assert_eq!(t.radius(false, || panic!("not asked")).unwrap(), 1);
        let two = Tuning {
            threshold: None,
            distance: Some(2),
        };
        assert_eq!(two.radius(true, || panic!("not asked")).unwrap(), 1);
    }

    #[test]
    fn priorities_are_distinct() {
        let mut p: Vec<u64> = (0..10_000).map(priority).collect();
        p.sort_unstable();
        p.dedup();
        assert_eq!(p.len(), 10_000);
    }
}
