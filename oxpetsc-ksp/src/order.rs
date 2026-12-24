//! Fill-reducing orderings of sparse matrices.

use std::sync::{Condvar, Mutex};

/// A nested dissection order of the pattern of `A + A^T`, from level structures (George's
/// method, as in SPARSEPACK's `gennd`, PETSc's `-pc_factor_mat_ordering_type nd`).
///
/// Each connected part is split by the middle level of a breadth-first search from a
/// pseudo-peripheral node. The two halves come first and the separator last, recursively.
/// Returns `order`, with `order[new] = old`.
pub(crate) fn nested_dissection(n: usize, rowptr: &[usize], cols: &[usize]) -> Vec<usize> {
    nested_dissection_with(n, rowptr, cols, 1)
}

/// As [`nested_dissection`], with parts of at least `EXTRACT` vertices ordered on `threads`
/// threads. The order does not depend on the threads.
pub(crate) fn nested_dissection_with(
    n: usize,
    rowptr: &[usize],
    cols: &[usize],
    threads: usize,
) -> Vec<usize> {
    let (ptr, adj) = symmetric_graph(n, rowptr, cols, threads);
    let deg = (0..n).map(|v| (ptr[v + 1] - ptr[v]) as u32).collect();
    let root = Graph {
        ptr,
        adj,
        deg,
        ids: (0..n).collect(),
        start: (0..n as u32).collect(),
        first: 0,
        depth: 0,
    };
    let mut done = run(root, threads.max(1));
    // A part's order replaces the range its parent left to it.
    done.sort_unstable_by_key(|d| d.0);
    let mut order = vec![0; n];
    for (_, first, part) in done {
        order[first..first + part.len()].copy_from_slice(&part);
    }
    order
}

/// Parts of at least this many vertices are ordered as tasks of their own.
const EXTRACT: usize = 4096;

/// A part to order: its graph with vertices numbered in increasing original order, their
/// degrees in the whole graph, their original numbers, their order as the parent left them,
/// and where the part starts in the order.
struct Graph {
    ptr: Vec<usize>,
    adj: Vec<u32>,
    deg: Vec<u32>,
    ids: Vec<usize>,
    start: Vec<u32>,
    first: usize,
    depth: usize,
}

/// A task's result: its depth, where it starts, and its order of original vertices.
type Done = (usize, usize, Vec<usize>);

/// Orders `root` and the parts it hands off, on `threads` threads.
fn run(root: Graph, threads: usize) -> Vec<Done> {
    if threads == 1 {
        let mut queue = vec![root];
        let mut done = Vec::new();
        while let Some(g) = queue.pop() {
            done.push(order_part(g, &mut |c| queue.push(c)));
        }
        return done;
    }
    // Tasks waiting, and tasks being ordered.
    let state = Mutex::new((vec![root], 0_usize));
    let wake = Condvar::new();
    let results = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut mine = Vec::new();
                loop {
                    let task = {
                        let mut st = state.lock().expect("no panics hold the lock");
                        loop {
                            if let Some(t) = st.0.pop() {
                                st.1 += 1;
                                break Some(t);
                            }
                            if st.1 == 0 {
                                break None;
                            }
                            st = wake.wait(st).expect("no panics hold the lock");
                        }
                    };
                    let Some(task) = task else {
                        wake.notify_all();
                        break;
                    };
                    mine.push(order_part(task, &mut |c| {
                        state.lock().expect("no panics hold the lock").0.push(c);
                        wake.notify_one();
                    }));
                    state.lock().expect("no panics hold the lock").1 -= 1;
                    wake.notify_all();
                }
                results
                    .lock()
                    .expect("no panics hold the lock")
                    .append(&mut mine);
            });
        }
    });
    results.into_inner().expect("no panics hold the lock")
}

/// Orders the part `g`, handing parts of at least `EXTRACT` vertices to `spawn`.
fn order_part(g: Graph, spawn: &mut impl FnMut(Graph)) -> Done {
    let n = g.ids.len();
    let mut nd = Dissection {
        ptr: &g.ptr,
        adj: &g.adj,
        deg: &g.deg,
        node: vec![Node::default(); n],
        next_stamp: 0,
        out: Vec::with_capacity(n),
        starts: Vec::new(),
        trial: Vec::with_capacity(n),
        trial_starts: Vec::new(),
        high: Vec::new(),
    };
    // Each part to order is a range of `order` holding its vertices.
    let mut order: Vec<usize> = g.start.iter().map(|&v| v as usize).collect();
    let mut parts = vec![(0, n)];
    let mut index = vec![u32::MAX; n];
    while let Some((first, len)) = parts.pop() {
        let part = &mut order[first..first + len];
        if len >= EXTRACT && len < n {
            spawn(extract(&g, part, g.first + first, &mut index));
        } else {
            nd.split(part, first, &mut parts);
        }
    }
    (g.depth, g.first, order.iter().map(|&v| g.ids[v]).collect())
}

/// The part of `g` with vertices `part`, which starts at `first` in the whole order. `index`
/// holds `u32::MAX` for each vertex of `g`, as it is left.
fn extract(g: &Graph, part: &[usize], first: usize, index: &mut [u32]) -> Graph {
    // The part's vertices in increasing order, by a scan when the part is a large share.
    let sorted: Vec<usize> = if part.len() * 16 >= index.len() {
        for &v in part {
            index[v] = 0;
        }
        (0..index.len()).filter(|&v| index[v] == 0).collect()
    } else {
        let mut s = part.to_vec();
        s.sort_unstable();
        s
    };
    for (i, &v) in sorted.iter().enumerate() {
        index[v] = i as u32;
    }
    let mut ptr = Vec::with_capacity(sorted.len() + 1);
    ptr.push(0);
    let mut adj = Vec::new();
    for &v in &sorted {
        adj.extend(
            g.adj[g.ptr[v]..g.ptr[v + 1]]
                .iter()
                .map(|&w| index[w as usize])
                .filter(|&w| w != u32::MAX),
        );
        ptr.push(adj.len());
    }
    let child = Graph {
        ptr,
        adj,
        deg: sorted.iter().map(|&v| g.deg[v]).collect(),
        ids: sorted.iter().map(|&v| g.ids[v]).collect(),
        start: part.iter().map(|&v| index[v]).collect(),
        first,
        depth: g.depth + 1,
    };
    for &v in &sorted {
        index[v] = u32::MAX;
    }
    child
}

/// The adjacency of `A + A^T` without the diagonal, sorted and without duplicates: each row
/// of `A` merged with that of `A^T`, rows split among `threads` threads.
pub(crate) fn symmetric_graph(
    n: usize,
    rowptr: &[usize],
    cols: &[usize],
    threads: usize,
) -> (Vec<usize>, Vec<u32>) {
    assert!(
        u32::try_from(n).is_ok(),
        "nested dissection numbers vertices in 32 bits"
    );
    let chunk = n.div_ceil(threads.max(1)).max(1);
    let chunks = n.div_ceil(chunk);
    // Rows `c * chunk..` of each chunk on a thread of its own.
    let each = |f: &(dyn Fn(std::ops::Range<usize>) -> (Vec<usize>, Vec<u32>) + Sync)| {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..chunks)
                .map(|c| scope.spawn(move || f(c * chunk..((c + 1) * chunk).min(n))))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a row loop does not panic"))
                .collect::<Vec<_>>()
        })
    };
    let row = |i: usize| &cols[rowptr[i]..rowptr[i + 1]];
    // A pattern that is symmetric, with increasing rows, is the graph but for the diagonal.
    let symmetric = each(&|rows| {
        let ok = rows.into_iter().all(|i| {
            row(i).is_sorted_by(|a, b| a < b)
                && row(i)
                    .iter()
                    .all(|&j| j == i || (j < n && row(j).binary_search(&i).is_ok()))
        });
        (vec![usize::from(ok)], Vec::new())
    })
    .iter()
    .all(|(ok, _)| ok[0] == 1);
    let pieces = if symmetric {
        each(&|rows| {
            let mut len = Vec::with_capacity(rows.len());
            let mut adj = Vec::new();
            for i in rows {
                adj.extend(row(i).iter().filter(|&&j| j != i).map(|&j| j as u32));
                len.push(adj.len());
            }
            (len, adj)
        })
    } else {
        let (tptr, tcols) = transpose(n, rowptr, cols);
        each(&|rows| {
            let mut len = Vec::with_capacity(rows.len());
            let mut adj = Vec::new();
            let mut sorted = Vec::new();
            for i in rows {
                let mut a = row(i);
                if !a.is_sorted() {
                    sorted.clear();
                    sorted.extend_from_slice(a);
                    sorted.sort_unstable();
                    a = &sorted;
                }
                // Row i of A + A^T without i, merged from two sorted rows.
                let b = &tcols[tptr[i]..tptr[i + 1]];
                let (mut p, mut q) = (0, 0);
                let mut last = u32::MAX;
                while p < a.len() || q < b.len() {
                    let v = if q == b.len() || (p < a.len() && (a[p] as u32) <= b[q]) {
                        p += 1;
                        a[p - 1] as u32
                    } else {
                        q += 1;
                        b[q - 1]
                    };
                    if v != last && v as usize != i {
                        adj.push(v);
                        last = v;
                    }
                }
                len.push(adj.len());
            }
            (len, adj)
        })
    };
    let mut ptr = Vec::with_capacity(n + 1);
    ptr.push(0);
    let mut adj = Vec::with_capacity(pieces.iter().map(|p| p.1.len()).sum());
    for (len, a) in pieces {
        let base = adj.len();
        ptr.extend(len.iter().map(|&l| base + l));
        adj.extend_from_slice(&a);
    }
    (ptr, adj)
}

/// The pattern of `A^T`, whose rows come out sorted.
fn transpose(n: usize, rowptr: &[usize], cols: &[usize]) -> (Vec<usize>, Vec<u32>) {
    let mut tptr = vec![0_usize; n + 1];
    for &j in &cols[..rowptr[n]] {
        tptr[j + 1] += 1;
    }
    for i in 0..n {
        tptr[i + 1] += tptr[i];
    }
    let mut tcols = vec![0_u32; rowptr[n]];
    let mut next = tptr[..n].to_vec();
    for i in 0..n {
        for &j in &cols[rowptr[i]..rowptr[i + 1]] {
            tcols[next[j]] = i as u32;
            next[j] += 1;
        }
    }
    (tptr, tcols)
}

/// What a dissection knows of a vertex, kept together for locality.
#[derive(Clone, Copy, Default)]
struct Node {
    // The last search that reached the vertex, or `NUMBERED` for separators. Searches stop
    // at separators, so a search from a vertex of a part stays in the part.
    stamp: u32,
    // Its level in that search.
    level: u32,
}

const NUMBERED: u32 = u32::MAX;

struct Dissection<'a> {
    ptr: &'a [usize],
    adj: &'a [u32],
    // Degrees in the whole graph, which break ties as there.
    deg: &'a [u32],
    node: Vec<Node>,
    next_stamp: u32,
    // Searches, and the vertices above the separator.
    out: Vec<usize>,
    starts: Vec<usize>,
    trial: Vec<usize>,
    trial_starts: Vec<usize>,
    high: Vec<usize>,
}

impl Dissection<'_> {
    fn neighbors(&self, v: usize) -> &[u32] {
        &self.adj[self.ptr[v]..self.ptr[v + 1]]
    }

    /// A breadth-first search from `root` inside its part, into `out`, with the start of
    /// each level and one past the end in `starts`.
    fn levels(&mut self, root: usize, out: &mut Vec<usize>, starts: &mut Vec<usize>) {
        if self.next_stamp == NUMBERED - 1 {
            // Out of stamps: forget the old searches.
            for node in &mut self.node {
                if node.stamp != NUMBERED {
                    node.stamp = 0;
                }
            }
            self.next_stamp = 0;
        }
        self.next_stamp += 1;
        let stamp = self.next_stamp;
        out.clear();
        starts.clear();
        out.push(root);
        self.node[root].stamp = stamp;
        self.node[root].level = 0;
        starts.push(0);
        let mut head = 0;
        while head < out.len() {
            let end = out.len();
            starts.push(end);
            let depth = starts.len() as u32 - 1;
            while head < end {
                let u = out[head];
                head += 1;
                for &v in &self.adj[self.ptr[u]..self.ptr[u + 1]] {
                    let v = v as usize;
                    let node = &mut self.node[v];
                    if node.stamp < stamp {
                        node.stamp = stamp;
                        node.level = depth;
                        out.push(v);
                    }
                }
            }
        }
    }

    /// Orders the vertices in `part`, which starts at `first` in the order: whole if
    /// narrow, else as its parts, which go onto `parts`, and a separator after them.
    fn split(&mut self, part: &mut [usize], first: usize, parts: &mut Vec<(usize, usize)>) {
        let (mut out, mut starts) = (
            std::mem::take(&mut self.out),
            std::mem::take(&mut self.starts),
        );
        self.levels(part[0], &mut out, &mut starts);
        if out.len() < part.len() {
            // Not connected: order each connected piece on its own.
            let stamp = self.next_stamp;
            let mut rest = std::mem::take(&mut self.high);
            rest.clear();
            rest.extend(
                part.iter()
                    .copied()
                    .filter(|&v| self.node[v].stamp != stamp),
            );
            part[..out.len()].copy_from_slice(&out);
            part[out.len()..].copy_from_slice(&rest);
            parts.push((first + out.len(), rest.len()));
            parts.push((first, out.len()));
            (self.out, self.starts, self.high) = (out, starts, rest);
            return;
        }
        // A pseudo-peripheral root (SPARSEPACK's `fnroot`): restart from a vertex of least
        // degree in the last level while the search gets deeper. A search from the last
        // level is at least as deep, so the last search is kept.
        let (mut trial, mut trial_starts) = (
            std::mem::take(&mut self.trial),
            std::mem::take(&mut self.trial_starts),
        );
        while starts.len() > 2 && starts.len() - 1 < out.len() {
            let last = &out[starts[starts.len() - 2]..];
            let far = *last
                .iter()
                .min_by_key(|&&v| (self.deg[v], v))
                .expect("a level");
            self.levels(far, &mut trial, &mut trial_starts);
            let deeper = trial_starts.len() > starts.len();
            std::mem::swap(&mut out, &mut trial);
            std::mem::swap(&mut starts, &mut trial_starts);
            if !deeper {
                break;
            }
        }
        let nlevels = starts.len() - 1;
        if nlevels < 3 {
            part.copy_from_slice(&out);
        } else {
            // The separator: the vertices of the middle level next to the level after it.
            // The levels below go first, those above next, and the separator last.
            let mid = (nlevels / 2) as u32;
            let mut high = std::mem::take(&mut self.high);
            high.clear();
            let (mut nlow, mut end) = (0, part.len());
            for &v in &out {
                let l = self.node[v].level;
                if l > mid {
                    high.push(v);
                } else if l == mid
                    && self.neighbors(v).iter().any(|&w| {
                        let node = self.node[w as usize];
                        node.stamp == self.next_stamp && node.level == mid + 1
                    })
                {
                    end -= 1;
                    part[end] = v;
                    self.node[v].stamp = NUMBERED;
                } else {
                    part[nlow] = v;
                    nlow += 1;
                }
            }
            part[nlow..end].copy_from_slice(&high);
            if !high.is_empty() {
                parts.push((first + nlow, high.len()));
            }
            if nlow > 0 {
                parts.push((first, nlow));
            }
            self.high = high;
        }
        (self.out, self.starts, self.trial, self.trial_starts) = (out, starts, trial, trial_starts);
    }
}

/// Host threads for reorderings: the cores over the processes on this node.
pub(crate) fn default_threads() -> usize {
    let local = ["MPI_LOCALNRANKS", "OMPI_COMM_WORLD_LOCAL_SIZE"]
        .iter()
        .find_map(|v| std::env::var(v).ok()?.parse::<usize>().ok())
        .unwrap_or(1);
    let cores = std::thread::available_parallelism().map_or(1, |c| c.get());
    (cores / local.max(1)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The five-point pattern on an `m` by `m` grid, in CSR.
    fn grid(m: usize) -> (Vec<usize>, Vec<usize>) {
        let (mut rowptr, mut cols) = (vec![0], Vec::new());
        for i in 0..m * m {
            let (x, y) = (i % m, i / m);
            let mut near = vec![i];
            if y > 0 {
                near.push(i - m);
            }
            if x > 0 {
                near.push(i - 1);
            }
            if x + 1 < m {
                near.push(i + 1);
            }
            if y + 1 < m {
                near.push(i + m);
            }
            near.sort();
            cols.extend(near);
            rowptr.push(cols.len());
        }
        (rowptr, cols)
    }

    #[test]
    fn nested_dissection_is_a_permutation_with_the_separator_last() {
        let m = 15;
        let (rowptr, cols) = grid(m);
        let order = nested_dissection(m * m, &rowptr, &cols);
        let mut seen = order.clone();
        seen.sort();
        assert_eq!(seen, (0..m * m).collect::<Vec<_>>());
        // The last vertices form a separator: removing at most a row's worth of them
        // disconnects the grid.
        let n = m * m;
        let pieces = |k: usize| {
            let mut gone = vec![false; n];
            for &v in &order[n - k..] {
                gone[v] = true;
            }
            let mut count = 0;
            for root in 0..n {
                if gone[root] {
                    continue;
                }
                count += 1;
                let mut stack = vec![root];
                gone[root] = true;
                while let Some(u) = stack.pop() {
                    for &v in &cols[rowptr[u]..rowptr[u + 1]] {
                        if !gone[v] {
                            gone[v] = true;
                            stack.push(v);
                        }
                    }
                }
            }
            count
        };
        assert!((1..=m).any(|k| pieces(k) > 1));
        assert_eq!(pieces(0), 1);
    }

    #[test]
    fn threads_give_the_same_order() {
        // Above EXTRACT vertices, so parts go to tasks; the pattern lacks one entry of a pair.
        let m = 230;
        let (rowptr, mut cols) = grid(m);
        cols[rowptr[5]] = 5;
        let order = nested_dissection_with(m * m, &rowptr, &cols, 1);
        assert_eq!(nested_dissection_with(m * m, &rowptr, &cols, 4), order);
        let mut seen = order.clone();
        seen.sort();
        assert_eq!(seen, (0..m * m).collect::<Vec<_>>());
    }

    #[test]
    fn disconnected_parts_are_ordered() {
        // Two separate paths of 5 vertices.
        let (mut rowptr, mut cols) = (vec![0], Vec::new());
        for i in 0..10 {
            let mut near = vec![i];
            if i % 5 > 0 {
                near.insert(0, i - 1);
            }
            if i % 5 < 4 {
                near.push(i + 1);
            }
            cols.extend(near);
            rowptr.push(cols.len());
        }
        let mut order = nested_dissection(10, &rowptr, &cols);
        order.sort();
        assert_eq!(order, (0..10).collect::<Vec<_>>());
    }
}
