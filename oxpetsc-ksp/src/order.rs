//! Fill-reducing orderings of sparse matrices.

/// A nested dissection order of the pattern of `A + A^T`, from level structures (George's
/// method, as in SPARSEPACK's `gennd`, PETSc's `-pc_factor_mat_ordering_type nd`).
///
/// Each connected part is split by the middle level of a breadth-first search from a
/// pseudo-peripheral node. The two halves come first and the separator last, recursively.
/// Returns `order`, with `order[new] = old`.
pub(crate) fn nested_dissection(n: usize, rowptr: &[usize], cols: &[usize]) -> Vec<usize> {
    let (ptr, adj) = symmetric_graph(n, rowptr, cols);
    let mut nd = Dissection {
        ptr: &ptr,
        adj: &adj,
        node: vec![Node::default(); n],
        next_stamp: 0,
        out: Vec::with_capacity(n),
        starts: Vec::new(),
        trial: Vec::with_capacity(n),
        trial_starts: Vec::new(),
        high: Vec::new(),
    };
    // Each part to order is a range of `order` holding its vertices.
    let mut order: Vec<usize> = (0..n).collect();
    let mut parts = vec![(0, n)];
    while let Some((first, len)) = parts.pop() {
        nd.split(&mut order[first..first + len], first, &mut parts);
    }
    order
}

/// The adjacency of `A + A^T` without the diagonal, sorted and without duplicates.
fn symmetric_graph(n: usize, rowptr: &[usize], cols: &[usize]) -> (Vec<usize>, Vec<u32>) {
    assert!(
        u32::try_from(n).is_ok(),
        "nested dissection numbers vertices in 32 bits"
    );
    let mut count = vec![0usize; n + 1];
    for i in 0..n {
        for &j in &cols[rowptr[i]..rowptr[i + 1]] {
            if i != j {
                count[i + 1] += 1;
                count[j + 1] += 1;
            }
        }
    }
    for i in 0..n {
        count[i + 1] += count[i];
    }
    let mut adj = vec![0u32; count[n]];
    let mut fill = count.clone();
    for i in 0..n {
        for &j in &cols[rowptr[i]..rowptr[i + 1]] {
            if i != j {
                adj[fill[i]] = j as u32;
                fill[i] += 1;
                adj[fill[j]] = i as u32;
                fill[j] += 1;
            }
        }
    }
    // Sort and deduplicate each row in place.
    let mut ptr = vec![0; n + 1];
    let mut len = 0;
    for i in 0..n {
        let row = &mut adj[count[i]..count[i + 1]];
        row.sort_unstable();
        let mut last = u32::MAX;
        for k in count[i]..count[i + 1] {
            let j = adj[k];
            if j != last {
                adj[len] = j;
                len += 1;
                last = j;
            }
        }
        ptr[i + 1] = len;
    }
    adj.truncate(len);
    (ptr, adj)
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
                .min_by_key(|&&v| (self.neighbors(v).len(), v))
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
