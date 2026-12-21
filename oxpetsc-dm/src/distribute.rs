//! Distribution of a mesh over processes: a Hilbert curve partition with ghost cells.

use crate::faces::Faces;
use crate::mesh::{Group, Mesh};
use oxpetsc_core::{GlobalIndex, LocalIndex, ReduceOp, Result, ensure, log_event};
use oxpetsc_vec::Layout;

/// Picks one of `n` candidates for a shared entity from its global vertex numbers, the same on
/// every process; spreads shared entities evenly over their candidate owners.
pub(crate) fn pick_owner(key: &[GlobalIndex], n: usize) -> usize {
    let mut h = 0x9e37_79b9_7f4a_7c15_u64;
    for &k in key {
        // splitmix64 step
        h = (h ^ k as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
    }
    (h % n as u64) as usize
}

/// The Hilbert curve index of a point with `N` coordinates of `bits` bits each (Skilling's
/// transpose algorithm, AIP Conf. Proc. 707, 2004).
pub(crate) fn hilbert_index<const N: usize>(mut x: [u32; N], bits: u32) -> u64 {
    let m = 1_u32 << (bits - 1);
    // Undo the excess work of the Gray code.
    let mut q = m;
    while q > 1 {
        let p = q - 1;
        for i in 0..N {
            if x[i] & q != 0 {
                x[0] ^= p;
            } else {
                let t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
        q >>= 1;
    }
    // Gray encode.
    for i in 1..N {
        x[i] ^= x[i - 1];
    }
    let mut t = 0;
    let mut q = m;
    while q > 1 {
        if x[N - 1] & q != 0 {
            t ^= q - 1;
        }
        q >>= 1;
    }
    for xi in &mut x {
        *xi ^= t;
    }
    // Interleave the transposed bits, most significant first.
    let mut key = 0_u64;
    for b in (0..bits).rev() {
        for xi in &x {
            key = (key << 1) | u64::from((xi >> b) & 1);
        }
    }
    key
}

/// The part of each cell: cells in Hilbert curve order of their centers, cut into `parts` pieces
/// whose sizes differ by at most one.
fn hilbert_parts(mesh: &Mesh, parts: usize) -> Vec<u32> {
    let (dim, ncells) = (mesh.dim(), mesh.num_cells());
    let centers: Vec<f64> = (0..ncells)
        .flat_map(|c| {
            let v = mesh.cell(c);
            (0..dim).map(move |d| {
                v.iter().map(|&i| mesh.vertex(i as usize)[d]).sum::<f64>() / v.len() as f64
            })
        })
        .collect();
    let (mut lo, mut hi) = (vec![f64::MAX; dim], vec![f64::MIN; dim]);
    for x in centers.chunks_exact(dim) {
        for d in 0..dim {
            lo[d] = lo[d].min(x[d]);
            hi[d] = hi[d].max(x[d]);
        }
    }
    // One scale for all axes keeps the curve's cells square.
    let extent = (0..dim).map(|d| hi[d] - lo[d]).fold(0.0, f64::max);
    let bits = (63 / dim as u32).min(31);
    let top = ((1_u64 << bits) - 1) as f64;
    let quantize = |x: &[f64], d: usize| {
        if extent > 0.0 {
            ((x[d] - lo[d]) / extent * top).round() as u32
        } else {
            0
        }
    };
    let mut keys: Vec<(u64, usize)> = centers
        .chunks_exact(dim)
        .enumerate()
        .map(|(c, x)| {
            let key = match dim {
                1 => u64::from(quantize(x, 0)),
                2 => hilbert_index([quantize(x, 0), quantize(x, 1)], bits),
                _ => hilbert_index([quantize(x, 0), quantize(x, 1), quantize(x, 2)], bits),
            };
            (key, c)
        })
        .collect();
    keys.sort_unstable();
    let mut part = vec![0; ncells];
    for (k, &(_, c)) in keys.iter().enumerate() {
        part[c] = (k * parts / ncells) as u32;
    }
    part
}

/// Which cells a process gets besides its own.
#[derive(Clone, Copy)]
enum Ghosts<'f> {
    /// The cells that touch a vertex it owns.
    Vertices,
    /// The cells within this many face rings of its cells.
    Faces(&'f Faces, usize),
}

/// What process 0 sends to one process: integers and coordinates.
#[allow(clippy::too_many_arguments)]
fn payload(
    mesh: &Mesh,
    r: u32,
    part: &[u32],
    adjacency: (&[usize], &[usize]),
    owner: &[u32],
    number: (&[GlobalIndex], &[GlobalIndex]),
    ghosts: Ghosts<'_>,
    marks: &mut Marks,
) -> (Vec<i64>, Vec<f64>) {
    let (dim, nv) = (mesh.dim(), mesh.cell_type().vertices());
    let (vptr, vcells) = adjacency;
    let (number, cell_number) = number;
    // Owned cells in mesh order, then ghost cells.
    let mut cells: Vec<usize> = (0..mesh.num_cells()).filter(|&c| part[c] == r).collect();
    let owned_cells = cells.len();
    match ghosts {
        Ghosts::Vertices => {
            let mut ghosts = Vec::new();
            for v in (0..mesh.num_vertices()).filter(|&v| owner[v] == r) {
                for &c in &vcells[vptr[v]..vptr[v + 1]] {
                    if part[c] != r && marks.cell[c] != r {
                        marks.cell[c] = r;
                        ghosts.push(c);
                    }
                }
            }
            ghosts.sort_unstable();
            cells.extend(ghosts);
        }
        Ghosts::Faces(faces, rings) => {
            // Ring by ring, each in mesh order.
            for &c in &cells {
                marks.cell[c] = r;
            }
            let mut ring = cells.clone();
            for _ in 0..rings {
                let mut next = Vec::new();
                for &c in &ring {
                    for &f in faces.of_cell(c) {
                        let (a, b) = faces.cells(f);
                        let n = if a == c { b } else { Some(a) };
                        if let Some(n) = n.filter(|&n| marks.cell[n] != r) {
                            marks.cell[n] = r;
                            next.push(n);
                        }
                    }
                }
                next.sort_unstable();
                cells.extend_from_slice(&next);
                ring = next;
            }
        }
    }
    // Owned vertices, then ghost vertices, each in global order.
    let mut verts = Vec::new();
    for &c in &cells {
        for &v in mesh.cell(c) {
            if marks.vertex[v as usize] != r {
                marks.vertex[v as usize] = r;
                verts.push(v as usize);
            }
        }
    }
    verts.sort_unstable_by_key(|&v| (owner[v] != r, number[v]));
    let owned_verts = verts.iter().take_while(|&&v| owner[v] == r).count();
    for (k, &v) in verts.iter().enumerate() {
        marks.local_vertex[v] = k as LocalIndex;
    }
    for (k, &c) in cells.iter().enumerate() {
        marks.local_cell[c] = k as LocalIndex;
    }
    let mut ints = vec![
        cells.len() as i64,
        owned_cells as i64,
        verts.len() as i64,
        owned_verts as i64,
    ];
    ints.reserve(cells.len() * nv + verts.len());
    for &c in &cells {
        ints.extend(
            mesh.cell(c)
                .iter()
                .map(|&v| marks.local_vertex[v as usize] as i64),
        );
    }
    ints.extend(verts.iter().map(|&v| number[v]));
    ints.extend(cells[owned_cells..].iter().map(|&c| cell_number[c]));
    // Group members on this process: its cells, and entities whose vertices it all has.
    for g in mesh.groups() {
        let start = ints.len();
        ints.push(0);
        if g.dim() == dim {
            for &c in g.members() {
                if marks.cell[c as usize] == r || part[c as usize] == r {
                    ints.push(marks.local_cell[c as usize] as i64);
                }
            }
        } else {
            for s in g.entities() {
                if s.iter().all(|&v| marks.vertex[v as usize] == r) {
                    ints.extend(s.iter().map(|&v| marks.local_vertex[v as usize] as i64));
                }
            }
        }
        ints[start] = (ints.len() - start - 1) as i64;
    }
    let coords = verts
        .iter()
        .flat_map(|&v| mesh.vertex(v).iter().copied())
        .collect();
    (ints, coords)
}

/// Markers by process, so that each payload visits only its own entities.
struct Marks {
    cell: Vec<u32>,
    vertex: Vec<u32>,
    local_cell: Vec<LocalIndex>,
    local_vertex: Vec<LocalIndex>,
}

impl Mesh {
    /// Partitions a mesh held by process 0 over all processes and returns each process's part
    /// with its ghost cells. Collective.
    ///
    /// Cells are ordered along a Hilbert curve through their centers and cut into pieces whose
    /// sizes differ by at most one. A vertex belongs to one of the processes of the cells that
    /// contain it, picked by a hash of its number so that shared vertices spread evenly, and each process also gets the other cells that touch its vertices, so it can
    /// compute complete rows for what it owns. Groups keep the members each process has. On one
    /// process the mesh is returned unchanged.
    ///
    /// # Errors
    ///
    /// - `Unsupported` if a process other than 0 has cells, or the mesh is already distributed.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn distribute(self) -> Result<Mesh> {
        self.spread(None)
    }

    /// Partitions a mesh held by process 0 as [`Mesh::distribute`] does, but each process
    /// gets as ghost cells the cells within `rings` face rings of its own: the neighbors across
    /// faces of its cells, their neighbors, and so on. Finite volumes take 2 rings, so that each
    /// process can reconstruct gradients on both sides of its cells' faces. Collective.
    ///
    /// Vertices belong to a process among their cells as in [`Mesh::distribute`], but
    /// a process need not have all the cells of the vertices it owns.
    ///
    /// # Errors
    ///
    /// - `Unsupported` if a process other than 0 has cells, or the mesh is already distributed.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn distribute_faces(self, rings: usize) -> Result<Mesh> {
        self.spread(Some(rings))
    }

    #[track_caller]
    fn spread(mut self, rings: Option<usize>) -> Result<Mesh> {
        let _e = log_event!("MeshDistribute");
        let comm = self.comm.clone();
        let (rank, size) = (comm.rank(), comm.size());
        let elsewhere = (rank != 0 && self.num_cells() > 0)
            || self.num_owned_cells() != self.num_cells()
            || !self.ghost_vertices.is_empty();
        ensure!(
            !comm.all_reduce(elsewhere, ReduceOp::Or)?,
            Unsupported,
            "distribute() needs a mesh held whole by process 0"
        );
        if size == 1 {
            return Ok(self);
        }
        self.share_header()?;
        let (dim, nv) = (self.dim(), self.cell_type.vertices());
        let mut sends = Vec::new();
        let mut lens = vec![0_u64; 2 * size];
        if rank == 0 {
            let (ncells, nvert) = (self.num_cells(), self.num_vertices());
            let part = hilbert_parts(&self, size);
            // The cells of each vertex.
            let mut vptr = vec![0; nvert + 1];
            for &v in &self.cells {
                vptr[v as usize + 1] += 1;
            }
            for v in 0..nvert {
                vptr[v + 1] += vptr[v];
            }
            let mut next = vptr.clone();
            let mut vcells = vec![0; self.cells.len()];
            for c in 0..ncells {
                for &v in self.cell(c) {
                    vcells[next[v as usize]] = c;
                    next[v as usize] += 1;
                }
            }
            // Owners, then numbers by owner in mesh order; vertices no cell uses are dropped.
            let owner: Vec<u32> = (0..nvert)
                .map(|v| {
                    let mut parts: Vec<u32> = vcells[vptr[v]..vptr[v + 1]]
                        .iter()
                        .map(|&c| part[c])
                        .collect();
                    parts.sort_unstable();
                    parts.dedup();
                    match parts.len() {
                        0 => u32::MAX,
                        n => parts[pick_owner(&[v as GlobalIndex], n)],
                    }
                })
                .collect();
            let mut start = vec![0 as GlobalIndex; size + 1];
            for &o in owner.iter().filter(|&&o| o != u32::MAX) {
                start[o as usize + 1] += 1;
            }
            for r in 0..size {
                start[r + 1] += start[r];
            }
            let number: Vec<GlobalIndex> = owner
                .iter()
                .map(|&o| {
                    if o == u32::MAX {
                        -1
                    } else {
                        start[o as usize] += 1;
                        start[o as usize] - 1
                    }
                })
                .collect();
            // Cells by owner in mesh order.
            let mut cstart = vec![0 as GlobalIndex; size + 1];
            for &p in &part {
                cstart[p as usize + 1] += 1;
            }
            for r in 0..size {
                cstart[r + 1] += cstart[r];
            }
            let cell_number: Vec<GlobalIndex> = part
                .iter()
                .map(|&p| {
                    cstart[p as usize] += 1;
                    cstart[p as usize] - 1
                })
                .collect();
            let faces = rings.map(|_| self.faces());
            let ghosts = match (&faces, rings) {
                (Some(f), Some(n)) => Ghosts::Faces(f, n),
                _ => Ghosts::Vertices,
            };
            let mut marks = Marks {
                cell: vec![u32::MAX; ncells],
                vertex: vec![u32::MAX; nvert],
                local_cell: vec![0; ncells],
                local_vertex: vec![0; nvert],
            };
            for r in 0..size {
                let (ints, coords) = payload(
                    &self,
                    r as u32,
                    &part,
                    (&vptr, &vcells),
                    &owner,
                    (&number, &cell_number),
                    ghosts,
                    &mut marks,
                );
                lens[2 * r] = ints.len() as u64;
                lens[2 * r + 1] = coords.len() as u64;
                sends.push((r, ints, coords));
            }
        }
        comm.broadcast(&mut lens, 0)?;
        let (int_sends, real_sends) = sends.into_iter().map(|(r, i, c)| ((r, i), (r, c))).unzip();
        let ints = comm.exchange(int_sends, &[(0, lens[2 * rank] as usize)])?;
        let reals = comm.exchange(real_sends, &[(0, lens[2 * rank + 1] as usize)])?;
        let ints = ints.wait()?.pop().expect("one message");
        let coords = reals.wait()?.pop().expect("one message");

        let (ncells, owned_cells) = (ints[0] as usize, ints[1] as usize);
        let (nvert, owned_verts) = (ints[2] as usize, ints[3] as usize);
        let mut at = 4;
        let mut take = |n: usize| {
            at += n;
            &ints[at - n..at]
        };
        let cells: Vec<LocalIndex> = take(ncells * nv).iter().map(|&v| v as LocalIndex).collect();
        let numbers = take(nvert).to_vec();
        let ghost_cells = take(ncells - owned_cells).to_vec();
        let groups = self
            .groups
            .iter()
            .map(|g| {
                let n = take(1)[0] as usize;
                let members = take(n).iter().map(|&m| m as LocalIndex).collect();
                let mut group = Group::new(g.name().map(str::to_owned), g.tag(), g.dim(), members);
                group.per = g.per;
                group
            })
            .collect();
        let vertices = Layout::from_local(&comm, owned_verts)?;
        let cell_numbers = Layout::from_local(&comm, owned_cells)?;
        debug_assert!(
            numbers[..owned_verts]
                .iter()
                .enumerate()
                .all(|(k, &g)| g == vertices.start() + k as GlobalIndex)
        );
        debug_assert_eq!(coords.len(), nvert * dim);
        Ok(Mesh {
            comm,
            cell_type: self.cell_type,
            cells,
            coords,
            groups,
            cell_numbers,
            ghost_cells,
            vertices,
            ghost_vertices: numbers[owned_verts..].to_vec(),
            coarse: None,
            parents: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hilbert_steps_between_neighbors() {
        // Along the curve, consecutive cells of a 2^b grid are neighbors.
        for (n, bits) in [(2_usize, 4_u32), (3, 3)] {
            let side = 1_u32 << bits;
            let mut cells: Vec<(u64, Vec<u32>)> = (0..side.pow(n as u32))
                .map(|k| {
                    let x: Vec<u32> = (0..n).map(|d| (k >> (bits * d as u32)) % side).collect();
                    let key = if n == 2 {
                        hilbert_index([x[0], x[1]], bits)
                    } else {
                        hilbert_index([x[0], x[1], x[2]], bits)
                    };
                    (key, x)
                })
                .collect();
            cells.sort();
            assert!(cells.iter().enumerate().all(|(k, c)| c.0 == k as u64));
            for w in cells.windows(2) {
                let step: u32 = w[0]
                    .1
                    .iter()
                    .zip(&w[1].1)
                    .map(|(a, b)| a.abs_diff(*b))
                    .sum();
                assert_eq!(step, 1);
            }
        }
    }
}
