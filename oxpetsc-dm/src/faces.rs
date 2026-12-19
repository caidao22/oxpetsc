//! The faces of a mesh: the facets its cells share or have alone.

use crate::mesh::Mesh;
use oxpetsc_core::LocalIndex;
use std::collections::HashMap;

/// The faces of the cells on one process, from [`Mesh::faces`].
///
/// Faces are numbered in order of first appearance through the cells. Each face has the
/// vertices of its first cell's facet, in [`CellType::facets`](crate::CellType::facets) order,
/// and one or two cells. A face with one cell is on the boundary of the cells this process has:
/// on the mesh's boundary, or, for a distributed mesh, beside a cell another process has.
#[derive(Clone, Debug)]
pub struct Faces {
    nfv: usize,
    vertices: Vec<LocalIndex>,
    support: Vec<[usize; 2]>,
    cell_faces: Vec<usize>,
    per_cell: usize,
    lookup: HashMap<[LocalIndex; 4], usize>,
}

impl Faces {
    /// The number of faces.
    pub fn len(&self) -> usize {
        self.support.len()
    }

    /// Whether there are no faces.
    pub fn is_empty(&self) -> bool {
        self.support.is_empty()
    }

    /// The vertices of face `f`.
    pub fn vertices(&self, f: usize) -> &[LocalIndex] {
        &self.vertices[f * self.nfv..(f + 1) * self.nfv]
    }

    /// The cells of face `f`: the first, and the second if the face has two.
    pub fn cells(&self, f: usize) -> (usize, Option<usize>) {
        let [a, b] = self.support[f];
        (a, (b != usize::MAX).then_some(b))
    }

    /// The faces of cell `c`, one per facet in [`CellType::facets`](crate::CellType::facets)
    /// order.
    pub fn of_cell(&self, c: usize) -> &[usize] {
        &self.cell_faces[c * self.per_cell..(c + 1) * self.per_cell]
    }

    /// The face with the vertices `v` in any order, if there is one.
    pub fn find(&self, v: &[LocalIndex]) -> Option<usize> {
        (v.len() == self.nfv)
            .then(|| self.lookup.get(&key(v)).copied())
            .flatten()
    }
}

/// A face's sorted vertices, padded.
fn key(v: &[LocalIndex]) -> [LocalIndex; 4] {
    let mut k = [LocalIndex::MAX; 4];
    k[..v.len()].copy_from_slice(v);
    k[..v.len()].sort_unstable();
    k
}

impl Mesh {
    /// The faces of the cells on this process.
    pub fn faces(&self) -> Faces {
        let local = self.cell_type().facets();
        let (per_cell, ncells) = (local.len(), self.num_cells());
        let nfv = local.first().map_or(0, Vec::len);
        let mut lookup: HashMap<[LocalIndex; 4], usize> = HashMap::with_capacity(ncells * 2);
        let (mut vertices, mut support) = (Vec::new(), Vec::new());
        let mut cell_faces = Vec::with_capacity(ncells * per_cell);
        for c in 0..ncells {
            let v = self.cell(c);
            for facet in &local {
                let f: Vec<LocalIndex> = facet.iter().map(|&i| v[i]).collect();
                let next = support.len();
                let face = *lookup.entry(key(&f)).or_insert(next);
                if face == next {
                    vertices.extend_from_slice(&f);
                    support.push([c, usize::MAX]);
                } else {
                    support[face][1] = c;
                }
                cell_faces.push(face);
            }
        }
        Faces {
            nfv,
            vertices,
            support,
            cell_faces,
            per_cell,
            lookup,
        }
    }
}
