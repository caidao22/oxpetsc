//! Uniform refinement of a mesh, distributed in place.

use crate::mesh::{CellType, Group, Mesh, TENSOR_CORNERS};
use oxpetsc_core::{Comm, GlobalIndex, LocalIndex, Options, Result, bail, ensure, log_event};
use oxpetsc_vec::Layout;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

impl CellType {
    /// The children of the cell in uniform refinement, each as its vertices in this cell type's
    /// order. Each child vertex is given as the parent's local vertices whose mean it is: a
    /// vertex, an edge midpoint, or on quadrilaterals and hexahedra a face or cell center.
    /// Triangles and quadrilaterals have 4 children, tetrahedra (PETSc's choice of interior
    /// diagonal) and hexahedra 8, segments 2. Children keep the parent's orientation.
    pub fn children(self) -> Vec<Vec<Vec<usize>>> {
        let v = |i: usize| vec![i];
        let m = |i: usize, j: usize| vec![i, j];
        match self {
            CellType::Point => vec![vec![v(0)]],
            CellType::Segment => vec![vec![v(0), m(0, 1)], vec![m(0, 1), v(1)]],
            CellType::Triangle => vec![
                vec![v(0), m(0, 1), m(0, 2)],
                vec![m(0, 1), v(1), m(1, 2)],
                vec![m(0, 2), m(1, 2), v(2)],
                vec![m(0, 1), m(1, 2), m(0, 2)],
            ],
            // The interior octahedron is cut along the diagonal from m01 to m23, as in PETSc.
            CellType::Tetrahedron => vec![
                vec![v(0), m(0, 1), m(0, 2), m(0, 3)],
                vec![m(0, 1), v(1), m(1, 2), m(1, 3)],
                vec![m(0, 2), m(1, 2), v(2), m(2, 3)],
                vec![m(0, 3), m(1, 3), m(2, 3), v(3)],
                vec![m(1, 3), m(1, 2), m(0, 1), m(2, 3)],
                vec![m(0, 2), m(0, 3), m(0, 1), m(2, 3)],
                vec![m(0, 1), m(2, 3), m(1, 2), m(0, 2)],
                vec![m(0, 1), m(2, 3), m(0, 3), m(1, 3)],
            ],
            CellType::Quadrilateral | CellType::Hexahedron => tensor_children(self.dim()),
        }
    }
}

/// The children of the reference square or cube: child `c` (by bits) has corner `b` at the
/// lattice point `c + b` of `{0, 1, 2}^dim`, the mean of the parent corners nearest to it.
fn tensor_children(dim: usize) -> Vec<Vec<Vec<usize>>> {
    (0..1usize << dim)
        .map(|c| {
            let mut child = vec![Vec::new(); 1 << dim];
            for b in 0..1usize << dim {
                let mut corners = vec![0_usize];
                for a in 0..dim {
                    corners = match ((c >> a) & 1) + ((b >> a) & 1) {
                        0 => corners,
                        2 => corners.iter().map(|&k| k | 1 << a).collect(),
                        _ => corners.iter().flat_map(|&k| [k, k | 1 << a]).collect(),
                    };
                }
                let mut verts: Vec<usize> = corners.iter().map(|&k| TENSOR_CORNERS[k]).collect();
                verts.sort_unstable();
                child[TENSOR_CORNERS[b]] = verts;
            }
            child
        })
        .collect()
}

/// Asks the owners of entities for their global numbers: `asks` holds, per owner, keys of
/// `klen` global numbers each; owners answer from `answers`, with -1 for a key they lack.
fn ask_owners(
    comm: &Comm,
    asks: &BTreeMap<usize, Vec<GlobalIndex>>,
    klen: usize,
    answers: &HashMap<&[GlobalIndex], GlobalIndex>,
) -> Result<Vec<GlobalIndex>> {
    let mut counts = vec![0_u64; comm.size()];
    for (&r, keys) in asks {
        counts[r] = keys.len() as u64;
    }
    let incoming = comm.all_to_all(&counts)?;
    let from: Vec<(usize, usize)> = (0..comm.size())
        .filter(|&r| incoming[r] > 0)
        .map(|r| (r, incoming[r] as usize))
        .collect();
    let sends = asks.iter().map(|(&r, keys)| (r, keys.clone())).collect();
    let asked = comm.exchange(sends, &from)?.wait()?;
    let replies = from
        .iter()
        .zip(asked)
        .map(|(&(r, _), keys)| {
            let a = keys
                .chunks_exact(klen)
                .map(|k| answers.get(k).copied().unwrap_or(-1))
                .collect();
            (r, a)
        })
        .collect();
    let back: Vec<(usize, usize)> = asks.iter().map(|(&r, k)| (r, k.len() / klen)).collect();
    Ok(comm
        .exchange(replies, &back)?
        .wait()?
        .into_iter()
        .flatten()
        .collect())
}

impl Mesh {
    /// Refines every cell uniformly ([`CellType::children`]) and returns the fine mesh, which
    /// keeps this one as its coarser mesh ([`Mesh::coarser`], [`Mesh::parent`]). New vertices
    /// lie at the means of their parents' vertices. Each process refines its own and ghost
    /// cells; a new vertex belongs to the owner of one of its entity's vertices, picked by a hash
    /// of their global numbers so that shared vertices spread evenly, and each process keeps the children of its cells and the children of ghost
    /// cells that touch its vertices, as [`Mesh::distribute`] does. Groups refine with their
    /// entities. Collective.
    ///
    /// # Errors
    ///
    /// - `Unsupported` for meshes of points, and for meshes whose processes lack cells around
    ///   their vertices ([`Mesh::distribute_faces`]).
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn refine(self) -> Result<Mesh> {
        let _e = log_event!("MeshRefine");
        let comm = self.comm.clone();
        let rank = comm.rank();
        let ct = self.cell_type;
        if ct == CellType::Point {
            bail!(Unsupported, "a mesh of points cannot be refined");
        }
        let (dim, nv) = (self.dim(), ct.vertices());
        let children = ct.children();
        let nchild = children.len();
        let (ncells, nvert) = (self.num_cells(), self.num_vertices());
        let owned_cells = self.num_owned_cells();

        // Temporary vertices: the coarse ones, then new ones keyed by their sorted parents.
        let mut entities: Vec<Vec<LocalIndex>> =
            (0..nvert).map(|v| vec![v as LocalIndex]).collect();
        let mut new: HashMap<Vec<LocalIndex>, usize> = HashMap::new();
        let mut temp = Vec::with_capacity(ncells * nchild * nv);
        for c in 0..ncells {
            let cell = self.cell(c);
            for child in &children {
                for e in child {
                    if let [i] = e[..] {
                        temp.push(cell[i] as usize);
                        continue;
                    }
                    let mut key: Vec<LocalIndex> = e.iter().map(|&i| cell[i]).collect();
                    key.sort_unstable();
                    let t = *new.entry(key).or_insert_with_key(|k| {
                        entities.push(k.clone());
                        entities.len() - 1
                    });
                    temp.push(t);
                }
            }
        }
        let ntemp = entities.len();
        let klen = if ct.is_simplex() { 2 } else { nv };
        let key = |t: usize| {
            let mut k: Vec<GlobalIndex> = entities[t]
                .iter()
                .map(|&v| self.global_vertex(v as usize))
                .collect();
            k.sort_unstable();
            k.resize(klen, -1);
            k
        };
        let owner: Vec<usize> = (0..ntemp)
            .map(|t| self.entity_owner(&entities[t]))
            .collect();

        // Children of owned cells, and of ghost cells that touch an owned vertex.
        let child_verts = |p: usize| &temp[p * nv..(p + 1) * nv];
        let kept: Vec<usize> = (0..ncells * nchild)
            .filter(|&p| {
                p / nchild < owned_cells || child_verts(p).iter().any(|&t| owner[t] == rank)
            })
            .collect();
        let mut used = vec![false; ntemp];
        for &p in &kept {
            for &t in child_verts(p) {
                used[t] = true;
            }
        }
        let owned: Vec<usize> = (0..ntemp)
            .filter(|&t| used[t] && owner[t] == rank)
            .collect();
        let vertices = Layout::from_local(&comm, owned.len())?;
        let mut answers = HashMap::new();
        let keys: Vec<Vec<GlobalIndex>> = owned.iter().map(|&t| key(t)).collect();
        for (i, k) in keys.iter().enumerate() {
            answers.insert(&k[..], vertices.start() + i as GlobalIndex);
        }
        let mut asks: BTreeMap<usize, Vec<GlobalIndex>> = BTreeMap::new();
        let mut asked: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for t in (0..ntemp).filter(|&t| used[t] && owner[t] != rank) {
            asks.entry(owner[t]).or_default().extend(key(t));
            asked.entry(owner[t]).or_default().push(t);
        }
        let numbers = ask_owners(&comm, &asks, klen, &answers)?;
        let complete = || -> Result<()> {
            ensure!(
                !numbers.contains(&-1),
                Unsupported,
                "refine() needs each process to have the cells around its vertices \
                 (Mesh::distribute)"
            );
            Ok(())
        };
        comm.all_ok(complete())?;
        let mut ghosts: Vec<(GlobalIndex, usize)> = numbers
            .into_iter()
            .zip(asked.into_values().flatten())
            .collect();
        ghosts.sort_unstable();

        // Local numbers: owned vertices in order, then ghosts by global number.
        let mut local = vec![LocalIndex::MAX; ntemp];
        for (i, &t) in owned
            .iter()
            .chain(ghosts.iter().map(|(_, t)| t))
            .enumerate()
        {
            local[t] = i as LocalIndex;
        }
        let mut coords = Vec::with_capacity((owned.len() + ghosts.len()) * dim);
        // Means summed in the order of global numbers, the same on every process.
        for &t in owned.iter().chain(ghosts.iter().map(|(_, t)| t)) {
            let mut parents = entities[t].clone();
            parents.sort_unstable_by_key(|&v| self.global_vertex(v as usize));
            let w = 1.0 / parents.len() as f64;
            for d in 0..dim {
                let sum: f64 = parents.iter().map(|&v| self.vertex(v as usize)[d]).sum();
                coords.push(w * sum);
            }
        }
        let cells: Vec<LocalIndex> = kept
            .iter()
            .flat_map(|&p| child_verts(p).iter().map(|&t| local[t]))
            .collect();
        let cell_numbers = Layout::from_local(&comm, owned_cells * nchild)?;
        debug_assert_eq!(
            cell_numbers.start(),
            self.cell_numbers.start() * nchild as GlobalIndex
        );
        let ghost_cells = kept[owned_cells * nchild..]
            .iter()
            .map(|&p| {
                self.global_cell(p / nchild) * nchild as GlobalIndex + (p % nchild) as GlobalIndex
            })
            .collect();
        let mut fine_cell = vec![LocalIndex::MAX; ncells * nchild];
        for (i, &p) in kept.iter().enumerate() {
            fine_cell[p] = i as LocalIndex;
        }

        let groups = self
            .groups
            .iter()
            .map(|g| {
                let mut members = Vec::new();
                if g.dim() == dim {
                    for &c in g.members() {
                        let fine = (0..nchild).map(|k| fine_cell[c as usize * nchild + k]);
                        members.extend(fine.filter(|&f| f != LocalIndex::MAX));
                    }
                } else {
                    let et = match (g.dim(), ct.is_simplex()) {
                        (0, _) => CellType::Point,
                        (1, _) => CellType::Segment,
                        (d, true) => CellType::simplex(d).expect("lower dimension"),
                        (d, false) => CellType::tensor(d).expect("lower dimension"),
                    };
                    let table = et.children();
                    for e in g.entities() {
                        'child: for child in &table {
                            let start = members.len();
                            for sub in child {
                                let t = if let [i] = sub[..] {
                                    e[i] as usize
                                } else {
                                    let mut k: Vec<LocalIndex> =
                                        sub.iter().map(|&i| e[i]).collect();
                                    k.sort_unstable();
                                    match new.get(&k) {
                                        Some(&t) => t,
                                        None => {
                                            members.truncate(start);
                                            continue 'child;
                                        }
                                    }
                                };
                                if local[t] == LocalIndex::MAX {
                                    members.truncate(start);
                                    continue 'child;
                                }
                                members.push(local[t]);
                            }
                        }
                    }
                }
                let mut group = Group::new(g.name().map(str::to_owned), g.tag(), g.dim(), members);
                group.per = g.per;
                group
            })
            .collect();

        Ok(Mesh {
            comm,
            cell_type: ct,
            cells,
            coords,
            groups,
            cell_numbers,
            ghost_cells,
            vertices,
            ghost_vertices: ghosts.iter().map(|&(g, _)| g).collect(),
            parents: kept,
            coarse: Some(Arc::new(self)),
        })
    }

    /// Refines the mesh as the options ask: `-dm_refine` times, dropping the coarser meshes,
    /// then `-dm_refine_hierarchy` times, keeping them for multigrid. Collective.
    ///
    /// # Errors
    ///
    /// - `Options` if an option is invalid.
    /// - The errors of [`Mesh::refine`].
    #[track_caller]
    pub fn refine_from_options(self, options: &Options) -> Result<Mesh> {
        options.section("Unstructured mesh (DMPlex)");
        let times = options.read("dm_refine", 0_usize, "number of times to refine the mesh")?;
        let levels = options.read(
            "dm_refine_hierarchy",
            0_usize,
            "number of refinements whose coarser meshes are kept",
        )?;
        let mut mesh = self;
        for _ in 0..times {
            mesh = mesh.refine()?.without_coarser();
        }
        for _ in 0..levels {
            mesh = mesh.refine()?;
        }
        Ok(mesh)
    }

    /// The mesh this one was refined from, if it keeps it.
    pub fn coarser(&self) -> Option<&Arc<Mesh>> {
        self.coarse.as_ref()
    }

    /// The cell of [`Mesh::coarser`] that cell `c` lies in, and which of its children
    /// ([`CellType::children`]) it is.
    pub fn parent(&self, c: usize) -> Option<(usize, usize)> {
        let n = self.cell_type.children().len();
        self.coarse
            .as_ref()
            .map(|_| (self.parents[c] / n, self.parents[c] % n))
    }

    /// The mesh without its coarser meshes.
    pub fn without_coarser(mut self) -> Mesh {
        self.coarse = None;
        self.parents = Vec::new();
        self
    }

    /// The number of meshes from this one down through its coarser meshes.
    pub fn levels(&self) -> usize {
        1 + self.coarse.as_ref().map_or(0, |m| m.levels())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(ct: CellType) -> Mesh {
        let comm = Comm::serial();
        let (cells, coords): (Vec<LocalIndex>, Vec<f64>) = match ct {
            CellType::Triangle => (vec![0, 1, 2, 1, 3, 2], vec![0., 0., 1., 0., 0., 1., 1., 1.]),
            CellType::Quadrilateral => (vec![0, 1, 2, 3], vec![0., 0., 2., 0., 1.5, 1., 0., 1.]),
            CellType::Tetrahedron => (
                vec![0, 1, 2, 3, 1, 2, 3, 4],
                vec![0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.],
            ),
            CellType::Hexahedron => (
                (0..8).collect(),
                vec![
                    0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 0., 0., 1., 1., 0., 1., 1.2,
                    1., 1.3, 0., 1., 1.,
                ],
            ),
            _ => unreachable!(),
        };
        // Tensor facets are stored in cell order, not by corner bits.
        let f = &ct.facets()[0];
        let mut facets = vec![0; f.len()];
        for (b, &i) in f.iter().enumerate() {
            facets[if f.len() == 4 { TENSOR_CORNERS[b] } else { b }] = cells[i];
        }
        let groups = vec![
            Group::new(Some("cells".into()), 1, ct.dim(), vec![0]),
            Group::new(Some("facet".into()), 2, ct.dim() - 1, facets),
        ];
        Mesh::from_arrays(&comm, ct, cells, coords, groups).unwrap()
    }

    #[test]
    fn children_keep_measure_and_orientation() {
        for ct in [
            CellType::Triangle,
            CellType::Quadrilateral,
            CellType::Tetrahedron,
            CellType::Hexahedron,
        ] {
            let coarse = unit(ct);
            let total: f64 = (0..coarse.num_cells())
                .map(|c| coarse.cell_measure(c))
                .sum();
            let facet = coarse.group("facet").unwrap();
            let area = coarse.entity_measure(facet.members());
            let fine = coarse.clone().refine().unwrap().refine().unwrap();
            assert_eq!(fine.levels(), 3);
            let n = ct.children().len();
            assert_eq!(fine.num_cells(), coarse.num_cells() * n * n);
            let sum: f64 = (0..fine.num_cells()).map(|c| fine.cell_measure(c)).sum();
            assert!((sum - total).abs() < 1e-12, "{ct:?}: {sum} != {total}");
            // `from_arrays` reorients negative cells; refining keeps them positive.
            let again = Mesh::from_arrays(
                &Comm::serial(),
                ct,
                fine.cells().to_vec(),
                fine.coordinates().to_vec(),
                Vec::new(),
            )
            .unwrap();
            assert_eq!(again.cells(), fine.cells(), "{ct:?} children reoriented");
            let cells = fine.group("cells").unwrap().members();
            assert_eq!(cells.len(), n * n);
            let mid = fine.coarser().unwrap();
            for &c in cells {
                let (p, _) = fine.parent(c as usize).unwrap();
                assert_eq!(mid.parent(p).unwrap().0, 0);
            }
            let facets = fine.group("facet").unwrap();
            let fine_area: f64 = facets.entities().map(|e| fine.entity_measure(e)).sum();
            assert_eq!(facets.entities().count(), (n / 2) * (n / 2));
            assert!(
                (fine_area - area).abs() < 1e-12,
                "{ct:?}: {fine_area} != {area}"
            );
        }
    }

    #[test]
    fn vertices_are_shared() {
        let fine = unit(CellType::Tetrahedron).refine().unwrap();
        // 5 vertices, 9 edges.
        assert_eq!(fine.num_vertices(), 14);
        let fine = unit(CellType::Hexahedron).refine().unwrap();
        assert_eq!(fine.num_vertices(), 27);
    }
}
