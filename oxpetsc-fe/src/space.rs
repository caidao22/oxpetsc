//! Lagrange spaces on unstructured meshes.

use crate::Quadrature;
use crate::element::{Tabulation, node_entities};
use oxpetsc_core::{GlobalIndex, LocalIndex, Result, Scalar, bail, ensure};
use oxpetsc_dm::Mesh;
use oxpetsc_ksp::NullSpace;
use oxpetsc_vec::{Layout, Sf, Vector};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// The name [`FeModel::dirichlet`](crate::FeModel::dirichlet) gets for the whole boundary.
pub const BOUNDARY: &str = "boundary";

/// Where a Dirichlet condition applies.
#[derive(Clone, Debug)]
enum Where {
    Group(String),
    Boundary,
}

/// A Dirichlet condition: where, and which components (all if `None`).
#[derive(Clone, Debug)]
struct Constraint {
    at: Where,
    components: Option<Vec<usize>>,
}

/// A boundary facet with natural terms: its local facet in its cell (for a simplex, the vertex
/// it is opposite), its group, and for simplices the factor from reference to physical facet
/// measure and the outward unit normal.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Facet {
    pub(crate) skip: usize,
    pub(crate) group: usize,
    pub(crate) scale: f64,
    pub(crate) normal: [f64; 3],
}

/// Builds a [`Space`].
#[derive(Clone, Debug)]
pub struct SpaceBuilder<'m> {
    mesh: &'m Mesh,
    degree: usize,
    components: usize,
    quadrature: Option<usize>,
    constraints: Vec<Constraint>,
    natural: Vec<String>,
}

impl<'m> SpaceBuilder<'m> {
    /// Starts a scalar P1 space on `mesh`.
    pub fn new(mesh: &'m Mesh) -> Self {
        SpaceBuilder {
            mesh,
            degree: 1,
            components: 1,
            quadrature: None,
            constraints: Vec::new(),
            natural: Vec::new(),
        }
    }

    /// Sets the polynomial degree, 1 or 2 (P1 and P2 on simplices, Q1 and Q2 on quadrilaterals
    /// and hexahedra).
    pub fn degree(mut self, degree: usize) -> Self {
        self.degree = degree;
        self
    }

    /// Sets the number of components.
    pub fn components(mut self, components: usize) -> Self {
        self.components = components;
        self
    }

    /// Sets the degree of polynomials the quadrature integrates exactly (in each coordinate on
    /// quadrilaterals and hexahedra); twice the polynomial degree by default, as in PETSc.
    pub fn quadrature_degree(mut self, degree: usize) -> Self {
        self.quadrature = Some(degree);
        self
    }

    /// Constrains every component at the nodes of the mesh group `name` to Dirichlet values. A
    /// component constrained by several groups takes the first.
    pub fn dirichlet(mut self, name: &str) -> Self {
        self.constraints.push(Constraint {
            at: Where::Group(name.to_owned()),
            components: None,
        });
        self
    }

    /// Constrains the given components at the nodes of the mesh group `name`, such as the normal
    /// displacement on a symmetry plane.
    pub fn dirichlet_components(mut self, name: &str, components: &[usize]) -> Self {
        self.constraints.push(Constraint {
            at: Where::Group(name.to_owned()),
            components: Some(components.to_vec()),
        });
        self
    }

    /// Constrains every component at the nodes on the boundary of the mesh, the facets of one
    /// cell, under the name [`BOUNDARY`].
    pub fn dirichlet_boundary(mut self) -> Self {
        self.constraints.push(Constraint {
            at: Where::Boundary,
            components: None,
        });
        self
    }

    /// Adds the natural boundary terms of [`FeModel::boundary`](crate::FeModel::boundary) on the
    /// facets of the mesh group `name`.
    pub fn natural(mut self, name: &str) -> Self {
        self.natural.push(name.to_owned());
        self
    }

    /// Builds the space. Collective.
    ///
    /// # Errors
    ///
    /// - `Unsupported` for degrees other than 1 and 2, meshes that are not 2-D or 3-D, and
    ///   quadrature degrees above 4 on simplices.
    /// - `ArgWrong` if there are no components, a group does not exist, a constrained component
    ///   is out of range, or a natural group does not hold facets.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn build(self) -> Result<Space<'m>> {
        let mesh = self.mesh;
        let dim = mesh.dim();
        ensure!(
            matches!(self.degree, 1 | 2),
            Unsupported,
            "Lagrange spaces of degree 1 and 2 only, not {}",
            self.degree
        );
        ensure!(
            matches!(dim, 2 | 3),
            Unsupported,
            "finite elements on 2-D and 3-D meshes only"
        );
        ensure!(self.components > 0, ArgWrong, "a space needs a component");
        let cell = mesh.cell_type();
        let tensor = !cell.is_simplex();
        let qdeg = self.quadrature.unwrap_or(2 * self.degree);
        let quad = if tensor {
            Quadrature::tensor(dim, qdeg)?
        } else {
            Quadrature::simplex(dim, qdeg)?
        };
        let tab = Tabulation::new(cell, self.degree, &quad);
        let nv = cell.vertices();
        let ncells = mesh.num_cells();
        let nvert = mesh.num_vertices();
        let entities = node_entities(cell, self.degree);

        // Nodes: the vertices, then the nodes of edges (and of faces and cells for Q2), numbered
        // in order of first appearance and keyed by their sorted vertices.
        let mut higher: HashMap<Key, u32> = HashMap::new();
        let (mut hptr, mut hverts) = (vec![0], Vec::new());
        let mut cell_nodes = Vec::with_capacity(ncells * tab.nodes);
        for c in 0..ncells {
            let v = mesh.cell(c);
            cell_nodes.extend(v.iter().map(|&i| i as u32));
            for e in &entities[nv..] {
                let n = higher.len() as u32;
                let h = *higher
                    .entry(key_of(e.iter().map(|&i| v[i] as u32)))
                    .or_insert_with(|| {
                        hverts.extend(e.iter().map(|&i| v[i] as u32));
                        hptr.push(hverts.len());
                        n
                    });
                cell_nodes.push(nvert as u32 + h);
            }
        }
        let nnodes = nvert + higher.len();
        let mut node_coords = vec![0.0; nnodes * dim];
        node_coords[..nvert * dim].copy_from_slice(mesh.coordinates());
        for h in 0..higher.len() {
            let vs = &hverts[hptr[h]..hptr[h + 1]];
            for &v in vs {
                for d in 0..dim {
                    node_coords[(nvert + h) * dim + d] +=
                        mesh.vertex(v as usize)[d] / vs.len() as f64;
                }
            }
        }
        // The nodes of an entity given by its vertices: the vertices, and the edges and the
        // entity itself if they have nodes.
        let entity_nodes = |entity: &[u32]| -> Vec<usize> {
            let mut nodes: Vec<usize> = entity.iter().map(|&v| v as usize).collect();
            for (k, &a) in entity.iter().enumerate() {
                for &b in &entity[k + 1..] {
                    if let Some(&h) = higher.get(&key_of([a, b])) {
                        nodes.push(nvert + h as usize);
                    }
                }
            }
            if entity.len() > 2 {
                if let Some(&h) = higher.get(&key_of(entity.iter().copied())) {
                    nodes.push(nvert + h as usize);
                }
            }
            nodes
        };

        // The constraint of each node's components, by index.
        let nc = self.components;
        let mut group_of = vec![u16::MAX; nnodes * nc];
        let mut comps = vec![false; nc];
        let mut mark = |nodes: &[usize], g: u16, comps: &[bool]| {
            for &n in nodes {
                for (k, _) in comps.iter().enumerate().filter(|(_, c)| **c) {
                    if group_of[n * nc + k] == u16::MAX {
                        group_of[n * nc + k] = g;
                    }
                }
            }
        };
        let facets_of = cell.facets();
        let mut names = Vec::new();
        for (g, constraint) in self.constraints.iter().enumerate() {
            let g = g as u16;
            comps.fill(constraint.components.is_none());
            for &k in constraint.components.iter().flatten() {
                ensure!(
                    k < nc,
                    ArgWrong,
                    "component {k} of a space with {nc} components"
                );
                comps[k] = true;
            }
            match &constraint.at {
                Where::Group(name) => {
                    let Some(group) = mesh.group(name) else {
                        bail!(ArgWrong, "the mesh has no group named {name:?}")
                    };
                    if group.dim() == dim {
                        let per = tab.nodes;
                        for &c in group.members() {
                            let nodes: Vec<usize> = cell_nodes[c as usize * per..][..per]
                                .iter()
                                .map(|&n| n as usize)
                                .collect();
                            mark(&nodes, g, &comps);
                        }
                    } else {
                        for s in group.entities() {
                            let v: Vec<u32> = s.iter().map(|&i| i as u32).collect();
                            mark(&entity_nodes(&v), g, &comps);
                        }
                    }
                    names.push(name.clone());
                }
                Where::Boundary => {
                    let mut count: HashMap<Vec<u32>, u32> = HashMap::new();
                    for c in 0..ncells {
                        let v = mesh.cell(c);
                        for f in &facets_of {
                            let mut f: Vec<u32> = f.iter().map(|&i| v[i] as u32).collect();
                            f.sort_unstable();
                            *count.entry(f).or_insert(0) += 1;
                        }
                    }
                    let mut facets: Vec<_> = count
                        .into_iter()
                        .filter(|&(_, n)| n == 1)
                        .map(|(f, _)| f)
                        .collect();
                    facets.sort_unstable();
                    for f in &facets {
                        mark(&entity_nodes(f), g, &comps);
                    }
                    names.push(BOUNDARY.to_owned());
                }
            }
        }

        // Each node belongs to the owner of its vertex, or for another entity, of its vertex with
        // the lowest global number, which has every cell around the node.
        let gid = |v: u32| mesh.global_vertex(v as usize);
        let lead: Vec<u32> = (0..higher.len())
            .map(|h| {
                *hverts[hptr[h]..hptr[h + 1]]
                    .iter()
                    .min_by_key(|&&v| gid(v))
                    .expect("entities have vertices")
            })
            .collect();
        let owner = |n: usize| {
            mesh.vertex_owner(if n < nvert {
                n
            } else {
                lead[n - nvert] as usize
            })
        };
        let rank = mesh.comm().rank();

        // Owned free values first, node by node; nodes no cell uses get no slots.
        let mut used = vec![false; nnodes];
        for &n in &cell_nodes {
            used[n as usize] = true;
        }
        let (mut slots, mut constrained) = (vec![UNUSED; nnodes * nc], Vec::new());
        let mut free = 0;
        for n in (0..nnodes).filter(|&n| used[n] && owner(n) == rank) {
            for k in 0..nc {
                let i = n * nc + k;
                if group_of[i] == u16::MAX {
                    slots[i] = free;
                    free += 1;
                } else {
                    slots[i] = -1 - constrained.len() as i64;
                    constrained.push((n as u32, k as u16, group_of[i]));
                }
            }
        }
        let layout = Layout::from_local(mesh.comm(), free as usize)?;

        // Other nodes ask their owners for their global numbers, or their constraints, by the
        // sorted global numbers of their vertices.
        let klen = entities.iter().map(Vec::len).max().unwrap_or(1);
        let key = |n: usize| -> Vec<GlobalIndex> {
            let mut k = if n < nvert {
                vec![gid(n as u32)]
            } else {
                let h = n - nvert;
                let mut k: Vec<GlobalIndex> = hverts[hptr[h]..hptr[h + 1]]
                    .iter()
                    .map(|&v| gid(v))
                    .collect();
                k.sort_unstable();
                k
            };
            k.resize(klen, -1);
            k
        };
        let mut asks: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for n in (0..nnodes).filter(|&n| used[n] && owner(n) != rank) {
            asks.entry(owner(n)).or_default().push(n);
        }
        let mut ghosts = Vec::new();
        if mesh.comm().size() > 1 {
            let start = layout.start();
            let owned_higher: HashMap<Vec<GlobalIndex>, usize> = (nvert..nnodes)
                .filter(|&n| owner(n) == rank)
                .map(|n| (key(n), n))
                .collect();
            // Per component: the global number, or -1 - g for constraint g.
            let answers = ask_owners(mesh, &asks, nc, klen, key, |k: &[GlobalIndex], out| {
                let n = if klen == 1 || k[1] < 0 {
                    (k[0] - mesh.vertex_layout().start()) as usize
                } else {
                    owned_higher[k]
                };
                out.extend(slots[n * nc..(n + 1) * nc].iter().map(|&s| match s {
                    0.. => start + s,
                    s => -1 - constrained[(-1 - s) as usize].2 as GlobalIndex,
                }));
            })?;
            let values = asks
                .values()
                .flatten()
                .flat_map(|&n| (0..nc).map(move |k| (n, k)));
            for ((n, k), a) in values.zip(answers) {
                if a >= 0 {
                    slots[n * nc + k] = free + ghosts.len() as i64;
                    ghosts.push(a);
                } else {
                    slots[n * nc + k] = -1 - constrained.len() as i64;
                    constrained.push((n as u32, k as u16, (-1 - a) as u16));
                }
            }
        }
        let sf = Arc::new(Sf::from_global_indices(&layout, &ghosts)?);

        // Per simplex: det J, then J^{-T} row by row. Quadrilaterals and hexahedra compute theirs
        // at each point.
        let stride = if tensor { 0 } else { 1 + dim * dim };
        let mut geometry = Vec::with_capacity(ncells * stride);
        for c in (0..ncells).filter(|_| !tensor) {
            let v = mesh.cell(c);
            let x0 = mesh.vertex(v[0] as usize);
            let j = |i: usize, k: usize| mesh.vertex(v[k + 1] as usize)[i] - x0[i];
            if dim == 2 {
                let det = j(0, 0) * j(1, 1) - j(0, 1) * j(1, 0);
                // J^{-1} = [j11 -j01; -j10 j00] / det, and J^{-T} its transpose.
                geometry.extend([
                    det,
                    j(1, 1) / det,
                    -j(1, 0) / det,
                    -j(0, 1) / det,
                    j(0, 0) / det,
                ]);
            } else {
                let m: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|k| j(i, k)));
                let cof = |i: usize, k: usize| {
                    let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
                    let (c0, c1) = ((k + 1) % 3, (k + 2) % 3);
                    m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
                };
                let det: f64 = (0..3).map(|k| m[0][k] * cof(0, k)).sum();
                // J^{-1}[k][i] = cof(i, k) / det, so J^{-T}[i][k] = cof(i, k) / det.
                geometry.push(det);
                for i in 0..3 {
                    for k in 0..3 {
                        geometry.push(cof(i, k) / det);
                    }
                }
            }
        }
        let (facet_ptr, facets) = self.natural_facets(&geometry)?;
        let facet_quad = if tensor {
            Quadrature::tensor(dim - 1, quad.degree())?
        } else {
            Quadrature::simplex(dim - 1, quad.degree())?
        };
        let on_facet = |f: usize| {
            if tensor {
                facet_quad.on_side(f)
            } else {
                facet_quad.on_facet(f)
            }
        };
        let nfacets = facets_of.len();
        let facet_tabs = (0..nfacets)
            .map(|f| Tabulation::new(cell, self.degree, &on_facet(f)))
            .collect();
        // The multilinear map of quadrilaterals and hexahedra at the points.
        let (geo_tab, geo_facet_tabs) = if tensor {
            let facets = (0..nfacets)
                .map(|f| Tabulation::new(cell, 1, &on_facet(f)))
                .collect();
            (Some(Tabulation::new(cell, 1, &quad)), facets)
        } else {
            (None, Vec::new())
        };
        Ok(Space {
            mesh,
            degree: self.degree,
            components: self.components,
            quad,
            tab,
            cell_nodes,
            node_coords,
            hptr,
            hverts,
            slots,
            constrained,
            names,
            layout,
            owned_free: free as usize,
            ghosts,
            sf,
            geometry,
            geo_tab,
            geo_facet_tabs,
            natural: self.natural,
            facet_quad,
            facet_tabs,
            facet_ptr,
            facets,
        })
    }

    /// The facets of the natural groups on this process's cells, by cell. Each facet belongs to
    /// one cell, and the processes that have the cell integrate it for the rows they own.
    #[track_caller]
    fn natural_facets(&self, geometry: &[f64]) -> Result<(Vec<usize>, Vec<Facet>)> {
        let mesh = self.mesh;
        let (dim, ncells) = (mesh.dim(), mesh.num_cells());
        let tensor = !mesh.cell_type().is_simplex();
        let mut by_cell: Vec<Vec<Facet>> = vec![Vec::new(); ncells];
        if !self.natural.is_empty() {
            let mut cell_of: HashMap<Vec<LocalIndex>, (usize, usize)> = HashMap::new();
            let local = mesh.cell_type().facets();
            for c in 0..ncells {
                let v = mesh.cell(c);
                for (skip, f) in local.iter().enumerate() {
                    let mut f: Vec<LocalIndex> = f.iter().map(|&i| v[i]).collect();
                    f.sort_unstable();
                    cell_of.insert(f, (c, skip));
                }
            }
            let factorial = [1.0, 1.0, 2.0][dim - 1];
            for (g, name) in self.natural.iter().enumerate() {
                let group = match mesh.group(name) {
                    Some(group) if group.dim() + 1 == dim => group,
                    Some(_) => bail!(ArgWrong, "the natural group {name:?} does not hold facets"),
                    None => bail!(ArgWrong, "the mesh has no group named {name:?}"),
                };
                for s in group.entities() {
                    let mut f = s.to_vec();
                    f.sort_unstable();
                    let Some(&(c, skip)) = cell_of.get(&f) else {
                        continue;
                    };
                    if tensor {
                        // The normal and measure vary along the facet: computed at each point.
                        by_cell[c].push(Facet {
                            skip,
                            group: g,
                            scale: 0.0,
                            normal: [0.0; 3],
                        });
                        continue;
                    }
                    // The outward normal is -grad lambda_skip = -J^{-T} grad_ref lambda_skip.
                    let jit = &geometry[c * (1 + dim * dim) + 1..][..dim * dim];
                    let mut normal = [0.0; 3];
                    for d in 0..dim {
                        normal[d] = -(0..dim)
                            .map(|k| {
                                let gref = if skip == 0 {
                                    -1.0
                                } else {
                                    f64::from(k + 1 == skip)
                                };
                                jit[d * dim + k] * gref
                            })
                            .sum::<f64>();
                    }
                    let len = normal.iter().map(|x| x * x).sum::<f64>().sqrt();
                    normal.iter_mut().for_each(|x| *x /= len);
                    by_cell[c].push(Facet {
                        skip,
                        group: g,
                        scale: mesh.simplex_measure(s) * factorial,
                        normal,
                    });
                }
            }
        }
        let mut ptr = vec![0];
        let mut facets = Vec::new();
        for list in by_cell {
            facets.extend(list);
            ptr.push(facets.len());
        }
        Ok((ptr, facets))
    }
}

const UNUSED: i64 = i64::MIN;

/// The sorted vertices of an entity, padded with `u32::MAX`.
type Key = [u32; 8];

fn key_of(vertices: impl IntoIterator<Item = u32>) -> Key {
    let mut k = [u32::MAX; 8];
    for (slot, v) in k.iter_mut().zip(vertices) {
        *slot = v;
    }
    k.sort_unstable();
    k
}

/// Sends the keys of the nodes in `asks`, `klen` values each, to their owners, which reply with
/// `per` values each from `answer`, and returns the replies in the order of `asks`. Collective.
fn ask_owners(
    mesh: &Mesh,
    asks: &BTreeMap<usize, Vec<usize>>,
    per: usize,
    klen: usize,
    key: impl Fn(usize) -> Vec<GlobalIndex>,
    answer: impl Fn(&[GlobalIndex], &mut Vec<GlobalIndex>),
) -> Result<Vec<GlobalIndex>> {
    let comm = mesh.comm();
    let mut counts = vec![0_u64; comm.size()];
    for (&r, nodes) in asks {
        counts[r] = (klen * nodes.len()) as u64;
    }
    let incoming = comm.all_to_all(&counts)?;
    let from: Vec<(usize, usize)> = (0..comm.size())
        .filter(|&r| incoming[r] > 0)
        .map(|r| (r, incoming[r] as usize))
        .collect();
    let sends = asks
        .iter()
        .map(|(&r, nodes)| (r, nodes.iter().flat_map(|&n| key(n)).collect()))
        .collect();
    let asked = comm.exchange(sends, &from)?.wait()?;
    let replies = from
        .iter()
        .zip(asked)
        .map(|(&(r, _), keys)| {
            let mut a = Vec::with_capacity(keys.len() / klen * per);
            for k in keys.chunks_exact(klen) {
                answer(k, &mut a);
            }
            (r, a)
        })
        .collect();
    let back: Vec<(usize, usize)> = asks.iter().map(|(&r, n)| (r, n.len() * per)).collect();
    Ok(comm
        .exchange(replies, &back)?
        .wait()?
        .into_iter()
        .flatten()
        .collect())
}

/// A Lagrange space of degree 1 or 2 on a [`Mesh`] (PETSc's `PetscFE` with a `PetscSection`): P1
/// or P2 on simplices, Q1 or Q2 on quadrilaterals and hexahedra. It holds the nodes of each cell,
/// their degrees of freedom, the Dirichlet constraints, and the quadrature and element geometry
/// of the cell loop.
///
/// The nodes are the vertices, and for degree 2 also the edge midpoints, and on quadrilaterals
/// and hexahedra the centers of a hexahedron's faces and of each cell. Each node has one value
/// per component. Constrained values are left out of the global vector, so a symmetric problem
/// stays symmetric; they come from the model. Facets of natural groups carry boundary terms.
/// Quadrilaterals and hexahedra need not be parallelograms: their geometry is computed at each
/// quadrature point.
///
/// On a distributed mesh, a node belongs to the owner of its vertex, or for another entity, of
/// its vertex with the lowest global number. Each process holds the nodes of its cells, ghost
/// cells included, and gets the values of nodes it does not own from their owners.
#[derive(Clone, Debug)]
pub struct Space<'m> {
    mesh: &'m Mesh,
    degree: usize,
    components: usize,
    quad: Quadrature,
    pub(crate) tab: Tabulation,
    pub(crate) cell_nodes: Vec<u32>,
    node_coords: Vec<f64>,
    // The vertices of each node after the vertices: hverts[hptr[h]..hptr[h + 1]].
    hptr: Vec<usize>,
    hverts: Vec<u32>,
    // Per node and component: the free value, -1 - k for constrained value k, or UNUSED.
    pub(crate) slots: Vec<i64>,
    // Constrained nodes and the index of their constraint.
    pub(crate) constrained: Vec<(u32, u16, u16)>,
    names: Vec<String>,
    layout: Arc<Layout>,
    // Owned free values have slots 0..owned_free, and ghost free values the slots after, whose
    // global numbers are in ghosts.
    pub(crate) owned_free: usize,
    ghosts: Vec<GlobalIndex>,
    sf: Arc<Sf>,
    pub(crate) geometry: Vec<f64>,
    // Quadrilaterals and hexahedra: the multilinear map at the cell and facet points.
    pub(crate) geo_tab: Option<Tabulation>,
    pub(crate) geo_facet_tabs: Vec<Tabulation>,
    natural: Vec<String>,
    pub(crate) facet_quad: Quadrature,
    // Per facet of a cell, the basis at the facet rule's points.
    pub(crate) facet_tabs: Vec<Tabulation>,
    pub(crate) facet_ptr: Vec<usize>,
    pub(crate) facets: Vec<Facet>,
}

impl<'m> Space<'m> {
    /// The mesh.
    pub fn mesh(&self) -> &'m Mesh {
        self.mesh
    }

    /// The dimension of the mesh.
    pub fn dim(&self) -> usize {
        self.mesh.dim()
    }

    /// The polynomial degree.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// The number of components.
    pub fn components(&self) -> usize {
        self.components
    }

    /// The quadrature of the cell loop.
    pub fn quadrature(&self) -> &Quadrature {
        &self.quad
    }

    /// The layout of the global vector: the free degrees of freedom.
    pub fn layout(&self) -> &Arc<Layout> {
        &self.layout
    }

    /// A zero global vector.
    pub fn global_vector<T: Scalar>(&self) -> Vector<T> {
        Vector::new(&self.layout)
    }

    /// The number of nodes on this process, constrained or not, ghost nodes included.
    pub fn num_nodes(&self) -> usize {
        self.slots.len() / self.components
    }

    /// The nodes of each cell.
    pub fn nodes_per_cell(&self) -> usize {
        self.tab.nodes
    }

    /// The nodes of cell `c`: its vertices, then for degree 2 its edges, and on quadrilaterals
    /// and hexahedra a hexahedron's faces and the cell.
    pub fn cell_nodes(&self, c: usize) -> &[u32] {
        let n = self.tab.nodes;
        &self.cell_nodes[c * n..(c + 1) * n]
    }

    /// The position of node `n`.
    pub fn node_position(&self, n: usize) -> &[f64] {
        let d = self.dim();
        &self.node_coords[n * d..(n + 1) * d]
    }

    /// The near-null space for smoothed aggregation: the rigid-body modes (translations and
    /// rotations at the nodes) when the components are as many as the dimensions, as for
    /// elasticity, else the constants of each component. Constrained values are left out.
    /// Collective.
    ///
    /// # Errors
    ///
    /// - `ArgWrong` if the modes are linearly dependent on the free values, as when a component
    ///   is constrained everywhere.
    /// - `Comm` if the communication library fails.
    pub fn near_null_space<T: Scalar>(&self) -> Result<NullSpace<T>> {
        let (nc, dim) = (self.components, self.dim());
        let rigid = nc == dim && dim >= 2;
        let modes = if rigid { dim * (dim + 1) / 2 } else { nc };
        let n = self.owned_free;
        let mut values = vec![vec![T::zero(); n]; modes];
        let owned = 0..n as i64;
        for node in 0..self.num_nodes() {
            let x = self.node_position(node);
            for k in 0..nc {
                let slot = self.slots[node * nc + k];
                if !owned.contains(&slot) {
                    continue;
                }
                let i = slot as usize;
                values[k][i] = T::one();
                if rigid {
                    // Rotations in the planes (0, 1), then (1, 2) and (2, 0) in 3-D.
                    let rotations: &[(usize, usize)] = if dim == 2 {
                        &[(0, 1)]
                    } else {
                        &[(0, 1), (1, 2), (2, 0)]
                    };
                    for (r, &(a, b)) in rotations.iter().enumerate() {
                        let v = if k == a {
                            -x[b]
                        } else if k == b {
                            x[a]
                        } else {
                            0.0
                        };
                        values[dim + r][i] = T::from_f64(v);
                    }
                }
            }
        }
        let vectors = values
            .into_iter()
            .map(|v| Vector::from_vec(&self.layout, v))
            .collect::<Result<_>>()?;
        NullSpace::new(&self.layout, false, vectors)
    }

    /// The names of the constrained groups, in the order given, with [`BOUNDARY`] for the whole
    /// boundary.
    pub fn constraint_names(&self) -> &[String] {
        &self.names
    }

    /// The number of constrained values on this process, ghosts included.
    pub fn num_constrained(&self) -> usize {
        self.constrained.len()
    }

    /// The names of the groups with natural boundary terms, in the order given.
    pub fn natural_names(&self) -> &[String] {
        &self.natural
    }

    /// Sets the free values of `u` to `f` at the nodes, `components` values per node: the
    /// interpolant of `f` (PETSc's `DMProjectFunction` for Lagrange elements).
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `u` does not have the space's layout.
    /// - `Unsupported` if `u` is in a memory space without CPU kernels.
    #[track_caller]
    pub fn interpolate<T: Scalar>(
        &self,
        f: impl Fn(&[f64]) -> Vec<f64>,
        u: &mut Vector<T>,
    ) -> Result<()> {
        ensure!(
            u.layout().same(&self.layout),
            Incompatible,
            "u does not have the space's layout"
        );
        let u = u.cpu_mut()?;
        let nc = self.components;
        let owned = 0..self.owned_free as i64;
        for (n, slots) in self.slots.chunks_exact(nc).enumerate() {
            if slots.iter().any(|s| owned.contains(s)) {
                let v = f(self.node_position(n));
                for (k, &s) in slots.iter().enumerate().filter(|(_, s)| owned.contains(s)) {
                    u[s as usize] = T::from_f64(v[k]);
                }
            }
        }
        Ok(())
    }

    /// Sets `local` to the free values on this process: the values of `u`, then the ghost values
    /// from their owners. Collective.
    pub(crate) fn ghosted<T: Scalar>(&self, u: &[T], local: &mut Vec<T>) -> Result<()> {
        let n = self.owned_free;
        local.resize(n + self.ghosts.len(), T::zero());
        local[..n].copy_from_slice(u);
        self.sf.bcast(u, &mut local[n..])
    }

    /// The star forest from owned free values to the ghost free values.
    pub(crate) fn sf(&self) -> &Arc<Sf> {
        &self.sf
    }

    /// The global numbers of the ghost free values, in slot order.
    pub(crate) fn ghosts(&self) -> &[GlobalIndex] {
        &self.ghosts
    }

    pub(crate) fn cell_stride(&self) -> usize {
        1 + self.dim() * self.dim()
    }

    /// The vertices of the entity of node `n`, for a node that is not a vertex.
    pub(crate) fn node_vertices(&self, n: usize) -> &[u32] {
        let h = n - self.mesh.num_vertices();
        &self.hverts[self.hptr[h]..self.hptr[h + 1]]
    }
}
