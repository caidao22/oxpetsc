//! Lagrange spaces on unstructured meshes.

use crate::Quadrature;
use crate::element::{Tabulation, local_edges};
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

/// A boundary facet with natural terms: its cell, the vertex it is opposite, its group, the
/// factor from reference to physical facet measure, and the outward unit normal.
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

    /// Sets the polynomial degree, 1 or 2.
    pub fn degree(mut self, degree: usize) -> Self {
        self.degree = degree;
        self
    }

    /// Sets the number of components.
    pub fn components(mut self, components: usize) -> Self {
        self.components = components;
        self
    }

    /// Sets the degree of polynomials the quadrature integrates exactly; twice the polynomial
    /// degree by default, as in PETSc.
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
    ///   quadrature degrees above 4.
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
        let quad = Quadrature::simplex(dim, self.quadrature.unwrap_or(2 * self.degree))?;
        let tab = Tabulation::lagrange(self.degree, &quad);
        let nv = dim + 1;
        let ncells = mesh.num_cells();
        let nvert = mesh.num_vertices();

        // Nodes: the vertices, then for P2 the edges, numbered in order of first appearance.
        let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
        let mut cell_nodes = Vec::with_capacity(ncells * tab.nodes);
        let key = |a: LocalIndex, b: LocalIndex| (a.min(b) as u32, a.max(b) as u32);
        for c in 0..ncells {
            let v = mesh.cell(c);
            cell_nodes.extend(v.iter().map(|&i| i as u32));
            if self.degree == 2 {
                for &(i, j) in local_edges(nv) {
                    let n = edges.len() as u32;
                    let e = *edges.entry(key(v[i], v[j])).or_insert(n);
                    cell_nodes.push(nvert as u32 + e);
                }
            }
        }
        let nnodes = nvert + edges.len();
        let mut node_coords = vec![0.0; nnodes * dim];
        node_coords[..nvert * dim].copy_from_slice(mesh.coordinates());
        for (&(a, b), &e) in &edges {
            for d in 0..dim {
                node_coords[(nvert + e as usize) * dim + d] =
                    0.5 * (mesh.vertex(a as usize)[d] + mesh.vertex(b as usize)[d]);
            }
        }

        // The constraint of each node's components, by index.
        let nc = self.components;
        let mut group_of = vec![u16::MAX; nnodes * nc];
        let mut comps = vec![false; nc];
        let mut mark = |entity: &[u32], g: u16, comps: &[bool]| {
            let mut set = |n: usize| {
                for (k, _) in comps.iter().enumerate().filter(|(_, c)| **c) {
                    if group_of[n * nc + k] == u16::MAX {
                        group_of[n * nc + k] = g;
                    }
                }
            };
            for &v in entity {
                set(v as usize);
            }
            for (k, &a) in entity.iter().enumerate() {
                for &b in &entity[k + 1..] {
                    if let Some(&e) = edges.get(&key(a as LocalIndex, b as LocalIndex)) {
                        set(nvert + e as usize);
                    }
                }
            }
        };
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
                        for &c in group.members() {
                            let v: Vec<u32> =
                                mesh.cell(c as usize).iter().map(|&i| i as u32).collect();
                            mark(&v, g, &comps);
                        }
                    } else {
                        for s in group.simplices() {
                            let v: Vec<u32> = s.iter().map(|&i| i as u32).collect();
                            mark(&v, g, &comps);
                        }
                    }
                    names.push(name.clone());
                }
                Where::Boundary => {
                    let mut count: HashMap<Vec<u32>, u32> = HashMap::new();
                    for c in 0..ncells {
                        let v = mesh.cell(c);
                        for skip in 0..nv {
                            let mut f: Vec<u32> = (0..nv)
                                .filter(|&i| i != skip)
                                .map(|i| v[i] as u32)
                                .collect();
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
                        mark(f, g, &comps);
                    }
                    names.push(BOUNDARY.to_owned());
                }
            }
        }

        // Each node belongs to the owner of its vertex, or for an edge, of the vertex with the
        // lower global number, which has every cell around the node.
        let gid = |v: u32| mesh.global_vertex(v as usize);
        let mut edge_of = vec![(0, 0); edges.len()];
        for (&(a, b), &e) in &edges {
            edge_of[e as usize] = if gid(a) < gid(b) { (a, b) } else { (b, a) };
        }
        let owner = |n: usize| {
            mesh.vertex_owner(if n < nvert {
                n
            } else {
                edge_of[n - nvert].0 as usize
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

        // Other nodes ask their owners for their global numbers, or their constraints.
        let key = |n: usize| -> [GlobalIndex; 2] {
            if n < nvert {
                [gid(n as u32), -1]
            } else {
                let (a, b) = edge_of[n - nvert];
                [gid(a), gid(b)]
            }
        };
        let mut asks: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for n in (0..nnodes).filter(|&n| used[n] && owner(n) != rank) {
            asks.entry(owner(n)).or_default().push(n);
        }
        let mut ghosts = Vec::new();
        if mesh.comm().size() > 1 {
            let start = layout.start();
            let owned_edges: HashMap<(GlobalIndex, GlobalIndex), usize> = edge_of
                .iter()
                .enumerate()
                .map(|(e, &(a, b))| ((gid(a), gid(b)), nvert + e))
                .filter(|&(_, n)| owner(n) == rank)
                .collect();
            // Per component: the global number, or -1 - g for constraint g.
            let answers = ask_owners(mesh, &asks, nc, key, |k: [GlobalIndex; 2], out| {
                let n = if k[1] < 0 {
                    (k[0] - mesh.vertex_layout().start()) as usize
                } else {
                    owned_edges[&(k[0], k[1])]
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

        // Per cell: det J, then J^{-T} row by row.
        let stride = 1 + dim * dim;
        let mut geometry = Vec::with_capacity(ncells * stride);
        for c in 0..ncells {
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
        let facet_quad = Quadrature::simplex(dim - 1, quad.degree())?;
        let facet_tabs = (0..nv)
            .map(|skip| Tabulation::lagrange(self.degree, &facet_quad.on_facet(skip)))
            .collect();
        Ok(Space {
            mesh,
            degree: self.degree,
            components: self.components,
            quad,
            tab,
            cell_nodes,
            node_coords,
            slots,
            constrained,
            names,
            layout,
            owned_free: free as usize,
            ghosts,
            sf,
            geometry,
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
        let mut by_cell: Vec<Vec<Facet>> = vec![Vec::new(); ncells];
        if !self.natural.is_empty() {
            let mut cell_of: HashMap<Vec<LocalIndex>, (usize, usize)> = HashMap::new();
            for c in 0..ncells {
                let v = mesh.cell(c);
                for skip in 0..=dim {
                    let mut f: Vec<LocalIndex> =
                        (0..=dim).filter(|&i| i != skip).map(|i| v[i]).collect();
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
                for s in group.simplices() {
                    let mut f = s.to_vec();
                    f.sort_unstable();
                    let Some(&(c, skip)) = cell_of.get(&f) else {
                        continue;
                    };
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

/// Sends the keys of the nodes in `asks` to their owners, which reply with `per` values each
/// from `answer`, and returns the replies in the order of `asks`. Collective.
fn ask_owners(
    mesh: &Mesh,
    asks: &BTreeMap<usize, Vec<usize>>,
    per: usize,
    key: impl Fn(usize) -> [GlobalIndex; 2],
    answer: impl Fn([GlobalIndex; 2], &mut Vec<GlobalIndex>),
) -> Result<Vec<GlobalIndex>> {
    let comm = mesh.comm();
    let mut counts = vec![0_u64; comm.size()];
    for (&r, nodes) in asks {
        counts[r] = 2 * nodes.len() as u64;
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
            let mut a = Vec::with_capacity(keys.len() / 2 * per);
            for k in keys.chunks_exact(2) {
                answer([k[0], k[1]], &mut a);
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

/// A P1 or P2 Lagrange space on a [`Mesh`] (PETSc's `PetscFE` with a `PetscSection`): the nodes
/// of each cell, their degrees of freedom, the Dirichlet constraints, and the quadrature and
/// element geometry of the cell loop.
///
/// The nodes are the vertices, and for P2 also the edge midpoints. Each node has one value per
/// component. Constrained values are left out of the global vector, so a symmetric problem stays
/// symmetric; they come from the model. Facets of natural groups carry boundary terms.
///
/// On a distributed mesh, a node belongs to the owner of its vertex, or for an edge, of its vertex
/// with the lower global number. Each process holds the nodes of its cells, ghost cells
/// included, and gets the values of nodes it does not own from their owners.
#[derive(Clone, Debug)]
pub struct Space<'m> {
    mesh: &'m Mesh,
    degree: usize,
    components: usize,
    quad: Quadrature,
    pub(crate) tab: Tabulation,
    pub(crate) cell_nodes: Vec<u32>,
    node_coords: Vec<f64>,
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

    /// The nodes of cell `c`: its vertices, then for P2 its edges.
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
}
