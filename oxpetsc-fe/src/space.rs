//! Lagrange spaces on unstructured meshes.

use crate::Quadrature;
use crate::element::{Tabulation, node_entities};
use oxpetsc_core::{GlobalIndex, LocalIndex, Options, Result, Scalar, bail, ensure};
use oxpetsc_dm::Mesh;
use oxpetsc_ksp::NullSpace;
use oxpetsc_vec::{Layout, Sf, Vector};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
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

pub(crate) use oxpetsc_kernel::fe::cell::Facet;
use oxpetsc_kernel::fe::cell::{Tab, Tables};

/// A field of a [`Space`]: consecutive components of one degree, whose owned values are
/// consecutive in the global vector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    /// The name, such as `velocity`; empty for a space built without fields.
    pub name: String,
    /// The components.
    pub components: Range<usize>,
    /// The polynomial degree.
    pub degree: usize,
    /// The field's owned values, local to this process.
    pub values: Range<usize>,
}

/// How a [`Space`] orders its owned nodes (`-fe_reorder`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Reorder {
    /// Reverse Cuthill-McKee over the nodes that share cells: neighbors get nearby numbers, so
    /// matrix products miss the cache less.
    #[default]
    Rcm,
    /// The vertices, then the nodes of edges, faces, and cells, as C PETSc numbers them.
    None,
}

oxpetsc_core::option_choices!(Reorder {
    "rcm" => Reorder::Rcm,
    "none" => Reorder::None,
});

/// How the GPU adds the cells' terms into vectors and matrices (`-fe_device_assembly`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DeviceAssembly {
    /// One launch over the cells in mesh order with atomic adds: fastest, but sums vary in
    /// the last place from run to run.
    #[default]
    Atomic,
    /// One launch per color of cells that share no node: the same sums on every run.
    Colors,
}

oxpetsc_core::option_choices!(DeviceAssembly {
    "atomic" => DeviceAssembly::Atomic,
    "colors" => DeviceAssembly::Colors,
});

/// Builds a [`Space`].
#[derive(Clone, Debug)]
pub struct SpaceBuilder<'m> {
    mesh: &'m Mesh,
    degree: usize,
    components: usize,
    // (name, components, degree)
    fields: Vec<(String, usize, usize)>,
    quadrature: Option<usize>,
    constraints: Vec<Constraint>,
    natural: Vec<String>,
    reorder: Reorder,
    assembly: DeviceAssembly,
}

/// A [`SpaceBuilder`]'s settings without its mesh, to build the same space on other meshes.
#[derive(Clone, Debug)]
pub(crate) struct Spec {
    degree: usize,
    components: usize,
    fields: Vec<(String, usize, usize)>,
    quadrature: Option<usize>,
    constraints: Vec<Constraint>,
    natural: Vec<String>,
    reorder: Reorder,
    assembly: DeviceAssembly,
}

impl Spec {
    /// Builds the space on `mesh`. Collective.
    #[track_caller]
    pub(crate) fn build<'m>(&self, mesh: &'m Mesh) -> Result<Space<'m>> {
        SpaceBuilder {
            mesh,
            degree: self.degree,
            components: self.components,
            fields: self.fields.clone(),
            quadrature: self.quadrature,
            constraints: self.constraints.clone(),
            natural: self.natural.clone(),
            reorder: self.reorder,
            assembly: self.assembly,
        }
        .build()
    }
}

impl<'m> SpaceBuilder<'m> {
    /// Starts a scalar P1 space on `mesh`.
    pub fn new(mesh: &'m Mesh) -> Self {
        SpaceBuilder {
            mesh,
            degree: 1,
            components: 1,
            fields: Vec::new(),
            quadrature: None,
            constraints: Vec::new(),
            natural: Vec::new(),
            reorder: Reorder::default(),
            assembly: DeviceAssembly::default(),
        }
    }

    /// Sets the order of the owned nodes; reverse Cuthill-McKee by default.
    pub fn reorder(mut self, reorder: Reorder) -> Self {
        self.reorder = reorder;
        self
    }

    /// Sets how the GPU assembles; atomic adds in one launch by default.
    pub fn device_assembly(mut self, assembly: DeviceAssembly) -> Self {
        self.assembly = assembly;
        self
    }

    /// Takes the settings the options give: `-fe_reorder` and `-fe_device_assembly`.
    ///
    /// # Errors
    ///
    /// `Options` if an option is invalid.
    #[track_caller]
    pub fn from_options(mut self, options: &Options) -> Result<Self> {
        options.section("Finite element spaces");
        self.reorder = options.read("fe_reorder", self.reorder, "order of the owned nodes")?;
        self.assembly = options.read(
            "fe_device_assembly",
            self.assembly,
            "GPU assembly: atomic adds, or colors for the same sums on every run",
        )?;
        Ok(self)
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

    /// Adds a field of `components` components of `degree`, 1 or 2, such as the velocity and
    /// the pressure of Taylor-Hood elements (P2-P1, Q2-Q1). A space with fields takes its
    /// components from them, in order, and its degree is their highest; it numbers its owned
    /// values field by field.
    pub fn field(mut self, name: &str, components: usize, degree: usize) -> Self {
        self.fields.push((name.to_owned(), components, degree));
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

    /// Constrains the given components at the nodes on the boundary of the mesh, such as the
    /// velocity of Stokes flow, under the name [`BOUNDARY`].
    pub fn dirichlet_boundary_components(mut self, components: &[usize]) -> Self {
        self.constraints.push(Constraint {
            at: Where::Boundary,
            components: Some(components.to_vec()),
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
    pub fn build(mut self) -> Result<Space<'m>> {
        let mesh = self.mesh;
        let dim = mesh.dim();
        if self.fields.is_empty() {
            self.fields
                .push((String::new(), self.components, self.degree));
        }
        for (name, nc, degree) in &self.fields {
            ensure!(
                matches!(degree, 1 | 2),
                Unsupported,
                "Lagrange spaces of degree 1 and 2 only, not {degree}"
            );
            ensure!(*nc > 0, ArgWrong, "the field {name:?} has no components");
        }
        self.components = self.fields.iter().map(|f| f.1).sum();
        self.degree = self.fields.iter().map(|f| f.2).max().expect("a field");
        // Per component: whether its degree is below the space's.
        let low: Vec<bool> = self
            .fields
            .iter()
            .flat_map(|&(_, nc, degree)| std::iter::repeat_n(degree < self.degree, nc))
            .collect();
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

        // Each node belongs to the owner of its vertex, or for another entity, of one of its
        // vertices (`Mesh::entity_owner`), which has every cell around the node.
        let gid = |v: u32| mesh.global_vertex(v as usize);
        let lead: Vec<usize> = (0..higher.len())
            .map(|h| {
                let e: Vec<LocalIndex> = hverts[hptr[h]..hptr[h + 1]]
                    .iter()
                    .map(|&v| v as LocalIndex)
                    .collect();
                mesh.entity_owner(&e)
            })
            .collect();
        let owner = |n: usize| {
            if n < nvert {
                mesh.vertex_owner(n)
            } else {
                lead[n - nvert]
            }
        };
        let rank = mesh.comm().rank();

        // Owned free values first, field by field and node by node; nodes no cell uses get no
        // slots, and neither do components of lower degree at nodes other than vertices.
        let mut used = vec![false; nnodes];
        for &n in &cell_nodes {
            used[n as usize] = true;
        }
        let has = |n: usize, k: usize| used[n] && (n < nvert || !low[k]);
        let owned_nodes: Vec<usize> = match self.reorder {
            Reorder::Rcm => rcm_order(nnodes, &cell_nodes, tab.nodes, |n| {
                used[n] && owner(n) == rank
            }),
            Reorder::None => (0..nnodes).filter(|&n| owner(n) == rank).collect(),
        };
        let (mut slots, mut constrained) = (vec![UNUSED; nnodes * nc], Vec::new());
        let mut free = 0;
        let mut fields = Vec::new();
        let mut first = 0;
        for (name, fnc, degree) in &self.fields {
            let (components, start) = (first..first + fnc, free as usize);
            first += fnc;
            for &n in &owned_nodes {
                for k in components.clone().filter(|&k| has(n, k)) {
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
            fields.push(Field {
                name: name.clone(),
                components,
                degree: *degree,
                values: start..free as usize,
            });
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
                    UNUSED => GlobalIndex::MIN,
                    s => -1 - constrained[(-1 - s) as usize].2 as GlobalIndex,
                }));
            })?;
            let values = asks
                .values()
                .flatten()
                .flat_map(|&n| (0..nc).map(move |k| (n, k)));
            for ((n, k), a) in values.zip(answers) {
                if a == GlobalIndex::MIN {
                    continue;
                } else if a >= 0 {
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
        let facet_tab = Tabulation::concat(
            (0..nfacets).map(|f| Tabulation::new(cell, self.degree, &on_facet(f))),
        );
        // The multilinear map of quadrilaterals and hexahedra at the points.
        let (geo_tab, geo_facet_tab) = if tensor {
            let facets =
                Tabulation::concat((0..nfacets).map(|f| Tabulation::new(cell, 1, &on_facet(f))));
            (Some(Tabulation::new(cell, 1, &quad)), facets)
        } else {
            (None, Tabulation::concat(std::iter::empty()))
        };
        let mixed = low.iter().any(|&l| l);
        let spec = Spec {
            degree: self.degree,
            components: self.components,
            fields: self.fields.clone(),
            quadrature: self.quadrature,
            constraints: self.constraints.clone(),
            natural: self.natural.clone(),
            reorder: self.reorder,
            assembly: self.assembly,
        };
        Ok(Space {
            mesh,
            spec,
            degree: self.degree,
            components: self.components,
            fields,
            low,
            mixed,
            entities,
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
            geo_facet_tab,
            natural: self.natural,
            facet_quad,
            facet_tab,
            facet_ptr,
            facets,
        })
    }

    /// The facets of the natural groups on this process's cells, by cell. Each facet belongs to
    /// one cell, and the processes that have the cell integrate it for the rows they own.
    #[track_caller]
    fn natural_facets(&self, geometry: &[f64]) -> Result<(Vec<u32>, Vec<Facet>)> {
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
                            skip: skip as u32,
                            group: g as u32,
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
                        skip: skip as u32,
                        group: g as u32,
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
            ptr.push(facets.len() as u32);
        }
        Ok((ptr, facets))
    }
}

const UNUSED: i64 = i64::MIN;

/// The sorted vertices of an entity, padded with `u32::MAX`.
type Key = [u32; 8];

/// The nodes that `keep` accepts in reverse Cuthill-McKee order, over the graph whose edges join
/// nodes of a cell; `per` nodes per cell. Each component starts from the far end of a search
/// from its first node, and neighbors go in order of their number of cells.
fn rcm_order(
    nnodes: usize,
    cell_nodes: &[u32],
    per: usize,
    keep: impl Fn(usize) -> bool,
) -> Vec<usize> {
    // The cells around each node.
    let mut ptr = vec![0; nnodes + 1];
    for &n in cell_nodes {
        ptr[n as usize + 1] += 1;
    }
    for i in 0..nnodes {
        ptr[i + 1] += ptr[i];
    }
    let mut cells = vec![0; cell_nodes.len()];
    let mut fill = ptr.clone();
    for (i, &n) in cell_nodes.iter().enumerate() {
        cells[fill[n as usize]] = i / per;
        fill[n as usize] += 1;
    }
    let ncells = |n: usize| ptr[n + 1] - ptr[n];
    // Searches mark nodes with their stamp; placed nodes stay marked PLACED.
    const PLACED: u32 = u32::MAX;
    let mut mark = vec![0; nnodes];
    let mut stamp = 0;
    let mut order = Vec::new();
    // Cuthill-McKee from `start` into `out`, which keeps the nodes only if `place`; returns the
    // last node.
    let mut search = |start: usize, place: bool, mark: &mut [u32], out: &mut Vec<usize>| {
        stamp += 1;
        let tag = if place { PLACED } else { stamp };
        let first = out.len();
        mark[start] = tag;
        out.push(start);
        let mut head = first;
        while head < out.len() {
            let u = out[head];
            head += 1;
            let level = out.len();
            for &c in &cells[ptr[u]..ptr[u + 1]] {
                for &v in &cell_nodes[c * per..][..per] {
                    let v = v as usize;
                    if mark[v] != tag && mark[v] != PLACED && keep(v) {
                        mark[v] = tag;
                        out.push(v);
                    }
                }
            }
            out[level..].sort_unstable_by_key(|&v| (ncells(v), v));
        }
        let last = out[out.len() - 1];
        if !place {
            out.truncate(first);
        }
        last
    };
    let mut scratch = Vec::new();
    for n in 0..nnodes {
        if mark[n] == PLACED || !keep(n) {
            continue;
        }
        let far = search(n, false, &mut mark, &mut scratch);
        search(far, true, &mut mark, &mut order);
    }
    order.reverse();
    order
}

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
/// one of its vertices ([`Mesh::entity_owner`]). Each process holds the nodes of its cells, ghost
/// cells included, and gets the values of nodes it does not own from their owners.
#[derive(Clone, Debug)]
pub struct Space<'m> {
    mesh: &'m Mesh,
    degree: usize,
    components: usize,
    fields: Vec<Field>,
    // Per component: whether its degree is below the space's, and whether any is.
    pub(crate) low: Vec<bool>,
    pub(crate) mixed: bool,
    pub(crate) spec: Spec,
    // The local vertices of the entity of each node of a cell.
    pub(crate) entities: Vec<Vec<usize>>,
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
    pub(crate) geo_facet_tab: Tabulation,
    natural: Vec<String>,
    pub(crate) facet_quad: Quadrature,
    // The basis at the facet rule's points on each local facet, facet after facet.
    pub(crate) facet_tab: Tabulation,
    pub(crate) facet_ptr: Vec<u32>,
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

    /// How the GPU assembles.
    pub fn device_assembly(&self) -> DeviceAssembly {
        self.spec.assembly
    }

    /// The polynomial degree, the highest of the fields'.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// The fields: one unnamed field for a space built without fields.
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    /// Field splits over the fields, with the constants as null space of those in `constant`,
    /// or `None` for one field.
    pub(crate) fn splits(&self, constant: &[String]) -> Option<Vec<oxpetsc_ksp::Split>> {
        (self.fields.len() > 1).then(|| {
            let split = |f: &Field| {
                let s = oxpetsc_ksp::Split::new(&f.name, f.values.clone().collect());
                match constant.contains(&f.name) {
                    true => s.with_constant_null_space(),
                    false => s,
                }
            };
            self.fields.iter().map(split).collect()
        })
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

    /// The constants on the field `name`, zero on the others, as for the pressure of Stokes
    /// flow with velocity conditions on the whole boundary. Collective.
    ///
    /// # Errors
    ///
    /// - `ArgWrong` if the space has no field `name`, or it is constrained everywhere.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn field_constants<T: Scalar>(&self, name: &str) -> Result<NullSpace<T>> {
        let Some(f) = self.fields.iter().find(|f| f.name == name) else {
            bail!(ArgWrong, "the space has no field named {name:?}")
        };
        let mut v = vec![T::zero(); self.owned_free];
        v[f.values.clone()].fill(T::one());
        let v = Vector::from_vec(&self.layout, v)?;
        NullSpace::new(&self.layout, false, vec![v])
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
    /// `Incompatible` if `u` does not have the space's layout.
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
        let mut u = u.host_view_mut();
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
    pub(crate) fn is_low(&self, k: usize) -> bool {
        self.low[k]
    }

    pub(crate) fn sf(&self) -> &Arc<Sf> {
        &self.sf
    }

    /// The global numbers of the ghost free values, in slot order.
    pub(crate) fn ghosts(&self) -> &[GlobalIndex] {
        &self.ghosts
    }

    /// The tables the cell loops read.
    #[inline(always)]
    pub(crate) fn tables(&self) -> Tables<'_> {
        fn tab(t: &Tabulation) -> Tab<'_> {
            Tab {
                values: &t.values,
                grads: &t.grads,
            }
        }
        Tables {
            nodes: self.tab.nodes,
            verts: self.mesh.cell_type().vertices(),
            cells: self.mesh.cells(),
            coords: self.mesh.coordinates(),
            weights: self.quad.weights(),
            bary: self.quad.barycentrics(),
            tab: tab(&self.tab),
            geometry: &self.geometry,
            geo: self.geo_tab.as_ref().map(tab),
            facet_weights: self.facet_quad.weights(),
            facet_bary: self.facet_quad.barycentrics(),
            facet_tab: tab(&self.facet_tab),
            geo_facet_tab: tab(&self.geo_facet_tab),
            facet_ptr: &self.facet_ptr,
            facets: &self.facets,
        }
    }

    /// The vertices of the entity of node `n`, for a node that is not a vertex.
    pub(crate) fn node_vertices(&self, n: usize) -> &[u32] {
        let h = n - self.mesh.num_vertices();
        &self.hverts[self.hptr[h]..self.hptr[h + 1]]
    }

    /// Sets the values `ue` of cell `c`, node by node, from `value` at the free and
    /// constrained slots, zero where unused, and embeds the components of lower degree
    /// ([`Space::embed`]).
    #[inline(always)]
    pub(crate) fn cell_values<S: Scalar>(
        &self,
        c: usize,
        mut value: impl FnMut(i64) -> S,
        ue: &mut [S],
    ) {
        let nc = self.components;
        for (i, &n) in self.cell_nodes(c).iter().enumerate() {
            for k in 0..nc {
                let slot = self.slots[n as usize * nc + k];
                ue[i * nc + k] = if slot == UNUSED {
                    S::zero()
                } else {
                    value(slot)
                };
            }
        }
        self.embed(ue);
    }

    /// The nodes of a cell other than vertices, with the local vertices of their entities, and
    /// the components of lower degree: empty unless the space mixes degrees.
    #[inline(always)]
    fn lowered(&self) -> impl Iterator<Item = (usize, &[usize], usize)> + '_ {
        let nv = self.mesh.cell_type().vertices();
        let nodes = if self.mixed { self.tab.nodes } else { nv };
        (nv..nodes).flat_map(move |i| {
            let e = &self.entities[i][..];
            (0..self.components)
                .filter(|&k| self.low[k])
                .map(move |k| (i, e, k))
        })
    }

    /// Sets the cell values `ue` of the components of lower degree at the nodes other than
    /// vertices to the means of the values at the vertices of their entities: their
    /// interpolant in the space's degree, since a node lies at its entity's mean.
    #[inline(always)]
    pub(crate) fn embed<S: Scalar>(&self, ue: &mut [S]) {
        let nc = self.components;
        for (i, e, k) in self.lowered() {
            let w = S::from_f64(1.0 / e.len() as f64);
            ue[i * nc + k] = e.iter().map(|&v| ue[v * nc + k]).sum::<S>() * w;
        }
    }

    /// The transpose of [`Space::embed`] on the cell vector `re`: moves the entries of the
    /// components of lower degree at the nodes other than vertices to the vertices.
    #[inline(always)]
    pub(crate) fn fold<S: Scalar>(&self, re: &mut [S]) {
        let nc = self.components;
        for (i, e, k) in self.lowered() {
            let r = std::mem::replace(&mut re[i * nc + k], S::zero());
            let w = r * S::from_f64(1.0 / e.len() as f64);
            for &v in e {
                re[v * nc + k] += w;
            }
        }
    }

    /// `E^T K E` for the cell matrix `ke` (row by row) and the embedding `E` of
    /// [`Space::embed`].
    pub(crate) fn fold_matrix<S: Scalar>(&self, ke: &mut [S]) {
        if !self.mixed {
            return;
        }
        let nc = self.components;
        let n = self.tab.nodes * nc;
        for row in ke.chunks_exact_mut(n) {
            self.fold(row);
        }
        for (i, e, k) in self.lowered() {
            let r = i * nc + k;
            let w = S::from_f64(1.0 / e.len() as f64);
            for col in 0..n {
                let x = std::mem::replace(&mut ke[r * n + col], S::zero()) * w;
                for &v in e {
                    ke[(v * nc + k) * n + col] += x;
                }
            }
        }
    }

    /// The values at every node on this process, `components` per node, from `value` at the
    /// free and constrained slots; components of lower degree take the means of their values
    /// at the vertices of the entity of a node other than a vertex, and unused values are zero.
    pub(crate) fn nodal<S: Scalar>(&self, value: impl Fn(i64) -> S) -> Vec<S> {
        let nc = self.components;
        let mut out: Vec<S> = self
            .slots
            .iter()
            .map(|&s| if s == UNUSED { S::zero() } else { value(s) })
            .collect();
        if self.mixed {
            for n in self.mesh.num_vertices()..self.num_nodes() {
                let vs = self.node_vertices(n);
                let w = S::from_f64(1.0 / vs.len() as f64);
                for k in (0..nc).filter(|&k| self.low[k]) {
                    out[n * nc + k] = vs.iter().map(|&v| out[v as usize * nc + k]).sum::<S>() * w;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{Options, SpaceBuilder};

    /// Keeps `options.md` in step with the options spaces read. Run with `OXPETSC_BLESS=1` to
    /// rewrite it.
    #[test]
    fn options_table_is_current() {
        let options = Options::new();
        let mesh = crate::testmesh::cube(2, 1);
        SpaceBuilder::new(&mesh).from_options(&options).unwrap();
        let table = options.table(&["Finite element spaces"]);
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/options.md");
        if std::env::var_os("OXPETSC_BLESS").is_some() {
            std::fs::write(path, &table).unwrap();
        }
        let current = std::fs::read_to_string(path).unwrap_or_default();
        assert!(
            current == table,
            "options.md is out of date; run with OXPETSC_BLESS=1"
        );
    }

    use super::rcm_order;

    #[test]
    fn rcm_recovers_a_shuffled_path() {
        // A path of 2-node cells whose nodes are numbered out of order; node 5 is left out.
        let n = 11;
        let label: Vec<u32> = (0..n as u32).map(|i| (i * 7) % n as u32).collect();
        let cells: Vec<u32> = (0..n - 1).flat_map(|i| [label[i], label[i + 1]]).collect();
        let order = rcm_order(n, &cells, 2, |v| v != 5);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).filter(|&v| v != 5).collect::<Vec<_>>());
        // Neighbors along each piece of the path get consecutive positions.
        let mut pos = vec![usize::MAX; n];
        for (p, &v) in order.iter().enumerate() {
            pos[v] = p;
        }
        for c in cells.chunks(2) {
            let (a, b) = (c[0] as usize, c[1] as usize);
            if a != 5 && b != 5 {
                assert_eq!(pos[a].abs_diff(pos[b]), 1);
            }
        }
    }
}
