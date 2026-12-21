//! Unstructured meshes of simplices, quadrilaterals, or hexahedra.

use oxpetsc_core::{Comm, GlobalIndex, LocalIndex, Result, bail, ensure};
use oxpetsc_vec::Layout;
use std::path::Path;
use std::sync::Arc;

/// The shape of a mesh entity. A mesh has one cell type (design decision 12).
///
/// Quadrilaterals and hexahedra number their vertices as Gmsh and VTK do: a quadrilateral
/// counterclockwise from the corner `(0, 0)` of the reference square `[0, 1]^2`, and a hexahedron
/// its bottom face `z = 0` that way, then the top face `z = 1` above it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellType {
    /// A vertex.
    Point,
    /// A segment, 2 vertices.
    Segment,
    /// A triangle, 3 vertices.
    Triangle,
    /// A tetrahedron, 4 vertices.
    Tetrahedron,
    /// A quadrilateral, 4 vertices.
    Quadrilateral,
    /// A hexahedron, 8 vertices.
    Hexahedron,
}

/// The local vertex of each corner of the reference square or cube, by the corner's bits
/// `x + 2 y + 4 z`.
pub const TENSOR_CORNERS: [usize; 8] = [0, 1, 3, 2, 4, 5, 7, 6];

impl CellType {
    /// The simplex of dimension `dim`.
    ///
    /// # Errors
    ///
    /// `OutOfRange` if `dim` is above 3.
    #[track_caller]
    pub fn simplex(dim: usize) -> Result<CellType> {
        Ok(match dim {
            0 => CellType::Point,
            1 => CellType::Segment,
            2 => CellType::Triangle,
            3 => CellType::Tetrahedron,
            _ => bail!(OutOfRange, "no simplex of dimension {dim}"),
        })
    }

    /// The quadrilateral or hexahedron of dimension `dim`, 2 or 3.
    ///
    /// # Errors
    ///
    /// `OutOfRange` for other dimensions.
    #[track_caller]
    pub fn tensor(dim: usize) -> Result<CellType> {
        Ok(match dim {
            2 => CellType::Quadrilateral,
            3 => CellType::Hexahedron,
            _ => bail!(
                OutOfRange,
                "no quadrilateral or hexahedron of dimension {dim}"
            ),
        })
    }

    /// The topological dimension.
    pub fn dim(self) -> usize {
        match self {
            CellType::Point => 0,
            CellType::Segment => 1,
            CellType::Triangle | CellType::Quadrilateral => 2,
            CellType::Tetrahedron | CellType::Hexahedron => 3,
        }
    }

    /// The number of vertices.
    pub fn vertices(self) -> usize {
        match self {
            CellType::Quadrilateral => 4,
            CellType::Hexahedron => 8,
            _ => self.dim() + 1,
        }
    }

    /// Whether the cell is a simplex (a point, segment, triangle, or tetrahedron).
    pub fn is_simplex(self) -> bool {
        !matches!(self, CellType::Quadrilateral | CellType::Hexahedron)
    }

    /// The number of vertices of the entities of dimension `dim` in a mesh of these cells:
    /// `dim + 1` for simplices, `2^dim` for quadrilaterals and hexahedra.
    pub fn entity_vertices(self, dim: usize) -> usize {
        if self.is_simplex() { dim + 1 } else { 1 << dim }
    }

    /// The facets of the cell, each as its local vertices: for a simplex, facet `i` is opposite
    /// vertex `i`; for a quadrilateral or hexahedron, facet `2 a + s` is the side where reference
    /// coordinate `a` equals `s`, its vertices in the order of [`TENSOR_CORNERS`].
    pub fn facets(self) -> Vec<Vec<usize>> {
        let (dim, nv) = (self.dim(), self.vertices());
        if self.is_simplex() {
            return (0..nv)
                .map(|skip| (0..nv).filter(|&i| i != skip).collect())
                .collect();
        }
        (0..2 * dim)
            .map(|f| {
                let (axis, side) = (f / 2, f % 2);
                (0..1 << dim)
                    .filter(|b| (b >> axis) & 1 == side)
                    .map(|b| TENSOR_CORNERS[b])
                    .collect()
            })
            .collect()
    }

    /// The edges of the cell as pairs of local vertices: for a simplex in lexicographic order,
    /// for a quadrilateral or hexahedron along each reference axis in turn, by corner bits.
    pub fn edges(self) -> Vec<(usize, usize)> {
        let (dim, nv) = (self.dim(), self.vertices());
        if self.is_simplex() {
            return (0..nv)
                .flat_map(|i| (i + 1..nv).map(move |j| (i, j)))
                .collect();
        }
        let mut edges = Vec::new();
        for axis in 0..dim {
            for b in (0..1usize << dim).filter(|b| (b >> axis) & 1 == 0) {
                edges.push((TENSOR_CORNERS[b], TENSOR_CORNERS[b | 1 << axis]));
            }
        }
        edges
    }

    /// The code of the cell type in [`Mesh::share_header`].
    fn code(self) -> i64 {
        match self {
            CellType::Point => 0,
            CellType::Segment => 1,
            CellType::Triangle => 2,
            CellType::Tetrahedron => 3,
            CellType::Quadrilateral => 4,
            CellType::Hexahedron => 5,
        }
    }

    fn from_code(code: i64) -> Result<CellType> {
        Ok(match code {
            0 => CellType::Point,
            1 => CellType::Segment,
            2 => CellType::Triangle,
            3 => CellType::Tetrahedron,
            4 => CellType::Quadrilateral,
            5 => CellType::Hexahedron,
            _ => bail!(ArgWrong, "no cell type with code {code}"),
        })
    }
}

/// Mesh entities with the same tag: a Gmsh physical group, such as a boundary region with a
/// boundary condition or a region of cells with one material.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    name: Option<String>,
    tag: i32,
    dim: usize,
    // Vertices per entity, set by the mesh from its cell type.
    pub(crate) per: usize,
    members: Vec<LocalIndex>,
}

impl Group {
    /// Creates a group of entities of dimension `dim`. For cells (`dim` equal to the mesh
    /// dimension), `members` are cell indices. Otherwise they are the vertices of each entity:
    /// `dim + 1` in a mesh of simplices, `2^dim` in a mesh of quadrilaterals or hexahedra, in
    /// the cells' vertex order.
    pub fn new(name: Option<String>, tag: i32, dim: usize, members: Vec<LocalIndex>) -> Group {
        Group {
            name,
            tag,
            dim,
            per: dim + 1,
            members,
        }
    }

    /// The name, if the mesh file gives one.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// The tag, unique among groups of the same dimension.
    pub fn tag(&self) -> i32 {
        self.tag
    }

    /// The dimension of the entities.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The members as stored: cell indices for a group of cells, vertex lists otherwise.
    pub fn members(&self) -> &[LocalIndex] {
        &self.members
    }

    /// The vertices of each entity, for a group of entities of lower dimension than the cells.
    pub fn entities(&self) -> std::slice::ChunksExact<'_, LocalIndex> {
        self.members.chunks_exact(self.per)
    }
}

/// An unstructured mesh of one cell type: triangles or quadrilaterals in 2-D, tetrahedra or
/// hexahedra in 3-D (PETSc's `DMPlex`, restricted to what design decision 12 needs).
///
/// A mesh holds each process's cells, the coordinates of their vertices, and groups of tagged
/// entities. Cells are oriented so that the map from the reference cell has a positive
/// determinant, at every corner for quadrilaterals and hexahedra, which need not be
/// parallelograms. Faces and edges are derived when needed, not stored.
///
/// A mesh read from a file is on process 0 until [`Mesh::distribute`] or
/// [`Mesh::distribute_faces`] partitions it. A distributed process holds its own cells, then
/// ghost cells, numbered contiguously by owner in [`Mesh::cell_layout`]. Each vertex has one
/// owner; owned vertices come first, and the owners' vertices are numbered contiguously in
/// [`Mesh::vertex_layout`].
#[derive(Clone, Debug)]
pub struct Mesh {
    pub(crate) comm: Comm,
    pub(crate) cell_type: CellType,
    pub(crate) cells: Vec<LocalIndex>,
    pub(crate) coords: Vec<f64>,
    pub(crate) groups: Vec<Group>,
    // Owned cells are numbered cells.start() + c; ghost cells have these numbers.
    pub(crate) cell_numbers: Arc<Layout>,
    pub(crate) ghost_cells: Vec<GlobalIndex>,
    // Owned vertices are numbered vertices.start() + v; ghost vertices have these numbers.
    pub(crate) vertices: Arc<Layout>,
    pub(crate) ghost_vertices: Vec<GlobalIndex>,
    // The mesh this one was refined from, and each cell's parent times the children plus child.
    pub(crate) coarse: Option<Arc<Mesh>>,
    pub(crate) parents: Vec<usize>,
}

/// The signed volume of a simplex times `dim!`, from its vertex coordinates.
fn signed_measure(dim: usize, v: &[&[f64]]) -> f64 {
    match dim {
        1 => v[1][0] - v[0][0],
        2 => {
            let (a, b) = (
                [v[1][0] - v[0][0], v[1][1] - v[0][1]],
                [v[2][0] - v[0][0], v[2][1] - v[0][1]],
            );
            a[0] * b[1] - a[1] * b[0]
        }
        3 => {
            let d = |i: usize| [v[i][0] - v[0][0], v[i][1] - v[0][1], v[i][2] - v[0][2]];
            let (a, b, c) = (d(1), d(2), d(3));
            a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
        }
        _ => unreachable!("cells have dimension 1 to 3"),
    }
}

/// The determinants of the map from the reference square or cube at its corners, by corner
/// bits: the edge vectors from each corner along the reference axes.
fn corner_jacobians(dim: usize, v: &[&[f64]]) -> Vec<f64> {
    let x = |b: usize| v[TENSOR_CORNERS[b]];
    (0..1usize << dim)
        .map(|b| {
            // The edge along axis a points from the corner toward the other side.
            let e: Vec<Vec<f64>> = (0..dim)
                .map(|a| {
                    let o = b ^ (1 << a);
                    let sign = if (b >> a) & 1 == 0 { 1.0 } else { -1.0 };
                    (0..dim).map(|d| sign * (x(o)[d] - x(b)[d])).collect()
                })
                .collect();
            if dim == 2 {
                e[0][0] * e[1][1] - e[0][1] * e[1][0]
            } else {
                e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1])
                    - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0])
                    + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0])
            }
        })
        .collect()
}

/// Orients a quadrilateral or hexahedron by mirroring it if its corners have negative
/// determinants, and checks that every corner then has a positive one.
#[track_caller]
fn orient_tensor(dim: usize, c: usize, cell: &mut [LocalIndex], coords: &[f64]) -> Result<()> {
    let x = |cell: &[LocalIndex]| -> Vec<Vec<f64>> {
        cell.iter()
            .map(|&v| coords[v as usize * dim..][..dim].to_vec())
            .collect()
    };
    let corners = |cell: &[LocalIndex]| {
        let x = x(cell);
        let refs: Vec<&[f64]> = x.iter().map(Vec::as_slice).collect();
        corner_jacobians(dim, &refs)
    };
    if corners(cell).iter().sum::<f64>() < 0.0 {
        // Mirror across the reference diagonal x = y: swap vertices 1 and 3 (and 5 and 7).
        cell.swap(1, 3);
        if dim == 3 {
            cell.swap(5, 7);
        }
    }
    ensure!(
        corners(cell).iter().all(|&j| j > 0.0),
        ArgWrong,
        "cell {c} is inverted, degenerate, or not convex"
    );
    Ok(())
}

/// Checks the arrays of a mesh and orients its cells; sets the groups' entity sizes.
#[track_caller]
fn check(
    cell_type: CellType,
    cells: &mut [LocalIndex],
    coords: &[f64],
    groups: &mut [Group],
) -> Result<()> {
    let dim = cell_type.dim();
    ensure!(
        dim > 0,
        Unsupported,
        "a mesh needs cells of dimension 1 to 3"
    );
    let nv = cell_type.vertices();
    ensure!(
        cells.len() % nv == 0 && coords.len() % dim == 0,
        ArgWrong,
        "{} cell entries and {} coordinates do not fit {:?} cells in {dim}-D",
        cells.len(),
        coords.len(),
        cell_type
    );
    let nvert = coords.len() / dim;
    let in_range = |v: LocalIndex| v >= 0 && (v as usize) < nvert;
    for (c, cell) in cells.chunks_exact_mut(nv).enumerate() {
        ensure!(
            cell.iter().all(|&v| in_range(v)),
            ArgWrong,
            "cell {c} has a vertex outside 0..{nvert}"
        );
        if !cell_type.is_simplex() {
            orient_tensor(dim, c, cell, coords)?;
            continue;
        }
        let x: Vec<&[f64]> = cell
            .iter()
            .map(|&v| &coords[v as usize * dim..][..dim])
            .collect();
        let m = signed_measure(dim, &x);
        ensure!(m != 0.0, ArgWrong, "cell {c} has zero volume");
        if m < 0.0 {
            cell.swap(0, 1);
        }
    }
    let ncells = cells.len() / nv;
    for g in groups {
        g.per = cell_type.entity_vertices(g.dim);
        let ok = if g.dim == dim {
            g.members.iter().all(|&c| c >= 0 && (c as usize) < ncells)
        } else {
            g.dim < dim && g.members.len() % g.per == 0 && g.members.iter().all(|&v| in_range(v))
        };
        ensure!(
            ok,
            ArgWrong,
            "group {} of dimension {} refers to entities that do not exist",
            g.tag,
            g.dim
        );
    }
    Ok(())
}

impl Mesh {
    /// Creates a mesh from this process's cells: the vertices of each cell (`cell_type`'s count
    /// per cell, local indices) and `dim` coordinates per vertex, with `dim` the cells'
    /// dimension. Cells with a negative orientation are reoriented by swapping two vertices.
    /// Each process owns its cells and vertices, so processes share no vertices. Collective.
    ///
    /// # Errors
    ///
    /// - `ArgWrong` if the arrays do not fit `cell_type`, a vertex index is out of range, a cell
    ///   has zero volume, or a group refers to a cell or vertex that does not exist.
    /// - `Unsupported` if `cell_type` is a point.
    /// - `Remote` if that happens on another process.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn from_arrays(
        comm: &Comm,
        cell_type: CellType,
        mut cells: Vec<LocalIndex>,
        coords: Vec<f64>,
        mut groups: Vec<Group>,
    ) -> Result<Mesh> {
        comm.all_ok(check(cell_type, &mut cells, &coords, &mut groups))?;
        Mesh::undistributed(comm, cell_type, cells, coords, groups)
    }

    /// A mesh whose process owns all its cells and vertices. Collective.
    fn undistributed(
        comm: &Comm,
        cell_type: CellType,
        cells: Vec<LocalIndex>,
        coords: Vec<f64>,
        groups: Vec<Group>,
    ) -> Result<Mesh> {
        let nv = cell_type.vertices();
        let nvert = coords.len() / cell_type.dim();
        Ok(Mesh {
            comm: comm.clone(),
            cell_type,
            cell_numbers: Layout::from_local(comm, cells.len() / nv)?,
            ghost_cells: Vec::new(),
            cells,
            coords,
            groups,
            vertices: Layout::from_local(comm, nvert)?,
            ghost_vertices: Vec::new(),
            coarse: None,
            parents: Vec::new(),
        })
    }

    /// Reads a Gmsh mesh file, MSH 2.2 or 4.1, ASCII or binary. Process 0 reads the file and
    /// holds the mesh until [`Mesh::distribute`]; the other processes get the dimension and the
    /// groups without entities.
    /// The cells are the elements of the highest dimension: linear triangles, quadrilaterals,
    /// tetrahedra, or hexahedra, one type per mesh. Physical groups become [`Group`]s.
    /// Collective.
    ///
    /// # Errors
    ///
    /// - `Io` if the file cannot be read.
    /// - `ArgWrong` if the file is not a valid MSH 2.2 or 4.1 file.
    /// - `Unsupported` for prisms, pyramids, high-order cells, meshes of more than one cell type,
    ///   and 2-D meshes that do not lie in the plane `z = 0`.
    /// - `Remote` if reading fails on process 0, seen from the other processes.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn read_gmsh(comm: &Comm, path: impl AsRef<Path>) -> Result<Mesh> {
        let read = if comm.rank() == 0 {
            crate::gmsh::read(path.as_ref()).and_then(|mut m| {
                check(m.cell_type, &mut m.cells, &m.coords, &mut m.groups)?;
                Ok((m.cell_type, m.cells, m.coords, m.groups))
            })
        } else {
            Ok((CellType::Segment, Vec::new(), Vec::new(), Vec::new()))
        };
        let (cell_type, cells, coords, groups) = comm.all_ok(read)?;
        let mut mesh = Mesh::undistributed(comm, cell_type, cells, coords, groups)?;
        mesh.share_header()?;
        Ok(mesh)
    }

    /// Sends the cell type and the groups' names, tags, and dimensions from process 0 to the
    /// others, which get groups without members. Collective.
    pub(crate) fn share_header(&mut self) -> Result<()> {
        let comm = &self.comm;
        let mut header = Vec::new();
        if comm.rank() == 0 {
            header.push(self.cell_type.code());
            for g in &self.groups {
                let name = g.name.as_deref().unwrap_or("");
                header.extend([g.tag as i64, g.dim as i64, g.name.is_some() as i64]);
                header.push(name.len() as i64);
                header.extend(name.bytes().map(i64::from));
            }
        }
        let mut len = [header.len() as u64];
        comm.broadcast(&mut len, 0)?;
        header.resize(len[0] as usize, 0);
        comm.broadcast(&mut header, 0)?;
        if comm.rank() != 0 {
            self.cell_type = CellType::from_code(header[0])?;
            self.groups.clear();
            let mut i = 1;
            while i < header.len() {
                let (tag, dim, named, n) = (header[i], header[i + 1], header[i + 2], header[i + 3]);
                let bytes: Vec<u8> = header[i + 4..i + 4 + n as usize]
                    .iter()
                    .map(|&b| b as u8)
                    .collect();
                let name = (named != 0).then(|| String::from_utf8_lossy(&bytes).into_owned());
                let mut g = Group::new(name, tag as i32, dim as usize, Vec::new());
                g.per = self.cell_type.entity_vertices(g.dim);
                self.groups.push(g);
                i += 4 + n as usize;
            }
        }
        Ok(())
    }

    /// The communicator.
    pub fn comm(&self) -> &Comm {
        &self.comm
    }

    /// The dimension of the cells and of the coordinates.
    pub fn dim(&self) -> usize {
        self.cell_type.dim()
    }

    /// The type of the cells.
    pub fn cell_type(&self) -> CellType {
        self.cell_type
    }

    /// The number of cells on this process, ghost cells included.
    pub fn num_cells(&self) -> usize {
        self.cells.len() / self.cell_type.vertices()
    }

    /// The number of cells this process owns: cells `0..num_owned_cells()`.
    pub fn num_owned_cells(&self) -> usize {
        self.cell_numbers.local_size()
    }

    /// The numbering of the cells by owner.
    pub fn cell_layout(&self) -> &Arc<Layout> {
        &self.cell_numbers
    }

    /// The global number of cell `c` in [`Mesh::cell_layout`].
    pub fn global_cell(&self, c: usize) -> GlobalIndex {
        let owned = self.cell_numbers.local_size();
        if c < owned {
            self.cell_numbers.start() + c as GlobalIndex
        } else {
            self.ghost_cells[c - owned]
        }
    }

    /// The global numbers of the ghost cells, cells `num_owned_cells()..num_cells()`.
    pub fn ghost_cells(&self) -> &[GlobalIndex] {
        &self.ghost_cells
    }

    /// The number of vertices on this process, ghost vertices included.
    pub fn num_vertices(&self) -> usize {
        self.coords.len() / self.dim()
    }

    /// The number of vertices this process owns: vertices `0..num_owned_vertices()`.
    pub fn num_owned_vertices(&self) -> usize {
        self.vertices.local_size()
    }

    /// The owned vertices of every process, numbered contiguously.
    pub fn vertex_layout(&self) -> &Arc<Layout> {
        &self.vertices
    }

    /// The global number of vertex `v` in [`Mesh::vertex_layout`].
    pub fn global_vertex(&self, v: usize) -> GlobalIndex {
        let owned = self.vertices.local_size();
        if v < owned {
            self.vertices.start() + v as GlobalIndex
        } else {
            self.ghost_vertices[v - owned]
        }
    }

    /// The process that owns vertex `v`.
    pub fn vertex_owner(&self, v: usize) -> usize {
        if v < self.vertices.local_size() {
            self.comm.rank()
        } else {
            self.vertices
                .owner(self.ghost_vertices[v - self.vertices.local_size()])
                .expect("ghost vertices are in the layout")
        }
    }

    /// The process that owns an entity with local vertices `verts` (an edge, face, or cell
    /// interior): the owner of one of them, picked by a hash of their global numbers, the same on
    /// every process. Shared entities spread evenly over the processes of their vertices, and
    /// the owner has every cell around the entity.
    pub fn entity_owner(&self, verts: &[LocalIndex]) -> usize {
        if let [v] = verts[..] {
            return self.vertex_owner(v as usize);
        }
        let mut k: Vec<(GlobalIndex, LocalIndex)> = verts
            .iter()
            .map(|&v| (self.global_vertex(v as usize), v))
            .collect();
        k.sort_unstable();
        let numbers: Vec<GlobalIndex> = k.iter().map(|p| p.0).collect();
        self.vertex_owner(k[crate::distribute::pick_owner(&numbers, k.len())].1 as usize)
    }

    /// The vertices of cell `c`.
    pub fn cell(&self, c: usize) -> &[LocalIndex] {
        let nv = self.cell_type.vertices();
        &self.cells[c * nv..(c + 1) * nv]
    }

    /// The vertices of all cells, cell by cell.
    pub fn cells(&self) -> &[LocalIndex] {
        &self.cells
    }

    /// The coordinates of vertex `v`.
    pub fn vertex(&self, v: usize) -> &[f64] {
        let d = self.dim();
        &self.coords[v * d..(v + 1) * d]
    }

    /// The coordinates of all vertices, vertex by vertex.
    pub fn coordinates(&self) -> &[f64] {
        &self.coords
    }

    /// The groups of tagged entities.
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// The group with name `name`, if any.
    pub fn group(&self, name: &str) -> Option<&Group> {
        self.groups.iter().find(|g| g.name() == Some(name))
    }

    /// The group of entities of dimension `dim` with tag `tag`, if any.
    pub fn group_by_tag(&self, dim: usize, tag: i32) -> Option<&Group> {
        self.groups.iter().find(|g| g.dim == dim && g.tag == tag)
    }

    /// The measure (length, area, or volume) of cell `c`.
    pub fn cell_measure(&self, c: usize) -> f64 {
        let d = self.dim();
        if !self.cell_type.is_simplex() {
            return self.entity_measure(self.cell(c));
        }
        let x: Vec<&[f64]> = self
            .cell(c)
            .iter()
            .map(|&v| self.vertex(v as usize))
            .collect();
        let factorial = [1.0, 1.0, 2.0, 6.0][d];
        signed_measure(d, &x) / factorial
    }

    /// The measure of an entity of the mesh given by its vertices: a simplex
    /// ([`Mesh::simplex_measure`]), or in a mesh of quadrilaterals or hexahedra, a segment,
    /// quadrilateral, or hexahedron, by the two-point Gauss rule on its multilinear map, which
    /// is exact for a hexahedron's volume and for a planar quadrilateral's area.
    pub fn entity_measure(&self, vertices: &[LocalIndex]) -> f64 {
        let k = vertices.len().trailing_zeros() as usize;
        if self.cell_type.is_simplex() || k <= 1 {
            return self.simplex_measure(vertices);
        }
        let d = self.dim();
        let x = |b: usize| self.vertex(vertices[TENSOR_CORNERS[b]] as usize);
        let g = [0.5 - 0.5 / 3f64.sqrt(), 0.5 + 0.5 / 3f64.sqrt()];
        let mut total = 0.0;
        for p in 0..1usize << k {
            let xi: Vec<f64> = (0..k).map(|a| g[(p >> a) & 1]).collect();
            // Tangents: the derivatives of the multilinear map along each reference axis.
            let t: Vec<Vec<f64>> = (0..k)
                .map(|a| {
                    let mut t = vec![0.0; d];
                    for b in 0..1usize << k {
                        let mut w = if (b >> a) & 1 == 1 { 1.0 } else { -1.0 };
                        for e in (0..k).filter(|&e| e != a) {
                            w *= if (b >> e) & 1 == 1 {
                                xi[e]
                            } else {
                                1.0 - xi[e]
                            };
                        }
                        for (td, xd) in t.iter_mut().zip(x(b)) {
                            *td += w * xd;
                        }
                    }
                    t
                })
                .collect();
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
            let gram = |i: usize, j: usize| dot(&t[i], &t[j]);
            let det = if k == 2 {
                gram(0, 0) * gram(1, 1) - gram(0, 1) * gram(1, 0)
            } else {
                let m: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| t[i][j]));
                let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                    - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                    + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
                det * det
            };
            total += det.max(0.0).sqrt() / (1 << k) as f64;
        }
        total
    }

    /// The measure of the simplex with vertices `vertices`, which may have lower dimension than
    /// the cells: a facet's length or area. It is `sqrt(det(E E^T)) / k!` for the `k` edge
    /// vectors `E` from the first vertex.
    pub fn simplex_measure(&self, vertices: &[LocalIndex]) -> f64 {
        let x0 = self.vertex(vertices[0] as usize);
        let edges: Vec<Vec<f64>> = vertices[1..]
            .iter()
            .map(|&v| {
                self.vertex(v as usize)
                    .iter()
                    .zip(x0)
                    .map(|(a, b)| a - b)
                    .collect()
            })
            .collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
        let g = |i: usize, j: usize| dot(&edges[i], &edges[j]);
        let det = match edges.len() {
            0 => 1.0,
            1 => g(0, 0),
            2 => g(0, 0) * g(1, 1) - g(0, 1) * g(1, 0),
            3 => {
                g(0, 0) * (g(1, 1) * g(2, 2) - g(1, 2) * g(2, 1))
                    - g(0, 1) * (g(1, 0) * g(2, 2) - g(1, 2) * g(2, 0))
                    + g(0, 2) * (g(1, 0) * g(2, 1) - g(1, 1) * g(2, 0))
            }
            _ => unreachable!("simplices have at most 4 vertices"),
        };
        det.max(0.0).sqrt() / [1.0, 1.0, 2.0, 6.0][edges.len()]
    }

    /// Writes the mesh and `fields` to a VTK unstructured grid file (`.vtu`) for ParaView. The
    /// file holds this process's cells, ghost cells included. Not collective.
    ///
    /// # Errors
    ///
    /// - `ArgWrong` if a field's length does not match its location and component count.
    /// - `Io` if the file cannot be written.
    #[track_caller]
    pub fn write_vtu(&self, path: impl AsRef<Path>, fields: &[crate::VtuField<'_>]) -> Result<()> {
        crate::vtu::write(self, path.as_ref(), fields)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Location, VtuField};
    use oxpetsc_core::ErrorKind;

    fn path(name: &str) -> String {
        format!("{}/meshes/{name}", env!("CARGO_MANIFEST_DIR"))
    }

    const FORMATS: [&str; 4] = ["2.2-ascii", "2.2-bin", "4.1-ascii", "4.1-bin"];

    /// The total measure of a group of facets.
    fn group_measure(mesh: &Mesh, name: &str) -> f64 {
        let g = mesh.group(name).expect("the group exists");
        g.entities().map(|s| mesh.entity_measure(s)).sum()
    }

    #[test]
    fn every_format_reads_the_same_square() -> Result<()> {
        let comm = Comm::serial();
        let first = Mesh::read_gmsh(&comm, path("square-2.2-ascii.msh"))?;
        assert_eq!((first.dim(), first.cell_type()), (2, CellType::Triangle));
        for f in FORMATS {
            let mesh = Mesh::read_gmsh(&comm, path(&format!("square-{f}.msh")))?;
            assert_eq!(mesh.cells(), first.cells(), "{f}");
            // ASCII files keep 16 digits, so coordinates differ from binary ones in the last bit.
            let close = mesh
                .coordinates()
                .iter()
                .zip(first.coordinates())
                .all(|(a, b)| (a - b).abs() < 1e-15);
            assert!(close && mesh.num_vertices() == first.num_vertices(), "{f}");
            assert_eq!(mesh.groups(), first.groups(), "{f}");
            let area: f64 = (0..mesh.num_cells()).map(|c| mesh.cell_measure(c)).sum();
            assert!(
                (area - 1.0).abs() < 1e-14
                    && (0..mesh.num_cells()).all(|c| mesh.cell_measure(c) > 0.0)
            );
            assert!((group_measure(&mesh, "bottom") - 1.0).abs() < 1e-14);
            assert!((group_measure(&mesh, "walls") - 3.0).abs() < 1e-14);
            let domain = mesh.group_by_tag(2, 21).expect("the surface group exists");
            assert_eq!(
                (domain.name(), domain.members().len()),
                (Some("domain"), mesh.num_cells())
            );
        }
        Ok(())
    }

    #[test]
    fn every_format_reads_the_same_cube() -> Result<()> {
        let comm = Comm::serial();
        let first = Mesh::read_gmsh(&comm, path("cube-2.2-ascii.msh"))?;
        assert_eq!(first.cell_type(), CellType::Tetrahedron);
        for f in FORMATS {
            let mesh = Mesh::read_gmsh(&comm, path(&format!("cube-{f}.msh")))?;
            assert_eq!(mesh.cells(), first.cells(), "{f}");
            assert_eq!(mesh.groups(), first.groups(), "{f}");
            let volume: f64 = (0..mesh.num_cells()).map(|c| mesh.cell_measure(c)).sum();
            assert!((volume - 1.0).abs() < 1e-14, "{f}: volume {volume}");
            assert!((0..mesh.num_cells()).all(|c| mesh.cell_measure(c) > 0.0));
            assert!((group_measure(&mesh, "bottom") - 1.0).abs() < 1e-14);
            assert!((group_measure(&mesh, "sides") - 5.0).abs() < 1e-14);
            assert_eq!(
                mesh.group("solid").map(|g| g.members().len()),
                Some(mesh.num_cells())
            );
        }
        Ok(())
    }

    #[test]
    fn quadrilaterals_and_hexahedra_are_read() -> Result<()> {
        let comm = Comm::serial();
        for (file, ty, sides) in [
            (
                "square-quad.msh",
                CellType::Quadrilateral,
                ["left", "bottom"],
            ),
            (
                "square-quad-fine.msh",
                CellType::Quadrilateral,
                ["left", "top"],
            ),
            ("cube-hex.msh", CellType::Hexahedron, ["left", "bottom"]),
            (
                "cube-hex-fine.msh",
                CellType::Hexahedron,
                ["right", "bottom"],
            ),
        ] {
            let mesh = Mesh::read_gmsh(&comm, path(file))?;
            assert_eq!(mesh.cell_type(), ty, "{file}");
            let measure: f64 = (0..mesh.num_cells()).map(|c| mesh.cell_measure(c)).sum();
            assert!((measure - 1.0).abs() < 1e-13, "{file}: {measure}");
            for side in sides {
                assert!(
                    (group_measure(&mesh, side) - 1.0).abs() < 1e-13,
                    "{file} {side}"
                );
            }
            // Recombined and split cells are not parallelograms.
            let skew = (0..mesh.num_cells()).any(|c| {
                let x = |i: usize| mesh.vertex(mesh.cell(c)[i] as usize);
                (0..mesh.dim()).any(|d| (x(0)[d] + x(2)[d] - x(1)[d] - x(3)[d]).abs() > 1e-8)
            });
            assert!(skew, "{file}");
        }
        Ok(())
    }

    #[test]
    fn tensor_cells_are_oriented_and_checked() -> Result<()> {
        let comm = Comm::serial();
        // A unit square listed clockwise, then a cube with its bottom face clockwise.
        let square = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let mesh = Mesh::from_arrays(
            &comm,
            CellType::Quadrilateral,
            vec![0, 3, 2, 1],
            square.clone(),
            vec![Group::new(None, 1, 1, vec![0, 1])],
        )?;
        assert_eq!(mesh.cell(0), &[0, 1, 2, 3]);
        assert!((mesh.cell_measure(0) - 1.0).abs() < 1e-15);
        let mut cube = Vec::new();
        for z in [0.0, 1.0] {
            for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                cube.extend([x, y, 2.0 * z]);
            }
        }
        let face = Group::new(Some("bottom".into()), 1, 2, vec![0, 1, 2, 3]);
        let mesh = Mesh::from_arrays(
            &comm,
            CellType::Hexahedron,
            vec![0, 3, 2, 1, 4, 7, 6, 5],
            cube,
            vec![face],
        )?;
        assert!((mesh.cell_measure(0) - 2.0).abs() < 1e-14);
        assert!((group_measure(&mesh, "bottom") - 1.0).abs() < 1e-14);
        // A bow tie is not a valid quadrilateral in either orientation.
        let err = Mesh::from_arrays(
            &comm,
            CellType::Quadrilateral,
            vec![0, 1, 3, 2],
            square,
            vec![],
        )
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ArgWrong);
        Ok(())
    }

    #[test]
    fn arrays_are_checked_and_cells_oriented() -> Result<()> {
        let comm = Comm::serial();
        let coords = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        // The second triangle is clockwise.
        let mesh = Mesh::from_arrays(
            &comm,
            CellType::Triangle,
            vec![0, 1, 2, 1, 2, 3],
            coords.clone(),
            vec![],
        )?;
        assert_eq!(mesh.cell(1), &[2, 1, 3]);
        assert!((mesh.cell_measure(1) - 0.5).abs() < 1e-15);
        let bad = |cells: Vec<LocalIndex>, groups: Vec<Group>| {
            Mesh::from_arrays(&comm, CellType::Triangle, cells, coords.clone(), groups)
                .unwrap_err()
                .kind()
        };
        assert_eq!(bad(vec![0, 1, 4], vec![]), ErrorKind::ArgWrong);
        assert_eq!(bad(vec![0, 1, 1], vec![]), ErrorKind::ArgWrong);
        assert_eq!(bad(vec![0, 1], vec![]), ErrorKind::ArgWrong);
        assert_eq!(
            bad(vec![0, 1, 2], vec![Group::new(None, 1, 2, vec![1])]),
            ErrorKind::ArgWrong
        );
        assert_eq!(
            bad(vec![0, 1, 2], vec![Group::new(None, 1, 1, vec![0, 5])]),
            ErrorKind::ArgWrong
        );
        Ok(())
    }

    #[test]
    fn unsupported_and_missing_files_are_errors() {
        let comm = Comm::serial();
        let dir = std::env::temp_dir().join(format!("oxpetsc-mesh-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // A triangle and a quadrilateral: one cell type per mesh.
        let mixed = dir.join("mixed.msh");
        std::fs::write(
            &mixed,
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n5\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n\
             5 2 0 0\n$EndNodes\n$Elements\n2\n1 3 2 1 1 1 2 3 4\n2 2 2 1 1 2 5 3\n$EndElements\n",
        )
        .unwrap();
        assert_eq!(
            Mesh::read_gmsh(&comm, &mixed).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        let old = dir.join("old.msh");
        std::fs::write(&old, "$MeshFormat\n4.0 0 8\n$EndMeshFormat\n").unwrap();
        assert_eq!(
            Mesh::read_gmsh(&comm, &old).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        let missing = dir.join("missing.msh");
        assert_eq!(
            Mesh::read_gmsh(&comm, &missing).unwrap_err().kind(),
            ErrorKind::Io
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn vtu_holds_the_mesh_and_fields() -> Result<()> {
        let comm = Comm::serial();
        let mesh = Mesh::read_gmsh(&comm, path("square-4.1-bin.msh"))?;
        let x: Vec<f64> = (0..mesh.num_vertices())
            .map(|v| mesh.vertex(v)[0])
            .collect();
        let area: Vec<f64> = (0..mesh.num_cells())
            .map(|c| mesh.cell_measure(c))
            .collect();
        let fields = [
            VtuField {
                name: "x",
                location: Location::Vertices,
                components: 1,
                values: &x,
            },
            VtuField {
                name: "area",
                location: Location::Cells,
                components: 1,
                values: &area,
            },
        ];
        let file = std::env::temp_dir().join(format!("oxpetsc-mesh-{}.vtu", std::process::id()));
        mesh.write_vtu(&file, &fields)?;
        let text = std::fs::read_to_string(&file).unwrap();
        std::fs::remove_file(&file).unwrap();
        let header = format!(
            "NumberOfPoints=\"{}\" NumberOfCells=\"{}\"",
            mesh.num_vertices(),
            mesh.num_cells()
        );
        assert!(
            text.contains(&header) && text.contains("Name=\"x\"") && text.contains("Name=\"area\"")
        );
        let short = [VtuField {
            name: "x",
            location: Location::Cells,
            components: 1,
            values: &x,
        }];
        assert_eq!(
            mesh.write_vtu(&file, &short).unwrap_err().kind(),
            ErrorKind::ArgWrong
        );
        Ok(())
    }
}
