//! A reader for Gmsh's MSH 2.2 and 4.1 formats, ASCII and binary.

use crate::mesh::{CellType, Group};
use oxpetsc_core::{LocalIndex, Result, bail, ensure};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// A mesh as read, before it becomes a [`Mesh`](crate::Mesh).
pub(crate) struct GmshMesh {
    pub cell_type: CellType,
    pub cells: Vec<LocalIndex>,
    pub coords: Vec<f64>,
    pub groups: Vec<Group>,
}

/// An element as read: its dimension, its Gmsh type, its physical tags, and its node tags.
struct Element {
    dim: usize,
    ty: i32,
    physical: Vec<i32>,
    nodes: Vec<u64>,
}

/// The cell type of a linear Gmsh element type.
fn linear_type(ty: i32) -> Option<CellType> {
    match ty {
        15 => Some(CellType::Point),
        1 => Some(CellType::Segment),
        2 => Some(CellType::Triangle),
        3 => Some(CellType::Quadrilateral),
        4 => Some(CellType::Tetrahedron),
        5 => Some(CellType::Hexahedron),
        _ => None,
    }
}

/// The dimension and node count of the Gmsh element types oxpetsc does not read yet, to skip
/// lower-dimensional ones and name the unsupported ones.
fn other_type(ty: i32) -> Option<(usize, usize, &'static str)> {
    Some(match ty {
        6 => (3, 6, "prism"),
        7 => (3, 5, "pyramid"),
        8 => (1, 3, "second-order segment"),
        9 => (2, 6, "second-order triangle"),
        10 => (2, 9, "second-order quadrilateral"),
        11 => (3, 10, "second-order tetrahedron"),
        16 => (2, 8, "serendipity quadrilateral"),
        _ => return None,
    })
}

fn nodes_of(ty: i32) -> Result<usize> {
    match (linear_type(ty), other_type(ty)) {
        (Some(c), _) => Ok(c.vertices()),
        (None, Some((_, n, _))) => Ok(n),
        _ => bail!(Unsupported, "Gmsh element type {ty} is not supported"),
    }
}

fn dim_of(ty: i32) -> usize {
    linear_type(ty)
        .map(CellType::dim)
        .or(other_type(ty).map(|t| t.0))
        .unwrap_or(0)
}

/// A cursor over the bytes of the file.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    binary: bool,
}

impl<'a> Cursor<'a> {
    fn eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn skip_space(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    /// The next line, without its end.
    fn line(&mut self) -> &'a str {
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
            self.pos += 1;
        }
        let line = &self.bytes[start..self.pos];
        self.pos = (self.pos + 1).min(self.bytes.len());
        std::str::from_utf8(line)
            .unwrap_or("")
            .trim_end_matches('\r')
    }

    /// The next whitespace-separated token.
    #[track_caller]
    fn token(&mut self) -> Result<&'a str> {
        self.skip_space();
        let start = self.pos;
        if self.bytes.get(start) == Some(&b'"') {
            // A quoted name, which may contain spaces.
            let end = self.bytes[start + 1..].iter().position(|&b| b == b'"');
            let Some(end) = end else {
                bail!(ArgWrong, "unterminated name in the mesh file")
            };
            self.pos = start + end + 2;
            return Ok(std::str::from_utf8(&self.bytes[start + 1..start + 1 + end]).unwrap_or(""));
        }
        while self.pos < self.bytes.len() && !self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        ensure!(self.pos > start, ArgWrong, "the mesh file ends early");
        Ok(std::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or(""))
    }

    #[track_caller]
    fn parse<T: std::str::FromStr>(&mut self) -> Result<T> {
        let t = self.token()?;
        match t.parse() {
            Ok(v) => Ok(v),
            Err(_) => bail!(ArgWrong, "unexpected '{t}' in the mesh file"),
        }
    }

    #[track_caller]
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        ensure!(
            self.pos + N <= self.bytes.len(),
            ArgWrong,
            "the mesh file ends early"
        );
        let b = self.bytes[self.pos..self.pos + N]
            .try_into()
            .expect("N bytes");
        self.pos += N;
        Ok(b)
    }

    /// An `int`, binary or ASCII.
    #[track_caller]
    fn int(&mut self) -> Result<i32> {
        if self.binary {
            Ok(i32::from_le_bytes(self.take()?))
        } else {
            self.parse()
        }
    }

    /// A `size_t` (8 bytes), binary or ASCII.
    #[track_caller]
    fn size(&mut self) -> Result<u64> {
        if self.binary {
            Ok(u64::from_le_bytes(self.take()?))
        } else {
            self.parse()
        }
    }

    /// A `double`, binary or ASCII.
    #[track_caller]
    fn double(&mut self) -> Result<f64> {
        if self.binary {
            Ok(f64::from_le_bytes(self.take()?))
        } else {
            self.parse()
        }
    }

    /// Skips past the line `$End{name}`.
    #[track_caller]
    fn end(&mut self, name: &str) -> Result<()> {
        let marker = format!("$End{name}");
        let rest = &self.bytes[self.pos..];
        let Some(i) = rest
            .windows(marker.len())
            .position(|w| w == marker.as_bytes())
        else {
            bail!(ArgWrong, "the mesh file has no {marker}")
        };
        self.pos += i + marker.len();
        self.line();
        Ok(())
    }
}

/// Reads a mesh file.
#[track_caller]
pub(crate) fn read(path: &Path) -> Result<GmshMesh> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => bail!(Io, "cannot read {}: {e}", path.display()),
    };
    let mut c = Cursor {
        bytes: &bytes,
        pos: 0,
        binary: false,
    };
    let mut version = None;
    let mut names: HashMap<(usize, i32), String> = HashMap::new();
    // Physical tags of each (dimension, entity tag), from $Entities in MSH 4.1.
    let mut entities: HashMap<(usize, i32), Vec<i32>> = HashMap::new();
    let mut nodes: HashMap<u64, [f64; 3]> = HashMap::new();
    let mut elements: Vec<Element> = Vec::new();
    while !c.eof() {
        c.skip_space();
        if c.eof() {
            break;
        }
        let header = c.line().trim();
        let Some(section) = header.strip_prefix('$') else {
            bail!(
                ArgWrong,
                "expected a section in {}, not '{header}'",
                path.display()
            )
        };
        match section {
            "MeshFormat" => {
                let v: String = c.parse()?;
                let file_type: i32 = c.parse()?;
                let size: i32 = c.parse()?;
                ensure!(
                    v == "2.2" || v == "4.1",
                    Unsupported,
                    "MSH version {v} in {}; oxpetsc reads 2.2 and 4.1",
                    path.display()
                );
                ensure!(
                    size == 8,
                    Unsupported,
                    "MSH data size {size}; oxpetsc reads 8"
                );
                c.line();
                if file_type == 1 {
                    let one = i32::from_le_bytes(c.take()?);
                    ensure!(
                        one == 1,
                        Unsupported,
                        "big-endian MSH files are not supported"
                    );
                }
                c.binary = file_type == 1;
                version = Some(v);
                c.end(section)?;
            }
            "PhysicalNames" => {
                // ASCII in every format.
                let binary = std::mem::replace(&mut c.binary, false);
                let n: usize = c.parse()?;
                for _ in 0..n {
                    let dim: usize = c.parse()?;
                    let tag: i32 = c.parse()?;
                    let name = c.token()?.to_string();
                    names.insert((dim, tag), name);
                }
                c.binary = binary;
                c.end(section)?;
            }
            "Entities" => {
                let counts = [c.size()?, c.size()?, c.size()?, c.size()?];
                for (dim, &count) in counts.iter().enumerate() {
                    for _ in 0..count {
                        let tag = c.int()?;
                        for _ in 0..if dim == 0 { 3 } else { 6 } {
                            c.double()?;
                        }
                        let nphys = c.size()?;
                        let physical = (0..nphys).map(|_| c.int()).collect::<Result<Vec<_>>>()?;
                        if dim > 0 {
                            let nbound = c.size()?;
                            for _ in 0..nbound {
                                c.int()?;
                            }
                        }
                        entities.insert((dim, tag), physical);
                    }
                }
                c.end(section)?;
            }
            "Nodes" => {
                match version.as_deref() {
                    Some("2.2") => read_nodes_2(&mut c, &mut nodes)?,
                    Some(_) => read_nodes_4(&mut c, &mut nodes)?,
                    None => bail!(ArgWrong, "$Nodes before $MeshFormat in {}", path.display()),
                }
                c.end(section)?;
            }
            "Elements" => {
                match version.as_deref() {
                    Some("2.2") => read_elements_2(&mut c, &mut elements)?,
                    Some(_) => read_elements_4(&mut c, &entities, &mut elements)?,
                    None => bail!(
                        ArgWrong,
                        "$Elements before $MeshFormat in {}",
                        path.display()
                    ),
                }
                c.end(section)?;
            }
            other => c.end(other)?,
        }
    }
    assemble(path, nodes, elements, &names)
}

#[track_caller]
fn read_nodes_2(c: &mut Cursor<'_>, nodes: &mut HashMap<u64, [f64; 3]>) -> Result<()> {
    // The count is ASCII in both forms.
    let binary = std::mem::replace(&mut c.binary, false);
    let n: usize = c.parse()?;
    c.line();
    c.binary = binary;
    for _ in 0..n {
        let tag = c.int()? as u64;
        nodes.insert(tag, [c.double()?, c.double()?, c.double()?]);
    }
    Ok(())
}

#[track_caller]
fn read_nodes_4(c: &mut Cursor<'_>, nodes: &mut HashMap<u64, [f64; 3]>) -> Result<()> {
    let (blocks, _count, _min, _max) = (c.size()?, c.size()?, c.size()?, c.size()?);
    for _ in 0..blocks {
        let (dim, _tag, parametric, n) = (c.int()?, c.int()?, c.int()?, c.size()?);
        let tags = (0..n).map(|_| c.size()).collect::<Result<Vec<_>>>()?;
        for tag in tags {
            let x = [c.double()?, c.double()?, c.double()?];
            if parametric != 0 {
                for _ in 0..dim {
                    c.double()?;
                }
            }
            nodes.insert(tag, x);
        }
    }
    Ok(())
}

#[track_caller]
fn read_elements_2(c: &mut Cursor<'_>, elements: &mut Vec<Element>) -> Result<()> {
    let binary = std::mem::replace(&mut c.binary, false);
    let n: usize = c.parse()?;
    c.line();
    c.binary = binary;
    let mut read = 0;
    while read < n {
        // Binary files group elements under a header; ASCII files give each its own.
        let (ty, count, ntags) = if c.binary {
            (c.int()?, c.int()? as usize, c.int()? as usize)
        } else {
            let _id: u64 = c.parse()?;
            (c.parse()?, 1, c.parse()?)
        };
        let nnodes = nodes_of(ty)?;
        for _ in 0..count {
            if c.binary {
                c.int()?;
            }
            let tags = (0..ntags).map(|_| c.int()).collect::<Result<Vec<_>>>()?;
            let nodes = (0..nnodes)
                .map(|_| c.int().map(|v| v as u64))
                .collect::<Result<_>>()?;
            // The first tag is the physical group, 0 for none.
            let physical = tags
                .first()
                .copied()
                .filter(|&t| t != 0)
                .into_iter()
                .collect();
            elements.push(Element {
                dim: dim_of(ty),
                ty,
                physical,
                nodes,
            });
        }
        read += count;
    }
    Ok(())
}

#[track_caller]
fn read_elements_4(
    c: &mut Cursor<'_>,
    entities: &HashMap<(usize, i32), Vec<i32>>,
    elements: &mut Vec<Element>,
) -> Result<()> {
    let (blocks, _count, _min, _max) = (c.size()?, c.size()?, c.size()?, c.size()?);
    for _ in 0..blocks {
        let (dim, tag, ty, n) = (c.int()? as usize, c.int()?, c.int()?, c.size()?);
        let nnodes = nodes_of(ty)?;
        let physical = entities.get(&(dim, tag)).cloned().unwrap_or_default();
        for _ in 0..n {
            c.size()?;
            let nodes = (0..nnodes).map(|_| c.size()).collect::<Result<_>>()?;
            elements.push(Element {
                dim,
                ty,
                physical: physical.clone(),
                nodes,
            });
        }
    }
    Ok(())
}

/// Builds the cells, vertices, and groups from what was read.
#[track_caller]
fn assemble(
    path: &Path,
    nodes: HashMap<u64, [f64; 3]>,
    elements: Vec<Element>,
    names: &HashMap<(usize, i32), String>,
) -> Result<GmshMesh> {
    let Some(dim) = elements.iter().map(|e| e.dim).max().filter(|&d| d > 0) else {
        bail!(ArgWrong, "{} has no cells", path.display())
    };
    let first = elements.iter().find(|e| e.dim == dim).map(|e| e.ty);
    let Some(cell_type) = first.and_then(linear_type) else {
        let what = first.and_then(other_type).map_or("unknown", |t| t.2);
        bail!(
            Unsupported,
            "{} has {what} cells; oxpetsc reads linear triangles, quadrilaterals, tetrahedra, \
             and hexahedra",
            path.display()
        )
    };
    // Vertices are the nodes of cells, in increasing tag order.
    let mut used: BTreeMap<u64, LocalIndex> = BTreeMap::new();
    for e in elements.iter().filter(|e| e.dim == dim) {
        if linear_type(e.ty) != Some(cell_type) {
            let what = linear_type(e.ty)
                .map(|c| format!("{c:?}"))
                .or(other_type(e.ty).map(|t| t.2.to_owned()))
                .unwrap_or_default();
            bail!(
                Unsupported,
                "{} mixes {cell_type:?} cells with {what} cells; oxpetsc reads one cell type",
                path.display()
            );
        }
        for &n in &e.nodes {
            used.insert(n, 0);
        }
    }
    let mut coords = Vec::with_capacity(used.len() * dim);
    for (i, (tag, index)) in used.iter_mut().enumerate() {
        *index = i as LocalIndex;
        let Some(x) = nodes.get(tag) else {
            bail!(
                ArgWrong,
                "{} uses node {tag}, which it does not define",
                path.display()
            )
        };
        if dim == 2 {
            ensure!(
                x[2] == 0.0,
                Unsupported,
                "{} is a 2-D mesh outside the plane z = 0",
                path.display()
            );
        }
        coords.extend_from_slice(&x[..dim]);
    }
    let local = |n: &u64| -> Result<LocalIndex> {
        match used.get(n) {
            Some(&v) => Ok(v),
            None => bail!(
                ArgWrong,
                "{} tags node {n}, which no cell uses",
                path.display()
            ),
        }
    };
    let mut cells = Vec::new();
    let mut members: BTreeMap<(usize, i32), Vec<LocalIndex>> = BTreeMap::new();
    for e in &elements {
        if e.dim == dim {
            let c = (cells.len() / cell_type.vertices()) as LocalIndex;
            for n in &e.nodes {
                cells.push(local(n)?);
            }
            for &p in &e.physical {
                members.entry((dim, p)).or_default().push(c);
            }
        } else if !e.physical.is_empty()
            && linear_type(e.ty).is_some_and(|t| t.vertices() == cell_type.entity_vertices(e.dim))
        {
            let vertices = e.nodes.iter().map(local).collect::<Result<Vec<_>>>()?;
            for &p in &e.physical {
                members
                    .entry((e.dim, p))
                    .or_default()
                    .extend_from_slice(&vertices);
            }
        }
    }
    // MSH 2.2 repeats a cell for each of its physical groups; keep the first copy.
    dedup_cells(&mut cells, &mut members, cell_type.vertices(), dim);
    let groups = members
        .into_iter()
        .map(|((d, tag), m)| Group::new(names.get(&(d, tag)).cloned(), tag, d, m))
        .collect();
    Ok(GmshMesh {
        cell_type,
        cells,
        coords,
        groups,
    })
}

/// Removes repeated cells, which MSH 2.2 writes once per physical group, and renumbers the
/// cell groups.
fn dedup_cells(
    cells: &mut Vec<LocalIndex>,
    members: &mut BTreeMap<(usize, i32), Vec<LocalIndex>>,
    nv: usize,
    dim: usize,
) {
    let mut seen: HashMap<Vec<LocalIndex>, LocalIndex> = HashMap::new();
    let mut map = Vec::with_capacity(cells.len() / nv);
    let mut kept = Vec::with_capacity(cells.len());
    for cell in cells.chunks_exact(nv) {
        let mut key = cell.to_vec();
        key.sort_unstable();
        let next = (kept.len() / nv) as LocalIndex;
        let index = *seen.entry(key).or_insert_with(|| {
            kept.extend_from_slice(cell);
            next
        });
        map.push(index);
    }
    *cells = kept;
    for ((d, _), m) in members.iter_mut() {
        if *d == dim {
            for c in m.iter_mut() {
                *c = map[*c as usize];
            }
            m.sort_unstable();
            m.dedup();
        }
    }
}
