//! Cell and face geometry for finite volumes.

use oxpetsc_core::{LocalIndex, ReduceOp, Result, ensure};
use oxpetsc_dm::{Faces, Mesh};

/// What lies on the right of a face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// A cell on this process.
    Cell(usize),
    /// The domain boundary, in the boundary group with this index.
    Boundary(usize),
    /// A cell on no process here: the face of a ghost cell at the edge of the ghost layer.
    Open,
}

/// A face: its left cell, the right side, and its geometry.
#[derive(Clone, Debug)]
pub struct Face<const D: usize> {
    /// The cell on the left, the one with the smaller global number.
    pub left: usize,
    /// The right side.
    pub right: Side,
    /// The centroid.
    pub centroid: [f64; D],
    /// The normal from left to right, scaled by the face's area.
    pub normal: [f64; D],
    /// The left cell's centroid reflected across the face, for boundary faces.
    pub ghost: [f64; D],
}

/// The centroids and volumes of a mesh's cells and the faces between them, as PETSc's
/// `DMPlexComputeGeometryFVM`.
///
/// Each face's geometry comes from its left cell's vertex order, so every process that holds a
/// face computes the same bits.
#[derive(Debug)]
pub struct Geometry<const D: usize> {
    pub(crate) faces: Faces,
    pub(crate) face: Vec<Face<D>>,
    pub(crate) centroids: Vec<[f64; D]>,
    pub(crate) volumes: Vec<f64>,
    pub(crate) owned: usize,
    pub(crate) min_radius: f64,
}

fn sub<const D: usize>(a: &[f64; D], b: &[f64; D]) -> [f64; D] {
    std::array::from_fn(|d| a[d] - b[d])
}

fn dot<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    (0..D).map(|d| a[d] * b[d]).sum()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn point<const D: usize>(mesh: &Mesh, v: LocalIndex) -> [f64; D] {
    let x = mesh.vertex(v as usize);
    std::array::from_fn(|d| x[d])
}

/// A polygon's vertices in cyclic order: a quadrilateral face's corners come in tensor order.
fn cyclic(v: &[LocalIndex]) -> Vec<LocalIndex> {
    if v.len() == 4 {
        vec![v[0], v[1], v[3], v[2]]
    } else {
        v.to_vec()
    }
}

/// The area-weighted normal and centroid of a planar or nearly planar polygon in 3-D, by a fan.
fn polygon3(p: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let (mut n, mut c, mut total) = ([0.0; 3], [0.0; 3], 0.0);
    for i in 1..p.len() - 1 {
        let t = cross(sub(&p[i], &p[0]), sub(&p[i + 1], &p[0]));
        let a = 0.5 * dot(&t, &t).sqrt();
        for d in 0..3 {
            n[d] += 0.5 * t[d];
            c[d] += a * (p[0][d] + p[i][d] + p[i + 1][d]) / 3.0;
        }
        total += a;
    }
    (n, c.map(|v| v / total))
}

impl<const D: usize> Geometry<D> {
    /// Computes the geometry of `mesh`. The one-cell faces in the group named `boundary[b]`
    /// become `Side::Boundary(b)`, the first group winning.
    ///
    /// Collective.
    ///
    /// # Errors
    ///
    /// - `ArgWrong` if `D` is not the mesh's dimension, if a name is no group's on any process,
    ///   or if an owned cell has a face on the boundary of no group listed.
    /// - `Comm` if the communication library fails.
    pub fn new(mesh: &Mesh, boundary: &[&str]) -> Result<Self> {
        ensure!(
            mesh.dim() == D,
            ArgWrong,
            "a {D}-D geometry of a {}-D mesh",
            mesh.dim()
        );
        let comm = mesh.comm();
        let faces = mesh.faces();
        let (ncells, owned) = (mesh.num_cells(), mesh.num_owned_cells());
        let mut centroids = Vec::with_capacity(ncells);
        let mut volumes = Vec::with_capacity(ncells);
        let facets = mesh.cell_type().facets();
        for c in 0..ncells {
            let (x, v) = cell_geometry::<D>(mesh, c, &facets);
            centroids.push(x);
            volumes.push(v);
        }
        let mut bc = vec![usize::MAX; faces.len()];
        for (b, name) in boundary.iter().enumerate() {
            let group = mesh.group(name);
            let found = comm.all_reduce(f64::from(u8::from(group.is_some())), ReduceOp::Max)?;
            ensure!(found > 0.0, ArgWrong, "no group named {name}");
            let Some(group) = group else { continue };
            if group.dim() + 1 != D {
                continue;
            }
            for e in group.entities() {
                if let Some(f) = faces.find(e) {
                    if faces.cells(f).1.is_none() && bc[f] == usize::MAX {
                        bc[f] = b;
                    }
                }
            }
        }
        let mut face = Vec::with_capacity(faces.len());
        let mut open = 0usize;
        for (f, &bf) in bc.iter().enumerate().take(faces.len()) {
            let (a, b) = faces.cells(f);
            let (left, right) = match b {
                Some(b) if mesh.global_cell(b) < mesh.global_cell(a) => (b, Side::Cell(a)),
                Some(b) => (a, Side::Cell(b)),
                None if bf != usize::MAX => (a, Side::Boundary(bf)),
                None => {
                    open += usize::from(a < owned);
                    (a, Side::Open)
                }
            };
            let k = faces
                .of_cell(left)
                .iter()
                .position(|&g| g == f)
                .expect("a face of its cell");
            let cv = mesh.cell(left);
            let vs: Vec<LocalIndex> = facets[k].iter().map(|&i| cv[i]).collect();
            let (centroid, mut normal) = face_geometry::<D>(mesh, &vs);
            if dot(&normal, &sub(&centroid, &centroids[left])) < 0.0 {
                normal = normal.map(|v| -v);
            }
            let ci = &centroids[left];
            let a = dot(&sub(&centroid, ci), &normal) / dot(&normal, &normal);
            let ghost = std::array::from_fn(|d| ci[d] + 2.0 * a * normal[d]);
            face.push(Face {
                left,
                right,
                centroid,
                normal,
                ghost,
            });
        }
        let open = comm.all_reduce(open as f64, ReduceOp::Sum)?;
        ensure!(
            open == 0.0,
            ArgWrong,
            "{open} boundary faces of owned cells are in no boundary group"
        );
        let mut r = f64::INFINITY;
        for (c, xc) in centroids.iter().enumerate().take(owned) {
            for &f in faces.of_cell(c) {
                let d = sub(&face[f].centroid, xc);
                r = r.min(dot(&d, &d).sqrt());
            }
        }
        let min_radius = comm.all_reduce(r, ReduceOp::Min)?;
        Ok(Geometry {
            faces,
            face,
            centroids,
            volumes,
            owned,
            min_radius,
        })
    }

    /// The number of cells on this process, ghosts included.
    pub fn num_cells(&self) -> usize {
        self.centroids.len()
    }

    /// The number of cells this process owns, numbered first.
    pub fn num_owned_cells(&self) -> usize {
        self.owned
    }

    /// The centroid of cell `c`.
    pub fn centroid(&self, c: usize) -> &[f64; D] {
        &self.centroids[c]
    }

    /// The volume (area in 2-D) of cell `c`.
    pub fn volume(&self, c: usize) -> f64 {
        self.volumes[c]
    }

    /// The faces on this process.
    pub fn faces(&self) -> &[Face<D>] {
        &self.face
    }

    /// The faces of cell `c`, in the order of its facets.
    pub fn cell_faces(&self, c: usize) -> &[usize] {
        self.faces.of_cell(c)
    }

    /// The smallest distance on any process from an owned cell's centroid to the centroid of
    /// one of its faces, PETSc's `minradius`.
    pub fn min_radius(&self) -> f64 {
        self.min_radius
    }

    /// The cells across the interior faces of cell `c`.
    pub(crate) fn neighbors(&self, c: usize) -> impl Iterator<Item = usize> + '_ {
        self.cell_faces(c)
            .iter()
            .filter_map(move |&f| match self.across(f, c) {
                Side::Cell(o) => Some(o),
                _ => None,
            })
    }

    /// The other side of face `f` seen from cell `c`.
    pub(crate) fn across(&self, f: usize, c: usize) -> Side {
        let face = &self.face[f];
        if face.left == c {
            face.right
        } else {
            Side::Cell(face.left)
        }
    }
}

/// The centroid and the area-scaled normal (orientation from the vertex order) of a face.
fn face_geometry<const D: usize>(mesh: &Mesh, vs: &[LocalIndex]) -> ([f64; D], [f64; D]) {
    match D {
        2 => {
            let (a, b): ([f64; D], [f64; D]) = (point(mesh, vs[0]), point(mesh, vs[1]));
            let c = std::array::from_fn(|d| 0.5 * (a[d] + b[d]));
            let mut n = [0.0; D];
            n[0] = b[1] - a[1];
            n[1] = -(b[0] - a[0]);
            (c, n)
        }
        _ => {
            let p: Vec<[f64; 3]> = cyclic(vs).iter().map(|&v| point(mesh, v)).collect();
            let (n, c) = polygon3(&p);
            (std::array::from_fn(|d| c[d]), std::array::from_fn(|d| n[d]))
        }
    }
}

/// The centroid and volume of cell `c`.
fn cell_geometry<const D: usize>(mesh: &Mesh, c: usize, facets: &[Vec<usize>]) -> ([f64; D], f64) {
    let v = mesh.cell(c);
    match D {
        2 => {
            let p: Vec<[f64; D]> = v.iter().map(|&i| point(mesh, i)).collect();
            let (mut c, mut total) = ([0.0; D], 0.0);
            for i in 1..p.len() - 1 {
                let (e, g) = (sub(&p[i], &p[0]), sub(&p[i + 1], &p[0]));
                let a = 0.5 * (e[0] * g[1] - e[1] * g[0]);
                for d in 0..D {
                    c[d] += a * (p[0][d] + p[i][d] + p[i + 1][d]) / 3.0;
                }
                total += a;
            }
            (c.map(|x| x / total), total.abs())
        }
        _ => {
            let p: Vec<[f64; 3]> = v.iter().map(|&i| point(mesh, i)).collect();
            if p.len() == 4 {
                let vol = tet_volume(&p[0], &p[1], &p[2], &p[3]).abs();
                let c = std::array::from_fn(|d| (p[0][d] + p[1][d] + p[2][d] + p[3][d]) / 4.0);
                return (c, vol);
            }
            let n = p.len() as f64;
            let apex: [f64; 3] = std::array::from_fn(|d| p.iter().map(|q| q[d]).sum::<f64>() / n);
            let (mut c, mut total) = ([0.0; 3], 0.0);
            for facet in facets {
                let local: Vec<LocalIndex> = facet.iter().map(|&i| i as LocalIndex).collect();
                let q: Vec<[f64; 3]> = cyclic(&local).iter().map(|&i| p[i as usize]).collect();
                for i in 1..q.len() - 1 {
                    let vol = tet_volume(&apex, &q[0], &q[i], &q[i + 1]).abs();
                    for d in 0..3 {
                        c[d] += vol * (apex[d] + q[0][d] + q[i][d] + q[i + 1][d]) / 4.0;
                    }
                    total += vol;
                }
            }
            (std::array::from_fn(|d| c[d] / total), total)
        }
    }
}

fn tet_volume(a: &[f64; 3], b: &[f64; 3], c: &[f64; 3], d: &[f64; 3]) -> f64 {
    dot(&cross(sub(b, a), sub(c, a)), &sub(d, a)) / 6.0
}
