//! Levels of a space for multigrid: the same space on the coarser meshes of a refined mesh, or
//! for a degree-2 space on an unrefined mesh, degree 1 below it (p-multigrid).

use crate::element::{Tabulation, node_entities};
use crate::space::Spec;
use crate::{Quadrature, Space};
use oxpetsc_core::{GlobalIndex, Result, Scalar, bail, ensure};
use oxpetsc_dm::{CellType, Mesh, TENSOR_CORNERS};
use oxpetsc_ksp::Split;
use oxpetsc_ksp::mg::Hierarchy;
use oxpetsc_mat::{CsrMat, MatBuilder};
use oxpetsc_vec::{Layout, Sf};
use std::sync::{Arc, OnceLock};

/// The levels of `space` for multigrid: [`MeshLevels`] on a refined mesh that keeps its coarser
/// meshes, else [`DegreeLevels`] for degree 2, else none.
pub(crate) fn hierarchy<T: Scalar>(space: &Space<'_>) -> Option<Arc<dyn Hierarchy<T>>> {
    if let Some(h) = MeshLevels::<T>::new(space) {
        return Some(Arc::new(h));
    }
    DegreeLevels::<T>::new(space).map(|h| Arc::new(h) as Arc<dyn Hierarchy<T>>)
}

/// A row of an interpolation: a free value the process owns, its component, and the coarse
/// cell its node lies in with the node's reference coordinates there.
struct Row {
    row: GlobalIndex,
    component: usize,
    cell: usize,
    x: [f64; 3],
}

/// The reference coordinates of local vertex `v` of `cell`.
fn reference_vertex(cell: CellType, v: usize) -> [f64; 3] {
    let mut x = [0.0; 3];
    if cell.is_simplex() {
        if v > 0 {
            x[v - 1] = 1.0;
        }
    } else {
        let b = TENSOR_CORNERS[v];
        for (a, xa) in x.iter_mut().enumerate().take(cell.dim()) {
            *xa = ((b >> a) & 1) as f64;
        }
    }
    x
}

/// The rows of the interpolation onto `space`, whose mesh keeps its coarser mesh.
fn rows(space: &Space<'_>) -> Vec<Row> {
    let mesh = space.mesh();
    let cell = mesh.cell_type();
    let children = cell.children();
    let entities = node_entities(cell, space.degree());
    let (nc, owned) = (space.components(), space.owned_free as i64);
    let start = space.layout().start();
    let mut seen = vec![false; space.num_nodes()];
    let mut rows = Vec::new();
    for c in 0..mesh.num_cells() {
        let (parent, child) = mesh.parent(c).expect("a refined mesh");
        for (i, &n) in space.cell_nodes(c).iter().enumerate() {
            let n = n as usize;
            if std::mem::replace(&mut seen[n], true) {
                continue;
            }
            let slots = &space.slots[n * nc..(n + 1) * nc];
            if !slots.iter().any(|s| (0..owned).contains(s)) {
                continue;
            }
            // The node is the mean of child vertices, each the mean of parent vertices.
            let mut x = [0.0; 3];
            for &j in &entities[i] {
                let parents = &children[child][j];
                let w = 1.0 / (parents.len() * entities[i].len()) as f64;
                for &v in parents {
                    for (xa, r) in x.iter_mut().zip(reference_vertex(cell, v)) {
                        *xa += w * r;
                    }
                }
            }
            for (component, &s) in slots.iter().enumerate() {
                if (0..owned).contains(&s) {
                    rows.push(Row {
                        row: start + s,
                        component,
                        cell: parent,
                        x,
                    });
                }
            }
        }
    }
    rows
}

/// The interpolation from `coarse` onto the rows of a finer space with layout `fine`: each
/// row's component of the coarse basis of its cell at its point. Constrained coarse values
/// give nothing, since corrections vanish there.
#[track_caller]
fn interpolation<T: Scalar>(
    rows: &[Row],
    fine: &Arc<Layout>,
    coarse: &Space<'_>,
) -> Result<CsrMat<T>> {
    let cell = coarse.mesh().cell_type();
    let dim = cell.dim();
    let points = rows.iter().flat_map(|r| r.x[..dim].to_vec()).collect();
    let at = Quadrature::at_points(dim, !cell.is_simplex(), points);
    let tabs = [
        Some(Tabulation::new(cell, 1, &at)),
        (coarse.degree() == 2).then(|| Tabulation::new(cell, 2, &at)),
    ];
    let (nc, owned) = (coarse.components(), coarse.owned_free);
    let start = coarse.layout().start();
    let mut m = MatBuilder::new(fine, coarse.layout())?;
    for (q, r) in rows.iter().enumerate() {
        let degree = if coarse.is_low(r.component) {
            1
        } else {
            coarse.degree()
        };
        let tab = tabs[degree - 1].as_ref().expect("tabulated");
        let nodes = &coarse.cell_nodes(r.cell)[..tab.nodes];
        for (j, &n) in nodes.iter().enumerate() {
            let w = tab.values[q * tab.nodes + j];
            let s = coarse.slots[n as usize * nc + r.component];
            if w.abs() < 1e-12 || s < 0 {
                continue;
            }
            let s = s as usize;
            let col = if s < owned {
                start + s as GlobalIndex
            } else {
                coarse.ghosts()[s - owned]
            };
            m.add(r.row, col, T::from_f64(w))?;
        }
    }
    m.assemble()
}

/// The same space on each coarser mesh of a refined mesh ([`Mesh::coarser`]), as a
/// [`Hierarchy`] with a level per mesh. A fine node takes the coarse values of its parent cell
/// through the coarse basis at its position there. The coarse spaces and the interpolations
/// are built at first use.
pub(crate) struct MeshLevels<T: Scalar>(Arc<Levels<T>>);

struct Levels<T: Scalar> {
    spec: Spec,
    // The coarser meshes, finest first.
    meshes: Vec<Arc<Mesh>>,
    rows: Vec<Row>,
    layout: Arc<Layout>,
    // The fields' local indices on the finest mesh.
    fields: Vec<Split>,
    // The interpolations and the fields' local indices on each coarser mesh, finest first.
    built: OnceLock<Built<T>>,
}

/// The interpolations and each coarser mesh's fields, finest first.
type Built<T> = (Vec<CsrMat<T>>, Vec<Vec<Split>>);

/// The local indices of each field of `space`.
fn fields(space: &Space<'_>) -> Vec<Split> {
    space.splits(&[]).unwrap_or_default()
}

impl<T: Scalar> MeshLevels<T> {
    /// The levels of `space`, or `None` if its mesh keeps no coarser mesh.
    pub(crate) fn new(space: &Space<'_>) -> Option<Self> {
        let mut meshes = vec![space.mesh().coarser()?.clone()];
        while let Some(m) = meshes.last().expect("a mesh").coarser() {
            meshes.push(m.clone());
        }
        Some(MeshLevels(Arc::new(Levels {
            spec: space.spec.clone(),
            meshes,
            rows: rows(space),
            layout: space.layout().clone(),
            fields: fields(space),
            built: OnceLock::new(),
        })))
    }
}

impl<T: Scalar> Levels<T> {
    /// The interpolations and the coarse fields, finest first. Collective.
    #[track_caller]
    fn built(&self) -> Result<&Built<T>> {
        if let Some(b) = self.built.get() {
            return Ok(b);
        }
        let spaces = self
            .meshes
            .iter()
            .map(|m| self.spec.build(m))
            .collect::<Result<Vec<_>>>()?;
        let mut mats = vec![interpolation(&self.rows, &self.layout, &spaces[0])?];
        for pair in spaces.windows(2) {
            mats.push(interpolation(&rows(&pair[0]), pair[0].layout(), &pair[1])?);
        }
        let fields = spaces.iter().map(fields).collect();
        Ok(self.built.get_or_init(|| (mats, fields)))
    }

    fn levels(&self, levels: usize) -> Result<usize> {
        let n = self.meshes.len() + 1;
        ensure!(
            (1..=n).contains(&levels),
            OutOfRange,
            "the mesh has {n} levels, not {levels}"
        );
        Ok(levels - 1)
    }
}

impl<T: Scalar> Hierarchy<T> for MeshLevels<T> {
    fn default_levels(&self) -> usize {
        self.0.meshes.len() + 1
    }

    fn max_levels(&self) -> Option<usize> {
        Some(self.0.meshes.len() + 1)
    }

    fn interpolations(&self, levels: usize) -> Result<Vec<CsrMat<T>>> {
        let k = self.0.levels(levels)?;
        Ok(self.0.built()?.0[..k].iter().rev().cloned().collect())
    }

    fn field(&self, name: &str) -> Option<Arc<dyn Hierarchy<T>>> {
        let index = self.0.fields.iter().position(|f| f.name() == name)?;
        Some(Arc::new(FieldLevels {
            levels: self.0.clone(),
            index,
            built: OnceLock::new(),
        }))
    }
}

/// The levels of one field of a [`MeshLevels`]: its interpolations restricted to the field's
/// values on both meshes, built at first use.
struct FieldLevels<T: Scalar> {
    levels: Arc<Levels<T>>,
    index: usize,
    built: OnceLock<Vec<CsrMat<T>>>,
}

impl<T: Scalar> FieldLevels<T> {
    /// The restricted interpolations, finest first. Collective.
    #[track_caller]
    fn built(&self) -> Result<&[CsrMat<T>]> {
        if let Some(b) = self.built.get() {
            return Ok(b);
        }
        let (mats, coarse) = self.levels.built()?;
        let comm = self.levels.layout.comm();
        let fine = std::iter::once(&self.levels.fields).chain(coarse);
        let indices: Vec<&[usize]> = fine.map(|f| f[self.index].indices()).collect();
        let layouts = indices
            .iter()
            .map(|ix| Layout::from_local(comm, ix.len()))
            .collect::<Result<Vec<_>>>()?;
        let restricted = mats
            .iter()
            .enumerate()
            .map(|(l, m)| m.submatrix(indices[l], &layouts[l], indices[l + 1], &layouts[l + 1]))
            .collect::<Result<Vec<_>>>()?;
        Ok(self.built.get_or_init(|| restricted))
    }
}

impl<T: Scalar> Hierarchy<T> for FieldLevels<T> {
    fn default_levels(&self) -> usize {
        self.levels.meshes.len() + 1
    }

    fn max_levels(&self) -> Option<usize> {
        Some(self.levels.meshes.len() + 1)
    }

    fn interpolations(&self, levels: usize) -> Result<Vec<CsrMat<T>>> {
        let k = self.levels.levels(levels)?;
        Ok(self.built()?[..k].iter().rev().cloned().collect())
    }
}

/// Degree 2 over degree 1 on one mesh (P2 over P1, Q2 over Q1), as a [`Hierarchy`] of two
/// levels. The degree-1 values are the degree-2 values at the vertices, with the same
/// constraints; degree 1 interpolates onto degree 2 exactly, each other node taking the mean of
/// its entity's vertices (an edge's ends, a face's or cell's corners). The matrices are built at
/// first use.
pub(crate) struct DegreeLevels<T: Scalar> {
    // Per node and component of the degree-2 space: the free slot, or negative if constrained.
    slots: Vec<i64>,
    components: usize,
    // Nodes below this are vertices; node n has the vertices parents[ptr[n - vertices]..].
    vertices: usize,
    ptr: Vec<usize>,
    parents: Vec<u32>,
    owned: usize,
    layout: Arc<Layout>,
    sf: Arc<Sf>,
    // The interpolation from degree 1 to 2 and the injection back.
    matrices: OnceLock<(CsrMat<T>, CsrMat<T>)>,
}

impl<T: Scalar> DegreeLevels<T> {
    /// The levels of `space`, or `None` if it has degree 1.
    pub(crate) fn new(space: &Space<'_>) -> Option<Self> {
        if space.degree() != 2 || space.mixed {
            return None;
        }
        let vertices = space.mesh().num_vertices();
        let (mut ptr, mut parents) = (vec![0], Vec::new());
        for n in vertices..space.num_nodes() {
            parents.extend_from_slice(space.node_vertices(n));
            ptr.push(parents.len());
        }
        Some(DegreeLevels {
            slots: space.slots.clone(),
            components: space.components(),
            vertices,
            ptr,
            parents,
            owned: space.owned_free,
            layout: space.layout().clone(),
            sf: space.sf().clone(),
            matrices: OnceLock::new(),
        })
    }

    /// The interpolation and the injection. Collective.
    #[track_caller]
    fn matrices(&self) -> Result<&(CsrMat<T>, CsrMat<T>)> {
        if let Some(m) = self.matrices.get() {
            return Ok(m);
        }
        let nc = self.components;
        let owned = 0..self.owned as i64;
        // P1 numbers the owned free vertex values in slot order.
        let mut vertex_slots: Vec<i64> = self.slots[..self.vertices * nc]
            .iter()
            .copied()
            .filter(|s| owned.contains(s))
            .collect();
        vertex_slots.sort_unstable();
        let mut p1 = vec![-1 as GlobalIndex; self.owned];
        let mut n1 = 0;
        for s in vertex_slots {
            p1[s as usize] = n1;
            n1 += 1;
        }
        let coarse = Layout::from_local(self.layout.comm(), n1 as usize)?;
        for v in p1.iter_mut().filter(|v| **v >= 0) {
            *v += coarse.start();
        }
        let mut ghosts = vec![-1; self.sf.nleaves()];
        self.sf.bcast(&p1, &mut ghosts)?;
        let p1_of = |s: i64| -> Option<GlobalIndex> {
            let s = usize::try_from(s).ok()?;
            let g = if s < self.owned {
                p1[s]
            } else {
                ghosts[s - self.owned]
            };
            (g >= 0).then_some(g)
        };
        let fine_start = self.layout.start();
        let mut interp = MatBuilder::new(&self.layout, &coarse)?;
        let mut inject = MatBuilder::new(&coarse, &self.layout)?;

        for (i, &s) in self.slots.iter().enumerate() {
            if !owned.contains(&s) {
                continue;
            }
            let (node, k) = (i / nc, i % nc);
            let row = fine_start + s;
            if node < self.vertices {
                let col = p1_of(s).expect("owned vertex values are in P1");
                interp.add(row, col, T::one())?;
                inject.add(col, row, T::one())?;
            } else {
                // Constrained vertices give nothing: corrections vanish there.
                let h = node - self.vertices;
                let ends = &self.parents[self.ptr[h]..self.ptr[h + 1]];
                let weight = T::from_f64(1.0 / ends.len() as f64);
                for &end in ends {
                    if let Some(col) = p1_of(self.slots[end as usize * nc + k]) {
                        interp.add(row, col, weight)?;
                    }
                }
            }
        }
        let built = (interp.assemble()?, inject.assemble()?);
        Ok(self.matrices.get_or_init(|| built))
    }
}

impl<T: Scalar> Hierarchy<T> for DegreeLevels<T> {
    fn default_levels(&self) -> usize {
        2
    }

    fn max_levels(&self) -> Option<usize> {
        Some(2)
    }

    fn interpolations(&self, levels: usize) -> Result<Vec<CsrMat<T>>> {
        match levels {
            1 => Ok(Vec::new()),
            2 => Ok(vec![self.matrices()?.0.clone()]),
            _ => bail!(
                OutOfRange,
                "a degree-2 space has 2 degree levels, not {levels}"
            ),
        }
    }

    fn injections(&self, levels: usize) -> Result<Option<Vec<CsrMat<T>>>> {
        match levels {
            1 => Ok(Some(Vec::new())),
            _ => Ok(Some(vec![self.matrices()?.1.clone()])),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SpaceBuilder;
    use crate::testmesh::{cube, tensor_cube};
    use oxpetsc_vec::Vector;

    /// Interpolation from the coarser meshes reproduces linear functions, and on simplices of
    /// degree 2 quadratic ones, with Taylor-Hood fields too.
    #[test]
    fn mesh_interpolation_is_exact() {
        for (dim, tensor, degree, mixed) in [
            (2, false, 1, false),
            (3, false, 2, false),
            (2, true, 2, false),
            (3, true, 1, false),
            (2, false, 2, true),
            (3, true, 2, true),
        ] {
            let mesh = if tensor {
                tensor_cube(dim, 2)
            } else {
                cube(dim, 2)
            };
            let mesh = mesh.refine().unwrap().refine().unwrap();
            let builder = SpaceBuilder::new(&mesh);
            let space = if mixed {
                builder.field("u", dim, 2).field("p", 1, 1)
            } else {
                builder.degree(degree).components(2)
            }
            .build()
            .unwrap();
            let levels = MeshLevels::<f64>::new(&space).unwrap();
            assert_eq!(levels.default_levels(), 3);
            let p = levels.interpolations(3).unwrap();
            let mid = space.spec.build(mesh.coarser().unwrap()).unwrap();
            let low = space
                .spec
                .build(mesh.coarser().unwrap().coarser().unwrap())
                .unwrap();
            let quadratic = degree == 2 && !tensor && !mixed;
            let f = |x: &[f64]| {
                let q = if quadratic { x[0] * x[dim - 1] } else { 0.0 };
                let mut v = vec![1.0 + x[0] - 2.0 * x[dim - 1] + q, 3.0 * x[1]];
                v.resize(space.components(), 0.5 - x[0]);
                v
            };
            let fill = |s: &Space<'_>| {
                let mut u = s.global_vector::<f64>();
                s.interpolate(f, &mut u).unwrap();
                u
            };
            let (u0, u1, u2) = (fill(&low), fill(&mid), fill(&space));
            for (pm, coarse, fine) in [(&p[0], &u0, &u1), (&p[1], &u1, &u2)] {
                let mut got = Vector::new(pm.rows());
                pm.mult(coarse, &mut got).unwrap();
                let pairs = got.as_slice().iter().zip(fine.as_slice());
                let err = pairs.fold(0.0, |e: f64, (a, b)| e.max((a - b).abs()));
                assert!(
                    err < 1e-13,
                    "dim {dim} {tensor} {degree} {mixed}: error {err}"
                );
            }
            if !mixed {
                continue;
            }
            // The velocity's levels act as those of a velocity-only space.
            assert!(levels.field("q").is_none());
            let p = levels.field("u").unwrap().interpolations(3).unwrap();
            let fill = |m: &Mesh| {
                let s = SpaceBuilder::new(m)
                    .degree(2)
                    .components(dim)
                    .build()
                    .unwrap();
                let mut u = s.global_vector::<f64>();
                s.interpolate(|x| f(x)[..dim].to_vec(), &mut u).unwrap();
                u
            };
            let mid = mesh.coarser().unwrap();
            let (u0, u1, u2) = (fill(mid.coarser().unwrap()), fill(mid), fill(&mesh));
            for (pm, coarse, fine) in [(&p[0], &u0, &u1), (&p[1], &u1, &u2)] {
                let mut got = Vector::new(pm.rows());
                pm.mult(coarse, &mut got).unwrap();
                let pairs = got.as_slice().iter().zip(fine.as_slice());
                let err = pairs.fold(0.0, |e: f64, (a, b)| e.max((a - b).abs()));
                assert!(err < 1e-13, "velocity, dim {dim} {tensor}: error {err}");
            }
        }
    }

    /// Linear functions that vanish where constrained are reproduced on degree 2, and injection
    /// undoes interpolation, on simplices and on distorted quadrilaterals and hexahedra.
    #[test]
    fn interpolation_is_exact_on_degree_1() {
        for (dim, tensor) in [(2, false), (3, false), (2, true), (3, true)] {
            let mesh = if tensor {
                tensor_cube(dim, 3)
            } else {
                cube(dim, 3)
            };
            let space = SpaceBuilder::new(&mesh)
                .degree(2)
                .components(2)
                .dirichlet_components("left", &[1])
                .build()
                .unwrap();
            let levels = DegreeLevels::<f64>::new(&space).unwrap();
            let (p, r) = levels.matrices().unwrap();
            // The P1 values: every vertex but the constrained ones on x = 0.
            let left = 4usize.pow(dim as u32 - 1);
            assert_eq!(
                p.cols().global_size() as usize,
                2 * mesh.num_vertices() - left
            );
            let mut fine = space.global_vector::<f64>();
            let f = |x: &[f64]| vec![1.0 + x[0] - 2.0 * x[dim - 1], 3.0 * x[0]];
            space.interpolate(f, &mut fine).unwrap();
            let mut coarse = Vector::new(p.cols());
            r.mult(&fine, &mut coarse).unwrap();
            let mut back = space.global_vector::<f64>();
            p.mult(&coarse, &mut back).unwrap();
            let pairs = back.as_slice().iter().zip(fine.as_slice());
            let err = pairs.fold(0.0, |e: f64, (a, b)| e.max((a - b).abs()));
            assert!(err < 1e-14, "dim {dim} {tensor}: error {err}");
        }
    }
}
