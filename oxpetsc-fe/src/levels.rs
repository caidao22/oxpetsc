//! The degree levels of a degree-2 space for multigrid (p-multigrid): degree 1 on the same mesh
//! below it.

use crate::Space;
use oxpetsc_core::{GlobalIndex, Result, Scalar, bail};
use oxpetsc_ksp::mg::Hierarchy;
use oxpetsc_mat::{CsrMat, MatBuilder};
use oxpetsc_vec::{Layout, Sf};
use std::sync::{Arc, OnceLock};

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
        let vertex_slots = &self.slots[..self.vertices * nc];
        let mut p1 = vec![-1 as GlobalIndex; self.owned];
        let mut n1 = 0;
        for &s in vertex_slots.iter().filter(|s| owned.contains(s)) {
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
