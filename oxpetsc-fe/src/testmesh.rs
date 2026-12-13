//! Meshes for unit tests.

use oxpetsc_core::{Comm, LocalIndex};
use oxpetsc_dm::{CellType, Mesh};

/// The unit square (2-D) or cube (3-D) with `n` intervals per side, cut into simplices.
pub(crate) fn cube(dim: usize, n: usize) -> Mesh {
    let m = n + 1;
    let mut coords = Vec::new();
    let ks = if dim == 3 { m } else { 1 };
    for k in 0..ks {
        for j in 0..m {
            for i in 0..m {
                coords.extend([i as f64 / n as f64, j as f64 / n as f64]);
                if dim == 3 {
                    coords.push(k as f64 / n as f64);
                }
            }
        }
    }
    let id = |i: usize, j: usize, k: usize| (i + m * (j + m * k)) as LocalIndex;
    let mut cells = Vec::new();
    let kc = if dim == 3 { n } else { 1 };
    for k in 0..kc {
        for j in 0..n {
            for i in 0..n {
                if dim == 2 {
                    cells.extend([id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0)]);
                    cells.extend([id(i, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0)]);
                } else {
                    // Kuhn's six tetrahedra: paths from corner 0 to corner 7 along the axes.
                    for perm in [
                        [0, 1, 2],
                        [0, 2, 1],
                        [1, 0, 2],
                        [1, 2, 0],
                        [2, 0, 1],
                        [2, 1, 0],
                    ] {
                        let mut p = [i, j, k];
                        cells.push(id(p[0], p[1], p[2]));
                        for &a in &perm {
                            p[a] += 1;
                            cells.push(id(p[0], p[1], p[2]));
                        }
                    }
                }
            }
        }
    }
    // The sides x = 0 and x = 1 as groups "left" and "right".
    let mut groups = Vec::new();
    for (name, side) in [("left", 0.0), ("right", 1.0)] {
        let mut members = Vec::new();
        for cell in cells.chunks_exact(dim + 1) {
            for skip in 0..=dim {
                let f: Vec<LocalIndex> =
                    (0..=dim).filter(|&i| i != skip).map(|i| cell[i]).collect();
                if f.iter().all(|&v| coords[v as usize * dim] == side) {
                    members.extend(f);
                }
            }
        }
        groups.push(oxpetsc_dm::Group::new(
            Some(name.into()),
            1,
            dim - 1,
            members,
        ));
    }
    let ct = CellType::simplex(dim).unwrap();
    Mesh::from_arrays(&Comm::serial(), ct, cells, coords, groups).unwrap()
}
