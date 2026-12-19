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

/// The unit square (2-D) or cube (3-D) with `n` intervals per side, cut into quadrilaterals or
/// hexahedra and distorted inside by a smooth map that keeps the boundary, so cells are not
/// parallelograms. The sides x = 0 and x = 1 are groups "left" and "right".
pub(crate) fn tensor_cube(dim: usize, n: usize) -> Mesh {
    let m = n + 1;
    let ks = if dim == 3 { m } else { 1 };
    let pi = std::f64::consts::PI;
    let mut coords = Vec::new();
    for k in 0..ks {
        for j in 0..m {
            for i in 0..m {
                let x: Vec<f64> = [i, j, k][..dim]
                    .iter()
                    .map(|&a| a as f64 / n as f64)
                    .collect();
                let bump: f64 = x.iter().map(|&t| (pi * t).sin()).product();
                for (d, &xd) in x.iter().enumerate() {
                    coords.push(xd + 0.08 * [1.0, -0.5, 0.7][d] * bump);
                }
            }
        }
    }
    let id = |i: usize, j: usize, k: usize| (i + m * (j + m * k)) as LocalIndex;
    let mut cells = Vec::new();
    for k in 0..(if dim == 3 { n } else { 1 }) {
        for j in 0..n {
            for i in 0..n {
                for kk in [k, k + 1].iter().take(dim - 1) {
                    cells.extend([id(i, j, *kk), id(i + 1, j, *kk), id(i + 1, j + 1, *kk)]);
                    cells.push(id(i, j + 1, *kk));
                }
            }
        }
    }
    let mut groups = Vec::new();
    for (name, i) in [("left", 0), ("right", n)] {
        let mut members = Vec::new();
        for k in 0..(if dim == 3 { n } else { 1 }) {
            for j in 0..n {
                if dim == 2 {
                    members.extend([id(i, j, 0), id(i, j + 1, 0)]);
                } else {
                    members.extend([id(i, j, k), id(i, j + 1, k), id(i, j + 1, k + 1)]);
                    members.push(id(i, j, k + 1));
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
    let ct = CellType::tensor(dim).unwrap();
    Mesh::from_arrays(&Comm::serial(), ct, cells, coords, groups).unwrap()
}
