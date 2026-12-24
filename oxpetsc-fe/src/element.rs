//! Lagrange elements on the reference simplex, square, and cube.

use crate::Quadrature;
use oxpetsc_dm::{CellType, TENSOR_CORNERS};

/// The local edges of a simplex with `n` vertices, as vertex pairs in lexicographic order.
pub(crate) fn local_edges(n: usize) -> &'static [(usize, usize)] {
    match n {
        2 => &[(0, 1)],
        3 => &[(0, 1), (0, 2), (1, 2)],
        _ => &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
    }
}

/// The local vertices of the entity of each node of a cell of degree 1 or 2: the vertices, then
/// for degree 2 the edges ([`CellType::edges`]), and on quadrilaterals and hexahedra also the
/// faces of a hexahedron ([`CellType::facets`]) and the cell itself. A node lies at the mean of
/// its entity's vertices.
pub(crate) fn node_entities(cell: CellType, degree: usize) -> Vec<Vec<usize>> {
    let nv = cell.vertices();
    let mut entities: Vec<Vec<usize>> = (0..nv).map(|v| vec![v]).collect();
    if degree == 2 {
        entities.extend(cell.edges().into_iter().map(|(i, j)| vec![i, j]));
        if !cell.is_simplex() {
            if cell.dim() == 3 {
                entities.extend(cell.facets());
            }
            entities.push((0..nv).collect());
        }
    }
    entities
}

/// The basis functions of P1 or P2 (simplices), or Q1 or Q2 (quadrilaterals and hexahedra),
/// Lagrange elements and their reference gradients at the points of a quadrature rule, the nodes
/// in the order of [`node_entities`].
#[derive(Clone, Debug)]
pub(crate) struct Tabulation {
    pub(crate) nodes: usize,
    // values[q * nodes + n]
    pub(crate) values: Vec<f64>,
    // grads[(q * nodes + n) * dim + d]
    pub(crate) grads: Vec<f64>,
}

impl Tabulation {
    /// The tabulations `tabs`, of the same nodes, one after another.
    pub(crate) fn concat(tabs: impl Iterator<Item = Tabulation>) -> Tabulation {
        let mut all = Tabulation {
            nodes: 0,
            values: Vec::new(),
            grads: Vec::new(),
        };
        for t in tabs {
            all.nodes = t.nodes;
            all.values.extend(t.values);
            all.grads.extend(t.grads);
        }
        all
    }

    /// The basis of `cell` of `degree` at the points of `quad`, a rule on the same reference cell.
    pub(crate) fn new(cell: CellType, degree: usize, quad: &Quadrature) -> Tabulation {
        if cell.is_simplex() {
            Tabulation::lagrange(degree, quad)
        } else {
            Tabulation::tensor(cell, degree, quad)
        }
    }

    /// Products of 1-D Lagrange polynomials through the nodes at 0 and 1 (degree 1), or 0, 1/2,
    /// and 1 (degree 2), one factor per coordinate.
    fn tensor(cell: CellType, degree: usize, quad: &Quadrature) -> Tabulation {
        let dim = cell.dim();
        // The reference position of each node: the mean of its entity's corners.
        let corner = |v: usize| {
            let b = TENSOR_CORNERS
                .iter()
                .position(|&c| c == v)
                .expect("a corner");
            (0..dim).map(move |a| ((b >> a) & 1) as f64)
        };
        let positions: Vec<Vec<f64>> = node_entities(cell, degree)
            .iter()
            .map(|e| {
                let mut p = vec![0.0; dim];
                for &v in e {
                    for (pa, c) in p.iter_mut().zip(corner(v)) {
                        *pa += c / e.len() as f64;
                    }
                }
                p
            })
            .collect();
        // The 1-D polynomial that is 1 at node position `at` and 0 at the others, and its
        // derivative, at t.
        let line = |at: f64, t: f64| -> (f64, f64) {
            if degree == 1 {
                if at == 0.0 { (1.0 - t, -1.0) } else { (t, 1.0) }
            } else if at == 0.0 {
                ((1.0 - t) * (1.0 - 2.0 * t), 4.0 * t - 3.0)
            } else if at == 1.0 {
                (t * (2.0 * t - 1.0), 4.0 * t - 1.0)
            } else {
                (4.0 * t * (1.0 - t), 4.0 - 8.0 * t)
            }
        };
        let nodes = positions.len();
        let (mut values, mut grads) = (Vec::new(), Vec::new());
        for q in 0..quad.len() {
            let x = quad.point(q);
            for p in &positions {
                let f: Vec<(f64, f64)> = (0..dim).map(|a| line(p[a], x[a])).collect();
                values.push(f.iter().map(|v| v.0).product());
                for d in 0..dim {
                    let g: f64 = (0..dim)
                        .map(|a| if a == d { f[a].1 } else { f[a].0 })
                        .product();
                    grads.push(g);
                }
            }
        }
        Tabulation {
            nodes,
            values,
            grads,
        }
    }

    pub(crate) fn lagrange(degree: usize, quad: &Quadrature) -> Tabulation {
        let dim = quad.dim();
        let nv = dim + 1;
        let edges = local_edges(nv);
        let nodes = if degree == 1 { nv } else { nv + edges.len() };
        // Reference gradient of barycentric coordinate i.
        let dl = |i: usize, d: usize| match i {
            0 => -1.0,
            _ if i == d + 1 => 1.0,
            _ => 0.0,
        };
        let (mut values, mut grads) = (Vec::new(), Vec::new());
        for q in 0..quad.len() {
            let l = quad.barycentric(q);
            for (i, &li) in l.iter().enumerate() {
                if degree == 1 {
                    values.push(li);
                    grads.extend((0..dim).map(|d| dl(i, d)));
                } else {
                    values.push(li * (2.0 * li - 1.0));
                    grads.extend((0..dim).map(|d| (4.0 * li - 1.0) * dl(i, d)));
                }
            }
            if degree == 2 {
                for &(i, j) in edges {
                    values.push(4.0 * l[i] * l[j]);
                    grads.extend((0..dim).map(|d| 4.0 * (l[j] * dl(i, d) + l[i] * dl(j, d))));
                }
            }
        }
        Tabulation {
            nodes,
            values,
            grads,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bases_are_partitions_of_unity_and_reproduce_linears() {
        for dim in [2, 3] {
            let quad = Quadrature::simplex(dim, 4).unwrap();
            for degree in [1, 2] {
                let t = Tabulation::lagrange(degree, &quad);
                let nv = dim + 1;
                // Node positions in reference coordinates.
                let mut pos: Vec<Vec<f64>> = (0..nv)
                    .map(|i| {
                        (0..dim)
                            .map(|d| if i == d + 1 { 1.0 } else { 0.0 })
                            .collect()
                    })
                    .collect();
                if degree == 2 {
                    for &(i, j) in local_edges(nv) {
                        let m = (0..dim).map(|d| 0.5 * (pos[i][d] + pos[j][d])).collect();
                        pos.push(m);
                    }
                }
                for q in 0..quad.len() {
                    let x = &quad.barycentric(q)[1..];
                    let v = &t.values[q * t.nodes..][..t.nodes];
                    assert!((v.iter().sum::<f64>() - 1.0).abs() < 1e-14);
                    for d in 0..dim {
                        // sum_n phi_n x_n = x and sum_n grad phi_n x_n = e_d.
                        let s: f64 = (0..t.nodes).map(|n| v[n] * pos[n][d]).sum();
                        assert!((s - x[d]).abs() < 1e-14);
                        for e in 0..dim {
                            let g: f64 = (0..t.nodes)
                                .map(|n| t.grads[(q * t.nodes + n) * dim + e] * pos[n][d])
                                .sum();
                            assert!((g - if d == e { 1.0 } else { 0.0 }).abs() < 1e-14);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tensor_bases_are_partitions_of_unity_and_reproduce_multilinears() {
        for cell in [CellType::Quadrilateral, CellType::Hexahedron] {
            let dim = cell.dim();
            let quad = Quadrature::tensor(dim, 5).unwrap();
            for degree in [1, 2] {
                let t = Tabulation::new(cell, degree, &quad);
                assert_eq!(
                    t.nodes,
                    if degree == 1 {
                        1 << dim
                    } else {
                        3usize.pow(dim as u32)
                    }
                );
                // Node positions: means of the corners of their entities.
                let corner = |v: usize| {
                    let b = TENSOR_CORNERS.iter().position(|&c| c == v).unwrap();
                    (0..dim).map(|a| ((b >> a) & 1) as f64).collect::<Vec<_>>()
                };
                let pos: Vec<Vec<f64>> = node_entities(cell, degree)
                    .iter()
                    .map(|e| {
                        (0..dim)
                            .map(|a| e.iter().map(|&v| corner(v)[a]).sum::<f64>() / e.len() as f64)
                            .collect()
                    })
                    .collect();
                // The product x_0 x_1 (x_2) is in every space, and so is each coordinate.
                let f = |x: &[f64]| x.iter().product::<f64>();
                for q in 0..quad.len() {
                    let x = quad.point(q);
                    let v = &t.values[q * t.nodes..][..t.nodes];
                    assert!((v.iter().sum::<f64>() - 1.0).abs() < 1e-14);
                    let s: f64 = (0..t.nodes).map(|n| v[n] * f(&pos[n])).sum();
                    assert!((s - f(x)).abs() < 1e-14);
                    // The gradient of x_d is e_d, so its d-th entry is 1.
                    let mut g = [0.0; 3];
                    for (n, p) in pos.iter().enumerate() {
                        let gn = &t.grads[(q * t.nodes + n) * dim..][..dim];
                        for ((gd, &gr), &pd) in g.iter_mut().zip(gn).zip(p) {
                            *gd += gr * pd;
                        }
                    }
                    assert!(g[..dim].iter().all(|gd| (gd - 1.0).abs() < 1e-13));
                }
            }
        }
    }
}
