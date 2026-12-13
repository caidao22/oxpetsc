//! Lagrange elements on the reference simplex.

use crate::Quadrature;

/// The local edges of a simplex with `n` vertices, as vertex pairs in lexicographic order.
pub(crate) fn local_edges(n: usize) -> &'static [(usize, usize)] {
    match n {
        2 => &[(0, 1)],
        3 => &[(0, 1), (0, 2), (1, 2)],
        _ => &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
    }
}

/// The basis functions of P1 or P2 Lagrange elements and their reference gradients at the
/// points of a quadrature rule. The nodes are the vertices, then for P2 the edge midpoints in
/// the order of [`local_edges`].
#[derive(Clone, Debug)]
pub(crate) struct Tabulation {
    pub(crate) nodes: usize,
    // values[q * nodes + n]
    pub(crate) values: Vec<f64>,
    // grads[(q * nodes + n) * dim + d]
    pub(crate) grads: Vec<f64>,
}

impl Tabulation {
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
}
