//! Quadrature on the reference simplex, square, and cube.

use oxpetsc_core::{Result, bail};

/// A quadrature rule on the reference simplex `x_i >= 0, x_1 + ... + x_d <= 1`, or on the
/// reference square or cube `[0, 1]^d` ([`Quadrature::tensor`]).
///
/// The rules are the fully symmetric rules with the fewest points, the ones C PETSc uses by
/// default: Witherden and Vincent's for triangles (doi:10.1016/j.camwa.2015.03.017) and
/// Jaśkowiec and Sukumar's for tetrahedra (doi:10.1002/nme.6313), and Gauss-Legendre rules on
/// segments, for the facets of triangles. A symmetric rule gives the same points whatever the
/// order of a cell's vertices.
///
/// Rules on the square and cube are products of Gauss-Legendre rules, as C PETSc's
/// `PetscDTGaussTensorQuadrature`.
#[derive(Clone, Debug, PartialEq)]
pub struct Quadrature {
    dim: usize,
    degree: usize,
    tensor: bool,
    // Barycentric coordinates, dim + 1 per point (simplices only).
    bary: Vec<f64>,
    // Reference coordinates, dim per point.
    points: Vec<f64>,
    weights: Vec<f64>,
}

/// The nodes and weights of the Gauss-Legendre rule with `n` points on `[0, 1]`, by Newton's
/// method on the Legendre polynomial, mirrored so the rule is exactly symmetric.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    // P_n(t) and P_n'(t) by the three-term recurrence.
    let legendre = |t: f64| {
        let (mut p0, mut p1) = (1.0, t);
        for k in 2..=n {
            let p2 = ((2 * k - 1) as f64 * t * p1 - (k - 1) as f64 * p0) / k as f64;
            (p0, p1) = (p1, p2);
        }
        let pm = if n == 1 { 1.0 } else { p0 };
        (p1, n as f64 * (t * p1 - pm) / (t * t - 1.0))
    };
    let (mut x, mut w) = (vec![0.5; n], vec![0.0; n]);
    for i in 0..n.div_ceil(2) {
        // Roots in decreasing order on [-1, 1]; the middle one of an odd rule is 0.
        let mut t = if 2 * i + 1 == n {
            0.0
        } else {
            (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos()
        };
        for _ in 0..100 {
            let (p, dp) = legendre(t);
            let dt = p / dp;
            t -= dt;
            if dt.abs() <= 1e-16 {
                break;
            }
        }
        let (_, dp) = legendre(t);
        let weight = 1.0 / ((1.0 - t * t) * dp * dp);
        // Ascending on [0, 1].
        x[n - 1 - i] = 0.5 * (1.0 + t);
        x[i] = 0.5 * (1.0 - t);
        w[i] = weight;
        w[n - 1 - i] = weight;
    }
    (x, w)
}

// Orbits of barycentric coordinates: (weight on the biunit simplex, distinct coordinates). The
// coordinates expand by permutation as the orbit's kind says.
#[derive(Clone, Copy)]
enum Orbit {
    // All coordinates equal.
    Center(f64),
    // (a, a, b) on triangles, (a, a, a, b) on tetrahedra.
    Pair(f64, f64, f64),
    // (a, a, b, b) on tetrahedra.
    Halves(f64, f64, f64),
}

// Gauss-Legendre with 1, 2, and 3 points.
const SEG_1: &[Orbit] = &[Orbit::Center(2.0)];
const SEG_3: &[Orbit] = &[Orbit::Pair(1.0, 0.7886751345948129, 0.2113248654051871)];
const SEG_5: &[Orbit] = &[
    Orbit::Center(0.8888888888888888),
    Orbit::Pair(0.5555555555555556, 0.8872983346207417, 0.1127016653792583),
];
const TRI_1: &[Orbit] = &[Orbit::Center(2.0)];
const TRI_2: &[Orbit] = &[Orbit::Pair(
    0.6666666666666666,
    0.16666666666666666,
    0.6666666666666666,
)];
const TRI_4: &[Orbit] = &[
    Orbit::Pair(0.44676317935602294, 0.4459484909159649, 0.10810301816807023),
    Orbit::Pair(0.21990348731064374, 0.09157621350977074, 0.8168475729804585),
];
const TET_1: &[Orbit] = &[Orbit::Center(4.0 / 3.0)];
const TET_2: &[Orbit] = &[Orbit::Pair(
    0.3333333333333333,
    0.1381966011250105,
    0.5854101966249684,
)];
const TET_3: &[Orbit] = &[
    Orbit::Pair(0.16998841541000856, 0.328681146665349, 0.013956560003953022),
    Orbit::Pair(0.16334491792332476, 0.11192072750929155, 0.6642378174721254),
];
const TET_4: &[Orbit] = &[
    Orbit::Pair(0.08721221817926958, 0.3095821653179519, 0.07125350404614428),
    Orbit::Pair(0.07914035230800634, 0.08344277230397758, 0.7496716830880673),
    Orbit::Halves(0.11132050856403827, 0.07722095407005866, 0.4227790459299413),
];

impl Quadrature {
    /// The symmetric rule on the simplex of dimension `dim` (1, 2, or 3) that integrates
    /// polynomials of total degree `degree` exactly.
    ///
    /// # Errors
    ///
    /// `Unsupported` for other dimensions and for degrees above 4.
    #[track_caller]
    pub fn simplex(dim: usize, degree: usize) -> Result<Quadrature> {
        let orbits = match (dim, degree) {
            (1, 0 | 1) => SEG_1,
            (1, 2 | 3) => SEG_3,
            (1, 4 | 5) => SEG_5,
            (2, 0 | 1) => TRI_1,
            (2, 2) => TRI_2,
            (2, 3 | 4) => TRI_4,
            (3, 0 | 1) => TET_1,
            (3, 2) => TET_2,
            (3, 3) => TET_3,
            (3, 4) => TET_4,
            _ => bail!(
                Unsupported,
                "no quadrature of degree {degree} on simplices of dimension {dim}"
            ),
        };
        // Weights are given for the biunit simplex, of measure 2^d / d!.
        let scale = 0.5_f64.powi(dim as i32);
        let n = dim + 1;
        let (mut bary, mut weights) = (Vec::new(), Vec::new());
        for &orbit in orbits {
            let (w, points): (f64, Vec<Vec<f64>>) = match orbit {
                Orbit::Center(w) => (w, vec![vec![1.0 / n as f64; n]]),
                Orbit::Pair(w, a, b) => (
                    w,
                    (0..n)
                        .map(|k| (0..n).map(|i| if i == k { b } else { a }).collect())
                        .collect(),
                ),
                Orbit::Halves(w, a, b) => {
                    let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
                    let p = pairs.iter().map(|&(i, j)| {
                        (0..n)
                            .map(|k| if k == i || k == j { b } else { a })
                            .collect()
                    });
                    (w, p.collect())
                }
            };
            for p in points {
                bary.extend(p);
                weights.push(w * scale);
            }
        }
        let points = bary.chunks_exact(n).flat_map(|b| b[1..].to_vec()).collect();
        Ok(Quadrature {
            dim,
            degree,
            tensor: false,
            bary,
            points,
            weights,
        })
    }

    /// The product Gauss-Legendre rule on `[0, 1]^dim` that integrates polynomials of degree
    /// `degree` in each coordinate exactly: `degree / 2 + 1` points per direction, so a space of
    /// degree `k` gets C PETSc's `k + 1` with the default degree `2 k`. The first coordinate
    /// varies fastest.
    ///
    /// # Errors
    ///
    /// `Unsupported` for dimensions other than 1 to 3 and degrees above 39.
    #[track_caller]
    pub fn tensor(dim: usize, degree: usize) -> Result<Quadrature> {
        if !(1..=3).contains(&dim) || degree > 39 {
            bail!(
                Unsupported,
                "no product quadrature of degree {degree} in dimension {dim}"
            );
        }
        let n = degree / 2 + 1;
        let (x, w) = gauss_legendre(n);
        let total = n.pow(dim as u32);
        let (mut points, mut weights) = (Vec::with_capacity(total * dim), Vec::new());
        for q in 0..total {
            let mut weight = 1.0;
            let mut r = q;
            for _ in 0..dim {
                points.push(x[r % n]);
                weight *= w[r % n];
                r /= n;
            }
            weights.push(weight);
        }
        Ok(Quadrature {
            dim,
            degree,
            tensor: true,
            bary: Vec::new(),
            points,
            weights,
        })
    }

    /// Whether the rule is on the reference square or cube.
    pub fn is_tensor(&self) -> bool {
        self.tensor
    }

    /// The dimension of the reference cell.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The degree of polynomials the rule integrates exactly.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// The number of points.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Whether the rule has no points.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// The barycentric coordinates of point `q` of a rule on a simplex, `dim + 1` values;
    /// coordinate `i > 0` is the reference coordinate `x_i`.
    ///
    /// # Panics
    ///
    /// For a rule on the square or cube.
    pub fn barycentric(&self, q: usize) -> &[f64] {
        // Slicing the empty coordinates of a tensor rule panics in release builds too.
        debug_assert!(
            !self.tensor,
            "a rule on a square or cube has no barycentric coordinates"
        );
        let n = self.dim + 1;
        &self.bary[q * n..(q + 1) * n]
    }

    /// The reference coordinates of point `q`, `dim` values.
    pub fn point(&self, q: usize) -> &[f64] {
        &self.points[q * self.dim..(q + 1) * self.dim]
    }

    /// The weights, which add up to the measure of the reference cell: `1 / d!` for the simplex,
    /// 1 for the square and cube.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The barycentric coordinates of all points, `dim + 1` each; empty on squares and cubes.
    pub(crate) fn barycentrics(&self) -> &[f64] {
        &self.bary
    }

    /// Points without weights on the reference simplex, square, or cube, `dim` reference
    /// coordinates each, to evaluate a basis at.
    pub(crate) fn at_points(dim: usize, tensor: bool, points: Vec<f64>) -> Quadrature {
        let bary = if tensor {
            Vec::new()
        } else {
            points
                .chunks_exact(dim)
                .flat_map(|x| std::iter::once(1.0 - x.iter().sum::<f64>()).chain(x.iter().copied()))
                .collect()
        };
        Quadrature {
            dim,
            degree: 0,
            tensor,
            bary,
            weights: vec![0.0; points.len() / dim],
            points,
        }
    }

    /// This rule of a facet placed on the facet of a simplex one dimension higher that is
    /// opposite vertex `skip`: barycentric coordinate `skip` is zero. The weights stay the
    /// facet's.
    pub(crate) fn on_facet(&self, skip: usize) -> Quadrature {
        let n = self.dim + 1;
        let mut bary = Vec::with_capacity(self.len() * (n + 1));
        for q in 0..self.len() {
            let l = self.barycentric(q);
            bary.extend((0..=n).map(|i| match i.cmp(&skip) {
                std::cmp::Ordering::Less => l[i],
                std::cmp::Ordering::Equal => 0.0,
                std::cmp::Ordering::Greater => l[i - 1],
            }));
        }
        let points = bary
            .chunks_exact(n + 1)
            .flat_map(|b| b[1..].to_vec())
            .collect();
        Quadrature {
            dim: self.dim + 1,
            degree: self.degree,
            tensor: false,
            bary,
            points,
            weights: self.weights.clone(),
        }
    }

    /// This rule of a side placed on side `face` of a square or cube one dimension higher, the
    /// side where coordinate `face / 2` equals `face % 2`. The weights stay the side's.
    pub(crate) fn on_side(&self, face: usize) -> Quadrature {
        let (axis, side) = (face / 2, (face % 2) as f64);
        let mut points = Vec::with_capacity(self.len() * (self.dim + 1));
        for q in 0..self.len() {
            let x = self.point(q);
            points.extend((0..=self.dim).map(|i| match i.cmp(&axis) {
                std::cmp::Ordering::Less => x[i],
                std::cmp::Ordering::Equal => side,
                std::cmp::Ordering::Greater => x[i - 1],
            }));
        }
        Quadrature {
            dim: self.dim + 1,
            degree: self.degree,
            tensor: true,
            bary: Vec::new(),
            points,
            weights: self.weights.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact integral of `x^a y^b z^c` over the reference simplex: `a! b! c! / (a+b+c+d)!`.
    fn exact(e: &[u32], dim: usize) -> f64 {
        let f = |n: u32| (1..=n).map(f64::from).product::<f64>();
        e.iter().map(|&k| f(k)).product::<f64>() / f(e.iter().sum::<u32>() + dim as u32)
    }

    #[test]
    fn rules_are_exact_to_their_degree() {
        for dim in [1, 2, 3] {
            for degree in 0..=4 {
                let q = Quadrature::simplex(dim, degree).unwrap();
                let sum: f64 = q.weights().iter().sum();
                assert!((sum - exact(&[0; 3][..dim], dim)).abs() < 1e-15);
                for p in 0..q.len() {
                    let b = q.barycentric(p);
                    assert!((b.iter().sum::<f64>() - 1.0).abs() < 1e-15);
                    assert!(b.iter().all(|&v| v > 0.0));
                }
                // Every monomial of total degree up to `degree`.
                for a in 0..=degree as u32 {
                    for b in 0..=degree as u32 - a {
                        let cs = if dim == 3 {
                            0..=degree as u32 - a - b
                        } else {
                            0..=0
                        };
                        for c in cs {
                            let e = [a, b, c];
                            let got: f64 = (0..q.len())
                                .map(|p| {
                                    let x = &q.barycentric(p)[1..];
                                    let m: f64 = (0..dim).map(|i| x[i].powi(e[i] as i32)).product();
                                    q.weights()[p] * m
                                })
                                .sum();
                            let want = exact(&e[..dim], dim);
                            assert!((got - want).abs() < 2e-16, "{dim}-D degree {degree} {e:?}");
                        }
                    }
                }
            }
        }
        assert_eq!(Quadrature::simplex(2, 2).unwrap().len(), 3);
        assert_eq!(Quadrature::simplex(2, 4).unwrap().len(), 6);
        assert_eq!(Quadrature::simplex(3, 2).unwrap().len(), 4);
        assert_eq!(Quadrature::simplex(3, 4).unwrap().len(), 14);
        assert!(Quadrature::simplex(2, 5).is_err());
        // A facet rule on the facet opposite vertex 1 has x_1 = 0.
        let f = Quadrature::simplex(1, 3).unwrap().on_facet(1);
        assert!((0..f.len()).all(|q| f.barycentric(q)[1] == 0.0 && f.dim() == 2));
    }

    #[test]
    fn product_rules_are_exact_to_their_degree() {
        for dim in [1, 2, 3] {
            for degree in 0..=9 {
                let q = Quadrature::tensor(dim, degree).unwrap();
                assert_eq!(q.len(), (degree / 2 + 1).pow(dim as u32));
                // Every monomial of degree up to `degree` in each coordinate.
                let e = degree as u32 + 1;
                for m in 0..e.pow(dim as u32) {
                    let p: Vec<i32> = (0..dim).map(|i| (m / e.pow(i as u32) % e) as i32).collect();
                    let got: f64 = (0..q.len())
                        .map(|k| {
                            let x = q.point(k);
                            q.weights()[k] * (0..dim).map(|i| x[i].powi(p[i])).product::<f64>()
                        })
                        .sum();
                    let want: f64 = p.iter().map(|&a| 1.0 / f64::from(a + 1)).product();
                    assert!(
                        (got - want).abs() < 1e-14,
                        "{dim}-D degree {degree} {p:?}: {got} {want}"
                    );
                }
            }
        }
        // The side y = 1 of the square.
        let s = Quadrature::tensor(1, 4).unwrap().on_side(3);
        assert!((0..s.len()).all(|q| s.point(q)[1] == 1.0 && s.dim() == 2));
    }
}
