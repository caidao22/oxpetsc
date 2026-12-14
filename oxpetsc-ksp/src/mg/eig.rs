//! Eigenvalues of small real upper Hessenberg matrices, for Krylov estimates of a spectrum.

use oxpetsc_core::{Result, bail};

/// The eigenvalues `(re, im)` of the `n` by `n` upper Hessenberg matrix `h`, column-major, by the
/// shifted QR algorithm (EISPACK's `hqr`).
///
/// # Errors
///
/// `NotConverged` if an eigenvalue takes more than 30 iterations.
#[track_caller]
#[allow(clippy::needless_range_loop)] // indices follow hqr
pub(crate) fn hessenberg_eigenvalues(n: usize, h: &[f64]) -> Result<Vec<(f64, f64)>> {
    // 1-based copy, as in the classic formulation.
    let mut a = vec![vec![0.0; n + 1]; n + 1];
    for j in 0..n {
        for i in 0..n.min(j + 2) {
            a[i + 1][j + 1] = h[j * n + i];
        }
    }
    let mut wr = vec![0.0; n + 1];
    let mut wi = vec![0.0; n + 1];
    let mut anorm = 0.0;
    for i in 1..=n {
        for j in i.saturating_sub(1).max(1)..=n {
            anorm += a[i][j].abs();
        }
    }
    let mut nn = n;
    let mut t = 0.0;
    while nn >= 1 {
        let mut its = 0;
        loop {
            let mut l = nn;
            while l >= 2 {
                let mut s = a[l - 1][l - 1].abs() + a[l][l].abs();
                if s == 0.0 {
                    s = anorm;
                }
                if a[l][l - 1].abs() + s == s {
                    a[l][l - 1] = 0.0;
                    break;
                }
                l -= 1;
            }
            let mut x = a[nn][nn];
            if l == nn {
                wr[nn] = x + t;
                wi[nn] = 0.0;
                nn -= 1;
                break;
            }
            let mut y = a[nn - 1][nn - 1];
            let mut w = a[nn][nn - 1] * a[nn - 1][nn];
            if l == nn - 1 {
                let p = 0.5 * (y - x);
                let q = p * p + w;
                let mut z = q.abs().sqrt();
                x += t;
                if q >= 0.0 {
                    z = p + z.copysign(p);
                    wr[nn - 1] = x + z;
                    wr[nn] = if z != 0.0 { x - w / z } else { x + z };
                    wi[nn - 1] = 0.0;
                    wi[nn] = 0.0;
                } else {
                    wr[nn - 1] = x + p;
                    wr[nn] = x + p;
                    wi[nn - 1] = -z;
                    wi[nn] = z;
                }
                nn -= 2;
                break;
            }
            if its == 30 {
                bail!(
                    NotConverged,
                    "the Hessenberg eigenvalues did not converge in 30 iterations"
                );
            }
            if its == 10 || its == 20 {
                // An exceptional shift.
                t += x;
                for (i, row) in a.iter_mut().enumerate().take(nn + 1).skip(1) {
                    row[i] -= x;
                }
                let s = a[nn][nn - 1].abs() + a[nn - 1][nn - 2].abs();
                x = 0.75 * s;
                y = x;
                w = -0.4375 * s * s;
            }
            its += 1;
            let (mut p, mut q, mut r);
            let mut m = nn - 2;
            loop {
                let z = a[m][m];
                let rr = x - z;
                let ss = y - z;
                p = (rr * ss - w) / a[m + 1][m] + a[m][m + 1];
                q = a[m + 1][m + 1] - z - rr - ss;
                r = a[m + 2][m + 1];
                let s = p.abs() + q.abs() + r.abs();
                p /= s;
                q /= s;
                r /= s;
                if m == l {
                    break;
                }
                let u = a[m][m - 1].abs() * (q.abs() + r.abs());
                let v = p.abs() * (a[m - 1][m - 1].abs() + z.abs() + a[m + 1][m + 1].abs());
                if u + v == v {
                    break;
                }
                m -= 1;
            }
            for i in m + 2..=nn {
                a[i][i - 2] = 0.0;
                if i != m + 2 {
                    a[i][i - 3] = 0.0;
                }
            }
            let mut k = m;
            while k < nn {
                if k != m {
                    p = a[k][k - 1];
                    q = a[k + 1][k - 1];
                    r = if k != nn - 1 { a[k + 2][k - 1] } else { 0.0 };
                    x = p.abs() + q.abs() + r.abs();
                    if x != 0.0 {
                        p /= x;
                        q /= x;
                        r /= x;
                    }
                }
                let s = (p * p + q * q + r * r).sqrt().copysign(p);
                if s != 0.0 {
                    if k == m {
                        if l != m {
                            a[k][k - 1] = -a[k][k - 1];
                        }
                    } else {
                        a[k][k - 1] = -s * x;
                    }
                    p += s;
                    x = p / s;
                    y = q / s;
                    let z = r / s;
                    q /= p;
                    r /= p;
                    for j in k..=nn {
                        let mut pp = a[k][j] + q * a[k + 1][j];
                        if k != nn - 1 {
                            pp += r * a[k + 2][j];
                            a[k + 2][j] -= pp * z;
                        }
                        a[k + 1][j] -= pp * y;
                        a[k][j] -= pp * x;
                    }
                    for row in a.iter_mut().take(nn.min(k + 3) + 1).skip(l) {
                        let mut pp = x * row[k] + y * row[k + 1];
                        if k != nn - 1 {
                            pp += z * row[k + 2];
                            row[k + 2] -= pp * r;
                        }
                        row[k + 1] -= pp * q;
                        row[k] -= pp;
                    }
                }
                k += 1;
            }
            if l >= nn - 1 {
                break;
            }
        }
    }
    Ok((1..=n).map(|i| (wr[i], wi[i])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sorted(mut e: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
        e.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        e
    }

    #[test]
    fn tridiagonal_and_complex_pairs() -> Result<()> {
        // The 1-D Laplacian: 2 - 2 cos(k pi / (n + 1)).
        let n = 10;
        let mut h = vec![0.0; n * n];
        for j in 0..n {
            h[j * n + j] = 2.0;
            if j > 0 {
                h[j * n + j - 1] = -1.0;
            }
            if j + 1 < n {
                h[j * n + j + 1] = -1.0;
            }
        }
        let e = sorted(hessenberg_eigenvalues(n, &h)?);
        for (k, &(re, im)) in e.iter().enumerate() {
            let exact = 2.0 - 2.0 * ((k + 1) as f64 * std::f64::consts::PI / (n + 1) as f64).cos();
            assert!((re - exact).abs() < 1e-13 && im == 0.0, "{re} {exact}");
        }
        // [1 -2 0; 2 1 0; 0 1 3] has 1 +- 2i and 3.
        let h = [1.0, 2.0, 0.0, -2.0, 1.0, 1.0, 0.0, 0.0, 3.0];
        let e = sorted(hessenberg_eigenvalues(3, &h)?);
        let close = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() + (a.1 - b.1).abs() < 1e-13;
        assert!(close(e[0], (1.0, -2.0)) && close(e[1], (1.0, 2.0)) && close(e[2], (3.0, 0.0)));
        assert_eq!(hessenberg_eigenvalues(1, &[4.0])?, [(4.0, 0.0)]);
        Ok(())
    }
}
