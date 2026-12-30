//! Checks the star forest, matrix products, pointwise functions, a CG solve, and smoothed
//! aggregation in CUDA memory against host memory. Run it with any number of processes on a machine with a CUDA GPU.

use num_complex::Complex;
use oxpetsc::cuda::DeviceArray;
use oxpetsc::mg::{CoarseSolver, Config, Smoother};
use oxpetsc::{
    Asm, AsmConfig, AsmType, BlockPc, Boundary, Comm, CsrMat, Da, DaBuilder, DenseMat, Device,
    Direct, DirectConfig, Env, FactorSolver, Factorization, GaussSeidel, GlobalIndex, GridResidual,
    Ilu0, Jacobi, Ksp, KspType, Layout, MatBuilder, MatMultKernel, Matched, MatchingMode, MemSpace,
    Mg, NodeBlocks, NonlinearProblem, NullSpace, Operator, Pc, PointFunction, Product, RealScalar,
    Result, Scalar, Sf, SfDeviceBuffers, Stencil, Vector,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

// The library of direct solves in CUDA memory: faer, cuDSS, or ours.
static LIBRARY: AtomicU8 = AtomicU8::new(0);

/// A direct solve by the library that `LIBRARY` selects.
fn direct<T: Scalar>(kind: Factorization) -> Box<Direct<T>> {
    let mut config = DirectConfig::default();
    config.solver = Some(match LIBRARY.load(Ordering::Relaxed) {
        1 => FactorSolver::Cudss,
        2 => FactorSolver::Oxpetsc,
        _ => FactorSolver::Faer,
    });
    Box::new(Direct::with_config(kind, config))
}

/// The libraries to check direct solves with: faer, ours, and cuDSS when it loads.
fn libraries() -> Vec<u8> {
    let mut v = vec![0, 2];
    if oxpetsc::cudss::api().is_ok() {
        v.push(1);
    }
    v
}

#[path = "../kernels/coupled.rs"]
mod coupled;

/// A matrix with empty rows, pairs of rows with the same columns, and off-process columns.
fn matrix<T: Scalar>(layout: &Arc<Layout>) -> Result<oxpetsc::CsrMat<T>> {
    wide_rows(layout, 1)
}

/// As [`matrix`], with `width` times the entries in each row.
fn wide_rows<T: Scalar>(layout: &Arc<Layout>, width: i64) -> Result<oxpetsc::CsrMat<T>> {
    let n = layout.global_size();
    let mut b = MatBuilder::square(layout);
    for g in layout.start()..layout.end() {
        for k in 0..(g / 2) % 4 * width {
            let v = T::from_parts(1.0 + 0.1 * g as f64 - 0.3 * k as f64, 0.2 * k as f64 - 0.05);
            b.add(g, (g / 2 * 7 + k * 13) % n, v)?;
        }
    }
    b.assemble()
}

fn local_values<T: Scalar>(layout: &Layout, seed: f64) -> Vec<T> {
    (layout.start()..layout.end())
        .map(|g| T::from_parts((0.37 * (seed + g as f64)).sin(), (0.11 * g as f64).cos()))
        .collect()
}

/// Values that agree to rounding in the precision of `T`.
fn assert_close<T: Scalar>(a: &[T], b: &[T], what: &str) {
    let tol = if size_of::<T::Real>() == 4 {
        1e-5
    } else {
        1e-12
    };
    assert_eq!(a.len(), b.len(), "{what}");
    for (x, y) in a.iter().zip(b) {
        let err = (*x - *y).abs_sqr().to_f64().sqrt();
        assert!(
            err <= tol * (1.0 + x.abs_sqr().to_f64().sqrt()),
            "{what}: {x} {y}"
        );
    }
}

/// Rows with the same columns and values that agree to rounding.
fn assert_rows_close<T: Scalar>(
    a: &[Vec<(GlobalIndex, T)>],
    b: &[Vec<(GlobalIndex, T)>],
    what: &str,
) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (ra, rb) in a.iter().zip(b) {
        let (ca, va): (Vec<_>, Vec<_>) = ra.iter().copied().unzip();
        let (cb, vb): (Vec<_>, Vec<_>) = rb.iter().copied().unzip();
        assert_eq!(ca, cb, "{what}");
        assert_close(&va, &vb, what);
    }
}

/// A dense matrix's product and LU solve in CUDA memory agree with the host's.
fn dense<T: Scalar>(host: &Comm, gpu: &Comm) -> Result<()> {
    let n = 37;
    let entry = |i: usize, j: usize| {
        let d = i.abs_diff(j);
        T::from_f64(if d == 0 { 5.0 } else { 1.0 / (1.0 + d as f64) })
    };
    let (lh, ld) = (Layout::from_global(host, n)?, Layout::from_global(gpu, n)?);
    let (ah, ad) = (
        DenseMat::<T>::from_fn(&lh, &lh, entry)?,
        DenseMat::<T>::from_fn(&ld, &ld, entry)?,
    );
    let x = local_values::<T>(&lh, 3.0);
    let (xh, xd) = (Vector::from_vec(&lh, x.clone())?, Vector::from_vec(&ld, x)?);
    let (mut yh, mut yd) = (Vector::new(&lh), Vector::new(&ld));
    ah.apply(&xh, &mut yh)?;
    ad.apply(&xd, &mut yd)?;
    assert_close(&yh.host_view(), &yd.host_view(), "dense product");
    let (mut zh, mut zd) = (Vector::new(&lh), Vector::new(&ld));
    ah.lu()?.solve(&yh, &mut zh)?;
    ad.lu()?.solve(&yd, &mut zd)?;
    assert_close(&zh.host_view(), &zd.host_view(), "dense solve");
    assert_close(&zd.host_view(), &xh.host_view(), "dense solve's solution");
    // Many right-hand sides at once.
    let (l5, m5) = (Layout::from_global(host, 5)?, Layout::from_global(gpu, 5)?);
    let rh = |i: usize, j: usize| T::from_f64(((i + 3 * j) % 4) as f64 - 1.0);
    let (bh, bd) = (
        DenseMat::<T>::from_fn(&lh, &l5, rh)?,
        DenseMat::<T>::from_fn(&ld, &m5, rh)?,
    );
    let (sh, sd) = (ah.lu()?.solve_mat(&bh)?, ad.lu()?.solve_mat(&bd)?);
    let rows = lh.local_size();
    let pick = |m: &DenseMat<T>| -> Vec<T> {
        (0..rows)
            .flat_map(|i| (0..5).map(move |j| (i, j)))
            .map(|(i, j)| m.local_get(i, j))
            .collect()
    };
    assert_close(
        &pick(&sh),
        &pick(&sd),
        "dense solve for many right-hand sides",
    );
    // Transpose and product of rectangular matrices: A is n by 23, B is 23 by 29.
    let (l23, l29) = (
        Layout::from_global(host, 23)?,
        Layout::from_global(host, 29)?,
    );
    let (m23, m29) = (Layout::from_global(gpu, 23)?, Layout::from_global(gpu, 29)?);
    let ea = |i: usize, j: usize| T::from_f64(((i * 23 + j) % 7) as f64 - 3.0);
    let eb = |i: usize, j: usize| T::from_f64(((i * 29 + j) % 5) as f64 * 0.5);
    let (ra, rb) = (
        DenseMat::<T>::from_fn(&lh, &l23, ea)?,
        DenseMat::<T>::from_fn(&l23, &l29, eb)?,
    );
    let (da, db) = (
        DenseMat::<T>::from_fn(&ld, &m23, ea)?,
        DenseMat::<T>::from_fn(&m23, &m29, eb)?,
    );
    let (ch, cd) = (ra.matmul(&rb)?, da.matmul(&db)?);
    let (th, td) = (ch.transpose()?, cd.transpose()?);
    let local = |m: &DenseMat<T>, rows: usize, cols: usize| -> Vec<T> {
        (0..rows)
            .flat_map(|i| (0..cols).map(move |j| (i, j)))
            .map(|(i, j)| m.local_get(i, j))
            .collect()
    };
    let rows = lh.local_size();
    assert_close(
        &local(&ch, rows, 29),
        &local(&cd, rows, 29),
        "dense matrix product",
    );
    let rows = l29.local_size();
    assert_close(
        &local(&th, rows, n as usize),
        &local(&td, rows, n as usize),
        "dense transpose",
    );
    // The product's device copy applies like the host's.
    let w = local_values::<T>(&l29, 2.0);
    let (wh, wd) = (
        Vector::from_vec(&l29, w.clone())?,
        Vector::from_vec(&m29, w)?,
    );
    let (mut vh, mut vd) = (Vector::new(&lh), Vector::new(&ld));
    ch.apply(&wh, &mut vh)?;
    cd.apply(&wd, &mut vd)?;
    assert_close(
        &vh.host_view(),
        &vd.host_view(),
        "product of a dense product",
    );
    Ok(())
}

/// The weighted error sums of a device pair agree with the host's.
fn error_sums<T: Scalar>(host: &Comm, gpu: &Comm) -> Result<()> {
    let n = 1001;
    let (lh, ld) = (Layout::from_global(host, n)?, Layout::from_global(gpu, n)?);
    let (x, y) = (local_values::<T>(&lh, 1.0), local_values::<T>(&lh, 1.001));
    let (xh, yh) = (
        Vector::from_vec(&lh, x.clone())?,
        Vector::from_vec(&lh, y.clone())?,
    );
    let (xd, yd) = (Vector::from_vec(&ld, x)?, Vector::from_vec(&ld, y)?);
    let a = xh.local_wrms_sums(&yh, 1e-3, 1e-2)?;
    let b = xd.local_wrms_sums(&yd, 1e-3, 1e-2)?;
    assert_eq!(a.1, b.1);
    assert!((a.0 - b.0).abs() <= 1e-4 * a.0.max(1.0), "{a:?} {b:?}");
    Ok(())
}

/// Products and diagonals agree to rounding, also after values change; with `width` times the
/// entries in each row (rows of 8 or more take lane groups on the GPU).
fn products<T: Scalar>(host: &Comm, gpu: &Comm, width: i64) -> Result<()> {
    let tol = if size_of::<T::Real>() == 4 {
        1e-5
    } else {
        1e-13
    } * width as f64; // Long rows sum in another order.
    let n = 61 * width;
    let (lh, ld) = (Layout::from_global(host, n)?, Layout::from_global(gpu, n)?);
    let (mut ah, mut ad) = (wide_rows::<T>(&lh, width)?, wide_rows::<T>(&ld, width)?);
    let x = local_values::<T>(&lh, 3.0);
    let (xh, xd) = (Vector::from_vec(&lh, x.clone())?, Vector::from_vec(&ld, x)?);
    let (mut yh, mut yd) = (
        Vector::from_vec(&lh, local_values(&lh, 8.0))?,
        Vector::new(&ld),
    );
    for _ in 0..2 {
        ah.mult(&xh, &mut yh)?;
        ad.mult(&xd, &mut yd)?;
        // Sums too, which leave empty rows alone.
        ah.mult_add(&xh, &mut yh)?;
        ad.mult_add(&xd, &mut yd)?;
        let (h, d) = (yh.host_view(), yd.host_view());
        for (a, b) in h.iter().zip(d.iter()) {
            let err = (*a - *b).abs_sqr().to_f64().sqrt();
            assert!(err <= tol * (1.0 + a.abs_sqr().to_f64().sqrt()), "{a} {b}");
        }
        assert_eq!(*ah.diagonal()?.host_view(), *ad.diagonal()?.host_view());
        // Changed values reach the device copy.
        let a = T::from_parts(0.5, -0.25);
        ah.scale(a);
        ad.scale(a);
    }
    // Jacobi steps, with and without the first term, as the product and vector operations.
    for first in [false, true] {
        let mut outs = Vec::new();
        for (l, a) in [(&lh, &ah), (&ld, &ad)] {
            let v = |seed| Vector::<T>::from_vec(l, local_values(l, seed));
            let (x0, x1, d, rhs) = (v(1.0)?, v(4.0)?, v(6.0)?, v(9.0)?);
            let step = oxpetsc::JacobiStep {
                x0: first.then_some((T::from_parts(-0.3, 0.1), &x0)),
                b: T::from_parts(1.3, 0.0),
                x1: &x1,
                c: T::from_parts(0.7, -0.2),
                d: &d,
                rhs: &rhs,
            };
            let (mut work, mut out) = (Vector::new(l), Vector::new(l));
            a.jacobi_step(&step, &mut work, &mut out)?;
            outs.push(out.host_view().to_vec());
        }
        for (a, b) in outs[0].iter().zip(&outs[1]) {
            let err = (*a - *b).abs_sqr().to_f64().sqrt();
            assert!(err <= tol * (1.0 + a.abs_sqr().to_f64().sqrt()), "{a} {b}");
        }
    }
    // Clones share the device copy, also after their values part.
    let mut bd = ad.clone();
    let two = T::from_parts(2.0, 0.0);
    bd.scale(two);
    for _ in 0..2 {
        let (mut ya, mut yb) = (Vector::new(&ld), Vector::new(&ld));
        ad.mult(&xd, &mut ya)?;
        bd.mult(&xd, &mut yb)?;
        let (ya, yb) = (ya.host_view(), yb.host_view());
        assert!(ya.iter().zip(yb.iter()).all(|(&a, &b)| a * two == b));
    }
    // Blocks with one filled row (cuSPARSE's CSR_ALG2 drops y from y += A x there).
    let mut sums = Vec::new();
    for l in [&lh, &ld] {
        let mut b = MatBuilder::<T>::square(l);
        let last = l.end() - 1;
        b.add(last, (last + 1) % n, T::one())?;
        b.add(last, last, T::one())?;
        let a = b.assemble()?;
        let x = Vector::from_vec(l, local_values(l, 2.0))?;
        let mut y = Vector::from_vec(l, local_values(l, 5.0))?;
        a.mult_add(&x, &mut y)?;
        sums.push(y.host_view().to_vec());
    }
    assert_close(&sums[0], &sums[1], "one filled row");
    Ok(())
}

/// The rows of a matrix, read on the host.
fn rows_of<T: Scalar>(m: &CsrMat<T>) -> Vec<Vec<(GlobalIndex, T)>> {
    (0..m.rows().local_size()).map(|i| m.row(i)).collect()
}

/// Products and transposes formed in CUDA memory, also of matrices formed there, agree with the
/// host's to rounding, as do their nodes and inverse diagonals.
fn formed<T: Scalar>(host: &Comm, gpu: &Comm) -> Result<()> {
    let n = 61;
    let mut got = Vec::new();
    for comm in [host, gpu] {
        let l = Layout::from_global(comm, n)?;
        let a = matrix::<T>(&l)?;
        let at = a.transpose()?;
        let aat = a.matmul(&at)?;
        let c = aat.matmul(&aat.transpose()?)?;
        let d = c.matmul(&a)?;
        // Read before the rows, which copy the matrices to the host.
        let nodes = (c.nodes(), c.has_node_blocks(), d.has_node_blocks());
        let inverse = c.diagonal_inverse()?.host_view().to_vec();
        let all = [&at, &aat, &c, &d].map(|m| (m.garray().to_vec(), rows_of(m)));
        got.push((all, nodes, inverse));
    }
    let ((ah, nh, ih), (ad, nd, id)) = (&got[0], &got[1]);
    assert_eq!(nh, nd);
    assert_close(ih, id, "inverse diagonal");
    for ((gh, rh), (gd, rd)) in ah.iter().zip(ad) {
        assert_eq!(gh, gd);
        assert_rows_close(rh, rd, "formed");
    }
    Ok(())
}

/// Grid interpolations formed in CUDA memory agree with the host's.
fn interpolations(host: &Comm, gpu: &Comm) -> Result<()> {
    let grids = [
        (1, [17, 1, 1], 1, false),
        (2, [9, 13, 1], 2, false),
        (2, [16, 12, 1], 1, true),
        (3, [9, 5, 9], 2, false),
        (3, [8, 8, 4], 1, true),
    ];
    for (dim, [x, y, z], dof, periodic) in grids {
        let mut got = Vec::new();
        for comm in [host, gpu] {
            let b = match dim {
                1 => DaBuilder::new_1d(comm, x),
                2 => DaBuilder::new_2d(comm, x, y),
                _ => DaBuilder::new_3d(comm, x, y, z),
            };
            let b = b.dof(dof);
            let b = if periodic {
                b.boundary(&vec![Boundary::Periodic; dim])
            } else {
                b
            };
            let fine = b.build()?;
            let p = fine.interpolation::<f64>(&fine.coarsen()?)?;
            got.push((p.garray().to_vec(), rows_of(&p)));
        }
        assert_eq!(got[0], got[1], "{dim}-D, {dof} dof, periodic {periodic}");
    }
    Ok(())
}

/// Galerkin products `P^T (A P)` with new values agree to rounding in both memories.
fn galerkin(host: &Comm, gpu: &Comm) -> Result<()> {
    let (n, m) = (61, 17);
    let mut want = Vec::new();
    for comm in [host, gpu] {
        let (rows, cols) = (Layout::from_global(comm, n)?, Layout::from_global(comm, m)?);
        let mut a = matrix::<f64>(&rows)?;
        let mut p = MatBuilder::new(&rows, &cols)?;
        for g in rows.start()..rows.end() {
            p.add(g, (g * 3) % m, 0.5 + 0.01 * g as f64)?;
            p.add(g, (g * 7 + 1) % m, -0.25)?;
        }
        let p = p.assemble()?;
        let r = p.transpose()?;
        let mut ap = Product::new(&a, &p)?;
        let mut rap = Product::new(&r, ap.matrix())?;
        let mut got = vec![rows_of(rap.matrix())];
        for round in 0..2 {
            a.scale(1.5 + round as f64);
            ap.update(&a, &p)?;
            rap.update(&r, ap.matrix())?;
            got.push(rows_of(rap.matrix()));
        }
        want.push(got);
    }
    for (h, d) in want[0].iter().zip(&want[1]) {
        assert_rows_close(h, d, "Galerkin");
    }
    Ok(())
}

/// Leaves from several owners, in an order other than the owners', with repeats.
fn bcast<T: Scalar>(world: &Comm, gpu: &Comm) -> Result<()> {
    let (rank, n) = (world.rank() as GlobalIndex, 23);
    let leaves: Vec<GlobalIndex> = (0..9).map(|k| (rank * 5 + k * 7) % n).collect();
    let (lh, ld) = (Layout::from_global(world, n)?, Layout::from_global(gpu, n)?);
    let (sh, sd) = (
        Sf::from_global_indices(&lh, &leaves)?,
        Sf::from_global_indices(&ld, &leaves)?,
    );
    let roots = local_values::<T>(&lh, 1.0);
    let mut expected = vec![T::zero(); leaves.len()];
    sh.bcast(&roots, &mut expected)?;
    let cuda = gpu.device().cuda().expect("a CUDA device");
    let mut got = DeviceArray::zeros(cuda, leaves.len())?;
    let mut buffers = SfDeviceBuffers::default();
    let roots = Vector::from_vec(&ld, roots)?;
    for _ in 0..2 {
        sd.bcast_device_begin(&roots, &mut buffers)?.end(&mut got)?;
        let mut out = vec![T::zero(); leaves.len()];
        got.copy_to_host(&mut out)?;
        assert_eq!(out, expected);
    }
    Ok(())
}

/// CG with Jacobi on a 2-D Laplacian takes the same steps in both memories.
fn solve(host: &Comm, gpu: &Comm) -> Result<usize> {
    let (m, n) = (19, 17);
    let mut its = Vec::new();
    let mut norms = Vec::new();
    for comm in [host, gpu] {
        let layout = Layout::from_global(comm, m * n)?;
        let mut b = MatBuilder::<f64>::square(&layout);
        for row in layout.start()..layout.end() {
            let (i, j) = (row / n, row % n);
            b.add(row, row, 4.0 + 0.01 * j as f64)?;
            for (ok, col) in [
                (i > 0, row - n),
                (i < m - 1, row + n),
                (j > 0, row - 1),
                (j < n - 1, row + 1),
            ] {
                if ok {
                    b.add(row, col, -1.0)?;
                }
            }
        }
        let a = b.assemble()?;
        let rhs = Vector::from_vec(&layout, local_values(&layout, 2.0))?;
        let mut x = Vector::new(&layout);
        let mut ksp = Ksp::new(comm);
        ksp.set_type(KspType::Cg).set_max_it(500).set_rtol(1e-10)?;
        ksp.set_pc(Box::new(BlockPc::new(Box::new(Jacobi::new()))));
        let info = ksp.solve(&a, &rhs, &mut x)?;
        its.push(info.iterations);
        norms.push(info.residual_norm);
    }
    assert_eq!(its[0], its[1]);
    assert!((norms[0] - norms[1]).abs() <= 1e-10 * norms[0], "{norms:?}");
    Ok(its[0])
}

/// A Laplacian on an `m` by `m` grid with two coupled components per point, whole points on
/// each process, Dirichlet rows held to the diagonal on the boundary.
fn coupled_laplacian(comm: &Comm, m: i64, scale: f64) -> Result<oxpetsc::CsrMat<f64>> {
    let points = Layout::from_global(comm, m * m)?;
    let layout = Layout::from_local(comm, points.local_size() * 2)?;
    let mut b = MatBuilder::<f64>::square(&layout);
    let boundary = |i: i64, j: i64| i == 0 || j == 0 || i == m - 1 || j == m - 1;
    for row in layout.start()..layout.end() {
        let (point, c) = (row / 2, row % 2);
        let (i, j) = (point % m, point / m);
        let comps = [(c, 2.0 * scale), (1 - c, -scale)];
        for (d, k) in comps {
            b.add(row, point * 2 + d, 4.0 * k)?;
        }
        if boundary(i, j) {
            continue;
        }
        for (p, q) in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] {
            if !boundary(p, q) {
                for (d, k) in comps {
                    b.add(row, (q * m + p) * 2 + d, -k)?;
                }
            }
        }
    }
    b.assemble()
}

/// A 2-D convection-diffusion matrix on an `m` by `n` grid; symmetric without `wind`.
fn grid_matrix(comm: &Comm, m: i64, n: i64, wind: f64) -> Result<oxpetsc::CsrMat<f64>> {
    let layout = Layout::from_global(comm, m * n)?;
    let mut b = MatBuilder::<f64>::square(&layout);
    for row in layout.start()..layout.end() {
        let (i, j) = (row / n, row % n);
        b.add(row, row, 4.0 + 0.01 * j as f64)?;
        for (ok, col, v) in [
            (i > 0, row - n, -1.0),
            (i < m - 1, row + n, -1.0),
            (j > 0, row - 1, -1.0 - wind),
            (j < n - 1, row + 1, -1.0 + wind),
        ] {
            if ok {
                b.add(row, col, v)?;
            }
        }
    }
    b.assemble()
}

/// A grid matrix with the 25-point box stencil, whose ILU(0) rows are long.
fn wide_matrix(comm: &Comm, m: i64, n: i64) -> Result<oxpetsc::CsrMat<f64>> {
    let layout = Layout::from_global(comm, m * n)?;
    let mut b = MatBuilder::<f64>::square(&layout);
    for row in layout.start()..layout.end() {
        let (i, j) = (row / n, row % n);
        for di in -2..=2_i64 {
            for dj in -2..=2_i64 {
                let (r, c) = (i + di, j + dj);
                if (0..m).contains(&r) && (0..n).contains(&c) {
                    let v = if di == 0 && dj == 0 {
                        30.0
                    } else {
                        -1.0 - 0.1 * dj as f64
                    };
                    b.add(row, r * n + c, v)?;
                }
            }
        }
    }
    b.assemble()
}

/// ILU(0), LU, and Cholesky blocks, alone and in additive Schwarz, applied in CUDA memory agree
/// with the host's to rounding, and GMRES takes the host's steps.
fn local_solvers(host: &Comm, gpu: &Comm) -> Result<()> {
    type Make = fn() -> Box<dyn Pc<f64>>;
    fn asm(ty: AsmType, overlap: usize, local: Box<dyn oxpetsc::LocalPc<f64>>) -> Box<dyn Pc<f64>> {
        let mut config = AsmConfig::default();
        config.ty = ty;
        config.overlap = overlap;
        Box::new(Asm::new(config, local))
    }
    let cases: [(&str, bool, bool, Make); 9] = [
        ("ilu", true, false, || {
            Box::new(BlockPc::new(Box::new(Ilu0::new())))
        }),
        ("lu", false, false, || {
            Box::new(BlockPc::new(direct(Factorization::Lu)))
        }),
        ("cholesky", false, true, || {
            Box::new(BlockPc::new(direct(Factorization::Cholesky)))
        }),
        ("asm", true, false, || {
            asm(AsmType::Restrict, 1, Box::new(Ilu0::new()))
        }),
        ("asm basic", true, false, || {
            asm(AsmType::Basic, 2, Box::new(Ilu0::new()))
        }),
        ("asm interpolate", true, false, || {
            asm(AsmType::Interpolate, 1, Box::new(Ilu0::new()))
        }),
        ("asm none", true, false, || {
            asm(AsmType::None, 1, Box::new(Ilu0::new()))
        }),
        ("asm lu", false, false, || {
            asm(AsmType::Restrict, 3, direct(Factorization::Lu))
        }),
        ("asm cholesky", false, true, || {
            asm(AsmType::Basic, 1, direct(Factorization::Cholesky))
        }),
    ];
    for (name, ilu, symmetric, make) in cases {
        // The grid, then for ILU a matrix of 4x4 blocks and one with long rows.
        for kind in 0..3 {
            if kind > 0 && !ilu {
                continue;
            }
            let mut outs = Vec::new();
            let mut its = Vec::new();
            for comm in [host, gpu] {
                let mut a = match kind {
                    1 => coupled_laplacian(comm, 13, 1.0)?,
                    2 => wide_matrix(comm, 21, 17)?,
                    _ => grid_matrix(comm, 23, 19, if symmetric { 0.0 } else { 0.3 })?,
                };
                let layout = a.rows().clone();
                let x = Vector::from_vec(&layout, local_values(&layout, 1.0))?;
                let mut y = Vector::new(&layout);
                let mut pc = make();
                pc.setup(&a)?;
                pc.apply(&x, &mut y)?;
                let mut out = y.host_view().to_vec();
                // New values on the same pattern: the setup keeps its analysis.
                a.shift(0.5)?;
                pc.setup(&a)?;
                pc.apply(&x, &mut y)?;
                out.extend_from_slice(&y.host_view());
                outs.push(out);
                let mut ksp = Ksp::new(comm);
                ksp.set_type(KspType::Gmres)
                    .set_max_it(500)
                    .set_rtol(1e-10)?;
                ksp.set_pc(make());
                let mut z = Vector::new(&layout);
                its.push(ksp.solve(&a, &x, &mut z)?.iterations);
            }
            let err = outs[0]
                .iter()
                .zip(&outs[1])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-10, "{name}, matrix {kind}: {err}");
            assert_eq!(its[0], its[1], "{name}, matrix {kind}");
        }
    }
    Ok(())
}

/// Our Cholesky in CUDA memory agrees with faer's on the host, on grids with supernodes wider
/// than a piece, after new values too, and finds a matrix that is not positive definite.
fn big_cholesky(host: &Comm, gpu: &Comm) -> Result<()> {
    // The 5-point grid, then the 25-point box, whose separators are wider.
    for kind in 0..2 {
        let mut outs = Vec::new();
        for comm in [host, gpu] {
            let mut a = if kind == 0 {
                grid_matrix(comm, 120, 90, 0.0)?
            } else {
                let (m, n) = (70_i64, 60_i64);
                let layout = Layout::from_global(comm, m * n)?;
                let mut b = MatBuilder::<f64>::square(&layout);
                for row in layout.start()..layout.end() {
                    let (i, j) = (row / n, row % n);
                    for (di, dj) in (-2..=2_i64).flat_map(|d| (-2..=2_i64).map(move |e| (d, e))) {
                        let (r, c) = (i + di, j + dj);
                        if (0..m).contains(&r) && (0..n).contains(&c) {
                            let v = if di == 0 && dj == 0 {
                                25.0 + 0.01 * j as f64
                            } else {
                                -1.0
                            };
                            b.add(row, r * n + c, v)?;
                        }
                    }
                }
                b.assemble()?
            };
            let layout = a.rows().clone();
            let x = Vector::from_vec(&layout, local_values(&layout, 2.0))?;
            let mut y = Vector::new(&layout);
            let mut config = DirectConfig::default();
            config.solver = Some(FactorSolver::Oxpetsc);
            let mut pc = BlockPc::new(Box::new(Direct::<f64>::with_config(
                Factorization::Cholesky,
                config,
            )));
            let mut out = Vec::new();
            for shift in [0.0, 0.5] {
                a.shift(shift)?;
                pc.setup(&a)?;
                pc.apply(&x, &mut y)?;
                out.extend_from_slice(&y.host_view());
            }
            outs.push(out);
            if comm.device().cuda().is_some() {
                a.shift(-30.0)?;
                let err = pc.setup(&a).expect_err("the matrix is indefinite");
                assert_eq!(err.kind(), oxpetsc::ErrorKind::ZeroPivot, "{err}");
            }
        }
        for (a, b) in outs[0].iter().zip(&outs[1]) {
            assert!(
                (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                "matrix {kind}: {a} {b}"
            );
        }
    }
    Ok(())
}

/// A grid on each process whose even rows have zero diagonals.
fn zero_diagonals(comm: &Comm) -> Result<CsrMat<f64>> {
    let (m, n) = (40_i64, 30_i64);
    let layout = Layout::from_local(comm, (m * n) as usize)?;
    let mut b = MatBuilder::<f64>::square(&layout);
    let first = layout.start();
    for row in layout.start()..layout.end() {
        let (i, j) = ((row - first) / n, (row - first) % n);
        b.add(row, row, if row % 2 == 0 { 0.0 } else { 4.0 })?;
        for (r, c) in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] {
            if (0..m).contains(&r) && (0..n).contains(&c) {
                b.add(row, first + r * n + c, -1.0 - 0.1 * f64::from(c > j))?;
            }
        }
    }
    b.assemble()
}

/// On zero diagonals, our LU in CUDA memory with a matching solves to rounding, and without
/// one raises pivots and still converges; ILU(0) with a matching agrees with the host's.
fn zero_pivots(host: &Comm, gpu: &Comm) -> Result<()> {
    let a = zero_diagonals(gpu)?;
    let layout = a.rows().clone();
    let rhs = Vector::from_vec(&layout, local_values(&layout, 2.0))?;
    for (mode, tol) in [(MatchingMode::Auto, 1e-10), (MatchingMode::None, 1e-6)] {
        let mut config = DirectConfig::default();
        config.solver = Some(FactorSolver::Oxpetsc);
        let lu = Box::new(Direct::<f64>::with_config(Factorization::Lu, config));
        let mut ksp = Ksp::new(gpu);
        ksp.set_type(KspType::Gmres)
            .set_max_it(50)
            .set_rtol(1e-12)?;
        ksp.set_pc(Box::new(BlockPc::new(Box::new(Matched::new(lu, mode)))));
        let mut x = Vector::new(&layout);
        let info = ksp.solve(&a, &rhs, &mut x)?;
        assert!(info.reason.converged(), "{mode:?}: {:?}", info.reason);
        let mut r = Vector::new(&layout);
        a.mult(&x, &mut r)?;
        r.axpy(-1.0, &rhs)?;
        // Raised pivots make the factors ill-conditioned, which limits the true residual.
        let rel = r.norm(oxpetsc::NormType::Two)? / rhs.norm(oxpetsc::NormType::Two)?;
        assert!(rel < tol, "{mode:?}: relative residual {rel}");
    }
    let mut outs = Vec::new();
    for comm in [host, gpu] {
        let a = zero_diagonals(comm)?;
        let layout = a.rows().clone();
        let x = Vector::from_vec(&layout, local_values(&layout, 1.0))?;
        let mut y = Vector::new(&layout);
        let mut pc = BlockPc::new(Box::new(Matched::new(
            Box::new(Ilu0::new()),
            MatchingMode::Auto,
        )));
        pc.setup(&a)?;
        pc.apply(&x, &mut y)?;
        outs.push(y.host_view().to_vec());
    }
    for (a, b) in outs[0].iter().zip(&outs[1]) {
        assert!((a - b).abs() <= 1e-10 * (1.0 + a.abs()), "{a} {b}");
    }
    Ok(())
}

/// ILU(0), Cholesky, and LU in CUDA memory agree with the host's to rounding, for scalar type
/// `T`, on a Hermitian grid matrix (Hermitian for complex `T`).
fn typed_solvers<T: Scalar>(host: &Comm, gpu: &Comm) -> Result<()> {
    let (m, n) = (17_i64, 13_i64);
    let kinds: [Option<Factorization>; 3] =
        [None, Some(Factorization::Cholesky), Some(Factorization::Lu)];
    // One unknown per point, then two (kron with an SPD 2x2), whose rows ILU takes in pairs.
    for (kind, dof) in kinds.into_iter().flat_map(|k| [(k, 1_i64), (k, 2)]) {
        let mut outs = Vec::new();
        for comm in [host, gpu] {
            let points = Layout::from_global(comm, m * n)?;
            let layout = Layout::from_local(comm, points.local_size() * dof as usize)?;
            let mut b = MatBuilder::<T>::square(&layout);
            let w = T::from_parts(-1.0, -0.3);
            let couple = |d: i64, e: i64| if d == e { 1.0 } else { 0.2 };
            for p in points.start()..points.end() {
                let (i, j) = (p / n, p % n);
                for (ok, q, v) in [
                    (true, p, T::from_parts(4.0 + 0.01 * j as f64, 0.0)),
                    (i > 0, p - n, T::from_parts(-1.0, 0.0)),
                    (i < m - 1, p + n, T::from_parts(-1.0, 0.0)),
                    (j > 0, p - 1, w),
                    (j < n - 1, p + 1, w.conj()),
                ] {
                    if ok {
                        for (d, e) in (0..dof).flat_map(|d| (0..dof).map(move |e| (d, e))) {
                            let c = T::from_parts(couple(d, e), 0.0);
                            b.add(p * dof + d, q * dof + e, v * c)?;
                        }
                    }
                }
            }
            let a = b.assemble()?;
            let x = Vector::from_vec(&layout, local_values(&layout, 3.0))?;
            let mut y = Vector::new(&layout);
            let local: Box<dyn oxpetsc::LocalPc<T>> = match kind {
                None => Box::new(Ilu0::new()),
                Some(k) => direct(k),
            };
            let mut pc = BlockPc::new(local);
            pc.setup(&a)?;
            pc.apply(&x, &mut y)?;
            outs.push(y.host_view().to_vec());
        }
        let tol = if size_of::<T::Real>() == 4 {
            1e-4
        } else {
            1e-11
        };
        for (a, b) in outs[0].iter().zip(&outs[1]) {
            let err = (*a - *b).abs_sqr().to_f64().sqrt();
            assert!(
                err <= tol * (1.0 + a.abs_sqr().to_f64().sqrt()),
                "{kind:?}, {dof} dof, in {}: {a} {b}",
                T::NAME
            );
        }
    }
    Ok(())
}

/// Node blocks inverted in CUDA memory, of a matrix formed there, agree with the host's to
/// rounding, singular blocks included.
fn node_blocks(host: &Comm, gpu: &Comm) -> Result<()> {
    let mut got = Vec::new();
    for comm in [host, gpu] {
        let mut a = coupled_laplacian(comm, 12, 1.5)?;
        // Point 0's block becomes singular: its rows are equal.
        let (d, _) = a.blocks_mut();
        if comm.rank() == 0 {
            let (rowptr, _, vals) = d.pattern_values_mut();
            let (lo, mid) = (rowptr[0], rowptr[1]);
            let first: Vec<f64> = vals[lo..mid].to_vec();
            vals[mid..mid + first.len()].copy_from_slice(&first);
        }
        let formed = a.transpose()?.transpose()?;
        let blocks = NodeBlocks::new(&formed);
        let n = blocks.nodes().len() - 1;
        got.push((
            blocks.nodes().to_vec(),
            (0..n)
                .map(|q| blocks.inverse(q).to_vec())
                .collect::<Vec<_>>(),
        ));
    }
    assert_eq!(got[0].0, got[1].0);
    for (h, d) in got[0].1.iter().zip(&got[1].1) {
        assert_close(h, d, "node block");
    }
    Ok(())
}

/// CG with smoothed aggregation takes the same steps in both memories, with each coarse solver,
/// and again after the values change.
fn multigrid(host: &Comm, gpu: &Comm) -> Result<Vec<usize>> {
    let mut all = Vec::new();
    let solvers = [
        None,
        Some(CoarseSolver::Lu),
        Some(CoarseSolver::Inverse),
        Some(CoarseSolver::DenseLu),
    ];
    for solver in solvers {
        let mut its = Vec::new();
        let mut norms = Vec::new();
        for comm in [host, gpu] {
            let mut config = Config::default();
            // cuSOLVER runs in CUDA memory only; the host compares with LU.
            let host_lu = solver == Some(CoarseSolver::DenseLu) && comm.device().cuda().is_none();
            config.coarse_solver = if host_lu {
                Some(CoarseSolver::Lu)
            } else {
                solver
            };
            let mut mg = Mg::new(config);
            mg.set_aggregation();
            let mut ksp = Ksp::new(comm);
            ksp.set_type(KspType::Cg).set_max_it(100).set_rtol(1e-10)?;
            ksp.set_pc(Box::new(mg));
            for scale in [1.0, 2.0] {
                let a = coupled_laplacian(comm, 40, scale)?;
                // The near-null space: each component's constants.
                let components = (0..2)
                    .map(|c| {
                        let l = a.rows();
                        let v = (l.start()..l.end())
                            .map(|r| f64::from(r % 2 == c))
                            .collect();
                        Vector::from_vec(l, v)
                    })
                    .collect::<Result<Vec<_>>>()?;
                ksp.set_near_null_space(Some(NullSpace::new(a.rows(), false, components)?));
                let rhs = Vector::from_vec(a.rows(), local_values(a.rows(), 2.0))?;
                let mut x = Vector::new(a.rows());
                let info = ksp.solve(&a, &rhs, &mut x)?;
                assert!(info.reason.converged(), "{:?}", info.reason);
                its.push(info.iterations);
                norms.push(info.residual_norm);
            }
        }
        assert_eq!(its[..2], its[2..], "{solver:?}");
        for (h, d) in norms[..2].iter().zip(&norms[2..]) {
            assert!((h - d).abs() <= 1e-8 * h, "{solver:?}: {norms:?}");
        }
        all.push(its[0]);
    }
    Ok(all)
}

/// Multicolor Gauss-Seidel in CUDA memory converges to the host's solution, and as a multigrid
/// smoother, pointwise and by node blocks, takes at most half again the host's steps (here
/// 1.2 to 1.5 times), again after the values change (the coloring kept).
fn gauss_seidel(host: &Comm, gpu: &Comm) -> Result<Vec<usize>> {
    let mut sols = Vec::new();
    for comm in [host, gpu] {
        let a = grid_matrix(comm, 30, 20, 0.3)?;
        let b = Vector::from_vec(a.rows(), local_values(a.rows(), 1.0))?;
        let mut x = Vector::new(a.rows());
        let gs = GaussSeidel::new(&a)?;
        assert_eq!(gs.colors().is_some(), comm.device().cuda().is_some());
        gs.sweep(&a, &b, &mut x, true, 400)?;
        sols.push(x.host_view().to_vec());
    }
    assert_close(&sols[0], &sols[1], "gauss-seidel");
    let mut all = Vec::new();
    for point_blocks in [false, true] {
        let mut its = Vec::new();
        for comm in [host, gpu] {
            let mut config = Config::default();
            config.smoother = Smoother::GaussSeidel;
            config.point_blocks = point_blocks;
            let mut mg = Mg::new(config);
            mg.set_aggregation();
            let mut ksp = Ksp::new(comm);
            ksp.set_type(KspType::Cg).set_max_it(100).set_rtol(1e-10)?;
            ksp.set_pc(Box::new(mg));
            for scale in [1.0, 2.0] {
                let a = coupled_laplacian(comm, 40, scale)?;
                let rhs = Vector::from_vec(a.rows(), local_values(a.rows(), 2.0))?;
                let mut x = Vector::new(a.rows());
                let info = ksp.solve(&a, &rhs, &mut x)?;
                assert!(info.reason.converged(), "{:?}", info.reason);
                its.push(info.iterations);
            }
        }
        for (h, d) in its[..2].iter().zip(&its[2..]) {
            assert!(*d <= h + h / 2 + 2, "point blocks {point_blocks}: {its:?}");
        }
        all.extend_from_slice(&its[2..]);
    }
    Ok(all)
}

/// A singular Neumann Laplacian with its constant null space takes the same steps in both
/// memories with each coarse solver, which borders the coarse matrix by the null space.
fn singular(host: &Comm, gpu: &Comm) -> Result<usize> {
    let m = 50;
    let mut its = Vec::new();
    for solver in [
        CoarseSolver::Lu,
        CoarseSolver::Inverse,
        CoarseSolver::DenseLu,
    ] {
        for comm in [host, gpu] {
            let layout = Layout::from_global(comm, m * m)?;
            let mut b = MatBuilder::<f64>::square(&layout);
            for row in layout.start()..layout.end() {
                let (i, j) = (row % m, row / m);
                let nbrs = [
                    (i > 0, row - 1),
                    (i < m - 1, row + 1),
                    (j > 0, row - m),
                    (j < m - 1, row + m),
                ];
                for (ok, col) in nbrs {
                    if ok {
                        b.add(row, col, -1.0)?;
                        b.add(row, row, 1.0)?;
                    }
                }
            }
            let a = b.assemble()?;
            let mut config = Config::default();
            config.coarse_solver = match solver {
                CoarseSolver::DenseLu if comm.device().cuda().is_none() => Some(CoarseSolver::Lu),
                s => Some(s),
            };
            let mut mg = Mg::new(config);
            mg.set_aggregation();
            let mut ksp = Ksp::new(comm);
            ksp.set_type(KspType::Cg).set_max_it(100).set_rtol(1e-10)?;
            ksp.set_null_space(Some(NullSpace::new(&layout, true, Vec::new())?));
            ksp.set_pc(Box::new(mg));
            // A consistent right-hand side: no constant part.
            let mut rhs: Vector<f64> = Vector::from_vec(&layout, local_values(&layout, 5.0))?;
            let mean = rhs.sum()? / (m * m) as f64;
            let mut ones = Vector::new(&layout);
            ones.set(1.0);
            rhs.axpy(-mean, &ones)?;
            let mut x = Vector::new(&layout);
            let info = ksp.solve(&a, &rhs, &mut x)?;
            assert!(info.reason.converged(), "{solver:?}: {:?}", info.reason);
            its.push(info.iterations);
        }
    }
    assert!(its.chunks(2).all(|p| p[0] == p[1]), "{its:?}");
    Ok(its[0])
}

/// Grid matrices built in CUDA memory have the host's rows and off-process columns: in 1-D,
/// 2-D, and 3-D, with star and box stencils, periodic directions shorter than the stencil, and
/// a stencil too large for the device (built on the host).
fn grid_matrices(host: &Comm, gpu: &Comm) -> Result<()> {
    let cases = [
        ([17, 1, 1], 1, 3, Stencil::Star, Boundary::None),
        ([13, 9, 1], 2, 2, Stencil::Box, Boundary::Periodic),
        ([3, 17, 1], 2, 2, Stencil::Box, Boundary::Periodic),
        ([7, 6, 5], 3, 1, Stencil::Star, Boundary::None),
        ([9, 8, 7], 3, 2, Stencil::Box, Boundary::Periodic),
        ([9, 9, 9], 3, 3, Stencil::Box, Boundary::None),
    ];
    for (sizes, dim, width, stencil, boundary) in cases {
        let mut got = Vec::new();
        for comm in [host, gpu] {
            let b = match dim {
                1 => DaBuilder::new_1d(comm, sizes[0]),
                2 => DaBuilder::new_2d(comm, sizes[0], sizes[1]),
                _ => DaBuilder::new_3d(comm, sizes[0], sizes[1], sizes[2]),
            };
            let b = b
                .dof(dim)
                .stencil(stencil)
                .stencil_width(width)
                .boundary(&[boundary; 3][..dim]);
            // One process in x, which the periodic case reaches around.
            let b = if dim > 1 {
                b.processes(&[Some(1), None, None][..dim])
            } else {
                b
            };
            let da = b.build()?;
            let a = da.create_matrix::<f64>()?;
            got.push((rows_of(&a), a.garray().to_vec()));
        }
        assert!(got[0] == got[1], "{sizes:?} {width} {stencil:?}");
    }
    Ok(())
}

/// The residual, AD Jacobian, and AD product of `fun` on `da` at `x` and `a`, given by global
/// index, as host values and matrix rows.
#[allow(clippy::type_complexity)]
fn grid_derivatives<F: PointFunction<D>, const D: usize>(
    da: &Da,
    fun: &F,
    x: impl Fn(GlobalIndex) -> f64,
    a: impl Fn(GlobalIndex) -> f64,
) -> Result<(Vec<f64>, Vec<Vec<(GlobalIndex, f64)>>, Vec<f64>)> {
    let layout = da.layout();
    let values = |g: &dyn Fn(GlobalIndex) -> f64| {
        Vector::from_vec(layout, (layout.start()..layout.end()).map(g).collect())
    };
    let (xv, av) = (values(&x)?, values(&a)?);
    let mut problem = GridResidual::new(da, fun)?;
    let mut f = da.global_vector();
    problem.residual(&xv, &mut f)?;
    problem.jacobian(&xv)?;
    let rows = rows_of(problem.matrix().expect("made by jacobian"));
    let mut y = da.global_vector();
    problem.product(&xv, &av, &mut y)?;
    Ok((f.host_view().to_vec(), rows, y.host_view().to_vec()))
}

/// Pointwise functions compiled for the GPU give the host's residuals, AD Jacobians, and AD
/// products to rounding (the GPU contracts multiplies and adds), on 2-D grids with box and star stencils of widths 1 to 3 (boxes in
/// local and scratch memory), periodic or not, and on a 3-D grid.
fn point_functions(host: &Comm, gpu: &Comm) -> Result<()> {
    for (stencil, width, periodic) in [
        (Stencil::Box, 1, false),
        (Stencil::Star, 2, false),
        (Stencil::Box, 2, true),
        (Stencil::Star, 3, false),
    ] {
        let fun = coupled::Coupled {
            width: width as i64,
            star: u32::from(stencil == Stencil::Star),
            periodic: u32::from(periodic),
            scale: 2.5,
        };
        let boundary = if periodic {
            Boundary::Periodic
        } else {
            Boundary::None
        };
        let mut got = Vec::new();
        for comm in [host, gpu] {
            let da = DaBuilder::new_2d(comm, 13, 9)
                .dof(2)
                .stencil(stencil)
                .stencil_width(width)
                .boundary(&[boundary, boundary])
                .build()?;
            let x = |g: GlobalIndex| 0.05 * (g % 11) as f64 - 0.2;
            let a = |g: GlobalIndex| 1.0 - 0.3 * (g % 7) as f64;
            got.push(grid_derivatives(&da, &fun, x, a)?);
        }
        let what = format!("{stencil:?} {width} {periodic}");
        same_derivatives(&got[0], &got[1], &what);
    }
    let fun = coupled::Bratu3 { lambda: 0.7 };
    let mut got = Vec::new();
    for comm in [host, gpu] {
        let da = DaBuilder::new_3d(comm, 7, 6, 5).build()?;
        let x = |g: GlobalIndex| 0.1 * (g % 5) as f64;
        let a = |g: GlobalIndex| 0.5 - 0.2 * (g % 3) as f64;
        got.push(grid_derivatives(&da, &fun, x, a)?);
    }
    same_derivatives(&got[0], &got[1], "3-D");
    Ok(())
}

/// Residuals, Jacobian rows, and products that agree to rounding.
#[allow(clippy::type_complexity)]
fn same_derivatives(
    a: &(Vec<f64>, Vec<Vec<(GlobalIndex, f64)>>, Vec<f64>),
    b: &(Vec<f64>, Vec<Vec<(GlobalIndex, f64)>>, Vec<f64>),
    what: &str,
) {
    assert_close(&a.0, &b.0, what);
    assert_rows_close(&a.1, &b.1, what);
    assert_close(&a.2, &b.2, what);
}

fn main() -> Result<()> {
    let env = Env::init()?;
    oxpetsc::load_device_kernels(oxpetsc::device_kernels!(coupled));
    let world = env.world();
    let gpu = world.with_device(Device::on(world, MemSpace::Cuda)?);
    bcast::<f64>(world, &gpu)?;
    bcast::<Complex<f32>>(world, &gpu)?;
    let exact = world.with_device(gpu.device().clone().with_mat_mult(MatMultKernel::CpuOrder));
    for comm in [&gpu, &exact] {
        for width in [1, 20] {
            if width == 1 {
                error_sums::<f64>(world, comm)?;
                error_sums::<f32>(world, comm)?;
                dense::<f64>(world, comm)?;
                dense::<f32>(world, comm)?;
            }
            products::<f64>(world, comm, width)?;
            products::<f32>(world, comm, width)?;
            products::<Complex<f64>>(world, comm, width)?;
        }
    }
    formed::<f64>(world, &gpu)?;
    formed::<f32>(world, &gpu)?;
    formed::<Complex<f64>>(world, &gpu)?;
    interpolations(world, &gpu)?;
    node_blocks(world, &gpu)?;
    galerkin(world, &gpu)?;
    grid_matrices(world, &gpu)?;
    point_functions(world, &gpu)?;
    let its = solve(world, &gpu)?;
    let libraries = libraries();
    big_cholesky(world, &gpu)?;
    zero_pivots(world, &gpu)?;
    for &library in &libraries {
        LIBRARY.store(library, Ordering::Relaxed);
        local_solvers(world, &gpu)?;
        typed_solvers::<f32>(world, &gpu)?;
        typed_solvers::<f64>(world, &gpu)?;
        typed_solvers::<Complex<f32>>(world, &gpu)?;
        typed_solvers::<Complex<f64>>(world, &gpu)?;
    }
    let mg = multigrid(world, &gpu)?;
    let neumann = singular(world, &gpu)?;
    let gs = gauss_seidel(world, &gpu)?;
    // Device buffers straight through MPI, when it reads and writes CUDA memory.
    let aware = world.gpu_aware()?;
    if aware {
        let direct = world.with_device(gpu.device().clone().with_gpu_aware_mpi(true));
        bcast::<f64>(world, &direct)?;
        bcast::<Complex<f32>>(world, &direct)?;
        products::<f64>(world, &direct, 20)?;
        point_functions(world, &direct)?;
        local_solvers(world, &direct)?;
        assert_eq!(multigrid(world, &direct)?, mg);
    }
    if world.rank() == 0 {
        println!(
            "gpu-check: ok on {} processes, cg iterations {its}, with aggregation {mg:?}, \
             singular {neumann}, gauss-seidel {gs:?}, gpu-aware MPI {aware}, cuDSS {}",
            world.size(),
            libraries.len() > 2
        );
    }
    env.finalize()
}
