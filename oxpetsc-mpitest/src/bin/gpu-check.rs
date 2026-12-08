//! Checks the star forest, matrix products, and a CG solve in CUDA memory against host memory.
//! Run it with any number of processes on a machine with a CUDA GPU.

use num_complex::Complex;
use oxpetsc::cuda::DeviceArray;
use oxpetsc::{
    BlockPc, Comm, Device, Env, GlobalIndex, Jacobi, Ksp, KspType, Layout, MatBuilder,
    MatMultKernel, MemSpace, RealScalar, Result, Scalar, Sf, SfDeviceBuffers, Vector,
};
use std::sync::Arc;

/// A matrix with empty rows, pairs of rows with the same columns, and off-process columns.
fn matrix<T: Scalar>(layout: &Arc<Layout>) -> Result<oxpetsc::CsrMat<T>> {
    let n = layout.global_size();
    let mut b = MatBuilder::square(layout);
    for g in layout.start()..layout.end() {
        for k in 0..(g / 2) % 4 {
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

/// Products and diagonals agree, also after values change: bit for bit with the CPU-order
/// kernel, to rounding with cuSPARSE.
fn products<T: Scalar>(host: &Comm, gpu: &Comm) -> Result<()> {
    let exact = gpu.device().mat_mult() == MatMultKernel::CpuOrder;
    let tol = if size_of::<T::Real>() == 4 {
        1e-5
    } else {
        1e-13
    };
    let n = 61;
    let (lh, ld) = (Layout::from_global(host, n)?, Layout::from_global(gpu, n)?);
    let (mut ah, mut ad) = (matrix::<T>(&lh)?, matrix::<T>(&ld)?);
    let x = local_values::<T>(&lh, 3.0);
    let (xh, xd) = (Vector::from_vec(&lh, x.clone())?, Vector::from_vec(&ld, x)?);
    let (mut yh, mut yd) = (
        Vector::from_vec(&lh, local_values(&lh, 8.0))?,
        Vector::new(&ld),
    );
    for round in 0..2 {
        ah.mult(&xh, &mut yh)?;
        ad.mult(&xd, &mut yd)?;
        let (h, d) = (yh.host_view(), yd.host_view());
        if exact {
            assert_eq!(*h, *d, "round {round}");
        }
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

fn main() -> Result<()> {
    let env = Env::init()?;
    let world = env.world();
    let gpu = world.with_device(Device::on(world, MemSpace::Cuda)?);
    bcast::<f64>(world, &gpu)?;
    bcast::<Complex<f32>>(world, &gpu)?;
    let exact = world.with_device(gpu.device().clone().with_mat_mult(MatMultKernel::CpuOrder));
    for comm in [&gpu, &exact] {
        products::<f64>(world, comm)?;
        products::<f32>(world, comm)?;
        products::<Complex<f64>>(world, comm)?;
    }
    let its = solve(world, &gpu)?;
    if world.rank() == 0 {
        println!(
            "gpu-check: ok on {} processes, cg iterations {its}",
            world.size()
        );
    }
    env.finalize()
}
