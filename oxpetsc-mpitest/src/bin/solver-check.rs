//! Checks layouts, vectors, the star forest, matrix assembly and products, preconditioners, and
//! solves. Run it with any number of processes.

use oxpetsc::{
    BlockPc, ConvergedReason, Env, ErrorKind, GlobalIndex, Ilu0, InsertMode, Ksp, KspType, Layout,
    MatBuilder, NormType, Result, Sf, SinglePrecision, Transposer, Vector,
};

fn main() -> Result<()> {
    let env = Env::init()?;
    let world = env.world();
    let (rank, size) = (world.rank(), world.size());

    // The first n % size processes own one more index.
    let n: GlobalIndex = 10;
    let layout = Layout::from_global(world, n)?;
    let (base, extra) = (n / size as GlobalIndex, n % size as GlobalIndex);
    let expected = base + GlobalIndex::from((rank as GlobalIndex) < extra);
    assert_eq!(layout.local_size() as GlobalIndex, expected);
    assert_eq!(layout.end() - layout.start(), expected);
    assert_eq!(layout.ranges().last(), Some(&n));
    if expected > 0 {
        assert_eq!(layout.owner(layout.start()), Some(rank));
    }
    let local = |f: &dyn Fn(GlobalIndex) -> f64| -> Vec<f64> {
        (layout.start()..layout.end()).map(f).collect()
    };

    // Reductions over x = (0, 1, ..., 9) and y = 1.
    let x = Vector::from_vec(&layout, local(&|g| g as f64))?;
    let mut y = Vector::new(&layout);
    y.set(1.0);
    assert_eq!(x.dot(&y)?, 45.0);
    assert_eq!(x.mdot(&[&y, &x])?, [45.0, 285.0]);
    assert_eq!(x.sum()?, 45.0);
    assert_eq!(x.norm(NormType::One)?, 45.0);
    assert_eq!(x.norm(NormType::Infinity)?, 9.0);
    assert_eq!(x.norm(NormType::Two)?, 285.0_f64.sqrt());

    // Each process gathers roots it may not own, with repeats.
    let leaves: Vec<GlobalIndex> = (0..6)
        .map(|k| (rank as GlobalIndex * 3 + k * 7) % n)
        .collect();
    let sf = Sf::from_global_indices(&layout, &leaves)?;
    let roots: Vec<i64> = (layout.start()..layout.end()).map(|g| 100 + g).collect();
    let mut got = vec![0; leaves.len()];
    sf.bcast(&roots, &mut got)?;
    assert_eq!(got, leaves.iter().map(|g| 100 + g).collect::<Vec<_>>());

    // Every process adds to every row, so off-process entries are summed: A = size (I + P),
    // where P shifts by 3.
    let mut b = MatBuilder::square(&layout);
    for i in 0..n {
        b.add(i, i, 1.0)?;
        b.add(i, (i + 3) % n, 1.0)?;
    }
    let a = b.assemble()?;
    let mut ax = Vector::new(&layout);
    a.mult(&x, &mut ax)?;
    let s = size as f64;
    assert_eq!(
        ax.as_slice(),
        local(&|i| s * (i + (i + 3) % n) as f64).as_slice()
    );

    // Inserting the same entries everywhere leaves one copy.
    let mut b = MatBuilder::square(&layout);
    for i in 0..n {
        b.insert(i, n - 1 - i, 2.0)?;
    }
    b.assemble()?.mult(&y, &mut ax)?;
    assert!(ax.as_slice().iter().all(|&v| v == 2.0));

    // A rectangular matrix: A(i, i mod 7) = 1.
    let cols = Layout::from_global(world, 7)?;
    let mut b = MatBuilder::new(&layout, &cols)?;
    if rank == 0 {
        b.set_block(
            InsertMode::Add,
            &(0..n).collect::<Vec<_>>(),
            &[0],
            &[0.0; 10],
        )?;
    }
    for i in layout.start()..layout.end() {
        b.add(i, i % 7, 1.0)?;
    }
    let r = b.assemble()?;
    let xc = Vector::from_vec(
        &cols,
        (cols.start()..cols.end()).map(|g| g as f64).collect(),
    )?;
    r.mult(&xc, &mut ax)?;
    assert_eq!(ax.as_slice(), local(&|i| (i % 7) as f64).as_slice());

    // The transpose of the rectangular matrix: (R^T y)_j = the number of rows i with i % 7 = j,
    // and transposing twice gives R back.
    let rt = r.transpose()?;
    assert!(rt.rows().same(&cols) && rt.cols().same(&layout));
    let mut yc = Vector::new(&cols);
    rt.mult(&y, &mut yc)?;
    let count = |j: GlobalIndex| (0..n).filter(|i| i % 7 == j).count() as f64;
    let expect: Vec<f64> = (cols.start()..cols.end()).map(count).collect();
    assert_eq!(yc.as_slice(), expect.as_slice());
    let rtt = rt.transpose()?;
    for i in 0..layout.local_size() {
        assert_eq!(rtt.row(i), r.row(i));
    }
    // A transpose plan moves new values to the same places as a fresh transpose.
    let mut r2 = r.clone();
    let mut plan = Transposer::new(&r2)?;
    for (k, v) in r2.blocks_mut().1.values_mut().iter_mut().enumerate() {
        *v += k as f64 + 0.5;
    }
    for (k, v) in r2.blocks_mut().0.values_mut().iter_mut().enumerate() {
        *v -= k as f64;
    }
    let fresh = r2.transpose()?;
    let planned = plan.update(&r2)?;
    for i in 0..cols.local_size() {
        assert_eq!(planned.row(i), fresh.row(i));
    }

    // Solves of the 1-D Laplacian with solution u_i = i.
    let m: GlobalIndex = 50;
    let layout = Layout::from_global(world, m)?;
    let mut b = MatBuilder::square(&layout);
    for i in layout.start()..layout.end() {
        b.add(i, i, 2.0)?;
        if i > 0 {
            b.add(i, i - 1, -1.0)?;
        }
        if i < m - 1 {
            b.add(i, i + 1, -1.0)?;
        }
    }
    let a = b.assemble()?;
    let u = Vector::from_vec(
        &layout,
        (layout.start()..layout.end()).map(|g| g as f64).collect(),
    )?;
    let mut rhs = Vector::new(&layout);
    a.mult(&u, &mut rhs)?;
    let error = |x: &Vector<f64>| -> Result<f64> {
        let mut e = x.clone();
        e.axpy(-1.0, &u)?;
        e.norm(NormType::Two)
    };
    let options = env.options();

    // Jacobi does not depend on the process count, so neither do the CG iterations.
    options.set("cg_pc_type", Some("jacobi"));
    let mut ksp = Ksp::new(world);
    ksp.set_options_prefix("cg_")
        .set_type(KspType::Cg)
        .set_rtol(1e-12)?;
    ksp.set_from_options(options)?;
    let mut x = Vector::new(&layout);
    let cg = ksp.solve(&a, &rhs, &mut x)?;
    assert_eq!(cg.reason, ConvergedReason::ConvergedRtol);
    assert!(error(&x)? < 1e-8);

    // GMRES with block Jacobi ILU(0), in double and in single precision. Rounding to single
    // precision makes B nonlinear, which limits the error to a few ulps of ||u|| = 205.
    for (single, tol) in [(false, 1e-6), (true, 1e-3)] {
        let mut ksp = Ksp::new(world);
        ksp.set_rtol(1e-10)?.set_gmres_restart(10)?;
        if single {
            let ilu = SinglePrecision::<f64>::new(Box::new(Ilu0::new()));
            ksp.set_pc(Box::new(BlockPc::new(Box::new(ilu))));
        }
        let info = ksp.solve(&a, &rhs, &mut x)?;
        assert_eq!(info.reason, ConvergedReason::ConvergedRtol);
        assert!(error(&x)? < tol, "single {single}: {}", error(&x)?);
    }

    // A zero pivot on one process is an error on all.
    let mut b = MatBuilder::square(&layout);
    for i in layout.start()..layout.end() {
        b.add(i, i, if i == m - 1 { 0.0 } else { 1.0 })?;
    }
    let singular = b.assemble()?;
    let kind = Ksp::new(world)
        .solve(&singular, &rhs, &mut x)
        .unwrap_err()
        .kind();
    let owner = layout.owner(m - 1).expect("an owner");
    let expected = if rank == owner {
        ErrorKind::ZeroPivot
    } else {
        ErrorKind::Remote
    };
    assert_eq!(kind, expected);

    if rank == 0 {
        println!(
            "solver-check: ok on {size} processes, cg iterations {}",
            cg.iterations
        );
    }
    env.finalize()
}
