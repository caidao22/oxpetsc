//! Checks every `Comm` operation. Run it with any number of processes.

use num_complex::Complex64;
use oxpetsc::{Comm, Env, Error, ErrorKind, ReduceOp, Result, ThreadLevel};

fn main() -> Result<()> {
    let env = Env::init()?;
    let world = env.world();
    let rank = world.rank();
    check(world)?;
    check(&world.dup()?)?;
    check(env.self_comm())?;
    check(&Comm::serial())?;

    let parity = world
        .split(Some((rank % 2) as u32), -(rank as i32))?
        .expect("every process has a color");
    assert_eq!(parity.size(), (world.size() + 1 - rank % 2) / 2);
    assert_eq!(
        parity.all_gather(rank as u64)?.first().copied(),
        Some(parity_last(world.size(), rank))
    );
    check(&parity)?;
    let without_zero = world.split((rank != 0).then_some(0), 0)?;
    assert_eq!(without_zero.is_none(), rank == 0);

    // The processes of a host agree on its size, and hosts cover the world.
    let node = world.split_node()?;
    assert_eq!(
        node.all_reduce(node.size() as u64, ReduceOp::Max)?,
        node.size() as u64
    );
    let leaders = u64::from(node.rank() == 0);
    let covered = world.all_reduce(leaders * node.size() as u64, ReduceOp::Sum)?;
    assert_eq!(covered, world.size() as u64);
    check(&node)?;

    if env.thread_level() <= ThreadLevel::Funneled {
        let other = world.clone();
        let result = std::thread::spawn(move || other.barrier())
            .join()
            .expect("thread runs");
        assert_eq!(result.unwrap_err().kind(), ErrorKind::Unsupported);
    }

    if rank == 0 {
        println!("comm-check: ok on {} processes", world.size());
    }
    env.finalize()
}

/// The highest rank with the same parity as `rank`, which comes first because keys are negated ranks.
fn parity_last(size: usize, rank: usize) -> u64 {
    let last = size - 1;
    (if last % 2 == rank % 2 { last } else { last - 1 }) as u64
}

fn check(comm: &Comm) -> Result<()> {
    let (rank, size) = (comm.rank() as i64, comm.size() as i64);
    let triangle = size * (size - 1) / 2;

    assert_eq!(comm.all_reduce(rank, ReduceOp::Sum)?, triangle);
    assert_eq!(
        comm.all_reduce(rank as i32 + 1, ReduceOp::Prod)?,
        (1..=size as i32).product::<i32>()
    );
    assert_eq!(
        comm.all_reduce(rank as u32, ReduceOp::Max)?,
        size as u32 - 1
    );
    assert_eq!(comm.all_reduce(rank as f64 + 0.5, ReduceOp::Min)?, 0.5);
    assert_eq!(comm.all_reduce(rank == 0, ReduceOp::And)?, size == 1);
    assert!(comm.all_reduce(rank == 0, ReduceOp::Or)?);
    let z = comm.all_reduce(Complex64::new(1.0, rank as f64), ReduceOp::Sum)?;
    assert_eq!(z, Complex64::new(size as f64, triangle as f64));

    let mut v = [rank, rank, 1];
    comm.all_reduce_in_place(&mut v, ReduceOp::Sum)?;
    assert_eq!(v, [triangle, triangle, size]);

    let root = comm.size() - 1;
    let mut b = [rank as f32 * 10.0, 7.0];
    comm.broadcast(&mut b, root)?;
    assert_eq!(b, [root as f32 * 10.0, 7.0]);

    assert_eq!(
        comm.all_gather(rank * rank)?,
        (0..size).map(|r| r * r).collect::<Vec<_>>()
    );
    assert_eq!(
        comm.exclusive_sum(rank as usize + 1)?,
        (rank * (rank + 1) / 2) as usize
    );

    // Argument errors are the same on every process and do not reach MPI.
    let kind = comm
        .all_reduce(Complex64::new(1.0, 0.0), ReduceOp::Max)
        .unwrap_err()
        .kind();
    assert_eq!(kind, ErrorKind::Unsupported);
    assert_eq!(
        comm.broadcast(&mut b, root + 1).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    let last_fails: Result<()> = if rank == size - 1 {
        Err(Error::new(ErrorKind::ArgWrong, "deliberate failure"))
    } else {
        Ok(())
    };
    let e = comm.all_ok(last_fails).unwrap_err();
    if rank == size - 1 {
        assert_eq!(e.kind(), ErrorKind::ArgWrong);
    } else {
        assert_eq!(e.kind(), ErrorKind::Remote);
        assert_eq!(
            e.message(),
            format!("the operation failed on rank {}", size - 1)
        );
    }
    assert_eq!(comm.all_ok(Ok(5))?, 5);
    comm.barrier()
}
