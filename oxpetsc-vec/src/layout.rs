//! Parallel layouts (PETSc's `PetscLayout`).

use oxpetsc_core::{Comm, GlobalIndex, LocalIndex, MemSpace, ReduceOp, Result, ensure};
use std::sync::Arc;

/// The division of the global indices `0..N` into contiguous parts, one per process.
///
/// Process `r` owns the indices `ranges()[r]..ranges()[r + 1]`. The data lives in the
/// [`MemSpace`] of the communicator's device. Vectors and matrices share their layouts through
/// `Arc`, so layout checks also catch data in different memory spaces.
#[derive(Debug)]
pub struct Layout {
    comm: Comm,
    ranges: Vec<GlobalIndex>,
    pub(crate) pool: Arc<crate::pool::Pool>,
}

impl Layout {
    /// Creates a layout from each process's local size. Collective.
    ///
    /// # Errors
    ///
    /// - `OutOfRange` if `local` exceeds the local index limit.
    /// - `Remote` if that happens on another process.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn from_local(comm: &Comm, local: usize) -> Result<Arc<Layout>> {
        comm.all_ok(check_local(local))?;
        let sizes = comm.all_gather(local as GlobalIndex)?;
        let mut ranges = Vec::with_capacity(sizes.len() + 1);
        ranges.push(0);
        for s in sizes {
            ranges.push(ranges.last().copied().unwrap_or(0) + s);
        }
        Ok(Arc::new(Layout {
            comm: comm.clone(),
            ranges,
            pool: Default::default(),
        }))
    }

    /// Creates a layout from the global size, divided as evenly as possible: the first
    /// `N % size` processes get one index more. Collective. All processes must pass the same size.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if processes pass different sizes.
    /// - `ArgWrong` if `global` is negative.
    /// - `OutOfRange` if a local part exceeds the local index limit.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn from_global(comm: &Comm, global: GlobalIndex) -> Result<Arc<Layout>> {
        let lowest = comm.all_reduce(global, ReduceOp::Min)?;
        let highest = comm.all_reduce(global, ReduceOp::Max)?;
        ensure!(
            lowest == highest,
            Incompatible,
            "processes gave different global sizes, from {lowest} to {highest}"
        );
        ensure!(global >= 0, ArgWrong, "global size {global} is negative");
        let size = comm.size() as GlobalIndex;
        let (base, extra) = (global / size, global % size);
        let ranges: Vec<GlobalIndex> = (0..=size).map(|r| r * base + r.min(extra)).collect();
        check_local(usize::try_from(base + GlobalIndex::from(extra > 0)).unwrap_or(usize::MAX))?;
        Ok(Arc::new(Layout {
            comm: comm.clone(),
            ranges,
            pool: Default::default(),
        }))
    }

    /// The memory space of the data, that of the communicator's device.
    pub fn space(&self) -> MemSpace {
        self.comm.device().space()
    }

    /// The communicator.
    #[inline]
    pub fn comm(&self) -> &Comm {
        &self.comm
    }

    /// The global size `N`.
    #[inline]
    pub fn global_size(&self) -> GlobalIndex {
        *self.ranges.last().expect("a layout has at least one range")
    }

    /// The number of indices this process owns.
    #[inline]
    pub fn local_size(&self) -> usize {
        (self.end() - self.start()) as usize
    }

    /// The first index this process owns.
    #[inline]
    pub fn start(&self) -> GlobalIndex {
        self.ranges[self.comm.rank()]
    }

    /// One past the last index this process owns.
    #[inline]
    pub fn end(&self) -> GlobalIndex {
        self.ranges[self.comm.rank() + 1]
    }

    /// The ownership ranges of all processes: `size + 1` values starting with 0.
    #[inline]
    pub fn ranges(&self) -> &[GlobalIndex] {
        &self.ranges
    }

    /// The process that owns a global index, or `None` when the index is out of range.
    #[inline]
    pub fn owner(&self, global: GlobalIndex) -> Option<usize> {
        if global < 0 || global >= self.global_size() {
            return None;
        }
        // The owner is the last process whose range starts at or before the index.
        Some(self.ranges.partition_point(|&start| start <= global) - 1)
    }

    /// Whether this process owns a global index.
    #[inline]
    pub fn owns(&self, global: GlobalIndex) -> bool {
        (self.start()..self.end()).contains(&global)
    }

    /// Whether two layouts divide the same indices the same way on the same communicator, which
    /// includes its device.
    pub fn same(&self, other: &Layout) -> bool {
        std::ptr::eq(self, other) || (self.ranges == other.ranges && self.comm.is_same(&other.comm))
    }
}

#[track_caller]
fn check_local(local: usize) -> Result<()> {
    ensure!(
        local <= LocalIndex::MAX as usize,
        OutOfRange,
        "local size {local} exceeds the local index limit {}; build with the local-index-64 feature",
        LocalIndex::MAX
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::Device;

    #[test]
    fn serial_layouts() -> Result<()> {
        let comm = Comm::serial();
        let a = Layout::from_global(&comm, 10)?;
        assert_eq!(
            (a.start(), a.end(), a.local_size(), a.global_size()),
            (0, 10, 10, 10)
        );
        assert_eq!(a.owner(9), Some(0));
        assert_eq!(a.owner(10), None);
        assert_eq!(a.owner(-1), None);
        let b = Layout::from_local(&comm, 10)?;
        assert!(a.same(&b));
        assert!(!a.same(&*Layout::from_local(&comm, 9)?));
        // The same division on a communicator with another device is another layout.
        let separate = comm.with_device(Device::new(MemSpace::Separate)?);
        let s = Layout::from_global(&separate, 10)?;
        assert_eq!(s.space(), MemSpace::Separate);
        assert!(!a.same(&s) && s.same(&*Layout::from_local(&separate, 10)?));
        assert_eq!(Layout::from_global(&comm, 0)?.local_size(), 0);
        Ok(())
    }

    #[test]
    fn owner_with_empty_parts() {
        let layout = Layout {
            comm: Comm::serial(),
            ranges: vec![0, 3, 3, 3, 7],
            pool: Default::default(),
        };
        assert_eq!(layout.owner(2), Some(0));
        assert_eq!(layout.owner(3), Some(3));
        assert_eq!(layout.owner(6), Some(3));
    }
}
