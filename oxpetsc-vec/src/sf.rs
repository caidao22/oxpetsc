//! Star forests (PETSc's `PetscSF`): the communication pattern from owned values to copies.

use crate::Layout;
use oxpetsc_core::{Comm, CommData, Exchange, GlobalIndex, LocalIndex, Result, ensure, log_event};
use std::collections::BTreeMap;

/// A communication pattern from roots, the values a process owns, to leaves, copies of roots
/// that may live on other processes.
///
/// Each leaf refers to one root. [`Sf::bcast_begin`] copies root values to leaves, and the caller
/// can compute while messages are in flight.
#[derive(Debug)]
pub struct Sf {
    comm: Comm,
    nroots: usize,
    nleaves: usize,
    // Sends: for each process that has leaves of our roots, the roots it needs, in order.
    send_ranks: Vec<usize>,
    send_offsets: Vec<usize>,
    send_roots: Vec<usize>,
    // Receives: for each process that owns roots of our leaves, the leaves they fill, in order.
    recv_ranks: Vec<usize>,
    recv_offsets: Vec<usize>,
    recv_leaves: Vec<usize>,
}

impl Sf {
    /// Creates a star forest whose leaf `i` is the root with global index `leaves[i]` of the
    /// `roots` layout. Collective.
    ///
    /// # Errors
    ///
    /// - `OutOfRange` if a leaf index is outside the `roots` layout.
    /// - `Remote` if that happens on another process.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn from_global_indices(roots: &Layout, leaves: &[GlobalIndex]) -> Result<Sf> {
        let comm = roots.comm();
        let size = comm.size();
        let mut by_owner: BTreeMap<usize, (Vec<usize>, Vec<LocalIndex>)> = BTreeMap::new();
        let mut invalid = None;
        for (leaf, &g) in leaves.iter().enumerate() {
            match roots.owner(g) {
                Some(r) => {
                    let entry = by_owner.entry(r).or_default();
                    entry.0.push(leaf);
                    entry.1.push((g - roots.ranges()[r]) as LocalIndex);
                }
                None => invalid = invalid.or(Some(g)),
            }
        }
        comm.all_ok(match invalid {
            None => Ok(()),
            Some(g) => Err(oxpetsc_core::Error::new(
                oxpetsc_core::ErrorKind::OutOfRange,
                format!("leaf index {g} is not in 0..{}", roots.global_size()),
            )),
        })?;

        let mut wanted = vec![0_u64; size];
        for (&r, (leaf_ids, _)) in &by_owner {
            wanted[r] = leaf_ids.len() as u64;
        }
        let requested = comm.all_to_all(&wanted)?;
        let send_ranks: Vec<usize> = (0..size).filter(|&r| requested[r] > 0).collect();
        let recv_specs: Vec<(usize, usize)> = send_ranks
            .iter()
            .map(|&r| (r, requested[r] as usize))
            .collect();

        let mut recv_ranks = Vec::with_capacity(by_owner.len());
        let mut recv_offsets = vec![0];
        let mut recv_leaves = Vec::with_capacity(leaves.len());
        let mut requests = Vec::with_capacity(by_owner.len());
        for (r, (leaf_ids, root_ids)) in by_owner {
            recv_ranks.push(r);
            recv_leaves.extend(leaf_ids);
            recv_offsets.push(recv_leaves.len());
            requests.push((r, root_ids));
        }
        // Tell each owner which of its roots this process needs.
        let asked = comm.exchange(requests, &recv_specs)?.wait()?;
        let mut send_offsets = vec![0];
        let mut send_roots = Vec::new();
        for list in asked {
            send_roots.extend(list.into_iter().map(|i| i as usize));
            send_offsets.push(send_roots.len());
        }
        Ok(Sf {
            comm: comm.clone(),
            nroots: roots.local_size(),
            nleaves: leaves.len(),
            send_ranks,
            send_offsets,
            send_roots,
            recv_ranks,
            recv_offsets,
            recv_leaves,
        })
    }

    /// The number of roots on this process.
    pub fn nroots(&self) -> usize {
        self.nroots
    }

    /// The number of leaves on this process.
    pub fn nleaves(&self) -> usize {
        self.nleaves
    }

    /// Starts copying root values to leaves. Collective. The roots are read here, so they can
    /// change before [`SfBcast::end`].
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `roots` does not hold one value per root.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn bcast_begin<T: CommData>(&self, roots: &[T]) -> Result<SfBcast<'_, T>> {
        ensure!(
            roots.len() == self.nroots,
            Incompatible,
            "{} root values for {} roots",
            roots.len(),
            self.nroots
        );
        let _e = log_event!("SFBcastBegin");
        let sends = self
            .send_ranks
            .iter()
            .enumerate()
            .map(|(k, &r)| {
                let ids = &self.send_roots[self.send_offsets[k]..self.send_offsets[k + 1]];
                (r, ids.iter().map(|&i| roots[i]).collect())
            })
            .collect();
        let recvs: Vec<(usize, usize)> = self
            .recv_ranks
            .iter()
            .enumerate()
            .map(|(k, &r)| (r, self.recv_offsets[k + 1] - self.recv_offsets[k]))
            .collect();
        Ok(SfBcast {
            sf: self,
            exchange: self.comm.exchange(sends, &recvs)?,
        })
    }

    /// Copies root values to leaves. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `roots` or `leaves` has the wrong length.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn bcast<T: CommData>(&self, roots: &[T], leaves: &mut [T]) -> Result<()> {
        self.bcast_begin(roots)?.end(leaves)
    }
}

/// A [`Sf::bcast_begin`] in progress.
#[must_use = "the leaves are filled in SfBcast::end()"]
pub struct SfBcast<'a, T: CommData> {
    sf: &'a Sf,
    exchange: Exchange<T>,
}

impl<T: CommData> SfBcast<'_, T> {
    /// Waits for the messages and fills the leaves.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `leaves` does not hold one value per leaf.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn end(self, leaves: &mut [T]) -> Result<()> {
        let sf = self.sf;
        ensure!(
            leaves.len() == sf.nleaves,
            Incompatible,
            "{} leaf values for {} leaves",
            leaves.len(),
            sf.nleaves
        );
        let _e = log_event!("SFBcastEnd");
        for (k, data) in self.exchange.wait()?.into_iter().enumerate() {
            let ids = &sf.recv_leaves[sf.recv_offsets[k]..sf.recv_offsets[k + 1]];
            for (&leaf, value) in ids.iter().zip(data) {
                leaves[leaf] = value;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_bcast() -> Result<()> {
        let roots = Layout::from_global(&Comm::serial(), 5)?;
        let sf = Sf::from_global_indices(&roots, &[4, 0, 4, 2])?;
        let mut leaves = [0_i64; 4];
        sf.bcast(&[10, 11, 12, 13, 14], &mut leaves)?;
        assert_eq!(leaves, [14, 10, 14, 12]);
        assert!(Sf::from_global_indices(&roots, &[5]).is_err());
        Ok(())
    }
}
