//! Star forests (PETSc's `PetscSF`): the communication pattern from owned values to copies.

use crate::Layout;
use oxpetsc_core::{Comm, CommData, Exchange, GlobalIndex, LocalIndex, Result, ensure, log_event};
use std::collections::BTreeMap;
#[cfg(feature = "cuda")]
use {
    crate::Vector,
    crate::cuda::{DeviceArray, KernelArg, launch_vector_kernel, vector_kernel_name},
    oxpetsc_core::{Scalar, cuda::Cuda},
    std::sync::{Arc, OnceLock},
};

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
    #[cfg(feature = "cuda")]
    device: OnceLock<DeviceIndices>,
}

/// The index arrays of a star forest in CUDA memory.
#[cfg(feature = "cuda")]
#[derive(Debug)]
struct DeviceIndices {
    send_roots: DeviceArray<usize>,
    // None if the received values fill the leaves in order.
    recv_leaves: Option<DeviceArray<usize>>,
    // For a reduction: each distinct root of send_roots, ascending, and its positions there,
    // ascending, by offsets.
    sum_roots: DeviceArray<usize>,
    sum_ptr: DeviceArray<usize>,
    sum_pos: DeviceArray<usize>,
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
            #[cfg(feature = "cuda")]
            device: OnceLock::new(),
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
        Ok(SfBcast {
            sf: self,
            exchange: self.comm.exchange(sends, &self.recv_specs())?,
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

    /// Copies `width` consecutive values of each root to its leaves. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `roots` or `leaves` does not hold `width` values per root or leaf.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn bcast_blocks<T: CommData>(
        &self,
        roots: &[T],
        leaves: &mut [T],
        width: usize,
    ) -> Result<()> {
        ensure!(
            roots.len() == self.nroots * width && leaves.len() == self.nleaves * width,
            Incompatible,
            "{} root and {} leaf values for {} roots and {} leaves of width {width}",
            roots.len(),
            leaves.len(),
            self.nroots,
            self.nleaves
        );
        let _e = log_event!("SFBcastBegin");
        let sends = self
            .send_ranks
            .iter()
            .enumerate()
            .map(|(k, &r)| {
                let ids = &self.send_roots[self.send_offsets[k]..self.send_offsets[k + 1]];
                let data = ids
                    .iter()
                    .flat_map(|&i| roots[i * width..(i + 1) * width].iter().copied())
                    .collect();
                (r, data)
            })
            .collect();
        let recvs: Vec<(usize, usize)> = self
            .recv_specs()
            .into_iter()
            .map(|(r, n)| (r, n * width))
            .collect();
        let parts = self.comm.exchange(sends, &recvs)?.wait()?;
        for (k, data) in parts.into_iter().enumerate() {
            let ids = &self.recv_leaves[self.recv_offsets[k]..self.recv_offsets[k + 1]];
            for (&leaf, block) in ids.iter().zip(data.chunks_exact(width.max(1))) {
                leaves[leaf * width..(leaf + 1) * width].copy_from_slice(block);
            }
        }
        Ok(())
    }

    /// Combines `width` consecutive values of each leaf into its root with `op`, the reverse of
    /// [`Sf::bcast_blocks`] (PETSc's `PetscSFReduce`). Contributions arrive by process in rank
    /// order and by leaf in order within a process. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `roots` or `leaves` does not hold `width` values per root or leaf.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn reduce_blocks<T: CommData>(
        &self,
        leaves: &[T],
        roots: &mut [T],
        width: usize,
        op: impl Fn(&mut T, T),
    ) -> Result<()> {
        ensure!(
            roots.len() == self.nroots * width && leaves.len() == self.nleaves * width,
            Incompatible,
            "{} root and {} leaf values for {} roots and {} leaves of width {width}",
            roots.len(),
            leaves.len(),
            self.nroots,
            self.nleaves
        );
        let _e = log_event!("SFReduce");
        let sends = self
            .recv_ranks
            .iter()
            .enumerate()
            .map(|(k, &r)| {
                let ids = &self.recv_leaves[self.recv_offsets[k]..self.recv_offsets[k + 1]];
                let data = ids
                    .iter()
                    .flat_map(|&i| leaves[i * width..(i + 1) * width].iter().copied())
                    .collect();
                (r, data)
            })
            .collect();
        let recvs: Vec<(usize, usize)> = self
            .send_ranks
            .iter()
            .enumerate()
            .map(|(k, &r)| (r, (self.send_offsets[k + 1] - self.send_offsets[k]) * width))
            .collect();
        let parts = self.comm.exchange(sends, &recvs)?.wait()?;
        for (k, data) in parts.into_iter().enumerate() {
            let ids = &self.send_roots[self.send_offsets[k]..self.send_offsets[k + 1]];
            for (&root, block) in ids.iter().zip(data.chunks_exact(width.max(1))) {
                for (r, &v) in roots[root * width..(root + 1) * width]
                    .iter_mut()
                    .zip(block)
                {
                    op(r, v);
                }
            }
        }
        Ok(())
    }

    /// The receive counts by process, for `Comm::exchange`.
    fn recv_specs(&self) -> Vec<(usize, usize)> {
        self.recv_ranks
            .iter()
            .enumerate()
            .map(|(k, &r)| (r, self.recv_offsets[k + 1] - self.recv_offsets[k]))
            .collect()
    }

    /// The index arrays in CUDA memory, uploaded on first use.
    #[cfg(feature = "cuda")]
    fn device_indices(&self, cuda: &Arc<Cuda>) -> Result<&DeviceIndices> {
        if let Some(d) = self.device.get() {
            return Ok(d);
        }
        let in_order = self.recv_leaves.iter().enumerate().all(|(k, &l)| k == l)
            && self.recv_leaves.len() == self.nleaves;
        let mut by_root: Vec<(usize, usize)> = self
            .send_roots
            .iter()
            .enumerate()
            .map(|(p, &r)| (r, p))
            .collect();
        by_root.sort_unstable();
        let (mut sum_roots, mut sum_ptr) = (Vec::new(), vec![0]);
        for (k, &(r, _)) in by_root.iter().enumerate() {
            if sum_roots.last() != Some(&r) {
                if k > 0 {
                    sum_ptr.push(k);
                }
                sum_roots.push(r);
            }
        }
        if !by_root.is_empty() {
            sum_ptr.push(by_root.len());
        }
        let sum_pos: Vec<usize> = by_root.iter().map(|&(_, p)| p).collect();
        let d = DeviceIndices {
            sum_roots: DeviceArray::from_host(cuda, &sum_roots)?,
            sum_ptr: DeviceArray::from_host(cuda, &sum_ptr)?,
            sum_pos: DeviceArray::from_host(cuda, &sum_pos)?,
            send_roots: DeviceArray::from_host(cuda, &self.send_roots)?,
            recv_leaves: if in_order {
                None
            } else {
                Some(DeviceArray::from_host(cuda, &self.recv_leaves)?)
            },
        };
        Ok(self.device.get_or_init(|| d))
    }

    /// Starts copying root values in CUDA memory to leaves in CUDA memory. Collective. The roots
    /// are packed on the device and sent from there by a GPU-aware MPI
    /// ([`Device::gpu_aware_mpi`](oxpetsc_core::Device::gpu_aware_mpi)), else through host
    /// memory, so they can change before [`SfDeviceBcast::end`].
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `roots` does not hold one value per root.
    /// - `Unsupported` if `roots` is not in CUDA memory or `T` has no CUDA kernels.
    /// - `Device` if a copy or kernel fails.
    /// - `Comm` if the communication library fails.
    #[cfg(feature = "cuda")]
    #[track_caller]
    pub fn bcast_device_begin<'a, T: Scalar>(
        &'a self,
        roots: &Vector<T>,
        buffers: &'a mut SfDeviceBuffers<T>,
    ) -> Result<SfDeviceBcast<'a, T>> {
        ensure!(
            roots.layout().local_size() == self.nroots,
            Incompatible,
            "{} root values for {} roots",
            roots.layout().local_size(),
            self.nroots
        );
        let (Some(cuda), Some(src), Some(gather)) = (
            roots.comm().device().cuda(),
            roots.device_ptr(),
            vector_kernel_name::<T>("gather"),
        ) else {
            oxpetsc_core::bail!(Unsupported, "a device broadcast needs roots in CUDA memory");
        };
        let _e = log_event!("SFBcastBegin");
        let idx = self.device_indices(cuda)?;
        let n = self.send_roots.len();
        let packed = SfDeviceBuffers::sized(&mut buffers.packed, cuda, n)?;
        // SAFETY: gather_S(x, idx, n, out) reads x at the n roots of send_roots, which are below
        // nroots, the length of the roots, and writes the n entries of packed.
        unsafe {
            launch_vector_kernel(
                cuda,
                &gather,
                n,
                &[
                    KernelArg::U64(src),
                    KernelArg::U64(idx.send_roots.ptr()),
                    KernelArg::U64(n as u64),
                    KernelArg::U64(packed.ptr()),
                ],
            )?;
        }
        if roots.comm().device().gpu_aware_mpi() {
            return self.bcast_device_aware(cuda, buffers);
        }
        buffers.host.resize(n, T::zero());
        // Without sends, skip the copy, which waits for the stream.
        if n > 0 {
            packed.copy_to_host(&mut buffers.host)?;
        }
        let sends = self
            .send_ranks
            .iter()
            .enumerate()
            .map(|(k, &r)| {
                (
                    r,
                    buffers.host[self.send_offsets[k]..self.send_offsets[k + 1]].to_vec(),
                )
            })
            .collect();
        Ok(SfDeviceBcast {
            sf: self,
            cuda: cuda.clone(),
            exchange: Messages::Host(self.comm.exchange(sends, &self.recv_specs())?),
            buffers,
        })
    }

    /// The messages of [`Sf::bcast_device_begin`] between device buffers, from the packed roots
    /// into the unpacked leaves.
    #[cfg(feature = "cuda")]
    fn bcast_device_aware<'a, T: Scalar>(
        &'a self,
        cuda: &Arc<Cuda>,
        buffers: &'a mut SfDeviceBuffers<T>,
    ) -> Result<SfDeviceBcast<'a, T>> {
        let received = self.recv_offsets.last().copied().unwrap_or(0);
        SfDeviceBuffers::sized(&mut buffers.unpacked, cuda, received)?;
        let (packed, unpacked) = (
            buffers.packed.as_ref().expect("sized by the begin"),
            buffers.unpacked.as_ref().expect("sized above"),
        );
        // MPI reads the packed roots once the gather kernel is done, and writes the unpacked
        // buffer once earlier kernels have read it. Without messages, skip the wait, which
        // would stall every product's launches behind the stream.
        if !self.send_ranks.is_empty() || !self.recv_ranks.is_empty() {
            packed.synchronize()?;
        }
        let size = size_of::<T>() as u64;
        let segments = |ranks: &[usize], offsets: &[usize], base: u64| -> Vec<_> {
            ranks
                .iter()
                .enumerate()
                .map(|(k, &r)| {
                    let at = base + offsets[k] as u64 * size;
                    (r, at, offsets[k + 1] - offsets[k])
                })
                .collect()
        };
        let sends = segments(&self.send_ranks, &self.send_offsets, packed.ptr());
        let recvs = segments(&self.recv_ranks, &self.recv_offsets, unpacked.ptr());
        // SAFETY: the segments lie in the packed and unpacked device buffers, which the
        // returned broadcast borrows mutably until its end waits for the messages.
        let exchange = unsafe { self.comm.exchange_raw::<T>(&sends, &recvs)? };
        Ok(SfDeviceBcast {
            sf: self,
            cuda: cuda.clone(),
            exchange: Messages::Device(exchange),
            buffers,
        })
    }
}

#[cfg(feature = "cuda")]
impl Sf {
    /// Adds the leaf values in CUDA memory to their roots in CUDA memory, as
    /// [`Sf::reduce_blocks`] adds with width 1 and in its order. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `leaves` or `roots` has the wrong length.
    /// - `Unsupported` if `roots` is not in CUDA memory or `T` has no CUDA kernels.
    /// - `Device` if a copy or kernel fails.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn reduce_add_device<T: Scalar>(
        &self,
        leaves: &DeviceArray<T>,
        roots: &mut Vector<T>,
        buffers: &mut SfDeviceBuffers<T>,
    ) -> Result<()> {
        ensure!(
            roots.layout().local_size() == self.nroots && leaves.len() == self.nleaves,
            Incompatible,
            "{} root and {} leaf values for {} roots and {} leaves",
            roots.layout().local_size(),
            leaves.len(),
            self.nroots,
            self.nleaves
        );
        let cuda = roots.comm().device().cuda().cloned();
        let (Some(cuda), Some(dst), Some(gather)) = (
            cuda,
            roots.device_ptr_mut(),
            vector_kernel_name::<T>("gather"),
        ) else {
            oxpetsc_core::bail!(Unsupported, "a device reduction needs roots in CUDA memory");
        };
        let _e = log_event!("SFReduce");
        let idx = self.device_indices(&cuda)?;
        // The leaves in the order of the messages: as they are, or gathered.
        let sent = self.recv_offsets.last().copied().unwrap_or(0);
        let packed = match &idx.recv_leaves {
            None => leaves,
            Some(order) => {
                let out = SfDeviceBuffers::sized(&mut buffers.unpacked, &cuda, sent)?;
                // SAFETY: gather_S(x, idx, n, out) reads the leaves at the sent indices of
                // recv_leaves, below nleaves, and writes the sent entries of out.
                unsafe {
                    launch_vector_kernel(
                        &cuda,
                        &gather,
                        sent,
                        &[
                            KernelArg::U64(leaves.ptr()),
                            KernelArg::U64(order.ptr()),
                            KernelArg::U64(sent as u64),
                            KernelArg::U64(out.ptr()),
                        ],
                    )?;
                }
                &*out
            }
        };
        let n = self.send_roots.len();
        let has_messages = !self.send_ranks.is_empty() || !self.recv_ranks.is_empty();
        let received = SfDeviceBuffers::sized(&mut buffers.packed, &cuda, n)?;
        if roots.comm().device().gpu_aware_mpi() {
            if has_messages {
                packed.synchronize()?;
            }
            let size = size_of::<T>() as u64;
            let segments = |ranks: &[usize], offsets: &[usize], base: u64| -> Vec<_> {
                ranks
                    .iter()
                    .enumerate()
                    .map(|(k, &r)| {
                        (
                            r,
                            base + offsets[k] as u64 * size,
                            offsets[k + 1] - offsets[k],
                        )
                    })
                    .collect()
            };
            let sends = segments(&self.recv_ranks, &self.recv_offsets, packed.ptr());
            let recvs = segments(&self.send_ranks, &self.send_offsets, received.ptr());
            // SAFETY: the segments lie in the packed leaves and the received buffer, which
            // stay alive and unchanged until the wait below.
            unsafe { self.comm.exchange_raw::<T>(&sends, &recvs)? }.wait()?;
        } else {
            let host = &mut buffers.host;
            host.resize(sent, T::zero());
            if sent > 0 {
                packed.copy_to_host(host)?;
            }
            let sends = self
                .recv_ranks
                .iter()
                .enumerate()
                .map(|(k, &r)| {
                    (
                        r,
                        host[self.recv_offsets[k]..self.recv_offsets[k + 1]].to_vec(),
                    )
                })
                .collect();
            let recvs: Vec<(usize, usize)> = self
                .send_ranks
                .iter()
                .enumerate()
                .map(|(k, &r)| (r, self.send_offsets[k + 1] - self.send_offsets[k]))
                .collect();
            let parts = self.comm.exchange(sends, &recvs)?.wait()?;
            host.clear();
            for data in parts {
                host.extend(data);
            }
            if n > 0 {
                received.copy_from_host(host)?;
            }
        }
        let radd = vector_kernel_name::<T>("radd").expect("checked above");
        let distinct = idx.sum_roots.len();
        // SAFETY: radd_S(in, roots, ptr, pos, n, y) reads the n received values at the positions
        // of sum_pos and adds them to y at the distinct roots of sum_roots, below nroots.
        unsafe {
            launch_vector_kernel(
                &cuda,
                &radd,
                distinct,
                &[
                    KernelArg::U64(received.ptr()),
                    KernelArg::U64(idx.sum_roots.ptr()),
                    KernelArg::U64(idx.sum_ptr.ptr()),
                    KernelArg::U64(idx.sum_pos.ptr()),
                    KernelArg::U64(distinct as u64),
                    KernelArg::U64(dst),
                ],
            )
        }
    }
}

/// The messages of a device broadcast: through host memory, or between device buffers.
#[cfg(feature = "cuda")]
enum Messages<T: Scalar> {
    Host(Exchange<T>),
    Device(oxpetsc_core::RawExchange),
}

/// Buffers that [`Sf::bcast_device_begin`] reuses from call to call.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct SfDeviceBuffers<T> {
    packed: Option<DeviceArray<T>>,
    unpacked: Option<DeviceArray<T>>,
    host: Vec<T>,
}

#[cfg(feature = "cuda")]
impl<T> Default for SfDeviceBuffers<T> {
    fn default() -> Self {
        SfDeviceBuffers {
            packed: None,
            unpacked: None,
            host: Vec::new(),
        }
    }
}

#[cfg(feature = "cuda")]
impl<T: Scalar> SfDeviceBuffers<T> {
    /// A device array of `n` entries, reusing `slot` when it has that length.
    fn sized<'a>(
        slot: &'a mut Option<DeviceArray<T>>,
        cuda: &Arc<Cuda>,
        n: usize,
    ) -> Result<&'a mut DeviceArray<T>> {
        if slot.as_ref().is_none_or(|a| a.len() != n) {
            *slot = Some(DeviceArray::zeros(cuda, n)?);
        }
        Ok(slot.as_mut().expect("set above"))
    }
}

/// A [`Sf::bcast_device_begin`] in progress.
#[cfg(feature = "cuda")]
#[must_use = "the leaves are filled in SfDeviceBcast::end()"]
pub struct SfDeviceBcast<'a, T: Scalar> {
    sf: &'a Sf,
    cuda: Arc<Cuda>,
    exchange: Messages<T>,
    buffers: &'a mut SfDeviceBuffers<T>,
}

#[cfg(feature = "cuda")]
impl<T: Scalar> SfDeviceBcast<'_, T> {
    /// Waits for the messages and fills the leaves in CUDA memory.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `leaves` does not hold one value per leaf.
    /// - `Device` if a copy or kernel fails.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn end(self, leaves: &mut DeviceArray<T>) -> Result<()> {
        let sf = self.sf;
        ensure!(
            leaves.len() == sf.nleaves,
            Incompatible,
            "{} leaf values for {} leaves",
            leaves.len(),
            sf.nleaves
        );
        let _e = log_event!("SFBcastEnd");
        let idx = sf.device_indices(&self.cuda)?;
        let n = match self.exchange {
            Messages::Device(exchange) => {
                exchange.wait()?;
                let unpacked = self.buffers.unpacked.as_ref().expect("sized by the begin");
                if idx.recv_leaves.is_none() {
                    return leaves.copy_from_device(unpacked);
                }
                unpacked.len()
            }
            Messages::Host(exchange) => {
                let host = &mut self.buffers.host;
                host.clear();
                for data in exchange.wait()? {
                    host.extend(data);
                }
                if idx.recv_leaves.is_none() {
                    return if host.is_empty() {
                        Ok(())
                    } else {
                        leaves.copy_from_host(host)
                    };
                }
                let n = host.len();
                SfDeviceBuffers::sized(&mut self.buffers.unpacked, &self.cuda, n)?
                    .copy_from_host(host)?;
                n
            }
        };
        let recv_leaves = idx.recv_leaves.as_ref().expect("checked above");
        let unpacked = self.buffers.unpacked.as_ref().expect("filled above");
        let scatter = vector_kernel_name::<T>("scatter").expect("the begin checked T");
        // SAFETY: scatter_S(in, idx, n, out) reads the n entries of unpacked and writes leaves at
        // the n indices of recv_leaves, which are below nleaves, the length of leaves.
        unsafe {
            launch_vector_kernel(
                &self.cuda,
                &scatter,
                n,
                &[
                    KernelArg::U64(unpacked.ptr()),
                    KernelArg::U64(recv_leaves.ptr()),
                    KernelArg::U64(n as u64),
                    KernelArg::U64(leaves.ptr()),
                ],
            )
        }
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

/// The whole of a vector on every process in CUDA memory, followed by zeros, as multigrid's
/// coarse solve needs it. The values stay on the device: on one process a copy, on several a
/// star forest from the other processes' entries.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct DeviceGather<T: Scalar> {
    layout: Arc<Layout>,
    // The other processes' entries, in order; none on one process.
    sf: Option<Sf>,
    leaves: DeviceArray<T>,
    buffers: SfDeviceBuffers<T>,
    whole: DeviceArray<T>,
}

#[cfg(feature = "cuda")]
impl<T: Scalar> DeviceGather<T> {
    /// Gathers vectors of `layout`, followed by `zeros` zeros. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if the layout's communicator has no CUDA device.
    /// - `Unsupported` if `T` cannot live in CUDA memory.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn new(layout: &Arc<Layout>, zeros: usize) -> Result<Self> {
        let Some(cuda) = layout.comm().device().cuda() else {
            oxpetsc_core::bail!(Incompatible, "a device gather needs a CUDA device");
        };
        let n = layout.global_size();
        let sf = if layout.comm().size() == 1 {
            None
        } else {
            let others: Vec<GlobalIndex> = (0..layout.start()).chain(layout.end()..n).collect();
            Some(Sf::from_global_indices(layout, &others)?)
        };
        Ok(DeviceGather {
            layout: layout.clone(),
            leaves: DeviceArray::zeros(cuda, sf.as_ref().map_or(0, Sf::nleaves))?,
            sf,
            buffers: SfDeviceBuffers::default(),
            whole: DeviceArray::zeros(cuda, n as usize + zeros)?,
        })
    }

    /// The whole of `v`, followed by the zeros. Collective.
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `v` has another layout.
    /// - `Unsupported` if `v` is not in CUDA memory.
    /// - `Comm` if the communication library fails, and `Device` if a copy fails.
    #[track_caller]
    pub fn gather(&mut self, v: &Vector<T>) -> Result<&DeviceArray<T>> {
        ensure!(
            v.layout().same(&self.layout),
            Incompatible,
            "the vector does not have the gather's layout"
        );
        let Some(src) = v.device_ptr() else {
            oxpetsc_core::bail!(Unsupported, "a device gather needs a vector in CUDA memory");
        };
        let (start, end) = (self.layout.start() as usize, self.layout.end() as usize);
        let pending = match &self.sf {
            Some(sf) => Some(sf.bcast_device_begin(v, &mut self.buffers)?),
            None => None,
        };
        // SAFETY: v holds its end - start local entries at src, in CUDA memory of this device.
        unsafe { self.whole.copy_in(start, src, end - start)? };
        if let Some(pending) = pending {
            pending.end(&mut self.leaves)?;
            let n = self.layout.global_size() as usize;
            let size = size_of::<T>() as u64;
            // SAFETY: the leaves hold the start entries before this process's and the n - end
            // after them.
            unsafe {
                self.whole.copy_in(0, self.leaves.ptr(), start)?;
                self.whole
                    .copy_in(end, self.leaves.ptr() + start as u64 * size, n - end)?;
            }
        }
        Ok(&self.whole)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_blocks() -> Result<()> {
        let roots = Layout::from_global(&Comm::serial(), 3)?;
        let sf = Sf::from_global_indices(&roots, &[2, 0, 2])?;
        let mut leaves = vec![0_u64; 6];
        sf.bcast_blocks(&[1, 2, 3, 4, 5, 6], &mut leaves, 2)?;
        assert_eq!(leaves, [5, 6, 1, 2, 5, 6]);
        let mut sums = vec![0_u64; 6];
        sf.reduce_blocks(&[1, 1, 2, 2, 3, 3], &mut sums, 2, |r, v| *r += v)?;
        assert_eq!(sums, [2, 2, 0, 0, 4, 4]);
        Ok(())
    }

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
