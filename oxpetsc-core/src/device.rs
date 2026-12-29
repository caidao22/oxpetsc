//! Devices: where the vectors and matrices of a communicator live and their kernels run.

use crate::Result;
#[cfg(feature = "cuda")]
use std::sync::Arc;

/// Where the entries of vectors and matrices live. Data has a single home: kernels run in its
/// memory space, and host code reaches other spaces only through explicit copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum MemSpace {
    /// Host memory.
    #[default]
    Host,
    /// Host memory treated as a separate device memory, for testing on machines without a GPU:
    /// library kernels run on it, but host access needs the explicit copies a GPU would.
    Separate,
    /// The memory of a CUDA device. Needs the `cuda` feature.
    Cuda,
}

crate::option_choices!(MemSpace {
    "host" => MemSpace::Host,
    "separate" => MemSpace::Separate,
    "cuda" => MemSpace::Cuda,
});

/// The kernel of matrix products on a device (`-device_mat_mult`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum MatMultKernel {
    /// The vendor's library, cuSPARSE for CUDA: fast and repeatable, but rounded differently
    /// from the CPU. Blocks under 2^20 entries use the row kernel of `CpuOrder`, which takes
    /// one launch.
    #[default]
    Library,
    /// One thread per row, summing in column order as the CPU does, so products give the CPU's
    /// bits. Slower; for checking device results against host runs.
    CpuOrder,
}

crate::option_choices!(MatMultKernel {
    "library" => MatMultKernel::Library,
    "cpu_order" => MatMultKernel::CpuOrder,
});

/// Whether messages between device buffers go straight through MPI (`-gpu_aware_mpi`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GpuAwareMpi {
    /// Pass device buffers when the MPI library reports that it reads and writes CUDA memory
    /// ([`Comm::gpu_aware`](crate::Comm::gpu_aware)). Otherwise, copy them through host memory.
    #[default]
    Auto,
    /// Always pass device buffers. Device setup fails if the MPI library reports no CUDA support.
    On,
    /// Never pass device buffers. Copy them through host memory.
    Off,
}

crate::option_choices!(GpuAwareMpi {
    "auto" => GpuAwareMpi::Auto,
    "on" => GpuAwareMpi::On,
    "off" => GpuAwareMpi::Off,
});

/// The device of a [`Comm`](crate::Comm): every vector and matrix created on the communicator
/// lives in its memory space. [`Env`](crate::Env) chooses it with `-device`, and
/// [`Comm::with_device`](crate::Comm::with_device) gives a communicator another one.
#[derive(Clone)]
pub struct Device {
    space: MemSpace,
    #[cfg(feature = "cuda")]
    cuda: Option<Arc<crate::cuda::Cuda>>,
    // Processes that use the same GPU, counted when the device was chosen.
    gpu_ranks: usize,
    mat_mult: MatMultKernel,
    gpu_aware_mpi: bool,
}

impl Default for Device {
    fn default() -> Device {
        Device {
            space: MemSpace::Host,
            #[cfg(feature = "cuda")]
            cuda: None,
            gpu_ranks: 1,
            mat_mult: MatMultKernel::default(),
            gpu_aware_mpi: false,
        }
    }
}

impl Device {
    /// The host, where kernels run on the CPU.
    pub fn host() -> Device {
        Device::default()
    }

    /// A device for `space`. For CUDA it is device 0; [`Device::new_cuda`] chooses another.
    ///
    /// # Errors
    ///
    /// - `Unsupported` for CUDA without the `cuda` feature.
    /// - `Device` if CUDA cannot be loaded or has no device.
    #[track_caller]
    pub fn new(space: MemSpace) -> Result<Device> {
        match space {
            MemSpace::Cuda => Device::new_cuda(0),
            space => Ok(Device {
                space,
                ..Device::default()
            }),
        }
    }

    /// CUDA device `ordinal`, assumed not to be shared with other processes.
    ///
    /// # Errors
    ///
    /// - `Unsupported` without the `cuda` feature.
    /// - `Device` if CUDA cannot be loaded or the device does not exist.
    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn new_cuda(ordinal: usize) -> Result<Device> {
        #[cfg(feature = "cuda")]
        return Ok(Device {
            space: MemSpace::Cuda,
            cuda: Some(crate::cuda::Cuda::new(ordinal)?),
            ..Device::default()
        });
        #[cfg(not(feature = "cuda"))]
        crate::bail!(Unsupported, "oxpetsc was built without the cuda feature")
    }

    /// A device in `space` for each process of `comm`. Collective. For CUDA, the processes of
    /// each host take its GPUs round-robin by their rank on the host, and each learns how many
    /// processes of `comm` share its GPU.
    ///
    /// # Errors
    ///
    /// - `Unsupported` for CUDA without the `cuda` feature.
    /// - `Device` if CUDA cannot be loaded or a node has no GPU.
    /// - `Remote` if that happens on another process.
    /// - `Comm` if the communication library fails.
    #[track_caller]
    pub fn on(comm: &crate::Comm, space: MemSpace) -> Result<Device> {
        if space != MemSpace::Cuda {
            return Device::new(space);
        }
        let node = comm.split_node()?;
        let device = comm.all_ok(Device::cuda_for_node_rank(node.rank()))?;
        // UUIDs name physical GPUs across hosts, so counting over `comm` needs no host grouping.
        let uuid = device.gpu_uuid()?;
        let half = |b: &[u8]| u64::from_be_bytes(b.try_into().unwrap_or_default());
        let (hi, lo) = (half(&uuid[..8]), half(&uuid[8..]));
        let (his, los) = (comm.all_gather(hi)?, comm.all_gather(lo)?);
        let gpu_ranks = his
            .iter()
            .zip(&los)
            .filter(|&(&h, &l)| (h, l) == (hi, lo))
            .count();
        Ok(Device {
            gpu_ranks,
            ..device
        })
    }

    #[track_caller]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn cuda_for_node_rank(rank: usize) -> Result<Device> {
        #[cfg(feature = "cuda")]
        {
            let count = crate::cuda::Cuda::device_count()?;
            crate::ensure!(count > 0, Device, "no CUDA device is available");
            Device::new_cuda(rank % count)
        }
        #[cfg(not(feature = "cuda"))]
        Device::new_cuda(0)
    }

    /// The UUID of the GPU, or zeros for a device without one.
    fn gpu_uuid(&self) -> Result<[u8; 16]> {
        #[cfg(feature = "cuda")]
        if let Some(c) = &self.cuda {
            return c.uuid();
        }
        Ok([0; 16])
    }

    /// The number of processes that use the same GPU, counted by [`Device::on`]:
    /// 1 for a GPU of its own, and for every device not made by [`Device::on`].
    pub fn gpu_ranks(&self) -> usize {
        self.gpu_ranks
    }

    /// The memory space of the device's data.
    pub fn space(&self) -> MemSpace {
        self.space
    }

    /// The kernel of matrix products.
    pub fn mat_mult(&self) -> MatMultKernel {
        self.mat_mult
    }

    /// The device with another kernel for matrix products. Devices that differ only in it
    /// compare equal, so their vectors and matrices mix.
    pub fn with_mat_mult(self, mat_mult: MatMultKernel) -> Device {
        Device { mat_mult, ..self }
    }

    /// Whether the star forest passes device buffers to MPI instead of copying them through
    /// host memory.
    pub fn gpu_aware_mpi(&self) -> bool {
        self.gpu_aware_mpi
    }

    /// Returns this device with GPU-aware MPI enabled or disabled. If it is enabled, the MPI
    /// library must read and write the device's memory
    /// ([`Comm::gpu_aware`](crate::Comm::gpu_aware)). Devices that differ only in this setting
    /// compare equal.
    pub fn with_gpu_aware_mpi(self, gpu_aware_mpi: bool) -> Device {
        Device {
            gpu_aware_mpi,
            ..self
        }
    }

    /// The CUDA device, for a device in CUDA memory.
    #[cfg(feature = "cuda")]
    pub fn cuda(&self) -> Option<&Arc<crate::cuda::Cuda>> {
        self.cuda.as_ref()
    }
}

impl PartialEq for Device {
    fn eq(&self, other: &Device) -> bool {
        #[cfg(feature = "cuda")]
        let same_cuda = match (&self.cuda, &other.cuda) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        #[cfg(not(feature = "cuda"))]
        let same_cuda = true;
        self.space == other.space && same_cuda
    }
}

impl Eq for Device {}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("Device");
        d.field("space", &self.space);
        #[cfg(feature = "cuda")]
        if let Some(c) = &self.cuda {
            d.field("ordinal", &c.ordinal());
            d.field("gpu_ranks", &self.gpu_ranks);
        }
        d.finish()
    }
}

/// Tells (in debug builds only) that `what` runs on the host although the program uses a
/// device: once per `what`, from rank 0 of `comm`. Release builds say nothing; the copies
/// show in `-log_view`. The build never changes what the program computes (design section 15).
pub fn note_host_fallback(comm: &crate::Comm, what: &str) {
    #[cfg(debug_assertions)]
    {
        static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
        if comm.rank() == 0 {
            let mut seen = SEEN
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !seen.iter().any(|w| w == what) {
                eprintln!("oxpetsc: {what}; it runs on the host");
                seen.push(what.to_owned());
            }
        }
    }
    #[cfg(not(debug_assertions))]
    let _ = (comm, what);
}
