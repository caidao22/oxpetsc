//! The program environment: MPI initialization, options, and finalization.

use crate::comm::Comm;
use crate::options::Options;
use crate::{Device, GpuAwareMpi, MatMultKernel, MemSpace, Result, bail, log};
use std::sync::atomic::{AtomicBool, Ordering};

static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Thread support requested from MPI, in increasing order.
///
/// oxpetsc checks every MPI call against the level MPI provided. A call that the level does not
/// allow is an error, not undefined behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ThreadLevel {
    /// Only one thread exists.
    Single,
    /// Only the thread that initialized MPI makes MPI calls. This is the default.
    Funneled,
    /// Any thread makes MPI calls, one at a time. oxpetsc serializes the calls.
    Serialized,
    /// Any thread makes MPI calls at any time.
    Multiple,
}

/// Builds an [`Env`] with settings other than the defaults.
#[derive(Clone, Debug)]
pub struct EnvBuilder {
    thread_level: ThreadLevel,
    args: Option<Vec<String>>,
}

impl EnvBuilder {
    /// Sets the thread level requested from MPI. The default is [`ThreadLevel::Funneled`].
    pub fn thread_level(mut self, level: ThreadLevel) -> Self {
        self.thread_level = level;
        self
    }

    /// Reads options from these arguments instead of the command line. The program name is not
    /// one of them.
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.args = Some(args.into_iter().map(Into::into).collect());
        self
    }

    /// Creates the environment. Only one environment may be created per process.
    ///
    /// Options come from the `OXPETSC_OPTIONS` environment variable and then from the command
    /// line, so the command line overrides the variable.
    ///
    /// # Errors
    ///
    /// - `Unsupported` if an environment was created before.
    /// - `Options` if `-log_view` or `-device` has an invalid value.
    /// - `Unsupported` for `-device cuda` without the `cuda` feature.
    /// - `Device` if CUDA cannot be loaded or a node has no GPU.
    /// - `Comm` if the communication library fails, for example in MPI initialization.
    pub fn init(self) -> Result<Env> {
        if INITIALIZED.swap(true, Ordering::SeqCst) {
            bail!(
                Unsupported,
                "Env::init() may be called only once per process"
            );
        }
        let options = Options::new();
        if let Ok(env_options) = std::env::var("OXPETSC_OPTIONS") {
            options.parse_str(&env_options);
        }
        match self.args {
            Some(args) => options.parse_args(args),
            None => options.parse_args(std::env::args().skip(1)),
        }
        let (world, self_comm, provided) = init_comms(self.thread_level)?;
        let program = read_program(&options, world.rank() == 0)?;
        // Logging starts first, so the device setup counts in the total time.
        if program.log_view {
            log::enable();
            log::set_gpu_timing(program.gpu_time);
        }
        let (space, mat_mult, aware) = (program.space, program.mat_mult, program.aware);
        let cuda = space == MemSpace::Cuda;
        let reported = cuda && aware != GpuAwareMpi::Off && world.gpu_aware()?;
        crate::ensure!(
            aware != GpuAwareMpi::On || !cuda || reported,
            Unsupported,
            "-gpu_aware_mpi on: the MPI library reports no CUDA support"
        );
        let device = Device::on(&world, space)?
            .with_mat_mult(mat_mult)
            .with_gpu_aware_mpi(reported);
        warn_without_mps(&world, &device)?;
        let (world, self_comm) = (
            world.with_device(device.clone()),
            self_comm.with_device(device),
        );
        Ok(Env {
            world,
            self_comm,
            options,
            provided,
            finalized: false,
        })
    }
}

/// The options the environment itself reads.
struct Program {
    log_view: bool,
    gpu_time: bool,
    space: MemSpace,
    mat_mult: MatMultKernel,
    aware: GpuAwareMpi,
}

/// Reads the program options. `-help` prints the declarations that follow it when `root`.
fn read_program(options: &Options, root: bool) -> Result<Program> {
    options.section("Program");
    let help = options.read("help", false, "print the options as objects read them")?;
    options.set_print_help(help && root);
    let log_view = options.read(
        "log_view",
        false,
        "print a summary of the time spent in each event",
    )?;
    let gpu_time = log_view
        && options.read(
            "log_view_gpu_time",
            false,
            "time each GPU kernel in the -log_view summary; waits for every kernel",
        )?;
    Ok(Program {
        log_view,
        gpu_time,
        space: options.read(
            "device",
            MemSpace::Host,
            "memory space of vectors and matrices",
        )?,
        mat_mult: options.read(
            "device_mat_mult",
            MatMultKernel::Library,
            "kernel of matrix products on the device: library or cpu_order",
        )?,
        aware: options.read(
            "gpu_aware_mpi",
            GpuAwareMpi::Auto,
            "pass device buffers to MPI: auto (when MPI reports CUDA support), on, or off",
        )?,
    })
}

/// Reads `-options_left`, which finalization uses.
fn read_options_left(options: &Options) -> Result<bool> {
    options.section("Program");
    options.read(
        "options_left",
        true,
        "warn about options that were set but never read",
    )
}

/// Warns on rank 0 when processes share a GPU on a node without MPS, so their kernels take turns.
#[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
fn warn_without_mps(world: &Comm, device: &Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    if device.space() == MemSpace::Cuda {
        let alone = device.gpu_ranks() > 1 && !crate::cuda::Cuda::mps_running();
        if world.all_reduce(alone, crate::ReduceOp::Or)? && world.rank() == 0 {
            eprintln!(
                "oxpetsc warning: processes share a GPU without MPS, so their kernels take turns; \
             start it with nvidia-cuda-mps-control -d"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "mpi")]
fn init_comms(level: ThreadLevel) -> Result<(Comm, Comm, ThreadLevel)> {
    crate::comm::mpi_init(level)
}

#[cfg(not(feature = "mpi"))]
fn init_comms(_level: ThreadLevel) -> Result<(Comm, Comm, ThreadLevel)> {
    Ok((Comm::serial(), Comm::serial(), ThreadLevel::Multiple))
}

/// The program environment. Create it once, at the start of `main`.
///
/// `-help` prints each option on rank 0 as objects read it. Finalizing the environment prints the
/// `-log_view` summary and warns about options that were never read, with the closest declared
/// option as a suggestion, unless `-options_left false` is given. Dropping it finalizes it too, but
/// [`Env::finalize`] reports errors instead of printing them. MPI is finalized when the last
/// communicator, including clones of [`Env::world`], is dropped.
///
/// ```no_run
/// use oxpetsc_core::{Env, ReduceOp, Result};
///
/// fn main() -> Result<()> {
///     let env = Env::init()?;
///     let n = env.world().all_reduce(1_u64, ReduceOp::Sum)?;
///     if env.world().rank() == 0 {
///         println!("{n} processes");
///     }
///     env.finalize()
/// }
/// ```
pub struct Env {
    world: Comm,
    self_comm: Comm,
    options: Options,
    provided: ThreadLevel,
    finalized: bool,
}

impl Env {
    /// Creates the environment with default settings. See [`EnvBuilder::init`].
    ///
    /// # Errors
    ///
    /// As [`EnvBuilder::init`].
    pub fn init() -> Result<Env> {
        Env::builder().init()
    }

    /// Returns a builder for settings other than the defaults.
    pub fn builder() -> EnvBuilder {
        EnvBuilder {
            thread_level: ThreadLevel::Funneled,
            args: None,
        }
    }

    /// All processes of the program, with the device chosen by `-device`. With MPI this is a
    /// duplicate of `MPI_COMM_WORLD`, so its messages cannot mix with the application's own MPI
    /// messages.
    pub fn world(&self) -> &Comm {
        &self.world
    }

    /// This process alone, with the device of [`Env::world`].
    pub fn self_comm(&self) -> &Comm {
        &self.self_comm
    }

    /// The options database.
    pub fn options(&self) -> &Options {
        &self.options
    }

    /// The thread level MPI provided, which may differ from the level requested.
    pub fn thread_level(&self) -> ThreadLevel {
        self.provided
    }

    /// Finalizes the environment. Collective over [`Env::world`].
    ///
    /// # Errors
    ///
    /// - `Incompatible` if `-log_view` is set and the processes registered different events.
    /// - `Comm` if the communication library fails.
    pub fn finalize(mut self) -> Result<()> {
        self.finalize_once()
    }

    fn finalize_once(&mut self) -> Result<()> {
        if self.finalized {
            return Ok(());
        }
        self.finalized = true;
        let root = self.world.rank() == 0;
        if log::is_enabled() {
            let summary = log::summary(&self.world)?;
            if root {
                print!("{summary}");
            }
        }
        let warn = read_options_left(&self.options)?;
        if warn && root {
            let unused = self.options.unused();
            for (key, shown) in self.options.unused_keys().iter().zip(&unused) {
                match self.options.suggestion(key) {
                    Some(s) => eprintln!(
                        "oxpetsc warning: option {shown} was set but never used; did you mean {s}?"
                    ),
                    None => eprintln!("oxpetsc warning: option {shown} was set but never used"),
                }
            }
        }
        Ok(())
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        if let Err(e) = self.finalize_once() {
            eprintln!("oxpetsc: finalizing the environment failed: {e:#}");
        }
    }
}

impl std::fmt::Debug for Env {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Env")
            .field("world", &self.world)
            .field("thread_level", &self.provided)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keeps `options.md` in step with the options the environment reads. Run with
    /// `OXPETSC_BLESS=1` to rewrite it.
    #[test]
    fn options_table_is_current() {
        let options = Options::new();
        options.parse_str("-log_view");
        read_program(&options, false).unwrap();
        read_options_left(&options).unwrap();
        let table = options.table(&["Program"]);
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/options.md");
        if std::env::var_os("OXPETSC_BLESS").is_some() {
            std::fs::write(path, &table).unwrap();
        }
        let current = std::fs::read_to_string(path).unwrap_or_default();
        assert!(
            current == table,
            "options.md is out of date; run with OXPETSC_BLESS=1"
        );
    }
}
