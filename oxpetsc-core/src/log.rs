//! Performance logging, like PETSc's `-log_view`.
//!
//! Register an [`Event`] once and time code with [`Event::begin`]. When logging is off, an event
//! costs one atomic load. [`Env`](crate::Env) turns logging on with `-log_view` and prints the
//! [`summary`] when it finalizes.
//!
//! Logging is per process. Events of the same name from several threads add up, and nested
//! begins of the same event count once, from the outermost begin.
//!
//! Copies between host and device memory are counted per event. With `-log_view_gpu_time`, GPU
//! kernels are timed one by one, as in PETSc; this waits for each kernel, which slows the run.

use crate::comm::{Comm, ReduceOp};
use crate::{Result, ensure};
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

static ENABLED: AtomicBool = AtomicBool::new(false);
static GPU_TIMING: AtomicBool = AtomicBool::new(false);
static FLOPS: AtomicU64 = AtomicU64::new(0);
static GPU_SECONDS: AtomicU64 = AtomicU64::new(0);
// Copies to the device and to the host: counts and bytes.
static COPIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static STATE: Mutex<State> = Mutex::new(State {
    events: Vec::new(),
    since: None,
});

struct State {
    events: Vec<EventData>,
    since: Option<Instant>,
}

/// Running totals that events record the change of.
#[derive(Clone, Copy, Default)]
struct Totals {
    flops: f64,
    gpu_seconds: f64,
    copies: [u64; 4],
}

impl Totals {
    fn now() -> Totals {
        Totals {
            flops: f64::from_bits(FLOPS.load(Ordering::Relaxed)),
            gpu_seconds: f64::from_bits(GPU_SECONDS.load(Ordering::Relaxed)),
            copies: std::array::from_fn(|i| COPIES[i].load(Ordering::Relaxed)),
        }
    }

    fn add_since(&mut self, start: &Totals) {
        let now = Totals::now();
        self.flops += now.flops - start.flops;
        self.gpu_seconds += now.gpu_seconds - start.gpu_seconds;
        for i in 0..4 {
            self.copies[i] += now.copies[i] - start.copies[i];
        }
    }
}

struct EventData {
    name: &'static str,
    count: u64,
    time: Duration,
    totals: Totals,
    depth: u32,
    start: Option<(Instant, Totals)>,
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Turns logging on. The summary's total time starts at the first call.
pub fn enable() {
    state().since.get_or_insert_with(Instant::now);
    ENABLED.store(true, Ordering::Relaxed);
}

/// Turns logging off. Recorded data is kept.
pub fn disable() {
    ENABLED.store(false, Ordering::Relaxed);
}

/// Returns whether logging is on.
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

fn add_f64(total: &AtomicU64, x: f64) {
    let mut bits = total.load(Ordering::Relaxed);
    while let Err(now) = total.compare_exchange_weak(
        bits,
        (f64::from_bits(bits) + x).to_bits(),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        bits = now;
    }
}

/// Adds floating-point operations to the running total. Events record the flops added while they run.
pub fn add_flops(n: f64) {
    if is_enabled() {
        add_f64(&FLOPS, n);
    }
}

/// Turns timing of GPU kernels on or off (`-log_view_gpu_time`).
pub fn set_gpu_timing(on: bool) {
    GPU_TIMING.store(on, Ordering::Relaxed);
}

/// Whether logging is on and GPU kernels should be timed with [`add_gpu_time`].
pub fn gpu_timing() -> bool {
    is_enabled() && GPU_TIMING.load(Ordering::Relaxed)
}

/// Adds the time of a GPU kernel. Events record the GPU time added while they run.
pub fn add_gpu_time(seconds: f64) {
    if is_enabled() {
        add_f64(&GPU_SECONDS, seconds);
    }
}

/// Counts a copy of `bytes` bytes from host to device memory.
pub fn add_copy_to_device(bytes: usize) {
    if is_enabled() {
        COPIES[0].fetch_add(1, Ordering::Relaxed);
        COPIES[1].fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

/// Counts a copy of `bytes` bytes from device to host memory.
pub fn add_copy_to_host(bytes: usize) {
    if is_enabled() {
        COPIES[2].fetch_add(1, Ordering::Relaxed);
        COPIES[3].fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

/// A named section of code whose time and flops are logged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event(usize);

impl Event {
    /// Registers an event, or returns the registered event with this name.
    pub fn register(name: &'static str) -> Event {
        let mut s = state();
        if let Some(i) = s.events.iter().position(|e| e.name == name) {
            return Event(i);
        }
        s.events.push(EventData {
            name,
            count: 0,
            time: Duration::ZERO,
            totals: Totals::default(),
            depth: 0,
            start: None,
        });
        Event(s.events.len() - 1)
    }

    /// Starts timing. Timing stops when the guard drops.
    pub fn begin(self) -> EventGuard {
        if !is_enabled() {
            return EventGuard(None);
        }
        let mut s = state();
        let e = &mut s.events[self.0];
        if e.depth == 0 {
            e.start = Some((Instant::now(), Totals::now()));
        }
        e.depth += 1;
        EventGuard(Some(self.0))
    }
}

/// Starts timing an event registered once, on first use, under the given name.
///
/// ```
/// let _timing = oxpetsc_core::log_event!("VecDot");
/// ```
#[macro_export]
macro_rules! log_event {
    ($name:literal) => {{
        static EVENT: ::std::sync::OnceLock<$crate::log::Event> = ::std::sync::OnceLock::new();
        EVENT
            .get_or_init(|| $crate::log::Event::register($name))
            .begin()
    }};
}

/// Stops timing its event when dropped.
#[must_use = "the event stops timing when the guard drops"]
pub struct EventGuard(Option<usize>);

impl Drop for EventGuard {
    fn drop(&mut self) {
        let Some(i) = self.0 else { return };
        let mut s = state();
        let e = &mut s.events[i];
        e.depth -= 1;
        if e.depth > 0 {
            return;
        }
        if let Some((t0, start)) = e.start.take() {
            e.time += t0.elapsed();
            e.totals.add_since(&start);
            e.count += 1;
        }
    }
}

/// Formats the logged events, reduced over the processes of `comm`. Collective.
///
/// All processes must have registered the same events. Times are the maximum over processes, the
/// ratio is maximum over minimum, and flops are summed over processes. If any process used a
/// device, columns follow for GPU time (maximum), GPU flop rate, and the copies each way: the
/// maximum count and the megabytes summed over processes. GPU time is `n/a` without
/// `-log_view_gpu_time`.
///
/// # Errors
///
/// - `Incompatible` if the processes registered different events.
/// - `Comm` if the communication library fails.
pub fn summary(comm: &Comm) -> Result<String> {
    let (mut events, total) = {
        let s = state();
        let events: Vec<(&'static str, u64, f64, Totals)> = s
            .events
            .iter()
            .map(|e| (e.name, e.count, e.time.as_secs_f64(), e.totals))
            .collect();
        (events, s.since.map_or(0.0, |t| t.elapsed().as_secs_f64()))
    };
    events.sort_by(|a, b| a.0.cmp(b.0));
    let signature = events
        .iter()
        .flat_map(|e| e.0.bytes().chain([0]))
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
    let lowest = comm.all_reduce(signature, ReduceOp::Min)?;
    let highest = comm.all_reduce(signature, ReduceOp::Max)?;
    ensure!(
        lowest == highest,
        Incompatible,
        "processes registered different log events"
    );

    let k = events.len();
    let reduce = |x: Vec<f64>, op| -> Result<Vec<f64>> {
        let mut out = vec![0.0; k];
        comm.all_reduce_into(&x, &mut out, op)?;
        Ok(out)
    };
    let times: Vec<f64> = events.iter().map(|e| e.2).collect();
    let tmax = reduce(times.clone(), ReduceOp::Max)?;
    let tmin = reduce(times, ReduceOp::Min)?;
    let fsum = reduce(events.iter().map(|e| e.3.flops).collect(), ReduceOp::Sum)?;
    let gmax = reduce(
        events.iter().map(|e| e.3.gpu_seconds).collect(),
        ReduceOp::Max,
    )?;
    let counts: Vec<u64> = events.iter().map(|e| e.1).collect();
    let mut cmax = vec![0; k];
    comm.all_reduce_into(&counts, &mut cmax, ReduceOp::Max)?;
    let copy = |i: usize, op| reduce(events.iter().map(|e| e.3.copies[i] as f64).collect(), op);
    let (to_dev_n, to_dev_b) = (copy(0, ReduceOp::Max)?, copy(1, ReduceOp::Sum)?);
    let (to_host_n, to_host_b) = (copy(2, ReduceOp::Max)?, copy(3, ReduceOp::Sum)?);
    let device = comm.device().space() == crate::MemSpace::Cuda
        || gmax
            .iter()
            .chain(&to_dev_n)
            .chain(&to_host_n)
            .any(|&x| x > 0.0);
    let total = comm.all_reduce(total, ReduceOp::Max)?;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "oxpetsc performance summary: {} processes, {total:.4e} s",
        comm.size()
    );
    let _ = write!(
        out,
        "{:<28} {:>9} {:>12} {:>7} {:>12} {:>10}",
        "Event", "Count", "Time (s)", "Ratio", "Flops", "Mflop/s"
    );
    if device {
        let _ = write!(
            out,
            " {:>12} {:>10} {:>8} {:>10} {:>8} {:>10}",
            "GPU (s)", "GPU Mf/s", "CtoG", "CtoG MB", "GtoC", "GtoC MB"
        );
    }
    out.push('\n');
    let rate = |f: f64, t: f64| if t > 0.0 { f / t / 1e6 } else { 0.0 };
    for i in 0..k {
        let ratio = if tmin[i] > 0.0 {
            tmax[i] / tmin[i]
        } else {
            1.0
        };
        let _ = write!(
            out,
            "{:<28} {:>9} {:>12.4e} {:>7.2} {:>12.4e} {:>10.1}",
            events[i].0,
            cmax[i],
            tmax[i],
            ratio,
            fsum[i],
            rate(fsum[i], tmax[i])
        );
        if device {
            let (gpu, gpu_rate) = if GPU_TIMING.load(Ordering::Relaxed) {
                (
                    format!("{:.4e}", gmax[i]),
                    format!("{:.1}", rate(fsum[i], gmax[i])),
                )
            } else {
                ("n/a".to_owned(), "n/a".to_owned())
            };
            let _ = write!(
                out,
                " {gpu:>12} {gpu_rate:>10} {:>8} {:>10.3} {:>8} {:>10.3}",
                to_dev_n[i],
                to_dev_b[i] / 1e6,
                to_host_n[i],
                to_host_b[i] / 1e6
            );
        }
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Logging state is global, so a single test covers it.
    #[test]
    fn events() -> Result<()> {
        let outer = Event::register("TestOuter");
        assert_eq!(Event::register("TestOuter"), outer);
        disable();
        drop(outer.begin());
        enable();
        {
            let _g = outer.begin();
            let _nested = outer.begin();
            add_flops(2e6);
        }
        let s = summary(&Comm::serial())?;
        let line = s
            .lines()
            .find(|l| l.starts_with("TestOuter"))
            .expect("event in summary");
        let fields: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(fields[1], "1", "{s}");
        assert_eq!(fields[4], "2.0000e6", "{s}");
        // Copies add the device columns; GPU time is n/a without timing.
        {
            let _g = outer.begin();
            add_copy_to_device(3_000_000);
            add_copy_to_host(1_000_000);
        }
        let s = summary(&Comm::serial())?;
        let line = s
            .lines()
            .find(|l| l.starts_with("TestOuter"))
            .expect("event");
        let fields: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(
            fields[6..],
            ["n/a", "n/a", "1", "3.000", "1", "1.000"],
            "{s}"
        );
        disable();
        Ok(())
    }
}
