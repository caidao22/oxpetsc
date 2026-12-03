//! Performance logging, like PETSc's `-log_view`.
//!
//! Register an [`Event`] once and time code with [`Event::begin`]. When logging is off, an event
//! costs one atomic load. [`Env`](crate::Env) turns logging on with `-log_view` and prints the
//! [`summary`] when it finalizes.
//!
//! Logging is per process. Events of the same name from several threads add up, and nested
//! begins of the same event count once, from the outermost begin.

use crate::comm::{Comm, ReduceOp};
use crate::{Result, ensure};
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

static ENABLED: AtomicBool = AtomicBool::new(false);
static FLOPS: AtomicU64 = AtomicU64::new(0);
static STATE: Mutex<State> = Mutex::new(State {
    events: Vec::new(),
    since: None,
});

struct State {
    events: Vec<EventData>,
    since: Option<Instant>,
}

struct EventData {
    name: &'static str,
    count: u64,
    time: Duration,
    flops: f64,
    depth: u32,
    start: Option<(Instant, f64)>,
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

/// Adds floating-point operations to the running total. Events record the flops added while they run.
pub fn add_flops(n: f64) {
    if is_enabled() {
        // The closure always returns Some, so the update cannot fail.
        let _ = FLOPS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |bits| {
            Some((f64::from_bits(bits) + n).to_bits())
        });
    }
}

fn total_flops() -> f64 {
    f64::from_bits(FLOPS.load(Ordering::Relaxed))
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
            flops: 0.0,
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
            e.start = Some((Instant::now(), total_flops()));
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
        if let Some((t0, f0)) = e.start.take() {
            e.time += t0.elapsed();
            e.flops += total_flops() - f0;
            e.count += 1;
        }
    }
}

/// Formats the logged events, reduced over the processes of `comm`. Collective.
///
/// All processes must have registered the same events. Times are the maximum over processes, the
/// ratio is maximum over minimum, and flops are summed over processes.
///
/// # Errors
///
/// - `Incompatible` if the processes registered different events.
/// - `Comm` if the communication library fails.
pub fn summary(comm: &Comm) -> Result<String> {
    let (mut events, total) = {
        let s = state();
        let events: Vec<(&'static str, u64, f64, f64)> = s
            .events
            .iter()
            .map(|e| (e.name, e.count, e.time.as_secs_f64(), e.flops))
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
    let times: Vec<f64> = events.iter().map(|e| e.2).collect();
    let flops: Vec<f64> = events.iter().map(|e| e.3).collect();
    let counts: Vec<u64> = events.iter().map(|e| e.1).collect();
    let (mut tmax, mut tmin, mut fsum, mut cmax) =
        (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0; k]);
    comm.all_reduce_into(&times, &mut tmax, ReduceOp::Max)?;
    comm.all_reduce_into(&times, &mut tmin, ReduceOp::Min)?;
    comm.all_reduce_into(&flops, &mut fsum, ReduceOp::Sum)?;
    comm.all_reduce_into(&counts, &mut cmax, ReduceOp::Max)?;
    let total = comm.all_reduce(total, ReduceOp::Max)?;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "oxpetsc performance summary: {} processes, {total:.4e} s",
        comm.size()
    );
    let _ = writeln!(
        out,
        "{:<28} {:>9} {:>12} {:>7} {:>12} {:>10}",
        "Event", "Count", "Time (s)", "Ratio", "Flops", "Mflop/s"
    );
    for i in 0..k {
        let ratio = if tmin[i] > 0.0 {
            tmax[i] / tmin[i]
        } else {
            1.0
        };
        let rate = if tmax[i] > 0.0 {
            fsum[i] / tmax[i] / 1e6
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "{:<28} {:>9} {:>12.4e} {:>7.2} {:>12.4e} {:>10.1}",
            events[i].0, cmax[i], tmax[i], ratio, fsum[i], rate
        );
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
        disable();
        Ok(())
    }
}
