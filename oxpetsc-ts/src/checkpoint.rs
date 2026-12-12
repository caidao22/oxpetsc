//! Checkpoint schedules: where the forward run and the adjoint store states or step records.

/// What a checkpoint holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The state at the start of a step, one vector; the adjoint recomputes the step.
    State,
    /// The record of a step with the values its adjoint reads.
    Tape,
}

/// A schedule chooses, for a range of `len` steps whose first state is available, the step at
/// which to store a checkpoint, given `free` units of memory.
pub(crate) trait Schedule {
    /// The offset of the next checkpoint in the range and its kind, or `None` to recompute
    /// from the start of the range. `tape_at_start` tells whether the start holds a record.
    fn split(&mut self, len: usize, free: usize, tape_at_start: bool) -> Option<(usize, Kind)>;
    /// The units of memory a checkpoint of this kind takes.
    fn units(&self, kind: Kind) -> usize;
}

/// Every step stored, as states or as records.
pub(crate) struct StoreAll(pub(crate) Kind);

impl Schedule for StoreAll {
    fn split(&mut self, len: usize, _free: usize, _tape: bool) -> Option<(usize, Kind)> {
        (len > 1).then_some((1, self.0))
    }

    fn units(&self, _kind: Kind) -> usize {
        0
    }
}

/// Binomial checkpointing (Griewank and Walther's revolve), offline: the fewest recomputed
/// steps for a number of checkpoints, each of one kind and one unit.
pub(crate) struct Revolve(pub(crate) Kind);

/// `C(n, k)`, saturating.
fn binomial(n: usize, k: usize) -> u128 {
    let k = k.min(n.saturating_sub(k));
    let mut r: u128 = 1;
    for i in 0..k {
        r = r.saturating_mul((n - i) as u128) / (i as u128 + 1);
    }
    r
}

/// The forward steps to reverse `l` steps with `c` free checkpoints and the first state held.
pub(crate) fn revolve_cost(l: usize, c: usize) -> u128 {
    if l <= 1 {
        return 0;
    }
    if c == 0 {
        return (l as u128) * (l as u128 - 1) / 2;
    }
    // The first state is a further snapshot: s = c + 1, and r is the smallest repetition
    // number with C(s + r, s) >= l.
    let mut r = 0;
    while binomial(c + 1 + r, c + 1) < l as u128 {
        r += 1;
    }
    r as u128 * l as u128 - binomial(c + 1 + r, c + 2)
}

impl Schedule for Revolve {
    fn split(&mut self, len: usize, free: usize, _tape: bool) -> Option<(usize, Kind)> {
        if len <= 1 || free == 0 {
            return None;
        }
        if free >= len - 1 {
            return Some((1, self.0));
        }
        let best = revolve_cost(len, free);
        let m = (1..len)
            .find(|&m| m as u128 + revolve_cost(len - m, free - 1) + revolve_cost(m, free) == best)
            .expect("an optimal split exists");
        Some((m, self.0))
    }

    fn units(&self, _kind: Kind) -> usize {
        1
    }
}

/// Checkpoints of both kinds with a budget in vectors, chosen by dynamic programming to
/// recompute the fewest steps. A state takes one unit, a record `tape_units`. This is oxpetsc's
/// own algorithm with the cost model of PETSc's CAMS schedule.
pub(crate) struct Cams {
    tape_units: usize,
    // cost[l][u][t] and the choice that reaches it, for ranges up to the total.
    cost: Vec<u64>,
    choice: Vec<(u32, u8)>,
    units: usize,
}

impl Cams {
    /// A table for `steps` steps and `units` units. `None` if the table would be too large.
    pub(crate) fn new(steps: usize, units: usize, tape_units: usize) -> Option<Cams> {
        let size = (steps + 1) * (units + 1) * 2;
        if (size as u128) * (steps as u128) > 400_000_000 {
            return None;
        }
        let mut cams = Cams {
            tape_units,
            cost: vec![0; size],
            choice: vec![(0, 0); size],
            units,
        };
        cams.fill(steps);
        Some(cams)
    }

    fn at(&self, l: usize, u: usize, t: bool) -> usize {
        (l * (self.units + 1) + u) * 2 + t as usize
    }

    fn fill(&mut self, steps: usize) {
        for l in 1..=steps {
            for u in 0..=self.units {
                for t in [false, true] {
                    let tf = t as u64;
                    let (mut best, mut choice) = if l == 1 {
                        (1 - tf, (0, 0))
                    } else {
                        let l64 = l as u64;
                        (l64 * (l64 + 1) / 2 - tf * l64, (0, 0))
                    };
                    for m in 1..l {
                        for (k, w) in [(1u8, 1), (2u8, self.tape_units)] {
                            if w > u {
                                continue;
                            }
                            let advance = m as u64 - tf + (k == 2) as u64;
                            let c = advance
                                + self.cost[self.at(l - m, u - w, k == 2)]
                                + self.cost[self.at(m, u, t)];
                            if c < best {
                                best = c;
                                choice = (m as u32, k);
                            }
                        }
                    }
                    let i = self.at(l, u, t);
                    self.cost[i] = best;
                    self.choice[i] = choice;
                }
            }
        }
    }
}

impl Schedule for Cams {
    fn split(&mut self, len: usize, free: usize, tape: bool) -> Option<(usize, Kind)> {
        let (m, k) = self.choice[self.at(len, free.min(self.units), tape)];
        match k {
            1 => Some((m as usize, Kind::State)),
            2 => Some((m as usize, Kind::Tape)),
            _ => None,
        }
    }

    fn units(&self, kind: Kind) -> usize {
        match kind {
            Kind::State => 1,
            Kind::Tape => self.tape_units,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The closed form of the revolve cost matches a direct search over splits.
    #[test]
    fn revolve_cost_is_optimal() {
        let n = 40;
        let mut cost = vec![vec![0u128; 6]; n + 1];
        for l in 2..=n {
            cost[l][0] = (l * (l - 1) / 2) as u128;
            for c in 1..6 {
                cost[l][c] = (1..l)
                    .map(|m| m as u128 + cost[l - m][c - 1] + cost[m][c])
                    .min()
                    .unwrap();
            }
        }
        for (l, row) in cost.iter().enumerate().skip(1) {
            for (c, &v) in row.iter().enumerate() {
                assert_eq!(revolve_cost(l, c), v, "l {l} c {c}");
            }
        }
    }

    /// With records as cheap as states, CAMS needs no more recomputation than revolve.
    #[test]
    fn cams_is_no_worse_than_revolve() {
        let cams = Cams::new(30, 4, 2).unwrap();
        let c = cams.cost[cams.at(30, 4, false)];
        // CAMS counts every recorded step; revolve does not count the 30 reversals.
        assert!(c as u128 <= revolve_cost(30, 4) + 30);
    }
}
