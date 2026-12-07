//! Reads from stored trace slots when every input of the broadcast stage is stored or fixed.
use super::{Chunk, Layout, Member};
use crate::zkvm::witness::{transpose64, Planes};

#[derive(PartialEq, Eq)]
struct Form {
    fixed: u64,
    slots: Vec<usize>,
}

impl Form {
    fn new(planes: &Planes, columns: &[usize]) -> Option<Self> {
        let mut fixed = 0;
        let mut slots = std::collections::BTreeSet::new();
        for &column in columns {
            if let Some(mask) = planes.repeated_mask(column) {
                fixed ^= mask;
            } else {
                // In characteristic two, aliased occurrences cancel in pairs.
                let slot = planes.slot(column)?;
                if !slots.insert(slot) {
                    slots.remove(&slot);
                }
            }
        }
        Some(Self {
            fixed,
            slots: slots.into_iter().collect(),
        })
    }

    #[inline]
    fn read(&self, words: &[u64]) -> u64 {
        self.slots.iter().fold(self.fixed, |v, &s| v ^ words[s])
    }
}

#[derive(PartialEq, Eq)]
struct Lane {
    columns: [u64; 64],
    rows: [u64; 64],
    xors: Vec<(usize, usize)>,
}

impl Lane {
    fn new(planes: &Planes, forms: &[Vec<usize>]) -> Option<Self> {
        let mut columns = [0; 64];
        let mut xors = Vec::new();
        for (i, form) in forms.iter().enumerate() {
            let form = Form::new(planes, form)?;
            columns[i] = form.fixed;
            xors.extend(form.slots.into_iter().map(|slot| (i, slot)));
        }
        let mut rows = columns;
        transpose64(&mut rows);
        Some(Self {
            columns,
            rows,
            xors,
        })
    }

    fn read(&self, words: &[u64], rows: &mut [u64; 64]) {
        if self.xors.is_empty() {
            return;
        }
        *rows = self.columns;
        let mut bits = 0;
        for &(i, slot) in &self.xors {
            let v = words[slot];
            rows[i] ^= v;
            bits |= v;
        }
        if bits == 0 {
            *rows = self.rows;
        } else {
            transpose64(rows);
        }
    }
}

pub(super) struct Reads {
    guards: Vec<Form>,
    lanes: Vec<Lane>,
    // None means a linear source uses the lane independently of its guards.
    needed: Vec<Option<Vec<usize>>>,
}

impl Reads {
    pub(super) fn prepare(
        planes: &Planes,
        layout: &Layout,
        members: &mut [Member],
    ) -> Option<Self> {
        fn unique<T: Eq>(all: Vec<T>) -> (Vec<T>, Vec<usize>) {
            let mut distinct = Vec::new();
            let mut ids = Vec::with_capacity(all.len());
            for item in all {
                let id = distinct
                    .iter()
                    .position(|other| *other == item)
                    .unwrap_or_else(|| {
                        distinct.push(item);
                        distinct.len() - 1
                    });
                ids.push(id);
            }
            (distinct, ids)
        }
        let forms = layout
            .guards
            .iter()
            .map(|f| Form::new(planes, f))
            .collect::<Option<_>>()?;
        let all = layout
            .lanes
            .iter()
            .map(|l| Lane::new(planes, l))
            .collect::<Option<_>>()?;
        let (guards, guard_ids) = unique(forms);
        let (lanes, lane_ids) = unique(all);
        let mut needed = vec![Some(Vec::new()); lanes.len()];
        for member in members {
            for term in &mut member.terms {
                term.guard = guard_ids[term.guard];
                term.slot.lane = lane_ids[term.slot.lane];
                if let Some(guards) = &mut needed[term.slot.lane] {
                    if !guards.contains(&term.guard) {
                        guards.push(term.guard);
                    }
                }
            }
            if let Some(slot) = member.linear.as_mut() {
                slot.lane = lane_ids[slot.lane];
                needed[slot.lane] = None;
            }
        }
        Some(Self {
            guards,
            lanes,
            needed,
        })
    }

    pub(super) fn guard_count(&self) -> usize {
        self.guards.len()
    }

    pub(super) fn initial_rows(&self) -> Vec<[u64; 64]> {
        self.lanes.iter().map(|l| l.rows).collect()
    }

    pub(super) fn load(&self, words: &[u64], chunk: &mut Chunk, grid: bool) {
        for (out, form) in chunk.guards.iter_mut().zip(&self.guards) {
            *out = form.read(words);
        }
        for (i, (out, lane)) in chunk.lanes.iter_mut().zip(&self.lanes).enumerate() {
            if !grid
                || self.needed[i]
                    .as_ref()
                    .is_none_or(|gs| gs.iter().any(|&g| chunk.guards[g] != 0))
            {
                lane.read(words, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subprotocols::dl::Term;
    use crate::zkvm::witness::PlaneBatch;

    #[test]
    fn grid_skips_inactive_sources_and_full_reads_restore_them() {
        let mut data = Vec::new();
        for w in 0..64 {
            let value = (w as u64 + 1).wrapping_mul(0xce94_d872_08ba_fe19);
            let guard = if w % 2 == 1 { 0 } else { 1 << w };
            data.extend([value, value, guard, guard, 0x7777_7777_7777_7777, 0, 0, 0]);
        }
        let planes = Planes::from_batches(vec![PlaneBatch::from_rows(&data, 8, true)], 64);
        assert_eq!(planes.slot(0), planes.slot(1));
        let mut layout = Layout::default();
        layout.guards = vec![vec![2], vec![3]];
        let forms: Vec<_> = (0..64)
            .map(|i| match i % 3 {
                0 => vec![0, 1, 4],
                1 => vec![0],
                _ => vec![4],
            })
            .collect();
        let a = layout.place(&forms);
        let b = layout.place(&forms);
        let mut members = [Member {
            terms: vec![Term { slot: a, guard: 0 }, Term { slot: b, guard: 1 }],
            linear: None,
            used: 64,
            groups: Vec::new(),
        }];
        let mut full = Chunk::new(&layout);
        full.load(&layout, &planes, 1);
        layout.physical = Reads::prepare(&planes, &layout, &mut members);
        assert_eq!(layout.guard_count(), 1);
        let mut stored = Chunk::new(&layout);
        assert_eq!(stored.lanes.len(), 1);
        stored.load_grid(&layout, &planes, 0);
        stored.load_grid(&layout, &planes, 1);
        assert_eq!(stored.guards, vec![0]);
        stored.load(&layout, &planes, 1);
        assert_eq!(stored.lanes[0], full.lanes[0]);
        for term in &members[0].terms {
            assert_eq!(term.guard, 0);
            for i in 0..64 {
                assert_eq!(stored.word(term.slot, i), full.word(b, i));
            }
        }
    }
}
