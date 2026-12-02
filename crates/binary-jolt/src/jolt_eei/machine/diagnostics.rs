//! Execution census and state digests used by the differential tracer.

use super::{ext, Layout, Machine, RAM_START};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Accesses to one region of the layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub name: &'static str,
    pub lo: u64,
    pub hi: u64,
    pub reads: u64,
    pub writes: u64,
    pub distinct_words: u64,
    pub min_address: Option<u64>,
    pub max_address: Option<u64>,
}

/// Memory census: accesses per region and the distinct doublewords touched (loads, stores, inline accesses).
#[derive(Clone, Debug)]
pub struct Census {
    pub regions: Vec<Region>,
    /// One bit per doubleword from `io_start` to the end of the emulator's RAM.
    touched: Vec<u64>,
    base: u64,
    pub panic_writes: u64,
    pub termination_writes: u64,
}

const R_TRUSTED: usize = 0;
const R_UNTRUSTED: usize = 1;
const R_INPUT: usize = 2;
const R_OUTPUT: usize = 3;
const R_PANIC: usize = 4;
const R_TERMINATION: usize = 5;
const R_IO_OTHER: usize = 6;
const R_CODE: usize = 7;
const R_DATA: usize = 8;
const R_CANARY: usize = 9;
const R_STACK: usize = 10;
const R_HEAP: usize = 11;

impl Census {
    pub(super) fn new(l: &Layout, text_end: u64) -> Census {
        let r = |name, lo, hi| Region { name, lo, hi, reads: 0, writes: 0, distinct_words: 0, min_address: None, max_address: None };
        let regions = vec![
            r("trusted_advice", l.trusted_advice_start, l.trusted_advice_end),
            r("untrusted_advice", l.untrusted_advice_start, l.untrusted_advice_end),
            r("input", l.input_start, l.input_end),
            r("output", l.output_start, l.output_end),
            r("panic", l.panic, l.termination),
            r("termination", l.termination, l.io_end),
            r("io_other", 0, RAM_START),
            r("code", RAM_START, text_end),
            r("data", text_end, l.stack_end),
            r("stack_canary", l.stack_end, l.stack_start()),
            r("stack", l.stack_start(), l.heap_start()),
            r("heap", l.heap_start(), l.heap_end),
        ];
        let words = ((RAM_START - l.io_start()) / 8 + l.ram_doublewords()) as usize;
        Census { regions, touched: vec![0; words.div_ceil(64)], base: l.io_start(), panic_writes: 0, termination_writes: 0 }
    }

    #[inline]
    fn region(&self, l: &Layout, a: u64) -> usize {
        if a >= RAM_START {
            match a {
                _ if a < self.regions[R_CODE].hi => R_CODE,
                _ if a < l.stack_end => R_DATA,
                _ if a < l.stack_start() => R_CANARY,
                _ if a < l.heap_start() => R_STACK,
                _ => R_HEAP,
            }
        } else {
            [R_TRUSTED, R_UNTRUSTED, R_INPUT, R_OUTPUT, R_PANIC, R_TERMINATION]
                .into_iter()
                .find(|&r| (self.regions[r].lo..self.regions[r].hi).contains(&a))
                .unwrap_or(R_IO_OTHER)
        }
    }

    #[inline]
    pub(super) fn access(&mut self, l: &Layout, a: u64, write: bool) {
        let r = self.region(l, a);
        let reg = &mut self.regions[r];
        if write {
            reg.writes += 1;
        } else {
            reg.reads += 1;
        }
        reg.min_address = Some(reg.min_address.map_or(a, |m| m.min(a)));
        reg.max_address = Some(reg.max_address.map_or(a, |m| m.max(a)));
        if a >= self.base {
            let w = ((a - self.base) >> 3) as usize;
            if let Some(slot) = self.touched.get_mut(w >> 6) {
                if *slot & (1 << (w & 63)) == 0 {
                    *slot |= 1 << (w & 63);
                    reg.distinct_words += 1;
                }
            }
        }
    }

    /// Whether the doubleword at `a` (>= `io_start`) was accessed.
    fn was_touched(&self, a: u64) -> bool {
        let w = ((a - self.base) >> 3) as usize;
        self.touched.get(w >> 6).is_some_and(|s| s & (1 << (w & 63)) != 0)
    }

    /// Distinct doublewords touched in all regions.
    pub fn distinct_words(&self) -> u64 {
        self.regions.iter().map(|r| r.distinct_words).sum()
    }
}

/// A running digest of every step's effect, absorbed after each step in this order: the new PC; every register
/// whose value changed, by Jolt's index (x1..x31, x32/x33 the reservations, x34..x39 the CSRs, x40 the instruction
/// temporary vr40: [`TraceDigest::REGISTER`] | index, the value); every doubleword whose value as a load sees it changed, ascending
/// ([`TraceDigest::MEMORY`], the address, the value); the bytes appended to the advice tape ([`TraceDigest::TAPE`] |
/// count, then the bytes 8 at a time, little-endian, zero-padded); the advice tape's read position if it moved
/// ([`TraceDigest::READ`], the position). Each 64-bit word goes into two lanes through `fmix64` (MurmurHash3's
/// finalizer, a bijection), so a difference in one step's effect stays in the digest. An external reference
/// harness computes the same digest from Jolt's tracer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceDigest(pub [u64; 2]);

impl Default for TraceDigest {
    fn default() -> TraceDigest {
        TraceDigest([0x6a09_e667_f3bc_c908, 0xbb67_ae85_84ca_a73b])
    }
}

#[inline(always)]
fn fmix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

impl TraceDigest {
    pub const REGISTER: u64 = 0x5245_4700_0000_0000;
    pub const MEMORY: u64 = 0x4d45_4d00_0000_0000;
    pub const TAPE: u64 = 0x5441_5045_0000_0000;
    pub const READ: u64 = 0x5245_4144_0000_0000;

    #[inline(always)]
    pub fn absorb(&mut self, v: u64) {
        let a = fmix64(self.0[0] ^ v);
        self.0[1] = fmix64(self.0[1].wrapping_add(v) ^ 0x9e37_79b9_7f4a_7c15).wrapping_add(a);
        self.0[0] = a;
    }

    /// Bytes appended to the advice tape.
    pub fn absorb_tape(&mut self, bytes: &[u8]) {
        self.absorb(Self::TAPE | bytes.len() as u64);
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.absorb(u64::from_le_bytes(w));
        }
    }

    pub fn hex(&self) -> String {
        format!("{:016x}{:016x}", self.0[0], self.0[1])
    }
}

impl Machine<'_> {
    /// The J2 state hash: SHA-256("jolt-exec/state/v3" || steps || pc || x1..x31 || the six CSRs || x32 || x33 ||
    /// vr40 || advice tape length || read position || both trace digest lanes), little-endian u64s, first 8 bytes in
    /// hex (the reference harness's `state_hash`).
    pub fn state_hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"jolt-exec/state/v3");
        h.update(self.steps.to_le_bytes());
        h.update(self.pc.to_le_bytes());
        for r in 1..32 {
            h.update(self.x[r].to_le_bytes());
        }
        for c in self.csr {
            h.update(c.to_le_bytes());
        }
        for r in self.reservation {
            h.update(r.to_le_bytes());
        }
        h.update(self.vr40.to_le_bytes());
        h.update((self.advice_tape.len() as u64).to_le_bytes());
        h.update((self.tape_at as u64).to_le_bytes());
        for l in self.digest.0 {
            h.update(l.to_le_bytes());
        }
        hex(&h.finalize()[..8])
    }

    /// SHA-256 over (address, value) of every nonzero RAM doubleword, ascending, and their count. Only the image
    /// and touched words can be nonzero, so untouched pages are not read.
    pub fn ram_digest(&self) -> (String, u64) {
        let mut h = Sha256::new();
        h.update(b"jolt-exec/ram/v1");
        let mut n = 0u64;
        let mut k = 0;
        while k < self.ram.len() {
            let a = RAM_START + 8 * k as u64;
            if a >= self.layout.stack_end && !self.census.was_touched(a) {
                // Skip the rest of an untouched 64-word bitmap block without reading RAM.
                let w = ((a - self.census.base) >> 3) as usize;
                k += if self.census.touched.get(w >> 6) == Some(&0) { 64 - (w & 63) } else { 1 };
                continue;
            }
            let v = self.ram[k];
            if v != 0 {
                n += 1;
                h.update(a.to_le_bytes());
                h.update(v.to_le_bytes());
            }
            k += 1;
        }
        (hex(&h.finalize()), n)
    }

    /// SHA-256 over (address, value) of every nonzero doubleword of `[io_start, io_end)` as a load sees it.
    pub fn io_digest(&self) -> (String, u64) {
        let mut h = Sha256::new();
        h.update(b"jolt-exec/io/v1");
        let mut n = 0u64;
        let mut a = self.layout.io_start();
        while a < self.layout.io_end {
            let v = self.peek(a).expect("the I/O region is readable");
            if v != 0 {
                n += 1;
                h.update(a.to_le_bytes());
                h.update(v.to_le_bytes());
            }
            a += 8;
        }
        (hex(&h.finalize()), n)
    }

    /// Executions per census class ([`ext::class`]) of the instructions beyond RV64IMC.
    pub fn classes(&self) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        let slots = self.ext.iter().map(|s| (s.word, s.count));
        for (word, count) in slots.chain(self.fetched_classes.iter().map(|(&w, &n)| (w, n))).filter(|&(_, n)| n > 0) {
            // The raw parcel's class, as the reference harness counts it (compressed parcels are RV64IC).
            if let Some(c) = ext::class(word) {
                *out.entry(c).or_default() += count;
            }
        }
        out
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
