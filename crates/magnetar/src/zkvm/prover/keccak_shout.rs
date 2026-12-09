//! A read-only Keccak-f instruction. rs1 addresses the 25 input words. rd receives
//! the guest address of the 25 output words. Each 512-byte advice entry consists
//! of two 32-word banks. Intermediate rounds live only in the trace commitment.
pub(super) mod lane;
pub(crate) mod lookup;
use super::{
    inputs::ProverInputs,
    modules::{Module, Table},
    table::wvec::{kflag, kmode, RowJ},
    templates::{inlines::*, Provided, Site, TemplateProvider},
    types::PublicJ,
};
use crate::{
    keccak::module,
    pcs::Pcs,
    protocol::*,
    zkvm::{
        columns::Component,
        jolt_eei::{
            layout::{Layout, MemConfig},
            reference::Reference,
            Fixture,
        },
    },
};
use jolt_tracer::emulator::cpu::Cpu;
use rayon::prelude::*;

pub(crate) const ROUND_FIELD: u8 = 11;
pub(crate) const ROUND_TAIL: u8 = 12;
const BYTES: usize = 512;

pub const fn instruction(w: u32) -> bool {
    w & 0xfff0707f == 0x0200200b
}
const STORE_TAG: u64 = 0x4b53_544f;
const CALL_TAG: u64 = 0x4b53_4854;
/// The first row takes the entry index as advice. The following bound and
/// address arithmetic use the same register as every lane load.
pub fn is_row(row: &RowJ) -> bool {
    row.mode == 1 << kmode::ADVICE && row.wd == 79 && matches!(row.imm, CALL_TAG | STORE_TAG)
}
pub fn is_lane(row: &RowJ) -> bool {
    row.mode == 1 << kmode::LOAD
        && row.flags & kflag::LD != 0
        && row.q_ld == 8
        && row.ra2 == 79
        && (96..121).contains(&row.wd)
}
pub(crate) fn descriptor(p: &PublicJ) -> Option<Table> {
    p.modules
        .iter()
        .copied()
        .find(|t| matches!(t.module, Module::KeccakShout | Module::KeccakCheckedStore))
}
/// Bind the immutable ROM's call markers to their provider when building the table.
pub(super) fn program_modules(
    rows: &[RowJ],
    providers: &[&dyn TemplateProvider],
) -> std::result::Result<Vec<Table>, super::params::Refusal> {
    let mut calls = rows.iter().filter(|row| is_row(row));
    let Some(first) = calls.next() else {
        return Ok(Vec::new());
    };
    let mut tables = providers.iter().filter_map(|p| p.module());
    let table = tables.next().filter(|t| {
        let tag = match t.module {
            Module::KeccakShout => CALL_TAG,
            Module::KeccakCheckedStore => STORE_TAG,
        };
        first.imm == tag && calls.all(|row| row.imm == tag)
    });
    match (table, tables.next()) {
        (Some(t), None) => Ok(vec![t]),
        _ => Err(super::params::Refusal {
            row: "module",
            why: "Keccak call rows require one matching input binding".into(),
        }),
    }
}

pub(crate) fn validate(p: &PublicJ) -> Result<()> {
    if let Some(t) = descriptor(p) {
        let provider = Provider::new(&p.key.config, t)
            .map_err(|_| Error::Reject("Keccak Shout reservation"))?;
        let checked = t.module == Module::KeccakCheckedStore;
        if checked {
            let start = p
                .ram
                .window
                .index(provider.1 - 256)
                .ok_or(Error::Reject("Keccak RAM reservation"))?;
            let end = start + (64u64 << t.log_entries);
            if !p
                .ram
                .masks
                .protected
                .0
                .iter()
                .any(|&(a, b)| a <= start && end <= b)
            {
                return Err(Error::Reject("Keccak table requires protected RAM"));
            }
        }
    }
    Ok(())
}

pub struct Provider(Table, u64);
impl Provider {
    /// Select ordinary value-preserving stores for the same guest instruction.
    pub fn checked_stores(mut self) -> Self {
        self.0.module = Module::KeccakCheckedStore;
        self
    }

    /// Rebuild the program profile from public parameters alone.
    pub fn new(config: &MemConfig, t: Table) -> std::result::Result<Self, String> {
        let start = Layout::new(config)?.untrusted_advice_start;
        let size = 1usize
            .checked_shl(u32::from(t.log_entries) + 9)
            .ok_or("Keccak Shout capacity overflow")?;
        if !matches!(t.module, Module::KeccakShout | Module::KeccakCheckedStore)
            || t.byte_offset % size != 0
            || start
                .checked_add(t.byte_offset as u64)
                .is_none_or(|a| a % size as u64 != 0)
            || t.byte_offset
                .checked_add(size)
                .is_none_or(|e| e as u64 > config.max_untrusted_advice_size)
        {
            return Err("unaligned or undersized Keccak Shout reservation".into());
        }
        Ok(Self(t, start + t.byte_offset as u64 + 256))
    }
}
impl TemplateProvider for Provider {
    fn name(&self) -> &'static str {
        if self.0.module == Module::KeccakCheckedStore {
            "Keccak checked stores"
        } else {
            "Keccak Shout"
        }
    }
    fn module(&self) -> Option<Table> {
        Some(self.0)
    }
    fn provide(&self, site: &Site) -> Provided {
        if !instruction(site.word) {
            return Inlines.provide(site);
        }
        if site.rd() == 0 {
            return Provided::NonLive("Keccak Shout needs an output register");
        }
        let checked = self.0.module == Module::KeccakCheckedStore;
        let mut rows = super::templates::pointer_rows(self.0.log_entries, 9, self.1);
        for lane in 0..25u8 {
            let off = 8 * u64::from(lane);
            let tmp = Reg::X(if checked { 96 } else { 96 + lane });
            rows.push(CRow::Load {
                bytes: 8,
                rd: tmp,
                base: Reg::Rs1,
                off,
            });
            if checked {
                // x79 points to the output bank. The input bank starts 256 bytes earlier.
                rows.push(CRow::Store {
                    base: Reg::X(79),
                    src: tmp,
                    off: off.wrapping_sub(256),
                });
            }
        }
        rows.push(CRow::Alu {
            op: AluOp::Add,
            rd: Reg::X(site.rd()),
            rs1: Reg::X(79),
            src: Src::Imm(0),
        });
        let mut template = lower(&rows).expect("Keccak input template");
        template.rows[0].imm =
            super::templates::Imm::Const(if checked { STORE_TAG } else { CALL_TAG });
        if !checked {
            for row in &mut template.rows[4..29] {
                // Shout gets the entry pointer through the unused register port.
                row.ra2 = super::templates::Reg::Cell(79);
            }
        }
        template.rows.last_mut().unwrap().wd = super::templates::Reg::Rd;
        Provided::Template(template)
    }
}
pub(crate) fn read_input(cpu: &mut Cpu, w: u32) -> std::result::Result<[u64; 25], String> {
    let base = cpu.read_register(((w >> 15) & 31) as u8) as u64;
    if !instruction(w) || base & 7 != 0 || base.checked_add(199).is_none() {
        return Err("invalid Keccak Shout input pointer".into());
    }
    let mut state = [0; 25];
    for (i, v) in state.iter_mut().enumerate() {
        *v = cpu
            .get_mut_mmu()
            .load_doubleword(base + 8 * i as u64)
            .map_err(|_| "unreadable Keccak word")?
            .0;
    }
    Ok(state)
}
pub(crate) fn advance(cpu: &mut Cpu, w: u32, ptr: u64) -> std::result::Result<(), String> {
    let rd = ((w >> 7) & 31) as usize;
    if !instruction(w) || rd == 0 {
        return Err("invalid Keccak Shout instruction".into());
    }
    cpu.write_register(rd, ptr as i64);
    cpu.update_pc(cpu.read_pc() + 4);
    Ok(())
}
pub(crate) fn offset(t: Table, j: usize) -> std::result::Result<usize, String> {
    if j >= 1 << t.log_entries {
        return Err("Keccak Shout capacity exceeded".into());
    }
    Ok(t.byte_offset + j * BYTES)
}
fn entry(state: [u64; 25]) -> [u8; BYTES] {
    let mut output = state;
    crate::pow::keccak::f1600(&mut output);
    let mut data = [0; BYTES];
    for (half, words) in data.chunks_exact_mut(256).zip([state, output]) {
        for (bytes, lane) in half.chunks_exact_mut(8).zip(words) {
            bytes.copy_from_slice(&lane.to_le_bytes());
        }
    }
    data
}
/// Discovery appends one entry per execution. Following guest instructions can
/// load the output immediately. Replay starts with the complete, immutable table.
pub fn prepare(
    elf: &[u8],
    config: &MemConfig,
    fixture: &mut Fixture,
    byte_offset: usize,
    max_steps: u64,
) -> std::result::Result<(Provider, usize), String> {
    if byte_offset < fixture.untrusted_advice.len()
        || byte_offset as u64 > config.max_untrusted_advice_size
    {
        return Err("invalid Keccak Shout reservation".into());
    }
    let mut vm = Reference::new(elf, config, fixture)?;
    let start = Layout::new(config)?.untrusted_advice_start;
    let mut calls = 0usize;
    while !vm.halted() {
        if vm.steps >= max_steps {
            return Err("Keccak Shout discovery bound".into());
        }
        let pc = vm.pc();
        let w = vm.cpu().get_mut_mmu().load_word_raw(pc);
        if !instruction(w) {
            vm.step().map_err(|e| e.to_string())?;
            continue;
        }
        let at = byte_offset
            .checked_add(calls * BYTES)
            .ok_or("Keccak Shout offset overflow")?;
        if at
            .checked_add(BYTES)
            .is_none_or(|n| n as u64 > config.max_untrusted_advice_size)
        {
            return Err("insufficient guest Keccak Shout reservation".into());
        }
        let data = entry(read_input(vm.cpu(), w)?);
        let bytes = &mut vm
            .cpu()
            .mmu
            .jolt_device
            .as_mut()
            .ok_or("missing guest device")?
            .untrusted_advice;
        bytes.resize(at, 0);
        bytes.extend_from_slice(&data);
        advance(vm.cpu(), w, start + at as u64 + 256)?;
        calls += 1;
        vm.steps += 1;
    }
    let capacity = calls.max(1).next_power_of_two();
    let size = capacity * BYTES;
    let t = Table {
        module: Module::KeccakShout,
        byte_offset,
        log_entries: capacity.ilog2() as u8,
    };
    let provider = Provider::new(config, t)?;
    let mut bytes =
        std::mem::take(&mut vm.cpu().mmu.jolt_device.as_mut().unwrap().untrusted_advice);
    bytes.resize(byte_offset + size, 0);
    let padding = entry([0; 25]);
    for e in bytes[byte_offset + calls * BYTES..].chunks_exact_mut(BYTES) {
        e.copy_from_slice(&padding);
    }
    fixture.untrusted_advice = bytes;
    Ok((provider, calls))
}

pub(crate) fn pack<B: Pcs>(parts: &mut ProverInputs, t: Table) -> std::result::Result<(), String> {
    let slots =
        super::modules::layout::<B>(&parts.public(), parts.slots.clone()).map_err(|e| e.why)?;
    let base = slots.g.of(Component::KeccakWord(ROUND_FIELD)).0 / 128;
    let tail = slots.g.of(Component::KeccakWord(ROUND_TAIL)).0 / 128;
    parts.slots_w.words.resize(1 << (slots.g.n_g - 7), 0);
    let (low, high) = parts.slots_w.words.split_at_mut(base);
    let len = 1usize << t.log_entries;
    high[..256 * len]
        .par_chunks_exact_mut(256)
        .zip(low[tail..tail + 32 * len].par_chunks_exact_mut(32))
        .zip(
            parts.advice_w.untrusted[t.byte_offset..t.byte_offset + len * BYTES]
                .par_chunks_exact(BYTES),
        )
        .for_each(|((first, last), e)| {
            let state = std::array::from_fn(|i| {
                u64::from_le_bytes(e[i * 8..i * 8 + 8].try_into().unwrap())
            });
            // The old module builder already emits the 575 successive round
            // words contiguously after its 64-word I/O header.
            let (full, _) = module::entry(state);
            for (carrier, bytes) in first
                .iter_mut()
                .chain(last)
                .zip(full[512..].chunks_exact(16))
            {
                *carrier = u128::from_le_bytes(bytes.try_into().unwrap());
            }
        });
    parts.slots = slots;
    Ok(())
}
fn table_claims(t: Table, d: usize, open: [(Vec<K>, K); 3]) -> Vec<Claim> {
    let [head, tail, io] = open;
    let private = |field, (point, value)| Claim {
        poly: Poly::Committed(Component::KeccakWord(field)),
        point,
        value,
    };
    vec![
        private(ROUND_FIELD, head),
        private(ROUND_TAIL, tail),
        t.component_claim(d, io.0, io.1),
    ]
}
pub(crate) fn prove_table(
    tr: &mut impl super::ProverJ,
    p: &PublicJ,
    t: Table,
    g: &[u128],
) -> Result<Vec<Claim>> {
    let first = p.slots.g.of(Component::U).0 / 128 + t.byte_offset / 16;
    let entries = g
        .get(first..first + (1usize << (t.log_bytes() - 4)))
        .ok_or(Error::Witness("Keccak table outside G"))?;
    let _phase = crate::runtime::measure::scope("module.keccak_shout", None);
    tr.label(b"nullstar/keccak-shout/compact-rounds/v1");
    let part = |id| {
        let (base, bits) = p.slots.g.of(Component::KeccakWord(id));
        &g[base / 128..(base + (1 << bits)) / 128]
    };
    let open = module::prove_compact(
        tr,
        [part(ROUND_FIELD), part(ROUND_TAIL), entries],
        t.log_entries as usize,
    )?;
    Ok(table_claims(t, p.statement.d_u.unwrap() as usize, open))
}
pub(crate) fn verify_table(
    tr: &mut impl super::VerifierJ,
    t: Table,
    d: usize,
) -> Result<Vec<Claim>> {
    tr.label(b"nullstar/keccak-shout/compact-rounds/v1");
    Ok(table_claims(
        t,
        d,
        module::verify_compact(tr, t.log_entries as usize)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::{flock::FlockFast, KeyEnv};
    use crate::zkvm::prover::{assemble, e2e, inputs, templates};
    use sha3::{Digest, Keccak256};

    pub(super) fn duplicate_fixture(dir: &std::path::Path) -> (Vec<u8>, MemConfig, Fixture) {
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/fixture-guests/asm/gen_keccak_shout.py");
        assert!(std::process::Command::new("python3")
            .arg(script)
            .arg(dir)
            .args(["--hashes", "3", "--duplicate"])
            .status()
            .unwrap()
            .success());
        inputs::load_guest(dir, None).unwrap()
    }

    #[test]
    fn rom_call_markers_require_the_matching_provider() {
        let call = RowJ { mode: 1 << kmode::ADVICE, wd: 79, imm: CALL_TAG, ..RowJ::default() };
        let store = RowJ { imm: STORE_TAG, ..call };
        let table = Table { module: Module::KeccakShout, byte_offset: 0, log_entries: 0 };
        let provider = Provider(table, 0);
        assert_eq!(program_modules(&[call, call], &[&provider]).unwrap(), vec![table]);
        assert!(program_modules(&[call], &[]).is_err());
        assert!(program_modules(&[call, store], &[&provider]).is_err());
        assert!(program_modules(&[store], &[&provider]).is_err());
    }

    #[test]
    fn registering_an_unused_keccak_provider_preserves_the_guest_proof() {
        let (elf, config, fixture) = super::super::testkit::corpus_guest("fibonacci");
        let table = Table { module: Module::KeccakShout, byte_offset: 0, log_entries: 0 };
        let provider = Provider(table, 0);
        let mut providers = templates::STANDARD_PROVIDERS.to_vec();
        // Provider also handles ordinary inlines, so it replaces their standard provider.
        providers[0] = &provider;
        let prove = |providers: &[&dyn TemplateProvider]| {
            let (mut guest, _) = assemble::parts_from_elf::<FlockFast>(&elf, config, &fixture, providers).unwrap();
            assert!(guest.table.modules().is_empty());
            let params = FlockFast::params(&guest.slots.pcs).unwrap();
            let env = KeyEnv { scratch: &std::env::temp_dir() };
            let pk = FlockFast::prover_key(&params, &env).unwrap();
            let vk = FlockFast::verifier_key(&params, &env).unwrap();
            let g = guest.take_g();
            let (proof, sizes) = e2e::prove::<FlockFast>(&pk, &guest.public(), &guest.witness(), g, vec![]).unwrap();
            assert_eq!(sizes.keccak_lane, 0);
            e2e::verify_unadmitted::<FlockFast>(&vk, &guest.public(), None, &proof).unwrap();
            proof
        };
        assert_eq!(prove(&providers), prove(templates::STANDARD_PROVIDERS));
    }

    #[test]
    fn return_pointer_uses_a_bounded_index_even_for_identical_entries() {
        use crate::zkvm::prover::{
            advice_source::HonestHost,
            exec::{MachineJ, Unsat},
            testkit::honest::{gen, ProgramFx},
            RAM_START,
        };
        let mut config = gen::config();
        config.program_size = 8;
        config.max_untrusted_advice_size = 2 * BYTES as u64;
        for (module, row_count) in [(Module::KeccakShout, 30), (Module::KeccakCheckedStore, 55)] {
            let table = Table {
                module,
                byte_offset: 0,
                log_entries: 1,
            };
            let provider = Provider::new(&config, table).unwrap();
            // rd == rs1. The source stays live up to the last load.
            let word = 0x0200200b | (10 << 15) | (10 << 7);
            let mut guest = ProgramFx::new(
                vec![word, gen::HALT],
                config,
                Default::default(),
                false,
                &[&provider],
            );
            guest.device.untrusted_advice = entry([0; 25]).repeat(2);
            let run = |index| {
                let mut m = MachineJ::new(0, guest.table.w_pc(), guest.ram());
                m.x[10] = guest.layout.heap_start().next_multiple_of(8);
                let mut advice = HonestHost::new(RAM_START, guest.bytes(), Vec::new())
                    .with_forged_advice(move || vec![index]);
                for _ in 0..row_count {
                    m.step(&guest.table, &guest.regions, &mut advice)?;
                }
                assert_eq!(m.pc_f, 4);
                Ok::<_, Unsat>(m.x[10])
            };
            for index in [0, 1] {
                assert_eq!(run(index).unwrap(), provider.1 + index * BYTES as u64);
            }
            for index in [2, u64::MAX] {
                assert!(matches!(run(index), Err(Unsat::StaticTarget { .. })));
            }
        }
    }

    #[test]
    fn duplicate_and_stale_snapshot_in_a_full_guest_proof() {
        let dir = tempfile::tempdir().unwrap();
        let (elf, config, mut fixture) = duplicate_fixture(dir.path());
        let (provider, calls) = prepare(&elf, &config, &mut fixture, 0, 10000).unwrap();
        assert_eq!(calls, 6);
        let table = provider.0;
        assert_eq!(table.log_entries, 3);
        assert_eq!(
            fixture.untrusted_advice[..512],
            fixture.untrusted_advice[512..1024]
        );
        let providers: &[&dyn TemplateProvider] = &[
            &provider,
            &templates::virt::Virtual,
            &templates::system::System,
            &templates::traps::Traps,
            &templates::atomic::Atomics,
        ];
        let make = || {
            assemble::parts_from_elf::<FlockFast>(&elf, config, &fixture, providers)
                .unwrap()
                .0
        };
        let mut guest = make();

        assert_eq!(guest.slots.pcs.slots().len(), 1);
        {
            use super::super::stage::keccak_lookup::port_words;
            use crate::zkvm::columns::roles;
            let w = guest.witness();
            let fetched = w.cpu.trace.fetch.read();
            let cpu = w.cpu.planes();
            let [base, pointer, loaded] = [roles::RV1, roles::RV2, roles::WV]
                .map(|s| port_words(&cpu, &guest.circuits.cpu.segments[s]));
            let mut lanes = 0;
            for (i, &pc) in fetched.iter().enumerate() {
                let row = w.table.fetch(pc.into());
                if !is_lane(row) {
                    continue;
                }
                let (j, k) = (lanes / 25, lanes % 25);
                assert_eq!(usize::from(row.wd - 96), k);
                assert_eq!(pointer[i], provider.1 + (j * BYTES) as u64);
                assert_eq!(
                    Some(w.ram.addr[i] as u64),
                    guest.ram.window.index(base[i] + 8 * k as u64)
                );
                assert_eq!(w.ram.inc[i], 0);
                let at = j * BYTES + k * 8;
                assert_eq!(
                    loaded[i].to_le_bytes(),
                    fixture.untrusted_advice[at..at + 8]
                );
                lanes += 1;
            }
            assert_eq!(lanes, 25 * calls);
        }
        let expected = (0..3).fold([0u8; 32], |d, _| Keccak256::digest(d).into());
        assert_eq!(guest.statement.outputs, expected);
        let env = KeyEnv {
            scratch: dir.path(),
        };
        let params = FlockFast::params(&guest.slots.pcs).unwrap();
        let vk = FlockFast::verifier_key(&params, &env).unwrap();
        let pk = FlockFast::prover_key(&params, &env).unwrap();
        let prove = |guest: &mut ProverInputs| {
            let g = guest.take_g();
            e2e::prove::<FlockFast>(&pk, &guest.public(), &guest.witness(), g, vec![])
        };
        let (proof, sizes) = prove(&mut guest).unwrap();
        let verify =
            |bytes: &[u8]| e2e::verify_unadmitted::<FlockFast>(&vk, &guest.public(), None, bytes);
        verify(&proof).unwrap();
        let header = sizes.m_lane + sizes.trees_m_lane;
        let end = sizes.lanes();
        assert!(sizes.keccak_lane > 8);
        let mut flipped = proof.clone();
        flipped[end - 1] ^= 1;
        assert!(verify(&flipped).is_err());
        let without_lane = [&proof[..header], &proof[end..]].concat();
        assert!(verify(&without_lane).is_err());
        // A valid lane followed by unconsumed bytes must fail its own EOF check.
        let mut trailing = proof.clone();
        trailing.insert(end, 0);
        trailing[header..header + 8]
            .copy_from_slice(&((sizes.keccak_lane - 7) as u64).to_le_bytes());
        assert!(verify(&trailing).is_err());
        let mut missing = guest.public();
        missing.modules = &[];
        assert!(e2e::verify_unadmitted::<FlockFast>(&vk, &missing, None, &proof).is_err());

        // Entry 2 is the unused result of the second iteration's duplicate.
        // Substitute a valid permutation of a stale state, or change only the
        // last input bit. Update every representation, including ordinary M0.
        // The guest output and the Keccak arithmetic are valid in both cases.
        for stale in [false, true] {
            let mut guest = make();
            let at = 2 * BYTES;
            let source = if stale { 0 } else { at };
            let mut state = std::array::from_fn(|i| {
                u64::from_le_bytes(
                    fixture.untrusted_advice[source + i * 8..source + i * 8 + 8]
                        .try_into()
                        .unwrap(),
                )
            });
            if !stale {
                state[24] ^= 1 << 63;
            }
            let wrong = entry(state);
            guest.advice_w.untrusted[at..at + BYTES].copy_from_slice(&wrong);
            let u = guest.slots.g.of(Component::U).0 / 128 + at / 16;
            for (out, bytes) in guest.slots_w.words[u..u + BYTES / 16]
                .iter_mut()
                .zip(wrong.chunks_exact(16))
            {
                *out = u128::from_le_bytes(bytes.try_into().unwrap());
            }
            let start = Layout::new(&config).unwrap().untrusted_advice_start + at as u64;
            let k = guest.ram.window.index(start).unwrap();
            guest.ram_w.m0.retain(|&(a, _)| !(k..k + 64).contains(&a));
            for (i, b) in wrong.chunks_exact(8).enumerate() {
                let word = u64::from_le_bytes(b.try_into().unwrap());
                if word != 0 {
                    guest.ram_w.m0.push((k + i as u64, word));
                }
            }
            guest.ram_w.m0.sort_unstable_by_key(|x| x.0);
            // Repack intermediate states from the proposed table, at the
            // canonical offsets in the original single-slot layout.
            guest.slots = super::super::slots::SlotLayout::for_program::<FlockFast>(
                &guest.key,
                &guest.params,
                &guest.statement,
            )
            .unwrap();
            pack::<FlockFast>(&mut guest, table).unwrap();
            let rejected = match prove(&mut guest) {
                Ok((forged, _)) => {
                    e2e::verify_unadmitted::<FlockFast>(&vk, &guest.public(), None, &forged)
                        .unwrap_err()
                }
                Err(e) => e,
            };
            assert!(
                rejected.to_string().contains("Keccak")
                    || rejected.to_string().contains("multiplicity"),
                "{rejected}"
            );
        }
        let mut guest = make();
        let at = guest.slots.g.of(Component::U).0 / 128 + (32 + 24) / 2;
        guest.slots_w.words[at] ^= 1 << 63;
        assert!(prove(&mut guest)
            .unwrap_err()
            .to_string()
            .contains("invalid Keccak permutation"));
    }
}

#[cfg(test)]
mod checked_store_tests;
