use super::*;
use crate::pcs::flock::FlockFast;
use crate::subprotocols::twist::WordFold;
use crate::zkvm::prover::{
    assemble, ram, stage, templates,
    types::{tag, Claims, Pool},
};

#[test]
fn mismatched_prefill_fails_the_checked_store_and_the_ram_verifier() {
    let dir = tempfile::tempdir().unwrap();
    let (elf, config, mut fixture) = super::tests::duplicate_fixture(dir.path());
    let (provider, calls) = prepare(&elf, &config, &mut fixture, 0, 10000).unwrap();
    assert_eq!(calls, 6);
    let provider = provider.checked_stores();
    let providers: &[&dyn TemplateProvider] = &[
        &provider,
        &templates::virt::Virtual,
        &templates::system::System,
        &templates::traps::Traps,
        &templates::atomic::Atomics,
    ];
    let make = |f: &Fixture| assemble::parts_from_elf::<FlockFast>(&elf, config, f, providers);
    let (mut parts, _) = make(&fixture).unwrap();
    // Check the address and value of all 25 stores for every invocation, including rd == rs1.
    let base = provider.1 - 256;
    let mut count = 0;
    let mut cycle = 0;
    {
        let w = parts.witness();
        for (i, &pc) in w.cpu.trace.fetch.read().iter().enumerate() {
            let row = w.table.fetch(pc.into());
            if row.q_st != 8 || row.ra1 != 79 || row.ra2 != 96 {
                continue;
            }
            let (j, lane) = (count / 25, count % 25);
            let k = parts
                .ram
                .window
                .index(base + (j * BYTES + 8 * lane) as u64)
                .unwrap();
            assert_eq!(u64::from(w.ram.addr[i]), k);
            assert!(parts.ram.masks.protected.contains(k));
            assert_eq!(w.ram.inc[i], 0);
            if count == 24 {
                cycle = i;
            }
            count += 1;
        }
    }
    assert_eq!(count, calls * 25);

    // Replace the first (discarded duplicate) entry with another *valid* permutation.
    // Thus the Keccak table is correct and the chain's public output is unchanged.
    let flip = 1 << 63;
    let mut state = std::array::from_fn(|i| {
        u64::from_le_bytes(
            fixture.untrusted_advice[8 * i..8 * i + 8]
                .try_into()
                .unwrap(),
        )
    });
    assert_eq!(state[24], 0);
    state[24] ^= flip;
    let wrong = entry(state);
    fixture.untrusted_advice[..BYTES].copy_from_slice(&wrong);
    let err = make(&fixture)
        .err()
        .expect("a changed protected word must fail during guest replay");
    assert!(err.contains("StoreForbidden"), "{err}");

    // Replay the actual mismatched store as a RAM transcript. A control allows exactly
    // this word to change. The production verifier reads the identical transcript with
    // the guest's protected RAM mask. No native execution check runs during verification.
    let first = parts.ram.window.index(base).unwrap();
    let k = first + 24;
    parts.advice_w.untrusted[..BYTES].copy_from_slice(&wrong);
    parts
        .ram_w
        .m0
        .retain(|&(i, _)| !(first..first + 64).contains(&i));
    for (i, word) in ram::le_words(&wrong).into_iter().enumerate() {
        if word != 0 {
            parts.ram_w.m0.push((first + i as u64, word));
        }
    }
    parts.ram_w.m0.sort_unstable_by_key(|x| x.0);
    parts.ram_w.inc[cycle] = flip;
    assert_eq!(
        ram::check::check(&parts.ram, &parts.ram_w),
        Err(ram::check::Violation::Store { t: cycle, k })
    );

    let mut control = parts.ram.clone();
    let mask = &mut control.masks.protected.0;
    let index = mask.iter().position(|&(a, b)| a <= k && k < b).unwrap();
    let (a, b) = mask[index];
    mask.splice(index..=index, [(a, k), (k + 1, b)]);
    let public = parts.public();
    let writable = PublicJ {
        ram: &control,
        ..public
    };
    // Both upstream RAM read claims sample the high bit of the old word on this store.
    let mut pool = Pool::default();
    let point = [bits_point(63, 6), bits_point(cycle, parts.params.n)].concat();
    for tag in [tag::ROUTERS, tag::STORE] {
        pool.push(
            tag,
            Claims {
                claims: vec![Claim {
                    poly: Poly::Virtual(Segment::RamRv),
                    point: point.clone(),
                    value: WordFold::at(&point[..6]).fold(flip),
                }],
                ..Default::default()
            },
        );
    }
    let label = b"checked store RAM protection test";
    let mut tr = jt::prover(label);
    stage::ram::prove(&mut tr, &writable, &parts.witness(), &mut pool.clone()).unwrap();
    let verify = |p: &PublicJ| {
        let mut v = jt::verifier(label, tr.narg());
        stage::ram::verify(&mut v, p, &mut pool.clone())?;
        v.finish()
    };
    verify(&writable).unwrap();
    let err = verify(&public).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Reject("guest RAM Twist read-checking final identity")
        ),
        "{err:?}"
    );
}
