//! Compact planes (`witness::generate_compact`, the benchmark prover's): every chunk read through
//! the planes' API equals the dense planes', and the frontend's proof bytes do not change, for an M
//! program, a program with a pair table and an A-mode-1 image; plans and buffers of other planes
//! are refused.

use binary_jolt::exec::Init;
use binary_jolt::rom::{atomic::AOp, enc, Rom};
use binary_jolt::testkit::{self, Fixture};
use binary_jolt::witness::Planes;
use binary_jolt::{frontend, mtable, twist};

fn fixtures() -> Vec<Fixture> {
    let n = 10;
    let t = 1usize << n;
    let pairs = testkit::random_program_pairs(11, t - t / 8 - 4, 4, &testkit::ops_of(0x9), 6);
    let a_words = vec![
        enc::addi(10, 0, 7),
        enc::aword(AOp::AmoaddD, 10, 2, 2, false, false),
        enc::aword(AOp::AmoswapW, 11, 2, 10, true, false),
        enc::aword(AOp::AmomaxuD, 12, 2, 11, false, true),
        enc::EBREAK,
    ];
    let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    vec![
        testkit::fixture_m(n, 5),
        testkit::fixture_words_pairs(n, pairs, None, None),
        testkit::fixture_rom(9, Rom::rv64imac(&a_words).unwrap(), &init, None, None),
        testkit::fixture_m(12, 21),
    ]
}

/// Every read path of `compact` against the dense planes: whole chunks, single words, readers of
/// stored and of rebuilt columns.
fn same_words(dense: &Planes, compact: &Planes, what: &str) {
    assert!(dense.is_dense() && !compact.is_dense(), "{what}");
    assert_eq!((compact.z_cols, compact.words), (dense.z_cols, dense.words), "{what}");
    assert!(compact.stride() < dense.z_cols, "{what}: compact planes store fewer columns");
    assert_eq!(compact.to_dense().dense_words(), dense.dense_words(), "{what}: rebuilt chunks");
    let mut buf = compact.buf();
    for w in [0, compact.words / 2, compact.words - 1] {
        assert_eq!(compact.chunk_into(w, &mut buf), &dense.dense_words()[w * dense.z_cols..(w + 1) * dense.z_cols], "{what}: chunk {w}");
        for y in (0..dense.z_cols).step_by(3) {
            assert_eq!(compact.word(y, w), dense.word(y, w), "{what}: word ({y}, {w})");
        }
    }
    // A reader of stored columns reads in place; one with a rebuilt column reads the rebuilt chunk.
    let stored: Vec<usize> = (0..dense.z_cols).filter(|&y| compact.slot(y).is_some()).take(40).collect();
    let rebuilt: Vec<usize> = (0..dense.z_cols).filter(|&y| compact.slot(y).is_none()).take(40).collect();
    for cols in [stored, rebuilt] {
        let mut idx = cols.clone();
        let rd = compact.reader(&mut [&mut idx]);
        let mut b = rd.buf();
        for w in 0..compact.words {
            let cw = rd.chunk(w, &mut b);
            for (&i, &y) in idx.iter().zip(&cols) {
                assert_eq!(cw[i], dense.word(y, w), "{what}: reader column {y} chunk {w}");
            }
        }
    }
}

#[test]
fn compact_planes_read_as_the_dense_planes() {
    for (k, f) in fixtures().iter().enumerate() {
        let (planes, mplanes) = f.compact_planes();
        same_words(&f.planes, &planes, &format!("fixture {k} CPU planes"));
        if f.l != mtable::NO_TABLE {
            same_words(&f.mplanes, &mplanes, &format!("fixture {k} M planes"));
        }
    }
}

/// A rebuild plan or a chunk buffer works only on the planes that made it (or a clone of them):
/// those of other planes are refused, even of the same circuit and trace, so a mix-up panics
/// instead of rebuilding a different witness.
#[test]
fn plans_and_buffers_of_other_planes_are_refused() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let f = testkit::fixture_m(10, 5);
    assert!(f.l != mtable::NO_TABLE, "the fixture has M planes");
    let ((a, am), (b, _)) = (f.compact_planes(), f.compact_planes());
    let cols: Vec<usize> = (0..a.z_cols).filter(|&y| a.slot(y).is_none()).take(8).collect();
    let plan = a.plan(&cols);
    assert!(plan.is_some(), "compact planes have plans");
    let refused = |what: &str, read: &dyn Fn()| assert!(catch_unwind(AssertUnwindSafe(read)).is_err(), "{what} is refused");
    let c = a.clone();
    for p in [&a, &c] {
        let mut buf = a.buf();
        let cw = p.chunk_plan(1, plan.as_ref(), &mut buf);
        assert!(cols.iter().all(|&y| cw[y] == f.planes.word(y, 1)), "the planes' own plan and buffer, and a clone's");
    }
    refused("another planes' plan", &|| {
        b.chunk_plan(0, plan.as_ref(), &mut b.buf());
    });
    refused("another planes' buffer", &|| {
        b.chunk_plan(0, b.plan(&cols).as_ref(), &mut a.buf());
    });
    refused("another planes' buffer for a whole chunk", &|| {
        b.chunk_into(0, &mut a.buf());
    });
    refused("the CPU planes' plan on the M planes", &|| {
        am.chunk_plan(0, plan.as_ref(), &mut am.buf());
    });
    refused("a plan on dense planes", &|| {
        f.planes.chunk_plan(0, plan.as_ref(), &mut f.planes.buf());
    });
}

#[test]
fn frontend_proofs_from_compact_planes_are_byte_identical() {
    for (k, f) in fixtures().iter().enumerate() {
        let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
        let private = twist::ram::private_window(&init);
        let pm = twist::ram::public_memory(&init);
        let words = f.pack(&private);
        let public = f.public(&pm);
        let prove = |planes: &Planes, mplanes: &Planes| {
            let mut stages = f.stages(&private);
            stages.planes = planes;
            stages.mplanes = mplanes;
            let mut p = binary_jolt::protocol::jt::prover(b"compact-planes");
            frontend::prove(&mut p, &public, &frontend::Witness { stages, words: &words }).expect("proves");
            p.narg().to_vec()
        };
        let (planes, mplanes) = f.compact_planes();
        let (dense, compact) = (prove(&f.planes, &f.mplanes), prove(&planes, &mplanes));
        assert_eq!(dense, compact, "fixture {k}: proof bytes");
        let mut v = binary_jolt::protocol::jt::verifier(b"compact-planes", &compact);
        frontend::verify(&mut v, &public).expect("verifies");
        v.finish().expect("exact EOF");
    }
}
