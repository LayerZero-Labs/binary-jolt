//! The test-only dishonest prover ([`lie`]) and verification record ([`verdict`]), and where the backend consults
//! them ([`lying`]: false in every build but the tests').

/// Test-only dishonest provers: what `send_commitment` and `open` skip or falsify, so the verifier is shown proofs an
/// honest prover refuses to write.
#[cfg(test)]
pub(crate) mod lie {
    use std::cell::Cell;
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Lie {
        None,
        /// Open a claim whose value is false for the committed words.
        FalseClaim,
        /// Send t~(z) + 1 as a per-proof slot's OOD answer and open that false OOD claim.
        OodAnswer,
        /// Put t~(z) + 1 into a precommitment (a lying provider) and open that false OOD claim.
        PreOodAnswer,
        /// Pass every precommitment through `check_precommitment`: what a prover without that check writes, for the
        /// verifier's tests.
        UncheckedPrecommitment,
    }
    thread_local! {
        static LIE: Cell<Lie> = const { Cell::new(Lie::None) };
    }
    pub fn set(lie: Lie) {
        LIE.with(|l| l.set(lie));
    }
    pub fn get() -> Lie {
        LIE.with(|l| l.get())
    }
}

/// Where a prover consults [`lie`]: false in every build but the tests'.
#[derive(Clone, Copy, Debug)]
pub(super) enum Hook {
    /// `open` skips its check of the claim's value.
    Claim,
    /// `send_commitment` adds one to a per-proof slot's OOD answer.
    PerProofOod,
    /// `commit` adds one to a precommitment's OOD answer.
    PreOod,
    /// `open` skips its check of the OOD answer.
    OodCheck,
    /// `check_precommitment` passes every precommitment.
    PreCheck,
}

#[inline]
pub(super) fn lying(_hook: Hook) -> bool {
    #[cfg(test)]
    return match _hook {
        Hook::Claim => lie::get() == lie::Lie::FalseClaim,
        Hook::PerProofOod => lie::get() == lie::Lie::OodAnswer,
        Hook::PreOod => lie::get() == lie::Lie::PreOodAnswer,
        Hook::OodCheck => matches!(lie::get(), lie::Lie::OodAnswer | lie::Lie::PreOodAnswer),
        Hook::PreCheck => lie::get() == lie::Lie::UncheckedPrecommitment,
    };
    #[cfg(not(test))]
    false
}

/// Test-only: how the last slot verification ended, and the tape it read (the T1 port classifies each tampering).
#[cfg(test)]
pub(crate) mod verdict {
    use std::cell::RefCell;
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Verdict {
        /// An observation of the proof object differs from its absorbed message (or the draws ran out of order).
        TapeMismatch,
        /// Plonky3's verifier refused with the tape consistent so far (a Merkle path, an opened row, a final check).
        Library,
        Panic,
        /// Accepted by Plonky3 with tape left over.
        TapeLeft,
        Accepted,
    }
    /// What the thread's verifications recorded since the last [`take`].
    struct Record {
        verdict: Option<Verdict>,
        tapes: Vec<super::super::transport::Tape>,
    }
    thread_local! {
        static LAST: RefCell<Record> = const { RefCell::new(Record { verdict: None, tapes: Vec::new() }) };
    }
    pub fn set(v: Verdict) {
        LAST.with(|l| l.borrow_mut().verdict = Some(v));
    }
    pub fn tape(t: &super::super::transport::Tape) {
        LAST.with(|l| l.borrow_mut().tapes.push(t.clone()));
    }
    /// The last verdict and every tape read since the last take (a tape cut short where its replay failed).
    pub fn take() -> (Option<Verdict>, Vec<super::super::transport::Tape>) {
        let record = LAST.with(|l| l.replace(Record { verdict: None, tapes: Vec::new() }));
        (record.verdict, record.tapes)
    }
}
