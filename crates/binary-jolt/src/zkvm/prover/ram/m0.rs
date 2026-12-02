//! The M0 terms of RAM Twist (J6.2): M~0_ν(r_k) = In + AdT + AdU + Img, each supplied by its owner
//! through [`M0Term`]: In here, AdU and AdT by J4c (`crate::zkvm::prover::advice`), Img by J4b2
//! (`crate::zkvm::prover::program_slot`). Frozen by the J4 skeleton.

use super::le_words;
use super::window::Window;
use crate::protocol::{zero, Error, Result, K};
use crate::subprotocols::twist::WordFold;
use crate::zkvm::prover::params::Refusal;
use crate::zkvm::prover::types::{Claims, PublicJ, WitnessJ};

/// One term of M0. At the end of RAM Twist's step 1 the prover sends, for each value point ν_q in order (ρ1_o, then
/// ρ2_o), every term's values in the order AdU, AdT, Img (J6.5's round-7 pin: U1, T1, I1, U2, T2, I2); the verifier
/// computes the term from them and their claims become Mosaic or slot claims.
pub trait M0Term: Sync {
    /// How many values the prover sends per value point (0 for a term the verifier evaluates itself, as In or Img
    /// in full-program mode).
    fn sent_per_point(&self) -> usize;
    /// Prover: the values to send at (ν, r_k), in order.
    fn prover_values(&self, nu: &[K], r_k: &[K]) -> Vec<K>;
    /// Both sides: the term at (ν, r_k) from the values sent (empty when none) and the claims those values become.
    fn term(&self, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)>;
}

/// A term by reference is the term (so a list can mix borrowed public terms and terms its owner built).
impl<T: M0Term + ?Sized> M0Term for &T {
    fn sent_per_point(&self) -> usize {
        (**self).sent_per_point()
    }
    fn prover_values(&self, nu: &[K], r_k: &[K]) -> Vec<K> {
        (**self).prover_values(nu, r_k)
    }
    fn term(&self, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)> {
        (**self).term(nu, r_k, sent)
    }
}

/// M0's terms as one side uses them, in J6.5's order: In, then AdU and AdT when present, then Img.
pub type Terms<'a> = Vec<Box<dyn M0Term + 'a>>;

/// The verifier's M0 terms: from [`PublicJ`] alone, holding no witness data. In is RAM's, AdU and AdT
/// ([`crate::zkvm::prover::advice::AdvicePublic::verifier_terms`]), Img the program slot's
/// ([`crate::zkvm::prover::program_slot::ProgramPublic::verifier_term`], with Img′ in full mode).
pub fn verifier_terms<'a>(p: &PublicJ<'a>) -> Result<Terms<'a>> {
    let mut terms: Terms<'a> = vec![Box::new(&p.ram.input)];
    terms.extend(p.advice.verifier_terms());
    terms.push(p.program.verifier_term()?);
    Ok(terms)
}

/// The prover's M0 terms: each owner builds its terms from its public part and its witness part, so
/// `prover_values` reads the witness there (U's and T's words, Img′), never through [`PublicJ`], whose terms are the
/// verifier's and hold none. In is the public term (it sends nothing); AdU and AdT come from
/// [`crate::zkvm::prover::advice::AdviceWitness::prover_terms`], Img from
/// [`crate::zkvm::prover::program_slot::ProgramWitness::prover_term`]. The list matches [`verifier_terms`] term by term: the
/// same length, order and `sent_per_point`, and a `term` that agrees with the verifier's. A part not implemented yet
/// fails closed (`Error::Witness`), never by a panic.
pub fn prover_terms<'a>(p: &PublicJ<'a>, w: &WitnessJ<'a>) -> Result<Terms<'a>> {
    let mut terms: Terms<'a> = vec![Box::new(&p.ram.input)];
    terms.extend(w.advice.prover_terms(p.advice)?);
    terms.push(w.program.prover_term(p.program)?);
    Ok(terms)
}

/// The input term In (J6.2): the statement's input bytes, zero-padded to s_in, at window indices from k_in.
/// `words` holds ⌈len/8⌉ little-endian words; the padding words up to s_in/8 are zero and add nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputTerm {
    pub k_in: u64,
    pub words: Vec<u64>,
}

impl InputTerm {
    /// The input term of a window and the statement's input bytes. Refused when the bytes exceed the input region
    /// s_in = 8·(k_out - k_in); J14 S3's bound by the raw max_input_size is the statement admission's.
    pub fn new(w: &Window, inputs: &[u8]) -> std::result::Result<InputTerm, Refusal> {
        let s_in = 8 * (w.k_out - w.k_in);
        if inputs.len() as u64 > s_in {
            return Err(Refusal { row: "S3", why: format!("{} input bytes exceed s_in = {s_in}", inputs.len()) });
        }
        Ok(InputTerm { k_in: w.k_in, words: le_words(inputs) })
    }

    /// In_ν(r_k) = Σ_j eq(r_k, k_in + j)·fold_ν(word j), O(words + L) for the eq run and 8 lookups per word.
    pub fn eval(&self, nu: &[K], r_k: &[K]) -> K {
        let fold = WordFold::at(nu);
        super::eq_run(r_k, self.k_in, self.words.len()).iter().zip(&self.words).fold(zero(), |acc, (&e, &w)| acc + e * fold.fold(w))
    }
}

impl M0Term for InputTerm {
    fn sent_per_point(&self) -> usize {
        0
    }
    fn prover_values(&self, _nu: &[K], _r_k: &[K]) -> Vec<K> {
        Vec::new()
    }
    fn term(&self, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)> {
        if !sent.is_empty() {
            return Err(Error::Reject("M0 input term: no values are sent"));
        }
        if r_k.len() >= 64 || (self.k_in + self.words.len() as u64) > 1u64 << r_k.len() {
            return Err(Error::Reject("M0 input term: the input region is outside the window"));
        }
        Ok((self.eval(nu, r_k), Claims::default()))
    }
}
