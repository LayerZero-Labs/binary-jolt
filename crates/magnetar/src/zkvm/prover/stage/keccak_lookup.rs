//! Authenticate the input words of a CPU Keccak call against committed advice.
use crate::protocol::Result;
use crate::zkvm::prover::{
    types::{Pool, PublicJ, WitnessJ},
    ProverJ, VerifierJ,
};
pub fn prove(_tr: &mut impl ProverJ, _p: &PublicJ, _w: &WitnessJ, _pool: &mut Pool) -> Result<()> {
    #[cfg(feature = "pcs-flock")]
    if let Some(t) = super::super::keccak_shout::descriptor(_p)
        .filter(|t| t.module == super::super::modules::Module::KeccakShout)
    {
        return super::super::keccak_shout::lookup::prove(_tr, _p, _w, _pool, t);
    }
    Ok(())
}
pub fn verify(_tr: &mut impl VerifierJ, _p: &PublicJ, _pool: &mut Pool) -> Result<()> {
    #[cfg(feature = "pcs-flock")]
    if let Some(t) = super::super::keccak_shout::descriptor(_p)
        .filter(|t| t.module == super::super::modules::Module::KeccakShout)
    {
        return super::super::keccak_shout::lookup::verify(_tr, _p, _pool, t);
    }
    Ok(())
}

#[cfg(feature = "pcs-flock")]
pub(crate) use ports::*;
#[cfg(feature = "pcs-flock")]
mod ports {
    use crate::field::eq::{eq_table, eq_table_par, ByteTables};
    use crate::protocol::*;
    use crate::subprotocols::mosaic::slot_mosaic::{self, SlotLift};
    use crate::zkvm::{
        columns::roles,
        prover::{
            modules::Table,
            stage::shout::ShoutClaimJ,
            table::wvec::{w_offset, WFieldJ},
            types::{tag, Claims, Pool, ProgGroup, PublicJ},
        },
        witness::{transpose64, Planes},
    };
    use rayon::prelude::*;
    const TAG: &str = "keccak_lookup";

    pub(crate) fn bits_for_lookup(p: &PublicJ, t: Table, stride: usize) -> Vec<usize> {
        let c = &p.circuits.cpu;
        let start = c
            .blocks
            .iter()
            .find(|b| b.name == "virtual.rom0")
            .unwrap()
            .base
            + w_offset(WFieldJ::Wd, p.key.w_f + 1) as usize;
        let mut bits: Vec<_> = (start..start + 5).collect();
        bits.extend_from_slice(&c.segments[roles::RV2][stride..stride + t.log_entries as usize]);
        bits
    }
    pub(crate) fn port_words(planes: &Planes, cols: &[usize]) -> Vec<u64> {
        let mut idx = cols.to_vec();
        let rd = planes.reader(&mut [&mut idx]);
        let mut out = vec![0u64; planes.words * 64];
        out.par_chunks_mut(64).enumerate().for_each_init(
            || rd.buf(),
            |buf, (i, d)| {
                let chunk = rd.chunk(i, buf);
                let mut words = std::array::from_fn(|j| chunk[idx[j]]);
                transpose64(&mut words);
                d.copy_from_slice(&words);
            },
        );
        out
    }

    pub(crate) fn rom_claim(column: usize, r: &[K], value: K) -> ShoutClaimJ {
        ShoutClaimJ {
            group: ProgGroup::Rom0,
            eta: bits_point(column, 7),
            point: r.to_vec(),
            value,
        }
    }
    // The existing register Twist has a common Spartan point for the three ports.
    // Re-reduce those three claims and the lookup claims together. The fourth
    // port of the temporary concatenation is identically zero.
    const PORTS: [Segment; 3] = [Segment::Rv1, Segment::Rv2, Segment::Wv];
    fn register_queries(pool: &mut Pool) -> Result<(Vec<SlotLift>, Vec<Claim>)> {
        let mut queries = Vec::new();
        let mut store = Vec::new();
        for (by, c) in pool.take(&PORTS) {
            if by == tag::STORE {
                store.push(c);
                continue;
            }
            if by != tag::SPARTAN && by != TAG {
                return Err(Error::Reject("Keccak register claim source"));
            }
            let k = PORTS
                .iter()
                .position(|&s| c.poly == Poly::Virtual(s))
                .unwrap();
            queries.push(SlotLift {
                point: c.point,
                suffix: vec![k & 1 != 0, k & 2 != 0],
                value: c.value,
            });
        }
        Ok((queries, store))
    }
    fn return_registers(pool: &mut Pool, point: &[K], values: &[K], store: Vec<Claim>) {
        let claims = PORTS
            .into_iter()
            .zip(values)
            .map(|(seg, &value)| Claim {
                poly: Poly::Virtual(seg),
                point: point.to_vec(),
                value,
            })
            .collect();
        pool.push(
            tag::SPARTAN,
            Claims {
                claims,
                ..Default::default()
            },
        );
        pool.push(
            tag::STORE,
            Claims {
                claims: store,
                ..Default::default()
            },
        );
    }

    pub(crate) fn merge_registers_prove(
        tr: &mut impl ProverTr,
        pool: &mut Pool,
        ports: &[Vec<u64>; 3],
        n: usize,
    ) -> Result<()> {
        let (queries, store) = register_queries(pool)?;
        let mut words = Vec::with_capacity(2 << n);
        for col in ports {
            words.extend(
                col.chunks_exact(2)
                    .map(|w| u128::from(w[0]) | (u128::from(w[1]) << 64)),
            );
        }
        words.resize(2 << n, 0);
        let (point, _) = slot_mosaic::prove_words(tr, &words, n + 8, &queries)?;
        let bit = ByteTables::new(&eq_table(&point[..6]));
        let e = eq_table_par(&point[6..6 + n]);
        let vals = ports.each_ref().map(|words| {
            words
                .par_iter()
                .zip(&e)
                .map(|(w, &weight)| weight * bit.sum_bits(&[*w]))
                .reduce(zero, |a, b| a + b)
        });
        tr.send(&vals);
        return_registers(pool, &point[..6 + n], &vals, store);
        Ok(())
    }
    pub(crate) fn merge_registers_verify(
        tr: &mut impl VerifierTr,
        pool: &mut Pool,
        n: usize,
    ) -> Result<()> {
        let (queries, store) = register_queries(pool)?;
        let (point, value) = slot_mosaic::verify(tr, n + 8, &queries)?;
        let vals = tr.recv(3)?;
        if vals
            .iter()
            .zip(eq_table(&point[6 + n..]))
            .fold(zero(), |v, (&w, e)| v + w * e)
            != value
        {
            return Err(Error::Reject("Keccak register claim merge"));
        }
        return_registers(pool, &point[..6 + n], &vals, store);
        Ok(())
    }
}
