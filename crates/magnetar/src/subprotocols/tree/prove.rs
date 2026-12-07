//! The prover of a lockstep batch of trees: per layer the i rounds from address histograms, the u rounds from
//! the children values at the addresses, then the children values and the leaf openings.

use super::*;

/// One tree's state inside a layer.
pub(super) struct TreeLayer {
    /// Per-cycle addresses; empty once the pair indices hold all a batch of small alphabets needs.
    pub(super) addr: Vec<u32>,
    /// Small alphabets: the address pairs of the cycle pairs (see [`Pairs`]).
    pub(super) pairs: Option<Pairs>,
    pub(super) rho: Vec<K>,
    pub(super) d: usize,
    /// eq point (r_i || r_u) and claim of this tree's layer.
    pub(super) point: Vec<K>,
    pub(super) claim: K,
}

impl TreeLayer {
    /// Pair index of cycle pair j (small alphabets).
    #[inline]
    pub(super) fn pair(&self, j: usize) -> usize {
        self.pairs.as_ref().expect("small alphabet").ids()[j] as usize
    }

    /// Small alphabet: pair histograms and two streamed u rounds.
    pub(super) fn small(&self) -> bool {
        self.pairs.is_some()
    }
}

/// The u-round tables of a layer as a `ProductBatch` (degree 3) from `fill`. On x86-64 (memory
/// bandwidth bound) with m >= 2 the first rounds ([`stored_depth`] of them) run here on the
/// transcript, their challenges appended to `r_pre`, and the tables are stored only bound to them
/// (`produce_bound`: the fills are lookups, cheaper than writing and rereading the full tables);
/// elsewhere `produce`.
/// Padding-aware: the positions `tail` hold the planes' tail row (their tables are not stored, and
/// a tail always takes the bound path, which proves the same bytes).
#[allow(clippy::too_many_arguments)]
fn produce_rows<P: ProverTr, F>(tr: &mut P, r_pre: &mut Vec<K>, width: usize, m: usize, insts: Vec<crate::subprotocols::sumcheck::ProductInst>, round: usize, bufs: (Vec<u128>, Vec<u128>), fill: F, tail: std::ops::Range<usize>, kind: Tables) -> Result<crate::subprotocols::sumcheck::ProductBatch>
where
    F: Fn(usize, &mut [u128]) + Sync,
{
    if m >= 2 && (cfg!(target_arch = "x86_64") || !tail.is_empty()) {
        let depth = stored_depth(m, kind);
        let (b, r) = crate::subprotocols::sumcheck::ProductBatch::produce_bound(width, m, insts, round, bufs, fill, tr, G_ROUND, tail, depth)?;
        r_pre.extend(r);
        return Ok(b);
    }
    Ok(crate::subprotocols::sumcheck::ProductBatch::produce(width, m, insts, round, bufs, fill, tail))
}

/// Which tables [`stored_depth`] is for.
#[derive(Clone, Copy)]
pub(super) enum Tables {
    /// A layer's u-round tables from pair lookups (small alphabets).
    Small,
    /// A layer's u-round tables from children-value lookups on the addresses.
    Wide,
    /// The merge's RA table.
    Merge,
    /// The layers of a weighted tree ([`prove_weighted`](super::prove_weighted), Trees M).
    Weighted,
}

/// The bound challenges before tables over 2^m positions are stored (`produce_bound`'s depth, clamped to 1 ..= m - 1).
/// Every extra challenge is one more pass of lookups over the cycles and halves the stored tables, which every later
/// round reads and folds: the passes are memory bound, so the depth trades table traffic for lookups. Pair lookups
/// (small alphabets: 2-byte pair indices into tables that fit the caches) are the cheapest and go to 3; the children
/// values of wide alphabets and the merge's RA values, at 2. A weighted tree's layers stay at 1: there the extra
/// lookup pass measured slower than the traffic it saves. MAGNETAR_TREE_DEPTH overrides it for experiments (one
/// depth, or "small,wide,merge,weighted"). The proof bytes do not depend on it.
pub(super) fn stored_depth(m: usize, kind: Tables) -> usize {
    static ENV: std::sync::OnceLock<Option<[usize; 4]>> = std::sync::OnceLock::new();
    let knob = *ENV.get_or_init(|| {
        let v: Vec<usize> = std::env::var("MAGNETAR_TREE_DEPTH").ok()?.split(',').map(|x| x.trim().parse().ok()).collect::<Option<_>>()?;
        match v[..] {
            [d] => Some([d; 4]),
            [s, w, g, t] => Some([s, w, g, t]),
            _ => None,
        }
    });
    knob.unwrap_or([3, 2, 2, 1])[kind as usize].clamp(1, m - 1)
}

/// Prove the layers in lockstep, sending each shared leaf value once.
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_with_leaves<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claims: &[EqAddrClaim], addrs: Option<Vec<Vec<u32>>>, root: Option<&RootWeight>) -> Result<Vec<Claim>> {
    // Lockstep (README 5.9.1): trees of different depths, deepest first; equal depths are one tree group.
    let (dds, n) = check_lockstep(claims)?;
    let dd_log = dds[0];
    assert!(root.is_none() || claims.len() == 1, "a general root weight is for one tree");
    let _group = crate::runtime::measure::span(match dd_log { 1 => "treegroup.D2", 2 => "treegroup.D4", 3 => "treegroup.D8", 4 => "treegroup.D16", _ => "treegroup.D32" });
    assert_eq!(planes.words * 64, 1usize << n);
    // Padding-aware: the planes' tail chunks hold one address per tree. In cycle pairs (the first
    // u round, the r0-bound tables) and in cycle quadruples (the small alphabets' second round and
    // their (r0, r1)-bound tables).
    let tail = planes.tail_chunks();
    let tails = Tails { pairs: 32 * tail.start..32 * tail.end, quads: 16 * tail.start..16 * tail.end };
    let sparse: Vec<_> = claims.iter().map(|c| if root.is_none() {
        super::sparse_cycles::SparseCycles::from_planes(planes, &c.bits)
    } else { None }).collect();
    let mut trees = if sparse.iter().any(Option::is_some) {
        let mut supplied = addrs.map(Vec::into_iter);
        claims
            .iter()
            .zip(&sparse)
            .map(|(c, s)| {
                let addr = supplied
                    .as_mut()
                    .map(|a| vec![a.next().expect("one address table per claim")]);
                if s.is_some() {
                    TreeLayer {
                        addr: Vec::new(),
                        pairs: None,
                        rho: c.rho.clone(),
                        d: c.bits.len(),
                        point: c.point.clone(),
                        claim: c.value,
                    }
                } else {
                    tree_layers(planes, std::slice::from_ref(c), addr, true)
                        .pop()
                        .expect("one tree")
                }
            })
            .collect()
    } else {
        tree_layers(planes, claims, addrs, root.is_none())
    };
    let grouped = address_groups(&trees, claims, &dds);
    let mut bufs: (Vec<u128>, Vec<u128>) = (Vec::new(), Vec::new());
    let mut out = Vec::new();
    for s_step in 0..dd_log {
        // The trees that finished at the previous step open their leaves first (right after their last σ).
        let done = finished(&dds, s_step);
        if !done.is_empty() {
            open_leaves(tr, planes, map, &trees[done.clone()], &claims[done.clone()], s_step, &mut out);
        }
        // Every active tree (a prefix) is s_step layers below its root: s_step index variables, n cycle variables.
        let trees = &mut trees[..done.start];
        // Children width (address bits per child gate) of every tree.
        let cw: Vec<usize> = dds[..done.start].iter().map(|&d| 1usize << (d - s_step - 1)).collect();
        tr.grind(0);
        let gamma = tr.challenges(trees.len());
        // Gate tables of the children (layer l - 1); the 16-bit children of a 32-leaf root are
        // handled as byte factors instead.
        let child_tabs: Vec<Vec<Vec<K>>> = trees.iter().zip(&cw).map(|(tl, &w)| if w <= 8 { gate_tables(&tl.rho, tl.d, w.trailing_zeros() as usize) } else { vec![Vec::new(); 2 << s_step] }).collect();
        if let (Some(w), 0) = (root, s_step) {
            weighted_root_layer(tr, &mut trees[0], &child_tabs[0], cw[0], w, gamma[0], n)?;
            continue;
        }
        let layer = Layer { trees, ivars: s_step, n, tails: &tails, cw, child_tabs, weighted: root.is_some() };
        let (msg, r_pre) = layer.prove(tr, &gamma, &grouped, &mut bufs, &sparse[..trees.len()])?;
        // Children values: left/right at (r'_i, r'_u).
        tr.send(&msg);
        tr.grind(G_SIGMA);
        let sigma = tr.challenges(trees.len());
        for (j, tl) in trees.iter_mut().enumerate() {
            tl.claim = (one() + sigma[j]) * msg[2 * j] + sigma[j] * msg[2 * j + 1];
            tl.point = std::iter::once(sigma[j]).chain(r_pre.iter().copied()).collect();
        }
    }
    // The deepest trees finish at the last step.
    let done = finished(&dds, dd_log);
    open_leaves(tr, planes, map, &trees[done.clone()], &claims[done.clone()], dd_log, &mut out);
    for tl in trees {
        crate::runtime::pool::give(tl.addr);
        if let Some(pairs) = tl.pairs {
            crate::runtime::pool::drop_in_background(pairs.into_ids());
        }
    }
    Ok(out)
}

/// The planes' tail positions in cycle pairs and in cycle quadruples.
struct Tails {
    pairs: std::ops::Range<usize>,
    quads: std::ops::Range<usize>,
}

/// Every tree's addresses (gathered unless the caller has them) and, for small alphabets, its address pairs. When every
/// tree's alphabet is small and `release` (no general root weight, whose layer reads the addresses), the pair indices
/// are all the layers read: the addresses are released, or with alphabets of at most RAW_PAIR_BITS bits never
/// gathered (the pairs come from the planes).
fn tree_layers(planes: &Planes, claims: &[EqAddrClaim], addrs: Option<Vec<Vec<u32>>>, release: bool) -> Vec<TreeLayer> {
    if addrs.is_none() && release && claims.iter().all(|c| c.bits.len() <= RAW_PAIR_BITS) {
        let _sp = crate::runtime::measure::span("tree.pairs");
        let keys = pair_keys_all(planes, &claims.iter().map(|c| &c.bits[..]).collect::<Vec<_>>());
        let pairs: Vec<Option<Pairs>> = keys.into_iter().zip(claims).map(|(k, c)| Pairs::from_keys(k, c.bits.len())).collect();
        if pairs.iter().all(Option::is_some) {
            return claims
                .iter()
                .zip(pairs)
                .map(|(c, pairs)| TreeLayer { addr: Vec::new(), pairs, rho: c.rho.clone(), d: c.bits.len(), point: c.point.clone(), claim: c.value })
                .collect();
        }
    }
    let sp = crate::runtime::measure::span("tree.addresses");
    let addrs: Vec<Vec<u32>> = addrs.unwrap_or_else(|| addresses_all(planes, &claims.iter().map(|c| &c.bits[..]).collect::<Vec<_>>()));
    let mut trees: Vec<TreeLayer> = claims
        .iter()
        .zip(addrs)
        .map(|(c, addr)| TreeLayer { addr, pairs: None, rho: c.rho.clone(), d: c.bits.len(), point: c.point.clone(), claim: c.value })
        .collect();
    drop(sp);
    let _sp = crate::runtime::measure::span("tree.pairs");
    for tl in trees.iter_mut() {
        tl.pairs = Pairs::new(&tl.addr, tl.d);
    }
    if release && trees.iter().all(|tl| tl.small()) {
        for tl in trees.iter_mut() {
            crate::runtime::pool::give(std::mem::take(&mut tl.addr));
        }
    }
    trees
}

/// Large alphabets: cycles grouped by address once, for the i rounds of every layer below the root; trees on the
/// same bits share their groups. Only the large alphabets are grouped (a lockstep batch mixes alphabets; the others
/// take address histograms).
fn address_groups(trees: &[TreeLayer], claims: &[EqAddrClaim], dds: &[usize]) -> Vec<Option<std::sync::Arc<AddrGroups>>> {
    let _sp = crate::runtime::measure::span("tree.groups");
    let mut g: Vec<Option<std::sync::Arc<AddrGroups>>> = Vec::with_capacity(trees.len());
    for (i, tl) in trees.iter().enumerate() {
        let large = dds[i] > 1 && tl.pairs.is_none() && !tl.addr.is_empty() && tl.d > HIST_BITS;
        let same = (0..i).find(|&k| g[k].is_some() && claims[k].bits == claims[i].bits);
        g.push(large.then(|| same.map_or_else(|| std::sync::Arc::new(AddrGroups::new(&tl.addr)), |k| g[k].clone().unwrap())));
    }
    g
}

/// R6: the root layer with the general row weight `w` (one tree, no i rounds), its children values sent and the
/// tree's claim moved to the next layer.
fn weighted_root_layer<P: ProverTr>(tr: &mut P, tl: &mut TreeLayer, child_tabs: &[Vec<K>], cw: usize, w: &RootWeight, gamma: K, n: usize) -> Result<()> {
    let _sp = crate::runtime::measure::span("tree.wroot");
    let vals = ChildValues::new(&tl.rho, tl.d, child_tabs, &[one()], cw);
    let (r_u, lr) = weighted_root(tr, &tl.addr, &vals, &w.table(n, gamma), gamma * tl.claim)?;
    tr.send(&lr);
    tr.grind(G_SIGMA);
    let sigma = tr.challenges(1)[0];
    tl.claim = (one() + sigma) * lr[0] + sigma * lr[1];
    tl.point = std::iter::once(sigma).chain(r_u).collect();
    Ok(())
}

/// One layer of the active trees (`ivars` = index variables below their roots, n cycle variables): one instance per
/// tree over (i, u), whose tables are the tree's children (2 ti, 2 ti + 1) at the addresses.
struct Layer<'a> {
    trees: &'a [TreeLayer],
    ivars: usize,
    n: usize,
    tails: &'a Tails,
    /// Children width of every tree.
    cw: Vec<usize>,
    child_tabs: Vec<Vec<Vec<K>>>,
    /// The layer belongs to a weighted tree (its tables are [`Tables::Weighted`]).
    weighted: bool,
}

impl Layer<'_> {
    /// The layer's sumcheck: the i rounds, the first u round (and for small alphabets the second), the batched u
    /// rounds. Returns the children values at the end point and the point (r'_i || r'_u).
    fn prove<P: ProverTr>(
        &self,
        tr: &mut P,
        gamma: &[K],
        grouped: &[Option<std::sync::Arc<AddrGroups>>],
        bufs: &mut (Vec<u128>, Vec<u128>),
        sparse: &[Option<super::sparse_cycles::SparseCycles>],
    ) -> Result<(Vec<K>, Vec<K>)> {
        let (trees, ivars) = (self.trees, self.ivars);
        let sp = crate::runtime::measure::span("tree.irounds");
        let small = trees.iter().all(|tl| tl.small());
        // Individually built pair-coded trees release their raw addresses. If the last
        // indexed tree finishes, a mixed-width layer must still dispatch per tree.
        let per_tree = sparse.iter().any(Option::is_some) || (!small && trees.iter().any(|tl| tl.addr.is_empty()));
        let hists = if per_tree {
            Some(
                trees
                    .iter()
                    .zip(sparse)
                    .zip(grouped)
                    .map(|((tl, s), group)| {
                        if let Some(s) = s {
                            return s.histogram(&tl.point[ivars..]);
                        }
                        if let Some(group) = group {
                            return group.hist(&tl.point[ivars..]);
                        }
                        addr_hists(
                            std::slice::from_ref(tl),
                            ivars,
                            tl.small(),
                            &self.tails.pairs,
                        )
                        .pop()
                        .expect("one histogram")
                    })
                    .collect(),
            )
        } else {
            self.hists(grouped, small)
        };
        let mut insts: Vec<crate::subprotocols::sumcheck::ProductInst> = trees
            .iter()
            .enumerate()
            .map(|(ti, tl)| crate::subprotocols::sumcheck::ProductInst { tau: tl.point.clone(), coef: gamma[ti], claim: tl.claim, pi: one(), prods: vec![(2 * ti, 2 * ti + 1)], lin: vec![] })
            .collect();
        let mut r_pre: Vec<K> = Vec::with_capacity(ivars + self.n);
        for j in 0..ivars {
            let q = self.i_round(hists.as_deref().expect("histograms for the i rounds"), &r_pre, j);
            r_pre.push(gruen_round(tr, &mut insts, j, &q, G_ROUND)?);
        }
        drop(sp);
        let sp = crate::runtime::measure::span("tree.uround0");
        // --- bind i: L(u) = sum_i eq(r'_i, i) V(2i, u) and R alike, as lookups on the address.
        let e = eq_table(&r_pre);
        let vals: Vec<ChildValues> = trees.iter().enumerate().map(|(ti, tl)| ChildValues::new(&tl.rho, tl.d, &self.child_tabs[ti], &e, self.cw[ti])).collect();
        if per_tree {
            let hists = hists.as_deref().expect("one histogram per tree");
            let msg = super::sparse_cycles::rounds(
                tr,
                trees,
                sparse,
                hists,
                &vals,
                insts,
                &mut r_pre,
                bufs,
                &self.tails.pairs,
            )?;
            return Ok((msg, r_pre));
        }
        // First u round: from the pair histograms, or streamed from the addresses.
        let q = match (&hists, small) {
            (Some(h), true) => self.u_round0_pairs(h, &vals),
            _ => self.u_round0_streamed(&vals, &insts),
        };
        let r0 = gruen_round(tr, &mut insts, ivars, &q, G_ROUND)?;
        r_pre.push(r0);
        // Small alphabets: (L, R) bound to r0 as one table over the pairs.
        let folded: Vec<Vec<[u128; 2]>> = if small { self.pair_tables(&vals, r0) } else { Vec::new() };
        drop(sp);
        let _sp = crate::runtime::measure::span("tree.urounds");
        let mut batch = if small && self.n >= 3 {
            self.small_tables(tr, &folded, insts, &mut r_pre, std::mem::take(bufs))?
        } else {
            self.wide_tables(tr, &vals, &folded, small, r0, insts, &mut r_pre, std::mem::take(bufs))?
        };
        r_pre.extend(batch.prove_rounds(tr, G_ROUND)?);
        let msg = batch.finals();
        debug_assert!(batch.insts.iter().enumerate().all(|(ti, i)| i.claim == i.pi * msg[2 * ti] * msg[2 * ti + 1]));
        *bufs = batch.into_buffers();
        Ok((msg, r_pre))
    }

    /// Eq-weighted address histograms at the layer's cycle point: every i round and, for small alphabets, the first
    /// u round are then sums over addresses instead of passes over cycles. Per tree: the grouped (large) alphabets'
    /// histograms from their groups, the others' from address passes (one per run of consecutive trees).
    fn hists(&self, grouped: &[Option<std::sync::Arc<AddrGroups>>], small: bool) -> Option<Vec<AddrHist>> {
        let (trees, ivars) = (self.trees, self.ivars);
        let _sp = crate::runtime::measure::span("tree.ihist");
        (small || ivars > 0).then(|| {
            let mut hs: Vec<Option<AddrHist>> = (0..trees.len()).map(|ti| grouped[ti].as_ref().filter(|_| ivars > 0).map(|g| g.hist(&trees[ti].point[ivars..]))).collect();
            let mut ti = 0;
            while ti < trees.len() {
                if hs[ti].is_some() {
                    ti += 1;
                    continue;
                }
                let start = ti;
                while ti < trees.len() && hs[ti].is_none() {
                    ti += 1;
                }
                for (h, v) in hs[start..ti].iter_mut().zip(addr_hists(&trees[start..ti], ivars, small, &self.tails.pairs)) {
                    *h = Some(v);
                }
            }
            hs.into_iter().map(|h| h.expect("a histogram per tree")).collect()
        })
    }

    /// Every tree's (q(0), q_inf) of i round j, as sums over its address histogram.
    fn i_round(&self, hists: &[AddrHist], r_pre: &[K], j: usize) -> Vec<K> {
        let mut q = Vec::with_capacity(2 * self.trees.len());
        for (ti, tl) in self.trees.iter().enumerate() {
            let bs = i_round_slots(tl, &self.child_tabs[ti], r_pre, j, self.ivars, self.cw[ti]);
            let nrest = 1usize << (self.ivars - 1 - j);
            let _sps = crate::runtime::measure::span("tree.isum");
            #[cfg(not(zmm))]
            let (q0, qi) = hists[ti].sum2(|a| i_round_value(&bs, a, nrest));
            #[cfg(zmm)]
            let (q0, qi) = hists[ti].isum(&bs, nrest);
            q.extend([q0, qi]);
        }
        q
    }

    /// The first u round of small alphabets, from the pair histograms.
    fn u_round0_pairs(&self, hists: &[AddrHist], vals: &[ChildValues]) -> Vec<K> {
        self.trees
            .iter()
            .zip(hists)
            .zip(vals)
            .flat_map(|((tl, hh), v)| {
                let pr = tl.pairs.as_ref().unwrap();
                let lr: Vec<(K, K)> = (0..pr.slot_count()).map(|s| v.at(pr.addr_of(s))).collect();
                let pair = hh.pair.as_ref().unwrap();
                let (mut q0, mut qi) = (zero(), zero());
                for (p, &w) in pair.iter().enumerate() {
                    let (s0, s1) = pr.slots(p);
                    let ((l0, r0), (l1, r1)) = (lr[s0], lr[s1]);
                    q0 += w * (l0 * r0);
                    qi += w * ((l0 + l1) * (r0 + r1));
                }
                [q0, qi]
            })
            .collect()
    }

    /// The first u round streamed from the addresses.
    fn u_round0_streamed(&self, vals: &[ChildValues], insts: &[crate::subprotocols::sumcheck::ProductInst]) -> Vec<K> {
        let (trees, nt) = (self.trees, self.trees.len());
        let rests: Vec<&[K]> = insts.iter().map(|i| &i.tau[self.ivars + 1..]).collect();
        // L R at address 0 (every cycle without a memory access), per tree.
        let at0: Vec<K> = vals.iter().map(|v| v.at(0)).map(|(l, r)| l * r).collect();
        let fill = |j0: usize, _: &mut [u128], out: &mut [K]| {
            for (k, row) in out.chunks_exact_mut(2 * nt).enumerate() {
                let j = j0 + k;
                for (ti, (tl, v)) in trees.iter().zip(vals).enumerate() {
                    // Equal addresses: one lookup (none at address 0), and the pair's
                    // differences vanish.
                    let (a0, a1) = (tl.addr[2 * j], tl.addr[2 * j + 1]);
                    if a0 == a1 {
                        row[2 * ti] = if a0 == 0 {
                            at0[ti]
                        } else {
                            let (l, r) = v.at(a0);
                            l * r
                        };
                        row[2 * ti + 1] = zero();
                    } else {
                        let ((l0, rr0), (l1, rr1)) = (v.at(a0), v.at(a1));
                        row[2 * ti] = l0 * rr0;
                        row[2 * ti + 1] = (l0 + l1) * (rr0 + rr1);
                    }
                }
            }
        };
        tail_eq_pass(&rests, 2, 1 << (self.n - 1), &self.tails.pairs, fill)
    }

    /// Small alphabets: (L, R) bound to r0 as one table over each tree's pairs.
    fn pair_tables(&self, vals: &[ChildValues], r0: K) -> Vec<Vec<[u128; 2]>> {
        self.trees
            .iter()
            .zip(vals)
            .map(|(tl, v)| {
                let pr = tl.pairs.as_ref().unwrap();
                let lr: Vec<(K, K)> = (0..pr.slot_count()).map(|s| v.at(pr.addr_of(s))).collect();
                (0..pr.count())
                    .map(|p| {
                        let (s0, s1) = pr.slots(p);
                        let ((l0, rr0), (l1, rr1)) = (lr[s0], lr[s1]);
                        [(l0 + r0 * (l0 + l1)).to_raw(), (rr0 + r0 * (rr0 + rr1)).to_raw()]
                    })
                    .collect()
            })
            .collect()
    }

    /// Small alphabets with n >= 3: the second u round streams from the addresses as well (one pair lookup per
    /// position), and the tables are stored bound at (r0, r1), a quarter of the cycles: half the writes and one fold
    /// pass fewer. (For wide alphabets the extra lookup pass costs more than it saves.)
    fn small_tables<P: ProverTr>(&self, tr: &mut P, folded: &[Vec<[u128; 2]>], mut insts: Vec<crate::subprotocols::sumcheck::ProductInst>, r_pre: &mut Vec<K>, bufs: (Vec<u128>, Vec<u128>)) -> Result<crate::subprotocols::sumcheck::ProductBatch> {
        let (trees, nt, n) = (self.trees, self.trees.len(), self.n);
        let at_r0 = |tl: &TreeLayer, f: &[[u128; 2]], i: usize| -> (K, K) {
            let [l, r] = f[tl.pair(i)];
            (K::from_raw(l), K::from_raw(r))
        };
        let sp = crate::runtime::measure::span("tree.uround1");
        let rests: Vec<&[K]> = insts.iter().map(|i| &i.tau[self.ivars + 2..]).collect();
        let fill = |j0: usize, _: &mut [u128], out: &mut [K]| {
            for (k, row) in out.chunks_exact_mut(2 * nt).enumerate() {
                let j = j0 + k;
                for (ti, (tl, f)) in trees.iter().zip(folded).enumerate() {
                    let ((l0, rr0), (l1, rr1)) = (at_r0(tl, f, 2 * j), at_r0(tl, f, 2 * j + 1));
                    row[2 * ti] = l0 * rr0;
                    row[2 * ti + 1] = (l0 + l1) * (rr0 + rr1);
                }
            }
        };
        let q = tail_eq_pass(&rests, 2, 1 << (n - 2), &self.tails.quads, fill);
        let r1 = gruen_round(tr, &mut insts, self.ivars + 1, &q, G_ROUND)?;
        r_pre.push(r1);
        drop(sp);
        // L(r0, r1) = (1 + r1) L(r0)(2p) + r1 L(r0)(2p + 1): the pair tables scaled by both
        // weights, one lookup in each per position.
        let scaled: Vec<[Vec<[u128; 2]>; 2]> =
            folded.iter().map(|f| [one() + r1, r1].map(|s| f.iter().map(|&[l, r]| [(s * K::from_raw(l)).to_raw(), (s * K::from_raw(r)).to_raw()]).collect())).collect();
        produce_rows(tr, r_pre, 2 * nt, n - 2, insts, self.ivars + 2, bufs, |p0, rows| {
            for (k, row) in rows.chunks_exact_mut(2 * nt).enumerate() {
                let p = p0 + k;
                for (ti, (tl, [s0, s1])) in trees.iter().zip(&scaled).enumerate() {
                    let (x, y) = (s0[tl.pair(2 * p)], s1[tl.pair(2 * p + 1)]);
                    row[2 * ti] = x[0] ^ y[0];
                    row[2 * ti + 1] = x[1] ^ y[1];
                }
            }
        }, self.tails.quads.clone(), self.tables(Tables::Small))
    }

    /// The depth class of this layer's tables: `kind`, or [`Tables::Weighted`] in a weighted tree.
    fn tables(&self, kind: Tables) -> Tables {
        if self.weighted { Tables::Weighted } else { kind }
    }

    /// The u-round tables bound to r0, stored over cycle pairs: small alphabets from their pair tables (`folded`),
    /// the others as L(r0) = ((1 + r0) L)(a0) + (r0 L)(a1) from scaled children values, without products.
    #[allow(clippy::too_many_arguments)]
    fn wide_tables<P: ProverTr>(&self, tr: &mut P, vals: &[ChildValues], folded: &[Vec<[u128; 2]>], small: bool, r0: K, insts: Vec<crate::subprotocols::sumcheck::ProductInst>, r_pre: &mut Vec<K>, bufs: (Vec<u128>, Vec<u128>)) -> Result<crate::subprotocols::sumcheck::ProductBatch> {
        let (trees, nt) = (self.trees, self.trees.len());
        let bound: Vec<(ChildValues, ChildValues)> = if small { Vec::new() } else { vals.iter().map(|v| (v.scaled(one() + r0), v.scaled(r0))).collect() };
        // (L, R) at address 0, raw.
        let at0: Vec<[u128; 2]> = vals.iter().map(|v| v.at(0)).map(|(l, r)| [l.to_raw(), r.to_raw()]).collect();
        produce_rows(tr, r_pre, 2 * nt, self.n - 1, insts, self.ivars + 1, bufs, |p0, rows| {
            for (k, row) in rows.chunks_exact_mut(2 * nt).enumerate() {
                let i = p0 + k;
                for (ti, tl) in trees.iter().enumerate() {
                    if small {
                        row[2 * ti..2 * ti + 2].copy_from_slice(&folded[ti][tl.pair(i)]);
                        continue;
                    }
                    let (a0, a1) = (tl.addr[2 * i], tl.addr[2 * i + 1]);
                    if a0 == a1 {
                        // (1 + r0) V(a) + r0 V(a) = V(a): one unscaled lookup (none at 0).
                        if a0 == 0 {
                            row[2 * ti..2 * ti + 2].copy_from_slice(&at0[ti]);
                        } else {
                            let (l, r) = vals[ti].at(a0);
                            row[2 * ti] = l.to_raw();
                            row[2 * ti + 1] = r.to_raw();
                        }
                    } else {
                        let (ve, vo) = &bound[ti];
                        let ((le, re), (lo, ro)) = (ve.at(a0), vo.at(a1));
                        row[2 * ti] = (le + lo).to_raw();
                        row[2 * ti + 1] = (re + ro).to_raw();
                    }
                }
            }
        }, self.tails.pairs.clone(), self.tables(if small { Tables::Small } else { Tables::Wide }))
    }
}

/// All trees finishing at this depth use the same cycle point. Evaluate each distinct column list once.
fn open_leaves<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, trees: &[TreeLayer], claims: &[EqAddrClaim], depth: usize, out: &mut Vec<Claim>) {
    let cycle = &trees[0].point[depth..];
    debug_assert!(trees.iter().all(|t| &t.point[depth..] == cycle));
    let groups = leaf_groups(claims);
    let items: Vec<_> = groups.iter().map(|g| (claims[g[0]].bits.as_slice(), cycle)).collect();
    let values = crate::subprotocols::spartan::kernels::columns_at_many(planes, &items);
    for ((bits, _), vals) in items.into_iter().zip(values) {
        tr.send(&vals);
        out.extend(bits.iter().zip(vals).map(|(&z, v)| map.column_claim(z, cycle, v)));
    }
}
