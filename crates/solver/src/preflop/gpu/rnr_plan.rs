//! Host tables of the trust dial on the GPU (see `gpu/rnr.rs`): the free
//! types' arena layout, the role tables and the read's own reach. No device
//! code: the CUDA engine and the Metal port both mount this file.

use crate::preflop::{
    equity::{class_prob, NUM_CLASSES},
    PreflopSolver, KIND_ACTION,
};

pub(super) const NO_LOCK: u32 = u32::MAX;

/// Host tables, built before the engine's own allocations.
pub(super) struct Plan {
    pub(super) trust: f32,
    pub(super) hero: usize,
    pub(super) seats: Vec<usize>,
    pub(super) free_len: usize,
    /// Initial free arenas (the CPU's if it has them, else the seats' table
    /// regrets and empty averages, as `sync_pf_free`).
    pub(super) regrets: Vec<f32>,
    pub(super) strat: Vec<f32>,
    /// Extra forced-table entries for the mixtures.
    pub(super) mix_len: usize,
    pub(super) off_free: Vec<u32>,
    pub(super) foff_mixed: Vec<u32>,
    pub(super) src_mixed: Vec<i32>,
    pub(super) src_learn: Vec<Vec<i32>>,
    pub(super) src_read: Vec<Vec<i32>>,
    pub(super) foff_read: Vec<Vec<u32>>,
    pub(super) nodes: Vec<u32>,
    pub(super) spans: Vec<(u32, u32)>,
    pub(super) loc: Vec<u32>,
    pub(super) lock: Vec<u32>,
    pub(super) mix_off: Vec<u32>,
    pub(super) rs: Vec<f32>,
    pub(super) rf_in: Vec<u32>,
    pub(super) rf_out: Vec<u32>,
    pub(super) rf_blocks: usize,
}

/// The free layout of `PreflopSolver::sync_pf_free`: (local offset per node
/// or u32::MAX, total length).
pub(super) fn free_layout(s: &PreflopSolver, slot_of: &[Option<usize>]) -> (Vec<u32>, usize) {
    let mut loc = vec![u32::MAX; s.nodes.len()];
    let mut len = 0usize;
    for (i, nd) in s.nodes.iter().enumerate() {
        if nd.kind == KIND_ACTION && slot_of[nd.actor as usize].is_some() {
            loc[i] = len as u32;
            len += nd.actions.len() * NUM_CLASSES;
        }
    }
    (loc, len)
}

/// Device bytes the dial adds, for the VRAM estimate (0 off the dial).
pub(super) fn bytes(s: &PreflopSolver) -> usize {
    if s.rnr_active().is_none() {
        return 0;
    }
    let seats = s.trust_seats();
    let mut slot_of = vec![None; s.n];
    for (j, &q) in seats.iter().enumerate() {
        slot_of[q] = Some(j);
    }
    let (_, free_len) = free_layout(s, &slot_of);
    let ruled = s
        .nodes
        .iter()
        .filter(|nd| nd.kind == KIND_ACTION && slot_of[nd.actor as usize].is_some())
        .count();
    let k = seats.len();
    let n = s.nodes.len();
    // free regrets + strat, read reach, mixtures, free reach blocks
    free_len * 4 * 4 + (k * NUM_CLASSES + free_len) * 4
        // roles: 1 + 2k seat-mode tables, k + 1 forced and one free offset table
        + (1 + 2 * k) * n * 4 + (k + 2) * n * 4 + n * 4
        + ruled * 6 * 4
}

impl Plan {
    pub(super) fn build(
        s: &PreflopSolver,
        action_nodes: &[u32],
        spans: &[(u32, u32)],
        off: &[u32],
        src: &[i32],
        foff: &[u32],
        forced_len: usize,
    ) -> Result<Self, String> {
        let (trust, hero) = s.rnr_active().ok_or("trust dial not active")?;
        let seats = s.trust_seats();
        let k = seats.len();
        let n = s.nodes.len();
        let mut slot_of = vec![None; s.n];
        for (j, &q) in seats.iter().enumerate() {
            slot_of[q] = Some(j);
        }
        let (loc_of, free_len) = free_layout(s, &slot_of);
        if s.arena_len
            .checked_add(free_len)
            .is_none_or(|x| x > u32::MAX as usize)
        {
            return Err(
                "free arenas beyond the GPU engine's 32-bit arena indexing; solving on CPU".into(),
            );
        }
        // initial free arenas
        let (regrets, strat) = match s.pf_free.as_deref() {
            Some(f) if f.hero == hero && f.seats == seats && f.len == free_len => {
                // SAFETY: &PreflopSolver with no traversal running
                unsafe { (f.regrets.slice().to_vec(), f.strat.slice().to_vec()) }
            }
            _ => {
                let mut r = vec![0f32; free_len];
                // SAFETY: as above
                let main = unsafe { s.regrets.slice() };
                for (i, nd) in s.nodes.iter().enumerate() {
                    if loc_of[i] != u32::MAX {
                        let len = nd.actions.len() * NUM_CLASSES;
                        let o = loc_of[i] as usize;
                        r[o..o + len].copy_from_slice(&main[nd.data_off..nd.data_off + len]);
                    }
                }
                (r, vec![0f32; free_len])
            }
        };
        // ruled nodes by level
        let mut nodes = Vec::new();
        let mut rspans = Vec::new();
        for &(start, count) in spans {
            let first = nodes.len() as u32;
            for &nd in &action_nodes[start as usize..(start + count) as usize] {
                if loc_of[nd as usize] != u32::MAX {
                    nodes.push(nd);
                }
            }
            let c = nodes.len() as u32 - first;
            if c > 0 {
                rspans.push((first, c));
            }
        }
        // mixture slots in the forced table, point locks stay as they are
        let mut mix_at = vec![u32::MAX; n];
        let mut mix_len = 0usize;
        for (i, nd) in s.nodes.iter().enumerate() {
            if loc_of[i] == u32::MAX {
                continue;
            }
            if src[i] == 0 {
                return Err("the trust dial needs every ruled seat frozen (hero mode)".into());
            }
            if s.point_locks.contains_key(&(i as u32)) {
                mix_at[i] = foff[i];
            } else {
                mix_at[i] = (forced_len + mix_len) as u32;
                mix_len += nd.actions.len() * NUM_CLASSES;
            }
        }
        if forced_len + mix_len > u32::MAX as usize {
            return Err("forced-strategy table beyond 32-bit indexing; solving on CPU".into());
        }
        // The read's own reach after each of its actions (rs, free layout),
        // and the free reach blocks: slot j's root is block j, a ruled node's
        // children are blocks k + loc / 169 + a. Node indices are top-down.
        let mut rs = vec![0f32; free_len];
        let mut cur = vec![0u32; n * k];
        for j in 0..k {
            cur[j] = j as u32;
        }
        let mut rf_in_of = vec![0u32; n];
        for (i, nd) in s.nodes.iter().enumerate() {
            if nd.kind != KIND_ACTION {
                continue;
            }
            let slot = slot_of[nd.actor as usize];
            if let Some(j) = slot {
                let b = cur[i * k + j];
                rf_in_of[i] = b;
                let sigma = s.average_strategy(i); // forced, else the frozen average
                let o = loc_of[i] as usize;
                for a in 0..nd.actions.len() {
                    for h in 0..NUM_CLASSES {
                        let rin = if (b as usize) < k {
                            class_prob(h)
                        } else {
                            rs[(b as usize - k) * NUM_CLASSES + h]
                        };
                        rs[o + a * NUM_CLASSES + h] = rin * sigma[a * NUM_CLASSES + h];
                    }
                }
            }
            for a in 0..nd.actions.len() {
                let c = s.child(i, a);
                cur.copy_within(i * k..(i + 1) * k, c * k);
                if let Some(j) = slot {
                    cur[c * k + j] = (k + loc_of[i] as usize / NUM_CLASSES + a) as u32;
                }
            }
        }
        let rf_blocks = k + free_len / NUM_CLASSES;
        let per =
            |f: &dyn Fn(usize) -> u32| nodes.iter().map(|&nd| f(nd as usize)).collect::<Vec<u32>>();
        let loc = per(&|i| loc_of[i]);
        let lock = per(&|i| {
            if s.point_locks.contains_key(&(i as u32)) {
                foff[i]
            } else {
                NO_LOCK
            }
        });
        let mix_off = per(&|i| mix_at[i]);
        let rf_in = per(&|i| rf_in_of[i]);
        let rf_out = per(&|i| (k + loc_of[i] as usize / NUM_CLASSES) as u32);
        // role tables
        let ruled = |i: usize| loc_of[i] != u32::MAX;
        let mut off_free = off.to_vec();
        let mut src_mixed = src.to_vec();
        let mut foff_mixed = foff.to_vec();
        for i in 0..n {
            if ruled(i) {
                off_free[i] = (s.arena_len + loc_of[i] as usize) as u32;
                src_mixed[i] = 2;
                foff_mixed[i] = mix_at[i];
            }
        }
        let mut src_learn = Vec::with_capacity(k);
        let mut src_read = Vec::with_capacity(k);
        let mut foff_read = Vec::with_capacity(k);
        for &q in &seats {
            let mut learn = src_mixed.clone();
            let mut read = src_mixed.clone();
            let mut fread = foff_mixed.clone();
            for i in 0..n {
                if ruled(i) && s.nodes[i].actor as usize == q {
                    if !s.point_locks.contains_key(&(i as u32)) {
                        learn[i] = 0;
                    }
                    read[i] = src[i];
                    fread[i] = foff[i];
                }
            }
            src_learn.push(learn);
            src_read.push(read);
            foff_read.push(fread);
        }
        Ok(Self {
            trust,
            hero,
            seats,
            free_len,
            regrets,
            strat,
            mix_len,
            off_free,
            foff_mixed,
            src_mixed,
            src_learn,
            src_read,
            foff_read,
            nodes,
            spans: rspans,
            loc,
            lock,
            mix_off,
            rs,
            rf_in,
            rf_out,
            rf_blocks,
        })
    }
}
