//! Preflop Lab on Metal, mounted as `crate::preflop::gpu`: a one-for-one
//! port of the CUDA engine in `preflop/gpu.rs` (the normal plan). The plan,
//! the budget arithmetic and the sizing figures are the CUDA engine's own
//! host code (`preflop/gpu/host_plan.rs`, `rnr_plan.rs`), mounted here
//! verbatim, so both engines lay out the same buffers; the kernels in
//! `kernels.metal` (+ `icm.metal`, `removal.metal`, `rnr.metal`) are the
//! CUDA kernels translated line by line, with the same arguments in the same
//! order and the same arithmetic order.
//!
//! What is Metal's, not the math's:
//! - CUDA graphs and the stream become one command buffer per iteration (or
//!   evaluation); every public call waits for its GPU work before it
//!   returns, as the CUDA engine synchronizes.
//! - Apple GPUs share memory with the CPU: uploads write the shared buffers
//!   and downloads read them in place, no pinned staging.
//! - CUDA's device-to-device copy of the root values is a small copy kernel.
//! - The throughput variants (retained cohorts, exact CDF reuse, static CDF,
//!   narrow offsets, unrolled terminals) are CUDA-only optimisations: the
//!   throughput constructor builds the normal plan and says so.
//! - Large-game mode (`large_game.rs`) mounts the CUDA engine's host plan
//!   (`preflop/gpu/large_plan.rs`): the same cut, the same launches in the
//!   same order, recorded into the one command buffer of each iteration.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use metal::{CommandQueue, Device};

use super::{PreflopSolver, KIND_ACTION, KIND_POT_SHARE};
use crate::{
    gpu::{
        device as dev,
        rt::{dbuf, dzero, Args, DBuf, Kernel, Rec},
    },
    preflop::equity::{class_prob, NUM_CLASSES},
};

#[path = "../../preflop/gpu/host_plan.rs"]
mod host_plan;
#[cfg(test)]
#[path = "../../preflop/gpu/host_plan_tests.rs"]
mod host_plan_tests;
#[path = "../../preflop/gpu/large_plan.rs"]
mod large_plan;
#[cfg(test)]
#[path = "../../preflop/gpu/large_plan_tests.rs"]
mod large_plan_tests;
#[path = "../../preflop/gpu/rnr_plan.rs"]
mod rnr_plan;

mod icm;
mod large_game;
mod removal;
mod rnr;

#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
mod icm_tests;
#[cfg(test)]
mod large_game_tests;
#[cfg(test)]
mod leaf_tests;
#[cfg(test)]
mod removal_tests;
#[cfg(test)]
mod side_pot_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod three_way_tests;

use host_plan::*;
pub use host_plan::{
    minimum_need_mb, minimum_need_of, policy_need_mb, tree_need_mb, vram_estimate_mb,
};
pub use large_plan::{
    large_need_mb, large_need_of, large_plan_report, large_policy_need_mb, large_tree_need_mb,
    LargeGameInfo,
};

const BLOCK: u64 = 256; // narrow per-node launches; reach totals always use 128 threads
const MAX_NA: usize = 16;

const KERNELS: [&str; 22] = [
    "pf_init_root",
    "pf_down",
    "pf_reach_mass",
    "pf_equities",
    "pf_multiway_clear_active",
    "pf_multiway_prepare",
    "pf_multiway_normalize",
    "pf_multiway_cdf",
    "pf_multiway_cdf_direct",
    "pf_multiway_terminal",
    "pf_multiway_terminal_minimal",
    "pf_terminal",
    "pf_terminal_2",
    "pf_terminal_6",
    "pf_terminal_8",
    "pf_up",
    "pf_discount_nodes",
    "pf_leaf_terminal",
    "pf_side_pot_terminal",
    "pf_side_pot_multiway",
    "pf_three_way_terminal",
    "pf_copy",
];

/// Which optional throughput mode construction picked (see the CUDA engine).
#[derive(Debug, Clone, serde::Serialize)]
pub struct ThroughputSelection {
    pub mode: &'static str,
    pub configured_budget_mb: u64,
    pub cohort_limit_mb: Option<u64>,
    pub fallback_reason: Option<String>,
    pub narrow_offsets: bool,
    pub static_cdf: bool,
    pub static_cdf_fallback_reason: Option<String>,
}

/// Why `new_throughput` keeps the normal plan on Metal.
const CUDA_ONLY_THROUGHPUT: &str = "the throughput variants (retained cohorts, exact reuse, \
     static CDF, narrow offsets, unrolled terminals) are CUDA-only optimisations";

struct Kernels {
    init: Kernel,
    down: Kernel,
    terminal: Kernel,
    reach_mass: Kernel,
    equities: Kernel,
    multiway_cdf: Kernel,
    multiway_normalize: Kernel,
    multiway_clear_active: Kernel,
    multiway_prepare: Kernel,
    multiway_terminal: Kernel,
    side_pot_terminal: Kernel,
    leaf_terminal: Kernel,
    side_pot_multiway: Kernel,
    three_way_terminal: Kernel,
    up: Kernel,
    discount: Kernel,
    copy: Kernel,
}

pub struct PreflopGpu {
    _device: Device,
    queue: CommandQueue,
    _pipelines: Arc<dev::Pipelines>,
    k: Kernels,
    // tree (immutable)
    d_kind: DBuf,
    d_actor: DBuf,
    d_na: DBuf,
    d_off: DBuf,
    d_cstart: DBuf,
    d_children: DBuf,
    d_live: DBuf,
    d_winner: DBuf,
    d_potf: DBuf,
    d_pots: DBuf,
    d_inv: DBuf,
    d_rw: DBuf,
    // calibrated realization: gross pot, per-terminal "use the fit" flag,
    // the 169-class measured base and its clip (see RealizationFit)
    d_potg: DBuf,
    d_calib: DBuf,
    d_cbase: DBuf,
    clip_lo: f32,
    clip_hi: f32,
    d_eq: DBuf,
    eq_channels: usize,
    eq_cache_stride: u64,
    d_eq_slots: DBuf,
    d_eq_blocks: DBuf,
    d_eq_work: DBuf,
    d_eq_cache: DBuf,
    eq_spans: Vec<(u32, u32)>,
    use_eq_cache: i32,
    // A bounded particle batch avoids a 1024 x 170 CDF allocation for every
    // distinct reach vector. All batches still contribute to the same model.
    d_mw_order: DBuf,
    d_mw_lower: DBuf,
    d_mw_upper: DBuf,
    d_mw_slots: DBuf,
    d_mw_blocks: DBuf,
    d_mw_work: DBuf,
    d_mw_cdf: DBuf,
    // One f32 division per needed slot/hand per traverser, reused by all particles.
    d_mw_normalized: DBuf,
    use_mw_normalized: bool,
    use_mw_prepared: bool,
    d_mw_compact: DBuf,
    mw_union_slots: u32,
    use_mw_compact: i32,
    d_mw_terms: DBuf,
    // One flag per CDF slot and one counterfactual probability per terminal.
    // Rebuilt on device for every traverser, including average/BR evaluation.
    d_mw_active: DBuf,
    d_mw_prob: DBuf,
    mw_spans: Vec<(u32, u32)>,
    mw_batch: u32,
    mw_nterms: u32,
    use_multiway: i32,
    // Side-pot terminals (see SidePots), coupled 3+ live-seat ones first.
    d_sp_terms: DBuf,
    d_sp_start: DBuf,
    d_sp_amount: DBuf,
    d_sp_mask: DBuf,
    d_sp_bal: DBuf,
    d_sp_prob: DBuf,
    sp_nterms: u32,
    sp_ncoupled: u32,
    // Learned flop terminals (realization "leafnet"): node, (oop, ip) seats
    // and the per-class corrections the host refreshes (see leaf_model.rs).
    d_leaf_terms: DBuf,
    d_leaf_seats: DBuf,
    d_leaf_corr: DBuf,
    leaf_nterms: u32,
    leaf_version: u32,
    // 3-way table (three_way_table_v1): single-pot 3-live terminals and the
    // 169^3 share x compatibility / compatibility arrays.
    d_tw_terms: DBuf,
    d_tw_ew: DBuf,
    d_tw_w: DBuf,
    tw_nterms: u32,
    use_tw: i32,
    d_cprob: DBuf,
    d_act_nodes: DBuf,
    d_terms: DBuf,
    // seat modes / locks: per node 0 = learning, 1 = frozen actor (plays
    // its strategy sums, never updated or discounted), 2 = forced sigma
    // (point lock or profile bucket) at d_forced[d_foff[node]..]
    d_src: DBuf,
    d_foff: DBuf,
    d_forced: DBuf,
    /// Seats whose own update pass writes nothing (frozen / fully ruled):
    /// skipped outright, like the CPU's seat_static.
    static_seats: Vec<bool>,
    constrained_br: Vec<bool>,
    n_act: u32,
    // mutable state
    d_regrets: DBuf,
    d_strat: DBuf,
    d_reach_src: DBuf,
    d_reach: DBuf,
    d_reach_mass: DBuf,
    d_val_slot: DBuf,
    d_val: DBuf,
    d_eval_roots: DBuf,
    // level spans into d_act_nodes: (start, count) top-down
    spans: Vec<(u32, u32)>,
    nterms: u32,
    np: i32,
    arena_len: usize,
    /// ICM terminal tables when the game pays tournament prizes.
    icm: Option<icm::IcmGpu>,
    /// Blockers (card removal): the kernels around the terminal pass.
    removal: Option<removal::RemovalGpu>,
    /// The trust dial's free types and mixtures (hero mode with a dial).
    rnr: Option<Box<rnr::GpuRnr>>,
    /// Large-game mode: the tree is worked through in parts (large_game.rs).
    /// None on the normal plan, whose launches never look at it.
    large: Option<Box<large_game::Device>>,
}

/// CUDA's per-node launch shape: one block per node, wide blocks while few
/// nodes run. Returns (grid, width).
fn cfg(blocks: u32) -> ((u64, u64, u64), u64) {
    (
        (blocks.max(1) as u64, 1, 1),
        if blocks < 256 { BLOCK } else { 64 },
    )
}

/// Dispatch `k` on a CUDA grid at a CUDA block width (at most what the
/// pipeline allows: every kernel here either strides by its width or, for
/// the reductions, is checked for the width it needs at construction).
fn go(
    rec: &mut Rec,
    k: &Kernel,
    grid: (u64, u64, u64),
    width: u64,
    set: impl FnOnce(&mut Args),
) -> Result<(), String> {
    let width = width.min(k.pso.max_total_threads_per_threadgroup());
    rec.launch_grid(k, None, grid, width, 0, set)
}

/// A buffer of `data`, or a one-element placeholder when it is empty (the
/// CUDA engine uploads `[0]` there).
fn up_or<T: Copy>(device: &Device, data: &[T], placeholder: T) -> DBuf {
    if data.is_empty() {
        dbuf(device, &[placeholder])
    } else {
        dbuf(device, data)
    }
}

impl PreflopGpu {
    pub fn new(s: &PreflopSolver, budget_mb: u64) -> Result<Self, String> {
        Self::new_with_layout(s, budget_mb, true)
    }

    // The private switch permits same-batch union/compact regression tests.
    // Public construction always chooses the minimum-fit-safe layout.
    fn new_with_layout(
        s: &PreflopSolver,
        budget_mb: u64,
        allow_compact: bool,
    ) -> Result<Self, String> {
        Self::new_with_layout_mode(s, budget_mb, allow_compact, false)
    }

    // The true value is used only by internal parity tests. Public construction
    // selects minimal metadata solely when the normal compatible plan needs it.
    fn new_with_layout_mode(
        s: &PreflopSolver,
        budget_mb: u64,
        allow_compact: bool,
        force_minimal: bool,
    ) -> Result<Self, String> {
        Self::construct(s, budget_mb, allow_compact, force_minimal, None)
    }

    /// The normal plan; on Metal the throughput variants are not built (they
    /// are CUDA-only optimisations), so this reports why. ICM and the trust
    /// dial keep CUDA's reasons. A game the normal plan cannot hold tries
    /// large-game mode, as on CUDA.
    pub fn new_throughput(
        s: &PreflopSolver,
        budget_mb: u64,
    ) -> Result<(Self, ThroughputSelection), String> {
        let selection = |mode: &'static str, reason: String| ThroughputSelection {
            mode,
            configured_budget_mb: budget_mb,
            cohort_limit_mb: None,
            fallback_reason: Some(reason),
            narrow_offsets: false,
            static_cdf: false,
            static_cdf_fallback_reason: None,
        };
        let normal = if s.icm.is_some() {
            Some("ICM games use the normal GPU plan")
        } else if s.rnr_active().is_some() {
            Some("the trust dial uses the normal GPU plan")
        } else {
            None
        };
        if let Some(reason) = normal {
            let g = Self::new(s, budget_mb)?;
            return Ok((g, selection("normal_gpu", reason.into())));
        }
        match Self::new(s, budget_mb) {
            Ok(g) => Ok((g, selection("normal_gpu", CUDA_ONLY_THROUGHPUT.into()))),
            Err(error) => {
                let normal = format!(
                    "optional throughput unavailable ({CUDA_ONLY_THROUGHPUT}); normal GPU construction failed: {error}"
                );
                if dev::device().is_err() {
                    return Err(normal);
                }
                match Self::new_large(s, budget_mb) {
                    Ok(g) => Ok((g, selection("large_game", normal))),
                    Err(large) => Err(format!("{normal}; large-game mode: {large}")),
                }
            }
        }
    }

    /// `large` = None builds the normal plan exactly as before. Some swaps
    /// in large-game mode's block tables and scratch sizes (large_game.rs);
    /// the kernels and every other table are the same.
    fn construct(
        s: &PreflopSolver,
        budget_mb: u64,
        allow_compact: bool,
        force_minimal: bool,
        mut large: Option<large_plan::Selected>,
    ) -> Result<Self, String> {
        // Blockers reprice terminals around the other kernels. The legacy
        // pairwise product shares the heads-up equity cache, so it declines
        // them.
        if s.cfg.card_removal && s.multiway.is_none() {
            return Err(
                "blockers (card removal) need the coupled multiway model on the GPU".into(),
            );
        }
        let reach_blocks = match large.as_ref() {
            Some(l) => l.plan.reach_blocks,
            None => s
                .nodes
                .len()
                .checked_add(s.n - 1)
                .filter(|&len| len <= u32::MAX as usize)
                .ok_or_else(|| {
                    "reach table beyond 32-bit block indexing; solving on CPU".to_string()
                })?,
        };
        let values = match large.as_mut() {
            Some(l) => l.plan.take_values(),
            None => ValuePlan::build(s),
        };
        let eq_channels = if super::balanced_family(&s.cfg.realization) {
            3usize
        } else {
            1
        };
        // Large-game mode's figure already holds everything it allocates.
        let mut need = match large.as_ref() {
            Some(l) => l.fit.need_bytes as f64 / 1e6,
            None => base_need_mb(s, values.blocks, reach_blocks),
        };
        if need > budget_mb as f64 {
            return Err(format!("needs ~{need:.0} MB VRAM (budget {budget_mb} MB)"));
        }
        if s.nodes.iter().any(|nd| nd.actions.len() > MAX_NA) {
            return Err("a node has more than 16 actions".into());
        }
        // Arena offsets/lengths cross the launch boundary as u32 (see the
        // CUDA engine): refuse arenas beyond 2^32 entries.
        if s.arena_len > u32::MAX as usize {
            return Err(format!(
                "arenas have {} entries, beyond the GPU engine's 32-bit arena indexing; solving on CPU",
                s.arena_len
            ));
        }

        let device = dev::device()?;
        let queue = device.new_command_queue();
        let pipelines = dev::pipelines(&device, include_str!("kernels.metal"), &KERNELS)?;
        let kernel = |name: &str| Kernel::new(&pipelines, name, BLOCK);

        let n = s.nodes.len();
        let np = s.n;

        // flatten the tree (SoA)
        let mut kind = vec![0i32; n];
        let mut actor = vec![0i32; n];
        let mut na = vec![0i32; n];
        let mut off = vec![0u32; n];
        let mut cstart = vec![0u32; n];
        let mut live = vec![0i32; n];
        let mut winner = vec![0i32; n];
        let mut potf = vec![0f32; n];
        let mut pots = vec![0f32; n];
        let mut inv = vec![0f32; n * np];
        let mut rw = vec![0f32; n * np];
        let mut potg = vec![0f32; n];
        let mut calib = vec![0i32; n];
        let mut terms: Vec<u32> = Vec::new();
        for (i, nd) in s.nodes.iter().enumerate() {
            kind[i] = nd.kind as i32;
            actor[i] = nd.actor as i32;
            na[i] = nd.actions.len() as i32;
            off[i] = nd.data_off as u32;
            cstart[i] = nd.child_start;
            live[i] = nd.live as i32;
            winner[i] = nd.winner as i32;
            let rake = s.rake_of(nd.pot); // cap 0 = uncapped, same as the CPU
                                          // fold-win: matched pot only is raked (uncalled chips return)
            potf[i] = (nd.pot - s.fold_win_rake(nd)) as f32;
            pots[i] = (nd.pot - rake) as f32;
            potg[i] = nd.pot as f32;
            for q in 0..np {
                inv[i * np + q] = nd.invested[q] as f32;
                rw[i * np + q] = if super::balanced_family(&s.cfg.realization) && s.fit.is_none() {
                    1.0
                } else if nd.r.is_empty() {
                    0.0
                } else {
                    nd.r[q]
                };
            }
            if nd.kind != KIND_ACTION {
                terms.push(i as u32);
            }
            // ICM fold wins pay -invested, which pf_icm_prepare sets per seat.
            if s.icm.is_some() && nd.kind == super::KIND_FOLD_WIN {
                potf[i] = 0.0;
            }
            // Calibrated R applies exactly where terminal_value() applies it:
            // pot-share terminals, heads-up, with chips behind (spr > 0).
            // The fit was measured net-of-rake over the GROSS pot, so those
            // terminals price on potg with no rake deduction and no pot cap.
            if s.fit.is_some() && nd.kind == KIND_POT_SHARE && nd.live.count_ones() == 2 {
                let mut min_left = f64::MAX;
                for q in 0..np {
                    if nd.live & (1 << q) != 0 {
                        min_left = min_left.min(s.cfg.left(q, nd.invested[q]));
                    }
                }
                let spr = (min_left / nd.pot).max(0.0);
                if spr > 1e-9 {
                    calib[i] = if super::balanced_family(&s.cfg.realization) {
                        2
                    } else {
                        1
                    };
                }
            }
        }
        let (cbase, (clip_lo, clip_hi)) = match s.fit.as_ref() {
            Some(fit) => (fit.class_base().to_vec(), fit.clip()),
            None => (vec![1f32; NUM_CLASSES], (0.0, f32::MAX)),
        };

        // seat modes and locks, resolved on the host exactly as the CPU
        // traversal resolves them (forced_sigma: point lock > profile,
        // hero exempt from its own profile; frozen seats play their sums)
        let mut src = vec![0i32; n];
        let mut foff = vec![0u32; n];
        let mut forced: Vec<f32> = Vec::new();
        for (i, nd) in s.nodes.iter().enumerate() {
            if nd.kind != KIND_ACTION {
                continue;
            }
            if let Some(f) = s.forced_sigma(i) {
                src[i] = 2;
                foff[i] = forced.len() as u32;
                forced.extend_from_slice(&f);
            } else if s.seat_frozen[nd.actor as usize] {
                src[i] = 1;
            }
        }
        if forced.len() > u32::MAX as usize {
            return Err("forced-strategy table beyond 32-bit indexing; solving on CPU".into());
        }
        // Reserve actual forced allocation before CDF and optional caches,
        // including the legacy path without CDF storage.
        let literal_reference_base_mb = need;
        if large.is_none() {
            need = reserve_forced_vram_mb(need, forced.len(), budget_mb)?;
        }
        let static_seats: Vec<bool> = (0..np).map(|p| s.seat_static(p)).collect();
        let n_forced = src.iter().filter(|&&x| x == 2).count();
        let n_frozen = src.iter().filter(|&&x| x == 1).count();

        let reach_src = match large.as_mut() {
            Some(l) => std::mem::take(&mut l.plan.reach_src),
            None => reach_sources(s),
        };
        let act_nodes = &values.action_nodes;
        let spans = values.spans.clone();
        // trust dial: free arenas after the main ones, mixtures after the
        // forced policies
        let rnr_plan = if s.rnr_active().is_some() {
            let plan =
                rnr_plan::Plan::build(s, act_nodes, &spans, &off, &src, &foff, forced.len())?;
            forced.resize(forced.len() + plan.mix_len, 0.0);
            need += rnr_plan::bytes(s) as f64 / 1e6;
            if need > budget_mb as f64 {
                return Err(format!(
                    "needs ~{need:.0} MB VRAM with the trust dial (budget {budget_mb} MB)"
                ));
            }
            Some(plan)
        } else {
            None
        };

        // Large-game mode: each part's slot tables, one after another.
        let (mut eq_plan, mut mw_plan) = match large.as_mut() {
            Some(l) => l.plan.take_slot_tables(np),
            None => (
                EquityCachePlan::build(s, &reach_src),
                EquityCachePlan::multiway(s, &reach_src),
            ),
        };
        let mw_terms: Vec<u32> = s
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, nd)| coupled_terminal(s, nd))
            .map(|(i, _)| i as u32)
            .collect();
        let use_multiway = !mw_terms.is_empty();
        let sp = SidePots::build(s, use_multiway);
        // learned terminals start from the host's corrections (zero before
        // the first refresh, which prices exactly balanced)
        let (leaf_terms, leaf_seats, leaf_corr) = match s.leaf_terminals() {
            Some((nodes, seats, corr)) => (
                nodes,
                seats
                    .iter()
                    .flat_map(|p| [p[0] as i32, p[1] as i32])
                    .collect::<Vec<i32>>(),
                if corr.is_empty() {
                    vec![0f32; nodes.len().max(1) * 2 * NUM_CLASSES]
                } else {
                    corr.to_vec()
                },
            ),
            None => (&[][..], vec![0i32; 2], vec![0f32; 1]),
        };
        let tw_terms: Vec<u32> = if s.three_way.is_some() {
            s.nodes
                .iter()
                .enumerate()
                .filter(|(_, nd)| {
                    nd.kind == KIND_POT_SHARE
                        && nd.live.count_ones() == 3
                        && nd.side_pots.is_empty()
                })
                .map(|(i, _)| i as u32)
                .collect()
        } else {
            Vec::new()
        };
        let tw_table = s
            .three_way
            .as_ref()
            .filter(|_| !tw_terms.is_empty() || sp.count > 0);
        let icm_gpu = icm::IcmGpu::new(&device, s, &sp.terms, &sp.start, sp.count)?;
        if let Some(t) = tw_table {
            need += (2 * t.arrays().0.len() * 4 + tw_terms.len() * 4) as f64 / 1e6;
        }
        if sp.count > 0 {
            need += sp.bytes() as f64 / 1e6;
        }
        // Side-pot terminals keep their CDF slots in the plans below, but the
        // ordinary coupled kernel skips them: pf_side_pot_multiway prices them.
        let mw_ordinary: Vec<u32> = mw_terms
            .iter()
            .copied()
            .filter(|&i| s.nodes[i as usize].side_pots.is_empty())
            .collect();
        if use_multiway && std::env::var("PREFLOP_MW_KEY_STATS").as_deref() == Ok("1") {
            multiway_terminal_key_stats(s, &reach_src, &mw_terms);
        }
        let mut compact = if let Some(l) = large.as_mut() {
            // per part, with its own flag at launch; this is all their maps
            MultiwayCompactPlan {
                capacity: l.plan.mw_capacity_max,
                map: std::mem::take(&mut l.plan.mw_compact),
                bytes: 0,
                enabled: false,
            }
        } else if use_multiway && allow_compact {
            MultiwayCompactPlan::build(&mw_plan, np)?
        } else {
            MultiwayCompactPlan::union(mw_plan.blocks.len())
        };
        let mut mw_batch = 0usize;
        let mut mw_cache_len = 1usize;
        let mut mw_normalized_len = 1usize;
        let mut use_mw_normalized = false;
        let mut use_mw_prepared = true;
        let mut mw_reference = None;
        let mut mw_reference_source = "not_applicable";
        let mut mw_literal_reference = None;
        // Scratch the multiway kernels write per CDF slot and per terminal.
        let mut mw_active_len = 0usize;
        let mut mw_prob_len = mw_ordinary.len().max(1);
        if let Some(l) = large.as_ref() {
            mw_reference_source = "large_game";
            mw_batch = l.fit.batch;
            mw_cache_len = (l.plan.mw_capacity_max * l.fit.batch * (NUM_CLASSES + 1)).max(1);
            use_mw_normalized = true;
            mw_normalized_len = (l.plan.mw_capacity_max * NUM_CLASSES).max(1);
            mw_active_len = l.plan.mw_union_max.max(1);
            mw_prob_len = l.plan.mw_terms_max.max(1);
        } else if use_multiway {
            let mut fixed = mw_plan.metadata_bytes()
                + mw_terms.len() * 8
                + mw_plan.blocks.len() * 4
                + 3 * super::multiway::SAMPLES * NUM_CLASSES * 4
                + compact.bytes;
            let reference_fixed = mw_plan.metadata_bytes()
                + mw_terms.len() * 4
                + 3 * super::multiway::SAMPLES * NUM_CLASSES * 4;
            let selected = deployed_compatible_multiway_plan(
                budget_mb,
                need,
                literal_reference_base_mb,
                reference_fixed,
                fixed,
                mw_plan.blocks.len(),
                compact.capacity,
                eq_plan.bytes() * eq_channels,
                !eq_plan.blocks.is_empty(),
                force_minimal,
            )?;
            let Some(selected) = selected else {
                let one_particle = compact.capacity * (NUM_CLASSES + 1) * 4;
                return Err(format!("coupled multiway model needs at least ~{:.0} MB VRAM (budget {budget_mb} MB); solving the same model on CPU",
                    need + (fixed + one_particle) as f64 / 1e6));
            };
            mw_reference_source = selected.reference_source;
            mw_literal_reference = selected.literal_reference;
            let selected = selected.plan;
            use_mw_prepared = !selected.minimal_metadata;
            if selected.minimal_metadata {
                compact = MultiwayCompactPlan::union(mw_plan.blocks.len());
                fixed = reference_fixed;
            }
            mw_reference = selected.reference;
            let plan = selected.storage;
            mw_batch = plan.batch;
            mw_cache_len = plan.cache_len;
            use_mw_normalized = plan.normalized_bytes != 0;
            mw_normalized_len = (plan.normalized_bytes / 4).max(1);
            need += (fixed + plan.normalized_bytes + mw_cache_len * 4) as f64 / 1e6;
        } else {
            mw_plan = EquityCachePlan::disabled(np);
        }
        if large.is_none() {
            mw_active_len = mw_plan.blocks.len();
        }
        let eq_cache_fits = !eq_plan.blocks.is_empty()
            && need + (eq_plan.bytes() * eq_channels) as f64 / 1e6 <= budget_mb as f64;
        let use_eq_cache = match large.as_ref() {
            Some(l) => l.fit.eq_cache,
            None => mw_reference
                .as_ref()
                .map_or(eq_cache_fits, |r| r.use_eq_cache),
        };
        if large.is_none() {
            if use_eq_cache && !eq_cache_fits {
                return Err(
                    "reference HU equity cache does not fit the optimized layout; solving on CPU"
                        .into(),
                );
            }
            if use_eq_cache {
                need += (eq_plan.bytes() * eq_channels) as f64 / 1e6;
            } else {
                eq_plan = EquityCachePlan::disabled(np);
            }
        }
        let eq_cache_len = match large.as_ref() {
            // the largest part's cache; each part fills it for itself
            Some(l) => {
                if use_eq_cache {
                    l.plan.eq_union_max * NUM_CLASSES * eq_channels
                } else {
                    1
                }
            }
            None => {
                if use_eq_cache {
                    eq_plan.blocks.len() * NUM_CLASSES * eq_channels
                } else {
                    1
                }
            }
        };

        // Threads in a SIMD-group evaluate consecutive hero classes.
        // Transpose so they read consecutive equities at each opponent-class
        // step; the dot product keeps the same values and accumulation order.
        let mut eq = vec![0f32; NUM_CLASSES * NUM_CLASSES * eq_channels];
        for i in 0..NUM_CLASSES {
            for j in 0..NUM_CLASSES {
                let raw = if eq_channels == 3 {
                    s.balanced_raw_equity(i, j)
                } else {
                    s.eq.eq(i, j)
                };
                eq[j * NUM_CLASSES + i] = raw;
                if eq_channels == 3 {
                    for channel in 1..3 {
                        eq[channel * NUM_CLASSES * NUM_CLASSES + j * NUM_CLASSES + i] = s
                            .fit
                            .as_ref()
                            .map_or(raw, |f| f.balanced_share(raw, i, j, channel == 1));
                    }
                }
            }
        }
        let removal_gpu = removal::RemovalGpu::new(&device, s, reach_blocks, &eq)?;
        let cprob: Vec<f32> = (0..NUM_CLASSES).map(class_prob).collect();

        let arena_len = s.arena_len;
        // SAFETY: exclusive access (no solve is running while we construct)
        let (regs, strat) = unsafe { (s.regrets.slice(), s.strat_sum.slice()) };
        let (regs_dev, strat_dev) = match rnr_plan.as_ref() {
            Some(p) => ([regs, &p.regrets].concat(), [strat, &p.strat].concat()),
            None => (Vec::new(), Vec::new()),
        };
        let (regs_dev, strat_dev): (&[f32], &[f32]) = if rnr_plan.is_some() {
            (&regs_dev, &strat_dev)
        } else {
            (regs, strat)
        };
        let rnr_gpu = match rnr_plan {
            Some(p) => Some(Box::new(rnr::GpuRnr::new(&device, p)?)),
            None => None,
        };

        // The largest buffers must each fit one Metal allocation.
        let max_buffer = device.max_buffer_length() as usize;
        for (what, bytes) in [
            ("reach", reach_blocks * NUM_CLASSES * 4),
            ("values", values.blocks * NUM_CLASSES * 4),
            ("arenas", regs_dev.len() * 4),
            ("multiway CDF", mw_cache_len * 4),
        ] {
            if bytes > max_buffer {
                return Err(format!(
                    "metal: the {what} table needs {:.0} MB in one buffer, beyond the device's {:.0} MB limit; solving on CPU",
                    bytes as f64 / 1e6,
                    max_buffer as f64 / 1e6
                ));
            }
        }

        let ncalib = calib.iter().filter(|&&c| c != 0).count();
        if use_multiway {
            println!("preflop gpu: coupled multiway, {} particles, {} reach CDFs, {}-particle batches, {:.0} MB CDF scratch",
                super::multiway::SAMPLES, mw_plan.blocks.len(), mw_batch, mw_cache_len as f64 * 4.0 / 1e6);
            if compact.enabled {
                println!(
                    "preflop gpu: compact CDF slots {} of {}, {:.1} MB immutable map",
                    compact.capacity,
                    mw_plan.blocks.len(),
                    compact.bytes as f64 / 1e6
                );
            }
            if !use_mw_normalized {
                println!("preflop gpu: direct CDF normalization to preserve reference grouping or minimum-VRAM fit");
            }
            if !use_mw_prepared {
                println!("preflop gpu: original union/direct metadata fallback, no active/probability scratch");
            }
            if let Some(reference) = &mw_reference {
                println!("preflop gpu: {} reference, {}-particle grouping and HU-cache={} with accurately budgeted storage",
                    mw_reference_source, reference.batch, reference.use_eq_cache);
                if mw_reference_source == "corrected_budget_fallback" {
                    println!("preflop gpu: deployed grouping could not fit safely; using corrected-budget grouping");
                }
            } else {
                println!("preflop gpu: optimized capacity extension; no safely fitting reference grouping");
            }
        }
        println!(
            "preflop gpu (metal): {n} nodes, {} levels, {} terminals ({ncalib} calibrated), \
             {n_forced} forced + {n_frozen} frozen nodes, ~{need:.0} MB VRAM",
            spans.len(),
            terms.len()
        );

        if std::env::var("PREFLOP_GPU_LAYOUT_STATS").as_deref() == Ok("1") {
            println!(
                "preflop gpu layout: {}",
                serde_json::json!({
                    "baseline": "optimized_8e7e4b0",
                    "model": s.multiway_equity_model(), "nodes": n, "seats": np,
                    "budget_mb": budget_mb, "planned_need_mb": need,
                    "forced_nodes": n_forced, "frozen_nodes": n_frozen,
                    "forced_elements": forced.len(), "forced_bytes": forced_storage_bytes(forced.len())?,
                    "multiway_enabled": use_multiway, "multiway_batch": mw_batch,
                    "multiway_particles": super::multiway::SAMPLES,
                    "cdf_slots": if use_multiway { compact.capacity } else { 0 },
                    "cdf_allocated_bytes": mw_cache_len * std::mem::size_of::<f32>(),
                    "compact_cdf": compact.enabled, "normalized_cdf": use_mw_normalized,
                    "minimal_multiway_metadata": use_multiway && !use_mw_prepared,
                    "batch_policy": mw_reference_source,
                    "literal_reference_multiway_batch": mw_literal_reference.map(|r|r.batch),
                    "literal_reference_hu_cache_enabled": mw_literal_reference.map(|r|r.use_eq_cache),
                    "reference_multiway_batch": mw_reference.as_ref().map(|r| r.batch),
                    "reference_hu_cache_enabled": mw_reference.as_ref().map(|r| r.use_eq_cache),
                    "hu_equity_cache_enabled": use_eq_cache,
                    "hu_equity_cache_slots": if use_eq_cache { eq_plan.blocks.len() } else { 0 },
                    "hu_equity_cache_allocated_bytes": eq_cache_len * std::mem::size_of::<f32>(),
                })
            );
        }

        let k = Kernels {
            init: kernel("pf_init_root")?,
            down: kernel("pf_down")?,
            // Separate entry points keep the generic table-size fallback's
            // register budget independent of specialized kernels.
            terminal: kernel(match s.n {
                2 => "pf_terminal_2",
                6 => "pf_terminal_6",
                8 => "pf_terminal_8",
                _ => "pf_terminal",
            })?,
            reach_mass: Kernel::new(&pipelines, "pf_reach_mass", 128)?,
            equities: kernel("pf_equities")?,
            multiway_cdf: Kernel::new(
                &pipelines,
                if use_mw_normalized {
                    "pf_multiway_cdf"
                } else {
                    "pf_multiway_cdf_direct"
                },
                128,
            )?,
            multiway_normalize: kernel("pf_multiway_normalize")?,
            multiway_clear_active: kernel("pf_multiway_clear_active")?,
            multiway_prepare: kernel("pf_multiway_prepare")?,
            multiway_terminal: kernel(if use_mw_prepared {
                "pf_multiway_terminal"
            } else {
                "pf_multiway_terminal_minimal"
            })?,
            side_pot_terminal: kernel("pf_side_pot_terminal")?,
            leaf_terminal: kernel("pf_leaf_terminal")?,
            side_pot_multiway: kernel("pf_side_pot_multiway")?,
            three_way_terminal: kernel("pf_three_way_terminal")?,
            up: kernel("pf_up")?,
            discount: kernel("pf_discount_nodes")?,
            copy: kernel("pf_copy")?,
        };
        // The reach totals reproduce a 128-lane addition tree exactly.
        if k.reach_mass.width != 128 {
            return Err(format!(
                "metal: pf_reach_mass needs 128 threads per threadgroup, the device allows {}",
                k.reach_mass.width
            ));
        }
        let null = || dzero(&device, 0);
        let mut gpu = PreflopGpu {
            d_kind: dbuf(&device, &kind),
            d_actor: dbuf(&device, &actor),
            d_na: dbuf(&device, &na),
            d_off: dbuf(&device, &off),
            d_cstart: dbuf(&device, &cstart),
            d_children: dbuf(&device, &s.children),
            d_live: dbuf(&device, &live),
            d_winner: dbuf(&device, &winner),
            d_potf: dbuf(&device, &potf),
            d_pots: dbuf(&device, &pots),
            d_inv: dbuf(&device, &inv),
            d_rw: dbuf(&device, &rw),
            d_potg: dbuf(&device, &potg),
            d_calib: dbuf(&device, &calib),
            d_cbase: dbuf(&device, &cbase),
            clip_lo,
            clip_hi,
            d_eq: dbuf(&device, &eq),
            eq_channels,
            eq_cache_stride: (eq_plan.blocks.len() * NUM_CLASSES) as u64,
            d_eq_slots: dbuf(&device, &eq_plan.slots),
            d_eq_blocks: dbuf(&device, &eq_plan.blocks),
            d_eq_work: dbuf(&device, &eq_plan.work),
            d_eq_cache: dzero(&device, eq_cache_len * 4),
            eq_spans: eq_plan.spans,
            use_eq_cache: use_eq_cache as i32,
            d_mw_order: dbuf(
                &device,
                s.multiway
                    .as_ref()
                    .map(|m| m.order.as_slice())
                    .unwrap_or(&[0]),
            ),
            d_mw_lower: dbuf(
                &device,
                s.multiway
                    .as_ref()
                    .map(|m| m.lower.as_slice())
                    .unwrap_or(&[0]),
            ),
            d_mw_upper: dbuf(
                &device,
                s.multiway
                    .as_ref()
                    .map(|m| m.upper.as_slice())
                    .unwrap_or(&[0]),
            ),
            d_mw_slots: dbuf(&device, &mw_plan.slots),
            d_mw_blocks: dbuf(&device, &mw_plan.blocks),
            d_mw_work: dbuf(&device, &mw_plan.work),
            d_mw_cdf: dzero(&device, mw_cache_len * 4),
            d_mw_normalized: if use_mw_prepared {
                dzero(&device, mw_normalized_len * 4)
            } else {
                null()
            },
            use_mw_normalized,
            use_mw_prepared,
            d_mw_compact: if use_mw_prepared {
                dbuf(&device, &compact.map)
            } else {
                null()
            },
            mw_union_slots: mw_plan.blocks.len() as u32,
            use_mw_compact: compact.enabled as i32,
            d_mw_terms: up_or(&device, &mw_ordinary, 0u32),
            d_mw_active: if use_mw_prepared {
                dzero(&device, mw_active_len * 4)
            } else {
                null()
            },
            d_mw_prob: if use_mw_prepared {
                dzero(&device, mw_prob_len * 4)
            } else {
                null()
            },
            mw_spans: mw_plan.spans,
            mw_batch: mw_batch as u32,
            mw_nterms: mw_ordinary.len() as u32,
            d_sp_terms: dbuf(&device, &sp.terms),
            d_sp_start: dbuf(&device, &sp.start),
            d_sp_amount: dbuf(&device, &sp.amount),
            d_sp_mask: dbuf(&device, &sp.mask),
            d_sp_bal: dbuf(&device, &sp.bal),
            d_sp_prob: dzero(&device, sp.coupled.max(1) * 4),
            sp_nterms: sp.count as u32,
            sp_ncoupled: sp.coupled as u32,
            d_leaf_terms: up_or(&device, leaf_terms, 0u32),
            d_leaf_seats: dbuf(&device, &leaf_seats),
            d_leaf_corr: dbuf(&device, &leaf_corr),
            leaf_nterms: leaf_terms.len() as u32,
            leaf_version: s.leaf_version(),
            d_tw_terms: up_or(&device, &tw_terms, 0u32),
            d_tw_ew: dbuf(&device, tw_table.map_or(&[0f32][..], |t| t.arrays().0)),
            d_tw_w: dbuf(&device, tw_table.map_or(&[0f32][..], |t| t.arrays().1)),
            tw_nterms: tw_terms.len() as u32,
            use_tw: tw_table.is_some() as i32,
            use_multiway: use_multiway as i32,
            d_cprob: dbuf(&device, &cprob),
            n_act: act_nodes.len() as u32,
            d_act_nodes: dbuf(&device, act_nodes),
            d_terms: dbuf(&device, &terms),
            d_src: dbuf(&device, &src),
            d_foff: dbuf(&device, &foff),
            d_forced: up_or(&device, &forced, 0f32),
            static_seats,
            constrained_br: (0..np).map(|p| s.constrained_br(p)).collect(),
            d_regrets: dbuf(&device, regs_dev),
            d_strat: dbuf(&device, strat_dev),
            d_reach_src: dbuf(&device, &reach_src),
            d_reach: dzero(&device, reach_blocks * NUM_CLASSES * 4),
            d_reach_mass: dzero(&device, reach_blocks * 4),
            d_val_slot: dbuf(&device, &values.slots),
            d_val: dzero(&device, values.blocks * NUM_CLASSES * 4),
            spans,
            nterms: terms.len() as u32,
            np: np as i32,
            arena_len,
            d_eval_roots: dzero(&device, 2 * np * NUM_CLASSES * 4),
            icm: icm_gpu,
            removal: removal_gpu,
            rnr: rnr_gpu,
            large: None,
            k,
            _pipelines: pipelines,
            queue,
            _device: device,
        };
        if let Some(selected) = large {
            gpu.large = Some(Box::new(large_game::Device::new(&gpu, selected)));
        }
        Ok(gpu)
    }

    fn rec(&self) -> Rec<'static> {
        Rec::new(&self.queue, None, [0.0; 3])
    }

    /// One full pass for traverser `p`. mode 0 updates regrets/strategy;
    /// 1 evaluates the average strategy; 2 is best response vs average.
    fn sweep(&self, rec: &mut Rec, p: i32, mode: i32) -> Result<(), String> {
        if let Some(large) = &self.large {
            return self.large_sweep(rec, large, p, mode);
        }
        self.down(rec, mode, p)?;
        self.terminals(rec, p)?;
        self.up(rec, p, mode)
    }

    /// Reach and sigma depend on the strategy source, not the traverser.
    /// Evaluation modes 1 and 2 both use the same average strategy.
    fn down(&self, rec: &mut Rec, mode: i32, p: i32) -> Result<(), String> {
        let np = self.np;
        let (grid, width) = cfg(4);
        go(rec, &self.k.init, grid, width, |a| {
            a.b(&self.d_cprob).b(&self.d_reach).v(np);
        })?;
        for &(start, count) in &self.spans {
            if count == 0 {
                continue;
            }
            let (grid, width) = cfg(count);
            go(rec, &self.k.down, grid, width, |a| {
                a.b(&self.d_act_nodes)
                    .v(start as i32)
                    .v(count as i32)
                    .b(&self.d_actor)
                    .b(&self.d_na)
                    .b(&self.d_off)
                    .b(&self.d_cstart)
                    .b(&self.d_children)
                    .b(&self.d_regrets)
                    .b(&self.d_strat)
                    .b(&self.d_src)
                    .b(&self.d_foff)
                    .b(&self.d_forced)
                    .b(&self.d_reach_src)
                    .b(&self.d_reach)
                    .v(np)
                    .v(mode);
            })?;
        }
        self.reach_mass(rec)?;
        let which = if mode == 0 { p as usize } else { np as usize };
        self.refresh_eq_cache(rec, which)
    }

    /// Every reach block's total (128 threads, the original addition tree).
    fn reach_mass(&self, rec: &mut Rec) -> Result<(), String> {
        let blocks = self.d_reach_mass.len_of::<f32>() as u32;
        let (grid, _) = cfg(blocks);
        go(rec, &self.k.reach_mass, grid, 128, |a| {
            a.b(&self.d_reach).b(&self.d_reach_mass);
        })
    }

    /// Recompute the heads-up equity cache from the current reach for
    /// span `which` (a seat's update pass, or `np` for every seat).
    fn refresh_eq_cache(&self, rec: &mut Rec, which: usize) -> Result<(), String> {
        if self.use_eq_cache == 0 {
            return Ok(());
        }
        let (start, count) = self.eq_spans[which];
        if count == 0 {
            return Ok(());
        }
        for channel in 0..self.eq_channels {
            let at = channel * NUM_CLASSES * NUM_CLASSES;
            // With blockers the cache holds the removal-weighted sums
            // pf_removal_heads_up reads.
            let tables = self.removal.as_ref().map_or(&self.d_eq, |r| &r.d_eq_w);
            let cache_at = channel * self.eq_cache_stride as usize;
            let (grid, width) = cfg(count);
            go(rec, &self.k.equities, grid, width, |a| {
                a.b(&self.d_eq_work)
                    .v(start)
                    .b(&self.d_eq_blocks)
                    .b_at(tables, at)
                    .b(&self.d_reach)
                    .b(&self.d_reach_mass)
                    .b_at(&self.d_eq_cache, cache_at);
            })?;
        }
        Ok(())
    }

    fn terminals(&self, rec: &mut Rec, p: i32) -> Result<(), String> {
        self.terminals_masked(rec, p, 1)
    }

    fn terminals_masked(&self, rec: &mut Rec, p: i32, gate: i32) -> Result<(), String> {
        self.icm_prepare(rec, p)?;
        self.ordinary_terminals(rec, p)?;
        self.multiway_terminals(rec, p, gate)?;
        self.removal_scale(rec, p)
    }

    fn ordinary_terminals(&self, rec: &mut Rec, p: i32) -> Result<(), String> {
        let tcount = self.nterms as i32;
        let np = self.np;
        let (grid, width) = cfg(self.nterms);
        go(rec, &self.k.terminal, grid, width, |a| {
            a.b(&self.d_terms)
                .v(tcount)
                .v(p)
                .v(np)
                .b(&self.d_kind)
                .b(&self.d_live)
                .b(&self.d_winner)
                .b(&self.d_potf)
                .b(&self.d_pots)
                .b(&self.d_inv)
                .b(&self.d_rw)
                .b(&self.d_potg)
                .b(&self.d_calib)
                .b(&self.d_cbase)
                .v(self.clip_lo)
                .v(self.clip_hi)
                .b(&self.d_eq)
                .b(&self.d_reach_src)
                .b(&self.d_reach)
                .b(&self.d_reach_mass)
                .b(&self.d_eq_slots)
                .b(&self.d_eq_cache)
                .v(self.use_eq_cache)
                .v(self.eq_cache_stride)
                .v(self.use_multiway)
                .b(&self.d_val_slot)
                .b(&self.d_val);
        })?;
        self.removal_heads_up(rec, p)?;
        if self.sp_nterms > 0 {
            go(
                rec,
                &self.k.side_pot_terminal,
                (self.sp_nterms as u64, 1, 1),
                192,
                |a| {
                    a.b(&self.d_sp_terms)
                        .v(p)
                        .v(np)
                        .b(&self.d_live)
                        .b(&self.d_inv)
                        .b(&self.d_sp_start)
                        .b(&self.d_sp_amount)
                        .b(&self.d_sp_mask)
                        .b(&self.d_sp_bal)
                        .b(&self.d_eq)
                        .b(&self.d_reach_src)
                        .b(&self.d_reach)
                        .b(&self.d_reach_mass)
                        .v(self.use_multiway)
                        .v(self.use_tw)
                        .b(&self.d_tw_ew)
                        .b(&self.d_tw_w)
                        .b(&self.d_val_slot)
                        .b(&self.d_val);
                },
            )?;
        }
        if self.leaf_nterms > 0 {
            go(
                rec,
                &self.k.leaf_terminal,
                (self.leaf_nterms as u64, 1, 1),
                192,
                |a| {
                    a.b(&self.d_leaf_terms)
                        .v(self.leaf_nterms)
                        .v(p)
                        .v(np)
                        .b(&self.d_leaf_seats)
                        .b(&self.d_potg)
                        .b(&self.d_reach_src)
                        .b(&self.d_reach_mass)
                        .b(&self.d_leaf_corr)
                        .b(&self.d_val_slot)
                        .b(&self.d_val);
                },
            )?;
        }
        if self.tw_nterms > 0 {
            go(
                rec,
                &self.k.three_way_terminal,
                (self.tw_nterms as u64, 1, 1),
                192,
                |a| {
                    a.b(&self.d_tw_terms)
                        .v(p)
                        .v(np)
                        .b(&self.d_live)
                        .b(&self.d_pots)
                        .b(&self.d_inv)
                        .b(&self.d_tw_ew)
                        .b(&self.d_tw_w)
                        .b(&self.d_reach_src)
                        .b(&self.d_reach)
                        .b(&self.d_reach_mass)
                        .b(&self.d_val_slot)
                        .b(&self.d_val);
                },
            )?;
        }
        Ok(())
    }

    fn multiway_terminals(&self, rec: &mut Rec, p: i32, gate: i32) -> Result<(), String> {
        if self.use_multiway == 0 {
            return Ok(());
        }
        let (work_start, work_count) = self.mw_spans[p as usize];
        if work_count == 0 {
            return Ok(());
        }
        let np = self.np;
        // Minimal metadata has neither active flags nor prepared probabilities.
        // Force gate=0 so direct CDF never reads the empty active buffer.
        let gate = if self.use_mw_prepared { gate } else { 0 };
        let slot_count = self.d_mw_active.len_of::<u32>() as u32;
        if self.use_mw_prepared {
            if gate != 0 {
                go(
                    rec,
                    &self.k.multiway_clear_active,
                    (slot_count.div_ceil(256) as u64, 1, 1),
                    256,
                    |a| {
                        a.b(&self.d_mw_active).v(slot_count);
                    },
                )?;
            }
            if self.mw_nterms > 0 {
                go(
                    rec,
                    &self.k.multiway_prepare,
                    (self.mw_nterms.div_ceil(256) as u64, 1, 1),
                    256,
                    |a| {
                        a.b(&self.d_mw_terms)
                            .v(self.mw_nterms)
                            .v(p)
                            .v(np)
                            .b(&self.d_live)
                            .b(&self.d_reach_src)
                            .b(&self.d_reach_mass)
                            .b(&self.d_mw_slots)
                            .b(&self.d_mw_active)
                            .b(&self.d_mw_prob)
                            .v(gate);
                    },
                )?;
            }
            // Side-pot terminals mark the CDF slots their pots read.
            if self.sp_ncoupled > 0 {
                go(
                    rec,
                    &self.k.multiway_prepare,
                    (self.sp_ncoupled.div_ceil(256) as u64, 1, 1),
                    256,
                    |a| {
                        a.b(&self.d_sp_terms)
                            .v(self.sp_ncoupled)
                            .v(p)
                            .v(np)
                            .b(&self.d_live)
                            .b(&self.d_reach_src)
                            .b(&self.d_reach_mass)
                            .b(&self.d_mw_slots)
                            .b(&self.d_mw_active)
                            .b(&self.d_sp_prob)
                            .v(gate);
                    },
                )?;
            }
        }
        // Rebuild for every terminals call, even when evaluation disables
        // active gating. Test/manual reach replacement must not reuse stale data.
        if self.use_mw_normalized {
            go(
                rec,
                &self.k.multiway_normalize,
                (work_count as u64, 1, 1),
                192,
                |a| {
                    a.b(&self.d_mw_work)
                        .v(work_start)
                        .b(&self.d_mw_blocks)
                        .b(&self.d_reach)
                        .b(&self.d_reach_mass)
                        .b(&self.d_mw_active)
                        .v(gate)
                        .v(self.use_mw_compact)
                        .b(&self.d_mw_normalized);
                },
            )?;
        }
        let samples = super::multiway::SAMPLES as u32;
        // particles per threadgroup: one per SIMD-group (4 at CUDA's 128)
        let per_group = (self.k.multiway_cdf.width / 32) as u32;
        for sample_start in (0..samples).step_by(self.mw_batch as usize) {
            let sample_count = self.mw_batch.min(samples - sample_start);
            go(
                rec,
                &self.k.multiway_cdf,
                (
                    work_count as u64,
                    sample_count.div_ceil(per_group) as u64,
                    1,
                ),
                self.k.multiway_cdf.width,
                |a| {
                    a.b(&self.d_mw_work)
                        .v(work_start)
                        .b(&self.d_mw_blocks)
                        .b(&self.d_mw_order)
                        .b(if self.use_mw_normalized {
                            &self.d_mw_normalized
                        } else {
                            &self.d_reach
                        })
                        .b(&self.d_reach_mass)
                        .b(&self.d_mw_active)
                        .v(gate)
                        .v(self.use_mw_compact)
                        .b(&self.d_mw_cdf)
                        .v(sample_start)
                        .v(sample_count)
                        .v(self.mw_batch);
                },
            )?;
            if self.mw_nterms > 0 {
                let (grid, _) = cfg(self.mw_nterms);
                go(rec, &self.k.multiway_terminal, grid, 192, |a| {
                    a.b(&self.d_mw_terms)
                        .v(p)
                        .v(np)
                        .b(&self.d_live)
                        .b(&self.d_pots)
                        .b(&self.d_inv)
                        .b(&self.d_reach_src)
                        .b(if self.use_mw_prepared {
                            &self.d_mw_prob
                        } else {
                            &self.d_reach_mass
                        })
                        .b(&self.d_mw_slots)
                        .b(&self.d_mw_compact)
                        .v(self.mw_union_slots)
                        .v(self.use_mw_compact)
                        .b(&self.d_mw_cdf)
                        .b(&self.d_mw_lower)
                        .b(&self.d_mw_upper)
                        .v(sample_start)
                        .v(sample_count)
                        .v(self.mw_batch)
                        .v(samples)
                        .b(&self.d_val_slot)
                        .b(&self.d_val);
                })?;
            }
            if self.sp_ncoupled > 0 {
                go(
                    rec,
                    &self.k.side_pot_multiway,
                    (self.sp_ncoupled as u64, 1, 1),
                    192,
                    |a| {
                        a.b(&self.d_sp_terms)
                            .v(p)
                            .v(np)
                            .b(&self.d_live)
                            .b(&self.d_sp_start)
                            .b(&self.d_sp_amount)
                            .b(&self.d_sp_mask)
                            .b(&self.d_reach_src)
                            .b(&self.d_reach_mass)
                            .b(&self.d_mw_slots)
                            .b(&self.d_mw_compact)
                            .v(self.mw_union_slots)
                            .v(self.use_mw_compact)
                            .b(&self.d_mw_cdf)
                            .b(&self.d_mw_lower)
                            .b(&self.d_mw_upper)
                            .v(sample_start)
                            .v(sample_count)
                            .v(self.mw_batch)
                            .v(samples)
                            .v(self.use_tw)
                            .b(&self.d_val_slot)
                            .b(&self.d_val);
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Only action-node values are overwritten. Terminal values and reach
    /// stay available for another read-only evaluation of this seat.
    fn up(&self, rec: &mut Rec, p: i32, mode: i32) -> Result<(), String> {
        let np = self.np;
        for &(start, count) in self.spans.iter().rev() {
            if count == 0 {
                continue;
            }
            let (grid, width) = cfg(count);
            go(rec, &self.k.up, grid, width, |a| {
                a.b(&self.d_act_nodes)
                    .v(start as i32)
                    .v(count as i32)
                    .v(p)
                    .v(np)
                    .v(mode)
                    .b(&self.d_actor)
                    .b(&self.d_na)
                    .b(&self.d_off)
                    .b(&self.d_cstart)
                    .b(&self.d_children)
                    .b(&self.d_src)
                    .b(&self.d_foff)
                    .b(&self.d_forced)
                    .b(&self.d_reach_src)
                    .b(&self.d_reach)
                    .b(&self.d_regrets)
                    .b(&self.d_strat)
                    .b(&self.d_val_slot)
                    .b(&self.d_val);
            })?;
        }
        Ok(())
    }

    /// DCFR discounting of `count` action nodes listed in `nodes`, with
    /// arena offsets `off` and seat modes `src` (frozen sums kept).
    #[allow(clippy::too_many_arguments)]
    fn discount(
        &self,
        rec: &mut Rec,
        nodes: &DBuf,
        count: i32,
        off: &DBuf,
        src: &DBuf,
        pos: f32,
        neg: f32,
        sd: f32,
    ) -> Result<(), String> {
        let (grid, width) = cfg(count as u32);
        go(rec, &self.k.discount, grid, width, |a| {
            a.b(nodes)
                .v(count)
                .b(&self.d_na)
                .b(off)
                .b(src)
                .b(&self.d_regrets)
                .b(&self.d_strat)
                .v(pos)
                .v(neg)
                .v(sd);
        })
    }

    /// The DCFR factors of iteration `t` (after the increment), as the CPU.
    fn factors(iteration: u32) -> (f32, f32, f32) {
        let t = iteration as f64;
        let pos = (t.powf(1.5) / (t.powf(1.5) + 1.0)) as f32;
        let neg = 0.5f32;
        let sd = ((t / (t + 1.0)).powi(2)) as f32;
        (pos, neg, sd)
    }

    /// One DCFR iteration: sequential alternating updates per player (same
    /// semantics as the CPU), then the discount kernel. Bumps s.iteration.
    pub fn iterate(&mut self, s: &mut PreflopSolver) -> Result<(), String> {
        self.try_iterate(s, None).map(|_| ())
    }

    /// `iterate` with a cooperative stop checked between per-player sweeps;
    /// Ok(false) = interrupted (iteration count and discounting untouched,
    /// mirroring `PreflopSolver::try_iterate`).
    pub fn try_iterate(
        &mut self,
        s: &mut PreflopSolver,
        stop: Option<&AtomicBool>,
    ) -> Result<bool, String> {
        self.try_iterate_counter(&mut s.iteration, stop)
    }

    /// Device-owned learning without borrowing the published CPU solver.
    /// The caller must retain this counter across every device iteration and
    /// publish it with a successful arena download. It starts at the iteration
    /// used to construct this engine. Stop/error counter semantics are identical
    /// to `try_iterate`; interrupted sweeps are not rolled back.
    pub fn try_iterate_counter(
        &mut self,
        iteration: &mut u32,
        stop: Option<&AtomicBool>,
    ) -> Result<bool, String> {
        if self.rnr.is_some() {
            return self.try_iterate_rnr(iteration, stop);
        }
        let stopped = || stop.is_some_and(|f| f.load(Ordering::Relaxed));
        // One command buffer per iteration (CUDA launches one graph per seat
        // on one stream, then synchronizes): seats already queued when a stop
        // is seen run to completion, as on CUDA.
        let mut rec = self.rec();
        for p in 0..self.np {
            if self.static_seats[p as usize] {
                continue; // frozen / fully ruled: its own pass writes nothing
            }
            if stopped() {
                rec.finish()?;
                return Ok(false);
            }
            self.sweep(&mut rec, p, 0)?;
        }
        if stopped() {
            rec.finish()?;
            return Ok(false);
        }
        *iteration += 1;
        let (pos, neg, sd) = Self::factors(*iteration);
        // per action node (not flat over the arena): a frozen actor's
        // strategy sums are its play and must not decay — same rule as the
        // CPU's iterate()
        self.discount(
            &mut rec,
            &self.d_act_nodes,
            self.n_act as i32,
            &self.d_off,
            &self.d_src,
            pos,
            neg,
            sd,
        )?;
        rec.finish()?;
        Ok(true)
    }

    /// The root's 169 values of the last up sweep (all GPU work finished).
    fn root_values(&self) -> Vec<f32> {
        // SAFETY: shared buffer, no command buffer in flight (callers finish).
        unsafe { dev::view::<f32>(&self.d_val, NUM_CLASSES) }.to_vec()
    }

    /// Combine the root values into a scalar EV (the last sweep must have
    /// finished).
    fn root_dot(&self) -> f64 {
        let v = self.root_values();
        (0..NUM_CLASSES)
            .map(|h| class_prob(h) as f64 * v[h] as f64)
            .sum()
    }

    /// Per-player best-response gaps and average-strategy EVs (bb).
    pub fn gaps_and_evs(&mut self) -> Result<(Vec<f64>, Vec<f64>), String> {
        if self.rnr.is_some() {
            return self.rnr_gaps_and_evs();
        }
        let mut rec = self.rec();
        self.queue_evaluation(&mut rec)?;
        rec.finish()?;
        // SAFETY: shared buffer, the evaluation has finished.
        let roots = unsafe { self.d_eval_roots.host::<f32>() }.to_vec();
        let dot = |values: &[f32]| {
            values[..NUM_CLASSES]
                .iter()
                .enumerate()
                .fold(0f64, |total, (h, &v)| {
                    total + class_prob(h) as f64 * v as f64
                })
        };
        let mut gaps = Vec::with_capacity(self.np as usize);
        let mut evs = Vec::with_capacity(self.np as usize);
        for p in 0..self.np as usize {
            let off = 2 * p * NUM_CLASSES;
            let br = dot(&roots[off..off + NUM_CLASSES]);
            let avg = dot(&roots[off + NUM_CLASSES..off + 2 * NUM_CLASSES]);
            gaps.push(br - avg);
            evs.push(avg);
        }
        Ok((gaps, evs))
    }

    fn queue_evaluation(&self, rec: &mut Rec) -> Result<(), String> {
        if let Some(large) = &self.large {
            return self.large_queue_evaluation(rec, large);
        }
        self.down(rec, 1, -1)?;
        for p in 0..self.np {
            // Average reaches are typically dense: avoid mask atomics here.
            self.terminals_masked(rec, p, 0)?;
            for (slot, mode) in [
                if self.constrained_br[p as usize] {
                    3
                } else {
                    2
                },
                1,
            ]
            .into_iter()
            .enumerate()
            {
                self.up(rec, p, mode)?;
                let off = (2 * p as usize + slot) * NUM_CLASSES;
                go(rec, &self.k.copy, (1, 1, 1), 192, |a| {
                    a.b(&self.d_val)
                        .b_at(&self.d_eval_roots, off)
                        .v(NUM_CLASSES as u32);
                })?;
            }
        }
        Ok(())
    }

    /// Copy the arenas back so node_view/export/browse see the GPU solve.
    pub fn sync_to_cpu(&self, s: &mut PreflopSolver) -> Result<(), String> {
        if self.arena_len == 0 {
            return Ok(());
        }
        // Every call that queues GPU work waits for it, so the shared
        // buffers are at rest. The trust dial's free arenas go first, so a
        // failure there leaves the CPU snapshot as it was.
        self.rnr_sync_to_cpu(s)?;
        // SAFETY: shared buffers at rest; &mut PreflopSolver → no
        // concurrent traversal; the main arenas only (the trust dial's free
        // arenas follow them).
        unsafe {
            let regs = dev::view::<f32>(&self.d_regrets, self.arena_len);
            let strat = dev::view::<f32>(&self.d_strat, self.arena_len);
            s.regrets.slice_mut().copy_from_slice(regs);
            s.strat_sum.slice_mut().copy_from_slice(strat);
        }
        Ok(())
    }

    /// Upload the host's learned corrections after `refresh_leaf_values`,
    /// `leaf_measure_begin` or `leaf_measure_end` (no-op when they have not
    /// changed since the last upload).
    pub fn upload_leaf_corr(&mut self, s: &PreflopSolver) -> Result<(), String> {
        let Some((nodes, _, corr)) = s.leaf_terminals() else {
            return Ok(());
        };
        if s.leaf_version() == self.leaf_version || corr.is_empty() {
            return Ok(());
        }
        if nodes.len() as u32 != self.leaf_nterms || corr.len() != self.d_leaf_corr.len_of::<f32>()
        {
            return Err("learned terminals changed under the GPU engine".into());
        }
        // No GPU work is in flight between calls.
        dev::write(&self.d_leaf_corr, corr);
        self.leaf_version = s.leaf_version();
        Ok(())
    }

    /// The trust dial's readout from the device (None off the dial).
    pub fn trust_readout(&mut self) -> Option<Result<crate::preflop::rnr::PfTrustReadout, String>> {
        self.rnr.as_ref()?;
        Some(self.rnr_readout())
    }
}
