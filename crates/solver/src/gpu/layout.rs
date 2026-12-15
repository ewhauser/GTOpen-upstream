#![allow(dead_code)] // shared with the CUDA engine; parts land with each Metal capability
//! Host-side layout choice and memory accounting for the heads-up GPU
//! solver: which buffers a solve allocates, whether they fit a budget and
//! how the tree is split into first-layer card groups when they do not. No
//! device calls, so every GPU backend shares one set of numbers.

use super::plan::{GpuPlan, HuLayout, PlanOptions};
use crate::cfr::Solver;

/// VRAM a plan must leave free on top of its buffers (the budget checks).
pub(super) const HEADROOM: u64 = 512 * 1024 * 1024;

/// Device bytes of the lock-sigma buffer `update_locks` uploads for `solver`
/// (at least one word: device buffers are never empty).
pub(super) fn lock_payload_bytes(solver: &Solver) -> u64 {
    solver.locks.values().map(Vec::len).sum::<usize>().max(1) as u64 * 4
}

/// Device bytes of the fit buffers `update_fits` uploads for `solver` (one
/// stride plus two index words per fit, at least one fit's worth).
pub(super) fn fit_payload_bytes(solver: &Solver) -> u64 {
    solver.fit_entries().len().max(1) as u64 * (FIT_STRIDE as u64 + 2) * 4
}

/// Lock and fit payloads together (see [`PAYLOAD_PLACEHOLDER`]).
pub(super) fn payload_bytes(solver: &Solver) -> u64 {
    lock_payload_bytes(solver) + fit_payload_bytes(solver)
}

/// The part of [`payload_bytes`] that `GpuPlan::table_bytes` already counts:
/// one lock-sigma word, one fit stride and its two index words.
pub(super) const PAYLOAD_PLACEHOLDER: u64 = (1 + FIT_STRIDE as u64 + 2) * 4;

/// Layout choices for [`GpuSolver::with_options`] and [`estimate_hu_bytes`].
/// `None` fields take the defaults described on each.
#[derive(Clone, Debug, Default)]
pub struct HuGpuOptions {
    /// VRAM budget in bytes. None: the device's free memory
    /// ([`vram_info_mb`]); unlimited when it cannot be queried. The check
    /// counts every device buffer, including the solver's actual lock and fit
    /// payloads, and stays in force after construction: `update_locks`,
    /// `update_fits` and the trust readout's read-reach buffer refuse an
    /// allocation that would exceed it (before allocating anything).
    /// [`GpuSolver::new_with_budget`] keeps the upstream rule instead: checked
    /// once, at construction.
    pub budget_bytes: Option<u64>,
    /// Terminal cfvs in the per-level scratch (plan.rs `PlanOptions`).
    /// None: on unless the game is general-sum (rake / ICM) or "trust the
    /// read" is active, the two cases whose evaluations reuse terminal
    /// values. Forcing it on is always correct: evaluations then recompute
    /// the terminals they would have reused.
    pub terminal_scratch: Option<bool>,
    /// Whole-tree action arenas (direct DMA) instead of the compact packing of
    /// reached nodes. None: full when the host store is f32 and it fits the
    /// budget (the upstream rule); turn-grouped layouts use compact arenas
    /// unless this is Some(true). Some(true) requires f32 host storage.
    pub full_arenas: Option<bool>,
    /// Sweep the subtrees below the first chance layer (turn cards for a flop
    /// root, river cards for a turn root) in groups of at most this many
    /// cards, so that only one group's reach and cfv scratch is on the device
    /// at a time (`GpuPlan::regroup`; same arithmetic, bit for bit). None:
    /// the resident layout when it fits the budget, otherwise the fewest
    /// groups that fit. Some(0): never group (the upstream layout). Turn
    /// groups keep terminal cfvs in the scratch and refuse locks, fits and
    /// "trust the read".
    pub max_cards_per_group: Option<usize>,
}

/// What [`estimate_hu_layout`] predicts [`GpuSolver::with_options`] does.
#[derive(Clone, Debug, Default)]
pub struct HuGpuEstimate {
    /// Device bytes of the chosen layout; when nothing fits, of the smallest
    /// layout tried (one first-layer card per group, or resident).
    pub bytes: HuGpuBytes,
    /// First-layer card groups of that layout (empty = resident).
    pub groups: Vec<Vec<u8>>,
    /// The budget admits the layout.
    pub fits: bool,
    /// `with_options`' error when it does not.
    pub error: Option<String>,
}

/// Device bytes of a heads-up GPU solve by buffer class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct HuGpuBytes {
    /// Regret + strategy arenas (f32).
    pub arenas: u64,
    /// Both players' reach buffers.
    pub reach: u64,
    /// Counterfactual values (resident terminals + per-level scratch).
    pub cfv: u64,
    /// Read-only tables: per-node arrays, work lists, hands, river tables.
    pub tables: u64,
    /// "Trust the read" extras (read reach, free villain arenas); 0 otherwise.
    pub read: u64,
    /// Free memory the budget check keeps on top (512 MiB).
    pub headroom: u64,
}

impl HuGpuBytes {
    pub fn total(&self) -> u64 {
        self.arenas + self.reach + self.cfv + self.tables + self.read + self.headroom
    }
}

pub(super) fn auto_terminal_scratch(solver: &Solver) -> bool {
    !solver.spot.tree.config.general_sum() && solver.rnr_active().is_none()
}

/// What [`GpuSolver::with_options`] would allocate for `spot` with f32 host
/// storage, no "trust the read" and no locks or fits (CPU only: builds the
/// plan, no CUDA).
/// Budget None: unlimited (so `max_cards_per_group: None` never groups).
pub fn estimate_hu_bytes(spot: &crate::game::Spot, use_iso: bool, o: &HuGpuOptions) -> HuGpuBytes {
    estimate_hu_layout(spot, use_iso, o).bytes
}

/// [`estimate_hu_bytes`] with the chosen first-layer card groups and
/// whether the budget admits the layout (CPU only).
pub fn estimate_hu_layout(
    spot: &crate::game::Spot,
    use_iso: bool,
    o: &HuGpuOptions,
) -> HuGpuEstimate {
    let terminal_scratch = o
        .terminal_scratch
        .unwrap_or(!spot.tree.config.general_sum());
    let plan = GpuPlan::build_with(spot, use_iso, &PlanOptions { terminal_scratch });
    let blocker = (o.terminal_scratch == Some(false)).then_some("terminal cfvs forced resident");
    let budget = o.budget_bytes.unwrap_or(u64::MAX);
    match choose_layout(spot, &plan, o, budget, true, false, None, blocker, 0) {
        Ok(c) => HuGpuEstimate {
            bytes: c.bytes,
            groups: c.groups.map(|(_, g)| g).unwrap_or_default(),
            fits: true,
            error: None,
        },
        Err(n) => HuGpuEstimate {
            bytes: n.bytes,
            groups: n.groups,
            fits: false,
            error: Some(n.msg),
        },
    }
}

/// End of `choose_layout`'s error when not even single-card groups fit.
pub(super) const ONE_CARD_PER_GROUP: &str = " even with one first-layer card per group";

/// The low-memory layouts [`GpuSolver::new_auto`] falls back to.
pub(super) fn low_memory_options(
    budget_bytes: Option<u64>,
    max_cards_per_group: Option<usize>,
) -> HuGpuOptions {
    HuGpuOptions {
        budget_bytes,
        terminal_scratch: Some(true),
        full_arenas: None,
        max_cards_per_group,
    }
}

/// The least VRAM [`GpuSolver::new_auto`] can solve `spot` in (one
/// first-layer card per group, its last resort), with the 512 MiB the budget
/// check keeps free. For a solve without node locks, fits or "trust the
/// read". CPU only: builds the plan, no CUDA.
pub fn estimate_low_memory_bytes(spot: &crate::game::Spot, use_iso: bool) -> u64 {
    estimate_hu_layout(spot, use_iso, &low_memory_options(None, Some(1)))
        .bytes
        .total()
}

/// The device layout of a resident `plan`: arenas full or compact, and
/// optionally first-layer card groups (the layout and the groups for
/// `GpuPlan::regroup`).
pub(super) struct LayoutChoice {
    pub(super) full_arenas: bool,
    pub(super) groups: Option<(HuLayout, Vec<Vec<u8>>)>,
    pub(super) bytes: HuGpuBytes,
}

/// No layout fits: the error, and the smallest layout tried.
pub(super) struct NoFit {
    pub(super) msg: String,
    pub(super) bytes: HuGpuBytes,
    pub(super) groups: Vec<Vec<u8>>,
}

pub(super) fn nofit_msg(need: u64, budget: u64) -> String {
    format!(
        "spot needs ~{:.0} MB VRAM (budget {:.0} MB)",
        need as f64 / 1e6,
        budget as f64 / 1e6
    )
}

/// Pick the layout for `plan` (built resident, with the requested terminal
/// scratch) under `budget`: resident first unless `max_cards_per_group`
/// asks for groups, then the fewest first-layer card groups that fit
/// (greedy over the cards in order; one card per group as the last try).
/// `legacy`: the upstream budget rule (no tables in the check, no groups).
/// `rnr_villain`: "trust the read" extras on the resident layout.
/// `blocker`: why groups are unavailable (locks, fits, trust the read,
/// terminal cfvs forced resident).
#[allow(clippy::too_many_arguments)]
pub(super) fn choose_layout(
    spot: &crate::game::Spot,
    plan: &GpuPlan,
    o: &HuGpuOptions,
    budget: u64,
    f32_store: bool,
    legacy: bool,
    rnr_villain: Option<usize>,
    blocker: Option<&str>,
    payload: u64,
) -> Result<LayoutChoice, NoFit> {
    let nofit = |msg: String, bytes: HuGpuBytes, groups: Vec<Vec<u8>>| NoFit { msg, bytes, groups };
    // `payload`: lock and fit bytes beyond the placeholders in table_bytes()
    let tables = plan.table_bytes() + payload;
    let check_tables = if legacy { 0 } else { tables };
    let staging = plan.staging_bytes();
    let ds = spot.tree.data_size;
    let full_bytes = (ds[0] + ds[1]) * 8;
    let compact_bytes = (plan.arena_elements[0] + plan.arena_elements[1]) as u64 * 8;
    if o.full_arenas == Some(true) && !f32_store {
        return Err(nofit(
            "full action arenas need f32 host storage".into(),
            HuGpuBytes::default(),
            Vec::new(),
        ));
    }
    // F32 stores already support cheap direct DMA. Prefer that path if it
    // fits, avoiding inactive host snapshots on warm full-precision solves.
    // Compressed stores benefit from packing and parallel readback anyway;
    // a tight F32 budget can use the same exact compact representation.
    let full = o
        .full_arenas
        .unwrap_or(f32_store && staging + full_bytes + check_tables + HEADROOM <= budget);
    // "trust the read" keeps a second copy of the villain's reach
    // and the free villain's own regret and strategy arenas
    let read = rnr_villain.map_or(0, |v| {
        let elements = if full {
            ds[v]
        } else {
            plan.arena_elements[v] as u64
        };
        (plan.reach_blocks[v] * plan.nh[v]) as u64 * 4 + elements * 8
    });
    let resident = HuGpuBytes {
        arenas: if full { full_bytes } else { compact_bytes },
        reach: (plan.reach_blocks[0] * plan.nh[0] + plan.reach_blocks[1] * plan.nh[1]) as u64 * 4,
        cfv: (plan.cfv_blocks * plan.nh_max) as u64 * 4,
        tables,
        read,
        headroom: HEADROOM,
    };
    let resident_need = staging + resident.arenas + read + check_tables + HEADROOM;
    let resident_choice = || {
        if resident_need <= budget {
            Ok(LayoutChoice {
                full_arenas: full,
                groups: None,
                bytes: resident,
            })
        } else {
            Err(nofit(
                nofit_msg(resident_need, budget),
                resident,
                Vec::new(),
            ))
        }
    };
    let k = o.max_cards_per_group;
    if legacy || k == Some(0) || (k.is_none() && resident_need <= budget) {
        return resident_choice();
    }
    if let Some(why) = blocker {
        return match k {
            Some(_) => Err(nofit(
                format!("turn-grouped GPU sweeps unavailable: {why}"),
                resident,
                Vec::new(),
            )),
            None => resident_choice(),
        };
    }
    let layout = HuLayout::from_plan(spot, plan);
    if layout.cards.is_empty() {
        return resident_choice(); // no chance layer below the root: nothing to group
    }
    let arenas = if o.full_arenas == Some(true) {
        full_bytes
    } else {
        compact_bytes
    };
    let grouped = |g: &[Vec<u8>]| {
        let (reach, cfv) = layout.grouped_staging(g);
        HuGpuBytes {
            arenas,
            reach,
            cfv,
            tables,
            read: 0,
            headroom: HEADROOM,
        }
    };
    let full_g = o.full_arenas == Some(true);
    let groups = match k {
        Some(k) => layout.chunks(k),
        None => {
            let fixed = arenas + tables + HEADROOM;
            let singles = layout.chunks(1);
            match budget
                .checked_sub(fixed)
                .and_then(|scratch| layout.group_cards(scratch))
            {
                Some(g) => g,
                // the greedy pass can miss a fit single cards achieve (parity halves of different groups)
                None if grouped(&singles).total() <= budget => singles,
                None => {
                    let b = grouped(&singles);
                    let (b, g) = if b.total() < resident.total() {
                        (b, singles)
                    } else {
                        (resident, Vec::new())
                    };
                    return Err(nofit(
                        format!(
                            "{}{ONE_CARD_PER_GROUP}",
                            nofit_msg(b.total().min(resident_need), budget)
                        ),
                        b,
                        g,
                    ));
                }
            }
        }
    };
    let bytes = grouped(&groups);
    if bytes.total() > budget {
        return Err(nofit(nofit_msg(bytes.total(), budget), bytes, groups));
    }
    Ok(LayoutChoice {
        full_arenas: full_g,
        groups: Some((layout, groups)),
        bytes,
    })
}

/// Floats per fit in `d_fit` (layout in kernels.cu).
pub(super) const FIT_STRIDE: usize = 48;
/// Actions a fit node may have on the GPU.
pub(super) const FIT_NA: usize = 8;

pub const KERNEL_NAMES: [&str; 7] = [
    "copy_root",
    "down_action",
    "down_chance",
    "up_fold",
    "up_show",
    "up_chance",
    "up_action",
];

#[derive(Default)]
pub struct Profile {
    pub ms: [f64; 7],
    pub launches: [u32; 7],
}
