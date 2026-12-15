//! Host-only planning and sizing for the preflop GPU engine: the value and
//! reach plans, the equity-cache and multiway CDF slot plans, the budget
//! arithmetic that picks the multiway particle batch, and the public sizing
//! figures the server shows before a solve. No device code: the CUDA engine
//! (`preflop/gpu.rs`) and the Metal port (`metal/preflop/mod.rs`) both mount
//! this file, so they plan the same buffers from the same numbers.

use crate::preflop::{equity::NUM_CLASSES, PreflopSolver, KIND_ACTION, KIND_POT_SHARE};

// Terminal values remain live across BR/average passes. Action values are
// consumed only by the preceding level, so alternate levels share scratch.
pub(super) struct ValuePlan {
    pub(super) slots: Vec<u32>,
    pub(super) blocks: usize,
    pub(super) action_nodes: Vec<u32>,
    pub(super) spans: Vec<(u32, u32)>,
}
impl ValuePlan {
    pub(super) fn build(s: &PreflopSolver) -> Self {
        let n = s.nodes.len();
        let mut depth = vec![0usize; n];
        let mut max_depth = 0;
        for (i, node) in s.nodes.iter().enumerate() {
            if node.kind != KIND_ACTION {
                continue;
            }
            for a in 0..node.actions.len() {
                let d = depth[i] + 1;
                depth[s.child(i, a)] = d;
                max_depth = max_depth.max(d);
            }
        }
        let mut levels = vec![Vec::new(); max_depth + 1];
        let mut slots = vec![0u32; n];
        let mut next = 1usize; // root always occupies block zero
        for (i, node) in s.nodes.iter().enumerate() {
            if node.kind == KIND_ACTION {
                levels[depth[i]].push(i as u32);
            } else if i != 0 {
                slots[i] = next as u32;
                next += 1;
            }
        }
        let mut widths = [0usize; 2];
        for (d, level) in levels.iter().enumerate() {
            let count = level.iter().filter(|&&node| node != 0).count();
            widths[d % 2] = widths[d % 2].max(count);
        }
        let bases = [next, next + widths[0]];
        let mut action_nodes = Vec::new();
        let mut spans = Vec::new();
        for (d, level) in levels.iter().enumerate() {
            let start = action_nodes.len() as u32;
            let mut offset = 0;
            for &node in level {
                if node != 0 {
                    slots[node as usize] = (bases[d % 2] + offset) as u32;
                    offset += 1;
                }
                action_nodes.push(node);
            }
            spans.push((start, level.len() as u32));
        }
        Self {
            slots,
            blocks: next + widths[0] + widths[1],
            action_nodes,
            spans,
        }
    }
}

pub(super) fn minimum_vram_mb(s: &PreflopSolver, value_blocks: usize) -> f64 {
    let n = s.nodes.len() as f64;
    let np = s.n as f64;
    let nc = NUM_CLASSES as f64;
    let arena = s.arena_len as f64;
    // One root reach per seat, then one actor reach per action edge.
    // Other seats alias their nearest written ancestor through reach_src.
    ((n + np - 1.0) * (nc + 1.0) * 4.0
        + value_blocks as f64 * nc * 4.0
        + 2.0 * arena * 4.0
        + n * (np * 12.0 + 44.0))
        / 1e6
        + 64.0
}

pub(super) fn reach_sources(s: &PreflopSolver) -> Vec<u32> {
    let np = s.n;
    let mut sources = vec![0u32; s.nodes.len() * np];
    for q in 0..np {
        sources[q] = q as u32;
    }
    for (i, node) in s.nodes.iter().enumerate() {
        if node.kind != KIND_ACTION {
            continue;
        }
        for a in 0..node.actions.len() {
            let c = s.child(i, a);
            sources.copy_within(i * np..(i + 1) * np, c * np);
            sources[c * np + node.actor as usize] = (np + c - 1) as u32;
        }
    }
    sources
}

pub(super) struct EquityCachePlan {
    pub(super) slots: Vec<u32>,
    pub(super) blocks: Vec<u32>,
    pub(super) work: Vec<u32>,
    pub(super) spans: Vec<(u32, u32)>,
}
/// Side-pot terminals flattened for the GPU, priced as side_pot_value() on
/// the CPU. Terminals the coupled kernels price (coupled_terminal) come first
/// when the coupled model is on; `coupled` counts them.
pub(super) struct SidePots {
    pub(super) terms: Vec<u32>,
    pub(super) start: Vec<u32>,
    pub(super) amount: Vec<f32>,
    pub(super) mask: Vec<i32>,
    // Symmetrized pairwise equity, transposed like the equity table.
    pub(super) bal: Vec<f32>,
    pub(super) count: usize,
    pub(super) coupled: usize,
}

impl SidePots {
    pub(super) fn build(s: &PreflopSolver, coupled_model: bool) -> Self {
        let mut nodes: Vec<usize> = (0..s.nodes.len())
            .filter(|&i| !s.nodes[i].side_pots.is_empty())
            .collect();
        if coupled_model {
            nodes.sort_by_key(|&i| !coupled_terminal(s, &s.nodes[i]));
        }
        let coupled = if coupled_model {
            nodes
                .iter()
                .filter(|&&i| coupled_terminal(s, &s.nodes[i]))
                .count()
        } else {
            0
        };
        let mut start = vec![0u32];
        let (mut amount, mut mask) = (Vec::new(), Vec::new());
        for &i in &nodes {
            let nd = &s.nodes[i];
            let scale = if nd.pot > 0.0 {
                (nd.pot - s.rake_of(nd.pot)) / nd.pot
            } else {
                0.0
            };
            for &(a, m) in &nd.side_pots {
                amount.push((a * scale) as f32);
                mask.push(m as i32);
            }
            start.push(amount.len() as u32);
        }
        let mut bal = vec![
            0f32;
            if nodes.is_empty() {
                1
            } else {
                NUM_CLASSES * NUM_CLASSES
            }
        ];
        if !nodes.is_empty() {
            for h in 0..NUM_CLASSES {
                for j in 0..NUM_CLASSES {
                    bal[j * NUM_CLASSES + h] = s.balanced_raw_equity(h, j);
                }
            }
        }
        let count = nodes.len();
        let mut terms: Vec<u32> = nodes.iter().map(|&i| i as u32).collect();
        if terms.is_empty() {
            terms.push(0);
            amount.push(0.0);
            mask.push(0);
        }
        Self {
            terms,
            start,
            amount,
            mask,
            bal,
            count,
            coupled,
        }
    }

    pub(super) fn bytes(&self) -> usize {
        (self.terms.len()
            + self.start.len()
            + self.amount.len()
            + self.mask.len()
            + self.bal.len()
            + self.coupled.max(1))
            * 4
    }
}

/// Pot-share terminals priced by the coupled-deck CDF kernels: 3+ live seats,
/// except exactly three under the 3-way table.
pub(super) fn coupled_terminal(s: &PreflopSolver, nd: &crate::preflop::PNode) -> bool {
    let live = nd.live.count_ones();
    s.multiway.is_some()
        && nd.kind == KIND_POT_SHARE
        && (live >= 4 || (live == 3 && s.three_way.is_none()))
}

impl EquityCachePlan {
    pub(super) fn build(s: &PreflopSolver, sources: &[u32]) -> Self {
        Self::build_for(s, sources, false)
    }
    pub(super) fn multiway(s: &PreflopSolver, sources: &[u32]) -> Self {
        Self::build_for(s, sources, true)
    }
    pub(super) fn build_for(s: &PreflopSolver, sources: &[u32], multiway: bool) -> Self {
        let nblocks = s.nodes.len() + s.n - 1;
        let mut needed = vec![vec![false; nblocks]; s.n];
        for (i, node) in s.nodes.iter().enumerate() {
            if node.kind != KIND_POT_SHARE {
                continue;
            }
            let coupled = coupled_terminal(s, node);
            if coupled != multiway {
                continue;
            }
            for p in 0..s.n {
                if (node.live >> p) & 1 == 0 {
                    continue;
                }
                for q in 0..s.n {
                    if q != p && (node.live >> q) & 1 != 0 {
                        needed[p][sources[i * s.n + q] as usize] = true;
                    }
                }
            }
        }
        let mut slots = vec![u32::MAX; nblocks];
        let mut blocks = Vec::new();
        for block in 0..nblocks {
            if needed.iter().any(|p| p[block]) {
                slots[block] = blocks.len() as u32;
                blocks.push(block as u32);
            }
        }
        let mut work = Vec::new();
        let mut spans = Vec::new();
        // Learning needs only this traverser's opponents. Shared average
        // evaluation needs the union once for every seat's BR and EV.
        for p in 0..=s.n {
            let start = work.len() as u32;
            for (slot, &block) in blocks.iter().enumerate() {
                if p == s.n || needed[p][block as usize] {
                    work.push(slot as u32);
                }
            }
            spans.push((start, work.len() as u32 - start));
        }
        let plan = Self {
            slots,
            blocks,
            work,
            spans,
        };
        // Opt-in planning-only instrumentation: no CUDA allocation/launch,
        // strategy mutation, or altered cache layout. Also works via the CPU
        // caller of vram_estimate_mb before GPU construction.
        if multiway && std::env::var_os("PREFLOP_MW_SLOT_STATS").is_some() {
            let counts: Vec<usize> = plan.spans[..s.n]
                .iter()
                .map(|&(_, count)| count as usize)
                .collect();
            let union = plan.blocks.len();
            let max_seat = counts.iter().copied().max().unwrap_or(0);
            let layouts: Vec<_> = [1usize, 7, 32].into_iter().map(|batch| {
                let per_slot = (NUM_CLASSES + 1) * batch * 4;
                let normalization = NUM_CLASSES * 4;
                // Both remapping approaches retain the existing union maps,
                // work spans and active flags; only these additions/savings differ.
                let static_map = s.n * union * 4;
                let dynamic_map = union * 4;
                let saved_direct = (union - max_seat) * per_slot;
                let saved_normalized = (union - max_seat) * (per_slot + normalization);
                serde_json::json!({
                    "batch": batch,
                    "current_cdf_bytes": union * per_slot,
                    "compact_cdf_bytes": max_seat * per_slot,
                    "current_normalized_bytes": union * normalization,
                    "compact_normalized_bytes": max_seat * normalization,
                    "static_map_bytes": static_map,
                    "dynamic_map_bytes": dynamic_map,
                    "net_saved_static_direct_bytes": saved_direct as i128 - static_map as i128,
                    "net_saved_static_normalized_bytes": saved_normalized as i128 - static_map as i128,
                    "net_saved_dynamic_direct_bytes": saved_direct as i128 - dynamic_map as i128,
                    "net_saved_dynamic_normalized_bytes": saved_normalized as i128 - dynamic_map as i128,
                })
            }).collect();
            println!(
                "preflop mw slot stats: {}",
                serde_json::json!({
                    "positions": &s.cfg.positions,
                    "union_slots": union,
                    "per_traverser_slots": counts,
                    "max_traverser_slots": max_seat,
                    "max_union_ratio": if union == 0 { 0.0 } else { max_seat as f64 / union as f64 },
                    "layouts": layouts,
                })
            );
        }
        plan
    }
    pub(super) fn bytes(&self) -> usize {
        (self.slots.len() + self.blocks.len() + self.work.len() + self.blocks.len() * NUM_CLASSES)
            * 4
    }
    pub(super) fn metadata_bytes(&self) -> usize {
        (self.slots.len() + self.blocks.len() + self.work.len()) * 4
    }
    pub(super) fn disabled(np: usize) -> Self {
        Self {
            slots: vec![0],
            blocks: vec![0],
            work: vec![0],
            spans: vec![(0, 0); np + 1],
        }
    }
}

// Compact only if its immutable map plus one CDF particle is no larger
// than the union's minimum cache. This also saves at every larger batch size.
pub(super) struct MultiwayCompactPlan {
    pub(super) capacity: usize,
    pub(super) map: Vec<u32>,
    pub(super) bytes: usize,
    pub(super) enabled: bool,
}
impl MultiwayCompactPlan {
    pub(super) fn union(slots: usize) -> Self {
        Self {
            capacity: slots,
            map: vec![0],
            bytes: 0,
            enabled: false,
        }
    }
    pub(super) fn build(plan: &EquityCachePlan, np: usize) -> Result<Self, String> {
        let union = plan.blocks.len();
        if union == 0 {
            return Ok(Self::union(0));
        }
        let capacity = plan.spans[..np]
            .iter()
            .map(|&(_, n)| n as usize)
            .max()
            .unwrap_or(0);
        if capacity == 0 {
            return Err("multiway compact plan has no traverser slots".into());
        }
        let len = union
            .checked_mul(np)
            .ok_or_else(|| "multiway compact map overflow".to_string())?;
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| "multiway compact map overflow".to_string())?;
        let saved_minimum = (union - capacity)
            .checked_mul((NUM_CLASSES + 1) * 4)
            .ok_or_else(|| "multiway compact cache overflow".to_string())?;
        if bytes >= saved_minimum {
            return Ok(Self::union(union));
        }
        let mut map = vec![u32::MAX; len];
        for p in 0..np {
            let (start, count) = plan.spans[p];
            for local in 0..count as usize {
                let global = plan.work[start as usize + local] as usize;
                map[p * union + global] = local as u32;
            }
        }
        Ok(Self {
            capacity,
            map,
            bytes,
            enabled: true,
        })
    }
}

// Pure byte-budget planner; no CUDA context or allocation is needed to test
// the boundary. Optional normalization must not remove the one-particle path.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct MultiwayBatchPlan {
    pub(super) batch: usize,
    pub(super) cache_len: usize,
    pub(super) normalized_bytes: usize,
}
pub(super) fn multiway_batch_plan(
    available_bytes: usize,
    slots: usize,
) -> Result<Option<MultiwayBatchPlan>, String> {
    if slots == 0 {
        return Err("multiway cache requires at least one slot".into());
    }
    let one_particle = slots
        .checked_mul((NUM_CLASSES + 1) * 4)
        .ok_or_else(|| "multiway CDF scratch size overflow".to_string())?;
    if available_bytes < one_particle {
        return Ok(None);
    }
    let preferred_normalized = slots
        .checked_mul(NUM_CLASSES * 4)
        .ok_or_else(|| "multiway normalized reach size overflow".to_string())?;
    // Retain the preferred normalized path even if direct division could fit
    // a larger batch. Fall back only if normalized+one particle cannot fit.
    let normalized_bytes = if available_bytes - one_particle >= preferred_normalized {
        preferred_normalized
    } else {
        0
    };
    let batch = ((available_bytes - normalized_bytes) / one_particle)
        .min(32)
        .min(crate::preflop::multiway::SAMPLES);
    let cache_len = slots
        .checked_mul(NUM_CLASSES + 1)
        .and_then(|n| n.checked_mul(batch))
        .ok_or_else(|| "multiway CDF scratch size overflow".to_string())?;
    Ok(Some(MultiwayBatchPlan {
        batch,
        cache_len,
        normalized_bytes,
    }))
}

// Reference arithmetic grouping is a compatibility constraint, separate from
// physical scratch layout. Reproduce the original union CDF planner for the
// explicitly supplied literal or corrected base, without allocating its scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReferenceMultiwayPlan {
    pub(super) batch: usize,
    pub(super) use_eq_cache: bool,
}
pub(super) fn reference_multiway_plan(
    budget_mb: u64,
    base_mb: f64,
    fixed_bytes: usize,
    union_slots: usize,
    eq_cache_bytes: usize,
    has_eq_cache: bool,
) -> Result<Option<ReferenceMultiwayPlan>, String> {
    if !base_mb.is_finite() || base_mb < 0.0 {
        return Err("invalid multiway base allocation".into());
    }
    if union_slots == 0 {
        return Err("reference multiway cache requires slots".into());
    }
    let one_particle = union_slots
        .checked_mul((NUM_CLASSES + 1) * 4)
        .ok_or_else(|| "reference CDF allocation overflow".to_string())?;
    // Preserve the original floating-point MB-to-byte calculation and floor.
    let remaining = (budget_mb as f64 * 1e6 - base_mb * 1e6 - fixed_bytes as f64).max(0.0) as usize;
    let batch = (remaining / one_particle)
        .min(32)
        .min(crate::preflop::multiway::SAMPLES);
    if batch == 0 {
        return Ok(None);
    }
    let cdf_bytes = one_particle
        .checked_mul(batch)
        .ok_or_else(|| "reference CDF allocation overflow".to_string())?;
    let fixed_and_cdf = fixed_bytes
        .checked_add(cdf_bytes)
        .ok_or_else(|| "reference allocation overflow".to_string())?;
    let need = base_mb + fixed_and_cdf as f64 / 1e6;
    let use_eq_cache = has_eq_cache && need + eq_cache_bytes as f64 / 1e6 <= budget_mb as f64;
    Ok(Some(ReferenceMultiwayPlan {
        batch,
        use_eq_cache,
    }))
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct CompatibleMultiwayPlan {
    pub(super) storage: MultiwayBatchPlan,
    pub(super) minimal_metadata: bool,
    // None: old union scratch could not fit even one particle. The optimized
    // capacity extension has no old same-budget GPU grouping to preserve.
    pub(super) reference: Option<ReferenceMultiwayPlan>,
}
#[cfg(test)]
pub(super) fn compatible_multiway_plan(
    budget_mb: u64,
    base_mb: f64,
    reference_fixed_bytes: usize,
    optimized_fixed_bytes: usize,
    union_slots: usize,
    physical_slots: usize,
    eq_cache_bytes: usize,
    has_eq_cache: bool,
) -> Result<Option<CompatibleMultiwayPlan>, String> {
    let reference = reference_multiway_plan(
        budget_mb,
        base_mb,
        reference_fixed_bytes,
        union_slots,
        eq_cache_bytes,
        has_eq_cache,
    )?;
    fit_compatible_multiway_plan(
        budget_mb,
        base_mb,
        reference_fixed_bytes,
        optimized_fixed_bytes,
        union_slots,
        physical_slots,
        eq_cache_bytes,
        reference,
    )
}

// Physical fit is independent of how the numerical reference was chosen.
// An unsupported target returns None; allocation overflow remains an error.
pub(super) fn fit_compatible_multiway_plan(
    budget_mb: u64,
    base_mb: f64,
    reference_fixed_bytes: usize,
    optimized_fixed_bytes: usize,
    union_slots: usize,
    physical_slots: usize,
    eq_cache_bytes: usize,
    reference: Option<ReferenceMultiwayPlan>,
) -> Result<Option<CompatibleMultiwayPlan>, String> {
    if physical_slots == 0 {
        return Err("physical multiway cache requires slots".into());
    }
    let available =
        (budget_mb as f64 * 1e6 - base_mb * 1e6 - optimized_fixed_bytes as f64).max(0.0) as usize;
    let Some(ref target) = reference else {
        // Preserve the existing bounded capacity-extension/direct minimum-fit
        // behavior only when no original same-budget GPU batch exists.
        return Ok(
            multiway_batch_plan(available, physical_slots)?.map(|storage| CompatibleMultiwayPlan {
                storage,
                reference: None,
                minimal_metadata: false,
            }),
        );
    };
    let cache_len = physical_slots
        .checked_mul(NUM_CLASSES + 1)
        .and_then(|n| n.checked_mul(target.batch))
        .ok_or_else(|| "compatible CDF allocation overflow".to_string())?;
    let cdf_bytes = cache_len
        .checked_mul(4)
        .ok_or_else(|| "compatible CDF allocation overflow".to_string())?;
    let eq_reserve = if target.use_eq_cache {
        eq_cache_bytes
    } else {
        0
    };
    let required = cdf_bytes
        .checked_add(eq_reserve)
        .ok_or_else(|| "compatible allocation overflow".to_string())?;
    if available < required {
        return original_layout_multiway_plan(
            budget_mb,
            base_mb,
            reference_fixed_bytes,
            union_slots,
            eq_cache_bytes,
            reference,
        );
    }
    let preferred_normalized = physical_slots
        .checked_mul(NUM_CLASSES * 4)
        .ok_or_else(|| "compatible normalized allocation overflow".to_string())?;
    // The required reference batch/cache wins over optional normalization.
    // Direct division is the exact arithmetic alternative already supported.
    let mut normalized_bytes = if available - required >= preferred_normalized {
        preferred_normalized
    } else {
        0
    };
    let planned_need = |normalized: usize| -> Result<f64, String> {
        let bytes = optimized_fixed_bytes
            .checked_add(cdf_bytes)
            .and_then(|n| n.checked_add(normalized))
            .ok_or_else(|| "compatible total allocation overflow".to_string())?;
        Ok(base_mb + bytes as f64 / 1e6 + eq_reserve as f64 / 1e6)
    };
    // Keep the final MB check authoritative at sub-byte/f64 boundaries too.
    if normalized_bytes != 0 && planned_need(normalized_bytes)? > budget_mb as f64 {
        normalized_bytes = 0;
    }
    if planned_need(normalized_bytes)? > budget_mb as f64 {
        return original_layout_multiway_plan(
            budget_mb,
            base_mb,
            reference_fixed_bytes,
            union_slots,
            eq_cache_bytes,
            reference,
        );
    }
    Ok(Some(CompatibleMultiwayPlan {
        storage: MultiwayBatchPlan {
            batch: target.batch,
            cache_len,
            normalized_bytes,
        },
        reference,
        minimal_metadata: false,
    }))
}

// Exact original union/direct layout: no active flags, probability table,
// normalized reaches or compact map. Preserve reference batch AND HU cache.
pub(super) fn original_layout_multiway_plan(
    budget_mb: u64,
    base_mb: f64,
    reference_fixed_bytes: usize,
    union_slots: usize,
    eq_cache_bytes: usize,
    reference: Option<ReferenceMultiwayPlan>,
) -> Result<Option<CompatibleMultiwayPlan>, String> {
    let Some(target) = reference else {
        return Ok(None);
    };
    let cache_len = union_slots
        .checked_mul(NUM_CLASSES + 1)
        .and_then(|n| n.checked_mul(target.batch))
        .ok_or_else(|| "original CDF allocation overflow".to_string())?;
    let bytes = cache_len
        .checked_mul(4)
        .and_then(|n| n.checked_add(reference_fixed_bytes))
        .ok_or_else(|| "original total allocation overflow".to_string())?;
    let need = base_mb
        + bytes as f64 / 1e6
        + if target.use_eq_cache {
            eq_cache_bytes as f64 / 1e6
        } else {
            0.0
        };
    if need > budget_mb as f64 {
        return Ok(None);
    }
    Ok(Some(CompatibleMultiwayPlan {
        storage: MultiwayBatchPlan {
            batch: target.batch,
            cache_len,
            normalized_bytes: 0,
        },
        reference: Some(target),
        minimal_metadata: true,
    }))
}

pub(super) struct DeployedCompatibilityPlan {
    pub(super) plan: CompatibleMultiwayPlan,
    pub(super) reference_source: &'static str,
    pub(super) literal_reference: Option<ReferenceMultiwayPlan>,
}

// Literal pre-pass grouping is a numerical target, never a memory allowance.
// Accurate base includes forced policies; literal base is captured beforehand,
// not recovered by subtracting bytes from an already-rounded f64 total.
pub(super) fn deployed_compatible_multiway_plan(
    budget_mb: u64,
    accurate_base_mb: f64,
    literal_base_mb: f64,
    reference_fixed_bytes: usize,
    optimized_fixed_bytes: usize,
    union_slots: usize,
    physical_slots: usize,
    eq_cache_bytes: usize,
    has_eq_cache: bool,
    force_minimal: bool,
) -> Result<Option<DeployedCompatibilityPlan>, String> {
    if !accurate_base_mb.is_finite() || accurate_base_mb < literal_base_mb {
        return Err("invalid accurately accounted multiway base".into());
    }
    let literal = reference_multiway_plan(
        budget_mb,
        literal_base_mb,
        reference_fixed_bytes,
        union_slots,
        eq_cache_bytes,
        has_eq_cache,
    )?;
    let fit = |target: Option<ReferenceMultiwayPlan>| {
        if force_minimal {
            original_layout_multiway_plan(
                budget_mb,
                accurate_base_mb,
                reference_fixed_bytes,
                union_slots,
                eq_cache_bytes,
                target,
            )
        } else {
            fit_compatible_multiway_plan(
                budget_mb,
                accurate_base_mb,
                reference_fixed_bytes,
                optimized_fixed_bytes,
                union_slots,
                physical_slots,
                eq_cache_bytes,
                target,
            )
        }
    };
    // None means no original GPU grouping, not permission to prefer an
    // arbitrary capacity-extension batch before trying a corrected reference.
    if literal.is_some() {
        if let Some(plan) = fit(literal)? {
            return Ok(Some(DeployedCompatibilityPlan {
                plan,
                reference_source: "deployed_prepass",
                literal_reference: literal,
            }));
        }
    }
    let corrected = reference_multiway_plan(
        budget_mb,
        accurate_base_mb,
        reference_fixed_bytes,
        union_slots,
        eq_cache_bytes,
        has_eq_cache,
    )?;
    Ok(fit(corrected)?.map(|plan| DeployedCompatibilityPlan {
        reference_source: if plan.reference.is_some() {
            "corrected_budget_fallback"
        } else {
            "capacity_extension"
        },
        plan,
        literal_reference: literal,
    }))
}

// Include the one-float placeholder allocated when no policies are forced.
pub(super) fn forced_storage_bytes(elements: usize) -> Result<usize, String> {
    elements
        .max(1)
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "forced strategy allocation size overflow".into())
}

// Stream one node's policy at a time: exact CPU routing, no concatenated
// forced table or tree-sized temporary allocation in the estimate.
pub(super) fn forced_policy_elements(s: &PreflopSolver) -> Result<usize, String> {
    s.nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.kind == KIND_ACTION)
        .try_fold(0usize, |total, (i, _)| {
            let count = s.forced_sigma(i).map_or(0, |p| p.len());
            total
                .checked_add(count)
                .ok_or_else(|| "forced strategy count overflow".into())
        })
}

pub(super) fn reserve_forced_vram_mb(
    base_mb: f64,
    elements: usize,
    budget_mb: u64,
) -> Result<f64, String> {
    let bytes = forced_storage_bytes(elements)?;
    let need = base_mb + bytes as f64 / 1e6;
    if !need.is_finite() || need > budget_mb as f64 {
        return Err(format!("needs ~{need:.0} MB VRAM including {:.1} MB forced policies (budget {budget_mb} MB); solving on CPU", bytes as f64 / 1e6));
    }
    Ok(need)
}

/// Preferred VRAM including the exact-equity cache, in MB. The constructor
/// can omit that optional cache to fit a smaller budget without changing results.
pub fn vram_estimate_mb(s: &PreflopSolver) -> f64 {
    let sources = reach_sources(s);
    let mw = EquityCachePlan::multiway(s, &sources);
    let mw_bytes = if mw.blocks.is_empty() {
        0
    } else {
        let compact = MultiwayCompactPlan::build(&mw, s.n)
            .unwrap_or_else(|_| MultiwayCompactPlan::union(mw.blocks.len()));
        mw.metadata_bytes()
            + compact.bytes
            + compact.capacity * (NUM_CLASSES + 1) * 32 * 4
            + 3 * crate::preflop::multiway::SAMPLES * NUM_CLASSES * 4
            + s.nodes.len() * 8
            + mw.blocks.len() * 4
            + compact.capacity * NUM_CLASSES * 4
    };
    let forced_bytes = match forced_policy_elements(s).and_then(forced_storage_bytes) {
        Ok(bytes) => bytes,
        Err(_) => return f64::INFINITY,
    };
    minimum_vram_mb(s, ValuePlan::build(s).blocks)
        + (EquityCachePlan::build(s, &sources).bytes()
            + mw_bytes
            + forced_bytes
            + icm_bytes(s)
            + super::rnr_plan::bytes(s)) as f64
            / 1e6
}

/// The tables every GPU solve of this game holds, in MB: reaches, values,
/// both arenas, the tree, the extra equity channels, ICM, the learned flop
/// corrections and blockers. The constructor's first budget check.
pub(super) fn base_need_mb(s: &PreflopSolver, value_blocks: usize, reach_blocks: usize) -> f64 {
    let eq_channels = if crate::preflop::balanced_family(&s.cfg.realization) {
        3usize
    } else {
        1
    };
    let leaf_bytes = s
        .leaf_terminals()
        .map_or(0, |(nodes, _, _)| nodes.len() * (2 * NUM_CLASSES * 4 + 12));
    minimum_vram_mb(s, value_blocks)
        + ((eq_channels - 1) * NUM_CLASSES * NUM_CLASSES * 4) as f64 / 1e6
        + icm_bytes(s) as f64 / 1e6
        + leaf_bytes as f64 / 1e6
        + removal_bytes(s, reach_blocks, eq_channels * NUM_CLASSES * NUM_CLASSES) as f64 / 1e6
}

/// The least GPU memory (MB) a solve of this built game can run in: what the
/// constructor reserves with every optional cache left out. No CUDA is
/// needed, so the app can say before a solve whether the game fits the
/// card. A budget below this always solves on the CPU; the constructor
/// stays the authority at solve time.
pub fn minimum_need_mb(s: &PreflopSolver) -> f64 {
    tree_need_mb(s) + policy_need_mb(s)
}

/// The part of `minimum_need_mb` that changes with the table: locked and
/// profiled strategies and the trust dial. Cheap next to `tree_need_mb`.
pub fn policy_need_mb(s: &PreflopSolver) -> f64 {
    match forced_policy_elements(s).and_then(forced_storage_bytes) {
        Ok(bytes) => (bytes + super::rnr_plan::bytes(s)) as f64 / 1e6,
        Err(_) => f64::INFINITY,
    }
}

/// The part of `minimum_need_mb` fixed by the built tree and its model.
pub fn tree_need_mb(s: &PreflopSolver) -> f64 {
    let Some(reach_blocks) = s
        .nodes
        .len()
        .checked_add(s.n - 1)
        .filter(|&len| len <= u32::MAX as usize)
    else {
        return f64::INFINITY;
    };
    if s.arena_len > u32::MAX as usize || (s.cfg.card_removal && s.multiway.is_none()) {
        return f64::INFINITY;
    }
    let mut bytes = 0;
    let mw_terms = s.nodes.iter().filter(|nd| coupled_terminal(s, nd)).count();
    let sp = SidePots::build(s, mw_terms > 0);
    if sp.count > 0 {
        bytes += sp.bytes();
    }
    if let Some(t) = s.three_way.as_ref() {
        let tw_terms = s
            .nodes
            .iter()
            .filter(|nd| {
                nd.kind == KIND_POT_SHARE && nd.live.count_ones() == 3 && nd.side_pots.is_empty()
            })
            .count();
        if tw_terms > 0 || sp.count > 0 {
            bytes += 2 * t.arrays().0.len() * 4 + tw_terms * 4;
        }
    }
    if mw_terms > 0 {
        // Multiway pots: the fixed tables plus one sample of the range
        // tables, in whichever of the two layouts is smaller.
        let mw = EquityCachePlan::multiway(s, &reach_sources(s));
        let samples = 3 * crate::preflop::multiway::SAMPLES * NUM_CLASSES * 4;
        let one = (NUM_CLASSES + 1) * 4;
        let original = mw.metadata_bytes() + mw_terms * 4 + samples + mw.blocks.len() * one;
        let compact = MultiwayCompactPlan::build(&mw, s.n)
            .unwrap_or_else(|_| MultiwayCompactPlan::union(mw.blocks.len()));
        let optimized = mw.metadata_bytes()
            + mw_terms * 8
            + mw.blocks.len() * 4
            + samples
            + compact.bytes
            + compact.capacity * one;
        bytes += original.min(optimized);
    }
    base_need_mb(s, ValuePlan::build(s).blocks, reach_blocks) + bytes as f64 / 1e6
}

/// `minimum_need_mb` for a game that is not built yet, from the counts of
/// the size walk (`estimate_tree`): a fresh game, with no locked strategies
/// or trust dial. It leaves out the ICM tables and the opt-in 3-way table,
/// which the walk does not count.
pub fn minimum_need_of(
    cfg: &crate::preflop::PreflopConfig,
    est: &crate::preflop::TreeEstimate,
) -> f64 {
    let (nc, np) = (NUM_CLASSES as f64, cfg.positions.len() as f64);
    let (n, arena, g) = (est.nodes as f64, est.arena_len as f64, &est.gpu);
    let reach_blocks = n + np - 1.0;
    if reach_blocks > u32::MAX as f64 || arena > u32::MAX as f64 {
        return f64::INFINITY;
    }
    let balanced = crate::preflop::balanced_family(&cfg.realization);
    let value_blocks = 1.0
        + (est.nodes - est.action_nodes) as f64
        + (g.level_widths[0] + g.level_widths[1]) as f64;
    // reaches, values, both arenas and the tree, as minimum_vram_mb
    let mut bytes = reach_blocks * (nc + 1.0) * 4.0
        + value_blocks * nc * 4.0
        + 2.0 * arena * 4.0
        + n * (np * 12.0 + 44.0)
        + 64e6;
    let eq_channels = if balanced { 3.0 } else { 1.0 };
    bytes += (eq_channels - 1.0) * nc * nc * 4.0;
    if cfg.realization == "leafnet" {
        bytes += g.leaf_terminals as f64 * (2.0 * nc * 4.0 + 12.0);
    }
    if cfg.card_removal {
        bytes += reach_blocks * 13.0 * 4.0
            + eq_channels * nc * nc * 4.0
            + g.heads_up_terminals as f64 * 4.0;
    }
    bytes += 4.0; // the placeholder for locked strategies
    if g.side_pot_terminals > 0 {
        // SidePots::bytes: terminals, their starts, amounts and masks, the
        // equity table and the multiway list
        bytes += (2 * g.side_pot_terminals + 1 + 2 * g.side_pots + g.side_pot_multiway.max(1))
            as f64
            * 4.0
            + nc * nc * 4.0;
    }
    if g.multiway_terminals > 0 {
        let (terms, union) = (g.multiway_terminals as f64, g.multiway_tables as f64);
        let metadata = (reach_blocks + 2.0 * union + g.multiway_seat_tables as f64) * 4.0;
        let samples = (3 * crate::preflop::multiway::SAMPLES * NUM_CLASSES * 4) as f64;
        let one = (nc + 1.0) * 4.0;
        let original = metadata + terms * 4.0 + samples + union * one;
        // MultiwayCompactPlan: each seat's own tables, if the map pays for itself
        let capacity = g.multiway_max_seat_tables as f64;
        let map = union * np * 4.0;
        let (map, capacity) = if map < (union - capacity) * one {
            (map, capacity)
        } else {
            (0.0, union)
        };
        let optimized = metadata + terms * 8.0 + union * 4.0 + samples + map + capacity * one;
        bytes += original.min(optimized);
    }
    bytes / 1e6
}

// Host-only, opt-in diagnostic. Does not modify source layouts, reaches, arenas,
// GPU allocations or launches. All temporary records are dropped before return.
pub(super) fn multiway_terminal_key_stats(s: &PreflopSolver, sources: &[u32], terms: &[u32]) {
    use std::{collections::BTreeMap, time::Instant};
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct Key {
        len: u8,
        ordered_sources: [u32; 8],
    }
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct Record {
        key: Key,
        seat: u8,
        node: u32,
    }
    #[derive(Default)]
    struct Counts {
        tasks: usize,
        groups: usize,
        duplicate_groups: usize,
        max_multiplicity: usize,
        histogram: BTreeMap<usize, usize>,
        // opponent count -> [tasks, groups, duplicate groups]
        by_opponents: BTreeMap<usize, [usize; 3]>,
        examples: Vec<serde_json::Value>,
    }
    impl Counts {
        fn add(&mut self, multiplicity: usize, opponents: usize) {
            self.tasks += multiplicity;
            self.groups += 1;
            self.duplicate_groups += usize::from(multiplicity > 1);
            self.max_multiplicity = self.max_multiplicity.max(multiplicity);
            *self.histogram.entry(multiplicity).or_default() += 1;
            let by = self.by_opponents.entry(opponents).or_default();
            by[0] += multiplicity;
            by[1] += 1;
            by[2] += usize::from(multiplicity > 1);
        }
        fn report(&self) -> serde_json::Value {
            let bytes = self
                .duplicate_groups
                .checked_mul(NUM_CLASSES)
                .and_then(|n| n.checked_mul(4));
            let layouts: Vec<_> = [1usize, 7, 32].into_iter().map(|batch| {
                serde_json::json!({
                    "particle_batch": batch,
                    "batch_count": crate::preflop::multiway::SAMPLES.div_ceil(batch),
                    "one_batch_duplicate_sum_cache_bytes": bytes,
                    "all_batches_duplicate_sum_cache_bytes": bytes.and_then(|n| n.checked_mul(crate::preflop::multiway::SAMPLES.div_ceil(batch))),
                })
            }).collect();
            serde_json::json!({
                "live_tasks": self.tasks,
                "unique_keys": self.groups,
                "duplicate_groups": self.duplicate_groups,
                "duplicate_tasks_avoided": self.tasks - self.groups,
                "duplicate_task_fraction": if self.tasks == 0 { 0.0 } else { (self.tasks-self.groups) as f64/self.tasks as f64 },
                "max_multiplicity": self.max_multiplicity,
                "group_multiplicity_histogram": self.histogram,
                "opponent_count_tasks_groups_duplicate_groups": self.by_opponents,
                "cache_layout_estimates": layouts,
                "duplicate_examples": self.examples,
            })
        }
    }

    let start = Instant::now();
    if s.n > 9 || sources.len() != s.nodes.len().saturating_mul(s.n) {
        eprintln!("preflop mw key stats: skipped invalid diagnostic source dimensions");
        return;
    }
    let Some(tasks) = terms.iter().try_fold(0usize, |total, &nd| {
        total.checked_add(s.nodes[nd as usize].live.count_ones() as usize)
    }) else {
        eprintln!("preflop mw key stats: skipped task count overflow");
        return;
    };
    let Some(requested_bytes) = tasks.checked_mul(std::mem::size_of::<Record>()) else {
        eprintln!("preflop mw key stats: skipped record size overflow");
        return;
    };
    let mut records = Vec::<Record>::new();
    if let Err(err) = records.try_reserve_exact(tasks) {
        eprintln!("preflop mw key stats: skipped {requested_bytes}-byte host diagnostic allocation: {err}");
        return;
    }
    for &node in terms {
        let live = s.nodes[node as usize].live;
        for p in 0..s.n {
            if (live >> p) & 1 == 0 {
                continue;
            }
            let mut key = Key {
                len: 0,
                ordered_sources: [0; 8],
            };
            for q in 0..s.n {
                if q == p || (live >> q) & 1 == 0 {
                    continue;
                }
                key.ordered_sources[key.len as usize] = sources[node as usize * s.n + q];
                key.len += 1;
            }
            records.push(Record {
                key,
                seat: p as u8,
                node,
            });
        }
    }
    let collect_ms = start.elapsed().as_secs_f64() * 1000.0;
    let before_sort = Instant::now();
    // This orders records by their complete key; it does NOT reorder sources
    // inside a key or alter the opponent multiplication order in the solver.
    records.sort_unstable();
    let sort_ms = before_sort.elapsed().as_secs_f64() * 1000.0;
    let before_count = Instant::now();
    let mut seats: Vec<Counts> = (0..s.n).map(|_| Counts::default()).collect();
    let mut union = Counts::default();
    let mut cross_seat = Counts::default();
    let mut cross_seat_count_histogram = BTreeMap::<usize, usize>::new();
    let mut at = 0;
    while at < records.len() {
        let key = records[at].key;
        let mut end = at + 1;
        while end < records.len() && records[end].key == key {
            end += 1;
        }
        let group = &records[at..end];
        union.add(group.len(), key.len as usize);
        let mut distinct_seats = 0usize;
        let mut seat_at = 0;
        while seat_at < group.len() {
            let p = group[seat_at].seat as usize;
            let mut seat_end = seat_at + 1;
            while seat_end < group.len() && group[seat_end].seat as usize == p {
                seat_end += 1;
            }
            distinct_seats += 1;
            let count = seat_end - seat_at;
            seats[p].add(count, key.len as usize);
            if count > 1 && seats[p].examples.len() < 3 {
                seats[p].examples.push(serde_json::json!({
                    "ordered_sources": &key.ordered_sources[..key.len as usize],
                    "node_examples": group[seat_at..seat_end].iter().take(8).map(|r| r.node).collect::<Vec<_>>(),
                    "multiplicity": count,
                }));
            }
            seat_at = seat_end;
        }
        *cross_seat_count_histogram
            .entry(distinct_seats)
            .or_default() += 1;
        if distinct_seats > 1 {
            cross_seat.add(group.len(), key.len as usize);
            if cross_seat.examples.len() < 5 {
                cross_seat.examples.push(serde_json::json!({
                    "ordered_sources": &key.ordered_sources[..key.len as usize],
                    "task_examples": group.iter().take(12).map(|r| serde_json::json!({"seat":r.seat,"node":r.node})).collect::<Vec<_>>(),
                    "tasks": group.len(), "distinct_seats": distinct_seats,
                }));
            }
        }
        at = end;
    }
    let count_ms = before_count.elapsed().as_secs_f64() * 1000.0;
    let per_seat_unique_sum: usize = seats.iter().map(|s| s.groups).sum();
    let record_capacity = records.capacity();
    let record_payload_bytes = record_capacity.checked_mul(std::mem::size_of::<Record>());
    let per_seat: Vec<_> = seats
        .iter()
        .enumerate()
        .map(|(p, c)| {
            serde_json::json!({
                "seat": p, "position": &s.cfg.positions[p], "counts": c.report(),
            })
        })
        .collect();
    println!(
        "preflop mw key stats: {}",
        serde_json::json!({
            "diagnostic_only": true,
            "model": s.multiway_equity_model(),
            "particles": crate::preflop::multiway::SAMPLES,
            "multiway_terminals": terms.len(),
            "per_traverser": per_seat,
            "average_check_union": union.report(),
            "cross_seat_groups_only": cross_seat.report(),
            "union_group_distinct_seats_histogram": cross_seat_count_histogram,
            "within_traverser_duplicate_tasks": tasks - per_seat_unique_sum,
            "additional_frozen_cross_seat_duplicate_tasks": per_seat_unique_sum - union.groups,
            "timing_ms": {"collect":collect_ms,"sort":sort_ms,"count":count_ms,"total_before_print":start.elapsed().as_secs_f64()*1000.0},
            "host_memory_estimate": {
                "record_bytes":std::mem::size_of::<Record>(), "record_capacity":record_capacity,
                "dominant_record_payload_bytes":record_payload_bytes,
                "note":"Payload estimate, not measured RSS: excludes allocator overhead, small histograms/examples/JSON. In-place unstable sort adds no second record array. All diagnostic storage drops on return."
            },
            "interpretation":"Static source identity only, not active-reach savings or a speedup measurement. Cross-seat reuse requires one frozen average-check reach snapshot; learning sweeps invalidate it. Cache bytes exclude maps, activity flags and scatter work. Null byte estimates mean arithmetic overflow."
        })
    );
}

/// Device bytes of the ICM tables, for the VRAM estimate (0 without ICM).
pub(super) fn icm_bytes(s: &PreflopSolver) -> usize {
    let Some(t) = s.icm.as_ref() else { return 0 };
    let summary = s.icm_summary().map_or(0, |x| x.outcomes);
    let terms = t.terminal_count();
    terms * (36 + 8 * s.n)
        + summary * (4 + 4 * s.n)
        + terms * 16 * 4
        + NUM_CLASSES * NUM_CLASSES * 4
}

/// Heads-up pot-share terminals without side pots, the ones the CPU prices
/// with the opponent's range conditioned on the hero's cards (blockers).
pub(super) fn heads_up_terminals(s: &PreflopSolver) -> Vec<u32> {
    s.nodes
        .iter()
        .enumerate()
        .filter(|(_, nd)| {
            nd.kind == KIND_POT_SHARE && nd.live.count_ones() == 2 && nd.side_pots.is_empty()
        })
        .map(|(i, _)| i as u32)
        .collect()
}

/// Device bytes of the blockers' tables, for the VRAM estimate.
pub(super) fn removal_bytes(s: &PreflopSolver, reach_blocks: usize, eq_len: usize) -> usize {
    if !s.cfg.card_removal {
        return 0;
    }
    reach_blocks * 13 * 4 + eq_len * 4 + heads_up_terminals(s).len() * 4
}
