//! The CUDA engine's internal tests (`mod tests` in preflop/gpu.rs), ported
//! to Metal: the same games, inputs and exact-bit comparisons, driving the
//! kernels through the test hooks in `tests.rs`. Left out: the CUDA phase
//! profiling tests (no Metal equivalent) and graph-capture bookkeeping
//! (Metal records one command buffer per pass, there is nothing to capture).
use super::*;
use crate::preflop::{BucketPolicy, PreflopConfig, SeatProfile, NUM_BUCKETS};

#[test]
fn coupled_minimal_metadata_preserves_graphs_and_counterfactual_values() {
    let eq = phase_test_equity();
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions":["CO","BTN","SB","BB"],"stack":5.0,"posts":[0.0,0.0,0.5,1.0],
        "limp":true,"open_raises":[2.0],"raise_mults":[3.0],"max_raises":1,
        "add_allin":false,"rake_pct":5.0,"rake_cap":1.0,"realization":"raw"
    }))
    .unwrap();
    let mut results = Vec::new();
    let mut metadata = Vec::new();
    for minimal in [false, true] {
        let mut s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        let mut gpu = PreflopGpu::new_with_layout_mode(&s, 2000, true, minimal).unwrap();
        assert_eq!(!gpu.use_mw_prepared, minimal);
        if minimal {
            assert!(!gpu.use_mw_normalized && gpu.use_mw_compact == 0);
            assert_eq!(
                (
                    gpu.d_mw_active.len_of::<f32>(),
                    gpu.d_mw_prob.len_of::<f32>(),
                    gpu.d_mw_normalized.len_of::<f32>(),
                    gpu.d_mw_compact.len_of::<f32>()
                ),
                (0, 0, 0, 0)
            );
        }
        metadata.push((gpu.mw_batch, gpu.use_eq_cache));
        let mut checkpoints = Vec::new();
        for _ in 0..3 {
            gpu.iterate(&mut s).unwrap();
            let (g, e) = gpu.gaps_and_evs().unwrap();
            checkpoints.push((
                gpu.read_f32(&gpu.d_regrets)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                gpu.read_f32(&gpu.d_strat)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                g.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                e.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ));
        }
        let target = s
            .nodes
            .iter()
            .position(|n| n.kind == KIND_POT_SHARE && n.live.count_ones() == 3)
            .unwrap();
        let live: Vec<_> = (0..s.n)
            .filter(|p| s.nodes[target].live & (1 << p) != 0)
            .collect();
        let folded = (0..s.n)
            .find(|p| s.nodes[target].live & (1 << p) == 0)
            .unwrap();
        let p = live[0];
        let sources = gpu.read_u32(&gpu.d_reach_src);
        let slots = gpu.read_u32(&gpu.d_val_slot);
        let at = slots[target] as usize * NUM_CLASSES;
        let mut terminals = Vec::new();
        // Same distributions for positive -> own-zero -> live-zero ->
        // folded-zero -> positive. Own zero must not affect counterfactual value.
        for (zero, gate) in [
            (None, 1),
            (Some(p), 1),
            (Some(live[1]), 1),
            (Some(folded), 1),
            (None, 0),
        ] {
            let mut reach = vec![0f32; gpu.d_reach.len_of::<f32>()];
            for (block, r) in reach.chunks_exact_mut(NUM_CLASSES).enumerate() {
                let h = block * 17 % NUM_CLASSES;
                r[h] = 0.03125;
                r[(h + 53) % NUM_CLASSES] = 0.0625;
                r[(h + 107) % NUM_CLASSES] = 0.125;
            }
            if let Some(q) = zero {
                let off = sources[target * s.n + q] as usize * NUM_CLASSES;
                reach[off..off + NUM_CLASSES].fill(0.0);
            }
            gpu.d_reach = dbuf(&gpu._device, &reach);
            gpu.reach_mass_now();
            gpu.d_mw_cdf = dbuf(&gpu._device, &vec![f32::NAN; gpu.d_mw_cdf.len_of::<f32>()]);
            gpu.d_val = dbuf(&gpu._device, &vec![123456f32; gpu.d_val.len_of::<f32>()]);
            gpu.terminals_masked_now(p as i32, gate);
            let actual = gpu.read_f32(&gpu.d_val);
            let local: Vec<Vec<f32>> = (0..s.n)
                .map(|q| {
                    let off = sources[target * s.n + q] as usize * NUM_CLASSES;
                    reach[off..off + NUM_CLASSES].to_vec()
                })
                .collect();
            let mut expected = vec![0f32; NUM_CLASSES];
            s.terminal_value(target, p, &local, &mut expected);
            for h in 0..NUM_CLASSES {
                assert!(actual[at + h].is_finite() && (actual[at + h] - expected[h]).abs() < 2e-5);
            }
            if zero.is_some() && zero != Some(p) {
                assert!(actual[at..at + NUM_CLASSES].iter().all(|x| *x == 0.0));
            }
            terminals.push(
                actual[at..at + NUM_CLASSES]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(
            terminals[0], terminals[1],
            "own zero must not prune counterfactual values"
        );
        assert_eq!(
            terminals[0], terminals[4],
            "ungated positive recovery must discard stale zero state"
        );
        results.push((checkpoints, terminals));
    }
    assert_eq!(
        metadata[0], metadata[1],
        "same batch/cache required for exact control"
    );
    assert_eq!(results[0], results[1]);
}

#[test]
#[ignore = "supplementary real integer-MB low-memory constructor boundary"]
fn coupled_minimal_metadata_retains_former_union_budget_fit() {
    let eq = phase_test_equity();
    let mut chosen = None;
    for n in 4usize..=6 {
        let mut posts = vec![0.0; n];
        posts[n - 2] = 0.5;
        posts[n - 1] = 1.0;
        let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
            "positions":(0..n).map(|p|format!("P{p}")).collect::<Vec<_>>(),
            "stack":20.0,"posts":posts,"limp":true,"open_raises":[2.0,3.0],
            "raise_mults":[3.0],"max_raises":2,"add_allin":false,
            "rake_pct":5.0,"rake_cap":1.0,"realization":"raw"
        }))
        .unwrap();
        let s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        if s.nodes.len() > 250000 {
            continue;
        }
        let src = reach_sources(&s);
        let mw = EquityCachePlan::multiway(&s, &src);
        let hu = EquityCachePlan::build(&s, &src);
        let compact = MultiwayCompactPlan::build(&mw, s.n).unwrap();
        if !compact.enabled {
            continue;
        }
        let terms = s
            .nodes
            .iter()
            .filter(|n| n.kind == KIND_POT_SHARE && n.live.count_ones() >= 3)
            .count();
        let literal_base = minimum_vram_mb(&s, ValuePlan::build(&s).blocks);
        let base = literal_base + forced_storage_bytes(0).unwrap() as f64 / 1e6;
        let fixed = mw.metadata_bytes()
            + terms * 4
            + 3 * crate::preflop::multiway::SAMPLES * NUM_CLASSES * 4;
        let extra = terms * 4 + mw.blocks.len() * 4;
        let first = (base + (fixed + mw.blocks.len() * 680) as f64 / 1e6).ceil() as u64;
        let last = (base + (fixed + mw.blocks.len() * 680 * 32) as f64 / 1e6).ceil() as u64;
        for budget in first..=last {
            let union = deployed_compatible_multiway_plan(
                budget,
                base,
                literal_base,
                fixed,
                fixed + extra,
                mw.blocks.len(),
                mw.blocks.len(),
                hu.bytes(),
                !hu.blocks.is_empty(),
                false,
            )
            .unwrap();
            let Some(union) = union else {
                continue;
            };
            let union = union.plan;
            if !union.minimal_metadata {
                continue;
            }
            let compact_plan = deployed_compatible_multiway_plan(
                budget,
                base,
                literal_base,
                fixed,
                fixed + extra + compact.bytes,
                mw.blocks.len(),
                compact.capacity,
                hu.bytes(),
                !hu.blocks.is_empty(),
                false,
            )
            .unwrap()
            .unwrap()
            .plan;
            if compact_plan.minimal_metadata {
                continue;
            }
            chosen = Some((
                cfg.clone(),
                budget,
                union.storage.batch,
                union.reference.unwrap().use_eq_cache,
            ));
            break;
        }
        if chosen.is_some() {
            break;
        }
    }
    let (cfg, budget, batch, cache) =
        chosen.expect("bounded fixture must cross an integer-MB metadata boundary");
    let mut results = Vec::new();
    for allow_compact in [false, true] {
        let mut s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        // Normal planner, no forced minimal override: union must automatically
        // retain its old fit while compact may keep the preferred metadata.
        let mut gpu = PreflopGpu::new_with_layout(&s, budget, allow_compact).unwrap();
        assert_eq!(gpu.use_mw_prepared, allow_compact);
        assert_eq!(gpu.mw_batch as usize, batch);
        assert_eq!(gpu.use_eq_cache != 0, cache);
        gpu.iterate(&mut s).unwrap();
        let (g, e) = gpu.gaps_and_evs().unwrap();
        results.push((
            gpu.read_f32(&gpu.d_regrets)
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            gpu.read_f32(&gpu.d_strat)
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            g.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            e.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ));
    }
    assert_eq!(results[0], results[1]);
    eprintln!("minimal metadata boundary: {budget} MB, batch {batch}, HU cache {cache}");
}
#[test]
fn coupled_hu_cached_and_direct_terminal_bits_match() {
    let eq = phase_test_equity();
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions":["CO","BTN","SB","BB"],"stack":5.0,"posts":[0.0,0.0,0.5,1.0],
        "limp":true,"open_raises":[2.0],"raise_mults":[3.0],"max_raises":1,
        "add_allin":false,"rake_pct":5.0,"rake_cap":1.0,"realization":"raw"
    }))
    .unwrap();
    let s = PreflopSolver::new(cfg, eq).unwrap();
    let mut gpu = PreflopGpu::new(&s, 2000).unwrap();
    assert_eq!(gpu.use_eq_cache, 1);
    let mut reach = vec![0f32; gpu.d_reach.len_of::<f32>()];
    for (block, r) in reach.chunks_exact_mut(NUM_CLASSES).enumerate() {
        for (h, x) in r.iter_mut().enumerate() {
            *x = if (block + h) % 7 == 0 {
                0.0
            } else {
                ((h * 13 + block * 3) % 31 + 1) as f32 / 4096.0
            };
        }
    }
    gpu.d_reach = dbuf(&gpu._device, &reach);
    gpu.reach_mass_now();
    // Manual reach replacement bypasses down(), which normally refreshes
    // the HU cache. Populate the all-seat span before comparing dispatches.
    let (_, count) = gpu.eq_spans[s.n];
    assert!(count > 0);
    gpu.refresh_now(s.n);
    let slots = gpu.read_u32(&gpu.d_val_slot);
    for p in 0..s.n {
        let mut answers = Vec::new();
        // Only dispatch changes. Cache allocation remains valid and no graph
        // exists; all reaches, masses, terminals and coupled grouping are fixed.
        for enabled in [1, 0] {
            gpu.use_eq_cache = enabled;
            gpu.terminals_now(p as i32);
            let values = gpu.read_f32(&gpu.d_val);
            let mut hu = Vec::new();
            for (nd, n) in s
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| n.kind == KIND_POT_SHARE && n.live.count_ones() == 2)
            {
                let _ = n;
                let at = slots[nd] as usize * NUM_CLASSES;
                hu.extend(values[at..at + NUM_CLASSES].iter().map(|x| x.to_bits()));
            }
            assert!(!hu.is_empty());
            answers.push(hu);
        }
        assert_eq!(
            answers[0], answers[1],
            "HU cache changes terminal bits for seat {p}"
        );
    }
}

fn phase_test_equity() -> Arc<crate::preflop::equity::EquityTable> {
    let path = std::env::var("PREFLOP_PHASE_EQ").unwrap_or_else(|_| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin").to_string()
    });
    let bytes = std::fs::read(&path).expect("phase tests require an existing equity cache");
    assert!(bytes.len() >= 4, "invalid equity cache");
    let samples = u32::from_le_bytes(bytes[..4].try_into().unwrap());
    Arc::new(crate::preflop::equity::EquityTable::load_or_build(
        &path, samples,
    ))
}

#[test]
#[ignore = "targeted one-particle CUDA boundary/parity test; run explicitly in release"]
fn coupled_minimum_budget_direct_and_normalized_paths_match() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin");
    let eq = Arc::new(crate::preflop::equity::EquityTable::load_or_build(
        path, 20000,
    ));
    let mut chosen = None;
    // Search only small/medium CPU-built fixtures; no repeated GPU allocation
    // is used to locate the integer-MB boundary.
    for n in [4usize, 5, 6] {
        let mut posts = vec![0.0; n];
        posts[n - 2] = 0.5;
        posts[n - 1] = 1.0;
        let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
            "positions": (0..n).map(|p| format!("P{p}")).collect::<Vec<_>>(),
            "stack":20.0, "posts":posts, "limp":true, "open_raises":[2.0,3.0],
            "raise_mults":[3.0], "max_raises":2, "add_allin":false,
            "rake_pct":5.0, "rake_cap":1.0, "realization":"raw"
        }))
        .unwrap();
        let s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        if s.nodes.len() > 250_000 {
            continue;
        }
        let sources = reach_sources(&s);
        let mw = EquityCachePlan::multiway(&s, &sources);
        let compact = MultiwayCompactPlan::build(&mw, s.n).unwrap();
        let slots = compact.capacity;
        if slots < 3000 {
            continue;
        } // >2MB normalization interval
        let terms = s
            .nodes
            .iter()
            .filter(|nd| nd.kind == KIND_POT_SHARE && nd.live.count_ones() >= 3)
            .count();
        let fixed = mw.metadata_bytes()
            + terms * 8
            + mw.blocks.len() * 4
            + compact.bytes
            + 3 * crate::preflop::multiway::SAMPLES * NUM_CLASSES * 4;
        let base = minimum_vram_mb(&s, ValuePlan::build(&s).blocks) * 1e6 + fixed as f64;
        let particle = slots * (NUM_CLASSES + 1) * 4;
        let normalized = slots * NUM_CLASSES * 4;
        let eq_plan = EquityCachePlan::build(&s, &sources);
        let mut direct = None;
        let first = ((base + particle as f64) / 1e6).ceil() as u64;
        let last = ((base + normalized as f64 + 2.0 * particle as f64) / 1e6).floor() as u64;
        for budget in first..=last {
            let remaining = (budget as f64 * 1e6 - base).max(0.0) as usize;
            let Some(plan) = multiway_batch_plan(remaining, slots).unwrap() else {
                continue;
            };
            if plan.batch != 1 {
                continue;
            }
            let need = base + (plan.cache_len * 4 + plan.normalized_bytes) as f64;
            let eq_cached =
                !eq_plan.blocks.is_empty() && need + eq_plan.bytes() as f64 <= budget as f64 * 1e6;
            if plan.normalized_bytes == 0 {
                direct = Some((budget, eq_cached));
            } else if let Some((direct_budget, direct_eq)) = direct {
                if eq_cached == direct_eq {
                    chosen = Some((cfg.clone(), direct_budget, budget, slots, s.nodes.len()));
                    break;
                }
            }
        }
        if chosen.is_some() {
            break;
        }
    }
    let (cfg, direct_budget, normalized_budget, slots, nodes) = chosen.expect(
        "medium fixture must admit both integer-MB paths with batch1 and identical HU cache mode",
    );
    eprintln!("boundary fixture: {nodes} nodes, {slots} slots, direct {direct_budget}MB, normalized {normalized_budget}MB");
    let mut snapshots = Vec::new();
    let mut terminal_snapshots = Vec::new();
    let mut cache_modes = Vec::new();
    // Sequential construction avoids two simultaneous CUDA engines. Each
    // starts from the same fresh state; neither budget is mocked/overridden.
    for (budget, expect_normalized) in [(direct_budget, false), (normalized_budget, true)] {
        let mut s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        let mut gpu =
            PreflopGpu::new(&s, budget).expect("actual constructor must retain minimum fit");
        assert_eq!(gpu.use_mw_normalized, expect_normalized);
        assert_eq!(gpu.mw_batch, 1);
        assert_eq!(gpu.use_multiway, 1);
        cache_modes.push(gpu.use_eq_cache);
        let mut records = Vec::new();
        // First iteration is eager; later iterations exercise captured
        // learning graphs. Repeated checks exercise evaluation graph replay.
        for _ in 0..3 {
            gpu.iterate(&mut s).unwrap();
            let (gaps, evs) = gpu.gaps_and_evs().unwrap();
            let regret_bits: Vec<u32> = gpu
                .read_f32(&gpu.d_regrets)
                .iter()
                .map(|x| x.to_bits())
                .collect();
            let strategy_bits: Vec<u32> = gpu
                .read_f32(&gpu.d_strat)
                .iter()
                .map(|x| x.to_bits())
                .collect();
            records.push((
                regret_bits,
                strategy_bits,
                gaps.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                evs.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ));
        }
        snapshots.push(records);
        let target = s
            .nodes
            .iter()
            .position(|nd| nd.kind == KIND_POT_SHARE && nd.live.count_ones() == 3)
            .unwrap();
        let live: Vec<usize> = (0..s.n)
            .filter(|&p| s.nodes[target].live & (1 << p) != 0)
            .collect();
        let (p, other) = (live[0], live[1]);
        let sources = gpu.read_u32(&gpu.d_reach_src);
        let value_slots = gpu.read_u32(&gpu.d_val_slot);
        let base = value_slots[target] as usize * NUM_CLASSES;
        gpu.d_mw_terms = dbuf(&gpu._device, &[target as u32]);
        gpu.mw_nterms = 1;
        let mut terminal_records = Vec::new();
        // Exercise the selected direct kernel's zero writes and transition
        // to ungated evaluation; repeat identically on the normalized path.
        for (phase, gate, zero) in [(0usize, 1i32, false), (1, 1, true), (2, 0, false)] {
            let mut reaches = vec![0f32; gpu.d_reach.len_of::<f32>()];
            for (block, r) in reaches.chunks_exact_mut(NUM_CLASSES).enumerate() {
                let scale = [1.0f32 / 32.0, 1.0 / 16.0, 1.0 / 8.0][(block + phase) % 3];
                let h = (block * 17 + phase * 11) % NUM_CLASSES;
                r[h] = scale;
                r[(h + 53) % NUM_CLASSES] = 2.0 * scale;
                r[(h + 107) % NUM_CLASSES] = 4.0 * scale;
            }
            if zero {
                let off = sources[target * s.n + other] as usize * NUM_CLASSES;
                reaches[off..off + NUM_CLASSES].fill(0.0);
            }
            if phase == 2 {
                assert!(gpu.read_u32(&gpu.d_mw_active).iter().all(|&x| x == 0));
            }
            gpu.d_reach = dbuf(&gpu._device, &reaches);
            gpu.reach_mass_now();
            gpu.d_val = dbuf(&gpu._device, &vec![123456.0f32; gpu.d_val.len_of::<f32>()]);
            gpu.d_mw_cdf = dbuf(&gpu._device, &vec![f32::NAN; gpu.d_mw_cdf.len_of::<f32>()]);
            if expect_normalized {
                gpu.d_mw_normalized = dbuf(
                    &gpu._device,
                    &vec![f32::NAN; gpu.d_mw_normalized.len_of::<f32>()],
                );
            }
            gpu.terminals_masked_now(p as i32, gate);
            let actual = gpu.read_f32(&gpu.d_val);
            let local: Vec<Vec<f32>> = (0..s.n)
                .map(|q| {
                    let off = sources[target * s.n + q] as usize * NUM_CLASSES;
                    reaches[off..off + NUM_CLASSES].to_vec()
                })
                .collect();
            let mut expected = vec![0f32; NUM_CLASSES];
            s.terminal_value(target, p, &local, &mut expected);
            for h in 0..NUM_CLASSES {
                assert!(
                    actual[base + h].is_finite() && (actual[base + h] - expected[h]).abs() < 2e-5,
                    "budget {budget}, phase {phase}, h {h}: {} vs {}",
                    actual[base + h],
                    expected[h]
                );
            }
            if zero {
                assert!(actual[base..base + NUM_CLASSES].iter().all(|&x| x == 0.0));
            }
            terminal_records.push(
                actual[base..base + NUM_CLASSES]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
            );
        }
        terminal_snapshots.push(terminal_records);
    }
    assert_eq!(
        cache_modes[0], cache_modes[1],
        "HU cache mode must not confound the comparison"
    );
    for (step, (a, b)) in snapshots[0].iter().zip(&snapshots[1]).enumerate() {
        for (label, x, y) in [("regrets", &a.0, &b.0), ("strategy", &a.1, &b.1)] {
            assert_eq!(x.len(), y.len());
            if let Some(i) = x.iter().zip(y).position(|(u, v)| u != v) {
                panic!(
                    "{label} differs at iteration {}, index {i}: {:08x} vs {:08x}",
                    step + 1,
                    x[i],
                    y[i]
                );
            }
        }
        assert_eq!(a.2, b.2, "gap bits differ at iteration {}", step + 1);
        assert_eq!(a.3, b.3, "EV bits differ at iteration {}", step + 1);
    }
    assert_eq!(
        terminal_snapshots[0], terminal_snapshots[1],
        "direct stale/zero/ungated terminal behavior must match"
    );
}

#[test]
fn coupled_compact_and_union_storage_have_identical_outputs() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin");
    let eq = Arc::new(crate::preflop::equity::EquityTable::load_or_build(
        path, 20000,
    ));
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions":["CO","BTN","SB","BB"], "stack":5.0, "posts":[0.0,0.0,0.5,1.0],
        "limp":true, "open_raises":[2.0], "raise_mults":[3.0], "max_raises":1,
        "add_allin":false, "rake_pct":5.0, "rake_cap":1.0, "realization":"raw"
    }))
    .unwrap();
    let mut results = Vec::new();
    let mut metadata = Vec::new();
    for allow_compact in [false, true] {
        let mut s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        let sources = reach_sources(&s);
        let plan = EquityCachePlan::multiway(&s, &sources);
        let mapping = MultiwayCompactPlan::build(&plan, s.n).unwrap();
        assert!(mapping.enabled, "fixture must exercise compact storage");
        // Validate every actual terminal/seat reference against the inverse
        // work-span mapping before involving a CUDA kernel.
        for (nd, node) in s
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == KIND_POT_SHARE && n.live.count_ones() >= 3)
        {
            for p in 0..s.n {
                if node.live & (1 << p) == 0 {
                    continue;
                }
                for q in 0..s.n {
                    if p == q || node.live & (1 << q) == 0 {
                        continue;
                    }
                    let global = plan.slots[sources[nd * s.n + q] as usize] as usize;
                    let local = mapping.map[p * plan.blocks.len() + global] as usize;
                    let (start, count) = plan.spans[p];
                    assert!(local < count as usize && local < mapping.capacity);
                    assert_eq!(plan.work[start as usize + local] as usize, global);
                }
            }
        }
        let mut gpu = PreflopGpu::new_with_layout(&s, 2000, allow_compact).unwrap();
        assert_eq!(gpu.use_mw_compact != 0, allow_compact);
        assert_eq!(gpu.mw_batch, 32);
        assert!(gpu.use_mw_normalized);
        metadata.push((
            gpu.use_eq_cache,
            gpu.d_mw_cdf.len_of::<f32>(),
            gpu.d_mw_normalized.len_of::<f32>(),
        ));
        let mut snapshots = Vec::new();
        for _ in 0..3 {
            gpu.iterate(&mut s).unwrap();
            let (gaps, evs) = gpu.gaps_and_evs().unwrap();
            snapshots.push((
                gpu.read_f32(&gpu.d_regrets)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                gpu.read_f32(&gpu.d_strat)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                gaps.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                evs.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ));
        }
        // Alternate differently sized seat spans. Poisoning the same compact
        // capacity catches stale reads beyond the new seat's populated span.
        let mut terminal_values = Vec::new();
        for (p, gate) in [(0usize, 1i32), (3, 0), (1, 1), (0, 0)] {
            gpu.d_mw_cdf = dbuf(&gpu._device, &vec![f32::NAN; gpu.d_mw_cdf.len_of::<f32>()]);
            gpu.d_mw_normalized = dbuf(
                &gpu._device,
                &vec![f32::NAN; gpu.d_mw_normalized.len_of::<f32>()],
            );
            gpu.d_val = dbuf(&gpu._device, &vec![123456.0f32; gpu.d_val.len_of::<f32>()]);
            gpu.terminals_masked_now(p as i32, gate);
            let actual = gpu.read_f32(&gpu.d_val);
            assert!(
                actual.iter().all(|x| x.is_finite()),
                "compact stale read: p {p}, gate {gate}"
            );
            terminal_values.push(actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        results.push((snapshots, terminal_values));
    }
    assert_eq!(metadata[0].0, metadata[1].0);
    assert!(metadata[1].1 < metadata[0].1 && metadata[1].2 < metadata[0].2);
    for (step, (a, b)) in results[0].0.iter().zip(&results[1].0).enumerate() {
        for (label, x, y) in [("regret", &a.0, &b.0), ("strategy", &a.1, &b.1)] {
            assert_eq!(x.len(), y.len());
            if let Some(i) = x.iter().zip(y).position(|(u, v)| u != v) {
                panic!(
                    "{label} differs at iteration {}, index {i}: {:08x} vs {:08x}",
                    step + 1,
                    x[i],
                    y[i]
                );
            }
        }
        assert_eq!(a.2, b.2, "gap bits differ at step {step}");
        assert_eq!(a.3, b.3, "EV bits differ at step {step}");
    }
    for (state, (a, b)) in results[0].1.iter().zip(&results[1].1).enumerate() {
        assert_eq!(a.len(), b.len());
        if let Some(i) = a.iter().zip(b).position(|(u, v)| u != v) {
            panic!(
                "terminal storage differs at state {state}, index {i}: {:08x} vs {:08x}",
                a[i], b[i]
            );
        }
    }
}

#[test]
fn coupled_terminal_matches_cpu_across_particle_batches() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin");
    let eq = Arc::new(crate::preflop::equity::EquityTable::load_or_build(
        path, 20000,
    ));
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions":["BTN","SB","BB"], "stack":5.0, "posts":[0.0,0.5,1.0],
        "limp":true, "open_raises":[2.0], "raise_mults":[3.0], "max_raises":1,
        "add_allin":false, "rake_pct":5.0, "rake_cap":1.0, "realization":"raw"
    }))
    .unwrap();
    // Exercise every exact opponent-count specialization O=2..8.
    for n in 3usize..=9 {
        let mut cfg = cfg.clone();
        if n != 3 {
            cfg.positions = (0..n).map(|p| format!("P{p}")).collect();
            cfg.positions[n - 2] = "SB".into();
            cfg.positions[n - 1] = "BB".into();
            cfg.posts = vec![0.0; n];
            cfg.posts[n - 2] = 0.5;
            cfg.posts[n - 1] = 1.0;
            cfg.open_raises.clear();
            cfg.stack = 2.0;
        }
        let s = PreflopSolver::new(cfg, eq.clone()).unwrap();
        assert_eq!(s.multiway_equity_model(), "coupled_deck_v1");
        let mut gpu = PreflopGpu::new(&s, 2000).unwrap();
        assert_eq!(gpu.use_multiway, 1);
        let sources = gpu.read_u32(&gpu.d_reach_src);
        let slots = gpu.read_u32(&gpu.d_val_slot);
        let target = s
            .nodes
            .iter()
            .position(|n| n.kind == KIND_POT_SHARE && n.live.count_ones() as usize == s.n)
            .unwrap();
        gpu.down_now(1, 0);
        let mut reaches = gpu.read_f32(&gpu.d_reach);
        // Unit counterfactual mass keeps a strict absolute tolerance meaningful
        // even at the nine-seat terminal after many preceding calls.
        for r in reaches.chunks_exact_mut(NUM_CLASSES) {
            let mass: f32 = r.iter().sum();
            if mass > 0.0 {
                for x in r {
                    *x /= mass;
                }
            }
        }
        gpu.d_reach = dbuf(&gpu._device, &reaches);
        gpu.reach_mass_now();
        let local: Vec<Vec<f32>> = (0..s.n)
            .map(|p| {
                let base = sources[target * s.n + p] as usize * NUM_CLASSES;
                reaches[base..base + NUM_CLASSES].to_vec()
            })
            .collect();
        // Seven exercises a partial final batch; one verifies bounded scratch
        // never silently switches to the old equity formula.
        for batch in [32u32, 7, 1] {
            gpu.mw_batch = batch;
            let mut terminal_bits = Vec::<Vec<u32>>::new();
            for p in 0..s.n {
                gpu.terminals_now(p as i32);
                let actual = gpu.read_f32(&gpu.d_val);
                let mut expected = vec![0.; NUM_CLASSES];
                s.terminal_value(target, p, &local, &mut expected);
                let base = slots[target] as usize * NUM_CLASSES;
                for h in 0..NUM_CLASSES {
                    assert!(
                        (actual[base + h] - expected[h]).abs() < 2e-5,
                        "n {n}, batch {batch}, p {p}, h {h}: {} vs {}",
                        actual[base + h],
                        expected[h]
                    );
                }
                terminal_bits.push(
                    actual[base..base + NUM_CLASSES]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect(),
                );
            }
            // Optional exact GPU-control evidence: run this same test patch
            // before/after kernel specialization and compare every f32 bit.
            // Different batch sizes may legitimately round differently, so
            // compare control/candidate only at the same (n, batch).
            if std::env::var("PREFLOP_MW_TERMINAL_BITS").as_deref() == Ok("1") {
                println!(
                    "PREFLOP_MW_TERMINAL_BITS {}",
                    serde_json::json!({
                        "seats": n, "opponents": n-1, "batch": batch,
                        "model": s.multiway_equity_model(), "bits_by_seat": terminal_bits,
                    })
                );
            }
        }
    }
}

#[test]
fn coupled_active_slots_preserve_counterfactual_zero_reach_and_reset_masks() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin");
    let eq = Arc::new(crate::preflop::equity::EquityTable::load_or_build(
        path, 20000,
    ));
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions":["CO","BTN","SB","BB"], "stack":2.0,
        "posts":[0.0,0.0,0.5,1.0], "limp":true, "open_raises":[],
        "raise_mults":[], "max_raises":1, "add_allin":false,
        "rake_pct":5.0, "rake_cap":1.0, "realization":"raw"
    }))
    .unwrap();
    let s = PreflopSolver::new(cfg, eq).unwrap();
    let mut gpu = PreflopGpu::new(&s, 2000).unwrap();
    assert_eq!(gpu.use_multiway, 1);
    // Three live seats plus a folded opponent distinguishes pot eligibility
    // from the counterfactual reach product, which includes the folded seat.
    let target = s
        .nodes
        .iter()
        .position(|nd| nd.kind == KIND_POT_SHARE && nd.live.count_ones() == 3)
        .unwrap();
    let live: Vec<usize> = (0..s.n)
        .filter(|&q| s.nodes[target].live & (1 << q) != 0)
        .collect();
    let folded = (0..s.n)
        .find(|&q| s.nodes[target].live & (1 << q) == 0)
        .unwrap();
    let (p, other) = (live[0], live[1]);
    let sources = gpu.read_u32(&gpu.d_reach_src);
    let value_slots = gpu.read_u32(&gpu.d_val_slot);
    let cdf_slots = gpu.read_u32(&gpu.d_mw_slots);
    let source = |q: usize| sources[target * s.n + q] as usize;
    assert_eq!(
        (0..s.n)
            .map(|q| source(q))
            .collect::<std::collections::HashSet<_>>()
            .len(),
        s.n
    );
    // Isolate one multiway terminal, so every expected active slot is known.
    // Retain the production slot mapping and ordinary terminal kernel.
    gpu.d_mw_terms = dbuf(&gpu._device, &[target as u32]);
    gpu.mw_nterms = 1;
    let mut baseline = vec![0f32; gpu.d_reach.len_of::<f32>()];
    for (block, r) in baseline.chunks_exact_mut(NUM_CLASSES).enumerate() {
        // Dyadic probabilities give exact unit reach mass with asymmetric
        // ranges, avoiding reduction tolerance masking a reach-product bug.
        r[(block * 17) % NUM_CLASSES] = 0.5;
        r[(block * 17 + 53) % NUM_CLASSES] = 0.25;
        r[(block * 17 + 107) % NUM_CLASSES] = 0.25;
    }
    let base = value_slots[target] as usize * NUM_CLASSES;
    for batch in [32u32, 7, 1] {
        gpu.mw_batch = batch;
        // The middle calls change traverser without replacing/reinitializing
        // active/probability scratch. This exercises stale flags both ways.
        let cases = [
            ("positive", p, None),
            ("zero own reach", p, Some(p)),
            (
                "zero live opponent after changing traverser",
                other,
                Some(p),
            ),
            ("positive after zero", p, None),
            ("zero live opponent", p, Some(other)),
            ("positive different traverser", other, None),
            ("zero folded opponent", p, Some(folded)),
            ("positive after folded zero", p, None),
        ];
        for (label, traverser, zero_seat) in cases {
            let mut reaches = baseline.clone();
            if let Some(q) = zero_seat {
                let off = source(q) * NUM_CLASSES;
                reaches[off..off + NUM_CLASSES].fill(0.0);
            }
            gpu.d_reach = dbuf(&gpu._device, &reaches);
            gpu.reach_mass_now();
            // Missing first-batch zero writes and reads of ungathered CDFs
            // must fail conspicuously instead of inheriting plausible data.
            gpu.d_val = dbuf(&gpu._device, &vec![123456.0f32; gpu.d_val.len_of::<f32>()]);
            gpu.d_mw_cdf = dbuf(&gpu._device, &vec![f32::NAN; gpu.d_mw_cdf.len_of::<f32>()]);
            gpu.terminals_now(traverser as i32);
            let actual = gpu.read_f32(&gpu.d_val);
            let local: Vec<Vec<f32>> = (0..s.n)
                .map(|q| {
                    let off = source(q) * NUM_CLASSES;
                    reaches[off..off + NUM_CLASSES].to_vec()
                })
                .collect();
            let mut expected = vec![0f32; NUM_CLASSES];
            s.terminal_value(target, traverser, &local, &mut expected);
            let zero_opponent = zero_seat.is_some_and(|q| q != traverser);
            if zero_opponent {
                assert!(
                    actual[base..base + NUM_CLASSES].iter().all(|&v| v == 0.0),
                    "{label}, batch {batch}"
                );
            } else {
                assert!(
                    expected.iter().any(|v| v.abs() > 1e-4),
                    "nontrivial fixture required"
                );
            }
            for h in 0..NUM_CLASSES {
                assert!(
                    actual[base + h].is_finite() && (actual[base + h] - expected[h]).abs() < 2e-5,
                    "{label}, batch {batch}, h {h}: {} vs {}",
                    actual[base + h],
                    expected[h]
                );
            }
            let active = gpu.read_u32(&gpu.d_mw_active);
            let prob = gpu.read_f32(&gpu.d_mw_prob);
            assert_eq!(prob[0], if zero_opponent { 0.0 } else { 1.0 }, "{label}");
            let mut expected_active = vec![0u32; active.len()];
            if !zero_opponent {
                for &q in &live {
                    if q != traverser {
                        expected_active[cdf_slots[source(q)] as usize] = 1;
                    }
                }
            }
            assert_eq!(
                active, expected_active,
                "stale or missing slot mark: {label}, batch {batch}"
            );
        }
    }
}

#[test]
fn coupled_normalized_reach_refreshes_nonunit_inputs_and_ungated_evaluation() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin");
    let eq = Arc::new(crate::preflop::equity::EquityTable::load_or_build(
        path, 20000,
    ));
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions":["BTN","SB","BB"], "stack":2.0, "posts":[0.0,0.5,1.0],
        "limp":true, "open_raises":[], "raise_mults":[], "max_raises":1,
        "add_allin":false, "rake_pct":5.0, "rake_cap":1.0, "realization":"raw"
    }))
    .unwrap();
    let s = PreflopSolver::new(cfg, eq).unwrap();
    let mut gpu = PreflopGpu::new(&s, 2000).unwrap();
    let target = s
        .nodes
        .iter()
        .position(|nd| nd.kind == KIND_POT_SHARE && nd.live.count_ones() == 3)
        .unwrap();
    let sources = gpu.read_u32(&gpu.d_reach_src);
    let value_slots = gpu.read_u32(&gpu.d_val_slot);
    let slot_blocks = gpu.read_u32(&gpu.d_mw_blocks);
    let work = gpu.read_u32(&gpu.d_mw_work);
    gpu.d_mw_terms = dbuf(&gpu._device, &[target as u32]);
    gpu.mw_nterms = 1;
    let (p, other) = (0usize, 1usize);
    let base = value_slots[target] as usize * NUM_CLASSES;
    for batch in [32u32, 7, 1] {
        gpu.mw_batch = batch;
        // Each phase changes both total mass and hand composition. Thus a
        // cached normalized distribution cannot pass merely by rescaling.
        for (phase, gate, zero_opponent, poison) in [
            (0usize, 1i32, false, true),
            (1, 1, true, false),
            (2, 0, false, true),  // empty stale active mask must be ignored
            (3, 0, false, false), // old finite normalized values must refresh
            (4, 1, false, true),
            (5, 0, true, false),
            (6, 0, false, true),
        ] {
            let mut reaches = vec![0f32; gpu.d_reach.len_of::<f32>()];
            for (block, r) in reaches.chunks_exact_mut(NUM_CLASSES).enumerate() {
                // Unit weights[1,2,4] divided by32/16/8 give non-unit exact
                // dyadic masses and nontrivial f32 division by seven.
                let scale = [1.0f32 / 32.0, 1.0 / 16.0, 1.0 / 8.0][(block + phase) % 3];
                let h = (block * 17 + phase * 11) % NUM_CLASSES;
                r[h] = scale;
                r[(h + 53) % NUM_CLASSES] = 2.0 * scale;
                r[(h + 107) % NUM_CLASSES] = 4.0 * scale;
            }
            if zero_opponent {
                let off = sources[target * s.n + other] as usize * NUM_CLASSES;
                reaches[off..off + NUM_CLASSES].fill(0.0);
            }
            if phase == 2 {
                assert!(
                    gpu.read_u32(&gpu.d_mw_active).iter().all(|&x| x == 0),
                    "preceding gated zero case must leave an empty mask"
                );
            }
            gpu.d_reach = dbuf(&gpu._device, &reaches);
            gpu.reach_mass_now();
            if poison {
                gpu.d_mw_normalized = dbuf(
                    &gpu._device,
                    &vec![f32::NAN; gpu.d_mw_normalized.len_of::<f32>()],
                );
            }
            gpu.d_mw_cdf = dbuf(&gpu._device, &vec![f32::NAN; gpu.d_mw_cdf.len_of::<f32>()]);
            gpu.d_val = dbuf(&gpu._device, &vec![123456.0f32; gpu.d_val.len_of::<f32>()]);
            gpu.terminals_masked_now(p as i32, gate);
            let mass = gpu.read_f32(&gpu.d_reach_mass);
            let active = gpu.read_u32(&gpu.d_mw_active);
            let normalized = gpu.read_f32(&gpu.d_mw_normalized);
            let compact_slots = gpu.read_u32(&gpu.d_mw_compact);
            let (start, count) = gpu.mw_spans[p];
            let mut checked = 0;
            for &slot in &work[start as usize..(start + count) as usize] {
                let slot = slot as usize;
                let block = slot_blocks[slot] as usize;
                if (gate != 0 && active[slot] == 0) || mass[block] <= 0.0 {
                    continue;
                }
                assert_ne!(mass[block], 1.0, "non-unit mass fixture required");
                for h in 0..NUM_CLASSES {
                    let expected = reaches[block * NUM_CLASSES + h] / mass[block];
                    let storage_slot = if gpu.use_mw_compact != 0 {
                        compact_slots[p * gpu.mw_union_slots as usize + slot] as usize
                    } else {
                        slot
                    };
                    assert_eq!(
                        normalized[storage_slot * NUM_CLASSES + h].to_bits(),
                        expected.to_bits(),
                        "phase {phase}, gate {gate}, batch {batch}, slot {slot}, h {h}"
                    );
                }
                checked += 1;
            }
            if !zero_opponent {
                assert!(checked > 0);
            }
            let local: Vec<Vec<f32>> = (0..s.n)
                .map(|q| {
                    let off = sources[target * s.n + q] as usize * NUM_CLASSES;
                    reaches[off..off + NUM_CLASSES].to_vec()
                })
                .collect();
            let mut expected = vec![0f32; NUM_CLASSES];
            s.terminal_value(target, p, &local, &mut expected);
            let actual = gpu.read_f32(&gpu.d_val);
            for h in 0..NUM_CLASSES {
                assert!(
                    actual[base + h].is_finite() && (actual[base + h] - expected[h]).abs() < 2e-5,
                    "phase {phase}, gate {gate}, batch {batch}, h {h}: {} vs {}",
                    actual[base + h],
                    expected[h]
                );
            }
            if zero_opponent {
                assert!(actual[base..base + NUM_CLASSES].iter().all(|&x| x == 0.0));
            }
        }
    }
}

fn legacy_solver(
    cfg: PreflopConfig,
    eq: Arc<crate::preflop::equity::EquityTable>,
) -> Result<PreflopSolver, String> {
    let mut s = PreflopSolver::new(cfg, eq)?;
    s.set_multiway_equity_model("legacy_product")?;
    Ok(s)
}
#[test]
fn reach_mass_preserves_original_addition_tree() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin");
    let eq = Arc::new(crate::preflop::equity::EquityTable::load_or_build(
        path, 20000,
    ));
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions":["SB","BB"], "stack":10.0, "posts":[0.5,1.0],
        "open_raises":[2.5], "raise_mults":[3.0], "max_raises":1,
        "realization":"static"
    }))
    .unwrap();
    let s = legacy_solver(cfg, eq).unwrap();
    let gpu = PreflopGpu::new(&s, 2000).unwrap();
    let mut inputs = vec![0f32; 16 * NUM_CLASSES];
    let patterns = [
        0u32, 0x80000000, 1, 0x80000001, 0x3dcccccd, 0xbdcccccd, 0x358637bd, 0x49742400, 0xc9742400,
    ];
    for (i, v) in inputs.iter_mut().enumerate() {
        *v = f32::from_bits(patterns[(i * 17 + i / NUM_CLASSES) % patterns.len()]);
    }
    inputs[..NUM_CLASSES].fill(0.0);
    inputs[NUM_CLASSES..2 * NUM_CLASSES].fill(-0.0);
    inputs[2 * NUM_CLASSES..3 * NUM_CLASSES].fill(f32::from_bits(1));
    inputs[3 * NUM_CLASSES..4 * NUM_CLASSES].fill(f32::from_bits(0x80000001));
    // Apple GPUs flush f32 subnormals to zero (MSL allows it and the
    // hardware does it whatever the fast-math setting), where CUDA and the
    // CPU keep them: the addition tree is the same, with every operand and
    // sum flushed. Blocks of subnormals sum to zero; the rest match CUDA.
    let ftz = |x: f32| {
        if x.is_subnormal() {
            0f32.copysign(x)
        } else {
            x
        }
    };
    let mut expected = Vec::new();
    for values in inputs.chunks_exact(NUM_CLASSES) {
        let mut sums = [0f32; 256];
        for (dst, value) in sums.iter_mut().zip(values) {
            *dst = ftz(*dst + ftz(*value));
        }
        for step in [128, 64, 32, 16, 8, 4, 2, 1] {
            for h in 0..step {
                sums[h] = ftz(sums[h] + sums[h + step]);
            }
        }
        expected.push(sums[0].to_bits());
    }
    let input = dbuf(&gpu._device, &inputs);
    let output = dzero(&gpu._device, 16 * 4);
    gpu.reach_mass_of(&input, &output);
    let actual = gpu.read_f32(&output);
    assert_eq!(
        actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn compact_reach_has_unique_writers_and_fits_smaller_budget() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin");
    let eq = Arc::new(crate::preflop::equity::EquityTable::load_or_build(
        path, 20000,
    ));
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions":["UTG","HJ","CO","BTN","SB","BB"], "stack":100.0,
        "posts":[0.0,0.0,0.0,0.0,0.5,1.0], "limp":true,
        "open_raises":[2.5,4.0], "raise_mults":[3.0], "max_raises":3,
        "allin_threshold":0.85, "add_allin":false, "rake_pct":5.0,
        "rake_cap":3.0, "realization":"static"
    }))
    .unwrap();
    let mut s = legacy_solver(cfg, eq).unwrap();
    let values = ValuePlan::build(&s);
    assert_eq!(values.slots[0], 0);
    assert!(values.blocks < s.nodes.len());
    assert!(values
        .slots
        .iter()
        .all(|&slot| (slot as usize) < values.blocks));
    let terminal: std::collections::HashSet<_> = s
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.kind != KIND_ACTION)
        .map(|(i, _)| values.slots[i])
        .collect();
    assert_eq!(
        terminal.len(),
        s.nodes.iter().filter(|n| n.kind != KIND_ACTION).count()
    );
    let mut previous = std::collections::HashSet::new();
    let mut used = terminal.clone();
    for &(start, count) in &values.spans {
        let nodes = &values.action_nodes[start as usize..(start + count) as usize];
        let writes: std::collections::HashSet<_> =
            nodes.iter().map(|&n| values.slots[n as usize]).collect();
        assert_eq!(writes.len(), count as usize);
        assert!(writes.is_disjoint(&terminal));
        assert!(writes.is_disjoint(&previous));
        for &n in nodes {
            for a in 0..s.nodes[n as usize].actions.len() {
                assert!(!writes.contains(&values.slots[s.child(n as usize, a)]));
            }
        }
        used.extend(writes.iter().copied());
        previous = writes;
    }
    assert_eq!(used.len(), values.blocks);
    // This workload required about 1.2 GB before reach sharing.
    let mut gpu = PreflopGpu::new(&s, 700).expect("compact reach should fit 700 MB");
    let sources = gpu.read_u32(&gpu.d_reach_src);
    let blocks = gpu.d_reach.len_of::<f32>() / NUM_CLASSES;
    assert!(sources.iter().all(|&source| (source as usize) < blocks));
    let mut written = std::collections::HashSet::new();
    for q in 0..s.n {
        assert!(written.insert(sources[q]));
    }
    for (i, node) in s.nodes.iter().enumerate() {
        if node.kind != KIND_ACTION {
            continue;
        }
        let actor = node.actor as usize;
        for a in 0..node.actions.len() {
            let c = s.child(i, a);
            for q in 0..s.n {
                let parent = sources[i * s.n + q];
                let child = sources[c * s.n + q];
                if q == actor {
                    assert_ne!(parent, child);
                    assert!(
                        written.insert(child),
                        "two action edges must not share a writable block"
                    );
                } else {
                    assert_eq!(parent, child, "unchanged reach must retain its source");
                }
            }
        }
    }
    assert_eq!(
        written.len(),
        blocks,
        "every allocated reach block has exactly one writer"
    );
    gpu.iterate(&mut s).unwrap();
    gpu.sync_to_cpu(&mut s).unwrap();
}

#[test]
fn captured_learning_matches_eager_and_preserves_stop() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin");
    let eq = Arc::new(crate::preflop::equity::EquityTable::load_or_build(
        path, 20000,
    ));
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions":["SB","BB"], "stack":25.0, "posts":[0.5,1.0],
        "limp":true, "open_raises":[2.0,2.5], "raise_mults":[3.0],
        "max_raises":3, "add_allin":true, "realization":"static"
    }))
    .unwrap();
    let mut a = legacy_solver(cfg.clone(), eq.clone()).unwrap();
    let mut b = legacy_solver(cfg, eq).unwrap();
    a.iteration = 37;
    b.iteration = 37;
    let mut graph = PreflopGpu::new(&a, 2000).unwrap();
    let mut eager = PreflopGpu::new(&b, 2000).unwrap();
    // Compare graph + cached equities to eager + direct equities.
    eager.use_eq_cache = 0;
    for _ in 0..15 {
        graph.iterate(&mut a).unwrap();
        eager.iterate(&mut b).unwrap();
    }
    graph.sync_to_cpu(&mut a).unwrap();
    eager.sync_to_cpu(&mut b).unwrap();
    assert_eq!(a.arena_snapshot(), b.arena_snapshot());
    assert_eq!(graph.gaps_and_evs().unwrap(), eager.gaps_and_evs().unwrap());
    let stop = AtomicBool::new(true);
    assert!(!graph.try_iterate(&mut a, Some(&stop)).unwrap());
    graph.sync_to_cpu(&mut a).unwrap();
    assert_eq!(a.iteration, b.iteration);
    assert_eq!(a.arena_snapshot(), b.arena_snapshot());
    stop.store(false, Ordering::Relaxed);
    assert!(graph.try_iterate(&mut a, Some(&stop)).unwrap());
    eager.iterate(&mut b).unwrap();
    graph.sync_to_cpu(&mut a).unwrap();
    eager.sync_to_cpu(&mut b).unwrap();
    assert_eq!(a.arena_snapshot(), b.arena_snapshot());
}

#[test]
fn detached_iterations_preserve_exact_trajectory_stale_host_stop_and_resume() {
    let eq = phase_test_equity();
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions":["BTN","SB","BB"],"stack":5.0,"posts":[0.0,0.5,1.0],
        "limp":true,"open_raises":[2.0],"raise_mults":[3.0],"max_raises":1,
        "add_allin":false,"rake_pct":5.0,"rake_cap":1.0,"realization":"raw"
    }))
    .unwrap();
    for model in [super::super::multiway::MODEL] {
        let mut reference = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        let mut host = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        reference.set_multiway_equity_model(model).unwrap();
        host.set_multiway_equity_model(model).unwrap();
        reference.iteration = 17;
        host.iteration = 17;
        let mut old = PreflopGpu::new(&reference, 2000).unwrap();
        let mut detached = PreflopGpu::new(&host, 2000).unwrap();
        let frozen_host = host.arena_snapshot();
        let mut counter = 17;
        let stop = AtomicBool::new(false);
        for pass in 0..4 {
            // Host metadata may intentionally be an older published clock;
            // poison it here to detect any accidental shared-solver read.
            host.iteration = 10_000 + pass;
            assert!(detached
                .try_iterate_counter(&mut counter, Some(&stop))
                .unwrap());
            old.iterate(&mut reference).unwrap();
            assert_eq!(counter, reference.iteration);
            assert_eq!(host.iteration, 10_000 + pass);
            assert_eq!(host.arena_snapshot(), frozen_host);
            assert_eq!(
                detached.gaps_and_evs().unwrap(),
                old.gaps_and_evs().unwrap()
            );
            if pass == 1 {
                let before = detached.read_f32(&detached.d_regrets);
                let before_sums = detached.read_f32(&detached.d_strat);
                let prior_counter = counter;
                stop.store(true, Ordering::Relaxed);
                assert!(!detached
                    .try_iterate_counter(&mut counter, Some(&stop))
                    .unwrap());
                assert_eq!(counter, prior_counter);
                assert_eq!(detached.read_f32(&detached.d_regrets), before);
                assert_eq!(detached.read_f32(&detached.d_strat), before_sums);
                stop.store(false, Ordering::Relaxed);
            }
        }
        detached.sync_to_cpu(&mut host).unwrap();
        host.iteration = counter; // Same successful-publication commit as server.
        old.sync_to_cpu(&mut reference).unwrap();
        assert_eq!(host.arena_snapshot(), reference.arena_snapshot());
        assert_eq!(host.iteration, reference.iteration);
        drop(detached);
        let mut resumed = PreflopGpu::new(&host, 2000).unwrap();
        assert!(resumed.try_iterate_counter(&mut counter, None).unwrap());
        old.iterate(&mut reference).unwrap();
        resumed.sync_to_cpu(&mut host).unwrap();
        host.iteration = counter;
        old.sync_to_cpu(&mut reference).unwrap();
        assert_eq!(host.arena_snapshot(), reference.arena_snapshot());
        assert_eq!(host.iteration, reference.iteration);
        assert_eq!(resumed.gaps_and_evs().unwrap(), old.gaps_and_evs().unwrap());
    }
}

fn assert_cached_evaluation(s: &mut PreflopSolver) {
    let mut gpu = PreflopGpu::new(s, 2000).expect("test requires Metal");
    for _ in 0..5 {
        gpu.iterate(s).unwrap();
    }
    gpu.sync_to_cpu(s).unwrap();
    let before = s.arena_snapshot();
    let iteration = s.iteration;

    // Original algorithm: a complete independent traversal for every
    // seat and every mode. Compare exact bits, not a convergence margin.
    let cached = gpu.use_eq_cache;
    gpu.use_eq_cache = 0;
    let mut expected_gaps = Vec::new();
    let mut expected_evs = Vec::new();
    for p in 0..gpu.np {
        gpu.sweep_now(p, if gpu.constrained_br[p as usize] { 3 } else { 2 });
        let br = gpu.root_dot();
        gpu.sweep_now(p, 1);
        let avg = gpu.root_dot();
        expected_gaps.push((br - avg).to_bits());
        expected_evs.push(avg.to_bits());
    }
    gpu.use_eq_cache = cached;
    for _ in 0..2 {
        let (gaps, evs) = gpu.gaps_and_evs().unwrap();
        assert!(gaps.iter().chain(&evs).all(|v| v.is_finite()));
        assert_eq!(
            gaps.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_gaps
        );
        assert_eq!(
            evs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_evs
        );
    }
    gpu.sync_to_cpu(s).unwrap();
    assert_eq!(iteration, s.iteration);
    assert_eq!(
        before,
        s.arena_snapshot(),
        "evaluation must not change learning state"
    );
}

#[test]
fn cached_evaluation_matches_full_sweeps_exactly() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin");
    let eq = Arc::new(crate::preflop::equity::EquityTable::load_or_build(
        path, 20000,
    ));
    for n in [2, 3] {
        for realization in ["raw", "static", "calibrated", "balanced"] {
            let mut posts = vec![0.0; n];
            posts[n - 2] = 0.5;
            posts[n - 1] = 1.0;
            let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
                "positions": (0..n).map(|p| format!("P{p}")).collect::<Vec<_>>(),
                "stack": 12.0, "posts": posts, "limp": true,
                "open_raises": [2.0, 3.0], "raise_mults": [2.5],
                "max_raises": 2, "add_allin": true, "rake_pct": 5.0,
                "rake_cap": 1.0, "realization": realization,
            }))
            .unwrap();
            let mut s = legacy_solver(cfg, eq.clone()).unwrap();
            if realization == "calibrated" {
                assert!(s.fit.is_some(), "test requires the calibrated fit");
            }
            assert_cached_evaluation(&mut s);

            s.lock_point(&[], None).unwrap();
            let mut buckets = vec![None; NUM_BUCKETS];
            buckets[super::super::BUCKET_VS_RAISE as usize] = Some(BucketPolicy {
                raise_multiples: Vec::new(),
                raise_sizes: Vec::new(),
                call: vec![0.5; NUM_CLASSES],
                raise: vec![0.1; NUM_CLASSES],
                jam: vec![0.0; NUM_CLASSES],
                raise_size: "max".into(),
            });
            let mut profiles = vec![None; n];
            profiles[1] = Some(SeatProfile {
                name: "test profile".into(),
                buckets,
                vs_raise_bands: None,
                postflop: None,
                limp_defense: None,
                response: None,
            });
            s.set_table(vec![false; n], profiles).unwrap();
            assert_cached_evaluation(&mut s);

            let mut adaptive = s.seat_profiles.clone();
            adaptive[1].as_mut().unwrap().response = Some(super::super::ProfileResponse {
                adaptive_from: Some(0.25),
                ..Default::default()
            });
            s.set_table(vec![false; n], adaptive).unwrap();
            assert_cached_evaluation(&mut s);
            let mut fixed = s.seat_profiles.clone();
            fixed[1].as_mut().unwrap().response = None;
            s.set_table(vec![false; n], fixed).unwrap();
            s.iterate();

            // Includes the bleed measurement of seats frozen by hero
            // mode, not just the seats whose strategies are learning.
            s.set_hero(Some(0)).unwrap();
            assert_cached_evaluation(&mut s);
        }
    }
}
