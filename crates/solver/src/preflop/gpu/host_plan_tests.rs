//! Host-only tests of the preflop GPU planner (`host_plan.rs`): no device
//! is needed. Both engines mount this file.
use super::host_plan::*;
use crate::preflop::{equity::NUM_CLASSES, PreflopSolver, KIND_ACTION};
use std::sync::Arc;

#[cfg(test)]
mod forced_budget_tests {
    use super::*;
    use crate::preflop::{BucketPolicy, PreflopConfig, SeatProfile, NUM_BUCKETS};

    fn fixture() -> PreflopSolver {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cache/preflop_eq169.bin");
        let cache = std::fs::read(path).expect("existing cache required");
        assert_eq!(cache.len(), 4 + NUM_CLASSES * NUM_CLASSES * 4);
        let samples = u32::from_le_bytes(cache[..4].try_into().unwrap());
        let eq = Arc::new(crate::preflop::equity::EquityTable::load_or_build(
            path, samples,
        ));
        let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
            "positions":["BTN","SB","BB"],"posts":[0,0.5,1],"stack":6,
            "limp":true,"open_raises":[2],"raise_mults":[2],"max_raises":2,
            "add_allin":true,"realization":"raw"
        }))
        .unwrap();
        PreflopSolver::new(cfg, eq).unwrap()
    }
    fn policy() -> BucketPolicy {
        serde_json::from_value(serde_json::json!({
            "call":vec![0.3;NUM_CLASSES],"raise":vec![0.4;NUM_CLASSES],
            "jam":vec![0.1;NUM_CLASSES],"raise_size":"max"
        }))
        .unwrap()
    }
    fn profile() -> SeatProfile {
        SeatProfile {
            name: "budget fixture".into(),
            buckets: vec![Some(policy()); NUM_BUCKETS],
            vs_raise_bands: None,
            limp_defense: None,
            postflop: None,
            response: None,
        }
    }

    #[test]
    fn forced_count_respects_profiles_frozen_hero_and_point_lock_precedence() {
        let mut s = fixture();
        let empty_estimate = vram_estimate_mb(&s);
        assert_eq!(forced_policy_elements(&s).unwrap(), 0);
        assert_eq!(forced_storage_bytes(0).unwrap(), 4); // CUDA placeholder
        s.seat_frozen[0] = true;
        assert_eq!(forced_policy_elements(&s).unwrap(), 0); // sums, not forced buffer
        s.seat_profiles[0] = Some(profile());
        let expected: usize = s
            .nodes
            .iter()
            .filter(|n| n.kind == KIND_ACTION && n.actor == 0)
            .map(|n| n.actions.len() * NUM_CLASSES)
            .sum();
        assert!(expected > 0);
        assert_eq!(forced_policy_elements(&s).unwrap(), expected); // profile wins over frozen
        assert!(
            (vram_estimate_mb(&s) - empty_estimate - (expected * 4 - 4) as f64 / 1e6).abs() < 1e-9
        );
        s.hero = Some(0); // direct state suffices for read-only route/count inspection
        assert_eq!(forced_policy_elements(&s).unwrap(), 0); // hero exempt from own profile
        s.lock_point(&[], Some(policy())).unwrap();
        let root_elements = s.nodes[0].actions.len() * NUM_CLASSES;
        assert_eq!(forced_policy_elements(&s).unwrap(), root_elements); // point lock beats hero
        s.hero = None;
        assert_eq!(forced_policy_elements(&s).unwrap(), expected); // root isn't double counted
    }

    #[test]
    fn adaptive_nodes_are_not_charged_as_fixed_policies() {
        let mut s = fixture();
        let mut p = profile();
        p.response =
            Some(serde_json::from_value(serde_json::json!({"adaptive_from":0.25})).unwrap());
        s.seat_profiles[0] = Some(p);
        let expected: usize = s
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == KIND_ACTION && n.actor == 0)
            .filter(|(i, n)| {
                n.bucket < crate::preflop::BUCKET_VS_RAISE
                    || s.faced_to(*i) + 1e-9 < s.cfg.stack * 0.25
            })
            .map(|(_, n)| n.actions.len() * NUM_CLASSES)
            .sum();
        let all: usize = s
            .nodes
            .iter()
            .filter(|n| n.kind == KIND_ACTION && n.actor == 0)
            .map(|n| n.actions.len() * NUM_CLASSES)
            .sum();
        assert!(expected > 0 && expected < all);
        assert_eq!(forced_policy_elements(&s).unwrap(), expected);
    }

    #[test]
    fn forced_reservation_rejects_over_budget_legacy_and_overflow() {
        assert_eq!(reserve_forced_vram_mb(100.0, 250_000, 101).unwrap(), 101.0);
        assert!(reserve_forced_vram_mb(100.0, 250_001, 101).is_err());
        assert!(reserve_forced_vram_mb(100.0, 0, 100).is_err());
        assert!(forced_storage_bytes(usize::MAX).is_err());
        assert!(reserve_forced_vram_mb(f64::INFINITY, 1, u64::MAX).is_err());
    }

    #[test]
    fn forced_reservation_changes_batch_and_preserves_minimum_fit_fallback() {
        let slots = 1000;
        let particle = slots * (NUM_CLASSES + 1) * 4;
        let normalized = slots * NUM_CLASSES * 4;
        let available = normalized + 2 * particle;
        assert_eq!(
            multiway_batch_plan(available, slots)
                .unwrap()
                .unwrap()
                .batch,
            2
        );
        let forced = forced_storage_bytes(particle / 4).unwrap();
        let reduced = multiway_batch_plan(available - forced, slots)
            .unwrap()
            .unwrap();
        assert_eq!(reduced.batch, 1);
        assert_eq!(reduced.normalized_bytes, normalized);
        let direct = multiway_batch_plan(
            particle + normalized - forced_storage_bytes(1).unwrap(),
            slots,
        )
        .unwrap()
        .unwrap();
        assert_eq!(direct.batch, 1);
        assert_eq!(direct.normalized_bytes, 0);
        assert!(
            multiway_batch_plan(particle - forced_storage_bytes(1).unwrap(), slots)
                .unwrap()
                .is_none()
        );
    }
}

#[cfg(test)]
mod compatibility_batch_tests {
    use super::*;
    fn original_oracle(
        budget: u64,
        base: f64,
        fixed: usize,
        slots: usize,
        eq: usize,
        has_eq: bool,
    ) -> Option<(usize, bool)> {
        let per_particle = slots * (NUM_CLASSES + 1) * 4;
        let remaining = (budget as f64 * 1e6 - base * 1e6 - fixed as f64).max(0.0) as usize;
        let batch = (remaining / per_particle)
            .min(32)
            .min(crate::preflop::multiway::SAMPLES);
        if batch == 0 {
            return None;
        }
        let need = base + (fixed + per_particle * batch) as f64 / 1e6;
        Some((batch, has_eq && need + eq as f64 / 1e6 <= budget as f64))
    }
    #[test]
    fn compatibility_reference_matches_original_union_budget_arithmetic() {
        for slots in [1usize, 1000, 846156] {
            for budget in [1u64, 19_000, 21_000, 23_000] {
                for (base, fixed, eq, has_eq) in [
                    (0., 0, 0, false),
                    (64., 100_000, 2_000_000, true),
                    (5330., 171_096, 302_708_744, true),
                ] {
                    let got = reference_multiway_plan(budget, base, fixed, slots, eq, has_eq)
                        .unwrap()
                        .map(|p| (p.batch, p.use_eq_cache));
                    assert_eq!(got, original_oracle(budget, base, fixed, slots, eq, has_eq));
                }
            }
        }
    }
    #[test]
    fn compatibility_compaction_keeps_reference_batch_and_cache_at_19_21_23gb() {
        // Algebraically reduced fixed costs reproduce the observed modeled
        // six-seat planner totals; this is a pure planner test, not a GPU claim.
        for budget in [19_000, 21_000, 23_000] {
            let p = compatible_multiway_plan(
                budget,
                5330.,
                171_096,
                26_008_848,
                846156,
                432300,
                302_708_744,
                true,
            )
            .unwrap()
            .unwrap();
            let r = original_oracle(budget, 5330., 171_096, 846156, 302_708_744, true).unwrap();
            assert_eq!(
                (p.storage.batch, p.reference.as_ref().unwrap().use_eq_cache),
                r
            );
            assert!(p.storage.normalized_bytes > 0);
            let bytes = 26_008_848
                + p.storage.normalized_bytes
                + p.storage.cache_len * 4
                + if r.1 { 302_708_744 } else { 0 };
            assert!(5330. + bytes as f64 / 1e6 <= budget as f64);
            if budget == 23_000 {
                assert_eq!(p.storage.batch, 30);
            }
        }
    }
    #[test]
    fn compatibility_drops_normalization_to_keep_required_grouping() {
        // 2.5 MB available: original can fit 3 x 680,000-byte particles, but
        // adding a 676,000-byte normalized table would force a smaller batch.
        let p = compatible_multiway_plan(3, 0.5, 0, 0, 1000, 1000, 0, false)
            .unwrap()
            .unwrap();
        assert_eq!(p.storage.batch, 3);
        assert_eq!(p.storage.normalized_bytes, 0);
        // More room within the same original batch makes normalization safe
        // only if it actually fits; normalization is not a priority over B.
        let p = compatible_multiway_plan(4, 0.1, 0, 0, 1000, 500, 0, false)
            .unwrap()
            .unwrap();
        assert_eq!(p.storage.batch, 5);
        assert!(p.storage.normalized_bytes > 0);
    }
    #[test]
    fn compatibility_keeps_hu_cache_and_refuses_extra_metadata_regression() {
        let no_cache = compatible_multiway_plan(3, 0.5, 0, 0, 1000, 500, 500_000, true)
            .unwrap()
            .unwrap();
        assert!(!no_cache.reference.unwrap().use_eq_cache); // compaction's free room must not toggle it
        let cached = compatible_multiway_plan(3, 0.5, 0, 0, 1000, 1000, 400_000, true)
            .unwrap()
            .unwrap();
        assert!(cached.reference.unwrap().use_eq_cache);
        assert_eq!(cached.storage.batch, 3);
        assert_eq!(cached.storage.normalized_bytes, 0);
        let p = compatible_multiway_plan(3, 0.5, 0, 100_000, 1000, 1000, 400_000, true)
            .unwrap()
            .unwrap();
        assert!(p.minimal_metadata);
        assert_eq!(p.storage.batch, 3);
        assert!(p.reference.unwrap().use_eq_cache);
        // Extra direct-CDF metadata cannot fit at B: keep B with original layout.
        let p = compatible_multiway_plan(3, 0.5, 0, 500_000, 1000, 1000, 0, false)
            .unwrap()
            .unwrap();
        assert!(p.minimal_metadata);
        assert_eq!(p.storage.batch, 3);
        assert_eq!(p.storage.normalized_bytes, 0);
    }
    #[test]
    fn compatibility_capacity_extension_has_no_fabricated_reference() {
        // Old union needs 680k/particle and has only 600k; compact fits.
        let p = compatible_multiway_plan(1, 0.4, 0, 0, 1000, 500, 0, false)
            .unwrap()
            .unwrap();
        assert!(p.reference.is_none());
        assert_eq!(p.storage.batch, 1);
        assert_eq!(p.storage.normalized_bytes, 0);
        assert!(compatible_multiway_plan(1, 0.9, 0, 0, 1000, 500, 0, false)
            .unwrap()
            .is_none());
        assert!(reference_multiway_plan(23_000, 0., 0, usize::MAX, 0, false).is_err());
        assert!(compatible_multiway_plan(23_000, 0., 0, 0, 1000, usize::MAX, 0, false).is_err());
        assert!(reference_multiway_plan(1, f64::NAN, 0, 1, 0, false).is_err());
    }
}

#[cfg(test)]
mod deployed_reference_tests {
    use super::*;
    #[test]
    fn deployed_reference_retains_literal_choices_with_accurate_compact_budget() {
        // Fixed terms are folded into base for this measured-cost host fixture.
        // HU cost includes 13,564,508 metadata bytes, not just equity entries.
        let accurate = 5316.606588;
        let literal = 4902.313904;
        let fixed_extra = 25_837_752;
        let hu = 316_273_252;
        let u = 846156;
        let c = 432300;
        for (budget, old_b, old_hu, corrected_b, corrected_hu, expected_bytes) in [
            (19000, 24, false, 23, true, 12_689_815_140u64),
            (21000, 27, true, 27, false, 13_887_980_392),
            (23000, 31, false, 30, true, 14_747_563_140),
        ] {
            let old = reference_multiway_plan(budget, literal, 0, u, hu, true)
                .unwrap()
                .unwrap();
            let corrected = reference_multiway_plan(budget, accurate, 0, u, hu, true)
                .unwrap()
                .unwrap();
            assert_eq!((old.batch, old.use_eq_cache), (old_b, old_hu));
            assert_eq!(
                (corrected.batch, corrected.use_eq_cache),
                (corrected_b, corrected_hu)
            );
            let selected = deployed_compatible_multiway_plan(
                budget,
                accurate,
                literal,
                0,
                fixed_extra,
                u,
                c,
                hu,
                true,
                false,
            )
            .unwrap()
            .unwrap();
            assert_eq!(selected.reference_source, "deployed_prepass");
            assert_eq!(selected.literal_reference, Some(old));
            assert_eq!(selected.plan.reference, Some(old));
            assert_eq!(selected.plan.storage.batch, old_b);
            assert!(!selected.plan.minimal_metadata && selected.plan.storage.normalized_bytes > 0);
            let physical = accurate * 1e6
                + (fixed_extra
                    + selected.plan.storage.cache_len * 4
                    + selected.plan.storage.normalized_bytes
                    + if old_hu { hu } else { 0 }) as f64;
            assert_eq!(physical.round() as u64, expected_bytes);
            assert!(physical <= budget as f64 * 1e6);
        }
    }
    #[test]
    fn deployed_reference_only_changes_when_exact_target_cannot_fit() {
        // Literal B4 fits compact storage despite corrected union choosing B3.
        let p =
            deployed_compatible_multiway_plan(3, 0.5, 0., 0, 0, 1000, 500, 400_000, true, false)
                .unwrap()
                .unwrap();
        assert_eq!(p.reference_source, "deployed_prepass");
        assert_eq!(p.plan.storage.batch, 4);
        assert!(!p.plan.reference.unwrap().use_eq_cache);
        // No compaction: accurate B4 CDF itself exceeds budget even in minimal
        // metadata. Corrected B3/cache-on can fit via original-layout fallback.
        let p = deployed_compatible_multiway_plan(
            3, 0.5, 0., 0, 100_000, 1000, 1000, 400_000, true, false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(p.reference_source, "corrected_budget_fallback");
        assert_eq!(p.literal_reference.unwrap().batch, 4);
        assert_eq!(p.plan.storage.batch, 3);
        assert!(p.plan.minimal_metadata && p.plan.reference.unwrap().use_eq_cache);
        let physical = 0.5e6 + (p.plan.storage.cache_len * 4 + 400_000) as f64;
        assert!(physical <= 3e6);
        // Literal B5 wins over optional normalization at the required B.
        let p = deployed_compatible_multiway_plan(4, 0.5, 0., 0, 0, 1000, 1000, 0, false, false)
            .unwrap()
            .unwrap();
        assert_eq!(p.reference_source, "deployed_prepass");
        assert_eq!(p.plan.storage.batch, 5);
        assert_eq!(p.plan.storage.normalized_bytes, 0);
    }
    #[test]
    fn deployed_reference_keeps_no_forced_policy_four_byte_boundary() {
        // The pre-pass allocator omitted even the four-byte empty placeholder.
        // Compact storage can safely preserve B1 across that accounting edge.
        let corrected = reference_multiway_plan(1, 0.320004, 0, 1000, 0, false).unwrap();
        assert!(corrected.is_none());
        let p =
            deployed_compatible_multiway_plan(1, 0.320004, 0.32, 0, 0, 1000, 500, 0, false, false)
                .unwrap()
                .unwrap();
        assert_eq!(p.reference_source, "deployed_prepass");
        assert_eq!(p.plan.storage.batch, 1);
        let actual =
            0.320004e6 + (p.plan.storage.cache_len * 4 + p.plan.storage.normalized_bytes) as f64;
        assert!(actual <= 1e6);
    }
    #[test]
    fn deployed_reference_identifies_capacity_extension_and_total_no_fit() {
        let p = deployed_compatible_multiway_plan(3, 2.5, 0., 0, 0, 1000, 500, 0, false, false)
            .unwrap()
            .unwrap();
        assert_eq!(p.reference_source, "capacity_extension");
        assert!(p.plan.reference.is_none());
        assert_eq!(p.literal_reference.unwrap().batch, 4);
        assert_eq!(p.plan.storage.batch, 1);
        assert!(!p.plan.minimal_metadata && p.plan.storage.normalized_bytes == 0);
        assert!(2.5e6 + p.plan.storage.cache_len as f64 * 4. <= 3e6);
        assert!(
            deployed_compatible_multiway_plan(3, 2.9, 0., 0, 0, 1000, 500, 0, false, false)
                .unwrap()
                .is_none()
        );
        assert!(
            deployed_compatible_multiway_plan(3, 0.4, 0.5, 0, 0, 1000, 500, 0, false, false)
                .is_err()
        );
        assert!(deployed_compatible_multiway_plan(
            3,
            f64::NAN,
            0.,
            0,
            0,
            1000,
            500,
            0,
            false,
            false
        )
        .is_err());
    }
}

#[cfg(test)]
mod multiway_plan_tests {
    use super::*;

    #[test]
    fn multiway_normalization_budget_preserves_minimum_particle_fit() {
        let slots = 1000usize;
        let particle = slots * (NUM_CLASSES + 1) * 4;
        let normalized = slots * NUM_CLASSES * 4;
        assert_eq!(multiway_batch_plan(particle - 1, slots).unwrap(), None);
        for available in [particle, normalized + particle - 1] {
            let plan = multiway_batch_plan(available, slots).unwrap().unwrap();
            assert_eq!(plan.normalized_bytes, 0);
            assert_eq!(plan.batch, 1);
            assert!(plan.cache_len * 4 <= available);
        }
        let at_boundary = multiway_batch_plan(normalized + particle, slots)
            .unwrap()
            .unwrap();
        assert_eq!(at_boundary.normalized_bytes, normalized);
        assert_eq!(at_boundary.batch, 1);
        assert_eq!(
            at_boundary.cache_len * 4 + normalized,
            normalized + particle
        );
        // Even if direct division could fit two particles, prefer normalization
        // once at least one normalized particle fits; this is not a size tuner.
        let preferred = multiway_batch_plan(2 * particle, slots).unwrap().unwrap();
        assert_eq!(preferred.normalized_bytes, normalized);
        assert_eq!(preferred.batch, 1);
    }

    #[test]
    fn multiway_normalization_budget_caps_batches_and_checks_overflow() {
        let slots = 1000usize;
        let particle = slots * (NUM_CLASSES + 1) * 4;
        let normalized = slots * NUM_CLASSES * 4;
        for (available, expected_batch) in [
            (normalized + 32 * particle - 1, 31),
            (normalized + 32 * particle, 32),
            (normalized + 100 * particle, 32),
        ] {
            let plan = multiway_batch_plan(available, slots).unwrap().unwrap();
            assert_eq!(plan.normalized_bytes, normalized);
            assert_eq!(plan.batch, expected_batch);
            assert_eq!(plan.cache_len, slots * (NUM_CLASSES + 1) * expected_batch);
            assert!(plan.cache_len * 4 + plan.normalized_bytes <= available);
        }
        assert!(multiway_batch_plan(usize::MAX, 0).is_err());
        assert!(multiway_batch_plan(usize::MAX, usize::MAX).is_err());
    }

    #[test]
    fn compact_slot_map_is_bijective_and_preserves_minimum_fit() {
        let rows = [
            vec![0u32, 2, 3, 6, 7, 9],
            vec![1, 2, 5, 7],
            vec![0, 1, 3, 8, 9],
        ];
        let mut work = Vec::new();
        let mut spans = Vec::new();
        for row in &rows {
            spans.push((work.len() as u32, row.len() as u32));
            work.extend(row);
        }
        spans.push((work.len() as u32, 10));
        work.extend(0..10u32);
        let plan = EquityCachePlan {
            slots: (0..10).collect(),
            blocks: (0..10).collect(),
            work,
            spans,
        };
        let compact = MultiwayCompactPlan::build(&plan, 3).unwrap();
        assert!(compact.enabled);
        assert_eq!(
            compact.capacity, 6,
            "trailing union span is not a simultaneous traverser"
        );
        assert_eq!(compact.bytes, 3 * 10 * 4);
        for p in 0..3 {
            for global in 0..10 {
                let expected = rows[p]
                    .iter()
                    .position(|&x| x == global as u32)
                    .map(|x| x as u32)
                    .unwrap_or(u32::MAX);
                assert_eq!(compact.map[p * 10 + global], expected);
            }
        }
        let old_minimum = 10 * (NUM_CLASSES + 1) * 4;
        let new_minimum = compact.bytes + compact.capacity * (NUM_CLASSES + 1) * 4;
        assert!(new_minimum < old_minimum);
        assert!(
            multiway_batch_plan(old_minimum - compact.bytes, compact.capacity)
                .unwrap()
                .is_some()
        );
        let dense = EquityCachePlan {
            slots: (0..10).collect(),
            blocks: (0..10).collect(),
            work: (0..3).flat_map(|_| 0..10u32).collect(),
            spans: vec![(0, 10), (10, 10), (20, 10)],
        };
        let fallback = MultiwayCompactPlan::build(&dense, 3).unwrap();
        assert!(
            !fallback.enabled,
            "do not spend mapping memory when minimum fit worsens"
        );
        assert_eq!(fallback.capacity, 10);
        assert_eq!(fallback.bytes, 0);
        assert_eq!(fallback.map.len(), 1);
    }
}
