//! Large-game mode on a CUDA card: held to the normal plan's bits. The plan
//! tests that need no card are in `large_plan_tests.rs`.
use super::*;

/// These need a CUDA card: `cargo test --release --features gpu -p solver --lib on_the_card -- --test-threads=1`.
mod on_the_card {
    use super::super::super::large_plan_tests::{fixtures, game};
    use super::*;

    fn bits(g: &PreflopGpu) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        (
            g.stream
                .clone_dtoh(&g.d_regrets)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect(),
            g.stream
                .clone_dtoh(&g.d_strat)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect(),
            g.stream
                .clone_dtoh(&g.d_eval_roots)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect(),
        )
    }

    fn close(a: &(Vec<f64>, Vec<f64>), b: &(Vec<f64>, Vec<f64>), tolerance: f64) -> bool {
        a.0.iter()
            .chain(&a.1)
            .zip(b.0.iter().chain(&b.1))
            .all(|(x, y)| (x - y).abs() < tolerance)
    }

    fn used_bytes(ctx: &Arc<CudaContext>) -> u64 {
        ctx.synchronize().unwrap();
        ctx.bind_to_thread().unwrap();
        let mut bytes = 0u64;
        unsafe {
            let pool = cudarc::driver::result::device::get_mem_pool(ctx.cu_device()).unwrap();
            cudarc::driver::result::mem_pool::get_attribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&mut bytes as *mut u64).cast(),
            )
            .unwrap();
        }
        bytes
    }

    /// A normal engine and large-game engines at several cuts, all from one
    /// start and with the normal engine's batch and cache choice, stepped
    /// together. Every table must agree bit for bit after every step:
    /// eager launches first, then the captured graphs, an evaluation each
    /// round, and for learned flop values a refresh and re-upload midway.
    fn step_for_step(name: &str, mut s: PreflopSolver, prepare: impl Fn(&mut PreflopSolver)) {
        for _ in 0..12 {
            s.iterate();
        }
        prepare(&mut s);
        let learned = s.leaf_terminals().is_some();
        if learned {
            s.refresh_leaf_values().unwrap();
        }
        let mut normal = PreflopGpu::new(&s, 4000).expect("test requires CUDA");
        assert!(normal.large_game().is_none());
        let pinned = normal.layout();
        let cuts = [2usize, 4, 16, 96];
        let mut large: Vec<PreflopGpu> = cuts
            .iter()
            .map(|&parts| {
                PreflopGpu::new_large_pinned(&s, 4000, Some(parts), Some(pinned)).unwrap()
            })
            .collect();
        for (g, &parts) in large.iter().zip(&cuts) {
            let info = g.large_game().unwrap();
            assert_eq!(info.parts, parts, "{name}");
            if g.use_multiway != 0 && normal.mw_nterms > 0 {
                assert_eq!(g.layout(), pinned, "{name}");
            }
            assert_eq!(bits(g).0, bits(&normal).0, "{name}: uploaded tables");
        }
        let start = s.iteration;
        let mut clocks = vec![start; cuts.len()];
        let mut clock = start;
        for round in 0..6 {
            assert!(normal.try_iterate_counter(&mut clock, None).unwrap());
            let want = normal.gaps_and_evs().unwrap();
            let want_bits = bits(&normal);
            for (k, g) in large.iter_mut().enumerate() {
                assert!(g.try_iterate_counter(&mut clocks[k], None).unwrap());
                let got = g.gaps_and_evs().unwrap();
                let at = format!("{name}, {} parts, round {round}", cuts[k]);
                let got_bits = bits(g);
                assert!(got_bits.0 == want_bits.0, "{at}: regrets differ");
                assert!(got_bits.1 == want_bits.1, "{at}: strategy sums differ");
                assert!(got_bits.2 == want_bits.2, "{at}: evaluation roots differ");
                assert_eq!(
                    got.0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{at}: gaps"
                );
                assert_eq!(
                    got.1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{at}: values"
                );
                assert_eq!(clocks[k], clock);
            }
            if round >= 2 {
                assert!(
                    large
                        .iter()
                        .all(|g| g.eval_graph.is_some()
                            && g.learning_graphs.iter().any(|x| x.is_some())),
                    "{name}: graphs captured"
                );
            }
            if learned && round == 2 {
                // the host refreshes the corrections from the device's averages
                normal.sync_to_cpu(&mut s).unwrap();
                s.refresh_leaf_values().unwrap();
                normal.upload_leaf_corr(&s).unwrap();
                for g in large.iter_mut() {
                    g.upload_leaf_corr(&s).unwrap();
                }
            }
        }
        // an interrupted pass leaves the same state behind, and the download matches
        let stop = AtomicBool::new(true);
        for (k, g) in large.iter_mut().enumerate() {
            let before = bits(g);
            assert!(!g.try_iterate_counter(&mut clocks[k], Some(&stop)).unwrap());
            assert!(
                bits(g) == before && clocks[k] == clock,
                "{name}: stopped pass"
            );
        }
        normal.sync_to_cpu(&mut s).unwrap();
        let from_normal = s.arena_snapshot();
        large[1].sync_to_cpu(&mut s).unwrap();
        let from_large = s.arena_snapshot();
        assert!(
            from_normal
                .0
                .iter()
                .zip(&from_large.0)
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && from_normal
                    .1
                    .iter()
                    .zip(&from_large.1)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name}: download"
        );
        // and the device agrees with the CPU's own evaluation of that state
        let (cpu, gpu) = (s.gaps_and_evs(), large[1].gaps_and_evs().unwrap());
        assert!(close(&cpu, &gpu, 5e-3), "{name}: cpu {cpu:?} gpu {gpu:?}");
    }

    #[test]
    fn large_game_mode_matches_the_normal_plan_bit_for_bit() {
        for (name, s) in fixtures() {
            step_for_step(name, s, |_| {});
        }
    }

    #[test]
    fn large_game_mode_matches_with_a_frozen_seat_and_a_locked_spot() {
        let s = game(4, "static", &[2.5, 4.0], 3, true);
        step_for_step("4 seats, frozen and locked", s, |s| {
            let n = s.n;
            s.seat_frozen[n - 2] = true;
            let node = s.child(0, 1);
            let mut lock = vec![0.0; s.nodes[node].actions.len() * NUM_CLASSES];
            lock[..NUM_CLASSES].fill(1.0);
            s.point_locks.insert(node as u32, lock);
        });
    }

    #[test]
    fn large_game_mode_matches_without_the_heads_up_cache_and_with_short_batches() {
        // the choices a squeezed budget makes: pin them on both sides
        let mut s = game(4, "leafnet", &[2.5, 4.0], 3, true);
        for _ in 0..12 {
            s.iterate();
        }
        s.refresh_leaf_values().unwrap();
        let budget_for = |s: &PreflopSolver| -> u64 {
            // just under the heads-up cache, so the normal plan leaves it out
            let mut budget = minimum_need_mb(s).ceil() as u64 + 1;
            while PreflopGpu::new(s, budget).is_err() {
                budget += 1;
            }
            budget
        };
        let budget = budget_for(&s);
        let mut normal = PreflopGpu::new(&s, budget).expect("test requires CUDA");
        let pinned = normal.layout();
        println!(
            "squeezed normal plan: budget {budget} MB, batch {}, heads-up cache {}",
            pinned.0, pinned.1
        );
        let mut large = PreflopGpu::new_large_pinned(&s, 4000, Some(8), Some(pinned)).unwrap();
        assert_eq!(large.layout(), pinned);
        let (mut a, mut b) = (s.iteration, s.iteration);
        for round in 0..4 {
            normal.try_iterate_counter(&mut a, None).unwrap();
            large.try_iterate_counter(&mut b, None).unwrap();
            let (want, got) = (
                normal.gaps_and_evs().unwrap(),
                large.gaps_and_evs().unwrap(),
            );
            assert!(bits(&normal) == bits(&large), "round {round}");
            assert_eq!(format!("{want:?}"), format!("{got:?}"), "round {round}");
        }
    }

    #[test]
    fn a_game_too_big_for_the_normal_plan_solves_in_large_game_mode() {
        let mut s = game(6, "static", &[2.5, 4.0], 3, true);
        for _ in 0..4 {
            s.iterate();
        }
        let (normal_need, large_need) = (minimum_need_mb(&s), large_need_mb(&s));
        println!(
            "{} nodes: normal plan {normal_need:.0} MB, large-game mode {large_need:.0} MB",
            s.nodes.len()
        );
        assert!(
            large_need + 4.0 < normal_need,
            "the fixture must leave a gap between the two modes"
        );
        // plenty of room: the fast plans, never the large-game mode
        let (mut roomy, selection) =
            PreflopGpu::new_throughput(&s, 4000).expect("test requires CUDA");
        assert!(selection.mode != "large_game" && roomy.large_game().is_none());
        // room for the large-game mode only
        let budget = ((normal_need + large_need) / 2.0) as u64;
        assert!(PreflopGpu::new(&s, budget).is_err());
        let ctx = CudaContext::new(0).unwrap();
        let before = used_bytes(&ctx);
        let (mut g, selection) = PreflopGpu::new_throughput(&s, budget).unwrap();
        assert_eq!(selection.mode, "large_game");
        assert!(selection.fallback_reason.unwrap().contains("VRAM"));
        let info = g.large_game().unwrap();
        // what it allocated is what it planned, within the slack it reserves
        let used = (used_bytes(&ctx) - before) as f64 / 1e6;
        println!("large-game mode in {budget} MB: {info:?}, {used:.1} MB allocated");
        assert!(
            used <= info.need_mb && info.need_mb <= budget as f64,
            "allocated {used} MB, planned {} MB",
            info.need_mb
        );
        assert!(
            used >= info.need_mb - 64.0 - 8.0,
            "allocated {used} MB, planned {} MB",
            info.need_mb
        );
        // same solve as the roomy engine, to the rounding of their batch choices
        let (mut a, mut b) = (s.iteration, s.iteration);
        for round in 0..5 {
            roomy.try_iterate_counter(&mut a, None).unwrap();
            g.try_iterate_counter(&mut b, None).unwrap();
            let (want, got) = (roomy.gaps_and_evs().unwrap(), g.gaps_and_evs().unwrap());
            assert!(
                close(&want, &got, 2e-4),
                "round {round}: {want:?} vs {got:?}"
            );
        }
        g.sync_to_cpu(&mut s).unwrap();
        let (cpu, gpu) = (s.gaps_and_evs(), g.gaps_and_evs().unwrap());
        assert!(close(&cpu, &gpu, 5e-3), "cpu {cpu:?} gpu {gpu:?}");
        // a budget below even the large-game mode still declines, naming both
        let error = PreflopGpu::new_throughput(&s, (large_need - 3.0).max(1.0) as u64)
            .err()
            .unwrap();
        assert!(error.contains("large-game mode"), "{error}");
    }
}
