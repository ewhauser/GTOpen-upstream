//! The CUDA engine's own tests (gpu/mod.rs), run against the Metal port:
//! the same layouts, budgets and bit-for-bit comparisons. Tests of CUDA-only
//! internals (legacy dispatch copies, the zero-check thread setup) are left
//! out.

use super::*;
use crate::store::Store;
use crate::{parse_sizes, LockMode, PathStep, Spot, SpotConfig, StreetSizing, TreeConfig};
use std::sync::Arc;

fn device_bits(gpu: &GpuSolver, data: &DBuf) -> Vec<u32> {
    gpu.synchronize().unwrap();
    // SAFETY: shared buffer, no GPU work in flight.
    unsafe { dev::view::<f32>(data, data.bytes as usize / 4) }
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

fn assert_device_bits(a: &[u32], b: &[u32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length");
    if let Some(i) = a.iter().zip(b).position(|(a, b)| a != b) {
        panic!(
            "{label}: first mismatch at {i}: {:08x} != {:08x}",
            a[i], b[i]
        );
    }
}

fn arenas(s: &Solver) -> Vec<Vec<f32>> {
    s.regrets
        .iter()
        .chain(&s.strat)
        .map(|arena| match arena {
            Store::F32(data) => data.as_slice().to_vec(),
            _ => unreachable!(),
        })
        .collect()
}

fn assert_shared_evaluation(gpu: &mut GpuSolver, s: &mut Solver) {
    gpu.sync_to_cpu(s).unwrap();
    let before = arenas(s);
    let iteration = s.iteration;
    let denom = s.pair_weight_sum();
    let mut br = [0.0; 2];
    let mut avg = [0.0; 2];
    for p in 0..2 {
        let dot = |v: Vec<f32>| -> f64 {
            s.spot.weights[p]
                .iter()
                .zip(v)
                .map(|(&w, v)| w as f64 * v as f64)
                .sum::<f64>()
                / denom
        };
        // Independent full traversals, with no reach or terminal reuse.
        gpu.eval_down().unwrap();
        br[p] = dot(gpu.eval_root_cfv(p, 0, true).unwrap());
        gpu.eval_down().unwrap();
        avg[p] = dot(gpu.eval_root_cfv(p, 1, true).unwrap());
    }
    let expected = if s.spot.tree.config.general_sum() {
        ((br[0] - avg[0]) + (br[1] - avg[1])) / 2.0
    } else {
        (br[0] + br[1]) / 2.0
    };
    for _ in 0..2 {
        let actual = gpu.exploitability(s).unwrap();
        // Fixed-order fold reductions make independent evaluations
        // reproducible, including when terminal values are reused.
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{actual} vs {expected}"
        );
    }
    gpu.sync_to_cpu(s).unwrap();
    assert_eq!(iteration, s.iteration);
    assert_eq!(
        before,
        arenas(s),
        "evaluation must not change learning state"
    );
}

#[test]
fn shared_evaluation_matches_independent_sweeps() {
    for (board, iso) in [("KsQs2d", true), ("Qs7h2dKh", false), ("AsKsQsJsTs", true)] {
        for rake in [0.0, 0.05] {
            let sizing = || StreetSizing {
                bet: parse_sizes("50").unwrap(),
                raise: vec![],
                donk: vec![],
            };
            let mut s = Solver::new(Arc::new(
                Spot::new(SpotConfig {
                    board: board.into(),
                    range_oop: "AA,KK,QQ,JJ,TT,99,AKs,AQs,JTs,87s,AKo".into(),
                    range_ip: "AA,QQ,TT,77,55,AQs,KQs,QJs,98s,AQo".into(),
                    tree: TreeConfig {
                        starting_pot: 10.0,
                        effective_stack: 20.0,
                        rake_pct: rake,
                        rake_cap: 1.0,
                        oop: [sizing(), sizing(), sizing()],
                        ip: [sizing(), sizing(), sizing()],
                        ..Default::default()
                    },
                })
                .unwrap(),
            ));
            s.use_isomorphism = iso;
            let plan = GpuPlan::build(&s.spot, s.use_isomorphism);
            let budget = plan.staging_bytes()
                + (plan.arena_elements[0] + plan.arena_elements[1]) as u64 * 8
                + 512 * 1024 * 1024;
            assert!(GpuSolver::new_with_budget(&s, budget - 1).is_err());
            if plan.cfv_blocks < plan.num_nodes {
                assert!(
                    budget < s.spot.vram_estimate_bytes(),
                    "compact plan should admit trees the conservative estimate rejected"
                );
            }
            let mut gpu = GpuSolver::new_with_budget(&s, budget).expect("test requires Metal");
            for _ in 0..40 {
                gpu.iterate().unwrap();
            }
            let mut repeat = GpuSolver::new(&s).unwrap();
            for _ in 0..40 {
                repeat.iterate().unwrap();
            }
            repeat.sync_to_cpu(&mut s).unwrap();
            let repeated_arenas = arenas(&s);
            drop(repeat);
            assert_shared_evaluation(&mut gpu, &mut s);
            assert_eq!(arenas(&s), repeated_arenas, "learning must be reproducible");
            s.lock_node(
                &[PathStep::Action { index: 0 }],
                LockMode::Freeze,
                "test lock".into(),
            )
            .unwrap();
            gpu.update_locks(&s).unwrap();
            for _ in 0..20 {
                gpu.iterate().unwrap();
            }
            assert_shared_evaluation(&mut gpu, &mut s);
        }
    }
}

#[test]
fn tight_f32_budget_preserves_warm_and_queried_inactive_state() {
    for warm in [false, true] {
        let sizing = || StreetSizing {
            bet: parse_sizes("50").unwrap(),
            raise: vec![],
            donk: vec![],
        };
        let mut s = Solver::new(Arc::new(
            Spot::new(SpotConfig {
                board: "KsQs2dJd".into(),
                range_oop: "AA,KK,QQ,JJ,AKs,AQs,AKo".into(),
                range_ip: "AA,QQ,TT,77,AQs,KQs,AQo".into(),
                tree: TreeConfig {
                    starting_pot: 10.0,
                    effective_stack: 20.0,
                    oop: [sizing(), sizing(), sizing()],
                    ip: [sizing(), sizing(), sizing()],
                    ..Default::default()
                },
            })
            .unwrap(),
        ));
        s.use_isomorphism = false;
        if warm {
            for _ in 0..4 {
                s.iterate();
            }
        }
        s.use_isomorphism = true;
        let plan = GpuPlan::build(&s.spot, true);
        for (i, node) in s.spot.tree.nodes.iter().enumerate() {
            if node.kind == crate::tree::KIND_ACTION && plan.node_data_off[i] == u64::MAX {
                if let Store::F32(b) = &s.regrets[node.player as usize] {
                    unsafe {
                        b.write_at(node.data_offset as usize, -0.0);
                    }
                }
            }
        }
        let budget = plan.staging_bytes()
            + (plan.arena_elements[0] + plan.arena_elements[1]) as u64 * 8
            + 512 * 1024 * 1024;
        let mut compact = GpuSolver::new_with_budget(&s, budget).unwrap();
        let mut full = GpuSolver::new(&s).unwrap();
        assert!(compact.d_regrets[0].bytes < full.d_regrets[0].bytes);
        for _ in 0..20 {
            compact.iterate().unwrap();
            full.iterate().unwrap();
        }
        full.sync_to_cpu(&mut s).unwrap();
        let expected = arenas(&s);
        s.ensure_symmetric();
        compact.sync_to_cpu(&mut s).unwrap();
        assert_eq!(arenas(&s), expected);
        assert_eq!(
            compact.exploitability(&s).unwrap().to_bits(),
            full.exploitability(&s).unwrap().to_bits()
        );
    }
}

fn scratch_solver(board: &str, rake: f64) -> Solver {
    let sizing = || StreetSizing {
        bet: parse_sizes("50").unwrap(),
        raise: parse_sizes("2.5x").unwrap(),
        donk: vec![],
    };
    Solver::new(Arc::new(
        Spot::new(SpotConfig {
            board: board.into(),
            range_oop: "AA,KK,QQ,JJ,TT,99,AKs,AQs,JTs,87s,AKo".into(),
            range_ip: "AA,QQ,TT,77,55,AQs,KQs,QJs,98s,AQo".into(),
            tree: TreeConfig {
                starting_pot: 10.0,
                effective_stack: 40.0,
                rake_pct: rake,
                rake_cap: 1.0,
                oop: [sizing(), sizing(), sizing()],
                ip: [sizing(), sizing(), sizing()],
                ..Default::default()
            },
        })
        .unwrap(),
    ))
}

fn assert_same_exploitability(
    a: &mut GpuSolver,
    b: &mut GpuSolver,
    s: &Solver,
    iterations: u32,
    label: &str,
) {
    for i in 1..=iterations {
        a.iterate().unwrap();
        b.iterate().unwrap();
        if i % 10 == 0 {
            assert_eq!(
                a.exploitability(s).unwrap().to_bits(),
                b.exploitability(s).unwrap().to_bits(),
                "{label}: exploitability at iteration {i}"
            );
        }
    }
}

fn resident(budget: Option<u64>) -> HuGpuOptions {
    HuGpuOptions {
        budget_bytes: budget,
        terminal_scratch: None,
        full_arenas: Some(false),
        max_cards_per_group: Some(0),
    }
}

/// Uniform target frequencies for the action node at `path` (root or one
/// action below it).
fn uniform_at(s: &Solver, path: &[PathStep]) -> Vec<f32> {
    let tree = &s.spot.tree;
    let mut idx = 0usize;
    if let Some(PathStep::Action { index }) = path.first() {
        idx = tree.children[tree.nodes[0].children_start as usize + *index as usize] as usize;
    }
    let na = tree.nodes[idx].num_children as usize;
    vec![1.0 / na as f32; na]
}

/// `with_options`' resident budget counts the actual lock and fit
/// payloads, not only the one-entry placeholders of the plan's table
/// bytes: the allocated size is the boundary, one byte less is refused
/// before any allocation.
#[test]
fn resident_budget_counts_lock_and_fit_payloads() {
    let after_check = [PathStep::Action { index: 0 }];
    let plain = scratch_solver("KsQs2d", 0.0);
    let base = GpuSolver::with_options(&plain, &resident(None))
        .expect("test requires Metal")
        .device_bytes()
        .total();
    let mut locked = scratch_solver("KsQs2d", 0.0);
    locked
        .lock_node(&[], LockMode::Freeze, "root".into())
        .unwrap();
    locked
        .lock_node(&after_check, LockMode::Freeze, "after check".into())
        .unwrap();
    let mut fitted = scratch_solver("KsQs2d", 0.0);
    let (t0, t1) = (uniform_at(&fitted, &[]), uniform_at(&fitted, &after_check));
    fitted.add_fit(&[], &t0, "root".into()).unwrap();
    fitted
        .add_fit(&after_check, &t1, "after check".into())
        .unwrap();
    fitted.prepare_fits();
    for (label, s, payload) in [
        ("locks", &locked, lock_payload_bytes(&locked) - 4),
        (
            "fits",
            &fitted,
            fit_payload_bytes(&fitted) - (FIT_STRIDE as u64 + 2) * 4,
        ),
    ] {
        assert!(payload > 0, "{label}");
        let need = GpuSolver::with_options(s, &resident(None))
            .unwrap()
            .device_bytes()
            .total();
        assert_eq!(
            need,
            base + payload,
            "{label}: device bytes = plain + payload beyond the placeholders"
        );
        let exact = GpuSolver::with_options(s, &resident(Some(need))).expect(label);
        assert_eq!(exact.device_bytes().total(), need, "{label}");
        let err = GpuSolver::with_options(s, &resident(Some(need - 1)))
            .err()
            .expect(label);
        assert!(err.contains("spot needs"), "{label}: {err}");
    }
}

/// The budget stays in force after construction: `update_locks` and
/// `update_fits` refuse buffers that would not fit (counted on top of the
/// current ones) before allocating, and the solver keeps working as it
/// was. The legacy constructors keep the upstream rule (construction only).
#[test]
fn budget_enforced_on_lock_and_fit_updates() {
    let mut s = scratch_solver("KsQs2d", 0.0);
    let base = GpuSolver::with_options(&s, &resident(None))
        .expect("test requires Metal")
        .device_bytes()
        .total();
    let offsets = s.spot.tree.nodes.len() as u64 * 16;
    // room for re-uploading the (empty) lock tables, nothing more
    let mut g = GpuSolver::with_options(&s, &resident(Some(base + offsets + 4))).unwrap();
    g.update_locks(&s).unwrap();
    g.iterate().unwrap();
    s.lock_node(&[], LockMode::Freeze, "root".into()).unwrap();
    let before = g.device_bytes();
    let err = g.update_locks(&s).unwrap_err();
    assert!(
        err.contains("with the new locks") && err.contains("unchanged"),
        "{err}"
    );
    assert_eq!(g.device_bytes(), before);
    g.iterate().unwrap();
    let mut legacy = GpuSolver::new_with_budget(&scratch_solver("KsQs2d", 0.0), u64::MAX).unwrap();
    legacy.update_locks(&s).unwrap();

    // fits: room for one fit's buffers on top of the current ones
    let mut f = scratch_solver("KsQs2d", 0.0);
    let one_fit = (FIT_STRIDE as u64 + 2) * 4;
    let mut g = GpuSolver::with_options(&f, &resident(Some(base + one_fit))).unwrap();
    let after_check = [PathStep::Action { index: 0 }];
    let (t0, t1) = (uniform_at(&f, &[]), uniform_at(&f, &after_check));
    f.add_fit(&[], &t0, "root".into()).unwrap();
    f.add_fit(&after_check, &t1, "after check".into()).unwrap();
    let fresh = f.prepare_fits();
    let before = g.device_bytes();
    let err = g.update_fits(&f, &fresh).unwrap_err();
    assert!(
        err.contains("with the new fits") && err.contains("unchanged"),
        "{err}"
    );
    assert_eq!(g.device_bytes(), before);
    g.iterate().unwrap();
}

/// A read profile with the trust dial off: `trust_readout` needs the read
/// villain's reach buffer for the duration of the readout. With one byte
/// too little budget it is refused before allocation (the solver is
/// unchanged and keeps iterating); with room for exactly that buffer the
/// readout succeeds and drops it again. The legacy constructor keeps the
/// upstream behaviour (no retained budget).
#[test]
fn readout_reach_buffer_respects_the_budget() {
    let folder = crate::query::PostflopStats {
        contextual_betting: None,
        cbet: [60.0, 55.0, 50.0],
        fold_to_bet: [70.0, 70.0, 75.0],
        raise_bet: 0.0,
        donk: 30.0,
        lead: None,
        stab: None,
        bet_size: "min".into(),
        bet_pct: None,
    };
    let mut s = scratch_solver("KsQs2d", 0.0);
    for _ in 0..20 {
        s.iterate();
    }
    s.lock_profile(1, &folder, None).unwrap();
    let v = s.readout_trust().unwrap().villain;
    assert!(s.rnr_active().is_none(), "the dial is off");
    let probe = GpuSolver::with_options(&s, &resident(None)).expect("test requires Metal");
    assert!(probe.d_reach_read.is_none());
    let (base, reach) = (probe.device_bytes().total(), probe.d_reach[v].bytes);
    drop(probe);

    let mut tight = GpuSolver::with_options(&s, &resident(Some(base + reach - 1))).unwrap();
    tight.iterate().unwrap();
    let before = tight.device_bytes();
    let err = tight.trust_readout(&s).unwrap_err();
    assert!(
        err.contains("reach buffer") && err.contains("unchanged"),
        "{err}"
    );
    assert_eq!(tight.device_bytes(), before);
    assert!(tight.d_reach_read.is_none());
    tight.iterate().unwrap();

    let mut fits = GpuSolver::with_options(&s, &resident(Some(base + reach))).unwrap();
    fits.iterate().unwrap();
    let readout = fits.trust_readout(&s).unwrap();
    assert_eq!(readout.trust, 1.0);
    assert!(
        fits.d_reach_read.is_none(),
        "dropped again with the dial off"
    );
    fits.iterate().unwrap();

    let mut legacy = GpuSolver::new_with_budget(&s, u64::MAX).unwrap();
    legacy.iterate().unwrap();
    legacy.trust_readout(&s).unwrap();
}

#[test]
fn gpu_terminal_scratch_matches_resident() {
    let opts = |ts: bool, full: bool| HuGpuOptions {
        budget_bytes: None,
        terminal_scratch: Some(ts),
        full_arenas: Some(full),
        max_cards_per_group: None,
    };
    for (board, iso) in [("KsQs2dJd", true), ("KsQs2d", true), ("Qs7h2d", false)] {
        for full in [false, true] {
            let mut s = scratch_solver(board, 0.0);
            s.use_isomorphism = iso;
            let mut resident =
                GpuSolver::with_options(&s, &opts(false, full)).expect("test requires Metal");
            let mut scratch = GpuSolver::with_options(&s, &opts(true, full)).unwrap();
            assert!(!resident.terminal_scratch() && scratch.terminal_scratch());
            let (rb, sb) = (resident.device_bytes(), scratch.device_bytes());
            assert!(
                sb.cfv < rb.cfv,
                "{board}: scratch cfv {} vs resident {}",
                sb.cfv,
                rb.cfv
            );
            assert_eq!(
                (sb.arenas, sb.reach, sb.tables),
                (rb.arenas, rb.reach, rb.tables)
            );
            let label = format!("{board} iso={iso} full={full}");
            assert_same_exploitability(&mut resident, &mut scratch, &s, 30, &label);
            for p in 0..2 {
                assert_device_bits(
                    &device_bits(&resident, &resident.d_regrets[p]),
                    &device_bits(&scratch, &scratch.d_regrets[p]),
                    &format!("{label} regrets {p}"),
                );
                assert_device_bits(
                    &device_bits(&resident, &resident.d_strat[p]),
                    &device_bits(&scratch, &scratch.d_strat[p]),
                    &format!("{label} strat {p}"),
                );
            }
        }
    }
    // Rake: the default keeps terminals resident; forcing the scratch makes
    // mode 1 recompute the terminals it would reuse, bit for bit.
    let s = scratch_solver("KsQs2d", 0.05);
    assert!(!GpuSolver::with_options(&s, &HuGpuOptions::default())
        .unwrap()
        .terminal_scratch());
    let mut resident = GpuSolver::with_options(&s, &opts(false, true)).unwrap();
    let mut scratch = GpuSolver::with_options(&s, &opts(true, true)).unwrap();
    assert_same_exploitability(&mut resident, &mut scratch, &s, 20, "rake");
    // Rake-free default turns it on; the legacy constructors keep the upstream layout.
    let s = scratch_solver("KsQs2d", 0.0);
    assert!(GpuSolver::with_options(&s, &HuGpuOptions::default())
        .unwrap()
        .terminal_scratch());
    assert!(!GpuSolver::new(&s).unwrap().terminal_scratch());
    assert!(!GpuSolver::new_with_budget(&s, u64::MAX)
        .unwrap()
        .terminal_scratch());
}

#[test]
fn estimate_hu_bytes_matches_allocation() {
    for (board, rake) in [("KsQs2dJd", 0.0), ("KsQs2d", 0.0), ("KsQs2d", 0.05)] {
        let s = scratch_solver(board, rake);
        for full_arenas in [None, Some(false), Some(true)] {
            for terminal_scratch in [None, Some(false), Some(true)] {
                let o = HuGpuOptions {
                    budget_bytes: None,
                    terminal_scratch,
                    full_arenas,
                    max_cards_per_group: None,
                };
                let gpu = GpuSolver::with_options(&s, &o).expect("test requires Metal");
                let est = estimate_hu_bytes(&s.spot, s.use_isomorphism, &o);
                assert_eq!(est, gpu.device_bytes(), "{board} rake {rake} {o:?}");
                assert!(gpu
                    .describe()
                    .contains(if gpu.full_arenas { "full" } else { "compact" }));
            }
        }
        // a budget below the estimate is refused before any allocation
        let o = HuGpuOptions::default();
        let need = estimate_hu_bytes(
            &s.spot,
            s.use_isomorphism,
            &HuGpuOptions {
                full_arenas: Some(false),
                ..o.clone()
            },
        )
        .total();
        let tight = HuGpuOptions {
            budget_bytes: Some(need - 1),
            full_arenas: Some(false),
            max_cards_per_group: Some(0),
            ..o
        };
        assert!(GpuSolver::with_options(&s, &tight).is_err());
    }
}

fn grouped(k: Option<usize>) -> HuGpuOptions {
    HuGpuOptions {
        budget_bytes: None,
        terminal_scratch: Some(true),
        full_arenas: Some(false),
        max_cards_per_group: k,
    }
}

/// A 3-bet-pot-like flop: narrower ranges, SPR 4.5, two flop sizes.
fn threebet_solver() -> Solver {
    let street = |bet: &str| StreetSizing {
        bet: parse_sizes(bet).unwrap(),
        raise: parse_sizes("2.5x").unwrap(),
        donk: vec![],
    };
    Solver::new(Arc::new(
        Spot::new(SpotConfig {
            board: "Td9d6h".into(),
            range_oop: "QQ+,JJ,TT,99,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,AKo,AQo".into(),
            range_ip: "QQ+,JJ,TT,99,88,AKs,AQs,ATs,KJs,QJs,JTs,T9s,87s,AKo".into(),
            tree: TreeConfig {
                starting_pot: 20.0,
                effective_stack: 90.0,
                oop: [street("33,75"), street("75"), street("75")],
                ip: [street("33,75"), street("75"), street("75")],
                ..Default::default()
            },
        })
        .unwrap(),
    ))
}

fn assert_same_arenas(a: &GpuSolver, b: &GpuSolver, label: &str) {
    for p in 0..2 {
        assert_device_bits(
            &device_bits(a, &a.d_regrets[p]),
            &device_bits(b, &b.d_regrets[p]),
            &format!("{label} regrets {p}"),
        );
        assert_device_bits(
            &device_bits(a, &a.d_strat[p]),
            &device_bits(b, &b.d_strat[p]),
            &format!("{label} strat {p}"),
        );
    }
}

/// Turn-grouped sweeps do exactly the resident arithmetic: regrets and
/// strategy sums bit for bit after the first iteration and after 50
/// (eager, then captured graphs, then a profiled iteration), and the
/// device exploitability bit for bit at every 10th iteration. Resident
/// reference: compact arenas, terminal cfvs in the scratch (grouping
/// always keeps terminals there).
#[test]
fn gpu_groups_match_resident_hu() {
    let mut cases: Vec<(String, Solver)> = Vec::new();
    for (board, iso, rake) in [
        ("KsQs2dJd", true, 0.0),
        ("KsQs2d", true, 0.0),
        ("Qs7h2d", false, 0.0),
        ("KsQs2d", true, 0.05),
    ] {
        let mut s = scratch_solver(board, rake);
        s.use_isomorphism = iso;
        cases.push((format!("{board} iso={iso} rake={rake}"), s));
    }
    cases.push(("3bp Td9d6h".into(), threebet_solver()));
    for (case, s) in &cases {
        for k in [1, 3, 52] {
            let mut resident =
                GpuSolver::with_options(s, &grouped(Some(0))).expect("test requires Metal");
            assert!(resident.groups().is_empty());
            let mut g = GpuSolver::with_options(s, &grouped(Some(k))).unwrap();
            let n = g.groups().len();
            let label = format!("{case} k={k} ({n} groups)");
            assert!(n >= 1 && g.max_group_cards() <= k, "{label}");
            assert_eq!(k == 52, n == 1, "{label}");
            assert!(g.describe().contains("turn group"), "{label}");
            let (gb, rb) = (g.device_bytes(), resident.device_bytes());
            assert_eq!((gb.arenas, gb.tables), (rb.arenas, rb.tables), "{label}");
            if k == 1 {
                assert!(
                    gb.reach < rb.reach,
                    "{label}: one card's reach {} vs resident {}",
                    gb.reach,
                    rb.reach
                );
            }
            resident.iterate().unwrap();
            g.iterate().unwrap();
            assert_same_arenas(&resident, &g, &format!("{label} iteration 1"));
            for i in 2..=50u32 {
                resident.iterate().unwrap();
                g.iterate().unwrap();
                if i % 10 == 0 {
                    // evaluation in the middle of a solve (the next sweep refreshes the reaches)
                    assert_eq!(
                        g.exploitability(s).unwrap().to_bits(),
                        resident.exploitability(s).unwrap().to_bits(),
                        "{label}: exploitability at {i}"
                    );
                }
            }
            assert_same_arenas(&resident, &g, &format!("{label} iteration 50"));
            // a repeated evaluation (captured graph), then a profiled iteration
            assert_eq!(
                g.exploitability(s).unwrap().to_bits(),
                resident.exploitability(s).unwrap().to_bits(),
                "{label}"
            );
            let pg = g.iterate_profiled().unwrap();
            let pr = resident.iterate_profiled().unwrap();
            assert_eq!(pg.launches[0], 2);
            assert!(pg.launches[1] >= pr.launches[1]);
            g.iterate().unwrap();
            resident.iterate().unwrap();
            assert_same_arenas(&resident, &g, &format!("{label} after profiling"));
            assert_eq!(
                g.exploitability(s).unwrap().to_bits(),
                resident.exploitability(s).unwrap().to_bits(),
                "{label} at 52"
            );
        }
    }
}

/// Bit-pattern digest (FNV-1a over the words) and nonzero count of a
/// device buffer, read in chunks.
fn device_digest(gpu: &GpuSolver, d: &DBuf) -> (u64, usize) {
    let (mut h, mut nonzero) = (0xcbf2_9ce4_8422_2325u64, 0usize);
    gpu.synchronize().unwrap();
    // SAFETY: shared buffer, no GPU work in flight.
    for x in unsafe { dev::view::<f32>(d, d.bytes as usize / 4) } {
        let b = x.to_bits();
        nonzero += (b != 0) as usize;
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h, nonzero)
}

fn arena_digests(gpu: &GpuSolver) -> Vec<(u64, usize)> {
    (0..2)
        .flat_map(|p| {
            [
                device_digest(gpu, &gpu.d_regrets[p]),
                device_digest(gpu, &gpu.d_strat[p]),
            ]
        })
        .collect()
}

/// The same on GTOpen's bench_spot (100bb SRP Ks7h2d, 1.35M nodes, 5.4 GB
/// resident): too big for two solvers on an 8 GB card, so one at a time
/// with digests of the device arenas (host store i16: only the device
/// arithmetic is compared, and it is f32 in every layout).
#[test]
fn gpu_groups_match_resident_bench_spot() {
    let cfg: SpotConfig = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench_spot.json"
    )))
    .unwrap();
    let s = Solver::with_storage(
        Arc::new(Spot::new(cfg).unwrap()),
        crate::store::Storage::Compressed,
    );
    let run = |k: usize| {
        let mut g = GpuSolver::with_options(&s, &grouped(Some(k))).expect("test requires Metal");
        let groups = g.groups().len();
        g.iterate().unwrap();
        let first = arena_digests(&g);
        for _ in 1..50 {
            g.iterate().unwrap();
        }
        let e = g.exploitability(&s).unwrap();
        (
            groups,
            first,
            arena_digests(&g),
            e.to_bits(),
            g.device_bytes(),
        )
    };
    let (_, first, last, expl, bytes) = run(0);
    assert!(first.iter().chain(&last).all(|&(_, nz)| nz > 0));
    for k in [1, 3, 52] {
        let (groups, f, l, e, b) = run(k);
        println!("bench_spot k={k}: {groups} groups, reach {:.2} GB + cfv {:.2} GB vs resident {:.2} + {:.2}",
            b.reach as f64 / 1e9, b.cfv as f64 / 1e9, bytes.reach as f64 / 1e9, bytes.cfv as f64 / 1e9);
        assert_eq!(f, first, "bench_spot k={k}: first iteration");
        assert_eq!(l, last, "bench_spot k={k}: 50 iterations");
        assert_eq!(e, expl, "bench_spot k={k}: exploitability");
    }
}

/// `new_auto`, the app's constructor: the normal layout whenever it fits
/// (the very solver `new_with_budget` builds), a low-memory layout with
/// the same arithmetic only when it does not, the normal layout's error
/// when a lock rules the low-memory layouts out, and the smallest
/// layout's need when nothing fits. Host storage is compressed, as in the
/// app: the normal layout then has one form (compact arenas).
#[test]
fn new_auto_is_normal_when_it_fits_and_groups_only_when_it_must() {
    let compressed =
        |s: Solver| Solver::with_storage(s.spot.clone(), crate::store::Storage::Compressed);
    let s = compressed(scratch_solver("KsQs2d", 0.0));
    // what the normal layout's budget rule asks for: staging + arenas + 512 MiB
    let normal_need = {
        let b = GpuSolver::new(&s)
            .expect("test requires Metal")
            .device_bytes();
        b.arenas + b.reach + b.cfv + b.headroom
    };
    let mut normal = GpuSolver::new_with_budget(&s, normal_need).unwrap();
    let mut auto = GpuSolver::new_auto(&s, normal_need).unwrap();
    assert!(auto.groups().is_empty() && !auto.terminal_scratch());
    assert_eq!(auto.device_bytes(), normal.device_bytes());
    assert_same_exploitability(&mut normal, &mut auto, &s, 30, "auto, fits");
    assert_same_arenas(&normal, &auto, "auto, fits");
    drop((normal, auto));

    // one byte short: the normal layout is refused, a low-memory one is used
    let refused = GpuSolver::new_with_budget(&s, normal_need - 1)
        .err()
        .expect("one byte short of the normal layout");
    let est = |k: usize| {
        estimate_hu_layout(
            &s.spot,
            s.use_isomorphism,
            &low_memory_options(None, Some(k)),
        )
        .bytes
        .total()
    };
    let mut reference = GpuSolver::with_options(&s, &resident(None)).unwrap();
    // room for groups of three cards, not for the whole tree at once
    let three = est(3);
    assert!(
        GpuSolver::new_with_budget(&s, three).is_err(),
        "the normal layout must not fit where groups of three just do"
    );
    let mut lean = GpuSolver::new_auto(&s, three).unwrap();
    assert!(!lean.groups().is_empty(), "grouped when only groups fit");
    assert!(lean.max_group_cards() >= 3, "no more groups than needed");
    assert!(lean.device_bytes().total() <= three);
    assert_same_exploitability(&mut reference, &mut lean, &s, 30, "auto, groups");
    assert_same_arenas(&reference, &lean, "auto, groups");
    drop((reference, lean));

    // at the floor it solves, one card at a time; a byte under it nothing
    // fits, and the error names the floor, not the normal layout's need
    let floor = estimate_low_memory_bytes(&s.spot, s.use_isomorphism);
    assert_eq!(floor, est(1));
    let last = GpuSolver::new_auto(&s, floor).unwrap();
    assert!(!last.groups().is_empty() && last.device_bytes().total() <= floor);
    drop(last);
    let none = GpuSolver::new_auto(&s, floor - 1).err().unwrap();
    assert_eq!(
        none,
        format!("{} even a part at a time", nofit_msg(floor, floor - 1))
    );

    // a node lock has no low-memory layout: refused like the normal layout
    let mut locked = compressed(scratch_solver("KsQs2d", 0.0));
    locked
        .lock_node(&[], LockMode::Freeze, "root".into())
        .unwrap();
    assert_eq!(
        GpuSolver::new_auto(&locked, normal_need - 1).err().unwrap(),
        refused
    );

    // f32 host storage: the normal layout has a second, compact form a
    // little under the first, and that is still the normal layout
    let f = scratch_solver("KsQs2d", 0.0);
    let full_need = {
        let b = GpuSolver::new(&f).unwrap().device_bytes();
        b.arenas + b.reach + b.cfv + b.headroom
    };
    let compact = GpuSolver::new_auto(&f, full_need - 1).unwrap();
    assert!(compact.groups().is_empty() && !compact.terminal_scratch());
}

/// Single-card groups converge like any layout, and the device's
/// exploitability agrees with the CPU best response on the downloaded
/// strategy.
#[test]
fn gpu_grouped_converges() {
    let mut s = threebet_solver();
    let mut g = GpuSolver::with_options(&s, &grouped(Some(1))).expect("test requires Metal");
    assert!(g.groups().len() > 1);
    for _ in 0..200 {
        g.iterate().unwrap();
    }
    let pot = s.spot.tree.config.starting_pot;
    let e = g.exploitability(&s).unwrap();
    assert!(
        e / pot * 100.0 < 0.5,
        "grouped exploitability {:.3}% pot after 200",
        e / pot * 100.0
    );
    g.sync_strategy(&mut s).unwrap();
    drop(g);
    s.ensure_symmetric();
    let cpu = s.exploitability();
    assert!((e - cpu).abs() <= 1e-4 * pot, "gpu {e} vs cpu {cpu}");
}

/// Grouped estimates are exact, the automatic choice groups only when the
/// resident layout does not fit, and refusals happen before allocation.
#[test]
fn estimate_hu_layout_matches_grouped_allocation() {
    for (board, iso) in [("KsQs2d", true), ("Qs7h2d", false), ("KsQs2dJd", true)] {
        let mut s = scratch_solver(board, 0.0);
        s.use_isomorphism = iso;
        for k in [1, 3, 52] {
            let o = grouped(Some(k));
            let est = estimate_hu_layout(&s.spot, iso, &o);
            let gpu = GpuSolver::with_options(&s, &o).expect("test requires Metal");
            assert!(est.fits);
            assert_eq!(est.bytes, gpu.device_bytes(), "{board} k={k}");
            assert_eq!(est.groups, gpu.groups(), "{board} k={k}");
        }
        let auto = HuGpuOptions {
            full_arenas: Some(false),
            ..HuGpuOptions::default()
        };
        let resident = estimate_hu_layout(&s.spot, iso, &auto);
        assert!(
            resident.fits && resident.groups.is_empty(),
            "unlimited budget: resident"
        );
        let single = estimate_hu_layout(
            &s.spot,
            iso,
            &HuGpuOptions {
                max_cards_per_group: Some(1),
                ..auto.clone()
            },
        );
        assert!(single.bytes.total() < resident.bytes.total(), "{board}");
        // a budget just below the resident need: grouped, within the budget, exactly as estimated
        let tight = HuGpuOptions {
            budget_bytes: Some(resident.bytes.total() - 1),
            ..auto.clone()
        };
        let est = estimate_hu_layout(&s.spot, iso, &tight);
        assert!(
            est.fits && !est.groups.is_empty() && est.bytes.total() < resident.bytes.total(),
            "{board}"
        );
        let gpu = GpuSolver::with_options(&s, &tight).unwrap();
        assert_eq!(
            (gpu.device_bytes(), gpu.groups()),
            (est.bytes, est.groups.as_slice()),
            "{board} auto"
        );
        drop(gpu);
        // below one card per group: refused, with the smallest need in the message
        let none = HuGpuOptions {
            budget_bytes: Some(single.bytes.total() - 1),
            ..auto.clone()
        };
        let err = GpuSolver::with_options(&s, &none)
            .err()
            .expect("must not fit");
        assert!(
            err.contains("spot needs ~") && err.contains("one first-layer card per group"),
            "{err}"
        );
        assert!(!estimate_hu_layout(&s.spot, iso, &none).fits);
        assert!(GpuSolver::with_options(
            &s,
            &HuGpuOptions {
                budget_bytes: Some(single.bytes.total()),
                ..auto.clone()
            }
        )
        .is_ok());
        // Some(0) never groups; terminal cfvs forced resident cannot group
        let never = HuGpuOptions {
            max_cards_per_group: Some(0),
            ..tight.clone()
        };
        assert!(GpuSolver::with_options(&s, &never).is_err());
        let resident_terms = HuGpuOptions {
            terminal_scratch: Some(false),
            max_cards_per_group: Some(3),
            ..auto.clone()
        };
        assert!(GpuSolver::with_options(&s, &resident_terms).is_err());
        // locks: refused when grouping is needed, and on a grouped solver
        let mut g = GpuSolver::with_options(&s, &grouped(Some(3))).unwrap();
        s.lock_node(
            &[PathStep::Action { index: 0 }],
            LockMode::Freeze,
            "group lock".into(),
        )
        .unwrap();
        assert!(g.update_locks(&s).is_err());
        assert!(GpuSolver::with_options(&s, &grouped(Some(3))).is_err());
        assert!(GpuSolver::with_options(&s, &tight).is_err());
        assert!(
            GpuSolver::with_options(&s, &HuGpuOptions::default()).is_ok(),
            "resident still takes locks"
        );
    }
    // a river root has no chance layer: always resident
    let s = scratch_solver("KsQs2dJd7c", 0.0);
    let g = GpuSolver::with_options(&s, &grouped(Some(1))).unwrap();
    assert!(g.groups().is_empty());
}
