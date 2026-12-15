//! The CUDA engine's own tests (multiway/gpu.rs), run against the Metal
//! port: the same spots, storages, groupings and tolerances. CUDA's
//! `kernels_compile` (nvrtc) becomes `kernels_compile` (MSL); the spill
//! layout, which only Metal has, gets tests of its own at the end.

use super::*;
use crate::{
    multiway::{tree::KIND_ACTION, MwSpotConfig, MwTreeConfig},
    tree::parse_sizes,
};

const R0: &str = "AA,KK,QQ,JJ,TT,99,AK,AQ,KQ,QJ,JT,T9s,98s,87s,A5s";
const R1: &str = "QQ-77,AQ,AJ,KQ,KJs,QJs,JTs,T9s,98s,A4s,A3s";
const R2: &str = "AA-88,AK,AQ,AJs,KQs,KJs,QJs,JTs,65s,54s";

fn spot(board: &str, stacks: [f64; 3], bets: &str, raises: &str, rake: f64) -> Arc<MwSpot> {
    let mut t = MwTreeConfig::uniform(
        30.0,
        stacks[0],
        &parse_sizes(bets).unwrap(),
        &parse_sizes(raises).unwrap(),
    );
    t.stacks = stacks;
    t.rake_pct = rake;
    t.rake_cap = if rake > 0.0 { 3.0 } else { 0.0 };
    let c = MwSpotConfig {
        board: board.into(),
        ranges: [R0, R1, R2].map(String::from),
        tree: t,
        seats: None,
    };
    Arc::new(MwSpot::new(c).unwrap())
}

/// A tournament spot: payouts and the stacks of players outside the hand.
fn icm_spot(
    board: &str,
    stacks: [f64; 3],
    bets: &str,
    raises: &str,
    payouts: &[f64],
    others: &[f64],
) -> Arc<MwSpot> {
    let mut t = MwTreeConfig::uniform(
        30.0,
        stacks[0],
        &parse_sizes(bets).unwrap(),
        &parse_sizes(raises).unwrap(),
    );
    t.stacks = stacks;
    t.icm = Some(crate::icm::postflop::PostflopIcm {
        payouts: payouts.to_vec(),
        behind: None,
        others: others.to_vec(),
        field_groups: vec![],
    });
    let c = MwSpotConfig {
        board: board.into(),
        ranges: [R0, R1, R2].map(String::from),
        tree: t,
        seats: None,
    };
    Arc::new(MwSpot::new(c).unwrap())
}

fn opts(storage: Storage, group: Option<usize>) -> MwGpuOptions {
    MwGpuOptions {
        storage: Some(storage),
        budget_bytes: None,
        max_cards_per_group: group,
    }
}

/// Device exploitability equals the CPU's on the downloaded arenas.
fn assert_eval_matches(g: &mut MwGpuSolver, label: &str) {
    let tol = 2e-4 * g.spot.tree.config.starting_pot;
    let (ev_g, gap_g) = g.exploitability().unwrap();
    let (ev_c, gap_c) = g.to_cpu().unwrap().exploitability();
    for p in 0..NP {
        assert!(
            (ev_g[p] - ev_c[p]).abs() < tol,
            "{label} ev p{p}: gpu {} cpu {}",
            ev_g[p],
            ev_c[p]
        );
        assert!(
            (gap_g[p] - gap_c[p]).abs() < tol,
            "{label} gap p{p}: gpu {} cpu {}",
            gap_g[p],
            gap_c[p]
        );
    }
}

/// A CPU solver with random strategy sums (regrets zero).
fn random_strategies(sp: &Arc<MwSpot>, seed: u64) -> MwSolver {
    let mut c = MwSolver::new(sp.clone(), Storage::F32);
    c.use_isomorphism = false;
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
    for p in 0..NP {
        let Store::F32(b) = &mut c.strat[p] else {
            unreachable!()
        };
        for v in b.as_mut_slice() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *v = (x >> 40) as f32 / (1u64 << 24) as f32;
        }
    }
    c
}

fn eval_cases() -> Vec<Arc<MwSpot>> {
    vec![
        spot("9h9d8c8s", [60.0; 3], "75", "100", 0.0),
        spot("Ks9d4c7h", [20.0, 120.0, 60.0], "50 a", "a", 0.05),
        spot("Ks9d4c7h2s", [100.0; 3], "50 100", "100", 0.0),
        spot("QsQd3c3h", [100.0; 3], "33 a", "a", 0.05),
        // ICM: the opponents' order matters (busts, side pots, folds).
        icm_spot(
            "Ks9d4c7h2s",
            [25.0, 140.0, 60.0],
            "50 a",
            "a",
            &[50.0, 30.0, 20.0],
            &[],
        ),
        icm_spot(
            "9h9d8c8s",
            [20.0, 60.0, 45.0],
            "75 a",
            "a",
            &[40.0, 25.0, 15.0, 10.0, 10.0],
            &[30.0, 50.0],
        ),
    ]
}

/// Terminal and traversal math alone: random strategy sums, then BR and
/// EV values on both engines (no CFR dynamics involved), for every
/// storage and with the river cards swept in groups.
#[test]
#[ignore = "needs a Metal device"]
fn gpu_eval_matches_cpu_random_strategies() {
    for (ci, sp) in eval_cases().into_iter().enumerate() {
        let c = random_strategies(&sp, ci as u64);
        let (ev_c, gap_c) = c.exploitability();
        let tol = 2e-4 * sp.tree.config.starting_pot;
        let mut g = MwGpuSolver::from_solver_with(&c, &opts(Storage::F32, None)).unwrap();
        let (ev_g, gap_g) = g.exploitability().unwrap();
        for p in 0..NP {
            assert!(
                (ev_g[p] - ev_c[p]).abs() < tol,
                "case {ci} ev p{p}: gpu {} cpu {}",
                ev_g[p],
                ev_c[p]
            );
            assert!(
                (gap_g[p] - gap_c[p]).abs() < tol,
                "case {ci} gap p{p}: gpu {} cpu {}",
                gap_g[p],
                gap_c[p]
            );
        }
        for (storage, group) in [
            (Storage::F32, Some(5)),
            (Storage::Compressed, None),
            (Storage::Compressed, Some(3)),
        ] {
            let mut g = MwGpuSolver::from_solver_with(&c, &opts(storage, group)).unwrap();
            let label = format!("case {ci} {storage:?} groups {}", g.num_groups());
            assert_eval_matches(&mut g, &label);
        }
    }
}

/// Iterations: for each storage and grouping, the device's
/// exploitability matches the CPU's on its arenas, before and after
/// further iterations (reach refresh after an evaluation), and the run
/// tracks the CPU solver's convergence.
fn check(sp: Arc<MwSpot>, algo: Algorithm, iters: u32) {
    let mut c = MwSolver::new(sp.clone(), Storage::F32);
    c.algo = algo;
    c.use_isomorphism = false;
    for _ in 0..iters {
        c.iterate();
    }
    let e_c = c.progress(0.0).exploit_pct_pot;
    for (storage, group) in [
        (Storage::F32, None),
        (Storage::F32, Some(4)),
        (Storage::Compressed, None),
        (Storage::Compressed, Some(4)),
    ] {
        let mut g = MwGpuSolver::with_options(sp.clone(), algo, &opts(storage, group)).unwrap();
        let label = format!("{algo:?} {storage:?} groups {}", g.num_groups());
        for _ in 0..iters {
            g.iterate().unwrap();
        }
        assert_eval_matches(&mut g, &label);
        let e_g = g.progress(0.0).unwrap().exploit_pct_pot;
        println!("{label}: gpu {e_g:.4}% cpu {e_c:.4}% after {iters}");
        // Same dynamics, different rounding: runs drift apart where regrets
        // are exactly zero, so only the convergence level is compared.
        assert!(
            (e_g - e_c).abs() < 0.3 * e_c + 0.05,
            "{label}: gpu {e_g}% cpu {e_c}% pot"
        );
        g.iterate().unwrap();
        assert_eval_matches(&mut g, &format!("{label} after eval"));
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn gpu_matches_cpu_river() {
    check(
        spot("Ks9d4c7h2s", [100.0; 3], "50 100", "100", 0.0),
        Algorithm::Dcfr,
        30,
    );
}

#[test]
#[ignore = "needs a Metal device"]
fn gpu_matches_cpu_turn_side_pots_rake() {
    check(
        spot("Ks9d4c7h", [20.0, 120.0, 60.0], "50 a", "a", 0.05),
        Algorithm::Dcfr,
        30,
    );
}

#[test]
#[ignore = "needs a Metal device"]
fn gpu_matches_cpu_icm_turn() {
    check(
        icm_spot(
            "Ks9d4c7h",
            [20.0, 120.0, 60.0],
            "50 a",
            "a",
            &[50.0, 30.0, 20.0],
            &[35.0],
        ),
        Algorithm::Dcfr,
        30,
    );
}

#[test]
#[ignore = "needs a Metal device"]
fn gpu_matches_cpu_turn_pcfr() {
    check(
        spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0),
        Algorithm::PcfrPlus,
        30,
    );
}

#[test]
#[ignore = "needs a Metal device"]
fn gpu_matches_cpu_paired_turn() {
    check(
        spot("9h9d8c8s", [60.0; 3], "75", "100", 0.0),
        Algorithm::Dcfr,
        30,
    );
}

/// Grouped sweeps do the same arithmetic as resident ones: first-iteration
/// regrets agree to rounding (later iterations drift apart chaotically,
/// like GPU and CPU runs, where regrets sit at exactly zero), and both
/// runs converge alike.
#[test]
#[ignore = "needs a Metal device"]
fn gpu_groups_match_resident() {
    let sp = spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0);
    let mut a =
        MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &opts(Storage::F32, None)).unwrap();
    let mut b =
        MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &opts(Storage::F32, Some(3)))
            .unwrap();
    assert!(a.num_groups() == 1 && b.num_groups() > 1);
    a.iterate().unwrap();
    b.iterate().unwrap();
    let (x, y) = (a.to_cpu().unwrap(), b.to_cpu().unwrap());
    for p in 0..NP {
        let (Store::F32(u), Store::F32(v)) = (&x.regrets[p], &y.regrets[p]) else {
            unreachable!()
        };
        let nh = sp.hands[p].len();
        for n in sp
            .tree
            .nodes
            .iter()
            .filter(|n| n.kind == KIND_ACTION && n.player as usize == p)
        {
            let r = n.data_offset as usize..n.data_offset as usize + n.num_children as usize * nh;
            let (u, v) = (&u.as_slice()[r.clone()], &v.as_slice()[r]);
            let scale = u.iter().fold(1e-3f32, |m, x| m.max(x.abs()));
            for (s, t) in u.iter().zip(v) {
                assert!(
                    (s - t).abs() <= 1e-4 * scale,
                    "p{p} regret {s} vs {t} (node scale {scale})"
                );
            }
        }
    }
    for _ in 1..150 {
        a.iterate().unwrap();
        b.iterate().unwrap();
    }
    let ea = a.progress(0.0).unwrap().exploit_pct_pot;
    let eb = b.progress(0.0).unwrap().exploit_pct_pot;
    assert!(
        (ea - eb).abs() < 0.2 * ea.max(eb) + 0.02,
        "resident {ea}% vs grouped {eb}% pot"
    );
}

/// Compressed arenas move between host and device unchanged.
#[test]
#[ignore = "needs a Metal device"]
fn gpu_compressed_round_trip() {
    let sp = spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0);
    let mut c = MwSolver::new(sp.clone(), Storage::Compressed);
    c.algo = Algorithm::PcfrPlus;
    for _ in 0..5 {
        c.iterate();
    }
    let g = MwGpuSolver::from_solver_with(&c, &opts(Storage::Compressed, Some(6))).unwrap();
    let d = g.to_cpu().unwrap();
    let same = |x: &Store, y: &Store| match (x, y) {
        (Store::I16 { q: a, scale: s }, Store::I16 { q: b, scale: t }) => {
            a.as_slice() == b.as_slice() && s.as_slice() == t.as_slice()
        }
        (Store::U16 { q: a, scale: s }, Store::U16 { q: b, scale: t }) => {
            a.as_slice() == b.as_slice() && s.as_slice() == t.as_slice()
        }
        _ => false,
    };
    for p in 0..NP {
        assert!(same(&c.regrets[p], &d.regrets[p]), "regrets p{p}");
        assert!(same(&c.strat[p], &d.strat[p]), "strat p{p}");
        assert!(
            same(&c.preds.as_ref().unwrap()[p], &d.preds.as_ref().unwrap()[p]),
            "preds p{p}"
        );
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn gpu_turn_converges() {
    let s = spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0);
    for (storage, group) in [(Storage::F32, None), (Storage::Compressed, Some(5))] {
        let mut g =
            MwGpuSolver::with_options(s.clone(), Algorithm::Dcfr, &opts(storage, group)).unwrap();
        for _ in 0..150 {
            g.iterate().unwrap();
        }
        let e = g.progress(0.0).unwrap().exploit_pct_pot;
        assert!(e < 1.0, "{storage:?}: gpu turn exploitability {e}% pot");
    }
}

/// A small flop: turn cards swept in groups on compressed arenas, the
/// layout big trees use.
#[test]
#[ignore = "needs a Metal device"]
fn gpu_flop_grouped_compressed() {
    let sp = spot("Ks9d4c", [60.0; 3], "50", "a", 0.0);
    let mut g = MwGpuSolver::with_options(
        sp.clone(),
        Algorithm::Dcfr,
        &opts(Storage::Compressed, Some(8)),
    )
    .unwrap();
    println!("{}", g.describe());
    assert!(g.num_groups() > 1);
    for _ in 0..40 {
        g.iterate().unwrap();
    }
    assert_eval_matches(&mut g, "flop");
    let e = g.progress(0.0).unwrap().exploit_pct_pot;
    println!("flop after 40: {e:.3}% pot");
    assert!(e < 5.0, "flop exploitability {e}% pot");
}

/// Planning alone (no device): grouping kicks in under a small budget
/// and fails cleanly under a tiny one.
#[test]
fn plan_groups_under_budget() {
    let sp = spot("Ks9d4c", [60.0; 3], "50", "a", 0.0);
    let layout = Layout::build(&sp).unwrap();
    let rivers = terminals(&sp, &layout).river_keys.len();
    let o = MwGpuOptions::default();
    let (full, min) = estimate_device_bytes(&sp, Algorithm::Dcfr);
    assert!(min < full);
    let (s, g, b) = choose(&sp, &layout, Algorithm::Dcfr, full, &o, rivers).unwrap();
    assert_eq!((s, g.len()), (Storage::F32, 1));
    assert!(b.total() <= full);
    let (s, g, b) = choose(&sp, &layout, Algorithm::Dcfr, min, &o, rivers).unwrap();
    println!("full {full}, min {min}: {s:?}, {} groups, {b:?}", g.len());
    assert!(
        g.len() > 1 && b.total() <= min,
        "{} groups, {} > {}",
        g.len(),
        b.total(),
        min
    );
    let plan = Plan::build(&sp, &layout, terminals(&sp, &layout), &g).unwrap();
    assert_eq!(plan.sweeps.len(), g.len() + 1);
    let c = MwGpuOptions {
        storage: Some(Storage::Compressed),
        ..Default::default()
    };
    let (_, g, b) = choose(&sp, &layout, Algorithm::Dcfr, min, &c, rivers).unwrap();
    assert!(b.total() <= min && g.len() <= 49);
    assert!(choose(&sp, &layout, Algorithm::Dcfr, min / 4, &o, rivers).is_err());
}

// ---------------------------------------------------------------------------
// Metal only.

/// The MSL compiles and every pipeline builds.
#[test]
fn kernels_compile() {
    let device = dev::device().unwrap();
    let p = dev::pipelines(&device, include_str!("mw.metal"), &KERNELS)
        .expect("multiway kernels compile");
    for k in KERNELS {
        p.get(k).unwrap();
    }
}

/// The device plans exactly what `estimate_device_bytes` counts, for the
/// fully resident plan and for the smallest one.
#[test]
#[ignore = "needs a Metal device"]
fn device_bytes_match_estimate() {
    for sp in [
        spot("Ks9d4c", [60.0; 3], "50", "a", 0.0),
        wide_spot("Ks9d4c7h2s", None),
    ] {
        let (full, min) = estimate_device_bytes(&sp, Algorithm::Dcfr);
        let g = MwGpuSolver::with_options(
            sp.clone(),
            Algorithm::Dcfr,
            &MwGpuOptions {
                storage: Some(Storage::F32),
                budget_bytes: Some(full - HEADROOM),
                max_cards_per_group: None,
            },
        )
        .unwrap();
        assert_eq!(g.device_bytes() + HEADROOM, full, "{}", g.describe());
        let g = MwGpuSolver::with_options(
            sp.clone(),
            Algorithm::Dcfr,
            &MwGpuOptions {
                storage: Some(Storage::Compressed),
                budget_bytes: Some(min - HEADROOM),
                max_cards_per_group: Some(1),
            },
        )
        .unwrap();
        assert_eq!(g.device_bytes() + HEADROOM, min, "{}", g.describe());
    }
}

/// Profiling times every kernel by CUDA's names and leaves the iteration's
/// arithmetic alone.
#[test]
#[ignore = "needs a Metal device"]
fn profiling_counts_kernels() {
    let sp = spot("Ks9d4c7h", [20.0, 120.0, 60.0], "50 a", "a", 0.05);
    let o = opts(Storage::Compressed, Some(4));
    let mut a = MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &o).unwrap();
    let mut b = MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &o).unwrap();
    b.set_profiling(true);
    for _ in 0..3 {
        a.iterate().unwrap();
        b.iterate().unwrap();
    }
    let prof = b.profile();
    println!("{prof:?}");
    for name in [
        "copy_root",
        "down_action_q",
        "down_chance",
        "up_fold",
        "up_show",
        "up_chance",
        "up_action_q",
    ] {
        assert!(
            prof.iter().any(|x| x.0 == name && x.2 > 0),
            "{name} missing"
        );
    }
    let (x, y) = (a.to_cpu().unwrap(), b.to_cpu().unwrap());
    for p in 0..NP {
        let (Store::I16 { q: u, .. }, Store::I16 { q: v, .. }) = (&x.regrets[p], &y.regrets[p])
        else {
            unreachable!()
        };
        assert!(u.as_slice() == v.as_slice(), "p{p} regrets differ");
    }
}

/// The spill layout does the shared-memory layouts' arithmetic: forced on
/// the evaluation cases (ICM included), every root value is the same.
#[test]
#[ignore = "needs a Metal device"]
fn spill_matches_shared_layouts() {
    for (ci, sp) in eval_cases().into_iter().enumerate() {
        let c = random_strategies(&sp, ci as u64);
        let mut a = MwGpuSolver::from_solver_with(&c, &opts(Storage::F32, None)).unwrap();
        let mut b = MwGpuSolver::build(
            sp.clone(),
            c.algo,
            Some(&c),
            &opts(Storage::F32, None),
            true,
        )
        .unwrap();
        assert!(a.tg.show < 2 && !a.tg.icm_spill, "case {ci}: {:?}", a.tg);
        assert!(b.tg.show == 2 && b.tg.icm_spill == sp.icm.is_some());
        let (x, y) = (a.root_values_all().unwrap(), b.root_values_all().unwrap());
        for p in 0..NP {
            for (u, v) in [(&x.0[p], &y.0[p]), (&x.1[p], &y.1[p])] {
                let worst = u
                    .iter()
                    .zip(v.iter())
                    .map(|(s, t)| (s - t).abs())
                    .fold(0f32, f32::max);
                assert!(worst == 0.0, "case {ci} p{p}: spill differs by {worst}");
            }
        }
    }
}

/// Ranges as wide as real three-way spots: the lean layout does not fit a
/// 32 KB threadgroup, the spill layout runs, and the values match the CPU.
fn wide_spot(board: &str, icm: Option<(&[f64], &[f64])>) -> Arc<MwSpot> {
    const W0: &str = "22+,A2+,K2+,Q2+,J2+,T2s+,T6o+,96s+,86s+,75s+,65s,54s";
    const W1: &str = "22+,A2+,K5+,Q7+,J7+,T7+,97+,86s+,75s+,64s+,53s+,43s";
    const W2: &str = "22+,A2+,K2+,Q5+,J7+,T7+,97+,87,76s,65s,54s";
    let mut t = MwTreeConfig::uniform(
        30.0,
        100.0,
        &parse_sizes("50").unwrap(),
        &parse_sizes("a").unwrap(),
    );
    t.stacks = [25.0, 140.0, 60.0];
    t.icm = icm.map(|(payouts, others)| crate::icm::postflop::PostflopIcm {
        payouts: payouts.to_vec(),
        behind: None,
        others: others.to_vec(),
        field_groups: vec![],
    });
    let c = MwSpotConfig {
        board: board.into(),
        ranges: [W0, W1, W2].map(String::from),
        tree: t,
        seats: None,
    };
    Arc::new(MwSpot::new(c).unwrap())
}

#[test]
#[ignore = "needs a Metal device"]
fn wide_ranges_spill_and_match_cpu() {
    for (ci, sp) in [
        wide_spot("Ks9d4c7h2s", None),
        wide_spot("Ks9d4c7h2s", Some((&[50.0, 30.0, 20.0], &[]))),
        wide_spot(
            "9h9d8c8s",
            Some((&[40.0, 25.0, 15.0, 10.0, 10.0], &[30.0, 50.0])),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let c = random_strategies(&sp, 11 + ci as u64);
        let (ev_c, gap_c) = c.exploitability();
        let tol = 2e-4 * sp.tree.config.starting_pot;
        let mut g = MwGpuSolver::from_solver_with(&c, &opts(Storage::F32, None)).unwrap();
        println!("wide {ci}: {:?}, {}", g.tg, g.describe());
        assert_eq!(g.tg.show, 2, "case {ci}");
        assert_eq!(g.tg.icm_spill, sp.icm.is_some(), "case {ci}");
        let (ev_g, gap_g) = g.exploitability().unwrap();
        for p in 0..NP {
            assert!(
                (ev_g[p] - ev_c[p]).abs() < tol,
                "case {ci} ev p{p}: gpu {} cpu {}",
                ev_g[p],
                ev_c[p]
            );
            assert!(
                (gap_g[p] - gap_c[p]).abs() < tol,
                "case {ci} gap p{p}: gpu {} cpu {}",
                gap_g[p],
                gap_c[p]
            );
        }
    }
}
