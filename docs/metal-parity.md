# Apple Metal parity with the CUDA engine

Status: **done** on branch `metal-on-upstream`, built on `upstream/master` at
`3785ce5a1` (1.42.0). A Mac build (`--features metal`) runs every GPU path the
app's CUDA build runs. Where Metal does not run a path, it returns `Err` from
the same constructor CUDA would, and the caller falls back to the CPU exactly as
it does for a missing or too-small card. CUDA builds and Linux CI are unchanged:
`cargo check -p solver --features gpu` passes at every commit.

## How it is built

- `gpu` still means CUDA. `metal = ["dep:metal"]` (metal-rs 0.33, macOS only)
  mounts `src/metal/*` at the CUDA module paths with `#[path]`: `crate::gpu`,
  `preflop::gpu` and `multiway::gpu`. Callers switch on
  `cfg(any(feature = "gpu", feature = "metal"))` and call the same concrete
  types, so there are no traits and no file moves. Enabling both features is a
  compile error.
- **Host-only code is shared, not copied.** Planning, layout choice, budgets and
  estimates were moved out of the CUDA engines into files both backends mount,
  with no change in CUDA behaviour:
  - postflop: `gpu/plan.rs`, `gpu/layout.rs`, `gpu/arena.rs`;
  - preflop: `preflop/gpu/host_plan.rs`, `rnr_plan.rs`, `large_plan.rs`;
  - multiway: `multiway/gpu_plan.rs`.

  So a Metal build's memory figures are CUDA's figures, to the byte.
- **Kernels are one-for-one MSL translations** of the `.cu` files: the same
  arguments in the same order (argument *i* = buffer index *i*) and the same
  arithmetic order. Shaders are MSL 3.1 with fast-math off.
  - One command buffer per iteration stands in for a CUDA graph.
  - Apple's unified memory means "upload" and "download" read and write shared
    buffers directly.
  - "VRAM" is `recommendedMaxWorkingSetSize − currentAllocatedSize`.
- The tests are upstream's own CUDA tests, run on Metal. Integration tests are
  gated `any(gpu, metal)`. In-module tests are mounted or mechanically ported
  (`metal/hu_tests.rs`, `metal/preflop/tests.rs`, `metal/multiway/tests.rs`).

## Where Metal differs from CUDA (all within the tests' tolerances)

| Where | What | Why |
|---|---|---|
| Postflop `up_show` | Card-removal sums come from per-card running sums plus a binary search per hand, instead of walking both card lists per hand. | Speed: 113 → 100 ms per iteration on `bench_spot`. Equal to CUDA up to float rounding. |
| Multiway `mw_up_fold` | One writer per card sums its row in card order, instead of a float `atomicAdd`. | MSL has no threadgroup `atomic_float`. The result is deterministic. |
| Multiway showdown | A third "spill" layout: the pair tables stay in threadgroup memory and the prefix arrays move to device scratch. | Apple allows 32 KB of threadgroup memory. CUDA's fast layout never fits, and its lean layout fails past about 340 hands. The scratch is counted in the budget, `device_bytes` and the estimate. It matches the other layouts bit for bit. `SOLVER_METAL_SPILL=1` forces it. |
| Multiway kernel arguments | One struct of GPU addresses and scalars, in CUDA's order. | Metal binds at most 31 buffers; the showdown kernels take up to 41 arguments. |
| All | f32 subnormals flush to zero. | Apple GPU hardware. Only one exact-bit test (input made entirely of subnormals) needed its expectation adjusted. |

## Matrix

✅ runs on Metal with passing Metal tests · **CPU** Metal returns `Err` like CUDA,
so the caller solves on the CPU · **CUDA** CUDA-only by design, with the reason
given · ⛔ research only (`preflop-research`, examples), not built into the app.

### A. Postflop heads-up `GpuSolver`

| # | Capability | Metal | Tests on Metal / notes |
|---|---|---|---|
| A1 | Core sweep, `iterate` | ✅ | `tests/gpu.rs` 7/7. River LP oracle (PR #217's test) 5/5 for DCFR and CFR+. |
| A2 | DCFR / CFR+ (PCFR+ → `Err`, as on CUDA) | ✅ | |
| A3 | Suit isomorphism | ✅ | `gpu_suit_isomorphism_equivalence` |
| A4–A5 | Fold sums, showdown bounds + card removal | ✅ | See the `up_show` note above. |
| A6 | Compact/full arenas, `ArenaLayout`, compressed stores | ✅ | Shared `arena.rs`; `tight_f32_budget_preserves_warm_and_queried_inactive_state` |
| A7 | Exploitability on the device (with rake: general-sum) | ✅ | `shared_evaluation_matches_independent_sweeps` (exact bits) |
| A8 | ICM payoffs | ✅ | `gpu_icm_matches_cpu` |
| A9–A10 | Syncs, `iterate_profiled` | ✅ | |
| A11 | Node locks, `restart_strat` | ✅ | `gpu_locked_always_call_kills_bluffs`, budget tests |
| A12–A14 | `new` / `new_with_budget` / `with_options` / `new_auto`; layout options; estimates, `device_bytes`, `describe` ("Metal, …") | ✅ | Estimates equal the allocation exactly (`estimate_hu_bytes_matches_allocation`, `estimate_hu_layout_matches_grouped_allocation`, `new_auto_is_normal…`). |
| A15 | Trust the read | ✅ | `tests/gpu_rnr.rs` 4/4, `readout_reach_buffer_respects_the_budget` |
| A16 | Least-exploitable fits | ✅ | `tests/gpu_fit.rs` 3/3 |
| A17 | Turn-grouped sweeps ("a part at a time", 1.42.0) | ✅ | `gpu_groups_match_resident_hu` and `_bench_spot` (bit for bit at k = 1, 3, 52), `gpu_grouped_converges` |
| A18 | CUDA graphs | n/a | One command buffer per iteration. |
| A20 | Continuation paging | ⛔ | |
| A21 | Fork-only Metal speedups (contraction, fusion, descriptors…) | not ported | Optional: the port is 4.2× the CPU without them. They change the plan, so they belong in a later PR, for CUDA too. |

### B. Three-player `MwGpuSolver`

| # | Capability | Metal | Tests on Metal / notes |
|---|---|---|---|
| B1 | Core sweep, exploitability, root values, `to_cpu`, profiling | ✅ | 10 CUDA GPU tests (`--ignored`): random-strategy evaluation, river, turn, paired turn, flop grouped + compressed, convergence |
| B2 | Compressed (16-bit) arenas | ✅ | `gpu_compressed_round_trip` (exact) |
| B3 | Groups, `estimate_device_bytes`, `device_bytes`, `describe` | ✅ | `gpu_groups_match_resident`, `device_bytes_match_estimate` |
| B4 | ICM | ✅ | `gpu_matches_cpu_icm_turn` |
| B5 | Side pots + rake | ✅ | `gpu_matches_cpu_turn_side_pots_rake` |
| B6 | PCFR+ | ✅ | `gpu_matches_cpu_turn_pcfr` |
| B7 | Node locks | CPU | CUDA refuses them too (same message). |

### C. Preflop `PreflopGpu`

| # | Capability | Metal | Tests on Metal / notes |
|---|---|---|---|
| C1–C3 | Core engine, evaluation modes, `gaps_and_evs`, `try_iterate*`, `sync_to_cpu` | ✅ | `tests/preflop_gpu.rs` 21/21; ported in-module `gpu_tests` 11/11 (+2 ignored, passing) |
| C4–C5 | Realization raw/static/calibrated/balanced | ✅ | |
| C6 | Leafnet flop leaves (`upload_leaf_corr`) | ✅ | `leaf_tests` |
| C7 | Heads-up equity cache | ✅ | cached vs full evaluation bit for bit |
| C8 | Coupled-deck multiway terminals (the default for 3+ live seats) | ✅ | Compact vs union slots, minimal metadata, direct vs normalized CDF: exact-bit tests pass |
| C9 | Frozen seats, locks, profiles (the profile-exploit recipe) | ✅ | |
| C10–C11 | Side pots, 3-way table | ✅ | `side_pot_tests`, `three_way_tests`, `tests/preflop_straddle.rs` 9/9 |
| C12 | ICM | ✅ | `icm_tests` |
| C13 | Trust dial | ✅ | `tests/preflop_gpu_rnr.rs` 4/4 |
| C14 | Card removal | ✅ | `removal_tests` |
| C15 | `new_throughput` | ✅ | Builds the normal plan. It reports `mode: "normal_gpu"` with a reason naming the CUDA-only variants, then falls back to large-game mode, as on CUDA. |
| C16 | Throughput variants: retained cohorts, exact reuse, static CDF, narrow offsets, unrolled terminals | **CUDA** | Optional speed/memory modes, built by rewriting `kernels.cu` text. Not ported; Metal runs the normal plan (or large-game mode), with the same results. `tests/preflop_throughput.rs` asserts `retained_cohorts`, so it stays CUDA-only. |
| C17 | Large-game mode (part-by-part tree) | ✅ | Shared `large_plan.rs`; plan tests 5/5 and card tests 4/4. Bit for bit with the Metal normal plan at cuts 2/4/16/96. It refuses what CUDA's refuses: ICM, 3-way table, side pots, the trust dial, and games without the coupled model. |
| C18 | Sizing (`tree_need_mb`, `policy_need_mb`, `large_*`, `minimum_need_of`, …) | ✅ | Shared host code, so the figures are CUDA's. Server `preflop_memory` tests 7/7 on Metal. |
| C19 | Research modules | ⛔ | |

### D. Callers and packaging

| # | Item | Status |
|---|---|---|
| D1 | `metal` feature in solver and server, module mounting | done |
| D2 | Server: every GPU path (HU live solve, reports, My Hands, Preflop Lab engine plan, 3-player API). A Metal build with no usable device says "no Metal GPU found"; the page reads it, and CUDA builds and older servers keep the NVIDIA wording (`node tools/test_preflop_memory.mjs`). | done |
| D4 | Share pool and datagen engine tag | Stays `"gpu"`: the relay's checker (`space/check.py`) accepts only `gpu`/`cpu`. A `"metal"` tag would need the validator, then the relay, then the apps changed: upstream's call. |
| D5 | `solve-cli`, datagen, datagen3, `multiway_bench` | done |
| D6 | `start.sh` and `tools/datagen/contribute.sh`: Darwin → `--features metal` | done |
| D7 | README, CHANGELOG | done (1.43.0) |
| D8 | CI | Linux checks unchanged. A macOS job running `cargo check --features metal` (or the Metal tests) is upstream's call. |
| — | `large_game_plan` / `large_game_bench` examples | `required-features = ["gpu"]` (Cargo has no "or"). Nothing in their code is CUDA-only. |

## Timings (M3 Max, 40-core GPU, 64 GB; CPU = 16 threads)

| Solve | Metal | CPU | Speed-up |
|---|---|---|---|
| Postflop HU `bench_spot.json` (1.35M nodes, compressed host store) | 100 ms/it | 421 ms/it | 4.2× |
| Postflop HU `bench_spot`, server: 200 iterations to 0.28% pot, exploitability checks included | 46 s | — | |
| Preflop 6-max 100bb, 10k nodes | 40 ms/it | 534 ms/it | 13× |
| Preflop 6-max, 166k nodes (limps, two open sizes) | 766 ms/it | 5,062 ms/it | 6.6× |
| Preflop 6-max with blockers, 259k nodes: normal plan (804 MB) / large-game, 16 parts (571 MB) | 1.46 / 1.27 s/it | 9.14 s/it | 6.3× / 7.2× |
| Three-player turn, 20k nodes | 19 ms/it | 100 ms/it | 5.3× |
| Three-player flop, 3.1M nodes, f32 (4.6 GB) | 2.0 s/it | 5.0 s/it | 2.5× |

Fork master's older Metal engine did `bench_spot` in 74 ms/it with plan-level
speedups (A21). Profiling shows the ported kernels are memory-bound: threadgroup
width makes no difference.
