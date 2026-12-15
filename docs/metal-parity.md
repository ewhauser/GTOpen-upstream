# Apple Metal parity with the CUDA engine

Status: **planning** — matrix written against `upstream/master` at `3785ce5a1`
(1.42.0, 2026-12-12). Nothing below is implemented on this branch yet; the
"master" column says what the fork's Metal backend (`ewhauser/GTOpen` master,
`b712c53a5`) already does and can be ported.

## Goal

A Mac build (`--features metal`) that runs every GPU path the CUDA build runs,
or — where a path is not worth porting — falls back to the CPU exactly the way
an oversized or missing CUDA card does today (constructor returns `Err`, the
caller solves on the CPU and says why). CUDA builds and Linux CI stay
byte-for-byte unchanged in behaviour.

## Legend

| Mark | Meaning |
|---|---|
| ✅ | fork master's Metal does it; needs porting to upstream's current plan/API |
| 🟡 | fork master's Metal does part of it, or an older shape of it |
| ❌ | no Metal code anywhere yet |
| ⛔ | out of scope: research-only (`preflop-research` / examples), not built into the app |
| CPU | deliberate CPU fallback (constructor `Err`), reason given |

Sizes are rough new/ported lines (Rust + MSL): **XS** < 100, **S** 100–300,
**M** 300–800, **L** 800–2000, **XL** > 2000.

## Key facts that shape the plan

- Upstream has one `gpu` feature (CUDA via `cudarc`) and no backend
  abstraction. ~66 `cfg(feature = "gpu")` sites outside the GPU modules
  (server `main.rs` 38, `solve_cli` 12, `multiway_api` 4, `datagen*` 6, …).
- Upstream `gpu/plan.rs` grew 377 → 1469 lines since the fork point (terminal
  scratch slots, dense reach slots, sweeps/turn groups, `HuLayout`, compact
  arenas). Fork master's Metal was written against the 377-line plan plus its
  own 764-line extension, so the Metal postflop solver is a **port**, not a
  copy.
- Upstream preflop is a different engine from the one fork master's Metal
  mirrors: compact reach blocks, a `ValuePlan`, a heads-up equity cache, and the
  **coupled-deck multiway model is the default** for any terminal with 3+ live
  seats. A Metal preflop that only has the legacy pairwise product cannot match
  the CPU on 6-max trees. Treat Metal preflop as a re-port of
  `preflop/kernels.cu` (1017 lines) + `preflop/gpu.rs` (6k lines), reusing the
  fork's Metal plumbing.
- About half of `preflop/gpu/*` and all of `gpu/continuation*` are behind
  `preflop-research`. They are not built into the server or `solve-cli` and are
  out of scope (⛔).
- Upstream "1.42.0: a tree too big for the card is solved a part at a time" is
  `GpuSolver::new_auto` + turn-grouped sweeps, **not** the continuation paging
  code (which is research-only).
- Apple silicon has unified memory. "VRAM" on Metal is
  `recommendedMaxWorkingSetSize − currentAllocatedSize`; budgets, the UI's card
  wording, and the part-at-a-time trade-off all need that reading.
- Metal floats will not match CUDA bit for bit. Datagen `verify` and the share
  pool already compare with tolerances (`--max-mean 0.01`, `--max-diff 0.06`
  pot), and tag jobs with an `engine` string, so the cheapest safe choice is an
  engine tag of `"metal"` rather than `"gpu"` (needs upstream's agreement).

## Approach

1. **Feature + facade, no CUDA behaviour change.** Add `metal = ["dep:metal"]`
   (metal-rs 0.33, macOS-only). Keep `gpu` meaning CUDA so upstream CI is
   untouched. Add a backend-neutral `any_gpu` cfg alias (via `build.rs`
   `cargo:rustc-cfg=gpu_backend` when either feature is on) so the ~66 caller
   sites change from `feature = "gpu"` to `gpu_backend` mechanically. The
   modules `solver::gpu`, `solver::preflop::gpu`, `solver::multiway::gpu`
   re-export the active backend's types under the same names (the pattern fork
   master already uses); no trait objects — callers keep calling concrete
   types, so CUDA code paths compile exactly as today.
2. **Every unsupported capability returns `Err` from the constructor or update
   call**, with a message naming the missing feature, so the existing CPU
   fallbacks take over. No new fallback logic in callers.
3. **Host-only planning code is shared.** `plan.rs`, `arena.rs` (`ArenaLayout`),
   budget/estimate functions, preflop `tree_need_mb`/`policy_need_mb`/
   `large_*_need_*`, and multiway `Layout`/`Plan` do not touch the device; move
   or re-export them so both backends use one copy and estimates agree.
4. **Port, then optimise.** First land Metal kernels that mirror the current
   CUDA kernels one-for-one (equivalence-testable against CPU). Fork master's
   Metal-only speedups (terminal fusion, response closures, reach reuse,
   descriptors, compact scratch, pipeline cache) come after, each behind the
   same env opt-outs, each with an equivalence test and a benchmark.

## Matrix

### A. Postflop heads-up `GpuSolver` (`gpu/mod.rs`, `plan.rs`, `arena.rs`, `kernels.cu`)

| # | Capability (upstream API) | Prod caller | master | Size | Notes |
|---|---|---|---|---|---|
| A1 | Core sweep: `copy_root`, `down_action`, `down_chance`, `up_fold`, `up_show`, `up_chance`, `up_action`; `iterate()` | all HU solves | ✅ | L | Re-target to upstream plan: parity cfv scratch, dense `reach_slot`, `sweeps`, `node_data_off: u64` (do **not** narrow to u32 — upstream arenas can exceed 2³²). |
| A2 | Algorithms DCFR / CFR+ (`Discounts::for_iteration`) | all | ✅ | XS | PCFR+ → `Err` exactly as CUDA. HS-DCFR is fork-only and is **not** carried. Use upstream's discount counting, not fork `af99251f1`. |
| A3 | Suit isomorphism (`cc_perm`, `hand_perm_flat`, `mark_sym_dirty`) | all | ✅ | S | |
| A4 | Deterministic per-card fold sums | all | ✅ | XS | Fork `4e1986786` is the same idea (one writer per card). |
| A5 | Showdown `riv_lower`/`riv_upper` bounds + card-removal corrections | all | ✅ | S | Fork builds its own bound tables; switch to upstream's `riv_*` plan fields. |
| A6 | Compact vs full arenas, `ArenaLayout` (zero-check, inactive snapshots, compressed i16/u16 encode/decode) | all | 🟡 | S | Fork decodes the whole arena on upload. `arena.rs` is host-only; reuse it (shared-storage buffers make "upload" a memcpy). |
| A7 | Exploitability on device (`up_action_eval`, BR + avg, rake general-sum) | all | ✅ | S | |
| A8 | ICM general-sum payoffs (`payoff_stride`, per-player `node_twin/tlose/ttie`) | ICM postflop | ❌ | S | Kernel indexing change in `up_fold`/`up_show`/eval. |
| A9 | `sync_to_cpu`, `sync_strategy`, `synchronize` | all | ✅ | S | Also `sync_free_to_cpu` once A15 lands. |
| A10 | `iterate_profiled`, `KERNEL_NAMES`, `Profile` | `solve-cli` (`SOLVER_GPU_PROFILE`) | ✅ | XS | |
| A11 | Node locks: `update_locks`, i64 `lock_off` (−1 / ≥0 / −2 = running fit), `restart_strat` on `average_epoch` change | server live solve, reports | 🟡 | S | Fork has locks + relock; lacks `restart_strat`, the −2 fit marker and epoch reset. |
| A12 | Constructors `new`, `new_with_budget` (legacy budget), `with_options(HuGpuOptions)`, `new_auto` | server (`new_auto`, `new`), share, solve-cli, datagen | ❌ | M | Port `choose_layout` + retained-budget checks (`check_update_budget`, `ensure_reach_read`). |
| A13 | `HuGpuOptions.terminal_scratch` / `full_arenas` / `max_cards_per_group` | via A12 | ❌ | S | Plan-level; comes with A1 on upstream's plan. |
| A14 | Memory: `estimate_hu_bytes`, `estimate_hu_layout`, `estimate_low_memory_bytes`, `device_bytes`, `describe`, `vram_info_mb`, `estimate_vram` | server `tree_info`, solve-cli | 🟡 | S | Fork has `vram_info_mb` only. Estimates are host-side; must count Metal's actual buffers. `describe()` should say "Metal". |
| A15 | Trust the read: `trust_readout`, `rnr_mix`, `read_down`, free-villain arenas, `d_reach_read`, `rnr_root_cfvs`; trust-game `exploitability` | server live solve | ❌ | M | |
| A16 | Least-exploitable fits: `update_fits`, `download_fits`, `sync_fit_lines`; kernels `fit_apply`, `fit_dual` | server live solve | ❌ | M | `fit_apply` hard-codes 128-wide reductions — map to threadgroup size 128. A fit on a forced-action-contracted node must stay uncontracted (fork contraction would trip `gpu/mod.rs:1991`). |
| A17 | Turn-grouped sweeps / part at a time: `regroup`, `groups()`, `max_group_cards()`, grouped eval | server via `new_auto`; solve-cli `SOLVER_GPU_MAX_CARDS_PER_GROUP` | ❌ | M | Same kernels, per-group work lists from shared `plan.rs`. Locks/fits/trust refuse grouping as on CUDA. |
| A18 | CUDA graph capture (iteration + eval graphs) | — | n/a | — | Metal equivalent is pre-encoded command buffers; fork already batches a whole iteration into one command buffer. |
| A19 | `gpu_turn` cross-process lock | share pool, solve-cli, datagen3 | ✅ as is | XS | Backend-neutral. Key is `CUDA_VISIBLE_DEVICES`; on Metal the default "0" is fine. |
| A20 | Continuation paging / storage / projection / `research_continuation_sweep` | none (research) | ⛔ | — | `preflop-research` only. |
| A21 | Fork-only Metal speedups: forced-action contraction, u8/u16 metadata, terminal fusion, opponent/traverser response closures, reach reuse across sweeps, showdown descriptors, private + compacted scratch, process-wide pipeline cache | perf | ✅ | L | Port after A1–A17 pass. Contraction and metadata narrowing are plan-level and could later be offered to CUDA too, in a separate PR. |

### B. Multiway `MwGpuSolver` (`multiway/gpu.rs` 2.6k, `multiway/kernels.cu` 1.0k)

| # | Capability | Prod caller | master | Size | Notes |
|---|---|---|---|---|---|
| B1 | Core 3-player sweep: `mw_copy_root`, `mw_down_action`, `mw_down_chance`, `mw_up_fold`, `mw_up_show` (fast/lean shared layouts), `mw_up_chance`, `mw_up_action`; `iterate`, `exploitability`, `root_values_all`, `progress`, `to_cpu` | `/api/mw` (`multiway_api`), datagen3 | ❌ | XL | `Layout`/`Plan` building is host-side and shareable. `mw_up_fold` uses float `atomicAdd` on CUDA; Metal can use the deterministic per-card gather. |
| B2 | Compressed storage: `mw_down_action_q`, `mw_up_action_q` (i16/u16 + scales, ≤16 actions) | same | ❌ | M | |
| B3 | Grouped sweeps + `estimate_device_bytes`, `MwGpuOptions`, `device_bytes`, `num_groups`, `describe` | same | ❌ | S | Planner is host-only. |
| B4 | ICM: `mw_icm_order` | ICM 3-way | ❌ | M | |
| B5 | Side pots + rake (payoff-class coefficients) | same | ❌ | S | Inside B1 kernels. |
| B6 | PCFR+ prediction arenas | `multiway_api` (request algo) | ❌ | S | |
| B7 | Node locks | — | CPU | — | Upstream CUDA also refuses ("does not support node locks yet"). |

### C. Preflop `PreflopGpu` (`preflop/gpu.rs` 6k, `preflop/kernels.cu` 1.0k, production submodules)

| # | Capability | Prod caller | master | Size | Notes |
|---|---|---|---|---|---|
| C1 | Core engine: compact reach blocks (`reach_sources`), `ValuePlan` parity scratch, `pf_init_root`, `pf_down`, `pf_reach_mass` (fixed reduction order), `pf_terminal{,_2,_6,_8}`, `pf_up`, `pf_discount_nodes`; DCFR | `pf_solve` | 🟡 | L | Fork has an older flat-reach engine (`pf_*` 257 MSL lines). Re-port to upstream layout. |
| C2 | Evaluation modes 1 (avg), 2 (BR), 3 (constrained BR); `gaps_and_evs` | `pf_solve` | 🟡 | S | Fork has 1 and 2. |
| C3 | `try_iterate`, `try_iterate_counter` (cooperative stop), `sync_to_cpu` | `pf_solve` | 🟡 | S | Fork has `iterate`/`sync_to_cpu` only. |
| C4 | Realization raw / static / calibrated | `pf_solve` | ✅ | XS | Fork `98675e307`. |
| C5 | Realization balanced (calib==2, 3 equity channels) | `pf_solve` | ❌ | S | |
| C6 | Leafnet learned flop leaves: `pf_leaf_terminal`, `upload_leaf_corr` | `pf_solve` | ❌ | S | |
| C7 | Heads-up equity cache: `pf_equities`, `refresh_eq_cache` | `pf_solve` | ❌ | M | |
| C8 | Coupled-deck multiway terminals (default model): `pf_multiway_{clear_active,prepare,normalize,cdf,cdf_direct,terminal,terminal_minimal}`, compact slot maps, deployed reference batching | `pf_solve` (any 3+-live terminal) | ❌ | L | Needed for 6-max parity; legacy product (fork ✅) only covers `legacy_product`. Planner is host-side. |
| C9 | Frozen seats, point locks, seat profiles (forced sigma `d_src/d_foff/d_forced`), `static_seats`, forced-policy budget | `pf_solve` (hero / profile-exploit workflow) | ❌ | M | Fork returns `Err` on `has_overrides()`. **Unlocks the profile-exploit recipe in AGENTS.md.** |
| C10 | Side pots (unequal stacks): `pf_side_pot_terminal`, `pf_side_pot_multiway` | `pf_solve` | ❌ | M | |
| C11 | 3-way table terminals: `pf_three_way_terminal` | `pf_solve` | ❌ | S | |
| C12 | ICM: `pf_icm_prepare` (rewrites pots in place per traverser) | `pf_solve` | ❌ | M | |
| C13 | Trust dial (rnr): `pf_rnr_mix`, role swaps, `try_iterate_rnr`, `rnr_gaps_and_evs`, `trust_readout` | `pf_solve` | ❌ | L | |
| C14 | Card removal (blockers): `pf_removal_rank_mass`, `pf_removal_heads_up`, `pf_removal_scale` | `pf_solve` | ❌ | M | Requires C8. |
| C15 | `new_throughput` / `ThroughputSelection` orchestration | `pf_solve` | ❌ | S | On Metal: initially return the normal plan with `fallback_reason` naming the missing optional modes. |
| C16 | Throughput variants: exact CDF reuse (C01), retained cohorts (C07), narrow offsets (C13), terminal unroll (C09), static CDF C23 / C24 | `pf_solve` via C15 | ❌ | L | Built by text-rewriting `kernels.cu`. Optional speed/memory modes: start as CPU-free "not used on Metal" (normal plan), port later if benchmarks justify. |
| C17 | Large-game mode (`new_large`, part-by-part tree) + `large_*_need_*`, `LargeGameInfo` | `pf_solve` (too big for normal plan) | ❌ | L | Until ported: `Err` → CPU, like a card that's too small. |
| C18 | Sizing helpers `vram_estimate_mb`, `minimum_need_mb`, `tree_need_mb`, `policy_need_mb`, `minimum_need_of`, `large_need_*`, `large_plan_report` | server engine plan / UI | ❌ | S | Host-only; share with CUDA. Values must describe Metal's buffers. |
| C19 | Research modules (cv, predictive, rm+, behavioral, learned, pair control, …) | none | ⛔ | — | `preflop-research`. |

### D. Callers, packaging, docs

| # | Item | master | Size | Notes |
|---|---|---|---|---|
| D1 | `metal` feature, `gpu_backend` cfg, module re-exports (solver + server Cargo) | 🟡 | S | Fork used `cuda`/`metal` + file moves; redo as additive, no file moves. |
| D2 | Server: `gpu_enabled`, `gpu_budget`, `card_mb`, `tree_info`, HU `gpu_solve_loop`, reports `gpu_solve`, `pf_solve`, `pf_engine_plan_on`, My Hands `gpu_only` | 🟡 | S | Mostly cfg swaps. Wording: "no NVIDIA GPU found" (`main.rs:430`, `preflop_memory.js:52` + its reason regex). |
| D3 | `multiway_api` engine auto/gpu/cpu | ❌ | XS | cfg swap; needs B. |
| D4 | Share pool `pool_solve` + `engine()` tag | ❌ | XS | Proposed tag `"metal"` (see Key facts). Needs upstream's view. |
| D5 | `solve-cli` (`run_gpu`, `solve_quiet`, batch, realization, grouped options), datagen, datagen3 | 🟡 | S | |
| D6 | `start.sh` (Darwin → `--features metal`), `tools/datagen/contribute.sh` | 🟡 | XS | |
| D7 | README / AGENTS / `docs/technical_reference.md`, CHANGELOG entry + version bump, `SERVER_LEVEL`/`NEEDS_SERVER_LEVEL` if UI strings change | ❌ | S | |
| D8 | CI: Linux `cargo check --features gpu` unchanged; optional macOS job for `--features metal` | ❌ | XS | Upstream's call. |
| D9 | Tests: port `tests/gpu.rs`, `tests/preflop_gpu.rs`, `tests/river_oracle.rs` (upstream PR #217), Metal unit equivalence tests, `metal_bench.rs` | ✅ | M | Gate on `metal` + macOS. |

## Proposed order

Each step is one or more local commits with Metal-vs-CPU tests; CUDA must
still `cargo check -p solver --features gpu` after every commit.

1. **Foundation** — D1, D6, shared-host refactors (plan/arena/estimates behind
   both backends), stub Metal types that return `Err` everywhere. Server,
   `solve-cli`, `start.sh` build with `--features metal` and fall back to CPU.
2. **Postflop core** — A1–A7, A9–A11, A14 (describe/vram), A12 constructors
   with resident layout only; port `tests/gpu.rs` + river oracle. HU live
   solves, reports, share pool and `solve-cli` run on Metal.
3. **Postflop options & budgets** — A12 `with_options`/`new_auto`, A13, A14
   estimates.
4. **Fits and trust-the-read** — A16, A15 (port `gpu_fit.rs`, `gpu_rnr.rs`).
5. **Part at a time** — A17 turn-grouped sweeps.
6. **Preflop core** — C1–C4, C15 (normal plan only), C18; port
   `tests/preflop_gpu.rs` HU + legacy-product cases.
7. **Preflop overrides** — C9 (profile exploit / hero / locks).
8. **Preflop multiway & modes** — C8, C7, C5, C6, C10, C11, C14, C12, C13.
9. **Preflop large game** — C17.
10. **Multiway 3-player** — B1–B6.
11. **Perf** — A21 fork speedups, then C16 throughput variants if measured
    worthwhile; record Metal vs CPU timings.
12. **Docs/packaging** — D2–D5 wording, D7, D8; final matrix update.

Steps 6–9 can run ahead of 3–5 if the profile-exploit workflow (C9) is the
priority: it needs C1–C4 + C8 first, since 6-max profile spots hit 3+-live
terminals.

## Verification plan

- Equivalence vs CPU with tolerances, as fork master's `tests/gpu.rs` /
  `tests/preflop_gpu.rs` (exploitability within 0.02 % pot, decisive-entry
  agreement, per-seat gap/EV within 0.02 bb) and upstream's own CUDA tests
  (`gpu_fit.rs`, `gpu_rnr.rs`, `preflop_gpu_rnr.rs`, `preflop_throughput.rs`,
  `multiway/gpu.rs` ignored tests, `large_game/tests.rs`).
- River LP oracle (`tests/river_oracle.rs`) for the postflop core.
- `cargo test -p solver` (CPU) green and `cargo check -p solver --features gpu`
  after every commit.

## Timings

To be filled in as capabilities land (reference: fork master, 40-core M3 Max,
`bench_spot.json` 1.25M nodes: 74 ms/iteration Metal vs ~490 ms CPU 8-thread
f32).
