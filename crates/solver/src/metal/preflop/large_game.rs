//! Large-game mode on Metal, as `preflop/gpu/large_game.rs`: the normal
//! plan's kernels, run over the tree one part at a time, for games whose
//! per-node tables do not fit the device at once.
//!
//! The cut, the sizing figures and the order of work are the CUDA engine's
//! host code (`preflop/gpu/large_plan.rs`), mounted verbatim; this file holds
//! the launches, with the same arguments, grids and order as the CUDA ones.
//! A CUDA slice of a table is the same buffer bound at that element's offset,
//! and CUDA's device-to-device copies are the `pf_copy` kernel. Every launch
//! of a pass is recorded into the caller's command buffer (one per iteration
//! or evaluation), as the normal plan's are.
use super::large_plan::*;
use super::*;

/// The steps of `run_sweep` / `run_evaluation`, recorded into `rec`.
struct OnDevice<'a, 'r> {
    gpu: &'a PreflopGpu,
    rec: &'a mut Rec<'r>,
    /// The evaluation's kept roots; a learning pass has none.
    stash: Option<&'a DBuf>,
}

impl Steps for OnDevice<'_, '_> {
    fn init_root(&mut self) -> Result<(), String> {
        self.gpu.lg_init_root(self.rec)
    }
    fn down(&mut self, start: u32, count: u32, mode: i32) -> Result<(), String> {
        self.gpu.lg_down(self.rec, start, count, mode)
    }
    fn mass(&mut self, first: usize, count: usize) -> Result<(), String> {
        self.gpu.lg_mass(self.rec, first, count)
    }
    fn eq_cache(&mut self, chunk: &Chunk, which: usize) -> Result<(), String> {
        self.gpu.lg_eq_cache(self.rec, &chunk.eq, which)
    }
    fn terminals(&mut self, chunk: &Chunk, p: i32, gate: i32) -> Result<(), String> {
        self.gpu.lg_terminals(self.rec, chunk, p, gate)
    }
    fn up(&mut self, start: u32, count: u32, p: i32, mode: i32) -> Result<(), String> {
        self.gpu.lg_up(self.rec, start, count, p, mode)
    }
    fn keep_roots(&mut self, plan: &Plan, chunk: &Chunk, seat_pass: usize) -> Result<(), String> {
        let stash = self
            .stash
            .ok_or_else(|| "no stash in a learning pass".to_string())?;
        self.gpu.lg_stash(
            self.rec,
            stash,
            plan,
            chunk.frontier.0 as usize,
            chunk.frontier.1 as usize,
            seat_pass,
            false,
        )
    }
    fn restore_roots(&mut self, plan: &Plan, seat_pass: usize) -> Result<(), String> {
        let stash = self
            .stash
            .ok_or_else(|| "no stash in a learning pass".to_string())?;
        self.gpu.lg_stash(
            self.rec,
            stash,
            plan,
            plan.frontier.0 as usize,
            plan.frontier.1 as usize,
            seat_pass,
            true,
        )
    }
    fn root_copy(&mut self, seat_pass: usize) -> Result<(), String> {
        self.gpu.lg_root_copy(self.rec, seat_pass)
    }
}

/// What a large-game engine keeps beside the normal plan's buffers.
pub(super) struct Device {
    /// The cut: spans, per-part ranges and slot-table offsets. Its big
    /// tables were moved to the device by the constructor.
    pub(super) plan: Plan,
    pub(super) fit: Fit,
    /// The parts' root values per evaluation pass: [2 x seat + pass][root][class].
    d_stash: DBuf,
}

impl Device {
    pub(super) fn new(gpu: &PreflopGpu, selected: Selected) -> Self {
        let roots = (selected.plan.frontier.1 as usize).max(1);
        let d_stash = dzero(&gpu._device, 2 * gpu.np as usize * roots * NUM_CLASSES * 4);
        Self {
            plan: selected.plan,
            fit: selected.fit,
            d_stash,
        }
    }
}

/// `pf_copy` of `n` floats (CUDA's memcpy_dtod).
fn copy(
    gpu: &PreflopGpu,
    rec: &mut Rec,
    src: &DBuf,
    src_at: usize,
    dst: &DBuf,
    dst_at: usize,
    n: usize,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let groups = n.div_ceil(192).min(65_535) as u64;
    go(rec, &gpu.k.copy, (groups, 1, 1), 192, |a| {
        a.b_at(src, src_at).b_at(dst, dst_at).v(n as u32);
    })
}

impl PreflopGpu {
    /// Large-game mode for a game the normal plan cannot hold in
    /// `budget_mb`: the same kernels, the tree worked through in parts.
    pub fn new_large(s: &PreflopSolver, budget_mb: u64) -> Result<Self, String> {
        Self::new_large_with(s, budget_mb, None, None)
    }

    /// `parts` pins the cut and `forced` the multiway batch and heads-up
    /// cache choice, so a test can compare with a normal plan of the same.
    pub(super) fn new_large_with(
        s: &PreflopSolver,
        budget_mb: u64,
        parts: Option<usize>,
        forced: Option<(usize, bool)>,
    ) -> Result<Self, String> {
        supported(s)?;
        let lists = Lists::build(s)?;
        let (plan, fit) = match parts {
            Some(parts) => {
                let plan = Plan::build(s, &lists, parts)?;
                let budget = (budget_mb as usize).saturating_mul(1_000_000);
                let fit = plan.fit(s, &lists, budget, forced)?.ok_or_else(|| {
                    format!("large-game mode in {parts} parts does not fit {budget_mb} MB")
                })?;
                (plan, fit)
            }
            None => choose(s, &lists, budget_mb)?,
        };
        println!(
            "preflop gpu: large-game mode, tree in {} parts (largest {} of {} nodes), {}-sample multiway batches, HU cache {}, ~{:.0} MB VRAM",
            plan.chunks.len(), plan.chunks.iter().map(|c| c.nodes).max().unwrap_or(0), s.nodes.len(),
            fit.batch, fit.eq_cache, fit.need_bytes as f64 / 1e6
        );
        Self::construct(
            s,
            budget_mb,
            true,
            false,
            Some(Selected { plan, fit, lists }),
        )
    }

    /// Large-game mode with the cut, the multiway batch and the heads-up
    /// cache choice pinned (benchmarks; like-for-like checks against a
    /// normal plan, whose choices `layout` reports).
    pub fn new_large_pinned(
        s: &PreflopSolver,
        budget_mb: u64,
        parts: Option<usize>,
        pinned: Option<(usize, bool)>,
    ) -> Result<Self, String> {
        Self::new_large_with(s, budget_mb, parts, pinned)
    }

    /// Samples per multiway CDF batch and whether the heads-up equity cache
    /// is on: the two choices that set the rounding of a solve.
    pub fn layout(&self) -> (usize, bool) {
        (self.mw_batch as usize, self.use_eq_cache != 0)
    }

    /// Some when this engine runs in large-game mode.
    pub fn large_game(&self) -> Option<LargeGameInfo> {
        self.large.as_ref().map(|l| LargeGameInfo {
            parts: l.plan.parts,
            chunks: l.plan.chunks.len(),
            multiway_batch: l.fit.batch,
            hu_equity_cache: l.fit.eq_cache,
            need_mb: l.fit.need_bytes as f64 / 1e6,
        })
    }

    /// One full pass for traverser `p`, as `sweep`: the top's reaches, then
    /// each part down, priced and back up, then the top's values.
    pub(super) fn large_sweep(
        &self,
        rec: &mut Rec,
        large: &Device,
        p: i32,
        mode: i32,
    ) -> Result<(), String> {
        let np = self.np as usize;
        run_sweep(
            &large.plan,
            &mut OnDevice {
                gpu: self,
                rec,
                stash: None,
            },
            np,
            p,
            mode,
        )
    }

    /// `queue_evaluation` in parts. Reaches of the average strategy are
    /// built once per part; every seat's best response and average values
    /// run on them, and the part's root values wait in the stash until the
    /// top is finished per seat and pass.
    pub(super) fn large_queue_evaluation(
        &self,
        rec: &mut Rec,
        large: &Device,
    ) -> Result<(), String> {
        let np = self.np as usize;
        let best: Vec<i32> = (0..np)
            .map(|p| if self.constrained_br[p] { 3 } else { 2 })
            .collect();
        run_evaluation(
            &large.plan,
            &mut OnDevice {
                gpu: self,
                rec,
                stash: Some(&large.d_stash),
            },
            np,
            &best,
        )
    }

    /// Keep (or put back) the values of `count` part roots from value slot
    /// `first`, for one seat's evaluation pass.
    #[allow(clippy::too_many_arguments)]
    fn lg_stash(
        &self,
        rec: &mut Rec,
        stash: &DBuf,
        plan: &Plan,
        first: usize,
        count: usize,
        seat_pass: usize,
        restore: bool,
    ) -> Result<(), String> {
        let nc = NUM_CLASSES;
        let (roots_at, roots) = (plan.frontier.0 as usize, plan.frontier.1 as usize);
        let at = (seat_pass * roots + (first - roots_at)) * nc;
        if restore {
            copy(self, rec, stash, at, &self.d_val, first * nc, count * nc)
        } else {
            copy(self, rec, &self.d_val, first * nc, stash, at, count * nc)
        }
    }

    fn lg_root_copy(&self, rec: &mut Rec, seat_pass: usize) -> Result<(), String> {
        let nc = NUM_CLASSES;
        copy(
            self,
            rec,
            &self.d_val,
            0,
            &self.d_eval_roots,
            seat_pass * nc,
            nc,
        )
    }

    fn lg_init_root(&self, rec: &mut Rec) -> Result<(), String> {
        let (grid, width) = cfg(4);
        go(rec, &self.k.init, grid, width, |a| {
            a.b(&self.d_cprob).b(&self.d_reach).v(self.np);
        })
    }

    /// `down` for one level span.
    fn lg_down(&self, rec: &mut Rec, start: u32, count: u32, mode: i32) -> Result<(), String> {
        if count == 0 {
            return Ok(());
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
                .v(self.np)
                .v(mode);
        })
    }

    /// Reach totals (and the blockers' rank masses) of `count` blocks from
    /// `first`: the top's once per pass, a part's after its down sweep.
    fn lg_mass(&self, rec: &mut Rec, first: usize, count: usize) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let nc = NUM_CLASSES;
        let (grid, _) = cfg(count as u32);
        go(rec, &self.k.reach_mass, grid, 128, |a| {
            a.b_at(&self.d_reach, first * nc)
                .b_at(&self.d_reach_mass, first);
        })?;
        if let Some(r) = &self.removal {
            let blocks = count as u32;
            go(
                rec,
                &r.k_rank_mass,
                (blocks.div_ceil(256) as u64, 1, 1),
                256,
                |a| {
                    a.b_at(&self.d_reach, first * nc)
                        .v(blocks)
                        .b_at(&r.d_rank_mass, first * 13);
                },
            )?;
        }
        Ok(())
    }

    /// `refresh_eq_cache` for one part's slots.
    fn lg_eq_cache(&self, rec: &mut Rec, t: &Tables, which: usize) -> Result<(), String> {
        if self.use_eq_cache == 0 {
            return Ok(());
        }
        let (start, count) = t.spans[which];
        if count == 0 {
            return Ok(());
        }
        let nc = NUM_CLASSES;
        let stride = t.union * nc;
        for channel in 0..self.eq_channels {
            let at = channel * nc * nc;
            let tables = self.removal.as_ref().map_or(&self.d_eq, |r| &r.d_eq_w);
            let (grid, width) = cfg(count);
            go(rec, &self.k.equities, grid, width, |a| {
                a.b_at(&self.d_eq_work, t.work_at)
                    .v(start)
                    .b_at(&self.d_eq_blocks, t.blocks_at)
                    .b_at(tables, at)
                    .b(&self.d_reach)
                    .b(&self.d_reach_mass)
                    .b_at(&self.d_eq_cache, channel * stride);
            })?;
        }
        Ok(())
    }

    /// `terminals_masked` for one part's terminals, in the same order:
    /// plain, blockers' heads-up, learned flop, multiway, blockers' rescale.
    fn lg_terminals(&self, rec: &mut Rec, chunk: &Chunk, p: i32, gate: i32) -> Result<(), String> {
        let nc = NUM_CLASSES;
        let (t0, tn) = (chunk.terms.0 as usize, chunk.terms.1 as usize);
        if tn == 0 {
            return Ok(());
        }
        let tcount = tn as i32;
        let np = self.np;
        let eq_slots_at = chunk.eq.slots_at;
        let stride = (chunk.eq.union * nc) as u64;
        let (grid, width) = cfg(tn as u32);
        go(rec, &self.k.terminal, grid, width, |a| {
            a.b_at(&self.d_terms, t0)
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
                .b_at(&self.d_eq_slots, eq_slots_at)
                .b(&self.d_eq_cache)
                .v(self.use_eq_cache)
                .v(stride)
                .v(self.use_multiway)
                .b(&self.d_val_slot)
                .b(&self.d_val);
        })?;
        if let Some(r) = &self.removal {
            let (h0, hn) = (chunk.hu.0 as usize, chunk.hu.1 as usize);
            if hn > 0 {
                let count = hn as i32;
                go(rec, &r.k_heads_up, (hn as u64, 1, 1), 192, |a| {
                    a.b_at(&r.d_hu_terms, h0)
                        .v(count)
                        .v(p)
                        .v(np)
                        .b(&self.d_live)
                        .b(&self.d_pots)
                        .b(&self.d_inv)
                        .b(&self.d_rw)
                        .b(&self.d_potg)
                        .b(&self.d_calib)
                        .b(&self.d_cbase)
                        .v(self.clip_lo)
                        .v(self.clip_hi)
                        .b(&r.d_eq_w)
                        .b(&self.d_reach_src)
                        .b(&self.d_reach)
                        .b(&self.d_reach_mass)
                        .b(&r.d_rank_mass)
                        .b_at(&self.d_eq_slots, eq_slots_at)
                        .b(&self.d_eq_cache)
                        .v(self.use_eq_cache)
                        .v(stride)
                        .b(&self.d_val_slot)
                        .b(&self.d_val);
                })?;
            }
        }
        let (l0, ln) = (chunk.leaf.0 as usize, chunk.leaf.1 as usize);
        if ln > 0 && self.leaf_nterms > 0 {
            let count = ln as u32;
            go(rec, &self.k.leaf_terminal, (count as u64, 1, 1), 192, |a| {
                a.b_at(&self.d_leaf_terms, l0)
                    .v(count)
                    .v(p)
                    .v(np)
                    .b_at(&self.d_leaf_seats, 2 * l0)
                    .b(&self.d_potg)
                    .b(&self.d_reach_src)
                    .b(&self.d_reach_mass)
                    .b_at(&self.d_leaf_corr, l0 * 2 * nc)
                    .b(&self.d_val_slot)
                    .b(&self.d_val);
            })?;
        }
        self.lg_multiway(rec, chunk, p, gate)?;
        if let Some(r) = &self.removal {
            go(rec, &r.k_scale, (tn as u64, 1, 1), 192, |a| {
                a.b_at(&self.d_terms, t0)
                    .v(tcount)
                    .v(p)
                    .v(np)
                    .b(&self.d_reach_src)
                    .b(&self.d_reach)
                    .b(&self.d_reach_mass)
                    .b(&r.d_rank_mass)
                    .b(&self.d_val_slot)
                    .b(&self.d_val);
            })?;
        }
        Ok(())
    }

    /// `multiway_terminals` (prepared, normalized path) for one part: its
    /// own CDF slots, built and read a sample batch at a time.
    fn lg_multiway(&self, rec: &mut Rec, chunk: &Chunk, p: i32, gate: i32) -> Result<(), String> {
        if self.use_multiway == 0 {
            return Ok(());
        }
        let t = &chunk.mw;
        let (work_start, work_count) = t.spans[p as usize];
        let (m0, mn) = (chunk.mw_terms.0 as usize, chunk.mw_terms.1);
        if work_count == 0 || mn == 0 {
            return Ok(());
        }
        let np = self.np;
        let slot_count = t.union as u32;
        let compact = t.compact as i32;
        let map_at = if t.compact { t.compact_at } else { 0 };
        let samples = super::super::multiway::SAMPLES as u32;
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
        go(
            rec,
            &self.k.multiway_prepare,
            (mn.div_ceil(256) as u64, 1, 1),
            256,
            |a| {
                a.b_at(&self.d_mw_terms, m0)
                    .v(mn)
                    .v(p)
                    .v(np)
                    .b(&self.d_live)
                    .b(&self.d_reach_src)
                    .b(&self.d_reach_mass)
                    .b_at(&self.d_mw_slots, t.slots_at)
                    .b(&self.d_mw_active)
                    .b(&self.d_mw_prob)
                    .v(gate);
            },
        )?;
        go(
            rec,
            &self.k.multiway_normalize,
            (work_count as u64, 1, 1),
            192,
            |a| {
                a.b_at(&self.d_mw_work, t.work_at)
                    .v(work_start)
                    .b_at(&self.d_mw_blocks, t.blocks_at)
                    .b(&self.d_reach)
                    .b(&self.d_reach_mass)
                    .b(&self.d_mw_active)
                    .v(gate)
                    .v(compact)
                    .b(&self.d_mw_normalized);
            },
        )?;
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
                    a.b_at(&self.d_mw_work, t.work_at)
                        .v(work_start)
                        .b_at(&self.d_mw_blocks, t.blocks_at)
                        .b(&self.d_mw_order)
                        .b(&self.d_mw_normalized)
                        .b(&self.d_reach_mass)
                        .b(&self.d_mw_active)
                        .v(gate)
                        .v(compact)
                        .b(&self.d_mw_cdf)
                        .v(sample_start)
                        .v(sample_count)
                        .v(self.mw_batch);
                },
            )?;
            let (grid, _) = cfg(mn);
            go(rec, &self.k.multiway_terminal, grid, 192, |a| {
                a.b_at(&self.d_mw_terms, m0)
                    .v(p)
                    .v(np)
                    .b(&self.d_live)
                    .b(&self.d_pots)
                    .b(&self.d_inv)
                    .b(&self.d_reach_src)
                    .b(&self.d_mw_prob)
                    .b_at(&self.d_mw_slots, t.slots_at)
                    .b_at(&self.d_mw_compact, map_at)
                    .v(slot_count)
                    .v(compact)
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
        Ok(())
    }

    /// `up` for one level span.
    fn lg_up(
        &self,
        rec: &mut Rec,
        start: u32,
        count: u32,
        p: i32,
        mode: i32,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let (grid, width) = cfg(count);
        go(rec, &self.k.up, grid, width, |a| {
            a.b(&self.d_act_nodes)
                .v(start as i32)
                .v(count as i32)
                .v(p)
                .v(self.np)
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
        })
    }
}
