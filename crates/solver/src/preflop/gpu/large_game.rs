//! Large-game mode: the normal plan's kernels, run over the tree one part at
//! a time, for games whose per-node tables do not fit the card at once.
//!
//! The plan, the sizing figures and the order of work are host code shared
//! with the Metal port (`large_plan.rs`); this file holds the CUDA launches.
use super::large_plan::*;
use super::*;

struct OnDevice<'a> {
    gpu: &'a mut PreflopGpu,
    /// The evaluation's kept roots; a learning pass has none.
    stash: Option<&'a mut CudaSlice<f32>>,
}

impl Steps for OnDevice<'_> {
    fn init_root(&mut self) -> Result<(), String> {
        self.gpu.lg_init_root()
    }
    fn down(&mut self, start: u32, count: u32, mode: i32) -> Result<(), String> {
        self.gpu.lg_down(start, count, mode)
    }
    fn mass(&mut self, first: usize, count: usize) -> Result<(), String> {
        self.gpu.lg_mass(first, count)
    }
    fn eq_cache(&mut self, chunk: &Chunk, which: usize) -> Result<(), String> {
        self.gpu.lg_eq_cache(&chunk.eq, which)
    }
    fn terminals(&mut self, chunk: &Chunk, p: i32, gate: i32) -> Result<(), String> {
        self.gpu.lg_terminals(chunk, p, gate)
    }
    fn up(&mut self, start: u32, count: u32, p: i32, mode: i32) -> Result<(), String> {
        self.gpu.lg_up(start, count, p, mode)
    }
    fn keep_roots(&mut self, plan: &Plan, chunk: &Chunk, seat_pass: usize) -> Result<(), String> {
        let stash = self
            .stash
            .as_deref_mut()
            .ok_or_else(|| "no stash in a learning pass".to_string())?;
        self.gpu.lg_stash(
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
            .as_deref_mut()
            .ok_or_else(|| "no stash in a learning pass".to_string())?;
        self.gpu.lg_stash(
            stash,
            plan,
            plan.frontier.0 as usize,
            plan.frontier.1 as usize,
            seat_pass,
            true,
        )
    }
    fn root_copy(&mut self, seat_pass: usize) -> Result<(), String> {
        self.gpu.lg_root_copy(seat_pass)
    }
}

// ---- device side -----------------------------------------------------------

/// What a large-game engine keeps beside the normal plan's buffers.
pub(super) struct Device {
    /// The cut: spans, per-part ranges and slot-table offsets. Its big
    /// tables were moved to the card by the constructor.
    pub(super) plan: Plan,
    pub(super) fit: Fit,
    /// The parts' root values per evaluation pass: [2 x seat + pass][root][class].
    d_stash: CudaSlice<f32>,
}

impl Device {
    pub(super) fn new(gpu: &PreflopGpu, selected: Selected) -> Result<Self, String> {
        let roots = (selected.plan.frontier.1 as usize).max(1);
        let d_stash = gpu
            .stream
            .alloc_zeros::<f32>(2 * gpu.np as usize * roots * NUM_CLASSES)
            .map_err(e)?;
        Ok(Self {
            plan: selected.plan,
            fit: selected.fit,
            d_stash,
        })
    }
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
            false,
            false,
            None,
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
    pub(super) fn large_sweep(&mut self, p: i32, mode: i32) -> Result<(), String> {
        let large = self
            .large
            .take()
            .ok_or_else(|| "large-game state missing".to_string())?;
        let result = self.large_sweep_with(&large, p, mode);
        self.large = Some(large);
        result
    }

    fn large_sweep_with(&mut self, large: &Device, p: i32, mode: i32) -> Result<(), String> {
        let np = self.np as usize;
        run_sweep(
            &large.plan,
            &mut OnDevice {
                gpu: self,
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
    pub(super) fn large_queue_evaluation(&mut self) -> Result<(), String> {
        let mut large = self
            .large
            .take()
            .ok_or_else(|| "large-game state missing".to_string())?;
        let result = self.large_evaluation_with(&mut large);
        self.large = Some(large);
        result
    }

    fn large_evaluation_with(&mut self, large: &mut Device) -> Result<(), String> {
        let np = self.np as usize;
        let best: Vec<i32> = (0..np)
            .map(|p| if self.constrained_br[p] { 3 } else { 2 })
            .collect();
        let Device { plan, d_stash, .. } = large;
        run_evaluation(
            plan,
            &mut OnDevice {
                gpu: self,
                stash: Some(d_stash),
            },
            np,
            &best,
        )
    }

    /// Keep (or put back) the values of `count` part roots from value slot
    /// `first`, for one seat's evaluation pass.
    fn lg_stash(
        &mut self,
        stash: &mut CudaSlice<f32>,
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
            let kept = stash.slice(at..at + count * nc);
            let mut values = self.d_val.slice_mut(first * nc..(first + count) * nc);
            self.stream.memcpy_dtod(&kept, &mut values).map_err(e)
        } else {
            let values = self.d_val.slice(first * nc..(first + count) * nc);
            let mut keep = stash.slice_mut(at..at + count * nc);
            self.stream.memcpy_dtod(&values, &mut keep).map_err(e)
        }
    }

    fn lg_root_copy(&mut self, seat_pass: usize) -> Result<(), String> {
        let nc = NUM_CLASSES;
        let root = self.d_val.slice(0..nc);
        let mut dst = self
            .d_eval_roots
            .slice_mut(seat_pass * nc..(seat_pass + 1) * nc);
        self.stream.memcpy_dtod(&root, &mut dst).map_err(e)
    }

    fn lg_init_root(&mut self) -> Result<(), String> {
        unsafe {
            self.stream
                .launch_builder(&self.f_init)
                .arg(&self.d_cprob)
                .arg(&mut self.d_reach)
                .arg(&self.np)
                .launch(Self::cfg(4))
                .map_err(e)?;
        }
        Ok(())
    }

    /// `down` for one level span.
    fn lg_down(&mut self, start: u32, count: u32, mode: i32) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let (start, count) = (start as i32, count as i32);
        unsafe {
            self.stream
                .launch_builder(&self.f_down)
                .arg(&self.d_act_nodes)
                .arg(&start)
                .arg(&count)
                .arg(&self.d_actor)
                .arg(&self.d_na)
                .arg(&self.d_off)
                .arg(&self.d_cstart)
                .arg(&self.d_children)
                .arg(&self.d_regrets)
                .arg(&self.d_strat)
                .arg(&self.d_src)
                .arg(&self.d_foff)
                .arg(&self.d_forced)
                .arg(&self.d_reach_src)
                .arg(&mut self.d_reach)
                .arg(&self.np)
                .arg(&mode)
                .launch(Self::cfg(count as u32))
                .map_err(e)?;
        }
        Ok(())
    }

    /// Reach totals (and the blockers' rank masses) of `count` blocks from
    /// `first`: the top's once per pass, a part's after its down sweep.
    fn lg_mass(&mut self, first: usize, count: usize) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let nc = NUM_CLASSES;
        let reach = self.d_reach.slice(first * nc..(first + count) * nc);
        let mut mass = self.d_reach_mass.slice_mut(first..first + count);
        unsafe {
            self.stream
                .launch_builder(&self.f_reach_mass)
                .arg(&reach)
                .arg(&mut mass)
                .launch(LaunchConfig {
                    block_dim: (128, 1, 1),
                    ..Self::cfg(count as u32)
                })
                .map_err(e)?;
            if let Some(r) = &mut self.removal {
                let blocks = count as u32;
                let mut rank = r.d_rank_mass.slice_mut(first * 13..(first + count) * 13);
                self.stream
                    .launch_builder(&r.f_rank_mass)
                    .arg(&reach)
                    .arg(&blocks)
                    .arg(&mut rank)
                    .launch(LaunchConfig {
                        grid_dim: (blocks.div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(e)?;
            }
        }
        Ok(())
    }

    /// `refresh_eq_cache` for one part's slots.
    fn lg_eq_cache(&mut self, t: &Tables, which: usize) -> Result<(), String> {
        if self.use_eq_cache == 0 {
            return Ok(());
        }
        let (start, count) = t.spans[which];
        if count == 0 {
            return Ok(());
        }
        let nc = NUM_CLASSES;
        let stride = t.union * nc;
        let work = self.d_eq_work.slice(t.work_at..t.work_at + t.work_len);
        let blocks = self.d_eq_blocks.slice(t.blocks_at..t.blocks_at + t.union);
        unsafe {
            for channel in 0..self.eq_channels {
                let at = channel * nc * nc;
                let tables = self.removal.as_ref().map_or(&self.d_eq, |r| &r.d_eq_w);
                let table = tables.slice(at..at + nc * nc);
                let mut cache = self
                    .d_eq_cache
                    .slice_mut(channel * stride..(channel + 1) * stride);
                self.stream
                    .launch_builder(&self.f_equities)
                    .arg(&work)
                    .arg(&start)
                    .arg(&blocks)
                    .arg(&table)
                    .arg(&self.d_reach)
                    .arg(&self.d_reach_mass)
                    .arg(&mut cache)
                    .launch(Self::cfg(count))
                    .map_err(e)?;
            }
        }
        Ok(())
    }

    /// `terminals_masked` for one part's terminals, in the same order:
    /// plain, blockers' heads-up, learned flop, multiway, blockers' rescale.
    fn lg_terminals(&mut self, chunk: &Chunk, p: i32, gate: i32) -> Result<(), String> {
        let nc = NUM_CLASSES;
        let (t0, tn) = (chunk.terms.0 as usize, chunk.terms.1 as usize);
        if tn == 0 {
            return Ok(());
        }
        let terms = self.d_terms.slice(t0..t0 + tn);
        let tcount = tn as i32;
        let eq_slots = self
            .d_eq_slots
            .slice(chunk.eq.slots_at..chunk.eq.slots_at + chunk.eq.nblocks);
        let stride = (chunk.eq.union * nc) as u64;
        unsafe {
            self.stream
                .launch_builder(&self.f_terminal)
                .arg(&terms)
                .arg(&tcount)
                .arg(&p)
                .arg(&self.np)
                .arg(&self.d_kind)
                .arg(&self.d_live)
                .arg(&self.d_winner)
                .arg(&self.d_potf)
                .arg(&self.d_pots)
                .arg(&self.d_inv)
                .arg(&self.d_rw)
                .arg(&self.d_potg)
                .arg(&self.d_calib)
                .arg(&self.d_cbase)
                .arg(&self.clip_lo)
                .arg(&self.clip_hi)
                .arg(&self.d_eq)
                .arg(&self.d_reach_src)
                .arg(&self.d_reach)
                .arg(&self.d_reach_mass)
                .arg(&eq_slots)
                .arg(&self.d_eq_cache)
                .arg(&self.use_eq_cache)
                .arg(&stride)
                .arg(&self.use_multiway)
                .arg(&self.d_val_slot)
                .arg(&mut self.d_val)
                .launch(Self::cfg(tn as u32))
                .map_err(e)?;
            if let Some(r) = &self.removal {
                let (h0, hn) = (chunk.hu.0 as usize, chunk.hu.1 as usize);
                if hn > 0 {
                    let hu = r.d_hu_terms.slice(h0..h0 + hn);
                    let count = hn as i32;
                    self.stream
                        .launch_builder(&r.f_heads_up)
                        .arg(&hu)
                        .arg(&count)
                        .arg(&p)
                        .arg(&self.np)
                        .arg(&self.d_live)
                        .arg(&self.d_pots)
                        .arg(&self.d_inv)
                        .arg(&self.d_rw)
                        .arg(&self.d_potg)
                        .arg(&self.d_calib)
                        .arg(&self.d_cbase)
                        .arg(&self.clip_lo)
                        .arg(&self.clip_hi)
                        .arg(&r.d_eq_w)
                        .arg(&self.d_reach_src)
                        .arg(&self.d_reach)
                        .arg(&self.d_reach_mass)
                        .arg(&r.d_rank_mass)
                        .arg(&eq_slots)
                        .arg(&self.d_eq_cache)
                        .arg(&self.use_eq_cache)
                        .arg(&stride)
                        .arg(&self.d_val_slot)
                        .arg(&mut self.d_val)
                        .launch(LaunchConfig {
                            grid_dim: (hn as u32, 1, 1),
                            block_dim: (192, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .map_err(e)?;
                }
            }
            let (l0, ln) = (chunk.leaf.0 as usize, chunk.leaf.1 as usize);
            if ln > 0 && self.leaf_nterms > 0 {
                let leaves = self.d_leaf_terms.slice(l0..l0 + ln);
                let seats = self.d_leaf_seats.slice(2 * l0..2 * (l0 + ln));
                let corr = self.d_leaf_corr.slice(l0 * 2 * nc..(l0 + ln) * 2 * nc);
                let count = ln as u32;
                self.stream
                    .launch_builder(&self.f_leaf_terminal)
                    .arg(&leaves)
                    .arg(&count)
                    .arg(&p)
                    .arg(&self.np)
                    .arg(&seats)
                    .arg(&self.d_potg)
                    .arg(&self.d_reach_src)
                    .arg(&self.d_reach_mass)
                    .arg(&corr)
                    .arg(&self.d_val_slot)
                    .arg(&mut self.d_val)
                    .launch(LaunchConfig {
                        grid_dim: (count, 1, 1),
                        block_dim: (192, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(e)?;
            }
        }
        self.lg_multiway(chunk, p, gate)?;
        if let Some(r) = &self.removal {
            let terms = self.d_terms.slice(t0..t0 + tn);
            unsafe {
                self.stream
                    .launch_builder(&r.f_scale)
                    .arg(&terms)
                    .arg(&tcount)
                    .arg(&p)
                    .arg(&self.np)
                    .arg(&self.d_reach_src)
                    .arg(&self.d_reach)
                    .arg(&self.d_reach_mass)
                    .arg(&r.d_rank_mass)
                    .arg(&self.d_val_slot)
                    .arg(&mut self.d_val)
                    .launch(LaunchConfig {
                        grid_dim: (tn as u32, 1, 1),
                        block_dim: (192, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(e)?;
            }
        }
        Ok(())
    }

    /// `multiway_terminals` (prepared, normalized path) for one part: its
    /// own CDF slots, built and read a sample batch at a time.
    fn lg_multiway(&mut self, chunk: &Chunk, p: i32, gate: i32) -> Result<(), String> {
        if self.use_multiway == 0 {
            return Ok(());
        }
        let t = &chunk.mw;
        let (work_start, work_count) = t.spans[p as usize];
        let (m0, mn) = (chunk.mw_terms.0 as usize, chunk.mw_terms.1);
        if work_count == 0 || mn == 0 {
            return Ok(());
        }
        let slot_count = t.union as u32;
        let compact = t.compact as i32;
        let work = self.d_mw_work.slice(t.work_at..t.work_at + t.work_len);
        let blocks = self.d_mw_blocks.slice(t.blocks_at..t.blocks_at + t.union);
        let slots = self.d_mw_slots.slice(t.slots_at..t.slots_at + t.nblocks);
        let map = if t.compact {
            self.d_mw_compact
                .slice(t.compact_at..t.compact_at + t.compact_len)
        } else {
            self.d_mw_compact.slice(0..1)
        };
        let terms = self.d_mw_terms.slice(m0..m0 + mn as usize);
        let samples = super::super::multiway::SAMPLES as u32;
        unsafe {
            if gate != 0 {
                self.stream
                    .launch_builder(&self.f_multiway_clear_active)
                    .arg(&mut self.d_mw_active)
                    .arg(&slot_count)
                    .launch(LaunchConfig {
                        grid_dim: (slot_count.div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(e)?;
            }
            self.stream
                .launch_builder(&self.f_multiway_prepare)
                .arg(&terms)
                .arg(&mn)
                .arg(&p)
                .arg(&self.np)
                .arg(&self.d_live)
                .arg(&self.d_reach_src)
                .arg(&self.d_reach_mass)
                .arg(&slots)
                .arg(&mut self.d_mw_active)
                .arg(&mut self.d_mw_prob)
                .arg(&gate)
                .launch(LaunchConfig {
                    grid_dim: (mn.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(e)?;
            self.stream
                .launch_builder(&self.f_multiway_normalize)
                .arg(&work)
                .arg(&work_start)
                .arg(&blocks)
                .arg(&self.d_reach)
                .arg(&self.d_reach_mass)
                .arg(&self.d_mw_active)
                .arg(&gate)
                .arg(&compact)
                .arg(&mut self.d_mw_normalized)
                .launch(LaunchConfig {
                    grid_dim: (work_count, 1, 1),
                    block_dim: (192, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(e)?;
            for sample_start in (0..samples).step_by(self.mw_batch as usize) {
                let sample_count = self.mw_batch.min(samples - sample_start);
                self.stream
                    .launch_builder(&self.f_multiway_cdf)
                    .arg(&work)
                    .arg(&work_start)
                    .arg(&blocks)
                    .arg(&self.d_mw_order)
                    .arg(&self.d_mw_normalized)
                    .arg(&self.d_reach_mass)
                    .arg(&self.d_mw_active)
                    .arg(&gate)
                    .arg(&compact)
                    .arg(&mut self.d_mw_cdf)
                    .arg(&sample_start)
                    .arg(&sample_count)
                    .arg(&self.mw_batch)
                    .launch(LaunchConfig {
                        grid_dim: (work_count, sample_count.div_ceil(4), 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(e)?;
                self.stream
                    .launch_builder(&self.f_multiway_terminal)
                    .arg(&terms)
                    .arg(&p)
                    .arg(&self.np)
                    .arg(&self.d_live)
                    .arg(&self.d_pots)
                    .arg(&self.d_inv)
                    .arg(&self.d_reach_src)
                    .arg(&self.d_mw_prob)
                    .arg(&slots)
                    .arg(&map)
                    .arg(&slot_count)
                    .arg(&compact)
                    .arg(&self.d_mw_cdf)
                    .arg(&self.d_mw_lower)
                    .arg(&self.d_mw_upper)
                    .arg(&sample_start)
                    .arg(&sample_count)
                    .arg(&self.mw_batch)
                    .arg(&samples)
                    .arg(&self.d_val_slot)
                    .arg(&mut self.d_val)
                    .launch(LaunchConfig {
                        block_dim: (192, 1, 1),
                        ..Self::cfg(mn)
                    })
                    .map_err(e)?;
            }
        }
        Ok(())
    }

    /// `up` for one level span.
    fn lg_up(&mut self, start: u32, count: u32, p: i32, mode: i32) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let (start, count) = (start as i32, count as i32);
        unsafe {
            self.stream
                .launch_builder(&self.f_up)
                .arg(&self.d_act_nodes)
                .arg(&start)
                .arg(&count)
                .arg(&p)
                .arg(&self.np)
                .arg(&mode)
                .arg(&self.d_actor)
                .arg(&self.d_na)
                .arg(&self.d_off)
                .arg(&self.d_cstart)
                .arg(&self.d_children)
                .arg(&self.d_src)
                .arg(&self.d_foff)
                .arg(&self.d_forced)
                .arg(&self.d_reach_src)
                .arg(&self.d_reach)
                .arg(&mut self.d_regrets)
                .arg(&mut self.d_strat)
                .arg(&self.d_val_slot)
                .arg(&mut self.d_val)
                .launch(Self::cfg(count as u32))
                .map_err(e)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
