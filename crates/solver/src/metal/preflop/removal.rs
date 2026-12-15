//! Blockers (card removal) on Metal, as `preflop/gpu/removal.rs`: three
//! kernels around the ordinary terminal pass (removal.metal). The CPU
//! reference is `removal_terminal_value` in preflop/removal.rs.
use super::*;

pub(super) struct RemovalGpu {
    _pipelines: Arc<dev::Pipelines>,
    pub(super) k_rank_mass: Kernel,
    pub(super) k_heads_up: Kernel,
    pub(super) k_scale: Kernel,
    /// 13 per-rank masses per reach block.
    pub(super) d_rank_mass: DBuf,
    /// The equity tables (as `d_eq`), each entry times its removal weight.
    pub(super) d_eq_w: DBuf,
    /// Heads-up single-pot pot-share terminals.
    pub(super) d_hu_terms: DBuf,
    hu_count: u32,
}

impl RemovalGpu {
    /// `eq` is the host copy of the equity tables as uploaded to `d_eq`
    /// (channels x 169 x 169, opponent class major).
    pub(super) fn new(
        device: &Device,
        s: &PreflopSolver,
        reach_blocks: usize,
        eq: &[f32],
    ) -> Result<Option<Self>, String> {
        if !s.cfg.card_removal {
            return Ok(None);
        }
        let pipelines = dev::pipelines(
            device,
            include_str!("removal.metal"),
            &[
                "pf_removal_rank_mass",
                "pf_removal_heads_up",
                "pf_removal_scale",
            ],
        )?;
        let w = crate::preflop::removal::weights();
        let mut eq_w = eq.to_vec();
        for (k, value) in eq_w.iter_mut().enumerate() {
            let (j, h) = ((k / NUM_CLASSES) % NUM_CLASSES, k % NUM_CLASSES);
            *value *= w[h * NUM_CLASSES + j];
        }
        let mut hu = heads_up_terminals(s);
        let hu_count = hu.len() as u32;
        if hu.is_empty() {
            hu.push(0);
        }
        Ok(Some(Self {
            k_rank_mass: Kernel::new(&pipelines, "pf_removal_rank_mass", BLOCK)?,
            k_heads_up: Kernel::new(&pipelines, "pf_removal_heads_up", BLOCK)?,
            k_scale: Kernel::new(&pipelines, "pf_removal_scale", BLOCK)?,
            _pipelines: pipelines,
            d_rank_mass: dzero(device, reach_blocks * 13 * 4),
            d_eq_w: dbuf(device, &eq_w),
            d_hu_terms: dbuf(device, &hu),
            hu_count,
        }))
    }
}

impl PreflopGpu {
    /// Per-rank masses of the current reach, and the heads-up showdowns
    /// repriced against the conditioned opponent range. Runs right after
    /// pf_terminal, before the kernels that add to its values.
    pub(super) fn removal_heads_up(&self, rec: &mut Rec, p: i32) -> Result<(), String> {
        let Some(r) = &self.removal else {
            return Ok(());
        };
        let blocks = self.d_reach_mass.len_of::<f32>() as u32;
        go(
            rec,
            &r.k_rank_mass,
            (blocks.div_ceil(256) as u64, 1, 1),
            256,
            |a| {
                a.b(&self.d_reach).v(blocks).b(&r.d_rank_mass);
            },
        )?;
        if r.hu_count > 0 {
            let count = r.hu_count as i32;
            go(rec, &r.k_heads_up, (r.hu_count as u64, 1, 1), 192, |a| {
                a.b(&r.d_hu_terms)
                    .v(count)
                    .v(p)
                    .v(self.np)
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
                    .b(&self.d_eq_slots)
                    .b(&self.d_eq_cache)
                    .v(self.use_eq_cache)
                    .v(self.eq_cache_stride)
                    .b(&self.d_val_slot)
                    .b(&self.d_val);
            })?;
        }
        Ok(())
    }

    /// Rescale every terminal from the plain reach product to each class's
    /// own conditioned one. Runs after every other terminal kernel.
    pub(super) fn removal_scale(&self, rec: &mut Rec, p: i32) -> Result<(), String> {
        let Some(r) = &self.removal else {
            return Ok(());
        };
        let count = self.nterms as i32;
        go(rec, &r.k_scale, (self.nterms as u64, 1, 1), 192, |a| {
            a.b(&self.d_terms)
                .v(count)
                .v(p)
                .v(self.np)
                .b(&self.d_reach_src)
                .b(&self.d_reach)
                .b(&self.d_reach_mass)
                .b(&r.d_rank_mass)
                .b(&self.d_val_slot)
                .b(&self.d_val);
        })
    }
}
