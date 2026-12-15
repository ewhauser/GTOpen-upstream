//! ICM payoffs on Metal, as `preflop/gpu/icm.rs`: before each traverser's
//! terminal pass, `pf_icm_prepare` (icm.metal) rewrites that traverser's pot
//! amounts and investments so the chip-EV terminal kernels return ICM
//! values; see `IcmTables` in preflop/icm.rs for the model and the CPU
//! reference.
use super::*;

pub(super) struct IcmGpu {
    _pipelines: Arc<dev::Pipelines>,
    k_prepare: Kernel,
    count: u32,
    d_nodes: DBuf,
    d_kinds: DBuf,
    d_pot_start: DBuf,
    d_masks: DBuf,
    d_sp_base: DBuf,
    d_out_start: DBuf,
    d_winners: DBuf,
    d_values: DBuf,
    d_bal: DBuf,
    d_a_pot_start: DBuf,
    d_a_masks: DBuf,
    d_a_out_start: DBuf,
    d_a_winners: DBuf,
    d_a_values: DBuf,
    d_weight: DBuf,
    d_pot: DBuf,
    d_commit: DBuf,
    d_wins: DBuf,
}

impl IcmGpu {
    /// `sp_terms`/`sp_start` are the side-pot list as uploaded, so each
    /// side-pot terminal knows where its amounts start.
    pub(super) fn new(
        device: &Device,
        s: &PreflopSolver,
        sp_terms: &[u32],
        sp_start: &[u32],
        sp_count: usize,
    ) -> Result<Option<Self>, String> {
        let Some(tables) = s.icm.as_ref() else {
            return Ok(None);
        };
        let flat = tables
            .flat(s)
            .ok_or("an ICM terminal has more than eight pots")?;
        let mut sp_pos = std::collections::HashMap::new();
        for i in 0..sp_count {
            sp_pos.insert(sp_terms[i], sp_start[i]);
        }
        let mut sp_base = Vec::with_capacity(flat.nodes.len());
        for (t, &node) in flat.nodes.iter().enumerate() {
            sp_base.push(if flat.kinds[t] == 2 {
                *sp_pos
                    .get(&node)
                    .ok_or("side-pot terminal missing from the GPU side-pot list")?
            } else {
                0
            });
        }
        let pipelines = dev::pipelines(device, include_str!("icm.metal"), &["pf_icm_prepare"])?;
        let k_prepare = Kernel::new(&pipelines, "pf_icm_prepare", 128)?;
        // Threads 0..=8 and 32, 33 each work out one prize value.
        if k_prepare.width < 64 {
            return Err(format!(
                "metal: pf_icm_prepare needs 64 threads per threadgroup, the device allows {}",
                k_prepare.width
            ));
        }
        Ok(Some(Self {
            _pipelines: pipelines,
            k_prepare,
            count: flat.nodes.len() as u32,
            d_nodes: up_or(device, &flat.nodes, 0u32),
            d_kinds: up_or(device, &flat.kinds, 0i32),
            d_pot_start: dbuf(device, &flat.pot_start),
            d_masks: up_or(device, &flat.masks, 0u32),
            d_sp_base: up_or(device, &sp_base, 0u32),
            d_out_start: dbuf(device, &flat.out_start),
            d_winners: up_or(device, &flat.winners, 0u32),
            d_values: up_or(device, &flat.values, 0f32),
            d_bal: dbuf(device, &flat.bal),
            d_a_pot_start: dbuf(device, &flat.a_pot_start),
            d_a_masks: up_or(device, &flat.a_masks, 0u32),
            d_a_out_start: dbuf(device, &flat.a_out_start),
            d_a_winners: up_or(device, &flat.a_winners, 0u32),
            d_a_values: up_or(device, &flat.a_values, 0f32),
            d_weight: up_or(device, &flat.weight, 0f32),
            d_pot: up_or(device, &flat.pot, 0f32),
            d_commit: up_or(device, &flat.commit, 0f32),
            d_wins: up_or(device, &flat.wins, 0f32),
        }))
    }
}

impl PreflopGpu {
    /// Point traverser p's terminal money at its ICM coefficients.
    pub(super) fn icm_prepare(&self, rec: &mut Rec, p: i32) -> Result<(), String> {
        let Some(icm) = &self.icm else { return Ok(()) };
        if icm.count == 0 {
            return Ok(());
        }
        go(
            rec,
            &icm.k_prepare,
            (icm.count as u64, 1, 1),
            icm.k_prepare.width,
            |a| {
                a.v(icm.count)
                    .v(p)
                    .v(self.np)
                    .b(&icm.d_nodes)
                    .b(&icm.d_kinds)
                    .b(&icm.d_pot_start)
                    .b(&icm.d_masks)
                    .b(&icm.d_sp_base)
                    .b(&icm.d_out_start)
                    .b(&icm.d_winners)
                    .b(&icm.d_values)
                    .b(&icm.d_bal)
                    .b(&self.d_live)
                    .b(&self.d_reach_src)
                    .b(&self.d_reach)
                    .b(&self.d_reach_mass)
                    .b(&icm.d_a_pot_start)
                    .b(&icm.d_a_masks)
                    .b(&icm.d_a_out_start)
                    .b(&icm.d_a_winners)
                    .b(&icm.d_a_values)
                    .b(&icm.d_weight)
                    .b(&icm.d_pot)
                    .b(&icm.d_commit)
                    .b(&icm.d_wins)
                    .b(&self.d_pots)
                    .b(&self.d_potg)
                    .b(&self.d_inv)
                    .b(&self.d_sp_amount);
            },
        )
    }
}
