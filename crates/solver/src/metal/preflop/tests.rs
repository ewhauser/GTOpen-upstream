//! Metal-side checks of the preflop engine's internals: the shaders compile,
//! and the behavioural tests of the CUDA engine's `mod tests` that drive
//! its kernels directly.
use super::*;

#[test]
fn shaders_compile() {
    let device = dev::device().unwrap();
    dev::pipelines(&device, include_str!("kernels.metal"), &KERNELS).unwrap();
    dev::pipelines(&device, include_str!("icm.metal"), &["pf_icm_prepare"]).unwrap();
    dev::pipelines(
        &device,
        include_str!("removal.metal"),
        &[
            "pf_removal_rank_mass",
            "pf_removal_heads_up",
            "pf_removal_scale",
        ],
    )
    .unwrap();
    dev::pipelines(&device, include_str!("rnr.metal"), &["pf_rnr_mix"]).unwrap();
}

/// Test hooks: each runs its pass in its own command buffer and waits.
impl PreflopGpu {
    pub(super) fn read_u32(&self, b: &DBuf) -> Vec<u32> {
        // SAFETY: every hook waits for its GPU work.
        unsafe { b.host::<u32>() }.to_vec()
    }

    pub(super) fn read_f32(&self, b: &DBuf) -> Vec<f32> {
        // SAFETY: every hook waits for its GPU work.
        unsafe { b.host::<f32>() }.to_vec()
    }

    pub(super) fn down_now(&self, mode: i32, p: i32) {
        let mut rec = self.rec();
        self.down(&mut rec, mode, p).unwrap();
        rec.finish().unwrap();
    }

    pub(super) fn terminals_now(&self, p: i32) {
        let mut rec = self.rec();
        self.terminals(&mut rec, p).unwrap();
        rec.finish().unwrap();
    }

    pub(super) fn refresh_now(&self, which: usize) {
        let mut rec = self.rec();
        self.refresh_eq_cache(&mut rec, which).unwrap();
        rec.finish().unwrap();
    }

    /// Replace the reach table and recompute its totals.
    pub(super) fn set_reach(&mut self, reaches: &[f32]) {
        dev::write(&self.d_reach, reaches);
        let mut rec = self.rec();
        self.reach_mass(&mut rec).unwrap();
        rec.finish().unwrap();
    }

    pub(super) fn reach_mass_now(&self) {
        let mut rec = self.rec();
        self.reach_mass(&mut rec).unwrap();
        rec.finish().unwrap();
    }

    /// pf_reach_mass over an arbitrary input (16 blocks).
    pub(super) fn reach_mass_of(&self, input: &DBuf, output: &DBuf) {
        let blocks = output.len_of::<f32>() as u32;
        let mut rec = self.rec();
        let (grid, _) = cfg(blocks);
        go(&mut rec, &self.k.reach_mass, grid, 128, |a| {
            a.b(input).b(output);
        })
        .unwrap();
        rec.finish().unwrap();
    }

    pub(super) fn terminals_masked_now(&self, p: i32, gate: i32) {
        let mut rec = self.rec();
        self.terminals_masked(&mut rec, p, gate).unwrap();
        rec.finish().unwrap();
    }

    pub(super) fn sweep_now(&self, p: i32, mode: i32) {
        let mut rec = self.rec();
        self.sweep(&mut rec, p, mode).unwrap();
        rec.finish().unwrap();
    }
}
