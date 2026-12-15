//! Apple Metal engine (feature `metal`, macOS). Mounted as `crate::gpu` so
//! callers use the same paths as the CUDA engine; the plan and the layout /
//! memory accounting are the CUDA engine's own host code, shared verbatim.
//!
//! What is not ported yet returns `Err` from the constructor (or from the
//! update that would need it), exactly like a CUDA card that is too small, so
//! every caller's existing CPU fallback takes over. `docs/metal-parity.md`
//! tracks which capabilities run on Metal.

#[path = "../gpu/layout.rs"]
mod layout;
#[path = "../gpu/plan.rs"]
pub mod plan;

pub(crate) mod device;

pub use layout::{
    estimate_hu_bytes, estimate_hu_layout, estimate_low_memory_bytes, HuGpuBytes, HuGpuEstimate,
    HuGpuOptions, Profile, KERNEL_NAMES,
};

use crate::cfr::{Algorithm, Solver};

/// Heads-up postflop solver on the GPU. Not ported to Metal yet: every
/// constructor returns `Err` and callers solve on the CPU.
pub struct GpuSolver {
    pub iteration: u32,
    pub algo: Algorithm,
    groups: Vec<Vec<u8>>,
}

fn unsupported<T>() -> Result<T, String> {
    Err("metal: the heads-up GPU solver is not ported to Metal yet".into())
}

impl GpuSolver {
    pub fn new(solver: &Solver) -> Result<GpuSolver, String> {
        Self::new_with_budget(solver, u64::MAX)
    }

    pub fn new_with_budget(_solver: &Solver, _budget_bytes: u64) -> Result<GpuSolver, String> {
        unsupported()
    }

    pub fn with_options(_solver: &Solver, _o: &HuGpuOptions) -> Result<GpuSolver, String> {
        unsupported()
    }

    pub fn new_auto(solver: &Solver, budget_bytes: u64) -> Result<GpuSolver, String> {
        Self::new_with_budget(solver, budget_bytes)
    }

    pub fn iterate(&mut self) -> Result<(), String> {
        unsupported()
    }

    pub fn iterate_profiled(&mut self) -> Result<Profile, String> {
        unsupported()
    }

    pub fn exploitability(&mut self, _solver: &Solver) -> Result<f64, String> {
        unsupported()
    }

    pub fn trust_readout(&mut self, _solver: &Solver) -> Result<crate::rnr::TrustReadout, String> {
        unsupported()
    }

    pub fn update_fits(&mut self, _solver: &Solver, _fresh: &[u32]) -> Result<(), String> {
        unsupported()
    }

    pub fn download_fits(&mut self, _solver: &mut Solver) -> Result<(), String> {
        unsupported()
    }

    pub fn sync_fit_lines(&mut self, _solver: &mut Solver) -> Result<(), String> {
        unsupported()
    }

    pub fn sync_to_cpu(&mut self, _solver: &mut Solver) -> Result<(), String> {
        unsupported()
    }

    pub fn sync_strategy(&mut self, _solver: &mut Solver) -> Result<(), String> {
        unsupported()
    }

    pub fn synchronize(&self) -> Result<(), String> {
        unsupported()
    }

    pub fn device_bytes(&self) -> HuGpuBytes {
        HuGpuBytes::default()
    }

    pub fn describe(&self) -> String {
        "Metal".into()
    }

    pub fn groups(&self) -> &[Vec<u8>] {
        &self.groups
    }

    pub fn max_group_cards(&self) -> usize {
        self.groups.iter().map(Vec::len).max().unwrap_or(0)
    }

    pub fn terminal_scratch(&self) -> bool {
        false
    }

    pub fn update_locks(&mut self, _solver: &Solver) -> Result<(), String> {
        unsupported()
    }
}

/// Rough device bytes of a heads-up solve (the CPU estimate the UI shows).
pub fn estimate_vram(spot: &crate::game::Spot) -> u64 {
    spot.vram_estimate_bytes()
}

/// (free, total) GPU memory in MB as Metal sees it (the recommended working
/// set less what this process holds), or None without a Metal device.
pub fn vram_info_mb() -> Option<(u64, u64)> {
    device::working_set_mb()
}
