//! Three-player postflop solving on Metal. Mounted as
//! `crate::multiway::gpu`.
//!
//! Not ported yet: construction returns `Err` and callers solve on the CPU.

use std::sync::Arc;

use super::{
    game::MwSpot,
    solver::{MwProgress, MwSolver},
    tree::NP,
};
use crate::{cfr::Algorithm, store::Storage};

/// Overrides for tests and tuning.
#[derive(Clone, Debug, Default)]
pub struct MwGpuOptions {
    /// Arena storage on the device (default: f32 when it fits).
    pub storage: Option<Storage>,
    /// Device bytes to plan for (default: free memory minus headroom).
    pub budget_bytes: Option<u64>,
    /// Sweep the subtrees below the first chance layer in groups of at most
    /// this many cards (default: as few groups as fit).
    pub max_cards_per_group: Option<usize>,
}

/// Device memory a spot needs: (fully resident, smallest workable plan).
/// No Metal plan exists yet, so neither fits.
pub fn estimate_device_bytes(_spot: &MwSpot, _algo: Algorithm) -> (u64, u64) {
    (u64::MAX, u64::MAX)
}

pub struct MwGpuSolver {
    pub spot: Arc<MwSpot>,
    pub iteration: u32,
    pub algo: Algorithm,
    pub storage: Storage,
}

fn unsupported<T>() -> Result<T, String> {
    Err("metal: the three-player GPU solver is not ported to Metal yet".into())
}

impl MwGpuSolver {
    pub fn new(spot: Arc<MwSpot>, algo: Algorithm) -> Result<MwGpuSolver, String> {
        Self::with_options(spot, algo, &MwGpuOptions::default())
    }

    pub fn with_options(
        _spot: Arc<MwSpot>,
        _algo: Algorithm,
        _opts: &MwGpuOptions,
    ) -> Result<MwGpuSolver, String> {
        unsupported()
    }

    pub fn from_solver(s: &MwSolver) -> Result<MwGpuSolver, String> {
        Self::from_solver_with(s, &MwGpuOptions::default())
    }

    pub fn from_solver_with(_s: &MwSolver, _opts: &MwGpuOptions) -> Result<MwGpuSolver, String> {
        unsupported()
    }

    pub fn device_bytes(&self) -> u64 {
        0
    }

    pub fn num_groups(&self) -> usize {
        0
    }

    pub fn describe(&self) -> String {
        "Metal".into()
    }

    pub fn set_profiling(&mut self, _on: bool) {}

    pub fn profile(&self) -> Vec<(&'static str, f64, u64)> {
        Vec::new()
    }

    pub fn iterate(&mut self) -> Result<(), String> {
        unsupported()
    }

    pub fn synchronize(&self) -> Result<(), String> {
        unsupported()
    }

    pub fn exploitability(&mut self) -> Result<([f64; NP], [f64; NP]), String> {
        unsupported()
    }

    pub fn root_values_all(&mut self) -> Result<([Vec<f32>; NP], [Vec<f32>; NP]), String> {
        unsupported()
    }

    pub fn progress(&mut self, _elapsed: f64) -> Result<MwProgress, String> {
        unsupported()
    }

    pub fn to_cpu(&self) -> Result<MwSolver, String> {
        unsupported()
    }
}
