//! Preflop Lab on Metal. Mounted as `crate::preflop::gpu`.
//!
//! Not ported yet: construction returns `Err` and the server solves on the
//! CPU. The sizing helpers report that no GPU plan exists (infinite need), so
//! the engine plan shown in the UI says CPU up front.

use std::sync::atomic::AtomicBool;

use super::PreflopSolver;

/// Which optional throughput mode construction picked (see the CUDA engine).
#[derive(Debug, Clone, serde::Serialize)]
pub struct ThroughputSelection {
    pub mode: &'static str,
    pub configured_budget_mb: u64,
    pub cohort_limit_mb: Option<u64>,
    pub fallback_reason: Option<String>,
    pub narrow_offsets: bool,
    pub static_cdf: bool,
    pub static_cdf_fallback_reason: Option<String>,
}

/// How a large-game engine was cut.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LargeGameInfo {
    pub parts: usize,
    pub chunks: usize,
    pub multiway_batch: usize,
    pub hu_equity_cache: bool,
    pub need_mb: f64,
}

pub struct PreflopGpu {
    _private: (),
}

fn unsupported<T>() -> Result<T, String> {
    Err("metal: the preflop GPU engine is not ported to Metal yet".into())
}

impl PreflopGpu {
    pub fn new(_s: &PreflopSolver, _budget_mb: u64) -> Result<Self, String> {
        unsupported()
    }

    pub fn new_throughput(
        s: &PreflopSolver,
        budget_mb: u64,
    ) -> Result<(Self, ThroughputSelection), String> {
        let g = Self::new(s, budget_mb)?;
        Ok((
            g,
            ThroughputSelection {
                mode: "normal_gpu",
                configured_budget_mb: budget_mb,
                cohort_limit_mb: None,
                fallback_reason: None,
                narrow_offsets: false,
                static_cdf: false,
                static_cdf_fallback_reason: None,
            },
        ))
    }

    pub fn new_large(_s: &PreflopSolver, _budget_mb: u64) -> Result<Self, String> {
        unsupported()
    }

    pub fn iterate(&mut self, _s: &mut PreflopSolver) -> Result<(), String> {
        unsupported()
    }

    pub fn try_iterate(
        &mut self,
        _s: &mut PreflopSolver,
        _stop: Option<&AtomicBool>,
    ) -> Result<bool, String> {
        unsupported()
    }

    pub fn try_iterate_counter(
        &mut self,
        _iteration: &mut u32,
        _stop: Option<&AtomicBool>,
    ) -> Result<bool, String> {
        unsupported()
    }

    pub fn gaps_and_evs(&mut self) -> Result<(Vec<f64>, Vec<f64>), String> {
        unsupported()
    }

    pub fn sync_to_cpu(&self, _s: &mut PreflopSolver) -> Result<(), String> {
        unsupported()
    }

    pub fn upload_leaf_corr(&mut self, _s: &PreflopSolver) -> Result<(), String> {
        unsupported()
    }

    pub fn trust_readout(&mut self) -> Option<Result<crate::preflop::rnr::PfTrustReadout, String>> {
        None
    }

    pub fn layout(&self) -> (usize, bool) {
        (0, false)
    }

    pub fn large_game(&self) -> Option<LargeGameInfo> {
        None
    }
}

pub fn vram_estimate_mb(_s: &PreflopSolver) -> f64 {
    f64::INFINITY
}

pub fn minimum_need_mb(_s: &PreflopSolver) -> f64 {
    f64::INFINITY
}

pub fn policy_need_mb(_s: &PreflopSolver) -> f64 {
    0.0
}

pub fn tree_need_mb(_s: &PreflopSolver) -> f64 {
    f64::INFINITY
}

pub fn minimum_need_of(_cfg: &super::PreflopConfig, _est: &super::TreeEstimate) -> f64 {
    f64::INFINITY
}

pub fn large_need_mb(_s: &PreflopSolver) -> f64 {
    f64::INFINITY
}

pub fn large_tree_need_mb(_s: &PreflopSolver) -> f64 {
    f64::INFINITY
}

pub fn large_policy_need_mb(_s: &PreflopSolver) -> f64 {
    0.0
}

pub fn large_need_of(_cfg: &super::PreflopConfig, _est: &super::TreeEstimate) -> f64 {
    f64::INFINITY
}
