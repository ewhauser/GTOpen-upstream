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
pub(crate) mod rt;

pub use layout::{
    estimate_hu_bytes, estimate_hu_layout, estimate_low_memory_bytes, HuGpuBytes, HuGpuEstimate,
    HuGpuOptions, Profile, KERNEL_NAMES,
};

#[path = "../gpu/arena.rs"]
mod arena;
mod hu;

pub use hu::{vram_info_mb, GpuSolver};

/// Rough device bytes of a heads-up solve (the CPU estimate the UI shows).
pub fn estimate_vram(spot: &crate::game::Spot) -> u64 {
    spot.vram_estimate_bytes()
}
