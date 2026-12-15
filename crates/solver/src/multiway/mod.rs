//! Three-player postflop solving: tree, spot, exact terminal evaluation and
//! CFR. Independent of the heads-up engine so heads-up saves, kernels and
//! results are untouched.

pub mod eval;
pub mod game;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(all(feature = "metal", not(feature = "gpu")))]
#[path = "../metal/multiway/mod.rs"]
pub mod gpu;
/// Host-side planning shared by the CUDA and Metal engines.
#[cfg(any(feature = "gpu", feature = "metal"))]
mod gpu_plan;
pub mod icm;
pub mod query;
pub mod save;
pub mod solver;
#[cfg(test)]
mod tests;
pub mod tree;

pub use game::{MwSpot, MwSpotConfig};
pub use solver::{MwProgress, MwSolver};
pub use tree::{MwTreeConfig, NP};
