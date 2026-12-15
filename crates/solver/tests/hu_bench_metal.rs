#![cfg(any(feature = "gpu", feature = "metal"))]
//! Manual benchmark of the heads-up GPU engine on bench_spot.json (CPU=1 adds
//! a CPU timing): cargo test --release -p solver --features metal --test
//! hu_bench_metal -- --ignored --nocapture
use std::{sync::Arc, time::Instant};

use solver::{gpu::GpuSolver, Solver, Spot, SpotConfig};

#[test]
#[ignore]
fn hu_bench_spot() {
    let cfg: SpotConfig = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench_spot.json"
    )))
    .unwrap();
    let mut s = Solver::with_storage(
        Arc::new(Spot::new(cfg).unwrap()),
        solver::store::Storage::Compressed,
    );
    let mut g = GpuSolver::new(&s).unwrap();
    println!("{}", g.describe());
    for _ in 0..5 {
        g.iterate().unwrap();
    }
    g.synchronize().unwrap();
    let n = 50;
    let t = Instant::now();
    for _ in 0..n {
        g.iterate().unwrap();
    }
    g.synchronize().unwrap();
    println!(
        "gpu: {:.1} ms/iteration",
        t.elapsed().as_secs_f64() * 1e3 / n as f64
    );
    let t = Instant::now();
    let e = g.exploitability(&s).unwrap();
    println!(
        "gpu exploitability {e:.4}: {:.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    let p = g.iterate_profiled().unwrap();
    for (k, name) in solver::gpu::KERNEL_NAMES.iter().enumerate() {
        println!(
            "  {name:>12}: {:8.2} ms over {:5} launches",
            p.ms[k], p.launches[k]
        );
    }
    g.sync_to_cpu(&mut s).unwrap();
    drop(g);
    if std::env::var("CPU").is_ok() {
        let t = Instant::now();
        for _ in 0..3 {
            s.iterate();
        }
        println!(
            "cpu: {:.1} ms/iteration ({} threads)",
            t.elapsed().as_secs_f64() * 1e3 / 3.0,
            rayon::current_num_threads()
        );
    }
}
