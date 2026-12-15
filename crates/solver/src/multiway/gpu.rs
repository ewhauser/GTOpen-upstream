//! CUDA three-player CFR: level-synchronous sweeps over the full public
//! tree with the arenas resident in VRAM (no suit isomorphism).
//!
//! One iteration is three traversals. Before traversal p only the player
//! updated last, (p + 2) % 3, needs its reach recomputed; the up sweep then
//! evaluates terminals, chance averages and action nodes level by level.
//! Each traversal is captured into a CUDA graph after the first iteration.
//!
//! Large trees: the arenas can be stored compressed on the device (i16
//! regrets, u16 strategy sums, per-node scales, as in `Storage::Compressed`),
//! and the subtrees below the first chance layer (turn cards for a flop
//! root, river cards for a turn root) can be swept in groups that share one
//! scratch region for reaches and values. Only the root part's reaches and
//! the group roots' values stay resident.

use std::{collections::HashMap, sync::Arc};

use cudarc::driver::{
    sys, CudaContext, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, DevicePtr,
    DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
};

pub use super::gpu_plan::{estimate_device_bytes, GpuBytes, MwGpuOptions};
use super::{
    game::MwSpot,
    gpu_plan::*,
    solver::{MwProgress, MwSolver},
    tree::{others, NP},
};
use crate::{
    cfr::{Algorithm, Discounts},
    store::{Storage, Store},
};

const BLOCK: u32 = 128;

fn e(err: impl std::fmt::Debug) -> String {
    format!("cuda: {err:?}")
}

/// Pushes every argument (bound to a local so it outlives the launch) and
/// launches `$f` on `$stream`.
macro_rules! launch {
    ($stream:expr, $f:expr, $cfg:expr, [$($a:expr),* $(,)?]) => {{
        let mut b = $stream.launch_builder($f);
        $( let v = $a; b.arg(&v); )*
        unsafe { b.launch($cfg) }.map(|_| ()).map_err(e)
    }};
}

enum DevArenas {
    F32 {
        reg: [CudaSlice<f32>; NP],
        str: [CudaSlice<f32>; NP],
        prd: Option<[CudaSlice<f32>; NP]>,
    },
    Q {
        reg: [CudaSlice<i16>; NP],
        str: [CudaSlice<u16>; NP],
        prd: Option<[CudaSlice<i16>; NP]>,
        rsc: [CudaSlice<f32>; NP],
        ssc: [CudaSlice<f32>; NP],
        psc: Option<[CudaSlice<f32>; NP]>,
    },
}

struct Bufs {
    action: CudaSlice<u32>,
    chance: CudaSlice<u32>,
    edge_par: CudaSlice<u32>,
    edge_chi: CudaSlice<u32>,
    edge_card: CudaSlice<u32>,
    fold: CudaSlice<u32>,
    show: CudaSlice<u32>,
    node_player: CudaSlice<i32>,
    node_na: CudaSlice<i32>,
    node_off: CudaSlice<u64>,
    node_cs: CudaSlice<u32>,
    node_cdiv: CudaSlice<f32>,
    node_class: CudaSlice<i32>,
    node_river: CudaSlice<i32>,
    children: CudaSlice<u32>,
    cfv_slot: CudaSlice<u32>,
    cfv: CudaSlice<f32>,
    reach_slot: [CudaSlice<u32>; NP],
    reach: [CudaSlice<f32>; NP],
    weights: [CudaSlice<f32>; NP],
    c1: [CudaSlice<u32>; NP],
    c2: [CudaSlice<u32>; NP],
    mask: [CudaSlice<u64>; NP],
    same: [CudaSlice<u32>; NP],
    coef: CudaSlice<f32>,
    ocoef: CudaSlice<f32>,
    srt_off: [CudaSlice<u32>; NP],
    srt_str: [CudaSlice<u32>; NP],
    srt_idx: [CudaSlice<u32>; NP],
    cpos_off: [CudaSlice<u32>; NP],
    cpos: [CudaSlice<u32>; NP],
    rank_pair: CudaSlice<u32>,
    lock_off: CudaSlice<i64>,
    lock_sigma: CudaSlice<f32>,
    /// {pos, neg, strat, iteration bits}
    disc: CudaSlice<f32>,
    arenas: DevArenas,
}

/// Raw device pointer of a buffer. Event tracking is disabled (everything
/// runs on one stream), so the guard carries no synchronization.
fn ptr<T>(s: &CudaSlice<T>, stream: &CudaStream) -> u64 {
    s.device_ptr(stream).0
}

/// Uploads `v`, or `len` zeros when it is empty (kernels never read the
/// arena of a player without decisions, but allocations must be non-empty).
fn upload<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    v: &[T],
    len: usize,
) -> Result<CudaSlice<T>, String> {
    if v.is_empty() {
        stream.alloc_zeros::<T>(len.max(1)).map_err(e)
    } else {
        stream.clone_htod(v).map_err(e)
    }
}

pub struct MwGpuSolver {
    pub spot: Arc<MwSpot>,
    pub iteration: u32,
    pub algo: Algorithm,
    pub storage: Storage,
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    f_copy_root: CudaFunction,
    f_down_action: CudaFunction,
    f_down_action_q: CudaFunction,
    f_down_chance: CudaFunction,
    f_up_fold: CudaFunction,
    f_up_show: CudaFunction,
    /// ICM spots only: corrections for the opponents' order.
    f_icm_order: Option<CudaFunction>,
    f_up_chance: CudaFunction,
    f_up_action: CudaFunction,
    f_up_action_q: CudaFunction,
    sweeps: Vec<Sweep>,
    nh: [i32; NP],
    nh_max: i32,
    max_sorted: [usize; NP],
    show_threads: Option<u32>,
    /// The showdown kernel runs in its lean shared-memory layout.
    show_lean: bool,
    bufs: Bufs,
    bytes: GpuBytes,
    /// Reach buffers hold current-strategy reaches for every player.
    reach_current: bool,
    graphs: Option<Vec<CudaGraph>>,
    /// Per-kernel wall time and launch count while profiling (no graphs).
    prof: Option<std::cell::RefCell<HashMap<&'static str, (f64, u64)>>>,
}

impl MwGpuSolver {
    /// Fresh solver (zero regrets) for `spot`.
    pub fn new(spot: Arc<MwSpot>, algo: Algorithm) -> Result<MwGpuSolver, String> {
        Self::build(spot, algo, None, &MwGpuOptions::default())
    }

    pub fn with_options(
        spot: Arc<MwSpot>,
        algo: Algorithm,
        opts: &MwGpuOptions,
    ) -> Result<MwGpuSolver, String> {
        Self::build(spot, algo, None, opts)
    }

    /// Continue from a CPU solver's state (any storage; locks unsupported).
    pub fn from_solver(s: &MwSolver) -> Result<MwGpuSolver, String> {
        Self::from_solver_with(s, &MwGpuOptions::default())
    }

    pub fn from_solver_with(s: &MwSolver, opts: &MwGpuOptions) -> Result<MwGpuSolver, String> {
        if !s.locks.is_empty() {
            return Err("the GPU solver does not support node locks yet".into());
        }
        let mut g = Self::build(s.spot.clone(), s.algo, Some(s), opts)?;
        g.iteration = s.iteration;
        Ok(g)
    }

    fn build(
        spot: Arc<MwSpot>,
        algo: Algorithm,
        init: Option<&MwSolver>,
        opts: &MwGpuOptions,
    ) -> Result<MwGpuSolver, String> {
        let layout = Layout::build(&spot)?;
        let term = terminals(&spot, &layout);
        let ctx = CudaContext::new(0).map_err(e)?;
        let stream = ctx.new_stream().map_err(e)?;
        // One stream: cross-stream event tracking is unnecessary and its
        // events would break graph capture.
        unsafe { ctx.disable_event_tracking() };
        let budget = match opts.budget_bytes {
            Some(b) => b,
            None => {
                let (free, total) = ctx.mem_get_info().map_err(e)?;
                device_budget(free as u64, total as u64)
            }
        };
        let (storage, groups, bytes) =
            choose(&spot, &layout, algo, budget, opts, term.river_keys.len())?;
        let plan = Plan::build(&spot, &layout, term, &groups)?;
        drop(layout);

        let (cc_maj, cc_min) = ctx.compute_capability().map_err(e)?;
        let arch: &'static str = Box::leak(format!("compute_{cc_maj}{cc_min}").into_boxed_str());
        static PTX: std::sync::OnceLock<Result<cudarc::nvrtc::Ptx, String>> =
            std::sync::OnceLock::new();
        let ptx = PTX
            .get_or_init(|| {
                cudarc::nvrtc::compile_ptx_with_opts(
                    include_str!("kernels.cu"),
                    cudarc::nvrtc::CompileOptions {
                        arch: Some(arch),
                        ..Default::default()
                    },
                )
                .map_err(e)
            })
            .clone()?;
        let module = ctx.load_module(ptx).map_err(e)?;
        let func = |name: &str| module.load_function(name).map_err(e);
        let f_up_show = func("mw_up_show")?;
        // Always opt in: the kernel's static shared memory counts toward the
        // 48 KB default too. A card may give less than the kernel's fast
        // layout asks for on wide ranges (64 KB a block on 20-series cards,
        // where up to 80 KB is asked): the lean layout then reads the rank
        // table and the card lists where they lie instead of from copies in
        // shared memory. Same numbers, slower reads.
        let show_attr = |lean: bool| {
            let need = (0..NP)
                .map(|p| show_shared_bytes(&plan.max_sorted, p, lean))
                .max()
                .unwrap();
            f_up_show
                .set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    need as i32,
                )
                .map_err(|err| {
                    format!("showdown kernel needs {need} bytes of shared memory: {err:?}")
                })
        };
        let show_lean = if std::env::var("SOLVER_SHOW_LEAN")
            .map(|v| v == "1")
            .unwrap_or(false)
        {
            show_attr(true)?;
            true
        } else if show_attr(false).is_ok() {
            false
        } else {
            show_attr(true)?;
            true
        };
        let f_icm_order = match spot.icm {
            Some(_) => {
                let f = func("mw_icm_order")?;
                let need = (0..NP)
                    .map(|p| icm_order_shared_bytes(&plan.max_sorted, p))
                    .max()
                    .unwrap();
                f.set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    need as i32,
                )
                .map_err(|err| {
                    format!("ICM order kernel needs {need} bytes of shared memory: {err:?}")
                })?;
                Some(f)
            }
            None => None,
        };

        let up32 = |v: &[u32]| upload(&stream, v, 1);
        let upi = |v: &[i32]| upload(&stream, v, 1);
        let up64 = |v: &[u64]| upload(&stream, v, 1);
        let upf = |v: &[f32]| upload(&stream, v, 1);

        let nh: [usize; NP] = std::array::from_fn(|p| spot.hands[p].len());
        let nh_max = *nh.iter().max().unwrap();
        let HandTables { c1, c2, mask, same } = HandTables::build(&spot);

        let arenas = upload_arenas(&stream, &spot, storage, algo, init)?;
        let nn = spot.tree.nodes.len();
        let bufs = Bufs {
            action: up32(&plan.action)?,
            chance: up32(&plan.chance)?,
            edge_par: up32(&plan.edge_par)?,
            edge_chi: up32(&plan.edge_chi)?,
            edge_card: up32(&plan.edge_card)?,
            fold: up32(&plan.fold)?,
            show: up32(&plan.show)?,
            node_player: upi(&plan.node_player)?,
            node_na: upi(&plan.node_na)?,
            node_off: up64(&plan.node_off)?,
            node_cs: up32(&plan.node_cs)?,
            node_cdiv: upf(&plan.node_cdiv)?,
            node_class: upi(&plan.node_class)?,
            node_river: upi(&plan.node_river)?,
            children: up32(&spot.tree.children)?,
            cfv_slot: up32(&plan.cfv_slot)?,
            cfv: stream
                .alloc_zeros::<f32>(plan.cfv_slots.max(1) * nh_max)
                .map_err(e)?,
            reach_slot: [
                up32(&plan.reach_slot[0])?,
                up32(&plan.reach_slot[1])?,
                up32(&plan.reach_slot[2])?,
            ],
            reach: [
                stream
                    .alloc_zeros::<f32>(plan.reach_slots[0] * nh[0])
                    .map_err(e)?,
                stream
                    .alloc_zeros::<f32>(plan.reach_slots[1] * nh[1])
                    .map_err(e)?,
                stream
                    .alloc_zeros::<f32>(plan.reach_slots[2] * nh[2])
                    .map_err(e)?,
            ],
            weights: [
                upf(&spot.weights[0])?,
                upf(&spot.weights[1])?,
                upf(&spot.weights[2])?,
            ],
            c1: [up32(&c1[0])?, up32(&c1[1])?, up32(&c1[2])?],
            c2: [up32(&c2[0])?, up32(&c2[1])?, up32(&c2[2])?],
            mask: [up64(&mask[0])?, up64(&mask[1])?, up64(&mask[2])?],
            same: [up32(&same[0])?, up32(&same[1])?, up32(&same[2])?],
            coef: upf(&plan.coef)?,
            ocoef: upf(&plan.ocoef)?,
            srt_off: [
                up32(&plan.srt_off[0])?,
                up32(&plan.srt_off[1])?,
                up32(&plan.srt_off[2])?,
            ],
            srt_str: [
                up32(&plan.srt_str[0])?,
                up32(&plan.srt_str[1])?,
                up32(&plan.srt_str[2])?,
            ],
            srt_idx: [
                up32(&plan.srt_idx[0])?,
                up32(&plan.srt_idx[1])?,
                up32(&plan.srt_idx[2])?,
            ],
            cpos_off: [
                up32(&plan.cpos_off[0])?,
                up32(&plan.cpos_off[1])?,
                up32(&plan.cpos_off[2])?,
            ],
            cpos: [
                up32(&plan.cpos[0])?,
                up32(&plan.cpos[1])?,
                up32(&plan.cpos[2])?,
            ],
            rank_pair: up32(&plan.rank_pair)?,
            lock_off: stream.clone_htod(&vec![-1i64; nn]).map_err(e)?,
            lock_sigma: stream.alloc_zeros::<f32>(1).map_err(e)?,
            disc: stream.alloc_zeros::<f32>(4).map_err(e)?,
            arenas,
        };

        Ok(MwGpuSolver {
            iteration: 0,
            algo,
            storage,
            f_copy_root: func("mw_copy_root")?,
            f_down_action: func("mw_down_action")?,
            f_down_action_q: func("mw_down_action_q")?,
            f_down_chance: func("mw_down_chance")?,
            f_up_fold: func("mw_up_fold")?,
            f_up_show,
            f_icm_order,
            f_up_chance: func("mw_up_chance")?,
            f_up_action: func("mw_up_action")?,
            f_up_action_q: func("mw_up_action_q")?,
            sweeps: plan.sweeps,
            nh: nh.map(|x| x as i32),
            nh_max: nh_max as i32,
            max_sorted: plan.max_sorted,
            show_lean,
            show_threads: std::env::var("SOLVER_SHOW_THREADS")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|t| (t + 31) / 32 * 32)
                .filter(|&t| (32..=256).contains(&t)),
            bufs,
            bytes,
            reach_current: false,
            graphs: None,
            prof: None,
            spot,
            _ctx: ctx,
            stream,
            _module: module,
        })
    }

    pub fn device_bytes(&self) -> u64 {
        self.bytes.total()
    }

    /// Groups the subtrees below the first chance layer are swept in.
    pub fn num_groups(&self) -> usize {
        self.sweeps.len() - 1
    }

    pub fn describe(&self) -> String {
        let s = match self.storage {
            Storage::F32 => "f32",
            Storage::Compressed => "16-bit",
        };
        let groups = match self.num_groups() {
            0 | 1 => String::new(),
            g => format!(", {g} card groups"),
        };
        format!(
            "CUDA, {s} arenas, {:.2} GB on the GPU{groups}",
            self.device_bytes() as f64 / 1e9
        )
    }

    /// Time every kernel (synchronizing around each launch; CUDA graphs
    /// are dropped while on). For tuning only.
    pub fn set_profiling(&mut self, on: bool) {
        self.prof = on.then(Default::default);
        self.graphs = None;
    }

    /// Kernel name, seconds and launches since profiling started, slowest
    /// first.
    pub fn profile(&self) -> Vec<(&'static str, f64, u64)> {
        let mut v: Vec<_> = match &self.prof {
            Some(p) => p.borrow().iter().map(|(&k, &(t, n))| (k, t, n)).collect(),
            None => Vec::new(),
        };
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    fn timed(
        &self,
        name: &'static str,
        f: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let Some(prof) = &self.prof else { return f() };
        self.stream.synchronize().map_err(e)?;
        let t = std::time::Instant::now();
        f()?;
        self.stream.synchronize().map_err(e)?;
        let mut p = prof.borrow_mut();
        let x = p.entry(name).or_insert((0.0, 0));
        x.0 += t.elapsed().as_secs_f64();
        x.1 += 1;
        Ok(())
    }

    fn cfg(blocks: i32, shared: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: shared as u32,
        }
    }

    fn p<T>(&self, s: &CudaSlice<T>) -> u64 {
        ptr(s, &self.stream)
    }

    fn copy_root(&self) -> Result<(), String> {
        let b = &self.bufs;
        let [nh0, nh1, nh2] = self.nh;
        self.timed("copy_root", || {
            launch!(
                self.stream,
                &self.f_copy_root,
                Self::cfg(8, 0),
                [
                    self.p(&b.weights[0]),
                    self.p(&b.weights[1]),
                    self.p(&b.weights[2]),
                    self.p(&b.reach[0]),
                    self.p(&b.reach[1]),
                    self.p(&b.reach[2]),
                    nh0,
                    nh1,
                    nh2,
                ]
            )
        })
    }

    fn down_edges(&self, sp: Span, only: i32) -> Result<(), String> {
        if sp.count == 0 {
            return Ok(());
        }
        let b = &self.bufs;
        let [nh0, nh1, nh2] = self.nh;
        self.timed("down_chance", || {
            launch!(
                self.stream,
                &self.f_down_chance,
                Self::cfg(sp.count, 0),
                [
                    self.p(&b.edge_par),
                    self.p(&b.edge_chi),
                    self.p(&b.edge_card),
                    sp.start,
                    sp.count,
                    only,
                    self.p(&b.reach_slot[0]),
                    self.p(&b.reach_slot[1]),
                    self.p(&b.reach_slot[2]),
                    self.p(&b.mask[0]),
                    self.p(&b.mask[1]),
                    self.p(&b.mask[2]),
                    self.p(&b.reach[0]),
                    self.p(&b.reach[1]),
                    self.p(&b.reach[2]),
                    nh0,
                    nh1,
                    nh2,
                ]
            )
        })
    }

    /// Down sweep of one sweep. mode 0 uses current strategies, 1 average
    /// strategies. only >= 0 recomputes just that player's reach.
    fn down(&self, s: usize, mode: i32, only: i32) -> Result<(), String> {
        let b = &self.bufs;
        let [nh0, nh1, nh2] = self.nh;
        let reach = [
            self.p(&b.reach[0]),
            self.p(&b.reach[1]),
            self.p(&b.reach[2]),
        ];
        let null = 0u64;
        let sw = &self.sweeps[s];
        self.down_edges(sw.entry, only)?;
        for ls in &sw.levels {
            let sp = ls.action;
            if sp.count > 0 {
                match &b.arenas {
                    DevArenas::F32 { reg, str, prd } => {
                        let pr = |k: usize| prd.as_ref().map(|x| self.p(&x[k])).unwrap_or(null);
                        self.timed("down_action", || {
                            launch!(
                                self.stream,
                                &self.f_down_action,
                                Self::cfg(sp.count, 0),
                                [
                                    self.p(&b.action),
                                    sp.start,
                                    sp.count,
                                    mode,
                                    only,
                                    self.p(&b.node_player),
                                    self.p(&b.node_na),
                                    self.p(&b.node_off),
                                    self.p(&b.node_cs),
                                    self.p(&b.children),
                                    self.p(&b.reach_slot[0]),
                                    self.p(&b.reach_slot[1]),
                                    self.p(&b.reach_slot[2]),
                                    self.p(&reg[0]),
                                    self.p(&reg[1]),
                                    self.p(&reg[2]),
                                    pr(0),
                                    pr(1),
                                    pr(2),
                                    self.p(&str[0]),
                                    self.p(&str[1]),
                                    self.p(&str[2]),
                                    self.p(&b.lock_sigma),
                                    self.p(&b.lock_off),
                                    reach[0],
                                    reach[1],
                                    reach[2],
                                    nh0,
                                    nh1,
                                    nh2,
                                ]
                            )
                        })?;
                    }
                    DevArenas::Q {
                        reg,
                        str,
                        prd,
                        rsc,
                        psc,
                        ..
                    } => {
                        let pr = |k: usize| prd.as_ref().map(|x| self.p(&x[k])).unwrap_or(null);
                        let ps = |k: usize| psc.as_ref().map(|x| self.p(&x[k])).unwrap_or(null);
                        self.timed("down_action_q", || {
                            launch!(
                                self.stream,
                                &self.f_down_action_q,
                                Self::cfg(sp.count, 0),
                                [
                                    self.p(&b.action),
                                    sp.start,
                                    sp.count,
                                    mode,
                                    only,
                                    self.p(&b.node_player),
                                    self.p(&b.node_na),
                                    self.p(&b.node_off),
                                    self.p(&b.node_cs),
                                    self.p(&b.children),
                                    self.p(&b.reach_slot[0]),
                                    self.p(&b.reach_slot[1]),
                                    self.p(&b.reach_slot[2]),
                                    self.p(&reg[0]),
                                    self.p(&reg[1]),
                                    self.p(&reg[2]),
                                    pr(0),
                                    pr(1),
                                    pr(2),
                                    self.p(&str[0]),
                                    self.p(&str[1]),
                                    self.p(&str[2]),
                                    self.p(&rsc[0]),
                                    self.p(&rsc[1]),
                                    self.p(&rsc[2]),
                                    ps(0),
                                    ps(1),
                                    ps(2),
                                    reach[0],
                                    reach[1],
                                    reach[2],
                                    nh0,
                                    nh1,
                                    nh2,
                                ]
                            )
                        })?;
                    }
                }
            }
            self.down_edges(ls.edge, only)?;
        }
        Ok(())
    }

    /// Up sweep of one sweep for traverser p. mode 0: CFR update, 1: best
    /// response, 2: average strategy. The root's values end in cfv slot 0.
    fn up(&self, s: usize, p: usize, mode: i32) -> Result<(), String> {
        let b = &self.bufs;
        let (q, r) = others(p);
        let (pi, qi, ri) = (p as i32, q as i32, r as i32);
        let (nh_p, nh_q, nh_r, nh_max) = (self.nh[p], self.nh[q], self.nh[r], self.nh_max);
        let fold_shared = 2 * 2704 * 4;
        let show_shared = show_shared_bytes(&self.max_sorted, p, self.show_lean);
        // One thread per hand of p in whole warps, at most 256 (the kernel's
        // launch bound; SOLVER_SHOW_THREADS overrides, for tuning).
        let show_threads = self
            .show_threads
            .unwrap_or(((nh_p as u32 + 31) / 32 * 32).clamp(64, 256));
        let null = 0u64;
        for ls in self.sweeps[s].levels.iter().rev() {
            let sp = ls.fold;
            if sp.count > 0 {
                self.timed("up_fold", || {
                    launch!(
                        self.stream,
                        &self.f_up_fold,
                        Self::cfg(sp.count, fold_shared),
                        [
                            self.p(&b.fold),
                            sp.start,
                            sp.count,
                            pi,
                            qi,
                            ri,
                            self.p(&b.node_class),
                            self.p(&b.coef),
                            self.p(&b.reach_slot[q]),
                            self.p(&b.reach_slot[r]),
                            self.p(&b.reach[q]),
                            self.p(&b.reach[r]),
                            self.p(&b.c1[p]),
                            self.p(&b.c2[p]),
                            self.p(&b.c1[q]),
                            self.p(&b.c2[q]),
                            self.p(&b.c1[r]),
                            self.p(&b.c2[r]),
                            self.p(&b.same[p]),
                            self.p(&b.cfv_slot),
                            self.p(&b.cfv),
                            nh_p,
                            nh_q,
                            nh_r,
                            nh_max,
                        ]
                    )
                })?;
            }
            let sp = ls.show;
            if sp.count > 0 {
                let cfg = LaunchConfig {
                    grid_dim: (sp.count as u32, 1, 1),
                    block_dim: (show_threads, 1, 1),
                    shared_mem_bytes: show_shared as u32,
                };
                self.timed("up_show", || {
                    launch!(
                        self.stream,
                        &self.f_up_show,
                        cfg,
                        [
                            self.p(&b.show),
                            sp.start,
                            sp.count,
                            pi,
                            qi,
                            ri,
                            self.p(&b.node_class),
                            self.p(&b.coef),
                            self.p(&b.node_river),
                            self.p(&b.reach_slot[q]),
                            self.p(&b.reach_slot[r]),
                            self.p(&b.reach[q]),
                            self.p(&b.reach[r]),
                            self.p(&b.srt_off[p]),
                            self.p(&b.srt_str[p]),
                            self.p(&b.srt_idx[p]),
                            self.p(&b.srt_off[q]),
                            self.p(&b.srt_str[q]),
                            self.p(&b.srt_idx[q]),
                            self.p(&b.srt_off[r]),
                            self.p(&b.srt_str[r]),
                            self.p(&b.srt_idx[r]),
                            self.p(&b.cpos_off[q]),
                            self.p(&b.cpos[q]),
                            self.p(&b.cpos_off[r]),
                            self.p(&b.cpos[r]),
                            self.p(&b.rank_pair),
                            self.p(&b.c1[p]),
                            self.p(&b.c2[p]),
                            self.p(&b.c1[q]),
                            self.p(&b.c2[q]),
                            self.p(&b.c1[r]),
                            self.p(&b.c2[r]),
                            self.p(&b.same[p]),
                            self.p(&b.cfv_slot),
                            self.p(&b.cfv),
                            nh_p,
                            nh_q,
                            nh_r,
                            nh_max,
                            self.show_lean as i32,
                        ]
                    )
                })?;
                if let Some(f) = &self.f_icm_order {
                    let cfg = LaunchConfig {
                        grid_dim: (sp.count as u32, 1, 1),
                        block_dim: (show_threads, 1, 1),
                        shared_mem_bytes: icm_order_shared_bytes(&self.max_sorted, p) as u32,
                    };
                    self.timed("icm_order", || {
                        launch!(
                            self.stream,
                            f,
                            cfg,
                            [
                                self.p(&b.show),
                                sp.start,
                                sp.count,
                                pi,
                                self.p(&b.node_class),
                                self.p(&b.ocoef),
                                self.p(&b.node_river),
                                self.p(&b.reach_slot[q]),
                                self.p(&b.reach_slot[r]),
                                self.p(&b.reach[q]),
                                self.p(&b.reach[r]),
                                self.p(&b.srt_off[p]),
                                self.p(&b.srt_str[p]),
                                self.p(&b.srt_idx[p]),
                                self.p(&b.srt_off[q]),
                                self.p(&b.srt_str[q]),
                                self.p(&b.srt_idx[q]),
                                self.p(&b.srt_off[r]),
                                self.p(&b.srt_str[r]),
                                self.p(&b.srt_idx[r]),
                                self.p(&b.cpos_off[q]),
                                self.p(&b.cpos[q]),
                                self.p(&b.cpos_off[r]),
                                self.p(&b.cpos[r]),
                                self.p(&b.rank_pair),
                                self.p(&b.c1[p]),
                                self.p(&b.c2[p]),
                                self.p(&b.c1[q]),
                                self.p(&b.c2[q]),
                                self.p(&b.c1[r]),
                                self.p(&b.c2[r]),
                                self.p(&b.cfv_slot),
                                self.p(&b.cfv),
                                nh_q,
                                nh_r,
                                nh_max,
                            ]
                        )
                    })?;
                }
            }
            let sp = ls.chance;
            if sp.count > 0 {
                self.timed("up_chance", || {
                    launch!(
                        self.stream,
                        &self.f_up_chance,
                        Self::cfg(sp.count, 0),
                        [
                            self.p(&b.chance),
                            sp.start,
                            sp.count,
                            self.p(&b.node_cs),
                            self.p(&b.children),
                            self.p(&b.node_cdiv),
                            self.p(&b.mask[p]),
                            self.p(&b.cfv_slot),
                            self.p(&b.cfv),
                            nh_p,
                            nh_max,
                        ]
                    )
                })?;
            }
            let sp = ls.action;
            if sp.count > 0 {
                match &b.arenas {
                    DevArenas::F32 { reg, str, prd } => {
                        let prd = prd.as_ref().map(|x| self.p(&x[p])).unwrap_or(null);
                        self.timed("up_action", || {
                            launch!(
                                self.stream,
                                &self.f_up_action,
                                Self::cfg(sp.count, 0),
                                [
                                    self.p(&b.action),
                                    sp.start,
                                    sp.count,
                                    pi,
                                    mode,
                                    self.p(&b.node_player),
                                    self.p(&b.node_na),
                                    self.p(&b.node_off),
                                    self.p(&b.node_cs),
                                    self.p(&b.children),
                                    self.p(&reg[p]),
                                    prd,
                                    self.p(&str[p]),
                                    self.p(&b.lock_sigma),
                                    self.p(&b.lock_off),
                                    self.p(&b.reach_slot[p]),
                                    self.p(&b.reach[p]),
                                    self.p(&b.disc),
                                    self.p(&b.cfv_slot),
                                    self.p(&b.cfv),
                                    nh_p,
                                    nh_max,
                                ]
                            )
                        })?;
                    }
                    DevArenas::Q {
                        reg,
                        str,
                        prd,
                        rsc,
                        ssc,
                        psc,
                    } => {
                        let prd = prd.as_ref().map(|x| self.p(&x[p])).unwrap_or(null);
                        let psc = psc.as_ref().map(|x| self.p(&x[p])).unwrap_or(null);
                        self.timed("up_action_q", || {
                            launch!(
                                self.stream,
                                &self.f_up_action_q,
                                Self::cfg(sp.count, 0),
                                [
                                    self.p(&b.action),
                                    sp.start,
                                    sp.count,
                                    pi,
                                    mode,
                                    self.p(&b.node_player),
                                    self.p(&b.node_na),
                                    self.p(&b.node_off),
                                    self.p(&b.node_cs),
                                    self.p(&b.children),
                                    self.p(&reg[p]),
                                    prd,
                                    self.p(&str[p]),
                                    self.p(&rsc[p]),
                                    psc,
                                    self.p(&ssc[p]),
                                    self.p(&b.reach_slot[p]),
                                    self.p(&b.reach[p]),
                                    self.p(&b.disc),
                                    self.p(&b.cfv_slot),
                                    self.p(&b.cfv),
                                    nh_p,
                                    nh_max,
                                ]
                            )
                        })?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Group reaches persist between traversals only with a single group.
    fn groups_resident(&self) -> bool {
        self.sweeps.len() <= 2
    }

    /// Whole-tree down sweep for every player.
    fn down_all(&self, mode: i32) -> Result<(), String> {
        self.copy_root()?;
        for s in 0..self.sweeps.len() {
            self.down(s, mode, -1)?;
        }
        Ok(())
    }

    /// Traversal p of one iteration: refresh the reach of the player updated
    /// last, then the CFR up sweep (groups first, then the root part).
    fn traversal(&self, p: usize) -> Result<(), String> {
        let refresh = ((p + 2) % NP) as i32;
        self.down(0, 0, refresh)?;
        let group_only = if self.groups_resident() { refresh } else { -1 };
        for s in 1..self.sweeps.len() {
            self.down(s, 0, group_only)?;
            self.up(s, p, 0)?;
        }
        self.up(0, p, 0)
    }

    pub fn iterate(&mut self) -> Result<(), String> {
        self.iteration += 1;
        let d = Discounts::for_iteration(self.algo, self.iteration);
        self.stream
            .memcpy_htod(
                &[d.pos, d.neg, d.strat, f32::from_bits(self.iteration)],
                &mut self.bufs.disc,
            )
            .map_err(e)?;
        if !self.reach_current {
            self.down_all(0)?;
            self.reach_current = true;
        }
        if self.graphs.is_none() && self.iteration > 1 && self.prof.is_none() {
            // The first iteration ran eagerly (module JIT, lazy loading);
            // capture the three traversals. Kernels read the discounts and
            // the iteration from device memory, so the graphs stay valid.
            let mut graphs = Vec::with_capacity(NP);
            for p in 0..NP {
                self.stream
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                    .map_err(e)?;
                let res = self.traversal(p);
                let g = self
                    .stream
                    .end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
                    .map_err(e)?;
                res?;
                graphs.push(g.ok_or("graph capture failed")?);
            }
            self.graphs = Some(graphs);
        }
        match &self.graphs {
            Some(gs) => {
                for g in gs {
                    g.launch().map_err(e)?;
                }
            }
            None => {
                for p in 0..NP {
                    self.traversal(p)?;
                }
            }
        }
        Ok(())
    }

    /// Waits for queued work.
    pub fn synchronize(&self) -> Result<(), String> {
        self.stream.synchronize().map_err(e)
    }

    fn root_values(&self, p: usize) -> Result<Vec<f32>, String> {
        let nh = self.nh[p] as usize;
        // The root is level 0, slot 0.
        let view = self.bufs.cfv.slice(0..nh);
        let mut out = vec![0f32; nh];
        self.stream.memcpy_dtoh(&view, &mut out).map_err(e)?;
        Ok(out)
    }

    /// Root values for traverser p under the average strategies (mode 1: p
    /// best responds, 2: p plays its average).
    fn eval_values(&self, p: usize, mode: i32) -> Result<Vec<f32>, String> {
        for s in 1..self.sweeps.len() {
            if !self.groups_resident() {
                self.down(s, 1, -1)?;
            }
            self.up(s, p, mode)?;
        }
        self.up(0, p, mode)?;
        self.root_values(p)
    }

    /// Root EVs and best-response gaps (chips) under the average strategy,
    /// computed on the device. Matches `MwSolver::exploitability`.
    pub fn exploitability(&mut self) -> Result<([f64; NP], [f64; NP]), String> {
        let (best, avg) = self.root_values_all()?;
        let denom = self.spot.root_triple_mass();
        let mut evs = [0f64; NP];
        let mut gaps = [0f64; NP];
        for p in 0..NP {
            let w = &self.spot.weights[p];
            let dot = |v: &[f32]| {
                w.iter()
                    .zip(v)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>()
                    / denom
            };
            let br = dot(&best[p]);
            let ev = dot(&avg[p]);
            evs[p] = ev;
            gaps[p] = (br - ev).max(0.0);
        }
        Ok((evs, gaps))
    }

    /// Every player's counterfactual value per hand at the root under the
    /// average strategies: (when that player best responds, when it plays
    /// its own average). The same numbers as `MwSolver::node_values(0, ..)`
    /// with the range weights as reaches, without downloading the arenas.
    pub fn root_values_all(&mut self) -> Result<([Vec<f32>; NP], [Vec<f32>; NP]), String> {
        self.reach_current = false;
        self.copy_root()?;
        self.down(0, 1, -1)?;
        if self.groups_resident() {
            for s in 1..self.sweeps.len() {
                self.down(s, 1, -1)?;
            }
        }
        let mut best: [Vec<f32>; NP] = Default::default();
        let mut avg: [Vec<f32>; NP] = Default::default();
        for p in 0..NP {
            best[p] = self.eval_values(p, 1)?;
            avg[p] = self.eval_values(p, 2)?;
        }
        Ok((best, avg))
    }

    pub fn progress(&mut self, elapsed: f64) -> Result<MwProgress, String> {
        let (evs, gaps) = self.exploitability()?;
        let mean = gaps.iter().sum::<f64>() / NP as f64;
        Ok(MwProgress {
            iteration: self.iteration,
            gaps,
            evs,
            exploit_chips: mean,
            exploit_pct_pot: mean / self.spot.tree.config.starting_pot * 100.0,
            elapsed_secs: elapsed,
        })
    }

    /// Downloads the arenas into a CPU solver (same storage as the device)
    /// for queries, saves or further CPU iterations.
    pub fn to_cpu(&self) -> Result<MwSolver, String> {
        let mut s = MwSolver::new(self.spot.clone(), self.storage);
        s.algo = self.algo;
        s.iteration = self.iteration;
        let ds = self.spot.tree.data_size;
        let nn = self.spot.tree.nodes.len();
        let st = &self.stream;
        let mut preds: Option<[Store; NP]> = None;
        match &self.bufs.arenas {
            DevArenas::F32 { reg, str, prd } => {
                for p in 0..NP {
                    let len = ds[p] as usize;
                    if len == 0 {
                        continue;
                    }
                    for (dev, store) in [(&reg[p], &mut s.regrets[p]), (&str[p], &mut s.strat[p])] {
                        let Store::F32(buf) = store else {
                            unreachable!()
                        };
                        st.memcpy_dtoh(&dev.slice(0..len), buf.as_mut_slice())
                            .map_err(e)?;
                    }
                }
                if let Some(pr) = prd {
                    let mut host: [Store; NP] = std::array::from_fn(|p| Store::f32(ds[p]));
                    for p in 0..NP {
                        let len = ds[p] as usize;
                        if len > 0 {
                            let Store::F32(buf) = &mut host[p] else {
                                unreachable!()
                            };
                            st.memcpy_dtoh(&pr[p].slice(0..len), buf.as_mut_slice())
                                .map_err(e)?;
                        }
                    }
                    preds = Some(host);
                }
            }
            DevArenas::Q {
                reg,
                str,
                prd,
                rsc,
                ssc,
                psc,
            } => {
                for p in 0..NP {
                    let len = ds[p] as usize;
                    let Store::I16 { q, scale } = &mut s.regrets[p] else {
                        unreachable!()
                    };
                    if len > 0 {
                        st.memcpy_dtoh(&reg[p].slice(0..len), q.as_mut_slice())
                            .map_err(e)?;
                    }
                    st.memcpy_dtoh(&rsc[p].slice(0..nn), scale.as_mut_slice())
                        .map_err(e)?;
                    let Store::U16 { q, scale } = &mut s.strat[p] else {
                        unreachable!()
                    };
                    if len > 0 {
                        st.memcpy_dtoh(&str[p].slice(0..len), q.as_mut_slice())
                            .map_err(e)?;
                    }
                    st.memcpy_dtoh(&ssc[p].slice(0..nn), scale.as_mut_slice())
                        .map_err(e)?;
                }
                if let (Some(pr), Some(ps)) = (prd, psc) {
                    let mut host: [Store; NP] = std::array::from_fn(|p| Store::i16(ds[p], nn));
                    for p in 0..NP {
                        let Store::I16 { q, scale } = &mut host[p] else {
                            unreachable!()
                        };
                        if ds[p] > 0 {
                            st.memcpy_dtoh(&pr[p].slice(0..ds[p] as usize), q.as_mut_slice())
                                .map_err(e)?;
                        }
                        st.memcpy_dtoh(&ps[p].slice(0..nn), scale.as_mut_slice())
                            .map_err(e)?;
                    }
                    preds = Some(host);
                }
            }
        }
        s.preds = preds.map(Box::new);
        Ok(s)
    }
}

/// Device arenas: zeros, or uploaded from a CPU solver (converted to the
/// device storage when the modes differ).
fn upload_arenas(
    stream: &Arc<CudaStream>,
    spot: &MwSpot,
    storage: Storage,
    algo: Algorithm,
    init: Option<&MwSolver>,
) -> Result<DevArenas, String> {
    let ds = spot.tree.data_size;
    let nn = spot.tree.nodes.len();
    let pcfr = algo == Algorithm::PcfrPlus;
    // which: 0 regrets, 1 strategy sums, 2 predictions
    let source = |p: usize, which: usize| -> Option<&Store> {
        let s = init?;
        match which {
            0 => Some(&s.regrets[p]),
            1 => Some(&s.strat[p]),
            _ => s.preds.as_ref().map(|pr| &pr[p]),
        }
    };
    match storage {
        Storage::F32 => {
            let arena = |p: usize, which: usize| -> Result<CudaSlice<f32>, String> {
                let len = ds[p] as usize;
                match source(p, which) {
                    None => upload::<f32>(stream, &[], len),
                    Some(store) => upload(stream, &store_to_f32(spot, p, store, len), len),
                }
            };
            let three = |which: usize| -> Result<[CudaSlice<f32>; NP], String> {
                Ok([arena(0, which)?, arena(1, which)?, arena(2, which)?])
            };
            Ok(DevArenas::F32 {
                reg: three(0)?,
                str: three(1)?,
                prd: if pcfr { Some(three(2)?) } else { None },
            })
        }
        Storage::Compressed => {
            let signed =
                |p: usize, which: usize| -> Result<(CudaSlice<i16>, CudaSlice<f32>), String> {
                    let len = ds[p] as usize;
                    match source(p, which) {
                        None => Ok((
                            upload::<i16>(stream, &[], len)?,
                            upload::<f32>(stream, &[], nn)?,
                        )),
                        Some(Store::I16 { q, scale }) => Ok((
                            upload(stream, q.as_slice(), len)?,
                            upload(stream, scale.as_slice(), nn)?,
                        )),
                        Some(store) => {
                            let (q, sc) = encode_signed(spot, p, store);
                            Ok((upload(stream, &q, len)?, upload(stream, &sc, nn)?))
                        }
                    }
                };
            let unsigned = |p: usize| -> Result<(CudaSlice<u16>, CudaSlice<f32>), String> {
                let len = ds[p] as usize;
                match source(p, 1) {
                    None => Ok((
                        upload::<u16>(stream, &[], len)?,
                        upload::<f32>(stream, &[], nn)?,
                    )),
                    Some(Store::U16 { q, scale }) => Ok((
                        upload(stream, q.as_slice(), len)?,
                        upload(stream, scale.as_slice(), nn)?,
                    )),
                    Some(store) => {
                        let (q, sc) = encode_unsigned(spot, p, store);
                        Ok((upload(stream, &q, len)?, upload(stream, &sc, nn)?))
                    }
                }
            };
            let [r0, r1, r2] = [signed(0, 0)?, signed(1, 0)?, signed(2, 0)?];
            let [s0, s1, s2] = [unsigned(0)?, unsigned(1)?, unsigned(2)?];
            let (prd, psc) = if pcfr {
                let [p0, p1, p2] = [signed(0, 2)?, signed(1, 2)?, signed(2, 2)?];
                (Some([p0.0, p1.0, p2.0]), Some([p0.1, p1.1, p2.1]))
            } else {
                (None, None)
            };
            Ok(DevArenas::Q {
                reg: [r0.0, r1.0, r2.0],
                rsc: [r0.1, r1.1, r2.1],
                str: [s0.0, s1.0, s2.0],
                ssc: [s0.1, s1.1, s2.1],
                prd,
                psc,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        multiway::{tree::KIND_ACTION, MwSpotConfig, MwTreeConfig},
        tree::parse_sizes,
    };

    /// PTX compiles (needs libnvrtc, not a device).
    #[test]
    fn kernels_compile() {
        cudarc::nvrtc::compile_ptx_with_opts(
            include_str!("kernels.cu"),
            cudarc::nvrtc::CompileOptions {
                arch: Some("compute_86"),
                ..Default::default()
            },
        )
        .expect("multiway kernels compile");
    }

    const R0: &str = "AA,KK,QQ,JJ,TT,99,AK,AQ,KQ,QJ,JT,T9s,98s,87s,A5s";
    const R1: &str = "QQ-77,AQ,AJ,KQ,KJs,QJs,JTs,T9s,98s,A4s,A3s";
    const R2: &str = "AA-88,AK,AQ,AJs,KQs,KJs,QJs,JTs,65s,54s";

    fn spot(board: &str, stacks: [f64; 3], bets: &str, raises: &str, rake: f64) -> Arc<MwSpot> {
        let mut t = MwTreeConfig::uniform(
            30.0,
            stacks[0],
            &parse_sizes(bets).unwrap(),
            &parse_sizes(raises).unwrap(),
        );
        t.stacks = stacks;
        t.rake_pct = rake;
        t.rake_cap = if rake > 0.0 { 3.0 } else { 0.0 };
        let c = MwSpotConfig {
            board: board.into(),
            ranges: [R0, R1, R2].map(String::from),
            tree: t,
            seats: None,
        };
        Arc::new(MwSpot::new(c).unwrap())
    }

    /// A tournament spot: payouts and the stacks of players outside the hand.
    fn icm_spot(
        board: &str,
        stacks: [f64; 3],
        bets: &str,
        raises: &str,
        payouts: &[f64],
        others: &[f64],
    ) -> Arc<MwSpot> {
        let mut t = MwTreeConfig::uniform(
            30.0,
            stacks[0],
            &parse_sizes(bets).unwrap(),
            &parse_sizes(raises).unwrap(),
        );
        t.stacks = stacks;
        t.icm = Some(crate::icm::postflop::PostflopIcm {
            payouts: payouts.to_vec(),
            behind: None,
            others: others.to_vec(),
            field_groups: vec![],
        });
        let c = MwSpotConfig {
            board: board.into(),
            ranges: [R0, R1, R2].map(String::from),
            tree: t,
            seats: None,
        };
        Arc::new(MwSpot::new(c).unwrap())
    }

    fn opts(storage: Storage, group: Option<usize>) -> MwGpuOptions {
        MwGpuOptions {
            storage: Some(storage),
            budget_bytes: None,
            max_cards_per_group: group,
        }
    }

    /// Device exploitability equals the CPU's on the downloaded arenas.
    fn assert_eval_matches(g: &mut MwGpuSolver, label: &str) {
        let tol = 2e-4 * g.spot.tree.config.starting_pot;
        let (ev_g, gap_g) = g.exploitability().unwrap();
        let (ev_c, gap_c) = g.to_cpu().unwrap().exploitability();
        for p in 0..NP {
            assert!(
                (ev_g[p] - ev_c[p]).abs() < tol,
                "{label} ev p{p}: gpu {} cpu {}",
                ev_g[p],
                ev_c[p]
            );
            assert!(
                (gap_g[p] - gap_c[p]).abs() < tol,
                "{label} gap p{p}: gpu {} cpu {}",
                gap_g[p],
                gap_c[p]
            );
        }
    }

    /// A CPU solver with random strategy sums (regrets zero).
    fn random_strategies(sp: &Arc<MwSpot>, seed: u64) -> MwSolver {
        let mut c = MwSolver::new(sp.clone(), Storage::F32);
        c.use_isomorphism = false;
        let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
        for p in 0..NP {
            let Store::F32(b) = &mut c.strat[p] else {
                unreachable!()
            };
            for v in b.as_mut_slice() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *v = (x >> 40) as f32 / (1u64 << 24) as f32;
            }
        }
        c
    }

    fn eval_cases() -> Vec<Arc<MwSpot>> {
        vec![
            spot("9h9d8c8s", [60.0; 3], "75", "100", 0.0),
            spot("Ks9d4c7h", [20.0, 120.0, 60.0], "50 a", "a", 0.05),
            spot("Ks9d4c7h2s", [100.0; 3], "50 100", "100", 0.0),
            spot("QsQd3c3h", [100.0; 3], "33 a", "a", 0.05),
            // ICM: the opponents' order matters (busts, side pots, folds).
            icm_spot(
                "Ks9d4c7h2s",
                [25.0, 140.0, 60.0],
                "50 a",
                "a",
                &[50.0, 30.0, 20.0],
                &[],
            ),
            icm_spot(
                "9h9d8c8s",
                [20.0, 60.0, 45.0],
                "75 a",
                "a",
                &[40.0, 25.0, 15.0, 10.0, 10.0],
                &[30.0, 50.0],
            ),
        ]
    }

    /// Terminal and traversal math alone: random strategy sums, then BR and
    /// EV values on both engines (no CFR dynamics involved), for every
    /// storage and with the river cards swept in groups.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_eval_matches_cpu_random_strategies() {
        for (ci, sp) in eval_cases().into_iter().enumerate() {
            let c = random_strategies(&sp, ci as u64);
            let (ev_c, gap_c) = c.exploitability();
            let tol = 2e-4 * sp.tree.config.starting_pot;
            let mut g = MwGpuSolver::from_solver_with(&c, &opts(Storage::F32, None)).unwrap();
            let (ev_g, gap_g) = g.exploitability().unwrap();
            for p in 0..NP {
                assert!(
                    (ev_g[p] - ev_c[p]).abs() < tol,
                    "case {ci} ev p{p}: gpu {} cpu {}",
                    ev_g[p],
                    ev_c[p]
                );
                assert!(
                    (gap_g[p] - gap_c[p]).abs() < tol,
                    "case {ci} gap p{p}: gpu {} cpu {}",
                    gap_g[p],
                    gap_c[p]
                );
            }
            for (storage, group) in [
                (Storage::F32, Some(5)),
                (Storage::Compressed, None),
                (Storage::Compressed, Some(3)),
            ] {
                let mut g = MwGpuSolver::from_solver_with(&c, &opts(storage, group)).unwrap();
                let label = format!("case {ci} {storage:?} groups {}", g.num_groups());
                assert_eval_matches(&mut g, &label);
            }
        }
    }

    /// Iterations: for each storage and grouping, the device's
    /// exploitability matches the CPU's on its arenas, before and after
    /// further iterations (reach refresh after an evaluation), and the run
    /// tracks the CPU solver's convergence.
    fn check(sp: Arc<MwSpot>, algo: Algorithm, iters: u32) {
        let mut c = MwSolver::new(sp.clone(), Storage::F32);
        c.algo = algo;
        c.use_isomorphism = false;
        for _ in 0..iters {
            c.iterate();
        }
        let e_c = c.progress(0.0).exploit_pct_pot;
        for (storage, group) in [
            (Storage::F32, None),
            (Storage::F32, Some(4)),
            (Storage::Compressed, None),
            (Storage::Compressed, Some(4)),
        ] {
            let mut g = MwGpuSolver::with_options(sp.clone(), algo, &opts(storage, group)).unwrap();
            let label = format!("{algo:?} {storage:?} groups {}", g.num_groups());
            for _ in 0..iters {
                g.iterate().unwrap();
            }
            assert_eval_matches(&mut g, &label);
            let e_g = g.progress(0.0).unwrap().exploit_pct_pot;
            println!("{label}: gpu {e_g:.4}% cpu {e_c:.4}% after {iters}");
            // Same dynamics, different rounding: runs drift apart where regrets
            // are exactly zero, so only the convergence level is compared.
            assert!(
                (e_g - e_c).abs() < 0.3 * e_c + 0.05,
                "{label}: gpu {e_g}% cpu {e_c}% pot"
            );
            g.iterate().unwrap();
            assert_eval_matches(&mut g, &format!("{label} after eval"));
        }
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_river() {
        check(
            spot("Ks9d4c7h2s", [100.0; 3], "50 100", "100", 0.0),
            Algorithm::Dcfr,
            30,
        );
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_turn_side_pots_rake() {
        check(
            spot("Ks9d4c7h", [20.0, 120.0, 60.0], "50 a", "a", 0.05),
            Algorithm::Dcfr,
            30,
        );
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_icm_turn() {
        check(
            icm_spot(
                "Ks9d4c7h",
                [20.0, 120.0, 60.0],
                "50 a",
                "a",
                &[50.0, 30.0, 20.0],
                &[35.0],
            ),
            Algorithm::Dcfr,
            30,
        );
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_turn_pcfr() {
        check(
            spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0),
            Algorithm::PcfrPlus,
            30,
        );
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_matches_cpu_paired_turn() {
        check(
            spot("9h9d8c8s", [60.0; 3], "75", "100", 0.0),
            Algorithm::Dcfr,
            30,
        );
    }

    /// Grouped sweeps do the same arithmetic as resident ones: first-iteration
    /// regrets agree to rounding (later iterations drift apart chaotically,
    /// like GPU and CPU runs, where regrets sit at exactly zero), and both
    /// runs converge alike.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_groups_match_resident() {
        let sp = spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0);
        let mut a =
            MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &opts(Storage::F32, None))
                .unwrap();
        let mut b =
            MwGpuSolver::with_options(sp.clone(), Algorithm::Dcfr, &opts(Storage::F32, Some(3)))
                .unwrap();
        assert!(a.num_groups() == 1 && b.num_groups() > 1);
        a.iterate().unwrap();
        b.iterate().unwrap();
        let (x, y) = (a.to_cpu().unwrap(), b.to_cpu().unwrap());
        for p in 0..NP {
            let (Store::F32(u), Store::F32(v)) = (&x.regrets[p], &y.regrets[p]) else {
                unreachable!()
            };
            let nh = sp.hands[p].len();
            for n in sp
                .tree
                .nodes
                .iter()
                .filter(|n| n.kind == KIND_ACTION && n.player as usize == p)
            {
                let r =
                    n.data_offset as usize..n.data_offset as usize + n.num_children as usize * nh;
                let (u, v) = (&u.as_slice()[r.clone()], &v.as_slice()[r]);
                let scale = u.iter().fold(1e-3f32, |m, x| m.max(x.abs()));
                for (s, t) in u.iter().zip(v) {
                    assert!(
                        (s - t).abs() <= 1e-4 * scale,
                        "p{p} regret {s} vs {t} (node scale {scale})"
                    );
                }
            }
        }
        for _ in 1..150 {
            a.iterate().unwrap();
            b.iterate().unwrap();
        }
        let ea = a.progress(0.0).unwrap().exploit_pct_pot;
        let eb = b.progress(0.0).unwrap().exploit_pct_pot;
        assert!(
            (ea - eb).abs() < 0.2 * ea.max(eb) + 0.02,
            "resident {ea}% vs grouped {eb}% pot"
        );
    }

    /// Compressed arenas move between host and device unchanged.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_compressed_round_trip() {
        let sp = spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0);
        let mut c = MwSolver::new(sp.clone(), Storage::Compressed);
        c.algo = Algorithm::PcfrPlus;
        for _ in 0..5 {
            c.iterate();
        }
        let g = MwGpuSolver::from_solver_with(&c, &opts(Storage::Compressed, Some(6))).unwrap();
        let d = g.to_cpu().unwrap();
        let same = |x: &Store, y: &Store| match (x, y) {
            (Store::I16 { q: a, scale: s }, Store::I16 { q: b, scale: t }) => {
                a.as_slice() == b.as_slice() && s.as_slice() == t.as_slice()
            }
            (Store::U16 { q: a, scale: s }, Store::U16 { q: b, scale: t }) => {
                a.as_slice() == b.as_slice() && s.as_slice() == t.as_slice()
            }
            _ => false,
        };
        for p in 0..NP {
            assert!(same(&c.regrets[p], &d.regrets[p]), "regrets p{p}");
            assert!(same(&c.strat[p], &d.strat[p]), "strat p{p}");
            assert!(
                same(&c.preds.as_ref().unwrap()[p], &d.preds.as_ref().unwrap()[p]),
                "preds p{p}"
            );
        }
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_turn_converges() {
        let s = spot("Ks9d4c7h", [90.0; 3], "66", "a", 0.0);
        for (storage, group) in [(Storage::F32, None), (Storage::Compressed, Some(5))] {
            let mut g =
                MwGpuSolver::with_options(s.clone(), Algorithm::Dcfr, &opts(storage, group))
                    .unwrap();
            for _ in 0..150 {
                g.iterate().unwrap();
            }
            let e = g.progress(0.0).unwrap().exploit_pct_pot;
            assert!(e < 1.0, "{storage:?}: gpu turn exploitability {e}% pot");
        }
    }

    /// A small flop: turn cards swept in groups on compressed arenas, the
    /// layout big trees use.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_flop_grouped_compressed() {
        let sp = spot("Ks9d4c", [60.0; 3], "50", "a", 0.0);
        let mut g = MwGpuSolver::with_options(
            sp.clone(),
            Algorithm::Dcfr,
            &opts(Storage::Compressed, Some(8)),
        )
        .unwrap();
        println!("{}", g.describe());
        assert!(g.num_groups() > 1);
        for _ in 0..40 {
            g.iterate().unwrap();
        }
        assert_eval_matches(&mut g, "flop");
        let e = g.progress(0.0).unwrap().exploit_pct_pot;
        println!("flop after 40: {e:.3}% pot");
        assert!(e < 5.0, "flop exploitability {e}% pot");
    }

    /// Planning alone (no device): grouping kicks in under a small budget
    /// and fails cleanly under a tiny one.
    #[test]
    fn plan_groups_under_budget() {
        let sp = spot("Ks9d4c", [60.0; 3], "50", "a", 0.0);
        let layout = Layout::build(&sp).unwrap();
        let rivers = terminals(&sp, &layout).river_keys.len();
        let o = MwGpuOptions::default();
        let (full, min) = estimate_device_bytes(&sp, Algorithm::Dcfr);
        assert!(min < full);
        let (s, g, b) = choose(&sp, &layout, Algorithm::Dcfr, full, &o, rivers).unwrap();
        assert_eq!((s, g.len()), (Storage::F32, 1));
        assert!(b.total() <= full);
        let (s, g, b) = choose(&sp, &layout, Algorithm::Dcfr, min, &o, rivers).unwrap();
        println!("full {full}, min {min}: {s:?}, {} groups, {b:?}", g.len());
        assert!(
            g.len() > 1 && b.total() <= min,
            "{} groups, {} > {}",
            g.len(),
            b.total(),
            min
        );
        let plan = Plan::build(&sp, &layout, terminals(&sp, &layout), &g).unwrap();
        assert_eq!(plan.sweeps.len(), g.len() + 1);
        let c = MwGpuOptions {
            storage: Some(Storage::Compressed),
            ..Default::default()
        };
        let (_, g, b) = choose(&sp, &layout, Algorithm::Dcfr, min, &c, rivers).unwrap();
        assert!(b.total() <= min && g.len() <= 49);
        assert!(choose(&sp, &layout, Algorithm::Dcfr, min / 4, &o, rivers).is_err());
    }
}
