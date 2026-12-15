//! Three-player postflop CFR on Metal: a one-for-one port of the CUDA engine
//! in `multiway/gpu.rs` (mounted as `crate::multiway::gpu`). The plan, the
//! card groups, the memory budget and its estimate are the CUDA engine's own
//! host code (`multiway/gpu_plan.rs`); the kernels in `mw.metal` are
//! `multiway/kernels.cu` translated line by line, run in the same order.
//!
//! Differences that are Metal's, not the math's:
//! - A kernel takes CUDA's argument list as one struct of GPU addresses and
//!   scalars (`Pack`): the showdown kernels take 41 arguments, Metal binds 31.
//! - CUDA graphs become one command buffer per iteration (a serial compute
//!   encoder orders every dispatch, like one stream). `iterate` returns
//!   while the GPU works; anything that reads device state waits first.
//! - The per-iteration discounts go with each dispatch (by value) instead of
//!   living in a device buffer the graphs read.
//! - Apple GPUs give a threadgroup 32 KB of memory. The showdown and ICM
//!   order kernels use CUDA's fast or lean layout when it fits and otherwise
//!   a "spill" layout that keeps their prefix arrays in a device scratch
//!   region per threadgroup (`SPILL_GROUPS` threadgroups stride over the
//!   terminals). That scratch is the one allocation beyond CUDA's plan; it
//!   is counted in the budget, `device_bytes` and `estimate_device_bytes`.
//! - `mw_up_fold` sums the per-card reaches with one writer per card instead
//!   of shared-memory float atomics (MSL has no threadgroup atomic_float):
//!   the same terms in card order, deterministic.

use std::{cell::RefCell, collections::HashMap, sync::Arc};

use metal::{Buffer, CommandBuffer, CommandQueue, Device, MTLResourceUsage, ResourceRef};

pub use super::gpu_plan::{GpuBytes, MwGpuOptions};
use super::{
    game::MwSpot,
    gpu_plan::*,
    solver::{MwProgress, MwSolver},
    tree::{others, NP},
};
use crate::{
    cfr::{Algorithm, Discounts},
    gpu::{
        device as dev,
        rt::{dbuf, dzero, Args, DBuf, Kernel, Rec, Timing},
    },
    store::{Storage, Store},
};

#[cfg(test)]
mod tests;

/// Threads per threadgroup (a CUDA block), where the pipeline allows it.
const BLOCK: u64 = 128;
/// The showdown and ICM order kernels' launch bound.
const SHOW_BLOCK: u64 = 256;
/// Threadgroups of the spill layout (each owns a scratch region and strides
/// over the level's terminals).
const SPILL_GROUPS: u64 = 256;

const KERNELS: [&str; 10] = [
    "mw_copy_root",
    "mw_down_action",
    "mw_down_action_q",
    "mw_down_chance",
    "mw_up_fold",
    "mw_up_show",
    "mw_icm_order",
    "mw_up_chance",
    "mw_up_action",
    "mw_up_action_q",
];

/// Profile names, by timing slot (CUDA's names).
const PROFILE_NAMES: [&str; 10] = [
    "copy_root",
    "down_action",
    "down_action_q",
    "down_chance",
    "up_fold",
    "up_show",
    "icm_order",
    "up_chance",
    "up_action",
    "up_action_q",
];

/// Kernel arguments as the C struct the kernel takes at buffer 0: CUDA's
/// argument list in CUDA's order, buffers as GPU addresses (0 = null).
/// Binding marks every buffer resident for the dispatch.
struct Pack<'b> {
    bytes: Vec<u8>,
    res: Vec<&'b ResourceRef>,
}

impl<'b> Pack<'b> {
    fn new() -> Self {
        Pack {
            bytes: Vec::with_capacity(320),
            res: Vec::with_capacity(40),
        }
    }

    fn align(&mut self, n: usize) {
        while !self.bytes.len().is_multiple_of(n) {
            self.bytes.push(0);
        }
    }

    /// A pointer argument.
    fn p(mut self, b: &'b Buffer) -> Self {
        self.align(8);
        self.bytes.extend_from_slice(&b.gpu_address().to_le_bytes());
        self.res.push(b);
        self
    }

    /// A pointer argument that may be null.
    fn opt(mut self, b: Option<&'b Buffer>) -> Self {
        match b {
            Some(b) => self.p(b),
            None => {
                self.align(8);
                self.bytes.extend_from_slice(&0u64.to_le_bytes());
                self
            }
        }
    }

    fn i(mut self, v: i32) -> Self {
        self.align(4);
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    /// A float array by value (`float x[N]` in the struct).
    fn floats(mut self, v: &[f32]) -> Self {
        self.align(4);
        for x in v {
            self.bytes.extend_from_slice(&x.to_le_bytes());
        }
        self
    }

    fn bind(mut self, a: &mut Args) {
        self.align(8);
        let enc = a.encoder();
        enc.set_bytes(0, self.bytes.len() as u64, self.bytes.as_ptr().cast());
        enc.use_resources(&self.res, MTLResourceUsage::Read | MTLResourceUsage::Write);
    }
}

struct Kernels {
    copy_root: Kernel,
    down_action: Kernel,
    down_action_q: Kernel,
    down_chance: Kernel,
    up_fold: Kernel,
    up_show: Kernel,
    icm_order: Kernel,
    up_chance: Kernel,
    up_action: Kernel,
    up_action_q: Kernel,
}

/// Threadgroup-memory layouts of the showdown and ICM order kernels.
#[derive(Clone, Copy, Debug)]
struct TgLayout {
    /// mw_up_show: 0 fast, 1 lean (CUDA's), 2 spill.
    show: i32,
    /// mw_icm_order keeps its prefix arrays in device scratch.
    icm_spill: bool,
    /// Scratch floats per spill threadgroup (0: no spill).
    stride: usize,
}

impl TgLayout {
    /// Layouts for a spot whose rivers list at most `max_sorted` hands per
    /// player, given the threadgroup memory a kernel can still ask for.
    /// `spill` (or `SOLVER_METAL_SPILL=1`) forces the spill layouts.
    fn choose(
        max_sorted: &[usize; NP],
        show_avail: u64,
        icm_avail: u64,
        icm: bool,
        spill: bool,
    ) -> TgLayout {
        let env = |k: &str| std::env::var(k).map(|v| v == "1").unwrap_or(false);
        let force = spill || env("SOLVER_METAL_SPILL");
        let fits = |lean: bool| {
            (0..NP).all(|p| show_shared_bytes(max_sorted, p, lean) as u64 <= show_avail)
        };
        let show = if force {
            2
        } else if !env("SOLVER_SHOW_LEAN") && fits(false) {
            0
        } else if fits(true) {
            1
        } else {
            2
        };
        let icm_spill = icm
            && (force || (0..NP).any(|p| icm_order_shared_bytes(max_sorted, p) as u64 > icm_avail));
        let mut stride = 0;
        for p in 0..NP {
            let (q, r) = others(p);
            if show == 2 {
                stride = stride.max(4 * max_sorted[q] + 3 * max_sorted[r]);
            }
            if icm_spill {
                stride = stride.max(3 * max_sorted[q] + 9 * max_sorted[r]);
            }
        }
        TgLayout {
            show,
            icm_spill,
            stride,
        }
    }

    /// Device bytes of the spill scratch.
    fn spill_bytes(&self) -> u64 {
        SPILL_GROUPS * self.stride as u64 * 4
    }
}

/// Most hands a river's sorted list holds, per player (`Plan::max_sorted`
/// before a plan exists).
fn max_sorted_of(spot: &MwSpot, river_keys: &[usize]) -> [usize; NP] {
    let mut m = [0usize; NP];
    for &key in river_keys {
        if let Some(ev) = spot.river.entries[key].as_deref() {
            for (m, sorted) in m.iter_mut().zip(&ev.sorted) {
                *m = (*m).max(sorted.len());
            }
        }
    }
    m
}

/// Threadgroup memory the showdown and ICM order kernels can ask for at run
/// time (the device's limit less their static arrays).
fn tg_avail(device: &Device, k_show: &Kernel, k_icm: &Kernel) -> (u64, u64) {
    let max = device.max_threadgroup_memory_length();
    (
        max.saturating_sub(k_show.pso.static_threadgroup_memory_length()),
        max.saturating_sub(k_icm.pso.static_threadgroup_memory_length()),
    )
}

/// Device memory a spot needs: (fully resident with f32 arenas, smallest
/// workable plan), the CUDA plan plus Metal's spill scratch.
pub fn estimate_device_bytes(spot: &MwSpot, algo: Algorithm) -> (u64, u64) {
    estimate_device_bytes_plus(spot, algo, |term| {
        let max_sorted = max_sorted_of(spot, &term.river_keys);
        spill_extra(spot, &max_sorted).unwrap_or(0)
    })
}

/// Spill scratch bytes on this device (None without a device).
fn spill_extra(spot: &MwSpot, max_sorted: &[usize; NP]) -> Option<u64> {
    let device = dev::device().ok()?;
    let p = dev::pipelines(&device, include_str!("mw.metal"), &KERNELS).ok()?;
    let show = Kernel::new(&p, "mw_up_show", SHOW_BLOCK).ok()?;
    let icm = Kernel::new(&p, "mw_icm_order", SHOW_BLOCK).ok()?;
    let (sa, ia) = tg_avail(&device, &show, &icm);
    Some(TgLayout::choose(max_sorted, sa, ia, spot.icm.is_some(), false).spill_bytes())
}

enum DevArenas {
    F32 {
        reg: [DBuf; NP],
        str: [DBuf; NP],
        prd: Option<[DBuf; NP]>,
    },
    Q {
        reg: [DBuf; NP],
        str: [DBuf; NP],
        prd: Option<[DBuf; NP]>,
        rsc: [DBuf; NP],
        ssc: [DBuf; NP],
        psc: Option<[DBuf; NP]>,
    },
}

struct Bufs {
    action: DBuf,
    chance: DBuf,
    edge_par: DBuf,
    edge_chi: DBuf,
    edge_card: DBuf,
    fold: DBuf,
    show: DBuf,
    node_player: DBuf,
    node_na: DBuf,
    node_off: DBuf,
    node_cs: DBuf,
    node_cdiv: DBuf,
    node_class: DBuf,
    node_river: DBuf,
    children: DBuf,
    cfv_slot: DBuf,
    cfv: DBuf,
    reach_slot: [DBuf; NP],
    reach: [DBuf; NP],
    weights: [DBuf; NP],
    c1: [DBuf; NP],
    c2: [DBuf; NP],
    mask: [DBuf; NP],
    same: [DBuf; NP],
    coef: DBuf,
    ocoef: DBuf,
    srt_off: [DBuf; NP],
    srt_str: [DBuf; NP],
    srt_idx: [DBuf; NP],
    cpos_off: [DBuf; NP],
    cpos: [DBuf; NP],
    rank_pair: DBuf,
    lock_off: DBuf,
    lock_sigma: DBuf,
    /// Scratch of the spill layout (None when shared memory holds it all).
    spill: Option<DBuf>,
    arenas: DevArenas,
}

/// `v` on the device, or `len` zeros when it is empty (kernels never read
/// the arena of a player without decisions, but allocations must be
/// non-empty).
fn upload<T: Copy>(device: &Device, v: &[T], len: usize) -> DBuf {
    if v.is_empty() {
        dzero(device, len.max(1) * std::mem::size_of::<T>())
    } else {
        dbuf(device, v)
    }
}

/// Per-kernel wall time (seconds) and launch count while profiling.
type Prof = HashMap<&'static str, (f64, u64)>;

pub struct MwGpuSolver {
    pub spot: Arc<MwSpot>,
    pub iteration: u32,
    pub algo: Algorithm,
    pub storage: Storage,
    _device: Device,
    queue: CommandQueue,
    _pipelines: Arc<dev::Pipelines>,
    k: Kernels,
    /// ICM spots only: corrections for the opponents' order.
    icm: bool,
    sweeps: Vec<Sweep>,
    nh: [i32; NP],
    nh_max: i32,
    max_sorted: [usize; NP],
    show_threads: Option<u32>,
    tg: TgLayout,
    bufs: Bufs,
    bytes: GpuBytes,
    /// Reach buffers hold current-strategy reaches for every player.
    reach_current: bool,
    /// {pos, neg, strat, iteration bits} of the iteration being recorded.
    disc: [f32; 4],
    /// The last iteration's command buffer while the GPU may still run it.
    pending: Option<CommandBuffer>,
    /// Per-kernel wall time and launch count while profiling.
    prof: Option<RefCell<Prof>>,
}

impl MwGpuSolver {
    /// Fresh solver (zero regrets) for `spot`.
    pub fn new(spot: Arc<MwSpot>, algo: Algorithm) -> Result<MwGpuSolver, String> {
        Self::build(spot, algo, None, &MwGpuOptions::default(), false)
    }

    pub fn with_options(
        spot: Arc<MwSpot>,
        algo: Algorithm,
        opts: &MwGpuOptions,
    ) -> Result<MwGpuSolver, String> {
        Self::build(spot, algo, None, opts, false)
    }

    /// Continue from a CPU solver's state (any storage; locks unsupported).
    pub fn from_solver(s: &MwSolver) -> Result<MwGpuSolver, String> {
        Self::from_solver_with(s, &MwGpuOptions::default())
    }

    pub fn from_solver_with(s: &MwSolver, opts: &MwGpuOptions) -> Result<MwGpuSolver, String> {
        if !s.locks.is_empty() {
            return Err("the GPU solver does not support node locks yet".into());
        }
        let mut g = Self::build(s.spot.clone(), s.algo, Some(s), opts, false)?;
        g.iteration = s.iteration;
        Ok(g)
    }

    fn build(
        spot: Arc<MwSpot>,
        algo: Algorithm,
        init: Option<&MwSolver>,
        opts: &MwGpuOptions,
        spill: bool,
    ) -> Result<MwGpuSolver, String> {
        let layout = Layout::build(&spot)?;
        let term = terminals(&spot, &layout);
        let device = dev::device()?;
        let pipelines = dev::pipelines(&device, include_str!("mw.metal"), &KERNELS)?;
        let kern = |name: &str, block: u64| Kernel::new(&pipelines, name, block);
        let k = Kernels {
            copy_root: kern("mw_copy_root", BLOCK)?,
            down_action: kern("mw_down_action", BLOCK)?,
            down_action_q: kern("mw_down_action_q", BLOCK)?,
            down_chance: kern("mw_down_chance", BLOCK)?,
            up_fold: kern("mw_up_fold", BLOCK)?,
            up_show: kern("mw_up_show", SHOW_BLOCK)?,
            icm_order: kern("mw_icm_order", SHOW_BLOCK)?,
            up_chance: kern("mw_up_chance", BLOCK)?,
            up_action: kern("mw_up_action", BLOCK)?,
            up_action_q: kern("mw_up_action_q", BLOCK)?,
        };
        // The block scans take CUDA's 32-wide warps as SIMD-groups.
        for x in [&k.up_show, &k.icm_order] {
            if x.pso.thread_execution_width() != 32 {
                return Err(format!(
                    "metal: SIMD-groups of {} threads (the kernels need 32)",
                    x.pso.thread_execution_width()
                ));
            }
        }
        let fold_shared = 2 * 2704 * 4;
        if k.up_fold.pso.static_threadgroup_memory_length() + fold_shared
            > device.max_threadgroup_memory_length()
        {
            return Err("metal: the fold kernel needs more threadgroup memory".into());
        }
        let max_sorted = max_sorted_of(&spot, &term.river_keys);
        let (show_avail, icm_avail) = tg_avail(&device, &k.up_show, &k.icm_order);
        let tg = TgLayout::choose(
            &max_sorted,
            show_avail,
            icm_avail,
            spot.icm.is_some(),
            spill,
        );
        // Both spill layouts keep Pq and Pr in threadgroup memory.
        if tg.stride > 0 && fold_shared > show_avail.min(icm_avail) {
            return Err("metal: the showdown kernel needs more threadgroup memory".into());
        }
        let extra = tg.spill_bytes();

        let budget = match opts.budget_bytes {
            Some(b) => b,
            None => {
                let total = device.recommended_max_working_set_size();
                let free = total.saturating_sub(device.current_allocated_size());
                device_budget(free, total)
            }
        };
        // The spill scratch is allocated whatever the plan: plan in the rest.
        let (storage, groups, bytes) = choose(
            &spot,
            &layout,
            algo,
            budget.saturating_sub(extra),
            opts,
            term.river_keys.len(),
        )?;
        let plan = Plan::build(&spot, &layout, term, &groups)?;
        drop(layout);
        debug_assert_eq!(plan.max_sorted, max_sorted);
        let max_buf = device.max_buffer_length();
        let biggest = (0..NP)
            .map(|p| spot.tree.data_size[p] * 4)
            .chain([(plan.cfv_slots.max(1) * nh_max_of(&spot) * 4) as u64])
            .max()
            .unwrap_or(0);
        if biggest > max_buf {
            return Err(format!(
                "metal: a {:.1} GB buffer exceeds the device's largest ({:.1} GB)",
                biggest as f64 / 1e9,
                max_buf as f64 / 1e9
            ));
        }

        let up32 = |v: &[u32]| upload(&device, v, 1);
        let upi = |v: &[i32]| upload(&device, v, 1);
        let up64 = |v: &[u64]| upload(&device, v, 1);
        let upf = |v: &[f32]| upload(&device, v, 1);
        let three32 = |v: &[Vec<u32>; NP]| [up32(&v[0]), up32(&v[1]), up32(&v[2])];

        let nh: [usize; NP] = std::array::from_fn(|p| spot.hands[p].len());
        let nh_max = *nh.iter().max().unwrap();
        let HandTables { c1, c2, mask, same } = HandTables::build(&spot);

        let arenas = upload_arenas(&device, &spot, storage, algo, init);
        let nn = spot.tree.nodes.len();
        let bufs = Bufs {
            action: up32(&plan.action),
            chance: up32(&plan.chance),
            edge_par: up32(&plan.edge_par),
            edge_chi: up32(&plan.edge_chi),
            edge_card: up32(&plan.edge_card),
            fold: up32(&plan.fold),
            show: up32(&plan.show),
            node_player: upi(&plan.node_player),
            node_na: upi(&plan.node_na),
            node_off: up64(&plan.node_off),
            node_cs: up32(&plan.node_cs),
            node_cdiv: upf(&plan.node_cdiv),
            node_class: upi(&plan.node_class),
            node_river: upi(&plan.node_river),
            children: up32(&spot.tree.children),
            cfv_slot: up32(&plan.cfv_slot),
            cfv: dzero(&device, plan.cfv_slots.max(1) * nh_max * 4),
            reach_slot: three32(&plan.reach_slot),
            reach: std::array::from_fn(|k| dzero(&device, plan.reach_slots[k] * nh[k] * 4)),
            weights: std::array::from_fn(|k| upf(&spot.weights[k])),
            c1: three32(&c1),
            c2: three32(&c2),
            mask: [up64(&mask[0]), up64(&mask[1]), up64(&mask[2])],
            same: three32(&same),
            coef: upf(&plan.coef),
            ocoef: upf(&plan.ocoef),
            srt_off: three32(&plan.srt_off),
            srt_str: three32(&plan.srt_str),
            srt_idx: three32(&plan.srt_idx),
            cpos_off: three32(&plan.cpos_off),
            cpos: three32(&plan.cpos),
            rank_pair: up32(&plan.rank_pair),
            lock_off: dbuf(&device, &vec![-1i64; nn]),
            lock_sigma: dzero(&device, 4),
            spill: (extra > 0).then(|| dzero(&device, extra as usize)),
            arenas,
        };

        let queue = device.new_command_queue();
        Ok(MwGpuSolver {
            iteration: 0,
            algo,
            storage,
            icm: spot.icm.is_some(),
            sweeps: plan.sweeps,
            nh: nh.map(|x| x as i32),
            nh_max: nh_max as i32,
            max_sorted: plan.max_sorted,
            show_threads: std::env::var("SOLVER_SHOW_THREADS")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|t| t.div_ceil(32) * 32)
                .filter(|&t| (32..=256).contains(&t)),
            tg,
            bufs,
            bytes,
            reach_current: false,
            disc: [0.0; 4],
            pending: None,
            prof: None,
            spot,
            _device: device,
            queue,
            _pipelines: pipelines,
            k,
        })
    }

    /// Device bytes of the plan, Metal's spill scratch included.
    pub fn device_bytes(&self) -> u64 {
        self.bytes.total() + self.tg.spill_bytes()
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
            "Metal, {s} arenas, {:.2} GB on the GPU{groups}",
            self.device_bytes() as f64 / 1e9
        )
    }

    /// Time every kernel (waiting for each dispatch). For tuning only.
    pub fn set_profiling(&mut self, on: bool) {
        self.prof = on.then(Default::default);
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

    fn rec<'a>(&self, timing: Option<Timing<'a>>) -> Rec<'a> {
        Rec::new(&self.queue, timing, [0.0; 3])
    }

    /// Wait for the in-flight iteration (if any) and surface its failure.
    fn settle(&mut self) -> Result<(), String> {
        if let Some(cmd) = self.pending.take() {
            cmd.wait_until_completed();
            dev::completed(&cmd)?;
        }
        Ok(())
    }

    /// Commit `rec` and wait for it (and everything queued before it).
    fn finish(&mut self, rec: Rec) -> Result<(), String> {
        let cmd = rec.commit();
        cmd.wait_until_completed();
        self.settle()?;
        dev::completed(&cmd)
    }

    /// `groups` threadgroups of `width` threads (a CUDA launch of `blocks`
    /// blocks).
    fn go(
        rec: &mut Rec,
        k: &Kernel,
        slot: usize,
        groups: u64,
        width: u64,
        tg_bytes: u64,
        args: Pack,
    ) -> Result<(), String> {
        rec.launch_grid(k, Some(slot), (groups, 1, 1), width, tg_bytes, |a| {
            args.bind(a)
        })
    }

    fn copy_root(&self, rec: &mut Rec) -> Result<(), String> {
        let b = &self.bufs;
        let [nh0, nh1, nh2] = self.nh;
        let a = Pack::new()
            .p(&b.weights[0])
            .p(&b.weights[1])
            .p(&b.weights[2])
            .p(&b.reach[0])
            .p(&b.reach[1])
            .p(&b.reach[2])
            .i(nh0)
            .i(nh1)
            .i(nh2);
        Self::go(rec, &self.k.copy_root, 0, 8, self.k.copy_root.width, 0, a)
    }

    fn down_edges(&self, rec: &mut Rec, sp: Span, only: i32) -> Result<(), String> {
        if sp.count == 0 {
            return Ok(());
        }
        let b = &self.bufs;
        let [nh0, nh1, nh2] = self.nh;
        let a = Pack::new()
            .p(&b.edge_par)
            .p(&b.edge_chi)
            .p(&b.edge_card)
            .i(sp.start)
            .i(sp.count)
            .i(only)
            .p(&b.reach_slot[0])
            .p(&b.reach_slot[1])
            .p(&b.reach_slot[2])
            .p(&b.mask[0])
            .p(&b.mask[1])
            .p(&b.mask[2])
            .p(&b.reach[0])
            .p(&b.reach[1])
            .p(&b.reach[2])
            .i(nh0)
            .i(nh1)
            .i(nh2);
        let k = &self.k.down_chance;
        Self::go(rec, k, 3, sp.count as u64, k.width, 0, a)
    }

    /// Down sweep of one sweep. mode 0 uses current strategies, 1 average
    /// strategies. only >= 0 recomputes just that player's reach.
    fn down(&self, rec: &mut Rec, s: usize, mode: i32, only: i32) -> Result<(), String> {
        let b = &self.bufs;
        let [nh0, nh1, nh2] = self.nh;
        let sw = &self.sweeps[s];
        self.down_edges(rec, sw.entry, only)?;
        for ls in &sw.levels {
            let sp = ls.action;
            if sp.count > 0 {
                let head = Pack::new()
                    .p(&b.action)
                    .i(sp.start)
                    .i(sp.count)
                    .i(mode)
                    .i(only)
                    .p(&b.node_player)
                    .p(&b.node_na)
                    .p(&b.node_off)
                    .p(&b.node_cs)
                    .p(&b.children)
                    .p(&b.reach_slot[0])
                    .p(&b.reach_slot[1])
                    .p(&b.reach_slot[2]);
                match &b.arenas {
                    DevArenas::F32 { reg, str, prd } => {
                        let pr = |k: usize| prd.as_ref().map(|x| &*x[k]);
                        let a = head
                            .p(&reg[0])
                            .p(&reg[1])
                            .p(&reg[2])
                            .opt(pr(0))
                            .opt(pr(1))
                            .opt(pr(2))
                            .p(&str[0])
                            .p(&str[1])
                            .p(&str[2])
                            .p(&b.lock_sigma)
                            .p(&b.lock_off)
                            .p(&b.reach[0])
                            .p(&b.reach[1])
                            .p(&b.reach[2])
                            .i(nh0)
                            .i(nh1)
                            .i(nh2);
                        let k = &self.k.down_action;
                        Self::go(rec, k, 1, sp.count as u64, k.width, 0, a)?;
                    }
                    DevArenas::Q {
                        reg,
                        str,
                        prd,
                        rsc,
                        psc,
                        ..
                    } => {
                        let pr = |k: usize| prd.as_ref().map(|x| &*x[k]);
                        let ps = |k: usize| psc.as_ref().map(|x| &*x[k]);
                        let a = head
                            .p(&reg[0])
                            .p(&reg[1])
                            .p(&reg[2])
                            .opt(pr(0))
                            .opt(pr(1))
                            .opt(pr(2))
                            .p(&str[0])
                            .p(&str[1])
                            .p(&str[2])
                            .p(&rsc[0])
                            .p(&rsc[1])
                            .p(&rsc[2])
                            .opt(ps(0))
                            .opt(ps(1))
                            .opt(ps(2))
                            .p(&b.reach[0])
                            .p(&b.reach[1])
                            .p(&b.reach[2])
                            .i(nh0)
                            .i(nh1)
                            .i(nh2);
                        let k = &self.k.down_action_q;
                        Self::go(rec, k, 2, sp.count as u64, k.width, 0, a)?;
                    }
                }
            }
            self.down_edges(rec, ls.edge, only)?;
        }
        Ok(())
    }

    /// The river tables both terminal kernels take, from `srt_offp` to
    /// `c2r` (CUDA's order).
    fn river_args<'b>(&'b self, a: Pack<'b>, p: usize) -> Pack<'b> {
        let b = &self.bufs;
        let (q, r) = others(p);
        a.p(&b.srt_off[p])
            .p(&b.srt_str[p])
            .p(&b.srt_idx[p])
            .p(&b.srt_off[q])
            .p(&b.srt_str[q])
            .p(&b.srt_idx[q])
            .p(&b.srt_off[r])
            .p(&b.srt_str[r])
            .p(&b.srt_idx[r])
            .p(&b.cpos_off[q])
            .p(&b.cpos[q])
            .p(&b.cpos_off[r])
            .p(&b.cpos[r])
            .p(&b.rank_pair)
            .p(&b.c1[p])
            .p(&b.c2[p])
            .p(&b.c1[q])
            .p(&b.c2[q])
            .p(&b.c1[r])
            .p(&b.c2[r])
    }

    /// Threads and threadgroups of a showdown / ICM order launch over
    /// `count` terminals: one terminal per threadgroup, or `SPILL_GROUPS`
    /// threadgroups striding over them in the spill layout.
    fn terminal_grid(&self, k: &Kernel, count: i32, spill: bool, threads: u32) -> (u64, u64) {
        let cap = k.pso.max_total_threads_per_threadgroup() / 32 * 32;
        let width = (threads as u64).min(cap);
        let groups = if spill {
            (count as u64).min(SPILL_GROUPS)
        } else {
            count as u64
        };
        (groups, width)
    }

    /// Up sweep of one sweep for traverser p. mode 0: CFR update, 1: best
    /// response, 2: average strategy. The root's values end in cfv slot 0.
    fn up(&self, rec: &mut Rec, s: usize, p: usize, mode: i32) -> Result<(), String> {
        let b = &self.bufs;
        let (q, r) = others(p);
        let (pi, qi, ri) = (p as i32, q as i32, r as i32);
        let (nh_p, nh_q, nh_r, nh_max) = (self.nh[p], self.nh[q], self.nh[r], self.nh_max);
        let fold_shared = 2 * 2704 * 4;
        let lean = self.tg.show;
        let show_shared = if lean == 2 {
            2 * 2704 * 4
        } else {
            show_shared_bytes(&self.max_sorted, p, lean == 1) as u64
        };
        let icm_shared = if self.tg.icm_spill {
            2 * 2704 * 4
        } else {
            icm_order_shared_bytes(&self.max_sorted, p) as u64
        };
        // One thread per hand of p in whole warps, at most 256 (the kernel's
        // launch bound; SOLVER_SHOW_THREADS overrides, for tuning).
        let show_threads = self
            .show_threads
            .unwrap_or(((nh_p as u32).div_ceil(32) * 32).clamp(64, 256));
        let stride = self.tg.stride as i32;
        for ls in self.sweeps[s].levels.iter().rev() {
            let sp = ls.fold;
            if sp.count > 0 {
                let a = Pack::new()
                    .p(&b.fold)
                    .i(sp.start)
                    .i(sp.count)
                    .i(pi)
                    .i(qi)
                    .i(ri)
                    .p(&b.node_class)
                    .p(&b.coef)
                    .p(&b.reach_slot[q])
                    .p(&b.reach_slot[r])
                    .p(&b.reach[q])
                    .p(&b.reach[r])
                    .p(&b.c1[p])
                    .p(&b.c2[p])
                    .p(&b.c1[q])
                    .p(&b.c2[q])
                    .p(&b.c1[r])
                    .p(&b.c2[r])
                    .p(&b.same[p])
                    .p(&b.cfv_slot)
                    .p(&b.cfv)
                    .i(nh_p)
                    .i(nh_q)
                    .i(nh_r)
                    .i(nh_max);
                let k = &self.k.up_fold;
                Self::go(rec, k, 4, sp.count as u64, k.width, fold_shared, a)?;
            }
            let sp = ls.show;
            if sp.count > 0 {
                let a = Pack::new()
                    .p(&b.show)
                    .i(sp.start)
                    .i(sp.count)
                    .i(pi)
                    .i(qi)
                    .i(ri)
                    .p(&b.node_class)
                    .p(&b.coef)
                    .p(&b.node_river)
                    .p(&b.reach_slot[q])
                    .p(&b.reach_slot[r])
                    .p(&b.reach[q])
                    .p(&b.reach[r]);
                let a = self
                    .river_args(a, p)
                    .p(&b.same[p])
                    .p(&b.cfv_slot)
                    .p(&b.cfv)
                    .i(nh_p)
                    .i(nh_q)
                    .i(nh_r)
                    .i(nh_max)
                    .i(lean)
                    .opt(if lean == 2 { b.spill.as_deref() } else { None })
                    .i(stride);
                let k = &self.k.up_show;
                let (groups, width) = self.terminal_grid(k, sp.count, lean == 2, show_threads);
                Self::go(rec, k, 5, groups, width, show_shared, a)?;
                if self.icm {
                    let a = Pack::new()
                        .p(&b.show)
                        .i(sp.start)
                        .i(sp.count)
                        .i(pi)
                        .p(&b.node_class)
                        .p(&b.ocoef)
                        .p(&b.node_river)
                        .p(&b.reach_slot[q])
                        .p(&b.reach_slot[r])
                        .p(&b.reach[q])
                        .p(&b.reach[r]);
                    let spill = self.tg.icm_spill;
                    let a = self
                        .river_args(a, p)
                        .p(&b.cfv_slot)
                        .p(&b.cfv)
                        .i(nh_q)
                        .i(nh_r)
                        .i(nh_max)
                        .opt(if spill { b.spill.as_deref() } else { None })
                        .i(stride);
                    let k = &self.k.icm_order;
                    let (groups, width) = self.terminal_grid(k, sp.count, spill, show_threads);
                    Self::go(rec, k, 6, groups, width, icm_shared, a)?;
                }
            }
            let sp = ls.chance;
            if sp.count > 0 {
                let a = Pack::new()
                    .p(&b.chance)
                    .i(sp.start)
                    .i(sp.count)
                    .p(&b.node_cs)
                    .p(&b.children)
                    .p(&b.node_cdiv)
                    .p(&b.mask[p])
                    .p(&b.cfv_slot)
                    .p(&b.cfv)
                    .i(nh_p)
                    .i(nh_max);
                let k = &self.k.up_chance;
                Self::go(rec, k, 7, sp.count as u64, k.width, 0, a)?;
            }
            let sp = ls.action;
            if sp.count > 0 {
                let head = Pack::new()
                    .p(&b.action)
                    .i(sp.start)
                    .i(sp.count)
                    .i(pi)
                    .i(mode)
                    .p(&b.node_player)
                    .p(&b.node_na)
                    .p(&b.node_off)
                    .p(&b.node_cs)
                    .p(&b.children);
                match &b.arenas {
                    DevArenas::F32 { reg, str, prd } => {
                        let a = head
                            .p(&reg[p])
                            .opt(prd.as_ref().map(|x| &*x[p]))
                            .p(&str[p])
                            .p(&b.lock_sigma)
                            .p(&b.lock_off)
                            .p(&b.reach_slot[p])
                            .p(&b.reach[p])
                            .floats(&self.disc)
                            .p(&b.cfv_slot)
                            .p(&b.cfv)
                            .i(nh_p)
                            .i(nh_max);
                        let k = &self.k.up_action;
                        Self::go(rec, k, 8, sp.count as u64, k.width, 0, a)?;
                    }
                    DevArenas::Q {
                        reg,
                        str,
                        prd,
                        rsc,
                        ssc,
                        psc,
                    } => {
                        let a = head
                            .p(&reg[p])
                            .opt(prd.as_ref().map(|x| &*x[p]))
                            .p(&str[p])
                            .p(&rsc[p])
                            .opt(psc.as_ref().map(|x| &*x[p]))
                            .p(&ssc[p])
                            .p(&b.reach_slot[p])
                            .p(&b.reach[p])
                            .floats(&self.disc)
                            .p(&b.cfv_slot)
                            .p(&b.cfv)
                            .i(nh_p)
                            .i(nh_max);
                        let k = &self.k.up_action_q;
                        Self::go(rec, k, 9, sp.count as u64, k.width, 0, a)?;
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
    fn down_all(&self, rec: &mut Rec, mode: i32) -> Result<(), String> {
        self.copy_root(rec)?;
        for s in 0..self.sweeps.len() {
            self.down(rec, s, mode, -1)?;
        }
        Ok(())
    }

    /// Traversal p of one iteration: refresh the reach of the player updated
    /// last, then the CFR up sweep (groups first, then the root part).
    fn traversal(&self, rec: &mut Rec, p: usize) -> Result<(), String> {
        let refresh = ((p + 2) % NP) as i32;
        self.down(rec, 0, 0, refresh)?;
        let group_only = if self.groups_resident() { refresh } else { -1 };
        for s in 1..self.sweeps.len() {
            self.down(rec, s, 0, group_only)?;
            self.up(rec, s, p, 0)?;
        }
        self.up(rec, 0, p, 0)
    }

    pub fn iterate(&mut self) -> Result<(), String> {
        self.iteration += 1;
        let d = Discounts::for_iteration(self.algo, self.iteration);
        self.disc = [d.pos, d.neg, d.strat, f32::from_bits(self.iteration)];
        let first = !self.reach_current;
        self.reach_current = true;
        if self.prof.is_some() {
            self.settle()?;
            let mut ms = [0f64; KERNELS.len()];
            let mut launches = [0u32; KERNELS.len()];
            {
                let mut rec = self.rec(Some(Timing {
                    ms: &mut ms,
                    launches: &mut launches,
                }));
                if first {
                    self.down_all(&mut rec, 0)?;
                }
                for p in 0..NP {
                    self.traversal(&mut rec, p)?;
                }
                rec.finish()?;
            }
            if let Some(prof) = &self.prof {
                let mut prof = prof.borrow_mut();
                for (slot, name) in PROFILE_NAMES.iter().enumerate() {
                    if launches[slot] > 0 {
                        let x = prof.entry(name).or_insert((0.0, 0));
                        x.0 += ms[slot] / 1e3;
                        x.1 += launches[slot] as u64;
                    }
                }
            }
            return Ok(());
        }
        let mut rec = self.rec(None);
        if first {
            self.down_all(&mut rec, 0)?;
        }
        for p in 0..NP {
            self.traversal(&mut rec, p)?;
        }
        let cmd = rec.commit();
        // keep one iteration in flight while the next is recorded
        self.settle()?;
        self.pending = Some(cmd);
        Ok(())
    }

    /// Waits for queued work.
    pub fn synchronize(&self) -> Result<(), String> {
        if let Some(cmd) = &self.pending {
            cmd.wait_until_completed();
            dev::completed(cmd)?;
        }
        Ok(())
    }

    /// The root's values (level 0, slot 0) once `rec` has run.
    fn root_values(&mut self, rec: &mut Rec, p: usize) -> Result<Vec<f32>, String> {
        let done = std::mem::replace(rec, self.rec(None));
        self.finish(done)?;
        let nh = self.nh[p] as usize;
        // SAFETY: shared buffer, all GPU work finished.
        Ok(unsafe { self.bufs.cfv.host::<f32>() }[..nh].to_vec())
    }

    /// Root values for traverser p under the average strategies (mode 1: p
    /// best responds, 2: p plays its average).
    fn eval_values(&mut self, rec: &mut Rec, p: usize, mode: i32) -> Result<Vec<f32>, String> {
        for s in 1..self.sweeps.len() {
            if !self.groups_resident() {
                self.down(rec, s, 1, -1)?;
            }
            self.up(rec, s, p, mode)?;
        }
        self.up(rec, 0, p, mode)?;
        self.root_values(rec, p)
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
        let mut rec = self.rec(None);
        self.copy_root(&mut rec)?;
        self.down(&mut rec, 0, 1, -1)?;
        if self.groups_resident() {
            for s in 1..self.sweeps.len() {
                self.down(&mut rec, s, 1, -1)?;
            }
        }
        let mut best: [Vec<f32>; NP] = Default::default();
        let mut avg: [Vec<f32>; NP] = Default::default();
        for p in 0..NP {
            best[p] = self.eval_values(&mut rec, p, 1)?;
            avg[p] = self.eval_values(&mut rec, p, 2)?;
        }
        // the last recorder is empty
        rec.finish()?;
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
        self.synchronize()?;
        let mut s = MwSolver::new(self.spot.clone(), self.storage);
        s.algo = self.algo;
        s.iteration = self.iteration;
        let ds = self.spot.tree.data_size;
        let nn = self.spot.tree.nodes.len();
        // SAFETY (every `host` below): shared buffers, no GPU work in flight.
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
                        buf.as_mut_slice()
                            .copy_from_slice(&unsafe { dev.host::<f32>() }[..len]);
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
                            buf.as_mut_slice()
                                .copy_from_slice(&unsafe { pr[p].host::<f32>() }[..len]);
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
                        q.as_mut_slice()
                            .copy_from_slice(&unsafe { reg[p].host::<i16>() }[..len]);
                    }
                    scale
                        .as_mut_slice()
                        .copy_from_slice(&unsafe { rsc[p].host::<f32>() }[..nn]);
                    let Store::U16 { q, scale } = &mut s.strat[p] else {
                        unreachable!()
                    };
                    if len > 0 {
                        q.as_mut_slice()
                            .copy_from_slice(&unsafe { str[p].host::<u16>() }[..len]);
                    }
                    scale
                        .as_mut_slice()
                        .copy_from_slice(&unsafe { ssc[p].host::<f32>() }[..nn]);
                }
                if let (Some(pr), Some(ps)) = (prd, psc) {
                    let mut host: [Store; NP] = std::array::from_fn(|p| Store::i16(ds[p], nn));
                    for p in 0..NP {
                        let Store::I16 { q, scale } = &mut host[p] else {
                            unreachable!()
                        };
                        if ds[p] > 0 {
                            q.as_mut_slice()
                                .copy_from_slice(&unsafe { pr[p].host::<i16>() }[..ds[p] as usize]);
                        }
                        scale
                            .as_mut_slice()
                            .copy_from_slice(&unsafe { ps[p].host::<f32>() }[..nn]);
                    }
                    preds = Some(host);
                }
            }
        }
        s.preds = preds.map(Box::new);
        Ok(s)
    }
}

impl Drop for MwGpuSolver {
    fn drop(&mut self) {
        // buffers may be freed only after the GPU is done with them
        if let Some(cmd) = self.pending.take() {
            cmd.wait_until_completed();
        }
    }
}

fn nh_max_of(spot: &MwSpot) -> usize {
    spot.hands.iter().map(Vec::len).max().unwrap_or(0)
}

/// Device arenas: zeros, or uploaded from a CPU solver (converted to the
/// device storage when the modes differ).
fn upload_arenas(
    device: &Device,
    spot: &MwSpot,
    storage: Storage,
    algo: Algorithm,
    init: Option<&MwSolver>,
) -> DevArenas {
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
            let arena = |p: usize, which: usize| -> DBuf {
                let len = ds[p] as usize;
                match source(p, which) {
                    None => upload::<f32>(device, &[], len),
                    Some(store) => upload(device, &store_to_f32(spot, p, store, len), len),
                }
            };
            let three = |which: usize| -> [DBuf; NP] {
                [arena(0, which), arena(1, which), arena(2, which)]
            };
            DevArenas::F32 {
                reg: three(0),
                str: three(1),
                prd: if pcfr { Some(three(2)) } else { None },
            }
        }
        Storage::Compressed => {
            let signed = |p: usize, which: usize| -> (DBuf, DBuf) {
                let len = ds[p] as usize;
                match source(p, which) {
                    None => (
                        upload::<i16>(device, &[], len),
                        upload::<f32>(device, &[], nn),
                    ),
                    Some(Store::I16 { q, scale }) => (
                        upload(device, q.as_slice(), len),
                        upload(device, scale.as_slice(), nn),
                    ),
                    Some(store) => {
                        let (q, sc) = encode_signed(spot, p, store);
                        (upload(device, &q, len), upload(device, &sc, nn))
                    }
                }
            };
            let unsigned = |p: usize| -> (DBuf, DBuf) {
                let len = ds[p] as usize;
                match source(p, 1) {
                    None => (
                        upload::<u16>(device, &[], len),
                        upload::<f32>(device, &[], nn),
                    ),
                    Some(Store::U16 { q, scale }) => (
                        upload(device, q.as_slice(), len),
                        upload(device, scale.as_slice(), nn),
                    ),
                    Some(store) => {
                        let (q, sc) = encode_unsigned(spot, p, store);
                        (upload(device, &q, len), upload(device, &sc, nn))
                    }
                }
            };
            let [r0, r1, r2] = [signed(0, 0), signed(1, 0), signed(2, 0)];
            let [s0, s1, s2] = [unsigned(0), unsigned(1), unsigned(2)];
            let (prd, psc) = if pcfr {
                let [p0, p1, p2] = [signed(0, 2), signed(1, 2), signed(2, 2)];
                (Some([p0.0, p1.0, p2.0]), Some([p0.1, p1.1, p2.1]))
            } else {
                (None, None)
            };
            DevArenas::Q {
                reg: [r0.0, r1.0, r2.0],
                rsc: [r0.1, r1.1, r2.1],
                str: [s0.0, s1.0, s2.0],
                ssc: [s0.1, s1.1, s2.1],
                prd,
                psc,
            }
        }
    }
}
