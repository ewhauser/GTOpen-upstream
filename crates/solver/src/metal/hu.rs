//! Heads-up postflop CFR on Metal: a one-for-one port of the CUDA engine in
//! `gpu/mod.rs` (same plan, same layout and budget rules, same kernels in
//! `hu.metal`, same sweep order), so locks, least-exploitable fits, "trust
//! the read" and turn-grouped sweeps behave as they do on CUDA.
//!
//! Differences that are Metal's, not the math's:
//! - CUDA graphs become one command buffer per iteration (a serial compute
//!   encoder orders every dispatch, like one stream). `iterate` returns
//!   while the GPU works; anything that reads device state waits first.
//! - Apple GPUs share memory with the CPU, so arenas are staged straight into
//!   their device buffers and downloads read them in place: no pinned
//!   staging copy.
//! - Per-iteration discounts are bound with the dispatch (`set_bytes`)
//!   instead of living in a device buffer.

use metal::{
    Buffer, CommandBuffer, CommandQueue, ComputeCommandEncoder, ComputeCommandEncoderRef,
    ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};
use std::sync::Arc;

use super::{
    arena::{ArenaLayout, Staged},
    device as dev,
    layout::*,
    plan::{GpuPlan, LevelSpan, PlanOptions, SweepSpans},
};
use crate::cfr::{Algorithm, Discounts, Solver};

/// Threads per threadgroup (a CUDA block), where the pipeline allows it.
const BLOCK: u64 = 128;

/// The three per-iteration discounts: bound with each `up_action` dispatch
/// on Metal, a device buffer on CUDA, counted as one for the same totals.
const DISC_BYTES: u64 = 12;

const KERNELS: [&str; 13] = [
    "copy_root",
    "down_action",
    "down_chance",
    "up_fold",
    "up_show",
    "up_chance",
    "up_action",
    "copy_span",
    "up_action_eval",
    "fit_apply",
    "fit_dual",
    "rnr_mix",
    "restart_strat",
];

/// A pipeline and the threadgroup width it runs at: `BLOCK`, or the largest
/// power of two the compiled kernel allows (the reductions need a power of
/// two).
struct Kernel {
    pso: ComputePipelineState,
    width: u64,
}

impl Kernel {
    fn new(p: &dev::Pipelines, name: &str) -> Result<Self, String> {
        let pso = p.get(name)?.to_owned();
        let max = pso.max_total_threads_per_threadgroup().min(BLOCK);
        if max < 32 {
            return Err(format!(
                "metal: kernel {name} allows only {max} threads per threadgroup"
            ));
        }
        let width = 1u64 << (63 - max.leading_zeros());
        Ok(Kernel { pso, width })
    }
}

struct Kernels {
    copy_root: Kernel,
    down_action: Kernel,
    down_chance: Kernel,
    up_fold: Kernel,
    up_show: Kernel,
    up_chance: Kernel,
    up_action: Kernel,
    copy_span: Kernel,
    up_action_eval: Kernel,
    fit_apply: Kernel,
    fit_dual: Kernel,
    rnr_mix: Kernel,
    restart_strat: Kernel,
}

/// Kernel arguments in CUDA order: argument `i` is buffer index `i`.
struct Args<'e> {
    enc: &'e ComputeCommandEncoderRef,
    i: u64,
}

impl Args<'_> {
    fn b(&mut self, buf: &Buffer) -> &mut Self {
        self.enc.set_buffer(self.i, Some(buf), 0);
        self.i += 1;
        self
    }
    /// `buf` from element `off` (4-byte elements).
    fn b_at(&mut self, buf: &Buffer, off: usize) -> &mut Self {
        self.enc.set_buffer(self.i, Some(buf), (off * 4) as u64);
        self.i += 1;
        self
    }
    fn v<T: Copy>(&mut self, value: T) -> &mut Self {
        dev::bytes(self.enc, self.i, &value);
        self.i += 1;
        self
    }
}

/// Records dispatches into one command buffer. With a profile, every
/// dispatch is its own command buffer, committed and waited for, and its
/// wall time is charged to its kernel slot (like CUDA's `iterate_profiled`).
struct Rec<'a> {
    queue: CommandQueue,
    cmd: CommandBuffer,
    enc: ComputeCommandEncoder,
    prof: Option<&'a mut Profile>,
    /// [pos, neg, strat] discounts `up_action` reads.
    disc: [f32; 3],
}

impl<'a> Rec<'a> {
    fn new(queue: &CommandQueue, prof: Option<&'a mut Profile>, disc: [f32; 3]) -> Self {
        let cmd = queue.new_command_buffer().to_owned();
        let enc = cmd.new_compute_command_encoder().to_owned();
        Rec {
            queue: queue.clone(),
            cmd,
            enc,
            prof,
            disc,
        }
    }

    /// Dispatch `groups` threadgroups of `k`, with `tg_bytes` of dynamic
    /// threadgroup memory, after `set` binds the arguments. `slot`: the
    /// profile slot (`KERNEL_NAMES`), None for unprofiled kernels.
    fn launch(
        &mut self,
        k: &Kernel,
        slot: Option<usize>,
        groups: u64,
        tg_bytes: u64,
        set: impl FnOnce(&mut Args),
    ) -> Result<(), String> {
        if groups == 0 {
            return Ok(());
        }
        let t0 = self.prof.is_some().then(std::time::Instant::now);
        self.enc.set_compute_pipeline_state(&k.pso);
        set(&mut Args {
            enc: &self.enc,
            i: 0,
        });
        if tg_bytes > 0 {
            self.enc
                .set_threadgroup_memory_length(0, tg_bytes.next_multiple_of(16));
        }
        self.enc
            .dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(k.width, 1, 1));
        if let Some(t0) = t0 {
            self.enc.end_encoding();
            dev::finish(&self.cmd)?;
            if let (Some(slot), Some(pr)) = (slot, self.prof.as_deref_mut()) {
                pr.ms[slot] += t0.elapsed().as_secs_f64() * 1e3;
                pr.launches[slot] += 1;
            }
            self.cmd = self.queue.new_command_buffer().to_owned();
            self.enc = self.cmd.new_compute_command_encoder().to_owned();
        }
        Ok(())
    }

    /// End encoding and commit; the caller waits (or not).
    fn commit(self) -> CommandBuffer {
        self.enc.end_encoding();
        self.cmd.commit();
        self.cmd
    }
}

/// Buffers of a down sweep: the arenas whose sigma is played (regrets, or
/// strategy sums for evaluation), lock offsets, both reaches, and the hand
/// counts (0 = leave that player's reach untouched).
#[derive(Clone, Copy)]
struct DownArgs<'a> {
    arenas: [&'a Buffer; 2],
    locks: &'a Buffer,
    reach: [&'a Buffer; 2],
    nh: [i32; 2],
}

/// Buffers of an up sweep for traverser `p`.
#[derive(Clone, Copy)]
struct UpArgs<'a> {
    p: usize,
    /// None: the CFR update (`up_action`, fits); Some(mode): evaluation
    /// (`up_action_eval`: 0 best response, 1 average strategy).
    eval: Option<i32>,
    /// Evaluate the terminals (false only when reusing resident terminals).
    terminals: bool,
    /// Traverser's regrets (update, fits; unused in evaluation) and strategy
    /// (update target; the average played in evaluation mode 1).
    regrets: &'a Buffer,
    strat: &'a Buffer,
    locks: &'a Buffer,
    own_reach: &'a Buffer,
    opp_reach: &'a Buffer,
}

/// The free villain's device arenas ("trust the read").
struct FreeDev {
    villain: usize,
    regrets: DBuf,
    strat: DBuf,
}

pub struct GpuSolver {
    device: Device,
    queue: CommandQueue,
    _pipelines: Arc<dev::Pipelines>,
    k: Kernels,
    /// The last iteration's command buffer while the GPU may still run it.
    pending: Option<CommandBuffer>,

    // plan metadata kept host-side
    /// Levels of the first sweep (the whole tree unless grouped).
    num_levels: usize,
    nh: [i32; 2],
    nh_max: i32,
    /// Work-list spans: one sweep (resident), or the root part and then one
    /// sweep per first-layer card group (`GpuPlan::regroup`).
    sweeps: Vec<SweepSpans>,
    /// First-layer card groups (empty when resident).
    groups: Vec<Vec<u8>>,
    riv_max_cnt: [usize; 2],
    num_action_nodes: usize,

    // device: work lists
    d_action_nodes: DBuf,
    d_chance_parents: DBuf,
    d_chance_children: DBuf,
    d_chance_cards: DBuf,
    d_chance_nodes: DBuf,
    d_fold_nodes: DBuf,
    d_show_nodes: DBuf,
    // device: per-node
    d_node_player: DBuf,
    d_node_na: DBuf,
    d_node_data_off: DBuf,
    d_node_children_start: DBuf,
    d_node_twin: DBuf,
    d_node_tlose: DBuf,
    d_node_ttie: DBuf,
    /// See GpuPlan::payoff_stride.
    payoff_stride: usize,
    d_node_cdiv: DBuf,
    d_node_river_slot: DBuf,
    d_cc_start: DBuf,
    d_cc_count: DBuf,
    d_cc_card: DBuf,
    d_cc_child: DBuf,
    d_cc_perm: DBuf,
    d_hand_perm: [DBuf; 2],
    /// Orbit folding active: syncs must mark the CPU solver sym-dirty.
    iso_active: bool,
    d_rsrc: [DBuf; 2],
    d_children: DBuf,
    // device: hands
    d_fold_card_off: [DBuf; 2],
    d_fold_card_idx: [DBuf; 2],
    d_hand_c1: [DBuf; 2],
    d_hand_c2: [DBuf; 2],
    d_hand_mask: [DBuf; 2],
    d_same: [DBuf; 2],
    d_weights: [DBuf; 2],
    // device: river tables
    d_riv_off: [DBuf; 2],
    d_riv_cnt: [DBuf; 2],
    d_riv_idx: [DBuf; 2],
    d_riv_lower: [DBuf; 2],
    d_riv_upper: [DBuf; 2],
    d_riv_card_off: [DBuf; 2],
    d_riv_card_pos: [DBuf; 2],
    // device: locks (rebuilt via update_locks)
    d_lock_off: DBuf,
    d_lock_sigma: DBuf,
    /// `d_lock_off` with the profile (read) locks removed: the free
    /// villain's view under "trust the read" (rnr.rs).
    d_lock_off_free: DBuf,
    /// The dial while it changes the solve (`Solver::rnr_active`).
    rnr: Option<crate::rnr::Trust>,
    /// The read villain's reach (same slot layout as his `d_reach`),
    /// allocated while the dial is active or a readout needs it.
    d_reach_read: Option<DBuf>,
    /// The free villain's own regret and strategy arenas while the dial is
    /// on (`Solver`'s `FreeArenas`; same layout as his main arenas).
    d_free: Option<FreeDev>,
    /// `Solver::average_epoch` this solve's averages belong to.
    average_epoch: u32,
    // least-exploitable fits (rebuilt via update_fits; see fit.rs)
    /// Device arena offset per node (u64::MAX = not traversed).
    h_node_data_off: Vec<u64>,
    /// Level of each traversed action node (u32::MAX otherwise).
    h_node_level: Vec<u32>,
    /// Fit nodes in device order.
    fit_nodes: Vec<u32>,
    /// Per player, per level: span of `d_fit_order` holding its fits.
    fit_spans: [Vec<LevelSpan>; 2],
    d_fit: DBuf,
    d_fit_node: DBuf,
    d_fit_order: DBuf,
    // device: solver state
    d_regrets: [DBuf; 2],
    d_strat: [DBuf; 2],
    /// Floats in each player's arenas.
    arena_len: [usize; 2],
    d_reach: [DBuf; 2],
    /// Floats in each player's reach buffer.
    reach_len: [usize; 2],
    d_cfv_slot: DBuf,
    d_cfv: DBuf,
    d_eval_roots: DBuf,
    arena_layout: [ArenaLayout; 2],
    /// Terminal cfvs share the per-level scratch: every evaluation recomputes
    /// terminals instead of reusing them (`eval_up_with`).
    terminal_scratch: bool,
    /// Whole-tree action arenas (vs. the compact packing).
    full_arenas: bool,
    /// `with_options`' budget, also enforced after construction by
    /// `update_locks`, `update_fits` and `ensure_reach_read`; None for `new` /
    /// `new_with_budget` (the budget is checked at construction only).
    budget: Option<u64>,

    pub iteration: u32,
    pub algo: Algorithm,
}

// Metal objects are thread-safe reference-counted handles; the solver is
// used from one thread at a time (the server's solve thread).
unsafe impl Send for GpuSolver {}

/// A device buffer and its logical size: what CUDA would allocate (Metal
/// never allocates fewer than 16 bytes), so the accounting and the
/// estimates are the CUDA engine's to the byte.
struct DBuf {
    buf: Buffer,
    bytes: u64,
}

impl std::ops::Deref for DBuf {
    type Target = Buffer;
    fn deref(&self) -> &Buffer {
        &self.buf
    }
}

fn dbuf<T: Copy>(device: &Device, data: &[T]) -> DBuf {
    DBuf {
        buf: dev::buffer_from(device, data),
        bytes: std::mem::size_of_val(data) as u64,
    }
}

fn dzero(device: &Device, bytes: usize) -> DBuf {
    DBuf {
        buf: dev::zeroed(device, bytes),
        bytes: bytes as u64,
    }
}

/// Shared storage for `len` floats, contents undefined.
fn dfloats(device: &Device, len: usize) -> DBuf {
    DBuf {
        buf: device.new_buffer(
            (len * 4).max(16) as u64,
            MTLResourceOptions::StorageModeShared,
        ),
        bytes: len as u64 * 4,
    }
}

fn up_u32(device: &Device, v: &[u32]) -> DBuf {
    dbuf(device, v)
}

impl GpuSolver {
    pub fn new(solver: &Solver) -> Result<GpuSolver, String> {
        Self::new_with_budget(solver, u64::MAX)
    }

    /// The upstream layout and budget rule: terminal cfvs resident, and the
    /// check counts staging + arenas + read extras + 512 MiB (not the tables).
    /// [`GpuSolver::with_options`] is the general form.
    pub fn new_with_budget(solver: &Solver, budget_bytes: u64) -> Result<GpuSolver, String> {
        let o = HuGpuOptions {
            budget_bytes: Some(budget_bytes),
            terminal_scratch: Some(false),
            full_arenas: None,
            max_cards_per_group: Some(0),
        };
        Self::construct(solver, &o, true)
    }

    /// Build with explicit layout options (see [`HuGpuOptions`]); the budget
    /// check counts every device buffer including the tables.
    pub fn with_options(solver: &Solver, o: &HuGpuOptions) -> Result<GpuSolver, String> {
        Self::construct(solver, o, false)
    }

    /// The app's constructor: the normal layout whenever it fits
    /// `budget_bytes`, otherwise the low-memory layouts of
    /// [`GpuSolver::with_options`] (terminal cfvs in the scratch, then the
    /// fewest first-layer card groups that fit). Solves with node locks,
    /// least-exploitable fits or "trust the read" have no low-memory layout.
    pub fn new_auto(solver: &Solver, budget_bytes: u64) -> Result<GpuSolver, String> {
        let normal = match Self::new_with_budget(solver, budget_bytes) {
            Ok(gpu) => return Ok(gpu),
            Err(err) => err,
        };
        if !solver.locks.is_empty() || solver.has_fits() || solver.rnr_active().is_some() {
            return Err(normal);
        }
        Self::with_options(solver, &low_memory_options(Some(budget_bytes), None)).map_err(|low| {
            // too big even one card at a time: name that need, the one that decided it
            match low.strip_suffix(ONE_CARD_PER_GROUP) {
                Some(need) => format!("{need} even a part at a time"),
                None => normal,
            }
        })
    }

    fn construct(
        solver: &Solver,
        o: &HuGpuOptions,
        legacy_budget: bool,
    ) -> Result<GpuSolver, String> {
        if solver.algo == Algorithm::PcfrPlus {
            return Err("GPU solver supports dcfr/cfr+ only".into());
        }
        let mut terminal_scratch = o
            .terminal_scratch
            .unwrap_or_else(|| auto_terminal_scratch(solver));
        let budget_bytes = o
            .budget_bytes
            .unwrap_or_else(|| vram_info_mb().map_or(u64::MAX, |(free, _)| free * 1_000_000));

        let mut plan = GpuPlan::build_with(
            &solver.spot,
            solver.use_isomorphism,
            &PlanOptions { terminal_scratch },
        );
        let f32_store = solver.storage == crate::store::Storage::F32;
        let blocker = if !solver.locks.is_empty() {
            Some("node locks")
        } else if solver.has_fits() {
            Some("least-exploitable fits")
        } else if solver.rnr_active().is_some() {
            Some("trust the read")
        } else if o.terminal_scratch == Some(false) {
            Some("terminal cfvs forced resident")
        } else {
            None
        };
        let rnr_villain = solver.rnr_active().map(|r| r.villain);
        let payload = if legacy_budget {
            0
        } else {
            payload_bytes(solver) - PAYLOAD_PLACEHOLDER
        };
        let choice = choose_layout(
            &solver.spot,
            &plan,
            o,
            budget_bytes,
            f32_store,
            legacy_budget,
            rnr_villain,
            blocker,
            payload,
        )
        .map_err(|n| n.msg)?;
        if choice.full_arenas {
            plan.use_full_action_arenas(&solver.spot);
        }
        if let Some((layout, groups)) = choice.groups {
            plan.regroup(&solver.spot, &layout, &groups)?;
            terminal_scratch = true;
        }
        let full_arenas = choice.full_arenas;

        let device = dev::device()?;
        let nh = plan.nh;
        // Threadgroup memory: the terminal kernels stage the opponent's
        // reach (and the river tables) per threadgroup.
        let max_tg = device.max_threadgroup_memory_length();
        for p in 0..2 {
            let show = (plan.riv_max_cnt[1 - p] * 16 + nh[1 - p] * 4) as u64 + 257 * 4;
            let fold = (nh[1 - p] * 4) as u64 + (52 + 256) * 4;
            if show.max(fold) > max_tg {
                return Err(format!(
                    "metal: showdown terminals need {} KB of threadgroup memory (device: {} KB)",
                    show.max(fold) / 1024,
                    max_tg / 1024
                ));
            }
        }
        let max_buf = device.max_buffer_length();
        let biggest = (plan.arena_elements[0].max(plan.arena_elements[1]) * 4) as u64;
        if biggest > max_buf {
            return Err(format!(
                "metal: a {:.1} GB arena exceeds the device's largest buffer ({:.1} GB)",
                biggest as f64 / 1e9,
                max_buf as f64 / 1e9
            ));
        }
        let pipelines = dev::pipelines(&device, include_str!("hu.metal"), &KERNELS)?;
        let k = Kernels {
            copy_root: Kernel::new(&pipelines, "copy_root")?,
            down_action: Kernel::new(&pipelines, "down_action")?,
            down_chance: Kernel::new(&pipelines, "down_chance")?,
            up_fold: Kernel::new(&pipelines, "up_fold")?,
            up_show: Kernel::new(&pipelines, "up_show")?,
            up_chance: Kernel::new(&pipelines, "up_chance")?,
            up_action: Kernel::new(&pipelines, "up_action")?,
            copy_span: Kernel::new(&pipelines, "copy_span")?,
            up_action_eval: Kernel::new(&pipelines, "up_action_eval")?,
            fit_apply: Kernel::new(&pipelines, "fit_apply")?,
            fit_dual: Kernel::new(&pipelines, "fit_dual")?,
            rnr_mix: Kernel::new(&pipelines, "rnr_mix")?,
            restart_strat: Kernel::new(&pipelines, "restart_strat")?,
        };
        let queue = device.new_command_queue();

        let mut arena_layout = [
            ArenaLayout::new(solver, &plan, 0),
            ArenaLayout::new(solver, &plan, 1),
        ];
        let data_len = plan.arena_elements;
        let mut arena = |p: usize, which: usize| -> DBuf {
            let len = data_len[p];
            let buf = dfloats(&device, len);
            // SAFETY: a fresh shared buffer of `len` floats, not yet in use.
            let dst = unsafe { dev::view_mut::<f32>(&buf, len) };
            let ptr = buf.contents().cast::<f32>();
            match arena_layout[p].stage_prechecked(solver, p, which, dst, None) {
                // SAFETY: as above; the staged borrow ended with the match arm.
                Staged::Zeros => unsafe { std::ptr::write_bytes(ptr, 0, len) },
                Staged::Direct(src) => unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, len)
                },
                Staged::Packed(_) => {} // built in place
            }
            buf
        };
        let d_regrets = [arena(0, 0), arena(1, 0)];
        let d_strat = [arena(0, 1), arena(1, 1)];

        let (lock_off, lock_off_free, lock_sigma) = build_lock_tables(solver);
        let rnr = solver.rnr_active();
        let d_reach_read =
            rnr.map(|r| dzero(&device, plan.reach_blocks[r.villain] * nh[r.villain] * 4));

        let n = plan.num_nodes;
        let staging = plan.staging_bytes() + (data_len[0] + data_len[1]) as u64 * 8;
        println!(
            "gpu (metal): {} nodes, {} levels, scratch+arenas {:.1} MB",
            n,
            plan.num_levels,
            staging as f64 / 1e6
        );

        let mut fold_card_off = [Vec::with_capacity(53), Vec::with_capacity(53)];
        let mut fold_card_idx = [Vec::new(), Vec::new()];
        for p in 0..2 {
            for card in 0..52u8 {
                fold_card_off[p].push(fold_card_idx[p].len() as u32);
                for (i, hand) in solver.spot.hands[p].iter().enumerate() {
                    if hand.mask & (1u64 << card) != 0 {
                        fold_card_idx[p].push(i as u32);
                    }
                }
            }
            fold_card_off[p].push(fold_card_idx[p].len() as u32);
        }

        let d = &device;
        let pair_u32 = |v: &[Vec<u32>; 2]| [up_u32(d, &v[0]), up_u32(d, &v[1])];
        let reach_len = [plan.reach_blocks[0] * nh[0], plan.reach_blocks[1] * nh[1]];
        let mut gpu = GpuSolver {
            h_node_data_off: plan.node_data_off.clone(),
            h_node_level: {
                // fits need single-sweep levels (with_options refuses them on grouped plans)
                let mut lv = vec![u32::MAX; plan.num_nodes];
                if plan.sweeps.len() == 1 {
                    for (l, ls) in plan.sweeps[0].levels.iter().enumerate() {
                        let sp = ls.action;
                        for &nd in
                            &plan.action_nodes[sp.start as usize..(sp.start + sp.count) as usize]
                        {
                            lv[nd as usize] = l as u32;
                        }
                    }
                }
                lv
            },
            fit_nodes: Vec::new(),
            fit_spans: [Vec::new(), Vec::new()],
            d_fit: dzero(d, FIT_STRIDE * 4),
            d_fit_node: dzero(d, 4),
            d_fit_order: dzero(d, 4),
            num_levels: plan.sweeps[0].levels.len(),
            nh: [nh[0] as i32, nh[1] as i32],
            nh_max: plan.nh_max as i32,
            sweeps: plan.sweeps.clone(),
            groups: plan.groups.clone(),
            riv_max_cnt: plan.riv_max_cnt,
            num_action_nodes: plan.action_nodes.len(),

            d_action_nodes: up_u32(d, &plan.action_nodes),
            d_chance_parents: up_u32(d, &plan.chance_parents),
            d_chance_children: up_u32(d, &plan.chance_children),
            d_chance_cards: up_u32(d, &plan.chance_cards),
            d_chance_nodes: up_u32(d, &plan.chance_nodes),
            d_fold_nodes: up_u32(d, &plan.fold_nodes),
            d_show_nodes: up_u32(d, &plan.show_nodes),
            d_node_player: dbuf(d, &plan.node_player),
            d_node_na: dbuf(d, &plan.node_na),
            d_node_data_off: dbuf(d, &plan.node_data_off),
            d_node_children_start: up_u32(d, &plan.node_children_start),
            d_node_twin: dbuf(d, &plan.node_twin),
            d_node_tlose: dbuf(d, &plan.node_tlose),
            d_node_ttie: dbuf(d, &plan.node_ttie),
            payoff_stride: plan.payoff_stride,
            d_node_cdiv: dbuf(d, &plan.node_cdiv),
            d_node_river_slot: dbuf(d, &plan.node_river_slot),
            d_cc_start: up_u32(d, &plan.cc_start),
            d_cc_count: up_u32(d, &plan.cc_count),
            d_cc_card: up_u32(d, &plan.cc_card),
            d_cc_child: up_u32(d, &plan.cc_child),
            d_cc_perm: up_u32(d, &plan.cc_perm),
            d_hand_perm: pair_u32(&plan.hand_perm_flat),
            iso_active: plan.iso_active,
            d_rsrc: pair_u32(&plan.reach_slot),
            d_children: up_u32(d, &solver.spot.tree.children),
            d_fold_card_off: pair_u32(&fold_card_off),
            d_fold_card_idx: pair_u32(&fold_card_idx),
            d_hand_c1: pair_u32(&plan.hand_c1),
            d_hand_c2: pair_u32(&plan.hand_c2),
            d_hand_mask: [dbuf(d, &plan.hand_mask[0]), dbuf(d, &plan.hand_mask[1])],
            d_same: pair_u32(&plan.same_combo),
            d_weights: [dbuf(d, &plan.weights[0]), dbuf(d, &plan.weights[1])],
            d_riv_off: pair_u32(&plan.riv_off),
            d_riv_cnt: pair_u32(&plan.riv_cnt),
            d_riv_idx: pair_u32(&plan.riv_sorted_idx),
            d_riv_lower: pair_u32(&plan.riv_lower),
            d_riv_upper: pair_u32(&plan.riv_upper),
            d_riv_card_off: pair_u32(&plan.riv_card_off),
            d_riv_card_pos: pair_u32(&plan.riv_card_pos),
            d_lock_off: dbuf(d, &lock_off),
            d_lock_sigma: dbuf(d, &lock_sigma),
            d_lock_off_free: dbuf(d, &lock_off_free),
            rnr,
            d_reach_read,
            d_free: None,
            average_epoch: solver.average_epoch,
            d_regrets,
            d_strat,
            arena_len: data_len,
            arena_layout,
            d_reach: [dzero(d, reach_len[0] * 4), dzero(d, reach_len[1] * 4)],
            reach_len,
            d_cfv_slot: up_u32(d, &plan.cfv_slot),
            d_cfv: dzero(d, plan.cfv_blocks * plan.nh_max * 4),
            d_eval_roots: dzero(d, 4 * plan.nh_max * 4),
            terminal_scratch,
            full_arenas,
            budget: None, // set below, once the initial uploads are done
            iteration: solver.iteration,
            algo: solver.algo,
            k,
            _pipelines: pipelines,
            queue,
            pending: None,
            device,
        };
        // the free villain's arenas: the CPU solver's, or copies of the
        // villain's main arenas when it has none yet
        match (gpu.rnr, solver.free_arenas.as_deref()) {
            (Some(r), Some(f)) if f.villain == r.villain => {
                let v = r.villain;
                let regrets = gpu.upload_store(solver, v, &f.regrets);
                let strat = gpu.upload_store(solver, v, &f.strat);
                gpu.d_free = Some(FreeDev {
                    villain: v,
                    regrets,
                    strat,
                });
            }
            _ => gpu.sync_free()?,
        }
        if solver.has_fits() {
            gpu.update_fits(solver, &[])?;
        }
        // choose_layout counted the actual lock and fit payloads; from here
        // on, updates are checked against the same budget
        gpu.budget = (!legacy_budget).then_some(budget_bytes);
        Ok(gpu)
    }

    /// A free-villain arena of player `p`'s layout from an explicit store.
    fn upload_store(&self, solver: &Solver, p: usize, store: &crate::store::Store) -> DBuf {
        let len = self.arena_len[p];
        let buf = dfloats(&self.device, len);
        // SAFETY: a fresh shared buffer of `len` floats, not yet in use.
        let dst = unsafe { dev::view_mut::<f32>(&buf, len) };
        let ptr = buf.contents().cast::<f32>();
        match self.arena_layout[p].stage_store(solver, p, store, dst) {
            Staged::Direct(src) => unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, len) },
            Staged::Zeros => unsafe { std::ptr::write_bytes(ptr, 0, len) },
            Staged::Packed(_) => {}
        }
        buf
    }

    /// Wait for the in-flight iteration (if any) and surface its failure.
    fn settle(&mut self) -> Result<(), String> {
        if let Some(cmd) = self.pending.take() {
            cmd.wait_until_completed();
            dev::completed(&cmd)?;
        }
        Ok(())
    }

    /// Commit `rec`, wait for it (and everything queued before it).
    fn finish(&mut self, rec: Rec) -> Result<(), String> {
        let cmd = rec.commit();
        cmd.wait_until_completed();
        self.settle()?;
        dev::completed(&cmd)
    }

    fn rec<'a>(&self, prof: Option<&'a mut Profile>) -> Rec<'a> {
        Rec::new(&self.queue, prof, [0.0; 3])
    }

    pub fn iterate(&mut self) -> Result<(), String> {
        self.iteration += 1;
        let disc = Discounts::for_iteration(self.algo, self.iteration);
        let mut rec = Rec::new(&self.queue, None, [disc.pos, disc.neg, disc.strat]);
        for (p, reuse, free_pass) in self.sweep_list() {
            self.paired_sweep(&mut rec, p, reuse, free_pass)?;
        }
        let cmd = rec.commit();
        // keep one iteration in flight while the next is encoded
        self.settle()?;
        self.pending = Some(cmd);
        Ok(())
    }

    /// One iteration's sweeps as (traverser, reuse player 1's reach, free
    /// villain pass). Plain: player 0 then player 1, the second reusing
    /// reach1. "Trust the read" mirrors `Solver::iterate`: the hero's sweep
    /// against the mixture, and the villain's read then free sweeps.
    fn sweep_list(&self) -> Vec<(usize, bool, bool)> {
        match self.rnr {
            None => vec![(0, false, false), (1, true, false)],
            Some(r) => {
                let mut v = Vec::with_capacity(3);
                for p in 0..2 {
                    v.push((p, false, false));
                    if p == r.villain {
                        v.push((p, false, true));
                    }
                }
                v
            }
        }
    }

    /// One iteration with a wait after every dispatch, accumulating wall
    /// time per kernel kind. Proportions show where the time goes.
    pub fn iterate_profiled(&mut self) -> Result<Profile, String> {
        self.settle()?;
        self.iteration += 1;
        let disc = Discounts::for_iteration(self.algo, self.iteration);
        let mut prof = Profile::default();
        {
            let mut rec = Rec::new(
                &self.queue,
                Some(&mut prof),
                [disc.pos, disc.neg, disc.strat],
            );
            for (p, reuse, free_pass) in self.sweep_list() {
                self.paired_sweep(&mut rec, p, reuse, free_pass)?;
            }
            let cmd = rec.commit();
            cmd.wait_until_completed();
            dev::completed(&cmd)?;
        }
        Ok(prof)
    }

    /// Exploitability of the current average strategy, computed entirely on
    /// the GPU (best-response and, with rake, average-EV sweeps). Mirrors
    /// `Solver::exploitability`.
    pub fn exploitability(&mut self, solver: &Solver) -> Result<f64, String> {
        if let Some(r) = self.rnr {
            // "trust the read": convergence of the trust game (rnr.rs)
            let c = self.rnr_root_cfvs(r, false)?;
            return Ok(solver.rnr_exploitability_from(&r, &c));
        }
        let denom = solver.pair_weight_sum();
        if denom <= 0.0 {
            return Ok(f64::NAN);
        }
        let dot = |cfv: &[f32], p: usize| -> f64 {
            solver.spot.weights[p]
                .iter()
                .zip(cfv.iter())
                .map(|(&w, &v)| w as f64 * v as f64)
                .sum::<f64>()
                / denom
        };
        let raked = solver.spot.tree.config.general_sum();
        let mut rec = self.rec(None);
        self.queue_evaluation(&mut rec, raked)?;
        self.finish(rec)?;
        // SAFETY: shared buffer, all GPU work finished.
        let roots = unsafe { dev::view::<f32>(&self.d_eval_roots, 4 * self.nh_max as usize) };
        let mut br = [0f64; 2];
        let mut v = [0f64; 2];
        for p in 0..2 {
            let off = 2 * p * self.nh_max as usize;
            br[p] = dot(&roots[off..off + self.nh[p] as usize], p);
            if raked {
                let off = off + self.nh_max as usize;
                v[p] = dot(&roots[off..off + self.nh[p] as usize], p);
            }
        }
        if raked {
            // With rake the game is not zero-sum: compare against actual EVs.
            Ok(((br[0] - v[0]) + (br[1] - v[1])) / 2.0)
        } else {
            Ok((br[0] + br[1]) / 2.0)
        }
    }

    fn queue_evaluation(&self, rec: &mut Rec, raked: bool) -> Result<(), String> {
        self.eval_down_with(rec, false)?;
        for p in 0..2 {
            for mode in 0..if raked { 2 } else { 1 } {
                self.eval_up(rec, p, mode, mode == 0)?;
                let off = (2 * p + mode as usize) * self.nh_max as usize;
                self.copy_root_cfv(rec, p, &self.d_eval_roots, off)?;
            }
        }
        Ok(())
    }

    /// Copy the root's cfv span (the first `nh[p]` floats of `d_cfv`) to
    /// `dst` from element `off`.
    fn copy_root_cfv(
        &self,
        rec: &mut Rec,
        p: usize,
        dst: &Buffer,
        off: usize,
    ) -> Result<(), String> {
        let n = self.nh[p];
        let groups = (n as u64).div_ceil(self.k.copy_span.width).max(1);
        rec.launch(&self.k.copy_span, None, groups, 0, |a| {
            a.b(&self.d_cfv).b_at(dst, off).v(n);
        })
    }

    /// Group reaches survive between sweeps only when there is at most one
    /// group; otherwise every group's down sweep is repeated before its up
    /// sweep.
    fn groups_resident(&self) -> bool {
        self.sweeps.len() <= 2
    }

    /// Average-strategy down sweep buffers. `free`: play the free villain
    /// (profile locks off; "trust the read").
    fn eval_down_args(&self, free: bool) -> DownArgs<'_> {
        let locks = if free {
            &self.d_lock_off_free
        } else {
            &self.d_lock_off
        };
        let free_dev = self.d_free.as_ref().filter(|_| free);
        let strat = |q: usize| match free_dev {
            Some(f) if f.villain == q => &f.strat,
            _ => &self.d_strat[q],
        };
        DownArgs {
            arenas: [strat(0), strat(1)],
            locks,
            reach: [&self.d_reach[0], &self.d_reach[1]],
            nh: self.nh,
        }
    }

    /// `free`: play the free villain (profile locks off; "trust the read").
    /// Grouped plans with several groups only sweep the root part here;
    /// `eval_up_with` re-derives each group's reaches before its up sweep.
    fn eval_down_with(&self, rec: &mut Rec, free: bool) -> Result<(), String> {
        let a = self.eval_down_args(free);
        self.copy_root(rec, a.reach, a.nh)?;
        let sweeps = if self.groups_resident() {
            self.sweeps.len()
        } else {
            1
        };
        for s in 0..sweeps {
            self.down_sweep(rec, s, &a)?;
        }
        Ok(())
    }

    fn eval_up(&self, rec: &mut Rec, p: usize, mode: i32, terminals: bool) -> Result<(), String> {
        self.eval_up_with(rec, p, mode, terminals, false, false)
    }

    /// `opp_read`: the opponent reach is `d_reach_read` (the read, or the
    /// read/free mixture after `rnr_mix`). `free`: the traverser's own
    /// profile locks don't bind (the free villain's best response).
    fn eval_up_with(
        &self,
        rec: &mut Rec,
        p: usize,
        mode: i32,
        terminals: bool,
        opp_read: bool,
        free: bool,
    ) -> Result<(), String> {
        // Scratch terminals do not survive their parent level: never reuse them.
        let terminals = terminals || self.terminal_scratch;
        let regroup = !self.groups_resident();
        if regroup && (opp_read || free) {
            return Err("trust the read is not supported with turn-grouped GPU sweeps".into());
        }
        let locks = if free {
            &self.d_lock_off_free
        } else {
            &self.d_lock_off
        };
        let own_strat = match self.d_free.as_ref() {
            Some(f) if free && f.villain == p => &f.strat,
            _ => &self.d_strat[p],
        };
        let opp_reach = match (&self.d_reach_read, opp_read) {
            (Some(read), true) => read,
            (None, true) => return Err("trust the read: reach buffer missing".into()),
            _ => &self.d_reach[1 - p],
        };
        let up = UpArgs {
            p,
            eval: Some(mode),
            terminals,
            regrets: own_strat,
            strat: own_strat,
            locks,
            own_reach: &self.d_reach[p],
            opp_reach,
        };
        let down = self.eval_down_args(false);
        for s in 1..self.sweeps.len() {
            if regroup {
                self.down_sweep(rec, s, &down)?;
            }
            self.up_sweep(rec, s, &up)?;
        }
        self.up_sweep(rec, 0, &up)
    }

    /// Root reaches = the range weights (`nh[p] == 0`: player p untouched).
    fn copy_root(&self, rec: &mut Rec, reach: [&Buffer; 2], nh: [i32; 2]) -> Result<(), String> {
        rec.launch(&self.k.copy_root, Some(0), 4, 0, |a| {
            a.b(&self.d_weights[0])
                .b(&self.d_weights[1])
                .b(reach[0])
                .b(reach[1])
                .v(nh[0])
                .v(nh[1]);
        })
    }

    /// Chance edges `sp`: child reach = parent reach without the hands that
    /// hold the dealt card (both players).
    fn down_edges(&self, rec: &mut Rec, sp: LevelSpan, a: &DownArgs) -> Result<(), String> {
        if sp.count == 0 {
            return Ok(());
        }
        rec.launch(&self.k.down_chance, Some(2), sp.count as u64, 0, |x| {
            x.b(&self.d_chance_parents)
                .b(&self.d_chance_children)
                .b(&self.d_chance_cards)
                .v(sp.start as i32)
                .v(sp.count as i32)
                .b(&self.d_rsrc[0])
                .b(&self.d_rsrc[1])
                .b(&self.d_hand_mask[0])
                .b(&self.d_hand_mask[1])
                .b(a.reach[0])
                .b(a.reach[1])
                .v(a.nh[0])
                .v(a.nh[1]);
        })
    }

    /// Down sweep of sweep `s`: its entry chance edges, then level by level
    /// the action nodes (children's actor reach) and the chance edges.
    fn down_sweep(&self, rec: &mut Rec, s: usize, a: &DownArgs) -> Result<(), String> {
        let sw = &self.sweeps[s];
        self.down_edges(rec, sw.entry, a)?;
        for ls in &sw.levels {
            let sp = ls.action;
            if sp.count > 0 {
                rec.launch(&self.k.down_action, Some(1), sp.count as u64, 0, |x| {
                    x.b(&self.d_action_nodes)
                        .v(sp.start as i32)
                        .v(sp.count as i32)
                        .b(&self.d_node_player)
                        .b(&self.d_node_na)
                        .b(&self.d_node_data_off)
                        .b(&self.d_node_children_start)
                        .b(&self.d_children)
                        .b(&self.d_rsrc[0])
                        .b(&self.d_rsrc[1])
                        .b(a.arenas[0])
                        .b(a.arenas[1])
                        .b(a.locks)
                        .b(&self.d_lock_sigma)
                        .b(a.reach[0])
                        .b(a.reach[1])
                        .v(a.nh[0])
                        .v(a.nh[1]);
                })?;
            }
            self.down_edges(rec, ls.edge, a)?;
        }
        Ok(())
    }

    /// Up sweep of sweep `s` for traverser `a.p`, deepest level first:
    /// terminals, chance averages, then action nodes (the CFR update, or an
    /// evaluation mode). Group roots write resident cfv slots that the root
    /// part's chance nodes read afterwards.
    fn up_sweep(&self, rec: &mut Rec, s: usize, a: &UpArgs) -> Result<(), String> {
        let p = a.p;
        let (reach0, reach1) = if p == 0 {
            (a.own_reach, a.opp_reach)
        } else {
            (a.opp_reach, a.own_reach)
        };
        let nh_p = self.nh[p];
        let nh_o = self.nh[1 - p];
        let nh_max = self.nh_max;
        let pi = p as i32;
        let po = p * self.payoff_stride;
        let show_shared = (self.riv_max_cnt[1 - p] * 16 + nh_o as usize * 4) as u64;
        // fits exist only on single-sweep plans (with_options refuses them otherwise)
        let fits = a.eval.is_none() && self.sweeps.len() == 1;
        for (l, ls) in self.sweeps[s].levels.iter().enumerate().rev() {
            let sp = ls.fold;
            if a.terminals && sp.count > 0 {
                rec.launch(
                    &self.k.up_fold,
                    Some(3),
                    sp.count as u64,
                    nh_o as u64 * 4,
                    |x| {
                        x.b(&self.d_fold_nodes)
                            .v(sp.start as i32)
                            .v(sp.count as i32)
                            .v(pi)
                            .b(&self.d_node_player)
                            .b_at(&self.d_node_twin, po)
                            .b_at(&self.d_node_tlose, po)
                            .b(&self.d_rsrc[0])
                            .b(&self.d_rsrc[1])
                            .b(reach0)
                            .b(reach1)
                            .b(&self.d_hand_c1[p])
                            .b(&self.d_hand_c2[p])
                            .b(&self.d_fold_card_off[1 - p])
                            .b(&self.d_fold_card_idx[1 - p])
                            .b(&self.d_same[p])
                            .b(&self.d_cfv_slot)
                            .b(&self.d_cfv)
                            .v(nh_p)
                            .v(nh_o)
                            .v(nh_max);
                    },
                )?;
            }
            let sp = ls.show;
            if a.terminals && sp.count > 0 {
                rec.launch(
                    &self.k.up_show,
                    Some(4),
                    sp.count as u64,
                    show_shared,
                    |x| {
                        x.b(&self.d_show_nodes)
                            .v(sp.start as i32)
                            .v(sp.count as i32)
                            .b_at(&self.d_node_twin, po)
                            .b_at(&self.d_node_tlose, po)
                            .b_at(&self.d_node_ttie, po)
                            .b(&self.d_node_river_slot)
                            .b(&self.d_rsrc[1 - p])
                            .b(a.opp_reach)
                            .b(&self.d_riv_off[p])
                            .b(&self.d_riv_cnt[p])
                            .b(&self.d_riv_idx[p])
                            .b(&self.d_riv_lower[p])
                            .b(&self.d_riv_upper[p])
                            .b(&self.d_riv_off[1 - p])
                            .b(&self.d_riv_cnt[1 - p])
                            .b(&self.d_riv_idx[1 - p])
                            .b(&self.d_riv_card_off[1 - p])
                            .b(&self.d_riv_card_pos[1 - p])
                            .b(&self.d_same[p])
                            .b(&self.d_hand_c1[p])
                            .b(&self.d_hand_c2[p])
                            .b(&self.d_cfv_slot)
                            .b(&self.d_cfv)
                            .v(nh_p)
                            .v(nh_o)
                            .v(nh_max);
                    },
                )?;
            }
            let sp = ls.chance;
            if sp.count > 0 {
                rec.launch(&self.k.up_chance, Some(5), sp.count as u64, 0, |x| {
                    x.b(&self.d_chance_nodes)
                        .v(sp.start as i32)
                        .v(sp.count as i32)
                        .b(&self.d_cc_start)
                        .b(&self.d_cc_count)
                        .b(&self.d_cc_card)
                        .b(&self.d_cc_child)
                        .b(&self.d_cc_perm)
                        .b(&self.d_node_cdiv)
                        .b(&self.d_hand_mask[p])
                        .b(&self.d_hand_perm[p])
                        .b(&self.d_cfv_slot)
                        .b(&self.d_cfv)
                        .v(nh_p)
                        .v(nh_max);
                })?;
            }
            if let Some(fsp) = self.fit_spans[p]
                .get(l)
                .copied()
                .filter(|f| fits && f.count > 0)
            {
                rec.launch(&self.k.fit_apply, None, fsp.count as u64, 0, |x| {
                    x.b(&self.d_fit_order)
                        .v(fsp.start as i32)
                        .v(fsp.count as i32)
                        .b(&self.d_fit_node)
                        .b(&self.d_fit)
                        .b(&self.d_node_na)
                        .b(&self.d_node_data_off)
                        .b(&self.d_node_children_start)
                        .b(&self.d_children)
                        .b(a.regrets)
                        .b(&self.d_rsrc[p])
                        .b(a.own_reach)
                        .b(&self.d_cfv_slot)
                        .b(&self.d_cfv)
                        .v(nh_p)
                        .v(nh_max);
                })?;
            }
            let sp = ls.action;
            if sp.count > 0 {
                match a.eval {
                    None => {
                        let disc = rec.disc;
                        rec.launch(&self.k.up_action, Some(6), sp.count as u64, 0, |x| {
                            x.b(&self.d_action_nodes)
                                .v(sp.start as i32)
                                .v(sp.count as i32)
                                .v(pi)
                                .b(&self.d_node_player)
                                .b(&self.d_node_na)
                                .b(&self.d_node_data_off)
                                .b(&self.d_node_children_start)
                                .b(&self.d_children)
                                .b(a.regrets)
                                .b(a.strat)
                                .b(&self.d_rsrc[p])
                                .b(a.own_reach)
                                .b(a.locks)
                                .b(&self.d_lock_sigma)
                                .b(&self.d_cfv_slot)
                                .b(&self.d_cfv)
                                .v(disc)
                                .v(nh_p)
                                .v(nh_max);
                        })?
                    }
                    Some(mode) => {
                        rec.launch(&self.k.up_action_eval, Some(6), sp.count as u64, 0, |x| {
                            x.b(&self.d_action_nodes)
                                .v(sp.start as i32)
                                .v(sp.count as i32)
                                .v(pi)
                                .v(mode)
                                .b(&self.d_node_player)
                                .b(&self.d_node_na)
                                .b(&self.d_node_data_off)
                                .b(&self.d_node_children_start)
                                .b(&self.d_children)
                                .b(a.strat)
                                .b(a.locks)
                                .b(&self.d_lock_sigma)
                                .b(&self.d_cfv_slot)
                                .b(&self.d_cfv)
                                .v(nh_p)
                                .v(nh_max);
                        })?
                    }
                }
            }
        }
        Ok(())
    }

    /// Down sweep of the read villain's reach into `d_reach_read`: every
    /// lock binds (the read plays the profile); elsewhere he plays the
    /// shared current strategy (regrets) or, for evaluation, the average.
    /// Only used on single-sweep plans (trust the read refuses groups).
    fn read_down(&self, rec: &mut Rec, villain: usize, use_strat: bool) -> Result<(), String> {
        let mut nh = [0i32; 2];
        nh[villain] = self.nh[villain];
        let read = self
            .d_reach_read
            .as_ref()
            .ok_or("trust the read: reach buffer missing")?;
        // the hero's buffer is passed with zero hands: never touched
        let reach: [&Buffer; 2] = if villain == 0 {
            [read, &self.d_reach[1]]
        } else {
            [&self.d_reach[0], read]
        };
        let arenas = if use_strat {
            &self.d_strat
        } else {
            &self.d_regrets
        };
        let a = DownArgs {
            arenas: [&arenas[0], &arenas[1]],
            locks: &self.d_lock_off,
            reach,
            nh,
        };
        self.copy_root(rec, reach, nh)?;
        for s in 0..self.sweeps.len() {
            self.down_sweep(rec, s, &a)?;
        }
        Ok(())
    }

    /// free = trust * read + (1 - trust) * free, over the villain's whole
    /// reach buffer `d_reach[villain]` (both share one slot layout): the
    /// reach the hero faces. `d_reach_read` keeps the read's.
    fn rnr_mix(&self, rec: &mut Rec, r: crate::rnr::Trust) -> Result<(), String> {
        let read = self
            .d_reach_read
            .as_ref()
            .ok_or("trust the read: reach buffer missing")?;
        let n = self.reach_len[r.villain] as i64;
        let groups = (n as u64).div_ceil(self.k.rnr_mix.width).clamp(1, 65_535);
        rec.launch(&self.k.rnr_mix, None, groups, 0, |x| {
            x.b(&self.d_reach[r.villain]).b(read).v(r.trust).v(n);
        })
    }

    /// The root's cfv span after the queued work, read on the host.
    fn root_now(&mut self, rec: Rec, p: usize) -> Result<Vec<f32>, String> {
        self.finish(rec)?;
        // SAFETY: shared buffer, all GPU work finished.
        Ok(unsafe { dev::view::<f32>(&self.d_cfv, self.nh[p] as usize) }.to_vec())
    }

    /// Root values of the trust game under average strategies (mirrors
    /// `Solver::rnr_root_cfvs`). The free villain's down sweep comes last:
    /// the hero's mixture reuses it.
    fn rnr_root_cfvs(
        &mut self,
        r: crate::rnr::Trust,
        with_read: bool,
    ) -> Result<crate::rnr::RnrCfvs, String> {
        let (v, h) = (r.villain, 1 - r.villain);
        self.ensure_reach_read(v)?;
        // the read villain: locks bind, main arenas
        let mut rec = self.rec(None);
        self.eval_down_with(&mut rec, false)?;
        self.eval_up_with(&mut rec, v, 0, true, false, false)?;
        let br_read = self.root_now(rec, v)?;
        let mut rec = self.rec(None);
        self.eval_up_with(&mut rec, v, 1, false, false, false)?;
        let ev_read = self.root_now(rec, v)?;
        // the free villain: profile locks off, his own arenas
        let mut rec = self.rec(None);
        self.eval_down_with(&mut rec, true)?;
        self.eval_up_with(&mut rec, v, 0, true, false, true)?;
        let br_villain = self.root_now(rec, v)?;
        let mut rec = self.rec(None);
        self.eval_up_with(&mut rec, v, 1, false, false, true)?;
        let ev_villain = self.root_now(rec, v)?;
        let mut rec = self.rec(None);
        self.read_down(&mut rec, v, true)?;
        let ev_hero_vs_read = if with_read {
            self.eval_up_with(&mut rec, h, 1, true, true, false)?;
            let out = self.root_now(rec, h)?;
            rec = self.rec(None);
            out
        } else {
            Vec::new()
        };
        self.rnr_mix(&mut rec, r)?;
        self.eval_up_with(&mut rec, h, 0, true, false, false)?;
        let br_hero = self.root_now(rec, h)?;
        let mut rec = self.rec(None);
        self.eval_up_with(&mut rec, h, 1, false, false, false)?;
        let ev_hero = self.root_now(rec, h)?;
        Ok(crate::rnr::RnrCfvs {
            br_hero,
            ev_hero,
            br_villain,
            ev_villain,
            br_read,
            ev_read,
            ev_hero_vs_read,
        })
    }

    /// `Solver::trust_readout` on the GPU (current device strategies).
    pub fn trust_readout(&mut self, solver: &Solver) -> Result<crate::rnr::TrustReadout, String> {
        let r = solver.readout_trust()?;
        let c = self.rnr_root_cfvs(r, true)?;
        let exploit = if self.rnr.is_some() {
            solver.rnr_exploitability_from(&r, &c)
        } else {
            if self.d_reach_read.is_some() && solver.rnr_active().is_none() {
                self.d_reach_read = None; // only needed while the dial is on
            }
            self.exploitability(solver)?
        };
        solver.readout_from(&r, &c, exploit)
    }

    /// One traverser sweep. `free_pass`: the free villain's sweep under
    /// "trust the read" (profile locks off, his own arenas). Grouped plans:
    /// root part down, then per group {entry, down, up}, then root part up.
    fn paired_sweep(
        &self,
        rec: &mut Rec,
        p: usize,
        reuse_player1_reach: bool,
        free_pass: bool,
    ) -> Result<(), String> {
        debug_assert!(!reuse_player1_reach || p == 1);
        let nh0 = self.nh[0];
        let nh1 = self.nh[1];
        // Only the second sweep of an uninterrupted pair can reuse reach1:
        // p0 up updates player0 learning state and never writes either reach.
        let mut down_nh = [nh0, if reuse_player1_reach { 0 } else { nh1 }];
        let rnr = self.rnr;
        let hero_vs_mix = matches!(rnr, Some(r) if r.villain != p);
        let free_pass = free_pass && matches!(rnr, Some(r) if r.villain == p);
        let free_view = hero_vs_mix || free_pass;
        let read_pass = matches!(rnr, Some(r) if r.villain == p) && !free_pass;
        if let Some(r) = rnr.filter(|_| read_pass || free_pass) {
            let skip = if read_pass { r.villain } else { 1 - r.villain };
            down_nh[skip] = 0;
        }

        let reach: [&Buffer; 2] = [&self.d_reach[0], &self.d_reach[1]];
        let root = {
            let locks = if free_view {
                &self.d_lock_off_free
            } else {
                &self.d_lock_off
            };
            let free_dev = self.d_free.as_ref().filter(|_| free_view);
            let regrets = |q: usize| match free_dev {
                Some(f) if f.villain == q => &f.regrets,
                _ => &self.d_regrets[q],
            };
            DownArgs {
                arenas: [regrets(0), regrets(1)],
                locks,
                reach,
                nh: down_nh,
            }
        };
        // A group's reaches outlive the group's sweep only when it is the
        // only group: otherwise each group recomputes both players' reaches.
        let group = if self.groups_resident() {
            root
        } else {
            DownArgs {
                nh: [nh0, nh1],
                ..root
            }
        };
        self.copy_root(rec, reach, down_nh)?;
        self.down_sweep(rec, 0, &root)?;

        if let Some(r) = rnr.filter(|_| hero_vs_mix) {
            // the read's reach, then d_reach[villain] = p * read + (1 - p) * free
            self.read_down(rec, r.villain, false)?;
            self.rnr_mix(rec, r)?;
        } else if read_pass && p == 0 {
            // the villain sweeps first: no hero sweep has computed it yet
            self.read_down(rec, p, false)?;
        }
        let up_locks = if free_pass {
            &self.d_lock_off_free
        } else {
            &self.d_lock_off
        };
        let (up_regrets, up_strat) = match self.d_free.as_ref().filter(|_| free_pass) {
            Some(f) => (&f.regrets, &f.strat),
            None => (&self.d_regrets[p], &self.d_strat[p]),
        };
        let own_reach = match (&self.d_reach_read, read_pass) {
            (Some(read), true) => read,
            _ => reach[p],
        };
        let up = UpArgs {
            p,
            eval: None,
            terminals: true,
            regrets: up_regrets,
            strat: up_strat,
            locks: up_locks,
            own_reach,
            opp_reach: reach[1 - p],
        };
        for s in 1..self.sweeps.len() {
            self.down_sweep(rec, s, &group)?;
            self.up_sweep(rec, s, &up)?;
        }
        self.up_sweep(rec, 0, &up)?;
        // once per iteration, after its last sweep
        let last_sweep = p == 1 && !(matches!(rnr, Some(r) if r.villain == 1) && !free_pass);
        if last_sweep && !self.fit_nodes.is_empty() {
            let count = self.fit_nodes.len() as i32;
            let groups = (count as u64).div_ceil(self.k.fit_dual.width);
            rec.launch(&self.k.fit_dual, None, groups, 0, |x| {
                x.b(&self.d_fit)
                    .b(&self.d_fit_node)
                    .b(&self.d_node_na)
                    .v(count);
            })?;
        }
        Ok(())
    }

    /// Upload the solver's running fits (targets and dual state) and
    /// restart the device average strategy at `fresh` nodes (those whose CPU
    /// average `Solver::prepare_fits` just restarted). Call after
    /// `update_locks` whenever fits change.
    pub fn update_fits(&mut self, solver: &Solver, fresh: &[u32]) -> Result<(), String> {
        let entries = solver.fit_entries();
        if !self.groups.is_empty() && !entries.is_empty() {
            return Err(
                "this tree only fits the GPU a part at a time, which cannot take least-exploitable fits"
                    .into(),
            );
        }
        self.check_update_budget(solver, "fits", fit_payload_bytes(solver), false)?;
        self.settle()?;
        let nn = self.h_node_level.len();
        let mut rows: Vec<(usize, u32, u32)> = Vec::new(); // (player, level, k)
        let mut nodes = Vec::with_capacity(entries.len());
        let mut data = vec![0f32; entries.len().max(1) * FIT_STRIDE];
        for (k, (idx, fit)) in entries.iter().enumerate() {
            let i = *idx as usize;
            let na = fit.target.len();
            if i >= nn || self.h_node_level[i] == u32::MAX || self.h_node_data_off[i] == u64::MAX {
                return Err("the GPU plan does not traverse this fit's node".into());
            }
            if na > FIT_NA {
                return Err(format!(
                    "least-exploitable fits support up to {FIT_NA} actions"
                ));
            }
            let f = &mut data[k * FIT_STRIDE..(k + 1) * FIT_STRIDE];
            for a in 0..na {
                f[a] = fit.target[a];
                f[8 + a] = fit.bounty[a] as f32;
                f[16 + a] = fit.push_state()[a] as f32;
                f[33 + a] = fit.last_freq[a] as f32;
            }
            f[41] = fit.pot as f32;
            f[42] = fit.steps as f32;
            f[43] = fit.mass as f32;
            nodes.push(*idx);
            rows.push((fit.player, self.h_node_level[i], k as u32));
        }
        rows.sort();
        let mut spans = [
            vec![LevelSpan::default(); self.num_levels],
            vec![LevelSpan::default(); self.num_levels],
        ];
        let mut order = Vec::with_capacity(rows.len().max(1));
        for &(p, l, k) in &rows {
            let sp = &mut spans[p][l as usize];
            if sp.count == 0 {
                sp.start = order.len() as u32;
            }
            sp.count += 1;
            order.push(k);
        }
        if order.is_empty() {
            order.push(0);
        }
        let mut node_buf = nodes.clone();
        if node_buf.is_empty() {
            node_buf.push(0);
        }
        self.d_fit = dbuf(&self.device, &data);
        self.d_fit_node = up_u32(&self.device, &node_buf);
        self.d_fit_order = up_u32(&self.device, &order);
        self.fit_spans = spans;
        self.fit_nodes = nodes;
        for &idx in fresh {
            let node = &solver.spot.tree.nodes[idx as usize];
            let p = node.player as usize;
            let off = self.h_node_data_off[idx as usize];
            if off == u64::MAX {
                continue;
            }
            let len = node.num_children as usize * self.nh[p] as usize;
            // SAFETY: shared buffer, no GPU work in flight (settled above).
            let strat = unsafe { dev::view_mut::<f32>(&self.d_strat[p], self.arena_len[p]) };
            strat[off as usize..off as usize + len].fill(0.0);
        }
        Ok(())
    }

    /// Copy the fits' dual state (bounty, push, last frequency, steps) back
    /// into the CPU solver.
    pub fn download_fits(&mut self, solver: &mut Solver) -> Result<(), String> {
        if self.fit_nodes.is_empty() {
            return Ok(());
        }
        self.settle()?;
        // SAFETY: shared buffer, no GPU work in flight.
        let data = unsafe { dev::view::<f32>(&self.d_fit, self.fit_nodes.len() * FIT_STRIDE) };
        for (k, &idx) in self.fit_nodes.iter().enumerate() {
            let f = &data[k * FIT_STRIDE..(k + 1) * FIT_STRIDE];
            let na = solver.spot.tree.nodes[idx as usize].num_children as usize;
            let g = |o: usize| (0..na).map(|a| f[o + a] as f64).collect::<Vec<f64>>();
            solver.set_fit_state(idx, &g(8), &g(16), &g(33), f[42] as u32);
        }
        Ok(())
    }

    /// Copy regrets and average strategy of every action node on each fit's
    /// line (the nodes the fit readout walks) into the CPU solver.
    pub fn sync_fit_lines(&mut self, solver: &mut Solver) -> Result<(), String> {
        let nodes = solver.fit_line_nodes();
        self.settle()?;
        for idx in nodes {
            let node = &solver.spot.tree.nodes[idx as usize];
            let p = node.player as usize;
            let off = self.h_node_data_off[idx as usize];
            if off == u64::MAX {
                continue;
            }
            let len = node.num_children as usize * self.nh[p] as usize;
            let range = off as usize..off as usize + len;
            // SAFETY: shared buffers, no GPU work in flight.
            let (r, st) = unsafe {
                (
                    &dev::view::<f32>(&self.d_regrets[p], self.arena_len[p])[range.clone()],
                    &dev::view::<f32>(&self.d_strat[p], self.arena_len[p])[range],
                )
            };
            unsafe {
                solver.regrets[p].write_f32(idx, node.data_offset, len, r);
                solver.strat[p].write_f32(idx, node.data_offset, len, st);
            }
        }
        Ok(())
    }

    /// Copy GPU arenas back into the CPU solver (for queries/BR/saves).
    /// Works for both f32 and compressed CPU storage (encodes per node).
    pub fn sync_to_cpu(&mut self, solver: &mut Solver) -> Result<(), String> {
        self.settle()?;
        for p in 0..2 {
            let len = self.arena_len[p];
            // SAFETY: shared buffers, no GPU work in flight.
            let (r, s) = unsafe {
                (
                    dev::view::<f32>(&self.d_regrets[p], len),
                    dev::view::<f32>(&self.d_strat[p], len),
                )
            };
            self.arena_layout[p].write(solver, p, 0, r);
            self.arena_layout[p].write(solver, p, 1, s);
        }
        self.sync_free_to_cpu(solver, true);
        solver.iteration = self.iteration;
        if self.iso_active {
            // only representative branches hold fresh data; queries/saves
            // re-materialize siblings via Solver::ensure_symmetric
            solver.mark_sym_dirty();
        }
        Ok(())
    }

    /// Copy only the cumulative strategy back: all that exploitability
    /// checks and strategy queries need.
    pub fn sync_strategy(&mut self, solver: &mut Solver) -> Result<(), String> {
        self.settle()?;
        for p in 0..2 {
            // SAFETY: shared buffer, no GPU work in flight.
            let s = unsafe { dev::view::<f32>(&self.d_strat[p], self.arena_len[p]) };
            self.arena_layout[p].write(solver, p, 1, s);
        }
        self.sync_free_to_cpu(solver, false);
        solver.iteration = self.iteration;
        if self.iso_active {
            solver.mark_sym_dirty();
        }
        Ok(())
    }

    /// Block until all queued GPU work is done (for timing).
    pub fn synchronize(&self) -> Result<(), String> {
        if let Some(cmd) = &self.pending {
            cmd.wait_until_completed();
            dev::completed(cmd)?;
        }
        Ok(())
    }

    /// Device bytes currently allocated, by class (from the live buffers).
    pub fn device_bytes(&self) -> HuGpuBytes {
        let b = |x: &DBuf| x.bytes;
        let pair = |x: &[DBuf; 2]| x[0].bytes + x[1].bytes;
        let arenas = pair(&self.d_regrets) + pair(&self.d_strat);
        let reach = pair(&self.d_reach);
        let mut read = self.d_reach_read.as_ref().map_or(0, b);
        if let Some(f) = &self.d_free {
            read += b(&f.regrets) + b(&f.strat);
        }
        let tables = [
            &self.d_action_nodes,
            &self.d_chance_parents,
            &self.d_chance_children,
            &self.d_chance_cards,
            &self.d_chance_nodes,
            &self.d_fold_nodes,
            &self.d_show_nodes,
            &self.d_node_player,
            &self.d_node_na,
            &self.d_node_data_off,
            &self.d_node_children_start,
            &self.d_node_twin,
            &self.d_node_tlose,
            &self.d_node_ttie,
            &self.d_node_cdiv,
            &self.d_node_river_slot,
            &self.d_cc_start,
            &self.d_cc_count,
            &self.d_cc_card,
            &self.d_cc_child,
            &self.d_cc_perm,
            &self.d_children,
            &self.d_cfv_slot,
            &self.d_lock_off,
            &self.d_lock_off_free,
            &self.d_lock_sigma,
            &self.d_fit,
            &self.d_fit_node,
            &self.d_fit_order,
            &self.d_eval_roots,
        ]
        .into_iter()
        .map(b)
        .sum::<u64>()
            + DISC_BYTES
            + [
                &self.d_hand_perm,
                &self.d_rsrc,
                &self.d_fold_card_off,
                &self.d_fold_card_idx,
                &self.d_hand_c1,
                &self.d_hand_c2,
                &self.d_hand_mask,
                &self.d_same,
                &self.d_weights,
                &self.d_riv_off,
                &self.d_riv_cnt,
                &self.d_riv_idx,
                &self.d_riv_lower,
                &self.d_riv_upper,
                &self.d_riv_card_off,
                &self.d_riv_card_pos,
            ]
            .into_iter()
            .map(pair)
            .sum::<u64>();
        HuGpuBytes {
            arenas,
            reach,
            cfv: b(&self.d_cfv),
            tables,
            read,
            headroom: HEADROOM,
        }
    }

    /// One-line layout summary, e.g. "Metal, f32 compact arenas, terminal
    /// cfv in scratch, 5.95 GB on device".
    pub fn describe(&self) -> String {
        let total = self.device_bytes().total() - HEADROOM;
        let groups = match self.groups.len() {
            0 => String::new(),
            n => format!(
                ", {n} turn group{} (<= {} cards)",
                if n == 1 { "" } else { "s" },
                self.max_group_cards()
            ),
        };
        format!(
            "Metal, f32 {} arenas, terminal cfv {}{groups}, {:.2} GB on device",
            if self.full_arenas { "full" } else { "compact" },
            if self.terminal_scratch {
                "in scratch"
            } else {
                "resident"
            },
            total as f64 / 1e9
        )
    }

    /// First-layer card groups swept one at a time (empty = resident).
    pub fn groups(&self) -> &[Vec<u8>] {
        &self.groups
    }

    /// Cards in the largest group (0 = resident).
    pub fn max_group_cards(&self) -> usize {
        self.groups.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// Whether terminal cfvs share the per-level scratch.
    pub fn terminal_scratch(&self) -> bool {
        self.terminal_scratch
    }

    /// `Solver::sync_free_arenas` on the device: the free villain gets copies
    /// of the villain's arenas when the dial turns on, and loses them when
    /// it turns off.
    fn sync_free(&mut self) -> Result<(), String> {
        match self.rnr {
            Some(r) if self.d_free.as_ref().is_none_or(|f| f.villain != r.villain) => {
                self.settle()?;
                let v = r.villain;
                let len = self.arena_len[v];
                // SAFETY: shared buffers, no GPU work in flight.
                let (reg, st) = unsafe {
                    (
                        dev::view::<f32>(&self.d_regrets[v], len),
                        dev::view::<f32>(&self.d_strat[v], len),
                    )
                };
                self.d_free = Some(FreeDev {
                    villain: v,
                    regrets: dbuf(&self.device, reg),
                    strat: dbuf(&self.device, st),
                });
            }
            Some(_) => {}
            None => self.d_free = None,
        }
        Ok(())
    }

    /// Download the free villain's arenas into the CPU solver's (the caller
    /// has settled the device).
    fn sync_free_to_cpu(&mut self, solver: &mut Solver, regrets_too: bool) {
        solver.sync_free_arenas(self.rnr);
        let (Some(f), Some(host)) = (self.d_free.as_ref(), solver.free_arenas.as_deref()) else {
            return;
        };
        let v = f.villain;
        let len = self.arena_len[v];
        for (which, dev_buf, store) in [(0, &f.regrets, &host.regrets), (1, &f.strat, &host.strat)]
        {
            if which == 0 && !regrets_too {
                continue;
            }
            // SAFETY: shared buffer, no GPU work in flight.
            let data = unsafe { dev::view::<f32>(dev_buf, len) };
            self.arena_layout[v].write_store(solver, v, which, store, data);
        }
    }

    /// Allocate the read villain's reach buffer if it is missing. For
    /// `with_options` solvers the retained budget is checked first, counting
    /// the new buffer on top of the current device bytes; a refusal
    /// allocates nothing and leaves the solver unchanged.
    fn ensure_reach_read(&mut self, villain: usize) -> Result<(), String> {
        let bytes = (self.reach_len[villain] * 4).max(16) as u64;
        if self.d_reach_read.as_ref().is_none_or(|b| b.bytes != bytes) {
            if let Some(budget) = self.budget {
                let need = self.device_bytes().total() + bytes;
                if need > budget {
                    return Err(format!(
                        "{} with the read villain's reach buffer; the GPU solver is unchanged",
                        nofit_msg(need, budget)
                    ));
                }
            }
            self.d_reach_read = Some(dzero(&self.device, self.reach_len[villain] * 4));
        }
        Ok(())
    }

    /// `with_options`' budget after construction (see the CUDA engine).
    fn check_update_budget(
        &self,
        solver: &Solver,
        what: &str,
        new_bytes: u64,
        trust: bool,
    ) -> Result<(), String> {
        let Some(budget) = self.budget else {
            return Ok(());
        };
        let mut need = self.device_bytes().total() + new_bytes;
        if let Some(r) = solver.rnr_active().filter(|_| trust) {
            let v = r.villain;
            if self.d_free.as_ref().is_none_or(|f| f.villain != v) {
                need += self.d_regrets[v].bytes + self.d_strat[v].bytes;
            }
            let read = (self.reach_len[v] * 4).max(16) as u64;
            if self.d_reach_read.as_ref().is_none_or(|b| b.bytes != read) {
                need += read;
            }
        }
        if need > budget {
            return Err(format!(
                "{} with the new {what}; the GPU solver is unchanged",
                nofit_msg(need, budget)
            ));
        }
        Ok(())
    }

    /// Re-upload the lock table after `solver.locks` changed, or after
    /// `Solver::set_trust` (the "trust the read" dial).
    pub fn update_locks(&mut self, solver: &Solver) -> Result<(), String> {
        if !self.groups.is_empty() && (!solver.locks.is_empty() || solver.rnr_active().is_some()) {
            return Err(
                "this tree only fits the GPU a part at a time, which cannot take node locks or trust the read"
                    .into(),
            );
        }
        let offsets = solver.spot.tree.nodes.len() as u64 * 16;
        self.check_update_budget(solver, "locks", offsets + lock_payload_bytes(solver), true)?;
        // Drain in-flight work before the old buffers are replaced (the
        // command buffer retains them, but host writes below must not race).
        self.settle()?;
        let (lock_off, lock_off_free, lock_sigma) = build_lock_tables(solver);
        self.d_lock_off = dbuf(&self.device, &lock_off);
        self.d_lock_off_free = dbuf(&self.device, &lock_off_free);
        self.d_lock_sigma = dbuf(&self.device, &lock_sigma);
        // the dial can change with the locks or on its own (set_trust)
        self.rnr = solver.rnr_active();
        self.sync_free()?;
        if solver.average_epoch != self.average_epoch {
            // Solver::restart_averages (a new trust level): same warm restart
            let count = self.num_action_nodes as i32;
            let mut rec = self.rec(None);
            for p in 0..2 {
                let (pi, nh) = (p as i32, self.nh[p]);
                let groups = (count.max(1) as u64).min(65_535);
                rec.launch(&self.k.restart_strat, None, groups, 0, |x| {
                    x.b(&self.d_action_nodes)
                        .v(count)
                        .v(pi)
                        .b(&self.d_node_player)
                        .b(&self.d_node_na)
                        .b(&self.d_node_data_off)
                        .b(&self.d_lock_off)
                        .b(&self.d_strat[p])
                        .v(nh);
                })?;
            }
            self.finish(rec)?;
            if let Some(f) = self.d_free.as_ref() {
                let len = self.arena_len[f.villain];
                // SAFETY: shared buffer, no GPU work in flight.
                unsafe { dev::view_mut::<f32>(&f.strat, len) }.fill(0.0);
            }
            self.iteration = solver.iteration;
            self.average_epoch = solver.average_epoch;
        }
        match self.rnr {
            Some(r) => self.ensure_reach_read(r.villain)?,
            None => self.d_reach_read = None,
        }
        Ok(())
    }
}

/// One independent evaluation traversal at a time, as the CUDA engine's
/// tests drive it.
#[cfg(test)]
impl GpuSolver {
    fn eval_down(&mut self) -> Result<(), String> {
        let mut rec = self.rec(None);
        self.eval_down_with(&mut rec, false)?;
        self.finish(rec)
    }

    fn eval_root_cfv(&mut self, p: usize, mode: i32, terminals: bool) -> Result<Vec<f32>, String> {
        let mut rec = self.rec(None);
        self.eval_up(&mut rec, p, mode, terminals)?;
        self.root_now(rec, p)
    }
}

impl Drop for GpuSolver {
    fn drop(&mut self) {
        // buffers may be freed only after the GPU is done with them; the
        // command buffer retains them, but wait so failures are not lost
        // silently mid-teardown
        if let Some(cmd) = self.pending.take() {
            cmd.wait_until_completed();
        }
    }
}

/// (free, total) GPU memory in MB as Metal sees it (the recommended working
/// set less what this process holds), or None without a Metal device.
pub fn vram_info_mb() -> Option<(u64, u64)> {
    dev::working_set_mb()
}

/// Per-node offsets (-1 = unlocked) for every lock and for the free
/// villain's view (profile locks removed; see rnr.rs), plus the
/// concatenated locked sigmas they index.
fn build_lock_tables(solver: &Solver) -> (Vec<i64>, Vec<i64>, Vec<f32>) {
    let (off, sigma) = build_lock_table(solver);
    let mut off_free = off.clone();
    for &node_idx in solver.locks.keys() {
        if solver.is_read_lock(node_idx) {
            off_free[node_idx as usize] = -1;
        }
    }
    (off, off_free, sigma)
}

/// Per-node offset (-1 = unlocked) plus concatenated locked sigmas.
fn build_lock_table(solver: &Solver) -> (Vec<i64>, Vec<f32>) {
    let n = solver.spot.tree.nodes.len();
    let mut off = vec![-1i64; n];
    let mut sigma = Vec::new();
    for (&node_idx, lock) in &solver.locks {
        off[node_idx as usize] = sigma.len() as i64;
        sigma.extend_from_slice(lock);
    }
    // running fits: -2 = learning, but fixed to its average for the best
    // responder (see up_action_eval)
    for (node_idx, _) in solver.fit_entries() {
        if off[node_idx as usize] == -1 {
            off[node_idx as usize] = -2;
        }
    }
    if sigma.is_empty() {
        sigma.push(0.0);
    }
    (off, sigma)
}

#[cfg(test)]
#[path = "hu_tests.rs"]
mod tests;
