//! Host-side planning for the three-player GPU engines (CUDA `gpu.rs`, Metal
//! `metal/multiway`): the tree layout, first-layer card groups, the memory
//! budget and its estimate, terminal payoff classes, the kernels' work lists
//! and tables, and the host conversions of the arenas. Nothing here touches a
//! device, so both engines plan, size and estimate a spot the same way.

use std::collections::HashMap;

use super::{
    game::MwSpot,
    solver::Dealt,
    tree::{others, KIND_ACTION, KIND_CHANCE, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN, NP},
};
use crate::{
    cfr::Algorithm,
    store::{Storage, Store},
    tree::SENTINEL,
};

/// VRAM left free for the driver, graphs and fragmentation.
pub(crate) const HEADROOM: u64 = 512 << 20;
/// Most actions a node may have on compressed arenas (kernel register array).
pub(crate) const MAX_ACTIONS_Q: usize = 16;

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Span {
    pub(crate) start: i32,
    pub(crate) count: i32,
}

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct LevelSpans {
    pub(crate) action: Span,
    pub(crate) chance: Span,
    pub(crate) edge: Span,
    pub(crate) fold: Span,
    pub(crate) show: Span,
}

/// One level-synchronous sweep: the root part, or one group of subtrees
/// below the first chance layer (entered through `entry` chance edges).
#[derive(Clone, Default, Debug)]
pub(crate) struct Sweep {
    pub(crate) levels: Vec<LevelSpans>,
    pub(crate) entry: Span,
}

/// Tree structure shared by every grouping choice.
pub(crate) struct Layout {
    pub(crate) order: Vec<u32>,
    /// 0 = root part, 1 + c = below first-layer card c.
    pub(crate) seg: Vec<u8>,
    /// Level within the node's segment (group roots are level 0).
    pub(crate) level: Vec<u32>,
    pub(crate) dealt: Vec<Dealt>,
    /// Reach slots per player and level widths of the root part.
    pub(crate) root_slots: [usize; NP],
    pub(crate) root_width: Vec<u32>,
    /// Per first-layer card: reach slots per player and level widths
    /// (level 0, the group roots, excluded: their values are resident).
    pub(crate) card_slots: Vec<[usize; NP]>,
    pub(crate) card_width: Vec<Vec<u32>>,
    pub(crate) num_roots: usize,
}

impl Layout {
    pub(crate) fn build(spot: &MwSpot) -> Result<Layout, String> {
        let tree = &spot.tree;
        let nn = tree.nodes.len();
        let mut seg = vec![0u8; nn];
        let mut level = vec![u32::MAX; nn];
        let mut dealt = vec![Dealt::default(); nn];
        let mut order: Vec<u32> = Vec::with_capacity(nn);
        level[0] = 0;
        order.push(0);
        let mut head = 0;
        let mut root_slots = [1usize; NP];
        let mut card_slots = vec![[0usize; NP]; 52];
        let mut num_roots = 0;
        let mut kids: Vec<(usize, Option<u8>)> = Vec::new();
        while head < order.len() {
            let n = order[head] as usize;
            head += 1;
            let node = &tree.nodes[n];
            kids.clear();
            match node.kind {
                KIND_ACTION => kids.extend(
                    (0..node.num_children as usize).map(|a| (tree.child(node, a) as usize, None)),
                ),
                KIND_CHANCE => {
                    for c in 0..52u8 {
                        let ch = tree.children[node.children_start as usize + c as usize];
                        if ch != SENTINEL {
                            kids.push((ch as usize, Some(c)));
                        }
                    }
                }
                _ => {}
            }
            for &(c, card) in &kids {
                if level[c] != u32::MAX {
                    return Err("tree node reached twice".into());
                }
                if let (Some(k), 0) = (card, seg[n]) {
                    seg[c] = 1 + k;
                    level[c] = 0;
                    num_roots += 1;
                } else {
                    seg[c] = seg[n];
                    level[c] = level[n] + 1;
                }
                dealt[c] = match card {
                    Some(k) => dealt[n].push(k),
                    None => dealt[n],
                };
                let slots = if seg[c] == 0 {
                    &mut root_slots
                } else {
                    &mut card_slots[seg[c] as usize - 1]
                };
                for (k, s) in slots.iter_mut().enumerate() {
                    if card.is_some() || (node.kind == KIND_ACTION && node.player as usize == k) {
                        *s += 1;
                    }
                }
                order.push(c as u32);
            }
        }
        if order.len() != nn {
            return Err("tree has unreachable nodes".into());
        }
        let mut root_width = Vec::new();
        let mut card_width: Vec<Vec<u32>> = vec![Vec::new(); 52];
        for &n in &order {
            let (l, s) = (level[n as usize] as usize, seg[n as usize]);
            let w = if s == 0 {
                &mut root_width
            } else {
                &mut card_width[s as usize - 1]
            };
            if w.len() <= l {
                w.resize(l + 1, 0);
            }
            if s == 0 || l > 0 {
                w[l] += 1;
            }
        }
        Ok(Layout {
            order,
            seg,
            level,
            dealt,
            root_slots,
            root_width,
            card_slots,
            card_width,
            num_roots,
        })
    }

    /// Reach bytes and widest level of one group of first-layer cards.
    pub(crate) fn group_bytes(&self, cards: &[u8], nh: &[usize; NP]) -> (u64, u32) {
        let mut reach = 0u64;
        let mut width: Vec<u32> = Vec::new();
        for &c in cards {
            let s = &self.card_slots[c as usize];
            reach += (0..NP).map(|k| (s[k] * nh[k] * 4) as u64).sum::<u64>();
            let w = &self.card_width[c as usize];
            if width.len() < w.len() {
                width.resize(w.len(), 0);
            }
            for (l, &x) in w.iter().enumerate() {
                width[l] += x;
            }
        }
        (reach, width.into_iter().max().unwrap_or(0))
    }

    pub(crate) fn cards_present(&self) -> Vec<u8> {
        (0..52u8)
            .filter(|&c| self.card_slots[c as usize].iter().any(|&x| x > 0))
            .collect()
    }
}

/// Memory of a plan, by part.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuBytes {
    pub arenas: u64,
    pub reach: u64,
    pub values: u64,
    pub tables: u64,
}

impl GpuBytes {
    pub fn total(&self) -> u64 {
        self.arenas + self.reach + self.values + self.tables
    }
}

pub(crate) fn arena_bytes(spot: &MwSpot, storage: Storage, algo: Algorithm) -> u64 {
    let e: u64 = spot.tree.data_size.iter().sum();
    let nn = spot.tree.nodes.len() as u64;
    let pcfr = algo == Algorithm::PcfrPlus;
    match storage {
        Storage::F32 => e * if pcfr { 12 } else { 8 },
        Storage::Compressed => {
            e * if pcfr { 6 } else { 4 } + nn * 4 * NP as u64 * if pcfr { 3 } else { 2 }
        }
    }
}

pub(crate) fn table_bytes(spot: &MwSpot, river_slots: usize) -> u64 {
    let nn = spot.tree.nodes.len() as u64;
    // per node: player, na, offset (8), children start, cdiv, class, river,
    // cfv slot, 3 reach slots, lock offset (8); level lists; chance edges.
    nn * 72
        + spot.tree.children.len() as u64 * 4
        + river_slots as u64 * (2704 * 4 + 53 * 4 * NP as u64)
        + spot.hands.iter().map(|h| h.len() as u64 * 64).sum::<u64>()
}

/// Groups first-layer cards so each group's scratch fits `scratch` bytes.
/// None when even single cards do not fit.
pub(crate) fn group_cards(layout: &Layout, nh: &[usize; NP], scratch: u64) -> Option<Vec<Vec<u8>>> {
    let nh_max = *nh.iter().max().unwrap() as u64;
    let root_width = layout.root_width.iter().copied().max().unwrap_or(0) as u64;
    let cost = |cards: &[u8]| {
        let (reach, w) = layout.group_bytes(cards, nh);
        reach + 2 * (w as u64).max(root_width) * nh_max * 4
    };
    let mut groups: Vec<Vec<u8>> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    for c in layout.cards_present() {
        cur.push(c);
        if cost(&cur) > scratch {
            cur.pop();
            if cur.is_empty() {
                return None;
            }
            groups.push(std::mem::take(&mut cur));
            cur.push(c);
            if cost(&cur) > scratch {
                return None;
            }
        }
    }
    if !cur.is_empty() {
        groups.push(cur);
    }
    Some(groups)
}

pub(crate) fn plan_bytes(
    spot: &MwSpot,
    layout: &Layout,
    groups: &[Vec<u8>],
    storage: Storage,
    algo: Algorithm,
    river_slots: usize,
) -> GpuBytes {
    let nh: [usize; NP] = std::array::from_fn(|k| spot.hands[k].len());
    let nh_max = *nh.iter().max().unwrap() as u64;
    let mut reach_slots = layout.root_slots;
    let mut width = layout.root_width.iter().copied().max().unwrap_or(0);
    let mut max_group = [0usize; NP];
    for g in groups {
        let mut s = [0usize; NP];
        for &c in g {
            for k in 0..NP {
                s[k] += layout.card_slots[c as usize][k];
            }
        }
        for k in 0..NP {
            max_group[k] = max_group[k].max(s[k]);
        }
        width = width.max(layout.group_bytes(g, &nh).1);
    }
    for k in 0..NP {
        reach_slots[k] += max_group[k];
    }
    GpuBytes {
        arenas: arena_bytes(spot, storage, algo),
        reach: (0..NP).map(|k| (reach_slots[k] * nh[k] * 4) as u64).sum(),
        values: (2 * width as u64 + layout.num_roots as u64) * nh_max * 4,
        tables: table_bytes(spot, river_slots),
    }
}

/// How a spot runs within `budget` device bytes: storage, first-layer card
/// groups and memory. Prefers f32 arenas, then as few groups as fit.
pub(crate) fn choose(
    spot: &MwSpot,
    layout: &Layout,
    algo: Algorithm,
    budget: u64,
    opts: &MwGpuOptions,
    river_slots: usize,
) -> Result<(Storage, Vec<Vec<u8>>, GpuBytes), String> {
    let nh: [usize; NP] = std::array::from_fn(|k| spot.hands[k].len());
    let nh_max = *nh.iter().max().unwrap() as u64;
    let all = layout.cards_present();
    let max_na = max_actions(spot);
    let storages: Vec<Storage> = match opts.storage {
        Some(Storage::Compressed) if max_na > MAX_ACTIONS_Q => {
            return Err(format!(
                "compressed GPU arenas support at most {MAX_ACTIONS_Q} actions per node"
            ))
        }
        Some(s) => vec![s],
        None if max_na > MAX_ACTIONS_Q => vec![Storage::F32],
        None => vec![Storage::F32, Storage::Compressed],
    };
    let mut smallest: Option<GpuBytes> = None;
    for &storage in &storages {
        let groups: Vec<Vec<u8>> = match opts.max_cards_per_group {
            Some(k) => all.chunks(k.max(1)).map(|c| c.to_vec()).collect(),
            None => {
                let single: Vec<Vec<u8>> = if all.is_empty() {
                    vec![]
                } else {
                    vec![all.clone()]
                };
                let b = plan_bytes(spot, layout, &single, storage, algo, river_slots);
                if b.total() <= budget {
                    single
                } else {
                    let resident = b.arenas
                        + b.tables
                        + layout
                            .root_slots
                            .iter()
                            .zip(&nh)
                            .map(|(&s, &h)| (s * h * 4) as u64)
                            .sum::<u64>()
                        + layout.num_roots as u64 * nh_max * 4;
                    match budget
                        .checked_sub(resident)
                        .and_then(|scratch| group_cards(layout, &nh, scratch))
                    {
                        Some(g) => g,
                        None => {
                            let singles: Vec<Vec<u8>> = all.iter().map(|&c| vec![c]).collect();
                            let b = plan_bytes(spot, layout, &singles, storage, algo, river_slots);
                            if smallest.map_or(true, |x| b.total() < x.total()) {
                                smallest = Some(b);
                            }
                            continue;
                        }
                    }
                }
            }
        };
        let b = plan_bytes(spot, layout, &groups, storage, algo, river_slots);
        if b.total() <= budget {
            return Ok((storage, groups, b));
        }
        if smallest.map_or(true, |x| b.total() < x.total()) {
            smallest = Some(b);
        }
    }
    let b = smallest.unwrap_or_default();
    Err(format!(
        "spot needs at least {:.2} GB of GPU memory ({:.2} GB arenas, {:.2} GB reach, {:.2} GB values, {:.2} GB tables); {:.2} GB available",
        b.total() as f64 / 1e9,
        b.arenas as f64 / 1e9,
        b.reach as f64 / 1e9,
        b.values as f64 / 1e9,
        b.tables as f64 / 1e9,
        budget as f64 / 1e9
    ))
}

pub(crate) fn max_actions(spot: &MwSpot) -> usize {
    spot.tree
        .nodes
        .iter()
        .filter(|n| n.kind == KIND_ACTION)
        .map(|n| n.num_children as usize)
        .max()
        .unwrap_or(0)
}

/// Terminal payoff classes and river boards (independent of grouping).
pub(crate) struct Terminals {
    pub(crate) node_class: Vec<i32>,
    pub(crate) node_river: Vec<i32>,
    pub(crate) coef: Vec<f32>,
    /// ICM order coefficients, 6 per player per class (mw_icm_order).
    pub(crate) ocoef: Vec<f32>,
    pub(crate) river_keys: Vec<usize>,
}

pub(crate) fn terminals(spot: &MwSpot, layout: &Layout) -> Terminals {
    let tree = &spot.tree;
    let nn = tree.nodes.len();
    let mut node_class = vec![-1i32; nn];
    let mut node_river = vec![-1i32; nn];
    let mut classes: HashMap<Vec<u32>, i32> = HashMap::new();
    let mut coef: Vec<f32> = Vec::new();
    let mut ocoef: Vec<f32> = Vec::new();
    let mut river_slots: HashMap<usize, i32> = HashMap::new();
    let mut river_keys: Vec<usize> = Vec::new();
    for (n, node) in tree.nodes.iter().enumerate() {
        if node.kind != KIND_TERM_FOLD && node.kind != KIND_TERM_SHOWDOWN {
            continue;
        }
        let mut c27 = [0f32; 27];
        for p in 0..NP {
            let cf = super::eval::basis_coeffs(&spot.payoff_table(node, p));
            for x in 0..3 {
                for y in 0..3 {
                    c27[p * 9 + x * 3 + y] = cf[x][y] as f32;
                }
            }
        }
        // Opponents' order under ICM: above / below p when p is live,
        // over all hands when p has folded (see multiway::icm).
        let mut o18 = [0f32; 18];
        if let (Some(icm), KIND_TERM_SHOWDOWN) = (&spot.icm, node.kind) {
            for p in 0..NP {
                let o = icm.order(node, p);
                let at = if node.live & (1 << p) == 0 {
                    [4, 5, 99, 99]
                } else {
                    [0, 1, 2, 3]
                };
                for k in 0..4 {
                    if at[k] < 6 {
                        o18[p * 6 + at[k]] = o[k] as f32;
                    }
                }
            }
        }
        let key: Vec<u32> = c27.iter().chain(&o18).map(|v| v.to_bits()).collect();
        let next = classes.len() as i32;
        node_class[n] = *classes.entry(key).or_insert_with(|| {
            coef.extend_from_slice(&c27);
            ocoef.extend_from_slice(&o18);
            next
        });
        if node.kind == KIND_TERM_SHOWDOWN {
            let k = spot.river.key(layout.dealt[n].as_slice());
            let next = river_keys.len() as i32;
            node_river[n] = *river_slots.entry(k).or_insert_with(|| {
                river_keys.push(k);
                next
            });
        }
    }
    if coef.is_empty() {
        coef.push(0.0);
        ocoef.push(0.0);
    }
    Terminals {
        node_class,
        node_river,
        coef,
        ocoef,
        river_keys,
    }
}

/// Host-side layout of the tree for the kernels.
pub(crate) struct Plan {
    pub(crate) sweeps: Vec<Sweep>,
    pub(crate) action: Vec<u32>,
    pub(crate) chance: Vec<u32>,
    pub(crate) edge_par: Vec<u32>,
    pub(crate) edge_chi: Vec<u32>,
    pub(crate) edge_card: Vec<u32>,
    pub(crate) fold: Vec<u32>,
    pub(crate) show: Vec<u32>,
    pub(crate) node_player: Vec<i32>,
    pub(crate) node_na: Vec<i32>,
    pub(crate) node_off: Vec<u64>,
    pub(crate) node_cs: Vec<u32>,
    pub(crate) node_cdiv: Vec<f32>,
    pub(crate) node_class: Vec<i32>,
    pub(crate) node_river: Vec<i32>,
    pub(crate) cfv_slot: Vec<u32>,
    pub(crate) cfv_slots: usize,
    pub(crate) reach_slot: [Vec<u32>; NP],
    pub(crate) reach_slots: [usize; NP],
    pub(crate) coef: Vec<f32>,
    pub(crate) ocoef: Vec<f32>,
    pub(crate) srt_off: [Vec<u32>; NP],
    pub(crate) srt_str: [Vec<u32>; NP],
    pub(crate) srt_idx: [Vec<u32>; NP],
    pub(crate) cpos_off: [Vec<u32>; NP],
    pub(crate) cpos: [Vec<u32>; NP],
    pub(crate) rank_pair: Vec<u32>,
    pub(crate) max_sorted: [usize; NP],
}

impl Plan {
    pub(crate) fn build(
        spot: &MwSpot,
        layout: &Layout,
        term: Terminals,
        groups: &[Vec<u8>],
    ) -> Result<Plan, String> {
        let tree = &spot.tree;
        let nn = tree.nodes.len();
        let mut group_of = [usize::MAX; 52];
        for (g, cards) in groups.iter().enumerate() {
            for &c in cards {
                group_of[c as usize] = g;
            }
        }
        // Sweep of each node: 0 = root part, 1 + group.
        let sweep_of = |n: usize| -> usize {
            match layout.seg[n] {
                0 => 0,
                s => 1 + group_of[s as usize - 1],
            }
        };
        let num_sweeps = 1 + groups.len();
        let mut num_levels = vec![0usize; num_sweeps];
        for n in 0..nn {
            let s = sweep_of(n);
            num_levels[s] = num_levels[s].max(layout.level[n] as usize + 1);
        }

        // cfv slots: index within (sweep, level); halves alternate by level
        // parity; group roots get resident slots after both halves.
        let mut width: Vec<Vec<u32>> = num_levels.iter().map(|&l| vec![0u32; l]).collect();
        let mut cfv_slot = vec![0u32; nn];
        let mut root_idx = vec![u32::MAX; nn];
        let mut roots = 0u32;
        for &n in &layout.order {
            let n = n as usize;
            let s = sweep_of(n);
            let l = layout.level[n] as usize;
            if s > 0 && l == 0 {
                root_idx[n] = roots;
                roots += 1;
            } else {
                cfv_slot[n] = width[s][l];
                width[s][l] += 1;
            }
        }
        let w = width
            .iter()
            .flat_map(|v| v.iter().copied())
            .max()
            .unwrap_or(0);
        for n in 0..nn {
            if root_idx[n] != u32::MAX {
                cfv_slot[n] = 2 * w + root_idx[n];
            } else if layout.level[n] % 2 == 1 {
                cfv_slot[n] += w;
            }
        }

        // Reach slots (BFS order: parents first). The root part counts from
        // 0 with the owner trick; every group counts from the root part's
        // total, sharing one scratch region.
        let mut reach_slot: [Vec<u32>; NP] = std::array::from_fn(|_| vec![0u32; nn]);
        let mut next_slot: Vec<[usize; NP]> = vec![layout.root_slots; num_sweeps];
        next_slot[0] = [1; NP];
        let mut kids: Vec<(usize, bool)> = Vec::new();
        for &n in &layout.order {
            let n = n as usize;
            let node = &tree.nodes[n];
            kids.clear();
            match node.kind {
                KIND_ACTION => kids.extend(
                    (0..node.num_children as usize).map(|a| (tree.child(node, a) as usize, false)),
                ),
                KIND_CHANCE => kids.extend(
                    (0..52usize)
                        .map(|c| tree.children[node.children_start as usize + c])
                        .filter(|&ch| ch != SENTINEL)
                        .map(|ch| (ch as usize, true)),
                ),
                _ => {}
            }
            for &(c, chance) in &kids {
                let s = sweep_of(c);
                for k in 0..NP {
                    if chance || (node.kind == KIND_ACTION && node.player as usize == k) {
                        reach_slot[k][c] = next_slot[s][k] as u32;
                        next_slot[s][k] += 1;
                    } else {
                        reach_slot[k][c] = reach_slot[k][n];
                    }
                }
            }
        }
        let reach_slots: [usize; NP] =
            std::array::from_fn(|k| next_slot.iter().map(|x| x[k]).max().unwrap());

        // Work lists, sweep by sweep, level by level.
        let mut by: Vec<Vec<[Vec<u32>; 4]>> = num_levels
            .iter()
            .map(|&l| (0..l).map(|_| Default::default()).collect())
            .collect();
        let mut edges: Vec<Vec<Vec<(u32, u32, u32)>>> =
            num_levels.iter().map(|&l| vec![Vec::new(); l]).collect();
        let mut entry: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new(); num_sweeps];
        for &n in &layout.order {
            let nu = n as usize;
            let node = &tree.nodes[nu];
            let s = sweep_of(nu);
            let l = layout.level[nu] as usize;
            let k = match node.kind {
                KIND_ACTION => 0,
                KIND_CHANCE => 1,
                KIND_TERM_FOLD => 2,
                KIND_TERM_SHOWDOWN => 3,
                _ => return Err("unknown node kind".into()),
            };
            by[s][l][k].push(n);
            if node.kind == KIND_CHANCE {
                for c in 0..52u32 {
                    let ch = tree.children[node.children_start as usize + c as usize];
                    if ch == SENTINEL {
                        continue;
                    }
                    let cs = sweep_of(ch as usize);
                    if cs == s {
                        edges[s][l].push((n, ch, c));
                    } else {
                        entry[cs].push((n, ch, c));
                    }
                }
            }
        }
        let mut lists: [Vec<u32>; 4] = Default::default();
        let (mut edge_par, mut edge_chi, mut edge_card) = (Vec::new(), Vec::new(), Vec::new());
        let mut push_edges = |list: &[(u32, u32, u32)]| {
            let span = Span {
                start: edge_par.len() as i32,
                count: list.len() as i32,
            };
            for &(a, b, c) in list {
                edge_par.push(a);
                edge_chi.push(b);
                edge_card.push(c);
            }
            span
        };
        let mut sweeps = Vec::with_capacity(num_sweeps);
        for s in 0..num_sweeps {
            let mut sw = Sweep {
                entry: push_edges(&entry[s]),
                levels: Vec::new(),
            };
            for l in 0..num_levels[s] {
                let mut spans = [Span::default(); 4];
                for (k, out) in lists.iter_mut().enumerate() {
                    spans[k] = Span {
                        start: out.len() as i32,
                        count: by[s][l][k].len() as i32,
                    };
                    out.extend_from_slice(&by[s][l][k]);
                }
                sw.levels.push(LevelSpans {
                    action: spans[0],
                    chance: spans[1],
                    fold: spans[2],
                    show: spans[3],
                    edge: push_edges(&edges[s][l]),
                });
            }
            sweeps.push(sw);
        }
        let [action, chance, fold, show] = lists;

        let mut node_player = vec![-1i32; nn];
        let mut node_na = vec![0i32; nn];
        let mut node_off = vec![0u64; nn];
        let mut node_cs = vec![0u32; nn];
        let mut node_cdiv = vec![0f32; nn];
        for (n, node) in tree.nodes.iter().enumerate() {
            node_cs[n] = node.children_start;
            match node.kind {
                KIND_ACTION => {
                    node_player[n] = node.player as i32;
                    node_na[n] = node.num_children as i32;
                    node_off[n] = node.data_offset;
                }
                KIND_CHANCE => node_cdiv[n] = 1.0 / (44 - node.street as i32) as f32,
                _ => {}
            }
        }

        // River boards.
        let mut srt_off: [Vec<u32>; NP] = Default::default();
        let mut srt_str: [Vec<u32>; NP] = Default::default();
        let mut srt_idx: [Vec<u32>; NP] = Default::default();
        let mut cpos_off: [Vec<u32>; NP] = Default::default();
        let mut cpos: [Vec<u32>; NP] = Default::default();
        let mut rank_pair = Vec::with_capacity(term.river_keys.len() * 2704);
        let mut max_sorted = [0usize; NP];
        for &key in &term.river_keys {
            let ev = spot.river.entries[key]
                .as_deref()
                .ok_or("river eval missing")?;
            rank_pair.extend_from_slice(&ev.rank_pair);
            for k in 0..NP {
                srt_off[k].push(srt_str[k].len() as u32);
                let list = &ev.sorted[k];
                max_sorted[k] = max_sorted[k].max(list.len());
                let mut by_card: Vec<Vec<u32>> = vec![Vec::new(); 52];
                for (pos, &(s, i)) in list.iter().enumerate() {
                    srt_str[k].push(s);
                    srt_idx[k].push(i as u32);
                    let h = &spot.hands[k][i as usize];
                    by_card[h.c1 as usize].push(pos as u32);
                    by_card[h.c2 as usize].push(pos as u32);
                }
                for v in by_card {
                    cpos_off[k].push(cpos[k].len() as u32);
                    cpos[k].extend(v);
                }
                cpos_off[k].push(cpos[k].len() as u32);
            }
        }
        for k in 0..NP {
            srt_off[k].push(srt_str[k].len() as u32);
        }

        Ok(Plan {
            sweeps,
            action,
            chance,
            edge_par,
            edge_chi,
            edge_card,
            fold,
            show,
            node_player,
            node_na,
            node_off,
            node_cs,
            node_cdiv,
            node_class: term.node_class,
            node_river: term.node_river,
            cfv_slot,
            cfv_slots: 2 * w as usize + roots as usize,
            reach_slot,
            reach_slots,
            coef: term.coef,
            ocoef: term.ocoef,
            srt_off,
            srt_str,
            srt_idx,
            cpos_off,
            cpos,
            rank_pair,
            max_sorted,
        })
    }
}

/// Device memory a spot needs: (fully resident with f32 arenas, smallest
/// workable plan). The second decides whether the GPU can take it at all.
/// (Metal adds its own scratch: `metal/multiway`.)
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub fn estimate_device_bytes(spot: &MwSpot, algo: Algorithm) -> (u64, u64) {
    estimate_device_bytes_plus(spot, algo, |_| 0)
}

/// `estimate_device_bytes` with `extra` bytes on top of every plan: device
/// memory an engine allocates beyond the plan (given the terminals).
pub(crate) fn estimate_device_bytes_plus(
    spot: &MwSpot,
    algo: Algorithm,
    extra: impl FnOnce(&Terminals) -> u64,
) -> (u64, u64) {
    let Ok(layout) = Layout::build(spot) else {
        return (0, 0);
    };
    let term = terminals(spot, &layout);
    let rivers = term.river_keys.len();
    let extra = extra(&term);
    let all = layout.cards_present();
    let single: Vec<Vec<u8>> = if all.is_empty() {
        vec![]
    } else {
        vec![all.clone()]
    };
    let full =
        plan_bytes(spot, &layout, &single, Storage::F32, algo, rivers).total() + HEADROOM + extra;
    let singles: Vec<Vec<u8>> = all.iter().map(|&c| vec![c]).collect();
    let max_na = max_actions(spot);
    let storage = if max_na > MAX_ACTIONS_Q {
        Storage::F32
    } else {
        Storage::Compressed
    };
    let min = plan_bytes(spot, &layout, &singles, storage, algo, rivers).total() + HEADROOM + extra;
    (full, min.min(full))
}

/// Device bytes a solve may plan for. `SOLVER_GPU_MEM_GB` overrides it.
/// On Windows (WDDM) the driver's free-memory figure ignores what the
/// desktop holds and allocations past physical VRAM succeed but page to
/// system RAM, so the budget also keeps 12% of the card free there.
pub(crate) fn device_budget(free: u64, total: u64) -> u64 {
    if let Some(gb) = std::env::var("SOLVER_GPU_MEM_GB")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    {
        return (gb * 1e9) as u64;
    }
    let cap = if cfg!(windows) {
        total - total / 8
    } else {
        total
    };
    free.min(cap).saturating_sub(HEADROOM)
}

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

/// Decodes one player's arena into f32 (node by node for compressed stores).
pub(crate) fn store_to_f32(spot: &MwSpot, p: usize, store: &Store, len: usize) -> Vec<f32> {
    let mut out = vec![0f32; len];
    match store {
        Store::F32(b) => out[..b.len()].copy_from_slice(b.as_slice()),
        _ => for_nodes(spot, p, |i, off, k| unsafe {
            store.read_f32(i, off as u64, k, &mut out[off..off + k])
        }),
    }
    out
}

pub(crate) fn for_nodes(spot: &MwSpot, p: usize, mut f: impl FnMut(u32, usize, usize)) {
    let nh = spot.hands[p].len();
    for (i, n) in spot.tree.nodes.iter().enumerate() {
        if n.kind == KIND_ACTION && n.player as usize == p {
            f(
                i as u32,
                n.data_offset as usize,
                n.num_children as usize * nh,
            );
        }
    }
}

pub(crate) fn encode_signed(spot: &MwSpot, p: usize, store: &Store) -> (Vec<i16>, Vec<f32>) {
    let mut q = vec![0i16; spot.tree.data_size[p] as usize];
    let mut sc = vec![0f32; spot.tree.nodes.len()];
    let mut buf = Vec::new();
    for_nodes(spot, p, |i, off, k| {
        buf.resize(k, 0f32);
        unsafe { store.read_f32(i, off as u64, k, &mut buf) };
        sc[i as usize] = crate::store::encode_i16(&buf, &mut q[off..off + k]);
    });
    (q, sc)
}

pub(crate) fn encode_unsigned(spot: &MwSpot, p: usize, store: &Store) -> (Vec<u16>, Vec<f32>) {
    let mut q = vec![0u16; spot.tree.data_size[p] as usize];
    let mut sc = vec![0f32; spot.tree.nodes.len()];
    let mut buf = Vec::new();
    for_nodes(spot, p, |i, off, k| {
        buf.resize(k, 0f32);
        unsafe { store.read_f32(i, off as u64, k, &mut buf) };
        sc[i as usize] = crate::store::encode_u16(&buf, &mut q[off..off + k]);
    });
    (q, sc)
}

/// Dynamic shared memory of the showdown kernel for traverser p: the
/// fast layout, or the lean one without the copies of the rank table
/// and the card lists (see `mw_up_show`).
pub(crate) fn show_shared_bytes(max_sorted: &[usize; NP], p: usize, lean: bool) -> usize {
    let (q, r) = others(p);
    if lean {
        (2 * 2704 + 4 * max_sorted[q] + 3 * max_sorted[r]) * 4
    } else {
        (3 * 2704 + 6 * max_sorted[q] + 5 * max_sorted[r]) * 4
    }
}

/// Dynamic shared memory of the ICM order kernel for traverser p.
pub(crate) fn icm_order_shared_bytes(max_sorted: &[usize; NP], p: usize) -> usize {
    let (q, r) = others(p);
    (2 * 2704 + 3 * max_sorted[q] + 9 * max_sorted[r]) * 4
}

/// Per-hand tables of the terminal kernels.
pub(crate) struct HandTables {
    pub(crate) c1: [Vec<u32>; NP],
    pub(crate) c2: [Vec<u32>; NP],
    pub(crate) mask: [Vec<u64>; NP],
    /// same[p][j]: hand j of q (first opponent) as a hand of r, if held.
    pub(crate) same: [Vec<u32>; NP],
}

impl HandTables {
    pub(crate) fn build(spot: &MwSpot) -> HandTables {
        let hands = &spot.hands;
        let c1: [Vec<u32>; NP] =
            std::array::from_fn(|k| hands[k].iter().map(|h| h.c1 as u32).collect());
        let c2: [Vec<u32>; NP] =
            std::array::from_fn(|k| hands[k].iter().map(|h| h.c2 as u32).collect());
        let mask: [Vec<u64>; NP] =
            std::array::from_fn(|k| hands[k].iter().map(|h| h.mask).collect());
        // same[p][j]: hand j of q (first opponent) as a hand of r, if held.
        let same: [Vec<u32>; NP] = std::array::from_fn(|p| {
            let (q, r) = others(p);
            spot.hand_combo[q]
                .iter()
                .map(|&k| {
                    let j = spot.combo_hand[r][k as usize];
                    if j == super::game::NO_HAND {
                        u32::MAX
                    } else {
                        j as u32
                    }
                })
                .collect()
        });
        HandTables { c1, c2, mask, same }
    }
}
