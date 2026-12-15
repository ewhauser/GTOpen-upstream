//! Exact host mapping for GPU arenas containing only visited action nodes.
//!
//! The mapping itself is host-only (shared by the CUDA and Metal engines):
//! `stage*` builds an arena image in a caller-supplied buffer, and the CUDA
//! `upload*` wrappers copy that image to the device.
#[cfg(feature = "gpu")]
use std::sync::Arc;

#[cfg(feature = "gpu")]
use cudarc::driver::{CudaSlice, CudaStream};
use rayon::prelude::*;

#[cfg(feature = "gpu")]
use super::e;
use super::plan::GpuPlan;
use crate::{cfr::Solver, store::Store, tree::KIND_ACTION};

/// An arena image for the device (see [`ArenaLayout::stage_prechecked`]).
// Metal builds its images in place: it never reads the staged slice back.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(super) enum Staged<'a> {
    /// Every value is +0.0: allocate zeroed memory, nothing to copy.
    Zeros,
    /// The host store's own f32 buffer, already in device layout.
    Direct(&'a [f32]),
    /// The image, decoded or packed into the staging buffer.
    Packed(&'a [f32]),
}

struct ActiveBlock {
    node: u32,
    host: u64,
    device: usize,
    len: usize,
}

struct CopySpan {
    host: u64,
    device: usize,
    len: usize,
}

struct InactiveBlock {
    node: u32,
    host: u64,
    len: usize,
    // usize::MAX represents a block of positive-zero bits. Signed zero and
    // every other initial bit pattern have an explicit snapshot.
    initial: [usize; 2],
}

pub(super) struct ArenaLayout {
    compact: bool,
    len: usize,
    active: Vec<ActiveBlock>,
    copies: Vec<CopySpan>,
    inactive: Vec<InactiveBlock>,
    initial: [Vec<f32>; 2],
    zeros: Vec<f32>,
}

// A constructor-local proof, tied to an immutable borrow of this exact Store.
// It does not survive initialization or permit a later mutation/traversal.
pub(super) struct ZeroCheck<'a> {
    store: &'a Store,
    positive: bool,
}

impl<'a> ZeroCheck<'a> {
    pub(super) fn new(store: &'a Store) -> Self {
        let zero = match store {
            Store::I16 { q, scale } => {
                scale.as_slice().iter().all(|v| v.to_bits() == 0)
                    && q.as_slice().iter().fold(0u16, |bits, &v| bits | v as u16) == 0
            }
            Store::U16 { q, scale } => {
                scale.as_slice().iter().all(|v| v.to_bits() == 0)
                    && q.as_slice().iter().fold(0u16, |bits, &v| bits | v) == 0
            }
            Store::F32(_) => false,
        };
        Self {
            store,
            positive: zero,
        }
    }

    fn positive_for(&self, store: &Store) -> Option<bool> {
        std::ptr::eq(self.store, store).then_some(self.positive)
    }
}

impl ArenaLayout {
    pub(super) fn new(solver: &Solver, plan: &GpuPlan, p: usize) -> Self {
        let len = plan.arena_elements[p];
        let compact = len != solver.spot.tree.data_size[p] as usize
            || solver.spot.tree.nodes.iter().enumerate().any(|(i, n)| {
                n.kind == KIND_ACTION
                    && n.player as usize == p
                    && plan.node_data_off[i] != n.data_offset
            });
        let mut layout = Self {
            compact,
            len,
            active: Vec::new(),
            copies: Vec::new(),
            inactive: Vec::new(),
            initial: [Vec::new(), Vec::new()],
            zeros: Vec::new(),
        };
        if compact {
            let nh = solver.spot.hands[p].len();
            let mut max_inactive = 0;
            for (i, node) in solver.spot.tree.nodes.iter().enumerate() {
                if node.kind != KIND_ACTION || node.player as usize != p {
                    continue;
                }
                let count = node.num_children as usize * nh;
                let off = plan.node_data_off[i];
                if off == u64::MAX {
                    max_inactive = max_inactive.max(count);
                    layout.inactive.push(InactiveBlock {
                        node: i as u32,
                        host: node.data_offset,
                        len: count,
                        initial: [usize::MAX; 2],
                    });
                } else {
                    layout.active.push(ActiveBlock {
                        node: i as u32,
                        host: node.data_offset,
                        device: off as usize,
                        len: count,
                    });
                }
            }
            layout.zeros.resize(max_inactive, 0.0);
            for block in &layout.active {
                if let Some(last) = layout.copies.last_mut() {
                    if last.host + last.len as u64 == block.host
                        && last.device + last.len == block.device
                    {
                        last.len += block.len;
                        continue;
                    }
                }
                layout.copies.push(CopySpan {
                    host: block.host,
                    device: block.device,
                    len: block.len,
                });
            }
        }
        layout
    }

    fn can_upload_zeros(&self, store: &Store, which: usize) -> bool {
        // Both inputs must prove positive-zero decoded bits: a negative q
        // with +0 scale, or a zero q with -0 scale, can decode to -0.0.
        // Check scales first so a warm arena can reject this path cheaply.
        self.can_upload_prechecked(store, which, &ZeroCheck::new(store))
    }

    fn can_upload_prechecked(&self, store: &Store, which: usize, check: &ZeroCheck<'_>) -> bool {
        let zero = check.positive_for(store) == Some(true);
        // Keep previously captured inactive state on the existing path if a
        // layout is reused. Fresh layouts already have the zero sentinels.
        zero && self.initial[which].is_empty()
            && self
                .inactive
                .iter()
                .all(|block| block.initial[which] == usize::MAX)
    }

    #[cfg(feature = "gpu")]
    pub(super) fn upload(
        &mut self,
        stream: &Arc<CudaStream>,
        solver: &Solver,
        p: usize,
        which: usize,
        staging: &mut [f32],
    ) -> Result<CudaSlice<f32>, String> {
        self.upload_prechecked(stream, solver, p, which, staging, None)
    }

    #[cfg(feature = "gpu")]
    pub(super) fn upload_prechecked(
        &mut self,
        stream: &Arc<CudaStream>,
        solver: &Solver,
        p: usize,
        which: usize,
        staging: &mut [f32],
        check: Option<&ZeroCheck<'_>>,
    ) -> Result<CudaSlice<f32>, String> {
        match self.stage_prechecked(solver, p, which, staging, check) {
            Staged::Zeros => {
                // Fresh compressed arenas need neither f32 host decoding nor a
                // host-to-device copy. Inactive positive-zero sentinels stay intact.
                let device = stream.alloc_zeros::<f32>(self.len).map_err(e)?;
                stream.synchronize().map_err(e)?;
                Ok(device)
            }
            Staged::Direct(data) => stream.clone_htod(data).map_err(e),
            Staged::Packed(data) => {
                let device = stream.clone_htod(data).map_err(e)?;
                // The same pinned allocation stages the next upload and all downloads.
                stream.synchronize().map_err(e)?;
                Ok(device)
            }
        }
    }

    /// The device image of player `p`'s regrets (`which` 0) or strategy
    /// sums (1): zeros, the store itself, or decoded/packed into `staging`
    /// (at least the arena's length). Records the inactive blocks' initial
    /// values so downloads can restore them.
    pub(super) fn stage_prechecked<'a>(
        &mut self,
        solver: &'a Solver,
        p: usize,
        which: usize,
        staging: &'a mut [f32],
        check: Option<&ZeroCheck<'_>>,
    ) -> Staged<'a> {
        let store = if which == 0 {
            &solver.regrets[p]
        } else {
            &solver.strat[p]
        };
        let zero = match check {
            Some(check) => self.can_upload_prechecked(store, which, check),
            None => self.can_upload_zeros(store, which),
        };
        if zero {
            return Staged::Zeros;
        }
        if !self.compact {
            if let Store::F32(b) = store {
                return Staged::Direct(b.as_slice());
            }
            // Decode directly into the reusable pinned allocation. A full
            // temporary f32 image would duplicate this buffer for each upload.
            let data = &mut staging[..self.len];
            let nh = solver.spot.hands[p].len();
            for (i, node) in solver.spot.tree.nodes.iter().enumerate() {
                if node.kind == KIND_ACTION && node.player as usize == p {
                    let len = node.num_children as usize * nh;
                    let off = node.data_offset as usize;
                    unsafe {
                        store.read_f32(i as u32, node.data_offset, len, &mut data[off..off + len]);
                    }
                }
            }
            return Staged::Packed(data);
        }
        let packed = &mut staging[..self.len];
        if let Store::F32(buf) = store {
            for span in &self.copies {
                let host = span.host as usize;
                packed[span.device..span.device + span.len]
                    .copy_from_slice(&buf.as_slice()[host..host + span.len]);
            }
        } else {
            for block in &self.active {
                unsafe {
                    store.read_f32(
                        block.node,
                        block.host,
                        block.len,
                        &mut packed[block.device..block.device + block.len],
                    );
                }
            }
        }
        let mut scratch = vec![0.0; self.zeros.len()];
        for block in &mut self.inactive {
            let values = if let Store::F32(buf) = store {
                let host = block.host as usize;
                &buf.as_slice()[host..host + block.len]
            } else {
                let values = &mut scratch[..block.len];
                unsafe {
                    store.read_f32(block.node, block.host, block.len, values);
                }
                &values[..]
            };
            // A bitwise OR reduction can vectorize the cold zero-block scan;
            // comparison by bits still preserves -0.0 and non-finite payloads.
            if values.iter().fold(0u32, |bits, v| bits | v.to_bits()) != 0 {
                block.initial[which] = self.initial[which].len();
                self.initial[which].extend_from_slice(values);
            }
        }
        // These snapshots are immutable for the engine's lifetime. CPU
        // queries can materialize suit siblings between downloads; a later
        // sync must restore exactly what the former full GPU arena held.
        self.initial[which].shrink_to_fit();
        Staged::Packed(packed)
    }

    /// Upload an explicit store of player `p`'s layout (the free villain's
    /// arenas). Inactive blocks are left out: the main upload's snapshots
    /// restore them on download.
    #[cfg(feature = "gpu")]
    pub(super) fn upload_store(
        &self,
        stream: &Arc<CudaStream>,
        solver: &Solver,
        p: usize,
        store: &Store,
        staging: &mut [f32],
    ) -> Result<CudaSlice<f32>, String> {
        match self.stage_store(solver, p, store, staging) {
            Staged::Direct(b) => stream.clone_htod(b).map_err(e),
            Staged::Packed(data) => {
                let device = stream.clone_htod(data).map_err(e)?;
                stream.synchronize().map_err(e)?;
                Ok(device)
            }
            Staged::Zeros => unreachable!("stage_store never stages zeros"),
        }
    }

    /// [`Self::upload_store`]'s image: the store itself (`Direct`) or
    /// decoded/packed into `staging` (`Staged`); never `Zeros`.
    pub(super) fn stage_store<'a>(
        &self,
        solver: &Solver,
        p: usize,
        store: &'a Store,
        staging: &'a mut [f32],
    ) -> Staged<'a> {
        let data = &mut staging[..self.len];
        if !self.compact {
            if let Store::F32(b) = store {
                return Staged::Direct(b.as_slice());
            }
            let nh = solver.spot.hands[p].len();
            for (i, node) in solver.spot.tree.nodes.iter().enumerate() {
                if node.kind == KIND_ACTION && node.player as usize == p {
                    let len = node.num_children as usize * nh;
                    let off = node.data_offset as usize;
                    unsafe {
                        store.read_f32(i as u32, node.data_offset, len, &mut data[off..off + len]);
                    }
                }
            }
        } else if let Store::F32(buf) = store {
            for span in &self.copies {
                let host = span.host as usize;
                data[span.device..span.device + span.len]
                    .copy_from_slice(&buf.as_slice()[host..host + span.len]);
            }
        } else {
            for block in &self.active {
                unsafe {
                    store.read_f32(
                        block.node,
                        block.host,
                        block.len,
                        &mut data[block.device..block.device + block.len],
                    );
                }
            }
        }
        Staged::Packed(data)
    }

    pub(super) fn write(&self, solver: &Solver, p: usize, which: usize, data: &[f32]) {
        let store = if which == 0 {
            &solver.regrets[p]
        } else {
            &solver.strat[p]
        };
        self.write_store(solver, p, which, store, data);
    }

    /// `write` into an explicit store of player `p`'s layout (the free
    /// villain's arenas under "trust the read"). Inactive blocks restore the
    /// same snapshots: a device arena never changes them.
    pub(super) fn write_store(
        &self,
        solver: &Solver,
        p: usize,
        which: usize,
        store: &Store,
        data: &[f32],
    ) {
        if !self.compact {
            write_arena(solver, store, p, data);
            return;
        }
        if let Store::F32(buf) = store {
            // Host spans are disjoint, just like parallel CPU CFR arenas.
            self.copies.par_iter().for_each(|span| {
                unsafe { buf.slice(span.host, span.len) }
                    .copy_from_slice(&data[span.device..span.device + span.len]);
            });
            self.inactive.par_iter().for_each(|block| {
                let dst = unsafe { buf.slice(block.host, block.len) };
                let start = block.initial[which];
                if start == usize::MAX {
                    dst.fill(0.0);
                } else {
                    dst.copy_from_slice(&self.initial[which][start..start + block.len]);
                }
            });
            return;
        }
        self.active.par_iter().for_each(|block| unsafe {
            store.write_f32(
                block.node,
                block.host,
                block.len,
                &data[block.device..block.device + block.len],
            );
        });
        self.inactive.par_iter().for_each(|block| {
            let start = block.initial[which];
            let values = if start == usize::MAX {
                &self.zeros[..block.len]
            } else {
                &self.initial[which][start..start + block.len]
            };
            unsafe {
                store.write_f32(block.node, block.host, block.len, values);
            }
        });
    }
}

/// Write an f32 arena image into a CPU store (encoding if compressed).
pub(super) fn write_arena(solver: &Solver, store: &Store, p: usize, data: &[f32]) {
    match store {
        Store::F32(b) => unsafe { b.slice(0, data.len()) }.copy_from_slice(data),
        _ => {
            let nh = solver.spot.hands[p].len();
            // Every node owns disjoint entries and its own scale factor.
            solver
                .spot
                .tree
                .nodes
                .par_iter()
                .enumerate()
                .for_each(|(idx, node)| {
                    if node.kind == KIND_ACTION && node.player as usize == p {
                        let cnt = node.num_children as usize * nh;
                        let off = node.data_offset as usize;
                        unsafe {
                            store.write_f32(
                                idx as u32,
                                node.data_offset,
                                cnt,
                                &data[off..off + cnt],
                            );
                        }
                    }
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(compact: bool) -> ArenaLayout {
        ArenaLayout {
            compact,
            len: 4,
            active: Vec::new(),
            copies: Vec::new(),
            inactive: if compact {
                vec![InactiveBlock {
                    node: 1,
                    host: 2,
                    len: 2,
                    initial: [usize::MAX; 2],
                }]
            } else {
                Vec::new()
            },
            initial: [Vec::new(), Vec::new()],
            zeros: vec![0.0; 2],
        }
    }

    #[test]
    fn zero_upload_accepts_only_positive_zero_compressed_sources() {
        for compact in [false, true] {
            let layout = layout(compact);
            for store in [Store::i16(4, 2), Store::u16(4, 2)] {
                for which in 0..2 {
                    assert!(layout.can_upload_zeros(&store, which));
                }
                let mut decoded = [f32::NAN; 4];
                unsafe {
                    store.read_f32(0, 0, decoded.len(), &mut decoded);
                }
                assert!(decoded.iter().all(|v| v.to_bits() == 0));
                assert!(layout
                    .inactive
                    .iter()
                    .all(|block| block.initial == [usize::MAX; 2]));
                assert!(layout.initial.iter().all(Vec::is_empty));
            }
            assert!(!layout.can_upload_zeros(&Store::f32(4), 0));
        }
    }

    #[test]
    fn zero_upload_rejects_nonzero_quantized_values_with_zero_scale() {
        let layout = layout(true);
        let mut signed = Store::i16(4, 2);
        for value in [1, -1, i16::MIN, i16::MAX] {
            if let Store::I16 { q, .. } = &mut signed {
                q.as_mut_slice()[3] = value;
            }
            assert!(!layout.can_upload_zeros(&signed, 0));
        }
        let mut unsigned = Store::u16(4, 2);
        for value in [1, u16::MAX] {
            if let Store::U16 { q, .. } = &mut unsigned {
                q.as_mut_slice()[3] = value;
            }
            assert!(!layout.can_upload_zeros(&unsigned, 1));
        }
    }

    #[test]
    fn zero_upload_rejects_signed_zero_nonzero_and_nonfinite_scales() {
        let layout = layout(true);
        let values = [
            -0.0,
            1.0,
            -1.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0123),
        ];
        for mut store in [Store::i16(4, 2), Store::u16(4, 2)] {
            for value in values {
                match &mut store {
                    Store::I16 { scale, .. } | Store::U16 { scale, .. } => {
                        scale.as_mut_slice()[1] = value;
                    }
                    Store::F32(_) => unreachable!(),
                }
                assert!(
                    !layout.can_upload_zeros(&store, 0),
                    "scale bits {:08x}",
                    value.to_bits()
                );
            }
        }
    }

    #[test]
    fn zero_upload_preserves_existing_inactive_snapshot_metadata() {
        let mut layout = layout(true);
        let store = Store::i16(4, 2);
        layout.initial[0].push(-0.0);
        assert!(!layout.can_upload_zeros(&store, 0));
        layout.inactive[0].initial[0] = 0;
        assert!(!layout.can_upload_zeros(&store, 0));
        assert!(layout.can_upload_zeros(&store, 1));
        assert_eq!(layout.initial[0][0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(layout.inactive[0].initial, [0, usize::MAX]);
        layout.initial[0].clear();
        assert!(!layout.can_upload_zeros(&store, 0));
    }
    #[test]
    fn scoped_zero_checks_reject_other_stores_and_preserve_all_guards_and_bits() {
        fn image(s: &Store) -> Vec<u32> {
            match s {
                Store::I16 { q, scale } => q
                    .as_slice()
                    .iter()
                    .map(|&x| x as u16 as u32)
                    .chain(scale.as_slice().iter().map(|x| x.to_bits()))
                    .collect(),
                Store::U16 { q, scale } => q
                    .as_slice()
                    .iter()
                    .map(|&x| x as u32)
                    .chain(scale.as_slice().iter().map(|x| x.to_bits()))
                    .collect(),
                Store::F32(b) => b.as_slice().iter().map(|x| x.to_bits()).collect(),
            }
        }
        let mut cases = 0;
        for signed in [false, true] {
            let mut store = if signed {
                Store::i16(257, 4)
            } else {
                Store::u16(257, 4)
            };
            for step in 0..7 {
                if step == 1 {
                    match &mut store {
                        Store::I16 { q, .. } => q.as_mut_slice()[256] = -1,
                        Store::U16 { q, .. } => q.as_mut_slice()[256] = 1,
                        _ => unreachable!(),
                    }
                } else if step >= 2 {
                    let scale_bits =
                        [0x8000_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_1234, 1][step - 2];
                    match &mut store {
                        Store::I16 { q, scale } => {
                            q.as_mut_slice()[256] = 0;
                            scale.as_mut_slice()[3] = f32::from_bits(scale_bits);
                        }
                        Store::U16 { q, scale } => {
                            q.as_mut_slice()[256] = 0;
                            scale.as_mut_slice()[3] = f32::from_bits(scale_bits);
                        }
                        _ => unreachable!(),
                    }
                }
                let before = image(&store);
                let check = ZeroCheck::new(&store);
                let other = Store::u16(257, 4);
                assert_eq!(check.positive_for(&other), None);
                for compact in [false, true] {
                    let mut arena = layout(compact);
                    for which in 0..2 {
                        assert_eq!(
                            arena.can_upload_prechecked(&store, which, &check),
                            step == 0
                        );
                        assert!(!arena.can_upload_prechecked(&other, which, &check));
                    }
                    arena.initial[0].push(-0.0);
                    assert!(!arena.can_upload_prechecked(&store, 0, &check));
                    assert_eq!(arena.initial[0][0].to_bits(), 0x8000_0000);
                    arena.initial[0].clear();
                    if compact {
                        arena.inactive[0].initial[0] = 0;
                        assert!(!arena.can_upload_prechecked(&store, 0, &check));
                        assert_eq!(arena.inactive[0].initial, [0, usize::MAX]);
                    }
                }
                drop(check);
                assert_eq!(before, image(&store));
                cases += 1;
            }
        }
        let store = Store::f32(257);
        assert_eq!(ZeroCheck::new(&store).positive_for(&store), Some(false));
        assert_eq!(cases + 1, 15);
    }
}
