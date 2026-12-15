#![allow(dead_code)] // the preflop and multiway engines use the rest
//! Launch plumbing shared by the Metal engines: pipelines at a CUDA block
//! width, kernel arguments in CUDA order (argument `i` is buffer index `i`,
//! scalars by `set_bytes`), a recorder that encodes a run of dispatches into
//! one command buffer (the stand-in for a CUDA stream / graph), and device
//! buffers that remember the size CUDA would have allocated.

use metal::{
    Buffer, CommandBuffer, CommandQueue, ComputeCommandEncoder, ComputeCommandEncoderRef,
    ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};

use super::device as dev;

/// A pipeline and the threadgroup width it runs at: the CUDA block size, or
/// the largest power of two the compiled kernel allows (reductions need a
/// power of two; kernels that read `threads_per_threadgroup` adapt).
pub(crate) struct Kernel {
    pub pso: ComputePipelineState,
    pub width: u64,
}

impl Kernel {
    pub fn new(p: &dev::Pipelines, name: &str, block: u64) -> Result<Self, String> {
        let pso = p.get(name)?.to_owned();
        let max = pso.max_total_threads_per_threadgroup().min(block);
        if max < 32 {
            return Err(format!(
                "metal: kernel {name} allows only {max} threads per threadgroup"
            ));
        }
        let width = 1u64 << (63 - max.leading_zeros());
        Ok(Kernel { pso, width })
    }
}

/// Kernel arguments in CUDA order: argument `i` is buffer index `i`.
pub(crate) struct Args<'e> {
    enc: &'e ComputeCommandEncoderRef,
    i: u64,
}

impl Args<'_> {
    pub fn b(&mut self, buf: &Buffer) -> &mut Self {
        self.enc.set_buffer(self.i, Some(buf), 0);
        self.i += 1;
        self
    }
    /// `buf` from element `off` (4-byte elements).
    pub fn b_at(&mut self, buf: &Buffer, off: usize) -> &mut Self {
        self.b_bytes(buf, (off * 4) as u64)
    }
    /// `buf` from byte `off`.
    pub fn b_bytes(&mut self, buf: &Buffer, off: u64) -> &mut Self {
        self.enc.set_buffer(self.i, Some(buf), off);
        self.i += 1;
        self
    }
    pub fn v<T: Copy>(&mut self, value: T) -> &mut Self {
        dev::bytes(self.enc, self.i, &value);
        self.i += 1;
        self
    }
    /// A small array by value (`constant T*` in the kernel).
    pub fn arr<T: Copy>(&mut self, values: &[T]) -> &mut Self {
        self.enc.set_bytes(
            self.i,
            std::mem::size_of_val(values).max(4) as u64,
            values.as_ptr().cast(),
        );
        self.i += 1;
        self
    }

    /// The encoder of the dispatch, for kernels that take their arguments
    /// another way (a struct of GPU addresses, whose buffers the encoder
    /// must be told about).
    pub fn encoder(&self) -> &ComputeCommandEncoderRef {
        self.enc
    }
}

/// Per-kernel wall time while profiling: `ms[slot]`, `launches[slot]`.
pub(crate) struct Timing<'a> {
    pub ms: &'a mut [f64],
    pub launches: &'a mut [u32],
}

/// Records dispatches into one command buffer. While timing, every dispatch
/// is its own command buffer, committed and waited for, and its wall time
/// is charged to its slot (like CUDA's profiled iterations).
pub(crate) struct Rec<'a> {
    queue: CommandQueue,
    cmd: CommandBuffer,
    enc: ComputeCommandEncoder,
    timing: Option<Timing<'a>>,
    /// [pos, neg, strat] discounts of the iteration being recorded.
    pub disc: [f32; 3],
}

impl<'a> Rec<'a> {
    pub fn new(queue: &CommandQueue, timing: Option<Timing<'a>>, disc: [f32; 3]) -> Self {
        let cmd = queue.new_command_buffer().to_owned();
        let enc = cmd.new_compute_command_encoder().to_owned();
        Rec {
            queue: queue.clone(),
            cmd,
            enc,
            timing,
            disc,
        }
    }

    /// Dispatch `groups` threadgroups of `k.width` threads, with `tg_bytes`
    /// of dynamic threadgroup memory (index 0), after `set` binds the
    /// arguments. `slot`: the timing slot, None for untimed kernels.
    pub fn launch(
        &mut self,
        k: &Kernel,
        slot: Option<usize>,
        groups: u64,
        tg_bytes: u64,
        set: impl FnOnce(&mut Args),
    ) -> Result<(), String> {
        self.launch_grid(k, slot, (groups, 1, 1), k.width, tg_bytes, set)
    }

    /// `launch` with a CUDA grid (x, y, z blocks) and an explicit block
    /// width (at most `k.width`).
    pub fn launch_grid(
        &mut self,
        k: &Kernel,
        slot: Option<usize>,
        grid: (u64, u64, u64),
        width: u64,
        tg_bytes: u64,
        set: impl FnOnce(&mut Args),
    ) -> Result<(), String> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        debug_assert!(width <= k.pso.max_total_threads_per_threadgroup());
        let t0 = self.timing.is_some().then(std::time::Instant::now);
        self.enc.set_compute_pipeline_state(&k.pso);
        set(&mut Args {
            enc: &self.enc,
            i: 0,
        });
        if tg_bytes > 0 {
            self.enc
                .set_threadgroup_memory_length(0, tg_bytes.next_multiple_of(16));
        }
        self.enc.dispatch_thread_groups(
            MTLSize::new(grid.0, grid.1, grid.2),
            MTLSize::new(width, 1, 1),
        );
        if let Some(t0) = t0 {
            self.enc.end_encoding();
            dev::finish(&self.cmd)?;
            if let (Some(slot), Some(t)) = (slot, self.timing.as_mut()) {
                t.ms[slot] += t0.elapsed().as_secs_f64() * 1e3;
                t.launches[slot] += 1;
            }
            self.cmd = self.queue.new_command_buffer().to_owned();
            self.enc = self.cmd.new_compute_command_encoder().to_owned();
        }
        Ok(())
    }

    /// End encoding and commit; the caller waits (or not).
    pub fn commit(self) -> CommandBuffer {
        self.enc.end_encoding();
        self.cmd.commit();
        self.cmd
    }

    /// Commit and wait; surfaces a failed command buffer.
    pub fn finish(self) -> Result<(), String> {
        let cmd = self.commit();
        cmd.wait_until_completed();
        dev::completed(&cmd)
    }
}

/// A device buffer and its logical size: what CUDA would allocate (Metal
/// never allocates fewer than 16 bytes), so byte accounting and the
/// estimates match the CUDA engine's to the byte.
pub(crate) struct DBuf {
    pub buf: Buffer,
    pub bytes: u64,
}

impl std::ops::Deref for DBuf {
    type Target = Buffer;
    fn deref(&self) -> &Buffer {
        &self.buf
    }
}

impl DBuf {
    /// Elements of `T` (the CUDA slice's `len()`).
    pub fn len_of<T>(&self) -> usize {
        self.bytes as usize / std::mem::size_of::<T>()
    }

    /// The contents as a slice. Safety: no GPU work may write it meanwhile.
    pub unsafe fn host<T: Copy>(&self) -> &[T] {
        unsafe { dev::view::<T>(&self.buf, self.len_of::<T>()) }
    }

    /// The contents as a mutable slice. Safety: no GPU work may use it
    /// meanwhile.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn host_mut<T: Copy>(&self) -> &mut [T] {
        unsafe { dev::view_mut::<T>(&self.buf, self.len_of::<T>()) }
    }
}

/// A buffer holding `data` (CUDA `clone_htod`).
pub(crate) fn dbuf<T: Copy>(device: &Device, data: &[T]) -> DBuf {
    DBuf {
        buf: dev::buffer_from(device, data),
        bytes: std::mem::size_of_val(data) as u64,
    }
}

/// A zeroed buffer of `bytes` (CUDA `alloc_zeros`).
pub(crate) fn dzero(device: &Device, bytes: usize) -> DBuf {
    DBuf {
        buf: dev::zeroed(device, bytes),
        bytes: bytes as u64,
    }
}

/// Shared storage for `len` floats, contents undefined (CUDA `alloc`).
pub(crate) fn dfloats(device: &Device, len: usize) -> DBuf {
    DBuf {
        buf: device.new_buffer(
            (len * 4).max(16) as u64,
            MTLResourceOptions::StorageModeShared,
        ),
        bytes: len as u64 * 4,
    }
}
