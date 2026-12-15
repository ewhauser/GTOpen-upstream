//! Shared Metal plumbing for every engine (heads-up, preflop, three-player):
//! the system device, a process-wide compiled-pipeline cache, buffer helpers
//! and command-buffer completion checks.
//!
//! Apple GPUs share memory with the CPU, so buffers are allocated in shared
//! storage unless a kernel's scratch is private to the device; "VRAM" here is
//! the working set Metal recommends for the process.

use std::collections::HashMap;
use std::mem::size_of;
use std::sync::{Arc, Mutex, OnceLock};

use metal::{
    Buffer, CommandBufferRef, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState,
    Device, MTLCommandBufferStatus, MTLLanguageVersion, MTLResourceOptions, MTLSize,
};

/// The system GPU, or an error a caller can show ("no Metal device").
pub(crate) fn device() -> Result<Device, String> {
    Device::system_default().ok_or_else(|| "metal: no Metal device".to_string())
}

/// (free, total) GPU working set in MB: what Metal recommends this process
/// keeps resident, less what it has already allocated. None without a device.
pub(crate) fn working_set_mb() -> Option<(u64, u64)> {
    static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    let dev = DEVICE.get_or_init(Device::system_default).as_ref()?;
    let total = dev.recommended_max_working_set_size();
    let used = dev.current_allocated_size();
    Some((total.saturating_sub(used) / 1_000_000, total / 1_000_000))
}

/// A compiled library and its pipelines, by kernel name.
pub(crate) struct Pipelines {
    _library: metal::Library,
    states: HashMap<&'static str, ComputePipelineState>,
}

impl Pipelines {
    pub(crate) fn get(&self, name: &str) -> Result<&ComputePipelineState, String> {
        self.states
            .get(name)
            .ok_or_else(|| format!("metal pipeline {name} missing"))
    }
}

type PipelineCache = HashMap<(u64, String), Arc<Pipelines>>;
static PIPELINES: OnceLock<Mutex<PipelineCache>> = OnceLock::new();

/// Compile `source` (MSL 3.1, fast math off so results follow IEEE like the
/// CPU and CUDA engines) and build a pipeline per name in `kernels`.
/// Libraries are cached per device and source text for the life of the
/// process: solver contexts are rebuilt often (every report board, every
/// relock) and compiling MSL costs far more than a solve iteration.
pub(crate) fn pipelines(
    device: &Device,
    source: &str,
    kernels: &[&'static str],
) -> Result<Arc<Pipelines>, String> {
    let compile = || -> Result<Arc<Pipelines>, String> {
        let options = CompileOptions::new();
        options.set_language_version(MTLLanguageVersion::V3_1);
        options.set_fast_math_enabled(false);
        let library = device
            .new_library_with_source(source, &options)
            .map_err(|err| format!("metal shader compile: {err}"))?;
        let mut states = HashMap::new();
        for &name in kernels {
            let function = library
                .get_function(name, None)
                .map_err(|err| format!("metal function {name}: {err}"))?;
            let state = device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|err| format!("metal pipeline {name}: {err}"))?;
            states.insert(name, state);
        }
        Ok(Arc::new(Pipelines {
            _library: library,
            states,
        }))
    };
    let key = (
        device.registry_id(),
        format!("MSL3.1;fast_math=false;{};{source}", kernels.join(",")),
    );
    let mut cache = PIPELINES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "metal pipeline cache poisoned".to_string())?;
    if let Some(p) = cache.get(&key) {
        return Ok(p.clone());
    }
    let p = compile()?;
    // live solvers keep their own Arc when an entry is evicted
    if cache.len() >= 16 {
        cache.clear();
    }
    cache.insert(key, p.clone());
    Ok(p)
}

/// Shared-storage buffer holding `data` (at least 16 bytes: Metal refuses
/// empty buffers and some kernels read a word past an empty list).
pub(crate) fn buffer_from<T: Copy>(device: &Device, data: &[T]) -> Buffer {
    let bytes = std::mem::size_of_val(data);
    if bytes == 0 {
        return zeroed(device, 16);
    }
    device.new_buffer_with_data(
        data.as_ptr().cast(),
        bytes as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

/// Zero-filled shared-storage buffer of `bytes` (at least 16).
pub(crate) fn zeroed(device: &Device, bytes: usize) -> Buffer {
    let buf = device.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared);
    // SAFETY: a fresh shared buffer of at least `bytes` bytes.
    unsafe { std::ptr::write_bytes(buf.contents().cast::<u8>(), 0, bytes.max(16)) };
    buf
}

/// Device-only buffer (scratch the CPU never reads; contents undefined).
#[allow(dead_code)] // used by the preflop and multiway engines
pub(crate) fn private(device: &Device, bytes: usize) -> Buffer {
    device.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModePrivate)
}

/// The `len` elements of a shared buffer as a slice.
///
/// # Safety
/// The buffer must be shared storage holding at least `len` values of `T`,
/// and no command buffer may be writing it.
pub(crate) unsafe fn view<T>(buf: &Buffer, len: usize) -> &[T] {
    debug_assert!(buf.length() as usize >= len * size_of::<T>());
    std::slice::from_raw_parts(buf.contents().cast::<T>(), len)
}

/// Mutable view of a shared buffer.
///
/// # Safety
/// As [`view`], and no other view may be alive.
#[allow(clippy::mut_from_ref)]
pub(crate) unsafe fn view_mut<T>(buf: &Buffer, len: usize) -> &mut [T] {
    debug_assert!(buf.length() as usize >= len * size_of::<T>());
    std::slice::from_raw_parts_mut(buf.contents().cast::<T>(), len)
}

/// Copy `data` into the start of a shared buffer.
#[allow(dead_code)] // used by the preflop and multiway engines
pub(crate) fn write<T: Copy>(buf: &Buffer, data: &[T]) {
    assert!(buf.length() as usize >= std::mem::size_of_val(data));
    // SAFETY: bounds checked above; shared storage is CPU-addressable.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buf.contents().cast::<T>(), data.len()) };
}

/// Commit, wait and turn a failed command buffer into an error.
pub(crate) fn finish(cmd: &CommandBufferRef) -> Result<(), String> {
    cmd.commit();
    cmd.wait_until_completed();
    completed(cmd)
}

/// Error for a command buffer that has finished but not successfully.
pub(crate) fn completed(cmd: &CommandBufferRef) -> Result<(), String> {
    match cmd.status() {
        MTLCommandBufferStatus::Completed => Ok(()),
        status => Err(format!("metal command buffer failed: {status:?}")),
    }
}

/// Dispatch `threads` threads in threadgroups of `width`.
#[allow(dead_code)] // used by the preflop and multiway engines
pub(crate) fn dispatch(enc: &ComputeCommandEncoderRef, threads: u64, width: u64) {
    if threads == 0 {
        return;
    }
    enc.dispatch_threads(MTLSize::new(threads, 1, 1), MTLSize::new(width, 1, 1));
}

/// Dispatch `groups` threadgroups of `width` threads each (one group per
/// work item, like a CUDA grid of blocks).
#[allow(dead_code)] // used by the preflop and multiway engines
pub(crate) fn dispatch_groups(enc: &ComputeCommandEncoderRef, groups: u64, width: u64) {
    if groups == 0 {
        return;
    }
    enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(width, 1, 1));
}

/// Bind a small value as kernel argument `index`.
pub(crate) fn bytes<T: Copy>(enc: &ComputeCommandEncoderRef, index: u64, value: &T) {
    enc.set_bytes(index, size_of::<T>() as u64, (value as *const T).cast());
}
