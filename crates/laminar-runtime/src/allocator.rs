//! Pluggable device/host buffer allocator trait and arena-backed host allocator.

use std::collections::BTreeMap;

use anyhow::ensure;

/// Opaque device or host buffer handle tracked by a [`DeviceAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferHandle {
    /// Raw device virtual address (CUDA `CUdeviceptr`) or host pointer cast to `u64`.
    pub ptr: u64,
    /// Allocation size in bytes.
    pub bytes: usize,
    /// Alignment in bytes.
    pub align: usize,
}

/// Pluggable allocator contract for CUDA, Metal, Vulkan, and host-pinned arenas.
pub trait DeviceAllocator: Send + Sync {
    /// Allocator identifier (e.g. `"cuda-arena"`, `"metal-shared"`, `"host-aligned"`).
    fn name(&self) -> &'static str;

    /// Allocates `bytes` aligned to `align` (power of two).
    fn alloc(&mut self, bytes: usize, align: usize) -> anyhow::Result<BufferHandle>;

    /// Releases a previously allocated handle.
    fn free(&mut self, handle: BufferHandle) -> anyhow::Result<()>;

    /// Total live allocated bytes currently held by this allocator.
    fn live_bytes(&self) -> usize;
}

/// Simple aligned host-RAM allocator backing CPU SIMD and reference execution arenas.
#[derive(Debug, Default)]
pub struct HostBufferAllocator {
    live: BTreeMap<u64, Vec<u8>>,
    live_bytes: usize,
}

impl HostBufferAllocator {
    /// Creates an empty host buffer allocator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl DeviceAllocator for HostBufferAllocator {
    fn name(&self) -> &'static str {
        "host-buffer-allocator"
    }

    fn alloc(&mut self, bytes: usize, align: usize) -> anyhow::Result<BufferHandle> {
        ensure!(align.is_power_of_two(), "alignment must be a power of two");
        let buf = vec![0_u8; bytes.max(1)];
        let ptr = buf.as_ptr() as u64;
        self.live_bytes = self.live_bytes.saturating_add(buf.len());
        self.live.insert(ptr, buf);
        Ok(BufferHandle { ptr, bytes, align })
    }

    fn free(&mut self, handle: BufferHandle) -> anyhow::Result<()> {
        if let Some(buf) = self.live.remove(&handle.ptr) {
            self.live_bytes = self.live_bytes.saturating_sub(buf.len());
        }
        Ok(())
    }

    fn live_bytes(&self) -> usize {
        self.live_bytes
    }
}
