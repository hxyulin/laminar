//! Pluggable collective communication backend (`CommBackend`), deterministic multi-rank
//! [`InProcessRingComm`], and dynamic `libnccl.so.2` [`NcclComm`] loader.

use std::{
    ffi::c_void,
    sync::{Arc, Barrier, Mutex},
};

use anyhow::{Context as _, bail, ensure};

use crate::dynlib::DynLib;

/// Collective reduction operation for [`CommBackend::all_reduce`] and [`CommBackend::reduce_scatter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommOp {
    /// Elementwise sum across ranks.
    Sum,
    /// Elementwise mean (`Sum / world_size`).
    Avg,
    /// Elementwise maximum across ranks.
    Max,
}

/// Pluggable collective communication contract for DDP, ZeRO-2, FSDP, TP, and EP.
pub trait CommBackend: Send + Sync {
    /// Human-readable backend identifier (`"in-process-ring"`, `"nccl"`).
    fn name(&self) -> &'static str;

    /// Total participating ranks.
    fn world_size(&self) -> usize;

    /// Local rank (`0 .. world_size`).
    fn rank(&self) -> usize;

    /// Host `f32` all-reduce across all ranks.
    fn all_reduce_f32(&self, data: &mut [f32], op: CommOp) -> anyhow::Result<()>;

    /// Host `f32` all-gather concatenating equal-sized local shards across all ranks.
    fn all_gather_f32(&self, local_shard: &[f32]) -> anyhow::Result<Vec<f32>>;

    /// Host `f32` reduce-scatter summing full buffers and returning this rank's contiguous slice.
    fn reduce_scatter_f32(&self, full: &[f32], op: CommOp) -> anyhow::Result<Vec<f32>>;
}

struct SharedRingState {
    world_size: usize,
    barrier: Barrier,
    slots: Mutex<Vec<Vec<f32>>>,
}

/// Deterministic multi-threaded in-process collective communicator for testing & CPU DDP/FSDP/TP.
#[derive(Clone)]
pub struct InProcessRingComm {
    rank: usize,
    state: Arc<SharedRingState>,
}

impl InProcessRingComm {
    /// Creates a matched group of `world_size` handles sharing an in-process synchronization ring.
    #[must_use]
    pub fn new_group(world_size: usize) -> Vec<Self> {
        let ws = world_size.max(1);
        let state = Arc::new(SharedRingState {
            world_size: ws,
            barrier: Barrier::new(ws),
            slots: Mutex::new(vec![Vec::new(); ws]),
        });
        (0..ws)
            .map(|rank| Self {
                rank,
                state: Arc::clone(&state),
            })
            .collect()
    }
}

impl CommBackend for InProcessRingComm {
    fn name(&self) -> &'static str {
        "in-process-ring"
    }

    fn world_size(&self) -> usize {
        self.state.world_size
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn all_reduce_f32(&self, data: &mut [f32], op: CommOp) -> anyhow::Result<()> {
        if self.state.world_size <= 1 {
            return Ok(());
        }
        {
            let mut slots = self.state.slots.lock().expect("ring lock poisoned");
            slots[self.rank] = data.to_vec();
        }
        self.state.barrier.wait();
        {
            let slots = self.state.slots.lock().expect("ring lock poisoned");
            for (i, dst) in data.iter_mut().enumerate() {
                let mut acc = match op {
                    CommOp::Sum | CommOp::Avg => 0.0_f32,
                    CommOp::Max => f32::NEG_INFINITY,
                };
                for r in 0..self.state.world_size {
                    let v = slots[r][i];
                    match op {
                        CommOp::Sum | CommOp::Avg => acc += v,
                        CommOp::Max => acc = acc.max(v),
                    }
                }
                *dst = if op == CommOp::Avg {
                    acc / (self.state.world_size as f32)
                } else {
                    acc
                };
            }
        }
        self.state.barrier.wait();
        Ok(())
    }

    fn all_gather_f32(&self, local_shard: &[f32]) -> anyhow::Result<Vec<f32>> {
        if self.state.world_size <= 1 {
            return Ok(local_shard.to_vec());
        }
        {
            let mut slots = self.state.slots.lock().expect("ring lock poisoned");
            slots[self.rank] = local_shard.to_vec();
        }
        self.state.barrier.wait();
        let out = {
            let slots = self.state.slots.lock().expect("ring lock poisoned");
            let mut buf = Vec::with_capacity(local_shard.len() * self.state.world_size);
            for r in 0..self.state.world_size {
                buf.extend_from_slice(&slots[r]);
            }
            buf
        };
        self.state.barrier.wait();
        Ok(out)
    }

    fn reduce_scatter_f32(&self, full: &[f32], op: CommOp) -> anyhow::Result<Vec<f32>> {
        ensure!(
            full.len().is_multiple_of(self.state.world_size),
            "reduce_scatter length {} not divisible by world_size {}",
            full.len(),
            self.state.world_size
        );
        let mut reduced = full.to_vec();
        self.all_reduce_f32(&mut reduced, op)?;
        let chunk = full.len() / self.state.world_size;
        Ok(reduced[self.rank * chunk..(self.rank + 1) * chunk].to_vec())
    }
}

/// Dynamic `libnccl.so.2` loader for zero-copy multi-GPU collectives on NVIDIA CUDA hosts.
pub struct NcclLoader {
    _lib: DynLib,
    get_version: unsafe extern "C" fn(*mut i32) -> i32,
    all_reduce: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        i32,
        i32,
        *mut c_void,
        *mut c_void,
    ) -> i32,
}

// SAFETY: Resolved NCCL C function pointers are process-global immutable addresses.
unsafe impl Send for NcclLoader {}
// SAFETY: Resolved NCCL C function pointers are process-global immutable addresses.
unsafe impl Sync for NcclLoader {}

impl NcclLoader {
    /// Attempts to load `libnccl.so.2` (or an explicit path via `LAMINAR_NCCL_LIB`).
    pub fn try_load() -> anyhow::Result<Self> {
        let candidates: Vec<String> = if let Ok(p) = std::env::var("LAMINAR_NCCL_LIB") {
            vec![p]
        } else {
            vec!["libnccl.so.2".to_owned(), "libnccl.so".to_owned()]
        };
        let mut last_err = None;
        for name in &candidates {
            match DynLib::open(name) {
                Ok(lib) => {
                    let gv = lib
                        .symbol("ncclGetVersion")
                        .context("missing ncclGetVersion")?;
                    let ar = lib
                        .symbol("ncclAllReduce")
                        .context("missing ncclAllReduce")?;
                    #[expect(
                        clippy::missing_transmute_annotations,
                        reason = "Target function pointer types are explicit on NcclLoader struct fields"
                    )]
                    // SAFETY: Symbols match the canonical NCCL C ABI.
                    return Ok(Self {
                        get_version: unsafe { std::mem::transmute(gv) },
                        all_reduce: unsafe { std::mem::transmute(ar) },
                        _lib: lib,
                    });
                }
                Err(e) => last_err = Some(e),
            }
        }
        bail!(
            "failed to load libnccl: {}",
            last_err.map_or_else(|| "not found".to_owned(), |e| e.to_string())
        )
    }

    /// Queries the loaded NCCL version integer (e.g. `23007` for `2.30.7`).
    pub fn version(&self) -> anyhow::Result<i32> {
        let mut ver = 0i32;
        // SAFETY: `ver` is a valid mutable stack integer.
        let rc = unsafe { (self.get_version)(&raw mut ver) };
        ensure!(rc == 0, "ncclGetVersion returned error code {rc}");
        Ok(ver)
    }

    /// Invokes `ncclAllReduce` on raw device pointers over a caller-managed NCCL communicator & CUDA stream.
    ///
    /// # Safety
    /// `sendbuf`, `recvbuf`, `comm`, and `stream` must be valid device/NCCL handles.
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirrors the canonical ncclAllReduce C ABI signature"
    )]
    pub unsafe fn all_reduce_raw(
        &self,
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: usize,
        datatype: i32,
        op: i32,
        comm: *mut c_void,
        stream: *mut c_void,
    ) -> anyhow::Result<()> {
        // SAFETY: Caller guarantees valid device buffers, communicator, and CUDA stream.
        let rc = unsafe { (self.all_reduce)(sendbuf, recvbuf, count, datatype, op, comm, stream) };
        ensure!(rc == 0, "ncclAllReduce failed with status {rc}");
        Ok(())
    }
}
