//! AMD ROCm / HIP live contract verification executor, RAII [`RocmGuardBuffer`], and
//! `HipEvent` per-kernel timing helper.
//!
//! Compiles on BOTH macOS (without HIP headers/libraries present — `crate::rocm` dynamically
//! loads `libamdhip64.so` / `libhiprtc.so` at runtime via `libloading`) and Linux.

use std::{collections::BTreeMap, ffi::c_void, path::Path};

use anyhow::ensure;
use laminar_core::dsl::{KernelBody, KernelProgram, TargetArch, emit_rocm};

use crate::rocm::{HipDevicePtr, RocmRuntime};

use super::{
    DispatchStep, GuardCanaryPattern, GuardedBufArg, GuardedRunResult, KernelTimingConfig,
    ScalarArg, fill_qnan_canary, summarize_timing_samples, verify_qnan_canary_intact,
};

/// RAII AMD ROCm device buffer with a trailing quiet-NaN guard canary tail immediately past
/// the logical buffer end (`logical_len + guard_bytes`).
///
/// Mirrors CUDA/Metal guard-canary verification: any out-of-bounds read injects `0.0 * NaN = NaN`
/// into kernel outputs, and any out-of-bounds write corrupts the canary tail checked by
/// [`Self::download_and_check_canary`]. Device VRAM is freed automatically on [`Drop`].
pub struct RocmGuardBuffer<'a> {
    rt: &'a RocmRuntime,
    ptr: HipDevicePtr,
    logical_len: usize,
    guard_bytes: usize,
    canary: GuardCanaryPattern,
}

impl<'a> RocmGuardBuffer<'a> {
    /// Allocates `logical_len + guard_bytes` bytes of ROCm device VRAM.
    pub fn alloc(
        rt: &'a RocmRuntime,
        logical_len: usize,
        guard_bytes: usize,
        canary: GuardCanaryPattern,
    ) -> anyhow::Result<Self> {
        let total = logical_len
            .checked_add(guard_bytes)
            .ok_or_else(|| anyhow::anyhow!("RocmGuardBuffer size overflow"))?;
        let ptr = rt.alloc(total)?;
        Ok(Self {
            rt,
            ptr,
            logical_len,
            guard_bytes,
            canary,
        })
    }

    /// Packs `initial_bytes` followed by `self.guard_bytes` of quiet-NaN canary bytes and
    /// uploads the entire buffer to device VRAM.
    pub fn upload_with_canary(&self, initial_bytes: &[u8]) -> anyhow::Result<()> {
        ensure!(
            initial_bytes.len() == self.logical_len,
            "RocmGuardBuffer::upload_with_canary length mismatch: expected {}, got {}",
            self.logical_len,
            initial_bytes.len()
        );
        let total = self.logical_len + self.guard_bytes;
        let mut staged = vec![0u8; total];
        staged[..self.logical_len].copy_from_slice(initial_bytes);
        fill_qnan_canary(&mut staged[self.logical_len..], self.canary);
        self.rt.copy_htod(self.ptr, &staged)
    }

    /// Downloads the full guarded buffer from device VRAM, verifies the trailing quiet-NaN
    /// guard canary bytes are 100% intact, and returns `(logical_bytes, canary_intact)`.
    pub fn download_and_check_canary(&self) -> anyhow::Result<(Vec<u8>, bool)> {
        let total = self.logical_len + self.guard_bytes;
        let mut back = vec![0u8; total];
        self.rt.copy_dtoh(&mut back, self.ptr)?;
        let intact = verify_qnan_canary_intact(&back[self.logical_len..], self.canary);
        back.truncate(self.logical_len);
        Ok((back, intact))
    }

    /// Raw HIP device pointer (`hipDeviceptr_t`) pointing to the start of the logical buffer.
    #[must_use]
    pub const fn device_ptr(&self) -> HipDevicePtr {
        self.ptr
    }

    /// Logical payload size in bytes (excluding the trailing guard canary).
    #[must_use]
    pub const fn logical_len(&self) -> usize {
        self.logical_len
    }

    /// Guard canary tail length in bytes.
    #[must_use]
    pub const fn guard_bytes(&self) -> usize {
        self.guard_bytes
    }
}

impl Drop for RocmGuardBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `self.rt.alloc` and is owned uniquely by `self`.
        let _ = unsafe { self.rt.free(self.ptr) };
    }
}

/// Partitions canonical programs into ROCm-supported programs and skipped kernels (with human
/// diagnostics) so CUDA-only `Custom` ops or unimplemented ROCm placeholders skip gracefully.
pub(super) fn partition_rocm_programs(
    programs: &[KernelProgram],
    arch: TargetArch,
) -> (Vec<KernelProgram>, BTreeMap<String, String>) {
    let mut supported = Vec::with_capacity(programs.len());
    let mut skipped = BTreeMap::new();
    for prog in programs {
        if matches!(prog.body, KernelBody::Custom(_)) {
            skipped.insert(
                prog.name.clone(),
                "skipped: CUDA-only Custom op not supported on ROCm".to_owned(),
            );
            continue;
        }
        let adapted = prog.adapted_for(arch);
        let emit_outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| emit_rocm(&adapted, arch)));
        match emit_outcome {
            Ok(Ok(emitted))
                if emitted.source.contains("// Placeholder ROCm kernel")
                    || emitted.source.contains("(void)exp_id; (void)x_row;")
                    || emitted.source.contains("(void)tok; (void)row;") =>
            {
                skipped.insert(
                    prog.name.clone(),
                    "skipped: ROCm placeholder kernel not yet implemented".to_owned(),
                );
            }
            Ok(Ok(_)) => supported.push(prog.clone()),
            Ok(Err(err)) => {
                skipped.insert(
                    prog.name.clone(),
                    format!("skipped: ROCm lowering unsupported ({err})"),
                );
            }
            Err(_) => {
                skipped.insert(
                    prog.name.clone(),
                    "skipped: ROCm lowering unsupported for this kernel variant".to_owned(),
                );
            }
        }
    }
    (supported, skipped)
}

/// Executes `steps` twice back-to-back over RAII [`RocmGuardBuffer`]s for byte-exact
/// determinism + zero canary corruption, and optionally runs `HipEvent` warmup + timing.
#[expect(
    clippy::too_many_lines,
    reason = "Executes guarded back-to-back ROCm kernel launches with canary verification plus optional HipEvent timing."
)]
pub(super) fn run_rocm_guarded_twice(
    rt: &mut RocmRuntime,
    hsaco_path: &Path,
    bufs: &[GuardedBufArg],
    steps: &[DispatchStep<'_>],
    guard_bytes: usize,
    timing: Option<KernelTimingConfig>,
) -> anyhow::Result<GuardedRunResult> {
    let mut funcs = Vec::with_capacity(steps.len());
    for st in steps {
        funcs.push(rt.load_hsaco_symbol(hsaco_path, st.symbol)?);
    }

    let mut guard_bufs: Vec<RocmGuardBuffer<'_>> = Vec::with_capacity(bufs.len());
    for b in bufs {
        guard_bufs.push(RocmGuardBuffer::alloc(
            rt,
            b.initial_bytes.len(),
            guard_bytes,
            b.canary,
        )?);
    }

    let launch_steps = || -> anyhow::Result<()> {
        for (st, &func) in steps.iter().zip(&funcs) {
            let mut ptr_vals: Vec<HipDevicePtr> = st
                .buf_indices
                .iter()
                .map(|&i| guard_bufs[i].device_ptr())
                .collect();
            let mut scalar_u32s: Vec<u32> = st
                .scalars
                .iter()
                .map(|&s| match s {
                    ScalarArg::U32(v) => v,
                    ScalarArg::F32(v) => v.to_bits(),
                })
                .collect();
            let mut kparams: Vec<*mut c_void> =
                Vec::with_capacity(ptr_vals.len() + scalar_u32s.len());
            for p in &mut ptr_vals {
                kparams.push((&raw mut *p).cast::<c_void>());
            }
            for s in &mut scalar_u32s {
                kparams.push((&raw mut *s).cast::<c_void>());
            }
            // SAFETY: `func` was loaded from the canonical ROCm `.hsaco` bundle with matching ABI
            // and all `guard_bufs` remain live for the duration of the launch.
            unsafe {
                rt.launch_raw(func, st.grid, st.block, 0, &mut kparams)?;
            }
        }
        Ok(())
    };

    let run_once = || -> anyhow::Result<(Vec<Vec<u8>>, bool)> {
        for (spec, gb) in bufs.iter().zip(&guard_bufs) {
            gb.upload_with_canary(&spec.initial_bytes)?;
        }
        launch_steps()?;
        rt.sync()?;

        let mut corrupted = false;
        let mut outputs = Vec::with_capacity(bufs.len());
        for (spec, gb) in bufs.iter().zip(&guard_bufs) {
            let (logical, intact) = gb.download_and_check_canary()?;
            if !intact {
                corrupted = true;
            }
            if spec.is_output {
                outputs.push(logical);
            } else {
                outputs.push(Vec::new());
            }
        }
        Ok((outputs, corrupted))
    };

    let (run1, c1) = run_once()?;
    let (run2, c2) = run_once()?;

    let timing_sample = if let Some(tcfg) = timing {
        for (spec, gb) in bufs.iter().zip(&guard_bufs) {
            gb.upload_with_canary(&spec.initial_bytes)?;
        }
        for _ in 0..tcfg.warmup {
            launch_steps()?;
        }
        rt.sync()?;

        let iters = tcfg.iters.max(1);
        let mut samples = Vec::with_capacity(iters);
        let ev_start = rt.scoped_event()?;
        let ev_end = rt.scoped_event()?;
        for _ in 0..iters {
            ev_start.record()?;
            launch_steps()?;
            ev_end.record()?;
            ev_end.synchronize()?;
            let elapsed_ms = ev_end.elapsed_ms_since(&ev_start)?;
            samples.push(f64::from(elapsed_ms) * 1000.0);
        }
        let bytes_moved: usize = bufs.iter().map(|b| b.initial_bytes.len()).sum();
        let primary_sym = steps.first().map_or("", |s| s.symbol);
        Some(summarize_timing_samples(
            &mut samples,
            primary_sym,
            bytes_moved,
        ))
    } else {
        None
    };

    Ok(GuardedRunResult {
        run1,
        run2,
        guard_corrupted: c1 || c2,
        timing: timing_sample,
    })
}
