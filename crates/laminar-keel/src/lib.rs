//! In-process native CPU JIT execution backend powered by **Keel** (`keel-ir` / `keel-opt` /
//! `keel-codegen` / `keel-jit`).
//!
//! Takes any `BlockIr`-supported [`KernelProgram`], emits textual Keel SSA IR via
//! [`laminar_core::dsl::emit_keel_ir`] (including the uniform 5-arg `@<sym>_thunk` C grid loop),
//! parses and verifies it with `keel_ir`, optimizes with `keel_opt`, compiles in-memory with
//! `keel_jit::compile::module`, loads into the executable JIT arena via `keel_jit::Jit::load`,
//! and invokes the resolved `@<sym>_thunk` function pointer directly in-process.

mod host;
mod words;
pub use host::{KeelIntegerMap, KeelMap};
pub use words::KeelWordProgram;

use std::{collections::BTreeMap, time::Instant};

use anyhow::{Context, anyhow, bail};
use laminar_core::dsl::{KernelProgram, TargetArch, emit_keel_ir};

/// Uniform 5-argument C grid-loop thunk signature emitted alongside every Keel `BlockKernel`:
/// `void @<sym>_thunk(void** bufs_arr, const uint64_t* scalars_arr, int32_t gx, int32_t gy, int32_t gz)`.
pub type KeelThunk = unsafe extern "C" fn(*const *mut u8, *const u64, i32, i32, i32);

/// Typed scalar argument marshaled into an 8-byte `scalars_arr` slot for [`KeelThunk`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KeelScalar {
    /// Unsigned 32-bit integer (`u32`).
    U32(u32),
    /// Signed 32-bit integer (`i32`).
    I32(i32),
    /// IEEE-754 binary32 (`f32`).
    F32(f32),
    /// Unsigned 64-bit integer (`u64`).
    U64(u64),
    /// Signed 64-bit integer (`i64`).
    I64(i64),
    /// IEEE-754 binary64 (`f64`).
    F64(f64),
}

impl KeelScalar {
    /// Packs the scalar value into its 8-byte little-endian `u64` slot representation expected by
    /// `@<sym>_thunk`.
    #[must_use]
    pub const fn to_u64_slot(self) -> u64 {
        match self {
            Self::U32(v) => v as u64,
            Self::I32(v) => v.cast_unsigned() as u64,
            Self::F32(v) => v.to_bits() as u64,
            Self::U64(v) => v,
            Self::I64(v) => v.cast_unsigned(),
            Self::F64(v) => v.to_bits(),
        }
    }
}

/// Per-kernel Keel JIT compilation timing breakdown.
#[derive(Clone, Debug)]
pub struct KeelCompileStats {
    /// Kernel entry symbol name.
    pub kernel_name: String,
    /// Time spent lowering `BlockIr` -> Keel SSA IR text (ms).
    pub emit_ir_ms: f64,
    /// Time spent in `keel_ir::parse` + `keel_ir::verify_module` (ms).
    pub parse_verify_ms: f64,
    /// Time spent in `keel_opt::optimize` (ms, `0.0` when optimization is disabled).
    pub opt_ms: f64,
    /// Time spent in `keel_jit::compile::module` (instruction selection + regalloc + asm, ms).
    pub codegen_ms: f64,
    /// Time spent in `keel_jit::Jit::load` + symbol resolution (ms).
    pub load_ms: f64,
    /// End-to-end compile + load latency (ms).
    pub total_ms: f64,
    /// Emitted textual Keel IR size in bytes.
    pub ir_bytes: usize,
}

/// A compiled and JIT-loaded kernel ready for direct in-process invocation.
#[derive(Clone, Debug)]
pub struct KeelCompiledKernel {
    /// Kernel entry symbol name.
    pub name: String,
    /// Resolved native thunk symbol name (`_<sym>_thunk` on macOS, `<sym>_thunk` on Linux).
    pub thunk_symbol: String,
    /// Executable entry point for the 5-argument C grid-loop thunk.
    pub thunk: KeelThunk,
    /// Compilation timing and IR size metrics.
    pub stats: KeelCompileStats,
}

/// In-process Keel JIT session hosting compiled `BlockIr` kernels.
pub struct KeelJitRuntime {
    jit: keel_jit::Jit,
    optimize: bool,
    kernels: BTreeMap<String, KeelCompiledKernel>,
}

impl std::fmt::Debug for KeelJitRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeelJitRuntime")
            .field("optimize", &self.optimize)
            .field("loaded_kernels", &self.kernels.len())
            .finish_non_exhaustive()
    }
}

impl KeelJitRuntime {
    /// Creates a new Keel JIT runtime with `keel_opt::optimize` enabled.
    pub fn new() -> anyhow::Result<Self> {
        Self::with_optimize(true)
    }

    /// Creates a new Keel JIT runtime with configurable `keel_opt` optimization.
    pub fn with_optimize(optimize: bool) -> anyhow::Result<Self> {
        Self::with_options(optimize, keel_jit::Options::default())
    }

    fn with_options(optimize: bool, options: keel_jit::Options) -> anyhow::Result<Self> {
        let jit = keel_jit::Jit::new(options)
            .map_err(|e| anyhow!("failed to initialize keel-jit arena: {e}"))?;
        Ok(Self {
            jit,
            optimize,
            kernels: BTreeMap::new(),
        })
    }

    /// Compiles, verifies, optionally optimizes, assembles, and JIT-loads a single
    /// `BlockIr`-supported [`KernelProgram`].
    pub fn compile_and_load(
        &mut self,
        program: &KernelProgram,
    ) -> anyhow::Result<&KeelCompiledKernel> {
        let total_t0 = Instant::now();
        let sym = program.name.as_str();
        let ir_text = emit_keel_ir(program, host_cpu_arch())
            .with_context(|| format!("emit_keel_ir failed for `{sym}`"))?;
        self.compile_ir(sym, &ir_text, total_t0)
    }

    fn compile_ir(
        &mut self,
        sym: &str,
        ir_text: &str,
        total_t0: Instant,
    ) -> anyhow::Result<&KeelCompiledKernel> {
        let emit_ir_ms = total_t0.elapsed().as_secs_f64() * 1e3;
        let ir_bytes = ir_text.len();

        let t1 = Instant::now();
        let mut module = keel_ir::parse(ir_text)
            .map_err(|e| anyhow!("keel_ir::parse failed for `{sym}`: {e}"))?;
        keel_ir::verify_module(&module)
            .map_err(|e| anyhow!("keel_ir::verify_module failed for `{sym}`: {e:?}"))?;
        let parse_verify_ms = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = Instant::now();
        if self.optimize {
            keel_opt::optimize(&mut module)
                .map_err(|e| anyhow!("keel_opt::optimize failed for `{sym}`: {e}"))?;
        }
        let opt_ms = t2.elapsed().as_secs_f64() * 1e3;

        let t3 = Instant::now();
        let object =
            keel_jit::compile::module(&module, &keel_jit::compile::CompileOptions::default())
                .map_err(|e| anyhow!("keel_jit::compile::module failed for `{sym}`: {e}"))?;
        let codegen_ms = t3.elapsed().as_secs_f64() * 1e3;

        let t4 = Instant::now();
        self.jit
            .load(vec![keel_jit::Unit::Object {
                name: format!("{sym}.o"),
                object,
            }])
            .map_err(|e| anyhow!("keel_jit::Jit::load failed for `{sym}`: {e}"))?;

        let thunk_symbol = native_symbol_name(&format!("{sym}_thunk"));
        let addr = self
            .jit
            .lookup(&thunk_symbol)
            .ok_or_else(|| anyhow!("keel-jit failed to resolve symbol `{thunk_symbol}`"))?;
        let load_ms = t4.elapsed().as_secs_f64() * 1e3;
        let total_ms = total_t0.elapsed().as_secs_f64() * 1e3;

        // SAFETY: `addr` was returned by `keel_jit::Jit::lookup` for the `cc(c)` 5-arg grid thunk
        // `@<sym>_thunk(ptr, ptr, i32, i32, i32)` emitted by `emit_block_keel.rs`, whose executable
        // image remains alive for the lifetime of `self.jit`.
        let thunk: KeelThunk = unsafe { std::mem::transmute::<usize, KeelThunk>(addr as usize) };

        let compiled = KeelCompiledKernel {
            name: sym.to_owned(),
            thunk_symbol,
            thunk,
            stats: KeelCompileStats {
                kernel_name: sym.to_owned(),
                emit_ir_ms,
                parse_verify_ms,
                opt_ms,
                codegen_ms,
                load_ms,
                total_ms,
                ir_bytes,
            },
        };
        self.kernels.insert(sym.to_owned(), compiled);
        Ok(&self.kernels[sym])
    }

    /// Compiles and loads every program in `programs`, returning per-kernel compile metrics.
    pub fn compile_bundle(
        &mut self,
        programs: &[KernelProgram],
    ) -> anyhow::Result<Vec<KeelCompileStats>> {
        let mut out = Vec::with_capacity(programs.len());
        for prog in programs {
            let k = self.compile_and_load(prog)?;
            out.push(k.stats.clone());
        }
        Ok(out)
    }

    /// Returns a previously loaded kernel by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&KeelCompiledKernel> {
        self.kernels.get(name)
    }

    /// Dispatches a compiled kernel synchronously across `grid = [gx, gy, gz]`.
    pub fn launch(
        &self,
        name: &str,
        bufs: &mut [&mut [u8]],
        scalars: &[KeelScalar],
        grid: [u32; 3],
    ) -> anyhow::Result<()> {
        let buf_ptrs: Vec<_> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        // SAFETY: This low-level interface requires buffers and scalars in ABI
        // order. The slices stay live and exclusive through the synchronous call.
        unsafe { self.launch_raw(name, &buf_ptrs, scalars, grid) }
    }

    /// All pointers must remain valid for the accesses in the loaded kernel.
    /// Callers must validate both buffer sizes and scalar ABI order.
    unsafe fn launch_raw(
        &self,
        name: &str,
        buf_ptrs: &[*mut u8],
        scalars: &[KeelScalar],
        grid: [u32; 3],
    ) -> anyhow::Result<()> {
        let Some(kernel) = self.kernels.get(name) else {
            bail!("KeelJitRuntime has no loaded kernel named `{name}`");
        };
        // SAFETY: The caller validates buffer access. This runtime owns the loaded image.
        unsafe { kernel.launch_raw(buf_ptrs, scalars, grid) }
    }
}

impl KeelCompiledKernel {
    /// The JIT owning this image must stay live and the caller must
    /// validate the buffer spans and scalar ABI before entering the thunk.
    unsafe fn launch_raw(
        &self,
        buf_ptrs: &[*mut u8],
        scalars: &[KeelScalar],
        grid: [u32; 3],
    ) -> anyhow::Result<()> {
        let scalar_slots: Vec<u64> = scalars.iter().map(|s| s.to_u64_slot()).collect();
        let bufs_ptr = if buf_ptrs.is_empty() {
            std::ptr::null()
        } else {
            buf_ptrs.as_ptr()
        };
        let scalars_ptr = if scalar_slots.is_empty() {
            std::ptr::null()
        } else {
            scalar_slots.as_ptr()
        };
        let gx = i32::try_from(grid[0]).context("grid.x overflows i32")?;
        let gy = i32::try_from(grid[1]).context("grid.y overflows i32")?;
        let gz = i32::try_from(grid[2]).context("grid.z overflows i32")?;
        // SAFETY: The caller provides buffers and scalars matching the ABI.
        // The caller keeps the executable image live throughout the call.
        unsafe {
            (self.thunk)(bufs_ptr, scalars_ptr, gx, gy, gz);
        }
        Ok(())
    }
}

const fn host_cpu_arch() -> TargetArch {
    #[cfg(target_arch = "aarch64")]
    {
        TargetArch::CpuNeon
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        TargetArch::CpuAvx512
    }
}

fn native_symbol_name(sym: &str) -> String {
    #[cfg(target_os = "macos")]
    {
        format!("_{sym}")
    }
    #[cfg(not(target_os = "macos"))]
    {
        sym.to_owned()
    }
}
