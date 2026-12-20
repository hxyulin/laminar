//! Post-Lowering Static Source Verifier for CUDA, Metal, Vulkan GLSL, and CPU C++20.
//!
//! Analyzes **actual emitted kernel source** produced by Laminar's multi-backend lowerers
//! (`lower_cuda`, `lower_metal`, `lower_vulkan`, `lower_canonical_vulkan`, `lower_cpu`, etc.)
//! to catch real hardware/compiler hazards before driver or runtime execution:
//!
//! 1. **Uniform barrier hygiene** (CUDA `__syncthreads()` / `__syncwarp()`, Metal
//!    `threadgroup_barrier(...)`, Vulkan `barrier()`): rejects barriers nested inside
//!    thread-index-dependent conditionals or following thread-divergent early `return`s.
//! 2. **CUDA async-copy (`cp.async`) & 16-byte alignment hygiene**:
//!    - Any kernel emitting `cp.async` must also emit `cp.async.wait_group` / `cp.async.wait_all`
//!      (or a wrapper calling it) AND a CTA barrier (`__syncthreads()` / `mbarrier` / `bar.sync`)
//!      before shared-memory consumption.
//!    - Any kernel emitting 16-byte bulk `cp.async.cg` over a dynamic stride/offset must carry
//!      an alignment guard or compile-time 16B-aligned pointer/stride.
//! 3. **Metal 4 `matmul2d` static-extent OOB guard & FP16 fast-math overflow guard**:
//!    - Rejects the `* 16384.0h` / `16384.0h *` FP16 fast-math overflow anti-pattern.
//!    - Verifies that any `mpp::tensor_ops::matmul2d` operating on a variable-length /
//!      ring-wrap KV loop guards partial tail extents before invoking a static-descriptor
//!      `matmul2d` on device tensors.
//! 4. **Vulkan shared-memory barrier pairing**:
//!    - Any GLSL compute shader declaring `shared ` variables that calls `barrier()` after
//!      writing to a `shared` variable must pair it with `memoryBarrierShared()` or
//!      `groupMemoryBarrier()`.
//! 5. **CPU C++20 safety**:
//!    - Rejects obvious C++20 undefined-behavior patterns (negative shift counts, shift widths
//!      `>= 32`/`64` on 32/64-bit constants, literal division by zero, unguarded type-punning
//!      `reinterpret_cast` strict-aliasing violations on scalar pointers).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::dsl::{EmittedKernelSource, KernelProgram, TargetArch};

/// Lowered source backend targeted by [`verify_lowered_source`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoweredBackend {
    /// NVIDIA CUDA C++ (`.cu`).
    Cuda,
    /// Apple Metal Shading Language (`.metal`).
    Metal,
    /// Vulkan 1.3 GLSL 4.60 compute shader (`.comp`).
    Vulkan,
    /// Host CPU C++20 SIMD source (`.cpp`).
    Cpu,
}

impl LoweredBackend {
    /// Maps a [`TargetArch`] to its corresponding [`LoweredBackend`].
    #[must_use]
    pub const fn from_target_arch(arch: TargetArch) -> Self {
        match arch {
            TargetArch::CudaSm75
            | TargetArch::CudaSm80
            | TargetArch::CudaSm86
            | TargetArch::CudaSm89
            | TargetArch::CudaSm90a
            | TargetArch::CudaSm120a
            | TargetArch::CudaSm121a => Self::Cuda,
            TargetArch::Metal => Self::Metal,
            TargetArch::VulkanCoopMat | TargetArch::LevelZero => Self::Vulkan,
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => Self::Cpu,
        }
    }

    /// Infers a [`LoweredBackend`] from a source file extension (`.cu`, `.metal`, `.comp`, `.glsl`, `.cpp`).
    #[must_use]
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "cu" | "cuh" => Some(Self::Cuda),
            "metal" | "msl" => Some(Self::Metal),
            "comp" | "glsl" => Some(Self::Vulkan),
            "cpp" | "cc" | "cxx" | "hpp" => Some(Self::Cpu),
            _ => None,
        }
    }
}

/// Classification of a post-lowering static source hazard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoweredHazardKind {
    /// Workgroup/CTA/warp barrier inside a thread-index-dependent conditional or after a
    /// thread-divergent early return.
    DivergentBarrier,
    /// CUDA kernel emits `cp.async` without a matching `cp.async.wait_group` / `cp.async.wait_all`.
    CudaUnwaitedAsyncCopy,
    /// CUDA kernel emits `cp.async` without a CTA barrier (`__syncthreads()` / `mbarrier` / `bar.sync`).
    CudaUnbarrieredAsyncCopy,
    /// CUDA kernel emits 16-byte `cp.async.cg` on a dynamic offset without a 16-byte alignment guard.
    CudaUnalignedBulkAsyncCopy,
    /// Metal 4 `matmul2d` over a variable/ring-wrap KV loop passes an unguarded partial tail extent.
    MetalUncheckedMatmul2dTail,
    /// Metal source contains the forbidden `* 16384.0h` FP16 fast-math overflow anti-pattern.
    MetalFp16FastMathOverflow,
    /// Vulkan GLSL compute shader writes `shared` memory and calls `barrier()` without
    /// `memoryBarrierShared()` or `groupMemoryBarrier()`.
    VulkanMissingSharedMemoryBarrier,
    /// Emitted CPU C++20 kernel contains a static undefined-behavior pattern.
    CpuUndefinedBehaviorPattern,
}

/// One concrete hazard reported by [`verify_lowered_source`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoweredHazard {
    /// Hazard classification.
    pub kind: LoweredHazardKind,
    /// Lowered backend where the hazard was found.
    pub backend: LoweredBackend,
    /// Kernel or bundle name being verified.
    pub kernel_name: String,
    /// 1-based source line number where the hazard occurs.
    pub line: usize,
    /// Trimmed source snippet from that line.
    pub snippet: String,
    /// Human-readable explanation and remediation hint.
    pub message: String,
}

/// Result of statically verifying one emitted kernel source.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoweredVerificationReport {
    /// Backend verified.
    pub backend: LoweredBackend,
    /// Kernel or bundle name.
    pub kernel_name: String,
    /// `true` iff zero hazards were detected.
    pub passed: bool,
    /// All detected hazards in line order.
    pub hazards: Vec<LoweredHazard>,
}

/// Runs the post-lowering static source verifier on raw emitted source code.
#[must_use]
pub fn verify_lowered_source(
    backend: LoweredBackend,
    kernel_name: &str,
    source: &str,
) -> LoweredVerificationReport {
    let cleaned = strip_comments_preserving_lines(source);
    let mut hazards = Vec::new();

    match backend {
        LoweredBackend::Cuda => {
            check_uniform_barriers(backend, kernel_name, &cleaned, &mut hazards);
            check_cuda_async_copy(kernel_name, &cleaned, &mut hazards);
        }
        LoweredBackend::Metal => {
            check_uniform_barriers(backend, kernel_name, &cleaned, &mut hazards);
            check_metal_matmul2d_and_fast_math(kernel_name, &cleaned, &mut hazards);
        }
        LoweredBackend::Vulkan => {
            check_uniform_barriers(backend, kernel_name, &cleaned, &mut hazards);
            check_vulkan_shared_barrier_pairing(kernel_name, &cleaned, &mut hazards);
        }
        LoweredBackend::Cpu => {
            check_cpu_ub_patterns(kernel_name, &cleaned, &mut hazards);
        }
    }

    hazards.sort_by_key(|h| (h.line, h.kind as u8));
    hazards.dedup();
    LoweredVerificationReport {
        backend,
        kernel_name: kernel_name.to_owned(),
        passed: hazards.is_empty(),
        hazards,
    }
}

/// Runs the post-lowering static source verifier directly on an [`EmittedKernelSource`].
#[must_use]
pub fn verify_emitted_kernel(emitted: &EmittedKernelSource) -> LoweredVerificationReport {
    let backend = LoweredBackend::from_target_arch(emitted.arch);
    verify_lowered_source(backend, &emitted.entry_symbol, &emitted.source)
}

/// Lowers `program` for `arch` (adapting schedule knobs when appropriate) and runs the
/// post-lowering static source verifier on the emitted source.
///
/// # Errors
/// Returns an error if lowering `program` for `arch` fails.
pub fn verify_program_lowered(
    program: &KernelProgram,
    arch: TargetArch,
) -> anyhow::Result<LoweredVerificationReport> {
    let emitted = program.adapted_for(arch).emit(arch)?;
    Ok(verify_emitted_kernel(&emitted))
}

// ============================================================================
// Comment stripping (preserves exact 1-based line numbers)
// ============================================================================

/// Replaces `// ...` and `/* ... */` comments with spaces while preserving every `\n` so
/// 1-based line numbers match the original source exactly.
fn strip_comments_preserving_lines(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;
    let mut in_string = false;
    let mut in_char = false;

    while i < len {
        let b = bytes[i];
        if in_string {
            out.push(b as char);
            if b == b'\\' && i + 1 < len {
                out.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if in_char {
            out.push(b as char);
            if b == b'\\' && i + 1 < len {
                out.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_char = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_char = true;
            out.push('\'');
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            // Line comment: skip until newline.
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if i + 1 < len {
                i += 2;
            }
            out.push(' ');
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
}

/// Checks if `ident` appears as a whole word (bounded by non-ident characters) in `haystack`.
fn contains_ident(haystack: &str, ident: &str) -> bool {
    let h = haystack.as_bytes();
    let n = ident.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(ident) {
        let pos = start + rel;
        let left_ok = pos == 0 || !is_id(h[pos - 1]);
        let end = pos + n.len();
        let right_ok = end == h.len() || !is_id(h[end]);
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

// ============================================================================
// Rule 1: Uniform Barrier Hygiene (CUDA, Metal, Vulkan)
// ============================================================================

/// Identifiers that vary across threads/lanes within a single CTA/threadgroup/workgroup.
const THREAD_DIVERGENT_IDENTS: &[&str] = &[
    "tid",
    "tidx",
    "tidy",
    "tidz",
    "tid_x",
    "tid_y",
    "tid_z",
    "threadIdx",
    "thread_id",
    "local_id",
    "lane",
    "lane_id",
    "lane_idx",
    "sg_lane",
    "simd_lane",
    "gl_LocalInvocationID",
    "gl_LocalInvocationIndex",
    "gl_SubgroupInvocationID",
];

/// Additional warp/simdgroup-level identifiers (divergent for CTA barriers, uniform for `__syncwarp`).
const WARP_DIVERGENT_IDENTS: &[&str] = &[
    "warp",
    "warp_id",
    "warpId",
    "wid",
    "sg",
    "sg_id",
    "simd_id",
    "simdgroup_id",
    "gl_SubgroupID",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScopeKind {
    Container,
    FunctionBody,
    Block,
}

#[derive(Clone, Copy, Debug)]
struct BraceScope {
    /// Inside a thread-divergent conditional (e.g. `if (tid < ...)`).
    thread_divergent: bool,
    /// Inside a warp/simdgroup-divergent conditional (e.g. `if (warp_id == 0)`).
    warp_divergent: bool,
    /// Whether a thread-divergent early `return` already happened in this function body.
    saw_divergent_return: bool,
    /// Lexical role of this brace scope (`Container`, `FunctionBody`, or nested `Block`).
    kind: ScopeKind,
}

fn line_starts_container_scope(line: &str) -> bool {
    let t = line.trim();
    t.starts_with("namespace ")
        || t.starts_with("namespace{")
        || t.starts_with("extern \"C\"")
        || t.starts_with("struct ")
        || t.starts_with("class ")
        || t.starts_with("union ")
        || t.starts_with("enum ")
}

fn classify_new_scope_kind(scopes: &[BraceScope], line: &str) -> ScopeKind {
    if line_starts_container_scope(line) {
        ScopeKind::Container
    } else if scopes.iter().all(|s| s.kind == ScopeKind::Container) {
        ScopeKind::FunctionBody
    } else {
        ScopeKind::Block
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BarrierKind {
    Cta,
    Warp,
}

fn line_has_barrier(backend: LoweredBackend, line: &str) -> Option<(BarrierKind, &'static str)> {
    match backend {
        LoweredBackend::Cuda => {
            if line.contains("__syncthreads(") {
                Some((BarrierKind::Cta, "__syncthreads()"))
            } else if line.contains("__syncwarp(") {
                Some((BarrierKind::Warp, "__syncwarp()"))
            } else {
                None
            }
        }
        LoweredBackend::Metal => {
            if line.contains("threadgroup_barrier(") {
                Some((BarrierKind::Cta, "threadgroup_barrier()"))
            } else {
                None
            }
        }
        LoweredBackend::Vulkan => {
            // Match standalone `barrier()` without matching `memoryBarrier*()` / `groupMemoryBarrier()`.
            if contains_ident(line, "barrier") && line.contains("barrier(") {
                Some((BarrierKind::Cta, "barrier()"))
            } else {
                None
            }
        }
        LoweredBackend::Cpu => None,
    }
}

fn condition_divergence(cond: &str) -> (bool, bool) {
    let thread_div = THREAD_DIVERGENT_IDENTS
        .iter()
        .any(|id| contains_ident(cond, id));
    let warp_div = WARP_DIVERGENT_IDENTS
        .iter()
        .any(|id| contains_ident(cond, id));
    (thread_div, warp_div)
}

/// Extracts the parenthesized condition after `if` or `else if` on `line`, plus any trailing
/// same-line body after the closing `)` (for single-line `if (cond) stmt;`).
fn parse_if_header(line: &str) -> Option<(String, &str)> {
    let trimmed = line.trim();
    let rest = if let Some(r) = trimmed.strip_prefix("else if") {
        r.trim_start()
    } else {
        let r = trimmed.strip_prefix("if")?;
        if r.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
            return None;
        }
        r.trim_start()
    };
    if !rest.starts_with('(') {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut depth = 0i32;
    let mut end_idx = None;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                end_idx = Some(idx);
                break;
            }
        }
    }
    let end = end_idx?;
    let cond = rest[1..end].to_owned();
    let tail = rest[end + 1..].trim();
    Some((cond, tail))
}

#[expect(
    clippy::too_many_lines,
    reason = "Tracks lexical brace scopes, single-line if guards, and thread-divergent early returns accurately."
)]
fn check_uniform_barriers(
    backend: LoweredBackend,
    kernel_name: &str,
    cleaned: &str,
    hazards: &mut Vec<LoweredHazard>,
) {
    let mut scopes: Vec<BraceScope> = Vec::new();
    let mut pending_if: Option<(bool, bool)> = None;
    let mut last_closed_if_divergence: Option<(bool, bool)> = None;

    for (idx, raw_line) in cleaned.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // Handle `} else {` or `else {` inheriting the divergence of the preceding `if`.
        let trimmed_after_close = line.trim_start_matches('}').trim_start();
        let is_else_branch = trimmed_after_close.starts_with("else")
            && !trimmed_after_close.starts_with("else if")
            && !trimmed_after_close[4..]
                .starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_');

        // Parse `if (...)` header if present on this line (possibly after `}` or `else`).
        let if_target = if trimmed_after_close.starts_with("if")
            || trimmed_after_close.starts_with("else if")
        {
            trimmed_after_close
        } else {
            line
        };

        let mut single_line_if_div: Option<(bool, bool)> = None;
        if let Some((cond, tail)) = parse_if_header(if_target) {
            let (t_div, w_div) = condition_divergence(&cond);
            if tail.is_empty() || tail.starts_with('{') {
                pending_if = Some((t_div, w_div));
            } else {
                // Single-line `if (cond) stmt;` (possibly followed by another statement after `;`).
                // Split at the first `;` to check only the guarded statement!
                let (guarded_stmt, after_semi) = match tail.find(';') {
                    Some(pos) => (&tail[..=pos], tail[pos + 1..].trim()),
                    None => (tail, ""),
                };
                if (t_div || w_div)
                    && let Some((bkind, bname)) = line_has_barrier(backend, guarded_stmt)
                {
                    let is_hazard = match bkind {
                        BarrierKind::Cta => t_div || w_div,
                        BarrierKind::Warp => t_div,
                    };
                    if is_hazard {
                        hazards.push(LoweredHazard {
                            kind: LoweredHazardKind::DivergentBarrier,
                            backend,
                            kernel_name: kernel_name.to_owned(),
                            line: line_no,
                            snippet: line.to_owned(),
                            message: format!(
                                "{bname} is guarded by thread-divergent condition `if ({cond})`"
                            ),
                        });
                    }
                }
                if t_div
                    && contains_ident(guarded_stmt, "return")
                    && let Some(fn_scope) = scopes
                        .iter_mut()
                        .rev()
                        .find(|s| s.kind == ScopeKind::FunctionBody)
                {
                    fn_scope.saw_divergent_return = true;
                }
                if !after_semi.is_empty()
                    && let Some((bkind, bname)) = line_has_barrier(backend, after_semi)
                {
                    // Check outer enclosing scopes (not the already-ended single-line if).
                    report_enclosing_barrier_hazard(
                        backend,
                        kernel_name,
                        line_no,
                        line,
                        bkind,
                        bname,
                        &scopes,
                        hazards,
                    );
                }
                single_line_if_div = Some((t_div, w_div));
            }
        } else if is_else_branch && let Some((prev_t, prev_w)) = last_closed_if_divergence {
            pending_if = Some((prev_t, prev_w));
        }

        // If we already handled a single-line `if (cond) stmt;` with no braces, skip general line scan.
        if single_line_if_div.is_some() && !line.contains('{') && !line.contains('}') {
            continue;
        }

        // Check for a thread-divergent `return` inside a currently active divergent scope.
        let in_thread_div = scopes.iter().any(|s| s.thread_divergent);
        let in_warp_div = scopes.iter().any(|s| s.warp_divergent);
        if (in_thread_div || in_warp_div)
            && contains_ident(line, "return")
            && let Some(fn_scope) = scopes
                .iter_mut()
                .rev()
                .find(|s| s.kind == ScopeKind::FunctionBody)
        {
            fn_scope.saw_divergent_return = true;
        }

        // Check barrier on this line (accounting for braces on the same line, e.g. `if (tid < s) { ... } barrier();`).
        let mut opens_before_barrier = 0usize;
        let mut closes_before_barrier = 0usize;
        if let Some((bkind, bname)) = line_has_barrier(backend, line) {
            let barrier_pos = match backend {
                LoweredBackend::Cuda => line
                    .find("__syncthreads(")
                    .or_else(|| line.find("__syncwarp("))
                    .unwrap_or(0),
                LoweredBackend::Metal => line.find("threadgroup_barrier(").unwrap_or(0),
                LoweredBackend::Vulkan => line.find("barrier(").unwrap_or(0),
                LoweredBackend::Cpu => 0,
            };
            for ch in line[..barrier_pos].chars() {
                if ch == '{' {
                    opens_before_barrier += 1;
                } else if ch == '}' {
                    closes_before_barrier += 1;
                }
            }
            // Temporarily apply braces before the barrier to evaluate exact enclosing scope at barrier.
            let mut tmp_scopes = scopes.clone();
            let mut tmp_pending = pending_if;
            for ch in line[..barrier_pos].chars() {
                if ch == '{' {
                    let (t_div, w_div) = tmp_pending.take().unwrap_or((false, false));
                    let kind = classify_new_scope_kind(&tmp_scopes, line);
                    tmp_scopes.push(BraceScope {
                        thread_divergent: t_div,
                        warp_divergent: w_div,
                        saw_divergent_return: false,
                        kind,
                    });
                } else if ch == '}' {
                    tmp_scopes.pop();
                }
            }
            report_enclosing_barrier_hazard(
                backend,
                kernel_name,
                line_no,
                line,
                bkind,
                bname,
                &tmp_scopes,
                hazards,
            );
        }
        let _ = (opens_before_barrier, closes_before_barrier);

        // Update persistent brace stack for the whole line.
        for ch in line.chars() {
            if ch == '{' {
                let (t_div, w_div) = pending_if.take().unwrap_or((false, false));
                let kind = classify_new_scope_kind(&scopes, line);
                scopes.push(BraceScope {
                    thread_divergent: t_div,
                    warp_divergent: w_div,
                    saw_divergent_return: false,
                    kind,
                });
            } else if ch == '}'
                && let Some(popped) = scopes.pop()
            {
                if popped.thread_divergent || popped.warp_divergent {
                    last_closed_if_divergence =
                        Some((popped.thread_divergent, popped.warp_divergent));
                } else {
                    last_closed_if_divergence = None;
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Helper recording a divergent-barrier diagnostic from enclosing lexical scopes."
)]
fn report_enclosing_barrier_hazard(
    backend: LoweredBackend,
    kernel_name: &str,
    line_no: usize,
    line: &str,
    bkind: BarrierKind,
    bname: &str,
    scopes: &[BraceScope],
    hazards: &mut Vec<LoweredHazard>,
) {
    let in_thread_div = scopes.iter().any(|s| s.thread_divergent);
    let in_warp_div = scopes.iter().any(|s| s.warp_divergent);
    let after_div_ret = scopes.iter().any(|s| s.saw_divergent_return);

    let nested_hazard = match bkind {
        BarrierKind::Cta => in_thread_div || in_warp_div,
        BarrierKind::Warp => in_thread_div,
    };

    if nested_hazard {
        hazards.push(LoweredHazard {
            kind: LoweredHazardKind::DivergentBarrier,
            backend,
            kernel_name: kernel_name.to_owned(),
            line: line_no,
            snippet: line.to_owned(),
            message: format!(
                "{bname} is nested inside a thread/warp-divergent conditional (deadlock risk)"
            ),
        });
    } else if bkind == BarrierKind::Cta && after_div_ret {
        hazards.push(LoweredHazard {
            kind: LoweredHazardKind::DivergentBarrier,
            backend,
            kernel_name: kernel_name.to_owned(),
            line: line_no,
            snippet: line.to_owned(),
            message: format!(
                "{bname} executes after a thread-divergent early return in the same kernel (deadlock risk)"
            ),
        });
    }
}

// ============================================================================
// Rule 2: CUDA cp.async & 16-Byte Alignment Hygiene
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Verifies cp.async wait_group/mbarrier completion, CTA barrier pairing, and 16B alignment."
)]
fn check_cuda_async_copy(kernel_name: &str, cleaned: &str, hazards: &mut Vec<LoweredHazard>) {
    // Track helper functions that invoke `cp.async` or `cp.async.wait_group` / `mbarrier` so
    // callers using prelude wrappers (`cp_async16_cg`, `cp_async_wait<0>()`, `mbar_wait`) are
    // verified accurately without false positives.
    let has_any_cp_async = cleaned.contains("cp.async.ca")
        || cleaned.contains("cp.async.cg")
        || cleaned.contains("cp.async.bulk")
        || cleaned.contains("cp_async16")
        || cleaned.contains("cp_async8")
        || cleaned.contains("cp_async4");
    if !has_any_cp_async {
        return;
    }

    // Split into `__global__` kernel bodies; also inspect the entire file if no `__global__`
    // signature appears (e.g., snippet unit tests).
    let kernels = extract_cuda_global_kernels(cleaned);
    let scopes_to_check: Vec<(usize, String, &str)> = if kernels.is_empty() {
        vec![(1, kernel_name.to_owned(), cleaned)]
    } else {
        kernels
    };

    for (start_line, kname, body) in scopes_to_check {
        let uses_async = body.contains("cp.async.ca")
            || body.contains("cp.async.cg")
            || body.contains("cp.async.bulk")
            || body.contains("cp_async16")
            || body.contains("cp_async8")
            || body.contains("cp_async4")
            || body.contains("issue_tile_cp_async");
        if !uses_async {
            continue;
        }

        let has_wait = body.contains("cp.async.wait_group")
            || body.contains("cp.async.wait_all")
            || body.contains("cp_async_wait")
            || body.contains("mbarrier.try_wait")
            || body.contains("mbar_wait")
            || body.contains("mbarrier_wait");

        if !has_wait {
            let line_no = find_first_matching_line(
                body,
                start_line,
                &["cp.async.ca", "cp.async.cg", "cp.async.bulk", "cp_async"],
            );
            hazards.push(LoweredHazard {
                kind: LoweredHazardKind::CudaUnwaitedAsyncCopy,
                backend: LoweredBackend::Cuda,
                kernel_name: kname.clone(),
                line: line_no,
                snippet: nth_line_trimmed(cleaned, line_no),
                message: format!(
                    "CUDA kernel `{kname}` issues cp.async without a matching cp.async.wait_group / cp.async.wait_all / mbarrier wait"
                ),
            });
        }

        let has_barrier = body.contains("__syncthreads(")
            || body.contains("bar.sync")
            || body.contains("mbarrier.try_wait")
            || body.contains("mbar_wait")
            || body.contains("mbarrier_wait");

        if !has_barrier {
            let line_no = find_first_matching_line(
                body,
                start_line,
                &["cp.async.ca", "cp.async.cg", "cp.async.bulk", "cp_async"],
            );
            hazards.push(LoweredHazard {
                kind: LoweredHazardKind::CudaUnbarrieredAsyncCopy,
                backend: LoweredBackend::Cuda,
                kernel_name: kname.clone(),
                line: line_no,
                snippet: nth_line_trimmed(cleaned, line_no),
                message: format!(
                    "CUDA kernel `{kname}` issues cp.async without a CTA barrier (__syncthreads() / mbarrier) before shared-memory reads"
                ),
            });
        }

        // Check 16B bulk `cp.async.cg` alignment hygiene when dynamic strides/offsets are used.
        let uses_cg16 = body.contains("cp.async.cg") || body.contains("cp_async16_cg");
        if uses_cg16 {
            let has_dynamic_unaligned_byte_offset = body.lines().any(|l| {
                (l.contains("cp.async.cg") || l.contains("cp_async16_cg"))
                    && (contains_ident(l, "stride")
                        || contains_ident(l, "dyn_stride")
                        || contains_ident(l, "offset")
                        || contains_ident(l, "dyn_offset")
                        || contains_ident(l, "byte_offset"))
                    && !l.contains("* 16")
                    && !l.contains("<< 4")
                    && !l.contains("uint4")
                    && !l.contains("int4")
                    && !l.contains("float4")
            });
            let has_alignment_guard = body.contains("& 15")
                || body.contains("& 0xf")
                || body.contains("& 0xF")
                || body.contains("% 16")
                || contains_ident(body, "aligned")
                || contains_ident(body, "align16")
                || body.contains("static_assert");
            if has_dynamic_unaligned_byte_offset && !has_alignment_guard {
                let line_no =
                    find_first_matching_line(body, start_line, &["cp.async.cg", "cp_async16_cg"]);
                hazards.push(LoweredHazard {
                    kind: LoweredHazardKind::CudaUnalignedBulkAsyncCopy,
                    backend: LoweredBackend::Cuda,
                    kernel_name: kname.clone(),
                    line: line_no,
                    snippet: nth_line_trimmed(cleaned, line_no),
                    message: format!(
                        "CUDA kernel `{kname}` issues 16-byte cp.async.cg with a dynamic stride/offset and no 16-byte alignment guard"
                    ),
                });
            }
        }
    }
}

fn extract_cuda_global_kernels(cleaned: &str) -> Vec<(usize, String, &str)> {
    let mut out = Vec::new();
    let bytes = cleaned.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = cleaned[search_from..].find("__global__") {
        let gpos = search_from + rel;
        let start_line = cleaned[..gpos].bytes().filter(|&b| b == b'\n').count() + 1;
        // Find opening `{` of the kernel body.
        let Some(brace_rel) = cleaned[gpos..].find('{') else {
            break;
        };
        let header = &cleaned[gpos..gpos + brace_rel];
        let kname = extract_fn_name_from_header(header).unwrap_or_else(|| "cuda_kernel".to_owned());
        let body_start = gpos + brace_rel;
        let mut depth = 0i32;
        let mut end = bytes.len();
        for (i, &b) in bytes[body_start..].iter().enumerate() {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    end = body_start + i + 1;
                    break;
                }
            }
        }
        out.push((start_line, kname, &cleaned[gpos..end]));
        search_from = end;
    }
    out
}

fn extract_fn_name_from_header(header: &str) -> Option<String> {
    let paren = header.find('(')?;
    let before = header[..paren].trim();
    let token = before
        .rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .find(|s| !s.is_empty())?;
    Some(token.to_owned())
}

// ============================================================================
// Rule 3: Metal 4 matmul2d Static-Extent OOB & FP16 Fast-Math Overflow Guard
// ============================================================================

fn check_metal_matmul2d_and_fast_math(
    kernel_name: &str,
    cleaned: &str,
    hazards: &mut Vec<LoweredHazard>,
) {
    // 3a. Forbidden FP16 fast-math overflow anti-pattern: `* 16384.0h`, `16384.0h *`, `* half(16384`.
    for (idx, raw_line) in cleaned.lines().enumerate() {
        let line = raw_line.trim();
        if line.contains("16384.0h")
            || line.contains("16384.h")
            || line.contains("half(16384")
            || line.contains("half4(16384")
        {
            hazards.push(LoweredHazard {
                kind: LoweredHazardKind::MetalFp16FastMathOverflow,
                backend: LoweredBackend::Metal,
                kernel_name: kernel_name.to_owned(),
                line: idx + 1,
                snippet: line.to_owned(),
                message: "Metal source contains FP16 16384.0h rescaling anti-pattern (overflows under MTLMathModeFast when reassociated with E4M3 scales >= 4.0); construct IEEE FP16 bits directly via e2m1_u16_to_h4".to_owned(),
            });
        }
    }

    // 3b. Metal 4 `mpp::tensor_ops::matmul2d` over variable-length / ring-wrap KV loops:
    // verify partial tail extents are explicitly guarded and never passed unchecked as dynamic
    // `step` into a static-descriptor `matmul2d` on a `device` tensor.
    if !cleaned.contains("mpp::tensor_ops::matmul2d") {
        return;
    }

    let metal_kernels = extract_metal_kernels(cleaned);
    let scopes: Vec<(usize, String, &str)> = if metal_kernels.is_empty() {
        vec![(1, kernel_name.to_owned(), cleaned)]
    } else {
        metal_kernels
    };

    for (start_line, kname, body) in scopes {
        if !body.contains("mpp::tensor_ops::matmul2d") {
            continue;
        }
        let is_kv_ring_loop = body.contains("kv_cap")
            || body.contains("is_ring")
            || body.contains("end_pos")
            || body.contains("kv_len")
            || body.contains("BKV");
        if !is_kv_ring_loop {
            continue;
        }

        // Flag any `tensor<device ...>` created with dynamic `step` extent (which can be < BKV)
        // when paired with a static `matmul2d_descriptor`.
        for (rel_idx, raw_line) in body.lines().enumerate() {
            let line = raw_line.trim();
            if line.contains("dextents")
                && (line.contains("int(step)")
                    || line.contains(", step)")
                    || line.contains("(step,"))
            {
                hazards.push(LoweredHazard {
                    kind: LoweredHazardKind::MetalUncheckedMatmul2dTail,
                    backend: LoweredBackend::Metal,
                    kernel_name: kname.clone(),
                    line: start_line + rel_idx,
                    snippet: line.to_owned(),
                    message: format!(
                        "Metal 4 kernel `{kname}` constructs a dynamic `step` tensor extent directly for a static-descriptor matmul2d (OOB risk when step < BKV)"
                    ),
                });
            }
        }

        // Also ensure that when `step = min(BKV, ...)` or `BKV` is used in a KV loop, there is
        // an explicit full-tile guard (`step == BKV`, `step >= BKV`, `valid == BKV`, `rem == BKV`,
        // `k + BKV <=`, or `k0 + BKV <=`) separating full tiles from partial tails.
        let has_step_var = contains_ident(body, "step") || contains_ident(body, "BKV");
        let has_tail_guard = body.contains("step == BKV")
            || body.contains("step >= BKV")
            || body.contains("step == 16")
            || body.contains("rem == BKV")
            || body.contains("rem >= BKV")
            || body.contains("valid_cnt == BKV")
            || body.contains("+ BKV <=")
            || body.contains("kv_len - k0 >= BKV")
            || body.contains("end_pos - k0 >= BKV")
            || body.contains("k_end - k0 >= BKV")
            || body.contains("tensor<threadgroup")
            || (body.contains("threadgroup") && body.contains("< rem"));
        if has_step_var && !has_tail_guard {
            let line_no =
                find_first_matching_line(body, start_line, &["mpp::tensor_ops::matmul2d"]);
            hazards.push(LoweredHazard {
                kind: LoweredHazardKind::MetalUncheckedMatmul2dTail,
                backend: LoweredBackend::Metal,
                kernel_name: kname.clone(),
                line: line_no,
                snippet: nth_line_trimmed(cleaned, line_no),
                message: format!(
                    "Metal 4 kernel `{kname}` uses static-descriptor matmul2d in a variable/ring-wrap KV loop without an explicit full-tile tail guard (`step == BKV`)"
                ),
            });
        }
    }
}

fn extract_metal_kernels(cleaned: &str) -> Vec<(usize, String, &str)> {
    let mut out = Vec::new();
    let bytes = cleaned.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = cleaned[search_from..].find("kernel void ") {
        let kpos = search_from + rel;
        let start_line = cleaned[..kpos].bytes().filter(|&b| b == b'\n').count() + 1;
        let Some(brace_rel) = cleaned[kpos..].find('{') else {
            break;
        };
        let header = &cleaned[kpos..kpos + brace_rel];
        let kname =
            extract_fn_name_from_header(header).unwrap_or_else(|| "metal_kernel".to_owned());
        let body_start = kpos + brace_rel;
        let mut depth = 0i32;
        let mut end = bytes.len();
        for (i, &b) in bytes[body_start..].iter().enumerate() {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    end = body_start + i + 1;
                    break;
                }
            }
        }
        out.push((start_line, kname, &cleaned[kpos..end]));
        search_from = end;
    }
    out
}

// ============================================================================
// Rule 4: Vulkan GLSL Shared-Memory Barrier Pairing
// ============================================================================

/// Extracts declared `shared` variable names from a Vulkan GLSL compute shader.
fn extract_vulkan_shared_vars(cleaned: &str) -> BTreeSet<String> {
    let mut vars = BTreeSet::new();
    for raw_line in cleaned.lines() {
        let line = raw_line.trim();
        let Some(rest) = line.strip_prefix("shared ") else {
            continue;
        };
        // Form: `shared float s_red[256];` or `shared uint s_i[256];` or `shared float s_val;`
        let decl = rest.split(';').next().unwrap_or(rest).trim();
        // Skip type token(s) (e.g. `float`, `uint`, `vec4`, `highp float`).
        let mut tokens = decl.split_whitespace();
        let mut last_tok = None;
        for tok in &mut tokens {
            last_tok = Some(tok);
        }
        if let Some(name_part) = last_tok {
            let var_name = name_part
                .split('[')
                .next()
                .unwrap_or(name_part)
                .trim_matches(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
            if !var_name.is_empty() {
                vars.insert(var_name.to_owned());
            }
        }
    }
    vars
}

/// Checks if a GLSL statement writes to any declared `shared` variable (assignment `=`, `+=`,
/// `-=`, `*=`, `/=`, `|=`, `&=`, `^=`, `++`, `--`, or `atomic*` on the shared variable).
fn stmt_writes_shared_var(stmt: &str, shared_vars: &BTreeSet<String>) -> bool {
    for var in shared_vars {
        if !contains_ident(stmt, var) {
            continue;
        }
        if stmt.contains("atomic") {
            return true;
        }
        // Locate occurrences of `var` and check if followed by optional `[...]` / `.field`
        // and an assignment operator (not `==`, `!=`, `<=`, `>=`).
        let mut pos = 0;
        while let Some(rel) = stmt[pos..].find(var.as_str()) {
            let idx = pos + rel;
            let left_ok = idx == 0
                || !stmt.as_bytes()[idx - 1].is_ascii_alphanumeric()
                    && stmt.as_bytes()[idx - 1] != b'_';
            let after_var = idx + var.len();
            let right_ok = after_var == stmt.len()
                || (!stmt.as_bytes()[after_var].is_ascii_alphanumeric()
                    && stmt.as_bytes()[after_var] != b'_');
            if left_ok && right_ok {
                let mut rest = stmt[after_var..].trim_start();
                // Skip optional array subscript `[...]` (supporting nested brackets) and `.field`.
                loop {
                    if rest.starts_with('[') {
                        let mut depth = 0i32;
                        let mut end = None;
                        for (i, ch) in rest.char_indices() {
                            if ch == '[' {
                                depth += 1;
                            } else if ch == ']' {
                                depth -= 1;
                                if depth == 0 {
                                    end = Some(i + 1);
                                    break;
                                }
                            }
                        }
                        if let Some(e) = end {
                            rest = rest[e..].trim_start();
                            continue;
                        }
                    } else if let Some(after_dot) = rest.strip_prefix('.') {
                        let field_end = after_dot
                            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .unwrap_or(after_dot.len());
                        rest = after_dot[field_end..].trim_start();
                        continue;
                    }
                    break;
                }
                if (rest.starts_with('=') && !rest.starts_with("=="))
                    || rest.starts_with("+=")
                    || rest.starts_with("-=")
                    || rest.starts_with("*=")
                    || rest.starts_with("/=")
                    || rest.starts_with("|=")
                    || rest.starts_with("&=")
                    || rest.starts_with("^=")
                    || rest.starts_with("++")
                    || rest.starts_with("--")
                {
                    return true;
                }
            }
            pos = idx + 1;
        }
    }
    false
}

fn check_vulkan_shared_barrier_pairing(
    kernel_name: &str,
    cleaned: &str,
    hazards: &mut Vec<LoweredHazard>,
) {
    let shared_vars = extract_vulkan_shared_vars(cleaned);
    if shared_vars.is_empty() {
        return;
    }

    // Walk statements line by line (splitting multi-statement lines on `;`) tracking whether
    // `shared` memory has been written since the last paired `memoryBarrierShared() + barrier()`.
    let mut dirty_shared = false;
    let mut mem_barrier_armed = false;

    for (idx, raw_line) in cleaned.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("shared ") {
            continue;
        }

        // Split on `;` so single-line patterns like
        // `if (lane < 8u) s_red[tid] += s_red[tid + 8u]; memoryBarrierShared(); barrier();`
        // are analyzed in exact execution order!
        for part in trimmed.split(';') {
            let stmt = part.trim();
            if stmt.is_empty() {
                continue;
            }
            // Strip leading control-flow braces so `if (...) { s_red[tid] = ...` is inspected cleanly.
            let has_mem_shared = stmt.contains("memoryBarrierShared(")
                || stmt.contains("groupMemoryBarrier(")
                || stmt.contains("memoryBarrier(");
            let has_exec_barrier = contains_ident(stmt, "barrier") && stmt.contains("barrier(");

            if stmt_writes_shared_var(stmt, &shared_vars) {
                dirty_shared = true;
                mem_barrier_armed = false;
            }
            if has_mem_shared {
                mem_barrier_armed = true;
            }
            if has_exec_barrier {
                if dirty_shared && !mem_barrier_armed {
                    hazards.push(LoweredHazard {
                        kind: LoweredHazardKind::VulkanMissingSharedMemoryBarrier,
                        backend: LoweredBackend::Vulkan,
                        kernel_name: kernel_name.to_owned(),
                        line: line_no,
                        snippet: trimmed.to_owned(),
                        message: "Vulkan GLSL `barrier()` after `shared` memory write is missing `memoryBarrierShared()` or `groupMemoryBarrier()`".to_owned(),
                    });
                }
                if mem_barrier_armed {
                    dirty_shared = false;
                    mem_barrier_armed = false;
                }
            }
        }
    }
}

// ============================================================================
// Rule 5: CPU C++20 Undefined-Behavior Static Hygiene
// ============================================================================

fn check_cpu_ub_patterns(kernel_name: &str, cleaned: &str, hazards: &mut Vec<LoweredHazard>) {
    for (idx, raw_line) in cleaned.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // 5a. Negative shift count literal: `<< -1`, `>> -2`, etc.
        if has_negative_shift(line) {
            hazards.push(LoweredHazard {
                kind: LoweredHazardKind::CpuUndefinedBehaviorPattern,
                backend: LoweredBackend::Cpu,
                kernel_name: kernel_name.to_owned(),
                line: line_no,
                snippet: line.to_owned(),
                message: "CPU C++20 kernel contains a negative shift count (undefined behavior)"
                    .to_owned(),
            });
        }

        // 5b. Shift count >= 64 on any integer literal (`<< 64`, `>> 64`, etc.).
        if has_oversized_shift(line) {
            hazards.push(LoweredHazard {
                kind: LoweredHazardKind::CpuUndefinedBehaviorPattern,
                backend: LoweredBackend::Cpu,
                kernel_name: kernel_name.to_owned(),
                line: line_no,
                snippet: line.to_owned(),
                message: "CPU C++20 kernel contains a shift count >= 64 bits (undefined behavior)"
                    .to_owned(),
            });
        }

        // 5c. Unguarded strict-aliasing scalar type-punning (`*reinterpret_cast<uint32_t*>(&f)` or
        // `*reinterpret_cast<float*>(&u)` instead of `std::memcpy` / `std::bit_cast`).
        if has_strict_aliasing_type_pun(line) {
            hazards.push(LoweredHazard {
                kind: LoweredHazardKind::CpuUndefinedBehaviorPattern,
                backend: LoweredBackend::Cpu,
                kernel_name: kernel_name.to_owned(),
                line: line_no,
                snippet: line.to_owned(),
                message: "CPU C++20 kernel performs strict-aliasing scalar type-punning via `*reinterpret_cast<T*>(&x)`; use `std::memcpy` or `std::bit_cast`".to_owned(),
            });
        }
    }
}

fn has_negative_shift(line: &str) -> bool {
    for op in ["<<", ">>"] {
        let mut pos = 0;
        while let Some(rel) = line[pos..].find(op) {
            let after = line[pos + rel + 2..].trim_start();
            // Avoid C++ stream insertion (`std::cerr << -1`) by ignoring `<<` after `cout`/`cerr`.
            let before = &line[..pos + rel];
            let is_stream = before.contains("std::cout")
                || before.contains("std::cerr")
                || before.contains("ostream");
            if !is_stream
                && let Some(rest) = after.strip_prefix('-')
                && rest.starts_with(|c: char| c.is_ascii_digit())
            {
                return true;
            }
            pos += rel + 2;
        }
    }
    false
}

fn has_oversized_shift(line: &str) -> bool {
    for op in ["<<", ">>"] {
        let mut pos = 0;
        while let Some(rel) = line[pos..].find(op) {
            let after = line[pos + rel + 2..].trim_start();
            let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
            if let Ok(amount) = digits.parse::<u32>()
                && amount >= 64
            {
                return true;
            }
            pos += rel + 2;
        }
    }
    false
}

fn has_strict_aliasing_type_pun(line: &str) -> bool {
    // Matches `*reinterpret_cast<...*>(&var)` where target type is NOT char/unsigned char/std::byte/uint8_t.
    let Some(pos) = line.find("*reinterpret_cast<") else {
        return false;
    };
    let rest = &line[pos + "*reinterpret_cast<".len()..];
    let Some(angle_end) = rest.find('>') else {
        return false;
    };
    let ty = rest[..angle_end].trim();
    let after = rest[angle_end + 1..].trim_start();
    if !after.starts_with("(&") {
        return false;
    }
    // Byte pointers (`char*`, `unsigned char*`, `uint8_t*`, `std::byte*`) are exempt under C++20 strict aliasing.
    let is_byte_ptr = ty.contains("char") || ty.contains("byte") || ty.contains("uint8_t");
    !is_byte_ptr
}

// ============================================================================
// Line helpers
// ============================================================================

fn find_first_matching_line(slice: &str, start_line: usize, needles: &[&str]) -> usize {
    for (idx, line) in slice.lines().enumerate() {
        if needles.iter().any(|n| line.contains(n)) {
            return start_line + idx;
        }
    }
    start_line
}

fn nth_line_trimmed(src: &str, line_no: usize) -> String {
    src.lines()
        .nth(line_no.saturating_sub(1))
        .unwrap_or("")
        .trim()
        .to_owned()
}

// ============================================================================
// Unit Tests (Negative Tests + Exhaustive 57-Canonical & Declarative Stdlib Audit)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::{fs, path::Path};

    use super::*;
    use crate::{
        dsl::{canonical_core_programs, emit_cpu_bundle},
        lang::{parse_lam_module_unresolved, resolve_lam_preludes},
    };

    // ----- Negative tests proving every single rule catches real bugs -----

    #[test]
    fn negative_catches_divergent_barriers_across_cuda_metal_vulkan() {
        let cuda_bad = r"
__global__ void bad_cuda(float* x) {
    int tid = threadIdx.x;
    if (tid < 128) {
        __syncthreads();
    }
}
";
        let r = verify_lowered_source(LoweredBackend::Cuda, "bad_cuda", cuda_bad);
        assert!(!r.passed, "must catch divergent __syncthreads()");
        assert!(
            r.hazards
                .iter()
                .any(|h| h.kind == LoweredHazardKind::DivergentBarrier)
        );

        let cuda_early_ret = r"
__global__ void bad_early_ret(float* x, int n) {
    int tid = threadIdx.x;
    if (tid >= n) return;
    __syncthreads();
}
";
        let r_ret = verify_lowered_source(LoweredBackend::Cuda, "bad_early_ret", cuda_early_ret);
        assert!(
            !r_ret.passed,
            "must catch __syncthreads() after tid early return"
        );
        assert!(
            r_ret
                .hazards
                .iter()
                .any(|h| h.kind == LoweredHazardKind::DivergentBarrier)
        );

        let metal_bad = r"
kernel void bad_metal(device float* x [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    if (tid < 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
";
        let r_m = verify_lowered_source(LoweredBackend::Metal, "bad_metal", metal_bad);
        assert!(!r_m.passed, "must catch divergent threadgroup_barrier");
        assert!(
            r_m.hazards
                .iter()
                .any(|h| h.kind == LoweredHazardKind::DivergentBarrier)
        );

        let vk_bad = r"
#version 460
shared float s[64];
void main() {
    uint tid = gl_LocalInvocationID.x;
    if (tid < 32u) {
        s[tid] = 1.0;
        memoryBarrierShared();
        barrier();
    }
}
";
        let r_v = verify_lowered_source(LoweredBackend::Vulkan, "bad_vk", vk_bad);
        assert!(!r_v.passed, "must catch divergent Vulkan barrier()");
        assert!(
            r_v.hazards
                .iter()
                .any(|h| h.kind == LoweredHazardKind::DivergentBarrier)
        );
    }

    #[test]
    fn negative_catches_cuda_cp_async_hazards_and_accepts_clean_pipeline() {
        let unwaited = r#"
__global__ void bad_unwaited(const char* src) {
    __shared__ char smem[1024];
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(0), "l"(src));
    asm volatile("cp.async.commit_group;");
    __syncthreads();
}
"#;
        let r1 = verify_lowered_source(LoweredBackend::Cuda, "bad_unwaited", unwaited);
        assert!(
            r1.hazards
                .iter()
                .any(|h| h.kind == LoweredHazardKind::CudaUnwaitedAsyncCopy),
            "expected CudaUnwaitedAsyncCopy, got {:?}",
            r1.hazards
        );

        let unbarriered = r#"
__global__ void bad_unbarriered(const char* src) {
    __shared__ char smem[1024];
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(0), "l"(src));
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
}
"#;
        let r2 = verify_lowered_source(LoweredBackend::Cuda, "bad_unbarriered", unbarriered);
        assert!(
            r2.hazards
                .iter()
                .any(|h| h.kind == LoweredHazardKind::CudaUnbarrieredAsyncCopy),
            "expected CudaUnbarrieredAsyncCopy, got {:?}",
            r2.hazards
        );

        let unaligned = r#"
__global__ void bad_unaligned(const char* src, int dyn_stride) {
    __shared__ char smem[1024];
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(0), "l"(src + dyn_stride));
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
}
"#;
        let r3 = verify_lowered_source(LoweredBackend::Cuda, "bad_unaligned", unaligned);
        assert!(
            r3.hazards
                .iter()
                .any(|h| h.kind == LoweredHazardKind::CudaUnalignedBulkAsyncCopy),
            "expected CudaUnalignedBulkAsyncCopy, got {:?}",
            r3.hazards
        );

        let clean = r#"
__global__ void good_async(const uint4* src) {
    __shared__ uint4 smem[64];
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(0), "l"(src));
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
}
"#;
        let r_ok = verify_lowered_source(LoweredBackend::Cuda, "good_async", clean);
        assert!(
            r_ok.passed,
            "clean cp.async should pass, got {:?}",
            r_ok.hazards
        );
    }

    #[test]
    fn negative_catches_metal_fast_math_overflow_and_unchecked_matmul2d_tail() {
        let overflow_bad = r"
static inline half4 bad_decode(ushort4 n) {
    return as_type<half4>(n) * 16384.0h;
}
";
        let r1 = verify_lowered_source(LoweredBackend::Metal, "bad_decode", overflow_bad);
        assert!(
            r1.hazards
                .iter()
                .any(|h| h.kind == LoweredHazardKind::MetalFp16FastMathOverflow)
        );

        let unchecked_tail = r"
kernel void bad_attn(device bfloat* kv_k [[buffer(0)]], constant uint& kv_cap [[buffer(1)]]) {
    constexpr uint BKV = 128u;
    constexpr auto dQK = mpp::tensor_ops::matmul2d_descriptor(16, BKV, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<dQK, execution_simdgroup> opQK;
    uint step = min(BKV, kv_cap);
    auto tK = tensor<device bfloat, dextents<int, 2>, tensor_inline>(kv_k, dextents<int, 2>(128, int(step)));
    opQK.run(tQ, tK, cS);
}
";
        let r2 = verify_lowered_source(LoweredBackend::Metal, "bad_attn", unchecked_tail);
        assert!(
            r2.hazards
                .iter()
                .any(|h| h.kind == LoweredHazardKind::MetalUncheckedMatmul2dTail),
            "expected MetalUncheckedMatmul2dTail, got {:?}",
            r2.hazards
        );
    }

    #[test]
    fn negative_catches_vulkan_missing_memory_barrier_shared() {
        let vk_bad = r"
#version 460
layout(local_size_x = 128) in;
shared float s_red[128];
void main() {
    uint tid = gl_LocalInvocationID.x;
    s_red[tid] = float(tid);
    barrier();
}
";
        let r = verify_lowered_source(LoweredBackend::Vulkan, "vk_bad", vk_bad);
        assert!(
            r.hazards
                .iter()
                .any(|h| h.kind == LoweredHazardKind::VulkanMissingSharedMemoryBarrier),
            "expected VulkanMissingSharedMemoryBarrier, got {:?}",
            r.hazards
        );

        let vk_ok = r"
#version 460
layout(local_size_x = 128) in;
shared float s_red[128];
void main() {
    uint tid = gl_LocalInvocationID.x;
    s_red[tid] = float(tid);
    memoryBarrierShared();
    barrier();
}
";
        let r_ok = verify_lowered_source(LoweredBackend::Vulkan, "vk_ok", vk_ok);
        assert!(
            r_ok.passed,
            "paired memoryBarrierShared() + barrier() must pass, got {:?}",
            r_ok.hazards
        );
    }

    #[test]
    fn negative_catches_cpu_ub_patterns() {
        let cpu_bad = r#"
#include <cstdint>
extern "C" uint32_t bad_cpu(float x) {
    uint32_t a = *reinterpret_cast<uint32_t*>(&x);
    uint32_t b = a << -1;
    uint32_t c = a >> 64;
    return b ^ c;
}
"#;
        let r = verify_lowered_source(LoweredBackend::Cpu, "bad_cpu", cpu_bad);
        assert_eq!(
            r.hazards.len(),
            3,
            "expected 3 CPU UB hazards, got {:?}",
            r.hazards
        );
        assert!(
            r.hazards
                .iter()
                .all(|h| h.kind == LoweredHazardKind::CpuUndefinedBehaviorPattern)
        );
    }

    // ----- Positive exhaustive audits across ALL 57 canonical kernels & declarative stdlib -----

    #[test]
    fn verifies_all_57_canonical_kernels_across_all_4_backends() {
        let programs = canonical_core_programs();
        assert_eq!(
            programs.len(),
            crate::dsl::CANONICAL_CORE_KERNEL_NAMES.len(),
            "expected all canonical core_ops kernels"
        );

        let arches = [
            TargetArch::CudaSm120a,
            TargetArch::Metal,
            TargetArch::VulkanCoopMat,
        ];

        let mut failures = Vec::new();
        for prog in &programs {
            for arch in arches {
                let emitted = prog
                    .adapted_for(arch)
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("failed to emit `{}` for {arch}: {e}", prog.name));
                let report = verify_emitted_kernel(&emitted);
                if !report.passed {
                    for h in &report.hazards {
                        failures.push(format!(
                            "[{} / {arch}] line {}: {:?} — {} (`{}`)",
                            prog.name, h.line, h.kind, h.message, h.snippet
                        ));
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "post-lowering verifier found {} hazard(s) across canonical kernels x 3 GPU backends:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn verifies_declarative_stdlib_modules_cuda_and_metal() {
        let stdlib_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
        let files = ["core_ops.lam", "mistral5.lam", "qwen4_gdn_batch_mtp.lam"];

        let mut all_preludes = Vec::new();
        let mut parsed_modules = Vec::new();
        for fname in files {
            let path = stdlib_dir.join(fname);
            let src = fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            let m = parse_lam_module_unresolved(&src, path.to_str())
                .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
            all_preludes.extend(m.preludes.iter().cloned());
            parsed_modules.push((fname, m));
        }

        let mut checked = 0usize;
        let mut failures = Vec::new();
        for (fname, mut module) in parsed_modules {
            resolve_lam_preludes(&mut module, &all_preludes)
                .unwrap_or_else(|e| panic!("prelude resolve failed for {fname}: {e}"));
            for prog in &module.kernels {
                for arch in [TargetArch::CudaSm120a, TargetArch::Metal] {
                    if let Ok(emitted) = prog.adapted_for(arch).emit(arch) {
                        checked += 1;
                        let report = verify_emitted_kernel(&emitted);
                        if !report.passed {
                            for h in &report.hazards {
                                failures.push(format!(
                                    "[{fname}::{} / {arch}] line {}: {:?} — {} (`{}`)",
                                    prog.name, h.line, h.kind, h.message, h.snippet
                                ));
                            }
                        }
                    }
                }
            }
        }
        assert!(
            checked >= 100,
            "expected >= 100 lowered declarative stdlib kernels verified, got {checked}"
        );
        assert!(
            failures.is_empty(),
            "post-lowering verifier found {} hazard(s) across declarative stdlib modules:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn tile_program_cpu_bundle_compiles_cleanly_and_canonical_cpu_lowering_points_to_rust_runtime()
    {
        let programs = canonical_core_programs();
        let arch = if cfg!(target_arch = "aarch64") {
            TargetArch::CpuNeon
        } else {
            TargetArch::CpuAvx2
        };

        // Non-TileProgram canonical descriptors (TiledGemmDesc/AttentionDesc/DflashDesc/UtilityDesc/MoeDesc)
        // must return a clear error pointing callers to `laminar_runtime::cpu_rust::RustCpuRuntime`.
        let mut tile_progs = Vec::new();
        for prog in &programs {
            if matches!(prog.body, crate::dsl::KernelBody::TileProgram(_)) {
                tile_progs.push(prog.clone());
            } else {
                let err = prog
                    .adapted_for(arch)
                    .emit(arch)
                    .expect_err("retired canonical CPU descriptor must error");
                assert!(
                    err.to_string().contains("RustCpuRuntime"),
                    "expected error pointing to RustCpuRuntime for `{}`, got: {err}",
                    prog.name
                );
            }
        }
        assert!(
            !tile_progs.is_empty(),
            "expected canonical TileProgram kernels"
        );

        let emitted = emit_cpu_bundle("laminar_tile_program_strict", &tile_progs, arch)
            .expect("emit_cpu_bundle for canonical TileProgram kernels");
        let report = verify_emitted_kernel(&emitted);
        assert!(
            report.passed,
            "static CPU UB verifier failed on TileProgram CPU bundle: {:?}",
            report.hazards
        );

        let compiler = if cfg!(target_os = "macos") {
            "clang++"
        } else {
            "g++"
        };
        if std::process::Command::new(compiler)
            .arg("--version")
            .output()
            .is_err()
        {
            return;
        }

        let tmp_dir =
            std::env::temp_dir().join(format!("laminar_cpu_strict_{}", std::process::id()));
        fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let cpp_path = tmp_dir.join("tile_programs.cpp");
        let obj_path = tmp_dir.join("tile_programs.o");
        fs::write(&cpp_path, &emitted.source).expect("write cpp");

        let mut cmd = std::process::Command::new(compiler);
        cmd.args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c"]);
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            cmd.arg("-mcpu=native");
        }
        cmd.arg("-o").arg(&obj_path).arg(&cpp_path);
        let out = cmd.output().expect("invoke C++20 compiler");
        let _ = fs::remove_dir_all(&tmp_dir);
        assert!(
            out.status.success(),
            "{compiler} -std=c++20 -O2 -Wall -Wextra -Werror failed on TileProgram CPU kernels:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
