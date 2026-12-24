//! Thin CUDA C++ backend printer for [`crate::dsl::block_ir::BlockKernel`].
//!
//! Prints verified `BlockIr` kernels directly to zero-spill CUDA C++ (`sm_89` / `sm_120a`)
//! using [`crate::dsl::abi::KernelAbi`] and Pass-2-synthesized barrier metadata.

use std::{collections::BTreeMap, fmt::Write as _};

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp,
        CopyTileOp, ForStep, FragStoreOp, LaneStmt, MemSpace, MmaAccumOp, MmaTailGuard, MmaTileOp,
        PdlOp, ScalarType, SwizzleMode, SyncOp, SyncScope, TileMmaCompute, VecLoadStore,
    },
    spec::ArgRole,
};

/// Emits a verified [`BlockKernel`] as an `extern "C" __global__` CUDA C++ kernel into `out`.
///
/// Returns `kernel.launch.default_grid`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits CUDA signature, shared declarations with static LUT init, and kernel body."
)]
pub fn emit_block_kernel_cuda(
    out: &mut String,
    kernel: &BlockKernel,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let mut var_types = BTreeMap::new();
    let mut sig_params = Vec::with_capacity(kernel.abi.params.len());
    for param in &kernel.abi.params {
        match param {
            KernelAbiParam::Buffer(arg) => {
                let c_ty = arg.encoding.cuda_storage_type();
                let const_q = if arg.read_only { "const " } else { "" };
                let restrict_q = if arg.role.allows_cuda_restrict(pdl_enabled)
                    || (arg.role == ArgRole::Output && !arg.read_only)
                {
                    " __restrict__"
                } else {
                    ""
                };
                sig_params.push(format!(
                    "{const_q}{c_ty}*{restrict_q} {}",
                    cuda_safe_ident(&arg.name)
                ));
            }
            KernelAbiParam::Scalar(s) => {
                var_types.insert(s.name.clone(), ScalarType::from_quant_encoding(s.encoding));
                sig_params.push(format!("{} {}", s.c_type(), cuda_safe_ident(&s.name)));
            }
        }
    }

    let threads = kernel.launch.block_dim[0].max(32);
    let cluster_attr = if !is_sm89 && kernel.launch.cluster_size > 1 {
        if kernel.launch.cluster_size > 8 {
            format!("SIPHON_CLUSTER16_DIMS({}) ", kernel.launch.cluster_size)
        } else {
            format!("SIPHON_CLUSTER_DIMS({}) ", kernel.launch.cluster_size)
        }
    } else {
        String::new()
    };
    let launch_bounds = if kernel.launch.min_blocks_per_sm > 0 {
        format!(
            "__launch_bounds__({threads}, {})",
            kernel.launch.min_blocks_per_sm
        )
    } else {
        format!("__launch_bounds__({threads})")
    };

    let _ = writeln!(
        out,
        "\n// Lowered via Laminar BlockIr (4-pass verified)\n\
         extern \"C\" __global__ {cluster_attr}{launch_bounds} void {}(\n    {}\n) {{",
        kernel.name,
        sig_params.join(",\n    ")
    );

    let mut has_shared_inits = false;
    for alloc in &kernel.shared_allocs {
        let ty = cuda_scalar_type(alloc.elem_ty);
        let sname = cuda_safe_ident(&alloc.name);
        let _ = writeln!(out, "    __shared__ {ty} {sname}[{}];", alloc.count);
        if alloc.init_values.is_some() {
            has_shared_inits = true;
        }
    }
    if has_shared_inits {
        let _ = writeln!(
            out,
            "    {{\n        const uint32_t _lam_tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             \x20       const uint32_t _lam_nt = blockDim.x * blockDim.y * blockDim.z;"
        );
        for alloc in &kernel.shared_allocs {
            if let Some(vals) = &alloc.init_values {
                let sname = cuda_safe_ident(&alloc.name);
                let lits: Vec<String> = vals.iter().map(|&v| format!("{v:.9}f")).collect();
                let assign = match alloc.elem_ty {
                    ScalarType::F16 => format!("__float2half_rn(_lam_init_{sname}[_lam_i])"),
                    ScalarType::Bf16 => format!("__float2bfloat16(_lam_init_{sname}[_lam_i])"),
                    ScalarType::F32 => format!("_lam_init_{sname}[_lam_i]"),
                    other => format!(
                        "static_cast<{}>(_lam_init_{sname}[_lam_i])",
                        cuda_scalar_type(other)
                    ),
                };
                let _ = writeln!(
                    out,
                    "        static constexpr float _lam_init_{sname}[{}] = {{ {} }};\n\
                     \x20       for (uint32_t _lam_i = _lam_tid; _lam_i < {}u; _lam_i += _lam_nt) {{\n\
                     \x20           {sname}[_lam_i] = {assign};\n\
                     \x20       }}",
                    vals.len(),
                    lits.join(", "),
                    vals.len()
                );
            }
        }
        let _ = writeln!(out, "        __syncthreads();\n    }}");
    }
    if block_stmts_has_block_reduce(&kernel.body) {
        let _ = writeln!(out, "    __shared__ float _laminar_br_out;");
    }

    let block_threads = kernel.launch.block_dim[0].max(1)
        * kernel.launch.block_dim[1].max(1)
        * kernel.launch.block_dim[2].max(1);
    let mut ctx = CudaPrinter {
        var_types,
        frag_info: BTreeMap::new(),
        reduce_id: 0,
        pdl_enabled,
        block_threads,
    };
    ctx.emit_block_stmts(out, &kernel.body, 1);

    let _ = writeln!(out, "}}");
    kernel.launch.default_grid
}

struct CudaPrinter {
    var_types: BTreeMap<String, ScalarType>,
    /// `(rows, cols, elem_ty, use_mma_layout, use_2x2_warp_tiling)`
    frag_info: BTreeMap<String, (u8, u8, ScalarType, bool, bool)>,
    reduce_id: usize,
    pdl_enabled: bool,
    block_threads: u32,
}

fn block_stmts_has_block_reduce(stmts: &[BlockStmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        BlockStmt::BlockReduce { .. } => true,
        BlockStmt::UniformIf {
            then_body,
            else_body,
            ..
        } => block_stmts_has_block_reduce(then_body) || block_stmts_has_block_reduce(else_body),
        BlockStmt::UniformFor { body, .. } => block_stmts_has_block_reduce(body),
        _ => false,
    })
}

impl CudaPrinter {
    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every BlockStmt variant to CUDA C++."
    )]
    fn emit_block_stmts(&mut self, out: &mut String, stmts: &[BlockStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            match stmt {
                BlockStmt::Let { name, ty, expr } => {
                    if let BlockType::Scalar(st) = ty {
                        self.var_types.insert(name.clone(), *st);
                    }
                    let cty = cuda_block_type(*ty);
                    let sname = cuda_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{cty} {sname} = {rhs};");
                }
                BlockStmt::LocalArray { name, elem_ty, len } => {
                    let cty = cuda_scalar_type(*elem_ty);
                    let sname = cuda_safe_ident(name);
                    let _ = writeln!(out, "{pad}{cty} {sname}[{len}];");
                }
                BlockStmt::Assign { name, expr } => {
                    let sname = cuda_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{sname} = {rhs};");
                }
                BlockStmt::Store {
                    buf, index, value, ..
                } => {
                    let sbuf = cuda_safe_ident(buf);
                    let idx = self.emit_expr(index);
                    let val = self.emit_expr(value);
                    let _ = writeln!(out, "{pad}{sbuf}[{idx}] = {val};");
                }
                BlockStmt::AtomicRmw {
                    dst,
                    buf,
                    elem_ty,
                    index,
                    value,
                    op,
                    ..
                } => {
                    self.emit_atomic_rmw(
                        out,
                        dst.as_deref(),
                        buf,
                        *elem_ty,
                        index,
                        value,
                        *op,
                        &pad,
                    );
                }
                BlockStmt::VecStore(vs) => {
                    self.emit_vec_store(out, vs, &pad);
                }
                BlockStmt::UniformEarlyReturn { cond } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) return;");
                }
                BlockStmt::UniformIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_block_stmts(out, then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_block_stmts(out, else_body, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::UniformFor {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    unroll,
                    body,
                } => {
                    self.var_types.insert(var.clone(), *ty);
                    let cty = cuda_scalar_type(*ty);
                    let svar = cuda_safe_ident(var);
                    let s = self.emit_expr(start);
                    let e = self.emit_expr(end);
                    if let Some(u) = unroll {
                        if *u == 0 {
                            let _ = writeln!(out, "{pad}#pragma unroll");
                        } else {
                            let _ = writeln!(out, "{pad}#pragma unroll {u}");
                        }
                    }
                    match step {
                        ForStep::Add(st) => {
                            let st_s = self.emit_expr(st);
                            let _ = writeln!(
                                out,
                                "{pad}for ({cty} {svar} = {s}; {svar} < {e}; {svar} += {st_s}) {{"
                            );
                        }
                        ForStep::Shr(shift) => {
                            let _ = writeln!(
                                out,
                                "{pad}for ({cty} {svar} = {s}; {svar} > {e}; {svar} >>= {shift}u) {{"
                            );
                        }
                    }
                    self.emit_block_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::LanePredicated { cond, body } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::LaneIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_lane_stmts(out, then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_lane_stmts(out, else_body, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::LaneFor {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    unroll,
                    body,
                } => {
                    self.var_types.insert(var.clone(), *ty);
                    let cty = cuda_scalar_type(*ty);
                    let svar = cuda_safe_ident(var);
                    let s = self.emit_expr(start);
                    let e = self.emit_expr(end);
                    if let Some(u) = unroll {
                        if *u == 0 {
                            let _ = writeln!(out, "{pad}#pragma unroll");
                        } else {
                            let _ = writeln!(out, "{pad}#pragma unroll {u}");
                        }
                    }
                    match step {
                        ForStep::Add(st) => {
                            let st_s = self.emit_expr(st);
                            let _ = writeln!(
                                out,
                                "{pad}for ({cty} {svar} = {s}; {svar} < {e}; {svar} += {st_s}) {{"
                            );
                        }
                        ForStep::Shr(shift) => {
                            let _ = writeln!(
                                out,
                                "{pad}for ({cty} {svar} = {s}; {svar} > {e}; {svar} >>= {shift}u) {{"
                            );
                        }
                    }
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::Sync(op) => {
                    emit_cuda_sync(out, op, &pad);
                }
                BlockStmt::BlockReduce {
                    dst,
                    op,
                    value,
                    scratch,
                    width,
                    trailing_barrier,
                } => {
                    self.var_types.insert(dst.clone(), ScalarType::F32);
                    let sdst = cuda_safe_ident(dst);
                    let sscr = cuda_safe_ident(scratch);
                    let val = self.emit_expr(value);
                    let rid = self.reduce_id;
                    self.reduce_id += 1;
                    let warps = (*width).max(32).div_ceil(32);
                    let init_lit = match op {
                        BlockReduceOp::Sum => "0.0f",
                        BlockReduceOp::Max => "-3.402823466e38f",
                        BlockReduceOp::Min => "3.402823466e38f",
                    };
                    let warp_fn = match op {
                        BlockReduceOp::Sum => format!("siphon_dsl::warp_sum_f32(_rv_{rid})"),
                        BlockReduceOp::Max => format!("siphon_dsl::warp_max_f32(_rv_{rid})"),
                        BlockReduceOp::Min => format!(
                            "([&](float _v) {{ for (int _o = 16; _o > 0; _o >>= 1) _v = fminf(_v, __shfl_xor_sync(0xffffffffu, _v, _o)); return _v; }})(_rv_{rid})"
                        ),
                    };
                    let combine = |acc: &str, item: &str| match op {
                        BlockReduceOp::Sum => format!("{acc} += {item}"),
                        BlockReduceOp::Max => format!("{acc} = fmaxf({acc}, {item})"),
                        BlockReduceOp::Min => format!("{acc} = fminf({acc}, {item})"),
                    };
                    let comb = combine(&format!("_rtot_{rid}"), &format!("{sscr}[_rw_{rid}]"));
                    let _ = writeln!(out, "{pad}float _rv_{rid} = {val};");
                    let _ = writeln!(out, "{pad}_rv_{rid} = {warp_fn};");
                    let _ = writeln!(
                        out,
                        "{pad}if ((threadIdx.x & 31u) == 0u) {sscr}[threadIdx.x >> 5u] = _rv_{rid};"
                    );
                    let _ = writeln!(out, "{pad}__syncthreads();");
                    let _ = writeln!(out, "{pad}if (threadIdx.x == 0u) {{");
                    let _ = writeln!(out, "{pad}    float _rtot_{rid} = {init_lit};");
                    let _ = writeln!(
                        out,
                        "{pad}    #pragma unroll\n{pad}    for (uint32_t _rw_{rid} = 0u; _rw_{rid} < {warps}u; ++_rw_{rid}) {comb};"
                    );
                    let _ = writeln!(out, "{pad}    _laminar_br_out = _rtot_{rid};");
                    let _ = writeln!(out, "{pad}}}");
                    let _ = writeln!(out, "{pad}__syncthreads();");
                    let _ = writeln!(out, "{pad}float {sdst} = _laminar_br_out;");
                    if *trailing_barrier {
                        let _ = writeln!(out, "{pad}__syncthreads();");
                    }
                }
                BlockStmt::AsyncCopy(op) => match op {
                    AsyncCopyOp::Copy {
                        dst_shared,
                        dst_index,
                        src_global,
                        src_index,
                        bytes,
                        ..
                    } => {
                        let sd = cuda_safe_ident(dst_shared);
                        let sg = cuda_safe_ident(src_global);
                        let di = self.emit_expr(dst_index);
                        let si = self.emit_expr(src_index);
                        if *bytes == 16 {
                            let _ = writeln!(
                                out,
                                "{pad}siphon_dsl::cp_async16_cg(&{sd}[{di}], &{sg}[{si}]);"
                            );
                        } else {
                            let _ = writeln!(
                                out,
                                "{pad}asm volatile(\"cp.async.ca.shared.global [%0], [%1], {bytes};\\n\" :: \"r\"(static_cast<uint32_t>(__cvta_generic_to_shared(&{sd}[{di}]))), \"l\"(&{sg}[{si}]));"
                            );
                        }
                    }
                    AsyncCopyOp::CommitGroup => {
                        let _ = writeln!(out, "{pad}asm volatile(\"cp.async.commit_group;\\n\");");
                    }
                    AsyncCopyOp::WaitGroup { pending } => {
                        let _ = writeln!(
                            out,
                            "{pad}asm volatile(\"cp.async.wait_group {pending};\\n\");"
                        );
                    }
                },
                BlockStmt::MmaTile(mma) => match &mma.tail_guard {
                    MmaTailGuard::StaticallyFull => {
                        let _ = writeln!(
                            out,
                            "{pad}// MmaTile `{}` fast path ({}x{}x{}, A={}, B={})",
                            mma.label, mma.m, mma.n, mma.k, mma.a_buf, mma.b_buf
                        );
                        if let Some(comp) = &mma.compute {
                            self.emit_tile_mma_compute(out, mma, comp, indent);
                        }
                        if !mma.fast_body.is_empty() {
                            self.emit_block_stmts(out, &mma.fast_body, indent);
                        }
                    }
                    MmaTailGuard::UniformGuarded {
                        guard_cond,
                        tail_fallback,
                    } => {
                        let g = self.emit_expr(guard_cond);
                        let _ = writeln!(out, "{pad}if ({g}) {{");
                        let inner_pad = "    ".repeat(indent + 1);
                        let _ = writeln!(
                            out,
                            "{inner_pad}// MmaTile `{}` fast path ({}x{}x{}, A={}, B={})",
                            mma.label, mma.m, mma.n, mma.k, mma.a_buf, mma.b_buf
                        );
                        if let Some(comp) = &mma.compute {
                            self.emit_tile_mma_compute(out, mma, comp, indent + 1);
                        }
                        if !mma.fast_body.is_empty() {
                            self.emit_block_stmts(out, &mma.fast_body, indent + 1);
                        }
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_block_stmts(out, tail_fallback, indent + 1);
                        let _ = writeln!(out, "{pad}}}");
                    }
                },
                BlockStmt::CopyTile(ct) => {
                    self.emit_copy_tile(out, ct, indent);
                }
                BlockStmt::FragZero {
                    name,
                    rows,
                    cols,
                    elem_ty,
                } => {
                    self.emit_frag_zero(out, name, *rows, *cols, *elem_ty, indent);
                }
                BlockStmt::MmaAccum(ma) => {
                    self.emit_mma_accum(out, ma, indent);
                }
                BlockStmt::FragStore(fs) => {
                    self.emit_frag_store(out, fs, indent);
                }
                BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                    let _ = writeln!(out, "{pad}// [unreachable: comptime specialized by Pass 0]");
                }
                BlockStmt::Pdl(PdlOp::Wait) => {
                    if self.pdl_enabled {
                        let _ = writeln!(out, "{pad}siphon_dsl::pdl_wait();");
                    }
                }
                BlockStmt::Pdl(PdlOp::Trigger) => {
                    if self.pdl_enabled {
                        let _ = writeln!(out, "{pad}siphon_dsl::pdl_trigger();");
                    }
                }
                BlockStmt::Comment(c) => {
                    let _ = writeln!(out, "{pad}// {c}");
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every LaneStmt variant to CUDA C++."
    )]
    fn emit_lane_stmts(&mut self, out: &mut String, stmts: &[LaneStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            match stmt {
                LaneStmt::Let { name, ty, expr } => {
                    if let BlockType::Scalar(st) = ty {
                        self.var_types.insert(name.clone(), *st);
                    }
                    let cty = cuda_block_type(*ty);
                    let sname = cuda_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{cty} {sname} = {rhs};");
                }
                LaneStmt::LocalArray { name, elem_ty, len } => {
                    let cty = cuda_scalar_type(*elem_ty);
                    let sname = cuda_safe_ident(name);
                    let _ = writeln!(out, "{pad}{cty} {sname}[{len}];");
                }
                LaneStmt::Assign { name, expr } => {
                    let sname = cuda_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{sname} = {rhs};");
                }
                LaneStmt::Store {
                    buf, index, value, ..
                } => {
                    let sbuf = cuda_safe_ident(buf);
                    let idx = self.emit_expr(index);
                    let val = self.emit_expr(value);
                    let _ = writeln!(out, "{pad}{sbuf}[{idx}] = {val};");
                }
                LaneStmt::AtomicRmw {
                    dst,
                    buf,
                    elem_ty,
                    index,
                    value,
                    op,
                    ..
                } => {
                    self.emit_atomic_rmw(
                        out,
                        dst.as_deref(),
                        buf,
                        *elem_ty,
                        index,
                        value,
                        *op,
                        &pad,
                    );
                }
                LaneStmt::VecStore(vs) => {
                    self.emit_vec_store(out, vs, &pad);
                }
                LaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_lane_stmts(out, then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_lane_stmts(out, else_body, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
                LaneStmt::For {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    unroll,
                    body,
                } => {
                    self.var_types.insert(var.clone(), *ty);
                    let cty = cuda_scalar_type(*ty);
                    let svar = cuda_safe_ident(var);
                    let s = self.emit_expr(start);
                    let e = self.emit_expr(end);
                    if let Some(u) = unroll {
                        if *u == 0 {
                            let _ = writeln!(out, "{pad}#pragma unroll");
                        } else {
                            let _ = writeln!(out, "{pad}#pragma unroll {u}");
                        }
                    }
                    match step {
                        ForStep::Add(st) => {
                            let st_s = self.emit_expr(st);
                            let _ = writeln!(
                                out,
                                "{pad}for ({cty} {svar} = {s}; {svar} < {e}; {svar} += {st_s}) {{"
                            );
                        }
                        ForStep::Shr(shift) => {
                            let _ = writeln!(
                                out,
                                "{pad}for ({cty} {svar} = {s}; {svar} > {e}; {svar} >>= {shift}u) {{"
                            );
                        }
                    }
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                    let _ = writeln!(out, "{pad}// [unreachable: comptime specialized by Pass 0]");
                }
                LaneStmt::Comment(c) => {
                    let _ = writeln!(out, "{pad}// {c}");
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits CUDA cooperative tiled FMA for both SharedTile and direct device destinations."
    )]
    fn emit_tile_mma_compute(
        &self,
        out: &mut String,
        mma: &MmaTileOp,
        comp: &TileMmaCompute,
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let a_buf = cuda_safe_ident(&mma.a_buf);
        let b_buf = cuda_safe_ident(&mma.b_buf);
        let c_buf = cuda_safe_ident(&comp.c_shared);
        let lda = self.emit_expr(&comp.lda);
        let ldb = self.emit_expr(&comp.ldb);
        let a_off = self.emit_expr(&comp.a_offset);
        let b_off = self.emit_expr(&comp.b_offset);
        let mv = self.emit_expr(&comp.m_valid);
        let nv = self.emit_expr(&comp.n_valid);
        let m = mma.m;
        let n = mma.n;
        let k = mma.k;
        let a_read = |expr: &str| match comp.a_ty {
            ScalarType::F16 => format!("__half2float({expr})"),
            ScalarType::Bf16 => format!("__bfloat162float({expr})"),
            _ => format!("static_cast<float>({expr})"),
        };
        let b_read = |expr: &str| match comp.b_ty {
            ScalarType::F16 => format!("__half2float({expr})"),
            ScalarType::Bf16 => format!("__bfloat162float({expr})"),
            _ => format!("static_cast<float>({expr})"),
        };
        let a_elem = a_read(&format!(
            "{a_buf}[_a_off + static_cast<size_t>(_r) * static_cast<size_t>(_lda) + static_cast<size_t>(_kk)]"
        ));
        let b_idx = if comp.transpose_b {
            "_b_off + static_cast<size_t>(_c) * static_cast<size_t>(_ldb) + static_cast<size_t>(_kk)"
        } else {
            "_b_off + static_cast<size_t>(_kk) * static_cast<size_t>(_ldb) + static_cast<size_t>(_c)"
        };
        let b_elem = b_read(&format!("{b_buf}[{b_idx}]"));
        let init_acc = if comp.zero_init_c {
            "0.0f".to_owned()
        } else {
            format!("{c_buf}[_mn]")
        };
        let oob_else = if comp.zero_init_c {
            format!(" else {{ {c_buf}[_mn] = 0.0f; }}")
        } else {
            String::new()
        };
        let mn_total = m * n;
        let _ = writeln!(
            out,
            "{pad}{{\n\
             {pad1}const uint32_t _lda = static_cast<uint32_t>({lda});\n\
             {pad1}const uint32_t _ldb = static_cast<uint32_t>({ldb});\n\
             {pad1}const size_t _a_off = static_cast<size_t>({a_off});\n\
             {pad1}const size_t _b_off = static_cast<size_t>({b_off});\n\
             {pad1}const uint32_t _mv = min(static_cast<uint32_t>({mv}), {m}u);\n\
             {pad1}const uint32_t _nv = min(static_cast<uint32_t>({nv}), {n}u);"
        );
        let (init_acc, store_stmt, oob_else) = if let Some(d) = &comp.direct_dst {
            let ldc = self.emit_expr(&d.ldc);
            let c_off = self.emit_expr(&d.c_offset);
            let _ = writeln!(
                out,
                "{pad1}const uint32_t _ldc = static_cast<uint32_t>({ldc});"
            );
            let _ = writeln!(
                out,
                "{pad1}const size_t _c_off = static_cast<size_t>({c_off});"
            );
            let d_buf = cuda_safe_ident(&d.dst_buf);
            let di = "_c_off + static_cast<size_t>(_r) * static_cast<size_t>(_ldc) + static_cast<size_t>(_c)";
            let init = if d.add_inplace {
                match d.dst_ty {
                    ScalarType::F16 => format!("__half2float({d_buf}[{di}])"),
                    ScalarType::Bf16 => format!("__bfloat162float({d_buf}[{di}])"),
                    _ => format!("static_cast<float>({d_buf}[{di}])"),
                }
            } else {
                "0.0f".to_owned()
            };
            let store = match d.dst_ty {
                ScalarType::F16 => format!("{d_buf}[{di}] = __float2half_rn(_acc);"),
                ScalarType::Bf16 => format!("{d_buf}[{di}] = __float2bfloat16(_acc);"),
                _ => format!("{d_buf}[{di}] = _acc;"),
            };
            (init, store, String::new())
        } else {
            (init_acc, format!("{c_buf}[_mn] = _acc;"), oob_else)
        };
        let can_ptx_mma = ((comp.a_ty == ScalarType::Bf16 && comp.b_ty == ScalarType::Bf16)
            || (comp.a_ty == ScalarType::F16 && comp.b_ty == ScalarType::F16))
            && m > 0
            && n > 0
            && k > 0
            && m.is_multiple_of(16)
            && n.is_multiple_of(16)
            && k.is_multiple_of(16)
            && self.block_threads >= 32
            && self.block_threads.is_multiple_of(32);

        if can_ptx_mma {
            let ptx_ty = if comp.a_ty == ScalarType::F16 {
                "f16"
            } else {
                "bf16"
            };
            let tiles_m = m / 16;
            let tiles_n = n / 16;
            let total_tiles = tiles_m * tiles_n;
            let b_elem_expr = |col_var: &str, k_var: &str| {
                if comp.transpose_b {
                    format!(
                        "_b_u16[_b_off + static_cast<size_t>({col_var}) * static_cast<size_t>(_ldb) + static_cast<size_t>({k_var})]"
                    )
                } else {
                    format!(
                        "_b_u16[_b_off + static_cast<size_t>({k_var}) * static_cast<size_t>(_ldb) + static_cast<size_t>({col_var})]"
                    )
                }
            };
            let left_k0 = b_elem_expr("_bl", "_k0");
            let left_k1 = b_elem_expr("_bl", "_k1");
            let left_k2 = b_elem_expr("_bl", "_k2");
            let left_k3 = b_elem_expr("_bl", "_k3");
            let right_k0 = b_elem_expr("_br", "_k0");
            let right_k1 = b_elem_expr("_br", "_k1");
            let right_k2 = b_elem_expr("_br", "_k2");
            let right_k3 = b_elem_expr("_br", "_k3");

            let coords = [
                ("_c0[0]", "_r0", "_cl0"),
                ("_c0[1]", "_r0", "_cl1"),
                ("_c0[2]", "_r1", "_cl0"),
                ("_c0[3]", "_r1", "_cl1"),
                ("_c1[0]", "_r0", "_cr0"),
                ("_c1[1]", "_r0", "_cr1"),
                ("_c1[2]", "_r1", "_cr0"),
                ("_c1[3]", "_r1", "_cr1"),
            ];
            let mut mma_load_c = String::new();
            let mut mma_store_c = String::new();
            if let Some(d) = &comp.direct_dst {
                let d_buf = cuda_safe_ident(&d.dst_buf);
                for (acc_ref, rv, cv) in coords {
                    let di = format!(
                        "_c_off + static_cast<size_t>({rv}) * static_cast<size_t>(_ldc) + static_cast<size_t>({cv})"
                    );
                    if d.add_inplace {
                        let rd = match d.dst_ty {
                            ScalarType::F16 => format!("__half2float({d_buf}[{di}])"),
                            ScalarType::Bf16 => format!("__bfloat162float({d_buf}[{di}])"),
                            _ => format!("static_cast<float>({d_buf}[{di}])"),
                        };
                        let _ = writeln!(
                            mma_load_c,
                            "{pad1}    if ({rv} < _mv && {cv} < _nv) {acc_ref} = {rd};"
                        );
                    }
                    let wr = match d.dst_ty {
                        ScalarType::F16 => format!("{d_buf}[{di}] = __float2half_rn({acc_ref});"),
                        ScalarType::Bf16 => {
                            format!("{d_buf}[{di}] = __float2bfloat16({acc_ref});")
                        }
                        _ => format!("{d_buf}[{di}] = {acc_ref};"),
                    };
                    let _ = writeln!(mma_store_c, "{pad1}    if ({rv} < _mv && {cv} < _nv) {wr}");
                }
            } else {
                for (acc_ref, rv, cv) in coords {
                    let ci = format!("{rv} * {n}u + {cv}");
                    if !comp.zero_init_c {
                        let _ = writeln!(
                            mma_load_c,
                            "{pad1}    if ({rv} < _mv && {cv} < _nv) {acc_ref} = {c_buf}[{ci}];"
                        );
                    }
                    if comp.zero_init_c {
                        let _ = writeln!(
                            mma_store_c,
                            "{pad1}    if ({rv} < _mv && {cv} < _nv) {{ {c_buf}[{ci}] = {acc_ref}; }} else {{ {c_buf}[{ci}] = 0.0f; }}"
                        );
                    } else {
                        let _ = writeln!(
                            mma_store_c,
                            "{pad1}    if ({rv} < _mv && {cv} < _nv) {c_buf}[{ci}] = {acc_ref};"
                        );
                    }
                }
            }

            let _ = writeln!(
                out,
                "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n\
                 {pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
                 {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
                 {pad1}const uint32_t _warp = _tid >> 5u;\n\
                 {pad1}const uint32_t _lane = _tid & 31u;\n\
                 {pad1}const uint32_t _nw = _nt >> 5u;\n\
                 {pad1}const uint32_t _gid = _lane >> 2u;\n\
                 {pad1}const uint32_t _t4 = _lane & 3u;\n\
                 {pad1}const uint16_t* _a_u16 = reinterpret_cast<const uint16_t*>({a_buf});\n\
                 {pad1}const uint16_t* _b_u16 = reinterpret_cast<const uint16_t*>({b_buf});\n\
                 {pad1}for (uint32_t _tile = _warp; _tile < {total_tiles}u; _tile += _nw) {{\n\
                 {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u;\n\
                 {pad1}    const uint32_t _tn = (_tile % {tiles_n}u) * 16u;\n\
                 {pad1}    const uint32_t _r0 = _tm + _gid;\n\
                 {pad1}    const uint32_t _r1 = _tm + 8u + _gid;\n\
                 {pad1}    const uint32_t _cl0 = _tn + _t4 * 2u;\n\
                 {pad1}    const uint32_t _cl1 = _cl0 + 1u;\n\
                 {pad1}    const uint32_t _cr0 = _tn + 8u + _t4 * 2u;\n\
                 {pad1}    const uint32_t _cr1 = _cr0 + 1u;\n\
                 {pad1}    const uint32_t _bl = _tn + _gid;\n\
                 {pad1}    const uint32_t _br = _tn + 8u + _gid;\n\
                 {pad1}    float _c0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 {pad1}    float _c1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 {mma_load_c}\
                 {pad1}    #pragma unroll\n\
                 {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 16u) {{\n\
                 {pad1}        const uint32_t _k0 = _ks + _t4 * 2u;\n\
                 {pad1}        const uint32_t _k1 = _k0 + 1u;\n\
                 {pad1}        const uint32_t _k2 = _ks + 8u + _t4 * 2u;\n\
                 {pad1}        const uint32_t _k3 = _k2 + 1u;\n\
                 {pad1}        uint32_t _a0 = 0u, _a1 = 0u, _a2 = 0u, _a3 = 0u;\n\
                 {pad1}        if (_r0 < _mv) {{\n\
                 {pad1}            const size_t _ar0 = _a_off + static_cast<size_t>(_r0) * static_cast<size_t>(_lda);\n\
                 {pad1}            _a0 = static_cast<uint32_t>(_a_u16[_ar0 + _k0]) | (static_cast<uint32_t>(_a_u16[_ar0 + _k1]) << 16u);\n\
                 {pad1}            _a2 = static_cast<uint32_t>(_a_u16[_ar0 + _k2]) | (static_cast<uint32_t>(_a_u16[_ar0 + _k3]) << 16u);\n\
                 {pad1}        }}\n\
                 {pad1}        if (_r1 < _mv) {{\n\
                 {pad1}            const size_t _ar1 = _a_off + static_cast<size_t>(_r1) * static_cast<size_t>(_lda);\n\
                 {pad1}            _a1 = static_cast<uint32_t>(_a_u16[_ar1 + _k0]) | (static_cast<uint32_t>(_a_u16[_ar1 + _k1]) << 16u);\n\
                 {pad1}            _a3 = static_cast<uint32_t>(_a_u16[_ar1 + _k2]) | (static_cast<uint32_t>(_a_u16[_ar1 + _k3]) << 16u);\n\
                 {pad1}        }}\n\
                 {pad1}        uint32_t _b0 = 0u, _b1 = 0u;\n\
                 {pad1}        if (_bl < _nv) {{\n\
                 {pad1}            _b0 = static_cast<uint32_t>({left_k0}) | (static_cast<uint32_t>({left_k1}) << 16u);\n\
                 {pad1}            _b1 = static_cast<uint32_t>({left_k2}) | (static_cast<uint32_t>({left_k3}) << 16u);\n\
                 {pad1}        }}\n\
                 {pad1}        asm volatile(\n\
                 {pad1}            \"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                 {pad1}            : \"+f\"(_c0[0]), \"+f\"(_c0[1]), \"+f\"(_c0[2]), \"+f\"(_c0[3])\n\
                 {pad1}            : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_b0), \"r\"(_b1));\n\
                 {pad1}        _b0 = 0u; _b1 = 0u;\n\
                 {pad1}        if (_br < _nv) {{\n\
                 {pad1}            _b0 = static_cast<uint32_t>({right_k0}) | (static_cast<uint32_t>({right_k1}) << 16u);\n\
                 {pad1}            _b1 = static_cast<uint32_t>({right_k2}) | (static_cast<uint32_t>({right_k3}) << 16u);\n\
                 {pad1}        }}\n\
                 {pad1}        asm volatile(\n\
                 {pad1}            \"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                 {pad1}            : \"+f\"(_c1[0]), \"+f\"(_c1[1]), \"+f\"(_c1[2]), \"+f\"(_c1[3])\n\
                 {pad1}            : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_b0), \"r\"(_b1));\n\
                 {pad1}    }}\n\
                 {mma_store_c}\
                 {pad1}}}\n\
                 #else\n\
                 {pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
                 {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
                 {pad1}for (uint32_t _mn = _tid; _mn < {mn_total}u; _mn += _nt) {{\n\
                 {pad1}    uint32_t _r = _mn / {n}u;\n\
                 {pad1}    uint32_t _c = _mn % {n}u;\n\
                 {pad1}    if (_r < _mv && _c < _nv) {{\n\
                 {pad1}        float _acc = {init_acc};\n\
                 {pad1}        for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
                 {pad1}            _acc = fmaf({a_elem}, {b_elem}, _acc);\n\
                 {pad1}        }}\n\
                 {pad1}        {store_stmt}\n\
                 {pad1}    }}{oob_else}\n\
                 {pad1}}}\n\
                 #endif\n\
                 {pad}}}"
            );
            return;
        }
        let _ = writeln!(
            out,
            "{pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
             {pad1}for (uint32_t _mn = _tid; _mn < {mn_total}u; _mn += _nt) {{\n\
             {pad1}    uint32_t _r = _mn / {n}u;\n\
             {pad1}    uint32_t _c = _mn % {n}u;\n\
             {pad1}    if (_r < _mv && _c < _nv) {{\n\
             {pad1}        float _acc = {init_acc};\n\
             {pad1}        for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
             {pad1}            _acc = fmaf({a_elem}, {b_elem}, _acc);\n\
             {pad1}        }}\n\
             {pad1}        {store_stmt}\n\
             {pad1}    }}{oob_else}\n\
             {pad1}}}\n\
             {pad}}}"
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits 128-bit vectorized cp.async.cg / uint4 CopyTile fast path with exact XOR-swizzle & scalar fallback."
    )]
    fn emit_copy_tile(&self, out: &mut String, ct: &CopyTileOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src_buf = cuda_safe_ident(&ct.src_buf);
        let dst_buf = cuda_safe_ident(&ct.dst_buf);
        let src_off = self.emit_expr(&ct.src_offset);
        let src_stride = self.emit_expr(&ct.src_stride);
        let dst_off = self.emit_expr(&ct.dst_offset);
        let dst_stride = self.emit_expr(&ct.dst_stride);
        let rlim = ct
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{}u", ct.rows), |e| self.emit_expr(e));
        let clim = ct
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{}u", ct.cols), |e| self.emit_expr(e));
        let total = ct.rows * ct.cols;
        let swizzle_src = ct.src_space == MemSpace::Shared && ct.dst_space != MemSpace::Shared;
        let swizzle_dst = ct.dst_space == MemSpace::Shared;
        let src_rel = if swizzle_src {
            cuda_swizzle_offset(ct.swizzle, "_r", "_c", "_src_st")
        } else {
            "static_cast<size_t>(_r) * static_cast<size_t>(_src_st) + static_cast<size_t>(_c)"
                .to_owned()
        };
        let dst_rel = if swizzle_dst {
            cuda_swizzle_offset(ct.swizzle, "_r", "_c", "_dst_st")
        } else {
            "static_cast<size_t>(_r) * static_cast<size_t>(_dst_st) + static_cast<size_t>(_c)"
                .to_owned()
        };
        let zero = cuda_zero_lit(ct.elem_ty);
        let assign_stmt = if ct.dst_space == MemSpace::Shared {
            format!(
                "{dst_buf}[_dst_off + {dst_rel}] = (_r < _rlim && _c < _clim) ? {src_buf}[_src_off + {src_rel}] : {zero};"
            )
        } else {
            format!(
                "if (_r < _rlim && _c < _clim) {{ {dst_buf}[_dst_off + {dst_rel}] = {src_buf}[_src_off + {src_rel}]; }}"
            )
        };

        let elem_bytes = ct.elem_ty.byte_size();
        let can_vec16 = matches!(elem_bytes, 1 | 2 | 4)
            && (ct.cols as usize * elem_bytes).is_multiple_of(16)
            && crate::dsl::block_opt::swizzle_compatible_with_16b(ct.swizzle, elem_bytes);

        let _ = writeln!(
            out,
            "{pad}// CopyTile `{}` ({}x{}, {:?} -> {:?}, swizzle={:?})\n\
             {pad}{{\n\
             {pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
             {pad1}const size_t _src_off = static_cast<size_t>({src_off});\n\
             {pad1}const uint32_t _src_st = static_cast<uint32_t>({src_stride});\n\
             {pad1}const size_t _dst_off = static_cast<size_t>({dst_off});\n\
             {pad1}const uint32_t _dst_st = static_cast<uint32_t>({dst_stride});\n\
             {pad1}const uint32_t _rlim = min(static_cast<uint32_t>({rlim}), {}u);\n\
             {pad1}const uint32_t _clim = min(static_cast<uint32_t>({clim}), {}u);",
            ct.label, ct.rows, ct.cols, ct.src_space, ct.dst_space, ct.swizzle, ct.rows, ct.cols
        );

        if can_vec16 {
            let elems_per_16b = (16 / elem_bytes) as u32;
            let mask = elems_per_16b - 1;
            let vec_cols = ct.cols / elems_per_16b;
            let total_vec = ct.rows * vec_cols;
            let _ = writeln!(
                out,
                "{pad1}const bool _can_vec16 = (_clim == {}u)\n\
                 {pad1}    && ((_src_off & {mask}u) == 0u) && ((_dst_off & {mask}u) == 0u)\n\
                 {pad1}    && ((_src_st & {mask}u) == 0u) && ((_dst_st & {mask}u) == 0u)\n\
                 {pad1}    && ((reinterpret_cast<uintptr_t>({src_buf}) & 15u) == 0u)\n\
                 {pad1}    && ((reinterpret_cast<uintptr_t>({dst_buf}) & 15u) == 0u);\n\
                 {pad1}if (_can_vec16) {{",
                ct.cols
            );
            if ct.src_space == MemSpace::Global && ct.dst_space == MemSpace::Shared {
                let _ = writeln!(
                    out,
                    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n\
                     {pad1}    for (uint32_t _vi = _tid; _vi < {total_vec}u; _vi += _nt) {{\n\
                     {pad1}        const uint32_t _r = _vi / {vec_cols}u;\n\
                     {pad1}        const uint32_t _c = (_vi % {vec_cols}u) * {elems_per_16b}u;\n\
                     {pad1}        if (_r < _rlim) {{\n\
                     {pad1}            const uint32_t _sa = static_cast<uint32_t>(__cvta_generic_to_shared(&{dst_buf}[_dst_off + {dst_rel}]));\n\
                     {pad1}            asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\" :: \"r\"(_sa), \"l\"(&{src_buf}[_src_off + {src_rel}]));\n\
                     {pad1}        }} else {{\n\
                     {pad1}            *reinterpret_cast<uint4*>(&{dst_buf}[_dst_off + {dst_rel}]) = make_uint4(0u, 0u, 0u, 0u);\n\
                     {pad1}        }}\n\
                     {pad1}    }}\n\
                     {pad1}    asm volatile(\"cp.async.commit_group;\\ncp.async.wait_group 0;\\n\" ::: \"memory\");\n\
                     #else\n\
                     {pad1}    for (uint32_t _vi = _tid; _vi < {total_vec}u; _vi += _nt) {{\n\
                     {pad1}        const uint32_t _r = _vi / {vec_cols}u;\n\
                     {pad1}        const uint32_t _c = (_vi % {vec_cols}u) * {elems_per_16b}u;\n\
                     {pad1}        *reinterpret_cast<uint4*>(&{dst_buf}[_dst_off + {dst_rel}]) =\n\
                     {pad1}            (_r < _rlim) ? *reinterpret_cast<const uint4*>(&{src_buf}[_src_off + {src_rel}]) : make_uint4(0u, 0u, 0u, 0u);\n\
                     {pad1}    }}\n\
                     #endif"
                );
            } else if ct.dst_space == MemSpace::Shared {
                let _ = writeln!(
                    out,
                    "{pad1}    for (uint32_t _vi = _tid; _vi < {total_vec}u; _vi += _nt) {{\n\
                     {pad1}        const uint32_t _r = _vi / {vec_cols}u;\n\
                     {pad1}        const uint32_t _c = (_vi % {vec_cols}u) * {elems_per_16b}u;\n\
                     {pad1}        *reinterpret_cast<uint4*>(&{dst_buf}[_dst_off + {dst_rel}]) =\n\
                     {pad1}            (_r < _rlim) ? *reinterpret_cast<const uint4*>(&{src_buf}[_src_off + {src_rel}]) : make_uint4(0u, 0u, 0u, 0u);\n\
                     {pad1}    }}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{pad1}    for (uint32_t _vi = _tid; _vi < {total_vec}u; _vi += _nt) {{\n\
                     {pad1}        const uint32_t _r = _vi / {vec_cols}u;\n\
                     {pad1}        const uint32_t _c = (_vi % {vec_cols}u) * {elems_per_16b}u;\n\
                     {pad1}        if (_r < _rlim) {{\n\
                     {pad1}            *reinterpret_cast<uint4*>(&{dst_buf}[_dst_off + {dst_rel}]) = *reinterpret_cast<const uint4*>(&{src_buf}[_src_off + {src_rel}]);\n\
                     {pad1}        }}\n\
                     {pad1}    }}"
                );
            }
            let _ = writeln!(
                out,
                "{pad1}}} else {{\n\
                 {pad1}    for (uint32_t _i = _tid; _i < {total}u; _i += _nt) {{\n\
                 {pad1}        const uint32_t _r = _i / {}u;\n\
                 {pad1}        const uint32_t _c = _i % {}u;\n\
                 {pad1}        {assign_stmt}\n\
                 {pad1}    }}\n\
                 {pad1}}}\n\
                 {pad}}}",
                ct.cols, ct.cols
            );
        } else {
            let _ = writeln!(
                out,
                "{pad1}for (uint32_t _i = _tid; _i < {total}u; _i += _nt) {{\n\
                 {pad1}    const uint32_t _r = _i / {}u;\n\
                 {pad1}    const uint32_t _c = _i % {}u;\n\
                 {pad1}    {assign_stmt}\n\
                 {pad1}}}\n\
                 {pad}}}",
                ct.cols, ct.cols
            );
        }
    }

    fn emit_frag_zero(
        &mut self,
        out: &mut String,
        name: &str,
        rows: u8,
        cols: u8,
        elem_ty: ScalarType,
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        let sname = cuda_safe_ident(name);
        let use_mma_layout = rows.is_multiple_of(16)
            && cols.is_multiple_of(16)
            && self.block_threads >= 32
            && self.block_threads.is_multiple_of(32);
        let tiles_m = u32::from(rows) / 16;
        let tiles_n = u32::from(cols) / 16;
        let num_warps = (self.block_threads / 32).max(1);
        let use_2x2 = use_mma_layout
            && tiles_m >= 2
            && tiles_n >= 2
            && tiles_m.is_multiple_of(2)
            && tiles_n.is_multiple_of(2)
            && (tiles_m / 2) * (tiles_n / 2) >= num_warps;
        self.frag_info.insert(
            name.to_owned(),
            (rows, cols, elem_ty, use_mma_layout, use_2x2),
        );
        let slots = if use_2x2 {
            let super_tiles = (tiles_m / 2) * (tiles_n / 2);
            super_tiles.div_ceil(num_warps).max(1) * 32
        } else if use_mma_layout {
            let total_tiles = tiles_m * tiles_n;
            total_tiles.div_ceil(num_warps).max(1) * 8
        } else {
            let total_elems = u32::from(rows) * u32::from(cols);
            total_elems.div_ceil(self.block_threads.max(1)).max(1)
        };
        let _ = writeln!(
            out,
            "{pad}// FragZero `{name}` ({rows}x{cols} {elem_ty:?}, register-resident, 2x2={use_2x2})\n\
             {pad}float {sname}[{slots}] = {{0.0f}};"
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits ldmatrix.x4 + 2x2 warp outer-product BF16/F16 MMA, native FP8 m16n8k32 MMA, and scalar fallback."
    )]
    fn emit_mma_accum(&self, out: &mut String, ma: &MmaAccumOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let acc = cuda_safe_ident(&ma.acc);
        let a_buf = cuda_safe_ident(&ma.a_buf);
        let b_buf = cuda_safe_ident(&ma.b_buf);
        let a_off = self.emit_expr(&ma.a_offset);
        let a_st = self.emit_expr(&ma.a_stride);
        let b_off = self.emit_expr(&ma.b_offset);
        let b_st = self.emit_expr(&ma.b_stride);
        let m = u32::from(ma.m);
        let n = u32::from(ma.n);
        let k = u32::from(ma.k);
        let (use_mma_layout, use_2x2) = self
            .frag_info
            .get(&ma.acc)
            .map_or((false, false), |info| (info.3, info.4));

        let a_f32 = |r: &str, kk: &str| {
            let rel = cuda_swizzle_offset(ma.a_swizzle, r, kk, "_a_st");
            let elem = format!("{a_buf}[_a_off + {rel}]");
            match ma.a_ty {
                ScalarType::F16 => format!("__half2float({elem})"),
                ScalarType::Bf16 => format!("__bfloat162float({elem})"),
                ScalarType::Fp8E4m3 => format!("siphon_dsl::e4m3_to_f32({elem})"),
                _ => format!("static_cast<float>({elem})"),
            }
        };
        let b_f32 = |c: &str, kk: &str| {
            let rel = if ma.b_transposed {
                cuda_swizzle_offset(ma.b_swizzle, c, kk, "_b_st")
            } else {
                cuda_swizzle_offset(ma.b_swizzle, kk, c, "_b_st")
            };
            let elem = format!("{b_buf}[_b_off + {rel}]");
            match ma.b_ty {
                ScalarType::F16 => format!("__half2float({elem})"),
                ScalarType::Bf16 => format!("__bfloat162float({elem})"),
                ScalarType::Fp8E4m3 => format!("siphon_dsl::e4m3_to_f32({elem})"),
                _ => format!("static_cast<float>({elem})"),
            }
        };

        let _ = writeln!(
            out,
            "{pad}// MmaAccum `{}` ({m}x{n}x{k}, acc={}, A={}, B={}, 2x2={use_2x2})\n\
             {pad}{{\n\
             {pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
             {pad1}const size_t _a_off = static_cast<size_t>({a_off});\n\
             {pad1}const uint32_t _a_st = static_cast<uint32_t>({a_st});\n\
             {pad1}const size_t _b_off = static_cast<size_t>({b_off});\n\
             {pad1}const uint32_t _b_st = static_cast<uint32_t>({b_st});",
            ma.label, ma.acc, ma.a_buf, ma.b_buf
        );

        if use_mma_layout {
            let tiles_m = m / 16;
            let tiles_n = n / 16;
            let total_tiles = tiles_m * tiles_n;
            let num_warps = (self.block_threads / 32).max(1);
            let tiles_per_warp = total_tiles.div_ceil(num_warps).max(1);
            let stiles_m = tiles_m / 2;
            let stiles_n = tiles_n / 2;
            let super_tiles = stiles_m * stiles_n;
            let super_per_warp = super_tiles.div_ceil(num_warps).max(1);

            let can_b16_ptx = ((ma.a_ty == ScalarType::Bf16 && ma.b_ty == ScalarType::Bf16)
                || (ma.a_ty == ScalarType::F16 && ma.b_ty == ScalarType::F16))
                && k.is_multiple_of(16);
            let can_fp8_ptx = ma.a_ty == ScalarType::Fp8E4m3
                && ma.b_ty == ScalarType::Fp8E4m3
                && k.is_multiple_of(32);

            let _ = writeln!(
                out,
                "{pad1}const uint32_t _warp = _tid >> 5u;\n\
                 {pad1}const uint32_t _lane = _tid & 31u;\n\
                 {pad1}const uint32_t _nw = _nt >> 5u;\n\
                 {pad1}const uint32_t _gid = _lane >> 2u;\n\
                 {pad1}const uint32_t _t4 = _lane & 3u;"
            );

            if can_b16_ptx {
                let ptx_ty = if ma.a_ty == ScalarType::F16 {
                    "f16"
                } else {
                    "bf16"
                };
                let ldm_swizzle_ok =
                    crate::dsl::block_opt::swizzle_compatible_with_16b(ma.a_swizzle, 2)
                        && crate::dsl::block_opt::swizzle_compatible_with_16b(ma.b_swizzle, 2);
                let ldm_act_rel = cuda_swizzle_offset(ma.a_swizzle, "_lr", "_lc", "_a_st");
                let ldm_weight_rel = cuda_swizzle_offset(ma.b_swizzle, "_lr", "_lc", "_b_st");
                let fetch_a_word = |r: &str, kk: &str| {
                    let rel = cuda_swizzle_offset(ma.a_swizzle, r, kk, "_a_st");
                    format!("_a_u16[_a_off + {rel}]")
                };
                let fetch_weight_word = |col: &str, kk: &str| {
                    let rel = if ma.b_transposed {
                        cuda_swizzle_offset(ma.b_swizzle, col, kk, "_b_st")
                    } else {
                        cuda_swizzle_offset(ma.b_swizzle, kk, col, "_b_st")
                    };
                    format!("_b_u16[_b_off + {rel}]")
                };
                let ldm_b_inst = if ma.b_transposed {
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                } else {
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %2, %1, %3}, [%4];"
                };

                let _ = writeln!(
                    out,
                    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n\
                     {pad1}const uint16_t* _a_u16 = reinterpret_cast<const uint16_t*>({a_buf});\n\
                     {pad1}const uint16_t* _b_u16 = reinterpret_cast<const uint16_t*>({b_buf});\n\
                     {pad1}const bool _use_ldm = {ldm_swizzle_ok}\n\
                     {pad1}    && ((_a_off & 7u) == 0u) && ((_a_st & 7u) == 0u)\n\
                     {pad1}    && ((_b_off & 7u) == 0u) && ((_b_st & 7u) == 0u)\n\
                     {pad1}    && ((reinterpret_cast<uintptr_t>(_a_u16) & 15u) == 0u)\n\
                     {pad1}    && ((reinterpret_cast<uintptr_t>(_b_u16) & 15u) == 0u);\n\
                     {pad1}auto _load_a_frag = [&](uint32_t _tm_row, uint32_t _ks, uint32_t& _a0, uint32_t& _a1, uint32_t& _a2, uint32_t& _a3) {{\n\
                     {pad1}    if (_use_ldm) {{\n\
                     {pad1}        const uint32_t _lr = _tm_row + (_lane & 15u);\n\
                     {pad1}        const uint32_t _lc = _ks + ((_lane >> 4u) << 3u);\n\
                     {pad1}        const uint32_t _sa = static_cast<uint32_t>(__cvta_generic_to_shared(&_a_u16[_a_off + {ldm_act_rel}]));\n\
                     {pad1}        asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];\"\n\
                     {pad1}            : \"=r\"(_a0), \"=r\"(_a1), \"=r\"(_a2), \"=r\"(_a3) : \"r\"(_sa));\n\
                     {pad1}    }} else {{\n\
                     {pad1}        const uint32_t _r0 = _tm_row + _gid;\n\
                     {pad1}        const uint32_t _r1 = _tm_row + 8u + _gid;\n\
                     {pad1}        const uint32_t _k0 = _ks + _t4 * 2u;\n\
                     {pad1}        const uint32_t _k1 = _k0 + 1u;\n\
                     {pad1}        const uint32_t _k2 = _ks + 8u + _t4 * 2u;\n\
                     {pad1}        const uint32_t _k3 = _k2 + 1u;\n\
                     {pad1}        _a0 = static_cast<uint32_t>({a00}) | (static_cast<uint32_t>({a01}) << 16u);\n\
                     {pad1}        _a1 = static_cast<uint32_t>({a10}) | (static_cast<uint32_t>({a11}) << 16u);\n\
                     {pad1}        _a2 = static_cast<uint32_t>({a02}) | (static_cast<uint32_t>({a03}) << 16u);\n\
                     {pad1}        _a3 = static_cast<uint32_t>({a12}) | (static_cast<uint32_t>({a13}) << 16u);\n\
                     {pad1}    }}\n\
                     {pad1}}};\n\
                     {pad1}auto _load_b_frag = [&](uint32_t _tn_col, uint32_t _ks, uint32_t& _bl0, uint32_t& _br0, uint32_t& _bl1, uint32_t& _br1) {{\n\
                     {pad1}    if (_use_ldm) {{\n\
                     {pad1}        const uint32_t _lr = {ldm_b_lr};\n\
                     {pad1}        const uint32_t _lc = {ldm_b_lc};\n\
                     {pad1}        const uint32_t _sb = static_cast<uint32_t>(__cvta_generic_to_shared(&_b_u16[_b_off + {ldm_weight_rel}]));\n\
                     {pad1}        asm volatile(\"{ldm_b_inst}\"\n\
                     {pad1}            : \"=r\"(_bl0), \"=r\"(_br0), \"=r\"(_bl1), \"=r\"(_br1) : \"r\"(_sb));\n\
                     {pad1}    }} else {{\n\
                     {pad1}        const uint32_t _bl = _tn_col + _gid;\n\
                     {pad1}        const uint32_t _br = _tn_col + 8u + _gid;\n\
                     {pad1}        const uint32_t _k0 = _ks + _t4 * 2u;\n\
                     {pad1}        const uint32_t _k1 = _k0 + 1u;\n\
                     {pad1}        const uint32_t _k2 = _ks + 8u + _t4 * 2u;\n\
                     {pad1}        const uint32_t _k3 = _k2 + 1u;\n\
                     {pad1}        _bl0 = static_cast<uint32_t>({bl0}) | (static_cast<uint32_t>({bl1}) << 16u);\n\
                     {pad1}        _bl1 = static_cast<uint32_t>({bl2}) | (static_cast<uint32_t>({bl3}) << 16u);\n\
                     {pad1}        _br0 = static_cast<uint32_t>({br0}) | (static_cast<uint32_t>({br1}) << 16u);\n\
                     {pad1}        _br1 = static_cast<uint32_t>({br2}) | (static_cast<uint32_t>({br3}) << 16u);\n\
                     {pad1}    }}\n\
                     {pad1}}};\n\
                     {pad1}auto _mma_16x16 = [&](uint32_t _base, uint32_t _a0, uint32_t _a1, uint32_t _a2, uint32_t _a3, uint32_t _bl0, uint32_t _br0, uint32_t _bl1, uint32_t _br1) {{\n\
                     {pad1}    asm volatile(\n\
                     {pad1}        \"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                     {pad1}        : \"+f\"({acc}[_base + 0u]), \"+f\"({acc}[_base + 1u]), \"+f\"({acc}[_base + 2u]), \"+f\"({acc}[_base + 3u])\n\
                     {pad1}        : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_bl0), \"r\"(_bl1));\n\
                     {pad1}    asm volatile(\n\
                     {pad1}        \"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                     {pad1}        : \"+f\"({acc}[_base + 4u]), \"+f\"({acc}[_base + 5u]), \"+f\"({acc}[_base + 6u]), \"+f\"({acc}[_base + 7u])\n\
                     {pad1}        : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_br0), \"r\"(_br1));\n\
                     {pad1}}};",
                    ldm_b_lr = if ma.b_transposed {
                        "_tn_col + (_lane & 15u)"
                    } else {
                        "_ks + (_lane & 15u)"
                    },
                    ldm_b_lc = if ma.b_transposed {
                        "_ks + ((_lane >> 4u) << 3u)"
                    } else {
                        "_tn_col + ((_lane >> 4u) << 3u)"
                    },
                    a00 = fetch_a_word("_r0", "_k0"),
                    a01 = fetch_a_word("_r0", "_k1"),
                    a10 = fetch_a_word("_r1", "_k0"),
                    a11 = fetch_a_word("_r1", "_k1"),
                    a02 = fetch_a_word("_r0", "_k2"),
                    a03 = fetch_a_word("_r0", "_k3"),
                    a12 = fetch_a_word("_r1", "_k2"),
                    a13 = fetch_a_word("_r1", "_k3"),
                    bl0 = fetch_weight_word("_bl", "_k0"),
                    bl1 = fetch_weight_word("_bl", "_k1"),
                    bl2 = fetch_weight_word("_bl", "_k2"),
                    bl3 = fetch_weight_word("_bl", "_k3"),
                    br0 = fetch_weight_word("_br", "_k0"),
                    br1 = fetch_weight_word("_br", "_k1"),
                    br2 = fetch_weight_word("_br", "_k2"),
                    br3 = fetch_weight_word("_br", "_k3"),
                );

                if use_2x2 {
                    let _ = writeln!(
                        out,
                        "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                         {pad1}    const uint32_t _stile = _warp + _si * _nw;\n\
                         {pad1}    if (_stile >= {super_tiles}u) break;\n\
                         {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u;\n\
                         {pad1}    const uint32_t _tn0 = (_stile % {stiles_n}u) * 32u;\n\
                         {pad1}    const uint32_t _sbase = _si * 32u;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 16u) {{\n\
                         {pad1}        uint32_t _a00, _a01, _a02, _a03, _a10, _a11, _a12, _a13;\n\
                         {pad1}        uint32_t _b0l0, _b0r0, _b0l1, _b0r1, _b1l0, _b1r0, _b1l1, _b1r1;\n\
                         {pad1}        _load_a_frag(_tm0, _ks, _a00, _a01, _a02, _a03);\n\
                         {pad1}        _load_a_frag(_tm0 + 16u, _ks, _a10, _a11, _a12, _a13);\n\
                         {pad1}        _load_b_frag(_tn0, _ks, _b0l0, _b0r0, _b0l1, _b0r1);\n\
                         {pad1}        _load_b_frag(_tn0 + 16u, _ks, _b1l0, _b1r0, _b1l1, _b1r1);\n\
                         {pad1}        _mma_16x16(_sbase + 0u,  _a00, _a01, _a02, _a03, _b0l0, _b0r0, _b0l1, _b0r1);\n\
                         {pad1}        _mma_16x16(_sbase + 8u,  _a00, _a01, _a02, _a03, _b1l0, _b1r0, _b1l1, _b1r1);\n\
                         {pad1}        _mma_16x16(_sbase + 16u, _a10, _a11, _a12, _a13, _b0l0, _b0r0, _b0l1, _b0r1);\n\
                         {pad1}        _mma_16x16(_sbase + 24u, _a10, _a11, _a12, _a13, _b1l0, _b1r0, _b1l1, _b1r1);\n\
                         {pad1}    }}\n\
                         {pad1}}}\n\
                         #else"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                         {pad1}    const uint32_t _tile = _warp + _ti * _nw;\n\
                         {pad1}    if (_tile >= {total_tiles}u) break;\n\
                         {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u;\n\
                         {pad1}    const uint32_t _tn = (_tile % {tiles_n}u) * 16u;\n\
                         {pad1}    const uint32_t _base = _ti * 8u;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 16u) {{\n\
                         {pad1}        uint32_t _a0, _a1, _a2, _a3, _bl0, _br0, _bl1, _br1;\n\
                         {pad1}        _load_a_frag(_tm, _ks, _a0, _a1, _a2, _a3);\n\
                         {pad1}        _load_b_frag(_tn, _ks, _bl0, _br0, _bl1, _br1);\n\
                         {pad1}        _mma_16x16(_base, _a0, _a1, _a2, _a3, _bl0, _br0, _bl1, _br1);\n\
                         {pad1}    }}\n\
                         {pad1}}}\n\
                         #else"
                    );
                }
            } else if can_fp8_ptx {
                let fetch_act_u8 = |r: &str, kk: &str| {
                    let rel = cuda_swizzle_offset(ma.a_swizzle, r, kk, "_a_st");
                    format!("static_cast<uint32_t>(_a_u8[_a_off + {rel}])")
                };
                let fetch_weight_u8 = |c: &str, kk: &str| {
                    let rel = if ma.b_transposed {
                        cuda_swizzle_offset(ma.b_swizzle, c, kk, "_b_st")
                    } else {
                        cuda_swizzle_offset(ma.b_swizzle, kk, c, "_b_st")
                    };
                    format!("static_cast<uint32_t>(_b_u8[_b_off + {rel}])")
                };
                let _ = writeln!(
                    out,
                    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n\
                     {pad1}const uint8_t* _a_u8 = reinterpret_cast<const uint8_t*>({a_buf});\n\
                     {pad1}const uint8_t* _b_u8 = reinterpret_cast<const uint8_t*>({b_buf});\n\
                     {pad1}auto _pack_a4 = [&](uint32_t _r, uint32_t _k0) -> uint32_t {{\n\
                     {pad1}    const uint32_t _k1 = _k0 + 1u, _k2 = _k0 + 2u, _k3 = _k0 + 3u;\n\
                     {pad1}    return {a0} | ({a1} << 8u) | ({a2} << 16u) | ({a3} << 24u);\n\
                     {pad1}}};\n\
                     {pad1}auto _pack_b4 = [&](uint32_t _c, uint32_t _k0) -> uint32_t {{\n\
                     {pad1}    const uint32_t _k1 = _k0 + 1u, _k2 = _k0 + 2u, _k3 = _k0 + 3u;\n\
                     {pad1}    return {b0} | ({b1} << 8u) | ({b2} << 16u) | ({b3} << 24u);\n\
                     {pad1}}};\n\
                     {pad1}auto _mma_fp8_16x16 = [&](uint32_t _base, uint32_t _a0, uint32_t _a1, uint32_t _a2, uint32_t _a3, uint32_t _bl0, uint32_t _br0, uint32_t _bl1, uint32_t _br1) {{\n\
                     {pad1}    asm volatile(\n\
                     {pad1}        \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                     {pad1}        : \"+f\"({acc}[_base + 0u]), \"+f\"({acc}[_base + 1u]), \"+f\"({acc}[_base + 2u]), \"+f\"({acc}[_base + 3u])\n\
                     {pad1}        : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_bl0), \"r\"(_bl1));\n\
                     {pad1}    asm volatile(\n\
                     {pad1}        \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                     {pad1}        : \"+f\"({acc}[_base + 4u]), \"+f\"({acc}[_base + 5u]), \"+f\"({acc}[_base + 6u]), \"+f\"({acc}[_base + 7u])\n\
                     {pad1}        : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_br0), \"r\"(_br1));\n\
                     {pad1}}};",
                    a0 = fetch_act_u8("_r", "_k0"),
                    a1 = fetch_act_u8("_r", "_k1"),
                    a2 = fetch_act_u8("_r", "_k2"),
                    a3 = fetch_act_u8("_r", "_k3"),
                    b0 = fetch_weight_u8("_c", "_k0"),
                    b1 = fetch_weight_u8("_c", "_k1"),
                    b2 = fetch_weight_u8("_c", "_k2"),
                    b3 = fetch_weight_u8("_c", "_k3"),
                );
                if use_2x2 {
                    let _ = writeln!(
                        out,
                        "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                         {pad1}    const uint32_t _stile = _warp + _si * _nw;\n\
                         {pad1}    if (_stile >= {super_tiles}u) break;\n\
                         {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u;\n\
                         {pad1}    const uint32_t _tn0 = (_stile % {stiles_n}u) * 32u;\n\
                         {pad1}    const uint32_t _sbase = _si * 32u;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 32u) {{\n\
                         {pad1}        const uint32_t _kl = _ks + _t4 * 4u, _kh = _kl + 16u;\n\
                         {pad1}        const uint32_t _a00 = _pack_a4(_tm0 + _gid, _kl), _a01 = _pack_a4(_tm0 + 8u + _gid, _kl);\n\
                         {pad1}        const uint32_t _a02 = _pack_a4(_tm0 + _gid, _kh), _a03 = _pack_a4(_tm0 + 8u + _gid, _kh);\n\
                         {pad1}        const uint32_t _a10 = _pack_a4(_tm0 + 16u + _gid, _kl), _a11 = _pack_a4(_tm0 + 24u + _gid, _kl);\n\
                         {pad1}        const uint32_t _a12 = _pack_a4(_tm0 + 16u + _gid, _kh), _a13 = _pack_a4(_tm0 + 24u + _gid, _kh);\n\
                         {pad1}        const uint32_t _b0l0 = _pack_b4(_tn0 + _gid, _kl), _b0r0 = _pack_b4(_tn0 + 8u + _gid, _kl);\n\
                         {pad1}        const uint32_t _b0l1 = _pack_b4(_tn0 + _gid, _kh), _b0r1 = _pack_b4(_tn0 + 8u + _gid, _kh);\n\
                         {pad1}        const uint32_t _b1l0 = _pack_b4(_tn0 + 16u + _gid, _kl), _b1r0 = _pack_b4(_tn0 + 24u + _gid, _kl);\n\
                         {pad1}        const uint32_t _b1l1 = _pack_b4(_tn0 + 16u + _gid, _kh), _b1r1 = _pack_b4(_tn0 + 24u + _gid, _kh);\n\
                         {pad1}        _mma_fp8_16x16(_sbase + 0u,  _a00, _a01, _a02, _a03, _b0l0, _b0r0, _b0l1, _b0r1);\n\
                         {pad1}        _mma_fp8_16x16(_sbase + 8u,  _a00, _a01, _a02, _a03, _b1l0, _b1r0, _b1l1, _b1r1);\n\
                         {pad1}        _mma_fp8_16x16(_sbase + 16u, _a10, _a11, _a12, _a13, _b0l0, _b0r0, _b0l1, _b0r1);\n\
                         {pad1}        _mma_fp8_16x16(_sbase + 24u, _a10, _a11, _a12, _a13, _b1l0, _b1r0, _b1l1, _b1r1);\n\
                         {pad1}    }}\n\
                         {pad1}}}\n\
                         #else"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                         {pad1}    const uint32_t _tile = _warp + _ti * _nw;\n\
                         {pad1}    if (_tile >= {total_tiles}u) break;\n\
                         {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u;\n\
                         {pad1}    const uint32_t _tn = (_tile % {tiles_n}u) * 16u;\n\
                         {pad1}    const uint32_t _base = _ti * 8u;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 32u) {{\n\
                         {pad1}        const uint32_t _kl = _ks + _t4 * 4u, _kh = _kl + 16u;\n\
                         {pad1}        const uint32_t _a0 = _pack_a4(_tm + _gid, _kl), _a1 = _pack_a4(_tm + 8u + _gid, _kl);\n\
                         {pad1}        const uint32_t _a2 = _pack_a4(_tm + _gid, _kh), _a3 = _pack_a4(_tm + 8u + _gid, _kh);\n\
                         {pad1}        const uint32_t _bl0 = _pack_b4(_tn + _gid, _kl), _br0 = _pack_b4(_tn + 8u + _gid, _kl);\n\
                         {pad1}        const uint32_t _bl1 = _pack_b4(_tn + _gid, _kh), _br1 = _pack_b4(_tn + 8u + _gid, _kh);\n\
                         {pad1}        _mma_fp8_16x16(_base, _a0, _a1, _a2, _a3, _bl0, _br0, _bl1, _br1);\n\
                         {pad1}    }}\n\
                         {pad1}}}\n\
                         #else"
                    );
                }
            }

            let can_ptx = can_b16_ptx || can_fp8_ptx;
            if use_2x2 {
                let _ = writeln!(
                    out,
                    "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                     {pad1}    const uint32_t _stile = _warp + _si * _nw;\n\
                     {pad1}    if (_stile >= {super_tiles}u) break;\n\
                     {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u;\n\
                     {pad1}    const uint32_t _tn0 = (_stile % {stiles_n}u) * 32u;\n\
                     {pad1}    for (uint32_t _sub = 0u; _sub < 4u; ++_sub) {{\n\
                     {pad1}        const uint32_t _tm = _tm0 + ((_sub >> 1u) * 16u);\n\
                     {pad1}        const uint32_t _tn = _tn0 + ((_sub & 1u) * 16u);\n\
                     {pad1}        const uint32_t _r0 = _tm + _gid, _r1 = _tm + 8u + _gid;\n\
                     {pad1}        const uint32_t _cl0 = _tn + _t4 * 2u, _cl1 = _cl0 + 1u;\n\
                     {pad1}        const uint32_t _cr0 = _tn + 8u + _t4 * 2u, _cr1 = _cr0 + 1u;\n\
                     {pad1}        const uint32_t _base = _si * 32u + _sub * 8u;\n\
                     {pad1}        for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
                     {pad1}            const float _va0 = {ar0}, _va1 = {ar1};\n\
                     {pad1}            const float _vbl0 = {bcl0}, _vbl1 = {bcl1};\n\
                     {pad1}            const float _vbr0 = {bcr0}, _vbr1 = {bcr1};\n\
                     {pad1}            {acc}[_base + 0u] = fmaf(_va0, _vbl0, {acc}[_base + 0u]);\n\
                     {pad1}            {acc}[_base + 1u] = fmaf(_va0, _vbl1, {acc}[_base + 1u]);\n\
                     {pad1}            {acc}[_base + 2u] = fmaf(_va1, _vbl0, {acc}[_base + 2u]);\n\
                     {pad1}            {acc}[_base + 3u] = fmaf(_va1, _vbl1, {acc}[_base + 3u]);\n\
                     {pad1}            {acc}[_base + 4u] = fmaf(_va0, _vbr0, {acc}[_base + 4u]);\n\
                     {pad1}            {acc}[_base + 5u] = fmaf(_va0, _vbr1, {acc}[_base + 5u]);\n\
                     {pad1}            {acc}[_base + 6u] = fmaf(_va1, _vbr0, {acc}[_base + 6u]);\n\
                     {pad1}            {acc}[_base + 7u] = fmaf(_va1, _vbr1, {acc}[_base + 7u]);\n\
                     {pad1}        }}\n\
                     {pad1}    }}\n\
                     {pad1}}}",
                    ar0 = a_f32("_r0", "_kk"),
                    ar1 = a_f32("_r1", "_kk"),
                    bcl0 = b_f32("_cl0", "_kk"),
                    bcl1 = b_f32("_cl1", "_kk"),
                    bcr0 = b_f32("_cr0", "_kk"),
                    bcr1 = b_f32("_cr1", "_kk"),
                );
            } else {
                let _ = writeln!(
                    out,
                    "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                     {pad1}    const uint32_t _tile = _warp + _ti * _nw;\n\
                     {pad1}    if (_tile >= {total_tiles}u) break;\n\
                     {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u;\n\
                     {pad1}    const uint32_t _tn = (_tile % {tiles_n}u) * 16u;\n\
                     {pad1}    const uint32_t _r0 = _tm + _gid;\n\
                     {pad1}    const uint32_t _r1 = _tm + 8u + _gid;\n\
                     {pad1}    const uint32_t _cl0 = _tn + _t4 * 2u;\n\
                     {pad1}    const uint32_t _cl1 = _cl0 + 1u;\n\
                     {pad1}    const uint32_t _cr0 = _tn + 8u + _t4 * 2u;\n\
                     {pad1}    const uint32_t _cr1 = _cr0 + 1u;\n\
                     {pad1}    const uint32_t _base = _ti * 8u;\n\
                     {pad1}    for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
                     {pad1}        const float _va0 = {ar0};\n\
                     {pad1}        const float _va1 = {ar1};\n\
                     {pad1}        const float _vbl0 = {bcl0};\n\
                     {pad1}        const float _vbl1 = {bcl1};\n\
                     {pad1}        const float _vbr0 = {bcr0};\n\
                     {pad1}        const float _vbr1 = {bcr1};\n\
                     {pad1}        {acc}[_base + 0u] = fmaf(_va0, _vbl0, {acc}[_base + 0u]);\n\
                     {pad1}        {acc}[_base + 1u] = fmaf(_va0, _vbl1, {acc}[_base + 1u]);\n\
                     {pad1}        {acc}[_base + 2u] = fmaf(_va1, _vbl0, {acc}[_base + 2u]);\n\
                     {pad1}        {acc}[_base + 3u] = fmaf(_va1, _vbl1, {acc}[_base + 3u]);\n\
                     {pad1}        {acc}[_base + 4u] = fmaf(_va0, _vbr0, {acc}[_base + 4u]);\n\
                     {pad1}        {acc}[_base + 5u] = fmaf(_va0, _vbr1, {acc}[_base + 5u]);\n\
                     {pad1}        {acc}[_base + 6u] = fmaf(_va1, _vbr0, {acc}[_base + 6u]);\n\
                     {pad1}        {acc}[_base + 7u] = fmaf(_va1, _vbr1, {acc}[_base + 7u]);\n\
                     {pad1}    }}\n\
                     {pad1}}}",
                    ar0 = a_f32("_r0", "_kk"),
                    ar1 = a_f32("_r1", "_kk"),
                    bcl0 = b_f32("_cl0", "_kk"),
                    bcl1 = b_f32("_cl1", "_kk"),
                    bcr0 = b_f32("_cr0", "_kk"),
                    bcr1 = b_f32("_cr1", "_kk"),
                );
            }
            if can_ptx {
                let _ = writeln!(out, "#endif");
            }
        } else {
            let mn_total = m * n;
            let elems_per_thread = mn_total.div_ceil(self.block_threads.max(1)).max(1);
            let _ = writeln!(
                out,
                "{pad1}for (uint32_t _ei = 0u; _ei < {elems_per_thread}u; ++_ei) {{\n\
                 {pad1}    const uint32_t _mn = _tid + _ei * _nt;\n\
                 {pad1}    if (_mn >= {mn_total}u) break;\n\
                 {pad1}    const uint32_t _r = _mn / {n}u;\n\
                 {pad1}    const uint32_t _c = _mn % {n}u;\n\
                 {pad1}    for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
                 {pad1}        {acc}[_ei] = fmaf({ae}, {be}, {acc}[_ei]);\n\
                 {pad1}    }}\n\
                 {pad1}}}",
                ae = a_f32("_r", "_kk"),
                be = b_f32("_c", "_kk"),
            );
        }
        let _ = writeln!(out, "{pad}}}");
    }

    fn emit_frag_store(&mut self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        if let Some(MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        }) = &fs.guard
        {
            let g = self.emit_expr(guard_cond);
            let _ = writeln!(out, "{pad}if ({g}) {{");
            self.emit_frag_store_body(out, fs, indent + 1);
            let _ = writeln!(out, "{pad}}} else {{");
            self.emit_block_stmts(out, tail_fallback, indent + 1);
            let _ = writeln!(out, "{pad}}}");
        } else {
            self.emit_frag_store_body(out, fs, indent);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits 2x2 warp super-tile, 1x1 mma.sync tile, and scalar FragStore epilogues."
    )]
    fn emit_frag_store_body(&self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src = cuda_safe_ident(&fs.src);
        let dst = cuda_safe_ident(&fs.dst_buf);
        let dst_off = self.emit_expr(&fs.dst_offset);
        let dst_st = self.emit_expr(&fs.dst_stride);
        let m = u32::from(fs.m);
        let n = u32::from(fs.n);
        let rlim = fs
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{m}u"), |e| self.emit_expr(e));
        let clim = fs
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{n}u"), |e| self.emit_expr(e));
        let (use_mma_layout, use_2x2) = self
            .frag_info
            .get(&fs.src)
            .map_or((false, false), |info| (info.3, info.4));
        let store_val = |v: &str| match fs.dst_ty {
            ScalarType::F16 => format!("__float2half_rn({v})"),
            ScalarType::Bf16 => format!("__float2bfloat16({v})"),
            ScalarType::F32 => v.to_owned(),
            other => format!("static_cast<{}>({v})", cuda_scalar_type(other)),
        };

        let _ = writeln!(
            out,
            "{pad}// FragStore `{}` ({m}x{n}, src={} -> dst={})\n\
             {pad}{{\n\
             {pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
             {pad1}const size_t _dst_off = static_cast<size_t>({dst_off});\n\
             {pad1}const uint32_t _dst_st = static_cast<uint32_t>({dst_st});\n\
             {pad1}const uint32_t _rlim = min(static_cast<uint32_t>({rlim}), {m}u);\n\
             {pad1}const uint32_t _clim = min(static_cast<uint32_t>({clim}), {n}u);",
            fs.label, fs.src, fs.dst_buf
        );
        if use_2x2 {
            let tiles_m = m / 16;
            let tiles_n = n / 16;
            let stiles_n = tiles_n / 2;
            let super_tiles = (tiles_m / 2) * stiles_n;
            let num_warps = (self.block_threads / 32).max(1);
            let super_per_warp = super_tiles.div_ceil(num_warps).max(1);
            let coords = [
                ("0u", "_r0", "_cl0"),
                ("1u", "_r0", "_cl1"),
                ("2u", "_r1", "_cl0"),
                ("3u", "_r1", "_cl1"),
                ("4u", "_r0", "_cr0"),
                ("5u", "_r0", "_cr1"),
                ("6u", "_r1", "_cr0"),
                ("7u", "_r1", "_cr1"),
            ];
            let _ = writeln!(
                out,
                "{pad1}const uint32_t _warp = _tid >> 5u;\n\
                 {pad1}const uint32_t _lane = _tid & 31u;\n\
                 {pad1}const uint32_t _nw = _nt >> 5u;\n\
                 {pad1}const uint32_t _gid = _lane >> 2u;\n\
                 {pad1}const uint32_t _t4 = _lane & 3u;\n\
                 {pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                 {pad1}    const uint32_t _stile = _warp + _si * _nw;\n\
                 {pad1}    if (_stile >= {super_tiles}u) break;\n\
                 {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u;\n\
                 {pad1}    const uint32_t _tn0 = (_stile % {stiles_n}u) * 32u;\n\
                 {pad1}    for (uint32_t _sub = 0u; _sub < 4u; ++_sub) {{\n\
                 {pad1}        const uint32_t _tm = _tm0 + ((_sub >> 1u) * 16u);\n\
                 {pad1}        const uint32_t _tn = _tn0 + ((_sub & 1u) * 16u);\n\
                 {pad1}        const uint32_t _r0 = _tm + _gid, _r1 = _tm + 8u + _gid;\n\
                 {pad1}        const uint32_t _cl0 = _tn + _t4 * 2u, _cl1 = _cl0 + 1u;\n\
                 {pad1}        const uint32_t _cr0 = _tn + 8u + _t4 * 2u, _cr1 = _cr0 + 1u;\n\
                 {pad1}        const uint32_t _base = _si * 32u + _sub * 8u;"
            );
            for (slot, rv, cv) in coords {
                let sv = store_val(&format!("{src}[_base + {slot}]"));
                let _ = writeln!(
                    out,
                    "{pad1}        if ({rv} < _rlim && {cv} < _clim) {dst}[_dst_off + static_cast<size_t>({rv}) * static_cast<size_t>(_dst_st) + static_cast<size_t>({cv})] = {sv};"
                );
            }
            let _ = writeln!(out, "{pad1}    }}\n{pad1}}}");
        } else if use_mma_layout {
            let tiles_m = m / 16;
            let tiles_n = n / 16;
            let total_tiles = tiles_m * tiles_n;
            let num_warps = (self.block_threads / 32).max(1);
            let tiles_per_warp = total_tiles.div_ceil(num_warps).max(1);
            let coords = [
                ("0u", "_r0", "_cl0"),
                ("1u", "_r0", "_cl1"),
                ("2u", "_r1", "_cl0"),
                ("3u", "_r1", "_cl1"),
                ("4u", "_r0", "_cr0"),
                ("5u", "_r0", "_cr1"),
                ("6u", "_r1", "_cr0"),
                ("7u", "_r1", "_cr1"),
            ];
            let _ = writeln!(
                out,
                "{pad1}const uint32_t _warp = _tid >> 5u;\n\
                 {pad1}const uint32_t _lane = _tid & 31u;\n\
                 {pad1}const uint32_t _nw = _nt >> 5u;\n\
                 {pad1}const uint32_t _gid = _lane >> 2u;\n\
                 {pad1}const uint32_t _t4 = _lane & 3u;\n\
                 {pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                 {pad1}    const uint32_t _tile = _warp + _ti * _nw;\n\
                 {pad1}    if (_tile >= {total_tiles}u) break;\n\
                 {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u;\n\
                 {pad1}    const uint32_t _tn = (_tile % {tiles_n}u) * 16u;\n\
                 {pad1}    const uint32_t _r0 = _tm + _gid;\n\
                 {pad1}    const uint32_t _r1 = _tm + 8u + _gid;\n\
                 {pad1}    const uint32_t _cl0 = _tn + _t4 * 2u;\n\
                 {pad1}    const uint32_t _cl1 = _cl0 + 1u;\n\
                 {pad1}    const uint32_t _cr0 = _tn + 8u + _t4 * 2u;\n\
                 {pad1}    const uint32_t _cr1 = _cr0 + 1u;\n\
                 {pad1}    const uint32_t _base = _ti * 8u;"
            );
            for (slot, rv, cv) in coords {
                let sv = store_val(&format!("{src}[_base + {slot}]"));
                let _ = writeln!(
                    out,
                    "{pad1}    if ({rv} < _rlim && {cv} < _clim) {dst}[_dst_off + static_cast<size_t>({rv}) * static_cast<size_t>(_dst_st) + static_cast<size_t>({cv})] = {sv};"
                );
            }
            let _ = writeln!(out, "{pad1}}}");
        } else {
            let mn_total = m * n;
            let elems_per_thread = mn_total.div_ceil(self.block_threads.max(1)).max(1);
            let sv = store_val(&format!("{src}[_ei]"));
            let _ = writeln!(
                out,
                "{pad1}for (uint32_t _ei = 0u; _ei < {elems_per_thread}u; ++_ei) {{\n\
                 {pad1}    const uint32_t _mn = _tid + _ei * _nt;\n\
                 {pad1}    if (_mn >= {mn_total}u) break;\n\
                 {pad1}    const uint32_t _r = _mn / {n}u;\n\
                 {pad1}    const uint32_t _c = _mn % {n}u;\n\
                 {pad1}    if (_r < _rlim && _c < _clim) {dst}[_dst_off + static_cast<size_t>(_r) * static_cast<size_t>(_dst_st) + static_cast<size_t>(_c)] = {sv};\n\
                 {pad1}}}"
            );
        }
        let _ = writeln!(out, "{pad}}}");
    }

    fn emit_vec_store(&self, out: &mut String, vs: &VecLoadStore, pad: &str) {
        let vty = cuda_vec_type(vs.elem_ty, vs.lanes);
        let sbuf = cuda_safe_ident(&vs.buf);
        let idx = self.emit_expr(&vs.index);
        let val = vs
            .value
            .as_ref()
            .map_or_else(|| "{}".to_owned(), |v| self.emit_expr(v));
        let _ = writeln!(
            out,
            "{pad}*reinterpret_cast<{vty}*>(&{sbuf}[{idx}]) = {val};"
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every BlockExpr variant to CUDA C++."
    )]
    fn emit_expr(&self, expr: &BlockExpr) -> String {
        match expr {
            BlockExpr::IntLit(v, ScalarType::I64) => format!("{v}LL"),
            BlockExpr::IntLit(v, _) => format!("{v}"),
            BlockExpr::UIntLit(v, ScalarType::U64) => format!("{v}ULL"),
            BlockExpr::UIntLit(v, _) => format!("{v}u"),
            BlockExpr::FloatLit(v, ScalarType::F64) => format_f64_lit(*v),
            BlockExpr::FloatLit(v, ScalarType::F16) => {
                format!("__float2half_rn({})", format_f32_lit(*v))
            }
            BlockExpr::FloatLit(v, ScalarType::Bf16) => {
                format!("__float2bfloat16_rn({})", format_f32_lit(*v))
            }
            BlockExpr::FloatLit(v, _) => format_f32_lit(*v),
            BlockExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_owned(),
            BlockExpr::Var(name) => cuda_safe_ident(name),
            BlockExpr::Builtin(b) => match b {
                BlockBuiltin::BlockIdxX => "blockIdx.x".to_owned(),
                BlockBuiltin::BlockIdxY => "blockIdx.y".to_owned(),
                BlockBuiltin::BlockIdxZ => "blockIdx.z".to_owned(),
                BlockBuiltin::ThreadIdxX => "threadIdx.x".to_owned(),
                BlockBuiltin::ThreadIdxY => "threadIdx.y".to_owned(),
                BlockBuiltin::ThreadIdxZ => "threadIdx.z".to_owned(),
                BlockBuiltin::BlockDimX => "blockDim.x".to_owned(),
                BlockBuiltin::GridDimX => "gridDim.x".to_owned(),
                BlockBuiltin::GridDimY => "gridDim.y".to_owned(),
                BlockBuiltin::WarpId => "(threadIdx.x >> 5u)".to_owned(),
                BlockBuiltin::LaneId => "(threadIdx.x & 31u)".to_owned(),
            },
            BlockExpr::Cast { expr, to } => {
                let inner = self.emit_expr(expr);
                match to {
                    ScalarType::Bf16 => format!("__float2bfloat16_rn(static_cast<float>({inner}))"),
                    ScalarType::F16 => format!("__float2half_rn(static_cast<float>({inner}))"),
                    other => format!("static_cast<{}>({inner})", cuda_scalar_type(*other)),
                }
            }
            BlockExpr::CodecConvert { op, expr } => {
                if *op == CodecConvertOp::Bf16ToF32
                    && let BlockExpr::VecExtract {
                        vec,
                        elem_ty: ScalarType::Bf16,
                        lane,
                    } = expr.as_ref()
                {
                    let v = self.emit_expr(vec);
                    return match *lane {
                        0 => format!("siphon_dsl::bf16_lo(({v}).x)"),
                        1 => format!("siphon_dsl::bf16_hi(({v}).x)"),
                        2 => format!("siphon_dsl::bf16_lo(({v}).y)"),
                        _ => format!("siphon_dsl::bf16_hi(({v}).y)"),
                    };
                }
                let x = self.emit_expr(expr);
                match op {
                    CodecConvertOp::Bf16ToF32 => format!("__bfloat162float({x})"),
                    CodecConvertOp::F32ToBf16 => format!("__float2bfloat16_rn({x})"),
                    CodecConvertOp::F16ToF32 => format!("__half2float({x})"),
                    CodecConvertOp::F32ToF16 => format!("__float2half_rn({x})"),
                    CodecConvertOp::E4m3ToF32 => {
                        format!("siphon_dsl::e4m3_to_f32(static_cast<uint8_t>({x}))")
                    }
                    CodecConvertOp::F32ToE4m3 => {
                        format!("siphon_dsl::f32_to_fp8_e4m3_bits({x})")
                    }
                    CodecConvertOp::E2m1NibbleToF32 => {
                        format!("siphon_dsl::e2m1_to_f32(static_cast<uint32_t>({x}) & 0xFu)")
                    }
                    CodecConvertOp::F32ToE2m1Nibble => {
                        format!("siphon_dsl::f32_to_e2m1_nibble({x})")
                    }
                    CodecConvertOp::Ue8m0ToF32 => format!(
                        "__uint_as_float((static_cast<uint32_t>({x}) == 0u) ? 0x00400000u : (static_cast<uint32_t>({x}) << 23u))"
                    ),
                    CodecConvertOp::F32BitsToU32 => {
                        format!("__float_as_uint(static_cast<float>({x}))")
                    }
                    CodecConvertOp::U32BitsToF32 => {
                        format!("__uint_as_float(static_cast<uint32_t>({x}))")
                    }
                    CodecConvertOp::F32ToOrderedU32 => {
                        format!("siphon_dsl::float_to_ordered_u32(static_cast<float>({x}))")
                    }
                }
            }
            BlockExpr::Unary { op, expr } => {
                let x = self.emit_expr(expr);
                match op {
                    BlockUnaryOp::Neg => format!("(-({x}))"),
                    BlockUnaryOp::Not => format!("(!({x}))"),
                    BlockUnaryOp::Abs => format!("fabsf({x})"),
                    BlockUnaryOp::Sqrt => format!("sqrtf({x})"),
                    BlockUnaryOp::Rsqrt => format!("rsqrtf({x})"),
                    BlockUnaryOp::Exp => format!("expf({x})"),
                    BlockUnaryOp::FastExp2 => format!("siphon_dsl::fast_exp2_f32({x})"),
                    BlockUnaryOp::Log => format!("logf({x})"),
                    BlockUnaryOp::Tanh => format!("tanhf({x})"),
                    BlockUnaryOp::Sigmoid => format!("siphon_dsl::fast_sigmoid_f32({x})"),
                    BlockUnaryOp::Silu => format!("siphon_dsl::fast_silu_f32({x})"),
                    BlockUnaryOp::Floor => format!("floorf({x})"),
                    BlockUnaryOp::Ceil => format!("ceilf({x})"),
                    BlockUnaryOp::RoundEven => format!("rintf({x})"),
                    BlockUnaryOp::Sin => format!("__sinf({x})"),
                    BlockUnaryOp::Cos => format!("__cosf({x})"),
                }
            }
            BlockExpr::Binary { op, lhs, rhs } => {
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                match op {
                    BlockBinaryOp::Min => {
                        if self.is_float_expr(lhs) || self.is_float_expr(rhs) {
                            format!("fminf({l}, {r})")
                        } else {
                            format!("(({l}) < ({r}) ? ({l}) : ({r}))")
                        }
                    }
                    BlockBinaryOp::Max => {
                        if self.is_float_expr(lhs) || self.is_float_expr(rhs) {
                            format!("fmaxf({l}, {r})")
                        } else {
                            format!("(({l}) > ({r}) ? ({l}) : ({r}))")
                        }
                    }
                    BlockBinaryOp::Pow => format!("powf({l}, {r})"),
                    other => {
                        let tok = binary_op_token(*other);
                        format!("({l} {tok} {r})")
                    }
                }
            }
            BlockExpr::Fma { a, b, c } => {
                format!(
                    "fmaf({}, {}, {})",
                    self.emit_expr(a),
                    self.emit_expr(b),
                    self.emit_expr(c)
                )
            }
            BlockExpr::Dot4I8 { a, b, acc } => format!(
                "__dp4a(static_cast<int>({}), static_cast<int>({}), static_cast<int>({}))",
                self.emit_expr(a),
                self.emit_expr(b),
                self.emit_expr(acc)
            ),
            BlockExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "(({}) ? ({}) : ({}))",
                self.emit_expr(cond),
                self.emit_expr(then_val),
                self.emit_expr(else_val)
            ),
            BlockExpr::Load { buf, index, .. } => {
                format!("{}[{}]", cuda_safe_ident(buf), self.emit_expr(index))
            }
            BlockExpr::VecLoad(vl) => {
                let vty = cuda_vec_type(vl.elem_ty, vl.lanes);
                format!(
                    "(*reinterpret_cast<const {vty}*>(&{}[{}]))",
                    cuda_safe_ident(&vl.buf),
                    self.emit_expr(&vl.index)
                )
            }
            BlockExpr::VecExtract { vec, elem_ty, lane } => {
                let v = self.emit_expr(vec);
                if *elem_ty == ScalarType::Bf16 {
                    match *lane {
                        0 => format!(
                            "__ushort_as_bfloat16(static_cast<uint16_t>(({v}).x & 0xffffu))"
                        ),
                        1 => format!("__ushort_as_bfloat16(static_cast<uint16_t>(({v}).x >> 16u))"),
                        2 => format!(
                            "__ushort_as_bfloat16(static_cast<uint16_t>(({v}).y & 0xffffu))"
                        ),
                        _ => format!("__ushort_as_bfloat16(static_cast<uint16_t>(({v}).y >> 16u))"),
                    }
                } else {
                    let comp = match *lane {
                        0 => "x",
                        1 => "y",
                        2 => "z",
                        _ => "w",
                    };
                    format!("(({v}).{comp})")
                }
            }
            BlockExpr::QuantRead(q) => self.emit_quant_read(q),
            BlockExpr::WarpShuffleXor { value, mask } => format!(
                "__shfl_xor_sync(0xffffffffu, {}, {})",
                self.emit_expr(value),
                self.emit_expr(mask)
            ),
            BlockExpr::WarpReduce { op, value } => {
                let v = self.emit_expr(value);
                match op {
                    BlockReduceOp::Sum => format!("siphon_dsl::warp_sum_f32({v})"),
                    BlockReduceOp::Max => format!("siphon_dsl::warp_max_f32({v})"),
                    BlockReduceOp::Min => format!(
                        "([&](float _v) {{ for (int _o = 16; _o > 0; _o >>= 1) _v = fminf(_v, __shfl_xor_sync(0xffffffffu, _v, _o)); return _v; }})({v})"
                    ),
                }
            }
        }
    }

    fn emit_quant_read(&self, q: &BlockQuantAccess) -> String {
        let dbase = self.emit_expr(&q.data_base);
        let sbase = self.emit_expr(&q.scale_base);
        let bi = self.emit_expr(&q.block_index);
        let nb = self.emit_expr(&q.n_blocks);
        let eib = self.emit_expr(&q.elem_in_block);
        let byte_idx = format!("({dbase} + ({bi}) * 8ULL + (({eib}) >> 1u))");
        let shift = format!("((({eib}) & 1u) << 2u)");
        let nib = format!(
            "((static_cast<uint32_t>({}[{byte_idx}]) >> {shift}) & 0xFu)",
            cuda_safe_ident(&q.data_buf)
        );
        let sc = format!(
            "siphon_dsl::e4m3_to_f32({}[{sbase} + ({bi})])",
            cuda_safe_ident(&q.scale_buf)
        );
        let full_sc = match &q.outer_scale {
            Some(os) => format!("({sc} * ({}))", self.emit_expr(os)),
            None => sc,
        };
        let val = format!("(siphon_dsl::e2m1_to_f32({nib}) * {full_sc})");
        if q.predicated {
            format!("((({bi}) < ({nb})) ? {val} : 0.0f)")
        } else {
            val
        }
    }

    fn is_float_expr(&self, expr: &BlockExpr) -> bool {
        match expr {
            BlockExpr::FloatLit(..)
            | BlockExpr::Fma { .. }
            | BlockExpr::QuantRead(_)
            | BlockExpr::WarpReduce { .. } => true,
            BlockExpr::Var(n) => self.var_types.get(n).is_some_and(|t| t.is_float()),
            BlockExpr::Cast { to, .. } => to.is_float(),
            BlockExpr::CodecConvert { op, .. } => matches!(
                op,
                CodecConvertOp::Bf16ToF32
                    | CodecConvertOp::F16ToF32
                    | CodecConvertOp::E4m3ToF32
                    | CodecConvertOp::E2m1NibbleToF32
                    | CodecConvertOp::Ue8m0ToF32
                    | CodecConvertOp::U32BitsToF32
            ),
            BlockExpr::Load { elem_ty, .. } | BlockExpr::VecExtract { elem_ty, .. } => {
                elem_ty.is_float()
            }
            BlockExpr::Unary { op, expr } => match op {
                BlockUnaryOp::Not => false,
                BlockUnaryOp::Neg => self.is_float_expr(expr),
                _ => true,
            },
            BlockExpr::Binary { lhs, rhs, .. } => {
                self.is_float_expr(lhs) || self.is_float_expr(rhs)
            }
            BlockExpr::Select { then_val, .. } => self.is_float_expr(then_val),
            BlockExpr::WarpShuffleXor { value, .. } => self.is_float_expr(value),
            _ => false,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits CUDA atomicAdd for both BlockStmt and LaneStmt AtomicRmw."
    )]
    fn emit_atomic_rmw(
        &self,
        out: &mut String,
        dst: Option<&str>,
        buf: &str,
        elem_ty: ScalarType,
        index: &BlockExpr,
        value: &BlockExpr,
        op: AtomicOp,
        pad: &str,
    ) {
        let sbuf = cuda_safe_ident(buf);
        let idx = self.emit_expr(index);
        let val = self.emit_expr(value);
        let cast_val = match elem_ty {
            ScalarType::F32 => format!("static_cast<float>({val})"),
            ScalarType::I32 => format!("static_cast<int>({val})"),
            _ => format!("static_cast<uint32_t>({val})"),
        };
        let call = match op {
            AtomicOp::Add => format!("atomicAdd(&{sbuf}[{idx}], {cast_val})"),
        };
        if let Some(d) = dst {
            let sd = cuda_safe_ident(d);
            let _ = writeln!(out, "{pad}{sd} = {call};");
        } else {
            let _ = writeln!(out, "{pad}{call};");
        }
    }
}

fn emit_cuda_sync(out: &mut String, op: &SyncOp, pad: &str) {
    if let Some(pending) = op.synthesized.cuda_drain_async_groups {
        let _ = writeln!(out, "{pad}asm volatile(\"cp.async.commit_group;\\n\");");
        let _ = writeln!(
            out,
            "{pad}asm volatile(\"cp.async.wait_group {pending};\\n\");"
        );
    }
    match op.scope {
        SyncScope::Warp => {
            let _ = writeln!(out, "{pad}__syncwarp();");
        }
        SyncScope::Cta => {
            let _ = writeln!(out, "{pad}__syncthreads();");
        }
        SyncScope::Cluster => {
            let _ = writeln!(
                out,
                "{pad}asm volatile(\"barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n\");"
            );
        }
        SyncScope::Device => {
            let _ = writeln!(out, "{pad}__threadfence();");
        }
    }
}

fn cuda_safe_ident(name: &str) -> String {
    match name {
        "__global__" | "__device__" | "__host__" | "__shared__" | "__constant__"
        | "__restrict__" | "threadIdx" | "blockIdx" | "blockDim" | "gridDim" | "warpSize"
        | "half" | "half2" | "bfloat16" | "nv_bfloat16" => format!("{name}_v"),
        other => other.to_owned(),
    }
}

const fn cuda_scalar_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "bool",
        ScalarType::I8 => "int8_t",
        ScalarType::U8 | ScalarType::Fp8E4m3 => "uint8_t",
        ScalarType::I16 => "int16_t",
        ScalarType::U16 => "uint16_t",
        ScalarType::I32 => "int",
        ScalarType::U32 => "uint32_t",
        ScalarType::I64 => "int64_t",
        ScalarType::U64 => "uint64_t",
        ScalarType::F16 => "__half",
        ScalarType::Bf16 => "__nv_bfloat16",
        ScalarType::F32 => "float",
        ScalarType::F64 => "double",
    }
}

fn cuda_block_type(ty: BlockType) -> String {
    match ty {
        BlockType::Scalar(s) => cuda_scalar_type(s).to_owned(),
        BlockType::Vector { elem, lanes } => cuda_vec_type(elem, lanes).to_owned(),
        BlockType::Array { elem, .. } | BlockType::TileFragment { elem, .. } => {
            cuda_scalar_type(elem).to_owned()
        }
    }
}

fn cuda_swizzle_offset(swizzle: SwizzleMode, row: &str, col: &str, stride: &str) -> String {
    match swizzle {
        SwizzleMode::None => format!(
            "(static_cast<size_t>({row}) * static_cast<size_t>({stride}) + static_cast<size_t>({col}))"
        ),
        SwizzleMode::Xor { bits, base, shift } => {
            let mask = (1u32 << bits) - 1;
            format!(
                "((static_cast<size_t>({row}) * static_cast<size_t>({stride}) + static_cast<size_t>({col})) ^ (((static_cast<size_t>({row}) >> {base}u) & {mask}u) << {shift}u))"
            )
        }
    }
}

const fn cuda_zero_lit(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bf16 => "__float2bfloat16(0.0f)",
        ScalarType::F16 => "__float2half_rn(0.0f)",
        ScalarType::F32 => "0.0f",
        ScalarType::F64 => "0.0",
        ScalarType::Bool => "false",
        _ => "0",
    }
}

const fn cuda_vec_type(elem: ScalarType, lanes: u8) -> &'static str {
    match (elem, lanes) {
        (ScalarType::F32, 2) => "float2",
        (ScalarType::F32, 4) => "float4",
        (ScalarType::U32, 2) | (ScalarType::Bf16 | ScalarType::F16, 4) => "uint2",
        (ScalarType::Bf16 | ScalarType::F16, 2) => "uint32_t",
        (ScalarType::I32, 2) => "int2",
        (ScalarType::I32, 4) => "int4",
        (ScalarType::U8 | ScalarType::Fp8E4m3, 4) => "uchar4",
        (ScalarType::I8, 4) => "char4",
        _ => "uint4",
    }
}

const fn binary_op_token(op: BlockBinaryOp) -> &'static str {
    match op {
        BlockBinaryOp::Add => "+",
        BlockBinaryOp::Sub => "-",
        BlockBinaryOp::Mul => "*",
        BlockBinaryOp::Div => "/",
        BlockBinaryOp::Rem => "%",
        BlockBinaryOp::BitAnd => "&",
        BlockBinaryOp::BitOr => "|",
        BlockBinaryOp::BitXor => "^",
        BlockBinaryOp::Shl => "<<",
        BlockBinaryOp::Shr => ">>",
        BlockBinaryOp::Eq => "==",
        BlockBinaryOp::Ne => "!=",
        BlockBinaryOp::Lt => "<",
        BlockBinaryOp::Le => "<=",
        BlockBinaryOp::Gt => ">",
        BlockBinaryOp::Ge => ">=",
        BlockBinaryOp::And => "&&",
        BlockBinaryOp::Or => "||",
        BlockBinaryOp::Min | BlockBinaryOp::Max | BlockBinaryOp::Pow => "",
    }
}

fn format_f32_lit(v: f64) -> String {
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "-3.402823466e38f".to_owned()
        } else {
            "3.402823466e38f".to_owned()
        };
    }
    if v != 0.0 && (v.abs() >= 1e12 || v.abs() < 1e-6) {
        return format!("{v:e}f");
    }
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{s}f")
    } else {
        format!("{s}.0f")
    }
}

fn format_f64_lit(v: f64) -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}
