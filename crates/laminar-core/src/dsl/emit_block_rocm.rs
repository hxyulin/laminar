//! Thin AMD ROCm / HIP C++ backend printer for [`crate::dsl::block_ir::BlockKernel`].
//!
//! Prints 4-pass-verified `BlockIr` kernels directly to zero-spill, `hiprtc`-compilable HIP C++
//! (`gfx1201` RDNA 4 `wave32`) using [`crate::dsl::abi::KernelAbi`] and `laminar_rocm::` helpers.
//! Zero PTX inline assembly and zero external ROCm header dependencies are required.

use std::{collections::BTreeMap, fmt::Write as _};

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp,
        CopyTileOp, ForStep, FragStoreOp, LaneStmt, MemSpace, MmaAccumOp, MmaTailGuard, MmaTileOp,
        ScalarType, SwizzleMode, SyncOp, SyncScope, TileMmaCompute, VecLoadStore,
    },
    spec::{ArgRole, QuantEncoding},
};

/// Maps a [`QuantEncoding`] to its `hiprtc`-safe C++ storage type (`uint16_t` for BF16/F16).
#[must_use]
pub const fn rocm_quant_storage_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16 => "uint16_t",
        QuantEncoding::F32 => "float",
        QuantEncoding::F64 => "double",
        QuantEncoding::Int8 => "int8_t",
        QuantEncoding::U8
        | QuantEncoding::Nvfp4
        | QuantEncoding::Fp8E4m3
        | QuantEncoding::Mxfp8
        | QuantEncoding::Int4G32
        | QuantEncoding::Int4G64 => "uint8_t",
        QuantEncoding::I32 => "int",
        QuantEncoding::I64 => "int64_t",
        QuantEncoding::U32 => "uint32_t",
        QuantEncoding::U64 => "uint64_t",
    }
}

/// Emits a verified [`BlockKernel`] as an `extern "C" __global__` HIP C++ kernel into `out`.
///
/// Returns `kernel.launch.default_grid`.
pub fn emit_block_kernel_rocm(out: &mut String, kernel: &BlockKernel) -> [u32; 3] {
    let mut var_types = BTreeMap::new();
    let mut sig_params = Vec::with_capacity(kernel.abi.params.len());
    for param in &kernel.abi.params {
        match param {
            KernelAbiParam::Buffer(arg) => {
                let c_ty = rocm_quant_storage_type(arg.encoding);
                let const_q = if arg.read_only { "const " } else { "" };
                let restrict_q = if arg.read_only || arg.role == ArgRole::Output {
                    " __restrict__"
                } else {
                    ""
                };
                sig_params.push(format!(
                    "{const_q}{c_ty}*{restrict_q} {}",
                    rocm_safe_ident(&arg.name)
                ));
            }
            KernelAbiParam::Scalar(s) => {
                var_types.insert(s.name.clone(), ScalarType::from_quant_encoding(s.encoding));
                sig_params.push(format!("{} {}", s.c_type(), rocm_safe_ident(&s.name)));
            }
        }
    }

    let threads = kernel.launch.block_dim[0].max(32);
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
        "\n// Lowered via Laminar BlockIr -> ROCm HIP (4-pass verified, gfx1201 wave32)\n\
         extern \"C\" __global__ {launch_bounds} void {}(\n    {}\n) {{",
        kernel.name,
        sig_params.join(",\n    ")
    );

    let mut has_shared_inits = false;
    for alloc in &kernel.shared_allocs {
        let ty = rocm_scalar_type(alloc.elem_ty);
        let sname = rocm_safe_ident(&alloc.name);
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
                let sname = rocm_safe_ident(&alloc.name);
                let lits: Vec<String> = vals.iter().map(|&v| format!("{v:.9}f")).collect();
                let assign = match alloc.elem_ty {
                    ScalarType::F16 => {
                        format!("laminar_rocm::f32_to_f16(_lam_init_{sname}[_lam_i])")
                    }
                    ScalarType::Bf16 => {
                        format!("laminar_rocm::f32_to_bf16(_lam_init_{sname}[_lam_i])")
                    }
                    ScalarType::F32 => format!("_lam_init_{sname}[_lam_i]"),
                    other => format!(
                        "static_cast<{}>(_lam_init_{sname}[_lam_i])",
                        rocm_scalar_type(other)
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

    let block_threads = kernel.launch.block_dim[0]
        .saturating_mul(kernel.launch.block_dim[1])
        .saturating_mul(kernel.launch.block_dim[2]);
    let mut ctx = RocmPrinter {
        var_types,
        frag_info: BTreeMap::new(),
        reduce_id: 0,
        block_threads,
    };
    ctx.emit_block_stmts(out, &kernel.body, 1);

    let _ = writeln!(out, "}}");
    kernel.launch.default_grid
}

struct RocmPrinter {
    var_types: BTreeMap<String, ScalarType>,
    /// `(rows, cols, elem_ty, use_wmma_layout, use_2x2_wave_tiling)`
    frag_info: BTreeMap<String, (u8, u8, ScalarType, bool, bool)>,
    reduce_id: usize,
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

impl RocmPrinter {
    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every BlockStmt variant to HIP C++."
    )]
    fn emit_block_stmts(&mut self, out: &mut String, stmts: &[BlockStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            match stmt {
                BlockStmt::Let { name, ty, expr } => {
                    if let BlockType::Scalar(st) = ty {
                        self.var_types.insert(name.clone(), *st);
                    }
                    let cty = rocm_block_type(*ty);
                    let sname = rocm_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{cty} {sname} = {rhs};");
                }
                BlockStmt::LocalArray { name, elem_ty, len } => {
                    let cty = rocm_scalar_type(*elem_ty);
                    let sname = rocm_safe_ident(name);
                    let _ = writeln!(out, "{pad}{cty} {sname}[{len}];");
                }
                BlockStmt::Assign { name, expr } => {
                    let sname = rocm_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{sname} = {rhs};");
                }
                BlockStmt::Store {
                    buf, index, value, ..
                } => {
                    let sbuf = rocm_safe_ident(buf);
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
                    let cty = rocm_scalar_type(*ty);
                    let svar = rocm_safe_ident(var);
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
                    let cty = rocm_scalar_type(*ty);
                    let svar = rocm_safe_ident(var);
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
                    emit_rocm_sync(out, op, &pad);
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
                    let sdst = rocm_safe_ident(dst);
                    let sscr = rocm_safe_ident(scratch);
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
                        BlockReduceOp::Sum => format!("laminar_rocm::warp_sum_f32(_rv_{rid})"),
                        BlockReduceOp::Max => format!("laminar_rocm::warp_max_f32(_rv_{rid})"),
                        BlockReduceOp::Min => format!("laminar_rocm::warp_min_f32(_rv_{rid})"),
                    };
                    let comb = match op {
                        BlockReduceOp::Sum => format!("_rtot_{rid} += {sscr}[_rw_{rid}]"),
                        BlockReduceOp::Max => {
                            format!("_rtot_{rid} = fmaxf(_rtot_{rid}, {sscr}[_rw_{rid}])")
                        }
                        BlockReduceOp::Min => {
                            format!("_rtot_{rid} = fminf(_rtot_{rid}, {sscr}[_rw_{rid}])")
                        }
                    };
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
                        "{pad}    for (uint32_t _rw_{rid} = 0u; _rw_{rid} < {warps}u; ++_rw_{rid}) {comb};"
                    );
                    let _ = writeln!(out, "{pad}    _laminar_br_out = _rtot_{rid};");
                    let _ = writeln!(out, "{pad}}}");
                    let _ = writeln!(out, "{pad}__syncthreads();");
                    let _ = writeln!(out, "{pad}const float {sdst} = _laminar_br_out;");
                    if *trailing_barrier {
                        let _ = writeln!(out, "{pad}__syncthreads();");
                    }
                }
                BlockStmt::AsyncCopy(ac) => match ac {
                    AsyncCopyOp::Copy {
                        dst_shared,
                        dst_index,
                        src_global,
                        src_index,
                        bytes,
                        ..
                    } => {
                        let sd = rocm_safe_ident(dst_shared);
                        let di = self.emit_expr(dst_index);
                        let sg = rocm_safe_ident(src_global);
                        let si = self.emit_expr(src_index);
                        let copy_stmt = match bytes {
                            16 => format!(
                                "*reinterpret_cast<uint4*>(&{sd}[{di}]) = *reinterpret_cast<const uint4*>(&{sg}[{si}]);"
                            ),
                            8 => format!(
                                "*reinterpret_cast<uint2*>(&{sd}[{di}]) = *reinterpret_cast<const uint2*>(&{sg}[{si}]);"
                            ),
                            _ => format!(
                                "*reinterpret_cast<uint32_t*>(&{sd}[{di}]) = *reinterpret_cast<const uint32_t*>(&{sg}[{si}]);"
                            ),
                        };
                        let _ = writeln!(out, "{pad}{copy_stmt}");
                    }
                    AsyncCopyOp::CommitGroup | AsyncCopyOp::WaitGroup { .. } => {
                        // Synchronous LDS copy on ROCm; explicit CTA sync handles visibility.
                    }
                },
                BlockStmt::Pdl(_) => {
                    // PDL is NVIDIA Hopper/Blackwell-only; no-op on ROCm.
                }
                BlockStmt::MmaTile(mma) => {
                    if let Some(comp) = &mma.compute {
                        self.emit_tile_mma_compute(out, mma, comp, indent);
                    }
                    if !mma.fast_body.is_empty() {
                        self.emit_block_stmts(out, &mma.fast_body, indent);
                    }
                }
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
                BlockStmt::Comment(c) => {
                    let _ = writeln!(out, "{pad}// {c}");
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every LaneStmt variant to ROCm HIP C++."
    )]
    fn emit_lane_stmts(&mut self, out: &mut String, stmts: &[LaneStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            match stmt {
                LaneStmt::Let { name, ty, expr } => {
                    if let BlockType::Scalar(st) = ty {
                        self.var_types.insert(name.clone(), *st);
                    }
                    let cty = rocm_block_type(*ty);
                    let sname = rocm_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{cty} {sname} = {rhs};");
                }
                LaneStmt::LocalArray { name, elem_ty, len } => {
                    let cty = rocm_scalar_type(*elem_ty);
                    let sname = rocm_safe_ident(name);
                    let _ = writeln!(out, "{pad}{cty} {sname}[{len}];");
                }
                LaneStmt::Assign { name, expr } => {
                    let sname = rocm_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{sname} = {rhs};");
                }
                LaneStmt::Store {
                    buf, index, value, ..
                } => {
                    let sbuf = rocm_safe_ident(buf);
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
                    let cty = rocm_scalar_type(*ty);
                    let svar = rocm_safe_ident(var);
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
        reason = "Emits HIP cooperative tiled FMA for both SharedTile and direct device destinations."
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
        let a_buf = rocm_safe_ident(&mma.a_buf);
        let b_buf = rocm_safe_ident(&mma.b_buf);
        let c_buf = rocm_safe_ident(&comp.c_shared);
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
            ScalarType::F16 => format!("laminar_rocm::f16_to_f32({expr})"),
            ScalarType::Bf16 => format!("laminar_rocm::bf16_to_f32({expr})"),
            _ => format!("static_cast<float>({expr})"),
        };
        let b_read = |expr: &str| match comp.b_ty {
            ScalarType::F16 => format!("laminar_rocm::f16_to_f32({expr})"),
            ScalarType::Bf16 => format!("laminar_rocm::bf16_to_f32({expr})"),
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
            let d_buf = rocm_safe_ident(&d.dst_buf);
            let di = "_c_off + static_cast<size_t>(_r) * static_cast<size_t>(_ldc) + static_cast<size_t>(_c)";
            let init = if d.add_inplace {
                match d.dst_ty {
                    ScalarType::F16 => format!("laminar_rocm::f16_to_f32({d_buf}[{di}])"),
                    ScalarType::Bf16 => format!("laminar_rocm::bf16_to_f32({d_buf}[{di}])"),
                    _ => format!("static_cast<float>({d_buf}[{di}])"),
                }
            } else {
                "0.0f".to_owned()
            };
            let store = match d.dst_ty {
                ScalarType::F16 => format!("{d_buf}[{di}] = laminar_rocm::f32_to_f16(_acc);"),
                ScalarType::Bf16 => format!("{d_buf}[{di}] = laminar_rocm::f32_to_bf16(_acc);"),
                _ => format!("{d_buf}[{di}] = _acc;"),
            };
            (init, store, String::new())
        } else {
            (init_acc, format!("{c_buf}[_mn] = _acc;"), oob_else)
        };
        let can_wmma_16 = ((comp.a_ty == ScalarType::Bf16 && comp.b_ty == ScalarType::Bf16)
            || (comp.a_ty == ScalarType::F16 && comp.b_ty == ScalarType::F16))
            && m > 0
            && n > 0
            && k > 0
            && m.is_multiple_of(16)
            && n.is_multiple_of(16)
            && k.is_multiple_of(16)
            && self.block_threads >= 32
            && self.block_threads.is_multiple_of(32);

        if can_wmma_16 {
            let is_f16 = comp.a_ty == ScalarType::F16;
            let (wmma_vec_ty, wmma_conv_fn, wmma_call) = if is_f16 {
                (
                    "laminar_rocm::float16x8_t",
                    "laminar_rocm::u16_to_f16_bits",
                    "laminar_rocm::wmma_f16_16x16x16",
                )
            } else {
                (
                    "laminar_rocm::int16x8_t",
                    "static_cast<short>",
                    "laminar_rocm::wmma_bf16_16x16x16",
                )
            };
            let tiles_m = m / 16;
            let tiles_n = n / 16;
            let total_tiles = tiles_m * tiles_n;
            let b_wmma_idx = if comp.transpose_b {
                "_b_off + static_cast<size_t>(_bc) * static_cast<size_t>(_ldb) + static_cast<size_t>(_kk)"
            } else {
                "_b_off + static_cast<size_t>(_kk) * static_cast<size_t>(_ldb) + static_cast<size_t>(_bc)"
            };
            let (wmma_load_c, wmma_store_c, wmma_oob_else) = if let Some(d) = &comp.direct_dst {
                let d_buf = rocm_safe_ident(&d.dst_buf);
                let di = "_c_off + static_cast<size_t>(_r) * static_cast<size_t>(_ldc) + static_cast<size_t>(_c)";
                let load_c = if d.add_inplace {
                    let read_expr = match d.dst_ty {
                        ScalarType::F16 => format!("laminar_rocm::f16_to_f32({d_buf}[{di}])"),
                        ScalarType::Bf16 => format!("laminar_rocm::bf16_to_f32({d_buf}[{di}])"),
                        _ => format!("static_cast<float>({d_buf}[{di}])"),
                    };
                    format!(
                        "{pad1}        #pragma unroll\n\
                         {pad1}        for (uint32_t _i = 0u; _i < 8u; ++_i) {{\n\
                         {pad1}            const uint32_t _r = _tm + _l_half * 8u + _i;\n\
                         {pad1}            if (_r < _mv && _c < _nv) _acc[_i] = {read_expr};\n\
                         {pad1}        }}\n"
                    )
                } else {
                    String::new()
                };
                let store_c = match d.dst_ty {
                    ScalarType::F16 => {
                        format!("{d_buf}[{di}] = laminar_rocm::f32_to_f16(_acc[_i]);")
                    }
                    ScalarType::Bf16 => {
                        format!("{d_buf}[{di}] = laminar_rocm::f32_to_bf16(_acc[_i]);")
                    }
                    _ => format!("{d_buf}[{di}] = _acc[_i];"),
                };
                (load_c, store_c, String::new())
            } else {
                let load_c = if comp.zero_init_c {
                    String::new()
                } else {
                    format!(
                        "{pad1}        #pragma unroll\n\
                         {pad1}        for (uint32_t _i = 0u; _i < 8u; ++_i) {{\n\
                         {pad1}            const uint32_t _r = _tm + _l_half * 8u + _i;\n\
                         {pad1}            if (_r < _mv && _c < _nv) _acc[_i] = {c_buf}[_r * {n}u + _c];\n\
                         {pad1}        }}\n"
                    )
                };
                let oob = if comp.zero_init_c {
                    format!(" else {{ {c_buf}[_r * {n}u + _c] = 0.0f; }}")
                } else {
                    String::new()
                };
                (load_c, format!("{c_buf}[_r * {n}u + _c] = _acc[_i];"), oob)
            };
            let _ = writeln!(
                out,
                "#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx12__)\n\
                 {pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
                 {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
                 {pad1}const uint32_t _warp = _tid >> 5u;\n\
                 {pad1}const uint32_t _lane = _tid & 31u;\n\
                 {pad1}const uint32_t _nw = _nt >> 5u;\n\
                 {pad1}const uint32_t _l_idx = _lane & 15u;\n\
                 {pad1}const uint32_t _l_half = _lane >> 4u;\n\
                 {pad1}for (uint32_t _tile = _warp; _tile < {total_tiles}u; _tile += _nw) {{\n\
                 {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u;\n\
                 {pad1}    const uint32_t _tn = (_tile % {tiles_n}u) * 16u;\n\
                 {pad1}    const uint32_t _c = _tn + _l_idx;\n\
                 {pad1}    laminar_rocm::float8_t _acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 {wmma_load_c}\
                 {pad1}    #pragma unroll\n\
                 {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 16u) {{\n\
                 {pad1}        {wmma_vec_ty} _ra, _rb;\n\
                 {pad1}        const uint32_t _ar = _tm + _l_idx;\n\
                 {pad1}        const uint32_t _bc = _tn + _l_idx;\n\
                 {pad1}        #pragma unroll\n\
                 {pad1}        for (uint32_t _j = 0u; _j < 8u; ++_j) {{\n\
                 {pad1}            const uint32_t _kk = _ks + _l_half * 8u + _j;\n\
                 {pad1}            const uint16_t _av = (_ar < _mv) ? {a_buf}[_a_off + static_cast<size_t>(_ar) * static_cast<size_t>(_lda) + static_cast<size_t>(_kk)] : 0u;\n\
                 {pad1}            const uint16_t _bv = (_bc < _nv) ? {b_buf}[{b_wmma_idx}] : 0u;\n\
                 {pad1}            _ra[_j] = {wmma_conv_fn}(_av);\n\
                 {pad1}            _rb[_j] = {wmma_conv_fn}(_bv);\n\
                 {pad1}        }}\n\
                 {pad1}        _acc = {wmma_call}(_ra, _rb, _acc);\n\
                 {pad1}    }}\n\
                 {pad1}    #pragma unroll\n\
                 {pad1}    for (uint32_t _i = 0u; _i < 8u; ++_i) {{\n\
                 {pad1}        const uint32_t _r = _tm + _l_half * 8u + _i;\n\
                 {pad1}        if (_r < _mv && _c < _nv) {{\n\
                 {pad1}            {wmma_store_c}\n\
                 {pad1}        }}{wmma_oob_else}\n\
                 {pad1}    }}\n\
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
        reason = "Emits 128-bit vectorized uint4 CopyTile fast path with exact XOR swizzle & scalar fallback."
    )]
    fn emit_copy_tile(&self, out: &mut String, ct: &CopyTileOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src_buf = rocm_safe_ident(&ct.src_buf);
        let dst_buf = rocm_safe_ident(&ct.dst_buf);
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
            rocm_swizzle_offset(ct.swizzle, "_r", "_c", "_src_st")
        } else {
            "static_cast<size_t>(_r) * static_cast<size_t>(_src_st) + static_cast<size_t>(_c)"
                .to_owned()
        };
        let dst_rel = if swizzle_dst {
            rocm_swizzle_offset(ct.swizzle, "_r", "_c", "_dst_st")
        } else {
            "static_cast<size_t>(_r) * static_cast<size_t>(_dst_st) + static_cast<size_t>(_c)"
                .to_owned()
        };
        let zero = rocm_zero_lit(ct.elem_ty);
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
            let vec_assign = if ct.dst_space == MemSpace::Shared {
                format!(
                    "*reinterpret_cast<uint4*>(&{dst_buf}[_dst_off + {dst_rel}]) = (_r < _rlim) ? *reinterpret_cast<const uint4*>(&{src_buf}[_src_off + {src_rel}]) : make_uint4(0u, 0u, 0u, 0u);"
                )
            } else {
                format!(
                    "if (_r < _rlim) {{ *reinterpret_cast<uint4*>(&{dst_buf}[_dst_off + {dst_rel}]) = *reinterpret_cast<const uint4*>(&{src_buf}[_src_off + {src_rel}]); }}"
                )
            };
            let _ = writeln!(
                out,
                "{pad1}const bool _can_vec16 = (_clim == {}u)\n\
                 {pad1}    && ((_src_off & {mask}u) == 0u) && ((_dst_off & {mask}u) == 0u)\n\
                 {pad1}    && ((_src_st & {mask}u) == 0u) && ((_dst_st & {mask}u) == 0u)\n\
                 {pad1}    && ((reinterpret_cast<uintptr_t>({src_buf}) & 15u) == 0u)\n\
                 {pad1}    && ((reinterpret_cast<uintptr_t>({dst_buf}) & 15u) == 0u);\n\
                 {pad1}if (_can_vec16) {{\n\
                 {pad1}    for (uint32_t _vi = _tid; _vi < {total_vec}u; _vi += _nt) {{\n\
                 {pad1}        const uint32_t _r = _vi / {vec_cols}u;\n\
                 {pad1}        const uint32_t _c = (_vi % {vec_cols}u) * {elems_per_16b}u;\n\
                 {pad1}        {vec_assign}\n\
                 {pad1}    }}\n\
                 {pad1}}} else {{\n\
                 {pad1}    for (uint32_t _i = _tid; _i < {total}u; _i += _nt) {{\n\
                 {pad1}        const uint32_t _r = _i / {}u;\n\
                 {pad1}        const uint32_t _c = _i % {}u;\n\
                 {pad1}        {assign_stmt}\n\
                 {pad1}    }}\n\
                 {pad1}}}\n\
                 {pad}}}",
                ct.cols, ct.cols, ct.cols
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
        let sname = rocm_safe_ident(name);
        let use_wmma_layout = rows.is_multiple_of(16)
            && cols.is_multiple_of(16)
            && self.block_threads >= 32
            && self.block_threads.is_multiple_of(32);
        let tiles_m = u32::from(rows) / 16;
        let tiles_n = u32::from(cols) / 16;
        let num_warps = (self.block_threads / 32).max(1);
        let use_2x2 = use_wmma_layout
            && tiles_m >= 2
            && tiles_n >= 2
            && tiles_m.is_multiple_of(2)
            && tiles_n.is_multiple_of(2)
            && (tiles_m / 2) * (tiles_n / 2) >= num_warps;
        self.frag_info.insert(
            name.to_owned(),
            (rows, cols, elem_ty, use_wmma_layout, use_2x2),
        );
        if use_wmma_layout {
            let slots = if use_2x2 {
                let super_tiles = (tiles_m / 2) * (tiles_n / 2);
                super_tiles.div_ceil(num_warps).max(1) * 4
            } else {
                let total_tiles = tiles_m * tiles_n;
                total_tiles.div_ceil(num_warps).max(1)
            };
            let _ = writeln!(
                out,
                "{pad}// FragZero `{name}` ({rows}x{cols} {elem_ty:?}, RDNA4 VGPR float8_t, 2x2={use_2x2})\n\
                 {pad}laminar_rocm::float8_t {sname}[{slots}];\n\
                 {pad}#pragma unroll\n\
                 {pad}for (uint32_t _ti = 0u; _ti < {slots}u; ++_ti) {{\n\
                 {pad}    {sname}[_ti] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 {pad}}}"
            );
        } else {
            let total_elems = u32::from(rows) * u32::from(cols);
            let elems_per_thread = total_elems.div_ceil(self.block_threads.max(1)).max(1);
            let _ = writeln!(
                out,
                "{pad}// FragZero `{name}` ({rows}x{cols} {elem_ty:?}, register-resident)\n\
                 {pad}float {sname}[{elems_per_thread}] = {{0.0f}};"
            );
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits RDNA 4 gfx12 BF16/F16/FP8 WMMA with 2x2 wave outer-product register tiling and paired-K unrolling."
    )]
    fn emit_mma_accum(&self, out: &mut String, ma: &MmaAccumOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let acc = rocm_safe_ident(&ma.acc);
        let a_buf = rocm_safe_ident(&ma.a_buf);
        let b_buf = rocm_safe_ident(&ma.b_buf);
        let a_off = self.emit_expr(&ma.a_offset);
        let a_st = self.emit_expr(&ma.a_stride);
        let b_off = self.emit_expr(&ma.b_offset);
        let b_st = self.emit_expr(&ma.b_stride);
        let m = u32::from(ma.m);
        let n = u32::from(ma.n);
        let k = u32::from(ma.k);
        let (use_wmma_layout, use_2x2) = self
            .frag_info
            .get(&ma.acc)
            .map_or((false, false), |info| (info.3, info.4));

        let a_f32 = |r: &str, kk: &str| {
            let rel = rocm_swizzle_offset(ma.a_swizzle, r, kk, "_a_st");
            let elem = format!("{a_buf}[_a_off + {rel}]");
            match ma.a_ty {
                ScalarType::F16 => format!("laminar_rocm::f16_to_f32({elem})"),
                ScalarType::Bf16 => format!("laminar_rocm::bf16_to_f32({elem})"),
                ScalarType::Fp8E4m3 => format!("laminar_rocm::e4m3_to_f32({elem})"),
                _ => format!("static_cast<float>({elem})"),
            }
        };
        let b_f32 = |c: &str, kk: &str| {
            let rel = if ma.b_transposed {
                rocm_swizzle_offset(ma.b_swizzle, c, kk, "_b_st")
            } else {
                rocm_swizzle_offset(ma.b_swizzle, kk, c, "_b_st")
            };
            let elem = format!("{b_buf}[_b_off + {rel}]");
            match ma.b_ty {
                ScalarType::F16 => format!("laminar_rocm::f16_to_f32({elem})"),
                ScalarType::Bf16 => format!("laminar_rocm::bf16_to_f32({elem})"),
                ScalarType::Fp8E4m3 => format!("laminar_rocm::e4m3_to_f32({elem})"),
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

        if use_wmma_layout {
            let tiles_m = m / 16;
            let tiles_n = n / 16;
            let total_tiles = tiles_m * tiles_n;
            let num_warps = (self.block_threads / 32).max(1);
            let tiles_per_warp = total_tiles.div_ceil(num_warps).max(1);
            let stiles_n = tiles_n / 2;
            let super_tiles = (tiles_m / 2) * stiles_n;
            let super_per_warp = super_tiles.div_ceil(num_warps).max(1);
            let is_fp8 = ma.a_ty == ScalarType::Fp8E4m3 && ma.b_ty == ScalarType::Fp8E4m3;
            let can_wmma = (((ma.a_ty == ScalarType::Bf16 && ma.b_ty == ScalarType::Bf16)
                || (ma.a_ty == ScalarType::F16 && ma.b_ty == ScalarType::F16))
                || is_fp8)
                && k.is_multiple_of(16);
            let paired_k = k.is_multiple_of(32);

            let _ = writeln!(
                out,
                "{pad1}const uint32_t _warp = _tid >> 5u;\n\
                 {pad1}const uint32_t _lane = _tid & 31u;\n\
                 {pad1}const uint32_t _nw = _nt >> 5u;\n\
                 {pad1}const uint32_t _l_idx = _lane & 15u;\n\
                 {pad1}const uint32_t _l_half = _lane >> 4u;"
            );
            if can_wmma {
                let (wmma_vec_ty, wmma_call) = if is_fp8 {
                    ("laminar_rocm::int32x2_t", "laminar_rocm::wmma_fp8_16x16x16")
                } else if ma.a_ty == ScalarType::F16 {
                    (
                        "laminar_rocm::float16x8_t",
                        "laminar_rocm::wmma_f16_16x16x16",
                    )
                } else {
                    (
                        "laminar_rocm::int16x8_t",
                        "laminar_rocm::wmma_bf16_16x16x16",
                    )
                };
                let a_rel = rocm_swizzle_offset(ma.a_swizzle, "_ar", "_kk", "_a_st");
                let b_rel = if ma.b_transposed {
                    rocm_swizzle_offset(ma.b_swizzle, "_bc", "_kk", "_b_st")
                } else {
                    rocm_swizzle_offset(ma.b_swizzle, "_kk", "_bc", "_b_st")
                };

                let _ = writeln!(
                    out,
                    "#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx12__)"
                );
                if is_fp8 {
                    let _ = writeln!(
                        out,
                        "{pad1}auto _load_a_wmma = [&](uint32_t _tm_row, uint32_t _ks) -> {wmma_vec_ty} {{\n\
                         {pad1}    {wmma_vec_ty} _r;\n\
                         {pad1}    const uint32_t _ar = _tm_row + _l_idx;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _w = 0u; _w < 2u; ++_w) {{\n\
                         {pad1}        uint32_t _pk = 0u;\n\
                         {pad1}        #pragma unroll\n\
                         {pad1}        for (uint32_t _b = 0u; _b < 4u; ++_b) {{\n\
                         {pad1}            const uint32_t _kk = _ks + _l_half * 8u + _w * 4u + _b;\n\
                         {pad1}            _pk |= static_cast<uint32_t>({a_buf}[_a_off + {a_rel}]) << (_b * 8u);\n\
                         {pad1}        }}\n\
                         {pad1}        _r[_w] = static_cast<int32_t>(_pk);\n\
                         {pad1}    }}\n\
                         {pad1}    return _r;\n\
                         {pad1}}};\n\
                         {pad1}auto _load_b_wmma = [&](uint32_t _tn_col, uint32_t _ks) -> {wmma_vec_ty} {{\n\
                         {pad1}    {wmma_vec_ty} _r;\n\
                         {pad1}    const uint32_t _bc = _tn_col + _l_idx;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _w = 0u; _w < 2u; ++_w) {{\n\
                         {pad1}        uint32_t _pk = 0u;\n\
                         {pad1}        #pragma unroll\n\
                         {pad1}        for (uint32_t _b = 0u; _b < 4u; ++_b) {{\n\
                         {pad1}            const uint32_t _kk = _ks + _l_half * 8u + _w * 4u + _b;\n\
                         {pad1}            _pk |= static_cast<uint32_t>({b_buf}[_b_off + {b_rel}]) << (_b * 8u);\n\
                         {pad1}        }}\n\
                         {pad1}        _r[_w] = static_cast<int32_t>(_pk);\n\
                         {pad1}    }}\n\
                         {pad1}    return _r;\n\
                         {pad1}}};"
                    );
                } else {
                    let conv_fn = if ma.a_ty == ScalarType::F16 {
                        "laminar_rocm::u16_to_f16_bits"
                    } else {
                        "static_cast<short>"
                    };
                    let _ = writeln!(
                        out,
                        "{pad1}auto _load_a_wmma = [&](uint32_t _tm_row, uint32_t _ks) -> {wmma_vec_ty} {{\n\
                         {pad1}    {wmma_vec_ty} _r;\n\
                         {pad1}    const uint32_t _ar = _tm_row + _l_idx;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _j = 0u; _j < 8u; ++_j) {{\n\
                         {pad1}        const uint32_t _kk = _ks + _l_half * 8u + _j;\n\
                         {pad1}        _r[_j] = {conv_fn}({a_buf}[_a_off + {a_rel}]);\n\
                         {pad1}    }}\n\
                         {pad1}    return _r;\n\
                         {pad1}}};\n\
                         {pad1}auto _load_b_wmma = [&](uint32_t _tn_col, uint32_t _ks) -> {wmma_vec_ty} {{\n\
                         {pad1}    {wmma_vec_ty} _r;\n\
                         {pad1}    const uint32_t _bc = _tn_col + _l_idx;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _j = 0u; _j < 8u; ++_j) {{\n\
                         {pad1}        const uint32_t _kk = _ks + _l_half * 8u + _j;\n\
                         {pad1}        _r[_j] = {conv_fn}({b_buf}[_b_off + {b_rel}]);\n\
                         {pad1}    }}\n\
                         {pad1}    return _r;\n\
                         {pad1}}};"
                    );
                }

                if use_2x2 {
                    let k_step = if paired_k { 32u32 } else { 16u32 };
                    let _ = writeln!(
                        out,
                        "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                         {pad1}    const uint32_t _stile = _warp + _si * _nw;\n\
                         {pad1}    if (_stile >= {super_tiles}u) break;\n\
                         {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u;\n\
                         {pad1}    const uint32_t _tn0 = (_stile % {stiles_n}u) * 32u;\n\
                         {pad1}    const uint32_t _sb = _si * 4u;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += {k_step}u) {{"
                    );
                    let stages: &[u32] = if paired_k { &[0, 16] } else { &[0] };
                    for &dk in stages {
                        let k_expr = if dk == 0 {
                            "_ks".to_owned()
                        } else {
                            format!("_ks + {dk}u")
                        };
                        let _ = writeln!(
                            out,
                            "{pad1}        {{\n\
                             {pad1}            const {wmma_vec_ty} _ra0 = _load_a_wmma(_tm0, {k_expr});\n\
                             {pad1}            const {wmma_vec_ty} _ra1 = _load_a_wmma(_tm0 + 16u, {k_expr});\n\
                             {pad1}            const {wmma_vec_ty} _rb0 = _load_b_wmma(_tn0, {k_expr});\n\
                             {pad1}            const {wmma_vec_ty} _rb1 = _load_b_wmma(_tn0 + 16u, {k_expr});\n\
                             {pad1}            {acc}[_sb + 0u] = {wmma_call}(_ra0, _rb0, {acc}[_sb + 0u]);\n\
                             {pad1}            {acc}[_sb + 1u] = {wmma_call}(_ra0, _rb1, {acc}[_sb + 1u]);\n\
                             {pad1}            {acc}[_sb + 2u] = {wmma_call}(_ra1, _rb0, {acc}[_sb + 2u]);\n\
                             {pad1}            {acc}[_sb + 3u] = {wmma_call}(_ra1, _rb1, {acc}[_sb + 3u]);\n\
                             {pad1}        }}"
                        );
                    }
                    let _ = writeln!(out, "{pad1}    }}\n{pad1}}}\n#else");
                } else {
                    let k_step = if paired_k { 32u32 } else { 16u32 };
                    let _ = writeln!(
                        out,
                        "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                         {pad1}    const uint32_t _tile = _warp + _ti * _nw;\n\
                         {pad1}    if (_tile >= {total_tiles}u) break;\n\
                         {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u;\n\
                         {pad1}    const uint32_t _tn = (_tile % {tiles_n}u) * 16u;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += {k_step}u) {{"
                    );
                    let stages: &[u32] = if paired_k { &[0, 16] } else { &[0] };
                    for &dk in stages {
                        let k_expr = if dk == 0 {
                            "_ks".to_owned()
                        } else {
                            format!("_ks + {dk}u")
                        };
                        let _ = writeln!(
                            out,
                            "{pad1}        {{\n\
                             {pad1}            const {wmma_vec_ty} _ra = _load_a_wmma(_tm, {k_expr});\n\
                             {pad1}            const {wmma_vec_ty} _rb = _load_b_wmma(_tn, {k_expr});\n\
                             {pad1}            {acc}[_ti] = {wmma_call}(_ra, _rb, {acc}[_ti]);\n\
                             {pad1}        }}"
                        );
                    }
                    let _ = writeln!(out, "{pad1}    }}\n{pad1}}}\n#else");
                }
            }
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
                     {pad1}        const uint32_t _c = _tn + _l_idx;\n\
                     {pad1}        const uint32_t _slot = _si * 4u + _sub;\n\
                     {pad1}        #pragma unroll\n\
                     {pad1}        for (uint32_t _i = 0u; _i < 8u; ++_i) {{\n\
                     {pad1}            const uint32_t _r = _tm + _l_half * 8u + _i;\n\
                     {pad1}            float _sum = {acc}[_slot][_i];\n\
                     {pad1}            for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
                     {pad1}                _sum = fmaf({ae}, {be}, _sum);\n\
                     {pad1}            }}\n\
                     {pad1}            {acc}[_slot][_i] = _sum;\n\
                     {pad1}        }}\n\
                     {pad1}    }}\n\
                     {pad1}}}",
                    ae = a_f32("_r", "_kk"),
                    be = b_f32("_c", "_kk"),
                );
            } else {
                let _ = writeln!(
                    out,
                    "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                     {pad1}    const uint32_t _tile = _warp + _ti * _nw;\n\
                     {pad1}    if (_tile >= {total_tiles}u) break;\n\
                     {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u;\n\
                     {pad1}    const uint32_t _tn = (_tile % {tiles_n}u) * 16u;\n\
                     {pad1}    const uint32_t _c = _tn + _l_idx;\n\
                     {pad1}    #pragma unroll\n\
                     {pad1}    for (uint32_t _i = 0u; _i < 8u; ++_i) {{\n\
                     {pad1}        const uint32_t _r = _tm + _l_half * 8u + _i;\n\
                     {pad1}        float _sum = {acc}[_ti][_i];\n\
                     {pad1}        for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
                     {pad1}            _sum = fmaf({ae}, {be}, _sum);\n\
                     {pad1}        }}\n\
                     {pad1}        {acc}[_ti][_i] = _sum;\n\
                     {pad1}    }}\n\
                     {pad1}}}",
                    ae = a_f32("_r", "_kk"),
                    be = b_f32("_c", "_kk"),
                );
            }
            if can_wmma {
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
        reason = "Emits 2x2 wave super-tile, 1x1 WMMA tile, and scalar FragStore epilogues."
    )]
    fn emit_frag_store_body(&self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src = rocm_safe_ident(&fs.src);
        let dst = rocm_safe_ident(&fs.dst_buf);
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
        let (use_wmma_layout, use_2x2) = self
            .frag_info
            .get(&fs.src)
            .map_or((false, false), |info| (info.3, info.4));
        let store_val = |v: &str| match fs.dst_ty {
            ScalarType::F16 => format!("laminar_rocm::f32_to_f16({v})"),
            ScalarType::Bf16 => format!("laminar_rocm::f32_to_bf16({v})"),
            ScalarType::F32 => v.to_owned(),
            other => format!("static_cast<{}>({v})", rocm_scalar_type(other)),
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
            let sv = store_val(&format!("{src}[_slot][_i]"));
            let _ = writeln!(
                out,
                "{pad1}const uint32_t _warp = _tid >> 5u;\n\
                 {pad1}const uint32_t _lane = _tid & 31u;\n\
                 {pad1}const uint32_t _nw = _nt >> 5u;\n\
                 {pad1}const uint32_t _l_idx = _lane & 15u;\n\
                 {pad1}const uint32_t _l_half = _lane >> 4u;\n\
                 {pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                 {pad1}    const uint32_t _stile = _warp + _si * _nw;\n\
                 {pad1}    if (_stile >= {super_tiles}u) break;\n\
                 {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u;\n\
                 {pad1}    const uint32_t _tn0 = (_stile % {stiles_n}u) * 32u;\n\
                 {pad1}    for (uint32_t _sub = 0u; _sub < 4u; ++_sub) {{\n\
                 {pad1}        const uint32_t _tm = _tm0 + ((_sub >> 1u) * 16u);\n\
                 {pad1}        const uint32_t _tn = _tn0 + ((_sub & 1u) * 16u);\n\
                 {pad1}        const uint32_t _c = _tn + _l_idx;\n\
                 {pad1}        const uint32_t _slot = _si * 4u + _sub;\n\
                 {pad1}        #pragma unroll\n\
                 {pad1}        for (uint32_t _i = 0u; _i < 8u; ++_i) {{\n\
                 {pad1}            const uint32_t _r = _tm + _l_half * 8u + _i;\n\
                 {pad1}            if (_r < _rlim && _c < _clim) {dst}[_dst_off + static_cast<size_t>(_r) * static_cast<size_t>(_dst_st) + static_cast<size_t>(_c)] = {sv};\n\
                 {pad1}        }}\n\
                 {pad1}    }}\n\
                 {pad1}}}"
            );
        } else if use_wmma_layout {
            let tiles_m = m / 16;
            let tiles_n = n / 16;
            let total_tiles = tiles_m * tiles_n;
            let num_warps = (self.block_threads / 32).max(1);
            let tiles_per_warp = total_tiles.div_ceil(num_warps).max(1);
            let sv = store_val(&format!("{src}[_ti][_i]"));
            let _ = writeln!(
                out,
                "{pad1}const uint32_t _warp = _tid >> 5u;\n\
                 {pad1}const uint32_t _lane = _tid & 31u;\n\
                 {pad1}const uint32_t _nw = _nt >> 5u;\n\
                 {pad1}const uint32_t _l_idx = _lane & 15u;\n\
                 {pad1}const uint32_t _l_half = _lane >> 4u;\n\
                 {pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                 {pad1}    const uint32_t _tile = _warp + _ti * _nw;\n\
                 {pad1}    if (_tile >= {total_tiles}u) break;\n\
                 {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u;\n\
                 {pad1}    const uint32_t _tn = (_tile % {tiles_n}u) * 16u;\n\
                 {pad1}    const uint32_t _c = _tn + _l_idx;\n\
                 {pad1}    #pragma unroll\n\
                 {pad1}    for (uint32_t _i = 0u; _i < 8u; ++_i) {{\n\
                 {pad1}        const uint32_t _r = _tm + _l_half * 8u + _i;\n\
                 {pad1}        if (_r < _rlim && _c < _clim) {dst}[_dst_off + static_cast<size_t>(_r) * static_cast<size_t>(_dst_st) + static_cast<size_t>(_c)] = {sv};\n\
                 {pad1}    }}\n\
                 {pad1}}}"
            );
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
        let vty = rocm_vec_type(vs.elem_ty, vs.lanes);
        let sbuf = rocm_safe_ident(&vs.buf);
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
        reason = "Directly prints every BlockExpr variant to HIP C++."
    )]
    fn emit_expr(&self, expr: &BlockExpr) -> String {
        match expr {
            BlockExpr::IntLit(v, ScalarType::I64) => format!("{v}LL"),
            BlockExpr::IntLit(v, _) => format!("{v}"),
            BlockExpr::UIntLit(v, ScalarType::U64) => format!("{v}ULL"),
            BlockExpr::UIntLit(v, _) => format!("{v}u"),
            BlockExpr::FloatLit(v, ScalarType::F64) => format_f64_lit(*v),
            BlockExpr::FloatLit(v, ScalarType::F16) => {
                format!("laminar_rocm::f32_to_f16({})", format_f32_lit(*v))
            }
            BlockExpr::FloatLit(v, ScalarType::Bf16) => {
                format!("laminar_rocm::f32_to_bf16({})", format_f32_lit(*v))
            }
            BlockExpr::FloatLit(v, _) => format_f32_lit(*v),
            BlockExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_owned(),
            BlockExpr::Var(name) => rocm_safe_ident(name),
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
                    ScalarType::Bf16 => {
                        format!("laminar_rocm::f32_to_bf16(static_cast<float>({inner}))")
                    }
                    ScalarType::F16 => {
                        format!("laminar_rocm::f32_to_f16(static_cast<float>({inner}))")
                    }
                    other => format!("static_cast<{}>({inner})", rocm_scalar_type(*other)),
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
                        0 => format!("laminar_rocm::bf16_lo(({v}).x)"),
                        1 => format!("laminar_rocm::bf16_hi(({v}).x)"),
                        2 => format!("laminar_rocm::bf16_lo(({v}).y)"),
                        _ => format!("laminar_rocm::bf16_hi(({v}).y)"),
                    };
                }
                let x = self.emit_expr(expr);
                match op {
                    CodecConvertOp::Bf16ToF32 => format!("laminar_rocm::bf16_to_f32({x})"),
                    CodecConvertOp::F32ToBf16 => format!("laminar_rocm::f32_to_bf16({x})"),
                    CodecConvertOp::F16ToF32 => format!("laminar_rocm::f16_to_f32({x})"),
                    CodecConvertOp::F32ToF16 => format!("laminar_rocm::f32_to_f16({x})"),
                    CodecConvertOp::E4m3ToF32 => {
                        format!("laminar_rocm::e4m3_to_f32(static_cast<uint8_t>({x}))")
                    }
                    CodecConvertOp::F32ToE4m3 => {
                        format!("laminar_rocm::f32_to_fp8_e4m3_bits({x})")
                    }
                    CodecConvertOp::E2m1NibbleToF32 => {
                        format!("laminar_rocm::e2m1_to_f32(static_cast<uint32_t>({x}) & 0xFu)")
                    }
                    CodecConvertOp::F32ToE2m1Nibble => {
                        format!("laminar_rocm::f32_to_e2m1_nibble({x})")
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
                        format!("laminar_rocm::float_to_ordered_u32(static_cast<float>({x}))")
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
                    BlockUnaryOp::FastExp2 => format!("laminar_rocm::fast_exp2_f32({x})"),
                    BlockUnaryOp::Log => format!("logf({x})"),
                    BlockUnaryOp::Tanh => format!("tanhf({x})"),
                    BlockUnaryOp::Sigmoid => format!("laminar_rocm::fast_sigmoid_f32({x})"),
                    BlockUnaryOp::Silu => format!("laminar_rocm::fast_silu_f32({x})"),
                    BlockUnaryOp::Floor => format!("floorf({x})"),
                    BlockUnaryOp::Ceil => format!("ceilf({x})"),
                    BlockUnaryOp::RoundEven => format!("rintf({x})"),
                    BlockUnaryOp::Sin => format!("sinf({x})"),
                    BlockUnaryOp::Cos => format!("cosf({x})"),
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
                "__builtin_amdgcn_sdot4(static_cast<int>({}), static_cast<int>({}), static_cast<int>({}), false)",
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
                format!("{}[{}]", rocm_safe_ident(buf), self.emit_expr(index))
            }
            BlockExpr::VecLoad(vl) => {
                let vty = rocm_vec_type(vl.elem_ty, vl.lanes);
                format!(
                    "(*reinterpret_cast<const {vty}*>(&{}[{}]))",
                    rocm_safe_ident(&vl.buf),
                    self.emit_expr(&vl.index)
                )
            }
            BlockExpr::VecExtract { vec, elem_ty, lane } => {
                let v = self.emit_expr(vec);
                if matches!(*elem_ty, ScalarType::Bf16 | ScalarType::F16) {
                    match *lane {
                        0 => format!("static_cast<uint16_t>(({v}).x & 0xffffu)"),
                        1 => format!("static_cast<uint16_t>(({v}).x >> 16u)"),
                        2 => format!("static_cast<uint16_t>(({v}).y & 0xffffu)"),
                        _ => format!("static_cast<uint16_t>(({v}).y >> 16u)"),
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
                "__shfl_xor({}, {}, 32)",
                self.emit_expr(value),
                self.emit_expr(mask)
            ),
            BlockExpr::WarpReduce { op, value } => {
                let v = self.emit_expr(value);
                match op {
                    BlockReduceOp::Sum => format!("laminar_rocm::warp_sum_f32({v})"),
                    BlockReduceOp::Max => format!("laminar_rocm::warp_max_f32({v})"),
                    BlockReduceOp::Min => format!("laminar_rocm::warp_min_f32({v})"),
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
            rocm_safe_ident(&q.data_buf)
        );
        let sc = format!(
            "laminar_rocm::e4m3_to_f32({}[{sbase} + ({bi})])",
            rocm_safe_ident(&q.scale_buf)
        );
        let full_sc = match &q.outer_scale {
            Some(os) => format!("({sc} * ({}))", self.emit_expr(os)),
            None => sc,
        };
        let val = format!("(laminar_rocm::e2m1_to_f32({nib}) * {full_sc})");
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
        reason = "Emits HIP atomicAdd for both BlockStmt and LaneStmt AtomicRmw."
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
        let sbuf = rocm_safe_ident(buf);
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
            let sd = rocm_safe_ident(d);
            let _ = writeln!(out, "{pad}{sd} = {call};");
        } else {
            let _ = writeln!(out, "{pad}{call};");
        }
    }
}

fn emit_rocm_sync(out: &mut String, op: &SyncOp, pad: &str) {
    match op.scope {
        SyncScope::Warp => {
            // RDNA 4 wave32 executes in lockstep; compiler fence preserves ordering.
            let _ = writeln!(out, "{pad}__builtin_amdgcn_wave_barrier();");
        }
        SyncScope::Cta | SyncScope::Cluster => {
            let _ = writeln!(out, "{pad}__syncthreads();");
        }
        SyncScope::Device => {
            let _ = writeln!(out, "{pad}__threadfence();");
        }
    }
}

/// Escapes HIP/C++ reserved identifiers that may appear as `.lam` parameter names.
#[must_use]
pub fn rocm_safe_ident(name: &str) -> String {
    match name {
        "__global__" | "__device__" | "__host__" | "__shared__" | "__constant__"
        | "__restrict__" | "threadIdx" | "blockIdx" | "blockDim" | "gridDim" | "warpSize"
        | "half" | "half2" | "bfloat16" | "hip_bfloat16" => format!("{name}_v"),
        other => other.to_owned(),
    }
}

const fn rocm_scalar_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "bool",
        ScalarType::I8 => "int8_t",
        ScalarType::U8 | ScalarType::Fp8E4m3 => "uint8_t",
        ScalarType::I16 => "int16_t",
        ScalarType::U16 | ScalarType::F16 | ScalarType::Bf16 => "uint16_t",
        ScalarType::I32 => "int",
        ScalarType::U32 => "uint32_t",
        ScalarType::I64 => "int64_t",
        ScalarType::U64 => "uint64_t",
        ScalarType::F32 => "float",
        ScalarType::F64 => "double",
    }
}

fn rocm_block_type(ty: BlockType) -> String {
    match ty {
        BlockType::Scalar(s) => rocm_scalar_type(s).to_owned(),
        BlockType::Vector { elem, lanes } => rocm_vec_type(elem, lanes).to_owned(),
        BlockType::Array { elem, .. } | BlockType::TileFragment { elem, .. } => {
            rocm_scalar_type(elem).to_owned()
        }
    }
}

fn rocm_swizzle_offset(swizzle: SwizzleMode, row: &str, col: &str, stride: &str) -> String {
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

const fn rocm_zero_lit(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::F32 => "0.0f",
        ScalarType::F64 => "0.0",
        ScalarType::Bool => "false",
        _ => "0u",
    }
}

const fn rocm_vec_type(elem: ScalarType, lanes: u8) -> &'static str {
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::dsl::{
        ArgRole, BlockKernel, KernelArgSpec, LaunchGeometry, MemLayout, MmaSourceKind,
        MmaTailGuard, MmaTileOp, PdlPolicy, QuantEncoding, ScalarType, SharedAlloc, TileMmaCompute,
        TileMmaDirectDst,
        abi::{KernelAbi, KernelAbiParam, ScalarParam},
    };

    fn make_mma_kernel(m: u32, n: u32, k: u32, a_ty: ScalarType, b_ty: ScalarType) -> BlockKernel {
        BlockKernel {
            name: "test_rocm_mma".to_owned(),
            abi: KernelAbi {
                params: vec![
                    KernelAbiParam::Buffer(KernelArgSpec {
                        name: "a".to_owned(),
                        role: ArgRole::ActivationIn,
                        encoding: QuantEncoding::Bf16,
                        read_only: true,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    }),
                    KernelAbiParam::Buffer(KernelArgSpec {
                        name: "b".to_owned(),
                        role: ArgRole::ReadOnlyWeight,
                        encoding: QuantEncoding::Bf16,
                        read_only: true,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    }),
                    KernelAbiParam::Buffer(KernelArgSpec {
                        name: "c".to_owned(),
                        role: ArgRole::Output,
                        encoding: QuantEncoding::Bf16,
                        read_only: false,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    }),
                    KernelAbiParam::Scalar(ScalarParam {
                        name: "m_dim".to_owned(),
                        encoding: QuantEncoding::U32,
                    }),
                    KernelAbiParam::Scalar(ScalarParam {
                        name: "n_dim".to_owned(),
                        encoding: QuantEncoding::U32,
                    }),
                    KernelAbiParam::Scalar(ScalarParam {
                        name: "k_dim".to_owned(),
                        encoding: QuantEncoding::U32,
                    }),
                ],
            },
            launch: LaunchGeometry {
                block_dim: [128, 1, 1],
                default_grid: [1, 1, 1],
                min_blocks_per_sm: 2,
                cluster_size: 0,
            },
            pdl: PdlPolicy::default(),
            pdl_readonly_buffers: BTreeSet::new(),
            shared_allocs: vec![SharedAlloc::new(
                "s_c",
                ScalarType::F32,
                (m * n) as usize,
                0,
            )],
            body: vec![BlockStmt::MmaTile(MmaTileOp {
                label: "mma0".to_owned(),
                m,
                n,
                k,
                a_src: MmaSourceKind::DeviceTensor,
                b_src: MmaSourceKind::DeviceTensor,
                a_buf: "a".to_owned(),
                b_buf: "b".to_owned(),
                in_dynamic_loop: false,
                compute: Some(Box::new(TileMmaCompute {
                    c_shared: "s_c".to_owned(),
                    a_ty,
                    b_ty,
                    transpose_b: true,
                    lda: BlockExpr::Var("k_dim".to_owned()),
                    ldb: BlockExpr::Var("k_dim".to_owned()),
                    a_offset: BlockExpr::u32_lit(0),
                    b_offset: BlockExpr::u32_lit(0),
                    m_valid: BlockExpr::Var("m_dim".to_owned()),
                    n_valid: BlockExpr::Var("n_dim".to_owned()),
                    zero_init_c: true,
                    direct_dst: Some(TileMmaDirectDst {
                        dst_buf: "c".to_owned(),
                        dst_ty: ScalarType::Bf16,
                        ldc: BlockExpr::Var("n_dim".to_owned()),
                        c_offset: BlockExpr::u32_lit(0),
                        add_inplace: false,
                    }),
                })),
                fast_body: Vec::new(),
                tail_guard: MmaTailGuard::StaticallyFull,
            })],
        }
    }

    #[test]
    fn tile_mma_compute_emits_gfx12_bf16_wmma_and_keeps_scalar_fallback() {
        // 32x32x32 BF16 tile -> emits native RDNA 4 WMMA with #else scalar fallback.
        let k_bf16 = make_mma_kernel(32, 32, 32, ScalarType::Bf16, ScalarType::Bf16);
        let mut src_bf16 = String::new();
        emit_block_kernel_rocm(&mut src_bf16, &k_bf16);
        assert!(
            src_bf16.contains("laminar_rocm::wmma_bf16_16x16x16(_ra, _rb, _acc)"),
            "expected native gfx12 bf16 WMMA call in emitted ROCm source"
        );
        assert!(src_bf16.contains("#if defined(__gfx1201__)"));
        assert!(src_bf16.contains("#else"));

        // 32x32x32 F16 tile -> emits native RDNA 4 F16 WMMA with #else scalar fallback.
        let half_kernel = make_mma_kernel(32, 32, 32, ScalarType::F16, ScalarType::F16);
        let mut half_src = String::new();
        emit_block_kernel_rocm(&mut half_src, &half_kernel);
        assert!(
            half_src.contains("laminar_rocm::wmma_f16_16x16x16(_ra, _rb, _acc)"),
            "expected native gfx12 f16 WMMA call in emitted ROCm source"
        );
        assert!(half_src.contains("laminar_rocm::float16x8_t"));
        assert!(half_src.contains("#if defined(__gfx1201__)"));
        assert!(half_src.contains("#else"));

        // Non-multiple-of-16 tile (8x8x8 BF16) -> keeps scalar FMA path only.
        let k_small = make_mma_kernel(8, 8, 8, ScalarType::Bf16, ScalarType::Bf16);
        let mut src_small = String::new();
        emit_block_kernel_rocm(&mut src_small, &k_small);
        assert!(!src_small.contains("wmma_bf16_16x16x16"));
        assert!(!src_small.contains("wmma_f16_16x16x16"));
        assert!(src_small.contains("fmaf("));

        // F32 16x16x16 tile -> keeps scalar FMA path only.
        let k_f32 = make_mma_kernel(16, 16, 16, ScalarType::F32, ScalarType::F32);
        let mut src_f32 = String::new();
        emit_block_kernel_rocm(&mut src_f32, &k_f32);
        assert!(!src_f32.contains("wmma_bf16_16x16x16"));
        assert!(!src_f32.contains("wmma_f16_16x16x16"));
        assert!(src_f32.contains("fmaf("));
    }
}
