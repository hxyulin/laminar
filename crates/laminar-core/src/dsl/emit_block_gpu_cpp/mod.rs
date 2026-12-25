//! Unified GPU C++ (`CUDA` + `ROCm / HIP`) backend printer for [`BlockKernel`].
//!
//! Eliminates duplication between CUDA (`sm_89` / `sm_120a`) and ROCm HIP (`gfx1201` wave32)
//! while preserving exact dialect-specific intrinsics, PTX/WMMA lowering, and zero-spill output.

mod mma;

use std::{collections::BTreeMap, fmt::Write as _};

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp,
        CommonLeafStmtRef, CopyTileOp, ForStep, LaneStmt, MemSpace, MmaTailGuard, PdlOp,
        ScalarType, SyncOp, SyncScope, VecLoadStore,
    },
    emit_block_common::{
        block_stmts_has_block_reduce, c_binary_op_token, c_swizzle_offset, format_f32_lit,
        format_f64_lit, is_float_block_expr,
    },
    spec::{ArgRole, QuantEncoding},
};

/// Selects between NVIDIA CUDA C++ and AMD ROCm HIP C++ code generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuCppDialect {
    #[cfg_attr(
        not(feature = "backend-cuda"),
        expect(dead_code, reason = "Constructed only when `backend-cuda` is enabled")
    )]
    Cuda { is_sm89: bool, pdl_enabled: bool },
    #[cfg_attr(
        not(feature = "backend-rocm"),
        expect(dead_code, reason = "Constructed only when `backend-rocm` is enabled")
    )]
    Rocm,
}

impl GpuCppDialect {
    pub(super) const fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda { .. })
    }

    pub(super) const fn ns(self) -> &'static str {
        match self {
            Self::Cuda { .. } => "siphon_dsl",
            Self::Rocm => "laminar_rocm",
        }
    }

    pub(super) fn safe_ident(self, name: &str) -> String {
        match (self, name) {
            (
                _,
                "__global__" | "__device__" | "__host__" | "__shared__" | "__constant__"
                | "__restrict__" | "threadIdx" | "blockIdx" | "blockDim" | "gridDim" | "warpSize"
                | "half" | "half2" | "bfloat16",
            )
            | (Self::Cuda { .. }, "nv_bfloat16")
            | (Self::Rocm, "hip_bfloat16") => format!("{name}_v"),
            (_, other) => other.to_owned(),
        }
    }

    pub(super) const fn scalar_type(self, ty: ScalarType) -> &'static str {
        match (self, ty) {
            (_, ScalarType::Bool) => "bool",
            (_, ScalarType::I8) => "int8_t",
            (_, ScalarType::U8 | ScalarType::Fp8E4m3) => "uint8_t",
            (_, ScalarType::I16) => "int16_t",
            (_, ScalarType::U16) | (Self::Rocm, ScalarType::F16 | ScalarType::Bf16) => "uint16_t",
            (Self::Cuda { .. }, ScalarType::F16) => "__half",
            (Self::Cuda { .. }, ScalarType::Bf16) => "__nv_bfloat16",
            (_, ScalarType::I32) => "int",
            (_, ScalarType::U32) => "uint32_t",
            (_, ScalarType::I64) => "int64_t",
            (_, ScalarType::U64) => "uint64_t",
            (_, ScalarType::F32) => "float",
            (_, ScalarType::F64) => "double",
        }
    }

    pub(super) fn block_type(self, ty: BlockType) -> String {
        match ty {
            BlockType::Scalar(s)
            | BlockType::Array { elem: s, .. }
            | BlockType::TileFragment { elem: s, .. } => self.scalar_type(s).to_owned(),
            BlockType::Vector { elem, lanes } => gpu_vec_type(elem, lanes).to_owned(),
        }
    }

    pub(super) const fn zero_lit(self, ty: ScalarType) -> &'static str {
        match (self, ty) {
            (Self::Cuda { .. }, ScalarType::Bf16) => "__float2bfloat16(0.0f)",
            (Self::Cuda { .. }, ScalarType::F16) => "__float2half_rn(0.0f)",
            (_, ScalarType::F32) => "0.0f",
            (_, ScalarType::F64) => "0.0",
            (_, ScalarType::Bool) => "false",
            (Self::Cuda { .. }, _) => "0",
            (Self::Rocm, _) => "0u",
        }
    }

    pub(super) fn f16_to_f32(self, x: &str) -> String {
        match self {
            Self::Cuda { .. } => format!("__half2float({x})"),
            Self::Rocm => format!("laminar_rocm::f16_to_f32({x})"),
        }
    }

    pub(super) fn bf16_to_f32(self, x: &str) -> String {
        match self {
            Self::Cuda { .. } => format!("__bfloat162float({x})"),
            Self::Rocm => format!("laminar_rocm::bf16_to_f32({x})"),
        }
    }

    pub(super) fn f32_to_f16(self, x: &str) -> String {
        match self {
            Self::Cuda { .. } => format!("__float2half_rn({x})"),
            Self::Rocm => format!("laminar_rocm::f32_to_f16({x})"),
        }
    }

    pub(super) fn f32_to_bf16(self, x: &str, rn: bool) -> String {
        match self {
            Self::Cuda { .. } if rn => format!("__float2bfloat16_rn({x})"),
            Self::Cuda { .. } => format!("__float2bfloat16({x})"),
            Self::Rocm => format!("laminar_rocm::f32_to_bf16({x})"),
        }
    }

    pub(super) fn elem_to_f32(self, ty: ScalarType, expr: &str) -> String {
        match ty {
            ScalarType::F16 => self.f16_to_f32(expr),
            ScalarType::Bf16 => self.bf16_to_f32(expr),
            ScalarType::Fp8E4m3 => format!("{}::e4m3_to_f32({expr})", self.ns()),
            _ => format!("static_cast<float>({expr})"),
        }
    }

    pub(super) fn f32_to_elem(self, ty: ScalarType, expr: &str) -> String {
        match ty {
            ScalarType::F16 => self.f32_to_f16(expr),
            ScalarType::Bf16 => self.f32_to_bf16(expr, false),
            ScalarType::F32 => expr.to_owned(),
            other => format!("static_cast<{}>({expr})", self.scalar_type(other)),
        }
    }
}

/// Maps a [`QuantEncoding`] to its `hiprtc`-safe C++ storage type (`uint16_t` for BF16/F16).
#[must_use]
pub(crate) const fn rocm_quant_storage_type(enc: QuantEncoding) -> &'static str {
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

/// Emits a verified [`BlockKernel`] as CUDA C++ or ROCm HIP C++ according to `dialect`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits CUDA/ROCm kernel signature, shared allocations, block body, and launch geometry."
)]
pub(crate) fn emit_block_kernel_gpu_cpp(
    out: &mut String,
    kernel: &BlockKernel,
    dialect: GpuCppDialect,
) -> [u32; 3] {
    let mut var_types = BTreeMap::new();
    let mut sig_params = Vec::with_capacity(kernel.abi.params.len());
    for param in &kernel.abi.params {
        match param {
            KernelAbiParam::Buffer(arg) => {
                let c_ty = match dialect {
                    GpuCppDialect::Cuda { .. } => arg.encoding.cuda_storage_type(),
                    GpuCppDialect::Rocm => rocm_quant_storage_type(arg.encoding),
                };
                let const_q = if arg.read_only { "const " } else { "" };
                let restrict_ok = match dialect {
                    GpuCppDialect::Cuda { pdl_enabled, .. } => {
                        arg.role.allows_cuda_restrict(pdl_enabled)
                            || (arg.role == ArgRole::Output && !arg.read_only)
                    }
                    GpuCppDialect::Rocm => arg.read_only || arg.role == ArgRole::Output,
                };
                let restrict_q = if restrict_ok { " __restrict__" } else { "" };
                sig_params.push(format!(
                    "{const_q}{c_ty}*{restrict_q} {}",
                    dialect.safe_ident(&arg.name)
                ));
            }
            KernelAbiParam::Scalar(s) => {
                var_types.insert(s.name.clone(), ScalarType::from_quant_encoding(s.encoding));
                sig_params.push(format!("{} {}", s.c_type(), dialect.safe_ident(&s.name)));
            }
        }
    }

    let threads = kernel.launch.block_dim[0].max(32);
    let cluster_attr = match dialect {
        GpuCppDialect::Cuda { is_sm89: false, .. } if kernel.launch.cluster_size > 1 => {
            if kernel.launch.cluster_size > 8 {
                format!("SIPHON_CLUSTER16_DIMS({}) ", kernel.launch.cluster_size)
            } else {
                format!("SIPHON_CLUSTER_DIMS({}) ", kernel.launch.cluster_size)
            }
        }
        _ => String::new(),
    };
    let launch_bounds = if kernel.launch.min_blocks_per_sm > 0 {
        format!(
            "__launch_bounds__({threads}, {})",
            kernel.launch.min_blocks_per_sm
        )
    } else {
        format!("__launch_bounds__({threads})")
    };
    let banner = match dialect {
        GpuCppDialect::Cuda { .. } => "// Lowered via Laminar BlockIr (4-pass verified)",
        GpuCppDialect::Rocm => {
            "// Lowered via Laminar BlockIr -> ROCm HIP (4-pass verified, gfx1201 wave32)"
        }
    };
    let _ = writeln!(
        out,
        "\n{banner}\nextern \"C\" __global__ {cluster_attr}{launch_bounds} void {}(\n    {}\n) {{",
        kernel.name,
        sig_params.join(",\n    ")
    );

    let mut has_shared_inits = false;
    for alloc in &kernel.shared_allocs {
        let ty = dialect.scalar_type(alloc.elem_ty);
        let sname = dialect.safe_ident(&alloc.name);
        let _ = writeln!(out, "    __shared__ {ty} {sname}[{}];", alloc.count);
        has_shared_inits |= alloc.init_values.is_some();
    }
    if has_shared_inits {
        let _ = writeln!(
            out,
            "    {{\n        const uint32_t _lam_tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             \x20       const uint32_t _lam_nt = blockDim.x * blockDim.y * blockDim.z;"
        );
        for alloc in &kernel.shared_allocs {
            if let Some(vals) = &alloc.init_values {
                let sname = dialect.safe_ident(&alloc.name);
                let lits: Vec<String> = vals.iter().map(|&v| format!("{v:.9}f")).collect();
                let assign =
                    dialect.f32_to_elem(alloc.elem_ty, &format!("_lam_init_{sname}[_lam_i]"));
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
        .max(1)
        .saturating_mul(kernel.launch.block_dim[1].max(1))
        .saturating_mul(kernel.launch.block_dim[2].max(1));
    let mut ctx = GpuCppPrinter {
        dialect,
        var_types,
        frag_info: BTreeMap::new(),
        reduce_id: 0,
        block_threads,
    };
    ctx.emit_block_stmts(out, &kernel.body, 1);

    let _ = writeln!(out, "}}");
    kernel.launch.default_grid
}

pub(super) struct GpuCppPrinter {
    pub(super) dialect: GpuCppDialect,
    pub(super) var_types: BTreeMap<String, ScalarType>,
    /// `(rows, cols, elem_ty, use_hw_mma_layout, use_2x2_warp_tiling)`
    pub(super) frag_info: BTreeMap<String, (u8, u8, ScalarType, bool, bool)>,
    pub(super) reduce_id: usize,
    pub(super) block_threads: u32,
}

impl GpuCppPrinter {
    fn emit_common_leaf(&mut self, out: &mut String, leaf: CommonLeafStmtRef<'_>, pad: &str) {
        match leaf {
            CommonLeafStmtRef::Let { name, ty, expr } => {
                if let BlockType::Scalar(st) = ty {
                    self.var_types.insert(name.to_owned(), st);
                }
                let cty = self.dialect.block_type(ty);
                let sname = self.dialect.safe_ident(name);
                let rhs = self.emit_expr(expr);
                let _ = writeln!(out, "{pad}{cty} {sname} = {rhs};");
            }
            CommonLeafStmtRef::LocalArray { name, elem_ty, len } => {
                let cty = self.dialect.scalar_type(elem_ty);
                let sname = self.dialect.safe_ident(name);
                let _ = writeln!(out, "{pad}{cty} {sname}[{len}];");
            }
            CommonLeafStmtRef::Assign { name, expr } => {
                let sname = self.dialect.safe_ident(name);
                let rhs = self.emit_expr(expr);
                let _ = writeln!(out, "{pad}{sname} = {rhs};");
            }
            CommonLeafStmtRef::Store {
                buf, index, value, ..
            } => {
                let sbuf = self.dialect.safe_ident(buf);
                let idx = self.emit_expr(index);
                let val = self.emit_expr(value);
                let _ = writeln!(out, "{pad}{sbuf}[{idx}] = {val};");
            }
            CommonLeafStmtRef::VecStore(vs) => self.emit_vec_store(out, vs, pad),
            CommonLeafStmtRef::AtomicRmw {
                dst,
                buf,
                elem_ty,
                index,
                value,
                op,
                ..
            } => self.emit_atomic_rmw(out, dst, buf, elem_ty, index, value, op, pad),
            CommonLeafStmtRef::Comment(c) => {
                let _ = writeln!(out, "{pad}// {c}");
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits C++ for-loop header shared by UniformFor, LaneFor, and LaneStmt::For."
    )]
    fn emit_for_header(
        &mut self,
        out: &mut String,
        pad: &str,
        var: &str,
        ty: ScalarType,
        start: &BlockExpr,
        end: &BlockExpr,
        step: &ForStep,
        unroll: Option<u32>,
    ) {
        self.var_types.insert(var.to_owned(), ty);
        let cty = self.dialect.scalar_type(ty);
        let svar = self.dialect.safe_ident(var);
        let s = self.emit_expr(start);
        let e = self.emit_expr(end);
        if let Some(u) = unroll {
            if u == 0 {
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
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches all BlockStmt variants into CUDA/ROCm C++ source."
    )]
    pub(super) fn emit_block_stmts(
        &mut self,
        out: &mut String,
        stmts: &[BlockStmt],
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            if let Some(leaf) = stmt.as_common_leaf() {
                self.emit_common_leaf(out, leaf, &pad);
                continue;
            }
            match stmt {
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
                    self.emit_for_header(out, &pad, var, *ty, start, end, step, *unroll);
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
                    self.emit_for_header(out, &pad, var, *ty, start, end, step, *unroll);
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::Sync(op) => emit_sync(out, self.dialect, op, &pad),
                BlockStmt::BlockReduce {
                    dst,
                    op,
                    value,
                    scratch,
                    width,
                    trailing_barrier,
                } => {
                    self.var_types.insert(dst.clone(), ScalarType::F32);
                    let sdst = self.dialect.safe_ident(dst);
                    let sscr = self.dialect.safe_ident(scratch);
                    let val = self.emit_expr(value);
                    let rid = self.reduce_id;
                    self.reduce_id += 1;
                    let warps = (*width).max(32).div_ceil(32);
                    let init_lit = match op {
                        BlockReduceOp::Sum => "0.0f",
                        BlockReduceOp::Max => "-3.402823466e38f",
                        BlockReduceOp::Min => "3.402823466e38f",
                    };
                    let warp_fn = self.emit_warp_reduce_call(*op, &format!("_rv_{rid}"));
                    let comb = match op {
                        BlockReduceOp::Sum => format!("_rtot_{rid} += {sscr}[_rw_{rid}]"),
                        BlockReduceOp::Max => {
                            format!("_rtot_{rid} = fmaxf(_rtot_{rid}, {sscr}[_rw_{rid}])")
                        }
                        BlockReduceOp::Min => {
                            format!("_rtot_{rid} = fminf(_rtot_{rid}, {sscr}[_rw_{rid}])")
                        }
                    };
                    let _ = writeln!(
                        out,
                        "{pad}float _rv_{rid} = {val};\n\
                         {pad}_rv_{rid} = {warp_fn};\n\
                         {pad}if ((threadIdx.x & 31u) == 0u) {sscr}[threadIdx.x >> 5u] = _rv_{rid};\n\
                         {pad}__syncthreads();\n\
                         {pad}if (threadIdx.x == 0u) {{\n\
                         {pad}    float _rtot_{rid} = {init_lit};\n\
                         {pad}    #pragma unroll\n\
                         {pad}    for (uint32_t _rw_{rid} = 0u; _rw_{rid} < {warps}u; ++_rw_{rid}) {comb};\n\
                         {pad}    _laminar_br_out = _rtot_{rid};\n\
                         {pad}}}\n\
                         {pad}__syncthreads();\n\
                         {pad}float {sdst} = _laminar_br_out;"
                    );
                    if *trailing_barrier {
                        let _ = writeln!(out, "{pad}__syncthreads();");
                    }
                }
                BlockStmt::AsyncCopy(ac) => self.emit_async_copy(out, ac, &pad),
                BlockStmt::MmaTile(mma) => match &mma.tail_guard {
                    MmaTailGuard::StaticallyFull => {
                        if self.dialect.is_cuda() {
                            let _ = writeln!(
                                out,
                                "{pad}// MmaTile `{}` fast path ({}x{}x{}, A={}, B={})",
                                mma.label, mma.m, mma.n, mma.k, mma.a_buf, mma.b_buf
                            );
                        }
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
                        if self.dialect.is_cuda() {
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
                        } else {
                            if let Some(comp) = &mma.compute {
                                self.emit_tile_mma_compute(out, mma, comp, indent);
                            }
                            if !mma.fast_body.is_empty() {
                                self.emit_block_stmts(out, &mma.fast_body, indent);
                            }
                        }
                    }
                },
                BlockStmt::CopyTile(ct) => self.emit_copy_tile(out, ct, indent),
                BlockStmt::FragZero {
                    name,
                    rows,
                    cols,
                    elem_ty,
                } => self.emit_frag_zero(out, name, *rows, *cols, *elem_ty, indent),
                BlockStmt::MmaAccum(ma) => self.emit_mma_accum(out, ma, indent),
                BlockStmt::FragStore(fs) => self.emit_frag_store(out, fs, indent),
                BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                    let _ = writeln!(out, "{pad}// [unreachable: comptime specialized by Pass 0]");
                }
                BlockStmt::Pdl(op) => {
                    if let GpuCppDialect::Cuda {
                        pdl_enabled: true, ..
                    } = self.dialect
                    {
                        match op {
                            PdlOp::Wait => {
                                let _ = writeln!(out, "{pad}siphon_dsl::pdl_wait();");
                            }
                            PdlOp::Trigger => {
                                let _ = writeln!(out, "{pad}siphon_dsl::pdl_trigger();");
                            }
                        }
                    }
                }
                _ => unreachable!("handled by as_common_leaf"),
            }
        }
    }

    fn emit_lane_stmts(&mut self, out: &mut String, stmts: &[LaneStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            if let Some(leaf) = stmt.as_common_leaf() {
                self.emit_common_leaf(out, leaf, &pad);
                continue;
            }
            match stmt {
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
                    self.emit_for_header(out, &pad, var, *ty, start, end, step, *unroll);
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                    let _ = writeln!(out, "{pad}// [unreachable: comptime specialized by Pass 0]");
                }
                _ => unreachable!("handled by as_common_leaf"),
            }
        }
    }

    fn emit_async_copy(&self, out: &mut String, ac: &AsyncCopyOp, pad: &str) {
        match (self.dialect, ac) {
            (
                GpuCppDialect::Cuda { .. },
                AsyncCopyOp::Copy {
                    dst_shared,
                    dst_index,
                    src_global,
                    src_index,
                    bytes,
                    ..
                },
            ) => {
                let sd = self.dialect.safe_ident(dst_shared);
                let sg = self.dialect.safe_ident(src_global);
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
            (GpuCppDialect::Cuda { .. }, AsyncCopyOp::CommitGroup) => {
                let _ = writeln!(out, "{pad}asm volatile(\"cp.async.commit_group;\\n\");");
            }
            (GpuCppDialect::Cuda { .. }, AsyncCopyOp::WaitGroup { pending }) => {
                let _ = writeln!(
                    out,
                    "{pad}asm volatile(\"cp.async.wait_group {pending};\\n\");"
                );
            }
            (
                GpuCppDialect::Rocm,
                AsyncCopyOp::Copy {
                    dst_shared,
                    dst_index,
                    src_global,
                    src_index,
                    bytes,
                    ..
                },
            ) => {
                let sd = self.dialect.safe_ident(dst_shared);
                let di = self.emit_expr(dst_index);
                let sg = self.dialect.safe_ident(src_global);
                let si = self.emit_expr(src_index);
                let vec_t = match bytes {
                    16 => "uint4",
                    8 => "uint2",
                    _ => "uint32_t",
                };
                let _ = writeln!(
                    out,
                    "{pad}*reinterpret_cast<{vec_t}*>(&{sd}[{di}]) = *reinterpret_cast<const {vec_t}*>(&{sg}[{si}]);"
                );
            }
            (GpuCppDialect::Rocm, AsyncCopyOp::CommitGroup | AsyncCopyOp::WaitGroup { .. }) => {}
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits CUDA/ROCm cooperative CopyTile loops with swizzle and predication."
    )]
    fn emit_copy_tile(&self, out: &mut String, ct: &CopyTileOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src_buf = self.dialect.safe_ident(&ct.src_buf);
        let dst_buf = self.dialect.safe_ident(&ct.dst_buf);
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
            c_swizzle_offset(ct.swizzle, "_r", "_c", "_src_st")
        } else {
            "static_cast<size_t>(_r) * static_cast<size_t>(_src_st) + static_cast<size_t>(_c)"
                .to_owned()
        };
        let dst_rel = if swizzle_dst {
            c_swizzle_offset(ct.swizzle, "_r", "_c", "_dst_st")
        } else {
            "static_cast<size_t>(_r) * static_cast<size_t>(_dst_st) + static_cast<size_t>(_c)"
                .to_owned()
        };
        let zero = self.dialect.zero_lit(ct.elem_ty);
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
                 {pad1}if (_can_vec16) {{",
                ct.cols
            );
            if self.dialect.is_cuda()
                && ct.src_space == MemSpace::Global
                && ct.dst_space == MemSpace::Shared
            {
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
                     {pad1}        {vec_assign}\n\
                     {pad1}    }}\n\
                     #endif"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{pad1}    for (uint32_t _vi = _tid; _vi < {total_vec}u; _vi += _nt) {{\n\
                     {pad1}        const uint32_t _r = _vi / {vec_cols}u;\n\
                     {pad1}        const uint32_t _c = (_vi % {vec_cols}u) * {elems_per_16b}u;\n\
                     {pad1}        {vec_assign}\n\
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

    fn emit_vec_store(&self, out: &mut String, vs: &VecLoadStore, pad: &str) {
        let vty = gpu_vec_type(vs.elem_ty, vs.lanes);
        let sbuf = self.dialect.safe_ident(&vs.buf);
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

    fn emit_warp_reduce_call(&self, op: BlockReduceOp, arg: &str) -> String {
        let ns = self.dialect.ns();
        match (self.dialect, op) {
            (_, BlockReduceOp::Sum) => format!("{ns}::warp_sum_f32({arg})"),
            (_, BlockReduceOp::Max) => format!("{ns}::warp_max_f32({arg})"),
            (GpuCppDialect::Rocm, BlockReduceOp::Min) => format!("{ns}::warp_min_f32({arg})"),
            (GpuCppDialect::Cuda { .. }, BlockReduceOp::Min) => format!(
                "([&](float _v) {{ for (int _o = 16; _o > 0; _o >>= 1) _v = fminf(_v, __shfl_xor_sync(0xffffffffu, _v, _o)); return _v; }})({arg})"
            ),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits CUDA/ROCm C++ expressions for all BlockExpr variants."
    )]
    pub(super) fn emit_expr(&self, expr: &BlockExpr) -> String {
        let ns = self.dialect.ns();
        match expr {
            BlockExpr::IntLit(v, ScalarType::I64) => format!("{v}LL"),
            BlockExpr::IntLit(v, _) => format!("{v}"),
            BlockExpr::UIntLit(v, ScalarType::U64) => format!("{v}ULL"),
            BlockExpr::UIntLit(v, _) => format!("{v}u"),
            BlockExpr::FloatLit(v, ScalarType::F64) => format_f64_lit(*v),
            BlockExpr::FloatLit(v, ScalarType::F16) => self.dialect.f32_to_f16(&format_f32_lit(*v)),
            BlockExpr::FloatLit(v, ScalarType::Bf16) => {
                self.dialect.f32_to_bf16(&format_f32_lit(*v), true)
            }
            BlockExpr::FloatLit(v, _) => format_f32_lit(*v),
            BlockExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_owned(),
            BlockExpr::Var(name) => self.dialect.safe_ident(name),
            BlockExpr::Builtin(b) => match b {
                BlockBuiltin::BlockIdxX => "blockIdx.x",
                BlockBuiltin::BlockIdxY => "blockIdx.y",
                BlockBuiltin::BlockIdxZ => "blockIdx.z",
                BlockBuiltin::ThreadIdxX => "threadIdx.x",
                BlockBuiltin::ThreadIdxY => "threadIdx.y",
                BlockBuiltin::ThreadIdxZ => "threadIdx.z",
                BlockBuiltin::BlockDimX => "blockDim.x",
                BlockBuiltin::GridDimX => "gridDim.x",
                BlockBuiltin::GridDimY => "gridDim.y",
                BlockBuiltin::WarpId => "(threadIdx.x >> 5u)",
                BlockBuiltin::LaneId => "(threadIdx.x & 31u)",
            }
            .to_owned(),
            BlockExpr::Cast { expr, to } => {
                let inner = self.emit_expr(expr);
                match to {
                    ScalarType::Bf16 => self
                        .dialect
                        .f32_to_bf16(&format!("static_cast<float>({inner})"), true),
                    ScalarType::F16 => self
                        .dialect
                        .f32_to_f16(&format!("static_cast<float>({inner})")),
                    other => format!("static_cast<{}>({inner})", self.dialect.scalar_type(*other)),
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
                        0 => format!("{ns}::bf16_lo(({v}).x)"),
                        1 => format!("{ns}::bf16_hi(({v}).x)"),
                        2 => format!("{ns}::bf16_lo(({v}).y)"),
                        _ => format!("{ns}::bf16_hi(({v}).y)"),
                    };
                }
                let x = self.emit_expr(expr);
                match op {
                    CodecConvertOp::Bf16ToF32 => self.dialect.bf16_to_f32(&x),
                    CodecConvertOp::F32ToBf16 => self.dialect.f32_to_bf16(&x, true),
                    CodecConvertOp::F16ToF32 => self.dialect.f16_to_f32(&x),
                    CodecConvertOp::F32ToF16 => self.dialect.f32_to_f16(&x),
                    CodecConvertOp::E4m3ToF32 => {
                        format!("{ns}::e4m3_to_f32(static_cast<uint8_t>({x}))")
                    }
                    CodecConvertOp::F32ToE4m3 => format!("{ns}::f32_to_fp8_e4m3_bits({x})"),
                    CodecConvertOp::E2m1NibbleToF32 => {
                        format!("{ns}::e2m1_to_f32(static_cast<uint32_t>({x}) & 0xFu)")
                    }
                    CodecConvertOp::F32ToE2m1Nibble => format!("{ns}::f32_to_e2m1_nibble({x})"),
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
                        format!("{ns}::float_to_ordered_u32(static_cast<float>({x}))")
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
                    BlockUnaryOp::FastExp2 => format!("{ns}::fast_exp2_f32({x})"),
                    BlockUnaryOp::Log => format!("logf({x})"),
                    BlockUnaryOp::Tanh => format!("tanhf({x})"),
                    BlockUnaryOp::Sigmoid => format!("{ns}::fast_sigmoid_f32({x})"),
                    BlockUnaryOp::Silu => format!("{ns}::fast_silu_f32({x})"),
                    BlockUnaryOp::Floor => format!("floorf({x})"),
                    BlockUnaryOp::Ceil => format!("ceilf({x})"),
                    BlockUnaryOp::RoundEven => format!("rintf({x})"),
                    BlockUnaryOp::Sin if self.dialect.is_cuda() => format!("__sinf({x})"),
                    BlockUnaryOp::Cos if self.dialect.is_cuda() => format!("__cosf({x})"),
                    BlockUnaryOp::Sin => format!("sinf({x})"),
                    BlockUnaryOp::Cos => format!("cosf({x})"),
                }
            }
            BlockExpr::Binary { op, lhs, rhs } => {
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                match op {
                    BlockBinaryOp::Min => {
                        if is_float_block_expr(lhs, &self.var_types)
                            || is_float_block_expr(rhs, &self.var_types)
                        {
                            format!("fminf({l}, {r})")
                        } else {
                            format!("(({l}) < ({r}) ? ({l}) : ({r}))")
                        }
                    }
                    BlockBinaryOp::Max => {
                        if is_float_block_expr(lhs, &self.var_types)
                            || is_float_block_expr(rhs, &self.var_types)
                        {
                            format!("fmaxf({l}, {r})")
                        } else {
                            format!("(({l}) > ({r}) ? ({l}) : ({r}))")
                        }
                    }
                    BlockBinaryOp::Pow => format!("powf({l}, {r})"),
                    other => format!("({l} {} {r})", c_binary_op_token(*other)),
                }
            }
            BlockExpr::Fma { a, b, c } => format!(
                "fmaf({}, {}, {})",
                self.emit_expr(a),
                self.emit_expr(b),
                self.emit_expr(c)
            ),
            BlockExpr::Dot4I8 { a, b, acc } => match self.dialect {
                GpuCppDialect::Cuda { .. } => format!(
                    "__dp4a(static_cast<int>({}), static_cast<int>({}), static_cast<int>({}))",
                    self.emit_expr(a),
                    self.emit_expr(b),
                    self.emit_expr(acc)
                ),
                GpuCppDialect::Rocm => format!(
                    "__builtin_amdgcn_sdot4(static_cast<int>({}), static_cast<int>({}), static_cast<int>({}), false)",
                    self.emit_expr(a),
                    self.emit_expr(b),
                    self.emit_expr(acc)
                ),
            },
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
                format!(
                    "{}[{}]",
                    self.dialect.safe_ident(buf),
                    self.emit_expr(index)
                )
            }
            BlockExpr::VecLoad(vl) => {
                let vty = gpu_vec_type(vl.elem_ty, vl.lanes);
                format!(
                    "(*reinterpret_cast<const {vty}*>(&{}[{}]))",
                    self.dialect.safe_ident(&vl.buf),
                    self.emit_expr(&vl.index)
                )
            }
            BlockExpr::VecExtract { vec, elem_ty, lane } => {
                let v = self.emit_expr(vec);
                let extract_u16 = match *lane {
                    0 => format!("static_cast<uint16_t>(({v}).x & 0xffffu)"),
                    1 => format!("static_cast<uint16_t>(({v}).x >> 16u)"),
                    2 => format!("static_cast<uint16_t>(({v}).y & 0xffffu)"),
                    _ => format!("static_cast<uint16_t>(({v}).y >> 16u)"),
                };
                match (self.dialect, elem_ty) {
                    (GpuCppDialect::Cuda { .. }, ScalarType::Bf16) => {
                        format!("__ushort_as_bfloat16({extract_u16})")
                    }
                    (GpuCppDialect::Rocm, ScalarType::Bf16 | ScalarType::F16) => extract_u16,
                    _ => {
                        let comp = ["x", "y", "z", "w"][usize::from((*lane).min(3))];
                        format!("(({v}).{comp})")
                    }
                }
            }
            BlockExpr::QuantRead(q) => self.emit_quant_read(q),
            BlockExpr::WarpShuffleXor { value, mask } => match self.dialect {
                GpuCppDialect::Cuda { .. } => format!(
                    "__shfl_xor_sync(0xffffffffu, {}, {})",
                    self.emit_expr(value),
                    self.emit_expr(mask)
                ),
                GpuCppDialect::Rocm => format!(
                    "__shfl_xor({}, {}, 32)",
                    self.emit_expr(value),
                    self.emit_expr(mask)
                ),
            },
            BlockExpr::WarpReduce { op, value } => {
                let v = self.emit_expr(value);
                self.emit_warp_reduce_call(*op, &v)
            }
        }
    }

    fn emit_quant_read(&self, q: &BlockQuantAccess) -> String {
        let ns = self.dialect.ns();
        let dbase = self.emit_expr(&q.data_base);
        let sbase = self.emit_expr(&q.scale_base);
        let bi = self.emit_expr(&q.block_index);
        let nb = self.emit_expr(&q.n_blocks);
        let eib = self.emit_expr(&q.elem_in_block);
        let byte_idx = format!("({dbase} + ({bi}) * 8ULL + (({eib}) >> 1u))");
        let shift = format!("((({eib}) & 1u) << 2u)");
        let nib = format!(
            "((static_cast<uint32_t>({}[{byte_idx}]) >> {shift}) & 0xFu)",
            self.dialect.safe_ident(&q.data_buf)
        );
        let sc = format!(
            "{ns}::e4m3_to_f32({}[{sbase} + ({bi})])",
            self.dialect.safe_ident(&q.scale_buf)
        );
        let full_sc = match &q.outer_scale {
            Some(os) => format!("({sc} * ({}))", self.emit_expr(os)),
            None => sc,
        };
        let val = format!("({ns}::e2m1_to_f32({nib}) * {full_sc})");
        if q.predicated {
            format!("((({bi}) < ({nb})) ? {val} : 0.0f)")
        } else {
            val
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits CUDA/HIP atomicAdd for both BlockStmt and LaneStmt AtomicRmw."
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
        let sbuf = self.dialect.safe_ident(buf);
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
            let sd = self.dialect.safe_ident(d);
            let _ = writeln!(out, "{pad}{sd} = {call};");
        } else {
            let _ = writeln!(out, "{pad}{call};");
        }
    }
}

fn emit_sync(out: &mut String, dialect: GpuCppDialect, op: &SyncOp, pad: &str) {
    if dialect.is_cuda()
        && let Some(pending) = op.synthesized.cuda_drain_async_groups
    {
        let _ = writeln!(out, "{pad}asm volatile(\"cp.async.commit_group;\\n\");");
        let _ = writeln!(
            out,
            "{pad}asm volatile(\"cp.async.wait_group {pending};\\n\");"
        );
    }
    match (dialect, op.scope) {
        (GpuCppDialect::Cuda { .. }, SyncScope::Warp) => {
            let _ = writeln!(out, "{pad}__syncwarp();");
        }
        (GpuCppDialect::Rocm, SyncScope::Warp) => {
            let _ = writeln!(out, "{pad}__builtin_amdgcn_wave_barrier();");
        }
        (GpuCppDialect::Cuda { .. }, SyncScope::Cluster) => {
            let _ = writeln!(
                out,
                "{pad}asm volatile(\"barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n\");"
            );
        }
        (_, SyncScope::Cta) | (GpuCppDialect::Rocm, SyncScope::Cluster) => {
            let _ = writeln!(out, "{pad}__syncthreads();");
        }
        (_, SyncScope::Device) => {
            let _ = writeln!(out, "{pad}__threadfence();");
        }
    }
}

const fn gpu_vec_type(elem: ScalarType, lanes: u8) -> &'static str {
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
