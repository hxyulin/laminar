//! WebGPU WGSL 1.0 lowerer (`TargetArch::WebGpu`) and canonical quantized LLM inference
//! shader suite for browser (`wasm32` WebGPU) and native `wgpu` (Metal / Vulkan / DX12).
//!
//! All emitted shaders use strictly portable **WGSL 1.0** with **zero optional extensions**
//! (`shader-f16` and `subgroups` are not required), 4-byte-aligned `u32`/`f32` storage buffers,
//! and core `unpack2x16float` / `extractBits` instructions so they compile cleanly across
//! Chrome, Edge, Safari, Firefox, Apple Metal, NVIDIA Vulkan, AMD RADV, and Windows DX12.

use std::fmt::Write as _;

use crate::{
    dsl::{
        EmittedKernelSource, TargetArch,
        emit_block_wgsl::{WGSL_CANONICAL_HELPERS, emit_block_kernel_wgsl, wgsl_safe_ident},
        spec::{KernelBody, KernelProgram},
        try_lower_to_block_ir,
    },
    target::TargetSpec,
};

/// Complete set of Laminar-emitted WGSL 1.0 compute shaders for quantized Transformer decode
/// (`Q4_0` group-32 trunk weights + `Q8_0` group-32 tied embeddings/LM-head, parameterless
/// RMSNorm, half-split RoPE, QK-Norm, per-KV-head Value Residual, GQA causal attention +
/// per-head AttnGate, `ReLU²` MLP, `x0`-skip, and BranchScale).
#[derive(Debug, Clone)]
pub struct WebGpuLlmShaderSet {
    /// Dequantizes token `tok_id` from a `Q8_0` sharded `wte` table into `x` and `x0`.
    pub wte_lookup_q8_0: &'static str,
    /// Indirect `Q8_0` `wte` lookup reading `tok_id = tok_buf[tok_slot]` directly on GPU (enables multi-token GPU-chained decode).
    pub wte_lookup_q8_0_indirect: &'static str,
    /// `x[i] = lam_r * x[i] + lam_0 * x0[i]`.
    pub x0_skip: &'static str,
    /// Parameterless RMSNorm (`eps = 1e-6`) with 256-thread workgroup reduction.
    pub rmsnorm: &'static str,
    /// Workgroup-parallel `Q4_0` group-32 matrix-vector product (`4` output rows / 128 threads, 32-lane coalesced SIMD + `x_tile` SMEM).
    pub q4_0_matvec: &'static str,
    /// Fused `Q4_0` group-32 matrix-vector product with epilogue (`0`=store, `1`=ReLU², `2`=residual `alpha*y`).
    pub q4_0_matvec_fused: &'static str,
    /// Workgroup-parallel `Q8_0` group-32 matrix-vector product (`4` output rows / 128 threads, 32-lane coalesced SIMD + `x_tile` SMEM).
    pub q8_0_matvec: &'static str,
    /// Fused half-split RoPE + per-head QK-Norm + Layer-0 `v0` capture / Value-Residual + KV write.
    pub rope_qknorm_vres_kv: &'static str,
    /// Fused online-softmax GQA causal attention + per-head `2 * sigmoid(c_gate · h)` AttnGate.
    pub gqa_decode_attn_gate: &'static str,
    /// In-place `ReLU²` activation (`max(x, 0)^2`).
    pub relu2: &'static str,
    /// In-place `x[i] += alpha * y[i]`.
    pub scale_add: &'static str,
    /// Single-workgroup `argmax` over `logits[vocab_size]` -> 1 `u32` (4-byte readback for greedy decode).
    pub argmax_f32: &'static str,
}

impl WebGpuLlmShaderSet {
    /// Iterates `(name, wgsl_source)` over every shader in the bundle (for `naga` validation / caching).
    #[must_use]
    pub const fn all(&self) -> [(&'static str, &'static str); 12] {
        [
            ("wte_lookup_q8_0", self.wte_lookup_q8_0),
            ("wte_lookup_q8_0_indirect", self.wte_lookup_q8_0_indirect),
            ("x0_skip", self.x0_skip),
            ("rmsnorm", self.rmsnorm),
            ("q4_0_matvec", self.q4_0_matvec),
            ("q4_0_matvec_fused", self.q4_0_matvec_fused),
            ("q8_0_matvec", self.q8_0_matvec),
            ("rope_qknorm_vres_kv", self.rope_qknorm_vres_kv),
            ("gqa_decode_attn_gate", self.gqa_decode_attn_gate),
            ("relu2", self.relu2),
            ("scale_add", self.scale_add),
            ("argmax_f32", self.argmax_f32),
        ]
    }
}

/// Returns Laminar's canonical portable WGSL 1.0 Transformer inference shader suite.
#[must_use]
pub const fn emit_webgpu_llm_shaders() -> WebGpuLlmShaderSet {
    WebGpuLlmShaderSet {
        wte_lookup_q8_0: WGSL_WTE_LOOKUP_Q8_0,
        wte_lookup_q8_0_indirect: WGSL_WTE_LOOKUP_Q8_0_INDIRECT,
        x0_skip: WGSL_X0_SKIP,
        rmsnorm: WGSL_RMSNORM,
        q4_0_matvec: WGSL_Q4_0_MATVEC,
        q4_0_matvec_fused: WGSL_Q4_0_MATVEC_FUSED,
        q8_0_matvec: WGSL_Q8_0_MATVEC,
        rope_qknorm_vres_kv: WGSL_ROPE_QKNORM_VRES_KV,
        gqa_decode_attn_gate: WGSL_GQA_DECODE_ATTN_GATE,
        relu2: WGSL_RELU2,
        scale_add: WGSL_SCALE_ADD,
        argmax_f32: WGSL_ARGMAX_F32,
    }
}

/// Complete portable WGSL 1.0 BF16-weight / FP32-activation dense GQA decoder shader suite
/// (supports Llama 3, Qwen 2/3, Gemma 2/3 with SWA + softcap, Mistral, and generic `DecoderArchSpec`).
#[derive(Debug, Clone)]
pub struct WebGpuBf16DecoderShaderSet {
    /// Multi-token BF16 embedding table lookup with optional `embed_scale`.
    pub bf16_embed_lookup: &'static str,
    /// Multi-row weighted RMSNorm over FP32 activations with packed BF16 weights (`plus_one` flag).
    pub rmsnorm_bf16_w: &'static str,
    /// Coalesced 32-lane SIMD packed-BF16 weight GEMV/GEMM (`W[N, K] * X[M, K] -> Y[M, N]`) with optional residual add, scale, and softcap.
    pub gemm_bf16_f32: &'static str,
    /// Elementwise FFN/gate activation (`0`=SwiGLU, `1`=GeGLU-tanh, `2`=ReLU², `3`=sigmoid-gate).
    pub act_mul_f32: &'static str,
    /// In-place scaled residual add (`x[i] += alpha * y[i]`).
    pub add_inplace_f32: &'static str,
    /// Multi-row QK-Norm (none / weighted BF16 / weightless) + RoPE (none / half-split / interleaved) + global/SWA KV append.
    pub rope_qknorm_kv_f32: &'static str,
    /// Multi-row causal & SWA sliding-window online FlashAttention with optional softcap (`head_dim <= 256`).
    pub gqa_attn_f32: &'static str,
    /// Multi-row FP32 argmax (`[rows, vocab] -> [rows]`).
    pub argmax_rows_f32: &'static str,
}

impl WebGpuBf16DecoderShaderSet {
    /// Iterates `(name, wgsl_source)` over every shader in the BF16 decoder suite.
    #[must_use]
    pub const fn all(&self) -> [(&'static str, &'static str); 8] {
        [
            ("bf16_embed_lookup", self.bf16_embed_lookup),
            ("rmsnorm_bf16_w", self.rmsnorm_bf16_w),
            ("gemm_bf16_f32", self.gemm_bf16_f32),
            ("act_mul_f32", self.act_mul_f32),
            ("add_inplace_f32", self.add_inplace_f32),
            ("rope_qknorm_kv_f32", self.rope_qknorm_kv_f32),
            ("gqa_attn_f32", self.gqa_attn_f32),
            ("argmax_rows_f32", self.argmax_rows_f32),
        ]
    }
}

/// Returns Laminar's canonical portable WGSL 1.0 BF16-weight dense decoder shader suite.
#[must_use]
pub const fn emit_webgpu_bf16_decoder_shaders() -> WebGpuBf16DecoderShaderSet {
    WebGpuBf16DecoderShaderSet {
        bf16_embed_lookup: WGSL_BF16_EMBED_LOOKUP,
        rmsnorm_bf16_w: WGSL_RMSNORM_BF16_W,
        gemm_bf16_f32: WGSL_GEMM_BF16_F32,
        act_mul_f32: WGSL_ACT_MUL_F32,
        add_inplace_f32: WGSL_ADD_INPLACE_F32,
        rope_qknorm_kv_f32: WGSL_ROPE_QKNORM_KV_F32,
        gqa_attn_f32: WGSL_GQA_ATTN_F32,
        argmax_rows_f32: WGSL_ARGMAX_ROWS_F32,
    }
}

/// Lowers any Laminar [`KernelProgram`] into WebGPU WGSL 1.0 compute source.
pub fn emit_wgsl(
    program: &KernelProgram,
    target: &TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    let entry_symbol = wgsl_safe_ident(program.entry_symbol.as_deref().unwrap_or(&program.name));
    let mut src = String::with_capacity(4096);
    let _ = writeln!(
        src,
        "// Auto-generated by Laminar WebGPU WGSL 1.0 Backend\n\
         // Program: {} | Target: {}",
        program.name, target.id
    );

    let (launch_grid, launch_block) = if let Some(res) = try_lower_to_block_ir(program) {
        let (mut bk, _) = res?;
        bk.name.clone_from(&entry_symbol);
        src.push_str(WGSL_CANONICAL_HELPERS);
        emit_block_kernel_wgsl(&mut src, &bk)
    } else {
        match &program.body {
            KernelBody::Contract(c)
                if matches!(
                    c.geometry,
                    crate::dsl::contract_ir::ContractGeometry::DenseGemv { .. }
                ) =>
            {
                src.push_str(WGSL_Q4_0_MATVEC);
                ([1, 1, 1], [64, 1, 1])
            }
            KernelBody::Custom(custom) => {
                if let Some(fallback) = &custom.fallback_op {
                    let mut fb = program.clone();
                    fb.entry_symbol = Some(entry_symbol);
                    fb.body = (**fallback).clone();
                    return emit_wgsl(&fb, target);
                }
                emit_wgsl_generic_stub(&mut src, &entry_symbol)
            }
            _ => emit_wgsl_generic_stub(&mut src, &entry_symbol),
        }
    };

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch: TargetArch::WebGpu,
        file_ext: "wgsl".to_owned(),
        entry_symbol,
        source: src,
        compile_flags: vec!["--wgsl-version=1.0".to_owned()],
        launch_grid,
        launch_block,
        dynamic_smem_bytes: 0,
        pdl_safe: true,
    })
}

fn emit_wgsl_generic_stub(out: &mut String, entry: &str) -> ([u32; 3], [u32; 3]) {
    let _ = writeln!(
        out,
        "\nstruct Params {{\n\
         \x20   count: u32,\n\
         \x20   _pad0: u32,\n\
         \x20   _pad1: u32,\n\
         \x20   _pad2: u32,\n\
         }};\n\
         @group(0) @binding(0) var<storage, read> src: array<f32>;\n\
         @group(0) @binding(1) var<storage, read_write> dst: array<f32>;\n\
         @group(0) @binding(2) var<uniform> params: Params;\n\n\
         @compute @workgroup_size(64, 1, 1)\n\
         fn {entry}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
         \x20   let idx: u32 = gid.x;\n\
         \x20   if (idx < params.count) {{\n\
         \x20       dst[idx] = src[idx];\n\
         \x20   }}\n\
         }}\n"
    );
    ([1, 1, 1], [64, 1, 1])
}

// ---------------------------------------------------------------------------
// Canonical Portable WGSL 1.0 LLM Inference Kernels (Zero Optional Extensions)
// ---------------------------------------------------------------------------

const WGSL_WTE_LOOKUP_Q8_0: &str = r"
struct Params {
    tok_id: u32,
    dim: u32,
    q_u32_off: u32,
    s_u32_off: u32,
};

@group(0) @binding(0) var<storage, read> shard: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_x0: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: u32 = gid.x;
    if (i >= params.dim) { return; }

    let elem: u32 = params.tok_id * params.dim + i;
    let q_word: i32 = bitcast<i32>(shard[params.q_u32_off + (elem >> 2u)]);
    let q: f32 = f32(extractBits(q_word, (i & 3u) * 8u, 8u));

    let num_groups: u32 = params.dim >> 5u;
    let g_idx: u32 = params.tok_id * num_groups + (i >> 5u);
    let s_pair: vec2<f32> = unpack2x16float(shard[params.s_u32_off + (g_idx >> 1u)]);
    let scale: f32 = select(s_pair.x, s_pair.y, (g_idx & 1u) != 0u);

    let val: f32 = q * scale;
    out_x[i] = val;
    out_x0[i] = val;
}
";

const WGSL_WTE_LOOKUP_Q8_0_INDIRECT: &str = r"
struct Params {
    tok_slot: u32,
    dim: u32,
    q_u32_off: u32,
    s_u32_off: u32,
};

@group(0) @binding(0) var<storage, read> shard: array<u32>;
@group(0) @binding(1) var<storage, read> tok_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_x0: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: u32 = gid.x;
    if (i >= params.dim) { return; }

    let tok_id: u32 = tok_buf[params.tok_slot];
    let elem: u32 = tok_id * params.dim + i;
    let q_word: i32 = bitcast<i32>(shard[params.q_u32_off + (elem >> 2u)]);
    let q: f32 = f32(extractBits(q_word, (i & 3u) * 8u, 8u));

    let num_groups: u32 = params.dim >> 5u;
    let g_idx: u32 = tok_id * num_groups + (i >> 5u);
    let s_pair: vec2<f32> = unpack2x16float(shard[params.s_u32_off + (g_idx >> 1u)]);
    let scale: f32 = select(s_pair.x, s_pair.y, (g_idx & 1u) != 0u);

    let val: f32 = q * scale;
    out_x[i] = val;
    out_x0[i] = val;
}
";

const WGSL_X0_SKIP: &str = r"
struct Params {
    dim: u32,
    _pad0: u32,
    lam_r: f32,
    lam_0: f32,
};

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> x0: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: u32 = gid.x;
    if (i < params.dim) {
        x[i] = params.lam_r * x[i] + params.lam_0 * x0[i];
    }
}
";

const WGSL_RMSNORM: &str = r"
struct Params {
    dim: u32,
    _pad0: u32,
    _pad1: u32,
    eps: f32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid: u32 = lid.x;
    var acc: f32 = 0.0;
    for (var i: u32 = tid; i < params.dim; i += 256u) {
        let v: f32 = x[i];
        acc += v * v;
    }
    smem[tid] = acc;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        workgroupBarrier();
    }

    let inv_rms: f32 = inverseSqrt(smem[0] / f32(params.dim) + params.eps);
    for (var i: u32 = tid; i < params.dim; i += 256u) {
        out[i] = x[i] * inv_rms;
    }
}
";

const WGSL_Q4_0_MATVEC: &str = r"
struct Params {
    m: u32,
    k: u32,
    q_u32_off: u32,
    s_u32_off: u32,
};

@group(0) @binding(0) var<storage, read> shard: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

// 4 output rows per 128-thread workgroup (32 lanes/row = 1 full SIMD-group per row).
// Adjacent lanes read stride-1 u32 words (100% coalesced 128-byte cache-line bursts) and share x_tile (5 KiB).
var<workgroup> x_tile: array<vec4<f32>, 320>;
var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid: u32 = lid.x;
    let row_sub: u32 = tid >> 5u;
    let lane: u32 = tid & 31u;
    let row: u32 = wid.x * 4u + row_sub;
    let valid_row: bool = row < params.m;
    let q_row_base: u32 = params.q_u32_off + row * (params.k >> 3u);
    let s_row_base: u32 = params.s_u32_off + row * (params.k >> 6u);

    var acc: f32 = 0.0;
    for (var k_base: u32 = 0u; k_base < params.k; k_base += 1280u) {
        let tile_k: u32 = min(1280u, params.k - k_base);
        let tile_v4: u32 = tile_k >> 2u;
        for (var i: u32 = tid; i < tile_v4; i += 128u) {
            let xb: u32 = k_base + i * 4u;
            x_tile[i] = vec4<f32>(x[xb], x[xb + 1u], x[xb + 2u], x[xb + 3u]);
        }
        workgroupBarrier();

        let tile_words: u32 = tile_k >> 3u;
        let w_base: u32 = k_base >> 3u;
        if (valid_row) {
            for (var lw: u32 = lane; lw < tile_words; lw += 32u) {
                let w_idx: u32 = w_base + lw;
                let g: u32 = w_idx >> 2u;
                let s_pair: vec2<f32> = unpack2x16float(shard[s_row_base + (g >> 1u)]);
                let scale: f32 = select(s_pair.x, s_pair.y, (g & 1u) != 0u);

                let p: u32 = shard[q_row_base + w_idx];
                let xv0: vec4<f32> = x_tile[lw * 2u];
                let xv1: vec4<f32> = x_tile[lw * 2u + 1u];
                let wv0: vec4<f32> = vec4<f32>(
                    f32(p & 0xFu),
                    f32((p >> 4u) & 0xFu),
                    f32((p >> 8u) & 0xFu),
                    f32((p >> 12u) & 0xFu),
                );
                let wv1: vec4<f32> = vec4<f32>(
                    f32((p >> 16u) & 0xFu),
                    f32((p >> 20u) & 0xFu),
                    f32((p >> 24u) & 0xFu),
                    f32((p >> 28u) & 0xFu),
                );
                let xs: vec4<f32> = xv0 + xv1;
                let x_sum: f32 = (xs.x + xs.y) + (xs.z + xs.w);
                acc += (dot(wv0, xv0) + dot(wv1, xv1) - 8.0 * x_sum) * scale;
            }
        }
        workgroupBarrier();
    }

    smem[tid] = acc;
    workgroupBarrier();

    let base: u32 = row_sub * 32u;
    if (lane < 16u) { smem[base + lane] += smem[base + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { smem[base + lane] += smem[base + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { smem[base + lane] += smem[base + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { smem[base + lane] += smem[base + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && valid_row) {
        y[row] = smem[base] + smem[base + 1u];
    }
}
";

const WGSL_Q4_0_MATVEC_FUSED: &str = r"
struct Params {
    m: u32,
    k: u32,
    q_u32_off: u32,
    s_u32_off: u32,
    epilogue_mode: u32,
    _pad0: u32,
    _pad1: u32,
    alpha: f32,
};

@group(0) @binding(0) var<storage, read> shard: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

// 4 output rows per 128-thread workgroup (32 lanes/row = 1 full SIMD-group per row, 100% coalesced u32 reads)
// with 5 KiB x_tile SMEM + fused epilogue:
//   epilogue_mode == 0u: y[row] = val
//   epilogue_mode == 1u: y[row] = max(val, 0.0)^2 (ReLU^2)
//   epilogue_mode == 2u: y[row] += params.alpha * val (residual branch-scale add)
var<workgroup> x_tile: array<vec4<f32>, 320>;
var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid: u32 = lid.x;
    let row_sub: u32 = tid >> 5u;
    let lane: u32 = tid & 31u;
    let row: u32 = wid.x * 4u + row_sub;
    let valid_row: bool = row < params.m;
    let q_row_base: u32 = params.q_u32_off + row * (params.k >> 3u);
    let s_row_base: u32 = params.s_u32_off + row * (params.k >> 6u);

    var acc: f32 = 0.0;
    for (var k_base: u32 = 0u; k_base < params.k; k_base += 1280u) {
        let tile_k: u32 = min(1280u, params.k - k_base);
        let tile_v4: u32 = tile_k >> 2u;
        for (var i: u32 = tid; i < tile_v4; i += 128u) {
            let xb: u32 = k_base + i * 4u;
            x_tile[i] = vec4<f32>(x[xb], x[xb + 1u], x[xb + 2u], x[xb + 3u]);
        }
        workgroupBarrier();

        let tile_words: u32 = tile_k >> 3u;
        let w_base: u32 = k_base >> 3u;
        if (valid_row) {
            for (var lw: u32 = lane; lw < tile_words; lw += 32u) {
                let w_idx: u32 = w_base + lw;
                let g: u32 = w_idx >> 2u;
                let s_pair: vec2<f32> = unpack2x16float(shard[s_row_base + (g >> 1u)]);
                let scale: f32 = select(s_pair.x, s_pair.y, (g & 1u) != 0u);

                let p: u32 = shard[q_row_base + w_idx];
                let xv0: vec4<f32> = x_tile[lw * 2u];
                let xv1: vec4<f32> = x_tile[lw * 2u + 1u];
                let wv0: vec4<f32> = vec4<f32>(
                    f32(p & 0xFu),
                    f32((p >> 4u) & 0xFu),
                    f32((p >> 8u) & 0xFu),
                    f32((p >> 12u) & 0xFu),
                );
                let wv1: vec4<f32> = vec4<f32>(
                    f32((p >> 16u) & 0xFu),
                    f32((p >> 20u) & 0xFu),
                    f32((p >> 24u) & 0xFu),
                    f32((p >> 28u) & 0xFu),
                );
                let xs: vec4<f32> = xv0 + xv1;
                let x_sum: f32 = (xs.x + xs.y) + (xs.z + xs.w);
                acc += (dot(wv0, xv0) + dot(wv1, xv1) - 8.0 * x_sum) * scale;
            }
        }
        workgroupBarrier();
    }

    smem[tid] = acc;
    workgroupBarrier();

    let base: u32 = row_sub * 32u;
    if (lane < 16u) { smem[base + lane] += smem[base + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { smem[base + lane] += smem[base + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { smem[base + lane] += smem[base + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { smem[base + lane] += smem[base + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && valid_row) {
        let val: f32 = smem[base] + smem[base + 1u];
        if (params.epilogue_mode == 1u) {
            let r: f32 = max(val, 0.0);
            y[row] = r * r;
        } else if (params.epilogue_mode == 2u) {
            y[row] += params.alpha * val;
        } else {
            y[row] = val;
        }
    }
}
";

const WGSL_Q8_0_MATVEC: &str = r"
struct Params {
    m: u32,
    k: u32,
    q_u32_off: u32,
    s_u32_off: u32,
};

@group(0) @binding(0) var<storage, read> shard: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

// 4 output rows per 128-thread workgroup (32 lanes/row = 1 full SIMD-group per row, 100% coalesced u32 reads).
var<workgroup> x_tile: array<vec4<f32>, 320>;
var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid: u32 = lid.x;
    let row_sub: u32 = tid >> 5u;
    let lane: u32 = tid & 31u;
    let row: u32 = wid.x * 4u + row_sub;
    let valid_row: bool = row < params.m;
    let q_row_base: u32 = params.q_u32_off + row * (params.k >> 2u);
    let s_row_base: u32 = params.s_u32_off + row * (params.k >> 6u);

    var acc: f32 = 0.0;
    for (var k_base: u32 = 0u; k_base < params.k; k_base += 1280u) {
        let tile_k: u32 = min(1280u, params.k - k_base);
        let tile_v4: u32 = tile_k >> 2u;
        for (var i: u32 = tid; i < tile_v4; i += 128u) {
            let xb: u32 = k_base + i * 4u;
            x_tile[i] = vec4<f32>(x[xb], x[xb + 1u], x[xb + 2u], x[xb + 3u]);
        }
        workgroupBarrier();

        let tile_words: u32 = tile_k >> 2u;
        let w_base: u32 = k_base >> 2u;
        if (valid_row) {
            for (var lw: u32 = lane; lw < tile_words; lw += 32u) {
                let w_idx: u32 = w_base + lw;
                let g: u32 = w_idx >> 3u;
                let s_pair: vec2<f32> = unpack2x16float(shard[s_row_base + (g >> 1u)]);
                let scale: f32 = select(s_pair.x, s_pair.y, (g & 1u) != 0u);

                let p: i32 = bitcast<i32>(shard[q_row_base + w_idx]);
                let wv: vec4<f32> = vec4<f32>(
                    f32(extractBits(p, 0u, 8u)),
                    f32(extractBits(p, 8u, 8u)),
                    f32(extractBits(p, 16u, 8u)),
                    f32(extractBits(p, 24u, 8u)),
                );
                acc += dot(wv, x_tile[lw]) * scale;
            }
        }
        workgroupBarrier();
    }

    smem[tid] = acc;
    workgroupBarrier();

    let base: u32 = row_sub * 32u;
    if (lane < 16u) { smem[base + lane] += smem[base + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { smem[base + lane] += smem[base + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { smem[base + lane] += smem[base + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { smem[base + lane] += smem[base + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && valid_row) {
        y[row] = smem[base] + smem[base + 1u];
    }
}
";

const WGSL_ROPE_QKNORM_VRES_KV: &str = r"
struct Params {
    pos: u32,
    layer: u32,
    max_seq: u32,
    n_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    v_lam_f32_off: u32,
    rope_base: f32,
};

@group(0) @binding(0) var<storage, read_write> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> v0_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read> shard0_f32: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> smem: array<f32, 64>;
var<workgroup> vec_buf: array<f32, 64>;

// Grid = [n_head + n_kv_head, 1, 1], workgroup = [64, 1, 1] (head_dim == 64).
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h: u32 = wid.x;
    let d: u32 = lid.x;
    let hd: u32 = params.head_dim;
    let half: u32 = hd >> 1u;
    let q_dim: u32 = params.n_head * hd;
    let kv_dim: u32 = params.n_kv_head * hd;

    let is_q: bool = h < params.n_head;
    let base: u32 = select(q_dim + (h - params.n_head) * hd, h * hd, is_q);

    // 1. Load vector into workgroup buffer & apply half-split RoPE
    vec_buf[d] = qkv[base + d];
    workgroupBarrier();

    var rot_val: f32 = 0.0;
    if (d < half) {
        let freq: f32 = f32(params.pos) / pow(params.rope_base, f32(d * 2u) / f32(hd));
        let c: f32 = cos(freq);
        let s: f32 = sin(freq);
        rot_val = vec_buf[d] * c - vec_buf[d + half] * s;
    } else {
        let j: u32 = d - half;
        let freq: f32 = f32(params.pos) / pow(params.rope_base, f32(j * 2u) / f32(hd));
        let c: f32 = cos(freq);
        let s: f32 = sin(freq);
        rot_val = vec_buf[j] * s + vec_buf[d] * c;
    }

    // 2. Per-head QK-Norm (eps = 1e-6)
    smem[d] = rot_val * rot_val;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s >>= 1u) {
        if (d < s) {
            smem[d] += smem[d + s];
        }
        workgroupBarrier();
    }
    let inv_rms: f32 = inverseSqrt(smem[0] / f32(hd) + 1e-6);
    let normed: f32 = rot_val * inv_rms;

    if (is_q) {
        qkv[base + d] = normed;
    } else {
        let kv_h: u32 = h - params.n_head;
        // Head-major KV layout: [layer, n_kv_head, max_seq, head_dim] for 100% coalesced 4 KB bursts!
        let cache_off: u32 = ((params.layer * params.n_kv_head + kv_h) * params.max_seq + params.pos) * hd + d;
        k_cache[cache_off] = normed;

        // 3. Value Residual: capture v0 at layer 0, mix (1 - lam) * v + lam * v0 at layers > 0
        let v_raw: f32 = qkv[q_dim + kv_dim + kv_h * hd + d];
        var v_out: f32 = v_raw;
        if (params.layer == 0u) {
            v0_buf[kv_h * hd + d] = v_raw;
        } else {
            let v_lam: f32 = 1.0 / (1.0 + exp(-shard0_f32[params.v_lam_f32_off + kv_h]));
            v_out = (1.0 - v_lam) * v_raw + v_lam * v0_buf[kv_h * hd + d];
        }
        v_cache[cache_off] = v_out;
    }
}
";

const WGSL_GQA_DECODE_ATTN_GATE: &str = r"
struct Params {
    pos: u32,
    layer: u32,
    max_seq: u32,
    n_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    n_embd: u32,
    gate_f32_off: u32,
};

@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> k_cache: array<f32>;
@group(0) @binding(2) var<storage, read> v_cache: array<f32>;
@group(0) @binding(3) var<storage, read> h_norm: array<f32>;
@group(0) @binding(4) var<storage, read> shard0_f32: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;

var<workgroup> smem: array<f32, 256>;
var<workgroup> scores: array<f32, 16>;
var<workgroup> probs: array<f32, 16>;
var<workgroup> v_smem: array<vec4<f32>, 256>;

// Grid = [n_head, 1, 1], workgroup = [256, 1, 1] (16 tokens x 16 vec4 lanes for head_dim == 64).
// Head-major KV cache [layer, n_kv_head, max_seq, head_dim] -> 100% coalesced 4 KiB K & V bursts!
@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h: u32 = wid.x;
    let tid: u32 = lid.x;
    let tok_sub: u32 = tid >> 4u;
    let d_sub: u32 = tid & 15u;
    let hd: u32 = params.head_dim;
    let gqa_ratio: u32 = params.n_head / params.n_kv_head;
    let kv_h: u32 = h / gqa_ratio;

    // 1. Compute per-head AttnGate: 2 * sigmoid(dot(c_gate[h], h_norm)) across 256 coalesced threads
    let g_row_off: u32 = params.gate_f32_off + h * params.n_embd;
    var g_dot: f32 = 0.0;
    for (var i: u32 = tid; i < params.n_embd; i += 256u) {
        g_dot += shard0_f32[g_row_off + i] * h_norm[i];
    }
    smem[tid] = g_dot;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        workgroupBarrier();
    }
    let gate: f32 = 2.0 / (1.0 + exp(-smem[0]));
    workgroupBarrier();

    // 2. Keep scaled Q slice in registers (zero SMEM reload in loop!)
    let sm_scale: f32 = inverseSqrt(f32(hd));
    let qb: u32 = h * hd + d_sub * 4u;
    let q_v4: vec4<f32> = vec4<f32>(qkv[qb], qkv[qb + 1u], qkv[qb + 2u], qkv[qb + 3u]) * sm_scale;

    // 3. 16-token x 16-vec4 coalesced online FlashAttention over head-major KV cache
    let head_base: u32 = (params.layer * params.n_kv_head + kv_h) * params.max_seq * hd;
    let total_t: u32 = params.pos + 1u;
    let row_b: u32 = tok_sub * 16u;

    var m_i: f32 = -1e30;
    var l_i: f32 = 0.0;
    var acc_v: vec4<f32> = vec4<f32>(0.0);

    for (var t_base: u32 = 0u; t_base < total_t; t_base += 16u) {
        let t: u32 = t_base + tok_sub;
        var qk_part: f32 = 0.0;
        if (t < total_t) {
            let ko: u32 = head_base + t * hd + d_sub * 4u;
            let kv: vec4<f32> = vec4<f32>(
                k_cache[ko],
                k_cache[ko + 1u],
                k_cache[ko + 2u],
                k_cache[ko + 3u],
            );
            qk_part = dot(q_v4, kv);
        }
        smem[tid] = qk_part;
        workgroupBarrier();

        if (d_sub < 8u) { smem[row_b + d_sub] += smem[row_b + d_sub + 8u]; }
        workgroupBarrier();
        if (d_sub < 4u) { smem[row_b + d_sub] += smem[row_b + d_sub + 4u]; }
        workgroupBarrier();
        if (d_sub < 2u) { smem[row_b + d_sub] += smem[row_b + d_sub + 2u]; }
        workgroupBarrier();
        if (d_sub == 0u) {
            scores[tok_sub] = select(-1e30, smem[row_b] + smem[row_b + 1u], t < total_t);
        }
        workgroupBarrier();

        var tile_max: f32 = -1e30;
        for (var k: u32 = 0u; k < 16u; k += 1u) {
            tile_max = max(tile_max, scores[k]);
        }
        let m_new: f32 = max(m_i, tile_max);
        let alpha: f32 = exp(m_i - m_new);
        if (tid < 16u) {
            let tk: u32 = t_base + tid;
            probs[tid] = select(0.0, exp(scores[tid] - m_new), tk < total_t);
        }
        workgroupBarrier();

        var tile_sum: f32 = 0.0;
        for (var k: u32 = 0u; k < 16u; k += 1u) {
            tile_sum += probs[k];
        }
        l_i = l_i * alpha + tile_sum;
        m_i = m_new;

        var v_cur: vec4<f32> = vec4<f32>(0.0);
        if (t < total_t) {
            let vo: u32 = head_base + t * hd + d_sub * 4u;
            v_cur = vec4<f32>(
                v_cache[vo],
                v_cache[vo + 1u],
                v_cache[vo + 2u],
                v_cache[vo + 3u],
            ) * probs[tok_sub];
        }
        acc_v = acc_v * alpha + v_cur;
    }

    // Reduce partial V vectors across the 16 token lanes ONCE after the entire sequence!
    v_smem[tid] = acc_v;
    workgroupBarrier();
    if (tok_sub < 8u) { v_smem[tid] += v_smem[tid + 128u]; }
    workgroupBarrier();
    if (tok_sub < 4u) { v_smem[tid] += v_smem[tid + 64u]; }
    workgroupBarrier();
    if (tok_sub < 2u) { v_smem[tid] += v_smem[tid + 32u]; }
    workgroupBarrier();
    if (tok_sub == 0u) {
        let final_v: vec4<f32> = ((v_smem[d_sub] + v_smem[d_sub + 16u]) / l_i) * gate;
        let ob: u32 = h * hd + d_sub * 4u;
        out[ob] = final_v.x;
        out[ob + 1u] = final_v.y;
        out[ob + 2u] = final_v.z;
        out[ob + 3u] = final_v.w;
    }
}
";

const WGSL_RELU2: &str = r"
struct Params {
    dim: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: u32 = gid.x;
    if (i < params.dim) {
        let v: f32 = max(x[i], 0.0);
        x[i] = v * v;
    }
}
";

const WGSL_SCALE_ADD: &str = r"
struct Params {
    dim: u32,
    _pad0: u32,
    _pad1: u32,
    alpha: f32,
};

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: u32 = gid.x;
    if (i < params.dim) {
        x[i] += params.alpha * y[i];
    }
}
";

const WGSL_ARGMAX_F32: &str = r"
struct Params {
    n: u32,
    out_slot: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_idx: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> best_v: array<f32, 256>;
var<workgroup> best_i: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid: u32 = lid.x;
    var lv: f32 = -1e38;
    var li: u32 = 0u;
    for (var i: u32 = tid; i < params.n; i += 256u) {
        let v: f32 = logits[i];
        if (v > lv) {
            lv = v;
            li = i;
        }
    }
    best_v[tid] = lv;
    best_i[tid] = li;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (best_v[tid + s] > best_v[tid]) {
                best_v[tid] = best_v[tid + s];
                best_i[tid] = best_i[tid + s];
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        out_idx[params.out_slot] = best_i[0];
    }
}
";

// ---------------------------------------------------------------------------
// Canonical Portable WGSL 1.0 BF16-Weight Dense Decoder Suite (Siphon `wgpu`)
// ---------------------------------------------------------------------------

const WGSL_BF16_EMBED_LOOKUP: &str = r"
struct Params {
    n_toks: u32,
    hidden: u32,
    _pad0: u32,
    embed_scale: f32,
};

@group(0) @binding(0) var<storage, read> embed_bf16: array<u32>;
@group(0) @binding(1) var<storage, read> tok_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

fn unpack_bf16(word: u32, hi: bool) -> f32 {
    return bitcast<f32>(select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, hi));
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    let total: u32 = params.n_toks * params.hidden;
    if (idx >= total) { return; }
    let row: u32 = idx / params.hidden;
    let col: u32 = idx - row * params.hidden;
    let tok: u32 = tok_ids[row];
    let elem: u32 = tok * params.hidden + col;
    let word: u32 = embed_bf16[elem >> 1u];
    out[idx] = unpack_bf16(word, (elem & 1u) != 0u) * params.embed_scale;
}
";

const WGSL_RMSNORM_BF16_W: &str = r"
struct Params {
    rows: u32,
    dim: u32,
    plus_one: u32,
    eps: f32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w_bf16: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> smem: array<f32, 256>;

fn unpack_bf16(word: u32, hi: bool) -> f32 {
    return bitcast<f32>(select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, hi));
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row: u32 = wid.x;
    if (row >= params.rows) { return; }
    let tid: u32 = lid.x;
    let base: u32 = row * params.dim;

    var acc: f32 = 0.0;
    for (var i: u32 = tid; i < params.dim; i += 256u) {
        let v: f32 = x[base + i];
        acc += v * v;
    }
    smem[tid] = acc;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        workgroupBarrier();
    }
    let inv_rms: f32 = inverseSqrt(smem[0] / f32(params.dim) + params.eps);
    let add_one: f32 = select(0.0, 1.0, params.plus_one != 0u);
    for (var i: u32 = tid; i < params.dim; i += 256u) {
        let w: f32 = unpack_bf16(w_bf16[i >> 1u], (i & 1u) != 0u) + add_one;
        out[base + i] = x[base + i] * inv_rms * w;
    }
}
";

const WGSL_GEMM_BF16_F32: &str = r"
struct Params {
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
    out_scale: f32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> w_bf16: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

// 4 output rows per 128-thread WG (32 coalesced lanes/row), grid = [ceil(n/4), m, 1].
var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid: u32 = lid.x;
    let row_sub: u32 = tid >> 5u;
    let lane: u32 = tid & 31u;
    let out_row: u32 = wid.x * 4u + row_sub;
    let m_row: u32 = wid.y;
    let valid: bool = (out_row < params.n) && (m_row < params.m);

    let k_words: u32 = params.k >> 1u;
    let w_base: u32 = out_row * k_words;
    let x_base: u32 = m_row * params.k;

    var acc: f32 = 0.0;
    if (valid) {
        for (var lw: u32 = lane; lw < k_words; lw += 32u) {
            let word: u32 = w_bf16[w_base + lw];
            let w0: f32 = bitcast<f32>((word & 0xFFFFu) << 16u);
            let w1: f32 = bitcast<f32>(word & 0xFFFF0000u);
            let xb: u32 = x_base + lw * 2u;
            acc = fma(w0, x[xb], acc);
            acc = fma(w1, x[xb + 1u], acc);
        }
    }
    smem[tid] = acc;
    workgroupBarrier();

    let base: u32 = row_sub * 32u;
    if (lane < 16u) { smem[base + lane] += smem[base + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { smem[base + lane] += smem[base + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { smem[base + lane] += smem[base + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { smem[base + lane] += smem[base + lane + 2u]; }
    workgroupBarrier();

    if (lane == 0u && valid) {
        var val: f32 = (smem[base] + smem[base + 1u]) * params.out_scale;
        if (params.softcap > 0.0) {
            val = tanh(val / params.softcap) * params.softcap;
        }
        let dst: u32 = m_row * params.n + out_row;
        if ((params.flags & 1u) != 0u) {
            y[dst] += val;
        } else {
            y[dst] = val;
        }
    }
}
";

const WGSL_ACT_MUL_F32: &str = r"
struct Params {
    n_elems: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: u32 = gid.x;
    if (i >= params.n_elems) { return; }
    let g: f32 = gate[i];
    if (params.mode == 0u) {
        out[i] = (g / (1.0 + exp(-g))) * up[i];
    } else if (params.mode == 1u) {
        let inner: f32 = 0.7978845608 * (g + 0.044715 * g * g * g);
        out[i] = 0.5 * g * (1.0 + tanh(inner)) * up[i];
    } else if (params.mode == 2u) {
        let r: f32 = max(g, 0.0);
        out[i] = r * r;
    } else {
        out[i] = g * (1.0 / (1.0 + exp(-up[i])));
    }
}
";

const WGSL_ADD_INPLACE_F32: &str = r"
struct Params {
    n_elems: u32,
    _pad0: u32,
    _pad1: u32,
    alpha: f32,
};

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: u32 = gid.x;
    if (i < params.n_elems) {
        x[i] += params.alpha * y[i];
    }
}
";

const WGSL_ROPE_QKNORM_KV_F32: &str = r"
struct Params {
    rows: u32,
    n_q: u32,
    n_kv: u32,
    hd: u32,
    rot_dim: u32,
    qk_norm_mode: u32,
    rope_mode: u32,
    plus_one: u32,
    rope_theta: f32,
    qk_eps: f32,
    qk_scale: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read_write> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> qk_w_bf16: array<u32>;
@group(0) @binding(4) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(6) var<storage, read> row_meta: array<u32>;
@group(0) @binding(7) var<uniform> params: Params;

var<workgroup> smem: array<f32, 256>;
var<workgroup> vec_buf: array<f32, 256>;

fn unpack_bf16(word: u32, hi: bool) -> f32 {
    return bitcast<f32>(select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, hi));
}

// Grid = [n_q + n_kv, rows, 1], workgroup = [256, 1, 1] (supports any head_dim <= 256).
// row_meta[row * 4 + 0] = pos, row_meta[row * 4 + 1] = kv_dst_slot.
@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h: u32 = wid.x;
    let row: u32 = wid.y;
    let d: u32 = lid.x;
    let hd: u32 = params.hd;
    if (row >= params.rows) { return; }

    let is_q: bool = h < params.n_q;
    let kv_h: u32 = h - params.n_q;
    let pos: u32 = row_meta[row * 4u];
    let kv_dst: u32 = row_meta[row * 4u + 1u];

    var raw_val: f32 = 0.0;
    if (d < hd) {
        if (is_q) {
            raw_val = q[(row * params.n_q + h) * hd + d];
        } else {
            raw_val = k[(row * params.n_kv + kv_h) * hd + d];
        }
    }

    // 1. Optional per-head QK-Norm (before RoPE, matching Qwen 3 / Gemma 3 / Muse Glimmer)
    var normed: f32 = raw_val;
    if (params.qk_norm_mode != 0u) {
        smem[d] = select(0.0, raw_val * raw_val, d < hd);
        workgroupBarrier();
        for (var s: u32 = 128u; s > 0u; s >>= 1u) {
            if (d < s) { smem[d] += smem[d + s]; }
            workgroupBarrier();
        }
        let inv_rms: f32 = inverseSqrt(smem[0] / f32(hd) + params.qk_eps);
        if (d < hd) {
            if (params.qk_norm_mode == 1u) {
                let w_elem: u32 = select(hd + d, d, is_q);
                let add_one: f32 = select(0.0, 1.0, params.plus_one != 0u);
                let w: f32 = unpack_bf16(qk_w_bf16[w_elem >> 1u], (w_elem & 1u) != 0u) + add_one;
                normed = raw_val * inv_rms * w;
            } else {
                normed = raw_val * inv_rms;
            }
        }
    }

    vec_buf[d] = normed;
    workgroupBarrier();

    // 2. Optional RoPE (1 = HalfSplit, 2 = Interleaved)
    var out_val: f32 = normed;
    let rot: u32 = params.rot_dim;
    if (params.rope_mode == 1u && d < rot) {
        let half: u32 = rot >> 1u;
        if (d < half) {
            let freq: f32 = f32(pos) / pow(params.rope_theta, f32(d * 2u) / f32(rot));
            out_val = vec_buf[d] * cos(freq) - vec_buf[d + half] * sin(freq);
        } else {
            let j: u32 = d - half;
            let freq: f32 = f32(pos) / pow(params.rope_theta, f32(j * 2u) / f32(rot));
            out_val = vec_buf[j] * sin(freq) + vec_buf[d] * cos(freq);
        }
    } else if (params.rope_mode == 2u && d < rot) {
        let pair: u32 = d >> 1u;
        let freq: f32 = f32(pos) / pow(params.rope_theta, f32(pair * 2u) / f32(rot));
        let e0: f32 = vec_buf[pair * 2u];
        let e1: f32 = vec_buf[pair * 2u + 1u];
        if ((d & 1u) == 0u) {
            out_val = e0 * cos(freq) - e1 * sin(freq);
        } else {
            out_val = e0 * sin(freq) + e1 * cos(freq);
        }
    }

    // 3. Write Q back or write K & V into KV cache slot
    if (d < hd) {
        if (is_q) {
            q[(row * params.n_q + h) * hd + d] = out_val;
        } else {
            let dst: u32 = (kv_dst * params.n_kv + kv_h) * hd + d;
            k_cache[dst] = out_val;
            v_cache[dst] = v[(row * params.n_kv + kv_h) * hd + d];
        }
    }
}
";

const WGSL_GQA_ATTN_F32: &str = r"
struct Params {
    rows: u32,
    n_q: u32,
    n_kv: u32,
    hd: u32,
    attn_scale: f32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k_cache: array<f32>;
@group(0) @binding(2) var<storage, read> v_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> row_meta: array<u32>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> q_smem: array<f32, 256>;
var<workgroup> smem: array<f32, 256>;

// Grid = [n_q, rows, 1], workgroup = [256, 1, 1] (supports head_dim <= 256).
// row_meta[row * 4 + 0..4] = [pos, kv_base, window, ring_cap].
@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h: u32 = wid.x;
    let row: u32 = wid.y;
    let tid: u32 = lid.x;
    let hd: u32 = params.hd;
    if (row >= params.rows) { return; }

    let kv_h: u32 = h / (params.n_q / params.n_kv);
    let pos: u32 = row_meta[row * 4u];
    let kv_base: u32 = row_meta[row * 4u + 1u];
    let window: u32 = row_meta[row * 4u + 2u];
    let ring_cap: u32 = row_meta[row * 4u + 3u];

    if (tid < hd) {
        q_smem[tid] = q[(row * params.n_q + h) * hd + tid] * params.attn_scale;
    } else {
        q_smem[tid] = 0.0;
    }
    workgroupBarrier();

    var t_start: u32 = 0u;
    if (window > 0u && pos + 1u > window) {
        t_start = pos + 1u - window;
    }

    var m_i: f32 = -1e30;
    var l_i: f32 = 0.0;
    var acc_d: f32 = 0.0;

    for (var t: u32 = t_start; t <= pos; t += 1u) {
        let slot: u32 = select(kv_base + t, kv_base + (t % ring_cap), window > 0u);
        let kv_off: u32 = (slot * params.n_kv + kv_h) * hd;
        let qk_part: f32 = select(0.0, q_smem[tid] * k_cache[kv_off + tid], tid < hd);
        smem[tid] = qk_part;
        workgroupBarrier();
        for (var s: u32 = 128u; s > 0u; s >>= 1u) {
            if (tid < s) { smem[tid] += smem[tid + s]; }
            workgroupBarrier();
        }
        var score: f32 = smem[0];
        if (params.softcap > 0.0) {
            score = tanh(score / params.softcap) * params.softcap;
        }
        let m_new: f32 = max(m_i, score);
        let alpha: f32 = exp(m_i - m_new);
        let p: f32 = exp(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        if (tid < hd) {
            acc_d = acc_d * alpha + p * v_cache[kv_off + tid];
        }
    }

    if (tid < hd) {
        out[(row * params.n_q + h) * hd + tid] = acc_d / l_i;
    }
}
";

const WGSL_ARGMAX_ROWS_F32: &str = r"
struct Params {
    rows: u32,
    vocab: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_idx: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> best_v: array<f32, 256>;
var<workgroup> best_i: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row: u32 = wid.x;
    if (row >= params.rows) { return; }
    let tid: u32 = lid.x;
    let base: u32 = row * params.vocab;

    var lv: f32 = -1e38;
    var li: u32 = 0u;
    for (var i: u32 = tid; i < params.vocab; i += 256u) {
        let v: f32 = logits[base + i];
        if (v > lv) {
            lv = v;
            li = i;
        }
    }
    best_v[tid] = lv;
    best_i[tid] = li;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (best_v[tid + s] > best_v[tid]) {
                best_v[tid] = best_v[tid + s];
                best_i[tid] = best_i[tid + s];
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        out_idx[row] = best_i[0];
    }
}
";
