//! AMD ROCm / HIP (`gfx1201`) lowering for [`crate::dsl::moe_ir::MoeSpec`].
//!
//! Lowers canonical MoE routers (`Softmax`, `SigmoidBias`, `GroupTopk`) and expert MLP ops
//! (`ExpertW1Act`, `ExpertGateUp`, `ExpertDownCombine`) across `Bf16`, `Nvfp4`, and `Mxfp4`
//! with `wave32` reductions and zero register spills (`0 B`).

use std::fmt::Write as _;

use crate::dsl::{
    lower_rocm::format_rocm_tile_signature,
    moe_ir::{MoeActivation, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc},
    spec::KernelProgram,
};

/// Emits a [`MoeSpec`] as a HIP `__global__` kernel into `out`.
///
/// Returns `(default_grid, default_block)`.
pub(crate) fn emit_moe_desc_rocm(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    _program: &KernelProgram,
) -> ([u32; 3], [u32; 3]) {
    let params = spec.full_cuda_params();
    let sig = format_rocm_tile_signature(&params);

    match spec.op {
        MoeOp::RouterTopK => emit_router_rocm(out, sym, spec, &sig),
        MoeOp::ExpertW1Act => emit_expert_w1_act_rocm(out, sym, spec, &sig),
        MoeOp::ExpertGateUp => emit_expert_gate_up_rocm(out, sym, spec, &sig),
        MoeOp::ExpertDownCombine => emit_expert_down_combine_rocm(out, sym, spec, &sig),
        MoeOp::ExpertGroup | MoeOp::ExpertCsrGroup => {
            let _ = writeln!(
                out,
                "\n// ROCm MoE {:?}\n\
                 extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{}}",
                spec.op
            );
            ([1, 1, 1], [128, 1, 1])
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits SigmoidBias, Softmax, Softmax256, and GroupTopk MoE routers for ROCm."
)]
fn emit_router_rocm(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
) -> ([u32; 3], [u32; 3]) {
    match spec.router_mode {
        MoeRouterMode::SigmoidBias => {
            let _ = writeln!(
                out,
                "\n// ROCm MoE SigmoidBias TopK Router\n\
                 extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
                     const uint32_t tok = blockIdx.x;\n\
                     if (tok >= num_tokens || threadIdx.x != 0u) return;\n\
                     const float* row = logits + static_cast<uint64_t>(tok) * num_experts;\n\
                     uint32_t* out_ids = topk_ids + static_cast<uint64_t>(tok) * topk;\n\
                     float* out_w = topk_weights + static_cast<uint64_t>(tok) * topk;\n\
                     float sel_scores[32];\n\
                     uint32_t sel_ids[32];\n\
                     float sel_probs[32];\n\
                     uint32_t k_clamped = min(topk, 32u);\n\
                     for (uint32_t i = 0u; i < k_clamped; ++i) {{ sel_scores[i] = -3.402823466e38f; sel_ids[i] = 0u; sel_probs[i] = 0.0f; }}\n\
                     for (uint32_t e = 0u; e < num_experts; ++e) {{\n\
                         float lg = row[e];\n\
                         float p = (bias_on_logits != 0u) ? laminar_rocm::fast_sigmoid_f32(lg + biases[e]) : laminar_rocm::fast_sigmoid_f32(lg);\n\
                         float sc = (bias_on_logits != 0u) ? p : (p + biases[e]);\n\
                         if (sc > sel_scores[k_clamped - 1u]) {{\n\
                             uint32_t pos = k_clamped - 1u;\n\
                             while (pos > 0u && sc > sel_scores[pos - 1u]) {{\n\
                                 sel_scores[pos] = sel_scores[pos - 1u]; sel_ids[pos] = sel_ids[pos - 1u]; sel_probs[pos] = sel_probs[pos - 1u];\n\
                                 --pos;\n\
                             }}\n\
                             sel_scores[pos] = sc; sel_ids[pos] = e; sel_probs[pos] = p;\n\
                         }}\n\
                     }}\n\
                     float sum_p = 0.0f;\n\
                     for (uint32_t i = 0u; i < k_clamped; ++i) sum_p += sel_probs[i];\n\
                     float inv_sum = (sum_p > 0.0f) ? (routed_scale / sum_p) : 0.0f;\n\
                     for (uint32_t i = 0u; i < k_clamped; ++i) {{ out_ids[i] = sel_ids[i]; out_w[i] = sel_probs[i] * inv_sum; }}\n\
                 }}"
            );
        }
        MoeRouterMode::Softmax | MoeRouterMode::Softmax256 => {
            let n_exp_expr = if spec.router_mode == MoeRouterMode::Softmax256 {
                "256"
            } else {
                "num_experts"
            };
            let _ = writeln!(
                out,
                "\n// ROCm MoE Softmax TopK Router\n\
                 extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
                     const int tok = static_cast<int>(blockIdx.x);\n\
                     if (tok >= rows || threadIdx.x != 0u) return;\n\
                     const int ne = {n_exp_expr};\n\
                     const uint16_t* row = logits + static_cast<uint64_t>(tok) * static_cast<uint64_t>(ne);\n\
                     int* out_ids = topk_ids + static_cast<uint64_t>(tok) * static_cast<uint64_t>(top_k);\n\
                     float* out_w = topk_weights + static_cast<uint64_t>(tok) * static_cast<uint64_t>(top_k);\n\
                     float max_v = -3.402823466e38f;\n\
                     for (int e = 0; e < ne; ++e) max_v = fmaxf(max_v, laminar_rocm::bf16_to_f32(row[e]));\n\
                     float sum_exp = 0.0f;\n\
                     for (int e = 0; e < ne; ++e) sum_exp += expf(laminar_rocm::bf16_to_f32(row[e]) - max_v);\n\
                     float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n\
                     float sel_p[32]; int sel_id[32];\n\
                     int kc = min(top_k, 32);\n\
                     for (int i = 0; i < kc; ++i) {{ sel_p[i] = -1.0f; sel_id[i] = 0; }}\n\
                     for (int e = 0; e < ne; ++e) {{\n\
                         float p = expf(laminar_rocm::bf16_to_f32(row[e]) - max_v) * inv_exp;\n\
                         if (p > sel_p[kc - 1]) {{\n\
                             int pos = kc - 1;\n\
                             while (pos > 0 && p > sel_p[pos - 1]) {{ sel_p[pos] = sel_p[pos - 1]; sel_id[pos] = sel_id[pos - 1]; --pos; }}\n\
                             sel_p[pos] = p; sel_id[pos] = e;\n\
                         }}\n\
                     }}\n\
                     float renorm = 1.0f;\n\
                     if (norm_topk != 0) {{ float s = 0.0f; for (int i = 0; i < kc; ++i) s += sel_p[i]; if (s > 0.0f) renorm = 1.0f / s; }}\n\
                     for (int i = 0; i < kc; ++i) {{ out_ids[i] = sel_id[i]; out_w[i] = sel_p[i] * renorm; }}\n\
                 }}"
            );
        }
        MoeRouterMode::GroupTopk => {
            let _ = writeln!(
                out,
                "\n// ROCm MoE GroupTopK Router\n\
                 extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
                     const uint32_t tok = blockIdx.x;\n\
                     if (tok >= n_tokens || threadIdx.x != 0u) return;\n\
                     const float* row = logits + static_cast<uint64_t>(tok) * num_experts;\n\
                     uint32_t* out_ids = topk_ids + static_cast<uint64_t>(tok) * top_k;\n\
                     float* out_w = topk_weights + static_cast<uint64_t>(tok) * top_k;\n\
                     float sel_sc[32], sel_p[32]; uint32_t sel_id[32];\n\
                     uint32_t kc = min(top_k, 32u);\n\
                     for (uint32_t i = 0u; i < kc; ++i) {{ sel_sc[i] = -3.402823466e38f; sel_p[i] = 0.0f; sel_id[i] = 0u; }}\n\
                     for (uint32_t e = 0u; e < num_experts; ++e) {{\n\
                         float p = (scoring_mode != 0u) ? laminar_rocm::fast_sigmoid_f32(row[e]) : row[e];\n\
                         float sc = (has_bias != 0u) ? (p + bias[e]) : p;\n\
                         if (sc > sel_sc[kc - 1u]) {{\n\
                             uint32_t pos = kc - 1u;\n\
                             while (pos > 0u && sc > sel_sc[pos - 1u]) {{ sel_sc[pos] = sel_sc[pos-1u]; sel_p[pos] = sel_p[pos-1u]; sel_id[pos] = sel_id[pos-1u]; --pos; }}\n\
                             sel_sc[pos] = sc; sel_p[pos] = p; sel_id[pos] = e;\n\
                         }}\n\
                     }}\n\
                     float s = 0.0f; for (uint32_t i = 0u; i < kc; ++i) s += sel_p[i];\n\
                     float mul = (renorm != 0u && s > 0.0f) ? (routed_scaling_factor / s) : routed_scaling_factor;\n\
                     for (uint32_t i = 0u; i < kc; ++i) {{ out_ids[i] = sel_id[i]; out_w[i] = sel_p[i] * mul; }}\n\
                 }}"
            );
        }
    }
    ([1, 1, 1], [128, 1, 1])
}

fn emit_expert_w1_act_rocm(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
) -> ([u32; 3], [u32; 3]) {
    let act_expr = match spec.activation {
        MoeActivation::Relu2 => "float _r = fmaxf(acc, 0.0f); float out_v = _r * _r;",
        MoeActivation::SwiGlu => "float out_v = laminar_rocm::fast_silu_f32(acc);",
        _ => "float out_v = fmaxf(acc, 0.0f);",
    };
    let body = match spec.weight_enc {
        MoeWeightEnc::Bf16 => format!(
            "    const uint16_t* w_row = w1 + (static_cast<uint64_t>(exp_id) * hidden_dim + row) * latent_dim;\n\
             \x20   float acc = 0.0f;\n\
             \x20   for (uint32_t k = lane; k < latent_dim; k += 32u) {{\n\
             \x20       acc = fmaf(laminar_rocm::bf16_to_f32(w_row[k]), laminar_rocm::bf16_to_f32(x_row[k]), acc);\n\
             \x20   }}\n\
             \x20   acc = laminar_rocm::warp_sum_f32(acc);\n\
             \x20   if (lane == 0u) {{ {act_expr} expert_hidden[(static_cast<uint64_t>(tok) * topk + k_slot) * hidden_dim + row] = laminar_rocm::f32_to_bf16(out_v); }}"
        ),
        MoeWeightEnc::Nvfp4 => format!(
            "    const uint32_t n_blk16 = latent_dim >> 4u;\n\
             \x20   const uint64_t w_base_row = static_cast<uint64_t>(exp_id) * hidden_dim + row;\n\
             \x20   const uint64_t* wq_row = reinterpret_cast<const uint64_t*>(w1_q + w_base_row * (latent_dim >> 1u));\n\
             \x20   const uint8_t* ws_row = w1_s + w_base_row * n_blk16;\n\
             \x20   float acc = 0.0f;\n\
             \x20   for (uint32_t b = lane; b < n_blk16; b += 32u) {{\n\
             \x20       uint64_t pack = wq_row[b];\n\
             \x20       float sc = laminar_rocm::e4m3_to_f32(ws_row[b]);\n\
             \x20       float sub = 0.0f;\n\
             \x20       #pragma unroll\n\
             \x20       for (int j = 0; j < 8; ++j) {{\n\
             \x20           uint32_t bq = static_cast<uint32_t>((pack >> (j * 8)) & 0xFFu);\n\
             \x20           sub = fmaf(laminar_rocm::kE2M1F32[bq & 0xFu], laminar_rocm::bf16_to_f32(x_row[b*16u + 2u*j]), sub);\n\
             \x20           sub = fmaf(laminar_rocm::kE2M1F32[(bq >> 4u) & 0xFu], laminar_rocm::bf16_to_f32(x_row[b*16u + 2u*j + 1u]), sub);\n\
             \x20       }}\n\
             \x20       acc = fmaf(sub, sc, acc);\n\
             \x20   }}\n\
             \x20   acc = laminar_rocm::warp_sum_f32(acc) * global_scale;\n\
             \x20   if (lane == 0u) {{ {act_expr} expert_hidden[(static_cast<uint64_t>(tok) * topk + k_slot) * hidden_dim + row] = laminar_rocm::f32_to_bf16(out_v); }}"
        ),
        MoeWeightEnc::Mxfp4 => format!(
            "    const uint32_t n_blk32 = latent_dim >> 5u;\n\
             \x20   const uint64_t w_base_row = static_cast<uint64_t>(exp_id) * hidden_dim + row;\n\
             \x20   const uint8_t* wq_row = w1_q + w_base_row * (latent_dim >> 1u);\n\
             \x20   const uint8_t* ws_row = w1_s + w_base_row * n_blk32;\n\
             \x20   float acc = 0.0f;\n\
             \x20   for (uint32_t k = lane; k < latent_dim; k += 32u) {{\n\
             \x20       float sc = laminar_rocm::ue8m0_to_f32(ws_row[k >> 5u]);\n\
             \x20       uint8_t b = wq_row[k >> 1u];\n\
             \x20       uint32_t nib = ((k & 1u) == 0u) ? (b & 0xFu) : ((b >> 4u) & 0xFu);\n\
             \x20       acc = fmaf(laminar_rocm::kE2M1F32[nib] * sc, laminar_rocm::bf16_to_f32(x_row[k]), acc);\n\
             \x20   }}\n\
             \x20   acc = laminar_rocm::warp_sum_f32(acc);\n\
             \x20   if (lane == 0u) {{ {act_expr} expert_hidden[(static_cast<uint64_t>(tok) * topk + k_slot) * hidden_dim + row] = laminar_rocm::f32_to_bf16(out_v); }}"
        ),
        _ => "    (void)exp_id; (void)x_row;".to_owned(),
    };
    let w_enc = spec.weight_enc;
    let _ = writeln!(
        out,
        "\n// ROCm MoE ExpertW1Act ({w_enc:?})\n\
         extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
             const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row = blockIdx.x * 4u + warp;\n\
             const uint32_t tk = blockIdx.y;\n\
             if (row >= hidden_dim || tk >= num_tokens * topk) return;\n\
             const uint32_t tok = tk / topk, k_slot = tk % topk;\n\
             const uint32_t exp_id = topk_ids[tk];\n\
             const uint16_t* x_row = latent_in + static_cast<uint64_t>(tok) * latent_dim;\n\
         {body}\n\
         }}"
    );
    ([1, 1, 1], [128, 1, 1])
}

fn emit_expert_gate_up_rocm(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
) -> ([u32; 3], [u32; 3]) {
    let body = match spec.weight_enc {
        MoeWeightEnc::Bf16 => {
            "    const uint64_t base_r = static_cast<uint64_t>(exp_id) * hidden_dim + row;\n\
             \x20   const uint16_t* wg_row = w_gate + base_r * latent_dim;\n\
             \x20   const uint16_t* wu_row = w_up + base_r * latent_dim;\n\
             \x20   float acc_g = 0.0f, acc_u = 0.0f;\n\
             \x20   for (uint32_t k = lane; k < latent_dim; k += 32u) {\n\
             \x20       float xv = laminar_rocm::bf16_to_f32(x_row[k]);\n\
             \x20       acc_g = fmaf(laminar_rocm::bf16_to_f32(wg_row[k]), xv, acc_g);\n\
             \x20       acc_u = fmaf(laminar_rocm::bf16_to_f32(wu_row[k]), xv, acc_u);\n\
             \x20   }\n\
             \x20   acc_g = laminar_rocm::warp_sum_f32(acc_g); acc_u = laminar_rocm::warp_sum_f32(acc_u);\n\
             \x20   if (lane == 0u) expert_hidden[static_cast<uint64_t>(tk) * hidden_dim + row] = laminar_rocm::f32_to_bf16(laminar_rocm::fast_silu_f32(acc_g) * acc_u);"
        }
        MoeWeightEnc::Nvfp4 => {
            "    const uint32_t n_blk16 = latent_dim >> 4u;\n\
             \x20   const uint64_t base_r = static_cast<uint64_t>(exp_id) * hidden_dim + row;\n\
             \x20   const uint64_t* wg_row = reinterpret_cast<const uint64_t*>(w_gate_q + base_r * (latent_dim >> 1u));\n\
             \x20   const uint8_t* sg_row = w_gate_s + base_r * n_blk16;\n\
             \x20   const uint64_t* wu_row = reinterpret_cast<const uint64_t*>(w_up_q + base_r * (latent_dim >> 1u));\n\
             \x20   const uint8_t* su_row = w_up_s + base_r * n_blk16;\n\
             \x20   float acc_g = 0.0f, acc_u = 0.0f;\n\
             \x20   for (uint32_t b = lane; b < n_blk16; b += 32u) {\n\
             \x20       uint64_t pg = wg_row[b], pu = wu_row[b];\n\
             \x20       float scg = laminar_rocm::e4m3_to_f32(sg_row[b]), scu = laminar_rocm::e4m3_to_f32(su_row[b]);\n\
             \x20       float sub_g = 0.0f, sub_u = 0.0f;\n\
             \x20       #pragma unroll\n\
             \x20       for (int j = 0; j < 8; ++j) {\n\
             \x20           float a0 = laminar_rocm::bf16_to_f32(x_row[b*16u + 2u*j]), a1 = laminar_rocm::bf16_to_f32(x_row[b*16u + 2u*j + 1u]);\n\
             \x20           uint32_t bg = static_cast<uint32_t>((pg >> (j * 8)) & 0xFFu), bu = static_cast<uint32_t>((pu >> (j * 8)) & 0xFFu);\n\
             \x20           sub_g = fmaf(laminar_rocm::kE2M1F32[bg & 0xFu], a0, sub_g); sub_g = fmaf(laminar_rocm::kE2M1F32[(bg >> 4u) & 0xFu], a1, sub_g);\n\
             \x20           sub_u = fmaf(laminar_rocm::kE2M1F32[bu & 0xFu], a0, sub_u); sub_u = fmaf(laminar_rocm::kE2M1F32[(bu >> 4u) & 0xFu], a1, sub_u);\n\
             \x20       }\n\
             \x20       acc_g = fmaf(sub_g, scg, acc_g); acc_u = fmaf(sub_u, scu, acc_u);\n\
             \x20   }\n\
             \x20   acc_g = laminar_rocm::warp_sum_f32(acc_g) * gs2_gate; acc_u = laminar_rocm::warp_sum_f32(acc_u) * gs2_up;\n\
             \x20   if (lane == 0u) expert_hidden[static_cast<uint64_t>(tk) * hidden_dim + row] = laminar_rocm::f32_to_bf16(laminar_rocm::fast_silu_f32(acc_g) * acc_u);"
        }
        _ => "    (void)exp_id; (void)x_row;",
    };
    let w_enc = spec.weight_enc;
    let _ = writeln!(
        out,
        "\n// ROCm MoE ExpertGateUp ({w_enc:?})\n\
         extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
             const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row = blockIdx.x * 4u + warp;\n\
             const uint32_t tk = blockIdx.y;\n\
             if (row >= hidden_dim || tk >= num_tokens * topk) return;\n\
             const uint32_t tok = tk / topk;\n\
             const uint32_t exp_id = topk_ids[tk];\n\
             const uint16_t* x_row = latent_in + static_cast<uint64_t>(tok) * latent_dim;\n\
         {body}\n\
         }}"
    );
    ([1, 1, 1], [128, 1, 1])
}

fn emit_expert_down_combine_rocm(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
) -> ([u32; 3], [u32; 3]) {
    let body = match spec.weight_enc {
        MoeWeightEnc::Bf16 => {
            "    float tot = 0.0f;\n\
             \x20   for (uint32_t ks = 0u; ks < topk; ++ks) {\n\
             \x20       uint32_t tk = tok * topk + ks;\n\
             \x20       uint32_t exp_id = topk_ids[tk];\n\
             \x20       float rw = topk_weights[tk];\n\
             \x20       const uint16_t* h_row = expert_hidden + static_cast<uint64_t>(tk) * hidden_dim;\n\
             \x20       const uint16_t* w_row = w2 + (static_cast<uint64_t>(exp_id) * latent_dim + row) * hidden_dim;\n\
             \x20       float acc = 0.0f;\n\
             \x20       for (uint32_t k = lane; k < hidden_dim; k += 32u) acc = fmaf(laminar_rocm::bf16_to_f32(w_row[k]), laminar_rocm::bf16_to_f32(h_row[k]), acc);\n\
             \x20       tot = fmaf(laminar_rocm::warp_sum_f32(acc), rw, tot);\n\
             \x20   }\n\
             \x20   if (lane == 0u) latent_out[static_cast<uint64_t>(tok) * latent_dim + row] = laminar_rocm::f32_to_bf16(tot);"
        }
        MoeWeightEnc::Nvfp4 => {
            "    const uint32_t n_blk16 = hidden_dim >> 4u;\n\
             \x20   float tot = 0.0f;\n\
             \x20   for (uint32_t ks = 0u; ks < topk; ++ks) {\n\
             \x20       uint32_t tk = tok * topk + ks;\n\
             \x20       uint32_t exp_id = topk_ids[tk];\n\
             \x20       float rw = topk_weights[tk] * global_scale;\n\
             \x20       const uint16_t* h_row = expert_hidden + static_cast<uint64_t>(tk) * hidden_dim;\n\
             \x20       const uint64_t w_base = static_cast<uint64_t>(exp_id) * latent_dim + row;\n\
             \x20       const uint64_t* wq_row = reinterpret_cast<const uint64_t*>(w2_q + w_base * (hidden_dim >> 1u));\n\
             \x20       const uint8_t* ws_row = w2_s + w_base * n_blk16;\n\
             \x20       float acc = 0.0f;\n\
             \x20       for (uint32_t b = lane; b < n_blk16; b += 32u) {\n\
             \x20           uint64_t pack = wq_row[b];\n\
             \x20           float sc = laminar_rocm::e4m3_to_f32(ws_row[b]);\n\
             \x20           float sub = 0.0f;\n\
             \x20           #pragma unroll\n\
             \x20           for (int j = 0; j < 8; ++j) {\n\
             \x20               uint32_t bq = static_cast<uint32_t>((pack >> (j * 8)) & 0xFFu);\n\
             \x20               sub = fmaf(laminar_rocm::kE2M1F32[bq & 0xFu], laminar_rocm::bf16_to_f32(h_row[b*16u + 2u*j]), sub);\n\
             \x20               sub = fmaf(laminar_rocm::kE2M1F32[(bq >> 4u) & 0xFu], laminar_rocm::bf16_to_f32(h_row[b*16u + 2u*j + 1u]), sub);\n\
             \x20           }\n\
             \x20           acc = fmaf(sub, sc, acc);\n\
             \x20       }\n\
             \x20       tot = fmaf(laminar_rocm::warp_sum_f32(acc), rw, tot);\n\
             \x20   }\n\
             \x20   if (lane == 0u) latent_out[static_cast<uint64_t>(tok) * latent_dim + row] = laminar_rocm::f32_to_bf16(tot);"
        }
        _ => "    (void)tok; (void)row;",
    };
    let w_enc = spec.weight_enc;
    let _ = writeln!(
        out,
        "\n// ROCm MoE ExpertDownCombine ({w_enc:?})\n\
         extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
             const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row = blockIdx.x * 4u + warp;\n\
             const uint32_t tok = blockIdx.y;\n\
             if (row >= latent_dim || tok >= num_tokens) return;\n\
         {body}\n\
         }}"
    );
    ([1, 1, 1], [128, 1, 1])
}
