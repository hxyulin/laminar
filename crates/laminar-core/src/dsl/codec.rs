//! Pluggable, target-specialized [`QuantFormat`] / [`QuantEncoding`] codec registry for Laminar.
//!
//! Provides a single source of truth across CUDA (`sm_120a` Blackwell `cvt.rn.f16x2.e2m1x2`,
//! `sm_89` Ada `prmt.b32`, and `sm_80` / software fallbacks) and Apple Silicon Metal (MSL 3.1
//! 0-select IEEE FP16 E2M1 ALU, branchless FP8 E4M3 ALU, MXFP8 UE8M0, INT8, affine INT4-G64,
//! BF16, F16, and F32) for:
//! - Storage element types and row byte-stride expressions
//! - Companion scale-buffer ABI parameter synthesis (`_s` / `_scales`, `_s2` / `_outer`)
//! - Vectorized global/device load emitters (`evict_first_l2`, `streaming_cs`, `cached_ca`)
//! - Vectorized decode/dot snippets and scalar encode/quantize helpers

use std::fmt::Write as _;

use crate::dsl::{
    epilogue_expr::TileParam,
    quant::QuantFormat,
    schedule::{LoadPolicy, TargetArch},
    spec::{ArgRole, MemLayout, QuantEncoding},
};

/// CUDA ISA specialization tier for quantized format decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CudaCodecTier {
    /// Blackwell (`sm_120a+`): native `cvt.rn.f16x2.e2m1x2` FP4 and FP8 hardware decode.
    BlackwellSm120,
    /// Ada / Hopper (`sm_89` / `sm_90a`): native FP8 hardware decode + 1-inst `prmt.b32` E2M1 decode.
    AdaHopperSm89,
    /// Ampere / Turing (`sm_80` / `sm_86` / `sm_75`): software FP8 + `prmt.b32` E2M1 decode.
    AmpereFallback,
}

impl CudaCodecTier {
    /// Selects the appropriate CUDA codec tier for `arch`.
    #[must_use]
    pub const fn from_arch(arch: TargetArch) -> Self {
        match arch {
            TargetArch::CudaSm120a | TargetArch::CudaSm121a => Self::BlackwellSm120,
            TargetArch::CudaSm89 | TargetArch::CudaSm90a | TargetArch::CudaSm100a => {
                Self::AdaHopperSm89
            }
            _ => Self::AmpereFallback,
        }
    }

    /// Human-readable description of the E2M1 decode instruction sequence for this tier.
    #[must_use]
    pub const fn e2m1_decode_strategy(self) -> &'static str {
        match self {
            Self::BlackwellSm120 => "cvt.rn.f16x2.e2m1x2 (Blackwell native FP4)",
            Self::AdaHopperSm89 => "prmt.b32 (Ada/Hopper 1-inst byte permute)",
            Self::AmpereFallback => "prmt.b32 (Ampere/Turing software E2M1)",
        }
    }
}

/// Naming convention for companion block-scale and outer-scale ABI buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompanionNaming {
    /// Siphon expert / grouped convention: `<prefix>_w`, `<prefix>_s`, `<prefix>_s2`.
    ShortSuffix,
    /// Standard dense GEMV convention: `<prefix>`, `<prefix>_scales`, `<prefix>_outer`.
    LongSuffix,
}

/// Reusable target-specialized codec descriptor for a supported [`QuantEncoding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormatCodec {
    /// Canonical DSL encoding.
    pub encoding: QuantEncoding,
    /// Logical quantization format.
    pub format: QuantFormat,
    /// Payload bits per logical element.
    pub payload_bits: usize,
    /// Per-group scale size in logical elements (`None` for ungrouped formats).
    pub group_size: Option<usize>,
    /// Element encoding of companion per-group scale buffer, if any.
    pub block_scale_enc: Option<QuantEncoding>,
    /// Element encoding of companion per-row/per-expert outer scale buffer, if any.
    pub outer_scale_enc: Option<QuantEncoding>,
    /// Logical elements packed into one 128-bit (`uint4`) payload load.
    pub elems_per_u4: usize,
    /// Logical elements packed into one 64-bit (`uint2`) payload load.
    pub elems_per_u2: usize,
}

impl FormatCodec {
    /// Resolves the [`FormatCodec`] for any numeric [`QuantEncoding`] supported by Contraction IR.
    #[must_use]
    pub const fn for_encoding(encoding: QuantEncoding) -> Option<Self> {
        match encoding {
            QuantEncoding::Nvfp4 => Some(Self {
                encoding,
                format: QuantFormat::Nvfp4,
                payload_bits: 4,
                group_size: Some(16),
                block_scale_enc: Some(QuantEncoding::U8),
                outer_scale_enc: Some(QuantEncoding::F32),
                elems_per_u4: 32,
                elems_per_u2: 16,
            }),
            QuantEncoding::Fp8E4m3 => Some(Self {
                encoding,
                format: QuantFormat::Fp8E4m3,
                payload_bits: 8,
                group_size: None,
                block_scale_enc: None,
                outer_scale_enc: None,
                elems_per_u4: 16,
                elems_per_u2: 8,
            }),
            QuantEncoding::Mxfp8 => Some(Self {
                encoding,
                format: QuantFormat::Mxfp8,
                payload_bits: 8,
                group_size: Some(32),
                block_scale_enc: Some(QuantEncoding::U8),
                outer_scale_enc: None,
                elems_per_u4: 16,
                elems_per_u2: 8,
            }),
            QuantEncoding::Int8 => Some(Self {
                encoding,
                format: QuantFormat::Int8,
                payload_bits: 8,
                group_size: None,
                block_scale_enc: None,
                outer_scale_enc: None,
                elems_per_u4: 16,
                elems_per_u2: 8,
            }),
            QuantEncoding::Int4G64 => Some(Self {
                encoding,
                format: QuantFormat::Q4G64,
                payload_bits: 4,
                group_size: Some(64),
                block_scale_enc: Some(QuantEncoding::U32), // packed half2 (scale, bias)
                outer_scale_enc: None,
                elems_per_u4: 32,
                elems_per_u2: 16,
            }),
            QuantEncoding::Bf16 => Some(Self {
                encoding,
                format: QuantFormat::Bf16,
                payload_bits: 16,
                group_size: None,
                block_scale_enc: None,
                outer_scale_enc: None,
                elems_per_u4: 8,
                elems_per_u2: 4,
            }),
            QuantEncoding::F16 => Some(Self {
                encoding,
                format: QuantFormat::F16,
                payload_bits: 16,
                group_size: None,
                block_scale_enc: None,
                outer_scale_enc: None,
                elems_per_u4: 8,
                elems_per_u2: 4,
            }),
            QuantEncoding::F32 => Some(Self {
                encoding,
                format: QuantFormat::F32,
                payload_bits: 32,
                group_size: None,
                block_scale_enc: None,
                outer_scale_enc: None,
                elems_per_u4: 4,
                elems_per_u2: 2,
            }),
            _ => None,
        }
    }

    /// Resolves the [`FormatCodec`] for a [`QuantFormat`].
    #[must_use]
    pub const fn for_quant_format(format: QuantFormat) -> Option<Self> {
        let enc = match format {
            QuantFormat::Nvfp4 => QuantEncoding::Nvfp4,
            QuantFormat::Fp8E4m3 => QuantEncoding::Fp8E4m3,
            QuantFormat::Mxfp8 => QuantEncoding::Mxfp8,
            QuantFormat::Int8 => QuantEncoding::Int8,
            QuantFormat::Q4G64 => QuantEncoding::Int4G64,
            QuantFormat::Bf16 => QuantEncoding::Bf16,
            QuantFormat::F16 => QuantEncoding::F16,
            QuantFormat::F32 => QuantEncoding::F32,
            QuantFormat::Q4G32 => return None,
        };
        Self::for_encoding(enc)
    }

    /// Canonical CUDA C++ payload storage type name.
    #[must_use]
    pub const fn cuda_storage_type(self) -> &'static str {
        self.encoding.cuda_storage_type()
    }

    /// Canonical Metal Shading Language payload storage type name.
    #[must_use]
    pub const fn metal_storage_type(self) -> &'static str {
        self.encoding.metal_storage_type()
    }

    /// Returns `true` if this format requires a companion block-scale tensor.
    #[must_use]
    pub const fn has_block_scales(self) -> bool {
        self.block_scale_enc.is_some()
    }

    /// Returns `true` if this format carries a companion outer-scale (`f32`) tensor.
    #[must_use]
    pub const fn has_outer_scale(self) -> bool {
        self.outer_scale_enc.is_some()
    }

    /// Synthesizes the ordered payload + companion scale buffer [`TileParam`]s for a tensor
    /// operand (e.g. `gate_w, gate_s, gate_s2` or `w, w_scales, w_outer`).
    #[must_use]
    pub fn abi_params(
        self,
        prefix: &str,
        role: ArgRole,
        read_only: bool,
        naming: CompanionNaming,
    ) -> Vec<TileParam> {
        let (payload_name, scale_name, outer_name) = match naming {
            CompanionNaming::ShortSuffix => (
                format!("{prefix}_w"),
                format!("{prefix}_s"),
                format!("{prefix}_s2"),
            ),
            CompanionNaming::LongSuffix => (
                prefix.to_owned(),
                format!("{prefix}_scales"),
                format!("{prefix}_outer"),
            ),
        };
        let mut out = vec![TileParam::Buffer {
            name: payload_name,
            role,
            encoding: self.encoding,
            read_only,
            layout: MemLayout::RowMajor,
            shape: None,
        }];
        if let Some(s_enc) = self.block_scale_enc {
            out.push(TileParam::Buffer {
                name: scale_name,
                role,
                encoding: s_enc,
                read_only,
                layout: MemLayout::RowMajor,
                shape: None,
            });
        }
        if let Some(o_enc) = self.outer_scale_enc {
            out.push(TileParam::Buffer {
                name: outer_name,
                role,
                encoding: o_enc,
                read_only,
                layout: MemLayout::RowMajor,
                shape: None,
            });
        }
        out
    }

    /// Payload row size in bytes as a C/CUDA/MSL `size_t` expression given logical width `k_expr`.
    #[must_use]
    pub fn row_bytes_expr(self, k_expr: &str) -> String {
        match self.payload_bits {
            4 => format!("(static_cast<size_t>({k_expr}) >> 1)"),
            8 => format!("static_cast<size_t>({k_expr})"),
            16 => format!("(static_cast<size_t>({k_expr}) << 1)"),
            32 => format!("(static_cast<size_t>({k_expr}) << 2)"),
            bits => format!("((static_cast<size_t>({k_expr}) * {bits}ull + 7ull) >> 3)"),
        }
    }

    /// Companion block-scale row size in elements (in `scale_enc` units) as a C/CUDA `size_t` expr.
    #[must_use]
    pub fn scale_row_elems_expr(self, k_expr: &str) -> Option<String> {
        let gs = self.group_size?;
        if gs.is_power_of_two() {
            let shift = gs.trailing_zeros();
            Some(format!("(static_cast<size_t>({k_expr}) >> {shift})"))
        } else {
            Some(format!("(static_cast<size_t>({k_expr}) / {gs}ull)"))
        }
    }

    /// Payload row size in bytes as a Metal `size_t` expression given logical width `k_expr`.
    #[must_use]
    pub fn metal_row_bytes_expr(self, k_expr: &str) -> String {
        match self.payload_bits {
            4 => format!("(size_t({k_expr}) >> 1)"),
            8 => format!("size_t({k_expr})"),
            16 => format!("(size_t({k_expr}) << 1)"),
            32 => format!("(size_t({k_expr}) << 2)"),
            bits => format!("((size_t({k_expr}) * {bits}ul + 7ul) >> 3)"),
        }
    }

    /// Companion block-scale row size in elements as a Metal `size_t` expression.
    #[must_use]
    pub fn metal_scale_row_elems_expr(self, k_expr: &str) -> Option<String> {
        let gs = self.group_size?;
        if gs.is_power_of_two() {
            let shift = gs.trailing_zeros();
            Some(format!("(size_t({k_expr}) >> {shift})"))
        } else {
            Some(format!("(size_t({k_expr}) / {gs}ul)"))
        }
    }

    // -------------------------------------------------------------------------
    // CUDA Target-Specialized Load / Decode / Dot / Encode Emitters
    // -------------------------------------------------------------------------

    /// Emits a CUDA 128-bit (`uint4`) weight load call respecting [`LoadPolicy`].
    #[must_use]
    pub fn cuda_load_u4(
        ptr_expr: &str,
        policy: LoadPolicy,
        policy_var: &str,
        use_256b: bool,
    ) -> String {
        match policy {
            LoadPolicy::EvictFirstL2 if use_256b => {
                format!("siphon_dsl::load_weight_evict_256b({ptr_expr}, {policy_var})")
            }
            LoadPolicy::EvictFirstL2 => {
                format!("siphon_dsl::load_weight_evict({ptr_expr}, {policy_var})")
            }
            LoadPolicy::StreamingCs => format!("siphon_dsl::load_weight_stream({ptr_expr})"),
            LoadPolicy::CachedCa | LoadPolicy::CpAsync | LoadPolicy::TmaBulk => {
                format!("siphon_dsl::load_weight_ca({ptr_expr})")
            }
        }
    }

    /// Emits a CUDA 64-bit (`uint2`) weight load call respecting [`LoadPolicy`].
    #[must_use]
    pub fn cuda_load_u2(ptr_expr: &str, policy: LoadPolicy, policy_var: &str) -> String {
        match policy {
            LoadPolicy::EvictFirstL2 => {
                format!("siphon_dsl::load_weight_u2_evict({ptr_expr}, {policy_var})")
            }
            LoadPolicy::StreamingCs
            | LoadPolicy::CachedCa
            | LoadPolicy::CpAsync
            | LoadPolicy::TmaBulk => {
                format!("siphon_dsl::load_weight_u2({ptr_expr})")
            }
        }
    }

    /// Emits a CUDA scalar decode expression turning a raw storage value into `float`.
    #[must_use]
    pub fn cuda_decode_scalar(self, raw_expr: &str) -> String {
        match self.encoding {
            QuantEncoding::Bf16 => format!("siphon_dsl::bf16_to_f32({raw_expr})"),
            QuantEncoding::F16 => format!("__half2float({raw_expr})"),
            QuantEncoding::F32 => raw_expr.to_owned(),
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                format!("siphon_dsl::e4m3_to_f32({raw_expr})")
            }
            QuantEncoding::Nvfp4 => {
                format!("siphon_dsl::e2m1x2_to_float2(static_cast<uint32_t>({raw_expr}) & 0xfu).x")
            }
            QuantEncoding::Int4G64 => format!("static_cast<float>(({raw_expr}) & 0xfu)"),
            _ => format!("static_cast<float>({raw_expr})"),
        }
    }

    /// Emits a CUDA scalar encode/quantize expression turning a `float` into this storage type.
    #[must_use]
    pub fn cuda_encode_scalar(self, val_expr: &str) -> String {
        match self.encoding {
            QuantEncoding::Bf16 => format!("siphon_dsl::f32_to_bf16({val_expr})"),
            QuantEncoding::F16 => format!("__float2half_rn({val_expr})"),
            QuantEncoding::F32 => val_expr.to_owned(),
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                format!("siphon_dsl::f32_to_fp8_e4m3_bits({val_expr})")
            }
            QuantEncoding::Int8 => {
                format!(
                    "static_cast<int8_t>(__float2int_rn(fminf(fmaxf({val_expr}, -127.0f), 127.0f)))"
                )
            }
            QuantEncoding::Nvfp4 => format!("siphon_dsl::f32_to_e2m1_nibble({val_expr})"),
            _ => format!("static_cast<{}>({val_expr})", self.cuda_storage_type()),
        }
    }

    /// Emits CUDA code that loads `count` elements from `act_ptr[elem_base .. elem_base + count]`
    /// into `float4` variables `{prefix}0 .. {prefix}{count/4 - 1}`.
    #[must_use]
    pub fn cuda_emit_load_act_f4(
        act_enc: QuantEncoding,
        prefix: &str,
        act_ptr: &str,
        elem_base_expr: &str,
        count_f4: usize,
        indent: &str,
    ) -> String {
        let mut s = String::new();
        match act_enc {
            QuantEncoding::Bf16 => {
                let mut i = 0usize;
                while i + 1 < count_f4 {
                    let u4_off = i / 2;
                    let _ = writeln!(
                        s,
                        "{indent}const uint4 _{prefix}_u{u4_off} = reinterpret_cast<const uint4*>({act_ptr} + ({elem_base_expr}))[{u4_off}];\n\
                         {indent}const float4 {prefix}{i} = make_float4(siphon_dsl::bf16_lo(_{prefix}_u{u4_off}.x), siphon_dsl::bf16_hi(_{prefix}_u{u4_off}.x), siphon_dsl::bf16_lo(_{prefix}_u{u4_off}.y), siphon_dsl::bf16_hi(_{prefix}_u{u4_off}.y));\n\
                         {indent}const float4 {prefix}{} = make_float4(siphon_dsl::bf16_lo(_{prefix}_u{u4_off}.z), siphon_dsl::bf16_hi(_{prefix}_u{u4_off}.z), siphon_dsl::bf16_lo(_{prefix}_u{u4_off}.w), siphon_dsl::bf16_hi(_{prefix}_u{u4_off}.w));",
                        i + 1
                    );
                    i += 2;
                }
                if i < count_f4 {
                    let _ = writeln!(
                        s,
                        "{indent}const uint2 _{prefix}_u{i} = reinterpret_cast<const uint2*>({act_ptr} + ({elem_base_expr}))[{i}];\n\
                         {indent}const float4 {prefix}{i} = make_float4(siphon_dsl::bf16_lo(_{prefix}_u{i}.x), siphon_dsl::bf16_hi(_{prefix}_u{i}.x), siphon_dsl::bf16_lo(_{prefix}_u{i}.y), siphon_dsl::bf16_hi(_{prefix}_u{i}.y));"
                    );
                }
            }
            QuantEncoding::F16 => {
                for i in 0..count_f4 {
                    let _ = writeln!(
                        s,
                        "{indent}const uint2 _{prefix}_h{i} = reinterpret_cast<const uint2*>({act_ptr} + ({elem_base_expr}))[{i}];\n\
                         {indent}float _{prefix}_a{i}[4]; siphon_dsl::decode_f16x4(_{prefix}_h{i}, _{prefix}_a{i});\n\
                         {indent}const float4 {prefix}{i} = make_float4(_{prefix}_a{i}[0], _{prefix}_a{i}[1], _{prefix}_a{i}[2], _{prefix}_a{i}[3]);"
                    );
                }
            }
            QuantEncoding::F32 => {
                for i in 0..count_f4 {
                    let _ = writeln!(
                        s,
                        "{indent}const float4 {prefix}{i} = reinterpret_cast<const float4*>({act_ptr} + ({elem_base_expr}))[{i}];"
                    );
                }
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                for i in 0..count_f4 {
                    let _ = writeln!(
                        s,
                        "{indent}const uint32_t _{prefix}_p{i} = reinterpret_cast<const uint32_t*>({act_ptr} + ({elem_base_expr}))[{i}];\n\
                         {indent}float _{prefix}_a{i}[4]; siphon_dsl::decode_e4m3x4(_{prefix}_p{i}, _{prefix}_a{i});\n\
                         {indent}const float4 {prefix}{i} = make_float4(_{prefix}_a{i}[0], _{prefix}_a{i}[1], _{prefix}_a{i}[2], _{prefix}_a{i}[3]);"
                    );
                }
            }
            QuantEncoding::Int8 => {
                for i in 0..count_f4 {
                    let _ = writeln!(
                        s,
                        "{indent}const uint32_t _{prefix}_p{i} = reinterpret_cast<const uint32_t*>({act_ptr} + ({elem_base_expr}))[{i}];\n\
                         {indent}float _{prefix}_a{i}[4]; siphon_dsl::decode_i8x4(_{prefix}_p{i}, _{prefix}_a{i});\n\
                         {indent}const float4 {prefix}{i} = make_float4(_{prefix}_a{i}[0], _{prefix}_a{i}[1], _{prefix}_a{i}[2], _{prefix}_a{i}[3]);"
                    );
                }
            }
            _ => {
                for i in 0..count_f4 {
                    let off = i * 4;
                    let _ = writeln!(
                        s,
                        "{indent}const float4 {prefix}{i} = make_float4(static_cast<float>({act_ptr}[({elem_base_expr}) + {off}]), static_cast<float>({act_ptr}[({elem_base_expr}) + {}]), static_cast<float>({act_ptr}[({elem_base_expr}) + {}]), static_cast<float>({act_ptr}[({elem_base_expr}) + {}]));",
                        off + 1,
                        off + 2,
                        off + 3
                    );
                }
            }
        }
        s
    }

    /// Emits a CUDA chunk accumulation snippet for one 128-bit `uint4` weight word (`wv_var`)
    /// at chunk index `idx_expr` (covering `self.elems_per_u4` logical elements along `K`).
    ///
    /// Uses `siphon_dsl::dot16_e2m1_bf16` (Blackwell `cvt.rn.f16x2.e2m1x2` / Ada `prmt.b32`)
    /// for NVFP4, `dot4_e4m3_f4` for FP8/MXFP8, `dot4_i8_f4` / `dot16_i8_dp4a` for INT8,
    /// `dot8_q4_f4` + affine half2 scale/bias for INT4-G64, and native BF16/F16/F32 FMAs.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Parameterized codegen helper covering all 8 QuantEncoding formats for CUDA u4 chunk dot products."
    )]
    #[must_use]
    pub fn cuda_emit_dot_u4_chunk(
        self,
        act_enc: QuantEncoding,
        wv_var: &str,
        scale_row_ptr: Option<&str>,
        act_ptr: &str,
        idx_expr: &str,
        acc_var: &str,
        indent: &str,
    ) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "{indent}{{");
        let inner = format!("{indent}    ");
        let indent = inner.as_str();
        match self.encoding {
            QuantEncoding::Nvfp4 => {
                let s_ptr = scale_row_ptr.unwrap_or("nullptr");
                if act_enc == QuantEncoding::Bf16 {
                    let _ = writeln!(
                        s,
                        "{indent}const uint16_t _sc_pair = reinterpret_cast<const uint16_t*>({s_ptr})[{idx_expr}];\n\
                         {indent}const uint32_t* _xp0 = reinterpret_cast<const uint32_t*>({act_ptr}) + static_cast<size_t>({idx_expr}) * 16ull;\n\
                         {indent}{acc_var} = fmaf(siphon_dsl::dot16_e2m1_bf16(_xp0, {wv_var}.x, {wv_var}.y), siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(_sc_pair & 0xffu)), {acc_var});\n\
                         {indent}{acc_var} = fmaf(siphon_dsl::dot16_e2m1_bf16(_xp0 + 8, {wv_var}.z, {wv_var}.w), siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(_sc_pair >> 8)), {acc_var});"
                    );
                } else {
                    let _ = writeln!(
                        s,
                        "{indent}const uint16_t _sc_pair = reinterpret_cast<const uint16_t*>({s_ptr})[{idx_expr}];\n\
                         {indent}const float _sc0 = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(_sc_pair & 0xffu));\n\
                         {indent}const float _sc1 = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(_sc_pair >> 8));"
                    );
                    let load_lo = Self::cuda_emit_load_act_f4(
                        act_enc,
                        "_xl",
                        act_ptr,
                        &format!("static_cast<size_t>({idx_expr}) * 32ull"),
                        4,
                        indent,
                    );
                    s.push_str(&load_lo);
                    let _ = writeln!(
                        s,
                        "{indent}{{\n\
                         {indent}    const float4 _xv[4] = {{_xl0, _xl1, _xl2, _xl3}};\n\
                         {indent}    const uint32_t _ww[2] = {{{wv_var}.x, {wv_var}.y}};\n\
                         {indent}    float _d0 = 0.0f;\n\
                         {indent}    #pragma unroll\n\
                         {indent}    for (int _wi = 0; _wi < 2; ++_wi) {{\n\
                         {indent}        const float2 _a = siphon_dsl::e2m1x2_to_float2(_ww[_wi] & 0xffu);\n\
                         {indent}        const float2 _b = siphon_dsl::e2m1x2_to_float2((_ww[_wi] >> 8) & 0xffu);\n\
                         {indent}        const float2 _c = siphon_dsl::e2m1x2_to_float2((_ww[_wi] >> 16) & 0xffu);\n\
                         {indent}        const float2 _d = siphon_dsl::e2m1x2_to_float2(_ww[_wi] >> 24);\n\
                         {indent}        _d0 = fmaf(_a.x, _xv[_wi * 2].x, fmaf(_a.y, _xv[_wi * 2].y, fmaf(_b.x, _xv[_wi * 2].z, fmaf(_b.y, _xv[_wi * 2].w, _d0))));\n\
                         {indent}        _d0 = fmaf(_c.x, _xv[_wi * 2 + 1].x, fmaf(_c.y, _xv[_wi * 2 + 1].y, fmaf(_d.x, _xv[_wi * 2 + 1].z, fmaf(_d.y, _xv[_wi * 2 + 1].w, _d0))));\n\
                         {indent}    }}\n\
                         {indent}    {acc_var} = fmaf(_d0, _sc0, {acc_var});\n\
                         {indent}}}"
                    );
                    let load_hi = Self::cuda_emit_load_act_f4(
                        act_enc,
                        "_xh",
                        act_ptr,
                        &format!("static_cast<size_t>({idx_expr}) * 32ull + 16ull"),
                        4,
                        indent,
                    );
                    s.push_str(&load_hi);
                    let _ = writeln!(
                        s,
                        "{indent}{{\n\
                         {indent}    const float4 _xv[4] = {{_xh0, _xh1, _xh2, _xh3}};\n\
                         {indent}    const uint32_t _ww[2] = {{{wv_var}.z, {wv_var}.w}};\n\
                         {indent}    float _d1 = 0.0f;\n\
                         {indent}    #pragma unroll\n\
                         {indent}    for (int _wi = 0; _wi < 2; ++_wi) {{\n\
                         {indent}        const float2 _a = siphon_dsl::e2m1x2_to_float2(_ww[_wi] & 0xffu);\n\
                         {indent}        const float2 _b = siphon_dsl::e2m1x2_to_float2((_ww[_wi] >> 8) & 0xffu);\n\
                         {indent}        const float2 _c = siphon_dsl::e2m1x2_to_float2((_ww[_wi] >> 16) & 0xffu);\n\
                         {indent}        const float2 _d = siphon_dsl::e2m1x2_to_float2(_ww[_wi] >> 24);\n\
                         {indent}        _d1 = fmaf(_a.x, _xv[_wi * 2].x, fmaf(_a.y, _xv[_wi * 2].y, fmaf(_b.x, _xv[_wi * 2].z, fmaf(_b.y, _xv[_wi * 2].w, _d1))));\n\
                         {indent}        _d1 = fmaf(_c.x, _xv[_wi * 2 + 1].x, fmaf(_c.y, _xv[_wi * 2 + 1].y, fmaf(_d.x, _xv[_wi * 2 + 1].z, fmaf(_d.y, _xv[_wi * 2 + 1].w, _d1))));\n\
                         {indent}    }}\n\
                         {indent}    {acc_var} = fmaf(_d1, _sc1, {acc_var});\n\
                         {indent}}}"
                    );
                }
            }
            QuantEncoding::Fp8E4m3 => {
                let load_x = Self::cuda_emit_load_act_f4(
                    act_enc,
                    "_xf",
                    act_ptr,
                    &format!("static_cast<size_t>({idx_expr}) * 16ull"),
                    4,
                    indent,
                );
                s.push_str(&load_x);
                let _ = writeln!(
                    s,
                    "{indent}{acc_var} += (siphon_dsl::dot4_e4m3_f4({wv_var}.x, _xf0) + siphon_dsl::dot4_e4m3_f4({wv_var}.y, _xf1)) +\n\
                     {indent}            (siphon_dsl::dot4_e4m3_f4({wv_var}.z, _xf2) + siphon_dsl::dot4_e4m3_f4({wv_var}.w, _xf3));"
                );
            }
            QuantEncoding::Mxfp8 => {
                let s_ptr = scale_row_ptr.unwrap_or("nullptr");
                let load_x = Self::cuda_emit_load_act_f4(
                    act_enc,
                    "_xm",
                    act_ptr,
                    &format!("static_cast<size_t>({idx_expr}) * 16ull"),
                    4,
                    indent,
                );
                s.push_str(&load_x);
                let _ = writeln!(
                    s,
                    "{indent}const float _mxs = siphon_dsl::ue8m0_to_f32({s_ptr}[({idx_expr}) >> 1]);\n\
                     {indent}const float _mxd = (siphon_dsl::dot4_e4m3_f4({wv_var}.x, _xm0) + siphon_dsl::dot4_e4m3_f4({wv_var}.y, _xm1)) +\n\
                     {indent}                   (siphon_dsl::dot4_e4m3_f4({wv_var}.z, _xm2) + siphon_dsl::dot4_e4m3_f4({wv_var}.w, _xm3));\n\
                     {indent}{acc_var} = fmaf(_mxd, _mxs, {acc_var});"
                );
            }
            QuantEncoding::Int8 => {
                if act_enc == QuantEncoding::Int8 {
                    let _ = writeln!(
                        s,
                        "{indent}const uint4 _xi = reinterpret_cast<const uint4*>({act_ptr})[{idx_expr}];\n\
                         {indent}{acc_var} += static_cast<float>(siphon_dsl::dot16_i8_dp4a({wv_var}, _xi, 0));"
                    );
                } else {
                    let load_x = Self::cuda_emit_load_act_f4(
                        act_enc,
                        "_xi",
                        act_ptr,
                        &format!("static_cast<size_t>({idx_expr}) * 16ull"),
                        4,
                        indent,
                    );
                    s.push_str(&load_x);
                    let _ = writeln!(
                        s,
                        "{indent}{acc_var} += (siphon_dsl::dot4_i8_f4({wv_var}.x, _xi0) + siphon_dsl::dot4_i8_f4({wv_var}.y, _xi1)) +\n\
                         {indent}            (siphon_dsl::dot4_i8_f4({wv_var}.z, _xi2) + siphon_dsl::dot4_i8_f4({wv_var}.w, _xi3));"
                    );
                }
            }
            QuantEncoding::Int4G64 => {
                let s_ptr = scale_row_ptr.unwrap_or("nullptr");
                let load_lo = Self::cuda_emit_load_act_f4(
                    act_enc,
                    "_xq0",
                    act_ptr,
                    &format!("static_cast<size_t>({idx_expr}) * 32ull"),
                    4,
                    indent,
                );
                let load_hi = Self::cuda_emit_load_act_f4(
                    act_enc,
                    "_xq1",
                    act_ptr,
                    &format!("static_cast<size_t>({idx_expr}) * 32ull + 16ull"),
                    4,
                    indent,
                );
                s.push_str(&load_lo);
                s.push_str(&load_hi);
                let _ = writeln!(
                    s,
                    "{indent}const __half2 _sb = reinterpret_cast<const __half2*>({s_ptr})[({idx_expr}) >> 1];\n\
                     {indent}const float _qs = __low2float(_sb);\n\
                     {indent}const float _qb = __high2float(_sb);\n\
                     {indent}const float _qd = (siphon_dsl::dot8_q4_f4({wv_var}.x, _xq00, _xq01) + siphon_dsl::dot8_q4_f4({wv_var}.y, _xq02, _xq03)) +\n\
                     {indent}                  (siphon_dsl::dot8_q4_f4({wv_var}.z, _xq10, _xq11) + siphon_dsl::dot8_q4_f4({wv_var}.w, _xq12, _xq13));\n\
                     {indent}const float4 _xs0 = make_float4(_xq00.x + _xq01.x + _xq02.x + _xq03.x + _xq10.x + _xq11.x + _xq12.x + _xq13.x,\n\
                     {indent}                                _xq00.y + _xq01.y + _xq02.y + _xq03.y + _xq10.y + _xq11.y + _xq12.y + _xq13.y,\n\
                     {indent}                                _xq00.z + _xq01.z + _xq02.z + _xq03.z + _xq10.z + _xq11.z + _xq12.z + _xq13.z,\n\
                     {indent}                                _xq00.w + _xq01.w + _xq02.w + _xq03.w + _xq10.w + _xq11.w + _xq12.w + _xq13.w);\n\
                     {indent}const float _xsum = (_xs0.x + _xs0.y) + (_xs0.z + _xs0.w);\n\
                     {indent}{acc_var} = fmaf(_qd, _qs, fmaf(_xsum, _qb, {acc_var}));"
                );
            }
            QuantEncoding::Bf16 => {
                let load_x = Self::cuda_emit_load_act_f4(
                    act_enc,
                    "_xb",
                    act_ptr,
                    &format!("static_cast<size_t>({idx_expr}) * 8ull"),
                    2,
                    indent,
                );
                s.push_str(&load_x);
                let _ = writeln!(
                    s,
                    "{indent}{acc_var} = fmaf(siphon_dsl::bf16_lo({wv_var}.x), _xb0.x, fmaf(siphon_dsl::bf16_hi({wv_var}.x), _xb0.y,\n\
                     {indent}            fmaf(siphon_dsl::bf16_lo({wv_var}.y), _xb0.z, fmaf(siphon_dsl::bf16_hi({wv_var}.y), _xb0.w, {acc_var}))));\n\
                     {indent}{acc_var} = fmaf(siphon_dsl::bf16_lo({wv_var}.z), _xb1.x, fmaf(siphon_dsl::bf16_hi({wv_var}.z), _xb1.y,\n\
                     {indent}            fmaf(siphon_dsl::bf16_lo({wv_var}.w), _xb1.z, fmaf(siphon_dsl::bf16_hi({wv_var}.w), _xb1.w, {acc_var}))));"
                );
            }
            QuantEncoding::F16 => {
                let load_x = Self::cuda_emit_load_act_f4(
                    act_enc,
                    "_xh",
                    act_ptr,
                    &format!("static_cast<size_t>({idx_expr}) * 8ull"),
                    2,
                    indent,
                );
                s.push_str(&load_x);
                let _ = writeln!(
                    s,
                    "{indent}float _wh0[4], _wh1[4];\n\
                     {indent}siphon_dsl::decode_f16x4(make_uint2({wv_var}.x, {wv_var}.y), _wh0);\n\
                     {indent}siphon_dsl::decode_f16x4(make_uint2({wv_var}.z, {wv_var}.w), _wh1);\n\
                     {indent}{acc_var} = fmaf(_wh0[0], _xh0.x, fmaf(_wh0[1], _xh0.y, fmaf(_wh0[2], _xh0.z, fmaf(_wh0[3], _xh0.w, {acc_var}))));\n\
                     {indent}{acc_var} = fmaf(_wh1[0], _xh1.x, fmaf(_wh1[1], _xh1.y, fmaf(_wh1[2], _xh1.z, fmaf(_wh1[3], _xh1.w, {acc_var}))));"
                );
            }
            QuantEncoding::F32 => {
                let load_x = Self::cuda_emit_load_act_f4(
                    act_enc,
                    "_xf",
                    act_ptr,
                    &format!("static_cast<size_t>({idx_expr}) * 4ull"),
                    1,
                    indent,
                );
                s.push_str(&load_x);
                let _ = writeln!(
                    s,
                    "{indent}const float4 _wf = make_float4(__uint_as_float({wv_var}.x), __uint_as_float({wv_var}.y), __uint_as_float({wv_var}.z), __uint_as_float({wv_var}.w));\n\
                     {indent}{acc_var} = fmaf(_wf.x, _xf0.x, fmaf(_wf.y, _xf0.y, fmaf(_wf.z, _xf0.z, fmaf(_wf.w, _xf0.w, {acc_var}))));"
                );
            }
            _ => {}
        }
        let _ = writeln!(s, "{indent}}}");
        s
    }

    // -------------------------------------------------------------------------
    // Apple Silicon Metal (MSL 3.1) Load / Decode / Dot / Encode Emitters
    // -------------------------------------------------------------------------

    /// Emits a Metal MSL 3.1 scalar decode expression turning a raw storage value into `float`.
    #[must_use]
    pub fn metal_decode_scalar(self, raw_expr: &str) -> String {
        match self.encoding {
            QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::Int8 => {
                format!("float({raw_expr})")
            }
            QuantEncoding::F32 => raw_expr.to_owned(),
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                format!("e4m3_to_f32({raw_expr})")
            }
            QuantEncoding::Nvfp4 => format!("e2m1_decode({raw_expr})"),
            QuantEncoding::Int4G64 => format!("float(({raw_expr}) & 0xfu)"),
            _ => format!("float({raw_expr})"),
        }
    }

    /// Emits a Metal MSL 3.1 scalar encode/quantize expression turning a `float` into this storage type.
    #[must_use]
    pub fn metal_encode_scalar(self, val_expr: &str) -> String {
        match self.encoding {
            QuantEncoding::Bf16 => format!("bfloat({val_expr})"),
            QuantEncoding::F16 => format!("half({val_expr})"),
            QuantEncoding::F32 => val_expr.to_owned(),
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                format!("f32_to_fp8_e4m3_bits({val_expr})")
            }
            QuantEncoding::Int8 => {
                format!("char(rint(clamp({val_expr}, -127.0f, 127.0f)))")
            }
            QuantEncoding::Nvfp4 => format!("f32_to_e2m1_nibble({val_expr})"),
            _ => format!("{}({val_expr})", self.metal_storage_type()),
        }
    }

    /// Emits Metal MSL pointer declarations for vectorized activation loads from `act_name`.
    #[must_use]
    pub fn metal_act_ptr_decls(act_enc: QuantEncoding, act_name: &str, pfx: &str) -> String {
        match act_enc {
            QuantEncoding::Bf16 => format!(
                "    device const uint4* {pfx}_u4 = (device const uint4*){act_name};\n\
                 \x20   device const uint2* {pfx}_u2 = (device const uint2*){act_name};\n\
                 \x20   (void){pfx}_u4; (void){pfx}_u2;"
            ),
            QuantEncoding::F16 => {
                format!("    device const half4* {pfx}_h4 = (device const half4*){act_name};")
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 => {
                format!("    device const uint* {pfx}_u1 = (device const uint*){act_name};")
            }
            _ => format!("    device const float4* {pfx}_f4 = (device const float4*){act_name};"),
        }
    }

    /// Emits Metal MSL code loading `count_f4` `float4` vectors from activation pointers `{pfx}_*`
    /// at vector block `idx_expr` (in units of `count_f4 * 4` logical elements).
    #[must_use]
    pub fn metal_emit_load_act_f4(
        act_enc: QuantEncoding,
        pfx: &str,
        var_prefix: &str,
        idx_expr: &str,
        count_f4: usize,
        indent: &str,
    ) -> String {
        let mut s = String::new();
        match act_enc {
            QuantEncoding::Bf16 => {
                let mut i = 0usize;
                while i + 1 < count_f4 {
                    let u4_off = i / 2;
                    let _ = writeln!(
                        s,
                        "{indent}uint4 _{var_prefix}_u{u4_off} = {pfx}_u4[({idx_expr}) * {}u + {u4_off}u];\n\
                         {indent}float4 {var_prefix}{i} = bf16x4_to_f4(uint2(_{var_prefix}_u{u4_off}.x, _{var_prefix}_u{u4_off}.y));\n\
                         {indent}float4 {var_prefix}{} = bf16x4_to_f4(uint2(_{var_prefix}_u{u4_off}.z, _{var_prefix}_u{u4_off}.w));",
                        count_f4 / 2,
                        i + 1
                    );
                    i += 2;
                }
                if i < count_f4 {
                    let _ = writeln!(
                        s,
                        "{indent}float4 {var_prefix}{i} = bf16x4_to_f4({pfx}_u2[({idx_expr}) * {count_f4}u + {i}u]);"
                    );
                }
            }
            QuantEncoding::F16 => {
                for i in 0..count_f4 {
                    let _ = writeln!(
                        s,
                        "{indent}float4 {var_prefix}{i} = float4({pfx}_h4[({idx_expr}) * {count_f4}u + {i}u]);"
                    );
                }
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                for i in 0..count_f4 {
                    let _ = writeln!(
                        s,
                        "{indent}uint _{var_prefix}_p{i} = {pfx}_u1[({idx_expr}) * {count_f4}u + {i}u];\n\
                         {indent}float4 {var_prefix}{i} = decode_e4m3x4_f4(_{var_prefix}_p{i});"
                    );
                }
            }
            QuantEncoding::Int8 => {
                for i in 0..count_f4 {
                    let _ = writeln!(
                        s,
                        "{indent}uint _{var_prefix}_p{i} = {pfx}_u1[({idx_expr}) * {count_f4}u + {i}u];\n\
                         {indent}float4 {var_prefix}{i} = decode_i8x4_f4(_{var_prefix}_p{i});"
                    );
                }
            }
            _ => {
                for i in 0..count_f4 {
                    let _ = writeln!(
                        s,
                        "{indent}float4 {var_prefix}{i} = {pfx}_f4[({idx_expr}) * {count_f4}u + {i}u];"
                    );
                }
            }
        }
        s
    }

    /// Emits Metal MSL accumulation for one 128-bit `uint4` weight word (`wv_var`) against
    /// preloaded `float4` activation registers `{x_pfx}0..`.
    #[must_use]
    pub fn metal_emit_dot_u4_preloaded(
        self,
        wv_var: &str,
        scale_expr: Option<&str>,
        x_pfx: &str,
        acc_var: &str,
        indent: &str,
    ) -> String {
        match self.encoding {
            QuantEncoding::Fp8E4m3 => format!(
                "{indent}{acc_var} += (fp8_u32_dot({wv_var}.x, {x_pfx}0) + fp8_u32_dot({wv_var}.y, {x_pfx}1)) +\n\
                 {indent}            (fp8_u32_dot({wv_var}.z, {x_pfx}2) + fp8_u32_dot({wv_var}.w, {x_pfx}3));\n"
            ),
            QuantEncoding::Mxfp8 => {
                let sc = scale_expr.unwrap_or("1.0f");
                format!(
                    "{indent}{acc_var} = fma((fp8_u32_dot({wv_var}.x, {x_pfx}0) + fp8_u32_dot({wv_var}.y, {x_pfx}1)) +\n\
                     {indent}                (fp8_u32_dot({wv_var}.z, {x_pfx}2) + fp8_u32_dot({wv_var}.w, {x_pfx}3)), {sc}, {acc_var});\n"
                )
            }
            QuantEncoding::Int8 => format!(
                "{indent}{acc_var} += (i8_u32_dot({wv_var}.x, {x_pfx}0) + i8_u32_dot({wv_var}.y, {x_pfx}1)) +\n\
                 {indent}            (i8_u32_dot({wv_var}.z, {x_pfx}2) + i8_u32_dot({wv_var}.w, {x_pfx}3));\n"
            ),
            QuantEncoding::Bf16 => format!(
                "{indent}{acc_var} += dot(bf16x4_to_f4({wv_var}.xy), {x_pfx}0) + dot(bf16x4_to_f4({wv_var}.zw), {x_pfx}1);\n"
            ),
            QuantEncoding::F16 => format!(
                "{indent}{acc_var} += dot(float4(as_type<half4>({wv_var}.xy)), {x_pfx}0) + dot(float4(as_type<half4>({wv_var}.zw)), {x_pfx}1);\n"
            ),
            QuantEncoding::F32 => {
                format!("{indent}{acc_var} += dot(as_type<float4>({wv_var}), {x_pfx}0);\n")
            }
            // NVFP4 and Int4G64 use half-register low/high 16-elem splits directly in callers.
            _ => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_covers_all_eight_stage2_formats() {
        let all = [
            QuantEncoding::Nvfp4,
            QuantEncoding::Fp8E4m3,
            QuantEncoding::Mxfp8,
            QuantEncoding::Int8,
            QuantEncoding::Int4G64,
            QuantEncoding::Bf16,
            QuantEncoding::F16,
            QuantEncoding::F32,
        ];
        for enc in all {
            let codec = FormatCodec::for_encoding(enc)
                .unwrap_or_else(|| panic!("missing FormatCodec for {enc:?}"));
            assert_eq!(codec.encoding, enc);
            assert_eq!(codec.payload_bits, enc.payload_bits());
            assert_eq!(codec.elems_per_u4, 128 / codec.payload_bits);
            assert_eq!(codec.elems_per_u2, 64 / codec.payload_bits);
            assert_ne!(codec.cuda_decode_scalar("v"), "");
            assert_ne!(codec.cuda_encode_scalar("v"), "");
            assert_ne!(codec.metal_decode_scalar("v"), "");
            assert_ne!(codec.metal_encode_scalar("v"), "");
        }
    }

    #[test]
    fn codec_companion_abi_params_match_siphon_conventions() {
        let nvfp4 = FormatCodec::for_encoding(QuantEncoding::Nvfp4).expect("nvfp4");
        let short = nvfp4.abi_params(
            "gate",
            ArgRole::ReadOnlyWeight,
            true,
            CompanionNaming::ShortSuffix,
        );
        let short_names: Vec<&str> = short.iter().map(TileParam::name).collect();
        assert_eq!(short_names, vec!["gate_w", "gate_s", "gate_s2"]);

        let long = nvfp4.abi_params(
            "w",
            ArgRole::ReadOnlyWeight,
            true,
            CompanionNaming::LongSuffix,
        );
        let long_names: Vec<&str> = long.iter().map(TileParam::name).collect();
        assert_eq!(long_names, vec!["w", "w_scales", "w_outer"]);

        let fp8 = FormatCodec::for_encoding(QuantEncoding::Fp8E4m3).expect("fp8");
        let fp8_long = fp8.abi_params(
            "w",
            ArgRole::ReadOnlyWeight,
            true,
            CompanionNaming::LongSuffix,
        );
        assert_eq!(fp8_long.len(), 1);
        assert_eq!(fp8_long[0].name(), "w");

        let mxfp8 = FormatCodec::for_encoding(QuantEncoding::Mxfp8).expect("mxfp8");
        let mxfp8_long = mxfp8.abi_params(
            "w",
            ArgRole::ReadOnlyWeight,
            true,
            CompanionNaming::LongSuffix,
        );
        let mxfp8_names: Vec<&str> = mxfp8_long.iter().map(TileParam::name).collect();
        assert_eq!(mxfp8_names, vec!["w", "w_scales"]);
    }

    #[test]
    fn cuda_tiers_and_load_policies_specialize_cleanly() {
        assert_eq!(
            CudaCodecTier::from_arch(TargetArch::CudaSm120a),
            CudaCodecTier::BlackwellSm120
        );
        assert_eq!(
            CudaCodecTier::from_arch(TargetArch::CudaSm89),
            CudaCodecTier::AdaHopperSm89
        );
        assert_eq!(
            CudaCodecTier::from_arch(TargetArch::CudaSm80),
            CudaCodecTier::AmpereFallback
        );
        assert!(
            FormatCodec::cuda_load_u4("p", LoadPolicy::EvictFirstL2, "pol", true)
                .contains("load_weight_evict_256b")
        );
        assert!(
            FormatCodec::cuda_load_u2("p", LoadPolicy::EvictFirstL2, "pol")
                .contains("load_weight_u2_evict")
        );
    }
}
