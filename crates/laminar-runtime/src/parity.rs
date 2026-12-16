//! Automatic numerical parity and coupled block-quant edge-case verification for GPU kernels.
//!
//! Built directly on [`laminar_core::format`] (`NumberFormat`, `TensorFormat`, `ScaleTransform`,
//! `CustomNumberFormat`, `CustomBlockQuant`), supporting:
//! - Standard IEEE/ML floats, arbitrary `(exp_bits, mant_bits)` floats, arbitrary `1..=64`-bit
//!   signed/unsigned integers, `UE8M0` scales, LUT codes, and trait-backed custom formats.
//! - **Role-coupled block-quant synthesis ([`QuantRole`])**: avoids naive `max × max × max = Inf`
//!   saturation by coordinating `Payload`, `BlockScale { group_size }`, `BlockBias { group_size }`,
//!   and `OuterScale` tensors across:
//!   - [`TestInputSuite::NormalRandom`]: well-conditioned finite inputs.
//!   - [`TestInputSuite::EdgeCases`]: format boundary values + unique per-group scale/bias
//!     signatures + `(scale=0, bias!=0)` affine traps + `UE8M0 0x00` subnormal scales.
//!   - [`TestInputSuite::ScaleRescaleStress`]: large `payload × block_scale` paired with tiny
//!     `outer_scale` (catches premature FP16 intermediate overflow) + sparse group-impulse checks.
//!   - [`TestInputSuite::NonFinite`]: optional strict `±Inf` / `qNaN` propagation parity.

pub use laminar_core::format::{
    BlockSample, CustomBlockQuant, CustomNumberFormat, Hint4XlBlockQuant, NumberFormat,
    ScaleTransform, TensorFormat,
};
use serde::{Deserialize, Serialize};

/// Semantic quantization role of a tensor buffer, driving coupled edge-case synthesis so
/// `payload × block_scale × outer_scale + block_bias` exercises boundaries without saturating
/// to `Inf` or flushing to `0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum QuantRole {
    /// Quantized or dense weight payload tensor.
    Payload,
    /// Per-block scale metadata (`group_size` logical elements per scale entry).
    BlockScale {
        /// Logical elements sharing each scale entry.
        group_size: u32,
    },
    /// Per-block affine bias or zero-point metadata (`group_size` logical elements per entry).
    BlockBias {
        /// Logical elements sharing each bias/zero-point entry.
        group_size: u32,
    },
    /// Per-tensor or per-row outer rescaling factor (e.g. `NVFP4` F32 `w_outer` / `s2`).
    OuterScale,
    /// Dynamic input or output activation tensor.
    Activation,
    /// Bounded integer routing/slot/permutation index tensor (`0..max_exclusive`).
    Index {
        /// Exclusive upper bound keeping generated indices strictly in-bounds.
        max_exclusive: u64,
    },
}

impl QuantRole {
    /// Infers a parameter's [`QuantRole`] from its CUDA C++ parameter name, `const` qualifier,
    /// parent [`TensorFormat`], and index bound.
    #[must_use]
    pub fn infer(
        param_name: &str,
        is_output: bool,
        primary_tensor_fmt: &TensorFormat,
        index_bound: u64,
    ) -> Self {
        if is_output {
            return Self::Activation;
        }
        let l = param_name.to_ascii_lowercase();
        if l.contains("idx")
            || l.contains("ids")
            || l.contains("perm")
            || l.contains("slot")
            || l.contains("pos")
            || l.contains("offset")
            || l.contains("count")
            || l.contains("row_start")
        {
            return Self::Index {
                max_exclusive: index_bound.max(1),
            };
        }
        if l.contains("outer")
            || l == "s2"
            || l.starts_with("s2_")
            || l.ends_with("_s2")
            || l == "global_scale"
            || l == "g13"
            || l == "g2"
        {
            return Self::OuterScale;
        }
        let group_size = primary_tensor_fmt.group_size();
        if l.contains("scale") || l == "s" || l.ends_with("_s") || l == "s0" || l == "s1" {
            return Self::BlockScale { group_size };
        }
        if l.contains("bias") || l.contains("zero") || l == "zp" {
            return Self::BlockBias { group_size };
        }
        if l == "w"
            || l == "b"
            || l.contains("weight")
            || l.starts_with("w_")
            || l.ends_with("_w")
            || matches!(l.as_str(), "w0" | "w1" | "w2" | "w3" | "w13")
        {
            return Self::Payload;
        }
        Self::Activation
    }
}

/// Deterministic input pattern suite used to verify competing kernel tactics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TestInputSuite {
    /// Well-conditioned deterministic pseudorandom values in a numerically safe range.
    NormalRandom,
    /// Co-constrained format boundaries (`±0`, subnormals, `INT_MIN`/`INT_MAX`, `-1`,
    /// unique per-group scale/bias signatures, `(scale=0, bias!=0)`, `UE8M0 0x00`).
    EdgeCases,
    /// Large `payload × block_scale` rescued by small `outer_scale` (catches premature FP16
    /// accumulation overflow) plus sparse single-group scale impulse checks.
    ScaleRescaleStress,
    /// Explicit non-finite propagation check (`±Inf`, `qNaN`) verifying bit-consistent handling.
    NonFinite,
}

/// Element-wise numerical tolerance thresholds for comparing a candidate output against an oracle.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityTolerance {
    /// Maximum allowed absolute error `|cand - ref|`.
    pub atol: f64,
    /// Maximum allowed relative error `|cand - ref| / max(|ref|, 1e-12)`.
    pub rtol: f64,
    /// Minimum allowed cosine similarity across finite elements (`None` skips cosine check).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_cosine: Option<f64>,
    /// Require identical `NaN` and `±Inf` masks between reference and candidate.
    pub strict_non_finite: bool,
}

impl ParityTolerance {
    /// Chooses principled default parity tolerances directly from the output [`NumberFormat`].
    ///
    /// Integer, LUT, and exponent-only outputs default to **exact bit-for-bit equality**.
    /// Floating-point formats scale automatically with mantissa precision (`16 × 2^-mant_bits`).
    #[must_use]
    pub fn for_format(fmt: &NumberFormat) -> Self {
        match fmt {
            NumberFormat::Int { .. }
            | NumberFormat::LutCode { .. }
            | NumberFormat::UnsignedExp { .. } => Self {
                atol: 0.0,
                rtol: 0.0,
                min_cosine: None,
                strict_non_finite: true,
            },
            NumberFormat::Float { mant_bits, .. } => {
                let eps = 2.0_f64.powi(-i32::from(*mant_bits));
                let tol = (eps * 16.0).clamp(1e-4, 0.25);
                Self {
                    atol: tol,
                    rtol: tol,
                    min_cosine: Some(if *mant_bits >= 10 { 0.9999 } else { 0.999 }),
                    strict_non_finite: true,
                }
            }
            NumberFormat::Custom(c) => {
                if c.is_floating() {
                    Self {
                        atol: 5e-2,
                        rtol: 5e-2,
                        min_cosine: Some(0.999),
                        strict_non_finite: true,
                    }
                } else {
                    Self {
                        atol: 0.0,
                        rtol: 0.0,
                        min_cosine: None,
                        strict_non_finite: true,
                    }
                }
            }
        }
    }
}

/// Quantitative result of comparing one candidate output buffer against a reference oracle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BufferParityMetrics {
    /// Parameter name of the verified output buffer.
    pub param_name: String,
    /// Test input suite that produced this buffer.
    pub suite: TestInputSuite,
    /// Decoded element format.
    pub format: NumberFormat,
    /// Total elements checked.
    pub num_elements: usize,
    /// Maximum absolute error `max |cand - ref|` across finite pairs.
    pub max_abs_err: f64,
    /// Maximum relative error `max |cand - ref| / max(|ref|, 1e-12)` across finite pairs.
    pub max_rel_err: f64,
    /// Cosine similarity across all finite pairs (`1.0` for identical zero vectors).
    pub cosine_similarity: f64,
    /// Count of indices where `NaN` presence disagreed between reference and candidate.
    pub nan_mismatches: usize,
    /// Count of indices where `±Inf` presence or sign disagreed.
    pub inf_mismatches: usize,
    /// Count of elements exceeding `atol + rtol * |ref|`.
    pub mismatch_count: usize,
    /// Optional diagnostic string describing the first failing element.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_mismatch: Option<String>,
    /// `true` iff every tolerance and non-finite invariant passed.
    pub passed: bool,
}

/// Complete numerical parity report across all output buffers and input suites for one candidate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityReport {
    /// Per-(output-buffer, suite) verification results.
    pub checks: Vec<BufferParityMetrics>,
    /// `true` iff every check passed.
    pub passed: bool,
}

impl ParityReport {
    /// Returns a concise single-line rejection summary if parity failed, or `None` if all passed.
    #[must_use]
    pub fn failure_summary(&self) -> Option<String> {
        if self.passed {
            return None;
        }
        let fails: Vec<String> = self
            .checks
            .iter()
            .filter(|c| !c.passed)
            .take(2)
            .map(|c| {
                let detail = c.first_mismatch.as_deref().unwrap_or("tolerance exceeded");
                format!(
                    "{}[{:?}:{}] max_abs={:.3e} cos={:.6} ({detail})",
                    c.param_name, c.suite, c.format, c.max_abs_err, c.cosine_similarity
                )
            })
            .collect();
        Some(format!("parity mismatch: {}", fails.join("; ")))
    }
}

/// Synthesizes a deterministic host byte buffer of length `byte_len` packed with elements of
/// `fmt`, coordinated by `role` and `suite` so block-quantized tensors (`NVFP4`, `MXFP8`,
/// `Q4G64`, `HINT4XL`, or arbitrary `CustomBlockQuant`) test realistic scale/bias/outer-scale
/// boundaries without trivial `Inf` saturation.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Coordinates Payload, BlockScale, BlockBias, OuterScale, Activation, and Index suites cleanly."
)]
pub fn synthesize_buffer_for_role(
    fmt: &NumberFormat,
    role: QuantRole,
    custom_block: Option<&dyn CustomBlockQuant>,
    byte_len: usize,
    suite: TestInputSuite,
    seed: u64,
) -> Vec<u8> {
    let mut bytes = vec![0u8; byte_len];
    if byte_len == 0 {
        return bytes;
    }

    // If a CustomBlockQuant owns this Payload / BlockScale / BlockBias buffer, delegate
    // coupled block generation directly to the trait implementation during EdgeCases.
    if let Some(cbq) = custom_block
        && suite == TestInputSuite::EdgeCases
        && matches!(
            role,
            QuantRole::Payload | QuantRole::BlockScale { .. } | QuantRole::BlockBias { .. }
        )
    {
        let mut offset = 0usize;
        let mut g = 0usize;
        while offset < byte_len {
            let sample = cbq.synthesize_block_edge_cases(g);
            let chunk: &[u8] = match role {
                QuantRole::Payload => sample.payload_bytes.as_slice(),
                QuantRole::BlockScale { .. } => sample.scale_bytes.as_slice(),
                QuantRole::BlockBias { .. } => sample.bias_bytes.as_slice(),
                _ => &[],
            };
            if chunk.is_empty() {
                break;
            }
            let take = chunk.len().min(byte_len - offset);
            bytes[offset..offset + take].copy_from_slice(&chunk[..take]);
            offset += take;
            g += 1;
        }
        if offset > 0 {
            return bytes;
        }
    }

    let elem_bits = usize::from(fmt.total_bits().clamp(1, 64));
    let total_elems = (byte_len * 8) / elem_bits;
    let mut rng = SplitMix64::new(seed);
    let edge_patterns = fmt.edge_case_bits(suite == TestInputSuite::NonFinite);
    let mut bit_cursor = 0usize;

    for idx in 0..total_elems {
        let raw_bits: u64 = match role {
            QuantRole::Index { max_exclusive } => {
                if max_exclusive == 0 {
                    0
                } else {
                    match suite {
                        TestInputSuite::NormalRandom => rng.next_u64() % max_exclusive,
                        TestInputSuite::EdgeCases
                        | TestInputSuite::ScaleRescaleStress
                        | TestInputSuite::NonFinite => match idx % 4 {
                            0 => 0,
                            1 => max_exclusive - 1,
                            2 => (idx as u64) % max_exclusive,
                            _ => rng.next_u64() % max_exclusive,
                        },
                    }
                }
            }
            QuantRole::OuterScale => match suite {
                TestInputSuite::NormalRandom => fmt.encode_from_f64(1.0),
                TestInputSuite::EdgeCases => {
                    // Safe non-trivial outer scales (never F32::MAX which saturates everything to Inf).
                    const SAFE_OUTERS: [f64; 6] = [1.0, 0.25, -0.5, 0.0625, 2.0, 0.0];
                    fmt.encode_from_f64(SAFE_OUTERS[idx % SAFE_OUTERS.len()])
                }
                TestInputSuite::ScaleRescaleStress => {
                    // Tiny outer scale rescues large `payload * block_scale` — catches premature FP16 overflow!
                    const RESCALE_OUTERS: [f64; 4] =
                        [1.0 / 256.0, -1.0 / 128.0, 1.0 / 64.0, 1.0 / 512.0];
                    fmt.encode_from_f64(RESCALE_OUTERS[idx % RESCALE_OUTERS.len()])
                }
                TestInputSuite::NonFinite => edge_patterns[idx % edge_patterns.len()],
            },
            QuantRole::BlockScale { .. } => match suite {
                TestInputSuite::NormalRandom => {
                    // Positive finite scales in [0.25, 2.0].
                    let v = 0.25 + 1.75 * rng.next_f64_unit();
                    fmt.encode_from_f64(v)
                }
                TestInputSuite::EdgeCases => {
                    // Unique per-group scale signature + corner traps (0.0, negative scale, UE8M0 0x00, subnormal)
                    // while staying <= 8.0 so `payload * scale * outer` never saturates to Inf.
                    match idx % 16 {
                        0 => fmt.encode_from_f64(0.0), // zero-scale trap (pairs with non-zero bias!)
                        1 => fmt.encode_from_f64(0.125), // small positive
                        2 => fmt.encode_from_f64(-0.5), // signed FP8 scale trap (positive for UE8M0)
                        3 => 0,                         // raw 0x00 (UE8M0 2^-127 / FP8 +0.0)
                        k => fmt.encode_from_f64(0.25 * (1.0 + (k as f64) * 0.375)),
                    }
                }
                TestInputSuite::ScaleRescaleStress => {
                    // Sparse single-group large scale impulses (catches off-by-one group_size / swizzle bugs
                    // AND stresses large `payload * block_scale` before outer_scale rescales down).
                    if idx % 16 == (idx / 16) % 16 {
                        fmt.encode_from_f64(64.0)
                    } else if idx % 8 == 0 {
                        fmt.encode_from_f64(16.0)
                    } else {
                        fmt.encode_from_f64(0.0)
                    }
                }
                TestInputSuite::NonFinite => edge_patterns[idx % edge_patterns.len()],
            },
            QuantRole::BlockBias { .. } => match suite {
                TestInputSuite::NormalRandom => {
                    let v = (rng.next_f64_unit() - 0.5) * 0.25;
                    fmt.encode_from_f64(v)
                }
                TestInputSuite::EdgeCases => {
                    // Non-zero bias specifically at idx%16==0 where BlockScale==0.0 (catches zero-scale skip bugs!),
                    // plus unique per-group values to catch wrong-group bias indexing.
                    match idx % 16 {
                        0 => fmt.encode_from_f64(0.75),
                        1 => fmt.encode_from_f64(-0.75),
                        2 => fmt.encode_from_f64(0.0),
                        k => fmt.encode_from_f64(((k as f64) - 8.0) * 0.125),
                    }
                }
                TestInputSuite::ScaleRescaleStress => {
                    fmt.encode_from_f64(if idx % 16 == 0 { 4.0 } else { 0.0 })
                }
                TestInputSuite::NonFinite => edge_patterns[idx % edge_patterns.len()],
            },
            QuantRole::Payload | QuantRole::Activation => match suite {
                TestInputSuite::NormalRandom => generate_normal_element(fmt, &mut rng),
                TestInputSuite::EdgeCases => {
                    // Co-constrained boundaries: use all safe finite edge patterns (skipping F32::MAX ~3.4e38
                    // so multi-term reductions stay finite and informative instead of saturating to Inf).
                    if idx < edge_patterns.len() * 2 || idx % 8 == 0 {
                        let raw = edge_patterns[idx % edge_patterns.len()];
                        let v = fmt.decode_to_f64(raw);
                        if v.is_finite() && v.abs() <= 512.0 {
                            raw
                        } else {
                            let sign = if v.is_sign_negative() { -1.0 } else { 1.0 };
                            fmt.encode_from_f64(sign * 4.0)
                        }
                    } else {
                        generate_normal_element(fmt, &mut rng)
                    }
                }
                TestInputSuite::ScaleRescaleStress => {
                    // Large finite payload values (+/-4.0..6.0) alternating sign to stress pre-rescale accumulation.
                    let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
                    fmt.encode_from_f64(sign * 4.0)
                }
                TestInputSuite::NonFinite => edge_patterns[idx % edge_patterns.len()],
            },
        };

        write_bits_le(&mut bytes, bit_cursor, elem_bits, raw_bits);
        bit_cursor += elem_bits;
    }
    bytes
}

/// Convenience wrapper for synthesizing an uncoupled buffer of `fmt` elements.
#[must_use]
pub fn synthesize_buffer(
    fmt: &NumberFormat,
    byte_len: usize,
    suite: TestInputSuite,
    seed: u64,
    bounded_index_max: Option<u64>,
) -> Vec<u8> {
    let role = bounded_index_max.map_or(QuantRole::Payload, |max_exclusive| QuantRole::Index {
        max_exclusive,
    });
    synthesize_buffer_for_role(fmt, role, None, byte_len, suite, seed)
}

fn generate_normal_element(fmt: &NumberFormat, rng: &mut SplitMix64) -> u64 {
    match fmt {
        NumberFormat::Float { .. } | NumberFormat::Custom(_) => {
            let u = rng.next_f64_unit() - 0.5;
            fmt.encode_from_f64(u)
        }
        NumberFormat::Int { bits, signed } => {
            let b = (*bits).clamp(1, 64);
            if *signed {
                let half = if b >= 8 {
                    16i64
                } else {
                    (1i64 << u32::from(b - 1)) - 1
                };
                let span = (2 * half + 1).max(1).cast_unsigned();
                let v = (rng.next_u64() % span).cast_signed() - half;
                fmt.encode_from_f64(v as f64)
            } else {
                let max_v = if b >= 8 {
                    32u64
                } else {
                    (1u64 << u32::from(b)) - 1
                };
                let v = rng.next_u64() % (max_v + 1);
                fmt.encode_from_f64(v as f64)
            }
        }
        NumberFormat::UnsignedExp { bias, .. } => {
            let delta = (rng.next_u64() % 4) as i32 - 2;
            u64::from((*bias + delta).max(0).cast_unsigned())
        }
        NumberFormat::LutCode { index_bits } => {
            let mask = (1u64 << u32::from((*index_bits).clamp(1, 12))) - 1;
            rng.next_u64() & mask
        }
    }
}

/// Compares `cand_bytes` against `ref_bytes` decoded element-by-element as `fmt` under `tol`.
#[must_use]
pub fn compare_buffers(
    param_name: impl Into<String>,
    suite: TestInputSuite,
    fmt: &NumberFormat,
    ref_bytes: &[u8],
    cand_bytes: &[u8],
    tol: ParityTolerance,
) -> BufferParityMetrics {
    let param_name = param_name.into();
    let elem_bits = usize::from(fmt.total_bits().clamp(1, 64));
    let common_bytes = ref_bytes.len().min(cand_bytes.len());
    let num_elements = (common_bytes * 8) / elem_bits;

    let mut max_abs_err = 0.0_f64;
    let mut max_rel_err = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_r = 0.0_f64;
    let mut norm_c = 0.0_f64;
    let mut nan_mismatches = 0usize;
    let mut inf_mismatches = 0usize;
    let mut mismatch_count = 0usize;
    let mut first_mismatch: Option<String> = None;

    for idx in 0..num_elements {
        let bit_off = idx * elem_bits;
        let r_raw = read_bits_le(ref_bytes, bit_off, elem_bits);
        let c_raw = read_bits_le(cand_bytes, bit_off, elem_bits);
        let r = fmt.decode_to_f64(r_raw);
        let c = fmt.decode_to_f64(c_raw);

        if r.is_nan() || c.is_nan() {
            if r.is_nan() != c.is_nan() {
                nan_mismatches += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some(format!("idx={idx} ref={r} cand={c} (NaN mismatch)"));
                }
            }
            continue;
        }
        if r.is_infinite() || c.is_infinite() {
            if r.is_infinite() != c.is_infinite() || r.is_sign_positive() != c.is_sign_positive() {
                inf_mismatches += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some(format!("idx={idx} ref={r} cand={c} (Inf mismatch)"));
                }
            }
            continue;
        }

        let abs_err = (c - r).abs();
        let rel_err = abs_err / r.abs().max(1e-12);
        if abs_err > max_abs_err {
            max_abs_err = abs_err;
        }
        if rel_err > max_rel_err {
            max_rel_err = rel_err;
        }
        dot += r * c;
        norm_r += r * r;
        norm_c += c * c;

        let allowed = tol.atol + tol.rtol * r.abs();
        if abs_err > allowed {
            mismatch_count += 1;
            if first_mismatch.is_none() {
                first_mismatch = Some(format!(
                    "idx={idx} ref={r:.6} cand={c:.6} abs_err={abs_err:.3e} > {allowed:.3e}"
                ));
            }
        }
    }

    let cosine_similarity = if norm_r == 0.0 && norm_c == 0.0 {
        1.0
    } else if norm_r == 0.0 || norm_c == 0.0 {
        0.0
    } else {
        (dot / (norm_r.sqrt() * norm_c.sqrt())).clamp(-1.0, 1.0)
    };

    let non_finite_ok = !tol.strict_non_finite || (nan_mismatches == 0 && inf_mismatches == 0);
    let cosine_ok = tol
        .min_cosine
        .is_none_or(|min_c| cosine_similarity >= min_c);
    let passed = non_finite_ok && mismatch_count == 0 && cosine_ok;

    BufferParityMetrics {
        param_name,
        suite,
        format: fmt.clone(),
        num_elements,
        max_abs_err,
        max_rel_err,
        cosine_similarity,
        nan_mismatches,
        inf_mismatches,
        mismatch_count,
        first_mismatch,
        passed,
    }
}

fn write_bits_le(buf: &mut [u8], bit_offset: usize, bits: usize, val: u64) {
    if bits == 8 && bit_offset.is_multiple_of(8) {
        buf[bit_offset / 8] = val as u8;
        return;
    }
    if bits == 16 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        buf[i..i + 2].copy_from_slice(&(val as u16).to_le_bytes());
        return;
    }
    if bits == 32 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        buf[i..i + 4].copy_from_slice(&(val as u32).to_le_bytes());
        return;
    }
    if bits == 64 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        buf[i..i + 8].copy_from_slice(&val.to_le_bytes());
        return;
    }
    for b in 0..bits {
        let bit = (val >> b) & 1;
        let abs_bit = bit_offset + b;
        let byte_idx = abs_bit / 8;
        let bit_in_byte = abs_bit % 8;
        if bit != 0 {
            buf[byte_idx] |= 1u8 << bit_in_byte;
        } else {
            buf[byte_idx] &= !(1u8 << bit_in_byte);
        }
    }
}

fn read_bits_le(buf: &[u8], bit_offset: usize, bits: usize) -> u64 {
    if bits == 8 && bit_offset.is_multiple_of(8) {
        return u64::from(buf[bit_offset / 8]);
    }
    if bits == 16 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        return u64::from(u16::from_le_bytes([buf[i], buf[i + 1]]));
    }
    if bits == 32 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        return u64::from(u32::from_le_bytes([
            buf[i],
            buf[i + 1],
            buf[i + 2],
            buf[i + 3],
        ]));
    }
    if bits == 64 && bit_offset.is_multiple_of(8) {
        let i = bit_offset / 8;
        return u64::from_le_bytes([
            buf[i],
            buf[i + 1],
            buf[i + 2],
            buf[i + 3],
            buf[i + 4],
            buf[i + 5],
            buf[i + 6],
            buf[i + 7],
        ]);
    }
    let mut acc = 0u64;
    for b in 0..bits {
        let abs_bit = bit_offset + b;
        let byte_idx = abs_bit / 8;
        let bit_in_byte = abs_bit % 8;
        let bit = u64::from((buf[byte_idx] >> bit_in_byte) & 1);
        acc |= bit << b;
    }
    acc
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parametric_number_format_edge_cases_cover_floats_arbitrary_ints_and_sub_byte() {
        let fp8_edges = NumberFormat::FP8_E4M3.edge_case_bits(true);
        let fp8_vals: Vec<f64> = fp8_edges
            .iter()
            .map(|&b| NumberFormat::FP8_E4M3.decode_to_f64(b))
            .collect();
        assert!(fp8_vals.iter().any(|&v| (v - 448.0).abs() < 1e-9));
        assert!(fp8_vals.iter().any(|&v| (v + 448.0).abs() < 1e-9));
        assert!(fp8_vals.iter().any(|v| v.is_nan()));
        assert!(!fp8_vals.iter().any(|v| v.is_infinite()));

        let fp4_edges = NumberFormat::FP4_E2M1.edge_case_bits(true);
        let fp4_vals: Vec<f64> = fp4_edges
            .iter()
            .map(|&b| NumberFormat::FP4_E2M1.decode_to_f64(b))
            .collect();
        assert!(fp4_vals.iter().any(|&v| (v - 6.0).abs() < 1e-9));
        assert!(fp4_vals.iter().any(|&v| (v + 6.0).abs() < 1e-9));
        assert!(!fp4_vals.iter().any(|v| v.is_nan() || v.is_infinite()));

        let i5 = NumberFormat::Int {
            bits: 5,
            signed: true,
        };
        let i5_vals: Vec<f64> = i5
            .edge_case_bits(false)
            .iter()
            .map(|&b| i5.decode_to_f64(b))
            .collect();
        assert!(i5_vals.contains(&-16.0));
        assert!(i5_vals.contains(&15.0));

        let fp6 = NumberFormat::Float {
            exp_bits: 3,
            mant_bits: 2,
            has_inf: false,
            has_nan: false,
            bias: None,
        };
        let packed = synthesize_buffer(&fp6, 24, TestInputSuite::EdgeCases, 42, None);
        let rep = compare_buffers(
            "out",
            TestInputSuite::EdgeCases,
            &fp6,
            &packed,
            &packed,
            ParityTolerance::for_format(&fp6),
        );
        assert!(rep.passed);
        assert_eq!(rep.num_elements, 32);
    }

    #[test]
    fn coupled_nvfp4_and_hint4xl_block_quant_edge_cases_stay_finite_and_distinct() {
        let nv4 = TensorFormat::nvfp4();
        assert_eq!(
            QuantRole::infer("w_outer", false, &nv4, 8),
            QuantRole::OuterScale
        );
        assert_eq!(
            QuantRole::infer("w_scales", false, &nv4, 8),
            QuantRole::BlockScale { group_size: 16 }
        );

        let outer = synthesize_buffer_for_role(
            &NumberFormat::F32,
            QuantRole::OuterScale,
            None,
            24,
            TestInputSuite::EdgeCases,
            1,
        );
        for &chunk in outer.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            assert!(
                v.is_finite() && v.abs() <= 4.0,
                "outer scale must stay finite, got {v}"
            );
        }

        // ScaleRescaleStress must pair large block scales with tiny outer scales.
        let stress_outer = synthesize_buffer_for_role(
            &NumberFormat::F32,
            QuantRole::OuterScale,
            None,
            16,
            TestInputSuite::ScaleRescaleStress,
            2,
        );
        let s0 = f32::from_le_bytes([
            stress_outer[0],
            stress_outer[1],
            stress_outer[2],
            stress_outer[3],
        ]);
        assert!(s0.abs() < 0.05, "expected tiny rescale outer, got {s0}");

        // CustomBlockQuant (HINT4XL) synthesizes packed LUT4 blocks cleanly.
        let h4 = Hint4XlBlockQuant;
        let buf = synthesize_buffer_for_role(
            &h4.payload_format(),
            QuantRole::Payload,
            Some(&h4),
            32,
            TestInputSuite::EdgeCases,
            3,
        );
        assert_ne!(buf, vec![0u8; 32]);
    }

    #[test]
    fn parity_checker_enforces_exact_ints_and_catches_nan_and_float_drift() {
        let a = synthesize_buffer(&NumberFormat::I8, 64, TestInputSuite::EdgeCases, 7, None);
        let mut b = a.clone();
        b[13] = b[13].wrapping_add(1);
        let int_rep = compare_buffers(
            "out_i8",
            TestInputSuite::EdgeCases,
            &NumberFormat::I8,
            &a,
            &b,
            ParityTolerance::for_format(&NumberFormat::I8),
        );
        assert!(!int_rep.passed);
        assert_eq!(int_rep.mismatch_count, 1);

        let ref_bf16 = synthesize_buffer(
            &NumberFormat::BF16,
            64,
            TestInputSuite::NormalRandom,
            9,
            None,
        );
        let mut cand_bf16 = ref_bf16.clone();
        cand_bf16[4..6].copy_from_slice(&0x7FC0u16.to_le_bytes());
        let bf16_rep = compare_buffers(
            "out_bf16",
            TestInputSuite::NormalRandom,
            &NumberFormat::BF16,
            &ref_bf16,
            &cand_bf16,
            ParityTolerance::for_format(&NumberFormat::BF16),
        );
        assert!(!bf16_rep.passed);
        assert_eq!(bf16_rep.nan_mismatches, 1);
    }
}
