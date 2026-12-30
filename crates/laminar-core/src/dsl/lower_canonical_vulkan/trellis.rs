//! QTIP V=2 and T16 use the same 256-value rotation and CSR reductions
//! as AbsVQ. Only the circular bit stream and pair decoding differ.

use std::fmt::Write as _;

use crate::dsl::{
    QTIP_GAUSS_LUT_256_F16_BITS, T16_INV_RMS_F32, T16_MUL, T16_STATE_BITS,
    moe_ir::{MoeOp, MoeWeightEnc},
};

fn qtip(out: &mut String, k: u32) {
    // The codebook is fixed. The ABI's dummy codebook buffer can be one byte.
    out.push_str("const uint qtip_lut[128] = uint[128](\n");
    for (i, &[lo, hi]) in QTIP_GAUSS_LUT_256_F16_BITS
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
    {
        if i != 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "0x{hi:04x}{lo:04x}u");
    }
    // The first bit read from the circular stream is the high bit of the key.
    let _ = writeln!(
        out,
        r");
float gaussian(uint index) {{
    return unpackHalf2x16(qtip_lut[index >> 1u])[index & 1u];
}}
vec2 decode_pair(uint bits) {{
    uint key = bitfieldReverse(bits) >> {shift}u;
    uint h = key * 0x9e3779b1u + 0x85ebca77u;
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    return vec2(gaussian(h & 255u), gaussian((h >> 8u) & 255u));
}}",
        shift = 32 - (6 + k)
    );
}

fn t16(out: &mut String, k: u32) {
    // Each pair advances by floor(K/2) bits, then ceil(K/2) bits.
    let _ = writeln!(
        out,
        r"float t16_value(uint bits) {{
    uint p = ((bits & {mask}u) * {T16_MUL}u) & 65535u;
    uint avg = ((p & 255u) + (p >> 8u) + 1u) >> 1u;
    return (float(avg) - 128.0) * {T16_INV_RMS_F32};
}}
vec2 decode_pair(uint bits) {{
    return vec2(t16_value(bits), t16_value(bits >> {shift}u));
}}",
        mask = (1u32 << T16_STATE_BITS) - 1,
        shift = k / 2
    );
}

/// Emit the decoder and return the chunk size in bytes and the code for one lane.
pub(super) fn lane_body(out: &mut String, enc: MoeWeightEnc, op: MoeOp) -> (u32, String) {
    let (k, history) = if let Some(k) = enc.qtip_v2_k_bits() {
        qtip(out, k);
        (k, 6)
    } else {
        let k = enc.t16_k_bits().expect("T16 or QTIP encoding");
        t16(out, k);
        (k, 0)
    };
    let bytes = 16 * k;
    let mut body = format!(
        r"for (uint pair_idx = lane; pair_idx < 128u; pair_idx += 32u) {{
    uint pos = (pair_idx * {k}u + {offset}u) % {bits}u;
    uint byte_idx = pos >> 3u;
    uint col = pair_idx * 2u;
    vec2 xv = vec2(s_rot[col], s_rot[col + 1u]) * xmul;
    uint scale_idx = erow * row_scales + ((c0 + col) >> pc.group_shift);
",
        bits = bytes * 8,
        offset = bytes * 8 - history,
    );
    let operands: &[(&str, &str)] = match op {
        MoeOp::ExpertGateUp => &[("w_gate", "ag"), ("w_up", "au")],
        MoeOp::ExpertDownCombine => &[("w2", "acc")],
        _ => unreachable!("only CSR gate/up and combine use a trellis decoder"),
    };
    // At most 14 bits starting at bit seven. Wrap each byte inside this
    // chunk, including the last chunk of the last expert.
    for (weight, acc) in operands {
        let _ = writeln!(
            body,
            r"    {{
        uint packet = uint({weight}_q[q_base + byte_idx])
            | (uint({weight}_q[q_base + (byte_idx + 1u) % {bytes}u]) << 8u)
            | (uint({weight}_q[q_base + (byte_idx + 2u) % {bytes}u]) << 16u);
        vec2 weights = decode_pair(packet >> (pos & 7u));
        float sc = unpackHalf2x16(uint({weight}_s[scale_idx])).x;
        {acc} = fma(dot(weights, xv), sc, {acc});
    }}"
        );
    }
    body.push('}');
    (bytes, body)
}
