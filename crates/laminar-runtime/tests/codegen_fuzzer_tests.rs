//! Seeded `BlockIr` Differential Codegen Fuzzer (`60` varied `.lam` `ScalarKernel` programs).
//!
//! Deterministically generates 60 valid `.lam` `ScalarKernel` programs using an embedded
//! `SplitMix64` PRNG (zero external dependencies) spanning:
//! - 1D `map` elementwise kernels (`bf16`, `f16`, `f32`, `u32`, `i32`, unary/binary/ternary math,
//!   `round_to(bf16/f16, ...)`, `clamp`, `fma`, `select`)
//! - 2D `reduce_rows` 1-pass (`sum`, `max`, `min`, `mean`) and 2-pass (softmax-like `max` -> `sum`
//!   and layernorm-like `mean` -> `var`)
//! - Bounded `for` loops with `let mut` accumulators and `if / else if / else` control flow
//! - Bitwise ops (`&`, `|`, `^`, `<<`, `>>`) on both `u32` and `i32` with masked shifts (`0..31`)
//! - Edge shapes (`N ∈ {1, 7, 13, 33, 257}`, `rows ∈ {1, 3, 5}`, `cols ∈ {1, 7, 31, 65, 257}`)
//! - Tricky reserved-keyword parameter names (`input`, `output`, `filter`, `half`, `common`)
//!
//! For EVERY generated kernel:
//! 1. Parse `.lam` -> `format_lam` -> re-parse (assert idempotent text & AST).
//! 2. Lower to `BlockIr` & assert all 4 `run_block_passes` pass.
//! 3. Emit CUDA, Metal MSL, and Vulkan GLSL & assert `verify_emitted_kernel` AND
//!    `verify_emitted_abi` pass with 0 hazards.
//! 4. Execute `eval_block_ir(F64)` vs `eval_block_ir(F32)` -> assert numerical parity & 0 NaNs.
//! 5. On macOS: compile ALL 60 kernels in ONE combined Metal library & verify live Metal 4 GPU
//!    vs `FP64` oracle parity.
//! 6. On Linux/CUDA: compile ALL 60 kernels in ONE CUDA module & verify live RTX 5090 CUDA vs
//!    `FP64` oracle parity, plus validate all 60 Vulkan GLSL shaders via `glslc` + `spirv-val`.
//! 7. Under `--features keel`: compile & execute ALL 60 kernels via live `KeelJitRuntime` vs
//!    `FP64` oracle parity.

use std::time::Instant;

use laminar_core::{
    dsl::{
        EvalPrecision, EvalScalar, KernelProgram, TargetArch, eval_block_ir,
        reference_eval::{bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16},
        run_block_passes, try_lower_to_block_ir, verify_emitted_abi, verify_emitted_kernel,
    },
    lang::{format_lam, parse_lam_single},
};

const NUM_FUZZ_KERNELS: usize = 60;
const EDGE_N: &[usize] = &[1, 7, 13, 33, 257];
const EDGE_ROWS: &[usize] = &[1, 3, 5];
const EDGE_COLS: &[usize] = &[1, 7, 31, 65, 257];

/// Zero-dependency deterministic `SplitMix64` PRNG.
#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_usize(&mut self, lo: usize, hi_excl: usize) -> usize {
        lo + ((self.next_u64() as usize) % (hi_excl - lo))
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ElemKind {
    Bf16,
    F16,
    F32,
    U32,
    I32,
}

impl ElemKind {
    const fn lam_name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::U32 => "u32",
            Self::I32 => "i32",
        }
    }

    const fn byte_size(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::U32 | Self::I32 => 4,
        }
    }
}

#[derive(Clone, Debug)]
struct FuzzBufSpec {
    kind: ElemKind,
    is_output: bool,
    initial_bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
struct FuzzKernelCase {
    name: String,
    source: String,
    bufs: Vec<FuzzBufSpec>,
    scalars: Vec<EvalScalar>,
    grid: [u32; 3],
    block: [u32; 3],
    /// Relative / absolute tolerance multiplier for output comparison.
    abs_tol: f64,
    rel_tol: f64,
}

fn synth_buf(kind: ElemKind, len: usize, rng: &mut SplitMix64, lo: f32, hi: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * kind.byte_size());
    for _ in 0..len {
        match kind {
            ElemKind::Bf16 => {
                let v = f64::from(rng.next_f32(lo, hi));
                out.extend_from_slice(&f64_to_bf16(v).to_le_bytes());
            }
            ElemKind::F16 => {
                let v = f64::from(rng.next_f32(lo, hi));
                out.extend_from_slice(&f64_to_f16(v).to_le_bytes());
            }
            ElemKind::F32 => {
                let v = rng.next_f32(lo, hi);
                out.extend_from_slice(&v.to_le_bytes());
            }
            ElemKind::U32 => {
                let v = (rng.next_u64() & 0xFFFF_FFFF) as u32;
                out.extend_from_slice(&v.to_le_bytes());
            }
            ElemKind::I32 => {
                let v = ((rng.next_u64() & 0xFFFF_FFFF) as u32).cast_signed();
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
}

fn zero_buf(kind: ElemKind, len: usize) -> Vec<u8> {
    vec![0u8; len * kind.byte_size()]
}

/// Generates all 60 deterministic fuzz `.lam` `ScalarKernel` cases.
#[expect(
    clippy::too_many_lines,
    reason = "Deterministic generator spanning 6 distinct ScalarKernel families (60 kernels total)."
)]
fn generate_fuzz_suite() -> Vec<FuzzKernelCase> {
    let mut rng = SplitMix64::new(0x51F0_CAFE_D00D_2026);
    let mut cases = Vec::with_capacity(NUM_FUZZ_KERNELS);
    let float_kinds = [ElemKind::Bf16, ElemKind::F16, ElemKind::F32];

    // -------------------------------------------------------------------------
    // Family A (0..18): 1D `map` elementwise math, round_to, fma, clamp, select
    // -------------------------------------------------------------------------
    for i in 0..18 {
        let name = format!("fuzz_map_{i:02}");
        let n = EDGE_N[i % EDGE_N.len()];
        let in_a = float_kinds[i % float_kinds.len()];
        let in_b = float_kinds[(i + 1) % float_kinds.len()];
        let out_k = float_kinds[(i + 2) % float_kinds.len()];
        let alpha = (rng.next_f32(0.35, 1.45) * 16.0).round() / 16.0;
        let beta = (rng.next_f32(-0.75, 0.75) * 16.0).round() / 16.0;
        let body = match i % 6 {
            0 => "let g = a[idx];\n        let u = b[idx];\n        y[idx] = silu(g) * u + sigmoid(u) * alpha;".to_owned(),
            1 => "let x = a[idx];\n        let z = b[idx];\n        y[idx] = fma(gelu(x), alpha, relu(z) + beta);".to_owned(),
            2 => "let x = clamp(a[idx], -3.0, 3.0);\n        let z = abs(b[idx]) + 0.25;\n        y[idx] = exp(x * 0.5) * rsqrt(z) + sqrt(z) * alpha;".to_owned(),
            3 => "let x = a[idx];\n        let z = b[idx];\n        let t = tanh(x * alpha) + sin(z) * 0.25 + cos(x) * 0.25;\n        y[idx] = clamp(t, -2.5, 2.5) + beta;".to_owned(),
            4 => "let x = a[idx];\n        let z = b[idx];\n        let r1 = round_to(bf16, x * alpha + beta);\n        let r2 = round_to(f16, z * 0.5);\n        y[idx] = select(x > z, max(r1, r2), min(r1, r2));".to_owned(),
            _ => "let x = a[idx] * 2.0;\n        let z = b[idx];\n        let fl = floor(x) * 0.25 + ceil(z) * 0.25;\n        y[idx] = fma(fl, alpha, clamp(z, -1.5, 1.5) + beta);".to_owned(),
        };
        let source = format!(
            "kernel {name}(\n    act a: {},\n    act b: {},\n    out y: {},\n    param n_elems: u32,\n    param alpha: f32,\n    param beta: f32,\n) {{\n    map idx in 0..n_elems {{\n        {body}\n    }}\n}}\n",
            in_a.lam_name(),
            in_b.lam_name(),
            out_k.lam_name()
        );
        let a_bytes = synth_buf(in_a, n, &mut rng, -2.0, 2.0);
        let b_bytes = synth_buf(in_b, n, &mut rng, -2.0, 2.0);
        let (abs_tol, rel_tol) = match out_k {
            ElemKind::Bf16 => (6e-2, 2e-2),
            ElemKind::F16 => (2e-2, 1e-2),
            _ => (2e-3, 1e-3),
        };
        cases.push(FuzzKernelCase {
            name,
            source,
            bufs: vec![
                FuzzBufSpec {
                    kind: in_a,
                    is_output: false,
                    initial_bytes: a_bytes,
                },
                FuzzBufSpec {
                    kind: in_b,
                    is_output: false,
                    initial_bytes: b_bytes,
                },
                FuzzBufSpec {
                    kind: out_k,
                    is_output: true,
                    initial_bytes: zero_buf(out_k, n),
                },
            ],
            scalars: vec![
                EvalScalar::U32(n as u32),
                EvalScalar::F32(alpha),
                EvalScalar::F32(beta),
            ],
            grid: [(n as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
            abs_tol,
            rel_tol,
        });
    }

    // -------------------------------------------------------------------------
    // Family B (18..30): 2D `reduce_rows` 1-pass (sum / max / min / mean)
    // -------------------------------------------------------------------------
    for i in 0..12 {
        let name = format!("fuzz_reduce1p_{i:02}");
        let rows = EDGE_ROWS[i % EDGE_ROWS.len()];
        let cols = EDGE_COLS[i % EDGE_COLS.len()];
        let in_k = float_kinds[i % float_kinds.len()];
        let out_k = float_kinds[(i + 1) % float_kinds.len()];
        let eps = 1e-4_f32;
        let body = match i % 4 {
            0 => {
                "let v = x[r, c];\n        let ms = sum(v * v) / cols;\n        let inv = rsqrt(ms + eps);\n        y[r, c] = v * inv * w[c];"
            }
            1 => "let v = x[r, c];\n        let m = max(v);\n        y[r, c] = (v - m) * w[c];",
            2 => {
                "let v = x[r, c];\n        let mn = min(v);\n        y[r, c] = (v - mn) * w[c] + eps;"
            }
            _ => "let v = x[r, c];\n        let mu = mean(v);\n        y[r, c] = (v - mu) * w[c];",
        };
        let source = format!(
            "kernel {name}(\n    act x: {},\n    weight w: f32,\n    out y: {},\n    param rows: u32,\n    param cols: u32,\n    param eps: f32,\n) {{\n    reduce_rows r in 0..rows, c in 0..cols {{\n        {body}\n    }}\n}}\n",
            in_k.lam_name(),
            out_k.lam_name()
        );
        let x_bytes = synth_buf(in_k, rows * cols, &mut rng, -2.0, 2.0);
        let w_bytes = synth_buf(ElemKind::F32, cols, &mut rng, 0.5, 1.5);
        let (abs_tol, rel_tol) = match out_k {
            ElemKind::Bf16 => (6e-2, 2e-2),
            ElemKind::F16 => (2e-2, 1e-2),
            _ => (2e-3, 1e-3),
        };
        cases.push(FuzzKernelCase {
            name,
            source,
            bufs: vec![
                FuzzBufSpec {
                    kind: in_k,
                    is_output: false,
                    initial_bytes: x_bytes,
                },
                FuzzBufSpec {
                    kind: ElemKind::F32,
                    is_output: false,
                    initial_bytes: w_bytes,
                },
                FuzzBufSpec {
                    kind: out_k,
                    is_output: true,
                    initial_bytes: zero_buf(out_k, rows * cols),
                },
            ],
            scalars: vec![
                EvalScalar::U32(rows as u32),
                EvalScalar::U32(cols as u32),
                EvalScalar::F32(eps),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
            abs_tol,
            rel_tol,
        });
    }

    // -------------------------------------------------------------------------
    // Family C (30..38): 2D `reduce_rows` 2-pass (softmax & layernorm)
    // -------------------------------------------------------------------------
    for i in 0..8 {
        let name = format!("fuzz_reduce2p_{i:02}");
        let rows = EDGE_ROWS[(i + 1) % EDGE_ROWS.len()];
        let cols = EDGE_COLS[(i + 2) % EDGE_COLS.len()];
        let in_k = float_kinds[i % float_kinds.len()];
        let out_k = float_kinds[(i + 2) % float_kinds.len()];
        let eps = 1e-4_f32;
        let is_softmax = i % 2 == 0;
        let body = if is_softmax {
            "let v = x[r, c];\n        let m = max(v);\n        let e = exp(clamp(v - m, -10.0, 0.0));\n        let s = sum(e);\n        y[r, c] = e / (s + eps);"
        } else {
            "let v = x[r, c];\n        let mu = mean(v);\n        let d = v - mu;\n        let var = mean(d * d);\n        y[r, c] = d * rsqrt(var + eps) * w[c];"
        };
        let source = format!(
            "kernel {name}(\n    act x: {},\n    weight w: f32,\n    out y: {},\n    param rows: u32,\n    param cols: u32,\n    param eps: f32,\n) {{\n    reduce_rows r in 0..rows, c in 0..cols {{\n        {body}\n    }}\n}}\n",
            in_k.lam_name(),
            out_k.lam_name()
        );
        let x_bytes = synth_buf(in_k, rows * cols, &mut rng, -2.5, 2.5);
        let w_bytes = synth_buf(ElemKind::F32, cols, &mut rng, 0.6, 1.4);
        let (abs_tol, rel_tol) = match out_k {
            ElemKind::Bf16 => (6e-2, 2e-2),
            ElemKind::F16 => (2e-2, 1e-2),
            _ => (2e-3, 1e-3),
        };
        cases.push(FuzzKernelCase {
            name,
            source,
            bufs: vec![
                FuzzBufSpec {
                    kind: in_k,
                    is_output: false,
                    initial_bytes: x_bytes,
                },
                FuzzBufSpec {
                    kind: ElemKind::F32,
                    is_output: false,
                    initial_bytes: w_bytes,
                },
                FuzzBufSpec {
                    kind: out_k,
                    is_output: true,
                    initial_bytes: zero_buf(out_k, rows * cols),
                },
            ],
            scalars: vec![
                EvalScalar::U32(rows as u32),
                EvalScalar::U32(cols as u32),
                EvalScalar::F32(eps),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
            abs_tol,
            rel_tol,
        });
    }

    // -------------------------------------------------------------------------
    // Family D (38..48): Bounded `for` loops + `let mut` accumulators + `if/else if/else`
    // -------------------------------------------------------------------------
    for i in 0..10 {
        let name = format!("fuzz_loop_cf_{i:02}");
        let n = EDGE_N[i % EDGE_N.len()];
        let k_len = [1usize, 3, 4, 5, 7][i % 5];
        let in_k = float_kinds[i % float_kinds.len()];
        let out_k = float_kinds[(i + 1) % float_kinds.len()];
        let mode = (i % 3) as u32;
        let source = format!(
            r"kernel {name}(
    act a: {in_ty},
    weight w: f32,
    out y: {out_ty},
    param n_elems: u32,
    param k_len: u32,
    param mode: u32,
) {{
    map idx in 0..n_elems {{
        let mut acc = 0.0;
        for k in 0..k_len {{
            let av = a[idx * k_len + k];
            let wv = w[k];
            if mode == 0 {{
                acc = fma(av, wv, acc);
            }} else if mode == 1 {{
                acc = acc + relu(av) * wv;
            }} else {{
                acc = acc + silu(av) * wv;
            }}
        }}
        if acc > 2.5 {{
            y[idx] = 2.5;
        }} else if acc < -2.5 {{
            y[idx] = -2.5;
        }} else {{
            y[idx] = acc;
        }}
    }}
}}
",
            in_ty = in_k.lam_name(),
            out_ty = out_k.lam_name(),
        );
        let a_bytes = synth_buf(in_k, n * k_len, &mut rng, -1.5, 1.5);
        let w_bytes = synth_buf(ElemKind::F32, k_len, &mut rng, -0.8, 0.8);
        let (abs_tol, rel_tol) = match out_k {
            ElemKind::Bf16 => (6e-2, 2e-2),
            ElemKind::F16 => (2e-2, 1e-2),
            _ => (2e-3, 1e-3),
        };
        cases.push(FuzzKernelCase {
            name,
            source,
            bufs: vec![
                FuzzBufSpec {
                    kind: in_k,
                    is_output: false,
                    initial_bytes: a_bytes,
                },
                FuzzBufSpec {
                    kind: ElemKind::F32,
                    is_output: false,
                    initial_bytes: w_bytes,
                },
                FuzzBufSpec {
                    kind: out_k,
                    is_output: true,
                    initial_bytes: zero_buf(out_k, n),
                },
            ],
            scalars: vec![
                EvalScalar::U32(n as u32),
                EvalScalar::U32(k_len as u32),
                EvalScalar::U32(mode),
            ],
            grid: [(n as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
            abs_tol,
            rel_tol,
        });
    }

    // -------------------------------------------------------------------------
    // Family E (48..56): Bitwise ops (&, |, ^, <<, >>) on u32 AND i32 (masked shifts 0..31)
    // -------------------------------------------------------------------------
    for i in 0..8 {
        let name = format!("fuzz_bitwise_{i:02}");
        let n = EDGE_N[i % EDGE_N.len()];
        let is_signed = i % 2 == 1;
        let k = if is_signed {
            ElemKind::I32
        } else {
            ElemKind::U32
        };
        let shift_amt = rng.range_usize(1, 16) as u32;
        let mask_val = 0x00FF_0F55u32 ^ ((i as u32) * 0x1111_0101u32);
        let source = if is_signed {
            format!(
                r"kernel {name}(
    act a: i32,
    act b: i32,
    out y: i32,
    param n_elems: u32,
    param mask: i32,
    param shift_raw: i32,
) {{
    map idx in 0..n_elems {{
        let sh = shift_raw & 15;
        let va = a[idx];
        let vb = b[idx];
        let shifted = va >> sh;
        let combined = (shifted ^ vb) & mask;
        if (va & 1) == 0 {{
            y[idx] = combined | (vb >> 3);
        }} else {{
            y[idx] = combined ^ ((vb & 255) << 2);
        }}
    }}
}}
"
            )
        } else {
            format!(
                r"kernel {name}(
    act a: u32,
    act b: u32,
    out y: u32,
    param n_elems: u32,
    param mask: u32,
    param shift_raw: u32,
) {{
    map idx in 0..n_elems {{
        let sh = shift_raw & 31;
        let va = a[idx];
        let vb = b[idx];
        let lo = (va & mask) ^ (vb | 15);
        let hi = (va >> sh) | (vb << (sh & 15));
        let mut acc = lo ^ hi;
        for step in 0..3 {{
            acc = (acc ^ (step * 17)) + ((va >> (step & 7)) & 255);
        }}
        y[idx] = acc;
    }}
}}
"
            )
        };
        let a_bytes = synth_buf(k, n, &mut rng, 0.0, 0.0);
        let b_bytes = synth_buf(k, n, &mut rng, 0.0, 0.0);
        let scalars = if is_signed {
            vec![
                EvalScalar::U32(n as u32),
                EvalScalar::I32((mask_val & 0x7FFF_FFFF).cast_signed()),
                EvalScalar::I32(shift_amt.cast_signed()),
            ]
        } else {
            vec![
                EvalScalar::U32(n as u32),
                EvalScalar::U32(mask_val),
                EvalScalar::U32(shift_amt),
            ]
        };
        cases.push(FuzzKernelCase {
            name,
            source,
            bufs: vec![
                FuzzBufSpec {
                    kind: k,
                    is_output: false,
                    initial_bytes: a_bytes,
                },
                FuzzBufSpec {
                    kind: k,
                    is_output: false,
                    initial_bytes: b_bytes,
                },
                FuzzBufSpec {
                    kind: k,
                    is_output: true,
                    initial_bytes: zero_buf(k, n),
                },
            ],
            scalars,
            grid: [(n as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
            abs_tol: 0.0,
            rel_tol: 0.0,
        });
    }

    // -------------------------------------------------------------------------
    // Family F (56..60): Tricky reserved-keyword parameter names across backends
    // (`input`, `output`, `filter`, `half`, `common`)
    // -------------------------------------------------------------------------
    {
        // 56: map f32 with input / filter / output / half / common
        let n = 33usize;
        let source = r"kernel fuzz_tricky_kw_00(
    act input: f32,
    act filter: f32,
    out output: f32,
    param common: u32,
    param half: f32,
) {
    map idx in 0..common {
        let v = input[idx] * filter[idx] + half;
        output[idx] = silu(v);
    }
}
"
        .to_owned();
        let in_b = synth_buf(ElemKind::F32, n, &mut rng, -2.0, 2.0);
        let flt_b = synth_buf(ElemKind::F32, n, &mut rng, -1.5, 1.5);
        cases.push(FuzzKernelCase {
            name: "fuzz_tricky_kw_00".to_owned(),
            source,
            bufs: vec![
                FuzzBufSpec {
                    kind: ElemKind::F32,
                    is_output: false,
                    initial_bytes: in_b,
                },
                FuzzBufSpec {
                    kind: ElemKind::F32,
                    is_output: false,
                    initial_bytes: flt_b,
                },
                FuzzBufSpec {
                    kind: ElemKind::F32,
                    is_output: true,
                    initial_bytes: zero_buf(ElemKind::F32, n),
                },
            ],
            scalars: vec![EvalScalar::U32(n as u32), EvalScalar::F32(0.5)],
            grid: [(n as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
            abs_tol: 1e-3,
            rel_tol: 1e-3,
        });

        // 57: reduce_rows bf16 with input / filter / output / half / common
        let (rows, cols) = (3usize, 65usize);
        let source = r"kernel fuzz_tricky_kw_01(
    act input: bf16,
    weight filter: bf16,
    out output: bf16,
    param common: u32,
    param cols: u32,
    param half: f32,
) {
    reduce_rows r in 0..common, c in 0..cols {
        let v = input[r, c];
        let m = mean(v);
        output[r, c] = (v - m) * filter[c] + half;
    }
}
"
        .to_owned();
        let in_b = synth_buf(ElemKind::Bf16, rows * cols, &mut rng, -2.0, 2.0);
        let flt_b = synth_buf(ElemKind::Bf16, cols, &mut rng, 0.5, 1.5);
        cases.push(FuzzKernelCase {
            name: "fuzz_tricky_kw_01".to_owned(),
            source,
            bufs: vec![
                FuzzBufSpec {
                    kind: ElemKind::Bf16,
                    is_output: false,
                    initial_bytes: in_b,
                },
                FuzzBufSpec {
                    kind: ElemKind::Bf16,
                    is_output: false,
                    initial_bytes: flt_b,
                },
                FuzzBufSpec {
                    kind: ElemKind::Bf16,
                    is_output: true,
                    initial_bytes: zero_buf(ElemKind::Bf16, rows * cols),
                },
            ],
            scalars: vec![
                EvalScalar::U32(rows as u32),
                EvalScalar::U32(cols as u32),
                EvalScalar::F32(0.25),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
            abs_tol: 6e-2,
            rel_tol: 2e-2,
        });

        // 58: map f16 with for loop + tricky names (`input`, `output`, `filter`, `half`, `common`)
        let (n, k_len) = (13usize, 4usize);
        let source = r"kernel fuzz_tricky_kw_02(
    act input: f16,
    weight filter: f16,
    out output: f16,
    param common: u32,
    param half: u32,
) {
    map idx in 0..common {
        let mut acc = 0.0;
        for k in 0..half {
            acc = fma(input[idx * half + k], filter[k], acc);
        }
        output[idx] = clamp(acc, -3.0, 3.0);
    }
}
"
        .to_owned();
        let in_b = synth_buf(ElemKind::F16, n * k_len, &mut rng, -1.5, 1.5);
        let flt_b = synth_buf(ElemKind::F16, k_len, &mut rng, -0.75, 0.75);
        cases.push(FuzzKernelCase {
            name: "fuzz_tricky_kw_02".to_owned(),
            source,
            bufs: vec![
                FuzzBufSpec {
                    kind: ElemKind::F16,
                    is_output: false,
                    initial_bytes: in_b,
                },
                FuzzBufSpec {
                    kind: ElemKind::F16,
                    is_output: false,
                    initial_bytes: flt_b,
                },
                FuzzBufSpec {
                    kind: ElemKind::F16,
                    is_output: true,
                    initial_bytes: zero_buf(ElemKind::F16, n),
                },
            ],
            scalars: vec![EvalScalar::U32(n as u32), EvalScalar::U32(k_len as u32)],
            grid: [(n as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
            abs_tol: 2e-2,
            rel_tol: 1e-2,
        });

        // 59: bitwise u32 with tricky names (`input`, `filter`, `output`, `half`, `common`)
        let n = 257usize;
        let source = r"kernel fuzz_tricky_kw_03(
    act input: u32,
    act filter: u32,
    out output: u32,
    param common: u32,
    param half: u32,
) {
    map idx in 0..common {
        let sh = half & 15;
        output[idx] = ((input[idx] ^ filter[idx]) >> sh) | ((filter[idx] & 255) << sh);
    }
}
"
        .to_owned();
        let in_b = synth_buf(ElemKind::U32, n, &mut rng, 0.0, 0.0);
        let flt_b = synth_buf(ElemKind::U32, n, &mut rng, 0.0, 0.0);
        cases.push(FuzzKernelCase {
            name: "fuzz_tricky_kw_03".to_owned(),
            source,
            bufs: vec![
                FuzzBufSpec {
                    kind: ElemKind::U32,
                    is_output: false,
                    initial_bytes: in_b,
                },
                FuzzBufSpec {
                    kind: ElemKind::U32,
                    is_output: false,
                    initial_bytes: flt_b,
                },
                FuzzBufSpec {
                    kind: ElemKind::U32,
                    is_output: true,
                    initial_bytes: zero_buf(ElemKind::U32, n),
                },
            ],
            scalars: vec![EvalScalar::U32(n as u32), EvalScalar::U32(5)],
            grid: [(n as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
            abs_tol: 0.0,
            rel_tol: 0.0,
        });
    }

    assert_eq!(cases.len(), NUM_FUZZ_KERNELS);
    cases
}

fn assert_output_parity(
    kernel_name: &str,
    backend_label: &str,
    kind: ElemKind,
    actual: &[u8],
    oracle: &[u8],
    abs_tol: f64,
    rel_tol: f64,
) {
    assert_eq!(
        actual.len(),
        oracle.len(),
        "[{kernel_name} / {backend_label}] byte length mismatch"
    );
    match kind {
        ElemKind::U32 => {
            for (i, (&a, &o)) in actual
                .as_chunks::<4>()
                .0
                .iter()
                .zip(oracle.as_chunks::<4>().0.iter())
                .enumerate()
            {
                let av = u32::from_le_bytes(a);
                let ov = u32::from_le_bytes(o);
                assert_eq!(
                    av, ov,
                    "[{kernel_name} / {backend_label}] u32 mismatch at [{i}]: got 0x{av:08x} != oracle 0x{ov:08x}"
                );
            }
        }
        ElemKind::I32 => {
            for (i, (&a, &o)) in actual
                .as_chunks::<4>()
                .0
                .iter()
                .zip(oracle.as_chunks::<4>().0.iter())
                .enumerate()
            {
                let av = i32::from_le_bytes(a);
                let ov = i32::from_le_bytes(o);
                assert_eq!(
                    av, ov,
                    "[{kernel_name} / {backend_label}] i32 mismatch at [{i}]: got {av} != oracle {ov}"
                );
            }
        }
        ElemKind::Bf16 | ElemKind::F16 | ElemKind::F32 => {
            let decode = |bytes: &[u8]| -> Vec<f64> {
                match kind {
                    ElemKind::Bf16 => bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&c| bf16_to_f64(u16::from_le_bytes(c)))
                        .collect(),
                    ElemKind::F16 => bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&c| f16_to_f64(u16::from_le_bytes(c)))
                        .collect(),
                    ElemKind::F32 => bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f64::from(f32::from_le_bytes(c)))
                        .collect(),
                    _ => unreachable!(),
                }
            };
            let av = decode(actual);
            let ov = decode(oracle);
            for (i, (&a, &o)) in av.iter().zip(ov.iter()).enumerate() {
                assert!(
                    a.is_finite(),
                    "[{kernel_name} / {backend_label}] non-finite actual value {a} at [{i}] (oracle={o})"
                );
                assert!(
                    o.is_finite(),
                    "[{kernel_name} / {backend_label}] non-finite oracle value {o} at [{i}]"
                );
                let diff = (a - o).abs();
                let limit = abs_tol + rel_tol * o.abs();
                assert!(
                    diff <= limit,
                    "[{kernel_name} / {backend_label}] {kind:?} mismatch at [{i}]: got {a} vs oracle {o} (diff={diff:.3e} > limit={limit:.3e})"
                );
            }
        }
    }
}

fn eval_case(case: &FuzzKernelCase, prog: &KernelProgram, prec: EvalPrecision) -> Vec<Vec<u8>> {
    let (mut block, _report) = try_lower_to_block_ir(prog)
        .unwrap_or_else(|| panic!("[{}] try_lower_to_block_ir returned None", case.name))
        .unwrap_or_else(|e| panic!("[{}] try_lower_to_block_ir failed: {e:#}", case.name));
    run_block_passes(&mut block)
        .unwrap_or_else(|e| panic!("[{}] run_block_passes failed: {e:#}", case.name));
    let mut bufs: Vec<Vec<u8>> = case.bufs.iter().map(|b| b.initial_bytes.clone()).collect();
    let mut slices: Vec<&mut [u8]> = bufs.iter_mut().map(Vec::as_mut_slice).collect();
    eval_block_ir(
        &block,
        &mut slices,
        &case.scalars,
        case.grid,
        case.block,
        prec,
    )
    .unwrap_or_else(|e| panic!("[{}] eval_block_ir({prec:?}) failed: {e:#}", case.name));
    bufs
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Full 60-kernel differential fuzzer across parse/format, BlockIr passes, CUDA/Metal/Vulkan static+ABI checks, FP64 vs F32 CPU, live Metal, live CUDA, Vulkan glslc/spirv-val, and Keel JIT."
)]
fn block_ir_differential_codegen_fuzzer_60_kernels() {
    let total_start = Instant::now();
    let cases = generate_fuzz_suite();
    let mut programs: Vec<KernelProgram> = Vec::with_capacity(cases.len());
    let mut f64_oracles: Vec<Vec<Vec<u8>>> = Vec::with_capacity(cases.len());
    let mut vulkan_sources: Vec<(String, String)> = Vec::with_capacity(cases.len());

    // Stages 1–4: Parse/format idempotence, BlockIr 4-pass check, CUDA/Metal/Vulkan emit +
    // lowered_verifier + verify_emitted_abi, and eval_block_ir(F64) vs eval_block_ir(F32).
    for case in &cases {
        // 1. Parse -> format_lam -> re-parse (assert idempotent text AND AST)
        let prog = parse_lam_single(&case.source)
            .unwrap_or_else(|e| panic!("[{}] parse failed: {e:#}\n{}", case.name, case.source));
        let fmt1 = format_lam(&prog);
        let prog2 = parse_lam_single(&fmt1).unwrap_or_else(|e| {
            panic!(
                "[{}] re-parse after format_lam failed: {e:#}\n{fmt1}",
                case.name
            )
        });
        let fmt2 = format_lam(&prog2);
        assert_eq!(fmt1, fmt2, "[{}] format_lam not idempotent", case.name);
        assert_eq!(
            prog, prog2,
            "[{}] AST changed across format_lam -> re-parse round-trip",
            case.name
        );

        // 2. Lower to BlockIr & run all 4 deterministic passes
        let (mut block, _report) = try_lower_to_block_ir(&prog)
            .unwrap_or_else(|| panic!("[{}] failed to lower to BlockIr", case.name))
            .unwrap_or_else(|e| panic!("[{}] BlockIr lowering failed: {e:#}", case.name));
        run_block_passes(&mut block)
            .unwrap_or_else(|e| panic!("[{}] BlockIr 4-pass verifier failed: {e:#}", case.name));

        // 3. Emit CUDA, Metal, Vulkan GLSL & verify static hazards + KernelAbi 1-to-1
        for arch in [
            TargetArch::CudaSm120a,
            TargetArch::Metal,
            TargetArch::VulkanCoopMat,
        ] {
            let adapted = prog.adapted_for(arch);
            let emitted = adapted
                .emit(arch)
                .unwrap_or_else(|e| panic!("[{}] emit({arch}) failed: {e:#}", case.name));
            let static_rep = verify_emitted_kernel(&emitted);
            assert!(
                static_rep.passed,
                "[{} / {arch}] verify_emitted_kernel hazards: {:?}",
                case.name, static_rep.hazards
            );
            let abi_rep = verify_emitted_abi(&adapted, &emitted);
            assert!(
                abi_rep.passed,
                "[{} / {arch}] verify_emitted_abi hazards: {:?}",
                case.name, abi_rep.hazards
            );
            if arch == TargetArch::VulkanCoopMat {
                vulkan_sources.push((case.name.clone(), emitted.source));
            }
        }

        // 4. eval_block_ir(F64) vs eval_block_ir(F32)
        let out_f64 = eval_case(case, &prog, EvalPrecision::F64);
        let out_f32 = eval_case(case, &prog, EvalPrecision::F32);
        for (bi, bspec) in case.bufs.iter().enumerate() {
            if bspec.is_output {
                assert_output_parity(
                    &case.name,
                    "eval_block_ir(F32)",
                    bspec.kind,
                    &out_f32[bi],
                    &out_f64[bi],
                    case.abs_tol,
                    case.rel_tol,
                );
            }
        }

        programs.push(prog);
        f64_oracles.push(out_f64);
    }

    let static_cpu_ms = total_start.elapsed().as_secs_f64() * 1000.0;

    // Stage 5 (macOS): Compile ALL 60 kernels in ONE combined Metal library & verify live GPU!
    #[cfg(target_os = "macos")]
    {
        use laminar_core::dsl::emit_metal_bundle;
        use laminar_runtime::{KernelCache, MetalLanguageVersion, MetalRuntime};

        let cache = KernelCache::default_dir().expect("cache dir");
        if MetalRuntime::is_available(&cache) {
            let t_metal = Instant::now();
            let rt = MetalRuntime::new(&cache).expect("init MetalRuntime");
            let msl = emit_metal_bundle(&programs).expect("emit_metal_bundle(60 fuzz kernels)");
            let ver = if rt.supports_metal4_mpp() {
                MetalLanguageVersion::Auto
            } else {
                MetalLanguageVersion::Msl31
            };
            let lib = rt
                .compile_library_with_version(&msl, ver)
                .expect("compile combined 60-kernel Metal library");

            for ((case, prog), oracle) in cases.iter().zip(&programs).zip(&f64_oracles) {
                let pipe = rt.library_pipeline(&lib, &prog.name).unwrap_or_else(|e| {
                    panic!("[{}] Metal pipeline lookup failed: {e:#}", case.name)
                });
                let mut dev_bufs = Vec::with_capacity(case.bufs.len());
                for b in &case.bufs {
                    let mut mb = rt
                        .alloc_buffer(b.initial_bytes.len())
                        .expect("alloc metal buf");
                    mb.as_bytes_mut().copy_from_slice(&b.initial_bytes);
                    dev_bufs.push(mb);
                }
                let mut params = Vec::with_capacity(case.scalars.len() * 4);
                for &s in &case.scalars {
                    match s {
                        EvalScalar::U32(v) => params.extend_from_slice(&v.to_le_bytes()),
                        EvalScalar::I32(v) => params.extend_from_slice(&v.to_le_bytes()),
                        EvalScalar::F32(v) => params.extend_from_slice(&v.to_le_bytes()),
                        EvalScalar::U64(v) => params.extend_from_slice(&v.to_le_bytes()),
                        EvalScalar::I64(v) => params.extend_from_slice(&v.to_le_bytes()),
                        EvalScalar::F64(v) => params.extend_from_slice(&v.to_le_bytes()),
                    }
                }
                let refs: Vec<_> = dev_bufs.iter().collect();
                rt.dispatch_device_buffers(&pipe, &refs, &params, case.grid, case.block, 1)
                    .unwrap_or_else(|e| panic!("[{}] Metal dispatch failed: {e:#}", case.name));

                for (bi, bspec) in case.bufs.iter().enumerate() {
                    if bspec.is_output {
                        assert_output_parity(
                            &case.name,
                            "metal-gpu",
                            bspec.kind,
                            dev_bufs[bi].as_bytes(),
                            &oracle[bi],
                            case.abs_tol,
                            case.rel_tol,
                        );
                    }
                }
            }
            eprintln!(
                "[codegen_fuzzer] 60/60 live Metal GPU parity PASSED in {:.1} ms (static+CPU: {:.1} ms)",
                t_metal.elapsed().as_secs_f64() * 1000.0,
                static_cpu_ms
            );
        }
    }

    // Stage 6 (Linux): Compile ALL 60 kernels in ONE CUDA module + live RTX 5090 parity,
    // AND validate all 60 Vulkan GLSL shaders with `glslc` + `spirv-val` if installed.
    #[cfg(target_os = "linux")]
    {
        use std::ffi::c_void;

        use laminar_core::dsl::emit_cuda_bundle;
        use laminar_runtime::{CudaRuntime, KernelCache, compile_cubin_cached};

        let cache = KernelCache::default_dir().expect("cache dir");
        if CudaRuntime::is_available() {
            let t_cuda = Instant::now();
            let arch = TargetArch::CudaSm120a;
            let mut rt = CudaRuntime::new(0, cache.clone()).expect("init CudaRuntime");
            let cuda_src =
                emit_cuda_bundle(&programs, arch).expect("emit_cuda_bundle(60 fuzz kernels)");
            let cubin_path = compile_cubin_cached(&cache, &cuda_src, arch)
                .expect("compile combined 60-kernel CUDA cubin");

            for ((case, prog), oracle) in cases.iter().zip(&programs).zip(&f64_oracles) {
                let func = rt
                    .load_cubin_symbol(&cubin_path, &prog.name)
                    .unwrap_or_else(|e| panic!("[{}] CUDA symbol load failed: {e:#}", case.name));
                let mut dev_ptrs = Vec::with_capacity(case.bufs.len());
                for b in &case.bufs {
                    let ptr = rt.alloc(b.initial_bytes.len()).expect("cuda alloc");
                    rt.copy_htod(ptr, &b.initial_bytes).expect("cuda htod");
                    dev_ptrs.push(ptr);
                }
                let mut scalar_u32s: Vec<u32> = case
                    .scalars
                    .iter()
                    .map(|&s| match s {
                        EvalScalar::U32(v) => v,
                        EvalScalar::I32(v) => v.cast_unsigned(),
                        EvalScalar::F32(v) => v.to_bits(),
                        EvalScalar::U64(v) => v as u32,
                        EvalScalar::I64(v) => v.cast_unsigned() as u32,
                        EvalScalar::F64(v) => (v as f32).to_bits(),
                    })
                    .collect();
                let mut kparams: Vec<*mut c_void> =
                    Vec::with_capacity(dev_ptrs.len() + scalar_u32s.len());
                for p in &mut dev_ptrs {
                    kparams.push((&raw mut *p).cast::<c_void>());
                }
                for s in &mut scalar_u32s {
                    kparams.push((&raw mut *s).cast::<c_void>());
                }
                // SAFETY: `func` was compiled directly from `prog` with matching KernelAbi.
                unsafe {
                    rt.launch_raw(func, case.grid, case.block, 0, rt.stream(), &mut kparams)
                        .unwrap_or_else(|e| panic!("[{}] CUDA launch failed: {e:#}", case.name));
                }
                rt.sync().expect("cuda sync");
                for (bi, bspec) in case.bufs.iter().enumerate() {
                    if bspec.is_output {
                        let mut got = vec![0u8; bspec.initial_bytes.len()];
                        rt.copy_dtoh(&mut got, dev_ptrs[bi]).expect("cuda dtoh");
                        assert_output_parity(
                            &case.name,
                            "cuda-gpu",
                            bspec.kind,
                            &got,
                            &oracle[bi],
                            case.abs_tol,
                            case.rel_tol,
                        );
                    }
                }
                for p in dev_ptrs {
                    // SAFETY: Stream synchronized above.
                    let _ = unsafe { rt.free(p) };
                }
            }
            eprintln!(
                "[codegen_fuzzer] 60/60 live CUDA GPU parity PASSED in {:.1} ms (static+CPU: {:.1} ms)",
                t_cuda.elapsed().as_secs_f64() * 1000.0,
                static_cpu_ms
            );
        }

        // Validate all 60 Vulkan GLSL shaders with `glslc` + `spirv-val` if installed.
        let glslc = ["/usr/bin/glslc", "glslc"].into_iter().find(|bin| {
            std::process::Command::new(bin)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
        });
        let spirv_val = ["/usr/bin/spirv-val", "spirv-val"].into_iter().find(|bin| {
            std::process::Command::new(bin)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
        });
        if let Some(glslc_bin) = glslc {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let t_vk = Instant::now();
            let tmp_root =
                std::env::temp_dir().join(format!("laminar_fuzz_vk_{}", std::process::id()));
            let _ = std::fs::create_dir_all(&tmp_root);
            let next = AtomicUsize::new(0);
            let n_shaders = vulkan_sources.len();
            let workers = std::thread::available_parallelism()
                .map_or(4, usize::from)
                .clamp(1, 16)
                .min(n_shaders);
            let errs: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| {
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= n_shaders {
                                break;
                            }
                            let (kname, src) = &vulkan_sources[idx];
                            let glsl_path = tmp_root.join(format!("{kname}.comp"));
                            let spv_path = tmp_root.join(format!("{kname}.spv"));
                            if let Err(e) = std::fs::write(&glsl_path, src) {
                                errs.lock()
                                    .unwrap()
                                    .push(format!("{kname}: write failed: {e}"));
                                continue;
                            }
                            let out = std::process::Command::new(glslc_bin)
                                .args(["-fshader-stage=comp", "--target-env=vulkan1.3", "-O", "-o"])
                                .arg(&spv_path)
                                .arg(&glsl_path)
                                .output();
                            match out {
                                Ok(o) if o.status.success() => {
                                    if let Some(sv) = spirv_val {
                                        let vout = std::process::Command::new(sv)
                                            .args(["--target-env", "vulkan1.3"])
                                            .arg(&spv_path)
                                            .output();
                                        if let Ok(vo) = vout
                                            && !vo.status.success()
                                        {
                                            errs.lock().unwrap().push(format!(
                                                "{kname}: spirv-val failed:\n{}",
                                                String::from_utf8_lossy(&vo.stderr)
                                            ));
                                        }
                                    }
                                }
                                Ok(o) => {
                                    errs.lock().unwrap().push(format!(
                                        "{kname}: glslc failed:\n{}\n--- GLSL ---\n{src}",
                                        String::from_utf8_lossy(&o.stderr)
                                    ));
                                }
                                Err(e) => {
                                    errs.lock()
                                        .unwrap()
                                        .push(format!("{kname}: glslc exec error: {e}"));
                                }
                            }
                        }
                    });
                }
            });
            let _ = std::fs::remove_dir_all(&tmp_root);
            let failures = errs.into_inner().unwrap();
            assert!(
                failures.is_empty(),
                "Vulkan glslc/spirv-val failed on {} fuzz kernel(s):\n{}",
                failures.len(),
                failures.join("\n\n")
            );
            eprintln!(
                "[codegen_fuzzer] 60/60 Vulkan glslc + spirv-val PASSED in {:.1} ms",
                t_vk.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    // Stage 7 (optional `--features keel`): Live Keel JIT parity across all 60 fuzz kernels!
    #[cfg(feature = "keel")]
    {
        use laminar_runtime::{KeelJitRuntime, KeelScalar};

        let t_keel = Instant::now();
        let mut jit = KeelJitRuntime::new().expect("init KeelJitRuntime");
        for ((case, prog), oracle) in cases.iter().zip(&programs).zip(&f64_oracles) {
            jit.compile_and_load(prog)
                .unwrap_or_else(|e| panic!("[{}] Keel JIT compile failed: {e:#}", case.name));
            let mut bufs: Vec<Vec<u8>> =
                case.bufs.iter().map(|b| b.initial_bytes.clone()).collect();
            let mut slices: Vec<&mut [u8]> = bufs.iter_mut().map(Vec::as_mut_slice).collect();
            let kscalars: Vec<KeelScalar> = case
                .scalars
                .iter()
                .map(|&s| match s {
                    EvalScalar::U32(v) => KeelScalar::U32(v),
                    EvalScalar::I32(v) => KeelScalar::I32(v),
                    EvalScalar::F32(v) => KeelScalar::F32(v),
                    EvalScalar::U64(v) => KeelScalar::U64(v),
                    EvalScalar::I64(v) => KeelScalar::I64(v),
                    EvalScalar::F64(v) => KeelScalar::F64(v),
                })
                .collect();
            jit.launch(&prog.name, &mut slices, &kscalars, case.grid)
                .unwrap_or_else(|e| panic!("[{}] Keel JIT launch failed: {e:#}", case.name));
            for (bi, bspec) in case.bufs.iter().enumerate() {
                if bspec.is_output {
                    assert_output_parity(
                        &case.name,
                        "keel-jit",
                        bspec.kind,
                        &bufs[bi],
                        &oracle[bi],
                        case.abs_tol,
                        case.rel_tol,
                    );
                }
            }
        }
        eprintln!(
            "[codegen_fuzzer] 60/60 live Keel JIT parity PASSED in {:.1} ms",
            t_keel.elapsed().as_secs_f64() * 1000.0
        );
    }

    let _ = (static_cpu_ms, vulkan_sources.len());
}
