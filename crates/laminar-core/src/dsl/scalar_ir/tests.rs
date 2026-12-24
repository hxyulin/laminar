use crate::{
    dsl::{
        EvalPrecision, EvalScalar, KernelBody, TargetArch, emit_block_kernel_cuda,
        emit_block_kernel_keel, emit_block_kernel_metal, emit_block_kernel_vulkan, eval_block_ir,
        lowered_verifier::{LoweredBackend, verify_lowered_source},
        scalar_codec::{bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16},
        try_lower_to_block_ir,
    },
    lang::{format_lam as format_program, parse_lam_single},
};

const CUSTOM_GEGLU_LAM: &str = r"
#[doc(&quot;Custom inline GeGLU: y = gelu(gate) * up.&quot;)]
kernel custom_geglu_bf16(
act gate: bf16,
act up: bf16,
out y: bf16,
param n_elems: u32,
) {
map idx in 0..n_elems {
    let g = gate[idx];
    let u = up[idx];
    y[idx] = gelu(g) * u;
}
}
";

const CUSTOM_SOFTCAP_LAM: &str = r"
kernel custom_softcap_tanh_f32(
act x: f32,
out y: f32,
param n_elems: u32,
param cap: f32,
) {
map idx in 0..n_elems {
    y[idx] = cap * tanh(x[idx] / cap);
}
}
";

const CUSTOM_MOD_BIAS_LAM: &str = r"
kernel custom_mod_bias_bf16(
act x: bf16,
weight bias: bf16,
out y: bf16,
param n_elems: u32,
param d: u32,
) {
map idx in 0..n_elems {
    y[idx] = x[idx] + bias[idx % d];
}
}
";

const CUSTOM_RMSNORM_LAM: &str = r"
kernel custom_rmsnorm_bf16(
act x: bf16,
weight w: bf16,
out y: bf16,
param eps: f32,
param cols: u32,
param rows: u32,
) {
reduce_rows r in 0..rows, c in 0..cols {
    let x_val = x[r, c];
    let mean_sq = sum(x_val * x_val) / cols;
    let inv = rsqrt(mean_sq + eps);
    y[r, c] = x_val * inv * w[c];
}
}
";

const CUSTOM_SOFTMAX_LAM: &str = r"
kernel custom_softmax_f32(
act x: f32,
out y: f32,
param rows: u32,
param cols: u32,
) {
reduce_rows r in 0..rows, c in 0..cols {
    let v = x[r, c];
    let m = max(v);
    let e = exp(v - m);
    let s = sum(e);
    y[r, c] = e / s;
}
}
";

const CUSTOM_ROW_SUM_LAM: &str = r"
kernel custom_row_sum_bf16(
act x: bf16,
out row_out: f32,
param rows: u32,
param cols: u32,
) {
reduce_rows r in 0..rows, c in 0..cols {
    row_out[r] = sum(x[r, c]);
}
}
";

const CUSTOM_F16_SCALE_LAM: &str = r"
kernel custom_f16_scale_clamp(
act x: f16,
out y: f16,
param n_elems: u32,
param scale: f32,
) {
map idx in 0..n_elems {
    y[idx] = clamp(x[idx] * scale, -2.0, 2.0);
}
}
";

fn decode_lam(s: &str) -> String {
    s.replace("&quot;", "\"")
}

fn bf16_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
fn scalar_kernels_roundtrip_fmt_verify_and_emit_all_backends() {
    let samples = [
        decode_lam(CUSTOM_GEGLU_LAM),
        CUSTOM_SOFTCAP_LAM.to_owned(),
        CUSTOM_MOD_BIAS_LAM.to_owned(),
        CUSTOM_RMSNORM_LAM.to_owned(),
        CUSTOM_SOFTMAX_LAM.to_owned(),
        CUSTOM_ROW_SUM_LAM.to_owned(),
        CUSTOM_F16_SCALE_LAM.to_owned(),
    ];

    for src in &samples {
        let prog = parse_lam_single(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
        assert!(
            matches!(prog.body, KernelBody::ScalarKernel(_)),
            "expected ScalarKernel for `{}`",
            prog.name
        );

        // 1. Format round-trip idempotency
        let fmt1 = format_program(&prog);
        let prog2 = parse_lam_single(&fmt1)
            .unwrap_or_else(|e| panic!("re-parse failed for `{}`: {e}\n{fmt1}", prog.name));
        assert_eq!(prog, prog2, "AST mismatch after format for `{}`", prog.name);
        let fmt2 = format_program(&prog2);
        assert_eq!(
            fmt1, fmt2,
            "laminar fmt is not idempotent for `{}`",
            prog.name
        );

        // 2. All 4 BlockIr verification passes
        let (kernel, report) = try_lower_to_block_ir(&prog)
            .unwrap_or_else(|| panic!("ScalarKernel `{}` returned None", prog.name))
            .unwrap_or_else(|e| panic!("BlockIr passes failed for `{}`: {e:#}", prog.name));
        assert_eq!(report.verified_backends.len(), 4);

        // 3. Emit CUDA, Metal, Vulkan, Keel, and Level Zero
        let mut cu = String::new();
        emit_block_kernel_cuda(&mut cu, &kernel, false, false);
        assert!(cu.contains(&format!("void {}(", kernel.name)));
        let cu_rep = verify_lowered_source(LoweredBackend::Cuda, &kernel.name, &cu);
        assert!(
            cu_rep.passed,
            "CUDA lowered verifier failed for `{}`: {:?}",
            kernel.name, cu_rep.hazards
        );

        let mut msl = String::new();
        emit_block_kernel_metal(&mut msl, &kernel);
        assert!(msl.contains(&format!("kernel void {}(", kernel.name)));
        let msl_rep = verify_lowered_source(LoweredBackend::Metal, &kernel.name, &msl);
        assert!(
            msl_rep.passed,
            "Metal lowered verifier failed for `{}`: {:?}",
            kernel.name, msl_rep.hazards
        );

        let mut vk = String::new();
        emit_block_kernel_vulkan(&mut vk, &kernel);
        assert!(vk.contains("#version 460"));
        let vk_rep = verify_lowered_source(LoweredBackend::Vulkan, &kernel.name, &vk);
        assert!(
            vk_rep.passed,
            "Vulkan lowered verifier failed for `{}`: {:?}",
            kernel.name, vk_rep.hazards
        );

        let keel = emit_block_kernel_keel(&kernel, &report);
        assert!(keel.contains(&format!("func @{}(", kernel.name)));
        assert!(keel.contains(&format!("func @{}_thunk(", kernel.name)));

        let l0 = prog
            .adapted_for(TargetArch::LevelZero)
            .emit(TargetArch::LevelZero)
            .unwrap_or_else(|e| panic!("LevelZero emit failed for `{}`: {e:#}", prog.name));
        assert!(l0.source.contains(&format!("kernel void {}(", prog.name)));
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies 5 diverse custom inline .lam scalar kernels (GeGLU, mod-bias, 2-pass Softmax, row_sum, F16 clamp) against F64 and analytical references."
)]
fn scalar_kernels_eval_f32_vs_automatic_fp64_oracle_and_analytical_refs() {
    // 1. Custom GeGLU (BF16)
    {
        let prog = parse_lam_single(&decode_lam(CUSTOM_GEGLU_LAM)).unwrap();
        let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
        let n = 313usize;
        let gate: Vec<u16> = (0..n)
            .map(|i| f64_to_bf16(((i as f64) * 0.17).sin() * 3.0))
            .collect();
        let up: Vec<u16> = (0..n)
            .map(|i| f64_to_bf16(((i as f64) * 0.13 + 0.4).cos() * 2.5))
            .collect();
        let mut g_b = bf16_bytes(&gate);
        let mut u_b = bf16_bytes(&up);
        let mut y_f32 = vec![0u8; n * 2];
        let mut y_f64 = vec![0u8; n * 2];
        let scalars = [EvalScalar::U32(n as u32)];
        let grid = [(n as u32).div_ceil(256), 1, 1];
        let block = [256, 1, 1];
        eval_block_ir(
            &kernel,
            &mut [&mut g_b, &mut u_b, &mut y_f32],
            &scalars,
            grid,
            block,
            EvalPrecision::F32,
        )
        .unwrap();
        eval_block_ir(
            &kernel,
            &mut [&mut g_b, &mut u_b, &mut y_f64],
            &scalars,
            grid,
            block,
            EvalPrecision::F64,
        )
        .unwrap();
        let out32 = bytes_to_u16(&y_f32);
        let out64 = bytes_to_u16(&y_f64);
        for i in 0..n {
            let g = bf16_to_f64(gate[i]);
            let u = bf16_to_f64(up[i]);
            let gelu = 0.5 * g * (1.0 + (0.797_884_560_8 * (g + 0.044_715 * g * g * g)).tanh());
            let expected = bf16_to_f64(f64_to_bf16(gelu * u));
            assert!(
                (bf16_to_f64(out32[i]) - bf16_to_f64(out64[i])).abs() <= 0.02,
                "geglu f32 vs f64 mismatch at {i}"
            );
            assert!(
                (bf16_to_f64(out64[i]) - expected).abs() <= 0.02,
                "geglu f64 vs analytical mismatch at {i}"
            );
        }
    }

    // 2. Custom modulo bias (`bias[idx % d]`, BF16)
    {
        let prog = parse_lam_single(CUSTOM_MOD_BIAS_LAM).unwrap();
        let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
        let rows = 5usize;
        let d = 37usize;
        let n = rows * d;
        let x: Vec<u16> = (0..n)
            .map(|i| f64_to_bf16(((i as f64) * 0.11).sin()))
            .collect();
        let bias: Vec<u16> = (0..d)
            .map(|i| f64_to_bf16(((i as f64) * 0.23).cos() * 0.5))
            .collect();
        let mut x_b = bf16_bytes(&x);
        let mut b_b = bf16_bytes(&bias);
        let mut y_f32 = vec![0u8; n * 2];
        eval_block_ir(
            &kernel,
            &mut [&mut x_b, &mut b_b, &mut y_f32],
            &[EvalScalar::U32(n as u32), EvalScalar::U32(d as u32)],
            [(n as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            EvalPrecision::F32,
        )
        .unwrap();
        let out = bytes_to_u16(&y_f32);
        for i in 0..n {
            let expected = bf16_to_f64(f64_to_bf16(bf16_to_f64(x[i]) + bf16_to_f64(bias[i % d])));
            assert!((bf16_to_f64(out[i]) - expected).abs() <= 1e-3);
        }
    }

    // 3. Custom 2-pass Softmax (`max` + `sum(exp(v - m))`, F32)
    {
        let prog = parse_lam_single(CUSTOM_SOFTMAX_LAM).unwrap();
        let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
        let rows = 4usize;
        let cols = 300usize;
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.19).sin() * 4.0)
            .collect();
        let mut x_b = f32_bytes(&x);
        let mut y_f32 = vec![0u8; rows * cols * 4];
        let mut y_f64 = vec![0u8; rows * cols * 4];
        let scalars = [EvalScalar::U32(rows as u32), EvalScalar::U32(cols as u32)];
        eval_block_ir(
            &kernel,
            &mut [&mut x_b, &mut y_f32],
            &scalars,
            [rows as u32, 1, 1],
            [256, 1, 1],
            EvalPrecision::F32,
        )
        .unwrap();
        eval_block_ir(
            &kernel,
            &mut [&mut x_b, &mut y_f64],
            &scalars,
            [rows as u32, 1, 1],
            [256, 1, 1],
            EvalPrecision::F64,
        )
        .unwrap();
        let out32 = bytes_to_f32(&y_f32);
        let out64 = bytes_to_f32(&y_f64);
        for r in 0..rows {
            let slice = &x[r * cols..(r + 1) * cols];
            let m = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = slice.iter().map(|&v| f64::from(v - m).exp()).sum();
            let mut row_sum = 0.0_f64;
            for c in 0..cols {
                let expected = f64::from(slice[c] - m).exp() / sum;
                let v32 = f64::from(out32[r * cols + c]);
                let v64 = f64::from(out64[r * cols + c]);
                row_sum += v32;
                assert!(
                    (v32 - expected).abs() < 1e-5,
                    "softmax mismatch at ({r},{c})"
                );
                assert!((v32 - v64).abs() < 1e-5);
            }
            assert!((row_sum - 1.0).abs() < 1e-5);
        }
    }

    // 4. Custom row_sum (`row_out[r] = sum(x[r, c])`, thread-0 single-writer store)
    {
        let prog = parse_lam_single(CUSTOM_ROW_SUM_LAM).unwrap();
        let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
        let rows = 3usize;
        let cols = 277usize;
        let x: Vec<u16> = (0..rows * cols)
            .map(|i| f64_to_bf16(((i as f64) * 0.07).sin()))
            .collect();
        let mut x_b = bf16_bytes(&x);
        let mut out_b = vec![0u8; rows * 4];
        eval_block_ir(
            &kernel,
            &mut [&mut x_b, &mut out_b],
            &[EvalScalar::U32(rows as u32), EvalScalar::U32(cols as u32)],
            [rows as u32, 1, 1],
            [256, 1, 1],
            EvalPrecision::F64,
        )
        .unwrap();
        let got = bytes_to_f32(&out_b);
        for r in 0..rows {
            let expected: f64 = (0..cols).map(|c| bf16_to_f64(x[r * cols + c])).sum();
            assert!(
                (f64::from(got[r]) - expected).abs() < 1e-4,
                "row_sum mismatch at row {r}: got={} expected={expected}",
                got[r]
            );
        }
    }

    // 5. F16 automatic promotion + clamp
    {
        let prog = parse_lam_single(CUSTOM_F16_SCALE_LAM).unwrap();
        let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
        let n = 129usize;
        let x: Vec<u16> = (0..n)
            .map(|i| f64_to_f16(((i as f64) * 0.21).sin() * 3.0))
            .collect();
        let mut x_b = bf16_bytes(&x);
        let mut y_b = vec![0u8; n * 2];
        eval_block_ir(
            &kernel,
            &mut [&mut x_b, &mut y_b],
            &[EvalScalar::U32(n as u32), EvalScalar::F32(1.5)],
            [(n as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            EvalPrecision::F32,
        )
        .unwrap();
        let got = bytes_to_u16(&y_b);
        for i in 0..n {
            let expected = (f16_to_f64(x[i]) * 1.5).clamp(-2.0, 2.0);
            assert!((f16_to_f64(got[i]) - expected).abs() <= 5e-3);
        }
    }
}

#[test]
fn scalar_kernel_validation_rejects_illegal_constructs() {
    // Reduction inside `map` is illegal.
    let bad_reduce = r"
kernel bad_map_reduce(act x: bf16, out y: bf16, param n: u32) {
map i in 0..n {
    y[i] = sum(x[i]);
}
}
";
    let prog = parse_lam_single(bad_reduce).unwrap();
    assert!(try_lower_to_block_ir(&prog).unwrap().is_err());

    // Writing to read-only `act` buffer is illegal.
    let bad_ro = r"
kernel bad_ro_write(act x: bf16, param n: u32) {
map i in 0..n {
    x[i] = x[i] + 1.0;
}
}
";
    let prog = parse_lam_single(bad_ro).unwrap();
    assert!(try_lower_to_block_ir(&prog).unwrap().is_err());

    // `grid_rows` with a warp per row would run rows past the grid.
    let grid_rows = |reduce: &str| {
        let src = format!(
            "kernel k(act x: bf16, out y: bf16) {{ schedule {{ threads: 64{reduce} }} \
             reduce_rows r in 0..grid_rows, c in 0..64 {{ y[r, c] = x[r, c]; }} }}"
        );
        try_lower_to_block_ir(&parse_lam_single(&src).unwrap()).unwrap()
    };
    assert!(grid_rows("").is_err());
    assert!(grid_rows(", reduce: warp").is_err());
    assert!(grid_rows(", reduce: block").is_ok());

    // 2D indexing inside `map` is illegal.
    let bad_2d = r"
kernel bad_2d(act x: bf16, out y: bf16, param n: u32) {
map i in 0..n {
    y[i] = x[0, i];
}
}
";
    let prog = parse_lam_single(bad_2d).unwrap();
    assert!(try_lower_to_block_ir(&prog).unwrap().is_err());

    // Assigning to an immutable `let` binding is illegal.
    let bad_immut = r"
kernel bad_immut(act x: f32, out y: f32, param n: u32) {
map i in 0..n {
    let a = x[i];
    a = a + 1.0;
    y[i] = a;
}
}
";
    let prog = parse_lam_single(bad_immut).unwrap();
    assert!(try_lower_to_block_ir(&prog).unwrap().is_err());

    // CTA reduction inside an inner `for` loop is illegal.
    let bad_for_reduce = r"
kernel bad_for_reduce(act x: f32, out y: f32, param rows: u32, param cols: u32) {
reduce_rows r in 0..rows, c in 0..cols {
    for k in 0..3 {
        let s = sum(x[r, c]);
        y[r, c] = s;
    }
}
}
";
    let prog = parse_lam_single(bad_for_reduce).unwrap();
    assert!(try_lower_to_block_ir(&prog).unwrap().is_err());
}

#[test]
fn canonical_spatial_lam_kernels_roundtrip_verify_and_emit_all_backends() {
    let progs = crate::dsl::canonical_spatial_programs();
    assert_eq!(progs.len(), 5);
    for prog in &progs {
        assert!(
            matches!(prog.body, KernelBody::ScalarKernel(_)),
            "spatial kernel `{}` must be a ScalarKernel",
            prog.name
        );
        let fmt1 = format_program(prog);
        let reparsed = parse_lam_single(&fmt1).unwrap_or_else(|e| {
            panic!(
                "re-parse failed for spatial kernel `{}`: {e}\n{fmt1}",
                prog.name
            )
        });
        assert_eq!(
            prog, &reparsed,
            "AST mismatch after format for `{}`",
            prog.name
        );
        let fmt2 = format_program(&reparsed);
        assert_eq!(fmt1, fmt2, "laminar fmt not idempotent for `{}`", prog.name);

        let (kernel, report) = try_lower_to_block_ir(prog)
            .unwrap_or_else(|| panic!("spatial kernel `{}` did not lower", prog.name))
            .unwrap_or_else(|e| panic!("BlockIr passes failed for `{}`: {e:#}", prog.name));
        assert_eq!(report.verified_backends.len(), 4);

        let mut cu = String::new();
        emit_block_kernel_cuda(&mut cu, &kernel, false, false);
        let cu_rep = verify_lowered_source(LoweredBackend::Cuda, &kernel.name, &cu);
        assert!(
            cu_rep.passed,
            "CUDA verify failed for `{}`: {:?}",
            kernel.name, cu_rep.hazards
        );

        let mut msl = String::new();
        emit_block_kernel_metal(&mut msl, &kernel);
        let msl_rep = verify_lowered_source(LoweredBackend::Metal, &kernel.name, &msl);
        assert!(
            msl_rep.passed,
            "Metal verify failed for `{}`: {:?}",
            kernel.name, msl_rep.hazards
        );

        let mut vk = String::new();
        emit_block_kernel_vulkan(&mut vk, &kernel);
        let vk_rep = verify_lowered_source(LoweredBackend::Vulkan, &kernel.name, &vk);
        assert!(
            vk_rep.passed,
            "Vulkan verify failed for `{}`: {:?}",
            kernel.name, vk_rep.hazards
        );

        let keel = emit_block_kernel_keel(&kernel, &report);
        assert!(keel.contains(&format!("func @{}(", kernel.name)));

        let l0 = prog
            .adapted_for(TargetArch::LevelZero)
            .emit(TargetArch::LevelZero)
            .unwrap_or_else(|e| panic!("LevelZero emit failed for `{}`: {e:#}", prog.name));
        assert!(l0.source.contains(&format!("kernel void {}(", prog.name)));
    }
}

#[cfg(feature = "vision")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Cross-checks conv2d, dwconv2d, and bilinear_resize_add against legacy Vision FP64 references."
)]
fn spatial_lam_kernels_match_legacy_vision_fp64_references() {
    use crate::dsl::{
        eval_canonical_block_ir,
        vision::reference_bilinear_upsample_add_f64,
        vision_l0_cnn::{
            L0Activation, L0ResidualMode, reference_conv2d_l0_f64, reference_dwconv3x3_f64,
        },
    };

    // 1. laminar_conv2d_nchw_f32 vs reference_conv2d_l0_f64 (Identity, ReLU, SiLU; stride 1 & 2)
    for (k, s, p, act_mode, l0_act) in [
        (3usize, 1usize, 1usize, 0u32, L0Activation::Identity),
        (3, 1, 1, 1, L0Activation::ReLU),
        (3, 2, 1, 2, L0Activation::SiLU),
        (1, 1, 0, 1, L0Activation::ReLU),
    ] {
        let (c_in, c_out, h_in, w_in) = (4usize, 6usize, 7usize, 9usize);
        let h_out = (h_in + 2 * p - k) / s + 1;
        let w_out = (w_in + 2 * p - k) / s + 1;
        let total_out = c_out * h_out * w_out;
        let input: Vec<f32> = (0..c_in * h_in * w_in)
            .map(|i| ((i as f32) * 0.13 + 0.2).sin() * 1.5)
            .collect();
        let weight: Vec<f32> = (0..c_out * c_in * k * k)
            .map(|i| ((i as f32) * 0.19 - 0.3).cos() * 0.6)
            .collect();
        let bias: Vec<f32> = (0..c_out)
            .map(|i| ((i as f32) * 0.31).sin() * 0.25)
            .collect();

        let expected = reference_conv2d_l0_f64(
            &input,
            &weight,
            &bias,
            None,
            c_in,
            c_out,
            h_in,
            w_in,
            k,
            s,
            p,
            l0_act,
            L0ResidualMode::None,
        )
        .unwrap();

        let mut in_b = f32_bytes(&input);
        let mut w_b = f32_bytes(&weight);
        let mut b_b = f32_bytes(&bias);
        let mut out_b = vec![0u8; total_out * 4];
        let scalars = [
            EvalScalar::U32(total_out as u32),
            EvalScalar::U32(c_in as u32),
            EvalScalar::U32(h_in as u32),
            EvalScalar::U32(w_in as u32),
            EvalScalar::U32(c_out as u32),
            EvalScalar::U32(h_out as u32),
            EvalScalar::U32(w_out as u32),
            EvalScalar::U32(k as u32),
            EvalScalar::U32(k as u32),
            EvalScalar::U32(s as u32),
            EvalScalar::U32(s as u32),
            EvalScalar::U32(p as u32),
            EvalScalar::U32(p as u32),
            EvalScalar::U32(act_mode),
        ];
        eval_canonical_block_ir(
            "laminar_conv2d_nchw_f32",
            &mut [&mut in_b, &mut w_b, &mut b_b, &mut out_b],
            &scalars,
            EvalPrecision::F32,
        )
        .unwrap();
        let got = bytes_to_f32(&out_b);
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(&a, &b)| f64::from((a - b).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-5,
            "conv2d (k={k}, s={s}, p={p}, act={act_mode}) max_err={max_err:.3e} >= 1e-5"
        );
    }

    // 2. laminar_dwconv2d_nchw_f32 vs reference_dwconv3x3_f64 (Identity, ReLU, SiLU)
    for (act_mode, l0_act) in [
        (0u32, L0Activation::Identity),
        (1, L0Activation::ReLU),
        (2, L0Activation::SiLU),
    ] {
        let (channels, h, w) = (8usize, 7usize, 9usize);
        let total_out = channels * h * w;
        let input: Vec<f32> = (0..total_out)
            .map(|i| ((i as f32) * 0.11).sin() * 1.4)
            .collect();
        let weight: Vec<f32> = (0..channels * 9)
            .map(|i| ((i as f32) * 0.23).cos() * 0.7)
            .collect();
        let bias: Vec<f32> = (0..channels)
            .map(|i| ((i as f32) * 0.37).sin() * 0.2)
            .collect();

        let expected = reference_dwconv3x3_f64(
            &input,
            &weight,
            &bias,
            None,
            channels,
            h,
            w,
            l0_act,
            L0ResidualMode::None,
        )
        .unwrap();

        let mut in_b = f32_bytes(&input);
        let mut w_b = f32_bytes(&weight);
        let mut b_b = f32_bytes(&bias);
        let mut out_b = vec![0u8; total_out * 4];
        let scalars = [
            EvalScalar::U32(total_out as u32),
            EvalScalar::U32(channels as u32),
            EvalScalar::U32(h as u32),
            EvalScalar::U32(w as u32),
            EvalScalar::U32(h as u32),
            EvalScalar::U32(w as u32),
            EvalScalar::U32(3),
            EvalScalar::U32(3),
            EvalScalar::U32(1),
            EvalScalar::U32(1),
            EvalScalar::U32(1),
            EvalScalar::U32(1),
            EvalScalar::U32(act_mode),
        ];
        eval_canonical_block_ir(
            "laminar_dwconv2d_nchw_f32",
            &mut [&mut in_b, &mut w_b, &mut b_b, &mut out_b],
            &scalars,
            EvalPrecision::F32,
        )
        .unwrap();
        let got = bytes_to_f32(&out_b);
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(&a, &b)| f64::from((a - b).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-5,
            "dwconv2d (act={act_mode}) max_err={max_err:.3e} >= 1e-5"
        );
    }

    // 3. laminar_bilinear_resize_add_nchw_f32 vs reference_bilinear_upsample_add_f64
    {
        let (batch, channels, h_in, w_in) = (2usize, 4usize, 5usize, 7usize);
        let (h_out, w_out) = (h_in * 2, w_in * 2);
        let total_out = batch * channels * h_out * w_out;
        let low: Vec<f32> = (0..batch * channels * h_in * w_in)
            .map(|i| ((i as f32) * 0.17).sin() * 2.0)
            .collect();
        let lateral: Vec<f32> = (0..total_out)
            .map(|i| ((i as f32) * 0.09 + 0.5).cos() * 0.8)
            .collect();
        let expected =
            reference_bilinear_upsample_add_f64(&low, &lateral, batch, channels, h_in, w_in)
                .unwrap();

        let mut low_b = f32_bytes(&low);
        let mut lat_b = f32_bytes(&lateral);
        let mut out_b = vec![0u8; total_out * 4];
        let scalars = [
            EvalScalar::U32(total_out as u32),
            EvalScalar::U32(h_in as u32),
            EvalScalar::U32(w_in as u32),
            EvalScalar::U32(h_out as u32),
            EvalScalar::U32(w_out as u32),
            EvalScalar::U32(1),
            EvalScalar::U32(0),
        ];
        eval_canonical_block_ir(
            "laminar_bilinear_resize_add_nchw_f32",
            &mut [&mut low_b, &mut lat_b, &mut out_b],
            &scalars,
            EvalPrecision::F32,
        )
        .unwrap();
        let got = bytes_to_f32(&out_b);
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(&a, &b)| f64::from((a - b).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-5,
            "bilinear_resize_add max_err={max_err:.3e} >= 1e-5"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies bitwise operators, signed/unsigned shifts, round_to(bf16/f16), and minimal schedule across all backends."
)]
fn bitwise_ops_round_to_and_minimal_schedule_roundtrip_and_eval_exactly() {
    let bit_lam = r"
kernel custom_bitops_u32(
act a: u32,
act b: u32,
out y: u32,
param n: u32,
) {
map idx in 0..n {
    let av = a[idx];
    let bv = b[idx];
    let low = av & 255 | (bv & 15) << 8;
    let xored = low ^ bv >> 4;
    if idx & 3 == 0 {
        y[idx] = xored ^ 170;
    } else {
        y[idx] = xored;
    }
}

schedule {
    threads: 128,
}
}
";
    let prog = parse_lam_single(bit_lam).expect("parse custom_bitops_u32");
    let formatted = format_program(&prog);
    assert!(
        formatted.contains("schedule {\n        threads: 128,\n    }"),
        "minimal schedule must format without boilerplate:\n{formatted}"
    );
    assert!(
        !formatted.contains("split_k:") && !formatted.contains("mma:"),
        "minimal schedule must omit default fields:\n{formatted}"
    );
    let reparsed = parse_lam_single(&formatted).expect("reparse custom_bitops_u32");
    assert_eq!(prog, reparsed);

    let (bk, report) = try_lower_to_block_ir(&prog)
        .expect("lower bitops")
        .expect("verify bitops");
    assert_eq!(report.verified_backends.len(), 4);

    let mut cu = String::new();
    emit_block_kernel_cuda(&mut cu, &bk, false, false);
    let mut msl = String::new();
    emit_block_kernel_metal(&mut msl, &bk);
    let mut glsl = String::new();
    emit_block_kernel_vulkan(&mut glsl, &bk);
    let keel = emit_block_kernel_keel(&bk, &report);
    assert!(keel.contains("and ") && keel.contains("xor ") && keel.contains("ushr "));
    assert!(verify_lowered_source(LoweredBackend::Cuda, "custom_bitops_u32", &cu).passed);
    assert!(verify_lowered_source(LoweredBackend::Metal, "custom_bitops_u32", &msl).passed);
    assert!(verify_lowered_source(LoweredBackend::Vulkan, "custom_bitops_u32", &glsl).passed);

    let n = 64u32;
    let a_vals: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let b_vals: Vec<u32> = (0..n)
        .map(|i| i.wrapping_mul(2_246_822_519) ^ 0x55AA)
        .collect();
    let mut a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut y_bytes = vec![0u8; (n as usize) * 4];
    eval_block_ir(
        &bk,
        &mut [&mut a_bytes, &mut b_bytes, &mut y_bytes],
        &[EvalScalar::U32(n)],
        [1, 1, 1],
        [128, 1, 1],
        EvalPrecision::F32,
    )
    .expect("eval bitops u32");
    for i in 0..n as usize {
        let av = a_vals[i];
        let bv = b_vals[i];
        let low = (av & 0xff) | ((bv & 0x0f) << 8);
        let mut xored = low ^ (bv >> 4);
        if i.is_multiple_of(4) {
            xored ^= 0xaa;
        }
        let got = u32::from_le_bytes(y_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        assert_eq!(got, xored, "bitops mismatch at {i}");
    }

    // Signed arithmetic right shift (`i32 >> u32`) must preserve sign bit across Keel & eval_block_ir.
    let sshift_lam = r"
kernel custom_signed_shr(
act x: i32,
out y: i32,
param n: u32,
) {
map idx in 0..n {
    y[idx] = x[idx] >> 2;
}
}
";
    let sp = parse_lam_single(sshift_lam).expect("parse signed shr");
    let (sbk, srep) = try_lower_to_block_ir(&sp).unwrap().unwrap();
    let skeel = emit_block_kernel_keel(&sbk, &srep);
    assert!(
        skeel.contains("sshr "),
        "signed i32 >> 2 must emit arithmetic sshr in Keel:\n{skeel}"
    );
    let in_i32: [i32; 4] = [-16, -1, 16, -100];
    let mut signed_in: Vec<u8> = in_i32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut signed_out = vec![0u8; 16];
    eval_block_ir(
        &sbk,
        &mut [&mut signed_in, &mut signed_out],
        &[EvalScalar::U32(4)],
        [1, 1, 1],
        [256, 1, 1],
        EvalPrecision::F32,
    )
    .unwrap();
    for (i, &xv) in in_i32.iter().enumerate() {
        let got = i32::from_le_bytes(signed_out[i * 4..(i + 1) * 4].try_into().unwrap());
        assert_eq!(got, xv >> 2, "signed shr mismatch at {i}");
    }

    // Reject bitwise op on float operands.
    let bad_float_bit = r"
kernel bad_float_bit(act x: f32, out y: f32, param n: u32) {
map idx in 0..n {
    y[idx] = x[idx] & 1;
}
}
";
    let bad_p = parse_lam_single(bad_float_bit).expect("parse bad_float_bit");
    let err = try_lower_to_block_ir(&bad_p)
        .unwrap()
        .expect_err("float bitwise op must fail lowering");
    assert!(err.to_string().contains("integer operands"), "{err}");

    // `round_to(bf16, ...)` and `round_to(f16, ...)` round-trip, emit, and match exact codec rounding.
    let round_lam = r"
kernel custom_round_to_f32(
act x: f32,
out y_bf16: f32,
out y_f16: f32,
param n: u32,
) {
map idx in 0..n {
    let v = x[idx];
    y_bf16[idx] = round_to(bf16, v);
    y_f16[idx] = round_to(f16, v);
}
}
";
    let rp = parse_lam_single(round_lam).expect("parse round_to");
    let rfmt = format_program(&rp);
    assert_eq!(rp, parse_lam_single(&rfmt).expect("reparse round_to"));
    let (rbk, rrep) = try_lower_to_block_ir(&rp).unwrap().unwrap();
    let mut r_cu = String::new();
    emit_block_kernel_cuda(&mut r_cu, &rbk, false, false);
    assert!(verify_lowered_source(LoweredBackend::Cuda, "custom_round_to_f32", &r_cu).passed);
    let mut r_msl = String::new();
    emit_block_kernel_metal(&mut r_msl, &rbk);
    assert!(verify_lowered_source(LoweredBackend::Metal, "custom_round_to_f32", &r_msl).passed);
    let mut r_vk = String::new();
    emit_block_kernel_vulkan(&mut r_vk, &rbk);
    assert!(verify_lowered_source(LoweredBackend::Vulkan, "custom_round_to_f32", &r_vk).passed);
    let _ = emit_block_kernel_keel(&rbk, &rrep);

    let xs: [f32; 4] = [1.234_567_9, -0.333_333_34, 42.125, 0.000_123_456];
    let mut x_bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut bf16_buf = vec![0u8; 16];
    let mut half_buf = vec![0u8; 16];
    eval_block_ir(
        &rbk,
        &mut [&mut x_bytes, &mut bf16_buf, &mut half_buf],
        &[EvalScalar::U32(4)],
        [1, 1, 1],
        [256, 1, 1],
        EvalPrecision::F32,
    )
    .unwrap();
    for (i, &xv) in xs.iter().enumerate() {
        let got_bf = f32::from_le_bytes(bf16_buf[i * 4..(i + 1) * 4].try_into().unwrap());
        let got_f16 = f32::from_le_bytes(half_buf[i * 4..(i + 1) * 4].try_into().unwrap());
        let exp_bf = bf16_to_f64(f64_to_bf16(f64::from(xv))) as f32;
        let exp_f16 = f16_to_f64(f64_to_f16(f64::from(xv))) as f32;
        assert_eq!(got_bf.to_bits(), exp_bf.to_bits(), "round_to(bf16) at {i}");
        assert_eq!(got_f16.to_bits(), exp_f16.to_bits(), "round_to(f16) at {i}");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies migrated laminar_post_norm_add_rmsnorm_bf16 against an independent f64 oracle for do_next=0/1 and stale-def rejection."
)]
fn post_norm_add_rmsnorm_bf16_scalar_kernel_matches_independent_f64_oracle() {
    let prog = crate::dsl::canonical_core_programs()
        .into_iter()
        .find(|k| k.name == "laminar_post_norm_add_rmsnorm_bf16")
        .expect("canonical laminar_post_norm_add_rmsnorm_bf16");
    assert!(
        matches!(prog.body, KernelBody::ScalarKernel(_)),
        "laminar_post_norm_add_rmsnorm_bf16 should be a pure .lam ScalarKernel"
    );
    let (bk, report) = try_lower_to_block_ir(&prog).unwrap().unwrap();
    assert_eq!(report.verified_backends.len(), 4);
    let mut cu = String::new();
    emit_block_kernel_cuda(&mut cu, &bk, false, false);
    assert!(
        verify_lowered_source(
            LoweredBackend::Cuda,
            "laminar_post_norm_add_rmsnorm_bf16",
            &cu
        )
        .passed
    );
    let mut msl = String::new();
    emit_block_kernel_metal(&mut msl, &bk);
    assert!(
        verify_lowered_source(
            LoweredBackend::Metal,
            "laminar_post_norm_add_rmsnorm_bf16",
            &msl
        )
        .passed
    );
    let mut vk = String::new();
    emit_block_kernel_vulkan(&mut vk, &bk);
    assert!(
        verify_lowered_source(
            LoweredBackend::Vulkan,
            "laminar_post_norm_add_rmsnorm_bf16",
            &vk
        )
        .passed
    );
    let _ = emit_block_kernel_keel(&bk, &report);

    let (rows, dim) = (3usize, 130usize);
    let (post_eps, next_eps) = (1e-6_f32, 1e-5_f32);
    let mk_bf16 = |n: usize, seed: f64| -> Vec<u16> {
        (0..n)
            .map(|i| f64_to_bf16(((i as f64) * 0.13 + seed).sin() * 1.25))
            .collect()
    };

    let init_res = mk_bf16(rows * dim, 1.0);
    let sub_out = mk_bf16(rows * dim, 2.0);
    let w_post = mk_bf16(dim, 3.0);
    let w_next = mk_bf16(dim, 4.0);

    for do_next in [0u32, 1u32] {
        // Independent mathematical f64 reference (no circular call to BlockIr).
        let mut exp_res = init_res.clone();
        let sentinel = 0x3F80_u16;
        let mut exp_out = vec![sentinel; rows * dim];
        for r in 0..rows {
            let ss_post: f64 = (0..dim)
                .map(|c| {
                    let v = bf16_to_f64(sub_out[r * dim + c]);
                    v * v
                })
                .sum();
            let inv_post = 1.0 / (ss_post / (dim as f64) + f64::from(post_eps)).sqrt();
            let mut ss_next = 0.0_f64;
            for c in 0..dim {
                let sr = bf16_to_f64(sub_out[r * dim + c]);
                let wp = bf16_to_f64(w_post[c]);
                let post = bf16_to_f64(f64_to_bf16(sr * inv_post * (1.0 + wp)));
                let r_new_u16 = f64_to_bf16(bf16_to_f64(exp_res[r * dim + c]) + post);
                exp_res[r * dim + c] = r_new_u16;
                let rv = bf16_to_f64(r_new_u16);
                ss_next += rv * rv;
            }
            if do_next != 0 {
                let inv_next = 1.0 / (ss_next / (dim as f64) + f64::from(next_eps)).sqrt();
                for c in 0..dim {
                    let rv = bf16_to_f64(exp_res[r * dim + c]);
                    let wn = bf16_to_f64(w_next[c]);
                    exp_out[r * dim + c] = f64_to_bf16(rv * inv_next * (1.0 + wn));
                }
            }
        }

        let mut rb = bf16_bytes(&init_res);
        let mut sb = bf16_bytes(&sub_out);
        let mut wpb = bf16_bytes(&w_post);
        let mut wnb = bf16_bytes(&w_next);
        let mut ob = bf16_bytes(&vec![sentinel; rows * dim]);
        eval_block_ir(
            &bk,
            &mut [&mut rb, &mut sb, &mut wpb, &mut wnb, &mut ob],
            &[
                EvalScalar::F32(post_eps),
                EvalScalar::F32(next_eps),
                EvalScalar::U32(dim as u32),
                EvalScalar::U32(rows as u32),
                EvalScalar::U32(do_next),
            ],
            [rows as u32, 1, 1],
            [256, 1, 1],
            EvalPrecision::F32,
        )
        .expect("eval post_norm_add_rmsnorm_bf16");

        let got_res = bytes_to_u16(&rb);
        let got_out = bytes_to_u16(&ob);
        let res_err = got_res
            .iter()
            .zip(&exp_res)
            .map(|(&a, &b)| (bf16_to_f64(a) - bf16_to_f64(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(res_err < 2e-2, "do_next={do_next} res_err={res_err}");
        if do_next == 0 {
            assert_eq!(
                got_out, exp_out,
                "out_normed must remain untouched when do_next=0"
            );
        } else {
            let out_err = got_out
                .iter()
                .zip(&exp_out)
                .map(|(&a, &b)| (bf16_to_f64(a) - bf16_to_f64(b)).abs())
                .fold(0.0_f64, f64::max);
            assert!(out_err < 2e-2, "do_next=1 out_err={out_err}");
        }
    }

    // Verify stale `col_def` after buffer mutation is rejected instead of silently re-reading.
    let stale_lam = r"
kernel bad_stale_col_def(
state buf: f32,
out y: f32,
param rows: u32,
param cols: u32,
) {
reduce_rows r in 0..rows, c in 0..cols {
    let v = buf[r, c] + 1.0;
    buf[r, c] = v;
    let s = sum(v);
    y[r, c] = v / s;
}
}
";
    let sp = parse_lam_single(stale_lam).expect("parse stale_lam");
    let err = try_lower_to_block_ir(&sp)
        .unwrap()
        .expect_err("referencing stale col_def after store must fail");
    assert!(
        err.to_string().contains("mutated by an earlier pass"),
        "{err}"
    );
}
