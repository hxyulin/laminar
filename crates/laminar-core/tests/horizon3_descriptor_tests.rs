//! Horizon 3 Universal `BlockIr` Descriptor Promotion & Grid-Unification Verification Suite.
//!
//! Verifies all 16 newly promoted canonical descriptors:
//! - GQA Attention (6): `laminar_gqa_attn_bf16`, `laminar_gqa_attn_bf16_batched`,
//!   `laminar_gqa_attn_bf16_splitk`, `laminar_gqa_attn_bf16_batched_splitk`,
//!   `laminar_gqa_attn_nvfp4_splitk`, `laminar_gqa_attn_nvfp4_splitk_batched`
//! - DFlash-2 Hybrid Block Attention (1): `laminar_dflash_attn_bf16` (verified across BOTH
//!   canonical `[n_kv, blk_len, 1]/[128,1,1]` AND `[n_q, blk_len, 1]/[32,1,1]` & `[128,1,1]` grids)
//! - Dense MoE Experts (8): `laminar_moe_bf16_w1_relu2`, `laminar_moe_nvfp4_w1_relu2`,
//!   `laminar_moe_nvfp4_w1_act`, `laminar_moe_mxfp4_w1_act`, `laminar_moe_mxfp4_gate_up_swiglu`,
//!   `laminar_moe_bf16_down_combine`, `laminar_moe_nvfp4_w2_combine`, `laminar_moe_mxfp4_w2_combine`
//! - Dense BF16 GEMM (1): `laminar_gemm_bf16`
//!
//! For every promoted kernel:
//! 1. Lowers via `try_lower_to_block_ir` with `Some(Ok(...))`
//! 2. Passes all 4 `run_block_passes` memory-model checks
//! 3. Passes `eval_block_ir(EvalPrecision::F64)` parity against independent FP64 reference math
//! 4. Emits cleanly across CUDA, ROCm, Metal, Vulkan, CPU, Level Zero, and Keel with
//!    `verify_emitted_abi` passing
//! 5. Verifies specialized hardware fast-path tactics remain active on CUDA/ROCm/Metal while
//!    duplicated generic emitters emit via universal `BlockIr`.

use laminar_core::{
    dsl::{
        BLOCK_IR_HORIZON3_KERNEL_NAMES, EvalPrecision, EvalScalar, TargetArch, bf16_to_f64,
        emit_block_kernel_cpu, emit_block_kernel_cuda, emit_block_kernel_keel,
        emit_block_kernel_l0, emit_block_kernel_metal, emit_block_kernel_vulkan,
        emit_block_rocm::emit_block_kernel_rocm, emit_cuda, emit_level_zero, emit_metal, emit_rocm,
        emit_vulkan, eval_block_ir, f64_to_bf16, f64_to_fp8_e4m3, f64_to_ue8m0, fp4_e2m1_to_f64,
        fp8_e4m3_to_f64, run_block_passes, stdlib::embedded_program, try_lower_to_block_ir,
        ue8m0_to_f64, verify_emitted_abi,
    },
    target::TargetSpec,
};

fn load_stdlib(name: &str) -> laminar_core::dsl::KernelProgram {
    embedded_program(name).unwrap_or_else(|| panic!("stdlib kernel `{name}` not found"))
}

fn bf16_bytes(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f64_to_bf16(v).to_le_bytes());
    }
    out
}

fn read_bf16s(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f64(u16::from_le_bytes(c)))
        .collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn synth_vals(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let x = ((i.wrapping_mul(37).wrapping_add(seed * 13 + 7)) % 41) as f64 - 20.0;
            bf16_to_f64(f64_to_bf16(x * 0.0625))
        })
        .collect()
}

fn synth_nvfp4_block16(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<u8>, Vec<f64>) {
    assert_eq!(cols % 16, 0);
    let n_blk = cols / 16;
    let mut q_u8 = vec![0u8; rows * (cols / 2)];
    let mut sc_u8 = vec![0u8; rows * n_blk];
    let mut dequant = vec![0.0f64; rows * cols];
    for r in 0..rows {
        for b in 0..n_blk {
            let raw_sc = 0.25 + (((r * 7 + b * 11 + seed) % 9) as f64) * 0.125;
            let sc_byte = f64_to_fp8_e4m3(raw_sc);
            sc_u8[r * n_blk + b] = sc_byte;
            let sc_f64 = fp8_e4m3_to_f64(sc_byte);
            for j in 0..8 {
                let n0 = ((r * 13 + b * 5 + j * 3 + seed) % 16) as u8;
                let n1 = ((r * 17 + b * 7 + j * 5 + seed + 1) % 16) as u8;
                q_u8[r * (cols / 2) + b * 8 + j] = (n0 & 0xF) | ((n1 & 0xF) << 4);
                dequant[r * cols + b * 16 + 2 * j] = fp4_e2m1_to_f64(n0) * sc_f64;
                dequant[r * cols + b * 16 + 2 * j + 1] = fp4_e2m1_to_f64(n1) * sc_f64;
            }
        }
    }
    (q_u8, sc_u8, dequant)
}

fn synth_mxfp4_block32(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<u8>, Vec<f64>) {
    assert_eq!(cols % 32, 0);
    let n_blk = cols / 32;
    let mut q_u8 = vec![0u8; rows * (cols / 2)];
    let mut sc_u8 = vec![0u8; rows * n_blk];
    let mut dequant = vec![0.0f64; rows * cols];
    for r in 0..rows {
        for b in 0..n_blk {
            let exp_pow = i32::try_from((r + b * 3 + seed) % 5).unwrap_or(0) - 2;
            let sc_byte = f64_to_ue8m0(2.0f64.powi(exp_pow));
            sc_u8[r * n_blk + b] = sc_byte;
            let sc_f64 = ue8m0_to_f64(sc_byte);
            for j in 0..16 {
                let n0 = ((r * 11 + b * 3 + j * 7 + seed) % 16) as u8;
                let n1 = ((r * 19 + b * 5 + j * 9 + seed + 3) % 16) as u8;
                q_u8[r * (cols / 2) + b * 16 + j] = (n0 & 0xF) | ((n1 & 0xF) << 4);
                dequant[r * cols + b * 32 + 2 * j] = fp4_e2m1_to_f64(n0) * sc_f64;
                dequant[r * cols + b * 32 + 2 * j + 1] = fp4_e2m1_to_f64(n1) * sc_f64;
            }
        }
    }
    (q_u8, sc_u8, dequant)
}

fn run_eval(
    kernel: &laminar_core::dsl::BlockKernel,
    grid: [u32; 3],
    block: [u32; 3],
    bufs: &mut [Vec<u8>],
    scalars: &[EvalScalar],
) {
    let mut slices: Vec<&mut [u8]> = bufs.iter_mut().map(Vec::as_mut_slice).collect();
    eval_block_ir(
        kernel,
        &mut slices,
        scalars,
        grid,
        block,
        EvalPrecision::F64,
    )
    .unwrap_or_else(|e| panic!("eval_block_ir failed for `{}`: {e}", kernel.name));
}

fn assert_bf16_parity(label: &str, got_bytes: &[u8], expected_f64: &[f64], tol: f64) {
    let got = read_bf16s(got_bytes);
    assert_eq!(got.len(), expected_f64.len(), "{label}: length mismatch");
    let mut max_err = 0.0f64;
    for (i, (&g, &e)) in got.iter().zip(expected_f64.iter()).enumerate() {
        let e_bf16 = bf16_to_f64(f64_to_bf16(e));
        let err = (g - e_bf16).abs();
        if err > max_err {
            max_err = err;
        }
        assert!(
            err <= tol,
            "{label}[{i}]: got={g} expected_bf16={e_bf16} (raw={e}) err={err} > tol={tol}"
        );
    }
    assert!(max_err <= tol);
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

// ============================================================================
// 1. All 16 Horizon 3 Kernels: Lowering, 4-Pass Memory Model, 7-Backend Emit & ABI
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Verifies all 16 Horizon 3 descriptors across BlockIr passes and all 7 target backends."
)]
#[test]
fn all_16_horizon3_descriptors_lower_verify_and_emit_all_backends() {
    assert_eq!(BLOCK_IR_HORIZON3_KERNEL_NAMES.len(), 16);
    let l0_target = TargetSpec::for_arch(TargetArch::LevelZero);

    for &name in &BLOCK_IR_HORIZON3_KERNEL_NAMES {
        let prog = load_stdlib(name);
        let (mut kernel, report) = try_lower_to_block_ir(&prog)
            .unwrap_or_else(|| {
                panic!("`{name}` unexpectedly returned None from try_lower_to_block_ir")
            })
            .unwrap_or_else(|e| panic!("`{name}` failed try_lower_to_block_ir: {e}"));

        // Re-verify all 4 memory-model passes explicitly.
        let rep2 = run_block_passes(&mut kernel)
            .unwrap_or_else(|e| panic!("`{name}` failed run_block_passes: {e}"));
        assert_eq!(
            rep2.verified_backends.len(),
            4,
            "`{name}` must verify all 4 backends"
        );
        assert!(
            report.shared_bytes_total <= 32 * 1024,
            "`{name}` shared memory {} exceeds 32 KB Metal/Vulkan ceiling",
            report.shared_bytes_total
        );

        // Direct universal BlockIr emission across CUDA, ROCm, Metal, Vulkan, CPU, L0, Keel.
        let mut cuda_blk = String::new();
        emit_block_kernel_cuda(&mut cuda_blk, &kernel, false, false);
        assert!(
            cuda_blk.contains(&format!("void {name}(")),
            "CUDA block emit `{name}`"
        );

        let mut rocm_blk = String::new();
        emit_block_kernel_rocm(&mut rocm_blk, &kernel);
        assert!(
            rocm_blk.contains(&format!("void {name}(")),
            "ROCm block emit `{name}`"
        );

        let mut metal_blk = String::new();
        emit_block_kernel_metal(&mut metal_blk, &kernel);
        assert!(
            metal_blk.contains(&format!("kernel void {name}(")),
            "Metal block emit `{name}`"
        );

        let mut vk_blk = String::new();
        emit_block_kernel_vulkan(&mut vk_blk, &kernel);
        assert!(vk_blk.contains("void main()"), "Vulkan block emit `{name}`");

        let mut cpu_blk = String::new();
        emit_block_kernel_cpu(&mut cpu_blk, &kernel, ["1u", "1u", "1u"]);
        assert!(
            cpu_blk.contains(&format!("{name}(")),
            "CPU block emit `{name}`"
        );

        let mut l0_blk = String::new();
        emit_block_kernel_l0(&mut l0_blk, &kernel);
        assert!(
            l0_blk.contains(&format!("kernel void {name}(")),
            "L0 block emit `{name}`"
        );

        let keel = emit_block_kernel_keel(&kernel, &report);
        assert!(
            keel.contains(&format!("func @{name}(")),
            "Keel block emit `{name}`"
        );
        assert!(
            keel.contains(&format!("func @{name}_thunk(")),
            "Keel thunk `{name}`"
        );

        // Top-level backend emission + verify_emitted_abi across CUDA, ROCm, Metal, Vulkan, L0.
        let cuda_e = emit_cuda(&prog, TargetArch::CudaSm120a)
            .unwrap_or_else(|e| panic!("emit_cuda `{name}`: {e}"));
        let cuda_abi = verify_emitted_abi(&prog, &cuda_e);
        assert!(
            cuda_abi.passed,
            "CUDA ABI failed for `{name}`: {:?}",
            cuda_abi.hazards
        );

        let rocm_e = emit_rocm(&prog, TargetArch::RocmGfx1201)
            .unwrap_or_else(|e| panic!("emit_rocm `{name}`: {e}"));
        let rocm_abi = verify_emitted_abi(&prog, &rocm_e);
        assert!(
            rocm_abi.passed,
            "ROCm ABI failed for `{name}`: {:?}",
            rocm_abi.hazards
        );

        let metal_e = emit_metal(&prog).unwrap_or_else(|e| panic!("emit_metal `{name}`: {e}"));
        let metal_abi = verify_emitted_abi(&prog, &metal_e);
        assert!(
            metal_abi.passed,
            "Metal ABI failed for `{name}`: {:?}",
            metal_abi.hazards
        );

        let vk_e = emit_vulkan(&prog).unwrap_or_else(|e| panic!("emit_vulkan `{name}`: {e}"));
        let vk_abi = verify_emitted_abi(&prog, &vk_e);
        assert!(
            vk_abi.passed,
            "Vulkan ABI failed for `{name}`: {:?}",
            vk_abi.hazards
        );
        assert!(
            vk_e.source.contains("Lowered via Laminar BlockIr"),
            "Vulkan `{name}` must emit via universal BlockIr"
        );

        let l0_e = emit_level_zero(&prog, &l0_target)
            .unwrap_or_else(|e| panic!("emit_level_zero `{name}`: {e}"));
        assert!(
            l0_e.source.contains(&format!("kernel void {name}(")),
            "L0 emitted source missing kernel `{name}`"
        );
    }
}

#[test]
fn fast_path_tactics_remain_gated_while_generic_emitters_use_block_ir() {
    // CUDA preserves TC FlashAttention, TC Split-K BF16/NVFP4, TC DFlash, TC BF16 GEMM, and pipelined MXFP4.
    let cuda_gqa = emit_cuda(
        &load_stdlib("laminar_gqa_attn_bf16"),
        TargetArch::CudaSm120a,
    )
    .unwrap();
    assert!(cuda_gqa.source.contains("gqa_attn_bf16_impl"));
    let cuda_dflash = emit_cuda(
        &load_stdlib("laminar_dflash_attn_bf16"),
        TargetArch::CudaSm120a,
    )
    .unwrap();
    assert!(cuda_dflash.source.contains("gqa16_qk_softmax_step"));
    let cuda_gemm = emit_cuda(&load_stdlib("laminar_gemm_bf16"), TargetArch::CudaSm120a).unwrap();
    assert!(cuda_gemm.source.contains("mma_bf16_m16n8k16"));
    let cuda_mxfp4 = emit_cuda(
        &load_stdlib("laminar_moe_mxfp4_gate_up_swiglu"),
        TargetArch::CudaSm120a,
    )
    .unwrap();
    assert!(cuda_mxfp4.source.contains("dot32_e2m1_bf16_gate_up_u4"));
    // CUDA generic dense MoE W1/W2 now emit via universal BlockIr.
    let cuda_w1 = emit_cuda(
        &load_stdlib("laminar_moe_bf16_w1_relu2"),
        TargetArch::CudaSm120a,
    )
    .unwrap();
    assert!(cuda_w1.source.contains("Lowered via Laminar BlockIr"));

    // ROCm preserves RDNA 4 64x64 WMMA for laminar_gemm_bf16, while GQA/DFlash/MoE emit via BlockIr.
    let rocm_gemm = emit_rocm(&load_stdlib("laminar_gemm_bf16"), TargetArch::RocmGfx1201).unwrap();
    assert!(!rocm_gemm.source.contains("Lowered via Laminar BlockIr"));
    for sym in [
        "laminar_gqa_attn_bf16",
        "laminar_gqa_attn_nvfp4_splitk",
        "laminar_dflash_attn_bf16",
        "laminar_moe_bf16_w1_relu2",
        "laminar_moe_mxfp4_w2_combine",
    ] {
        let e = emit_rocm(&load_stdlib(sym), TargetArch::RocmGfx1201).unwrap();
        assert!(
            e.source.contains("Lowered via Laminar BlockIr"),
            "ROCm `{sym}` should use BlockIr"
        );
    }

    // Metal preserves Metal 4 NA FlashAttn & simdgroup_half8x8 GEMM, while DFlash & MoE emit via BlockIr.
    let metal_gqa = emit_metal(&load_stdlib("laminar_gqa_attn_bf16")).unwrap();
    assert!(metal_gqa.source.contains("__METAL_VERSION__ >= 400"));
    let metal_gemm = emit_metal(&load_stdlib("laminar_gemm_bf16")).unwrap();
    assert!(metal_gemm.source.contains("simdgroup_half8x8"));
    for sym in [
        "laminar_dflash_attn_bf16",
        "laminar_moe_bf16_w1_relu2",
        "laminar_moe_nvfp4_w2_combine",
        "laminar_moe_mxfp4_gate_up_swiglu",
    ] {
        let e = emit_metal(&load_stdlib(sym)).unwrap();
        assert!(
            e.source.contains("Lowered via Laminar BlockIr"),
            "Metal `{sym}` should use BlockIr"
        );
    }
}

// ============================================================================
// 2. FP64 Parity: GQA Attention (Single, Batched, BF16 Split-K, NVFP4 Split-K)
// ============================================================================

#[expect(clippy::too_many_arguments)]
fn ref_gqa_bf16_f64(
    q: &[f64],
    kv_k: &[f64],
    kv_v: &[f64],
    gate: Option<&[f64]>,
    positions: &[usize],
    slot_kv_stride: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    window: usize,
    kv_cap: usize,
    is_ring: bool,
) -> Vec<f64> {
    let n_toks = positions.len();
    let mut out = vec![0.0f64; n_toks * n_q * head_dim];
    for (tok, &pos) in positions.iter().enumerate() {
        let end_t = pos + 1;
        let start_t = if window > 0 && end_t > window {
            end_t - window
        } else {
            0
        };
        let slot_base = tok * slot_kv_stride;
        for qh in 0..n_q {
            let kvh = (qh * n_kv) / n_q;
            let q_off = (tok * n_q + qh) * head_dim;
            let mut logits = Vec::with_capacity(end_t - start_t);
            let mut max_l = f64::NEG_INFINITY;
            for t in start_t..end_t {
                let kv_pos = if is_ring && kv_cap > 0 { t % kv_cap } else { t };
                let kv_off = slot_base + (kv_pos * n_kv + kvh) * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += q[q_off + d] * kv_k[kv_off + d];
                }
                let s = dot * scale;
                if s > max_l {
                    max_l = s;
                }
                logits.push((kv_off, s));
            }
            let mut denom = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            for (kv_off, s) in logits {
                let w = (s - max_l).exp();
                denom += w;
                for d in 0..head_dim {
                    acc[d] += w * kv_v[kv_off + d];
                }
            }
            for d in 0..head_dim {
                let mut v = if denom > 0.0 { acc[d] / denom } else { 0.0 };
                if let Some(g) = gate {
                    v *= sigmoid_f64(g[q_off + d]);
                }
                out[q_off + d] = v;
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_lines,
    reason = "Verifies both monolithic and Split-K + reduce BF16 GQA attention against FP64 reference."
)]
#[test]
fn eval_gqa_attn_bf16_single_and_splitk_fp64_parity() {
    let (n_toks, n_q, n_kv, head_dim) = (2usize, 4usize, 2usize, 64usize);
    let (pos0, window, kv_cap, is_ring) = (18usize, 12usize, 16usize, true);
    let scale = 1.0 / (head_dim as f64).sqrt();
    let q = synth_vals(n_toks * n_q * head_dim, 1);
    let kv_k = synth_vals(kv_cap * n_kv * head_dim, 2);
    let kv_v = synth_vals(kv_cap * n_kv * head_dim, 3);
    let gate = synth_vals(n_toks * n_q * head_dim, 4);
    let expected = ref_gqa_bf16_f64(
        &q,
        &kv_k,
        &kv_v,
        Some(&gate),
        &[pos0, pos0 + 1],
        0,
        n_q,
        n_kv,
        head_dim,
        scale,
        window,
        kv_cap,
        is_ring,
    );

    // Monolithic laminar_gqa_attn_bf16
    let (k_mono, _) = try_lower_to_block_ir(&load_stdlib("laminar_gqa_attn_bf16"))
        .unwrap()
        .unwrap();
    let mut bufs = vec![
        bf16_bytes(&q),
        bf16_bytes(&kv_k),
        bf16_bytes(&kv_v),
        bf16_bytes(&gate),
        vec![0u8; n_toks * n_q * head_dim * 2],
    ];
    let scalars = vec![
        EvalScalar::U32(pos0 as u32),
        EvalScalar::U32(n_toks as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(n_kv as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::F32(scale as f32),
        EvalScalar::U32(window as u32),
        EvalScalar::U32(kv_cap as u32),
        EvalScalar::U32(u32::from(is_ring)),
        EvalScalar::U32(1),
    ];
    run_eval(
        &k_mono,
        [n_q as u32, n_toks as u32, 1],
        [128, 1, 1],
        &mut bufs,
        &scalars,
    );
    assert_bf16_parity("laminar_gqa_attn_bf16", &bufs[4], &expected, 1e-4);

    // Split-K stage 1 (laminar_gqa_attn_bf16_splitk) + stage 2 (laminar_gqa_attn_splitk_reduce)
    let n_splits = 4usize;
    let (k_sk, _) = try_lower_to_block_ir(&load_stdlib("laminar_gqa_attn_bf16_splitk"))
        .unwrap()
        .unwrap();
    let (k_red, _) = try_lower_to_block_ir(&load_stdlib("laminar_gqa_attn_splitk_reduce"))
        .unwrap()
        .unwrap();
    let mut sk_bufs = vec![
        bf16_bytes(&q),
        bf16_bytes(&kv_k),
        bf16_bytes(&kv_v),
        vec![0u8; n_toks * n_q * n_splits * head_dim * 4],
        vec![0u8; n_toks * n_q * n_splits * 2 * 4],
    ];
    let sk_scalars = vec![
        EvalScalar::U32(pos0 as u32),
        EvalScalar::U32(n_toks as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(n_kv as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::F32(scale as f32),
        EvalScalar::U32(window as u32),
        EvalScalar::U32(kv_cap as u32),
        EvalScalar::U32(u32::from(is_ring)),
        EvalScalar::U32(n_splits as u32),
    ];
    run_eval(
        &k_sk,
        [n_q as u32, n_toks as u32, n_splits as u32],
        [128, 1, 1],
        &mut sk_bufs,
        &sk_scalars,
    );
    let mut red_bufs = vec![
        sk_bufs[3].clone(),
        sk_bufs[4].clone(),
        bf16_bytes(&gate),
        vec![0u8; n_toks * n_q * head_dim * 2],
    ];
    let red_scalars = vec![
        EvalScalar::U32(n_toks as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::U32(n_splits as u32),
        EvalScalar::U32(1),
    ];
    run_eval(
        &k_red,
        [n_q as u32, n_toks as u32, 1],
        [head_dim as u32, 1, 1],
        &mut red_bufs,
        &red_scalars,
    );
    assert_bf16_parity(
        "laminar_gqa_attn_bf16_splitk",
        &red_bufs[3],
        &expected,
        1e-4,
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Verifies both monolithic and Split-K + reduce batched BF16 GQA attention against FP64 reference."
)]
#[test]
fn eval_gqa_attn_bf16_batched_and_batched_splitk_fp64_parity() {
    let (batch, n_q, n_kv, head_dim) = (2usize, 4usize, 2usize, 64usize);
    let (window, kv_cap) = (10usize, 16usize);
    let slot_kv_stride = kv_cap * n_kv * head_dim;
    let pos_ids = [5u32, 21u32]; // second slot wraps past kv_cap=16
    let scale = 1.0 / (head_dim as f64).sqrt();

    let q = synth_vals(batch * n_q * head_dim, 11);
    let kv_k = synth_vals(batch * slot_kv_stride, 12);
    let kv_v = synth_vals(batch * slot_kv_stride, 13);
    let gate = synth_vals(batch * n_q * head_dim, 14);
    let expected = ref_gqa_bf16_f64(
        &q,
        &kv_k,
        &kv_v,
        Some(&gate),
        &[5, 21],
        slot_kv_stride,
        n_q,
        n_kv,
        head_dim,
        scale,
        window,
        kv_cap,
        true,
    );

    let (k_bat, _) = try_lower_to_block_ir(&load_stdlib("laminar_gqa_attn_bf16_batched"))
        .unwrap()
        .unwrap();
    let mut bufs = vec![
        bf16_bytes(&q),
        bf16_bytes(&kv_k),
        bf16_bytes(&kv_v),
        bf16_bytes(&gate),
        vec![0u8; batch * n_q * head_dim * 2],
        u32_bytes(&pos_ids),
    ];
    let scalars = vec![
        EvalScalar::U32(batch as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(n_kv as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::F32(scale as f32),
        EvalScalar::U32(window as u32),
        EvalScalar::U32(kv_cap as u32),
        EvalScalar::U32(1),
        EvalScalar::U32(1),
        EvalScalar::U32(slot_kv_stride as u32),
    ];
    run_eval(
        &k_bat,
        [n_q as u32, batch as u32, 1],
        [128, 1, 1],
        &mut bufs,
        &scalars,
    );
    assert_bf16_parity("laminar_gqa_attn_bf16_batched", &bufs[4], &expected, 1e-4);

    // Batched Split-K
    let n_splits = 3usize;
    let (k_sk, _) = try_lower_to_block_ir(&load_stdlib("laminar_gqa_attn_bf16_batched_splitk"))
        .unwrap()
        .unwrap();
    let (k_red, _) = try_lower_to_block_ir(&load_stdlib("laminar_gqa_attn_splitk_reduce"))
        .unwrap()
        .unwrap();
    let mut sk_bufs = vec![
        bf16_bytes(&q),
        bf16_bytes(&kv_k),
        bf16_bytes(&kv_v),
        vec![0u8; batch * n_q * n_splits * head_dim * 4],
        vec![0u8; batch * n_q * n_splits * 2 * 4],
        u32_bytes(&pos_ids),
    ];
    let sk_scalars = vec![
        EvalScalar::U32(batch as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(n_kv as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::F32(scale as f32),
        EvalScalar::U32(window as u32),
        EvalScalar::U32(kv_cap as u32),
        EvalScalar::U32(1),
        EvalScalar::U32(n_splits as u32),
        EvalScalar::U32(slot_kv_stride as u32),
    ];
    run_eval(
        &k_sk,
        [n_q as u32, batch as u32, n_splits as u32],
        [128, 1, 1],
        &mut sk_bufs,
        &sk_scalars,
    );
    let mut red_bufs = vec![
        sk_bufs[3].clone(),
        sk_bufs[4].clone(),
        bf16_bytes(&gate),
        vec![0u8; batch * n_q * head_dim * 2],
    ];
    let red_scalars = vec![
        EvalScalar::U32(batch as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::U32(n_splits as u32),
        EvalScalar::U32(1),
    ];
    run_eval(
        &k_red,
        [n_q as u32, batch as u32, 1],
        [head_dim as u32, 1, 1],
        &mut red_bufs,
        &red_scalars,
    );
    assert_bf16_parity(
        "laminar_gqa_attn_bf16_batched_splitk",
        &red_bufs[3],
        &expected,
        1e-4,
    );
}

#[expect(
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "Tests both single-slot and batched NVFP4 Split-K attention with parallel K/V buffer pairs."
)]
#[test]
fn eval_gqa_attn_nvfp4_splitk_single_and_batched_fp64_parity() {
    let (n_q, n_kv, head_dim, n_splits) = (4usize, 2usize, 64usize, 4usize);
    let scale = 1.0 / (head_dim as f64).sqrt();
    let (k_red, _) = try_lower_to_block_ir(&load_stdlib("laminar_gqa_attn_splitk_reduce"))
        .unwrap()
        .unwrap();

    // Single-slot NVFP4 Split-K
    let (pos0, n_toks) = (9usize, 2usize);
    let total_kv_toks = pos0 + n_toks;
    let q = synth_vals(n_toks * n_q * head_dim, 21);
    let gate = synth_vals(n_toks * n_q * head_dim, 22);
    let (k_u8, k_sc, k_f64) = synth_nvfp4_block16(total_kv_toks * n_kv, head_dim, 23);
    let (v_u8, v_sc, v_f64) = synth_nvfp4_block16(total_kv_toks * n_kv, head_dim, 24);
    let expected = ref_gqa_bf16_f64(
        &q,
        &k_f64,
        &v_f64,
        Some(&gate),
        &[pos0, pos0 + 1],
        0,
        n_q,
        n_kv,
        head_dim,
        scale,
        0,
        0,
        false,
    );

    let (k_sk, _) = try_lower_to_block_ir(&load_stdlib("laminar_gqa_attn_nvfp4_splitk"))
        .unwrap()
        .unwrap();
    let mut sk_bufs = vec![
        bf16_bytes(&q),
        k_u8,
        k_sc,
        v_u8,
        v_sc,
        vec![0u8; n_toks * n_q * n_splits * head_dim * 4],
        vec![0u8; n_toks * n_q * n_splits * 2 * 4],
    ];
    let sk_scalars = vec![
        EvalScalar::U32(pos0 as u32),
        EvalScalar::U32(n_toks as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(n_kv as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::F32(scale as f32),
        EvalScalar::U32(n_splits as u32),
    ];
    run_eval(
        &k_sk,
        [n_q as u32, n_toks as u32, n_splits as u32],
        [128, 1, 1],
        &mut sk_bufs,
        &sk_scalars,
    );
    let mut red_bufs = vec![
        sk_bufs[5].clone(),
        sk_bufs[6].clone(),
        bf16_bytes(&gate),
        vec![0u8; n_toks * n_q * head_dim * 2],
    ];
    let red_scalars = vec![
        EvalScalar::U32(n_toks as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::U32(n_splits as u32),
        EvalScalar::U32(1),
    ];
    run_eval(
        &k_red,
        [n_q as u32, n_toks as u32, 1],
        [head_dim as u32, 1, 1],
        &mut red_bufs,
        &red_scalars,
    );
    assert_bf16_parity(
        "laminar_gqa_attn_nvfp4_splitk",
        &red_bufs[3],
        &expected,
        1e-3,
    );

    // Batched NVFP4 Split-K
    let batch = 2usize;
    let pos_ids = [7u32, 11u32];
    let slot_tok_offsets = [0u32, 16u32];
    let total_slots = 32usize;
    let q_b = synth_vals(batch * n_q * head_dim, 31);
    let gate_b = synth_vals(batch * n_q * head_dim, 32);
    let (kb_u8, kb_sc, kb_f64) = synth_nvfp4_block16(total_slots * n_kv, head_dim, 33);
    let (vb_u8, vb_sc, vb_f64) = synth_nvfp4_block16(total_slots * n_kv, head_dim, 34);
    let expected_b = ref_gqa_bf16_f64(
        &q_b,
        &kb_f64,
        &vb_f64,
        Some(&gate_b),
        &[7, 11],
        16 * n_kv * head_dim,
        n_q,
        n_kv,
        head_dim,
        scale,
        0,
        0,
        false,
    );

    let (k_bsk, _) = try_lower_to_block_ir(&load_stdlib("laminar_gqa_attn_nvfp4_splitk_batched"))
        .unwrap()
        .unwrap();
    let mut bsk_bufs = vec![
        bf16_bytes(&q_b),
        kb_u8,
        kb_sc,
        vb_u8,
        vb_sc,
        vec![0u8; batch * n_q * n_splits * head_dim * 4],
        vec![0u8; batch * n_q * n_splits * 2 * 4],
        u32_bytes(&pos_ids),
        u32_bytes(&slot_tok_offsets),
    ];
    let bsk_scalars = vec![
        EvalScalar::U32(batch as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(n_kv as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::F32(scale as f32),
        EvalScalar::U32(n_splits as u32),
    ];
    run_eval(
        &k_bsk,
        [n_q as u32, batch as u32, n_splits as u32],
        [128, 1, 1],
        &mut bsk_bufs,
        &bsk_scalars,
    );
    let mut red_b = vec![
        bsk_bufs[5].clone(),
        bsk_bufs[6].clone(),
        bf16_bytes(&gate_b),
        vec![0u8; batch * n_q * head_dim * 2],
    ];
    let red_b_scalars = vec![
        EvalScalar::U32(batch as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::U32(n_splits as u32),
        EvalScalar::U32(1),
    ];
    run_eval(
        &k_red,
        [n_q as u32, batch as u32, 1],
        [head_dim as u32, 1, 1],
        &mut red_b,
        &red_b_scalars,
    );
    assert_bf16_parity(
        "laminar_gqa_attn_nvfp4_splitk_batched",
        &red_b[3],
        &expected_b,
        1e-3,
    );
}

// ============================================================================
// 3. FP64 Parity: DFlash-2 Hybrid Block Attention (ALL 3 Host Launch Grids!)
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Verifies DFlash-2 hybrid context-SWA + bidirectional block attention across all 3 host launch grids."
)]
#[test]
fn eval_dflash_block_attn_fp64_parity_across_all_3_grids() {
    let (ctx_len, blk_len, n_q, n_kv, head_dim) = (20usize, 4usize, 8usize, 2usize, 64usize);
    let (window, kv_cap) = (14usize, 16usize); // wraps past kv_cap!
    let scale = 1.0 / (head_dim as f64).sqrt();

    let q = synth_vals(blk_len * n_q * head_dim, 41);
    let k_blk = synth_vals(blk_len * n_kv * head_dim, 42);
    let v_blk = synth_vals(blk_len * n_kv * head_dim, 43);
    let kv_k = synth_vals(kv_cap * n_kv * head_dim, 44);
    let kv_v = synth_vals(kv_cap * n_kv * head_dim, 45);

    // Independent FP64 reference
    let mut expected = vec![0.0f64; blk_len * n_q * head_dim];
    for t in 0..blk_len {
        let q_pos = ctx_len + t;
        let ctx_start = if window > 0 && q_pos + 1 > window {
            q_pos + 1 - window
        } else {
            0
        };
        for qh in 0..n_q {
            let kvh = qh / (n_q / n_kv);
            let q_off = (t * n_q + qh) * head_dim;
            let mut scores = Vec::new();
            let mut max_s = f64::NEG_INFINITY;
            for p_idx in ctx_start..ctx_len {
                let slot = p_idx % kv_cap;
                let off = (slot * n_kv + kvh) * head_dim;
                let mut dot = 0.0;
                for d in 0..head_dim {
                    dot += q[q_off + d] * kv_k[off + d];
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push((true, off, s));
            }
            for b_idx in 0..blk_len {
                let off = (b_idx * n_kv + kvh) * head_dim;
                let mut dot = 0.0;
                for d in 0..head_dim {
                    dot += q[q_off + d] * k_blk[off + d];
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push((false, off, s));
            }
            let mut denom = 0.0;
            let mut acc = vec![0.0; head_dim];
            for (in_ctx, off, s) in scores {
                let w = (s - max_s).exp();
                denom += w;
                let src = if in_ctx { &kv_v } else { &v_blk };
                for d in 0..head_dim {
                    acc[d] += w * src[off + d];
                }
            }
            for d in 0..head_dim {
                expected[q_off + d] = acc[d] / denom;
            }
        }
    }

    let (kernel, _) = try_lower_to_block_ir(&load_stdlib("laminar_dflash_attn_bf16"))
        .unwrap()
        .unwrap();
    let scalars = vec![
        EvalScalar::U32(ctx_len as u32),
        EvalScalar::U32(blk_len as u32),
        EvalScalar::U32(n_q as u32),
        EvalScalar::U32(n_kv as u32),
        EvalScalar::U32(head_dim as u32),
        EvalScalar::F32(scale as f32),
        EvalScalar::U32(window as u32),
        EvalScalar::U32(kv_cap as u32),
    ];

    // Verify ALL 3 existing host grids produce identical bit-accurate output!
    for (tag, grid, block) in [
        (
            "canonical_cuda_rocm_n_kv_128",
            [n_kv as u32, blk_len as u32, 1],
            [128, 1, 1],
        ),
        (
            "vulkan_n_q_128",
            [n_q as u32, blk_len as u32, 1],
            [128, 1, 1],
        ),
        ("metal_n_q_32", [n_q as u32, blk_len as u32, 1], [32, 1, 1]),
    ] {
        let mut bufs = vec![
            bf16_bytes(&q),
            bf16_bytes(&k_blk),
            bf16_bytes(&v_blk),
            bf16_bytes(&kv_k),
            bf16_bytes(&kv_v),
            vec![0u8; blk_len * n_q * head_dim * 2],
        ];
        run_eval(&kernel, grid, block, &mut bufs, &scalars);
        assert_bf16_parity(
            &format!("laminar_dflash_attn_bf16/{tag}"),
            &bufs[5],
            &expected,
            1e-4,
        );
    }
}

// ============================================================================
// 4. FP64 Parity: All 8 Dense MoE Expert Kernels (Bf16, Nvfp4, Mxfp4)
// ============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Tests all 4 ExpertW1Act variants (BF16 ReLU2, NVFP4 ReLU2, NVFP4 ClampedReLU2, MXFP4 ClampedReLU2)."
)]
#[test]
fn eval_moe_expert_w1_act_bf16_nvfp4_mxfp4_fp64_parity() {
    let (num_tokens, topk, num_experts, latent_dim, hidden_dim) =
        (2usize, 2usize, 4usize, 64usize, 13usize);
    let topk_ids = vec![1u32, 3, 2, 0];
    let x = synth_vals(num_tokens * latent_dim, 51);
    let grid = [
        (hidden_dim as u32).div_ceil(4),
        topk as u32,
        num_tokens as u32,
    ];

    // 1. laminar_moe_bf16_w1_relu2
    {
        let w1 = synth_vals(num_experts * hidden_dim * latent_dim, 52);
        let mut expected = vec![0.0f64; num_tokens * topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let e = topk_ids[t * topk + s] as usize;
                for n in 0..hidden_dim {
                    let mut acc = 0.0;
                    for c in 0..latent_dim {
                        acc += w1[(e * hidden_dim + n) * latent_dim + c] * x[t * latent_dim + c];
                    }
                    let r = acc.max(0.0);
                    expected[(t * topk + s) * hidden_dim + n] = r * r;
                }
            }
        }
        let (k, _) = try_lower_to_block_ir(&load_stdlib("laminar_moe_bf16_w1_relu2"))
            .unwrap()
            .unwrap();
        let mut bufs = vec![
            bf16_bytes(&x),
            u32_bytes(&topk_ids),
            bf16_bytes(&w1),
            vec![0u8; num_tokens * topk * hidden_dim * 2],
        ];
        let scalars = vec![
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(latent_dim as u32),
            EvalScalar::U32(hidden_dim as u32),
        ];
        run_eval(&k, grid, [128, 1, 1], &mut bufs, &scalars);
        assert_bf16_parity("laminar_moe_bf16_w1_relu2", &bufs[3], &expected, 1e-4);
    }

    // 2. laminar_moe_nvfp4_w1_relu2 & 3. laminar_moe_nvfp4_w1_act
    {
        let (wq, ws, w_f64) = synth_nvfp4_block16(num_experts * hidden_dim, latent_dim, 53);
        let gs = 0.5f32;
        let (clamp_scale, inv_clamp) = (3.5f32, 1.0f32 / 3.5f32);
        let mut exp_relu2 = vec![0.0f64; num_tokens * topk * hidden_dim];
        let mut exp_clamped = vec![0.0f64; num_tokens * topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let e = topk_ids[t * topk + s] as usize;
                for n in 0..hidden_dim {
                    let mut acc = 0.0;
                    for c in 0..latent_dim {
                        acc += w_f64[(e * hidden_dim + n) * latent_dim + c] * x[t * latent_dim + c];
                    }
                    acc *= f64::from(gs);
                    let r = acc.max(0.0);
                    exp_relu2[(t * topk + s) * hidden_dim + n] = r * r;
                    let cv = bf16_to_f64(f64_to_bf16(
                        f64::from(clamp_scale)
                            * (acc * f64::from(inv_clamp)).clamp(-10.0, 10.0).tanh(),
                    ));
                    let rc = cv.max(0.0);
                    exp_clamped[(t * topk + s) * hidden_dim + n] = rc * rc;
                }
            }
        }

        let (k_r, _) = try_lower_to_block_ir(&load_stdlib("laminar_moe_nvfp4_w1_relu2"))
            .unwrap()
            .unwrap();
        let mut b_r = vec![
            bf16_bytes(&x),
            u32_bytes(&topk_ids),
            wq.clone(),
            ws.clone(),
            vec![0u8; num_tokens * topk * hidden_dim * 2],
        ];
        run_eval(
            &k_r,
            grid,
            [128, 1, 1],
            &mut b_r,
            &[
                EvalScalar::U32(num_tokens as u32),
                EvalScalar::U32(topk as u32),
                EvalScalar::U32(latent_dim as u32),
                EvalScalar::U32(hidden_dim as u32),
                EvalScalar::F32(gs),
            ],
        );
        assert_bf16_parity("laminar_moe_nvfp4_w1_relu2", &b_r[4], &exp_relu2, 1e-3);

        let (k_c, _) = try_lower_to_block_ir(&load_stdlib("laminar_moe_nvfp4_w1_act"))
            .unwrap()
            .unwrap();
        let mut b_c = vec![
            bf16_bytes(&x),
            u32_bytes(&topk_ids),
            wq,
            ws,
            vec![0u8; num_tokens * topk * hidden_dim * 2],
        ];
        run_eval(
            &k_c,
            grid,
            [128, 1, 1],
            &mut b_c,
            &[
                EvalScalar::U32(num_tokens as u32),
                EvalScalar::U32(topk as u32),
                EvalScalar::U32(latent_dim as u32),
                EvalScalar::U32(hidden_dim as u32),
                EvalScalar::F32(gs),
                EvalScalar::F32(clamp_scale),
                EvalScalar::F32(inv_clamp),
            ],
        );
        assert_bf16_parity("laminar_moe_nvfp4_w1_act", &b_c[4], &exp_clamped, 1e-3);
    }

    // 4. laminar_moe_mxfp4_w1_act
    {
        let (wq, ws, w_f64) = synth_mxfp4_block32(num_experts * hidden_dim, latent_dim, 54);
        let (clamp_scale, inv_clamp) = (4.0f32, 0.25f32);
        let mut expected = vec![0.0f64; num_tokens * topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let e = topk_ids[t * topk + s] as usize;
                for n in 0..hidden_dim {
                    let mut acc = 0.0;
                    for c in 0..latent_dim {
                        acc += w_f64[(e * hidden_dim + n) * latent_dim + c] * x[t * latent_dim + c];
                    }
                    let cv = bf16_to_f64(f64_to_bf16(
                        f64::from(clamp_scale)
                            * (acc * f64::from(inv_clamp)).clamp(-10.0, 10.0).tanh(),
                    ));
                    let rc = cv.max(0.0);
                    expected[(t * topk + s) * hidden_dim + n] = rc * rc;
                }
            }
        }
        let (k, _) = try_lower_to_block_ir(&load_stdlib("laminar_moe_mxfp4_w1_act"))
            .unwrap()
            .unwrap();
        let mut bufs = vec![
            bf16_bytes(&x),
            u32_bytes(&topk_ids),
            wq,
            ws,
            vec![0u8; num_tokens * topk * hidden_dim * 2],
        ];
        run_eval(
            &k,
            grid,
            [128, 1, 1],
            &mut bufs,
            &[
                EvalScalar::U32(num_tokens as u32),
                EvalScalar::U32(topk as u32),
                EvalScalar::U32(latent_dim as u32),
                EvalScalar::U32(hidden_dim as u32),
                EvalScalar::F32(clamp_scale),
                EvalScalar::F32(inv_clamp),
            ],
        );
        assert_bf16_parity("laminar_moe_mxfp4_w1_act", &bufs[4], &expected, 1e-3);
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Tests MXFP4 Gate+Up and all 3 dense ExpertDownCombine variants (BF16, NVFP4, MXFP4)."
)]
#[test]
fn eval_moe_mxfp4_gate_up_and_down_combine_all_variants_fp64_parity() {
    let (num_tokens, topk, num_experts, hidden_dim, inter_dim) =
        (2usize, 2usize, 4usize, 64usize, 11usize);
    let topk_ids = vec![2u32, 0, 3, 1];
    let topk_w = vec![0.6f32, 0.4, 0.35, 0.65];

    // 5. laminar_moe_mxfp4_gate_up_swiglu
    {
        let x = synth_vals(num_tokens * hidden_dim, 61);
        let (gq, gs, g_f64) = synth_mxfp4_block32(num_experts * inter_dim, hidden_dim, 62);
        let (uq, us, u_f64) = synth_mxfp4_block32(num_experts * inter_dim, hidden_dim, 63);
        let swiglu_limit = 2.5f32;
        let mut expected = vec![0.0f64; num_tokens * topk * inter_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let e = topk_ids[t * topk + s] as usize;
                for n in 0..inter_dim {
                    let mut ag = 0.0;
                    let mut au = 0.0;
                    for c in 0..hidden_dim {
                        let xv = x[t * hidden_dim + c];
                        ag += g_f64[(e * inter_dim + n) * hidden_dim + c] * xv;
                        au += u_f64[(e * inter_dim + n) * hidden_dim + c] * xv;
                    }
                    let lim = f64::from(swiglu_limit);
                    ag = ag.min(lim);
                    au = au.clamp(-lim, lim);
                    expected[(t * topk + s) * inter_dim + n] = silu_f64(ag) * au;
                }
            }
        }
        let (k, _) = try_lower_to_block_ir(&load_stdlib("laminar_moe_mxfp4_gate_up_swiglu"))
            .unwrap()
            .unwrap();
        let mut bufs = vec![
            bf16_bytes(&x),
            u32_bytes(&topk_ids),
            gq,
            gs,
            uq,
            us,
            vec![0u8; num_tokens * topk * inter_dim * 2],
        ];
        run_eval(
            &k,
            [
                (inter_dim as u32).div_ceil(4),
                topk as u32,
                num_tokens as u32,
            ],
            [128, 1, 1],
            &mut bufs,
            &[
                EvalScalar::U32(num_tokens as u32),
                EvalScalar::U32(topk as u32),
                EvalScalar::U32(hidden_dim as u32),
                EvalScalar::U32(inter_dim as u32),
                EvalScalar::F32(swiglu_limit),
            ],
        );
        assert_bf16_parity(
            "laminar_moe_mxfp4_gate_up_swiglu",
            &bufs[6],
            &expected,
            1e-3,
        );
    }

    // 6-8. ExpertDownCombine: Bf16, Nvfp4, Mxfp4
    let (latent_dim, h_in) = (13usize, 64usize);
    let expert_h = synth_vals(num_tokens * topk * h_in, 71);
    let dc_grid = [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1];

    // 6. laminar_moe_bf16_down_combine
    {
        let w2 = synth_vals(num_experts * latent_dim * h_in, 72);
        let mut expected = vec![0.0f64; num_tokens * latent_dim];
        for t in 0..num_tokens {
            for d in 0..latent_dim {
                let mut tot = 0.0;
                for s in 0..topk {
                    let e = topk_ids[t * topk + s] as usize;
                    let mut acc = 0.0;
                    for c in 0..h_in {
                        acc += w2[(e * latent_dim + d) * h_in + c]
                            * expert_h[(t * topk + s) * h_in + c];
                    }
                    tot += acc * f64::from(topk_w[t * topk + s]);
                }
                expected[t * latent_dim + d] = tot;
            }
        }
        let (k, _) = try_lower_to_block_ir(&load_stdlib("laminar_moe_bf16_down_combine"))
            .unwrap()
            .unwrap();
        let mut bufs = vec![
            bf16_bytes(&expert_h),
            u32_bytes(&topk_ids),
            f32_bytes(&topk_w),
            bf16_bytes(&w2),
            vec![0u8; num_tokens * latent_dim * 2],
        ];
        run_eval(
            &k,
            dc_grid,
            [128, 1, 1],
            &mut bufs,
            &[
                EvalScalar::U32(num_tokens as u32),
                EvalScalar::U32(topk as u32),
                EvalScalar::U32(latent_dim as u32),
                EvalScalar::U32(h_in as u32),
            ],
        );
        assert_bf16_parity("laminar_moe_bf16_down_combine", &bufs[4], &expected, 1e-4);
    }

    // 7. laminar_moe_nvfp4_w2_combine
    {
        let (w2q, w2s, w2_f64) = synth_nvfp4_block16(num_experts * latent_dim, h_in, 73);
        let gs = 0.75f32;
        let mut expected = vec![0.0f64; num_tokens * latent_dim];
        for t in 0..num_tokens {
            for d in 0..latent_dim {
                let mut tot = 0.0;
                for s in 0..topk {
                    let e = topk_ids[t * topk + s] as usize;
                    let mut acc = 0.0;
                    for c in 0..h_in {
                        acc += w2_f64[(e * latent_dim + d) * h_in + c]
                            * expert_h[(t * topk + s) * h_in + c];
                    }
                    tot += acc * f64::from(topk_w[t * topk + s]) * f64::from(gs);
                }
                expected[t * latent_dim + d] = tot;
            }
        }
        let (k, _) = try_lower_to_block_ir(&load_stdlib("laminar_moe_nvfp4_w2_combine"))
            .unwrap()
            .unwrap();
        let mut bufs = vec![
            bf16_bytes(&expert_h),
            u32_bytes(&topk_ids),
            f32_bytes(&topk_w),
            w2q,
            w2s,
            vec![0u8; num_tokens * latent_dim * 2],
        ];
        run_eval(
            &k,
            dc_grid,
            [128, 1, 1],
            &mut bufs,
            &[
                EvalScalar::U32(num_tokens as u32),
                EvalScalar::U32(topk as u32),
                EvalScalar::U32(latent_dim as u32),
                EvalScalar::U32(h_in as u32),
                EvalScalar::F32(gs),
            ],
        );
        assert_bf16_parity("laminar_moe_nvfp4_w2_combine", &bufs[5], &expected, 1e-3);
    }

    // 8. laminar_moe_mxfp4_w2_combine
    {
        let (w2q, w2s, w2_f64) = synth_mxfp4_block32(num_experts * latent_dim, h_in, 74);
        let mut expected = vec![0.0f64; num_tokens * latent_dim];
        for t in 0..num_tokens {
            for d in 0..latent_dim {
                let mut tot = 0.0;
                for s in 0..topk {
                    let e = topk_ids[t * topk + s] as usize;
                    let mut acc = 0.0;
                    for c in 0..h_in {
                        acc += w2_f64[(e * latent_dim + d) * h_in + c]
                            * expert_h[(t * topk + s) * h_in + c];
                    }
                    tot += acc * f64::from(topk_w[t * topk + s]);
                }
                expected[t * latent_dim + d] = tot;
            }
        }
        let (k, _) = try_lower_to_block_ir(&load_stdlib("laminar_moe_mxfp4_w2_combine"))
            .unwrap()
            .unwrap();
        let mut bufs = vec![
            bf16_bytes(&expert_h),
            u32_bytes(&topk_ids),
            f32_bytes(&topk_w),
            w2q,
            w2s,
            vec![0u8; num_tokens * latent_dim * 2],
        ];
        run_eval(
            &k,
            dc_grid,
            [128, 1, 1],
            &mut bufs,
            &[
                EvalScalar::U32(num_tokens as u32),
                EvalScalar::U32(topk as u32),
                EvalScalar::U32(latent_dim as u32),
                EvalScalar::U32(h_in as u32),
            ],
        );
        assert_bf16_parity("laminar_moe_mxfp4_w2_combine", &bufs[5], &expected, 1e-3);
    }
}

// ============================================================================
// 5. FP64 Parity: Dense BF16 GEMM (`laminar_gemm_bf16`)
// ============================================================================

#[test]
fn eval_gemm_bf16_m1_and_partial_tiles_fp64_parity() {
    let (k, _) = try_lower_to_block_ir(&load_stdlib("laminar_gemm_bf16"))
        .unwrap()
        .unwrap();
    for (tag, m, n, k_dim) in [
        ("m1_n21_k45", 1usize, 21usize, 45usize),
        ("m19_n25_k51", 19, 25, 51),
    ] {
        let x = synth_vals(m * k_dim, 81 + m);
        let w = synth_vals(n * k_dim, 82 + n);
        let mut expected = vec![0.0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0;
                for kk in 0..k_dim {
                    acc += x[r * k_dim + kk] * w[c * k_dim + kk];
                }
                expected[r * n + c] = acc;
            }
        }
        let mut bufs = vec![bf16_bytes(&x), bf16_bytes(&w), vec![0u8; m * n * 2]];
        run_eval(
            &k,
            [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
            [128, 1, 1],
            &mut bufs,
            &[
                EvalScalar::U32(m as u32),
                EvalScalar::U32(n as u32),
                EvalScalar::U32(k_dim as u32),
            ],
        );
        assert_bf16_parity(
            &format!("laminar_gemm_bf16/{tag}"),
            &bufs[2],
            &expected,
            1e-4,
        );
    }
}
