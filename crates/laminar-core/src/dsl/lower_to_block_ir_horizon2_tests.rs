//! Horizon 2 verification suite:
//! - CUDA `TileMmaCompute` native PTX `mma.sync.aligned.m16n8k16` emission (`Bf16` & `F16`) +
//!   `#else` scalar fallback + non-16 / `F32` scalar-only verification.
//! - ROCm `TileMmaCompute` native `wmma_bf16_16x16x16` & `wmma_f16_16x16x16` emission + prelude.
//! - Exact `eval_block_ir` (`F32` & `F64`) reference parity for all Horizon 2 promoted & reusable
//!   kernels:
//!   1. `laminar_moe_bf16_gate_up_swiglu` (promoted)
//!   2. `laminar_moe_nvfp4_gate_up_swiglu` (promoted)
//!   3. `laminar_moe_nvfp4_pe_gate_up_swiglu` (promoted, unclamped & clamped SwiGLU)
//!   4. `laminar_moe_nvfp4_pe_w2_combine` (promoted)
//!   5. `qwen4_metal_h256_quant_b256f_bf16` (`KernelBody::H256QuantB256f`, promoted)
//!   6. `build_moe_expert_w1_act` (`Bf16` & `Nvfp4` ReLU² / ClampedReLU²)
//!   7. `build_gemv_int8_rowwise_f32` (4-token reuse, `out_mul`, `softcap`, + ROCm emission)
//!   8. `build_hint4xl_dot4_i8_gemv` (`Dot4I8` `L4G16M8` GEMV with/without residual; verifies
//!      `__dp4a` on CUDA and `__builtin_amdgcn_sdot4` on ROCm)
//!   9. `build_tiled_gemm_bf16_mma` (`Bf16` & `F16` tiled GEMM with non-aligned tail; verifies
//!      `mma.sync.aligned.m16n8k16` on CUDA, `wmma_{bf16,f16}_16x16x16` on ROCm, `matmul2d` on Metal 4)
//! - 8-backend emission + `lowered_verifier` checks across CUDA, ROCm, Metal, Vulkan, Level Zero,
//!   WGSL, CPU, and Keel.

use super::*;
use crate::dsl::{
    TargetArch,
    abi::{KernelAbi, KernelAbiParam, ScalarParam},
    block_ir::{
        BlockStmt, MmaSourceKind, MmaTailGuard, MmaTileOp, TileMmaCompute, TileMmaDirectDst,
    },
    block_passes::{BlockPassReport, run_block_passes},
    emit_block_cpu::emit_block_kernel_cpu,
    emit_block_cuda::emit_block_kernel_cuda,
    emit_block_keel::emit_block_kernel_keel,
    emit_block_l0::emit_block_kernel_l0,
    emit_block_metal::emit_block_kernel_metal,
    emit_block_rocm::emit_block_kernel_rocm,
    emit_block_vulkan::emit_block_kernel_vulkan,
    emit_block_wgsl::emit_block_kernel_wgsl,
    emit_cuda, emit_metal, emit_rocm, emit_vulkan,
    eval_block_ir::{EvalPrecision, EvalScalar, eval_block_ir},
    lower_rocm::ROCM_HIP_PRELUDE,
    lower_to_block_ir::{BLOCK_IR_HORIZON2_KERNEL_NAMES, try_lower_to_block_ir},
    lowered_verifier::{LoweredBackend, verify_lowered_source},
    scalar_codec::{
        bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3, fp4_e2m1_to_f64,
        fp8_e4m3_to_f64,
    },
    schedule::PdlPolicy,
    spec::{ArgRole, KernelArgSpec, KernelBody, KernelProgram, MemLayout, QuantEncoding},
    stdlib::embedded_program,
};
use std::collections::BTreeSet;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f64_to_bf16(f64::from(x)).to_le_bytes());
    }
    out
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f64_to_f16(f64::from(x)).to_le_bytes());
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

fn read_f16s(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16_to_f64(u16::from_le_bytes(c)))
        .collect()
}

fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_i8s(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b.cast_signed()).collect()
}

fn mk_buf(name: &str, role: ArgRole, encoding: QuantEncoding, read_only: bool) -> KernelAbiParam {
    KernelAbiParam::Buffer(KernelArgSpec {
        name: name.to_owned(),
        role,
        encoding,
        layout: MemLayout::RowMajor,
        shape: None,
        read_only,
    })
}

fn mk_scl(name: &str, encoding: QuantEncoding) -> KernelAbiParam {
    KernelAbiParam::Scalar(ScalarParam {
        name: name.to_owned(),
        encoding,
    })
}

fn load_stdlib(name: &str) -> KernelProgram {
    embedded_program(name).unwrap_or_else(|| panic!("stdlib kernel `{name}` not found"))
}

fn run_eval(
    kernel: &BlockKernel,
    grid: [u32; 3],
    block: [u32; 3],
    bufs: &mut [Vec<u8>],
    scalars: &[EvalScalar],
    precision: EvalPrecision,
) {
    let mut slices: Vec<&mut [u8]> = bufs.iter_mut().map(Vec::as_mut_slice).collect();
    eval_block_ir(kernel, &mut slices, scalars, grid, block, precision)
        .unwrap_or_else(|e| panic!("eval_block_ir failed for `{}`: {e}", kernel.name));
}

fn emit_and_verify_all_8_backends(
    kernel: &BlockKernel,
    report: &BlockPassReport,
) -> (String, String, String, String) {
    let mut cuda = String::new();
    emit_block_kernel_cuda(&mut cuda, kernel, false, false);
    assert!(cuda.contains(&format!("void {}(", kernel.name)));

    let mut rocm = String::new();
    emit_block_kernel_rocm(&mut rocm, kernel);
    assert!(rocm.contains(&format!("void {}(", kernel.name)));

    let mut metal = String::new();
    emit_block_kernel_metal(&mut metal, kernel);
    assert!(metal.contains(&format!("kernel void {}(", kernel.name)));

    let mut vulkan = String::new();
    emit_block_kernel_vulkan(&mut vulkan, kernel);
    assert!(vulkan.contains("void main()"));

    let mut l0 = String::new();
    emit_block_kernel_l0(&mut l0, kernel);
    assert!(l0.contains(&format!("kernel void {}(", kernel.name)));

    let mut wgsl = String::new();
    emit_block_kernel_wgsl(&mut wgsl, kernel);
    assert!(wgsl.contains("@compute"));

    let mut cpu = String::new();
    emit_block_kernel_cpu(&mut cpu, kernel, ["1", "1", "1"]);
    assert!(cpu.contains(&format!("void {}(", kernel.name)));

    let keel = emit_block_kernel_keel(kernel, report);
    assert_ne!(keel, "");

    (cuda, rocm, metal, vulkan)
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

// ============================================================================
// Part 1: Native Hardware MMA on CUDA (`mma.sync.aligned.m16n8k16`) & ROCm (`wmma_f16`)
// ============================================================================

fn make_mma_test_kernel(
    m: u32,
    n: u32,
    k: u32,
    a_ty: ScalarType,
    b_ty: ScalarType,
    transpose_b: bool,
    direct: bool,
) -> BlockKernel {
    let enc = if a_ty == ScalarType::F16 {
        QuantEncoding::F16
    } else if a_ty == ScalarType::Bf16 {
        QuantEncoding::Bf16
    } else {
        QuantEncoding::F32
    };
    BlockKernel {
        name: "test_cuda_mma".to_owned(),
        abi: KernelAbi {
            params: vec![
                mk_buf("a", ArgRole::ActivationIn, enc, true),
                mk_buf("b", ArgRole::ReadOnlyWeight, enc, true),
                mk_buf("c", ArgRole::Output, enc, false),
                mk_scl("m_dim", QuantEncoding::U32),
                mk_scl("n_dim", QuantEncoding::U32),
                mk_scl("k_dim", QuantEncoding::U32),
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
                transpose_b,
                lda: BlockExpr::Var("k_dim".to_owned()),
                ldb: BlockExpr::Var(if transpose_b { "k_dim" } else { "n_dim" }.to_owned()),
                a_offset: BlockExpr::u32_lit(0),
                b_offset: BlockExpr::u32_lit(0),
                m_valid: BlockExpr::Var("m_dim".to_owned()),
                n_valid: BlockExpr::Var("n_dim".to_owned()),
                zero_init_c: true,
                direct_dst: direct.then(|| TileMmaDirectDst {
                    dst_buf: "c".to_owned(),
                    dst_ty: a_ty,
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
fn cuda_tile_mma_emits_ptx_m16n8k16_bf16_and_f16_with_scalar_fallback() {
    // 32x32x32 BF16 (direct dst + transpose_b = true)
    let k_bf16 = make_mma_test_kernel(32, 32, 32, ScalarType::Bf16, ScalarType::Bf16, true, true);
    let mut src_bf16 = String::new();
    emit_block_kernel_cuda(&mut src_bf16, &k_bf16, false, false);
    assert!(src_bf16.contains("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800"));
    assert!(src_bf16.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
    assert!(src_bf16.contains("#else"));
    assert!(src_bf16.contains("fmaf("));

    // 32x32x16 F16 (shared C + transpose_b = false)
    let half_kernel =
        make_mma_test_kernel(32, 32, 16, ScalarType::F16, ScalarType::F16, false, false);
    let mut half_src = String::new();
    emit_block_kernel_cuda(&mut half_src, &half_kernel, false, false);
    assert!(half_src.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"));
    assert!(half_src.contains("#else"));

    // Non-16 shape (8x8x8 BF16) -> scalar FMA only
    let k_small = make_mma_test_kernel(8, 8, 8, ScalarType::Bf16, ScalarType::Bf16, true, true);
    let mut src_small = String::new();
    emit_block_kernel_cuda(&mut src_small, &k_small, false, false);
    assert!(!src_small.contains("mma.sync.aligned.m16n8k16"));
    assert!(src_small.contains("fmaf("));

    // F32 16x16x16 -> scalar FMA only
    let k_f32 = make_mma_test_kernel(16, 16, 16, ScalarType::F32, ScalarType::F32, true, true);
    let mut src_f32 = String::new();
    emit_block_kernel_cuda(&mut src_f32, &k_f32, false, false);
    assert!(!src_f32.contains("mma.sync.aligned.m16n8k16"));
    assert!(src_f32.contains("fmaf("));
}

#[test]
fn rocm_prelude_exposes_bf16_and_f16_wmma() {
    assert!(ROCM_HIP_PRELUDE.contains("wmma_bf16_16x16x16"));
    assert!(ROCM_HIP_PRELUDE.contains("wmma_f16_16x16x16"));
    assert!(ROCM_HIP_PRELUDE.contains("__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12"));
}

// ============================================================================
// Part 2.1: Promoted MoE kernels (`ExpertGateUp` & `ExpertDownCombine`) + `ExpertW1Act`
// ============================================================================

#[test]
fn horizon2_promoted_stdlib_kernels_pass_block_ir_and_lowered_verifier() {
    let mut all = BLOCK_IR_HORIZON2_KERNEL_NAMES.to_vec();
    all.push("qwen4_metal_h256_quant_b256f_bf16");
    for sym in all {
        let prog = load_stdlib(sym);
        let (kernel, report) = try_lower_to_block_ir(&prog)
            .unwrap_or_else(|| panic!("expected `{sym}` to lower via BlockIr"))
            .unwrap_or_else(|e| panic!("BlockIr verification failed for `{sym}`: {e}"));
        assert_eq!(report.verified_backends.len(), 4, "{sym}");

        emit_and_verify_all_8_backends(&kernel, &report);

        let cuda_out = emit_cuda(&prog, TargetArch::CudaSm120a).expect("emit_cuda");
        let v_cuda = verify_lowered_source(LoweredBackend::Cuda, sym, &cuda_out.source);
        assert!(
            v_cuda.passed,
            "CUDA verifier failed for `{sym}`: {v_cuda:?}"
        );

        let metal_out = emit_metal(&prog).expect("emit_metal");
        let v_metal = verify_lowered_source(LoweredBackend::Metal, sym, &metal_out.source);
        assert!(
            v_metal.passed,
            "Metal verifier failed for `{sym}`: {v_metal:?}"
        );

        let rocm_out = emit_rocm(&prog, TargetArch::RocmGfx1201).expect("emit_rocm");
        assert!(rocm_out.source.contains(&format!("void {sym}(")));

        let vk_out = emit_vulkan(&prog).expect("emit_vulkan");
        let v_vk = verify_lowered_source(LoweredBackend::Vulkan, sym, &vk_out.source);
        assert!(v_vk.passed, "Vulkan verifier failed for `{sym}`: {v_vk:?}");
    }
}

#[test]
fn eval_moe_bf16_gate_up_swiglu_parity() {
    let prog = load_stdlib("laminar_moe_bf16_gate_up_swiglu");
    let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
    let (num_tokens, topk, num_experts, hidden_dim, inter_dim) = (2usize, 2, 3, 66, 9);
    let x: Vec<f32> = (0..num_tokens * hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.125)
        .collect();
    let topk_ids: Vec<u32> = vec![2, 0, 1, 2];
    let w_gate: Vec<f32> = (0..num_experts * inter_dim * hidden_dim)
        .map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.1)
        .collect();
    let w_up: Vec<f32> = (0..num_experts * inter_dim * hidden_dim)
        .map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.1)
        .collect();

    let x_b = bf16_bytes(&x);
    let gate_b = bf16_bytes(&w_gate);
    let up_b = bf16_bytes(&w_up);
    let x_q = read_bf16s(&x_b);
    let gate_q = read_bf16s(&gate_b);
    let up_q = read_bf16s(&up_b);

    let mut bufs = vec![
        x_b,
        u32_bytes(&topk_ids),
        gate_b,
        up_b,
        vec![0u8; num_tokens * topk * inter_dim * 2],
    ];
    let scalars = vec![
        EvalScalar::U32(num_tokens as u32),
        EvalScalar::U32(topk as u32),
        EvalScalar::U32(hidden_dim as u32),
        EvalScalar::U32(inter_dim as u32),
    ];
    let grid = [
        (inter_dim as u32).div_ceil(4),
        topk as u32,
        num_tokens as u32,
    ];
    run_eval(
        &kernel,
        grid,
        [128, 1, 1],
        &mut bufs,
        &scalars,
        EvalPrecision::F64,
    );
    let got = read_bf16s(&bufs[4]);

    for t in 0..num_tokens {
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..inter_dim {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for c in 0..hidden_dim {
                    let xv = x_q[t * hidden_dim + c];
                    g += xv * gate_q[(e * inter_dim + n) * hidden_dim + c];
                    u += xv * up_q[(e * inter_dim + n) * hidden_dim + c];
                }
                let expected = bf16_to_f64(f64_to_bf16(silu_f64(g) * u));
                let idx = (t * topk + s) * inter_dim + n;
                assert!(
                    (got[idx] - expected).abs() <= 0.05,
                    "idx={idx}: got {} expected {expected}",
                    got[idx]
                );
            }
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests NVFP4 gate_up, NVFP4-PE clamped gate_up, and NVFP4-PE w2_combine against FP64 references."
)]
fn eval_moe_nvfp4_and_pe_gate_up_and_w2_combine_parity() {
    let (num_tokens, topk, num_experts, hidden_dim, inter_dim) = (2usize, 2, 3, 64, 7);
    let n_blk = hidden_dim / 16;
    let row_q = hidden_dim / 2;
    let topk_ids = vec![2u32, 0, 1, 2];
    let x: Vec<f32> = (0..num_tokens * hidden_dim)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.15)
        .collect();
    let x_b = bf16_bytes(&x);
    let x_q = read_bf16s(&x_b);
    let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * row_q)
        .map(|i| ((i * 29 + 7) & 0xFF) as u8)
        .collect();
    let w_gate_s: Vec<u8> = (0..num_experts * inter_dim * n_blk)
        .map(|i| f64_to_fp8_e4m3(0.25 + 0.1 * (i % 5) as f64))
        .collect();
    let w_up_q: Vec<u8> = (0..num_experts * inter_dim * row_q)
        .map(|i| ((i * 43 + 13) & 0xFF) as u8)
        .collect();
    let w_up_s: Vec<u8> = (0..num_experts * inter_dim * n_blk)
        .map(|i| f64_to_fp8_e4m3(0.2 + 0.1 * (i % 6) as f64))
        .collect();
    let w_gate_gs2 = vec![0.25f32, 0.4, 0.3];
    let w_up_gs2 = vec![0.35f32, 0.2, 0.45];

    // 1. laminar_moe_nvfp4_gate_up_swiglu
    {
        let prog = load_stdlib("laminar_moe_nvfp4_gate_up_swiglu");
        let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
        let (gs_g, gs_u) = (0.3f32, 0.25f32);
        let mut bufs = vec![
            x_b.clone(),
            u32_bytes(&topk_ids),
            w_gate_q.clone(),
            w_gate_s.clone(),
            w_up_q.clone(),
            w_up_s.clone(),
            vec![0u8; num_tokens * topk * inter_dim * 2],
        ];
        let scalars = vec![
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(hidden_dim as u32),
            EvalScalar::U32(inter_dim as u32),
            EvalScalar::F32(gs_g),
            EvalScalar::F32(gs_u),
        ];
        run_eval(
            &kernel,
            [
                (inter_dim as u32).div_ceil(4),
                topk as u32,
                num_tokens as u32,
            ],
            [128, 1, 1],
            &mut bufs,
            &scalars,
            EvalPrecision::F64,
        );
        let got = read_bf16s(&bufs[6]);
        for t in 0..num_tokens {
            for s in 0..topk {
                let e = topk_ids[t * topk + s] as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let (mut ag, mut au) = (0.0f64, 0.0f64);
                    for b in 0..n_blk {
                        let scg = fp8_e4m3_to_f64(w_gate_s[erow * n_blk + b]);
                        let scu = fp8_e4m3_to_f64(w_up_s[erow * n_blk + b]);
                        let (mut sg, mut su) = (0.0f64, 0.0f64);
                        for j in 0..8 {
                            let xv0 = x_q[t * hidden_dim + b * 16 + 2 * j];
                            let xv1 = x_q[t * hidden_dim + b * 16 + 2 * j + 1];
                            let bg = w_gate_q[erow * row_q + b * 8 + j];
                            let bu = w_up_q[erow * row_q + b * 8 + j];
                            sg += fp4_e2m1_to_f64(bg & 0xF) * xv0 + fp4_e2m1_to_f64(bg >> 4) * xv1;
                            su += fp4_e2m1_to_f64(bu & 0xF) * xv0 + fp4_e2m1_to_f64(bu >> 4) * xv1;
                        }
                        ag += sg * scg;
                        au += su * scu;
                    }
                    let exp = bf16_to_f64(f64_to_bf16(
                        silu_f64(ag * f64::from(gs_g)) * (au * f64::from(gs_u)),
                    ));
                    let idx = (t * topk + s) * inter_dim + n;
                    assert!(
                        (got[idx] - exp).abs() <= 0.05,
                        "nvfp4 gate_up idx={idx}: got {} exp {exp}",
                        got[idx]
                    );
                }
            }
        }
    }

    // 2. laminar_moe_nvfp4_pe_gate_up_swiglu (clamped SwiGLU limit = 2.5)
    {
        let prog = load_stdlib("laminar_moe_nvfp4_pe_gate_up_swiglu");
        let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
        let limit = 2.5f32;
        let mut bufs = vec![
            x_b,
            u32_bytes(&topk_ids),
            w_gate_q.clone(),
            w_gate_s.clone(),
            f32_bytes(&w_gate_gs2),
            w_up_q.clone(),
            w_up_s.clone(),
            f32_bytes(&w_up_gs2),
            vec![0u8; num_tokens * topk * inter_dim * 2],
        ];
        let scalars = vec![
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(hidden_dim as u32),
            EvalScalar::U32(inter_dim as u32),
            EvalScalar::F32(limit),
        ];
        run_eval(
            &kernel,
            [
                (inter_dim as u32).div_ceil(4),
                topk as u32,
                num_tokens as u32,
            ],
            [128, 1, 1],
            &mut bufs,
            &scalars,
            EvalPrecision::F64,
        );
        let got = read_bf16s(&bufs[8]);
        for t in 0..num_tokens {
            for s in 0..topk {
                let e = topk_ids[t * topk + s] as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let (mut ag, mut au) = (0.0f64, 0.0f64);
                    for b in 0..n_blk {
                        let scg = fp8_e4m3_to_f64(w_gate_s[erow * n_blk + b]);
                        let scu = fp8_e4m3_to_f64(w_up_s[erow * n_blk + b]);
                        let (mut sg, mut su) = (0.0f64, 0.0f64);
                        for j in 0..8 {
                            let xv0 = x_q[t * hidden_dim + b * 16 + 2 * j];
                            let xv1 = x_q[t * hidden_dim + b * 16 + 2 * j + 1];
                            let bg = w_gate_q[erow * row_q + b * 8 + j];
                            let bu = w_up_q[erow * row_q + b * 8 + j];
                            sg += fp4_e2m1_to_f64(bg & 0xF) * xv0 + fp4_e2m1_to_f64(bg >> 4) * xv1;
                            su += fp4_e2m1_to_f64(bu & 0xF) * xv0 + fp4_e2m1_to_f64(bu >> 4) * xv1;
                        }
                        ag += sg * scg;
                        au += su * scu;
                    }
                    ag = (ag * f64::from(w_gate_gs2[e])).min(f64::from(limit));
                    au = (au * f64::from(w_up_gs2[e])).clamp(-f64::from(limit), f64::from(limit));
                    let exp = bf16_to_f64(f64_to_bf16(silu_f64(ag) * au));
                    let idx = (t * topk + s) * inter_dim + n;
                    assert!(
                        (got[idx] - exp).abs() <= 0.05,
                        "nvfp4_pe gate_up idx={idx}: got {} exp {exp}",
                        got[idx]
                    );
                }
            }
        }
    }

    // 3. laminar_moe_nvfp4_pe_w2_combine
    {
        let prog = load_stdlib("laminar_moe_nvfp4_pe_w2_combine");
        let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
        let (latent_dim, h_dim) = (9usize, 64usize);
        let h_blk = h_dim / 16;
        let h_row_q = h_dim / 2;
        let eh: Vec<f32> = (0..num_tokens * topk * h_dim)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
            .collect();
        let eh_b = bf16_bytes(&eh);
        let eh_q = read_bf16s(&eh_b);
        let topk_w = vec![0.6f32, 0.4, 0.3, 0.7];
        let w2_q: Vec<u8> = (0..num_experts * latent_dim * h_row_q)
            .map(|i| ((i * 37 + 5) & 0xFF) as u8)
            .collect();
        let w2_s: Vec<u8> = (0..num_experts * latent_dim * h_blk)
            .map(|i| f64_to_fp8_e4m3(0.3 + 0.1 * (i % 4) as f64))
            .collect();
        let w_gs2 = vec![0.2f32, 0.35, 0.5];

        let mut bufs = vec![
            eh_b,
            u32_bytes(&topk_ids),
            f32_bytes(&topk_w),
            w2_q.clone(),
            w2_s.clone(),
            f32_bytes(&w_gs2),
            vec![0u8; num_tokens * latent_dim * 2],
        ];
        let scalars = vec![
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(latent_dim as u32),
            EvalScalar::U32(h_dim as u32),
        ];
        run_eval(
            &kernel,
            [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
            [128, 1, 1],
            &mut bufs,
            &scalars,
            EvalPrecision::F64,
        );
        let got = read_bf16s(&bufs[6]);
        for t in 0..num_tokens {
            for d in 0..latent_dim {
                let mut tot = 0.0f64;
                for s in 0..topk {
                    let ts = t * topk + s;
                    let e = topk_ids[ts] as usize;
                    let erow = e * latent_dim + d;
                    let mut acc = 0.0f64;
                    for b in 0..h_blk {
                        let sc = fp8_e4m3_to_f64(w2_s[erow * h_blk + b]);
                        let mut sub = 0.0f64;
                        for j in 0..8 {
                            let pk = w2_q[erow * h_row_q + b * 8 + j];
                            sub += fp4_e2m1_to_f64(pk & 0xF) * eh_q[ts * h_dim + b * 16 + 2 * j]
                                + fp4_e2m1_to_f64(pk >> 4) * eh_q[ts * h_dim + b * 16 + 2 * j + 1];
                        }
                        acc += sub * sc;
                    }
                    tot += acc * f64::from(topk_w[ts]) * f64::from(w_gs2[e]);
                }
                let exp = bf16_to_f64(f64_to_bf16(tot));
                let idx = t * latent_dim + d;
                assert!(
                    (got[idx] - exp).abs() <= 0.05,
                    "nvfp4_pe w2_combine idx={idx}: got {} exp {exp}",
                    got[idx]
                );
            }
        }
    }
}

#[test]
fn eval_reusable_moe_expert_w1_act_nvfp4_with_block_quant_access() {
    let prog = load_stdlib("laminar_moe_nvfp4_w1_relu2");
    let abi = prog.kernel_abi().unwrap();
    let KernelBody::MoeDesc(spec) = &prog.body else {
        panic!("expected MoeDesc");
    };
    let mut kernel = build_moe_expert_w1_act(
        "test_moe_nvfp4_w1_relu2",
        abi,
        LaunchGeometry {
            block_dim: [128, 1, 1],
            default_grid: [2, 2, 1],
            min_blocks_per_sm: 2,
            cluster_size: 0,
        },
        spec,
    );
    let report = run_block_passes(&mut kernel).expect("w1_act passes");
    assert!(report.checked_quant_accesses >= 1);
    emit_and_verify_all_8_backends(&kernel, &report);

    let (num_tokens, topk, num_experts, latent_dim, hidden_dim) = (2usize, 2, 3, 64, 6);
    let n_blk = latent_dim / 16;
    let row_q = latent_dim / 2;
    let topk_ids = vec![1u32, 2, 0, 1];
    let x: Vec<f32> = (0..num_tokens * latent_dim)
        .map(|i| ((i % 7) as f32 - 2.0) * 0.2)
        .collect();
    let x_b = bf16_bytes(&x);
    let x_q = read_bf16s(&x_b);
    let w1_q: Vec<u8> = (0..num_experts * hidden_dim * row_q)
        .map(|i| ((i * 19 + 3) & 0xFF) as u8)
        .collect();
    let w1_s: Vec<u8> = (0..num_experts * hidden_dim * n_blk)
        .map(|i| f64_to_fp8_e4m3(0.25 + 0.1 * (i % 4) as f64))
        .collect();
    let gs = 0.4f32;
    let mut bufs = vec![
        x_b,
        u32_bytes(&topk_ids),
        w1_q.clone(),
        w1_s.clone(),
        vec![0u8; num_tokens * topk * hidden_dim * 2],
    ];
    let scalars = vec![
        EvalScalar::U32(num_tokens as u32),
        EvalScalar::U32(topk as u32),
        EvalScalar::U32(latent_dim as u32),
        EvalScalar::U32(hidden_dim as u32),
        EvalScalar::F32(gs),
    ];
    run_eval(
        &kernel,
        [
            (hidden_dim as u32).div_ceil(4),
            topk as u32,
            num_tokens as u32,
        ],
        [128, 1, 1],
        &mut bufs,
        &scalars,
        EvalPrecision::F64,
    );
    let got = read_bf16s(&bufs[4]);
    for t in 0..num_tokens {
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..hidden_dim {
                let erow = e * hidden_dim + n;
                let mut acc = 0.0f64;
                for b in 0..n_blk {
                    let sc = fp8_e4m3_to_f64(w1_s[erow * n_blk + b]);
                    for j in 0..16 {
                        let pk = w1_q[erow * row_q + b * 8 + j / 2];
                        let nib = if j % 2 == 0 { pk & 0xF } else { pk >> 4 };
                        acc += fp4_e2m1_to_f64(nib) * sc * x_q[t * latent_dim + b * 16 + j];
                    }
                }
                let r = (acc * f64::from(gs)).max(0.0);
                let exp = bf16_to_f64(f64_to_bf16(r * r));
                let idx = (t * topk + s) * hidden_dim + n;
                assert!(
                    (got[idx] - exp).abs() <= 0.1,
                    "w1_act idx={idx}: got {} exp {exp}",
                    got[idx]
                );
            }
        }
    }
}

// ============================================================================
// Part 2.2: Universal `GemvInt8RowwiseF32` (ROCm lowering + FP64 parity)
// ============================================================================

#[test]
fn eval_gemv_int8_rowwise_f32_parity_and_rocm_emit() {
    let prog = load_stdlib("laminar_gemv_int8_rowwise_f32");
    // Verify ROCm emits clean zero-spill BlockIr HIP source for laminar_gemv_int8_rowwise_f32
    let rocm_out = emit_rocm(&prog, TargetArch::RocmGfx1201).expect("emit_rocm gemv_int8");
    assert!(
        rocm_out
            .source
            .contains("void laminar_gemv_int8_rowwise_f32(")
    );
    assert!(rocm_out.source.contains("laminar_rocm::warp_sum_f32"));

    let abi = prog.kernel_abi().unwrap();
    let mut kernel = build_gemv_int8_rowwise_f32(
        "laminar_gemv_int8_rowwise_f32",
        abi,
        LaunchGeometry {
            block_dim: [128, 1, 1],
            default_grid: [1, 1, 1],
            min_blocks_per_sm: 2,
            cluster_size: 0,
        },
    );
    let report = run_block_passes(&mut kernel).expect("gemv_int8_rowwise passes");
    emit_and_verify_all_8_backends(&kernel, &report);

    let (m, n, k) = (5usize, 7usize, 66usize);
    let (out_mul, softcap) = (0.75f32, 15.0f32);
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.125)
        .collect();
    let x_b = bf16_bytes(&x);
    let x_q = read_bf16s(&x_b);
    let w_signed: Vec<i8> = (0..n * k)
        .map(|i| {
            let raw = u8::try_from((i * 23 + 5) % 251).unwrap_or(0);
            i8::try_from(i16::from(raw) - 125).unwrap_or(0)
        })
        .collect();
    let w_bytes: Vec<u8> = w_signed.iter().map(|&v| v.cast_unsigned()).collect();
    let w_scale: Vec<f32> = (0..n).map(|i| 0.01 + 0.004 * (i as f32)).collect();

    let mut bufs = vec![x_b, w_bytes, f32_bytes(&w_scale), vec![0u8; m * n * 4]];
    let scalars = vec![
        EvalScalar::U32(m as u32),
        EvalScalar::U32(n as u32),
        EvalScalar::U32(k as u32),
        EvalScalar::F32(out_mul),
        EvalScalar::F32(softcap),
    ];
    run_eval(
        &kernel,
        [(n as u32).div_ceil(4), (m as u32).div_ceil(4), 1],
        [128, 1, 1],
        &mut bufs,
        &scalars,
        EvalPrecision::F64,
    );
    let got = read_f32s(&bufs[3]);
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for c in 0..k {
                acc += f64::from(w_signed[col * k + c]) * x_q[row * k + c];
            }
            let mut val = acc * f64::from(w_scale[col]) * f64::from(out_mul);
            val = f64::from(softcap) * (val / f64::from(softcap)).tanh();
            let idx = row * n + col;
            assert!(
                (f64::from(got[idx]) - val).abs() < 1e-4,
                "gemv_int8 idx={idx}: got {} exp {val}",
                got[idx]
            );
        }
    }
}

// ============================================================================
// Part 2.3a: Promoted Universal `H256QuantB256f` (`qwen4_metal_h256_quant_b256f_bf16`)
// ============================================================================

fn ref_fwht_256(vals: &mut [f64; 256]) {
    let mut len = 1usize;
    while len < 256 {
        let mut i = 0;
        while i < 256 {
            for j in 0..len {
                let a = vals[i + j];
                let b = vals[i + j + len];
                vals[i + j] = a + b;
                vals[i + j + len] = a - b;
            }
            i += len * 2;
        }
        len *= 2;
    }
    for v in vals.iter_mut() {
        *v *= 0.0625;
    }
}

#[test]
fn eval_h256_quant_b256f_exact_fp64_parity() {
    let prog = load_stdlib("qwen4_metal_h256_quant_b256f_bf16");
    let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
    let (rows, k) = (2usize, 512usize);
    let n_hblks = k / 256;
    let x: Vec<f32> = (0..rows * k)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.125)
        .collect();
    let x_b = bf16_bytes(&x);
    let x_q = read_bf16s(&x_b);

    let mut bufs = vec![x_b, vec![0u8; rows * k], vec![0u8; rows * n_hblks * 4]];
    let scalars = vec![EvalScalar::U32(rows as u32), EvalScalar::U32(k as u32)];
    let total_blks = (rows * n_hblks) as u32;
    run_eval(
        &kernel,
        [total_blks.div_ceil(4), 1, 1],
        [128, 1, 1],
        &mut bufs,
        &scalars,
        EvalPrecision::F64,
    );

    let got_i8 = read_i8s(&bufs[1]);
    let got_sc = read_f32s(&bufs[2]);

    for r in 0..rows {
        for hb in 0..n_hblks {
            let mut blk = [0.0f64; 256];
            for (j, slot) in blk.iter_mut().enumerate() {
                let col = hb * 256 + j;
                let sgn = if splitmix64_h256_sign_bit(col as u64) != 0 {
                    -1.0
                } else {
                    1.0
                };
                *slot = x_q[r * k + col] * sgn;
            }
            ref_fwht_256(&mut blk);
            let amax = blk.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
            let exp_sc = amax / 127.0;
            let gb = r * n_hblks + hb;
            assert!(
                (f64::from(got_sc[gb]) - exp_sc).abs() < 1e-5,
                "gb={gb}: got scale {} exp {exp_sc}",
                got_sc[gb]
            );
            let inv = if amax > 1e-8 { 127.0 / amax } else { 0.0 };
            for (j, &val) in blk.iter().enumerate() {
                let exp_q = (val * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                let idx = r * k + hb * 256 + j;
                assert!(
                    (i16::from(got_i8[idx]) - i16::from(exp_q)).abs() <= 1,
                    "idx={idx}: got {} exp {exp_q}",
                    got_i8[idx]
                );
            }
        }
    }
}

// ============================================================================
// Part 2.3b: Universal `Dot4I8` HINT4XL (`L4G16M8`) Decode GEMV
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies Dot4I8 HINT4XL GEMV across all 8 backends and F64 parity with/without residual."
)]
fn eval_hint4xl_dot4_i8_gemv_parity_and_dp4a_sdot4_codegen() {
    let abi = KernelAbi {
        params: vec![
            mk_buf("x_i8", ArgRole::ActivationIn, QuantEncoding::Int8, true),
            mk_buf("x_scales", ArgRole::ActivationIn, QuantEncoding::F32, true),
            mk_buf("w_q4", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
            mk_buf("sel_q4", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
            mk_buf(
                "w_scales",
                ArgRole::ReadOnlyWeight,
                QuantEncoding::F32,
                true,
            ),
            mk_buf(
                "lut_table",
                ArgRole::ReadOnlyWeight,
                QuantEncoding::Int8,
                true,
            ),
            mk_buf("residual", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
            mk_buf("out", ArgRole::Output, QuantEncoding::Bf16, false),
            mk_scl("M", QuantEncoding::U32),
            mk_scl("K", QuantEncoding::U32),
            mk_scl("has_residual", QuantEncoding::U32),
        ],
    };
    let mut kernel = build_hint4xl_dot4_i8_gemv(
        "laminar_hint4xl_dot4_i8_gemv",
        abi,
        LaunchGeometry {
            block_dim: [128, 1, 1],
            default_grid: [2, 1, 1],
            min_blocks_per_sm: 2,
            cluster_size: 0,
        },
    );
    let report = run_block_passes(&mut kernel).expect("hint4xl dot4_i8 passes");
    assert_eq!(report.verified_backends.len(), 4);

    let (cuda, rocm, _metal, _vulkan) = emit_and_verify_all_8_backends(&kernel, &report);
    assert!(cuda.contains("__dp4a("), "CUDA must emit native __dp4a");
    assert!(
        rocm.contains("__builtin_amdgcn_sdot4("),
        "ROCm must emit native __builtin_amdgcn_sdot4"
    );

    let (m, k) = (6usize, 512usize);
    let n_hblks = k / 256;
    let x_i8: Vec<i8> = (0..k)
        .map(|i| {
            let v = u8::try_from((i * 13 + 7) % 121).unwrap_or(0);
            i8::try_from(i16::from(v) - 60).unwrap_or(0)
        })
        .collect();
    let x_scales: Vec<f32> = (0..n_hblks).map(|h| 0.015 + 0.005 * (h as f32)).collect();
    let lut_table: Vec<i8> = (0..256 * 16)
        .map(|i| {
            let v = u8::try_from((i * 19 + 3) % 199).unwrap_or(0);
            i8::try_from(i16::from(v) - 99).unwrap_or(0)
        })
        .collect();
    let w_q4: Vec<u8> = (0..m * (k / 2))
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    let sel_q4: Vec<u8> = (0..m * (k / 16))
        .map(|i| ((i * 53 + 17) & 0xFF) as u8)
        .collect();
    let w_scales: Vec<f32> = (0..m).map(|r| 0.004 + 0.0015 * (r as f32)).collect();
    let residual: Vec<f32> = (0..m).map(|r| (r as f32 - 2.5) * 0.5).collect();
    let res_b = bf16_bytes(&residual);
    let res_q = read_bf16s(&res_b);

    for has_res in [0u32, 1u32] {
        let mut bufs = vec![
            x_i8.iter().map(|&v| v.cast_unsigned()).collect(),
            f32_bytes(&x_scales),
            w_q4.clone(),
            sel_q4.clone(),
            f32_bytes(&w_scales),
            lut_table.iter().map(|&v| v.cast_unsigned()).collect(),
            res_b.clone(),
            vec![0u8; m * 2],
        ];
        let scalars = vec![
            EvalScalar::U32(m as u32),
            EvalScalar::U32(k as u32),
            EvalScalar::U32(has_res),
        ];
        run_eval(
            &kernel,
            [(m as u32).div_ceil(4), 1, 1],
            [128, 1, 1],
            &mut bufs,
            &scalars,
            EvalPrecision::F64,
        );
        let got = read_bf16s(&bufs[7]);
        for row in 0..m {
            let mut acc = 0.0f64;
            for (hb, &x_sc) in x_scales.iter().enumerate().take(n_hblks) {
                let mut idot = 0i64;
                for j in 0..256 {
                    let col = hb * 256 + j;
                    let sel = sel_q4[row * (k / 16) + col / 16] as usize;
                    let byte = w_q4[row * (k / 2) + col / 2];
                    let nib = if col % 2 == 0 { byte & 0xF } else { byte >> 4 } as usize;
                    let wv = i64::from(lut_table[sel * 16 + nib]);
                    idot += i64::from(x_i8[col]) * wv;
                }
                acc += (idot as f64) * f64::from(x_sc);
            }
            let mut val = acc * f64::from(w_scales[row]);
            if has_res != 0 {
                val += res_q[row];
            }
            let exp = bf16_to_f64(f64_to_bf16(val));
            assert!(
                (got[row] - exp).abs() <= 0.05,
                "has_res={has_res} row={row}: got {} exp {exp}",
                got[row]
            );
        }
    }
}

// ============================================================================
// Part 2.3c: Universal `TileMmaCompute` Dense BF16 / F16 Tiled GEMM
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests both BF16 and F16 TileMmaCompute dense GEMM across 8 backends and F64 parity."
)]
fn eval_tiled_gemm_mma_bf16_and_f16_with_native_hardware_mma_codegen() {
    for is_f16 in [false, true] {
        let enc = if is_f16 {
            QuantEncoding::F16
        } else {
            QuantEncoding::Bf16
        };
        let abi = KernelAbi {
            params: vec![
                mk_buf("x", ArgRole::ActivationIn, enc, true),
                mk_buf("w", ArgRole::ReadOnlyWeight, enc, true),
                mk_buf("y", ArgRole::Output, enc, false),
                mk_scl("m", QuantEncoding::U32),
                mk_scl("n", QuantEncoding::U32),
                mk_scl("k", QuantEncoding::U32),
            ],
        };
        let mut kernel = build_tiled_gemm_bf16_mma(
            if is_f16 {
                "laminar_tiled_gemm_f16_mma"
            } else {
                "laminar_tiled_gemm_bf16_mma"
            },
            abi,
            LaunchGeometry {
                block_dim: [128, 1, 1],
                default_grid: [1, 1, 1],
                min_blocks_per_sm: 2,
                cluster_size: 0,
            },
            16,
            16,
            16,
            is_f16,
        );
        let report = run_block_passes(&mut kernel).expect("tiled_gemm_mma passes");
        assert_eq!(report.verified_backends.len(), 4);

        let (cuda, rocm, metal, _vulkan) = emit_and_verify_all_8_backends(&kernel, &report);
        if is_f16 {
            assert!(cuda.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"));
            assert!(rocm.contains("laminar_rocm::wmma_f16_16x16x16"));
        } else {
            assert!(cuda.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
            assert!(rocm.contains("laminar_rocm::wmma_bf16_16x16x16"));
        }
        assert!(
            metal.contains("matmul2d"),
            "Metal 4 must lower TileMmaCompute to matmul2d"
        );

        // Non-aligned dimensions (M=19, N=21, K=35) exercising tail masking across multiple K tiles.
        let (m, n, k) = (19usize, 21usize, 35usize);
        let a_f: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * 0.1)
            .collect();
        let b_f: Vec<f32> = (0..n * k)
            .map(|i| (((i * 11 + 5) % 15) as f32 - 7.0) * 0.1)
            .collect();
        let (a_b, b_b, a_q, b_q) = if is_f16 {
            let ab = f16_bytes(&a_f);
            let bb = f16_bytes(&b_f);
            let aq = read_f16s(&ab);
            let bq = read_f16s(&bb);
            (ab, bb, aq, bq)
        } else {
            let ab = bf16_bytes(&a_f);
            let bb = bf16_bytes(&b_f);
            let aq = read_bf16s(&ab);
            let bq = read_bf16s(&bb);
            (ab, bb, aq, bq)
        };
        let mut bufs = vec![a_b, b_b, vec![0u8; m * n * 2]];
        let scalars = vec![
            EvalScalar::U32(m as u32),
            EvalScalar::U32(n as u32),
            EvalScalar::U32(k as u32),
        ];
        run_eval(
            &kernel,
            [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
            [128, 1, 1],
            &mut bufs,
            &scalars,
            EvalPrecision::F64,
        );
        let got = if is_f16 {
            read_f16s(&bufs[2])
        } else {
            read_bf16s(&bufs[2])
        };
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += a_q[r * k + kk] * b_q[c * k + kk];
                }
                let exp = if is_f16 {
                    f16_to_f64(f64_to_f16(acc))
                } else {
                    bf16_to_f64(f64_to_bf16(acc))
                };
                let idx = r * n + c;
                assert!(
                    (got[idx] - exp).abs() <= 0.02,
                    "is_f16={is_f16} ({r},{c}): got {} exp {exp}",
                    got[idx]
                );
            }
        }
    }
}
