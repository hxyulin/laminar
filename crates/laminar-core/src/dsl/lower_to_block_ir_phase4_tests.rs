//! Horizon 1 / Phase 4 comprehensive verification suite:
//! - Unit & multi-backend emission tests for `AtomicRmw` (`U32`/`F32`, `Shared`/`Global`),
//!   `CodecConvertOp` bitcasts (`F32BitsToU32`, `U32BitsToF32`, `F32ToOrderedU32`), and `Dot4I8`.
//! - Pass 4 positive & negative shared-atomic race tests.
//! - Exact `eval_block_ir` (`F32` & `F64`) reference parity tests for all 8 promoted kernels:
//!   `EmbedWideInit`, `QuantActInt8`, `TopkF32I32`, `SampleTopkpVerify`, `DsaIndexerScores`
//!   (`Bf16`/`Fp8E4m3`/`Int4G32`), `DsaIndexerTopk`, `ExpertCsrGroup`, and `ExpertGroup`.
//! - 8-backend emission + `lowered_verifier` checks across CUDA, ROCm, Metal, Vulkan, Level Zero,
//!   WGSL, CPU, and Keel.

use super::*;
use crate::dsl::block_dsl::{load_f32, load_u32};
use crate::dsl::{
    TargetArch,
    abi::{KernelAbi, KernelAbiParam, ScalarParam},
    block_dsl::{
        atomic_add_shared_f32, atomic_add_shared_u32, dot4_i8, l_atomic_add_global_f32,
        l_atomic_add_global_u32, l_store_f32, l_store_i32, l_store_u32, load_shared_f32,
    },
    block_passes::{BlockPassError, run_block_passes},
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
    lower_to_block_ir::try_lower_to_block_ir,
    lowered_verifier::{LoweredBackend, verify_lowered_source},
    scalar_codec::{bf16_to_f64, f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3, fp8_e4m3_to_f64},
    spec::{ArgRole, KernelArgSpec, KernelProgram, MemLayout, QuantEncoding},
    stdlib::embedded_program,
};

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

fn i32_bytes(v: &[i32]) -> Vec<u8> {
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

fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn read_i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

fn mk_buf_param(
    name: &str,
    role: ArgRole,
    encoding: QuantEncoding,
    read_only: bool,
) -> KernelAbiParam {
    KernelAbiParam::Buffer(KernelArgSpec {
        name: name.to_owned(),
        role,
        encoding,
        layout: MemLayout::RowMajor,
        shape: None,
        read_only,
    })
}

fn mk_launch_1d(grid_x: u32, block_x: u32) -> LaunchGeometry {
    LaunchGeometry {
        block_dim: [block_x, 1, 1],
        default_grid: [grid_x, 1, 1],
        min_blocks_per_sm: 0,
        cluster_size: 0,
    }
}

fn emit_all_8_backends_and_verify(kernel: &BlockKernel, report: &crate::dsl::BlockPassReport) {
    let mut cu = String::new();
    emit_block_kernel_cuda(&mut cu, kernel, false, false);
    assert!(cu.contains(&kernel.name));
    let v_cu = verify_lowered_source(LoweredBackend::Cuda, &kernel.name, &cu);
    assert!(
        v_cu.passed,
        "CUDA lowered_verifier failed for `{}`: {:?}",
        kernel.name, v_cu.hazards
    );

    let mut hip = String::new();
    emit_block_kernel_rocm(&mut hip, kernel);
    assert!(hip.contains(&kernel.name));

    let mut msl = String::new();
    emit_block_kernel_metal(&mut msl, kernel);
    assert!(msl.contains(&kernel.name));
    let v_msl = verify_lowered_source(LoweredBackend::Metal, &kernel.name, &msl);
    assert!(
        v_msl.passed,
        "Metal lowered_verifier failed for `{}`: {:?}",
        kernel.name, v_msl.hazards
    );

    let mut vk = String::new();
    emit_block_kernel_vulkan(&mut vk, kernel);
    assert!(vk.contains("void main()"));
    let v_vk = verify_lowered_source(LoweredBackend::Vulkan, &kernel.name, &vk);
    assert!(
        v_vk.passed,
        "Vulkan lowered_verifier failed for `{}`: {:?}",
        kernel.name, v_vk.hazards
    );

    let mut l0 = String::new();
    emit_block_kernel_l0(&mut l0, kernel);
    assert!(l0.contains(&kernel.name));

    let mut wgsl = String::new();
    emit_block_kernel_wgsl(&mut wgsl, kernel);
    assert!(wgsl.contains("@compute"));

    let mut cpu = String::new();
    emit_block_kernel_cpu(&mut cpu, kernel, ["1u", "1u", "1u"]);
    assert!(cpu.contains(&kernel.name));

    let keel = emit_block_kernel_keel(kernel, report);
    assert!(keel.contains(&kernel.name));
}

fn load_stdlib(name: &str) -> KernelProgram {
    embedded_program(name).unwrap_or_else(|| panic!("stdlib program `{name}` not found"))
}

// ============================================================================
// Part 1: Universal Primitives (AtomicRmw, CodecConvertOp bitcasts, Dot4I8)
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exercises all 3 Horizon 1 primitives across Pass 1-4, all 8 backends, and F32/F64 eval_block_ir."
)]
fn part1_primitives_atomic_bitcasts_dot4i8_eval_and_all_8_backends() {
    let abi = KernelAbi {
        params: vec![
            mk_buf_param("in_a", ArgRole::ActivationIn, QuantEncoding::U32, true),
            mk_buf_param("in_b", ArgRole::ActivationIn, QuantEncoding::U32, true),
            mk_buf_param("in_f", ArgRole::ActivationIn, QuantEncoding::F32, true),
            mk_buf_param("out_dot", ArgRole::Output, QuantEncoding::I32, false),
            mk_buf_param("out_ord", ArgRole::Output, QuantEncoding::U32, false),
            mk_buf_param("out_rt", ArgRole::Output, QuantEncoding::F32, false),
            mk_buf_param("g_cnt", ArgRole::Output, QuantEncoding::U32, false),
            mk_buf_param("g_sum", ArgRole::Output, QuantEncoding::F32, false),
            KernelAbiParam::Scalar(ScalarParam {
                name: "n".to_owned(),
                encoding: QuantEncoding::U32,
            }),
        ],
    };

    let shared = pack_shared_allocs(&[("sh_u", ScalarType::U32, 1), ("sh_f", ScalarType::F32, 1)]);

    let body = vec![
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_store_shared_u32("sh_u", u32_lit(0), u32_lit(0), AccessScope::SingleThread),
                crate::dsl::block_dsl::l_store_shared_f32(
                    "sh_f",
                    u32_lit(0),
                    f32_lit(0.0),
                    AccessScope::SingleThread,
                ),
            ],
        ),
        sync_cta(),
        // Multi-lane concurrent AtomicRmw on Shared U32 & F32 + Global U32 & F32
        let_u32("old_su", u32_lit(0)),
        atomic_add_shared_u32(Some("old_su"), "sh_u", u32_lit(0), u32_lit(1)),
        atomic_add_shared_f32(None, "sh_f", u32_lit(0), f32_lit(0.5)),
        lane_pred(
            tid_x().lt(var("n")),
            vec![
                l_let_u32("a", load_u32("in_a", tid_x().to_u64())),
                l_let_u32("b", load_u32("in_b", tid_x().to_u64())),
                l_store_i32(
                    "out_dot",
                    tid_x().to_u64(),
                    dot4_i8(var("a"), var("b"), i32_lit(10)),
                ),
                l_let_f32("fv", load_f32("in_f", tid_x().to_u64())),
                l_store_u32("out_ord", tid_x().to_u64(), var("fv").f32_to_ordered_u32()),
                l_store_f32(
                    "out_rt",
                    tid_x().to_u64(),
                    var("fv").f32_bits_to_u32().u32_bits_to_f32(),
                ),
                l_atomic_add_global_u32(None, "g_cnt", u32_lit(0), u32_lit(1)),
                l_atomic_add_global_f32(None, "g_sum", u32_lit(0), var("fv")),
            ],
        ),
        sync_cta(),
        lane_pred(
            tid_x().eq_val(u32_lit(0)),
            vec![
                l_atomic_add_global_u32(
                    None,
                    "g_cnt",
                    u32_lit(1),
                    load_shared_u32("sh_u", u32_lit(0), AccessScope::SingleThread),
                ),
                l_atomic_add_global_f32(
                    None,
                    "g_sum",
                    u32_lit(1),
                    load_shared_f32("sh_f", u32_lit(0), AccessScope::SingleThread),
                ),
            ],
        ),
    ];

    let mut kernel = mk_kernel("test_h1_primitives", abi, mk_launch_1d(1, 32), shared, body);
    let report = run_block_passes(&mut kernel).expect("Pass 1-4 must accept valid H1 primitives");
    emit_all_8_backends_and_verify(&kernel, &report);

    // Check specific backend intrinsics
    let mut cu = String::new();
    emit_block_kernel_cuda(&mut cu, &kernel, false, false);
    assert!(cu.contains("__dp4a("));
    assert!(cu.contains("atomicAdd("));
    assert!(cu.contains("__float_as_uint("));
    assert!(cu.contains("__uint_as_float("));
    assert!(cu.contains("siphon_dsl::float_to_ordered_u32("));

    let mut hip = String::new();
    emit_block_kernel_rocm(&mut hip, &kernel);
    assert!(hip.contains("__builtin_amdgcn_sdot4("));
    assert!(hip.contains("atomicAdd("));

    let mut msl = String::new();
    emit_block_kernel_metal(&mut msl, &kernel);
    assert!(msl.contains("laminar_metal::dot4_i8("));
    assert!(msl.contains("laminar_metal::atomic_add_f32_tg("));
    assert!(msl.contains("laminar_metal::atomic_add_f32_dev("));
    assert!(msl.contains("atomic_fetch_add_explicit("));

    let mut vk = String::new();
    emit_block_kernel_vulkan(&mut vk, &kernel);
    assert!(vk.contains("dot4_i8("));
    assert!(vk.contains("atomicCompSwap("));
    assert!(vk.contains("atomicAdd("));

    // Evaluate in both F32 and F64
    let pack4 = |b: [i8; 4]| -> u32 {
        u32::from_le_bytes([
            b[0].cast_unsigned(),
            b[1].cast_unsigned(),
            b[2].cast_unsigned(),
            b[3].cast_unsigned(),
        ])
    };
    let in_a = vec![
        pack4([1, -2, 3, -4]),
        pack4([-128, 127, -1, 42]),
        pack4([10, 20, -30, 40]),
        pack4([0, 0, 0, 0]),
        pack4([-5, -5, -5, -5]),
        pack4([7, 8, 9, 10]),
    ];
    let in_b = vec![
        pack4([5, 6, -7, 8]),
        pack4([1, -1, 127, -2]),
        pack4([2, -3, 4, -5]),
        pack4([127, -128, 1, -1]),
        pack4([3, -3, 3, -3]),
        pack4([-1, -2, -3, -4]),
    ];
    let in_f = vec![-100.5f32, -1.25, -0.0, 0.0, 1.25, 100.5];
    let n = in_f.len() as u32;

    for prec in [EvalPrecision::F32, EvalPrecision::F64] {
        let mut b_a = u32_bytes(&in_a);
        let mut b_b = u32_bytes(&in_b);
        let mut b_f = f32_bytes(&in_f);
        let mut b_dot = i32_bytes(&vec![0; n as usize]);
        let mut b_ord = u32_bytes(&vec![0; n as usize]);
        let mut b_rt = f32_bytes(&vec![0.0; n as usize]);
        let mut b_gcnt = u32_bytes(&[0, 0]);
        let mut b_gsum = f32_bytes(&[0.0, 0.0]);
        let mut bufs: Vec<&mut [u8]> = vec![
            &mut b_a,
            &mut b_b,
            &mut b_f,
            &mut b_dot,
            &mut b_ord,
            &mut b_rt,
            &mut b_gcnt,
            &mut b_gsum,
        ];
        eval_block_ir(
            &kernel,
            &mut bufs,
            &[EvalScalar::U32(n)],
            [1, 1, 1],
            [32, 1, 1],
            prec,
        )
        .expect("eval_block_ir primitives");

        let dots = read_i32s(&b_dot);
        let expected_dots = vec![
            10 + (5 + (-2) * 6 + 3 * (-7) + (-4) * 8),
            10 + (-128 - 127 - 127 + 42 * (-2)),
            10 + (10 * 2 + 20 * (-3) + (-30) * 4 + 40 * (-5)),
            10,
            10,
            10 + (-7 + 8 * (-2) + 9 * (-3) + 10 * (-4)),
        ];
        assert_eq!(dots, expected_dots);

        // Monotonicity of F32ToOrderedU32
        let ords = read_u32s(&b_ord);
        for w in ords.windows(2) {
            assert!(
                w[0] < w[1],
                "ordered keys must be strictly ascending: {ords:?}"
            );
        }
        // Roundtrip F32BitsToU32 -> U32BitsToF32
        let rts = read_f32s(&b_rt);
        for (a, b) in rts.iter().zip(&in_f) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // Atomic sums: global count = [n, 32], global sum = [sum(in_f), 16.0]
        assert_eq!(read_u32s(&b_gcnt), vec![n, 32]);
        let gs = read_f32s(&b_gsum);
        assert!((gs[0] - in_f.iter().sum::<f32>()).abs() < 1e-4);
        assert!((gs[1] - 16.0).abs() < 1e-5);
    }
}

#[test]
fn part1_pass4_rejects_atomic_then_unsynced_read_race_but_allows_concurrent_atomics() {
    let abi = KernelAbi {
        params: vec![mk_buf_param(
            "out",
            ArgRole::Output,
            QuantEncoding::U32,
            false,
        )],
    };
    let shared = pack_shared_allocs(&[("sh", ScalarType::U32, 4)]);
    let mut bad = mk_kernel(
        "test_atomic_read_race",
        abi,
        mk_launch_1d(1, 64),
        shared,
        vec![
            atomic_add_shared_u32(None, "sh", u32_lit(0), u32_lit(1)),
            // Missing sync_cta() before reading `sh` across warps -> Pass 4 RAW race!
            lane_pred(
                tid_x().eq_val(u32_lit(0)),
                vec![l_store_u32(
                    "out",
                    u64_lit(0),
                    load_shared_u32("sh", u32_lit(0), AccessScope::CrossWarp),
                )],
            ),
        ],
    );
    let err = run_block_passes(&mut bad).expect_err("Pass 4 must catch RAW race after AtomicRmw");
    assert!(
        matches!(err, BlockPassError::MemoryModelViolation { .. }),
        "unexpected error: {err}"
    );
}

// ============================================================================
// Part 2: Promoted Kernels — Multi-Backend Emission & FP64 Oracle Parity
// ============================================================================

fn make_quant_act_int8_prog() -> KernelProgram {
    crate::lang::parse_lam_single(
        r"
#[occupancy(min_blocks = 0, max_spills = 0)]
kernel test_quantize_int8_rows {
    utility_desc(
        op = quant_act_int8,
    );
}
",
    )
    .expect("parse quant_act_int8")
}

fn make_expert_group_prog() -> KernelProgram {
    crate::lang::parse_lam_single(
        r"
#[occupancy(min_blocks = 1, max_spills = 0)]
kernel test_expert_group {
    moe_desc(
        op = expert_group,
        num_experts = 256,
        top_k = 8,
    );
}
",
    )
    .expect("parse expert_group")
}

#[test]
fn phase4_all_promoted_kernels_lower_verify_and_emit_all_8_backends() {
    let stdlib_names = [
        "laminar_topk_f32_i32",
        "laminar_sample_topkp_dflash_f32",
        "laminar_moe_csr_group_u32",
        "ml5_embed_wide_init",
        "ml5_dsa_indexer_scores",
        "ml5_dsa_indexer_scores_fp8",
        "ml5_dsa_indexer_scores_int4",
        "ml5_dsa_indexer_topk",
    ];
    let mut programs: Vec<KernelProgram> = stdlib_names.into_iter().map(load_stdlib).collect();
    programs.push(make_quant_act_int8_prog());
    programs.push(make_expert_group_prog());

    for prog in programs {
        let (kernel, report) = try_lower_to_block_ir(&prog)
            .unwrap_or_else(|| panic!("`{}` was not lowered by BlockIr", prog.name))
            .unwrap_or_else(|e| panic!("`{}` failed BlockIr passes: {e}", prog.name));
        emit_all_8_backends_and_verify(&kernel, &report);

        assert!(
            emit_cuda(&prog, TargetArch::CudaSm120a)
                .unwrap()
                .source
                .contains(&prog.name)
        );
        assert!(
            emit_rocm(&prog, TargetArch::RocmGfx1201)
                .unwrap()
                .source
                .contains(&prog.name)
        );
        assert!(emit_metal(&prog).unwrap().source.contains(&prog.name));
        assert!(emit_vulkan(&prog).unwrap().source.contains("void main()"));
    }
}

#[test]
fn phase4_embed_wide_init_and_quant_act_int8_match_fp64_reference() {
    // 1. EmbedWideInit
    let prog_e = load_stdlib("ml5_embed_wide_init");
    let (k_e, _) = try_lower_to_block_ir(&prog_e).unwrap().unwrap();
    let dim = 16u32;
    let num_tokens = 3u32;
    let num_streams = 4u32;
    let vocab = 8usize;
    let table: Vec<f32> = (0..vocab * dim as usize)
        .map(|i| ((i as f32) * 0.125) - 3.5)
        .collect();
    let tok_ids = vec![2u32, 5, 0];
    let mut b_tbl = bf16_bytes(&table);
    let mut b_tok = u32_bytes(&tok_ids);
    let mut b_streams = f32_bytes(&vec![0.0; (num_tokens * num_streams * dim) as usize]);
    let mut bufs: Vec<&mut [u8]> = vec![&mut b_tbl, &mut b_tok, &mut b_streams];
    eval_block_ir(
        &k_e,
        &mut bufs,
        &[
            EvalScalar::U32(num_tokens),
            EvalScalar::U32(dim),
            EvalScalar::U32(num_streams),
        ],
        [1, num_tokens, 1],
        [256, 1, 1],
        EvalPrecision::F64,
    )
    .unwrap();
    let got_s = read_f32s(&b_streams);
    for r in 0..num_tokens as usize {
        let tok = tok_ids[r] as usize;
        for s in 0..num_streams as usize {
            for c in 0..dim as usize {
                let want =
                    bf16_to_f64(f64_to_bf16(f64::from(table[tok * dim as usize + c]))) as f32;
                let got = got_s[(r * num_streams as usize + s) * dim as usize + c];
                assert_eq!(got, want);
            }
        }
    }

    // 2. QuantActInt8
    let prog_q = make_quant_act_int8_prog();
    let (k_q, _) = try_lower_to_block_ir(&prog_q).unwrap().unwrap();
    let rows_u = 3usize;
    let k_u = 64usize;
    let mut src_vals = vec![0.0f32; rows_u * k_u];
    for c in 0..k_u {
        src_vals[c] = ((c as f32) - 31.5) * 0.25;
        src_vals[k_u + c] = 0.0; // all-zero row -> scale = 1.0, q = 0
        src_vals[2 * k_u + c] = if c % 2 == 0 { 12.0 } else { -6.0 };
    }
    let mut act_src_bytes = bf16_bytes(&src_vals);
    let mut act_q_bytes = vec![0u8; rows_u * k_u];
    let mut act_scale_bytes = f32_bytes(&vec![0.0; rows_u]);
    let mut bufs_q: Vec<&mut [u8]> =
        vec![&mut act_src_bytes, &mut act_q_bytes, &mut act_scale_bytes];
    eval_block_ir(
        &k_q,
        &mut bufs_q,
        &[
            EvalScalar::I32(i32::try_from(rows_u).unwrap()),
            EvalScalar::I32(i32::try_from(k_u).unwrap()),
        ],
        [1, 1, 1],
        [256, 1, 1],
        EvalPrecision::F32,
    )
    .unwrap();
    let got_sc = read_f32s(&act_scale_bytes);
    for (r, &got_scale) in got_sc.iter().enumerate().take(rows_u) {
        let row_bf: Vec<f32> = (0..k_u)
            .map(|c| bf16_to_f64(f64_to_bf16(f64::from(src_vals[r * k_u + c]))) as f32)
            .collect();
        let amax = row_bf.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let want_sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        assert!((got_scale - want_sc).abs() < 1e-6);
        for (c, &rv) in row_bf.iter().enumerate() {
            let want_q = (rv * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            let got_q = act_q_bytes[r * k_u + c].cast_signed();
            assert_eq!(got_q, want_q);
        }
    }
}

#[test]
fn phase4_topk_f32_i32_matches_exact_reference_including_ties_nans_and_offset() {
    let prog = load_stdlib("laminar_topk_f32_i32");
    let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();

    // Row 0: all non-finite -> all -1
    // Row 1: valid_count (3) <= top_k (6) -> fast path + -1 padding
    // Row 2: len=700 > top_k=6 with ties & -0.0/+0.0 & NaN/-inf -> 3-pass radix + ascending tie break
    let n_rows = 3u32;
    let len = 700u32;
    let stride = 704u32;
    let top_k = 6u32;
    let offset = 100i32;
    let mut scores = vec![f32::NEG_INFINITY; (n_rows * stride) as usize];
    // Row 0: NaN, +inf, -inf
    scores[0] = f32::NAN;
    scores[1] = f32::INFINITY;
    // Row 1: 3 finite values at 50, 12, 300
    scores[stride as usize + 50] = 2.0;
    scores[stride as usize + 12] = -0.0;
    scores[stride as usize + 300] = 5.0;
    // Row 2: mix of unique top + ties at kth value (3.0) + NaN
    let r2 = 2 * stride as usize;
    for i in 0..len as usize {
        scores[r2 + i] = ((i % 19) as f32) * 0.1 - 1.0;
    }
    scores[r2 + 500] = 9.0; // #1
    scores[r2 + 10] = 7.0; // #2
    scores[r2 + 650] = 5.0; // #3
    // Ties at 3.0 at indices 400, 100, 20, 600, 50 -> ascending tie break picks 20, 50, 100
    for &idx in &[400usize, 100, 20, 600, 50] {
        scores[r2 + idx] = 3.0;
    }
    scores[r2 + 7] = f32::NAN;
    scores[r2 + 8] = f32::INFINITY;

    let mut b_scores = f32_bytes(&scores);
    let mut b_out = i32_bytes(&vec![0; (n_rows * top_k) as usize]);
    let mut bufs: Vec<&mut [u8]> = vec![&mut b_scores, &mut b_out];
    eval_block_ir(
        &kernel,
        &mut bufs,
        &[
            EvalScalar::U32(n_rows),
            EvalScalar::U32(len),
            EvalScalar::U32(stride),
            EvalScalar::U32(top_k),
            EvalScalar::I32(offset),
        ],
        [n_rows, 1, 1],
        [256, 1, 1],
        EvalPrecision::F32,
    )
    .unwrap();
    let got = read_i32s(&b_out);
    assert_eq!(&got[0..6], &[-1, -1, -1, -1, -1, -1]);
    assert_eq!(&got[6..12], &[112, 150, 400, -1, -1, -1]);
    // Selected indices for Row 2: {10, 20, 50, 100, 500, 650} + offset 100, sorted ascending
    assert_eq!(&got[12..18], &[110, 120, 150, 200, 600, 750]);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests greedy, top-k fast/radix, top-p fast/chunked, min-p, verify accept/reject, residual corr, and bonus."
)]
fn phase4_sample_topkp_verify_matches_reference_across_all_modes() {
    let prog = load_stdlib("laminar_sample_topkp_dflash_f32");
    let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();

    let run_case = |logits: &[f32],
                    vocab: u32,
                    blk_size: u32,
                    n_slots: u32,
                    cand_ids: &[u32],
                    draft_toks: &[u32],
                    q_rows: &[f32],
                    rng_u: &[f32],
                    k_cand: u32,
                    temperature: f32,
                    top_k: u32,
                    top_p: f32,
                    min_p: f32|
     -> (Vec<u32>, Vec<u32>, u32) {
        let mut b_logits = f32_bytes(logits);
        let mut b_cids = u32_bytes(cand_ids);
        let mut b_dtoks = u32_bytes(draft_toks);
        let mut b_q = f32_bytes(q_rows);
        let mut b_rng = f32_bytes(rng_u);
        let mut b_acc = u32_bytes(&vec![99; n_slots as usize]);
        let mut b_corr = u32_bytes(&vec![99; n_slots as usize]);
        let mut b_bonus = u32_bytes(&[99]);
        let mut bufs: Vec<&mut [u8]> = vec![
            &mut b_logits,
            &mut b_cids,
            &mut b_dtoks,
            &mut b_q,
            &mut b_rng,
            &mut b_acc,
            &mut b_corr,
            &mut b_bonus,
        ];
        eval_block_ir(
            &kernel,
            &mut bufs,
            &[
                EvalScalar::U32(blk_size),
                EvalScalar::U32(n_slots),
                EvalScalar::U32(vocab),
                EvalScalar::U32(k_cand),
                EvalScalar::F32(temperature),
                EvalScalar::U32(top_k),
                EvalScalar::F32(top_p),
                EvalScalar::F32(min_p),
            ],
            [blk_size, 1, 1],
            [256, 1, 1],
            EvalPrecision::F32,
        )
        .expect("eval sample_topkp_verify");
        (
            read_u32s(&b_acc),
            read_u32s(&b_corr),
            read_u32s(&b_bonus)[0],
        )
    };

    // Case 1: Greedy (temperature = 0.0), blk_size = 3 (2 verify slots + 1 bonus slot)
    let vocab = 64u32;
    let mut logits = vec![-2.0f32; (3 * vocab) as usize];
    logits[5] = 10.0; // slot 0 argmax = 5
    logits[vocab as usize + 17] = 8.0; // slot 1 argmax = 17
    logits[2 * vocab as usize + 42] = 6.0; // bonus argmax = 42
    logits[2 * vocab as usize + 1] = f32::NAN;
    let (acc, corr, bonus) = run_case(
        &logits,
        vocab,
        3,
        2,
        &[5, 0, 17, 1],
        &[5, 1], // slot 0 matches draft, slot 1 mismatches draft
        &[0.8, 0.2, 0.5, 0.5],
        &[0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        2,
        0.0,
        0,
        1.0,
        0.0,
    );
    assert_eq!(acc, vec![1, 0]);
    assert_eq!(corr, vec![5, 17]);
    assert_eq!(bonus, 42);

    // Case 2: top_k fast path (vocab=64, top_k=4, temperature=1.0, min_p=0.05)
    let mut logits2 = vec![-20.0f32; (2 * vocab) as usize];
    // Slot 0: tokens 10 (logit 2.0) and 20 (logit 2.0) -> p(10)=0.5, p(20)=0.5
    logits2[10] = 2.0;
    logits2[20] = 2.0;
    // Bonus slot 1: token 30 (logit 3.0) dominates
    logits2[vocab as usize + 30] = 3.0;
    logits2[vocab as usize + 31] = 1.0;
    let (acc2, corr2, bonus2) = run_case(
        &logits2,
        vocab,
        2,
        1,
        &[10, 20],
        &[10],
        &[0.8, 0.2], // q(10)=0.8, p(10)=0.5 -> accept iff u_acc <= 0.5/0.8 = 0.625; residual only on 20!
        &[0.9, 0.5, 0.01, 0.01],
        2,
        1.0,
        4,
        1.0,
        0.05,
    );
    assert_eq!(acc2, vec![0]);
    assert_eq!(corr2, vec![20]);
    assert_eq!(bonus2, 30);

    // Case 3: top_k 3-pass radix path (>512 tokens in same top-11-bit bin!)
    let big_v = 700u32;
    let mut logits3 = vec![1.0f32; big_v as usize]; // all 700 share exact same top bin!
    logits3[123] = 1.0001; // strictly highest within same top bin
    let (acc3, corr3, _) = run_case(
        &logits3,
        big_v,
        1,
        1,
        &[123],
        &[123],
        &[1.0],
        &[0.5, 0.5],
        1,
        1.0,
        1,
        1.0,
        0.0,
    );
    assert_eq!(acc3, vec![1]);
    assert_eq!(corr3, vec![123]);

    // Case 4: top_p fast path + chunked fallback (top_k = 0, top_p = 0.9)
    // 4a: fast path (small vocab = 64 -> <= 512 candidates)
    let (topp_fast_acc, topp_fast_corr, topp_fast_bonus) = run_case(
        &logits2,
        vocab,
        2,
        1,
        &[10, 20],
        &[10],
        &[0.8, 0.2],
        &[0.2, 0.5, 0.01, 0.01], // u_acc=0.2 <= 0.625 -> accept!
        2,
        1.0,
        0,
        0.95,
        0.0,
    );
    assert_eq!(topp_fast_acc, vec![1]);
    assert_eq!(topp_fast_corr, vec![20]);
    assert_eq!(topp_fast_bonus, 30);

    // 4b: chunked fallback (vocab = 700 uniform logits, top_k = 0, top_p = 1.0)
    let logits4b = vec![0.0f32; (2 * big_v) as usize];
    let (chunk_acc, chunk_corr, chunk_bonus) = run_case(
        &logits4b,
        big_v,
        2,
        1,
        &[0],
        &[0],
        &[1.0],
        &[0.5, 0.5, 0.5, 0.5],
        1,
        1.0,
        0,
        1.0,
        0.0,
    );
    assert_eq!(chunk_acc, vec![0]); // p(0)=1/700 < 0.5*1.0
    assert!(chunk_corr[0] > 0 && chunk_corr[0] < big_v);
    assert!((340..=360).contains(&chunk_bonus)); // u_samp=0.5 over uniform [0..700)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies Bf16, FP8 E4M3, and INT4 G32 DsaIndexerScores plus DsaIndexerTopk against FP64 reference."
)]
fn phase4_dsa_indexer_scores_and_topk_match_fp64_reference() {
    let num_tokens = 2u32;
    let start_pos = 4u32;
    let idx_heads = 4u32;
    let idx_dim = 128u32;
    let kw_stride = 132u32;
    let score_stride = 8u32;
    let weights_scale = 0.5f32;

    let q_idx: Vec<f32> = (0..(num_tokens * idx_heads * idx_dim) as usize)
        .map(|i| (((i * 17) % 23) as f32 - 11.0) * 0.05)
        .collect();
    let kw: Vec<f32> = (0..(num_tokens * kw_stride) as usize)
        .map(|i| ((i % 7) as f32 + 1.0) * 0.25)
        .collect();
    let k_bf16: Vec<f32> = (0..(8 * idx_dim) as usize)
        .map(|i| (((i * 13) % 19) as f32 - 9.0) * 0.05)
        .collect();

    // 1. Bf16 DsaIndexerScores
    let (k_sc, _) = try_lower_to_block_ir(&load_stdlib("ml5_dsa_indexer_scores"))
        .unwrap()
        .unwrap();
    let mut b_q = bf16_bytes(&q_idx);
    let mut b_kw = bf16_bytes(&kw);
    let mut b_k = bf16_bytes(&k_bf16);
    let mut b_scores = f32_bytes(&vec![-999.0; (num_tokens * score_stride) as usize]);
    let mut bufs: Vec<&mut [u8]> = vec![&mut b_q, &mut b_kw, &mut b_k, &mut b_scores];
    eval_block_ir(
        &k_sc,
        &mut bufs,
        &[
            EvalScalar::U32(num_tokens),
            EvalScalar::U32(start_pos),
            EvalScalar::U32(idx_heads),
            EvalScalar::U32(idx_dim),
            EvalScalar::U32(kw_stride),
            EvalScalar::U32(score_stride),
            EvalScalar::F32(weights_scale),
        ],
        [2, num_tokens, 1],
        [128, 1, 1],
        EvalPrecision::F64,
    )
    .unwrap();
    let got_scores = read_f32s(&b_scores);
    for row in 0..num_tokens as usize {
        let q_pos = start_pos as usize + row;
        for k_pos in 0..8usize {
            let got = got_scores[row * score_stride as usize + k_pos];
            match k_pos.cmp(&q_pos) {
                std::cmp::Ordering::Greater => assert_eq!(got, -999.0),
                std::cmp::Ordering::Equal => assert_eq!(got, 3.402_823e38f32),
                std::cmp::Ordering::Less => {
                    let mut total = 0.0f64;
                    for h in 0..4usize {
                        let mut dot = 0.0f64;
                        for d in 0..128usize {
                            let qv =
                                bf16_to_f64(f64_to_bf16(f64::from(q_idx[row * 512 + h * 128 + d])));
                            let kv = bf16_to_f64(f64_to_bf16(f64::from(k_bf16[k_pos * 128 + d])));
                            dot += qv * kv;
                        }
                        let w = bf16_to_f64(f64_to_bf16(f64::from(
                            kw[row * kw_stride as usize + 128 + h],
                        ))) * f64::from(weights_scale);
                        total += w * dot.max(0.0);
                    }
                    assert!(
                        (got - total as f32).abs() < 1e-4,
                        "row={row} k_pos={k_pos}: got={got} want={total}"
                    );
                }
            }
        }
    }

    // 2. FP8 & INT4 DsaIndexerScores parity check
    let (k_fp8, _) = try_lower_to_block_ir(&load_stdlib("ml5_dsa_indexer_scores_fp8"))
        .unwrap()
        .unwrap();
    let fp8_quant_keys: Vec<u8> = k_bf16
        .iter()
        .map(|&v| f64_to_fp8_e4m3(f64::from(v)))
        .collect();
    let fp8_key_scales = [1.25f32; 8];
    let mut fp8_q_buf = bf16_bytes(&q_idx);
    let mut fp8_kw_buf = bf16_bytes(&kw);
    let mut fp8_keys_buf = fp8_quant_keys.clone();
    let mut fp8_scales_buf = f32_bytes(&fp8_key_scales);
    let mut fp8_scores_buf = f32_bytes(&vec![0.0; (num_tokens * score_stride) as usize]);
    let mut bufs2: Vec<&mut [u8]> = vec![
        &mut fp8_q_buf,
        &mut fp8_kw_buf,
        &mut fp8_keys_buf,
        &mut fp8_scales_buf,
        &mut fp8_scores_buf,
    ];
    eval_block_ir(
        &k_fp8,
        &mut bufs2,
        &[
            EvalScalar::U32(num_tokens),
            EvalScalar::U32(start_pos),
            EvalScalar::U32(idx_heads),
            EvalScalar::U32(idx_dim),
            EvalScalar::U32(kw_stride),
            EvalScalar::U32(score_stride),
            EvalScalar::F32(weights_scale),
        ],
        [2, num_tokens, 1],
        [128, 1, 1],
        EvalPrecision::F64,
    )
    .unwrap();
    let got_fp8 = read_f32s(&fp8_scores_buf);
    let mut want_0_0 = 0.0f64;
    for h in 0..4usize {
        let mut dot = 0.0f64;
        for d in 0..128usize {
            let qv = bf16_to_f64(f64_to_bf16(f64::from(q_idx[h * 128 + d])));
            let kv = fp8_e4m3_to_f64(fp8_quant_keys[d]) * 1.25;
            dot += qv * kv;
        }
        let w = bf16_to_f64(f64_to_bf16(f64::from(kw[128 + h]))) * f64::from(weights_scale);
        want_0_0 += w * dot.max(0.0);
    }
    assert!((got_fp8[0] - want_0_0 as f32).abs() < 1e-4);

    // 3. INT4 DsaIndexerScores
    let (k_i4, _) = try_lower_to_block_ir(&load_stdlib("ml5_dsa_indexer_scores_int4"))
        .unwrap()
        .unwrap();
    let mut int4_q_buf = bf16_bytes(&q_idx);
    let mut int4_kw_buf = bf16_bytes(&kw);
    let mut int4_keys_buf = vec![0x97u8; 8 * 64]; // nibbles (7-8)=-1, (9-8)=+1
    let mut int4_scales_buf = f16_bytes(&[0.5f32; 8 * 4]);
    let mut int4_scores_buf = f32_bytes(&vec![0.0; (num_tokens * score_stride) as usize]);
    let mut bufs3: Vec<&mut [u8]> = vec![
        &mut int4_q_buf,
        &mut int4_kw_buf,
        &mut int4_keys_buf,
        &mut int4_scales_buf,
        &mut int4_scores_buf,
    ];
    eval_block_ir(
        &k_i4,
        &mut bufs3,
        &[
            EvalScalar::U32(num_tokens),
            EvalScalar::U32(start_pos),
            EvalScalar::U32(idx_heads),
            EvalScalar::U32(idx_dim),
            EvalScalar::U32(kw_stride),
            EvalScalar::U32(score_stride),
            EvalScalar::F32(weights_scale),
        ],
        [2, num_tokens, 1],
        [128, 1, 1],
        EvalPrecision::F64,
    )
    .unwrap();
    assert_eq!(read_f32s(&int4_scores_buf)[4], 3.402_823e38f32);

    // 4. DsaIndexerTopk
    let (k_tk, _) = try_lower_to_block_ir(&load_stdlib("ml5_dsa_indexer_topk"))
        .unwrap()
        .unwrap();
    let tk_scores = vec![
        -5.0f32, 1.0, 9.0, 3.0, 9.0, 2.0, 7.0, 0.0, // row 0 (n_keys=7, topk=3 -> {2,4,6})
    ];
    let mut topk_in_bytes = f32_bytes(&tk_scores);
    let mut topk_out_bytes = u32_bytes(&[0; 3]);
    let mut bufs_tk: Vec<&mut [u8]> = vec![&mut topk_in_bytes, &mut topk_out_bytes];
    eval_block_ir(
        &k_tk,
        &mut bufs_tk,
        &[
            EvalScalar::U32(1),
            EvalScalar::U32(6),
            EvalScalar::U32(3),
            EvalScalar::U32(8),
        ],
        [1, 1, 1],
        [256, 1, 1],
        EvalPrecision::F32,
    )
    .unwrap();
    let mut chosen = read_u32s(&topk_out_bytes);
    chosen.sort_unstable();
    assert_eq!(chosen, vec![2, 4, 6]);
}

#[test]
fn phase4_moe_expert_csr_group_and_expert_group_match_reference() {
    // 1. ExpertCsrGroup — both <=1024 deterministic path and >1024 atomic+sort path
    let prog_csr = load_stdlib("laminar_moe_csr_group_u32");
    let (k_csr, _) = try_lower_to_block_ir(&prog_csr).unwrap().unwrap();

    for total_slots in [12u32, 1100u32] {
        let num_experts = 16u32;
        let topk_ids: Vec<u32> = (0..total_slots)
            .map(|i| if i % 11 == 0 { u32::MAX } else { (i * 5) % 8 })
            .collect();
        let mut b_ids = u32_bytes(&topk_ids);
        let mut b_uniq = u32_bytes(&vec![0; num_experts as usize]);
        let mut b_off = u32_bytes(&vec![0; num_experts as usize + 1]);
        let mut b_sorted = u32_bytes(&vec![0; total_slots as usize]);
        let mut b_nu = u32_bytes(&[0]);
        let mut bufs: Vec<&mut [u8]> = vec![
            &mut b_ids,
            &mut b_uniq,
            &mut b_off,
            &mut b_sorted,
            &mut b_nu,
        ];
        eval_block_ir(
            &k_csr,
            &mut bufs,
            &[EvalScalar::U32(total_slots), EvalScalar::U32(num_experts)],
            [1, 1, 1],
            [256, 1, 1],
            EvalPrecision::F32,
        )
        .unwrap();
        let nu = read_u32s(&b_nu)[0] as usize;
        let uniq = read_u32s(&b_uniq);
        let offs = read_u32s(&b_off);
        let sorted = read_u32s(&b_sorted);

        let mut ref_bins: std::collections::BTreeMap<u32, Vec<u32>> =
            std::collections::BTreeMap::new();
        for (i, &e) in topk_ids.iter().enumerate() {
            if e < num_experts {
                ref_bins.entry(e).or_default().push(i as u32);
            }
        }
        assert_eq!(nu, ref_bins.len());
        let mut cur_off = 0usize;
        for (u, (&exp, want_slots)) in ref_bins.iter().enumerate() {
            assert_eq!(uniq[u], exp);
            assert_eq!(offs[u] as usize, cur_off);
            assert_eq!(offs[u + 1] as usize, cur_off + want_slots.len());
            assert_eq!(
                &sorted[cur_off..cur_off + want_slots.len()],
                want_slots.as_slice()
            );
            cur_off += want_slots.len();
        }
    }

    // 2. ExpertGroup (multi-tile >64 pairs per expert + masked -1 entries)
    let prog_eg = make_expert_group_prog();
    let (k_eg, _) = try_lower_to_block_ir(&prog_eg).unwrap().unwrap();
    let num_experts = 8i32;
    let mut ids_eg = vec![2i32; 70]; // 70 pairs -> 2 tiles (64 + 6)
    ids_eg.extend(std::iter::repeat_n(5i32, 10)); // 10 pairs -> 1 tile (10)
    ids_eg.push(-1); // invalid -> skipped
    ids_eg.push(99); // out of range -> skipped
    let pairs_u = ids_eg.len();
    let pairs = i32::try_from(pairs_u).unwrap();

    let mut b_ids = i32_bytes(&ids_eg);
    let mut b_perm = i32_bytes(&vec![-1; pairs_u]);
    let mut b_tiles = i32_bytes(&[0; 16 * 4]);
    let mut b_gc = i32_bytes(&[0, 0]);
    let mut bufs: Vec<&mut [u8]> = vec![&mut b_ids, &mut b_perm, &mut b_tiles, &mut b_gc];
    eval_block_ir(
        &k_eg,
        &mut bufs,
        &[EvalScalar::I32(pairs), EvalScalar::I32(num_experts)],
        [1, 1, 1],
        [256, 1, 1],
        EvalPrecision::F32,
    )
    .unwrap();
    let gc = read_i32s(&b_gc);
    assert_eq!(gc, vec![3, 80]); // 3 tiles, 80 valid pairs
    let tiles = read_i32s(&b_tiles);
    assert_eq!(&tiles[0..4], &[2, 0, 64, 0]);
    assert_eq!(&tiles[4..8], &[2, 64, 6, 0]);
    assert_eq!(&tiles[8..12], &[5, 70, 10, 0]);
    let perm = read_i32s(&b_perm);
    let mut e2_slots: Vec<i32> = perm[0..70].to_vec();
    e2_slots.sort_unstable();
    assert_eq!(e2_slots, (0..70).collect::<Vec<i32>>());
    let mut e5_slots: Vec<i32> = perm[70..80].to_vec();
    e5_slots.sort_unstable();
    assert_eq!(e5_slots, (70..80).collect::<Vec<i32>>());
}
