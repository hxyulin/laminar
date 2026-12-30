use super::*;
use crate::{
    dsl::{
        block_passes::run_block_passes,
        eval_block_ir::{EvalPrecision, EvalScalar, eval_block_ir},
        scalar_codec::{bf16_to_f64, f64_to_bf16},
    },
    lang::block_printer::print_block_kernel_source,
};

fn check_all_backends_emit(kernel: &BlockKernel) {
    assert_ne!(kernel.name, "");
    #[cfg(feature = "backend-cuda")]
    {
        let mut cuda = String::new();
        crate::dsl::emit_block_cuda::emit_block_kernel_cuda(
            &mut cuda,
            kernel,
            false,
            kernel.pdl.enabled,
        );
        assert!(
            cuda.contains(&kernel.name),
            "CUDA emit missing kernel name `{}`",
            kernel.name
        );
    }
    #[cfg(feature = "backend-rocm")]
    {
        let mut rocm = String::new();
        crate::dsl::emit_block_rocm::emit_block_kernel_rocm(&mut rocm, kernel);
        assert!(
            rocm.contains(&kernel.name),
            "ROCm emit missing kernel name `{}`",
            kernel.name
        );
    }
    #[cfg(feature = "backend-metal")]
    {
        let mut metal = String::new();
        crate::dsl::emit_block_metal::emit_block_kernel_metal(&mut metal, kernel);
        assert!(
            metal.contains(&kernel.name),
            "Metal emit missing kernel name `{}`",
            kernel.name
        );
    }
    #[cfg(feature = "backend-vulkan")]
    {
        let mut vk = String::new();
        crate::dsl::emit_block_vulkan::emit_block_kernel_vulkan(&mut vk, kernel);
        assert!(
            vk.contains("layout(local_size_x"),
            "Vulkan emit missing workgroup layout for `{}`",
            kernel.name
        );
    }
}

fn f32_to_ordered_u32_ref(v: f32) -> u32 {
    let u = v.to_bits();
    if (u & 0x8000_0000) != 0 {
        u ^ 0xFFFF_FFFF
    } else {
        u ^ 0x8000_0000
    }
}

#[test]
fn histogram_atomic_ordered_u32_sync_block_reduce_end_to_end() {
    let src = r"
kernel lam_block_histogram_ordered(
    act x: bf16,
    out hist: u32,
    out sum_out: f32,
    param n: u32,
) {
    block {
        shared s_hist: [u32; 2048];
        shared s_red: [f32; 256];
        local tmp: [f32; 4];

        let tid: u32 = tid_x();
        let bid: u32 = bid_x();
        let lane: u32 = lane_id();
        let warp: u32 = warp_id();

        pdl_wait();
        if_uniform (bid >= 1u) { return; }

        for_uniform i in 0u..2048u step 256u {
            s_hist[i + tid] = 0u;
        }
        sync(cta, shared);

        let mut v: f32 = 0.0;
        let mut old: u32 = 0u;
        lane_if (tid < n) {
            v = bf16_to_f32(x[tid]);
            tmp[0u] = v + f32(lane) * 0.0 + f32(warp) * 0.0;
            let key: u32 = f32_to_ordered_u32(tmp[0u]);
            atomic_add(shared, s_hist[key >> 21u], 1u) -> old;
        }
        sync(cta, shared);

        for_uniform i in 0u..2048u step 256u {
            hist[i + tid] = s_hist[i + tid];
        }
        let bs: f32 = block_reduce_sum(v, s_red, 256);
        lane_if (tid == 0u) {
            sum_out[0u] = bs;
        }
        pdl_trigger();
    }
    schedule {
        threads: 256,
        min_blocks: 2,
        pdl: true,
    }
}
";

    let parsed = parse_block_kernel_source(src).expect("parse histogram kernel");
    let printed = print_block_kernel_source(&parsed);
    let reparsed = parse_block_kernel_source(&printed)
        .unwrap_or_else(|e| panic!("reparse failed: {e}\n{printed}"));
    assert_eq!(parsed, reparsed, "lossless print/parse round-trip mismatch");
    assert_eq!(print_block_kernel_source(&reparsed), printed);

    let mut verified = parsed.clone();
    let report = run_block_passes(&mut verified).expect("4-pass verification");
    assert_eq!(report.verified_backends.len(), 4);
    assert!(report.barriers_synthesized >= 2);

    let n = 137usize;
    let mut x_bf16 = Vec::with_capacity(n);
    let mut expected_hist = vec![0u32; 2048];
    let mut expected_sum = 0.0_f64;
    for i in 0..n {
        let raw = ((i as f64) - 64.0) * 0.375;
        let bits = f64_to_bf16(raw);
        let qval = bf16_to_f64(bits);
        x_bf16.push(bits);
        let bin = (f32_to_ordered_u32_ref(qval as f32) >> 21) as usize;
        expected_hist[bin] += 1;
        expected_sum += qval;
    }
    let mut x_bytes: Vec<u8> = x_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut hist_bytes = vec![0u8; 2048 * 4];
    let mut sum_bytes = vec![0u8; 4];

    eval_block_ir(
        &verified,
        &mut [&mut x_bytes, &mut hist_bytes, &mut sum_bytes],
        &[EvalScalar::U32(n as u32)],
        [1, 1, 1],
        [256, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval_block_ir histogram FP64");

    let got_hist: Vec<u32> = hist_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    assert_eq!(got_hist, expected_hist, "histogram bin counts mismatch");
    let got_sum = f32::from_le_bytes(sum_bytes.try_into().unwrap());
    assert!(
        (f64::from(got_sum) - expected_sum).abs() < 1e-4,
        "block_reduce_sum mismatch: got={got_sum} expected={expected_sum}"
    );

    check_all_backends_emit(&verified);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end parse, 4-pass verify, FP64 eval, multi-backend emit, and round-trip test for dot4_i8 GEMV."
)]
fn dot4_i8_warp_reduce_gemv_end_to_end() {
    let src = r"
kernel lam_block_dot4_i8_gemv(
    weight w_q: u32,
    act x_q: u32,
    weight w_scale: f32,
    act x_scale: f32,
    out y: f32,
    param rows: u32,
    param k_words: u32,
) {
    block {
        let row: u32 = bid_x();
        let lane: u32 = lane_id();

        if_uniform (row >= rows) { return; }

        let mut acc: i32 = 0i;
        lane_for k in lane..k_words step 32u {
            let a_u32: u32 = w_q[row * k_words + k];
            let b_u32: u32 = x_q[k];
            acc = dot4_i8(a_u32, b_u32, acc);
        }
        let ws: f32 = warp_reduce_sum(f32(acc));
        lane_if (lane == 0u) {
            y[row] = ws * w_scale[row] * x_scale[0u];
        }
    }
    schedule {
        threads: 32,
        min_blocks: 4,
    }
}
";

    let parsed = parse_block_kernel_source(src).expect("parse dot4_i8 GEMV");
    let printed = print_block_kernel_source(&parsed);
    let reparsed = parse_block_kernel_source(&printed)
        .unwrap_or_else(|e| panic!("reparse failed: {e}\n{printed}"));
    assert_eq!(parsed, reparsed, "dot4_i8 round-trip mismatch");

    let mut verified = parsed.clone();
    let report = run_block_passes(&mut verified).expect("4-pass dot4_i8 verification");
    assert_eq!(report.verified_backends.len(), 4);

    let rows = 6usize;
    let k_words = 40usize;
    let mut w_i8 = vec![0i8; rows * k_words * 4];
    let mut x_i8 = vec![0i8; k_words * 4];
    for (idx, v) in w_i8.iter_mut().enumerate() {
        *v = ((idx * 17 + 5) % 23) as i8 - 11;
    }
    for (idx, v) in x_i8.iter_mut().enumerate() {
        *v = ((idx * 13 + 3) % 19) as i8 - 9;
    }
    let w_scales: Vec<f32> = (0..rows).map(|r| 0.025 * (r as f32 + 1.0)).collect();
    let x_scale = 0.125_f32;

    let mut expected = vec![0.0_f64; rows];
    for r in 0..rows {
        let mut sum = 0i64;
        for j in 0..(k_words * 4) {
            sum += i64::from(w_i8[r * k_words * 4 + j]) * i64::from(x_i8[j]);
        }
        expected[r] = (sum as f64) * f64::from(w_scales[r]) * f64::from(x_scale);
    }

    let pack_u32_bytes = |vals: &[i8]| -> Vec<u8> {
        vals.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| {
                let word = u32::from_le_bytes([
                    c[0].cast_unsigned(),
                    c[1].cast_unsigned(),
                    c[2].cast_unsigned(),
                    c[3].cast_unsigned(),
                ]);
                word.to_le_bytes()
            })
            .collect()
    };

    let mut w_bytes = pack_u32_bytes(&w_i8);
    let mut x_bytes = pack_u32_bytes(&x_i8);
    let mut weight_scale_bytes: Vec<u8> = w_scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut act_scale_bytes = x_scale.to_le_bytes().to_vec();
    let mut y_bytes = vec![0u8; rows * 4];

    eval_block_ir(
        &verified,
        &mut [
            &mut w_bytes,
            &mut x_bytes,
            &mut weight_scale_bytes,
            &mut act_scale_bytes,
            &mut y_bytes,
        ],
        &[
            EvalScalar::U32(rows as u32),
            EvalScalar::U32(k_words as u32),
        ],
        [rows as u32, 1, 1],
        [32, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval_block_ir dot4_i8 GEMV FP64");

    let got: Vec<f32> = y_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    for r in 0..rows {
        assert!(
            (f64::from(got[r]) - expected[r]).abs() < 1e-4,
            "row {r} mismatch: got={} expected={}",
            got[r],
            expected[r]
        );
    }

    check_all_backends_emit(&verified);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end parse, 4-pass verify, FP64 eval, multi-backend emit, and round-trip test for mma_tile GEMM."
)]
fn mma_tile_16x16x16_gemm_end_to_end() {
    let src = r"
kernel lam_block_mma_gemm_16x16x16(
    act a: f32,
    weight b: f32,
    out c: f32,
    param m: u32,
    param n: u32,
    param k_dim: u32,
) {
    block {
        shared s_a: [f32; 256];
        shared s_b: [f32; 256];
        shared s_c: [f32; 256];

        let tid: u32 = tid_x();
        let row_base: u32 = bid_y() * 16u;
        let col_base: u32 = bid_x() * 16u;
        let r: u32 = tid >> 4u;
        let col: u32 = tid & 15u;

        s_c[tid] = 0.0;
        sync(cta, shared);

        for_uniform k0 in 0u..k_dim step 16u {
            let mut av: f32 = 0.0;
            lane_if (row_base + r < m && k0 + col < k_dim) {
                av = a[(row_base + r) * k_dim + k0 + col];
            }
            let mut bv: f32 = 0.0;
            lane_if (k0 + r < k_dim && col_base + col < n) {
                bv = b[(k0 + r) * n + col_base + col];
            }
            s_a[tid] = av;
            s_b[tid] = bv;
            sync(cta, shared);
            mma_tile<16, 16, 16>(s_a, 0u, 16u, s_b, 0u, 16u, s_c, 16u, 16u, false, false);
            sync(cta, shared);
        }

        lane_if (row_base + r < m && col_base + col < n) {
            c[(row_base + r) * n + col_base + col] = s_c[tid];
        }
    }
    schedule {
        threads: 256,
        min_blocks: 2,
    }
}
";

    let parsed = parse_block_kernel_source(src).expect("parse mma_tile GEMM");
    let printed = print_block_kernel_source(&parsed);
    let reparsed = parse_block_kernel_source(&printed)
        .unwrap_or_else(|e| panic!("reparse failed: {e}\n{printed}"));
    assert_eq!(parsed, reparsed, "mma_tile round-trip mismatch");

    let mut verified = parsed.clone();
    let report = run_block_passes(&mut verified).expect("4-pass mma_tile verification");
    assert_eq!(report.verified_backends.len(), 4);
    assert_eq!(report.checked_mma_ops, 1);

    let (m, n, k) = (20usize, 24usize, 32usize);
    let a_data: Vec<f32> = (0..m * k)
        .map(|i| (((i * 7 + 3) % 17) as f32 - 8.0) * 0.25)
        .collect();
    let b_data: Vec<f32> = (0..k * n)
        .map(|i| (((i * 11 + 1) % 13) as f32 - 6.0) * 0.25)
        .collect();
    let mut expected = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += f64::from(a_data[i * k + p]) * f64::from(b_data[p * n + j]);
            }
            expected[i * n + j] = acc;
        }
    }

    let mut a_bytes: Vec<u8> = a_data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut b_bytes: Vec<u8> = b_data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut c_bytes = vec![0u8; m * n * 4];

    eval_block_ir(
        &verified,
        &mut [&mut a_bytes, &mut b_bytes, &mut c_bytes],
        &[
            EvalScalar::U32(m as u32),
            EvalScalar::U32(n as u32),
            EvalScalar::U32(k as u32),
        ],
        [n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1],
        [256, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval_block_ir mma_tile GEMM FP64");

    let got: Vec<f32> = c_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    for idx in 0..(m * n) {
        assert!(
            (f64::from(got[idx]) - expected[idx]).abs() < 1e-4,
            "C[{idx}] mismatch: got={} expected={}",
            got[idx],
            expected[idx]
        );
    }

    check_all_backends_emit(&verified);
}

#[test]
fn rejects_divergent_cta_barrier_inside_lane_if() {
    let bad = r"
kernel bad_barrier(act x: f32, out y: f32, param n: u32) {
    block {
        let tid: u32 = tid_x();
        lane_if (tid < n) {
            sync(cta, shared);
            y[tid] = x[tid];
        }
    }
}
";
    let err = parse_block_kernel_source(bad).expect_err("must reject sync inside lane_if");
    assert!(
        err.to_string().contains("illegal inside a lane-divergent"),
        "unexpected error: {err}"
    );
}
