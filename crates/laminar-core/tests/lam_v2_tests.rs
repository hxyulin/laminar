//! End-to-end tests for Laminar `.lam` v2 language upgrades:
//! 1. Inline functions (`comptime fn`, `fn`, `uniform fn`) with fuel-bounded compile-time eval,
//!    hygienic alpha-renaming, and compile-time barrier-legality rejection of `uniform fn` in lane regions.
//! 2. First-class `codec` declarations (`Bf16Codec`, `Fp8B128Codec`, `Int4G128Codec`) and
//!    `W: Codec` generic parameters with automatic companion ABI synthesis & method threading.
//! 3. Higher-order compile-time epilogue function parameters (`comptime Ep: fn(...) -> ...`).
//! 4. Typed `SharedTile<T, M, N, swizzle = ...>` + `TileView` + `copy_tile` / `Frag` / `mma_accum` sugar.
//! 5. Full Pass 0–4 verification, 5-backend emission, lossless `laminar fmt`, and FP64 oracle parity.

use std::collections::BTreeMap;

use laminar_core::{
    dsl::{
        BlockKernel, EvalPrecision, EvalScalar, KernelAbi, KernelBody, LaunchGeometry, ScalarType,
        SwizzleMode,
        block_comptime::specialize_block_kernel,
        block_passes::run_block_passes,
        eval_block_ir, lower_scalar_kernel_to_block_ir,
        scalar_codec::{bf16_to_f64, f64_to_bf16, f64_to_fp8_e4m3, fp8_e4m3_to_f64},
        stdlib::embedded_stdlib_vfs_lookup,
    },
    lang::{
        format_lam_module, parse_lam_module, parse_lam_module_unresolved,
        parse_lam_module_with_imports_vfs,
    },
};

fn emit_five_backends(kernel: &BlockKernel) -> BTreeMap<&'static str, String> {
    let mut out = BTreeMap::new();

    #[cfg(feature = "backend-cuda")]
    {
        let mut cuda = String::new();
        laminar_core::dsl::emit_block_kernel_cuda(&mut cuda, kernel, false, kernel.pdl.enabled);
        assert!(cuda.contains(&kernel.name), "CUDA missing {}", kernel.name);
        out.insert("cuda", cuda);
    }
    #[cfg(feature = "backend-rocm")]
    {
        let mut rocm = String::new();
        laminar_core::dsl::emit_block_rocm::emit_block_kernel_rocm(&mut rocm, kernel);
        assert!(rocm.contains(&kernel.name), "ROCm missing {}", kernel.name);
        out.insert("rocm", rocm);
    }
    #[cfg(feature = "backend-metal")]
    {
        let mut metal = String::new();
        laminar_core::dsl::emit_block_kernel_metal(&mut metal, kernel);
        assert!(
            metal.contains(&kernel.name),
            "Metal missing {}",
            kernel.name
        );
        out.insert("metal", metal);
    }
    #[cfg(feature = "backend-vulkan")]
    {
        let mut vk = String::new();
        laminar_core::dsl::emit_block_kernel_vulkan(&mut vk, kernel);
        assert!(
            vk.contains("layout(local_size_x"),
            "Vulkan missing local_size_x for {}",
            kernel.name
        );
        out.insert("vulkan", vk);
    }
    #[cfg(feature = "backend-cpu-cpp")]
    {
        let mut cpu = String::new();
        laminar_core::dsl::emit_block_kernel_cpu(&mut cpu, kernel, ["1u", "1u", "1u"]);
        assert!(cpu.contains(&kernel.name), "CPU missing {}", kernel.name);
        out.insert("cpu", cpu);
    }

    assert!(out.len() >= 4, "expected multi-backend emission");
    out
}

fn encode_bf16(vals: &[f64]) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    let mut quant = Vec::with_capacity(vals.len());
    for &v in vals {
        let bits = f64_to_bf16(v);
        bytes.extend_from_slice(&bits.to_le_bytes());
        quant.push(bf16_to_f64(bits));
    }
    (bytes, quant)
}

fn decode_bf16(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f64(u16::from_le_bytes(c)))
        .collect()
}

fn encode_f32(vals: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&(v as f32).to_le_bytes());
    }
    bytes
}

fn decode_f32(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f64::from(f32::from_le_bytes(c)))
        .collect()
}

fn assert_lossless_module_roundtrip(src: &str) {
    let m1 = parse_lam_module(src).expect("parse module");
    let fmt1 = format_lam_module(&m1);
    let m2 = parse_lam_module_unresolved(&fmt1, None).expect("reparse formatted module");
    let fmt2 = format_lam_module(&m2);
    assert_eq!(fmt1, fmt2, "format_lam_module must be idempotent");
    assert_eq!(m1.functions, m2.functions);
    assert_eq!(m1.codecs, m2.codecs);
    assert_eq!(m1.kernels, m2.kernels);
    assert_eq!(m1.kernel_templates, m2.kernel_templates);
    assert_eq!(m1.exports, m2.exports);
}

#[test]
fn comptime_fn_eval_in_dims_comptime_if_for_and_fuel_limit() {
    let src = r"
comptime fn cdiv(a: u32, b: u32) -> u32 {
    (a + b - 1u) / b
}

comptime fn pow2(n: u32) -> u32 {
    let mut acc: u32 = 1u;
    for i in 0..n {
        acc = acc * 2u;
    }
    acc
}

kernel ct_demo<comptime ITEMS: u32 = 64>(
    act x: f32,
    out y: f32,
    param n: u32,
) {
    block {
        shared s_tmp: [f32; cdiv(ITEMS, 2)];
        local reg: [f32; pow2(2)];

        let tid: u32 = tid_x();
        let mut acc: f32 = 0.0;
        let chunks: u32 = cdiv(n, 32u);
        for_uniform c in 0u..chunks {
            let idx: u32 = c * 32u + tid;
            lane_if (idx < n) {
                comptime if cdiv(ITEMS, 32) == 2 {
                    acc = acc + x[idx];
                } else {
                    acc = acc + 999.0;
                }
            }
        }
        reg[0u] = acc;
        lane_if (tid < 32u) {
            s_tmp[tid] = reg[0u];
            y[tid] = s_tmp[tid];
        }
    }
    schedule {
        threads: pow2(5);
    }
}

export ct_demo<64> as ct_demo_64;
";
    assert_lossless_module_roundtrip(src);

    let module = parse_lam_module(src).expect("parse comptime fn module");
    assert_eq!(module.functions.len(), 2);
    assert_eq!(module.kernels.len(), 1);
    let KernelBody::BlockKernel(bk) = &module.kernels[0].body else {
        panic!("expected BlockKernel");
    };
    assert_eq!(bk.launch.block_dim, [32, 1, 1]);
    assert_eq!(bk.shared_allocs[0].count, 32);

    let mut verified = specialize_block_kernel(bk, &BTreeMap::new()).expect("Pass 0");
    run_block_passes(&mut verified).expect("Passes 1-4");
    emit_five_backends(&verified);

    // Evaluate with n = 48 (chunks = cdiv(48, 32) = 2): lane i sums x[i] + (x[i+32] if i+32 < 48).
    let x_vals: Vec<f64> = (0..48).map(|i| f64::from(i + 1) * 0.5).collect();
    let mut x_bytes = encode_f32(&x_vals);
    let mut y_bytes = vec![0u8; 32 * 4];
    eval_block_ir(
        &verified,
        &mut [&mut x_bytes, &mut y_bytes],
        &[EvalScalar::U32(48)],
        [1, 1, 1],
        [32, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval_block_ir");

    let got = decode_f32(&y_bytes);
    for (i, &g) in got.iter().enumerate() {
        let want = x_vals[i] + if i + 32 < 48 { x_vals[i + 32] } else { 0.0 };
        assert!((g - want).abs() < 1e-5, "lane {i}: got={g} want={want}");
    }

    // Negative test: infinite `while` loop must terminate cleanly via fuel limit.
    let infinite_src = r"
comptime fn spin(x: u32) -> u32 {
    let mut v: u32 = x;
    while v > 0u {
        v = v + 1u;
    }
    v
}

kernel bad_spin(out y: f32) {
    block {
        shared s: [f32; spin(1)];
        let tid: u32 = tid_x();
        y[tid] = s[0u];
    }
    schedule { threads: 32; }
}
";
    let err = parse_lam_module(infinite_src).expect_err("infinite comptime fn must fail");
    assert!(err.message.contains("fuel limit"), "{err}");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests hygienic inline fn expansion across map, reduce_rows, and block with FP64 parity."
)]
fn inline_fn_hygienic_in_block_and_scalar_map_reduce_rows() {
    let src = r"
fn ep_relu2(x: f32) -> f32 {
    let r: f32 = max(x, 0.0);
    r * r
}

fn ep_clipped_swiglu(g: f32, u: f32, limit: f32) -> f32 {
    if limit > 0.0 {
        silu(min(g, limit)) * clamp(u, -limit, limit)
    } else {
        silu(g) * u
    }
}

kernel map_with_fns(
    act g: f32,
    act u: f32,
    out y: f32,
    param n: u32,
) {
    map idx in 0..n {
        // Deliberately shadow local `r` in caller and invoke multi-statement fn twice.
        let r = ep_clipped_swiglu(g[idx], u[idx], 3.0);
        y[idx] = ep_relu2(r) + ep_relu2(g[idx]);
    }
}

kernel reduce_with_fns(
    act x: f32,
    out y: f32,
    param rows: u32,
    param cols: u32,
) {
    reduce_rows r in 0..rows, c in 0..cols {
        let v = ep_relu2(x[r, c]);
        let s = sum(v);
        y[r, c] = v / (s + 1e-6);
    }
}

kernel block_with_fns(
    act g: f32,
    act u: f32,
    out y: f32,
    param n: u32,
) {
    block {
        let tid: u32 = tid_x();
        lane_if (tid < n) {
            let r: f32 = ep_clipped_swiglu(g[tid], u[tid], 2.5);
            y[tid] = ep_relu2(r) + ep_relu2(u[tid]);
        }
    }
    schedule {
        threads: 32;
    }
}
";
    assert_lossless_module_roundtrip(src);
    let module = parse_lam_module(src).expect("parse inline fn module");
    assert_eq!(module.kernels.len(), 3);

    // 1. Scalar `map` kernel lowered to BlockIr + verified + evaluated against FP64 oracle.
    let KernelBody::ScalarKernel(sk_map) = &module.kernels[0].body else {
        panic!("expected ScalarKernel for map_with_fns");
    };
    let mut bk_map = lower_scalar_kernel_to_block_ir(
        &module.kernels[0].name,
        KernelAbi::from_tile_params(&sk_map.params),
        LaunchGeometry::default(),
        sk_map,
    )
    .expect("lower map_with_fns to BlockIr");
    run_block_passes(&mut bk_map).expect("Passes 1-4 map_with_fns");
    emit_five_backends(&bk_map);

    let g_vals: Vec<f64> = (0..32).map(|i| (f64::from(i) - 16.0) * 0.3).collect();
    let u_vals: Vec<f64> = (0..32).map(|i| (f64::from(i % 7) - 3.0) * 1.1).collect();
    let mut g_bytes = encode_f32(&g_vals);
    let mut u_bytes = encode_f32(&u_vals);
    let mut y_bytes = vec![0u8; 32 * 4];
    eval_block_ir(
        &bk_map,
        &mut [&mut g_bytes, &mut u_bytes, &mut y_bytes],
        &[EvalScalar::U32(32)],
        [1, 1, 1],
        bk_map.launch.block_dim,
        EvalPrecision::F64,
    )
    .expect("eval map_with_fns");
    let got_map = decode_f32(&y_bytes);
    for (i, &got) in got_map.iter().enumerate() {
        let gv = g_vals[i];
        let uv = u_vals[i];
        let g_clip = gv.min(3.0);
        let sw = (g_clip / (1.0 + (-g_clip).exp())) * uv.clamp(-3.0, 3.0);
        let want = sw.max(0.0).powi(2) + gv.max(0.0).powi(2);
        assert!((got - want).abs() < 1e-4, "map[{i}]: got={got} want={want}");
    }

    // 2. Scalar `reduce_rows` kernel lowered to BlockIr + verified.
    let KernelBody::ScalarKernel(sk_red) = &module.kernels[1].body else {
        panic!("expected ScalarKernel for reduce_with_fns");
    };
    let mut bk_red = lower_scalar_kernel_to_block_ir(
        &module.kernels[1].name,
        KernelAbi::from_tile_params(&sk_red.params),
        LaunchGeometry::default(),
        sk_red,
    )
    .expect("lower reduce_with_fns to BlockIr");
    run_block_passes(&mut bk_red).expect("Passes 1-4 reduce_with_fns");
    emit_five_backends(&bk_red);

    // 3. `block { ... }` kernel with hygienic inline calls.
    let KernelBody::BlockKernel(bk_blk) = &module.kernels[2].body else {
        panic!("expected BlockKernel for block_with_fns");
    };
    let mut verified_blk = (**bk_blk).clone();
    run_block_passes(&mut verified_blk).expect("Passes 1-4 block_with_fns");
    emit_five_backends(&verified_blk);

    let mut y_blk = vec![0u8; 32 * 4];
    eval_block_ir(
        &verified_blk,
        &mut [&mut g_bytes, &mut u_bytes, &mut y_blk],
        &[EvalScalar::U32(32)],
        [1, 1, 1],
        [32, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval block_with_fns");
    let got_blk = decode_f32(&y_blk);
    for (i, &got) in got_blk.iter().enumerate() {
        let gv = g_vals[i];
        let uv = u_vals[i];
        let g_clip = gv.min(2.5);
        let sw = (g_clip / (1.0 + (-g_clip).exp())) * uv.clamp(-2.5, 2.5);
        let want = sw.max(0.0).powi(2) + uv.max(0.0).powi(2);
        assert!(
            (got - want).abs() < 1e-4,
            "block[{i}]: got={got} want={want}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests positive CTA-level uniform fn inlining and 5 negative barrier-legality rejection cases."
)]
fn uniform_fn_allowed_at_cta_level_and_rejected_inside_lane_regions() {
    // Positive test: `uniform fn` containing `sync` and `block_reduce_sum` called at CTA level.
    let ok_src = r"
uniform fn stage_and_sum(
    src: &global<f32>,
    smem: &mut shared<f32>,
    n: u32,
) -> f32 {
    let tid: u32 = tid_x();
    lane_if (tid < n) {
        smem[tid] = src[tid];
    } else {
        smem[tid] = 0.0;
    }
    sync(cta, shared);
    let val: f32 = smem[tid];
    let total: f32 = block_reduce_sum(val, smem, 32);
    total
}

kernel uniform_helper_ok(
    act x: f32,
    out y: f32,
    param n: u32,
) {
    block {
        shared s_buf: [f32; 32];
        let tid: u32 = tid_x();
        let sum_val: f32 = stage_and_sum(x, s_buf, n);
        lane_if (tid == 0u) {
            y[0u] = sum_val;
        }
    }
    schedule {
        threads: 32;
    }
}
";
    assert_lossless_module_roundtrip(ok_src);
    let module = parse_lam_module(ok_src).expect("parse uniform fn module");
    let KernelBody::BlockKernel(bk) = &module.kernels[0].body else {
        panic!("expected BlockKernel");
    };
    let mut verified = (**bk).clone();
    run_block_passes(&mut verified).expect("Passes 1-4 uniform_helper_ok");
    emit_five_backends(&verified);

    let x_vals: Vec<f64> = (1..=32).map(f64::from).collect();
    let mut x_bytes = encode_f32(&x_vals);
    let mut y_bytes = vec![0u8; 4];
    eval_block_ir(
        &verified,
        &mut [&mut x_bytes, &mut y_bytes],
        &[EvalScalar::U32(32)],
        [1, 1, 1],
        [32, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval uniform_helper_ok");
    let got = decode_f32(&y_bytes)[0];
    let want: f64 = x_vals.iter().sum();
    assert!((got - want).abs() < 1e-4, "got={got} want={want}");

    // Negative 1: calling `uniform fn` inside `lane_if` must be rejected!
    let bad_lane_if = r"
uniform fn cta_barrier() {
    sync(cta, shared);
}

kernel bad_div_call(out y: f32, param n: u32) {
    block {
        let tid: u32 = tid_x();
        lane_if (tid < n) {
            cta_barrier();
            y[tid] = 1.0;
        }
    }
    schedule { threads: 32; }
}
";
    let err1 = parse_lam_module(bad_lane_if).expect_err("uniform fn inside lane_if must fail");
    assert!(err1.message.contains("uniform fn cta_barrier"), "{err1}");

    // Negative 2: calling value-returning `uniform fn` inside `lane_for` must be rejected!
    let bad_lane_for = r"
uniform fn cta_val(smem: &mut shared<f32>) -> f32 {
    sync(cta, shared);
    smem[0u]
}

kernel bad_div_expr(out y: f32) {
    block {
        shared s: [f32; 32];
        let tid: u32 = tid_x();
        lane_for i in 0u..2u {
            let v: f32 = cta_val(s);
            y[tid] = v;
        }
    }
    schedule { threads: 32; }
}
";
    let err2 = parse_lam_module(bad_lane_for).expect_err("uniform fn inside lane_for must fail");
    assert!(err2.message.contains("uniform fn cta_val"), "{err2}");

    // Negative 3: `sync` inside plain `fn` must be rejected!
    let bad_plain_fn = r"
fn sneaky_barrier(x: f32) -> f32 {
    sync(cta, shared);
    x
}
";
    let err3 = parse_lam_module(bad_plain_fn).expect_err("sync inside plain fn must fail");
    assert!(err3.message.contains("uniform fn"), "{err3}");

    // Negative 4: calling `uniform fn` inside `map` must be rejected!
    let bad_in_map = r"
uniform fn cta_op(x: f32) -> f32 {
    sync(cta, shared);
    x
}

kernel bad_map(act x: f32, out y: f32, param n: u32) {
    map i in 0..n {
        y[i] = cta_op(x[i]);
    }
}
";
    let err4 = parse_lam_module(bad_in_map).expect_err("uniform fn inside map must fail");
    assert!(err4.message.contains("uniform fn cta_op"), "{err4}");

    // Negative 5: passing `uniform fn` to non-uniform `comptime Ep: fn(f32) -> f32` must be rejected!
    let bad_ho = r"
uniform fn u_ep(x: f32) -> f32 {
    sync(cta, shared);
    x
}

kernel tmpl<comptime Ep: fn(f32) -> f32>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n {
        y[i] = Ep(x[i]);
    }
}

export tmpl<u_ep> as bad_ho_export;
";
    let err5 = parse_lam_module(bad_ho).expect_err("uniform fn passed to fn() must fail");
    assert!(err5.message.contains("uniform fn u_ep"), "{err5}");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end generic quantized GEMM/GEMV test across Bf16Codec, Fp8B128Codec, Int4G128Codec, and 3 epilogues."
)]
fn generic_quantized_gemm_v2_across_bf16_fp8_int4_codecs_and_epilogues() {
    let codecs_src = include_str!("../../../stdlib/core/codecs.lam");
    let gemm_src = format!(
        r#"{codecs_src}

#[doc("Generic quantized GEMM/GEMV template ({{W}}, epilogue={{Ep}}, group_size={{W::group_size}}, elems_per_word={{W::elems_per_word}}).")]
kernel gemm_v2<W: Codec, comptime Ep: fn(f32) -> f32 = ep_identity>(
    act x: bf16,
    weight w: W,
    out y: bf16,
    param m: u32,
    param n: u32,
    param k: u32,
) {{
    block {{
        let row: u32 = bid_y();
        if_uniform (row >= m) {{ return; }}
        let w_id: u32 = warp_id();
        let lane: u32 = lane_id();
        let col: u32 = bid_x() * 4u + w_id;
        let col_ok: bool = col < n;
        let x_base: u64 = u64(row) * u64(k);
        let mut acc: f32 = 0.0;
        lane_if (col_ok) {{
            lane_for kk in lane..k step 32u {{
                let xv: f32 = bf16_to_f32(x[x_base + u64(kk)]);
                let wv: f32 = W::decode_elem(w, col, kk, k);
                acc = fma(xv, wv, acc);
            }}
        }}
        let total: f32 = warp_reduce_sum(acc);
        lane_if (col_ok && lane == 0u) {{
            y[u64(row) * u64(n) + u64(col)] = f32_to_bf16(Ep(total));
        }}
    }}
    schedule {{
        threads: 128;
        min_blocks: 2;
    }}
}}

export gemm_v2<Bf16Codec> as gemm_v2_bf16_id;
export gemm_v2<Fp8B128Codec, ep_silu> as gemm_v2_fp8_silu;
export gemm_v2<Int4G128Codec, ep_relu2> as gemm_v2_int4_relu2;
"#
    );

    assert_lossless_module_roundtrip(&gemm_src);
    let module = parse_lam_module(&gemm_src).expect("parse generic quantized gemm_v2");
    assert_eq!(module.kernels.len(), 3);

    // Check synthesized ABIs and doc interpolation:
    let m: usize = 2;
    let n: usize = 4;
    let k: usize = 128;
    let x_raw: Vec<f64> = (0..m * k)
        .map(|i| (((i * 13 + 5) % 19) as f64 - 9.0) * 0.0625)
        .collect();
    let (mut x_bytes, x_q) = encode_bf16(&x_raw);

    // 1. Bf16Codec + default ep_identity
    {
        let prog = &module.kernels[0];
        assert_eq!(prog.name, "gemm_v2_bf16_id");
        assert!(prog.description.contains("group_size=1"));
        assert!(prog.description.contains("elems_per_word=1"));
        let KernelBody::BlockKernel(bk) = &prog.body else {
            panic!("expected BlockKernel");
        };
        let buf_names: Vec<&str> = bk.abi.buffers().map(|b| b.name.as_str()).collect();
        assert_eq!(buf_names, vec!["x", "w", "y"]);

        let mut verified = (**bk).clone();
        run_block_passes(&mut verified).expect("Passes 1-4 gemm_v2_bf16_id");
        emit_five_backends(&verified);

        let w_raw: Vec<f64> = (0..n * k)
            .map(|i| (((i * 7 + 3) % 17) as f64 - 8.0) * 0.0625)
            .collect();
        let (mut w_bytes, w_q) = encode_bf16(&w_raw);
        let mut y_bytes = vec![0u8; m * n * 2];
        eval_block_ir(
            &verified,
            &mut [&mut x_bytes, &mut w_bytes, &mut y_bytes],
            &[
                EvalScalar::U32(m as u32),
                EvalScalar::U32(n as u32),
                EvalScalar::U32(k as u32),
            ],
            [1, m as u32, 1],
            [128, 1, 1],
            EvalPrecision::F64,
        )
        .expect("eval gemm_v2_bf16_id");

        let got = decode_bf16(&y_bytes);
        for row in 0..m {
            for col in 0..n {
                let dot: f64 = (0..k).map(|kk| x_q[row * k + kk] * w_q[col * k + kk]).sum();
                let want = bf16_to_f64(f64_to_bf16(dot));
                let g = got[row * n + col];
                assert!(
                    (g - want).abs() <= 1e-2,
                    "bf16[{row},{col}]: got={g} want={want}"
                );
            }
        }
    }

    // 2. Fp8B128Codec + ep_silu
    {
        let prog = &module.kernels[1];
        assert_eq!(prog.name, "gemm_v2_fp8_silu");
        assert!(prog.description.contains("group_size=128"));
        let KernelBody::BlockKernel(bk) = &prog.body else {
            panic!("expected BlockKernel");
        };
        let buf_names: Vec<&str> = bk.abi.buffers().map(|b| b.name.as_str()).collect();
        assert_eq!(buf_names, vec!["x", "w", "w_scales", "y"]);

        let mut verified = (**bk).clone();
        run_block_passes(&mut verified).expect("Passes 1-4 gemm_v2_fp8_silu");
        emit_five_backends(&verified);

        let mut w_u8 = Vec::with_capacity(n * k);
        let mut w_deq = Vec::with_capacity(n * k);
        let scale = 0.25_f64;
        for i in 0..n * k {
            let v = (((i * 11 + 1) % 15) as f64 - 7.0) * 0.25;
            let code = f64_to_fp8_e4m3(v);
            w_u8.push(code);
            w_deq.push(fp8_e4m3_to_f64(code) * scale);
        }
        let mut s_bytes = encode_f32(&[scale]);
        let mut y_bytes = vec![0u8; m * n * 2];
        eval_block_ir(
            &verified,
            &mut [&mut x_bytes, &mut w_u8, &mut s_bytes, &mut y_bytes],
            &[
                EvalScalar::U32(m as u32),
                EvalScalar::U32(n as u32),
                EvalScalar::U32(k as u32),
            ],
            [1, m as u32, 1],
            [128, 1, 1],
            EvalPrecision::F64,
        )
        .expect("eval gemm_v2_fp8_silu");

        let got = decode_bf16(&y_bytes);
        for row in 0..m {
            for col in 0..n {
                let dot: f64 = (0..k)
                    .map(|kk| x_q[row * k + kk] * w_deq[col * k + kk])
                    .sum();
                let silu = dot / (1.0 + (-dot).exp());
                let want = bf16_to_f64(f64_to_bf16(silu));
                let g = got[row * n + col];
                assert!(
                    (g - want).abs() <= 1e-2,
                    "fp8_silu[{row},{col}]: got={g} want={want}"
                );
            }
        }
    }

    // 3. Int4G128Codec + ep_relu2
    {
        let prog = &module.kernels[2];
        assert_eq!(prog.name, "gemm_v2_int4_relu2");
        assert!(prog.description.contains("elems_per_word=8"));
        let KernelBody::BlockKernel(bk) = &prog.body else {
            panic!("expected BlockKernel");
        };
        let buf_names: Vec<&str> = bk.abi.buffers().map(|b| b.name.as_str()).collect();
        assert_eq!(buf_names, vec!["x", "w", "w_scales", "y"]);

        let mut verified = (**bk).clone();
        run_block_passes(&mut verified).expect("Passes 1-4 gemm_v2_int4_relu2");
        emit_five_backends(&verified);

        let k_words = k / 8;
        let scales_raw: Vec<f64> = (0..n).map(|r| 0.125 * f64::from((r + 1) as u32)).collect();
        let (mut s_bytes, s_q) = encode_bf16(&scales_raw);
        let mut w_words = vec![0u32; n * k_words];
        let mut w_deq = vec![0.0_f64; n * k];
        for row in 0..n {
            for kk in 0..k {
                let nib = ((row * 5 + kk * 3 + 2) % 16) as u32;
                w_words[row * k_words + (kk / 8)] |= nib << ((kk % 8) * 4);
                w_deq[row * k + kk] = (f64::from(nib) - 8.0) * s_q[row];
            }
        }
        let mut w_bytes: Vec<u8> = w_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut y_bytes = vec![0u8; m * n * 2];
        eval_block_ir(
            &verified,
            &mut [&mut x_bytes, &mut w_bytes, &mut s_bytes, &mut y_bytes],
            &[
                EvalScalar::U32(m as u32),
                EvalScalar::U32(n as u32),
                EvalScalar::U32(k as u32),
            ],
            [1, m as u32, 1],
            [128, 1, 1],
            EvalPrecision::F64,
        )
        .expect("eval gemm_v2_int4_relu2");

        let got = decode_bf16(&y_bytes);
        for row in 0..m {
            for col in 0..n {
                let dot: f64 = (0..k)
                    .map(|kk| x_q[row * k + kk] * w_deq[col * k + kk])
                    .sum();
                let relu_val = dot.max(0.0);
                let want = bf16_to_f64(f64_to_bf16(relu_val * relu_val));
                let actual = got[row * n + col];
                assert!(
                    (actual - want).abs() <= 2e-2,
                    "int4_relu2[{row},{col}]: got={actual} want={want}"
                );
            }
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests SharedTile + TileView + copy_tile + Frag + mma_accum + frag_store end-to-end with FP64 parity."
)]
fn shared_tile_and_tile_view_sugar_end_to_end_matmul() {
    let src = r"
comptime fn cdiv(a: u32, b: u32) -> u32 {
    (a + b - 1u) / b
}

kernel tiled_bf16_sugar<comptime BM: u32 = 16, comptime BN: u32 = 16, comptime BK: u32 = 16>(
    act a: bf16,
    weight b: bf16,
    out c: f32,
    param m: u32,
    param n: u32,
    param k: u32,
) {
    block {
        shared smem_a: SharedTile<bf16, BM, BK, swizzle = xor(3, 0, 3)>;
        shared smem_b: SharedTile<bf16, BN, BK, swizzle = xor(3, 0, 3)>;
        let mut acc: Frag<f32, 16, 16> = frag_zero();

        let g_a = TileView::from_global(a, rows = m, cols = k, stride = k);
        let g_b = TileView::from_global(b, rows = n, cols = k, stride = k);
        let g_c = TileView::from_global(c, rows = m, cols = n, stride = n);

        let k_tiles: u32 = cdiv(k, BK);
        for_uniform ko in 0u..k_tiles {
            copy_tile(smem_a, g_a.subtile(0u, ko * BK, BM, BK), stages = 3);
            copy_tile(smem_b, g_b.subtile(0u, ko * BK, BN, BK), stages = 3);
            sync(cta, shared);
            mma_accum(acc, smem_a, smem_b);
            sync(cta, shared);
        }
        frag_store(acc, g_c.subtile(0u, 0u, 16, 16));
    }
    schedule {
        threads: 32;
        min_blocks: 2;
    }
}

export tiled_bf16_sugar<16, 16, 16> as tiled_bf16_16x16x16;
";
    assert_lossless_module_roundtrip(src);

    let module = parse_lam_module(src).expect("parse SharedTile/TileView module");
    assert_eq!(module.kernels.len(), 1);
    let KernelBody::BlockKernel(bk) = &module.kernels[0].body else {
        panic!("expected BlockKernel");
    };
    assert_eq!(bk.shared_allocs.len(), 2);
    assert_eq!(bk.shared_allocs[0].name, "smem_a");
    assert_eq!(bk.shared_allocs[0].elem_ty, ScalarType::Bf16);
    assert_eq!(bk.shared_allocs[0].count, 256);
    assert_eq!(bk.shared_allocs[1].name, "smem_b");
    assert_eq!(bk.shared_allocs[1].count, 256);

    // Confirm swizzle metadata flowed into CopyTileOp & MmaAccumOp!
    let expected_swizzle = SwizzleMode::Xor {
        bits: 3,
        base: 0,
        shift: 3,
    };
    let mut found_swizzled_copy = false;
    let mut found_swizzled_mma = false;
    for s in &bk.body {
        if let laminar_core::dsl::BlockStmt::UniformFor { body, .. } = s {
            for inner in body {
                if let laminar_core::dsl::BlockStmt::CopyTile(ct) = inner
                    && ct.swizzle == expected_swizzle
                {
                    found_swizzled_copy = true;
                }
                if let laminar_core::dsl::BlockStmt::MmaAccum(ma) = inner
                    && ma.a_swizzle == expected_swizzle
                    && ma.b_swizzle == expected_swizzle
                    && ma.b_transposed
                {
                    found_swizzled_mma = true;
                }
            }
        }
    }
    assert!(found_swizzled_copy, "expected swizzled CopyTileOp");
    assert!(found_swizzled_mma, "expected swizzled MmaAccumOp");

    let mut verified = (**bk).clone();
    run_block_passes(&mut verified).expect("Passes 1-4 tiled_bf16_16x16x16");
    emit_five_backends(&verified);

    // Evaluate with non-multiple-of-16 K tail (K = 24) to verify TileView auto row_limit/col_limit!
    let (m, n, k) = (12usize, 14usize, 24usize);
    let a_raw: Vec<f64> = (0..m * k)
        .map(|i| (((i * 5 + 1) % 13) as f64 - 6.0) * 0.125)
        .collect();
    let b_raw: Vec<f64> = (0..n * k)
        .map(|i| (((i * 7 + 3) % 11) as f64 - 5.0) * 0.125)
        .collect();
    let (mut a_bytes, a_q) = encode_bf16(&a_raw);
    let (mut b_bytes, b_q) = encode_bf16(&b_raw);
    let mut c_bytes = vec![0u8; m * n * 4];

    eval_block_ir(
        &verified,
        &mut [&mut a_bytes, &mut b_bytes, &mut c_bytes],
        &[
            EvalScalar::U32(m as u32),
            EvalScalar::U32(n as u32),
            EvalScalar::U32(k as u32),
        ],
        [1, 1, 1],
        [32, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval tiled_bf16_16x16x16");

    let got = decode_f32(&c_bytes);
    for r in 0..m {
        for c in 0..n {
            let want: f64 = (0..k).map(|kk| a_q[r * k + kk] * b_q[c * k + kk]).sum();
            let g = got[r * n + c];
            assert!(
                (g - want).abs() < 1e-3,
                "tiled[{r},{c}]: got={g} want={want}"
            );
        }
    }
}

#[test]
fn stdlib_core_codecs_round_trip_and_vfs_import() {
    let codecs_src = include_str!("../../../stdlib/core/codecs.lam");
    let m = parse_lam_module(codecs_src).expect("parse stdlib/core/codecs.lam");
    assert_eq!(m.functions.len(), 6);
    assert_eq!(m.codecs.len(), 3);
    assert_eq!(
        format_lam_module(&m),
        codecs_src,
        "stdlib/core/codecs.lam must already be canonically formatted"
    );

    // Verify cross-file `import "codecs.lam";` via VFS loader!
    let user_src = r#"
import "codecs.lam";

kernel use_imported_codec<W: Codec, comptime Ep: fn(f32) -> f32 = ep_silu>(
    weight w: W,
    out y: f32,
    param k: u32,
) {
    block {
        let tid: u32 = tid_x();
        lane_if (tid < k) {
            let v: f32 = W::decode_elem(w, 0u, tid, k);
            y[tid] = Ep(v);
        }
    }
    schedule {
        threads: 32;
    }
}

export use_imported_codec<Int4G128Codec, ep_relu2> as imported_int4_relu2;
"#;
    let imported = parse_lam_module_with_imports_vfs(
        "core/user_test.lam",
        |path| {
            if path == "core/user_test.lam" {
                Some(user_src)
            } else {
                embedded_stdlib_vfs_lookup(path)
            }
        },
        &[],
    )
    .expect("VFS import of core/codecs.lam must succeed");
    assert_eq!(imported.kernels.len(), 1);
    assert_eq!(imported.kernels[0].name, "imported_int4_relu2");
    let KernelBody::BlockKernel(bk) = &imported.kernels[0].body else {
        panic!("expected BlockKernel");
    };
    let mut verified = (**bk).clone();
    run_block_passes(&mut verified).expect("Passes 1-4 imported_int4_relu2");
}

#[test]
fn uniform_fn_with_copy_tile_sync_and_mma_accum_inside_for_uniform() {
    let src = r"
comptime fn cdiv(a: u32, b: u32) -> u32 {
    (a + b - 1u) / b
}

uniform fn gemm_k_step(
    acc: &mut frag<f32, 16, 16>,
    sa: &mut shared<bf16>,
    sb: &mut shared<bf16>,
    ga: &global<bf16>,
    gb: &global<bf16>,
    m: u32,
    n: u32,
    k: u32,
    k_off: u32,
) {
    let va = TileView::from_global(ga, rows = m, cols = k, stride = k);
    let vb = TileView::from_global(gb, rows = n, cols = k, stride = k);
    copy_tile(sa, va.subtile(0u, k_off, 16, 16), stages = 2);
    copy_tile(sb, vb.subtile(0u, k_off, 16, 16), stages = 2);
    sync(cta, shared);
    mma_accum(acc, sa, sb);
    sync(cta, shared);
}

kernel tiled_via_uniform_fn(
    act a: bf16,
    weight b: bf16,
    out c: f32,
    param m: u32,
    param n: u32,
    param k: u32,
) {
    block {
        shared smem_a: SharedTile<bf16, 16, 16, swizzle = xor(3, 0, 3)>;
        shared smem_b: SharedTile<bf16, 16, 16, swizzle = xor(3, 0, 3)>;
        let mut acc: Frag<f32, 16, 16> = frag_zero();
        let g_c = TileView::from_global(c, rows = m, cols = n, stride = n);

        let k_tiles: u32 = cdiv(k, 16u);
        for_uniform ko in 0u..k_tiles {
            gemm_k_step(acc, smem_a, smem_b, a, b, m, n, k, ko * 16u);
        }
        frag_store(acc, g_c.subtile(0u, 0u, 16, 16));
    }
    schedule {
        threads: 32;
    }
}
";
    assert_lossless_module_roundtrip(src);
    let module = parse_lam_module(src).expect("parse uniform fn gemm_k_step");
    let KernelBody::BlockKernel(bk) = &module.kernels[0].body else {
        panic!("expected BlockKernel");
    };
    let mut verified = (**bk).clone();
    run_block_passes(&mut verified).expect("Passes 1-4 tiled_via_uniform_fn");
    emit_five_backends(&verified);

    let (m, n, k) = (16usize, 16usize, 32usize);
    let a_raw: Vec<f64> = (0..m * k)
        .map(|i| (((i * 3 + 2) % 11) as f64 - 5.0) * 0.125)
        .collect();
    let b_raw: Vec<f64> = (0..n * k)
        .map(|i| (((i * 5 + 1) % 9) as f64 - 4.0) * 0.125)
        .collect();
    let (mut a_bytes, a_q) = encode_bf16(&a_raw);
    let (mut b_bytes, b_q) = encode_bf16(&b_raw);
    let mut c_bytes = vec![0u8; m * n * 4];
    eval_block_ir(
        &verified,
        &mut [&mut a_bytes, &mut b_bytes, &mut c_bytes],
        &[
            EvalScalar::U32(m as u32),
            EvalScalar::U32(n as u32),
            EvalScalar::U32(k as u32),
        ],
        [1, 1, 1],
        [32, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval tiled_via_uniform_fn");

    let got = decode_f32(&c_bytes);
    for r in 0..m {
        for c in 0..n {
            let want: f64 = (0..k).map(|kk| a_q[r * k + kk] * b_q[c * k + kk]).sum();
            let g = got[r * n + c];
            assert!(
                (g - want).abs() < 1e-3,
                "uniform_fn_gemm[{r},{c}]: got={g} want={want}"
            );
        }
    }
}
