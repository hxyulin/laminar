use std::{
    collections::{BTreeMap, HashMap},
    ffi::c_void,
    thread,
};

use laminar_core::{
    checkpoint::{CheckpointBundle, CheckpointTensor, decode_safetensors, encode_safetensors},
    dsl::{
        KernelBody, KernelProgram, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy,
        QuantEncoding, ReduceScope, TileSchedule,
    },
    graph::{
        CustomAttr, DType, Dim, DistributedConfig, GraphBackend as _, GraphInputs, PointwiseOp,
        PointwiseStep, ReduceOp, ReferenceCpuBackend, TensorData, TrainConfig,
        apply_distributed_pass, build_training_graph, fuse_pointwise_chains, plan_memory,
    },
    tensor::{CpuInputsBuilder, Graph},
};
use laminar_runtime::{
    CommBackend as _, CommOp, CpuSimdRuntime, InProcessRingComm, KernelCache, MetalRuntime,
    consume_dlpack_cpu, into_dlpack_cpu,
};

fn test_schedule() -> TileSchedule {
    TileSchedule {
        block_threads: 64,
        rows_per_warp: 1,
        tile_m: 64,
        tile_n: 64,
        tile_k: 32,
        split_k: 1,
        stages: 1,
        vec_bytes: 16,
        unroll: 1,
        load_policy: LoadPolicy::CachedCa,
        preload_stages: 0,
        reduce_scope: ReduceScope::Warp,
        mma: MmaInst::None,
        staging: laminar_core::dsl::StagingMode::Smem,
        k_reduce: laminar_core::dsl::KReductionOrder::Default,
        l2_swizzle: laminar_core::dsl::L2Swizzle::None,
        warp_spec: laminar_core::dsl::WarpSpecialize::None,
        pdl: PdlPolicy::disabled(),
        occupancy: OccupancyContract::default(),
    }
}

#[test]
fn test_dlpack_roundtrip_cpu() {
    let vals: Vec<f32> = (0..12).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in &vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let dl = into_dlpack_cpu(bytes.clone(), &[3, 4], DType::F32).unwrap();
    // SAFETY: `dl` was just allocated by `into_dlpack_cpu`.
    let (out_bytes, shape, dtype) = unsafe { consume_dlpack_cpu(dl) }.unwrap();
    assert_eq!(shape, vec![3, 4]);
    assert_eq!(dtype, DType::F32);
    assert_eq!(out_bytes, bytes);
}

#[test]
fn test_safetensors_checkpoint_roundtrip() {
    let mut bundle = CheckpointBundle::default();
    bundle.metadata.insert("step".to_owned(), "42".to_owned());
    bundle
        .metadata
        .insert("optimizer".to_owned(), "adamw".to_owned());
    let w = vec![1.0_f32, -2.5, 0.125, 3.75];
    bundle.tensors.insert(
        "layer0.weight".to_owned(),
        CheckpointTensor::from_f32(vec![2, 2], &w),
    );
    bundle.tensors.insert(
        "layer0.weight_bf16".to_owned(),
        CheckpointTensor::from_f32_as_bf16(vec![2, 2], &w),
    );
    let encoded = encode_safetensors(&bundle).unwrap();
    let decoded = decode_safetensors(&encoded).unwrap();
    assert_eq!(decoded.metadata.get("step").map(String::as_str), Some("42"));
    assert_eq!(decoded.tensors["layer0.weight"].to_f32().unwrap(), w);
    let bf16_back = decoded.tensors["layer0.weight_bf16"].to_f32().unwrap();
    for (a, b) in w.iter().zip(&bf16_back) {
        assert!((a - b).abs() < 1e-2, "bf16 mismatch: {a} vs {b}");
    }
}

#[test]
fn test_in_process_ring_comm_4_ranks() {
    let comms = InProcessRingComm::new_group(4);
    let handles: Vec<_> = comms
        .into_iter()
        .map(|comm| {
            thread::spawn(move || {
                let r = comm.rank() as f32;
                let mut buf = vec![r + 1.0, (r + 1.0) * 10.0];
                comm.all_reduce_f32(&mut buf, CommOp::Sum).unwrap();
                assert!((buf[0] - 10.0).abs() < 1e-6);
                assert!((buf[1] - 100.0).abs() < 1e-6);

                let gathered = comm.all_gather_f32(&[r, r + 100.0]).unwrap();
                assert_eq!(
                    gathered,
                    vec![0.0, 100.0, 1.0, 101.0, 2.0, 102.0, 3.0, 103.0]
                );

                let full = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
                let scattered = comm.reduce_scatter_f32(&full, CommOp::Sum).unwrap();
                let base = comm.rank() * 2;
                assert_eq!(scattered, vec![full[base] * 4.0, full[base + 1] * 4.0]);
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn test_pointwise_fusion_and_general_autodiff_gradcheck() {
    let g = Graph::new("general_mlp_mse");
    let x = g.input("x", [Dim::BatchSeq, Dim::Const(8)], DType::F32);
    let target = g.input("target", [Dim::BatchSeq, Dim::Const(8)], DType::F32);
    let ln_w = g.trainable_param("ln.weight", [Dim::Const(8)], DType::F32);
    let ln_b = g.trainable_param("ln.bias", [Dim::Const(8)], DType::F32);
    let w1 = g.trainable_param("fc.weight", [Dim::Const(8), Dim::Const(8)], DType::F32);
    let b1 = g.trainable_param("fc.bias", [Dim::Const(8)], DType::F32);

    let h = x.layer_norm(&ln_w, Some(&ln_b), 1e-5);
    let lin = h.linear_bias(&w1, &b1);
    let act = lin
        .unary(PointwiseOp::Silu)
        .scale(0.5)
        .unary(PointwiseOp::Tanh);
    let probs = act.softmax(-1);
    let loss = probs.mse_loss(&target);
    g.output("loss", &loss);

    let inputs = CpuInputsBuilder::new(1, 4)
        .f32(&x, (0..32).map(|i| ((i as f32) * 0.13).sin()).collect())
        .f32(
            &target,
            (0..32).map(|i| ((i as f32) * 0.07).cos() * 0.1).collect(),
        )
        .weight(&ln_w, vec![1.0; 8])
        .weight(&ln_b, vec![0.05; 8])
        .weight(
            &w1,
            (0..64)
                .map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.05)
                .collect(),
        )
        .weight(&b1, vec![-0.02; 8])
        .build();

    let report = g
        .check_gradients_cpu(&loss, &inputs, 1e-3, 1e-2, 1e-3)
        .unwrap();
    assert!(
        report.passed,
        "general autodiff gradcheck failed: max_abs={:.3e}, max_rel={:.3e}, per_param={:?}",
        report.max_abs_err, report.max_rel_err, report.per_param
    );

    // Also verify Inductor-lite pointwise fusion produces identical outputs to unfused graph.
    let fwd = g.build().unwrap();
    let mut rewrites = Vec::new();
    let (fused, fused_n) = fuse_pointwise_chains(&fwd, &mut rewrites);
    assert!(
        fused_n >= 2,
        "expected >= 2 pointwise fusions, got {fused_n}"
    );
    let p1 = plan_memory(&fwd, 1, 4, 0).unwrap();
    let p2 = plan_memory(&fused, 1, 4, 0).unwrap();
    let mut cpu = ReferenceCpuBackend::new();
    let o1 = cpu.execute(&fwd, &p1, &inputs).unwrap();
    let o2 = cpu.execute(&fused, &p2, &inputs).unwrap();
    let l1 = o1.tensors[&loss.id()].as_f32().unwrap()[0];
    let l2 = o2.tensors[&loss.id()].as_f32().unwrap()[0];
    assert!(
        (l1 - l2).abs() < 1e-6,
        "fused vs unfused loss mismatch: {l1} vs {l2}"
    );
}

#[test]
fn test_custom_op_with_vjp_and_spmd_sharding() {
    let graph = Graph::new("custom_vjp_spmd");
    let inp = graph.input("x", [Dim::BatchSeq, Dim::Const(8)], DType::F32);
    let weight = graph.trainable_param("q_proj.weight", [Dim::Const(8), Dim::Const(8)], DType::F32);
    let proj = inp.linear(&weight);
    let mut attrs = BTreeMap::new();
    attrs.insert("alpha".to_owned(), CustomAttr::Float(3.0));
    let custom_out = laminar_core::Tensor::custom_op(
        &graph,
        "cubic_scale",
        &[&proj],
        vec![("c_out", DType::F32, proj.shape())],
        attrs,
        Some("cubic_scale_bwd".to_owned()),
    )[0]
    .clone();
    let loss = custom_out
        .reduce(ReduceOp::Mean, -1, false)
        .reduce(ReduceOp::Mean, 0, false);
    graph.output("loss", &loss);

    let cfg = TrainConfig::adamw(1e-3).shape(1, 2);
    let tr = build_training_graph(&graph.build().unwrap(), loss.id(), &cfg, None).unwrap();

    // Execute training graph with registered CustomCpuFn for both forward and VJP.
    let mut cpu = ReferenceCpuBackend::new();
    cpu.register_custom_op("cubic_scale", |ins, attrs| {
        let alpha = match attrs.get("alpha") {
            Some(CustomAttr::Float(val)) => *val as f32,
            _ => 1.0,
        };
        Ok(vec![ins[0].iter().map(|&val| alpha * val * val).collect()])
    });
    cpu.register_custom_op("cubic_scale_bwd", |ins, attrs| {
        let alpha = match attrs.get("alpha") {
            Some(CustomAttr::Float(val)) => *val as f32,
            _ => 1.0,
        };
        let dy = &ins[0];
        let orig = &ins[1];
        Ok(vec![
            dy.iter()
                .zip(orig)
                .map(|(&g_v, &x_v)| g_v * 2.0 * alpha * x_v)
                .collect(),
        ])
    });

    let mut tensors = HashMap::new();
    tensors.insert(inp.id(), TensorData::F32(vec![0.5; 16]));
    let mut weights = HashMap::new();
    weights.insert("q_proj.weight".to_owned(), vec![0.25; 64]);
    let inputs = GraphInputs {
        batch: 1,
        seq_len: 2,
        tensors,
        weights,
        optimizer_states: HashMap::new(),
    };
    let res = cpu.execute(&tr.graph, &tr.memory_plan, &inputs).unwrap();
    let loss_val = res.tensors[&loss.id()].as_f32().unwrap()[0];
    assert!(loss_val.is_finite() && loss_val > 0.0);

    // Verify DDP, ZeRO-2, FSDP, and TP passes all produce valid SSA graphs.
    let ddp = apply_distributed_pass(&tr.graph, &DistributedConfig::ddp(4, 0)).unwrap();
    assert_eq!(ddp.all_reduce_count, 1);

    let zero2 = apply_distributed_pass(&tr.graph, &DistributedConfig::zero2(4, 0)).unwrap();
    assert_eq!(zero2.reduce_scatter_count, 1);

    let fsdp = apply_distributed_pass(&tr.graph, &DistributedConfig::fsdp(4, 0)).unwrap();
    assert!(fsdp.all_gather_count >= 1);
    assert_eq!(fsdp.reduce_scatter_count, 1);

    let tp = apply_distributed_pass(
        &graph.build().unwrap(),
        &DistributedConfig::tensor_parallel(4, 0),
    )
    .unwrap();
    assert!(tp.sharded_params.contains_key("q_proj.weight"));
}

#[test]
fn test_live_cpu_simd_fused_elementwise_and_layernorm() {
    let dir = tempfile::tempdir().unwrap();
    let cache = KernelCache::new(dir.path()).unwrap();
    let rt = CpuSimdRuntime::detect_local(cache);

    let prog = KernelProgram {
        name: "test_fused_silu_scale".to_owned(),
        entry_symbol: None,
        body: KernelBody::FusedElementwise {
            num_inputs: 2,
            steps: vec![
                PointwiseStep {
                    op: PointwiseOp::Add,
                    args: vec![0, 1],
                },
                PointwiseStep {
                    op: PointwiseOp::Silu,
                    args: vec![2],
                },
                PointwiseStep {
                    op: PointwiseOp::Scale(2.0),
                    args: vec![3],
                },
            ],
            output_steps: vec![2],
            act_enc: QuantEncoding::F32,
        },
        schedule: test_schedule(),
        epilogue: Vec::new(),
        tune_space: None,
        description: "Fused (a + b) -> silu -> *2".to_owned(),
    };

    let compiled = rt.compile_and_load(&prog).unwrap();
    let sym = compiled.symbol_ptr().unwrap();
    // SAFETY: Matches `extern "C" void sym(const float*, const float*, float*, int)`.
    let func: unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32) =
        unsafe { std::mem::transmute(sym) };
    let lhs = [0.5_f32, -1.0, 2.0, 0.25];
    let rhs = [0.5_f32, 0.5, -0.5, 0.75];
    let mut out = [0.0_f32; 4];
    // SAFETY: All slices have length 4.
    unsafe { func(lhs.as_ptr(), rhs.as_ptr(), out.as_mut_ptr(), 4) };
    for i in 0..4 {
        let s = lhs[i] + rhs[i];
        let expected = 2.0 * s / (1.0 + (-s).exp());
        assert!(
            (out[i] - expected).abs() < 1e-5,
            "CPU SIMD mismatch at {i}: got {}, expected {expected}",
            out[i]
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    reason = "End-to-end live CPU HybridPool + CpuMma parity test across FP32, U8xI8, I8xI8 GEMM, and QuantGemv"
)]
fn test_live_cpu_hybrid_mma_tiled_gemm_and_gemv_parity() {
    use laminar_core::dsl::{EpilogueOp, TargetArch};

    let dir = tempfile::tempdir().unwrap();
    let cache = KernelCache::new(dir.path()).unwrap();
    let rt = CpuSimdRuntime::detect_local(cache);

    // 1. TiledGemm FP32 with odd dimensions (tests Mr x Nr main tiles, edge tails, and HybridPool).
    {
        let (m, n, k) = (131usize, 197usize, 135usize);
        let body = KernelBody::TiledGemm {
            m,
            n,
            k,
            weight_enc: QuantEncoding::F32,
            act_enc: QuantEncoding::F32,
            out_enc: QuantEncoding::F32,
            trans_a: false,
            trans_b: true,
            accumulate: false,
        };
        let sched = test_schedule().adapt_for_arch(&body, TargetArch::CpuNeon);
        let sched = if cfg!(target_arch = "aarch64") {
            sched
        } else {
            test_schedule().adapt_for_arch(&body, TargetArch::CpuAvx2)
        };
        let prog = KernelProgram {
            name: "test_cpu_mma_gemm_f32".to_owned(),
            entry_symbol: None,
            body,
            schedule: sched,
            epilogue: vec![EpilogueOp::AddResidual],
            tune_space: None,
            description: "HybridPool + CpuMma FP32 GEMM + residual".to_owned(),
        };
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        // SAFETY: Matches `extern "C" void sym(const float*, const float*, float*, const float*, int, int, int)`.
        let func: unsafe extern "C" fn(
            *const f32,
            *const f32,
            *mut f32,
            *const f32,
            i32,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym) };
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i as i32 * 17 + 3) % 29 - 14) as f32 * 0.05)
            .collect();
        let b: Vec<f32> = (0..n * k)
            .map(|i| ((i as i32 * 31 + 7) % 23 - 11) as f32 * 0.05)
            .collect();
        let res: Vec<f32> = (0..m * n).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let mut out = vec![0.0_f32; m * n];
        // SAFETY: All pointers and extents match (m, n, k).
        unsafe {
            func(
                a.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                res.as_ptr(),
                m as i32,
                n as i32,
                k as i32,
            );
        }
        let mut max_err = 0.0_f64;
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(a[r * k + kk]) * f64::from(b[c * k + kk]);
                }
                let expected = acc + f64::from(res[r * n + c]);
                max_err = max_err.max((f64::from(out[r * n + c]) - expected).abs());
            }
        }
        assert!(max_err < 1e-4, "FP32 TiledGemm max_err={max_err}");
    }

    // 2. TiledGemm U8 x Int8 (odd K not divisible by 4, exact integer parity).
    {
        let (m, n, k) = (75usize, 117usize, 131usize);
        let body = KernelBody::TiledGemm {
            m,
            n,
            k,
            weight_enc: QuantEncoding::Int8,
            act_enc: QuantEncoding::U8,
            out_enc: QuantEncoding::F32,
            trans_a: false,
            trans_b: true,
            accumulate: false,
        };
        let target_arch = if cfg!(target_arch = "aarch64") {
            TargetArch::CpuNeon
        } else {
            TargetArch::CpuAvx2
        };
        let mut sched = test_schedule().adapt_for_arch(&body, target_arch);
        if cfg!(target_arch = "x86_64") {
            // Leave MmaInst::None so CpuSimdRuntime compiles portably with -march=native.
            sched.mma = laminar_core::dsl::MmaInst::None;
        }
        let prog = KernelProgram {
            name: "test_cpu_mma_gemm_u8i8".to_owned(),
            entry_symbol: None,
            body,
            schedule: sched,
            epilogue: Vec::new(),
            tune_space: None,
            description: "HybridPool + CpuMma U8xI8 GEMM".to_owned(),
        };
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        // SAFETY: Matches `extern "C" void sym(const uint8_t*, const int8_t*, float*, const uint8_t*, int, int, int)`.
        let func: unsafe extern "C" fn(*const u8, *const i8, *mut f32, *const u8, i32, i32, i32) =
            unsafe { std::mem::transmute(sym) };
        let a: Vec<u8> = (0..m * k).map(|i| ((i * 29 + 11) % 251) as u8).collect();
        let b: Vec<i8> = (0..n * k)
            .map(|i| (((i * 37 + 5) % 127) as i32 - 63) as i8)
            .collect();
        let mut out = vec![0.0_f32; m * n];
        // SAFETY: All pointers and extents match (m, n, k).
        unsafe {
            func(
                a.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                std::ptr::null(),
                m as i32,
                n as i32,
                k as i32,
            );
        }
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0_i32;
                for kk in 0..k {
                    acc += i32::from(a[r * k + kk]) * i32::from(b[c * k + kk]);
                }
                assert_eq!(out[r * n + c] as i32, acc, "U8xI8 mismatch at ({r},{c})");
            }
        }
    }

    // 3. TiledGemm Int8 x Int8 (bit-exact signed-to-unsigned VNNI shift parity).
    {
        let (m, n, k) = (67usize, 89usize, 96usize);
        let body = KernelBody::TiledGemm {
            m,
            n,
            k,
            weight_enc: QuantEncoding::Int8,
            act_enc: QuantEncoding::Int8,
            out_enc: QuantEncoding::F32,
            trans_a: false,
            trans_b: true,
            accumulate: false,
        };
        let target_arch = if cfg!(target_arch = "aarch64") {
            TargetArch::CpuNeon
        } else {
            TargetArch::CpuAvx2
        };
        let mut sched = test_schedule().adapt_for_arch(&body, target_arch);
        if cfg!(target_arch = "x86_64") {
            sched.mma = laminar_core::dsl::MmaInst::None;
        }
        let prog = KernelProgram {
            name: "test_cpu_mma_gemm_i8i8".to_owned(),
            entry_symbol: None,
            body,
            schedule: sched,
            epilogue: Vec::new(),
            tune_space: None,
            description: "HybridPool + CpuMma I8xI8 GEMM".to_owned(),
        };
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        // SAFETY: Matches `extern "C" void sym(const int8_t*, const int8_t*, float*, const int8_t*, int, int, int)`.
        let func: unsafe extern "C" fn(*const i8, *const i8, *mut f32, *const i8, i32, i32, i32) =
            unsafe { std::mem::transmute(sym) };
        let a: Vec<i8> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 255) as i32 - 128) as i8)
            .collect();
        let b: Vec<i8> = (0..n * k)
            .map(|i| (((i * 23 + 9) % 251) as i32 - 125) as i8)
            .collect();
        let mut out = vec![0.0_f32; m * n];
        // SAFETY: All pointers and extents match (m, n, k).
        unsafe {
            func(
                a.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                std::ptr::null(),
                m as i32,
                n as i32,
                k as i32,
            );
        }
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0_i32;
                for kk in 0..k {
                    acc += i32::from(a[r * k + kk]) * i32::from(b[c * k + kk]);
                }
                assert_eq!(out[r * n + c] as i32, acc, "I8xI8 mismatch at ({r},{c})");
            }
        }
    }

    // 4. QuantGemv FP32 (tests 4-row gemv_dot4_f32 + tail rows + KernelHybridPool).
    {
        let (m, k) = (515usize, 256usize);
        let prog = KernelProgram {
            name: "test_cpu_hybrid_gemv_f32".to_owned(),
            entry_symbol: None,
            body: KernelBody::QuantGemv {
                m,
                k,
                weight_enc: QuantEncoding::F32,
                act_enc: QuantEncoding::F32,
                out_enc: QuantEncoding::F32,
                grouped_experts: None,
            },
            schedule: test_schedule(),
            epilogue: vec![EpilogueOp::BiasAdd],
            tune_space: None,
            description: "HybridPool + 4-row SIMD GEMV".to_owned(),
        };
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        // SAFETY: Matches `extern "C" void sym(...)` for QuantGemv F32.
        let func: unsafe extern "C" fn(
            *const f32,
            *const u8,
            *const f32,
            *const f32,
            *mut f32,
            *const f32,
            *const f32,
            *mut u8,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym) };
        let w: Vec<f32> = (0..m * k)
            .map(|i| ((i as i32 * 13 + 5) % 17 - 8) as f32 * 0.05)
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| ((i as i32 * 7 + 1) % 19 - 9) as f32 * 0.1)
            .collect();
        let bias: Vec<f32> = (0..m).map(|i| (i as f32) * 0.001 - 0.25).collect();
        let mut out = vec![0.0_f32; m];
        // SAFETY: Valid buffers of matching lengths.
        unsafe {
            func(
                w.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                x.as_ptr(),
                out.as_mut_ptr(),
                std::ptr::null(),
                bias.as_ptr(),
                std::ptr::null_mut(),
                m as i32,
                k as i32,
            );
        }
        let mut max_err = 0.0_f64;
        for r in 0..m {
            let mut acc = 0.0_f64;
            for c in 0..k {
                acc += f64::from(w[r * k + c]) * f64::from(x[c]);
            }
            let expected = acc + f64::from(bias[r]);
            max_err = max_err.max((f64::from(out[r]) - expected).abs());
        }
        assert!(max_err < 1e-4, "FP32 QuantGemv max_err={max_err}");
    }
}

#[test]
#[ignore = "Manual host throughput benchmark for CpuMma + KernelHybridPool"]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    reason = "Measures FP32 GEMM, U8xI8 VNNI GEMM, and FP32 GEMV throughput on the host CPU"
)]
fn bench_live_cpu_hybrid_mma_throughput() {
    use std::time::Instant;

    let dir = tempfile::tempdir().unwrap();
    let cache = KernelCache::new(dir.path()).unwrap();
    let rt = CpuSimdRuntime::detect_local(cache);

    // 1. FP32 TiledGemm 512x512x512
    {
        let (m, n, k) = (512usize, 512usize, 512usize);
        let prog = KernelProgram {
            name: "bench_cpu_mma_gemm_f32_512".to_owned(),
            entry_symbol: None,
            body: KernelBody::TiledGemm {
                m,
                n,
                k,
                weight_enc: QuantEncoding::F32,
                act_enc: QuantEncoding::F32,
                out_enc: QuantEncoding::F32,
                trans_a: false,
                trans_b: true,
                accumulate: false,
            },
            schedule: test_schedule(),
            epilogue: Vec::new(),
            tune_space: None,
            description: "Bench FP32 GEMM 512^3".to_owned(),
        };
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        let func: unsafe extern "C" fn(
            *const f32,
            *const f32,
            *mut f32,
            *const f32,
            i32,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym) };
        let a = vec![0.25_f32; m * k];
        let b = vec![0.5_f32; n * k];
        let mut out = vec![0.0_f32; m * n];
        for _ in 0..10 {
            unsafe {
                func(
                    a.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                    std::ptr::null(),
                    m as i32,
                    n as i32,
                    k as i32,
                );
            }
        }
        let mut times = Vec::with_capacity(60);
        for _ in 0..60 {
            let t0 = Instant::now();
            unsafe {
                func(
                    a.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                    std::ptr::null(),
                    m as i32,
                    n as i32,
                    k as i32,
                );
            }
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        let p50 = times[times.len() / 2];
        let min = times[0];
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        eprintln!(
            "[bench] TiledGemm FP32 512x512x512: p50={p50:.3} ms (min={min:.3} ms) | {:.1} GFLOP/s (peak {:.1}) | artifact={}",
            flops / (p50 * 1e6),
            flops / (min * 1e6),
            compiled.artifact_path().display(),
        );
    }

    // 2. U8xI8 VNNI TiledGemm 512x512x512
    {
        let (m, n, k) = (512usize, 512usize, 512usize);
        let prog = KernelProgram {
            name: "bench_cpu_mma_gemm_u8i8_512".to_owned(),
            entry_symbol: None,
            body: KernelBody::TiledGemm {
                m,
                n,
                k,
                weight_enc: QuantEncoding::Int8,
                act_enc: QuantEncoding::U8,
                out_enc: QuantEncoding::F32,
                trans_a: false,
                trans_b: true,
                accumulate: false,
            },
            schedule: test_schedule(),
            epilogue: Vec::new(),
            tune_space: None,
            description: "Bench U8xI8 VNNI GEMM 512^3".to_owned(),
        };
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        let func: unsafe extern "C" fn(*const u8, *const i8, *mut f32, *const u8, i32, i32, i32) =
            unsafe { std::mem::transmute(sym) };
        let a = vec![3_u8; m * k];
        let b = vec![2_i8; n * k];
        let mut out = vec![0.0_f32; m * n];
        for _ in 0..15 {
            unsafe {
                func(
                    a.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                    std::ptr::null(),
                    m as i32,
                    n as i32,
                    k as i32,
                );
            }
        }
        let mut times = Vec::with_capacity(100);
        for _ in 0..100 {
            let t0 = Instant::now();
            unsafe {
                func(
                    a.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                    std::ptr::null(),
                    m as i32,
                    n as i32,
                    k as i32,
                );
            }
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        let p50 = times[times.len() / 2];
        let min = times[0];
        let ops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        assert_eq!(out[0] as i32, 3 * 2 * k as i32);
        eprintln!(
            "[bench] TiledGemm U8xI8 512x512x512: p50={p50:.3} ms (min={min:.3} ms) | {:.1} GOPS (peak {:.1}) | artifact={}",
            ops / (p50 * 1e6),
            ops / (min * 1e6),
            compiled.artifact_path().display(),
        );
    }

    // 3. FP32 QuantGemv 4096x4096
    {
        let (m, k) = (4096usize, 4096usize);
        let prog = KernelProgram {
            name: "bench_cpu_hybrid_gemv_f32_4096".to_owned(),
            entry_symbol: None,
            body: KernelBody::QuantGemv {
                m,
                k,
                weight_enc: QuantEncoding::F32,
                act_enc: QuantEncoding::F32,
                out_enc: QuantEncoding::F32,
                grouped_experts: None,
            },
            schedule: test_schedule(),
            epilogue: Vec::new(),
            tune_space: None,
            description: "Bench FP32 GEMV 4096x4096".to_owned(),
        };
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        let func: unsafe extern "C" fn(
            *const f32,
            *const u8,
            *const f32,
            *const f32,
            *mut f32,
            *const f32,
            *const f32,
            *mut u8,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym) };
        let w = vec![0.125_f32; m * k];
        let x = vec![0.5_f32; k];
        let mut out = vec![0.0_f32; m];
        for _ in 0..10 {
            unsafe {
                func(
                    w.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    m as i32,
                    k as i32,
                );
            }
        }
        let mut times = Vec::with_capacity(40);
        for _ in 0..40 {
            let t0 = Instant::now();
            unsafe {
                func(
                    w.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    m as i32,
                    k as i32,
                );
            }
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        let p50 = times[times.len() / 2];
        let min = times[0];
        let bytes = (m * k * 4) as f64;
        eprintln!(
            "[bench] QuantGemv FP32 4096x4096: p50={p50:.3} ms (min={min:.3} ms) | {:.1} GB/s (peak {:.1})",
            bytes / (p50 * 1e6),
            bytes / (min * 1e6),
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    reason = "Compiles and verifies all declarative stdlib/vision.lam kernels end-to-end on the host CPU"
)]
fn test_live_cpu_vision_lam_stdlib_parity() {
    let dir = tempfile::tempdir().unwrap();
    let cache = KernelCache::new(dir.path()).unwrap();
    let rt = CpuSimdRuntime::detect_local(cache);

    let src = include_str!("../../../stdlib/vision.lam");
    let kernels = laminar_core::lang::parse_lam(src).unwrap();
    let find = |name: &str| kernels.iter().find(|k| k.name == name).unwrap().clone();

    // 1. vision_conv2d_f32_k3s1_res_relu (3x3 s=1 p=1 FP32 + bias + residual + relu)
    {
        let (in_h, in_w, in_ch, out_ch) = (17usize, 23usize, 19usize, 25usize);
        let prog = find("vision_conv2d_f32_k3s1_res_relu");
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        // SAFETY: Matches ContractGeometry::Conv2d ABI (x, w, out, bias, residual, in_h, in_w, in_ch, out_ch, out_h, out_w).
        let func: unsafe extern "C" fn(
            *const f32,
            *const f32,
            *mut f32,
            *const f32,
            *const f32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym) };
        let x: Vec<f32> = (0..in_h * in_w * in_ch)
            .map(|i| ((i as i32 * 13 + 7) % 23 - 11) as f32 * 0.05)
            .collect();
        let w: Vec<f32> = (0..out_ch * 9 * in_ch)
            .map(|i| ((i as i32 * 17 + 3) % 19 - 9) as f32 * 0.04)
            .collect();
        let bias: Vec<f32> = (0..out_ch).map(|i| (i as f32 - 12.0) * 0.03).collect();
        let res: Vec<f32> = (0..in_h * in_w * out_ch)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
            .collect();
        let mut out = vec![0.0_f32; in_h * in_w * out_ch];
        unsafe {
            func(
                x.as_ptr(),
                w.as_ptr(),
                out.as_mut_ptr(),
                bias.as_ptr(),
                res.as_ptr(),
                in_h as i32,
                in_w as i32,
                in_ch as i32,
                out_ch as i32,
                in_h as i32,
                in_w as i32,
            );
        }
        let mut max_err = 0.0_f64;
        for oh in 0..in_h {
            for ow in 0..in_w {
                for (oc, &b_oc) in bias.iter().enumerate() {
                    let mut acc = 0.0_f64;
                    for ky in 0..3isize {
                        let iy = oh as isize + ky - 1;
                        if iy < 0 || iy >= in_h as isize {
                            continue;
                        }
                        for kx in 0..3isize {
                            let ix = ow as isize + kx - 1;
                            if ix < 0 || ix >= in_w as isize {
                                continue;
                            }
                            let x_base = ((iy as usize) * in_w + (ix as usize)) * in_ch;
                            let w_base = (oc * 9 + (ky as usize) * 3 + (kx as usize)) * in_ch;
                            for ic in 0..in_ch {
                                acc += f64::from(x[x_base + ic]) * f64::from(w[w_base + ic]);
                            }
                        }
                    }
                    let idx = (oh * in_w + ow) * out_ch + oc;
                    let expected = (acc + f64::from(b_oc) + f64::from(res[idx])).max(0.0);
                    max_err = max_err.max((f64::from(out[idx]) - expected).abs());
                }
            }
        }
        assert!(max_err < 1e-4, "vision_conv2d_f32 max_err={max_err}");
    }

    // 2. vision_conv2d_u8_i8_k3s2_requant (3x3 s=2 p=1 u8 x int8 -> u8 with scale + bias + relu + requant)
    {
        let (in_h, in_w, in_ch, out_ch) = (24usize, 32usize, 20usize, 36usize);
        let (out_h, out_w) = (12usize, 16usize);
        let prog = find("vision_conv2d_u8_i8_k3s2_requant");
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        // SAFETY: Matches ContractGeometry::Conv2d ABI (x, w, out, scale, bias, inv_out_scale, in_h, in_w, in_ch, out_ch, out_h, out_w).
        let func: unsafe extern "C" fn(
            *const u8,
            *const i8,
            *mut u8,
            *const f32,
            *const f32,
            f32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym) };
        let x: Vec<u8> = (0..in_h * in_w * in_ch)
            .map(|i| ((i * 31 + 5) % 200) as u8)
            .collect();
        let w: Vec<i8> = (0..out_ch * 9 * in_ch)
            .map(|i| (((i * 29 + 11) % 63) as i32 - 31) as i8)
            .collect();
        let scale: Vec<f32> = (0..out_ch).map(|i| 0.0004 + (i as f32) * 0.00001).collect();
        let bias: Vec<f32> = (0..out_ch).map(|i| (i as f32 - 18.0) * 0.25).collect();
        let inv_out_scale = 8.0_f32;
        let mut out = vec![0_u8; out_h * out_w * out_ch];
        unsafe {
            func(
                x.as_ptr(),
                w.as_ptr(),
                out.as_mut_ptr(),
                scale.as_ptr(),
                bias.as_ptr(),
                inv_out_scale,
                in_h as i32,
                in_w as i32,
                in_ch as i32,
                out_ch as i32,
                out_h as i32,
                out_w as i32,
            );
        }
        let mut max_diff = 0i32;
        for oh in 0..out_h {
            for ow in 0..out_w {
                for oc in 0..out_ch {
                    let mut acc = 0_i32;
                    for ky in 0..3isize {
                        let iy = (oh as isize) * 2 + ky - 1;
                        if iy < 0 || iy >= in_h as isize {
                            continue;
                        }
                        for kx in 0..3isize {
                            let ix = (ow as isize) * 2 + kx - 1;
                            if ix < 0 || ix >= in_w as isize {
                                continue;
                            }
                            let x_base = ((iy as usize) * in_w + (ix as usize)) * in_ch;
                            let w_base = (oc * 9 + (ky as usize) * 3 + (kx as usize)) * in_ch;
                            for ic in 0..in_ch {
                                acc += i32::from(x[x_base + ic]) * i32::from(w[w_base + ic]);
                            }
                        }
                    }
                    let y = ((acc as f32) * scale[oc] + bias[oc]).max(0.0);
                    let q = (y * inv_out_scale).clamp(0.0, 255.0).round_ties_even() as u8;
                    let idx = (oh * out_w + ow) * out_ch + oc;
                    max_diff = max_diff.max((i32::from(out[idx]) - i32::from(q)).abs());
                }
            }
        }
        assert!(
            max_diff <= 1,
            "vision_conv2d_u8_i8_k3s2 max_diff={max_diff}"
        );
    }

    // 3. vision_conv2d_u8_i8_k1s1_tail (zero-copy 1x1 pointwise path, out_ch=24)
    {
        let (h, w_dim, in_ch, out_ch) = (16usize, 20usize, 32usize, 24usize);
        let prog = find("vision_conv2d_u8_i8_k1s1_tail");
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        let func: unsafe extern "C" fn(
            *const u8,
            *const i8,
            *mut u8,
            *const f32,
            *const f32,
            f32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym) };
        let x: Vec<u8> = (0..h * w_dim * in_ch)
            .map(|i| ((i * 19 + 3) % 180) as u8)
            .collect();
        let wt: Vec<i8> = (0..out_ch * in_ch)
            .map(|i| (((i * 23 + 7) % 61) as i32 - 30) as i8)
            .collect();
        let scale = vec![0.001_f32; out_ch];
        let bias = vec![2.0_f32; out_ch];
        let mut out = vec![0_u8; h * w_dim * out_ch];
        unsafe {
            func(
                x.as_ptr(),
                wt.as_ptr(),
                out.as_mut_ptr(),
                scale.as_ptr(),
                bias.as_ptr(),
                4.0,
                h as i32,
                w_dim as i32,
                in_ch as i32,
                out_ch as i32,
                h as i32,
                w_dim as i32,
            );
        }
        for pix in 0..h * w_dim {
            for oc in 0..out_ch {
                let mut acc = 0_i32;
                for ic in 0..in_ch {
                    acc += i32::from(x[pix * in_ch + ic]) * i32::from(wt[oc * in_ch + ic]);
                }
                let y = ((acc as f32) * scale[oc] + bias[oc]).max(0.0);
                let q = (y * 4.0).clamp(0.0, 255.0).round_ties_even() as u8;
                assert!((i32::from(out[pix * out_ch + oc]) - i32::from(q)).abs() <= 1);
            }
        }
        // Also verify packed_weights = true variant matches bit-exact!
        let packed_w =
            laminar_core::dsl::pack_weights_oihw_to_cpu_vnni_oc16_ic4(&wt, out_ch, in_ch, 1)
                .unwrap();
        let prog_p = find("vision_conv2d_u8_i8_k1s1_tail_packed");
        let compiled_p = rt.compile_and_load(&prog_p).unwrap();
        let sym_p = compiled_p.symbol_ptr().unwrap();
        let func_p: unsafe extern "C" fn(
            *const u8,
            *const i8,
            *mut u8,
            *const f32,
            *const f32,
            f32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym_p) };
        let mut out_p = vec![0_u8; h * w_dim * out_ch];
        unsafe {
            func_p(
                x.as_ptr(),
                packed_w.as_ptr(),
                out_p.as_mut_ptr(),
                scale.as_ptr(),
                bias.as_ptr(),
                4.0,
                h as i32,
                w_dim as i32,
                in_ch as i32,
                out_ch as i32,
                h as i32,
                w_dim as i32,
            );
        }
        assert_eq!(
            out_p, out,
            "packed_weights=true must match raw OHWI bit-exact"
        );
    }

    // 4. vision_fpn_fuse_add_f32 (TileProgram upsample_add + relu alias)
    {
        let (pixels, ch) = (512usize, 64usize);
        let prog = find("vision_fpn_fuse_add_f32");
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        let func: unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, f32, f32) =
            unsafe { std::mem::transmute(sym) };
        let lo: Vec<f32> = (0..pixels * ch)
            .map(|i| ((i as i32 * 7) % 19 - 9) as f32 * 0.1)
            .collect();
        let lat: Vec<f32> = (0..pixels * ch)
            .map(|i| ((i as i32 * 11) % 17 - 8) as f32 * 0.1)
            .collect();
        let mut out = vec![0.0_f32; pixels * ch];
        unsafe {
            func(
                lo.as_ptr(),
                lat.as_ptr(),
                out.as_mut_ptr(),
                pixels as i32,
                ch as i32,
                0.7,
                0.3,
            );
        }
        for i in 0..pixels * ch {
            let expected = (lo[i] * 0.7 + lat[i] * 0.3).max(0.0);
            assert!((out[i] - expected).abs() < 1e-5);
        }
    }

    // 5. vision_dsnt_soft_argmax (TileProgram softmax_norm alias -> 2D expected coordinates)
    {
        let (num_maps, side) = (16usize, 16usize);
        let hw = side * side;
        let prog = find("vision_dsnt_soft_argmax");
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        let func: unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, i32, i32) =
            unsafe { std::mem::transmute(sym) };
        let mut grid_x = vec![0.0_f32; hw];
        let mut grid_y = vec![0.0_f32; hw];
        for y in 0..side {
            for x in 0..side {
                grid_x[y * side + x] = (x as f32 + 0.5) / side as f32;
                grid_y[y * side + x] = (y as f32 + 0.5) / side as f32;
            }
        }
        let logits: Vec<f32> = (0..num_maps * hw)
            .map(|i| ((i as i32 * 17 + 5) % 41 - 20) as f32 * 0.25)
            .collect();
        let mut coords = vec![0.0_f32; num_maps * 2];
        unsafe {
            func(
                logits.as_ptr(),
                grid_x.as_ptr(),
                grid_y.as_ptr(),
                coords.as_mut_ptr(),
                num_maps as i32,
                hw as i32,
            );
        }
        for m in 0..num_maps {
            let slice = &logits[m * hw..(m + 1) * hw];
            let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = slice.iter().map(|&v| f64::from(v - max_v).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let mut ex = 0.0_f64;
            let mut ey = 0.0_f64;
            for i in 0..hw {
                let p = exps[i] / sum_e;
                ex += p * f64::from(grid_x[i]);
                ey += p * f64::from(grid_y[i]);
            }
            assert!(
                (f64::from(coords[m * 2]) - ex).abs() < 1e-5,
                "DSNT x mismatch at map {m}"
            );
            assert!(
                (f64::from(coords[m * 2 + 1]) - ey).abs() < 1e-5,
                "DSNT y mismatch at map {m}"
            );
        }
    }
}

#[test]
#[ignore = "Manual host throughput benchmark for declarative stdlib/vision.lam kernels"]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "Measures end-to-end latency and GOPS/GFLOP/s of declarative stdlib/vision.lam conv2d and DSNT kernels"
)]
fn bench_live_cpu_vision_lam_throughput() {
    use std::time::Instant;

    let dir = tempfile::tempdir().unwrap();
    let cache = KernelCache::new(dir.path()).unwrap();
    let rt = CpuSimdRuntime::detect_local(cache);

    let src = include_str!("../../../stdlib/vision.lam");
    let kernels = laminar_core::lang::parse_lam(src).unwrap();
    let find = |name: &str| kernels.iter().find(|k| k.name == name).unwrap().clone();

    // 1. Declarative .lam INT8 Conv2d 3x3 s=2 (240x320x32 -> 120x160x48)
    {
        let (in_h, in_w, in_ch, out_ch, out_h, out_w) =
            (240usize, 320usize, 32usize, 48usize, 120usize, 160usize);
        let prog = find("vision_conv2d_u8_i8_k3s2_requant");
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        let func: unsafe extern "C" fn(
            *const u8,
            *const i8,
            *mut u8,
            *const f32,
            *const f32,
            f32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym) };
        let x = vec![4u8; in_h * in_w * in_ch];
        let w = vec![2i8; out_ch * 9 * in_ch];
        let scale = vec![0.001f32; out_ch];
        let bias = vec![0.5f32; out_ch];
        let mut out = vec![0u8; out_h * out_w * out_ch];
        for _ in 0..10 {
            unsafe {
                func(
                    x.as_ptr(),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    scale.as_ptr(),
                    bias.as_ptr(),
                    4.0,
                    in_h as i32,
                    in_w as i32,
                    in_ch as i32,
                    out_ch as i32,
                    out_h as i32,
                    out_w as i32,
                );
            }
        }
        let mut times = Vec::with_capacity(60);
        for _ in 0..60 {
            let t0 = Instant::now();
            unsafe {
                func(
                    x.as_ptr(),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    scale.as_ptr(),
                    bias.as_ptr(),
                    4.0,
                    in_h as i32,
                    in_w as i32,
                    in_ch as i32,
                    out_ch as i32,
                    out_h as i32,
                    out_w as i32,
                );
            }
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        let p50 = times[times.len() / 2];
        let min = times[0];
        let ops = 2.0 * (out_h * out_w * out_ch * 9 * in_ch) as f64;
        eprintln!(
            "[bench] .lam Conv2d U8xI8 3x3 s=2 (240x320x32->48): p50={p50:.3} ms (min={min:.3} ms) | {:.1} GOPS (peak {:.1})",
            ops / (p50 * 1e6),
            ops / (min * 1e6),
        );
    }

    // 2. Declarative .lam FP32 Conv2d 3x3 s=1 (64x64x32 -> 64x64x48)
    {
        let (in_h, in_w, in_ch, out_ch) = (64usize, 64usize, 32usize, 48usize);
        let prog = find("vision_conv2d_f32_k3s1_bias_relu");
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        let func: unsafe extern "C" fn(
            *const f32,
            *const f32,
            *mut f32,
            *const f32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym) };
        let x = vec![0.25f32; in_h * in_w * in_ch];
        let w = vec![0.1f32; out_ch * 9 * in_ch];
        let bias = vec![0.05f32; out_ch];
        let mut out = vec![0.0f32; in_h * in_w * out_ch];
        for _ in 0..10 {
            unsafe {
                func(
                    x.as_ptr(),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    bias.as_ptr(),
                    in_h as i32,
                    in_w as i32,
                    in_ch as i32,
                    out_ch as i32,
                    in_h as i32,
                    in_w as i32,
                );
            }
        }
        let mut times = Vec::with_capacity(60);
        for _ in 0..60 {
            let t0 = Instant::now();
            unsafe {
                func(
                    x.as_ptr(),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    bias.as_ptr(),
                    in_h as i32,
                    in_w as i32,
                    in_ch as i32,
                    out_ch as i32,
                    in_h as i32,
                    in_w as i32,
                );
            }
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        let p50 = times[times.len() / 2];
        let min = times[0];
        let flops = 2.0 * (in_h * in_w * out_ch * 9 * in_ch) as f64;
        eprintln!(
            "[bench] .lam Conv2d FP32 3x3 s=1 (64x64x32->48): p50={p50:.3} ms (min={min:.3} ms) | {:.1} GFLOP/s (peak {:.1})",
            flops / (p50 * 1e6),
            flops / (min * 1e6),
        );
    }

    // 3. Declarative .lam 1x1 Pointwise INT8 Conv2d (60x80x48 -> 24, zero-copy)
    {
        let (h, w_dim, in_ch, out_ch) = (60usize, 80usize, 48usize, 24usize);
        let prog = find("vision_conv2d_u8_i8_k1s1_tail");
        let compiled = rt.compile_and_load(&prog).unwrap();
        let sym = compiled.symbol_ptr().unwrap();
        let func: unsafe extern "C" fn(
            *const u8,
            *const i8,
            *mut u8,
            *const f32,
            *const f32,
            f32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym) };
        let x = vec![4u8; h * w_dim * in_ch];
        let w = vec![2i8; out_ch * in_ch];
        let scale = vec![0.001f32; out_ch];
        let bias = vec![0.5f32; out_ch];
        let mut out = vec![0u8; h * w_dim * out_ch];
        for _ in 0..10 {
            unsafe {
                func(
                    x.as_ptr(),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    scale.as_ptr(),
                    bias.as_ptr(),
                    4.0,
                    h as i32,
                    w_dim as i32,
                    in_ch as i32,
                    out_ch as i32,
                    h as i32,
                    w_dim as i32,
                );
            }
        }
        let mut times = Vec::with_capacity(80);
        for _ in 0..80 {
            let t0 = Instant::now();
            unsafe {
                func(
                    x.as_ptr(),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    scale.as_ptr(),
                    bias.as_ptr(),
                    4.0,
                    h as i32,
                    w_dim as i32,
                    in_ch as i32,
                    out_ch as i32,
                    h as i32,
                    w_dim as i32,
                );
            }
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        let p50 = times[times.len() / 2];
        let min = times[0];
        let ops = 2.0 * (h * w_dim * out_ch * in_ch) as f64;
        eprintln!(
            "[bench] .lam Conv2d U8xI8 1x1 s=1 (60x80x48->24): p50={p50:.3} ms (min={min:.3} ms) | {:.1} GOPS (peak {:.1})",
            ops / (p50 * 1e6),
            ops / (min * 1e6),
        );

        // 4. Pre-packed weights 1x1 s=1 (60x80x48 -> 24, 0 weight repacking + 8x12 exact tail)
        let packed_w =
            laminar_core::dsl::pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w, out_ch, in_ch, 1)
                .unwrap();
        let prog_p = find("vision_conv2d_u8_i8_k1s1_tail_packed");
        let compiled_p = rt.compile_and_load(&prog_p).unwrap();
        let sym_p = compiled_p.symbol_ptr().unwrap();
        let func_p: unsafe extern "C" fn(
            *const u8,
            *const i8,
            *mut u8,
            *const f32,
            *const f32,
            f32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
        ) = unsafe { std::mem::transmute(sym_p) };
        for _ in 0..10 {
            unsafe {
                func_p(
                    x.as_ptr(),
                    packed_w.as_ptr(),
                    out.as_mut_ptr(),
                    scale.as_ptr(),
                    bias.as_ptr(),
                    4.0,
                    h as i32,
                    w_dim as i32,
                    in_ch as i32,
                    out_ch as i32,
                    h as i32,
                    w_dim as i32,
                );
            }
        }
        let mut times_p = Vec::with_capacity(80);
        for _ in 0..80 {
            let t0 = Instant::now();
            unsafe {
                func_p(
                    x.as_ptr(),
                    packed_w.as_ptr(),
                    out.as_mut_ptr(),
                    scale.as_ptr(),
                    bias.as_ptr(),
                    4.0,
                    h as i32,
                    w_dim as i32,
                    in_ch as i32,
                    out_ch as i32,
                    h as i32,
                    w_dim as i32,
                );
            }
            times_p.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_p.sort_by(f64::total_cmp);
        let p50_p = times_p[times_p.len() / 2];
        let min_p = times_p[0];
        eprintln!(
            "[bench] .lam Conv2d U8xI8 1x1 s=1 PACKED (60x80x48->24): p50={p50_p:.3} ms (min={min_p:.3} ms) | {:.1} GOPS (peak {:.1})",
            ops / (p50_p * 1e6),
            ops / (min_p * 1e6),
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "Verifies multi-op single-dispatch emit_cpu_bundle graph execution bit-exact against standalone .lam kernels"
)]
fn test_live_cpu_bundle_multi_op_vision_graph_parity() {
    #[repr(C)]
    struct LaminarCpuBundleOp {
        r#fn: *const std::ffi::c_void,
        args: *const std::ffi::c_void,
        use_ecores: i32,
        pad: i32,
    }

    let dir = tempfile::tempdir().unwrap();
    let cache = KernelCache::new(dir.path()).unwrap();
    let rt = CpuSimdRuntime::detect_local(cache);
    let arch = if cfg!(target_arch = "aarch64") {
        laminar_core::dsl::TargetArch::CpuNeon
    } else {
        laminar_core::dsl::TargetArch::CpuAvx2
    };

    let src = include_str!("../../../stdlib/vision.lam");
    let kernels = laminar_core::lang::parse_lam(src).unwrap();
    let bundle = laminar_core::dsl::emit_cpu_bundle("vision_stdlib_bundle", &kernels, arch)
        .expect("emit_cpu_bundle");
    let compiled = rt.compile_emitted(&bundle).expect("compile cpu bundle");

    let run_graph: unsafe extern "C" fn(*const LaminarCpuBundleOp, i32, i32) =
        unsafe { std::mem::transmute(compiled.symbol_ptr().unwrap()) };
    let k3s2_thunk = compiled
        .lookup("vision_conv2d_u8_i8_k3s2_requant_thunk")
        .unwrap();
    let k1p_thunk = compiled
        .lookup("vision_conv2d_u8_i8_k1s1_tail_packed_thunk")
        .unwrap();
    let fpn_thunk = compiled.lookup("vision_fpn_fuse_add_f32_thunk").unwrap();
    let dsnt_thunk = compiled.lookup("vision_dsnt_soft_argmax_thunk").unwrap();

    // Standalone symbols inside the same compiled library for bit-exact comparison
    let k3s2_fn: unsafe extern "C" fn(
        *const u8,
        *const i8,
        *mut u8,
        *const f32,
        *const f32,
        f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
    ) = unsafe {
        std::mem::transmute(compiled.lookup("vision_conv2d_u8_i8_k3s2_requant").unwrap())
    };
    let k1p_fn: unsafe extern "C" fn(
        *const u8,
        *const i8,
        *mut u8,
        *const f32,
        *const f32,
        f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
    ) = unsafe {
        std::mem::transmute(
            compiled
                .lookup("vision_conv2d_u8_i8_k1s1_tail_packed")
                .unwrap(),
        )
    };
    let fpn_fn: unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, f32, f32) =
        unsafe { std::mem::transmute(compiled.lookup("vision_fpn_fuse_add_f32").unwrap()) };
    let dsnt_fn: unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, i32, i32) =
        unsafe { std::mem::transmute(compiled.lookup("vision_dsnt_soft_argmax").unwrap()) };

    // Chain: Conv3x3 s=2 (32x40x32 -> 16x20x48) -> Conv1x1 packed (16x20x48 -> 16x20x24)
    // + FPN fuse add (256x32) + DSNT (16 maps x 256) in ONE single-wakeup HybridPool graph!
    let (h0, w0, c0, c1, c2) = (32usize, 40usize, 32usize, 48usize, 24usize);
    let (h1, w1) = (16usize, 20usize);
    let x0: Vec<u8> = (0..h0 * w0 * c0)
        .map(|i| ((i * 29 + 7) % 190) as u8)
        .collect();
    let w_conv1: Vec<i8> = (0..c1 * 9 * c0)
        .map(|i| (((i * 17 + 3) % 51) as i32 - 25) as i8)
        .collect();
    let sc1 = vec![0.0005_f32; c1];
    let b1 = vec![1.0_f32; c1];

    let w_conv2_raw: Vec<i8> = (0..c2 * c1)
        .map(|i| (((i * 23 + 11) % 45) as i32 - 22) as i8)
        .collect();
    let w_conv2 =
        laminar_core::dsl::pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_conv2_raw, c2, c1, 1).unwrap();
    let sc2 = vec![0.0008_f32; c2];
    let b2 = vec![0.5_f32; c2];

    let fpn_lo: Vec<f32> = (0..256 * 32)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
        .collect();
    let fpn_lat: Vec<f32> = (0..256 * 32)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let (num_maps, hw) = (16usize, 256usize);
    let logits: Vec<f32> = (0..num_maps * hw)
        .map(|i| ((i * 17 + 5) % 41) as f32 * 0.1 - 2.0)
        .collect();
    let grid_x: Vec<f32> = (0..hw).map(|i| ((i % 16) as f32 + 0.5) / 16.0).collect();
    let grid_y: Vec<f32> = (0..hw).map(|i| ((i / 16) as f32 + 0.5) / 16.0).collect();

    // 1. Standalone sequential reference
    let mut mid_ref = vec![0_u8; h1 * w1 * c1];
    let mut out_ref = vec![0_u8; h1 * w1 * c2];
    let mut fpn_ref = vec![0.0_f32; 256 * 32];
    let mut coords_ref = vec![0.0_f32; num_maps * 2];
    unsafe {
        k3s2_fn(
            x0.as_ptr(),
            w_conv1.as_ptr(),
            mid_ref.as_mut_ptr(),
            sc1.as_ptr(),
            b1.as_ptr(),
            6.0,
            h0 as i32,
            w0 as i32,
            c0 as i32,
            c1 as i32,
            h1 as i32,
            w1 as i32,
        );
        k1p_fn(
            mid_ref.as_ptr(),
            w_conv2.as_ptr(),
            out_ref.as_mut_ptr(),
            sc2.as_ptr(),
            b2.as_ptr(),
            4.0,
            h1 as i32,
            w1 as i32,
            c1 as i32,
            c2 as i32,
            h1 as i32,
            w1 as i32,
        );
        fpn_fn(
            fpn_lo.as_ptr(),
            fpn_lat.as_ptr(),
            fpn_ref.as_mut_ptr(),
            256,
            32,
            0.7,
            0.3,
        );
        dsnt_fn(
            logits.as_ptr(),
            grid_x.as_ptr(),
            grid_y.as_ptr(),
            coords_ref.as_mut_ptr(),
            num_maps as i32,
            hw as i32,
        );
    }

    // 2. Single-dispatch multi-op HybridPool graph via laminar_cpu_bundle_run_graph
    let mut mid_g = vec![0_u8; h1 * w1 * c1];
    let mut out_g = vec![0_u8; h1 * w1 * c2];
    let mut fpn_g = vec![0.0_f32; 256 * 32];
    let mut coords_g = vec![0.0_f32; num_maps * 2];

    let args0: [u64; 12] = [
        x0.as_ptr() as u64,
        w_conv1.as_ptr() as u64,
        mid_g.as_mut_ptr() as u64,
        sc1.as_ptr() as u64,
        b1.as_ptr() as u64,
        u64::from(6.0_f32.to_bits()),
        h0 as u64,
        w0 as u64,
        c0 as u64,
        c1 as u64,
        h1 as u64,
        w1 as u64,
    ];
    let args1: [u64; 12] = [
        mid_g.as_ptr() as u64,
        w_conv2.as_ptr() as u64,
        out_g.as_mut_ptr() as u64,
        sc2.as_ptr() as u64,
        b2.as_ptr() as u64,
        u64::from(4.0_f32.to_bits()),
        h1 as u64,
        w1 as u64,
        c1 as u64,
        c2 as u64,
        h1 as u64,
        w1 as u64,
    ];
    let args2: [u64; 7] = [
        fpn_lo.as_ptr() as u64,
        fpn_lat.as_ptr() as u64,
        fpn_g.as_mut_ptr() as u64,
        256,
        32,
        u64::from(0.7_f32.to_bits()),
        u64::from(0.3_f32.to_bits()),
    ];
    let args3: [u64; 6] = [
        logits.as_ptr() as u64,
        grid_x.as_ptr() as u64,
        grid_y.as_ptr() as u64,
        coords_g.as_mut_ptr() as u64,
        num_maps as u64,
        hw as u64,
    ];

    let ops = [
        LaminarCpuBundleOp {
            r#fn: k3s2_thunk,
            args: args0.as_ptr().cast(),
            use_ecores: 0,
            pad: 0,
        },
        LaminarCpuBundleOp {
            r#fn: k1p_thunk,
            args: args1.as_ptr().cast(),
            use_ecores: 0,
            pad: 0,
        },
        LaminarCpuBundleOp {
            r#fn: fpn_thunk,
            args: args2.as_ptr().cast(),
            use_ecores: 0,
            pad: 0,
        },
        LaminarCpuBundleOp {
            r#fn: dsnt_thunk,
            args: args3.as_ptr().cast(),
            use_ecores: 0,
            pad: 0,
        },
    ];
    unsafe { run_graph(ops.as_ptr(), ops.len() as i32, 0) };

    assert_eq!(mid_g, mid_ref, "conv3x3 s=2 graph output mismatch");
    assert_eq!(out_g, out_ref, "conv1x1 packed graph output mismatch");
    assert_eq!(fpn_g, fpn_ref, "fpn_fuse_add graph output mismatch");
    assert_eq!(coords_g, coords_ref, "dsnt graph output mismatch");
}

#[test]
#[ignore = "Manual host benchmark comparing single-dispatch emit_cpu_bundle graph vs per-op calls"]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "Measures single-wakeup multi-op SpinBarrier graph speedup across chained stdlib/vision.lam layers"
)]
fn bench_live_cpu_bundle_vision_graph() {
    use std::time::Instant;

    #[repr(C)]
    struct LaminarCpuBundleOp {
        r#fn: *const std::ffi::c_void,
        args: *const std::ffi::c_void,
        use_ecores: i32,
        pad: i32,
    }

    let dir = tempfile::tempdir().unwrap();
    let cache = KernelCache::new(dir.path()).unwrap();
    let rt = CpuSimdRuntime::detect_local(cache);
    let arch = if cfg!(target_arch = "aarch64") {
        laminar_core::dsl::TargetArch::CpuNeon
    } else {
        laminar_core::dsl::TargetArch::CpuAvx2
    };
    let src = include_str!("../../../stdlib/vision.lam");
    let kernels = laminar_core::lang::parse_lam(src).unwrap();
    let bundle = laminar_core::dsl::emit_cpu_bundle("vision_stdlib_bundle", &kernels, arch)
        .expect("emit_cpu_bundle");
    let compiled = rt.compile_emitted(&bundle).expect("compile cpu bundle");

    let run_graph: unsafe extern "C" fn(*const LaminarCpuBundleOp, i32, i32) =
        unsafe { std::mem::transmute(compiled.symbol_ptr().unwrap()) };
    let k1p_thunk = compiled
        .lookup("vision_conv2d_u8_i8_k1s1_tail_packed_thunk")
        .unwrap();
    let k1p_fn: unsafe extern "C" fn(
        *const u8,
        *const i8,
        *mut u8,
        *const f32,
        *const f32,
        f32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
    ) = unsafe {
        std::mem::transmute(
            compiled
                .lookup("vision_conv2d_u8_i8_k1s1_tail_packed")
                .unwrap(),
        )
    };

    // 6-layer chained 1x1 packed INT8 pipeline (60x80x48 -> 48 -> ... -> 24)
    let (h, w_dim, c_in, c_out) = (60usize, 80usize, 48usize, 48usize);
    let x = vec![4_u8; h * w_dim * c_in];
    let mut b_a = vec![0_u8; h * w_dim * c_out];
    let mut b_b = vec![0_u8; h * w_dim * c_out];
    let w_raw = vec![2_i8; c_out * c_in];
    let w_pk =
        laminar_core::dsl::pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_raw, c_out, c_in, 1).unwrap();
    let sc = vec![0.001_f32; c_out];
    let bi = vec![0.5_f32; c_out];

    let mk_args = |inp: *const u8, outp: *mut u8| -> [u64; 12] {
        [
            inp as u64,
            w_pk.as_ptr() as u64,
            outp as u64,
            sc.as_ptr() as u64,
            bi.as_ptr() as u64,
            u64::from(4.0_f32.to_bits()),
            h as u64,
            w_dim as u64,
            c_in as u64,
            c_out as u64,
            h as u64,
            w_dim as u64,
        ]
    };
    let a0 = mk_args(x.as_ptr(), b_a.as_mut_ptr());
    let a1 = mk_args(b_a.as_ptr(), b_b.as_mut_ptr());
    let a2 = mk_args(b_b.as_ptr(), b_a.as_mut_ptr());
    let a3 = mk_args(b_a.as_ptr(), b_b.as_mut_ptr());
    let a4 = mk_args(b_b.as_ptr(), b_a.as_mut_ptr());
    let a5 = mk_args(b_a.as_ptr(), b_b.as_mut_ptr());
    let ops = [
        LaminarCpuBundleOp {
            r#fn: k1p_thunk,
            args: a0.as_ptr().cast(),
            use_ecores: 1,
            pad: 0,
        },
        LaminarCpuBundleOp {
            r#fn: k1p_thunk,
            args: a1.as_ptr().cast(),
            use_ecores: 1,
            pad: 0,
        },
        LaminarCpuBundleOp {
            r#fn: k1p_thunk,
            args: a2.as_ptr().cast(),
            use_ecores: 1,
            pad: 0,
        },
        LaminarCpuBundleOp {
            r#fn: k1p_thunk,
            args: a3.as_ptr().cast(),
            use_ecores: 1,
            pad: 0,
        },
        LaminarCpuBundleOp {
            r#fn: k1p_thunk,
            args: a4.as_ptr().cast(),
            use_ecores: 1,
            pad: 0,
        },
        LaminarCpuBundleOp {
            r#fn: k1p_thunk,
            args: a5.as_ptr().cast(),
            use_ecores: 1,
            pad: 0,
        },
    ];

    for _ in 0..10 {
        unsafe { run_graph(ops.as_ptr(), ops.len() as i32, 0) };
    }
    let mut t_graph = Vec::with_capacity(80);
    for _ in 0..80 {
        let t0 = Instant::now();
        unsafe { run_graph(ops.as_ptr(), ops.len() as i32, 0) };
        t_graph.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut t_sep = Vec::with_capacity(80);
    for _ in 0..80 {
        let t0 = Instant::now();
        unsafe {
            k1p_fn(
                x.as_ptr(),
                w_pk.as_ptr(),
                b_a.as_mut_ptr(),
                sc.as_ptr(),
                bi.as_ptr(),
                4.0,
                h as i32,
                w_dim as i32,
                c_in as i32,
                c_out as i32,
                h as i32,
                w_dim as i32,
            );
            k1p_fn(
                b_a.as_ptr(),
                w_pk.as_ptr(),
                b_b.as_mut_ptr(),
                sc.as_ptr(),
                bi.as_ptr(),
                4.0,
                h as i32,
                w_dim as i32,
                c_in as i32,
                c_out as i32,
                h as i32,
                w_dim as i32,
            );
            k1p_fn(
                b_b.as_ptr(),
                w_pk.as_ptr(),
                b_a.as_mut_ptr(),
                sc.as_ptr(),
                bi.as_ptr(),
                4.0,
                h as i32,
                w_dim as i32,
                c_in as i32,
                c_out as i32,
                h as i32,
                w_dim as i32,
            );
            k1p_fn(
                b_a.as_ptr(),
                w_pk.as_ptr(),
                b_b.as_mut_ptr(),
                sc.as_ptr(),
                bi.as_ptr(),
                4.0,
                h as i32,
                w_dim as i32,
                c_in as i32,
                c_out as i32,
                h as i32,
                w_dim as i32,
            );
            k1p_fn(
                b_b.as_ptr(),
                w_pk.as_ptr(),
                b_a.as_mut_ptr(),
                sc.as_ptr(),
                bi.as_ptr(),
                4.0,
                h as i32,
                w_dim as i32,
                c_in as i32,
                c_out as i32,
                h as i32,
                w_dim as i32,
            );
            k1p_fn(
                b_a.as_ptr(),
                w_pk.as_ptr(),
                b_b.as_mut_ptr(),
                sc.as_ptr(),
                bi.as_ptr(),
                4.0,
                h as i32,
                w_dim as i32,
                c_in as i32,
                c_out as i32,
                h as i32,
                w_dim as i32,
            );
        }
        t_sep.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    t_graph.sort_by(f64::total_cmp);
    t_sep.sort_by(f64::total_cmp);
    let p50_g = t_graph[t_graph.len() / 2];
    let p50_s = t_sep[t_sep.len() / 2];
    eprintln!(
        "[bench] .lam 6-op 1x1 packed graph: single-dispatch={p50_g:.3} ms (min={:.3} ms) vs 6 separate calls={p50_s:.3} ms (min={:.3} ms) | {:.2}x",
        t_graph[0],
        t_sep[0],
        p50_s / p50_g
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Live Metal integration test verifies both FusedElementwise and Softmax pipelines end-to-end"
)]
fn test_live_metal_fused_elementwise_and_softmax() {
    let dir = tempfile::tempdir().unwrap();
    let cache = KernelCache::new(dir.path()).unwrap();
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let mtl = MetalRuntime::new(&cache).unwrap();
    let dev = mtl.device_name();
    assert_ne!(dev, "");

    let prog = KernelProgram {
        name: "metal_fused_add_silu".to_owned(),
        entry_symbol: None,
        body: KernelBody::FusedElementwise {
            num_inputs: 2,
            steps: vec![
                PointwiseStep {
                    op: PointwiseOp::Add,
                    args: vec![0, 1],
                },
                PointwiseStep {
                    op: PointwiseOp::Silu,
                    args: vec![2],
                },
            ],
            output_steps: vec![1],
            act_enc: QuantEncoding::F32,
        },
        schedule: test_schedule(),
        epilogue: Vec::new(),
        tune_space: None,
        description: "Metal live fused pointwise".to_owned(),
    };
    let pipe = mtl.compile_program(&prog).unwrap();
    let mut lhs: Vec<f32> = (0..64).map(|i| (i as f32) * 0.05 - 1.5).collect();
    let mut rhs: Vec<f32> = (0..64).map(|i| (i as f32) * -0.02 + 0.5).collect();
    let mut out = vec![0.0_f32; 64];
    let num_elems: u32 = 64;
    let mut bufs = [
        (
            lhs.as_mut_ptr().cast::<c_void>(),
            (lhs.len() * 4) as u64,
            false,
        ),
        (
            rhs.as_mut_ptr().cast::<c_void>(),
            (rhs.len() * 4) as u64,
            false,
        ),
        (
            out.as_mut_ptr().cast::<c_void>(),
            (out.len() * 4) as u64,
            true,
        ),
    ];
    // SAFETY: Buffer pointers and sizes match shader bindings.
    unsafe {
        mtl.dispatch_raw(
            &pipe,
            &mut bufs,
            &num_elems.to_le_bytes(),
            [1, 1, 1],
            [64, 1, 1],
        )
        .unwrap();
    }
    for i in 0..64 {
        let s = lhs[i] + rhs[i];
        let expected = s / (1.0 + (-s).exp());
        assert!(
            (out[i] - expected).abs() < 1e-4,
            "Metal mismatch at {i}: got {}, expected {expected}",
            out[i]
        );
    }

    // Also test live Metal Softmax!
    let sm_prog = KernelProgram {
        name: "metal_softmax_f32".to_owned(),
        entry_symbol: None,
        body: KernelBody::Softmax {
            cols: 32,
            act_enc: QuantEncoding::F32,
            backward: false,
        },
        schedule: test_schedule(),
        epilogue: Vec::new(),
        tune_space: None,
        description: "Metal live softmax".to_owned(),
    };
    let sm_pipe = mtl.compile_program(&sm_prog).unwrap();
    let mut sm_in: Vec<f32> = (0..64).map(|i| ((i % 32) as f32) * 0.1 - 1.0).collect();
    let mut sm_out = vec![0.0_f32; 64];
    let params: [u32; 2] = [2, 32];
    let params_bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut sm_bufs = [
        (
            sm_in.as_mut_ptr().cast::<c_void>(),
            (sm_in.len() * 4) as u64,
            false,
        ),
        (
            sm_out.as_mut_ptr().cast::<c_void>(),
            (sm_out.len() * 4) as u64,
            true,
        ),
    ];
    // SAFETY: Buffer bindings match emitted Metal softmax shader.
    unsafe {
        mtl.dispatch_raw(&sm_pipe, &mut sm_bufs, &params_bytes, [2, 1, 1], [32, 1, 1])
            .unwrap();
    }
    for row in 0..2 {
        let row_sum: f32 = sm_out[row * 32..(row + 1) * 32].iter().sum();
        assert!(
            (row_sum - 1.0).abs() < 1e-4,
            "Metal softmax row sum={row_sum}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Live M5 Max Metal bundle, persistent buffer timing, and Metal 4 MPP TiledGemm parity test"
)]
fn test_live_metal_bundle_device_buffers_and_metal4_mpp_gemm() {
    let dir = tempfile::tempdir().unwrap();
    let cache = KernelCache::new(dir.path()).unwrap();
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let mtl = MetalRuntime::new(&cache).unwrap();
    let has_mpp = mtl.supports_metal4_mpp();
    eprintln!("Metal device: {} (metal4_mpp={has_mpp})", mtl.device_name());

    // 1. Multi-kernel Metal bundle with shared `prelude metal`, colliding `helper` names,
    //    `#line` directives, persistent unified-memory MetalBuffers, and GPU event timing.
    let src = r##"
prelude metal shared_ops {
    r#"
namespace shared_ops {
static inline float sq(float v) { return v * v; }
}
"#;
}

kernel mtl_bundle_a(
    act x: f32,
    out y: f32,
    param n: u32,
) {
    uses shared_ops;
    schedule { threads: 64 }
    intrinsic metal {
        helper r#"
static inline float tweak(float v) { return v * 2.0f; }
"#;
        body r#"
    if (tid < p.n) {
        y[tid] = shared_ops::sq(tweak(x[tid]));
    }
"#;
    }
}

kernel mtl_bundle_b(
    act x: f32,
    out y: f32,
    param n: u32,
) {
    uses shared_ops;
    schedule { threads: 64 }
    intrinsic metal {
        helper r#"
static inline float tweak(float v) { return v + 3.0f; }
"#;
        body r#"
    if (tid < p.n) {
        y[tid] = shared_ops::sq(tweak(x[tid]));
    }
"#;
    }
}
"##;
    let module = laminar_core::lang::parse_lam_module_with_file(src, "tests/live_bundle.lam")
        .expect("parse bundle");
    let lib = mtl.compile_bundle(&module.kernels).expect("compile bundle");
    let pipe_a = mtl.library_pipeline(&lib, "mtl_bundle_a").unwrap();
    let pipe_b = mtl.library_pipeline(&lib, "mtl_bundle_b").unwrap();
    assert!(pipe_a.stats().max_total_threads_per_threadgroup >= 64);
    assert_eq!(pipe_a.stats().thread_execution_width, 32);

    let n = 64usize;
    let mut buf_x = mtl.alloc_buffer(n * 4).unwrap();
    let out_first = mtl.alloc_buffer(n * 4).unwrap();
    let out_second = mtl.alloc_buffer(n * 4).unwrap();
    let x_vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 4.0).collect();
    for (i, &v) in x_vals.iter().enumerate() {
        buf_x.as_bytes_mut()[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    let params = (n as u32).to_le_bytes();
    let secs_a = mtl
        .dispatch_device_buffers(
            &pipe_a,
            &[&buf_x, &out_first],
            &params,
            [1, 1, 1],
            [64, 1, 1],
            4,
        )
        .unwrap();
    let secs_b = mtl
        .dispatch_device_buffers(
            &pipe_b,
            &[&buf_x, &out_second],
            &params,
            [1, 1, 1],
            [64, 1, 1],
            4,
        )
        .unwrap();
    assert!(secs_a >= 0.0 && secs_b >= 0.0);

    for (i, &x) in x_vals.iter().enumerate() {
        let ya = f32::from_le_bytes(out_first.as_bytes()[i * 4..(i + 1) * 4].try_into().unwrap());
        let yb = f32::from_le_bytes(
            out_second.as_bytes()[i * 4..(i + 1) * 4]
                .try_into()
                .unwrap(),
        );
        let exp_a = (x * 2.0) * (x * 2.0);
        let exp_b = (x + 3.0) * (x + 3.0);
        assert!(
            (ya - exp_a).abs() < 1e-4,
            "bundle_a[{i}]: got {ya}, exp {exp_a}"
        );
        assert!(
            (yb - exp_b).abs() < 1e-4,
            "bundle_b[{i}]: got {yb}, exp {exp_b}"
        );
    }

    // 2. Live Metal 4 MPP (`mpp::tensor_ops::matmul2d`) or simdgroup_matrix FP16 TiledGemm
    //    numerical parity + GPU hardware timing on Apple Silicon.
    let f32_to_f16_bits = |v: f32| -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff).cast_signed() - 127 + 15;
        let mant = bits & 0x007f_ffff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            let exp_u16 = u16::try_from(exp).unwrap_or(0);
            sign | (exp_u16 << 10) | ((mant >> 13) as u16)
        }
    };
    let f16_bits_to_f32 = |h: u16| -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1f);
        let mant = u32::from(h & 0x03ff);
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let mut m = mant;
                let mut e = 127 - 14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                f32::from_bits(sign | (e << 23) | ((m & 0x03ff) << 13))
            }
        } else if exp == 31 {
            f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
        }
    };
    let (m, n_dim, k_dim) = (128usize, 128usize, 128usize);
    let mut gemm_sched = test_schedule();
    gemm_sched.block_threads = 128;
    gemm_sched.tile_m = 64;
    gemm_sched.tile_n = 64;
    gemm_sched.tile_k = 32;
    let gemm_prog = KernelProgram {
        name: "metal_mpp_gemm_f16".to_owned(),
        entry_symbol: None,
        body: KernelBody::TiledGemm {
            m,
            n: n_dim,
            k: k_dim,
            weight_enc: QuantEncoding::F16,
            act_enc: QuantEncoding::F16,
            out_enc: QuantEncoding::F16,
            trans_a: false,
            trans_b: true,
            accumulate: false,
        },
        schedule: gemm_sched,
        epilogue: Vec::new(),
        tune_space: None,
        description: "Metal 4 MPP / simdgroup FP16 GEMM".to_owned(),
    };
    let gemm_pipe = mtl.compile_program(&gemm_prog).unwrap();
    let mut mat_a = mtl.alloc_buffer(m * k_dim * 2).unwrap();
    let mut mat_b = mtl.alloc_buffer(n_dim * k_dim * 2).unwrap();
    let mat_c = mtl.alloc_buffer(m * n_dim * 2).unwrap();
    let mat_res = mtl.alloc_buffer(m * n_dim * 2).unwrap();
    let mut a_f32 = vec![0.0_f32; m * k_dim];
    let mut b_f32 = vec![0.0_f32; n_dim * k_dim];
    for (idx, slot) in a_f32.iter_mut().enumerate() {
        let v = (((idx * 37) % 29) as f32 - 14.0) * 0.03125;
        let h = f32_to_f16_bits(v);
        *slot = f16_bits_to_f32(h);
        mat_a.as_bytes_mut()[idx * 2..(idx + 1) * 2].copy_from_slice(&h.to_le_bytes());
    }
    for (idx, slot) in b_f32.iter_mut().enumerate() {
        let v = (((idx * 53) % 31) as f32 - 15.0) * 0.03125;
        let h = f32_to_f16_bits(v);
        *slot = f16_bits_to_f32(h);
        mat_b.as_bytes_mut()[idx * 2..(idx + 1) * 2].copy_from_slice(&h.to_le_bytes());
    }
    let gemm_params: Vec<u8> = [m as u32, n_dim as u32, k_dim as u32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let gemm_secs = mtl
        .dispatch_device_buffers(
            &gemm_pipe,
            &[&mat_a, &mat_b, &mat_c, &mat_res],
            &gemm_params,
            [(n_dim / 64) as u32, (m / 64) as u32, 1],
            [128, 1, 1],
            5,
        )
        .unwrap();
    eprintln!(
        "Metal TiledGemm 128x128x128 F16 (metal4_mpp={has_mpp}): {:.3} us/iter, stats={:?}",
        (gemm_secs / 5.0) * 1e6,
        gemm_pipe.stats()
    );
    let mut max_err = 0.0_f32;
    for row in 0..m {
        for col in 0..n_dim {
            let mut acc = 0.0_f32;
            for kk in 0..k_dim {
                acc += a_f32[row * k_dim + kk] * b_f32[col * k_dim + kk];
            }
            let idx = row * n_dim + col;
            let got = f16_bits_to_f32(u16::from_le_bytes(
                mat_c.as_bytes()[idx * 2..(idx + 1) * 2].try_into().unwrap(),
            ));
            max_err = max_err.max((got - acc).abs());
        }
    }
    assert!(
        max_err < 1e-2,
        "Metal TiledGemm FP16 parity error too high: max_err={max_err}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Live M5 Max Metal 4 MPP quantized NVFP4 + FP8 + BF16 non-aligned parity test"
)]
fn test_live_metal4_mpp_quantized_nvfp4_and_fp8_parity() {
    let dir = tempfile::tempdir().unwrap();
    let cache = KernelCache::new(dir.path()).unwrap();
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let mtl = MetalRuntime::new(&cache).unwrap();

    let e2m1_lut: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let e4m3_to_f32 = |bits: u8| -> f32 {
        let sign = u32::from(bits & 0x80) << 24;
        let em = u32::from(bits & 0x7f);
        if em == 127 {
            0.0
        } else if em < 8 {
            f32::from_bits(sign | (em as f32 * 0.001_953_125_f32).to_bits())
        } else {
            f32::from_bits(sign | ((em + 960) << 20))
        }
    };
    let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits(u32::from(b) << 16) };

    // Non-multiple-of-tile dimensions (M=77, N=99, K=128) test edge masking + ScaleOuter epilogue.
    let (m, n_dim, k_dim) = (77usize, 99usize, 128usize);
    let mut sched = test_schedule();
    sched.block_threads = 128;
    sched.tile_m = 64;
    sched.tile_n = 64;
    sched.tile_k = 32;
    sched.mma = MmaInst::MetalSimdgroup8x8;

    // 1. BF16 x NVFP4 + ScaleOuter -> BF16
    let nvfp4_prog = KernelProgram {
        name: "metal4_mpp_bf16_nvfp4".to_owned(),
        entry_symbol: None,
        body: KernelBody::TiledGemm {
            m,
            n: n_dim,
            k: k_dim,
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
            trans_a: false,
            trans_b: true,
            accumulate: false,
        },
        schedule: sched.clone(),
        epilogue: vec![laminar_core::dsl::EpilogueOp::ScaleOuter],
        tune_space: None,
        description: "Metal 4 MPP BF16 x NVFP4 parity".to_owned(),
    };
    let nvfp4_pipe = mtl.compile_program(&nvfp4_prog).unwrap();
    let mut act_buf = mtl.alloc_buffer(m * k_dim * 2).unwrap();
    let mut w_buf = mtl.alloc_buffer(n_dim * (k_dim / 2)).unwrap();
    let out_buf = mtl.alloc_buffer(m * n_dim * 2).unwrap();
    let res_buf = mtl.alloc_buffer(16).unwrap();
    let mut param_buf = mtl.alloc_buffer(12).unwrap();
    let mut scales_buf = mtl.alloc_buffer(n_dim * (k_dim / 16)).unwrap();
    let mut outer_buf = mtl.alloc_buffer(n_dim * 4).unwrap();

    let params_bytes: Vec<u8> = [m as u32, n_dim as u32, k_dim as u32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    param_buf.as_bytes_mut().copy_from_slice(&params_bytes);

    let mut a_ref = vec![0.0_f32; m * k_dim];
    for (idx, slot) in a_ref.iter_mut().enumerate() {
        let v = (((idx * 29) % 23) as f32 - 11.0) * 0.0625;
        let b = f32_to_bf16(v);
        *slot = bf16_to_f32(b);
        act_buf.as_bytes_mut()[idx * 2..(idx + 1) * 2].copy_from_slice(&b.to_le_bytes());
    }
    let mut w_ref = vec![0.0_f32; n_dim * k_dim];
    let mut outer_ref = vec![0.0_f32; n_dim];
    for row in 0..n_dim {
        let s2 = 0.25 + ((row % 7) as f32) * 0.05;
        outer_ref[row] = s2;
        outer_buf.as_bytes_mut()[row * 4..(row + 1) * 4].copy_from_slice(&s2.to_le_bytes());
        for blk in 0..(k_dim / 16) {
            let sc_bits: u8 = 0x38 + ((row + blk * 3) % 8) as u8;
            scales_buf.as_bytes_mut()[row * (k_dim / 16) + blk] = sc_bits;
            let sc = e4m3_to_f32(sc_bits);
            for j in 0..8 {
                let lo = ((row * 5 + blk * 7 + j * 3) % 16) as u8;
                let hi = ((row * 3 + blk * 11 + j * 5 + 1) % 16) as u8;
                w_buf.as_bytes_mut()[row * (k_dim / 2) + blk * 8 + j] = lo | (hi << 4);
                w_ref[row * k_dim + blk * 16 + j * 2] = e2m1_lut[usize::from(lo)] * sc;
                w_ref[row * k_dim + blk * 16 + j * 2 + 1] = e2m1_lut[usize::from(hi)] * sc;
            }
        }
    }

    mtl.dispatch_device_buffers(
        &nvfp4_pipe,
        &[
            &act_buf,
            &w_buf,
            &out_buf,
            &res_buf,
            &param_buf,
            &scales_buf,
            &outer_buf,
        ],
        &[],
        [n_dim.div_ceil(64) as u32, m.div_ceil(64) as u32, 1],
        [128, 1, 1],
        1,
    )
    .unwrap();

    let mut max_err = 0.0_f32;
    for r in 0..m {
        for c in 0..n_dim {
            let mut acc = 0.0_f32;
            for kk in 0..k_dim {
                acc += a_ref[r * k_dim + kk] * w_ref[c * k_dim + kk];
            }
            let expected = acc * outer_ref[c];
            let idx = r * n_dim + c;
            let got = bf16_to_f32(u16::from_le_bytes(
                out_buf.as_bytes()[idx * 2..(idx + 1) * 2]
                    .try_into()
                    .unwrap(),
            ));
            max_err = max_err.max((got - expected).abs());
        }
    }
    eprintln!("Metal 4 MPP BF16 x NVFP4 (77x99x128) max_err={max_err:.5}");
    assert!(
        max_err < 0.25,
        "Metal 4 MPP BF16 x NVFP4 parity failed: max_err={max_err}"
    );

    // 2. BF16 x FP8_E4M3 + ScaleOuter -> F32
    let fp8_prog = KernelProgram {
        name: "metal4_mpp_bf16_fp8".to_owned(),
        entry_symbol: None,
        body: KernelBody::TiledGemm {
            m,
            n: n_dim,
            k: k_dim,
            weight_enc: QuantEncoding::Fp8E4m3,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::F32,
            trans_a: false,
            trans_b: true,
            accumulate: false,
        },
        schedule: sched,
        epilogue: vec![laminar_core::dsl::EpilogueOp::ScaleOuter],
        tune_space: None,
        description: "Metal 4 MPP BF16 x FP8 parity".to_owned(),
    };
    let fp8_pipe = mtl.compile_program(&fp8_prog).unwrap();
    let mut fp8_w = mtl.alloc_buffer(n_dim * k_dim).unwrap();
    let fp8_out = mtl.alloc_buffer(m * n_dim * 4).unwrap();
    let mut fp8_ref = vec![0.0_f32; n_dim * k_dim];
    for r in 0..n_dim {
        for kk in 0..k_dim {
            let sign = if (r + kk) % 2 == 0 { 0x00u8 } else { 0x80u8 };
            let bits = sign | (0x28 + ((r * 7 + kk * 3) % 24) as u8);
            fp8_w.as_bytes_mut()[r * k_dim + kk] = bits;
            fp8_ref[r * k_dim + kk] = e4m3_to_f32(bits);
        }
    }
    mtl.dispatch_device_buffers(
        &fp8_pipe,
        &[
            &act_buf,
            &fp8_w,
            &fp8_out,
            &res_buf,
            &param_buf,
            &scales_buf,
            &outer_buf,
        ],
        &[],
        [n_dim.div_ceil(64) as u32, m.div_ceil(64) as u32, 1],
        [128, 1, 1],
        1,
    )
    .unwrap();
    let mut max_fp8_err = 0.0_f32;
    for r in 0..m {
        for c in 0..n_dim {
            let mut acc = 0.0_f32;
            for kk in 0..k_dim {
                acc += a_ref[r * k_dim + kk] * fp8_ref[c * k_dim + kk];
            }
            let expected = acc * outer_ref[c];
            let idx = r * n_dim + c;
            let got = f32::from_le_bytes(
                fp8_out.as_bytes()[idx * 4..(idx + 1) * 4]
                    .try_into()
                    .unwrap(),
            );
            max_fp8_err = max_fp8_err.max((got - expected).abs());
        }
    }
    eprintln!("Metal 4 MPP BF16 x FP8 (77x99x128) max_err={max_fp8_err:.5}");
    assert!(
        max_fp8_err < 0.05,
        "Metal 4 MPP BF16 x FP8 parity failed: max_err={max_fp8_err}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end live M5 Max audit, autotune parity, and repo-wide zero-intrinsic-metal verification."
)]
fn test_live_metal_audit_and_autotune_declarative_qwen4() {
    let dir = std::env::temp_dir().join("laminar_test_metal_audit_autotune");
    let _ = std::fs::remove_dir_all(&dir);
    let cache = KernelCache::new(&dir).unwrap();
    if !MetalRuntime::is_available(&cache) {
        eprintln!("Skipping Metal audit/autotune test (no Metal device)");
        return;
    }
    let mtl = MetalRuntime::new(&cache).unwrap();
    let target = laminar_core::TargetSpec::from_preset("metal-m5-max").unwrap();

    // 1. Live Metal pipeline audit on pure declarative Qwen 4 kernels
    let qsa = laminar_core::dsl::embedded_program("qwen4_metal_qsa_gqa8_decode_splitkv").unwrap();
    let qsa_rep = laminar_runtime::audit_metal_program(&qsa, Some(&mtl)).unwrap();
    assert!(qsa_rep.passed, "QSA audit failed: {:?}", qsa_rep.violations);
    assert!(qsa_rep.live_compiled);
    assert_eq!(
        qsa_rep.threadgroup_barriers, 0,
        "GQA-8 1-SG-per-Q path must be zero-barrier"
    );
    assert_eq!(
        qsa_rep
            .pipeline_stats
            .as_ref()
            .unwrap()
            .static_threadgroup_memory_length,
        0,
        "GQA-8 L1-broadcast path must allocate 0 B static threadgroup memory"
    );

    let gdn = laminar_core::dsl::embedded_program("qwen4_metal_gdn_recurrent_step_f16").unwrap();
    let gdn_rep = laminar_runtime::audit_metal_program(&gdn, Some(&mtl)).unwrap();
    assert!(gdn_rep.passed, "GDN audit failed: {:?}", gdn_rep.violations);
    assert!(gdn_rep.uses_vec128_loads);

    let gemm = laminar_core::dsl::embedded_program("qwen4_metal_gemm_nvfp4_mpp").unwrap();
    let gemm_rep = laminar_runtime::audit_metal_program(&gemm, Some(&mtl)).unwrap();
    assert!(
        gemm_rep.passed,
        "GEMM MPP audit failed: {:?}",
        gemm_rep.violations
    );
    assert!(gemm_rep.uses_metal4_mpp);

    // 2. Live empirical Metal autotune + baseline-as-oracle parity across even & odd rows_per_warp
    let moe =
        laminar_core::dsl::embedded_program("qwen4_metal_moe_down_combine_nvfp4_decode").unwrap();
    let cfg = laminar_runtime::AutotuneConfig {
        top_k: 4,
        warmup: 2,
        iters: 10,
        timing_rounds: 2,
        verify_parity: true,
        ..laminar_runtime::AutotuneConfig::default()
    };
    let moe_tune = laminar_runtime::autotune_metal_kernel(&mtl, &moe, &target, &cfg).unwrap();
    assert!(moe_tune.empirical);
    assert!(moe_tune.best_override.is_some());
    assert!(
        moe_tune
            .candidates
            .iter()
            .all(|c| c.rejected_reason.is_none() && c.measured_us.is_some()),
        "all declarative MoE combine candidates should pass parity: {:?}",
        moe_tune.candidates
    );

    // 3. Verify `stdlib/qwen4_metal.lam` is 100% pure declarative (zero `Custom` / `intrinsic metal` kernels)
    let qwen4_src = include_str!("../../../stdlib/qwen4_metal.lam");
    let qwen4_progs = laminar_core::lang::parse_lam(qwen4_src).unwrap();
    assert_eq!(qwen4_progs.len(), 19);
    for prog in &qwen4_progs {
        assert!(
            !matches!(prog.body, laminar_core::dsl::KernelBody::Custom(_)),
            "stdlib/qwen4_metal.lam kernel `{}` must be pure declarative, not Custom/intrinsic",
            prog.name
        );
        let rep = laminar_runtime::audit_metal_program(prog, Some(&mtl)).unwrap();
        assert!(
            rep.passed && rep.live_compiled,
            "declarative kernel {} failed live Metal audit: {:?}",
            prog.name,
            rep.violations
        );
    }

    // 4. Verify ZERO `intrinsic metal` blocks remain across the entire stdlib, and live-audit all migrated suites!
    for file_src in [
        include_str!("../../../stdlib/metal_decode.lam"),
        include_str!("../../../stdlib/portable_quant.lam"),
        include_str!("../../../stdlib/qwen4_decode.lam"),
        include_str!("../../../stdlib/int8_kernels.lam"),
    ] {
        for prog in laminar_core::lang::parse_lam(file_src).unwrap() {
            if let laminar_core::dsl::KernelBody::Custom(ref custom) = prog.body {
                assert!(
                    custom
                        .resolve_target(laminar_core::dsl::TargetArch::Metal)
                        .is_none(),
                    "legacy stdlib kernel `{}` still uses handwritten `intrinsic metal`",
                    prog.name
                );
            }
            let rep = laminar_runtime::audit_metal_program(&prog, Some(&mtl)).unwrap();
            assert!(
                rep.passed && rep.live_compiled,
                "migrated stdlib kernel `{}` failed live Metal audit: {:?}",
                prog.name,
                rep.violations
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_lines,
    reason = "Live Metal parity test verifies generic BF16/Q4G64 MoE combine, 2x-unrolled BF16 GEMV, D=256 FA2 prefill, and compiled Qwen 4 plan."
)]
#[test]
fn metal_generic_safetensors_moe_gemv_fa2_d256_and_qwen4_compile_parity() {
    use laminar_core::{
        TargetSpec,
        checkpoint::{bf16_to_f32, f32_to_bf16},
        dsl::{EpilogueOp, KernelBody, KernelProgram, QuantEncoding, TargetArch, TileSchedule},
        graph::{CompileModelOptions, compile_model_preset},
    };

    fn upload_bytes(
        mtl: &laminar_runtime::MetalRuntime,
        bytes: &[u8],
    ) -> laminar_runtime::MetalBuffer {
        let mut buf = mtl.alloc_buffer(bytes.len().max(16)).unwrap();
        buf.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
        buf
    }
    fn upload_u16s(
        mtl: &laminar_runtime::MetalRuntime,
        vals: &[u16],
    ) -> laminar_runtime::MetalBuffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        upload_bytes(mtl, &bytes)
    }
    fn upload_u32s(
        mtl: &laminar_runtime::MetalRuntime,
        vals: &[u32],
    ) -> laminar_runtime::MetalBuffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        upload_bytes(mtl, &bytes)
    }
    fn upload_f32s(
        mtl: &laminar_runtime::MetalRuntime,
        vals: &[f32],
    ) -> laminar_runtime::MetalBuffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        upload_bytes(mtl, &bytes)
    }
    fn read_f32s(buf: &laminar_runtime::MetalBuffer, n: usize) -> Vec<f32> {
        buf.as_bytes()[..n * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }
    fn f32_to_f16_simple(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff).cast_signed() - 127 + 15;
        let mant = (bits >> 13) & 0x03ff;
        if exp <= 0 {
            sign
        } else {
            sign | ((exp.cast_unsigned() as u16) << 10) | (mant as u16)
        }
    }
    fn f16_to_f32_simple(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1f);
        let mant = u32::from(h & 0x03ff);
        if exp == 0 {
            f32::from_bits(sign)
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        }
    }

    let dir = std::env::temp_dir().join("laminar_test_generic_metal_parity");
    let _ = std::fs::remove_dir_all(&dir);
    let cache = KernelCache::new(&dir).unwrap();
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let mtl = MetalRuntime::new(&cache).unwrap();

    // 1. Live GPU parity for generic BF16 MoE Down+Combine (zero-atomic + atomic scatter-add)
    {
        let hidden = 128usize;
        let inter = 128usize;
        let num_experts = 4usize;
        let top_k = 2usize;

        let mut w_bf16 = vec![0u16; num_experts * hidden * inter];
        let mut w_f32 = vec![0.0f32; w_bf16.len()];
        for (i, slot) in w_bf16.iter_mut().enumerate() {
            let v = (((i * 37 + 11) % 29) as f32 - 14.0) * 0.03;
            *slot = f32_to_bf16(v);
            w_f32[i] = bf16_to_f32(*slot);
        }
        let mut x_bf16 = vec![0u16; top_k * inter];
        let mut x_f32 = vec![0.0f32; x_bf16.len()];
        for (i, slot) in x_bf16.iter_mut().enumerate() {
            let v = (((i * 19 + 5) % 23) as f32 - 11.0) * 0.05;
            *slot = f32_to_bf16(v);
            x_f32[i] = bf16_to_f32(*slot);
        }
        let expert_ids = [3u32, 1u32];
        let expert_weights = [0.65f32, 0.35f32];
        let mut ref_out = vec![0.0f32; hidden];
        for (s, (&eid, &rw)) in expert_ids.iter().zip(expert_weights.iter()).enumerate() {
            for r in 0..hidden {
                let mut acc = 0.0f32;
                for c in 0..inter {
                    acc += w_f32[(eid as usize * hidden + r) * inter + c] * x_f32[s * inter + c];
                }
                ref_out[r] += acc * rw;
            }
        }

        let w_buf = upload_u16s(&mtl, &w_bf16);
        let dummy_sc = mtl.alloc_buffer(16).unwrap();
        let dummy_outer = mtl.alloc_buffer(16).unwrap();
        let x_buf = upload_u16s(&mtl, &x_bf16);
        let ids_buf = upload_u32s(&mtl, &expert_ids);
        let rw_buf = upload_f32s(&mtl, &expert_weights);
        let params: Vec<u8> = [hidden as u32, inter as u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        for (scatter, name) in [
            (false, "test_moe_combine_bf16_det"),
            (true, "test_moe_combine_bf16_atomic"),
        ] {
            let prog = KernelProgram {
                name: name.to_owned(),
                entry_symbol: None,
                body: KernelBody::MoeCombine {
                    hidden,
                    top_k,
                    weight_enc: QuantEncoding::Bf16,
                    shared_gate: false,
                },
                schedule: TileSchedule {
                    block_threads: 64,
                    rows_per_warp: 2,
                    ..test_schedule()
                },
                epilogue: if scatter {
                    vec![EpilogueOp::WeightedScatterAdd]
                } else {
                    vec![EpilogueOp::QuantizeOut(QuantEncoding::F32)]
                },
                tune_space: None,
                description: "Generic BF16 MoE combine parity".to_owned(),
            };
            let emitted = prog.emit(TargetArch::Metal).unwrap();
            let pipe = mtl.compile_msl(&emitted.source, name).unwrap();
            let out_buf = mtl.alloc_buffer(hidden * 4).unwrap();
            let grid_y = if scatter { top_k as u32 } else { 1 };
            mtl.dispatch_device_buffers(
                &pipe,
                &[
                    &w_buf,
                    &dummy_sc,
                    &dummy_outer,
                    &x_buf,
                    &ids_buf,
                    &rw_buf,
                    &out_buf,
                ],
                &params,
                [emitted.launch_grid[0], grid_y, 1],
                [64, 1, 1],
                1,
            )
            .unwrap();
            let got = read_f32s(&out_buf, hidden);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "{name} parity failed: max_err={max_err} got[0]={} ref[0]={}",
                got[0],
                ref_out[0]
            );
        }
    }

    // 2. Live GPU parity for generic Q4G64 MoE Down+Combine (zero-atomic)
    {
        let hidden = 64usize;
        let inter = 128usize;
        let num_experts = 2usize;
        let top_k = 2usize;
        let u32_per_row = inter / 8;
        let grp_per_row = inter / 64;
        let mut w_u32 = vec![0u32; num_experts * hidden * u32_per_row];
        let mut sb_u16 = vec![0u16; num_experts * hidden * grp_per_row * 2];
        for (i, w) in w_u32.iter_mut().enumerate() {
            *w = 0x1234_5678u32.wrapping_add((i as u32).wrapping_mul(0x0101_0101));
        }
        for (g, pair) in sb_u16.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            pair[0] = f32_to_f16_simple(0.05 + (g % 5) as f32 * 0.01);
            pair[1] = f32_to_f16_simple(-0.35 + (g % 3) as f32 * 0.05);
        }
        let mut x_bf16 = vec![0u16; top_k * inter];
        let mut x_f32 = vec![0.0f32; top_k * inter];
        for (i, slot) in x_bf16.iter_mut().enumerate() {
            let v = (((i * 13 + 7) % 19) as f32 - 9.0) * 0.07;
            *slot = f32_to_bf16(v);
            x_f32[i] = bf16_to_f32(*slot);
        }
        let expert_ids = [1u32, 0u32];
        let expert_weights = [0.7f32, 0.3f32];
        let mut ref_out = vec![0.0f32; hidden];
        for (s, (&eid, &rw)) in expert_ids.iter().zip(expert_weights.iter()).enumerate() {
            for (r, out_slot) in ref_out.iter_mut().enumerate().take(hidden) {
                let grow = eid as usize * hidden + r;
                let mut acc = 0.0f32;
                for c in 0..inter {
                    let word = w_u32[grow * u32_per_row + (c / 8)];
                    let nib = ((word >> ((c % 8) * 4)) & 0xF) as f32;
                    let grp = grow * grp_per_row + (c / 64);
                    let scale = f16_to_f32_simple(sb_u16[grp * 2]);
                    let bias = f16_to_f32_simple(sb_u16[grp * 2 + 1]);
                    acc += (nib * scale + bias) * x_f32[s * inter + c];
                }
                *out_slot += acc * rw;
            }
        }
        let prog = KernelProgram {
            name: "test_moe_combine_q4g64_det".to_owned(),
            entry_symbol: None,
            body: KernelBody::MoeCombine {
                hidden,
                top_k,
                weight_enc: QuantEncoding::Int4G64,
                shared_gate: false,
            },
            schedule: TileSchedule {
                block_threads: 64,
                rows_per_warp: 2,
                ..test_schedule()
            },
            epilogue: vec![EpilogueOp::QuantizeOut(QuantEncoding::F32)],
            tune_space: None,
            description: "Generic Q4G64 MoE combine parity".to_owned(),
        };
        let emitted = prog.emit(TargetArch::Metal).unwrap();
        let pipe = mtl.compile_msl(&emitted.source, &prog.name).unwrap();
        let w_buf = upload_u32s(&mtl, &w_u32);
        let sc_buf = upload_u16s(&mtl, &sb_u16);
        let dummy_outer = mtl.alloc_buffer(16).unwrap();
        let x_buf = upload_u16s(&mtl, &x_bf16);
        let ids_buf = upload_u32s(&mtl, &expert_ids);
        let rw_buf = upload_f32s(&mtl, &expert_weights);
        let out_buf = mtl.alloc_buffer(hidden * 4).unwrap();
        let params: Vec<u8> = [hidden as u32, inter as u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        mtl.dispatch_device_buffers(
            &pipe,
            &[
                &w_buf,
                &sc_buf,
                &dummy_outer,
                &x_buf,
                &ids_buf,
                &rw_buf,
                &out_buf,
            ],
            &params,
            emitted.launch_grid,
            [64, 1, 1],
            1,
        )
        .unwrap();
        let got = read_f32s(&out_buf, hidden);
        let max_err = got
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "Q4G64 MoE combine parity failed: max_err={max_err}"
        );
    }

    // 3. Live GPU parity for 2x-unrolled BF16 QuantGemv (K=1024 exercises 64-vec loop + tail)
    {
        let m = 64usize;
        let k = 1024usize;
        let mut w_bf16 = vec![0u16; m * k];
        let mut x_bf16 = vec![0u16; k];
        for (i, w) in w_bf16.iter_mut().enumerate() {
            *w = f32_to_bf16((((i * 29 + 3) % 31) as f32 - 15.0) * 0.02);
        }
        for (i, x) in x_bf16.iter_mut().enumerate() {
            *x = f32_to_bf16((((i * 17 + 1) % 23) as f32 - 11.0) * 0.03);
        }
        let mut ref_out = vec![0.0f32; m];
        for r in 0..m {
            let mut acc = 0.0f32;
            for c in 0..k {
                acc += bf16_to_f32(w_bf16[r * k + c]) * bf16_to_f32(x_bf16[c]);
            }
            ref_out[r] = acc;
        }
        let prog = KernelProgram {
            name: "test_bf16_gemv_unroll2".to_owned(),
            entry_symbol: None,
            body: KernelBody::QuantGemv {
                m,
                k,
                weight_enc: QuantEncoding::Bf16,
                act_enc: QuantEncoding::Bf16,
                out_enc: QuantEncoding::F32,
                grouped_experts: None,
            },
            schedule: TileSchedule {
                block_threads: 64,
                rows_per_warp: 2,
                ..test_schedule()
            },
            epilogue: Vec::new(),
            tune_space: None,
            description: "2x-unrolled BF16 GEMV parity".to_owned(),
        };
        let emitted = prog.emit(TargetArch::Metal).unwrap();
        let pipe = mtl.compile_msl(&emitted.source, &prog.name).unwrap();
        let w_buf = upload_u16s(&mtl, &w_bf16);
        let sc_buf = mtl.alloc_buffer(16).unwrap();
        let outer_buf = mtl.alloc_buffer(16).unwrap();
        let x_buf = upload_u16s(&mtl, &x_bf16);
        let out_buf = mtl.alloc_buffer(m * 4).unwrap();
        let res_buf = mtl.alloc_buffer(16).unwrap();
        let bias_buf = mtl.alloc_buffer(16).unwrap();
        let params: Vec<u8> = [m as u32, k as u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        mtl.dispatch_device_buffers(
            &pipe,
            &[
                &w_buf, &sc_buf, &outer_buf, &x_buf, &out_buf, &res_buf, &bias_buf,
            ],
            &params,
            emitted.launch_grid,
            [64, 1, 1],
            1,
        )
        .unwrap();
        let got = read_f32s(&out_buf, m);
        let max_err = got
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "BF16 2x-unrolled GEMV parity failed: max_err={max_err}"
        );
    }

    // 4. Live GPU parity for register-resident head_dim=256 FlashAttention-2 prefill (128t & 256t)
    {
        let seq_q = 48usize;
        let seq_kv = 48usize;
        let num_q = 4usize;
        let num_kv = 2usize;
        let d = 256usize;
        let inv_sqrt_d = (d as f32).sqrt().recip();

        let mut q_bf16 = vec![0u16; seq_q * num_q * d];
        let mut k_bf16 = vec![0u16; seq_kv * num_kv * d];
        let mut v_bf16 = vec![0u16; seq_kv * num_kv * d];
        for (i, q) in q_bf16.iter_mut().enumerate() {
            *q = f32_to_bf16((((i * 23 + 7) % 29) as f32 - 14.0) * 0.04);
        }
        for (i, k) in k_bf16.iter_mut().enumerate() {
            *k = f32_to_bf16((((i * 19 + 5) % 23) as f32 - 11.0) * 0.04);
        }
        for (i, v) in v_bf16.iter_mut().enumerate() {
            *v = f32_to_bf16((((i * 31 + 3) % 19) as f32 - 9.0) * 0.05);
        }

        let mut ref_out = vec![0.0f32; seq_q * num_q * d];
        for qh in 0..num_q {
            let kvh = qh / (num_q / num_kv);
            for qp in 0..seq_q {
                let mut scores = vec![f32::NEG_INFINITY; seq_kv];
                let mut max_s = f32::NEG_INFINITY;
                for kp in 0..=qp {
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += bf16_to_f32(q_bf16[(qp * num_q + qh) * d + j])
                            * bf16_to_f32(k_bf16[(kp * num_kv + kvh) * d + j]);
                    }
                    let s = dot * inv_sqrt_d;
                    scores[kp] = s;
                    max_s = max_s.max(s);
                }
                let mut denom = 0.0f32;
                for score in scores.iter_mut().take(qp + 1) {
                    *score = (*score - max_s).exp();
                    denom += *score;
                }
                for j in 0..d {
                    let mut acc = 0.0f32;
                    for kp in 0..=qp {
                        acc +=
                            (scores[kp] / denom) * bf16_to_f32(v_bf16[(kp * num_kv + kvh) * d + j]);
                    }
                    ref_out[(qp * num_q + qh) * d + j] = acc;
                }
            }
        }

        let q_buf = upload_u16s(&mtl, &q_bf16);
        let k_buf = upload_u16s(&mtl, &k_bf16);
        let v_buf = upload_u16s(&mtl, &v_bf16);
        let mut p_bytes = Vec::with_capacity(16);
        p_bytes.extend_from_slice(&(seq_q as u32).to_le_bytes());
        p_bytes.extend_from_slice(&(seq_kv as u32).to_le_bytes());
        p_bytes.extend_from_slice(&0u32.to_le_bytes());
        p_bytes.extend_from_slice(&inv_sqrt_d.to_le_bytes());

        for (threads, br) in [(128u32, 8u32), (256u32, 16u32)] {
            let name = format!("test_fa2_d256_t{threads}");
            let prog = KernelProgram {
                name: name.clone(),
                entry_symbol: None,
                body: KernelBody::AttentionPrefill {
                    head_dim: d,
                    num_q_heads: num_q,
                    num_kv_heads: num_kv,
                    sliding_window: None,
                    logit_softcap: None,
                    causal: true,
                    save_lse: false,
                    varlen: false,
                    out_enc: Some(QuantEncoding::F32),
                },
                schedule: TileSchedule {
                    block_threads: threads,
                    ..test_schedule()
                },
                epilogue: Vec::new(),
                tune_space: None,
                description: "Register-resident D=256 FA2 prefill parity".to_owned(),
            };
            let emitted = prog.emit(TargetArch::Metal).unwrap();
            assert!(
                emitted
                    .source
                    .contains("Register-resident FlashAttention-2"),
                "{name} did not take register-resident D=256 path"
            );
            let pipe = mtl.compile_msl(&emitted.source, &name).unwrap();
            let out_buf = mtl.alloc_buffer(ref_out.len() * 4).unwrap();
            mtl.dispatch_device_buffers(
                &pipe,
                &[&q_buf, &k_buf, &v_buf, &out_buf],
                &p_bytes,
                [num_q as u32, (seq_q as u32).div_ceil(br), 1],
                [threads, 1, 1],
                1,
            )
            .unwrap();
            let got = read_f32s(&out_buf, ref_out.len());
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 2e-3,
                "{name} D=256 causal FA2 parity failed: max_err={max_err}"
            );
        }
    }

    // 5. Compiled Qwen 4 35B-A3B model plan covers 537/538 steps (HC + PLE wired) and EVERY emitted kernel compiles live on Metal!
    let target = TargetSpec::from_preset("metal-m5-max").unwrap();
    let plan = compile_model_preset(
        "qwen4-35b-a3b",
        &target,
        CompileModelOptions {
            batch: 1,
            seq_len: 1,
            context_len: 8192,
            ..CompileModelOptions::default()
        },
    )
    .unwrap();
    let uncovered: Vec<&str> = plan
        .steps
        .iter()
        .filter(|s| !s.is_compiled_kernel)
        .map(|s| s.op_kind.as_str())
        .collect();
    assert_eq!(
        uncovered,
        vec!["Sample"],
        "expected only Sample to remain host-side in compiled Qwen 4 plan, got uncovered={uncovered:?}"
    );
    for (rel_path, src) in &plan.emitted_sources {
        let entry = std::path::Path::new(rel_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap();
        let pipe = mtl.compile_msl(src, entry).unwrap_or_else(|e| {
            panic!("compiled Qwen 4 Metal kernel `{entry}` ({rel_path}) failed to compile: {e}")
        });
        assert!(pipe.stats().max_total_threads_per_threadgroup >= 64);
    }
}

#[test]
#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end live Metal tactic racing, cache hit, parity, and RecipeSet persistence test for TileProgram and Contract."
)]
fn test_live_metal_contract_tactic_racing_tile_and_contract() {
    use laminar_core::{
        RecipeOpKind, RecipeSet, TargetSpec,
        dsl::{KernelContract, TargetArch},
        lang::parse_lam,
    };
    use laminar_runtime::{AutotuneConfig, KernelCache, MetalRuntime, autotune_metal_contract};

    let tmp_dir = std::env::temp_dir().join(format!(
        "laminar_stage3_metal_tactics_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let cache = KernelCache::new(&tmp_dir).unwrap();
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let mtl = MetalRuntime::new(&cache).unwrap();
    let target = TargetSpec::from_preset("metal-m5-max").unwrap();

    let tile_src = include_str!("../../../stdlib/tile_descriptors.lam");
    let tile_rms = parse_lam(tile_src)
        .unwrap()
        .into_iter()
        .find(|p| p.name == "tile_qwen4_rms_norm_1p")
        .unwrap();

    let contract_src = include_str!("../../../stdlib/contract_descriptors.lam");
    let nvfp4_gemv = parse_lam(contract_src)
        .unwrap()
        .into_iter()
        .find(|p| p.name == "contract_qwen4_nvfp4_gemv_k2048")
        .unwrap();

    let cfg = AutotuneConfig {
        top_k: 6,
        warmup: 20,
        iters: 60,
        timing_rounds: 3,
        l2_flush_bytes: 0,
        verify_parity: true,
        ..AutotuneConfig::default()
    };

    // 1. Race TileProgram (`tile_qwen4_rms_norm_1p`) through KernelContract + Metal tactic racing.
    let tile_kc = KernelContract::from_program(&tile_rms.name, tile_rms.clone())
        .require_zero_spills()
        .require_pdl_safe(true)
        .with_auto_tactics(&target);
    let tile_rep = autotune_metal_contract(Some(&mtl), &cache, &tile_kc, &target, &cfg).unwrap();
    assert!(!tile_rep.cache_hit);
    assert!(tile_rep.empirical);
    assert!(tile_rep.best_tactic_id.is_some());
    assert!(
        tile_rep
            .candidates
            .iter()
            .filter(|c| c.rejected_reason.is_none() && c.measured_us.is_some())
            .count()
            >= 4,
        "expected >=4 empirically timed TileProgram tactics, got:\n{}",
        tile_rep.format_summary()
    );

    // Second invocation must hit the persistent tactic timing cache.
    let tile_cached = autotune_metal_contract(Some(&mtl), &cache, &tile_kc, &target, &cfg).unwrap();
    assert!(tile_cached.cache_hit);
    assert_eq!(tile_cached.best_tactic_id, tile_rep.best_tactic_id);

    // 2. Race Contract (`contract_qwen4_nvfp4_gemv_k2048`) through KernelContract + Metal tactic racing.
    let gemv_kc = KernelContract::from_program(&nvfp4_gemv.name, nvfp4_gemv.clone())
        .require_zero_spills()
        .require_pdl_safe(true)
        .with_auto_tactics(&target);
    let gemv_rep = autotune_metal_contract(Some(&mtl), &cache, &gemv_kc, &target, &cfg).unwrap();
    assert!(!gemv_rep.cache_hit);
    assert!(gemv_rep.empirical);
    assert!(gemv_rep.best_tactic_id.is_some());
    assert!(
        gemv_rep
            .candidates
            .iter()
            .filter(|c| c.rejected_reason.is_none() && c.measured_us.is_some())
            .count()
            >= 4,
        "expected >=4 empirically timed Contract tactics, got:\n{}",
        gemv_rep.format_summary()
    );

    // 3. Persist both winning schedules into a RecipeSet JSON file and verify round-trip application.
    let mut recipes = RecipeSet::default();
    recipes.upsert_entry(
        tile_rep
            .to_recipe_entry(RecipeOpKind::TileProgram, 1000)
            .unwrap(),
    );
    recipes.upsert_entry(
        gemv_rep
            .to_recipe_entry(RecipeOpKind::Contract, 1000)
            .unwrap(),
    );
    let recipe_path = tmp_dir.join("stage3_recipes.json");
    recipes.save_to_file(&recipe_path).unwrap();
    let reloaded = RecipeSet::from_file(&recipe_path).unwrap();
    assert_eq!(reloaded.recipes.len(), 2);

    let mut applied_gemv = nvfp4_gemv.adapted_for(TargetArch::Metal);
    let best_match = reloaded
        .recipes
        .iter()
        .filter_map(|r| r.match_score(&target, &applied_gemv).map(|s| (s, r)))
        .max_by_key(|(s, _)| *s)
        .map(|(_, r)| r)
        .expect("recipe must match Contract kernel");
    best_match.schedule.apply(&mut applied_gemv);
    assert_eq!(
        Some(applied_gemv.schedule.block_threads),
        gemv_rep
            .best_override
            .as_ref()
            .and_then(|o| o.block_threads)
    );

    eprintln!("\n{}", tile_rep.format_summary());
    eprintln!("{}", gemv_rep.format_summary());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
#[cfg(target_os = "linux")]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end live CUDA tactic racing, PTX+SASS audit, cache hit, parity, and RecipeSet persistence test for TileProgram and Contract."
)]
fn test_live_cuda_contract_tactic_racing_tile_and_contract() {
    use laminar_core::{RecipeOpKind, RecipeSet, TargetSpec, dsl::KernelContract, lang::parse_lam};
    use laminar_runtime::{AutotuneConfig, CudaRuntime, KernelCache, autotune_contract};

    let tmp_dir = std::env::temp_dir().join(format!(
        "laminar_stage3_cuda_tactics_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let cache = KernelCache::new(&tmp_dir).unwrap();
    let Ok(mut rt) = CudaRuntime::new(0, cache.clone()) else {
        return;
    };
    let target = TargetSpec::detect_local();
    if !target.arch.is_cuda() {
        return;
    }

    let tile_src = include_str!("../../../stdlib/tile_descriptors.lam");
    let tile_rms = parse_lam(tile_src)
        .unwrap()
        .into_iter()
        .find(|p| p.name == "tile_qwen4_rms_norm_1p")
        .unwrap();

    let contract_src = include_str!("../../../stdlib/contract_descriptors.lam");
    let nvfp4_gemv = parse_lam(contract_src)
        .unwrap()
        .into_iter()
        .find(|p| p.name == "contract_qwen4_nvfp4_gemv_k2048")
        .unwrap();

    let cfg = AutotuneConfig {
        top_k: 8,
        warmup: 10,
        iters: 50,
        timing_rounds: 5,
        verify_parity: true,
        reject_spills: true,
        ..AutotuneConfig::default()
    };

    // 1. Race TileProgram (`tile_qwen4_rms_norm_1p`) through KernelContract + CUDA JIT + PTX/SASS audit.
    let tile_kc = KernelContract::from_program(&tile_rms.name, tile_rms.clone())
        .require_zero_spills()
        .require_pdl_safe(true)
        .with_auto_tactics(&target);
    let tile_rep = autotune_contract(Some(&mut rt), &cache, &tile_kc, &target, &cfg).unwrap();
    assert!(!tile_rep.cache_hit);
    assert!(tile_rep.empirical);
    assert!(tile_rep.best_tactic_id.is_some());
    for c in tile_rep
        .candidates
        .iter()
        .filter(|c| c.rejected_reason.is_none())
    {
        assert_eq!(c.ptxas.stack_frame_bytes, 0);
        assert_eq!(c.ptxas.spill_stores_bytes, 0);
        assert_eq!(c.ptxas.spill_loads_bytes, 0);
        assert!(c.audit.as_ref().is_some_and(|a| a.passed));
    }

    // 2. Race Contract (`contract_qwen4_nvfp4_gemv_k2048`) through KernelContract + CUDA JIT + PTX/SASS audit.
    let gemv_kc = KernelContract::from_program(&nvfp4_gemv.name, nvfp4_gemv.clone())
        .require_zero_spills()
        .require_pdl_safe(true)
        .with_auto_tactics(&target);
    let gemv_rep = autotune_contract(Some(&mut rt), &cache, &gemv_kc, &target, &cfg).unwrap();
    assert!(!gemv_rep.cache_hit);
    assert!(gemv_rep.empirical);
    assert!(gemv_rep.best_tactic_id.is_some());
    for c in gemv_rep
        .candidates
        .iter()
        .filter(|c| c.rejected_reason.is_none())
    {
        assert_eq!(c.ptxas.stack_frame_bytes, 0);
        assert_eq!(c.ptxas.spill_stores_bytes, 0);
        assert_eq!(c.ptxas.spill_loads_bytes, 0);
        assert!(c.audit.as_ref().is_some_and(|a| a.passed));
    }

    // Cache hit verification + RecipeSet round-trip.
    let gemv_cached = autotune_contract(Some(&mut rt), &cache, &gemv_kc, &target, &cfg).unwrap();
    assert!(gemv_cached.cache_hit);
    let mut recipes = RecipeSet::default();
    recipes.upsert_entry(
        tile_rep
            .to_recipe_entry(RecipeOpKind::TileProgram, 1000)
            .unwrap(),
    );
    recipes.upsert_entry(
        gemv_rep
            .to_recipe_entry(RecipeOpKind::Contract, 1000)
            .unwrap(),
    );
    let recipe_path = tmp_dir.join("stage3_cuda_recipes.json");
    recipes.save_to_file(&recipe_path).unwrap();
    let reloaded = RecipeSet::from_file(&recipe_path).unwrap();
    assert_eq!(reloaded.recipes.len(), 2);

    let mut applied_gemv = nvfp4_gemv.adapted_for(target.arch);
    reloaded.recipes[1].schedule.apply(&mut applied_gemv);
    assert_eq!(
        Some(applied_gemv.schedule.block_threads),
        gemv_rep
            .best_override
            .as_ref()
            .and_then(|o| o.block_threads)
    );

    eprintln!("\n{}", tile_rep.format_summary());
    eprintln!("{}", gemv_rep.format_summary());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
#[cfg(target_os = "linux")]
fn test_cuda_stdlib_modules_elementwise_norm_compile_zero_spills() {
    use laminar_core::dsl::{TargetArch, emit_cuda_stdlib_module};
    use std::process::Command;

    if Command::new("nvcc").arg("--version").output().is_err() {
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("laminar_s4_cuda_mods_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    for module in ["elementwise", "norm"] {
        for (arch, arch_flag, sm89_def) in [
            (TargetArch::CudaSm120a, "-arch=sm_120a", "-DSIPHON_SM89=0"),
            (TargetArch::CudaSm89, "-arch=sm_89", "-DSIPHON_SM89=1"),
        ] {
            let cu = emit_cuda_stdlib_module(module, arch).unwrap();
            let cu_path = tmp_dir.join(format!("{module}_{arch}.cu"));
            let cubin_path = tmp_dir.join(format!("{module}_{arch}.cubin"));
            std::fs::write(&cu_path, &cu).unwrap();
            let out = Command::new("nvcc")
                .args([
                    "--cubin",
                    "-O3",
                    arch_flag,
                    sm89_def,
                    "-Xptxas=-v",
                    cu_path.to_str().unwrap(),
                    "-o",
                    cubin_path.to_str().unwrap(),
                ])
                .output()
                .expect("run nvcc");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "nvcc failed for cuda_modules/{module} ({arch}):\n{stderr}"
            );
            for line in stderr.lines() {
                if line.contains("bytes stack frame") {
                    assert!(
                        line.contains(
                            "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
                        ),
                        "unexpected spill in cuda_modules/{module} ({arch}): {line}"
                    );
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end live Metal tactic racing, parity, cache hit, and RecipeSet::load_from_file/apply_to_programs round-trip for TiledGemmDesc and Scan."
)]
fn test_live_metal_contract_tactic_racing_tiled_gemm_and_scan() {
    use laminar_core::{
        RecipeOpKind, RecipeSet, TargetSpec,
        dsl::{KernelContract, TargetArch},
        lang::parse_lam,
    };
    use laminar_runtime::{AutotuneConfig, KernelCache, MetalRuntime, autotune_metal_contract};

    let tmp_dir = std::env::temp_dir().join(format!(
        "laminar_stage4_metal_tactics_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let cache = KernelCache::new(&tmp_dir).unwrap();
    let Ok(mtl) = MetalRuntime::new(&cache) else {
        return;
    };
    let target = TargetSpec::detect_local();

    let gemm_src = include_str!("../../../stdlib/tiled_gemm_descriptors.lam");
    let gemm_prog = parse_lam(gemm_src)
        .unwrap()
        .into_iter()
        .find(|p| p.name == "tiled_gemm_bf16_bias_silu")
        .unwrap();

    let scan_src = include_str!("../../../stdlib/scan_descriptors.lam");
    let scan_prog = parse_lam(scan_src)
        .unwrap()
        .into_iter()
        .find(|p| p.name == "scan_gdn_conv1d_silu")
        .unwrap();

    let cfg = AutotuneConfig {
        top_k: 6,
        warmup: 15,
        iters: 45,
        timing_rounds: 3,
        l2_flush_bytes: 0,
        verify_parity: true,
        ..AutotuneConfig::default()
    };

    // 1. Race TiledGemmDesc (`tiled_gemm_bf16_bias_silu`) on Apple Silicon Metal.
    let gemm_kc = KernelContract::from_program(&gemm_prog.name, gemm_prog.clone())
        .require_zero_spills()
        .with_auto_tactics(&target);
    let gemm_rep = autotune_metal_contract(Some(&mtl), &cache, &gemm_kc, &target, &cfg).unwrap();
    assert!(!gemm_rep.cache_hit);
    assert!(gemm_rep.empirical);
    assert!(gemm_rep.best_tactic_id.is_some());
    assert!(
        gemm_rep
            .candidates
            .iter()
            .filter(|c| c.rejected_reason.is_none() && c.measured_us.is_some())
            .count()
            >= 3,
        "expected >=3 empirically timed TiledGemmDesc tactics on Metal, got:\n{}",
        gemm_rep.format_summary()
    );

    // Cache hit verification.
    let gemm_cached = autotune_metal_contract(Some(&mtl), &cache, &gemm_kc, &target, &cfg).unwrap();
    assert!(gemm_cached.cache_hit);
    assert_eq!(gemm_cached.best_tactic_id, gemm_rep.best_tactic_id);

    // 2. Race Scan (`scan_gdn_conv1d_silu`) on Apple Silicon Metal.
    let scan_kc = KernelContract::from_program(&scan_prog.name, scan_prog.clone())
        .require_zero_spills()
        .with_auto_tactics(&target);
    let scan_rep = autotune_metal_contract(Some(&mtl), &cache, &scan_kc, &target, &cfg).unwrap();
    assert!(!scan_rep.cache_hit);
    assert!(scan_rep.empirical);
    assert!(scan_rep.best_tactic_id.is_some());
    assert!(
        scan_rep
            .candidates
            .iter()
            .filter(|c| c.rejected_reason.is_none() && c.measured_us.is_some())
            .count()
            >= 3,
        "expected >=3 empirically timed Scan tactics on Metal, got:\n{}",
        scan_rep.format_summary()
    );

    // 3. Persist winning tactics into RecipeSet JSON and apply via new public APIs.
    let mut recipes = RecipeSet::default();
    recipes.upsert_entry(
        gemm_rep
            .to_recipe_entry(RecipeOpKind::TiledGemm, 1000)
            .unwrap(),
    );
    recipes.upsert_entry(scan_rep.to_recipe_entry(RecipeOpKind::Scan, 1000).unwrap());
    let recipe_path = tmp_dir.join("stage4_metal_recipes.json");
    recipes.save_to_file(&recipe_path).unwrap();
    let reloaded = RecipeSet::load_from_file(&recipe_path).unwrap();
    assert_eq!(reloaded.recipes.len(), 2);

    let mut batch = vec![
        gemm_prog.adapted_for(TargetArch::Metal),
        scan_prog.adapted_for(TargetArch::Metal),
    ];
    let applied = reloaded.apply_to_programs(&mut batch, TargetArch::Metal);
    assert_eq!(applied, 2);

    let mut single_scan = scan_prog.adapted_for(TargetArch::Metal);
    assert!(reloaded.apply_to_program_for_arch(&mut single_scan, TargetArch::Metal));
    assert_eq!(
        Some(single_scan.schedule.block_threads),
        scan_rep
            .best_override
            .as_ref()
            .and_then(|o| o.block_threads)
    );

    eprintln!("\n{}", gemm_rep.format_summary());
    eprintln!("{}", scan_rep.format_summary());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
#[cfg(target_os = "linux")]
fn test_live_cuda_contract_tactic_racing_tiled_gemm_and_scan() {
    use laminar_core::{RecipeOpKind, RecipeSet, TargetSpec, dsl::KernelContract, lang::parse_lam};
    use laminar_runtime::{AutotuneConfig, CudaRuntime, KernelCache, autotune_contract};

    let tmp_dir = std::env::temp_dir().join(format!(
        "laminar_stage4_cuda_tactics_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let cache = KernelCache::new(&tmp_dir).unwrap();
    let Ok(mut rt) = CudaRuntime::new(0, cache.clone()) else {
        return;
    };
    let target = TargetSpec::detect_local();
    if !target.arch.is_cuda() {
        return;
    }

    let gemm_src = include_str!("../../../stdlib/tiled_gemm_descriptors.lam");
    let gemm_prog = parse_lam(gemm_src)
        .unwrap()
        .into_iter()
        .find(|p| p.name == "tiled_gemm_int8_scaled_64x128")
        .unwrap();

    let scan_src = include_str!("../../../stdlib/scan_descriptors.lam");
    let scan_prog = parse_lam(scan_src)
        .unwrap()
        .into_iter()
        .find(|p| p.name == "scan_gdn_conv1d_silu")
        .unwrap();

    let cfg = AutotuneConfig {
        top_k: 6,
        warmup: 10,
        iters: 40,
        timing_rounds: 3,
        verify_parity: true,
        reject_spills: true,
        ..AutotuneConfig::default()
    };

    // 1. Race TiledGemmDesc (`tiled_gemm_int8_scaled_64x128`) on live CUDA GPU.
    let gemm_kc = KernelContract::from_program(&gemm_prog.name, gemm_prog.clone())
        .require_zero_spills()
        .with_auto_tactics(&target);
    let gemm_rep = autotune_contract(Some(&mut rt), &cache, &gemm_kc, &target, &cfg).unwrap();
    assert!(!gemm_rep.cache_hit);
    assert!(gemm_rep.empirical);
    assert!(gemm_rep.best_tactic_id.is_some());
    for c in gemm_rep
        .candidates
        .iter()
        .filter(|c| c.rejected_reason.is_none())
    {
        assert_eq!(c.ptxas.stack_frame_bytes, 0);
        assert_eq!(c.ptxas.spill_stores_bytes, 0);
        assert_eq!(c.ptxas.spill_loads_bytes, 0);
        assert!(c.audit.as_ref().is_some_and(|a| a.passed));
    }

    // 2. Race Scan (`scan_gdn_conv1d_silu`) on live CUDA GPU.
    let scan_kc = KernelContract::from_program(&scan_prog.name, scan_prog.clone())
        .require_zero_spills()
        .require_pdl_safe(true)
        .with_auto_tactics(&target);
    let scan_rep = autotune_contract(Some(&mut rt), &cache, &scan_kc, &target, &cfg).unwrap();
    assert!(!scan_rep.cache_hit);
    assert!(scan_rep.empirical);
    assert!(scan_rep.best_tactic_id.is_some());
    for c in scan_rep
        .candidates
        .iter()
        .filter(|c| c.rejected_reason.is_none())
    {
        assert_eq!(c.ptxas.stack_frame_bytes, 0);
        assert_eq!(c.ptxas.spill_stores_bytes, 0);
        assert_eq!(c.ptxas.spill_loads_bytes, 0);
        assert!(c.audit.as_ref().is_some_and(|a| a.passed));
    }

    // 3. Cache hit + RecipeSet::load_from_file & apply_to_programs round-trip.
    let scan_cached = autotune_contract(Some(&mut rt), &cache, &scan_kc, &target, &cfg).unwrap();
    assert!(scan_cached.cache_hit);

    let mut recipes = RecipeSet::default();
    recipes.upsert_entry(
        gemm_rep
            .to_recipe_entry(RecipeOpKind::TiledGemm, 1000)
            .unwrap(),
    );
    recipes.upsert_entry(scan_rep.to_recipe_entry(RecipeOpKind::Scan, 1000).unwrap());
    let recipe_path = tmp_dir.join("stage4_cuda_recipes.json");
    recipes.save_to_file(&recipe_path).unwrap();
    let reloaded = RecipeSet::load_from_file(&recipe_path).unwrap();
    assert_eq!(reloaded.recipes.len(), 2);

    let mut batch = vec![
        gemm_prog.adapted_for(target.arch),
        scan_prog.adapted_for(target.arch),
    ];
    assert_eq!(reloaded.apply_to_programs(&mut batch, target.arch), 2);
    let mut single = gemm_prog.adapted_for(target.arch);
    assert!(reloaded.apply_to_program_for_arch(&mut single, target.arch));

    eprintln!("\n{}", gemm_rep.format_summary());
    eprintln!("{}", scan_rep.format_summary());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_live_metal_muse_glimmer_suite_compiles_all_48_kernels() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        eprintln!("skipping live Metal Muse Glimmer suite compile test (no Metal GPU)");
        return;
    }
    let mtl = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    let progs = laminar_core::dsl::muse_glimmer_suite_programs();
    assert_eq!(progs.len(), 48);
    let lib = mtl
        .compile_bundle(&progs)
        .expect("compile full 48-kernel Muse Glimmer Metal bundle");
    for &name in laminar_core::dsl::MUSE_GLIMMER_KERNEL_NAMES {
        mtl.library_pipeline(&lib, name)
            .unwrap_or_else(|e| panic!("Metal pipeline `{name}` failed to build: {e}"));
    }
}

#[test]
fn test_live_metal_mistral5_suite_compiles_all_50_kernels() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        eprintln!("skipping live Metal Mistral 5 suite compile test (no Metal GPU)");
        return;
    }
    let mtl = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    let progs = laminar_core::dsl::mistral5_suite_programs();
    assert_eq!(progs.len(), 50);
    let lib = mtl
        .compile_bundle(&progs)
        .expect("compile full 50-kernel Mistral 5 Metal bundle");
    for &name in laminar_core::dsl::MISTRAL5_KERNEL_NAMES {
        mtl.library_pipeline(&lib, name)
            .unwrap_or_else(|e| panic!("Metal pipeline `{name}` failed to build: {e}"));
    }
}

#[test]
fn test_live_metal_canonical_decoder_suite_compiles() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        eprintln!("skipping live Metal canonical decoder suite compile test (no Metal GPU)");
        return;
    }
    let mtl = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    let spec = laminar_core::dsl::CanonicalBundleSpec::full();
    let progs = laminar_core::dsl::select_canonical_decoder_programs(&spec);
    assert_eq!(
        progs.len(),
        laminar_core::dsl::CANONICAL_CORE_KERNEL_NAMES.len()
    );
    let lib = mtl
        .compile_bundle(&progs)
        .expect("compile full canonical decoder Metal bundle");
    for &name in laminar_core::dsl::CANONICAL_CORE_KERNEL_NAMES {
        mtl.library_pipeline(&lib, name)
            .unwrap_or_else(|e| panic!("Metal canonical pipeline `{name}` failed to build: {e}"));
    }
}
