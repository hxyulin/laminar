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
