//! Live Intel NUC Iris Xe YOLO11 & YOLO26 E2E Benchmark and Parity Verification Runner.
//!
//! Runs real stock `yolo11.onnx` (`[1,3,640,640] -> [1,48,8400]`) and `yolo26e2e_pose.onnx`
//! (`[1,3,640,640] -> [1,300,14]`) weights inside a single pre-recorded `LevelZeroGraph` backed
//! by a static USM activation arena, plus hardware Gen12.2 `dp4a` INT8 vs FP16 layer benchmarks.
//!
//! Run on an Intel NUC Iris Xe host under exclusive lock:
//! ```sh
//!     cargo run --release -p laminar-runtime --example bench_yolo_nuc -- \
//!       --model /tmp/yolo_bench/yolo11.onnx --model /tmp/yolo_bench/yolo26e2e_pose.onnx
//! ```

use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context as _, Result, ensure};
use laminar_core::{
    dsl::{
        L0Activation, L0ResidualMode, L0VisionSpec, VisionDType, emit_level_zero_cnn,
        f16_bits_to_f32, f32_to_f16_bits, fsv16_to_nchw, level_zero_cnn_dispatch_dims,
        nchw_to_fsv16, pack_nchw_i8_to_dp4a_isv64, pack_weights_oihw_to_dp4a_osv16_isv64,
        pack_weights_oihw_to_osv16_isv16, reference_conv2d_dp4a_i8_f64,
    },
    target::TargetSpec,
};
use laminar_runtime::{LevelZeroArg, LevelZeroRuntime, compile_yolo_onnx_l0};

fn percentile(sorted: &[f64], p: f64) -> f64 {
    #[expect(clippy::cast_sign_loss, reason = "p is clamped to [0.0, 1.0]")]
    let idx = (((sorted.len() - 1) as f64) * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn read_gpu_freq_mhz() -> String {
    fs::read_to_string("/sys/class/drm/card0/gt_act_freq_mhz")
        .ok()
        .map_or_else(|| "?".to_owned(), |s| s.trim().to_owned())
}

fn load_f32_bin(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    ensure!(
        bytes.len().is_multiple_of(4),
        "f32 bin length not multiple of 4"
    );
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn save_f32_bin(path: &Path, data: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).with_context(|| format!("failed to write {}", path.display()))
}

fn synthetic_image(h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; 3 * h * w];
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let v = match c {
                    0 => (fx * std::f32::consts::TAU).sin() * 0.4 + 0.5,
                    1 => (fy * std::f32::consts::TAU).cos() * 0.4 + 0.5,
                    _ => ((fx + fy) * std::f32::consts::PI).sin().abs() * 0.8 + 0.1,
                };
                out[(c * h + y) * w + x] = v.clamp(0.0, 1.0);
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "runs paired FP16 vs hardware dp4a INT8 micro-benchmark with FP64 parity verification"
)]
fn bench_dp4a_layers(rt: &LevelZeroRuntime, target: &TargetSpec) -> Result<()> {
    println!("\n=== Hardware Gen12.2 dp4a INT8 vs FP16 Layer Benchmark ===");
    let cases = [
        (
            "Conv1x1 256->64 80x80",
            256usize,
            64usize,
            80usize,
            80usize,
            1usize,
            1usize,
            0usize,
        ),
        ("Conv3x3 s1 64->64 80x80", 64, 64, 80, 80, 3, 1, 1),
        ("Conv3x3 s2 64->64 160->80", 64, 64, 160, 160, 3, 2, 1),
    ];

    for (label, ic, oc, ih, iw, ks, st, pad) in cases {
        let oh = (ih + 2 * pad - ks) / st + 1;
        let ow = (iw + 2 * pad - ks) / st + 1;
        let flops = 2.0 * (oc * ic * ks * ks * oh * ow) as f64;

        // FP16 kernel
        let fp16_spec = L0VisionSpec::Conv2dFused {
            in_ch: ic,
            out_ch: oc,
            in_h: ih,
            in_w: iw,
            kernel_size: ks,
            stride: st,
            pad,
            activation: L0Activation::SiLU,
            residual: L0ResidualMode::None,
            in_nchw_f32: false,
            dtype: VisionDType::F16,
            accumulate_f32: false,
        };
        let fp16_src = emit_level_zero_cnn(&fp16_spec, target)?;
        let fp16_mod = rt.compile_opencl_module(&fp16_src.source)?;
        let fp16_k = fp16_mod.create_kernel(&fp16_src.entry_symbol)?;
        let (gc_f16, gs_f16) = level_zero_cnn_dispatch_dims(&fp16_spec);

        let x_f32 = vec![0.25_f32; ic * ih * iw];
        let w_f32 = vec![0.02_f32; oc * ic * ks * ks];
        let b_f32 = vec![0.01_f32; oc];
        let x_fsv: Vec<u16> = nchw_to_fsv16(&x_f32, 1, ic, ih, iw)?
            .into_iter()
            .map(f32_to_f16_bits)
            .collect();
        let w_osv: Vec<u16> = pack_weights_oihw_to_osv16_isv16(&w_f32, oc, ic, ks)?
            .into_iter()
            .map(f32_to_f16_bits)
            .collect();
        let b_f16: Vec<u16> = b_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let b_in_f16 = rt.alloc_host_u16(&x_fsv)?;
        let b_w_f16 = rt.alloc_host_u16(&w_osv)?;
        let b_b_f16 = rt.alloc_host_u16(&b_f16)?;
        let b_out = rt.alloc_host(oc.div_ceil(16) * oh * ow * 16 * 2)?;

        let mut gb = rt.begin_graph(true)?;
        for _ in 0..20 {
            gb.add_dispatch(
                &fp16_k,
                &[
                    LevelZeroArg::Buffer(&b_in_f16),
                    LevelZeroArg::Buffer(&b_w_f16),
                    LevelZeroArg::Buffer(&b_b_f16),
                    LevelZeroArg::Buffer(&b_out),
                ],
                gc_f16,
                gs_f16,
            )?;
            gb.add_barrier()?;
        }
        let mut g_f16 = gb.finish()?;
        for _ in 0..5 {
            g_f16.replay()?;
        }
        let mut f16_us = Vec::with_capacity(30);
        for _ in 0..30 {
            let ns = g_f16.replay_timed_gpu_ns()?.unwrap_or(0);
            f16_us.push(ns as f64 / 1000.0 / 20.0);
        }
        f16_us.sort_by(f64::total_cmp);
        let fp16_p50 = percentile(&f16_us, 0.50);

        // dp4a INT8 kernel + exact parity check on deterministic small data
        let dp_spec = L0VisionSpec::Conv2dDp4aInt8 {
            in_ch: ic,
            out_ch: oc,
            in_h: ih,
            in_w: iw,
            kernel_size: ks,
            stride: st,
            pad,
            activation: L0Activation::SiLU,
        };
        let dp_src = emit_level_zero_cnn(&dp_spec, target)?;
        let dp_mod = rt.compile_opencl_module(&dp_src.source)?;
        let dp_k = dp_mod.create_kernel(&dp_src.entry_symbol)?;
        let (gc_dp, gs_dp) = level_zero_cnn_dispatch_dims(&dp_spec);

        let x_i8: Vec<i8> = (0..ic * ih * iw)
            .map(|i| ((i.wrapping_mul(17) % 13) as i8) - 6)
            .collect();
        let w_i8: Vec<i8> = (0..oc * ic * ks * ks)
            .map(|i| ((i.wrapping_mul(31) % 11) as i8) - 5)
            .collect();
        let sc_f32: Vec<f32> = (0..oc).map(|c| 0.0005 + (c as f32) * 0.00001).collect();
        let bias_f32: Vec<f32> = (0..oc).map(|c| ((c % 7) as f32 - 3.0) * 0.05).collect();

        let x_packed = pack_nchw_i8_to_dp4a_isv64(&x_i8, ic, ih, iw)?;
        let w_packed = pack_weights_oihw_to_dp4a_osv16_isv64(&w_i8, oc, ic, ks)?;
        let b_in_dp = rt.alloc_host_u32(&x_packed)?;
        let b_w_dp = rt.alloc_host_u32(&w_packed)?;
        let b_sc_dp = rt.alloc_host_f32(&sc_f32)?;
        let b_b_dp = rt.alloc_host_f32(&bias_f32)?;
        let b_out_dp = rt.alloc_host(oc.div_ceil(16) * oh * ow * 16 * 2)?;

        // Single-shot parity verification on Conv1x1 80x80 (only verify a few pixels via FP64 oracle on smaller or first layer)
        let mut imm = rt.create_immediate_list()?;
        imm.dispatch_sync(
            &dp_k,
            &[
                LevelZeroArg::Buffer(&b_in_dp),
                LevelZeroArg::Buffer(&b_w_dp),
                LevelZeroArg::Buffer(&b_sc_dp),
                LevelZeroArg::Buffer(&b_b_dp),
                LevelZeroArg::Buffer(&b_out_dp),
            ],
            gc_dp,
            gs_dp,
        )?;
        let got_fsv: Vec<f32> = b_out_dp
            .read_u16(oc.div_ceil(16) * oh * ow * 16)?
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        let got_nchw = fsv16_to_nchw(&got_fsv, 1, oc, oh, ow)?;
        // Spot-check parity on first 16 pixels of output vs independent FP64 reference (or full for small)
        let mut max_err = 0.0_f32;
        if ks == 1 && ih == 80 {
            let expected = reference_conv2d_dp4a_i8_f64(
                &x_i8,
                &w_i8,
                &sc_f32,
                &bias_f32,
                ic,
                oc,
                ih,
                iw,
                ks,
                st,
                pad,
                L0Activation::SiLU,
            )?;
            for (&a, &b) in got_nchw.iter().zip(&expected) {
                max_err = max_err.max((a - b).abs());
            }
        }

        let mut gb_dp = rt.begin_graph(true)?;
        for _ in 0..20 {
            gb_dp.add_dispatch(
                &dp_k,
                &[
                    LevelZeroArg::Buffer(&b_in_dp),
                    LevelZeroArg::Buffer(&b_w_dp),
                    LevelZeroArg::Buffer(&b_sc_dp),
                    LevelZeroArg::Buffer(&b_b_dp),
                    LevelZeroArg::Buffer(&b_out_dp),
                ],
                gc_dp,
                gs_dp,
            )?;
            gb_dp.add_barrier()?;
        }
        let mut g_dp = gb_dp.finish()?;
        for _ in 0..5 {
            g_dp.replay()?;
        }
        let mut dp_us = Vec::with_capacity(30);
        for _ in 0..30 {
            let ns = g_dp.replay_timed_gpu_ns()?.unwrap_or(0);
            dp_us.push(ns as f64 / 1000.0 / 20.0);
        }
        dp_us.sort_by(f64::total_cmp);
        let dp_p50 = percentile(&dp_us, 0.50);

        let f16_tf = (flops / (fp16_p50 * 1e-6)) / 1e12;
        let dp_top = (flops / (dp_p50 * 1e-6)) / 1e12;
        let speedup = fp16_p50 / dp_p50;
        println!(
            "  {label:28}: FP16={fp16_p50:6.1} us ({f16_tf:.2} TFLOP/s) | dp4a INT8={dp_p50:6.1} us ({dp_top:.2} TOP/s) | speedup={speedup:.2}x{}",
            if ks == 1 && ih == 80 {
                format!(" | parity_max_err={max_err:.3e}")
            } else {
                String::new()
            }
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "CLI driver for end-to-end YOLO11/YOLO26 Level Zero benchmark and parity dump"
)]
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut models: Vec<PathBuf> = Vec::new();
    let mut input_bin: Option<PathBuf> = None;
    let mut dump_dir: Option<PathBuf> = None;
    let mut acc32 = false;
    let mut iters = 50usize;
    let mut run_dp4a = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                models.push(PathBuf::from(&args[i]));
            }
            "--input-bin" => {
                i += 1;
                input_bin = Some(PathBuf::from(&args[i]));
            }
            "--dump-dir" => {
                i += 1;
                dump_dir = Some(PathBuf::from(&args[i]));
            }
            "--acc32" => acc32 = true,
            "--no-dp4a" => run_dp4a = false,
            "--iters" => {
                i += 1;
                iters = args[i].parse()?;
            }
            other => anyhow::bail!("unknown arg: {other}"),
        }
        i += 1;
    }

    if models.is_empty() {
        for p in [
            "/tmp/yolo_bench/yolo11.onnx",
            "/tmp/yolo_bench/yolo26e2e_pose.onnx",
        ] {
            let pb = PathBuf::from(p);
            if pb.exists() {
                models.push(pb);
            }
        }
    }

    let rt = LevelZeroRuntime::new()?;
    let info = rt.device_info();
    let target = TargetSpec::from_preset("nuc-iris-xe")
        .ok_or_else(|| anyhow::anyhow!("missing nuc-iris-xe target preset"))?;
    println!(
        "Device: {} (EUs={}, clock={}MHz, act={}MHz, timer={}ns/{}b, integrated={})",
        info.device_name,
        info.total_eus,
        info.core_clock_mhz,
        read_gpu_freq_mhz(),
        info.timer_resolution_ns,
        info.timestamp_valid_bits,
        info.is_integrated
    );
    println!("Precision: FP16 storage, accumulate_f32={acc32}, iters={iters}");

    let input_data = match &input_bin {
        Some(p) => load_f32_bin(p)?,
        None => synthetic_image(640, 640),
    };

    for model_path in &models {
        let stem = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        println!("\n==================== {stem} ====================");
        let t_build = Instant::now();
        let mut exec =
            compile_yolo_onnx_l0(&rt, &target, model_path, VisionDType::F16, acc32, true)?;
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
        let st = exec.stats.clone();
        println!(
            "Compiled in {build_ms:.1} ms | head={:?} | ONNX nodes={} -> {} fused dispatches ({} unique kernels)",
            st.head_kind, st.total_onnx_nodes, st.fused_dispatches, st.unique_kernels
        );
        println!(
            "Eliminated: {} Concats, {} Splits (0 copies) | Arena={:.2} MB | Weights={:.2} MB | GFLOPs={:.3}",
            st.eliminated_concats,
            st.eliminated_splits,
            st.arena_bytes as f64 / (1024.0 * 1024.0),
            st.weight_bytes as f64 / (1024.0 * 1024.0),
            st.total_conv_flops as f64 / 1e9,
        );

        let out = exec.infer_f32(&input_data)?;
        if let Some(dir) = &dump_dir {
            fs::create_dir_all(dir)?;
            let out_path = dir.join(format!(
                "{stem}_l0_{}.bin",
                if acc32 { "acc32" } else { "acc16" }
            ));
            save_f32_bin(&out_path, &out)?;
            println!(
                "Dumped output ({} floats) to {}",
                out.len(),
                out_path.display()
            );
        }

        // Warmup
        for _ in 0..10 {
            exec.graph.replay()?;
        }
        let mut wall_ms = Vec::with_capacity(iters);
        let mut gpu_ms = Vec::with_capacity(iters);
        let mut stage_acc: Vec<(String, Vec<f64>)> = Vec::new();
        for _ in 0..iters {
            let t0 = Instant::now();
            let g_ns = exec.replay_timed_gpu_ns()?.unwrap_or(0);
            wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            gpu_ms.push(g_ns as f64 / 1e6);
            let stages = exec.graph.stage_timings_gpu_ns();
            if stage_acc.is_empty() {
                stage_acc = stages
                    .iter()
                    .map(|(lbl, _)| (lbl.clone(), Vec::with_capacity(iters)))
                    .collect();
            }
            for ((_, v), (_, ns)) in stage_acc.iter_mut().zip(stages) {
                v.push(ns as f64 / 1e6);
            }
        }
        wall_ms.sort_by(f64::total_cmp);
        gpu_ms.sort_by(f64::total_cmp);
        let wp50 = percentile(&wall_ms, 0.50);
        let wp95 = percentile(&wall_ms, 0.95);
        let wmin = wall_ms[0];
        let gp50 = percentile(&gpu_ms, 0.50);
        let eff_tflops = (st.total_conv_flops as f64 / (gp50 * 1e-3)) / 1e12;
        println!(
            "Latency: wall p50={wp50:.3} ms  p95={wp95:.3} ms  min={wmin:.3} ms | GPU p50={gp50:.3} ms | eff={eff_tflops:.2} TFLOP/s | freq={}MHz",
            read_gpu_freq_mhz()
        );
        print!("Stages (GPU p50):");
        for (lbl, mut vals) in stage_acc {
            vals.sort_by(f64::total_cmp);
            let sp50 = percentile(&vals, 0.50);
            let name = if lbl == "tail" { "decode_topk" } else { &lbl };
            print!("  {name}={sp50:.3}ms");
        }
        println!();
    }

    if run_dp4a {
        bench_dp4a_layers(&rt, &target)?;
    }

    Ok(())
}
