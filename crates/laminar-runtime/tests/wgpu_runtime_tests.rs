//! Live `wgpu` GPU parity & WGSL validation tests for Laminar's WebGPU and WebGL2 backends.

use laminar_core::{
    dsl::{
        TargetArch, lower_webgl::emit_webgl2_llm_shaders, lower_wgsl::emit_webgpu_llm_shaders,
        stdlib::all_stdlib_custom_kernels,
    },
    target::TargetSpec,
};
use laminar_runtime::WgpuRuntime;

fn f32_bytes(slice: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_bytes(slice: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn f32_to_f16_bits(v: f32) -> u16 {
    laminar_core::dsl::f32_to_f16_bits(v)
}

#[test]
fn webgpu_and_webgl2_emit_all_stdlib_kernels() {
    let wg_target = TargetSpec::for_arch(TargetArch::WebGpu);
    let gl_target = TargetSpec::for_arch(TargetArch::WebGl2);
    assert_eq!(wg_target.arch, TargetArch::WebGpu);
    assert_eq!(gl_target.arch, TargetArch::WebGl2);

    let webgl_llm = emit_webgl2_llm_shaders();
    assert!(webgl_llm.fullscreen_vs.contains("#version 300 es"));
    assert!(webgl_llm.q4_0_matvec_fs.contains("texelFetch(u_quants"));
    assert!(webgl_llm.q8_0_matvec_fs.contains("texelFetch(u_quants"));

    for p in all_stdlib_custom_kernels() {
        let wg = p
            .adapted_for(TargetArch::WebGpu)
            .emit(TargetArch::WebGpu)
            .unwrap_or_else(|e| panic!("WebGpu emit failed for `{}`: {e:#}", p.name));
        assert!(wg.source.contains("@compute"));
        assert_eq!(wg.file_ext, "wgsl");

        let gl = p
            .adapted_for(TargetArch::WebGl2)
            .emit(TargetArch::WebGl2)
            .unwrap_or_else(|e| panic!("WebGl2 emit failed for `{}`: {e:#}", p.name));
        assert!(gl.source.contains("#version 300 es"));
        assert_eq!(gl.file_ext, "glsl");
    }
}

#[test]
fn wgpu_live_compiles_all_llm_shaders_and_matches_fp64_parity() {
    let rt = WgpuRuntime::new_blocking().expect("wgpu adapter must be available");
    let shaders = emit_webgpu_llm_shaders();

    // 1. Validate & compile every single WGSL LLM shader via wgpu/naga on real hardware.
    for (name, src) in shaders.all() {
        let _pipe = rt.compile_wgsl(name, src, "main");
    }
    let bf16_shaders = laminar_core::dsl::lower_wgsl::emit_webgpu_bf16_decoder_shaders();
    for (name, src) in bf16_shaders.all() {
        let _pipe = rt.compile_wgsl(name, src, "main");
    }

    // 2. Live GPU vs FP64 parity for `rmsnorm`
    let dim: usize = 256;
    let x: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin() * 2.5).collect();
    let eps: f32 = 1e-6;
    let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (dim as f64);
    let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    let ref_rms: Vec<f32> = x.iter().map(|&v| (f64::from(v) * inv_rms) as f32).collect();

    let x_buf = rt.create_storage_init("x", &f32_bytes(&x));
    let out_buf = rt.create_storage_empty("out", (dim * 4) as u64);
    let params =
        rt.create_uniform_init("rms_params", &u32_bytes(&[dim as u32, 0, 0, eps.to_bits()]));
    let rms_pipe = rt.compile_wgsl("rmsnorm", shaders.rmsnorm, "main");
    rt.dispatch_once(&rms_pipe, &[&x_buf, &out_buf, &params], [1, 1, 1]);
    let gpu_rms = bytes_to_f32(&rt.read_buffer_blocking(&out_buf, (dim * 4) as u64).unwrap());
    let max_rms_err = ref_rms
        .iter()
        .zip(&gpu_rms)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_rms_err < 1e-5, "rmsnorm max_err={max_rms_err}");

    // 3. Live GPU vs FP64 parity for `q4_0_matvec` (M=64, K=128)
    let m: usize = 64;
    let k: usize = 128;
    let mut quants_u32 = vec![0_u32; m * (k / 8)];
    let mut scales_u32 = vec![0_u32; m * (k / 64)];
    let mut w_deq = vec![0.0_f64; m * k];
    for r in 0..m {
        for g in 0..(k / 32) {
            let s_f32 = 0.05 + 0.01 * ((r + g) % 7) as f32;
            let s_bits = f32_to_f16_bits(s_f32);
            let s_exact = f64::from(laminar_core::dsl::f16_bits_to_f32(s_bits));
            if (g & 1) == 0 {
                scales_u32[r * (k / 64) + (g / 2)] |= u32::from(s_bits);
            } else {
                scales_u32[r * (k / 64) + (g / 2)] |= u32::from(s_bits) << 16;
            }
            for w in 0..4 {
                let mut packed = 0_u32;
                for j in 0..8 {
                    let c = g * 32 + w * 8 + j;
                    let q_u32 = ((r * 13 + c * 7) % 15) as u32;
                    let q_val = i32::try_from(q_u32).unwrap() - 7;
                    packed |= (q_u32 + 1) << (j * 4);
                    w_deq[r * k + c] = f64::from(q_val) * s_exact;
                }
                quants_u32[r * (k / 8) + g * 4 + w] = packed;
            }
        }
    }
    let x_vec: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.21).cos()).collect();
    let ref_y: Vec<f32> = (0..m)
        .map(|r| {
            (0..k)
                .map(|c| w_deq[r * k + c] * f64::from(x_vec[c]))
                .sum::<f64>() as f32
        })
        .collect();

    let q_off = 0_u32;
    let s_off = quants_u32.len() as u32;
    let mut shard_u32 = quants_u32;
    shard_u32.extend_from_slice(&scales_u32);
    let shard_buf = rt.create_storage_init("shard", &u32_bytes(&shard_u32));
    let x_mv_buf = rt.create_storage_init("x_mv", &f32_bytes(&x_vec));
    let y_mv_buf = rt.create_storage_empty("y_mv", (m * 4) as u64);
    let mv_params =
        rt.create_uniform_init("mv_params", &u32_bytes(&[m as u32, k as u32, q_off, s_off]));
    let mv_pipe = rt.compile_wgsl("q4_0_matvec", shaders.q4_0_matvec, "main");
    rt.dispatch_once(
        &mv_pipe,
        &[&shard_buf, &x_mv_buf, &y_mv_buf, &mv_params],
        [(m as u32).div_ceil(4), 1, 1],
    );
    let gpu_y = bytes_to_f32(&rt.read_buffer_blocking(&y_mv_buf, (m * 4) as u64).unwrap());
    let max_mv_err = ref_y
        .iter()
        .zip(&gpu_y)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_mv_err < 1e-4, "q4_0_matvec max_err={max_mv_err}");
}

#[test]
fn wgpu_gqa_decode_attn_gate_matches_fp64_parity() {
    let rt = WgpuRuntime::new_blocking().expect("wgpu adapter must be available");
    let shaders = emit_webgpu_llm_shaders();

    // Live GPU vs FP64 parity for `gqa_decode_attn_gate` (head-major KV cache, pos=37 > 16 tile!)
    let n_head: usize = 4;
    let n_kv_head: usize = 2;
    let hd: usize = 64;
    let max_seq: usize = 64;
    let n_embd: usize = 256;
    let pos: usize = 37;
    let qkv: Vec<f32> = (0..(n_head * hd))
        .map(|i| ((i as f32) * 0.17).sin())
        .collect();
    let k_cache: Vec<f32> = (0..(n_kv_head * max_seq * hd))
        .map(|i| ((i as f32) * 0.07).cos() * 0.5)
        .collect();
    let v_cache: Vec<f32> = (0..(n_kv_head * max_seq * hd))
        .map(|i| ((i as f32) * 0.11).sin() * 0.5)
        .collect();
    let h_norm: Vec<f32> = (0..n_embd).map(|i| ((i as f32) * 0.05).sin()).collect();
    let gate_w: Vec<f32> = (0..(n_head * n_embd))
        .map(|i| ((i as f32) * 0.03).cos() * 0.02)
        .collect();

    let mut ref_attn = vec![0.0_f32; n_head * hd];
    let sm_scale = 1.0 / (hd as f64).sqrt();
    for h in 0..n_head {
        let kv_h = h / (n_head / n_kv_head);
        let g_dot: f64 = (0..n_embd)
            .map(|i| f64::from(gate_w[h * n_embd + i]) * f64::from(h_norm[i]))
            .sum();
        let gate = 2.0 / (1.0 + (-g_dot).exp());
        let mut sc = Vec::with_capacity(pos + 1);
        let mut max_s = f64::NEG_INFINITY;
        for t in 0..=pos {
            let ko = (kv_h * max_seq + t) * hd;
            let dot: f64 = (0..hd)
                .map(|j| f64::from(qkv[h * hd + j]) * f64::from(k_cache[ko + j]))
                .sum::<f64>()
                * sm_scale;
            if dot > max_s {
                max_s = dot;
            }
            sc.push(dot);
        }
        let weights: Vec<f64> = sc.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_w: f64 = weights.iter().sum();
        for j in 0..hd {
            let mut v_acc = 0.0_f64;
            for (t, &w) in weights.iter().enumerate() {
                let vo = (kv_h * max_seq + t) * hd + j;
                v_acc += (w / sum_w) * f64::from(v_cache[vo]);
            }
            ref_attn[h * hd + j] = (v_acc * gate) as f32;
        }
    }

    let qkv_b = rt.create_storage_init("qkv", &f32_bytes(&qkv));
    let kc_b = rt.create_storage_init("kc", &f32_bytes(&k_cache));
    let vc_b = rt.create_storage_init("vc", &f32_bytes(&v_cache));
    let hn_b = rt.create_storage_init("hn", &f32_bytes(&h_norm));
    let gw_b = rt.create_storage_init("gw", &f32_bytes(&gate_w));
    let out_a = rt.create_storage_empty("out_a", (n_head * hd * 4) as u64);
    let attn_u = rt.create_uniform_init(
        "attn_u",
        &u32_bytes(&[
            pos as u32,
            0,
            max_seq as u32,
            n_head as u32,
            n_kv_head as u32,
            hd as u32,
            n_embd as u32,
            0,
        ]),
    );
    let attn_pipe = rt.compile_wgsl("gqa_decode_attn_gate", shaders.gqa_decode_attn_gate, "main");
    rt.dispatch_once(
        &attn_pipe,
        &[&qkv_b, &kc_b, &vc_b, &hn_b, &gw_b, &out_a, &attn_u],
        [n_head as u32, 1, 1],
    );
    let gpu_attn = bytes_to_f32(
        &rt.read_buffer_blocking(&out_a, (n_head * hd * 4) as u64)
            .unwrap(),
    );
    let max_attn_err = ref_attn
        .iter()
        .zip(&gpu_attn)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_attn_err < 1e-5,
        "gqa_decode_attn_gate max_err={max_attn_err}"
    );
}
