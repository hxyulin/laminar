//! End-to-end integration tests for first-class inline `.lam` `ScalarKernel` (`map` / `reduce_rows`).
//!
//! Verifies that arbitrary user-written `.lam` scalar kernels compile cleanly and match across:
//! - Automatic `FP64` reference oracle (`RustCpuRuntime::eval_program_f64`)
//! - Pure-Rust `f32` CPU (`RustCpuRuntime::eval_program_f32`)
//! - Live Apple Metal GPU execution (`MetalRuntime` on macOS)
//! - Live NVIDIA CUDA GPU execution (`CudaRuntime` on Linux/CUDA hosts)

use laminar_core::{
    dsl::{
        EvalScalar,
        reference_eval::{bf16_to_f64, f64_to_bf16},
    },
    lang::{format_lam as format_program, parse_lam_single},
};
use laminar_runtime::RustCpuRuntime;

const CUSTOM_GEGLU: &str = r#"
#[doc("User-defined inline GeGLU: y[i] = gelu(gate[i]) * up[i].")]
kernel user_geglu_bf16(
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
"#;

const CUSTOM_SOFTCAP: &str = r#"
#[doc("User-defined inline logit softcap: y[i] = cap * tanh(x[i] / cap).")]
kernel user_softcap_f32(
    act x: f32,
    out y: f32,
    param n_elems: u32,
    param cap: f32,
) {
    map idx in 0..n_elems {
        y[idx] = cap * tanh(x[idx] / cap);
    }
}
"#;

const CUSTOM_RMSNORM: &str = r#"
#[doc("User-defined inline RMSNorm with standard weights.")]
kernel user_rmsnorm_bf16(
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
"#;

const CUSTOM_SOFTMAX: &str = r#"
#[doc("User-defined two-pass numerically stable row Softmax.")]
kernel user_softmax_f32(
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
"#;

fn bf16_to_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_bf16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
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

fn max_bf16_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let au = bytes_to_bf16(a);
    let bu = bytes_to_bf16(b);
    assert_eq!(au.len(), bu.len());
    au.iter()
        .zip(bu.iter())
        .map(|(&x, &y)| (bf16_to_f64(x) - bf16_to_f64(y)).abs())
        .fold(0.0_f64, f64::max)
}

fn max_f32_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let af = bytes_to_f32(a);
    let bf = bytes_to_f32(b);
    assert_eq!(af.len(), bf.len());
    af.iter()
        .zip(bf.iter())
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .fold(0.0_f64, f64::max)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies 4 custom inline .lam ScalarKernels (GeGLU, Softcap, RMSNorm, Softmax) on CPU f32 vs automatic FP64 oracle."
)]
fn user_scalar_kernels_cpu_f32_matches_automatic_fp64_oracle() {
    // 1. GeGLU BF16
    let geglu = parse_lam_single(CUSTOM_GEGLU).expect("parse user_geglu_bf16");
    assert_eq!(
        format_program(&geglu),
        format_program(&parse_lam_single(&format_program(&geglu)).unwrap())
    );
    let n = 517usize;
    let gate_u16: Vec<u16> = (0..n)
        .map(|i| f64_to_bf16(((i as f64) * 0.13).sin() * 2.5))
        .collect();
    let up_u16: Vec<u16> = (0..n)
        .map(|i| f64_to_bf16(((i as f64) * 0.21 + 0.3).cos() * 2.0))
        .collect();
    let mut g_b = bf16_to_bytes(&gate_u16);
    let mut u_b = bf16_to_bytes(&up_u16);
    let mut y32 = vec![0u8; n * 2];
    let mut y64 = vec![0u8; n * 2];
    let scalars = [EvalScalar::U32(n as u32)];
    RustCpuRuntime::eval_program_f32(
        &geglu,
        &mut [&mut g_b, &mut u_b, &mut y32],
        &scalars,
        None,
        None,
    )
    .expect("geglu f32");
    RustCpuRuntime::eval_program_f64(
        &geglu,
        &mut [&mut g_b, &mut u_b, &mut y64],
        &scalars,
        None,
        None,
    )
    .expect("geglu f64");
    assert!(max_bf16_abs_diff(&y32, &y64) <= 0.02);

    // 2. Softcap Tanh F32
    let softcap = parse_lam_single(CUSTOM_SOFTCAP).expect("parse user_softcap_f32");
    let x_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 45.0).collect();
    let mut x_b = f32_to_bytes(&x_f32);
    let mut softcap_f32 = vec![0u8; n * 4];
    let mut softcap_f64 = vec![0u8; n * 4];
    let softcap_args = [EvalScalar::U32(n as u32), EvalScalar::F32(30.0)];
    RustCpuRuntime::eval_program_f32(
        &softcap,
        &mut [&mut x_b, &mut softcap_f32],
        &softcap_args,
        None,
        None,
    )
    .expect("softcap f32");
    RustCpuRuntime::eval_program_f64(
        &softcap,
        &mut [&mut x_b, &mut softcap_f64],
        &softcap_args,
        None,
        None,
    )
    .expect("softcap f64");
    assert!(max_f32_abs_diff(&softcap_f32, &softcap_f64) < 1e-5);

    // 3. RMSNorm BF16
    let rmsnorm = parse_lam_single(CUSTOM_RMSNORM).expect("parse user_rmsnorm_bf16");
    let rows = 4usize;
    let cols = 384usize;
    let rx: Vec<u16> = (0..rows * cols)
        .map(|i| f64_to_bf16(((i as f64) * 0.09).sin() * 2.0))
        .collect();
    let rw: Vec<u16> = (0..cols)
        .map(|i| f64_to_bf16(1.0 + ((i as f64) * 0.05).cos() * 0.25))
        .collect();
    let mut rms_input_bytes = bf16_to_bytes(&rx);
    let mut rms_weight_bytes = bf16_to_bytes(&rw);
    let mut ry32 = vec![0u8; rows * cols * 2];
    let mut ry64 = vec![0u8; rows * cols * 2];
    let rms_scalars = [
        EvalScalar::F32(1e-6),
        EvalScalar::U32(cols as u32),
        EvalScalar::U32(rows as u32),
    ];
    RustCpuRuntime::eval_program_f32(
        &rmsnorm,
        &mut [&mut rms_input_bytes, &mut rms_weight_bytes, &mut ry32],
        &rms_scalars,
        None,
        None,
    )
    .expect("rmsnorm f32");
    RustCpuRuntime::eval_program_f64(
        &rmsnorm,
        &mut [&mut rms_input_bytes, &mut rms_weight_bytes, &mut ry64],
        &rms_scalars,
        None,
        None,
    )
    .expect("rmsnorm f64");
    assert!(max_bf16_abs_diff(&ry32, &ry64) <= 0.02);

    // 4. Two-pass Softmax F32
    let softmax = parse_lam_single(CUSTOM_SOFTMAX).expect("parse user_softmax_f32");
    let sx: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.11).sin() * 5.0)
        .collect();
    let mut sx_b = f32_to_bytes(&sx);
    let mut softmax_f32 = vec![0u8; rows * cols * 4];
    let mut softmax_f64 = vec![0u8; rows * cols * 4];
    let softmax_args = [EvalScalar::U32(rows as u32), EvalScalar::U32(cols as u32)];
    RustCpuRuntime::eval_program_f32(
        &softmax,
        &mut [&mut sx_b, &mut softmax_f32],
        &softmax_args,
        None,
        None,
    )
    .expect("softmax f32");
    RustCpuRuntime::eval_program_f64(
        &softmax,
        &mut [&mut sx_b, &mut softmax_f64],
        &softmax_args,
        None,
        None,
    )
    .expect("softmax f64");
    assert!(max_f32_abs_diff(&softmax_f32, &softmax_f64) < 1e-5);
}

#[cfg(target_os = "macos")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exercises live Apple Metal 4 GPU dispatch parity for 4 custom inline .lam ScalarKernels."
)]
fn user_scalar_kernels_live_metal_matches_cpu_and_fp64_oracle() {
    use laminar_runtime::{KernelCache, MetalRuntime};

    let cache = KernelCache::default_dir().expect("cache dir");
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("init MetalRuntime");

    // 1. Live Metal GeGLU BF16
    {
        let prog = parse_lam_single(CUSTOM_GEGLU).unwrap();
        let pipe = rt.compile_program(&prog).expect("compile Metal GeGLU");
        let n = 517usize;
        let gate_u16: Vec<u16> = (0..n)
            .map(|i| f64_to_bf16(((i as f64) * 0.13).sin() * 2.5))
            .collect();
        let up_u16: Vec<u16> = (0..n)
            .map(|i| f64_to_bf16(((i as f64) * 0.21 + 0.3).cos() * 2.0))
            .collect();
        let mut g_b = bf16_to_bytes(&gate_u16);
        let mut u_b = bf16_to_bytes(&up_u16);
        let mut y_oracle = vec![0u8; n * 2];
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut g_b, &mut u_b, &mut y_oracle],
            &[EvalScalar::U32(n as u32)],
            None,
            None,
        )
        .unwrap();

        let mut mg = rt.alloc_buffer(g_b.len()).unwrap();
        let mut mu = rt.alloc_buffer(u_b.len()).unwrap();
        let my = rt.alloc_buffer(n * 2).unwrap();
        mg.as_bytes_mut().copy_from_slice(&g_b);
        mu.as_bytes_mut().copy_from_slice(&u_b);
        let params = (n as u32).to_le_bytes();
        rt.dispatch_device_buffers(
            &pipe,
            &[&mg, &mu, &my],
            &params,
            [(n as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch Metal GeGLU");
        let diff = max_bf16_abs_diff(my.as_bytes(), &y_oracle);
        assert!(diff <= 0.02, "Metal GeGLU max abs diff {diff} > 0.02");
    }

    // 2. Live Metal Softcap Tanh F32
    {
        let prog = parse_lam_single(CUSTOM_SOFTCAP).unwrap();
        let pipe = rt.compile_program(&prog).expect("compile Metal Softcap");
        let n = 517usize;
        let x_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 45.0).collect();
        let mut x_b = f32_to_bytes(&x_f32);
        let mut y_oracle = vec![0u8; n * 4];
        let cap = 30.0_f32;
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut x_b, &mut y_oracle],
            &[EvalScalar::U32(n as u32), EvalScalar::F32(cap)],
            None,
            None,
        )
        .unwrap();

        let mut mx = rt.alloc_buffer(x_b.len()).unwrap();
        let my = rt.alloc_buffer(n * 4).unwrap();
        mx.as_bytes_mut().copy_from_slice(&x_b);
        let mut params = Vec::new();
        params.extend_from_slice(&(n as u32).to_le_bytes());
        params.extend_from_slice(&cap.to_le_bytes());
        rt.dispatch_device_buffers(
            &pipe,
            &[&mx, &my],
            &params,
            [(n as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch Metal Softcap");
        let diff = max_f32_abs_diff(my.as_bytes(), &y_oracle);
        assert!(diff < 1e-4, "Metal Softcap max abs diff {diff} >= 1e-4");
    }

    // 3. Live Metal RMSNorm BF16
    {
        let prog = parse_lam_single(CUSTOM_RMSNORM).unwrap();
        let pipe = rt.compile_program(&prog).expect("compile Metal RMSNorm");
        let rows = 4usize;
        let cols = 384usize;
        let rx: Vec<u16> = (0..rows * cols)
            .map(|i| f64_to_bf16(((i as f64) * 0.09).sin() * 2.0))
            .collect();
        let rw: Vec<u16> = (0..cols)
            .map(|i| f64_to_bf16(1.0 + ((i as f64) * 0.05).cos() * 0.25))
            .collect();
        let mut rms_input_bytes = bf16_to_bytes(&rx);
        let mut rms_weight_bytes = bf16_to_bytes(&rw);
        let mut ry_oracle = vec![0u8; rows * cols * 2];
        let eps = 1e-6_f32;
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut rms_input_bytes, &mut rms_weight_bytes, &mut ry_oracle],
            &[
                EvalScalar::F32(eps),
                EvalScalar::U32(cols as u32),
                EvalScalar::U32(rows as u32),
            ],
            None,
            None,
        )
        .unwrap();

        let mut mx = rt.alloc_buffer(rms_input_bytes.len()).unwrap();
        let mut mw = rt.alloc_buffer(rms_weight_bytes.len()).unwrap();
        let my = rt.alloc_buffer(rows * cols * 2).unwrap();
        mx.as_bytes_mut().copy_from_slice(&rms_input_bytes);
        mw.as_bytes_mut().copy_from_slice(&rms_weight_bytes);
        let mut params = Vec::new();
        params.extend_from_slice(&eps.to_le_bytes());
        params.extend_from_slice(&(cols as u32).to_le_bytes());
        params.extend_from_slice(&(rows as u32).to_le_bytes());
        rt.dispatch_device_buffers(
            &pipe,
            &[&mx, &mw, &my],
            &params,
            [rows as u32, 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch Metal RMSNorm");
        let diff = max_bf16_abs_diff(my.as_bytes(), &ry_oracle);
        assert!(diff <= 0.02, "Metal RMSNorm max abs diff {diff} > 0.02");
    }

    // 4. Live Metal Two-Pass Softmax F32
    {
        let prog = parse_lam_single(CUSTOM_SOFTMAX).unwrap();
        let pipe = rt.compile_program(&prog).expect("compile Metal Softmax");
        let rows = 4usize;
        let cols = 384usize;
        let sx: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.11).sin() * 5.0)
            .collect();
        let mut sx_b = f32_to_bytes(&sx);
        let mut sy_oracle = vec![0u8; rows * cols * 4];
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut sx_b, &mut sy_oracle],
            &[EvalScalar::U32(rows as u32), EvalScalar::U32(cols as u32)],
            None,
            None,
        )
        .unwrap();

        let mut mx = rt.alloc_buffer(sx_b.len()).unwrap();
        let my = rt.alloc_buffer(rows * cols * 4).unwrap();
        mx.as_bytes_mut().copy_from_slice(&sx_b);
        let mut params = Vec::new();
        params.extend_from_slice(&(rows as u32).to_le_bytes());
        params.extend_from_slice(&(cols as u32).to_le_bytes());
        rt.dispatch_device_buffers(
            &pipe,
            &[&mx, &my],
            &params,
            [rows as u32, 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch Metal Softmax");
        let diff = max_f32_abs_diff(my.as_bytes(), &sy_oracle);
        assert!(diff < 1e-5, "Metal Softmax max abs diff {diff} >= 1e-5");
    }
}

#[cfg(target_os = "linux")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exercises live NVIDIA CUDA GPU dispatch parity for custom inline .lam ScalarKernels."
)]
fn user_scalar_kernels_live_cuda_matches_cpu_and_fp64_oracle() {
    use std::ffi::c_void;

    use laminar_core::dsl::TargetArch;
    use laminar_runtime::{CudaRuntime, KernelCache};

    if !CudaRuntime::is_available() {
        return;
    }
    let cache = KernelCache::default_dir().expect("cache dir");
    let mut rt = CudaRuntime::new(0, cache).expect("init CudaRuntime");
    let arch = TargetArch::CudaSm120a;

    // 1. Live CUDA GeGLU BF16
    {
        let prog = parse_lam_single(CUSTOM_GEGLU).unwrap();
        let (_sym, func) = rt.load_program(&prog, arch).expect("compile CUDA GeGLU");
        let n = 517u32;
        let gate_u16: Vec<u16> = (0..n as usize)
            .map(|i| f64_to_bf16(((i as f64) * 0.13).sin() * 2.5))
            .collect();
        let up_u16: Vec<u16> = (0..n as usize)
            .map(|i| f64_to_bf16(((i as f64) * 0.21 + 0.3).cos() * 2.0))
            .collect();
        let mut g_b = bf16_to_bytes(&gate_u16);
        let mut u_b = bf16_to_bytes(&up_u16);
        let mut y_oracle = vec![0u8; n as usize * 2];
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut g_b, &mut u_b, &mut y_oracle],
            &[EvalScalar::U32(n)],
            None,
            None,
        )
        .unwrap();

        let mut dg = rt.alloc(g_b.len()).unwrap();
        let mut du = rt.alloc(u_b.len()).unwrap();
        let mut dy = rt.alloc(n as usize * 2).unwrap();
        rt.copy_htod(dg, &g_b).unwrap();
        rt.copy_htod(du, &u_b).unwrap();
        let mut n_arg = n;
        let mut kparams: [*mut c_void; 4] = [
            std::ptr::addr_of_mut!(dg).cast(),
            std::ptr::addr_of_mut!(du).cast(),
            std::ptr::addr_of_mut!(dy).cast(),
            std::ptr::addr_of_mut!(n_arg).cast(),
        ];
        unsafe {
            rt.launch_raw(
                func,
                [n.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                rt.stream(),
                &mut kparams,
            )
            .expect("launch CUDA GeGLU");
        }
        rt.sync().unwrap();
        let mut got = vec![0u8; n as usize * 2];
        rt.copy_dtoh(&mut got, dy).unwrap();
        let diff = max_bf16_abs_diff(&got, &y_oracle);
        assert!(diff <= 0.02, "CUDA GeGLU max abs diff {diff} > 0.02");
    }

    // 2. Live CUDA Two-Pass Softmax F32
    {
        let prog = parse_lam_single(CUSTOM_SOFTMAX).unwrap();
        let (_sym, func) = rt.load_program(&prog, arch).expect("compile CUDA Softmax");
        let rows = 4u32;
        let cols = 384u32;
        let sx: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| ((i as f32) * 0.11).sin() * 5.0)
            .collect();
        let mut sx_b = f32_to_bytes(&sx);
        let mut sy_oracle = vec![0u8; (rows * cols) as usize * 4];
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut sx_b, &mut sy_oracle],
            &[EvalScalar::U32(rows), EvalScalar::U32(cols)],
            None,
            None,
        )
        .unwrap();

        let mut dx = rt.alloc(sx_b.len()).unwrap();
        let mut dy = rt.alloc((rows * cols) as usize * 4).unwrap();
        rt.copy_htod(dx, &sx_b).unwrap();
        let mut r_arg = rows;
        let mut c_arg = cols;
        let mut kparams: [*mut c_void; 4] = [
            std::ptr::addr_of_mut!(dx).cast(),
            std::ptr::addr_of_mut!(dy).cast(),
            std::ptr::addr_of_mut!(r_arg).cast(),
            std::ptr::addr_of_mut!(c_arg).cast(),
        ];
        unsafe {
            rt.launch_raw(
                func,
                [rows, 1, 1],
                [256, 1, 1],
                0,
                rt.stream(),
                &mut kparams,
            )
            .expect("launch CUDA Softmax");
        }
        rt.sync().unwrap();
        let mut got = vec![0u8; (rows * cols) as usize * 4];
        rt.copy_dtoh(&mut got, dy).unwrap();
        let diff = max_f32_abs_diff(&got, &sy_oracle);
        assert!(diff < 1e-5, "CUDA Softmax max abs diff {diff} >= 1e-5");
    }
}
