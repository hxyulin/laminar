//! Live Metal parity of the strided-I/O `ml5_gemv_*` kernels against an `f64` reference, across
//! the row-count branches, the 128-column step plus its tail, and the unaligned scalar path.

#![cfg(target_os = "macos")]

use laminar_core::dsl::{emit_metal_bundle, stdlib::mistral5_suite_programs};
use laminar_runtime::{KernelCache, MetalBuffer, MetalLibrary, MetalRuntime};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Weight {
    Bf16,
    Mxfp8,
    Int8,
}

fn upload(rt: &MetalRuntime, data: &[u8]) -> MetalBuffer {
    let mut buf = rt.alloc_buffer(data.len()).expect("alloc_buffer");
    buf.as_bytes_mut()[..data.len()].copy_from_slice(data);
    buf
}

/// A `bf16` bit pattern in roughly `-2..2`, and its value.
fn synth_bf16(i: usize) -> (u16, f64) {
    let v = ((i * 37 + 11) % 257) as f32 / 64.0 - 2.0;
    let bits = (v.to_bits() >> 16) as u16;
    (bits, f64::from(f32::from_bits(u32::from(bits) << 16)))
}

fn e4m3_to_f64(b: u8) -> f64 {
    let mag = match (b >> 3) & 15 {
        0 => f64::from(b & 7) / 512.0,
        e => (1.0 + f64::from(b & 7) / 8.0) * 2f64.powi(i32::from(e) - 7),
    };
    if b & 0x80 == 0 { mag } else { -mag }
}

struct Case {
    m: usize,
    n: usize,
    k: usize,
    x_off: usize,
}

fn check(rt: &MetalRuntime, lib: &MetalLibrary, weight: Weight, out_f32: bool, case: &Case) {
    let &Case { m, n, k, x_off } = case;
    let (xs, ys, yo) = (k + 32, n + 3, 2usize);
    let x: Vec<(u16, f64)> = (0..m * xs).map(synth_bf16).collect();
    let mut w_f64 = vec![0.0f64; n * k];
    let mut w_bytes = Vec::new();
    let mut s_bytes = Vec::new();
    match weight {
        Weight::Bf16 => {
            for (i, w) in w_f64.iter_mut().enumerate() {
                let (bits, v) = synth_bf16(i * 5 + 3);
                w_bytes.extend(bits.to_le_bytes());
                *w = v;
            }
        }
        Weight::Mxfp8 => {
            s_bytes = (0..n * (k / 32)).map(|b| 124 + (b % 5) as u8).collect();
            for (i, w) in w_f64.iter_mut().enumerate() {
                // Exponents 0..=9, both signs: covers subnormals without overflowing the sums.
                let byte = (((i * 29 + 7) % 80) | ((i % 3 % 2) << 7)) as u8;
                w_bytes.push(byte);
                let scale = s_bytes[(i / k) * (k / 32) + (i % k) / 32];
                *w = e4m3_to_f64(byte) * 2f64.powi(i32::from(scale) - 127);
            }
        }
        Weight::Int8 => {
            let scales: Vec<f32> = (0..n).map(|c| 0.01 * (c as f32 + 1.0)).collect();
            s_bytes = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
            for (i, w) in w_f64.iter_mut().enumerate() {
                let q = i32::from(((i * 19 + 5) % 200) as u8) - 100;
                w_bytes.push((q as i8).cast_unsigned());
                *w = f64::from(q) * f64::from(scales[i / k]);
            }
        }
    }

    let x_bytes: Vec<u8> = x.iter().flat_map(|(b, _)| b.to_le_bytes()).collect();
    let bytes_out = if out_f32 { 4 } else { 2 };
    let b_x = upload(rt, &x_bytes);
    let b_w = upload(rt, &w_bytes);
    let b_y = upload(rt, &vec![0xA5u8; m * ys * bytes_out]);
    let params: Vec<u8> = [m, n, k, xs, ys, x_off, yo]
        .iter()
        .flat_map(|&v| (v as u32).to_le_bytes())
        .collect();
    let name = format!(
        "ml5_gemv_{}{}",
        match weight {
            Weight::Bf16 => "bf16",
            Weight::Mxfp8 => "mxfp8",
            Weight::Int8 => "int8",
        },
        if out_f32 { "_f32" } else { "" }
    );
    let pso = rt
        .library_pipeline(lib, &name)
        .unwrap_or_else(|e| panic!("pipeline {name}: {e}"));
    let groups = [
        n.div_ceil(4) as u32,
        if out_f32 { m.div_ceil(8) as u32 } else { 1 },
        1,
    ];
    let b_s = (!s_bytes.is_empty()).then(|| upload(rt, &s_bytes));
    let buffers: Vec<&MetalBuffer> = [Some(&b_x), Some(&b_w), b_s.as_ref(), Some(&b_y)]
        .into_iter()
        .flatten()
        .collect();
    rt.dispatch_device_buffers(&pso, &buffers, &params, groups, [128, 1, 1], 1)
        .unwrap_or_else(|e| panic!("dispatch {name}: {e}"));

    let out = b_y.as_bytes();
    for r in 0..m {
        for c in 0..ys {
            let at = (r * ys + c) * bytes_out;
            let raw = &out[at..at + bytes_out];
            if c < yo || c >= yo + n {
                assert!(
                    raw.iter().all(|&b| b == 0xA5),
                    "{name} wrote padding at {r},{c}"
                );
                continue;
            }
            let got = if out_f32 {
                f64::from(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
            } else {
                f64::from(f32::from_le_bytes([0, 0, raw[0], raw[1]]))
            };
            let row = &w_f64[(c - yo) * k..(c - yo + 1) * k];
            let terms = row
                .iter()
                .zip(&x[r * xs + x_off..])
                .map(|(w, (_, x))| w * x);
            let (want, mag) = terms.fold((0.0, 0.0), |(s, a), t| (s + t, a + f64::abs(t)));
            // Summation error, plus half a unit of the bf16 output's 8-bit significand.
            let tol = 1e-5 * mag + if out_f32 { 0.0 } else { want.abs() / 256.0 };
            assert!(
                (got - want).abs() <= tol,
                "{name} m={m} k={k} x_off={x_off} at {r},{c}: got {got}, want {want}"
            );
        }
    }
}

#[test]
fn strided_gemv_matches_f64_reference_on_metal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path().to_path_buf()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        eprintln!("skipping strided GEMV Metal test (no Metal GPU)");
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    let programs: Vec<_> = mistral5_suite_programs()
        .into_iter()
        .filter(|p| p.name.starts_with("ml5_gemv_"))
        .collect();
    assert_eq!(programs.len(), 6);
    let msl = emit_metal_bundle(&programs).expect("emit");
    let lib = rt.compile_library(&msl).expect("compile");

    for weight in [Weight::Bf16, Weight::Mxfp8, Weight::Int8] {
        for out_f32 in [false, true] {
            // k = 352 is two 128-column steps plus a 96-column tail. x_off = 5 is unaligned.
            for (k, x_off) in [(256, 0), (352, 8), (352, 5), (96, 0)] {
                for m in [1, 2, 3, 4, 5, 7, 8, 11] {
                    if m > 8 && !out_f32 {
                        continue; // Only the F32 kernels split rows over several threadgroups.
                    }
                    let case = Case { m, n: 13, k, x_off };
                    check(&rt, &lib, weight, out_f32, &case);
                }
            }
        }
    }
}
