//! `laminar verify` CLI subcommand: live GPU contract verification against pure-Rust `f64`
//! reference oracles, `0x7FC0` quiet-NaN guard canaries, `ScaleRescaleStress`, partial/ring-wrap
//! shapes, and bit-exact determinism.

use std::{path::PathBuf, process::Command as ProcessCommand};

use anyhow::{Context as _, bail, ensure};
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_core::dsl::TargetArch;
use laminar_runtime::{
    CudaRuntime, DEFAULT_GUARD_CANARY_BYTES, VerifyConfig, VerifySuiteFilter, VerifyTarget,
    VulkanRuntime, verify_canonical_contracts,
};

pub(crate) fn verify_command() -> Command {
    Command::new("verify")
        .about(
            "Verify canonical & .lam kernel contracts on live GPU against pure-Rust f64 oracles, qNaN guard canaries, ScaleRescaleStress, and bit-exact determinism",
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("TARGET")
                .default_value("auto")
                .help("Execution backend (auto, metal, metal3, cuda, vulkan, cpu, cpu-rust)"),
        )
        .arg(
            Arg::new("suite")
                .long("suite")
                .value_name("SUITE")
                .default_value("all")
                .help("Canonical kernel family filter (all, norm, gemm, attn, moe, dflash)"),
        )
        .arg(
            Arg::new("stress")
                .long("stress")
                .action(ArgAction::SetTrue)
                .help("Enable extended ScaleRescaleStress (E4M3 4..448 + 1/512) and partial/ring-wrap stress contracts"),
        )
        .arg(
            Arg::new("sanitize")
                .long("sanitize")
                .action(ArgAction::SetTrue)
                .help("Enable backend sanitizers (CPU: ASan+UBSan, Metal: MTL_SHADER_VALIDATION=1, CUDA: compute-sanitizer memcheck, Vulkan: VK_LAYER_KHRONOS_validation)"),
        )
        .arg(
            Arg::new("guard_bytes")
                .long("guard-bytes")
                .value_name("BYTES")
                .value_parser(value_parser!(usize))
                .default_value("4096")
                .help("Quiet-NaN (0x7FC0) guard canary tail bytes appended after every GPU buffer"),
        )
        .arg(
            Arg::new("device")
                .long("device")
                .value_name("ORDINAL")
                .value_parser(value_parser!(i32))
                .default_value("0")
                .help("CUDA GPU ordinal when --target cuda is selected"),
        )
        .arg(
            Arg::new("cuda_arch")
                .long("cuda-arch")
                .value_name("ARCH")
                .value_parser(value_parser!(TargetArch))
                .default_value("cuda-sm120a")
                .help("CUDA target architecture (cuda-sm120a or cuda-sm89)"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured JSON VerifyReport instead of a summary table"),
        )
        .arg(
            Arg::new("files")
                .value_name("FILE.lam")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .num_args(0..)
                .help("Optional .lam file(s) to additionally parse & verify with the static SMEM barrier-epoch race checker"),
        )
}

/// Resolves `VerifyTarget::Auto` without initializing Metal prematurely (so
/// `MTL_SHADER_VALIDATION=1` can be injected via clean re-exec before `MTLCreateSystemDefaultDevice`).
fn resolve_target_for_sanitizer(target: VerifyTarget) -> VerifyTarget {
    if target != VerifyTarget::Auto {
        return target;
    }
    if cfg!(target_os = "macos") {
        VerifyTarget::Metal
    } else if CudaRuntime::is_available() {
        VerifyTarget::Cuda
    } else if VulkanRuntime::is_available() {
        VerifyTarget::Vulkan
    } else {
        VerifyTarget::Cpu
    }
}

/// Queries the host C++ compiler for its shared ASan runtime path (`libclang_rt.asan_osx_dynamic.dylib`
/// on macOS, `libasan.so` on Linux) so `dlopen` of an ASan-instrumented kernel library works cleanly.
fn resolve_asan_runtime_path() -> anyhow::Result<PathBuf> {
    let (compiler, lib_name) = if cfg!(target_os = "macos") {
        ("clang++", "libclang_rt.asan_osx_dynamic.dylib")
    } else {
        ("g++", "libasan.so")
    };
    let out = ProcessCommand::new(compiler)
        .arg(format!("--print-file-name={lib_name}"))
        .output()
        .with_context(|| format!("failed to query `{compiler} --print-file-name={lib_name}`"))?;
    ensure!(
        out.status.success(),
        "{compiler} --print-file-name={lib_name} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let raw = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    let path = PathBuf::from(&raw);
    ensure!(
        path.is_file(),
        "could not locate ASan shared runtime `{lib_name}` (compiler returned `{raw}`)"
    );
    Ok(path)
}

/// If the current process does not yet have the requested backend sanitizer active in its
/// startup environment, re-execs the current `laminar` binary with the appropriate sanitizer
/// wrapper/environment and returns `Ok(true)` once the child exits cleanly.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches clean sanitizer startup re-exec across CPU (ASan/UBSan), Metal, CUDA, and Vulkan."
)]
fn maybe_reexec_under_sanitizer(target: VerifyTarget) -> anyhow::Result<bool> {
    // Explicit recursion sentinel: macOS ASan's own initializer strips itself from
    // `DYLD_INSERT_LIBRARIES` after dyld loads it, so checking `DYLD_INSERT_LIBRARIES` alone
    // would loop forever!
    if std::env::var("LAMINAR_SANITIZER_REEXEC").as_deref() == Ok("1") {
        return Ok(false);
    }

    let exe = std::env::current_exe().context("resolving current laminar executable path")?;
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();

    match target {
        VerifyTarget::Cpu => {
            let preload_var = if cfg!(target_os = "macos") {
                "DYLD_INSERT_LIBRARIES"
            } else {
                "LD_PRELOAD"
            };
            let current = std::env::var(preload_var).unwrap_or_default();
            if current.contains("asan") {
                return Ok(false);
            }
            let asan_path = resolve_asan_runtime_path()?;
            let asan_str = asan_path.to_string_lossy();
            let merged = if current.is_empty() {
                asan_str.into_owned()
            } else {
                format!("{asan_str}:{current}")
            };
            let status = ProcessCommand::new(&exe)
                .args(&args)
                .env(preload_var, merged)
                .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
                .env("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
                .env("LAMINAR_SANITIZER_REEXEC", "1")
                .status()
                .with_context(|| format!("re-exec `{}` under ASan/UBSan", exe.display()))?;
            ensure!(
                status.success(),
                "CPU ASan/UBSan verification failed (exit status: {status})"
            );
            Ok(true)
        }
        VerifyTarget::Metal | VerifyTarget::Metal3 => {
            if std::env::var("MTL_SHADER_VALIDATION").as_deref() == Ok("1") {
                return Ok(false);
            }
            let status = ProcessCommand::new(&exe)
                .args(&args)
                .env("MTL_SHADER_VALIDATION", "1")
                .env("LAMINAR_SANITIZER_REEXEC", "1")
                .status()
                .with_context(|| {
                    format!("re-exec `{}` with MTL_SHADER_VALIDATION=1", exe.display())
                })?;
            ensure!(
                status.success(),
                "Metal Shader Validation verification failed (exit status: {status})"
            );
            Ok(true)
        }
        VerifyTarget::Cuda => {
            let probe = ProcessCommand::new("compute-sanitizer")
                .arg("--version")
                .output();
            ensure!(
                probe.as_ref().is_ok_and(|o| o.status.success()),
                "`--target cuda --sanitize` requires NVIDIA `compute-sanitizer` on PATH (invoke on a CUDA host with CUDA Toolkit installed)"
            );
            let status = ProcessCommand::new("compute-sanitizer")
                .args(["--tool", "memcheck", "--error-exitcode", "1"])
                .arg(&exe)
                .args(&args)
                .env("LAMINAR_SANITIZER_REEXEC", "1")
                .status()
                .context("invoking `compute-sanitizer --tool memcheck`")?;
            ensure!(
                status.success(),
                "CUDA compute-sanitizer memcheck verification failed (exit status: {status})"
            );
            Ok(true)
        }
        VerifyTarget::Vulkan => {
            let current = std::env::var("VK_INSTANCE_LAYERS").unwrap_or_default();
            if current.contains("VK_LAYER_KHRONOS_validation") {
                return Ok(false);
            }
            let status = ProcessCommand::new(&exe)
                .args(&args)
                .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
                .env("VK_LOADER_LAYERS_ENABLE", "VK_LAYER_KHRONOS_validation")
                .env("LAMINAR_SANITIZER_REEXEC", "1")
                .status()
                .with_context(|| {
                    format!(
                        "re-exec `{}` with VK_LAYER_KHRONOS_validation",
                        exe.display()
                    )
                })?;
            ensure!(
                status.success(),
                "Vulkan Khronos validation verification failed (exit status: {status})"
            );
            Ok(true)
        }
        VerifyTarget::Auto | VerifyTarget::CpuRust => Ok(false),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Direct CLI flag pass-through into VerifyConfig."
)]
pub(crate) fn run_verify(
    target_str: &str,
    suite_str: &str,
    stress: bool,
    sanitize: bool,
    guard_bytes: usize,
    device: i32,
    cuda_arch: TargetArch,
    json: bool,
    lam_files: Vec<PathBuf>,
) -> anyhow::Result<()> {
    let target = VerifyTarget::parse(target_str)?;
    let suite = VerifySuiteFilter::parse(suite_str)?;

    if sanitize {
        let resolved = resolve_target_for_sanitizer(target);
        if maybe_reexec_under_sanitizer(resolved)? {
            return Ok(());
        }
    }

    let cfg = VerifyConfig {
        target,
        suite,
        stress,
        sanitize,
        guard_canary_bytes: guard_bytes.max(64).max(if guard_bytes == 0 {
            DEFAULT_GUARD_CANARY_BYTES
        } else {
            guard_bytes
        }),
        device_ordinal: device,
        cuda_arch,
        lam_files,
    };

    let report = verify_canonical_contracts(&cfg)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.format_table());
    }
    if !report.passed {
        bail!(
            "{}/{} verification contracts FAILED on {} ({})",
            report.failed_count,
            report.total,
            report.target,
            report.device_name
        );
    }
    Ok(())
}
