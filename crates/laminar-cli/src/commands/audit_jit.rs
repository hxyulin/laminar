//! Static PTX+SASS kernel auditing (`audit`) and live CUDA/Metal JIT execution (`jit`).

use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

use anyhow::{Context as _, bail, ensure};
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_core::{
    TargetSpec,
    dsl::{KernelStdlib, TargetArch},
};

use super::{load_program, load_programs_for_inspect, load_recipe_context, stdlib_arg};

#[expect(
    clippy::too_many_lines,
    reason = "Declarative clap CLI specification for `laminar audit` flags and config overrides."
)]
pub(crate) fn audit_command() -> Command {
    Command::new("audit")
        .about("Static PTX/SASS (CUDA) and AMDGPU ELF/ISA (ROCm) auditor for register spills, local-memory ops, register caps, and PDL dataflow safety")
        .arg(
            Arg::new("spec")
                .value_name("PATH_OR_NAME")
                .help("Path to a .lam, .cu, .ptx, .cubin, .hip, .hsaco file, a directory of source files (scanned recursively), or a KernelStdlib program name (optional with --verify-lowered to audit all canonical BlockIr kernels)")
                .required_unless_present("verify_lowered"),
        )
        .arg(
            Arg::new("config")
                .long("config")
                .value_name("JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional JSON audit config specifying struct_fields, address_tables, and global/per-kernel/per-file read_only_params overrides"),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET")
                .default_value("rtx5090")
                .value_parser(value_parser!(TargetSpec))
                .help("TargetSpec preset for compiling .lam / .cu / .hip sources (e.g. rtx5090, rtx4090, rtx3090, rocm-rx9070xt, metal-m5-max)"),
        )
        .arg(
            Arg::new("kernel")
                .long("kernel")
                .value_name("PATTERN")
                .action(ArgAction::Append)
                .help("Filter kernels by exact name, substring, or '*' wildcard (comma-separated or repeatable)"),
        )
        .arg(
            Arg::new("no_cache")
                .long("no-cache")
                .action(ArgAction::SetTrue)
                .help("Bypass the persistent content-addressed audit report cache"),
        )
        .arg(
            Arg::new("jobs")
                .short('j')
                .long("jobs")
                .value_name("N")
                .value_parser(value_parser!(usize))
                .help("Maximum parallel worker threads for multi-kernel audits (default: CPU count, capped at 16)"),
        )
        .arg(
            Arg::new("include")
                .short('I')
                .long("include")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .help("Additional CUDA include search directory for .cu compilation"),
        )
        .arg(
            Arg::new("read_only")
                .long("read-only")
                .value_name("PARAM")
                .action(ArgAction::Append)
                .help("Additional parameter name(s) guaranteed read-only for PDL pre-wait and .CONSTANT checks"),
        )
        .arg(
            Arg::new("max_spills")
                .long("max-spills")
                .value_name("BYTES")
                .default_value("0")
                .value_parser(value_parser!(u32))
                .help("Maximum allowed ptxas spill bytes (spill_stores + spill_loads)"),
        )
        .arg(
            Arg::new("max_stack")
                .long("max-stack")
                .value_name("BYTES")
                .default_value("0")
                .value_parser(value_parser!(u32))
                .help("Maximum allowed local stack frame bytes"),
        )
        .arg(
            Arg::new("max_regs")
                .long("max-regs")
                .value_name("N")
                .value_parser(value_parser!(u32))
                .help("Optional upper bound on allocated 32-bit registers per thread"),
        )
        .arg(
            Arg::new("allow_local_ops")
                .long("allow-local-ops")
                .action(ArgAction::SetTrue)
                .help("Do not reject SASS LDL/STL or PTX .local ops when spill/stack budgets are > 0"),
        )
        .arg(
            Arg::new("strict_abi_frame")
                .long("strict-abi-frame")
                .action(ArgAction::SetTrue)
                .help("Reject even zero-spill (LOCAL:0) CALL-guarded libdevice ABI stack frames"),
        )
        .arg(
            Arg::new("lam_files")
                .long("lam")
                .value_name("LAM_FILE")
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .help("Optional .lam file(s) providing parameter names and ArgRole::ReadOnlyWeight metadata when auditing raw .cubin/.ptx"),
        )
        .arg(
            Arg::new("no_pdl")
                .long("no-pdl")
                .action(ArgAction::SetTrue)
                .help("Skip PDL pre-ACQBULK and non-coherent .CONSTANT dataflow checks"),
        )
        .arg(
            Arg::new("require_pdl_wait")
                .long("require-pdl-wait")
                .action(ArgAction::SetTrue)
                .help("Fail if any audited kernel lacks a griddepcontrol.wait / ACQBULK barrier"),
        )
        .arg(
            Arg::new("verbose")
                .short('v')
                .long("verbose")
                .action(ArgAction::SetTrue)
                .help("Print every pre-wait load and every LDL/STL spill PC address"),
        )
        .arg(
            Arg::new("verify_lowered")
                .long("verify-lowered")
                .action(ArgAction::SetTrue)
                .help("Run post-lowering static source verifier across CUDA/Metal/Vulkan/CPU sources (works offline without nvcc)"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured CombinedAuditReport(s) as JSON"),
        )
        .arg(stdlib_arg())
}

#[expect(
    clippy::too_many_lines,
    reason = "Declarative clap CLI specification for `laminar jit` single-kernel JIT compiler."
)]
pub(crate) fn jit_command() -> Command {
    Command::new("jit")
        .about("Lower and compile a single .lam or stdlib kernel to .cubin (CUDA), .hsaco (ROCm), or .metal (Apple Silicon Metal) and drop it into --out-dir for SIPHON_JIT_DIR / SIPHON_ROCM_JIT_DIR / SIPHON_METAL_JIT_DIR hot-swapping")
        .arg(
            Arg::new("spec")
                .value_name("KERNEL_OR_LAM")
                .help("KernelStdlib/embedded suite program name or path to a .lam kernel file")
                .required(true),
        )
        .arg(
            Arg::new("arch")
                .long("arch")
                .value_name("ARCH")
                .default_value("cuda-sm120a")
                .value_parser(value_parser!(TargetArch))
                .help("Target architecture (cuda-sm75, cuda-sm80, cuda-sm86, cuda-sm89, cuda-sm90a, cuda-sm120a, rocm-gfx1201, metal)"),
        )
        .arg(
            Arg::new("out_dir")
                .long("out-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .required(true)
                .help("Destination directory (e.g. $SIPHON_JIT_DIR, $SIPHON_ROCM_JIT_DIR, or $SIPHON_METAL_JIT_DIR) where <entry_symbol>.cubin, .hsaco/.hip, or .metal is written"),
        )
        .arg(
            Arg::new("kernel")
                .long("kernel")
                .value_name("NAME")
                .help("Select a specific kernel name or #[entry] symbol from a multi-kernel .lam file"),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .value_name("PRESET")
                .help("Optional hardware preset (e.g. rtx5090, rtx4090) for recipe resolution"),
        )
        .arg(
            Arg::new("recipe")
                .long("recipe")
                .value_name("FILE")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .help("Layer machine-specific JSON schedule override recipe file(s)"),
        )
        .arg(
            Arg::new("adapt")
                .long("adapt")
                .action(ArgAction::SetTrue)
                .help("Automatically adapt schedule knobs (PDL, TMA, MMA, SMEM) to --arch (default when schedule targets another arch)"),
        )
        .arg(
            Arg::new("audit")
                .long("audit")
                .action(ArgAction::SetTrue)
                .help("Run PTX + SASS static audit (0 spills, 0 B stack, PDL safety) before writing .cubin to --out-dir"),
        )
        .arg(
            Arg::new("config")
                .long("config")
                .value_name("JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional AuditConfig JSON layered onto --audit"),
        )
        .arg(
            Arg::new("max_regs")
                .long("max-regs")
                .value_name("N")
                .value_parser(value_parser!(u32))
                .help("Optional per-thread register cap passed to ptxas (--maxrregcount) and --audit"),
        )
        .arg(
            Arg::new("include")
                .short('I')
                .long("include")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .help("Additional CUDA include directory"),
        )
        .arg(
            Arg::new("cache_dir")
                .long("cache-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Override KernelCache directory (defaults to $LAMINAR_CACHE_DIR or ~/.cache/laminar)"),
        )
        .arg(
            Arg::new("emit_ptx")
                .long("emit-ptx")
                .action(ArgAction::SetTrue)
                .help("Also write <entry_symbol>.ptx alongside <entry_symbol>.cubin in --out-dir"),
        )
        .arg(
            Arg::new("emit_cu")
                .long("emit-cu")
                .action(ArgAction::SetTrue)
                .help("Also write <entry_symbol>.cu alongside <entry_symbol>.cubin in --out-dir"),
        )
        .arg(
            Arg::new("verbose")
                .short('v')
                .long("verbose")
                .action(ArgAction::SetTrue)
                .help("Print verbose audit diagnostics when --audit is enabled"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured JSON summary"),
        )
        .arg(stdlib_arg())
}

pub(crate) fn audit_single_cu_file(
    cache: &laminar_runtime::KernelCache,
    cu_path: &Path,
    target: &TargetSpec,
    base_includes: &[PathBuf],
    extra_nvcc_flags: &[String],
    file_policy: &laminar_runtime::AuditPolicy,
) -> anyhow::Result<laminar_runtime::CombinedAuditReport> {
    let cu_src = fs::read_to_string(cu_path)
        .with_context(|| format!("failed to read CUDA file {}", cu_path.display()))?;
    let mut inc_dirs = base_includes.to_vec();
    if let Some(parent) = cu_path.parent() {
        inc_dirs.push(parent.to_path_buf());
        let sibling_inc = parent.join("include");
        if sibling_inc.is_dir() {
            inc_dirs.push(sibling_inc);
        }
    }
    let mut flags = extra_nvcc_flags.to_vec();
    let is_sm89 = !target.arch.has_hopper_isa();
    if !flags.iter().any(|f| f.starts_with("-DSIPHON_SM89")) {
        flags.push(format!("-DSIPHON_SM89={}", u8::from(is_sm89)));
    }
    if !flags.iter().any(|f| f.starts_with("-DSIPHON_CLUSTER16")) {
        flags.push(format!(
            "-DSIPHON_CLUSTER16={}",
            u8::from(target.arch.supports_cluster16())
        ));
    }
    let preprocessed =
        laminar_runtime::preprocess_cuda_source(cu_path, target.arch, &inc_dirs, &flags).ok();
    let sig_source = preprocessed.as_deref().unwrap_or(&cu_src);
    let artifacts = laminar_runtime::compile_cuda_jit_pipeline_with_flags(
        cache,
        sig_source,
        target.arch,
        file_policy.max_registers,
        &inc_dirs,
        &flags,
    )
    .or_else(|_| {
        laminar_runtime::compile_cuda_jit_pipeline_with_flags(
            cache,
            &cu_src,
            target.arch,
            file_policy.max_registers,
            &inc_dirs,
            &flags,
        )
    })
    .with_context(|| format!("failed to compile {}", cu_path.display()))?;
    Ok(laminar_runtime::audit_compiled_kernel(
        Some(&artifacts.ptx_source),
        Some(&artifacts.cubin_path),
        Some(sig_source),
        Some(artifacts.ptxas),
        file_policy,
    ))
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Direct CLI handler lowering, compiling, optionally auditing, and atomically writing one .cubin into --out-dir."
)]
pub(crate) fn run_jit(
    stdlib: &KernelStdlib,
    spec: &str,
    arch: TargetArch,
    out_dir: &Path,
    kernel_name: Option<&str>,
    target_preset: Option<&str>,
    recipe_files: &[PathBuf],
    adapt: bool,
    do_audit: bool,
    audit_config: Option<&laminar_runtime::AuditConfig>,
    max_regs: Option<u32>,
    includes: &[PathBuf],
    cache_dir: Option<&Path>,
    emit_ptx: bool,
    emit_cu: bool,
    verbose: bool,
    json: bool,
) -> anyhow::Result<()> {
    ensure!(
        arch.is_cuda() || arch == TargetArch::Metal || arch.is_rocm(),
        "`laminar jit` requires a CUDA or Metal target (or ROCm `rocm-gfx1201`), got `{arch}`"
    );
    let started = std::time::Instant::now();
    let mut program = load_program(stdlib, spec, kernel_name)?;
    if let Some((target, recipes)) = load_recipe_context(arch, target_preset, recipe_files)?
        && let Some(applied_id) = recipes.apply_to_program(&target, &mut program)
    {
        if !json {
            eprintln!("applied recipe `{applied_id}` for target `{}`", target.id);
        }
    } else if adapt
        || (arch.is_cuda() && (!arch.has_hopper_isa() || arch == TargetArch::CudaSm121a))
        || arch == TargetArch::Metal
        || arch.is_rocm()
    {
        program = program.adapted_for(arch);
    }
    program.validate(arch)?;
    let emitted = program.emit(arch)?;

    let cache = match cache_dir {
        Some(dir) => laminar_runtime::KernelCache::new(dir)?,
        None => laminar_runtime::KernelCache::default_dir()?,
    };

    if arch == TargetArch::Metal {
        let mut live_device: Option<String> = None;
        let mut live_stats: Option<laminar_runtime::MetalPipelineStats> = None;
        let mut metal4_mpp = false;
        let mut metal_audit: Option<laminar_runtime::MetalAuditReport> = None;
        let rt_opt = if laminar_runtime::MetalRuntime::is_available(&cache) {
            Some(laminar_runtime::MetalRuntime::new(&cache)?)
        } else {
            None
        };
        if let Some(ref rt) = rt_opt {
            live_device = Some(rt.device_name());
            metal4_mpp = rt.supports_metal4_mpp();
        }
        if do_audit {
            let rep = laminar_runtime::audit_metal_program(&program, rt_opt.as_ref())?;
            live_stats.clone_from(&rep.pipeline_stats);
            if !rep.passed {
                if json {
                    let payload = serde_json::json!({
                        "entry_symbol": emitted.entry_symbol,
                        "program_name": emitted.program_name,
                        "arch": arch.as_str(),
                        "audit": rep,
                        "written": false,
                    });
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                } else {
                    eprintln!(
                        "Metal JIT audit FAILED for `{}`; refusing to write to {}:",
                        emitted.entry_symbol,
                        out_dir.display()
                    );
                    eprint!("{}", rep.format_report(verbose));
                }
                bail!(
                    "laminar jit Metal audit failed for `{}` ({} violation(s))",
                    emitted.entry_symbol,
                    rep.violations.len()
                );
            }
            metal_audit = Some(rep);
        } else if let Some(ref rt) = rt_opt {
            let pipe = rt
                .compile_msl(&emitted.source, &emitted.entry_symbol)
                .with_context(|| {
                    format!(
                        "failed to JIT-compile `{}` on Apple Silicon Metal",
                        emitted.entry_symbol
                    )
                })?;
            live_stats = Some(pipe.stats());
        }
        fs::create_dir_all(out_dir)
            .with_context(|| format!("creating JIT output directory {}", out_dir.display()))?;
        let dst_metal = out_dir.join(format!("{}.metal", emitted.entry_symbol));
        let pid = std::process::id();
        let tmp_metal = out_dir.join(format!(".{}.metal.tmp.{pid}", emitted.entry_symbol));
        fs::write(&tmp_metal, &emitted.source)
            .with_context(|| format!("writing temporary MSL {}", tmp_metal.display()))?;
        fs::rename(&tmp_metal, &dst_metal)
            .with_context(|| format!("installing MSL at {}", dst_metal.display()))?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        if json {
            let payload = serde_json::json!({
                "entry_symbol": emitted.entry_symbol,
                "program_name": emitted.program_name,
                "arch": arch.as_str(),
                "metal_path": dst_metal,
                "device": live_device,
                "metal4_mpp": metal4_mpp,
                "pipeline_stats": live_stats,
                "audit": metal_audit,
                "dynamic_smem_bytes": emitted.dynamic_smem_bytes,
                "launch_block": emitted.launch_block,
                "elapsed_ms": elapsed_ms,
                "written": true,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else if let Some(stats) = live_stats {
            println!(
                "jit ok: {} (metal on {}, metal4_mpp={metal4_mpp}) -> {} [{} bytes, max_tg={}, simd={}, static_tg={}B, {:.1} ms]",
                emitted.entry_symbol,
                live_device.as_deref().unwrap_or("Metal"),
                dst_metal.display(),
                emitted.source.len(),
                stats.max_total_threads_per_threadgroup,
                stats.thread_execution_width,
                stats.static_threadgroup_memory_length,
                elapsed_ms,
            );
            if let Some(rep) = metal_audit
                && verbose
            {
                print!("{}", rep.format_report(true));
            }
        } else {
            println!(
                "jit ok: {} (metal emit-only, no local Metal GPU) -> {} [{} bytes, {:.1} ms]",
                emitted.entry_symbol,
                dst_metal.display(),
                emitted.source.len(),
                elapsed_ms,
            );
        }
        return Ok(());
    }
    if arch.is_rocm() {
        let effective_max_regs = max_regs.or(program.schedule.occupancy.max_registers);
        let extra_flags = audit_config
            .map(|cfg| cfg.extra_nvcc_flags.clone())
            .unwrap_or_default();

        fs::create_dir_all(out_dir)
            .with_context(|| format!("creating JIT output directory {}", out_dir.display()))?;
        let pid = std::process::id();
        let dst_hip = out_dir.join(format!("{}.hip", emitted.entry_symbol));
        let tmp_hip = out_dir.join(format!(".{}.hip.tmp.{pid}", emitted.entry_symbol));
        fs::write(&tmp_hip, &emitted.source)
            .with_context(|| format!("writing temporary HIP source {}", tmp_hip.display()))?;
        fs::rename(&tmp_hip, &dst_hip)
            .with_context(|| format!("installing HIP source at {}", dst_hip.display()))?;

        let artifacts = laminar_runtime::compile_rocm_jit_pipeline(
            &cache,
            &emitted.source,
            arch,
            includes,
            &extra_flags,
        )
        .with_context(|| {
            format!(
                "emitted HIP source to {}, but failed to compile .hsaco for `{}` ({arch})",
                dst_hip.display(),
                emitted.entry_symbol
            )
        })?;

        let mut policy = laminar_runtime::AuditPolicy::default();
        if let Some(cfg) = audit_config {
            cfg.apply_defaults_to_policy(&mut policy);
            policy = cfg.policy_for_file(&policy, None);
        }
        policy.check_pdl = false;
        policy.check_shared_races = false;
        if let Some(r) = effective_max_regs {
            policy.max_registers = Some(r);
        }
        policy
            .read_only_params
            .extend(program.read_only_param_names());

        let audit_out = laminar_runtime::audit_hsaco_file(&artifacts.hsaco_path, &policy, verbose)?;
        if do_audit && !audit_out.report.passed {
            if json {
                let payload = serde_json::json!({
                    "entry_symbol": emitted.entry_symbol,
                    "program_name": emitted.program_name,
                    "arch": arch.as_str(),
                    "hip_path": dst_hip,
                    "compiler": artifacts.compiler,
                    "ptxas": audit_out.ptxas,
                    "rocm_kernels": audit_out.kernels,
                    "audit": audit_out.report,
                    "written": false,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                eprintln!(
                    "ROCm JIT audit FAILED for `{}` ({arch}); refusing to write .hsaco to {}:",
                    emitted.entry_symbol,
                    out_dir.display()
                );
                eprint!("{}", audit_out.report.format_report(verbose));
            }
            bail!(
                "laminar jit ROCm audit failed for `{}` ({} violation(s))",
                emitted.entry_symbol,
                audit_out.report.violations.len()
            );
        }

        let dst_hsaco = out_dir.join(format!("{}.hsaco", emitted.entry_symbol));
        let tmp_hsaco = out_dir.join(format!(".{}.hsaco.tmp.{pid}", emitted.entry_symbol));
        fs::write(&tmp_hsaco, &artifacts.hsaco_bytes)
            .with_context(|| format!("writing temporary hsaco {}", tmp_hsaco.display()))?;
        fs::rename(&tmp_hsaco, &dst_hsaco)
            .with_context(|| format!("installing hsaco at {}", dst_hsaco.display()))?;

        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        if json {
            let payload = serde_json::json!({
                "entry_symbol": emitted.entry_symbol,
                "program_name": emitted.program_name,
                "arch": arch.as_str(),
                "hsaco_path": dst_hsaco,
                "hip_path": dst_hip,
                "cache_hsaco_path": artifacts.hsaco_path,
                "compiler": artifacts.compiler,
                "ptxas": audit_out.ptxas,
                "rocm_kernels": audit_out.kernels,
                "dynamic_smem_bytes": emitted.dynamic_smem_bytes,
                "launch_block": emitted.launch_block,
                "elapsed_ms": elapsed_ms,
                "audit": audit_out.report,
                "written": true,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            println!(
                "jit ok: {} ({arch}) -> {} [{} bytes, {:?}, vgprs={}, lds={}B, stack={}B, spills={}B, hip={}, {:.1} ms]",
                emitted.entry_symbol,
                dst_hsaco.display(),
                artifacts.hsaco_bytes.len(),
                artifacts.compiler,
                audit_out.ptxas.registers,
                audit_out.ptxas.smem_bytes,
                audit_out.ptxas.stack_frame_bytes,
                audit_out.ptxas.spill_stores_bytes + audit_out.ptxas.spill_loads_bytes,
                dst_hip.display(),
                elapsed_ms,
            );
            if do_audit || verbose {
                print!("{}", audit_out.report.format_report(verbose));
            }
        }
        return Ok(());
    }
    let effective_max_regs = max_regs.or(program.schedule.occupancy.max_registers);
    let mut extra_flags = audit_config
        .map(|cfg| cfg.extra_nvcc_flags.clone())
        .unwrap_or_default();
    let is_sm89 = !arch.has_hopper_isa();
    if !extra_flags.iter().any(|f| f.starts_with("-DSIPHON_SM89")) {
        extra_flags.push(format!("-DSIPHON_SM89={}", u8::from(is_sm89)));
    }
    if !extra_flags
        .iter()
        .any(|f| f.starts_with("-DSIPHON_CLUSTER16"))
    {
        extra_flags.push(format!(
            "-DSIPHON_CLUSTER16={}",
            u8::from(arch.supports_cluster16())
        ));
    }

    let artifacts = laminar_runtime::compile_cuda_jit_pipeline_with_flags(
        &cache,
        &emitted.source,
        arch,
        effective_max_regs,
        includes,
        &extra_flags,
    )
    .with_context(|| {
        format!(
            "failed to JIT-compile `{}` for {arch}",
            emitted.entry_symbol
        )
    })?;

    let audit_report = if do_audit {
        let mut policy = laminar_runtime::AuditPolicy::default();
        if let Some(cfg) = audit_config {
            cfg.apply_defaults_to_policy(&mut policy);
            policy = cfg.policy_for_file(&policy, None);
        }
        if let Some(r) = effective_max_regs {
            policy.max_registers = Some(r);
        }
        policy
            .read_only_params
            .extend(program.read_only_param_names());
        let rep = laminar_runtime::audit_compiled_kernel(
            Some(&artifacts.ptx_source),
            Some(&artifacts.cubin_path),
            Some(&emitted.source),
            Some(artifacts.ptxas),
            &policy,
        );
        if !rep.passed {
            if json {
                let payload = serde_json::json!({
                    "entry_symbol": emitted.entry_symbol,
                    "program_name": emitted.program_name,
                    "arch": arch.as_str(),
                    "ptx_compiler": artifacts.ptx_compiler,
                    "ptxas": artifacts.ptxas,
                    "audit": rep,
                    "written": false,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                eprintln!(
                    "JIT audit FAILED for `{}` ({arch}); refusing to write to {}:",
                    emitted.entry_symbol,
                    out_dir.display()
                );
                eprint!("{}", rep.format_report(verbose));
            }
            bail!(
                "laminar jit audit failed for `{}` ({} violation(s))",
                emitted.entry_symbol,
                rep.violations.len()
            );
        }
        Some(rep)
    } else {
        None
    };

    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating JIT output directory {}", out_dir.display()))?;
    let cubin_bytes = fs::read(&artifacts.cubin_path).with_context(|| {
        format!(
            "reading cached cubin from {}",
            artifacts.cubin_path.display()
        )
    })?;
    let dst_cubin = out_dir.join(format!("{}.cubin", emitted.entry_symbol));
    let pid = std::process::id();
    let tmp_cubin = out_dir.join(format!(".{}.cubin.tmp.{pid}", emitted.entry_symbol));
    fs::write(&tmp_cubin, &cubin_bytes)
        .with_context(|| format!("writing temporary cubin {}", tmp_cubin.display()))?;
    fs::rename(&tmp_cubin, &dst_cubin)
        .with_context(|| format!("installing cubin at {}", dst_cubin.display()))?;

    let mut ptx_out: Option<PathBuf> = None;
    if emit_ptx {
        let p = out_dir.join(format!("{}.ptx", emitted.entry_symbol));
        fs::write(&p, &artifacts.ptx_source).with_context(|| format!("writing {}", p.display()))?;
        ptx_out = Some(p);
    }
    let mut cu_out: Option<PathBuf> = None;
    if emit_cu {
        let p = out_dir.join(format!("{}.cu", emitted.entry_symbol));
        fs::write(&p, &emitted.source).with_context(|| format!("writing {}", p.display()))?;
        cu_out = Some(p);
    }

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if json {
        let payload = serde_json::json!({
            "entry_symbol": emitted.entry_symbol,
            "program_name": emitted.program_name,
            "arch": arch.as_str(),
            "cubin_path": dst_cubin,
            "ptx_path": ptx_out,
            "cu_path": cu_out,
            "cache_cubin_path": artifacts.cubin_path,
            "ptx_compiler": artifacts.ptx_compiler,
            "ptxas": artifacts.ptxas,
            "dynamic_smem_bytes": emitted.dynamic_smem_bytes,
            "launch_block": emitted.launch_block,
            "elapsed_ms": elapsed_ms,
            "audit": audit_report,
            "written": true,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!(
            "jit ok: {} ({arch}) -> {} [{} bytes, {:?}, regs={}, smem={}B, stack={}B, spills={}B, {:.1} ms]",
            emitted.entry_symbol,
            dst_cubin.display(),
            cubin_bytes.len(),
            artifacts.ptx_compiler,
            artifacts.ptxas.registers,
            artifacts.ptxas.smem_bytes,
            artifacts.ptxas.stack_frame_bytes,
            artifacts.ptxas.spill_stores_bytes + artifacts.ptxas.spill_loads_bytes,
            elapsed_ms,
        );
        if let Some(rep) = audit_report {
            print!("{}", rep.format_report(verbose));
        }
    }
    Ok(())
}

/// Runs the offline post-lowering static source verifier (`laminar audit --verify-lowered`).
pub(crate) fn run_audit_lowered(
    stdlib: &KernelStdlib,
    spec: Option<&str>,
    kernel_filter: Option<&str>,
    json: bool,
) -> anyhow::Result<()> {
    use laminar_core::dsl::{
        LoweredBackend, LoweredVerificationReport, canonical_core_programs, verify_emitted_kernel,
        verify_lowered_source,
    };

    let mut reports: Vec<LoweredVerificationReport> = Vec::new();
    if let Some(spec) = spec
        && let path = Path::new(spec)
        && path.is_file()
        && let Some(ext) = path.extension().and_then(|e| e.to_str())
        && let Some(backend) = LoweredBackend::from_extension(ext)
    {
        let src = fs::read_to_string(path)
            .with_context(|| format!("failed to read source file {}", path.display()))?;
        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or(spec);
        reports.push(verify_lowered_source(backend, name, &src));
    } else {
        let programs = if let Some(spec) = spec {
            load_programs_for_inspect(stdlib, spec, kernel_filter)?
        } else {
            let mut progs = canonical_core_programs();
            if let Some(wanted) = kernel_filter {
                progs.retain(|p| laminar_core::dsl::kernel_pattern_matches(&p.name, wanted));
                ensure!(
                    !progs.is_empty(),
                    "canonical stdlib: no kernel matched `{wanted}`"
                );
            }
            progs
        };
        let arches = [
            TargetArch::CudaSm120a,
            TargetArch::Metal,
            TargetArch::VulkanCoopMat,
            TargetArch::CpuNeon,
        ];
        for prog in &programs {
            for arch in arches {
                if let Ok(emitted) = prog.adapted_for(arch).emit(arch) {
                    reports.push(verify_emitted_kernel(&emitted));
                }
            }
        }
    }

    let failed: Vec<&LoweredVerificationReport> = reports.iter().filter(|r| !r.passed).collect();
    if json {
        println!("{}", serde_json::to_string_pretty(&reports)?);
    } else {
        for r in &reports {
            if r.passed {
                println!(
                    "PASS [{:?}] {} (0 static hazards)",
                    r.backend, r.kernel_name
                );
            } else {
                println!(
                    "FAIL [{:?}] {} ({} hazard(s))",
                    r.backend,
                    r.kernel_name,
                    r.hazards.len()
                );
                for h in &r.hazards {
                    println!(
                        "  line {} [{:?}]: {} (`{}`)",
                        h.line, h.kind, h.message, h.snippet
                    );
                }
            }
        }
        println!(
            "Summary: {}/{} lowered kernel targets passed post-lowering verification",
            reports.len() - failed.len(),
            reports.len()
        );
    }
    if !failed.is_empty() {
        bail!(
            "post-lowering verification failed on {} target(s)",
            failed.len()
        );
    }
    Ok(())
}

type AuditSlot =
    std::sync::Mutex<Option<anyhow::Result<(String, laminar_runtime::CombinedAuditReport)>>>;

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Direct CLI handler mapping `laminar audit` options onto single-file, directory-scan, and .lam PTX/SASS/ELF auditing with persistent caching and parallel workers."
)]
pub(crate) fn run_audit(
    stdlib: &KernelStdlib,
    spec: &str,
    target: &TargetSpec,
    kernel_filter: Option<&str>,
    includes: &[PathBuf],
    base_policy: &laminar_runtime::AuditPolicy,
    audit_config: Option<&laminar_runtime::AuditConfig>,
    no_cache: bool,
    jobs: Option<usize>,
    verbose: bool,
    json: bool,
) -> anyhow::Result<()> {
    let started = Instant::now();
    let max_workers = jobs
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(4, usize::from)
                .clamp(1, 16)
        })
        .max(1);
    let audit_cache = if no_cache {
        None
    } else {
        Some(laminar_runtime::AuditCache::default_dir()?)
    };
    let cache_hits = AtomicUsize::new(0);
    let cache_misses = AtomicUsize::new(0);

    if target.arch == TargetArch::Metal {
        let programs = load_programs_for_inspect(stdlib, spec, kernel_filter)?;
        let cache = laminar_runtime::KernelCache::default_dir()?;
        let rt = if laminar_runtime::MetalRuntime::is_available(&cache) {
            Some(laminar_runtime::MetalRuntime::new(&cache)?)
        } else {
            None
        };
        let mut metal_reports = Vec::with_capacity(programs.len());
        for prog in &programs {
            metal_reports.push(laminar_runtime::audit_metal_program(prog, rt.as_ref())?);
        }
        let any_failed = metal_reports.iter().any(|r| !r.passed);
        if json {
            println!("{}", serde_json::to_string_pretty(&metal_reports)?);
        } else {
            for (idx, rep) in metal_reports.iter().enumerate() {
                if idx > 0 {
                    println!();
                }
                print!("{}", rep.format_report(verbose));
            }
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            println!(
                "\nAudit summary: {} kernel(s) | metal | {:.1} ms",
                metal_reports.len(),
                elapsed_ms
            );
        }
        if any_failed {
            bail!(
                "Metal audit failed: one or more kernels violated compile, launch, or 32 KiB threadgroup memory policy"
            );
        }
        return Ok(());
    }

    let path = Path::new(spec);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);

    let mut reports: Vec<(String, laminar_runtime::CombinedAuditReport)> = Vec::new();
    let policy_for = |fp: Option<&Path>| {
        audit_config.map_or_else(
            || base_policy.clone(),
            |cfg| cfg.policy_for_file(base_policy, fp),
        )
    };

    if path.is_dir() && target.arch.is_rocm() {
        let mut rocm_files = laminar_runtime::discover_rocm_sources(path, audit_config)?;
        ensure!(
            !rocm_files.is_empty(),
            "no .hip or .hsaco files found under directory {}",
            path.display()
        );
        let mut filter_by_kernel_name = kernel_filter;
        if let Some(kf) = kernel_filter {
            let file_matches: Vec<PathBuf> = rocm_files
                .iter()
                .filter(|p| {
                    laminar_runtime::AuditConfig::matches_file(p, kf)
                        || p.file_stem()
                            .and_then(|s| s.to_str())
                            .is_some_and(|stem| laminar_core::dsl::kernel_pattern_matches(stem, kf))
                })
                .cloned()
                .collect();
            if !file_matches.is_empty() {
                rocm_files = file_matches;
                filter_by_kernel_name = None;
            }
        }
        let cache = laminar_runtime::KernelCache::default_dir()?;
        let mut dir_includes = includes.to_vec();
        dir_includes.push(path.to_path_buf());
        let root_inc = path.join("include");
        if root_inc.is_dir() {
            dir_includes.push(root_inc);
        }
        let extra_flags = audit_config.map_or(&[][..], |cfg| cfg.extra_nvcc_flags.as_slice());

        let n_files = rocm_files.len();
        let workers = max_workers.min(n_files).max(1);
        let next_idx = AtomicUsize::new(0);
        let slot_results: Vec<AuditSlot> =
            (0..n_files).map(|_| std::sync::Mutex::new(None)).collect();

        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_files {
                            break;
                        }
                        let file_path = &rocm_files[idx];
                        let mut file_policy = policy_for(Some(file_path));
                        file_policy.check_pdl = false;
                        file_policy.check_shared_races = false;
                        let label = file_path
                            .strip_prefix(path)
                            .unwrap_or(file_path)
                            .to_string_lossy()
                            .into_owned();
                        let res = if file_path
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("hsaco"))
                        {
                            laminar_runtime::audit_hsaco_file(file_path, &file_policy, verbose)
                                .map(|out| (label, out.report))
                        } else {
                            fs::read_to_string(file_path)
                                .with_context(|| {
                                    format!("failed to read HIP file {}", file_path.display())
                                })
                                .and_then(|hip_src| {
                                    laminar_runtime::audit_rocm_hip_source(
                                        &cache,
                                        &hip_src,
                                        target.arch,
                                        &dir_includes,
                                        extra_flags,
                                        &file_policy,
                                        verbose,
                                    )
                                    .map(|(_, out)| (label, out.report))
                                })
                        };
                        cache_misses.fetch_add(1, Ordering::Relaxed);
                        *slot_results[idx].lock().expect("slot lock") = Some(res);
                    }
                });
            }
        });

        for slot in slot_results {
            let (label, mut rep) = slot
                .into_inner()
                .expect("slot unlock")
                .expect("slot filled")?;
            if let Some(kf) = filter_by_kernel_name {
                rep = rep.filter_kernel(kf);
                if rep.kernel_count() == 0 {
                    continue;
                }
            }
            reports.push((label, rep));
        }
        if let Some(kf) = filter_by_kernel_name {
            ensure!(
                !reports.is_empty(),
                "no audited kernel matched `--kernel {kf}` in {}",
                path.display()
            );
        }
    } else if path.is_dir() {
        let mut cu_files = laminar_runtime::discover_cuda_sources(path, audit_config)?;
        ensure!(
            !cu_files.is_empty(),
            "no .cu files found under directory {}",
            path.display()
        );
        // If `--kernel` matches one or more `.cu` filenames/stems, compile only those files;
        // otherwise compile all discovered `.cu` files and filter kernels by pattern.
        let mut filter_by_kernel_name = kernel_filter;
        if let Some(kf) = kernel_filter {
            let file_matches: Vec<PathBuf> = cu_files
                .iter()
                .filter(|p| {
                    laminar_runtime::AuditConfig::matches_file(p, kf)
                        || p.file_stem()
                            .and_then(|s| s.to_str())
                            .is_some_and(|stem| laminar_core::dsl::kernel_pattern_matches(stem, kf))
                })
                .cloned()
                .collect();
            if !file_matches.is_empty() {
                cu_files = file_matches;
                filter_by_kernel_name = None;
            }
        }
        let cache = laminar_runtime::KernelCache::default_dir()?;
        let mut dir_includes = includes.to_vec();
        dir_includes.push(path.to_path_buf());
        let root_inc = path.join("include");
        if root_inc.is_dir() {
            dir_includes.push(root_inc);
        }
        let extra_nvcc_flags = audit_config.map_or(&[][..], |cfg| cfg.extra_nvcc_flags.as_slice());

        let n_files = cu_files.len();
        let workers = max_workers.min(n_files).max(1);
        let next_idx = AtomicUsize::new(0);
        let slot_results: Vec<AuditSlot> =
            (0..n_files).map(|_| std::sync::Mutex::new(None)).collect();

        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_files {
                            break;
                        }
                        let cu_path = &cu_files[idx];
                        let file_policy = policy_for(Some(cu_path));
                        let label = cu_path
                            .strip_prefix(path)
                            .unwrap_or(cu_path)
                            .to_string_lossy()
                            .into_owned();
                        let res = audit_single_cu_file(
                            &cache,
                            cu_path,
                            target,
                            &dir_includes,
                            extra_nvcc_flags,
                            &file_policy,
                        )
                        .map(|rep| (label, rep));
                        cache_misses.fetch_add(1, Ordering::Relaxed);
                        *slot_results[idx].lock().expect("slot lock") = Some(res);
                    }
                });
            }
        });

        for slot in slot_results {
            let (label, mut rep) = slot
                .into_inner()
                .expect("slot unlock")
                .expect("slot filled")?;
            if let Some(kf) = filter_by_kernel_name {
                rep = rep.filter_kernel(kf);
                if rep.kernel_count() == 0 {
                    continue;
                }
            }
            reports.push((label, rep));
        }
        if let Some(kf) = filter_by_kernel_name {
            ensure!(
                !reports.is_empty(),
                "no audited kernel matched `--kernel {kf}` in {}",
                path.display()
            );
        }
    } else {
        match ext.as_deref() {
            Some("ptx") if path.is_file() => {
                let ptx_src = fs::read_to_string(path)
                    .with_context(|| format!("failed to read PTX file {}", path.display()))?;
                let file_policy = policy_for(Some(path));
                let mut rep = laminar_runtime::audit_compiled_kernel(
                    Some(&ptx_src),
                    None,
                    None,
                    None,
                    &file_policy,
                );
                if let Some(kf) = kernel_filter {
                    rep = rep.filter_kernel(kf);
                    ensure!(
                        rep.kernel_count() > 0,
                        "no kernel matching `{kf}` found in {}",
                        path.display()
                    );
                }
                reports.push((spec.to_owned(), rep));
            }
            Some("cubin") if path.is_file() => {
                let file_policy = policy_for(Some(path));
                let mut rep = laminar_runtime::audit_compiled_kernel(
                    None,
                    Some(path),
                    None,
                    None,
                    &file_policy,
                );
                if let Some(kf) = kernel_filter {
                    rep = rep.filter_kernel(kf);
                    ensure!(
                        rep.kernel_count() > 0,
                        "no kernel matching `{kf}` found in {}",
                        path.display()
                    );
                }
                reports.push((spec.to_owned(), rep));
            }
            Some("hsaco") if path.is_file() => {
                let mut file_policy = policy_for(Some(path));
                file_policy.check_pdl = false;
                file_policy.check_shared_races = false;
                let mut rep =
                    laminar_runtime::audit_hsaco_file(path, &file_policy, verbose)?.report;
                if let Some(kf) = kernel_filter {
                    rep = rep.filter_kernel(kf);
                    ensure!(
                        rep.kernel_count() > 0,
                        "no kernel matching `{kf}` found in {}",
                        path.display()
                    );
                }
                reports.push((spec.to_owned(), rep));
            }
            Some("hip") if path.is_file() => {
                let cache = laminar_runtime::KernelCache::default_dir()?;
                let mut file_policy = policy_for(Some(path));
                file_policy.check_pdl = false;
                file_policy.check_shared_races = false;
                let hip_src = fs::read_to_string(path)
                    .with_context(|| format!("failed to read HIP file {}", path.display()))?;
                let rocm_arch = if target.arch.is_rocm() {
                    target.arch
                } else {
                    TargetArch::RocmGfx1201
                };
                let mut inc_dirs = includes.to_vec();
                if let Some(parent) = path.parent() {
                    inc_dirs.push(parent.to_path_buf());
                    let sibling_inc = parent.join("include");
                    if sibling_inc.is_dir() {
                        inc_dirs.push(sibling_inc);
                    }
                }
                let extra_flags =
                    audit_config.map_or(&[][..], |cfg| cfg.extra_nvcc_flags.as_slice());
                let (_, out) = laminar_runtime::audit_rocm_hip_source(
                    &cache,
                    &hip_src,
                    rocm_arch,
                    &inc_dirs,
                    extra_flags,
                    &file_policy,
                    verbose,
                )?;
                cache_misses.fetch_add(1, Ordering::Relaxed);
                let mut rep = out.report;
                if let Some(kf) = kernel_filter {
                    rep = rep.filter_kernel(kf);
                    ensure!(
                        rep.kernel_count() > 0,
                        "no kernel matching `{kf}` found in {}",
                        path.display()
                    );
                }
                reports.push((spec.to_owned(), rep));
            }
            Some("cu") if path.is_file() => {
                let cache = laminar_runtime::KernelCache::default_dir()?;
                let file_policy = policy_for(Some(path));
                let extra_nvcc_flags =
                    audit_config.map_or(&[][..], |cfg| cfg.extra_nvcc_flags.as_slice());
                let mut rep = audit_single_cu_file(
                    &cache,
                    path,
                    target,
                    includes,
                    extra_nvcc_flags,
                    &file_policy,
                )?;
                cache_misses.fetch_add(1, Ordering::Relaxed);
                if let Some(kf) = kernel_filter {
                    rep = rep.filter_kernel(kf);
                    ensure!(
                        rep.kernel_count() > 0,
                        "no kernel matching `{kf}` found in {}",
                        path.display()
                    );
                }
                reports.push((spec.to_owned(), rep));
            }
            _ => {
                let programs = load_programs_for_inspect(stdlib, spec, kernel_filter)?;
                let cache = laminar_runtime::KernelCache::default_dir()?;
                let extra_nvcc_flags =
                    audit_config.map_or(&[][..], |cfg| cfg.extra_nvcc_flags.as_slice());
                let file_path_opt = path.is_file().then_some(path);
                let n_progs = programs.len();
                let workers = max_workers.min(n_progs).max(1);
                let next_idx = AtomicUsize::new(0);
                let slot_results: Vec<AuditSlot> =
                    (0..n_progs).map(|_| std::sync::Mutex::new(None)).collect();

                std::thread::scope(|s| {
                    for _ in 0..workers {
                        s.spawn(|| {
                            loop {
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= n_progs {
                                    break;
                                }
                                let prog = &programs[idx];
                                let res = (|| -> anyhow::Result<(String, laminar_runtime::CombinedAuditReport)> {
                                    let adapted = prog.adapted_for(target.arch);
                                    let emitted = adapted.emit(target.arch)?;
                                    let mut policy = policy_for(file_path_opt);
                                    policy
                                        .read_only_params
                                        .extend(adapted.read_only_param_names());
                                    if target.arch.is_rocm() {
                                        policy.check_pdl = false;
                                        policy.check_shared_races = false;
                                    }
                                    let eff_max_regs = policy
                                        .max_registers
                                        .or(adapted.schedule.occupancy.max_registers);
                                    let cache_key = audit_cache.as_ref().map(|_| {
                                        laminar_runtime::audit_cache_key(
                                            &emitted.source,
                                            target.arch,
                                            &policy,
                                            eff_max_regs,
                                            extra_nvcc_flags,
                                            None,
                                        )
                                    });
                                    if let (Some(ac), Some(key)) = (&audit_cache, &cache_key)
                                        && let Some(hit) = ac.get(key)
                                    {
                                        cache_hits.fetch_add(1, Ordering::Relaxed);
                                        return Ok((adapted.name, hit));
                                    }
                                    cache_misses.fetch_add(1, Ordering::Relaxed);
                                    let rep = if target.arch.is_rocm() {
                                        let (_, out) = laminar_runtime::audit_rocm_hip_source(
                                            &cache,
                                            &emitted.source,
                                            target.arch,
                                            includes,
                                            extra_nvcc_flags,
                                            &policy,
                                            verbose,
                                        )?;
                                        out.report
                                    } else {
                                        let artifacts = laminar_runtime::compile_cuda_jit_pipeline_with_flags(
                                            &cache,
                                            &emitted.source,
                                            target.arch,
                                            eff_max_regs,
                                            includes,
                                            extra_nvcc_flags,
                                        )?;
                                        laminar_runtime::audit_compiled_kernel(
                                            Some(&artifacts.ptx_source),
                                            Some(&artifacts.cubin_path),
                                            Some(&emitted.source),
                                            Some(artifacts.ptxas),
                                            &policy,
                                        )
                                    };
                                    if let (Some(ac), Some(key)) = (&audit_cache, &cache_key) {
                                        let _ = ac.put(key, &rep);
                                    }
                                    Ok((adapted.name, rep))
                                })();
                                *slot_results[idx].lock().expect("slot lock") = Some(res);
                            }
                        });
                    }
                });

                for slot in slot_results {
                    reports.push(
                        slot.into_inner()
                            .expect("slot unlock")
                            .expect("slot filled")?,
                    );
                }
            }
        }
    }

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let hits = cache_hits.load(Ordering::Relaxed);
    let misses = cache_misses.load(Ordering::Relaxed);
    let passed_n = reports.iter().filter(|(_, r)| r.passed).count();
    let failed_n = reports.len() - passed_n;
    let any_failed = failed_n > 0;
    if json {
        let json_list: Vec<&laminar_runtime::CombinedAuditReport> =
            reports.iter().map(|(_, r)| r).collect();
        println!("{}", serde_json::to_string_pretty(&json_list)?);
    } else {
        for (idx, (label, rep)) in reports.iter().enumerate() {
            if idx > 0 {
                println!();
            }
            println!("Target: {label} ({})", target.arch);
            print!("{}", rep.format_report(verbose));
        }
        println!(
            "\nAudit summary: {}/{} passed ({} failed) | cache: {} hits / {} misses | {:.1} ms (jobs={})",
            passed_n,
            reports.len(),
            failed_n,
            hits,
            misses,
            elapsed_ms,
            max_workers.min(reports.len().max(1)),
        );
    }

    if any_failed {
        bail!("audit failed: one or more kernels violated spill, register, or PDL safety policy");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_hsaco(
        kernel_name: &str,
        vgprs: u32,
        scratch: u32,
        vgpr_spills: u32,
    ) -> Vec<u8> {
        let mut mp = Vec::new();
        // map(1): "amdhsa.kernels" -> array(1) -> map(7)
        mp.push(0x81);
        let k = b"amdhsa.kernels";
        mp.push(0xa0 | (k.len() as u8));
        mp.extend_from_slice(k);
        mp.push(0x91);
        mp.push(0x87);
        for (field, val) in [
            (".name", None),
            (".vgpr_count", Some(vgprs)),
            (".sgpr_count", Some(32)),
            (".group_segment_fixed_size", Some(4096)),
            (".private_segment_fixed_size", Some(scratch)),
            (".vgpr_spill_count", Some(vgpr_spills)),
            (".wavefront_size", Some(32)),
        ] {
            let fb = field.as_bytes();
            mp.push(0xa0 | (fb.len() as u8));
            mp.extend_from_slice(fb);
            if let Some(v) = val {
                if v <= 127 {
                    mp.push(v as u8);
                } else {
                    mp.push(0xcd);
                    mp.extend_from_slice(&(v as u16).to_be_bytes());
                }
            } else {
                let nb = kernel_name.as_bytes();
                mp.push(0xa0 | (nb.len() as u8));
                mp.extend_from_slice(nb);
            }
        }

        let name = b"AMDGPU\0";
        let mut note = Vec::new();
        note.extend_from_slice(&(name.len() as u32).to_le_bytes());
        note.extend_from_slice(&(mp.len() as u32).to_le_bytes());
        note.extend_from_slice(&32u32.to_le_bytes());
        note.extend_from_slice(name);
        while !note.len().is_multiple_of(4) {
            note.push(0);
        }
        note.extend_from_slice(&mp);
        while !note.len().is_multiple_of(4) {
            note.push(0);
        }

        let mut elf = vec![0u8; 64];
        elf[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
        elf[4] = 2;
        elf[5] = 1;
        elf[6] = 1;
        elf[18..20].copy_from_slice(&224u16.to_le_bytes());
        elf[52..54].copy_from_slice(&64u16.to_le_bytes());
        let note_off = 64u64;
        elf.extend_from_slice(&note);
        let sh_off = elf.len() as u64;
        elf[40..48].copy_from_slice(&sh_off.to_le_bytes());
        elf[58..60].copy_from_slice(&64u16.to_le_bytes());
        elf[60..62].copy_from_slice(&1u16.to_le_bytes());
        let mut shdr = vec![0u8; 64];
        shdr[4..8].copy_from_slice(&7u32.to_le_bytes());
        shdr[24..32].copy_from_slice(&note_off.to_le_bytes());
        shdr[32..40].copy_from_slice(&(note.len() as u64).to_le_bytes());
        elf.extend_from_slice(&shdr);
        elf
    }

    #[test]
    fn run_audit_handles_hsaco_files_clean_and_spilled() {
        let dir = tempfile::tempdir().expect("tempdir");
        let clean_path = dir.path().join("clean.hsaco");
        let spilled_path = dir.path().join("spilled.hsaco");
        fs::write(&clean_path, build_minimal_hsaco("rocm_clean_k", 48, 0, 0)).expect("write clean");
        fs::write(
            &spilled_path,
            build_minimal_hsaco("rocm_spill_k", 160, 32, 4),
        )
        .expect("write spilled");

        let stdlib = KernelStdlib::with_builtins();
        let target = TargetSpec::from_preset("rocm-rx9070xt").expect("rocm-rx9070xt");
        let policy = laminar_runtime::AuditPolicy::default();

        run_audit(
            &stdlib,
            clean_path.to_str().expect("utf8"),
            &target,
            Some("rocm_clean_k"),
            &[],
            &policy,
            None,
            true,
            None,
            false,
            true,
        )
        .expect("clean hsaco audit must pass");

        let err = run_audit(
            &stdlib,
            spilled_path.to_str().expect("utf8"),
            &target,
            Some("rocm_spill_k"),
            &[],
            &policy,
            None,
            true,
            None,
            false,
            true,
        )
        .expect_err("spilled hsaco audit must fail");
        assert!(err.to_string().contains("audit failed"));
    }

    #[test]
    fn run_jit_rocm_emits_hip_source_even_without_rocm_toolchain() {
        let dir = tempfile::tempdir().expect("tempdir");
        let m = jit_command()
            .try_get_matches_from([
                "jit",
                "laminar_rmsnorm_bf16",
                "--arch",
                "rocm-gfx1201",
                "--out-dir",
                dir.path().to_str().expect("utf8"),
            ])
            .expect("rocm jit flags should parse");
        assert_eq!(
            m.get_one::<TargetArch>("arch"),
            Some(&TargetArch::RocmGfx1201)
        );

        let stdlib = KernelStdlib::with_builtins();
        let res = run_jit(
            &stdlib,
            "laminar_rmsnorm_bf16",
            TargetArch::RocmGfx1201,
            dir.path(),
            None,
            None,
            &[],
            false,
            false,
            None,
            None,
            &[],
            None,
            false,
            false,
            false,
            true,
        );
        // `.hip` source must always be emitted into `--out-dir` regardless of whether hiprtc/hipcc is installed.
        let hip_path = dir.path().join("laminar_rmsnorm_bf16.hip");
        assert!(
            hip_path.is_file(),
            "expected {} to exist",
            hip_path.display()
        );
        let hip_src = fs::read_to_string(&hip_path).expect("read emitted .hip");
        assert!(hip_src.contains("laminar_rmsnorm_bf16"));

        if let Err(err) = res {
            let msg = format!("{err:#}");
            assert!(
                msg.contains("emitted HIP source") && msg.contains("hip"),
                "expected clear ROCm toolchain error, got: {msg}"
            );
        } else {
            assert!(dir.path().join("laminar_rmsnorm_bf16.hsaco").is_file());
        }
    }
}
