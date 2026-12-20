//! Live in-process C++20 CPU SIMD kernel compiler & loader (`clang++`/`g++` -> cached `.dylib`/`.so`).

use std::{ffi::c_void, fs, path::PathBuf, process::Command};

use anyhow::{Context as _, bail};
use laminar_core::dsl::{EmittedKernelSource, KernelProgram, TargetArch};

use crate::{cache::KernelCache, dynlib::DynLib};

/// Loaded shared library holding one or more compiled C++20 CPU SIMD kernels.
pub struct CompiledCpuKernel {
    lib: DynLib,
    entry_symbol: String,
    artifact_path: PathBuf,
}

impl CompiledCpuKernel {
    /// Returns the resolved C function pointer for the entry symbol.
    pub fn symbol_ptr(&self) -> anyhow::Result<*mut c_void> {
        self.lib.symbol(&self.entry_symbol)
    }

    /// Resolves any secondary helper symbol inside the compiled shared object.
    pub fn lookup(&self, name: &str) -> anyhow::Result<*mut c_void> {
        self.lib.symbol(name)
    }

    /// Returns the cached shared library path on disk.
    #[must_use]
    pub fn artifact_path(&self) -> &PathBuf {
        &self.artifact_path
    }
}

/// Compiles and loads C++20 CPU SIMD kernels (`NEON`, `AVX-512`, `AVX2`) with disk caching.
#[derive(Debug, Clone)]
pub struct CpuSimdRuntime {
    cache: KernelCache,
    arch: TargetArch,
    sanitize: bool,
}

impl CpuSimdRuntime {
    /// Creates a CPU SIMD runtime targeting the host CPU architecture (`CpuNeon` on ARM64, `CpuAvx2` on x86_64).
    #[must_use]
    pub fn detect_local(cache: KernelCache) -> Self {
        let arch = if cfg!(target_arch = "aarch64") {
            TargetArch::CpuNeon
        } else {
            TargetArch::CpuAvx2
        };
        Self {
            cache,
            arch,
            sanitize: false,
        }
    }

    /// Creates a CPU SIMD runtime targeting an explicit [`TargetArch`].
    #[must_use]
    pub const fn with_arch(cache: KernelCache, arch: TargetArch) -> Self {
        Self {
            cache,
            arch,
            sanitize: false,
        }
    }

    /// Enables or disables AddressSanitizer + UndefinedBehaviorSanitizer instrumentation
    /// (`-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all`).
    #[must_use]
    pub const fn with_sanitize(mut self, sanitize: bool) -> Self {
        self.sanitize = sanitize;
        self
    }

    /// Emits, compiles (with disk caching), and loads `program` in-process.
    pub fn compile_and_load(&self, program: &KernelProgram) -> anyhow::Result<CompiledCpuKernel> {
        let emitted = program.emit(self.arch)?;
        self.compile_emitted(&emitted)
    }

    /// Compiles (with content-addressed disk caching) and loads an already-emitted C++20
    /// [`EmittedKernelSource`] in-process.
    pub fn compile_emitted(
        &self,
        emitted: &EmittedKernelSource,
    ) -> anyhow::Result<CompiledCpuKernel> {
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let arch_tag = match self.arch {
            TargetArch::CpuNeon => "cpu_neon",
            TargetArch::CpuAvx512 => "cpu_avx512",
            _ => "cpu_avx2",
        };
        // Include compile flags and sanitizer mode in the cache key so ISA/OpenMP/ASan changes
        // never alias stale objects.
        let mut cache_key = String::with_capacity(emitted.source.len() + 160);
        cache_key.push_str("// flags: ");
        for flag in &emitted.compile_flags {
            cache_key.push_str(flag);
            cache_key.push(' ');
        }
        if self.sanitize {
            cache_key.push_str("\n// sanitize: asan+ubsan");
        }
        cache_key.push('\n');
        cache_key.push_str(&emitted.source);
        let lib_path = self.cache.artifact_path(arch_tag, &cache_key, ext);
        if !lib_path.is_file() {
            let compiler = if cfg!(target_os = "macos") {
                "clang++"
            } else {
                "g++"
            };
            let pid = std::process::id();
            let cpp_tmp = lib_path.with_extension(format!("tmp.{pid}.cpp"));
            let out_tmp = lib_path.with_extension(format!("tmp.{pid}.{ext}"));
            fs::write(&cpp_tmp, &emitted.source)?;
            let mut cmd = Command::new(compiler);
            if self.sanitize {
                cmd.args([
                    "-std=c++20",
                    "-O2",
                    "-g",
                    "-shared",
                    "-fPIC",
                    "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer",
                    "-fno-sanitize-recover=all",
                ]);
            } else {
                cmd.args(["-std=c++20", "-O3", "-shared", "-fPIC"]);
            }
            let mut has_march_or_mcpu = false;
            for flag in &emitted.compile_flags {
                if flag.starts_with("-march=") || flag.starts_with("-mcpu=") {
                    has_march_or_mcpu = true;
                }
                if flag != "-std=c++20" && flag != "-O3" {
                    cmd.arg(flag);
                }
            }
            // Enable host SIMD extensions (e.g., AVX-VNNI on Raptor Lake-P, Apple Silicon / Grace ARM64 NEON)
            // when compiling for the local machine without an explicit -march/-mcpu override.
            if !has_march_or_mcpu {
                if cfg!(all(
                    any(target_os = "macos", target_os = "linux"),
                    target_arch = "aarch64"
                )) && self.arch == TargetArch::CpuNeon
                {
                    cmd.arg("-mcpu=native");
                } else if cfg!(all(target_os = "linux", target_arch = "x86_64"))
                    && self.arch == TargetArch::CpuAvx2
                {
                    cmd.arg("-march=native");
                }
            }
            cmd.arg("-o").arg(&out_tmp).arg(&cpp_tmp);
            let output = cmd
                .output()
                .with_context(|| format!("failed to invoke {compiler}"))?;
            let _ = fs::remove_file(&cpp_tmp);
            if !output.status.success() {
                let _ = fs::remove_file(&out_tmp);
                bail!(
                    "{compiler} failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            fs::rename(&out_tmp, &lib_path)?;
        }
        let lib = DynLib::open_path(&lib_path)?;
        Ok(CompiledCpuKernel {
            lib,
            entry_symbol: emitted.entry_symbol.clone(),
            artifact_path: lib_path,
        })
    }
}
