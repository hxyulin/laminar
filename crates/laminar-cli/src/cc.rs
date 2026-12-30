//! Compile C through the same pinned Keel libraries as the CPU backend.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, FromArgMatches};
use keel_codegen::x86_features::{self, Features};
use keel_ir::Target;

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Kernel {
    Core,
    Vdso,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "Clap models mutually exclusive output flags as booleans"
)]
#[derive(Args)]
struct Options {
    /// C source, preprocessed C (.i), or an object to link
    #[arg(required = true, value_name = "INPUT")]
    inputs: Vec<PathBuf>,
    /// Write an object without linking
    #[arg(short = 'c', group = "mode")]
    object: bool,
    /// Show preprocessed C
    #[arg(short = 'E', group = "mode")]
    preprocess: bool,
    /// Show the Keel IR for this translation unit
    #[arg(long, group = "mode")]
    emit_ir: bool,
    /// Output path (defaults to a.out, INPUT.o or standard output)
    #[arg(short = 'o', value_name = "PATH")]
    output: Option<PathBuf>,
    /// Target triple for object or text output
    #[arg(long)]
    target: Option<String>,
    /// Use the minimal Linux 6.12 x86-64 kernel profile
    #[arg(long, requires = "mode", num_args = 0..=1, require_equals = true, default_missing_value = "core")]
    linux_kernel: Option<Kernel>,
    /// Disable hosted library builtins and define __STDC_HOSTED__ as zero
    #[arg(long, requires = "mode")]
    freestanding: bool,
    /// Search this directory for headers
    #[arg(short = 'I', value_name = "DIR")]
    includes: Vec<PathBuf>,
    /// Include this header before the source
    #[arg(long = "include", value_name = "HEADER")]
    forced: Vec<PathBuf>,
    /// Replace a path prefix in file-name macros
    #[arg(long, value_name = "OLD=NEW")]
    macro_prefix_map: Vec<String>,
    /// Define a preprocessor macro
    #[arg(short = 'D', value_name = "NAME[=VALUE]")]
    defines: Vec<String>,
    /// Link a native library, for example -lm
    #[arg(short = 'l', value_name = "NAME", conflicts_with = "mode")]
    libraries: Vec<String>,
    /// Use this SDK or target filesystem for system headers
    #[arg(long)]
    sysroot: Option<PathBuf>,
}

pub fn command() -> clap::Command {
    Options::augment_args(
        clap::Command::new("cc").about("Compile C with Keel and link native programs"),
    )
}

pub fn run(matches: &clap::ArgMatches) -> Result<()> {
    let options = Options::from_arg_matches(matches)?;
    let target = match options.target.as_deref() {
        Some(name) => Target::from_triple(name)
            .filter(|t| Target::NATIVE.contains(t))
            .with_context(|| format!("unsupported C target '{name}'"))?,
        None if options.linux_kernel.is_some() => Target::X86_64LinuxGnu,
        None => Target::host().context("unknown C host, specify --target")?,
    };
    let link = !(options.object || options.preprocess || options.emit_ir);
    ensure!(
        link || options.inputs.len() == 1,
        "choose one input for unlinked output"
    );
    ensure!(
        !link || Some(target) == Target::host(),
        "cross-target linking is unsupported, use -c"
    );
    if options.linux_kernel.is_some() {
        ensure!(
            target == Target::X86_64LinuxGnu,
            "--linux-kernel requires the x86-64 Linux target"
        );
    }
    let output = options.output.clone().or_else(|| {
        if link {
            Some(PathBuf::from("a.out"))
        } else if options.object {
            options.inputs[0]
                .file_name()
                .map(|p| Path::new(p).with_extension("o"))
        } else {
            None
        }
    });
    if let Some(path) = &output
        && let Ok(dest) = path.canonicalize()
    {
        ensure!(
            !options
                .inputs
                .iter()
                .any(|p| p.canonicalize().is_ok_and(|src| src == dest)),
            "refusing to overwrite an input"
        );
    }
    if link {
        return options.link(target, output.as_deref().context("missing output")?);
    }
    let bytes = options.compile(&options.inputs[0], target)?;
    if let Some(path) = output {
        let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
        file.write_all(&bytes)?;
        file.persist(&path)
            .with_context(|| format!("writing {}", path.display()))?;
    } else {
        std::io::stdout().lock().write_all(&bytes)?;
    }
    Ok(())
}

impl Options {
    fn link(&self, target: Target, output: &Path) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut linker = Command::new("cc");
        for (index, path) in self.inputs.iter().enumerate() {
            if path.extension().is_some_and(|s| s == "o") {
                linker.arg(path.canonicalize()?);
            } else {
                let object = dir.path().join(format!("{index}.o"));
                fs::write(&object, self.compile(path, target)?)?;
                linker.arg(object);
            }
        }
        for name in &self.libraries {
            linker.arg(format!("-l{name}"));
        }
        if let Some(root) = &self.sysroot {
            let mut arg = std::ffi::OsString::from("--sysroot=");
            arg.push(root);
            linker.arg(arg);
        }
        // Publish only a successful link, even if an input aliases the output.
        let staging = tempfile::tempdir_in(output.parent().unwrap_or(Path::new(".")))?;
        let executable = staging.path().join("program");
        let result = linker
            .arg("-o")
            .arg(&executable)
            .status()
            .context("starting the native cc linker driver")?;
        ensure!(result.success(), "native link failed ({result})");
        fs::rename(executable, output).with_context(|| format!("writing {}", output.display()))
    }

    fn compile(&self, path: &Path, target: Target) -> Result<Vec<u8>> {
        let name = path.to_str().context("C input path must be UTF-8")?;
        let source = fs::read_to_string(path).with_context(|| format!("reading {name}"))?;
        let features = if self.linux_kernel.is_some() {
            // Keel suite/integration/linux-kernel/kernel-audit-policy.json, C list.
            Features::parse("+popcnt,+rdrand,+rdtscp,+xsave,+clflush,+fsgsbase,+prefetchw,+invpcid,+rdseed,+cx16,+waitpkg")
                .map_err(anyhow::Error::msg)?
        } else {
            Features::default()
        };
        let character_types = if self.linux_kernel.is_some() {
            keel_c::CharacterTypes {
                plain_char_signed: Some(false),
                short_wchar: true,
            }
        } else {
            keel_c::CharacterTypes::default()
        };
        let text = match path.extension().and_then(|s| s.to_str()) {
            Some("c") => {
                let dialect = keel_c::PreprocessDialect {
                    character_types,
                    no_standard_includes: self.linux_kernel.is_some(),
                    gnu11: self.linux_kernel.is_some(),
                    forced_includes: self.forced.clone(),
                    macro_prefix_maps: self
                        .macro_prefix_map
                        .iter()
                        .map(|pair| {
                            let (from, to) = pair
                                .split_once('=')
                                .context("expected --macro-prefix-map OLD=NEW")?;
                            Ok((from.to_owned(), to.to_owned()))
                        })
                        .collect::<Result<_>>()?,
                    ..Default::default()
                };
                keel_c::preprocess_with_artifacts(
                    &source,
                    name,
                    &self.preprocessing(target, features)?,
                    &dialect,
                    None,
                    false,
                )?
                .0
            }
            Some("i") => source,
            _ => bail!("{name}: expected .c or preprocessed .i input"),
        };
        if self.preprocess {
            return Ok(text.into_bytes());
        }
        let opts = keel_c::Options {
            target,
            x86_features: self.linux_kernel.is_none().then_some(features),
            x86_baseline: Some(features),
            ..Default::default()
        };
        let kernel = self.linux_kernel.is_some();
        let mut module = keel_c::compile_with_language(
            &text,
            name,
            opts,
            if kernel {
                keel_c::FunctionBinding::NoSemanticInterposition
            } else {
                keel_c::FunctionBinding::SemanticInterposition
            },
            if self.freestanding {
                keel_c::LibraryBuiltins::disabled()
            } else {
                keel_c::LibraryBuiltins::hosted()
            },
            keel_c::LanguageOptions {
                character_types,
                preserve_memory_faults: kernel,
                zero_auto_vars: kernel,
                ..Default::default()
            },
        )?;
        if kernel {
            kernel_optimize(&mut module, features, self.freestanding)?;
        }
        if self.emit_ir {
            return Ok(module.to_string().into_bytes());
        }
        emit_object(&module, target, features, self.linux_kernel)
            .with_context(|| format!("generating {name}"))
    }

    fn preprocessing(
        &self,
        target: Target,
        features: Features,
    ) -> Result<keel_c::PreprocessOptions> {
        let mut sysroot = self.sysroot.clone();
        if sysroot.is_none()
            && target == Target::Aarch64AppleDarwin
            && Target::host() == Some(target)
        {
            let sdk = Command::new("xcrun")
                .args(["--sdk", "macosx", "--show-sdk-path"])
                .output()?;
            ensure!(
                sdk.status.success(),
                "could not locate macOS SDK, pass --sysroot"
            );
            sysroot = Some(PathBuf::from(std::str::from_utf8(&sdk.stdout)?.trim()));
        }
        let mut defines = Vec::new();
        if self.freestanding {
            defines.push(("__STDC_HOSTED__".to_owned(), Some("0".to_owned())));
        }
        if let Some(profile) = self.linux_kernel {
            defines.push(("__OPTIMIZE__".to_owned(), Some("1".to_owned())));
            if profile == Kernel::Vdso {
                for key in ["__pic__", "__PIC__"] {
                    defines.push((key.to_owned(), Some("2".to_owned())));
                }
            } else {
                defines.push(("__OPTIMIZE_SIZE__".to_owned(), Some("1".to_owned())));
            }
        }
        defines.extend(self.defines.iter().map(|s| {
            let (key, value) = s.split_once('=').unwrap_or((s, "1"));
            (key.to_owned(), Some(value.to_owned()))
        }));
        Ok(keel_c::PreprocessOptions {
            target,
            sysroot,
            defines,
            x86_baseline: Some(features),
            include_dirs: self.includes.clone(),
            ..Default::default()
        })
    }
}

fn kernel_optimize(
    module: &mut keel_ir::Module,
    features: Features,
    freestanding: bool,
) -> Result<()> {
    for function in &mut module.functions {
        let attrs = &mut function.attrs;
        attrs.x86_no_sse = true;
        attrs.x86_no_x87 = true;
        attrs.x86_skip_rax_setup = true;
        attrs.frame_pointer = true;
        attrs.no_sibling_calls = true;
        attrs.conserve_stack = true;
    }
    module.sync_function_attrs();
    let selector = x86_features::FeatureSelector {
        inner: &keel_codegen::SelectionTier::Full,
        features,
    };
    let capabilities = x86_features::vector_capabilities(Target::X86_64LinuxGnu, &selector)
        .map_err(anyhow::Error::msg)?;
    let mut context =
        keel_opt::OptimizationContext::new(keel_opt::VectorTarget::X86Sse2, capabilities);
    // Early boot cannot assume that the FPU is active.
    context.scalar_memory_expansion = true;
    context.disable_memset_idiom = freestanding;
    // Full optimization removes unreachable calls to disabled kernel features.
    // The size-only pipeline leaves undefined symbols in mm/memory.c.
    keel_opt::Pipeline::named(keel_opt::OptimizationTier::Full.pipeline())?
        .context(context)
        .run(module)?;

    Ok(())
}

fn emit_object(
    module: &keel_ir::Module,
    target: Target,
    features: Features,
    kernel: Option<Kernel>,
) -> Result<Vec<u8>> {
    use keel_codegen::regalloc::{AllocationTier, CallSiteAllocator};
    let mut emission = keel_codegen::EmissionOptions::default();
    let mut tier = keel_codegen::SelectionTier::Covers;
    if let Some(profile) = kernel {
        tier = keel_codegen::SelectionTier::Full;
        emission.goal = keel_codegen::CodegenGoal::Size;
        if profile == Kernel::Core {
            emission.unwind_tables = keel_codegen::UnwindTables::RequiredOnly;
            emission.x86_code_model = Some(keel_codegen::x86_64::CodeModel::Kernel);
        } else {
            emission.shared_library = true;
        }
        emission.x86_stack_alignment = Some(keel_codegen::x86_64::StackAlignment::Align8);
    }
    let selector = x86_features::FeatureSelector {
        inner: &tier,
        features,
    };
    let compact = CallSiteAllocator {
        base: AllocationTier::Compact,
    };
    let pipeline = keel_codegen::CodegenPipeline {
        selector: &selector,
        allocator: if kernel.is_some() {
            &compact
        } else {
            &AllocationTier::Full
        },
    };
    let request = keel_codegen::Request::new(target, pipeline).emission(emission);
    let encoding = if target == Target::X86_64LinuxGnu {
        x86_features::module_features(module, features)?
    } else {
        features
    };
    let mut assembler = keel_asm::ObjectAssembler::with_features(
        target,
        keel_asm::TargetFeatures::default(),
        encoding,
    )?;
    request.program_chunks(module, &mut |chunk| {
        assembler
            .push_with_binary_inputs(chunk, &mut |name| fs::read(name).map_err(|e| e.to_string()));
    })?;
    Ok(assembler.finish()?)
}
