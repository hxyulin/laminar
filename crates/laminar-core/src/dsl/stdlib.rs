//! Self-hosted [`KernelStdlib`] registry parsed directly from `stdlib/*.lam`.
//!
//! All 12 built-in kernels (9 declarative structured operators + 3 multi-backend
//! [`crate::dsl::CustomKernelOp`] kernels with inline PTX/MSL/GLSL/CPU intrinsics) live in
//! `stdlib/*.lam` as the single source of truth, embedded via `include_str!` and parsed with
//! [`crate::lang::parse_lam`]. External directories of `*.lam` files can also be loaded via
//! `LAMINAR_STDLIB_PATH` or [`KernelStdlib::load_dir`], and any registry can be exported as
//! formatted `.lam` files via [`KernelStdlib::export_lam_dir`].

use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use anyhow::{Context as _, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    dsl::spec::{KernelBody, KernelProgram},
    lang::{
        PreludeDef, format_lam, parse_lam_module_with_imports_vfs_unresolved, parse_lam_suite,
        parse_lam_with_file, resolve_lam_preludes,
    },
};

/// Embedded self-hosted `.lam` standard library source files `(filename, source)`.
pub const STDLIB_EMBEDDED_SOURCES: &[(&str, &str)] = &[
    (
        "qwen4_decode.lam",
        include_str!("../../../../stdlib/qwen4_decode.lam"),
    ),
    (
        "blackwell_sm120.lam",
        include_str!("../../../../stdlib/blackwell_sm120.lam"),
    ),
    (
        "portable_quant.lam",
        include_str!("../../../../stdlib/portable_quant.lam"),
    ),
];

/// Extended self-hosted kernel suites embedded from `stdlib/*.lam` (INT8/HINT4XL,
/// Qwen4 hot decode, batch verify, MTP batch, and GDN batch/MTP).
pub const STDLIB_SUITE_SOURCES: &[(&str, &str)] = &[
    (
        "int8_kernels.lam",
        include_str!("../../../../stdlib/int8_kernels.lam"),
    ),
    (
        "hint4_kernels.lam",
        include_str!("../../../../stdlib/hint4_kernels.lam"),
    ),
    (
        "qwen4_hot_decode.lam",
        include_str!("../../../../stdlib/qwen4_hot_decode.lam"),
    ),
    (
        "qwen4_batch_verify.lam",
        include_str!("../../../../stdlib/qwen4_batch_verify.lam"),
    ),
    (
        "qwen4_mtp_batch.lam",
        include_str!("../../../../stdlib/qwen4_mtp_batch.lam"),
    ),
    (
        "qwen4_gdn_batch_mtp.lam",
        include_str!("../../../../stdlib/qwen4_gdn_batch_mtp.lam"),
    ),
    (
        "qwen4_wave3a.lam",
        include_str!("../../../../stdlib/qwen4_wave3a.lam"),
    ),
    (
        "qwen4_misc_vision.lam",
        include_str!("../../../../stdlib/qwen4_misc_vision.lam"),
    ),
    (
        "qwen4_experts.lam",
        include_str!("../../../../stdlib/qwen4_experts.lam"),
    ),
    (
        "qwen4_hc.lam",
        include_str!("../../../../stdlib/qwen4_hc.lam"),
    ),
    (
        "qwen4_moe.lam",
        include_str!("../../../../stdlib/qwen4_moe.lam"),
    ),
    (
        "qwen4_gdn.lam",
        include_str!("../../../../stdlib/qwen4_gdn.lam"),
    ),
    (
        "qwen4_mtp.lam",
        include_str!("../../../../stdlib/qwen4_mtp.lam"),
    ),
    (
        "qwen4_qsa.lam",
        include_str!("../../../../stdlib/qwen4_qsa.lam"),
    ),
    (
        "metal_decode.lam",
        include_str!("../../../../stdlib/metal_decode.lam"),
    ),
    (
        "qwen4_metal.lam",
        include_str!("../../../../stdlib/qwen4_metal.lam"),
    ),
    (
        "tile_descriptors.lam",
        include_str!("../../../../stdlib/tile_descriptors.lam"),
    ),
    (
        "contract_descriptors.lam",
        include_str!("../../../../stdlib/contract_descriptors.lam"),
    ),
    (
        "tiled_gemm_descriptors.lam",
        include_str!("../../../../stdlib/tiled_gemm_descriptors.lam"),
    ),
    (
        "scan_descriptors.lam",
        include_str!("../../../../stdlib/scan_descriptors.lam"),
    ),
    (
        "mistral5.lam",
        include_str!("../../../../stdlib/mistral5.lam"),
    ),
    (
        "core/mod.lam",
        include_str!("../../../../stdlib/core/mod.lam"),
    ),
];

/// Modular canonical stdlib submodules imported by `stdlib/core/mod.lam` via `mod <name>;`.
pub const STDLIB_CORE_SUBMODULE_SOURCES: &[(&str, &str)] = &[
    (
        "core/norm.lam",
        include_str!("../../../../stdlib/core/norm.lam"),
    ),
    (
        "core/activation.lam",
        include_str!("../../../../stdlib/core/activation.lam"),
    ),
    (
        "core/rope.lam",
        include_str!("../../../../stdlib/core/rope.lam"),
    ),
    (
        "core/attention.lam",
        include_str!("../../../../stdlib/core/attention.lam"),
    ),
    (
        "core/linear.lam",
        include_str!("../../../../stdlib/core/linear.lam"),
    ),
    (
        "core/quant.lam",
        include_str!("../../../../stdlib/core/quant.lam"),
    ),
    (
        "core/moe.lam",
        include_str!("../../../../stdlib/core/moe.lam"),
    ),
    (
        "core/ssm.lam",
        include_str!("../../../../stdlib/core/ssm.lam"),
    ),
    (
        "core/residual.lam",
        include_str!("../../../../stdlib/core/residual.lam"),
    ),
    (
        "core/sampling.lam",
        include_str!("../../../../stdlib/core/sampling.lam"),
    ),
    (
        "core/spatial.lam",
        include_str!("../../../../stdlib/core/spatial.lam"),
    ),
];

/// Embedded virtual filesystem lookup across all `stdlib/` `.lam` files and `stdlib/core/*.lam`
/// submodules (accepts both `"core/mod.lam"` and `"stdlib/core/mod.lam"`).
#[must_use]
pub fn embedded_stdlib_vfs_lookup(path: &str) -> Option<&'static str> {
    let key = path.strip_prefix("stdlib/").unwrap_or(path);
    for &(file, src) in STDLIB_CORE_SUBMODULE_SOURCES
        .iter()
        .chain(STDLIB_SUITE_SOURCES.iter())
        .chain(STDLIB_EMBEDDED_SOURCES.iter())
    {
        if file == key {
            return Some(src);
        }
    }
    None
}

/// Canonical names of all 46 unified Mistral 5 (`NemoChonk-Nano-95B-A7B`) Metal + CUDA kernels
/// (38 Mistral 5-specific kernels from `stdlib/mistral5.lam` + 8 canonical `laminar_*` kernels
/// pulled directly from `stdlib/core/{moe,quant}.lam`).
pub const MISTRAL5_KERNEL_NAMES: &[&str] = &[
    "ml5_embed_wide_init",
    "ml5_wide_residual_op",
    "ml5_rmsnorm_bf16",
    "ml5_layernorm_bf16",
    "ml5_gemv_bf16",
    "ml5_gemv_bf16_f32",
    "ml5_gemm_bf16",
    "ml5_gemv_mxfp8",
    "ml5_gemv_mxfp8_f32",
    "ml5_gemm_mxfp8",
    "ml5_gemv_int8",
    "ml5_gemv_int8_f32",
    "ml5_gemm_int8",
    "ml5_gdp_conv1d_silu",
    "ml5_gdp_delta_householder3",
    "ml5_gdp_mamba2_gated_rmsnorm",
    "ml5_dsa_kv_append",
    "ml5_dsa_kv_append_nvfp4",
    "ml5_dsa_idx_k_norm_append",
    "ml5_dsa_indexer_scores",
    "ml5_dsa_indexer_topk",
    "ml5_dsa_mqa_attention",
    "ml5_dsa_mqa_attention_nvfp4",
    "ml5_clamped_relu2_inplace",
    "laminar_moe_router_sigmoid_bias_topk",
    "laminar_moe_mxfp4_w1_act",
    "laminar_moe_mxfp4_w2_combine",
    "laminar_moe_nvfp4_w1_act",
    "laminar_moe_nvfp4_w2_combine",
    "laminar_moe_absvq4d256_w2_combine",
    "ml5_moe_absvq8d16_w1_act",
    "ml5_moe_absvq4096_w1_act",
    "laminar_moe_absvq4096_w2_combine",
    "laminar_fwht256_bf16_to_f32",
    "ml5_moe_absvq4d256_w1_act_rot",
    "ml5_moe_absvq8d16_w2_combine_rot",
    "ml5_moe_absvq256_w1_act_rot",
    "ml5_moe_absvq256_w2_combine_rot",
    "ml5_dsa_idx_k_norm_append_fp8",
    "ml5_dsa_indexer_scores_fp8",
    "ml5_copy_f32",
    "ml5_mtp_embed_concat_norm",
    "ml5_add_rmsnorm_bf16",
    "ml5_dsa_kv_gather_nvfp4",
    "ml5_dsa_idx_k_norm_append_int4",
    "ml5_dsa_indexer_scores_int4",
];

/// Environment variable specifying colon/semicolon-separated directories of external `*.lam`
/// [`KernelProgram`] definitions loaded by [`KernelStdlib::with_env_defaults`].
pub const STDLIB_PATH_ENV: &str = "LAMINAR_STDLIB_PATH";

/// Canonical names of the 3 self-hosted [`crate::dsl::CustomKernelOp`] stdlib kernels.
pub const STDLIB_CUSTOM_NAMES: &[&str] = &[
    "stdlib_q4_g64_affine_gemv",
    "stdlib_flash_decode_splitkv",
    "stdlib_qwen4_experts_down_combine_nvfp4_decode",
];

fn parsed_embedded_programs() -> &'static [KernelProgram] {
    static CACHE: OnceLock<Vec<KernelProgram>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut out = Vec::new();
        for &(file, src) in STDLIB_EMBEDDED_SOURCES {
            let vpath = format!("stdlib/{file}");
            let parsed = parse_lam_with_file(src, &vpath)
                .unwrap_or_else(|err| panic!("embedded {vpath} failed to parse: {err}"));
            out.extend(parsed);
        }
        out
    })
}

fn scan_suite_names_recursive(
    file: &str,
    src: &str,
    idx: usize,
    visited: &mut BTreeSet<String>,
    map: &mut BTreeMap<String, usize>,
) {
    if !visited.insert(file.to_owned()) {
        return;
    }
    let dir = file.rsplit_once('/').map_or("", |(d, _)| d);
    let file_name = file.rsplit_once('/').map_or(file, |(_, f)| f);
    let stem = file_name.strip_suffix(".lam").unwrap_or(file_name);

    let mut has_exports = false;
    for line in src.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("export ") || trimmed.starts_with("for comptime ") {
            has_exports = true;
        }
        if let Some(rest) = trimmed.strip_prefix("kernel ") {
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !ident.is_empty() {
                map.entry(ident).or_insert(idx);
            }
        } else if let Some(rest) = trimmed.strip_prefix("#[entry(\"")
            && let Some(end) = rest.find('"')
        {
            let sym = &rest[..end];
            if !sym.is_empty() {
                map.entry(sym.to_owned()).or_insert(idx);
            }
        } else if let Some(rest) = trimmed.strip_prefix("mod ")
            && let Some(mod_name) = rest.trim().strip_suffix(';')
        {
            let mod_name = mod_name.trim();
            let candidates = if stem == "mod" {
                vec![
                    if dir.is_empty() {
                        format!("{mod_name}.lam")
                    } else {
                        format!("{dir}/{mod_name}.lam")
                    },
                    if dir.is_empty() {
                        format!("{mod_name}/mod.lam")
                    } else {
                        format!("{dir}/{mod_name}/mod.lam")
                    },
                ]
            } else {
                vec![
                    if dir.is_empty() {
                        format!("{stem}/{mod_name}.lam")
                    } else {
                        format!("{dir}/{stem}/{mod_name}.lam")
                    },
                    if dir.is_empty() {
                        format!("{mod_name}.lam")
                    } else {
                        format!("{dir}/{mod_name}.lam")
                    },
                ]
            };
            for cand in candidates {
                if let Some(sub_src) = embedded_stdlib_vfs_lookup(&cand) {
                    scan_suite_names_recursive(&cand, sub_src, idx, visited, map);
                    break;
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("import \"")
            && let Some(end) = rest.find('"')
        {
            let rel = &rest[..end];
            let cand = if dir.is_empty() {
                rel.to_owned()
            } else {
                format!("{dir}/{rel}")
            };
            if let Some(sub_src) = embedded_stdlib_vfs_lookup(&cand) {
                scan_suite_names_recursive(&cand, sub_src, idx, visited, map);
            }
        }
    }
    if has_exports && let Ok(parsed) = crate::lang::parse_lam_module_unresolved(src, Some(file)) {
        for prog in &parsed.kernels {
            map.entry(prog.name.clone()).or_insert(idx);
            if let Some(sym) = &prog.entry_symbol {
                map.entry(sym.clone()).or_insert(idx);
            }
        }
    }
}

/// Fast zero-parse scan indexing every `kernel <name>` and `#[entry("<sym>")]` in
/// [`STDLIB_SUITE_SOURCES`] (recursing into `mod`/`import` submodules in the embedded VFS)
/// to its file index so [`embedded_program`] only parses the single `.lam` root needed for a
/// lookup instead of eagerly parsing all 300+ suite kernels.
fn suite_name_index() -> &'static BTreeMap<String, usize> {
    static INDEX: OnceLock<BTreeMap<String, usize>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut map = BTreeMap::new();
        for (idx, &(file, src)) in STDLIB_SUITE_SOURCES.iter().enumerate() {
            let mut visited = BTreeSet::new();
            scan_suite_names_recursive(file, src, idx, &mut visited, &mut map);
        }
        map
    })
}

/// Fast zero-parse scan indexing every `prelude <backend> <name>` in [`STDLIB_SUITE_SOURCES`]
/// to its defining file indices so cross-file `uses <name>;` references resolve lazily without
/// parsing unrelated suite `.lam` files.
fn suite_prelude_index() -> &'static BTreeMap<String, Vec<usize>> {
    static INDEX: OnceLock<BTreeMap<String, Vec<usize>>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut map: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, &(_file, src)) in STDLIB_SUITE_SOURCES.iter().enumerate() {
            for line in src.lines() {
                let trimmed = line.trim_start();
                if let Some(rest) = trimmed.strip_prefix("prelude ") {
                    let mut parts = rest.split_whitespace();
                    let _backend = parts.next();
                    if let Some(raw_name) = parts.next() {
                        let name: String = raw_name
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        if !name.is_empty() {
                            let owners = map.entry(name).or_default();
                            if !owners.contains(&idx) {
                                owners.push(idx);
                            }
                        }
                    }
                }
            }
        }
        map
    })
}

fn parsed_suite_preludes(file_idx: usize) -> &'static [PreludeDef] {
    static PRELUDE_CACHES: OnceLock<Vec<OnceLock<Vec<PreludeDef>>>> = OnceLock::new();
    let caches = PRELUDE_CACHES.get_or_init(|| {
        (0..STDLIB_SUITE_SOURCES.len())
            .map(|_| OnceLock::new())
            .collect()
    });
    caches[file_idx].get_or_init(|| {
        let (file, _src) = STDLIB_SUITE_SOURCES[file_idx];
        let vpath = format!("stdlib/{file}");
        parse_lam_module_with_imports_vfs_unresolved(&vpath, embedded_stdlib_vfs_lookup)
            .unwrap_or_else(|err| panic!("embedded {vpath} failed to parse: {err}"))
            .preludes
    })
}

fn parsed_suite_file(file_idx: usize) -> &'static [KernelProgram] {
    static FILE_CACHES: OnceLock<Vec<OnceLock<Vec<KernelProgram>>>> = OnceLock::new();
    let caches = FILE_CACHES.get_or_init(|| {
        (0..STDLIB_SUITE_SOURCES.len())
            .map(|_| OnceLock::new())
            .collect()
    });
    caches[file_idx].get_or_init(|| {
        let (file, _src) = STDLIB_SUITE_SOURCES[file_idx];
        let vpath = format!("stdlib/{file}");
        let mut module =
            parse_lam_module_with_imports_vfs_unresolved(&vpath, embedded_stdlib_vfs_lookup)
                .unwrap_or_else(|err| panic!("embedded {vpath} failed to parse: {err}"));

        let local_names: BTreeSet<&str> = module.preludes.iter().map(|p| p.name.as_str()).collect();
        let mut needed_files: BTreeSet<usize> = BTreeSet::new();
        for prog in &module.kernels {
            if let KernelBody::Custom(custom) = &prog.body {
                for pname in &custom.uses_preludes {
                    if !local_names.contains(pname.as_str())
                        && let Some(owners) = suite_prelude_index().get(pname.as_str())
                    {
                        for &owner_idx in owners {
                            if owner_idx != file_idx {
                                needed_files.insert(owner_idx);
                            }
                        }
                    }
                }
            }
        }
        let mut extra_preludes = Vec::new();
        for owner_idx in needed_files {
            extra_preludes.extend_from_slice(parsed_suite_preludes(owner_idx));
        }
        resolve_lam_preludes(&mut module, &extra_preludes)
            .unwrap_or_else(|err| panic!("embedded {vpath} failed to resolve preludes: {err}"));
        module.kernels
    })
}

/// Looks up one of the 12 built-in kernels parsed from `stdlib/*.lam`.
#[must_use]
pub fn builtin_program(name: &str) -> Option<KernelProgram> {
    parsed_embedded_programs()
        .iter()
        .find(|p| p.name == name)
        .cloned()
}

/// Looks up any embedded kernel program by name (or custom entry symbol) across both
/// [`STDLIB_EMBEDDED_SOURCES`] and [`STDLIB_SUITE_SOURCES`], lazily parsing only the
/// containing `.lam` file on first access.
#[must_use]
pub fn embedded_program(name: &str) -> Option<KernelProgram> {
    let matches = |p: &&KernelProgram| {
        p.name == name
            || p.entry_symbol.as_deref() == Some(name)
            || matches!(
                &p.body,
                KernelBody::Custom(custom) if custom.op_name == name
            )
    };
    if let Some(prog) = parsed_embedded_programs().iter().find(matches) {
        return Some(prog.clone());
    }
    if let Some(&file_idx) = suite_name_index().get(name)
        && let Some(prog) = parsed_suite_file(file_idx).iter().find(matches)
    {
        return Some(prog.clone());
    }
    None
}

/// Provenance of a [`KernelProgram`] registered in [`KernelStdlib`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StdlibOrigin {
    /// Built-in declarative preset lowered from a structured [`KernelBody`] variant.
    Builtin,
    /// Self-hosted stdlib kernel authored via [`KernelBody::Custom`] + [`crate::dsl::InlineTarget`].
    StdlibCustom,
    /// External kernel program loaded from a user `.lam` file/directory or runtime registration.
    ExternalLam,
}

impl StdlibOrigin {
    /// Short display label for CLI tables and reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Builtin => "builtin",
            Self::StdlibCustom => "stdlib",
            Self::ExternalLam => "external",
        }
    }
}

/// Registry entry pairing a [`KernelProgram`] with classification metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StdlibEntry {
    /// Complete declarative kernel program.
    pub program: KernelProgram,
    /// Logical operator category (e.g. `"gemv"`, `"gemm"`, `"attention"`, `"moe"`, `"norm"`).
    pub category: String,
    /// Searchable tags (e.g. `["nvfp4", "pdl", "qwen4"]`).
    #[serde(default)]
    pub tags: Vec<String>,
    /// Provenance of this registry entry.
    pub origin: StdlibOrigin,
}

/// Extensible, self-hosted kernel standard library registry.
#[derive(Clone, Debug, Default)]
pub struct KernelStdlib {
    entries: BTreeMap<String, StdlibEntry>,
}

impl KernelStdlib {
    /// Creates an empty [`KernelStdlib`] registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Creates a [`KernelStdlib`] populated by parsing the embedded `stdlib/*.lam` sources
    /// (9 structured presets + 3 multi-backend custom kernels).
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut stdlib = Self::new();
        for prog in parsed_embedded_programs() {
            let origin = if matches!(prog.body, KernelBody::Custom(_)) {
                StdlibOrigin::StdlibCustom
            } else {
                StdlibOrigin::Builtin
            };
            let (category, tags) = classify_program(prog);
            stdlib.register_with_meta(prog.clone(), category, tags, origin);
        }
        stdlib
    }

    /// Creates [`Self::with_builtins`] and additionally loads any directories listed in
    /// `LAMINAR_STDLIB_PATH` (if set).
    pub fn with_env_defaults() -> anyhow::Result<Self> {
        let mut stdlib = Self::with_builtins();
        if let Some(raw) = env::var_os(STDLIB_PATH_ENV) {
            for dir in env::split_paths(&raw) {
                if !dir.as_os_str().is_empty() && dir.is_dir() {
                    stdlib.load_dir(&dir)?;
                }
            }
        }
        Ok(stdlib)
    }

    /// Registers (or replaces) a [`KernelProgram`] at runtime (e.g. from external `.lam` files).
    pub fn register(&mut self, program: KernelProgram) {
        let (category, tags) = classify_program(&program);
        self.register_with_meta(program, category, tags, StdlibOrigin::ExternalLam);
    }

    /// Registers (or replaces) a [`KernelProgram`] with explicit category, tags, and provenance.
    pub fn register_with_meta(
        &mut self,
        program: KernelProgram,
        category: impl Into<String>,
        tags: Vec<String>,
        origin: StdlibOrigin,
    ) {
        let name = program.name.clone();
        self.entries.insert(
            name,
            StdlibEntry {
                program,
                category: category.into(),
                tags,
                origin,
            },
        );
    }

    /// Looks up a registered [`KernelProgram`] by exact name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&KernelProgram> {
        self.entries.get(name).map(|e| &e.program)
    }

    /// Looks up the full [`StdlibEntry`] (including category, tags, and origin) by exact name.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&StdlibEntry> {
        self.entries.get(name)
    }

    /// Iterates over all registered entries in deterministic lexical order.
    pub fn entries(&self) -> impl Iterator<Item = &StdlibEntry> {
        self.entries.values()
    }

    /// Returns all registered kernel names in sorted order.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }

    /// Number of kernels registered in this stdlib.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no kernels are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Filters registered entries by exact category name.
    #[must_use]
    pub fn by_category(&self, category: &str) -> Vec<&StdlibEntry> {
        self.entries
            .values()
            .filter(|e| e.category == category)
            .collect()
    }

    /// Filters registered entries containing `tag`.
    #[must_use]
    pub fn by_tag(&self, tag: &str) -> Vec<&StdlibEntry> {
        self.entries
            .values()
            .filter(|e| e.tags.iter().any(|t| t == tag))
            .collect()
    }

    /// Loads all `*.lam` files from `dir` into the registry, returning the total number of
    /// loaded [`KernelProgram`] definitions. Files are processed in deterministic sorted order,
    /// and each `.lam` file may define one or more `kernel` items.
    pub fn load_dir(&mut self, dir: impl AsRef<Path>) -> anyhow::Result<usize> {
        let dir = dir.as_ref();
        ensure!(
            dir.is_dir(),
            "DSL stdlib directory does not exist or is not a directory: {}",
            dir.display()
        );
        let mut lam_paths: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(dir)
            .with_context(|| format!("reading DSL stdlib directory {}", dir.display()))?
        {
            let path = entry
                .with_context(|| format!("reading entry in {}", dir.display()))?
                .path();
            if path.is_file()
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("lam"))
            {
                lam_paths.push(path);
            }
        }
        lam_paths.sort();

        let mut raw_files: Vec<(String, String)> = Vec::with_capacity(lam_paths.len());
        for path in &lam_paths {
            let text = fs::read_to_string(path)
                .with_context(|| format!("reading .lam source from {}", path.display()))?;
            raw_files.push((path.display().to_string(), text));
        }
        let pairs: Vec<(&str, &str)> = raw_files
            .iter()
            .map(|(p, s)| (p.as_str(), s.as_str()))
            .collect();
        let suite = parse_lam_suite(&pairs).map_err(|err| anyhow::anyhow!("{err}"))?;
        let loaded = suite.kernels.len();
        for program in suite.kernels {
            self.register(program);
        }
        Ok(loaded)
    }

    /// Exports every registered kernel as a canonically formatted `<name>.lam` file inside
    /// `dir`, returning the number of exported files.
    pub fn export_lam_dir(&self, dir: impl AsRef<Path>) -> anyhow::Result<usize> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)
            .with_context(|| format!("creating DSL stdlib export directory {}", dir.display()))?;
        let mut exported = 0usize;
        for (name, entry) in &self.entries {
            let file_path = dir.join(format!("{name}.lam"));
            let lam = format_lam(&entry.program);
            fs::write(&file_path, lam).with_context(|| {
                format!("writing stdlib .lam kernel to {}", file_path.display())
            })?;
            exported += 1;
        }
        Ok(exported)
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Classifies every KernelBody operator family into stdlib category and search tags."
)]
fn classify_program(program: &KernelProgram) -> (String, Vec<String>) {
    let mut tags = Vec::new();
    let category = match &program.body {
        KernelBody::QuantGemv { .. } => "gemv",
        KernelBody::TiledGemm { .. } | KernelBody::Hint4XlGemm { .. } => "gemm",
        KernelBody::RmsNorm { .. } => "norm",
        KernelBody::SwiGluFused { .. } => "swiglu",
        KernelBody::MoeCombine { .. }
        | KernelBody::Hint4XlMoe { .. }
        | KernelBody::MoeRouter { .. } => "moe",
        KernelBody::AttentionDecode { .. }
        | KernelBody::AttentionSplitReduce { .. }
        | KernelBody::AttentionPrefill { .. }
        | KernelBody::MlaDecode { .. }
        | KernelBody::RopeQkNormKvWrite { .. } => "attention",
        KernelBody::RecurrentGdnStep { .. }
        | KernelBody::CausalConv1dStep { .. }
        | KernelBody::RecurrentSsmStep { .. } => "recurrent",
        KernelBody::CrossEntropyLoss { .. }
        | KernelBody::RmsNormBwd { .. }
        | KernelBody::SiluMulBwd { .. }
        | KernelBody::RopeBwd { .. }
        | KernelBody::AttentionBwd { .. }
        | KernelBody::AdamWStep { .. }
        | KernelBody::EmbedBwd { .. }
        | KernelBody::GradClipNorm { .. }
        | KernelBody::LayerNormBwd { .. } => "training",
        KernelBody::FusedElementwise { .. }
        | KernelBody::EmbedLookup { .. }
        | KernelBody::LayerNorm { .. }
        | KernelBody::Softmax { .. }
        | KernelBody::QuantizeMxfp8 { .. }
        | KernelBody::HyperConnectionsMix { .. }
        | KernelBody::PleGatherAdd { .. }
        | KernelBody::H256QuantB256f { .. }
        | KernelBody::ArgmaxPartials { .. } => "elementwise",
        KernelBody::ScalarKernel(_) => {
            tags.push("scalar_kernel".to_owned());
            if program.name.contains("norm") {
                "norm"
            } else {
                "elementwise"
            }
        }
        KernelBody::BlockKernel(_) => {
            tags.push("block_kernel".to_owned());
            "block"
        }
        KernelBody::Contract(c) => {
            tags.push("contract".to_owned());
            match c.geometry {
                crate::dsl::ContractGeometry::DenseGemv { .. } => "gemv",
                crate::dsl::ContractGeometry::GroupedMoeGateUp { .. }
                | crate::dsl::ContractGeometry::GroupedMoeDownCombine { .. }
                | crate::dsl::ContractGeometry::GroupedMoeAbsVqW1 { .. }
                | crate::dsl::ContractGeometry::GroupedMoeAbsVqW2Combine { .. } => "moe",
                crate::dsl::ContractGeometry::TiledGemm { .. } => "gemm",
                crate::dsl::ContractGeometry::Conv2d { .. } => "conv2d",
            }
        }
        KernelBody::TiledGemmDesc(_) => {
            tags.push("tiled_gemm".to_owned());
            "gemm"
        }
        KernelBody::Scan(_) => {
            tags.push("scan".to_owned());
            "recurrent"
        }
        KernelBody::AttentionDesc(_) => {
            tags.push("attention_desc".to_owned());
            "attention"
        }
        KernelBody::DflashDesc(_) => {
            tags.push("dflash_desc".to_owned());
            "dflash"
        }
        KernelBody::UtilityDesc(_) => {
            tags.push("utility_desc".to_owned());
            "utility"
        }
        KernelBody::MoeDesc(_) => {
            tags.push("moe_desc".to_owned());
            "moe"
        }
        KernelBody::Custom(custom) => {
            tags.push("custom".to_owned());
            if custom.op_name.contains("gemv") {
                "gemv"
            } else if custom.op_name.contains("decode") && custom.op_name.contains("splitkv") {
                "attention"
            } else if custom.op_name.contains("expert") || custom.op_name.contains("moe") {
                "moe"
            } else {
                "custom"
            }
        }
    };
    tags.push(program.body.primary_encoding().short_name().to_owned());
    if program.schedule.pdl.enabled {
        tags.push("pdl".to_owned());
    }
    if program.name.contains("qwen4") {
        tags.push("qwen4".to_owned());
    }
    (category.to_owned(), tags)
}

/// Returns all 3 self-hosted [`crate::dsl::CustomKernelOp`] stdlib kernels in canonical order.
#[must_use]
pub fn all_stdlib_custom_kernels() -> Vec<KernelProgram> {
    STDLIB_CUSTOM_NAMES
        .iter()
        .map(|&name| {
            builtin_program(name)
                .unwrap_or_else(|| panic!("missing embedded stdlib custom kernel {name}"))
        })
        .collect()
}

/// Self-hosted Group-64 affine 4-bit GEMV (`stdlib/portable_quant.lam`).
#[must_use]
pub fn stdlib_q4_g64_affine_gemv() -> KernelProgram {
    builtin_program("stdlib_q4_g64_affine_gemv").expect("embedded stdlib_q4_g64_affine_gemv")
}

/// Self-hosted 2-stage FlashDecoding split-KV attention kernel (`stdlib/portable_quant.lam`).
#[must_use]
pub fn stdlib_flash_decode_splitkv() -> KernelProgram {
    builtin_program("stdlib_flash_decode_splitkv").expect("embedded stdlib_flash_decode_splitkv")
}

/// Self-hosted exact-ABI Qwen 4 `B=1` decode routed expert NVFP4 down-projection + weighted
/// combine + fused `+ sigmoid(shared_gate) * shared_out` kernel (`stdlib/qwen4_decode.lam`).
#[must_use]
pub fn stdlib_qwen4_experts_down_combine_nvfp4_decode() -> KernelProgram {
    builtin_program("stdlib_qwen4_experts_down_combine_nvfp4_decode")
        .expect("embedded stdlib_qwen4_experts_down_combine_nvfp4_decode")
}

/// Returns all unified Mistral 5 (`NemoChonk-Nano-95B-A7B`) Metal + CUDA kernel programs
/// (`stdlib/mistral5.lam` + canonical `stdlib/core/` ops) in canonical order.
#[must_use]
pub fn mistral5_suite_programs() -> Vec<KernelProgram> {
    MISTRAL5_KERNEL_NAMES
        .iter()
        .map(|&name| {
            embedded_program(name)
                .unwrap_or_else(|| panic!("missing embedded Mistral 5 kernel {name}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{TargetArch, emit_cuda_bundle, emit_metal_bundle};

    #[test]
    fn no_duplicate_embedded_kernel_names() {
        let mut seen: BTreeMap<String, &str> = BTreeMap::new();
        for &(file, src) in STDLIB_EMBEDDED_SOURCES {
            let progs = parse_lam_with_file(src, file)
                .unwrap_or_else(|err| panic!("embedded stdlib/{file} failed to parse: {err}"));
            for prog in progs {
                if let Some(prev) = seen.insert(prog.name.clone(), file) {
                    panic!(
                        "duplicate embedded kernel `{}` in stdlib/{file} (already defined in stdlib/{prev})",
                        prog.name
                    );
                }
            }
        }
        for (idx, &(file, _src)) in STDLIB_SUITE_SOURCES.iter().enumerate() {
            for prog in parsed_suite_file(idx) {
                if let Some(prev) = seen.insert(prog.name.clone(), file) {
                    panic!(
                        "duplicate embedded kernel `{}` in stdlib/{file} (already defined in stdlib/{prev})",
                        prog.name
                    );
                }
            }
        }
    }

    #[test]
    fn mistral5_suite_emits_metal_and_cuda_bundles() {
        let progs = mistral5_suite_programs();
        assert_eq!(progs.len(), MISTRAL5_KERNEL_NAMES.len());

        let metal_src = emit_metal_bundle(&progs).expect("emit Mistral 5 Metal bundle");
        let cuda_sm120 =
            emit_cuda_bundle(&progs, TargetArch::CudaSm120a).expect("emit Mistral 5 sm_120a CUDA");
        let cuda_sm89 =
            emit_cuda_bundle(&progs, TargetArch::CudaSm89).expect("emit Mistral 5 sm_89 CUDA");

        for &name in MISTRAL5_KERNEL_NAMES {
            assert!(
                metal_src.contains(&format!("kernel void {name}(")),
                "Metal bundle missing `kernel void {name}(`"
            );
            assert!(
                cuda_sm120.contains(&format!("void {name}(")),
                "CUDA sm_120a bundle missing `void {name}(`"
            );
            assert!(
                cuda_sm89.contains(&format!("void {name}(")),
                "CUDA sm_89 bundle missing `void {name}(`"
            );
        }
        for p in &progs {
            assert!(
                !matches!(p.body, crate::dsl::KernelBody::Custom(_)),
                "Mistral 5 kernel `{}` must be 100% declarative IR (zero intrinsics)",
                p.name
            );
        }
        assert!(!metal_src.contains("namespace ml5_metal"));
        assert!(!metal_src.contains("namespace ml5_cuda"));
        assert!(!cuda_sm120.contains("namespace ml5_cuda"));
        assert!(!cuda_sm120.contains("namespace ml5_metal"));
    }
}
