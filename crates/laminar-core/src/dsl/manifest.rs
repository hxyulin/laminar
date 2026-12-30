//! AOT compiled artifact manifest ([`LaminarManifest`]) and typed Rust dispatch-table codegen.
//!
//! Tracks per-target compiled kernel artifacts, SHA-256 content digests, schedules, and
//! `(arch, vram_tier, batch, seq_len)` dispatch ranges, and emits a zero-allocation,
//! `clippy::pedantic`-clean Rust lookup module with optional `include_bytes!` embedding
//! and runtime `SIPHON_JIT_DIR` override resolution.

use std::{cmp::Reverse, collections::BTreeMap, fmt::Write as _};

use anyhow::Context as _;
use serde::{Deserialize, Serialize};

use crate::{
    dsl::{
        schedule::{LoadPolicy, TargetArch},
        spec::{KernelBody, KernelProgram},
        tune::TuneValue,
    },
    target::TargetSpec,
};

/// Runtime dispatch matching key for an AOT-compiled kernel artifact.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DispatchKey {
    /// Target architecture identifier (e.g. `"cuda-sm120a"`, `"cuda-sm89"`, `"metal"`, or `"any"`).
    pub arch: String,
    /// VRAM tier bucket (e.g. `"any"`, `"32gb"`, `"24gb"`, `"16gb"`, `"96gb"`, `"128gb"`).
    pub vram_tier: String,
    /// Inclusive minimum batch size supported by this artifact.
    pub min_batch: usize,
    /// Inclusive maximum batch size supported by this artifact (`usize::MAX` for unbounded).
    pub max_batch: usize,
    /// Inclusive minimum sequence length supported by this artifact.
    pub min_seq: usize,
    /// Inclusive maximum sequence length supported by this artifact (`usize::MAX` for unbounded).
    pub max_seq: usize,
}

impl DispatchKey {
    /// Creates a dispatch key matching any batch and sequence length on `(arch, vram_tier)`.
    #[must_use]
    pub fn any_shape(arch: impl Into<String>, vram_tier: impl Into<String>) -> Self {
        Self {
            arch: arch.into(),
            vram_tier: vram_tier.into(),
            min_batch: 1,
            max_batch: usize::MAX,
            min_seq: 1,
            max_seq: usize::MAX,
        }
    }

    /// Returns `true` if this dispatch key matches `(arch, vram_tier, batch, seq_len)`.
    #[must_use]
    pub fn matches(&self, arch: &str, vram_tier: &str, batch: usize, seq_len: usize) -> bool {
        let arch_ok = self.arch == arch || self.arch == "any";
        let tier_ok = self.vram_tier == vram_tier || self.vram_tier == "any";
        let batch_ok = batch >= self.min_batch && batch <= self.max_batch;
        let seq_ok = seq_len >= self.min_seq && seq_len <= self.max_seq;
        arch_ok && tier_ok && batch_ok && seq_ok
    }

    /// Computes a deterministic specificity ranking tuple (higher = more specific match).
    #[must_use]
    fn specificity(&self, arch: &str, vram_tier: &str) -> (u8, u8, Reverse<usize>, Reverse<usize>) {
        let arch_exact = u8::from(self.arch == arch);
        let tier_exact = u8::from(self.vram_tier == vram_tier);
        let batch_span = self.max_batch.saturating_sub(self.min_batch);
        let seq_span = self.max_seq.saturating_sub(self.min_seq);
        (
            arch_exact,
            tier_exact,
            Reverse(batch_span),
            Reverse(seq_span),
        )
    }
}

/// One AOT-compiled kernel artifact entry inside a [`LaminarManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestEntry {
    /// Logical kernel / entry symbol name.
    pub kernel_name: String,
    /// Runtime dispatch key governing when this artifact is selected.
    pub dispatch: DispatchKey,
    /// Relative path to the emitted source or compiled binary artifact inside the bundle.
    pub artifact_path: String,
    /// Deterministic lowercase hex SHA-256 digest of the emitted artifact source.
    pub sha256: String,
    /// Lowering backend family (`"cuda"`, `"metal"`, `"vulkan"`, or `"cpu"`).
    pub backend: String,
    /// Concrete schedule parameters captured at compilation time.
    #[serde(default)]
    pub schedule: BTreeMap<String, TuneValue>,
    /// Required dynamic/estimated shared memory in bytes.
    pub smem_bytes: usize,
    /// Launch threads per block / workgroup / threadgroup.
    pub block_threads: u32,
    /// Occupancy `__launch_bounds__` minimum resident blocks per SM (`0` = compiler default).
    pub min_blocks: u32,
}

/// Top-level AOT multi-target kernel manifest (`schema_version = 1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaminarManifest {
    /// Manifest format version (currently [`Self::SCHEMA_VERSION`] = `1`).
    pub schema_version: u32,
    /// Laminar compiler version that produced this manifest.
    pub laminar_version: String,
    /// Target preset / architecture identifiers included in this manifest.
    pub targets: Vec<String>,
    /// All compiled artifact entries across kernels and targets.
    pub entries: Vec<ManifestEntry>,
}

impl LaminarManifest {
    /// Current canonical manifest schema version.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Creates an empty [`LaminarManifest`] for the given target list.
    #[must_use]
    pub fn new(targets: Vec<String>) -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            laminar_version: env!("CARGO_PKG_VERSION").to_owned(),
            targets,
            entries: Vec::new(),
        }
    }

    /// Builds a [`LaminarManifest`] by adapting and emitting every kernel in `programs` across
    /// every hardware preset in `targets`, recording deterministic SHA-256 digests and schedules.
    pub fn from_programs(
        programs: &[KernelProgram],
        targets: &[TargetSpec],
        vram_tier: Option<&str>,
    ) -> anyhow::Result<Self> {
        let target_ids: Vec<String> = targets.iter().map(|t| t.id.clone()).collect();
        let mut manifest = Self::new(target_ids);

        // Count how many requested targets map to the same TargetArch so multi-SKU tiers
        // (e.g. rtx5090 32gb + rtx5080 16gb) automatically get distinct VRAM tiers when
        // `--vram-tier` is not explicitly specified.
        let mut arch_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        for target in targets {
            *arch_counts.entry(target.arch.as_str()).or_insert(0) += 1;
        }

        for target in targets {
            let tier = match vram_tier {
                Some(explicit) => explicit.to_owned(),
                None if arch_counts.get(target.arch.as_str()).copied().unwrap_or(0) > 1 => {
                    format!("{}gb", target.vram_gib.max(0.0).round() as i64)
                }
                None => "any".to_owned(),
            };
            let backend = backend_family(target.arch).to_owned();

            for program in programs {
                let adapted = program.adapted_for(target.arch);
                let emitted = adapted.emit(target.arch).with_context(|| {
                    format!(
                        "emitting kernel `{}` for target `{}` ({})",
                        program.name, target.id, target.arch
                    )
                })?;

                let kernel_name = match &program.body {
                    KernelBody::Custom(custom) => custom.op_name.clone(),
                    _ => program.name.clone(),
                };
                let stem = if emitted.entry_symbol == "main" {
                    program.name.as_str()
                } else {
                    emitted.entry_symbol.as_str()
                };
                let artifact_path = format!("{}/{}.{}", target.id, stem, emitted.file_ext);
                let sha256 = sha256_hex(emitted.source.as_bytes());
                let schedule = schedule_to_map(&adapted);

                manifest.entries.push(ManifestEntry {
                    kernel_name,
                    dispatch: DispatchKey::any_shape(target.arch.as_str(), tier.clone()),
                    artifact_path,
                    sha256,
                    backend: backend.clone(),
                    schedule,
                    smem_bytes: emitted.dynamic_smem_bytes,
                    block_threads: adapted.schedule.block_threads,
                    min_blocks: adapted.schedule.occupancy.min_blocks_per_sm,
                });
            }
        }

        Ok(manifest)
    }

    /// Resolves the most-specific matching [`ManifestEntry`] for `(kernel, arch, vram_tier, batch, seq_len)`.
    #[must_use]
    pub fn resolve(
        &self,
        kernel: &str,
        arch: &str,
        vram_tier: &str,
        batch: usize,
        seq_len: usize,
    ) -> Option<&ManifestEntry> {
        self.entries
            .iter()
            .filter(|entry| {
                entry.kernel_name == kernel
                    && entry.dispatch.matches(arch, vram_tier, batch, seq_len)
            })
            .max_by_key(|entry| entry.dispatch.specificity(arch, vram_tier))
    }

    /// Serializes this manifest to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> anyhow::Result<String> {
        serde_json::to_string_pretty(self).context("serializing LaminarManifest to JSON")
    }

    /// Parses a [`LaminarManifest`] from a JSON string.
    pub fn from_json_str(json: &str) -> anyhow::Result<Self> {
        serde_json::from_str(json).context("deserializing LaminarManifest from JSON")
    }

    /// Emits a self-contained, `clippy::pedantic`-clean Rust module defining a static AOT
    /// dispatch table, `resolve_artifact(...)`, and runtime `SIPHON_JIT_DIR` / `include_bytes!`
    /// override helpers.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Emits a complete, formatted, clippy::pedantic-clean Rust dispatch module."
    )]
    pub fn emit_rust_dispatch_table(&self, struct_name: &str) -> String {
        let base_ident = sanitize_pascal_ident(struct_name);
        let dispatch_ident = if base_ident.ends_with("Dispatch") {
            base_ident
        } else {
            format!("{base_ident}Dispatch")
        };

        let mut out = String::new();
        out.push_str("//! Auto-generated by Laminar AOT manifest compiler. Do not edit by hand.\n");
        out.push_str("//!\n");
        let _ = writeln!(
            out,
            "//! Schema version: {} | Laminar: {} | Targets: {} | Entries: {}",
            self.schema_version,
            self.laminar_version,
            self.targets.join(", "),
            self.entries.len(),
        );
        out.push('\n');
        out.push_str("use std::cmp::Reverse;\n");
        out.push_str("use std::path::{Path, PathBuf};\n\n");

        out.push_str(
            "/// Static AOT dispatch table entry describing one compiled kernel artifact.\n",
        );
        out.push_str("#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n");
        out.push_str("pub struct DispatchEntry {\n");
        out.push_str("    /// Logical kernel / entry symbol name.\n");
        out.push_str("    pub kernel_name: &'static str,\n");
        out.push_str("    /// Target architecture identifier (or `\"any\"`).\n");
        out.push_str("    pub arch: &'static str,\n");
        out.push_str(
            "    /// VRAM tier bucket (e.g. `\"32gb\"`, `\"24gb\"`, `\"16gb\"`, or `\"any\"`).\n",
        );
        out.push_str("    pub vram_tier: &'static str,\n");
        out.push_str("    /// Inclusive minimum batch size.\n");
        out.push_str("    pub min_batch: usize,\n");
        out.push_str("    /// Inclusive maximum batch size.\n");
        out.push_str("    pub max_batch: usize,\n");
        out.push_str("    /// Inclusive minimum sequence length.\n");
        out.push_str("    pub min_seq: usize,\n");
        out.push_str("    /// Inclusive maximum sequence length.\n");
        out.push_str("    pub max_seq: usize,\n");
        out.push_str("    /// Relative artifact path inside the AOT bundle.\n");
        out.push_str("    pub artifact_path: &'static str,\n");
        out.push_str("    /// Lowercase hex SHA-256 digest of the emitted artifact source.\n");
        out.push_str("    pub sha256: &'static str,\n");
        out.push_str(
            "    /// Backend family (`\"cuda\"`, `\"metal\"`, `\"vulkan\"`, `\"cpu\"`).\n",
        );
        out.push_str("    pub backend: &'static str,\n");
        out.push_str("    /// Dynamic shared-memory requirement in bytes.\n");
        out.push_str("    pub smem_bytes: usize,\n");
        out.push_str("    /// Launch threads per block / threadgroup / workgroup.\n");
        out.push_str("    pub block_threads: u32,\n");
        out.push_str("    /// Occupancy `__launch_bounds__` minimum resident blocks per SM.\n");
        out.push_str("    pub min_blocks: u32,\n");
        out.push_str("}\n\n");

        let _ = writeln!(
            out,
            "/// Typed AOT dispatch table generated from `LaminarManifest`."
        );
        out.push_str("#[derive(Debug, Clone, Copy, Default)]\n");
        let _ = writeln!(out, "pub struct {dispatch_ident};\n");

        let _ = writeln!(out, "impl {dispatch_ident} {{");
        let _ = writeln!(
            out,
            "    /// Manifest schema version.\n    pub const SCHEMA_VERSION: u32 = {};\n",
            self.schema_version
        );
        out.push_str("    /// Static table of all AOT-compiled kernel artifact entries.\n");
        out.push_str("    pub const ENTRIES: &'static [DispatchEntry] = &[\n");

        for entry in &self.entries {
            let max_batch_expr = format_usize_const(entry.dispatch.max_batch);
            let max_seq_expr = format_usize_const(entry.dispatch.max_seq);
            out.push_str("        DispatchEntry {\n");
            let _ = writeln!(out, "            kernel_name: {:?},", entry.kernel_name);
            let _ = writeln!(out, "            arch: {:?},", entry.dispatch.arch);
            let _ = writeln!(
                out,
                "            vram_tier: {:?},",
                entry.dispatch.vram_tier
            );
            let _ = writeln!(out, "            min_batch: {},", entry.dispatch.min_batch);
            let _ = writeln!(out, "            max_batch: {max_batch_expr},");
            let _ = writeln!(out, "            min_seq: {},", entry.dispatch.min_seq);
            let _ = writeln!(out, "            max_seq: {max_seq_expr},");
            let _ = writeln!(out, "            artifact_path: {:?},", entry.artifact_path);
            let _ = writeln!(out, "            sha256: {:?},", entry.sha256);
            let _ = writeln!(out, "            backend: {:?},", entry.backend);
            let _ = writeln!(out, "            smem_bytes: {},", entry.smem_bytes);
            let _ = writeln!(out, "            block_threads: {},", entry.block_threads);
            let _ = writeln!(out, "            min_blocks: {},", entry.min_blocks);
            out.push_str("        },\n");
        }
        out.push_str("    ];\n\n");

        out.push_str("    /// Resolves the most-specific matching artifact for `(kernel, arch, vram_tier, batch, seq_len)`.\n");
        out.push_str("    #[must_use]\n");
        out.push_str("    pub fn resolve_artifact(\n");
        out.push_str("        kernel: &str,\n");
        out.push_str("        arch: &str,\n");
        out.push_str("        vram_tier: &str,\n");
        out.push_str("        batch: usize,\n");
        out.push_str("        seq_len: usize,\n");
        out.push_str("    ) -> Option<&'static DispatchEntry> {\n");
        out.push_str("        Self::ENTRIES\n");
        out.push_str("            .iter()\n");
        out.push_str("            .filter(|e| {\n");
        out.push_str("                e.kernel_name == kernel\n");
        out.push_str("                    && (e.arch == arch || e.arch == \"any\")\n");
        out.push_str(
            "                    && (e.vram_tier == vram_tier || e.vram_tier == \"any\")\n",
        );
        out.push_str("                    && batch >= e.min_batch\n");
        out.push_str("                    && batch <= e.max_batch\n");
        out.push_str("                    && seq_len >= e.min_seq\n");
        out.push_str("                    && seq_len <= e.max_seq\n");
        out.push_str("            })\n");
        out.push_str("            .max_by_key(|e| {\n");
        out.push_str("                (\n");
        out.push_str("                    u8::from(e.arch == arch),\n");
        out.push_str("                    u8::from(e.vram_tier == vram_tier),\n");
        out.push_str("                    Reverse(e.max_batch.saturating_sub(e.min_batch)),\n");
        out.push_str("                    Reverse(e.max_seq.saturating_sub(e.min_seq)),\n");
        out.push_str("                )\n");
        out.push_str("            })\n");
        out.push_str("    }\n\n");

        out.push_str("    /// Resolves an on-disk artifact path, checking `SIPHON_JIT_DIR` overrides first\n");
        out.push_str("    /// before falling back to `default_bundle_dir`.\n");
        out.push_str("    #[must_use]\n");
        out.push_str("    pub fn resolve_artifact_path(\n");
        out.push_str("        entry: &DispatchEntry,\n");
        out.push_str("        default_bundle_dir: &Path,\n");
        out.push_str("    ) -> PathBuf {\n");
        out.push_str("        if let Some(jit_dir) = std::env::var(\"SIPHON_JIT_DIR\")\n");
        out.push_str("            .ok()\n");
        out.push_str("            .filter(|s| !s.is_empty())\n");
        out.push_str("        {\n");
        out.push_str("            let override_root = PathBuf::from(jit_dir);\n");
        out.push_str(
            "            if let Some(file_name) = Path::new(entry.artifact_path).file_name() {\n",
        );
        out.push_str("                let flat = override_root.join(file_name);\n");
        out.push_str("                if flat.exists() {\n");
        out.push_str("                    return flat;\n");
        out.push_str("                }\n");
        out.push_str("            }\n");
        out.push_str("            let nested = override_root.join(entry.artifact_path);\n");
        out.push_str("            if nested.exists() {\n");
        out.push_str("                return nested;\n");
        out.push_str("            }\n");
        out.push_str("        }\n");
        out.push_str("        default_bundle_dir.join(entry.artifact_path)\n");
        out.push_str("    }\n\n");

        out.push_str("    /// Loads artifact bytes, honoring `SIPHON_JIT_DIR` overrides first, then an optional\n");
        out.push_str(
            "    /// `include_bytes!` embedded payload, and finally `default_bundle_dir`.\n",
        );
        out.push_str("    ///\n");
        out.push_str("    /// # Errors\n");
        out.push_str("    ///\n");
        out.push_str(
            "    /// Returns an I/O error if reading an override or bundle artifact file fails.\n",
        );
        out.push_str("    pub fn load_artifact_bytes(\n");
        out.push_str("        entry: &DispatchEntry,\n");
        out.push_str("        embedded: Option<&'static [u8]>,\n");
        out.push_str("        default_bundle_dir: &Path,\n");
        out.push_str("    ) -> std::io::Result<Vec<u8>> {\n");
        out.push_str(
            "        if std::env::var(\"SIPHON_JIT_DIR\").is_ok_and(|s| !s.is_empty()) {\n",
        );
        out.push_str("            let override_path = Self::resolve_artifact_path(entry, default_bundle_dir);\n");
        out.push_str("            if override_path.exists() {\n");
        out.push_str("                return std::fs::read(override_path);\n");
        out.push_str("            }\n");
        out.push_str("        }\n");
        out.push_str("        if let Some(bytes) = embedded {\n");
        out.push_str("            return Ok(bytes.to_vec());\n");
        out.push_str("        }\n");
        out.push_str("        std::fs::read(default_bundle_dir.join(entry.artifact_path))\n");
        out.push_str("    }\n");
        out.push_str("}\n\n");

        out.push_str(
            "/// Top-level convenience lookup forwarding to the generated dispatch table.\n",
        );
        out.push_str("#[must_use]\n");
        out.push_str("pub fn resolve_artifact(\n");
        out.push_str("    kernel: &str,\n");
        out.push_str("    arch: &str,\n");
        out.push_str("    vram_tier: &str,\n");
        out.push_str("    batch: usize,\n");
        out.push_str("    seq_len: usize,\n");
        out.push_str(") -> Option<&'static DispatchEntry> {\n");
        let _ = writeln!(
            out,
            "    {dispatch_ident}::resolve_artifact(kernel, arch, vram_tier, batch, seq_len)"
        );
        out.push_str("}\n");

        out
    }
}

const fn backend_family(arch: TargetArch) -> &'static str {
    match arch {
        TargetArch::CudaSm75
        | TargetArch::CudaSm80
        | TargetArch::CudaSm86
        | TargetArch::CudaSm89
        | TargetArch::CudaSm90a
        | TargetArch::CudaSm100a
        | TargetArch::CudaSm120a
        | TargetArch::CudaSm121a => "cuda",
        TargetArch::Metal => "metal",
        TargetArch::RocmGfx1201 => "rocm",
        TargetArch::VulkanCoopMat => "vulkan",
        TargetArch::LevelZero => "level_zero",
        TargetArch::WebGpu => "webgpu",
        TargetArch::WebGl2 => "webgl2",
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => "cpu",
    }
}

fn schedule_to_map(program: &KernelProgram) -> BTreeMap<String, TuneValue> {
    let s = &program.schedule;
    let mut map = BTreeMap::new();
    map.insert(
        "threads".to_owned(),
        TuneValue::Int(i64::from(s.block_threads)),
    );
    map.insert(
        "rows_per_warp".to_owned(),
        TuneValue::Int(i64::from(s.rows_per_warp)),
    );
    map.insert("tile_m".to_owned(), TuneValue::Int(i64::from(s.tile_m)));
    map.insert("tile_n".to_owned(), TuneValue::Int(i64::from(s.tile_n)));
    map.insert("tile_k".to_owned(), TuneValue::Int(i64::from(s.tile_k)));
    map.insert("split_k".to_owned(), TuneValue::Int(i64::from(s.split_k)));
    map.insert(
        "vec_bytes".to_owned(),
        TuneValue::Int(i64::from(s.vec_bytes)),
    );
    map.insert("unroll".to_owned(), TuneValue::Int(i64::from(s.unroll)));
    map.insert("stages".to_owned(), TuneValue::Int(i64::from(s.stages)));
    map.insert(
        "preload".to_owned(),
        TuneValue::Int(i64::from(s.preload_stages)),
    );
    map.insert("use_pdl".to_owned(), TuneValue::Bool(s.pdl.enabled));
    map.insert(
        "min_blocks".to_owned(),
        TuneValue::Int(i64::from(s.occupancy.min_blocks_per_sm)),
    );
    let load_label = match s.load_policy {
        LoadPolicy::CachedCa => "cached_ca",
        LoadPolicy::StreamingCs => "streaming_cs",
        LoadPolicy::EvictFirstL2 => "evict_first_l2",
        LoadPolicy::CpAsync => "cp_async",
        LoadPolicy::TmaBulk => "tma_bulk",
    };
    map.insert("load".to_owned(), TuneValue::Ident(load_label.to_owned()));
    map
}

fn format_usize_const(v: usize) -> String {
    if v == usize::MAX {
        "usize::MAX".to_owned()
    } else {
        v.to_string()
    }
}

fn sanitize_pascal_ident(raw: &str) -> String {
    let mut out = String::new();
    for segment in raw.split(|c: char| !c.is_ascii_alphanumeric()) {
        if segment.is_empty() {
            continue;
        }
        let mut chars = segment.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            out.extend(chars);
        }
    }
    if out.is_empty() || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("Laminar{out}")
    } else {
        out
    }
}

/// Computes the deterministic lowercase hexadecimal FIPS 180-4 SHA-256 digest of `data`.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "Standard FIPS 180-4 SHA-256 compression function with round constants K and working variables a..h."
)]
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut hex = String::with_capacity(64);
    for word in state {
        let _ = write!(hex, "{word:08x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::presets;

    #[test]
    fn sha256_matches_official_nist_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn manifest_resolves_most_specific_entry() {
        let mut m = LaminarManifest::new(vec!["rtx5090".to_owned(), "rtx4090".to_owned()]);
        m.entries.push(ManifestEntry {
            kernel_name: "gemv_nvfp4".to_owned(),
            dispatch: DispatchKey::any_shape("any", "any"),
            artifact_path: "generic/gemv_nvfp4.cu".to_owned(),
            sha256: sha256_hex(b"generic"),
            backend: "cuda".to_owned(),
            schedule: BTreeMap::new(),
            smem_bytes: 0,
            block_threads: 128,
            min_blocks: 2,
        });
        m.entries.push(ManifestEntry {
            kernel_name: "gemv_nvfp4".to_owned(),
            dispatch: DispatchKey::any_shape("cuda-sm120a", "any"),
            artifact_path: "sm120/gemv_nvfp4_any.cu".to_owned(),
            sha256: sha256_hex(b"sm120_any"),
            backend: "cuda".to_owned(),
            schedule: BTreeMap::new(),
            smem_bytes: 0,
            block_threads: 128,
            min_blocks: 4,
        });
        m.entries.push(ManifestEntry {
            kernel_name: "gemv_nvfp4".to_owned(),
            dispatch: DispatchKey {
                arch: "cuda-sm120a".to_owned(),
                vram_tier: "32gb".to_owned(),
                min_batch: 1,
                max_batch: 1,
                min_seq: 1,
                max_seq: 1,
            },
            artifact_path: "rtx5090/gemv_nvfp4_b1.cu".to_owned(),
            sha256: sha256_hex(b"rtx5090_b1"),
            backend: "cuda".to_owned(),
            schedule: BTreeMap::new(),
            smem_bytes: 8192,
            block_threads: 128,
            min_blocks: 6,
        });

        let exact = m
            .resolve("gemv_nvfp4", "cuda-sm120a", "32gb", 1, 1)
            .expect("exact match");
        assert_eq!(exact.artifact_path, "rtx5090/gemv_nvfp4_b1.cu");

        let arch_fallback = m
            .resolve("gemv_nvfp4", "cuda-sm120a", "32gb", 8, 1)
            .expect("arch fallback");
        assert_eq!(arch_fallback.artifact_path, "sm120/gemv_nvfp4_any.cu");

        let generic = m
            .resolve("gemv_nvfp4", "cuda-sm89", "24gb", 1, 1)
            .expect("generic fallback");
        assert_eq!(generic.artifact_path, "generic/gemv_nvfp4.cu");

        assert!(
            m.resolve("unknown_kernel", "cuda-sm120a", "32gb", 1, 1)
                .is_none()
        );
    }

    #[cfg_attr(
        not(all(feature = "backend-cuda", feature = "backend-metal")),
        ignore = "requires backend-cuda, backend-metal"
    )]
    #[test]
    fn manifest_from_programs_roundtrips_json_and_emits_rust_dispatch() {
        let progs = vec![presets::qwen4_nvfp4_gemv_cluster16_sm120()];
        let targets = vec![
            TargetSpec::from_preset("rtx5090").expect("rtx5090"),
            TargetSpec::from_preset("rtx4090").expect("rtx4090"),
            TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max"),
        ];
        let manifest =
            LaminarManifest::from_programs(&progs, &targets, None).expect("build manifest");
        assert_eq!(manifest.schema_version, 1);
        assert_eq!(manifest.entries.len(), 3);

        let json = manifest.to_json_pretty().expect("serialize manifest");
        let reparsed = LaminarManifest::from_json_str(&json).expect("deserialize manifest");
        assert_eq!(manifest, reparsed);

        let e5090 = manifest
            .resolve(
                "qwen4_nvfp4_gemv_cluster16_sm120",
                "cuda-sm120a",
                "32gb",
                1,
                1,
            )
            .expect("sm120 entry");
        assert_eq!(e5090.backend, "cuda");
        assert_eq!(e5090.sha256.len(), 64);

        let rust = manifest.emit_rust_dispatch_table("Core");
        assert!(rust.contains("pub struct CoreDispatch;"));
        assert!(rust.contains("pub fn resolve_artifact("));
        assert!(rust.contains("SIPHON_JIT_DIR"));
        assert!(rust.contains("rtx5090/qwen4_nvfp4_gemv_cluster16_sm120.cu"));
        assert!(rust.contains("metal-m5-max/qwen4_nvfp4_gemv_cluster16_sm120.metal"));
    }
}
