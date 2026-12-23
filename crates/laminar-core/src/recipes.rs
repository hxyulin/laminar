//! Declarative machine-specific kernel recipes and user override layer.
//!
//! Maps `(target_id | arch, kernel_name, op, weight_enc, shape_bucket)` to partial
//! [`crate::dsl::TileSchedule`] and [`crate::dsl::OccupancyContract`] overrides so a single `.lam` kernel source can
//! deploy optimal schedules on every GPU (RTX 2080 Ti / Titan RTX, RTX 3090, A100, RTX 4090,
//! H100/H200, RTX 5090, Apple M1–M5 Metal, AMD RDNA3/4 Vulkan) while letting users layer
//! custom machine-specific JSON override files on top without editing kernel code.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::dsl::{
    ContractGeometry, KernelBody, KernelProgram, LoadPolicy, MmaInst, PdlTrigger, QuantEncoding,
    TargetArch,
};
use crate::target::TargetSpec;

/// High-level operation category matched by a [`RecipeMatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecipeOpKind {
    TiledGemm,
    QuantGemv,
    SwiGluFused,
    AttentionDecode,
    AttentionPrefill,
    RmsNorm,
    MoeCombine,
    TileProgram,
    Contract,
    Scan,
    Other,
}

impl RecipeOpKind {
    #[must_use]
    pub fn from_body(body: &KernelBody) -> Self {
        match body {
            KernelBody::TiledGemm { .. } | KernelBody::TiledGemmDesc(_) => Self::TiledGemm,
            KernelBody::QuantGemv { .. } => Self::QuantGemv,
            KernelBody::SwiGluFused { .. } => Self::SwiGluFused,
            KernelBody::AttentionDecode { .. } | KernelBody::AttentionDesc(_) => {
                Self::AttentionDecode
            }
            KernelBody::AttentionPrefill { .. } => Self::AttentionPrefill,
            KernelBody::RmsNorm { .. } => Self::RmsNorm,
            KernelBody::MoeCombine { .. } | KernelBody::MoeDesc(_) => Self::MoeCombine,
            KernelBody::ScalarKernel(_) | KernelBody::BlockKernel(_) => Self::TileProgram,
            KernelBody::Contract(_) => Self::Contract,
            KernelBody::Scan(_) => Self::Scan,
            _ => Self::Other,
        }
    }
}

/// Inclusive `[min, max]` problem-dimension filter for shape-specialized recipes
/// (for example, `m_max = 256` for small-M decode/prefill tiles vs `m_min = 513` for
/// large-M `128x256` WGMMA tiles).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShapeBucket {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub m_min: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub m_max: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_min: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_max: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_min: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_max: Option<usize>,
}

impl ShapeBucket {
    #[must_use]
    pub const fn matches(self, m: usize, n: usize, k: usize) -> bool {
        if let Some(lo) = self.m_min
            && m < lo
        {
            return false;
        }
        if let Some(hi) = self.m_max
            && m > hi
        {
            return false;
        }
        if let Some(lo) = self.n_min
            && n < lo
        {
            return false;
        }
        if let Some(hi) = self.n_max
            && n > hi
        {
            return false;
        }
        if let Some(lo) = self.k_min
            && k < lo
        {
            return false;
        }
        if let Some(hi) = self.k_max
            && k > hi
        {
            return false;
        }
        true
    }

    #[must_use]
    pub const fn is_constrained(self) -> bool {
        self.m_min.is_some()
            || self.m_max.is_some()
            || self.n_min.is_some()
            || self.n_max.is_some()
            || self.k_min.is_some()
            || self.k_max.is_some()
    }
}

/// Predicate determining whether a [`RecipeEntry`] applies to `(TargetSpec, KernelProgram)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeMatch {
    /// Exact hardware target preset ID (e.g., `"rtx3090"`, `"titan-rtx"`, `"h100-sxm"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_id: Option<String>,
    /// Target ISA architecture (e.g., `"cuda-sm86"`, `"cuda-sm75"`, `"metal"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<TargetArch>,
    /// Exact kernel name or `*`-suffix prefix match (e.g., `"gemm_qkv"` or `"gemm_*"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_name: Option<String>,
    /// Operation category filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op: Option<RecipeOpKind>,
    /// Primary weight/matrix encoding filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_enc: Option<QuantEncoding>,
    /// Problem dimension range filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<ShapeBucket>,
}

/// Partial override applied onto a [`KernelProgram`]'s schedule and occupancy contract.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleOverride {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_threads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows_per_warp: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_m: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_n: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vec_bytes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unroll: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_policy: Option<LoadPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stages: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preload: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mma: Option<MmaInst>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdl_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdl_wait_after_preload: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdl_trigger: Option<PdlTrigger>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_blocks_per_sm: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_registers: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_spills: Option<u32>,
}

/// A single machine/shape-specialized schedule recipe entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeEntry {
    /// Human-readable identifier (e.g., `"rtx3090-f16-gemm-large"`).
    pub id: String,
    /// Explicit tie-break / override priority (user recipes default to >= 1000).
    #[serde(default)]
    pub priority: i32,
    /// Selection predicate.
    #[serde(rename = "match")]
    pub match_rule: RecipeMatch,
    /// Partial schedule/occupancy fields to override.
    pub schedule: ScheduleOverride,
    /// Optional provenance / benchmark rationale.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
}

/// Ordered collection of built-in and user-supplied machine recipes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeSet {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub recipes: Vec<RecipeEntry>,
}

const fn default_schema_version() -> u32 {
    1
}

fn program_dims(body: &KernelBody) -> (usize, usize, usize) {
    match *body {
        KernelBody::TiledGemm { m, n, k, .. } => (m, n, k),
        KernelBody::QuantGemv { m, k, .. } => (1, m, k),
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            ..
        } => (1, intermediate, hidden),
        KernelBody::RmsNorm { hidden, .. } => (1, hidden, hidden),
        KernelBody::AttentionDecode {
            num_q_heads,
            head_dim,
            ..
        } => (1, num_q_heads, head_dim),
        KernelBody::AttentionPrefill {
            num_q_heads,
            head_dim,
            ..
        } => (128, num_q_heads, head_dim),
        KernelBody::ScalarKernel(ref s) => {
            let w = s.static_width().unwrap_or(0);
            (1, w, w)
        }
        KernelBody::BlockKernel(ref bk) => {
            let t = bk.launch.block_dim[0] as usize;
            (1, t, t)
        }
        KernelBody::Contract(ref c) => match c.geometry {
            ContractGeometry::DenseGemv { m, k } => (1, m, k),
            ContractGeometry::GroupedMoeGateUp {
                hidden,
                intermediate,
                ..
            }
            | ContractGeometry::GroupedMoeAbsVqW1 {
                hidden,
                intermediate,
                ..
            } => (1, intermediate, hidden),
            ContractGeometry::GroupedMoeDownCombine {
                hidden,
                intermediate,
                ..
            }
            | ContractGeometry::GroupedMoeAbsVqW2Combine {
                hidden,
                intermediate,
                ..
            } => (1, hidden, intermediate),
            ContractGeometry::TiledGemm { m, n, k } => (m, n, k),
            ContractGeometry::Conv2d {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                pad,
                ..
            } => {
                let oh = (in_h + 2 * pad).saturating_sub(kernel_h) / stride.max(1) + 1;
                let ow = (in_w + 2 * pad).saturating_sub(kernel_w) / stride.max(1) + 1;
                (oh * ow, out_ch, kernel_h * kernel_w * in_ch)
            }
        },
        KernelBody::TiledGemmDesc(ref g) => (g.m, g.n, g.k),
        KernelBody::Scan(ref s) => (s.nominal_rows, s.nominal_channels, s.kernel_size),
        KernelBody::AttentionDesc(ref a) => (a.num_q_heads, a.num_kv_heads, a.head_dim),
        KernelBody::MoeDesc(ref m) => (m.num_experts, m.intermediate_dim, m.hidden_dim),
        _ => (0, 0, 0),
    }
}

fn match_kernel_name(pattern: &str, name: &str) -> bool {
    if let Some(prefix) = pattern.strip_suffix('*') {
        name.starts_with(prefix)
    } else {
        pattern == name
    }
}

impl RecipeEntry {
    /// Returns a specificity score if this entry matches `(target, program)`, or `None`.
    #[must_use]
    pub fn match_score(&self, target: &TargetSpec, program: &KernelProgram) -> Option<i64> {
        let r = &self.match_rule;
        let mut score: i64 = 0;

        if let Some(ref tid) = r.target_id {
            if !tid.eq_ignore_ascii_case(&target.id) {
                return None;
            }
            score += 1_000;
        }
        if let Some(arch) = r.arch {
            if arch != target.arch {
                return None;
            }
            score += 25;
        }
        if let Some(ref kpat) = r.kernel_name {
            if !match_kernel_name(kpat, &program.name) {
                return None;
            }
            score += 500;
        }
        if let Some(op) = r.op {
            if op != RecipeOpKind::from_body(&program.body) {
                return None;
            }
            score += 50;
        }
        if let Some(wenc) = r.weight_enc {
            if wenc != program.body.primary_encoding() {
                return None;
            }
            score += 100;
        }
        if let Some(shape) = r.shape {
            let (m, n, k) = program_dims(&program.body);
            if !shape.matches(m, n, k) {
                return None;
            }
            if shape.is_constrained() {
                score += 200;
            }
        }
        Some(score + i64::from(self.priority) * 10_000)
    }
}

impl ScheduleOverride {
    /// Apply all specified fields in this override onto `program`.
    pub fn apply(&self, program: &mut KernelProgram) {
        let s = &mut program.schedule;
        if let Some(v) = self.block_threads {
            s.block_threads = v;
        }
        if let Some(v) = self.rows_per_warp {
            s.rows_per_warp = v;
        }
        if let Some(v) = self.tile_m {
            s.tile_m = v;
        }
        if let Some(v) = self.tile_n {
            s.tile_n = v;
        }
        if let Some(v) = self.tile_k {
            s.tile_k = v;
        }
        if let Some(v) = self.split_k {
            s.split_k = v;
        }
        if let Some(v) = self.vec_bytes {
            s.vec_bytes = v;
        }
        if let Some(v) = self.unroll {
            s.unroll = v;
        }
        if let Some(v) = self.load_policy {
            s.load_policy = v;
        }
        if let Some(v) = self.stages {
            s.stages = v;
        }
        if let Some(v) = self.preload {
            s.preload_stages = v;
        }
        if let Some(v) = self.mma {
            s.mma = v;
        }
        if let Some(v) = self.pdl_enabled {
            s.pdl.enabled = v;
        }
        if let Some(v) = self.pdl_wait_after_preload {
            s.pdl.wait_after_preload = v;
        }
        if let Some(v) = self.pdl_trigger {
            s.pdl.trigger = v;
        }
        if let Some(v) = self.min_blocks_per_sm {
            s.occupancy.min_blocks_per_sm = v;
        }
        if let Some(v) = self.max_registers {
            s.occupancy.max_registers = Some(v);
        }
        if let Some(v) = self.max_spills {
            s.occupancy.max_spills = v;
        }
    }
}

impl RecipeSet {
    /// Parse a JSON recipe file from disk.
    ///
    /// # Errors
    /// Returns an error if the file cannot be read or contains invalid JSON.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read recipe file `{}`", path.display()))?;
        Self::from_json_str(&text)
            .with_context(|| format!("failed to parse recipe JSON in `{}`", path.display()))
    }

    /// Ergonomic alias for [`Self::from_file`] accepting any `AsRef<Path>` (for downstream
    /// engines such as `siphon-kernels` loading a local `recipes.json`).
    ///
    /// # Errors
    /// Returns an error if the file cannot be read or contains invalid JSON.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(path.as_ref())
    }

    /// Parse a JSON recipe set from a string.
    ///
    /// # Errors
    /// Returns an error if the JSON payload is invalid.
    pub fn from_json_str(json: &str) -> Result<Self> {
        serde_json::from_str(json).context("invalid Laminar recipe JSON")
    }

    /// Inserts or replaces an entry with the same `id` (preserving deterministic order).
    pub fn upsert_entry(&mut self, entry: RecipeEntry) {
        if let Some(slot) = self.recipes.iter_mut().find(|r| r.id == entry.id) {
            *slot = entry;
        } else {
            self.recipes.push(entry);
        }
    }

    /// Saves this recipe set as pretty-printed JSON, creating parent directories as needed.
    ///
    /// # Errors
    /// Returns an error if serialization or file writing fails.
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create recipe directory `{}`", parent.display())
            })?;
        }
        let json = serde_json::to_string_pretty(self).context("failed to serialize recipe JSON")?;
        fs::write(path, json)
            .with_context(|| format!("failed to write recipe file `{}`", path.display()))
    }

    /// Serialize this recipe set as pretty JSON.
    ///
    /// # Errors
    /// Returns an error if JSON serialization fails.
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self).context("failed to serialize recipe set")
    }

    /// Layer user overrides on top of `self`, bumping unspecified user priorities above built-ins.
    #[must_use]
    pub fn with_overrides(mut self, user: Self) -> Self {
        for mut entry in user.recipes {
            if entry.priority <= 0 {
                entry.priority = 100;
            }
            self.recipes.push(entry);
        }
        self
    }

    /// Find the highest-scoring matching recipe for `(target, program)`.
    #[must_use]
    pub fn resolve<'a>(
        &'a self,
        target: &TargetSpec,
        program: &KernelProgram,
    ) -> Option<&'a RecipeEntry> {
        self.recipes
            .iter()
            .filter_map(|e| e.match_score(target, program).map(|sc| (sc, e)))
            .max_by_key(|(sc, _)| *sc)
            .map(|(_, e)| e)
    }

    /// Resolve and apply the best matching recipe to `program`, returning the applied recipe ID.
    ///
    /// Adapts the resulting schedule for `target.arch` so overrides remain valid on the target ISA.
    pub fn apply_to_program(
        &self,
        target: &TargetSpec,
        program: &mut KernelProgram,
    ) -> Option<String> {
        let entry = self.resolve(target, program)?;
        let id = entry.id.clone();
        entry.schedule.apply(program);
        program.schedule = program.schedule.adapt_for_arch(&program.body, target.arch);
        Some(id)
    }

    /// Resolve and apply the best matching recipe to `program` for `arch`, returning `true`
    /// if a recipe matched and was applied.
    pub fn apply_to_program_for_arch(&self, program: &mut KernelProgram, arch: TargetArch) -> bool {
        let target = TargetSpec::for_arch(arch);
        self.apply_to_program(&target, program).is_some()
    }

    /// Resolve and apply matching recipes across a slice of `programs` for `arch`, returning
    /// the number of programs updated.
    pub fn apply_to_programs(&self, programs: &mut [KernelProgram], arch: TargetArch) -> usize {
        let target = TargetSpec::for_arch(arch);
        self.apply_to_programs_for_target(&target, programs)
    }

    /// Resolve and apply matching recipes across a slice of `programs` for `target`, returning
    /// the number of programs updated.
    pub fn apply_to_programs_for_target(
        &self,
        target: &TargetSpec,
        programs: &mut [KernelProgram],
    ) -> usize {
        let mut applied = 0usize;
        for prog in programs {
            if self.apply_to_program(target, prog).is_some() {
                applied += 1;
            }
        }
        applied
    }

    /// Built-in hardware-verified recipe database derived from live MFU/BFU sweeps across
    /// Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90a`),
    /// Blackwell (`sm_120a`), Apple Silicon Metal, and AMD RDNA3/4 Vulkan.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Built-in hardware-verified recipe catalog covering all supported GPU architectures."
    )]
    pub fn builtin() -> Self {
        let small_m = ShapeBucket {
            m_max: Some(256),
            ..ShapeBucket::default()
        };
        let mid_m = ShapeBucket {
            m_min: Some(257),
            m_max: Some(512),
            ..ShapeBucket::default()
        };
        let large_m = ShapeBucket {
            m_min: Some(513),
            ..ShapeBucket::default()
        };

        Self {
            schema_version: 1,
            recipes: vec![
                // --- Turing sm_75 (RTX 2080 Ti / Titan RTX) ---
                RecipeEntry {
                    id: "sm75-f16-gemm-large".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm75),
                        op: Some(RecipeOpKind::TiledGemm),
                        weight_enc: Some(QuantEncoding::F16),
                        shape: Some(ShapeBucket {
                            m_min: Some(257),
                            ..ShapeBucket::default()
                        }),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(256),
                        tile_m: Some(128),
                        tile_n: Some(128),
                        tile_k: Some(32),
                        load_policy: Some(LoadPolicy::CachedCa),
                        stages: Some(2),
                        mma: Some(MmaInst::CudaM16n8k8F16),
                        min_blocks_per_sm: Some(1),
                        ..ScheduleOverride::default()
                    },
                    notes: "Turing 128x128x32 ldmatrix+m16n8k8 (90% cuBLASLt on RTX 2080 Ti, 0 spills)".into(),
                },
                RecipeEntry {
                    id: "sm75-f16-gemm-small-m".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm75),
                        op: Some(RecipeOpKind::TiledGemm),
                        weight_enc: Some(QuantEncoding::F16),
                        shape: Some(small_m),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(128),
                        tile_m: Some(64),
                        tile_n: Some(64),
                        tile_k: Some(32),
                        load_policy: Some(LoadPolicy::CachedCa),
                        stages: Some(2),
                        mma: Some(MmaInst::CudaM16n8k8F16),
                        min_blocks_per_sm: Some(2),
                        ..ScheduleOverride::default()
                    },
                    notes: "Turing small-M 64x64x32 tile avoids wave starvation".into(),
                },
                RecipeEntry {
                    id: "sm75-int8-gemm".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm75),
                        op: Some(RecipeOpKind::TiledGemm),
                        weight_enc: Some(QuantEncoding::Int8),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(256),
                        tile_m: Some(128),
                        tile_n: Some(128),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CachedCa),
                        stages: Some(2),
                        mma: Some(MmaInst::CudaM8n8k16Int8),
                        min_blocks_per_sm: Some(2),
                        ..ScheduleOverride::default()
                    },
                    notes: "Turing native m8n8k16 INT8 Tensor Core path".into(),
                },
                RecipeEntry {
                    id: "sm75-gemv-streaming".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm75),
                        op: Some(RecipeOpKind::QuantGemv),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(128),
                        rows_per_warp: Some(2),
                        load_policy: Some(LoadPolicy::StreamingCs),
                        stages: Some(1),
                        min_blocks_per_sm: Some(4),
                        ..ScheduleOverride::default()
                    },
                    notes: "Turing decode GEMV: 100-103% DRAM BFU across F16/INT8/INT4-G32".into(),
                },
                // --- Ampere sm_86 (RTX 3090) & sm_80 (A100) ---
                RecipeEntry {
                    id: "sm86-gemm-small-m".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm86),
                        op: Some(RecipeOpKind::TiledGemm),
                        shape: Some(small_m),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(128),
                        tile_m: Some(64),
                        tile_n: Some(64),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(3),
                        min_blocks_per_sm: Some(2),
                        ..ScheduleOverride::default()
                    },
                    notes: "RTX 3090 small-M 64x64x64 tile (100-122% cuBLASLt)".into(),
                },
                RecipeEntry {
                    id: "sm86-gemm-large".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm86),
                        op: Some(RecipeOpKind::TiledGemm),
                        shape: Some(ShapeBucket {
                            m_min: Some(257),
                            ..ShapeBucket::default()
                        }),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(256),
                        tile_m: Some(128),
                        tile_n: Some(128),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(3),
                        min_blocks_per_sm: Some(1),
                        ..ScheduleOverride::default()
                    },
                    notes: "RTX 3090 128x128x64 3-stage cp.async (98-172% cuBLASLt F16/BF16, 109-195% INT8)".into(),
                },
                RecipeEntry {
                    id: "sm80-gemm-small-m".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm80),
                        op: Some(RecipeOpKind::TiledGemm),
                        shape: Some(small_m),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(128),
                        tile_m: Some(64),
                        tile_n: Some(64),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(3),
                        min_blocks_per_sm: Some(2),
                        ..ScheduleOverride::default()
                    },
                    notes: "A100 108-SM small-M 64x64x64 tile".into(),
                },
                RecipeEntry {
                    id: "sm80-gemm-large".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm80),
                        op: Some(RecipeOpKind::TiledGemm),
                        shape: Some(ShapeBucket {
                            m_min: Some(257),
                            ..ShapeBucket::default()
                        }),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(256),
                        tile_m: Some(128),
                        tile_n: Some(128),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(3),
                        min_blocks_per_sm: Some(1),
                        ..ScheduleOverride::default()
                    },
                    notes: "A100 128x128x64 3-stage cp.async".into(),
                },
                // --- Ada sm_89 (RTX 4090) ---
                RecipeEntry {
                    id: "sm89-gemm-small-m".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm89),
                        op: Some(RecipeOpKind::TiledGemm),
                        shape: Some(small_m),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(128),
                        tile_m: Some(64),
                        tile_n: Some(64),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(3),
                        min_blocks_per_sm: Some(2),
                        ..ScheduleOverride::default()
                    },
                    notes: "RTX 4090 128-SM small-M 64x64 tile (96-117% cuBLASLt)".into(),
                },
                RecipeEntry {
                    id: "sm89-fp8-gemm-large".into(),
                    priority: 12,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm89),
                        op: Some(RecipeOpKind::TiledGemm),
                        weight_enc: Some(QuantEncoding::Fp8E4m3),
                        shape: Some(ShapeBucket {
                            m_min: Some(257),
                            ..ShapeBucket::default()
                        }),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(256),
                        tile_m: Some(128),
                        tile_n: Some(128),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(3),
                        mma: Some(MmaInst::CudaM16n8k32Fp8F16Accum),
                        min_blocks_per_sm: Some(1),
                        ..ScheduleOverride::default()
                    },
                    notes: "RTX 4090 2x GeForce FP8-F16 accum (518 TF/s = 155% cuBLASLt)".into(),
                },
                // --- Hopper sm_90a (H100 / H200) ---
                RecipeEntry {
                    id: "sm90a-wgmma-256-large".into(),
                    priority: 15,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm90a),
                        op: Some(RecipeOpKind::TiledGemm),
                        shape: Some(large_m),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(256),
                        tile_m: Some(128),
                        tile_n: Some(256),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(4),
                        mma: Some(MmaInst::CudaWgmmaSm90),
                        min_blocks_per_sm: Some(1),
                        ..ScheduleOverride::default()
                    },
                    notes: "Hopper 4-stage 128x256 WGMMA (446 TF/s BF16 = 86% cuBLASLt, 730 TF/s FP8, 695 TOP/s INT8)".into(),
                },
                RecipeEntry {
                    id: "sm90a-wgmma-128-mid".into(),
                    priority: 15,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm90a),
                        op: Some(RecipeOpKind::TiledGemm),
                        shape: Some(mid_m),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(256),
                        tile_m: Some(128),
                        tile_n: Some(128),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(4),
                        mma: Some(MmaInst::CudaWgmmaSm90),
                        min_blocks_per_sm: Some(1),
                        ..ScheduleOverride::default()
                    },
                    notes: "Hopper mid-M 128x128 4-stage WGMMA preserves 132-SM wave occupancy".into(),
                },
                RecipeEntry {
                    id: "sm90a-gemm-small-m".into(),
                    priority: 15,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm90a),
                        op: Some(RecipeOpKind::TiledGemm),
                        shape: Some(small_m),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(128),
                        tile_m: Some(64),
                        tile_n: Some(64),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(3),
                        mma: Some(MmaInst::CudaM16n8k16Bf16),
                        min_blocks_per_sm: Some(1),
                        ..ScheduleOverride::default()
                    },
                    notes: "Hopper small-M 64x64 tile avoids 132-SM wave underfill".into(),
                },
                // --- Blackwell sm_120a (RTX 5090 / RTX PRO 6000) ---
                RecipeEntry {
                    id: "sm120a-nvfp4-gemm".into(),
                    priority: 15,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm120a),
                        op: Some(RecipeOpKind::TiledGemm),
                        weight_enc: Some(QuantEncoding::Nvfp4),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(256),
                        tile_m: Some(128),
                        tile_n: Some(128),
                        tile_k: Some(128),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(3),
                        mma: Some(MmaInst::CudaMxf4Nvf4Sm120),
                        min_blocks_per_sm: Some(1),
                        ..ScheduleOverride::default()
                    },
                    notes: "Blackwell native mxf4nvf4 block-scaled 128x128x128 GEMM".into(),
                },
                RecipeEntry {
                    id: "sm120a-gemm-small-m".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::CudaSm120a),
                        op: Some(RecipeOpKind::TiledGemm),
                        shape: Some(small_m),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(128),
                        tile_m: Some(64),
                        tile_n: Some(64),
                        tile_k: Some(64),
                        load_policy: Some(LoadPolicy::CpAsync),
                        stages: Some(3),
                        min_blocks_per_sm: Some(2),
                        ..ScheduleOverride::default()
                    },
                    notes: "Blackwell 170-SM small-M 64x64 tile".into(),
                },
                // --- Apple Silicon Metal (M1–M5) ---
                RecipeEntry {
                    id: "metal-gemm-simdgroup-mpp".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::Metal),
                        op: Some(RecipeOpKind::TiledGemm),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(128),
                        tile_m: Some(64),
                        tile_n: Some(64),
                        tile_k: Some(32),
                        load_policy: Some(LoadPolicy::CachedCa),
                        stages: Some(1),
                        mma: Some(MmaInst::MetalSimdgroup8x8),
                        ..ScheduleOverride::default()
                    },
                    notes: "Apple Silicon 64x64x32 (Metal 4 MPP Neural Accelerators on M5 Max: 63.6 TF/s = 98.5% MPS; simdgroup_matrix fallback on M1-M4)".into(),
                },
                // --- AMD RDNA3/4 Vulkan ---
                RecipeEntry {
                    id: "vulkan-rdna-lds-coopmat".into(),
                    priority: 10,
                    match_rule: RecipeMatch {
                        arch: Some(TargetArch::VulkanCoopMat),
                        op: Some(RecipeOpKind::TiledGemm),
                        ..RecipeMatch::default()
                    },
                    schedule: ScheduleOverride {
                        block_threads: Some(128),
                        tile_m: Some(64),
                        tile_n: Some(64),
                        tile_k: Some(32),
                        load_policy: Some(LoadPolicy::CachedCa),
                        stages: Some(1),
                        mma: Some(MmaInst::VulkanCoopMat16x16),
                        ..ScheduleOverride::default()
                    },
                    notes: "AMD RDNA3/4 LDS-staged 64x64x32 cooperative-matrix GEMM".into(),
                },
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_gemm(name: &str, m: usize, enc: &str) -> KernelProgram {
        KernelProgram::from_lam(&format!(
            "kernel {name} {{\n\
                op tiled_gemm(m = {m}, n = 4096, k = 4096, weight = {enc}, act = {enc}, out = {enc});\n\
                schedule {{\n\
                    threads: 256, tile: (128, 128, 32),\n\
                    split_k: 1, vec_bytes: 16, unroll: 2,\n\
                    load: cached_ca, stages: 2, preload: 0,\n\
                    reduce: warp, mma: none,\n\
                }}\n\
            }}"
        ))
        .unwrap()
    }

    #[test]
    fn builtin_recipes_select_per_arch_and_shape_bucket() {
        let reg = RecipeSet::builtin();

        // H100 large-M selects 128x256 WGMMA; small-M selects 64x64
        let h100 = TargetSpec::from_preset("h100-sxm").unwrap();
        let mut big = mk_gemm("gemm_large", 4096, "bf16");
        let id = reg.apply_to_program(&h100, &mut big).unwrap();
        assert_eq!(id, "sm90a-wgmma-256-large");
        assert_eq!(big.schedule.tile_n, 256);
        assert_eq!(big.schedule.mma, MmaInst::CudaWgmmaSm90);

        let mut small = mk_gemm("gemm_small", 128, "bf16");
        let id_s = reg.apply_to_program(&h100, &mut small).unwrap();
        assert_eq!(id_s, "sm90a-gemm-small-m");
        assert_eq!(small.schedule.tile_m, 64);
        assert_eq!(small.schedule.tile_n, 64);

        // RTX 3090 vs Titan RTX
        let rtx3090 = TargetSpec::from_preset("rtx3090").unwrap();
        let titan = TargetSpec::from_preset("titan-rtx").unwrap();
        let mut g3090 = mk_gemm("qkv", 2048, "f16");
        assert_eq!(
            reg.apply_to_program(&rtx3090, &mut g3090).as_deref(),
            Some("sm86-gemm-large")
        );
        assert_eq!(g3090.schedule.load_policy, LoadPolicy::CpAsync);
        assert_eq!(
            reg.apply_to_program(&titan, &mut g3090).as_deref(),
            Some("sm75-f16-gemm-large")
        );
        assert_eq!(g3090.schedule.mma, MmaInst::CudaM16n8k8F16);
    }

    #[test]
    fn user_machine_override_wins_and_roundtrips_json() {
        let user_json = r#"{
            "schema_version": 1,
            "recipes": [
                {
                    "id": "my-rtx3090-f16-fast-accum",
                    "match": {
                        "target_id": "rtx3090",
                        "op": "tiled_gemm",
                        "weight_enc": "f16"
                    },
                    "schedule": {
                        "mma": "cuda_m16n8k16_f16_accum",
                        "tile_m": 128,
                        "tile_n": 128,
                        "tile_k": 64
                    },
                    "notes": "2x GeForce F16 accum on local RTX 3090"
                }
            ]
        }"#;
        let user = RecipeSet::from_json_str(user_json).unwrap();
        let combined = RecipeSet::builtin().with_overrides(user);
        let rtx3090 = TargetSpec::from_preset("rtx3090").unwrap();
        let mut prog = mk_gemm("proj", 4096, "f16");
        let applied = combined.apply_to_program(&rtx3090, &mut prog).unwrap();
        assert_eq!(applied, "my-rtx3090-f16-fast-accum");
        assert_eq!(prog.schedule.mma, MmaInst::CudaM16n8k16F16Accum);

        let rt = RecipeSet::from_json_str(&combined.to_json_pretty().unwrap()).unwrap();
        assert_eq!(rt.recipes.len(), combined.recipes.len());
    }

    #[test]
    fn recipe_set_load_from_file_and_arch_batch_application() {
        let dir = std::env::temp_dir().join(format!("laminar_recipe_api_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("recipes.json");

        let mut recipes = RecipeSet::default();
        recipes.upsert_entry(RecipeEntry {
            id: "scan-sm120a-tuned".into(),
            priority: 1000,
            match_rule: RecipeMatch {
                arch: Some(TargetArch::CudaSm120a),
                op: Some(RecipeOpKind::Scan),
                ..RecipeMatch::default()
            },
            schedule: ScheduleOverride {
                block_threads: Some(512),
                min_blocks_per_sm: Some(2),
                ..ScheduleOverride::default()
            },
            notes: "Tuned scan schedule for sm_120a".into(),
        });
        recipes.upsert_entry(RecipeEntry {
            id: "gemm-desc-sm120a-tuned".into(),
            priority: 1000,
            match_rule: RecipeMatch {
                arch: Some(TargetArch::CudaSm120a),
                op: Some(RecipeOpKind::TiledGemm),
                kernel_name: Some("tiled_gemm_bf16_*".into()),
                ..RecipeMatch::default()
            },
            schedule: ScheduleOverride {
                tile_m: Some(128),
                tile_n: Some(128),
                tile_k: Some(32),
                block_threads: Some(256),
                ..ScheduleOverride::default()
            },
            notes: "Tuned TiledGemmDesc schedule for sm_120a".into(),
        });
        recipes.save_to_file(&path).unwrap();

        let loaded = RecipeSet::load_from_file(&path).unwrap();
        let mut gemm_progs =
            crate::lang::parse_lam(include_str!("../../../stdlib/tiled_gemm_descriptors.lam"))
                .unwrap();
        let mut scan_progs =
            crate::lang::parse_lam(include_str!("../../../stdlib/scan_descriptors.lam")).unwrap();

        assert!(loaded.apply_to_program_for_arch(&mut gemm_progs[0], TargetArch::CudaSm120a));
        assert_eq!(gemm_progs[0].schedule.tile_m, 128);
        assert_eq!(gemm_progs[0].schedule.tile_n, 128);

        let updated = loaded.apply_to_programs(&mut scan_progs, TargetArch::CudaSm120a);
        assert_eq!(updated, scan_progs.len());
        assert_eq!(scan_progs[0].schedule.block_threads, 512);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
