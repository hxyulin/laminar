//! First-class Rust PTX + SASS static auditor for CUDA kernels.
//!
//! Replaces external Python audit scripts (such as `pdl_audit.py`) with a single, fast,
//! strongly-typed auditor covering both **PTX** (immediately after NVRTC / `nvcc --ptx`) and
//! **SASS / ELF cubin** (ground-truth machine code after `ptxas`):
//!
//! 1. **Spill & Local-Memory Audit**:
//!    - PTX `.local` stack allocations and `ld.local` / `st.local` instructions.
//!    - SASS `LDL` / `STL` instructions pinpointed with exact PC addresses.
//!    - ELF `EIATTR_FRAME_SIZE` / `EIATTR_MIN_STACK_SIZE` + `ptxas` spill byte counts.
//! 2. **Register & Shared-Memory Audit**:
//!    - ELF `EIATTR_REGCOUNT` + `ptxas` register & SMEM counts vs policy caps.
//! 3. **PDL (Programmatic Dependent Launch) Dataflow Safety Audit**:
//!    - Builds exact SASS CFG and `pre_wait` reachability to `ACQBULK` (`griddepcontrol.wait`),
//!      treating conditional branches jumping strictly around `ACQBULK` as waiting (`assume_pdl`).
//!    - Traces every global load address backwards through reaching register definitions,
//!      stack slots (`STL`/`LDL`), `LOP3`/`ULOP3` predicate-dests, `MOV`/`SEL` immediate index
//!      folding, and constant bank 0 (`c[0x0][...]`) back to named kernel pointer parameters.
//!    - Enforces **Check 1 (Pre-wait loads)**: no global load before `ACQBULK` may read a
//!      mutable/written parameter (automatically seeded from Laminar's `ArgRole::ReadOnlyWeight`).
//!    - Enforces **Check 2 (Non-coherent `.CONSTANT` / `ld.global.nc`)**: no non-coherent load
//!      anywhere in the kernel may read a mutable parameter.
//! 4. **Instruction Mix Diagnostics**:
//!    - Counts `LDG`/`STG`/`LDS`/`STS`/`LDL`/`STL`, Tensor Core MMA (`HMMA`/`IMMA`/`QGMMA`/`OMMA`/`UTCMMA`),
//!      `DP4A`/`IDP`, barriers, and PDL ops (`ACQBULK`/`ENDCOLLECTIVE`).

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::{Context as _, bail};
use laminar_core::dsl::{
    KernelBody, KernelProgram, KernelRequirements, TargetArch, kernel_pattern_matches, sha256_hex,
};
use serde::{Deserialize, Serialize};

use crate::cuda::{PtxasStats, cuda_compiler_version_tag, find_cuobjdump, find_nvcc};

/// Default constant-bank-0 parameter base offset on Hopper / Blackwell (`sm_90+`).
/// Actual base is parsed per kernel from ELF `EIATTR_PARAM_CBANK` when available
/// (e.g. `0x160` on Ampere/Ada, `0x380` on Hopper/Blackwell).
pub const DEFAULT_PARAM_BASE: u32 = 0x380;

const SASS_LOAD_OPS: &[&str] = &[
    "LDG", "LD", "LDGSTS", "ATOMG", "ATOM", "RED", "REDG", "LDGMC", "UBLKCP", "UTMALDG",
];
const SASS_WAIT_OP: &str = "ACQBULK";

/// Default read-only weight/scale parameter names matching Siphon's `pdl_audit.py` conventions
/// when auditing raw `.cu` / `.cubin` files outside a typed Laminar `.lam` contract.
pub const DEFAULT_READ_ONLY_PARAMS: &[&str] = &[
    "weight",
    "scales",
    "global_scale",
    "router",
    "bias",
    "norm_weight",
    "conv_weight",
    "q_scale",
    "r_scale",
    "k_weight",
    "v_weight",
    "k_static",
    "v_static",
    "table",
    "w13",
    "s13",
    "g13",
    "w2",
    "s2",
    "g2",
    "forget",
    "gain",
    "w13_host",
    "s13_host",
    "w2_host",
    "s2_host",
    "s13_base",
    "s2_base",
    "queries",
    "weight0",
    "weight1",
    "weight2",
    "weight3",
    "rnn_state",
    "fold_weight",
    "outer",
    "w",
    "w_g",
    "w_u",
    "w_gate",
    "w_up",
    "w_down",
    "scales_g",
    "scales_u",
    "s_gate",
    "s_up",
    "s_down",
    "s2",
    "s2_g",
    "s2_u",
];

/// Pointer-field layout inside a by-value struct parameter (for batched segment structs).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructFieldLayout {
    /// Struct type identifier matched as a word inside the parameter C++ type string.
    pub type_name: String,
    /// Stride in bytes of one array element inside the struct.
    pub stride: u32,
    /// Total byte span of the repeated segment array inside the struct.
    pub array_bytes: u32,
    /// Byte offset (modulo `stride`) -> logical field name (e.g. `0 => "seg.w"`).
    pub fields: BTreeMap<u32, String>,
}

/// JSON-serializable struct pointer-field entry for [`AuditConfig`], optionally scoped to a
/// specific `.cu` file name, stem, or relative path (mirroring `pdl_audit.py`'s `STRUCT_FIELDS`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditStructFieldConfig {
    /// Optional `.cu` file filter (e.g. `"linear.cu"`, `"linear"`, or `"qwen4/linear.cu"`).
    /// When omitted / `None`, applies to every audited file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Struct type identifier matched inside the parameter C++ type string.
    pub type_name: String,
    /// Stride in bytes of one array element inside the struct.
    pub stride: u32,
    /// Total byte span of the repeated segment array inside the struct.
    pub array_bytes: u32,
    /// Byte offset (modulo `stride`) -> logical field name (e.g. `0 => "seg.w"`).
    pub fields: BTreeMap<u32, String>,
}

impl AuditStructFieldConfig {
    /// Converts this config entry into a runtime [`StructFieldLayout`].
    #[must_use]
    pub fn to_layout(&self) -> StructFieldLayout {
        StructFieldLayout {
            type_name: self.type_name.clone(),
            stride: self.stride,
            array_bytes: self.array_bytes,
            fields: self.fields.clone(),
        }
    }
}

/// Optional JSON configuration file for `laminar audit --config <json>`, providing drop-in
/// compatibility with Siphon's `pdl_audit.py` (`READ_ONLY`, `READ_ONLY_PER_KERNEL`,
/// `ADDRESS_TABLES`, per-file overrides, and per-file `STRUCT_FIELDS`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditConfig {
    /// When `true`, replace [`DEFAULT_READ_ONLY_PARAMS`] instead of extending them.
    #[serde(default)]
    pub replace_default_read_only: bool,
    /// Global read-only parameter names added across all audited files.
    #[serde(default)]
    pub read_only_params: BTreeSet<String>,
    /// Per-kernel additional read-only parameter names.
    #[serde(default, alias = "read_only_per_kernel")]
    pub per_kernel_read_only: BTreeMap<String, BTreeSet<String>>,
    /// Per-file additional read-only parameter names (keyed by filename, stem, or relative path).
    #[serde(default, alias = "file_read_only_params")]
    pub per_file_read_only: BTreeMap<String, BTreeSet<String>>,
    /// Per-kernel host-written pointer-table parameter names (indirect pre-wait loads allowed).
    #[serde(default, alias = "per_kernel_address_tables")]
    pub address_tables: BTreeMap<String, BTreeSet<String>>,
    /// By-value struct pointer-field layouts (optionally scoped to a specific `.cu` file).
    #[serde(default)]
    pub struct_fields: Vec<AuditStructFieldConfig>,
    /// Additional CUDA include search directories applied when compiling `.cu` files.
    #[serde(default)]
    pub include_dirs: Vec<PathBuf>,
    /// Additional NVCC/NVRTC compiler flags (e.g. `["-DSIPHON_CLUSTER16=1"]`) applied when compiling `.cu` files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_nvcc_flags: Vec<String>,
    /// `.cu` filenames, stems, or relative paths skipped during recursive directory scans.
    #[serde(default)]
    pub exclude_files: Vec<String>,
    /// Optional default spill-byte cap (CLI `--max-spills` overrides when passed explicitly).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_spill_bytes: Option<u32>,
    /// Optional default stack-frame byte cap (CLI `--max-stack` overrides when passed explicitly).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_stack_frame_bytes: Option<u32>,
    /// Optional default per-thread register cap (CLI `--max-regs` overrides when passed explicitly).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_registers: Option<u32>,
    /// Optional default static SMEM cap in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_smem_bytes: Option<usize>,
    /// Optional default toggle for forbidding SASS `LDL`/`STL` and PTX `.local` ops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forbid_local_mem_ops: Option<bool>,
    /// Optional default toggle for PDL pre-wait / `.CONSTANT` checks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_pdl: Option<bool>,
    /// Optional default toggle requiring every kernel to contain an `ACQBULK` / `griddepcontrol.wait`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_pdl_wait: Option<bool>,
    /// Optional default toggle enabling static SASS shared-memory barrier-epoch race checking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_shared_races: Option<bool>,
    /// Optional default toggle allowing `CALL`-guarded zero-spill (`LOCAL:0`) libdevice ABI stack frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_abi_frame: Option<bool>,
}

impl AuditConfig {
    /// Parses an [`AuditConfig`] from a JSON string.
    pub fn from_json_str(raw: &str) -> anyhow::Result<Self> {
        serde_json::from_str(raw).context("failed to parse laminar audit JSON config")
    }

    /// Loads an [`AuditConfig`] from a JSON file path.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read audit config {}", path.display()))?;
        Self::from_json_str(&raw)
            .with_context(|| format!("invalid audit config JSON in {}", path.display()))
    }

    /// Returns `true` if `file_path` matches a file key/pattern by filename, stem, or normalized
    /// path suffix (e.g. `"linear.cu"`, `"linear"`, or `"qwen4/linear.cu"`).
    #[must_use]
    pub fn matches_file(file_path: &Path, pattern: &str) -> bool {
        let norm_pat = pattern.trim().replace('\\', "/");
        let norm_pat = norm_pat.trim_start_matches("./");
        if norm_pat.is_empty() {
            return false;
        }
        let norm_path = file_path.to_string_lossy().replace('\\', "/");
        if norm_path == norm_pat || norm_path.ends_with(&format!("/{norm_pat}")) {
            return true;
        }
        if let Some(fname) = file_path.file_name().and_then(|s| s.to_str())
            && fname == norm_pat
        {
            return true;
        }
        if let Some(stem) = file_path.file_stem().and_then(|s| s.to_str())
            && stem == norm_pat
        {
            return true;
        }
        false
    }

    /// Returns `true` if `file_path` matches any entry in `self.exclude_files`.
    #[must_use]
    pub fn is_file_excluded(&self, file_path: &Path) -> bool {
        self.exclude_files
            .iter()
            .any(|pat| Self::matches_file(file_path, pat))
    }

    /// Applies scalar policy defaults (`max_spill_bytes`, `max_registers`, `check_pdl`, etc.) and
    /// `replace_default_read_only` onto a freshly constructed [`AuditPolicy`] prior to CLI overrides.
    pub fn apply_defaults_to_policy(&self, policy: &mut AuditPolicy) {
        if self.replace_default_read_only {
            policy.read_only_params.clear();
        }
        if let Some(v) = self.max_spill_bytes {
            policy.max_spill_bytes = v;
        }
        if let Some(v) = self.max_stack_frame_bytes {
            policy.max_stack_frame_bytes = v;
        }
        if let Some(v) = self.max_registers {
            policy.max_registers = Some(v);
        }
        if let Some(v) = self.max_smem_bytes {
            policy.max_smem_bytes = Some(v);
        }
        if let Some(v) = self.forbid_local_mem_ops {
            policy.forbid_local_mem_ops = v;
        }
        if let Some(v) = self.check_pdl {
            policy.check_pdl = v;
        }
        if let Some(v) = self.require_pdl_wait {
            policy.require_pdl_wait = v;
        }
        if let Some(v) = self.check_shared_races {
            policy.check_shared_races = v;
        }
        if let Some(v) = self.allow_abi_frame {
            policy.allow_abi_frame = v;
        }
    }

    /// Produces a resolved [`AuditPolicy`] for `file_path` by layering global `read_only_params`,
    /// `per_kernel_read_only`, `address_tables`, matching `per_file_read_only`, and matching
    /// `struct_fields` on top of `base`.
    #[must_use]
    pub fn policy_for_file(&self, base: &AuditPolicy, file_path: Option<&Path>) -> AuditPolicy {
        let mut policy = base.clone();
        policy
            .read_only_params
            .extend(self.read_only_params.iter().cloned());
        for (kernel, params) in &self.per_kernel_read_only {
            policy
                .per_kernel_read_only
                .entry(kernel.clone())
                .or_default()
                .extend(params.iter().cloned());
        }
        for (kernel, tables) in &self.address_tables {
            policy
                .per_kernel_address_tables
                .entry(kernel.clone())
                .or_default()
                .extend(tables.iter().cloned());
        }
        if let Some(fp) = file_path {
            for (file_pat, params) in &self.per_file_read_only {
                if Self::matches_file(fp, file_pat) {
                    policy.read_only_params.extend(params.iter().cloned());
                }
            }
        }
        for sf in &self.struct_fields {
            let applies = sf
                .file
                .as_deref()
                .is_none_or(|pat| file_path.is_some_and(|fp| Self::matches_file(fp, pat)));
            if applies {
                policy.struct_fields.push(sf.to_layout());
            }
        }
        policy
    }
}

/// Recursively discovers all `.cu` source files under `dir` in deterministic sorted order,
/// skipping build/VCS directories (`.git`, `target`, `.pixi`) and any files matched by
/// `config.exclude_files`.
pub fn discover_cuda_sources(
    dir: &Path,
    config: Option<&AuditConfig>,
) -> anyhow::Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        bail!("audit directory does not exist: {}", dir.display());
    }
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let entries = fs::read_dir(&cur)
            .with_context(|| format!("failed to read directory {}", cur.display()))?;
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                if let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && matches!(
                        name,
                        ".git" | "target" | ".pixi" | "node_modules" | "__pycache__"
                    )
                {
                    continue;
                }
                stack.push(path);
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("cu"))
            {
                if config.is_some_and(|cfg| cfg.is_file_excluded(&path)) {
                    continue;
                }
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Lightweight kernel parameter and read-only metadata extracted from a Laminar
/// [`KernelProgram`] for zero-config `.cubin` / `.ptx` auditing.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelAuditContract {
    /// Ordered ABI parameter signatures `(name, is_pointer, cpp_type)`.
    pub params: Vec<(String, bool, String)>,
    /// Parameter names declared read-only (`ArgRole::ReadOnlyWeight`).
    pub read_only_params: BTreeSet<String>,
}

impl KernelAuditContract {
    /// Builds a [`KernelAuditContract`] directly from a [`KernelProgram`].
    #[must_use]
    pub fn from_program(prog: &KernelProgram) -> Self {
        let mut params = Vec::new();
        if let KernelBody::Custom(custom) = &prog.body {
            if custom.param_order.is_empty() {
                for arg in &custom.args {
                    params.push((arg.name.clone(), true, String::new()));
                }
                for (ty, name) in &custom.scalar_params {
                    params.push((name.clone(), false, ty.clone()));
                }
            } else {
                let mut ptr_i = 0usize;
                let mut sca_i = 0usize;
                for &is_ptr in &custom.param_order {
                    if is_ptr {
                        if let Some(arg) = custom.args.get(ptr_i) {
                            params.push((arg.name.clone(), true, String::new()));
                        }
                        ptr_i += 1;
                    } else {
                        if let Some((ty, name)) = custom.scalar_params.get(sca_i) {
                            params.push((name.clone(), false, ty.clone()));
                        }
                        sca_i += 1;
                    }
                }
            }
        }
        Self {
            params,
            read_only_params: prog.read_only_param_names(),
        }
    }
}

/// Configurable enforcement policy for PTX and SASS kernel auditing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent PTX/SASS audit rule toggles"
)]
pub struct AuditPolicy {
    /// Maximum allowed `ptxas` spill bytes (`spill_stores + spill_loads`). Default: `0`.
    pub max_spill_bytes: u32,
    /// Maximum allowed local stack frame bytes (`ptxas` / ELF `EIATTR_FRAME_SIZE`). Default: `0`.
    pub max_stack_frame_bytes: u32,
    /// Reject any kernel containing SASS `LDL`/`STL` or PTX `.local` / `ld.local` / `st.local`.
    pub forbid_local_mem_ops: bool,
    /// Allow `CALL`-guarded ABI call frames when `LOCAL:0` and `spills == 0` (e.g. libdevice `sinf`/`cosf`).
    #[serde(default = "default_true")]
    pub allow_abi_frame: bool,
    /// Optional per-thread 32-bit register ceiling (`None` = unconstrained).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_registers: Option<u32>,
    /// Optional static shared memory ceiling in bytes (`None` = unconstrained).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_smem_bytes: Option<usize>,
    /// Enable PDL safety checks (pre-wait mutable loads + `.CONSTANT` / `ld.global.nc` on mutable params).
    pub check_pdl: bool,
    /// When `true`, fail if the audited kernel contains no `ACQBULK` / `griddepcontrol.wait`.
    pub require_pdl_wait: bool,
    /// Enable static CTA shared-memory barrier-epoch race detection (`LDS`/`STS` on constant
    /// shared scalar offsets across `BAR.SYNC`-free CFG paths and loop back-edges).
    #[serde(default = "default_true")]
    pub check_shared_races: bool,
    /// Enable static PTX-MCM & Blackwell CFG concurrency rules (PDL early-exit CFG completeness,
    /// loop `mbarrier.init` without `mbarrier.inval`, cross-proxy SMEM `fence.proxy.async`,
    /// `tcgen05.alloc` before `griddepcontrol.wait`, and relaxed last-block atomic handoffs).
    #[serde(default = "default_true")]
    pub check_ptx_mcm: bool,
    /// Global read-only parameter names safe for pre-`ACQBULK` and `.CONSTANT` loads.
    pub read_only_params: BTreeSet<String>,
    /// Per-kernel additional read-only parameter names.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_kernel_read_only: BTreeMap<String, BTreeSet<String>>,
    /// Per-kernel host-written pointer-table parameter names (indirect pre-wait loads allowed).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_kernel_address_tables: BTreeMap<String, BTreeSet<String>>,
    /// Optional by-value struct layouts for decoding indexed constant-bank parameter offsets.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub struct_fields: Vec<StructFieldLayout>,
    /// Optional explicit Laminar kernel contracts (from `--lam` files) used to resolve
    /// ELF parameter names and `ArgRole::ReadOnlyWeight` when auditing raw `.cubin` / `.ptx`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub kernel_contracts: BTreeMap<String, KernelAuditContract>,
}

impl Default for AuditPolicy {
    fn default() -> Self {
        Self {
            max_spill_bytes: 0,
            max_stack_frame_bytes: 0,
            forbid_local_mem_ops: true,
            allow_abi_frame: true,
            max_registers: None,
            max_smem_bytes: None,
            check_pdl: true,
            require_pdl_wait: false,
            check_shared_races: true,
            check_ptx_mcm: true,
            read_only_params: DEFAULT_READ_ONLY_PARAMS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            per_kernel_read_only: BTreeMap::new(),
            per_kernel_address_tables: BTreeMap::new(),
            struct_fields: Vec::new(),
            kernel_contracts: BTreeMap::new(),
        }
    }
}

impl AuditPolicy {
    /// Constructs an [`AuditPolicy`] directly from a [`KernelRequirements`] contract and the
    /// resolved read-only argument set inferred from `ArgRole::ReadOnlyWeight`.
    #[must_use]
    pub fn from_requirements(req: &KernelRequirements, read_only_params: BTreeSet<String>) -> Self {
        Self {
            max_spill_bytes: req.max_spill_bytes,
            max_stack_frame_bytes: req.max_stack_frame_bytes,
            forbid_local_mem_ops: req.forbid_local_mem_ops,
            allow_abi_frame: true,
            max_registers: req.max_registers,
            max_smem_bytes: req.max_smem_bytes,
            check_pdl: req.require_pdl_safe,
            require_pdl_wait: false,
            check_shared_races: true,
            check_ptx_mcm: true,
            read_only_params,
            per_kernel_read_only: BTreeMap::new(),
            per_kernel_address_tables: BTreeMap::new(),
            struct_fields: Vec::new(),
            kernel_contracts: BTreeMap::new(),
        }
    }

    /// Registers a Laminar [`KernelProgram`]'s parameter and `ArgRole::ReadOnlyWeight` metadata
    /// for auditing raw `.cubin` / `.ptx` artifacts.
    pub fn register_program(&mut self, prog: &KernelProgram) {
        let contract = KernelAuditContract::from_program(prog);
        if let KernelBody::Custom(custom) = &prog.body
            && custom.op_name != prog.name
        {
            self.kernel_contracts
                .insert(custom.op_name.clone(), contract.clone());
        }
        self.kernel_contracts.insert(prog.name.clone(), contract);
    }

    /// Resolves kernel parameter & read-only metadata from explicitly registered contracts
    /// or Laminar's embedded stdlib registry (`laminar_core::dsl::embedded_program`).
    #[must_use]
    pub fn resolve_contract(&self, kernel_name: &str) -> Option<KernelAuditContract> {
        if let Some(c) = self.kernel_contracts.get(kernel_name) {
            return Some(c.clone());
        }
        laminar_core::dsl::embedded_program(kernel_name)
            .map(|p| KernelAuditContract::from_program(&p))
    }

    /// Returns the effective read-only parameter name set for `kernel_name`.
    #[must_use]
    pub fn read_only_for(&self, kernel_name: &str) -> BTreeSet<String> {
        let mut out = self.read_only_params.clone();
        if let Some(extra) = self.per_kernel_read_only.get(kernel_name) {
            out.extend(extra.iter().cloned());
        }
        out
    }
}

/// Severity / category of an audit finding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViolationKind {
    /// Local stack frame or register spill bytes exceeded `AuditPolicy` limit.
    RegisterSpill,
    /// Disassembled SASS contains `LDL`/`STL` or PTX contains `.local` / `ld.local` / `st.local`.
    LocalMemoryOp,
    /// Register allocation exceeded `max_registers`.
    RegisterLimit,
    /// Static shared memory exceeded `max_smem_bytes`.
    SmemLimit,
    /// Global load reachable before `ACQBULK` / `griddepcontrol.wait` reads a mutable or untraceable pointer.
    PdlPreWaitLoad,
    /// Non-coherent `.CONSTANT` / `ld.global.nc` load reads a mutable parameter.
    PdlNonCoherentLoad,
    /// Required `ACQBULK` / `griddepcontrol.wait` barrier is absent.
    MissingPdlWait,
    /// Constant-offset CTA shared-memory `LDS`/`STS` WAR or RAW hazard within a `BAR.SYNC`-free epoch.
    SharedMemoryRace,
    /// PTX CFG path reaches `ret`/`exit` without traversing `griddepcontrol.wait` in a PDL kernel (`#5088`).
    PdlEarlyExitWithoutWait,
    /// `mbarrier.init` executes inside a CFG loop without a matching `mbarrier.inval` on every back-edge.
    LoopMbarrierInitWithoutInval,
    /// Cross-proxy SMEM access mixes TMA/`tcgen05` async SMEM ops with generic `ld.shared`/`st.shared` without `fence.proxy.async`.
    MissingAsyncProxyFence,
    /// Blackwell `tcgen05.alloc` executes prior to `griddepcontrol.wait` (PDL+TMEM overlap stall).
    Tcgen05AllocBeforePdlWait,
    /// Relaxed `atom.global` / `red.global` guards a grid-wide last-block handoff without `.acq_rel.gpu` / `.release.gpu` (`#5082`).
    RelaxedAtomicGridHandoff,
}

const fn default_true() -> bool {
    true
}

/// One concrete violation detected during PTX or SASS auditing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditViolation {
    /// Violation category.
    pub kind: ViolationKind,
    /// Audit stage (`"ptx"` or `"sass"`).
    pub stage: String,
    /// Kernel function name.
    pub kernel: String,
    /// Optional SASS PC address (`Some(0x140)`) or PTX line number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    /// Human-readable diagnostic explanation.
    pub message: String,
}

/// Static instruction-mix counters extracted from PTX or SASS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionMix {
    /// Total instructions parsed in the kernel.
    pub total_instrs: usize,
    /// Global loads (`LDG` / `UTMALDG` / `ld.global`).
    pub global_loads: usize,
    /// Non-coherent global loads (`.CONSTANT` / `ld.global.nc`).
    pub nc_loads: usize,
    /// Global stores (`STG` / `st.global`).
    pub global_stores: usize,
    /// Shared-memory loads (`LDS` / `LDSM` / `ld.shared`).
    pub shared_loads: usize,
    /// Shared-memory stores (`STS` / `st.shared`).
    pub shared_stores: usize,
    /// Local-memory loads (`LDL` / `ld.local`) — register spill reloads.
    pub local_loads: usize,
    /// Local-memory stores (`STL` / `st.local`) — register spill stores.
    pub local_stores: usize,
    /// Tensor Core MMA instructions (`HMMA`/`IMMA`/`QGMMA`/`OMMA`/`UTCMMA`/`mma.sync`/`tcgen05`).
    pub tensor_core_ops: usize,
    /// 4-way 8-bit integer dot products (`IDP` / `dp4a`).
    pub dp4a_ops: usize,
    /// Synchronization barriers (`BAR` / `SYNCS` / `bar.sync`).
    pub barrier_ops: usize,
    /// PDL `ACQBULK` / `griddepcontrol.wait` instructions.
    pub pdl_wait_ops: usize,
    /// PDL `ENDCOLLECTIVE` / `griddepcontrol.launch_dependents` instructions.
    pub pdl_trigger_ops: usize,
}

/// Per-kernel PTX audit summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PtxKernelAudit {
    /// Kernel entry symbol name.
    pub name: String,
    /// Declared pointer/scalar `.param` names in declaration order.
    pub params: Vec<String>,
    /// Total bytes declared in `.local` stack variables.
    pub local_frame_bytes: u32,
    /// PTX instruction mix counters.
    pub mix: InstructionMix,
    /// Violations detected at PTX level.
    pub violations: Vec<AuditViolation>,
}

/// Full PTX audit report across all `.entry` kernels in a PTX module.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PtxAuditReport {
    /// Per-kernel PTX audit results.
    pub kernels: Vec<PtxKernelAudit>,
    /// `true` iff every kernel has zero PTX violations.
    pub passed: bool,
}

/// Detailed report for a single pre-wait or non-coherent load observed in SASS.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SassLoadTrace {
    /// Hex PC address (e.g. `"0x00c0"`).
    pub addr_hex: String,
    /// Disassembled SASS instruction text.
    pub instruction: String,
    /// Direct pointer parameter names the load address derives from.
    pub params: Vec<String>,
    /// Indirect pointer parameter names loaded through memory (address tables / indices).
    pub indexed_params: Vec<String>,
    /// Any untraceable register/SMEM/shuffle provenance notes.
    pub unknown: Vec<String>,
    /// `true` if this load violates PDL safety.
    pub bad: bool,
}

/// Exact PC + text of a SASS local-memory spill instruction (`LDL` / `STL`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalMemSite {
    /// Hex PC address (e.g. `"0x01a0"`).
    pub addr_hex: String,
    /// Disassembled SASS instruction text.
    pub instruction: String,
}

/// Per-kernel SASS + ELF audit summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SassKernelAudit {
    /// Kernel symbol name.
    pub name: String,
    /// Hardware register count (from ELF `EIATTR_REGCOUNT`, falling back to `ptxas`).
    pub registers: u32,
    /// Local stack frame bytes (from ELF `EIATTR_FRAME_SIZE` / `EIATTR_MIN_STACK_SIZE` / `cuobjdump` / `ptxas`).
    pub frame_size_bytes: u32,
    /// Local memory bytes reported by `cuobjdump --dump-resource-usage` (`LOCAL:<N>`).
    #[serde(default)]
    pub local_bytes: u32,
    /// `true` if `frame_size_bytes > 0` was classified as a zero-spill (`LOCAL:0`) `CALL` ABI frame.
    #[serde(default)]
    pub has_abi_call_frame: bool,
    /// Spill store bytes reported by `ptxas`.
    pub spill_stores_bytes: u32,
    /// Spill load bytes reported by `ptxas`.
    pub spill_loads_bytes: u32,
    /// Static shared memory bytes reported by `ptxas`.
    pub smem_bytes: usize,
    /// Constant-bank-0 base offset of kernel parameters (`EIATTR_PARAM_CBANK`).
    pub param_base: u32,
    /// Whether this kernel contains at least one `ACQBULK` (`griddepcontrol.wait`).
    pub has_pdl_wait: bool,
    /// SASS instruction mix counters.
    pub mix: InstructionMix,
    /// All SASS `LDL` / `STL` spill sites with exact PCs.
    pub local_mem_sites: Vec<LocalMemSite>,
    /// All global loads reachable before `ACQBULK` (when `has_pdl_wait` is true).
    pub pre_wait_loads: Vec<SassLoadTrace>,
    /// All `.CONSTANT` non-coherent loads targeting mutable pointers.
    pub bad_nc_loads: Vec<SassLoadTrace>,
    /// Violations detected at SASS/ELF level.
    pub violations: Vec<AuditViolation>,
}

/// Full SASS + ELF audit report across all kernels in a `.cubin`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SassAuditReport {
    /// Per-kernel SASS audit results.
    pub kernels: Vec<SassKernelAudit>,
    /// `true` iff every kernel has zero SASS/ELF/PTXAS violations.
    pub passed: bool,
}

/// Combined PTX + SASS audit report for a compiled CUDA kernel or module.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CombinedAuditReport {
    /// Optional PTX audit results (present when PTX was compiled or supplied).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ptx: Option<PtxAuditReport>,
    /// Optional SASS/ELF audit results (present when cubin + `cuobjdump` were available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sass: Option<SassAuditReport>,
    /// All flattened violations from both PTX and SASS stages.
    pub violations: Vec<AuditViolation>,
    /// Advisory notes (e.g. if `cuobjdump` was unavailable so only PTX/PTXAS ran).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// `true` iff zero violations were found across all executed stages.
    pub passed: bool,
}

impl CombinedAuditReport {
    /// Total unique kernel entries present across SASS and PTX audit stages.
    #[must_use]
    pub fn kernel_count(&self) -> usize {
        let sass_n = self.sass.as_ref().map_or(0, |s| s.kernels.len());
        let ptx_n = self.ptx.as_ref().map_or(0, |p| p.kernels.len());
        sass_n.max(ptx_n)
    }

    /// Returns a copy of this report filtered to kernels matching `pattern` (exact name,
    /// substring, or comma-separated `*` wildcards).
    #[must_use]
    pub fn filter_kernel(&self, pattern: &str) -> Self {
        let exact_mode = !pattern.contains(',') && !pattern.contains('*');
        let has_exact_ptx = exact_mode
            && self
                .ptx
                .as_ref()
                .is_some_and(|p| p.kernels.iter().any(|k| k.name == pattern));
        let has_exact_sass = exact_mode
            && self
                .sass
                .as_ref()
                .is_some_and(|s| s.kernels.iter().any(|k| k.name == pattern));
        let use_exact = has_exact_ptx || has_exact_sass;
        let matches = |name: &str| {
            if use_exact {
                name == pattern
            } else {
                kernel_pattern_matches(name, pattern)
            }
        };

        let mut violations = Vec::new();
        let ptx = self.ptx.as_ref().map(|p| {
            let kernels: Vec<PtxKernelAudit> = p
                .kernels
                .iter()
                .filter(|k| matches(&k.name))
                .cloned()
                .collect();
            for k in &kernels {
                violations.extend(k.violations.iter().cloned());
            }
            let passed = kernels.iter().all(|k| k.violations.is_empty());
            PtxAuditReport { kernels, passed }
        });
        let sass = self.sass.as_ref().map(|s| {
            let kernels: Vec<SassKernelAudit> = s
                .kernels
                .iter()
                .filter(|k| matches(&k.name))
                .cloned()
                .collect();
            for k in &kernels {
                violations.extend(k.violations.iter().cloned());
            }
            let passed = kernels.iter().all(|k| k.violations.is_empty());
            SassAuditReport { kernels, passed }
        });
        let passed = violations.is_empty();
        Self {
            ptx,
            sass,
            violations,
            notes: self.notes.clone(),
            passed,
        }
    }

    /// Returns a compact single-line rejection reason suitable for autotuner tables, or `None` if passed.
    #[must_use]
    pub fn rejection_summary(&self) -> Option<String> {
        if self.passed {
            return None;
        }
        let msgs: Vec<String> = self
            .violations
            .iter()
            .take(3)
            .map(|v| format!("[{}:{:?}] {}", v.stage, v.kind, v.message))
            .collect();
        let extra = self.violations.len().saturating_sub(3);
        if extra > 0 {
            Some(format!("{} (+{extra} more)", msgs.join("; ")))
        } else {
            Some(msgs.join("; "))
        }
    }

    /// Formats a detailed human-readable audit report covering both PTX and SASS stages.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Formats unified SASS, PTX, verbose spill/PDL details, and verdict summary."
    )]
    pub fn format_report(&self, verbose: bool) -> String {
        let mut out = String::new();
        if let Some(sass) = &self.sass {
            let _ = writeln!(
                out,
                "=== SASS / ELF Binary Audit ({} kernel(s)) ===",
                sass.kernels.len()
            );
            for k in &sass.kernels {
                let status = if k.violations.is_empty() {
                    "PASS"
                } else {
                    "FAIL"
                };
                let pdl_tag = if k.has_pdl_wait {
                    format!(
                        "pdl_wait={} pre_loads={}",
                        k.mix.pdl_wait_ops,
                        k.pre_wait_loads.len()
                    )
                } else {
                    "no_pdl_wait".to_owned()
                };
                let frame_label = if k.has_abi_call_frame && k.frame_size_bytes > 0 {
                    format!("abi_frame={}B", k.frame_size_bytes)
                } else {
                    format!("frame={}B", k.frame_size_bytes)
                };
                let _ = writeln!(
                    out,
                    "  {status:4} {} | regs={} smem={}B {frame_label} local={}B spills={}B (LDL={} STL={}) | MMA={} DP4A={} LDG={} ({pdl_tag})",
                    k.name,
                    k.registers,
                    k.smem_bytes,
                    k.local_bytes,
                    k.spill_stores_bytes + k.spill_loads_bytes,
                    k.mix.local_loads,
                    k.mix.local_stores,
                    k.mix.tensor_core_ops,
                    k.mix.dp4a_ops,
                    k.mix.global_loads,
                );
                if verbose {
                    for site in &k.local_mem_sites {
                        let _ = writeln!(
                            out,
                            "       spill-op: {} {}",
                            site.addr_hex, site.instruction
                        );
                    }
                    for load in &k.pre_wait_loads {
                        let mark = if load.bad { "!" } else { " " };
                        let _ = writeln!(
                            out,
                            "      {mark} pre-wait: {} {} <- [{}]",
                            load.addr_hex,
                            load.instruction,
                            load.params.join(", ")
                        );
                    }
                }
                for v in &k.violations {
                    let loc = v.location.as_deref().unwrap_or("-");
                    let _ = writeln!(out, "      ! [{:?} @ {loc}] {}", v.kind, v.message);
                }
            }
        }
        if let Some(ptx) = &self.ptx {
            let _ = writeln!(
                out,
                "=== PTX Static Audit ({} kernel(s)) ===",
                ptx.kernels.len()
            );
            for k in &ptx.kernels {
                let status = if k.violations.is_empty() {
                    "PASS"
                } else {
                    "FAIL"
                };
                let _ = writeln!(
                    out,
                    "  {status:4} {} | local={}B (ld.local={} st.local={}) | MMA={} DP4A={} LDG={} NC={} pdl_wait={}",
                    k.name,
                    k.local_frame_bytes,
                    k.mix.local_loads,
                    k.mix.local_stores,
                    k.mix.tensor_core_ops,
                    k.mix.dp4a_ops,
                    k.mix.global_loads,
                    k.mix.nc_loads,
                    k.mix.pdl_wait_ops,
                );
                for v in &k.violations {
                    let loc = v.location.as_deref().unwrap_or("-");
                    let _ = writeln!(out, "      ! [{:?} @ {loc}] {}", v.kind, v.message);
                }
            }
        }
        for note in &self.notes {
            let _ = writeln!(out, "note: {note}");
        }
        let verdict = if self.passed { "PASS" } else { "FAIL" };
        let _ = writeln!(
            out,
            "\nAudit verdict: {verdict} ({} violation(s))",
            self.violations.len()
        );
        out
    }
}

// ================================================================================================
// Part 1: PTX Static Auditor
// ================================================================================================

/// Audits raw PTX assembly text for `.local` frames, `ld.local`/`st.local` spills,
/// `ld.global.nc` non-coherent loads on mutable parameters, and pre-`griddepcontrol.wait` loads.
///
/// When `cuda_source` is supplied, positional PTX parameter names (`<fn>_param_0`, ...) are
/// resolved back to their exact C++ parameter names and pointer flags.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Single-pass PTX kernel parser, register provenance tracker, and policy checker."
)]
pub fn audit_ptx_source(
    ptx: &str,
    cuda_source: Option<&str>,
    policy: &AuditPolicy,
) -> PtxAuditReport {
    let sigs = cuda_source
        .map(parse_cuda_kernel_signatures)
        .unwrap_or_default();
    let mut kernels = Vec::new();
    let lines: Vec<&str> = ptx.lines().collect();
    let mut i = 0usize;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(name) = parse_ptx_entry_name(trimmed) {
            let contract = policy.resolve_contract(&name);
            let mut ro_set = policy.read_only_for(&name);
            if let Some(ref c) = contract {
                ro_set.extend(c.read_only_params.iter().cloned());
            }
            let sig_params = sigs.get(&name).or_else(|| {
                contract
                    .as_ref()
                    .filter(|c| !c.params.is_empty())
                    .map(|c| &c.params)
            });
            let mut params: Vec<String> = Vec::new();
            let mut param_canonical: HashMap<String, (String, bool)> = HashMap::new();
            let mut body_start = i;

            // Collect `.param` declarations until the opening `{`.
            let mut param_idx = 0usize;
            while body_start < lines.len() {
                let l = lines[body_start].trim();
                if l.contains(".param")
                    && let Some(raw_pname) = extract_ptx_param_symbol(l)
                {
                    let (clean, is_ptr) =
                        if let Some(sp) = sig_params.and_then(|v| v.get(param_idx)) {
                            (sp.0.clone(), sp.1)
                        } else {
                            let is_64 = l.contains(".u64") || l.contains(".b64");
                            (clean_ptx_param_name(&name, &raw_pname), is_64)
                        };
                    param_canonical.insert(raw_pname, (clean.clone(), is_ptr));
                    params.push(clean);
                    param_idx += 1;
                }
                if l.contains('{') {
                    body_start += 1;
                    break;
                }
                body_start += 1;
            }

            // Walk kernel body tracking brace depth.
            let mut depth: i32 = 1;
            let mut j = body_start;
            let mut mix = InstructionMix::default();
            let mut local_frame_bytes: u32 = 0;
            let mut violations: Vec<AuditViolation> = Vec::new();
            // PTX virtual register -> set of pointer parameter names it derives from.
            let mut reg_origin: HashMap<String, BTreeSet<String>> = HashMap::new();
            let mut pre_wait_loads: Vec<(usize, String, BTreeSet<String>)> = Vec::new();
            let mut nc_loads: Vec<(usize, String, String, BTreeSet<String>)> = Vec::new();
            let mut seen_pdl_wait = false;
            let mut body_lines: Vec<(usize, &str)> = Vec::new();

            while j < lines.len() && depth > 0 {
                let raw_line = lines[j];
                let code = strip_ptx_line_comment(raw_line).trim();
                for ch in code.chars() {
                    if ch == '{' {
                        depth += 1;
                    } else if ch == '}' {
                        depth -= 1;
                    }
                }
                if depth > 0 {
                    body_lines.push((j + 1, raw_line));
                }
                if depth <= 0 || code.is_empty() || code.starts_with('.') {
                    if let Some(bytes) = parse_ptx_local_decl_bytes(code) {
                        local_frame_bytes = local_frame_bytes.saturating_add(bytes);
                        if policy.forbid_local_mem_ops
                            || local_frame_bytes > policy.max_stack_frame_bytes
                        {
                            violations.push(AuditViolation {
                                kind: ViolationKind::LocalMemoryOp,
                                stage: "ptx".to_owned(),
                                kernel: name.clone(),
                                location: Some(format!("line {}", j + 1)),
                                message: format!("PTX local stack allocation ({bytes}B): `{code}`"),
                            });
                        }
                    }
                    j += 1;
                    continue;
                }
                // Strip leading label or predicate guard `@%p1`.
                let stmt = strip_ptx_label_and_pred(code);
                if stmt.is_empty() {
                    j += 1;
                    continue;
                }
                mix.total_instrs += 1;
                let op = stmt.split_whitespace().next().unwrap_or("");

                if op.starts_with("griddepcontrol.wait") {
                    mix.pdl_wait_ops += 1;
                    seen_pdl_wait = true;
                } else if op.starts_with("griddepcontrol.launch_dependents") {
                    mix.pdl_trigger_ops += 1;
                } else if op.starts_with("mma.")
                    || op.starts_with("wgmma.")
                    || op.starts_with("tcgen05.")
                {
                    mix.tensor_core_ops += 1;
                } else if op.starts_with("dp4a.") {
                    mix.dp4a_ops += 1;
                } else if op.starts_with("bar.") || op.starts_with("barrier.") {
                    mix.barrier_ops += 1;
                } else if op.starts_with("ld.local") {
                    mix.local_loads += 1;
                    if policy.forbid_local_mem_ops {
                        violations.push(AuditViolation {
                            kind: ViolationKind::LocalMemoryOp,
                            stage: "ptx".to_owned(),
                            kernel: name.clone(),
                            location: Some(format!("line {}", j + 1)),
                            message: format!("PTX local memory reload (spill): `{stmt}`"),
                        });
                    }
                } else if op.starts_with("st.local") {
                    mix.local_stores += 1;
                    if policy.forbid_local_mem_ops {
                        violations.push(AuditViolation {
                            kind: ViolationKind::LocalMemoryOp,
                            stage: "ptx".to_owned(),
                            kernel: name.clone(),
                            location: Some(format!("line {}", j + 1)),
                            message: format!("PTX local memory store (spill): `{stmt}`"),
                        });
                    }
                } else if op.starts_with("ld.shared") || op.starts_with("ldmatrix.") {
                    mix.shared_loads += 1;
                } else if op.starts_with("st.shared") {
                    mix.shared_stores += 1;
                } else if op.starts_with("st.global") {
                    mix.global_stores += 1;
                }

                // Track pointer register origins through `ld.param` and arithmetic/address ops.
                if op.starts_with("ld.param") {
                    if let (Some(dst), Some(sym)) =
                        (first_ptx_reg(stmt), extract_bracket_symbol(stmt))
                        && let Some((canon, is_ptr)) = param_canonical.get(&sym)
                        && *is_ptr
                    {
                        reg_origin.entry(dst).or_default().insert(canon.clone());
                    }
                } else if op.starts_with("ld.global")
                    || op.starts_with("cp.async.ca.shared.global")
                    || op.starts_with("cp.async.cg.shared.global")
                    || op.starts_with("atom.global")
                {
                    mix.global_loads += 1;
                    let is_nc = op.contains(".nc");
                    if is_nc {
                        mix.nc_loads += 1;
                    }
                    let addr_origins = ptx_origins_in_brackets(stmt, &reg_origin);
                    if !seen_pdl_wait {
                        pre_wait_loads.push((j + 1, stmt.to_owned(), addr_origins.clone()));
                    }
                    if is_nc {
                        nc_loads.push((j + 1, op.to_owned(), stmt.to_owned(), addr_origins));
                    }
                } else if let Some(dst) = first_ptx_reg(stmt) {
                    let mut combined = BTreeSet::new();
                    for src_reg in ptx_regs_after_first(stmt) {
                        if let Some(orig) = reg_origin.get(&src_reg) {
                            combined.extend(orig.iter().cloned());
                        }
                    }
                    if !combined.is_empty() {
                        reg_origin.insert(dst, combined);
                    }
                }

                j += 1;
            }

            if policy.check_pdl && seen_pdl_wait {
                for (line_no, stmt, origins) in pre_wait_loads {
                    let bad_params: Vec<String> = origins
                        .iter()
                        .filter(|p| !ro_set.contains(*p))
                        .cloned()
                        .collect();
                    if !bad_params.is_empty() {
                        violations.push(AuditViolation {
                            kind: ViolationKind::PdlPreWaitLoad,
                            stage: "ptx".to_owned(),
                            kernel: name.clone(),
                            location: Some(format!("line {line_no}")),
                            message: format!(
                                "pre-wait global load reads mutable param(s) [{}]: `{stmt}`",
                                bad_params.join(", ")
                            ),
                        });
                    }
                }
                for (line_no, op, stmt, origins) in nc_loads {
                    let bad_params: Vec<String> = origins
                        .iter()
                        .filter(|p| !ro_set.contains(*p))
                        .cloned()
                        .collect();
                    if !bad_params.is_empty() {
                        violations.push(AuditViolation {
                            kind: ViolationKind::PdlNonCoherentLoad,
                            stage: "ptx".to_owned(),
                            kernel: name.clone(),
                            location: Some(format!("line {line_no}")),
                            message: format!(
                                "non-coherent `{op}` reads mutable param(s) [{}]: `{stmt}`",
                                bad_params.join(", ")
                            ),
                        });
                    }
                }
            }
            if policy.require_pdl_wait && mix.pdl_wait_ops == 0 {
                violations.push(AuditViolation {
                    kind: ViolationKind::MissingPdlWait,
                    stage: "ptx".to_owned(),
                    kernel: name.clone(),
                    location: None,
                    message: "kernel contains no `griddepcontrol.wait` barrier".to_owned(),
                });
            }

            crate::audit_ptx_mcm::audit_ptx_kernel_mcm(&name, &body_lines, policy, &mut violations);

            kernels.push(PtxKernelAudit {
                name,
                params,
                local_frame_bytes,
                mix,
                violations,
            });
            i = j;
            continue;
        }
        i += 1;
    }

    let passed = kernels.iter().all(|k| k.violations.is_empty());
    PtxAuditReport { kernels, passed }
}

fn parse_ptx_entry_name(line: &str) -> Option<String> {
    if !line.contains(".entry") {
        return None;
    }
    let after = line.split(".entry").nth(1)?.trim();
    let name: String = after
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
        .collect();
    if name.is_empty() { None } else { Some(name) }
}

fn extract_ptx_param_symbol(line: &str) -> Option<String> {
    let before = line.split(['[', ',', ')']).next()?.trim();
    let tok = before.split_whitespace().last()?;
    if tok.is_empty() || tok.starts_with('.') {
        None
    } else {
        Some(tok.to_owned())
    }
}

fn clean_ptx_param_name(kernel: &str, raw: &str) -> String {
    let prefix = format!("{kernel}_param_");
    if let Some(rest) = raw.strip_prefix(&prefix) {
        return format!("param_{rest}");
    }
    raw.to_owned()
}

fn strip_ptx_line_comment(line: &str) -> &str {
    line.split("//").next().unwrap_or(line)
}

fn strip_ptx_label_and_pred(line: &str) -> &str {
    let mut s = line.trim();
    if let Some(idx) = s.find(':') {
        let prefix = &s[..idx];
        let after_colon_is_ws_or_end = s
            .as_bytes()
            .get(idx + 1)
            .is_none_or(u8::is_ascii_whitespace);
        if after_colon_is_ws_or_end
            && !prefix.contains(char::is_whitespace)
            && !prefix.contains('[')
        {
            s = s[idx + 1..].trim();
        }
    }
    if s.starts_with('@') {
        s = s
            .split_once(char::is_whitespace)
            .map_or("", |(_, r)| r.trim());
    }
    s.trim_end_matches(';').trim()
}

fn parse_ptx_local_decl_bytes(code: &str) -> Option<u32> {
    if !code.starts_with(".local") {
        return None;
    }
    let elem_bytes: u32 = if code.contains(".b64") || code.contains(".u64") || code.contains(".f64")
    {
        8
    } else if code.contains(".b32") || code.contains(".u32") || code.contains(".f32") {
        4
    } else if code.contains(".b16") || code.contains(".u16") || code.contains(".f16") {
        2
    } else {
        1
    };
    let count: u32 = if let (Some(l), Some(r)) = (code.find('['), code.find(']'))
        && r > l + 1
    {
        code[l + 1..r].trim().parse::<u32>().unwrap_or(1)
    } else {
        1
    };
    Some(elem_bytes.saturating_mul(count))
}

fn extract_bracket_symbol(stmt: &str) -> Option<String> {
    let l = stmt.find('[')?;
    let r = stmt[l + 1..].find(']')? + l + 1;
    let inner = stmt[l + 1..r].trim();
    let sym: String = inner
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
        .collect();
    if sym.is_empty() { None } else { Some(sym) }
}

fn extract_ptx_regs(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            if i > start + 1 {
                out.push(s[start..i].to_owned());
            }
        } else {
            i += 1;
        }
    }
    out
}

fn first_ptx_reg(stmt: &str) -> Option<String> {
    let rest = stmt.split_once(char::is_whitespace)?.1;
    let first_op = rest.split(',').next()?;
    extract_ptx_regs(first_op).into_iter().next()
}

fn ptx_regs_after_first(stmt: &str) -> Vec<String> {
    let Some((_, rest)) = stmt.split_once(char::is_whitespace) else {
        return Vec::new();
    };
    let Some((_, srcs)) = rest.split_once(',') else {
        return Vec::new();
    };
    extract_ptx_regs(srcs)
}

fn ptx_origins_in_brackets(
    stmt: &str,
    reg_origin: &HashMap<String, BTreeSet<String>>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if let Some(l) = stmt.find('[')
        && let Some(rel_r) = stmt[l + 1..].find(']')
    {
        let inner = &stmt[l + 1..l + 1 + rel_r];
        for reg in extract_ptx_regs(inner) {
            if let Some(orig) = reg_origin.get(&reg) {
                out.extend(orig.iter().cloned());
            }
        }
    }
    out
}

// ================================================================================================
// Part 2: SASS + ELF Binary Auditor (full Rust port & superset of `pdl_audit.py`)
// ================================================================================================

#[derive(Clone, Debug)]
struct SassInstr {
    addr: u32,
    pred: Option<String>,
    op: String,
    base: String,
    operands: Vec<String>,
    text: String,
}

#[derive(Clone, Debug)]
struct ElfParam {
    ordinal: u32,
    offset: u32,
    size: u32,
    name: String,
    is_pointer: bool,
    cpp_type: String,
}

#[derive(Clone, Debug, Default)]
struct ElfKernelMeta {
    param_base: u32,
    params: Vec<ElfParam>,
    regcount: Option<u32>,
    frame_size: u32,
    min_stack_size: u32,
}

/// Parses `extern "C" __global__ void <name>(...)` (and plain `__global__ void <name>(...)`)
/// parameter signatures from CUDA C++ source text so SASS constant-bank parameter offsets map
/// cleanly onto source parameter names and pointer types.
#[must_use]
pub fn parse_cuda_kernel_signatures(source: &str) -> HashMap<String, Vec<(String, bool, String)>> {
    let cleaned = strip_c_comments(source);
    let mut out = HashMap::new();
    let mut search_from = 0usize;

    while let Some(rel_idx) = cleaned[search_from..].find("__global__") {
        let start = search_from + rel_idx + "__global__".len();
        let tail = &cleaned[start..];
        let stop = tail.find(['{', ';']).unwrap_or(tail.len());
        let header = strip_launch_bounds_and_attrs(&tail[..stop]);
        if let Some(open_paren) = header.find('(') {
            let before = header[..open_paren].trim();
            if let Some(name) = last_identifier(before) {
                let mut depth = 0i32;
                let mut close_paren = None;
                for (off, ch) in header[open_paren..].char_indices() {
                    if ch == '(' {
                        depth += 1;
                    } else if ch == ')' {
                        depth -= 1;
                        if depth == 0 {
                            close_paren = Some(open_paren + off);
                            break;
                        }
                    }
                }
                if let Some(close) = close_paren {
                    let param_str = &header[open_paren + 1..close];
                    let mut params = Vec::new();
                    for raw in split_top_level_commas(param_str) {
                        let p = raw.trim();
                        if p.is_empty() || p == "void" {
                            continue;
                        }
                        // Strip default argument `= ...` if present.
                        let p = p.split('=').next().unwrap_or(p).trim();
                        if let Some(ident) = last_identifier(p) {
                            let is_ptr = p.contains('*');
                            let ty = p
                                .rfind(&ident)
                                .map_or_else(String::new, |idx| p[..idx].trim().to_owned());
                            params.push((ident, is_ptr, ty));
                        }
                    }
                    out.insert(name, params);
                }
            }
        }
        search_from = start;
    }
    out
}

fn strip_c_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn strip_launch_bounds_and_attrs(header: &str) -> String {
    let mut s = header.to_owned();
    for needle in ["__launch_bounds__", "__attribute__", "__cluster_dims__"] {
        while let Some(pos) = s.find(needle) {
            let after = &s[pos + needle.len()..];
            if let Some(open) = after.find('(') {
                let mut depth = 0i32;
                let mut end = None;
                for (off, ch) in after[open..].char_indices() {
                    if ch == '(' {
                        depth += 1;
                    } else if ch == ')' {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(pos + needle.len() + open + off + 1);
                            break;
                        }
                    }
                }
                if let Some(e) = end {
                    s.replace_range(pos..e, " ");
                    continue;
                }
            }
            break;
        }
    }
    s
}

fn last_identifier(s: &str) -> Option<String> {
    s.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .rfind(|tok| !tok.is_empty())
        .map(ToOwned::to_owned)
}

fn split_top_level_commas(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in text.chars() {
        match ch {
            '(' | '<' | '[' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | '>' | ']' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                parts.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur);
    }
    parts
}

/// Parses `cuobjdump -sass` output into per-function instruction streams.
fn parse_sass_disassembly(text: &str) -> BTreeMap<String, Vec<SassInstr>> {
    let mut funcs: BTreeMap<String, Vec<SassInstr>> = BTreeMap::new();
    let mut cur_name: Option<String> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Function :") {
            let fname = rest.split_whitespace().next().unwrap_or("").to_owned();
            if !fname.is_empty() {
                funcs.entry(fname.clone()).or_default();
                cur_name = Some(fname);
            }
            continue;
        }
        let Some(ref fname) = cur_name else {
            continue;
        };
        let Some(ins) = parse_sass_line(line) else {
            continue;
        };
        if let Some(list) = funcs.get_mut(fname) {
            list.push(ins);
        }
    }
    funcs
}

fn parse_sass_line(line: &str) -> Option<SassInstr> {
    // Expected pattern: `/*00a0*/  @P0 LDG.E R4, [R8.64] ;  /* 0x... */`
    let open = line.find("/*")?;
    let close = line[open + 2..].find("*/")? + open + 2;
    let addr_hex = line[open + 2..close].trim();
    if addr_hex.len() < 4 || !addr_hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let addr = u32::from_str_radix(addr_hex, 16).ok()?;
    let after_addr = &line[close + 2..];
    let semi = after_addr.find(';')?;
    let body_full = after_addr[..semi].trim();
    if body_full.is_empty() {
        return None;
    }

    let mut rest = body_full;
    let pred = if rest.starts_with('@') {
        let (p, tail) = rest.split_once(char::is_whitespace)?;
        rest = tail.trim();
        Some(p.to_owned())
    } else {
        None
    };

    let (op, operand_str) = match rest.split_once(char::is_whitespace) {
        Some((o, tail)) => (o.to_owned(), tail.trim()),
        None => (rest.to_owned(), ""),
    };
    let base = op.split('.').next().unwrap_or(&op).to_owned();
    let operands = if operand_str.is_empty() {
        Vec::new()
    } else {
        split_top_level_commas(operand_str)
            .into_iter()
            .map(|o| o.trim().to_owned())
            .collect()
    };

    Some(SassInstr {
        addr,
        pred,
        op,
        base,
        operands,
        text: body_full.to_owned(),
    })
}

/// Parses `cuobjdump -elf` `.nv.info.<fn>` metadata (`EIATTR_PARAM_CBANK`, `EIATTR_KPARAM_INFO`,
/// `EIATTR_REGCOUNT`, `EIATTR_FRAME_SIZE`, `EIATTR_MIN_STACK_SIZE`).
fn parse_elf_metadata(elf_text: &str) -> HashMap<String, ElfKernelMeta> {
    let mut out: HashMap<String, ElfKernelMeta> = HashMap::new();
    let mut cur: Option<String> = None;
    let mut pending_attr: Option<&'static str> = None;

    for line in elf_text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(".nv.info.") {
            let fname = rest.split_whitespace().next().unwrap_or("").to_owned();
            if !fname.is_empty() {
                out.entry(fname.clone()).or_insert_with(|| ElfKernelMeta {
                    param_base: DEFAULT_PARAM_BASE,
                    ..ElfKernelMeta::default()
                });
                cur = Some(fname);
                pending_attr = None;
                continue;
            }
        } else if trimmed.starts_with('.') && !trimmed.starts_with(".nv.info.") {
            cur = None;
            pending_attr = None;
            continue;
        }

        let Some(ref fname) = cur else {
            continue;
        };
        let meta = out.get_mut(fname).expect("inserted above");

        if trimmed.contains("EIATTR_PARAM_CBANK") {
            pending_attr = Some("cbank");
            continue;
        }
        if trimmed.contains("EIATTR_FRAME_SIZE") {
            pending_attr = Some("frame");
            continue;
        }
        if trimmed.contains("EIATTR_MIN_STACK_SIZE") {
            pending_attr = Some("min_stack");
            continue;
        }
        if trimmed.contains("EIATTR_REGCOUNT") {
            pending_attr = Some("regcount");
            continue;
        }

        if let Some(attr) = pending_attr
            && trimmed.contains("Value:")
        {
            let hexes = extract_hex_tokens(trimmed);
            match attr {
                "cbank" if hexes.len() >= 2 => {
                    meta.param_base = hexes[1] & 0xFFFF;
                }
                "frame" if !hexes.is_empty() => {
                    meta.frame_size = meta.frame_size.max(*hexes.last().unwrap_or(&0));
                }
                "min_stack" if !hexes.is_empty() => {
                    meta.min_stack_size = meta.min_stack_size.max(*hexes.last().unwrap_or(&0));
                }
                "regcount" if !hexes.is_empty() => {
                    meta.regcount = Some(*hexes.last().unwrap_or(&0));
                }
                _ => {}
            }
            pending_attr = None;
            continue;
        }

        if trimmed.contains("Ordinal")
            && trimmed.contains("Offset")
            && trimmed.contains("Size")
            && let Some((ord, off, sz)) = parse_kparam_info_line(trimmed)
        {
            meta.params.push(ElfParam {
                ordinal: ord,
                offset: off,
                size: sz,
                name: format!("param_{ord}"),
                is_pointer: sz == 8,
                cpp_type: String::new(),
            });
        }
    }

    for meta in out.values_mut() {
        meta.params.sort_by_key(|p| p.ordinal);
    }
    out
}

fn extract_hex_tokens(s: &str) -> Vec<u32> {
    let mut vals = Vec::new();
    let mut rest = s;
    while let Some(idx) = rest.find("0x") {
        let after = &rest[idx + 2..];
        let hex: String = after.chars().take_while(char::is_ascii_hexdigit).collect();
        if !hex.is_empty()
            && let Ok(v) = u32::from_str_radix(&hex, 16)
        {
            vals.push(v);
        }
        rest = &after[hex.len()..];
    }
    vals
}

fn parse_kparam_info_line(line: &str) -> Option<(u32, u32, u32)> {
    let parse_field = |key: &str| -> Option<u32> {
        let idx = line.find(key)?;
        extract_hex_tokens(&line[idx + key.len()..])
            .into_iter()
            .next()
    };
    Some((
        parse_field("Ordinal")?,
        parse_field("Offset")?,
        parse_field("Size")?,
    ))
}

fn is_sass_load(ins: &SassInstr) -> bool {
    SASS_LOAD_OPS.contains(&ins.base.as_str())
}

fn is_sass_wait(ins: &SassInstr) -> bool {
    ins.base == SASS_WAIT_OP
}

fn is_sass_cta_barrier(ins: &SassInstr) -> bool {
    ins.base == "BAR"
        || ins.op.starts_with("SYNCS.PHASECHK")
        || ins.op.starts_with("SYNCS.EXCH")
        || ins.op.starts_with("MBARRIER")
}

/// Parses a CTA-wide constant shared-memory offset from SASS `LDS*` / `STS*` operands
/// (e.g. `[RZ+0x804]`, `[RZ]`, `[0x400]`, `[URZ+0x804]`). Returns `Some((offset, width_bytes))`
/// only when the base address is thread-invariant zero (`RZ`/`URZ` or omitted), avoiding false
/// positives on disjoint per-thread array indexing (`[R12+0x4]`).
fn parse_const_smem_access(ins: &SassInstr) -> Option<(bool, u32, u32)> {
    let is_store = match ins.base.as_str() {
        "LDS" => false,
        "STS" => true,
        _ => return None,
    };
    let addr = address_operand(ins);
    let inner = addr.trim().strip_prefix('[')?.strip_suffix(']')?.trim();
    let offset = if inner == "RZ" || inner == "URZ" {
        0u32
    } else if let Some(rest) = inner
        .strip_prefix("RZ+")
        .or_else(|| inner.strip_prefix("URZ+"))
    {
        let r = rest.trim();
        if let Some(hex) = r.strip_prefix("0x") {
            u32::from_str_radix(hex, 16).ok()?
        } else {
            r.parse::<u32>().ok()?
        }
    } else if let Some(hex) = inner.strip_prefix("0x") {
        u32::from_str_radix(hex, 16).ok()?
    } else if inner.chars().all(|c| c.is_ascii_digit()) && !inner.is_empty() {
        inner.parse::<u32>().ok()?
    } else {
        return None;
    };
    let width = if ins.op.contains(".128") || ins.op.contains(".U128") {
        16
    } else if ins.op.contains(".64") || ins.op.contains(".U64") {
        8
    } else if ins.op.contains(".16") || ins.op.contains(".U16") || ins.op.contains(".S16") {
        2
    } else if ins.op.contains(".8") || ins.op.contains(".U8") || ins.op.contains(".S8") {
        1
    } else {
        4
    };
    Some((is_store, offset, width))
}

fn normalized_guard_pred(ins: &SassInstr) -> Option<&str> {
    ins.pred.as_deref().filter(|&p| p != "@PT")
}

/// Static CTA shared-memory barrier-epoch race check over the SASS CFG.
///
/// Flags any constant-offset `LDS` and `STS` whose byte intervals overlap and are mutually
/// reachable along a `BAR.SYNC`-free CFG path (including loop back-edges), whenever they do
/// not share the exact same non-trivial guard predicate (which protects single-thread read-modify-write
/// blocks like `if (tid == 0) { s_rem = s_rem - 1; }`).
fn audit_sass_shared_races(
    instrs: &[SassInstr],
    addr_to_idx: &HashMap<u32, usize>,
    kernel_name: &str,
) -> Vec<AuditViolation> {
    let mut accesses: Vec<(usize, bool, u32, u32)> = Vec::new();
    for (idx, ins) in instrs.iter().enumerate() {
        if let Some((is_store, off, width)) = parse_const_smem_access(ins) {
            accesses.push((idx, is_store, off, width));
        }
    }
    if accesses.len() < 2 {
        return Vec::new();
    }
    let access_by_idx: HashMap<usize, (bool, u32, u32)> = accesses
        .iter()
        .map(|&(idx, is_store, off, width)| (idx, (is_store, off, width)))
        .collect();

    let mut violations = Vec::new();
    let mut reported: HashSet<(usize, usize)> = HashSet::new();

    for &(src_idx, src_store, src_off, src_w) in &accesses {
        let src_end = src_off.saturating_add(src_w);
        let src_pred = normalized_guard_pred(&instrs[src_idx]);
        let mut seen = HashSet::new();
        let mut stack = sass_successors(instrs, src_idx, addr_to_idx, false);
        while let Some(cur) = stack.pop() {
            if cur >= instrs.len() || !seen.insert(cur) {
                continue;
            }
            if is_sass_cta_barrier(&instrs[cur]) {
                continue;
            }
            if cur != src_idx
                && let Some(&(dst_store, dst_off, dst_w)) = access_by_idx.get(&cur)
            {
                let dst_end = dst_off.saturating_add(dst_w);
                let overlaps = src_off < dst_end && dst_off < src_end;
                let conflicting_kind = src_store != dst_store;
                let dst_pred = normalized_guard_pred(&instrs[cur]);
                // Same non-trivial predicate guard (e.g. both `@P0` in `if (tid == 0)`) is a
                // single-lane read-modify-write, not a cross-warp race.
                let same_guard = src_pred.is_some() && src_pred == dst_pred;
                if overlaps && conflicting_kind && !same_guard && reported.insert((src_idx, cur)) {
                    let hazard = if src_store { "RAW" } else { "WAR" };
                    let backedge = if cur <= src_idx {
                        " across loop back-edge (missing trailing BAR.SYNC)"
                    } else {
                        " within same BAR.SYNC-free epoch"
                    };
                    violations.push(AuditViolation {
                        kind: ViolationKind::SharedMemoryRace,
                        stage: "sass".to_owned(),
                        kernel: kernel_name.to_owned(),
                        location: Some(format!("{:#06x}", instrs[src_idx].addr)),
                        message: format!(
                            "potential {hazard} shared-memory race at __shared__+{src_off:#x}: `{}` ({:#06x}) -> `{}` ({:#06x}){backedge}",
                            instrs[src_idx].text,
                            instrs[src_idx].addr,
                            instrs[cur].text,
                            instrs[cur].addr,
                        ),
                    });
                }
            }
            stack.extend(sass_successors(instrs, cur, addr_to_idx, false));
        }
    }
    violations
}

fn is_pred_operand(o: &str) -> bool {
    let s = o.trim().trim_start_matches('!');
    let s = s.strip_prefix('U').unwrap_or(s);
    if s == "PT" {
        return true;
    }
    if let Some(d) = s.strip_prefix('P') {
        return d.len() == 1 && d.as_bytes()[0].is_ascii_digit();
    }
    false
}

fn is_unconditional(ins: &SassInstr) -> bool {
    let pred_guarded = ins.pred.as_deref().is_some_and(|p| p != "@PT");
    let op_guarded = matches!(ins.base.as_str(), "BRA" | "JMP" | "EXIT" | "RET")
        && ins.operands.iter().any(|o| is_pred_operand(o));
    !(pred_guarded || op_guarded)
}

fn branch_target_addr(ins: &SassInstr) -> Option<u32> {
    for o in ins.operands.iter().rev() {
        let s = o
            .trim()
            .trim_start_matches('`')
            .trim_matches(|c| c == '(' || c == ')');
        if let Some(hex) = s.strip_prefix("0x")
            && !hex.is_empty()
            && hex.chars().all(|c| c.is_ascii_hexdigit())
            && let Ok(v) = u32::from_str_radix(hex, 16)
        {
            return Some(v);
        }
    }
    None
}

fn sass_successors(
    instrs: &[SassInstr],
    i: usize,
    addr_to_idx: &HashMap<u32, usize>,
    assume_pdl: bool,
) -> Vec<usize> {
    let ins = &instrs[i];
    let nxt = if i + 1 < instrs.len() {
        vec![i + 1]
    } else {
        Vec::new()
    };
    match ins.base.as_str() {
        "EXIT" | "RET" | "BPT" | "KILL" => {
            if is_unconditional(ins) {
                Vec::new()
            } else {
                nxt
            }
        }
        "BRA" | "JMP" | "CALL" | "BRX" | "JMX" => {
            let Some(tgt_addr) = branch_target_addr(ins) else {
                // Indirect branch (e.g. switch table): fall through conservatively.
                return nxt;
            };
            let Some(&t) = addr_to_idx.get(&tgt_addr) else {
                return nxt;
            };
            if ins.base == "CALL" {
                let mut res = vec![t];
                res.extend(nxt);
                return res;
            }
            if is_unconditional(ins) {
                return vec![t];
            }
            // Conditional branch skipping strictly over ACQBULK is only taken when PDL is off.
            if assume_pdl
                && t > i
                && instrs[i + 1..t].iter().any(is_sass_wait)
                && !instrs[i + 1..t]
                    .iter()
                    .any(|x| matches!(x.base.as_str(), "BRA" | "EXIT" | "RET"))
            {
                return nxt;
            }
            let mut res = vec![t];
            res.extend(nxt);
            res
        }
        _ => nxt,
    }
}

fn compute_pre_wait_indices(
    instrs: &[SassInstr],
    addr_to_idx: &HashMap<u32, usize>,
) -> HashSet<usize> {
    let mut seen = HashSet::new();
    let mut stack = vec![0usize];
    while let Some(i) = stack.pop() {
        if i >= instrs.len() || !seen.insert(i) {
            continue;
        }
        if is_sass_wait(&instrs[i]) {
            continue;
        }
        stack.extend(sass_successors(instrs, i, addr_to_idx, true));
    }
    seen.into_iter()
        .filter(|&i| !is_sass_wait(&instrs[i]))
        .collect()
}

fn extract_sass_regs(operand: &str) -> Vec<String> {
    let mut regs = Vec::new();
    let bytes = operand.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let prev_ok = i == 0
            || !(bytes[i - 1].is_ascii_alphanumeric()
                || bytes[i - 1] == b'_'
                || bytes[i - 1] == b'.');
        if prev_ok
            && (bytes[i] == b'R'
                || (bytes[i] == b'U' && i + 1 < bytes.len() && bytes[i + 1] == b'R'))
        {
            let (kind, num_start) = if bytes[i] == b'U' {
                ("UR", i + 2)
            } else {
                ("R", i + 1)
            };
            let mut j = num_start;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > num_start
                && let Ok(num) = operand[num_start..j].parse::<u32>()
            {
                let mut width = 1u32;
                let rest = &operand[j..];
                if rest.starts_with(".128") {
                    width = 4;
                    j += 4;
                } else if rest.starts_with(".64") {
                    width = 2;
                    j += 3;
                }
                if !(kind == "R" && num == 255) {
                    for k in 0..width {
                        regs.push(format!("{kind}{}", num + k));
                    }
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    regs
}

fn dest_operand_index(ins: &SassInstr) -> usize {
    if matches!(ins.base.as_str(), "LOP3" | "ULOP3")
        && ins.operands.len() >= 2
        && is_pred_operand(&ins.operands[0])
    {
        return 1;
    }
    0
}

fn dest_regs(ins: &SassInstr) -> Vec<String> {
    if ins.base == "STL" && !ins.operands.is_empty() {
        return vec![format!("L:{}", ins.operands[0])];
    }
    if ins.operands.is_empty()
        || matches!(
            ins.base.as_str(),
            "ST" | "STG" | "STS" | "STL" | "BRA" | "RED" | "REDG" | "BAR" | "LDGSTS"
        )
    {
        return Vec::new();
    }
    let idx = dest_operand_index(ins);
    let Some(first) = ins.operands.get(idx) else {
        return Vec::new();
    };
    let trimmed = first.trim();
    let (kind, rest) = if let Some(r) = trimmed.strip_prefix("UR") {
        ("UR", r)
    } else if let Some(r) = trimmed.strip_prefix('R') {
        ("R", r)
    } else {
        return Vec::new();
    };
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() {
        return Vec::new();
    }
    let Ok(num) = digits.parse::<u32>() else {
        return Vec::new();
    };
    if kind == "R" && num == 255 {
        return Vec::new();
    }
    let width = if ins.op.contains(".128") {
        4
    } else if ins.op.contains(".64") || ins.op.contains("WIDE") || ins.base == "CS2R" {
        2
    } else {
        1
    };
    (0..width).map(|k| format!("{kind}{}", num + k)).collect()
}

fn address_operand(ins: &SassInstr) -> &str {
    for o in &ins.operands {
        if let Some(after) = o.strip_prefix("desc[")
            && let Some(close) = after.find(']')
        {
            return &after[close + 1..];
        }
    }
    for o in &ins.operands {
        if o.starts_with('[') {
            return o.as_str();
        }
    }
    for o in ins.operands.iter().skip(1) {
        if let Some(idx) = o.find('[') {
            return &o[idx..];
        }
    }
    ""
}

/// Extracts `(optional_index_reg, hex_offset)` occurrences of `c[0x0][URx+0x380]` or `c[0x0][0x380]`.
fn extract_cbank0_refs(operand: &str) -> Vec<(Option<String>, u32)> {
    let mut out = Vec::new();
    let mut rest = operand;
    while let Some(pos) = rest.find("c[0x0][") {
        let after = &rest[pos + "c[0x0][".len()..];
        let Some(close) = after.find(']') else {
            break;
        };
        let inner = after[..close].trim();
        if let Some((lhs, rhs)) = inner.split_once('+') {
            if let Some(hex) = rhs.trim().strip_prefix("0x")
                && let Ok(off) = u32::from_str_radix(hex, 16)
            {
                out.push((Some(lhs.trim().to_owned()), off));
            }
        } else if let Some(hex) = inner.strip_prefix("0x")
            && let Ok(off) = u32::from_str_radix(hex, 16)
        {
            out.push((None, off));
        }
        rest = &after[close + 1..];
    }
    out
}

fn parse_signed_hex_imm(s: &str) -> Option<i64> {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("-0x") {
        i64::from_str_radix(rest, 16).ok().map(|v| -v)
    } else if let Some(rest) = t.strip_prefix("0x") {
        i64::from_str_radix(rest, 16).ok()
    } else {
        None
    }
}

struct SassTracer<'a> {
    instrs: &'a [SassInstr],
    param_base: u32,
    preds: Vec<Vec<usize>>,
    dests: Vec<Vec<String>>,
    reach_memo: HashMap<(usize, String), (Vec<usize>, bool)>,
}

struct RegOrigin {
    params: BTreeSet<u32>,
    loaded: BTreeSet<u32>,
    unknown: Vec<String>,
}

impl<'a> SassTracer<'a> {
    fn new(instrs: &'a [SassInstr], param_base: u32, addr_to_idx: &HashMap<u32, usize>) -> Self {
        let mut preds = vec![Vec::new(); instrs.len()];
        for n in 0..instrs.len() {
            for m in sass_successors(instrs, n, addr_to_idx, false) {
                preds[m].push(n);
            }
        }
        let dests = instrs.iter().map(dest_regs).collect();
        Self {
            instrs,
            param_base,
            preds,
            dests,
            reach_memo: HashMap::new(),
        }
    }

    fn reaching(&mut self, pos: usize, reg: &str) -> (Vec<usize>, bool) {
        let key = (pos, reg.to_owned());
        if let Some(cached) = self.reach_memo.get(&key) {
            return cached.clone();
        }
        let mut found = Vec::new();
        let mut entry = pos == 0;
        let guard = self.instrs[pos].pred.as_deref();
        let mut seen = HashSet::new();
        let mut stack = self.preds[pos].clone();
        while let Some(n) = stack.pop() {
            if !seen.insert(n) {
                continue;
            }
            if self.dests[n].iter().any(|r| r == reg) {
                found.push(n);
                let d = &self.instrs[n];
                if is_unconditional(d) || (guard.is_some() && d.pred.as_deref() == guard) {
                    continue;
                }
            }
            if n == 0 {
                entry = true;
            }
            stack.extend(self.preds[n].iter().copied());
        }
        self.reach_memo.insert(key, (found.clone(), entry));
        (found, entry)
    }

    fn index_values(&mut self, pos: usize, reg: &str, depth: usize) -> Option<BTreeSet<i64>> {
        if depth > 8 || reg.starts_with("UR") {
            return None;
        }
        let (found, entry) = self.reaching(pos, reg);
        if entry || found.is_empty() {
            return None;
        }
        let mut vals = BTreeSet::new();
        for j in found {
            let d = &self.instrs[j];
            let srcs: &[String] = match d.base.as_str() {
                "MOV" if d.operands.len() >= 2 => &d.operands[1..2],
                "SEL" if d.operands.len() >= 3 => &d.operands[1..3],
                _ => return None,
            };
            for src in srcs {
                if let Some(imm) = parse_signed_hex_imm(src) {
                    vals.insert(imm);
                } else {
                    let rs = extract_sass_regs(src);
                    if let Some(first_r) = rs.first()
                        && first_r.starts_with('R')
                    {
                        let sub = self.index_values(j, first_r, depth + 1)?;
                        vals.extend(sub);
                    } else {
                        return None;
                    }
                }
            }
        }
        Some(vals)
    }

    fn trace_regs(&mut self, pos: usize, regs: Vec<String>) -> RegOrigin {
        let mut params = BTreeSet::new();
        let mut loaded = BTreeSet::new();
        let mut unknown: Vec<String> = Vec::new();
        let mut seen_defs: HashSet<(usize, bool)> = HashSet::new();
        let mut seen_uses: HashSet<(usize, String, bool)> = HashSet::new();
        let mut work: Vec<(usize, String, bool)> =
            regs.into_iter().map(|r| (pos, r, false)).collect();

        while let Some((at, reg, via_load)) = work.pop() {
            if !seen_uses.insert((at, reg.clone(), via_load)) {
                continue;
            }
            let (found, entry) = self.reaching(at, &reg);
            if entry && !reg.starts_with("L:") {
                let msg = format!("{reg} may be undefined at {:#x}", self.instrs[at].addr);
                if !unknown.contains(&msg) {
                    unknown.push(msg);
                }
            }
            for j in found {
                if !seen_defs.insert((j, via_load)) {
                    continue;
                }
                let d = &self.instrs[j];
                if d.base == "LDL" {
                    work.push((j, format!("L:{}", address_operand(d)), via_load));
                } else if d.base == "STL" {
                    if let Some(src_op) = d.operands.get(1) {
                        for r in extract_sass_regs(src_op) {
                            work.push((j, r, via_load));
                        }
                    }
                } else if matches!(d.base.as_str(), "LDS" | "LDSM" | "SHFL") {
                    let msg = format!("loaded by {} at {:#x}", d.text, d.addr);
                    if !unknown.contains(&msg) {
                        unknown.push(msg);
                    }
                } else if is_sass_load(d) {
                    for r in extract_sass_regs(address_operand(d)) {
                        work.push((j, r, true));
                    }
                } else {
                    let start_op = dest_operand_index(d) + 1;
                    for o in d.operands.iter().skip(start_op) {
                        for (idx_reg, c_off) in extract_cbank0_refs(o) {
                            let steps: Vec<i64> = idx_reg
                                .as_deref()
                                .and_then(|r| self.index_values(j, r, 0))
                                .filter(|s| !s.is_empty())
                                .map_or_else(|| vec![0], |s| s.into_iter().collect());
                            for step in steps {
                                let abs_off = i64::from(c_off) + step - i64::from(self.param_base);
                                if let Ok(off_u32) = u32::try_from(abs_off) {
                                    if via_load {
                                        loaded.insert(off_u32);
                                    } else {
                                        params.insert(off_u32);
                                    }
                                }
                            }
                        }
                        if !o.starts_with("desc[") {
                            for r in extract_sass_regs(o) {
                                work.push((j, r, via_load));
                            }
                        }
                    }
                }
            }
        }

        RegOrigin {
            params,
            loaded,
            unknown,
        }
    }
}

fn resolve_param_at(
    params: &[ElfParam],
    off: u32,
    struct_fields: &[StructFieldLayout],
) -> Option<(String, bool)> {
    for p in params {
        if off >= p.offset && off < p.offset + p.size {
            if let Some(layout) = struct_fields
                .iter()
                .find(|sf| p.cpp_type.contains(&sf.type_name))
            {
                let rel = off - p.offset;
                if rel < layout.array_bytes
                    && let Some(field_name) = layout.fields.get(&(rel % layout.stride))
                {
                    return Some((format!("{}.{field_name}", p.name), true));
                }
                return Some((format!("{}+{rel:#x}", p.name), false));
            }
            return Some((p.name.clone(), p.is_pointer));
        }
    }
    None
}

fn resolve_pointer_names(
    params: &[ElfParam],
    offsets: &BTreeSet<u32>,
    struct_fields: &[StructFieldLayout],
) -> Vec<String> {
    let mut names = BTreeSet::new();
    for &off in offsets {
        if let Some((name, is_ptr)) = resolve_param_at(params, off, struct_fields)
            && is_ptr
        {
            names.insert(name);
        }
    }
    names.into_iter().collect()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ResourceUsage {
    registers: Option<u32>,
    stack_bytes: u32,
    shared_bytes: usize,
    local_bytes: u32,
}

/// Parses `cuobjdump --dump-resource-usage <cubin>` output into per-function resource stats
/// (`REG`, `STACK`, `SHARED`, `LOCAL`), which are accurate across Hopper and Blackwell cubins
/// where ELF `.nv.info` may omit `EIATTR_REGCOUNT` or static shared-memory sizes.
fn parse_resource_usage(text: &str) -> HashMap<String, ResourceUsage> {
    let mut out: HashMap<String, ResourceUsage> = HashMap::new();
    let mut cur: Option<String> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Function ") {
            let fname = rest
                .trim_end_matches(':')
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_end_matches(':')
                .to_owned();
            if !fname.is_empty() {
                out.entry(fname.clone()).or_default();
                cur = Some(fname);
            }
            continue;
        }
        let Some(ref fname) = cur else {
            continue;
        };
        let entry = out.entry(fname.clone()).or_default();
        for tok in trimmed.split_whitespace() {
            if let Some(val) = tok.strip_prefix("REG:")
                && let Ok(n) = val.parse::<u32>()
            {
                entry.registers = Some(n);
            } else if let Some(val) = tok.strip_prefix("STACK:")
                && let Ok(n) = val.parse::<u32>()
            {
                entry.stack_bytes = entry.stack_bytes.max(n);
            } else if let Some(val) = tok.strip_prefix("SHARED:")
                && let Ok(n) = val.parse::<usize>()
            {
                entry.shared_bytes = entry.shared_bytes.max(n);
            } else if let Some(val) = tok.strip_prefix("LOCAL:")
                && let Ok(n) = val.parse::<u32>()
            {
                entry.local_bytes = entry.local_bytes.max(n);
            }
        }
    }
    out
}

/// Audits disassembled SASS (`cuobjdump -sass`) + ELF metadata (`cuobjdump -elf`) directly
/// from strings (usable in unit tests without needing `cuobjdump` on PATH).
#[must_use]
pub fn audit_sass_text(
    sass_text: &str,
    elf_text: &str,
    cuda_source: Option<&str>,
    ptxas_stats: Option<PtxasStats>,
    policy: &AuditPolicy,
) -> SassAuditReport {
    audit_sass_text_with_resources(sass_text, elf_text, None, cuda_source, ptxas_stats, policy)
}

/// Audits disassembled SASS (`cuobjdump -sass`), ELF metadata (`cuobjdump -elf`), and optional
/// resource usage (`cuobjdump --dump-resource-usage`) directly from strings.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Audits spills, ABI call frames, registers, SMEM, instruction mix, pre-ACQBULK loads, .CONSTANT loads, and shared-memory races per kernel."
)]
pub fn audit_sass_text_with_resources(
    sass_text: &str,
    elf_text: &str,
    resource_usage_text: Option<&str>,
    cuda_source: Option<&str>,
    ptxas_stats: Option<PtxasStats>,
    policy: &AuditPolicy,
) -> SassAuditReport {
    let funcs = parse_sass_disassembly(sass_text);
    let mut elf_meta = parse_elf_metadata(elf_text);
    let res_usage = resource_usage_text
        .map(parse_resource_usage)
        .unwrap_or_default();
    let sigs = cuda_source
        .map(parse_cuda_kernel_signatures)
        .unwrap_or_default();

    let mut kernels = Vec::new();
    for (name, instrs) in funcs {
        let mut meta = elf_meta.remove(&name).unwrap_or_else(|| ElfKernelMeta {
            param_base: DEFAULT_PARAM_BASE,
            ..ElfKernelMeta::default()
        });
        let contract = policy.resolve_contract(&name);
        let resolved_sig = sigs.get(&name).or_else(|| {
            contract
                .as_ref()
                .filter(|c| !c.params.is_empty())
                .map(|c| &c.params)
        });
        if let Some(sig_params) = resolved_sig
            && sig_params.len() == meta.params.len()
        {
            for (ep, (pname, is_ptr, cpp_ty)) in meta.params.iter_mut().zip(sig_params) {
                ep.name.clone_from(pname);
                ep.is_pointer = *is_ptr;
                ep.cpp_type.clone_from(cpp_ty);
            }
        }

        let addr_to_idx: HashMap<u32, usize> = instrs
            .iter()
            .enumerate()
            .map(|(i, ins)| (ins.addr, i))
            .collect();
        let mut mix = InstructionMix {
            total_instrs: instrs.len(),
            ..InstructionMix::default()
        };
        let mut local_mem_sites = Vec::new();
        let mut has_call_instr = false;

        for ins in &instrs {
            match ins.base.as_str() {
                "CALL" => {
                    has_call_instr = true;
                }
                "LDL" => {
                    mix.local_loads += 1;
                    local_mem_sites.push(LocalMemSite {
                        addr_hex: format!("{:#06x}", ins.addr),
                        instruction: ins.text.clone(),
                    });
                }
                "STL" => {
                    mix.local_stores += 1;
                    local_mem_sites.push(LocalMemSite {
                        addr_hex: format!("{:#06x}", ins.addr),
                        instruction: ins.text.clone(),
                    });
                }
                "STG" | "ST" => mix.global_stores += 1,
                "LDS" | "LDSM" => mix.shared_loads += 1,
                "STS" => mix.shared_stores += 1,
                "HMMA" | "IMMA" | "QGMMA" | "OMMA" | "UTCMMA" | "DMMA" | "BMMA" | "GMMA" => {
                    mix.tensor_core_ops += 1;
                }
                "IDP" | "IDP4A" => mix.dp4a_ops += 1,
                "BAR" | "SYNCS" | "BSYNC" => mix.barrier_ops += 1,
                "ACQBULK" => mix.pdl_wait_ops += 1,
                "ENDCOLLECTIVE" => mix.pdl_trigger_ops += 1,
                _ => {}
            }
            if is_sass_load(ins) {
                mix.global_loads += 1;
                if ins.op.contains(".CONSTANT") {
                    mix.nc_loads += 1;
                }
            }
        }

        let res = res_usage.get(&name).copied();
        let stats = ptxas_stats.unwrap_or_default();
        let registers = res
            .and_then(|r| r.registers)
            .or(meta.regcount)
            .unwrap_or(stats.registers);
        let frame_size_bytes = meta
            .frame_size
            .max(meta.min_stack_size)
            .max(stats.stack_frame_bytes)
            .max(res.map_or(0, |r| r.stack_bytes));
        let spill_stores_bytes = stats.spill_stores_bytes;
        let spill_loads_bytes = stats.spill_loads_bytes;
        let smem_bytes = stats.smem_bytes.max(res.map_or(0, |r| r.shared_bytes));
        let local_bytes_opt = res.map(|r| r.local_bytes);
        let local_bytes = local_bytes_opt.unwrap_or(0);
        let has_pdl_wait = mix.pdl_wait_ops > 0;

        let mut violations = Vec::new();
        let total_spill_bytes = spill_stores_bytes.saturating_add(spill_loads_bytes);
        let confirmed_zero_local = local_bytes_opt == Some(0)
            || (local_bytes_opt.is_none()
                && ptxas_stats
                    .is_some_and(|s| s.spill_stores_bytes == 0 && s.spill_loads_bytes == 0));
        let has_abi_call_frame = policy.allow_abi_frame
            && has_call_instr
            && total_spill_bytes == 0
            && confirmed_zero_local;

        if total_spill_bytes > policy.max_spill_bytes {
            violations.push(AuditViolation {
                kind: ViolationKind::RegisterSpill,
                stage: "sass".to_owned(),
                kernel: name.clone(),
                location: None,
                message: format!(
                    "ptxas reported {total_spill_bytes}B spills ({spill_stores_bytes}B stores, {spill_loads_bytes}B loads) > limit {}B",
                    policy.max_spill_bytes
                ),
            });
        }
        if local_bytes > policy.max_spill_bytes {
            violations.push(AuditViolation {
                kind: ViolationKind::RegisterSpill,
                stage: "sass".to_owned(),
                kernel: name.clone(),
                location: None,
                message: format!(
                    "cuobjdump reported {local_bytes}B local memory > spill limit {}B",
                    policy.max_spill_bytes
                ),
            });
        }
        if frame_size_bytes > policy.max_stack_frame_bytes && !has_abi_call_frame {
            violations.push(AuditViolation {
                kind: ViolationKind::RegisterSpill,
                stage: "sass".to_owned(),
                kernel: name.clone(),
                location: None,
                message: format!(
                    "local stack frame {frame_size_bytes}B > limit {}B",
                    policy.max_stack_frame_bytes
                ),
            });
        }
        if policy.forbid_local_mem_ops && !local_mem_sites.is_empty() && !has_abi_call_frame {
            for site in &local_mem_sites {
                violations.push(AuditViolation {
                    kind: ViolationKind::LocalMemoryOp,
                    stage: "sass".to_owned(),
                    kernel: name.clone(),
                    location: Some(site.addr_hex.clone()),
                    message: format!("SASS local-memory spill op: `{}`", site.instruction),
                });
            }
        }
        if let Some(max_regs) = policy.max_registers
            && registers > max_regs
        {
            violations.push(AuditViolation {
                kind: ViolationKind::RegisterLimit,
                stage: "sass".to_owned(),
                kernel: name.clone(),
                location: None,
                message: format!("allocated {registers} registers > limit {max_regs}"),
            });
        }
        if let Some(max_smem) = policy.max_smem_bytes
            && smem_bytes > max_smem
        {
            violations.push(AuditViolation {
                kind: ViolationKind::SmemLimit,
                stage: "sass".to_owned(),
                kernel: name.clone(),
                location: None,
                message: format!("allocated {smem_bytes}B smem > limit {max_smem}B"),
            });
        }

        // PDL dataflow checks (exact parity with pdl_audit.py).
        let mut pre_wait_loads = Vec::new();
        let mut bad_nc_loads = Vec::new();
        if policy.check_pdl && has_pdl_wait {
            let mut ro_set = policy.read_only_for(&name);
            if let Some(ref c) = contract {
                ro_set.extend(c.read_only_params.iter().cloned());
            }
            let tables = policy
                .per_kernel_address_tables
                .get(&name)
                .cloned()
                .unwrap_or_default();
            let early = compute_pre_wait_indices(&instrs, &addr_to_idx);
            let mut tracer = SassTracer::new(&instrs, meta.param_base, &addr_to_idx);

            for (i, ins) in instrs.iter().enumerate() {
                if !is_sass_load(ins) {
                    continue;
                }
                let origin = tracer.trace_regs(i, extract_sass_regs(address_operand(ins)));
                let pointers =
                    resolve_pointer_names(&meta.params, &origin.params, &policy.struct_fields);
                let indexed =
                    resolve_pointer_names(&meta.params, &origin.loaded, &policy.struct_fields);
                let written: Vec<&String> =
                    pointers.iter().filter(|p| !ro_set.contains(*p)).collect();

                if early.contains(&i) {
                    let from_table =
                        !indexed.is_empty() && indexed.iter().all(|p| tables.contains(p));
                    let bad = !written.is_empty()
                        || !origin.unknown.is_empty()
                        || (pointers.is_empty() && !from_table);
                    let trace = SassLoadTrace {
                        addr_hex: format!("{:#06x}", ins.addr),
                        instruction: ins.text.clone(),
                        params: pointers.clone(),
                        indexed_params: indexed.clone(),
                        unknown: origin.unknown.clone(),
                        bad,
                    };
                    if bad {
                        violations.push(AuditViolation {
                            kind: ViolationKind::PdlPreWaitLoad,
                            stage: "sass".to_owned(),
                            kernel: name.clone(),
                            location: Some(trace.addr_hex.clone()),
                            message: format!(
                                "pre-ACQBULK load `{}` reads non-read-only/untraceable source (params=[{}], unknown=[{}])",
                                trace.instruction,
                                trace.params.join(", "),
                                trace.unknown.join("; ")
                            ),
                        });
                    }
                    pre_wait_loads.push(trace);
                } else if ins.op.contains(".CONSTANT") && !written.is_empty() {
                    let trace = SassLoadTrace {
                        addr_hex: format!("{:#06x}", ins.addr),
                        instruction: ins.text.clone(),
                        params: pointers.clone(),
                        indexed_params: indexed.clone(),
                        unknown: origin.unknown.clone(),
                        bad: true,
                    };
                    violations.push(AuditViolation {
                        kind: ViolationKind::PdlNonCoherentLoad,
                        stage: "sass".to_owned(),
                        kernel: name.clone(),
                        location: Some(trace.addr_hex.clone()),
                        message: format!(
                            "non-coherent `.CONSTANT` load `{}` reads mutable param(s) [{}]",
                            trace.instruction,
                            written
                                .iter()
                                .map(|s| s.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    });
                    bad_nc_loads.push(trace);
                }
            }
        } else if policy.require_pdl_wait && !has_pdl_wait {
            violations.push(AuditViolation {
                kind: ViolationKind::MissingPdlWait,
                stage: "sass".to_owned(),
                kernel: name.clone(),
                location: None,
                message: "kernel contains no SASS `ACQBULK` (`griddepcontrol.wait`) barrier"
                    .to_owned(),
            });
        }

        if policy.check_shared_races {
            violations.extend(audit_sass_shared_races(&instrs, &addr_to_idx, &name));
        }

        kernels.push(SassKernelAudit {
            name,
            registers,
            frame_size_bytes,
            local_bytes,
            has_abi_call_frame,
            spill_stores_bytes,
            spill_loads_bytes,
            smem_bytes,
            param_base: meta.param_base,
            has_pdl_wait,
            mix,
            local_mem_sites,
            pre_wait_loads,
            bad_nc_loads,
            violations,
        });
    }

    let passed = kernels.iter().all(|k| k.violations.is_empty());
    SassAuditReport { kernels, passed }
}

fn invoke_cuobjdump(flag: &str, cubin_path: &Path) -> anyhow::Result<String> {
    if let Some(bin) = find_cuobjdump() {
        let out = Command::new(&bin)
            .arg(flag)
            .arg(cubin_path)
            .output()
            .with_context(|| format!("failed to run {} {flag}", bin.display()))?;
        if !out.status.success() {
            bail!(
                "cuobjdump {flag} failed ({}): {}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            );
        }
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }

    // Fallback: `pixi exec --spec cuda-cuobjdump[=<ver>] cuobjdump ...`
    let spec = detect_cuda_major_minor().map_or_else(
        || "cuda-cuobjdump".to_owned(),
        |v| format!("cuda-cuobjdump={v}"),
    );
    let out = Command::new("pixi")
        .args(["exec", "--spec", &spec, "cuobjdump", flag])
        .arg(cubin_path)
        .output()
        .with_context(|| format!("cuobjdump not on PATH and `pixi exec --spec {spec}` failed"))?;
    if !out.status.success() {
        bail!(
            "pixi exec cuobjdump {flag} failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn detect_cuda_major_minor() -> Option<String> {
    let nvcc = find_nvcc()?;
    let out = Command::new(nvcc).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let idx = text.find("release ")?;
    let rest = &text[idx + "release ".len()..];
    let ver: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if ver.is_empty() { None } else { Some(ver) }
}

/// Disassembles `cubin_path` via `cuobjdump` (`-sass`, `-elf`, and `--dump-resource-usage`)
/// and runs the full SASS/ELF audit.
pub fn audit_cubin_file(
    cubin_path: &Path,
    cuda_source: Option<&str>,
    ptxas_stats: Option<PtxasStats>,
    policy: &AuditPolicy,
) -> anyhow::Result<SassAuditReport> {
    let sass_text = invoke_cuobjdump("-sass", cubin_path)?;
    let elf_text = invoke_cuobjdump("-elf", cubin_path)?;
    let res_text = invoke_cuobjdump("--dump-resource-usage", cubin_path).ok();
    Ok(audit_sass_text_with_resources(
        &sass_text,
        &elf_text,
        res_text.as_deref(),
        cuda_source,
        ptxas_stats,
        policy,
    ))
}

/// Content-addressed persistent disk cache for serialized [`CombinedAuditReport`] JSON files
/// (`$LAMINAR_CACHE_DIR/audit_cache` or `~/.cache/laminar/audit_cache`).
#[derive(Clone, Debug)]
pub struct AuditCache {
    dir: PathBuf,
}

static AUDIT_CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

impl AuditCache {
    /// Opens (or creates) the default audit cache directory (`$LAMINAR_CACHE_DIR/audit_cache` or
    /// `~/.cache/laminar/audit_cache`).
    pub fn default_dir() -> anyhow::Result<Self> {
        let root = if let Ok(explicit) = std::env::var("LAMINAR_CACHE_DIR") {
            PathBuf::from(explicit)
        } else if let Ok(home) = std::env::var("HOME") {
            PathBuf::from(home).join(".cache").join("laminar")
        } else {
            std::env::temp_dir().join("laminar_cache")
        };
        Self::new(root.join("audit_cache"))
    }

    /// Opens (or creates) an audit cache rooted at `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> anyhow::Result<Self> {
        let dir = dir.into();
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create audit cache dir {}", dir.display()))?;
        Ok(Self { dir })
    }

    /// Returns the directory where cached audit JSON files are stored.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Returns the path for a cache entry identified by its SHA-256 hex digest.
    #[must_use]
    pub fn entry_path(&self, key_hex: &str) -> PathBuf {
        self.dir.join(format!("{key_hex}.json"))
    }

    /// Looks up a previously cached [`CombinedAuditReport`] by key.
    #[must_use]
    pub fn get(&self, key_hex: &str) -> Option<CombinedAuditReport> {
        let path = self.entry_path(key_hex);
        let raw = fs::read_to_string(path).ok()?;
        serde_json::from_str(&raw).ok()
    }

    /// Atomically stores a [`CombinedAuditReport`] under `key_hex`.
    pub fn put(&self, key_hex: &str, report: &CombinedAuditReport) -> anyhow::Result<()> {
        let path = self.entry_path(key_hex);
        let json = serde_json::to_string(report)?;
        let pid = std::process::id();
        let seq = AUDIT_CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self.dir.join(format!(".{key_hex}.tmp.{pid}.{seq}"));
        fs::write(&tmp, json.as_bytes())
            .with_context(|| format!("failed to write temp audit cache {}", tmp.display()))?;
        fs::rename(&tmp, &path)
            .with_context(|| format!("failed to commit audit cache {}", path.display()))?;
        Ok(())
    }
}

/// Computes a deterministic 256-bit SHA-256 hex cache key for a CUDA kernel audit from
/// `(emitted_source, target_arch, policy, effective_max_registers, extra_nvcc_flags, compiler_version_tag)`.
#[must_use]
pub fn audit_cache_key(
    emitted_source: &str,
    target_arch: TargetArch,
    policy: &AuditPolicy,
    effective_max_registers: Option<u32>,
    extra_nvcc_flags: &[String],
    compiler_version_tag: Option<&str>,
) -> String {
    let policy_json = serde_json::to_string(policy).unwrap_or_default();
    let ver = match compiler_version_tag {
        Some(v) => v,
        None if target_arch.is_rocm() => crate::rocm::rocm_compiler_version_tag(),
        None => cuda_compiler_version_tag(),
    };
    let mut payload = String::with_capacity(emitted_source.len() + policy_json.len() + 256);
    let _ = writeln!(payload, "laminar-audit-cache-v1");
    let _ = writeln!(payload, "arch={}", target_arch.as_str());
    let _ = writeln!(payload, "compiler={ver}");
    let _ = writeln!(payload, "max_regs={effective_max_registers:?}");
    let _ = writeln!(payload, "flags={}", extra_nvcc_flags.join("\x1f"));
    let _ = writeln!(payload, "policy={policy_json}");
    let _ = writeln!(payload, "source_len={}", emitted_source.len());
    payload.push_str(emitted_source);
    sha256_hex(payload.as_bytes())
}

/// Runs both PTX static audit and SASS/ELF cubin audit (gracefully falling back to PTX + PTXAS
/// checks if `cuobjdump` is not installed on the current host).
#[must_use]
pub fn audit_compiled_kernel(
    ptx_source: Option<&str>,
    cubin_path: Option<&Path>,
    cuda_source: Option<&str>,
    ptxas_stats: Option<PtxasStats>,
    policy: &AuditPolicy,
) -> CombinedAuditReport {
    let mut violations = Vec::new();
    let mut notes = Vec::new();

    let ptx = ptx_source.map(|src| {
        let rep = audit_ptx_source(src, cuda_source, policy);
        for k in &rep.kernels {
            violations.extend(k.violations.iter().cloned());
        }
        rep
    });

    let sass = if let Some(cubin) = cubin_path {
        match audit_cubin_file(cubin, cuda_source, ptxas_stats, policy) {
            Ok(rep) => {
                for k in &rep.kernels {
                    violations.extend(k.violations.iter().cloned());
                }
                Some(rep)
            }
            Err(err) => {
                notes.push(format!(
                    "SASS disassembly skipped ({err}); enforced PTX + PTXAS policy"
                ));
                // Still enforce PTXAS spill/register/smem gates even without cuobjdump.
                if let Some(stats) = ptxas_stats {
                    let spills = stats.spill_stores_bytes + stats.spill_loads_bytes;
                    if spills > policy.max_spill_bytes {
                        violations.push(AuditViolation {
                            kind: ViolationKind::RegisterSpill,
                            stage: "ptxas".to_owned(),
                            kernel: "<module>".to_owned(),
                            location: None,
                            message: format!(
                                "ptxas reported {spills}B spills > limit {}B",
                                policy.max_spill_bytes
                            ),
                        });
                    }
                    if stats.stack_frame_bytes > policy.max_stack_frame_bytes {
                        violations.push(AuditViolation {
                            kind: ViolationKind::RegisterSpill,
                            stage: "ptxas".to_owned(),
                            kernel: "<module>".to_owned(),
                            location: None,
                            message: format!(
                                "ptxas reported {}B stack frame > limit {}B",
                                stats.stack_frame_bytes, policy.max_stack_frame_bytes
                            ),
                        });
                    }
                    if let Some(max_r) = policy.max_registers
                        && stats.registers > max_r
                    {
                        violations.push(AuditViolation {
                            kind: ViolationKind::RegisterLimit,
                            stage: "ptxas".to_owned(),
                            kernel: "<module>".to_owned(),
                            location: None,
                            message: format!(
                                "ptxas allocated {} regs > limit {max_r}",
                                stats.registers
                            ),
                        });
                    }
                    if let Some(max_s) = policy.max_smem_bytes
                        && stats.smem_bytes > max_s
                    {
                        violations.push(AuditViolation {
                            kind: ViolationKind::SmemLimit,
                            stage: "ptxas".to_owned(),
                            kernel: "<module>".to_owned(),
                            location: None,
                            message: format!(
                                "ptxas allocated {}B smem > limit {max_s}B",
                                stats.smem_bytes
                            ),
                        });
                    }
                }
                None
            }
        }
    } else {
        None
    };

    let passed = violations.is_empty();
    CombinedAuditReport {
        ptx,
        sass,
        violations,
        notes,
        passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_CUDA_SRC: &str = r#"
extern "C" __global__ __launch_bounds__(128, 4)
void demo_pdl_gemv(const uint8_t* __restrict__ weight, const uint16_t* x, uint16_t* out, int k) {
}
"#;

    const SAMPLE_ELF_INFO: &str = r"
.nv.info.demo_pdl_gemv
    Attribute:  EIATTR_PARAM_CBANK
    Format:     EIFMT_SVAL
    Value:      0x0 0x00200380
    Attribute:  EIATTR_KPARAM_INFO
    Format:     EIFMT_SVAL
    Value:      Index : 0x0  Ordinal : 0x0  Offset  : 0x0  Size    : 0x8
    Attribute:  EIATTR_KPARAM_INFO
    Format:     EIFMT_SVAL
    Value:      Index : 0x0  Ordinal : 0x1  Offset  : 0x8  Size    : 0x8
    Attribute:  EIATTR_KPARAM_INFO
    Format:     EIFMT_SVAL
    Value:      Index : 0x0  Ordinal : 0x2  Offset  : 0x10 Size    : 0x8
    Attribute:  EIATTR_KPARAM_INFO
    Format:     EIFMT_SVAL
    Value:      Index : 0x0  Ordinal : 0x3  Offset  : 0x18 Size    : 0x4
    Attribute:  EIATTR_REGCOUNT
    Format:     EIFMT_SVAL
    Value:      0x0 0x3a
    Attribute:  EIATTR_FRAME_SIZE
    Format:     EIFMT_SVAL
    Value:      0x0 0x0
";

    #[test]
    fn sass_auditor_passes_clean_pdl_kernel_and_catches_pre_wait_nc_and_spills() {
        // 1. Clean PDL kernel: loads `weight` (offset 0x0 -> 0x380) before ACQBULK, then `x` (0x8 -> 0x388) after ACQBULK.
        let clean_sass = r"
Function : demo_pdl_gemv
        /*0000*/ MOV R2, c[0x0][0x380] ; /* 0x0 */
        /*0010*/ MOV R3, c[0x0][0x384] ; /* 0x0 */
        /*0020*/ LDG.E.CONSTANT R4, [R2.64] ; /* 0x0 */
        /*0030*/ ACQBULK ; /* 0x0 */
        /*0040*/ MOV R6, c[0x0][0x388] ; /* 0x0 */
        /*0050*/ MOV R7, c[0x0][0x38c] ; /* 0x0 */
        /*0060*/ LDG.E R8, [R6.64] ; /* 0x0 */
        /*0070*/ IDP.4A.S8.S8 R10, R4, R8, RZ ; /* 0x0 */
        /*0080*/ EXIT ; /* 0x0 */
";
        let policy = AuditPolicy::default();
        let rep = audit_sass_text(
            clean_sass,
            SAMPLE_ELF_INFO,
            Some(SAMPLE_CUDA_SRC),
            None,
            &policy,
        );
        assert!(
            rep.passed,
            "expected clean PDL kernel to pass: {:?}",
            rep.kernels[0].violations
        );
        assert_eq!(rep.kernels[0].registers, 0x3a);
        assert_eq!(rep.kernels[0].mix.dp4a_ops, 1);
        assert_eq!(rep.kernels[0].pre_wait_loads.len(), 1);
        assert_eq!(rep.kernels[0].pre_wait_loads[0].params, vec!["weight"]);

        // 2. Buggy kernel: reads mutable `x` BEFORE ACQBULK, uses `.CONSTANT` on `x` after wait, AND spills via STL/LDL.
        let bad_sass = r"
Function : demo_pdl_gemv
        /*0000*/ MOV R6, c[0x0][0x388] ; /* 0x0 */
        /*0010*/ MOV R7, c[0x0][0x38c] ; /* 0x0 */
        /*0020*/ LDG.E R8, [R6.64] ; /* 0x0 */
        /*0030*/ STL [R1+0x8], R8 ; /* 0x0 */
        /*0040*/ ACQBULK ; /* 0x0 */
        /*0050*/ LDL R9, [R1+0x8] ; /* 0x0 */
        /*0060*/ LDG.E.CONSTANT R10, [R6.64] ; /* 0x0 */
        /*0070*/ EXIT ; /* 0x0 */
";
        let bad_rep = audit_sass_text(
            bad_sass,
            SAMPLE_ELF_INFO,
            Some(SAMPLE_CUDA_SRC),
            None,
            &policy,
        );
        assert!(!bad_rep.passed);
        let kinds: Vec<ViolationKind> = bad_rep.kernels[0]
            .violations
            .iter()
            .map(|v| v.kind)
            .collect();
        assert!(
            kinds.contains(&ViolationKind::PdlPreWaitLoad),
            "missing pre-wait violation: {kinds:?}"
        );
        assert!(
            kinds.contains(&ViolationKind::PdlNonCoherentLoad),
            "missing .CONSTANT violation: {kinds:?}"
        );
        assert!(
            kinds.contains(&ViolationKind::LocalMemoryOp),
            "missing LDL/STL spill violation: {kinds:?}"
        );
        assert_eq!(bad_rep.kernels[0].local_mem_sites.len(), 2);
    }

    #[test]
    fn sass_auditor_catches_shared_memory_war_and_backedge_races() {
        let policy = AuditPolicy {
            check_pdl: false,
            ..AuditPolicy::default()
        };

        // 1. Bug #1 (`qwen4_qsa_indexer_topk`): unpredicated `LDS [RZ+0x804]` (`s_remaining`)
        //    followed in the same BAR.SYNC epoch by predicated `@P0 STS [RZ+0x804]`.
        let topk_buggy = r"
Function : demo_qsa_topk_buggy
        /*0000*/ BAR.SYNC 0x0 ; /* 0x0 */
        /*0010*/ LDS R4, [RZ+0x804] ; /* 0x0 */
        /*0020*/ @P0 STS [RZ+0x804], R5 ; /* 0x0 */
        /*0030*/ BAR.SYNC 0x0 ; /* 0x0 */
        /*0040*/ EXIT ; /* 0x0 */
";
        let rep1 = audit_sass_text(topk_buggy, "", None, None, &policy);
        assert!(!rep1.passed, "expected WAR race on [RZ+0x804] to fail");
        assert!(
            rep1.kernels[0]
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::SharedMemoryRace && v.message.contains("WAR")),
            "expected SharedMemoryRace WAR, got {:?}",
            rep1.kernels[0].violations
        );

        // Fixed Bug #1: `LDS [RZ+0x804]` hoisted before `BAR.SYNC`.
        let topk_fixed = r"
Function : demo_qsa_topk_fixed
        /*0000*/ LDS R4, [RZ+0x804] ; /* 0x0 */
        /*0010*/ BAR.SYNC 0x0 ; /* 0x0 */
        /*0020*/ @P0 STS [RZ+0x804], R5 ; /* 0x0 */
        /*0030*/ BAR.SYNC 0x0 ; /* 0x0 */
        /*0040*/ EXIT ; /* 0x0 */
";
        let rep1_ok = audit_sass_text(topk_fixed, "", None, None, &policy);
        assert!(
            rep1_ok.passed,
            "expected hoisted topk to pass, got {:?}",
            rep1_ok.kernels[0].violations
        );

        // 2. Bug #2 (`block_sum_256` in a loop without trailing `BAR.SYNC`):
        //    `LDS R6, [RZ+0x400]` branches back to `@P1 STS [RZ+0x400], R7` with no barrier.
        let block_sum_buggy = r"
Function : demo_block_sum_buggy
        /*0000*/ @P1 STS [RZ+0x400], R7 ; /* 0x0 */
        /*0010*/ BAR.SYNC 0x0 ; /* 0x0 */
        /*0020*/ @P0 STS [RZ+0x400], R8 ; /* 0x0 */
        /*0030*/ BAR.SYNC 0x0 ; /* 0x0 */
        /*0040*/ LDS R6, [RZ+0x400] ; /* 0x0 */
        /*0050*/ @P2 BRA 0x0000 ; /* 0x0 */
        /*0060*/ EXIT ; /* 0x0 */
";
        let rep2 = audit_sass_text(block_sum_buggy, "", None, None, &policy);
        assert!(!rep2.passed, "expected loop back-edge WAR on [RZ+0x400]");
        assert!(
            rep2.kernels[0].violations.iter().any(|v| {
                v.kind == ViolationKind::SharedMemoryRace && v.message.contains("loop back-edge")
            }),
            "expected loop back-edge SharedMemoryRace, got {:?}",
            rep2.kernels[0].violations
        );

        // Fixed Bug #2: trailing `BAR.SYNC` before the loop back-edge.
        let block_sum_fixed = r"
Function : demo_block_sum_fixed
        /*0000*/ @P1 STS [RZ+0x400], R7 ; /* 0x0 */
        /*0010*/ BAR.SYNC 0x0 ; /* 0x0 */
        /*0020*/ @P0 STS [RZ+0x400], R8 ; /* 0x0 */
        /*0030*/ BAR.SYNC 0x0 ; /* 0x0 */
        /*0040*/ LDS R6, [RZ+0x400] ; /* 0x0 */
        /*0050*/ BAR.SYNC 0x0 ; /* 0x0 */
        /*0060*/ @P2 BRA 0x0000 ; /* 0x0 */
        /*0070*/ EXIT ; /* 0x0 */
";
        let rep2_ok = audit_sass_text(block_sum_fixed, "", None, None, &policy);
        assert!(
            rep2_ok.passed,
            "expected trailing-barrier block_sum to pass, got {:?}",
            rep2_ok.kernels[0].violations
        );
    }

    #[test]
    fn ptx_auditor_detects_local_frame_spills_and_non_coherent_mutable_loads() {
        let bad_ptx = r"
.visible .entry demo_pdl_gemv(
    .param .u64 weight,
    .param .u64 x
)
{
    .local .align 4 .b8 __local_depot0[32];
    ld.param.u64 %rd1, [weight];
    ld.param.u64 %rd2, [x];
    ld.global.nc.u32 %r1, [%rd2];
    griddepcontrol.wait;
    st.local.u32 [%rd3], %r1;
    ret;
}
";
        let policy = AuditPolicy::default();
        let rep = audit_ptx_source(bad_ptx, None, &policy);
        assert!(!rep.passed);
        let k = &rep.kernels[0];
        assert_eq!(k.local_frame_bytes, 32);
        assert_eq!(k.mix.local_stores, 1);
        assert_eq!(k.mix.nc_loads, 1);
        let kinds: Vec<ViolationKind> = k.violations.iter().map(|v| v.kind).collect();
        assert!(kinds.contains(&ViolationKind::LocalMemoryOp));
        assert!(kinds.contains(&ViolationKind::PdlPreWaitLoad));
        assert!(kinds.contains(&ViolationKind::PdlNonCoherentLoad));
    }

    #[test]
    fn audit_config_parses_json_applies_per_file_overrides_and_discovers_cu_recursively() {
        let cfg_json = r#"{
            "read_only_params": ["batch.seg.w", "batch.seg.scale"],
            "per_kernel_read_only": {
                "demo_pdl_gemv": ["extra_k_ro"]
            },
            "per_file_read_only": {
                "linear_fp8.cu": ["scale_lut"],
                "qwen4/experts.cu": ["expert_scales"]
            },
            "address_tables": {
                "attention_batch_fp8": ["states"]
            },
            "struct_fields": [
                {
                    "file": "linear.cu",
                    "type_name": "Batch",
                    "stride": 32,
                    "array_bytes": 256,
                    "fields": { "0": "seg.w", "8": "seg.x", "16": "seg.out" }
                },
                {
                    "file": "linear_fp8.cu",
                    "type_name": "Batch",
                    "stride": 40,
                    "array_bytes": 320,
                    "fields": { "0": "seg.w", "8": "seg.scale", "16": "seg.x", "24": "seg.out" }
                }
            ],
            "exclude_files": ["scratch_test.cu"],
            "max_registers": 96
        }"#;

        let cfg = AuditConfig::from_json_str(cfg_json).expect("parse audit config");
        let mut base = AuditPolicy::default();
        cfg.apply_defaults_to_policy(&mut base);
        assert_eq!(base.max_registers, Some(96));

        // Scoped struct_fields & per_file_read_only resolve cleanly per file without colliding.
        let p_linear = cfg.policy_for_file(&base, Some(Path::new("/repo/kernels/linear.cu")));
        assert!(p_linear.read_only_params.contains("batch.seg.w"));
        assert!(!p_linear.read_only_params.contains("scale_lut"));
        assert_eq!(p_linear.struct_fields.len(), 1);
        assert_eq!(p_linear.struct_fields[0].stride, 32);
        assert_eq!(
            p_linear.per_kernel_address_tables["attention_batch_fp8"],
            BTreeSet::from(["states".to_owned()])
        );
        assert!(
            p_linear
                .read_only_for("demo_pdl_gemv")
                .contains("extra_k_ro")
        );

        let p_fp8 = cfg.policy_for_file(&base, Some(Path::new("/repo/kernels/linear_fp8.cu")));
        assert!(p_fp8.read_only_params.contains("scale_lut"));
        assert_eq!(p_fp8.struct_fields.len(), 1);
        assert_eq!(p_fp8.struct_fields[0].stride, 40);
        assert_eq!(
            p_fp8.struct_fields[0].fields.get(&8).map(String::as_str),
            Some("seg.scale")
        );

        let p_exp = cfg.policy_for_file(&base, Some(Path::new("/repo/kernels/qwen4/experts.cu")));
        assert!(p_exp.read_only_params.contains("expert_scales"));
        assert_eq!(p_exp.struct_fields.len(), 0);

        // End-to-end SASS check using config-supplied `struct_fields` (pre-wait load from `batch.seg.w`).
        let struct_cu = r#"
struct Batch { uint64_t data[32]; };
extern "C" __global__ void batched_linear(Batch batch) {}
"#;
        let struct_elf = r"
.nv.info.batched_linear
    Attribute:  EIATTR_PARAM_CBANK
    Format:     EIFMT_SVAL
    Value:      0x0 0x00200380
    Attribute:  EIATTR_KPARAM_INFO
    Format:     EIFMT_SVAL
    Value:      Index : 0x0  Ordinal : 0x0  Offset  : 0x0  Size    : 0x100
    Attribute:  EIATTR_REGCOUNT
    Format:     EIFMT_SVAL
    Value:      0x0 0x20
";
        let struct_sass = r"
Function : batched_linear
        /*0000*/ MOV R2, c[0x0][0x380] ; /* 0x0 */
        /*0010*/ MOV R3, c[0x0][0x384] ; /* 0x0 */
        /*0020*/ LDG.E R4, [R2.64] ; /* 0x0 */
        /*0030*/ ACQBULK ; /* 0x0 */
        /*0040*/ EXIT ; /* 0x0 */
";
        let sass_rep = audit_sass_text(struct_sass, struct_elf, Some(struct_cu), None, &p_linear);
        assert!(
            sass_rep.passed,
            "expected config struct_fields batch.seg.w pre-wait load to pass: {:?}",
            sass_rep.kernels[0].violations
        );
        assert_eq!(
            sass_rep.kernels[0].pre_wait_loads[0].params,
            vec!["batch.seg.w"]
        );
    }

    #[test]
    fn discover_cuda_sources_recursively_scans_and_honors_exclusions() {
        let cfg = AuditConfig::from_json_str(r#"{"exclude_files": ["scratch_test.cu"]}"#)
            .expect("parse exclude config");
        let tmp = std::env::temp_dir().join(format!("laminar_audit_scan_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("qwen4")).expect("mkdir qwen4");
        fs::create_dir_all(tmp.join("target")).expect("mkdir target");
        fs::write(tmp.join("linear.cu"), "").expect("write linear.cu");
        fs::write(tmp.join("qwen4/experts.cu"), "").expect("write experts.cu");
        fs::write(tmp.join("scratch_test.cu"), "").expect("write excluded");
        fs::write(tmp.join("target/ignored.cu"), "").expect("write target");
        fs::write(tmp.join("helper.cuh"), "").expect("write header");

        let found = discover_cuda_sources(&tmp, Some(&cfg)).expect("discover cu files");
        let names: Vec<String> = found
            .iter()
            .map(|p| {
                p.strip_prefix(&tmp)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert_eq!(names, vec!["linear.cu", "qwen4/experts.cu"]);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn resource_usage_parsing_and_abi_call_frame_distinction() {
        let res_text = r"
Resource usage:
 Common:
  GLOBAL:0 CONSTANT[3]:16
 Function libdevice_rope:
  REG:45 STACK:32 SHARED:1312 LOCAL:0 CONSTANT[0]:948 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function spilling_kernel:
  REG:128 STACK:64 SHARED:2048 LOCAL:32 CONSTANT[0]:948 TEXTURE:0 SURFACE:0 SAMPLER:0
";
        let sass_abi = r"
Function : libdevice_rope
        /*0000*/ CALL.REL.NOINC 0x0100 ; /* 0x0 */
        /*0010*/ STL.64 [R1], R2 ; /* 0x0 */
        /*0020*/ LDL.64 R2, [R1] ; /* 0x0 */
        /*0030*/ EXIT ; /* 0x0 */
";
        // Default policy allows CALL-guarded LOCAL:0 ABI stack frame.
        let policy = AuditPolicy::default();
        let rep = audit_sass_text_with_resources(sass_abi, "", Some(res_text), None, None, &policy);
        assert!(
            rep.passed,
            "expected CALL-guarded LOCAL:0 ABI frame to pass: {:?}",
            rep.kernels[0].violations
        );
        assert_eq!(rep.kernels[0].registers, 45);
        assert_eq!(rep.kernels[0].smem_bytes, 1312);
        assert_eq!(rep.kernels[0].frame_size_bytes, 32);
        assert_eq!(rep.kernels[0].local_bytes, 0);
        assert!(rep.kernels[0].has_abi_call_frame);

        // Strict policy rejects even CALL-guarded ABI frames.
        let strict = AuditPolicy {
            allow_abi_frame: false,
            ..AuditPolicy::default()
        };
        let rep_strict =
            audit_sass_text_with_resources(sass_abi, "", Some(res_text), None, None, &strict);
        assert!(!rep_strict.passed, "expected --strict-abi-frame to reject");

        // Real spills (LOCAL:32 even with CALL) must ALWAYS fail.
        let sass_spill = r"
Function : spilling_kernel
        /*0000*/ CALL.REL.NOINC 0x0100 ; /* 0x0 */
        /*0010*/ STL.64 [R1], R2 ; /* 0x0 */
        /*0020*/ EXIT ; /* 0x0 */
";
        let rep_spill =
            audit_sass_text_with_resources(sass_spill, "", Some(res_text), None, None, &policy);
        assert!(
            !rep_spill.passed,
            "expected LOCAL:32 spilling kernel to fail"
        );
        assert_eq!(rep_spill.kernels[0].local_bytes, 32);
        assert!(!rep_spill.kernels[0].has_abi_call_frame);
    }

    #[test]
    fn raw_cubin_audit_resolves_laminar_contract_params_and_read_only_roles() {
        let lam = r##"
kernel custom_pdl_contract_test(
    weight my_ro_lut: u16,
    act act_in: bf16,
    out out_buf: bf16,
    param n: int,
) {
    grid (1, 1, 1);
    smem 0;
    intrinsic cuda(min_sm = 120, pdl = true) {
        body r#"
            pdl_wait();
        "#;
    }
    schedule {
        threads: 128,
        tile: (1, 1, 1),
    }
}
"##;
        let progs = laminar_core::lang::parse_lam(lam).expect("parse lam");
        let mut policy = AuditPolicy::default();
        policy.register_program(&progs[0]);

        let elf = r"
.nv.info.custom_pdl_contract_test
    Attribute:  EIATTR_PARAM_CBANK
    Format:     EIFMT_SVAL
    Value:      0x0 0x00200380
    Attribute:  EIATTR_KPARAM_INFO
    Format:     EIFMT_SVAL
    Value:      Index : 0x0  Ordinal : 0x0  Offset  : 0x0  Size    : 0x8
    Attribute:  EIATTR_KPARAM_INFO
    Format:     EIFMT_SVAL
    Value:      Index : 0x0  Ordinal : 0x1  Offset  : 0x8  Size    : 0x8
    Attribute:  EIATTR_KPARAM_INFO
    Format:     EIFMT_SVAL
    Value:      Index : 0x0  Ordinal : 0x2  Offset  : 0x10 Size    : 0x8
    Attribute:  EIATTR_KPARAM_INFO
    Format:     EIFMT_SVAL
    Value:      Index : 0x0  Ordinal : 0x3  Offset  : 0x18 Size    : 0x4
";
        // Pre-wait load reads ordinal 0 (`my_ro_lut`, NOT in DEFAULT_READ_ONLY_PARAMS,
        // resolved solely via `ArgRole::ReadOnlyWeight` from the .lam contract!).
        let sass_ok = r"
Function : custom_pdl_contract_test
        /*0000*/ MOV R2, c[0x0][0x380] ; /* 0x0 */
        /*0010*/ MOV R3, c[0x0][0x384] ; /* 0x0 */
        /*0020*/ LDG.E.CONSTANT R4, [R2.64] ; /* 0x0 */
        /*0030*/ ACQBULK ; /* 0x0 */
        /*0040*/ EXIT ; /* 0x0 */
";
        let rep = audit_sass_text(sass_ok, elf, None, None, &policy);
        assert!(
            rep.passed,
            "expected contract-resolved my_ro_lut to pass without .cu source: {:?}",
            rep.kernels[0].violations
        );
        assert_eq!(rep.kernels[0].pre_wait_loads[0].params, vec!["my_ro_lut"]);
    }

    #[test]
    fn audit_cache_roundtrip_and_key_invalidation() {
        let dir =
            std::env::temp_dir().join(format!("laminar_audit_cache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = AuditCache::new(&dir).expect("create AuditCache");
        let policy = AuditPolicy::default();
        let src = "__global__ void demo(float* y) { y[0] = 1.0f; }";

        let k1 = audit_cache_key(
            src,
            TargetArch::CudaSm120a,
            &policy,
            None,
            &[],
            Some("nvcc-13.5"),
        );
        let k2 = audit_cache_key(
            src,
            TargetArch::CudaSm120a,
            &policy,
            None,
            &[],
            Some("nvcc-13.5"),
        );
        assert_eq!(k1, k2, "identical inputs must produce identical cache keys");

        let k_arch = audit_cache_key(
            src,
            TargetArch::CudaSm89,
            &policy,
            None,
            &[],
            Some("nvcc-13.5"),
        );
        assert_ne!(k1, k_arch, "changing target_arch must invalidate cache key");

        let k_ver = audit_cache_key(
            src,
            TargetArch::CudaSm120a,
            &policy,
            None,
            &[],
            Some("nvcc-13.6"),
        );
        assert_ne!(
            k1, k_ver,
            "changing compiler version tag must invalidate cache key"
        );

        let mut p2 = policy.clone();
        p2.max_registers = Some(64);
        let k_pol = audit_cache_key(
            src,
            TargetArch::CudaSm120a,
            &p2,
            Some(64),
            &[],
            Some("nvcc-13.5"),
        );
        assert_ne!(k1, k_pol, "changing policy must invalidate cache key");

        assert!(cache.get(&k1).is_none());
        let rep = CombinedAuditReport {
            ptx: None,
            sass: None,
            violations: Vec::new(),
            notes: vec!["cached-test".to_owned()],
            passed: true,
        };
        cache.put(&k1, &rep).expect("put report");
        let loaded = cache.get(&k1).expect("cache hit");
        assert_eq!(loaded, rep);
        let _ = fs::remove_dir_all(&dir);
    }
}
