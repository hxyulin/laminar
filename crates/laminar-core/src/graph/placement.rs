//! Generic, model-agnostic automatic cluster placement and pipeline-split solver.
//!
//! Given a heterogeneous set of compute nodes (discrete GPUs, unified-memory hosts,
//! and opt-in Tier-2 host-CPU compute nodes) and a declarative per-layer memory/compute
//! profile across candidate quantization / disk-offload tiers, [`plan_cluster_placement`]
//! selects the highest-quality feasible precision tier and optimal execution strategy
//! (`SingleNode`, `DataParallel`, `TensorParallel`, or `PipelineParallel` with exact DP
//! stage partitioning).

use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

/// Default local PCIe round-trip latency in milliseconds (e.g. PCIe Gen5 x16).
pub const DEFAULT_PCIE_RTT_MS: f64 = 0.02;
/// Default local PCIe effective bandwidth in GB/s.
pub const DEFAULT_PCIE_BW_GB_S: f64 = 50.0;
/// Default same-node P2P (NVLink / PIX) round-trip latency in milliseconds.
const DEFAULT_P2P_RTT_MS: f64 = 0.01;
/// Default same-node P2P effective bandwidth in GB/s.
const DEFAULT_P2P_BW_GB_S: f64 = 100.0;
/// Per-AllReduce collective latency floor on a same-node P2P domain (milliseconds).
const DEFAULT_P2P_ALLREDUCE_LATENCY_MS: f64 = 0.008;
/// Default safety headroom fraction reserved on each node's usable VRAM.
pub const DEFAULT_SAFETY_HEADROOM_FRAC: f64 = 0.10;

/// Heavy structural penalty floor (ms) per KV-sharing boundary crossing so DP strongly
/// avoids splitting inside any KV-sharing group whenever a zero-crossing cut exists.
const KV_CROSSING_PENALTY_BASE_MS: f64 = 500.0;
/// Structural penalty floor (ms) per candidate-source boundary crossing.
const CANDIDATE_CROSSING_PENALTY_BASE_MS: f64 = 50.0;
/// Structural penalty floor (ms) per drafter target layer located outside the final stage.
const REMOTE_DRAFTER_TAP_PENALTY_BASE_MS: f64 = 25.0;
/// Comparison tolerance (ms) for breaking objective ties by headroom/node count.
const OBJECTIVE_TIE_EPS_MS: f64 = 1e-6;
/// Maximum stage count for exhaustive permutation search before switching to greedy orderings.
const MAX_EXACT_PERM_STAGES: usize = 6;
/// Maximum Pareto frontier entries retained per DP cell for multi-criteria objectives.
const MAX_PARETO_STATES: usize = 8;

/// Hardware memory/compute tier for a [`ClusterNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceTier {
    /// Discrete GPU with dedicated VRAM and separate host RAM over PCIe/UVA.
    Gpu,
    /// Unified-memory accelerator sharing a single physical memory pool with the host CPU.
    Unified,
    /// Opt-in Tier-2 host CPU RAM compute node (disabled by default unless configured).
    CpuHost,
}

impl DeviceTier {
    /// Returns `true` for primary Tier-1 accelerator devices (`Gpu` or `Unified`).
    #[must_use]
    pub const fn is_tier1(self) -> bool {
        matches!(self, Self::Gpu | Self::Unified)
    }
}

/// Physical host hardware specification used to expand a host into 1 or 2 [`ClusterNode`]s
/// with accurate split host-RAM accounting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostHardwareSpec {
    /// Stable host identifier (nodes sharing a `host_id` communicate over local PCIe/P2P).
    pub host_id: String,
    /// Usable primary accelerator memory in bytes.
    pub gpu_vram_bytes: u64,
    /// Effective primary accelerator memory bandwidth in GB/s.
    pub gpu_bandwidth_gb_s: f64,
    /// Primary accelerator tier (`Gpu` or `Unified`).
    pub gpu_tier: DeviceTier,
    /// Optional same-node P2P domain (NVLink / PIX). Nodes sharing `Some(domain)` on the
    /// same `host_id` support fast Tensor Parallelism; `None` indicates cross-NUMA `SYS`
    /// or separate hosts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p2p_domain: Option<u32>,
    /// Total physical host DRAM in bytes.
    pub total_host_ram_bytes: u64,
    /// Host DRAM reserved for the operating system and runtime overhead.
    pub os_reserve_bytes: u64,
    /// Maximum host DRAM allocated to an opt-in Tier-2 [`DeviceTier::CpuHost`] compute node.
    /// Defaults to `0` (CPU compute tier OFF; 100% of free host RAM backs GPU UVA/LRU cache).
    #[serde(default)]
    pub cpu_offload_max_bytes: u64,
    /// Effective host DRAM bandwidth in GB/s when executing CPU compute layers.
    pub cpu_bandwidth_gb_s: f64,
    /// Effective local PCIe bandwidth in GB/s between GPU and host CPU.
    pub pcie_bw_gb_s: f64,
    /// Local PCIe round-trip latency in milliseconds.
    pub pcie_rtt_ms: f64,
    /// Available fast local storage (NVMe/SSD) capacity in bytes for disk-offloaded tables.
    pub disk_bytes: u64,
    /// Inter-host network round-trip latency in milliseconds.
    pub lan_rtt_ms: f64,
    /// Inter-host network effective bandwidth in GB/s.
    pub lan_bw_gb_s: f64,
}

impl Default for HostHardwareSpec {
    fn default() -> Self {
        Self {
            host_id: "host0".to_owned(),
            gpu_vram_bytes: 0,
            gpu_bandwidth_gb_s: 0.0,
            gpu_tier: DeviceTier::Gpu,
            p2p_domain: None,
            total_host_ram_bytes: 0,
            os_reserve_bytes: 0,
            cpu_offload_max_bytes: 0,
            cpu_bandwidth_gb_s: 80.0,
            pcie_bw_gb_s: DEFAULT_PCIE_BW_GB_S,
            pcie_rtt_ms: DEFAULT_PCIE_RTT_MS,
            disk_bytes: 0,
            lan_rtt_ms: 0.2,
            lan_bw_gb_s: 1.25,
        }
    }
}

impl HostHardwareSpec {
    /// Expands this physical host into 1 or 2 [`ClusterNode`]s with split host-RAM accounting:
    ///
    /// - When `gpu_tier == DeviceTier::Gpu` and `cpu_offload_max_bytes == 0`: emits 1 GPU node
    ///   with `attached_host_ram_bytes = free_host_ram`.
    /// - When `gpu_tier == DeviceTier::Gpu` and `cpu_offload_max_bytes > 0`: splits free host RAM
    ///   between the opt-in [`DeviceTier::CpuHost`] node (`cpu_compute_ram`) and the parent GPU's
    ///   `attached_host_ram_bytes` (`free_host_ram - cpu_compute_ram`).
    /// - When `gpu_tier == DeviceTier::Unified`: emits 1 unified-memory node.
    /// - When `gpu_tier == DeviceTier::CpuHost`: emits 1 CPU-only node.
    #[must_use]
    pub fn expand_nodes(&self) -> Vec<ClusterNode> {
        let free_host_ram = self
            .total_host_ram_bytes
            .saturating_sub(self.os_reserve_bytes);

        match self.gpu_tier {
            DeviceTier::Gpu => {
                let cpu_compute_ram = self.cpu_offload_max_bytes.min(free_host_ram);
                let remaining_gpu_host_ram = free_host_ram.saturating_sub(cpu_compute_ram);

                let mut nodes = Vec::with_capacity(if cpu_compute_ram > 0 { 2 } else { 1 });
                nodes.push(ClusterNode {
                    id: format!("{}:gpu0", self.host_id),
                    host_id: self.host_id.clone(),
                    tier: DeviceTier::Gpu,
                    usable_vram_bytes: self.gpu_vram_bytes,
                    attached_host_ram_bytes: remaining_gpu_host_ram,
                    bandwidth_gb_s: self.gpu_bandwidth_gb_s,
                    disk_bytes: self.disk_bytes,
                    p2p_domain: self.p2p_domain,
                    lan_rtt_ms: self.lan_rtt_ms,
                    lan_bw_gb_s: self.lan_bw_gb_s,
                });

                if cpu_compute_ram > 0 {
                    nodes.push(ClusterNode {
                        id: format!("{}:cpu", self.host_id),
                        host_id: self.host_id.clone(),
                        tier: DeviceTier::CpuHost,
                        usable_vram_bytes: cpu_compute_ram,
                        attached_host_ram_bytes: 0,
                        bandwidth_gb_s: self.cpu_bandwidth_gb_s,
                        disk_bytes: self.disk_bytes,
                        p2p_domain: None,
                        // Carries the local PCIe link characteristics for parent GPU <-> CPU
                        // transfers; inter-host links resolve via the peer's LAN parameters.
                        lan_rtt_ms: self.pcie_rtt_ms,
                        lan_bw_gb_s: self.pcie_bw_gb_s,
                    });
                }
                nodes
            }
            DeviceTier::Unified => {
                let usable = if self.gpu_vram_bytes > 0 {
                    self.gpu_vram_bytes
                } else {
                    free_host_ram
                };
                vec![ClusterNode {
                    id: format!("{}:gpu0", self.host_id),
                    host_id: self.host_id.clone(),
                    tier: DeviceTier::Unified,
                    usable_vram_bytes: usable,
                    attached_host_ram_bytes: 0,
                    bandwidth_gb_s: self.gpu_bandwidth_gb_s,
                    disk_bytes: self.disk_bytes,
                    p2p_domain: self.p2p_domain,
                    lan_rtt_ms: self.lan_rtt_ms,
                    lan_bw_gb_s: self.lan_bw_gb_s,
                }]
            }
            DeviceTier::CpuHost => {
                let usable = if self.cpu_offload_max_bytes > 0 {
                    self.cpu_offload_max_bytes.min(free_host_ram)
                } else if self.gpu_vram_bytes > 0 {
                    self.gpu_vram_bytes
                } else {
                    free_host_ram
                };
                vec![ClusterNode {
                    id: format!("{}:cpu", self.host_id),
                    host_id: self.host_id.clone(),
                    tier: DeviceTier::CpuHost,
                    usable_vram_bytes: usable,
                    attached_host_ram_bytes: 0,
                    bandwidth_gb_s: self.cpu_bandwidth_gb_s,
                    disk_bytes: self.disk_bytes,
                    p2p_domain: None,
                    lan_rtt_ms: self.lan_rtt_ms,
                    lan_bw_gb_s: self.lan_bw_gb_s,
                }]
            }
        }
    }
}

/// One schedulable compute/memory node in the cluster.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterNode {
    /// Unique node identifier (e.g. `"host-a:gpu0"`, `"host-a:cpu"`).
    pub id: String,
    /// Physical host identifier shared by co-located devices.
    pub host_id: String,
    /// Hardware device tier.
    pub tier: DeviceTier,
    /// Usable primary compute memory in bytes (VRAM, unified RAM, or CPU compute RAM).
    pub usable_vram_bytes: u64,
    /// Host DRAM attached exclusively to this node for L2/LRU caching (0 for unified/CPU nodes).
    pub attached_host_ram_bytes: u64,
    /// Effective sustained memory bandwidth in GB/s.
    pub bandwidth_gb_s: f64,
    /// Available fast local storage in bytes for disk-offloaded sparse tables.
    pub disk_bytes: u64,
    /// Optional same-host P2P domain identifier for fast Tensor Parallelism.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p2p_domain: Option<u32>,
    /// Network round-trip latency in milliseconds (or local PCIe RTT for `CpuHost` nodes).
    pub lan_rtt_ms: f64,
    /// Network effective bandwidth in GB/s (or local PCIe BW for `CpuHost` nodes).
    pub lan_bw_gb_s: f64,
}

impl ClusterNode {
    /// Returns the usable VRAM budget after reserving `safety_headroom_frac`.
    #[must_use]
    pub fn vram_budget(&self, safety_headroom_frac: f64) -> u64 {
        scale_u64(self.usable_vram_bytes, 1.0 - safety_headroom_frac)
    }
}

/// Model-agnostic per-layer memory, active-bandwidth, and dependency descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PlacementLayerSpec {
    /// Non-routed (attention, norms, shared FFN, residual-mixing) parameter bytes.
    pub dense_weight_bytes: u64,
    /// Non-routed parameter bytes read per decode token.
    pub dense_active_bytes_per_tok: u64,
    /// Native routed-expert weight bytes scalable across [`QuantTierOption`]s.
    pub moe_weight_bytes: u64,
    /// Native routed-expert active bytes read per decode token.
    pub moe_active_bytes_per_tok: u64,
    /// Per-token KV cache bytes owned by this layer (`0` if sharing another layer's KV).
    pub kv_bytes_per_tok: u64,
    /// If `Some(src)`, this layer consumes KV cache produced and owned by layer `src`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_source_layer: Option<usize>,
    /// If `Some(src)`, this layer depends on sparse attention candidate blocks from layer `src`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_source_layer: Option<usize>,
    /// Optional large sparse lookup table bytes (can stay in memory or offload to disk).
    pub sparse_table_bytes: u64,
    /// Recommended RAM LRU cache size when `sparse_table_bytes` is offloaded to disk.
    pub sparse_table_lru_ram_bytes: u64,
}

/// Candidate precision / disk-offload tier ordered from highest quality to highest compression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantTierOption {
    /// Human-readable tier name (e.g. `"native"`, `"nvme-offload"`, `"vq-3.06bpw"`).
    pub name: String,
    /// Whether layer `sparse_table_bytes` are offloaded to local disk with an in-RAM LRU cache.
    pub offload_sparse_tables_to_disk: bool,
    /// Multiplier applied to each layer's native `moe_weight_bytes`.
    pub moe_weight_scale: f64,
    /// Multiplier applied to each layer's native `moe_active_bytes_per_tok`.
    pub moe_active_scale: f64,
    /// Non-negative quality degradation penalty (`0.0` = lossless); solver selects the
    /// lowest-penalty feasible tier.
    pub quality_penalty: f64,
}

impl QuantTierOption {
    /// Default lossless in-memory native tier.
    #[must_use]
    pub fn native() -> Self {
        Self {
            name: "native".to_owned(),
            offload_sparse_tables_to_disk: false,
            moe_weight_scale: 1.0,
            moe_active_scale: 1.0,
            quality_penalty: 0.0,
        }
    }
}

/// Model-agnostic memory, dependency, and precision-tier profile for cluster placement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementModelSpec {
    /// Total number of decoder layers (`layers.len() == num_layers`).
    pub num_layers: usize,
    /// Input token embedding table bytes (placed on stage 0; replicated on final stage if a
    /// speculative drafter is attached across multiple stages).
    pub embed_bytes: u64,
    /// Output LM head projection bytes (placed on final stage).
    pub lm_head_bytes: u64,
    /// Optional speculative drafter weight + state bytes (placed on final stage).
    pub drafter_bytes: u64,
    /// Activation payload transferred across a pipeline cut per decode token (bytes).
    pub activation_bytes_per_tok: u64,
    /// Target serving context length in tokens for KV cache sizing.
    pub target_context_tokens: usize,
    /// Layer indices whose activations/KV/indices the drafter reads (prefers co-location on
    /// the final `lm_head` stage).
    #[serde(default)]
    pub drafter_target_layers: Vec<usize>,
    /// Per-layer specifications in execution order (`0..num_layers`).
    pub layers: Vec<PlacementLayerSpec>,
    /// Candidate precision / disk-offload tiers. Evaluated in ascending `quality_penalty` order.
    #[serde(default)]
    pub quant_tiers: Vec<QuantTierOption>,
}

/// Optimization objective for [`plan_cluster_placement`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementObjective {
    /// Minimize single-stream `B=1` decode latency: `sum_i stage_ms_i + sum_cuts + penalties`.
    #[default]
    MinLatency,
    /// Minimize pipelined bottleneck stage time: `max_i stage_ms_i + cut_overhead + penalties`.
    MaxThroughput,
    /// Weighted blend: `0.5 * sum_i stage_ms_i + 0.5 * S * max_i stage_ms_i + cuts + penalties`.
    Balanced,
}

/// Input request to [`plan_cluster_placement`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementRequest {
    /// Available cluster nodes (typically expanded from [`HostHardwareSpec::expand_nodes`]).
    pub nodes: Vec<ClusterNode>,
    /// Model memory/compute/dependency profile.
    pub model: PlacementModelSpec,
    /// Latency vs. throughput optimization objective.
    #[serde(default)]
    pub objective: PlacementObjective,
    /// Fraction of each node's `usable_vram_bytes` reserved as safety headroom (default `0.10`).
    #[serde(default = "default_safety_headroom_frac")]
    pub safety_headroom_frac: f64,
    /// When `true` and `>= 2` Tier-1 nodes each fit the full model, prefer Data Parallelism
    /// for higher concurrent serving throughput.
    #[serde(default)]
    pub prefer_dp_for_concurrency: bool,
}

const fn default_safety_headroom_frac() -> f64 {
    DEFAULT_SAFETY_HEADROOM_FRAC
}

/// Selected distributed execution strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementStrategy {
    /// Entire model runs on a single accelerator node.
    SingleNode,
    /// Full model replicated across multiple Tier-1 nodes for concurrent request serving.
    DataParallel,
    /// Weights and KV cache sharded across a homogeneous same-node P2P group.
    TensorParallel,
    /// Contiguous layer ranges partitioned across heterogeneous or homogeneous pipeline stages.
    PipelineParallel,
}

/// Placement assignment for one pipeline stage, TP rank, or DP replica.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StagePlacement {
    /// Assigned [`ClusterNode::id`].
    pub node_id: String,
    /// Assigned [`ClusterNode::host_id`].
    pub host_id: String,
    /// Hardware tier of the assigned node.
    pub tier: DeviceTier,
    /// Inclusive first layer index assigned to this stage (`0..num_layers`).
    pub layer_start: usize,
    /// Exclusive end layer index assigned to this stage (`layer_start < layer_end <= num_layers`).
    pub layer_end: usize,
    /// Estimated primary VRAM / unified-RAM / CPU-compute-RAM footprint in bytes.
    pub est_vram_bytes: u64,
    /// Estimated local disk footprint in bytes (for disk-offloaded sparse tables).
    pub est_disk_bytes: u64,
    /// Estimated attached host RAM used for LRU caching in bytes.
    pub est_attached_host_ram_bytes: u64,
    /// Estimated stage decode compute time in milliseconds per token.
    pub est_decode_ms: f64,
}

/// Complete cluster placement and pipeline-split plan returned by [`plan_cluster_placement`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterPlacementPlan {
    /// Selected parallelism strategy.
    pub strategy: PlacementStrategy,
    /// Name of the chosen [`QuantTierOption`].
    pub selected_quant_tier: String,
    /// Whether sparse tables are offloaded to local disk in the selected tier.
    pub offload_sparse_tables_to_disk: bool,
    /// Per-stage (or per-rank/replica) assignments in execution order.
    pub stages: Vec<StagePlacement>,
    /// `true` iff no layer's `kv_source_layer` crosses a pipeline stage boundary.
    pub zero_kv_crossings: bool,
    /// Estimated per-token decode latency in milliseconds.
    pub est_decode_ms: f64,
    /// Estimated token generation rate (tokens/second).
    pub est_tok_per_sec: f64,
    /// Human-readable explanations of why this tier, strategy, and split were selected.
    pub notes: Vec<String>,
}

/// Precomputed per-layer resource prefix sums for one [`QuantTierOption`].
struct TierMetrics {
    vram_prefix: Vec<u64>,
    disk_prefix: Vec<u64>,
    lru_prefix: Vec<u64>,
    active_prefix: Vec<u64>,
    /// For each cut boundary `c in 0..=L`: unique `(kv_crossing_count, crossed_kv_bytes)` across `c`.
    kv_crossings_at_cut: Vec<(usize, u64)>,
    /// For each cut boundary `c in 0..=L`: number of unique `candidate_source_layer` crossings.
    candidate_crossings_at_cut: Vec<usize>,
}

impl TierMetrics {
    fn build(model: &PlacementModelSpec, tier: &QuantTierOption) -> Self {
        let n = model.num_layers;
        let ctx = model.target_context_tokens as u64;
        let mut vram_prefix = vec![0u64; n + 1];
        let mut disk_prefix = vec![0u64; n + 1];
        let mut lru_prefix = vec![0u64; n + 1];
        let mut active_prefix = vec![0u64; n + 1];

        for (i, layer) in model.layers.iter().enumerate() {
            let scaled_moe_w = scale_u64(layer.moe_weight_bytes, tier.moe_weight_scale);
            let scaled_moe_act = scale_u64(layer.moe_active_bytes_per_tok, tier.moe_active_scale);
            let kv_bytes = layer.kv_bytes_per_tok.saturating_mul(ctx);
            let sparse_vram = if tier.offload_sparse_tables_to_disk {
                0
            } else {
                layer.sparse_table_bytes
            };
            let sparse_disk = if tier.offload_sparse_tables_to_disk {
                layer.sparse_table_bytes
            } else {
                0
            };
            let sparse_lru = if tier.offload_sparse_tables_to_disk {
                layer.sparse_table_lru_ram_bytes
            } else {
                0
            };

            let layer_vram = layer
                .dense_weight_bytes
                .saturating_add(scaled_moe_w)
                .saturating_add(kv_bytes)
                .saturating_add(sparse_vram);
            let layer_active = layer
                .dense_active_bytes_per_tok
                .saturating_add(scaled_moe_act);

            vram_prefix[i + 1] = vram_prefix[i].saturating_add(layer_vram);
            disk_prefix[i + 1] = disk_prefix[i].saturating_add(sparse_disk);
            lru_prefix[i + 1] = lru_prefix[i].saturating_add(sparse_lru);
            active_prefix[i + 1] = active_prefix[i].saturating_add(layer_active);
        }

        let mut kv_crossings_at_cut = vec![(0usize, 0u64); n + 1];
        let mut candidate_crossings_at_cut = vec![0usize; n + 1];
        for cut in 1..n {
            let mut kv_sources: BTreeSet<usize> = BTreeSet::new();
            let mut cand_sources: BTreeSet<usize> = BTreeSet::new();
            for (l, layer) in model.layers.iter().enumerate() {
                if let Some(src) = layer.kv_source_layer
                    && src < n
                    && ((src < cut && l >= cut) || (src >= cut && l < cut))
                {
                    kv_sources.insert(src);
                }
                if let Some(src) = layer.candidate_source_layer
                    && src < n
                    && ((src < cut && l >= cut) || (src >= cut && l < cut))
                {
                    cand_sources.insert(src);
                }
            }
            let crossed_kv_bytes: u64 = kv_sources
                .iter()
                .map(|&src| model.layers[src].kv_bytes_per_tok.saturating_mul(ctx))
                .fold(0u64, u64::saturating_add);
            kv_crossings_at_cut[cut] = (kv_sources.len(), crossed_kv_bytes);
            candidate_crossings_at_cut[cut] = cand_sources.len();
        }

        Self {
            vram_prefix,
            disk_prefix,
            lru_prefix,
            active_prefix,
            kv_crossings_at_cut,
            candidate_crossings_at_cut,
        }
    }

    fn range_vram(&self, start: usize, end: usize) -> u64 {
        self.vram_prefix[end] - self.vram_prefix[start]
    }

    fn range_disk(&self, start: usize, end: usize) -> u64 {
        self.disk_prefix[end] - self.disk_prefix[start]
    }

    fn range_lru(&self, start: usize, end: usize) -> u64 {
        self.lru_prefix[end] - self.lru_prefix[start]
    }

    fn range_active(&self, start: usize, end: usize) -> u64 {
        self.active_prefix[end] - self.active_prefix[start]
    }
}

/// Candidate plan scored for deterministic ranking within one quantization tier.
#[derive(Debug, Clone)]
struct CandidatePlan {
    plan: ClusterPlacementPlan,
    objective_score: f64,
    max_disk_ratio: f64,
    max_vram_ratio: f64,
    stage0_bw: f64,
}

impl CandidatePlan {
    fn is_better_than(&self, other: &Self) -> bool {
        let diff = self.objective_score - other.objective_score;
        if diff.abs() > OBJECTIVE_TIE_EPS_MS {
            return diff < 0.0;
        }
        if self.plan.zero_kv_crossings != other.plan.zero_kv_crossings {
            return self.plan.zero_kv_crossings;
        }
        let disk_diff = self.max_disk_ratio - other.max_disk_ratio;
        if disk_diff.abs() > 1e-6 {
            return disk_diff < 0.0;
        }
        if self.plan.stages.len() != other.plan.stages.len() {
            return self.plan.stages.len() < other.plan.stages.len();
        }
        let vram_diff = self.max_vram_ratio - other.max_vram_ratio;
        if vram_diff.abs() > 1e-6 {
            return vram_diff < 0.0;
        }
        self.stage0_bw > other.stage0_bw + 1e-6
    }
}

/// Solves for the highest-quality feasible precision tier and optimal cluster placement
/// (`SingleNode`, `DataParallel`, `TensorParallel`, or exact-DP `PipelineParallel`).
pub fn plan_cluster_placement(req: &PlacementRequest) -> anyhow::Result<ClusterPlacementPlan> {
    ensure!(
        !req.nodes.is_empty(),
        "cluster placement requires at least one node"
    );
    ensure!(
        req.model.num_layers > 0,
        "placement model must have at least 1 layer"
    );
    ensure!(
        req.model.layers.len() == req.model.num_layers,
        "model.layers.len() ({}) must match model.num_layers ({})",
        req.model.layers.len(),
        req.model.num_layers
    );
    ensure!(
        (0.0..1.0).contains(&req.safety_headroom_frac),
        "safety_headroom_frac ({}) must be in [0.0, 1.0)",
        req.safety_headroom_frac
    );
    for node in &req.nodes {
        ensure!(
            node.bandwidth_gb_s > 0.0 && node.bandwidth_gb_s.is_finite(),
            "cluster node '{}' must have positive finite bandwidth_gb_s",
            node.id
        );
    }

    let default_tiers = [QuantTierOption::native()];
    let raw_tiers: &[QuantTierOption] = if req.model.quant_tiers.is_empty() {
        &default_tiers
    } else {
        &req.model.quant_tiers
    };
    let mut tier_order: Vec<usize> = (0..raw_tiers.len()).collect();
    tier_order.sort_by(|&a, &b| {
        raw_tiers[a]
            .quality_penalty
            .total_cmp(&raw_tiers[b].quality_penalty)
    });

    let mut skipped_tiers: Vec<String> = Vec::new();
    let mut cursor = 0usize;
    while cursor < tier_order.len() {
        let group_penalty = raw_tiers[tier_order[cursor]].quality_penalty;
        let mut group_end = cursor + 1;
        while group_end < tier_order.len()
            && (raw_tiers[tier_order[group_end]].quality_penalty - group_penalty).abs() <= 1e-9
        {
            group_end += 1;
        }

        let mut best_in_group: Option<(CandidatePlan, &QuantTierOption)> = None;
        for &tier_idx in &tier_order[cursor..group_end] {
            let tier = &raw_tiers[tier_idx];
            if let Some(cand) = solve_for_tier(req, tier) {
                let replace = best_in_group
                    .as_ref()
                    .is_none_or(|(cur, _)| cand.is_better_than(cur));
                if replace {
                    best_in_group = Some((cand, tier));
                }
            }
        }

        if let Some((winner, tier)) = best_in_group {
            let mut plan = winner.plan;
            if skipped_tiers.is_empty() {
                plan.notes.insert(
                    0,
                    format!(
                        "Selected highest-quality feasible tier '{}' (moe_weight_scale={:.3}, disk_offload={}).",
                        tier.name, tier.moe_weight_scale, tier.offload_sparse_tables_to_disk
                    ),
                );
            } else {
                plan.notes.insert(
                    0,
                    format!(
                        "Selected tier '{}' (moe_weight_scale={:.3}, disk_offload={}) after higher-quality tiers [{}] did not fit cluster VRAM/disk budgets.",
                        tier.name,
                        tier.moe_weight_scale,
                        tier.offload_sparse_tables_to_disk,
                        skipped_tiers.join(", ")
                    ),
                );
            }
            return Ok(plan);
        }

        for &tier_idx in &tier_order[cursor..group_end] {
            skipped_tiers.push(raw_tiers[tier_idx].name.clone());
        }
        cursor = group_end;
    }

    bail!(
        "model ({} layers) could not fit on {} cluster node(s) across {} quantization tier(s) [{}]",
        req.model.num_layers,
        req.nodes.len(),
        raw_tiers.len(),
        skipped_tiers.join(", ")
    );
}

fn solve_for_tier(req: &PlacementRequest, tier: &QuantTierOption) -> Option<CandidatePlan> {
    let metrics = TierMetrics::build(&req.model, tier);
    let tier1_indices: Vec<usize> = req
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| n.tier.is_tier1().then_some(i))
        .collect();
    let tier2_indices: Vec<usize> = req
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| (!n.tier.is_tier1()).then_some(i))
        .collect();

    // Phase 1: Evaluate Tier-1 accelerator nodes exclusively.
    if !tier1_indices.is_empty()
        && let Some(cand) = solve_node_pool(req, tier, &metrics, &tier1_indices, &[])
    {
        return Some(cand);
    }

    // Phase 2: Fall back to including opt-in Tier-2 CpuHost nodes only when Tier-1 alone
    // cannot satisfy VRAM/disk capacity for this precision tier.
    if !tier2_indices.is_empty() {
        return solve_node_pool(req, tier, &metrics, &tier1_indices, &tier2_indices);
    }

    None
}

fn solve_node_pool(
    req: &PlacementRequest,
    tier: &QuantTierOption,
    metrics: &TierMetrics,
    tier1_indices: &[usize],
    tier2_indices: &[usize],
) -> Option<CandidatePlan> {
    let mut best: Option<CandidatePlan> = None;

    // 1. Single-Node fast path (Tier-1 if any exist, else Tier-2).
    let single_pool = if tier1_indices.is_empty() {
        tier2_indices
    } else {
        tier1_indices
    };
    let single_feasible = eval_single_node_candidates(req, tier, metrics, single_pool);

    // 2. Data Parallelism when requested and >= 2 Tier-1 nodes each fit the full model.
    if req.prefer_dp_for_concurrency && !tier1_indices.is_empty() && single_feasible.len() >= 2 {
        let dp_plan = build_data_parallel_plan(req, tier, &single_feasible);
        let max_disk_ratio = single_feasible
            .iter()
            .map(|c| c.max_disk_ratio)
            .fold(0.0_f64, f64::max);
        let max_vram_ratio = single_feasible
            .iter()
            .map(|c| c.max_vram_ratio)
            .fold(0.0_f64, f64::max);
        let stage0_bw = single_feasible[0].stage0_bw;
        let objective_score = dp_plan.est_decode_ms;
        return Some(CandidatePlan {
            plan: dp_plan,
            objective_score,
            max_disk_ratio,
            max_vram_ratio,
            stage0_bw,
        });
    }

    for cand in single_feasible {
        update_best(&mut best, cand);
    }

    // 3. Same-Node P2P Tensor Parallelism across homogeneous Tier-1 groups.
    if tier2_indices.is_empty() && tier1_indices.len() >= 2 {
        for cand in eval_tensor_parallel_candidates(req, tier, metrics, tier1_indices) {
            update_best(&mut best, cand);
        }
    }

    // 4. Heterogeneous or Homogeneous Pipeline Parallelism via exact DP.
    let pp_candidates =
        eval_pipeline_parallel_candidates(req, tier, metrics, tier1_indices, tier2_indices);
    for cand in pp_candidates {
        update_best(&mut best, cand);
    }

    best.map(|mut winner| {
        if winner.plan.strategy == PlacementStrategy::SingleNode && req.nodes.len() > 1 {
            winner.plan.notes.push(format!(
                "SingleNode on '{}' outperformed multi-node splitting across {} available nodes.",
                winner.plan.stages[0].node_id,
                req.nodes.len()
            ));
        }
        if !tier2_indices.is_empty()
            && winner
                .plan
                .stages
                .iter()
                .any(|s| s.tier == DeviceTier::CpuHost)
        {
            let cpu_ids: Vec<&str> = winner
                .plan
                .stages
                .iter()
                .filter(|s| s.tier == DeviceTier::CpuHost)
                .map(|s| s.node_id.as_str())
                .collect();
            winner.plan.notes.push(format!(
                "Spilled overflow layers to opt-in Tier-2 CpuHost node(s) [{}] after Tier-1 capacity was exhausted.",
                cpu_ids.join(", ")
            ));
        }
        winner
    })
}

fn update_best(best: &mut Option<CandidatePlan>, cand: CandidatePlan) {
    if best.as_ref().is_none_or(|cur| cand.is_better_than(cur)) {
        *best = Some(cand);
    }
}

fn eval_single_node_candidates(
    req: &PlacementRequest,
    tier: &QuantTierOption,
    metrics: &TierMetrics,
    pool: &[usize],
) -> Vec<CandidatePlan> {
    let l = req.model.num_layers;
    let total_vram_base = metrics
        .range_vram(0, l)
        .saturating_add(req.model.embed_bytes)
        .saturating_add(req.model.lm_head_bytes)
        .saturating_add(req.model.drafter_bytes);
    let total_disk = metrics.range_disk(0, l);
    let total_lru = metrics.range_lru(0, l);
    let total_active = metrics
        .range_active(0, l)
        .saturating_add(req.model.lm_head_bytes);

    let mut out = Vec::new();
    for &idx in pool {
        let node = &req.nodes[idx];
        let Some((est_vram, est_host_ram)) = check_node_fit(
            node,
            req.safety_headroom_frac,
            total_vram_base,
            total_disk,
            total_lru,
        ) else {
            continue;
        };

        let decode_ms = bytes_to_ms(total_active, node.bandwidth_gb_s);
        let tok_s = ms_to_tok_s(decode_ms);
        let stage = StagePlacement {
            node_id: node.id.clone(),
            host_id: node.host_id.clone(),
            tier: node.tier,
            layer_start: 0,
            layer_end: l,
            est_vram_bytes: est_vram,
            est_disk_bytes: total_disk,
            est_attached_host_ram_bytes: est_host_ram,
            est_decode_ms: decode_ms,
        };
        let plan = ClusterPlacementPlan {
            strategy: PlacementStrategy::SingleNode,
            selected_quant_tier: tier.name.clone(),
            offload_sparse_tables_to_disk: tier.offload_sparse_tables_to_disk,
            stages: vec![stage],
            zero_kv_crossings: true,
            est_decode_ms: decode_ms,
            est_tok_per_sec: tok_s,
            notes: vec![format!(
                "SingleNode on '{}' ([0..{}), est {:.2} ms/tok, {:.1} tok/s).",
                node.id, l, decode_ms, tok_s
            )],
        };
        let vram_budget = node.vram_budget(req.safety_headroom_frac).max(1);
        out.push(CandidatePlan {
            plan,
            objective_score: decode_ms,
            max_disk_ratio: ratio_u64(total_disk, node.disk_bytes),
            max_vram_ratio: est_vram as f64 / vram_budget as f64,
            stage0_bw: node.bandwidth_gb_s,
        });
    }
    out
}

fn build_data_parallel_plan(
    req: &PlacementRequest,
    tier: &QuantTierOption,
    single_feasible: &[CandidatePlan],
) -> ClusterPlacementPlan {
    let stages: Vec<StagePlacement> = single_feasible
        .iter()
        .map(|c| c.plan.stages[0].clone())
        .collect();
    let best_latency_ms = stages
        .iter()
        .map(|s| s.est_decode_ms)
        .fold(f64::INFINITY, f64::min);
    let agg_tok_s: f64 = stages.iter().map(|s| ms_to_tok_s(s.est_decode_ms)).sum();
    let node_ids_str = stages
        .iter()
        .map(|s| s.node_id.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let replica_count = stages.len();
    ClusterPlacementPlan {
        strategy: PlacementStrategy::DataParallel,
        selected_quant_tier: tier.name.clone(),
        offload_sparse_tables_to_disk: tier.offload_sparse_tables_to_disk,
        stages,
        zero_kv_crossings: true,
        est_decode_ms: best_latency_ms,
        est_tok_per_sec: agg_tok_s,
        notes: vec![format!(
            "DataParallel across {} Tier-1 replicas [{}] for concurrency (best replica {:.2} ms/tok, aggregate {:.1} tok/s, {} layers each).",
            replica_count, node_ids_str, best_latency_ms, agg_tok_s, req.model.num_layers
        )],
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Evaluates same-node P2P homogeneous groups and computes per-rank sharded VRAM, disk, LRU, and AllReduce latency."
)]
fn eval_tensor_parallel_candidates(
    req: &PlacementRequest,
    tier: &QuantTierOption,
    metrics: &TierMetrics,
    tier1_indices: &[usize],
) -> Vec<CandidatePlan> {
    // Group Tier-1 nodes by (host_id, p2p_domain) when p2p_domain is Some(_).
    let mut groups: HashMap<(&str, u32), Vec<usize>> = HashMap::new();
    for &idx in tier1_indices {
        let node = &req.nodes[idx];
        if let Some(domain) = node.p2p_domain {
            groups
                .entry((node.host_id.as_str(), domain))
                .or_default()
                .push(idx);
        }
    }

    let l = req.model.num_layers;
    let total_vram_base = metrics
        .range_vram(0, l)
        .saturating_add(req.model.embed_bytes)
        .saturating_add(req.model.lm_head_bytes)
        .saturating_add(req.model.drafter_bytes);
    let total_disk = metrics.range_disk(0, l);
    let total_lru = metrics.range_lru(0, l);
    let total_active = metrics
        .range_active(0, l)
        .saturating_add(req.model.lm_head_bytes);

    let mut out = Vec::new();
    let mut keys: Vec<(&str, u32)> = groups.keys().copied().collect();
    keys.sort_unstable();

    for key in keys {
        let group = &groups[&key];
        if group.len() < 2 {
            continue;
        }
        // Extract homogeneous subgroups (same tier, VRAM/BW within 5%).
        let mut subgroups: Vec<Vec<usize>> = Vec::new();
        for &idx in group {
            let n = &req.nodes[idx];
            if let Some(sg) = subgroups.iter_mut().find(|sg| {
                let rep = &req.nodes[sg[0]];
                are_homogeneous(rep, n)
            }) {
                sg.push(idx);
            } else {
                subgroups.push(vec![idx]);
            }
        }

        for sg in subgroups {
            if sg.len() < 2 {
                continue;
            }
            for tp in 2..=sg.len() {
                let subset = &sg[..tp];
                let sharded_vram_base = total_vram_base.div_ceil(tp as u64);
                let sharded_lru = total_lru.div_ceil(tp as u64);

                let mut stages = Vec::with_capacity(tp);
                let mut feasible = true;
                let mut max_disk_ratio = 0.0_f64;
                let mut max_vram_ratio = 0.0_f64;
                let mut min_bw = f64::INFINITY;

                for &idx in subset {
                    let node = &req.nodes[idx];
                    let Some((est_vram, est_host_ram)) = check_node_fit(
                        node,
                        req.safety_headroom_frac,
                        sharded_vram_base,
                        total_disk,
                        sharded_lru,
                    ) else {
                        feasible = false;
                        break;
                    };
                    min_bw = min_bw.min(node.bandwidth_gb_s);
                    let vram_budget = node.vram_budget(req.safety_headroom_frac).max(1);
                    max_vram_ratio = max_vram_ratio.max(est_vram as f64 / vram_budget as f64);
                    max_disk_ratio = max_disk_ratio.max(ratio_u64(total_disk, node.disk_bytes));
                    stages.push(StagePlacement {
                        node_id: node.id.clone(),
                        host_id: node.host_id.clone(),
                        tier: node.tier,
                        layer_start: 0,
                        layer_end: l,
                        est_vram_bytes: est_vram,
                        est_disk_bytes: total_disk,
                        est_attached_host_ram_bytes: est_host_ram,
                        est_decode_ms: 0.0,
                    });
                }

                if !feasible {
                    continue;
                }

                // 2 AllReduces per layer (attention O-proj + FFN/MoE down-proj).
                let ring_factor = 2.0 * ((tp - 1) as f64) / (tp as f64);
                let per_ar_ms = DEFAULT_P2P_ALLREDUCE_LATENCY_MS
                    + bytes_to_ms(
                        scale_u64(req.model.activation_bytes_per_tok, ring_factor),
                        DEFAULT_P2P_BW_GB_S,
                    );
                let allreduce_ms = (2 * l) as f64 * per_ar_ms;
                let compute_ms = bytes_to_ms(total_active, (tp as f64) * min_bw);
                let decode_ms = compute_ms + allreduce_ms;
                let tok_s = ms_to_tok_s(decode_ms);

                for st in &mut stages {
                    st.est_decode_ms = decode_ms;
                }
                let node_ids_str = stages
                    .iter()
                    .map(|s| s.node_id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                let plan = ClusterPlacementPlan {
                    strategy: PlacementStrategy::TensorParallel,
                    selected_quant_tier: tier.name.clone(),
                    offload_sparse_tables_to_disk: tier.offload_sparse_tables_to_disk,
                    stages,
                    zero_kv_crossings: true,
                    est_decode_ms: decode_ms,
                    est_tok_per_sec: tok_s,
                    notes: vec![format!(
                        "TensorParallel (TP={tp}) on same-node P2P domain {} [{}] (compute {:.2} ms + AllReduce {:.2} ms = {:.2} ms/tok).",
                        key.1, node_ids_str, compute_ms, allreduce_ms, decode_ms
                    )],
                };
                out.push(CandidatePlan {
                    plan,
                    objective_score: decode_ms,
                    max_disk_ratio,
                    max_vram_ratio,
                    stage0_bw: req.nodes[subset[0]].bandwidth_gb_s,
                });
            }
        }
    }

    out
}

fn eval_pipeline_parallel_candidates(
    req: &PlacementRequest,
    tier: &QuantTierOption,
    metrics: &TierMetrics,
    tier1_indices: &[usize],
    tier2_indices: &[usize],
) -> Vec<CandidatePlan> {
    let total_nodes = tier1_indices.len() + tier2_indices.len();
    let max_k = total_nodes.min(req.model.num_layers);
    if max_k < 2 {
        return Vec::new();
    }

    let orderings = enumerate_pp_node_orderings(req, tier1_indices, tier2_indices, max_k);
    let mut out = Vec::new();
    for ordering in orderings {
        if let Some(cand) = solve_pp_exact_dp(req, tier, metrics, &ordering) {
            out.push(cand);
        }
    }
    out
}

/// Canonical hardware + host-locality key for pruning symmetric node permutations while
/// preserving distinct VRAM, bandwidth, disk, P2P, and multi-GPU-per-host locality patterns.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct NodeHwKey {
    tier: DeviceTier,
    usable_vram_bytes: u64,
    attached_host_ram_bytes: u64,
    bw_milli: u64,
    disk_bytes: u64,
    p2p_domain: Option<u32>,
    lan_rtt_micro: u64,
    lan_bw_milli: u64,
}

impl NodeHwKey {
    fn from_node(n: &ClusterNode) -> Self {
        Self {
            tier: n.tier,
            usable_vram_bytes: n.usable_vram_bytes,
            attached_host_ram_bytes: n.attached_host_ram_bytes,
            bw_milli: non_neg_round_u64(n.bandwidth_gb_s * 1000.0),
            disk_bytes: n.disk_bytes,
            p2p_domain: n.p2p_domain,
            lan_rtt_micro: non_neg_round_u64(n.lan_rtt_ms * 1000.0),
            lan_bw_milli: non_neg_round_u64(n.lan_bw_gb_s * 1000.0),
        }
    }
}

/// Canonical signature of an ordered node sequence `(NodeHwKey, canonical_host_group_id)`.
fn canonical_ordering_sig(req: &PlacementRequest, ord: &[usize]) -> Vec<(NodeHwKey, usize)> {
    let mut host_map: HashMap<&str, usize> = HashMap::new();
    let mut sig = Vec::with_capacity(ord.len());
    for &idx in ord {
        let node = &req.nodes[idx];
        let next_id = host_map.len();
        let host_gid = *host_map.entry(node.host_id.as_str()).or_insert(next_id);
        sig.push((NodeHwKey::from_node(node), host_gid));
    }
    sig
}

/// Generates candidate node orderings for `k = 2..=max_k`.
///
/// - When `tier2_indices` is non-empty (spillover phase), Tier-1 nodes always precede Tier-2
///   `CpuHost` nodes so primary GPUs receive the leading layers and CPU nodes receive only the
///   trailing overflow.
/// - For small clusters (`<= 6` nodes), explores all distinct hardware/locality permutations of
///   every subset of size `2..=max_k` (pruning identical hardware symmetries).
/// - For larger clusters (`> 6` nodes), evaluates greedy bandwidth/VRAM/disk orderings.
#[expect(
    clippy::too_many_lines,
    reason = "Handles exact symmetry-pruned permutations for small clusters, greedy orderings for large clusters, and Tier-1-before-Tier-2 spillover orderings."
)]
fn enumerate_pp_node_orderings(
    req: &PlacementRequest,
    tier1_indices: &[usize],
    tier2_indices: &[usize],
    max_k: usize,
) -> Vec<Vec<usize>> {
    let mut orderings = Vec::new();
    let mut seen_sigs: HashSet<Vec<(NodeHwKey, usize)>> = HashSet::new();

    let push_if_unique = |ord: Vec<usize>,
                          orderings: &mut Vec<Vec<usize>>,
                          seen: &mut HashSet<Vec<(NodeHwKey, usize)>>| {
        if seen.insert(canonical_ordering_sig(req, &ord)) {
            orderings.push(ord);
        }
    };

    if tier2_indices.is_empty() {
        if tier1_indices.len() <= MAX_EXACT_PERM_STAGES {
            let mut cur = Vec::with_capacity(max_k);
            let mut used = vec![false; tier1_indices.len()];
            for k in 2..=max_k {
                gen_distinct_perms(
                    req,
                    tier1_indices,
                    k,
                    &mut used,
                    &mut cur,
                    &mut seen_sigs,
                    &mut orderings,
                );
            }
        } else {
            // Greedy orderings for large clusters (> 6 Tier-1 nodes).
            let mut by_input = tier1_indices.to_vec();
            let mut by_disk = tier1_indices.to_vec();
            by_disk.sort_by(|&a, &b| {
                req.nodes[b]
                    .disk_bytes
                    .cmp(&req.nodes[a].disk_bytes)
                    .then_with(|| {
                        req.nodes[b]
                            .bandwidth_gb_s
                            .total_cmp(&req.nodes[a].bandwidth_gb_s)
                    })
                    .then_with(|| {
                        req.nodes[b]
                            .usable_vram_bytes
                            .cmp(&req.nodes[a].usable_vram_bytes)
                    })
            });
            let mut by_bw = tier1_indices.to_vec();
            by_bw.sort_by(|&a, &b| {
                req.nodes[b]
                    .bandwidth_gb_s
                    .total_cmp(&req.nodes[a].bandwidth_gb_s)
                    .then_with(|| {
                        req.nodes[b]
                            .usable_vram_bytes
                            .cmp(&req.nodes[a].usable_vram_bytes)
                    })
                    .then_with(|| req.nodes[b].disk_bytes.cmp(&req.nodes[a].disk_bytes))
            });
            let mut by_vram = tier1_indices.to_vec();
            by_vram.sort_by(|&a, &b| {
                req.nodes[b]
                    .usable_vram_bytes
                    .cmp(&req.nodes[a].usable_vram_bytes)
                    .then_with(|| {
                        req.nodes[b]
                            .bandwidth_gb_s
                            .total_cmp(&req.nodes[a].bandwidth_gb_s)
                    })
            });

            for base in [&mut by_input, &mut by_disk, &mut by_bw, &mut by_vram] {
                for k in 2..=max_k.min(base.len()) {
                    push_if_unique(base[..k].to_vec(), &mut orderings, &mut seen_sigs);
                }
            }
        }
    } else {
        // Tier-1 + Tier-2 spillover phase: always place Tier-1 nodes before Tier-2 CpuHost nodes,
        // and include at least one Tier-2 node (pure Tier-1 was already tried in Phase 1).
        let t1_orders: Vec<Vec<usize>> = if tier1_indices.is_empty() {
            vec![Vec::new()]
        } else if tier1_indices.len() <= 4 {
            let mut res = Vec::new();
            let mut seen_t1 = HashSet::new();
            let mut cur = Vec::new();
            let mut used = vec![false; tier1_indices.len()];
            for k1 in 1..=tier1_indices.len() {
                gen_distinct_perms(
                    req,
                    tier1_indices,
                    k1,
                    &mut used,
                    &mut cur,
                    &mut seen_t1,
                    &mut res,
                );
            }
            res
        } else {
            let mut by_bw = tier1_indices.to_vec();
            by_bw.sort_by(|&a, &b| {
                req.nodes[b]
                    .bandwidth_gb_s
                    .total_cmp(&req.nodes[a].bandwidth_gb_s)
            });
            vec![tier1_indices.to_vec(), by_bw]
        };

        let mut t2_sorted = tier2_indices.to_vec();
        t2_sorted.sort_by(|&a, &b| {
            req.nodes[b]
                .bandwidth_gb_s
                .total_cmp(&req.nodes[a].bandwidth_gb_s)
                .then_with(|| {
                    req.nodes[b]
                        .usable_vram_bytes
                        .cmp(&req.nodes[a].usable_vram_bytes)
                })
        });

        for t1 in &t1_orders {
            for k2 in 1..=t2_sorted.len() {
                let total_k = t1.len() + k2;
                if total_k < 2 || total_k > max_k {
                    continue;
                }
                let mut combined = Vec::with_capacity(total_k);
                combined.extend_from_slice(t1);
                combined.extend_from_slice(&t2_sorted[..k2]);
                push_if_unique(combined, &mut orderings, &mut seen_sigs);
            }
        }
    }

    orderings
}

fn gen_distinct_perms(
    req: &PlacementRequest,
    pool: &[usize],
    target_len: usize,
    used: &mut [bool],
    cur: &mut Vec<usize>,
    seen_full: &mut HashSet<Vec<(NodeHwKey, usize)>>,
    out: &mut Vec<Vec<usize>>,
) {
    if cur.len() == target_len {
        if seen_full.insert(canonical_ordering_sig(req, cur)) {
            out.push(cur.clone());
        }
        return;
    }

    // Map already-placed host_ids to canonical indices so nodes sharing a host with an
    // already-placed node stay distinct from nodes on fresh hosts.
    let mut placed_hosts: HashMap<&str, usize> = HashMap::new();
    for &idx in cur.iter() {
        let h = req.nodes[idx].host_id.as_str();
        let next_id = placed_hosts.len();
        placed_hosts.entry(h).or_insert(next_id);
    }

    let mut used_key_at_depth: Vec<(NodeHwKey, Option<usize>, usize)> = Vec::new();
    for pos in 0..pool.len() {
        if used[pos] {
            continue;
        }
        let node = &req.nodes[pool[pos]];
        let host_rel = placed_hosts.get(node.host_id.as_str()).copied();
        let remaining_same_host = pool
            .iter()
            .enumerate()
            .filter(|&(j, &other_idx)| !used[j] && req.nodes[other_idx].host_id == node.host_id)
            .count();
        let depth_key = (NodeHwKey::from_node(node), host_rel, remaining_same_host);
        if used_key_at_depth.contains(&depth_key) {
            continue;
        }
        used_key_at_depth.push(depth_key);
        used[pos] = true;
        cur.push(pool[pos]);
        gen_distinct_perms(req, pool, target_len, used, cur, seen_full, out);
        cur.pop();
        used[pos] = false;
    }
}

/// One Pareto-tracked DP state at `(stage_idx, end_layer)`.
#[derive(Debug, Clone)]
struct DpState {
    sum_stage_ms: f64,
    max_stage_ms: f64,
    sum_wire_ms: f64,
    sum_penalty_ms: f64,
    kv_crossings: usize,
    max_disk_ratio: f64,
    max_vram_ratio: f64,
    start_layer: usize,
    prev_state_idx: usize,
    est_vram_bytes: u64,
    est_disk_bytes: u64,
    est_host_ram_bytes: u64,
    stage_decode_ms: f64,
}

impl DpState {
    fn objective(&self, objective: PlacementObjective, total_stages: usize) -> f64 {
        let core = match objective {
            PlacementObjective::MinLatency => self.sum_stage_ms,
            PlacementObjective::MaxThroughput => self.max_stage_ms,
            PlacementObjective::Balanced => {
                0.5 * self.sum_stage_ms + 0.5 * (total_stages as f64) * self.max_stage_ms
            }
        };
        core + self.sum_wire_ms + self.sum_penalty_ms
    }

    fn dominates(&self, other: &Self, objective: PlacementObjective) -> bool {
        if self.kv_crossings > other.kv_crossings
            || self.sum_penalty_ms > other.sum_penalty_ms + OBJECTIVE_TIE_EPS_MS
        {
            return false;
        }
        match objective {
            PlacementObjective::MinLatency => {
                self.sum_stage_ms + self.sum_wire_ms + self.sum_penalty_ms
                    <= other.sum_stage_ms
                        + other.sum_wire_ms
                        + other.sum_penalty_ms
                        + OBJECTIVE_TIE_EPS_MS
            }
            PlacementObjective::MaxThroughput => {
                self.max_stage_ms <= other.max_stage_ms + OBJECTIVE_TIE_EPS_MS
                    && self.sum_stage_ms <= other.sum_stage_ms + OBJECTIVE_TIE_EPS_MS
            }
            PlacementObjective::Balanced => {
                self.sum_stage_ms <= other.sum_stage_ms + OBJECTIVE_TIE_EPS_MS
                    && self.max_stage_ms <= other.max_stage_ms + OBJECTIVE_TIE_EPS_MS
            }
        }
    }
}

fn insert_pareto_state(
    frontier: &mut Vec<DpState>,
    cand: DpState,
    objective: PlacementObjective,
    total_stages: usize,
) {
    if objective == PlacementObjective::MinLatency {
        let replace = frontier.first().is_none_or(|cur| {
            let d =
                cand.objective(objective, total_stages) - cur.objective(objective, total_stages);
            if d.abs() > OBJECTIVE_TIE_EPS_MS {
                d < 0.0
            } else if cand.kv_crossings != cur.kv_crossings {
                cand.kv_crossings < cur.kv_crossings
            } else if (cand.max_disk_ratio - cur.max_disk_ratio).abs() > 1e-6 {
                cand.max_disk_ratio < cur.max_disk_ratio
            } else {
                cand.max_vram_ratio < cur.max_vram_ratio
            }
        });
        if replace {
            frontier.clear();
            frontier.push(cand);
        }
        return;
    }

    if frontier.iter().any(|cur| cur.dominates(&cand, objective)) {
        return;
    }
    frontier.retain(|cur| !cand.dominates(cur, objective));
    frontier.push(cand);
    if frontier.len() > MAX_PARETO_STATES {
        frontier.sort_by(|a, b| {
            a.objective(objective, total_stages)
                .total_cmp(&b.objective(objective, total_stages))
        });
        frontier.truncate(MAX_PARETO_STATES);
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Exact DP solver computes stage-0 initialization, cut transitions with KV/candidate/drafter affinity penalties, and backtracking in one self-contained routine."
)]
fn solve_pp_exact_dp(
    req: &PlacementRequest,
    tier: &QuantTierOption,
    metrics: &TierMetrics,
    ordering: &[usize],
) -> Option<CandidatePlan> {
    let k = ordering.len();
    let l = req.model.num_layers;
    if k < 2 || k > l {
        return None;
    }

    // dp[stage][end_layer] -> Pareto frontier of optimal partial partitions covering 0..end_layer.
    let mut dp: Vec<Vec<Vec<DpState>>> = vec![vec![Vec::new(); l + 1]; k];

    // Stage 0: [0..end) on ordering[0]
    let node0 = &req.nodes[ordering[0]];
    let budget0 = node0.vram_budget(req.safety_headroom_frac).max(1);
    for (end, cell) in dp[0].iter_mut().enumerate().take(l - (k - 1) + 1).skip(1) {
        let vram_base = metrics
            .range_vram(0, end)
            .saturating_add(req.model.embed_bytes);
        let disk = metrics.range_disk(0, end);
        let lru = metrics.range_lru(0, end);
        let Some((est_vram, est_host_ram)) =
            check_node_fit(node0, req.safety_headroom_frac, vram_base, disk, lru)
        else {
            // Stage VRAM/disk/LRU grow monotonically with `end`; stop scanning larger `end`.
            break;
        };
        let stage_ms = bytes_to_ms(metrics.range_active(0, end), node0.bandwidth_gb_s);
        cell.push(DpState {
            sum_stage_ms: stage_ms,
            max_stage_ms: stage_ms,
            sum_wire_ms: 0.0,
            sum_penalty_ms: 0.0,
            kv_crossings: 0,
            max_disk_ratio: ratio_u64(disk, node0.disk_bytes),
            max_vram_ratio: est_vram as f64 / budget0 as f64,
            start_layer: 0,
            prev_state_idx: 0,
            est_vram_bytes: est_vram,
            est_disk_bytes: disk,
            est_host_ram_bytes: est_host_ram,
            stage_decode_ms: stage_ms,
        });
    }

    // Stages 1..k
    for stage in 1..k {
        let prev_node = &req.nodes[ordering[stage - 1]];
        let node = &req.nodes[ordering[stage]];
        let is_last = stage + 1 == k;
        let budget = node.vram_budget(req.safety_headroom_frac).max(1);
        let (link_rtt_ms, link_bw_gb_s) = inter_node_link(prev_node, node);
        let wire_ms = link_rtt_ms + bytes_to_ms(req.model.activation_bytes_per_tok, link_bw_gb_s);

        let fixed_vram = if is_last {
            req.model
                .lm_head_bytes
                .saturating_add(req.model.drafter_bytes)
                .saturating_add(if req.model.drafter_bytes > 0 {
                    req.model.embed_bytes
                } else {
                    0
                })
        } else {
            0
        };
        let fixed_active = if is_last { req.model.lm_head_bytes } else { 0 };

        let end_lo = if is_last { l } else { stage + 1 };
        let end_hi = if is_last { l } else { l - (k - 1 - stage) };

        for start in stage..end_hi {
            if dp[stage - 1][start].is_empty() {
                continue;
            }
            let (kv_cross_cnt, crossed_kv_bytes) = metrics.kv_crossings_at_cut[start];
            let cand_cross_cnt = metrics.candidate_crossings_at_cut[start];

            let mut cut_penalty_ms = 0.0;
            if kv_cross_cnt > 0 {
                cut_penalty_ms += (kv_cross_cnt as f64) * KV_CROSSING_PENALTY_BASE_MS
                    + bytes_to_ms(crossed_kv_bytes, link_bw_gb_s);
            }
            if cand_cross_cnt > 0 {
                let cand_bytes = (req.model.target_context_tokens as u64).min(4096) * 4;
                cut_penalty_ms += (cand_cross_cnt as f64)
                    * (CANDIDATE_CROSSING_PENALTY_BASE_MS + bytes_to_ms(cand_bytes, link_bw_gb_s));
            }
            if is_last && !req.model.drafter_target_layers.is_empty() {
                let remote_taps = req
                    .model
                    .drafter_target_layers
                    .iter()
                    .filter(|&&t| t < start)
                    .count();
                if remote_taps > 0 {
                    cut_penalty_ms +=
                        (remote_taps as f64) * (REMOTE_DRAFTER_TAP_PENALTY_BASE_MS + wire_ms);
                }
            }

            for end in (start + 1).max(end_lo)..=end_hi {
                let vram_base = metrics.range_vram(start, end).saturating_add(fixed_vram);
                let disk = metrics.range_disk(start, end);
                let lru = metrics.range_lru(start, end);
                let Some((est_vram, est_host_ram)) =
                    check_node_fit(node, req.safety_headroom_frac, vram_base, disk, lru)
                else {
                    break;
                };

                let stage_active = metrics
                    .range_active(start, end)
                    .saturating_add(fixed_active);
                let stage_ms = bytes_to_ms(stage_active, node.bandwidth_gb_s);
                let stage_disk_ratio = ratio_u64(disk, node.disk_bytes);
                let stage_vram_ratio = est_vram as f64 / budget as f64;

                for prev_idx in 0..dp[stage - 1][start].len() {
                    let prev = &dp[stage - 1][start][prev_idx];
                    let cand = DpState {
                        sum_stage_ms: prev.sum_stage_ms + stage_ms,
                        max_stage_ms: prev.max_stage_ms.max(stage_ms),
                        sum_wire_ms: prev.sum_wire_ms + wire_ms,
                        sum_penalty_ms: prev.sum_penalty_ms + cut_penalty_ms,
                        kv_crossings: prev.kv_crossings + kv_cross_cnt,
                        max_disk_ratio: prev.max_disk_ratio.max(stage_disk_ratio),
                        max_vram_ratio: prev.max_vram_ratio.max(stage_vram_ratio),
                        start_layer: start,
                        prev_state_idx: prev_idx,
                        est_vram_bytes: est_vram,
                        est_disk_bytes: disk,
                        est_host_ram_bytes: est_host_ram,
                        stage_decode_ms: stage_ms,
                    };
                    insert_pareto_state(&mut dp[stage][end], cand, req.objective, k);
                }
            }
        }
    }

    let final_states = &dp[k - 1][l];
    if final_states.is_empty() {
        return None;
    }

    let (best_idx, best_final) = final_states.iter().enumerate().min_by(|(_, a), (_, b)| {
        let oa = a.objective(req.objective, k);
        let ob = b.objective(req.objective, k);
        if (oa - ob).abs() > OBJECTIVE_TIE_EPS_MS {
            oa.total_cmp(&ob)
        } else if a.kv_crossings != b.kv_crossings {
            a.kv_crossings.cmp(&b.kv_crossings)
        } else if (a.max_disk_ratio - b.max_disk_ratio).abs() > 1e-6 {
            a.max_disk_ratio.total_cmp(&b.max_disk_ratio)
        } else {
            a.max_vram_ratio.total_cmp(&b.max_vram_ratio)
        }
    })?;

    // Backtrack stage boundaries.
    let mut stages = Vec::with_capacity(k);
    let mut cur_end = l;
    let mut cur_state_idx = best_idx;
    for stage in (0..k).rev() {
        let st = &dp[stage][cur_end][cur_state_idx];
        let node = &req.nodes[ordering[stage]];
        stages.push(StagePlacement {
            node_id: node.id.clone(),
            host_id: node.host_id.clone(),
            tier: node.tier,
            layer_start: st.start_layer,
            layer_end: cur_end,
            est_vram_bytes: st.est_vram_bytes,
            est_disk_bytes: st.est_disk_bytes,
            est_attached_host_ram_bytes: st.est_host_ram_bytes,
            est_decode_ms: st.stage_decode_ms,
        });
        cur_end = st.start_layer;
        cur_state_idx = st.prev_state_idx;
    }
    stages.reverse();

    let end_to_end_ms = best_final.sum_stage_ms + best_final.sum_wire_ms;
    let est_tok_per_sec = match req.objective {
        PlacementObjective::MaxThroughput => ms_to_tok_s(best_final.max_stage_ms),
        PlacementObjective::MinLatency | PlacementObjective::Balanced => ms_to_tok_s(end_to_end_ms),
    };
    let zero_kv_crossings = best_final.kv_crossings == 0;
    let stage_summary: Vec<String> = stages
        .iter()
        .map(|s| format!("{}[{}..{})", s.node_id, s.layer_start, s.layer_end))
        .collect();
    let mut notes = vec![format!(
        "PipelineParallel ({:?}) across {} stages: {} (end-to-end {:.2} ms/tok, wire {:.2} ms).",
        req.objective,
        k,
        stage_summary.join(" -> "),
        end_to_end_ms,
        best_final.sum_wire_ms
    )];
    if zero_kv_crossings {
        notes.push("Zero KV-sharing crossings across all pipeline cuts.".to_owned());
    } else {
        notes.push(format!(
            "{} KV-sharing boundary crossing(s) required to satisfy VRAM/disk budgets.",
            best_final.kv_crossings
        ));
    }

    let objective_score = best_final.objective(req.objective, k);
    let plan = ClusterPlacementPlan {
        strategy: PlacementStrategy::PipelineParallel,
        selected_quant_tier: tier.name.clone(),
        offload_sparse_tables_to_disk: tier.offload_sparse_tables_to_disk,
        stages,
        zero_kv_crossings,
        est_decode_ms: end_to_end_ms,
        est_tok_per_sec,
        notes,
    };

    Some(CandidatePlan {
        plan,
        objective_score,
        max_disk_ratio: best_final.max_disk_ratio,
        max_vram_ratio: best_final.max_vram_ratio,
        stage0_bw: req.nodes[ordering[0]].bandwidth_gb_s,
    })
}

/// Verifies hard VRAM, disk, and LRU host-RAM / spare-VRAM constraints on one node.
/// Returns `Some((est_vram_bytes, est_attached_host_ram_bytes))` when feasible.
fn check_node_fit(
    node: &ClusterNode,
    safety_headroom_frac: f64,
    vram_base: u64,
    disk_bytes: u64,
    lru_ram_bytes: u64,
) -> Option<(u64, u64)> {
    let vram_budget = node.vram_budget(safety_headroom_frac);
    if vram_base > vram_budget || disk_bytes > node.disk_bytes {
        return None;
    }
    let spare_vram = vram_budget.saturating_sub(vram_base);
    if lru_ram_bytes > node.attached_host_ram_bytes.max(spare_vram) {
        return None;
    }
    if lru_ram_bytes <= node.attached_host_ram_bytes {
        Some((vram_base, lru_ram_bytes))
    } else {
        // Unified-memory or low-host-RAM node absorbs the LRU cache in spare VRAM.
        Some((vram_base.saturating_add(lru_ram_bytes), 0))
    }
}

/// Resolves `(rtt_ms, bandwidth_gb_s)` for a pipeline cut between two cluster nodes.
fn inter_node_link(a: &ClusterNode, b: &ClusterNode) -> (f64, f64) {
    if a.host_id == b.host_id {
        if a.tier.is_tier1()
            && b.tier.is_tier1()
            && a.p2p_domain.is_some()
            && a.p2p_domain == b.p2p_domain
        {
            return (DEFAULT_P2P_RTT_MS, DEFAULT_P2P_BW_GB_S);
        }
        if a.tier == DeviceTier::CpuHost {
            return (
                non_neg_or(a.lan_rtt_ms, DEFAULT_PCIE_RTT_MS),
                pos_or(a.lan_bw_gb_s, DEFAULT_PCIE_BW_GB_S),
            );
        }
        if b.tier == DeviceTier::CpuHost {
            return (
                non_neg_or(b.lan_rtt_ms, DEFAULT_PCIE_RTT_MS),
                pos_or(b.lan_bw_gb_s, DEFAULT_PCIE_BW_GB_S),
            );
        }
        return (DEFAULT_PCIE_RTT_MS, DEFAULT_PCIE_BW_GB_S);
    }

    let rtt = a.lan_rtt_ms.max(b.lan_rtt_ms).max(0.0);
    let bw = match (a.lan_bw_gb_s > 0.0, b.lan_bw_gb_s > 0.0) {
        (true, true) => a.lan_bw_gb_s.min(b.lan_bw_gb_s),
        (true, false) => a.lan_bw_gb_s,
        (false, true) => b.lan_bw_gb_s,
        (false, false) => 0.1,
    };
    (rtt, bw)
}

fn are_homogeneous(a: &ClusterNode, b: &ClusterNode) -> bool {
    if a.tier != b.tier {
        return false;
    }
    let vram_max = a.usable_vram_bytes.max(b.usable_vram_bytes) as f64;
    let vram_min = a.usable_vram_bytes.min(b.usable_vram_bytes) as f64;
    let bw_max = a.bandwidth_gb_s.max(b.bandwidth_gb_s);
    let bw_min = a.bandwidth_gb_s.min(b.bandwidth_gb_s);
    (vram_max == 0.0 || vram_min / vram_max >= 0.95) && (bw_max > 0.0 && bw_min / bw_max >= 0.95)
}

#[expect(
    clippy::cast_sign_loss,
    reason = "Input is clamped to >= 0.0 before casting to u64."
)]
fn non_neg_round_u64(value: f64) -> u64 {
    value.round().max(0.0) as u64
}

fn scale_u64(value: u64, scale: f64) -> u64 {
    non_neg_round_u64((value as f64) * scale)
}

fn bytes_to_ms(bytes: u64, bandwidth_gb_s: f64) -> f64 {
    if bytes == 0 {
        return 0.0;
    }
    let bw = bandwidth_gb_s.max(1e-6);
    (bytes as f64) / (bw * 1.0e9) * 1000.0
}

fn ms_to_tok_s(ms: f64) -> f64 {
    if ms > 0.0 { 1000.0 / ms } else { 0.0 }
}

fn ratio_u64(used: u64, capacity: u64) -> f64 {
    if used == 0 {
        0.0
    } else if capacity == 0 {
        1.0
    } else {
        (used as f64) / (capacity as f64)
    }
}

fn pos_or(val: f64, fallback: f64) -> f64 {
    if val > 0.0 && val.is_finite() {
        val
    } else {
        fallback
    }
}

fn non_neg_or(val: f64, fallback: f64) -> f64 {
    if val >= 0.0 && val.is_finite() {
        val
    } else {
        fallback
    }
}
