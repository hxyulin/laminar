//! Automatic SPMD distributed graph sharding & collective insertion passes
//! (DDP, ZeRO-2, FSDP, Megatron-style Tensor Parallelism, and Hybrid DP×TP).
//!
//! Operates directly on SSA [`ModelGraph`]s (inference or training) and emits
//! [`OpKind::AllReduce`], [`OpKind::AllGather`], and [`OpKind::ReduceScatter`] on
//! [`StreamId::COMM`] so communication overlaps with compute streams.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::ensure;
use serde::{Deserialize, Serialize};

use super::ir::{BufferKind, Dim, ModelGraph, NodeId, OpKind, Shape, StreamId, TensorId};

pub use super::placement::{
    ClusterNode, ClusterPlacementPlan, DEFAULT_PCIE_BW_GB_S, DEFAULT_PCIE_RTT_MS,
    DEFAULT_SAFETY_HEADROOM_FRAC, DeviceTier, HostHardwareSpec, PlacementLayerSpec,
    PlacementModelSpec, PlacementObjective, PlacementRequest, PlacementStrategy, QuantTierOption,
    StagePlacement, plan_cluster_placement,
};

/// Distributed parallelism / memory sharding strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum ShardingStrategy {
    /// Distributed Data Parallelism: replicate params, AllReduce parameter gradients on `StreamId::COMM`.
    DataParallel,
    /// ZeRO Stage 2: ReduceScatter gradients + shard optimizer state across `world_size`.
    Zero2,
    /// Fully Sharded Data Parallel (ZeRO-3): shard weights + grads + optimizer states;
    /// AllGather weights ahead of use and ReduceScatter gradients after backward.
    Fsdp,
    /// Megatron-style Tensor Parallelism: column-shard Q/K/V/gate/up, row-shard O/down + AllReduce.
    TensorParallel,
    /// 2D Hybrid Data Parallel × Tensor Parallel (`dp * tp == world_size`).
    HybridDpTp { dp: usize, tp: usize },
    /// Pipeline Parallelism across `stages` sequential layer partitions with automatic multi-stream
    /// live-cut transport derivation (captures every live residual stream across each cut).
    PipelineParallel { stages: usize },
    /// Expert Parallelism partitioning routed MoE experts across `ep` ranks with unified loader
    /// shard maps and `StreamId::COMM` combine collectives.
    ExpertParallel { ep: usize },
}

/// Configuration for [`apply_distributed_pass`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistributedConfig {
    /// Total participating ranks (`>= 1`).
    pub world_size: usize,
    /// Local rank (`0 .. world_size`).
    pub rank: usize,
    /// Sharding strategy to apply.
    pub strategy: ShardingStrategy,
    /// Optional gradient bucketing hint in bytes (default 25 MiB).
    #[serde(default = "default_bucket_bytes")]
    pub bucket_bytes: usize,
}

const fn default_bucket_bytes() -> usize {
    25 * 1024 * 1024
}

impl DistributedConfig {
    /// Creates a DDP configuration for `world_size` ranks.
    #[must_use]
    pub const fn ddp(world_size: usize, rank: usize) -> Self {
        Self {
            world_size,
            rank,
            strategy: ShardingStrategy::DataParallel,
            bucket_bytes: default_bucket_bytes(),
        }
    }

    /// Creates a ZeRO-2 configuration for `world_size` ranks.
    #[must_use]
    pub const fn zero2(world_size: usize, rank: usize) -> Self {
        Self {
            world_size,
            rank,
            strategy: ShardingStrategy::Zero2,
            bucket_bytes: default_bucket_bytes(),
        }
    }

    /// Creates an FSDP (ZeRO-3) configuration for `world_size` ranks.
    #[must_use]
    pub const fn fsdp(world_size: usize, rank: usize) -> Self {
        Self {
            world_size,
            rank,
            strategy: ShardingStrategy::Fsdp,
            bucket_bytes: default_bucket_bytes(),
        }
    }

    /// Creates a Megatron-style Tensor Parallel configuration for `world_size` ranks.
    #[must_use]
    pub const fn tensor_parallel(world_size: usize, rank: usize) -> Self {
        Self {
            world_size,
            rank,
            strategy: ShardingStrategy::TensorParallel,
            bucket_bytes: default_bucket_bytes(),
        }
    }

    /// Creates a Pipeline Parallel configuration across `stages` stages (`world_size == stages`).
    #[must_use]
    pub const fn pipeline_parallel(stages: usize, rank: usize) -> Self {
        Self {
            world_size: stages,
            rank,
            strategy: ShardingStrategy::PipelineParallel { stages },
            bucket_bytes: default_bucket_bytes(),
        }
    }

    /// Creates an Expert Parallel configuration partitioning MoE experts across `ep` ranks.
    #[must_use]
    pub const fn expert_parallel(ep: usize, rank: usize) -> Self {
        Self {
            world_size: ep,
            rank,
            strategy: ShardingStrategy::ExpertParallel { ep },
            bucket_bytes: default_bucket_bytes(),
        }
    }
}

/// One live tensor crossing a Pipeline Parallel stage boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveCutTensor {
    /// Tensor identifier live across the stage cut.
    pub tensor_id: TensorId,
    /// Human-readable tensor name.
    pub name: String,
    /// Element dtype.
    pub dtype: super::ir::DType,
    /// Symbolic tensor shape.
    pub shape: Shape,
}

/// Transport descriptor for one Pipeline Parallel stage cut (`from_stage -> to_stage`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageCutTransport {
    /// Upstream pipeline stage index.
    pub from_stage: usize,
    /// Downstream pipeline stage index.
    pub to_stage: usize,
    /// Last node index belonging to `from_stage` (or upstream).
    pub cut_after_node: NodeId,
    /// All activation/input tensors live across this stage cut (including multi-stream residuals).
    pub live_tensors: Vec<LiveCutTensor>,
}

/// Weight sharding axis/slice rule shared between execution kernels and safetensors weight loaders.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WeightShardKind {
    /// Full parameter replicated on every rank.
    Replicated,
    /// Output-dimension (row-major axis 0) shard for column-parallel linear projections.
    ColumnParallel,
    /// Input-dimension (row-major axis 1) shard for row-parallel linear projections.
    RowParallel,
    /// Contiguous routed-expert slice `[start_expert..end_expert)` for Expert Parallelism.
    ExpertRange {
        start_expert: usize,
        end_expert: usize,
        total_experts: usize,
    },
}

/// Loader-reusable per-parameter sharding descriptor emitted alongside distributed graph passes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightShardSpec {
    /// Safetensors checkpoint key or tensor name.
    pub weight_key: String,
    /// Sharding rule.
    pub kind: WeightShardKind,
    /// Sharded tensor axis (`Some(0)` for column/expert, `Some(1)` for row, `None` for replicated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_axis: Option<usize>,
    /// Total shard count across the parallel group.
    pub num_shards: usize,
    /// Rank's shard index (`0 .. num_shards`).
    pub rank_shard: usize,
}

/// Summary report returned by [`apply_distributed_pass`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributedGraphReport {
    /// Sharded and collective-annotated SSA [`ModelGraph`].
    pub graph: ModelGraph,
    /// Strategy applied.
    pub strategy: ShardingStrategy,
    /// World size.
    pub world_size: usize,
    /// Number of `AllReduce` nodes inserted.
    pub all_reduce_count: usize,
    /// Number of `AllGather` nodes inserted.
    pub all_gather_count: usize,
    /// Number of `ReduceScatter` nodes inserted.
    pub reduce_scatter_count: usize,
    /// Parameter tensors sharded (mapping weight name -> sharded dim0 factor).
    pub sharded_params: BTreeMap<String, usize>,
    /// Pipeline Parallel stage-cut live-tensor transport descriptors (non-empty for PP).
    #[serde(default)]
    pub stage_cuts: Vec<StageCutTransport>,
    /// Unified weight-loader shard map (non-empty for TP and EP).
    #[serde(default)]
    pub weight_shards: Vec<WeightShardSpec>,
}

/// Applies the requested SPMD sharding pass (`DDP`, `ZeRO-2`, `FSDP`, `TP`, or `HybridDpTp`)
/// to an inference or training [`ModelGraph`].
pub fn apply_distributed_pass(
    graph: &ModelGraph,
    cfg: &DistributedConfig,
) -> anyhow::Result<DistributedGraphReport> {
    ensure!(cfg.world_size >= 1, "world_size must be >= 1");
    ensure!(
        cfg.rank < cfg.world_size,
        "rank {} out of bounds for world_size {}",
        cfg.rank,
        cfg.world_size
    );

    if cfg.world_size == 1 {
        return Ok(DistributedGraphReport {
            graph: graph.clone(),
            strategy: cfg.strategy,
            world_size: 1,
            all_reduce_count: 0,
            all_gather_count: 0,
            reduce_scatter_count: 0,
            sharded_params: BTreeMap::new(),
            stage_cuts: Vec::new(),
            weight_shards: Vec::new(),
        });
    }

    match cfg.strategy {
        ShardingStrategy::DataParallel => apply_ddp(graph, cfg.world_size),
        ShardingStrategy::Zero2 => apply_zero_or_fsdp(graph, cfg.world_size, false),
        ShardingStrategy::Fsdp => apply_zero_or_fsdp(graph, cfg.world_size, true),
        ShardingStrategy::TensorParallel => apply_tp(graph, cfg.world_size, cfg.rank),
        ShardingStrategy::PipelineParallel { stages } => {
            ensure!(
                stages >= 1 && stages == cfg.world_size,
                "PipelineParallel requires stages ({stages}) == world_size ({})",
                cfg.world_size
            );
            apply_pp(graph, stages)
        }
        ShardingStrategy::ExpertParallel { ep } => {
            ensure!(
                ep >= 1 && ep == cfg.world_size,
                "ExpertParallel requires ep ({ep}) == world_size ({})",
                cfg.world_size
            );
            apply_ep(graph, ep, cfg.rank)
        }
        ShardingStrategy::HybridDpTp { dp, tp } => {
            ensure!(
                dp >= 1 && tp >= 1 && dp * tp == cfg.world_size,
                "HybridDpTp requires dp ({dp}) * tp ({tp}) == world_size ({})",
                cfg.world_size
            );
            let tp_rep = if tp > 1 {
                apply_tp(graph, tp, cfg.rank % tp)?
            } else {
                DistributedGraphReport {
                    graph: graph.clone(),
                    strategy: cfg.strategy,
                    world_size: 1,
                    all_reduce_count: 0,
                    all_gather_count: 0,
                    reduce_scatter_count: 0,
                    sharded_params: BTreeMap::new(),
                    stage_cuts: Vec::new(),
                    weight_shards: Vec::new(),
                }
            };
            let mut dp_rep = if dp > 1 {
                apply_ddp(&tp_rep.graph, dp)?
            } else {
                tp_rep.clone()
            };
            dp_rep.strategy = cfg.strategy;
            dp_rep.world_size = cfg.world_size;
            dp_rep.all_reduce_count += tp_rep.all_reduce_count;
            dp_rep.sharded_params.extend(tp_rep.sharded_params);
            dp_rep.weight_shards = tp_rep.weight_shards;
            Ok(dp_rep)
        }
    }
}

fn shard_leading_dim(shape: &Shape, factor: usize) -> Shape {
    let mut dims = shape.0.clone();
    if let Some(first) = dims.first_mut() {
        match first {
            Dim::Const(n) => *n = (*n).div_ceil(factor),
            other => {
                *other = Dim::DivCeil(Box::new(other.clone()), factor);
            }
        }
    }
    Shape(dims)
}

fn apply_ddp(graph: &ModelGraph, world_size: usize) -> anyhow::Result<DistributedGraphReport> {
    let mut out = ModelGraph {
        name: format!("{}_ddp{world_size}", graph.name),
        tensors: graph.tensors.clone(),
        nodes: Vec::with_capacity(graph.nodes.len() + 32),
        inputs: graph.inputs.clone(),
        outputs: graph.outputs.clone(),
    };

    // Identify gradient tensors consumed by optimizer steps or grad clip.
    let mut synced_grads: HashMap<TensorId, TensorId> = HashMap::new();
    let mut all_reduce_count = 0usize;

    for node in &graph.nodes {
        let mut new_node = node.clone();
        // If this node consumes a parameter gradient (GradClipNorm / AdamWStep / SgdStep),
        // insert an overlapped AllReduce + 1/world_size average right before it.
        if matches!(
            node.op,
            OpKind::GradClipNorm { .. } | OpKind::AdamWStep { .. } | OpKind::SgdStep { .. }
        ) {
            let grad_slot = usize::from(!matches!(node.op, OpKind::GradClipNorm { .. }));
            if let Some(&grad_tid) = node.inputs.get(grad_slot)
                && graph.tensor(grad_tid).kind == BufferKind::Gradient
            {
                let synced = if let Some(&cached) = synced_grads.get(&grad_tid) {
                    cached
                } else {
                    let gdesc = out.tensor(grad_tid).clone();
                    let reduced = out.add_gradient(
                        format!("{}.allreduce", gdesc.name),
                        gdesc.dtype,
                        gdesc.shape.clone(),
                    );
                    out.add_node_on_stream(
                        OpKind::AllReduce { world_size },
                        vec![grad_tid],
                        vec![reduced],
                        node.layer,
                        StreamId::COMM,
                        format!("{}_ddp_allreduce", gdesc.name),
                    );
                    let avg = out.add_gradient(
                        format!("{}.ddp_avg", gdesc.name),
                        gdesc.dtype,
                        gdesc.shape,
                    );
                    out.add_node_on_stream(
                        OpKind::Scale {
                            factor: 1.0 / (world_size as f32),
                        },
                        vec![reduced],
                        vec![avg],
                        node.layer,
                        StreamId::COMM,
                        format!("{}_ddp_avg", gdesc.name),
                    );
                    all_reduce_count += 1;
                    synced_grads.insert(grad_tid, avg);
                    avg
                };
                new_node.inputs[grad_slot] = synced;
            }
        }
        new_node.id = NodeId(u32::try_from(out.nodes.len()).expect("node count fits u32"));
        out.nodes.push(new_node);
    }

    out.validate()?;
    Ok(DistributedGraphReport {
        graph: out,
        strategy: ShardingStrategy::DataParallel,
        world_size,
        all_reduce_count,
        all_gather_count: 0,
        reduce_scatter_count: 0,
        sharded_params: BTreeMap::new(),
        stage_cuts: Vec::new(),
        weight_shards: Vec::new(),
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "ZeRO-2 / FSDP pass performs weight/state sharding, AllGather prefetch, and ReduceScatter insertion in one topological pass"
)]
fn apply_zero_or_fsdp(
    graph: &ModelGraph,
    world_size: usize,
    shard_weights: bool,
) -> anyhow::Result<DistributedGraphReport> {
    let suffix = if shard_weights { "fsdp" } else { "zero2" };
    let mut out = ModelGraph {
        name: format!("{}_{suffix}{world_size}", graph.name),
        tensors: graph.tensors.clone(),
        nodes: Vec::with_capacity(graph.nodes.len() + 64),
        inputs: graph.inputs.clone(),
        outputs: graph.outputs.clone(),
    };

    let mut sharded_params: BTreeMap<String, usize> = BTreeMap::new();
    let mut sharded_weight_ids: HashSet<TensorId> = HashSet::new();

    if shard_weights {
        for desc in &mut out.tensors {
            if desc.kind == BufferKind::Weight && desc.shape.numel(1, 1) >= world_size {
                desc.shape = shard_leading_dim(&desc.shape, world_size);
                sharded_weight_ids.insert(desc.id);
                sharded_params.insert(
                    desc.weight_key.clone().unwrap_or_else(|| desc.name.clone()),
                    world_size,
                );
            }
        }
    }

    // Shard optimizer state tensors in both ZeRO-2 and FSDP.
    for desc in &mut out.tensors {
        if desc.kind == BufferKind::OptimizerState && desc.shape.numel(1, 1) >= world_size {
            desc.shape = shard_leading_dim(&desc.shape, world_size);
        }
    }

    let mut all_gather_count = 0usize;
    let mut reduce_scatter_count = 0usize;
    let mut gathered_weights: HashMap<TensorId, TensorId> = HashMap::new();
    let mut scattered_grads: HashMap<TensorId, TensorId> = HashMap::new();

    for node in &graph.nodes {
        let mut new_node = node.clone();

        // FSDP: AllGather sharded weight tensors ahead of forward/backward compute nodes.
        if shard_weights
            && !matches!(
                node.op,
                OpKind::AdamWStep { .. } | OpKind::SgdStep { .. } | OpKind::AllGather { .. }
            )
        {
            for input in &mut new_node.inputs {
                if sharded_weight_ids.contains(input) {
                    let full_tid = if let Some(&cached) = gathered_weights.get(input) {
                        cached
                    } else {
                        let orig = graph.tensor(*input);
                        let full = out.add_activation(
                            format!("{}.fsdp_gathered", orig.name),
                            orig.dtype,
                            orig.shape.clone(),
                        );
                        out.add_node_on_stream(
                            OpKind::AllGather {
                                world_size,
                                axis: 0,
                            },
                            vec![*input],
                            vec![full],
                            node.layer,
                            StreamId::COMM,
                            format!("{}_fsdp_allgather", orig.name),
                        );
                        all_gather_count += 1;
                        gathered_weights.insert(*input, full);
                        full
                    };
                    *input = full_tid;
                }
            }
        }

        // ZeRO-2 & FSDP: ReduceScatter parameter gradients ahead of optimizer steps.
        if matches!(node.op, OpKind::AdamWStep { .. } | OpKind::SgdStep { .. }) {
            if let Some(&grad_tid) = node.inputs.get(1)
                && graph.tensor(grad_tid).kind == BufferKind::Gradient
            {
                let sharded_grad = if let Some(&cached) = scattered_grads.get(&grad_tid) {
                    cached
                } else {
                    let gdesc = out.tensor(grad_tid).clone();
                    let shard = out.add_gradient(
                        format!("{}.reduce_scatter", gdesc.name),
                        gdesc.dtype,
                        shard_leading_dim(&gdesc.shape, world_size),
                    );
                    out.add_node_on_stream(
                        OpKind::ReduceScatter {
                            world_size,
                            axis: 0,
                        },
                        vec![grad_tid],
                        vec![shard],
                        node.layer,
                        StreamId::COMM,
                        format!("{}_{suffix}_reducescatter", gdesc.name),
                    );
                    reduce_scatter_count += 1;
                    scattered_grads.insert(grad_tid, shard);
                    shard
                };
                new_node.inputs[1] = sharded_grad;
            }
            // Shard updated parameter output shape for FSDP.
            if shard_weights && let Some(&p_out) = new_node.outputs.first() {
                let cur_shape = out.tensor(p_out).shape.clone();
                out.tensors[p_out.index()].shape = shard_leading_dim(&cur_shape, world_size);
            }
        }

        new_node.id = NodeId(u32::try_from(out.nodes.len()).expect("node count fits u32"));
        out.nodes.push(new_node);
    }

    out.validate()?;
    Ok(DistributedGraphReport {
        graph: out,
        strategy: if shard_weights {
            ShardingStrategy::Fsdp
        } else {
            ShardingStrategy::Zero2
        },
        world_size,
        all_reduce_count: 0,
        all_gather_count,
        reduce_scatter_count,
        sharded_params,
        stage_cuts: Vec::new(),
        weight_shards: Vec::new(),
    })
}

fn is_col_parallel_label(label: &str) -> bool {
    let lower = label.to_ascii_lowercase();
    lower.contains("q_proj")
        || lower.contains("k_proj")
        || lower.contains("v_proj")
        || lower.contains("gate_proj")
        || lower.contains("up_proj")
        || lower.contains("fc1")
}

fn is_row_parallel_label(label: &str) -> bool {
    let lower = label.to_ascii_lowercase();
    lower.contains("o_proj") || lower.contains("down_proj") || lower.contains("fc2")
}

#[expect(
    clippy::too_many_lines,
    reason = "Megatron-style Tensor Parallel pass handles column/row linear sharding, attention head partitioning, and AllReduce insertion"
)]
fn apply_tp(
    graph: &ModelGraph,
    world_size: usize,
    rank: usize,
) -> anyhow::Result<DistributedGraphReport> {
    let mut out = ModelGraph {
        name: format!("{}_tp{world_size}", graph.name),
        tensors: graph.tensors.clone(),
        nodes: Vec::with_capacity(graph.nodes.len() + 32),
        inputs: graph.inputs.clone(),
        outputs: graph.outputs.clone(),
    };

    let mut all_reduce_count = 0usize;
    let mut sharded_params: BTreeMap<String, usize> = BTreeMap::new();
    let mut weight_shards: Vec<WeightShardSpec> = Vec::new();
    let mut tensor_remap: HashMap<TensorId, TensorId> = HashMap::new();

    for node in &graph.nodes {
        let mut new_node = node.clone();
        for inp in &mut new_node.inputs {
            if let Some(&mapped) = tensor_remap.get(inp) {
                *inp = mapped;
            }
        }

        let mut needs_post_allreduce = false;
        match &mut new_node.op {
            OpKind::Linear {
                in_features,
                out_features,
                ..
            } => {
                let w_label = new_node
                    .inputs
                    .get(1)
                    .map(|&wid| {
                        let d = out.tensor(wid);
                        d.weight_key
                            .as_deref()
                            .unwrap_or(d.name.as_str())
                            .to_owned()
                    })
                    .unwrap_or_default();
                let is_col = is_col_parallel_label(&node.label) || is_col_parallel_label(&w_label);
                let is_row = is_row_parallel_label(&node.label) || is_row_parallel_label(&w_label);
                if is_col && *out_features % world_size == 0 {
                    *out_features /= world_size;
                    if let Some(&w_id) = new_node.inputs.get(1) {
                        let wdesc = &mut out.tensors[w_id.index()];
                        wdesc.shape = shard_leading_dim(&wdesc.shape, world_size);
                        let key = wdesc
                            .weight_key
                            .clone()
                            .unwrap_or_else(|| wdesc.name.clone());
                        sharded_params.insert(key.clone(), world_size);
                        weight_shards.push(WeightShardSpec {
                            weight_key: key,
                            kind: WeightShardKind::ColumnParallel,
                            shard_axis: Some(0),
                            num_shards: world_size,
                            rank_shard: rank,
                        });
                    }
                    if let Some(&o_id) = new_node.outputs.first() {
                        let odesc = &mut out.tensors[o_id.index()];
                        if let Some(Dim::Const(last)) = odesc.shape.0.last_mut() {
                            *last /= world_size;
                        }
                    }
                } else if is_row && *in_features % world_size == 0 {
                    *in_features /= world_size;
                    if let Some(&w_id) = new_node.inputs.get(1) {
                        let wdesc = &mut out.tensors[w_id.index()];
                        if let Some(Dim::Const(last)) = wdesc.shape.0.last_mut() {
                            *last /= world_size;
                        }
                        let key = wdesc
                            .weight_key
                            .clone()
                            .unwrap_or_else(|| wdesc.name.clone());
                        sharded_params.insert(key.clone(), world_size);
                        weight_shards.push(WeightShardSpec {
                            weight_key: key,
                            kind: WeightShardKind::RowParallel,
                            shard_axis: Some(1),
                            num_shards: world_size,
                            rank_shard: rank,
                        });
                    }
                    needs_post_allreduce = true;
                }
            }
            OpKind::Sdpa {
                num_q_heads,
                num_kv_heads,
                ..
            }
            | OpKind::SdpaBwd {
                num_q_heads,
                num_kv_heads,
                ..
            } if *num_q_heads % world_size == 0 && *num_kv_heads % world_size == 0 => {
                *num_q_heads /= world_size;
                *num_kv_heads /= world_size;
                for &oid in &new_node.outputs {
                    let odesc = &mut out.tensors[oid.index()];
                    if let Some(Dim::Const(last)) = odesc.shape.0.last_mut()
                        && *last % world_size == 0
                    {
                        *last /= world_size;
                    }
                }
            }
            _ => {}
        }

        if needs_post_allreduce && let Some(&orig_out) = new_node.outputs.first() {
            let odesc = out.tensor(orig_out).clone();
            let partial = out.add_activation(
                format!("{}.tp_partial", odesc.name),
                odesc.dtype,
                odesc.shape,
            );
            new_node.outputs[0] = partial;
            new_node.id = NodeId(u32::try_from(out.nodes.len()).expect("node count fits u32"));
            out.nodes.push(new_node);

            out.add_node_on_stream(
                OpKind::AllReduce { world_size },
                vec![partial],
                vec![orig_out],
                node.layer,
                StreamId::COMM,
                format!("{}_tp_allreduce", node.label),
            );
            all_reduce_count += 1;
            tensor_remap.insert(orig_out, orig_out);
            continue;
        }

        new_node.id = NodeId(u32::try_from(out.nodes.len()).expect("node count fits u32"));
        out.nodes.push(new_node);
    }

    out.validate()?;
    Ok(DistributedGraphReport {
        graph: out,
        strategy: ShardingStrategy::TensorParallel,
        world_size,
        all_reduce_count,
        all_gather_count: 0,
        reduce_scatter_count: 0,
        sharded_params,
        stage_cuts: Vec::new(),
        weight_shards,
    })
}

/// Derives balanced Pipeline Parallel stage cuts and collects **every** activation/input tensor
/// live across each cut (including multi-stream residuals such as Hyper-Connections or MUDD).
fn apply_pp(graph: &ModelGraph, stages: usize) -> anyhow::Result<DistributedGraphReport> {
    graph.validate()?;
    let mut out = graph.clone();
    out.name = format!("{}_pp{stages}", graph.name);

    let mut distinct_layers: Vec<usize> = graph.nodes.iter().filter_map(|n| n.layer).collect();
    distinct_layers.sort_unstable();
    distinct_layers.dedup();

    // Assign each node to a pipeline stage in `0..stages`.
    let mut node_stage: Vec<usize> = Vec::with_capacity(graph.nodes.len());
    if distinct_layers.len() >= stages {
        let mut layer_to_stage: HashMap<usize, usize> = HashMap::new();
        for (idx, &layer) in distinct_layers.iter().enumerate() {
            let st = (idx * stages) / distinct_layers.len();
            layer_to_stage.insert(layer, st.min(stages - 1));
        }
        let mut seen_any_layer = false;
        for node in &graph.nodes {
            if let Some(layer) = node.layer {
                seen_any_layer = true;
                node_stage.push(layer_to_stage[&layer]);
            } else {
                node_stage.push(if seen_any_layer { stages - 1 } else { 0 });
            }
        }
    } else {
        let total = graph.nodes.len().max(1);
        for idx in 0..graph.nodes.len() {
            node_stage.push(((idx * stages) / total).min(stages - 1));
        }
    }

    // Track defining stage for every activation/input tensor.
    let mut def_stage: HashMap<TensorId, usize> = HashMap::new();
    for &inp in &graph.inputs {
        def_stage.insert(inp, 0);
    }
    for (idx, node) in graph.nodes.iter().enumerate() {
        let st = node_stage[idx];
        for &oid in &node.outputs {
            def_stage.insert(oid, st);
        }
    }

    let mut stage_cuts = Vec::with_capacity(stages.saturating_sub(1));
    for cut in 0..(stages.saturating_sub(1)) {
        let last_upstream = node_stage
            .iter()
            .enumerate()
            .rev()
            .find(|&(_, &st)| st <= cut)
            .map_or(NodeId(0), |(i, _)| {
                NodeId(u32::try_from(i).expect("node index fits u32"))
            });

        let mut live_ids: Vec<TensorId> = Vec::new();
        let mut seen: HashSet<TensorId> = HashSet::new();
        for (idx, node) in graph.nodes.iter().enumerate() {
            if node_stage[idx] <= cut {
                continue;
            }
            for &tid in &node.inputs {
                let desc = graph.tensor(tid);
                if !matches!(desc.kind, BufferKind::Activation | BufferKind::Input) {
                    continue;
                }
                if def_stage.get(&tid).copied().unwrap_or(0) <= cut && seen.insert(tid) {
                    live_ids.push(tid);
                }
            }
        }
        live_ids.sort_by_key(|t| t.0);
        let live_tensors = live_ids
            .into_iter()
            .map(|tid| {
                let desc = graph.tensor(tid);
                LiveCutTensor {
                    tensor_id: tid,
                    name: desc.name.clone(),
                    dtype: desc.dtype,
                    shape: desc.shape.clone(),
                }
            })
            .collect();
        stage_cuts.push(StageCutTransport {
            from_stage: cut,
            to_stage: cut + 1,
            cut_after_node: last_upstream,
            live_tensors,
        });
    }

    Ok(DistributedGraphReport {
        graph: out,
        strategy: ShardingStrategy::PipelineParallel { stages },
        world_size: stages,
        all_reduce_count: 0,
        all_gather_count: 0,
        reduce_scatter_count: 0,
        sharded_params: BTreeMap::new(),
        stage_cuts,
        weight_shards: Vec::new(),
    })
}

/// Applies Expert Parallelism across `ep` ranks: shards each routed `MoeExpertFfn` layer's expert
/// dimension `num_experts -> num_experts / ep`, records reusable [`WeightShardSpec::ExpertRange`]
/// slices, and inserts `AllReduce` combine collectives on [`StreamId::COMM`].
fn apply_ep(graph: &ModelGraph, ep: usize, rank: usize) -> anyhow::Result<DistributedGraphReport> {
    let mut out = ModelGraph {
        name: format!("{}_ep{ep}", graph.name),
        tensors: graph.tensors.clone(),
        nodes: Vec::with_capacity(graph.nodes.len() + 32),
        inputs: graph.inputs.clone(),
        outputs: graph.outputs.clone(),
    };

    let mut all_reduce_count = 0usize;
    let mut sharded_params: BTreeMap<String, usize> = BTreeMap::new();
    let mut weight_shards: Vec<WeightShardSpec> = Vec::new();

    for node in &graph.nodes {
        let mut new_node = node.clone();
        let mut needs_combine_allreduce = false;

        if let OpKind::MoeExpertFfn { num_experts, .. } = &mut new_node.op
            && *num_experts >= ep
            && (*num_experts).is_multiple_of(ep)
        {
            let total_experts = *num_experts;
            let local_experts = total_experts / ep;
            let start_expert = rank * local_experts;
            let end_expert = start_expert + local_experts;
            *num_experts = local_experts;

            // inputs = [x, indices, weights, experts_weight]
            if let Some(&w_id) = new_node.inputs.get(3) {
                let wdesc = &mut out.tensors[w_id.index()];
                wdesc.shape = shard_leading_dim(&wdesc.shape, ep);
                let key = wdesc
                    .weight_key
                    .clone()
                    .unwrap_or_else(|| wdesc.name.clone());
                sharded_params.insert(key.clone(), ep);
                weight_shards.push(WeightShardSpec {
                    weight_key: key,
                    kind: WeightShardKind::ExpertRange {
                        start_expert,
                        end_expert,
                        total_experts,
                    },
                    shard_axis: Some(0),
                    num_shards: ep,
                    rank_shard: rank,
                });
            }
            needs_combine_allreduce = true;
        }

        if needs_combine_allreduce && let Some(&orig_out) = new_node.outputs.first() {
            let odesc = out.tensor(orig_out).clone();
            let partial = out.add_activation(
                format!("{}.ep_partial", odesc.name),
                odesc.dtype,
                odesc.shape,
            );
            new_node.outputs[0] = partial;
            new_node.id = NodeId(u32::try_from(out.nodes.len()).expect("node count fits u32"));
            out.nodes.push(new_node);

            out.add_node_on_stream(
                OpKind::AllReduce { world_size: ep },
                vec![partial],
                vec![orig_out],
                node.layer,
                StreamId::COMM,
                format!("{}_ep_combine_allreduce", node.label),
            );
            all_reduce_count += 1;
            continue;
        }

        new_node.id = NodeId(u32::try_from(out.nodes.len()).expect("node count fits u32"));
        out.nodes.push(new_node);
    }

    out.validate()?;
    Ok(DistributedGraphReport {
        graph: out,
        strategy: ShardingStrategy::ExpertParallel { ep },
        world_size: ep,
        all_reduce_count,
        all_gather_count: 0,
        reduce_scatter_count: 0,
        sharded_params,
        stage_cuts: Vec::new(),
        weight_shards,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{
        DType,
        models::{GraphBuildOptions, build_qwen4_graph},
        solver::model_config_preset,
    };

    #[test]
    fn pipeline_parallel_captures_multi_stream_live_cuts_on_qwen4_and_synthetic() {
        // Synthetic 2-stream Hyper-Connection graph across 2 layers: BOTH residual streams must
        // appear in the stage 0 -> 1 cut transport descriptor.
        let mut graph = ModelGraph::new("two_stream_hc");
        let stream_a = graph.add_input(
            "stream_a",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(32)]),
        );
        let stream_b = graph.add_input(
            "stream_b",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(32)]),
        );
        let w0 = graph.add_weight(
            "w0",
            DType::Bf16,
            Shape::new([Dim::Const(32), Dim::Const(32)]),
            None,
        );
        let w1 = graph.add_weight(
            "w1",
            DType::Bf16,
            Shape::new([Dim::Const(32), Dim::Const(32)]),
            None,
        );
        let a1 = graph.add_activation(
            "a1",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(32)]),
        );
        let b1 = graph.add_activation(
            "b1",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(32)]),
        );
        let out_act = graph.add_activation(
            "out",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(32)]),
        );

        graph.add_node(
            OpKind::Linear {
                in_features: 32,
                out_features: 32,
                weight_dtype: DType::Bf16,
                has_bias: false,
            },
            vec![stream_a, w0],
            vec![a1],
            Some(0),
            "l0_a",
        );
        graph.add_node(
            OpKind::Linear {
                in_features: 32,
                out_features: 32,
                weight_dtype: DType::Bf16,
                has_bias: false,
            },
            vec![stream_b, w1],
            vec![b1],
            Some(0),
            "l0_b",
        );
        graph.add_node(
            OpKind::Add,
            vec![a1, b1],
            vec![out_act],
            Some(1),
            "l1_merge",
        );
        graph.outputs.push(out_act);

        let pp = apply_distributed_pass(&graph, &DistributedConfig::pipeline_parallel(2, 0))
            .expect("pp2");
        assert_eq!(pp.stage_cuts.len(), 1);
        assert_eq!(pp.stage_cuts[0].from_stage, 0);
        assert_eq!(pp.stage_cuts[0].to_stage, 1);
        let live_names: Vec<&str> = pp.stage_cuts[0]
            .live_tensors
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(live_names, vec!["a1", "b1"]);

        // Real Qwen4-35B-A3B across 4 pipeline stages: 3 stage cuts, each with live boundary tensors.
        let crate::ModelConfig::Qwen4Moe(qwen4_cfg) =
            model_config_preset("qwen4-35b-a3b").expect("qwen4 preset")
        else {
            panic!("expected qwen4");
        };
        let qwen4_graph =
            build_qwen4_graph(&qwen4_cfg, &GraphBuildOptions::default()).expect("qwen4");
        let q4_pp =
            apply_distributed_pass(&qwen4_graph, &DistributedConfig::pipeline_parallel(4, 0))
                .expect("qwen4 pp4");
        assert_eq!(q4_pp.stage_cuts.len(), 3);
        for cut in &q4_pp.stage_cuts {
            assert!(
                !cut.live_tensors.is_empty(),
                "PP cut {}->{} must carry live activations",
                cut.from_stage,
                cut.to_stage
            );
        }
    }

    #[test]
    fn expert_parallel_shards_qwen4_experts_and_emits_loader_shard_map() {
        let crate::ModelConfig::Qwen4Moe(qwen4_cfg) =
            model_config_preset("qwen4-35b-a3b").expect("qwen4 preset")
        else {
            panic!("expected qwen4");
        };
        let qwen4_graph =
            build_qwen4_graph(&qwen4_cfg, &GraphBuildOptions::default()).expect("qwen4");
        let ep4 = apply_distributed_pass(&qwen4_graph, &DistributedConfig::expert_parallel(4, 2))
            .expect("qwen4 ep4 rank 2");
        assert_eq!(ep4.all_reduce_count, qwen4_cfg.num_hidden_layers);
        assert_eq!(ep4.weight_shards.len(), qwen4_cfg.num_hidden_layers);
        for shard in &ep4.weight_shards {
            assert_eq!(shard.shard_axis, Some(0));
            assert_eq!(shard.num_shards, 4);
            assert_eq!(shard.rank_shard, 2);
            assert_eq!(
                shard.kind,
                WeightShardKind::ExpertRange {
                    start_expert: 128,
                    end_expert: 192,
                    total_experts: 256,
                }
            );
        }
    }

    const GIB: u64 = 1024 * 1024 * 1024;
    const GB: u64 = 1_000_000_000;

    fn dgx_spark_node(host_id: &str, disk_gb: u64) -> ClusterNode {
        HostHardwareSpec {
            host_id: host_id.to_owned(),
            gpu_vram_bytes: 118 * GIB,
            gpu_bandwidth_gb_s: 273.0,
            gpu_tier: DeviceTier::Unified,
            p2p_domain: None,
            total_host_ram_bytes: 128 * GIB,
            os_reserve_bytes: 10 * GIB,
            cpu_offload_max_bytes: 0,
            cpu_bandwidth_gb_s: 273.0,
            pcie_bw_gb_s: 50.0,
            pcie_rtt_ms: 0.02,
            disk_bytes: disk_gb * GB,
            lan_rtt_ms: 0.05,
            lan_bw_gb_s: 25.0,
        }
        .expand_nodes()
        .remove(0)
    }

    fn deepseek_v4_1_spec() -> PlacementModelSpec {
        let mut layers = Vec::with_capacity(40);
        for l in 0..40 {
            let (kv_bytes_per_tok, kv_source_layer) = match l {
                2 | 8 | 14 | 20 => (16_384, None),
                3..=7 => (0, Some(2)),
                9..=13 => (0, Some(8)),
                15..=19 => (0, Some(14)),
                21..=25 => (0, Some(20)),
                _ => (4_096, None),
            };
            let candidate_source_layer = if l >= 21 { Some(20) } else { None };
            let (sparse_table_bytes, sparse_table_lru_ram_bytes) = if l == 1 || l == 14 {
                (52_250_000_000, 2 * GB)
            } else {
                (0, 0)
            };
            layers.push(PlacementLayerSpec {
                dense_weight_bytes: 550_000_000,
                dense_active_bytes_per_tok: 550_000_000,
                moe_weight_bytes: 6 * GB,
                moe_active_bytes_per_tok: 250_000_000,
                kv_bytes_per_tok,
                kv_source_layer,
                candidate_source_layer,
                sparse_table_bytes,
                sparse_table_lru_ram_bytes,
            });
        }
        PlacementModelSpec {
            num_layers: 40,
            embed_bytes: 1_500_000_000,
            lm_head_bytes: 1_500_000_000,
            drafter_bytes: 2 * GB,
            activation_bytes_per_tok: 4 * 5120 * 2,
            target_context_tokens: 65_536,
            drafter_target_layers: vec![28, 32, 36, 37, 38, 39],
            layers,
            quant_tiers: vec![
                QuantTierOption {
                    name: "native".to_owned(),
                    offload_sparse_tables_to_disk: false,
                    moe_weight_scale: 1.0,
                    moe_active_scale: 1.0,
                    quality_penalty: 0.0,
                },
                QuantTierOption {
                    name: "nvme-offload".to_owned(),
                    offload_sparse_tables_to_disk: true,
                    moe_weight_scale: 1.0,
                    moe_active_scale: 1.0,
                    quality_penalty: 0.0,
                },
                QuantTierOption {
                    name: "absvq-3.06bpw".to_owned(),
                    offload_sparse_tables_to_disk: true,
                    moe_weight_scale: 3.0625 / 4.50,
                    moe_active_scale: 3.0625 / 4.50,
                    quality_penalty: 0.05,
                },
                QuantTierOption {
                    name: "absvq-2.90bpw".to_owned(),
                    offload_sparse_tables_to_disk: true,
                    moe_weight_scale: 2.896 / 4.50,
                    moe_active_scale: 2.896 / 4.50,
                    quality_penalty: 0.10,
                },
                QuantTierOption {
                    name: "absvq-2.56bpw".to_owned(),
                    offload_sparse_tables_to_disk: true,
                    moe_weight_scale: 2.5625 / 4.50,
                    moe_active_scale: 2.5625 / 4.50,
                    quality_penalty: 0.20,
                },
            ],
        }
    }

    #[test]
    fn cluster_placement_deepseek_v4_1_on_2x_dgx_spark_auto_splits_zero_kv_crossing() {
        let spark_a = dgx_spark_node("spark-a", 2829);
        let spark_b = dgx_spark_node("spark-b", 234);

        // Verify both input orders ([A, B] and reversed [B, A]) place [0..20) with the
        // 104.5 GB Engram sparse tables on Spark A (2829 GB disk) and [20..40) on Spark B.
        for nodes in [
            vec![spark_a.clone(), spark_b.clone()],
            vec![spark_b, spark_a],
        ] {
            let plan = plan_cluster_placement(&PlacementRequest {
                nodes,
                model: deepseek_v4_1_spec(),
                objective: PlacementObjective::MinLatency,
                safety_headroom_frac: DEFAULT_SAFETY_HEADROOM_FRAC,
                prefer_dp_for_concurrency: false,
            })
            .expect("2x DGX Spark placement must succeed");

            assert_eq!(plan.strategy, PlacementStrategy::PipelineParallel);
            assert!(plan.offload_sparse_tables_to_disk);
            assert_eq!(plan.selected_quant_tier, "absvq-3.06bpw");
            assert!(plan.zero_kv_crossings);
            assert_eq!(plan.stages.len(), 2);

            assert_eq!(plan.stages[0].host_id, "spark-a");
            assert_eq!(plan.stages[0].layer_start, 0);
            assert_eq!(plan.stages[0].layer_end, 20);
            assert_eq!(plan.stages[0].est_disk_bytes, 104_500_000_000);

            assert_eq!(plan.stages[1].host_id, "spark-b");
            assert_eq!(plan.stages[1].layer_start, 20);
            assert_eq!(plan.stages[1].layer_end, 40);
            assert_eq!(plan.stages[1].est_disk_bytes, 0);
            assert!(plan.est_decode_ms > 0.0 && plan.est_tok_per_sec > 0.0);
        }
    }

    #[test]
    fn cluster_placement_deepseek_v4_1_on_4x_dgx_spark_keeps_native_weights() {
        let nodes = vec![
            dgx_spark_node("spark-a", 2829),
            dgx_spark_node("spark-b", 234),
            dgx_spark_node("spark-c", 234),
            dgx_spark_node("spark-d", 234),
        ];

        let plan = plan_cluster_placement(&PlacementRequest {
            nodes,
            model: deepseek_v4_1_spec(),
            objective: PlacementObjective::MinLatency,
            safety_headroom_frac: DEFAULT_SAFETY_HEADROOM_FRAC,
            prefer_dp_for_concurrency: false,
        })
        .expect("4x DGX Spark placement must succeed");

        assert_eq!(plan.strategy, PlacementStrategy::PipelineParallel);
        assert_eq!(plan.selected_quant_tier, "nvme-offload");
        assert!(plan.offload_sparse_tables_to_disk);
        assert!(plan.zero_kv_crossings);
        assert_eq!(plan.stages.first().unwrap().layer_start, 0);
        assert_eq!(plan.stages.last().unwrap().layer_end, 40);
    }

    #[test]
    fn cluster_placement_glm53_flash_204gb_on_2x_dgx_spark_1m_context_stays_native() {
        // 204 GB total model weights (48 layers * 4.2 GB + 1.2 GB embed + 1.2 GB lm_head)
        // with compact KV cache at 1M context tokens across 2x DGX Spark.
        let layers = (0..48)
            .map(|_| PlacementLayerSpec {
                dense_weight_bytes: 700_000_000,
                dense_active_bytes_per_tok: 700_000_000,
                moe_weight_bytes: 3_500_000_000,
                moe_active_bytes_per_tok: 180_000_000,
                kv_bytes_per_tok: 128, // 128 B/tok/layer * 48 * 1M ~= 6.44 GB total KV at 1M ctx
                kv_source_layer: None,
                candidate_source_layer: None,
                sparse_table_bytes: 0,
                sparse_table_lru_ram_bytes: 0,
            })
            .collect();

        let model = PlacementModelSpec {
            num_layers: 48,
            embed_bytes: 1_200_000_000,
            lm_head_bytes: 1_200_000_000,
            drafter_bytes: 0,
            activation_bytes_per_tok: 16_384,
            target_context_tokens: 1_048_576,
            drafter_target_layers: Vec::new(),
            layers,
            quant_tiers: vec![
                QuantTierOption::native(),
                QuantTierOption {
                    name: "absvq-3.06bpw".to_owned(),
                    offload_sparse_tables_to_disk: false,
                    moe_weight_scale: 3.0625 / 4.50,
                    moe_active_scale: 3.0625 / 4.50,
                    quality_penalty: 0.05,
                },
            ],
        };

        let plan = plan_cluster_placement(&PlacementRequest {
            nodes: vec![
                dgx_spark_node("spark-a", 2829),
                dgx_spark_node("spark-b", 234),
            ],
            model,
            objective: PlacementObjective::Balanced,
            safety_headroom_frac: DEFAULT_SAFETY_HEADROOM_FRAC,
            prefer_dp_for_concurrency: false,
        })
        .expect("2x DGX Spark 1M context placement must succeed");

        assert_eq!(plan.strategy, PlacementStrategy::PipelineParallel);
        assert_eq!(plan.selected_quant_tier, "native");
        assert!(!plan.offload_sparse_tables_to_disk);
        assert!(plan.zero_kv_crossings);
        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[0].layer_start, 0);
        // Balanced split around 24/24 (shifting 1 layer to stage 0 balances stage 1's lm_head).
        assert!((23..=25).contains(&plan.stages[0].layer_end));
        assert_eq!(plan.stages[1].layer_start, plan.stages[0].layer_end);
        assert_eq!(plan.stages[1].layer_end, 48);
        assert!(
            (plan.stages[0].est_decode_ms - plan.stages[1].est_decode_ms).abs() < 3.0,
            "2-stage balanced PP should equalize decode latency: {:.2} vs {:.2} ms",
            plan.stages[0].est_decode_ms,
            plan.stages[1].est_decode_ms
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Tests both 14 GB single-node fast-path and 70 GB heterogeneous PP packing on Talos + Axiom."
    )]
    fn cluster_placement_uneven_talos_5090_and_axiom_m5_max() {
        let talos = HostHardwareSpec {
            host_id: "talos".to_owned(),
            gpu_vram_bytes: 32 * GIB,
            gpu_bandwidth_gb_s: 1792.0,
            gpu_tier: DeviceTier::Gpu,
            p2p_domain: None,
            total_host_ram_bytes: 128 * GIB,
            os_reserve_bytes: 16 * GIB,
            cpu_offload_max_bytes: 0,
            cpu_bandwidth_gb_s: 80.0,
            pcie_bw_gb_s: 50.0,
            pcie_rtt_ms: 0.02,
            disk_bytes: 2000 * GB,
            lan_rtt_ms: 0.2,
            lan_bw_gb_s: 1.25,
        }
        .expand_nodes();

        let axiom = HostHardwareSpec {
            host_id: "axiom".to_owned(),
            gpu_vram_bytes: 100 * GIB,
            gpu_bandwidth_gb_s: 546.0,
            gpu_tier: DeviceTier::Unified,
            p2p_domain: None,
            total_host_ram_bytes: 128 * GIB,
            os_reserve_bytes: 28 * GIB,
            cpu_offload_max_bytes: 0,
            cpu_bandwidth_gb_s: 546.0,
            pcie_bw_gb_s: 50.0,
            pcie_rtt_ms: 0.02,
            disk_bytes: 2000 * GB,
            lan_rtt_ms: 0.2,
            lan_bw_gb_s: 1.25,
        }
        .expand_nodes();

        let mut cluster = talos;
        cluster.extend(axiom);
        assert_eq!(cluster.len(), 2);

        // 1) 14 GB model: Talos RTX 5090 alone is much faster than splitting across LAN/Axiom.
        let model_14g = PlacementModelSpec {
            num_layers: 28,
            embed_bytes: 500_000_000,
            lm_head_bytes: 500_000_000,
            drafter_bytes: 0,
            activation_bytes_per_tok: 16_384,
            target_context_tokens: 8_192,
            drafter_target_layers: Vec::new(),
            layers: vec![
                PlacementLayerSpec {
                    dense_weight_bytes: 460_000_000,
                    dense_active_bytes_per_tok: 460_000_000,
                    moe_weight_bytes: 0,
                    moe_active_bytes_per_tok: 0,
                    kv_bytes_per_tok: 4_096,
                    ..PlacementLayerSpec::default()
                };
                28
            ],
            quant_tiers: vec![QuantTierOption::native()],
        };
        let plan_14g = plan_cluster_placement(&PlacementRequest {
            nodes: cluster.clone(),
            model: model_14g,
            objective: PlacementObjective::MinLatency,
            safety_headroom_frac: DEFAULT_SAFETY_HEADROOM_FRAC,
            prefer_dp_for_concurrency: false,
        })
        .expect("14 GB placement");

        assert_eq!(plan_14g.strategy, PlacementStrategy::SingleNode);
        assert_eq!(plan_14g.stages.len(), 1);
        assert_eq!(plan_14g.stages[0].node_id, "talos:gpu0");

        // 2) 70 GB model (MinLatency): packs maximum layers onto Talos (<= 28.8 GiB) and
        //    assigns only the remainder to Axiom M5 Max.
        let per_layer_bytes = 1_700_000_000u64;
        let model_70g = PlacementModelSpec {
            num_layers: 40,
            embed_bytes: 1_000_000_000,
            lm_head_bytes: 1_000_000_000,
            drafter_bytes: 0,
            activation_bytes_per_tok: 16_384,
            target_context_tokens: 8_192,
            drafter_target_layers: Vec::new(),
            layers: vec![
                PlacementLayerSpec {
                    dense_weight_bytes: per_layer_bytes,
                    dense_active_bytes_per_tok: per_layer_bytes,
                    moe_weight_bytes: 0,
                    moe_active_bytes_per_tok: 0,
                    kv_bytes_per_tok: 2_048,
                    ..PlacementLayerSpec::default()
                };
                40
            ],
            quant_tiers: vec![QuantTierOption::native()],
        };
        let talos_budget = cluster[0].vram_budget(DEFAULT_SAFETY_HEADROOM_FRAC);
        let plan_70g = plan_cluster_placement(&PlacementRequest {
            nodes: cluster,
            model: model_70g,
            objective: PlacementObjective::MinLatency,
            safety_headroom_frac: DEFAULT_SAFETY_HEADROOM_FRAC,
            prefer_dp_for_concurrency: false,
        })
        .expect("70 GB placement");

        assert_eq!(plan_70g.strategy, PlacementStrategy::PipelineParallel);
        assert_eq!(plan_70g.stages.len(), 2);

        let talos_stage = plan_70g
            .stages
            .iter()
            .find(|s| s.node_id == "talos:gpu0")
            .expect("talos stage");
        let axiom_stage = plan_70g
            .stages
            .iter()
            .find(|s| s.node_id == "axiom:gpu0")
            .expect("axiom stage");

        assert!(
            talos_stage.est_vram_bytes <= talos_budget,
            "talos VRAM {} exceeded 90% budget {}",
            talos_stage.est_vram_bytes,
            talos_budget
        );
        // Verify Talos is packed to maximum feasible layers (1 more layer would exceed budget).
        assert!(
            talos_stage.est_vram_bytes + per_layer_bytes > talos_budget,
            "talos should be packed to maximum feasible layers"
        );
        assert_eq!(
            (talos_stage.layer_end - talos_stage.layer_start)
                + (axiom_stage.layer_end - axiom_stage.layer_start),
            40
        );
    }

    #[test]
    fn cluster_placement_opt_in_tier2_cpu_host_ram_accounting_and_spillover() {
        let base_host = HostHardwareSpec {
            host_id: "talos".to_owned(),
            gpu_vram_bytes: 32 * GIB,
            gpu_bandwidth_gb_s: 1792.0,
            gpu_tier: DeviceTier::Gpu,
            p2p_domain: None,
            total_host_ram_bytes: 128 * GIB,
            os_reserve_bytes: 16 * GIB,
            cpu_offload_max_bytes: 0,
            cpu_bandwidth_gb_s: 80.0,
            pcie_bw_gb_s: 50.0,
            pcie_rtt_ms: 0.02,
            disk_bytes: 2000 * GB,
            lan_rtt_ms: 0.2,
            lan_bw_gb_s: 1.25,
        };

        // Default (cpu_offload_max_bytes = 0): 1 GPU node with 112 GiB attached host RAM, zero CPU nodes.
        let default_nodes = base_host.expand_nodes();
        assert_eq!(default_nodes.len(), 1);
        assert_eq!(default_nodes[0].id, "talos:gpu0");
        assert_eq!(default_nodes[0].tier, DeviceTier::Gpu);
        assert_eq!(default_nodes[0].attached_host_ram_bytes, 112 * GIB);

        // Opt-in (cpu_offload_max_bytes = 64 GiB): GPU gets 48 GiB attached host RAM + CpuHost gets 64 GiB.
        let opt_in_host = HostHardwareSpec {
            cpu_offload_max_bytes: 64 * GIB,
            ..base_host
        };
        let opt_in_nodes = opt_in_host.expand_nodes();
        assert_eq!(opt_in_nodes.len(), 2);
        assert_eq!(opt_in_nodes[0].id, "talos:gpu0");
        assert_eq!(opt_in_nodes[0].tier, DeviceTier::Gpu);
        assert_eq!(opt_in_nodes[0].attached_host_ram_bytes, 48 * GIB);
        assert_eq!(opt_in_nodes[1].id, "talos:cpu");
        assert_eq!(opt_in_nodes[1].tier, DeviceTier::CpuHost);
        assert_eq!(opt_in_nodes[1].usable_vram_bytes, 64 * GIB);
        assert_eq!(opt_in_nodes[1].attached_host_ram_bytes, 0);

        // 60 GB model: max layers packed onto RTX 5090 first, only overflow spilled to talos:cpu.
        let per_layer_bytes = 1_450_000_000u64;
        let model_60g = PlacementModelSpec {
            num_layers: 40,
            embed_bytes: 1_000_000_000,
            lm_head_bytes: 1_000_000_000,
            drafter_bytes: 0,
            activation_bytes_per_tok: 16_384,
            target_context_tokens: 4_096,
            drafter_target_layers: Vec::new(),
            layers: vec![
                PlacementLayerSpec {
                    dense_weight_bytes: per_layer_bytes,
                    dense_active_bytes_per_tok: per_layer_bytes,
                    moe_weight_bytes: 0,
                    moe_active_bytes_per_tok: 0,
                    kv_bytes_per_tok: 2_048,
                    ..PlacementLayerSpec::default()
                };
                40
            ],
            quant_tiers: vec![QuantTierOption::native()],
        };

        let gpu_budget = opt_in_nodes[0].vram_budget(DEFAULT_SAFETY_HEADROOM_FRAC);
        let plan = plan_cluster_placement(&PlacementRequest {
            nodes: opt_in_nodes,
            model: model_60g,
            objective: PlacementObjective::MinLatency,
            safety_headroom_frac: DEFAULT_SAFETY_HEADROOM_FRAC,
            prefer_dp_for_concurrency: false,
        })
        .expect("GPU + opt-in CPU spillover placement");

        assert_eq!(plan.strategy, PlacementStrategy::PipelineParallel);
        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[0].node_id, "talos:gpu0");
        assert_eq!(plan.stages[0].tier, DeviceTier::Gpu);
        assert_eq!(plan.stages[0].layer_start, 0);

        assert!(plan.stages[0].est_vram_bytes <= gpu_budget);
        assert!(
            plan.stages[0].est_vram_bytes + per_layer_bytes > gpu_budget,
            "RTX 5090 must be filled to max layers before spilling to CPU"
        );

        assert_eq!(plan.stages[1].node_id, "talos:cpu");
        assert_eq!(plan.stages[1].tier, DeviceTier::CpuHost);
        assert_eq!(plan.stages[1].layer_start, plan.stages[0].layer_end);
        assert_eq!(plan.stages[1].layer_end, 40);
    }

    #[test]
    fn cluster_placement_same_node_p2p_chooses_tp_vs_cross_numa_sys_chooses_pp() {
        let make_dual_5090 = |p2p_domain: Option<u32>| {
            vec![
                ClusterNode {
                    id: "node0:gpu0".to_owned(),
                    host_id: "node0".to_owned(),
                    tier: DeviceTier::Gpu,
                    usable_vram_bytes: 32 * GIB,
                    attached_host_ram_bytes: 64 * GIB,
                    bandwidth_gb_s: 1792.0,
                    disk_bytes: 2000 * GB,
                    p2p_domain,
                    lan_rtt_ms: 0.2,
                    lan_bw_gb_s: 1.25,
                },
                ClusterNode {
                    id: "node0:gpu1".to_owned(),
                    host_id: "node0".to_owned(),
                    tier: DeviceTier::Gpu,
                    usable_vram_bytes: 32 * GIB,
                    attached_host_ram_bytes: 64 * GIB,
                    bandwidth_gb_s: 1792.0,
                    disk_bytes: 2000 * GB,
                    p2p_domain,
                    lan_rtt_ms: 0.2,
                    lan_bw_gb_s: 1.25,
                },
            ]
        };

        // 48 GB model (doesn't fit on 1x 32 GB GPU, fits cleanly on 2x 32 GB GPUs).
        let model_48g = PlacementModelSpec {
            num_layers: 40,
            embed_bytes: 1_000_000_000,
            lm_head_bytes: 1_000_000_000,
            drafter_bytes: 0,
            activation_bytes_per_tok: 16_384,
            target_context_tokens: 8_192,
            drafter_target_layers: Vec::new(),
            layers: vec![
                PlacementLayerSpec {
                    dense_weight_bytes: 1_150_000_000,
                    dense_active_bytes_per_tok: 1_150_000_000,
                    moe_weight_bytes: 0,
                    moe_active_bytes_per_tok: 0,
                    kv_bytes_per_tok: 2_048,
                    ..PlacementLayerSpec::default()
                };
                40
            ],
            quant_tiers: vec![QuantTierOption::native()],
        };

        let p2p_plan = plan_cluster_placement(&PlacementRequest {
            nodes: make_dual_5090(Some(0)),
            model: model_48g.clone(),
            objective: PlacementObjective::MinLatency,
            safety_headroom_frac: DEFAULT_SAFETY_HEADROOM_FRAC,
            prefer_dp_for_concurrency: false,
        })
        .expect("same-node P2P placement");
        assert_eq!(p2p_plan.strategy, PlacementStrategy::TensorParallel);
        assert_eq!(p2p_plan.stages.len(), 2);
        assert!(p2p_plan.zero_kv_crossings);
        assert_eq!(p2p_plan.stages[0].layer_start, 0);
        assert_eq!(p2p_plan.stages[0].layer_end, 40);
        assert_eq!(p2p_plan.stages[1].layer_start, 0);
        assert_eq!(p2p_plan.stages[1].layer_end, 40);

        let sys_plan = plan_cluster_placement(&PlacementRequest {
            nodes: make_dual_5090(None),
            model: model_48g,
            objective: PlacementObjective::MinLatency,
            safety_headroom_frac: DEFAULT_SAFETY_HEADROOM_FRAC,
            prefer_dp_for_concurrency: false,
        })
        .expect("cross-NUMA SYS placement");
        assert_eq!(sys_plan.strategy, PlacementStrategy::PipelineParallel);
        assert_eq!(sys_plan.stages.len(), 2);
        assert!(sys_plan.zero_kv_crossings);
        assert_eq!(sys_plan.stages[0].layer_start, 0);
        assert_eq!(sys_plan.stages[1].layer_end, 40);
        assert_eq!(sys_plan.stages[0].layer_end, sys_plan.stages[1].layer_start);
        assert!(
            p2p_plan.est_decode_ms < sys_plan.est_decode_ms,
            "TP ({:.2} ms) should beat cross-NUMA PP ({:.2} ms) for B=1 MinLatency",
            p2p_plan.est_decode_ms,
            sys_plan.est_decode_ms
        );
    }

    #[test]
    fn cluster_placement_prefer_dp_for_concurrency_replicates_across_tier1() {
        let model_10g = PlacementModelSpec {
            num_layers: 20,
            embed_bytes: 500_000_000,
            lm_head_bytes: 500_000_000,
            drafter_bytes: 0,
            activation_bytes_per_tok: 8_192,
            target_context_tokens: 4_096,
            drafter_target_layers: Vec::new(),
            layers: vec![
                PlacementLayerSpec {
                    dense_weight_bytes: 450_000_000,
                    dense_active_bytes_per_tok: 450_000_000,
                    kv_bytes_per_tok: 2_048,
                    ..PlacementLayerSpec::default()
                };
                20
            ],
            quant_tiers: vec![QuantTierOption::native()],
        };

        let plan = plan_cluster_placement(&PlacementRequest {
            nodes: vec![
                dgx_spark_node("spark-a", 2829),
                dgx_spark_node("spark-b", 234),
            ],
            model: model_10g,
            objective: PlacementObjective::MinLatency,
            safety_headroom_frac: DEFAULT_SAFETY_HEADROOM_FRAC,
            prefer_dp_for_concurrency: true,
        })
        .expect("DP placement");

        assert_eq!(plan.strategy, PlacementStrategy::DataParallel);
        assert_eq!(plan.stages.len(), 2);
        assert!(plan.zero_kv_crossings);
        assert!(plan.est_tok_per_sec > 1000.0 / plan.est_decode_ms * 1.5);
    }
}
