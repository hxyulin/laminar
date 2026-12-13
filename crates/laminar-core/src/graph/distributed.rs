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
        });
    }

    match cfg.strategy {
        ShardingStrategy::DataParallel => apply_ddp(graph, cfg.world_size),
        ShardingStrategy::Zero2 => apply_zero_or_fsdp(graph, cfg.world_size, false),
        ShardingStrategy::Fsdp => apply_zero_or_fsdp(graph, cfg.world_size, true),
        ShardingStrategy::TensorParallel => apply_tp(graph, cfg.world_size),
        ShardingStrategy::HybridDpTp { dp, tp } => {
            ensure!(
                dp >= 1 && tp >= 1 && dp * tp == cfg.world_size,
                "HybridDpTp requires dp ({dp}) * tp ({tp}) == world_size ({})",
                cfg.world_size
            );
            let tp_rep = if tp > 1 {
                apply_tp(graph, tp)?
            } else {
                DistributedGraphReport {
                    graph: graph.clone(),
                    strategy: cfg.strategy,
                    world_size: 1,
                    all_reduce_count: 0,
                    all_gather_count: 0,
                    reduce_scatter_count: 0,
                    sharded_params: BTreeMap::new(),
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
fn apply_tp(graph: &ModelGraph, world_size: usize) -> anyhow::Result<DistributedGraphReport> {
    let mut out = ModelGraph {
        name: format!("{}_tp{world_size}", graph.name),
        tensors: graph.tensors.clone(),
        nodes: Vec::with_capacity(graph.nodes.len() + 32),
        inputs: graph.inputs.clone(),
        outputs: graph.outputs.clone(),
    };

    let mut all_reduce_count = 0usize;
    let mut sharded_params: BTreeMap<String, usize> = BTreeMap::new();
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
                        sharded_params.insert(
                            wdesc
                                .weight_key
                                .clone()
                                .unwrap_or_else(|| wdesc.name.clone()),
                            world_size,
                        );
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
                        sharded_params.insert(
                            wdesc
                                .weight_key
                                .clone()
                                .unwrap_or_else(|| wdesc.name.clone()),
                            world_size,
                        );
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
    })
}
