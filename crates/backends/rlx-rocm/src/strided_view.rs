// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strided-input `Op::Narrow` and MoE `Op::Expand` elision analysis.
//!
//! Shared identically by [`crate::arena`] (to extend the underlying parent buffer's
//! liveness to every consumer of an elided `Narrow`) and [`crate::backend::compile`]
//! (to omit the copy kernels and emit `_strided` consumer dispatches).

use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, NodeId, Op};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy)]
pub struct StridedNormRead {
    pub parent_id: NodeId,
    pub elem_delta: u32,
    pub group_rows: u32,
    pub group_stride: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct StridedUnaryRead {
    pub parent_id: NodeId,
    pub elem_delta: u32,
    pub row_elems: u32,
    pub row_stride: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct StridedSoftmaxRead {
    pub parent_id: NodeId,
    pub elem_delta: u32,
    pub in_row_stride: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct StridedGdnVRead {
    pub parent_id: NodeId,
    pub byte_delta: u64,
    pub v_row_stride: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct StridedCombineRead {
    pub parent_id: NodeId,
    pub elem_delta: u32,
    pub stride: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct StridedGroupedXRead {
    pub src_id: NodeId,
    pub x_row_div: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct StridedGroupedIdxRead {
    pub parent_id: NodeId,
    pub byte_delta: u64,
    pub idx_width: u32,
    pub idx_row_stride: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct StridedAttnKvRead {
    pub src_id: NodeId,
    pub kv_group_size: u32,
    pub in_heads: u32,
    pub prefix: Option<(NodeId, u32)>,
}

#[derive(Default)]
pub struct StridedPlan {
    pub elided_narrows: HashSet<NodeId>,
    pub elided_expands: HashSet<NodeId>,
    pub elided_concats: HashSet<NodeId>,
    pub narrow_parent_ext: Vec<(NodeId, NodeId)>,
    pub repeat_kv_ext: Vec<(NodeId, NodeId)>,
    pub norm_reads: HashMap<NodeId, StridedNormRead>,
    pub unary_reads: HashMap<NodeId, StridedUnaryRead>,
    pub softmax_reads: HashMap<NodeId, StridedSoftmaxRead>,
    pub gdn_v_reads: HashMap<NodeId, StridedGdnVRead>,
    pub moe_combine_probs: HashMap<NodeId, StridedCombineRead>,
    pub moe_combine_sgate: HashMap<NodeId, StridedCombineRead>,
    pub grouped_gguf_x: HashMap<NodeId, StridedGroupedXRead>,
    pub grouped_gguf_idx: HashMap<NodeId, StridedGroupedIdxRead>,
    pub attn_k_reads: HashMap<NodeId, StridedAttnKvRead>,
    pub attn_v_reads: HashMap<NodeId, StridedAttnKvRead>,
    pub attn_mask_reads: HashMap<NodeId, NodeId>,
}

struct RepeatKvMatch {
    out_id: NodeId,
    src_id: NodeId,
    in_heads: usize,
    factor: usize,
    elide_narrows: Vec<NodeId>,
    elide_views: Vec<NodeId>,
    elide_expands: Vec<NodeId>,
    elide_concats: Vec<NodeId>,
    guard_ids: Vec<NodeId>,
}

fn match_repeat_kv(
    graph: &Graph,
    consumers: &HashMap<NodeId, Vec<(NodeId, usize)>>,
    outputs: &HashSet<NodeId>,
    out_id: NodeId,
    expected_slot: usize,
    num_heads: usize,
    head_dim: usize,
) -> Option<RepeatKvMatch> {
    if outputs.contains(&out_id) || num_heads == 0 {
        return None;
    }
    let onode = graph.node(out_id);
    if onode.shape.dtype() != DType::F32 {
        return None;
    }
    let odims = static_dims(graph, out_id)?;
    if odims.len() != 3 || odims[2] != num_heads * head_dim {
        return None;
    }
    let o_uses = consumers.get(&out_id)?;
    if !o_uses.iter().all(|&(cid, sl)| {
        sl == expected_slot && matches!(graph.node(cid).op, Op::Attention { .. })
    }) {
        return None;
    }

    // Pattern A: `Narrow(head_dim)` × in_heads -> `Concat(axis=2, len=num_heads)`.
    if let Op::Concat { axis } = &onode.op
        && *axis == 2
        && onode.inputs.len() == num_heads
    {
        let first = onode.inputs[0];
        let mut factor = 0usize;
        while factor < num_heads && onode.inputs[factor] == first {
            factor += 1;
        }
        if factor > 1 && num_heads.is_multiple_of(factor) {
            let in_heads = num_heads / factor;
            if let Op::Narrow { axis: n_ax, start: 0, len } = &graph.node(first).op
                && *n_ax == *axis
                && *len == head_dim
            {
                let src_id = graph.node(first).inputs[0];
                if let Some(sdims) = static_dims(graph, src_id)
                    && sdims == [odims[0], odims[1], in_heads * head_dim]
                {
                    let mut slices = Vec::with_capacity(in_heads);
                    let mut ok = true;
                    for h in 0..in_heads {
                        let s_id = onode.inputs[h * factor];
                        if outputs.contains(&s_id) {
                            ok = false;
                            break;
                        }
                        let Op::Narrow { axis: sa, start, len: slen } = &graph.node(s_id).op else {
                            ok = false;
                            break;
                        };
                        if *sa != *axis || *start != h * head_dim || *slen != head_dim
                            || graph.node(s_id).inputs[0] != src_id
                        {
                            ok = false;
                            break;
                        }
                        for rep in 1..factor {
                            if onode.inputs[h * factor + rep] != s_id {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                        slices.push(s_id);
                    }
                    if ok {
                        return Some(RepeatKvMatch {
                            out_id,
                            src_id,
                            in_heads,
                            factor,
                            elide_narrows: slices.clone(),
                            elide_views: Vec::new(),
                            elide_expands: Vec::new(),
                            elide_concats: vec![out_id],
                            guard_ids: slices,
                        });
                    }
                }
            }
        }
    }

    // Pattern B (`dflash2`): `Reshape([b, s, nkv, 1, dh]) -> Expand([b, s, nkv, group, dh]) -> Reshape([b, s, nh*dh])`.
    if let Op::Reshape { .. } = &onode.op {
        let exp_id = onode.inputs[0];
        if !outputs.contains(&exp_id)
            && consumers.get(&exp_id).is_some_and(|u| u.len() == 1 && u[0].0 == out_id)
            && let Op::Expand { target_shape } = &graph.node(exp_id).op
            && target_shape.len() == 5
        {
            let r_id = graph.node(exp_id).inputs[0];
            if !outputs.contains(&r_id)
                && consumers.get(&r_id).is_some_and(|u| u.len() == 1 && u[0].0 == exp_id)
                && let Op::Reshape { .. } = &graph.node(r_id).op
            {
                let src_id = graph.node(r_id).inputs[0];
                let rdims = static_dims(graph, r_id)?;
                let edims = static_dims(graph, exp_id)?;
                let sdims = static_dims(graph, src_id)?;
                let factor = edims[3];
                let in_heads = edims[2];
                if factor > 1
                    && in_heads * factor == num_heads
                    && rdims == [odims[0], odims[1], in_heads, 1, head_dim]
                    && edims == [odims[0], odims[1], in_heads, factor, head_dim]
                    && sdims == [odims[0], odims[1], in_heads * head_dim]
                {
                    return Some(RepeatKvMatch {
                        out_id,
                        src_id,
                        in_heads,
                        factor,
                        elide_narrows: Vec::new(),
                        elide_views: vec![r_id],
                        elide_expands: vec![exp_id],
                        elide_concats: Vec::new(),
                        guard_ids: Vec::new(),
                    });
                }
            }
        }
    }

    None
}

fn static_dims(graph: &Graph, id: NodeId) -> Option<Vec<usize>> {
    graph
        .node(id)
        .shape
        .dims()
        .iter()
        .map(|d| d.is_static().then(|| d.unwrap_static()))
        .collect()
}

fn direct_consumers_through_reshapes(
    graph: &Graph,
    consumers: &HashMap<NodeId, Vec<(NodeId, usize)>>,
    outputs: &HashSet<NodeId>,
    root_id: NodeId,
) -> Option<Vec<(NodeId, usize)>> {
    let mut out = Vec::new();
    let mut stack = vec![root_id];
    while let Some(cur) = stack.pop() {
        let Some(uses) = consumers.get(&cur) else {
            continue;
        };
        for &(cid, slot) in uses {
            if matches!(graph.node(cid).op, Op::Reshape { .. }) && slot == 0 {
                if outputs.contains(&cid) {
                    return None;
                }
                stack.push(cid);
            } else {
                out.push((cid, slot));
            }
        }
    }
    Some(out)
}

fn routed_grouped_eligible(graph: &Graph, node_id: NodeId) -> Option<(usize, usize, usize)> {
    let node = graph.node(node_id);
    let Op::DequantGroupedMatMul { scheme } = &node.op else {
        return None;
    };
    if !scheme.is_gguf()
        || rlx_ir::env::flag("RLX_ROCM_GGUF_HOST")
        || rlx_ir::env::flag("RLX_ROCM_ALLOW_INEXACT")
        || crate::gguf_gpu::gguf_routed_env_disabled()
    {
        return None;
    }
    let in_dims = static_dims(graph, node.inputs[0])?;
    let out_dims = static_dims(graph, node_id)?;
    if in_dims.len() != 2 || out_dims.is_empty() {
        return None;
    }
    let m = in_dims[0];
    let k = in_dims[1];
    let n = *out_dims.last()?;
    let scheme_id = crate::gguf_host::gguf_scheme_id(*scheme);
    if !crate::gguf_gpu::gguf_routed_gemv_supported(scheme_id, m, k)
        || crate::gguf_gpu::nvfp4_fused_supported(scheme_id, m, k, n)
    {
        return None;
    }
    let out_rows: usize = out_dims[..out_dims.len() - 1].iter().product();
    let n_used = (out_rows / m.max(1)).max(1);
    if n_used != 1 {
        return None;
    }
    let w_total = graph.node(node.inputs[1]).shape.num_elements()?;
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab_bytes = (k * n) / block_elems * block_bytes;
    let ne = (w_total / slab_bytes.max(1)) as u32;
    if crate::kreg_hook::enabled()
        && crate::kreg_hook::serves_quant_step_dt(
            m as u32,
            n as u32,
            k as u32,
            scheme_id,
            ne,
            n_used as u32,
            crate::kreg_hook::KREG_DT_F32,
            crate::kreg_hook::KREG_DT_F32,
        )
    {
        return None;
    }
    Some((m, k, n))
}

pub fn analyze(graph: &Graph) -> StridedPlan {
    let mut plan = StridedPlan::default();
    if rlx_ir::env::flag("RLX_ROCM_NO_STRIDED_ELISION") {
        return plan;
    }

    let outputs: HashSet<NodeId> = graph.outputs.iter().copied().collect();
    let mut consumers: HashMap<NodeId, Vec<(NodeId, usize)>> = HashMap::new();
    for node in graph.nodes() {
        for (slot, &inp) in node.inputs.iter().enumerate() {
            consumers.entry(inp).or_default().push((node.id, slot));
        }
    }

    for node in graph.nodes() {
        if outputs.contains(&node.id) || node.shape.dtype() != DType::F32 {
            continue;
        }
        match &node.op {
            Op::Narrow { axis, start, len } => {
                let in_id = node.inputs[0];
                let Some(in_dims) = static_dims(graph, in_id) else {
                    continue;
                };
                if *axis + 1 != in_dims.len() || *len == 0 {
                    continue;
                }
                let row_stride = in_dims[*axis];
                if *len >= row_stride {
                    continue;
                }
                let outer: usize = in_dims[..*axis].iter().product::<usize>().max(1);
                if outer <= 1 {
                    continue;
                }
                let Some(uses) =
                    direct_consumers_through_reshapes(graph, &consumers, &outputs, node.id)
                else {
                    continue;
                };
                if uses.is_empty() {
                    continue;
                }

                let mut matched_norm = Vec::new();
                let mut matched_unary = Vec::new();
                let mut matched_softmax = Vec::new();
                let mut matched_gdn_v = Vec::new();
                let mut matched_probs = Vec::new();
                let mut matched_sgate = Vec::new();
                let mut matched_grouped_idx = Vec::new();

                let mut all_ok = true;
                for &(cid, slot) in &uses {
                    let cnode = graph.node(cid);
                    match &cnode.op {
                        Op::LayerNorm { .. } | Op::RmsNorm { .. } if slot == 0 => {
                            let Some(c_dims) = static_dims(graph, cnode.inputs[0]) else {
                                all_ok = false;
                                break;
                            };
                            let inner_ln = *c_dims.last().unwrap_or(&0);
                            if inner_ln == 0 || *len % inner_ln != 0 {
                                all_ok = false;
                                break;
                            }
                            matched_norm.push((
                                cid,
                                StridedNormRead {
                                    parent_id: in_id,
                                    elem_delta: *start as u32,
                                    group_rows: (*len / inner_ln) as u32,
                                    group_stride: row_stride as u32,
                                },
                            ));
                        }
                        Op::Activation(_) if slot == 0 && !cnode.shape.dtype().is_complex() => {
                            matched_unary.push((
                                cid,
                                StridedUnaryRead {
                                    parent_id: in_id,
                                    elem_delta: *start as u32,
                                    row_elems: *len as u32,
                                    row_stride: row_stride as u32,
                                },
                            ));
                        }
                        Op::Softmax { .. } if slot == 0 => {
                            let Some(c_dims) = static_dims(graph, cnode.inputs[0]) else {
                                all_ok = false;
                                break;
                            };
                            let inner_sm = *c_dims.last().unwrap_or(&0);
                            if inner_sm <= 64 || inner_sm != *len {
                                all_ok = false;
                                break;
                            }
                            matched_softmax.push((
                                cid,
                                StridedSoftmaxRead {
                                    parent_id: in_id,
                                    elem_delta: *start as u32,
                                    in_row_stride: row_stride as u32,
                                },
                            ));
                        }
                        Op::GatedDeltaNet {
                            state_size,
                            carry_state,
                            ..
                        } if slot == 2 => {
                            if !crate::backend::gdn_on_device(
                                *carry_state,
                                *state_size as u32,
                            ) {
                                all_ok = false;
                                break;
                            }
                            let Some(q_dims) = static_dims(graph, cnode.inputs[0]) else {
                                all_ok = false;
                                break;
                            };
                            if q_dims.len() < 3 || q_dims[2] * *state_size != *len {
                                all_ok = false;
                                break;
                            }
                            matched_gdn_v.push((
                                cid,
                                StridedGdnVRead {
                                    parent_id: in_id,
                                    byte_delta: (*start * 4) as u64,
                                    v_row_stride: row_stride as u32,
                                },
                            ));
                        }
                        Op::Custom { name, attrs, .. }
                            if name == "rlx.qwen4_gdn_lazy" && slot == 2 && attrs.len() >= 12 =>
                        {
                            let state_size =
                                u32::from_le_bytes(attrs[0..4].try_into().unwrap()) as usize;
                            let Some(q_dims) = static_dims(graph, cnode.inputs[0]) else {
                                all_ok = false;
                                break;
                            };
                            if q_dims.len() < 3 || q_dims[2] * state_size != *len {
                                all_ok = false;
                                break;
                            }
                            matched_gdn_v.push((
                                cid,
                                StridedGdnVRead {
                                    parent_id: in_id,
                                    byte_delta: (*start * 4) as u64,
                                    v_row_stride: row_stride as u32,
                                },
                            ));
                        }
                        Op::Custom { name, attrs, .. }
                            if name == "rlx.qwen4_moe_combine"
                                && !rlx_ir::env::flag("RLX_ROCM_ALLOW_INEXACT")
                                && attrs.len() >= 12
                                && (slot == 1 || slot == 3) =>
                        {
                            let s = u32::from_le_bytes(attrs[0..4].try_into().unwrap()) as usize;
                            let top_k =
                                u32::from_le_bytes(attrs[4..8].try_into().unwrap()) as usize;
                            if outer != s {
                                all_ok = false;
                                break;
                            }
                            if slot == 1 && *len == top_k {
                                matched_probs.push((
                                    cid,
                                    StridedCombineRead {
                                        parent_id: in_id,
                                        elem_delta: *start as u32,
                                        stride: row_stride as u32,
                                    },
                                ));
                            } else if slot == 3 && *len == 1 {
                                matched_sgate.push((
                                    cid,
                                    StridedCombineRead {
                                        parent_id: in_id,
                                        elem_delta: *start as u32,
                                        stride: row_stride as u32,
                                    },
                                ));
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        Op::DequantGroupedMatMul { .. } if slot == 2 => {
                            let Some((m, _, _)) = routed_grouped_eligible(graph, cid) else {
                                all_ok = false;
                                break;
                            };
                            if m != outer * *len {
                                all_ok = false;
                                break;
                            }
                            matched_grouped_idx.push((
                                cid,
                                StridedGroupedIdxRead {
                                    parent_id: in_id,
                                    byte_delta: (*start * 4) as u64,
                                    idx_width: *len as u32,
                                    idx_row_stride: row_stride as u32,
                                },
                            ));
                        }
                        _ => {
                            all_ok = false;
                            break;
                        }
                    }
                }

                if all_ok {
                    plan.elided_narrows.insert(node.id);
                    plan.narrow_parent_ext.push((node.id, in_id));
                    for (cid, r) in matched_norm {
                        plan.norm_reads.insert(cid, r);
                    }
                    for (cid, r) in matched_unary {
                        plan.unary_reads.insert(cid, r);
                    }
                    for (cid, r) in matched_softmax {
                        plan.softmax_reads.insert(cid, r);
                    }
                    for (cid, r) in matched_gdn_v {
                        plan.gdn_v_reads.insert(cid, r);
                    }
                    for (cid, r) in matched_probs {
                        plan.moe_combine_probs.insert(cid, r);
                    }
                    for (cid, r) in matched_sgate {
                        plan.moe_combine_sgate.insert(cid, r);
                    }
                    for (cid, r) in matched_grouped_idx {
                        plan.grouped_gguf_idx.insert(cid, r);
                    }
                }
            }
            Op::Expand { target_shape } => {
                let in_id = node.inputs[0];
                let Some(in_dims) = static_dims(graph, in_id) else {
                    continue;
                };
                if in_dims.len() < 2 || in_dims.len() != target_shape.len() {
                    continue;
                }
                let Some(tgt_dims) = target_shape
                    .iter()
                    .map(|&v| usize::try_from(v).ok())
                    .collect::<Option<Vec<usize>>>()
                else {
                    continue;
                };
                let r = tgt_dims.len();
                let top_k = tgt_dims[r - 2];
                if top_k <= 1 || in_dims[r - 2] != 1 || in_dims[r - 1] != tgt_dims[r - 1] {
                    continue;
                }
                if in_dims[..r - 2] != tgt_dims[..r - 2] {
                    continue;
                }
                let s: usize = in_dims[..r - 2].iter().product::<usize>().max(1);
                let exp_k = tgt_dims[r - 1];
                let Some(uses) =
                    direct_consumers_through_reshapes(graph, &consumers, &outputs, node.id)
                else {
                    continue;
                };
                if uses.is_empty() {
                    continue;
                }
                let mut matched = Vec::new();
                let mut all_ok = true;
                for &(cid, slot) in &uses {
                    if slot != 0 {
                        all_ok = false;
                        break;
                    }
                    let Some((m, k, _)) = routed_grouped_eligible(graph, cid) else {
                        all_ok = false;
                        break;
                    };
                    if m != s * top_k || k != exp_k {
                        all_ok = false;
                        break;
                    }
                    matched.push((
                        cid,
                        StridedGroupedXRead {
                            src_id: in_id,
                            x_row_div: top_k as u32,
                        },
                    ));
                }
                if all_ok {
                    plan.elided_expands.insert(node.id);
                    for (cid, r) in matched {
                        plan.grouped_gguf_x.insert(cid, r);
                    }
                }
            }
            _ => {}
        }
    }

    // Second pass: Attention mask `Op::Expand` elision + `repeat_kv` GQA elision.
    let mut gqa_cands: Vec<(NodeId, RepeatKvMatch, RepeatKvMatch)> = Vec::new();
    let mut gqa_concat_ids: HashSet<NodeId> = HashSet::new();

    for node in graph.nodes() {
        if outputs.contains(&node.id) || node.shape.dtype() != DType::F32 {
            continue;
        }
        if let Op::Expand { target_shape } = &node.op
            && !plan.elided_expands.contains(&node.id)
        {
            let in_id = node.inputs[0];
            let Some(in_dims) = static_dims(graph, in_id) else {
                continue;
            };
            let Some(tgt_dims) = target_shape
                .iter()
                .map(|&v| usize::try_from(v).ok())
                .collect::<Option<Vec<usize>>>()
            else {
                continue;
            };
            if (2..=4).contains(&in_dims.len())
                && in_dims.len() == tgt_dims.len()
                && in_dims
                    .iter()
                    .zip(&tgt_dims)
                    .all(|(&a, &b)| a == b || a == 1)
                && let Some(uses) = consumers.get(&node.id)
                && !uses.is_empty()
                && uses.iter().all(|&(cid, slot)| {
                    slot == 3
                        && matches!(
                            graph.node(cid).op,
                            Op::Attention {
                                mask_kind: MaskKind::Custom | MaskKind::Bias,
                                ..
                            }
                        )
                })
            {
                plan.elided_expands.insert(node.id);
                for &(cid, _) in uses {
                    plan.attn_mask_reads.insert(cid, in_id);
                }
            }
        }
        if let Op::Attention {
            num_heads,
            head_dim,
            v_head_dim,
            ..
        } = &node.op
            && v_head_dim.is_none_or(|v| v == *head_dim)
            && !rlx_ir::env::flag("RLX_ROCM_LEGACY_ATTENTION_ROW")
            && node.inputs.len() >= 3
        {
            let q_shape = &graph.node(node.inputs[0]).shape;
            let k_shape = &graph.node(node.inputs[1]).shape;
            let geom = rlx_ir::attention_geom(q_shape, k_shape, *num_heads, *head_dim);
            let total = (geom.batch * geom.heads * geom.seq_q) as u32;
            let split_groups = rlx_gpu_kernels::attention_kv_split_groups(
                total,
                geom.seq_k as u32,
                *head_dim as u32,
                rlx_ir::env::var("RLX_ROCM_ATTENTION_KV_SPLITS")
                    .and_then(|v| v.trim().parse::<u32>().ok()),
            );
            let use_warp = rlx_ir::attention_dispatch_use_row(
                *head_dim as u32,
                "RLX_ROCM_FORCE_ATTENTION_ROW",
            ) || split_groups > 0;
            if use_warp {
                let k_id = node.inputs[1];
                let v_id = node.inputs[2];
                if let (Some(km), Some(vm)) = (
                    match_repeat_kv(graph, &consumers, &outputs, k_id, 1, *num_heads, *head_dim),
                    match_repeat_kv(graph, &consumers, &outputs, v_id, 2, *num_heads, *head_dim),
                ) && km.factor == vm.factor
                {
                    gqa_concat_ids.insert(km.out_id);
                    gqa_concat_ids.insert(vm.out_id);
                    gqa_cands.push((node.id, km, vm));
                }
            }
        }
    }

    for (attn_id, km, vm) in gqa_cands {
        let guards_clean = km
            .guard_ids
            .iter()
            .chain(vm.guard_ids.iter())
            .all(|s| {
                consumers
                    .get(s)
                    .is_some_and(|u| u.iter().all(|&(cid, _)| gqa_concat_ids.contains(&cid)))
            });
        if !guards_clean {
            continue;
        }
        for &s in km.elide_narrows.iter().chain(vm.elide_narrows.iter()) {
            plan.elided_narrows.insert(s);
        }
        for &e in km.elide_expands.iter().chain(vm.elide_expands.iter()) {
            plan.elided_expands.insert(e);
        }
        for &c in km.elide_concats.iter().chain(vm.elide_concats.iter()) {
            plan.elided_concats.insert(c);
        }

        // Two-segment KV: if both K and V sources are `Concat(axis=1, [prefix, suffix])`
        // consumed solely by this Attention's `repeat_kv`, elide both Concats and read
        // `[prefix | suffix]` directly in `attention_warp_gqa` / `attention_warp_split_gqa`.
        let match_two_seg = |concat_id: NodeId,
                             expected_consumer: NodeId,
                             elided_narrows: &[NodeId],
                             elided_views: &[NodeId],
                             in_heads: usize|
         -> Option<(NodeId, NodeId, usize)> {
            if outputs.contains(&concat_id) {
                return None;
            }
            let cnode = graph.node(concat_id);
            let Op::Concat { axis: 1 } = &cnode.op else {
                return None;
            };
            if cnode.inputs.len() != 2 {
                return None;
            }
            let uses = consumers.get(&concat_id)?;
            if uses.is_empty()
                || !uses.iter().all(|&(cid, _)| {
                    cid == expected_consumer
                        || elided_narrows.contains(&cid)
                        || elided_views.contains(&cid)
                })
            {
                return None;
            }
            let (pre_id, suf_id) = (cnode.inputs[0], cnode.inputs[1]);
            let pdims = static_dims(graph, pre_id)?;
            let sdims = static_dims(graph, suf_id)?;
            let cdims = static_dims(graph, concat_id)?;
            if pdims.len() != 3 || sdims.len() != 3 || cdims.len() != 3 {
                return None;
            }
            if pdims[0] != cdims[0]
                || sdims[0] != cdims[0]
                || pdims[2] != cdims[2]
                || sdims[2] != cdims[2]
                || pdims[1] == 0
                || pdims[1] + sdims[1] != cdims[1]
                || in_heads == 0
            {
                return None;
            }
            Some((pre_id, suf_id, pdims[1]))
        };

        let two_seg = if !rlx_ir::env::flag("RLX_ROCM_NO_TWO_SEG_KV")
            && km.src_id != vm.src_id
            && let (Some((kp, ks, kpl)), Some((vp, vs, vpl))) = (
                match_two_seg(
                    km.src_id,
                    km.out_id,
                    &km.elide_narrows,
                    &km.elide_views,
                    km.in_heads,
                ),
                match_two_seg(
                    vm.src_id,
                    vm.out_id,
                    &vm.elide_narrows,
                    &vm.elide_views,
                    vm.in_heads,
                ),
            )
            && kpl == vpl
        {
            Some((kp, ks, vp, vs, kpl as u32))
        } else {
            None
        };

        if let Some((kp, ks, vp, vs, plen)) = two_seg {
            plan.elided_concats.insert(km.src_id);
            plan.elided_concats.insert(vm.src_id);
            plan.repeat_kv_ext.push((km.out_id, kp));
            plan.repeat_kv_ext.push((km.out_id, ks));
            plan.repeat_kv_ext.push((vm.out_id, vp));
            plan.repeat_kv_ext.push((vm.out_id, vs));
            plan.attn_k_reads.insert(
                attn_id,
                StridedAttnKvRead {
                    src_id: ks,
                    kv_group_size: km.factor as u32,
                    in_heads: km.in_heads as u32,
                    prefix: Some((kp, plen)),
                },
            );
            plan.attn_v_reads.insert(
                attn_id,
                StridedAttnKvRead {
                    src_id: vs,
                    kv_group_size: vm.factor as u32,
                    in_heads: vm.in_heads as u32,
                    prefix: Some((vp, plen)),
                },
            );
        } else {
            plan.repeat_kv_ext.push((km.out_id, km.src_id));
            plan.repeat_kv_ext.push((vm.out_id, vm.src_id));
            plan.attn_k_reads.insert(
                attn_id,
                StridedAttnKvRead {
                    src_id: km.src_id,
                    kv_group_size: km.factor as u32,
                    in_heads: km.in_heads as u32,
                    prefix: None,
                },
            );
            plan.attn_v_reads.insert(
                attn_id,
                StridedAttnKvRead {
                    src_id: vm.src_id,
                    kv_group_size: vm.factor as u32,
                    in_heads: vm.in_heads as u32,
                    prefix: None,
                },
            );
        }
    }

    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::op::Activation;
    use rlx_ir::{GraphExt, Shape};

    #[test]
    fn elides_gdn_q_k_narrows_into_rms_norm_and_v_into_gdn() {
        let mut g = Graph::new("gdn");
        let x = g.input("x", Shape::new(&[1, 8, 8192], DType::F32));
        let gamma = g.param("gamma", Shape::new(&[128], DType::F32));
        let beta = g.param("beta", Shape::new(&[128], DType::F32));
        let gate = g.input("g", Shape::new(&[1, 8, 32], DType::F32));
        let b = g.input("b", Shape::new(&[1, 8, 32], DType::F32));
        let st = g.input("st", Shape::new(&[1, 32, 128, 128], DType::F32));

        let q_n = g.narrow_(x, 2, 0, 2048);
        let q4 = g.reshape_(q_n, vec![1, 8, 16, 128]);
        let q_ln = g.rms_norm(q4, gamma, beta, 1e-6);
        let q_tile = g.concat_(vec![q_ln, q_ln], 2);

        let k_n = g.narrow_(x, 2, 2048, 2048);
        let k4 = g.reshape_(k_n, vec![1, 8, 16, 128]);
        let k_ln = g.rms_norm(k4, gamma, beta, 1e-6);
        let k_tile = g.concat_(vec![k_ln, k_ln], 2);

        let v_n = g.narrow_(x, 2, 4096, 4096);
        let v4 = g.reshape_(v_n, vec![1, 8, 32, 128]);

        let gdn = g.add_node(
            Op::GatedDeltaNet {
                state_size: 128,
                carry_state: true,
                gate_per_channel: false,
            },
            vec![q_tile, k_tile, v4, gate, b, st],
            Shape::new(&[1, 8, 32, 128], DType::F32),
        );
        g.set_outputs(vec![gdn]);
        let plan = analyze(&g);
        assert!(plan.elided_narrows.contains(&q_n));
        assert!(plan.elided_narrows.contains(&k_n));
        assert!(plan.elided_narrows.contains(&v_n));
        let q_r = plan.norm_reads.get(&q_ln).unwrap();
        assert_eq!((q_r.elem_delta, q_r.group_rows, q_r.group_stride), (0, 16, 8192));
        let k_r = plan.norm_reads.get(&k_ln).unwrap();
        assert_eq!((k_r.elem_delta, k_r.group_rows, k_r.group_stride), (2048, 16, 8192));
        let v_r = plan.gdn_v_reads.get(&gdn).unwrap();
        assert_eq!((v_r.byte_delta, v_r.v_row_stride), (4096 * 4, 8192));
    }

    #[test]
    fn elides_attn_qg_and_softmax_narrows() {
        let mut g = Graph::new("attn");
        let qg = g.input("qg", Shape::new(&[1, 8, 16, 512], DType::F32));
        let gamma = g.param("gamma", Shape::new(&[256], DType::F32));
        let beta = g.param("beta", Shape::new(&[256], DType::F32));
        let q_n = g.narrow_(qg, 3, 0, 256);
        let q_r = g.reshape_(q_n, vec![1, 8, 16, 256]);
        let q_ln = g.rms_norm(q_r, gamma, beta, 1e-6);
        let g_n = g.narrow_(qg, 3, 256, 256);
        let g_r = g.reshape_(g_n, vec![1, 8, 4096]);
        let g_sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![g_r],
            Shape::new(&[1, 8, 4096], DType::F32),
        );

        let mm257 = g.input("mm257", Shape::new(&[8, 257], DType::F32));
        let r_n = g.narrow_(mm257, 1, 0, 256);
        let sm = g.sm(r_n, -1);

        g.set_outputs(vec![q_ln, g_sig, sm]);
        let plan = analyze(&g);
        assert!(plan.elided_narrows.contains(&q_n));
        assert!(plan.elided_narrows.contains(&g_n));
        assert!(plan.elided_narrows.contains(&r_n));
        assert_eq!(plan.norm_reads[&q_ln].group_rows, 1);
        assert_eq!(plan.norm_reads[&q_ln].group_stride, 512);
        let ur = plan.unary_reads[&g_sig];
        assert_eq!((ur.elem_delta, ur.row_elems, ur.row_stride), (256, 256, 512));
        let sr = plan.softmax_reads[&sm];
        assert_eq!((sr.elem_delta, sr.in_row_stride), (0, 257));
    }

    #[test]
    fn refuses_elision_when_narrow_output_is_graph_output() {
        let mut g = Graph::new("out");
        let x = g.input("x", Shape::new(&[8, 512], DType::F32));
        let n = g.narrow_(x, 1, 0, 256);
        let s = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![n],
            Shape::new(&[8, 256], DType::F32),
        );
        g.set_outputs(vec![n, s]);
        let plan = analyze(&g);
        assert!(!plan.elided_narrows.contains(&n));
        assert!(!plan.unary_reads.contains_key(&s));
    }
}
