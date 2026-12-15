// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Same-axis `Op::Concat` chain flattening, for `Step::ConcatMulti`.
//!
//! A graph tends to build a concat as a chain — `concat(concat(a, b), concat(c, d))` —
//! because each site appends its own piece. Each node lowers to its own steps (one
//! `concat_group` dispatch per four inputs), so the chain pays a launch for a copy that
//! one dispatch over the union could make. This module computes, per concat node, the
//! flattened leaf list: an input that is itself a concat **on the same axis with this
//! node as its only consumer** is spliced in recursively; a shared intermediate is left
//! alone, because its step is still needed for the other reader.
//!
//! Pure graph analysis — no offsets, no device — so `compile` and its tests share it.

use rlx_ir::{Graph, NodeId, Op};
use std::collections::{HashMap, HashSet};

/// Per concat node, its flattened leaf inputs — only when flattening actually removed a
/// level (a node whose inputs are all leaves is absent).
pub fn flat_concat_inputs(graph: &Graph) -> HashMap<NodeId, Vec<NodeId>> {
    let mut consumers: HashMap<NodeId, usize> = HashMap::with_capacity(graph.nodes().len());
    for n in graph.nodes() {
        for &i in &n.inputs {
            *consumers.entry(i).or_insert(0) += 1;
        }
    }
    let mut memo: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    let mut out = HashMap::new();
    for node in graph.nodes() {
        let Op::Concat { .. } = &node.op else { continue };
        let flat = resolve(graph, &consumers, &mut memo, node.id);
        if flat.len() > node.inputs.len() {
            out.insert(node.id, flat);
        }
    }
    out
}

/// The concat nodes whose own step a `flat_concat_inputs` entry absorbed: they are
/// inputs of a flattened node, single-consumer, and spliced — so nothing reads their
/// slot any more and `compile` can leave their steps out.
pub fn absorbed_concat_nodes(
    graph: &Graph,
    flat: &HashMap<NodeId, Vec<NodeId>>,
) -> HashSet<NodeId> {
    let mut consumers: HashMap<NodeId, usize> = HashMap::with_capacity(graph.nodes().len());
    for n in graph.nodes() {
        for &i in &n.inputs {
            *consumers.entry(i).or_insert(0) += 1;
        }
    }
    // Every same-axis single-consumer concat reachable from a flattened parent's own inputs
    // was spliced away (recursively: a spliced node's inputs may themselves be spliced).
    let mut absorbed = HashSet::new();
    let mut stack: Vec<NodeId> = Vec::new();
    for &id in flat.keys() {
        stack.extend(graph.node(id).inputs.iter().copied());
    }
    while let Some(i) = stack.pop() {
        let inner = graph.node(i);
        let Op::Concat { axis } = &inner.op else { continue };
        let _ = axis;
        if consumers.get(&i).copied() != Some(1) || !absorbed.insert(i) {
            continue;
        }
        stack.extend(inner.inputs.iter().copied());
    }
    absorbed
}

fn resolve(
    graph: &Graph,
    consumers: &HashMap<NodeId, usize>,
    memo: &mut HashMap<NodeId, Vec<NodeId>>,
    id: NodeId,
) -> Vec<NodeId> {
    if let Some(v) = memo.get(&id) {
        return v.clone();
    }
    let node = graph.node(id);
    let Op::Concat { axis } = &node.op else {
        return vec![id];
    };
    let mut out = Vec::with_capacity(node.inputs.len());
    for &i in &node.inputs {
        let inner = graph.node(i);
        match &inner.op {
            Op::Concat { axis: ia }
                if ia == axis && consumers.get(&i).copied() == Some(1) =>
            {
                out.extend(resolve(graph, consumers, memo, i));
            }
            _ => out.push(i),
        }
    }
    memo.insert(id, out.clone());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::{DType, Graph, Op, Shape};

    fn chain() -> Graph {
        // r1 = concat(a, b), r2 = concat(c, d), r = concat(r1, r2) along axis 0.
        let mut g = Graph::new("chain");
        let mk = |g: &mut Graph, n: &str| {
            g.input(n, Shape::new(&[1, 4], DType::F32))
        };
        let (a, b, c, d) = (mk(&mut g, "a"), mk(&mut g, "b"), mk(&mut g, "c"), mk(&mut g, "d"));
        let r1 = g.add_node(Op::Concat { axis: 0 }, vec![a, b], Shape::new(&[2, 4], DType::F32));
        let r2 = g.add_node(Op::Concat { axis: 0 }, vec![c, d], Shape::new(&[2, 4], DType::F32));
        let r = g.add_node(Op::Concat { axis: 0 }, vec![r1, r2], Shape::new(&[4, 4], DType::F32));
        g.set_outputs(vec![r]);
        g
    }

    #[test]
    fn a_single_consumer_chain_flattens_to_its_leaves() {
        let g = chain();
        let flat = flat_concat_inputs(&g);
        let last = *g.outputs.first().unwrap();
        let leaves = flat.get(&last).expect("the outer concat must flatten");
        assert_eq!(leaves.len(), 4, "four leaves, got {leaves:?}");
        let absorbed = absorbed_concat_nodes(&g, &flat);
        assert_eq!(absorbed.len(), 2, "both inner concats are absorbed");
        // A concat whose inputs are leaves is not in the map: nothing to emit differently.
        for (id, _) in flat.iter() {
            assert_eq!(*id, last);
        }
    }

    #[test]
    fn a_shared_intermediate_is_left_alone() {
        let mut g = chain();
        let r2 = g
            .nodes()
            .iter()
            .find(|n| n.inputs.len() == 2 && n.id != g.outputs[0])
            .map(|n| n.id)
            .unwrap();
        // A second reader of the intermediate defeats the splice.
        let extra = g.add_node(Op::Activation(rlx_ir::op::Activation::Relu), vec![r2], Shape::new(&[2, 4], DType::F32));
        g.set_outputs(vec![g.outputs[0], extra]);
        let flat = flat_concat_inputs(&g);
        let last = g.outputs[0];
        let leaves = flat.get(&last).expect("the other side still flattens");
        assert_eq!(leaves.len(), 3, "only r1 splices; r2 has a second reader: {leaves:?}");
        assert!(!absorbed_concat_nodes(&g, &flat).contains(&r2));
    }

    #[test]
    fn a_different_axis_is_not_spliced() {
        let mut g = Graph::new("axes");
        let a = g.input("a", Shape::new(&[1, 4], DType::F32));
        let b = g.input("b", Shape::new(&[1, 4], DType::F32));
        let inner = g.add_node(Op::Concat { axis: 1 }, vec![a, b], Shape::new(&[1, 8], DType::F32));
        let c = g.input("c", Shape::new(&[1, 8], DType::F32));
        let r = g.add_node(Op::Concat { axis: 0 }, vec![inner, c], Shape::new(&[2, 8], DType::F32));
        g.set_outputs(vec![r]);
        assert!(flat_concat_inputs(&g).is_empty(), "axis 1 into axis 0 must not splice");
    }
}
