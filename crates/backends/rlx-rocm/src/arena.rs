// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! HIP device-memory arena.
//!
//! Mirrors `rlx-cuda::arena` exactly: one big f32 device buffer for
//! activations + un-promoted params, plus an optional u16 side-buffer
//! for f16/bf16 weights (the half-arena consumer for mixed-precision
//! matmul). Reshape and Cast alias the input slot.

use std::collections::{HashMap, HashSet};
use std::mem::ManuallyDrop;
use std::sync::Arc;

use rlx_ir::{DType, Graph, NodeId, Op};
use rlx_opt::memory::{BufferSlot, MemoryPlan};

use crate::device::RocmContext;
use crate::hip::HipBuffer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalfDtype {
    F16,
    Bf16,
}

pub struct Arena {
    pub buffer: ManuallyDrop<HipBuffer<f32>>,
    pub offsets: HashMap<NodeId, usize>,
    pub lens: HashMap<NodeId, usize>,
    pub size: usize,

    pub half_buffer: Option<HipBuffer<u16>>,
    pub half_offsets: HashMap<NodeId, (usize, HalfDtype)>,
    pub half_by_f32_off: HashMap<u32, (usize, HalfDtype)>,
    pub half_size: usize,

    /// Present when backed by HIP VMM (`RLX_ROCM_SHARED_PARAMS=1`). Dropped AFTER `buffer`
    /// is leaked in `Drop` so `hipFree` never touches a VMM address range.
    pub vmem: Option<crate::vmem::VirtualArena>,
    /// Shared param nodes whose physical pages were already claimed by an earlier executable.
    pub shared_skip_upload: HashSet<NodeId>,
}

/// Cast op ids for the shared unary kernel (`unary.cu` cases 100–106). Same
/// kernel source as rlx-cuda; kept in sync with rlx-vulkan / rlx-oneapi.
pub(crate) const CAST_F32_TO_I8: u32 = 100;
pub(crate) const CAST_F32_TO_I16: u32 = 101;
pub(crate) const CAST_F32_TO_I32: u32 = 102;
pub(crate) const CAST_F32_TO_I64: u32 = 103;
pub(crate) const CAST_F32_TO_U8: u32 = 104;
pub(crate) const CAST_F32_TO_U32: u32 = 105;
pub(crate) const CAST_TO_BOOL: u32 = 106;

/// Number of f32 lanes a node occupies in the f32-uniform arena's host-readback
/// view. Complex is simulated on f32 lanes (C64 = 2 lanes/elem, C128 = 4); every
/// other dtype is one f32 lane per element (I64/Bool/… widen to a single lane).
/// Used to size + read the host staging slot so a complex output reads back ALL
/// its lanes, not just `num_elements` (which would truncate to the real parts).
/// Mirrors `rlx-cuda::arena::arena_lane_count`.
pub(crate) fn arena_lane_count(shape: &rlx_ir::Shape) -> usize {
    let elems = shape.num_elements().unwrap_or(0);
    match shape.dtype() {
        DType::C64 => elems * 2,
        DType::C128 => elems * 4,
        _ => elems,
    }
}

/// How an `Op::Cast` lowers on the f32-uniform arena.
pub(crate) enum CastLower {
    /// Value-preserving relabel — alias the input slot. Covers same-dtype,
    /// int→float, float→float (F16/BF16/F64 are all f32-stored here), int→int,
    /// and bool→int/float.
    Identity,
    /// A real elementwise conversion via the unary kernel with this op id
    /// (float→int trunc-saturate, or →Bool `x != 0`).
    Kernel(u32),
    /// A complex cast (real↔C64, real↔C128, C64↔C128) — pure f32-lane moves via
    /// the standalone `complex_cast` kernel. Carries the mode (0..5, see
    /// `complex_cast.cu`). Needs its own (complex-sized) slot, not an alias.
    Complex(u32),
    /// Not representable in an f32 arena (F64 has no lane storage) — reject.
    Reject,
}

/// Classify a `Cast(src → dst)` on the f32-uniform arena. float→int truncates
/// toward zero + saturates (Rust `as` / rlx-cpu); →Bool is `x != 0`. F16/BF16/
/// F64 are demoted to f32 storage so casts to/from them are identity relabels;
/// complex (C64/C128) conversions are simulated on f32 lanes; only a complex
/// cast touching F64 (which has no f32-lane storage here) is rejected.
pub(crate) fn classify_cast(src: DType, dst: DType) -> CastLower {
    if src == dst {
        return CastLower::Identity; // pure relabel (also covers C64→C64 / C128→C128)
    }
    // Complex casts (real↔C64, real↔C128, C64↔C128) are pure f32-lane moves on
    // the simulated-complex arena (mirrors rlx-cuda). F64 is the one component
    // type with no f32-lane storage here, so a complex cast touching F64 (real
    // side) is still rejected.
    if src.is_complex() || dst.is_complex() {
        if src == DType::F64 || dst == DType::F64 {
            return CastLower::Reject;
        }
        let mode = match (src, dst) {
            (s, DType::C64) if !s.is_complex() => 0,  // real → C64
            (DType::C64, d) if !d.is_complex() => 1,  // C64 → real
            (s, DType::C128) if !s.is_complex() => 2, // real → C128
            (DType::C128, d) if !d.is_complex() => 3, // C128 → real
            (DType::C64, DType::C128) => 4,
            (DType::C128, DType::C64) => 5,
            _ => return CastLower::Reject,
        };
        return CastLower::Complex(mode);
    }
    if dst == DType::Bool {
        return CastLower::Kernel(CAST_TO_BOOL);
    }
    if src.is_float() && dst.is_int() {
        return CastLower::Kernel(match dst {
            DType::I8 => CAST_F32_TO_I8,
            DType::I16 => CAST_F32_TO_I16,
            DType::I32 => CAST_F32_TO_I32,
            DType::I64 => CAST_F32_TO_I64,
            DType::U8 => CAST_F32_TO_U8,
            DType::U32 => CAST_F32_TO_U32,
            _ => unreachable!("is_int() covers all integer dtypes"),
        });
    }
    CastLower::Identity
}

/// True when a Cast needs its own slot + a conversion kernel (float→int /
/// →Bool) or must be rejected — i.e. not an identity relabel.
pub(crate) fn cast_is_kernel(graph: &Graph, node: &rlx_ir::Node) -> bool {
    match &node.op {
        Op::Cast { to } => !matches!(
            classify_cast(graph.node(node.inputs[0]).shape.dtype(), *to),
            CastLower::Identity
        ),
        _ => false,
    }
}

/// Set `RLX_ROCM_ARENA_NO_REUSE=1` to fall back to one permanent slot per
/// tensor — the pre-liveness behaviour, kept for bisecting a suspected
/// aliasing bug against a plan that cannot possibly have one.
fn arena_reuse_enabled() -> bool {
    !matches!(
        rlx_ir::env::var("RLX_ROCM_ARENA_NO_REUSE").as_deref(),
        Some("1")
    )
}

/// Nodes whose slot must survive the whole graph, and every later run of it.
///
/// Inputs, parameters and constants are uploaded once and read on every
/// execution, so their last *use* inside one run says nothing about when they
/// stop being needed. Handing a dead-looking parameter slot to an intermediate
/// works perfectly on the first run and returns garbage on the second, which is
/// the worst shape a bug can take. Graph outputs are pinned because the host
/// reads them after the run has finished.
fn pinned(graph: &Graph) -> HashSet<NodeId> {
    let mut keep: HashSet<NodeId> = graph.outputs.iter().copied().collect();
    for node in graph.nodes() {
        if matches!(
            node.op,
            Op::Input { .. } | Op::Param { .. } | Op::Constant { .. }
        ) {
            keep.insert(node.id);
        }
    }
    keep
}

fn arena_slot_bytes(graph: &Graph, node: &rlx_ir::Node, align: usize) -> usize {
    let elems = node.shape.num_elements().unwrap_or(0);
    // A float→int / →Bool Cast writes f32 lanes via the unary kernel, so its
    // slot is f32-sized even when the dst dtype (I8/U8/Bool) would byte-pack.
    // A COMPLEX cast, however, produces a genuine multi-lane (C64=2, C128=4)
    // output — it must keep its complex-sized slot (elems*8 / elems*16), not
    // the elems*4 single-lane sizing, so guard the kernel branch with
    // `!is_complex()` (mirrors rlx-cuda).
    let bytes = if cast_is_kernel(graph, node) && !node.shape.dtype().is_complex() {
        elems * 4
    } else {
        match node.shape.dtype() {
            // U8/I8 byte-pack (quantized weight storage). Bool is NOT
            // byte-packed: it is a compare/mask output written as f32
            // (1.0/0.0) into the f32-uniform arena, so it needs the full
            // `elems * 4` (a compare kernel writes — and the readback reads —
            // f32 lanes; byte-sizing it overruns the slot). Mirrors rlx-cuda.
            rlx_ir::DType::U8 | rlx_ir::DType::I8 => elems,
            // Complex simulates on f32 lanes: C64 = 2 lanes/elem (8 B), C128 =
            // 4 lanes/elem (16 B, df64). Sizing these elems*4 would truncate
            // the imaginary / low lanes.
            rlx_ir::DType::C64 => elems * 8,
            rlx_ir::DType::C128 => elems * 16,
            _ => elems * 4,
        }
    };
    bytes.div_ceil(align) * align
}

fn is_arena_view(graph: &Graph, node: &rlx_ir::Node) -> bool {
    match &node.op {
        Op::Reshape { .. } | Op::StopGradient => true,
        Op::Cast { .. } => !cast_is_kernel(graph, node),
        _ => false,
    }
}

fn hoisted_closure(graph: &Graph, hi: &HashSet<NodeId>) -> HashSet<NodeId> {
    let mut all = hi.clone();
    if all.is_empty() {
        return all;
    }
    for node in graph.nodes() {
        if !all.contains(&node.id)
            && is_arena_view(graph, node)
            && let Some(inp) = node.inputs.first()
            && all.contains(inp)
        {
            all.insert(node.id);
        }
    }
    all
}

/// Pure-view (`Reshape`, `StopGradient`, identity `Cast`) closure rooted at `roots`.
/// Used by `RLX_ROCM_SHARED_PARAMS` so views of shared params resolve to the root's shared offset.
pub fn view_alias_closure(graph: &Graph, roots: &HashSet<NodeId>) -> HashMap<NodeId, NodeId> {
    let mut root_of: HashMap<NodeId, NodeId> = HashMap::new();
    let mut out = HashMap::new();
    for node in graph.nodes() {
        let r = if is_arena_view(graph, node) {
            match node.inputs.first() {
                Some(in_id) => *root_of.get(in_id).unwrap_or(in_id),
                None => node.id,
            }
        } else {
            node.id
        };
        root_of.insert(node.id, r);
        if r != node.id && roots.contains(&r) {
            out.insert(node.id, r);
        }
    }
    out
}

/// Byte offset of a `Narrow` that is one contiguous block of its input (every dim before
/// `axis` is 1), when it can be an offset view of the input's slot.
fn narrow_view_bytes(graph: &Graph, node: &rlx_ir::Node, align: usize) -> Option<usize> {
    let Op::Narrow { axis, start, .. } = &node.op else {
        return None;
    };
    if node.shape.dtype().is_complex() {
        return None;
    }
    let dims = graph.node(*node.inputs.first()?).shape.dims();
    let static_dim = |d: &rlx_ir::Dim| d.is_static().then(|| d.unwrap_static());
    if !dims[..*axis].iter().all(|d| static_dim(d) == Some(1)) {
        return None;
    }
    let inner = dims[*axis + 1..]
        .iter()
        .map(static_dim)
        .product::<Option<usize>>()?;
    let bytes = start * inner * 4;
    let writes_input = graph
        .nodes()
        .iter()
        .any(|u| matches!(u.op, Op::KvAppend { .. }) && u.inputs.first() == Some(&node.id));
    (bytes.is_multiple_of(align) && !writes_input).then_some(bytes)
}

/// Default `RLX_ROCM_HOIST_MIN_BYTES` (1 MiB).
pub fn gguf_hoist_min_bytes() -> usize {
    rlx_ir::env::var("RLX_ROCM_HOIST_MIN_BYTES")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(1 << 20)
}

/// First byte offset a 32-bit f32 element index cannot reach: 2^32 elements × 4 B = 16 GiB.
pub fn elem_ceiling_bytes() -> usize {
    (u32::MAX as usize + 1) * 4
}

/// Packed GGUF weight params that every reader addresses through a **64-bit
/// byte offset**, so their slot may sit anywhere in the arena — including past
/// the 16 GiB (2^32 f32-element) ceiling that `unsigned int` indices cannot reach.
pub fn gguf_weight_params(graph: &Graph, min_bytes: usize) -> HashSet<NodeId> {
    let outputs: HashSet<NodeId> = graph.outputs.iter().copied().collect();
    let mut out = HashSet::new();
    for node in graph.nodes() {
        if !matches!(node.op, Op::Param { .. }) || outputs.contains(&node.id) {
            continue;
        }
        let bytes = node
            .shape
            .size_bytes()
            .unwrap_or_else(|| node.shape.num_elements().unwrap_or(0) * 4);
        if bytes < min_bytes {
            continue;
        }
        out.insert(node.id);
    }
    if out.is_empty() {
        return out;
    }
    let u64_reader = |op: &Op| {
        matches!(
            op,
            Op::DequantMatMul { scheme } | Op::DequantGroupedMatMul { scheme }
                if scheme.is_gguf()
        )
    };
    let is_view = |op: &Op| matches!(op, Op::Reshape { .. } | Op::StopGradient | Op::Cast { .. });
    let mut ok: HashSet<NodeId> = graph
        .nodes()
        .iter()
        .filter(|n| u64_reader(&n.op))
        .map(|n| n.id)
        .collect();
    loop {
        let mut grew = false;
        for node in graph.nodes() {
            if ok.contains(&node.id) || !is_view(&node.op) {
                continue;
            }
            let mut consumers = 0usize;
            let mut all_ok = true;
            for c in graph.nodes() {
                if c.inputs.contains(&node.id) {
                    consumers += 1;
                    all_ok &= ok.contains(&c.id);
                }
            }
            if consumers > 0 && all_ok {
                ok.insert(node.id);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    for node in graph.nodes() {
        for &inp in &node.inputs {
            if out.contains(&inp) && !ok.contains(&node.id) {
                out.remove(&inp);
            }
        }
    }
    out
}

/// Place `hi` params (and resolve their view aliases) after the planned low arena
/// and scratch regions.
pub fn place_gguf_params_high(
    plan: &mut MemoryPlan,
    graph: &Graph,
    hi: &HashSet<NodeId>,
    align: usize,
) {
    if hi.is_empty() {
        return;
    }
    let align = align.max(1);
    let mut off = plan.arena_size.div_ceil(align) * align;
    let mut ids: Vec<NodeId> = hi.iter().copied().collect();
    ids.sort_unstable();
    for id in ids {
        let size = arena_slot_bytes(graph, graph.node(id), align).max(align);
        off = off.div_ceil(align) * align;
        plan.assignments
            .insert(id, BufferSlot { offset: off, size });
        off += size;
    }
    plan.arena_size = off;
    // Propagate slots to view nodes aliasing hoisted params (`StopGradient`,
    // `Reshape`, identity `Cast`) since `alias_of` ran before high placement.
    for node in graph.nodes() {
        if !plan.assignments.contains_key(&node.id)
            && is_arena_view(graph, node)
            && let Some(inp) = node.inputs.first()
            && let Some(slot) = plan.assignments.get(inp).cloned()
        {
            plan.assignments.insert(node.id, slot);
        }
    }
}

/// Verify every remaining `u32`-addressed slot ends within `elem_ceiling_bytes()` (16 GiB).
pub fn u32_reach_ok(
    plan: &MemoryPlan,
    graph: &Graph,
    hi: &HashSet<NodeId>,
) -> Result<(), (NodeId, usize, usize, usize)> {
    let exempt = hoisted_closure(graph, hi);
    let ceiling = elem_ceiling_bytes();
    for (id, slot) in &plan.assignments {
        if exempt.contains(id) {
            continue;
        }
        if slot.offset + slot.size > ceiling {
            return Err((*id, slot.offset, slot.offset + slot.size, slot.size));
        }
    }
    Ok(())
}

pub fn plan_f32_uniform(graph: &Graph, align: usize) -> MemoryPlan {
    plan_f32_uniform_with(graph, align, arena_reuse_enabled())
}

pub fn plan_f32_uniform_excluding(
    graph: &Graph,
    align: usize,
    exclude: &HashSet<NodeId>,
) -> MemoryPlan {
    plan_f32_uniform_with_excluding(graph, align, arena_reuse_enabled(), exclude)
}

/// [`plan_f32_uniform`] with the reuse decision passed in rather than read from
/// the environment — so a test can exercise both plans without mutating global
/// state that every other test in the process shares.
pub fn plan_f32_uniform_with(graph: &Graph, align: usize, reuse: bool) -> MemoryPlan {
    plan_f32_uniform_with_excluding(graph, align, reuse, &HashSet::new())
}

pub fn plan_f32_uniform_with_excluding(
    graph: &Graph,
    align: usize,
    reuse: bool,
    exclude: &HashSet<NodeId>,
) -> MemoryPlan {
    let mut assignments: HashMap<NodeId, BufferSlot> = HashMap::new();
    let mut schedule = Vec::with_capacity(graph.nodes().len());
    let mut cursor = 0usize;
    // Sizes and aliasing first, offsets second. Splitting the two is what lets
    // a dead tensor's slot be handed to a later one without touching any of the
    // sizing or view rules below, which are the parts that are easy to get
    // subtly wrong and are shared with the executor's Nop predicate.
    let mut sized: Vec<(NodeId, usize)> = Vec::with_capacity(graph.nodes().len());
    let mut owns: HashSet<NodeId> = HashSet::new();
    let mut alias_of: HashMap<NodeId, NodeId> = HashMap::new();
    let mut view_off: HashMap<NodeId, usize> = HashMap::new();
    let input_roots: HashSet<NodeId> = graph
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::Input { .. }))
        .map(|n| n.id)
        .collect();
    let written_roots: HashSet<NodeId> = graph
        .nodes()
        .iter()
        .flat_map(|n| match &n.op {
            Op::KvAppend { .. } => n.inputs.first().copied().into_iter().collect::<Vec<_>>(),
            Op::Custom { name, .. } if name == "ink2.sconv4_shift" => {
                n.inputs.get(2).copied().into_iter().collect()
            }
            Op::Custom { name, .. } if name == "rlx.qwen4_carried_conv1d_ring" => {
                n.inputs.get(1).copied().into_iter().collect()
            }
            Op::Custom { name, .. } if name == "rlx.qwen4_gdn_lazy" => [
                n.inputs.get(5).copied(),
                n.inputs.get(6).copied(),
            ]
            .into_iter()
            .flatten()
            .collect(),
            _ => Vec::new(),
        })
        .collect();
    for node in graph.nodes() {
        if !exclude.contains(&node.id)
            && let Some(bytes) = narrow_view_bytes(graph, node, align)
            && let Some(&in_id) = node.inputs.first()
        {
            let root = *alias_of.get(&in_id).unwrap_or(&in_id);
            let root_ok = if owns.contains(&root) && !exclude.contains(&root) {
                true
            } else {
                input_roots.contains(&root) && !written_roots.contains(&root)
            };
            if root_ok {
                alias_of.insert(node.id, root);
                let base = view_off.get(&in_id).copied().unwrap_or(0);
                view_off.insert(node.id, base + bytes);
                schedule.push(node.id);
                continue;
            }
        }
        if let Op::Custom { name, .. } = &node.op
            && name == "ink2.sconv4_shift"
            && node.inputs.len() >= 3
            && (alias_of.contains_key(&node.inputs[2]) || owns.contains(&node.inputs[2]))
        {
            let buf = node.inputs[2];
            let root = *alias_of.get(&buf).unwrap_or(&buf);
            alias_of.insert(node.id, root);
            if let Some(&off) = view_off.get(&buf) {
                view_off.insert(node.id, off);
            }
            schedule.push(node.id);
            continue;
        }
        let is_view = matches!(&node.op, Op::KvAppend { .. }) || is_arena_view(graph, node);
        if is_view
            && let Some(in_id) = node.inputs.first()
            && (alias_of.contains_key(in_id) || owns.contains(in_id))
        {
            // Follow the chain to the tensor that actually owns the storage, so
            // a Reshape of a Reshape resolves in one hop later on.
            let root = *alias_of.get(in_id).unwrap_or(in_id);
            alias_of.insert(node.id, root);
            if let Some(&off) = view_off.get(in_id) {
                view_off.insert(node.id, off);
            }
            schedule.push(node.id);
            continue;
        }
        // Keep `owns` populated even for `exclude`d params so view chains over
        // hoisted weights still record `alias_of` instead of claiming a fresh
        // low-arena slot.
        owns.insert(node.id);
        schedule.push(node.id);
        if !exclude.contains(&node.id) {
            let aligned = arena_slot_bytes(graph, node, align);
            sized.push((node.id, aligned));
        }
    }

    // ── Offsets ─────────────────────────────────────────────────────────────
    //
    // Without reuse this arena is the sum of every tensor in the graph. On a
    // SynthMorph-sized detector that came to 6,283,200,528 B — past the 4 GiB
    // this backend rejects outright, because 479 of its shared kernels still
    // take `unsigned int` offsets and would wrap. rlx-cuda, which has had
    // liveness reuse all along, planned the identical graph in 2,794,063,888 B.
    //
    // With reuse this planner now lands on 2,794,063,888 B exactly — the same
    // number, to the byte — and the graph runs, bit-identical to onnxruntime
    // across all 174,456,832 outputs. Widening 479 kernel signatures would have
    // been the other way to fix this; not needing to is the point.
    // Pinning has to be closed under aliasing. A graph output that is a
    // Reshape owns no storage of its own — the tensor it views does. Pinning
    // only the view leaves that tensor recyclable, and the host then reads back
    // whatever was written over it.
    let mut keep = pinned(graph);
    for id in keep.clone() {
        if let Some(root) = alias_of.get(&id) {
            keep.insert(*root);
        }
    }
    let size_of: HashMap<NodeId, usize> = sized.iter().copied().collect();
    let dump = rlx_ir::env::var("RLX_ROCM_ARENA_DUMP").as_deref() == Some("1");

    // Last position in the schedule at which each owning tensor is read. An
    // alias reads through to its root, so it extends the root's life, not its
    // own — miss that and a Reshape's storage is recycled while the Reshape is
    // still about to be read.
    let mut death: HashMap<NodeId, usize> = HashMap::new();
    for (step, id) in schedule.iter().enumerate() {
        for input in &graph.node(*id).inputs {
            let root = *alias_of.get(input).unwrap_or(input);
            death
                .entry(root)
                .and_modify(|d| *d = (*d).max(step))
                .or_insert(step);
        }
        if let Some(root) = alias_of.get(id) {
            death
                .entry(*root)
                .and_modify(|d| *d = (*d).max(step))
                .or_insert(step);
        }
    }

    // Static weight packs live to graph end.
    //
    // A `Concat`/`Cast`/`Expand` over `Param`s — the fused QKV and gate+up
    // weights the matmul-fusion passes build — is invariant across `run()`s, so
    // the backend materialises it once and skips it after (see the marking in
    // `backend/compile.rs`). That is only sound if nothing else takes its slot,
    // which liveness reuse will happily do: a pack dies at its consuming GEMM
    // and the next activation lands on top of it.
    //
    // `rlx-compile`'s planner pins these via `extend_static_weight_pack_liveness`,
    // but this is ROCm's own planner and never went through it. The identical gap
    // on CUDA meant 0 of 140 pack steps qualified on a 28-layer decode graph;
    // pinning took it to 140 and the step went 7.16 -> 2.99 ms (2.39x).
    //
    // Costs the packs' bytes in residency, which is inherent: skipping the
    // recompute means keeping the result.
    // Conditional on the same switch that controls the skip: pinning without
    // skipping is the worst of both worlds — it pays the residency and buys
    // nothing. `RLX_STATIC_WEIGHT_PACK=0` gives back the ~940 MB (measured on a
    // 28-layer decode graph, roughly +67% arena) along with the recompute.
    let mut packs: HashSet<NodeId> = HashSet::new();
    if rlx_opt::memory::static_weight_pack_skip_enabled() {
        let last = schedule.len();
        let mut memo: HashMap<NodeId, bool> = HashMap::new();
        for node in graph.nodes() {
            if matches!(
                node.op,
                Op::Param { .. } | Op::Constant { .. } | Op::Input { .. }
            ) {
                continue;
            }
            if !rlx_opt::memory::is_static_weight_tensor(graph, node.id, &mut memo) {
                continue;
            }
            let root = *alias_of.get(&node.id).unwrap_or(&node.id);
            death.entry(root).and_modify(|d| *d = last).or_insert(last);
            packs.insert(root);
        }
    }

    // Elided broadcasts (`Step::BinaryBroadcast`): the Binary reads the
    // Expand's *input*, so that input lives as long as the Expand's output
    // would, or its slot is recycled before the read. Every Expand input is
    // extended (they are small broadcast sources), which keeps this
    // independent of the compile-time elide set — as rlx-cuda's planner does.
    for id in schedule.iter() {
        let node = graph.node(*id);
        if !matches!(node.op, Op::Expand { .. }) {
            continue;
        }
        let Some(&src) = node.inputs.first() else {
            continue;
        };
        let own = *alias_of.get(id).unwrap_or(id);
        let Some(&de) = death.get(&own) else { continue };
        let src = *alias_of.get(&src).unwrap_or(&src);
        death
            .entry(src)
            .and_modify(|d| *d = (*d).max(de))
            .or_insert(de);
    }

    // Strided-input `Op::Narrow` elision (`strided_view`): consumers read the
    // Narrow's parent directly, so keep the parent's root live across all
    // consumers of the elided Narrow.
    let strided_plan = crate::strided_view::analyze(graph);
    for &(narrow_id, parent_id) in strided_plan.narrow_parent_ext.iter().rev() {
        let own = *alias_of.get(&narrow_id).unwrap_or(&narrow_id);
        let Some(&de) = death.get(&own) else {
            continue;
        };
        let root = *alias_of.get(&parent_id).unwrap_or(&parent_id);
        death
            .entry(root)
            .and_modify(|d| *d = (*d).max(de))
            .or_insert(de);
    }

    for &(concat_id, src_id) in strided_plan.repeat_kv_ext.iter().rev() {
        let own = *alias_of.get(&concat_id).unwrap_or(&concat_id);
        let Some(&de) = death.get(&own) else {
            continue;
        };
        let root = *alias_of.get(&src_id).unwrap_or(&src_id);
        death
            .entry(root)
            .and_modify(|d| *d = (*d).max(de))
            .or_insert(de);
    }

    // Fused MoE w13+SiTU (`Step::Ink2MoeW13SituF16`) and Wave 4D SwiGLU3
    // (`Step::DequantGroupedSwiGluGguf`, `Step::DequantMatmulGgufMulti(mode=1)`):
    // skips the producing `DequantGroupedMatMul`/`DequantMatMul` nodes and runs at
    // `ink2.softcap_swiglu` / `rlx.qwen4_swiglu2`, reading their inputs (`x`, `idx`)
    // and writing the activation's output slot. Without extending those inputs'
    // deaths to the activation step, first-fit reuse can hand `x`'s just-retired
    // slot directly to the output (`x_byte_off` overlapping `out_byte_off`).
    let unwrap_view = |mut nid: NodeId| -> NodeId {
        while is_arena_view(graph, graph.node(nid)) {
            let Some(&prev) = graph.node(nid).inputs.first() else {
                break;
            };
            nid = prev;
        }
        nid
    };
    let extend_root_chain = |inp: NodeId,
                             target_step: usize,
                             death: &mut HashMap<NodeId, usize>| {
        let mut cur = inp;
        loop {
            let cur_node = graph.node(cur);
            if is_arena_view(graph, cur_node)
                || matches!(cur_node.op, Op::Expand { .. } | Op::Narrow { .. })
            {
                if let Some(&prev) = cur_node.inputs.first() {
                    let root = *alias_of.get(&cur).unwrap_or(&cur);
                    death
                        .entry(root)
                        .and_modify(|d| *d = (*d).max(target_step))
                        .or_insert(target_step);
                    cur = prev;
                    continue;
                }
            }
            break;
        }
        let root = *alias_of.get(&cur).unwrap_or(&cur);
        death
            .entry(root)
            .and_modify(|d| *d = (*d).max(target_step))
            .or_insert(target_step);
    };
    for (step, id) in schedule.iter().enumerate() {
        let node = graph.node(*id);
        let Op::Custom { name, .. } = &node.op else { continue };
        let prod_indices: &[usize] = match name.as_str() {
            "ink2.softcap_swiglu" | "rlx.qwen4_hc_lo_silu" => &[0],
            "rlx.qwen4_swiglu2" => &[0, 1],
            "rlx.qwen4_hc_mix_collapse" => &[1],
            "rlx.qwen4_hc_grouped_rms_norm" | "rlx.qwen4_moe_combine" => &[0],
            _ => continue,
        };
        let mut target_step = step + 1;
        if name == "rlx.qwen4_hc_grouped_rms_norm" {
            let look_end = (step + 32).min(schedule.len());
            for (s2, &id2) in schedule.iter().enumerate().take(look_end).skip(step + 1) {
                let n2 = graph.node(id2);
                if matches!(n2.op, Op::DequantMatMul { .. })
                    && n2.inputs.first().is_some_and(|&inp| unwrap_view(inp) == *id)
                {
                    target_step = target_step.max(s2 + 1);
                }
            }
            for &inp in &node.inputs {
                extend_root_chain(inp, target_step, &mut death);
            }
        }
        if name == "rlx.qwen4_moe_combine" {
            if let Some(&sh_src) = node.inputs.get(2) {
                let sh_prod = graph.node(unwrap_view(sh_src));
                if matches!(sh_prod.op, Op::DequantMatMul { .. }) {
                    for &inp in &sh_prod.inputs {
                        extend_root_chain(inp, target_step, &mut death);
                    }
                }
            }
        }
        for &idx in prod_indices {
            let Some(&src) = node.inputs.get(idx) else {
                continue;
            };
            let prod = graph.node(unwrap_view(src));
            let is_target_prod = match name.as_str() {
                "rlx.qwen4_hc_grouped_rms_norm" => matches!(
                    &prod.op,
                    Op::Custom { name: p, .. } if p == "rlx.qwen4_hc_combine"
                ),
                _ => matches!(
                    prod.op,
                    Op::DequantGroupedMatMul { .. } | Op::DequantMatMul { .. }
                ),
            };
            if !is_target_prod {
                continue;
            }
            for &inp in &prod.inputs {
                extend_root_chain(inp, target_step, &mut death);
            }
        }
    }

    // Extend fused GDN producers' inputs through their consumer op so first-fit
    // arena reuse cannot alias fused inputs with the consumer output.
    let unwrap_gdn_prod = |mut nid: NodeId| -> NodeId {
        while is_arena_view(graph, graph.node(nid))
            || matches!(graph.node(nid).op, Op::Narrow { .. })
        {
            let Some(&prev) = graph.node(nid).inputs.first() else {
                break;
            };
            nid = prev;
        }
        nid
    };
    for (target_step, &id) in schedule.iter().enumerate() {
        let node = graph.node(id);
        let prod_id = match &node.op {
            Op::DequantMatMul { .. } if !node.inputs.is_empty() => unwrap_gdn_prod(node.inputs[0]),
            Op::Custom { name, .. }
                if (name == "rlx.qwen4_gdn_prep"
                    || name == "rlx.qwen4_gdn_prep_masked"
                    || name == "rlx.qwen4_gdn_lazy")
                    && !node.inputs.is_empty() =>
            {
                unwrap_gdn_prod(node.inputs[0])
            }
            Op::GatedDeltaNet { .. } if !node.inputs.is_empty() => unwrap_gdn_prod(node.inputs[0]),
            _ => continue,
        };
        let prod = graph.node(prod_id);
        let is_fuse_prod = match &node.op {
            Op::DequantMatMul { .. } => matches!(
                &prod.op,
                Op::Custom { name, .. } if name == "rlx.qwen4_gdn_gated_rms_norm"
            ),
            Op::Custom { name, .. }
                if name == "rlx.qwen4_gdn_prep" || name == "rlx.qwen4_gdn_prep_masked" =>
            {
                matches!(
                    &prod.op,
                    Op::Custom { name: p, .. }
                        if p == "rlx.qwen4_carried_conv1d" || p == "rlx.qwen4_carried_conv1d_ring"
                )
            }
            Op::Custom { name, .. } if name == "rlx.qwen4_gdn_lazy" => matches!(
                &prod.op,
                Op::Custom { name: p, .. }
                    if p == "rlx.qwen4_gdn_prep" || p == "rlx.qwen4_gdn_prep_masked"
            ),
            Op::GatedDeltaNet { .. } => matches!(
                &prod.op,
                Op::Custom { name: p, .. }
                    if p == "rlx.qwen4_gdn_prep" || p == "rlx.qwen4_gdn_prep_masked"
            ),
            _ => false,
        };
        if is_fuse_prod {
            // Retain both producer inputs and outputs until `target_step + 1` so
            // `retiring.remove(&target_step)` cannot recycle them into the consumer's output.
            extend_root_chain(prod_id, target_step + 1, &mut death);
            for &inp in &prod.inputs {
                extend_root_chain(inp, target_step + 1, &mut death);
            }
            if matches!(
                &prod.op,
                Op::Custom { name, .. }
                    if name == "rlx.qwen4_gdn_prep" || name == "rlx.qwen4_gdn_prep_masked"
            ) && !prod.inputs.is_empty()
            {
                let conv_id = unwrap_gdn_prod(prod.inputs[0]);
                let conv_node = graph.node(conv_id);
                if matches!(
                    &conv_node.op,
                    Op::Custom { name, .. }
                        if name == "rlx.qwen4_carried_conv1d"
                            || name == "rlx.qwen4_carried_conv1d_ring"
                ) {
                    extend_root_chain(conv_id, target_step + 1, &mut death);
                    for &inp in &conv_node.inputs {
                        extend_root_chain(inp, target_step + 1, &mut death);
                    }
                }
            }
        }
    }

    // Free extents, kept sorted by offset so adjacent ones can be merged. A
    // first-fit over this is enough: the allocation order is the schedule, so
    // the fragmentation a smarter fit would avoid mostly does not arise.
    let mut free: Vec<(usize, usize)> = Vec::new();
    let mut retiring: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();

    for (step, id) in schedule.iter().enumerate() {
        for extent in retiring.remove(&step).unwrap_or_default() {
            free.push(extent);
        }
        if !free.is_empty() {
            free.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(free.len());
            for (off, len) in free.drain(..) {
                match merged.last_mut() {
                    Some((p_off, p_len)) if *p_off + *p_len == off => *p_len += len,
                    _ => merged.push((off, len)),
                }
            }
            free = merged;
        }
        let Some(&size) = size_of.get(id) else {
            continue; // an alias: it borrows its root's slot, allocated already
        };

        // A tensor whose contents are established OUTSIDE the schedule — an
        // input, a parameter, a constant — must own storage no scheduled node
        // ever writes to. Being pinned keeps its slot off the free list, but
        // that alone does not stop it from *taking* a recycled one, and a
        // recycled slot is by definition a slot some earlier node writes on
        // every run. That is how `__leaky_alpha` landed inside the Conv3d
        // output here: the graph ran, the convolution overwrote the slope, and
        // every negative activation came out scaled by whatever was there.
        // Positive activations were untouched, so the result looked plausible.
        // A static weight pack is the same case from run 2 on: whatever dies
        // before it is built is written again, over a pack that is not.
        let fresh_only = packs.contains(id)
            || matches!(
                graph.node(*id).op,
                Op::Input { .. } | Op::Param { .. } | Op::Constant { .. }
            );
        let mut recycled = false;
        let offset = match (reuse && !fresh_only)
            .then(|| free.iter().position(|&(_, len)| len >= size))
            .flatten()
        {
            Some(idx) => {
                recycled = true;
                let (off, len) = free[idx];
                if len == size {
                    free.remove(idx);
                } else {
                    free[idx] = (off + size, len - size);
                }
                off
            }
            None => {
                let off = cursor.div_ceil(align) * align;
                cursor = off + size;
                off
            }
        };
        assignments.insert(*id, BufferSlot { offset, size });
        if dump {
            let node = graph.node(*id);
            eprintln!(
                "arena[{step:4}] {:<28} off {offset:>12} size {size:>12} {}{}",
                format!("{:?}", node.op)
                    .chars()
                    .take(28)
                    .collect::<String>(),
                if recycled { "REUSED" } else { "fresh " },
                if keep.contains(id) { " pinned" } else { "" },
            );
        }

        // Schedule the slot's return for the step after its last read. Pinned
        // tensors never come back.
        if reuse && !keep.contains(id) {
            let end = death.get(id).copied().unwrap_or(step);
            if end < schedule.len() {
                retiring.entry(end + 1).or_default().push((offset, size));
            }
        }
    }

    // Aliases resolve to their root's slot once every owner has one; an offset view keeps the
    // same storage and moves its start by the slice's byte offset.
    for (id, root) in &alias_of {
        if let Some(slot) = assignments.get(root).cloned() {
            let bias = view_off.get(id).copied().unwrap_or(0).min(slot.size);
            assignments.insert(
                *id,
                BufferSlot {
                    offset: slot.offset + bias,
                    size: slot.size - bias,
                },
            );
        }
    }

    MemoryPlan {
        arena_size: cursor,
        assignments,
        schedule,
    }
}

impl Arena {
    pub fn from_plan(ctx: &Arc<RocmContext>, plan: &MemoryPlan) -> Self {
        let n_f32 = plan.arena_size.div_ceil(4);
        let alloc_bytes = (n_f32.max(4) * 4) as u64;
        if let Err(msg) = ctx.check_vram_fit(alloc_bytes, 0) {
            panic!("rlx-rocm: {msg}");
        }
        let buffer = ManuallyDrop::new(
            HipBuffer::<f32>::alloc_zeros(&ctx.runtime, n_f32.max(4))
                .expect("rlx-rocm: device allocation failed"),
        );
        let mut offsets = HashMap::new();
        let mut lens = HashMap::new();
        for (id, slot) in &plan.assignments {
            offsets.insert(*id, slot.offset);
            lens.insert(*id, slot.size);
        }
        Self {
            buffer,
            offsets,
            lens,
            size: plan.arena_size,
            half_buffer: None,
            half_offsets: HashMap::new(),
            half_by_f32_off: HashMap::new(),
            half_size: 0,
            vmem: None,
            shared_skip_upload: HashSet::new(),
        }
    }

    /// Arena backed by a shared-parameter HIP VMM range (`RLX_ROCM_SHARED_PARAMS=1`).
    pub fn from_plan_vmem(
        ctx: &Arc<RocmContext>,
        plan: &MemoryPlan,
        snap: &crate::vmem::RegionSnapshot,
        param_offsets: &HashMap<NodeId, (usize, usize)>,
        skip_upload: HashSet<NodeId>,
        params_high: bool,
    ) -> Result<Self, crate::hip::HipError> {
        if let Err(msg) = ctx.check_vram_fit(plan.arena_size as u64, 0) {
            eprintln!("rlx-rocm: {msg}");
            return Err(crate::hip::HipError(2));
        }
        let va = if params_high {
            crate::vmem::VirtualArena::new_params_high(
                &ctx.runtime,
                ctx.ordinal,
                snap,
                plan.arena_size,
            )?
        } else {
            crate::vmem::VirtualArena::new(&ctx.runtime, ctx.ordinal, snap, plan.arena_size)?
        };
        let act_base = va.act_base;
        let param_base = va.param_base;
        let act_bytes = va.act_bytes;
        let total = va.total_bytes();
        // Zero ONLY the private activation half so shared param pages keep prior uploads.
        if act_bytes > 0 {
            ctx.runtime
                .memset_zero(va.device_ptr() + act_base as u64, act_bytes)?;
        }
        let buffer = unsafe {
            ManuallyDrop::new(HipBuffer::<f32>::from_raw_vmem(
                Arc::clone(&ctx.runtime),
                va.device_ptr(),
                total / 4,
            ))
        };
        let mut offsets = HashMap::new();
        let mut lens = HashMap::new();
        for (id, slot) in &plan.assignments {
            offsets.insert(*id, act_base + slot.offset);
            lens.insert(*id, slot.size);
        }
        for (id, (off, len)) in param_offsets {
            offsets.insert(*id, param_base + *off);
            lens.insert(*id, *len);
        }
        Ok(Self {
            buffer,
            offsets,
            lens,
            size: total,
            half_buffer: None,
            half_offsets: HashMap::new(),
            half_by_f32_off: HashMap::new(),
            half_size: 0,
            vmem: Some(va),
            shared_skip_upload: skip_upload,
        })
    }

    /// Byte offset where this arena's private activations begin (`> 0` only when VMM
    /// places shared params in front of activations).
    pub fn act_base(&self) -> usize {
        self.vmem.as_ref().map_or(0, |v| v.act_base)
    }

    pub fn has(&self, id: NodeId) -> bool {
        self.offsets.contains_key(&id)
    }
    pub fn offset(&self, id: NodeId) -> usize {
        self.offsets[&id]
    }
    pub fn len_of(&self, id: NodeId) -> usize {
        self.lens[&id]
    }
    pub fn set_actual_len(&mut self, id: NodeId, bytes: usize) {
        self.lens.insert(id, bytes);
    }

    /// Reserve a slot in the half-precision side-buffer; allocates /
    /// grows the underlying HipBuffer as needed.
    pub fn register_half_param(
        &mut self,
        ctx: &Arc<RocmContext>,
        id: NodeId,
        f32_off: u32,
        n_elems: usize,
        dtype: HalfDtype,
    ) -> usize {
        // Set again: its own place, unless it outgrew it.
        if let Some(&(off, _)) = self.half_offsets.get(&id) {
            let others = self.half_offsets.values().map(|&(o, _)| o);
            let end = others.filter(|&o| o > off).min().unwrap_or(self.half_size);
            if off + n_elems <= end {
                self.half_offsets.insert(id, (off, dtype));
                self.half_by_f32_off.insert(f32_off, (off, dtype));
                return off;
            }
        }
        let off = self.half_size;
        self.half_size += n_elems;
        self.half_offsets.insert(id, (off, dtype));
        self.half_by_f32_off.insert(f32_off, (off, dtype));
        let new_buf = HipBuffer::<u16>::alloc_zeros(&ctx.runtime, self.half_size.max(4))
            .expect("rlx-rocm: half-arena allocation failed");
        // The weights set before this one.
        if let Some(old) = self.half_buffer.as_ref()
            && off > 0
        {
            unsafe {
                (ctx.runtime.hip_memcpy_dtod)(new_buf.ptr, old.ptr, off * 2)
                    .ok()
                    .expect("rlx-rocm: half-arena copy failed");
                // The old buffer is freed below.
                let _ = (ctx.runtime.hip_stream_sync)(ctx.default_stream);
            }
        }
        self.half_buffer = Some(new_buf);
        off
    }

    pub fn is_half(&self, id: NodeId) -> bool {
        self.half_offsets.contains_key(&id)
    }

    pub fn half_off(&self, id: NodeId) -> Option<(usize, HalfDtype)> {
        self.half_offsets.get(&id).copied()
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        let arena_ptr_addr = self.buffer.ptr as usize;
        crate::gguf_gpu::remove_lmhead_q4_cache(arena_ptr_addr);
        let buffer = unsafe { ManuallyDrop::take(&mut self.buffer) };
        if self.vmem.is_some() {
            // VMM-backed: `buffer` is a non-owning view over `self.vmem`'s VA mapping;
            // forget `HipBuffer` so `hipFree` is never called, then `self.vmem` drops and
            // unmaps + frees the VA range while shared physical blocks survive in `SharedParamRegion`.
            std::mem::forget(buffer);
        } else {
            drop(buffer);
        }
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;
    use rlx_ir::op::Activation;
    use rlx_ir::{DType, Graph, Op, Shape};

    /// A chain of `n` elementwise steps — the shape where reuse pays, because
    /// each intermediate dies the moment the next one is produced.
    fn chain(n: usize, elems: usize) -> Graph {
        let mut g = Graph::new("chain");
        let shape = Shape::new(&[elems], DType::F32);
        let mut cur = g.input("x", shape.clone());
        for _ in 0..n {
            cur = g.add_node(Op::Activation(Activation::Relu), vec![cur], shape.clone());
        }
        g.set_outputs(vec![cur]);
        g
    }

    /// Every node's live interval, in schedule positions, following aliases to
    /// the tensor that owns the storage.
    fn live_ranges(g: &Graph, plan: &MemoryPlan) -> Vec<(NodeId, usize, usize)> {
        let pos: HashMap<NodeId, usize> = plan
            .schedule
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect();
        let mut out = Vec::new();
        for (i, id) in plan.schedule.iter().enumerate() {
            let mut last = i;
            for (j, other) in plan.schedule.iter().enumerate() {
                if g.node(*other).inputs.contains(id) {
                    last = last.max(j);
                }
            }
            if g.outputs.contains(id) {
                last = plan.schedule.len();
            }
            let _ = &pos;
            out.push((*id, i, last));
        }
        out
    }

    #[test]
    fn no_two_simultaneously_live_tensors_share_storage() {
        // The invariant the whole change rests on. Checked against the plan
        // rather than against a size, because a plan that merely looks smaller
        // is exactly what a broken allocator also produces.
        let g = chain(40, 4096);
        let plan = plan_f32_uniform(&g, 16);
        let ranges = live_ranges(&g, &plan);
        for (a, a0, a1) in &ranges {
            for (b, b0, b1) in &ranges {
                if a >= b || a0.max(b0) > a1.min(b1) {
                    continue; // same node, or lives do not overlap
                }
                let (sa, sb) = (&plan.assignments[a], &plan.assignments[b]);
                let overlap = sa.offset < sb.offset + sb.size && sb.offset < sa.offset + sa.size;
                assert!(
                    !overlap,
                    "{a:?} at {}+{} overlaps live {b:?} at {}+{}",
                    sa.offset, sa.size, sb.offset, sb.size
                );
            }
        }
    }

    #[test]
    fn a_long_chain_no_longer_costs_one_slot_per_step() {
        // 6.28 GB against rlx-cuda's 2.79 GB on the same SynthMorph graph was
        // this, and this backend rejects anything past 4 GiB outright.
        let g = chain(64, 65_536);
        let reused = plan_f32_uniform(&g, 16).arena_size;
        let every = g.nodes().len() * 65_536 * 4;
        assert!(
            reused < every / 8,
            "reuse gave {reused} against {every} for a slot per tensor"
        );
    }

    #[test]
    fn a_parameter_slot_is_never_handed_to_anything_else() {
        // The hazard that motivates `pinned`. A parameter is uploaded once and
        // read on every run, so recycling its storage after its last read
        // inside one run is correct for that run and returns garbage on the
        // next — the worst shape a bug can take, because the first result
        // looks right.
        let mut g = Graph::new("weighted");
        let f = DType::F32;
        let shape = Shape::new(&[64, 64], f);
        let x = g.input("x", shape.clone());
        let w = g.param("w", shape.clone());
        // The parameter is read once, near the start, then never again.
        let mut cur = g.add_node(Op::MatMul, vec![x, w], shape.clone());
        for _ in 0..24 {
            cur = g.add_node(Op::Activation(Activation::Relu), vec![cur], shape.clone());
        }
        g.set_outputs(vec![cur]);

        let plan = plan_f32_uniform(&g, 16);
        let p = &plan.assignments[&w];
        for node in g.nodes() {
            if node.id == w {
                continue;
            }
            let s = &plan.assignments[&node.id];
            assert!(
                !(s.offset < p.offset + p.size && p.offset < s.offset + s.size),
                "{:?} was given storage inside the parameter's slot",
                node.id
            );
        }
    }

    #[test]
    fn a_parameter_never_lands_inside_a_recycled_slot() {
        // The bug this cost a bisection to find. Pinning kept parameters off
        // the free list but did not stop them TAKING a recycled slot — and a
        // recycled slot is one an earlier node overwrites on every run. A
        // LeakyReLU's slope parameter landed inside the convolution's output,
        // so the slope was silently replaced by activation data: positives came
        // out exactly right and negatives were scaled by garbage.
        let mut g = Graph::new("late_param");
        let f = DType::F32;
        let big = Shape::new(&[128, 128], f);
        let x = g.input("x", big.clone());
        let w = g.param("w", big.clone());
        let mut cur = g.add_node(Op::MatMul, vec![x, w], big.clone());
        // Something large dies here, freeing a slot...
        for _ in 0..6 {
            cur = g.add_node(Op::Activation(Activation::Relu), vec![cur], big.clone());
        }
        // ...and only now is this tiny parameter introduced.
        let slope = g.param("slope", Shape::new(&[1], f));
        let out = g.add_node(Op::Binary(rlx_ir::op::BinaryOp::Mul), vec![cur, slope], big);
        g.set_outputs(vec![out]);

        let plan = plan_f32_uniform(&g, 16);
        let sp = &plan.assignments[&slope];
        for node in g.nodes() {
            if node.id == slope || matches!(node.op, Op::Param { .. } | Op::Input { .. }) {
                continue;
            }
            let s = &plan.assignments[&node.id];
            assert!(
                !(s.offset < sp.offset + sp.size && sp.offset < s.offset + s.size),
                "{:?} writes over the slope parameter at {}+{}",
                node.id,
                sp.offset,
                sp.size
            );
        }
    }

    #[test]
    fn an_output_slot_is_not_recycled_after_it_is_written() {
        // Reusing a dead intermediate's storage *for* the output is fine and
        // expected. What must not happen is the reverse: the output's storage
        // being handed to something else, since the host reads it after the
        // run has finished.
        let g = chain(20, 1024);
        let plan = plan_f32_uniform(&g, 16);
        let out = g.outputs[0];
        let o = &plan.assignments[&out];
        let written_at = plan.schedule.iter().position(|id| *id == out).unwrap();
        for (step, id) in plan.schedule.iter().enumerate() {
            if step <= written_at || *id == out {
                continue;
            }
            let s = &plan.assignments[id];
            assert!(
                !(s.offset < o.offset + o.size && o.offset < s.offset + s.size),
                "{id:?}, written after the output, overlaps it"
            );
        }
    }

    #[test]
    fn the_escape_hatch_restores_a_slot_per_tensor() {
        let g = chain(16, 4096);
        let with = plan_f32_uniform_with(&g, 16, true).arena_size;
        let without = plan_f32_uniform_with(&g, 16, false).arena_size;
        assert!(
            without > with,
            "no-reuse {without} should exceed reuse {with}"
        );
    }

    #[test]
    fn every_scheduled_node_still_gets_a_slot() {
        // Aliases resolve after their root is placed; a missed one would panic
        // later in `Arena::offset`, far from the cause.
        let mut g = Graph::new("views");
        let shape = Shape::new(&[32, 32], DType::F32);
        let x = g.input("x", shape.clone());
        let a = g.add_node(Op::Activation(Activation::Relu), vec![x], shape.clone());
        let r = g.add_node(
            Op::Reshape {
                new_shape: vec![1024],
            },
            vec![a],
            Shape::new(&[1024], DType::F32),
        );
        let r2 = g.add_node(
            Op::Reshape {
                new_shape: vec![32, 32],
            },
            vec![r],
            shape.clone(),
        );
        let out = g.add_node(Op::Activation(Activation::Relu), vec![r2], shape);
        g.set_outputs(vec![out]);
        let plan = plan_f32_uniform(&g, 16);
        for id in &plan.schedule {
            assert!(plan.assignments.contains_key(id), "{id:?} has no slot");
        }
        // A reshape chain must land on the storage it aliases, not a copy.
        assert_eq!(plan.assignments[&r].offset, plan.assignments[&a].offset);
        assert_eq!(plan.assignments[&r2].offset, plan.assignments[&a].offset);
    }

    #[test]
    fn fused_moe_w13_inputs_stay_live_until_softcap_swiglu() {
        let mut g = Graph::new("w13_situ_liveness");
        let x_in = g.input("x_in", Shape::new(&[64, 64], DType::F32));
        let x = g.add_node(
            Op::Activation(Activation::Relu),
            vec![x_in],
            Shape::new(&[64, 64], DType::F32),
        );
        let w = g.add_node(
            Op::Param {
                name: "w13".into(),
            },
            vec![],
            Shape::new(&[64 * 128], DType::U8),
        );
        let idx = g.add_node(
            Op::Param {
                name: "idx".into(),
            },
            vec![],
            Shape::new(&[64], DType::F32),
        );
        let w13 = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: rlx_ir::quant::QuantScheme::GgufNVFP4,
            },
            vec![x, w, idx],
            Shape::new(&[64, 128], DType::F32),
        );
        let sc = g.add_node(
            Op::Custom {
                name: "ink2.softcap_swiglu".into(),
                num_inputs: 1,
                attrs: vec![],
            },
            vec![w13],
            Shape::new(&[64, 64], DType::F32),
        );
        let out = g.add_node(
            Op::Activation(Activation::Relu),
            vec![sc],
            Shape::new(&[64, 64], DType::F32),
        );
        g.set_outputs(vec![out]);
        let plan = plan_f32_uniform(&g, 16);
        let xs = &plan.assignments[&x];
        let ss = &plan.assignments[&sc];
        assert!(
            !(ss.offset < xs.offset + xs.size && xs.offset < ss.offset + ss.size),
            "softcap_swiglu ({}..{}) must not overwrite w13 input x ({}..{})",
            ss.offset,
            ss.offset + ss.size,
            xs.offset,
            xs.offset + xs.size,
        );
    }
}

#[cfg(test)]
mod u64_hoist_tests {
    use super::*;
    use rlx_ir::{Dim, Shape, quant::QuantScheme};

    fn f32_shape(a: usize, b: usize) -> Shape {
        Shape::from_dims(&[Dim::Static(a), Dim::Static(b)], DType::F32)
    }

    #[test]
    fn gguf_weight_params_filters_u64_readers_and_views() {
        let mut g = Graph::new("u64_hoist");
        let x = g.input("x", f32_shape(1, 64));
        let w_gguf = g.add_node(
            Op::Param {
                name: "w_gguf".into(),
            },
            vec![],
            f32_shape(64, 64),
        );
        let w_sg = g.add_node(Op::StopGradient, vec![w_gguf], f32_shape(64, 64));
        let y_gguf = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![x, w_sg],
            f32_shape(1, 64),
        );
        let w_f32 = g.add_node(
            Op::Param {
                name: "w_f32".into(),
            },
            vec![],
            f32_shape(64, 64),
        );
        let y_f32 = g.add_node(Op::MatMul, vec![y_gguf, w_f32], f32_shape(1, 64));
        let w_small = g.add_node(
            Op::Param {
                name: "w_small".into(),
            },
            vec![],
            f32_shape(8, 8),
        );
        let _y_small = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![y_f32, w_small],
            f32_shape(1, 64),
        );

        let hoisted = gguf_weight_params(&g, 4096);
        assert!(hoisted.contains(&w_gguf));
        assert!(!hoisted.contains(&w_f32));
        assert!(!hoisted.contains(&w_small));

        let mut plan = plan_f32_uniform_excluding(&g, 16, &hoisted);
        let low_end = plan.arena_size;
        assert!(!plan.assignments.contains_key(&w_gguf));
        assert!(!plan.assignments.contains_key(&w_sg));
        place_gguf_params_high(&mut plan, &g, &hoisted, 16);
        assert_eq!(plan.assignments[&w_gguf].offset, low_end);
        assert_eq!(plan.assignments[&w_sg].offset, plan.assignments[&w_gguf].offset);
        assert_eq!(plan.assignments[&w_sg].size, plan.assignments[&w_gguf].size);
    }

    #[test]
    fn u32_reach_ok_allows_hoisted_past_16gib_and_rejects_unhoisted() {
        let mut g = Graph::new("u32_reach");
        let w_hi = g.add_node(
            Op::Param {
                name: "w_hi".into(),
            },
            vec![],
            f32_shape(64, 64),
        );
        let w_lo = g.add_node(
            Op::Param {
                name: "w_lo".into(),
            },
            vec![],
            f32_shape(64, 64),
        );
        let over_16gib = (u32::MAX as usize + 8) * 4;
        let mut plan = MemoryPlan {
            arena_size: over_16gib,
            assignments: HashMap::new(),
            schedule: vec![],
        };
        plan.assignments.insert(
            w_lo,
            BufferSlot {
                offset: 0,
                size: 16384,
            },
        );

        let hi: HashSet<NodeId> = [w_hi].into_iter().collect();
        place_gguf_params_high(&mut plan, &g, &hi, 16);
        let hi_slot = plan.assignments[&w_hi].clone();
        assert!(hi_slot.offset >= over_16gib);
        assert!(u32_reach_ok(&plan, &g, &hi).is_ok());

        let empty = HashSet::new();
        assert_eq!(
            u32_reach_ok(&plan, &g, &empty),
            Err((
                w_hi,
                hi_slot.offset,
                hi_slot.offset + hi_slot.size,
                hi_slot.size
            ))
        );
    }
}
