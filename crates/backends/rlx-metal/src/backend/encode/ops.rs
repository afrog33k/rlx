// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Kernel encode helpers extracted from `backend/mod.rs` for navigability.

#![allow(unused_imports)]
#![allow(dead_code)]
#![allow(clippy::too_many_arguments)]

use rlx_ir::{Graph, NodeId, Op};
use std::collections::{HashMap, HashSet};

use crate::device::metal_device;
use crate::kernels::kernels;

/// Largest `m·k·n` across every `Op::MatMul` and `Op::FusedMatMulBiasAct`
/// in the graph. Used by the MPSGraph adaptive-dispatch heuristic to
/// decide whether the per-call overhead is worth eating for this
/// workload.
pub(crate) fn max_matmul_flops_in(graph: &Graph) -> u64 {
    let mut best: u64 = 0;
    for node in graph.nodes() {
        let flops = match &node.op {
            Op::MatMul | Op::FusedMatMulBiasAct { .. } => {
                let out_shape = &node.shape;
                let n_dim = match out_shape.dim(out_shape.rank().saturating_sub(1)) {
                    d if d.is_static() => d.unwrap_static(),
                    _ => continue,
                };
                let out_total: usize = match out_shape.num_elements() {
                    Some(v) => v,
                    None => continue,
                };
                let m_dim = out_total / n_dim.max(1);
                let a_shape = &graph.node(node.inputs[0]).shape;
                let a_total: usize = match a_shape.num_elements() {
                    Some(v) => v,
                    None => continue,
                };
                let k_dim = a_total / m_dim.max(1);
                (m_dim as u64) * (k_dim as u64) * (n_dim as u64)
            }
            // Conv (forward + gradients) is the bulk of a CNN's compute but was
            // invisible here — so a conv-heavy graph looked "tiny" (matmul-only)
            // and the adaptive dispatch skipped its own MPSGraph plan, losing the
            // ~2.6× fusion win. Count conv as out_elems × per-output MACs
            // (C_in/g·kH·kW = weight elems / C_out); the gradients are the same
            // order, so the forward conv alone is enough to cross the threshold.
            Op::Conv { .. } | Op::Conv2dBackwardInput { .. } | Op::Conv2dBackwardWeight { .. } => {
                let out_total: usize = match node.shape.num_elements() {
                    Some(v) => v,
                    None => continue,
                };
                // weight is input[1] for Conv / BackwardInput, input shapes vary
                // for BackwardWeight (output IS the weight) — use the largest
                // input's per-element fan to stay an order-of-magnitude estimate.
                let w_id = *node.inputs.last().unwrap_or(&node.inputs[0]);
                let w_shape = &graph.node(w_id).shape;
                let w_total: usize = match w_shape.num_elements() {
                    Some(v) => v,
                    None => continue,
                };
                let c_out = match w_shape.dim(0) {
                    d if d.is_static() => d.unwrap_static().max(1),
                    _ => 1,
                };
                (out_total as u64) * (w_total as u64 / c_out as u64).max(1)
            }
            _ => continue,
        };
        if flops > best {
            best = flops;
        }
    }
    best
}

pub(crate) fn gguf_dequant_dims_for_param(
    graph: &Graph,
    param_id: NodeId,
) -> Option<(usize, usize, rlx_ir::quant::QuantScheme)> {
    for node in graph.nodes() {
        if let Op::DequantMatMul { scheme } = &node.op
            && node.inputs.get(1) == Some(&param_id)
        {
            let n = node
                .shape
                .dim(node.shape.rank().saturating_sub(1))
                .unwrap_static();
            let out_total = node.shape.num_elements()?;
            let m = out_total / n.max(1);
            let a_total = graph.node(node.inputs[0]).shape.num_elements()?;
            let k = a_total / m.max(1);
            return Some((k, n, *scheme));
        }
    }
    None
}

pub(crate) fn transpose_nk_to_kn_bytes(dequant: &[f32], n: usize, k: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(k * n * 4);
    for p in 0..k {
        for j in 0..n {
            out.extend_from_slice(&dequant[j * k + p].to_le_bytes());
        }
    }
    out
}

// ── Host-side shape-aware broadcast (Apple Silicon unified memory) ──

/// Compute the in-buffer element count implied by a broadcast-stride
/// vector. A stride of 0 means "size 1" along that output axis (we
/// don't read past element 0 of that axis); a non-zero stride means
/// the axis size matches `out_dims[axis]`.
pub(crate) fn inferred_input_len(strides: &[u32], out_dims: &[u32]) -> usize {
    let mut acc: usize = 1;
    for d in 0..out_dims.len() {
        if strides[d] != 0 {
            acc *= out_dims[d] as usize;
        }
    }
    acc
}

/// Generic host-side binary broadcast. Walks the output index space,
/// decomposes into per-axis coords, and reads via the provided
/// broadcast strides (0 ⇒ replicate along that axis). Correctness-first
/// implementation — a proper MSL kernel would be a follow-on.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn binary_broadcast_host<T>(
    lhs: *const T,
    lhs_len: usize,
    rhs: *const T,
    rhs_len: usize,
    dst: *mut T,
    out_len: usize,
    rank: usize,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
    op: rlx_ir::op::BinaryOp,
) where
    T: Copy
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + std::ops::Mul<Output = T>
        + std::ops::Div<Output = T>
        + PartialOrd,
{
    use rlx_ir::op::BinaryOp;
    let l = unsafe { std::slice::from_raw_parts(lhs, lhs_len) };
    let r = unsafe { std::slice::from_raw_parts(rhs, rhs_len) };
    let o = unsafe { std::slice::from_raw_parts_mut(dst, out_len) };
    for i in 0..out_len {
        // Decompose flat output index into per-axis coords.
        let mut rem = i;
        let mut li: usize = 0;
        let mut ri: usize = 0;
        for ax in (0..rank).rev() {
            let sz = out_dims[ax] as usize;
            let coord = rem % sz;
            rem /= sz;
            li += coord * lhs_strides[ax] as usize;
            ri += coord * rhs_strides[ax] as usize;
        }
        let lv = l[li];
        let rv = r[ri];
        o[i] = match op {
            BinaryOp::Add => lv + rv,
            BinaryOp::Sub => lv - rv,
            BinaryOp::Mul => lv * rv,
            BinaryOp::Div => lv / rv,
            BinaryOp::Max => {
                if lv >= rv {
                    lv
                } else {
                    rv
                }
            }
            BinaryOp::Min => {
                if lv <= rv {
                    lv
                } else {
                    rv
                }
            }
            BinaryOp::Pow
            | BinaryOp::Mod
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::Atan2 => {
                // Not expressible at the generic `T` trait level here; these
                // ops run on the standalone binary kernel path instead.
                panic!("BinaryBroadcast {op:?} not implemented in host path");
            }
        };
    }
}

pub(crate) fn widen_input_bytes_to_f32(data: &[u8], dt: rlx_ir::DType) -> Vec<f32> {
    use rlx_ir::DType;
    match dt {
        // `data` is caller-supplied host bytes with no alignment guarantee
        // (a subslice or an mmap'd tensor at an odd offset is 1-aligned), so
        // decode through `rlx_ir::bytes` rather than reinterpreting blind.
        // `half::f16`/`bf16` are `repr(transparent)` over `u16`, so decoding
        // the bits keeps the aligned fast path zero-copy.
        DType::F32 => rlx_ir::bytes::decode_le_vec::<f32>(data),
        DType::F16 => rlx_ir::bytes::decode_le::<u16>(data)
            .iter()
            .map(|&b| half::f16::from_bits(b).to_f32())
            .collect(),
        DType::BF16 => rlx_ir::bytes::decode_le::<u16>(data)
            .iter()
            .map(|&b| half::bf16::from_bits(b).to_f32())
            .collect(),
        // Integer/bool inputs widen to f32 — `widen_integer_activations_to_f32`
        // rewrites their arena slots to F32, so this matches the graph dtype.
        DType::I64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c) as f32)
            .collect(),
        DType::I32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as f32)
            .collect(),
        DType::U32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c) as f32)
            .collect(),
        DType::Bool => data.iter().map(|&b| b as f32).collect(),
        other => panic!(
            "rlx-metal widen_input_bytes_to_f32: dtype {other:?} unsupported \
             (use direct byte write for F64/U8/I8 dtypes)"
        ),
    }
}

pub(crate) fn encode_cast(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    len: u32,
    src_dt: crate::thunk::HalfFlag,
    dst_dt: crate::thunk::HalfFlag,
) {
    encode_cast_bufs(enc, k, buffer, src, buffer, dst, len, src_dt, dst_dt);
}

pub(crate) fn encode_cast_bufs(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    src_buf: &crate::mtl::Buffer,
    src: usize,
    dst_buf: &crate::mtl::Buffer,
    dst: usize,
    len: u32,
    src_dt: crate::thunk::HalfFlag,
    dst_dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match (src_dt, dst_dt) {
        (HalfFlag::F32, HalfFlag::F16) => &k.cast_f32_to_f16,
        (HalfFlag::F16, HalfFlag::F32) => &k.cast_f16_to_f32,
        (a, b) if a == b => {
            let n = match a {
                HalfFlag::F32 => len,
                HalfFlag::F16 => len.div_ceil(2),
            };
            // `copy_f32` takes (arena, src_byte_off, dst_byte_off, len) — NOT
            // two pre-offset buffers. Binding it the `cast_*` way wrote zeros.
            let p = &k.copy_f32;
            let (so, doff) = (src as u64, dst as u64);
            enc.set_compute_pipeline_state(p);
            enc.set_buffer(0, Some(src_buf), 0);
            enc.set_bytes(1, 8, &so as *const u64 as *const _);
            enc.set_bytes(2, 8, &doff as *const u64 as *const _);
            enc.set_bytes(3, 4, &n as *const u32 as *const _);
            let tg_w = p.thread_execution_width().min(n as u64);
            enc.dispatch_threads(
                crate::mtl::MTLSize {
                    width: n as u64,
                    height: 1,
                    depth: 1,
                },
                crate::mtl::MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        _ => return,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(src_buf), src as u64);
    enc.set_buffer(1, Some(dst_buf), dst as u64);
    enc.set_bytes(2, 4, &len as *const u32 as *const _);
    let tg_w = pipeline.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

// NOTE: the former hand-rolled `cast_host` table lived here. It covered only a
// dozen dtype pairs and `panic!`d on the rest (anything with I8/I16/U8, BF16,
// F64, C64, and several int/bool combos). It was replaced by a direct call to
// rlx-cpu's `exec_cast_generic` (see `backend/encode/mod.rs`, `Thunk::CastHost`),
// which converts ALL 12 dtypes correctly against the unified-memory arena.

pub(crate) fn encode_bias_add(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    data_buf: &crate::mtl::Buffer,
    data_off: usize,
    bias_buf: &crate::mtl::Buffer,
    bias_off: usize,
    m: u32,
    n: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.bias_add,
        HalfFlag::F16 => &k.bias_add_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(data_buf), data_off as u64);
    enc.set_buffer(1, Some(bias_buf), bias_off as u64);
    enc.set_bytes(
        2,
        std::mem::size_of::<u32>() as u64,
        &m as *const u32 as *const _,
    );
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &n as *const u32 as *const _,
    );
    let grid = crate::mtl::MTLSize {
        width: n as u64,
        height: m as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 16.min(n as u64),
        height: 16.min(m as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_fused_binary_activation(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    op: rlx_ir::op::BinaryOp,
    act: rlx_ir::op::Activation,
) {
    use rlx_ir::op::{Activation, BinaryOp};
    let bin_op: u32 = op.opcode();
    let act_op: u32 = match act {
        Activation::Gelu | Activation::GeluApprox => 0,
        Activation::Silu => 1,
        Activation::Relu => 2,
        Activation::Sigmoid => 3,
        Activation::Tanh => 4,
        _ => 255,
    };
    let use_vec4 = len.is_multiple_of(4) && len >= 4;
    if use_vec4 {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.fused_binary_activation4);
        enc.set_buffer(0, Some(buffer), lhs as u64);
        enc.set_buffer(1, Some(buffer), rhs as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 4, &len4 as *const u32 as *const _);
        enc.set_bytes(4, 4, &bin_op as *const u32 as *const _);
        enc.set_bytes(5, 4, &act_op as *const u32 as *const _);
        let tg_w = k
            .fused_binary_activation4
            .thread_execution_width()
            .min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.fused_binary_activation_f32);
    enc.set_buffer(0, Some(buffer), lhs as u64);
    enc.set_buffer(1, Some(buffer), rhs as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    enc.set_bytes(4, 4, &bin_op as *const u32 as *const _);
    enc.set_bytes(5, 4, &act_op as *const u32 as *const _);
    let tg_w = k
        .fused_binary_activation_f32
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_fused_ternary_activation(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs0: usize,
    rhs1: usize,
    dst: usize,
    len: u32,
    op0: rlx_ir::op::BinaryOp,
    op1: rlx_ir::op::BinaryOp,
    act: rlx_ir::op::Activation,
) {
    use rlx_ir::op::{Activation, BinaryOp};
    let bin_op0 = op0.opcode();
    let bin_op1 = op1.opcode();
    let act_op: u32 = match act {
        Activation::Gelu | Activation::GeluApprox => 0,
        Activation::Silu => 1,
        Activation::Relu => 2,
        Activation::Sigmoid => 3,
        Activation::Tanh => 4,
        _ => 255,
    };
    let use_vec4 = len.is_multiple_of(4) && len >= 4;
    if use_vec4 {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.fused_ternary_activation4);
        enc.set_buffer(0, Some(buffer), lhs as u64);
        enc.set_buffer(1, Some(buffer), rhs0 as u64);
        enc.set_buffer(2, Some(buffer), rhs1 as u64);
        enc.set_buffer(3, Some(buffer), dst as u64);
        enc.set_bytes(4, 4, &len4 as *const u32 as *const _);
        enc.set_bytes(5, 4, &bin_op0 as *const u32 as *const _);
        enc.set_bytes(6, 4, &bin_op1 as *const u32 as *const _);
        enc.set_bytes(7, 4, &act_op as *const u32 as *const _);
        let tg_w = k
            .fused_ternary_activation4
            .thread_execution_width()
            .min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.fused_ternary_activation_f32);
    enc.set_buffer(0, Some(buffer), lhs as u64);
    enc.set_buffer(1, Some(buffer), rhs0 as u64);
    enc.set_buffer(2, Some(buffer), rhs1 as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(4, 4, &len as *const u32 as *const _);
    enc.set_bytes(5, 4, &bin_op0 as *const u32 as *const _);
    enc.set_bytes(6, 4, &bin_op1 as *const u32 as *const _);
    enc.set_bytes(7, 4, &act_op as *const u32 as *const _);
    let tg_w = k
        .fused_ternary_activation_f32
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_gelu_approx_out(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    len: u32,
) {
    debug_assert!(
        len.is_multiple_of(4) && len >= 4,
        "gelu_approx_out expects vec4 len"
    );
    let len4 = len / 4;
    enc.set_compute_pipeline_state(&k.gelu_approx_out4);
    enc.set_buffer(0, Some(buffer), 0);
    let src_u = src as u64;
    let dst_u = dst as u64;
    enc.set_bytes(1, 8, &src_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &dst_u as *const u64 as *const _);
    enc.set_bytes(3, 4, &len4 as *const u32 as *const _);
    let tg_w = k.gelu_approx_out4.thread_execution_width().min(len4 as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len4 as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

/// The f32 scalar in-place activation kernel `encode_activation` runs for `act`
/// (its `(device float* data, constant uint& len)` ABI, `len` at buffer 1).
/// `None` = no plain f32 pipeline for that activation, so an out-of-place form
/// of it stays per-op.
///
/// Mirrors `encode_activation`'s `(_, act)` arms; the ICB arm uses it to record
/// a scalar `ActivationOut` as `copy_f32` + this kernel.
pub(crate) fn activation_inplace_f32(
    k: &crate::kernels::Kernels,
    act: rlx_ir::op::Activation,
) -> Option<&crate::kernels::LazyPipeline> {
    use rlx_ir::op::Activation as A;
    Some(match act {
        A::Gelu => &k.gelu_inplace,
        A::GeluApprox => &k.gelu_approx_inplace,
        A::Silu => &k.silu_inplace,
        A::Relu => &k.relu_inplace,
        A::Sigmoid => &k.sigmoid_inplace,
        A::Tanh => &k.tanh_inplace,
        A::Exp => &k.exp_inplace,
        A::Log => &k.log_inplace,
        A::Sqrt => &k.sqrt_inplace,
        A::Rsqrt => &k.rsqrt_inplace,
        A::Neg => &k.neg_inplace,
        A::Abs => &k.abs_inplace,
        A::Sin => &k.sin_inplace,
        A::Cos => &k.cos_inplace,
        A::Tan => &k.tan_inplace,
        A::Atan => &k.atan_inplace,
        A::Recip => &k.rec_inplace,
        A::Round => &k.round_inplace,
        _ => return None,
    })
}

pub(crate) fn encode_activation(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    data_off: usize,
    len: u32,
    act: rlx_ir::op::Activation,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    use rlx_ir::op::Activation;
    if matches!(dt, HalfFlag::F32)
        && len.is_multiple_of(4)
        && len >= 4
        && matches!(act, Activation::Gelu)
    {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.gelu_inplace4);
        enc.set_buffer(0, Some(buffer), 0);
        let off = data_off as u64;
        enc.set_bytes(1, 8, &off as *const u64 as *const _);
        enc.set_bytes(2, 4, &len4 as *const u32 as *const _);
        let tg_w = k.gelu_inplace4.thread_execution_width().min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if matches!(dt, HalfFlag::F32)
        && len.is_multiple_of(4)
        && len >= 4
        && matches!(act, Activation::GeluApprox)
    {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.gelu_approx_inplace4);
        enc.set_buffer(0, Some(buffer), 0);
        let off = data_off as u64;
        enc.set_bytes(1, 8, &off as *const u64 as *const _);
        enc.set_bytes(2, 4, &len4 as *const u32 as *const _);
        let tg_w = k
            .gelu_approx_inplace4
            .thread_execution_width()
            .min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if matches!(dt, HalfFlag::F32)
        && len.is_multiple_of(4)
        && len >= 4
        && matches!(act, Activation::Silu)
    {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.silu_inplace4);
        enc.set_buffer(0, Some(buffer), 0);
        let off = data_off as u64;
        enc.set_bytes(1, 8, &off as *const u64 as *const _);
        enc.set_bytes(2, 4, &len4 as *const u32 as *const _);
        let tg_w = k.silu_inplace4.thread_execution_width().min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    // Full f16 activation coverage — math promotes to f32 then stores half.
    let pipeline = match (dt, act) {
        (HalfFlag::F16, Activation::Gelu) => &k.gelu_inplace_h,
        (HalfFlag::F16, Activation::GeluApprox) => &k.gelu_approx_inplace_h,
        (HalfFlag::F16, Activation::Silu) => &k.silu_inplace_h,
        (HalfFlag::F16, Activation::Relu) => &k.relu_inplace_h,
        (HalfFlag::F16, Activation::Sigmoid) => &k.sigmoid_inplace_h,
        (HalfFlag::F16, Activation::Tanh) => &k.tanh_inplace_h,
        (HalfFlag::F16, Activation::Exp) => &k.exp_inplace_h,
        (HalfFlag::F16, Activation::Log) => &k.log_inplace_h,
        (HalfFlag::F16, Activation::Sqrt) => &k.sqrt_inplace_h,
        (HalfFlag::F16, Activation::Rsqrt) => &k.rsqrt_inplace_h,
        (HalfFlag::F16, Activation::Neg) => &k.neg_inplace_h,
        (HalfFlag::F16, Activation::Abs) => &k.abs_inplace_h,
        (HalfFlag::F16, Activation::Sin) => &k.sin_inplace_h,
        (HalfFlag::F16, Activation::Cos) => &k.cos_inplace_h,
        (HalfFlag::F16, Activation::Tan) => &k.tan_inplace_h,
        (HalfFlag::F16, Activation::Atan) => &k.atan_inplace_h,
        (HalfFlag::F16, Activation::Recip) => &k.rec_inplace_h,
        (HalfFlag::F16, Activation::Round) => &k.round_inplace_h,
        (_, Activation::Gelu) => &k.gelu_inplace,
        (_, Activation::GeluApprox) => &k.gelu_approx_inplace,
        (_, Activation::Silu) => &k.silu_inplace,
        (_, Activation::Relu) => &k.relu_inplace,
        (_, Activation::Sigmoid) => &k.sigmoid_inplace,
        (_, Activation::Tanh) => &k.tanh_inplace,
        (_, Activation::Exp) => &k.exp_inplace,
        (_, Activation::Log) => &k.log_inplace,
        (_, Activation::Sqrt) => &k.sqrt_inplace,
        (_, Activation::Rsqrt) => &k.rsqrt_inplace,
        (_, Activation::Neg) => &k.neg_inplace,
        (_, Activation::Abs) => &k.abs_inplace,
        (_, Activation::Sin) => &k.sin_inplace,
        (_, Activation::Cos) => &k.cos_inplace,
        (_, Activation::Tan) => &k.tan_inplace,
        (_, Activation::Atan) => &k.atan_inplace,
        (_, Activation::Recip) => &k.rec_inplace,
        (_, Activation::Round) => &k.round_inplace,
        // Macro-generated scalar activations: one (f32, f16) pipeline pair per
        // activation, keyed by the activation (see `scalar_activation_kernels!`).
        (
            _,
            Activation::Floor
            | Activation::Ceil
            | Activation::Sign
            | Activation::Softplus
            | Activation::Elu
            | Activation::Erf
            | Activation::HardSwish
            | Activation::HardSigmoid
            | Activation::Mish
            | Activation::Softsign
            | Activation::LogSigmoid,
        ) => {
            let (f32p, f16p) = &k.scalar_acts[&act];
            if matches!(dt, HalfFlag::F16) {
                f16p
            } else {
                f32p
            }
        }
    };
    enc.set_compute_pipeline_state(pipeline);
    // Only the generated GELU kernels take the arena-base ABI. `silu_inplace`
    // is hand-written with a data pointer and `len` at buffer(1) (see
    // `icb_encoded_kernels_keep_their_buffer0_abi`); binding it here as
    // arena + offset made it apply SiLU to the arena's first bytes, with
    // `len` read from the low word of the offset — whenever the length was
    // not a multiple of 4, so the vectorised `silu_inplace4` was skipped.
    if matches!(dt, HalfFlag::F32) && matches!(act, Activation::Gelu | Activation::GeluApprox) {
        // Task #50: arena base + byte offset for activations past 4 GB.
        enc.set_buffer(0, Some(buffer), 0);
        let off = data_off as u64;
        enc.set_bytes(1, 8, &off as *const u64 as *const _);
        enc.set_bytes(
            2,
            std::mem::size_of::<u32>() as u64,
            &len as *const u32 as *const _,
        );
    } else {
        enc.set_buffer(0, Some(buffer), data_off as u64);
        enc.set_bytes(
            1,
            std::mem::size_of::<u32>() as u64,
            &len as *const u32 as *const _,
        );
    }
    let tg_size = pipeline.thread_execution_width().min(len as u64);
    let grid = crate::mtl::MTLSize {
        width: len as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_size,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

thread_local! {
    /// True while the currently-open compute encoder was created with
    /// `MTLDispatchType::Concurrent`. Set by the encoder-open path in
    /// `encode/mod.rs`.
    pub(crate) static CONCURRENT_ENCODER: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Order two dependent dispatches issued *within a single thunk*.
///
/// `concurrent_barrier_set` reasons between thunks, so any encode helper that
/// emits more than one dispatch (e.g. copy-then-activate-in-place) is opaque to
/// it and must order its own internal dependency. On a Serial encoder that
/// ordering is implicit — and `memoryBarrierWithScope:` is only valid on a
/// concurrent encoder — so this is a no-op there.
pub(crate) fn intra_thunk_barrier(enc: &crate::mtl::ComputeCommandEncoderRef) {
    if !CONCURRENT_ENCODER.with(|c| c.get()) {
        return;
    }
    // `RLX_METAL_CONCURRENT_NOBARRIER` means "no hazard barriers at all" — it
    // measures the wall-clock ceiling of full dispatch overlap, and it is also how
    // an intra-thunk barrier is shown to be load-bearing (drop it and the output
    // goes racy). Honour it here too, not only between thunks.
    static NO_BARRIER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *NO_BARRIER.get_or_init(|| rlx_ir::env::flag("RLX_METAL_CONCURRENT_NOBARRIER")) {
        return;
    }
    unsafe {
        use objc::{msg_send, runtime::Object, sel, sel_impl};
        let obj = enc as *const crate::mtl::ComputeCommandEncoderRef as *mut Object;
        let _: () = msg_send![obj, memoryBarrierWithScope: 1u64];
    }
}

pub(crate) fn encode_activation_out(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src_off: usize,
    dst_off: usize,
    len: u32,
    act: rlx_ir::op::Activation,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    use rlx_ir::op::Activation;
    if matches!(dt, HalfFlag::F32)
        && len.is_multiple_of(4)
        && len >= 4
        && matches!(act, Activation::Silu)
    {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.silu_out4);
        enc.set_buffer(0, Some(buffer), 0);
        let src = src_off as u64;
        let dst = dst_off as u64;
        enc.set_bytes(1, 8, &src as *const u64 as *const _);
        enc.set_bytes(2, 8, &dst as *const u64 as *const _);
        enc.set_bytes(3, 4, &len4 as *const u32 as *const _);
        let tg_w = k.silu_out4.thread_execution_width().min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if matches!(act, Activation::GeluApprox) && matches!(dt, HalfFlag::F32) {
        encode_gelu_approx_out(enc, k, buffer, src_off, dst_off, len);
        return;
    }
    // Fallback: copy then in-place (still one schedule node; two dispatches).
    // The in-place activation reads what the copy just wrote — a RAW dependency
    // the between-thunk hazard analysis cannot see, so order it explicitly for
    // concurrent encoders.
    encode_copy(enc, k, buffer, src_off, dst_off, len, dt);
    intra_thunk_barrier(enc);
    encode_activation(enc, k, buffer, dst_off, len, act, dt);
}

pub(crate) fn encode_layer_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    g: usize,
    b: usize,
    dst: usize,
    rows: u32,
    h: u32,
    eps: f32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.layer_norm,
        HalfFlag::F16 => &k.layer_norm_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), g as u64);
    enc.set_buffer(2, Some(buffer), b as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    enc.set_bytes(
        5,
        std::mem::size_of::<f32>() as u64,
        &eps as *const f32 as *const _,
    );
    // One threadgroup per row; reduction requires power-of-2 threadgroup size.
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let grid = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Row-major dense strides for `out_dims`.
pub(crate) fn dense_row_major_strides(out_dims: &[u32], rank: usize) -> Vec<u32> {
    let mut dense = vec![1u32; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        dense[i] = dense[i + 1].saturating_mul(out_dims[i + 1].max(1));
    }
    dense
}

pub(crate) fn broadcast_strides_u32(in_dims: &[u32], out_dims: &[u32]) -> Vec<u32> {
    let r_out = out_dims.len();
    let r_in = in_dims.len();
    let pad = r_out.saturating_sub(r_in);
    let mut strides = vec![0u32; r_out];
    let mut acc: u32 = 1;
    for d in (0..r_out).rev() {
        let in_size = if d < pad { 1 } else { in_dims[d - pad].max(1) };
        if in_size == 1 {
            strides[d] = 0;
        } else {
            strides[d] = acc;
            acc = acc.saturating_mul(in_size);
        }
    }
    strides
}

pub(crate) fn is_scalar_broadcast(strides: &[u32], rank: usize) -> bool {
    rank == 0 || (strides.len() >= rank && strides[..rank].iter().all(|&s| s == 0))
}

pub(crate) fn is_row_vector_broadcast(strides: &[u32], rank: usize, out_dims: &[u32]) -> bool {
    if rank < 2 || strides.len() < rank || strides[rank - 1] != 0 {
        return false;
    }
    let mut in_dims = Vec::with_capacity(rank);
    for i in 0..rank - 1 {
        in_dims.push(out_dims[i]);
    }
    in_dims.push(1);
    let expected = broadcast_strides_u32(&in_dims, out_dims);
    strides[..rank] == expected[..rank]
}

/// `Some(rhs_is_scalar)` when one side is dense and the other is a scalar broadcast.
pub(crate) fn detect_scalar_broadcast(
    rank: u32,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
) -> Option<bool> {
    let rank = rank as usize;
    if out_dims.len() < rank {
        return None;
    }
    let dense = dense_row_major_strides(out_dims, rank);
    if lhs_strides.len() >= rank
        && rhs_strides.len() >= rank
        && lhs_strides[..rank] == dense[..]
        && is_scalar_broadcast(rhs_strides, rank)
    {
        return Some(true);
    }
    if rhs_strides.len() >= rank
        && lhs_strides.len() >= rank
        && rhs_strides[..rank] == dense[..]
        && is_scalar_broadcast(lhs_strides, rank)
    {
        return Some(false);
    }
    None
}

/// `Some((rows, cols, rhs_is_broadcast))` when one operand is dense row-major and the other
/// is a last-axis vector broadcast over all leading dimensions (`stride 0` on outer axes).
pub(crate) fn detect_last_axis_col_broadcast(
    rank: u32,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
) -> Option<(u32, u32, bool)> {
    let rank = rank as usize;
    if rank < 2 || out_dims.len() < rank {
        return None;
    }
    let cols = out_dims[rank - 1];
    if cols == 0 {
        return None;
    }
    let mut rows_u64 = 1u64;
    for &d in &out_dims[..rank - 1] {
        rows_u64 = rows_u64.saturating_mul(d.max(1) as u64);
    }
    if rows_u64 == 0 || rows_u64 > u32::MAX as u64 {
        return None;
    }
    let rows = rows_u64 as u32;

    let dense = dense_row_major_strides(out_dims, rank);

    let rhs_is_vec = |strides: &[u32]| -> bool {
        strides.len() >= rank
            && strides[rank - 1] == 1
            && strides[..rank - 1].iter().all(|&s| s == 0)
    };

    if lhs_strides.len() >= rank
        && rhs_strides.len() >= rank
        && lhs_strides[..rank] == dense[..]
        && rhs_is_vec(rhs_strides)
    {
        return Some((rows, cols, true));
    }
    if rhs_strides.len() >= rank
        && lhs_strides.len() >= rank
        && rhs_strides[..rank] == dense[..]
        && rhs_is_vec(lhs_strides)
    {
        return Some((rows, cols, false));
    }
    None
}

/// `Some((rows, cols, rhs_is_broadcast))` for `[…, cols] op […, 1]` row-vector broadcast.
pub(crate) fn detect_last_axis_row_broadcast(
    rank: u32,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
) -> Option<(u32, u32, bool)> {
    let rank = rank as usize;
    if rank < 2 || out_dims.len() < rank {
        return None;
    }
    let cols = out_dims[rank - 1];
    if cols == 0 {
        return None;
    }
    let mut rows_u64 = 1u64;
    for &d in &out_dims[..rank - 1] {
        rows_u64 = rows_u64.saturating_mul(d.max(1) as u64);
    }
    if rows_u64 == 0 || rows_u64 > u32::MAX as u64 {
        return None;
    }
    let rows = rows_u64 as u32;
    let dense = dense_row_major_strides(out_dims, rank);

    if lhs_strides.len() >= rank
        && rhs_strides.len() >= rank
        && lhs_strides[..rank] == dense[..]
        && is_row_vector_broadcast(rhs_strides, rank, out_dims)
    {
        return Some((rows, cols, true));
    }
    if rhs_strides.len() >= rank
        && lhs_strides.len() >= rank
        && rhs_strides[..rank] == dense[..]
        && is_row_vector_broadcast(lhs_strides, rank, out_dims)
    {
        return Some((rows, cols, false));
    }
    None
}

/// Exactly one broadcast axis (e.g. `[B, T, H] op [B, 1, H]`).
pub(crate) fn detect_single_axis_broadcast(
    rank: u32,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
) -> Option<(u32, u32, u32, bool)> {
    let rank = rank as usize;
    if rank < 2 || out_dims.len() < rank {
        return None;
    }
    let dense = dense_row_major_strides(out_dims, rank);

    let try_side = |strides: &[u32], other: &[u32]| -> Option<(u32, u32, u32)> {
        if strides.len() < rank || other.len() < rank || other[..rank] != dense[..rank] {
            return None;
        }
        let zero_axes: Vec<usize> = (0..rank).filter(|&i| strides[i] == 0).collect();
        if zero_axes.len() != 1 {
            return None;
        }
        let ba = zero_axes[0];
        let mut in_dims = out_dims[..rank].to_vec();
        in_dims[ba] = 1;
        let expected = broadcast_strides_u32(&in_dims, out_dims);
        if strides[..rank] != expected[..rank] {
            return None;
        }
        let mut pre_u64 = 1u64;
        for &d in &out_dims[..ba] {
            pre_u64 = pre_u64.saturating_mul(d.max(1) as u64);
        }
        let mid = out_dims[ba];
        let mut post_u64 = 1u64;
        for &d in &out_dims[ba + 1..] {
            post_u64 = post_u64.saturating_mul(d.max(1) as u64);
        }
        let rows_u64 = pre_u64.saturating_mul(mid.max(1) as u64);
        if rows_u64 == 0
            || post_u64 == 0
            || rows_u64 > u32::MAX as u64
            || post_u64 > u32::MAX as u64
        {
            return None;
        }
        Some((rows_u64 as u32, post_u64 as u32, mid))
    };

    if let Some((rows, cols, mid)) = try_side(rhs_strides, lhs_strides) {
        return Some((rows, cols, mid, true));
    }
    if let Some((rows, cols, mid)) = try_side(lhs_strides, rhs_strides) {
        return Some((rows, cols, mid, false));
    }
    None
}

/// Which `binary_broadcast_*` kernel a thunk runs, from the thunk's own shape.
///
/// Both encoders take this branch list and only differ in how they hand the
/// command to Metal: the per-op path binds with `set_buffer`/`set_bytes` on a
/// live encoder, the ICB arm with `set_kernel_buffer` and the segment's
/// constants slice. Keeping the *choice* here is what stops the two from
/// disagreeing about which kernel/grid a shape gets — the same reason
/// `gate_down_pipe` is shared.
///
/// `Sub`/`Div`/`Pow` are not commutative, and every fast path swaps operands
/// when the *lhs* is the broadcast side (the kernels compute `a OP b` with
/// `a = rhs`), so a swapping fast path is taken only when no swap happens or
/// the op is commutative; otherwise the order-preserving `Rank2`/`General`
/// kernels run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BroadcastPlan {
    /// `binary_broadcast_rhs_scalar[_4]`: three arena views + `len` + `op`.
    Scalar { rhs_is_broadcast: bool },
    /// `binary_broadcast_rhs_col[_4]`: three arena views + `rows`/`cols`/`op`.
    Col {
        rows: u32,
        cols: u32,
        rhs_is_broadcast: bool,
    },
    /// `binary_broadcast_rhs_row[_4]`.
    Row {
        rows: u32,
        cols: u32,
        rhs_is_broadcast: bool,
    },
    /// `binary_broadcast_1ax[_f32|4]`: one mid axis broadcast.
    OneAxis {
        rows: u32,
        cols: u32,
        mid: u32,
        rhs_is_broadcast: bool,
    },
    /// `binary_broadcast_rank2[_f32|4]`: explicit two-axis strides.
    Rank2 {
        dim0: u32,
        dim1: u32,
        lhs0: u32,
        lhs1: u32,
        rhs0: u32,
        rhs1: u32,
    },
    /// `binary_broadcast_f32`: `rank`/dims/strides in the command's constants.
    General,
}

/// The kernel `encode_binary_broadcast` (per op) and the ICB arm both run.
/// `out_dims`/`lhs_strides`/`rhs_strides` are the thunk's own vectors.
pub(crate) fn broadcast_plan(
    rank: u32,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
    op: rlx_ir::op::BinaryOp,
) -> BroadcastPlan {
    use rlx_ir::op::BinaryOp;
    let commutative = matches!(
        op,
        BinaryOp::Add | BinaryOp::Mul | BinaryOp::Max | BinaryOp::Min
    );
    if let Some(rhs_is_broadcast) =
        detect_scalar_broadcast(rank, out_dims, lhs_strides, rhs_strides)
            .filter(|&rhs_is_broadcast| rhs_is_broadcast || commutative)
    {
        return BroadcastPlan::Scalar { rhs_is_broadcast };
    }
    if let Some((rows, cols, rhs_is_broadcast)) =
        detect_last_axis_col_broadcast(rank, out_dims, lhs_strides, rhs_strides)
            .filter(|&(_, _, rhs_is_broadcast)| rhs_is_broadcast || commutative)
    {
        return BroadcastPlan::Col {
            rows,
            cols,
            rhs_is_broadcast,
        };
    }
    if let Some((rows, cols, rhs_is_broadcast)) =
        detect_last_axis_row_broadcast(rank, out_dims, lhs_strides, rhs_strides)
            .filter(|&(_, _, rhs_is_broadcast)| rhs_is_broadcast || commutative)
    {
        return BroadcastPlan::Row {
            rows,
            cols,
            rhs_is_broadcast,
        };
    }
    if let Some((rows, cols, mid, rhs_is_broadcast)) =
        detect_single_axis_broadcast(rank, out_dims, lhs_strides, rhs_strides)
            .filter(|&(_, _, _, rhs_is_broadcast)| rhs_is_broadcast || commutative)
    {
        return BroadcastPlan::OneAxis {
            rows,
            cols,
            mid,
            rhs_is_broadcast,
        };
    }
    if rank == 2 && out_dims.len() >= 2 && lhs_strides.len() >= 2 && rhs_strides.len() >= 2 {
        return BroadcastPlan::Rank2 {
            dim0: out_dims[0],
            dim1: out_dims[1],
            lhs0: lhs_strides[0],
            lhs1: lhs_strides[1],
            rhs0: rhs_strides[0],
            rhs1: rhs_strides[1],
        };
    }
    BroadcastPlan::General
}

/// Order-preserving fallback: `rank`, the output dims and both strides tables
/// travel in the command's constants, so any shape and either operand order
/// runs without a swap. Used for rank ≥ 3 broadcasts and for the
/// non-commutative ops whose *lhs* is the broadcast side.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_binary_broadcast_general(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    rank: u32,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
    op: u32,
) {
    enc.set_compute_pipeline_state(&k.binary_broadcast_f32);
    enc.set_buffer(0, Some(buffer), lhs as u64);
    enc.set_buffer(1, Some(buffer), rhs as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    enc.set_bytes(4, 4, &rank as *const u32 as *const _);
    enc.set_bytes(
        5,
        (out_dims.len() * 4) as u64,
        out_dims.as_ptr() as *const _,
    );
    enc.set_bytes(
        6,
        (lhs_strides.len() * 4) as u64,
        lhs_strides.as_ptr() as *const _,
    );
    enc.set_bytes(
        7,
        (rhs_strides.len() * 4) as u64,
        rhs_strides.as_ptr() as *const _,
    );
    enc.set_bytes(8, 4, &op as *const u32 as *const _);
    let total = len as u64;
    let tg_w = k.binary_broadcast_f32.thread_execution_width().min(total);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: total,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_binary_broadcast_1ax(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    mid: u32,
    op: u32,
    rhs_is_broadcast: bool,
    half: bool,
) {
    let (a, b) = if rhs_is_broadcast {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let use_vec4 = !half && cols.is_multiple_of(4) && cols >= 4;
    if use_vec4 {
        let cols4 = cols / 4;
        enc.set_compute_pipeline_state(&k.binary_broadcast_1ax4);
        enc.set_buffer(0, Some(buffer), a as u64);
        enc.set_buffer(1, Some(buffer), b as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 4, &rows as *const u32 as *const _);
        enc.set_bytes(4, 4, &cols4 as *const u32 as *const _);
        enc.set_bytes(5, 4, &mid as *const u32 as *const _);
        enc.set_bytes(6, 4, &op as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: cols4 as u64,
            height: rows as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 64.min(cols4 as u64),
            height: 4.min(rows as u64),
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
        return;
    }
    enc.set_compute_pipeline_state(if half {
        &k.binary_broadcast_1ax_h
    } else {
        &k.binary_broadcast_1ax_f32
    });
    enc.set_buffer(0, Some(buffer), a as u64);
    enc.set_buffer(1, Some(buffer), b as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &rows as *const u32 as *const _);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    enc.set_bytes(5, 4, &mid as *const u32 as *const _);
    enc.set_bytes(6, 4, &op as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: cols as u64,
        height: rows as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32.min(cols as u64),
        height: 8.min(rows as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_binary_broadcast_rhs_scalar(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    op: u32,
    rhs_is_scalar: bool,
) {
    let (a, b) = if rhs_is_scalar {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let use_vec4 = len.is_multiple_of(4) && len >= 4;
    if use_vec4 {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_scalar4);
        enc.set_buffer(0, Some(buffer), 0);
        let a_u = a as u64;
        let b_u = b as u64;
        let d_u = dst as u64;
        enc.set_bytes(1, 8, &a_u as *const u64 as *const _);
        enc.set_bytes(2, 8, &b_u as *const u64 as *const _);
        enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
        enc.set_bytes(4, 4, &len4 as *const u32 as *const _);
        enc.set_bytes(5, 4, &op as *const u32 as *const _);
        let tg_w = k
            .binary_broadcast_rhs_scalar4
            .thread_execution_width()
            .min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_scalar_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let a_u = a as u64;
    let b_u = b as u64;
    let d_u = dst as u64;
    enc.set_bytes(1, 8, &a_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &b_u as *const u64 as *const _);
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    enc.set_bytes(4, 4, &len as *const u32 as *const _);
    enc.set_bytes(5, 4, &op as *const u32 as *const _);
    let tg_w = k
        .binary_broadcast_rhs_scalar_f32
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_binary_broadcast_rhs_row(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    op: u32,
    rhs_is_broadcast: bool,
) {
    let (a, b) = if rhs_is_broadcast {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let use_vec4 = cols.is_multiple_of(4) && cols >= 4;
    if use_vec4 {
        let cols4 = cols / 4;
        enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_row4);
        enc.set_buffer(0, Some(buffer), a as u64);
        enc.set_buffer(1, Some(buffer), b as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 4, &rows as *const u32 as *const _);
        enc.set_bytes(4, 4, &cols4 as *const u32 as *const _);
        enc.set_bytes(5, 4, &op as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: cols4 as u64,
            height: rows as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 64.min(cols4 as u64),
            height: 4.min(rows as u64),
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
        return;
    }
    enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_row_f32);
    enc.set_buffer(0, Some(buffer), a as u64);
    enc.set_buffer(1, Some(buffer), b as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &rows as *const u32 as *const _);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    enc.set_bytes(5, 4, &op as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: cols as u64,
        height: rows as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32.min(cols as u64),
        height: 8.min(rows as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_binary_broadcast_rhs_col(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    op: u32,
    rhs_is_broadcast: bool,
) {
    let (a, b) = if rhs_is_broadcast {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let use_vec4 = cols.is_multiple_of(4) && cols >= 4;
    if use_vec4 {
        let cols4 = cols / 4;
        enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_col4);
        enc.set_buffer(0, Some(buffer), a as u64);
        enc.set_buffer(1, Some(buffer), b as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 4, &rows as *const u32 as *const _);
        enc.set_bytes(4, 4, &cols4 as *const u32 as *const _);
        enc.set_bytes(5, 4, &op as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: cols4 as u64,
            height: rows as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 64.min(cols4 as u64),
            height: 4.min(rows as u64),
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
        return;
    }
    enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_col_f32);
    enc.set_buffer(0, Some(buffer), a as u64);
    enc.set_buffer(1, Some(buffer), b as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &rows as *const u32 as *const _);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    enc.set_bytes(5, 4, &op as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: cols as u64,
        height: rows as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32.min(cols as u64),
        height: 8.min(rows as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_binary_broadcast_rank2(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    dim0: u32,
    dim1: u32,
    lhs_stride0: u32,
    lhs_stride1: u32,
    rhs_stride0: u32,
    rhs_stride1: u32,
    op: u32,
) {
    let use_vec4 = len.is_multiple_of(4)
        && dim1.is_multiple_of(4)
        && len >= 4
        && lhs_stride1 == 1
        && rhs_stride1 == 1;
    if use_vec4 {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.binary_broadcast_rank24);
        enc.set_buffer(0, Some(buffer), lhs as u64);
        enc.set_buffer(1, Some(buffer), rhs as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 4, &len4 as *const u32 as *const _);
        enc.set_bytes(4, 4, &dim0 as *const u32 as *const _);
        enc.set_bytes(5, 4, &dim1 as *const u32 as *const _);
        enc.set_bytes(6, 4, &lhs_stride0 as *const u32 as *const _);
        enc.set_bytes(7, 4, &lhs_stride1 as *const u32 as *const _);
        enc.set_bytes(8, 4, &rhs_stride0 as *const u32 as *const _);
        enc.set_bytes(9, 4, &rhs_stride1 as *const u32 as *const _);
        enc.set_bytes(10, 4, &op as *const u32 as *const _);
        let tg_w = k
            .binary_broadcast_rank24
            .thread_execution_width()
            .min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.binary_broadcast_rank2_f32);
    enc.set_buffer(0, Some(buffer), lhs as u64);
    enc.set_buffer(1, Some(buffer), rhs as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    enc.set_bytes(4, 4, &dim0 as *const u32 as *const _);
    enc.set_bytes(5, 4, &dim1 as *const u32 as *const _);
    enc.set_bytes(6, 4, &lhs_stride0 as *const u32 as *const _);
    enc.set_bytes(7, 4, &lhs_stride1 as *const u32 as *const _);
    enc.set_bytes(8, 4, &rhs_stride0 as *const u32 as *const _);
    enc.set_bytes(9, 4, &rhs_stride1 as *const u32 as *const _);
    enc.set_bytes(10, 4, &op as *const u32 as *const _);
    let tg_w = k
        .binary_broadcast_rank2_f32
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_binary(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    op: rlx_ir::op::BinaryOp,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    use rlx_ir::op::BinaryOp;
    // Only Add/Mul/Sub/Div have vec4 kernels (`elem_{add,mul,sub,div}4`). The
    // other region-fusable ops (Max/Min/Pow) and Mod/bitwise fall back to their
    // scalar kernels, so they must NOT take the vec4 path — otherwise
    // `dispatch_len = len/4` would run the scalar kernel over only the first
    // quarter of the elements and leave the rest at zero (silent, and only when
    // `len % 4 == 0`).
    let use_vec4 = matches!(dt, HalfFlag::F32)
        && len.is_multiple_of(4)
        && len >= 4
        && matches!(
            op,
            BinaryOp::Add | BinaryOp::Mul | BinaryOp::Sub | BinaryOp::Div
        );
    // Full f16 binary coverage (Add/Mul/Sub/Div/Max/Min/Pow).
    let pipeline = match (dt, op, use_vec4) {
        (HalfFlag::F16, BinaryOp::Add, _) => &k.elem_add_h,
        (HalfFlag::F16, BinaryOp::Mul, _) => &k.elem_mul_h,
        (HalfFlag::F16, BinaryOp::Sub, _) => &k.elem_sub_h,
        (HalfFlag::F16, BinaryOp::Div, _) => &k.elem_div_h,
        (HalfFlag::F16, BinaryOp::Max, _) => &k.elem_max_h,
        (HalfFlag::F16, BinaryOp::Min, _) => &k.elem_min_h,
        (HalfFlag::F16, BinaryOp::Pow, _) => &k.elem_pow_h,
        (_, BinaryOp::Add, true) => &k.elem_add4,
        (_, BinaryOp::Mul, true) => &k.elem_mul4,
        (_, BinaryOp::Sub, true) => &k.elem_sub4,
        (_, BinaryOp::Div, true) => &k.elem_div4,
        (_, BinaryOp::Add, false) => &k.elem_add,
        (_, BinaryOp::Mul, false) => &k.elem_mul,
        (_, BinaryOp::Sub, false) => &k.elem_sub,
        (_, BinaryOp::Div, false) => &k.elem_div,
        (_, BinaryOp::Max, _) => &k.elem_max,
        (_, BinaryOp::Min, _) => &k.elem_min,
        (_, BinaryOp::Pow, _) => &k.elem_pow,
        // Mod/bitwise: single opcode-driven `elem_binop` kernel (fused_bin).
        (
            HalfFlag::F16,
            BinaryOp::Mod
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::Atan2,
            _,
        ) => &k.elem_binop_h,
        (
            _,
            BinaryOp::Mod
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::Atan2,
            _,
        ) => &k.elem_binop,
    };
    let dispatch_len = if use_vec4 { len / 4 } else { len };
    enc.set_compute_pipeline_state(pipeline);
    let use_arena_off = matches!(dt, HalfFlag::F32)
        && matches!(
            op,
            BinaryOp::Add | BinaryOp::Mul | BinaryOp::Sub | BinaryOp::Div
        );
    if use_arena_off {
        // Task #50: arena base + byte offsets for tensors past 4 GB.
        enc.set_buffer(0, Some(buffer), 0);
        let lhs_u64 = lhs as u64;
        let rhs_u64 = rhs as u64;
        let dst_u64 = dst as u64;
        enc.set_bytes(1, 8, &lhs_u64 as *const u64 as *const _);
        enc.set_bytes(2, 8, &rhs_u64 as *const u64 as *const _);
        enc.set_bytes(3, 8, &dst_u64 as *const u64 as *const _);
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &dispatch_len as *const u32 as *const _,
        );
    } else {
        enc.set_buffer(0, Some(buffer), lhs as u64);
        enc.set_buffer(1, Some(buffer), rhs as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &dispatch_len as *const u32 as *const _,
        );
        // `elem_binop` also needs the opcode (Mod=7 … Shr=12).
        if !op.region_fusable() {
            let op_id: u32 = match op {
                BinaryOp::Mod => 7,
                BinaryOp::BitAnd => 8,
                BinaryOp::BitOr => 9,
                BinaryOp::BitXor => 10,
                BinaryOp::Shl => 11,
                BinaryOp::Shr => 12,
                BinaryOp::Atan2 => 13,
                _ => unreachable!(),
            };
            enc.set_bytes(4, 4, &op_id as *const u32 as *const _);
        }
    }
    let tg_w = pipeline.thread_execution_width().min(dispatch_len as u64);
    let grid = crate::mtl::MTLSize {
        width: dispatch_len as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_copy(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    len: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    if matches!(dt, HalfFlag::F32) && len.is_multiple_of(4) && len >= 4 {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.copy4);
        enc.set_buffer(0, Some(buffer), 0);
        let src_u64 = src as u64;
        let dst_u64 = dst as u64;
        enc.set_bytes(1, 8, &src_u64 as *const u64 as *const _);
        enc.set_bytes(2, 8, &dst_u64 as *const u64 as *const _);
        enc.set_bytes(3, 4, &len4 as *const u32 as *const _);
        let tg_w = k.copy4.thread_execution_width().min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    // copy_f32 moves 4 bytes per dispatch slot. For f16, two f16 values
    // pack into one f32 slot, so we halve the dispatch count and reuse
    // the same kernel. Assumes even len (Nomic shapes always are).
    let dispatch_len = match dt {
        HalfFlag::F32 => len,
        HalfFlag::F16 => len.div_ceil(2),
    };
    enc.set_compute_pipeline_state(&k.copy_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let src_u64 = src as u64;
    let dst_u64 = dst as u64;
    enc.set_bytes(1, 8, &src_u64 as *const u64 as *const _);
    enc.set_bytes(2, 8, &dst_u64 as *const u64 as *const _);
    enc.set_bytes(3, 4, &dispatch_len as *const u32 as *const _);
    let tg_w = k.copy_f32.thread_execution_width().min(dispatch_len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: dispatch_len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_gather(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    table_buf: &crate::mtl::Buffer,
    table: usize,
    idx_buf: &crate::mtl::Buffer,
    idx: usize,
    dst_buf: &crate::mtl::Buffer,
    dst: usize,
    num_idx: u32,
    trailing: u32,
    dt: crate::thunk::HalfFlag,
    idx_dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match (dt, idx_dt) {
        (HalfFlag::F32, _) => &k.gather_axis0,
        (HalfFlag::F16, HalfFlag::F16) => &k.gather_axis0_h,
        (HalfFlag::F16, HalfFlag::F32) => &k.gather_axis0_h_fidx,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(table_buf), table as u64);
    enc.set_buffer(1, Some(idx_buf), idx as u64);
    enc.set_buffer(2, Some(dst_buf), dst as u64);
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &num_idx as *const u32 as *const _,
    );
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &trailing as *const u32 as *const _,
    );
    let grid = crate::mtl::MTLSize {
        width: trailing as u64,
        height: num_idx as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 16.min(trailing as u64),
        height: 16.min(num_idx as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NarrowSegGpu {
    // u64 for the same reason as ConcatSegGpu — task #50: ≥4 GB Q4 models
    // have activation byte offsets that exceed u32.
    pub(crate) dst: u64,
    pub(crate) start: u32,
    pub(crate) len: u32,
}

pub(crate) struct PendingNarrowBatch {
    pub(crate) src: usize,
    pub(crate) outer: u32,
    pub(crate) src_axis: u32,
    pub(crate) dt: crate::thunk::HalfFlag,
    pub(crate) segments: Vec<(usize, u32, u32)>,
}

pub(crate) const NARROW_BATCH_MAX: usize = 64;

pub(crate) fn metal_narrow_batch_enabled() -> bool {
    !rlx_ir::env::flag("RLX_METAL_NARROW_BATCH")
}

pub(crate) fn narrow_segments_partition(src_axis: u32, segments: &[(u32, u32)]) -> bool {
    let mut sorted = segments.to_vec();
    sorted.sort_by_key(|(s, _)| *s);
    let mut end = 0u32;
    for (start, len) in sorted {
        if start != end {
            return false;
        }
        end = end.saturating_add(len);
    }
    end == src_axis
}

pub(crate) fn flush_pending_narrow_batch(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    batch: &mut Option<PendingNarrowBatch>,
) {
    let Some(b) = batch.take() else {
        return;
    };
    if b.segments.is_empty() {
        return;
    }
    if b.segments.len() == 1 {
        let (dst, start, len) = b.segments[0];
        encode_narrow(
            enc, k, buffer, b.src, dst, b.outer, b.src_axis, start, len, b.dt,
        );
        return;
    }
    let meta: Vec<(u32, u32)> = b
        .segments
        .iter()
        .map(|(_, start, len)| (*start, *len))
        .collect();
    if narrow_segments_partition(b.src_axis, &meta) {
        encode_split_lastax(enc, k, buffer, &b);
    } else {
        for (dst, start, len) in b.segments {
            encode_narrow(
                enc, k, buffer, b.src, dst, b.outer, b.src_axis, start, len, b.dt,
            );
        }
    }
}

pub(crate) fn try_queue_narrow_batch(
    batch: &mut Option<PendingNarrowBatch>,
    src: usize,
    dst: usize,
    outer: u32,
    src_axis: u32,
    start: u32,
    len: u32,
    dt: crate::thunk::HalfFlag,
) -> bool {
    if !metal_narrow_batch_enabled() || outer == 0 {
        return false;
    }
    if crate::thunk::is_shared_input_off(src)
        || crate::thunk::is_weight_off(src)
        || crate::thunk::is_shared_input_off(dst)
        || crate::thunk::is_weight_off(dst)
    {
        return false;
    }
    if !matches!(dt, crate::thunk::HalfFlag::F32) {
        return false;
    }
    match batch {
        None => {
            *batch = Some(PendingNarrowBatch {
                src,
                outer,
                src_axis,
                dt,
                segments: vec![(dst, start, len)],
            });
            true
        }
        Some(b) if b.src == src && b.outer == outer && b.src_axis == src_axis && b.dt == dt => {
            if b.segments.len() >= NARROW_BATCH_MAX {
                return false;
            }
            let mut meta: Vec<(u32, u32)> = b.segments.iter().map(|(_, s, l)| (*s, *l)).collect();
            meta.push((start, len));
            if !narrow_segments_partition(b.src_axis, &meta) {
                return false;
            }
            b.segments.push((dst, start, len));
            true
        }
        Some(_) => false,
    }
}

pub(crate) fn encode_split_lastax(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    batch: &PendingNarrowBatch,
) {
    encode_split_lastax_bufs(enc, k, buffer, buffer, batch.src, batch);
}

pub(crate) fn encode_split_lastax_bufs(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    src_buf: &crate::mtl::Buffer,
    dst_buf: &crate::mtl::Buffer,
    src_off: usize,
    batch: &PendingNarrowBatch,
) {
    use crate::thunk::HalfFlag;
    debug_assert!(batch.segments.len() >= 2);
    let all_segs: Vec<NarrowSegGpu> = batch
        .segments
        .iter()
        .map(|(dst, start, len)| NarrowSegGpu {
            dst: *dst as u64,
            start: *start,
            len: *len,
        })
        .collect();

    // `setBytes` takes at most 4 KiB on Apple GPUs, and the driver *aborts the
    // process* when handed more — `AGX::ComputeContext::setBytes` calls
    // `abort()`, so there is nothing to catch and no diagnostic. At 16 bytes per
    // `NarrowSegGpu` that is 256 segments; `rlx-braindyn` batches more and took
    // the whole backend sweep down with it. Each segment writes its own `dst`
    // and reads a disjoint slice of `src`, so the batch splits cleanly: encode
    // one dispatch per chunk.
    const MTL_SET_BYTES_MAX: usize = 4096;
    let max_segs = MTL_SET_BYTES_MAX / std::mem::size_of::<NarrowSegGpu>();
    for segs in all_segs.chunks(max_segs) {
        let num_seg = segs.len() as u32;
        let max_len = segs.iter().map(|s| s.len).max().unwrap_or(0);
        let use_vec4 = batch.src_axis.is_multiple_of(4)
            && segs
                .iter()
                .all(|s| (s.start % 4) == 0 && (s.len % 4) == 0 && s.len >= 4);
        if use_vec4 {
            let src_axis4 = batch.src_axis / 4;
            let max_len4 = max_len / 4;
            enc.set_compute_pipeline_state(&k.split_lastax4);
            // Bind to arena base + pass src byte offset (task #50).
            enc.set_buffer(0, Some(src_buf), 0);
            enc.set_buffer(1, Some(dst_buf), 0);
            enc.set_bytes(2, 4, &batch.outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis4 as *const u32 as *const _);
            enc.set_bytes(4, 4, &num_seg as *const u32 as *const _);
            enc.set_bytes(
                5,
                std::mem::size_of_val(segs) as u64,
                segs.as_ptr() as *const _,
            );
            let src_u64 = src_off as u64;
            enc.set_bytes(6, 8, &src_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: max_len4 as u64,
                height: batch.outer as u64,
                depth: num_seg as u64,
            };
            // Task #50: cap total threads per threadgroup at 1024.
            let tg_depth = (1024u64 / (64 * 4)).min(num_seg as u64).max(1);
            let tg = crate::mtl::MTLSize {
                width: 64.min(max_len4 as u64),
                height: 4.min(batch.outer as u64),
                depth: tg_depth,
            };
            enc.dispatch_threads(grid, tg);
        } else {
            enc.set_compute_pipeline_state(&k.split_lastax);
            // Bind to arena base + pass src byte offset (task #50).
            enc.set_buffer(0, Some(src_buf), 0);
            enc.set_buffer(1, Some(dst_buf), 0);
            enc.set_bytes(2, 4, &batch.outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &batch.src_axis as *const u32 as *const _);
            enc.set_bytes(4, 4, &num_seg as *const u32 as *const _);
            enc.set_bytes(
                5,
                std::mem::size_of_val(segs) as u64,
                segs.as_ptr() as *const _,
            );
            let src_u64 = src_off as u64;
            enc.set_bytes(6, 8, &src_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: max_len as u64,
                height: batch.outer as u64,
                depth: num_seg as u64,
            };
            let tg_depth = (1024u64 / (32 * 8)).min(num_seg as u64).max(1);
            let tg = crate::mtl::MTLSize {
                width: 32.min(max_len as u64),
                height: 8.min(batch.outer as u64),
                depth: tg_depth,
            };
            enc.dispatch_threads(grid, tg);
        }
    }
    let _ = HalfFlag::F32;
}

pub(crate) fn encode_narrow(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    outer: u32,
    src_axis: u32,
    start: u32,
    len: u32,
    dt: crate::thunk::HalfFlag,
) {
    encode_narrow_bufs(
        enc, k, buffer, buffer, src, dst, outer, src_axis, start, len, dt,
    );
}

pub(crate) fn encode_narrow_bufs(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    src_buf: &crate::mtl::Buffer,
    dst_buf: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    outer: u32,
    src_axis: u32,
    start: u32,
    len: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    match dt {
        HalfFlag::F32
            if start.is_multiple_of(4)
                && src_axis.is_multiple_of(4)
                && len.is_multiple_of(4)
                && len >= 4 =>
        {
            let src_axis4 = src_axis / 4;
            let start4 = start / 4;
            let len4 = len / 4;
            enc.set_compute_pipeline_state(&k.narrow_lastax4);
            // Task #50: bind to arena base + pass byte offsets as ulong.
            enc.set_buffer(0, Some(src_buf), 0);
            enc.set_buffer(1, Some(dst_buf), 0);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis4 as *const u32 as *const _);
            enc.set_bytes(4, 4, &start4 as *const u32 as *const _);
            enc.set_bytes(5, 4, &len4 as *const u32 as *const _);
            let src_u64 = src as u64;
            let dst_u64 = dst as u64;
            enc.set_bytes(6, 8, &src_u64 as *const u64 as *const _);
            enc.set_bytes(7, 8, &dst_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: len4 as u64,
                height: outer as u64,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 64.min(len4 as u64),
                height: 4.min(outer as u64),
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
        HalfFlag::F32 => {
            enc.set_compute_pipeline_state(&k.narrow_lastax);
            enc.set_buffer(0, Some(src_buf), 0);
            enc.set_buffer(1, Some(dst_buf), 0);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis as *const u32 as *const _);
            enc.set_bytes(4, 4, &start as *const u32 as *const _);
            enc.set_bytes(5, 4, &len as *const u32 as *const _);
            let src_u64 = src as u64;
            let dst_u64 = dst as u64;
            enc.set_bytes(6, 8, &src_u64 as *const u64 as *const _);
            enc.set_bytes(7, 8, &dst_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: len as u64,
                height: outer as u64,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 64.min(len as u64),
                height: 8.min(outer as u64),
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
        HalfFlag::F16 => {
            enc.set_compute_pipeline_state(&k.narrow_lastax_h);
            enc.set_buffer(0, Some(src_buf), 0);
            enc.set_buffer(1, Some(dst_buf), 0);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis as *const u32 as *const _);
            enc.set_bytes(4, 4, &start as *const u32 as *const _);
            enc.set_bytes(5, 4, &len as *const u32 as *const _);
            let src_u64 = src as u64;
            let dst_u64 = dst as u64;
            enc.set_bytes(6, 8, &src_u64 as *const u64 as *const _);
            enc.set_bytes(7, 8, &dst_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: len as u64,
                height: outer as u64,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 32.min(len as u64),
                height: 8.min(outer as u64),
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
    }
}

pub(crate) fn encode_fused_residual_ln(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    res: usize,
    g: usize,
    b: usize,
    out: usize,
    rows: u32,
    h: u32,
    eps: f32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.fused_residual_ln,
        HalfFlag::F16 => &k.fused_residual_ln_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), res as u64);
    enc.set_buffer(2, Some(buffer), g as u64);
    enc.set_buffer(3, Some(buffer), b as u64);
    enc.set_buffer(4, Some(buffer), out as u64);
    enc.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    enc.set_bytes(
        6,
        std::mem::size_of::<f32>() as u64,
        &eps as *const f32 as *const _,
    );
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    let tg_count = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(tg_count, tg);
}

pub(crate) fn encode_fused_residual_rms_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    res: usize,
    g: usize,
    b: usize,
    out: usize,
    rows: u32,
    h: u32,
    eps: f32,
    dt: crate::thunk::HalfFlag,
    sum_out: usize,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.fused_residual_rms_norm,
        HalfFlag::F16 => &k.fused_residual_rms_norm_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    // Task #50: arena base + byte offsets (large set_buffer offsets drop writes).
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    let res_u = res as u64;
    let g_u = g as u64;
    let b_u = b as u64;
    let out_u = out as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &res_u as *const u64 as *const _);
    enc.set_bytes(3, 8, &g_u as *const u64 as *const _);
    enc.set_bytes(4, 8, &b_u as *const u64 as *const _);
    enc.set_bytes(5, 8, &out_u as *const u64 as *const _);
    // Dual output (f32 kernel only): the pre-norm sum for the skip stream.
    if matches!(dt, HalfFlag::F32) {
        let sum_u = sum_out as u64;
        enc.set_bytes(8, 8, &sum_u as *const u64 as *const _);
    }
    enc.set_bytes(
        6,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    enc.set_bytes(
        7,
        std::mem::size_of::<f32>() as u64,
        &eps as *const f32 as *const _,
    );
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    let tg_count = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(tg_count, tg);
}

/// Choose the flash-decode partition count `P` for an m=1 decode attention:
/// enough `heads*P` threadgroups to fill the GPU, but ≥32 keys/partition so
/// each partition does real work. `RLX_METAL_SDPA_FLASH_P` overrides.
pub(crate) fn sdpa_flash_partitions(batch: u32, heads: u32, kv_seq: u32) -> u32 {
    sdpa_flash_partitions_tuned(batch, heads, kv_seq, 128, 32, 1)
}

/// Tile-aware partition chooser for m=1 flash decode. `tile_n` tunes
/// occupancy target (threadgroups in flight), `tile_k` tunes desired keys per
/// partition (granularity of KV slicing).
pub(crate) fn sdpa_flash_partitions_tuned(
    batch: u32,
    heads: u32,
    kv_seq: u32,
    tile_n: u32,
    tile_k: u32,
    pad_kv: u32,
) -> u32 {
    if let Some(p) = crate::runtime_config().sdpa_flash_partitions {
        return p.max(1);
    }
    let bh = (batch * heads).max(1);
    // ~128 threadgroups fills the M4 Pro; past that the combine + redundant-Q
    // overhead outweighs the occupancy gain (measured P-sweep @4k ctx: P=8→13.0,
    // P=16→12.3, P=32→11.6 tok/s at 16 heads).
    let target_tg = if kv_seq >= 512 { 256u32 } else { 128u32 }.max(tile_n.clamp(32, 1024));
    let by_occupancy = target_tg.div_ceil(bh).max(1);
    // ≥64 keys/partition — measured sweet spot for m=1 decode (M4 Pro): at ~256
    // ctx, P=4 (64 keys/part) beats P=8 (32/part → combine overhead ≈ base
    // kernel) and P=2; attention 6.4→3.75ms. Fewer, fatter partitions keep the
    // combine cheap while still filling the GPU; occupancy still caps P at long ctx.
    let keys_per_part = tile_k.clamp(64, 1024);
    let padded_kv = kv_seq.div_ceil(pad_kv.max(1)) * pad_kv.max(1);
    let by_keys = (padded_kv / keys_per_part).max(1);
    by_occupancy.min(by_keys).clamp(1, 64)
}

/// Flash-decoding (split-KV) SDPA for m=1 decode: `batch*heads*n_part`
/// threadgroups each attend one KV slice and write a partial online-softmax
/// state to `scratch`; `sdpa_decode_m1_combine` then merges the partials into
/// OUT. Raises the decode-attention threadgroup count from `batch*heads` (≈16)
/// to `batch*heads*n_part`, fixing the occupancy starvation. Numerically equal
/// to `sdpa_decode_m1` (same online-softmax math, just partitioned).
///
/// `scratch` must hold ≥ `batch*heads*n_part*(2+128)` floats. Requires
/// head_dim ≤ 128 and v_head_dim ≤ 128 (per-thread register accumulators).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sdpa_flash_decode(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: &crate::mtl::Buffer,
    n_part: u32,
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
    batch: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    v_head_dim: u32,
    seq_stride: u32,
    mask_kind: u32,
    window: u32,
    kv_seq: u32,
    kv_stride: u32,
    bhsd: u32,
    score_scale: f32,
    attn_logit_softcap: f32,
    kv_f16: bool,
) {
    let kv_heads = if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        heads
    } else {
        kv_heads
    };
    let v_head_dim = if v_head_dim == 0 {
        head_dim
    } else {
        v_head_dim
    };
    let kv_v_pack: u64 = (kv_heads as u64) | ((v_head_dim as u64) << 32);
    let offs_pack: [u64; 6] = [
        q as u64,
        k_off as u64,
        v as u64,
        mask as u64,
        out as u64,
        kv_v_pack,
    ];
    let u4 = std::mem::size_of::<u32>() as u64;
    let f4 = std::mem::size_of::<f32>() as u64;

    // ── Pass 1: partials ────────────────────────────────────────────────
    // Head-dim-split variant (OPT-IN: RLX_METAL_SDPA_HDSPLIT=1) when D and vdh
    // are multiples of 32: 8 regs/thread vs 256, coalesced K/V, no cross-lane o
    // reduce. Token-identical, but MEASURED NEUTRAL on qwen3-0.6B decode — flash
    // already yields 64-128 tgs, so occupancy isn't register-limited here, and
    // it adds a per-key simd_sum. Kept for few-head / low-P models where the tg
    // count IS register-bound. Default = the proven KV-split kernel.
    // head_dim > 128 (e.g. qwen3.5-0.8B: 256) cannot use the KV-split kernels —
    // their q_reg[128]/o_acc[128] register arrays overflow. The head-dim-split
    // kernel keeps only head_dim/32 dims per lane, so a 256-wide variant fits in
    // 8 regs/thread. For 256 we FORCE hd-split (not opt-in); the gate guarantees
    // f32 KV (no f16kv-256 variant), head_dim%32==0, v_head_dim%32==0.
    let hd256 = head_dim > 128;
    let hd_split = head_dim.is_multiple_of(32)
        && v_head_dim.is_multiple_of(32)
        && (hd256 || rlx_ir::env::var("RLX_METAL_SDPA_HDSPLIT").as_deref() == Some("1"));
    let partial = match (hd_split, hd256, kv_f16) {
        (true, true, true) => &k.sdpa_decode_m1_partial_hd_256_f16kv,
        (true, true, false) => &k.sdpa_decode_m1_partial_hd_256,
        (true, false, true) => &k.sdpa_decode_m1_partial_hd_f16kv,
        (true, false, false) => &k.sdpa_decode_m1_partial_hd,
        (false, _, true) => &k.sdpa_decode_m1_partial_f16kv,
        (false, _, false) => &k.sdpa_decode_m1_partial,
    };
    enc.set_compute_pipeline_state(partial);
    for i in 0..5u64 {
        enc.set_buffer(i, Some(buffer), 0);
    }
    enc.set_bytes(5, u4, &batch as *const u32 as *const _);
    enc.set_bytes(6, u4, &heads as *const u32 as *const _);
    enc.set_bytes(7, u4, &head_dim as *const u32 as *const _);
    enc.set_bytes(8, u4, &seq_stride as *const u32 as *const _);
    enc.set_bytes(9, u4, &mask_kind as *const u32 as *const _);
    enc.set_bytes(10, u4, &kv_seq as *const u32 as *const _);
    enc.set_bytes(11, u4, &kv_stride as *const u32 as *const _);
    enc.set_bytes(12, u4, &bhsd as *const u32 as *const _);
    enc.set_bytes(13, u4, &window as *const u32 as *const _);
    enc.set_bytes(14, f4, &score_scale as *const f32 as *const _);
    enc.set_bytes(15, f4, &attn_logit_softcap as *const f32 as *const _);
    enc.set_bytes(
        16,
        (6 * std::mem::size_of::<u64>()) as u64,
        offs_pack.as_ptr() as *const _,
    );
    enc.set_buffer(17, Some(scratch), 0);
    enc.set_bytes(18, u4, &n_part as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (batch as u64) * (heads as u64) * (n_part as u64),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );

    // ── Pass 2: combine (reads scratch written above; Serial-ordered) ────
    // Must match the partial's per-partition SLOT stride (2 + MAX_DH).
    let combine = if hd256 {
        &k.sdpa_decode_m1_combine_256
    } else {
        &k.sdpa_decode_m1_combine
    };
    enc.set_compute_pipeline_state(combine);
    enc.set_buffer(0, Some(scratch), 0);
    enc.set_buffer(1, Some(buffer), 0);
    enc.set_bytes(2, u4, &batch as *const u32 as *const _);
    enc.set_bytes(3, u4, &heads as *const u32 as *const _);
    enc.set_bytes(4, u4, &n_part as *const u32 as *const _);
    enc.set_bytes(5, u4, &head_dim as *const u32 as *const _);
    enc.set_bytes(6, u4, &seq_stride as *const u32 as *const _);
    enc.set_bytes(7, u4, &bhsd as *const u32 as *const _);
    enc.set_bytes(
        8,
        (6 * std::mem::size_of::<u64>()) as u64,
        offs_pack.as_ptr() as *const _,
    );
    let combine_cap = if hd256 { 256 } else { 128 };
    let combine_threads = (v_head_dim.max(1) as u64).min(combine_cap);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (batch as u64) * (heads as u64),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: combine_threads,
            height: 1,
            depth: 1,
        },
    );
}

/// W8A8 flash-decode: quantize the KV cache to int8 (into `i8scratch`), then run
/// the int8 Q·K integer-dot partial + the SHARED f32 combine. Same math/shape as
/// `encode_sdpa_flash_decode` but the score dot is integer (int8×int8→int32).
/// `i8scratch` holds, in order (each 256-B aligned): int8 K, int8 V, f32 K-scales,
/// f32 V-scales. The Serial encoder guarantees quantize → partial → combine order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sdpa_flash_decode_w8a8(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: &crate::mtl::Buffer,
    i8scratch: &crate::mtl::Buffer,
    n_part: u32,
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
    batch: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    v_head_dim: u32,
    seq_stride: u32,
    mask_kind: u32,
    window: u32,
    kv_seq: u32,
    kv_stride: u32,
    bhsd: u32,
    score_scale: f32,
    attn_logit_softcap: f32,
    kv_f16: bool,
) {
    let kv_heads = if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        heads
    } else {
        kv_heads
    };
    let v_head_dim = if v_head_dim == 0 {
        head_dim
    } else {
        v_head_dim
    };
    let kv_v_pack: u64 = (kv_heads as u64) | ((v_head_dim as u64) << 32);
    let offs_pack: [u64; 6] = [
        q as u64,
        k_off as u64,
        v as u64,
        mask as u64,
        out as u64,
        kv_v_pack,
    ];
    let u4 = std::mem::size_of::<u32>() as u64;
    let f4 = std::mem::size_of::<f32>() as u64;

    // Scaling / V-source modes (env-gated probes). blk=1: per-32-block scales;
    // v_i8=0 (RLX_METAL_W8A8_VMODE=f32): exact f32 V from arena (isolates K error).
    let blk: u32 = if rlx_ir::env::flag("RLX_METAL_W8A8_BLOCK") {
        1
    } else {
        0
    };
    let v_i8: u32 = if rlx_ir::env::var("RLX_METAL_W8A8_VMODE").as_deref() == Some("f32") {
        0
    } else {
        1
    };
    let nbk = if blk != 0 { head_dim as u64 / 32 } else { 1 };

    // int8-scratch section offsets (each 256-B aligned for set_buffer). Scales are
    // nbk/nbv per row (per-32-block when blk=1, else 1 per row).
    let align256 = |x: u64| (x + 255) & !255u64;
    let nrows = (batch as u64) * (kv_heads as u64) * (kv_seq as u64);
    let i8k_off: u64 = 0;
    let i8v_off = align256(nrows * head_dim as u64);
    let ksc_off = align256(i8v_off + nrows * v_head_dim as u64);
    let vsc_off = align256(ksc_off + nrows * nbk * f4);

    // Incremental-quantize TIMING probe: RLX_METAL_W8A8_INCR=<tokens> dispatches
    // the quantize over only the last <tokens> rows instead of the whole cache —
    // GPU op timing is value-independent, so the tps is FAITHFUL to a real
    // persistent-int8-cache + incremental-append design (tokens are wrong, timing
    // is not). Answers "does incremental flip W8A8 positive" without the full
    // (RoPE-timing/prefill-seed/bucket-transition) cache-lifecycle integration.
    let incr_tokens: u64 = rlx_ir::env::var("RLX_METAL_W8A8_INCR")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let quant_rows = if incr_tokens > 0 {
        (incr_tokens * kv_heads as u64 * batch as u64).min(nrows)
    } else {
        nrows
    };

    // ── Pass 0: quantize K (and V unless v_i8==0) into the int8 scratch ──
    let quant = if kv_f16 {
        &k.kv_quant_i8_f16
    } else {
        &k.kv_quant_i8
    };
    let quant_kv = |src_off: usize, i8_off: u64, sc_off: u64, dh: u32| {
        enc.set_compute_pipeline_state(quant);
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_buffer(1, Some(i8scratch), i8_off);
        enc.set_buffer(2, Some(i8scratch), sc_off);
        let src = src_off as u64;
        enc.set_bytes(
            3,
            std::mem::size_of::<u64>() as u64,
            &src as *const u64 as *const _,
        );
        let nrows32 = nrows as u32;
        enc.set_bytes(4, u4, &nrows32 as *const u32 as *const _);
        enc.set_bytes(5, u4, &dh as *const u32 as *const _);
        enc.set_bytes(6, u4, &bhsd as *const u32 as *const _);
        enc.set_bytes(7, u4, &kv_heads as *const u32 as *const _);
        enc.set_bytes(8, u4, &kv_seq as *const u32 as *const _);
        enc.set_bytes(9, u4, &kv_stride as *const u32 as *const _);
        enc.set_bytes(10, u4, &blk as *const u32 as *const _);
        let tg = 64u64;
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: quant_rows.div_ceil(tg),
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
    };
    quant_kv(k_off, i8k_off, ksc_off, head_dim);
    if v_i8 != 0 {
        quant_kv(v, i8v_off, vsc_off, v_head_dim);
    }

    // ── Pass 1: W8A8 partials (int8 Q·K integer dot) ────────────────────
    enc.set_compute_pipeline_state(&k.sdpa_decode_m1_partial_w8a8);
    enc.set_buffer(0, Some(buffer), 0); // Q (arena)
    enc.set_buffer(1, Some(i8scratch), i8k_off);
    enc.set_buffer(2, Some(i8scratch), i8v_off);
    enc.set_buffer(3, Some(buffer), 0); // mask (arena)
    enc.set_buffer(4, Some(i8scratch), ksc_off);
    enc.set_buffer(5, Some(i8scratch), vsc_off);
    enc.set_bytes(6, u4, &batch as *const u32 as *const _);
    enc.set_bytes(7, u4, &heads as *const u32 as *const _);
    enc.set_bytes(8, u4, &head_dim as *const u32 as *const _);
    enc.set_bytes(9, u4, &seq_stride as *const u32 as *const _);
    enc.set_bytes(10, u4, &mask_kind as *const u32 as *const _);
    enc.set_bytes(11, u4, &kv_seq as *const u32 as *const _);
    enc.set_bytes(12, u4, &kv_stride as *const u32 as *const _);
    enc.set_bytes(13, u4, &bhsd as *const u32 as *const _);
    enc.set_bytes(14, u4, &window as *const u32 as *const _);
    enc.set_bytes(15, f4, &score_scale as *const f32 as *const _);
    enc.set_bytes(16, f4, &attn_logit_softcap as *const f32 as *const _);
    enc.set_bytes(
        17,
        (6 * std::mem::size_of::<u64>()) as u64,
        offs_pack.as_ptr() as *const _,
    );
    enc.set_buffer(18, Some(scratch), 0);
    // q_i8: 1 = int8 Q integer dot (W8A8); 0 (RLX_METAL_W8A8_QMODE=f32) = f32 Q ·
    // dequant int8 K. Packed with n_part + v_i8 + blk into one slot (buffer 19) —
    // Metal aliases separate set_bytes past index 16.
    let q_i8: u32 = if rlx_ir::env::var("RLX_METAL_W8A8_QMODE").as_deref() == Some("f32") {
        0
    } else {
        1
    };
    // k_i8=0 (RLX_METAL_W8A8_KMODE=f32): exact K from arena — diagnostic isolation.
    let k_i8: u32 = if rlx_ir::env::var("RLX_METAL_W8A8_KMODE").as_deref() == Some("f32") {
        0
    } else {
        1
    };
    let packed19: u32 =
        (n_part & 0xFFFF) | (q_i8 << 16) | (v_i8 << 17) | (blk << 18) | (k_i8 << 19);
    enc.set_bytes(19, u4, &packed19 as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (batch as u64) * (heads as u64) * (n_part as u64),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );

    // ── Pass 2: combine (shared with the f32 flash path) ────────────────
    enc.set_compute_pipeline_state(&k.sdpa_decode_m1_combine);
    enc.set_buffer(0, Some(scratch), 0);
    enc.set_buffer(1, Some(buffer), 0);
    enc.set_bytes(2, u4, &batch as *const u32 as *const _);
    enc.set_bytes(3, u4, &heads as *const u32 as *const _);
    enc.set_bytes(4, u4, &n_part as *const u32 as *const _);
    enc.set_bytes(5, u4, &head_dim as *const u32 as *const _);
    enc.set_bytes(6, u4, &seq_stride as *const u32 as *const _);
    enc.set_bytes(7, u4, &bhsd as *const u32 as *const _);
    enc.set_bytes(
        8,
        (6 * std::mem::size_of::<u64>()) as u64,
        offs_pack.as_ptr() as *const _,
    );
    let combine_threads = (v_head_dim.max(1) as u64).min(128);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (batch as u64) * (heads as u64),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: combine_threads,
            height: 1,
            depth: 1,
        },
    );
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SdpaVerifyM8Args {
    pub q_off: u64,
    pub k_off: u64,
    pub v_off: u64,
    pub m_off: u64,
    pub o_off: u64,
    pub ml_off_elems: u64,
    pub batch: u32,
    pub seq_q: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub seq_k: u32,
    pub q_stride: u32,
    pub k_stride: u32,
    pub mask_kind: u32,
    pub bhsd: u32,
    pub window: u32,
    pub n_part: u32,
    pub kv_f16: u32,
    pub score_scale: f32,
    pub attn_softcap: f32,
}

const _: () =
    assert!(std::mem::size_of::<SdpaVerifyM8Args>() <= crate::icb::CONSTANTS_BYTES_PER_CMD);

#[inline]
pub(crate) fn sdpa_verify_m8_n_part(batch: u32, heads: u32, seq: u32, kv_seq: u32) -> u32 {
    let raw = (kv_seq / 64).clamp(1, 24);
    let q_stride_part = (seq as usize).div_ceil(8) * 8;
    let denom = (batch.max(1) as usize)
        .saturating_mul(heads.max(1) as usize)
        .saturating_mul(q_stride_part)
        .saturating_mul(258)
        .saturating_mul(std::mem::size_of::<f32>());
    if denom == 0 {
        return 1;
    }
    let max_fit = (crate::kernels::Kernels::SDPA_VERIFY_SCRATCH_BYTES / denom).max(1) as u32;
    raw.min(max_fit)
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_prefill_hd256_icb_ok(
    dt: crate::thunk::HalfFlag,
    kv_f16: bool,
    batch: u32,
    seq: u32,
    kv_seq: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    v_head_dim: u32,
    mask_kind: u32,
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
) -> bool {
    let vhd = if v_head_dim == 0 {
        head_dim
    } else {
        v_head_dim
    };
    if !matches!(dt, crate::thunk::HalfFlag::F32)
        || kv_f16
        || seq <= 1
        || seq >= 16
        || batch == 0
        || kv_seq == 0
        || heads == 0
        || head_dim <= 128
        || head_dim > 512
        || vhd == 0
        || vhd > 512
        || !head_dim.is_multiple_of(32)
        || !vhd.is_multiple_of(32)
        || mask_kind > 4
        || rlx_ir::env::var("RLX_METAL_PREFILL_HD256").as_deref() == Some("0")
    {
        return false;
    }
    let nkv = if kv_heads == 0 { heads } else { kv_heads };
    if nkv == 0 || !heads.is_multiple_of(nkv) {
        return false;
    }
    if [q, k_off, v, mask, out]
        .iter()
        .any(|&o| crate::thunk::is_weight_off(o) || crate::thunk::is_shared_input_off(o))
    {
        return false;
    }
    q.is_multiple_of(16) && out.is_multiple_of(16) && k_off.is_multiple_of(16) && v.is_multiple_of(16)
}

pub(crate) fn sdpa_flash_decode_d256_icb_ok(
    dt: crate::thunk::HalfFlag,
    kv_f16: bool,
    batch: u32,
    seq: u32,
    kv_seq: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    v_head_dim: u32,
    mask_kind: u32,
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
) -> bool {
    if !matches!(dt, crate::thunk::HalfFlag::F32)
        || kv_f16
        || seq != 1
        || batch == 0
        || kv_seq <= 64
        || heads == 0
        || head_dim != 256
        || !(v_head_dim == 0 || v_head_dim == 256)
        || mask_kind > 3
        || rlx_ir::env::var("RLX_METAL_SDPA_FLASH_DECODE").as_deref() == Some("0")
        || rlx_ir::env::var("RLX_METAL_SDPA_FLASH_ICB").as_deref() == Some("0")
    {
        return false;
    }
    let nkv = if kv_heads == 0 { heads } else { kv_heads };
    if nkv == 0 || !heads.is_multiple_of(nkv) {
        return false;
    }
    let any_tagged = [q, k_off, v, mask, out]
        .iter()
        .any(|&o| crate::thunk::is_weight_off(o) || crate::thunk::is_shared_input_off(o));
    if any_tagged {
        return false;
    }
    if !q.is_multiple_of(16)
        || !out.is_multiple_of(16)
        || !k_off.is_multiple_of(16)
        || !v.is_multiple_of(16)
    {
        return false;
    }
    let n_part = sdpa_flash_partitions_tuned(batch, heads, kv_seq, 128, 32, 1) as usize;
    let total_elems = (batch as usize)
        .checked_mul(heads as usize)
        .and_then(|x| x.checked_mul(n_part))
        .and_then(|x| x.checked_mul(258));
    let Some(elems) = total_elems else {
        return false;
    };
    elems * std::mem::size_of::<f32>() <= crate::kernels::Kernels::SDPA_VERIFY_SCRATCH_BYTES
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_verify_m8_d256_ok(
    dt: crate::thunk::HalfFlag,
    kv_f16: bool,
    batch: u32,
    seq: u32,
    kv_seq: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    v_head_dim: u32,
    mask_kind: u32,
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
) -> bool {
    if !matches!(dt, crate::thunk::HalfFlag::F32)
        || !(2..=16).contains(&seq)
        || batch == 0
        || kv_seq == 0
        || heads == 0
        || head_dim != 256
        || !(v_head_dim == 0 || v_head_dim == 256)
        || mask_kind > 3
        || rlx_ir::env::var("RLX_METAL_SDPA_VERIFY_M8").as_deref() == Some("0")
    {
        return false;
    }
    let nkv = if kv_heads == 0 { heads } else { kv_heads };
    if nkv == 0 || !heads.is_multiple_of(nkv) {
        return false;
    }
    let any_tagged = [q, k_off, v, mask, out]
        .iter()
        .any(|&o| crate::thunk::is_weight_off(o) || crate::thunk::is_shared_input_off(o));
    if any_tagged {
        return false;
    }
    let kv_align = if kv_f16 { 8 } else { 16 };
    if !q.is_multiple_of(16)
        || !out.is_multiple_of(16)
        || !k_off.is_multiple_of(kv_align)
        || !v.is_multiple_of(kv_align)
    {
        return false;
    }
    let n_part = sdpa_verify_m8_n_part(batch, heads, seq, kv_seq) as usize;
    let q_stride_part = (seq as usize).div_ceil(8) * 8;
    let total_elems = (batch as usize)
        .checked_mul(heads as usize)
        .and_then(|x| x.checked_mul(n_part))
        .and_then(|x| x.checked_mul(q_stride_part * 258));
    let Some(elems) = total_elems else {
        return false;
    };
    elems * std::mem::size_of::<f32>() <= crate::kernels::Kernels::SDPA_VERIFY_SCRATCH_BYTES
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sdpa_verify_m8_args(
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    seq_stride: u32,
    mask_kind: u32,
    window: u32,
    kv_seq: u32,
    kv_stride: u32,
    bhsd: u32,
    score_scale: f32,
    attn_logit_softcap: f32,
    kv_f16: bool,
) -> (SdpaVerifyM8Args, u32) {
    let _ = head_dim;
    let nkv = if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        heads
    } else {
        kv_heads
    };
    let gqa = heads / nkv;
    let use_h4 = gqa.is_multiple_of(4)
        && rlx_ir::env::var("RLX_METAL_SDPA_VERIFY_H4").as_deref() != Some("0");
    let heads_per_tg = if use_h4 {
        4
    } else if gqa.is_multiple_of(2) {
        2
    } else {
        1
    };
    let n_part = sdpa_verify_m8_n_part(batch, heads, seq, kv_seq);
    let q_stride_part = seq.div_ceil(8) * 8;
    let ml_off_elems = (batch as u64) * (heads as u64) * (n_part as u64) * (q_stride_part as u64) * 256;
    let args = SdpaVerifyM8Args {
        q_off: q as u64,
        k_off: k_off as u64,
        v_off: v as u64,
        m_off: mask as u64,
        o_off: out as u64,
        ml_off_elems,
        batch,
        seq_q: seq,
        heads,
        kv_heads: nkv,
        seq_k: kv_seq,
        q_stride: seq_stride,
        k_stride: kv_stride,
        mask_kind,
        bhsd,
        window,
        n_part,
        kv_f16: u32::from(kv_f16),
        score_scale,
        attn_softcap: attn_logit_softcap,
    };
    (args, heads_per_tg)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sdpa_verify_m8_d256(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: &crate::mtl::Buffer,
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    seq_stride: u32,
    mask_kind: u32,
    window: u32,
    kv_seq: u32,
    kv_stride: u32,
    bhsd: u32,
    score_scale: f32,
    attn_logit_softcap: f32,
    kv_f16: bool,
) {
    let (args, heads_per_tg) = build_sdpa_verify_m8_args(
        q,
        k_off,
        v,
        mask,
        out,
        batch,
        seq,
        heads,
        kv_heads,
        head_dim,
        seq_stride,
        mask_kind,
        window,
        kv_seq,
        kv_stride,
        bhsd,
        score_scale,
        attn_logit_softcap,
        kv_f16,
    );
    let args_sz = std::mem::size_of::<SdpaVerifyM8Args>() as u64;
    let (pipe, partial_threads) = if heads_per_tg == 4 {
        (&k.sdpa_verify_m8_partial_d256_h4, 256u64)
    } else {
        (&k.sdpa_verify_m8_partial_d256, 128u64)
    };
    enc.memory_barrier_buffers();
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(1, args_sz, &args as *const SdpaVerifyM8Args as *const _);
    enc.set_buffer(2, Some(scratch), 0);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: args.n_part as u64,
            height: (heads / heads_per_tg) as u64,
            depth: (batch * seq.div_ceil(8)) as u64,
        },
        crate::mtl::MTLSize {
            width: partial_threads,
            height: 1,
            depth: 1,
        },
    );
    enc.memory_barrier_buffers();
    enc.set_compute_pipeline_state(&k.sdpa_verify_m8_combine_d256);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(1, args_sz, &args as *const SdpaVerifyM8Args as *const _);
    enc.set_buffer(2, Some(scratch), 0);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (batch as u64) * (heads as u64) * (seq as u64),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.memory_barrier_buffers();
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sdpa(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    v_head_dim: u32,
    dt: crate::thunk::HalfFlag,
    seq_stride: u32,
    mask_kind: u32,
    window: u32,
    kv_seq: u32,
    kv_stride: u32,
    bhsd: u32,
    score_scale: f32,
    attn_logit_softcap: f32,
    kv_f16: bool,
) {
    // The kernels read these as constants right after `window`. Sentinel
    // `0.0` keeps the existing default (`1/sqrt(head_dim)`, no softcap).
    // Honour caller's score_scale (Gemma 4 sets 1.0); pass 0.0 (sentinel)
    // so the kernel computes the default itself. This matches the
    // historical MSL behaviour where `score_scale` was nonexistent.
    let kernel_score_scale: f32 = score_scale;
    let kernel_softcap: f32 = attn_logit_softcap;
    let kv_heads = if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        heads
    } else {
        kv_heads
    };
    // V/output per-head width (== head_dim for symmetric SDPA). Packed into the
    // high 32 bits of the SdpaOffsets kv_heads slot so no extra arg-table slot
    // is needed (the Metal arg-table aliases individual set_bytes past index 16).
    let v_head_dim = if v_head_dim == 0 {
        head_dim
    } else {
        v_head_dim
    };
    let kv_v_pack: u64 = (kv_heads as u64) | ((v_head_dim as u64) << 32);
    use crate::thunk::HalfFlag;
    // The two-pass `sdpa` / `sdpa_h` kernels store an [seq, seq] scores
    // matrix in threadgroup memory (`scores[64*64]`); they're correct
    // only for self-attention prefill where Lq == Lk and seq ≤ 64.
    // For longer sequences (e.g. NomicVision's seq=257
    // = 256 patches + 1 CLS) we route to `sdpa_long`, an online-softmax
    // FA-v1 variant that's O(D) memory per query row and scales to any
    // seq length. Also route decode steps (Lq=1, Lk=past+1) through
    // `sdpa_long` — the rectangular `sdpa` TG scores buffer is sized for
    // self-attention prefill; bucketed decode must use the online kernel.
    // F16 input/output isn't supported by sdpa_long yet —
    // that path falls through and would hit the seq-64 ceiling; today
    // no f16-tagged graph hits seq>64 in production.
    if matches!(dt, HalfFlag::F32) && (seq > 64 || kv_seq > 64 || kv_seq != seq) {
        // Pick between the scalar online-softmax (`sdpa_long`) and the
        // tile-based flash-attention (`sdpa_fa_f32`). FA amortizes K/V
        // reads across an 8-query tile via threadgroup memory, so it
        // wins over `sdpa_long` (~35% faster) when Lk dominates. It
        // still lags MPSGraph's batched matmul decomp for SAM3 image
        // CA (Lq=201, Lk=5184, dh=16) because MPSGraph uses
        // simdgroup_float8x8 internally; opt-in via `RLX_METAL_FA=1`
        // for benchmarking until the kernel is upgraded to use
        // simdgroup matrix primitives.
        // sdpa_fa_f32 is symmetric-only (no v_head_dim path); asymmetric MLA
        // (head_dim=192) can't reach it anyway (head_dim<=32 gate).
        let use_fa = kv_seq >= 256
            && head_dim <= 32
            && v_head_dim == head_dim
            && rlx_ir::env::flag("RLX_METAL_FA");
        // The one-query kernels read an additive bias (mask kind 3) as
        // `[B, H, 1, Lk]`. They once had no bias branch and attended to every
        // key; `sdpa_long`, the fallback that applied it, ran one thread per
        // head and cost ~50 ms per call at Lk = 2048.
        let use_decode_m1 = seq == 1
            && kv_seq != seq
            && head_dim <= 512
            && rlx_ir::env::var("RLX_METAL_SDPA_DECODE_M1").as_deref() != Some("0");
        // New prefill parallelizations (opt-in A/B). Both share sdpa_long's arg
        // layout (SdpaOffsets @ buffer 17); only the grid/threadgroup shape and
        // pipeline differ. Gated to Lq>1 (prefill) so decode still uses decode_m1.
        let use_mma = seq > 1
            && head_dim <= 64
            && v_head_dim <= 64
            && head_dim.is_multiple_of(8)
            && v_head_dim % 8 == 0
            && rlx_ir::env::flag("RLX_METAL_SDPA_MMA");
        let use_fa2 = seq > 1
            && !use_mma
            && head_dim <= 64
            && v_head_dim <= 64
            && rlx_ir::env::flag("RLX_METAL_SDPA_FA2");
        let use_splitk = seq > 1
            && !use_fa2
            && !use_mma
            && head_dim <= 128
            && v_head_dim <= 128
            && rlx_ir::env::flag("RLX_METAL_SDPA_SPLITK");
        // Tiled flash-attention prefill (fixes O(seq²) sdpa_long at head_dim=128).
        // Default for multi-row F32 prefill; the K/V tile is staged to tg memory
        // (≈Br× less DRAM than sdpa_long). Handles causal / padding / sliding /
        // additive bias / no mask (a speculative check's bias ran 25× slower in
        // sdpa_long, one thread per head). Off with RLX_METAL_PREFILL_FA=0.
        // FlashAttention-2-style prefill (`sdpa_prefill_fa2_d{64,128}`): 32 query
        // rows per threadgroup with Q and O in simdgroup-matrix registers. 3-6×
        // the scalar/MMA `sdpa_prefill_fa` at head_dim 128 over long sequences;
        // same masks and layouts. Symmetric head_dim 64 or 128 only; short
        // queries keep the 8-row kernel. Off with RLX_METAL_PREFILL_FA2=0.
        let use_prefill_fa2 = seq >= 16
            && !use_mma
            && !use_fa2
            && !use_splitk
            && !use_fa
            && matches!(dt, HalfFlag::F32)
            && (head_dim == 256 || head_dim == 128 || head_dim == 64)
            && (v_head_dim == 0 || v_head_dim == head_dim)
            // float4 row loads/stores: every operand 16-byte aligned.
            && [q, k_off, v, out].iter().all(|o| o % 16 == 0)
            && rlx_ir::env::var("RLX_METAL_PREFILL_FA2").as_deref() != Some("0");
        // `sdpa_prefill_fa3_d64`: the head_dim-64 FA2 kernel with K and V in
        // separate tiles (two barriers per key step instead of four), exp2
        // softmax, per-key mask. Opt-in while it is measured.
        let fa3_mode = rlx_ir::env::var("RLX_METAL_PREFILL_FA3");
        let use_prefill_fa3 = use_prefill_fa2
            && head_dim == 64
            && matches!(fa3_mode.as_deref(), Some("1") | Some("64"));
        // `=64`: 64 query rows per threadgroup (8 simdgroups).
        let fa3_rows: u32 = if fa3_mode.as_deref() == Some("64") {
            64
        } else {
            32
        };
        let use_prefill_fa = seq > 1
            && !use_prefill_fa2
            && !use_mma
            && !use_fa2
            && !use_splitk
            && !use_fa
            && matches!(dt, HalfFlag::F32)
            && head_dim <= 128
            && v_head_dim <= 128
            && rlx_ir::env::var("RLX_METAL_PREFILL_FA").as_deref() != Some("0");
        // simdgroup-MMA variant (score/PV matmuls on the Apple tensor units).
        // Opt-in (RLX_METAL_PREFILL_FA_MMA=1): measured a WASH vs the scalar FA
        // at head_dim=128 — the kernel is barrier/softmax-bound, not matmul-bound,
        // so the tensor units have nothing to bite on. Kept for other shapes/HW.
        let use_prefill_fa_mma = use_prefill_fa
            && head_dim.is_multiple_of(8)
            && v_head_dim.is_multiple_of(8)
            && rlx_ir::env::var("RLX_METAL_PREFILL_FA_MMA").as_deref() == Some("1");
        // head_dim=256 prefill (qwen3.5): none of the FA paths above apply
        // (head_dim>128), so it fell to `sdpa_long` at 1 thread/tg (single-threaded
        // per head → 55% of TTFT). Route it to the head-dim-split prefill kernel
        // (32 lanes each own head_dim/32 dims, per-key simd_sum). F32 only,
        // dims %32-aligned; off with RLX_METAL_PREFILL_HD256=0.
        // The kernel's per-lane registers hold head_dim/32 values, sized for
        // head_dim <= 512 (`MAX_DPL`); wider heads fall through to sdpa_long.
        let use_prefill_hd256 = seq > 1
            && head_dim > 128
            && head_dim <= 512
            && v_head_dim <= 512
            && head_dim.is_multiple_of(32)
            && v_head_dim.is_multiple_of(32)
            && matches!(dt, HalfFlag::F32)
            && rlx_ir::env::var("RLX_METAL_PREFILL_HD256").as_deref() != Some("0");
        let pipeline = if use_mma {
            &k.sdpa_mma
        } else if use_fa2 {
            &k.sdpa_fa2
        } else if use_splitk {
            &k.sdpa_splitk
        } else if use_fa {
            if seq > 1 {
                crate::prefill_stats::record_sdpa_prefill_fa();
            }
            &k.sdpa_fa_f32
        } else if use_prefill_fa2 {
            crate::prefill_stats::record_sdpa_prefill_fa();
            if head_dim == 256 {
                &k.sdpa_prefill_fa2_d256
            } else if head_dim == 128 {
                &k.sdpa_prefill_fa2_d128
            } else if use_prefill_fa3 && fa3_rows == 64 {
                &k.sdpa_prefill_fa3_d64_q64
            } else if use_prefill_fa3 {
                &k.sdpa_prefill_fa3_d64
            } else {
                &k.sdpa_prefill_fa2_d64
            }
        } else if use_prefill_fa {
            crate::prefill_stats::record_sdpa_prefill_fa();
            if use_prefill_fa_mma {
                &k.sdpa_prefill_fa_mma
            } else {
                &k.sdpa_prefill_fa
            }
        } else if use_prefill_hd256 {
            &k.sdpa_prefill_hd256
        } else if use_decode_m1 {
            // F16-resident KV cache: read K/V as half (f32 Q/accum/out).
            if kv_f16 {
                &k.sdpa_decode_m1_f16kv
            } else {
                &k.sdpa_decode_m1
            }
        } else if seq > 1 && rlx_ir::env::flag("RLX_METAL_SDPA_OCCPAD") {
            crate::prefill_stats::record_sdpa_long();
            // Occupancy probe: sdpa_long + 20 KB dummy tgMem (same work, lower occupancy).
            &k.sdpa_long_occpad
        } else {
            if seq > 1 {
                crate::prefill_stats::record_sdpa_long();
            }
            &k.sdpa_long
        };
        if rlx_ir::env::flag("RLX_METAL_ATTN_TRACE") {
            let chosen = [
                (use_mma, "sdpa_mma"),
                (use_fa2, "sdpa_fa2"),
                (use_splitk, "sdpa_splitk"),
                (use_fa, "sdpa_fa_f32"),
                (use_prefill_fa3, "sdpa_prefill_fa3_d64"),
                (use_prefill_fa2, "sdpa_prefill_fa2"),
                (use_prefill_fa, "sdpa_prefill_fa"),
                (use_prefill_hd256, "sdpa_prefill_hd256"),
                (use_decode_m1, "sdpa_decode_m1"),
            ]
            .iter()
            .find(|(on, _)| *on)
            .map_or("sdpa_long", |(_, n)| n);
            eprintln!(
                "[metal-attn] encode_sdpa kernel={chosen} seq={seq} kv_seq={kv_seq} head_dim={head_dim}"
            );
        }
        enc.set_compute_pipeline_state(pipeline);
        // Bind to arena base (offset 0) and pass byte offsets via inline
        // constants — large `set_buffer` offsets silently lose kernel writes
        // on M-series at offsets ≥ ~4 GB (task #50, same pattern as the
        // non-long `sdpa` path below).
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_buffer(1, Some(buffer), 0);
        enc.set_buffer(2, Some(buffer), 0);
        enc.set_buffer(3, Some(buffer), 0);
        enc.set_buffer(4, Some(buffer), 0);
        enc.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &batch as *const u32 as *const _,
        );
        if use_decode_m1 {
            enc.set_bytes(
                6,
                std::mem::size_of::<u32>() as u64,
                &heads as *const u32 as *const _,
            );
            enc.set_bytes(
                7,
                std::mem::size_of::<u32>() as u64,
                &head_dim as *const u32 as *const _,
            );
            enc.set_bytes(
                8,
                std::mem::size_of::<u32>() as u64,
                &seq_stride as *const u32 as *const _,
            );
            enc.set_bytes(
                9,
                std::mem::size_of::<u32>() as u64,
                &mask_kind as *const u32 as *const _,
            );
            enc.set_bytes(
                10,
                std::mem::size_of::<u32>() as u64,
                &kv_seq as *const u32 as *const _,
            );
            enc.set_bytes(
                11,
                std::mem::size_of::<u32>() as u64,
                &kv_stride as *const u32 as *const _,
            );
            enc.set_bytes(
                12,
                std::mem::size_of::<u32>() as u64,
                &bhsd as *const u32 as *const _,
            );
            enc.set_bytes(
                13,
                std::mem::size_of::<u32>() as u64,
                &window as *const u32 as *const _,
            );
            enc.set_bytes(
                14,
                std::mem::size_of::<f32>() as u64,
                &kernel_score_scale as *const f32 as *const _,
            );
            enc.set_bytes(
                15,
                std::mem::size_of::<f32>() as u64,
                &kernel_softcap as *const f32 as *const _,
            );
            let long_offs_pack: [u64; 6] = [
                q as u64,
                k_off as u64,
                v as u64,
                mask as u64,
                out as u64,
                // slot 5: low 32b = kv_heads, high 32b = v_head_dim (SdpaOffsets)
                kv_v_pack,
            ];
            enc.set_bytes(
                16,
                (6 * std::mem::size_of::<u64>()) as u64,
                long_offs_pack.as_ptr() as *const _,
            );
            let n_tg = (batch as u64) * (heads as u64);
            // Split-K decode: 32 threads/head (see sdpa_decode_m1). Larger
            // head_dim falls back to tid==0 inside the kernel.
            let threads_per_tg: u64 = if head_dim <= 128 { 32 } else { 1 };
            let grid = crate::mtl::MTLSize {
                width: n_tg,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: threads_per_tg,
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
            return;
        }
        // sdpa_long / FA path — also pass kv_heads at buffer 17.
        enc.set_bytes(
            6,
            std::mem::size_of::<u32>() as u64,
            &seq as *const u32 as *const _,
        );
        enc.set_bytes(
            7,
            std::mem::size_of::<u32>() as u64,
            &heads as *const u32 as *const _,
        );
        enc.set_bytes(
            8,
            std::mem::size_of::<u32>() as u64,
            &head_dim as *const u32 as *const _,
        );
        enc.set_bytes(
            9,
            std::mem::size_of::<u32>() as u64,
            &seq_stride as *const u32 as *const _,
        );
        enc.set_bytes(
            10,
            std::mem::size_of::<u32>() as u64,
            &mask_kind as *const u32 as *const _,
        );
        enc.set_bytes(
            11,
            std::mem::size_of::<u32>() as u64,
            &kv_seq as *const u32 as *const _,
        );
        enc.set_bytes(
            12,
            std::mem::size_of::<u32>() as u64,
            &kv_stride as *const u32 as *const _,
        );
        enc.set_bytes(
            13,
            std::mem::size_of::<u32>() as u64,
            &bhsd as *const u32 as *const _,
        );
        enc.set_bytes(
            14,
            std::mem::size_of::<u32>() as u64,
            &window as *const u32 as *const _,
        );
        enc.set_bytes(
            15,
            std::mem::size_of::<f32>() as u64,
            &kernel_score_scale as *const f32 as *const _,
        );
        enc.set_bytes(
            16,
            std::mem::size_of::<f32>() as u64,
            &kernel_softcap as *const f32 as *const _,
        );
        let long_offs_pack: [u64; 6] = [
            q as u64,
            k_off as u64,
            v as u64,
            mask as u64,
            out as u64,
            kv_v_pack,
        ];
        enc.set_bytes(
            17,
            (6 * std::mem::size_of::<u64>()) as u64,
            long_offs_pack.as_ptr() as *const _,
        );
        // GQA for long/FA is in SdpaOffsets.kv_heads (FA still indexes as MHA
        // until that kernel grows a kv_heads path — decode_m1 is the hot path).
        if use_fa2 || use_mma {
            // Br=8 query rows per threadgroup. grid = (q_tiles, H, B).
            // fa2 = 64 threads (thread-parallel matmul); mma = 32 (one simdgroup).
            const BR: u32 = 8;
            let q_tiles = seq.div_ceil(BR);
            let grid = crate::mtl::MTLSize {
                width: q_tiles as u64,
                height: heads as u64,
                depth: batch as u64,
            };
            let tg = crate::mtl::MTLSize {
                width: if use_mma { 32 } else { 64 },
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else if use_splitk {
            // One SIMD group (32 threads) per (batch, head, query-row).
            let n_rows = (batch as u64) * (heads as u64) * (seq as u64);
            let grid = crate::mtl::MTLSize {
                width: n_rows,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else if use_fa {
            const BR: u32 = 8;
            let q_tiles = seq.div_ceil(BR);
            let grid = crate::mtl::MTLSize {
                width: q_tiles as u64,
                height: heads as u64,
                depth: batch as u64,
            };
            let tg = crate::mtl::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else if use_prefill_fa2 {
            // 32 query rows (4 simdgroups x 8) per threadgroup; FA3 at 64
            // rows uses 8 simdgroups; head_dim=256 uses 16 query rows (2x4 warps, 256 threads),
            // or 4 heads x 8 query rows (GQA-4 shared-KV, 256 threads) when gqa % 4 == 0.
            if head_dim == 256 {
                let grid = crate::mtl::MTLSize {
                    width: seq.div_ceil(16) as u64,
                    height: heads as u64,
                    depth: batch as u64,
                };
                let tg = crate::mtl::MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                enc.dispatch_thread_groups(grid, tg);
            } else {
                let rows = if use_prefill_fa3 { fa3_rows } else { 32 };
                let grid = crate::mtl::MTLSize {
                    width: seq.div_ceil(rows) as u64,
                    height: heads as u64,
                    depth: batch as u64,
                };
                let tg = crate::mtl::MTLSize {
                    width: (rows * 4) as u64,
                    height: 1,
                    depth: 1,
                };
                enc.dispatch_thread_groups(grid, tg);
            }
        } else if use_prefill_fa {
            // Br=8 query rows per threadgroup; grid = (q_tiles, heads, batch).
            // Scalar variant: 128 threads to stage the K/V tiles. MMA variant:
            // 32 threads (one simdgroup owns the tensor-unit matmuls).
            const BR: u32 = 8;
            let q_tiles = seq.div_ceil(BR);
            let grid = crate::mtl::MTLSize {
                width: q_tiles as u64,
                height: heads as u64,
                depth: batch as u64,
            };
            let tg = crate::mtl::MTLSize {
                width: 128, // 4 simdgroups: staging/scalar use all; MMA distributes
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else if use_prefill_hd256 {
            // One SIMD group (32 threads) per (batch, head, query row) —
            // head-dim-split flash for head_dim>128 (replaces sdpa_long's 1-thread
            // fallback). Same grid as the splitk decode path.
            let n_rows = (batch as u64) * (heads as u64) * (seq as u64);
            let grid = crate::mtl::MTLSize {
                width: n_rows,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else {
            let total = (batch as u64) * (heads as u64) * (seq as u64);
            let grid = crate::mtl::MTLSize {
                width: total,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 64.min(total).max(1),
                height: 1,
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
        return;
    }
    // `sdpa_simd` = SIMD-group-parallel softmax variant of `sdpa` (same
    // dispatch: 32 threads/tg == 1 SIMD group). Opt-in for A/B while validated;
    // once proven it can become the default seq<=64 f32 path.
    let use_simd = matches!(dt, HalfFlag::F32) && rlx_ir::env::flag("RLX_METAL_SDPA_SIMD");
    // f16-scores variant: half the threadgroup memory (8 KiB) for higher
    // occupancy; f32 accumulation preserved. Requires seq<=64 (the [64,64] TG
    // scores buffer). Opt-in via RLX_METAL_SDPA_H16 (implies SIMD softmax).
    let use_h16 = matches!(dt, HalfFlag::F32)
        && rlx_ir::env::flag("RLX_METAL_SDPA_H16")
        && seq <= 64
        && kv_seq <= 64;
    let pipeline = match dt {
        HalfFlag::F32 if use_h16 => &k.sdpa_simd_h16,
        HalfFlag::F32 if use_simd => &k.sdpa_simd,
        HalfFlag::F32 => &k.sdpa,
        HalfFlag::F16 => &k.sdpa_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    // 12B Q4 GGUF activations sit at arena offsets > 4 GB. `set_buffer`'s
    // `offset` param is NSUInteger (64-bit) so the API takes it, but in
    // practice writes from kernels bound this way silently get dropped
    // (task #50 — sentinel `OUT[i]=7.0` doesn't reach the slot, even
    // though CPU writes at the same byte offset DO show up). Workaround:
    // bind to (buffer, 0) and pass byte offsets as ulong constants; the
    // kernel adds them itself. Q4K dequant uses this pattern and works
    // for offsets ≥ 14 GB.
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(1, Some(buffer), 0);
    enc.set_buffer(2, Some(buffer), 0);
    enc.set_buffer(3, Some(buffer), 0);
    enc.set_buffer(4, Some(buffer), 0);
    let q_off = q as u64;
    let k_off_u = k_off as u64;
    let v_off = v as u64;
    let m_off = mask as u64;
    let o_off = out as u64;
    enc.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        &batch as *const u32 as *const _,
    );
    enc.set_bytes(
        6,
        std::mem::size_of::<u32>() as u64,
        &seq as *const u32 as *const _,
    );
    enc.set_bytes(
        7,
        std::mem::size_of::<u32>() as u64,
        &heads as *const u32 as *const _,
    );
    enc.set_bytes(
        8,
        std::mem::size_of::<u32>() as u64,
        &head_dim as *const u32 as *const _,
    );
    enc.set_bytes(
        9,
        std::mem::size_of::<u32>() as u64,
        &seq_stride as *const u32 as *const _,
    );
    enc.set_bytes(
        10,
        std::mem::size_of::<u32>() as u64,
        &mask_kind as *const u32 as *const _,
    );
    enc.set_bytes(
        11,
        std::mem::size_of::<u32>() as u64,
        &kv_seq as *const u32 as *const _,
    );
    enc.set_bytes(
        12,
        std::mem::size_of::<u32>() as u64,
        &kv_stride as *const u32 as *const _,
    );
    enc.set_bytes(
        13,
        std::mem::size_of::<u32>() as u64,
        &bhsd as *const u32 as *const _,
    );
    enc.set_bytes(
        14,
        std::mem::size_of::<u32>() as u64,
        &window as *const u32 as *const _,
    );
    enc.set_bytes(
        15,
        std::mem::size_of::<f32>() as u64,
        &kernel_score_scale as *const f32 as *const _,
    );
    enc.set_bytes(
        16,
        std::mem::size_of::<f32>() as u64,
        &kernel_softcap as *const f32 as *const _,
    );
    // Pack 5 byte-offsets into one inline-constant buffer (5×u64 = 40 bytes).
    // Setting them individually at buffer indices 17..21 turned out to bind
    // the SAME value to all five slots — Metal's argument table seemed to
    // alias them past index 16. Packing into one struct sidesteps that
    // (task #50, post-u64 dequant fix).
    let offs_pack: [u64; 6] = [q_off, k_off_u, v_off, m_off, o_off, kv_v_pack];
    enc.set_bytes(
        17,
        (6 * std::mem::size_of::<u64>()) as u64,
        offs_pack.as_ptr() as *const _,
    );
    let tg_count = crate::mtl::MTLSize {
        width: (batch * heads) as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(tg_count, tg);
}

/// Native block-quantized (int8 / int4) weight matmul over the unified-memory
/// arena. `out[m,n] = x[m,k] @ dequant(wq)`, one GPU thread per output element.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
    block_size: u32,
    asym: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(5, sz, &m as *const u32 as *const _);
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    enc.set_bytes(8, sz, &block_size as *const u32 as *const _);
    enc.set_bytes(9, sz, &asym as *const u32 as *const _);
    let total = (m * n) as u64;
    let grid = crate::mtl::MTLSize {
        width: total,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: total.min(256),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul_fp8(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
    e5m2: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(5, sz, &m as *const u32 as *const _);
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    enc.set_bytes(8, sz, &e5m2 as *const u32 as *const _);
    let total = (m * n) as u64;
    let grid = crate::mtl::MTLSize {
        width: total,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: total.min(256),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul_nvfp4(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    global_scale: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
) {
    use rlx_ir::NVFP4_GROUP_SIZE;
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), global_scale as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(5, sz, &m as *const u32 as *const _);
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    let gs = NVFP4_GROUP_SIZE as u32;
    enc.set_bytes(8, sz, &gs as *const u32 as *const _);
    let total = (m * n) as u64;
    let grid = crate::mtl::MTLSize {
        width: total,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: total.min(256),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// MxFp4x2 two-level residual E2M1 fused decode-matmul (`dequant_matmul_mxfp4x2`
/// MSL kernel). `w_q`=[plane0|plane1] nibbles, `scale`=[s0|s1] f32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul_mxfp4x2(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
    group: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(4, sz, &m as *const u32 as *const _);
    enc.set_bytes(5, sz, &k as *const u32 as *const _);
    enc.set_bytes(6, sz, &n as *const u32 as *const _);
    enc.set_bytes(7, sz, &group as *const u32 as *const _);
    let total = (m * n) as u64;
    let grid = crate::mtl::MTLSize {
        width: total,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: total.min(256),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Prefill GEMM (`m > 1`): one threadgroup per `(col, row_tile)`;
/// threads split K and stage an X tile in threadgroup memory.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul_mlx_gemm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    bits: u32,
    group_size: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(5, sz, &m as *const u32 as *const _);
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    enc.set_bytes(8, sz, &kind as *const u32 as *const _);
    enc.set_bytes(9, sz, &bits as *const u32 as *const _);
    enc.set_bytes(10, sz, &group_size as *const u32 as *const _);
    let n_row_tiles = m.div_ceil(8);
    let total = (n * n_row_tiles) as u64;
    let grid = crate::mtl::MTLSize {
        width: total,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Decode GEMV (`m == 1`): one threadgroup per output column.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul_mlx_gemv(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    k: u32,
    n: u32,
    kind: u32,
    bits: u32,
    group_size: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(5, sz, &k as *const u32 as *const _);
    enc.set_bytes(6, sz, &n as *const u32 as *const _);
    enc.set_bytes(7, sz, &kind as *const u32 as *const _);
    enc.set_bytes(8, sz, &bits as *const u32 as *const _);
    enc.set_bytes(9, sz, &group_size as *const u32 as *const _);
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    let grid = crate::mtl::MTLSize {
        width: n as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Native MoE expert GEMV (m==1): like [`encode_dequant_matmul_mlx_gemv`] plus the
/// `e_idx` buffer + `slab_bytes` so the kernel offsets into the stacked expert slab.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_grouped_dequant_matmul_mlx_gemv(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    e_idx: usize,
    k: u32,
    n: u32,
    kind: u32,
    bits: u32,
    group_size: u32,
    slab_bytes: u32,
    scale_bf16: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    enc.set_buffer(5, Some(buffer), e_idx as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    enc.set_bytes(8, sz, &kind as *const u32 as *const _);
    enc.set_bytes(9, sz, &bits as *const u32 as *const _);
    enc.set_bytes(10, sz, &group_size as *const u32 as *const _);
    enc.set_bytes(11, sz, &slab_bytes as *const u32 as *const _);
    enc.set_bytes(12, sz, &scale_bf16 as *const u32 as *const _);
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    let grid = crate::mtl::MTLSize {
        width: n as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Native MoE expert prefill GEMM (m>1): per-row expert via `e_idx` + `slab_bytes`.
/// One threadgroup per (col, row_tile of 8).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_grouped_dequant_matmul_mlx_gemm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    e_idx: usize,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    bits: u32,
    group_size: u32,
    slab_bytes: u32,
    scale_bf16: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    enc.set_buffer(5, Some(buffer), e_idx as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(6, sz, &m as *const u32 as *const _);
    enc.set_bytes(7, sz, &k as *const u32 as *const _);
    enc.set_bytes(8, sz, &n as *const u32 as *const _);
    enc.set_bytes(9, sz, &kind as *const u32 as *const _);
    enc.set_bytes(10, sz, &bits as *const u32 as *const _);
    enc.set_bytes(11, sz, &group_size as *const u32 as *const _);
    enc.set_bytes(12, sz, &slab_bytes as *const u32 as *const _);
    enc.set_bytes(13, sz, &scale_bf16 as *const u32 as *const _);
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    let n_row_tiles = m.div_ceil(8);
    let grid = crate::mtl::MTLSize {
        width: (n * n_row_tiles) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Fast coalesced 32-lane simdgroup dense `MlxAffine4_g64` (`k % 64 == 0`, 0 SMEM).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mlx_affine4_g64_dense(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    kernels: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
    force_gemv: bool,
) {
    let sz = std::mem::size_of::<u32>() as u64;
    if m == 1 || force_gemv {
        let f = std::mem::size_of::<f32>();
        enc.set_compute_pipeline_state(&kernels.mlx_affine4_g64_mv_f32_sg);
        enc.set_buffer(1, Some(buffer), w_q as u64);
        enc.set_buffer(2, Some(buffer), scale as u64);
        enc.set_buffer(3, Some(buffer), zp as u64);
        enc.set_bytes(5, sz, &k as *const u32 as *const _);
        enc.set_bytes(6, sz, &n as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: (n as u64).div_ceil(8),
            height: 1,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        };
        for r in 0..(m as usize) {
            enc.set_buffer(0, Some(buffer), (x + r * (k as usize) * f) as u64);
            enc.set_buffer(4, Some(buffer), (dst + r * (n as usize) * f) as u64);
            enc.dispatch_thread_groups(grid, tg);
        }
        return;
    }
    let pipe = if m <= 4 {
        &kernels.mlx_affine4_g64_mm_f32_sg_tm4
    } else {
        &kernels.mlx_affine4_g64_mm_f32_sg_tm8
    };
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    enc.set_bytes(5, sz, &m as *const u32 as *const _);
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: if m <= 4 {
            (n as u64).div_ceil(8)
        } else {
            (n as u64).div_ceil(4)
        },
        height: if m <= 4 { 1 } else { m.div_ceil(8) as u64 },
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 128,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Fast coalesced 32-lane simdgroup grouped MoE `MlxAffine4_g64` (`k % 64 == 0`, any `m >= 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_grouped_mlx_affine4_g64(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    kernels: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    e_idx: usize,
    m: u32,
    k: u32,
    n: u32,
    slab_bytes: u32,
    scale_bf16: u32,
) {
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_compute_pipeline_state(&kernels.grouped_mlx_affine4_g64_sg);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    enc.set_buffer(5, Some(buffer), e_idx as u64);
    enc.set_bytes(6, sz, &m as *const u32 as *const _);
    enc.set_bytes(7, sz, &k as *const u32 as *const _);
    enc.set_bytes(8, sz, &n as *const u32 as *const _);
    enc.set_bytes(9, sz, &slab_bytes as *const u32 as *const _);
    enc.set_bytes(10, sz, &scale_bf16 as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: (n as u64).div_ceil(8),
        height: m as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 128,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

pub(crate) fn encode_rope(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    cos: usize,
    sin: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    hidden: u32,
    head_dim: u32,
    n_rot: u32,
    dt: crate::thunk::HalfFlag,
    src_row_stride: u32,
    seq_stride: u32,
    cos_per_token: bool,
    interleaved: bool,
    cos_row_stride: u32,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.rope,
        HalfFlag::F16 => &k.rope_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), cos as u64);
    enc.set_buffer(2, Some(buffer), sin as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &batch as *const u32 as *const _,
    );
    enc.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        &seq as *const u32 as *const _,
    );
    enc.set_bytes(
        6,
        std::mem::size_of::<u32>() as u64,
        &hidden as *const u32 as *const _,
    );
    enc.set_bytes(
        7,
        std::mem::size_of::<u32>() as u64,
        &head_dim as *const u32 as *const _,
    );
    enc.set_bytes(
        8,
        std::mem::size_of::<u32>() as u64,
        &src_row_stride as *const u32 as *const _,
    );
    enc.set_bytes(
        9,
        std::mem::size_of::<u32>() as u64,
        &seq_stride as *const u32 as *const _,
    );
    enc.set_bytes(
        10,
        std::mem::size_of::<u32>() as u64,
        &n_rot as *const u32 as *const _,
    );
    let cos_per_token_u32: u32 = cos_per_token as u32;
    enc.set_bytes(
        11,
        std::mem::size_of::<u32>() as u64,
        &cos_per_token_u32 as *const u32 as *const _,
    );
    let interleaved_u32: u32 = interleaved as u32;
    enc.set_bytes(
        12,
        std::mem::size_of::<u32>() as u64,
        &interleaved_u32 as *const u32 as *const _,
    );
    enc.set_bytes(
        13,
        std::mem::size_of::<u32>() as u64,
        &cos_row_stride as *const u32 as *const _,
    );
    let nh = hidden / head_dim;
    let grid = crate::mtl::MTLSize {
        width: head_dim as u64,
        height: nh as u64,
        depth: (batch * seq) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: head_dim.min(16) as u64,
        height: nh.min(8) as u64,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_rms_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    g: usize,
    b: usize,
    dst: usize,
    rows: u32,
    h: u32,
    eps: f32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.rms_norm,
        HalfFlag::F16 => &k.rms_norm_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    // Task #50: arena base + byte offsets for activations past 4 GB.
    enc.set_buffer(0, Some(buffer), 0);
    let src_u64 = src as u64;
    let g_u64 = g as u64;
    let b_u64 = b as u64;
    let dst_u64 = dst as u64;
    enc.set_bytes(1, 8, &src_u64 as *const u64 as *const _);
    enc.set_bytes(2, 8, &g_u64 as *const u64 as *const _);
    enc.set_bytes(3, 8, &b_u64 as *const u64 as *const _);
    enc.set_bytes(4, 8, &dst_u64 as *const u64 as *const _);
    enc.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    enc.set_bytes(
        6,
        std::mem::size_of::<f32>() as u64,
        &eps as *const f32 as *const _,
    );
    // One threadgroup per row; power-of-2 tg size for reduction (see encode_layer_norm).
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let grid = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// ggml `L2_NORM` over the last dim: `out = x / max(sqrt(sum(x²)), eps)`.
/// One threadgroup per row with a power-of-2 reduction — same dispatch shape as
/// [`encode_rms_norm`]. `eps_src` is an arena *offset*, not a value: eps
/// originates as a `Constant` node, so it is only known at run time.
pub(crate) fn encode_l2_norm_lastdim(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    eps_src: usize,
    dst: usize,
    rows: u32,
    h: u32,
    denom_out: usize,
) {
    enc.set_compute_pipeline_state(&k.l2_norm_lastdim);
    enc.set_buffer(0, Some(buffer), 0);
    let src_u64 = src as u64;
    let eps_u64 = eps_src as u64;
    let dst_u64 = dst as u64;
    enc.set_bytes(1, 8, &src_u64 as *const u64 as *const _);
    enc.set_bytes(2, 8, &eps_u64 as *const u64 as *const _);
    enc.set_bytes(3, 8, &dst_u64 as *const u64 as *const _);
    // `ULONG_MAX` tells the kernel not to emit the per-row denominator.
    let denom_u64 = if denom_out == crate::thunk::SENTINEL_OFF {
        u64::MAX
    } else {
        denom_out as u64
    };
    enc.set_bytes(5, 8, &denom_u64 as *const u64 as *const _);
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let grid = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

pub(crate) fn encode_ada_layer_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    scale: usize,
    shift: usize,
    out: usize,
    rows: u32,
    h: u32,
    eps: f32,
    layer_norm: bool,
    lead_pack: &[u32; 17],
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F16 => &k.ada_layer_norm_h,
        HalfFlag::F32 => &k.ada_layer_norm,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), scale as u64);
    enc.set_buffer(2, Some(buffer), shift as u64);
    enc.set_buffer(3, Some(buffer), out as u64);
    enc.set_bytes(4, 4, &h as *const u32 as *const _);
    enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    let ln: u32 = u32::from(layer_norm);
    enc.set_bytes(6, 4, &ln as *const u32 as *const _);
    enc.set_bytes(
        7,
        (lead_pack.len() * std::mem::size_of::<u32>()) as u64,
        lead_pack.as_ptr() as *const _,
    );
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_gated_residual(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    y: usize,
    gate: usize,
    out: usize,
    rows: u32,
    h: u32,
    lead_pack: &[u32; 17],
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let use_vec4 = matches!(dt, HalfFlag::F32) && h % 4 == 0 && ((x | y | gate | out) & 15) == 0;
    let pipeline = if use_vec4 {
        &k.gated_residual_vec4
    } else {
        match dt {
            HalfFlag::F16 => &k.gated_residual_h,
            HalfFlag::F32 => &k.gated_residual,
        }
    };
    let h_arg = if use_vec4 { h / 4 } else { h };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), y as u64);
    enc.set_buffer(2, Some(buffer), gate as u64);
    enc.set_buffer(3, Some(buffer), out as u64);
    enc.set_bytes(4, 4, &h_arg as *const u32 as *const _);
    enc.set_bytes(
        5,
        (lead_pack.len() * std::mem::size_of::<u32>()) as u64,
        lead_pack.as_ptr() as *const _,
    );
    let n = rows.saturating_mul(h_arg);
    let tg_w = pipeline.thread_execution_width().min(n as u64).max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: n as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_ada_layer_norm_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    scale: usize,
    dy: usize,
    out: usize,
    h: u32,
    eps: f32,
    layer_norm: bool,
    seq_per_mod: u32,
    mod_rows: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F16 => &k.ada_layer_norm_backward_h,
        HalfFlag::F32 => &k.ada_layer_norm_backward,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), scale as u64);
    enc.set_buffer(2, Some(buffer), dy as u64);
    enc.set_buffer(3, Some(buffer), out as u64);
    enc.set_bytes(4, 4, &h as *const u32 as *const _);
    enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    let ln: u32 = u32::from(layer_norm);
    enc.set_bytes(6, 4, &ln as *const u32 as *const _);
    enc.set_bytes(7, 4, &seq_per_mod as *const u32 as *const _);
    enc.set_bytes(8, 4, &mod_rows as *const u32 as *const _);
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: mod_rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_gated_residual_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    y: usize,
    gate: usize,
    dy: usize,
    out: usize,
    h: u32,
    seq_per_mod: u32,
    mod_rows: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F16 => &k.gated_residual_backward_h,
        HalfFlag::F32 => &k.gated_residual_backward,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), y as u64);
    enc.set_buffer(1, Some(buffer), gate as u64);
    enc.set_buffer(2, Some(buffer), dy as u64);
    enc.set_buffer(3, Some(buffer), out as u64);
    enc.set_bytes(4, 4, &h as *const u32 as *const _);
    enc.set_bytes(5, 4, &seq_per_mod as *const u32 as *const _);
    enc.set_bytes(6, 4, &mod_rows as *const u32 as *const _);
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: mod_rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_rms_norm_mul_silu(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    g: usize,
    b: usize,
    z: usize,
    dst: usize,
    rows: u32,
    h: u32,
    eps: f32,
    silu_out: usize,
) {
    enc.set_compute_pipeline_state(&k.rms_norm_mul_silu);
    enc.set_buffer(0, Some(buffer), 0);
    let src_u64 = src as u64;
    let g_u64 = g as u64;
    let b_u64 = b as u64;
    let z_u64 = z as u64;
    let dst_u64 = dst as u64;
    enc.set_bytes(1, 8, &src_u64 as *const u64 as *const _);
    enc.set_bytes(2, 8, &g_u64 as *const u64 as *const _);
    enc.set_bytes(3, 8, &b_u64 as *const u64 as *const _);
    enc.set_bytes(4, 8, &z_u64 as *const u64 as *const _);
    enc.set_bytes(5, 8, &dst_u64 as *const u64 as *const _);
    // `ULONG_MAX` tells the kernel not to emit `silu(z)`.
    let silu_u64 = if silu_out == crate::thunk::SENTINEL_OFF {
        u64::MAX
    } else {
        silu_out as u64
    };
    enc.set_bytes(8, 8, &silu_u64 as *const u64 as *const _);
    enc.set_bytes(
        6,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    enc.set_bytes(
        7,
        std::mem::size_of::<f32>() as u64,
        &eps as *const f32 as *const _,
    );
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let grid = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_depthwise_conv1d_bsc(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    src: usize,
    wt_raw: usize,
    dst: usize,
    batch: u32,
    width: u32,
    out_seq: u32,
    channels: u32,
    kw: u32,
    silu: bool,
) {
    enc.set_compute_pipeline_state(&k.depthwise_conv1d_bsc);
    enc.set_buffer(0, Some(buffer), 0);
    let src_u = src as u64;
    enc.set_bytes(1, 8, &src_u as *const u64 as *const _);
    let wt_u = wt_raw as u64;
    enc.set_bytes(2, 8, &wt_u as *const u64 as *const _);
    let dst_u = dst as u64;
    enc.set_bytes(3, 8, &dst_u as *const u64 as *const _);
    let dims: [u32; 4] = [batch, width, out_seq, channels];
    enc.set_bytes(4, 16, dims.as_ptr() as *const _);
    let k_silu: [u32; 2] = [kw, u32::from(silu)];
    enc.set_bytes(5, 8, k_silu.as_ptr() as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    let total = batch as u64 * out_seq as u64 * channels as u64;
    let grid = crate::mtl::MTLSize {
        width: total.max(1),
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(total.max(1)),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_rms_norm_bwd_input(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    gamma: usize,
    beta: usize,
    dy: usize,
    dx: usize,
    rows: u32,
    h: u32,
    eps: f32,
) {
    enc.set_compute_pipeline_state(&k.rms_norm_bwd);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), gamma as u64);
    enc.set_buffer(2, Some(buffer), beta as u64);
    enc.set_buffer(3, Some(buffer), dy as u64);
    enc.set_buffer(4, Some(buffer), dx as u64);
    enc.set_bytes(5, 4, &h as *const u32 as *const _);
    enc.set_bytes(6, 4, &eps as *const f32 as *const _);
    let wrt: u32 = 0;
    enc.set_bytes(7, 4, &wrt as *const u32 as *const _);
    let tg_w = 256u64.min(h as u64);
    // One threadgroup per row (see encode_softmax comment): dispatch_threads
    // with a row-packed grid is unreliable for reduction kernels on this
    // driver — use the uniform dispatch_thread_groups form instead.
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_rms_norm_bwd_param(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    _gamma: usize,
    _beta: usize,
    dy: usize,
    out: usize,
    rows: u32,
    h: u32,
    eps: f32,
    wrt: u32,
    inv_r_scratch: usize,
) {
    let use_parallel = inv_r_scratch != 0 && rows > 1;
    if !use_parallel {
        enc.set_compute_pipeline_state(&k.rms_norm_bwd_param);
        enc.set_buffer(0, Some(buffer), x as u64);
        enc.set_buffer(1, Some(buffer), _gamma as u64);
        enc.set_buffer(2, Some(buffer), _beta as u64);
        enc.set_buffer(3, Some(buffer), dy as u64);
        enc.set_buffer(4, Some(buffer), out as u64);
        enc.set_bytes(5, 4, &rows as *const u32 as *const _);
        enc.set_bytes(6, 4, &h as *const u32 as *const _);
        enc.set_bytes(7, 4, &eps as *const f32 as *const _);
        enc.set_bytes(8, 4, &wrt as *const u32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        return;
    }

    if wrt == 1 {
        enc.set_compute_pipeline_state(&k.rms_norm_bwd_inv_r_f32);
        enc.set_buffer(0, Some(buffer), x as u64);
        enc.set_buffer(1, Some(buffer), inv_r_scratch as u64);
        enc.set_bytes(2, 4, &h as *const u32 as *const _);
        enc.set_bytes(3, 4, &eps as *const f32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: rows as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256.min(rows as u64).max(1),
                height: 1,
                depth: 1,
            },
        );
    }

    enc.set_compute_pipeline_state(&k.rms_norm_bwd_param_reduce_f32);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), inv_r_scratch as u64);
    enc.set_buffer(3, Some(buffer), out as u64);
    enc.set_bytes(4, 4, &rows as *const u32 as *const _);
    enc.set_bytes(5, 4, &h as *const u32 as *const _);
    enc.set_bytes(6, 4, &wrt as *const u32 as *const _);
    let tg_w = 256u64.min(h as u64).max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: h as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

/// True when the native `fused_attn_block` MSL kernel can serve this
/// `Op::FusedAttentionBlock`: f32, no bias, rank-3, even head_dim, and a
/// `[seq,seq]` score matrix that fits the kernel's `threadgroup float[64*64]`
/// (`seq ≤ 64`). Everything else decomposes to the primitive chain.
pub(crate) fn fab_is_native(node: &rlx_ir::Node) -> bool {
    if let Op::FusedAttentionBlock {
        head_dim, has_bias, ..
    } = &node.op
    {
        let dims = node.shape.dims();
        dims.len() == 3
            && !*has_bias
            && node.shape.dtype() == rlx_ir::DType::F32
            && dims[1].unwrap_static() <= 64
            && *head_dim % 2 == 0
    } else {
        false
    }
}

/// Expand fused ops that Metal claims for coverage but cannot HostOp through
/// CPU (`Thunk::Nop` catch-all): `FusedConvBiasAct`, `PartitionedConv`,
/// `FusedTransformerLayer`. Metal-native fused kernels (SwiGLU / FMBA /
/// ResidualLN / FAB) are left intact.
///
/// `FusedConvBiasAct` is expanded even though a bias+ReLU store epilogue is easy
/// to add to the `conv2d` kernel — measured, that is a large net LOSS: keeping the
/// fused op routes convolutions away from the faster (MPSGraph) conv path and onto
/// the naive MSL kernel. On rlx-ocr2 the detector went 8.7 ms -> 57.8 ms while the
/// recognizer's own conv+bias+relu dispatches did collapse as intended. Fusing
/// here only pays once `Op::FusedConvBiasAct` also has an MPSGraph lowering.
pub(crate) fn lower_cpu_nop_fused_for_metal(g: Graph) -> Graph {
    let expand = |n: &rlx_ir::Node| -> bool {
        // The 3D, no-epilogue form is kept fused — `thunk::compile` lowers it
        // to `Thunk::Conv3d` with a bias, and the 2D reasoning above does not
        // carry over (no MPSGraph 3D conv path to be routed away from).
        if let Op::FusedConvBiasAct {
            activation: None,
            has_residual: false,
            ..
        } = &n.op
        {
            if n.shape.rank() == 5
                && n.inputs.len() == 3
                && !rlx_ir::env::flag("RLX_METAL_EXPAND_CONV3D_BIAS")
            {
                return false;
            }
        }
        matches!(
            n.op,
            Op::FusedConvBiasAct { .. }
                | Op::PartitionedConv { .. }
                | Op::FusedTransformerLayer { .. }
        )
    };
    let needs = g.nodes().iter().any(&expand);
    if !needs {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: std::collections::HashMap<NodeId, NodeId> = std::collections::HashMap::new();
    let nodes: Vec<rlx_ir::Node> = g.nodes().to_vec();
    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = if expand(node) {
            inline_unfused_fused_op(&mut out, &node.op, &new_inputs, &node.shape)
        } else {
            out.add_node(node.op.clone(), new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

fn inline_unfused_fused_op(
    out: &mut Graph,
    op: &Op,
    inputs: &[NodeId],
    shape: &rlx_ir::Shape,
) -> NodeId {
    let mut mini = Graph::new("mtl_unfuse");
    let mut mini_ins = Vec::with_capacity(inputs.len());
    for (i, &src) in inputs.iter().enumerate() {
        let sh = out.node(src).shape.clone();
        mini_ins.push(mini.append_node(
            Op::Input {
                name: format!("in{i}"),
            },
            vec![],
            sh,
            None,
        ));
    }
    let out_id = mini.append_node(op.clone(), mini_ins, shape.clone(), None);
    mini.set_outputs(vec![out_id]);
    let expanded = rlx_opt::unfuse_fused_for_autodiff(mini);
    let mut map: std::collections::HashMap<NodeId, NodeId> = std::collections::HashMap::new();
    for n in expanded.nodes() {
        if let Op::Input { name } = &n.op {
            if let Some(rest) = name.strip_prefix("in") {
                if let Ok(i) = rest.parse::<usize>() {
                    map.insert(n.id, inputs[i]);
                    continue;
                }
            }
        }
        let mapped_ins: Vec<NodeId> = n.inputs.iter().map(|i| map[i]).collect();
        let id = out.add_node(n.op.clone(), mapped_ins, n.shape.clone());
        map.insert(n.id, id);
    }
    map[&expanded.outputs[0]]
}

/// Decompose non-native `Op::FusedAttentionBlock` nodes to the primitive chain
/// (via the shared `expand_attention_block`), leaving native-eligible blocks
/// intact for the `fused_attn_block` kernel. No rewrite when there is no FAB,
/// or when every FAB is already native.
pub(crate) fn lower_fab_for_metal(g: Graph) -> Graph {
    let has_fab = g
        .nodes()
        .iter()
        .any(|n| matches!(n.op, Op::FusedAttentionBlock { .. }));
    if !has_fab {
        return g;
    }
    let all_native = g
        .nodes()
        .iter()
        .all(|n| !matches!(n.op, Op::FusedAttentionBlock { .. }) || fab_is_native(n));
    if all_native {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: std::collections::HashMap<NodeId, NodeId> = std::collections::HashMap::new();
    let nodes: Vec<rlx_ir::Node> = g.nodes().to_vec();
    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = if let Op::FusedAttentionBlock {
            num_heads,
            head_dim,
            has_bias,
            has_rope,
        } = &node.op
        {
            if fab_is_native(node) {
                out.add_node(node.op.clone(), new_inputs, node.shape.clone())
            } else {
                rlx_opt::unfuse::expand_attention_block(
                    &mut out,
                    &new_inputs,
                    *num_heads,
                    *head_dim,
                    *has_bias,
                    *has_rope,
                )
            }
        } else {
            out.add_node(node.op.clone(), new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

/// Split `FusedMatMulBiasAct { activation: Some(Gelu) }` into a
/// `FusedMatMulBiasAct { activation: None }` (matmul + bias) feeding a
/// standalone `Activation(Gelu)`.
///
/// Apple's MPSGraph **and** the fused `sgemm_simd_bias` epilogue mis-execute an
/// erf-GELU fused onto a matmul→bias: the result diverges by O(1) (repro:
/// `rlx-dinov3 tests/metal_isolate` case `up+b+gelu_erf` — CPU/MLX/wgpu are
/// bit-exact). A *standalone* `Activation(Gelu)` node is exact on Metal, and
/// `FusedMatMulBiasAct{None}` (matmul+bias) is exact — so decompose the erf case
/// into those two, keeping the matmul+bias fusion while routing the erf-GELU
/// through the correct path. tanh-GELU (`GeluApprox`) and SiLU epilogues apply
/// inline correctly and stay fused. Only rewrites when such a node exists.
pub(crate) fn split_erf_gelu_fmba_for_metal(g: Graph) -> Graph {
    use rlx_ir::op::Activation;
    let needs = g.nodes().iter().any(|n| {
        matches!(
            n.op,
            Op::FusedMatMulBiasAct {
                activation: Some(Activation::Gelu)
            }
        )
    });
    if !needs {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: std::collections::HashMap<NodeId, NodeId> = std::collections::HashMap::new();
    let nodes: Vec<rlx_ir::Node> = g.nodes().to_vec();
    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = if matches!(
            node.op,
            Op::FusedMatMulBiasAct {
                activation: Some(Activation::Gelu)
            }
        ) {
            let mm_bias = out.add_node(
                Op::FusedMatMulBiasAct { activation: None },
                new_inputs,
                node.shape.clone(),
            );
            out.add_node(
                Op::Activation(Activation::Gelu),
                vec![mm_bias],
                node.shape.clone(),
            )
        } else {
            out.add_node(node.op.clone(), new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

#[cfg(test)]
mod split_erf_gelu_tests {
    use super::split_erf_gelu_fmba_for_metal;
    use rlx_ir::op::Activation;
    use rlx_ir::{DType, Graph, Op, Shape};

    fn fmba_graph(activation: Option<Activation>) -> Graph {
        let f = DType::F32;
        let mut g = Graph::new("t");
        let x = g.input("x", Shape::new(&[2, 4], f));
        let w = g.param("w", Shape::new(&[4, 4], f));
        let b = g.param("b", Shape::new(&[4], f));
        let fused = g.add_node(
            Op::FusedMatMulBiasAct { activation },
            vec![x, w, b],
            Shape::new(&[2, 4], f),
        );
        g.set_outputs(vec![fused]);
        g
    }

    #[test]
    fn erf_gelu_fmba_is_split_into_matmul_bias_plus_standalone_gelu() {
        let out = split_erf_gelu_fmba_for_metal(fmba_graph(Some(Activation::Gelu)));
        // The buggy fused erf-GELU node is gone …
        assert!(out.nodes().iter().all(|n| !matches!(
            n.op,
            Op::FusedMatMulBiasAct {
                activation: Some(Activation::Gelu)
            }
        )));
        // … replaced by a fused matmul+bias feeding a standalone GELU.
        assert!(
            out.nodes()
                .iter()
                .any(|n| matches!(n.op, Op::FusedMatMulBiasAct { activation: None }))
        );
        assert!(
            out.nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Activation(Activation::Gelu)))
        );
    }

    #[test]
    fn tanh_gelu_fmba_stays_fused() {
        // tanh-GELU applies inline correctly on Metal — leave it fused.
        let out = split_erf_gelu_fmba_for_metal(fmba_graph(Some(Activation::GeluApprox)));
        assert!(out.nodes().iter().any(|n| matches!(
            n.op,
            Op::FusedMatMulBiasAct {
                activation: Some(Activation::GeluApprox)
            }
        )));
        assert!(
            !out.nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Activation(_)))
        );
    }
}

/// Per native-FAB-node `(qkv, attn)` BYTE offsets *relative to the FAB scratch
/// base*, plus the total scratch size in bytes. `qkv = [B,S,3*inner]` and
/// `attn = [B,S,inner]` (both f32), each block 128-byte aligned.
pub(crate) fn fab_scratch_layout(graph: &Graph) -> (usize, Vec<(NodeId, usize, usize)>) {
    let mut rel: Vec<(NodeId, usize, usize)> = Vec::new();
    let mut cur: usize = 0;
    for node in graph.nodes() {
        if !fab_is_native(node) {
            continue;
        }
        if let Op::FusedAttentionBlock {
            num_heads,
            head_dim,
            ..
        } = &node.op
        {
            let dims = node.shape.dims();
            let b = dims[0].unwrap_static();
            let s = dims[1].unwrap_static();
            let inner = num_heads * head_dim;
            cur = (cur + 127) & !127;
            let qkv_off = cur;
            cur += b * s * 3 * inner * 4;
            cur = (cur + 127) & !127;
            let attn_off = cur;
            cur += b * s * inner * 4;
            rel.push((node.id, qkv_off, attn_off));
        }
    }
    (cur, rel)
}

pub(crate) fn rms_norm_bwd_scratch_bytes(graph: &Graph) -> usize {
    let mut max_bytes = 0usize;
    for node in graph.nodes() {
        match &node.op {
            Op::RmsNormBackwardGamma { .. } | Op::RmsNormBackwardBeta { .. } => {
                let x_shape = &graph.node(node.inputs[0]).shape;
                let h = x_shape.dim(x_shape.rank() - 1).unwrap_static();
                let rows = x_shape.num_elements().unwrap() / h;
                max_bytes = max_bytes.max(rows * std::mem::size_of::<f32>());
            }
            Op::LayerNormBackwardGamma { .. } => {
                let x_shape = &graph.node(node.inputs[0]).shape;
                let h = x_shape.dim(x_shape.rank() - 1).unwrap_static();
                let rows = x_shape.num_elements().unwrap() / h;
                // mean + inv_std per row
                max_bytes = max_bytes.max(rows * 2 * std::mem::size_of::<f32>());
            }
            _ => {}
        }
    }
    max_bytes
}

/// Scratch bytes for native GRU / Elman RNN / LSTM.
///
/// Two regions, laid out in this order (see `encode_lstm`):
///   1. a ping-pong pair of `[batch, seq, dirs·hidden]` f32 buffers for
///      intermediate layer outputs — only `num_layers > 1` uses it (single-layer
///      writes straight to `dst`, and the two directions own disjoint output
///      slices). The LSTM cell state stays in registers, so it needs none.
///   2. **LSTM only**: one `[batch, seq, 4·hidden]` input-projection table for
///      `lstm_input_proj`. Every LSTM needs this, single-layer included; layers
///      and directions reuse the one buffer because their dispatches are ordered.
///
/// The region is shared and reused across ops (execution is sequential), so the
/// requirement is the max over nodes — but region 2's offset depends on region 1
/// *of the same node*, so the two are summed per node before taking that max.
pub(crate) fn rnn_gru_scratch_bytes(graph: &Graph) -> usize {
    let mut max_bytes = 0usize;
    for node in graph.nodes() {
        let (hidden, num_layers, bidirectional, is_lstm) = match &node.op {
            Op::Gru {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            }
            | Op::Rnn {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            } => (*hidden_size, *num_layers, *bidirectional, false),
            Op::Lstm {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            } => (*hidden_size, *num_layers, *bidirectional, true),
            _ => continue,
        };
        if num_layers <= 1 && !is_lstm {
            continue;
        }
        let x_shape = &graph.node(node.inputs[0]).shape;
        let batch = x_shape.dim(0).unwrap_static();
        let seq = x_shape.dim(1).unwrap_static();
        let dirs = if bidirectional { 2 } else { 1 };
        // Region 1 is always reserved for LSTM so that region 2's offset
        // (`scratch + 2·layer_elems`) is valid regardless of layer count.
        let layer_elems = batch * seq * dirs * hidden;
        let proj_elems = if is_lstm { batch * seq * 4 * hidden } else { 0 };
        let elems = 2 * layer_elems + proj_elems;
        max_bytes = max_bytes.max(elems * std::mem::size_of::<f32>());
    }
    max_bytes
}

pub(crate) fn encode_layer_norm_bwd_input(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    gamma: usize,
    dy: usize,
    dx: usize,
    rows: u32,
    h: u32,
    eps: f32,
) {
    enc.set_compute_pipeline_state(&k.layer_norm_bwd);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), gamma as u64);
    enc.set_buffer(2, Some(buffer), dy as u64);
    enc.set_buffer(3, Some(buffer), dx as u64);
    enc.set_bytes(4, 4, &h as *const u32 as *const _);
    enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w.max(1),
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_layer_norm_bwd_gamma(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dgamma: usize,
    rows: u32,
    h: u32,
    eps: f32,
    stats_scratch: usize,
) {
    let use_parallel = stats_scratch != 0 && rows > 1;
    if !use_parallel {
        enc.set_compute_pipeline_state(&k.layer_norm_bwd_gamma);
        enc.set_buffer(0, Some(buffer), x as u64);
        enc.set_buffer(1, Some(buffer), dy as u64);
        enc.set_buffer(2, Some(buffer), dgamma as u64);
        enc.set_bytes(3, 4, &rows as *const u32 as *const _);
        enc.set_bytes(4, 4, &h as *const u32 as *const _);
        enc.set_bytes(5, 4, &eps as *const f32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        return;
    }

    enc.set_compute_pipeline_state(&k.layer_norm_bwd_stats_f32);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), stats_scratch as u64);
    enc.set_bytes(2, 4, &h as *const u32 as *const _);
    enc.set_bytes(3, 4, &eps as *const f32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256.min(rows as u64).max(1),
            height: 1,
            depth: 1,
        },
    );

    // SIMD variant: 32-wide threadgroup per column parallelizes the row
    // reduction (the scalar kernel serializes it on one thread/column). More
    // threads/tg (two-level reduction) was measured neutral — the reduction is
    // memory-bound and small, so GPU fill isn't the limiter here.
    let use_simd = rlx_ir::env::flag("RLX_METAL_LN_GAMMA_SIMD");
    if use_simd {
        enc.set_compute_pipeline_state(&k.layer_norm_bwd_gamma_reduce_simd);
        enc.set_buffer(0, Some(buffer), x as u64);
        enc.set_buffer(1, Some(buffer), dy as u64);
        enc.set_buffer(2, Some(buffer), stats_scratch as u64);
        enc.set_buffer(3, Some(buffer), dgamma as u64);
        enc.set_bytes(4, 4, &rows as *const u32 as *const _);
        enc.set_bytes(5, 4, &h as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: h as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.layer_norm_bwd_gamma_reduce_f32);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), stats_scratch as u64);
    enc.set_buffer(3, Some(buffer), dgamma as u64);
    enc.set_bytes(4, 4, &rows as *const u32 as *const _);
    enc.set_bytes(5, 4, &h as *const u32 as *const _);
    let tg_w = 256u64.min(h as u64).max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: h as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_group_norm_bwd_input(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    gamma: usize,
    dy: usize,
    dx: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    num_groups: u32,
    eps: f32,
) {
    let nchw: [u32; 4] = [n, c, h, w];
    enc.set_compute_pipeline_state(&k.group_norm_bwd_input);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), gamma as u64);
    enc.set_buffer(2, Some(buffer), dy as u64);
    enc.set_buffer(3, Some(buffer), dx as u64);
    enc.set_bytes(4, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(5, 4, &num_groups as *const u32 as *const _);
    enc.set_bytes(6, 4, &eps as *const f32 as *const _);
    let groups = (n * num_groups) as u64;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: groups.max(1),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_group_norm_bwd_gamma(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dgamma: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    num_groups: u32,
    eps: f32,
) {
    let nchw: [u32; 4] = [n, c, h, w];
    enc.set_compute_pipeline_state(&k.group_norm_bwd_gamma);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dgamma as u64);
    enc.set_bytes(3, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(4, 4, &num_groups as *const u32 as *const _);
    enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_group_norm_bwd_beta(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    dbeta: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
) {
    let nchw: [u32; 4] = [n, c, h, w];
    enc.set_compute_pipeline_state(&k.group_norm_bwd_beta);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), dbeta as u64);
    enc.set_bytes(2, 16, nchw.as_ptr() as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_rope_bwd(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    cos: usize,
    sin: usize,
    dx: usize,
    batch: u32,
    seq: u32,
    hidden: u32,
    head_dim: u32,
    n_rot: u32,
    cos_len: u32,
    cos_row_stride: u32,
    interleaved: bool,
) {
    enc.set_compute_pipeline_state(&k.rope_bwd);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), cos as u64);
    enc.set_buffer(2, Some(buffer), sin as u64);
    enc.set_buffer(3, Some(buffer), dx as u64);
    enc.set_bytes(4, 4, &batch as *const u32 as *const _);
    enc.set_bytes(5, 4, &seq as *const u32 as *const _);
    enc.set_bytes(6, 4, &hidden as *const u32 as *const _);
    enc.set_bytes(7, 4, &head_dim as *const u32 as *const _);
    enc.set_bytes(8, 4, &n_rot as *const u32 as *const _);
    enc.set_bytes(9, 4, &cos_len as *const u32 as *const _);
    enc.set_bytes(10, 4, &cos_row_stride as *const u32 as *const _);
    let interleaved_u: u32 = interleaved as u32;
    enc.set_bytes(11, 4, &interleaved_u as *const u32 as *const _);
    let nh = hidden / head_dim.max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: head_dim as u64,
            height: nh as u64,
            depth: (batch * seq) as u64,
        },
        crate::mtl::MTLSize {
            width: head_dim.min(16) as u64,
            height: nh.min(8) as u64,
            depth: 1,
        },
    );
}

pub(crate) fn encode_cumsum(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    exclusive: bool,
) {
    enc.set_compute_pipeline_state(&k.cumsum_fwd);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &cols as *const u32 as *const _);
    let ex: u32 = if exclusive { 1 } else { 0 };
    enc.set_bytes(3, 4, &ex as *const u32 as *const _);
    // One threadgroup per row; `CUMSUM_THREADS` (256) threads scan it.
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_cum_scan(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    exclusive: bool,
    is_max: bool,
) {
    enc.set_compute_pipeline_state(&k.cum_scan);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &cols as *const u32 as *const _);
    let ex: u32 = if exclusive { 1 } else { 0 };
    enc.set_bytes(3, 4, &ex as *const u32 as *const _);
    let mx: u32 = if is_max { 1 } else { 0 };
    enc.set_bytes(4, 4, &mx as *const u32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_cumsum_bwd(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    dx: usize,
    rows: u32,
    cols: u32,
    exclusive: bool,
) {
    enc.set_compute_pipeline_state(&k.cumsum_bwd);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), dx as u64);
    enc.set_bytes(2, 4, &cols as *const u32 as *const _);
    let ex: u32 = if exclusive { 1 } else { 0 };
    enc.set_bytes(3, 4, &ex as *const u32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_gather_bwd(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    indices: usize,
    dst: usize,
    outer: u32,
    axis_dim: u32,
    num_idx: u32,
    trailing: u32,
) {
    let n = outer * axis_dim * trailing;
    if n > 0 {
        enc.set_compute_pipeline_state(&k.gather_bwd_zero);
        enc.set_buffer(0, Some(buffer), dst as u64);
        enc.set_bytes(1, 4, &n as *const u32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: n as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }
    enc.set_compute_pipeline_state(&k.gather_bwd_acc);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), indices as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &outer as *const u32 as *const _);
    enc.set_bytes(4, 4, &axis_dim as *const u32 as *const _);
    enc.set_bytes(5, 4, &num_idx as *const u32 as *const _);
    enc.set_bytes(6, 4, &trailing as *const u32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: outer as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
}

/// Bytes of arena-tail scratch for the m>8 SynthMatMul recon→MPS prefill path:
/// one shared f32 [n,k] weight slab, sized to the largest such node (small-m
/// nodes use split-K and need no scratch).
pub(crate) fn synth_matmul_scratch_bytes(graph: &Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        if let Op::SynthMatMul { .. } = &node.op {
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let total = node.shape.num_elements().unwrap();
            let m = total / n.max(1);
            if m <= 8 {
                continue;
            }
            let x_total = graph.node(node.inputs[0]).shape.num_elements().unwrap();
            let k = x_total / m.max(1);
            // f32 recon→MPS needs the [n,k] f32 weight scratch. The opt-in f16 path
            // (RLX_METAL_SYNTH_RECON_F16) instead needs three f16 buffers: W[k,n],
            // x[m,k], dst[m,n] (256-aligned for MPS). Reserve the larger so either
            // path fits without knowing the runtime flag at compile time.
            let a256 = |b: usize| (b + 255) & !255;
            let f32_need = k * n * 4;
            let f16_need = a256(k * n * 2) + a256(m * k * 2) + a256(m * n * 2);
            max = max.max(f32_need.max(f16_need));
        }
    }
    max
}

/// f16 reconstruct: writes the dense weight W[k,n] as `half` into `w_scratch` — the
/// weight half of the RLX_METAL_SYNTH_RECON_F16 prefill path (pair with a cast of x
/// to f16 and `encode_mps_hgemm`, then cast the f16 result back to f32).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_synth_reconstruct_h(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    indices: usize,
    codebook: usize,
    w_scratch: usize,
    k_dim: u32,
    n_dim: u32,
    entry_dim: u32,
) {
    enc.set_compute_pipeline_state(&k.synth_reconstruct_h);
    enc.set_buffer(0, Some(buffer), 0);
    let i_u = indices as u64;
    enc.set_bytes(1, 8, &i_u as *const u64 as *const _);
    let c_u = codebook as u64;
    enc.set_bytes(2, 8, &c_u as *const u64 as *const _);
    let w_u = w_scratch as u64;
    enc.set_bytes(3, 8, &w_u as *const u64 as *const _);
    enc.set_bytes(4, 4, &k_dim as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_dim as *const u32 as *const _);
    enc.set_bytes(6, 4, &entry_dim as *const u32 as *const _);
    let nb = k_dim / entry_dim.max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: nb as u64,
            height: n_dim as u64,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32u64.min(nb as u64).max(1),
            height: 8u64.min(n_dim as u64).max(1),
            depth: 1,
        },
    );
}

/// Encode a `cast_f32_to_f16` (or reverse) over `len` elements from `src` to `dst`
/// (both arena byte offsets). Used to move x into f16 and the result back to f32 for
/// the RLX_METAL_SYNTH_RECON_F16 path.
pub(crate) fn encode_arena_cast(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipe: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    src_off: usize,
    dst_off: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), src_off as u64);
    enc.set_buffer(1, Some(buffer), dst_off as u64);
    enc.set_bytes(2, 4, &len as *const u32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256u64.min(len as u64).max(1),
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn dequant_gguf_scratch_bytes(graph: &Graph) -> usize {
    let mut max = 0usize;
    // A folded transpose of a half-width weight widens the weight into this
    // scratch before its transposeRight GEMM.
    if crate::backend::fold_weight_transposes() {
        let half =
            |n: &rlx_ir::Node| matches!(n.shape.dtype(), rlx_ir::DType::F16 | rlx_ir::DType::BF16);
        if graph
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::Transpose { .. }) && half(n))
        {
            let readers = rlx_opt::memory::ReaderIndex::new(graph);
            for n in graph.nodes() {
                if half(n) && rlx_opt::memory::is_foldable_weight_transpose(graph, n, &readers) {
                    let elems = n.shape.num_elements().unwrap_or(0);
                    max = max.max(elems * std::mem::size_of::<f32>());
                }
            }
        }
    }
    for node in graph.nodes() {
        // A plain MatMul over a packed BF16 weight Param unpacks that weight
        // into this same scratch (`Thunk::Sgemm { b_bf16 }`).
        if matches!(node.op, Op::MatMul)
            && let Some(&b) = node.inputs.get(1)
            && graph.node(b).shape.dtype() == rlx_ir::DType::BF16
            && matches!(graph.node(b).op, Op::Param { .. })
        {
            let elems = graph.node(b).shape.num_elements().unwrap_or(0);
            max = max.max(elems * std::mem::size_of::<f32>());
        }
        if let Op::DequantMatMul { scheme } = &node.op
            && scheme.is_gguf()
        {
            // Q1_0 runs through the fused q1_0 mv/mm kernels (read packed weights
            // directly), so it never uses the dequant→f32 scratch. Skipping it
            // here avoids reserving a huge f32 slab — e.g. the Bonsai-27B tied LM
            // head [248320,5120] would demand ~5 GiB of dead scratch per graph.
            // (Mirrors wgpu's `gemv_supports_scheme` scratch skip.) The off-switch
            // RLX_METAL_Q1_0_FUSED_DISABLE reverts to the scratch path.
            let n_probe = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let m_probe = node.shape.num_elements().unwrap() / n_probe.max(1);
            let k_probe = graph.node(node.inputs[0]).shape.num_elements().unwrap() / m_probe.max(1);
            let direct_fused = match scheme {
                rlx_ir::QuantScheme::GgufQ1_0 => !rlx_ir::env::flag("RLX_METAL_Q1_0_FUSED_DISABLE"),
                rlx_ir::QuantScheme::GgufQ2_0 => !rlx_ir::env::flag("RLX_METAL_Q2_0_FUSED_DISABLE"),
                // G8_0 has a fused GEMV for decode only, so `m > 1` still
                // needs the slab. Pestle's [248320, 5120] head is the whole
                // reason: ~5 GiB reserved, and re-dequantized per token.
                rlx_ir::QuantScheme::GgufG8_0 => {
                    m_probe == 1
                        && k_probe.is_multiple_of(32)
                        && n_probe.is_multiple_of(8)
                        && !rlx_ir::env::flag("RLX_METAL_G8_0_FUSED_DISABLE")
                }
                // PTQ1_0 likewise: decode-only fused GEMV, `m > 1` keeps the
                // slab. Must stay in lockstep with `use_fused_ptq1_0_mv` in
                // `encode/mod.rs` — this is the compile-time size and that is
                // the run-time dispatch, and if they disagree the arena either
                // reserves a slab nothing writes (Ternary Bonsai 2's
                // [248320, 5120] head alone is ~5 GiB) or omits one the
                // encoder then needs.
                rlx_ir::QuantScheme::GgufPtq1_0 => {
                    m_probe == 1
                        && k_probe.is_multiple_of(128)
                        && n_probe.is_multiple_of(8)
                        && !rlx_ir::env::flag("RLX_METAL_PTQ1_0_FUSED_DISABLE")
                }
                // Decode-only fused GEMV; lockstep with `use_fused_fp8b128_mv`.
                rlx_ir::QuantScheme::Fp8E4m3B128 | rlx_ir::QuantScheme::Fp8E5m2B128 => {
                    m_probe == 1
                        && k_probe.is_multiple_of(128)
                        && !rlx_ir::env::flag("RLX_METAL_FP8B128_FUSED_DISABLE")
                }
                _ => false,
            };
            let f32_io = node.shape.dtype() == rlx_ir::DType::F32
                && graph.node(node.inputs[0]).shape.dtype() == rlx_ir::DType::F32;
            if direct_fused
                || gguf_decode_gemv_taken(*scheme, m_probe, k_probe, f32_io)
                || gguf_fused_gemm_taken(*scheme, m_probe, k_probe)
            {
                continue;
            }
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let total = node.shape.num_elements().unwrap();
            let m = total / n.max(1);
            let x_total = graph.node(node.inputs[0]).shape.num_elements().unwrap();
            let k = x_total / m.max(1);
            // Dequantized and multiplied a row tile at a time.
            max = max.max(k * gguf_scratch_tile_rows(k, n) * std::mem::size_of::<f32>());
        }
        if let Op::DequantGroupedMatMul { .. } = &node.op {
            let in_shape = &graph.node(node.inputs[0]).shape;
            let m = in_shape.dim(in_shape.rank() - 2).unwrap_static();
            let k = in_shape.dim(in_shape.rank() - 1).unwrap_static();
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            // The routed GEMV (which serves every `m` for Q8_0 / NVFP4, and is
            // what the token-grouped GEMM replaces above 64 rows) reads the
            // packed slabs directly: no f32 dequant slab, no pack-in, no
            // pack-out. Reserving this scratch for such a node is dead arena —
            // ~190 MB at pp512. Must agree with `routed` in `encode/mod.rs`.
            let rcfg = crate::runtime_config();
            if !rcfg.dequant_gpu_disable
                && let Op::DequantGroupedMatMul { scheme, .. } = &node.op
                && crate::backend::encode::ops::grouped_mv_routed_ok(*scheme, k)
            {
                continue;
            }
            max = max.max(k * n * 4 + m * k * 4 + m * n * 4);
        }
    }
    max
}

/// Maps [`QuantScheme`] to the shared GPU `dequant_gguf` MSL kernel scheme id.
///
/// Delegates to [`rlx_gpu_host::gguf_scheme_id`] (same table as CUDA/ROCm/wgpu).
pub(crate) fn gguf_scheme_id(scheme: rlx_ir::quant::QuantScheme) -> u32 {
    rlx_gpu_host::gguf_scheme_id(scheme)
}

/// Returns `true` when this scheme has a native on-device dequant kernel
/// in the `dequant_gguf` MSL shader, `false` when callers should route
/// through the CPU dequant path (`rlx_gguf::dequant_*`) instead.
///
/// Fused GEMV (`q4k_mv_f32`, `q4_0_mv_f32`, `q8_0_mv_f32`) is separate — see
/// [docs/gguf-backend-paths.md](../../../docs/gguf-backend-paths.md).
pub fn has_metal_dequant_kernel(scheme: rlx_ir::quant::QuantScheme) -> bool {
    // Every GGUF scheme with a shared `gpu_dequant_scheme_id` has a Metal
    // branch in `dequant_gguf.msl` — keep this in sync via the IR table.
    scheme.gpu_dequant_scheme_id().is_some()
}

/// Bind the buffer (arena or shared weight buffer) the K-quant / IQ / Q4_0
/// kernels read packed weights from, before encoding one of them: `w_q` is then
/// an offset into it.
pub(crate) fn bind_gguf_weight(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    w_buffer: &crate::mtl::Buffer,
) {
    enc.set_buffer(20, Some(w_buffer), 0);
}

/// Simdgroup-cooperative Q4_K_M GEMV. 32 threads share x reads and
/// produce 8 output columns each via `simd_sum`. Constraint:
/// `n_dim % 8 == 0` (caller enforces). Adapted from llama.cpp's
/// `kernel_mul_mv_q4_K_f32_impl`.
pub(crate) fn encode_q4k_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q4k_mv_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    // u64 byte offsets (task #50) — 12B Q4 activations sit past 4 GB.
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    // 4 simdgroups per threadgroup; each simdgroup handles Q4K_NR0 output rows.
    // MUST match `Q4K_NR0` in dequant_gguf.msl (2 → more threadgroups → the m=1
    // decode GEMV fills the GPU instead of starving it at 8% of peak).
    const NSG: u64 = 4;
    const Q4K_NR0: u64 = 2;
    let n_output_groups = (n_dim.div_ceil(Q4K_NR0 as usize)) as u64;
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Generate a simdgroup-cooperative decode-GEMV encoder. Every `_sg` GEMV
/// kernel takes the identical 6 buffers (arena, x_off, w_off, dst_off, k_dim,
/// n_dim) and dispatches `NSG` simdgroups per threadgroup, each producing `NR0`
/// output rows via `simd_sum`; only the pipeline field + `(NSG, NR0)` differ.
/// `(NSG, NR0)` MUST match the kernel's constants in `dequant_gguf.msl`. One
/// invocation per scheme (Q6_K/Q3_K reduce one row per simdgroup → NR0 = 1).
macro_rules! sg_mv_encoder {
    ($fn_name:ident, $pipe:ident, $nsg:expr, $nr0:expr) => {
        pub(crate) fn $fn_name(
            enc: &crate::mtl::ComputeCommandEncoderRef,
            k: &crate::kernels::Kernels,
            buffer: &crate::mtl::Buffer,
            x: usize,
            w_q: usize,
            dst: usize,
            k_dim: usize,
            n_dim: usize,
        ) {
            enc.set_compute_pipeline_state(&k.$pipe);
            enc.set_buffer(0, Some(buffer), 0);
            let x_u = x as u64;
            enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
            let w_u = w_q as u64;
            enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
            let d_u = dst as u64;
            enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
            let k_u = k_dim as u32;
            enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
            let n_u = n_dim as u32;
            enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
            const NSG: u64 = $nsg;
            const NR0: u64 = $nr0;
            let n_output_groups = (n_dim.div_ceil(NR0 as usize)) as u64;
            let n_threadgroups = n_output_groups.div_ceil(NSG);
            let grid = crate::mtl::MTLSize {
                width: n_threadgroups * NSG * 32,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: NSG * 32,
                height: 1,
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
    };
}

// One simdgroup-cooperative GEMV encoder per quant scheme. `_sg` kernels adapted
// from llama.cpp's `mul_mv_q*_f32` (32-thread `simd_sum` reduction). NR0 = rows
// per simdgroup; Q6_K/Q3_K reduce a whole 256-wide super-block row per simdgroup
// so they emit one row each (NR0 = 1).
sg_mv_encoder!(encode_q8_0_mv_f32_sg_arena, q8_0_mv_f32_sg, 4, 2);
sg_mv_encoder!(encode_q8_0_mv_f32_sg_nr1_arena, q8_0_mv_f32_sg_nr1, 4, 1);

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mv_f32_sg_nr1(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_q8_0_mv_f32_sg_nr1_wb(enc, k, buffer, buffer, x, w_q, dst, k_dim, n_dim)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mv_f32_sg_nr1_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_buffer(6, Some(w_buffer), 0);
    encode_q8_0_mv_f32_sg_nr1_arena(enc, k, buffer, x, w_q, dst, k_dim, n_dim);
}

/// Simdgroup Q8_0 GEMV (`NSG = 4`, `NR0 = 2` → 8 columns per 128-thread group) on
/// the arena.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_q8_0_mv_f32_sg_wb(enc, k, buffer, buffer, x, w_q, dst, k_dim, n_dim)
}

/// [`encode_q8_0_mv_f32_sg`] reading the weight from `w_buffer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mv_f32_sg_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_buffer(6, Some(w_buffer), 0);
    encode_q8_0_mv_f32_sg_arena(enc, k, buffer, x, w_q, dst, k_dim, n_dim);
}

/// One matrix of a [`encode_q8_0_multi_mv_f32_sg`] dispatch. `repr(C)` so the
/// 24-byte layout is the MSL `Q8MultiItem`'s: `q8_0_multi_mv_f32_sg` reads it
/// as `constant Q8MultiItem*` and 8-byte alignment of the `ulong`s matters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Q8MultiItem {
    /// Weight byte offset inside the bound weight buffer.
    pub w_off: u64,
    /// Output byte offset inside the arena.
    pub dst_off: u64,
    /// Activation byte offset inside the arena.
    pub x_off: u64,
    /// Output columns of this matrix.
    pub n_dim: u32,
    /// Cumulative threadgroups through this item (`div_ceil(n_dim, 8)` added up).
    pub tg_end: u32,
}

/// How many matrices one [`encode_q8_0_multi_mv_f32_sg`] dispatch may carry
/// (the item table is 5 × 24 B and the ICB constants slice is 256 B).
pub(crate) const Q8_MULTI_MAX: usize = 5;

/// Threadgroup width of `q8_0_multi_mv_f32_sg` (`Q8_0_NSG · 32`).
pub(crate) const Q8_MULTI_THREADS: u64 = 128;

/// Pack `(w_off, dst_off, n)` triples into `q8_0_multi_mv_f32_sg`'s item table,
/// computing each `tg_end` as the running sum of `div_ceil(n, 8)`. Returns the
/// table and the total threadgroups the dispatch needs.
pub(crate) fn q8_multi_pack_step_x(
    items: &[(usize, usize, usize, u32)],
    cols_per_tg: u32,
) -> ([Q8MultiItem; Q8_MULTI_MAX], u32) {
    debug_assert!(!items.is_empty() && items.len() <= Q8_MULTI_MAX);
    let mut table = [Q8MultiItem::default(); Q8_MULTI_MAX];
    let mut tg_end = 0u32;
    for (slot, &(x_off, w_off, dst_off, n_dim)) in table.iter_mut().zip(items) {
        tg_end += n_dim.div_ceil(cols_per_tg);
        *slot = Q8MultiItem {
            w_off: w_off as u64,
            dst_off: dst_off as u64,
            x_off: x_off as u64,
            n_dim,
            tg_end,
        };
    }
    (table, tg_end)
}

pub(crate) fn q8_multi_pack_step(
    items: &[(usize, usize, u32)],
    cols_per_tg: u32,
    default_x: usize,
) -> ([Q8MultiItem; Q8_MULTI_MAX], u32) {
    let mut tmp = [(0usize, 0usize, 0usize, 0u32); Q8_MULTI_MAX];
    for (i, &(w_off, dst_off, n_dim)) in items.iter().enumerate() {
        tmp[i] = (default_x, w_off, dst_off, n_dim);
    }
    q8_multi_pack_step_x(&tmp[..items.len()], cols_per_tg)
}

pub(crate) fn q8_multi_pack(items: &[(usize, usize, u32)]) -> ([Q8MultiItem; Q8_MULTI_MAX], u32) {
    q8_multi_pack_step(items, 8, 0)
}

/// Up to [`Q8_MULTI_MAX`] Q8_0 decode GEMVs that share one `x`, in ONE dispatch
/// (`q8_0_multi_mv_f32_sg`). `items` is `(weight byte offset into `w_buffer`,
/// output byte offset in the arena, output columns)`; every item must have the
/// same `k_dim`. Bit-identical to the same number of [`encode_q8_0_mv_f32_sg`]
/// calls — same lane mapping, block order and `simd_sum`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_multi_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    x: usize,
    k_dim: usize,
    w_buffer: &crate::mtl::Buffer,
    items: &[(usize, usize, u32)],
) {
    let nr1 = rlx_ir::env::flag("RLX_Q8_NR1");
    let (table, tgs) = q8_multi_pack_step(items, if nr1 { 4 } else { 8 }, x);
    enc.set_compute_pipeline_state(if nr1 {
        &k.q8_0_multi_mv_f32_sg_nr1
    } else {
        &k.q8_0_multi_mv_f32_sg
    });
    // Buffer 0 is the arena; the caller's `x`/`dst` are offsets into it, so the
    // arena is bound by the caller-side encoder helper below.
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(2, 4, &k_u as *const u32 as *const _);
    enc.set_buffer(3, Some(w_buffer), 0);
    let count = items.len() as u32;
    enc.set_bytes(4, 4, &count as *const u32 as *const _);
    let bytes = (items.len() * std::mem::size_of::<Q8MultiItem>()) as u64;
    enc.set_bytes(5, bytes, table.as_ptr() as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: tgs as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: Q8_MULTI_THREADS,
            height: 1,
            depth: 1,
        },
    );
}

/// [`encode_q8_0_multi_mv_f32_sg`] with the arena bound at buffer 0 (the shape
/// the per-op encoder path uses).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_multi_mv_f32_sg_arena(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    k_dim: usize,
    w_buffer: &crate::mtl::Buffer,
    items: &[(usize, usize, u32)],
) {
    enc.set_buffer(0, Some(buffer), 0);
    encode_q8_0_multi_mv_f32_sg(enc, k, x, k_dim, w_buffer, items)
}

/// `fp8b128_mv_f32_sg`: the `sg_mv_encoder!` shape (NSG = 2, NR0 = 4) plus the
/// format flag at buffer 6 (`e5`: E5M2 codes, else E4M3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fp8b128_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    e5: bool,
) {
    enc.set_compute_pipeline_state(&k.fp8b128_mv_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let e5_u = u32::from(e5);
    enc.set_bytes(6, 4, &e5_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    const NSG: u64 = 2;
    const NR0: u64 = 4;
    let n_threadgroups = (n_dim.div_ceil(NR0 as usize) as u64).div_ceil(NSG);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: n_threadgroups * NSG * 32,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: NSG * 32,
            height: 1,
            depth: 1,
        },
    );
}
sg_mv_encoder!(encode_q4_0_mv_f32_sg, q4_0_mv_f32_sg, 2, 4);
sg_mv_encoder!(encode_q4_1_mv_f32_sg, q4_1_mv_f32_sg, 2, 4);
sg_mv_encoder!(encode_q6k_mv_f32_sg, q6k_mv_f32_sg, 4, 1);
sg_mv_encoder!(encode_q3k_mv_f32_sg, q3k_mv_f32_sg, 4, 2);
sg_mv_encoder!(encode_q5k_mv_f32_sg, q5k_mv_f32_sg, 4, 2);

/// Fused Q4_K / Q6_K GEMM (`m > 1`, prefill): `C[m,n] = A[m,k] @ dequant(w)^T`
/// straight from the packed weight — no f32 scratch, no MPS sgemm. Grid is
/// `(n columns) × ceil(m / TM)` row-tiles; threadgroup = up to 64 columns.
/// Caller must guarantee `k_dim % 256 == 0`. Used for `m > 1` GgufQ4K/Q6K.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qk_mm_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_qk_mm_f32_wb(
        enc, pipeline, buffer, buffer, x, w_q, dst, m_dim, k_dim, n_dim,
    )
}

/// [`encode_qk_mm_f32`] binding `w_buffer` at index 20 (`bind_gguf_weight`) so
/// packed weights can live in an external weight buffer separate from `buffer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qk_mm_f32_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    bind_gguf_weight(enc, w_buffer);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    // TM must match Q4K_MM_TM / Q6K_MM_TM in dequant_gguf.msl.
    const TM: u64 = 8;
    let row_tiles = (m_dim as u64).div_ceil(TM);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: row_tiles,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: (n_dim as u64).min(64),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Q4_K / Q5_K GEMM with the x tile staged in threadgroup memory —
/// `q4k_mm_f32_xs` / `q5k_mm_f32_xs`. Both share this dispatch: same TM, same
/// threadgroup width, only the packed block layout differs inside the kernel.
///
/// Same arguments as [`encode_qk_mm_f32`], but dispatched as THREADGROUPS: the
/// kernel has `threadgroup_barrier`s in its k loop, so the group size must be
/// exact and out-of-range columns are clamped inside the kernel rather than
/// dropped by the dispatch.
/// `q8_0_mm_f32_sg`: one 256-thread group per 64×64 output tile, row tiles
/// fastest. Must match `Q80_SG_T` in `dequant_gguf.msl`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mm_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_q8_0_mm_f32_sg_wb(enc, k, buffer, buffer, x, w_q, dst, m_dim, k_dim, n_dim)
}

/// [`encode_q8_0_mm_f32_sg`] reading the weight from `w_buffer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mm_f32_sg_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q8_0_mm_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const T: u64 = 64;
    let grid = crate::mtl::MTLSize {
        width: (m_dim as u64).div_ceil(T),
        height: (n_dim as u64).div_ceil(T),
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Shared launcher for dense GGUF GEMMs on 64x64 simdgroup-MMA tiles (`wbuf` at buffer 7).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gguf_mm_f32_sg_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const T: u64 = 64;
    let grid = crate::mtl::MTLSize {
        width: (m_dim as u64).div_ceil(T),
        height: (n_dim as u64).div_ceil(T),
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Dense IQ4_XS GEMM on 64x64 simdgroup-MMA tiles (`iq4_xs_mm_f32_sg`), reading weights
/// from `w_buffer` (or the main arena buffer when shared).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_iq4_xs_mm_f32_sg_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_gguf_mm_f32_sg_wb(
        enc,
        &k.iq4_xs_mm_f32_sg,
        buffer,
        w_buffer,
        x,
        w_q,
        dst,
        m_dim,
        k_dim,
        n_dim,
    );
}

/// `nvfp4_mm_f32_sg`: the dense NVFP4 GEMM for `m > 8`, one 256-thread group
/// per 64×64 output tile, row tiles fastest. Same `_off` ABI as
/// `q8_0_mm_f32_sg`. Must match `NVF_SG_T` in `dequant_gguf.msl`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_nvfp4_mm_f32_sg_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.nvfp4_mm_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const T: u64 = 64;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (m_dim as u64).div_ceil(T),
            height: (n_dim as u64).div_ceil(T),
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

/// `RLX_METAL_F16_MMA=1`: take the `half`-staged tensor-core variants of the
/// simdgroup GEMMs. OFF by default — casting the activations and the decoded
/// weights to half is a rounding the f32 path does not do, so this is pinned at
/// 2e-3 and never bit-exact.
pub(crate) fn f16_mma() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_F16_MMA", false)
}

pub(crate) fn m8_mma() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_M8_MMA", true)
}

/// `RLX_METAL_KQUANT_DIRECT_F32=1` (opt-in, default OFF): use direct coalesced FP32
/// register-dot kernels (`*_mm_f32_sg_tm4/tm8` + Split-K) for `m = 2..=8` on
/// `Q4_K / Q5_K / Q6_K / IQ4_XS`. Default OFF on M2 Ultra because X-shared MMA
/// (`*_mm_f16_m8*`) avoids redundant per-column X reloads (2.1x-2.3x faster).
pub(crate) fn kquant_direct_f32() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_KQUANT_DIRECT_F32", false)
}

/// `RLX_METAL_Q8_DIRECT_F32=1` (opt-in, default OFF): use direct coalesced FP32
/// register-dot `NR0=4` + Split-K kernels for `Q8_0` (`m = 2..=8`) and fused
/// `Q8_0GateUpSwiGlu` (`m = 1..=8`). Default OFF on M2 Ultra so X-shared MMA runs.
pub(crate) fn q8_direct_f32() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_Q8_DIRECT_F32", false)
}

pub(crate) fn kquant_m8_mma() -> bool {
    m8_mma() && (steel_gemm() || f16_mma()) && !rlx_ir::env::flag("RLX_METAL_KQUANT_M8_DISABLE")
}

/// `RLX_METAL_Q5K_Q8A=1` (opt-in, default OFF): GPU-repack dense `Q5_K`/`Q4_K`
/// matrices (`n < 16384`) into `Q8A` (36 B / 32 weights = 9.0 bpw). Off by
/// default because direct FP32 `5.5/4.5 bpw` kernels read 40–50% less DRAM and
/// preserve exact FP32 parity with `m=1` AR.
pub(crate) fn q5k_q8a_enabled() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_Q5K_Q8A", false)
}

/// `RLX_METAL_Q4K_AF4H=1` (opt-in, default OFF while certifying): GPU-repack dense
/// `Q4_K` matrices (`k % 256 == 0, n < 16384`) into `AF4H` (5.0 bpw SoA: sequential
/// `uint4` nibbles + `half2(d*sc, -dmin*m)`). Runs 305.1 GB/s `m=1` and 149.2 GB/s
/// `m=8` `split_k=4` MMA on Apple M4 Max.
pub(crate) fn q4k_af4h_enabled() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_Q4K_AF4H", false)
}

/// `RLX_METAL_Q5K_AF5H=1` (opt-in, default OFF while certifying): GPU-repack dense
/// `Q5_K` matrices (`k % 256 == 0, n < 16384`) into `AF5H` (6.0 bpw SoA: sequential
/// `uint4` low nibbles + 1-bit `uint` high-bit mask + `half2(d*sc, -dmin*m)`).
pub(crate) fn q5k_af5h_enabled() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_Q5K_AF5H", false)
}

/// `RLX_METAL_HEAD1B=1` (default ON, opt-out `=0`): fuse large-vocab `GgufQ6K` LM head
/// (`n >= 65536`, `m <= 8`) + `TopK { k: 1 }` into a 2-bit FWHT shortlist + exact FP32 `Q6_K` rescore.
pub(crate) fn head1b_enabled() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_HEAD1B", true)
}

/// Minimum output vocab `N` for [`head1b_enabled`] fusion (`RLX_METAL_HEAD1B_MIN_N`, default `65536`).
pub(crate) fn head1b_min_n() -> u32 {
    static VAL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        rlx_ir::env::var("RLX_METAL_HEAD1B_MIN_N")
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(65536)
    })
}

/// Minimum output columns `N` for wide 32-col `kquant_m8` MMA kernel (`*mm_f16_m8`).
/// Override with `RLX_METAL_KQUANT_WIDE_MIN` (default `8192`).
pub(crate) fn kquant_m8_wide_min() -> u32 {
    rlx_ir::env::var("RLX_METAL_KQUANT_WIDE_MIN")
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(8192)
}

/// `RLX_METAL_STEEL_GEMM=1`: take the steel `2×2` warp-tiled F16 GEMMs (bank-
/// padded SMEM, output tile aliased over the staging tiles) instead of the
/// `8×1` F16 / f32 tiles. OFF by default — its half staging is a rounding the
/// f32 path does not do, so it is pinned at 2e-3 and promoted only after a live
/// check.
pub(crate) fn steel_gemm() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_STEEL_GEMM", false)
}

/// `RLX_METAL_MOE_STEEL=1`: opt-in Rung B grouped steel MoE (`BM=32, BN=64`,
/// `direct_used=true`, shared route plan across `w13` & `w2`, and fused
/// `w13 + SwiGLU -> half` feeding `w2`). OFF by default.
pub(crate) fn moe_steel() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_MOE_STEEL", false)
}

pub fn moe_steel_grouped_ok(
    scheme: rlx_ir::quant::QuantScheme,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
) -> bool {
    use rlx_ir::quant::QuantScheme as Q;
    if !moe_steel()
        || rlx_ir::env::flag("RLX_METAL_GROUPED_GEMV_DISABLE")
        || crate::runtime_config().dequant_gpu_disable
    {
        return false;
    }
    // Ciru-inspired split: M <= 64 decode/grouped GEMV vs M > 64 tiled steel MoE.
    if m <= moe_small_max_m(scheme)
        || m > MOE_ROUTE_ROWS_CAP
        || n == 0
        || num_experts == 0
        || num_experts > MOE_ROUTE_E_CAP
    {
        return false;
    }
    match scheme {
        Q::GgufQ8_0 => k_dim.is_multiple_of(32),
        Q::GgufNVFP4 => k_dim.is_multiple_of(64),
        Q::GgufIQ4XS => k_dim.is_multiple_of(256),
        Q::GgufQ4K => k_dim.is_multiple_of(256),
        _ => false,
    }
}

/// One 128-thread threadgroup per 64×64 output tile, for the steel kernels
/// (`STEEL_T = 64`, `STEEL_K = 32` in `dequant_gguf.msl`). Same `_off` ABI.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_steel_mm_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const T: u64 = 64;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (m_dim as u64).div_ceil(T),
            height: (n_dim as u64).div_ceil(T),
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

pub fn dense_swz64x32() -> bool {
    rlx_ir::env::var("RLX_METAL_DENSE_SWZ").as_deref() != Some("0")
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_swz64x32_mm_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (m_dim as u64).div_ceil(32),
            height: (n_dim as u64).div_ceil(64),
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

/// `q8_0_mm_steel_f16` / `nvfp4_mm_steel_f16` launchers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mm_steel_f16_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    let sk = crate::icb::q8_sk_count(
        m_dim as u32,
        k_dim as u32,
        n_dim as u32,
        rlx_ir::quant::QuantScheme::GgufQ8_0,
    );
    if sk > 1
        && (m_dim as u64 * n_dim as u64 * sk as u64) <= 1_048_576
        && let Ok(scr) = k.q8_split_scratch()
    {
        enc.memory_barrier_buffers();
        enc.set_compute_pipeline_state(&k.q8_0_mm_steel_f16_sk);
        enc.set_buffer(0, Some(buffer), 0);
        let x_u = x as u64;
        let w_u = w_q as u64;
        let m_u = m_dim as u32;
        let k_u = k_dim as u32;
        let n_u = n_dim as u32;
        enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
        enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
        enc.set_buffer(3, Some(scr), 0);
        enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
        enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
        enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
        enc.set_buffer(7, Some(w_buffer), 0);
        enc.set_bytes(8, 4, &sk as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (m_dim as u64).div_ceil(64),
                height: (n_dim as u64).div_ceil(64),
                depth: sk as u64,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        let d_u = dst as u64;
        enc.set_compute_pipeline_state(&k.q8_0_sk_reduce);
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_buffer(1, Some(scr), 0);
        enc.set_bytes(2, 8, &d_u as *const u64 as *const _);
        enc.set_bytes(3, 4, &m_u as *const u32 as *const _);
        enc.set_bytes(4, 4, &n_u as *const u32 as *const _);
        enc.set_bytes(5, 4, &sk as *const u32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: n_dim as u64,
                height: m_dim as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256u64.min(n_dim as u64).max(1),
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        return;
    }
    if dense_swz64x32() && m_dim >= 32 && n_dim >= 64 {
        encode_swz64x32_mm_wb(
            enc,
            &k.q8_0_mm_swz64x32_f16,
            buffer,
            w_buffer,
            x,
            w_q,
            dst,
            m_dim,
            k_dim,
            n_dim,
        );
        return;
    }
    encode_steel_mm_wb(
        enc,
        &k.q8_0_mm_steel_f16,
        buffer,
        w_buffer,
        x,
        w_q,
        dst,
        m_dim,
        k_dim,
        n_dim,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mm_narrow_f16_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q8_0_mm_narrow_f16);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    let w_u = w_q as u64;
    let d_u = dst as u64;
    let m_u = m_dim as u32;
    let k_u = k_dim as u32;
    let n_u = n_dim as u32;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (m_dim as u64).div_ceil(8),
            height: (n_dim as u64).div_ceil(8),
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

pub fn prefill_mps_min_macs() -> u64 {
    rlx_ir::env::var("RLX_METAL_PREFILL_MPS_MIN_MACS")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(64 * 1024 * 1024)
}

pub fn prefill_mps_min_n() -> usize {
    rlx_ir::env::var("RLX_METAL_PREFILL_MPS_MIN_N")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512)
}

/// Shared eligibility predicate for `MPSMatrixMultiplication` F16 prefill matmul
/// (used by both the direct encoder and ICB segment splitter).
pub(crate) fn dequant_prefers_prefill_mps(
    m: usize,
    k: usize,
    n: usize,
    scheme: rlx_ir::QuantScheme,
    x_f16: bool,
    dst_f16: bool,
) -> bool {
    !crate::runtime_config().dequant_gpu_disable
        && !x_f16
        && !dst_f16
        && m >= 256
        && n >= prefill_mps_min_n()
        && (m as u64) * (k as u64) * (n as u64) >= prefill_mps_min_macs()
        && m * k <= crate::kernels::Kernels::MPS_F16_X_BYTES / 2
        && crate::mps_blas::mps_supports_matmul()
        && rlx_ir::env::var("RLX_METAL_PREFILL_MPS_F16").as_deref() != Some("0")
        && match scheme {
            rlx_ir::QuantScheme::GgufQ8_0 => k.is_multiple_of(32),
            rlx_ir::QuantScheme::GgufQ4K
            | rlx_ir::QuantScheme::GgufQ5K
            | rlx_ir::QuantScheme::GgufQ6K
            | rlx_ir::QuantScheme::GgufIQ4XS => k.is_multiple_of(256),
            _ => false,
        }
}

/// [`encode_q8_0_mm_steel_f16_wb`] for an NVFP4 weight.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_nvfp4_mm_steel_f16_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_steel_mm_wb(
        enc,
        &k.nvfp4_mm_steel_f16,
        buffer,
        w_buffer,
        x,
        w_q,
        dst,
        m_dim,
        k_dim,
        n_dim,
    )
}

/// One 256-thread threadgroup per 64×64 output tile — the launch every
/// simdgroup GEMM here uses (`_off` ABI: `0` arena, `1/2/3` x/w/dst `ulong`
/// offsets, `4/5/6` m/k/n, `7` the weight buffer).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mm_sg_tile_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const T: u64 = 64;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (m_dim as u64).div_ceil(T),
            height: (n_dim as u64).div_ceil(T),
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

/// `q8_0_mm_f16_sg` / `nvfp4_mm_f16_sg`: the F16 tensor-core tiles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mm_f16_sg_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_mm_sg_tile_wb(
        enc,
        &k.q8_0_mm_f16_sg,
        buffer,
        w_buffer,
        x,
        w_q,
        dst,
        m_dim,
        k_dim,
        n_dim,
    )
}

/// [`encode_q8_0_mm_f16_sg_wb`] for an NVFP4 weight.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_nvfp4_mm_f16_sg_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_mm_sg_tile_wb(
        enc,
        &k.nvfp4_mm_f16_sg,
        buffer,
        w_buffer,
        x,
        w_q,
        dst,
        m_dim,
        k_dim,
        n_dim,
    )
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Q8_0GateUpSwiGluM8Args {
    pub x_off: u64,
    pub gate_w_off: u64,
    pub up_w_off: u64,
    pub dst_off: u64,
    pub m_dim: u32,
    pub k_dim: u32,
    pub n_dim: u32,
    pub _pad: u32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_direct_f32_sg_mm_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
    scheme: rlx_ir::quant::QuantScheme,
) {
    use rlx_ir::quant::QuantScheme as Q;
    let sk = crate::icb::kquant_sk_count(m_dim as u32, k_dim as u32, n_dim as u32, scheme);
    let x_u = x as u64;
    let w_u = w_q as u64;
    let d_u = dst as u64;
    let m_u = m_dim as u32;
    let k_u = k_dim as u32;
    let n_u = n_dim as u32;
    if sk > 1
        && (m_dim as u64 * n_dim as u64 * sk as u64) <= 524_288
        && let Ok(scr) = k.q8_split_scratch()
    {
        let pipe = match (scheme, m_dim) {
            (Q::GgufQ4K, 1) => &k.q4k_mm_f32_sg_tm1_sk,
            (Q::GgufQ4K, 2..=4) => &k.q4k_mm_f32_sg_tm4_sk,
            (Q::GgufQ4K, _) => &k.q4k_mm_f32_sg_tm8_sk,
            (Q::GgufQ5K, 1) => &k.q5k_mm_f32_sg_tm1_sk,
            (Q::GgufQ5K, 2..=4) => &k.q5k_mm_f32_sg_tm4_sk,
            (Q::GgufQ5K, _) => &k.q5k_mm_f32_sg_tm8_sk,
            (Q::GgufQ6K, 1) => &k.q6k_mm_f32_sg_tm1_sk,
            (Q::GgufQ6K, 2..=4) => &k.q6k_mm_f32_sg_tm4_sk,
            (Q::GgufQ6K, _) => &k.q6k_mm_f32_sg_tm8_sk,
            (Q::GgufIQ4XS, 1) => &k.iq4_xs_mm_f32_sg_tm1_sk,
            (Q::GgufIQ4XS, 2..=4) => &k.iq4_xs_mm_f32_sg_tm4_sk,
            (Q::GgufIQ4XS, _) => &k.iq4_xs_mm_f32_sg_tm8_sk,
            (Q::GgufQ8_0, 1..=4) => &k.q8_0_mm_f32_sg_nr4_tm4_sk,
            (Q::GgufQ8_0, _) => &k.q8_0_mm_f32_sg_nr4_tm8_sk,
            _ => unreachable!("direct_f32_sg_mm scheme guard"),
        };
        enc.memory_barrier_buffers();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
        enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
        enc.set_buffer(3, Some(scr), 0);
        enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
        enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
        enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
        enc.set_buffer(7, Some(w_buffer), 0);
        enc.set_bytes(8, 4, &sk as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: if m_dim <= 4 {
                    (n_dim as u64).div_ceil(8)
                } else {
                    (n_dim as u64).div_ceil(4)
                },
                height: sk as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        enc.set_compute_pipeline_state(&k.q8_0_sk_reduce);
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_buffer(1, Some(scr), 0);
        enc.set_bytes(2, 8, &d_u as *const u64 as *const _);
        enc.set_bytes(3, 4, &m_u as *const u32 as *const _);
        enc.set_bytes(4, 4, &n_u as *const u32 as *const _);
        enc.set_bytes(5, 4, &sk as *const u32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: n_dim as u64,
                height: m_dim as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256u64.min(n_dim as u64).max(1),
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        return;
    }
    let pipe = match (scheme, m_dim <= 4) {
        (Q::GgufQ4K, true) => &k.q4k_mm_f32_sg_tm4,
        (Q::GgufQ4K, false) => &k.q4k_mm_f32_sg_tm8,
        (Q::GgufQ5K, true) => &k.q5k_mm_f32_sg_tm4,
        (Q::GgufQ5K, false) => &k.q5k_mm_f32_sg_tm8,
        (Q::GgufQ6K, true) => &k.q6k_mm_f32_sg_tm4,
        (Q::GgufQ6K, false) => &k.q6k_mm_f32_sg_tm8,
        (Q::GgufIQ4XS, true) => &k.iq4_xs_mm_f32_sg_tm4,
        (Q::GgufIQ4XS, false) => &k.iq4_xs_mm_f32_sg_tm8,
        (Q::GgufQ8_0, true) => &k.q8_0_mm_f32_sg_nr4_tm4,
        (Q::GgufQ8_0, false) => &k.q8_0_mm_f32_sg_nr4_tm8,
        _ => unreachable!("direct_f32_sg_mm scheme guard"),
    };
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: if m_dim <= 4 {
                (n_dim as u64).div_ceil(8)
            } else {
                (n_dim as u64).div_ceil(4)
            },
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mm_gate_up_swiglu_m8_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    gate_w_raw: usize,
    up_w_raw: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    let args = Q8_0GateUpSwiGluM8Args {
        x_off: x as u64,
        gate_w_off: gate_w_raw as u64,
        up_w_off: up_w_raw as u64,
        dst_off: dst as u64,
        m_dim: m_dim as u32,
        k_dim: k_dim as u32,
        n_dim: n_dim as u32,
        _pad: 0,
    };
    let use_direct = q8_direct_f32() && m_dim <= 8 && k_dim.is_multiple_of(32);
    if use_direct {
        enc.set_compute_pipeline_state(if m_dim <= 4 {
            &k.q8_0_gate_up_swiglu_f32_sg_tm4
        } else {
            &k.q8_0_gate_up_swiglu_f32_sg_tm8
        });
    } else {
        enc.set_compute_pipeline_state(&k.q8_0_mm_gate_up_swiglu_m8);
    }
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<Q8_0GateUpSwiGluM8Args>() as u64,
        &args as *const _ as *const _,
    );
    enc.set_buffer(2, Some(w_buffer), 0);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: if use_direct {
                (n_dim as u64).div_ceil(4)
            } else {
                (n_dim as u64).div_ceil(8)
            },
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

/// Non-ICB fallback for [`crate::thunk::Thunk::Q6kHead1bArgmax`]: builds the
/// temporary 2-bit FWHT shortlist table and executes all 4 shortlist+rescore stages.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q6k_head1b_argmax_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    arena: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x_off: usize,
    w_raw: usize,
    dst_off: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    let Some(dev) = crate::device::metal_device() else {
        return;
    };
    let Ok(scr) = k.q8_split_scratch() else {
        return;
    };
    let nb = (k_dim / 256) as u32;
    let idx_bytes = ((n_dim as u64) * (nb as u64) * 68).max(256);
    let idx_buf = dev
        .device
        .new_buffer(idx_bytes, crate::mtl::MTLResourceOptions::StorageModePrivate);

    let x_u64 = x_off as u64;
    let w_u64 = w_raw as u64;
    let dst_u64 = dst_off as u64;
    let zero_u64 = 0u64;
    let m_u32 = m_dim as u32;
    let k_u32 = k_dim as u32;
    let n_u32 = n_dim as u32;
    let n_tg = n_u32.div_ceil(8).min(256);
    let n_cand = n_tg * 2;

    enc.set_compute_pipeline_state(&k.q6k_build_head1b);
    enc.set_buffer(0, Some(w_buffer), 0);
    enc.set_buffer(1, Some(&idx_buf), 0);
    enc.set_bytes(2, 8, &w_u64 as *const u64 as *const _);
    enc.set_bytes(3, 8, &zero_u64 as *const u64 as *const _);
    enc.set_bytes(4, 4, &nb as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_u32 as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: n_u32 as u64,
            height: nb as u64,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    intra_thunk_barrier(enc);

    enc.set_compute_pipeline_state(&k.head1b_fwht_x);
    enc.set_buffer(0, Some(arena), 0);
    enc.set_buffer(1, Some(scr), 0);
    enc.set_bytes(2, 8, &x_u64 as *const u64 as *const _);
    enc.set_bytes(3, 4, &m_u32 as *const u32 as *const _);
    enc.set_bytes(4, 4, &k_u32 as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: nb as u64,
            height: m_u32 as u64,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    intra_thunk_barrier(enc);

    enc.set_compute_pipeline_state(&k.head1b_shortlist_m8);
    enc.set_buffer(0, Some(scr), 0);
    enc.set_buffer(1, Some(&idx_buf), 0);
    enc.set_bytes(2, 8, &zero_u64 as *const u64 as *const _);
    enc.set_bytes(3, 4, &m_u32 as *const u32 as *const _);
    enc.set_bytes(4, 4, &k_u32 as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_u32 as *const u32 as *const _);
    enc.set_bytes(6, 4, &n_tg as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: n_tg as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    intra_thunk_barrier(enc);

    enc.set_compute_pipeline_state(&k.head1b_rescore_q6k);
    enc.set_buffer(0, Some(arena), 0);
    enc.set_buffer(1, Some(scr), 0);
    enc.set_buffer(2, Some(w_buffer), 0);
    enc.set_bytes(3, 8, &x_u64 as *const u64 as *const _);
    enc.set_bytes(4, 8, &w_u64 as *const u64 as *const _);
    enc.set_bytes(5, 4, &m_u32 as *const u32 as *const _);
    enc.set_bytes(6, 4, &k_u32 as *const u32 as *const _);
    enc.set_bytes(7, 4, &n_cand as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_cand as u64).div_ceil(4),
            height: m_u32 as u64,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    intra_thunk_barrier(enc);

    enc.set_compute_pipeline_state(&k.head1b_argmax_reduce);
    enc.set_buffer(0, Some(arena), 0);
    enc.set_buffer(1, Some(scr), 0);
    enc.set_bytes(2, 8, &dst_u64 as *const u64 as *const _);
    enc.set_bytes(3, 4, &n_cand as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: m_u32 as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

/// Small-M (`2..=8`) medium-N (`n < 16384`) Q8_0 4-way split-K MMA (`BM=8, BN=8, BK=128`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mm_f16_m8_k4_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    let sk = crate::icb::q8_sk_count(
        m_dim as u32,
        k_dim as u32,
        n_dim as u32,
        rlx_ir::quant::QuantScheme::GgufQ8_0,
    );
    if sk > 1
        && (m_dim as u64 * n_dim as u64 * sk as u64) <= 524_288
        && let Ok(scr) = k.q8_split_scratch()
    {
        enc.memory_barrier_buffers();
        enc.set_compute_pipeline_state(if m_dim > 8 {
            &k.q8_0_mm_f16_m16_k4_sk
        } else {
            &k.q8_0_mm_f16_m8_k4_sk
        });
        enc.set_buffer(0, Some(buffer), 0);
        let x_u = x as u64;
        let w_u = w_q as u64;
        let m_u = m_dim as u32;
        let k_u = k_dim as u32;
        let n_u = n_dim as u32;
        enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
        enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
        enc.set_buffer(3, Some(scr), 0);
        enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
        enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
        enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
        enc.set_buffer(7, Some(w_buffer), 0);
        enc.set_bytes(8, 4, &sk as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (n_dim as u64).div_ceil(8),
                height: sk as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        let d_u = dst as u64;
        enc.set_compute_pipeline_state(&k.q8_0_sk_reduce);
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_buffer(1, Some(scr), 0);
        enc.set_bytes(2, 8, &d_u as *const u64 as *const _);
        enc.set_bytes(3, 4, &m_u as *const u32 as *const _);
        enc.set_bytes(4, 4, &n_u as *const u32 as *const _);
        enc.set_bytes(5, 4, &sk as *const u32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: n_dim as u64,
                height: m_dim as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256u64.min(n_dim as u64).max(1),
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        return;
    }
    let use_bn16 = m_dim <= 8
        && n_dim >= 2048
        && k_dim.is_multiple_of(128)
        && rlx_ir::env::var("RLX_Q8_BN16").as_deref() != Some("0");
    enc.set_compute_pipeline_state(if m_dim > 8 {
        &k.q8_0_mm_f16_m16_k4
    } else if use_bn16 {
        &k.q8_0_mm_f16_m8_k8_bn16
    } else {
        &k.q8_0_mm_f16_m8_k4
    });
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    let cols_per_tg = if use_bn16 { 16u64 } else { 8u64 };
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_dim as u64).div_ceil(cols_per_tg),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

/// Small-M (`2..=8`) F16 `simdgroup_half8x8` tile (`BM=8, BN={8,32}`, 128 thr).
#[allow(clippy::too_many_arguments)]
fn encode_mm_m8_tiled_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
    cols_per_tg: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_dim as u64).div_ceil(cols_per_tg as u64),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mm_m8_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_mm_m8_tiled_wb(
        enc, pipeline, buffer, w_buffer, x, w_q, dst, m_dim, k_dim, n_dim, 32,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mm_m8_k4_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_mm_m8_tiled_wb(
        enc, pipeline, buffer, w_buffer, x, w_q, dst, m_dim, k_dim, n_dim, 8,
    );
}

pub(crate) fn encode_qk_mm_f32_xs(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_qk_mm_f32_xs_wb(
        enc, pipeline, buffer, buffer, x, w_q, dst, m_dim, k_dim, n_dim,
    )
}

/// [`encode_qk_mm_f32_xs`] binding `w_buffer` at both index 7 (`q8_0_mm_f32_xs`)
/// and index 20 (`q4k_mm_f32_xs`, `q5k_mm_f32_xs`, `q6k_mm_f32_xs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qk_mm_f32_xs_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    bind_gguf_weight(enc, w_buffer);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    // Must match Q{4,5}K_MMX_TM / Q{4,5}K_MMX_TG in dequant_gguf.msl.
    const TM: u64 = 8;
    const TG: u64 = 64;
    let grid = crate::mtl::MTLSize {
        width: (n_dim as u64).div_ceil(TG),
        height: (m_dim as u64).div_ceil(TM),
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: TG,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// `nvfp4_mm_f32_tm4` / `tm8`: `m` (2..=8) rows against one NVFP4 weight
/// matrix, the `_off` ABI (`0` arena, `1/2/3` x/w/dst byte offsets, `4/5/6`
/// m/k/n, `7` the weight buffer). Each row's dot is the plain GEMV's, so a row
/// is bit-identical to running it alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_nvfp4_mm_f32_sm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_dim as u64).div_ceil(8),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
}

/// Simdgroup Q8_0 GEMM for a **small M** (a verify pass: 2..=8 rows).
///
/// One threadgroup per 8 output columns (`Q8_0_NSG · Q8_0_NR0`), 128 threads,
/// one dispatch for all `m_dim` rows: each 34-byte weight block is read once
/// and feeds every active row, and every row reduces with its own 32-lane
/// `simd_sum` — the same layout `q8_0_mv_f32_sg` uses, so row `m` is
/// bit-identical to running the GEMV on that row. `pipeline` is
/// `q8_0_mm_f32_sg_tm4` for `m <= 4` and `q8_0_mm_f32_sg_tm8` for `m <= 8`.
pub(crate) fn encode_q8_0_mm_f32_sg_mm_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    // Must match `Q8_0_NSG` columns per 128-thread threadgroup in
    // `dequant_gguf.msl`: one column per simdgroup for BOTH
    // `q8_0_mm_f32_sg_tm4` and `q8_0_mm_f32_sg_tm8`, so `sumf[TM]` stays at
    // 4 or 8 floats and the kernel does not spill.
    let grid = crate::mtl::MTLSize {
        width: (n_dim as u64).div_ceil(4),
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 128,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Fused Q4_K_M GEMV: `dst[n] = sum_k x[k] * dequant(w[n,k])` in one
/// pass, skipping the f32 dequant scratch the dequant + MPS sgemm path
/// would write. Caller must guarantee `k_dim % 256 == 0`. Decode-only
/// (`m == 1`) — m > 1 still falls through to the legacy GPU path.
/// Generate a fused single-pass decode-GEMV encoder for one K-quant / block
/// scheme. Every such kernel takes the identical 6 buffers (arena, x_off,
/// w_off, dst_off, k_dim, n_dim) and dispatches one thread per output row —
/// only the `Kernels` pipeline field differs. One invocation per quant/precision
/// (e.g. `fused_mv_encoder!(encode_q3k_mv_f32, q3k_mv_f32)`); add a matching MSL
/// kernel + `Kernels` field and the whole encoder is generated.
macro_rules! fused_mv_encoder {
    ($fn_name:ident, $pipe:ident) => {
        pub(crate) fn $fn_name(
            enc: &crate::mtl::ComputeCommandEncoderRef,
            k: &crate::kernels::Kernels,
            buffer: &crate::mtl::Buffer,
            x: usize,
            w_q: usize,
            dst: usize,
            k_dim: usize,
            n_dim: usize,
        ) {
            enc.set_compute_pipeline_state(&k.$pipe);
            enc.set_buffer(0, Some(buffer), 0);
            let x_u = x as u64;
            enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
            let w_u = w_q as u64;
            enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
            let d_u = dst as u64;
            enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
            let k_u = k_dim as u32;
            enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
            let n_u = n_dim as u32;
            enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
            let grid = crate::mtl::MTLSize {
                width: n_dim as u64,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 256.min(n_dim) as u64,
                height: 1,
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
    };
}

// One line per quant/precision — MSL kernel + `Kernels` field is all else needed.
fused_mv_encoder!(encode_q3k_mv_f32, q3k_mv_f32); // Q3_K_S trunk bulk weights
fused_mv_encoder!(encode_q6k_mv_f32, q6k_mv_f32); // Q6_K LM head

/// Fused Q5_K GEMV — same launch shape as `encode_q4k_mv_f32`.
/// Fused Q2_K GEMV — same launch shape as `encode_q4k_mv_f32`.
pub(crate) fn encode_q2k_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q2k_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused Q1_0 GEMV: `dst[n] = sum_k x[k] * dequant(w[n,k])` reading the packed
/// 1-bit weight directly. Decode-only (`m == 1`); caller guarantees
/// `k_dim % 128 == 0`. Skips the dequant-scratch + MPS sgemm path (whose shared
/// scratch races and zeros large-n Q1_0 outputs in the full Bonsai-27B graph).
pub(crate) fn encode_q5k_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q5k_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused Q1_0 GEMV: `dst[n] = sum_k x[k] * dequant(w[n,k])` reading the packed
/// 1-bit weight directly. Decode-only (`m == 1`); caller guarantees
/// `k_dim % 128 == 0`. Skips the dequant-scratch + MPS sgemm path (whose shared
/// scratch races and zeros large-n Q1_0 outputs in the full Bonsai-27B graph).
pub(crate) fn encode_q4k_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q4k_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused Q1_0 GEMV: `dst[n] = sum_k x[k] * dequant(w[n,k])` reading the packed
/// 1-bit weight directly. Decode-only (`m == 1`); caller guarantees
/// `k_dim % 128 == 0`. Skips the dequant-scratch + MPS sgemm path (whose shared
/// scratch races and zeros large-n Q1_0 outputs in the full Bonsai-27B graph).
pub(crate) fn encode_q1_0_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_raw: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    let pipeline = match scheme {
        rlx_ir::QuantScheme::GgufQ1_0 => &k.q1_0_mv_f32,
        rlx_ir::QuantScheme::GgufQ2_0 => &k.q2_0_mv_f32,
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_raw as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    // Weight may live in the external weight buffer (large params) or the arena
    // (small params) — the caller resolves the tag and passes the raw offset.
    enc.set_buffer(7, Some(w_buffer), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused G8_0 decode GEMV (Doses AI Pestle `token_embd` / lm_head).
///
/// Reads the packed weight directly — no f32 dequant scratch. Pestle's head is
/// `[248320, 5120]`, so the scratch path costs a ~5 GiB slab *and* re-runs the
/// whole dequant every decoded token. Constraints: `m == 1`, `k % 32 == 0`
/// (block size), `n % 8 == 0` (caller enforces).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_g8_0_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_raw: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    x_f16: bool,
    dst_f16: bool,
) {
    enc.set_compute_pipeline_state(&k.g8_0_mv_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_raw as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_v = k_dim as u32;
    enc.set_bytes(4, 4, &k_v as *const u32 as *const _);
    let n_v = n_dim as u32;
    enc.set_bytes(5, 4, &n_v as *const u32 as *const _);
    let flags: u32 = u32::from(x_f16)
        | (u32::from(dst_f16) << 1)
        | (u32::from(rlx_ir::env::flag("RLX_METAL_G8_0_SCALAR")) << 2);
    enc.set_bytes(6, 4, &flags as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    // NSG=2 simdgroups per threadgroup, G8_NR0=8 rows per simdgroup.
    const NSG: u64 = 2;
    let n_output_groups = (n_dim.div_ceil(8)) as u64;
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Simdgroup-cooperative Q1_0 GEMV (llama.cpp `kernel_mul_mv_q1_0_f32`).
/// 32 threads share x reads and produce 8 outputs via `simd_sum`.
/// Constraint: `n_dim % 8 == 0` (caller enforces).
pub(crate) fn encode_q1_0_mv_f32_sg_flags(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_raw: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    x_f16: bool,
    dst_f16: bool,
) {
    let pipeline = match scheme {
        rlx_ir::QuantScheme::GgufQ1_0 => &k.q1_0_mv_f32_sg,
        rlx_ir::QuantScheme::GgufQ2_0 => &k.q2_0_mv_f32_sg,
        rlx_ir::QuantScheme::GgufPtq1_0 => {
            if rlx_ir::env::flag("RLX_METAL_PTQ1_0_INT_PIPE") {
                &k.ptq1_0_mv_f32_sg
            } else {
                &k.ptq1_0_mv_f32_sg_fp
            }
        }
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_raw as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let (nsg, nr0) = match scheme {
        rlx_ir::QuantScheme::GgufPtq1_0 => (
            // Sweepable without a rebuild: RLX_METAL_PTQ1_0_NSG. Default 2,
            // matching the sibling Q1_0/Q2_0 kernels. 4 looked marginally
            // better in two of three partial readings but was never
            // separable from background load on the tuning machine, and an
            // unjustified default is worse than a boring one — see
            // `ptq1_0_gemv_bandwidth`, which settles it in one command on an
            // idle box.
            rlx_ir::env::parse_or("RLX_METAL_PTQ1_0_NSG", 2u64).clamp(1, 8),
            4usize,
        ),
        _ => (2u64, 8usize),
    };
    let flags: u32 = u32::from(x_f16)
        | (u32::from(dst_f16) << 1)
        // bit 2: fall back to the scalar byte inner loop (A/B only).
        | (u32::from(rlx_ir::env::flag("RLX_METAL_Q2_0_SCALAR")) << 2)
        // bits 8..16: simdgroups per threadgroup (PTQ1_0's kernel reads it).
        | ((nsg as u32 & 0xFF) << 8);
    enc.set_bytes(6, 4, &flags as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    // Simdgroups per threadgroup, and rows each accumulates. Both must match
    // the kernel's `*_NSG` / `*_NR0`. PTQ1_0 carries fewer rows (its dot
    // stages 17 floats of collapse coefficients per thread) and more
    // simdgroups, which is what hides the latency of its byte-wise loads.

    let nsg_v = nsg;
    #[allow(non_snake_case)]
    let NSG: u64 = nsg_v;
    let n_output_groups = (n_dim.div_ceil(nr0)) as u64;
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Shared-x dual Q1_0 GEMV (simdgroup): one `x` feed, two weight matrices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q1_0_dual_mv_f32_sg_flags(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w0_raw: usize,
    w1_raw: usize,
    dst0: usize,
    dst1: usize,
    k_dim: usize,
    n0: usize,
    n1: usize,
    x_f16: bool,
    dst_f16: bool,
) {
    let pipeline = match scheme {
        rlx_ir::QuantScheme::GgufQ1_0 => &k.q1_0_dual_mv_f32_sg,
        rlx_ir::QuantScheme::GgufQ2_0 => &k.q2_0_dual_mv_f32_sg,
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w0_u = w0_raw as u64;
    enc.set_bytes(2, 8, &w0_u as *const u64 as *const _);
    let w1_u = w1_raw as u64;
    enc.set_bytes(3, 8, &w1_u as *const u64 as *const _);
    let d0_u = dst0 as u64;
    enc.set_bytes(4, 8, &d0_u as *const u64 as *const _);
    let d1_u = dst1 as u64;
    enc.set_bytes(5, 8, &d1_u as *const u64 as *const _);
    let dims: [u32; 4] = [
        k_dim as u32,
        n0 as u32,
        n1 as u32,
        u32::from(x_f16) | (u32::from(dst_f16) << 1),
    ];
    enc.set_bytes(6, 16, dims.as_ptr() as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    const NSG: u64 = 2;
    let n_max = n0.max(n1);
    let n_output_groups = (n_max.div_ceil(8)) as u64;
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused Q1_0 GEMM (`m > 1`, prefill): reads the packed 1-bit weight directly,
/// accumulating a TM=8 row tile per thread — replaces the dequant-to-f32 scratch
/// + MPS sgemm path for Q1_0. Caller guarantees `k_dim % 128 == 0`.
pub(crate) fn encode_q1_0_mm_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_raw: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    let pipeline = match scheme {
        rlx_ir::QuantScheme::GgufQ1_0 => &k.q1_0_mm_f32,
        rlx_ir::QuantScheme::GgufQ2_0 => &k.q2_0_mm_f32,
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_raw as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    const TM: u64 = 8;
    let row_tiles = (m_dim as u64).div_ceil(TM);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: row_tiles,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: (n_dim as u64).min(64),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused decode MLP gate+up packed GEMV dispatch (`m == 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fused_mlp_gate_up_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    gate_w: usize,
    up_w: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let g_u = gate_w as u64;
    enc.set_bytes(2, 8, &g_u as *const u64 as *const _);
    let u_u = up_w as u64;
    enc.set_bytes(3, 8, &u_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(4, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused decode MLP gate+up packed GEMV with SwiGLU epilogue (`m == 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fused_mlp_gate_up_swiglu(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scheme: rlx_ir::quant::QuantScheme,
    x: usize,
    gate_w: usize,
    up_w: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    use rlx_ir::quant::QuantScheme;
    let pipeline = match scheme {
        QuantScheme::GgufQ4K => &k.q4k_swiglu_mv_f32,
        QuantScheme::GgufQ5_0 => &k.q5_0_swiglu_mv_f32,
        other => panic!("encode_fused_mlp_gate_up_swiglu: unsupported {other:?}"),
    };
    encode_fused_mlp_gate_up_mv_f32(enc, pipeline, buffer, x, gate_w, up_w, dst, k_dim, n_dim);
}

/// Fused Q1_0 gate+up+SwiGLU (`m == 1`). Weights in `w_buffer` (arena or external).
/// Uses simdgroup cooperative GEMV when `n_dim % 8 == 0` (Bonsai dims).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q1_0_swiglu_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    gate_raw: usize,
    up_raw: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    x_f16: bool,
    dst_f16: bool,
) {
    let use_sg = n_dim.is_multiple_of(8)
        && match scheme {
            rlx_ir::QuantScheme::GgufQ1_0 => !rlx_ir::env::flag("RLX_METAL_Q1_0_SG_DISABLE"),
            rlx_ir::QuantScheme::GgufQ2_0 => !rlx_ir::env::flag("RLX_METAL_Q2_0_SG_DISABLE"),
            _ => false,
        };
    let pipeline = match (scheme, use_sg) {
        (rlx_ir::QuantScheme::GgufQ1_0, true) => &k.q1_0_swiglu_mv_f32_sg,
        (rlx_ir::QuantScheme::GgufQ1_0, false) => &k.q1_0_swiglu_mv_f32,
        (rlx_ir::QuantScheme::GgufQ2_0, true) => &k.q2_0_swiglu_mv_f32_sg,
        (rlx_ir::QuantScheme::GgufQ2_0, false) => &k.q2_0_swiglu_mv_f32,
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let g_u = gate_raw as u64;
    enc.set_bytes(2, 8, &g_u as *const u64 as *const _);
    let u_u = up_raw as u64;
    enc.set_bytes(3, 8, &u_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(4, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    if use_sg {
        let flags: u32 = u32::from(x_f16)
        | (u32::from(dst_f16) << 1)
        // bit 2: fall back to the scalar byte inner loop (A/B only).
        | (u32::from(rlx_ir::env::flag("RLX_METAL_Q2_0_SCALAR")) << 2);
        enc.set_bytes(8, 4, &flags as *const u32 as *const _);
        const NSG: u64 = 2;
        let n_output_groups = (n_dim.div_ceil(8)) as u64;
        let n_threadgroups = n_output_groups.div_ceil(NSG);
        let grid = crate::mtl::MTLSize {
            width: n_threadgroups * NSG * 32,
            height: 1,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: NSG * 32,
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    } else {
        let grid = crate::mtl::MTLSize {
            width: n_dim as u64,
            height: 1,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 256.min(n_dim) as u64,
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    }
}

/// Fused Q1_0 down GEMV + residual add (`m == 1`).
/// Uses simdgroup cooperative GEMV when `n_dim % 8 == 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q1_0_mv_residual_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_raw: usize,
    res: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    x_f16: bool,
    dst_f16: bool,
    res_f16: bool,
) {
    let use_sg = n_dim.is_multiple_of(8)
        && match scheme {
            rlx_ir::QuantScheme::GgufQ1_0 => !rlx_ir::env::flag("RLX_METAL_Q1_0_SG_DISABLE"),
            rlx_ir::QuantScheme::GgufQ2_0 => !rlx_ir::env::flag("RLX_METAL_Q2_0_SG_DISABLE"),
            _ => false,
        };
    let pipeline = match (scheme, use_sg) {
        (rlx_ir::QuantScheme::GgufQ1_0, true) => &k.q1_0_mv_residual_f32_sg,
        (rlx_ir::QuantScheme::GgufQ1_0, false) => &k.q1_0_mv_residual_f32,
        (rlx_ir::QuantScheme::GgufQ2_0, true) => &k.q2_0_mv_residual_f32_sg,
        (rlx_ir::QuantScheme::GgufQ2_0, false) => &k.q2_0_mv_residual_f32,
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_raw as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let r_u = res as u64;
    enc.set_bytes(4, 8, &r_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    if use_sg {
        let flags: u32 = u32::from(x_f16) | (u32::from(dst_f16) << 1) | (u32::from(res_f16) << 2);
        enc.set_bytes(8, 4, &flags as *const u32 as *const _);
        const NSG: u64 = 2;
        let n_output_groups = (n_dim.div_ceil(8)) as u64;
        let n_threadgroups = n_output_groups.div_ceil(NSG);
        let grid = crate::mtl::MTLSize {
            width: n_threadgroups * NSG * 32,
            height: 1,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: NSG * 32,
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    } else {
        let grid = crate::mtl::MTLSize {
            width: n_dim as u64,
            height: 1,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 256.min(n_dim) as u64,
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    }
}

/// Fused decode MLP gate+up packed GEMV with GELU-approx epilogue (`m == 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fused_mlp_gate_up_gelu(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scheme: rlx_ir::quant::QuantScheme,
    x: usize,
    gate_w: usize,
    up_w: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    use rlx_ir::quant::QuantScheme;
    let pipeline = match scheme {
        QuantScheme::GgufQ4K => &k.q4k_gelu_mv_f32,
        QuantScheme::GgufQ5_0 => &k.q5_0_gelu_mv_f32,
        other => panic!("encode_fused_mlp_gate_up_gelu: unsupported {other:?}"),
    };
    encode_fused_mlp_gate_up_mv_f32(enc, pipeline, buffer, x, gate_w, up_w, dst, k_dim, n_dim);
}

/// Fused decode MLP down-projection GEMV + residual add (`m == 1`).
/// `dst[j] = res[j] + down(x)[j]`. `pipeline` selects Q4_K / Q5_0 / Q6_K.
/// one thread per output column. Caller guarantees `k_dim % 256 == 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q4k_mv_residual_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    res: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let r_u = res as u64;
    enc.set_bytes(4, 8, &r_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Simdgroup-cooperative Q4_K down+residual GEMV (`m == 1`). Same result as
/// `encode_q4k_mv_residual_f32` but ~5× the bandwidth: NSG=4 simdgroups per
/// threadgroup, Q4K_NR0=2 rows each, 32 lanes cooperate per row. Dispatch grid
/// MUST match `q4k_mv_residual_f32_sg` (`nr0` = 2 rows a simdgroup) and
/// `q6k_mv_residual_f32_sg` (1) in dequant_gguf.msl.
pub(crate) fn encode_qk_mv_residual_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    res: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    nr0: u64,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let r_u = res as u64;
    enc.set_bytes(4, 8, &r_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const NSG: u64 = 4;
    let n_output_groups = (n_dim as u64).div_ceil(nr0);
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Simdgroup-cooperative Q4_K gate+up+SwiGLU GEMV (`m == 1`). Same result as
/// `encode_fused_mlp_gate_up_swiglu` (Q4_K path) but ~5× the bandwidth; shares
/// the x slice across the gate and up reductions. Dispatch grid MUST match
/// `q4k_swiglu_mv_f32_sg` in dequant_gguf.msl.
pub(crate) fn encode_q4k_glu_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    gate_w: usize,
    up_w: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let g_u = gate_w as u64;
    enc.set_bytes(2, 8, &g_u as *const u64 as *const _);
    let u_u = up_w as u64;
    enc.set_bytes(3, 8, &u_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(4, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const NSG: u64 = 4;
    const NR0: u64 = 2;
    let n_output_groups = (n_dim as u64).div_ceil(NR0);
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_q4_0_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q4_0_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_q4_1_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q4_1_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_q8_0_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_q8_0_mv_f32_wb(enc, k, buffer, buffer, x, w_q, dst, k_dim, n_dim)
}

/// Whether [`encode_grouped_mv_routed`] covers `scheme` at width `k_dim`.
pub(crate) fn grouped_mv_routed_ok(scheme: rlx_ir::quant::QuantScheme, k_dim: usize) -> bool {
    if rlx_ir::env::flag("RLX_METAL_ROUTED_MV_DISABLE")
        || rlx_ir::env::flag("RLX_METAL_GROUPED_GEMV_DISABLE")
    {
        return false;
    }
    match scheme {
        rlx_ir::quant::QuantScheme::GgufQ8_0 => k_dim.is_multiple_of(32),
        rlx_ir::quant::QuantScheme::GgufIQ4XS => {
            k_dim.is_multiple_of(256) && !rlx_ir::env::flag("RLX_METAL_IQ4XS_FUSED_DISABLE")
        }
        rlx_ir::quant::QuantScheme::GgufNVFP4 => {
            k_dim.is_multiple_of(64) && !rlx_ir::env::flag("RLX_METAL_NVFP4_MV_DISABLE")
        }
        rlx_ir::quant::QuantScheme::GgufQ5K => k_dim.is_multiple_of(256),
        rlx_ir::quant::QuantScheme::GgufQ4K => k_dim.is_multiple_of(256),
        // `bf16_row_dot` steps four values at a time.
        rlx_ir::quant::QuantScheme::GgufBF16 => k_dim.is_multiple_of(4),
        s if routed_row_dot_reads_lut(s).is_some() => {
            k_dim.is_multiple_of(s.gguf_block_size() as usize)
        }
        _ => false,
    }
}

/// For a scheme with a `DQ_MV_ROUTED` kernel in `dequant_gguf.msl`, whether
/// that kernel reads the IQ codebook (buffer 10).
fn routed_row_dot_reads_lut(scheme: rlx_ir::quant::QuantScheme) -> Option<bool> {
    use rlx_ir::quant::QuantScheme as Q;
    match scheme {
        Q::GgufQ3K | Q::GgufIQ4NL | Q::GgufMXFP4 | Q::GgufQ2_0G64 | Q::GgufBF16 => Some(false),
        Q::GgufIQ2XXS
        | Q::GgufIQ2XS
        | Q::GgufIQ2S
        | Q::GgufIQ3XXS
        | Q::GgufIQ3S
        | Q::GgufIQ1S
        | Q::GgufIQ1M => Some(true),
        _ => None,
    }
}

/// `dst[i, :] *= scale[idx[i]]` — the per-expert outer scale of a grouped
/// matmul on the paths that cannot fold it into the GEMV (host dequant,
/// per-row GEMV, grouped GEMM). One f32 multiply per element, exactly what the
/// decomposed graph's `Mul` did.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_grouped_row_scale(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dst: usize,
    expert_idx: usize,
    scale: (&crate::mtl::Buffer, usize),
    rows: usize,
    cols: usize,
    num_experts: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let (s_buf, s_off) = scale;
    enc.set_compute_pipeline_state(&k.grouped_row_scale_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let d_u = dst as u64;
    enc.set_bytes(1, 8, &d_u as *const u64 as *const _);
    let i_u = expert_idx as u64;
    enc.set_bytes(2, 8, &i_u as *const u64 as *const _);
    let s_u = s_off as u64;
    enc.set_bytes(3, 8, &s_u as *const u64 as *const _);
    let (r_u, c_u, e_u) = (rows as u32, cols as u32, num_experts as u32);
    enc.set_bytes(4, 4, &r_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &c_u as *const u32 as *const _);
    enc.set_bytes(6, 4, &e_u as *const u32 as *const _);
    enc.set_buffer(7, Some(s_buf), 0);
    let total = (rows * cols) as u64;
    let ew = k.grouped_row_scale_f32.thread_execution_width().max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: total,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: ew.min(total).max(1),
            height: 1,
            depth: 1,
        },
    );
}

/// Whether the routed NVFP4 GEMV takes the BINNED verify kernel
/// (`nvfp4_mm_routed_f32_binned`): a GPU prelude partitions the rows by expert
/// and each active slab is then read once across its rows.
///
/// Only the 16..=64 (token, expert) verify band has repeated experts to
/// exploit; solo decode (`m <= 8`) and prefill (`m > 64`) keep the plain GEMV.
/// The prelude's counters are sized for `NVFP4_BIN_MAX_EXPERTS` experts.
///
/// OPT IN with `RLX_METAL_NVFP4_BINNED=1`. Default OFF: Neon-14c measured the
/// binned pass cost +21.98 ms against the plain kernel in the shipped verify
/// shape (61.81 tok/s vs 75.49), so the prelude is dead weight on that path —
/// the partition is correct (parity tests cover it) but the shape does not pay.
pub fn nvfp4_routed_binned(m: usize, num_experts: usize) -> bool {
    (16..=64).contains(&m)
        && num_experts <= crate::kernels::NVFP4_BIN_MAX_EXPERTS
        && rlx_ir::env::flag_or("RLX_METAL_NVFP4_BINNED", false)
}

/// Whether the routed NVFP4 GEMV takes the coalesced verify kernel
/// (`nvfp4_mm_routed_f32_coalesced`) rather than the plain one.
///
/// The older in-kernel grouping: every threadgroup scans `idx[0..row]` for its
/// leader and up to 4 rows share a slab. `nvfp4_routed_binned` supersedes it
/// where the bin prelude is available, so this is now an OPT-IN A/B knob
/// (`RLX_METAL_NVFP4_COALESCE=1`): 2k measured the plain kernel faster than
/// this one, and 2j before that spilled in the wide `acc[4][8]` form.
///
/// The ICB arm in `icb.rs` calls this too — the two paths must agree or a
/// segment records a kernel/grid the predicate counted differently.
pub fn nvfp4_routed_coalesced(m: usize) -> bool {
    (16..=64).contains(&m) && rlx_ir::env::flag_or("RLX_METAL_NVFP4_COALESCE", false)
}

/// Whether the routed NVFP4 GEMV takes the compact active-worklist form
/// (`nvfp4_mm_routed_f32_worklist`): a one-threadgroup prelude writes one item
/// per run of consecutive rows naming the same expert, and the GEMV launches
/// `ceil(n/16) · m` threadgroups (16 columns per 128-thread threadgroup,
/// matching the plain kernel) instead of the binned form's
/// `ceil(n/8) · 129 · ceil(m/8)`.
///
/// Only the 9..=64 (token, expert) verify band is shaped for it: below that
/// there is nothing to group, above it the routing is spread over many experts
/// and the plain GEMV is already launch-light.
///
/// **Default OFF** (Pass-3c, `=1` opts in). Measured on `zeus` at `ctx=4096`:
/// `66.88 tok/s` with the worklist against `77.72 tok/s` without (`-14.0%`);
/// on `terminus` (`ctx=256`) the 96 `dequant_grouped_matmul_gguf` ops cost
/// `43.67–67.90 ms` with it against `30.61–45.44 ms` without. The extra
/// one-threadgroup prelude plus a second fenced command in every segment does
/// not pay for itself at the shipped verify shape. The plain GEMV (and the
/// binned/coalesced opt-ins) is the fast default until an `m = 64` kernel
/// beats it on hardware.
pub fn nvfp4_routed_worklist(m: usize) -> bool {
    (9..=64).contains(&m) && rlx_ir::env::flag_or("RLX_METAL_NVFP4_WORKLIST", false)
}

/// MoE GEMV for `m` rows in one dispatch, row `r` against expert
/// `expert_idx[r]` (f32, read on the GPU) of the bank at `w_q` in `w_buffer`.
/// Unlike [`encode_dequant_grouped_matmul_gguf_per_row`] it needs no host read
/// of the routing, so no flush of the command buffer before it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_grouped_mv_routed(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    scheme: rlx_ir::quant::QuantScheme,
    // Per-expert outer scale: the buffer it lives in (arena or weight buffer)
    // and its byte offset. Only the Q8_0 and NVFP4 routed kernels have the
    // binding, so anything else must apply it with
    // `encode_grouped_row_scale` instead.
    scale: Option<(&crate::mtl::Buffer, usize)>,
) {
    use rlx_ir::quant::QuantScheme as Q;
    // Three MSL functions can serve `GgufNVFP4`: the plain GEMV, the in-kernel
    // coalesced form (opt-in) and the binned form (default in the verify band).
    // The pipeline, the grid and the binds below all follow these two flags.
    let binned = matches!(scheme, Q::GgufNVFP4)
        && !nvfp4_routed_worklist(m)
        && nvfp4_routed_binned(m, num_experts);
    let coalesced = !binned && matches!(scheme, Q::GgufNVFP4) && nvfp4_routed_coalesced(m);
    let worklist = matches!(scheme, Q::GgufNVFP4) && nvfp4_routed_worklist(m);
    let pipeline = match scheme {
        Q::GgufQ8_0 => &k.q8_0_mv_routed_f32,
        Q::GgufIQ4XS => &k.iq4_xs_mv_routed_f32,
        Q::GgufNVFP4 => {
            if worklist {
                &k.nvfp4_mm_routed_f32_worklist
            } else if binned {
                &k.nvfp4_mm_routed_f32_binned
            } else if coalesced {
                &k.nvfp4_mm_routed_f32_coalesced
            } else {
                &k.nvfp4_mv_routed_f32
            }
        }
        Q::GgufQ5K => &k.q5k_mv_routed_f32_sg,
        Q::GgufQ4K => &k.q4k_mv_routed_f32_sg,
        Q::GgufQ3K => &k.q3k_mv_routed_f32,
        Q::GgufIQ4NL => &k.iq4_nl_mv_routed_f32,
        Q::GgufMXFP4 => &k.mxfp4_mv_routed_f32,
        Q::GgufQ2_0G64 => &k.q2_0_g64_mv_routed_f32,
        Q::GgufIQ2XXS => &k.iq2_xxs_mv_routed_f32,
        Q::GgufIQ2XS => &k.iq2_xs_mv_routed_f32,
        Q::GgufIQ2S => &k.iq2_s_mv_routed_f32,
        Q::GgufIQ3XXS => &k.iq3_xxs_mv_routed_f32,
        Q::GgufIQ3S => &k.iq3_s_mv_routed_f32,
        Q::GgufIQ1S => &k.iq1_s_mv_routed_f32,
        Q::GgufIQ1M => &k.iq1_m_mv_routed_f32,
        Q::GgufBF16 => &k.bf16_mv_routed_f32,
        _ => unreachable!("routed GEMV scheme guard"),
    };
    let reads_lut = routed_row_dot_reads_lut(scheme) == Some(true);
    if reads_lut {
        // Buffer 10 is the IQ codebook on those schemes; the scale takes the
        // same slot on the two kernels that have it, so they cannot coexist.
        assert!(
            scale.is_none(),
            "{scheme:?} reads a codebook LUT at buffer 10 and has no per-expert \
             scale binding"
        );
        enc.set_buffer(10, Some(k.iq_grid_buffer()), 0);
    } else {
        let (s_buf, s_off) = scale.unwrap_or((buffer, 0));
        enc.set_buffer(10, Some(s_buf), 0);
        let s_off = s_off as u64;
        enc.set_bytes(11, 8, &s_off as *const u64 as *const _);
        let has = u32::from(scale.is_some());
        enc.set_bytes(12, 4, &has as *const u32 as *const _);
    }
    let slab = ((k_dim * n) / scheme.gguf_block_size() as usize
        * scheme.gguf_block_bytes() as usize) as u64;
    if binned {
        // The prelude partitions the rows by expert; the GEMV below reads the
        // table it writes, so on a Concurrent encoder the two need an explicit
        // order (the per-op path runs this encoder type under RLX_USE_ICB=1).
        enc.set_compute_pipeline_state(&k.nvfp4_bin_rows_u32);
        enc.set_buffer(0, Some(buffer), expert_idx as u64);
        let m_u = m as u32;
        enc.set_bytes(1, 4, &m_u as *const u32 as *const _);
        let e_u = num_experts as u32;
        enc.set_bytes(2, 4, &e_u as *const u32 as *const _);
        enc.set_buffer(3, Some(k.nvfp4_bin_buffer()), 0);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
    }
    if worklist {
        // One threadgroup writes the item table the GEMV reads; a Concurrent
        // encoder needs the explicit order.
        enc.set_compute_pipeline_state(&k.nvfp4_build_worklist_u32);
        enc.set_buffer(0, Some(buffer), expert_idx as u64);
        enc.set_buffer(
            1,
            Some(k.nvfp4_worklist_buffer()),
            crate::kernels::NVFP4_WORKLIST_ITEMS as u64,
        );
        enc.set_buffer(2, Some(k.nvfp4_worklist_buffer()), 0);
        let m_u = m as u32;
        enc.set_bytes(3, 4, &m_u as *const u32 as *const _);
        let e_u = num_experts as u32;
        enc.set_bytes(4, 4, &e_u as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
    }
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let (k_u, n_u, e_u) = (k_dim as u32, n as u32, num_experts as u32);
    if worklist {
        // Worklist layout: 1/2/3 offsets, 4/5 k/n, 6 weights, 7 items, 8 hdr,
        // 9 the slab stride (10/11/12 are the scale, bound above).
        for (i, v) in [input as u64, w_q as u64, dst as u64].iter().enumerate() {
            enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
        }
        enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
        enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
        enc.set_buffer(6, Some(w_buffer), 0);
        enc.set_buffer(
            7,
            Some(k.nvfp4_worklist_buffer()),
            crate::kernels::NVFP4_WORKLIST_ITEMS as u64,
        );
        enc.set_buffer(8, Some(k.nvfp4_worklist_buffer()), 0);
        enc.set_bytes(9, 8, &slab as *const u64 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (n as u64).div_ceil(16),
                height: m as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if binned {
        // Binned layout: 1/2/3 offsets, 4/5 k/n, 6 weights, 7 the bin table,
        // 8 n_bins, 9 the slab stride (10/11/12 are the scale, bound above).
        for (i, v) in [input as u64, w_q as u64, dst as u64].iter().enumerate() {
            enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
        }
        enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
        enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
        enc.set_buffer(6, Some(w_buffer), 0);
        enc.set_buffer(7, Some(k.nvfp4_bin_buffer()), 0);
        let nb_u = e_u + 1;
        enc.set_bytes(8, 4, &nb_u as *const u32 as *const _);
        enc.set_bytes(9, 8, &slab as *const u64 as *const _);
        let (cols, chunk) = (8u64, 8u64);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (n as u64).div_ceil(cols),
                height: nb_u as u64,
                depth: (m as u64).div_ceil(chunk),
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    for (i, v) in [input as u64, w_q as u64, dst as u64].iter().enumerate() {
        enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
    }
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(w_buffer), 0);
    let idx_u = expert_idx as u64;
    enc.set_bytes(7, 8, &idx_u as *const u64 as *const _);
    enc.set_bytes(8, 8, &slab as *const u64 as *const _);
    enc.set_bytes(9, 4, &e_u as *const u32 as *const _);
    if matches!(scheme, Q::GgufNVFP4) {
        // Plain: NR0=4, NSG=4 (128 thr/TG = 16 cols/TG), one threadgroup per
        // (column group, row). Coalesced: NR0=2 (8 cols/TG) and it groups the
        // rows that share an expert, so it also needs the row count at
        // buffer 13.
        let cols: u64 = if coalesced { 8 } else { 16 };
        if coalesced {
            let m_u = m as u32;
            enc.set_bytes(13, 4, &m_u as *const u32 as *const _);
        }
        let tgs = crate::mtl::MTLSize {
            width: (n as u64).div_ceil(cols),
            height: m as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        };
        enc.dispatch_thread_groups(tgs, tg);
    } else if matches!(scheme, Q::GgufQ8_0 | Q::GgufQ5K | Q::GgufQ4K | Q::GgufIQ4XS) {
        // Simdgroup-cooperative NR0=2, NSG=4 (128 thr/TG = 8 cols/TG), the same
        // shape `q8_0_mv_f32_sg` uses: one threadgroup per 8 columns of one
        // routed row, so a decode GEMV fills the GPU instead of launching one
        // thread per column. MUST match `Q8_0_R_NR0` / `Q8_0_R_NSG` in
        // dequant_gguf.msl.
        let cols_per_tg: usize = if matches!(scheme, Q::GgufIQ4XS) { 4 } else { 8 };
        let tgs = crate::mtl::MTLSize {
            width: n.div_ceil(cols_per_tg) as u64,
            height: m as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        };
        enc.dispatch_thread_groups(tgs, tg);
    } else {
        let grid = crate::mtl::MTLSize {
            width: n as u64,
            height: m as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 256.min(n) as u64,
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    }
}

/// Fused NVFP4 GEMV (`k % 64 == 0`), weight from `w_buffer` (the arena or
/// the shared weight buffer, `w_q` an offset into it).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_nvfp4_mv_f32_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.nvfp4_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    for (i, v) in [x as u64, w_q as u64, dst as u64].iter().enumerate() {
        enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
    }
    let (k_u, n_u) = (k_dim as u32, n_dim as u32);
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(w_buffer), 0);
    // Simdgroup-cooperative NR0=4, NSG=2 (64 thr/TG = 8 cols/TG).
    let tgs = crate::mtl::MTLSize {
        width: n_dim.div_ceil(8) as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(tgs, tg);
}

/// [`encode_q8_0_mv_f32`] reading the weight from `w_buffer` (the shared
/// weight buffer, `w_q` a raw offset into it) instead of the arena.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mv_f32_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q8_0_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(6, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq4_nl_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq4_nl_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq2_xxs_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq2_xxs_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Codebook weight-synthesis matmul. One thread per output column `gid ∈ [0,n)`;
/// the kernel loops over the `m` rows internally. `x`, `codebook`, `dst` are f32
/// arena tensors; `indices` is a packed U8 arena tensor (1 byte/elem).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_synth_matmul(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    indices: usize,
    codebook: usize,
    dst: usize,
    m: u32,
    k_dim: u32,
    n_dim: u32,
    entry_dim: u32,
    num_entries: u32,
    half: bool,
) {
    let split_k = m <= 8; // decode / small-M → split-K; else one-thread-per-output
    enc.set_compute_pipeline_state(match (split_k, half) {
        (true, false) => &k.synth_matmul_codebook,
        (true, true) => &k.synth_matmul_codebook_h,
        (false, false) => &k.synth_matmul_codebook_mm,
        (false, true) => &k.synth_matmul_codebook_mm_h,
    });
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let i_u = indices as u64;
    enc.set_bytes(2, 8, &i_u as *const u64 as *const _);
    let c_u = codebook as u64;
    enc.set_bytes(3, 8, &c_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(4, 8, &d_u as *const u64 as *const _);
    enc.set_bytes(5, 4, &k_dim as *const u32 as *const _);
    enc.set_bytes(6, 4, &n_dim as *const u32 as *const _);
    enc.set_bytes(7, 4, &entry_dim as *const u32 as *const _);
    enc.set_bytes(8, 4, &num_entries as *const u32 as *const _);
    enc.set_bytes(9, 4, &m as *const u32 as *const _);
    // Small M / decode: split-K — grid (32 lanes × n × m); each SIMD group's 32
    // lanes cooperate over the k-blocks + simd_sum, so the GPU isn't starved at
    // M=1. Large M: one thread per output element (n·m already saturates; split-K
    // there just adds reduction overhead).
    let (grid, tg) = if split_k {
        const KSPLIT: u64 = 32;
        (
            crate::mtl::MTLSize {
                width: KSPLIT,
                height: n_dim as u64,
                depth: m as u64,
            },
            crate::mtl::MTLSize {
                width: KSPLIT,
                height: 8u64.min(n_dim as u64).max(1),
                depth: 1,
            },
        )
    } else {
        // One thread per output element (fused prefill kernel; MPS wins here but
        // this is the correct all-shapes fallback).
        let tgh = 8u64.min(m as u64).max(1);
        let tgw = (256 / tgh).min(n_dim as u64).max(1);
        (
            crate::mtl::MTLSize {
                width: n_dim as u64,
                height: m as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tgw,
                height: tgh,
                depth: 1,
            },
        )
    };
    enc.dispatch_threads(grid, tg);
}

/// Threadgroup-tiled fused codebook matmul (`simdgroup_float8x8` MMAs). A 32×32
/// output tile per threadgroup (16 simdgroups × 32 threads = 512), reconstructing
/// the weight tile on-chip from u8 indices + the L1 codebook — no dense-weight DRAM
/// materialization, no MPS launch. Targets the medium-M regime where recon→MPS's
/// fixed reconstruct→scratch→MPS cost dominates. f32 only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_synth_matmul_tiled(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    indices: usize,
    codebook: usize,
    dst: usize,
    m: u32,
    k_dim: u32,
    n_dim: u32,
    entry_dim: u32,
    num_entries: u32,
    f16: bool,
) {
    enc.set_compute_pipeline_state(if f16 {
        &k.synth_matmul_codebook_tiled_h
    } else {
        &k.synth_matmul_codebook_tiled
    });
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let i_u = indices as u64;
    enc.set_bytes(2, 8, &i_u as *const u64 as *const _);
    let c_u = codebook as u64;
    enc.set_bytes(3, 8, &c_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(4, 8, &d_u as *const u64 as *const _);
    enc.set_bytes(5, 4, &k_dim as *const u32 as *const _);
    enc.set_bytes(6, 4, &n_dim as *const u32 as *const _);
    enc.set_bytes(7, 4, &entry_dim as *const u32 as *const _);
    enc.set_bytes(8, 4, &num_entries as *const u32 as *const _);
    enc.set_bytes(9, 4, &m as *const u32 as *const _);
    // One 64×64 output tile per threadgroup; 512 threads = 16 simdgroups (4×4),
    // each computing a 16×16 sub-tile (2×2 grid of 8×8 accumulators).
    let tg_count = crate::mtl::MTLSize {
        width: n_dim.div_ceil(64) as u64,
        height: m.div_ceil(64) as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32,
        height: 16,
        depth: 1,
    };
    enc.dispatch_thread_groups(tg_count, tg);
}

/// Reconstruct the dense f32 weight Wᵀ[n,k] from u8 indices + f32 codebook into
/// the arena scratch at `w_scratch` — the weight-only half of the m>8 recon→MPS
/// prefill path. Pair with `encode_mps_sgemm_bt(x, w_scratch, dst, m, k, n)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_synth_reconstruct(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    indices: usize,
    codebook: usize,
    w_scratch: usize,
    k_dim: u32,
    n_dim: u32,
    entry_dim: u32,
) {
    enc.set_compute_pipeline_state(&k.synth_reconstruct);
    enc.set_buffer(0, Some(buffer), 0);
    let i_u = indices as u64;
    enc.set_bytes(1, 8, &i_u as *const u64 as *const _);
    let c_u = codebook as u64;
    enc.set_bytes(2, 8, &c_u as *const u64 as *const _);
    let w_u = w_scratch as u64;
    enc.set_bytes(3, 8, &w_u as *const u64 as *const _);
    enc.set_bytes(4, 4, &k_dim as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_dim as *const u32 as *const _);
    enc.set_bytes(6, 4, &entry_dim as *const u32 as *const _);
    let nb = k_dim / entry_dim.max(1);
    let grid = crate::mtl::MTLSize {
        width: nb as u64,
        height: n_dim as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32u64.min(nb as u64).max(1),
        height: 8u64.min(n_dim as u64).max(1),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// KAN Gaussian-RBF spline activation. One thread per output element
/// `gid ∈ [0, rows·channels)`; channel `c = gid % channels`. `x`, `coeff`,
/// `dst` are f32 arena tensors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_spline_activation(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    coeff: usize,
    dst: usize,
    total: u32,
    channels: u32,
    num_basis: u32,
    grid_min: f32,
    grid_max: f32,
) {
    enc.set_compute_pipeline_state(&k.spline_activation);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let c_u = coeff as u64;
    enc.set_bytes(2, 8, &c_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    enc.set_bytes(4, 4, &total as *const u32 as *const _);
    enc.set_bytes(5, 4, &channels as *const u32 as *const _);
    enc.set_bytes(6, 4, &num_basis as *const u32 as *const _);
    enc.set_bytes(7, 4, &grid_min as *const f32 as *const _);
    enc.set_bytes(8, 4, &grid_max as *const f32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: total as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(total) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused synth backward: `dx` (`[m,k] = upstream·Ŵᵀ`, reconstruct-in-loop) or
/// `d_codebook` (`[num_entries, entry_dim]`, scatter-free block scan). One
/// dispatch, no tiling — see MSL `synth_bwd_dx` / `synth_bwd_codebook`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_synth_bwd(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    indices: usize,
    codebook: usize,
    upstream: usize,
    dst: usize,
    m: u32,
    n: u32,
    k_dim: u32,
    entry_dim: u32,
    num_entries: u32,
    dx: bool,
) {
    let d = entry_dim;
    let up = upstream as u64;
    let idx = indices as u64;
    let ds = dst as u64;
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(1, 8, &up as *const u64 as *const _);
    enc.set_bytes(2, 8, &idx as *const u64 as *const _);
    if dx {
        // buffer(3) = codebook; grid = (k, m).
        enc.set_compute_pipeline_state(&k.synth_bwd_dx);
        let cb = codebook as u64;
        enc.set_bytes(3, 8, &cb as *const u64 as *const _);
        enc.set_bytes(4, 8, &ds as *const u64 as *const _);
        enc.set_bytes(5, 4, &m as *const u32 as *const _);
        enc.set_bytes(6, 4, &n as *const u32 as *const _);
        enc.set_bytes(7, 4, &k_dim as *const u32 as *const _);
        enc.set_bytes(8, 4, &d as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: k_dim as u64,
            height: m as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 16.min(k_dim as u64).max(1),
            height: 16,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    } else {
        // buffer(3) = x; grid = (entry_dim, num_entries).
        enc.set_compute_pipeline_state(&k.synth_bwd_codebook);
        let xx = x as u64;
        enc.set_bytes(3, 8, &xx as *const u64 as *const _);
        enc.set_bytes(4, 8, &ds as *const u64 as *const _);
        enc.set_bytes(5, 4, &m as *const u32 as *const _);
        enc.set_bytes(6, 4, &n as *const u32 as *const _);
        enc.set_bytes(7, 4, &k_dim as *const u32 as *const _);
        enc.set_bytes(8, 4, &d as *const u32 as *const _);
        enc.set_bytes(9, 4, &num_entries as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: d as u64,
            height: num_entries as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: (d as u64).max(1),
            height: 64,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    }
}

pub(crate) fn encode_iq2_xs_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq2_xs_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq3_xxs_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq3_xxs_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq2_s_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq2_s_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq3_s_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq3_s_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq1_s_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq1_s_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// [`iq4_xs_mv_f32_sg`](crate::kernels::Kernels::iq4_xs_mv_f32_sg): one row
/// per simdgroup, `IQ4XS_NSG` (4) rows per threadgroup; `k_dim % 256 == 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_iq4_xs_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    const NSG: u64 = 4;
    enc.set_compute_pipeline_state(&k.iq4_xs_mv_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    for (i, v) in [x as u64, w_q as u64, dst as u64].iter().enumerate() {
        enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
    }
    let (k_u, n_u) = (k_dim as u32, n_dim as u32);
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_dim as u64).div_ceil(NSG),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32 * NSG,
            height: 1,
            depth: 1,
        },
    );
}

/// [`bf16_mv_f32_sg`](crate::kernels::Kernels::bf16_mv_f32_sg): one row per
/// simdgroup, 4 per threadgroup, the weight read from `w_buffer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_bf16_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    const NSG: u64 = 4;
    debug_assert!(k_dim.is_multiple_of(8) && w_q.is_multiple_of(16));
    enc.set_compute_pipeline_state(&k.bf16_mv_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    for (i, v) in [x as u64, w_q as u64, dst as u64].iter().enumerate() {
        enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
    }
    let (k_u, n_u) = (k_dim as u32, n_dim as u32);
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(w_buffer), 0);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_dim as u64).div_ceil(NSG),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32 * NSG,
            height: 1,
            depth: 1,
        },
    );
}

/// [`bf16_mm_f32_sg`](crate::kernels::Kernels::bf16_mm_f32_sg): `m > 1` BF16
/// GEMM (8 rows of M per threadgroup, 4 simdgroups = 4 output columns), reading
/// weights from `w_buffer` with 64-bit offsets.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_bf16_mm_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    const NSG: u64 = 4;
    const TM: u64 = 8;
    debug_assert!(k_dim.is_multiple_of(8) && w_q.is_multiple_of(16));
    enc.set_compute_pipeline_state(&k.bf16_mm_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    for (i, v) in [x as u64, w_q as u64, dst as u64].iter().enumerate() {
        enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
    }
    let (m_u, k_u, n_u) = (m_dim as u32, k_dim as u32, n_dim as u32);
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_dim as u64).div_ceil(NSG),
            height: (m_dim as u64).div_ceil(TM),
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32 * NSG,
            height: 1,
            depth: 1,
        },
    );
}

/// The `m == 1` GEMV of a GGUF `DequantMatMul` scheme that reads the packed
/// weight in place: the multiple `k` must be and the setting that turns it
/// off. Only schemes whose GEMV is taken from every buffer the weight can sit
/// in (BF16 and Q8_0 also from the shared weight buffer).
fn gguf_decode_gemv(scheme: rlx_ir::QuantScheme) -> Option<(usize, &'static str)> {
    use rlx_ir::QuantScheme as Q;
    Some(match scheme {
        Q::GgufQ2K => (256, "RLX_METAL_Q2K_FUSED_DISABLE"),
        Q::GgufQ3K => (256, "RLX_METAL_Q3K_FUSED_DISABLE"),
        Q::GgufQ4K => (256, "RLX_METAL_Q4K_FUSED_DISABLE"),
        Q::GgufQ5K => (256, "RLX_METAL_Q5K_FUSED_DISABLE"),
        Q::GgufQ6K => (256, "RLX_METAL_Q6K_FUSED_DISABLE"),
        Q::GgufQ8_0 => (32, "RLX_METAL_Q80_FUSED_DISABLE"),
        Q::GgufIQ4XS => (256, "RLX_METAL_IQ4XS_FUSED_DISABLE"),
        Q::GgufBF16 => (8, "RLX_METAL_BF16_MV_DISABLE"),
        _ => return None,
    })
}

/// Whether a GGUF `DequantMatMul` at `(m, k)` runs the decode GEMV of
/// [`gguf_decode_gemv`] and so needs no dequant scratch. The compile-time
/// scratch size and the run-time dispatch both ask this, so they cannot
/// disagree: before, every one of these GEMVs still reserved the `k · n` f32
/// slab of the dequant path it skips — an LM head's 1.85 GB in each of
/// Inkling-2's executables. BF16 also needs f32 input and output.
/// Output rows (weight rows) per tile of a GGUF dequant→MPS GEMM over a
/// `[n, k]` weight: the f32 tile stays within `RLX_METAL_DEQUANT_TILE_BYTES`
/// (default 64 MiB; 0 = the whole weight). Without it the one shared scratch
/// is sized for the widest weight — an LM head's `k · n` f32 (Qwen3-0.6B's
/// tied head: 622 MB) — for every prefill.
pub(crate) fn gguf_scratch_tile_rows(k: usize, n: usize) -> usize {
    let budget: usize = rlx_ir::env::parse_or("RLX_METAL_DEQUANT_TILE_BYTES", 64 << 20);
    if budget == 0 || k == 0 {
        return n;
    }
    (budget / (k * std::mem::size_of::<f32>())).clamp(1, n.max(1))
}

/// The `m > 1` cap of the fused K-quant / Q8_0 GEMMs: the encoder's
/// `q4k_gemm_max_m` (`RLX_METAL_Q4K_GEMM_MAX_M`, else 96 with the staged
/// kernels, 32 without).
pub(crate) fn gguf_fused_gemm_max_m() -> usize {
    match rlx_ir::env::var("RLX_METAL_Q4K_GEMM_MAX_M").and_then(|v| v.parse().ok()) {
        Some(v) => v,
        None if !rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_XS_DISABLE") => 96,
        None => 32,
    }
}

/// Whether an `m > 1` GGUF matmul runs a fused GEMM that reads the packed
/// weight (`use_fused_q{4k,5k,6k}_mm`, `use_fused_q8_0_mm_xs`, `use_q8_0_mm_sg`
/// in the encoder), so it needs no f32 dequant scratch. Lockstep with those
/// gates: a run of `m ≤` the cap (raised through `RLX_METAL_Q4K_GEMM_MAX_M`)
/// over these schemes no longer reserves the widest weight's f32 slab.
pub(crate) fn gguf_fused_gemm_taken(scheme: rlx_ir::QuantScheme, m: usize, k: usize) -> bool {
    use rlx_ir::QuantScheme as Q;
    if m <= 1 || crate::runtime_config().dequant_gpu_disable {
        return false;
    }
    let capped = m <= gguf_fused_gemm_max_m() && k.is_multiple_of(256);
    let kquant_sg =
        m >= 8 && k.is_multiple_of(256) && !rlx_ir::env::flag("RLX_METAL_KQUANT_SG_DISABLE");
    let kquant_m8 = (2..=16).contains(&m) && k.is_multiple_of(256) && kquant_m8_mma();
    match scheme {
        Q::GgufQ4K => {
            (capped || kquant_sg || kquant_m8) && !rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_DISABLE")
        }
        Q::GgufQ5K => {
            (capped || kquant_sg || kquant_m8) && !rlx_ir::env::flag("RLX_METAL_Q5K_GEMM_DISABLE")
        }
        Q::GgufQ6K => {
            (capped || kquant_sg || kquant_m8) && !rlx_ir::env::flag("RLX_METAL_Q6K_GEMM_DISABLE")
        }
        Q::GgufQ8_0 => {
            let sg_ok = !rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_SG_DISABLE");
            !rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_DISABLE")
                && (capped
                    // The small-M simdgroup GEMM (`use_q8_0_mm_sg_small`) takes
                    // 2..=8 rows at any 32-element multiple, k%256 included.
                    || ((2..=8).contains(&m) && k.is_multiple_of(32) && sg_ok)
                    || (m > 8 && k.is_multiple_of(32) && sg_ok))
        }
        Q::GgufBF16 => k.is_multiple_of(8) && !rlx_ir::env::flag("RLX_METAL_BF16_MV_DISABLE"),
        Q::GgufIQ4XS => k.is_multiple_of(256) && !rlx_ir::env::flag("RLX_METAL_IQ4XS_GEMM_DISABLE"),
        _ => false,
    }
}

pub(crate) fn gguf_decode_gemv_taken(
    scheme: rlx_ir::QuantScheme,
    m: usize,
    k: usize,
    f32_io: bool,
) -> bool {
    m == 1
        && !crate::runtime_config().dequant_gpu_disable
        && (f32_io || scheme != rlx_ir::QuantScheme::GgufBF16)
        && gguf_decode_gemv(scheme)
            .is_some_and(|(qk, off)| k.is_multiple_of(qk) && !rlx_ir::env::flag(off))
}

pub(crate) fn encode_iq1_m_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq1_m_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_dequant_gguf(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    w_q: usize,
    dst: usize,
    scheme: rlx_ir::quant::QuantScheme,
    k_dim: usize,
    n_dim: usize,
) {
    let block_elems = scheme.gguf_block_size() as usize;
    let total = k_dim * n_dim;
    let num_blocks = total / block_elems.max(1);
    let scheme_id = gguf_scheme_id(scheme);
    // 12B Q4 GGUF activations sit at arena offsets > 4 GB. u32 cast on a
    // ~14 GB byte offset silently truncates the high bits and the dequant
    // kernel reads garbage from a wrap-around pointer — producing Q4K output
    // with values up to 1.2e11 and sparse NaN (task #50). Pass offsets as u64.
    let dst_f32 = (dst / 4) as u64;
    let w_u = w_q as u64;
    enc.set_compute_pipeline_state(&k.dequant_gguf);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(1, 8, &w_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &dst_f32 as *const u64 as *const _);
    enc.set_bytes(3, 4, &scheme_id as *const u32 as *const _);
    let nb = num_blocks as u32;
    enc.set_bytes(4, 4, &nb as *const u32 as *const _);
    // buffer(5): IQ grid LUTs (KMASK | KSIGNS | KGRID_IQ2XXS | ... |
    // KGRID_IQ1S). Schemes 0..=11 ignore it. See `crate::kernels::iq_grid_buffer`.
    let lut = k.iq_grid_buffer();
    enc.set_buffer(5, Some(lut), 0);
    enc.set_buffer(6, Some(w_buffer), 0);
    let grid = crate::mtl::MTLSize {
        width: num_blocks as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(num_blocks) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// True when MoE grouped matmul can dispatch per-token fused kernels onto the
/// parent compute encoder (no host sort / pack / unpermute, no private cmd_buf).
pub(crate) fn dequant_grouped_can_encode_per_row(
    scheme: rlx_ir::quant::QuantScheme,
    k_dim: usize,
) -> bool {
    if rlx_ir::env::flag("RLX_METAL_GROUPED_GEMV_DISABLE") {
        return false;
    }
    match scheme {
        rlx_ir::quant::QuantScheme::GgufQ4_0 | rlx_ir::quant::QuantScheme::GgufQ8_0 => {
            k_dim.is_multiple_of(32)
        }
        rlx_ir::quant::QuantScheme::GgufQ4K => {
            k_dim.is_multiple_of(256) && !rlx_ir::env::flag("RLX_METAL_Q4K_FUSED_DISABLE")
        }
        rlx_ir::quant::QuantScheme::GgufQ6K => {
            k_dim.is_multiple_of(256) && !rlx_ir::env::flag("RLX_METAL_Q6K_GEMM_DISABLE")
        }
        // Reads the packed blocks directly instead of dequantizing each
        // routed expert to an f32 slab first. Off: RLX_METAL_NVFP4_MV_DISABLE.
        rlx_ir::quant::QuantScheme::GgufNVFP4 => {
            k_dim.is_multiple_of(64) && !rlx_ir::env::flag("RLX_METAL_NVFP4_MV_DISABLE")
        }
        _ => false,
    }
}

/// Per-token fused MoE GEMV/GEMM on an existing encoder. Writes `dst` in the
/// original token order so callers do not need host unpermute or a mid-pipeline
/// `wait_until_completed`. `expert_idx` must already be resident in `buffer`
/// (host-uploaded or previously synced).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_grouped_matmul_gguf_per_row(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    scheme: rlx_ir::quant::QuantScheme,
) {
    debug_assert!(dequant_grouped_can_encode_per_row(scheme, k_dim));
    bind_gguf_weight(enc, w_buffer);
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab_bytes = (k_dim * n) / block_elems * block_bytes;
    let use_q4k_sg = matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ4K)
        && n.is_multiple_of(8)
        && !rlx_ir::env::flag("RLX_METAL_Q4K_SG_DISABLE");
    let base = buffer.contents() as *const u8;
    let idx_host = unsafe { std::slice::from_raw_parts(base.add(expert_idx) as *const f32, m) };
    for row in 0..m {
        let e = idx_host[row] as usize;
        debug_assert!(e < num_experts, "expert_idx[{row}]={e} >= {num_experts}");
        let x_off = input + row * k_dim * 4;
        let y_off = dst + row * n * 4;
        let w_off = w_q + e * slab_bytes;
        match scheme {
            rlx_ir::quant::QuantScheme::GgufQ8_0 => {
                encode_q8_0_mv_f32_wb(enc, k, buffer, w_buffer, x_off, w_off, y_off, k_dim, n)
            }
            rlx_ir::quant::QuantScheme::GgufNVFP4 => {
                encode_nvfp4_mv_f32_wb(enc, k, buffer, w_buffer, x_off, w_off, y_off, k_dim, n)
            }
            rlx_ir::quant::QuantScheme::GgufQ4_0 => {
                encode_q4_0_mv_f32(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
            }
            rlx_ir::quant::QuantScheme::GgufQ4K if use_q4k_sg => {
                encode_q4k_mv_f32_sg(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
            }
            rlx_ir::quant::QuantScheme::GgufQ4K => {
                encode_q4k_mv_f32(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
            }
            rlx_ir::quant::QuantScheme::GgufQ6K => encode_qk_mm_f32_wb(
                enc,
                &k.q6k_mm_f32,
                buffer,
                w_buffer,
                x_off,
                w_off,
                y_off,
                1,
                k_dim,
                n,
            ),
            _ => unreachable!("per-row grouped scheme guard"),
        }
    }
}

/// Rows the grouped-MoE route buffer sorts (`m = seq · topk` at prefill).
const MOE_ROUTE_ROWS_CAP: usize = 32768;
/// Experts the route buffer's counters cover.
const MOE_ROUTE_E_CAP: usize = 512;
const MOE_ROUTE_TILES32_CAP: usize = MOE_ROUTE_ROWS_CAP.div_ceil(16) + MOE_ROUTE_E_CAP + 2;

pub fn moe_prefill_bm16() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_MOE_PREFILL_BM16", false)
}

/// Choose `BM=16` (`true`) vs `BM=32` (`false`) for grouped MoE Steel kernels.
/// Explicit `RLX_METAL_MOE_PREFILL_BM16` always wins; otherwise `m <= num_experts * 16`
/// (e.g. `m_tok <= 512` at `e=256, topk=8`) halves zero-padded expert-row waste,
/// while larger chunks (`m_tok >= 1024`) stay on `BM=32` `swz64x32`.
pub fn moe_prefill_bm16_for(m: usize, num_experts: usize) -> bool {
    if let Some(v) = rlx_ir::env::var("RLX_METAL_MOE_PREFILL_BM16") {
        return matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES");
    }
    num_experts > 0 && m <= num_experts.saturating_mul(16)
}

pub fn moe_coalesced_bk64() -> bool {
    rlx_ir::env::var("RLX_METAL_MOE_COALESCED_BK64").as_deref() != Some("0")
}

/// Choose `N_tile=32` (`true`) vs `N_tile=64` (`false`) for `BM=16` grouped MoE.
/// Defaults to `false` (`bm16_bk64`), which beats `bm16_bk32` at warm clocks on both
/// M4 Max and M2 Ultra; set `RLX_METAL_MOE_GROUPED_BK32=1` to opt into `N_tile=32`.
pub fn moe_grouped_bk32() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_MOE_GROUPED_BK32", false)
}

pub fn moe_swz64x32() -> bool {
    rlx_ir::env::var("RLX_METAL_MOE_SWZ").as_deref() != Some("0")
}

/// Word offsets into the persistent route buffer, and its total length:
/// `counts[E+1] ‖ offsets[E+2] ‖ cursors[E+1] ‖ sorted_rows[ROWS] ‖ tile32_map`.
pub(crate) fn moe_route_layout() -> ([u32; 4], usize) {
    let counts_at = 0usize;
    let offsets_at = counts_at + MOE_ROUTE_E_CAP + 1;
    let cursors_at = offsets_at + MOE_ROUTE_E_CAP + 2;
    let sorted_at = cursors_at + MOE_ROUTE_E_CAP + 1;
    let tile32_at = sorted_at + MOE_ROUTE_ROWS_CAP;
    (
        [
            counts_at as u32,
            offsets_at as u32,
            cursors_at as u32,
            sorted_at as u32,
        ],
        tile32_at + 1 + MOE_ROUTE_TILES32_CAP,
    )
}

#[inline]
pub(crate) fn moe_route_tile32_at() -> u32 {
    let (_, words) = moe_route_layout();
    (words - (1 + MOE_ROUTE_TILES32_CAP)) as u32
}

/// The one route buffer every grouped-GEMM dispatch shares. `StorageModePrivate`:
/// the host never reads it, and the three passes are ordered by encoder
/// barriers. Allocated once — a per-dispatch allocation would be a host call
/// inside the encode path.
pub(crate) fn moe_route_buffer() -> Result<&'static crate::mtl::Buffer, String> {
    static BUF: std::sync::LazyLock<Option<crate::mtl::Buffer>> = std::sync::LazyLock::new(|| {
        let dev = crate::device::metal_device()?;
        let (_, words) = moe_route_layout();
        Some(dev.device.new_buffer(
            (words * 4) as u64,
            crate::mtl::MTLResourceOptions::StorageModePrivate,
        ))
    });
    match &*BUF {
        Some(b) => Ok(b),
        None => Err("rlx-metal: grouped MoE GEMM has no metal device".to_string()),
    }
}

/// Coalesced superblock-per-simdgroup grouped MoE kernel (`m <= 64`, `IQ4_XS` / `Q4_K`),
/// default ON (opt-out `RLX_METAL_MOE_SMALL_COALESCED=0`).
pub fn moe_small_grouped_coalesced() -> bool {
    rlx_ir::env::flag_or("RLX_METAL_MOE_SMALL_COALESCED", true)
}

/// Maximum `m` rows (seq * topk) handled by the `moe_small_grouped_ok` path.
pub fn moe_small_max_m(scheme: rlx_ir::quant::QuantScheme) -> usize {
    if let Some(v) = rlx_ir::env::var("RLX_METAL_MOE_SMALL_MAX_M").and_then(|s| s.parse().ok()) {
        return v;
    }
    match scheme {
        rlx_ir::quant::QuantScheme::GgufIQ4XS | rlx_ir::quant::QuantScheme::GgufQ4K => 512,
        _ => 64,
    }
}

/// Whether the token-grouped MoE GEMM takes this shape (`RLX_METAL_MOE_GEMM`,
/// OFF by default: `=1` opts in).
///
/// It replaces the routed GEMV above 64 rows — where the GEMV re-reads every
/// expert's slab once per 8-row band — with three GPU passes over one route
/// buffer and no host read of the routing. Its k-dot association is 32-wide
/// MMA tiles rather than the GEMV's lane walk, so a token digest can move; the
/// exact-hash gates (`ALLOW_INEXACT=0`) enable it only after Gate 2 confirms
/// `cc63b1aa3d3c` / `568ae7776278`.
pub fn moe_small_grouped_ok(
    scheme: rlx_ir::quant::QuantScheme,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
) -> bool {
    if !rlx_ir::env::flag_or("RLX_METAL_MOE_SMALL_M8", true)
        || rlx_ir::env::flag("RLX_METAL_GROUPED_GEMV_DISABLE")
        || crate::runtime_config().dequant_gpu_disable
    {
        return false;
    }
    let min_m = rlx_ir::env::var("RLX_METAL_MOE_SMALL_MIN_M")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8);
    if m < min_m || m > moe_small_max_m(scheme) || n == 0 || num_experts == 0 || num_experts > 256 {
        return false;
    }
    match scheme {
        rlx_ir::quant::QuantScheme::GgufNVFP4 => {
            k_dim.is_multiple_of(64)
                && n >= 32
                && !nvfp4_routed_binned(m, num_experts)
                && !nvfp4_routed_worklist(m)
                && !nvfp4_routed_coalesced(m)
        }
        rlx_ir::quant::QuantScheme::GgufIQ4XS | rlx_ir::quant::QuantScheme::GgufQ4K => {
            (moe_steel() || f16_mma() || moe_small_grouped_coalesced()) && k_dim.is_multiple_of(256)
        }
        _ => false,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Iq4XsGateUpArgs {
    pub x_off: u64,
    pub w_gate_off: u64,
    pub w_up_off: u64,
    pub dst_off: u64,
    pub slab_bytes: u64,
    pub scale_g_off: u64,
    pub scale_u_off: u64,
    pub m_dim: u32,
    pub k_dim: u32,
    pub n_dim: u32,
    pub num_experts: u32,
    pub has_scale_g: u32,
    pub has_scale_u: u32,
    pub sorted_at: u32,
    pub tile_at: u32,
}

#[inline]
pub(crate) fn moe_small_max_tiles(m: usize, num_experts: usize) -> u64 {
    let m_u = m as u64;
    let nb = num_experts as u64 + 1;
    m_u.min((m_u + 7 * nb) / 8).max(1)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_iq4xs_gate_up_swiglu(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_gate: usize,
    w_up: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    scheme: rlx_ir::quant::QuantScheme,
    scale_gate: Option<(&crate::mtl::Buffer, usize)>,
    scale_up: Option<(&crate::mtl::Buffer, usize)>,
) {
    let route = moe_route_buffer().expect("MoE gate+up SwiGLU: route buffer");
    let ([_, _, _, sorted_at], _) = moe_route_layout();
    let tile_at = moe_route_tile32_at();
    let set32 = |i: u64, v: usize| {
        enc.set_bytes(i, 4, &(v as u32) as *const u32 as *const std::ffi::c_void)
    };
    let set64 = |i: u64, v: u64| enc.set_bytes(i, 8, &v as *const u64 as *const std::ffi::c_void);
    enc.set_compute_pipeline_state(&k.moe_small_route_u32);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(1, Some(route), 0);
    set64(2, expert_idx as u64);
    set32(3, m);
    set32(4, num_experts);
    set32(5, sorted_at as usize);
    set32(6, tile_at as usize);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.memory_barrier_buffers();

    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab_bytes = ((k_dim * n) / block_elems * block_bytes) as u64;
    let (sg_buf, sg_off) = scale_gate.unwrap_or((buffer, 0));
    let (su_buf, su_off) = scale_up.unwrap_or((buffer, 0));
    let args = Iq4XsGateUpArgs {
        x_off: input as u64,
        w_gate_off: w_gate as u64,
        w_up_off: w_up as u64,
        dst_off: dst as u64,
        slab_bytes,
        scale_g_off: sg_off as u64,
        scale_u_off: su_off as u64,
        m_dim: m as u32,
        k_dim: k_dim as u32,
        n_dim: n as u32,
        num_experts: num_experts as u32,
        has_scale_g: u32::from(scale_gate.is_some()),
        has_scale_u: u32::from(scale_up.is_some()),
        sorted_at,
        tile_at,
    };
    let use_2col = m > 128;
    let (pipe, cols_per_tg) = if use_2col {
        (&k.iq4_xs_mm_grouped_gate_up_swiglu_m8_sg_2col, 8u64)
    } else {
        (&k.iq4_xs_mm_grouped_gate_up_swiglu_m8_sg, 4u64)
    };
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<Iq4XsGateUpArgs>() as u64,
        &args as *const _ as *const std::ffi::c_void,
    );
    enc.set_buffer(2, Some(w_buffer), 0);
    enc.set_buffer(3, Some(route), 0);
    enc.set_buffer(4, Some(sg_buf), 0);
    enc.set_buffer(5, Some(su_buf), 0);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n as u64).div_ceil(cols_per_tg),
            height: moe_small_max_tiles(m, num_experts),
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_small_grouped_mm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    scheme: rlx_ir::quant::QuantScheme,
    scale: Option<(&crate::mtl::Buffer, usize)>,
) {
    let route = moe_route_buffer().expect("small grouped MoE GEMM: route buffer");
    let ([_, _, _, sorted_at], _) = moe_route_layout();
    let tile_at = moe_route_tile32_at();
    let set32 = |i: u64, v: usize| {
        enc.set_bytes(i, 4, &(v as u32) as *const u32 as *const std::ffi::c_void)
    };
    let set64 = |i: u64, v: u64| enc.set_bytes(i, 8, &v as *const u64 as *const std::ffi::c_void);
    enc.set_compute_pipeline_state(&k.moe_small_route_u32);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(1, Some(route), 0);
    set64(2, expert_idx as u64);
    set32(3, m);
    set32(4, num_experts);
    set32(5, sorted_at as usize);
    set32(6, tile_at as usize);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.memory_barrier_buffers();

    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab = ((k_dim * n) / block_elems * block_bytes) as u64;
    let (s_buf, s_off) = scale.unwrap_or((buffer, 0));
    let coalesced = moe_small_grouped_coalesced();
    let (pipe, cols_per_tg) = match scheme {
        rlx_ir::quant::QuantScheme::GgufNVFP4 => (&k.nvfp4_mm_grouped_m8_f16, 32u64),
        rlx_ir::quant::QuantScheme::GgufIQ4XS => {
            if coalesced {
                (&k.iq4_xs_mm_grouped_m8_sg, 16u64)
            } else {
                (&k.iq4_xs_mm_grouped_m8_f16, 32u64)
            }
        }
        rlx_ir::quant::QuantScheme::GgufQ4K => {
            if coalesced {
                let cols_per_tg = if k_dim <= 512 { 32u64 } else { 16u64 };
                (&k.q4k_mm_grouped_m8_sg, cols_per_tg)
            } else {
                (&k.q4k_mm_grouped_m8_f16, 32u64)
            }
        }
        _ => unreachable!("small grouped MoE GEMM scheme guard"),
    };
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), 0);
    set64(1, input as u64);
    set64(2, w_q as u64);
    set64(3, dst as u64);
    set32(4, m);
    set32(5, k_dim);
    set32(6, n);
    set64(7, slab);
    set32(8, usize::from(scale.is_some()));
    set32(9, num_experts);
    enc.set_buffer(10, Some(w_buffer), 0);
    enc.set_buffer(11, Some(route), 0);
    enc.set_buffer(12, Some(s_buf), 0);
    set64(13, s_off as u64);
    set32(14, sorted_at as usize);
    set32(15, tile_at as usize);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n as u64).div_ceil(cols_per_tg),
            height: moe_small_max_tiles(m, num_experts),
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

pub fn moe_grouped_gemm_ok(
    scheme: rlx_ir::quant::QuantScheme,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
) -> bool {
    use rlx_ir::quant::QuantScheme as Q;
    if !rlx_ir::env::flag_or("RLX_METAL_MOE_GEMM", true)
        || rlx_ir::env::flag("RLX_METAL_GROUPED_GEMV_DISABLE")
        || crate::runtime_config().dequant_gpu_disable
    {
        return false;
    }
    let min_m = if rlx_ir::env::flag("RLX_METAL_MOE_GEMM_64") {
        64
    } else {
        16
    };
    if m < min_m
        || m > MOE_ROUTE_ROWS_CAP
        || n == 0
        || num_experts == 0
        || num_experts > MOE_ROUTE_E_CAP
    {
        return false;
    }
    match scheme {
        Q::GgufQ8_0 => k_dim.is_multiple_of(32),
        Q::GgufNVFP4 => k_dim.is_multiple_of(64),
        Q::GgufIQ4XS => k_dim.is_multiple_of(256),
        Q::GgufQ4K => k_dim.is_multiple_of(256),
        _ => false,
    }
}

/// The token-grouped MoE GEMM: route count → route scatter → one 64×64 tile per
/// (expert group, column band). Writes `dst` in original token order with the
/// per-expert scale folded into the store, so no unpermute and no row-scale
/// pass follows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_grouped_mm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    scheme: rlx_ir::quant::QuantScheme,
    scale: Option<(&crate::mtl::Buffer, usize)>,
) {
    use rlx_ir::quant::QuantScheme as Q;
    let route = moe_route_buffer().expect("grouped MoE GEMM: route buffer");
    let ([counts_at, offsets_at, cursors_at, sorted_at], _) = moe_route_layout();
    let tile32_at = moe_route_tile32_at();
    let set32 = |i: u64, v: usize| {
        enc.set_bytes(i, 4, &(v as u32) as *const u32 as *const std::ffi::c_void)
    };
    let set64 = |i: u64, v: u64| enc.set_bytes(i, 8, &v as *const u64 as *const std::ffi::c_void);
    // 1. count + prefix sums (one threadgroup).
    enc.set_compute_pipeline_state(&k.moe_route_count_u32);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(1, Some(route), 0);
    set64(2, expert_idx as u64);
    set32(3, m);
    set32(4, num_experts);
    set32(5, counts_at as usize);
    set32(6, offsets_at as usize);
    set32(7, cursors_at as usize);
    set32(8, tile32_at as usize);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.memory_barrier_buffers();
    // 2. scatter each row's index into its expert's sorted band.
    enc.set_compute_pipeline_state(&k.moe_route_scatter_u32);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(1, Some(route), 0);
    set64(2, expert_idx as u64);
    set32(3, m);
    set32(4, num_experts);
    set32(5, offsets_at as usize);
    set32(6, cursors_at as usize);
    set32(7, sorted_at as usize);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (m as u64).div_ceil(256),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.memory_barrier_buffers();
    // 3. the GEMM itself.
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab = ((k_dim * n) / block_elems * block_bytes) as u64;
    let (s_buf, s_off) = scale.unwrap_or((buffer, 0));
    if matches!(scheme, Q::GgufIQ4XS | Q::GgufQ4K) {
        assert!(
            scale.is_none(),
            "{scheme:?} grouped MoE GEMM does not support outer scale"
        );
        if moe_steel() {
            let pipe = match scheme {
                Q::GgufIQ4XS => &k.iq4_xs_mm_grouped_steel_f16,
                Q::GgufQ4K => &k.q4k_mm_grouped_steel_f16,
                _ => unreachable!(),
            };
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(buffer), 0);
            set64(1, input as u64);
            set64(2, w_q as u64);
            set64(3, dst as u64);
            set32(4, m);
            set32(5, k_dim);
            set32(6, n);
            set64(7, slab);
            set32(8, 0);
            set32(9, num_experts);
            enc.set_buffer(10, Some(w_buffer), 0);
            enc.set_buffer(11, Some(route), 0);
            enc.set_buffer(12, Some(s_buf), 0);
            set64(13, s_off as u64);
            set32(14, tile32_at as usize);
            set32(15, offsets_at as usize);
            set32(16, cursors_at as usize);
            set32(17, sorted_at as usize);
            set32(18, 1);
            set32(19, 0);
            let max_tiles = (m as u64).div_ceil(32) + num_experts as u64 + 1;
            enc.dispatch_thread_groups(
                crate::mtl::MTLSize {
                    width: (n as u64).div_ceil(64),
                    height: max_tiles,
                    depth: 1,
                },
                crate::mtl::MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        let pipe = match scheme {
            Q::GgufIQ4XS => &k.iq4_xs_mm_grouped_f32_sg,
            Q::GgufQ4K => &k.q4k_mm_grouped_f32_sg,
            _ => unreachable!(),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(buffer), 0);
        set64(1, input as u64);
        set64(2, w_q as u64);
        set64(3, dst as u64);
        set32(4, m);
        set32(5, k_dim);
        set32(6, n);
        set64(7, slab);
        set32(8, num_experts);
        enc.set_buffer(9, Some(w_buffer), 0);
        enc.set_buffer(10, Some(route), 0);
        set32(11, counts_at as usize);
        set32(12, offsets_at as usize);
        set32(13, cursors_at as usize);
        set32(14, sorted_at as usize);
        let max_tiles = (m as u64).div_ceil(64) + num_experts as u64 + 1;
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (n as u64).div_ceil(64),
                height: max_tiles,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if moe_steel() {
        let pipe = match scheme {
            Q::GgufQ8_0 => &k.q8_0_mm_grouped_steel_f16,
            Q::GgufNVFP4 => &k.nvfp4_mm_grouped_steel_f16,
            _ => unreachable!("grouped MoE GEMM scheme guard"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(buffer), 0);
        set64(1, input as u64);
        set64(2, w_q as u64);
        set64(3, dst as u64);
        set32(4, m);
        set32(5, k_dim);
        set32(6, n);
        set64(7, slab);
        set32(8, usize::from(scale.is_some()));
        set32(9, num_experts);
        enc.set_buffer(10, Some(w_buffer), 0);
        enc.set_buffer(11, Some(route), 0);
        enc.set_buffer(12, Some(s_buf), 0);
        set64(13, s_off as u64);
        set32(14, tile32_at as usize);
        set32(15, offsets_at as usize);
        set32(16, cursors_at as usize);
        set32(17, sorted_at as usize);
        set32(18, 1);
        set32(19, 0);
        let max_tiles = (m as u64).div_ceil(32) + num_experts as u64 + 1;
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (n as u64).div_ceil(64),
                height: max_tiles,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    let pipe = match scheme {
        Q::GgufQ8_0 => {
            if f16_mma() {
                &k.q8_0_mm_grouped_f16_sg
            } else {
                &k.q8_0_mm_grouped_f32_sg
            }
        }
        Q::GgufNVFP4 => {
            if f16_mma() {
                &k.nvfp4_mm_grouped_f16_sg
            } else {
                &k.nvfp4_mm_grouped_f32_sg
            }
        }
        _ => unreachable!("grouped MoE GEMM scheme guard"),
    };
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), 0);
    set64(1, input as u64);
    set64(2, w_q as u64);
    set64(3, dst as u64);
    set32(4, m);
    set32(5, k_dim);
    set32(6, n);
    set64(7, slab);
    set32(8, usize::from(scale.is_some()));
    set32(9, num_experts);
    enc.set_buffer(10, Some(w_buffer), 0);
    enc.set_buffer(11, Some(route), 0);
    enc.set_buffer(12, Some(s_buf), 0);
    set64(13, s_off as u64);
    set32(14, tile32_at as usize);
    set32(15, offsets_at as usize);
    set32(16, cursors_at as usize);
    set32(17, sorted_at as usize);
    let max_tiles = (m as u64).div_ceil(32) + num_experts as u64 + 1;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n as u64).div_ceil(64),
            height: max_tiles,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

fn encode_moe_route_plan_tiles(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    route: &crate::mtl::Buffer,
    expert_idx: usize,
    m: usize,
    num_experts: usize,
    bm16: bool,
) {
    let ([counts_at, offsets_at, cursors_at, sorted_at], _) = moe_route_layout();
    let tile32_at = moe_route_tile32_at();
    let set32 = |i: u64, v: usize| {
        enc.set_bytes(i, 4, &(v as u32) as *const u32 as *const std::ffi::c_void)
    };
    let set64 = |i: u64, v: u64| enc.set_bytes(i, 8, &v as *const u64 as *const std::ffi::c_void);
    let count_pipe = if bm16 {
        &k.moe_route_count_bm16_u32
    } else {
        &k.moe_route_count_u32
    };
    enc.set_compute_pipeline_state(count_pipe);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(1, Some(route), 0);
    set64(2, expert_idx as u64);
    set32(3, m);
    set32(4, num_experts);
    set32(5, counts_at as usize);
    set32(6, offsets_at as usize);
    set32(7, cursors_at as usize);
    set32(8, tile32_at as usize);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.memory_barrier_buffers();
    enc.set_compute_pipeline_state(&k.moe_route_scatter_u32);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(1, Some(route), 0);
    set64(2, expert_idx as u64);
    set32(3, m);
    set32(4, num_experts);
    set32(5, offsets_at as usize);
    set32(6, cursors_at as usize);
    set32(7, sorted_at as usize);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (m as u64).div_ceil(256),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.memory_barrier_buffers();
}

fn encode_moe_route_plan(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    route: &crate::mtl::Buffer,
    expert_idx: usize,
    m: usize,
    num_experts: usize,
) {
    encode_moe_route_plan_tiles(enc, k, buffer, route, expert_idx, m, num_experts, false);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_w13_swiglu_steel(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    gc: usize,
    uc: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    inter: usize,
    num_experts: usize,
    direct_topk: usize,
    scheme: rlx_ir::quant::QuantScheme,
    scale: Option<(&crate::mtl::Buffer, usize)>,
) {
    use rlx_ir::quant::QuantScheme as Q;
    let route = moe_route_buffer().expect("grouped MoE w13+SwiGLU: route buffer");
    let ([_, offsets_at, _, sorted_at], _) = moe_route_layout();
    let tile32_at = moe_route_tile32_at();
    encode_moe_route_plan(enc, k, buffer, route, expert_idx, m, num_experts);
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab = ((k_dim * (2 * inter)) / block_elems * block_bytes) as u64;
    let (s_buf, s_off) = scale.unwrap_or((buffer, 0));
    let pipe = match scheme {
        Q::GgufQ8_0 => &k.q8_0_w13_swiglu_grouped_steel_f16,
        Q::GgufNVFP4 => &k.nvfp4_w13_swiglu_grouped_steel_f16,
        _ => unreachable!("grouped MoE w13+SwiGLU scheme guard"),
    };
    let set32 = |i: u64, v: usize| {
        enc.set_bytes(i, 4, &(v as u32) as *const u32 as *const std::ffi::c_void)
    };
    let set64 = |i: u64, v: u64| enc.set_bytes(i, 8, &v as *const u64 as *const std::ffi::c_void);
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), 0);
    set64(1, input as u64);
    set64(2, w_q as u64);
    set64(3, dst as u64);
    set32(4, m);
    set32(5, k_dim);
    set32(6, inter);
    set64(7, slab);
    set32(8, usize::from(scale.is_some()));
    set32(9, num_experts);
    enc.set_buffer(10, Some(w_buffer), 0);
    enc.set_buffer(11, Some(route), 0);
    enc.set_buffer(12, Some(s_buf), 0);
    set64(13, s_off as u64);
    set32(14, offsets_at as usize);
    set32(15, sorted_at as usize);
    set32(16, direct_topk);
    set64(17, gc as u64);
    set64(18, uc as u64);
    set32(19, tile32_at as usize);
    let max_tiles = (m as u64).div_ceil(32) + num_experts as u64 + 1;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (inter as u64).div_ceil(32),
            height: max_tiles,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn moe_gate_up_swiglu_steel_pipe(
    k: &crate::kernels::Kernels,
    m: usize,
    num_experts: usize,
) -> (&crate::kernels::LazyPipeline, bool, u64) {
    let use_bm16 = moe_prefill_bm16_for(m, num_experts);
    let use_swz = !use_bm16 && moe_swz64x32();
    let pipe = if use_bm16 && moe_grouped_bk32() {
        &k.iq4_xs_gate_up_swiglu_grouped_steel_bm16_bk32_f16
    } else if use_bm16 {
        &k.iq4_xs_gate_up_swiglu_grouped_steel_bm16_f16
    } else if use_swz {
        &k.iq4_xs_gate_up_swiglu_grouped_swz64x32_f16
    } else {
        &k.iq4_xs_gate_up_swiglu_grouped_steel_bm32_f16
    };
    let tile_m = if use_bm16 { 16u64 } else { 32u64 };
    (pipe, use_bm16, tile_m)
}

pub(crate) fn moe_steel_grouped_pipe(
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::quant::QuantScheme,
    bm16: bool,
    m: usize,
    num_experts: usize,
) -> (&crate::kernels::LazyPipeline, bool, u64, u64) {
    use rlx_ir::quant::QuantScheme as Q;
    let use_bm16 =
        bm16 && matches!(scheme, Q::GgufIQ4XS | Q::GgufQ4K) && moe_prefill_bm16_for(m, num_experts);
    let use_bm16_bk32 = use_bm16 && moe_grouped_bk32();
    let use_swz = !use_bm16 && matches!(scheme, Q::GgufIQ4XS | Q::GgufQ4K) && moe_swz64x32();
    let use_bm32_bk64 = !use_bm16
        && !use_swz
        && matches!(scheme, Q::GgufIQ4XS | Q::GgufQ4K)
        && moe_coalesced_bk64();
    let pipe = match (scheme, use_bm16, use_bm16_bk32, use_swz, use_bm32_bk64) {
        (Q::GgufQ8_0, _, _, _, _) => &k.q8_0_mm_grouped_steel_f16,
        (Q::GgufNVFP4, _, _, _, _) => &k.nvfp4_mm_grouped_steel_f16,
        (Q::GgufIQ4XS, true, true, _, _) => &k.iq4_xs_mm_grouped_steel_bm16_bk32_f16,
        (Q::GgufIQ4XS, true, false, _, _) => &k.iq4_xs_mm_grouped_steel_bm16_f16,
        (Q::GgufIQ4XS, false, _, true, _) => &k.iq4_xs_mm_grouped_swz64x32_f16,
        (Q::GgufIQ4XS, false, _, false, true) => &k.iq4_xs_mm_grouped_steel_bm32_bk64_f16,
        (Q::GgufIQ4XS, false, _, false, false) => &k.iq4_xs_mm_grouped_steel_f16,
        (Q::GgufQ4K, true, true, _, _) => &k.q4k_mm_grouped_steel_bm16_bk32_f16,
        (Q::GgufQ4K, true, false, _, _) => &k.q4k_mm_grouped_steel_bm16_f16,
        (Q::GgufQ4K, false, _, true, _) => &k.q4k_mm_grouped_swz64x32_f16,
        (Q::GgufQ4K, false, _, false, true) => &k.q4k_mm_grouped_steel_bm32_bk64_f16,
        (Q::GgufQ4K, false, _, false, false) => &k.q4k_mm_grouped_steel_f16,
        _ => unreachable!("grouped MoE steel scheme guard"),
    };
    let tile_m = if use_bm16 { 16u64 } else { 32u64 };
    let tile_n = if use_bm16_bk32 { 32u64 } else { 64u64 };
    (pipe, use_bm16, tile_m, tile_n)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_gate_up_swiglu_steel(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_gate: usize,
    w_up: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    direct_topk: usize,
    dst_is_f16: bool,
    scheme: rlx_ir::quant::QuantScheme,
) {
    assert!(
        matches!(scheme, rlx_ir::quant::QuantScheme::GgufIQ4XS),
        "encode_moe_gate_up_swiglu_steel supports IQ4_XS only"
    );
    let (pipe, use_bm16, tile_m) = moe_gate_up_swiglu_steel_pipe(k, m, num_experts);
    let route = moe_route_buffer().expect("grouped MoE gate+up steel: route buffer");
    let ([_, offsets_at, _, sorted_at], _) = moe_route_layout();
    let tile_at = moe_route_tile32_at();
    encode_moe_route_plan_tiles(enc, k, buffer, route, expert_idx, m, num_experts, use_bm16);
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab = ((k_dim * n) / block_elems * block_bytes) as u64;
    let set32 = |i: u64, v: usize| {
        enc.set_bytes(i, 4, &(v as u32) as *const u32 as *const std::ffi::c_void)
    };
    let set64 = |i: u64, v: u64| enc.set_bytes(i, 8, &v as *const u64 as *const std::ffi::c_void);
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), 0);
    set64(1, input as u64);
    set64(2, w_gate as u64);
    set64(3, w_up as u64);
    set64(4, dst as u64);
    set32(5, m);
    set32(6, k_dim);
    set32(7, n);
    set64(8, slab);
    set32(9, num_experts);
    enc.set_buffer(10, Some(w_buffer), 0);
    enc.set_buffer(11, Some(route), 0);
    set32(12, tile_at as usize);
    set32(13, offsets_at as usize);
    set32(14, sorted_at as usize);
    set32(15, direct_topk);
    set32(16, usize::from(dst_is_f16));
    let max_tiles = (m as u64).div_ceil(tile_m) + num_experts as u64 + 1;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n as u64).div_ceil(32),
            height: max_tiles,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_grouped_steel(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    direct_topk: usize,
    x_is_f16: bool,
    skip_plan: bool,
    bm16: bool,
    scheme: rlx_ir::quant::QuantScheme,
    scale: Option<(&crate::mtl::Buffer, usize)>,
) {
    let (pipe, use_bm16, tile_m, tile_n) = moe_steel_grouped_pipe(k, scheme, bm16, m, num_experts);
    let route = moe_route_buffer().expect("grouped MoE steel: route buffer");
    let ([_, offsets_at, cursors_at, sorted_at], _) = moe_route_layout();
    let tile32_at = moe_route_tile32_at();
    if !skip_plan {
        encode_moe_route_plan_tiles(enc, k, buffer, route, expert_idx, m, num_experts, use_bm16);
    }
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab = ((k_dim * n) / block_elems * block_bytes) as u64;
    let (s_buf, s_off) = scale.unwrap_or((buffer, 0));
    let set32 = |i: u64, v: usize| {
        enc.set_bytes(i, 4, &(v as u32) as *const u32 as *const std::ffi::c_void)
    };
    let set64 = |i: u64, v: u64| enc.set_bytes(i, 8, &v as *const u64 as *const std::ffi::c_void);
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), 0);
    set64(1, input as u64);
    set64(2, w_q as u64);
    set64(3, dst as u64);
    set32(4, m);
    set32(5, k_dim);
    set32(6, n);
    set64(7, slab);
    set32(8, usize::from(scale.is_some()));
    set32(9, num_experts);
    enc.set_buffer(10, Some(w_buffer), 0);
    enc.set_buffer(11, Some(route), 0);
    enc.set_buffer(12, Some(s_buf), 0);
    set64(13, s_off as u64);
    set32(14, tile32_at as usize);
    set32(15, offsets_at as usize);
    set32(16, cursors_at as usize);
    set32(17, sorted_at as usize);
    set32(18, direct_topk);
    set32(19, usize::from(x_is_f16));
    let max_tiles = (m as u64).div_ceil(tile_m) + num_experts as u64 + 1;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n as u64).div_ceil(tile_n),
            height: max_tiles,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_dequant_grouped_matmul_gguf(
    queue: &crate::mtl::CommandQueueRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    scratch_off: usize,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    scheme: rlx_ir::quant::QuantScheme,
) {
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab_bytes = (k_dim * n) / block_elems * block_bytes;

    let base = buffer.contents() as *const u8;
    unsafe {
        let x_host = std::slice::from_raw_parts(base.add(input) as *const f32, m * k_dim);
        let idx_host = std::slice::from_raw_parts(base.add(expert_idx) as *const f32, m);
        let (packed_in, original_pos, offsets) =
            rlx_cpu::gguf_matmul::grouped_moe_sort_plan(x_host, idx_host, m, k_dim, num_experts);

        let dequant_off = scratch_off;
        let pack_in_off = scratch_off + k_dim * n * 4;
        let pack_out_off = scratch_off + (k_dim * n + m * k_dim) * 4;

        std::ptr::copy_nonoverlapping(
            packed_in.as_ptr(),
            base.add(pack_in_off) as *mut f32,
            packed_in.len(),
        );

        // Fast paths that skip full-slab f32 dequant + MPS sgemm:
        // - Singleton experts (typical MoE decode, m=top_k): fused GEMV for
        //   Q4_0 / Q8_0 / Q4_K, or Q6_K via the fused mm kernel at m=1.
        // - Multi-token expert groups (Q4_K / Q6_K): fused GEMM per expert.
        // Off-switch: RLX_METAL_GROUPED_GEMV_DISABLE=1 (falls back to MPS).
        let all_singleton = (0..num_experts).all(|e| {
            let c = offsets[e + 1] - offsets[e];
            c == 0 || c == 1
        });
        let fused_off = rlx_ir::env::flag("RLX_METAL_GROUPED_GEMV_DISABLE");
        let use_fused_q40_gemv = !fused_off
            && all_singleton
            && k_dim.is_multiple_of(32)
            && matches!(
                scheme,
                rlx_ir::quant::QuantScheme::GgufQ4_0 | rlx_ir::quant::QuantScheme::GgufQ8_0
            );
        let use_fused_q4k_gemv = !fused_off
            && all_singleton
            && k_dim.is_multiple_of(256)
            && matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ4K)
            && !rlx_ir::env::flag("RLX_METAL_Q4K_FUSED_DISABLE");
        let use_fused_qk_mm = !fused_off
            && k_dim.is_multiple_of(256)
            && match scheme {
                rlx_ir::quant::QuantScheme::GgufQ4K => {
                    !rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_DISABLE")
                }
                rlx_ir::quant::QuantScheme::GgufQ6K => {
                    !rlx_ir::env::flag("RLX_METAL_Q6K_GEMM_DISABLE")
                }
                _ => false,
            };
        // Prefer Q4_K GEMV when every expert is a singleton; otherwise GEMM
        // (also covers Q6_K singletons — there is no dedicated q6k_mv).
        let use_fused_gemv = use_fused_q40_gemv || use_fused_q4k_gemv;
        let use_fused_mm = !use_fused_gemv && use_fused_qk_mm;

        let cmd_buf = queue.new_command_buffer();
        if use_fused_gemv {
            // Independent per-expert writes — one Concurrent encoder is enough.
            let enc = cmd_buf.compute_command_encoder_with_dispatch_type(
                crate::mtl::MTLDispatchType::Concurrent,
            );
            bind_gguf_weight(enc, w_buffer);
            let use_q4k_sg = use_fused_q4k_gemv
                && n.is_multiple_of(8)
                && !rlx_ir::env::flag("RLX_METAL_Q4K_SG_DISABLE");
            for e in 0..num_experts {
                let count = offsets[e + 1] - offsets[e];
                if count == 0 {
                    continue;
                }
                let x_off = pack_in_off + offsets[e] * k_dim * 4;
                let y_off = pack_out_off + offsets[e] * n * 4;
                let w_off = w_q + e * slab_bytes;
                match scheme {
                    rlx_ir::quant::QuantScheme::GgufQ8_0 => encode_q8_0_mv_f32_wb(
                        enc, k, buffer, w_buffer, x_off, w_off, y_off, k_dim, n,
                    ),
                    rlx_ir::quant::QuantScheme::GgufQ4_0 => {
                        encode_q4_0_mv_f32(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
                    }
                    rlx_ir::quant::QuantScheme::GgufQ4K if use_q4k_sg => {
                        encode_q4k_mv_f32_sg(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
                    }
                    rlx_ir::quant::QuantScheme::GgufQ4K => {
                        encode_q4k_mv_f32(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
                    }
                    _ => unreachable!("fused grouped GEMV scheme guard"),
                }
            }
            enc.end_encoding();
        } else if use_fused_mm {
            let pipeline = match scheme {
                rlx_ir::quant::QuantScheme::GgufQ4K => &k.q4k_mm_f32,
                rlx_ir::quant::QuantScheme::GgufQ6K => &k.q6k_mm_f32,
                _ => unreachable!("fused grouped GEMM scheme guard"),
            };
            let enc = cmd_buf.compute_command_encoder_with_dispatch_type(
                crate::mtl::MTLDispatchType::Concurrent,
            );
            bind_gguf_weight(enc, w_buffer);
            for e in 0..num_experts {
                let count = offsets[e + 1] - offsets[e];
                if count == 0 {
                    continue;
                }
                let x_off = pack_in_off + offsets[e] * k_dim * 4;
                let y_off = pack_out_off + offsets[e] * n * 4;
                let w_off = w_q + e * slab_bytes;
                encode_qk_mm_f32_wb(
                    enc, pipeline, buffer, w_buffer, x_off, w_off, y_off, count, k_dim, n,
                );
            }
            enc.end_encoding();
        } else {
            // Per expert: dequant the slab into `dequant_off` on a dedicated MSL
            // compute encoder, END that encoder, then MPS sgemm. The compute
            // encoder MUST be ended before the MPS call — MPS opens its own
            // encoder internally, and two live encoders on one command buffer is a
            // hard Metal abort (`A command encoder is already encoding...`).
            // Encoders execute serially in submission order, so expert e's sgemm
            // reads `dequant_off` before expert e+1's dequant overwrites it.
            for e in 0..num_experts {
                let count = offsets[e + 1] - offsets[e];
                if count == 0 {
                    continue;
                }
                let enc = cmd_buf.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_dequant_gguf(
                    enc,
                    k,
                    buffer,
                    w_buffer,
                    w_q + e * slab_bytes,
                    dequant_off,
                    scheme,
                    k_dim,
                    n,
                );
                enc.end_encoding();
                let in_start = offsets[e];
                crate::mps_blas::encode_mps_sgemm_bt(
                    cmd_buf,
                    buffer,
                    pack_in_off + in_start * k_dim * 4,
                    dequant_off,
                    pack_out_off + in_start * n * 4,
                    count,
                    k_dim,
                    n,
                );
            }
        }
        // Sgemm/GEMV results must land before the host-side unpermute reads them.
        cmd_buf.commit();
        cmd_buf.wait_until_completed();

        let pack_out_host = std::slice::from_raw_parts(base.add(pack_out_off) as *const f32, m * n);
        let mut out_host = vec![0f32; m * n];
        rlx_cpu::gguf_matmul::grouped_moe_unpermute_out(
            pack_out_host,
            &original_pos,
            &mut out_host,
            m,
            n,
        );
        std::ptr::copy_nonoverlapping(out_host.as_ptr(), base.add(dst) as *mut f32, out_host.len());
    }
}

pub(crate) fn gdn_ephemeral_state_bytes(graph: &Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        match &node.op {
            Op::GatedDeltaNet {
                carry_state,
                state_size,
                ..
            } if !*carry_state => {
                let q_shape = &graph.node(node.inputs[0]).shape;
                let elems = q_shape.dim(0).unwrap_static()
                    * q_shape.dim(2).unwrap_static()
                    * state_size
                    * state_size;
                max = max.max(elems * std::mem::size_of::<f32>());
            }
            // The backward replays the scan and keeps the state entering every
            // timestep, plus one more n×n for the running dS — so
            // `(seq + 2) · n²` per (batch, head) rather than the forward's `n²`.
            // That is the memory price of not reconstructing states by dividing
            // out `exp(g) < 1`, which would amplify rounding without bound.
            Op::GatedDeltaNetBackward { state_size, .. } => {
                let q_shape = &graph.node(node.inputs[0]).shape;
                let (b, seq, heads) = (
                    q_shape.dim(0).unwrap_static(),
                    q_shape.dim(1).unwrap_static(),
                    q_shape.dim(2).unwrap_static(),
                );
                // `(seq + 2)·n²` for the state history plus the running dS, and
                // `seq·n` for the `v − m` the forward records so the reverse
                // need not re-read the state to recover it.
                let elems = b * heads * ((seq + 2) * state_size * state_size + seq * state_size);
                max = max.max(elems * std::mem::size_of::<f32>());
            }
            _ => {}
        }
    }
    max
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GdnChunk32Args {
    pub q_off: u64,
    pub k_off: u64,
    pub v_off: u64,
    pub g_off: u64,
    pub beta_off: u64,
    pub state_off: u64,
    pub dst_off: u64,
    pub w_scr_off: u64,
    pub u_scr_off: u64,
    pub m_scr_off: u64,
    pub g_scr_off: u64,
    pub batch: u32,
    pub seq: u32,
    pub heads: u32,
    pub use_carry: u32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gdn_chunk32_args(
    q: usize,
    k_off: usize,
    v: usize,
    g: usize,
    beta: usize,
    state: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    use_carry: bool,
) -> (GdnChunk32Args, usize) {
    let f32_idx = |byte_off: usize| -> u64 { (byte_off / 4) as u64 };
    let num_chunks = seq.div_ceil(32) as usize;
    let bh = (batch as usize) * (heads as usize);
    let align64_f32 = |n: usize| -> usize { n.div_ceil(64) * 64 };
    let w_scr_off = 0usize;
    let u_scr_off = w_scr_off + align64_f32(bh * seq as usize * 128);
    let m_scr_off = u_scr_off + align64_f32(bh * seq as usize * 128);
    let g_scr_off = m_scr_off + align64_f32(bh * num_chunks * 1024);
    (
        GdnChunk32Args {
            q_off: f32_idx(q),
            k_off: f32_idx(k_off),
            v_off: f32_idx(v),
            g_off: f32_idx(g),
            beta_off: f32_idx(beta),
            state_off: f32_idx(state),
            dst_off: f32_idx(dst),
            w_scr_off: w_scr_off as u64,
            u_scr_off: u_scr_off as u64,
            m_scr_off: m_scr_off as u64,
            g_scr_off: g_scr_off as u64,
            batch,
            seq,
            heads,
            use_carry: u32::from(use_carry),
        },
        num_chunks,
    )
}

/// Shared eligibility predicate for chunk-32 WY-parallel GDN prefill.
pub(crate) fn gdn_prefers_chunk32(
    batch: u32,
    seq: u32,
    heads: u32,
    state_size: u32,
    gate_per_channel: bool,
    save_checkpoints: bool,
) -> bool {
    if !(state_size == 128
        && seq >= 32
        && !gate_per_channel
        && !save_checkpoints
        && !rlx_ir::env::flag("RLX_METAL_GDN_SG_DISABLE")
        && !rlx_ir::env::flag("RLX_METAL_GDN_CHUNK_DISABLE")
        && batch > 0
        && heads > 0)
    {
        return false;
    }
    let num_chunks = seq.div_ceil(32) as usize;
    let bh = (batch as usize) * (heads as usize);
    let align64_f32 = |n: usize| -> usize { n.div_ceil(64) * 64 };
    let w_scr_off = 0usize;
    let u_scr_off = w_scr_off + align64_f32(bh * seq as usize * 128);
    let m_scr_off = u_scr_off + align64_f32(bh * seq as usize * 128);
    let g_scr_off = m_scr_off + align64_f32(bh * num_chunks * 1024);
    let total_bytes = (g_scr_off + align64_f32(bh * seq as usize)) * 4;
    total_bytes <= crate::kernels::Kernels::GDN_CHUNK_SCRATCH_BYTES
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gated_delta_net(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    q: usize,
    k_off: usize,
    v: usize,
    g: usize,
    beta: usize,
    state: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    state_size: u32,
    use_carry: bool,
    gate_per_channel: bool,
    save_checkpoints: bool,
) {
    // ulong float indices — Fara arenas put GDN scratch past 16 GiB.
    let f32_idx = |byte_off: usize| -> u64 { (byte_off / 4) as u64 };
    if gdn_prefers_chunk32(batch, seq, heads, state_size, gate_per_channel, save_checkpoints)
        && let Ok(scr) = k.gdn_chunk_scratch()
    {
        let (args, num_chunks) = gdn_chunk32_args(
            q,
            k_off,
            v,
            g,
            beta,
            state,
            dst,
            batch,
            seq,
            heads,
            use_carry,
        );
        let args_len = std::mem::size_of::<GdnChunk32Args>() as u64;
            enc.set_compute_pipeline_state(&k.gated_delta_net_chunk32_prep);
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(scr), 0);
            enc.set_bytes(2, args_len, &args as *const _ as *const _);
            enc.dispatch_thread_groups(
                crate::mtl::MTLSize {
                    width: num_chunks as u64,
                    height: heads as u64,
                    depth: batch as u64,
                },
                crate::mtl::MTLSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            );
            enc.memory_barrier_buffers();
            enc.set_compute_pipeline_state(&k.gated_delta_net_chunk32_recur);
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(scr), 0);
            enc.set_bytes(2, args_len, &args as *const _ as *const _);
            enc.dispatch_thread_groups(
                crate::mtl::MTLSize {
                    width: 4,
                    height: heads as u64,
                    depth: batch as u64,
                },
                crate::mtl::MTLSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            );
            return;
    }
    // Simdgroup GDN (n==128) is the default: the column-private kernel launches
    // only b*h threads (~48 for Qwen3.6-27B) and left ~99% of the GPU idle —
    // it was 70% of decode time. The simdgroup variant (one simdgroup per state
    // column) is ~1.5× faster on decode and ~6× on prefill, bit-identical.
    // Opt out with RLX_METAL_GDN_SG_DISABLE=1.
    let use_sg = state_size == 128 && !rlx_ir::env::flag("RLX_METAL_GDN_SG_DISABLE");
    if use_sg {
        enc.set_compute_pipeline_state(&k.gated_delta_net_sg);
    } else {
        enc.set_compute_pipeline_state(&k.gated_delta_net);
    }
    enc.set_buffer(0, Some(buffer), 0);
    let q_u = f32_idx(q);
    let k_u = f32_idx(k_off);
    let v_u = f32_idx(v);
    let g_u = f32_idx(g);
    let beta_u = f32_idx(beta);
    let state_u = f32_idx(state);
    let dst_u = f32_idx(dst);
    enc.set_bytes(1, 8, &q_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &k_u as *const u64 as *const _);
    enc.set_bytes(3, 8, &v_u as *const u64 as *const _);
    enc.set_bytes(4, 8, &g_u as *const u64 as *const _);
    enc.set_bytes(5, 8, &beta_u as *const u64 as *const _);
    enc.set_bytes(6, 8, &state_u as *const u64 as *const _);
    enc.set_bytes(7, 8, &dst_u as *const u64 as *const _);
    let dims = [batch, seq, heads, state_size];
    enc.set_bytes(8, 16, dims.as_ptr() as *const _);
    let use_carry_u: u32 = if use_carry { 1 } else { 0 };
    enc.set_bytes(9, 4, &use_carry_u as *const u32 as *const _);
    let flags_u: u32 = u32::from(gate_per_channel) | (u32::from(save_checkpoints) << 1);
    enc.set_bytes(10, 4, &flags_u as *const u32 as *const _);
    if use_sg {
        const NSG: u64 = 4;
        let grid = crate::mtl::MTLSize {
            width: (state_size as u64).div_ceil(32),
            height: heads as u64,
            depth: batch as u64,
        };
        let tg = crate::mtl::MTLSize {
            width: 32,
            height: NSG,
            depth: 1,
        };
        enc.dispatch_thread_groups(grid, tg);
    } else {
        // One thread per (batch, head) — matches selective_scan.
        let threads = (batch * heads).max(1) as u64;
        let tg_w = k.gated_delta_net.thread_execution_width().min(threads);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
    }
}

pub(crate) fn gdn_fused3_tiles_per_head(seq: u32) -> u64 {
    if let Some(v) = rlx_ir::env::var("RLX_METAL_GDN_FUSED3_TILES")
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v == 1 || v == 2 || v == 4)
    {
        return v;
    }
    if seq <= 8 { 2 } else { 1 }
}

pub(crate) fn encode_qwen4_gdn_lazy_fused3(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    arena: &crate::mtl::Buffer,
    args: &crate::qwen4_prep::Qwen4GdnFused3Args,
) {
    let is_batched = args.batch > 1;
    enc.set_compute_pipeline_state(if is_batched {
        &k.qwen4_gdn_batched_fused3
    } else {
        &k.qwen4_gdn_lazy_fused3
    });
    enc.set_buffer(0, Some(arena), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<crate::qwen4_prep::Qwen4GdnFused3Args>() as u64,
        args as *const _ as *const _,
    );
    let tiles_per_head = gdn_fused3_tiles_per_head(args.seq);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: args.nv as u64 * tiles_per_head,
            height: if is_batched { args.batch as u64 } else { 1 },
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_qwen4_gdn_lazy_ring_fused3(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    arena: &crate::mtl::Buffer,
    args: &crate::qwen4_prep::Qwen4GdnLazyRingFused3Args,
) {
    enc.set_compute_pipeline_state(if args.seq <= 8 {
        &k.qwen4_gdn_lazy_ring_fused3_m8
    } else {
        &k.qwen4_gdn_lazy_ring_fused3
    });
    enc.set_buffer(0, Some(arena), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<crate::qwen4_prep::Qwen4GdnLazyRingFused3Args>() as u64,
        args as *const _ as *const _,
    );
    let tiles_per_head = gdn_fused3_tiles_per_head(args.seq);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: args.nv as u64 * tiles_per_head,
            height: args.batch.max(1) as u64,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_qwen4_gdn_gated_rms_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    arena: &crate::mtl::Buffer,
    args: &crate::qwen4_prep::Qwen4GdnGatedRmsNormArgs,
) {
    enc.set_compute_pipeline_state(&k.qwen4_gdn_gated_rms_norm);
    enc.set_buffer(0, Some(arena), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<crate::qwen4_prep::Qwen4GdnGatedRmsNormArgs>() as u64,
        args as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (args.rows as u64).div_ceil(4),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_qwen4_qsa_append_and_select(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    arena: &crate::mtl::Buffer,
    k_gain_buf: &crate::mtl::Buffer,
    args: &crate::qwen4_prep::Qwen4QsaAppendAndSelectArgs,
) {
    if args.b_new_max > 0 {
        enc.set_compute_pipeline_state(&k.qwen4_qsa_pool_blocks);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_bytes(
            1,
            std::mem::size_of::<crate::qwen4_prep::Qwen4QsaAppendAndSelectArgs>() as u64,
            args as *const _ as *const _,
        );
        enc.set_buffer(2, Some(k_gain_buf), 0);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: args.b_new_max as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }
    let total_blocks = args.max_blocks_past + args.b_new_max;
    if args.s > 0 && total_blocks > 0 {
        let need_bytes = (args.s as usize)
            .saturating_mul(total_blocks as usize)
            .saturating_mul(4);
        assert!(
            need_bytes <= crate::kernels::Kernels::QSA_SCORES_SCRATCH_BYTES,
            "rlx-metal: QSA scores ({need_bytes} B) exceed QSA_SCORES_SCRATCH_BYTES ({})",
            crate::kernels::Kernels::QSA_SCORES_SCRATCH_BYTES
        );
        let scr = k
            .qsa_scores_scratch()
            .expect("rlx-metal: missing QSA scores scratch");
        if args.b_new_max > 0 {
            enc.memory_barrier_buffers();
        }
        enc.set_compute_pipeline_state(&k.qwen4_qsa_score_blocks);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_bytes(
            1,
            std::mem::size_of::<crate::qwen4_prep::Qwen4QsaAppendAndSelectArgs>() as u64,
            args as *const _ as *const _,
        );
        enc.set_buffer(2, Some(scr), 0);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (total_blocks as u64).div_ceil(4),
                height: args.s as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        enc.set_compute_pipeline_state(&k.qwen4_qsa_select_topk);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_bytes(
            1,
            std::mem::size_of::<crate::qwen4_prep::Qwen4QsaAppendAndSelectArgs>() as u64,
            args as *const _ as *const _,
        );
        enc.set_buffer(2, Some(scr), 0);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: args.s as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }
}

pub(crate) fn encode_qwen4_kv_quantize_q8(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    arena: &crate::mtl::Buffer,
    args: &crate::qwen4_prep::Qwen4KvQuantizeQ8Args,
) {
    if args.s == 0 || args.n_kv == 0 || args.group_size == 0 {
        return;
    }
    let groups = (args.head_dim / args.group_size.max(1)).max(1);
    enc.set_compute_pipeline_state(&k.qwen4_kv_quantize_q8);
    enc.set_buffer(0, Some(arena), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<crate::qwen4_prep::Qwen4KvQuantizeQ8Args>() as u64,
        args as *const _ as *const _,
    );
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: args.n_kv as u64,
            height: (groups * args.s) as u64,
            depth: 2,
        },
        crate::mtl::MTLSize {
            width: args.group_size as u64,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_qwen4_kv_q8_attend(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    arena: &crate::mtl::Buffer,
    args: &crate::qwen4_prep::Qwen4KvQ8AttendArgs,
) {
    let total_rows = args.heads * args.seq_q;
    if total_rows == 0 || args.head_dim == 0 {
        return;
    }
    let use_split = crate::qwen4_prep::qwen4_kv_attend_use_split(
        args.seq_q,
        args.max_cells,
        args.head_dim,
    );
    let use_gqa4 = crate::qwen4_prep::qwen4_kv_attend_use_gqa4(
        args.heads,
        args.n_kv,
        args.head_dim,
        args.group_size,
        args.is_int8,
    );
    let batch_h = args.batch.max(1) as u64;
    if use_split && use_gqa4 && args.seq_q >= 4 {
        let total_rows4 = (args.heads / 4) * args.seq_q;
        enc.set_compute_pipeline_state(&k.qwen4_kv_attend_q8_split_gqa4);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_bytes(
            1,
            std::mem::size_of::<crate::qwen4_prep::Qwen4KvQ8AttendArgs>() as u64,
            args as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: total_rows4 as u64,
                height: batch_h,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    } else if use_split {
        let tg = if args.head_dim > 256 { 128u64 } else { 256u64 };
        enc.set_compute_pipeline_state(&k.qwen4_kv_attend_q8_split);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_bytes(
            1,
            std::mem::size_of::<crate::qwen4_prep::Qwen4KvQ8AttendArgs>() as u64,
            args as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: total_rows as u64,
                height: batch_h,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
    } else if use_gqa4 {
        let total_rows4 = (args.heads / 4) * args.seq_q;
        enc.set_compute_pipeline_state(&k.qwen4_kv_attend_q8_warp_gqa4);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_bytes(
            1,
            std::mem::size_of::<crate::qwen4_prep::Qwen4KvQ8AttendArgs>() as u64,
            args as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (total_rows4 as u64).div_ceil(4),
                height: batch_h,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    } else {
        enc.set_compute_pipeline_state(&k.qwen4_kv_attend_q8_warp);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_bytes(
            1,
            std::mem::size_of::<crate::qwen4_prep::Qwen4KvQ8AttendArgs>() as u64,
            args as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (total_rows as u64).div_ceil(4),
                height: batch_h,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qwen4_hc_collapse(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    arena: &crate::mtl::Buffer,
    wbuf: &crate::mtl::Buffer,
    args: &crate::qwen4_prep::Qwen4HcCollapseArgs,
    scheme_id: u32,
) {
    let prefill = (args.m as usize) > crate::qwen4_prep::QWEN4_HC_COLLAPSE_MAX_M;
    let use_mma_q6k = !prefill
        && scheme_id == 2
        && args.hc == 4
        && (2..=8).contains(&args.m)
        && hc_collapse_q6k_mma();
    let use_mma_q8 = !prefill && scheme_id != 2 && args.hc == 4 && args.m >= 2 && hc_collapse_mma();
    let pipe = match (scheme_id == 2, prefill, use_mma_q6k, use_mma_q8) {
        (true, true, _, _) => &k.qwen4_hc_collapse_prefill_q6_k,
        (false, true, _, _) => &k.qwen4_hc_collapse_prefill_q8_0,
        (true, false, true, _) => &k.qwen4_hc_collapse_q6_k_mma,
        (true, false, false, _) => &k.qwen4_hc_collapse_q6_k,
        (false, false, _, true) if args.m > 8 => &k.qwen4_hc_collapse_q8_0_mma_m16,
        (false, false, _, true) => &k.qwen4_hc_collapse_q8_0_mma,
        (false, false, _, false) => &k.qwen4_hc_collapse_q8_0,
    };
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(arena), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<crate::qwen4_prep::Qwen4HcCollapseArgs>() as u64,
        args as *const _ as *const _,
    );
    enc.set_buffer(2, Some(wbuf), 0);
    let (grid, tg) = if prefill {
        let (tile_n, tile_m) = if scheme_id == 2 {
            (32u64, 64u64)
        } else {
            (64u64, 32u64)
        };
        (
            crate::mtl::MTLSize {
                width: (args.d as u64).div_ceil(tile_n),
                height: (args.m as u64).div_ceil(tile_m),
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )
    } else {
        (
            crate::mtl::MTLSize {
                width: (args.d as u64).div_ceil(if use_mma_q8 && args.m <= 8 { 16 } else { 8 }),
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: if use_mma_q8 || use_mma_q6k { 128 } else { 256 },
                height: 1,
                depth: 1,
            },
        )
    };
    enc.dispatch_thread_groups(grid, tg);
}

pub(crate) fn hc_collapse_mma() -> bool {
    rlx_ir::env::var("RLX_METAL_HC_COLLAPSE_MMA").as_deref() != Some("0")
}

/// Q6_K HC collapse FP16 MMA has ~0.11 drift over 40 reps and shifts 512-tok
/// greedy SHAs; keep opt-in (`RLX_METAL_HC_COLLAPSE_MMA=1`) while default uses
/// exact FP32 coalesced `qwen4_hc_collapse_q6_k`.
pub(crate) fn hc_collapse_q6k_mma() -> bool {
    rlx_ir::env::var("RLX_METAL_HC_COLLAPSE_MMA").as_deref() == Some("1")
}

pub(crate) fn hc_mix_m8_mma() -> bool {
    rlx_ir::env::var("RLX_METAL_HC_MIX_MMA").as_deref() != Some("0")
}

pub(crate) fn hc_mix_m1_split() -> bool {
    rlx_ir::env::flag("RLX_METAL_HC_MIX_M1_SPLIT")
}

pub(crate) fn encode_qwen4_hc_combine_rms_norm_mix(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    arena: &crate::mtl::Buffer,
    wbuf0: &crate::mtl::Buffer,
    wbuf1: &crate::mtl::Buffer,
    args: &crate::qwen4_prep::Qwen4HcCombineMixArgs,
) {
    let total_n = (args.n0 + args.n1) as u64;
    if args.m <= 1 && !hc_mix_m1_split() {
        enc.set_compute_pipeline_state(&k.qwen4_hc_combine_rms_norm_mix_q8_0);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_bytes(
            1,
            std::mem::size_of::<crate::qwen4_prep::Qwen4HcCombineMixArgs>() as u64,
            args as *const _ as *const _,
        );
        enc.set_buffer(2, Some(wbuf0), 0);
        enc.set_buffer(3, Some(wbuf1), 0);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: total_n.div_ceil(4),
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    } else if args.m <= 1 {
        enc.set_compute_pipeline_state(&k.qwen4_hc_combine_rms_norm_m8);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_bytes(
            1,
            std::mem::size_of::<crate::qwen4_prep::Qwen4HcCombineMixArgs>() as u64,
            args as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: args.hc as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        if total_n > 0 {
            enc.memory_barrier_buffers();
            enc.set_compute_pipeline_state(&k.qwen4_hc_mix_q8_0_m1);
            enc.set_buffer(0, Some(arena), 0);
            enc.set_bytes(
                1,
                std::mem::size_of::<crate::qwen4_prep::Qwen4HcCombineMixArgs>() as u64,
                args as *const _ as *const _,
            );
            enc.set_buffer(2, Some(wbuf0), 0);
            enc.set_buffer(3, Some(wbuf1), 0);
            enc.dispatch_thread_groups(
                crate::mtl::MTLSize {
                    width: total_n,
                    height: 1,
                    depth: 1,
                },
                crate::mtl::MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
    } else {
        enc.set_compute_pipeline_state(&k.qwen4_hc_combine_rms_norm_m8);
        enc.set_buffer(0, Some(arena), 0);
        enc.set_bytes(
            1,
            std::mem::size_of::<crate::qwen4_prep::Qwen4HcCombineMixArgs>() as u64,
            args as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: args.hc as u64,
                height: args.m as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );

        if total_n > 0 {
            if hc_mix_m8_mma()
                && (total_n * (args.m as u64) * 8) <= 524_288
                && let Ok(scr) = k.q8_split_scratch()
            {
                enc.memory_barrier_buffers();
                enc.set_compute_pipeline_state(if args.m > 8 {
                    &k.qwen4_hc_mix_q8_0_m16_mma_sk
                } else {
                    &k.qwen4_hc_mix_q8_0_m8_mma_sk
                });
                enc.set_buffer(0, Some(arena), 0);
                enc.set_bytes(
                    1,
                    std::mem::size_of::<crate::qwen4_prep::Qwen4HcCombineMixArgs>() as u64,
                    args as *const _ as *const _,
                );
                enc.set_buffer(2, Some(wbuf0), 0);
                enc.set_buffer(3, Some(wbuf1), 0);
                enc.set_buffer(4, Some(scr), 0);
                enc.dispatch_thread_groups(
                    crate::mtl::MTLSize {
                        width: (args.n0 as u64).div_ceil(8) + (args.n1 as u64).div_ceil(8),
                        height: 8,
                        depth: if args.m > 8 {
                            (args.m as u64).div_ceil(8)
                        } else {
                            1
                        },
                    },
                    crate::mtl::MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                enc.memory_barrier_buffers();
                enc.set_compute_pipeline_state(&k.qwen4_hc_mix_q8_0_m8_reduce);
                enc.set_buffer(0, Some(arena), 0);
                enc.set_bytes(
                    1,
                    std::mem::size_of::<crate::qwen4_prep::Qwen4HcCombineMixArgs>() as u64,
                    args as *const _ as *const _,
                );
                enc.set_buffer(2, Some(scr), 0);
                enc.dispatch_threads(
                    crate::mtl::MTLSize {
                        width: total_n,
                        height: args.m as u64,
                        depth: 1,
                    },
                    crate::mtl::MTLSize {
                        width: 256u64.min(total_n).max(1),
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                enc.set_compute_pipeline_state(&k.qwen4_hc_mix_q8_0_m8);
                enc.set_buffer(0, Some(arena), 0);
                enc.set_bytes(
                    1,
                    std::mem::size_of::<crate::qwen4_prep::Qwen4HcCombineMixArgs>() as u64,
                    args as *const _ as *const _,
                );
                enc.set_buffer(2, Some(wbuf0), 0);
                enc.set_buffer(3, Some(wbuf1), 0);
                enc.dispatch_thread_groups(
                    crate::mtl::MTLSize {
                        width: total_n,
                        height: 1,
                        depth: 1,
                    },
                    crate::mtl::MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
            }
        }
    }
}

/// Native MSL gated-delta-net backward. One thread per `(batch, head)`,
/// matching the forward. `hist` is the ephemeral scratch holding this
/// dispatch's state history; the `d*` offsets locate each gradient inside the
/// packed bundle and come straight from `rlx_ir::GdnBackwardLayout`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gated_delta_net_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    q: usize,
    k_off: usize,
    v: usize,
    g: usize,
    beta: usize,
    state: usize,
    dy: usize,
    hist: usize,
    dq: usize,
    dk: usize,
    dv: usize,
    dg: usize,
    dbeta: usize,
    dstate: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    state_size: u32,
    use_carry: bool,
    gate_per_channel: bool,
) {
    let f32_idx = |byte_off: usize| -> u64 { (byte_off / 4) as u64 };
    enc.set_compute_pipeline_state(&k.gated_delta_net_backward);
    enc.set_buffer(0, Some(buffer), 0);
    let offs: [u64; 9] = [
        f32_idx(q),
        f32_idx(k_off),
        f32_idx(v),
        f32_idx(g),
        f32_idx(beta),
        f32_idx(state),
        f32_idx(dy),
        f32_idx(hist),
        0,
    ];
    for (i, o) in offs.iter().take(8).enumerate() {
        enc.set_bytes(i as u64 + 1, 8, o as *const u64 as *const _);
    }
    let dims = [batch, seq, heads, state_size];
    enc.set_bytes(9, 16, dims.as_ptr() as *const _);
    let use_carry_u: u32 = if use_carry { 1 } else { 0 };
    enc.set_bytes(10, 4, &use_carry_u as *const u32 as *const _);
    let gpc_u: u32 = if gate_per_channel { 1 } else { 0 };
    enc.set_bytes(11, 4, &gpc_u as *const u32 as *const _);
    let grads: [u64; 6] = [
        f32_idx(dq),
        f32_idx(dk),
        f32_idx(dv),
        f32_idx(dg),
        f32_idx(dbeta),
        f32_idx(dstate),
    ];
    for (i, o) in grads.iter().enumerate() {
        enc.set_bytes(i as u64 + 12, 8, o as *const u64 as *const _);
    }

    // One threadgroup per (batch, head), `state_size` threads inside it — the
    // scalar variant launched only `batch·heads` threads (256 for
    // Qwen3.5-0.8B at the lens's batch), which leaves the GPU almost entirely
    // idle. The same lesson the forward learned with `gated_delta_net_sg`.
    let groups = (batch * heads).max(1) as u64;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: groups,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: state_size.max(1) as u64,
            height: 1,
            depth: 1,
        },
    );
}

/// Native MSL selective scan (f32, `state_size <= SSM_MAX_N = 128`). One
/// thread per `(batch, channel)`; each owns a private state vector and
/// scans sequentially over the seq axis. Matches `execute_selective_scan_f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_selective_scan(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    delta: usize,
    a: usize,
    b: usize,
    c: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    hidden: u32,
    state_size: u32,
) {
    let f32_idx = |byte_off: usize| -> u32 { (byte_off / 4) as u32 };
    let p = &k.selective_scan;
    enc.set_compute_pipeline_state(p);
    enc.set_buffer(0, Some(buffer), 0);
    let offs = [
        f32_idx(x),
        f32_idx(delta),
        f32_idx(a),
        f32_idx(b),
        f32_idx(c),
        f32_idx(dst),
    ];
    for (i, off) in offs.iter().enumerate() {
        enc.set_bytes((i + 1) as u64, 4, off as *const u32 as *const _);
    }
    let dims = [batch, seq, hidden, state_size];
    enc.set_bytes(7, 16, dims.as_ptr() as *const _);
    let threads = (batch * hidden) as u64;
    let tg_w = p.thread_execution_width().min(threads.max(1));
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

/// Native MSL forward LSTM (f32, `hidden <= LSTM_MAX_H = 1024`). One
/// threadgroup per batch item, `hidden` threads each.
/// Native MSL LSTM (f32, any layers / dirs / carry, `hidden ≤ 1024`). Same
/// per-(layer, direction) loop / in-arena scratch as `encode_gru`; gate order
/// i,f,g,o with a single merged bias, `h0`+`c0` carry. Bit-for-bit mirror of
/// `execute_lstm_f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lstm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: usize,
    x: usize,
    w_ih: usize,
    w_hh: usize,
    bias: usize,
    h0: usize,
    c0: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    input_size: u32,
    hidden: u32,
    num_layers: u32,
    bidirectional: bool,
    carry: bool,
) {
    let (b, s, h) = (batch as usize, seq as usize, hidden as usize);
    let dirs = if bidirectional { 2 } else { 1 };
    let four_h = 4 * h;
    let out_width = dirs * h;
    let layer_elems = b * s * out_width;
    let scratch_w = scratch / 4;
    // The input-projection table sits after the multi-layer ping-pong pair. Both
    // directions and all layers reuse the one `[batch, seq, 4H]` buffer, since
    // their dispatches are ordered by the barriers below.
    let proj_w = scratch_w + 2 * layer_elems;
    let proj_elems = b * s * four_h;

    let recurrence_grid = crate::mtl::MTLSize {
        width: batch as u64,
        height: 1,
        depth: 1,
    };
    // One thread per gate row (`4·hidden`), capped at the pipeline limit. The
    // caller already guarantees `hidden <= max_tg`, so this stays `>= hidden` and
    // every hidden unit still gets its own thread in the gate phase.
    let recurrence_tg_w = (four_h as u64).min(k.lstm.max_total_threads_per_threadgroup().max(1));
    let recurrence_tg = crate::mtl::MTLSize {
        width: recurrence_tg_w,
        height: 1,
        depth: 1,
    };
    // `z_sh`: the 4·hidden gate pre-activations, sized exactly rather than
    // statically reserved.
    let z_sh_bytes = (four_h * std::mem::size_of::<f32>()) as u64;
    // The projection is embarrassingly parallel — one thread per (batch, timestep,
    // gate row) — so it fills the GPU that the recurrence alone leaves idle.
    let proj_tg_w = k
        .lstm_input_proj
        .max_total_threads_per_threadgroup()
        .clamp(1, 256);
    let proj_grid = crate::mtl::MTLSize {
        width: (proj_elems as u64).div_ceil(proj_tg_w),
        height: 1,
        depth: 1,
    };
    let proj_tg = crate::mtl::MTLSize {
        width: proj_tg_w,
        height: 1,
        depth: 1,
    };

    let mut in_l = input_size as usize;
    let mut wih_cursor = 0usize;
    let mut in_off_w = x / 4;

    for l in 0..num_layers as usize {
        let last = l + 1 == num_layers as usize;
        let out_off_w = if last {
            dst / 4
        } else {
            scratch_w + (l % 2) * layer_elems
        };
        let wih_block = four_h * in_l;

        for dir in 0..dirs {
            let ld = l * dirs + dir;

            // Pass 1 — `bias + W_ih·x` for every timestep at once.
            enc.set_compute_pipeline_state(&k.lstm_input_proj);
            enc.set_buffer(0, Some(buffer), 0);
            let proj_offs: [u32; 4] = [
                in_off_w as u32,
                (w_ih / 4 + wih_cursor + dir * wih_block) as u32,
                (bias / 4 + ld * four_h) as u32,
                proj_w as u32,
            ];
            for (i, o) in proj_offs.iter().enumerate() {
                enc.set_bytes((i + 1) as u64, 4, o as *const u32 as *const _);
            }
            let proj_dims = [batch, seq, in_l as u32, four_h as u32];
            enc.set_bytes(5, 16, proj_dims.as_ptr() as *const _);
            enc.dispatch_thread_groups(proj_grid, proj_tg);

            // Pass 2 reads what pass 1 just wrote. On a Concurrent encoder that
            // ordering is not implicit and has to be requested.
            intra_thunk_barrier(enc);

            // Pass 2 — the sequential recurrence, now only `W_hh · h_prev`.
            enc.set_compute_pipeline_state(&k.lstm);
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_threadgroup_memory_length(0, z_sh_bytes);
            let offs: [u32; 3] = [
                proj_w as u32,
                (w_hh / 4 + ld * four_h * h) as u32,
                out_off_w as u32,
            ];
            for (i, o) in offs.iter().enumerate() {
                enc.set_bytes((i + 1) as u64, 4, o as *const u32 as *const _);
            }
            // Slot 2 carries the `carry` flag (the recurrence kernel has no use
            // for `in_l`); it gates the in-place `hn`/`cn` writeback.
            let dims = [batch, seq, u32::from(carry), hidden];
            enc.set_bytes(4, 16, dims.as_ptr() as *const _);
            let h0_off = if carry { h0 / 4 + ld * b * h } else { 0 };
            let c0_off = if carry { c0 / 4 + ld * b * h } else { 0 };
            let more = [
                h0_off as u32,
                out_width as u32,
                (dir * h) as u32,
                u32::from(dir == 1),
            ];
            enc.set_bytes(5, 16, more.as_ptr() as *const _);
            let c0_u = c0_off as u32;
            enc.set_bytes(6, 4, &c0_u as *const u32 as *const _);
            enc.dispatch_thread_groups(recurrence_grid, recurrence_tg);

            // The next direction overwrites the projection table, and the next
            // layer reads this layer's output out of the ping-pong slot.
            intra_thunk_barrier(enc);
        }

        wih_cursor += dirs * wih_block;
        in_l = out_width;
        in_off_w = scratch_w + (l % 2) * layer_elems;
    }
}

/// Native MSL GRU (f32, any layers / dirs / carry, `hidden ≤ 1024`). Loops
/// (layer, direction) on one encoder — Metal's default serial dispatch orders
/// the launches — ping-ponging intermediate layer outputs through an in-arena
/// scratch region at `scratch` (byte offset; needed only when `num_layers > 1`).
/// `h0` is a byte offset when `carry`, else ignored. Bit-for-bit mirror of
/// `execute_gru_f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gru(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: usize,
    x: usize,
    w_ih: usize,
    w_hh: usize,
    b_ih: usize,
    b_hh: usize,
    h0: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    input_size: u32,
    hidden: u32,
    num_layers: u32,
    bidirectional: bool,
    carry: bool,
) {
    let (b, s, h) = (batch as usize, seq as usize, hidden as usize);
    let dirs = if bidirectional { 2 } else { 1 };
    let three_h = 3 * h;
    let out_width = dirs * h;
    let layer_elems = b * s * out_width;
    let scratch_w = scratch / 4;

    enc.set_compute_pipeline_state(&k.gru);
    enc.set_buffer(0, Some(buffer), 0);
    let grid = crate::mtl::MTLSize {
        width: batch as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: hidden as u64,
        height: 1,
        depth: 1,
    };

    let mut in_l = input_size as usize;
    let mut wih_cursor = 0usize;
    let mut in_off_w = x / 4;

    for l in 0..num_layers as usize {
        let last = l + 1 == num_layers as usize;
        let out_off_w = if last {
            dst / 4
        } else {
            scratch_w + (l % 2) * layer_elems
        };
        let wih_block = three_h * in_l;

        for dir in 0..dirs {
            let ld = l * dirs + dir;
            let offs: [u32; 6] = [
                (in_off_w) as u32,
                (w_ih / 4 + wih_cursor + dir * wih_block) as u32,
                (w_hh / 4 + ld * three_h * h) as u32,
                (b_ih / 4 + ld * three_h) as u32,
                (b_hh / 4 + ld * three_h) as u32,
                (out_off_w) as u32,
            ];
            for (i, o) in offs.iter().enumerate() {
                enc.set_bytes((i + 1) as u64, 4, o as *const u32 as *const _);
            }
            let dims = [batch, seq, in_l as u32, hidden];
            enc.set_bytes(7, 16, dims.as_ptr() as *const _);
            let h0_off = if carry { h0 / 4 + ld * b * h } else { 0 };
            let more = [
                h0_off as u32,
                out_width as u32,
                (dir * h) as u32,
                u32::from(dir == 1),
            ];
            enc.set_bytes(8, 16, more.as_ptr() as *const _);
            enc.dispatch_thread_groups(grid, tg);
        }

        // The next layer reads this layer's output out of the ping-pong slot; on a
        // Concurrent encoder that ordering has to be requested explicitly.
        intra_thunk_barrier(enc);
        wih_cursor += dirs * wih_block;
        in_l = out_width;
        in_off_w = scratch_w + (l % 2) * layer_elems;
    }
}

/// Native MSL Elman RNN (f32, any layers / dirs / carry, `hidden ≤ 1024`). Same
/// per-(layer, direction) loop / in-arena scratch as `encode_gru`; `relu`
/// selects ReLU vs tanh. Bit-for-bit mirror of `execute_rnn_f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rnn(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: usize,
    x: usize,
    w_ih: usize,
    w_hh: usize,
    bias: usize,
    h0: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    input_size: u32,
    hidden: u32,
    num_layers: u32,
    bidirectional: bool,
    carry: bool,
    relu: bool,
) {
    let (b, s, h) = (batch as usize, seq as usize, hidden as usize);
    let dirs = if bidirectional { 2 } else { 1 };
    let out_width = dirs * h;
    let layer_elems = b * s * out_width;
    let scratch_w = scratch / 4;

    enc.set_compute_pipeline_state(&k.rnn);
    enc.set_buffer(0, Some(buffer), 0);
    let relu_u: u32 = if relu { 1 } else { 0 };
    let grid = crate::mtl::MTLSize {
        width: batch as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: hidden as u64,
        height: 1,
        depth: 1,
    };

    let mut in_l = input_size as usize;
    let mut wih_cursor = 0usize;
    let mut in_off_w = x / 4;

    for l in 0..num_layers as usize {
        let last = l + 1 == num_layers as usize;
        let out_off_w = if last {
            dst / 4
        } else {
            scratch_w + (l % 2) * layer_elems
        };
        let wih_block = h * in_l;

        for dir in 0..dirs {
            let ld = l * dirs + dir;
            let offs: [u32; 5] = [
                (in_off_w) as u32,
                (w_ih / 4 + wih_cursor + dir * wih_block) as u32,
                (w_hh / 4 + ld * h * h) as u32,
                (bias / 4 + ld * h) as u32,
                (out_off_w) as u32,
            ];
            for (i, o) in offs.iter().enumerate() {
                enc.set_bytes((i + 1) as u64, 4, o as *const u32 as *const _);
            }
            let dims = [batch, seq, in_l as u32, hidden];
            enc.set_bytes(6, 16, dims.as_ptr() as *const _);
            enc.set_bytes(7, 4, &relu_u as *const u32 as *const _);
            let h0_off = if carry { h0 / 4 + ld * b * h } else { 0 };
            let more = [
                h0_off as u32,
                out_width as u32,
                (dir * h) as u32,
                u32::from(dir == 1),
            ];
            enc.set_bytes(8, 16, more.as_ptr() as *const _);
            enc.dispatch_thread_groups(grid, tg);
        }

        // The next layer reads this layer's output out of the ping-pong slot; on a
        // Concurrent encoder that ordering has to be requested explicitly.
        intra_thunk_barrier(enc);
        wih_cursor += dirs * wih_block;
        in_l = out_width;
        in_off_w = scratch_w + (l % 2) * layer_elems;
    }
}

/// Native MSL Mamba-2 SSD scan (f32, `state_size ≤ 128`). One thread per
/// `(batch, head, head_dim_pos)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mamba2(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dt: usize,
    a: usize,
    b: usize,
    c: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    head_dim: u32,
    state_size: u32,
) {
    let f32_idx = |o: usize| -> u32 { (o / 4) as u32 };
    let p = &k.mamba2;
    enc.set_compute_pipeline_state(p);
    enc.set_buffer(0, Some(buffer), 0);
    let offs = [
        f32_idx(x),
        f32_idx(dt),
        f32_idx(a),
        f32_idx(b),
        f32_idx(c),
        f32_idx(dst),
    ];
    for (i, o) in offs.iter().enumerate() {
        enc.set_bytes((i + 1) as u64, 4, o as *const u32 as *const _);
    }
    // dims.w packs head_dim (high 16) | state_size (low 16).
    let packed = (head_dim << 16) | (state_size & 0xffff);
    let dims = [batch, seq, heads, packed];
    enc.set_bytes(7, 16, dims.as_ptr() as *const _);
    let threads = (batch * heads * head_dim) as u64;
    let tg_w = p.thread_execution_width().min(threads.max(1));
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn conv_bwd_scratch_bytes(graph: &Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        if let Op::Conv2dBackwardWeight {
            kernel_size,
            groups,
            ..
        } = &node.op
        {
            let x_shape = &graph.node(node.inputs[0]).shape;
            let dy_shape = &graph.node(node.inputs[1]).shape;
            if x_shape.rank() != 4 || dy_shape.rank() != 4 {
                continue;
            }
            let c_in = x_shape.dim(1).unwrap_static();
            let h_out = dy_shape.dim(2).unwrap_static();
            let w_out = dy_shape.dim(3).unwrap_static();
            let kh = kernel_size.first().copied().unwrap_or(1);
            let kw = kernel_size.get(1).copied().unwrap_or(1);
            let groups = (*groups).max(1);
            let c_in_per_g = c_in / groups;
            let n_dim = c_in_per_g * kh * kw;
            let k_dim = h_out * w_out;
            // n==1 im2col path needs n_dim*k_dim f32; the batch-parallel
            // two-pass path needs N*C_out*c_in_per_g*kh*kw f32 partials.
            // Size the shared scratch for whichever is larger.
            let n_batch = x_shape.dim(0).unwrap_static();
            let c_out = dy_shape.dim(1).unwrap_static();
            let two_pass = n_batch * c_out * c_in_per_g * kh * kw;
            let need = (n_dim * k_dim).max(two_pass);
            max = max.max(need * std::mem::size_of::<f32>());
        }
    }
    max
}

/// Implicit im2col+GEMM only when explicitly enabled — materialized im2col + MPS/simd
/// sgemm wins on Voxtral-scale conv weight backward (see bench-encoder).
pub(crate) fn conv_bwd_weight_use_implicit_gemm(m: usize, k: usize, n: usize) -> bool {
    if !rlx_ir::env::var("RLX_METAL_CONV_BWD_IMPLICIT")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return false;
    }
    if !k.is_multiple_of(8) || n < 8 || m < 1 {
        return false;
    }
    !matches!(
        crate::cost::hw_model().pick_sgemm(m, k, n),
        crate::cost::SgemmVariant::Mps
            | crate::cost::SgemmVariant::Tiled
            | crate::cost::SgemmVariant::Naive
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv2d_bwd_weight_gemm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    kk: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    x: usize,
    dw: usize,
    m: usize,
    k: usize,
    n: usize,
    nchw: &[u32; 4],
    out_dims: &[u32; 4],
    kshape: &[u32; 4],
    padd: &[u32; 4],
) {
    let m_u = m as u32;
    let k_u = k as u32;
    let n_u = n as u32;
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), x as u64);
    enc.set_buffer(2, Some(buffer), dw as u64);
    enc.set_bytes(3, 4, &m_u as *const _ as *const _);
    enc.set_bytes(4, 4, &k_u as *const _ as *const _);
    enc.set_bytes(5, 4, &n_u as *const _ as *const _);
    enc.set_bytes(6, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(7, 16, out_dims.as_ptr() as *const _);
    enc.set_bytes(8, 16, kshape.as_ptr() as *const _);
    enc.set_bytes(9, 16, padd.as_ptr() as *const _);

    let aligned_32 = m.is_multiple_of(32) && k.is_multiple_of(32) && n.is_multiple_of(32);
    if aligned_32 && m >= 32 && n >= 32 {
        enc.set_compute_pipeline_state(&kk.conv2d_bwd_weight_gemm_4x4);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: n.div_ceil(32) as u64,
                height: m.div_ceil(32) as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 512,
                height: 1,
                depth: 1,
            },
        );
    } else {
        enc.set_compute_pipeline_state(&kk.conv2d_bwd_weight_gemm);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: n.div_ceil(8) as u64,
                height: m.div_ceil(8) as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_im2col_group(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    col: usize,
    nchw: &[u32; 4],
    out_dims: &[u32; 4],
    kshape: &[u32; 4],
    padd: &[u32; 4],
    elems: u64,
) {
    let w1 = nchw[2] == 1 && out_dims[2] == 1;
    if w1 {
        enc.set_compute_pipeline_state(&k.im2col_group_w1);
    } else {
        enc.set_compute_pipeline_state(&k.im2col_group);
    }
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), col as u64);
    enc.set_bytes(2, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(3, 16, out_dims.as_ptr() as *const _);
    enc.set_bytes(4, 16, kshape.as_ptr() as *const _);
    enc.set_bytes(5, 16, padd.as_ptr() as *const _);
    let tg_w = 512u64.min(elems).max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: elems,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_conv2d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    weight: usize,
    dst: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw: u32,
    groups: u32,
) {
    let nch: [u32; 4] = [n, c_in, h, w];
    let out_dims: [u32; 4] = [c_out, h_out, w_out, groups];
    let kshape: [u32; 4] = [kh, kw, sh, sw];
    let padd: [u32; 4] = [ph, pw, dh, dw];
    let w1 = w == 1 && w_out == 1;
    // Implicit-GEMM path: ungrouped convs big enough to fill a 64×64 tile
    // somewhere. Off-switch: RLX_METAL_CONV2D_SG_DISABLE.
    if groups == 1
        && !w1
        && (c_out >= 16 && h_out * w_out >= 64)
        && !rlx_ir::env::flag("RLX_METAL_CONV2D_SG_DISABLE")
    {
        enc.set_compute_pipeline_state(&k.conv2d_sg);
        enc.set_buffer(0, Some(buffer), src as u64);
        enc.set_buffer(1, Some(buffer), weight as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 16, nch.as_ptr() as *const _);
        enc.set_bytes(4, 16, out_dims.as_ptr() as *const _);
        enc.set_bytes(5, 16, kshape.as_ptr() as *const _);
        enc.set_bytes(6, 16, padd.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (u64::from(h_out) * u64::from(w_out)).div_ceil(64),
                height: u64::from(c_out).div_ceil(64),
                depth: u64::from(n),
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if w1 {
        enc.set_compute_pipeline_state(&k.conv2d_w1);
    } else {
        enc.set_compute_pipeline_state(&k.conv2d);
    }
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), weight as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 16, nch.as_ptr() as *const _);
    enc.set_bytes(4, 16, out_dims.as_ptr() as *const _);
    enc.set_bytes(5, 16, kshape.as_ptr() as *const _);
    enc.set_bytes(6, 16, padd.as_ptr() as *const _);
    let grid = if w1 {
        crate::mtl::MTLSize {
            width: 1,
            height: h_out as u64,
            depth: (n * c_out) as u64,
        }
    } else {
        crate::mtl::MTLSize {
            width: w_out as u64,
            height: h_out as u64,
            depth: (n * c_out) as u64,
        }
    };
    let tg = if w1 {
        crate::mtl::MTLSize {
            width: 1,
            height: 8.min(h_out as u64),
            depth: 1,
        }
    } else {
        crate::mtl::MTLSize {
            width: 8.min(w_out as u64),
            height: 8.min(h_out as u64),
            depth: 1,
        }
    };
    enc.dispatch_threads(grid, tg);
}

/// The split group norm: per-chunk statistics, a barrier, then merge, apply
/// and the folded activation (`act`, `alpha`; see `Thunk::GroupNorm`).
/// `stats` is the absolute arena byte offset of this node's scratch slice.
pub(crate) fn encode_group_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    g: usize,
    b: usize,
    dst: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    num_groups: u32,
    eps: f32,
    dt: crate::thunk::HalfFlag,
    stats: usize,
    act: u32,
    alpha: f32,
) {
    let half = matches!(dt, crate::thunk::HalfFlag::F16);
    let nchw: [u32; 4] = [n, c, h, w];
    let count = (c / num_groups.max(1)) as usize * (h * w) as usize;
    let grid = crate::mtl::MTLSize {
        width: count.div_ceil(crate::thunk::GN_CHUNK).max(1) as u64,
        height: (n * num_groups) as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    enc.set_compute_pipeline_state(if half {
        &k.group_norm_stats_h
    } else {
        &k.group_norm_stats
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), stats as u64);
    enc.set_bytes(2, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(3, 4, &num_groups as *const u32 as *const _);
    enc.dispatch_thread_groups(grid, tg);
    intra_thunk_barrier(enc);
    enc.set_compute_pipeline_state(if half {
        &k.group_norm_apply_h
    } else {
        &k.group_norm_apply
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), g as u64);
    enc.set_buffer(2, Some(buffer), b as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_buffer(4, Some(buffer), stats as u64);
    enc.set_bytes(5, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(6, 4, &num_groups as *const u32 as *const _);
    enc.set_bytes(7, 4, &eps as *const f32 as *const _);
    enc.set_bytes(8, 4, &act as *const u32 as *const _);
    enc.set_bytes(9, 4, &alpha as *const f32 as *const _);
    enc.dispatch_thread_groups(grid, tg);
}

pub(crate) fn encode_resize_nearest_2x(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
) {
    let nchw: [u32; 4] = [n, c, h, w];
    let w2 = w * 2;
    let h2 = h * 2;
    enc.set_compute_pipeline_state(&k.resize_nearest_2x);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 16, nchw.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w2 as u64,
        height: h2 as u64,
        depth: (n * c) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w2 as u64),
        height: 8.min(h2 as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_layer_norm2d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    g: usize,
    b: usize,
    dst: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    eps: f32,
) {
    let nchw: [u32; 4] = [n, c, h, w];
    enc.set_compute_pipeline_state(&k.layer_norm2d);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), g as u64);
    enc.set_buffer(2, Some(buffer), b as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(4, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: w as u64,
        height: h as u64,
        depth: n as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w as u64),
        height: 8.min(h as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_conv_transpose2d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    weight: usize,
    dst: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw: u32,
    groups: u32,
) {
    let nch: [u32; 4] = [n, c_in, h, w];
    let out_dims: [u32; 4] = [c_out, h_out, w_out, groups];
    let kshape: [u32; 4] = [kh, kw, sh, sw];
    let padd: [u32; 4] = [ph, pw, dh, dw];
    enc.set_compute_pipeline_state(&k.conv_transpose2d);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), weight as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 16, nch.as_ptr() as *const _);
    enc.set_bytes(4, 16, out_dims.as_ptr() as *const _);
    enc.set_bytes(5, 16, kshape.as_ptr() as *const _);
    enc.set_bytes(6, 16, padd.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w_out as u64,
        height: h_out as u64,
        depth: (n * c_out) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_out as u64),
        height: 8.min(h_out as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Smallest output-position count worth handing the tiled kernel. Tunable
/// from the environment so the threshold can be swept without a rebuild.
fn gemm_min_m() -> u32 {
    rlx_ir::env::parse_or("RLX_METAL_CONV3D_MIN_M", 8)
}

pub(crate) fn encode_conv3d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    weight: usize,
    bias: Option<usize>,
    leaky_alpha: Option<f32>,
    concat_src: Option<(usize, u32)>,
    upsample: Option<[u32; 3]>,
    dst: usize,
    n: u32,
    c_in: u32,
    d: u32,
    h: u32,
    w: u32,
    c_out: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
    dd: u32,
    dh: u32,
    dw: u32,
    groups: u32,
    dt: crate::thunk::HalfFlag,
) {
    let a: [u32; 4] = [n, c_in, d, h];
    let b: [u32; 4] = [w, c_out, d_out, h_out];
    let c: [u32; 4] = [w_out, kd, kh, kw];
    let dparams: [u32; 4] = [sd, sh, sw, groups];
    let e: [u32; 4] = [pd, ph, pw, dd];
    // `f.z` tells the kernel whether buffer 9 holds a real bias. The buffer is
    // always bound — to arena offset 0 when there is none — rather than left
    // nil, so no kernel dereferences an unbound pointer.
    // `f.w` selects the store epilogue: 0 none, 1 LeakyReLU with `leaky_alpha`.
    let f: [u32; 4] = [
        dh,
        dw,
        u32::from(bias.is_some()),
        u32::from(leaky_alpha.is_some()),
    ];
    let alpha: f32 = leaky_alpha.unwrap_or(0.0);
    // With no concat the second source aliases the first and the split is the
    // full channel count, so the kernel's branch always takes the `src` side.
    let (src2, c_split) = concat_src.unwrap_or((src, c_in));
    // All ones when `src` is at the convolution's own resolution.
    let up: [u32; 4] = upsample.map_or([1, 1, 1, 0], |s| [s[0], s[1], s[2], 0]);
    // `RLX_METAL_CONV3D=naive` forces the scalar kernel. The two can then be
    // timed against each other inside one process: this machine's load moves
    // benchmarks by more than the difference being measured, so numbers from
    // two separate runs say nothing.
    let forced = rlx_ir::env::var("RLX_METAL_CONV3D").unwrap_or_default();
    // The implicit-GEMM kernels are the fast path. They assume ungrouped
    // convolution, and they only pay off once there is enough work to fill a
    // 32x32 tile — a 2^3 bottleneck volume has 8 output positions and would
    // waste three quarters of every tile.
    let gemm = groups <= 1
        && !forced.eq_ignore_ascii_case("naive")
        && (n * d_out * h_out * w_out) >= gemm_min_m()
        && c_out >= 8;
    // One input channel per K-tile, a larger filter than one tile's 32 taps
    // in 32-tap chunks. The general tiling (`RLX_METAL_CONV3D=gemm`) decodes
    // every K index: SynthSeg's 5^3 denoiser ran at 270 GFLOP/s on it,
    // 6-9x below a 3^3 filter here.
    let gemm_c = gemm && !forced.eq_ignore_ascii_case("gemm");
    // An f16 node's tensors are half (`AutoMixedPrecision::f16_conv3d`); the
    // `_h` kernels read and write half and accumulate in float.
    // `conv3d_gemm_c_h` tiles 64 positions, not 32 (see the kernel).
    let half = matches!(dt, crate::thunk::HalfFlag::F16);
    let bm64 = gemm_c && half;
    enc.set_compute_pipeline_state(match (gemm_c, gemm, half) {
        (true, _, false) => &k.conv3d_gemm_c,
        (true, _, true) => &k.conv3d_gemm_c_h,
        (false, true, false) => &k.conv3d_gemm,
        (false, true, true) => &k.conv3d_gemm_h,
        (false, false, false) => &k.conv3d,
        (false, false, true) => &k.conv3d_h,
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), weight as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, c.as_ptr() as *const _);
    enc.set_bytes(6, 16, dparams.as_ptr() as *const _);
    enc.set_bytes(7, 16, e.as_ptr() as *const _);
    enc.set_bytes(8, 16, f.as_ptr() as *const _);
    enc.set_buffer(9, Some(buffer), bias.unwrap_or(0) as u64);
    enc.set_bytes(10, 4, (&alpha) as *const f32 as *const _);
    enc.set_buffer(11, Some(buffer), src2 as u64);
    enc.set_bytes(12, 4, (&c_split) as *const u32 as *const _);
    enc.set_bytes(13, 16, up.as_ptr() as *const _);
    if gemm {
        // One threadgroup of 128 threads per (32 positions x 32 channels) tile.
        let tiles_m = ((n * d_out * h_out * w_out) as u64).div_ceil(if bm64 { 64 } else { 32 });
        let tiles_n = (c_out as u64).div_ceil(32);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: tiles_m * 128,
                height: tiles_n,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    // Grid: (w_out, h_out, n * c_out * d_out). Kernel decodes
    // d_o = z % d_out, then (n, c_out) from z / d_out.
    let grid = crate::mtl::MTLSize {
        width: w_out as u64,
        height: h_out as u64,
        depth: (n * c_out * d_out) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_out as u64),
        height: 8.min(h_out as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_conv_transpose3d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    weight: usize,
    dst: usize,
    n: u32,
    c_in: u32,
    d: u32,
    h: u32,
    w: u32,
    c_out: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
    dd: u32,
    dh: u32,
    dw: u32,
    groups: u32,
    dt: crate::thunk::HalfFlag,
) {
    let half = matches!(dt, crate::thunk::HalfFlag::F16);
    // Kernel 2 = stride 2, unpadded, ungrouped, no output padding: the GEMM.
    // `RLX_METAL_CONV_TRANSPOSE3D=gather` forces the general kernel.
    let k2s2 = [kd, kh, kw, sd, sh, sw] == [2; 6]
        && [pd, ph, pw] == [0; 3]
        && [dd, dh, dw] == [1; 3]
        && groups <= 1
        && [d_out, h_out, w_out] == [2 * d, 2 * h, 2 * w]
        && !rlx_ir::env::var("RLX_METAL_CONV_TRANSPOSE3D")
            .is_some_and(|v| v.eq_ignore_ascii_case("gather"));
    if k2s2 {
        let a: [u32; 4] = [n, c_in, d, h];
        let b: [u32; 4] = [w, c_out, 0, 0];
        enc.set_compute_pipeline_state(if half {
            &k.conv_transpose3d_k2s2_h
        } else {
            &k.conv_transpose3d_k2s2
        });
        enc.set_buffer(0, Some(buffer), src as u64);
        enc.set_buffer(1, Some(buffer), weight as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 16, a.as_ptr() as *const _);
        enc.set_bytes(4, 16, b.as_ptr() as *const _);
        let tiles_m = ((n * d * h * w) as u64).div_ceil(32);
        let tiles_n = ((c_out * 8) as u64).div_ceil(32);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: tiles_m * 128,
                height: tiles_n,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    let a: [u32; 4] = [n, c_in, d, h];
    let b: [u32; 4] = [w, c_out, d_out, h_out];
    let c: [u32; 4] = [w_out, kd, kh, kw];
    let dparams: [u32; 4] = [sd, sh, sw, groups];
    let e: [u32; 4] = [pd, ph, pw, dd];
    let f: [u32; 4] = [dh, dw, 0, 0];
    enc.set_compute_pipeline_state(if half {
        &k.conv_transpose3d_h
    } else {
        &k.conv_transpose3d
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), weight as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, c.as_ptr() as *const _);
    enc.set_bytes(6, 16, dparams.as_ptr() as *const _);
    enc.set_bytes(7, 16, e.as_ptr() as *const _);
    enc.set_bytes(8, 16, f.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w_out as u64,
        height: h_out as u64,
        depth: (n * c_out * d_out) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_out as u64),
        height: 8.min(h_out as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_pool2d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    kind: rlx_ir::op::ReduceOp,
) {
    use rlx_ir::op::ReduceOp;
    let kind_u: u32 = match kind {
        ReduceOp::Sum => 0,
        ReduceOp::Mean => 1,
        ReduceOp::Max => 2,
        ReduceOp::Min => 3,
        ReduceOp::Prod => 4,
    };
    let nchw: [u32; 4] = [n, c, h, w];
    let hw_out: [u32; 2] = [h_out, w_out];
    let khsw: [u32; 4] = [kh, kw, sh, sw];
    let pad: [u32; 2] = [ph, pw];
    enc.set_compute_pipeline_state(&k.pool2d);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(3, 8, hw_out.as_ptr() as *const _);
    enc.set_bytes(4, 16, khsw.as_ptr() as *const _);
    enc.set_bytes(5, 8, pad.as_ptr() as *const _);
    enc.set_bytes(6, 4, &kind_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: w_out as u64,
        height: h_out as u64,
        depth: (n * c) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_out as u64),
        height: 8.min(h_out as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Dispatch a 3-D pool. One thread per output element, with `n`, `c` and the
/// output depth folded into the grid's z so the dispatch stays 3-D.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pool3d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    n: u32,
    c: u32,
    d: u32,
    h: u32,
    w: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
    kind: rlx_ir::op::ReduceOp,
) {
    use rlx_ir::op::ReduceOp;
    let kind_u: u32 = match kind {
        ReduceOp::Sum => 0,
        ReduceOp::Mean => 1,
        ReduceOp::Max => 2,
        ReduceOp::Min => 3,
        ReduceOp::Prod => 4,
    };
    let ncdh: [u32; 4] = [n, c, d, h];
    let w_dhw_out: [u32; 4] = [w, d_out, h_out, w_out];
    let kdhw_sd: [u32; 4] = [kd, kh, kw, sd];
    let shw_pd: [u32; 4] = [sh, sw, pd, ph];
    let pw_kind: [u32; 2] = [pw, kind_u];
    enc.set_compute_pipeline_state(&k.pool3d);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 16, ncdh.as_ptr() as *const _);
    enc.set_bytes(3, 16, w_dhw_out.as_ptr() as *const _);
    enc.set_bytes(4, 16, kdhw_sd.as_ptr() as *const _);
    enc.set_bytes(5, 16, shw_pd.as_ptr() as *const _);
    enc.set_bytes(6, 8, pw_kind.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w_out as u64,
        height: h_out as u64,
        depth: (n * c * d_out) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_out as u64),
        height: 8.min(h_out as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_maxpool2d_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dx: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
) {
    let p0: [u32; 4] = [n, c, h, w];
    let p1: [u32; 4] = [h_out, w_out, kh, kw];
    let p2: [u32; 4] = [sh, sw, ph, pw];
    enc.set_compute_pipeline_state(&k.maxpool2d_backward);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 16, p0.as_ptr() as *const _);
    enc.set_bytes(4, 16, p1.as_ptr() as *const _);
    enc.set_bytes(5, 16, p2.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w as u64,
        height: h as u64,
        depth: (n * c) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w as u64),
        height: 8.min(h as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_maxpool3d_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dx: usize,
    n: u32,
    c: u32,
    d: u32,
    h: u32,
    w: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
) {
    let p0: [u32; 4] = [n, c, d, h];
    let p1: [u32; 4] = [w, d_out, h_out, w_out];
    let p2: [u32; 4] = [kd, kh, kw, sd];
    let p3: [u32; 4] = [sh, sw, pd, ph];
    enc.set_compute_pipeline_state(&k.maxpool3d_backward);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 16, p0.as_ptr() as *const _);
    enc.set_bytes(4, 16, p1.as_ptr() as *const _);
    enc.set_bytes(5, 16, p2.as_ptr() as *const _);
    enc.set_bytes(6, 16, p3.as_ptr() as *const _);
    enc.set_bytes(7, 4, (&pw as *const u32) as *const _);
    let total = (n * c * d * h * w) as u64;
    let grid = crate::mtl::MTLSize {
        width: total.max(1),
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(total.max(1)),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv3d_backward_input(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    w: usize,
    dx: usize,
    n: u32,
    c_in: u32,
    d: u32,
    h: u32,
    w_in: u32,
    c_out: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
    dd: u32,
    dh: u32,
    dw: u32,
    groups: u32,
) {
    let a: [u32; 4] = [n, c_in, d, h];
    let b: [u32; 4] = [w_in, c_out, d_out, h_out];
    let cc: [u32; 4] = [w_out, kd, kh, kw];
    let dd_p: [u32; 4] = [sd, sh, sw, pd];
    let e: [u32; 4] = [ph, pw, dd, dh];
    let f: [u32; 2] = [dw, groups];
    enc.set_compute_pipeline_state(&k.conv3d_backward_input);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), w as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, cc.as_ptr() as *const _);
    enc.set_bytes(6, 16, dd_p.as_ptr() as *const _);
    enc.set_bytes(7, 16, e.as_ptr() as *const _);
    enc.set_bytes(8, 8, f.as_ptr() as *const _);
    let total = (n * c_in * d * h * w_in) as u64;
    let grid = crate::mtl::MTLSize {
        width: total.max(1),
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(total.max(1)),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv3d_backward_weight(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dw: usize,
    n: u32,
    c_in: u32,
    d: u32,
    h: u32,
    w: u32,
    c_out: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
    dd: u32,
    dh: u32,
    dw_dil: u32,
    groups: u32,
) {
    let a: [u32; 4] = [n, c_in, d, h];
    let b: [u32; 4] = [w, c_out, d_out, h_out];
    let cc: [u32; 4] = [w_out, kd, kh, kw];
    let dd_p: [u32; 4] = [sd, sh, sw, pd];
    let e: [u32; 4] = [ph, pw, dd, dh];
    let f: [u32; 2] = [dw_dil, groups];
    enc.set_compute_pipeline_state(&k.conv3d_backward_weight);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dw as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, cc.as_ptr() as *const _);
    enc.set_bytes(6, 16, dd_p.as_ptr() as *const _);
    enc.set_bytes(7, 16, e.as_ptr() as *const _);
    enc.set_bytes(8, 8, f.as_ptr() as *const _);
    let c_in_per_g = c_in / groups.max(1);
    let total = (c_out * c_in_per_g * kd * kh * kw) as u64;
    let grid = crate::mtl::MTLSize {
        width: total.max(1),
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(total.max(1)),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv2d_backward_input(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    w: usize,
    dx: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w_in: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw: u32,
    groups: u32,
) {
    let a: [u32; 4] = [n, c_in, h, w_in];
    let b: [u32; 4] = [c_out, h_out, w_out, kh];
    let cc: [u32; 4] = [kw, sh, sw, ph];
    let d: [u32; 4] = [pw, dh, dw, groups];
    enc.set_compute_pipeline_state(&k.conv2d_backward_input);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), w as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, cc.as_ptr() as *const _);
    enc.set_bytes(6, 16, d.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w_in as u64,
        height: h as u64,
        depth: (n * c_in) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_in as u64),
        height: 8.min(h as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv2d_backward_weight(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dw: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw_dil: u32,
    groups: u32,
) {
    let a: [u32; 4] = [n, c_in, h, w];
    let b: [u32; 4] = [c_out, h_out, w_out, kh];
    let cc: [u32; 4] = [kw, sh, sw, ph];
    let d: [u32; 4] = [pw, dh, dw_dil, groups];
    let c_in_per_g = c_in / groups;
    enc.set_compute_pipeline_state(&k.conv2d_backward_weight);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dw as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, cc.as_ptr() as *const _);
    enc.set_bytes(6, 16, d.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: kw as u64,
        height: kh as u64,
        depth: (c_out * c_in_per_g) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: kw as u64,
        height: kh as u64,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

// Two-pass batch-parallel conv2d weight-grad. `part_off` is the conv-bwd
// scratch slot, sized (by conv_bwd_scratch_bytes) to hold N*C_out*c_in_per_g*
// kh*kw f32 partials. Pass 1 fills it (one thread per per-sample weight elem),
// pass 2 reduces over N. Both run in the same serial encoder, so pass 2 sees
// pass 1's writes with no explicit barrier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv2d_backward_weight_2pass(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    part_off: usize,
    x: usize,
    dy: usize,
    dw: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw_dil: u32,
    groups: u32,
) {
    let a: [u32; 4] = [n, c_in, h, w];
    let b: [u32; 4] = [c_out, h_out, w_out, kh];
    let cc: [u32; 4] = [kw, sh, sw, ph];
    let d: [u32; 4] = [pw, dh, dw_dil, groups];
    let c_in_per_g = c_in / groups;
    let wsz = c_in_per_g * kh * kw; // per-(n,co) slab
    let wslab = c_out * wsz; // per-sample slab

    // Pass 1: per-sample partials → scratch.
    enc.set_compute_pipeline_state(&k.conv2d_backward_weight_partial);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), part_off as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, cc.as_ptr() as *const _);
    enc.set_bytes(6, 16, d.as_ptr() as *const _);
    let grid1 = crate::mtl::MTLSize {
        width: wsz as u64,
        height: c_out as u64,
        depth: n as u64,
    };
    let tgw = 8.min(wsz as u64).max(1);
    let tg1 = crate::mtl::MTLSize {
        width: tgw,
        height: 8.min(c_out as u64).max(1),
        depth: 1,
    };
    enc.dispatch_threads(grid1, tg1);

    // Pass 2: reduce partials over the batch → dw.
    let dims: [u32; 2] = [n, wslab];
    enc.set_compute_pipeline_state(&k.conv2d_backward_weight_reduce);
    enc.set_buffer(0, Some(buffer), part_off as u64);
    enc.set_buffer(1, Some(buffer), dw as u64);
    enc.set_bytes(2, 8, dims.as_ptr() as *const _);
    let grid2 = crate::mtl::MTLSize {
        width: wslab as u64,
        height: 1,
        depth: 1,
    };
    let tg2 = crate::mtl::MTLSize {
        width: 64.min(wslab as u64).max(1),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid2, tg2);
}

pub(crate) fn encode_gather_axis(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    table: usize,
    idx: usize,
    dst: usize,
    outer: u32,
    axis_dim: u32,
    num_idx: u32,
    trailing: u32,
) {
    enc.set_compute_pipeline_state(&k.gather_axis);
    enc.set_buffer(0, Some(buffer), table as u64);
    enc.set_buffer(1, Some(buffer), idx as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &outer as *const u32 as *const _);
    enc.set_bytes(4, 4, &axis_dim as *const u32 as *const _);
    enc.set_bytes(5, 4, &num_idx as *const u32 as *const _);
    enc.set_bytes(6, 4, &trailing as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: trailing as u64,
        height: num_idx as u64,
        depth: outer as u64,
    };
    // Apple simdgroups are 32 lanes. The previous 8×8 threadgroup left
    // 75% of each simdgroup idle when the gather had a single row
    // (num_idx == 1, the embedding-lookup hot path). Pick the largest
    // axis as the threadgroup-x dimension and pack to 32 — keeps the
    // 2-D case fast for general gathers while making the embed lookup
    // ~4× more parallel per simdgroup.
    let tg_x = 32.min(trailing as u64).max(1);
    let tg_y = (32 / tg_x).clamp(1, num_idx as u64).max(1);
    let tg = crate::mtl::MTLSize {
        width: tg_x,
        height: tg_y,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// The same transpose in fewer axes: merge adjacent destination axes whose
/// source strides are contiguous (axis `i`'s stride is exactly the length of
/// axis `i+1` times its stride), and drop axes of length 1.
///
/// The rank matters to the encoder, not to the arithmetic: attention's
/// `[keys, kv, hd] -> [kv, hd, keys]` is `(out_dims [kv, hd, keys],
/// in_strides [hd, 1, kv*hd])`, whose first two destination axes read one
/// contiguous `kv*hd` run — merged, that is the rank-2 swap
/// `transpose_2d_tiled_f32` does with a coalesced 32×32 tile instead of
/// `transpose_nd`'s one strided element per thread.
pub(crate) fn collapse_transpose_axes(
    out_dims: &[u32],
    in_strides: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let mut axes: Vec<(u32, u32)> = out_dims
        .iter()
        .copied()
        .zip(in_strides.iter().copied())
        .filter(|&(d, _)| d != 1)
        .collect();
    let mut i = 0;
    while i + 1 < axes.len() {
        let (d0, s0) = axes[i];
        let (d1, s1) = axes[i + 1];
        let merged = d0 as u64 * d1 as u64;
        if s0 as u64 == d1 as u64 * s1 as u64 && merged <= u32::MAX as u64 {
            axes[i] = (merged as u32, s1);
            axes.remove(i + 1);
            i = i.saturating_sub(1);
        } else {
            i += 1;
        }
    }
    axes.into_iter().unzip()
}

/// Swap of the last two axes with dense leading batch dims → `(batch, rows, cols)`.
pub(crate) fn detect_last2_batched_swap(
    out_dims: &[u32],
    in_strides: &[u32],
) -> Option<(u32, u32, u32)> {
    let rank = out_dims.len();
    if rank < 3 || in_strides.len() < rank {
        return None;
    }
    let rows = out_dims[rank - 1];
    let cols = out_dims[rank - 2];
    if in_strides[rank - 2] != 1 || in_strides[rank - 1] != cols {
        return None;
    }
    let mut tail = cols.saturating_mul(rows);
    if rank >= 3 && in_strides[rank - 3] != tail {
        return None;
    }
    for i in (0..rank.saturating_sub(3)).rev() {
        let expected = tail.saturating_mul(out_dims[i + 1].max(1));
        if in_strides[i] != expected {
            return None;
        }
        tail = expected;
    }
    let mut batch_u64 = 1u64;
    for &d in &out_dims[..rank - 2] {
        batch_u64 = batch_u64.saturating_mul(d.max(1) as u64);
    }
    if batch_u64 == 0 || batch_u64 > u32::MAX as u64 {
        return None;
    }
    Some((batch_u64 as u32, rows, cols))
}

/// `[B, A, C, D] → [B, C, A, D]` (perm `[0, 2, 1, 3]`).
pub(crate) fn detect_swap12_batched_trailing(
    out_dims: &[u32],
    in_strides: &[u32],
) -> Option<(u32, u32, u32, u32)> {
    if out_dims.len() != 4 || in_strides.len() != 4 {
        return None;
    }
    let batch = out_dims[0];
    let rows = out_dims[1];
    let cols = out_dims[2];
    let trail = out_dims[3];
    if batch == 0 || rows == 0 || cols == 0 || trail == 0 {
        return None;
    }
    if in_strides[3] != 1 {
        return None;
    }
    if in_strides[1] != trail {
        return None;
    }
    if in_strides[2] != rows.saturating_mul(trail) {
        return None;
    }
    if in_strides[0] != cols.saturating_mul(rows).saturating_mul(trail) {
        return None;
    }
    Some((batch, rows, cols, trail))
}

pub(crate) fn encode_transpose_swap12_batched_trailing(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    batch: u32,
    rows: u32,
    cols: u32,
    trail: u32,
) {
    let use_tiled = rows >= 32 && cols >= 32;
    let depth = (batch as u64).saturating_mul(trail as u64);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &batch as *const u32 as *const _);
    enc.set_bytes(3, 4, &rows as *const u32 as *const _);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    enc.set_bytes(5, 4, &trail as *const u32 as *const _);
    // A contiguous trailing run of >= 4 floats: copy in output order.
    if trail >= 4 && !rlx_ir::env::flag("RLX_METAL_TRANSPOSE_TRAIL_3D") {
        enc.set_compute_pipeline_state(&k.transpose_swap12_trail_rows_f32);
        let total = (batch as u64) * (rows as u64) * (cols as u64) * (trail as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: total,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256.min(total),
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if use_tiled {
        enc.set_compute_pipeline_state(&k.transpose_swap12_batched_trail_tiled_f32);
        let tg = crate::mtl::MTLSize {
            width: 32,
            height: 8,
            depth: 1,
        };
        let groups = crate::mtl::MTLSize {
            width: (rows as u64).div_ceil(32),
            height: (cols as u64).div_ceil(32),
            depth,
        };
        enc.dispatch_thread_groups(groups, tg);
        return;
    }
    enc.set_compute_pipeline_state(&k.transpose_swap12_batched_trail_f32);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: cols as u64,
            depth,
        },
        crate::mtl::MTLSize {
            width: 16.min(rows as u64),
            height: 16.min(cols as u64),
            depth: 1,
        },
    );
}

pub(crate) fn metal_host_slices_enabled() -> bool {
    matches!(
        rlx_ir::env::var("RLX_METAL_HOST_SLICE").as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// CPU unified-memory fallbacks for copy / elem / activation (debug only).
/// Default is GPU arena-base + u64 byte offsets (Task #50, >4 GiB arenas).
pub(crate) fn metal_host_fallback_enabled() -> bool {
    metal_host_slices_enabled() || rlx_ir::env::flag("RLX_METAL_HOST_FALLBACK")
}

/// Task #50: activations past 4 GiB need arena-base + u64 byte offsets.
pub(crate) const ARENA_LARGE_OFF: usize = 1usize << 32;

#[inline]
pub(crate) fn arena_off_large(off: usize) -> bool {
    use crate::thunk::{is_weight_off, raw_off};
    !is_weight_off(off) && raw_off(off) >= ARENA_LARGE_OFF
}

pub(crate) fn encode_transpose_2d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    rows: u32,
    cols: u32,
) {
    let use_tiled = rows >= 32 && cols >= 32;
    enc.set_compute_pipeline_state(if use_tiled {
        &k.transpose_2d_tiled_f32
    } else {
        &k.transpose_2d_f32
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &rows as *const u32 as *const _);
    enc.set_bytes(3, 4, &cols as *const u32 as *const _);
    if use_tiled {
        // 32x32 tile, threadgroup (32,8).
        let tg = crate::mtl::MTLSize {
            width: 32,
            height: 8,
            depth: 1,
        };
        let groups = crate::mtl::MTLSize {
            width: (rows as u64).div_ceil(32),
            height: (cols as u64).div_ceil(32),
            depth: 1,
        };
        enc.dispatch_thread_groups(groups, tg);
    } else {
        let tg_w = k.transpose_2d_f32.thread_execution_width().min(cols as u64);
        let tg_h = (256 / tg_w.max(1)).min(rows as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: rows as u64,
                height: cols as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: tg_h,
                depth: 1,
            },
        );
    }
}

pub(crate) fn encode_transpose_last2_batched(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let use_tiled = rows >= 32 && cols >= 32;
    enc.set_compute_pipeline_state(if use_tiled {
        &k.transpose_last2_batched_tiled_f32
    } else {
        &k.transpose_last2_batched_f32
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &batch as *const u32 as *const _);
    enc.set_bytes(3, 4, &rows as *const u32 as *const _);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    if use_tiled {
        let tg = crate::mtl::MTLSize {
            width: 32,
            height: 8,
            depth: 1,
        };
        let groups = crate::mtl::MTLSize {
            width: (rows as u64).div_ceil(32),
            height: (cols as u64).div_ceil(32),
            depth: batch as u64,
        };
        enc.dispatch_thread_groups(groups, tg);
    } else {
        let tg_w = k
            .transpose_last2_batched_f32
            .thread_execution_width()
            .min(rows as u64);
        let tg_h = (256 / tg_w.max(1)).min(cols as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: rows as u64,
                height: cols as u64,
                depth: batch as u64,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: tg_h,
                depth: 1,
            },
        );
    }
}

pub(crate) fn encode_transpose(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    total: u32,
    out_dims: &[u32],
    in_strides: &[u32],
    half: bool,
) {
    let rank = out_dims.len() as u32;
    // Pack [out_dims..., in_strides...] into a single inline meta buffer.
    let mut meta: Vec<u32> = Vec::with_capacity(2 * out_dims.len());
    meta.extend_from_slice(out_dims);
    meta.extend_from_slice(in_strides);
    enc.set_compute_pipeline_state(if half {
        &k.transpose_nd_h
    } else {
        &k.transpose_nd
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &rank as *const u32 as *const _);
    enc.set_bytes(3, 4, &total as *const u32 as *const _);
    enc.set_bytes(4, (meta.len() * 4) as u64, meta.as_ptr() as *const _);
    let tg_w = k.transpose_nd.thread_execution_width().min(total as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: total as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

/// N-D transpose whose innermost destination axis reads contiguous memory:
/// one thread per float4 of the destination, both sides coalesced.
///
/// Caller gates it: 16-byte-aligned `src`/`dst`, `in_strides[last] == 1`, a
/// last axis of at least 16 floats and a multiple of 4, and every outer source
/// stride a multiple of 4 (so a float4 load is aligned and no float4 straddles
/// two source rows).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_transpose_contig_inner4(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    total: u32,
    out_dims: &[u32],
    in_strides: &[u32],
) {
    let rank = out_dims.len() as u32;
    let dlast = *out_dims.last().expect("transpose rank >= 1");
    let mut meta: Vec<u32> = Vec::with_capacity(2 * out_dims.len());
    meta.extend_from_slice(out_dims);
    meta.extend_from_slice(in_strides);
    enc.set_compute_pipeline_state(&k.transpose_nd_contig_inner4_f32);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &rank as *const u32 as *const _);
    enc.set_bytes(3, 4, &total as *const u32 as *const _);
    enc.set_bytes(4, (meta.len() * 4) as u64, meta.as_ptr() as *const _);
    enc.set_bytes(5, 4, &dlast as *const u32 as *const _);
    let n4 = (total / 4) as u64;
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: n4,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256.min(n4).max(1),
            height: 1,
            depth: 1,
        },
    );
}

/// Whether [`encode_transpose_contig_inner4`] covers this transpose: the
/// innermost destination axis reads contiguous memory as a whole number of
/// float4s, and every float4 start it touches is 16-byte aligned (an outer
/// source stride that is not a multiple of 4 would put a float4 load on an
/// unaligned address). Also requires the unscaled extent, since the kernel
/// derives each row from the full element count.
pub(crate) fn transpose_contig_inner4_ok(
    src: usize,
    dst: usize,
    total: u32,
    total_full: u32,
    out_dims: &[u32],
    in_strides: &[u32],
) -> bool {
    if total != total_full
        || out_dims.len() != in_strides.len()
        || out_dims.is_empty()
        || !src.is_multiple_of(16)
        || !dst.is_multiple_of(16)
        || !total.is_multiple_of(4)
    {
        return false;
    }
    let Some(&dlast) = out_dims.last() else {
        return false;
    };
    dlast >= 16
        && dlast.is_multiple_of(4)
        && in_strides.last() == Some(&1)
        && in_strides[..in_strides.len() - 1]
            .iter()
            .all(|s| s % 4 == 0)
}

pub(crate) fn encode_elementwise_region(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    len: u32,
    num_inputs: u32,
    num_steps: u32,
    dst: usize,
    input_offs: &[u32; 16],
    chain: &[u32; 128],
    scalar_input_mask: u32,
    input_modulus: &[u32; 16],
    prologue: u32,
    out_n: u32,
    out_c: u32,
    out_h: u32,
    out_w: u32,
    prologue_input: u32,
) {
    enc.set_compute_pipeline_state(&k.elementwise_region);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<u32>() as u64,
        &len as *const u32 as *const _,
    );
    enc.set_bytes(
        2,
        std::mem::size_of::<u32>() as u64,
        &num_inputs as *const u32 as *const _,
    );
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &num_steps as *const u32 as *const _,
    );
    let dst_u32 = (dst / 4) as u32;
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &dst_u32 as *const u32 as *const _,
    );
    enc.set_bytes(
        5,
        (input_offs.len() * 4) as u64,
        input_offs.as_ptr() as *const _,
    );
    enc.set_bytes(6, (chain.len() * 4) as u64, chain.as_ptr() as *const _);
    enc.set_bytes(
        7,
        std::mem::size_of::<u32>() as u64,
        &scalar_input_mask as *const u32 as *const _,
    );
    enc.set_bytes(
        8,
        (input_modulus.len() * 4) as u64,
        input_modulus.as_ptr() as *const _,
    );
    enc.set_bytes(
        9,
        std::mem::size_of::<u32>() as u64,
        &prologue as *const u32 as *const _,
    );
    enc.set_bytes(
        10,
        std::mem::size_of::<u32>() as u64,
        &out_n as *const u32 as *const _,
    );
    enc.set_bytes(
        11,
        std::mem::size_of::<u32>() as u64,
        &out_c as *const u32 as *const _,
    );
    enc.set_bytes(
        12,
        std::mem::size_of::<u32>() as u64,
        &out_h as *const u32 as *const _,
    );
    enc.set_bytes(
        13,
        std::mem::size_of::<u32>() as u64,
        &out_w as *const u32 as *const _,
    );
    enc.set_bytes(
        14,
        std::mem::size_of::<u32>() as u64,
        &prologue_input as *const u32 as *const _,
    );
    if prologue != 0 && out_h > 0 && out_w > 0 {
        let grid = crate::mtl::MTLSize {
            width: out_w as u64,
            height: out_h as u64,
            depth: (out_n as u64) * (out_c as u64),
        };
        let tg = crate::mtl::MTLSize {
            width: 8.min(out_w as u64),
            height: 8.min(out_h as u64),
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    } else {
        let tg_w = k
            .elementwise_region
            .thread_execution_width()
            .min(len as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
    }
}

pub(crate) fn encode_batch_elementwise_region(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    slice_len: u32,
    num_batch: u32,
    num_steps: u32,
    base_dst: usize,
    slice_elems: u32,
    batch_input_offs: &[u32; 64],
    chain: &[u32; 128],
    scalar_input_mask: u32,
    input_modulus: &[u32; 16],
) {
    enc.set_compute_pipeline_state(&k.batch_elementwise_region);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<u32>() as u64,
        &slice_len as *const u32 as *const _,
    );
    enc.set_bytes(
        2,
        std::mem::size_of::<u32>() as u64,
        &num_batch as *const u32 as *const _,
    );
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &num_steps as *const u32 as *const _,
    );
    let base_dst_u32 = (base_dst / 4) as u32;
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &base_dst_u32 as *const u32 as *const _,
    );
    enc.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        &slice_elems as *const u32 as *const _,
    );
    enc.set_bytes(
        6,
        (batch_input_offs.len() * 4) as u64,
        batch_input_offs.as_ptr() as *const _,
    );
    enc.set_bytes(7, (chain.len() * 4) as u64, chain.as_ptr() as *const _);
    enc.set_bytes(
        8,
        std::mem::size_of::<u32>() as u64,
        &scalar_input_mask as *const u32 as *const _,
    );
    enc.set_bytes(
        9,
        (input_modulus.len() * 4) as u64,
        input_modulus.as_ptr() as *const _,
    );
    let tg_w = k
        .batch_elementwise_region
        .thread_execution_width()
        .min(slice_len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: slice_len as u64,
            height: 1,
            depth: num_batch as u64,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_scatter_add(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    updates: usize,
    indices: usize,
    dst: usize,
    num_updates: u32,
    out_dim: u32,
    trailing: u32,
) {
    // Phase 0: zero the output buffer (out_dim * trailing u32 atomics).
    let out_total = out_dim * trailing;
    enc.set_compute_pipeline_state(&k.scatter_add_zero);
    enc.set_buffer(0, Some(buffer), dst as u64);
    enc.set_bytes(1, 4, &out_total as *const u32 as *const _);
    let tg_w0 = k
        .scatter_add_zero
        .thread_execution_width()
        .min(out_total as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: out_total as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w0,
            height: 1,
            depth: 1,
        },
    );

    // Phase 1: atomic accumulate.
    enc.set_compute_pipeline_state(&k.scatter_add_accumulate);
    enc.set_buffer(0, Some(buffer), updates as u64);
    enc.set_buffer(1, Some(buffer), indices as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &trailing as *const u32 as *const _);
    enc.set_bytes(4, 4, &num_updates as *const u32 as *const _);
    enc.set_bytes(5, 4, &out_dim as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: trailing as u64,
        height: num_updates as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(trailing as u64),
        height: 8.min(num_updates as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_grouped_matmul(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    input: usize,
    weight: usize,
    expert_idx: usize,
    dst: usize,
    m: u32,
    k_dim: u32,
    n: u32,
    num_experts: u32,
    // `weight` is `[E, N, K]` with a folded-away transpose. Only ever true on
    // the `m <= 4` path, which the compiler enforces — the prefill kernel below
    // has no transposed variant and would read the bank in the wrong layout.
    w_transposed: bool,
) {
    // Decode (small m) has too little column parallelism for the one-thread-per-
    // output kernel; route it to the K-split GEMV instead. Prefill keeps the
    // simple kernel, where m*n threads is already plenty.
    assert!(
        !w_transposed || m <= 4,
        "rlx-metal: grouped matmul with a folded bank transpose reached the \
         prefill kernel (m = {m}), which reads `[E, K, N]`"
    );
    if m <= 4 {
        // The `_bt` variant swaps the threadgroup axes so its lanes span `k`,
        // which is the contiguous axis of `[E, N, K]` — same coalescing, other
        // layout. See the kernel for why the mapping has to move with it.
        enc.set_compute_pipeline_state(if w_transposed {
            &k.grouped_gemv_splitk_bt
        } else {
            &k.grouped_gemv_splitk
        });
        enc.set_buffer(0, Some(buffer), input as u64);
        enc.set_buffer(1, Some(buffer), weight as u64);
        enc.set_buffer(2, Some(buffer), expert_idx as u64);
        enc.set_buffer(3, Some(buffer), dst as u64);
        enc.set_bytes(4, 4, &k_dim as *const u32 as *const _);
        enc.set_bytes(5, 4, &n as *const u32 as *const _);
        enc.set_bytes(6, 4, &num_experts as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: n.div_ceil(32) as u64,
                height: m as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 32,
                height: 32,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.grouped_matmul);
    enc.set_buffer(0, Some(buffer), input as u64);
    enc.set_buffer(1, Some(buffer), weight as u64);
    enc.set_buffer(2, Some(buffer), expert_idx as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(4, 4, &m as *const u32 as *const _);
    enc.set_bytes(5, 4, &k_dim as *const u32 as *const _);
    enc.set_bytes(6, 4, &n as *const u32 as *const _);
    enc.set_bytes(7, 4, &num_experts as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n as u64,
        height: m as u64,
        depth: 1,
    };
    // Size the threadgroup off the pipeline instead of a fixed 8x8. MoE *decode*
    // runs this with m == 1, where 8x8 degenerates to an 8-thread threadgroup —
    // Metal issues in SIMD groups of 32, so 24 of every 32 lanes idled, on 368
    // dispatches per token. Putting the execution width along `n` (contiguous, so
    // the weight reads stay coalesced) and filling the rest with rows keeps every
    // lane busy for both decode (m=1) and prefill (m=seq).
    let ew = k.grouped_matmul.thread_execution_width().max(1);
    let max_t = k.grouped_matmul.max_total_threads_per_threadgroup().max(1);
    // Execution-width along `n` (contiguous, so weight reads stay coalesced) and
    // fill the rest with rows. Tried instead making this wide-and-shallow (one row
    // per threadgroup) so each threadgroup streams a single expert slab: MEASURED
    // WORSE for prefill, 146 -> 127 tok/s. Too few, too large threadgroups costs
    // more scheduling flexibility than the cache locality wins.
    let tg_w = ew.min(n as u64).max(1);
    let tg_h = (max_t / tg_w).min(m as u64).max(1);
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: tg_h,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Split-axis argmax split count for `TopK { k: 1, axis_dim >= 4096 }`, default 16
/// (opt-out `RLX_METAL_ARGMAX_SPLIT=0`).
pub(crate) fn topk_argmax_split_ok(outer: u32, axis_dim: u32, k_val: u32) -> u32 {
    if k_val == 1
        && axis_dim >= 4096
        && (outer as u64 * 16 * 2) <= 524_288
        && rlx_ir::env::var("RLX_METAL_ARGMAX_SPLIT").as_deref() != Some("0")
    {
        16
    } else {
        0
    }
}

pub(crate) fn topk_small_k_split_ok(outer: u32, axis_dim: u32, k_val: u32) -> u32 {
    if (2..=16).contains(&k_val)
        && axis_dim >= 4096
        && (outer as u64 * 32 * k_val as u64 * 2) <= 524_288
        && rlx_ir::env::var("RLX_METAL_TOPK_SPLIT").as_deref() != Some("0")
    {
        32
    } else {
        0
    }
}

pub(crate) fn encode_topk(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    outer: u32,
    axis_dim: u32,
    k_val: u32,
) {
    let splits = topk_argmax_split_ok(outer, axis_dim, k_val);
    if splits > 0
        && let Ok(scr) = k.q8_split_scratch()
    {
        enc.memory_barrier_buffers();
        let s_u = src as u64;
        let d_u = dst as u64;
        enc.set_compute_pipeline_state(&k.argmax_split_f32);
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_bytes(1, 8, &s_u as *const u64 as *const _);
        enc.set_buffer(2, Some(scr), 0);
        enc.set_bytes(3, 4, &axis_dim as *const u32 as *const _);
        enc.set_bytes(4, 4, &splits as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: splits as u64,
                height: outer as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        enc.set_compute_pipeline_state(&k.argmax_reduce_f32);
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_buffer(1, Some(scr), 0);
        enc.set_bytes(2, 8, &d_u as *const u64 as *const _);
        enc.set_bytes(3, 4, &splits as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: outer as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        return;
    }
    let k_splits = topk_small_k_split_ok(outer, axis_dim, k_val);
    if k_splits > 0
        && let Ok(scr) = k.q8_split_scratch()
    {
        enc.memory_barrier_buffers();
        let s_u = src as u64;
        let d_u = dst as u64;
        enc.set_compute_pipeline_state(&k.topk_small_k_split_f32);
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_bytes(1, 8, &s_u as *const u64 as *const _);
        enc.set_buffer(2, Some(scr), 0);
        enc.set_bytes(3, 4, &axis_dim as *const u32 as *const _);
        enc.set_bytes(4, 4, &k_splits as *const u32 as *const _);
        enc.set_bytes(5, 4, &k_val as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: k_splits as u64,
                height: outer as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        enc.set_compute_pipeline_state(&k.topk_small_k_reduce_f32);
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_buffer(1, Some(scr), 0);
        enc.set_bytes(2, 8, &d_u as *const u64 as *const _);
        enc.set_bytes(3, 4, &k_splits as *const u32 as *const _);
        enc.set_bytes(4, 4, &k_val as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: outer as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        enc.memory_barrier_buffers();
        return;
    }
    enc.set_compute_pipeline_state(&k.topk_lastax);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &axis_dim as *const u32 as *const _);
    enc.set_bytes(3, 4, &k_val as *const u32 as *const _);
    // One 256-thread group per row (the kernel reduces in threadgroup memory
    // sized for 256).
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: outer as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

/// Whether a `Reduce` thunk runs the threadgroup (`reduce_axes_simd_f32`)
/// kernel rather than the serial `reduce_axes` one. Shared by the per-op
/// encoder and the ICB arm so the two record the same kernel for a shape.
pub(crate) fn reduce_uses_simd(
    op: rlx_ir::op::ReduceOp,
    reduced: u32,
    inner: u32,
    outer: u32,
) -> bool {
    use rlx_ir::op::ReduceOp;
    matches!(
        op,
        ReduceOp::Sum | ReduceOp::Mean | ReduceOp::Max | ReduceOp::Min
    ) && reduced >= 32
        && (inner == 1 || (inner as u64 * outer as u64) <= reduced as u64 * 4)
        && !rlx_ir::env::flag("RLX_METAL_REDUCE_SIMD_DISABLE")
}

pub(crate) fn encode_reduce_axes(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    outer: u32,
    reduced: u32,
    inner: u32,
    op: rlx_ir::op::ReduceOp,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    use rlx_ir::op::ReduceOp;
    let op_kind: u32 = match op {
        ReduceOp::Sum => 0,
        ReduceOp::Mean => 1,
        ReduceOp::Max => 2,
        ReduceOp::Min => 3,
        ReduceOp::Prod => 4,
    };
    // Threadgroup reduction (8 simdgroups per output, Sum/Mean/Max/Min) when
    // the reduced axis is long enough to pay for it, and either a contiguous
    // row (softmax's max/sum over the keys: `inner == 1`) or so few outputs
    // that one group each beats the serial walk. On by default;
    // `RLX_METAL_REDUCE_SIMD_DISABLE=1` keeps the serial kernel for bisecting.
    let use_simd = matches!(dt, HalfFlag::F32) && reduce_uses_simd(op, reduced, inner, outer);
    if use_simd {
        enc.set_compute_pipeline_state(&k.reduce_axes_simd_f32);
        enc.set_buffer(0, Some(buffer), src as u64);
        enc.set_buffer(1, Some(buffer), dst as u64);
        enc.set_bytes(2, 4, &reduced as *const u32 as *const _);
        enc.set_bytes(3, 4, &inner as *const u32 as *const _);
        enc.set_bytes(4, 4, &op_kind as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: inner as u64 * outer as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    let pipeline = match dt {
        HalfFlag::F32 => &k.reduce_axes,
        HalfFlag::F16 => &k.reduce_axes_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &reduced as *const u32 as *const _);
    enc.set_bytes(3, 4, &inner as *const u32 as *const _);
    enc.set_bytes(4, 4, &op_kind as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: inner as u64,
        height: outer as u64,
        depth: 1,
    };
    // `outer == 1` (one row: a full/last-axis reduction) has nothing for the y
    // dimension to cover, so a square 16×16 group would leave 15/16 of every
    // row's threads idle. Stretch the group along the only axis there is.
    let tg = if outer == 1 {
        crate::mtl::MTLSize {
            width: 256.min(inner as u64).max(1),
            height: 1,
            depth: 1,
        }
    } else {
        crate::mtl::MTLSize {
            width: 16.min(inner as u64),
            height: 16.min(outer as u64),
            depth: 1,
        }
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_compare(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    op: rlx_ir::op::CmpOp,
    lhs_scalar: bool,
    rhs_scalar: bool,
) {
    use rlx_ir::op::CmpOp;
    let op_kind: u32 = match op {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    };
    let bcast = lhs_scalar || rhs_scalar;
    let pipeline = if bcast {
        &k.elem_compare_bcast
    } else {
        &k.elem_compare
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), lhs as u64);
    enc.set_buffer(1, Some(buffer), rhs as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    enc.set_bytes(4, 4, &op_kind as *const u32 as *const _);
    if bcast {
        let flags: u32 = u32::from(lhs_scalar) | (u32::from(rhs_scalar) << 1);
        enc.set_bytes(5, 4, &flags as *const u32 as *const _);
    }
    let tg_w = pipeline.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_where(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    cond: usize,
    on_true: usize,
    on_false: usize,
    dst: usize,
    len: u32,
    cond_scalar: bool,
    true_scalar: bool,
    false_scalar: bool,
) {
    let bcast = cond_scalar || true_scalar || false_scalar;
    let pipeline = if bcast {
        &k.elem_where_bcast
    } else {
        &k.elem_where
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), cond as u64);
    enc.set_buffer(1, Some(buffer), on_true as u64);
    enc.set_buffer(2, Some(buffer), on_false as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(4, 4, &len as *const u32 as *const _);
    if bcast {
        let flags: u32 =
            u32::from(cond_scalar) | (u32::from(true_scalar) << 1) | (u32::from(false_scalar) << 2);
        enc.set_bytes(5, 4, &flags as *const u32 as *const _);
    }
    let tg_w = pipeline.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fma(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    a: usize,
    b: usize,
    c: usize,
    dst: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(&k.elem_fma);
    enc.set_buffer(0, Some(buffer), a as u64);
    enc.set_buffer(1, Some(buffer), b as u64);
    enc.set_buffer(2, Some(buffer), c as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(4, 4, &len as *const u32 as *const _);
    let tg_w = k.elem_fma.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_relu_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dx: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(&k.relu_backward);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    let tg_w = k.relu_backward.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_activation_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dx: usize,
    len: u32,
    op: u32,
) {
    enc.set_compute_pipeline_state(&k.activation_backward);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    enc.set_bytes(4, 4, &op as *const u32 as *const _);
    let tg_w = k
        .activation_backward
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_complex_norm_sq(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(&k.complex_norm_sq);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &len as *const u32 as *const _);
    let tg_w = k.complex_norm_sq.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_complex_norm_sq_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    z: usize,
    g: usize,
    dz: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(&k.complex_norm_sq_backward);
    enc.set_buffer(0, Some(buffer), z as u64);
    enc.set_buffer(1, Some(buffer), g as u64);
    enc.set_buffer(2, Some(buffer), dz as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    let tg_w = k
        .complex_norm_sq_backward
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_conjugate_c64(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(&k.conjugate_c64);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &len as *const u32 as *const _);
    let tg_w = k.conjugate_c64.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[repr(C)]
struct FftButterflyStageParams {
    batch: u32,
    n_fft: u32,
    stage: u32,
    n_half: u32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fft_butterfly_stage(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    state: usize,
    out: usize,
    gate: usize,
    rev: usize,
    tw_re: usize,
    tw_im: usize,
    batch: u32,
    n_fft: u32,
    stage: u32,
) {
    let n_half = n_fft / 2;
    if batch == 0 || n_half == 0 {
        return;
    }
    let p = FftButterflyStageParams {
        batch,
        n_fft,
        stage,
        n_half,
    };
    enc.set_compute_pipeline_state(&k.fft_butterfly_stage);
    enc.set_buffer(0, Some(buffer), state as u64);
    enc.set_buffer(1, Some(buffer), out as u64);
    enc.set_buffer(2, Some(buffer), gate as u64);
    enc.set_buffer(3, Some(buffer), rev as u64);
    enc.set_buffer(4, Some(buffer), tw_re as u64);
    enc.set_buffer(5, Some(buffer), tw_im as u64);
    enc.set_bytes(
        6,
        std::mem::size_of::<FftButterflyStageParams>() as u64,
        &p as *const FftButterflyStageParams as *const _,
    );
    let tg_w = k
        .fft_butterfly_stage
        .thread_execution_width()
        .min(n_half as u64)
        .max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: n_half as u64,
            height: batch as u64,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[repr(C)]
struct FakeQuantizeParams {
    n: u32,
    chan_dim: u32,
    inner: u32,
    q_max: f32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fake_quantize_fixed(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    scale: usize,
    dst: usize,
    n: u32,
    chan_dim: u32,
    inner: u32,
    q_max: f32,
) {
    if n == 0 {
        return;
    }
    let p = FakeQuantizeParams {
        n,
        chan_dim,
        inner,
        q_max,
    };
    enc.set_compute_pipeline_state(&k.fake_quantize_fixed);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), scale as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(
        3,
        std::mem::size_of::<FakeQuantizeParams>() as u64,
        &p as *const FakeQuantizeParams as *const _,
    );
    let tg_w = k.fake_quantize_fixed.thread_execution_width().min(n as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: n as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fake_quantize_perbatch(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    n: u32,
    chan_dim: u32,
    inner: u32,
    q_max: f32,
) {
    if n == 0 || chan_dim == 0 {
        return;
    }
    let p = FakeQuantizeParams {
        n,
        chan_dim,
        inner,
        q_max,
    };
    enc.set_compute_pipeline_state(&k.fake_quantize_perbatch);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(
        2,
        std::mem::size_of::<FakeQuantizeParams>() as u64,
        &p as *const FakeQuantizeParams as *const _,
    );
    let tg_w = k
        .fake_quantize_perbatch
        .thread_execution_width()
        .min(chan_dim as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: chan_dim as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

/// Standalone softmax: one threadgroup per row, in-place exp+normalize.
/// Threadgroup size must be a power of 2 and ≤256 (the kernel's reduction
/// buffer). Picks the largest pow2 ≤ cols, capped at 256.
/// `Thunk::SoftmaxAdd`: one threadgroup a row, as `encode_softmax`.
pub(crate) fn encode_softmax_add(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    adds: &[Option<(usize, u32, u32)>; 2],
    dt: crate::thunk::HalfFlag,
) {
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= cols as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.set_compute_pipeline_state(match dt {
        crate::thunk::HalfFlag::F16 => &k.softmax_lastax_add_h,
        crate::thunk::HalfFlag::F32 => &k.softmax_lastax_add,
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_bytes(1, 4, &cols as *const u32 as *const _);
    enc.set_buffer(2, Some(buffer), dst as u64);
    for (slot, a) in adds.iter().enumerate() {
        // An absent addend is never read; bind the source so no buffer is nil.
        let (off, mid, post) = a.unwrap_or((src, 1, 1));
        let p: [u32; 4] = [u32::from(a.is_some()), mid, post, 0];
        enc.set_buffer(3 + slot as u64, Some(buffer), off as u64);
        enc.set_bytes(5 + slot as u64, 16, p.as_ptr() as *const _);
    }
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_softmax(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    data: usize,
    rows: u32,
    cols: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let out_of_place = src != data;
    assert!(
        !out_of_place || dt == HalfFlag::F32,
        "out-of-place softmax is f32-only"
    );
    let pipeline = match dt {
        HalfFlag::F32 if out_of_place => &k.softmax_lastax_out,
        HalfFlag::F32 => &k.softmax_lastax,
        HalfFlag::F16 => &k.softmax_lastax_h,
    };
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= cols as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    if rlx_ir::env::flag("RLX_METAL_SOFTMAX_TRACE") {
        eprintln!("[softmax-trace] rows={rows} cols={cols} tg_w={tg_w} dt={dt:?}");
    }
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), src as u64);
    if out_of_place {
        enc.set_buffer(2, Some(buffer), data as u64);
    }
    enc.set_bytes(
        1,
        std::mem::size_of::<u32>() as u64,
        &cols as *const u32 as *const _,
    );
    // One threadgroup per row via dispatch_thread_groups. `dispatch_threads`
    // with a row-packed grid (width = tg_w * rows) is what this used to do,
    // matching the "pack rows along width, threadgroup_position_in_grid.x is
    // the row index" trick used elsewhere (encode_layer_norm, etc.) — but for
    // this specific one-threadgroup-per-row reduction shape it intermittently
    // corrupted a handful of output rows (observed as scattered NaNs in
    // Softmax rows immediately following a clean, NaN-free MatMul input;
    // reproduced in F5-TTS DiT attention on Apple Silicon Metal, ~15-20% of
    // dispatches). `dispatch_thread_groups` with an explicit threadgroup
    // count is the uniform/reliable dispatch form and is what every other
    // one-threadgroup-per-row reduction kernel here already uses
    // (encode_layer_norm, encode_rms_norm, encode_fused_residual_ln) — only
    // encode_softmax and the softmax_cross_entropy_* encoders still used the
    // buggy dispatch_threads form; all are fixed to match.
    let groups = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(groups, tg);
}

/// Fused dense softmax cross-entropy: one threadgroup per row, three
/// threadgroup reductions (row max, Σexp, Σtargets·logits). `cols` is
/// the class count C. Threadgroup width is the largest pow2 ≤ cols,
/// capped at 256 (the kernel's reduction buffer). f32 only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_softmax_cross_entropy_dense(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    logits: usize,
    targets: usize,
    dst: usize,
    rows: u32,
    cols: u32,
) {
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= cols as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.set_compute_pipeline_state(&k.softmax_cross_entropy_dense);
    enc.set_buffer(0, Some(buffer), logits as u64);
    enc.set_buffer(1, Some(buffer), targets as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &cols as *const u32 as *const _,
    );
    // One threadgroup per row via dispatch_thread_groups (not
    // dispatch_threads with a row-packed grid — see encode_softmax).
    let groups = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(groups, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_softmax_cross_entropy_with_logits(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    logits: usize,
    labels: usize,
    dst: usize,
    rows: u32,
    cols: u32,
) {
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= cols as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.set_compute_pipeline_state(&k.softmax_cross_entropy_with_logits);
    enc.set_buffer(0, Some(buffer), logits as u64);
    enc.set_buffer(1, Some(buffer), labels as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &cols as *const u32 as *const _);
    // One threadgroup per row via dispatch_thread_groups (see encode_softmax).
    let groups = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(groups, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_softmax_cross_entropy_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    logits: usize,
    labels: usize,
    d_loss: usize,
    dlogits: usize,
    rows: u32,
    cols: u32,
) {
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= cols as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.set_compute_pipeline_state(&k.softmax_cross_entropy_backward);
    enc.set_buffer(0, Some(buffer), logits as u64);
    enc.set_buffer(1, Some(buffer), labels as u64);
    enc.set_buffer(2, Some(buffer), d_loss as u64);
    enc.set_buffer(3, Some(buffer), dlogits as u64);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    // One threadgroup per row via dispatch_thread_groups (see encode_softmax).
    let groups = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(groups, tg);
}

pub(crate) fn metal_concat_multi_enabled() -> bool {
    !rlx_ir::env::flag("RLX_METAL_CONCAT_MULTI")
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ConcatSegGpu {
    // u64 because for ≥4 GB models the source byte offset exceeds u32 and
    // u32-truncation wrap-around made `repeat_kv` write to the wrong slot,
    // leaving K_rep / V_rep as zeros and SDPA output as zero (task #50).
    pub(crate) src: u64,
    pub(crate) dst_col: u32,
    pub(crate) len: u32,
}

/// Dispatch a concat-along-last-axis. Uses one multi-segment kernel when possible.
/// Mid-axis concat (inner > 1) encoded entirely into the live command buffer
/// — one 1D dispatch per input segment, NO commit/wait. Replaces the
/// per-concat `commit + wait_until_completed` host-copy fallback that
/// serialized a decode step into one GPU submission per concat (the dominant
/// Metal decode cost on KV caches). Offsets are element offsets within the
/// f32/f16 arena; the kernel takes ulong byte offsets so it is correct on
/// >4 GiB arenas (task #50). `dst`/`inputs` offsets are byte offsets into the
/// arena (as stored in the thunk).
pub(crate) fn encode_concat_midaxis(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dst: usize,
    outer: u32,
    dst_axis: u32,
    inner: u32,
    dt: crate::thunk::HalfFlag,
    inputs: &[(usize, u32)],
    input_dts: &[crate::thunk::HalfFlag],
) {
    use crate::thunk::HalfFlag;
    // `dst`/`src_off` are byte offsets into the arena (the kernel adds them to
    // a char* base, then indexes elements), so no element-size scaling here.
    let inner_e = inner as u64;
    let mut axis_off: u32 = 0;
    for (seg_i, &(src_off, src_axis)) in inputs.iter().enumerate() {
        let total = outer as u64 * src_axis as u64 * inner_e;
        if total == 0 {
            axis_off += src_axis;
            continue;
        }
        // Per-segment pipeline: when a source dtype differs from the output
        // (an F32 segment into an F16 concat — e.g. an F32 `k_rope` after a pass
        // dropped its cast), CONVERT (read f32, write half) instead of reading
        // f32 bytes as half (→ inf/NaN saturation).
        let src_dt = input_dts.get(seg_i).copied().unwrap_or(dt);
        // One outer row: the segment is a single contiguous block. Copy it
        // 16 bytes per thread instead of one element per index decode — the
        // same bytes whether they hold four floats or eight halves.
        let elem: u64 = if matches!(dt, HalfFlag::F16) { 2 } else { 4 };
        let dst_seg = dst as u64 + axis_off as u64 * inner_e * elem;
        let bytes = total * elem;
        if outer == 1
            && src_dt == dt
            && bytes.is_multiple_of(16)
            && dst_seg.is_multiple_of(16)
            && (src_off as u64).is_multiple_of(16)
            && bytes / 16 <= u32::MAX as u64
        {
            let n4 = (bytes / 16) as u32;
            let src_byte = src_off as u64;
            enc.set_compute_pipeline_state(&k.copy_f32x4);
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_bytes(1, 8, &dst_seg as *const u64 as *const _);
            enc.set_bytes(2, 8, &src_byte as *const u64 as *const _);
            enc.set_bytes(3, 4, &n4 as *const u32 as *const _);
            enc.dispatch_threads(
                crate::mtl::MTLSize {
                    width: n4 as u64,
                    height: 1,
                    depth: 1,
                },
                crate::mtl::MTLSize {
                    width: 256u64.min(n4 as u64).max(1),
                    height: 1,
                    depth: 1,
                },
            );
            axis_off += src_axis;
            continue;
        }
        let pipeline = match (src_dt, dt) {
            (HalfFlag::F32, HalfFlag::F16) => &k.concat_midaxis_seg_f32_to_f16,
            (HalfFlag::F16, HalfFlag::F32) => &k.concat_midaxis_seg_f16_to_f32,
            (HalfFlag::F16, HalfFlag::F16) => &k.concat_midaxis_seg_h,
            (HalfFlag::F32, HalfFlag::F32) => &k.concat_midaxis_seg,
        };
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(buffer), 0);
        let dst_byte = dst as u64; // already a byte offset
        let src_byte = src_off as u64;
        enc.set_bytes(1, 8, &dst_byte as *const u64 as *const _);
        enc.set_bytes(2, 8, &src_byte as *const u64 as *const _);
        enc.set_bytes(3, 4, &outer as *const u32 as *const _);
        enc.set_bytes(4, 4, &dst_axis as *const u32 as *const _);
        enc.set_bytes(5, 4, &src_axis as *const u32 as *const _);
        enc.set_bytes(6, 4, &inner as *const u32 as *const _);
        enc.set_bytes(7, 4, &axis_off as *const u32 as *const _);
        let tg = 256u64.min(total);
        let grid = crate::mtl::MTLSize {
            width: total,
            height: 1,
            depth: 1,
        };
        let tgs = crate::mtl::MTLSize {
            width: tg.max(1),
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tgs);
        axis_off += src_axis;
    }
}

pub(crate) fn encode_concat_lastax(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dst: usize,
    outer: u32,
    dst_axis: u32,
    dt: crate::thunk::HalfFlag,
    inputs: &[(usize, u32)],
) {
    use crate::thunk::HalfFlag;
    // Historically `concat_lastax_multi{,4}` was reported to mis-copy beyond 8
    // segments on Apple GPUs and we fell through to the per-segment kernels for
    // GQA `repeat_kv` (16 head slices). Per-segment fallback uses `set_buffer`
    // at large arena offsets which silently drops writes on ≥4 GB models
    // (task #50). The multi kernel takes byte offsets from `ConcatSeg` (now
    // u64) and binds `arena` at offset 0 — works at any offset.
    // The multi kernels copy 4-byte units. Half segments whose lengths are all
    // even are whole units too: the same bytes, lengths halved.
    let half_as_words = matches!(dt, HalfFlag::F16)
        && dst_axis.is_multiple_of(2)
        && inputs.iter().all(|&(_, len)| len.is_multiple_of(2));
    if inputs.len() >= 2
        && inputs.len() <= NARROW_BATCH_MAX
        && (matches!(dt, HalfFlag::F32) || half_as_words)
        && metal_concat_multi_enabled()
    {
        let unit = if half_as_words { 2 } else { 1 };
        let dst_axis = dst_axis / unit;
        let mut cum = 0u32;
        let segs: Vec<ConcatSegGpu> = inputs
            .iter()
            .map(|&(src_off, src_axis)| {
                let seg = ConcatSegGpu {
                    src: src_off as u64,
                    dst_col: cum,
                    len: src_axis / unit,
                };
                cum += src_axis / unit;
                seg
            })
            .collect();
        let num_seg = segs.len() as u32;
        let max_len = segs.iter().map(|s| s.len).max().unwrap_or(0);
        let use_vec4 = dst_axis.is_multiple_of(4)
            && cum == dst_axis
            && segs
                .iter()
                .all(|s| (s.dst_col % 4) == 0 && (s.len % 4) == 0 && s.len >= 4);
        if use_vec4 {
            let dst_axis4 = dst_axis / 4;
            let max_len4 = max_len / 4;
            enc.set_compute_pipeline_state(&k.concat_lastax_multi4);
            enc.set_buffer(0, Some(buffer), 0);
            let dst_u64 = dst as u64;
            enc.set_bytes(1, 8, &dst_u64 as *const u64 as *const _);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &dst_axis4 as *const u32 as *const _);
            enc.set_bytes(4, 4, &num_seg as *const u32 as *const _);
            enc.set_bytes(
                5,
                (segs.len() * std::mem::size_of::<ConcatSegGpu>()) as u64,
                segs.as_ptr() as *const _,
            );
            let grid = crate::mtl::MTLSize {
                width: max_len4 as u64,
                height: outer as u64,
                depth: num_seg as u64,
            };
            // Task #50: total threads per threadgroup must be ≤ 1024 on
            // Apple Silicon. Width×height×depth previously was 64×4×num_seg —
            // exceeds the cap once num_seg≥5 (GQA repeat_kv concats 16 head
            // slices). Metal silently fails the dispatch when over the cap,
            // leaving the destination buffer zero, which manifested as the
            // long-standing K_rep / V_rep zero bug on Gemma 4 12B SWA layers.
            let tg_depth = (1024u64 / (64 * 4)).min(num_seg as u64).max(1);
            let tg = crate::mtl::MTLSize {
                width: 64.min(max_len4 as u64),
                height: 4.min(outer as u64),
                depth: tg_depth,
            };
            enc.dispatch_threads(grid, tg);
            return;
        }
        enc.set_compute_pipeline_state(&k.concat_lastax_multi);
        enc.set_buffer(0, Some(buffer), 0);
        let dst_u64 = dst as u64;
        enc.set_bytes(1, 8, &dst_u64 as *const u64 as *const _);
        enc.set_bytes(2, 4, &outer as *const u32 as *const _);
        enc.set_bytes(3, 4, &dst_axis as *const u32 as *const _);
        enc.set_bytes(4, 4, &num_seg as *const u32 as *const _);
        enc.set_bytes(
            5,
            (segs.len() * std::mem::size_of::<ConcatSegGpu>()) as u64,
            segs.as_ptr() as *const _,
        );
        let grid = crate::mtl::MTLSize {
            width: max_len as u64,
            height: outer as u64,
            depth: num_seg as u64,
        };
        // Task #50: cap total threads per threadgroup at 1024.
        let tg_depth = (1024u64 / (32 * 8)).min(num_seg as u64).max(1);
        let tg = crate::mtl::MTLSize {
            width: 32.min(max_len as u64),
            height: 8.min(outer as u64),
            depth: tg_depth,
        };
        enc.dispatch_threads(grid, tg);
        return;
    }

    let pipeline = match dt {
        HalfFlag::F32 => &k.concat_segment_lastax,
        HalfFlag::F16 => &k.concat_segment_lastax_h,
    };
    let mut cum: u32 = 0;
    for &(src_off, src_axis) in inputs {
        let use_vec4 = matches!(dt, HalfFlag::F32)
            && (src_axis % 4) == 0
            && dst_axis.is_multiple_of(4)
            && cum.is_multiple_of(4)
            && src_axis >= 4;
        if use_vec4 {
            let src_axis4 = src_axis / 4;
            let dst_axis4 = dst_axis / 4;
            let dst_col4 = cum / 4;
            enc.set_compute_pipeline_state(&k.concat_segment_lastax4);
            // Large set_buffer offsets silently drop kernel writes on
            // M-series at offsets ≥ ~4 GB (task #50). Bind to arena base
            // and pass byte offsets as ulong constants in buffers 6/7.
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(buffer), 0);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis4 as *const u32 as *const _);
            enc.set_bytes(4, 4, &dst_axis4 as *const u32 as *const _);
            enc.set_bytes(5, 4, &dst_col4 as *const u32 as *const _);
            let src_off_u64 = src_off as u64;
            let dst_u64 = dst as u64;
            enc.set_bytes(6, 8, &src_off_u64 as *const u64 as *const _);
            enc.set_bytes(7, 8, &dst_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: src_axis4 as u64,
                height: outer as u64,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 64.min(src_axis4 as u64),
                height: 4.min(outer as u64),
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        } else {
            enc.set_compute_pipeline_state(pipeline);
            // Task #50: same arena-base + ulong-offset workaround.
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(buffer), 0);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis as *const u32 as *const _);
            enc.set_bytes(4, 4, &dst_axis as *const u32 as *const _);
            enc.set_bytes(5, 4, &cum as *const u32 as *const _);
            let src_off_u64 = src_off as u64;
            let dst_u64 = dst as u64;
            enc.set_bytes(6, 8, &src_off_u64 as *const u64 as *const _);
            enc.set_bytes(7, 8, &dst_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: src_axis as u64,
                height: outer as u64,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 16.min(src_axis as u64),
                height: 16.min(outer as u64),
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
        cum += src_axis;
    }
}

/// Dispatch a FusedSwiGLU kernel. Picks the variant matching `(src_dt, dst_dt)`:
/// f32→f32, f16→f16, f32→f16 (cast), f16→f32 (cast).
pub(crate) fn encode_fused_swiglu(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    n_half: u32,
    total: u32,
    src_dt: crate::thunk::HalfFlag,
    dst_dt: crate::thunk::HalfFlag,
    gate_first: bool,
) {
    use crate::thunk::HalfFlag;
    let gate_first_u32 = u32::from(gate_first);
    let pipeline = match (src_dt, dst_dt) {
        (HalfFlag::F32, HalfFlag::F32) => &k.fused_swiglu,
        (HalfFlag::F16, HalfFlag::F16) => &k.fused_swiglu_h,
        (HalfFlag::F32, HalfFlag::F16) => &k.fused_swiglu_cast_f32_to_f16,
        (HalfFlag::F16, HalfFlag::F32) => &k.fused_swiglu_cast_f16_to_f32,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(
        2,
        std::mem::size_of::<u32>() as u64,
        &n_half as *const u32 as *const _,
    );
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &total as *const u32 as *const _,
    );
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &gate_first_u32 as *const u32 as *const _,
    );
    let tg_w = pipeline.thread_execution_width().min(total as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: total as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[repr(C)]
struct RoundFmtParams {
    n: u32,
    last_dim: u32,
    block: u32,
    mode: u32,
    man_bits: i32,
    emin: i32,
    emax: i32,
    max_normal: f32,
}

/// `Op::RoundToFormat`: one thread per element, or per block in mode 2.
#[allow(clippy::too_many_arguments)]
///
/// Each operand comes as its resolved `(buffer, byte offset)`: a weight-tagged
/// offset lives in the separate weight buffer, not the activation arena.
pub(crate) fn encode_round_to_format(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    src: (&crate::mtl::Buffer, usize),
    amax: Option<(&crate::mtl::Buffer, usize)>,
    dst: (&crate::mtl::Buffer, usize),
    n: u32,
    last_dim: u32,
    block: u32,
    mode: u32,
    format: rlx_ir::FloatFormat,
) {
    let last_dim = last_dim.max(1);
    let p = RoundFmtParams {
        n,
        last_dim,
        block: block.max(1),
        mode,
        man_bits: format.man_bits as i32,
        emin: format.emin(),
        emax: format.emax(),
        max_normal: format.max_normal,
    };
    let threads = if mode >= 2 {
        (n / last_dim) * last_dim.div_ceil(p.block)
    } else {
        n
    };
    enc.set_compute_pipeline_state(&k.round_to_format);
    enc.set_buffer(0, Some(src.0), src.1 as u64);
    enc.set_buffer(1, Some(dst.0), dst.1 as u64);
    // Unused unless mode 1; bind something valid either way.
    let amax = amax.unwrap_or(src);
    enc.set_buffer(2, Some(amax.0), amax.1 as u64);
    enc.set_bytes(
        3,
        std::mem::size_of::<RoundFmtParams>() as u64,
        &p as *const RoundFmtParams as *const _,
    );
    let tg_w = k
        .round_to_format
        .thread_execution_width()
        .min(threads.max(1) as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: threads as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

/// `DfParams` in `kernels::DF_MSL`.
#[repr(C)]
#[derive(Default)]
struct DfParams {
    len: u32,
    rank: u32,
    op: u32,
    k: u32,
    m: u32,
    n: u32,
    a_batch: u32,
    b_batch: u32,
    red_len: u32,
    kept_rank: u32,
    red_rank: u32,
    pad: u32,
    d0: [u32; 8],
    s0: [u32; 8],
    s1: [u32; 8],
    d1: [u32; 8],
    s2: [u32; 8],
}

/// `Op::DoubleSingle`: one thread per output pair.
pub(crate) fn encode_double_single(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    op: &rlx_ir::double_single::DfOp,
    plan: &rlx_ir::double_single::DfPlan,
    a: (&crate::mtl::Buffer, usize),
    b: (&crate::mtl::Buffer, usize),
    dst: (&crate::mtl::Buffer, usize),
) {
    use rlx_ir::double_single::DfPlan;
    let mut p = DfParams::default();
    let pipe = match plan {
        DfPlan::Elementwise {
            len,
            rank,
            out_dims,
            a_strides,
            b_strides,
        } => {
            p.len = *len as u32;
            p.rank = *rank as u32;
            p.op = op.code();
            p.d0 = *out_dims;
            p.s0 = *a_strides;
            p.s1 = *b_strides;
            &k.df_elementwise
        }
        DfPlan::MatMul {
            batch,
            m,
            k: kk,
            n,
            a_batch,
            b_batch,
        } => {
            p.len = (batch * m * n) as u32;
            p.m = *m as u32;
            p.k = *kk as u32;
            p.n = *n as u32;
            p.a_batch = *a_batch as u32;
            p.b_batch = *b_batch as u32;
            &k.df_matmul
        }
        DfPlan::Sum {
            out_len,
            red_len,
            kept_rank,
            kept_dims,
            kept_strides,
            red_rank,
            red_dims,
            red_strides,
        } => {
            p.len = *out_len as u32;
            p.op = op.code();
            p.red_len = *red_len as u32;
            p.kept_rank = *kept_rank as u32;
            p.red_rank = *red_rank as u32;
            p.d0 = *kept_dims;
            p.s0 = *kept_strides;
            p.d1 = *red_dims;
            p.s2 = *red_strides;
            &k.df_sum
        }
    };
    if p.len == 0 {
        return;
    }
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(a.0), a.1 as u64);
    enc.set_buffer(1, Some(b.0), b.1 as u64);
    enc.set_buffer(2, Some(dst.0), dst.1 as u64);
    enc.set_bytes(
        3,
        std::mem::size_of::<DfParams>() as u64,
        &p as *const DfParams as *const _,
    );
    let tg = pipe.thread_execution_width().min(p.len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: p.len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg,
            height: 1,
            depth: 1,
        },
    );
}

#[cfg(test)]
mod q8_multi_tests {
    //! `q8_0_multi_mv_f32_sg` (one dispatch, up to five shared-`x` GEMVs) against
    //! the same matrices encoded one at a time through `q8_0_mv_f32_sg`. Both are
    //! the real per-op encoders, so this pins the fused item table, the
    //! threadgroup count and the kernel body to the single-matrix path bit for
    //! bit — not to a tolerance.
    use super::*;

    fn read(buf: &crate::mtl::Buffer, off: usize, len: usize) -> Vec<f32> {
        unsafe {
            let p = (buf.contents() as *const u8).add(off) as *const f32;
            std::slice::from_raw_parts(p, len).to_vec()
        }
    }

    fn assert_bits(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        if let Some(i) = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) {
            panic!(
                "{what}: element {i} differs: multi {:08x} vs single {:08x}",
                got[i].to_bits(),
                want[i].to_bits()
            );
        }
    }

    /// The real routed encoder with a per-expert scale bound at buffers
    /// 10/11/12 must produce exactly the unscaled dispatch times that scale —
    /// one f32 multiply, no reordering. This is the per-op path (the default
    /// when ICB is off), so a wrong buffer index here would silently multiply
    /// by whatever the arena holds at offset 0.
    #[test]
    fn grouped_mv_routed_applies_the_expert_scale() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let k = crate::kernels::kernels();
        const ALIGN: usize = 64; // bytes
        let (k_dim, n, m) = (96usize, 13usize, 2usize);
        let x: Vec<f32> = (0..m * k_dim).map(|i| (i as f32 * 0.07).sin()).collect();
        let w: Vec<f32> = (0..k_dim * n).map(|i| ((i as f32) * 0.011).cos()).collect();
        let packed = rlx_gguf::quantize::quantize_q8_0(&w).unwrap();
        let idx: Vec<f32> = vec![0.0; m];
        let scale: Vec<f32> = vec![2.0];

        let x_off = 0usize;
        let w_off = (m * k_dim * 4).div_ceil(ALIGN) * ALIGN;
        let idx_off = w_off + packed.len().div_ceil(ALIGN) * ALIGN;
        let s_off = idx_off + (m * 4).div_ceil(ALIGN) * ALIGN;
        let plain = s_off + ALIGN;
        let scaled = plain + (m * n * 4).div_ceil(ALIGN) * ALIGN;
        let bytes = scaled + m * n * 4;
        let buf = dev.device.new_buffer(
            bytes as u64,
            crate::mtl::MTLResourceOptions::StorageModeShared,
        );
        unsafe {
            let p = buf.contents() as *mut u8;
            std::ptr::write_bytes(p, 0, bytes);
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, p, m * k_dim * 4);
            std::ptr::copy_nonoverlapping(packed.as_ptr(), p.add(w_off), packed.len());
            std::ptr::copy_nonoverlapping(idx.as_ptr() as *const u8, p.add(idx_off), m * 4);
            std::ptr::copy_nonoverlapping(scale.as_ptr() as *const u8, p.add(s_off), 4);
        }
        let scheme = rlx_ir::quant::QuantScheme::GgufQ8_0;
        for (dst, s) in [(plain, None), (scaled, Some((&buf, s_off)))] {
            let cb = dev.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            encode_grouped_mv_routed(
                enc, k, &buf, &buf, x_off, w_off, idx_off, dst, m, k_dim, n, 1, scheme, s,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(cb.error_string().is_none(), "{:?}", cb.error_string());
        }
        let a = read(&buf, plain, m * n);
        let b = read(&buf, scaled, m * n);
        assert!(a.iter().any(|&v| v != 0.0), "routed GEMV wrote nothing");
        for i in 0..m * n {
            assert_eq!(
                b[i].to_bits(),
                (a[i] * 2.0).to_bits(),
                "element {i}: scaled {} vs plain {} x 2",
                b[i],
                a[i]
            );
        }
    }

    #[test]
    fn multi_mv_matches_individual_gemvs_bit_for_bit() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let k = crate::kernels::kernels();
        // Offsets are BYTES: the encoders hand the kernels `ulong` byte offsets
        // into the arena, and 64 B is the arena's own alignment.
        const ALIGN: usize = 64;
        // Widths deliberately mixed, mostly not multiples of 8: the row guard
        // and each item's `div_ceil(n, 8)` have to be right.
        let widths = [24usize, 8, 16, 13, 40];
        let k_dim = 96usize; // three 34-byte blocks per row: an odd row stride
        let x: Vec<f32> = (0..k_dim).map(|i| (i as f32 * 0.11).sin()).collect();
        let weights: Vec<Vec<u8>> = widths
            .iter()
            .map(|&n| {
                let w: Vec<f32> = (0..k_dim * n).map(|i| ((i as f32) * 0.013).cos()).collect();
                rlx_gguf::quantize::quantize_q8_0(&w).unwrap()
            })
            .collect();

        let mut at = (k_dim * 4).div_ceil(ALIGN) * ALIGN;
        let mut w_offs = Vec::new();
        for p in &weights {
            w_offs.push(at);
            at += p.len().div_ceil(ALIGN) * ALIGN;
        }
        let mut single = Vec::new();
        let mut multi = Vec::new();
        for &n in &widths {
            single.push(at);
            at += (n * 4).div_ceil(ALIGN) * ALIGN;
        }
        for &n in &widths {
            multi.push(at);
            at += (n * 4).div_ceil(ALIGN) * ALIGN;
        }

        let buf = dev
            .device
            .new_buffer(at as u64, crate::mtl::MTLResourceOptions::StorageModeShared);
        unsafe {
            let p = buf.contents() as *mut u8;
            std::ptr::write_bytes(p, 0, at);
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, p, k_dim * 4);
            for (off, w) in w_offs.iter().zip(&weights) {
                std::ptr::copy_nonoverlapping(w.as_ptr(), p.add(*off), w.len());
            }
        }

        // Reference: the same matrices, one `q8_0_mv_f32_sg` dispatch each.
        let cb = dev.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        for (i, &n) in widths.iter().enumerate() {
            encode_q8_0_mv_f32_sg(enc, k, &buf, 0, w_offs[i], single[i], k_dim, n);
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert!(cb.error_string().is_none(), "{:?}", cb.error_string());

        for count in 2..=widths.len() {
            let items: Vec<(usize, usize, u32)> = (0..count)
                .map(|i| (w_offs[i], multi[i], widths[i] as u32))
                .collect();
            let cb = dev.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            encode_q8_0_multi_mv_f32_sg_arena(enc, k, &buf, 0, k_dim, &buf, &items);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(cb.error_string().is_none(), "{:?}", cb.error_string());
            for i in 0..count {
                let got = read(&buf, multi[i], widths[i]);
                let want = read(&buf, single[i], widths[i]);
                assert!(
                    got.iter().any(|&v| v != 0.0),
                    "multi wrote nothing for item {i} of {count}"
                );
                assert_bits(
                    &got,
                    &want,
                    &format!("count={count} item={i} n={}", widths[i]),
                );
            }
        }
    }
}

/// WS-1 (Pass-1): the token-grouped MoE GEMM against a CPU reference and
/// against the routed GEMV it replaces above 64 rows.
#[cfg(test)]
mod moe_route_tests {
    use super::*;
    use crate::mtl::MTLResourceOptions;
    use rlx_ir::quant::QuantScheme;

    /// Q8_0 slabs for `cols` output columns of `k` values: `d = 1`, so the
    /// dequantized weight *is* the int8 payload — a byte-order or block-stride
    /// slip cannot hide behind a scale.
    fn q8_0_slabs(cols: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
        let nb = k / 32;
        let mut packed = vec![0u8; cols * nb * 34];
        let mut deq = vec![0f32; cols * k];
        for col in 0..cols {
            for b in 0..nb {
                let base = (col * nb + b) * 34;
                packed[base..base + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                for j in 0..32 {
                    let q = (((col * 3 + b * 5 + j * 7) % 17) as i32 - 8) as i8;
                    packed[base + 2 + j] = q as u8;
                    deq[col * k + b * 32 + j] = q as f32;
                }
            }
        }
        (packed, deq)
    }

    fn align256(v: usize) -> usize {
        v.div_ceil(256) * 256
    }

    #[test]
    fn moe_grouped_gemm_matches_routed_and_cpu_to_bits() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let (m, k, n, ne) = (70usize, 64usize, 8usize, 4usize);
        // The switch is thread-scoped, so no other test sees it.
        let _on = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", "1");
        assert!(
            moe_grouped_gemm_ok(QuantScheme::GgufQ8_0, m, k, n, ne),
            "the grouped GEMM must take a 70-row Q8_0 shape once enabled"
        );
        assert!(
            !moe_grouped_gemm_ok(QuantScheme::GgufQ8_0, 8, k, n, ne),
            "8 rows is the routed GEMV's shape, not the grouped GEMM's"
        );

        let (packed, deq) = q8_0_slabs(n * ne, k);
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let idx: Vec<f32> = (0..m)
            .map(|r| {
                if r == m - 1 {
                    (ne + 3) as f32 // out of range: must write zeros
                } else {
                    (r % ne) as f32
                }
            })
            .collect();
        let scale_v: Vec<f32> = (0..ne).map(|e| 0.5 + e as f32 * 0.5).collect();

        let input = 0usize;
        let idx_off = align256(input + m * k * 4);
        let dst_a = align256(idx_off + m * 4);
        let dst_b = align256(dst_a + m * n * 4);
        let scale_off = align256(dst_b + m * n * 4);
        let w_off = align256(scale_off + ne * 4);
        let total = w_off + packed.len();
        let buf = dev
            .device
            .new_buffer(total as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            let base = buf.contents() as *mut u8;
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, base.add(input), m * k * 4);
            std::ptr::copy_nonoverlapping(idx.as_ptr() as *const u8, base.add(idx_off), m * 4);
            std::ptr::copy_nonoverlapping(
                scale_v.as_ptr() as *const u8,
                base.add(scale_off),
                ne * 4,
            );
            std::ptr::copy_nonoverlapping(packed.as_ptr(), base.add(w_off), packed.len());
            // Poison both outputs: a row the kernels skip stays `-12345`.
            for i in 0..m * n {
                *(base.add(dst_a) as *mut f32).add(i) = -12345.0;
                *(base.add(dst_b) as *mut f32).add(i) = -12345.0;
            }
        }

        let kk = crate::kernels::kernels();
        let cb = dev.queue.new_command_buffer();
        let enc =
            cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
        encode_moe_grouped_mm(
            enc,
            kk,
            &buf,
            &buf,
            input,
            w_off,
            idx_off,
            dst_a,
            m,
            k,
            n,
            ne,
            QuantScheme::GgufQ8_0,
            Some((&buf, scale_off)),
        );
        encode_grouped_mv_routed(
            enc,
            kk,
            &buf,
            &buf,
            input,
            w_off,
            idx_off,
            dst_b,
            m,
            k,
            n,
            ne,
            QuantScheme::GgufQ8_0,
            Some((&buf, scale_off)),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert!(cb.error_string().is_none(), "{:?}", cb.error_string());

        let read = |off: usize| -> Vec<f32> {
            unsafe {
                std::slice::from_raw_parts(
                    (buf.contents() as *const u8).add(off) as *const f32,
                    m * n,
                )
                .to_vec()
            }
        };
        let (got_a, got_b) = (read(dst_a), read(dst_b));
        let mut max_cpu = 0f32;
        let mut max_routed = 0f32;
        for r in 0..m {
            let e = idx[r] as usize;
            for c in 0..n {
                let want = if e >= ne {
                    0.0
                } else {
                    let mut acc = 0f32;
                    for j in 0..k {
                        acc += x[r * k + j] * deq[(e * n + c) * k + j];
                    }
                    acc * scale_v[e]
                };
                let a = got_a[r * n + c];
                let b = got_b[r * n + c];
                assert!(
                    (a - want).abs() <= 1e-4 * (1.0 + want.abs()),
                    "grouped[{r},{c}] got {a}, want {want}"
                );
                assert!(
                    (b - want).abs() <= 1e-4 * (1.0 + want.abs()),
                    "routed[{r},{c}] got {b}, want {want}"
                );
                max_cpu = max_cpu.max((a - want).abs());
                max_routed = max_routed.max((a - b).abs());
            }
        }
        eprintln!(
            "moe grouped GEMM: max|grouped-cpu|={max_cpu:e} \
             max|grouped-routed|={max_routed:e} (m={m} k={k} n={n} e={ne})"
        );

        // P1-2: the grouped F16 twins on the same shape, pinned at 2e-3 of the
        // CPU peak (half staging rounds the activations).
        {
            let _f16 = rlx_ir::env::scoped("RLX_METAL_F16_MMA", "1");
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_moe_grouped_mm(
                enc,
                kk,
                &buf,
                &buf,
                input,
                w_off,
                idx_off,
                dst_a,
                m,
                k,
                n,
                ne,
                QuantScheme::GgufQ8_0,
                Some((&buf, scale_off)),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(cb.error_string().is_none(), "{:?}", cb.error_string());
            let got = read(dst_a);
            let cpu_max = {
                let mut peak = 0f32;
                for r in 0..m {
                    let e = idx[r] as usize;
                    if e >= ne {
                        continue;
                    }
                    for c in 0..n {
                        let mut acc = 0f32;
                        for j in 0..k {
                            acc += x[r * k + j] * deq[(e * n + c) * k + j];
                        }
                        peak = peak.max((acc * scale_v[e]).abs());
                    }
                }
                peak
            };
            for r in 0..m {
                let e = idx[r] as usize;
                for c in 0..n {
                    let want = if e >= ne {
                        0.0
                    } else {
                        let mut acc = 0f32;
                        for j in 0..k {
                            acc += x[r * k + j] * deq[(e * n + c) * k + j];
                        }
                        acc * scale_v[e]
                    };
                    let tol = 2e-3 * (1.0 + cpu_max);
                    assert!(
                        (got[r * n + c] - want).abs() <= tol,
                        "grouped F16 [{r},{c}] got {}, want {want} (tol {tol})",
                        got[r * n + c]
                    );
                }
            }
        }

        // The ICB recorder must reserve exactly the three commands the encoder
        // records, and refuse the shape the routed GEMV still owns.
        let thunk = crate::thunk::Thunk::DequantGroupedMatMulGguf {
            input,
            w_q: w_off,
            expert_idx: idx_off,
            dst: dst_a,
            m: m as u32,
            k_dim: k as u32,
            n: n as u32,
            num_experts: ne as u32,
            scheme: QuantScheme::GgufQ8_0,
            scale: Some(scale_off),
        };
        assert_eq!(
            crate::icb::icb_cmd_count(&thunk, false),
            Some(3),
            "the grouped GEMM records count + scatter + gemm"
        );
        let small = crate::thunk::Thunk::DequantGroupedMatMulGguf {
            input,
            w_q: w_off,
            expert_idx: idx_off,
            dst: dst_a,
            m: 8,
            k_dim: k as u32,
            n: n as u32,
            num_experts: ne as u32,
            scheme: QuantScheme::GgufQ8_0,
            scale: Some(scale_off),
        };
        assert_eq!(
            crate::icb::icb_cmd_count(&small, false),
            Some(1),
            "8 rows stays the routed GEMV's one command"
        );
    }

    #[test]
    fn moe_grouped_steel_and_w13_swiglu_match_reference() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let kk = crate::kernels::kernels();
        let topk = 8usize;
        let seq = 10usize;
        let m = seq * topk; // 80 (> 64)
        let k = 64usize;
        let inter = 64usize;
        let n_w13 = 2 * inter;
        let n_w2 = 64usize;
        let ne = 5usize;

        let mut w13_packed = Vec::new();
        let mut w13_deq = Vec::new();
        let mut w2_packed = Vec::new();
        let mut w2_deq = Vec::new();
        for _ in 0..ne {
            let (p1, d1) = q8_0_slabs(n_w13, k);
            w13_packed.extend_from_slice(&p1);
            w13_deq.extend_from_slice(&d1);
            let (p2, d2) = q8_0_slabs(n_w2, inter);
            w2_packed.extend_from_slice(&p2);
            w2_deq.extend_from_slice(&d2);
        }

        let x_seq: Vec<f32> = (0..seq * k)
            .map(|i| ((i as f32) * 0.031).sin() * 0.4)
            .collect();
        let idx: Vec<f32> = (0..m).map(|r| ((r * 3 + 1) % ne) as f32).collect();
        let scale13: Vec<f32> = (0..ne).map(|e| 0.4 + 0.15 * e as f32).collect();
        let scale2: Vec<f32> = (0..ne).map(|e| 0.5 + 0.1 * e as f32).collect();
        let gc = [4.0f32];
        let uc = [25.0f32];

        let mut off = 0usize;
        let mut alloc = |bytes: usize| {
            let at = off;
            off = align256(off + bytes);
            at
        };
        let x_off = alloc(x_seq.len() * 4);
        let idx_off = alloc(idx.len() * 4);
        let w13_off = alloc(w13_packed.len());
        let w2_off = alloc(w2_packed.len());
        let s13_off = alloc(scale13.len() * 4);
        let s2_off = alloc(scale2.len() * 4);
        let gc_off = alloc(4);
        let uc_off = alloc(4);
        let act_off = alloc(m * inter * 4);
        let dst_off = alloc(m * n_w2 * 4);

        let buf = dev
            .device
            .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
        let write_f32 = |at: usize, v: &[f32]| unsafe {
            std::ptr::copy_nonoverlapping(
                v.as_ptr(),
                (buf.contents() as *mut u8).add(at) as *mut f32,
                v.len(),
            );
        };
        write_f32(x_off, &x_seq);
        write_f32(idx_off, &idx);
        unsafe {
            std::ptr::copy_nonoverlapping(
                w13_packed.as_ptr(),
                (buf.contents() as *mut u8).add(w13_off),
                w13_packed.len(),
            );
            std::ptr::copy_nonoverlapping(
                w2_packed.as_ptr(),
                (buf.contents() as *mut u8).add(w2_off),
                w2_packed.len(),
            );
        }
        write_f32(s13_off, &scale13);
        write_f32(s2_off, &scale2);
        write_f32(gc_off, &gc);
        write_f32(uc_off, &uc);

        let cb = dev.queue.new_command_buffer();
        let enc =
            cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
        encode_moe_w13_swiglu_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            w13_off,
            idx_off,
            gc_off,
            uc_off,
            act_off,
            m,
            k,
            inter,
            ne,
            topk,
            QuantScheme::GgufQ8_0,
            Some((&buf, s13_off)),
        );
        enc.memory_barrier_buffers();
        encode_moe_grouped_steel(
            enc,
            kk,
            &buf,
            &buf,
            act_off,
            w2_off,
            idx_off,
            dst_off,
            m,
            inter,
            n_w2,
            ne,
            1,
            true,
            true,
            false,
            QuantScheme::GgufQ8_0,
            Some((&buf, s2_off)),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert!(cb.error_string().is_none(), "{:?}", cb.error_string());

        let got = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(dst_off) as *const f32,
                m * n_w2,
            )
        };
        let bf16 = |v: f32| -> f32 {
            let b = v.to_bits();
            if (b & 0x7f80_0000) == 0x7f80_0000 {
                v
            } else {
                let r = ((b >> 16) & 1) + 0x7fff;
                f32::from_bits((b + r) & 0xffff_0000)
            }
        };
        let mut cpu_max = 0.0f32;
        let mut cpu_out = vec![0.0f32; m * n_w2];
        for r in 0..m {
            let e = idx[r] as usize;
            let xr = r / topk;
            let mut act = vec![0.0f32; inter];
            for c in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..k {
                    let xv = x_seq[xr * k + j];
                    g += xv * w13_deq[(e * n_w13 + c) * k + j];
                    u += xv * w13_deq[(e * n_w13 + inter + c) * k + j];
                }
                let gate = bf16(g * scale13[e]);
                let up = bf16(u * scale13[e]);
                let gcap = gc[0] * (gate / gc[0]).clamp(-15.0, 15.0).tanh();
                let ucap = uc[0] * (up / uc[0]).clamp(-15.0, 15.0).tanh();
                let sig = 1.0 / (1.0 + (-gate).exp());
                act[c] = bf16((gcap * sig) * ucap);
            }
            for c in 0..n_w2 {
                let mut acc = 0.0f32;
                for j in 0..inter {
                    acc += act[j] * w2_deq[(e * n_w2 + c) * inter + j];
                }
                let val = acc * scale2[e];
                cpu_out[r * n_w2 + c] = val;
                cpu_max = cpu_max.max(val.abs());
            }
        }
        // Compare against GPU `f16_mma` w13 + CPU SwiGLU + w2 (or same half-rounded
        // x_seq) so BF16 step boundaries on SwiGLU inputs match to FP16 tolerance.
        let mut x_rep_f16 = vec![0.0f32; m * k];
        for r in 0..m {
            let xr = r / topk;
            for j in 0..k {
                x_rep_f16[r * k + j] = half::f16::from_f32(x_seq[xr * k + j]).to_f32();
            }
        }
        let mut cpu_f16_max = 0.0f32;
        let mut cpu_f16_out = vec![0.0f32; m * n_w2];
        for r in 0..m {
            let e = idx[r] as usize;
            let mut act = vec![0.0f32; inter];
            for c in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..k {
                    let xv = x_rep_f16[r * k + j];
                    g += xv * w13_deq[(e * n_w13 + c) * k + j];
                    u += xv * w13_deq[(e * n_w13 + inter + c) * k + j];
                }
                let gate = bf16(g * scale13[e]);
                let up = bf16(u * scale13[e]);
                let gcap = gc[0] * (gate / gc[0]).clamp(-15.0, 15.0).tanh();
                let ucap = uc[0] * (up / uc[0]).clamp(-15.0, 15.0).tanh();
                let sig = 1.0 / (1.0 + (-gate).exp());
                act[c] = half::f16::from_f32(bf16((gcap * sig) * ucap)).to_f32();
            }
            for c in 0..n_w2 {
                let mut acc = 0.0f32;
                for j in 0..inter {
                    acc += act[j] * w2_deq[(e * n_w2 + c) * inter + j];
                }
                let val = acc * scale2[e];
                cpu_f16_out[r * n_w2 + c] = val;
                cpu_f16_max = cpu_f16_max.max(val.abs());
            }
        }
        let tol = 2e-3 * (1.0 + cpu_f16_max);
        for i in 0..m * n_w2 {
            assert!(
                (got[i] - cpu_f16_out[i]).abs() <= tol,
                "steel w13+swiglu+w2[{i}] got {}, want {} (tol {tol}, f32_ref={})",
                got[i],
                cpu_f16_out[i],
                cpu_out[i]
            );
        }

        // Also test standalone `encode_moe_grouped_mm` with `RLX_METAL_MOE_STEEL=1`
        // directly against the unrounded CPU reference.
        {
            let _steel = rlx_ir::env::scoped("RLX_METAL_MOE_STEEL", "1");
            let x_rep_off = x_off; // wait: allocate x_rep at end or reuse
            let buf2 = dev.device.new_buffer(
                (x_rep_f16.len() * 4
                    + idx.len() * 4
                    + w2_packed.len()
                    + scale2.len() * 4
                    + m * n_w2 * 4
                    + 2048) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let a_in = 0usize;
            let a_idx = align256(a_in + x_rep_f16.len() * 4);
            let a_w = align256(a_idx + idx.len() * 4);
            let a_s = align256(a_w + w2_packed.len());
            let a_dst = align256(a_s + scale2.len() * 4);
            unsafe {
                let p = buf2.contents() as *mut u8;
                std::ptr::copy_nonoverlapping(
                    x_rep_f16.as_ptr(),
                    p.add(a_in) as *mut f32,
                    x_rep_f16.len(),
                );
                std::ptr::copy_nonoverlapping(idx.as_ptr(), p.add(a_idx) as *mut f32, idx.len());
                std::ptr::copy_nonoverlapping(w2_packed.as_ptr(), p.add(a_w), w2_packed.len());
                std::ptr::copy_nonoverlapping(
                    scale2.as_ptr(),
                    p.add(a_s) as *mut f32,
                    scale2.len(),
                );
            }
            let cb2 = dev.queue.new_command_buffer();
            let enc2 =
                cb2.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_moe_grouped_mm(
                enc2,
                kk,
                &buf2,
                &buf2,
                a_in,
                a_w,
                a_idx,
                a_dst,
                m,
                inter,
                n_w2,
                ne,
                QuantScheme::GgufQ8_0,
                Some((&buf2, a_s)),
            );
            enc2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            assert!(cb2.error_string().is_none(), "{:?}", cb2.error_string());
            let got2 = unsafe {
                std::slice::from_raw_parts(
                    (buf2.contents() as *const u8).add(a_dst) as *const f32,
                    m * n_w2,
                )
            };
            let mut peak2 = 0.0f32;
            let mut want2 = vec![0.0f32; m * n_w2];
            for r in 0..m {
                let e = idx[r] as usize;
                for c in 0..n_w2 {
                    let mut acc = 0.0f32;
                    for j in 0..inter {
                        acc += x_rep_f16[r * k + j] * w2_deq[(e * n_w2 + c) * inter + j];
                    }
                    let v = acc * scale2[e];
                    want2[r * n_w2 + c] = v;
                    peak2 = peak2.max(v.abs());
                }
            }
            let tol2 = 2e-3 * (1.0 + peak2);
            for i in 0..m * n_w2 {
                assert!(
                    (got2[i] - want2[i]).abs() <= tol2,
                    "standalone grouped steel[{i}] got {}, want {} (tol {tol2})",
                    got2[i],
                    want2[i]
                );
            }
            let _ = x_rep_off;
        }

        let _steel = rlx_ir::env::scoped("RLX_METAL_MOE_STEEL", "1");
        let t1 = crate::thunk::Thunk::MoeW13SwiGluGguf {
            input: x_off,
            w_q: w13_off,
            expert_idx: idx_off,
            gc: gc_off,
            uc: uc_off,
            dst: act_off,
            m: m as u32,
            k_dim: k as u32,
            inter: inter as u32,
            num_experts: ne as u32,
            direct_topk: topk as u32,
            scheme: QuantScheme::GgufQ8_0,
            scale: Some(s13_off),
        };
        let t2 = crate::thunk::Thunk::MoeSteelGroupedGguf {
            input: act_off,
            w_q: w2_off,
            expert_idx: idx_off,
            dst: dst_off,
            m: m as u32,
            k_dim: inter as u32,
            n: n_w2 as u32,
            num_experts: ne as u32,
            direct_topk: 1,
            x_is_f16: true,
            skip_plan: true,
            bm16: false,
            scheme: QuantScheme::GgufQ8_0,
            scale: Some(s2_off),
        };
        assert_eq!(crate::icb::icb_cmd_count(&t1, false), Some(3));
        assert_eq!(crate::icb::icb_cmd_count(&t2, false), Some(1));

        // NVFP4 w13+SwiGLU + w2 end-to-end parity across two 64-element blocks (k=128).
        {
            let k_nv = 128usize;
            let inter_nv = 64usize;
            let n_w13_nv = 2 * inter_nv;
            let n_w2_nv = 64usize;
            let mut w13_p = Vec::new();
            let mut w13_d = Vec::new();
            let mut w2_p = Vec::new();
            let mut w2_d = Vec::new();
            for e in 0..ne {
                let raw13: Vec<f32> = (0..n_w13_nv * k_nv)
                    .map(|i| (((i * 11 + e * 7 + 3) % 23) as f32 - 11.0) * 0.04)
                    .collect();
                let p13 = rlx_gguf::quantize(&raw13, rlx_gguf::GgmlType::NVFP4).unwrap();
                let d13 = rlx_gguf::mx_dequant::dequant_nvfp4(&p13, n_w13_nv * k_nv).unwrap();
                w13_p.extend_from_slice(&p13);
                w13_d.extend_from_slice(&d13);

                let raw2: Vec<f32> = (0..n_w2_nv * inter_nv)
                    .map(|i| (((i * 13 + e * 5 + 1) % 19) as f32 - 9.0) * 0.05)
                    .collect();
                let p2 = rlx_gguf::quantize(&raw2, rlx_gguf::GgmlType::NVFP4).unwrap();
                let d2 = rlx_gguf::mx_dequant::dequant_nvfp4(&p2, n_w2_nv * inter_nv).unwrap();
                w2_p.extend_from_slice(&p2);
                w2_d.extend_from_slice(&d2);
            }
            let x_nv: Vec<f32> = (0..seq * k_nv)
                .map(|i| ((i as f32) * 0.029).cos() * 0.45)
                .collect();
            let mut noff = 0usize;
            let mut nalloc = |bytes: usize| {
                let at = noff;
                noff = align256(noff + bytes);
                at
            };
            let nx_off = nalloc(x_nv.len() * 4);
            let nidx_off = nalloc(idx.len() * 4);
            let nw13_off = nalloc(w13_p.len());
            let nw2_off = nalloc(w2_p.len());
            let ns13_off = nalloc(scale13.len() * 4);
            let ns2_off = nalloc(scale2.len() * 4);
            let ngc_off = nalloc(4);
            let nuc_off = nalloc(4);
            let nact_off = nalloc(m * inter_nv * 4);
            let ndst_off = nalloc(m * n_w2_nv * 4);
            let nbuf = dev
                .device
                .new_buffer(noff as u64, MTLResourceOptions::StorageModeShared);
            let write_nv = |at: usize, v: &[f32]| unsafe {
                std::ptr::copy_nonoverlapping(
                    v.as_ptr(),
                    (nbuf.contents() as *mut u8).add(at) as *mut f32,
                    v.len(),
                );
            };
            write_nv(nx_off, &x_nv);
            write_nv(nidx_off, &idx);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    w13_p.as_ptr(),
                    (nbuf.contents() as *mut u8).add(nw13_off),
                    w13_p.len(),
                );
                std::ptr::copy_nonoverlapping(
                    w2_p.as_ptr(),
                    (nbuf.contents() as *mut u8).add(nw2_off),
                    w2_p.len(),
                );
            }
            write_nv(ns13_off, &scale13);
            write_nv(ns2_off, &scale2);
            write_nv(ngc_off, &gc);
            write_nv(nuc_off, &uc);

            let cb_nv = dev.queue.new_command_buffer();
            let enc_nv = cb_nv
                .compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_moe_w13_swiglu_steel(
                enc_nv,
                kk,
                &nbuf,
                &nbuf,
                nx_off,
                nw13_off,
                nidx_off,
                ngc_off,
                nuc_off,
                nact_off,
                m,
                k_nv,
                inter_nv,
                ne,
                topk,
                QuantScheme::GgufNVFP4,
                Some((&nbuf, ns13_off)),
            );
            enc_nv.memory_barrier_buffers();
            encode_moe_grouped_steel(
                enc_nv,
                kk,
                &nbuf,
                &nbuf,
                nact_off,
                nw2_off,
                nidx_off,
                ndst_off,
                m,
                inter_nv,
                n_w2_nv,
                ne,
                1,
                true,
                true,
                false,
                QuantScheme::GgufNVFP4,
                Some((&nbuf, ns2_off)),
            );
            enc_nv.end_encoding();
            cb_nv.commit();
            cb_nv.wait_until_completed();
            assert!(cb_nv.error_string().is_none(), "{:?}", cb_nv.error_string());

            let got_nv = unsafe {
                std::slice::from_raw_parts(
                    (nbuf.contents() as *const u8).add(ndst_off) as *const f32,
                    m * n_w2_nv,
                )
            };
            let mut peak_nv = 0.0f32;
            let mut want_nv = vec![0.0f32; m * n_w2_nv];
            for r in 0..m {
                let e = idx[r] as usize;
                let xr = r / topk;
                let mut act = vec![0.0f32; inter_nv];
                for c in 0..inter_nv {
                    let mut g = 0.0f32;
                    let mut u = 0.0f32;
                    for j in 0..k_nv {
                        let xv = half::f16::from_f32(x_nv[xr * k_nv + j]).to_f32();
                        g += xv * w13_d[(e * n_w13_nv + c) * k_nv + j];
                        u += xv * w13_d[(e * n_w13_nv + inter_nv + c) * k_nv + j];
                    }
                    let gate = bf16(g * scale13[e]);
                    let up = bf16(u * scale13[e]);
                    let gcap = gc[0] * (gate / gc[0]).clamp(-15.0, 15.0).tanh();
                    let ucap = uc[0] * (up / uc[0]).clamp(-15.0, 15.0).tanh();
                    let sig = 1.0 / (1.0 + (-gate).exp());
                    act[c] = half::f16::from_f32(bf16((gcap * sig) * ucap)).to_f32();
                }
                for c in 0..n_w2_nv {
                    let mut acc = 0.0f32;
                    for j in 0..inter_nv {
                        acc += act[j] * w2_d[(e * n_w2_nv + c) * inter_nv + j];
                    }
                    let v = acc * scale2[e];
                    want_nv[r * n_w2_nv + c] = v;
                    peak_nv = peak_nv.max(v.abs());
                }
            }
            let tol_nv = 3e-3 * (1.0 + peak_nv);
            for i in 0..m * n_w2_nv {
                assert!(
                    (got_nv[i] - want_nv[i]).abs() <= tol_nv,
                    "nvfp4 steel w13+swiglu+w2[{i}] got {}, want {} (tol {tol_nv})",
                    got_nv[i],
                    want_nv[i]
                );
            }
        }
    }

    #[test]
    fn wave13a_pillar1_mps_f16_matches_steel_and_beats_latency() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        if !crate::mps_blas::mps_supports_matmul() {
            eprintln!("no MPSMatrixMultiplication; skipping");
            return;
        }
        let kk = crate::kernels::kernels();
        let Ok(scr) = kk.mps_f16_scratch() else {
            eprintln!("no mps_f16_scratch; skipping");
            return;
        };
        let _guard = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");

        let schemes = [
            (
                QuantScheme::GgufQ8_0,
                rlx_gguf::GgmlType::Q8_0,
                &kk.dequant_q8_0_f16_fast,
                64u64,
                &kk.q8_0_mm_steel_f16,
            ),
            (
                QuantScheme::GgufQ4K,
                rlx_gguf::GgmlType::Q4K,
                &kk.dequant_q4k_f16_fast,
                8u64,
                &kk.q4k_mm_steel_f16,
            ),
            (
                QuantScheme::GgufQ5K,
                rlx_gguf::GgmlType::Q5K,
                &kk.dequant_q5k_f16_fast,
                8u64,
                &kk.q5k_mm_steel_f16,
            ),
            (
                QuantScheme::GgufQ6K,
                rlx_gguf::GgmlType::Q6K,
                &kk.dequant_q6k_f16_fast,
                8u64,
                &kk.q6k_mm_steel_f16,
            ),
            (
                QuantScheme::GgufIQ4XS,
                rlx_gguf::GgmlType::IQ4XS,
                &kk.dequant_iq4xs_f16_fast,
                8u64,
                &kk.iq4_xs_mm_steel_f16,
            ),
        ];

        // Parity check across all 5 schemes at non-tile-aligned m=70, k=512, n=70 and m=512, k=2048, n=512
        for &(m, k, n) in &[
            (70usize, 512usize, 70usize),
            (512usize, 2048usize, 512usize),
        ] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.025)
                .collect();
            for &(scheme, ggml_ty, deq_pipe, blks_per_tg, steel_pipe) in &schemes {
                let raw_w: Vec<f32> = (0..n * k)
                    .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.03)
                    .collect();
                let packed = rlx_gguf::quantize(&raw_w, ggml_ty).unwrap();
                let mut off = 0usize;
                let mut alloc = |bytes: usize| {
                    let at = off;
                    off = align256(off + bytes);
                    at
                };
                let x_off = alloc(x.len() * 4);
                let w_off = alloc(packed.len());
                let dst_steel = alloc(m * n * 4);
                let dst_mps = alloc(m * n * 4);
                let buf = dev
                    .device
                    .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        x.as_ptr(),
                        (buf.contents() as *mut u8).add(x_off) as *mut f32,
                        x.len(),
                    );
                    std::ptr::copy_nonoverlapping(
                        packed.as_ptr(),
                        (buf.contents() as *mut u8).add(w_off),
                        packed.len(),
                    );
                }

                // 1. Run Steel F16
                let cb1 = dev.queue.new_command_buffer();
                let enc1 = cb1.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_steel_mm_wb(
                    enc1, steel_pipe, &buf, &buf, x_off, w_off, dst_steel, m, k, n,
                );
                enc1.end_encoding();
                cb1.commit();
                cb1.wait_until_completed();
                assert!(
                    cb1.error_string().is_none(),
                    "{scheme:?} steel: {:?}",
                    cb1.error_string()
                );

                // 2. Run Cast + Dequant F16 + MPS F16->F32
                let cb2 = dev.queue.new_command_buffer();
                {
                    let enc2 = cb2.compute_command_encoder_with_dispatch_type(
                        crate::mtl::MTLDispatchType::Serial,
                    );
                    enc2.set_compute_pipeline_state(&kk.cast_f32_to_f16_vec4);
                    enc2.set_buffer(0, Some(&buf), 0);
                    let x_u = x_off as u64;
                    let sx_u = 0u64;
                    let x_elems = (m * k) as u32;
                    enc2.set_bytes(1, 8, &x_u as *const u64 as *const _);
                    enc2.set_buffer(2, Some(scr), 0);
                    enc2.set_bytes(3, 8, &sx_u as *const u64 as *const _);
                    enc2.set_bytes(4, 4, &x_elems as *const u32 as *const _);
                    let threads = x_elems.div_ceil(4) as u64;
                    enc2.dispatch_threads(
                        crate::mtl::MTLSize {
                            width: threads,
                            height: 1,
                            depth: 1,
                        },
                        crate::mtl::MTLSize {
                            width: 256u64.min(threads).max(1),
                            height: 1,
                            depth: 1,
                        },
                    );
                    let blk_elems = scheme.gguf_block_size() as usize;
                    let num_blocks = (n * (k / blk_elems)) as u32;
                    enc2.set_compute_pipeline_state(deq_pipe);
                    enc2.set_buffer(0, Some(&buf), 0);
                    let w_u = w_off as u64;
                    let sw_u = crate::kernels::Kernels::MPS_F16_X_BYTES as u64;
                    enc2.set_bytes(1, 8, &w_u as *const u64 as *const _);
                    enc2.set_buffer(2, Some(scr), 0);
                    enc2.set_bytes(3, 8, &sw_u as *const u64 as *const _);
                    enc2.set_bytes(4, 4, &num_blocks as *const u32 as *const _);
                    enc2.dispatch_thread_groups(
                        crate::mtl::MTLSize {
                            width: (num_blocks as u64).div_ceil(blks_per_tg),
                            height: 1,
                            depth: 1,
                        },
                        crate::mtl::MTLSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    enc2.end_encoding();
                }
                crate::mps_blas::encode_mps_hgemm_f32out_bt_cols(
                    &cb2,
                    scr,
                    0,
                    scr,
                    crate::kernels::Kernels::MPS_F16_X_BYTES,
                    &buf,
                    dst_mps,
                    m,
                    k,
                    n,
                    0,
                    n,
                );
                cb2.commit();
                cb2.wait_until_completed();
                assert!(
                    cb2.error_string().is_none(),
                    "{scheme:?} mps: {:?}",
                    cb2.error_string()
                );

                let s_out = unsafe {
                    std::slice::from_raw_parts(
                        (buf.contents() as *const u8).add(dst_steel) as *const f32,
                        m * n,
                    )
                };
                let m_out = unsafe {
                    std::slice::from_raw_parts(
                        (buf.contents() as *const u8).add(dst_mps) as *const f32,
                        m * n,
                    )
                };
                let mut max_err = 0.0f32;
                let mut peak = 0.0f32;
                for i in 0..m * n {
                    assert!(
                        m_out[i].is_finite(),
                        "{scheme:?} mps produced non-finite at {i}"
                    );
                    max_err = max_err.max((s_out[i] - m_out[i]).abs());
                    peak = peak.max(s_out[i].abs());
                }
                let tol = 1e-2 * (1.0 + peak);
                assert!(
                    max_err <= tol,
                    "{scheme:?} m={m} k={k} n={n}: max_err={max_err} > tol={tol}"
                );
            }
        }

        // Microbench key Qwen4 prefill shapes locally
        let bench_shapes = [
            (
                QuantScheme::GgufQ5K,
                rlx_gguf::GgmlType::Q5K,
                &kk.dequant_q5k_f16_fast,
                8u64,
                &kk.q5k_mm_steel_f16,
                512usize,
                2048usize,
                8192usize,
            ),
            (
                QuantScheme::GgufQ8_0,
                rlx_gguf::GgmlType::Q8_0,
                &kk.dequant_q8_0_f16_fast,
                64u64,
                &kk.q8_0_mm_steel_f16,
                512usize,
                4096usize,
                2048usize,
            ),
            (
                QuantScheme::GgufQ6K,
                rlx_gguf::GgmlType::Q6K,
                &kk.dequant_q6k_f16_fast,
                8u64,
                &kk.q6k_mm_steel_f16,
                512usize,
                256usize,
                8192usize,
            ),
        ];
        for &(scheme, ggml_ty, deq_pipe, blks_per_tg, steel_pipe, m, k, n) in &bench_shapes {
            let x = vec![0.1f32; m * k];
            let raw_row = vec![0.05f32; k];
            let packed_row = rlx_gguf::quantize(&raw_row, ggml_ty).unwrap();
            let packed_len = packed_row.len() * n;
            let mut off = 0usize;
            let mut alloc = |bytes: usize| {
                let at = off;
                off = align256(off + bytes);
                at
            };
            let x_off = alloc(x.len() * 4);
            let w_off = alloc(packed_len);
            let dst_off = alloc(m * n * 4);
            let buf = dev
                .device
                .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    x.as_ptr(),
                    (buf.contents() as *mut u8).add(x_off) as *mut f32,
                    x.len(),
                );
                let wp = (buf.contents() as *mut u8).add(w_off);
                for r in 0..n {
                    std::ptr::copy_nonoverlapping(
                        packed_row.as_ptr(),
                        wp.add(r * packed_row.len()),
                        packed_row.len(),
                    );
                }
            }
            let blk_elems = scheme.gguf_block_size() as usize;
            let blk_bytes = scheme.gguf_block_bytes() as usize;
            let row_bytes = (k / blk_elems) * blk_bytes;
            let tile_rows = (crate::kernels::Kernels::MPS_F16_W_BYTES / 2 / k).max(1);

            let run_steel = || {
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_steel_mm_wb(enc, steel_pipe, &buf, &buf, x_off, w_off, dst_off, m, k, n);
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            };
            let run_mps = || {
                let cb = dev.queue.new_command_buffer();
                let x_elems = (m * k) as u32;
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                enc.set_compute_pipeline_state(&kk.cast_f32_to_f16_vec4);
                enc.set_buffer(0, Some(&buf), 0);
                let x_u = x_off as u64;
                let sx_u = 0u64;
                enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
                enc.set_buffer(2, Some(scr), 0);
                enc.set_bytes(3, 8, &sx_u as *const u64 as *const _);
                enc.set_bytes(4, 4, &x_elems as *const u32 as *const _);
                let threads = x_elems.div_ceil(4) as u64;
                enc.dispatch_threads(
                    crate::mtl::MTLSize {
                        width: threads,
                        height: 1,
                        depth: 1,
                    },
                    crate::mtl::MTLSize {
                        width: 256u64.min(threads).max(1),
                        height: 1,
                        depth: 1,
                    },
                );
                let mut n0 = 0usize;
                let mut first = true;
                while n0 < n {
                    let t = tile_rows.min(n - n0);
                    let num_blocks = (t * (k / blk_elems)) as u32;
                    let e_cur = if first {
                        first = false;
                        enc
                    } else {
                        cb.compute_command_encoder_with_dispatch_type(
                            crate::mtl::MTLDispatchType::Serial,
                        )
                    };
                    e_cur.set_compute_pipeline_state(deq_pipe);
                    e_cur.set_buffer(0, Some(&buf), 0);
                    let w_u = (w_off + n0 * row_bytes) as u64;
                    let sw_u = crate::kernels::Kernels::MPS_F16_X_BYTES as u64;
                    e_cur.set_bytes(1, 8, &w_u as *const u64 as *const _);
                    e_cur.set_buffer(2, Some(scr), 0);
                    e_cur.set_bytes(3, 8, &sw_u as *const u64 as *const _);
                    e_cur.set_bytes(4, 4, &num_blocks as *const u32 as *const _);
                    e_cur.dispatch_thread_groups(
                        crate::mtl::MTLSize {
                            width: (num_blocks as u64).div_ceil(blks_per_tg),
                            height: 1,
                            depth: 1,
                        },
                        crate::mtl::MTLSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    e_cur.end_encoding();
                    crate::mps_blas::encode_mps_hgemm_f32out_bt_cols(
                        &cb,
                        scr,
                        0,
                        scr,
                        crate::kernels::Kernels::MPS_F16_X_BYTES,
                        &buf,
                        dst_off,
                        m,
                        k,
                        n,
                        n0,
                        t,
                    );
                    n0 += t;
                }
                cb.commit();
                cb.wait_until_completed();
            };

            run_steel();
            run_mps();
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                run_steel();
            }
            let steel_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
            let t1 = std::time::Instant::now();
            for _ in 0..5 {
                run_mps();
            }
            let mps_ms = t1.elapsed().as_secs_f64() * 1000.0 / 5.0;
            eprintln!(
                "[pillar1-bench] {scheme:?} m={m} k={k} n={n}: steel_f16={steel_ms:.3} ms vs mps_f16={mps_ms:.3} ms ({:.2}x)",
                steel_ms / mps_ms
            );
        }
    }

    #[test]
    fn wave13a_pillar2_gdn_chunk32_matches_sg_and_beats_latency() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let kk = crate::kernels::kernels();
        let n = 128usize;
        for &(s, h, use_carry) in &[
            (32usize, 4usize, false),
            (50usize, 4usize, true),
            (128usize, 8usize, false),
            (512usize, 32usize, false),
            (512usize, 32usize, true),
        ] {
            let b = 1usize;
            let qkv_len = b * s * h * n;
            let gb_len = b * s * h;
            let st_len = b * h * n * n;

            let mut q = vec![0.0f32; qkv_len];
            let mut k_vec = vec![0.0f32; qkv_len];
            let mut v = vec![0.0f32; qkv_len];
            for step in 0..s {
                for hi in 0..h {
                    let base = (step * h + hi) * n;
                    let mut nq = 0.0f32;
                    let mut nk = 0.0f32;
                    for d in 0..n {
                        let qv = (((step * 17 + hi * 31 + d * 7) % 53) as f32 - 26.0) * 0.03;
                        let kv = (((step * 13 + hi * 19 + d * 11) % 47) as f32 - 23.0) * 0.03;
                        let vv = (((step * 23 + hi * 29 + d * 5) % 41) as f32 - 20.0) * 0.04;
                        q[base + d] = qv;
                        k_vec[base + d] = kv;
                        v[base + d] = vv;
                        nq += qv * qv;
                        nk += kv * kv;
                    }
                    let iq = 1.0 / (nq.sqrt() + 1e-6);
                    let ik = 1.0 / (nk.sqrt() + 1e-6);
                    for d in 0..n {
                        q[base + d] *= iq;
                        k_vec[base + d] *= ik;
                    }
                }
            }
            let g: Vec<f32> = (0..gb_len)
                .map(|i| -0.01 - 2.99 * ((i * 37 % 100) as f32 / 100.0))
                .collect();
            let beta: Vec<f32> = (0..gb_len)
                .map(|i| 0.05 + 0.90 * ((i * 43 % 100) as f32 / 100.0))
                .collect();
            let st_init: Vec<f32> = if use_carry {
                (0..st_len)
                    .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.01)
                    .collect()
            } else {
                vec![0.0f32; st_len]
            };

            let mut off = 0usize;
            let mut alloc = |bytes: usize| {
                let at = off;
                off = align256(off + bytes);
                at
            };
            let q_off = alloc(q.len() * 4);
            let k_off = alloc(k_vec.len() * 4);
            let v_off = alloc(v.len() * 4);
            let g_off = alloc(g.len() * 4);
            let beta_off = alloc(beta.len() * 4);
            let st_sg_off = alloc(st_len * 4);
            let st_c_off = alloc(st_len * 4);
            let dst_sg_off = alloc(qkv_len * 4);
            let dst_c_off = alloc(qkv_len * 4);
            let buf = dev
                .device
                .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
            let write_f32 = |at: usize, data: &[f32]| unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    (buf.contents() as *mut u8).add(at) as *mut f32,
                    data.len(),
                );
            };
            write_f32(q_off, &q);
            write_f32(k_off, &k_vec);
            write_f32(v_off, &v);
            write_f32(g_off, &g);
            write_f32(beta_off, &beta);
            write_f32(st_sg_off, &st_init);
            write_f32(st_c_off, &st_init);

            // Run baseline gated_delta_net_sg
            {
                let _dis = rlx_ir::env::scoped("RLX_METAL_GDN_CHUNK_DISABLE", "1");
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_gated_delta_net(
                    enc, kk, &buf, q_off, k_off, v_off, g_off, beta_off, st_sg_off, dst_sg_off,
                    b as u32, s as u32, h as u32, n as u32, use_carry, false, false,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert!(
                    cb.error_string().is_none(),
                    "gdn sg error: {:?}",
                    cb.error_string()
                );
            }

            // Run chunk32
            {
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_gated_delta_net(
                    enc, kk, &buf, q_off, k_off, v_off, g_off, beta_off, st_c_off, dst_c_off,
                    b as u32, s as u32, h as u32, n as u32, use_carry, false, false,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert!(
                    cb.error_string().is_none(),
                    "gdn chunk32 error: {:?}",
                    cb.error_string()
                );
            }

            let dst_sg = unsafe {
                std::slice::from_raw_parts(
                    (buf.contents() as *const u8).add(dst_sg_off) as *const f32,
                    qkv_len,
                )
            };
            let dst_c = unsafe {
                std::slice::from_raw_parts(
                    (buf.contents() as *const u8).add(dst_c_off) as *const f32,
                    qkv_len,
                )
            };
            let st_sg = unsafe {
                std::slice::from_raw_parts(
                    (buf.contents() as *const u8).add(st_sg_off) as *const f32,
                    st_len,
                )
            };
            let st_c = unsafe {
                std::slice::from_raw_parts(
                    (buf.contents() as *const u8).add(st_c_off) as *const f32,
                    st_len,
                )
            };

            let mut max_dst_err = 0.0f32;
            for i in 0..qkv_len {
                assert!(dst_c[i].is_finite(), "dst_c non-finite at {i}");
                max_dst_err = max_dst_err.max((dst_sg[i] - dst_c[i]).abs());
            }
            let mut max_st_err = 0.0f32;
            for i in 0..st_len {
                assert!(st_c[i].is_finite(), "st_c non-finite at {i}");
                max_st_err = max_st_err.max((st_sg[i] - st_c[i]).abs());
            }
            assert!(
                max_dst_err <= 5e-3 && max_st_err <= 5e-3,
                "s={s} h={h} carry={use_carry}: max_dst_err={max_dst_err} max_st_err={max_st_err}"
            );

            if s == 512 && h == 32 && !use_carry {
                let run_sg = || {
                    let _dis = rlx_ir::env::scoped("RLX_METAL_GDN_CHUNK_DISABLE", "1");
                    let cb = dev.queue.new_command_buffer();
                    let enc = cb.compute_command_encoder_with_dispatch_type(
                        crate::mtl::MTLDispatchType::Serial,
                    );
                    encode_gated_delta_net(
                        enc, kk, &buf, q_off, k_off, v_off, g_off, beta_off, st_sg_off, dst_sg_off,
                        b as u32, s as u32, h as u32, n as u32, false, false, false,
                    );
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                };
                let run_chunk = || {
                    let cb = dev.queue.new_command_buffer();
                    let enc = cb.compute_command_encoder_with_dispatch_type(
                        crate::mtl::MTLDispatchType::Serial,
                    );
                    encode_gated_delta_net(
                        enc, kk, &buf, q_off, k_off, v_off, g_off, beta_off, st_c_off, dst_c_off,
                        b as u32, s as u32, h as u32, n as u32, false, false, false,
                    );
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                };
                run_sg();
                run_chunk();
                let t0 = std::time::Instant::now();
                for _ in 0..5 {
                    run_sg();
                }
                let sg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
                let t1 = std::time::Instant::now();
                for _ in 0..5 {
                    run_chunk();
                }
                let chunk_ms = t1.elapsed().as_secs_f64() * 1000.0 / 5.0;
                eprintln!(
                    "[pillar2-bench] GDN s=512 h=32 n=128: sg={sg_ms:.3} ms vs chunk32={chunk_ms:.3} ms ({:.2}x), dst_err={max_dst_err:.2e} st_err={max_st_err:.2e}",
                    sg_ms / chunk_ms
                );
            }
        }
    }

    #[test]
    fn wave13a_pillar3_moe_bm16_matches_cpu_and_beats_bm32() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let kk = crate::kernels::kernels();
        let _steel = rlx_ir::env::scoped("RLX_METAL_MOE_STEEL", "1");
        let _bm16 = rlx_ir::env::scoped("RLX_METAL_MOE_PREFILL_BM16", "1");

        // Varied expert counts: e0=0, e1=1, e2=7, e3=16, e4=17, e5=33 -> total 74 (>= 64), plus junk bucket
        let mut idx_vec = Vec::new();
        for &(e, cnt) in &[(1usize, 1usize), (2, 7), (3, 16), (4, 17), (5, 33)] {
            for _ in 0..cnt {
                idx_vec.push(e as f32);
            }
        }
        // Check direct_topk=8 with seq=16 -> m=128 covering counts >= 0..33 across 6 experts
        let topk = 8usize;
        let seq = 16usize;
        let m = seq * topk; // 128
        assert!(idx_vec.len() <= m);
        // Deterministic pattern hitting expert 0=0 times, 1=1, 2=7, 3=16, 4=17, 5=33, remaining on 6 & 7
        let mut expert_idx = vec![0.0f32; m];
        let mut pos = 0usize;
        for &(e, cnt) in &[(1usize, 1usize), (2, 7), (3, 16), (4, 17), (5, 33)] {
            for _ in 0..cnt {
                expert_idx[pos] = e as f32;
                pos += 1;
            }
        }
        while pos < m {
            expert_idx[pos] = (6 + (pos % 2)) as f32;
            pos += 1;
        }
        let ne = 8usize;
        let k = 256usize;
        let inter = 256usize;
        let n_w2 = 256usize;

        let mut wg_p = Vec::new();
        let mut wg_d = Vec::new();
        let mut wu_p = Vec::new();
        let mut wu_d = Vec::new();
        let mut w2_p = Vec::new();
        let mut w2_d = Vec::new();
        for e in 0..ne {
            let rg: Vec<f32> = (0..inter * k)
                .map(|i| (((i * 11 + e * 7 + 3) % 31) as f32 - 15.0) * 0.03)
                .collect();
            let ru: Vec<f32> = (0..inter * k)
                .map(|i| (((i * 13 + e * 5 + 1) % 29) as f32 - 14.0) * 0.03)
                .collect();
            let r2: Vec<f32> = (0..n_w2 * inter)
                .map(|i| (((i * 17 + e * 3 + 5) % 27) as f32 - 13.0) * 0.03)
                .collect();
            let pg = rlx_gguf::quantize(&rg, rlx_gguf::GgmlType::IQ4XS).unwrap();
            let pu = rlx_gguf::quantize(&ru, rlx_gguf::GgmlType::IQ4XS).unwrap();
            let p2 = rlx_gguf::quantize(&r2, rlx_gguf::GgmlType::Q4K).unwrap();
            let dg = rlx_gguf::iq_dequant::dequant_iq4_xs(&pg, inter * k).unwrap();
            let du = rlx_gguf::iq_dequant::dequant_iq4_xs(&pu, inter * k).unwrap();
            let d2 = rlx_gguf::dequant_q4_k(&p2, n_w2 * inter).unwrap();
            wg_p.extend_from_slice(&pg);
            wg_d.extend_from_slice(&dg);
            wu_p.extend_from_slice(&pu);
            wu_d.extend_from_slice(&du);
            w2_p.extend_from_slice(&p2);
            w2_d.extend_from_slice(&d2);
        }

        let x_seq: Vec<f32> = (0..seq * k)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let mut off = 0usize;
        let mut alloc = |bytes: usize| {
            let at = off;
            off = align256(off + bytes);
            at
        };
        let x_off = alloc(x_seq.len() * 4);
        let idx_off = alloc(expert_idx.len() * 4);
        let wg_off = alloc(wg_p.len());
        let wu_off = alloc(wu_p.len());
        let w2_off = alloc(w2_p.len());
        let act_f32_off = alloc(m * inter * 4);
        let act_f16_off = alloc(m * inter * 4);
        let dst_off = alloc(m * n_w2 * 4);
        let dst_iq_off = alloc(m * inter * 4);
        let buf = dev
            .device
            .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                x_seq.as_ptr(),
                (buf.contents() as *mut u8).add(x_off) as *mut f32,
                x_seq.len(),
            );
            std::ptr::copy_nonoverlapping(
                expert_idx.as_ptr(),
                (buf.contents() as *mut u8).add(idx_off) as *mut f32,
                expert_idx.len(),
            );
            std::ptr::copy_nonoverlapping(
                wg_p.as_ptr(),
                (buf.contents() as *mut u8).add(wg_off),
                wg_p.len(),
            );
            std::ptr::copy_nonoverlapping(
                wu_p.as_ptr(),
                (buf.contents() as *mut u8).add(wu_off),
                wu_p.len(),
            );
            std::ptr::copy_nonoverlapping(
                w2_p.as_ptr(),
                (buf.contents() as *mut u8).add(w2_off),
                w2_p.len(),
            );
        }

        // Execute:
        // (1) Fused Gate+Up+SwiGLU F32 output
        // (2) Standalone IQ4XS BM16 (`wg_off`)
        // (3) Fused Gate+Up+SwiGLU F16 output -> chained Q4K BM16 down (`x_is_f16=true, skip_plan=true`)
        let cb = dev.queue.new_command_buffer();
        let enc =
            cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
        encode_moe_gate_up_swiglu_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            wg_off,
            wu_off,
            idx_off,
            act_f32_off,
            m,
            k,
            inter,
            ne,
            topk,
            false,
            QuantScheme::GgufIQ4XS,
        );
        enc.memory_barrier_buffers();
        encode_moe_grouped_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            wg_off,
            idx_off,
            dst_iq_off,
            m,
            k,
            inter,
            ne,
            topk,
            false,
            false,
            true,
            QuantScheme::GgufIQ4XS,
            None,
        );
        enc.memory_barrier_buffers();
        encode_moe_gate_up_swiglu_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            wg_off,
            wu_off,
            idx_off,
            act_f16_off,
            m,
            k,
            inter,
            ne,
            topk,
            true,
            QuantScheme::GgufIQ4XS,
        );
        enc.memory_barrier_buffers();
        encode_moe_grouped_steel(
            enc,
            kk,
            &buf,
            &buf,
            act_f16_off,
            w2_off,
            idx_off,
            dst_off,
            m,
            inter,
            n_w2,
            ne,
            1,
            true,
            true,
            true,
            QuantScheme::GgufQ4K,
            None,
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert!(
            cb.error_string().is_none(),
            "pillar3 cb error: {:?}",
            cb.error_string()
        );

        let got_act = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(act_f32_off) as *const f32,
                m * inter,
            )
        };
        let got_iq = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(dst_iq_off) as *const f32,
                m * inter,
            )
        };
        let got_dst = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(dst_off) as *const f32,
                m * n_w2,
            )
        };

        let mut max_act_err = 0.0f32;
        let mut max_iq_err = 0.0f32;
        let mut max_dst_err = 0.0f32;
        let mut peak_act = 0.0f32;
        let mut peak_iq = 0.0f32;
        let mut peak_dst = 0.0f32;
        for r in 0..m {
            let e = expert_idx[r] as usize;
            let xr = r / topk;
            let mut act_ref = vec![0.0f32; inter];
            for c in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..k {
                    let xv = x_seq[xr * k + j];
                    g += xv * wg_d[(e * inter + c) * k + j];
                    u += xv * wu_d[(e * inter + c) * k + j];
                }
                let idx = r * inter + c;
                max_iq_err = max_iq_err.max((got_iq[idx] - g).abs());
                peak_iq = peak_iq.max(g.abs());
                let y = (g / (1.0 + (-g).clamp(-88.0, 88.0).exp())) * u;
                act_ref[c] = half::f16::from_f32(y).to_f32();
                max_act_err = max_act_err.max((got_act[idx] - y).abs());
                peak_act = peak_act.max(y.abs());
            }
            for c in 0..n_w2 {
                let mut acc = 0.0f32;
                for j in 0..inter {
                    acc += act_ref[j] * w2_d[(e * n_w2 + c) * inter + j];
                }
                let idx = r * n_w2 + c;
                max_dst_err = max_dst_err.max((got_dst[idx] - acc).abs());
                peak_dst = peak_dst.max(acc.abs());
            }
        }
        assert!(
            max_iq_err <= 1e-2 * (1.0 + peak_iq),
            "iq4xs bm16 max_err={max_iq_err} peak={peak_iq}"
        );
        assert!(
            max_act_err <= 1e-2 * (1.0 + peak_act),
            "gate+up+swiglu bm16 max_err={max_act_err} peak={peak_act}"
        );
        assert!(
            max_dst_err <= 1e-2 * (1.0 + peak_dst),
            "chained q4k bm16 max_err={max_dst_err} peak={peak_dst}"
        );

        // Timing comparison on Qwen4 MoE shapes: m=4096, e=256, k=2048/512
        let bm = 4096usize;
        let bne = 256usize;
        let b_seq = 512usize;
        let b_topk = 8usize;
        let bk = 2048usize;
        let bi = 512usize;
        let bx = vec![0.1f32; b_seq * bk];
        let bidx: Vec<f32> = (0..bm).map(|r| ((r * 37 + 13) % bne) as f32).collect();
        let raw_iq_blk =
            rlx_gguf::quantize(&vec![0.05f32; 256], rlx_gguf::GgmlType::IQ4XS).unwrap();
        let raw_q4_blk = rlx_gguf::quantize(&vec![0.05f32; 256], rlx_gguf::GgmlType::Q4K).unwrap();
        let wg_slab = (bk * bi) / 256 * raw_iq_blk.len();
        let w2_slab = (bi * bk) / 256 * raw_q4_blk.len();
        let mut boff = 0usize;
        let mut balloc = |bytes: usize| {
            let at = boff;
            boff = align256(boff + bytes);
            at
        };
        let bx_off = balloc(bx.len() * 4);
        let bidx_off = balloc(bidx.len() * 4);
        let bwg_off = balloc(bne * wg_slab);
        let bwu_off = balloc(bne * wg_slab);
        let bw2_off = balloc(bne * w2_slab);
        let ba1_off = balloc(bm * bi * 4);
        let ba2_off = balloc(bm * bi * 4);
        let ba3_off = balloc(bm * bi * 4);
        let bdst_off = balloc(bm * bk * 4);
        let bbuf = dev
            .device
            .new_buffer(boff as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bx.as_ptr(),
                (bbuf.contents() as *mut u8).add(bx_off) as *mut f32,
                bx.len(),
            );
            std::ptr::copy_nonoverlapping(
                bidx.as_ptr(),
                (bbuf.contents() as *mut u8).add(bidx_off) as *mut f32,
                bidx.len(),
            );
            let base_p = bbuf.contents() as *mut u8;
            for b in 0..(bne * wg_slab / raw_iq_blk.len()) {
                std::ptr::copy_nonoverlapping(
                    raw_iq_blk.as_ptr(),
                    base_p.add(bwg_off + b * raw_iq_blk.len()),
                    raw_iq_blk.len(),
                );
                std::ptr::copy_nonoverlapping(
                    raw_iq_blk.as_ptr(),
                    base_p.add(bwu_off + b * raw_iq_blk.len()),
                    raw_iq_blk.len(),
                );
            }
            for b in 0..(bne * w2_slab / raw_q4_blk.len()) {
                std::ptr::copy_nonoverlapping(
                    raw_q4_blk.as_ptr(),
                    base_p.add(bw2_off + b * raw_q4_blk.len()),
                    raw_q4_blk.len(),
                );
            }
        }

        let run_bm32 = || {
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                bx_off,
                bwg_off,
                bidx_off,
                ba1_off,
                bm,
                bk,
                bi,
                bne,
                b_topk,
                false,
                false,
                false,
                QuantScheme::GgufIQ4XS,
                None,
            );
            enc.memory_barrier_buffers();
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                bx_off,
                bwu_off,
                bidx_off,
                ba2_off,
                bm,
                bk,
                bi,
                bne,
                b_topk,
                false,
                true,
                false,
                QuantScheme::GgufIQ4XS,
                None,
            );
            enc.memory_barrier_buffers();
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                ba1_off,
                bw2_off,
                bidx_off,
                bdst_off,
                bm,
                bi,
                bk,
                bne,
                1,
                false,
                true,
                false,
                QuantScheme::GgufQ4K,
                None,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        let run_bm16 = || {
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_moe_gate_up_swiglu_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                bx_off,
                bwg_off,
                bwu_off,
                bidx_off,
                ba3_off,
                bm,
                bk,
                bi,
                bne,
                b_topk,
                true,
                QuantScheme::GgufIQ4XS,
            );
            enc.memory_barrier_buffers();
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                ba3_off,
                bw2_off,
                bidx_off,
                bdst_off,
                bm,
                bi,
                bk,
                bne,
                1,
                true,
                true,
                true,
                QuantScheme::GgufQ4K,
                None,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        run_bm32();
        run_bm16();
        let t0 = std::time::Instant::now();
        for _ in 0..3 {
            run_bm32();
        }
        let bm32_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let t1 = std::time::Instant::now();
        for _ in 0..3 {
            run_bm16();
        }
        let bm16_ms = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
        eprintln!(
            "[pillar3-bench] MoE m=4096 e=256 (gate+up+down): bm32={bm32_ms:.3} ms vs bm16_fused={bm16_ms:.3} ms ({:.2}x)",
            bm32_ms / bm16_ms
        );
    }

    #[test]
    fn wave13b_pillar1_moe_bm32_parity_and_bench() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let kk = crate::kernels::kernels();
        let _steel = rlx_ir::env::scoped("RLX_METAL_MOE_STEEL", "1");
        let _bm16 = rlx_ir::env::scoped("RLX_METAL_MOE_PREFILL_BM16", "0");
        let _bk64 = rlx_ir::env::scoped("RLX_METAL_MOE_COALESCED_BK64", "1");

        // Non-uniform expert counts: e0=0, e1=1, e2=7, e3=15, e4=16, e5=17, e6=25, e7=32, e8=33, e9=49 (sum=195 <= 200)
        let topk = 8usize;
        let seq = 25usize;
        let m = seq * topk; // 200
        let ne = 10usize;
        let mut expert_idx = vec![0.0f32; m];
        let mut pos = 0usize;
        for &(e, cnt) in &[
            (1usize, 1usize),
            (2, 7),
            (3, 15),
            (4, 16),
            (5, 17),
            (6, 25),
            (7, 32),
            (8, 33),
            (9, 49),
        ] {
            for _ in 0..cnt {
                expert_idx[pos] = e as f32;
                pos += 1;
            }
        }
        while pos < m {
            expert_idx[pos] = 9.0;
            pos += 1;
        }
        let k = 256usize;
        let inter = 256usize;
        let n_w2 = 256usize;

        let mut wg_p = Vec::new();
        let mut wg_d = Vec::new();
        let mut wu_p = Vec::new();
        let mut wu_d = Vec::new();
        let mut w2_p = Vec::new();
        let mut w2_d = Vec::new();
        let mut scales = Vec::new();
        for e in 0..ne {
            let rg: Vec<f32> = (0..inter * k)
                .map(|i| (((i * 11 + e * 7 + 3) % 31) as f32 - 15.0) * 0.03)
                .collect();
            let ru: Vec<f32> = (0..inter * k)
                .map(|i| (((i * 13 + e * 5 + 1) % 29) as f32 - 14.0) * 0.03)
                .collect();
            let r2: Vec<f32> = (0..n_w2 * inter)
                .map(|i| (((i * 17 + e * 3 + 5) % 27) as f32 - 13.0) * 0.03)
                .collect();
            let pg = rlx_gguf::quantize(&rg, rlx_gguf::GgmlType::IQ4XS).unwrap();
            let pu = rlx_gguf::quantize(&ru, rlx_gguf::GgmlType::IQ4XS).unwrap();
            let p2 = rlx_gguf::quantize(&r2, rlx_gguf::GgmlType::Q4K).unwrap();
            wg_d.extend_from_slice(&rlx_gguf::iq_dequant::dequant_iq4_xs(&pg, inter * k).unwrap());
            wu_d.extend_from_slice(&rlx_gguf::iq_dequant::dequant_iq4_xs(&pu, inter * k).unwrap());
            w2_d.extend_from_slice(&rlx_gguf::dequant_q4_k(&p2, n_w2 * inter).unwrap());
            wg_p.extend_from_slice(&pg);
            wu_p.extend_from_slice(&pu);
            w2_p.extend_from_slice(&p2);
            scales.push(0.75 + 0.05 * e as f32);
        }

        let x_seq: Vec<f32> = (0..seq * k)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let x_full: Vec<f32> = (0..m * k)
            .map(|i| x_seq[(i / (topk * k)) * k + (i % k)])
            .collect();
        let mut off = 0usize;
        let mut alloc = |bytes: usize| {
            let at = off;
            off = align256(off + bytes);
            at
        };
        let x_off = alloc(x_seq.len() * 4);
        let x_full_off = alloc(x_full.len() * 4);
        let idx_off = alloc(expert_idx.len() * 4);
        let wg_off = alloc(wg_p.len());
        let wu_off = alloc(wu_p.len());
        let w2_off = alloc(w2_p.len());
        let scale_off = alloc(scales.len() * 4);
        let act_f32_off = alloc(m * inter * 4);
        let act_f16_off = alloc(m * inter * 4);
        let dst_off = alloc(m * n_w2 * 4);
        let dst_iq_off = alloc(m * inter * 4);
        let dst_t1_off = alloc(m * inter * 4);
        let buf = dev
            .device
            .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                x_seq.as_ptr(),
                (buf.contents() as *mut u8).add(x_off) as *mut f32,
                x_seq.len(),
            );
            std::ptr::copy_nonoverlapping(
                x_full.as_ptr(),
                (buf.contents() as *mut u8).add(x_full_off) as *mut f32,
                x_full.len(),
            );
            std::ptr::copy_nonoverlapping(
                expert_idx.as_ptr(),
                (buf.contents() as *mut u8).add(idx_off) as *mut f32,
                expert_idx.len(),
            );
            std::ptr::copy_nonoverlapping(
                wg_p.as_ptr(),
                (buf.contents() as *mut u8).add(wg_off),
                wg_p.len(),
            );
            std::ptr::copy_nonoverlapping(
                wu_p.as_ptr(),
                (buf.contents() as *mut u8).add(wu_off),
                wu_p.len(),
            );
            std::ptr::copy_nonoverlapping(
                w2_p.as_ptr(),
                (buf.contents() as *mut u8).add(w2_off),
                w2_p.len(),
            );
            std::ptr::copy_nonoverlapping(
                scales.as_ptr(),
                (buf.contents() as *mut u8).add(scale_off) as *mut f32,
                scales.len(),
            );
        }

        let cb = dev.queue.new_command_buffer();
        let enc =
            cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
        encode_moe_gate_up_swiglu_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            wg_off,
            wu_off,
            idx_off,
            act_f32_off,
            m,
            k,
            inter,
            ne,
            topk,
            false,
            QuantScheme::GgufIQ4XS,
        );
        enc.memory_barrier_buffers();
        encode_moe_grouped_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            wg_off,
            idx_off,
            dst_iq_off,
            m,
            k,
            inter,
            ne,
            topk,
            false,
            false,
            false,
            QuantScheme::GgufIQ4XS,
            None,
        );
        enc.memory_barrier_buffers();
        encode_moe_grouped_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_full_off,
            wg_off,
            idx_off,
            dst_t1_off,
            m,
            k,
            inter,
            ne,
            1,
            false,
            false,
            false,
            QuantScheme::GgufIQ4XS,
            None,
        );
        enc.memory_barrier_buffers();
        encode_moe_gate_up_swiglu_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            wg_off,
            wu_off,
            idx_off,
            act_f16_off,
            m,
            k,
            inter,
            ne,
            topk,
            true,
            QuantScheme::GgufIQ4XS,
        );
        enc.memory_barrier_buffers();
        encode_moe_grouped_steel(
            enc,
            kk,
            &buf,
            &buf,
            act_f16_off,
            w2_off,
            idx_off,
            dst_off,
            m,
            inter,
            n_w2,
            ne,
            1,
            true,
            true,
            false,
            QuantScheme::GgufQ4K,
            Some((&buf, scale_off)),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert!(
            cb.error_string().is_none(),
            "wave13b pillar1 cb error: {:?}",
            cb.error_string()
        );

        let got_act = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(act_f32_off) as *const f32,
                m * inter,
            )
        };
        let got_iq = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(dst_iq_off) as *const f32,
                m * inter,
            )
        };
        let got_t1 = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(dst_t1_off) as *const f32,
                m * inter,
            )
        };
        let got_dst = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(dst_off) as *const f32,
                m * n_w2,
            )
        };

        let (mut max_act_err, mut max_iq_err, mut max_t1_err, mut max_dst_err) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut peak_act, mut peak_iq, mut peak_dst) = (0.0f32, 0.0f32, 0.0f32);
        for r in 0..m {
            let e = expert_idx[r] as usize;
            let xr = r / topk;
            let mut act_ref = vec![0.0f32; inter];
            for c in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..k {
                    let xv = x_seq[xr * k + j];
                    g += xv * wg_d[(e * inter + c) * k + j];
                    u += xv * wu_d[(e * inter + c) * k + j];
                }
                let idx = r * inter + c;
                max_iq_err = max_iq_err.max((got_iq[idx] - g).abs());
                max_t1_err = max_t1_err.max((got_t1[idx] - g).abs());
                peak_iq = peak_iq.max(g.abs());
                let y = (g / (1.0 + (-g).clamp(-88.0, 88.0).exp())) * u;
                act_ref[c] = half::f16::from_f32(y).to_f32();
                max_act_err = max_act_err.max((got_act[idx] - y).abs());
                peak_act = peak_act.max(y.abs());
            }
            for c in 0..n_w2 {
                let mut acc = 0.0f32;
                for j in 0..inter {
                    acc += act_ref[j] * w2_d[(e * n_w2 + c) * inter + j];
                }
                acc *= scales[e];
                let idx = r * n_w2 + c;
                max_dst_err = max_dst_err.max((got_dst[idx] - acc).abs());
                peak_dst = peak_dst.max(acc.abs());
            }
        }
        assert!(
            max_iq_err <= 1e-2 * (1.0 + peak_iq),
            "iq4xs bm32 bk64 max_err={max_iq_err} peak={peak_iq}"
        );
        assert!(
            max_t1_err <= 1e-2 * (1.0 + peak_iq),
            "iq4xs bm32 bk64 topk=1 max_err={max_t1_err} peak={peak_iq}"
        );
        assert!(
            max_act_err <= 1e-2 * (1.0 + peak_act),
            "gate+up+swiglu bm32 max_err={max_act_err} peak={peak_act}"
        );
        assert!(
            max_dst_err <= 1e-2 * (1.0 + peak_dst),
            "chained q4k bm32 bk64 max_err={max_dst_err} peak={peak_dst}"
        );

        // Realistic non-uniform m=4096 e=256 routing (counts 6..26, mean 16, ~50% > 16)
        let bm = 4096usize;
        let bne = 256usize;
        let b_seq = 512usize;
        let b_topk = 8usize;
        let bk = 2048usize;
        let bi = 512usize;
        let bx = vec![0.1f32; b_seq * bk];
        let mut bidx = Vec::with_capacity(bm);
        for e in 0..bne {
            let cnt = 6 + ((e * 20) / 255) + if e % 2 == 1 { 0 } else { 0 };
            for _ in 0..cnt {
                if bidx.len() < bm {
                    bidx.push(e as f32);
                }
            }
        }
        while bidx.len() < bm {
            bidx.push((bidx.len() % bne) as f32);
        }
        let raw_iq_blk =
            rlx_gguf::quantize(&vec![0.05f32; 256], rlx_gguf::GgmlType::IQ4XS).unwrap();
        let raw_q4_blk = rlx_gguf::quantize(&vec![0.05f32; 256], rlx_gguf::GgmlType::Q4K).unwrap();
        let wg_slab = (bk * bi) / 256 * raw_iq_blk.len();
        let w2_slab = (bi * bk) / 256 * raw_q4_blk.len();
        let mut boff = 0usize;
        let mut balloc = |bytes: usize| {
            let at = boff;
            boff = align256(boff + bytes);
            at
        };
        let bx_off = balloc(bx.len() * 4);
        let bidx_off = balloc(bidx.len() * 4);
        let bwg_off = balloc(bne * wg_slab);
        let bwu_off = balloc(bne * wg_slab);
        let bw2_off = balloc(bne * w2_slab);
        let ba1_off = balloc(bm * bi * 4);
        let ba2_off = balloc(bm * bi * 4);
        let ba3_off = balloc(bm * bi * 4);
        let bdst_off = balloc(bm * bk * 4);
        let bbuf = dev
            .device
            .new_buffer(boff as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bx.as_ptr(),
                (bbuf.contents() as *mut u8).add(bx_off) as *mut f32,
                bx.len(),
            );
            std::ptr::copy_nonoverlapping(
                bidx.as_ptr(),
                (bbuf.contents() as *mut u8).add(bidx_off) as *mut f32,
                bidx.len(),
            );
            let base_p = bbuf.contents() as *mut u8;
            for b in 0..(bne * wg_slab / raw_iq_blk.len()) {
                std::ptr::copy_nonoverlapping(
                    raw_iq_blk.as_ptr(),
                    base_p.add(bwg_off + b * raw_iq_blk.len()),
                    raw_iq_blk.len(),
                );
                std::ptr::copy_nonoverlapping(
                    raw_iq_blk.as_ptr(),
                    base_p.add(bwu_off + b * raw_iq_blk.len()),
                    raw_iq_blk.len(),
                );
            }
            for b in 0..(bne * w2_slab / raw_q4_blk.len()) {
                std::ptr::copy_nonoverlapping(
                    raw_q4_blk.as_ptr(),
                    base_p.add(bw2_off + b * raw_q4_blk.len()),
                    raw_q4_blk.len(),
                );
            }
        }

        let run_12e = || {
            let _g1 = rlx_ir::env::scoped("RLX_METAL_MOE_PREFILL_BM16", "0");
            let _g2 = rlx_ir::env::scoped("RLX_METAL_MOE_COALESCED_BK64", "0");
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                bx_off,
                bwg_off,
                bidx_off,
                ba1_off,
                bm,
                bk,
                bi,
                bne,
                b_topk,
                false,
                false,
                false,
                QuantScheme::GgufIQ4XS,
                None,
            );
            enc.memory_barrier_buffers();
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                bx_off,
                bwu_off,
                bidx_off,
                ba2_off,
                bm,
                bk,
                bi,
                bne,
                b_topk,
                false,
                true,
                false,
                QuantScheme::GgufIQ4XS,
                None,
            );
            enc.memory_barrier_buffers();
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                ba1_off,
                bw2_off,
                bidx_off,
                bdst_off,
                bm,
                bi,
                bk,
                bne,
                1,
                false,
                true,
                false,
                QuantScheme::GgufQ4K,
                None,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        let run_13a = || {
            let _g1 = rlx_ir::env::scoped("RLX_METAL_MOE_PREFILL_BM16", "1");
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_moe_gate_up_swiglu_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                bx_off,
                bwg_off,
                bwu_off,
                bidx_off,
                ba3_off,
                bm,
                bk,
                bi,
                bne,
                b_topk,
                true,
                QuantScheme::GgufIQ4XS,
            );
            enc.memory_barrier_buffers();
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                ba3_off,
                bw2_off,
                bidx_off,
                bdst_off,
                bm,
                bi,
                bk,
                bne,
                1,
                true,
                true,
                true,
                QuantScheme::GgufQ4K,
                None,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        let run_13b = || {
            let _g1 = rlx_ir::env::scoped("RLX_METAL_MOE_PREFILL_BM16", "0");
            let _g2 = rlx_ir::env::scoped("RLX_METAL_MOE_COALESCED_BK64", "1");
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_moe_gate_up_swiglu_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                bx_off,
                bwg_off,
                bwu_off,
                bidx_off,
                ba3_off,
                bm,
                bk,
                bi,
                bne,
                b_topk,
                true,
                QuantScheme::GgufIQ4XS,
            );
            enc.memory_barrier_buffers();
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                ba3_off,
                bw2_off,
                bidx_off,
                bdst_off,
                bm,
                bi,
                bk,
                bne,
                1,
                true,
                true,
                false,
                QuantScheme::GgufQ4K,
                None,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        run_12e();
        run_13a();
        run_13b();
        let t0 = std::time::Instant::now();
        for _ in 0..3 {
            run_12e();
        }
        let ms_12e = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let t1 = std::time::Instant::now();
        for _ in 0..3 {
            run_13a();
        }
        let ms_13a = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let t2 = std::time::Instant::now();
        for _ in 0..3 {
            run_13b();
        }
        let ms_13b = t2.elapsed().as_secs_f64() * 1000.0 / 3.0;
        eprintln!(
            "[wave13b-pillar1] non-uniform MoE m=4096 e=256 (gate+up+down): 12e={ms_12e:.3} ms vs 13a={ms_13a:.3} ms vs 13b={ms_13b:.3} ms ({:.2}x vs 12e, {:.2}x vs 13a)",
            ms_12e / ms_13b,
            ms_13a / ms_13b
        );
    }

    #[test]
    fn wave13c_pillar1_bm16_bk32_parity_and_bench() {
        let Some(dev) = crate::device::metal_device() else {
            return;
        };
        let kk = crate::kernels::kernels();
        let _g_bm16 = rlx_ir::env::scoped("RLX_METAL_MOE_PREFILL_BM16", "1");
        let _g_bk32 = rlx_ir::env::scoped("RLX_METAL_MOE_GROUPED_BK32", "1");
        let _g_steel = rlx_ir::env::scoped("RLX_METAL_MOE_STEEL", "1");
        let align256 = |v: usize| (v + 255) & !255;

        // Edge-case expert counts 0..49 across IQ4_XS and Q4_K (topk=4, non-aligned n)
        let num_experts = 11usize;
        let k_dim = 256usize;
        let inter = 256usize;
        let n_w2 = 131usize;
        let topk = 4usize;
        let counts = [0usize, 1, 7, 8, 9, 15, 16, 17, 32, 49, 2];
        let total_rows: usize = counts.iter().sum();
        assert!(total_rows.is_multiple_of(topk));
        let seq = total_rows / topk;

        let mut eidx_u32 = Vec::with_capacity(total_rows);
        for (e, &cnt) in counts.iter().enumerate() {
            for _ in 0..cnt {
                eidx_u32.push(e as u32);
            }
        }
        // Interleave deterministically so sorted routing exercises scatter + gather
        for i in 0..total_rows {
            let j = (i * 7 + 3) % total_rows;
            eidx_u32.swap(i, j);
        }
        let eidx_f32: Vec<f32> = eidx_u32.iter().map(|&e| e as f32).collect();

        let x_in: Vec<f32> = (0..seq * k_dim)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.025)
            .collect();
        let w_iq_elems = num_experts * inter * k_dim;
        let wg_raw_src: Vec<f32> = (0..w_iq_elems)
            .map(|i| (((i * 13 + 7) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let wu_raw_src: Vec<f32> = (0..w_iq_elems)
            .map(|i| (((i * 17 + 11) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let w2_elems = num_experts * n_w2 * inter;
        let w2_raw_src: Vec<f32> = (0..w2_elems)
            .map(|i| (((i * 23 + 3) % 79) as f32 - 39.0) * 0.02)
            .collect();
        let scales: Vec<f32> = (0..num_experts).map(|e| 0.5 + 0.07 * e as f32).collect();

        let wg_q = rlx_gguf::quantize(&wg_raw_src, rlx_gguf::GgmlType::IQ4XS).unwrap();
        let wu_q = rlx_gguf::quantize(&wu_raw_src, rlx_gguf::GgmlType::IQ4XS).unwrap();
        let w2_q = rlx_gguf::quantize(&w2_raw_src, rlx_gguf::GgmlType::Q4K).unwrap();
        let wg_d = rlx_gguf::iq_dequant::dequant_iq4_xs(&wg_q, w_iq_elems).unwrap();
        let wu_d = rlx_gguf::iq_dequant::dequant_iq4_xs(&wu_q, w_iq_elems).unwrap();
        let w2_d = rlx_gguf::dequant_q4_k(&w2_q, w2_elems).unwrap();

        let mut off = 0usize;
        let mut alloc = |bytes: usize| {
            let at = off;
            off = align256(off + bytes);
            at
        };
        let x_off = alloc(x_in.len() * 4);
        let idx_off = alloc(eidx_f32.len() * 4);
        let wg_off = alloc(wg_q.len());
        let wu_off = alloc(wu_q.len());
        let w2_off = alloc(w2_q.len());
        let sc_off = alloc(scales.len() * 4);
        let standalone_off = alloc(total_rows * inter * 4);
        let act_f16_off = alloc(total_rows * inter * 2);
        let dst_off = alloc(total_rows * n_w2 * 4);
        let buf = dev
            .device
            .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            let p = buf.contents() as *mut u8;
            std::ptr::copy_nonoverlapping(x_in.as_ptr(), p.add(x_off) as *mut f32, x_in.len());
            std::ptr::copy_nonoverlapping(
                eidx_f32.as_ptr(),
                p.add(idx_off) as *mut f32,
                eidx_f32.len(),
            );
            std::ptr::copy_nonoverlapping(wg_q.as_ptr(), p.add(wg_off), wg_q.len());
            std::ptr::copy_nonoverlapping(wu_q.as_ptr(), p.add(wu_off), wu_q.len());
            std::ptr::copy_nonoverlapping(w2_q.as_ptr(), p.add(w2_off), w2_q.len());
            std::ptr::copy_nonoverlapping(scales.as_ptr(), p.add(sc_off) as *mut f32, scales.len());
        }

        let cb = dev.queue.new_command_buffer();
        let enc =
            cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
        encode_moe_grouped_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            wg_off,
            idx_off,
            standalone_off,
            total_rows,
            k_dim,
            inter,
            num_experts,
            topk,
            false,
            false,
            true,
            QuantScheme::GgufIQ4XS,
            None,
        );
        enc.memory_barrier_buffers();
        encode_moe_gate_up_swiglu_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            wg_off,
            wu_off,
            idx_off,
            act_f16_off,
            total_rows,
            k_dim,
            inter,
            num_experts,
            topk,
            true,
            QuantScheme::GgufIQ4XS,
        );
        enc.memory_barrier_buffers();
        encode_moe_grouped_steel(
            enc,
            kk,
            &buf,
            &buf,
            act_f16_off,
            w2_off,
            idx_off,
            dst_off,
            total_rows,
            inter,
            n_w2,
            num_experts,
            1,
            true,
            true,
            true,
            QuantScheme::GgufQ4K,
            Some((&buf, sc_off)),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let got_standalone = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(standalone_off) as *const f32,
                total_rows * inter,
            )
        };
        let got_act_h = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(act_f16_off) as *const half::f16,
                total_rows * inter,
            )
        };
        let got_dst = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(dst_off) as *const f32,
                total_rows * n_w2,
            )
        };

        let mut max_iq_err = 0.0f32;
        let mut peak_iq = 0.0f32;
        let mut max_act_err = 0.0f32;
        let mut peak_act = 0.0f32;
        let mut max_dst_err = 0.0f32;
        let mut peak_dst = 0.0f32;
        for r in 0..total_rows {
            let e = eidx_u32[r] as usize;
            let xr = &x_in[(r / topk) * k_dim..(r / topk + 1) * k_dim];
            let mut act_ref = vec![0.0f32; inter];
            for c in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..k_dim {
                    g += xr[j] * wg_d[(e * inter + c) * k_dim + j];
                    u += xr[j] * wu_d[(e * inter + c) * k_dim + j];
                }
                let idx = r * inter + c;
                max_iq_err = max_iq_err.max((got_standalone[idx] - g).abs());
                peak_iq = peak_iq.max(g.abs());
                let sw = (g / (1.0f32 + (-g).exp())) * u;
                act_ref[c] = half::f16::from_f32(sw).to_f32();
                max_act_err = max_act_err.max((got_act_h[idx].to_f32() - sw).abs());
                peak_act = peak_act.max(sw.abs());
            }
            for c in 0..n_w2 {
                let mut acc = 0.0f32;
                for j in 0..inter {
                    acc += act_ref[j] * w2_d[(e * n_w2 + c) * inter + j];
                }
                acc *= scales[e];
                let idx = r * n_w2 + c;
                max_dst_err = max_dst_err.max((got_dst[idx] - acc).abs());
                peak_dst = peak_dst.max(acc.abs());
            }
        }
        assert!(
            max_iq_err <= 1e-2 * (1.0 + peak_iq),
            "iq4xs bm16 bk32 max_err={max_iq_err} peak={peak_iq}"
        );
        assert!(
            max_act_err <= 1e-2 * (1.0 + peak_act),
            "gate+up+swiglu bm16 bk32 max_err={max_act_err} peak={peak_act}"
        );
        assert!(
            max_dst_err <= 1e-2 * (1.0 + peak_dst),
            "chained q4k bm16 bk32 max_err={max_dst_err} peak={peak_dst}"
        );

        // Microbench: non-uniform m=4096 e=256 (gate+up+down): 13a (bm16_bk64) vs 13b (bm32_bk64) vs 13c (bm16_bk32)
        let bm = 4096usize;
        let bne = 256usize;
        let b_seq = 512usize;
        let b_topk = 8usize;
        let bk = 2048usize;
        let bi = 512usize;
        let bx = vec![0.1f32; b_seq * bk];
        let mut bidx = Vec::with_capacity(bm);
        for e in 0..bne {
            let cnt = 6 + ((e * 20) / 255);
            for _ in 0..cnt {
                if bidx.len() < bm {
                    bidx.push(e as f32);
                }
            }
        }
        while bidx.len() < bm {
            bidx.push((bidx.len() % bne) as f32);
        }
        let raw_iq_blk =
            rlx_gguf::quantize(&vec![0.05f32; 256], rlx_gguf::GgmlType::IQ4XS).unwrap();
        let raw_q4_blk = rlx_gguf::quantize(&vec![0.05f32; 256], rlx_gguf::GgmlType::Q4K).unwrap();
        let wg_slab = (bk * bi) / 256 * raw_iq_blk.len();
        let w2_slab = (bi * bk) / 256 * raw_q4_blk.len();
        let mut boff = 0usize;
        let mut balloc = |bytes: usize| {
            let at = boff;
            boff = align256(boff + bytes);
            at
        };
        let bx_off = balloc(bx.len() * 4);
        let bidx_off = balloc(bidx.len() * 4);
        let bwg_off = balloc(bne * wg_slab);
        let bwu_off = balloc(bne * wg_slab);
        let bw2_off = balloc(bne * w2_slab);
        let ba3_off = balloc(bm * bi * 2);
        let bdst_off = balloc(bm * bk * 4);
        let bbuf = dev
            .device
            .new_buffer(boff as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bx.as_ptr(),
                (bbuf.contents() as *mut u8).add(bx_off) as *mut f32,
                bx.len(),
            );
            std::ptr::copy_nonoverlapping(
                bidx.as_ptr(),
                (bbuf.contents() as *mut u8).add(bidx_off) as *mut f32,
                bidx.len(),
            );
            let base_p = bbuf.contents() as *mut u8;
            for b in 0..(bne * wg_slab / raw_iq_blk.len()) {
                std::ptr::copy_nonoverlapping(
                    raw_iq_blk.as_ptr(),
                    base_p.add(bwg_off + b * raw_iq_blk.len()),
                    raw_iq_blk.len(),
                );
                std::ptr::copy_nonoverlapping(
                    raw_iq_blk.as_ptr(),
                    base_p.add(bwu_off + b * raw_iq_blk.len()),
                    raw_iq_blk.len(),
                );
            }
            for b in 0..(bne * w2_slab / raw_q4_blk.len()) {
                std::ptr::copy_nonoverlapping(
                    raw_q4_blk.as_ptr(),
                    base_p.add(bw2_off + b * raw_q4_blk.len()),
                    raw_q4_blk.len(),
                );
            }
        }
        let run_cfg = |bm16_v: &str, bk32_v: &str, bm16_arg: bool| {
            let _g1 = rlx_ir::env::scoped("RLX_METAL_MOE_PREFILL_BM16", bm16_v);
            let _g2 = rlx_ir::env::scoped("RLX_METAL_MOE_GROUPED_BK32", bk32_v);
            let _g3 = rlx_ir::env::scoped("RLX_METAL_MOE_COALESCED_BK64", "1");
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_moe_gate_up_swiglu_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                bx_off,
                bwg_off,
                bwu_off,
                bidx_off,
                ba3_off,
                bm,
                bk,
                bi,
                bne,
                b_topk,
                true,
                QuantScheme::GgufIQ4XS,
            );
            enc.memory_barrier_buffers();
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                ba3_off,
                bw2_off,
                bidx_off,
                bdst_off,
                bm,
                bi,
                bk,
                bne,
                1,
                true,
                true,
                bm16_arg,
                QuantScheme::GgufQ4K,
                None,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        run_cfg("1", "0", true);
        run_cfg("0", "0", false);
        run_cfg("1", "1", true);
        let t0 = std::time::Instant::now();
        for _ in 0..3 {
            run_cfg("1", "0", true);
        }
        let ms_13a = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let t1 = std::time::Instant::now();
        for _ in 0..3 {
            run_cfg("0", "0", false);
        }
        let ms_13b = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let t2 = std::time::Instant::now();
        for _ in 0..3 {
            run_cfg("1", "1", true);
        }
        let ms_13c = t2.elapsed().as_secs_f64() * 1000.0 / 3.0;
        eprintln!(
            "[wave13c-pillar1] non-uniform MoE m=4096 e=256 (gate+up+down): 13a(bm16_bk64)={ms_13a:.3} ms vs 13b(bm32_bk64)={ms_13b:.3} ms vs 13c(bm16_bk32)={ms_13c:.3} ms ({:.2}x vs 13a, {:.2}x vs 13b)",
            ms_13a / ms_13c,
            ms_13b / ms_13c
        );
    }

    #[test]
    fn wave13b_pillar2_dense_parity_and_bench() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let kk = crate::kernels::kernels();
        let Ok(scr) = kk.mps_f16_scratch() else {
            eprintln!("no mps_f16_scratch; skipping");
            return;
        };
        let _guard = rlx_ir::env::scoped("RLX_METAL_STEEL_GEMM", "1");

        // 1. Narrow Q8_0 parity check (n=4, 13, 32) against CPU ref
        for &(m, k, n) in &[(70usize, 512usize, 4usize), (70, 512, 13), (128, 512, 32)] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.025)
                .collect();
            let raw_w: Vec<f32> = (0..n * k)
                .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.03)
                .collect();
            let packed = rlx_gguf::quantize(&raw_w, rlx_gguf::GgmlType::Q8_0).unwrap();
            let deq_w = rlx_gguf::dequant_q8_0(&packed, n * k).unwrap();
            let mut off = 0usize;
            let mut alloc = |bytes: usize| {
                let at = off;
                off = align256(off + bytes);
                at
            };
            let x_off = alloc(x.len() * 4);
            let w_off = alloc(packed.len());
            let dst_off = alloc(m * n * 4);
            let buf = dev
                .device
                .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    x.as_ptr(),
                    (buf.contents() as *mut u8).add(x_off) as *mut f32,
                    x.len(),
                );
                std::ptr::copy_nonoverlapping(
                    packed.as_ptr(),
                    (buf.contents() as *mut u8).add(w_off),
                    packed.len(),
                );
            }
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_q8_0_mm_narrow_f16_wb(enc, kk, &buf, &buf, x_off, w_off, dst_off, m, k, n);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(
                cb.error_string().is_none(),
                "narrow cb: {:?}",
                cb.error_string()
            );
            let got = unsafe {
                std::slice::from_raw_parts(
                    (buf.contents() as *const u8).add(dst_off) as *const f32,
                    m * n,
                )
            };
            let mut max_err = 0.0f32;
            let mut peak = 0.0f32;
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f32;
                    for j in 0..k {
                        acc += x[r * k + j] * deq_w[c * k + j];
                    }
                    max_err = max_err.max((got[r * n + c] - acc).abs());
                    peak = peak.max(acc.abs());
                }
            }
            assert!(
                max_err <= 2e-2 * (1.0 + peak),
                "q8 narrow m={m} k={k} n={n}: max_err={max_err} peak={peak}"
            );
        }

        // 2. Microbench 8 Qwen4 dense shapes: Steel (coalesced) vs MPS F16 vs Narrow Q8
        let shapes = [
            (
                "Q5K 512x2048x8192 (8.59G)",
                QuantScheme::GgufQ5K,
                rlx_gguf::GgmlType::Q5K,
                &kk.dequant_q5k_f16_fast,
                8u64,
                &kk.q5k_mm_steel_f16,
                512usize,
                2048usize,
                8192usize,
            ),
            (
                "Q8  512x4096x2048 (4.29G)",
                QuantScheme::GgufQ8_0,
                rlx_gguf::GgmlType::Q8_0,
                &kk.dequant_q8_0_f16_fast,
                64u64,
                &kk.q8_0_mm_steel_f16,
                512,
                4096,
                2048,
            ),
            (
                "Q5K 512x2048x4096 (4.29G)",
                QuantScheme::GgufQ5K,
                rlx_gguf::GgmlType::Q5K,
                &kk.dequant_q5k_f16_fast,
                8u64,
                &kk.q5k_mm_steel_f16,
                512,
                2048,
                4096,
            ),
            (
                "Q8  512x8192x256  (1.07G)",
                QuantScheme::GgufQ8_0,
                rlx_gguf::GgmlType::Q8_0,
                &kk.dequant_q8_0_f16_fast,
                64u64,
                &kk.q8_0_mm_steel_f16,
                512,
                8192,
                256,
            ),
            (
                "Q6K 512x256x8192  (1.07G)",
                QuantScheme::GgufQ6K,
                rlx_gguf::GgmlType::Q6K,
                &kk.dequant_q6k_f16_fast,
                8u64,
                &kk.q6k_mm_steel_f16,
                512,
                256,
                8192,
            ),
            (
                "Q8  512x2048x512  (0.54G)",
                QuantScheme::GgufQ8_0,
                rlx_gguf::GgmlType::Q8_0,
                &kk.dequant_q8_0_f16_fast,
                64u64,
                &kk.q8_0_mm_steel_f16,
                512,
                2048,
                512,
            ),
            (
                "Q8  512x8192x4   narrow",
                QuantScheme::GgufQ8_0,
                rlx_gguf::GgmlType::Q8_0,
                &kk.dequant_q8_0_f16_fast,
                64u64,
                &kk.q8_0_mm_steel_f16,
                512,
                8192,
                4,
            ),
            (
                "Q8  512x2048x32  narrow",
                QuantScheme::GgufQ8_0,
                rlx_gguf::GgmlType::Q8_0,
                &kk.dequant_q8_0_f16_fast,
                64u64,
                &kk.q8_0_mm_steel_f16,
                512,
                2048,
                32,
            ),
        ];
        for &(label, scheme, ggml_ty, deq_pipe, blks_per_tg, steel_pipe, m, k, n) in &shapes {
            let x = vec![0.1f32; m * k];
            let raw_row = vec![0.05f32; k];
            let packed_row = rlx_gguf::quantize(&raw_row, ggml_ty).unwrap();
            let packed_len = packed_row.len() * n;
            let mut off = 0usize;
            let mut alloc = |bytes: usize| {
                let at = off;
                off = align256(off + bytes);
                at
            };
            let x_off = alloc(x.len() * 4);
            let w_off = alloc(packed_len);
            let dst_off = alloc(m * n * 4);
            let buf = dev
                .device
                .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    x.as_ptr(),
                    (buf.contents() as *mut u8).add(x_off) as *mut f32,
                    x.len(),
                );
                let wp = (buf.contents() as *mut u8).add(w_off);
                for r in 0..n {
                    std::ptr::copy_nonoverlapping(
                        packed_row.as_ptr(),
                        wp.add(r * packed_row.len()),
                        packed_row.len(),
                    );
                }
            }
            let run_steel = || {
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_steel_mm_wb(enc, steel_pipe, &buf, &buf, x_off, w_off, dst_off, m, k, n);
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            };
            run_steel();
            let t0 = std::time::Instant::now();
            for _ in 0..3 {
                run_steel();
            }
            let steel_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;

            if n >= 64 {
                let blk_elems = scheme.gguf_block_size() as usize;
                let blk_bytes = scheme.gguf_block_bytes() as usize;
                let row_bytes = (k / blk_elems) * blk_bytes;
                let tile_rows = (crate::kernels::Kernels::MPS_F16_W_BYTES / 2 / k).max(1);
                let run_mps = || {
                    let cb = dev.queue.new_command_buffer();
                    let x_elems = (m * k) as u32;
                    let enc = cb.compute_command_encoder_with_dispatch_type(
                        crate::mtl::MTLDispatchType::Serial,
                    );
                    enc.set_compute_pipeline_state(&kk.cast_f32_to_f16_vec4);
                    enc.set_buffer(0, Some(&buf), 0);
                    let x_u = x_off as u64;
                    let sx_u = 0u64;
                    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
                    enc.set_buffer(2, Some(scr), 0);
                    enc.set_bytes(3, 8, &sx_u as *const u64 as *const _);
                    enc.set_bytes(4, 4, &x_elems as *const u32 as *const _);
                    let threads = x_elems.div_ceil(4) as u64;
                    enc.dispatch_threads(
                        crate::mtl::MTLSize {
                            width: threads,
                            height: 1,
                            depth: 1,
                        },
                        crate::mtl::MTLSize {
                            width: 256u64.min(threads).max(1),
                            height: 1,
                            depth: 1,
                        },
                    );
                    let mut n0 = 0usize;
                    let mut first = true;
                    while n0 < n {
                        let t = tile_rows.min(n - n0);
                        let num_blocks = (t * (k / blk_elems)) as u32;
                        let e_cur = if first {
                            first = false;
                            enc
                        } else {
                            cb.compute_command_encoder_with_dispatch_type(
                                crate::mtl::MTLDispatchType::Serial,
                            )
                        };
                        e_cur.set_compute_pipeline_state(deq_pipe);
                        e_cur.set_buffer(0, Some(&buf), 0);
                        let w_u = (w_off + n0 * row_bytes) as u64;
                        let sw_u = crate::kernels::Kernels::MPS_F16_X_BYTES as u64;
                        e_cur.set_bytes(1, 8, &w_u as *const u64 as *const _);
                        e_cur.set_buffer(2, Some(scr), 0);
                        e_cur.set_bytes(3, 8, &sw_u as *const u64 as *const _);
                        e_cur.set_bytes(4, 4, &num_blocks as *const u32 as *const _);
                        e_cur.dispatch_thread_groups(
                            crate::mtl::MTLSize {
                                width: (num_blocks as u64).div_ceil(blks_per_tg),
                                height: 1,
                                depth: 1,
                            },
                            crate::mtl::MTLSize {
                                width: 256,
                                height: 1,
                                depth: 1,
                            },
                        );
                        e_cur.end_encoding();
                        crate::mps_blas::encode_mps_hgemm_f32out_bt_cols(
                            &cb,
                            scr,
                            0,
                            scr,
                            crate::kernels::Kernels::MPS_F16_X_BYTES,
                            &buf,
                            dst_off,
                            m,
                            k,
                            n,
                            n0,
                            t,
                        );
                        n0 += t;
                    }
                    cb.commit();
                    cb.wait_until_completed();
                };
                run_mps();
                let t1 = std::time::Instant::now();
                for _ in 0..3 {
                    run_mps();
                }
                let mps_ms = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
                eprintln!(
                    "[wave13b-pillar2] {label}: steel_coal={steel_ms:.3} ms vs mps_f16={mps_ms:.3} ms (ratio={:.2}x)",
                    steel_ms / mps_ms
                );
            } else {
                let run_narrow = || {
                    let cb = dev.queue.new_command_buffer();
                    let enc = cb.compute_command_encoder_with_dispatch_type(
                        crate::mtl::MTLDispatchType::Serial,
                    );
                    encode_q8_0_mm_narrow_f16_wb(
                        enc, kk, &buf, &buf, x_off, w_off, dst_off, m, k, n,
                    );
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                };
                run_narrow();
                let t1 = std::time::Instant::now();
                for _ in 0..3 {
                    run_narrow();
                }
                let narrow_ms = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
                eprintln!(
                    "[wave13b-pillar2] {label}: steel_coal={steel_ms:.3} ms vs narrow_q8={narrow_ms:.3} ms ({:.2}x)",
                    steel_ms / narrow_ms
                );
            }
        }
    }

    #[test]
    fn wave13b_pillar4_fa2_d256_parity_and_bench() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let kk = crate::kernels::kernels();
        let d = 256usize;
        let b = 1usize;

        // Parity vs sdpa_long across Qwen4-like and edge prefill shapes
        for &(seq, kv_seq, heads, kv_heads, mask_kind, bhsd) in &[
            (17usize, 17usize, 4usize, 2usize, 1u32, 0u32),
            (512usize, 512usize, 4usize, 2usize, 1u32, 0u32),
            (512usize, 1536usize, 4usize, 2usize, 1u32, 0u32),
            (512usize, 1536usize, 4usize, 2usize, 1u32, 1u32),
            (64usize, 128usize, 4usize, 2usize, 2u32, 0u32),
        ] {
            let q_len = b * seq * heads * d;
            let kv_len = b * kv_seq * kv_heads * d;
            let m_len = if mask_kind == 2 { b * kv_seq } else { 4 };
            let q: Vec<f32> = (0..q_len)
                .map(|i| (((i * 13 + 5) % 41) as f32 - 20.0) * 0.03)
                .collect();
            let k_vec: Vec<f32> = (0..kv_len)
                .map(|i| (((i * 17 + 3) % 37) as f32 - 18.0) * 0.03)
                .collect();
            let v: Vec<f32> = (0..kv_len)
                .map(|i| (((i * 19 + 7) % 31) as f32 - 15.0) * 0.03)
                .collect();
            let mask: Vec<f32> = (0..m_len)
                .map(|i| if (i % 5) != 0 { 1.0 } else { 0.0 })
                .collect();

            let mut off = 0usize;
            let mut alloc = |bytes: usize| {
                let at = off;
                off = align256(off + bytes);
                at
            };
            let q_off = alloc(q.len() * 4);
            let k_off = alloc(k_vec.len() * 4);
            let v_off = alloc(v.len() * 4);
            let m_off = alloc(mask.len() * 4);
            let o_ref_off = alloc(q_len * 4);
            let o_fa2_off = alloc(q_len * 4);
            let buf = dev
                .device
                .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    q.as_ptr(),
                    (buf.contents() as *mut u8).add(q_off) as *mut f32,
                    q.len(),
                );
                std::ptr::copy_nonoverlapping(
                    k_vec.as_ptr(),
                    (buf.contents() as *mut u8).add(k_off) as *mut f32,
                    k_vec.len(),
                );
                std::ptr::copy_nonoverlapping(
                    v.as_ptr(),
                    (buf.contents() as *mut u8).add(v_off) as *mut f32,
                    v.len(),
                );
                std::ptr::copy_nonoverlapping(
                    mask.as_ptr(),
                    (buf.contents() as *mut u8).add(m_off) as *mut f32,
                    mask.len(),
                );
            }

            {
                let _g1 = rlx_ir::env::scoped("RLX_METAL_PREFILL_FA2", "0");
                let _g2 = rlx_ir::env::scoped("RLX_METAL_PREFILL_HD256", "0");
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_sdpa(
                    enc,
                    kk,
                    &buf,
                    q_off,
                    k_off,
                    v_off,
                    m_off,
                    o_ref_off,
                    b as u32,
                    seq as u32,
                    heads as u32,
                    kv_heads as u32,
                    d as u32,
                    d as u32,
                    crate::thunk::HalfFlag::F32,
                    seq as u32,
                    mask_kind,
                    0,
                    kv_seq as u32,
                    kv_seq as u32,
                    bhsd,
                    0.0,
                    0.0,
                    false,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert!(
                    cb.error_string().is_none(),
                    "sdpa_long err: {:?}",
                    cb.error_string()
                );
            }
            {
                let _g1 = rlx_ir::env::scoped("RLX_METAL_PREFILL_FA2", "1");
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_sdpa(
                    enc,
                    kk,
                    &buf,
                    q_off,
                    k_off,
                    v_off,
                    m_off,
                    o_fa2_off,
                    b as u32,
                    seq as u32,
                    heads as u32,
                    kv_heads as u32,
                    d as u32,
                    d as u32,
                    crate::thunk::HalfFlag::F32,
                    seq as u32,
                    mask_kind,
                    0,
                    kv_seq as u32,
                    kv_seq as u32,
                    bhsd,
                    0.0,
                    0.0,
                    false,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert!(
                    cb.error_string().is_none(),
                    "fa2_d256 err: {:?}",
                    cb.error_string()
                );
            }

            let out_ref = unsafe {
                std::slice::from_raw_parts(
                    (buf.contents() as *const u8).add(o_ref_off) as *const f32,
                    q_len,
                )
            };
            let out_fa2 = unsafe {
                std::slice::from_raw_parts(
                    (buf.contents() as *const u8).add(o_fa2_off) as *const f32,
                    q_len,
                )
            };
            let mut max_err = 0.0f32;
            for i in 0..q_len {
                assert!(out_fa2[i].is_finite(), "fa2_d256 non-finite at {i}");
                max_err = max_err.max((out_ref[i] - out_fa2[i]).abs());
            }
            assert!(
                max_err <= 2e-3,
                "fa2_d256 seq={seq} kv_seq={kv_seq} mask={mask_kind} bhsd={bhsd}: max_err={max_err}"
            );
        }

        // Microbench: seq=512, kv_seq=1536, heads=16, kv_heads=2, D=256 (1 Qwen4 attention layer)
        let (seq, kv_seq, heads, kv_heads) = (512usize, 1536usize, 16usize, 2usize);
        let q_len = b * seq * heads * d;
        let kv_len = b * kv_seq * kv_heads * d;
        let mut off = 0usize;
        let mut alloc = |bytes: usize| {
            let at = off;
            off = align256(off + bytes);
            at
        };
        let q_off = alloc(q_len * 4);
        let k_off = alloc(kv_len * 4);
        let v_off = alloc(kv_len * 4);
        let m_off = alloc(16);
        let o_off = alloc(q_len * 4);
        let buf = dev
            .device
            .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            let p = buf.contents() as *mut f32;
            for i in 0..(off / 4) {
                *p.add(i) = 0.05;
            }
        }
        let run_hd256 = || {
            let _g1 = rlx_ir::env::scoped("RLX_METAL_PREFILL_FA2", "0");
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_sdpa(
                enc,
                kk,
                &buf,
                q_off,
                k_off,
                v_off,
                m_off,
                o_off,
                1,
                seq as u32,
                heads as u32,
                kv_heads as u32,
                d as u32,
                d as u32,
                crate::thunk::HalfFlag::F32,
                seq as u32,
                1,
                0,
                kv_seq as u32,
                kv_seq as u32,
                0,
                0.0,
                0.0,
                false,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        let run_fa2 = || {
            let _g1 = rlx_ir::env::scoped("RLX_METAL_PREFILL_FA2", "1");
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_sdpa(
                enc,
                kk,
                &buf,
                q_off,
                k_off,
                v_off,
                m_off,
                o_off,
                1,
                seq as u32,
                heads as u32,
                kv_heads as u32,
                d as u32,
                d as u32,
                crate::thunk::HalfFlag::F32,
                seq as u32,
                1,
                0,
                kv_seq as u32,
                kv_seq as u32,
                0,
                0.0,
                0.0,
                false,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        run_hd256();
        run_fa2();
        let t0 = std::time::Instant::now();
        for _ in 0..3 {
            run_hd256();
        }
        let hd256_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let t1 = std::time::Instant::now();
        for _ in 0..3 {
            run_fa2();
        }
        let fa2_ms = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
        eprintln!(
            "[wave13b-pillar4] SDPA seq=512 kv=1536 h=16 kv_h=2 d=256: hd256={hd256_ms:.3} ms vs fa2_bk32={fa2_ms:.3} ms ({:.2}x)",
            hd256_ms / fa2_ms
        );

        // Wave 13D Pillar 3: mask_kind == 3 (additive 4D mask with dead tiles & finite biases) parity + bench
        {
            let m_seq = 19usize;
            let m_kv = 35usize;
            let m_h = 4usize;
            let m_kvh = 2usize;
            let m_d = 256usize;
            let qv: Vec<f32> = (0..m_seq * m_h * m_d)
                .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.04)
                .collect();
            let kv: Vec<f32> = (0..m_kv * m_kvh * m_d)
                .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.04)
                .collect();
            let vv: Vec<f32> = (0..m_kv * m_kvh * m_d)
                .map(|i| (((i * 19 + 7) % 37) as f32 - 18.0) * 0.04)
                .collect();
            let mut mv = vec![-1e9f32; m_h * m_seq * m_kv];
            for hi in 0..m_h {
                for qi in 0..m_seq {
                    // Keep sparse active windows so some BK=16 tiles are completely dead and others mixed.
                    for ki in 0..m_kv {
                        if ki <= (m_kv - m_seq + qi) && (ki >= 16 || qi >= 8) {
                            mv[(hi * m_seq + qi) * m_kv + ki] =
                                (((hi * 7 + qi * 3 + ki * 5) % 11) as f32 - 5.0) * 0.12;
                        }
                    }
                    // Ensure at least the last key is live so softmax never divides by zero
                    mv[(hi * m_seq + qi) * m_kv + (m_kv - m_seq + qi)] = -0.15;
                }
            }
            let mut moff = 0usize;
            let mut malloc = |bytes: usize| {
                let at = moff;
                moff = align256(moff + bytes);
                at
            };
            let mq_off = malloc(qv.len() * 4);
            let mk_off = malloc(kv.len() * 4);
            let mv_off = malloc(vv.len() * 4);
            let mm_off = malloc(mv.len() * 4);
            let mo_off = malloc(qv.len() * 4);
            let mbuf = dev
                .device
                .new_buffer(moff as u64, MTLResourceOptions::StorageModeShared);
            unsafe {
                let p = mbuf.contents() as *mut u8;
                std::ptr::copy_nonoverlapping(qv.as_ptr(), p.add(mq_off) as *mut f32, qv.len());
                std::ptr::copy_nonoverlapping(kv.as_ptr(), p.add(mk_off) as *mut f32, kv.len());
                std::ptr::copy_nonoverlapping(vv.as_ptr(), p.add(mv_off) as *mut f32, vv.len());
                std::ptr::copy_nonoverlapping(mv.as_ptr(), p.add(mm_off) as *mut f32, mv.len());
            }
            let _g_fa2 = rlx_ir::env::scoped("RLX_METAL_SDPA_PREFILL_FA2", "1");
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_sdpa(
                enc,
                kk,
                &mbuf,
                mq_off,
                mk_off,
                mv_off,
                mm_off,
                mo_off,
                1,
                m_seq as u32,
                m_h as u32,
                m_kvh as u32,
                m_d as u32,
                m_d as u32,
                crate::thunk::HalfFlag::F32,
                m_seq as u32,
                3,
                0,
                m_kv as u32,
                m_kv as u32,
                0,
                0.0,
                0.0,
                false,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(
                cb.error_string().is_none(),
                "fa2 mask3 cb: {:?}",
                cb.error_string()
            );
            let got = unsafe {
                std::slice::from_raw_parts(
                    (mbuf.contents() as *const u8).add(mo_off) as *const f32,
                    qv.len(),
                )
            };
            let scale = 1.0f32 / (m_d as f32).sqrt();
            let mut max_err = 0.0f32;
            let mut peak = 0.0f32;
            let gqa = m_h / m_kvh;
            for qi in 0..m_seq {
                for hi in 0..m_h {
                    let kvh = hi / gqa;
                    let mut scores = vec![0.0f32; m_kv];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in 0..m_kv {
                        let mb = mv[(hi * m_seq + qi) * m_kv + ki];
                        if mb <= -1e8f32 {
                            scores[ki] = f32::NEG_INFINITY;
                        } else {
                            let mut dot = 0.0f32;
                            for j in 0..m_d {
                                dot += qv[(qi * m_h + hi) * m_d + j]
                                    * kv[(ki * m_kvh + kvh) * m_d + j];
                            }
                            let s = dot * scale + mb;
                            scores[ki] = s;
                            mx = mx.max(s);
                        }
                    }
                    let mut sum = 0.0f32;
                    for ki in 0..m_kv {
                        if scores[ki].is_finite() {
                            scores[ki] = (scores[ki] - mx).exp();
                            sum += scores[ki];
                        } else {
                            scores[ki] = 0.0;
                        }
                    }
                    for j in 0..m_d {
                        let mut acc = 0.0f32;
                        for ki in 0..m_kv {
                            acc += (scores[ki] / sum) * vv[(ki * m_kvh + kvh) * m_d + j];
                        }
                        let g = got[(qi * m_h + hi) * m_d + j];
                        max_err = max_err.max((g - acc).abs());
                        peak = peak.max(acc.abs());
                    }
                }
            }
            assert!(
                max_err <= 5e-3 * (1.0 + peak),
                "fa2 d256 mask3 max_err={max_err} peak={peak}"
            );

            // mask_kind == 3 causal-block bench at seq=512, kv=1536, h=16, kv_h=2, d=256
            let mut m_big = vec![-1e9f32; heads * seq * kv_seq];
            for hi in 0..heads {
                for qi in 0..seq {
                    let lim = kv_seq - seq + qi;
                    for ki in 0..=lim {
                        m_big[(hi * seq + qi) * kv_seq + ki] = 0.0f32;
                    }
                }
            }
            let mut boff = 0usize;
            let mut balloc = |bytes: usize| {
                let at = boff;
                boff = align256(boff + bytes);
                at
            };
            let bq_off = balloc(seq * heads * d * 4);
            let bk_off = balloc(kv_seq * kv_heads * d * 4);
            let bv_off = balloc(kv_seq * kv_heads * d * 4);
            let bm_off = balloc(m_big.len() * 4);
            let bo_off = balloc(seq * heads * d * 4);
            let bbuf = dev
                .device
                .new_buffer(boff as u64, MTLResourceOptions::StorageModeShared);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    m_big.as_ptr(),
                    (bbuf.contents() as *mut u8).add(bm_off) as *mut f32,
                    m_big.len(),
                );
            }
            let run_m3 = |fa2_v: &str| {
                let _g = rlx_ir::env::scoped("RLX_METAL_SDPA_PREFILL_FA2", fa2_v);
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_sdpa(
                    enc,
                    kk,
                    &bbuf,
                    bq_off,
                    bk_off,
                    bv_off,
                    bm_off,
                    bo_off,
                    1,
                    seq as u32,
                    heads as u32,
                    kv_heads as u32,
                    d as u32,
                    d as u32,
                    crate::thunk::HalfFlag::F32,
                    seq as u32,
                    3,
                    0,
                    kv_seq as u32,
                    kv_seq as u32,
                    0,
                    0.0,
                    0.0,
                    false,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            };
            run_m3("0");
            run_m3("1");
            let t0 = std::time::Instant::now();
            for _ in 0..3 {
                run_m3("0");
            }
            let m3_hd256_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
            let t1 = std::time::Instant::now();
            for _ in 0..3 {
                run_m3("1");
            }
            let m3_fa2_ms = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
            eprintln!(
                "[wave13d-pillar3] SDPA mask3 seq=512 kv=1536 h=16 kv_h=2 d=256: hd256={m3_hd256_ms:.3} ms vs fa2_bq8={m3_fa2_ms:.3} ms ({:.2}x)",
                m3_hd256_ms / m3_fa2_ms
            );
        }
    }

    #[test]
    fn wave13b_pillar4_hc_prefill_parity() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let kk = crate::kernels::kernels();
        let m = 512usize;
        let hc = 4usize;
        let d = 2048usize;
        let eps = 1e-6f32;
        let inv_hc = 0.25f32;

        let res: Vec<f32> = (0..m * hc * d)
            .map(|i| (((i * 7 + 3) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let y: Vec<f32> = (0..m * d)
            .map(|i| (((i * 11 + 5) % 37) as f32 - 18.0) * 0.04)
            .collect();
        let inject: Vec<f32> = (0..m * hc)
            .map(|i| (((i * 13 + 1) % 29) as f32 - 14.0) * 0.2)
            .collect();
        let gamma: Vec<f32> = (0..hc * d).map(|i| 0.8 + (i % 97) as f32 * 0.004).collect();

        let mut off = 0usize;
        let mut alloc = |bytes: usize| {
            let at = off;
            off = align256(off + bytes);
            at
        };
        let res_off = alloc(res.len() * 4);
        let y_off = alloc(y.len() * 4);
        let inj_off = alloc(inject.len() * 4);
        let gam_off = alloc(gamma.len() * 4);
        let comb_off = alloc(m * hc * d * 4);
        let norm_off = alloc(m * hc * d * 4);
        let buf = dev
            .device
            .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                res.as_ptr(),
                (buf.contents() as *mut u8).add(res_off) as *mut f32,
                res.len(),
            );
            std::ptr::copy_nonoverlapping(
                y.as_ptr(),
                (buf.contents() as *mut u8).add(y_off) as *mut f32,
                y.len(),
            );
            std::ptr::copy_nonoverlapping(
                inject.as_ptr(),
                (buf.contents() as *mut u8).add(inj_off) as *mut f32,
                inject.len(),
            );
            std::ptr::copy_nonoverlapping(
                gamma.as_ptr(),
                (buf.contents() as *mut u8).add(gam_off) as *mut f32,
                gamma.len(),
            );
        }
        let args = crate::qwen4_prep::Qwen4HcCombineMixArgs {
            res_off: (res_off / 4) as u64,
            y_off: (y_off / 4) as u64,
            inject_off: (inj_off / 4) as u64,
            gamma_off: (gam_off / 4) as u64,
            combine_out_off: (comb_off / 4) as u64,
            norm_out_off: (norm_off / 4) as u64,
            w0_byte_off: 0,
            w1_byte_off: 0,
            out0_off: 0,
            out1_off: 0,
            n0: 0,
            n1: 0,
            hc: hc as u32,
            d: d as u32,
            inv_hc,
            eps,
            silu_scale0: 0.0,
            m: m as u32,
        };
        let cb = dev.queue.new_command_buffer();
        let enc =
            cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
        encode_qwen4_hc_combine_rms_norm_mix(enc, kk, &buf, &buf, &buf, &args);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert!(
            cb.error_string().is_none(),
            "hc prefill cb err: {:?}",
            cb.error_string()
        );

        let got_comb = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(comb_off) as *const f32,
                m * hc * d,
            )
        };
        let got_norm = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(norm_off) as *const f32,
                m * hc * d,
            )
        };
        let mut max_comb_err = 0.0f32;
        let mut max_norm_err = 0.0f32;
        for r in 0..m {
            for h in 0..hc {
                let w_inj = 2.0f32 / (1.0f32 + (-(inject[r * hc + h] * inv_hc)).exp());
                let mut sum = 0.0f64;
                let mut c_row = vec![0.0f32; d];
                for i in 0..d {
                    let c = res[(r * hc + h) * d + i] + y[r * d + i] * w_inj;
                    c_row[i] = c;
                    sum += c as f64;
                    max_comb_err = max_comb_err.max((got_comb[(r * hc + h) * d + i] - c).abs());
                }
                let mean = (sum / d as f64) as f32;
                let mut sq = 0.0f64;
                for &c in &c_row {
                    let df = (c - mean) as f64;
                    sq += df * df;
                }
                let inv_rms = 1.0f32 / (((sq / d as f64) as f32) + mean * mean + eps).sqrt();
                for i in 0..d {
                    let want = c_row[i] * inv_rms * gamma[h * d + i];
                    max_norm_err = max_norm_err.max((got_norm[(r * hc + h) * d + i] - want).abs());
                }
            }
        }
        assert!(
            max_comb_err <= 1e-5,
            "hc prefill m=512 comb err={max_comb_err}"
        );
        assert!(
            max_norm_err <= 1e-4,
            "hc prefill m=512 norm err={max_norm_err}"
        );
    }

    #[test]
    fn wave13c_pillar4_hc_collapse_prefill_parity() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let kk = crate::kernels::kernels();
        for &(m, d, hc) in &[(512usize, 2048usize, 4usize), (37, 66, 4)] {
            let k_dim = 256usize;
            let x: Vec<f32> = (0..m * k_dim)
                .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.03)
                .collect();
            let xn: Vec<f32> = (0..m * hc * d)
                .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.04)
                .collect();
            let w_src: Vec<f32> = (0..hc * d * k_dim)
                .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.025)
                .collect();
            for &(scheme_id, ggml_ty, label) in &[
                (2u32, rlx_gguf::GgmlType::Q6K, "q6_k"),
                (0u32, rlx_gguf::GgmlType::Q8_0, "q8_0"),
            ] {
                let w_q = rlx_gguf::quantize(&w_src, ggml_ty).unwrap();
                let w_d = if scheme_id == 2 {
                    rlx_gguf::dequant_q6_k(&w_q, w_src.len()).unwrap()
                } else {
                    rlx_gguf::dequant_q8_0(&w_q, w_src.len()).unwrap()
                };
                let mut off = 0usize;
                let mut alloc = |bytes: usize| {
                    let at = off;
                    off = align256(off + bytes);
                    at
                };
                let x_off = alloc(x.len() * 4);
                let xn_off = alloc(xn.len() * 4);
                let out_off = alloc(m * d * 4);
                let w_off = alloc(w_q.len());
                let buf = dev
                    .device
                    .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
                unsafe {
                    let p = buf.contents() as *mut u8;
                    std::ptr::copy_nonoverlapping(x.as_ptr(), p.add(x_off) as *mut f32, x.len());
                    std::ptr::copy_nonoverlapping(xn.as_ptr(), p.add(xn_off) as *mut f32, xn.len());
                    std::ptr::copy_nonoverlapping(w_q.as_ptr(), p.add(w_off), w_q.len());
                }
                let args = crate::qwen4_prep::Qwen4HcCollapseArgs {
                    x_off: (x_off / 4) as u64,
                    w_byte_off: w_off as u64,
                    xn_off: (xn_off / 4) as u64,
                    out_off: (out_off / 4) as u64,
                    m: m as u32,
                    k: k_dim as u32,
                    d: d as u32,
                    hc: hc as u32,
                };
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_qwen4_hc_collapse(enc, kk, &buf, &buf, &args, scheme_id);
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert!(
                    cb.error_string().is_none(),
                    "hc_collapse_prefill {label} m={m} d={d} cb: {:?}",
                    cb.error_string()
                );

                let got = unsafe {
                    std::slice::from_raw_parts(
                        (buf.contents() as *const u8).add(out_off) as *const f32,
                        m * d,
                    )
                };
                let mut max_err = 0.0f32;
                let mut peak = 0.0f32;
                let inv_hc = 1.0f32 / hc as f32;
                for r in 0..m {
                    for c in 0..d {
                        let mut acc = 0.0f32;
                        for h in 0..hc {
                            let mut dot = 0.0f32;
                            let xr = &x[r * k_dim..(r + 1) * k_dim];
                            let wr = &w_d[(h * d + c) * k_dim..(h * d + c + 1) * k_dim];
                            for j in 0..k_dim {
                                dot += xr[j] * wr[j];
                            }
                            let sig = 1.0f32 / (1.0f32 + (-dot).exp());
                            acc += xn[(r * hc + h) * d + c] * sig;
                        }
                        let want = acc * inv_hc;
                        max_err = max_err.max((got[r * d + c] - want).abs());
                        peak = peak.max(want.abs());
                    }
                }
                assert!(
                    max_err <= 2e-3 * (1.0 + peak),
                    "hc_collapse_prefill {label} m={m} d={d}: max_err={max_err} peak={peak}"
                );
            }
        }
    }

    #[test]
    fn wave13d_pillar1_swz64x32_parity_and_bench() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let kk = crate::kernels::kernels();
        let _g_bm16 = rlx_ir::env::scoped("RLX_METAL_MOE_PREFILL_BM16", "0");
        let _g_swz = rlx_ir::env::scoped("RLX_METAL_MOE_SWZ", "1");

        // 1. Exact parity on standalone IQ4_XS + fused gate_up_swiglu + chained Q4_K down
        let num_experts = 6usize;
        let seq = 17usize;
        let topk = 4usize;
        let total_rows = seq * topk;
        let k_dim = 256usize;
        let inter = 256usize;
        let n_w2 = 130usize;
        let x_in: Vec<f32> = (0..seq * k_dim)
            .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let eidx_u32: Vec<u32> = (0..total_rows)
            .map(|r| ((r * 7 + r / topk) % num_experts) as u32)
            .collect();
        let eidx_f32: Vec<f32> = eidx_u32.iter().map(|&e| e as f32).collect();
        let scales: Vec<f32> = (0..num_experts).map(|e| 0.5 + 0.1 * e as f32).collect();
        let wg_raw: Vec<f32> = (0..num_experts * inter * k_dim)
            .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.025)
            .collect();
        let wu_raw: Vec<f32> = (0..num_experts * inter * k_dim)
            .map(|i| (((i * 23 + 11) % 29) as f32 - 14.0) * 0.025)
            .collect();
        let w2_raw: Vec<f32> = (0..num_experts * n_w2 * inter)
            .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let wg_q = rlx_gguf::quantize(&wg_raw, rlx_gguf::GgmlType::IQ4XS).unwrap();
        let wu_q = rlx_gguf::quantize(&wu_raw, rlx_gguf::GgmlType::IQ4XS).unwrap();
        let w2_q = rlx_gguf::quantize(&w2_raw, rlx_gguf::GgmlType::Q4K).unwrap();
        let wg_d = rlx_gguf::iq_dequant::dequant_iq4_xs(&wg_q, wg_raw.len()).unwrap();
        let wu_d = rlx_gguf::iq_dequant::dequant_iq4_xs(&wu_q, wu_raw.len()).unwrap();
        let w2_d = rlx_gguf::dequant_q4_k(&w2_q, w2_raw.len()).unwrap();

        let mut off = 0usize;
        let mut alloc = |bytes: usize| {
            let at = off;
            off = align256(off + bytes);
            at
        };
        let x_off = alloc(x_in.len() * 4);
        let idx_off = alloc(eidx_f32.len() * 4);
        let sc_off = alloc(scales.len() * 4);
        let wg_off = alloc(wg_q.len());
        let wu_off = alloc(wu_q.len());
        let w2_off = alloc(w2_q.len());
        let standalone_off = alloc(total_rows * inter * 4);
        let act_h_off = alloc(total_rows * inter * 2);
        let dst_off = alloc(total_rows * n_w2 * 4);
        let buf = dev
            .device
            .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            let p = buf.contents() as *mut u8;
            std::ptr::copy_nonoverlapping(x_in.as_ptr(), p.add(x_off) as *mut f32, x_in.len());
            std::ptr::copy_nonoverlapping(
                eidx_f32.as_ptr(),
                p.add(idx_off) as *mut f32,
                eidx_f32.len(),
            );
            std::ptr::copy_nonoverlapping(scales.as_ptr(), p.add(sc_off) as *mut f32, scales.len());
            std::ptr::copy_nonoverlapping(wg_q.as_ptr(), p.add(wg_off), wg_q.len());
            std::ptr::copy_nonoverlapping(wu_q.as_ptr(), p.add(wu_off), wu_q.len());
            std::ptr::copy_nonoverlapping(w2_q.as_ptr(), p.add(w2_off), w2_q.len());
        }
        let cb = dev.queue.new_command_buffer();
        let enc =
            cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
        encode_moe_grouped_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            wg_off,
            idx_off,
            standalone_off,
            total_rows,
            k_dim,
            inter,
            num_experts,
            topk,
            false,
            false,
            true,
            QuantScheme::GgufIQ4XS,
            None,
        );
        encode_moe_gate_up_swiglu_steel(
            enc,
            kk,
            &buf,
            &buf,
            x_off,
            wg_off,
            wu_off,
            idx_off,
            act_h_off,
            total_rows,
            k_dim,
            inter,
            num_experts,
            topk,
            true,
            QuantScheme::GgufIQ4XS,
        );
        enc.memory_barrier_buffers();
        encode_moe_grouped_steel(
            enc,
            kk,
            &buf,
            &buf,
            act_h_off,
            w2_off,
            idx_off,
            dst_off,
            total_rows,
            inter,
            n_w2,
            num_experts,
            1,
            true,
            true,
            true,
            QuantScheme::GgufQ4K,
            Some((&buf, sc_off)),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert!(
            cb.error_string().is_none(),
            "swz64x32 cb: {:?}",
            cb.error_string()
        );

        let got_standalone = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(standalone_off) as *const f32,
                total_rows * inter,
            )
        };
        let got_act_h = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(act_h_off) as *const half::f16,
                total_rows * inter,
            )
        };
        let got_dst = unsafe {
            std::slice::from_raw_parts(
                (buf.contents() as *const u8).add(dst_off) as *const f32,
                total_rows * n_w2,
            )
        };
        let mut max_iq_err = 0.0f32;
        let mut peak_iq = 0.0f32;
        let mut max_act_err = 0.0f32;
        let mut peak_act = 0.0f32;
        let mut max_dst_err = 0.0f32;
        let mut peak_dst = 0.0f32;
        for r in 0..total_rows {
            let e = eidx_u32[r] as usize;
            let xr = &x_in[(r / topk) * k_dim..(r / topk + 1) * k_dim];
            let mut act_ref = vec![0.0f32; inter];
            for c in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..k_dim {
                    g += xr[j] * wg_d[(e * inter + c) * k_dim + j];
                    u += xr[j] * wu_d[(e * inter + c) * k_dim + j];
                }
                let idx = r * inter + c;
                max_iq_err = max_iq_err.max((got_standalone[idx] - g).abs());
                peak_iq = peak_iq.max(g.abs());
                let sw = (g / (1.0f32 + (-g).exp())) * u;
                act_ref[c] = half::f16::from_f32(sw).to_f32();
                max_act_err = max_act_err.max((got_act_h[idx].to_f32() - sw).abs());
                peak_act = peak_act.max(sw.abs());
            }
            for c in 0..n_w2 {
                let mut acc = 0.0f32;
                for j in 0..inter {
                    acc += act_ref[j] * w2_d[(e * n_w2 + c) * inter + j];
                }
                acc *= scales[e];
                let idx = r * n_w2 + c;
                max_dst_err = max_dst_err.max((got_dst[idx] - acc).abs());
                peak_dst = peak_dst.max(acc.abs());
            }
        }
        assert!(
            max_iq_err <= 1e-2 * (1.0 + peak_iq),
            "iq4xs swz64x32 max_err={max_iq_err} peak={peak_iq}"
        );
        assert!(
            max_act_err <= 1e-2 * (1.0 + peak_act),
            "gate+up+swiglu swz64x32 max_err={max_act_err} peak={peak_act}"
        );
        assert!(
            max_dst_err <= 1e-2 * (1.0 + peak_dst),
            "chained q4k swz64x32 max_err={max_dst_err} peak={peak_dst}"
        );

        // 2. Microbench: non-uniform m=4096 e=256 (gate+up+down): 13b(bm32_bk64) vs 13d(swz64x32)
        let bm = 4096usize;
        let bne = 256usize;
        let b_seq = 512usize;
        let b_topk = 8usize;
        let bk = 2048usize;
        let bi = 512usize;
        let bx = vec![0.1f32; b_seq * bk];
        let mut bidx = Vec::with_capacity(bm);
        for e in 0..bne {
            let cnt = 6 + ((e * 20) / 255);
            for _ in 0..cnt {
                if bidx.len() < bm {
                    bidx.push(e as f32);
                }
            }
        }
        while bidx.len() < bm {
            bidx.push((bidx.len() % bne) as f32);
        }
        let raw_iq_blk =
            rlx_gguf::quantize(&vec![0.05f32; 256], rlx_gguf::GgmlType::IQ4XS).unwrap();
        let raw_q4_blk = rlx_gguf::quantize(&vec![0.05f32; 256], rlx_gguf::GgmlType::Q4K).unwrap();
        let wg_slab = (bk * bi) / 256 * raw_iq_blk.len();
        let w2_slab = (bi * bk) / 256 * raw_q4_blk.len();
        let mut boff = 0usize;
        let mut balloc = |bytes: usize| {
            let at = boff;
            boff = align256(boff + bytes);
            at
        };
        let bx_off = balloc(bx.len() * 4);
        let bidx_off = balloc(bidx.len() * 4);
        let bwg_off = balloc(bne * wg_slab);
        let bwu_off = balloc(bne * wg_slab);
        let bw2_off = balloc(bne * w2_slab);
        let ba3_off = balloc(bm * bi * 2);
        let bdst_off = balloc(bm * bk * 4);
        let bbuf = dev
            .device
            .new_buffer(boff as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bx.as_ptr(),
                (bbuf.contents() as *mut u8).add(bx_off) as *mut f32,
                bx.len(),
            );
            std::ptr::copy_nonoverlapping(
                bidx.as_ptr(),
                (bbuf.contents() as *mut u8).add(bidx_off) as *mut f32,
                bidx.len(),
            );
            let base_p = bbuf.contents() as *mut u8;
            for b in 0..(bne * wg_slab / raw_iq_blk.len()) {
                std::ptr::copy_nonoverlapping(
                    raw_iq_blk.as_ptr(),
                    base_p.add(bwg_off + b * raw_iq_blk.len()),
                    raw_iq_blk.len(),
                );
                std::ptr::copy_nonoverlapping(
                    raw_iq_blk.as_ptr(),
                    base_p.add(bwu_off + b * raw_iq_blk.len()),
                    raw_iq_blk.len(),
                );
            }
            for b in 0..(bne * w2_slab / raw_q4_blk.len()) {
                std::ptr::copy_nonoverlapping(
                    raw_q4_blk.as_ptr(),
                    base_p.add(bw2_off + b * raw_q4_blk.len()),
                    raw_q4_blk.len(),
                );
            }
        }
        let run_cfg = |swz_v: &str| {
            let _gs = rlx_ir::env::scoped("RLX_METAL_MOE_SWZ", swz_v);
            let _gc = rlx_ir::env::scoped("RLX_METAL_MOE_COALESCED_BK64", "1");
            let cb = dev.queue.new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(crate::mtl::MTLDispatchType::Serial);
            encode_moe_gate_up_swiglu_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                bx_off,
                bwg_off,
                bwu_off,
                bidx_off,
                ba3_off,
                bm,
                bk,
                bi,
                bne,
                b_topk,
                true,
                QuantScheme::GgufIQ4XS,
            );
            enc.memory_barrier_buffers();
            encode_moe_grouped_steel(
                enc,
                kk,
                &bbuf,
                &bbuf,
                ba3_off,
                bw2_off,
                bidx_off,
                bdst_off,
                bm,
                bi,
                bk,
                bne,
                1,
                true,
                true,
                false,
                QuantScheme::GgufQ4K,
                None,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        run_cfg("0");
        run_cfg("1");
        let t0 = std::time::Instant::now();
        for _ in 0..3 {
            run_cfg("0");
        }
        let ms_13b = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let t1 = std::time::Instant::now();
        for _ in 0..3 {
            run_cfg("1");
        }
        let ms_13d = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
        eprintln!(
            "[wave13d-pillar1] non-uniform MoE m=4096 e=256 (gate+up+down): 13b(bm32_bk64)={ms_13b:.3} ms vs 13d(swz64x32)={ms_13d:.3} ms ({:.2}x)",
            ms_13b / ms_13d
        );
    }

    #[test]
    fn wave13d_pillar2_dense_swz64x32_parity_and_bench() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let kk = crate::kernels::kernels();
        let Ok(scr) = kk.mps_f16_scratch() else {
            eprintln!("no mps_f16_scratch; skipping");
            return;
        };

        // 1. Exact parity on all 5 quants (aligned 64x512x128 + odd 37x256x70)
        let quant_cases = [
            ("q8_0", rlx_gguf::GgmlType::Q8_0, &kk.q8_0_mm_swz64x32_f16),
            ("q4_k", rlx_gguf::GgmlType::Q4K, &kk.q4k_mm_swz64x32_f16),
            ("q5_k", rlx_gguf::GgmlType::Q5K, &kk.q5k_mm_swz64x32_f16),
            ("q6_k", rlx_gguf::GgmlType::Q6K, &kk.q6k_mm_swz64x32_f16),
            (
                "iq4_xs",
                rlx_gguf::GgmlType::IQ4XS,
                &kk.iq4_xs_mm_swz64x32_f16,
            ),
        ];
        for &(m, k, n) in &[(64usize, 512usize, 128usize), (37, 256, 70)] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.025)
                .collect();
            let raw_w: Vec<f32> = (0..n * k)
                .map(|i| (((i * 17 + 3) % 37) as f32 - 18.0) * 0.025)
                .collect();
            for &(qname, ggml_ty, pipe) in &quant_cases {
                let packed = rlx_gguf::quantize(&raw_w, ggml_ty).unwrap();
                let deq_w = match ggml_ty {
                    rlx_gguf::GgmlType::Q8_0 => rlx_gguf::dequant_q8_0(&packed, n * k).unwrap(),
                    rlx_gguf::GgmlType::Q4K => rlx_gguf::dequant_q4_k(&packed, n * k).unwrap(),
                    rlx_gguf::GgmlType::Q5K => rlx_gguf::dequant_q5_k(&packed, n * k).unwrap(),
                    rlx_gguf::GgmlType::Q6K => rlx_gguf::dequant_q6_k(&packed, n * k).unwrap(),
                    rlx_gguf::GgmlType::IQ4XS => {
                        rlx_gguf::iq_dequant::dequant_iq4_xs(&packed, n * k).unwrap()
                    }
                    _ => unreachable!(),
                };
                let mut off = 0usize;
                let mut alloc = |bytes: usize| {
                    let at = off;
                    off = align256(off + bytes);
                    at
                };
                let x_off = alloc(x.len() * 4);
                let w_off = alloc(packed.len());
                let dst_off = alloc(m * n * 4);
                let buf = dev
                    .device
                    .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        x.as_ptr(),
                        (buf.contents() as *mut u8).add(x_off) as *mut f32,
                        x.len(),
                    );
                    std::ptr::copy_nonoverlapping(
                        packed.as_ptr(),
                        (buf.contents() as *mut u8).add(w_off),
                        packed.len(),
                    );
                }
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_swz64x32_mm_wb(enc, pipe, &buf, &buf, x_off, w_off, dst_off, m, k, n);
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert!(
                    cb.error_string().is_none(),
                    "dense swz64x32 {qname} m={m} k={k} n={n}: {:?}",
                    cb.error_string()
                );

                let got = unsafe {
                    std::slice::from_raw_parts(
                        (buf.contents() as *const u8).add(dst_off) as *const f32,
                        m * n,
                    )
                };
                let mut max_err = 0.0f32;
                let mut peak = 0.0f32;
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for j in 0..k {
                            acc += x[r * k + j] * deq_w[c * k + j];
                        }
                        max_err = max_err.max((got[r * n + c] - acc).abs());
                        peak = peak.max(acc.abs());
                    }
                }
                assert!(
                    max_err <= 1e-2 * (1.0 + peak),
                    "dense swz64x32 {qname} m={m} k={k} n={n}: max_err={max_err} peak={peak}"
                );
            }
        }

        // 2. Microbench 6 Qwen4 dense shapes: steel vs swz64x32 vs MPS F16
        let shapes = [
            (
                "Q5K 512x2048x8192 (8.59G)",
                QuantScheme::GgufQ5K,
                rlx_gguf::GgmlType::Q5K,
                &kk.dequant_q5k_f16_fast,
                8u64,
                &kk.q5k_mm_steel_f16,
                &kk.q5k_mm_swz64x32_f16,
                512usize,
                2048usize,
                8192usize,
            ),
            (
                "Q8  512x4096x2048 (4.29G)",
                QuantScheme::GgufQ8_0,
                rlx_gguf::GgmlType::Q8_0,
                &kk.dequant_q8_0_f16_fast,
                64u64,
                &kk.q8_0_mm_steel_f16,
                &kk.q8_0_mm_swz64x32_f16,
                512,
                4096,
                2048,
            ),
            (
                "Q5K 512x2048x4096 (4.29G)",
                QuantScheme::GgufQ5K,
                rlx_gguf::GgmlType::Q5K,
                &kk.dequant_q5k_f16_fast,
                8u64,
                &kk.q5k_mm_steel_f16,
                &kk.q5k_mm_swz64x32_f16,
                512,
                2048,
                4096,
            ),
            (
                "Q8  512x8192x256  (1.07G)",
                QuantScheme::GgufQ8_0,
                rlx_gguf::GgmlType::Q8_0,
                &kk.dequant_q8_0_f16_fast,
                64u64,
                &kk.q8_0_mm_steel_f16,
                &kk.q8_0_mm_swz64x32_f16,
                512,
                8192,
                256,
            ),
            (
                "Q6K 512x256x8192  (1.07G)",
                QuantScheme::GgufQ6K,
                rlx_gguf::GgmlType::Q6K,
                &kk.dequant_q6k_f16_fast,
                8u64,
                &kk.q6k_mm_steel_f16,
                &kk.q6k_mm_swz64x32_f16,
                512,
                256,
                8192,
            ),
            (
                "Q8  512x2048x512  (0.54G)",
                QuantScheme::GgufQ8_0,
                rlx_gguf::GgmlType::Q8_0,
                &kk.dequant_q8_0_f16_fast,
                64u64,
                &kk.q8_0_mm_steel_f16,
                &kk.q8_0_mm_swz64x32_f16,
                512,
                2048,
                512,
            ),
        ];
        for &(label, scheme, ggml_ty, deq_pipe, blks_per_tg, steel_pipe, swz_pipe, m, k, n) in
            &shapes
        {
            let x = vec![0.1f32; m * k];
            let raw_row = vec![0.05f32; k];
            let packed_row = rlx_gguf::quantize(&raw_row, ggml_ty).unwrap();
            let packed_len = packed_row.len() * n;
            let mut off = 0usize;
            let mut alloc = |bytes: usize| {
                let at = off;
                off = align256(off + bytes);
                at
            };
            let x_off = alloc(x.len() * 4);
            let w_off = alloc(packed_len);
            let dst_off = alloc(m * n * 4);
            let buf = dev
                .device
                .new_buffer(off as u64, MTLResourceOptions::StorageModeShared);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    x.as_ptr(),
                    (buf.contents() as *mut u8).add(x_off) as *mut f32,
                    x.len(),
                );
                let wp = (buf.contents() as *mut u8).add(w_off);
                for r in 0..n {
                    std::ptr::copy_nonoverlapping(
                        packed_row.as_ptr(),
                        wp.add(r * packed_row.len()),
                        packed_row.len(),
                    );
                }
            }
            let run_steel = || {
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_steel_mm_wb(enc, steel_pipe, &buf, &buf, x_off, w_off, dst_off, m, k, n);
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            };
            let run_swz = || {
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_swz64x32_mm_wb(enc, swz_pipe, &buf, &buf, x_off, w_off, dst_off, m, k, n);
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            };
            let blk_elems = scheme.gguf_block_size() as usize;
            let blk_bytes = scheme.gguf_block_bytes() as usize;
            let row_bytes = (k / blk_elems) * blk_bytes;
            let tile_rows = (crate::kernels::Kernels::MPS_F16_W_BYTES / 2 / k).max(1);
            let run_mps = || {
                let cb = dev.queue.new_command_buffer();
                let x_elems = (m * k) as u32;
                {
                    let enc = cb.compute_command_encoder_with_dispatch_type(
                        crate::mtl::MTLDispatchType::Serial,
                    );
                    enc.set_compute_pipeline_state(&kk.cast_f32_to_f16_vec4);
                    enc.set_buffer(0, Some(&buf), 0);
                    let xu = x_off as u64;
                    let sx = 0u64;
                    enc.set_bytes(1, 8, &xu as *const u64 as *const _);
                    enc.set_buffer(2, Some(scr), 0);
                    enc.set_bytes(3, 8, &sx as *const u64 as *const _);
                    enc.set_bytes(4, 4, &x_elems as *const u32 as *const _);
                    let th = x_elems.div_ceil(4) as u64;
                    enc.dispatch_threads(
                        crate::mtl::MTLSize {
                            width: th,
                            height: 1,
                            depth: 1,
                        },
                        crate::mtl::MTLSize {
                            width: 256u64.min(th).max(1),
                            height: 1,
                            depth: 1,
                        },
                    );
                    enc.end_encoding();
                }
                let w_dst_off = crate::kernels::Kernels::MPS_F16_X_BYTES as u64;
                let mut n0 = 0usize;
                while n0 < n {
                    let t = tile_rows.min(n - n0);
                    let num_blocks = (t * (k / blk_elems)) as u32;
                    {
                        let enc = cb.compute_command_encoder_with_dispatch_type(
                            crate::mtl::MTLDispatchType::Serial,
                        );
                        enc.set_compute_pipeline_state(deq_pipe);
                        enc.set_buffer(0, Some(&buf), 0);
                        let wu = (w_off + n0 * row_bytes) as u64;
                        enc.set_bytes(1, 8, &wu as *const u64 as *const _);
                        enc.set_buffer(2, Some(scr), 0);
                        enc.set_bytes(3, 8, &w_dst_off as *const u64 as *const _);
                        enc.set_bytes(4, 4, &num_blocks as *const u32 as *const _);
                        enc.dispatch_thread_groups(
                            crate::mtl::MTLSize {
                                width: (num_blocks as u64).div_ceil(blks_per_tg),
                                height: 1,
                                depth: 1,
                            },
                            crate::mtl::MTLSize {
                                width: 256,
                                height: 1,
                                depth: 1,
                            },
                        );
                        enc.end_encoding();
                    }
                    crate::mps_blas::encode_mps_hgemm_f32out_bt_cols(
                        &cb,
                        scr,
                        0,
                        scr,
                        crate::kernels::Kernels::MPS_F16_X_BYTES,
                        &buf,
                        dst_off,
                        m,
                        k,
                        n,
                        n0,
                        t,
                    );
                    n0 += t;
                }
                cb.commit();
                cb.wait_until_completed();
            };
            run_steel();
            run_swz();
            run_mps();
            let t0 = std::time::Instant::now();
            for _ in 0..3 {
                run_steel();
            }
            let steel_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
            let t1 = std::time::Instant::now();
            for _ in 0..3 {
                run_swz();
            }
            let swz_ms = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
            let t2 = std::time::Instant::now();
            for _ in 0..3 {
                run_mps();
            }
            let mps_ms = t2.elapsed().as_secs_f64() * 1000.0 / 3.0;
            eprintln!(
                "[wave13d-pillar2] {label}: steel={steel_ms:.3} ms | swz64x32={swz_ms:.3} ms ({:.2}x vs steel) | mps_f16={mps_ms:.3} ms",
                steel_ms / swz_ms
            );
        }
    }

    #[test]
    fn wave14_sgemm_f16w_mps_parity() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        if !crate::mps_blas::mps_supports_matmul() {
            eprintln!("no MPSMatrixMultiplication; skipping");
            return;
        }
        let kk = crate::kernels::kernels();
        let Ok(scr) = kk.mps_f16_scratch() else {
            eprintln!("no mps_f16_scratch; skipping");
            return;
        };
        let cap_bytes =
            crate::kernels::Kernels::MPS_F16_X_BYTES + crate::kernels::Kernels::MPS_F16_W_BYTES;

        // Real Qwen4 ViT F16-weight sgemm shapes (tiled m test too via small cap check)
        for &(m, k, n) in &[
            (2304usize, 1152usize, 4304usize),
            (576usize, 4608usize, 2048usize),
        ] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.025)
                .collect();
            let b_u16: Vec<u16> = (0..k * n)
                .map(|i| half::f16::from_f32((((i * 13 + 7) % 37) as f32 - 18.0) * 0.03).to_bits())
                .collect();

            let mut off = 0usize;
            let mut alloc = |bytes: usize| {
                let at = off;
                off = align256(off + bytes);
                at
            };
            let x_off = alloc(m * k * 4);
            let b_off = alloc(k * n * 2);
            let ref_off = alloc(m * n * 4);
            let mps_off = alloc(m * n * 4);
            let buf = dev.device.new_buffer(
                off as u64,
                crate::mtl::MTLResourceOptions::StorageModeShared,
            );
            unsafe {
                std::ptr::copy_nonoverlapping(
                    x.as_ptr(),
                    (buf.contents() as *mut u8).add(x_off) as *mut f32,
                    m * k,
                );
                std::ptr::copy_nonoverlapping(
                    b_u16.as_ptr(),
                    (buf.contents() as *mut u8).add(b_off) as *mut u16,
                    k * n,
                );
            }

            let run_scalar = || {
                let cb = dev.queue.new_command_buffer();
                let enc = cb.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                crate::blas::metal_sgemm_f16w_bufs(
                    enc, &buf, x_off, &buf, b_off, &buf, ref_off, m, k, n,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert!(
                    cb.error_string().is_none(),
                    "f16w scalar: {:?}",
                    cb.error_string()
                );
            };
            let run_mps = || {
                let cb = dev.queue.new_command_buffer();
                let max_m_tile = (cap_bytes / (k * 2)).max(1).min(m);
                let mut m0 = 0usize;
                while m0 < m {
                    let mt = (m - m0).min(max_m_tile);
                    let elems = (mt * k) as u32;
                    {
                        let enc = cb.compute_command_encoder_with_dispatch_type(
                            crate::mtl::MTLDispatchType::Serial,
                        );
                        enc.set_compute_pipeline_state(&kk.cast_f32_to_f16_vec4);
                        enc.set_buffer(0, Some(&buf), 0);
                        let xu = (x_off + m0 * k * 4) as u64;
                        let sx = 0u64;
                        enc.set_bytes(1, 8, &xu as *const u64 as *const _);
                        enc.set_buffer(2, Some(scr), 0);
                        enc.set_bytes(3, 8, &sx as *const u64 as *const _);
                        enc.set_bytes(4, 4, &elems as *const u32 as *const _);
                        let th = (elems as u64).div_ceil(4);
                        enc.dispatch_threads(
                            crate::mtl::MTLSize {
                                width: th,
                                height: 1,
                                depth: 1,
                            },
                            crate::mtl::MTLSize {
                                width: 256u64.min(th).max(1),
                                height: 1,
                                depth: 1,
                            },
                        );
                        enc.end_encoding();
                    }
                    crate::mps_blas::encode_mps_hgemm_f32out_nn_bufs(
                        &cb,
                        scr,
                        0,
                        &buf,
                        b_off,
                        &buf,
                        mps_off + m0 * n * 4,
                        mt,
                        k,
                        n,
                    );
                    m0 += mt;
                }
                cb.commit();
                cb.wait_until_completed();
                assert!(
                    cb.error_string().is_none(),
                    "f16w mps: {:?}",
                    cb.error_string()
                );
            };

            run_scalar();
            run_mps();

            let (ref_out, mps_out) = unsafe {
                let p = buf.contents() as *const u8;
                (
                    std::slice::from_raw_parts(p.add(ref_off) as *const f32, m * n),
                    std::slice::from_raw_parts(p.add(mps_off) as *const f32, m * n),
                )
            };
            let mut max_abs = 0.0f32;
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (&a, &b) in ref_out.iter().zip(mps_out.iter()) {
                let d = (a - b).abs();
                if d > max_abs {
                    max_abs = d;
                }
                err_sq += (d as f64) * (d as f64);
                ref_sq += (a as f64) * (a as f64);
            }
            let rel_l2 = (err_sq.sqrt() / ref_sq.sqrt().max(1e-12)) as f32;
            assert!(
                max_abs < 5e-2 && rel_l2 < 1e-3,
                "m={m} k={k} n={n}: max_abs={max_abs} rel_l2={rel_l2}"
            );

            let t0 = std::time::Instant::now();
            for _ in 0..3 {
                run_scalar();
            }
            let scalar_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
            let t1 = std::time::Instant::now();
            for _ in 0..3 {
                run_mps();
            }
            let mps_ms = t1.elapsed().as_secs_f64() * 1000.0 / 3.0;
            eprintln!(
                "[wave14-f16w] m={m} k={k} n={n}: max_abs={max_abs:.4} rel_l2={rel_l2:.5} | scalar={scalar_ms:.3} ms vs mps={mps_ms:.3} ms ({:.2}x)",
                scalar_ms / mps_ms
            );
        }
    }
}
