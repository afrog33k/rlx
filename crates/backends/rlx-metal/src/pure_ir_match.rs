// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Attribution:
//   MIT-RLX (Eugene Hauptmann, Nataliya Kosmyna)
//   Ciru Inference Lab — Ciru Masterclass (https://llm.ciru.ai/research/ciru-masterclass/)

//! Generic pure-IR structural pattern matchers for Metal.
//!
//! Recognizes composed `rlx_expr!` / `Op` subgraphs before memory planning and
//! replaces them with fused `MetalGpuKernel` dispatches (100% ICB-recordable,
//! 64-bit buffer offset clean, shared-KV/weight-buffer aware):
//!
//! * `rlx.metal.l2_clip` — row-wise L2-norm clipping (with optional scale).
//! * `rlx.metal.sconv_causal` — causal 4-tap depthwise conv + residual (+ optional dynamic taps)
//!   plus zero-copy `[T + 3, C]` state-tail output.
//! * `rlx.metal.ar_mix` — depth-wise RMS-normalized attention-residual weighted mix.
//! * `rlx.metal.rel_bias_gqa` — relative-bias grouped-query attention with sink logit and
//!   sigmoid output gate (online-softmax decode/verify for small `T`, Steel F16 MMA
//!   flash-attention for prefill `T >= 16`).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Once, OnceLock};

use rlx_ir::op::{Activation, BinaryOp, ReduceOp};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Dim, Graph, GraphExt, NodeId, Op, Shape};

use crate::mtl::{CompileOptions, ComputePipelineDescriptor, ComputePipelineState, MTLSize};
use crate::op_registry::{MetalGpuDispatch, MetalGpuKernel, MetalIcbDispatch, register_metal_gpu_kernel};
use crate::thunk::{SlotValues, Thunk};

const NAME_L2_CLIP: &str = "rlx.metal.l2_clip";
const NAME_SCONV: &str = "rlx.metal.sconv_causal";
const NAME_AR_MIX: &str = "rlx.metal.ar_mix";
const NAME_REL_GQA: &str = "rlx.metal.rel_bias_gqa";
const NAME_MOE_ROUTE: &str = "rlx.metal.moe_route";
const NAME_MOE_SWIGLU: &str = "rlx.metal.moe_swiglu";
const NAME_MOE_W2_REDUCE: &str = "rlx.metal.moe_w2_reduce";
const NAME_GATE_DOWN: &str = "rlx.metal.gate_down";
const NAME_GATE_APPLY: &str = "rlx.metal.gate_apply";
const NAME_MOE_W13_DECODE: &str = "rlx.metal.moe_w13_decode";
const NAME_MOE_W2_DECODE: &str = "rlx.metal.moe_w2_decode";
const NAME_WNORM: &str = "rlx.metal.wnorm";
const NAME_WNORM_X3: &str = "rlx.metal.wnorm_x3";
const NAME_SCALE_L2_CLIP_X2: &str = "rlx.metal.scale_l2_clip_x2";
const NAME_KV_CONV_NORM: &str = "rlx.metal.kv_conv_norm";
const NAME_SCONV_RES_AR_MIX: &str = "rlx.metal.sconv_res_ar_mix";
const NAME_GATE_DOWN_X3: &str = "rlx.metal.gate_down_x3";
const NAME_GATE_APPLY_X3: &str = "rlx.metal.gate_apply_x3";
const NAME_MOE_ROUTE_MM: &str = "rlx.metal.moe_route_mm";
const NAME_ARGMAX_ROWS: &str = "rlx.metal.argmax_rows";
const NAME_GQA_BLOCK_ATTN: &str = "rlx.metal.gqa_block_attn";
const NAME_DYN_CONV: &str = "rlx.metal.dyn_conv";
const NAME_BF16_BIAS_SOFTCAP_ARGMAX: &str = "rlx.metal.bf16_bias_softcap_argmax";

pub(crate) fn is_tag_aware_op(name: &str) -> bool {
    matches!(
        name,
        NAME_L2_CLIP
            | NAME_SCONV
            | NAME_AR_MIX
            | NAME_REL_GQA
            | NAME_MOE_ROUTE
            | NAME_MOE_ROUTE_MM
            | NAME_MOE_SWIGLU
            | NAME_MOE_W2_REDUCE
            | NAME_GATE_DOWN
            | NAME_GATE_APPLY
            | NAME_GATE_DOWN_X3
            | NAME_GATE_APPLY_X3
            | NAME_MOE_W13_DECODE
            | NAME_MOE_W2_DECODE
            | NAME_WNORM
            | NAME_WNORM_X3
            | NAME_SCALE_L2_CLIP_X2
            | NAME_KV_CONV_NORM
            | NAME_SCONV_RES_AR_MIX
            | NAME_ARGMAX_ROWS
            | NAME_GQA_BLOCK_ATTN
            | NAME_DYN_CONV
            | NAME_BF16_BIAS_SOFTCAP_ARGMAX
    )
}

const AR_MAX_SRCS: usize = 8;

struct Pipes {
    l2_clip: ComputePipelineState,
    l2_clip_icb: ComputePipelineState,
    sconv: ComputePipelineState,
    sconv_icb: ComputePipelineState,
    ar_mix: ComputePipelineState,
    ar_mix_icb: ComputePipelineState,
    ar_mix_2304: ComputePipelineState,
    ar_mix_2304_icb: ComputePipelineState,
    gqa_decode: ComputePipelineState,
    gqa_decode_icb: ComputePipelineState,
    gqa_splitk: ComputePipelineState,
    gqa_splitk_icb: ComputePipelineState,
    gqa_reduce: ComputePipelineState,
    gqa_reduce_icb: ComputePipelineState,
    gqa_mask_bounds: ComputePipelineState,
    gqa_mask_bounds_icb: ComputePipelineState,
    gqa_steel: ComputePipelineState,
    gqa_steel_icb: ComputePipelineState,
    gqa_steel_tab: ComputePipelineState,
    gqa_steel_tab_icb: ComputePipelineState,
    moe_route: ComputePipelineState,
    moe_route_icb: ComputePipelineState,
    moe_route_gemv_sk4: ComputePipelineState,
    moe_route_gemv_sk4_icb: ComputePipelineState,
    moe_route_topk_par: ComputePipelineState,
    moe_route_topk_par_icb: ComputePipelineState,
    moe_swiglu: ComputePipelineState,
    moe_swiglu_icb: ComputePipelineState,
    moe_w2_reduce: ComputePipelineState,
    moe_w2_reduce_icb: ComputePipelineState,
    gate_down_transpose: ComputePipelineState,
    gate_down: ComputePipelineState,
    gate_down_par: ComputePipelineState,
    gate_down_icb: ComputePipelineState,
    gate_down_rows_t_icb: ComputePipelineState,
    gate_down_rows_t_2304_icb: ComputePipelineState,
    gate_down_norms_icb: ComputePipelineState,
    gate_down_steel_f16_icb: ComputePipelineState,
    gate_down_steel_f16_sk_icb: ComputePipelineState,
    gate_down_reduce_icb: ComputePipelineState,
    argmax_rows: ComputePipelineState,
    argmax_rows_icb: ComputePipelineState,
    argmax_p1: ComputePipelineState,
    argmax_p1_icb: ComputePipelineState,
    argmax_p2: ComputePipelineState,
    argmax_p2_icb: ComputePipelineState,
    gate_apply: ComputePipelineState,
    gate_apply_icb: ComputePipelineState,
    gate_apply_steel_f16: ComputePipelineState,
    gate_apply_steel_f16_icb: ComputePipelineState,
    gate_down_x3: ComputePipelineState,
    gate_down_x3_par: ComputePipelineState,
    gate_down_x3_icb: ComputePipelineState,
    gate_down_x3_rows_t_icb: ComputePipelineState,
    gate_down_x3_rows_t_2304_icb: ComputePipelineState,
    gate_apply_x3: ComputePipelineState,
    gate_apply_x3_icb: ComputePipelineState,
    moe_w13_nvfp4: ComputePipelineState,
    moe_w13_nvfp4_icb: ComputePipelineState,
    moe_w13_q8: ComputePipelineState,
    moe_w13_q8_icb: ComputePipelineState,
    moe_w2_nvfp4: ComputePipelineState,
    moe_w2_nvfp4_icb: ComputePipelineState,
    moe_w2_q8: ComputePipelineState,
    moe_w2_q8_icb: ComputePipelineState,
    wnorm: ComputePipelineState,
    wnorm_icb: ComputePipelineState,
    wnorm_x3: ComputePipelineState,
    wnorm_x3_icb: ComputePipelineState,
    scale_l2_clip_x2: ComputePipelineState,
    scale_l2_clip_x2_icb: ComputePipelineState,
    kv_conv_norm: ComputePipelineState,
    kv_conv_norm_icb: ComputePipelineState,
    sconv_res_ar_mix: ComputePipelineState,
    sconv_res_ar_mix_icb: ComputePipelineState,
    sconv_res_ar_mix_2304: ComputePipelineState,
    sconv_res_ar_mix_2304_icb: ComputePipelineState,
    gqa_block_attn: ComputePipelineState,
    gqa_block_attn_icb: ComputePipelineState,
    gqa_block_attn_splitk: ComputePipelineState,
    gqa_block_attn_splitk_icb: ComputePipelineState,
    gqa_block_attn_splitk_d128: ComputePipelineState,
    gqa_block_attn_splitk_d128_icb: ComputePipelineState,
    gqa_block_attn_combine: ComputePipelineState,
    gqa_block_attn_combine_icb: ComputePipelineState,
    dyn_conv: ComputePipelineState,
    dyn_conv_icb: ComputePipelineState,
    bf16_bsa_p1: ComputePipelineState,
    bf16_bsa_p1_icb: ComputePipelineState,
    bf16_bsa_p2: ComputePipelineState,
    bf16_bsa_p2_icb: ComputePipelineState,
    moe_router_group: ComputePipelineState,
    moe_router_group_icb: ComputePipelineState,
    moe_route_topk_group_rows: ComputePipelineState,
    moe_route_topk_group_rows_icb: ComputePipelineState,
    moe_w13_grouped_nvfp4: ComputePipelineState,
    moe_w13_grouped_nvfp4_icb: ComputePipelineState,
    moe_w13_grouped_q8: ComputePipelineState,
    moe_w13_grouped_q8_icb: ComputePipelineState,
    moe_w2_grouped_nvfp4: ComputePipelineState,
    moe_w2_grouped_nvfp4_icb: ComputePipelineState,
    moe_w2_grouped_q8: ComputePipelineState,
    moe_w2_grouped_q8_icb: ComputePipelineState,
    moe_sum: ComputePipelineState,
    moe_sum_icb: ComputePipelineState,
}

static PIPES: OnceLock<Result<Pipes, String>> = OnceLock::new();

fn pipes() -> Result<&'static Pipes, String> {
    PIPES
        .get_or_init(build_pipes)
        .as_ref()
        .map_err(Clone::clone)
}

fn build_pipes() -> Result<Pipes, String> {
    let dev = crate::device::metal_device().ok_or("no Metal device")?;
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .device
        .new_library_with_source(MSL_SRC, &opts)
        .map_err(|e| format!("pure_ir_match MSL compile: {e:?}"))?;
    let make = |name: &str, icb: bool| -> Result<ComputePipelineState, String> {
        let f = lib
            .get_function(name, None)
            .map_err(|e| format!("get_function({name}): {e:?}"))?;
        if icb {
            let desc = ComputePipelineDescriptor::new();
            desc.set_support_indirect_command_buffers(true);
            desc.set_compute_function(Some(&f));
            dev.device
                .new_compute_pipeline_state(&desc)
                .map_err(|e| format!("pipeline_icb({name}): {e:?}"))
        } else {
            dev.device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("pipeline({name}): {e:?}"))
        }
    };
    Ok(Pipes {
        l2_clip: make("rlx_l2_clip", false)?,
        l2_clip_icb: make("rlx_l2_clip", true)?,
        sconv: make("rlx_sconv_causal", false)?,
        sconv_icb: make("rlx_sconv_causal", true)?,
        ar_mix: make("rlx_ar_mix", false)?,
        ar_mix_icb: make("rlx_ar_mix", true)?,
        ar_mix_2304: make("rlx_ar_mix_2304", false)?,
        ar_mix_2304_icb: make("rlx_ar_mix_2304", true)?,
        gqa_decode: make("rlx_rel_bias_gqa_decode", false)?,
        gqa_decode_icb: make("rlx_rel_bias_gqa_decode", true)?,
        gqa_splitk: make("rlx_rel_bias_gqa_splitk", false)?,
        gqa_splitk_icb: make("rlx_rel_bias_gqa_splitk", true)?,
        gqa_reduce: make("rlx_rel_bias_gqa_reduce", false)?,
        gqa_reduce_icb: make("rlx_rel_bias_gqa_reduce", true)?,
        gqa_mask_bounds: make("rlx_gqa_mask_bounds", false)?,
        gqa_mask_bounds_icb: make("rlx_gqa_mask_bounds", true)?,
        gqa_steel: make("rlx_rel_bias_gqa_steel", false)?,
        gqa_steel_icb: make("rlx_rel_bias_gqa_steel", true)?,
        gqa_steel_tab: make("rlx_rel_bias_gqa_steel_tab", false)?,
        gqa_steel_tab_icb: make("rlx_rel_bias_gqa_steel_tab", true)?,
        moe_route: make("rlx_moe_route", false)?,
        moe_route_icb: make("rlx_moe_route", true)?,
        moe_route_gemv_sk4: make("rlx_moe_route_gemv_sk4", false)?,
        moe_route_gemv_sk4_icb: make("rlx_moe_route_gemv_sk4", true)?,
        moe_route_topk_par: make("rlx_moe_route_topk_par", false)?,
        moe_route_topk_par_icb: make("rlx_moe_route_topk_par", true)?,
        moe_swiglu: make("rlx_moe_swiglu", false)?,
        moe_swiglu_icb: make("rlx_moe_swiglu", true)?,
        moe_w2_reduce: make("rlx_moe_w2_reduce", false)?,
        moe_w2_reduce_icb: make("rlx_moe_w2_reduce", true)?,
        gate_down_transpose: make("rlx_gate_down_transpose", false)?,
        gate_down: make("rlx_gate_down", false)?,
        gate_down_par: make("rlx_gate_down_par", false)?,
        gate_down_icb: make("rlx_gate_down", true)?,
        gate_down_rows_t_icb: make("rlx_gate_down_rows_t", true)?,
        gate_down_rows_t_2304_icb: make("rlx_gate_down_rows_t_2304", true)?,
        gate_down_norms_icb: make("rlx_gate_down_norms", true)?,
        gate_down_steel_f16_icb: make("rlx_gate_down_steel_f16", true)?,
        gate_down_steel_f16_sk_icb: make("rlx_gate_down_steel_f16_sk", true)?,
        gate_down_reduce_icb: make("rlx_gate_down_reduce", true)?,
        argmax_rows: make("rlx_argmax_rows", false)?,
        argmax_rows_icb: make("rlx_argmax_rows", true)?,
        argmax_p1: make("rlx_argmax_p1", false)?,
        argmax_p1_icb: make("rlx_argmax_p1", true)?,
        argmax_p2: make("rlx_argmax_p2", false)?,
        argmax_p2_icb: make("rlx_argmax_p2", true)?,
        gate_apply: make("rlx_gate_apply_v4", false)?,
        gate_apply_icb: make("rlx_gate_apply_v4", true)?,
        gate_apply_steel_f16: make("rlx_gate_apply_steel_f16", false)?,
        gate_apply_steel_f16_icb: make("rlx_gate_apply_steel_f16", true)?,
        gate_down_x3: make("rlx_gate_down_x3", false)?,
        gate_down_x3_par: make("rlx_gate_down_x3_par", false)?,
        gate_down_x3_icb: make("rlx_gate_down_x3", true)?,
        gate_down_x3_rows_t_icb: make("rlx_gate_down_x3_rows_t", true)?,
        gate_down_x3_rows_t_2304_icb: make("rlx_gate_down_x3_rows_t_2304", true)?,
        gate_apply_x3: make("rlx_gate_apply_x3", false)?,
        gate_apply_x3_icb: make("rlx_gate_apply_x3", true)?,
        moe_w13_nvfp4: make("rlx_moe_w13_decode_nvfp4", false)?,
        moe_w13_nvfp4_icb: make("rlx_moe_w13_decode_nvfp4", true)?,
        moe_w13_q8: make("rlx_moe_w13_decode_q8", false)?,
        moe_w13_q8_icb: make("rlx_moe_w13_decode_q8", true)?,
        moe_w2_nvfp4: make("rlx_moe_w2_decode_nvfp4", false)?,
        moe_w2_nvfp4_icb: make("rlx_moe_w2_decode_nvfp4", true)?,
        moe_w2_q8: make("rlx_moe_w2_decode_q8", false)?,
        moe_w2_q8_icb: make("rlx_moe_w2_decode_q8", true)?,
        wnorm: make("rlx_wnorm", false)?,
        wnorm_icb: make("rlx_wnorm", true)?,
        wnorm_x3: make("rlx_wnorm_x3", false)?,
        wnorm_x3_icb: make("rlx_wnorm_x3", true)?,
        scale_l2_clip_x2: make("rlx_scale_l2_clip_x2", false)?,
        scale_l2_clip_x2_icb: make("rlx_scale_l2_clip_x2", true)?,
        kv_conv_norm: make("rlx_kv_conv_norm", false)?,
        kv_conv_norm_icb: make("rlx_kv_conv_norm", true)?,
        sconv_res_ar_mix: make("rlx_sconv_res_ar_mix", false)?,
        sconv_res_ar_mix_icb: make("rlx_sconv_res_ar_mix", true)?,
        sconv_res_ar_mix_2304: make("rlx_sconv_res_ar_mix_2304", false)?,
        sconv_res_ar_mix_2304_icb: make("rlx_sconv_res_ar_mix_2304", true)?,
        gqa_block_attn: make("rlx_gqa_block_attn", false)?,
        gqa_block_attn_icb: make("rlx_gqa_block_attn", true)?,
        gqa_block_attn_splitk: make("rlx_gqa_block_attn_splitk", false)?,
        gqa_block_attn_splitk_icb: make("rlx_gqa_block_attn_splitk", true)?,
        gqa_block_attn_splitk_d128: make("rlx_gqa_block_attn_splitk_d128", false)?,
        gqa_block_attn_splitk_d128_icb: make("rlx_gqa_block_attn_splitk_d128", true)?,
        gqa_block_attn_combine: make("rlx_gqa_block_attn_combine", false)?,
        gqa_block_attn_combine_icb: make("rlx_gqa_block_attn_combine", true)?,
        dyn_conv: make("rlx_dyn_conv", false)?,
        dyn_conv_icb: make("rlx_dyn_conv", true)?,
        bf16_bsa_p1: make("rlx_bf16_bias_softcap_argmax_p1", false)?,
        bf16_bsa_p1_icb: make("rlx_bf16_bias_softcap_argmax_p1", true)?,
        bf16_bsa_p2: make("rlx_bf16_bias_softcap_argmax_p2", false)?,
        bf16_bsa_p2_icb: make("rlx_bf16_bias_softcap_argmax_p2", true)?,
        moe_router_group: make("rlx_moe_router_group", false)?,
        moe_router_group_icb: make("rlx_moe_router_group", true)?,
        moe_route_topk_group_rows: make("rlx_moe_route_topk_group_rows", false)?,
        moe_route_topk_group_rows_icb: make("rlx_moe_route_topk_group_rows", true)?,
        moe_w13_grouped_nvfp4: make("rlx_moe_w13_grouped_nvfp4", false)?,
        moe_w13_grouped_nvfp4_icb: make("rlx_moe_w13_grouped_nvfp4", true)?,
        moe_w13_grouped_q8: make("rlx_moe_w13_grouped_q8", false)?,
        moe_w13_grouped_q8_icb: make("rlx_moe_w13_grouped_q8", true)?,
        moe_w2_grouped_nvfp4: make("rlx_moe_w2_grouped_nvfp4", false)?,
        moe_w2_grouped_nvfp4_icb: make("rlx_moe_w2_grouped_nvfp4", true)?,
        moe_w2_grouped_q8: make("rlx_moe_w2_grouped_q8", false)?,
        moe_w2_grouped_q8_icb: make("rlx_moe_w2_grouped_q8", true)?,
        moe_sum: make("rlx_moe_sum", false)?,
        moe_sum_icb: make("rlx_moe_sum", true)?,
    })
}

fn ensure_registered() {
    static REG: Once = Once::new();
    REG.call_once(|| {
        register_metal_gpu_kernel(Arc::new(L2ClipKernel));
        register_metal_gpu_kernel(Arc::new(SconvKernel));
        register_metal_gpu_kernel(Arc::new(ArMixKernel));
        register_metal_gpu_kernel(Arc::new(RelBiasGqaKernel));
        register_metal_gpu_kernel(Arc::new(MoeRouteKernel));
        register_metal_gpu_kernel(Arc::new(MoeRouteMmKernel));
        register_metal_gpu_kernel(Arc::new(MoeSwigluKernel));
        register_metal_gpu_kernel(Arc::new(MoeW2ReduceKernel));
        register_metal_gpu_kernel(Arc::new(GateDownKernel));
        register_metal_gpu_kernel(Arc::new(GateApplyKernel));
        register_metal_gpu_kernel(Arc::new(GateDownX3Kernel));
        register_metal_gpu_kernel(Arc::new(GateApplyX3Kernel));
        register_metal_gpu_kernel(Arc::new(MoeW13DecodeKernel));
        register_metal_gpu_kernel(Arc::new(MoeW2DecodeKernel));
        register_metal_gpu_kernel(Arc::new(WnormKernel));
        register_metal_gpu_kernel(Arc::new(WnormX3Kernel));
        register_metal_gpu_kernel(Arc::new(ScaleL2ClipX2Kernel));
        register_metal_gpu_kernel(Arc::new(KvConvNormKernel));
        register_metal_gpu_kernel(Arc::new(SconvResArMixKernel));
        register_metal_gpu_kernel(Arc::new(ArgmaxRowsKernel));
        register_metal_gpu_kernel(Arc::new(GqaBlockAttnKernel));
        register_metal_gpu_kernel(Arc::new(DynConvKernel));
        register_metal_gpu_kernel(Arc::new(Bf16BiasSoftcapArgmaxKernel));
    });
}

fn scratch_priv(slot: &'static OnceLock<Option<crate::mtl::Buffer>>, bytes: usize, tag: &str) -> Result<&'static crate::mtl::Buffer, String> {
    slot.get_or_init(|| {
        let dev = crate::device::metal_device()?;
        Some(dev.device.new_buffer(bytes as u64, crate::mtl::MTLResourceOptions::StorageModePrivate))
    })
    .as_ref()
    .ok_or_else(|| format!("{tag}: no metal device"))
}

const GQA_BLOCK_SCRATCH_BYTES: usize = 16 * 1 * 16 * 32 * (256 + 2) * 4;

fn gqa_block_splitk_scratch() -> Result<&'static crate::mtl::Buffer, String> {
    static SCR: OnceLock<Option<crate::mtl::Buffer>> = OnceLock::new();
    scratch_priv(&SCR, GQA_BLOCK_SCRATCH_BYTES, "rlx.metal.gqa_block_attn.splitk")
}

fn gqa_bounds_scratch() -> Result<&'static crate::mtl::Buffer, String> {
    static SCR: OnceLock<Option<crate::mtl::Buffer>> = OnceLock::new();
    scratch_priv(&SCR, 256 * 48, "rlx.metal.gqa_bounds")
}

fn gqa_splitk_scratch() -> Result<&'static crate::mtl::Buffer, String> {
    static SCR: OnceLock<Option<crate::mtl::Buffer>> = OnceLock::new();
    scratch_priv(&SCR, 8 * 32 * 8 * 528, "rlx.metal.rel_bias_gqa.splitk")
}

fn gate_sk_scratch() -> Result<&'static crate::mtl::Buffer, String> {
    static SCR: OnceLock<Option<crate::mtl::Buffer>> = OnceLock::new();
    scratch_priv(&SCR, (2 * 2048 + 4 * 2048 * 128) * 4, "rlx.metal.gate_down")
}

fn router_scratch() -> Result<&'static crate::mtl::Buffer, String> {
    static SCR: OnceLock<Option<crate::mtl::Buffer>> = OnceLock::new();
    scratch_priv(&SCR, 8 * 4 * 256 * 4, "rlx.metal.moe_route_mm")
}

fn moe_w2_scratch() -> Result<&'static crate::mtl::Buffer, String> {
    static SCR: OnceLock<Option<crate::mtl::Buffer>> = OnceLock::new();
    scratch_priv(&SCR, 128 * 8192 * 4, "rlx.metal.moe_w2_grouped")
}

fn argmax_scratch() -> Result<&'static crate::mtl::Buffer, String> {
    static SCR: OnceLock<Option<crate::mtl::Buffer>> = OnceLock::new();
    scratch_priv(&SCR, 32 * 64 * 8, "rlx.metal.argmax_rows")
}

/// Pre-allocate one shared `StorageModePrivate` buffer holding `[rank, 2*H]`
/// transposed F32 weights for all pure-IR `gate_down` / `gate_down_x3` ops
/// in an ICB segment.
pub(crate) fn build_icb_down_t_slab(
    icb_thunks: &[(&Thunk, usize)],
    dev: &crate::mtl::Device,
) -> Option<(Arc<crate::mtl::Buffer>, HashMap<(usize, u32, u32), u64>)> {
    let mut slots: HashMap<(usize, u32, u32), u64> = HashMap::new();
    let mut total = 0u64;
    let mut add = |off: usize, h: u32, rank: u32| {
        if (off & crate::thunk::SHARED_INPUT_TAG) != 0 {
            return;
        }
        let key = (off, h, rank);
        if slots.contains_key(&key) {
            return;
        }
        let bytes = (2u64 * h as u64 * rank as u64) * 4;
        if bytes == 0 {
            return;
        }
        let aligned = (total + 255) & !255;
        slots.insert(key, aligned);
        total = aligned + bytes;
    };
    for (t, _) in icb_thunks {
        let Thunk::CustomGpuOp { kernel, inputs, attrs, .. } = t else {
            continue;
        };
        match kernel.name() {
            NAME_GATE_DOWN => {
                if attrs.len() >= 12 {
                    let seq = read_u32(attrs, 0);
                    let h = read_u32(attrs, 1);
                    let rank = read_u32(attrs, 2);
                    let steel = GateDownKernel::use_steel(attrs);
                    if ((seq <= 8 && h.is_multiple_of(4) && h <= 3072) || steel)
                        && let Some(&(w, _, _)) = inputs.get(2)
                    {
                        add(w, h, rank);
                    }
                }
            }
            NAME_MOE_ROUTE_MM => {
                let is_bf16 = attrs.len() >= 28 && read_u32(attrs, 6) != 0;
                if !is_bf16 && attrs.len() >= 24 {
                    let h = read_u32(attrs, 5);
                    let e = read_u32(attrs, 1);
                    if h.is_multiple_of(4) && (h / 2) <= 3072 && e > 0 && e <= 256
                        && let Some(&(w, _, _)) = inputs.get(1)
                    {
                        add(w, h / 2, e);
                    }
                }
            }
            NAME_GATE_DOWN_X3 => {
                if attrs.len() >= 12 {
                    let seq = read_u32(attrs, 0);
                    let h = read_u32(attrs, 1);
                    let rank = read_u32(attrs, 2);
                    if seq <= 8 && h.is_multiple_of(4) && h <= 3072 {
                        for idx in [2usize, 9, 16] {
                            if let Some(&(w, _, _)) = inputs.get(idx) {
                                add(w, h, rank);
                            }
                        }
                    }
                }
            }
            NAME_REL_GQA if attrs.len() >= 24 => {
                let dr = read_u32(attrs, 4);
                let ext = read_u32(attrs, 5);
                if dr > 0 && dr.is_multiple_of(2) && dr <= 64 && ext > 0 && ext <= 2048
                    && let Some(&(w, _, _)) = inputs.get(4)
                {
                    add(w, dr / 2, ext);
                }
            }
            _ => {}
        }
    }
    if total == 0 {
        return None;
    }
    let buf = Arc::new(
        dev.new_buffer(total, crate::mtl::MTLResourceOptions::StorageModePrivate),
    );
    Some((buf, slots))
}

/// Dispatch device-side `[2*H, rank] -> [rank, 2*H]` weight transposes for
/// all pending `DownTranspose` jobs once per bind.
pub(crate) fn encode_down_transposes(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    arena: &crate::mtl::Buffer,
    weight_buffer: Option<&crate::mtl::Buffer>,
    jobs: &[crate::icb::DownTranspose],
) {
    if jobs.is_empty() {
        return;
    }
    let Ok(ps) = pipes() else {
        return;
    };
    let p = &ps.gate_down_transpose;
    for job in jobs {
        let k2 = 2u32 * job.h;
        let src_buf = if job.src_is_weight {
            weight_buffer.unwrap_or(arena)
        } else {
            arena
        };
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(src_buf), job.src_off as u64);
        enc.set_buffer(1, Some(&job.dst), job.dst_off);
        enc.set_bytes(2, 4, &job.rank as *const u32 as *const _);
        enc.set_bytes(3, 4, &k2 as *const u32 as *const _);
        enc.dispatch_threads(
            MTLSize { width: k2 as u64, height: job.rank.max(1) as u64, depth: 1 },
            MTLSize { width: 16, height: 16, depth: 1 },
        );
    }
}

// ── Shared helpers ──────────────────────────────────────────────────────────

fn static_dims(s: &Shape) -> Option<Vec<usize>> {
    if s.dtype() != DType::F32 {
        return None;
    }
    s.dims()
        .iter()
        .map(|d| match d {
            Dim::Static(n) => Some(*n),
            Dim::Dynamic(_) => None,
        })
        .collect()
}

fn unwrap_expand(g: &Graph, mut id: NodeId) -> NodeId {
    while let Op::Expand { .. } = g.node(id).op {
        if g.node(id).inputs.len() == 1 {
            id = g.node(id).inputs[0];
        } else {
            break;
        }
    }
    id
}

fn scalar_const(g: &Graph, id: NodeId) -> Option<f32> {
    let n = g.node(unwrap_expand(g, id));
    if n.shape.dtype() != DType::F32 || n.shape.num_elements() != Some(1) {
        return None;
    }
    let Op::Constant { data } = &n.op else {
        return None;
    };
    if data.len() != 4 {
        return None;
    }
    Some(f32::from_le_bytes([data[0], data[1], data[2], data[3]]))
}

fn bin_pair(g: &Graph, id: NodeId, want: BinaryOp) -> Option<(NodeId, NodeId)> {
    let n = g.node(id);
    match &n.op {
        Op::Binary(op) if *op == want && n.inputs.len() == 2 => Some((n.inputs[0], n.inputs[1])),
        _ => None,
    }
}

fn bin_with_scalar(g: &Graph, id: NodeId, want: BinaryOp, comm: bool) -> Option<(NodeId, f32)> {
    let (a, b) = bin_pair(g, id, want)?;
    if let Some(v) = scalar_const(g, b) {
        return Some((a, v));
    }
    if comm && let Some(v) = scalar_const(g, a) {
        return Some((b, v));
    }
    None
}

fn match_add_mul(g: &Graph, id: NodeId) -> Option<(NodeId, NodeId, NodeId)> {
    let n = g.node(id);
    if matches!(n.op, Op::GatedResidual) && n.inputs.len() == 3 {
        return Some((n.inputs[0], n.inputs[1], n.inputs[2]));
    }
    let (lhs, rhs) = bin_pair(g, id, BinaryOp::Add)?;
    if let Some((ma, mb)) = bin_pair(g, rhs, BinaryOp::Mul) {
        return Some((lhs, ma, mb));
    }
    if let Some((ma, mb)) = bin_pair(g, lhs, BinaryOp::Mul) {
        return Some((rhs, ma, mb));
    }
    None
}

fn live_mask(g: &Graph) -> Vec<bool> {
    let mut live = vec![false; g.nodes().len()];
    let mut stk = g.outputs.clone();
    while let Some(id) = stk.pop() {
        let idx = id.0 as usize;
        if idx < live.len() && !live[idx] {
            live[idx] = true;
            stk.extend_from_slice(&g.node(id).inputs);
        }
    }
    live
}

fn build_consumers(g: &Graph) -> Vec<Vec<NodeId>> {
    let n = g.nodes().len();
    let mut live = vec![false; n];
    let mut stack = g.outputs.clone();
    while let Some(id) = stack.pop() {
        let idx = id.0 as usize;
        if idx < n && !live[idx] {
            live[idx] = true;
            stack.extend_from_slice(&g.node(id).inputs);
        }
    }
    let mut out = vec![Vec::new(); n];
    for nd in g.nodes() {
        if !live[nd.id.0 as usize] {
            continue;
        }
        for &inp in &nd.inputs {
            out[inp.0 as usize].push(nd.id);
        }
    }
    out
}

#[inline]
fn write_constants<T: Copy>(d: &MetalIcbDispatch, val: &T) {
    write_constants_at(d, d.cb_off, val);
}

#[inline]
fn write_constants_at<T: Copy>(d: &MetalIcbDispatch, cb_off: usize, val: &T) {
    assert!(std::mem::size_of::<T>() <= crate::icb::CONSTANTS_BYTES_PER_CMD);
    unsafe {
        let dst = (d.constants.contents() as *mut u8).add(cb_off);
        std::ptr::copy_nonoverlapping(val as *const T as *const u8, dst, std::mem::size_of::<T>());
    }
}

#[inline]
fn icb_resolve<'a>(d: &MetalIcbDispatch<'a>, tagged: usize) -> (&'a crate::mtl::Buffer, usize) {
    crate::icb::icb_resolve_off_with_shared(
        tagged,
        d.arena,
        d.weight_buffer,
        d.shared_input_buffer,
    )
}

#[inline]
fn read_u32(bytes: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_f32(bytes: &[u8], idx: usize) -> f32 {
    f32::from_bits(read_u32(bytes, idx))
}

fn input_prefix_end(g: &Graph) -> usize {
    g.nodes()
        .iter()
        .rposition(|n| matches!(n.op, Op::Input { .. }))
        .map(|i| i + 1)
        .unwrap_or(0)
}

/// Move `Op::Param` / `Op::Constant` nodes created past the `Op::Input` prefix
/// immediately after that prefix so every downstream matcher sees weights and
/// scalars ordered before compute nodes while keeping all `Op::Input` IDs fixed.
fn hoist_params_and_consts(g: &mut Graph) {
    if !g.sym_attrs().is_empty() || !g.sym_defs().is_empty() {
        return;
    }
    let prefix = input_prefix_end(g);
    let len = g.nodes().len();
    if prefix >= len {
        return;
    }
    let out_set: HashSet<NodeId> = g.outputs.iter().copied().collect();
    let mut hoisted = Vec::new();
    let mut rest = Vec::new();
    for idx in prefix..len {
        let n = &g.nodes()[idx];
        let is_leaf = matches!(n.op, Op::Param { .. } | Op::Constant { .. })
            && n.inputs.is_empty()
            && !out_set.contains(&n.id);
        if is_leaf {
            hoisted.push(idx);
        } else {
            rest.push(idx);
        }
    }
    if hoisted.is_empty() {
        return;
    }
    let mut old_to_new = vec![NodeId(0); len];
    for i in 0..prefix {
        old_to_new[i] = NodeId(i as u32);
    }
    let mut pos = prefix;
    for &old_i in &hoisted {
        old_to_new[old_i] = NodeId(pos as u32);
        pos += 1;
    }
    for &old_i in &rest {
        old_to_new[old_i] = NodeId(pos as u32);
        pos += 1;
    }
    let snap = g.nodes().to_vec();
    let nodes = g.nodes_mut();
    for (old_i, new_id) in old_to_new.iter().enumerate() {
        let mut nd = snap[old_i].clone();
        nd.id = *new_id;
        for inp in &mut nd.inputs {
            *inp = old_to_new[inp.0 as usize];
        }
        nodes[new_id.0 as usize] = nd;
    }
    for oid in &mut g.outputs {
        *oid = old_to_new[oid.0 as usize];
    }
}

/// Topologically sort nodes strictly after the `Op::Input` prefix if any node
/// references an operand with `input.0 >= node.0`.
fn topo_sort_after_inputs(g: &mut Graph) {
    if !g.sym_attrs().is_empty() || !g.sym_defs().is_empty() {
        return;
    }
    let len = g.nodes().len();
    let needs_sort = g
        .nodes()
        .iter()
        .any(|n| n.inputs.iter().any(|&inp| inp.0 >= n.id.0));
    if !needs_sort {
        return;
    }
    let prefix = input_prefix_end(g);
    let mut indeg = vec![0usize; len];
    let mut users = vec![Vec::new(); len];
    for idx in prefix..len {
        for &inp in &g.nodes()[idx].inputs {
            let u = inp.0 as usize;
            if u >= prefix {
                indeg[idx] += 1;
                users[u].push(idx);
            }
        }
    }
    // Preserve original node order, except `Narrow` views created at the graph tail
    // by x3 fusions inherit their producer's priority so all 3 slots fire together.
    let prio: Vec<usize> = (0..len)
        .map(|idx| {
            let nd = g.node(NodeId(idx as u32));
            if let Op::Narrow { axis: 0, .. } = nd.op
                && let Some(&src) = nd.inputs.first()
                && let Op::Custom { name, .. } = &g.node(src).op
                && (name == NAME_WNORM_X3 || name == NAME_GATE_APPLY_X3)
            {
                src.0 as usize
            } else {
                idx
            }
        })
        .collect();
    let mut heap = std::collections::BinaryHeap::new();
    for idx in prefix..len {
        if indeg[idx] == 0 {
            heap.push((std::cmp::Reverse(prio[idx]), std::cmp::Reverse(idx)));
        }
    }
    let mut order = Vec::with_capacity(len - prefix);
    while let Some((_, std::cmp::Reverse(u))) = heap.pop() {
        order.push(u);
        for &v in &users[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                heap.push((std::cmp::Reverse(prio[v]), std::cmp::Reverse(v)));
            }
        }
    }
    if order.len() != len - prefix {
        return;
    }
    let mut old_to_new = vec![NodeId(0); len];
    for i in 0..prefix {
        old_to_new[i] = NodeId(i as u32);
    }
    for (k, &old_i) in order.iter().enumerate() {
        old_to_new[old_i] = NodeId((prefix + k) as u32);
    }
    let snap = g.nodes().to_vec();
    let nodes = g.nodes_mut();
    for (old_i, new_id) in old_to_new.iter().enumerate() {
        let mut nd = snap[old_i].clone();
        nd.id = *new_id;
        for inp in &mut nd.inputs {
            *inp = old_to_new[inp.0 as usize];
        }
        nodes[new_id.0 as usize] = nd;
    }
    for oid in &mut g.outputs {
        *oid = old_to_new[oid.0 as usize];
    }
}

fn replace_uses_outside(g: &mut Graph, old_id: NodeId, new_id: NodeId, skip: &[NodeId]) {
    for n in g.nodes_mut() {
        if skip.contains(&n.id) {
            continue;
        }
        for inp in &mut n.inputs {
            if *inp == old_id {
                *inp = new_id;
            }
        }
    }
    for oid in &mut g.outputs {
        if *oid == old_id {
            *oid = new_id;
        }
    }
}

fn make_narrow0(g: &mut Graph, src: NodeId, start: usize, len: usize, _out_dims: &[usize]) -> NodeId {
    g.narrow_(src, 0, start, len)
}

fn make_reshape(g: &mut Graph, src: NodeId, dims: &[usize]) -> NodeId {
    g.reshape(src, dims.iter().map(|&d| d as i64).collect(), Shape::new(dims, DType::F32))
}

// ── 1. L2 Clip matcher & kernel ─────────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct L2ClipParams {
    x_off: u64,
    s_off: u64,
    out_off: u64,
    r: u32,
    c: u32,
    thr: f32,
    eps: f32,
    h_mod: u32,
    scale_mode: u32,
}

#[derive(Debug)]
struct L2ClipKernel;

impl MetalGpuKernel for L2ClipKernel {
    fn name(&self) -> &str {
        NAME_L2_CLIP
    }
    fn supports_icb(&self) -> bool {
        true
    }
    fn supports_64bit_offsets(&self) -> bool {
        true
    }
    fn io_pure_output(&self) -> bool {
        true
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.l2_clip;
        let (x_buf, x_off) = d.resolve_off(d.inputs[0].0);
        let (s_buf, s_off) = if d.inputs.len() > 1 {
            d.resolve_off(d.inputs[1].0)
        } else {
            (d.arena, 0)
        };
        let (o_buf, o_off) = d.resolve_off(d.output.0);
        let params = L2ClipParams {
            x_off: x_off as u64,
            s_off: s_off as u64,
            out_off: o_off as u64,
            r: read_u32(d.attrs, 0),
            c: read_u32(d.attrs, 1),
            thr: read_f32(d.attrs, 2),
            eps: read_f32(d.attrs, 3),
            h_mod: read_u32(d.attrs, 4),
            scale_mode: read_u32(d.attrs, 5),
        };
        d.encoder.set_compute_pipeline_state(p);
        d.encoder.set_buffer(0, Some(x_buf), 0);
        d.encoder.set_buffer(1, Some(s_buf), 0);
        d.encoder.set_buffer(2, Some(o_buf), 0);
        d.encoder.set_bytes(
            3,
            std::mem::size_of::<L2ClipParams>() as u64,
            &params as *const L2ClipParams as *const _,
        );
        d.encoder.dispatch_thread_groups(
            MTLSize {
                width: params.r as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let p = &pipes()?.l2_clip_icb;
        let (x_buf, x_off) = icb_resolve(d, d.inputs[0].0);
        let (s_buf, s_off) = if d.inputs.len() > 1 {
            icb_resolve(d, d.inputs[1].0)
        } else {
            (d.arena, 0)
        };
        let (o_buf, o_off) = icb_resolve(d, d.output.0);
        let params = L2ClipParams {
            x_off: x_off as u64,
            s_off: s_off as u64,
            out_off: o_off as u64,
            r: read_u32(d.attrs, 0),
            c: read_u32(d.attrs, 1),
            thr: read_f32(d.attrs, 2),
            eps: read_f32(d.attrs, 3),
            h_mod: read_u32(d.attrs, 4),
            scale_mode: read_u32(d.attrs, 5),
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        d.cmd.set_kernel_buffer(0, Some(x_buf), 0);
        d.cmd.set_kernel_buffer(1, Some(s_buf), 0);
        d.cmd.set_kernel_buffer(2, Some(o_buf), 0);
        d.cmd.set_kernel_buffer(3, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize {
                width: params.r as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        Ok(true)
    }
}

fn rewrite_l2_clip(g: &mut Graph) -> usize {
    let consumers = build_consumers(g);
    let outputs: HashSet<NodeId> = g.outputs.iter().copied().collect();
    let mut hits = Vec::new();
    for node in g.nodes() {
        let Some(x_dims) = static_dims(&node.shape) else {
            continue;
        };
        if x_dims.len() < 2 {
            continue;
        }
        let c = *x_dims.last().unwrap();
        if c == 0 {
            continue;
        }
        let r: usize = x_dims[..x_dims.len() - 1].iter().product();
        if r == 0 {
            continue;
        }
        let Some((lhs, rhs)) = bin_pair(g, node.id, BinaryOp::Mul) else {
            continue;
        };
        let try_order = |(cand_x, cand_min): (NodeId, NodeId)| -> Option<(NodeId, f32, f32)> {
            if g.node(cand_x).shape != node.shape {
                return None;
            }
            let (div_id, one_val) = bin_with_scalar(g, cand_min, BinaryOp::Min, true)?;
            if (one_val - 1.0).abs() > 1e-6 {
                return None;
            }
            let (a_div, b_div) = bin_pair(g, div_id, BinaryOp::Div)?;
            let thr_val = scalar_const(g, a_div)?;
            let (sqrt_id, eps_val) = bin_with_scalar(g, b_div, BinaryOp::Add, true)?;
            let sqrt_node = g.node(sqrt_id);
            if !matches!(sqrt_node.op, Op::Activation(Activation::Sqrt)) || sqrt_node.inputs.len() != 1 {
                return None;
            }
            let sum_node = g.node(sqrt_node.inputs[0]);
            let Op::Reduce {
                op: ReduceOp::Sum,
                axes,
                keep_dim: true,
            } = &sum_node.op
            else {
                return None;
            };
            if axes.as_slice() != [x_dims.len() - 1] || sum_node.inputs.len() != 1 {
                return None;
            }
            let (sq_a, sq_b) = bin_pair(g, sum_node.inputs[0], BinaryOp::Mul)?;
            if sq_a != cand_x || sq_b != cand_x {
                return None;
            }
            Some((cand_x, thr_val, eps_val))
        };
        let Some((x_id, thr, eps)) = try_order((lhs, rhs)).or_else(|| try_order((rhs, lhs))) else {
            continue;
        };
        // Fold optional per-head / per-elem pre-scale `x = raw * scale`.
        let mut final_x = x_id;
        let mut scale_id: Option<NodeId> = None;
        let mut h_mod = 1u32;
        let mut scale_mode = 0u32;
        if !outputs.contains(&x_id) && consumers[x_id.0 as usize].len() <= 3 {
            // Check all consumers of `x_id` belong to this clip pattern.
            let x_node = g.node(x_id);
            if let Some((sa, sb)) = bin_pair(g, x_id, BinaryOp::Mul) {
                let fold = |(raw, sc): (NodeId, NodeId)| -> Option<(NodeId, NodeId, u32, u32)> {
                    if g.node(raw).shape != x_node.shape {
                        return None;
                    }
                    let sc_dims = static_dims(&g.node(sc).shape)?;
                    if x_dims.len() >= 2 {
                        let h = x_dims[x_dims.len() - 2];
                        if sc_dims == [h, 1] || sc_dims == [1, h, 1] {
                            return Some((raw, sc, h as u32, 1));
                        }
                        if sc_dims == [h, c] || sc_dims == [1, h, c] {
                            return Some((raw, sc, h as u32, 2));
                        }
                    }
                    None
                };
                if let Some((raw, sc, hm, sm)) = fold((sa, sb)).or_else(|| fold((sb, sa))) {
                    let all_ours = consumers[x_id.0 as usize]
                        .iter()
                        .all(|&cid| cid == node.id || g.node(cid).inputs.contains(&x_id));
                    if all_ours && consumers[x_id.0 as usize].len() == 3 {
                        final_x = raw;
                        scale_id = Some(sc);
                        h_mod = hm;
                        scale_mode = sm;
                    }
                }
            }
        }
        let mut attrs = Vec::with_capacity(24);
        attrs.extend_from_slice(&(r as u32).to_le_bytes());
        attrs.extend_from_slice(&(c as u32).to_le_bytes());
        attrs.extend_from_slice(&thr.to_bits().to_le_bytes());
        attrs.extend_from_slice(&eps.to_bits().to_le_bytes());
        attrs.extend_from_slice(&h_mod.to_le_bytes());
        attrs.extend_from_slice(&scale_mode.to_le_bytes());
        let inputs = match scale_id {
            Some(sc) => vec![final_x, sc],
            None => vec![final_x],
        };
        hits.push((node.id, inputs, attrs));
    }
    if hits.is_empty() {
        return 0;
    }
    ensure_registered();
    let count = hits.len();
    for (nid, inputs, attrs) in hits {
        let nd = &mut g.nodes_mut()[nid.0 as usize];
        nd.op = Op::Custom {
            name: NAME_L2_CLIP.into(),
            num_inputs: inputs.len() as u32,
            attrs,
        };
        nd.inputs = inputs;
    }
    count
}

// ── 2. Causal 4-tap depthwise conv + tail view matcher & kernel ─────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct SconvParams {
    x_off: u64,
    w_off: u64,
    st_off: u64,
    dyn_off: u64,
    tail_off: u64,
    out_off: u64,
    seq: u32,
    c: u32,
    heads: u32,
    has_dyn: u32,
    has_tail: u32,
    scale: f32,
}

#[derive(Debug)]
struct SconvKernel;

impl SconvKernel {
    fn pack_params(
        attrs: &[u8],
        x_off: usize,
        w_off: usize,
        st_off: usize,
        dyn_off: usize,
        tail_off: usize,
        out_off: usize,
    ) -> SconvParams {
        SconvParams {
            x_off: x_off as u64,
            w_off: w_off as u64,
            st_off: st_off as u64,
            dyn_off: dyn_off as u64,
            tail_off: tail_off as u64,
            out_off: out_off as u64,
            seq: read_u32(attrs, 0),
            c: read_u32(attrs, 1),
            heads: read_u32(attrs, 2),
            has_dyn: read_u32(attrs, 3),
            has_tail: read_u32(attrs, 4),
            scale: read_f32(attrs, 5),
        }
    }
}

impl MetalGpuKernel for SconvKernel {
    fn name(&self) -> &str {
        NAME_SCONV
    }
    fn supports_icb(&self) -> bool {
        true
    }
    fn supports_64bit_offsets(&self) -> bool {
        true
    }
    fn io_pure_output(&self) -> bool {
        true
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.sconv;
        let has_dyn = read_u32(d.attrs, 3) != 0;
        let has_tail = read_u32(d.attrs, 4) != 0;
        let (x_buf, x_off) = d.resolve_off(d.inputs[0].0);
        let (w_buf, w_off) = d.resolve_off(d.inputs[1].0);
        let (st_buf, st_off) = d.resolve_off(d.inputs[2].0);
        let mut idx = 3usize;
        let (dyn_buf, dyn_off) = if has_dyn {
            let r = d.resolve_off(d.inputs[idx].0);
            idx += 1;
            r
        } else {
            (d.arena, 0)
        };
        let (tail_buf, tail_off) = if has_tail {
            d.resolve_off(d.inputs[idx].0)
        } else {
            (d.arena, 0)
        };
        let (o_buf, o_off) = d.resolve_off(d.output.0);
        let params = Self::pack_params(d.attrs, x_off, w_off, st_off, dyn_off, tail_off, o_off);
        let rows = if has_tail { params.seq + 3 } else { params.seq };
        d.encoder.set_compute_pipeline_state(p);
        d.encoder.set_buffer(0, Some(x_buf), 0);
        d.encoder.set_buffer(1, Some(w_buf), 0);
        d.encoder.set_buffer(2, Some(st_buf), 0);
        d.encoder.set_buffer(3, Some(dyn_buf), 0);
        d.encoder.set_buffer(4, Some(tail_buf), 0);
        d.encoder.set_buffer(5, Some(o_buf), 0);
        d.encoder.set_bytes(
            6,
            std::mem::size_of::<SconvParams>() as u64,
            &params as *const SconvParams as *const _,
        );
        d.encoder.dispatch_threads(
            MTLSize {
                width: params.c as u64,
                height: rows as u64,
                depth: 1,
            },
            MTLSize {
                width: (params.c as u64).clamp(1, 64),
                height: (rows as u64).clamp(1, 4),
                depth: 1,
            },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let p = &pipes()?.sconv_icb;
        let has_dyn = read_u32(d.attrs, 3) != 0;
        let has_tail = read_u32(d.attrs, 4) != 0;
        let (x_buf, x_off) = icb_resolve(d, d.inputs[0].0);
        let (w_buf, w_off) = icb_resolve(d, d.inputs[1].0);
        let (st_buf, st_off) = icb_resolve(d, d.inputs[2].0);
        let mut idx = 3usize;
        let (dyn_buf, dyn_off) = if has_dyn {
            let r = icb_resolve(d, d.inputs[idx].0);
            idx += 1;
            r
        } else {
            (d.arena, 0)
        };
        let (tail_buf, tail_off) = if has_tail {
            icb_resolve(d, d.inputs[idx].0)
        } else {
            (d.arena, 0)
        };
        let (o_buf, o_off) = icb_resolve(d, d.output.0);
        let params = Self::pack_params(d.attrs, x_off, w_off, st_off, dyn_off, tail_off, o_off);
        let rows = if has_tail { params.seq + 3 } else { params.seq };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        d.cmd.set_kernel_buffer(0, Some(x_buf), 0);
        d.cmd.set_kernel_buffer(1, Some(w_buf), 0);
        d.cmd.set_kernel_buffer(2, Some(st_buf), 0);
        d.cmd.set_kernel_buffer(3, Some(dyn_buf), 0);
        d.cmd.set_kernel_buffer(4, Some(tail_buf), 0);
        d.cmd.set_kernel_buffer(5, Some(o_buf), 0);
        d.cmd.set_kernel_buffer(6, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threads(
            MTLSize {
                width: params.c as u64,
                height: rows as u64,
                depth: 1,
            },
            MTLSize {
                width: (params.c as u64).clamp(1, 64),
                height: (rows as u64).clamp(1, 4),
                depth: 1,
            },
        );
        Ok(true)
    }
}

fn match_narrow(g: &Graph, id: NodeId, axis: usize, start: usize, len: usize) -> Option<NodeId> {
    let n = g.node(unwrap_expand(g, id));
    match &n.op {
        Op::Narrow {
            axis: a,
            start: s,
            len: l,
        } if *a == axis && *s == start && *l == len && n.inputs.len() == 1 => Some(n.inputs[0]),
        _ => None,
    }
}

fn rewrite_sconv(g: &mut Graph) -> usize {
    let consumers = build_consumers(g);
    let outs: HashSet<NodeId> = g.outputs.iter().copied().collect();
    struct Hit {
        slot: NodeId,
        xx: NodeId,
        scaled_out: NodeId,
        gathers: Vec<NodeId>,
        inputs: Vec<NodeId>,
        attrs: Vec<u8>,
        seq: usize,
    }
    let mut hits = Vec::new();
    let mut used_xx: HashSet<NodeId> = HashSet::new();
    let mut used_slots: HashSet<NodeId> = HashSet::new();

    for node in g.nodes() {
        let Some(out_dims) = static_dims(&node.shape) else {
            continue;
        };
        if out_dims.len() != 2 {
            continue;
        }
        let (t, c) = (out_dims[0], out_dims[1]);
        if t == 0 || c == 0 {
            continue;
        }
        let Some((sum_id, scale_val)) = bin_with_scalar(g, node.id, BinaryOp::Mul, true) else {
            continue;
        };
        // Walk backwards across 8 (dynamic) or 4 (static) Add steps.
        let mut cur = sum_id;
        let mut dyn_terms = Vec::new();
        // Check optional 4 dynamic terms first (lag = 3, 2, 1, 0 in reverse).
        let mut maybe_dyn: Option<(NodeId, NodeId, usize)> = None;
        {
            let mut tmp_cur = cur;
            let mut ok_dyn = true;
            for lag in (0..4usize).rev() {
                let Some((lhs, rhs)) = bin_pair(g, tmp_cur, BinaryOp::Add) else {
                    ok_dyn = false;
                    break;
                };
                let (prev, term) = (lhs, rhs);
                let term_n = g.node(term);
                if !matches!(term_n.op, Op::Reshape { .. }) || term_n.inputs.len() != 1 {
                    ok_dyn = false;
                    break;
                }
                let Some((ma, mb)) = bin_pair(g, term_n.inputs[0], BinaryOp::Mul) else {
                    ok_dyn = false;
                    break;
                };
                let ma_n = g.node(ma);
                if !matches!(ma_n.op, Op::Reshape { .. }) || ma_n.inputs.len() != 1 {
                    ok_dyn = false;
                    break;
                }
                let back = 3 - lag;
                let Some(xx_cand) = match_narrow(g, ma_n.inputs[0], 0, back, t) else {
                    ok_dyn = false;
                    break;
                };
                let Some(dw_r) = match_narrow(g, mb, 2, lag, 1) else {
                    ok_dyn = false;
                    break;
                };
                let dw_r_n = g.node(dw_r);
                if !matches!(dw_r_n.op, Op::Reshape { .. }) || dw_r_n.inputs.len() != 1 {
                    ok_dyn = false;
                    break;
                }
                let Some(ma_dims) = static_dims(&ma_n.shape) else {
                    ok_dyn = false;
                    break;
                };
                if ma_dims.len() != 3 || ma_dims[0] != t || ma_dims[1] == 0 {
                    ok_dyn = false;
                    break;
                }
                dyn_terms.push((xx_cand, dw_r_n.inputs[0], ma_dims[1]));
                tmp_cur = prev;
            }
            if ok_dyn
                && dyn_terms.len() == 4
                && dyn_terms.iter().all(|x| x.0 == dyn_terms[0].0 && x.1 == dyn_terms[0].1 && x.2 == dyn_terms[0].2)
            {
                maybe_dyn = Some(dyn_terms[0]);
                cur = tmp_cur;
            }
        }
        // Walk 4 static terms (j = 3, 2, 1, 0 in reverse).
        let mut static_terms = Vec::new();
        let mut ok_static = true;
        for j in (0..4usize).rev() {
            let Some((prev, ma, mb)) = match_add_mul(g, cur) else {
                ok_static = false;
                break;
            };
            let pair = if let (Some(xx_cand), Some(w_cand)) = (
                match_narrow(g, ma, 0, j, t),
                match_narrow(g, mb, 0, j, 1),
            ) {
                Some((xx_cand, w_cand))
            } else if let (Some(xx_cand), Some(w_cand)) = (
                match_narrow(g, mb, 0, j, t),
                match_narrow(g, ma, 0, j, 1),
            ) {
                Some((xx_cand, w_cand))
            } else {
                None
            };
            let Some((xx_cand, w_cand)) = pair else {
                ok_static = false;
                break;
            };
            static_terms.push((xx_cand, w_cand));
            cur = prev;
        }
        if !ok_static
            || static_terms.len() != 4
            || !static_terms
                .iter()
                .all(|x| x.0 == static_terms[0].0 && x.1 == static_terms[0].1)
        {
            continue;
        }
        let xx_id = static_terms[0].0;
        let w_id = static_terms[0].1;
        if let Some((dxx, _, _)) = maybe_dyn
            && dxx != xx_id
        {
            continue;
        }
        let xx_node = g.node(xx_id);
        let Op::Concat { axis: 0 } = xx_node.op else {
            continue;
        };
        if xx_node.inputs.len() != 2 || used_xx.contains(&xx_id) {
            continue;
        }
        let (state_id, x_id) = (xx_node.inputs[0], xx_node.inputs[1]);
        if x_id != cur {
            continue;
        }
        let Some(st_dims) = static_dims(&g.node(state_id).shape) else {
            continue;
        };
        let Some(x_dims) = static_dims(&g.node(x_id).shape) else {
            continue;
        };
        let Some(w_dims) = static_dims(&g.node(w_id).shape) else {
            continue;
        };
        if st_dims != [3, c] || x_dims != [t, c] || w_dims != [4, c] {
            continue;
        }

        // Check consumers of `xx_id`: internal `Narrow(0, .., t)` taps and
        // `Gather(axis=0)` tail gatherers. If `xx_id` also has external readers
        // (e.g. `Concat` for DFlash2 `conv_hist`), keep `xx_id` intact and place
        // `NAME_SCONV` on `sum_id` instead.
        let mut gathers = Vec::new();
        let mut tail_idx: Option<NodeId> = None;
        let mut has_ext_consumer = outs.contains(&xx_id);
        let mut bad_gather = false;
        for &cid in &consumers[xx_id.0 as usize] {
            let cn = g.node(cid);
            match &cn.op {
                Op::Narrow {
                    axis: 0,
                    len,
                    start,
                } if *len == t && *start <= 3 => {}
                Op::Gather { axis: 0 } if cn.inputs.len() == 2 && cn.inputs[0] == xx_id => {
                    let idx_n = cn.inputs[1];
                    if static_dims(&g.node(idx_n).shape).as_deref() != Some(&[3]) {
                        bad_gather = true;
                        break;
                    }
                    match tail_idx {
                        None => tail_idx = Some(idx_n),
                        Some(prev) if prev != idx_n => {
                            bad_gather = true;
                            break;
                        }
                        _ => {}
                    }
                    gathers.push(cid);
                }
                _ => {
                    has_ext_consumer = true;
                }
            }
        }
        if bad_gather {
            continue;
        }
        let slot = if has_ext_consumer { sum_id } else { xx_id };
        if has_ext_consumer
            && (outs.contains(&slot)
                || consumers[slot.0 as usize].as_slice() != [node.id]
                || slot.0 >= node.id.0
                || gathers.iter().any(|gid| slot.0 >= gid.0))
        {
            continue;
        }
        if used_slots.contains(&slot) {
            continue;
        }
        let mut inputs = vec![x_id, w_id, state_id];
        let (has_dyn, heads) = match maybe_dyn {
            Some((_, dw, h)) => {
                if dw.0 >= slot.0 {
                    continue;
                }
                inputs.push(dw);
                (1u32, h as u32)
            }
            None => (0u32, 1u32),
        };
        let has_tail = match tail_idx {
            Some(ti) => {
                if ti.0 >= slot.0 {
                    continue;
                }
                inputs.push(ti);
                1u32
            }
            None => 0u32,
        };
        if x_id.0 >= slot.0 || w_id.0 >= slot.0 || state_id.0 >= slot.0 {
            continue;
        }
        let mut attrs = Vec::with_capacity(24);
        attrs.extend_from_slice(&(t as u32).to_le_bytes());
        attrs.extend_from_slice(&(c as u32).to_le_bytes());
        attrs.extend_from_slice(&heads.to_le_bytes());
        attrs.extend_from_slice(&has_dyn.to_le_bytes());
        attrs.extend_from_slice(&has_tail.to_le_bytes());
        attrs.extend_from_slice(&scale_val.to_bits().to_le_bytes());
        used_xx.insert(xx_id);
        used_slots.insert(slot);
        hits.push(Hit {
            slot,
            xx: xx_id,
            scaled_out: node.id,
            gathers,
            inputs,
            attrs,
            seq: t,
        });
    }

    if hits.is_empty() {
        return 0;
    }
    ensure_registered();
    let count = hits.len();
    for h in hits {
        let nodes = g.nodes_mut();
        let xx_shape = nodes[h.xx.0 as usize].shape.clone();
        {
            let sc_nd = &mut nodes[h.slot.0 as usize];
            sc_nd.op = Op::Custom {
                name: NAME_SCONV.into(),
                num_inputs: h.inputs.len() as u32,
                attrs: h.attrs,
            };
            sc_nd.inputs = h.inputs;
            sc_nd.shape = xx_shape;
        }
        {
            let out_nd = &mut nodes[h.scaled_out.0 as usize];
            out_nd.op = Op::Narrow {
                axis: 0,
                start: 0,
                len: h.seq,
            };
            out_nd.inputs = vec![h.slot];
        }
        for gid in h.gathers {
            let g_nd = &mut nodes[gid.0 as usize];
            g_nd.op = Op::Narrow {
                axis: 0,
                start: h.seq,
                len: 3,
            };
            g_nd.inputs = vec![h.slot];
        }
    }
    count
}

// ── 3. AR-Mix matcher & kernel ──────────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct ArMixParams {
    q_off: u64,
    g_off: u64,
    b_off: u64,
    out_off: u64,
    s_offs: [u64; AR_MAX_SRCS],
    nw_offs: [u64; 4],
    nb_offs: [u64; 4],
    seq: u32,
    h: u32,
    n: u32,
    nq: u32,
    eps: f32,
    inv_scale: f32,
    norm_mask: u32,
    norm_eps: f32,
}

#[derive(Debug)]
struct ArMixKernel;

impl ArMixKernel {
    fn pack(
        attrs: &[u8],
        q_off: usize,
        g_off: usize,
        b_off: usize,
        out_off: usize,
        s_offs: [u64; AR_MAX_SRCS],
        nw_offs: [u64; 4],
        nb_offs: [u64; 4],
        norm_mask: u32,
        norm_eps: f32,
    ) -> ArMixParams {
        ArMixParams {
            q_off: q_off as u64,
            g_off: g_off as u64,
            b_off: b_off as u64,
            out_off: out_off as u64,
            s_offs,
            nw_offs,
            nb_offs,
            seq: read_u32(attrs, 0),
            h: read_u32(attrs, 1),
            n: read_u32(attrs, 2),
            nq: read_u32(attrs, 3),
            eps: read_f32(attrs, 4),
            inv_scale: read_f32(attrs, 5),
            norm_mask,
            norm_eps,
        }
    }
}

impl MetalGpuKernel for ArMixKernel {
    fn name(&self) -> &str {
        NAME_AR_MIX
    }
    fn supports_icb(&self) -> bool {
        true
    }
    fn supports_64bit_offsets(&self) -> bool {
        true
    }
    fn io_pure_output(&self) -> bool {
        true
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let n = read_u32(d.attrs, 2) as usize;
        let (q_buf, q_off) = d.resolve_off(d.inputs[0].0);
        let (g_buf, g_off) = d.resolve_off(d.inputs[1].0);
        let (b_buf, b_off) = d.resolve_off(d.inputs[2].0);
        let (o_buf, o_off) = d.resolve_off(d.output.0);
        let mut s_offs = [0u64; AR_MAX_SRCS];
        let mut s_bufs = [d.arena; AR_MAX_SRCS];
        for i in 0..n {
            let (sb, so) = d.resolve_off(d.inputs[3 + i].0);
            s_bufs[i] = sb;
            s_offs[i] = so as u64;
        }
        let norm_mask = if d.attrs.len() >= 32 { read_u32(d.attrs, 6) } else { 0 };
        let norm_eps = if d.attrs.len() >= 32 { read_f32(d.attrs, 7) } else { 1e-6 };
        let mut nw_offs = [0u64; 4];
        let mut nb_offs = [0u64; 4];
        let mut nw_bufs = [d.arena; 4];
        let mut nb_bufs = [d.arena; 4];
        let mut ni = 3 + n;
        for q in 0..4 {
            if (norm_mask & (1u32 << q)) != 0 {
                let (wb, wo) = d.resolve_off(d.inputs[ni].0);
                let (bb, bo) = d.resolve_off(d.inputs[ni + 1].0);
                nw_bufs[q] = wb;
                nw_offs[q] = wo as u64;
                nb_bufs[q] = bb;
                nb_offs[q] = bo as u64;
                ni += 2;
            }
        }
        let params = Self::pack(d.attrs, q_off, g_off, b_off, o_off, s_offs, nw_offs, nb_offs, norm_mask, norm_eps);
        let fast576 = params.h == 2304 && params.n <= 5;
        let p = if fast576 { &ps.ar_mix_2304 } else { &ps.ar_mix };
        let tg_w = if fast576 { 576 } else { 256 };
        d.encoder.set_compute_pipeline_state(p);
        d.encoder.set_buffer(0, Some(q_buf), 0);
        d.encoder.set_buffer(1, Some(g_buf), 0);
        d.encoder.set_buffer(2, Some(b_buf), 0);
        d.encoder.set_buffer(3, Some(o_buf), 0);
        for (i, sb) in s_bufs.iter().enumerate() {
            d.encoder.set_buffer(4 + i as u64, Some(*sb), 0);
        }
        for q in 0..4 {
            d.encoder.set_buffer(12 + q as u64, Some(nw_bufs[q]), 0);
            d.encoder.set_buffer(16 + q as u64, Some(nb_bufs[q]), 0);
        }
        d.encoder.set_bytes(
            20,
            std::mem::size_of::<ArMixParams>() as u64,
            &params as *const ArMixParams as *const _,
        );
        d.encoder.dispatch_thread_groups(
            MTLSize {
                width: (params.seq as u64) * (params.nq as u64),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let n = read_u32(d.attrs, 2) as usize;
        let (q_buf, q_off) = icb_resolve(d, d.inputs[0].0);
        let (g_buf, g_off) = icb_resolve(d, d.inputs[1].0);
        let (b_buf, b_off) = icb_resolve(d, d.inputs[2].0);
        let (o_buf, o_off) = icb_resolve(d, d.output.0);
        let mut s_offs = [0u64; AR_MAX_SRCS];
        let mut s_bufs = [d.arena; AR_MAX_SRCS];
        for i in 0..n {
            let (sb, so) = icb_resolve(d, d.inputs[3 + i].0);
            s_bufs[i] = sb;
            s_offs[i] = so as u64;
        }
        let norm_mask = if d.attrs.len() >= 32 { read_u32(d.attrs, 6) } else { 0 };
        let norm_eps = if d.attrs.len() >= 32 { read_f32(d.attrs, 7) } else { 1e-6 };
        let mut nw_offs = [0u64; 4];
        let mut nb_offs = [0u64; 4];
        let mut nw_bufs = [d.arena; 4];
        let mut nb_bufs = [d.arena; 4];
        let mut ni = 3 + n;
        for q in 0..4 {
            if (norm_mask & (1u32 << q)) != 0 {
                let (wb, wo) = icb_resolve(d, d.inputs[ni].0);
                let (bb, bo) = icb_resolve(d, d.inputs[ni + 1].0);
                nw_bufs[q] = wb;
                nw_offs[q] = wo as u64;
                nb_bufs[q] = bb;
                nb_offs[q] = bo as u64;
                ni += 2;
            }
        }
        let params = Self::pack(d.attrs, q_off, g_off, b_off, o_off, s_offs, nw_offs, nb_offs, norm_mask, norm_eps);
        let fast576 = params.h == 2304 && params.n <= 5;
        let p = if fast576 { &ps.ar_mix_2304_icb } else { &ps.ar_mix_icb };
        let tg_w = if fast576 { 576 } else { 256 };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        d.cmd.set_kernel_buffer(0, Some(q_buf), 0);
        d.cmd.set_kernel_buffer(1, Some(g_buf), 0);
        d.cmd.set_kernel_buffer(2, Some(b_buf), 0);
        d.cmd.set_kernel_buffer(3, Some(o_buf), 0);
        for (i, sb) in s_bufs.iter().enumerate() {
            d.cmd.set_kernel_buffer(4 + i as u64, Some(*sb), 0);
        }
        for q in 0..4 {
            d.cmd.set_kernel_buffer(12 + q as u64, Some(nw_bufs[q]), 0);
            d.cmd.set_kernel_buffer(16 + q as u64, Some(nb_bufs[q]), 0);
        }
        d.cmd.set_kernel_buffer(20, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize {
                width: (params.seq as u64) * (params.nq as u64),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        Ok(true)
    }
}

fn rewrite_ar_mix(g: &mut Graph) -> usize {
    let mut hits = Vec::new();
    for node in g.nodes() {
        if !matches!(node.op, Op::MatMul) || node.inputs.len() != 2 {
            continue;
        }
        let Some(out_dims) = static_dims(&node.shape) else {
            continue;
        };
        if out_dims.len() != 3 {
            continue;
        }
        let (t, nq, d) = (out_dims[0], out_dims[1], out_dims[2]);
        if t == 0 || nq == 0 || d == 0 || nq > 4 {
            continue;
        }
        let (probs_t_id, st_rms_id) = (node.inputs[0], node.inputs[1]);
        let Some(st_rms_dims) = static_dims(&g.node(st_rms_id).shape) else {
            continue;
        };
        if st_rms_dims.len() != 3 || st_rms_dims[0] != t || st_rms_dims[2] != d {
            continue;
        }
        let n = st_rms_dims[1];
        if n == 0 || n > AR_MAX_SRCS {
            continue;
        }
        let mut cur = probs_t_id;
        for _ in 0..3 {
            if matches!(g.node(cur).op, Op::Softmax { .. }) {
                break;
            }
            match &g.node(cur).op {
                Op::Transpose { perm } if perm.as_slice() == [0, 2, 1] && g.node(cur).inputs.len() == 1 => {
                    cur = g.node(cur).inputs[0];
                }
                Op::Reshape { .. } if g.node(cur).inputs.len() == 1 => {
                    cur = g.node(cur).inputs[0];
                }
                _ => break,
            }
        }
        let sm_n = g.node(cur);
        let Op::Softmax { axis } = sm_n.op else {
            continue;
        };
        if sm_n.inputs.len() != 1 {
            continue;
        }
        let mut mul_id = sm_n.inputs[0];
        let mut saw_reshape = false;
        let mut saw_pre_t = false;
        for _ in 0..4 {
            match &g.node(mul_id).op {
                Op::Reshape { .. } if g.node(mul_id).inputs.len() == 1 => {
                    saw_reshape = true;
                    mul_id = g.node(mul_id).inputs[0];
                }
                Op::Transpose { perm }
                    if !saw_pre_t
                        && matches!(axis, 2 | -1)
                        && perm.as_slice() == [0, 2, 1]
                        && g.node(mul_id).inputs.len() == 1 =>
                {
                    saw_pre_t = true;
                    mul_id = g.node(mul_id).inputs[0];
                }
                _ => break,
            }
        }
        if !saw_reshape || !matches!(axis, 1 | -2 | 2 | -1) {
            continue;
        }
        let Some((logits_id, inv_scale)) = bin_with_scalar(g, mul_id, BinaryOp::Mul, true)
        else {
            continue;
        };
        let l_n = g.node(logits_id);
        if !matches!(l_n.op, Op::MatMul) || l_n.inputs.len() != 2 {
            continue;
        }
        let (flat_n, qt_id) = (g.node(l_n.inputs[0]), l_n.inputs[1]);
        if !matches!(flat_n.op, Op::Reshape { .. }) || flat_n.inputs != [st_rms_id] {
            continue;
        }
        let mut q_id = qt_id;
        for _ in 0..3 {
            match &g.node(q_id).op {
                Op::Transpose { perm } if perm.as_slice() == [1, 0] && g.node(q_id).inputs.len() == 1 => {
                    q_id = g.node(q_id).inputs[0];
                }
                Op::Reshape { .. } if g.node(q_id).inputs.len() == 1 => {
                    q_id = g.node(q_id).inputs[0];
                }
                _ => break,
            }
        }
        if g.node(q_id).shape.num_elements() != Some(nq * d) {
            continue;
        }
        let rms_n = g.node(st_rms_id);
        let Op::RmsNorm { axis: raxis, eps } = rms_n.op else {
            continue;
        };
        if !(raxis == -1 || raxis == 2) || rms_n.inputs.len() != 3 {
            continue;
        }
        let (st_id, gamma_id, beta_id) = (rms_n.inputs[0], rms_n.inputs[1], rms_n.inputs[2]);
        let st_n = g.node(st_id);
        let Op::Concat { axis: 1 } = st_n.op else {
            continue;
        };
        if st_n.inputs.len() != n {
            continue;
        }
        let mut srcs = Vec::with_capacity(n);
        let mut ok_parts = true;
        for &pid in &st_n.inputs {
            let pn = g.node(pid);
            if !matches!(pn.op, Op::Reshape { .. }) || pn.inputs.len() != 1 {
                ok_parts = false;
                break;
            }
            let sid = pn.inputs[0];
            if static_dims(&g.node(sid).shape).as_deref() != Some(&[t, d]) {
                ok_parts = false;
                break;
            }
            srcs.push(sid);
        }
        if !ok_parts {
            continue;
        }
        let mut inputs = Vec::with_capacity(3 + n);
        inputs.push(q_id);
        inputs.push(gamma_id);
        inputs.push(beta_id);
        inputs.extend(srcs);
        let mut attrs = Vec::with_capacity(24);
        attrs.extend_from_slice(&(t as u32).to_le_bytes());
        attrs.extend_from_slice(&(d as u32).to_le_bytes());
        attrs.extend_from_slice(&(n as u32).to_le_bytes());
        attrs.extend_from_slice(&(nq as u32).to_le_bytes());
        attrs.extend_from_slice(&eps.to_bits().to_le_bytes());
        attrs.extend_from_slice(&inv_scale.to_bits().to_le_bytes());
        hits.push((node.id, inputs, attrs));
    }
    if hits.is_empty() {
        return 0;
    }
    ensure_registered();
    let count = hits.len();
    for (nid, inputs, attrs) in hits {
        let nd = &mut g.nodes_mut()[nid.0 as usize];
        nd.op = Op::Custom {
            name: NAME_AR_MIX.into(),
            num_inputs: inputs.len() as u32,
            attrs,
        };
        nd.inputs = inputs;
    }
    count
}

// ── 4. Relative-Bias GQA Attention matcher & kernels ────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct RelGqaParams {
    q_off: u64,
    kn_off: u64,
    vn_off: u64,
    r_off: u64,
    proj_off: u64,
    sink_off: u64,
    gate_off: u64,
    ck_off: u64,
    cv_off: u64,
    mask_off: u64,
    rel_off: u64,
    keep_off: u64,
    out_off: u64,
    seq: u32,
    heads: u32,
    kv: u32,
    hd: u32,
    dr: u32,
    ext: u32,
    cap: u32,
    kv_row: u32,
    slot_row: u32,
    inv: f32,
    has_tab: u32,
    proj_t: u32,
    split_k: u32,
    _pad2: u32,
}

#[derive(Debug)]
struct RelBiasGqaKernel;

impl RelBiasGqaKernel {
    fn use_steel(attrs: &[u8]) -> bool {
        let seq = read_u32(attrs, 0);
        let hd = read_u32(attrs, 3);
        let dr = read_u32(attrs, 4);
        seq >= 16 && seq <= 4096 && hd <= 128 && hd.is_multiple_of(8) && dr <= 32
    }

    fn pack(attrs: &[u8], offs: &[usize; 13]) -> RelGqaParams {
        RelGqaParams {
            q_off: offs[0] as u64,
            kn_off: offs[1] as u64,
            vn_off: offs[2] as u64,
            r_off: offs[3] as u64,
            proj_off: offs[4] as u64,
            sink_off: offs[5] as u64,
            gate_off: offs[6] as u64,
            ck_off: offs[7] as u64,
            cv_off: offs[8] as u64,
            mask_off: offs[9] as u64,
            rel_off: offs[10] as u64,
            keep_off: offs[11] as u64,
            out_off: offs[12] as u64,
            seq: read_u32(attrs, 0),
            heads: read_u32(attrs, 1),
            kv: read_u32(attrs, 2),
            hd: read_u32(attrs, 3),
            dr: read_u32(attrs, 4),
            ext: read_u32(attrs, 5),
            cap: read_u32(attrs, 6),
            kv_row: read_u32(attrs, 7),
            slot_row: read_u32(attrs, 8),
            inv: read_f32(attrs, 9),
            has_tab: if attrs.len() >= 44 { read_u32(attrs, 10) } else { 0 },
            proj_t: 0,
            split_k: 1,
            _pad2: 0,
        }
    }
}

std::thread_local! {
    static FORCE_NO_GQA_SPLITK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn with_no_gqa_splitk<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE_NO_GQA_SPLITK.with(|c| c.set(self.0));
        }
    }
    let prev = FORCE_NO_GQA_SPLITK.with(|c| c.replace(true));
    let _reset = Reset(prev);
    f()
}

pub(crate) fn rel_bias_gqa_splitk_auto(kernel_name: &str, attrs: &[u8]) -> bool {
    kernel_name == NAME_REL_GQA
        && RelBiasGqaKernel::use_splitk(attrs)
        && std::env::var("RLX_GQA_SPLITK").is_err()
}

pub(crate) fn mask_within_256(mask_buf: &crate::mtl::BufferRef, mask_off: usize, seq: u32, cap: u32) -> bool {
    if cap <= 256 {
        return true;
    }
    if !mask_off.is_multiple_of(4) {
        return false;
    }
    let ptr = mask_buf.contents() as *const u8;
    if ptr.is_null() {
        return false;
    }
    let n = cap as usize + seq as usize;
    let Some(need_bytes) = mask_off.checked_add(seq as usize * n * 4) else {
        return false;
    };
    if need_bytes > mask_buf.length() as usize {
        return false;
    }
    let fptr = unsafe { ptr.add(mask_off) as *const f32 };
    for rq in 0..seq as usize {
        let row_start = rq * n;
        let tail = unsafe { std::slice::from_raw_parts(fptr.add(row_start + 256), cap as usize - 256) };
        if tail.iter().any(|&v| v > -1.0e29f32) {
            return false;
        }
    }
    true
}

impl RelBiasGqaKernel {
    fn use_splitk(attrs: &[u8]) -> bool {
        if FORCE_NO_GQA_SPLITK.with(|c| c.get()) {
            return false;
        }
        if attrs.len() < 28 || Self::use_steel(attrs) {
            return false;
        }
        if std::env::var("RLX_GQA_SPLITK").as_deref() == Ok("0") {
            return false;
        }
        let seq = read_u32(attrs, 0);
        let heads = read_u32(attrs, 1);
        let hd = read_u32(attrs, 3);
        let cap = read_u32(attrs, 6);
        (1..=4).contains(&seq) && heads > 0 && heads <= 32 && hd == 128 && cap > 256
    }

    fn split_count(seq: u32) -> u32 {
        if let Ok(v) = std::env::var("RLX_GQA_SPLITK")
            && let Ok(n) = v.parse::<u32>()
            && (2..=8).contains(&n)
        {
            return n;
        }
        if seq <= 1 { 8 } else { 4 }
    }
}

impl MetalGpuKernel for RelBiasGqaKernel {
    fn name(&self) -> &str {
        NAME_REL_GQA
    }
    fn supports_icb(&self) -> bool {
        true
    }
    fn supports_64bit_offsets(&self) -> bool {
        true
    }
    fn io_pure_output(&self) -> bool {
        false
    }
    fn io_pure_output_with_attrs(&self, attrs: &[u8]) -> bool {
        !Self::use_steel(attrs) && !Self::use_splitk(attrs)
    }
    fn icb_cmd_count(&self, attrs: &[u8]) -> u64 {
        if Self::use_steel(attrs) || Self::use_splitk(attrs) { 2 } else { 1 }
    }
    fn icb_internal_barriers(&self, attrs: &[u8]) -> u64 {
        if Self::use_steel(attrs) || Self::use_splitk(attrs) { 1 } else { 0 }
    }
    fn io_scratch_tag(&self, attrs: &[u8]) -> Option<u64> {
        if Self::use_steel(attrs) {
            Some(10)
        } else if Self::use_splitk(attrs) {
            Some(15)
        } else {
            None
        }
    }
    fn icb_resources(&self) -> Vec<&'static crate::mtl::Buffer> {
        let mut out = Vec::new();
        if let Ok(b) = gqa_bounds_scratch() { out.push(b); }
        if let Ok(b) = gqa_splitk_scratch() { out.push(b); }
        out
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let steel = Self::use_steel(d.attrs);
        let mut bufs = [d.arena; 13];
        let mut offs = [0usize; 13];
        for i in 0..12 {
            let (b, o) = d.resolve_off(d.inputs[i].0);
            bufs[i] = b;
            offs[i] = o;
        }
        let (ob, oo) = d.resolve_off(d.output.0);
        bufs[12] = ob;
        offs[12] = oo;
        let params = Self::pack(d.attrs, &offs);
        if steel {
            let bnd = gqa_bounds_scratch()?;
            let nqt = (params.seq as u64).div_ceil(32);
            d.encoder.set_compute_pipeline_state(&ps.gqa_mask_bounds);
            d.encoder.set_buffer(0, Some(bufs[9]), 0);
            d.encoder.set_buffer(1, Some(bnd), 0);
            d.encoder.set_bytes(
                2,
                std::mem::size_of::<RelGqaParams>() as u64,
                &params as *const RelGqaParams as *const _,
            );
            d.encoder.dispatch_thread_groups(
                MTLSize { width: nqt, height: 1, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            d.encoder.memory_barrier_buffers();
            d.encoder.set_compute_pipeline_state(if params.has_tab != 0 { &ps.gqa_steel_tab } else { &ps.gqa_steel });
            for (i, b) in bufs.iter().enumerate() {
                d.encoder.set_buffer(i as u64, Some(*b), 0);
            }
            d.encoder.set_buffer(13, Some(bnd), 0);
            d.encoder.set_bytes(
                14,
                std::mem::size_of::<RelGqaParams>() as u64,
                &params as *const RelGqaParams as *const _,
            );
            d.encoder.dispatch_thread_groups(
                MTLSize {
                    width: nqt * (params.heads as u64),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        } else if Self::use_splitk(d.attrs)
            && !(std::env::var("RLX_GQA_SPLITK").is_err()
                && mask_within_256(bufs[9], offs[9], params.seq, params.cap))
        {
            let mut params = params;
            let sk = Self::split_count(params.seq);
            params.split_k = sk;
            let scr = gqa_splitk_scratch()?;
            d.encoder.set_compute_pipeline_state(&ps.gqa_splitk);
            for (i, b) in bufs.iter().enumerate() {
                d.encoder.set_buffer(i as u64, Some(*b), 0);
            }
            d.encoder.set_buffer(13, Some(scr), 0);
            d.encoder.set_bytes(
                14,
                std::mem::size_of::<RelGqaParams>() as u64,
                &params as *const RelGqaParams as *const _,
            );
            d.encoder.dispatch_thread_groups(
                MTLSize {
                    width: (params.heads as u64) * (params.seq as u64) * (sk as u64),
                    height: 1,
                    depth: 1,
                },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            d.encoder.memory_barrier_buffers();
            d.encoder.set_compute_pipeline_state(&ps.gqa_reduce);
            d.encoder.set_buffer(0, Some(scr), 0);
            d.encoder.set_buffer(1, Some(bufs[5]), 0);
            d.encoder.set_buffer(2, Some(bufs[6]), 0);
            d.encoder.set_buffer(3, Some(bufs[12]), 0);
            d.encoder.set_bytes(
                4,
                std::mem::size_of::<RelGqaParams>() as u64,
                &params as *const RelGqaParams as *const _,
            );
            d.encoder.dispatch_thread_groups(
                MTLSize {
                    width: (params.heads as u64) * (params.seq as u64),
                    height: 1,
                    depth: 1,
                },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
        } else {
            d.encoder.set_compute_pipeline_state(&ps.gqa_decode);
            for (i, b) in bufs.iter().enumerate() {
                d.encoder.set_buffer(i as u64, Some(*b), 0);
            }
            d.encoder.set_bytes(
                13,
                std::mem::size_of::<RelGqaParams>() as u64,
                &params as *const RelGqaParams as *const _,
            );
            d.encoder.dispatch_thread_groups(
                MTLSize {
                    width: (params.heads as u64) * (params.seq as u64),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let steel = Self::use_steel(d.attrs);
        let mut bufs = [d.arena; 13];
        let mut offs = [0usize; 13];
        for i in 0..12 {
            let (b, o) = icb_resolve(d, d.inputs[i].0);
            bufs[i] = b;
            offs[i] = o;
        }
        let (ob, oo) = icb_resolve(d, d.output.0);
        bufs[12] = ob;
        offs[12] = oo;
        let params = Self::pack(d.attrs, &offs);
        if steel {
            let bnd = gqa_bounds_scratch()?;
            let nqt = (params.seq as u64).div_ceil(32);
            write_constants(d, &params);
            d.cmd.set_compute_pipeline_state(&ps.gqa_mask_bounds_icb);
            d.cmd.set_kernel_buffer(0, Some(bufs[9]), 0);
            d.cmd.set_kernel_buffer(1, Some(bnd), 0);
            d.cmd.set_kernel_buffer(2, Some(d.constants), d.cb_off as u64);
            d.cmd.concurrent_dispatch_threadgroups(
                MTLSize { width: nqt, height: 1, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            let (c1, cb1) = d.cmd_at(1);
            c1.set_barrier();
            write_constants_at(d, cb1, &params);
            c1.set_compute_pipeline_state(if params.has_tab != 0 { &ps.gqa_steel_tab_icb } else { &ps.gqa_steel_icb });
            for (i, b) in bufs.iter().enumerate() {
                c1.set_kernel_buffer(i as u64, Some(*b), 0);
            }
            c1.set_kernel_buffer(13, Some(bnd), 0);
            c1.set_kernel_buffer(14, Some(d.constants), cb1 as u64);
            c1.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: nqt * (params.heads as u64),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            d.resources.borrow_mut().push(bnd);
        } else {
            let mut params = params;
            if params.dr > 0 && params.dr.is_multiple_of(2) && params.dr <= 64 && params.ext > 0 && params.ext <= 2048
                && let Some((slab, slots)) = d.down_t_slab
                && let Some(&dst_off) = slots.get(&(d.inputs[4].0, params.dr / 2, params.ext))
            {
                let tagged_w = d.inputs[4].0;
                let src_is_weight = crate::thunk::is_weight_off(tagged_w);
                let wo = offs[4];
                let mut tr = d.transposes.borrow_mut();
                if !tr.iter().any(|t| t.src_off == wo && t.src_is_weight == src_is_weight && t.h == params.dr / 2 && t.rank == params.ext) {
                    tr.push(crate::icb::DownTranspose {
                        src_off: wo,
                        src_is_weight,
                        dst: Arc::clone(slab),
                        dst_off,
                        h: params.dr / 2,
                        rank: params.ext,
                    });
                }
                bufs[4] = &**slab;
                params.proj_off = dst_off;
                params.proj_t = 1;
            }
            if Self::use_splitk(d.attrs) {
                let sk = Self::split_count(params.seq);
                params.split_k = sk;
                let scr = gqa_splitk_scratch()?;
                write_constants(d, &params);
                d.cmd.set_compute_pipeline_state(&ps.gqa_splitk_icb);
                for (i, b) in bufs.iter().enumerate() {
                    d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
                }
                d.cmd.set_kernel_buffer(13, Some(scr), 0);
                d.cmd.set_kernel_buffer(14, Some(d.constants), d.cb_off as u64);
                d.cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (params.heads as u64) * (params.seq as u64) * (sk as u64),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
                let (c1, cb1) = d.cmd_at(1);
                c1.set_barrier();
                write_constants_at(d, cb1, &params);
                c1.set_compute_pipeline_state(&ps.gqa_reduce_icb);
                c1.set_kernel_buffer(0, Some(scr), 0);
                c1.set_kernel_buffer(1, Some(bufs[5]), 0);
                c1.set_kernel_buffer(2, Some(bufs[6]), 0);
                c1.set_kernel_buffer(3, Some(bufs[12]), 0);
                c1.set_kernel_buffer(4, Some(d.constants), cb1 as u64);
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (params.heads as u64) * (params.seq as u64),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize { width: 32, height: 1, depth: 1 },
                );
                d.resources.borrow_mut().push(scr);
            } else {
                write_constants(d, &params);
                d.cmd.set_compute_pipeline_state(&ps.gqa_decode_icb);
                for (i, b) in bufs.iter().enumerate() {
                    d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
                }
                d.cmd.set_kernel_buffer(13, Some(d.constants), d.cb_off as u64);
                d.cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (params.heads as u64) * (params.seq as u64),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
            }
        }
        Ok(true)
    }
}

fn unwrap_cache(g: &Graph, id: NodeId, kv: usize, cap: usize, hd: usize) -> Option<(NodeId, usize, usize)> {
    let mut cur = id;
    if let Op::Reshape { .. } = g.node(cur).op
        && g.node(cur).inputs.len() == 1
    {
        cur = g.node(cur).inputs[0];
    }
    if let Op::Narrow {
        axis: 1,
        start: 0,
        len,
    } = g.node(cur).op
        && len == hd
        && g.node(cur).inputs.len() == 1
    {
        cur = g.node(cur).inputs[0];
    }
    let Op::Narrow {
        axis: 0,
        start: slot_row,
        len,
    } = g.node(cur).op
    else {
        return None;
    };
    if len != kv * cap || g.node(cur).inputs.len() != 1 {
        return None;
    }
    let root = g.node(cur).inputs[0];
    let rdims = static_dims(&g.node(root).shape)?;
    if rdims.len() != 2 || rdims[1] < hd {
        return None;
    }
    Some((root, slot_row, rdims[1]))
}

fn rewrite_rel_bias_gqa(g: &mut Graph) -> usize {
    let mut hits = Vec::new();
    for node in g.nodes() {
        let Some(out_dims) = static_dims(&node.shape) else {
            continue;
        };
        if out_dims.len() != 2 {
            continue;
        }
        let (t, h_hd) = (out_dims[0], out_dims[1]);
        if t == 0 || h_hd == 0 {
            continue;
        }
        let Some((ma, mb)) = bin_pair(g, node.id, BinaryOp::Mul) else {
            continue;
        };
        let try_gate = |(o_flat, sig): (NodeId, NodeId)| -> Option<(NodeId, NodeId)> {
            let sn = g.node(sig);
            if matches!(sn.op, Op::Activation(Activation::Sigmoid)) && sn.inputs.len() == 1 {
                Some((o_flat, sn.inputs[0]))
            } else {
                None
            }
        };
        let Some((o_flat_id, gate_id)) = try_gate((ma, mb)).or_else(|| try_gate((mb, ma))) else {
            continue;
        };
        let mut og_id = o_flat_id;
        let mut used_ot = false;
        for _ in 0..4 {
            if matches!(g.node(og_id).op, Op::Binary(BinaryOp::Add)) {
                break;
            }
            match &g.node(og_id).op {
                Op::Reshape { .. } if g.node(og_id).inputs.len() == 1 => {
                    og_id = g.node(og_id).inputs[0];
                }
                Op::Transpose { perm: operm }
                    if !used_ot && operm.as_slice() == [2, 0, 1, 3] && g.node(og_id).inputs.len() == 1 =>
                {
                    used_ot = true;
                    og_id = g.node(og_id).inputs[0];
                }
                _ => break,
            }
        }
        let Some(og_dims) = static_dims(&g.node(og_id).shape) else {
            continue;
        };
        if og_dims.len() != 3 || og_dims[0] == 0 || og_dims[2] == 0 || !og_dims[1].is_multiple_of(t) {
            continue;
        }
        let (kv, gi, hd) = (og_dims[0], og_dims[1] / t, og_dims[2]);
        let h = kv * gi;
        if gi == 0 || h * hd != h_hd {
            continue;
        }
        let Some((og_a, og_b)) = bin_pair(g, og_id, BinaryOp::Add) else {
            continue;
        };
        let match_og = |(c_side, n_side): (NodeId, NodeId)| -> Option<(NodeId, NodeId, NodeId, NodeId)> {
            let ca = g.node(c_side);
            let nb = g.node(n_side);
            if !matches!(ca.op, Op::MatMul) || !matches!(nb.op, Op::MatMul) {
                return None;
            }
            if ca.inputs.len() != 2 || nb.inputs.len() != 2 {
                return None;
            }
            let (p_c_id, cache_v_id) = (ca.inputs[0], ca.inputs[1]);
            let (p_n_id, v_new_t_id) = (nb.inputs[0], nb.inputs[1]);
            let Op::Narrow {
                axis: 2,
                start: 0,
                len: cap,
            } = g.node(p_c_id).op
            else {
                return None;
            };
            let Op::Narrow {
                axis: 2,
                start: cap2,
                len: t2,
            } = g.node(p_n_id).op
            else {
                return None;
            };
            if cap != cap2 || t2 != t || g.node(p_c_id).inputs != g.node(p_n_id).inputs {
                return None;
            }
            let mut v_cur = v_new_t_id;
            let mut used_vt = false;
            for _ in 0..3 {
                if static_dims(&g.node(v_cur).shape).as_deref() == Some(&[t, kv * hd]) {
                    break;
                }
                match &g.node(v_cur).op {
                    Op::Transpose { perm: vp }
                        if !used_vt && vp.as_slice() == [1, 0, 2] && g.node(v_cur).inputs.len() == 1 =>
                    {
                        used_vt = true;
                        v_cur = g.node(v_cur).inputs[0];
                    }
                    Op::Reshape { .. } if g.node(v_cur).inputs.len() == 1 => {
                        v_cur = g.node(v_cur).inputs[0];
                    }
                    _ => return None,
                }
            }
            if static_dims(&g.node(v_cur).shape).as_deref() != Some(&[t, kv * hd]) {
                return None;
            }
            Some((p_c_id, cache_v_id, v_cur, g.node(p_c_id).inputs[0]))
        };
        let Some((p_c_id, cache_v_id, v_new_id, pg_id)) =
            match_og((og_a, og_b)).or_else(|| match_og((og_b, og_a)))
        else {
            continue;
        };
        let cap = match g.node(p_c_id).op {
            Op::Narrow { len, .. } => len,
            _ => unreachable!(),
        };
        let n_tot = cap + t;
        let pg_n = g.node(pg_id);
        if !matches!(pg_n.op, Op::Reshape { .. }) || pg_n.inputs.len() != 1 {
            continue;
        }
        let probs_n = g.node(pg_n.inputs[0]);
        let Op::Narrow {
            axis: 2,
            start: 0,
            len: pn_len,
        } = probs_n.op
        else {
            continue;
        };
        if pn_len != n_tot || probs_n.inputs.len() != 1 {
            continue;
        }
        let sm_n = g.node(probs_n.inputs[0]);
        let Op::Softmax { axis } = sm_n.op else {
            continue;
        };
        if !(axis == -1 || axis == 2) || sm_n.inputs.len() != 1 {
            continue;
        }
        let cat_ss_n = g.node(sm_n.inputs[0]);
        let Op::Concat { axis: 2 } = cat_ss_n.op else {
            continue;
        };
        if cat_ss_n.inputs.len() != 2 {
            continue;
        }
        let (scores_id, sinks_col_id) = (cat_ss_n.inputs[0], cat_ss_n.inputs[1]);
        let mut sinks_id = sinks_col_id;
        let mut used_st = false;
        for _ in 0..3 {
            if static_dims(&g.node(sinks_id).shape).as_deref() == Some(&[t, h])
                && !matches!(g.node(sinks_id).op, Op::Reshape { .. } | Op::Transpose { .. })
            {
                break;
            }
            match &g.node(sinks_id).op {
                Op::Reshape { .. } if g.node(sinks_id).inputs.len() == 1 => {
                    sinks_id = g.node(sinks_id).inputs[0];
                }
                Op::Transpose { perm: sp }
                    if !used_st && sp.as_slice() == [1, 0] && g.node(sinks_id).inputs.len() == 1 =>
                {
                    used_st = true;
                    sinks_id = g.node(sinks_id).inputs[0];
                }
                _ => break,
            }
        }
        if static_dims(&g.node(sinks_id).shape).as_deref() != Some(&[t, h]) {
            continue;
        }
        let Some((s_a, s_b)) = bin_pair(g, scores_id, BinaryOp::Add) else {
            continue;
        };
        enum BiasExpr {
            Binary(NodeId),
            Split(NodeId, NodeId),
        }
        // Find which side is `raw * inv + bias` (possibly fused into GatedResidual) and which is `mask`.
        let try_scores = |(ab_id, mask_raw): (NodeId, NodeId)| -> Option<(NodeId, BiasExpr, NodeId)> {
            let mask_id = unwrap_expand(g, mask_raw);
            if static_dims(&g.node(mask_id).shape).as_deref() != Some(&[t, n_tot]) {
                return None;
            }
            let check_raw = |cid: NodeId| -> Option<NodeId> {
                let (r_id, _) = bin_with_scalar(g, cid, BinaryOp::Mul, true)?;
                if matches!(g.node(r_id).op, Op::Concat { axis: 2 }) {
                    Some(cid)
                } else {
                    None
                }
            };
            let ab_n = g.node(ab_id);
            if matches!(ab_n.op, Op::GatedResidual) && ab_n.inputs.len() == 3 {
                if check_raw(ab_n.inputs[0]).is_some() {
                    return Some((ab_n.inputs[0], BiasExpr::Split(ab_n.inputs[1], ab_n.inputs[2]), mask_id));
                }
            }
            let (ba, bb) = bin_pair(g, ab_id, BinaryOp::Add)?;
            if check_raw(ba).is_some() {
                Some((ba, BiasExpr::Binary(bb), mask_id))
            } else if check_raw(bb).is_some() {
                Some((bb, BiasExpr::Binary(ba), mask_id))
            } else {
                None
            }
        };
        let Some((raw_scaled_id, bias_expr, mask_id)) =
            try_scores((s_a, s_b)).or_else(|| try_scores((s_b, s_a)))
        else {
            continue;
        };
        let Some((raw_id, inv_scale)) = bin_with_scalar(g, raw_scaled_id, BinaryOp::Mul, true) else {
            continue;
        };
        let raw_n = g.node(raw_id);
        let Op::Concat { axis: 2 } = raw_n.op else {
            continue;
        };
        if raw_n.inputs.len() != 2 {
            continue;
        }
        let (s_cache_id, s_new_id) = (raw_n.inputs[0], raw_n.inputs[1]);
        // s_cache = Reshape(Transpose([0,2,1])(MatMul(cache_k, Transpose([0,2,1])(qg))))
        let sc_r = g.node(s_cache_id);
        if !matches!(sc_r.op, Op::Reshape { .. }) || sc_r.inputs.len() != 1 {
            continue;
        }
        let sc_t = g.node(sc_r.inputs[0]);
        let Op::Transpose { perm: scp } = &sc_t.op else {
            continue;
        };
        if scp.as_slice() != [0, 2, 1] || sc_t.inputs.len() != 1 {
            continue;
        }
        let sc_mm = g.node(sc_t.inputs[0]);
        if !matches!(sc_mm.op, Op::MatMul) || sc_mm.inputs.len() != 2 {
            continue;
        }
        let cache_k_id = sc_mm.inputs[0];
        let qgt = g.node(sc_mm.inputs[1]);
        if !matches!(qgt.op, Op::Transpose { .. }) || qgt.inputs.len() != 1 {
            continue;
        }
        let qg_id = qgt.inputs[0];
        let sn_r = g.node(s_new_id);
        if !matches!(sn_r.op, Op::Reshape { .. }) || sn_r.inputs.len() != 1 {
            continue;
        }
        let sn_mm = g.node(sn_r.inputs[0]);
        if !matches!(sn_mm.op, Op::MatMul) || sn_mm.inputs.len() != 2 || sn_mm.inputs[0] != qg_id {
            continue;
        }
        let mut k_new_id = sn_mm.inputs[1];
        let mut used_kt = false;
        for _ in 0..3 {
            if static_dims(&g.node(k_new_id).shape).as_deref() == Some(&[t, kv * hd]) {
                break;
            }
            match &g.node(k_new_id).op {
                Op::Transpose { perm: kp }
                    if !used_kt && kp.as_slice() == [1, 2, 0] && g.node(k_new_id).inputs.len() == 1 =>
                {
                    used_kt = true;
                    k_new_id = g.node(k_new_id).inputs[0];
                }
                Op::Reshape { .. } if g.node(k_new_id).inputs.len() == 1 => {
                    k_new_id = g.node(k_new_id).inputs[0];
                }
                _ => break,
            }
        }
        if static_dims(&g.node(k_new_id).shape).as_deref() != Some(&[t, kv * hd]) {
            continue;
        }
        // Unwrap qg -> q3
        let mut q3_id = qg_id;
        let mut used_qt = false;
        for _ in 0..4 {
            if static_dims(&g.node(q3_id).shape).as_deref() == Some(&[t, h, hd])
                && !matches!(g.node(q3_id).op, Op::Reshape { .. } | Op::Transpose { .. })
            {
                break;
            }
            match &g.node(q3_id).op {
                Op::Reshape { .. } if g.node(q3_id).inputs.len() == 1 => {
                    q3_id = g.node(q3_id).inputs[0];
                }
                Op::Transpose { perm: qp }
                    if !used_qt && qp.as_slice() == [1, 2, 0, 3] && g.node(q3_id).inputs.len() == 1 =>
                {
                    used_qt = true;
                    q3_id = g.node(q3_id).inputs[0];
                }
                _ => break,
            }
        }
        if static_dims(&g.node(q3_id).shape).as_deref() != Some(&[t, h, hd]) {
            continue;
        }
        // bias = gather_elements(table, idx) * keep (or pre-fused via GatedResidual)
        let (ba, bb) = match bias_expr {
            BiasExpr::Binary(bias_id) => {
                let Some(pair) = bin_pair(g, bias_id, BinaryOp::Mul) else {
                    continue;
                };
                pair
            }
            BiasExpr::Split(a, b) => (a, b),
        };
        let try_bias = |(ge_id, keep_raw): (NodeId, NodeId)| -> Option<(NodeId, NodeId, NodeId, NodeId, NodeId, u32)> {
            let keep_id = unwrap_expand(g, keep_raw);
            if static_dims(&g.node(keep_id).shape).as_deref() != Some(&[t, n_tot]) {
                return None;
            }
            let ge = g.node(ge_id);
            let Op::GatherElements { axis: 2 } = ge.op else {
                return None;
            };
            if ge.inputs.len() != 2 {
                return None;
            }
            let (tab_id, table_n, idx_exp_n) = (ge.inputs[0], g.node(ge.inputs[0]), g.node(ge.inputs[1]));
            let Op::Expand { .. } = idx_exp_n.op else {
                return None;
            };
            let idx_r_n = g.node(*idx_exp_n.inputs.first()?);
            if !matches!(idx_r_n.op, Op::Reshape { .. }) || idx_r_n.inputs.len() != 1 {
                return None;
            }
            let rel_idx_id = idx_r_n.inputs[0];
            if !matches!(table_n.op, Op::MatMul) || table_n.inputs.len() != 2 {
                return None;
            }
            let mut r3_id = table_n.inputs[0];
            let mut used_rt = false;
            for _ in 0..3 {
                if let Some(d) = static_dims(&g.node(r3_id).shape)
                    && d.len() == 3 && d[0] == t && d[1] == h
                    && !matches!(g.node(r3_id).op, Op::Reshape { .. } | Op::Transpose { .. })
                {
                    break;
                }
                match &g.node(r3_id).op {
                    Op::Transpose { perm: rp }
                        if !used_rt && rp.as_slice() == [1, 0, 2] && g.node(r3_id).inputs.len() == 1 =>
                    {
                        used_rt = true;
                        r3_id = g.node(r3_id).inputs[0];
                    }
                    Op::Reshape { .. } if g.node(r3_id).inputs.len() == 1 => {
                        r3_id = g.node(r3_id).inputs[0];
                    }
                    _ => break,
                }
            }
            let pb = g.node(table_n.inputs[1]);
            let Op::Expand { .. } = pb.op else {
                return None;
            };
            let pr = g.node(*pb.inputs.first()?);
            if !matches!(pr.op, Op::Reshape { .. }) || pr.inputs.len() != 1 {
                return None;
            }
            let proj_id = pr.inputs[0];
            let tab_mode = if t >= 16 && hd <= 128 && hd.is_multiple_of(8) {
                let td = static_dims(&table_n.shape)?;
                if td.len() == 3 && td[0] == t && td[1] == h {
                    1u32
                } else if td.len() == 3 && td[0] == h && td[1] == t {
                    2u32
                } else {
                    0u32
                }
            } else {
                0u32
            };
            Some((r3_id, proj_id, rel_idx_id, keep_id, tab_id, tab_mode))
        };
        let Some((r3_id, proj_id, rel_idx_id, keep_id, tab_id, tab_mode)) =
            try_bias((ba, bb)).or_else(|| try_bias((bb, ba)))
        else {
            continue;
        };
        let Some(r3_dims) = static_dims(&g.node(r3_id).shape) else {
            continue;
        };
        let Some(proj_dims) = static_dims(&g.node(proj_id).shape) else {
            continue;
        };
        if r3_dims.len() != 3 || r3_dims[0] != t || r3_dims[1] != h || proj_dims.len() != 2 {
            continue;
        }
        let (dr, ext) = (proj_dims[0], proj_dims[1]);
        if r3_dims[2] != dr || ext == 0 || dr == 0 {
            continue;
        }
        let Some((ck_root, ck_slot, ck_kv_row)) = unwrap_cache(g, cache_k_id, kv, cap, hd) else {
            continue;
        };
        let Some((cv_root, cv_slot, cv_kv_row)) = unwrap_cache(g, cache_v_id, kv, cap, hd) else {
            continue;
        };
        if ck_slot != cv_slot || ck_kv_row != cv_kv_row {
            continue;
        }
        let (r_in, has_tab) = if tab_mode != 0 && tab_id.0 < node.id.0 && dr <= 32 {
            (tab_id, tab_mode)
        } else {
            (r3_id, 0u32)
        };
        let inputs = vec![
            q3_id,
            k_new_id,
            v_new_id,
            r_in,
            proj_id,
            sinks_id,
            gate_id,
            ck_root,
            cv_root,
            mask_id,
            rel_idx_id,
            keep_id,
        ];
        if inputs.iter().any(|x| x.0 >= node.id.0) {
            continue;
        }
        let mut attrs = Vec::with_capacity(44);
        for v in [
            t as u32,
            h as u32,
            kv as u32,
            hd as u32,
            dr as u32,
            ext as u32,
            cap as u32,
            ck_kv_row as u32,
            ck_slot as u32,
        ] {
            attrs.extend_from_slice(&v.to_le_bytes());
        }
        attrs.extend_from_slice(&inv_scale.to_bits().to_le_bytes());
        attrs.extend_from_slice(&has_tab.to_le_bytes());
        hits.push((node.id, inputs, attrs));
    }
    if hits.is_empty() {
        return 0;
    }
    ensure_registered();
    let count = hits.len();
    for (nid, inputs, attrs) in hits {
        let nd = &mut g.nodes_mut()[nid.0 as usize];
        nd.op = Op::Custom {
            name: NAME_REL_GQA.into(),
            num_inputs: inputs.len() as u32,
            attrs,
        };
        nd.inputs = inputs;
    }
    count
}

fn trace_chain(g: &Graph, tag: &str, seed: NodeId, cons: &[Vec<NodeId>]) {
    let mut seen = Vec::new();
    let mut cur = seed;
    for step in 0..8 {
        let n = g.node(cur);
        seen.push(format!("{}:{:?}({:?})", cur.0, n.op, n.shape.dims()));
        let next = cons[cur.0 as usize].first().copied();
        if let Some(nx) = next && step < 7 {
            cur = nx;
        } else {
            break;
        }
    }
    eprintln!("[pure_ir_match miss:{tag}] fwd={}", seen.join(" -> "));
}

fn trace_misses(
    g: &Graph,
    n_gqa: usize,
    n_ar: usize,
    n_conv: usize,
    n_sram: usize,
    n_kvn: usize,
    n_clip2: usize,
    n_ga: usize,
    n_wn3: usize,
) {
    let cons = build_consumers(g);
    if n_gqa == 0 {
        if let Some(n) = g.nodes().iter().find(|n| matches!(n.op, Op::GatherElements { axis: 2 })) {
            trace_chain(g, "gqa", n.id, &cons);
            for (i, &inp) in n.inputs.iter().enumerate() {
                let ni = g.node(inp);
                eprintln!("[pure_ir_match miss:gqa inp{i}] {}:{:?} inputs={:?}", inp.0, ni.op, ni.inputs);
            }
        }
    }
    if n_ar == 0 {
        if let Some(cat) = g.nodes().iter().find(|n| matches!(n.op, Op::Concat { axis: 1 })) {
            trace_chain(g, "ar_mix_cat", cat.id, &cons);
            if let Some(&rms_id) = cons[cat.id.0 as usize].first() {
                for &cid in &cons[rms_id.0 as usize] {
                    trace_chain(g, "ar_mix_rms_use", cid, &cons);
                }
            }
        } else {
            eprintln!("[pure_ir_match miss:ar_mix] no Concat(axis=1) found");
        }
    }
    if n_conv == 0 {
        if let Some(n) = g.nodes().iter().find(|n| {
            matches!(n.op, Op::Concat { axis: 0 })
                && !n.inputs.is_empty()
                && static_dims(&g.node(n.inputs[0]).shape).as_ref().is_some_and(|d| d.len() == 2 && d[0] == 3)
        }) {
            trace_chain(g, "sconv", n.id, &cons);
        }
    }
    if n_sram == 0 {
        for n in g.nodes().iter().filter(|n| matches!(&n.op, Op::Custom { name, .. } if name == NAME_AR_MIX)).take(3) {
            let last = *n.inputs.last().unwrap();
            let ln = g.node(last);
            eprintln!("[miss:sram] am={} last={}({:?} {:?}) inps={:?} last_cons={:?}",
                n.id.0, last.0, ln.op, ln.shape.dims(), ln.inputs, cons[last.0 as usize]);
            for &li in &ln.inputs {
                let lni = g.node(li);
                eprintln!("  [miss:sram sub] {}:{:?}({:?}) inps={:?} cons={:?}",
                    li.0, lni.op, lni.shape.dims(), lni.inputs, cons[li.0 as usize]);
                for &si in &lni.inputs {
                    let sni = g.node(si);
                    eprintln!("    [miss:sram sub2] {}:{:?}({:?}) cons={:?}",
                        si.0, sni.op, sni.shape.dims(), cons[si.0 as usize]);
                }
            }
        }
    }
    if n_kvn == 0 {
        for n in g.nodes().iter().filter(|n| matches!(&n.op, Op::Custom { name, attrs, .. } if name == NAME_L2_CLIP && read_u32(attrs, 5) == 0)).take(2) {
            let i0 = n.inputs[0];
            let n0 = g.node(i0);
            let i1 = *n0.inputs.first().unwrap_or(&i0);
            let n1 = g.node(i1);
            let i2 = *n1.inputs.first().unwrap_or(&i1);
            let n2 = g.node(i2);
            eprintln!("[miss:kvn clip0] {}({:?}) <- {}:{:?} <- {}:{:?}(cons={:?}) <- {}:{:?}(cons={:?})",
                n.id.0, n.shape.dims(), i0.0, n0.op, i1.0, n1.op, cons[i1.0 as usize], i2.0, n2.op, cons[i2.0 as usize]);
        }
        for n in g.nodes().iter().filter(|n| matches!(n.op, Op::RmsNorm { .. }) && n.shape.dims().len() == 3).take(2) {
            let i0 = n.inputs[0];
            let n0 = g.node(i0);
            let i1 = *n0.inputs.first().unwrap_or(&i0);
            let n1 = g.node(i1);
            let i2 = *n1.inputs.first().unwrap_or(&i1);
            let n2 = g.node(i2);
            eprintln!("[miss:kvn rms3] {}({:?}) <- {}:{:?} <- {}:{:?}(cons={:?}) <- {}:{:?}(cons={:?})",
                n.id.0, n.shape.dims(), i0.0, n0.op, i1.0, n1.op, cons[i1.0 as usize], i2.0, n2.op, cons[i2.0 as usize]);
        }
    }
    if n_clip2 == 0 {
        for n in g.nodes().iter().filter(|n| matches!(&n.op, Op::Custom { name, attrs, .. } if name == NAME_L2_CLIP && read_u32(attrs, 5) == 2)).take(6) {
            let cs = &cons[n.id.0 as usize];
            let c0_op = cs.first().map(|&c| (c.0, format!("{:?}", g.node(c).op), g.node(c).shape.dims().to_vec(), g.node(c).inputs.clone()));
            eprintln!("[miss:clip2] {}({:?}) inps={:?} cons={:?} c0={:?}",
                n.id.0, n.shape.dims(), n.inputs, cs, c0_op);
        }
    }
    if n_ga == 0 {
        let mut live = vec![false; g.nodes().len()];
        let mut stk = g.outputs.clone();
        while let Some(id) = stk.pop() {
            let idx = id.0 as usize;
            if idx < live.len() && !live[idx] {
                live[idx] = true;
                stk.extend_from_slice(&g.node(id).inputs);
            }
        }
        for n in g.nodes().iter().filter(|n| {
            live[n.id.0 as usize]
                && matches!(n.op, Op::Activation(Activation::Tanh))
                && static_dims(&n.shape).is_some_and(|d| d.len() == 2 && d[1] >= 2048)
        }).take(2) {
            trace_chain(g, "ga_tanh", n.id, &cons);
        }
    }
    if n_wn3 < 20 {
        for n in g.nodes().iter().filter(|n| matches!(&n.op, Op::Custom { name, .. } if name == NAME_WNORM)).take(12) {
            eprintln!("[miss:wn3] {}({:?}) inps={:?}", n.id.0, n.shape.dims(), n.inputs);
        }
    }
}

// ── 5. MoE Route, SwiGLU, W2-Reduce & Decode Kernels ────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeRouteParams {
    logits_off: u64,
    bias_off: u64,
    out_off: u64,
    seq: u32,
    e: u32,
    k: u32,
    tiny: f32,
    route_scale: f32,
}

#[derive(Debug)]
struct MoeRouteKernel;

impl MoeRouteKernel {
    fn is_grouped(attrs: &[u8]) -> bool {
        let seq = read_u32(attrs, 0);
        let e = read_u32(attrs, 1);
        let k = read_u32(attrs, 2);
        (2..=8).contains(&seq) && e > 0 && e <= 256 && k > 0 && k <= 16
    }
}

impl MetalGpuKernel for MoeRouteKernel {
    fn name(&self) -> &str { NAME_MOE_ROUTE }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn icb_cmd_count(&self, attrs: &[u8]) -> u64 {
        if Self::is_grouped(attrs) { 2 } else { 1 }
    }
    fn icb_internal_barriers(&self, attrs: &[u8]) -> u64 {
        if Self::is_grouped(attrs) { 1 } else { 0 }
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let (lb, lo) = d.resolve_off(d.inputs[0].0);
        let (bb, bo) = d.resolve_off(d.inputs[1].0);
        let (ob, oo) = d.resolve_off(d.output.0);
        let params = MoeRouteParams {
            logits_off: lo as u64, bias_off: bo as u64, out_off: oo as u64,
            seq: read_u32(d.attrs, 0), e: read_u32(d.attrs, 1), k: read_u32(d.attrs, 2),
            tiny: read_f32(d.attrs, 3), route_scale: read_f32(d.attrs, 4),
        };
        d.encoder.set_compute_pipeline_state(&ps.moe_route);
        d.encoder.set_buffer(0, Some(lb), 0);
        d.encoder.set_buffer(1, Some(bb), 0);
        d.encoder.set_buffer(2, Some(ob), 0);
        d.encoder.set_bytes(3, std::mem::size_of::<MoeRouteParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: params.seq as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        if Self::is_grouped(d.attrs) {
            d.encoder.memory_barrier_buffers();
            d.encoder.set_compute_pipeline_state(&ps.moe_router_group);
            d.encoder.set_buffer(0, Some(ob), 0);
            d.encoder.set_bytes(1, std::mem::size_of::<MoeRouteParams>() as u64, &params as *const _ as *const _);
            d.encoder.dispatch_thread_groups(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
        }
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let (lb, lo) = icb_resolve(d, d.inputs[0].0);
        let (bb, bo) = icb_resolve(d, d.inputs[1].0);
        let (ob, oo) = icb_resolve(d, d.output.0);
        let params = MoeRouteParams {
            logits_off: lo as u64, bias_off: bo as u64, out_off: oo as u64,
            seq: read_u32(d.attrs, 0), e: read_u32(d.attrs, 1), k: read_u32(d.attrs, 2),
            tiny: read_f32(d.attrs, 3), route_scale: read_f32(d.attrs, 4),
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(&ps.moe_route_icb);
        d.cmd.set_kernel_buffer(0, Some(lb), 0);
        d.cmd.set_kernel_buffer(1, Some(bb), 0);
        d.cmd.set_kernel_buffer(2, Some(ob), 0);
        d.cmd.set_kernel_buffer(3, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: params.seq as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        if Self::is_grouped(d.attrs) {
            let (c1, cb1) = d.cmd_at(1);
            c1.set_barrier();
            write_constants_at(d, cb1, &params);
            c1.set_compute_pipeline_state(&ps.moe_router_group_icb);
            c1.set_kernel_buffer(0, Some(ob), 0);
            c1.set_kernel_buffer(1, Some(d.constants), cb1 as u64);
            c1.concurrent_dispatch_threadgroups(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
        }
        Ok(true)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeRouteMmParams {
    x_off: u64,
    w_off: u64,
    bias_off: u64,
    out_off: u64,
    h: u32,
    e: u32,
    k: u32,
    tiny: f32,
    route_scale: f32,
    _pad: u32,
    seq: u32,
    _pad2: u32,
}

#[derive(Debug)]
struct MoeRouteMmKernel;

impl MetalGpuKernel for MoeRouteMmKernel {
    fn name(&self) -> &str { NAME_MOE_ROUTE_MM }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { false }
    fn icb_cmd_count(&self, _attrs: &[u8]) -> u64 { 2 }
    fn icb_internal_barriers(&self, _attrs: &[u8]) -> u64 { 1 }
    fn io_scratch_tag(&self, _attrs: &[u8]) -> Option<u64> { Some(12) }
    fn icb_resources(&self) -> Vec<&'static crate::mtl::Buffer> {
        router_scratch().ok().into_iter().collect()
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let scr = router_scratch()?;
        let (xb, xo) = d.resolve_off(d.inputs[0].0);
        let (wb, wo) = d.resolve_off(d.inputs[1].0);
        let (bb, bo) = d.resolve_off(d.inputs[2].0);
        let (ob, oo) = d.resolve_off(d.output.0);
        let seq = read_u32(d.attrs, 0);
        let h = read_u32(d.attrs, 5);
        let e = read_u32(d.attrs, 1);
        let k = read_u32(d.attrs, 2);
        let tiny = read_f32(d.attrs, 3);
        let route_scale = read_f32(d.attrs, 4);
        let is_bf16 = d.attrs.len() >= 28 && read_u32(d.attrs, 6) != 0;
        let params = MoeRouteMmParams {
            x_off: xo as u64, w_off: wo as u64, bias_off: bo as u64, out_off: oo as u64,
            h, e, k, tiny, route_scale, _pad: if is_bf16 { 2 } else { 0 }, seq, _pad2: 0,
        };
        d.encoder.set_compute_pipeline_state(&ps.moe_route_gemv_sk4);
        d.encoder.set_buffer(0, Some(xb), 0);
        d.encoder.set_buffer(1, Some(wb), 0);
        d.encoder.set_buffer(2, Some(scr), 0);
        d.encoder.set_bytes(3, std::mem::size_of::<MoeRouteMmParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: (e as u64).div_ceil(2), height: 4, depth: seq as u64 },
            MTLSize { width: 64, height: 1, depth: 1 },
        );
        d.encoder.memory_barrier_buffers();
        if seq == 1 {
            d.encoder.set_compute_pipeline_state(&ps.moe_route_topk_par);
            d.encoder.set_buffer(0, Some(scr), 0);
            d.encoder.set_buffer(1, Some(bb), 0);
            d.encoder.set_buffer(2, Some(ob), 0);
            d.encoder.set_bytes(3, std::mem::size_of::<MoeRouteMmParams>() as u64, &params as *const _ as *const _);
            d.encoder.dispatch_thread_groups(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
        } else {
            d.encoder.set_compute_pipeline_state(&ps.moe_route_topk_group_rows);
            d.encoder.set_buffer(0, Some(scr), 0);
            d.encoder.set_buffer(1, Some(bb), 0);
            d.encoder.set_buffer(2, Some(ob), 0);
            d.encoder.set_bytes(3, std::mem::size_of::<MoeRouteMmParams>() as u64, &params as *const _ as *const _);
            d.encoder.dispatch_thread_groups(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
        }
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let scr = router_scratch()?;
        let (xb, xo) = icb_resolve(d, d.inputs[0].0);
        let tagged_w = d.inputs[1].0;
        let (wb_raw, wo_raw) = icb_resolve(d, tagged_w);
        let (bb, bo) = icb_resolve(d, d.inputs[2].0);
        let (ob, oo) = icb_resolve(d, d.output.0);
        let seq = read_u32(d.attrs, 0);
        let h = read_u32(d.attrs, 5);
        let e = read_u32(d.attrs, 1);
        let k = read_u32(d.attrs, 2);
        let tiny = read_f32(d.attrs, 3);
        let route_scale = read_f32(d.attrs, 4);
        let is_bf16 = d.attrs.len() >= 28 && read_u32(d.attrs, 6) != 0;
        let (wb, wo, transposed) = if is_bf16 {
            (wb_raw, wo_raw, 2u32)
        } else if (tagged_w & crate::thunk::SHARED_INPUT_TAG) == 0
            && let Some((slab, slots)) = d.down_t_slab
            && let Some(&dst_off) = slots.get(&(tagged_w, h / 2, e))
        {
            let src_is_weight = crate::thunk::is_weight_off(tagged_w);
            let mut tr = d.transposes.borrow_mut();
            if !tr.iter().any(|t| t.src_off == wo_raw && t.src_is_weight == src_is_weight && t.h == h / 2 && t.rank == e) {
                tr.push(crate::icb::DownTranspose {
                    src_off: wo_raw,
                    src_is_weight,
                    dst: Arc::clone(slab),
                    dst_off,
                    h: h / 2,
                    rank: e,
                });
            }
            (&**slab, dst_off as usize, 1u32)
        } else {
            (wb_raw, wo_raw, 0u32)
        };
        let params = MoeRouteMmParams {
            x_off: xo as u64, w_off: wo as u64, bias_off: bo as u64, out_off: oo as u64,
            h, e, k, tiny, route_scale, _pad: transposed, seq, _pad2: 0,
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(&ps.moe_route_gemv_sk4_icb);
        d.cmd.set_kernel_buffer(0, Some(xb), 0);
        d.cmd.set_kernel_buffer(1, Some(wb), 0);
        d.cmd.set_kernel_buffer(2, Some(scr), 0);
        d.cmd.set_kernel_buffer(3, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: (e as u64).div_ceil(2), height: 4, depth: seq as u64 },
            MTLSize { width: 64, height: 1, depth: 1 },
        );
        let (c1, cb1) = d.cmd_at(1);
        c1.set_barrier();
        write_constants_at(d, cb1, &params);
        let (p2, tg2) = if seq == 1 {
            (&ps.moe_route_topk_par_icb, 32u64)
        } else {
            (&ps.moe_route_topk_group_rows_icb, 256u64)
        };
        c1.set_compute_pipeline_state(p2);
        c1.set_kernel_buffer(0, Some(scr), 0);
        c1.set_kernel_buffer(1, Some(bb), 0);
        c1.set_kernel_buffer(2, Some(ob), 0);
        c1.set_kernel_buffer(3, Some(d.constants), cb1 as u64);
        c1.concurrent_dispatch_threadgroups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: tg2, height: 1, depth: 1 },
        );
        d.resources.borrow_mut().push(scr);
        Ok(true)
    }
}

fn rewrite_moe_route(g: &mut Graph) -> usize {
    let cons = build_consumers(g);
    struct Hit {
        biased: NodeId,
        idx: NodeId,
        wts: NodeId,
        op_name: &'static str,
        inputs: Vec<NodeId>,
        attrs: Vec<u8>,
        t: usize,
        k: usize,
    }
    let mut hits = Vec::new();
    for node in g.nodes() {
        let Some(wdims) = static_dims(&node.shape) else { continue };
        if wdims.len() != 2 { continue; }
        let (t, k) = (wdims[0], wdims[1]);
        if t == 0 || k == 0 || k > 32 { continue; }
        let Some((normed_id, route_scale)) = bin_with_scalar(g, node.id, BinaryOp::Mul, true) else { continue };
        let Some((picked_id, denom_id)) = bin_pair(g, normed_id, BinaryOp::Div) else { continue };
        let Some((sum_id, tiny)) = bin_with_scalar(g, denom_id, BinaryOp::Add, true) else { continue };
        let sum_n = g.node(sum_id);
        let Op::Reduce { op: ReduceOp::Sum, axes, keep_dim: true } = &sum_n.op else { continue };
        if axes.as_slice() != [1] || sum_n.inputs != [picked_id] { continue; }
        let picked_n = g.node(picked_id);
        let Op::GatherElements { axis: 1 } = picked_n.op else { continue };
        if picked_n.inputs.len() != 2 { continue; }
        let (scores_id, idx_id) = (picked_n.inputs[0], picked_n.inputs[1]);
        let idx_n = g.node(idx_id);
        let Op::TopK { k: tk } = idx_n.op else { continue };
        if tk != k || idx_n.inputs.len() != 1 { continue; }
        let biased_id = idx_n.inputs[0];
        if cons[biased_id.0 as usize].as_slice() != [idx_id] { continue; }
        let Some((ba, bb)) = bin_pair(g, biased_id, BinaryOp::Add) else { continue };
        let (s_cand, bias_raw) = if ba == scores_id { (ba, bb) } else if bb == scores_id { (bb, ba) } else { continue };
        let scores_n = g.node(s_cand);
        if !matches!(scores_n.op, Op::Activation(Activation::Sigmoid)) || scores_n.inputs.len() != 1 { continue; }
        let logits_id = scores_n.inputs[0];
        let bias_id = unwrap_expand(g, bias_raw);
        let Some(ldims) = static_dims(&g.node(logits_id).shape) else { continue };
        let Some(bdims) = static_dims(&g.node(bias_id).shape) else { continue };
        if ldims.len() != 2 || ldims[0] != t { continue; }
        let e = ldims[1];
        if e == 0 || e > 256 || (bdims.as_slice() != [e] && bdims.as_slice() != [1, e]) { continue; }
        if cons[scores_id.0 as usize].len() != 2 || logits_id.0 >= biased_id.0 || bias_id.0 >= biased_id.0 {
            continue;
        }
        let ln = g.node(logits_id);
        let mut mm_match = None;
        if (1..=8).contains(&t)
            && k <= 16
            && ln.inputs.len() == 2
            && cons[logits_id.0 as usize].as_slice() == [s_cand]
        {
            let (x_id, w_id) = (ln.inputs[0], ln.inputs[1]);
            if x_id.0 < biased_id.0 && w_id.0 < biased_id.0
                && let Some(xd) = static_dims(&g.node(x_id).shape)
                && xd.len() == 2
                && xd[0] == t
                && xd[1].is_multiple_of(4)
                && (xd[1] / 2) <= 3072
            {
                match ln.op {
                    Op::MatMul => {
                        if let Some(wd) = static_dims(&g.node(w_id).shape)
                            && wd.len() == 2
                            && wd[0] == xd[1]
                            && wd[1] == e
                        {
                            mm_match = Some((x_id, w_id, xd[1], false));
                        }
                    }
                    Op::DequantMatMul { scheme: rlx_ir::quant::QuantScheme::GgufBF16 } => {
                        let ws = &g.node(w_id).shape;
                        if ws.dtype() == DType::U8 && ws.num_elements() == Some(2 * xd[1] * e) {
                            mm_match = Some((x_id, w_id, xd[1], true));
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some((x_id, w_id, h_dim, is_bf16)) = mm_match {
            let mut attrs = Vec::with_capacity(28);
            attrs.extend_from_slice(&(t as u32).to_le_bytes());
            attrs.extend_from_slice(&(e as u32).to_le_bytes());
            attrs.extend_from_slice(&(k as u32).to_le_bytes());
            attrs.extend_from_slice(&tiny.to_bits().to_le_bytes());
            attrs.extend_from_slice(&route_scale.to_bits().to_le_bytes());
            attrs.extend_from_slice(&(h_dim as u32).to_le_bytes());
            attrs.extend_from_slice(&u32::from(is_bf16).to_le_bytes());
            hits.push(Hit {
                biased: biased_id,
                idx: idx_id,
                wts: node.id,
                op_name: NAME_MOE_ROUTE_MM,
                inputs: vec![x_id, w_id, bias_id],
                attrs,
                t,
                k,
            });
        } else {
            let mut attrs = Vec::with_capacity(20);
            attrs.extend_from_slice(&(t as u32).to_le_bytes());
            attrs.extend_from_slice(&(e as u32).to_le_bytes());
            attrs.extend_from_slice(&(k as u32).to_le_bytes());
            attrs.extend_from_slice(&tiny.to_bits().to_le_bytes());
            attrs.extend_from_slice(&route_scale.to_bits().to_le_bytes());
            hits.push(Hit {
                biased: biased_id,
                idx: idx_id,
                wts: node.id,
                op_name: NAME_MOE_ROUTE,
                inputs: vec![logits_id, bias_id],
                attrs,
                t,
                k,
            });
        }
    }
    if hits.is_empty() { return 0; }
    ensure_registered();
    let count = hits.len();
    for h in hits {
        let nodes = g.nodes_mut();
        let grouped = (2..=8).contains(&h.t)
            && read_u32(&h.attrs, 1) <= 256
            && h.k <= 16;
        let out_rows = if grouped { 5 * h.t } else { 2 * h.t };
        nodes[h.biased.0 as usize].op = Op::Custom { name: h.op_name.into(), num_inputs: h.inputs.len() as u32, attrs: h.attrs };
        nodes[h.biased.0 as usize].inputs = h.inputs;
        nodes[h.biased.0 as usize].shape = Shape::new(&[out_rows, h.k], DType::F32);
        nodes[h.idx.0 as usize].op = Op::Narrow { axis: 0, start: 0, len: h.t };
        nodes[h.idx.0 as usize].inputs = vec![h.biased];
        nodes[h.wts.0 as usize].op = Op::Narrow { axis: 0, start: h.t, len: h.t };
        nodes[h.wts.0 as usize].inputs = vec![h.biased];
    }
    count
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeSwigluParams {
    x_off: u64,
    sc_off: u64,
    eidx_off: u64,
    out_off: u64,
    rows: u32,
    inter: u32,
    gc: f32,
    uc: f32,
    has_scale: u32,
    _pad: u32,
}

#[derive(Debug)]
struct MoeSwigluKernel;

impl MetalGpuKernel for MoeSwigluKernel {
    fn name(&self) -> &str { NAME_MOE_SWIGLU }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.moe_swiglu;
        let has_scale = read_u32(d.attrs, 4) != 0;
        let (xb, xo) = d.resolve_off(d.inputs[0].0);
        let (sb, so) = if has_scale { d.resolve_off(d.inputs[3].0) } else { (d.arena, 0) };
        let (eb, eo) = if has_scale { d.resolve_off(d.inputs[4].0) } else { (d.arena, 0) };
        let (ob, oo) = d.resolve_off(d.output.0);
        let params = MoeSwigluParams {
            x_off: xo as u64, sc_off: so as u64, eidx_off: eo as u64, out_off: oo as u64,
            rows: read_u32(d.attrs, 0), inter: read_u32(d.attrs, 1),
            gc: read_f32(d.attrs, 2), uc: read_f32(d.attrs, 3),
            has_scale: u32::from(has_scale), _pad: 0,
        };
        d.encoder.set_compute_pipeline_state(p);
        d.encoder.set_buffer(0, Some(xb), 0);
        d.encoder.set_buffer(1, Some(sb), 0);
        d.encoder.set_buffer(2, Some(eb), 0);
        d.encoder.set_buffer(3, Some(ob), 0);
        d.encoder.set_bytes(4, std::mem::size_of::<MoeSwigluParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_threads(
            MTLSize { width: params.inter as u64, height: params.rows as u64, depth: 1 },
            MTLSize { width: (params.inter as u64).clamp(1, 64), height: (params.rows as u64).clamp(1, 4), depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let p = &pipes()?.moe_swiglu_icb;
        let has_scale = read_u32(d.attrs, 4) != 0;
        let (xb, xo) = icb_resolve(d, d.inputs[0].0);
        let (sb, so) = if has_scale { icb_resolve(d, d.inputs[3].0) } else { (d.arena, 0) };
        let (eb, eo) = if has_scale { icb_resolve(d, d.inputs[4].0) } else { (d.arena, 0) };
        let (ob, oo) = icb_resolve(d, d.output.0);
        let params = MoeSwigluParams {
            x_off: xo as u64, sc_off: so as u64, eidx_off: eo as u64, out_off: oo as u64,
            rows: read_u32(d.attrs, 0), inter: read_u32(d.attrs, 1),
            gc: read_f32(d.attrs, 2), uc: read_f32(d.attrs, 3),
            has_scale: u32::from(has_scale), _pad: 0,
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        d.cmd.set_kernel_buffer(0, Some(xb), 0);
        d.cmd.set_kernel_buffer(1, Some(sb), 0);
        d.cmd.set_kernel_buffer(2, Some(eb), 0);
        d.cmd.set_kernel_buffer(3, Some(ob), 0);
        d.cmd.set_kernel_buffer(4, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threads(
            MTLSize { width: params.inter as u64, height: params.rows as u64, depth: 1 },
            MTLSize { width: (params.inter as u64).clamp(1, 64), height: (params.rows as u64).clamp(1, 4), depth: 1 },
        );
        Ok(true)
    }
}

fn match_softcap_node(g: &Graph, id: NodeId) -> Option<(NodeId, NodeId, f32)> {
    let (a, b) = bin_pair(g, id, BinaryOp::Mul)?;
    let try_one = |(cap_raw, th_id): (NodeId, NodeId)| -> Option<(NodeId, NodeId, f32)> {
        let cap_node = unwrap_expand(g, cap_raw);
        let cap_val = scalar_const(g, cap_node)?;
        let th = g.node(th_id);
        if !matches!(th.op, Op::Activation(Activation::Tanh)) || th.inputs.len() != 1 { return None; }
        let (x, inv) = bin_with_scalar(g, th.inputs[0], BinaryOp::Mul, true)?;
        if (inv * cap_val - 1.0).abs() > 1e-4 { return None; }
        Some((x, cap_node, cap_val))
    };
    try_one((a, b)).or_else(|| try_one((b, a)))
}

fn unwrap_expert_scale(g: &Graph, id: NodeId) -> (NodeId, Option<(NodeId, NodeId)>) {
    if let Some((a, b)) = bin_pair(g, id, BinaryOp::Mul) {
        let check = |(raw, sc_res): (NodeId, NodeId)| -> Option<(NodeId, NodeId, NodeId)> {
            let mut cur = unwrap_expand(g, sc_res);
            if let Op::Reshape { .. } = g.node(cur).op && g.node(cur).inputs.len() == 1 {
                cur = g.node(cur).inputs[0];
            }
            let gn = g.node(cur);
            if matches!(gn.op, Op::Gather { axis: 0 }) && gn.inputs.len() == 2 {
                Some((raw, gn.inputs[0], gn.inputs[1]))
            } else {
                None
            }
        };
        if let Some((raw, s, eidx)) = check((a, b)).or_else(|| check((b, a))) {
            return (raw, Some((s, eidx)));
        }
    }
    (id, None)
}

fn rewrite_moe_swiglu(g: &mut Graph) -> usize {
    let mut hits = Vec::new();
    for node in g.nodes() {
        let Some(dims) = static_dims(&node.shape) else { continue };
        if dims.len() != 2 { continue; }
        let (tk, inter) = (dims[0], dims[1]);
        if tk == 0 || inter == 0 { continue; }
        let Some((lhs, rhs)) = bin_pair(g, node.id, BinaryOp::Mul) else { continue };
        let Some((la, lb)) = bin_pair(g, lhs, BinaryOp::Mul) else { continue };
        // flow.rs: `a * sigmoid(gate) * u`
        let try_sig = |(sig_c, cap_c): (NodeId, NodeId)| -> Option<(NodeId, NodeId, NodeId, f32)> {
            let sn = g.node(sig_c);
            if !matches!(sn.op, Op::Activation(Activation::Sigmoid)) || sn.inputs.len() != 1 { return None; }
            let (gx, gc_node, gc_val) = match_softcap_node(g, cap_c)?;
            if gx == sn.inputs[0] { Some((gx, gc_node, cap_c, gc_val)) } else { None }
        };
        let Some((gate_id, gc_node, _, gc_val)) = try_sig((lb, la)).or_else(|| try_sig((la, lb))) else {
            continue;
        };
        let Some((up_id, uc_node, uc_val)) = match_softcap_node(g, rhs) else { continue };
        let Some(y_gu_g) = match_narrow(g, gate_id, 1, 0, inter) else { continue };
        let Some(y_gu_u) = match_narrow(g, up_id, 1, inter, inter) else { continue };
        if y_gu_g != y_gu_u { continue; }
        let (y_raw, opt_scale) = unwrap_expert_scale(g, y_gu_g);
        let mut inputs = vec![y_raw, gc_node, uc_node];
        let has_scale = if let Some((s, eidx)) = opt_scale {
            inputs.push(s);
            inputs.push(eidx);
            1u32
        } else {
            0u32
        };
        if inputs.iter().any(|x| x.0 >= node.id.0) { continue; }
        let mut attrs = Vec::with_capacity(20);
        attrs.extend_from_slice(&(tk as u32).to_le_bytes());
        attrs.extend_from_slice(&(inter as u32).to_le_bytes());
        attrs.extend_from_slice(&gc_val.to_bits().to_le_bytes());
        attrs.extend_from_slice(&uc_val.to_bits().to_le_bytes());
        attrs.extend_from_slice(&has_scale.to_le_bytes());
        hits.push((node.id, inputs, attrs));
    }
    if hits.is_empty() { return 0; }
    ensure_registered();
    let count = hits.len();
    for (nid, inputs, attrs) in hits {
        let nd = &mut g.nodes_mut()[nid.0 as usize];
        nd.op = Op::Custom { name: NAME_MOE_SWIGLU.into(), num_inputs: inputs.len() as u32, attrs };
        nd.inputs = inputs;
    }
    count
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeW2ReduceParams {
    x_off: u64,
    wts_off: u64,
    sc_off: u64,
    eidx_off: u64,
    out_off: u64,
    seq: u32,
    k: u32,
    h: u32,
    has_scale: u32,
}

#[derive(Debug)]
struct MoeW2ReduceKernel;

impl MetalGpuKernel for MoeW2ReduceKernel {
    fn name(&self) -> &str { NAME_MOE_W2_REDUCE }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.moe_w2_reduce;
        let has_scale = read_u32(d.attrs, 3) != 0;
        let (xb, xo) = d.resolve_off(d.inputs[0].0);
        let (wb, wo) = d.resolve_off(d.inputs[1].0);
        let (sb, so) = if has_scale { d.resolve_off(d.inputs[2].0) } else { (d.arena, 0) };
        let (eb, eo) = if has_scale { d.resolve_off(d.inputs[3].0) } else { (d.arena, 0) };
        let (ob, oo) = d.resolve_off(d.output.0);
        let params = MoeW2ReduceParams {
            x_off: xo as u64, wts_off: wo as u64, sc_off: so as u64, eidx_off: eo as u64, out_off: oo as u64,
            seq: read_u32(d.attrs, 0), k: read_u32(d.attrs, 1), h: read_u32(d.attrs, 2),
            has_scale: u32::from(has_scale),
        };
        d.encoder.set_compute_pipeline_state(p);
        d.encoder.set_buffer(0, Some(xb), 0);
        d.encoder.set_buffer(1, Some(wb), 0);
        d.encoder.set_buffer(2, Some(sb), 0);
        d.encoder.set_buffer(3, Some(eb), 0);
        d.encoder.set_buffer(4, Some(ob), 0);
        d.encoder.set_bytes(5, std::mem::size_of::<MoeW2ReduceParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_threads(
            MTLSize { width: params.h as u64, height: params.seq as u64, depth: 1 },
            MTLSize { width: (params.h as u64).clamp(1, 64), height: (params.seq as u64).clamp(1, 4), depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let p = &pipes()?.moe_w2_reduce_icb;
        let has_scale = read_u32(d.attrs, 3) != 0;
        let (xb, xo) = icb_resolve(d, d.inputs[0].0);
        let (wb, wo) = icb_resolve(d, d.inputs[1].0);
        let (sb, so) = if has_scale { icb_resolve(d, d.inputs[2].0) } else { (d.arena, 0) };
        let (eb, eo) = if has_scale { icb_resolve(d, d.inputs[3].0) } else { (d.arena, 0) };
        let (ob, oo) = icb_resolve(d, d.output.0);
        let params = MoeW2ReduceParams {
            x_off: xo as u64, wts_off: wo as u64, sc_off: so as u64, eidx_off: eo as u64, out_off: oo as u64,
            seq: read_u32(d.attrs, 0), k: read_u32(d.attrs, 1), h: read_u32(d.attrs, 2),
            has_scale: u32::from(has_scale),
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        d.cmd.set_kernel_buffer(0, Some(xb), 0);
        d.cmd.set_kernel_buffer(1, Some(wb), 0);
        d.cmd.set_kernel_buffer(2, Some(sb), 0);
        d.cmd.set_kernel_buffer(3, Some(eb), 0);
        d.cmd.set_kernel_buffer(4, Some(ob), 0);
        d.cmd.set_kernel_buffer(5, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threads(
            MTLSize { width: params.h as u64, height: params.seq as u64, depth: 1 },
            MTLSize { width: (params.h as u64).clamp(1, 64), height: (params.seq as u64).clamp(1, 4), depth: 1 },
        );
        Ok(true)
    }
}

fn rewrite_moe_w2_reduce(g: &mut Graph) -> usize {
    let mut hits = Vec::new();
    for node in g.nodes() {
        let Some(odims) = static_dims(&node.shape) else { continue };
        if odims.len() != 2 { continue; }
        let (t, h) = (odims[0], odims[1]);
        let Op::Reduce { op: ReduceOp::Sum, axes, keep_dim: false } = &node.op else { continue };
        if axes.as_slice() != [1] || node.inputs.len() != 1 { continue; }
        let rsh = g.node(node.inputs[0]);
        let Some(rdims) = static_dims(&rsh.shape) else { continue };
        if !matches!(rsh.op, Op::Reshape { .. }) || rsh.inputs.len() != 1 || rdims.len() != 3 || rdims[0] != t || rdims[2] != h {
            continue;
        }
        let k = rdims[1];
        if t == 0 || k == 0 || h == 0 { continue; }
        let Some((wa, wb)) = bin_pair(g, rsh.inputs[0], BinaryOp::Mul) else { continue };
        let try_w = |(y_dn, w_raw): (NodeId, NodeId)| -> Option<(NodeId, NodeId)> {
            if static_dims(&g.node(y_dn).shape).as_deref() != Some(&[t * k, h]) { return None; }
            let mut wc = unwrap_expand(g, w_raw);
            if let Op::Reshape { .. } = g.node(wc).op && g.node(wc).inputs.len() == 1 {
                wc = g.node(wc).inputs[0];
            }
            if static_dims(&g.node(wc).shape).as_deref() == Some(&[t, k]) { Some((y_dn, wc)) } else { None }
        };
        let Some((y_dn, wts_id)) = try_w((wa, wb)).or_else(|| try_w((wb, wa))) else { continue };
        let (y_raw2, opt_scale) = unwrap_expert_scale(g, y_dn);
        let mut inputs = vec![y_raw2, wts_id];
        let has_scale = if let Some((s, eidx)) = opt_scale {
            inputs.push(s);
            inputs.push(eidx);
            1u32
        } else {
            0u32
        };
        if inputs.iter().any(|x| x.0 >= node.id.0) { continue; }
        let mut attrs = Vec::with_capacity(16);
        attrs.extend_from_slice(&(t as u32).to_le_bytes());
        attrs.extend_from_slice(&(k as u32).to_le_bytes());
        attrs.extend_from_slice(&(h as u32).to_le_bytes());
        attrs.extend_from_slice(&has_scale.to_le_bytes());
        hits.push((node.id, inputs, attrs));
    }
    if hits.is_empty() { return 0; }
    ensure_registered();
    let count = hits.len();
    for (nid, inputs, attrs) in hits {
        let nd = &mut g.nodes_mut()[nid.0 as usize];
        nd.op = Op::Custom { name: NAME_MOE_W2_REDUCE.into(), num_inputs: inputs.len() as u32, attrs };
        nd.inputs = inputs;
    }
    count
}

// ── 6. Gated Control (`gate_down` + `gate_apply`) ──────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct GateDownParams {
    cur_off: u64,
    msg_off: u64,
    w_off: u64,
    ga_off: u64,
    ba_off: u64,
    gb_off: u64,
    bb_off: u64,
    out_off: u64,
    seq: u32,
    h: u32,
    rank: u32,
    eps: f32,
    split_k: u32,
    _pad: u32,
}

#[derive(Debug)]
struct GateDownKernel;

impl GateDownKernel {
    fn use_steel(attrs: &[u8]) -> bool {
        if attrs.len() < 12 || !crate::backend::encode::ops::f16_mma() {
            return false;
        }
        let seq = read_u32(attrs, 0);
        let h = read_u32(attrs, 1);
        let rank = read_u32(attrs, 2);
        (16..=2048).contains(&seq)
            && h.is_multiple_of(8)
            && h <= 3072
            && rank > 0
            && rank <= 128
            && rank.is_multiple_of(8)
    }

    fn icb_use_rows_t<'a>(d: &MetalIcbDispatch<'a>, h: u32, rank: u32, seq: u32) -> Option<(u64, &'a std::sync::Arc<crate::mtl::Buffer>)> {
        if !((seq <= 8 && h.is_multiple_of(4) && h <= 3072) || Self::use_steel(d.attrs)) {
            return None;
        }
        let tagged_w = d.inputs[2].0;
        if (tagged_w & crate::thunk::SHARED_INPUT_TAG) != 0 {
            return None;
        }
        let (_, wo) = icb_resolve(d, tagged_w);
        let (slab, slots) = d.down_t_slab?;
        let &dst_off = slots.get(&(tagged_w, h, rank))?;
        let src_is_weight = crate::thunk::is_weight_off(tagged_w);
        let mut tr = d.transposes.borrow_mut();
        if !tr.iter().any(|t| t.src_off == wo && t.src_is_weight == src_is_weight && t.h == h && t.rank == rank) {
            tr.push(crate::icb::DownTranspose {
                src_off: wo,
                src_is_weight,
                dst: Arc::clone(slab),
                dst_off,
                h,
                rank,
            });
        }
        Some((dst_off, slab))
    }
}

impl MetalGpuKernel for GateDownKernel {
    fn name(&self) -> &str { NAME_GATE_DOWN }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { false }
    fn io_pure_output_with_attrs(&self, attrs: &[u8]) -> bool { !Self::use_steel(attrs) }
    fn icb_cmd_count(&self, attrs: &[u8]) -> u64 {
        if Self::use_steel(attrs) {
            let seq = read_u32(attrs, 0);
            if seq >= 32 { 3 } else { 2 }
        } else {
            1
        }
    }
    fn icb_internal_barriers(&self, attrs: &[u8]) -> u64 {
        if Self::use_steel(attrs) {
            let seq = read_u32(attrs, 0);
            if seq >= 32 { 2 } else { 1 }
        } else {
            0
        }
    }
    fn io_scratch_tag(&self, attrs: &[u8]) -> Option<u64> {
        if Self::use_steel(attrs) { Some(11) } else { None }
    }
    fn icb_resources(&self) -> Vec<&'static crate::mtl::Buffer> {
        gate_sk_scratch().ok().into_iter().collect()
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let (cb, co) = d.resolve_off(d.inputs[0].0);
        let (mb, mo) = d.resolve_off(d.inputs[1].0);
        let (wb, wo) = d.resolve_off(d.inputs[2].0);
        let (gab, gao) = d.resolve_off(d.inputs[3].0);
        let (bab, bao) = d.resolve_off(d.inputs[4].0);
        let (gbb, gbo) = d.resolve_off(d.inputs[5].0);
        let (bbb, bbo) = d.resolve_off(d.inputs[6].0);
        let (ob, oo) = d.resolve_off(d.output.0);
        let split_k = if d.attrs.len() >= 20 { read_u32(d.attrs, 4).max(1) } else { 1 };
        let params = GateDownParams {
            cur_off: co as u64, msg_off: mo as u64, w_off: wo as u64,
            ga_off: gao as u64, ba_off: bao as u64, gb_off: gbo as u64, bb_off: bbo as u64,
            out_off: oo as u64,
            seq: read_u32(d.attrs, 0), h: read_u32(d.attrs, 1),
            rank: read_u32(d.attrs, 2), eps: read_f32(d.attrs, 3),
            split_k, _pad: 0,
        };
        let use_par = params.seq <= 8
            && split_k == 1
            && params.rank > 0
            && params.h.is_multiple_of(4)
            && params.h <= 3072;
        d.encoder.set_compute_pipeline_state(if use_par { &ps.gate_down_par } else { &ps.gate_down });
        for (i, b) in [cb, mb, wb, gab, bab, gbb, bbb, ob].iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        d.encoder.set_bytes(8, std::mem::size_of::<GateDownParams>() as u64, &params as *const _ as *const _);
        let grid_w = if use_par {
            (params.rank as u64) * (params.seq as u64)
        } else {
            (params.seq as u64) * (split_k as u64)
        };
        d.encoder.dispatch_thread_groups(
            MTLSize { width: grid_w, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let (cb, co) = icb_resolve(d, d.inputs[0].0);
        let (mb, mo) = icb_resolve(d, d.inputs[1].0);
        let (wb, wo) = icb_resolve(d, d.inputs[2].0);
        let (gab, gao) = icb_resolve(d, d.inputs[3].0);
        let (bab, bao) = icb_resolve(d, d.inputs[4].0);
        let (gbb, gbo) = icb_resolve(d, d.inputs[5].0);
        let (bbb, bbo) = icb_resolve(d, d.inputs[6].0);
        let (ob, oo) = icb_resolve(d, d.output.0);
        let seq = read_u32(d.attrs, 0);
        let h = read_u32(d.attrs, 1);
        let rank = read_u32(d.attrs, 2);
        let eps = read_f32(d.attrs, 3);
        let split_k = if d.attrs.len() >= 20 { read_u32(d.attrs, 4).max(1) } else { 1 };
        if Self::use_steel(d.attrs) {
            let (dst_off, slab) = Self::icb_use_rows_t(d, h, rank, seq)
                .ok_or_else(|| "rlx.metal.gate_down: missing down_t_slab for steel".to_string())?;
            let scr = gate_sk_scratch()?;
            let sk = if seq >= 32 { 4u32 } else { 1u32 };
            let params = GateDownParams {
                cur_off: co as u64, msg_off: mo as u64, w_off: dst_off,
                ga_off: gao as u64, ba_off: bao as u64, gb_off: gbo as u64, bb_off: bbo as u64,
                out_off: oo as u64,
                seq, h, rank, eps, split_k: sk, _pad: 0,
            };
            write_constants(d, &params);
            d.cmd.set_compute_pipeline_state(&ps.gate_down_norms_icb);
            d.cmd.set_kernel_buffer(0, Some(cb), 0);
            d.cmd.set_kernel_buffer(1, Some(mb), 0);
            d.cmd.set_kernel_buffer(2, Some(scr), 0);
            d.cmd.set_kernel_buffer(3, Some(d.constants), d.cb_off as u64);
            d.cmd.concurrent_dispatch_threadgroups(
                MTLSize { width: seq as u64, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            let (c1, cb1) = d.cmd_at(1);
            c1.set_barrier();
            write_constants_at(d, cb1, &params);
            if seq >= 32 {
                c1.set_compute_pipeline_state(&ps.gate_down_steel_f16_sk_icb);
                for (i, b) in [cb, mb, &**slab, gab, bab, gbb, bbb, scr, scr].iter().enumerate() {
                    c1.set_kernel_buffer(i as u64, Some(*b), 0);
                }
                c1.set_kernel_buffer(9, Some(d.constants), cb1 as u64);
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (seq as u64).div_ceil(64),
                        height: sk as u64,
                        depth: (rank as u64).div_ceil(64),
                    },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
                let (c2, cb2) = d.cmd_at(2);
                c2.set_barrier();
                write_constants_at(d, cb2, &params);
                c2.set_compute_pipeline_state(&ps.gate_down_reduce_icb);
                c2.set_kernel_buffer(0, Some(scr), 0);
                c2.set_kernel_buffer(1, Some(ob), 0);
                c2.set_kernel_buffer(2, Some(d.constants), cb2 as u64);
                c2.concurrent_dispatch_threads(
                    MTLSize { width: rank as u64, height: seq as u64, depth: 1 },
                    MTLSize { width: (rank as u64).clamp(1, 64), height: 1, depth: 1 },
                );
            } else {
                c1.set_compute_pipeline_state(&ps.gate_down_steel_f16_icb);
                for (i, b) in [cb, mb, &**slab, gab, bab, gbb, bbb, scr, ob].iter().enumerate() {
                    c1.set_kernel_buffer(i as u64, Some(*b), 0);
                }
                c1.set_kernel_buffer(9, Some(d.constants), cb1 as u64);
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (seq as u64).div_ceil(64),
                        height: (rank as u64).div_ceil(64),
                        depth: 1,
                    },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
            }
            d.resources.borrow_mut().push(scr);
            return Ok(true);
        }
        if split_k == 1
            && let Some((dst_off, slab)) = Self::icb_use_rows_t(d, h, rank, seq)
        {
            let params = GateDownParams {
                cur_off: co as u64, msg_off: mo as u64, w_off: dst_off,
                ga_off: gao as u64, ba_off: bao as u64, gb_off: gbo as u64, bb_off: bbo as u64,
                out_off: oo as u64,
                seq, h, rank, eps, split_k: 1, _pad: 0,
            };
            write_constants(d, &params);
            if seq == 1 && h == 2304 && rank.is_multiple_of(2) && rank >= 2 {
                d.cmd.set_compute_pipeline_state(&ps.gate_down_rows_t_2304_icb);
                for (i, b) in [cb, mb, &**slab, gab, bab, gbb, bbb, ob].iter().enumerate() {
                    d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
                }
                d.cmd.set_kernel_buffer(8, Some(d.constants), d.cb_off as u64);
                d.cmd.concurrent_dispatch_threadgroups(
                    MTLSize { width: (rank as u64) / 2, height: 1, depth: 1 },
                    MTLSize { width: 576, height: 1, depth: 1 },
                );
            } else {
                d.cmd.set_compute_pipeline_state(&ps.gate_down_rows_t_icb);
                for (i, b) in [cb, mb, &**slab, gab, bab, gbb, bbb, ob].iter().enumerate() {
                    d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
                }
                d.cmd.set_kernel_buffer(8, Some(d.constants), d.cb_off as u64);
                d.cmd.concurrent_dispatch_threadgroups(
                    MTLSize { width: rank as u64, height: 1, depth: 1 },
                    MTLSize { width: 256, height: 1, depth: 1 },
                );
            }
            return Ok(true);
        }
        let params = GateDownParams {
            cur_off: co as u64, msg_off: mo as u64, w_off: wo as u64,
            ga_off: gao as u64, ba_off: bao as u64, gb_off: gbo as u64, bb_off: bbo as u64,
            out_off: oo as u64,
            seq, h, rank, eps, split_k, _pad: 0,
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(&ps.gate_down_icb);
        for (i, b) in [cb, mb, wb, gab, bab, gbb, bbb, ob].iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        d.cmd.set_kernel_buffer(8, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: (params.seq as u64) * (split_k as u64), height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GateDownX3Params {
    cur_offs: [u64; 3],
    msg_offs: [u64; 3],
    w_offs: [u64; 3],
    ga_offs: [u64; 3],
    ba_offs: [u64; 3],
    gb_offs: [u64; 3],
    bb_offs: [u64; 3],
    out_off: u64,
    seq: u32,
    h: u32,
    rank: u32,
    eps: f32,
}

#[derive(Debug)]
struct GateDownX3Kernel;

impl MetalGpuKernel for GateDownX3Kernel {
    fn name(&self) -> &str { NAME_GATE_DOWN_X3 }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.gate_down_x3;
        let mut cur_offs = [0u64; 3];
        let mut msg_offs = [0u64; 3];
        let mut w_offs = [0u64; 3];
        let mut ga_offs = [0u64; 3];
        let mut ba_offs = [0u64; 3];
        let mut gb_offs = [0u64; 3];
        let mut bb_offs = [0u64; 3];
        let mut bufs = [d.arena; 22];
        for r in 0..3 {
            let base = r * 7;
            let (cb, co) = d.resolve_off(d.inputs[base].0);
            let (mb, mo) = d.resolve_off(d.inputs[base + 1].0);
            let (wb, wo) = d.resolve_off(d.inputs[base + 2].0);
            let (gab, gao) = d.resolve_off(d.inputs[base + 3].0);
            let (bab, bao) = d.resolve_off(d.inputs[base + 4].0);
            let (gbb, gbo) = d.resolve_off(d.inputs[base + 5].0);
            let (bbb, bbo) = d.resolve_off(d.inputs[base + 6].0);
            cur_offs[r] = co as u64; msg_offs[r] = mo as u64; w_offs[r] = wo as u64;
            ga_offs[r] = gao as u64; ba_offs[r] = bao as u64; gb_offs[r] = gbo as u64; bb_offs[r] = bbo as u64;
            bufs[base] = cb; bufs[base + 1] = mb; bufs[base + 2] = wb;
            bufs[base + 3] = gab; bufs[base + 4] = bab; bufs[base + 5] = gbb; bufs[base + 6] = bbb;
        }
        let (ob, oo) = d.resolve_off(d.output.0);
        bufs[21] = ob;
        let params = GateDownX3Params {
            cur_offs, msg_offs, w_offs, ga_offs, ba_offs, gb_offs, bb_offs,
            out_off: oo as u64,
            seq: read_u32(d.attrs, 0),
            h: read_u32(d.attrs, 1),
            rank: read_u32(d.attrs, 2),
            eps: read_f32(d.attrs, 3),
        };
        let use_par = params.seq <= 8 && params.rank > 0 && params.h.is_multiple_of(4) && params.h <= 3072;
        let ps = pipes()?;
        d.encoder.set_compute_pipeline_state(if use_par { &ps.gate_down_x3_par } else { p });
        for (i, b) in bufs.iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        d.encoder.set_bytes(22, std::mem::size_of::<GateDownX3Params>() as u64, &params as *const _ as *const _);
        let grid_w = if use_par { (params.rank as u64) * (params.seq as u64) } else { params.seq as u64 };
        d.encoder.dispatch_thread_groups(
            MTLSize { width: grid_w, height: 3, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let seq = read_u32(d.attrs, 0);
        let h = read_u32(d.attrs, 1);
        let rank = read_u32(d.attrs, 2);
        let eps = read_f32(d.attrs, 3);
        let mut cur_offs = [0u64; 3];
        let mut msg_offs = [0u64; 3];
        let mut w_offs = [0u64; 3];
        let mut ga_offs = [0u64; 3];
        let mut ba_offs = [0u64; 3];
        let mut gb_offs = [0u64; 3];
        let mut bb_offs = [0u64; 3];
        let mut bufs = [d.arena; 22];
        for r in 0..3 {
            let base = r * 7;
            let (cb, co) = icb_resolve(d, d.inputs[base].0);
            let (mb, mo) = icb_resolve(d, d.inputs[base + 1].0);
            let (wb, wo) = icb_resolve(d, d.inputs[base + 2].0);
            let (gab, gao) = icb_resolve(d, d.inputs[base + 3].0);
            let (bab, bao) = icb_resolve(d, d.inputs[base + 4].0);
            let (gbb, gbo) = icb_resolve(d, d.inputs[base + 5].0);
            let (bbb, bbo) = icb_resolve(d, d.inputs[base + 6].0);
            cur_offs[r] = co as u64; msg_offs[r] = mo as u64; w_offs[r] = wo as u64;
            ga_offs[r] = gao as u64; ba_offs[r] = bao as u64; gb_offs[r] = gbo as u64; bb_offs[r] = bbo as u64;
            bufs[base] = cb; bufs[base + 1] = mb; bufs[base + 2] = wb;
            bufs[base + 3] = gab; bufs[base + 4] = bab; bufs[base + 5] = gbb; bufs[base + 6] = bbb;
        }
        let (ob, oo) = icb_resolve(d, d.output.0);
        bufs[21] = ob;

        let mut all_t = seq <= 8 && h.is_multiple_of(4) && h <= 3072;
        if all_t && let Some((slab, slots)) = d.down_t_slab {
            let mut t_offs = [0u64; 3];
            for r in 0..3 {
                let tagged_w = d.inputs[r * 7 + 2].0;
                if (tagged_w & crate::thunk::SHARED_INPUT_TAG) == 0
                    && let Some(&dst_off) = slots.get(&(tagged_w, h, rank))
                {
                    t_offs[r] = dst_off;
                } else {
                    all_t = false;
                    break;
                }
            }
            if all_t {
                let mut tr = d.transposes.borrow_mut();
                for r in 0..3 {
                    let tagged_w = d.inputs[r * 7 + 2].0;
                    let w_off = w_offs[r] as usize;
                    let src_is_weight = crate::thunk::is_weight_off(tagged_w);
                    if !tr.iter().any(|t| t.src_off == w_off && t.src_is_weight == src_is_weight && t.h == h && t.rank == rank) {
                        tr.push(crate::icb::DownTranspose {
                            src_off: w_off,
                            src_is_weight,
                            dst: Arc::clone(slab),
                            dst_off: t_offs[r],
                            h,
                            rank,
                        });
                    }
                    w_offs[r] = t_offs[r];
                    bufs[r * 7 + 2] = &**slab;
                }
                let params = GateDownX3Params {
                    cur_offs, msg_offs, w_offs, ga_offs, ba_offs, gb_offs, bb_offs,
                    out_off: oo as u64, seq, h, rank, eps,
                };
                write_constants(d, &params);
                if seq == 1 && h == 2304 && rank.is_multiple_of(2) && rank >= 2 {
                    d.cmd.set_compute_pipeline_state(&ps.gate_down_x3_rows_t_2304_icb);
                    for (i, b) in bufs.iter().enumerate() {
                        d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
                    }
                    d.cmd.set_kernel_buffer(22, Some(d.constants), d.cb_off as u64);
                    d.cmd.concurrent_dispatch_threadgroups(
                        MTLSize { width: (rank as u64) / 2, height: 3, depth: 1 },
                        MTLSize { width: 576, height: 1, depth: 1 },
                    );
                } else {
                    d.cmd.set_compute_pipeline_state(&ps.gate_down_x3_rows_t_icb);
                    for (i, b) in bufs.iter().enumerate() {
                        d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
                    }
                    d.cmd.set_kernel_buffer(22, Some(d.constants), d.cb_off as u64);
                    d.cmd.concurrent_dispatch_threadgroups(
                        MTLSize { width: rank as u64, height: 3, depth: 1 },
                        MTLSize { width: 256, height: 1, depth: 1 },
                    );
                }
                return Ok(true);
            }
        }

        let params = GateDownX3Params {
            cur_offs, msg_offs, w_offs, ga_offs, ba_offs, gb_offs, bb_offs,
            out_off: oo as u64, seq, h, rank, eps,
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(&ps.gate_down_x3_icb);
        for (i, b) in bufs.iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        d.cmd.set_kernel_buffer(22, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: seq as u64, height: 3, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GateApplyParams {
    z_off: u64,
    cur_off: u64,
    msg_off: u64,
    wf_off: u64,
    wg_off: u64,
    out_off: u64,
    seq: u32,
    h: u32,
    rank: u32,
    tiles: u32,
    split_k: u32,
    merged_mode: u32,
}

#[derive(Debug)]
struct GateApplyKernel;

impl MetalGpuKernel for GateApplyKernel {
    fn name(&self) -> &str { NAME_GATE_APPLY }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let split_k = if d.attrs.len() >= 16 { read_u32(d.attrs, 3).max(1) } else { 1 };
        let merged_mode = if d.attrs.len() >= 20 { read_u32(d.attrs, 4) } else { 0 };
        let (zb, zo) = d.resolve_off(d.inputs[0].0);
        let (cb, co) = d.resolve_off(d.inputs[1].0);
        let (mb, mo) = d.resolve_off(d.inputs[2].0);
        let (fb, fo) = d.resolve_off(d.inputs[3].0);
        let (gb, go) = if merged_mode == 0 && d.inputs.len() > 4 {
            d.resolve_off(d.inputs[4].0)
        } else {
            (d.arena, 0)
        };
        let (ob, oo) = d.resolve_off(d.output.0);
        let seq = read_u32(d.attrs, 0);
        let h = read_u32(d.attrs, 1);
        let rank = read_u32(d.attrs, 2);
        let use_steel = split_k == 1
            && seq >= 16
            && crate::backend::encode::ops::f16_mma()
            && h.is_multiple_of(8)
            && rank.is_multiple_of(8);
        let (p, tgs_x, grid_y, tg_w) = if use_steel {
            (&ps.gate_apply_steel_f16, h.div_ceil(32).max(1), seq.div_ceil(32) as u64, 128u64)
        } else if split_k == 1 && seq <= 8 {
            (&ps.gate_apply, ((h / 4).div_ceil(2)).max(1), 1u64, 32u64)
        } else {
            (&ps.gate_apply, ((h / 4).div_ceil(8)).max(1), seq as u64, 32u64)
        };
        let params = GateApplyParams {
            z_off: zo as u64, cur_off: co as u64, msg_off: mo as u64,
            wf_off: fo as u64, wg_off: go as u64, out_off: oo as u64,
            seq, h, rank, tiles: tgs_x, split_k, merged_mode,
        };
        d.encoder.set_compute_pipeline_state(p);
        for (i, b) in [zb, cb, mb, fb, gb, ob].iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        d.encoder.set_bytes(6, std::mem::size_of::<GateApplyParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: tgs_x as u64, height: grid_y, depth: 1 },
            MTLSize { width: tg_w, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let split_k = if d.attrs.len() >= 16 { read_u32(d.attrs, 3).max(1) } else { 1 };
        let merged_mode = if d.attrs.len() >= 20 { read_u32(d.attrs, 4) } else { 0 };
        let (zb, zo) = icb_resolve(d, d.inputs[0].0);
        let (cb, co) = icb_resolve(d, d.inputs[1].0);
        let (mb, mo) = icb_resolve(d, d.inputs[2].0);
        let (fb, fo) = icb_resolve(d, d.inputs[3].0);
        let (gb, go) = if merged_mode == 0 && d.inputs.len() > 4 {
            icb_resolve(d, d.inputs[4].0)
        } else {
            (d.arena, 0)
        };
        let (ob, oo) = icb_resolve(d, d.output.0);
        let seq = read_u32(d.attrs, 0);
        let h = read_u32(d.attrs, 1);
        let rank = read_u32(d.attrs, 2);
        let use_steel = split_k == 1
            && seq >= 16
            && crate::backend::encode::ops::f16_mma()
            && h.is_multiple_of(8)
            && rank.is_multiple_of(8);
        let (p, tgs_x, grid_y, tg_w) = if use_steel {
            (&ps.gate_apply_steel_f16_icb, h.div_ceil(32).max(1), seq.div_ceil(32) as u64, 128u64)
        } else if split_k == 1 && seq <= 8 {
            (&ps.gate_apply_icb, ((h / 4).div_ceil(2)).max(1), 1u64, 32u64)
        } else {
            (&ps.gate_apply_icb, ((h / 4).div_ceil(8)).max(1), seq as u64, 32u64)
        };
        let params = GateApplyParams {
            z_off: zo as u64, cur_off: co as u64, msg_off: mo as u64,
            wf_off: fo as u64, wg_off: go as u64, out_off: oo as u64,
            seq, h, rank, tiles: tgs_x, split_k, merged_mode,
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        for (i, b) in [zb, cb, mb, fb, gb, ob].iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        d.cmd.set_kernel_buffer(6, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: tgs_x as u64, height: grid_y, depth: 1 },
            MTLSize { width: tg_w, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GateApplyX3Params {
    z_off: u64,
    cur_offs: [u64; 3],
    msg_offs: [u64; 3],
    wf_offs: [u64; 3],
    wg_offs: [u64; 3],
    out_off: u64,
    seq: u32,
    h: u32,
    rank: u32,
    tiles: u32,
    mode_mask: u32,
    _pad: u32,
}

#[derive(Debug)]
struct GateApplyX3Kernel;

impl MetalGpuKernel for GateApplyX3Kernel {
    fn name(&self) -> &str { NAME_GATE_APPLY_X3 }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.gate_apply_x3;
        let (zb, zo) = d.resolve_off(d.inputs[0].0);
        let mut cur_offs = [0u64; 3];
        let mut msg_offs = [0u64; 3];
        let mut wf_offs = [0u64; 3];
        let mut wg_offs = [0u64; 3];
        let mut bufs = [d.arena; 14];
        bufs[0] = zb;
        for r in 0..3 {
            let base = 1 + r * 4;
            let (cb, co) = d.resolve_off(d.inputs[base].0);
            let (mb, mo) = d.resolve_off(d.inputs[base + 1].0);
            let (fb, fo) = d.resolve_off(d.inputs[base + 2].0);
            let (gb, go) = d.resolve_off(d.inputs[base + 3].0);
            cur_offs[r] = co as u64; msg_offs[r] = mo as u64;
            wf_offs[r] = fo as u64; wg_offs[r] = go as u64;
            bufs[base] = cb; bufs[base + 1] = mb; bufs[base + 2] = fb; bufs[base + 3] = gb;
        }
        let (ob, oo) = d.resolve_off(d.output.0);
        bufs[13] = ob;
        let seq = read_u32(d.attrs, 0);
        let h = read_u32(d.attrs, 1);
        let rank = read_u32(d.attrs, 2);
        let mode_mask = read_u32(d.attrs, 3);
        let tgs_x = ((h / 4).div_ceil(2)).max(1);
        let params = GateApplyX3Params {
            z_off: zo as u64, cur_offs, msg_offs, wf_offs, wg_offs, out_off: oo as u64,
            seq, h, rank, tiles: tgs_x, mode_mask, _pad: 0,
        };
        d.encoder.set_compute_pipeline_state(p);
        for (i, b) in bufs.iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        d.encoder.set_bytes(14, std::mem::size_of::<GateApplyX3Params>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: tgs_x as u64, height: 3, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let p = &pipes()?.gate_apply_x3_icb;
        let (zb, zo) = icb_resolve(d, d.inputs[0].0);
        let mut cur_offs = [0u64; 3];
        let mut msg_offs = [0u64; 3];
        let mut wf_offs = [0u64; 3];
        let mut wg_offs = [0u64; 3];
        let mut bufs = [d.arena; 14];
        bufs[0] = zb;
        for r in 0..3 {
            let base = 1 + r * 4;
            let (cb, co) = icb_resolve(d, d.inputs[base].0);
            let (mb, mo) = icb_resolve(d, d.inputs[base + 1].0);
            let (fb, fo) = icb_resolve(d, d.inputs[base + 2].0);
            let (gb, go) = icb_resolve(d, d.inputs[base + 3].0);
            cur_offs[r] = co as u64; msg_offs[r] = mo as u64;
            wf_offs[r] = fo as u64; wg_offs[r] = go as u64;
            bufs[base] = cb; bufs[base + 1] = mb; bufs[base + 2] = fb; bufs[base + 3] = gb;
        }
        let (ob, oo) = icb_resolve(d, d.output.0);
        bufs[13] = ob;
        let seq = read_u32(d.attrs, 0);
        let h = read_u32(d.attrs, 1);
        let rank = read_u32(d.attrs, 2);
        let mode_mask = read_u32(d.attrs, 3);
        let tgs_x = ((h / 4).div_ceil(2)).max(1);
        let params = GateApplyX3Params {
            z_off: zo as u64, cur_offs, msg_offs, wf_offs, wg_offs, out_off: oo as u64,
            seq, h, rank, tiles: tgs_x, mode_mask, _pad: 0,
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        for (i, b) in bufs.iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        d.cmd.set_kernel_buffer(14, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: tgs_x as u64, height: 3, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

fn match_sub(g: &Graph, id: NodeId) -> Option<(NodeId, NodeId)> {
    if let Some((a, b)) = bin_pair(g, id, BinaryOp::Sub) {
        return Some((a, b));
    }
    if let Some((a, b)) = bin_pair(g, id, BinaryOp::Add) {
        if matches!(g.node(b).op, Op::Activation(Activation::Neg)) && g.node(b).inputs.len() == 1 {
            return Some((a, g.node(b).inputs[0]));
        }
        if matches!(g.node(a).op, Op::Activation(Activation::Neg)) && g.node(a).inputs.len() == 1 {
            return Some((b, g.node(a).inputs[0]));
        }
    }
    None
}

fn match_forget_sub(g: &Graph, f_side: NodeId) -> Option<(NodeId, NodeId, NodeId)> {
    if let Some((cur1, fmul)) = match_sub(g, f_side)
        && let Some((fa, fb)) = bin_pair(g, fmul, BinaryOp::Mul)
    {
        let (f_tanh, cur2) = if fa == cur1 { (fb, fa) } else if fb == cur1 { (fa, fb) } else { return None };
        if matches!(g.node(f_tanh).op, Op::Activation(Activation::Tanh)) && g.node(f_tanh).inputs.len() == 1 {
            return Some((cur1, g.node(f_tanh).inputs[0], cur2));
        }
    }
    let fn_ = g.node(f_side);
    if matches!(fn_.op, Op::GatedResidual) && fn_.inputs.len() == 3 {
        let (cur1, a, b) = (fn_.inputs[0], fn_.inputs[1], fn_.inputs[2]);
        let try_neg_tanh = |neg_n: NodeId, other: NodeId| -> Option<NodeId> {
            if other != cur1 {
                return None;
            }
            let nn = g.node(neg_n);
            if matches!(nn.op, Op::Activation(Activation::Neg)) && nn.inputs.len() == 1 {
                let tn = g.node(nn.inputs[0]);
                if matches!(tn.op, Op::Activation(Activation::Tanh)) && tn.inputs.len() == 1 {
                    return Some(tn.inputs[0]);
                }
            }
            None
        };
        if let Some(fid) = try_neg_tanh(a, b).or_else(|| try_neg_tanh(b, a)) {
            return Some((cur1, fid, cur1));
        }
    }
    None
}

fn rewrite_gated_control(g: &mut Graph) -> (usize, usize) {
    let cons = build_consumers(g);
    let outs: HashSet<NodeId> = g.outputs.iter().copied().collect();
    struct ApplyHit {
        nid: NodeId,
        h_id: NodeId,
        t: usize,
        h_dim: usize,
        rank: usize,
        inputs: Vec<NodeId>,
        merged_mode: u32,
        rms_fixup: Option<(NodeId, f32, Vec<NodeId>)>,
    }
    let mut apply_hits = Vec::new();
    let mut down_candidates: HashSet<NodeId> = HashSet::new();
    let mut down_seen: Vec<(NodeId, NodeId, NodeId, usize, usize, usize)> = Vec::new();

    let f16_steel = crate::backend::encode::ops::f16_mma();
    for node in g.nodes() {
        let Some(odims) = static_dims(&node.shape) else { continue };
        if odims.len() != 2 { continue; }
        let (t, h_dim) = (odims[0], odims[1]);
        let steel_ok = f16_steel && (16..=2048).contains(&t) && h_dim.is_multiple_of(8);
        if t == 0 || (t > 8 && !steel_ok) || h_dim == 0 || !h_dim.is_multiple_of(4) { continue; }
        #[allow(clippy::type_complexity)]
        let try_ctrl_parts = |f_side: NodeId, ga: NodeId, gb: NodeId| -> Option<(NodeId, NodeId, NodeId, Vec<NodeId>, u32, NodeId, NodeId, Option<NodeId>)> {
            let (cur1, forget_id, cur2) = match_forget_sub(g, f_side)?;
            let _ = cur1;
            let check_g = |(gt, m)| -> Option<(NodeId, NodeId)> {
                if matches!(g.node(gt).op, Op::Activation(Activation::Tanh)) && g.node(gt).inputs.len() == 1 {
                    Some((g.node(gt).inputs[0], m))
                } else {
                    None
                }
            };
            let (gain_id, msg_id) = check_g((ga, gb)).or_else(|| check_g((gb, ga)))?;
            if static_dims(&g.node(cur2).shape).as_deref() != Some(&[t, h_dim])
                || static_dims(&g.node(msg_id).shape).as_deref() != Some(&[t, h_dim])
            {
                return None;
            }
            let fn_ = g.node(forget_id);
            let gn_ = g.node(gain_id);
            if matches!(fn_.op, Op::MatMul) && matches!(gn_.op, Op::MatMul)
                && fn_.inputs.len() == 2 && gn_.inputs.len() == 2
                && fn_.inputs[0] == gn_.inputs[0]
            {
                let (h_id, wf_id, wg_id) = (fn_.inputs[0], fn_.inputs[1], gn_.inputs[1]);
                let hdims = static_dims(&g.node(h_id).shape)?;
                if hdims.len() != 2 || hdims[0] != t { return None; }
                let rank = hdims[1];
                if static_dims(&g.node(wf_id).shape).as_deref() != Some(&[rank, h_dim])
                    || static_dims(&g.node(wg_id).shape).as_deref() != Some(&[rank, h_dim])
                {
                    return None;
                }
                return Some((h_id, cur2, msg_id, vec![h_id, cur2, msg_id, wf_id, wg_id], 0, forget_id, gain_id, None));
            }
            if let (
                Op::Narrow { axis: 1, start: sf, len: lf },
                Op::Narrow { axis: 1, start: sg, len: lg },
            ) = (&fn_.op, &gn_.op)
                && *lf == h_dim
                && *lg == h_dim
                && fn_.inputs.len() == 1
                && gn_.inputs.len() == 1
                && fn_.inputs[0] == gn_.inputs[0]
                && ((*sf == 0 && *sg == h_dim) || (*sf == h_dim && *sg == 0))
            {
                let fg_mm_id = fn_.inputs[0];
                let fg_mm = g.node(fg_mm_id);
                if matches!(fg_mm.op, Op::MatMul) && fg_mm.inputs.len() == 2 {
                    let (h_id, w_fg_id) = (fg_mm.inputs[0], fg_mm.inputs[1]);
                    let hdims = static_dims(&g.node(h_id).shape)?;
                    if hdims.len() != 2 || hdims[0] != t { return None; }
                    let rank = hdims[1];
                    if static_dims(&g.node(w_fg_id).shape).as_deref() == Some(&[rank, 2 * h_dim]) {
                        let mode = if *sf == 0 { 1u32 } else { 2u32 };
                        return Some((h_id, cur2, msg_id, vec![h_id, cur2, msg_id, w_fg_id], mode, forget_id, gain_id, Some(fg_mm_id)));
                    }
                }
            }
            None
        };
        let (target_nid, rms_fixup, matched) = if let Some((lhs, rhs)) = bin_pair(g, node.id, BinaryOp::Add) {
            let m = bin_pair(g, rhs, BinaryOp::Mul)
                .and_then(|(ga, gb)| try_ctrl_parts(lhs, ga, gb))
                .or_else(|| {
                    bin_pair(g, lhs, BinaryOp::Mul).and_then(|(ga, gb)| try_ctrl_parts(rhs, ga, gb))
                });
            (node.id, None, m)
        } else if matches!(node.op, Op::GatedResidual) && node.inputs.len() == 3 {
            (node.id, None, try_ctrl_parts(node.inputs[0], node.inputs[1], node.inputs[2]))
        } else if let Op::FusedResidualRmsNorm { eps, .. } = node.op
            && node.inputs.len() >= 3
        {
            let (a, b) = (node.inputs[0], node.inputs[1]);
            let try_side = |fs: NodeId, gs: NodeId| {
                if outs.contains(&fs) || cons[fs.0 as usize].as_slice() != [node.id] {
                    return None;
                }
                let (ga, gb) = bin_pair(g, gs, BinaryOp::Mul)?;
                let m = try_ctrl_parts(fs, ga, gb)?;
                Some((fs, m))
            };
            if let Some((fs, m)) = try_side(a, b).or_else(|| try_side(b, a)) {
                (fs, Some((node.id, eps, node.inputs[2..].to_vec())), Some(m))
            } else {
                (node.id, None, None)
            }
        } else {
            (node.id, None, None)
        };
        let Some((h_id, cur_id, msg_id, inputs, merged_mode, forget_id, gain_id, fg_mm_opt)) = matched else {
            continue;
        };
        let Some(hdims) = static_dims(&g.node(h_id).shape) else { continue };
        let rank = hdims[1];
        if rank == 0 || rank > 128 { continue; }
        if inputs.iter().any(|x| x.0 >= target_nid.0) { continue; }
        if t <= 8 || (steel_ok && rank.is_multiple_of(8)) {
            apply_hits.push(ApplyHit {
                nid: target_nid,
                h_id,
                t,
                h_dim,
                rank,
                inputs,
                merged_mode,
                rms_fixup,
            });
        }
        let sole_consumer = match fg_mm_opt {
            None => cons[h_id.0 as usize].len() == 2
                && cons[h_id.0 as usize].contains(&forget_id)
                && cons[h_id.0 as usize].contains(&gain_id),
            Some(mm) => cons[h_id.0 as usize].as_slice() == [mm]
                && cons[mm.0 as usize].len() == 2
                && cons[mm.0 as usize].contains(&forget_id)
                && cons[mm.0 as usize].contains(&gain_id),
        };
        let steel_down_ok = f16_steel && (16..=2048).contains(&t) && h_dim.is_multiple_of(8) && h_dim <= 3072;
        if (t <= 8 || steel_down_ok) && h_dim <= 3456 && rank.is_multiple_of(8)
            && sole_consumer
            && !down_candidates.contains(&h_id)
        {
            down_candidates.insert(h_id);
            down_seen.push((h_id, cur_id, msg_id, t, h_dim, rank));
        }
    }

    let mut down_hits = Vec::new();
    let mut down_rewritten: HashMap<NodeId, u32> = HashMap::new();
    for (h_id, cur_id, msg_id, t, h_dim, rank) in down_seen {
        let hn = g.node(h_id);
        if !matches!(hn.op, Op::MatMul) || hn.inputs.len() != 2 { continue; }
        let (ab_id, wd_id) = (hn.inputs[0], hn.inputs[1]);
        if static_dims(&g.node(wd_id).shape).as_deref() != Some(&[2 * h_dim, rank]) { continue; }
        let abn = g.node(ab_id);
        let Op::Concat { axis: 1 } = abn.op else { continue };
        if abn.inputs.len() != 2 { continue; }
        let (ra, rb) = (g.node(abn.inputs[0]), g.node(abn.inputs[1]));
        let (Op::RmsNorm { eps: ea, .. }, Op::RmsNorm { eps: eb, .. }) = (&ra.op, &rb.op) else { continue };
        if ra.inputs.len() != 3 || rb.inputs.len() != 3 || (ea - eb).abs() > 1e-9 { continue; }
        if ra.inputs[0] != cur_id || rb.inputs[0] != msg_id { continue; }
        let inputs = vec![cur_id, msg_id, wd_id, ra.inputs[1], ra.inputs[2], rb.inputs[1], rb.inputs[2]];
        if inputs.iter().any(|x| x.0 >= h_id.0) { continue; }
        let split_k: u32 = 1;
        let mut attrs = Vec::with_capacity(20);
        attrs.extend_from_slice(&(t as u32).to_le_bytes());
        attrs.extend_from_slice(&(h_dim as u32).to_le_bytes());
        attrs.extend_from_slice(&(rank as u32).to_le_bytes());
        attrs.extend_from_slice(&ea.to_bits().to_le_bytes());
        attrs.extend_from_slice(&split_k.to_le_bytes());
        down_rewritten.insert(h_id, split_k);
        down_hits.push((h_id, inputs, attrs, t, (split_k as usize) * rank));
    }

    if apply_hits.is_empty() && down_hits.is_empty() { return (0, 0); }
    ensure_registered();
    let na = apply_hits.len();
    let nd = down_hits.len();
    for hit in apply_hits {
        let split_k = down_rewritten.get(&hit.h_id).copied().unwrap_or(1);
        let mut attrs = Vec::with_capacity(20);
        attrs.extend_from_slice(&(hit.t as u32).to_le_bytes());
        attrs.extend_from_slice(&(hit.h_dim as u32).to_le_bytes());
        attrs.extend_from_slice(&(hit.rank as u32).to_le_bytes());
        attrs.extend_from_slice(&split_k.to_le_bytes());
        attrs.extend_from_slice(&hit.merged_mode.to_le_bytes());
        let nd_ref = &mut g.nodes_mut()[hit.nid.0 as usize];
        nd_ref.op = Op::Custom { name: NAME_GATE_APPLY.into(), num_inputs: hit.inputs.len() as u32, attrs };
        nd_ref.inputs = hit.inputs;
        if let Some((rms_id, eps, tail_inps)) = hit.rms_fixup {
            let mut rms_inps = Vec::with_capacity(1 + tail_inps.len());
            rms_inps.push(hit.nid);
            rms_inps.extend(tail_inps);
            let r_ref = &mut g.nodes_mut()[rms_id.0 as usize];
            r_ref.op = Op::RmsNorm { axis: -1, eps };
            r_ref.inputs = rms_inps;
        }
    }
    for (nid, inputs, attrs, t, out_cols) in down_hits {
        let nd_ref = &mut g.nodes_mut()[nid.0 as usize];
        nd_ref.op = Op::Custom { name: NAME_GATE_DOWN.into(), num_inputs: inputs.len() as u32, attrs };
        nd_ref.inputs = inputs;
        nd_ref.shape = Shape::new(&[t, out_cols], DType::F32);
    }
    (na, nd)
}

fn has_path_bounded(cons: &[Vec<NodeId>], src: NodeId, targets: &[NodeId], max_id: u32) -> bool {
    let mut stack = vec![src];
    let mut seen: HashSet<u32> = HashSet::new();
    seen.insert(src.0);
    while let Some(cur) = stack.pop() {
        for &nxt in &cons[cur.0 as usize] {
            if targets.contains(&nxt) {
                return true;
            }
            if nxt.0 <= max_id && seen.insert(nxt.0) {
                stack.push(nxt);
            }
        }
    }
    false
}

fn fuse_gated_control_x3(g: &mut Graph) -> usize {
    let cons = build_consumers(g);
    struct Pair {
        d_id: NodeId,
        a_id: NodeId,
        seq: u32,
        h: u32,
        rank: u32,
        eps: f32,
        mode: u32,
        d_inputs: Vec<NodeId>,
        a_inputs: Vec<NodeId>,
    }
    let mut pairs = Vec::new();
    for node in g.nodes() {
        let Op::Custom { name, attrs, .. } = &node.op else { continue };
        if name != NAME_GATE_APPLY || node.inputs.len() < 4 || attrs.len() < 20 { continue; }
        let seq = read_u32(attrs, 0);
        let h = read_u32(attrs, 1);
        let rank = read_u32(attrs, 2);
        let split_k = read_u32(attrs, 3);
        let mode = read_u32(attrs, 4);
        if split_k != 1 || seq == 0 || seq > 8 || h == 0 || h > 3072 || !h.is_multiple_of(4) || rank == 0 || rank > 128 {
            continue;
        }
        let d_id = node.inputs[0];
        if cons[d_id.0 as usize].as_slice() != [node.id] {
            continue;
        }
        let dn = g.node(d_id);
        let Op::Custom { name: dname, attrs: dattrs, .. } = &dn.op else { continue };
        if dname != NAME_GATE_DOWN || dn.inputs.len() != 7 || dattrs.len() < 20 { continue; }
        if read_u32(dattrs, 0) != seq || read_u32(dattrs, 1) != h || read_u32(dattrs, 2) != rank || read_u32(dattrs, 4) != 1 {
            continue;
        }
        let eps = read_f32(dattrs, 3);
        pairs.push(Pair {
            d_id,
            a_id: node.id,
            seq,
            h,
            rank,
            eps,
            mode,
            d_inputs: dn.inputs.clone(),
            a_inputs: node.inputs.clone(),
        });
    }
    let mut used = vec![false; pairs.len()];
    let mut batches = 0usize;
    for i in 0..pairs.len() {
        if used[i] { continue; }
        let mut cands = [0usize; 2];
        let mut found = 0usize;
        let max_j = (i + 12).min(pairs.len());
        for j in i + 1..max_j {
            if used[j] { continue; }
            if pairs[j].seq == pairs[i].seq
                && pairs[j].h == pairs[i].h
                && pairs[j].rank == pairs[i].rank
                && (pairs[j].eps - pairs[i].eps).abs() <= 1e-9
            {
                cands[found] = j;
                found += 1;
                if found == 2 { break; }
            }
        }
        if found < 2 { continue; }
        let (j1, j2) = (cands[0], cands[1]);
        let (p0, p1, p2) = (&pairs[i], &pairs[j1], &pairs[j2]);
        let max_a = p2.a_id.0;
        if !(p0.d_id.0 < p1.d_id.0 && p1.d_id.0 < p2.d_id.0) { continue; }
        if !(p0.a_id.0 < p1.a_id.0 && p1.a_id.0 < p2.a_id.0) { continue; }
        if has_path_bounded(&cons, p0.a_id, &[p1.d_id, p2.d_id, p1.a_id, p2.a_id], max_a)
            || has_path_bounded(&cons, p1.a_id, &[p2.d_id, p2.a_id], max_a)
        {
            continue;
        }
        if p0.d_inputs.iter().any(|x| x.0 >= p2.d_id.0)
            || p1.d_inputs.iter().any(|x| x.0 >= p2.d_id.0)
            || p2.d_inputs.iter().any(|x| x.0 >= p2.d_id.0)
            || p0.a_inputs[1..].iter().any(|x| x.0 >= p2.a_id.0)
            || p1.a_inputs[1..].iter().any(|x| x.0 >= p2.a_id.0)
            || p2.a_inputs[1..].iter().any(|x| x.0 >= p2.a_id.0)
        {
            continue;
        }
        let seq = p0.seq as usize;
        let h = p0.h as usize;
        let rank = p0.rank as usize;
        let mut d_inps = Vec::with_capacity(21);
        d_inps.extend_from_slice(&p0.d_inputs);
        d_inps.extend_from_slice(&p1.d_inputs);
        d_inps.extend_from_slice(&p2.d_inputs);
        let mut d_attrs = Vec::with_capacity(16);
        d_attrs.extend_from_slice(&p0.seq.to_le_bytes());
        d_attrs.extend_from_slice(&p0.h.to_le_bytes());
        d_attrs.extend_from_slice(&p0.rank.to_le_bytes());
        d_attrs.extend_from_slice(&p0.eps.to_bits().to_le_bytes());

        let mut a_inps = Vec::with_capacity(13);
        a_inps.push(p2.d_id);
        for p in [p0, p1, p2] {
            a_inps.push(p.a_inputs[1]);
            a_inps.push(p.a_inputs[2]);
            a_inps.push(p.a_inputs[3]);
            a_inps.push(if p.mode == 0 && p.a_inputs.len() > 4 { p.a_inputs[4] } else { p.a_inputs[3] });
        }
        let mode_mask = (p0.mode & 3) | ((p1.mode & 3) << 2) | ((p2.mode & 3) << 4);
        let mut a_attrs = Vec::with_capacity(16);
        a_attrs.extend_from_slice(&p0.seq.to_le_bytes());
        a_attrs.extend_from_slice(&p0.h.to_le_bytes());
        a_attrs.extend_from_slice(&p0.rank.to_le_bytes());
        a_attrs.extend_from_slice(&mode_mask.to_le_bytes());

        let (d2_id, a0_id, a1_id, a2_id) = (p2.d_id, p0.a_id, p1.a_id, p2.a_id);
        {
            let nodes = g.nodes_mut();
            let nd = &mut nodes[d2_id.0 as usize];
            nd.op = Op::Custom { name: NAME_GATE_DOWN_X3.into(), num_inputs: 21, attrs: d_attrs };
            nd.inputs = d_inps;
            nd.shape = Shape::new(&[3 * seq, rank], DType::F32);

            let na2 = &mut nodes[a2_id.0 as usize];
            na2.op = Op::Custom { name: NAME_GATE_APPLY_X3.into(), num_inputs: 13, attrs: a_attrs };
            na2.inputs = a_inps;
            na2.shape = Shape::new(&[3 * seq, h], DType::F32);
        }
        let n_a2 = make_narrow0(g, a2_id, 2 * seq, seq, &[seq, h]);
        replace_uses_outside(g, a2_id, n_a2, &[n_a2]);
        {
            let nodes = g.nodes_mut();
            let na0 = &mut nodes[a0_id.0 as usize];
            na0.op = Op::Narrow { axis: 0, start: 0, len: seq };
            na0.inputs = vec![a2_id];

            let na1 = &mut nodes[a1_id.0 as usize];
            na1.op = Op::Narrow { axis: 0, start: seq, len: seq };
            na1.inputs = vec![a2_id];
        }
        used[i] = true;
        used[j1] = true;
        used[j2] = true;
        batches += 1;
    }
    batches
}

// ── 7. Fused MoE Decode Kernels (m <= 8, NVFP4 & Q8_0, exact F32) ───────────

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeW13DecodeParams {
    x_off: u64,
    w_off: u64,
    idx_off: u64,
    sc_off: u64,
    gc_off: u64,
    uc_off: u64,
    out_off: u64,
    slab_bytes: u64,
    k_dim: u32,
    inter: u32,
    n_experts: u32,
    has_scale: u32,
    topk: u32,
    seq: u32,
}

#[derive(Debug)]
struct MoeW13DecodeKernel;

impl MoeW13DecodeKernel {
    fn grouped_seq(attrs: &[u8]) -> u32 {
        if attrs.len() >= 32 { read_u32(attrs, 7) } else { 0 }
    }
}

impl MetalGpuKernel for MoeW13DecodeKernel {
    fn name(&self) -> &str { NAME_MOE_W13_DECODE }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let is_q8 = read_u32(d.attrs, 5) != 0;
        let has_scale = read_u32(d.attrs, 4) != 0;
        let seq_grp = Self::grouped_seq(d.attrs);
        let p = match (seq_grp >= 2, is_q8) {
            (true, true) => &ps.moe_w13_grouped_q8,
            (true, false) => &ps.moe_w13_grouped_nvfp4,
            (false, true) => &ps.moe_w13_q8,
            (false, false) => &ps.moe_w13_nvfp4,
        };
        let (xb, xo) = d.resolve_off(d.inputs[0].0);
        let (wb, wo) = d.resolve_off(d.inputs[1].0);
        let (ib, io) = d.resolve_off(d.inputs[2].0);
        let (gcb, gco) = d.resolve_off(d.inputs[3].0);
        let (ucb, uco) = d.resolve_off(d.inputs[4].0);
        let (sb, so) = if has_scale { d.resolve_off(d.inputs[5].0) } else { (d.arena, 0) };
        let (ob, oo) = d.resolve_off(d.output.0);
        let k_dim = read_u32(d.attrs, 0);
        let inter = read_u32(d.attrs, 1);
        let ne = read_u32(d.attrs, 2);
        let topk = read_u32(d.attrs, 3);
        let rows = read_u32(d.attrs, 6);
        let slab_bytes = if is_q8 {
            ((k_dim as u64 / 32) * 34) * (inter as u64 * 2)
        } else {
            ((k_dim as u64 / 64) * 36) * (inter as u64 * 2)
        };
        let params = MoeW13DecodeParams {
            x_off: xo as u64, w_off: wo as u64, idx_off: io as u64, sc_off: so as u64,
            gc_off: gco as u64, uc_off: uco as u64, out_off: oo as u64, slab_bytes,
            k_dim, inter, n_experts: ne, has_scale: u32::from(has_scale), topk, seq: seq_grp,
        };
        d.encoder.set_compute_pipeline_state(p);
        for (i, b) in [xb, wb, ib, sb, gcb, ucb, ob].iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        d.encoder.set_bytes(7, std::mem::size_of::<MoeW13DecodeParams>() as u64, &params as *const _ as *const _);
        let grid = if seq_grp >= 2 {
            MTLSize { width: (inter as u64).div_ceil(4), height: (seq_grp * topk) as u64, depth: 1 }
        } else {
            MTLSize { width: (inter as u64).div_ceil(8) * (rows as u64), height: 1, depth: 1 }
        };
        d.encoder.dispatch_thread_groups(grid, MTLSize { width: 128, height: 1, depth: 1 });
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let is_q8 = read_u32(d.attrs, 5) != 0;
        let has_scale = read_u32(d.attrs, 4) != 0;
        let seq_grp = Self::grouped_seq(d.attrs);
        let p = match (seq_grp >= 2, is_q8) {
            (true, true) => &ps.moe_w13_grouped_q8_icb,
            (true, false) => &ps.moe_w13_grouped_nvfp4_icb,
            (false, true) => &ps.moe_w13_q8_icb,
            (false, false) => &ps.moe_w13_nvfp4_icb,
        };
        let (xb, xo) = icb_resolve(d, d.inputs[0].0);
        let (wb, wo) = icb_resolve(d, d.inputs[1].0);
        let (ib, io) = icb_resolve(d, d.inputs[2].0);
        let (gcb, gco) = icb_resolve(d, d.inputs[3].0);
        let (ucb, uco) = icb_resolve(d, d.inputs[4].0);
        let (sb, so) = if has_scale { icb_resolve(d, d.inputs[5].0) } else { (d.arena, 0) };
        let (ob, oo) = icb_resolve(d, d.output.0);
        let k_dim = read_u32(d.attrs, 0);
        let inter = read_u32(d.attrs, 1);
        let ne = read_u32(d.attrs, 2);
        let topk = read_u32(d.attrs, 3);
        let rows = read_u32(d.attrs, 6);
        let slab_bytes = if is_q8 {
            ((k_dim as u64 / 32) * 34) * (inter as u64 * 2)
        } else {
            ((k_dim as u64 / 64) * 36) * (inter as u64 * 2)
        };
        let params = MoeW13DecodeParams {
            x_off: xo as u64, w_off: wo as u64, idx_off: io as u64, sc_off: so as u64,
            gc_off: gco as u64, uc_off: uco as u64, out_off: oo as u64, slab_bytes,
            k_dim, inter, n_experts: ne, has_scale: u32::from(has_scale), topk, seq: seq_grp,
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        for (i, b) in [xb, wb, ib, sb, gcb, ucb, ob].iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        d.cmd.set_kernel_buffer(7, Some(d.constants), d.cb_off as u64);
        let grid = if seq_grp >= 2 {
            MTLSize { width: (inter as u64).div_ceil(4), height: (seq_grp * topk) as u64, depth: 1 }
        } else {
            MTLSize { width: (inter as u64).div_ceil(8) * (rows as u64), height: 1, depth: 1 }
        };
        d.cmd.concurrent_dispatch_threadgroups(grid, MTLSize { width: 128, height: 1, depth: 1 });
        Ok(true)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeW2DecodeParams {
    x_off: u64,
    w_off: u64,
    idx_off: u64,
    wts_off: u64,
    sc_off: u64,
    out_off: u64,
    slab_bytes: u64,
    k_dim: u32,
    n_dim: u32,
    n_experts: u32,
    topk: u32,
    has_scale: u32,
    seq: u32,
}

#[derive(Debug)]
struct MoeW2DecodeKernel;

impl MoeW2DecodeKernel {
    fn is_grouped(attrs: &[u8]) -> bool {
        attrs.len() >= 32 && read_u32(attrs, 7) != 0
    }
}

impl MetalGpuKernel for MoeW2DecodeKernel {
    fn name(&self) -> &str { NAME_MOE_W2_DECODE }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { false }
    fn io_pure_output_with_attrs(&self, attrs: &[u8]) -> bool {
        !Self::is_grouped(attrs)
    }
    fn icb_cmd_count(&self, attrs: &[u8]) -> u64 {
        if Self::is_grouped(attrs) { 2 } else { 1 }
    }
    fn icb_internal_barriers(&self, attrs: &[u8]) -> u64 {
        if Self::is_grouped(attrs) { 1 } else { 0 }
    }
    fn io_scratch_tag(&self, attrs: &[u8]) -> Option<u64> {
        if Self::is_grouped(attrs) { Some(14) } else { None }
    }
    fn icb_resources(&self) -> Vec<&'static crate::mtl::Buffer> {
        moe_w2_scratch().ok().into_iter().collect()
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let is_q8 = read_u32(d.attrs, 5) != 0;
        let has_scale = read_u32(d.attrs, 4) != 0;
        let grouped = Self::is_grouped(d.attrs);
        let (xb, xo) = d.resolve_off(d.inputs[0].0);
        let (wb, wo) = d.resolve_off(d.inputs[1].0);
        let (ib, io) = d.resolve_off(d.inputs[2].0);
        let (wtb, wto) = d.resolve_off(d.inputs[3].0);
        let (sb, so) = if has_scale { d.resolve_off(d.inputs[4].0) } else { (d.arena, 0) };
        let (ob, oo) = d.resolve_off(d.output.0);
        let k_dim = read_u32(d.attrs, 0);
        let n_dim = read_u32(d.attrs, 1);
        let ne = read_u32(d.attrs, 2);
        let topk = read_u32(d.attrs, 3);
        let seq = read_u32(d.attrs, 6);
        let slab_bytes = if is_q8 {
            ((k_dim as u64 / 32) * 34) * (n_dim as u64)
        } else {
            ((k_dim as u64 / 64) * 36) * (n_dim as u64)
        };
        let params = MoeW2DecodeParams {
            x_off: xo as u64, w_off: wo as u64, idx_off: io as u64, wts_off: wto as u64,
            sc_off: so as u64, out_off: oo as u64, slab_bytes,
            k_dim, n_dim, n_experts: ne, topk, has_scale: u32::from(has_scale), seq,
        };
        if grouped {
            let scr = moe_w2_scratch()?;
            let p1 = if is_q8 { &ps.moe_w2_grouped_q8 } else { &ps.moe_w2_grouped_nvfp4 };
            d.encoder.set_compute_pipeline_state(p1);
            for (i, b) in [xb, wb, ib, sb, scr].iter().enumerate() {
                d.encoder.set_buffer(i as u64, Some(*b), 0);
            }
            d.encoder.set_bytes(5, std::mem::size_of::<MoeW2DecodeParams>() as u64, &params as *const _ as *const _);
            d.encoder.dispatch_thread_groups(
                MTLSize { width: (n_dim as u64).div_ceil(8), height: (seq * topk) as u64, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            d.encoder.memory_barrier_buffers();
            d.encoder.set_compute_pipeline_state(&ps.moe_sum);
            d.encoder.set_buffer(0, Some(scr), 0);
            d.encoder.set_buffer(1, Some(wtb), 0);
            d.encoder.set_buffer(2, Some(ob), 0);
            d.encoder.set_bytes(3, std::mem::size_of::<MoeW2DecodeParams>() as u64, &params as *const _ as *const _);
            d.encoder.dispatch_threads(
                MTLSize { width: n_dim as u64, height: seq as u64, depth: 1 },
                MTLSize { width: (n_dim as u64).clamp(1, 64), height: (seq as u64).clamp(1, 4), depth: 1 },
            );
        } else {
            let p = if is_q8 { &ps.moe_w2_q8 } else { &ps.moe_w2_nvfp4 };
            d.encoder.set_compute_pipeline_state(p);
            for (i, b) in [xb, wb, ib, wtb, sb, ob].iter().enumerate() {
                d.encoder.set_buffer(i as u64, Some(*b), 0);
            }
            d.encoder.set_bytes(6, std::mem::size_of::<MoeW2DecodeParams>() as u64, &params as *const _ as *const _);
            d.encoder.dispatch_thread_groups(
                MTLSize { width: (n_dim as u64).div_ceil(2) * (seq as u64), height: 1, depth: 1 },
                MTLSize { width: 32, height: topk as u64, depth: 1 },
            );
        }
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let is_q8 = read_u32(d.attrs, 5) != 0;
        let has_scale = read_u32(d.attrs, 4) != 0;
        let grouped = Self::is_grouped(d.attrs);
        let (xb, xo) = icb_resolve(d, d.inputs[0].0);
        let (wb, wo) = icb_resolve(d, d.inputs[1].0);
        let (ib, io) = icb_resolve(d, d.inputs[2].0);
        let (wtb, wto) = icb_resolve(d, d.inputs[3].0);
        let (sb, so) = if has_scale { icb_resolve(d, d.inputs[4].0) } else { (d.arena, 0) };
        let (ob, oo) = icb_resolve(d, d.output.0);
        let k_dim = read_u32(d.attrs, 0);
        let n_dim = read_u32(d.attrs, 1);
        let ne = read_u32(d.attrs, 2);
        let topk = read_u32(d.attrs, 3);
        let seq = read_u32(d.attrs, 6);
        let slab_bytes = if is_q8 {
            ((k_dim as u64 / 32) * 34) * (n_dim as u64)
        } else {
            ((k_dim as u64 / 64) * 36) * (n_dim as u64)
        };
        let params = MoeW2DecodeParams {
            x_off: xo as u64, w_off: wo as u64, idx_off: io as u64, wts_off: wto as u64,
            sc_off: so as u64, out_off: oo as u64, slab_bytes,
            k_dim, n_dim, n_experts: ne, topk, has_scale: u32::from(has_scale), seq,
        };
        if grouped {
            let scr = moe_w2_scratch()?;
            let p1 = if is_q8 { &ps.moe_w2_grouped_q8_icb } else { &ps.moe_w2_grouped_nvfp4_icb };
            write_constants(d, &params);
            d.cmd.set_compute_pipeline_state(p1);
            for (i, b) in [xb, wb, ib, sb, scr].iter().enumerate() {
                d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
            }
            d.cmd.set_kernel_buffer(5, Some(d.constants), d.cb_off as u64);
            d.cmd.concurrent_dispatch_threadgroups(
                MTLSize { width: (n_dim as u64).div_ceil(8), height: (seq * topk) as u64, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            let (c1, cb1) = d.cmd_at(1);
            c1.set_barrier();
            write_constants_at(d, cb1, &params);
            c1.set_compute_pipeline_state(&ps.moe_sum_icb);
            c1.set_kernel_buffer(0, Some(scr), 0);
            c1.set_kernel_buffer(1, Some(wtb), 0);
            c1.set_kernel_buffer(2, Some(ob), 0);
            c1.set_kernel_buffer(3, Some(d.constants), cb1 as u64);
            c1.concurrent_dispatch_threads(
                MTLSize { width: n_dim as u64, height: seq as u64, depth: 1 },
                MTLSize { width: (n_dim as u64).clamp(1, 64), height: (seq as u64).clamp(1, 4), depth: 1 },
            );
            d.resources.borrow_mut().push(scr);
        } else {
            let p = if is_q8 { &ps.moe_w2_q8_icb } else { &ps.moe_w2_nvfp4_icb };
            write_constants(d, &params);
            d.cmd.set_compute_pipeline_state(p);
            for (i, b) in [xb, wb, ib, wtb, sb, ob].iter().enumerate() {
                d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
            }
            d.cmd.set_kernel_buffer(6, Some(d.constants), d.cb_off as u64);
            d.cmd.concurrent_dispatch_threadgroups(
                MTLSize { width: (n_dim as u64).div_ceil(2) * (seq as u64), height: 1, depth: 1 },
                MTLSize { width: 32, height: topk as u64, depth: 1 },
            );
        }
        Ok(true)
    }
}

pub(crate) fn fuse_moe_decode(thunks: &mut [Thunk], values: &SlotValues) {
    if rlx_ir::env::var("RLX_METAL_FUSE_DECODE").as_deref() == Some("0") {
        return;
    }
    ensure_registered();
    let has_grouped_route = |thunks: &[Thunk], up_to: usize, eidx_off: usize, expect_seq: u32, expect_topk: u32| -> bool {
        (2..=8).contains(&expect_seq)
            && expect_topk <= 16
            && (0..up_to).any(|j| {
                if let Thunk::CustomGpuOp { kernel, output, attrs, .. } = &thunks[j] {
                    (kernel.name() == NAME_MOE_ROUTE || kernel.name() == NAME_MOE_ROUTE_MM)
                        && output.0 == eidx_off
                        && attrs.len() >= 12
                        && read_u32(attrs, 0) == expect_seq
                        && read_u32(attrs, 1) <= 256
                        && read_u32(attrs, 2) == expect_topk
                } else {
                    false
                }
            })
    };
    let len = thunks.len();
    // Pass 1: [Concat(Tile)] -> DequantGroupedMatMulGguf(w13) -> rlx.metal.moe_swiglu
    for i in 0..len {
        let Thunk::DequantGroupedMatMulGguf {
            input: w13_in,
            w_q: w13_w,
            expert_idx: w13_eidx,
            dst: w13_dst,
            m,
            k_dim,
            n: w13_n,
            num_experts,
            scheme,
            scale: w13_scale,
        } = thunks[i]
        else {
            continue;
        };
        if !w13_n.is_multiple_of(2) || m == 0 || m > 64 { continue; }
        let is_q8 = match scheme {
            QuantScheme::GgufQ8_0 if k_dim.is_multiple_of(32) => 1u32,
            QuantScheme::GgufNVFP4 if k_dim.is_multiple_of(64) => 0u32,
            _ => continue,
        };
        let inter = w13_n / 2;
        let Some(sw_idx) = (i + 1..len).find(|&j| !matches!(thunks[j], Thunk::Nop)) else { continue };
        let Some((gc_off, uc_off, s13_in, sw_out)) = (match &thunks[sw_idx] {
            Thunk::CustomGpuOp { kernel, inputs, output, attrs }
                if kernel.name() == NAME_MOE_SWIGLU
                    && inputs.len() >= 3
                    && inputs[0].0 == w13_dst
                    && read_u32(attrs, 0) == m
                    && read_u32(attrs, 1) == inter =>
            {
                let sc = if inputs.len() >= 4 && read_u32(attrs, 4) != 0 {
                    Some(inputs[3].0)
                } else {
                    None
                };
                Some((inputs[1].0, inputs[2].0, sc, output.0))
            }
            _ => None,
        }) else { continue };
        if !values.dead(thunks, i, w13_dst, &[sw_idx], sw_idx) { continue; }

        let mut direct_in = w13_in;
        let mut topk = 1u32;
        let mut seq = m;
        let mut concat_idx: Option<usize> = None;
        if let Some(ci) = (0..i).rev().find(|&j| !matches!(thunks[j], Thunk::Nop)) {
            if let Thunk::Concat { dst: c_dst, outer, dst_axis, inner, inputs: ref c_inputs, .. } = thunks[ci]
                && c_dst == w13_in
                && dst_axis > 1
                && outer.saturating_mul(dst_axis) == m
                && inner == k_dim
                && c_inputs.len() == dst_axis as usize
                && c_inputs.iter().all(|&(o, ax)| o == c_inputs[0].0 && ax == 1)
            {
                let x_src = c_inputs[0].0;
                if values.dead(thunks, ci, c_dst, &[i], i)
                    && values.unwritten(thunks, ci + 1..i, &[], x_src, outer as usize * inner as usize * 4)
                {
                    concat_idx = Some(ci);
                    direct_in = x_src;
                    topk = dst_axis;
                    seq = outer;
                }
            } else if let Thunk::Transpose { src: t_src, dst: t_dst, total, ref out_dims, ref in_strides, half } = thunks[ci]
                && !half
                && t_dst == w13_in
                && total == m * k_dim
                && (out_dims.len() == 2 || out_dims.len() == 3)
            {
                let broadcast_info = if out_dims.len() == 2 {
                    (out_dims[1] == k_dim && out_dims[0] == m && m > 1 && in_strides.as_slice() == [0, 1])
                        .then_some((1u32, m))
                } else {
                    (out_dims[2] == k_dim
                        && out_dims[1] > 1
                        && out_dims[0].saturating_mul(out_dims[1]) == m
                        && in_strides[2] == 1
                        && in_strides[1] == 0
                        && (in_strides[0] == k_dim || (out_dims[0] == 1 && in_strides[0] == 0)))
                        .then_some((out_dims[0], out_dims[1]))
                };
                if let Some((outer, dst_axis)) = broadcast_info
                    && values.dead(thunks, ci, t_dst, &[i], i)
                    && values.unwritten(thunks, ci + 1..i, &[], t_src, outer as usize * k_dim as usize * 4)
                {
                    concat_idx = Some(ci);
                    direct_in = t_src;
                    topk = dst_axis;
                    seq = outer;
                }
            }
        }
        if seq > 8 { continue; }
        let sc_opt = s13_in.or(w13_scale);
        let slab = if is_q8 != 0 {
            (k_dim as usize / 32) * 34 * (w13_n as usize)
        } else {
            (k_dim as usize / 64) * 36 * (w13_n as usize)
        };
        let mut inputs = vec![
            (direct_in, seq * k_dim, Shape::new(&[seq as usize, k_dim as usize], DType::F32)),
            (w13_w, num_experts * (slab as u32), Shape::new(&[(num_experts as usize) * slab], DType::U8)),
            (w13_eidx, m, Shape::new(&[m as usize], DType::U32)),
            (gc_off, 1, Shape::new(&[1], DType::F32)),
            (uc_off, 1, Shape::new(&[1], DType::F32)),
        ];
        let has_scale = if let Some(s) = sc_opt {
            inputs.push((s, num_experts, Shape::new(&[num_experts as usize], DType::F32)));
            1u32
        } else {
            0u32
        };
        let seq_grp = if has_grouped_route(thunks, i, w13_eidx, seq, topk) { seq } else { 0 };
        let mut attrs = Vec::with_capacity(32);
        for v in [k_dim, inter, num_experts, topk, has_scale, is_q8, m, seq_grp] {
            attrs.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(ci) = concat_idx {
            thunks[ci] = Thunk::Nop;
        }
        thunks[i] = Thunk::Nop;
        thunks[sw_idx] = Thunk::CustomGpuOp {
            kernel: Arc::new(MoeW13DecodeKernel),
            inputs,
            output: (sw_out, m * inter, Shape::new(&[m as usize, inter as usize], DType::F32)),
            attrs,
        };
    }

    // Pass 2: DequantGroupedMatMulGguf(w2) -> rlx.metal.moe_w2_reduce (seq <= 8, topk <= 16)
    for i in 0..len {
        let Thunk::DequantGroupedMatMulGguf {
            input: w2_in,
            w_q: w2_w,
            expert_idx: w2_eidx,
            dst: w2_dst,
            m,
            k_dim,
            n: w2_n,
            num_experts,
            scheme,
            scale: w2_scale,
        } = thunks[i]
        else {
            continue;
        };
        let is_q8 = match scheme {
            QuantScheme::GgufQ8_0 if k_dim.is_multiple_of(32) => 1u32,
            QuantScheme::GgufNVFP4 if k_dim.is_multiple_of(64) => 0u32,
            _ => continue,
        };
        let Some(red_idx) = (i + 1..len).find(|&j| !matches!(thunks[j], Thunk::Nop)) else { continue };
        let Some((seq, topk, wts_off, s2_in, red_out)) = (match &thunks[red_idx] {
            Thunk::CustomGpuOp { kernel, inputs, output, attrs }
                if kernel.name() == NAME_MOE_W2_REDUCE
                    && inputs.len() >= 2
                    && inputs[0].0 == w2_dst
                    && read_u32(attrs, 2) == w2_n =>
            {
                let seq = read_u32(attrs, 0);
                let topk = read_u32(attrs, 1);
                if seq == 0 || seq > 8 || topk == 0 || topk > 16 || seq * topk != m {
                    None
                } else {
                    let sc = if inputs.len() >= 3 && read_u32(attrs, 3) != 0 {
                        Some(inputs[2].0)
                    } else {
                        None
                    };
                    Some((seq, topk, inputs[1].0, sc, output.0))
                }
            }
            _ => None,
        }) else { continue };
        if !values.dead(thunks, i, w2_dst, &[red_idx], red_idx) { continue; }

        let sc_opt = s2_in.or(w2_scale);
        let slab = if is_q8 != 0 {
            (k_dim as usize / 32) * 34 * (w2_n as usize)
        } else {
            (k_dim as usize / 64) * 36 * (w2_n as usize)
        };
        let mut inputs = vec![
            (w2_in, m * k_dim, Shape::new(&[m as usize, k_dim as usize], DType::F32)),
            (w2_w, num_experts * (slab as u32), Shape::new(&[(num_experts as usize) * slab], DType::U8)),
            (w2_eidx, m, Shape::new(&[m as usize], DType::U32)),
            (wts_off, m, Shape::new(&[m as usize], DType::F32)),
        ];
        let has_scale = if let Some(s) = sc_opt {
            inputs.push((s, num_experts, Shape::new(&[num_experts as usize], DType::F32)));
            1u32
        } else {
            0u32
        };
        let grp_w2 = if w2_n <= 8192
            && wts_off == w2_eidx + (seq as usize) * (topk as usize) * 4
            && has_grouped_route(thunks, i, w2_eidx, seq, topk)
        {
            1u32
        } else {
            0u32
        };
        let mut attrs = Vec::with_capacity(32);
        for v in [k_dim, w2_n, num_experts, topk, has_scale, is_q8, seq, grp_w2] {
            attrs.extend_from_slice(&v.to_le_bytes());
        }
        thunks[i] = Thunk::Nop;
        thunks[red_idx] = Thunk::CustomGpuOp {
            kernel: Arc::new(MoeW2DecodeKernel),
            inputs,
            output: (red_out, seq * w2_n, Shape::new(&[seq as usize, w2_n as usize], DType::F32)),
            attrs,
        };
    }
}

// ── 8. Fast Row-wise Wnorm & Wnorm-x3 ───────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct WnormParams {
    x_off: u64,
    g_off: u64,
    b_off: u64,
    out_off: u64,
    r: u32,
    c: u32,
    eps: f32,
    has_bias: u32,
}

#[derive(Debug)]
struct WnormKernel;

impl MetalGpuKernel for WnormKernel {
    fn name(&self) -> &str { NAME_WNORM }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.wnorm;
        let has_bias = d.inputs.len() >= 3;
        let (xb, xo) = d.resolve_off(d.inputs[0].0);
        let (gb, go) = d.resolve_off(d.inputs[1].0);
        let (bb, bo) = if has_bias { d.resolve_off(d.inputs[2].0) } else { (gb, go) };
        let (ob, oo) = d.resolve_off(d.output.0);
        let params = WnormParams {
            x_off: xo as u64, g_off: go as u64, b_off: bo as u64, out_off: oo as u64,
            r: read_u32(d.attrs, 0), c: read_u32(d.attrs, 1), eps: read_f32(d.attrs, 2),
            has_bias: u32::from(has_bias),
        };
        d.encoder.set_compute_pipeline_state(p);
        for (i, b) in [xb, gb, bb, ob].iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        d.encoder.set_bytes(4, std::mem::size_of::<WnormParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: params.r as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let p = &pipes()?.wnorm_icb;
        let has_bias = d.inputs.len() >= 3;
        let (xb, xo) = icb_resolve(d, d.inputs[0].0);
        let (gb, go) = icb_resolve(d, d.inputs[1].0);
        let (bb, bo) = if has_bias { icb_resolve(d, d.inputs[2].0) } else { (gb, go) };
        let (ob, oo) = icb_resolve(d, d.output.0);
        let params = WnormParams {
            x_off: xo as u64, g_off: go as u64, b_off: bo as u64, out_off: oo as u64,
            r: read_u32(d.attrs, 0), c: read_u32(d.attrs, 1), eps: read_f32(d.attrs, 2),
            has_bias: u32::from(has_bias),
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        for (i, b) in [xb, gb, bb, ob].iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        d.cmd.set_kernel_buffer(4, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: params.r as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WnormX3Params {
    x_offs: [u64; 3],
    g_offs: [u64; 3],
    b_offs: [u64; 3],
    out_off: u64,
    r: u32,
    c: u32,
    eps: f32,
    has_bias_mask: u32,
}

#[derive(Debug)]
struct WnormX3Kernel;

impl MetalGpuKernel for WnormX3Kernel {
    fn name(&self) -> &str { NAME_WNORM_X3 }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.wnorm_x3;
        let mut x_offs = [0u64; 3];
        let mut g_offs = [0u64; 3];
        let mut b_offs = [0u64; 3];
        let mut bufs = [d.arena; 10];
        for j in 0..3 {
            let (xb, xo) = d.resolve_off(d.inputs[j * 3].0);
            let (gb, go) = d.resolve_off(d.inputs[j * 3 + 1].0);
            let (bb, bo) = d.resolve_off(d.inputs[j * 3 + 2].0);
            x_offs[j] = xo as u64;
            g_offs[j] = go as u64;
            b_offs[j] = bo as u64;
            bufs[j * 3] = xb;
            bufs[j * 3 + 1] = gb;
            bufs[j * 3 + 2] = bb;
        }
        let (ob, oo) = d.resolve_off(d.output.0);
        bufs[9] = ob;
        let has_bias_mask = if d.attrs.len() >= 16 { read_u32(d.attrs, 3) } else { 7 };
        let params = WnormX3Params {
            x_offs, g_offs, b_offs, out_off: oo as u64,
            r: read_u32(d.attrs, 0), c: read_u32(d.attrs, 1), eps: read_f32(d.attrs, 2), has_bias_mask,
        };
        d.encoder.set_compute_pipeline_state(p);
        for (i, b) in bufs.iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        d.encoder.set_bytes(10, std::mem::size_of::<WnormX3Params>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: params.r as u64, height: 3, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let p = &pipes()?.wnorm_x3_icb;
        let mut x_offs = [0u64; 3];
        let mut g_offs = [0u64; 3];
        let mut b_offs = [0u64; 3];
        let mut bufs = [d.arena; 10];
        for j in 0..3 {
            let (xb, xo) = icb_resolve(d, d.inputs[j * 3].0);
            let (gb, go) = icb_resolve(d, d.inputs[j * 3 + 1].0);
            let (bb, bo) = icb_resolve(d, d.inputs[j * 3 + 2].0);
            x_offs[j] = xo as u64;
            g_offs[j] = go as u64;
            b_offs[j] = bo as u64;
            bufs[j * 3] = xb;
            bufs[j * 3 + 1] = gb;
            bufs[j * 3 + 2] = bb;
        }
        let (ob, oo) = icb_resolve(d, d.output.0);
        bufs[9] = ob;
        let has_bias_mask = if d.attrs.len() >= 16 { read_u32(d.attrs, 3) } else { 7 };
        let params = WnormX3Params {
            x_offs, g_offs, b_offs, out_off: oo as u64,
            r: read_u32(d.attrs, 0), c: read_u32(d.attrs, 1), eps: read_f32(d.attrs, 2), has_bias_mask,
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        for (i, b) in bufs.iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        d.cmd.set_kernel_buffer(10, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: params.r as u64, height: 3, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

fn rewrite_wnorm(g: &mut Graph) -> usize {
    let live = live_mask(g);
    let mut hits = Vec::new();
    for node in g.nodes() {
        if !live[node.id.0 as usize] { continue; }
        let Op::RmsNorm { eps, .. } = node.op else { continue };
        if node.inputs.len() != 2 && node.inputs.len() != 3 { continue; }
        let Some(dims) = static_dims(&node.shape) else { continue };
        if dims.len() < 2 { continue; }
        let c = *dims.last().unwrap();
        let r: usize = dims[..dims.len() - 1].iter().product();
        if r == 0 || c == 0 || !c.is_multiple_of(4) || c > 3072 { continue; }
        if static_dims(&g.node(node.inputs[0]).shape).as_deref() != Some(dims.as_slice()) { continue; }
        if static_dims(&g.node(node.inputs[1]).shape).as_deref() != Some(&[c]) { continue; }
        if node.inputs.len() == 3 && static_dims(&g.node(node.inputs[2]).shape).as_deref() != Some(&[c]) {
            continue;
        }
        let mut attrs = Vec::with_capacity(12);
        attrs.extend_from_slice(&(r as u32).to_le_bytes());
        attrs.extend_from_slice(&(c as u32).to_le_bytes());
        attrs.extend_from_slice(&eps.to_bits().to_le_bytes());
        hits.push((node.id, node.inputs.len() as u32, attrs));
    }
    if hits.is_empty() { return 0; }
    ensure_registered();
    let count = hits.len();
    for (nid, num_inputs, attrs) in hits {
        let nd = &mut g.nodes_mut()[nid.0 as usize];
        nd.op = Op::Custom { name: NAME_WNORM.into(), num_inputs, attrs };
    }
    count
}

fn fuse_wnorm_x3(g: &mut Graph) -> usize {
    let cons = build_consumers(g);
    let outs: HashSet<NodeId> = g.outputs.iter().copied().collect();
    let mut wns: Vec<(NodeId, u32, u32, f32, Vec<NodeId>, Vec<usize>, bool)> = Vec::new();
    for node in g.nodes() {
        if let Op::Custom { name, attrs, .. } = &node.op
            && name == NAME_WNORM
            && (node.inputs.len() == 2 || node.inputs.len() == 3)
            && let Some(dims) = static_dims(&node.shape)
        {
            let r = read_u32(attrs, 0);
            let c = read_u32(attrs, 1);
            let eps = read_f32(attrs, 2);
            if r > 0 && r <= 8 && dims.len() == 2 && dims == [r as usize, c as usize] {
                wns.push((node.id, r, c, eps, node.inputs.clone(), dims, node.inputs.len() == 3));
            }
        }
    }
    let mut used = vec![false; wns.len()];
    let mut touched: HashSet<NodeId> = HashSet::new();
    let mut batches = 0usize;
    for i in 0..wns.len() {
        if used[i] { continue; }
        let (id0, r0, c0, e0, ref in0, ref d0, hb0) = wns[i];
        if outs.contains(&id0) || touched.contains(&id0) || in0.iter().any(|x| touched.contains(x)) {
            continue;
        }
        let mut found = [0usize; 2];
        let mut nf = 0usize;
        let max_j = (i + 12).min(wns.len());
        for j in i + 1..max_j {
            if used[j] { continue; }
            let (id_j, r1, c1, e1, ref in1, _, _) = wns[j];
            if id_j.0 - id0.0 > 24 { break; }
            if outs.contains(&id_j) || touched.contains(&id_j) || in1.iter().any(|x| touched.contains(x)) {
                continue;
            }
            if r0 == r1 && c0 == c1 && (e0 - e1).abs() <= 1e-9
                && in1.iter().all(|x| x.0 < id_j.0)
                && !has_path_bounded(&cons, id0, &[id_j], id_j.0)
            {
                if nf == 1 && has_path_bounded(&cons, wns[found[0]].0, &[id_j], id_j.0) {
                    continue;
                }
                found[nf] = j;
                nf += 1;
                if nf == 2 { break; }
            }
        }
        if nf < 2 { continue; }
        let (j1, j2) = (found[0], found[1]);
        let (id1, _, _, _, ref in1, _, hb1) = wns[j1];
        let (id2, _, _, _, ref in2, _, hb2) = wns[j2];
        if !in0.iter().all(|x| x.0 < id2.0) || !in1.iter().all(|x| x.0 < id2.0) || !in2.iter().all(|x| x.0 < id2.0) {
            continue;
        }
        let ru = r0 as usize;
        let cu = c0 as usize;
        let mut inputs = Vec::with_capacity(9);
        for inp in [in0, in1, in2] {
            inputs.push(inp[0]);
            inputs.push(inp[1]);
            inputs.push(if inp.len() >= 3 { inp[2] } else { inp[1] });
        }
        let hb_mask = u32::from(hb0) | (u32::from(hb1) << 1) | (u32::from(hb2) << 2);
        let mut attrs = Vec::with_capacity(16);
        attrs.extend_from_slice(&r0.to_le_bytes());
        attrs.extend_from_slice(&c0.to_le_bytes());
        attrs.extend_from_slice(&e0.to_bits().to_le_bytes());
        attrs.extend_from_slice(&hb_mask.to_le_bytes());
        let d0_clone = d0.clone();
        {
            let nodes = g.nodes_mut();
            {
                let nd2 = &mut nodes[id2.0 as usize];
                nd2.op = Op::Custom { name: NAME_WNORM_X3.into(), num_inputs: 9, attrs };
                nd2.inputs = inputs;
                nd2.shape = Shape::new(&[3 * ru, cu], DType::F32);
            }
            {
                let nd0 = &mut nodes[id0.0 as usize];
                nd0.op = Op::Narrow { axis: 0, start: 0, len: ru };
                nd0.inputs = vec![id2];
                nd0.shape = Shape::new(&d0_clone, DType::F32);
            }
            {
                let nd1 = &mut nodes[id1.0 as usize];
                nd1.op = Op::Narrow { axis: 0, start: ru, len: ru };
                nd1.inputs = vec![id2];
                nd1.shape = Shape::new(&d0_clone, DType::F32);
            }
        }
        let n2 = make_narrow0(g, id2, 2 * ru, ru, &[ru, cu]);
        replace_uses_outside(g, id2, n2, &[n2, id0, id1]);
        used[i] = true;
        used[j1] = true;
        used[j2] = true;
        touched.insert(id0);
        touched.insert(id1);
        touched.insert(id2);
        batches += 1;
    }
    batches
}

// ── 9. Scale+L2Clip x2 (Q + R + optional *tau) ──────────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct ScaleClipX2Params {
    q_off: u64,
    qs_off: u64,
    r_off: u64,
    rs_off: u64,
    tau_off: u64,
    out_off: u64,
    seq: u32,
    heads: u32,
    hd_q: u32,
    hd_r: u32,
    thr_q: f32,
    thr_r: f32,
    eps_q: f32,
    eps_r: f32,
    has_tau: u32,
    _pad: u32,
}

#[derive(Debug)]
struct ScaleL2ClipX2Kernel;

impl MetalGpuKernel for ScaleL2ClipX2Kernel {
    fn name(&self) -> &str { NAME_SCALE_L2_CLIP_X2 }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.scale_l2_clip_x2;
        let has_tau = read_u32(d.attrs, 8) != 0;
        let (qb, qo) = d.resolve_off(d.inputs[0].0);
        let (qsb, qso) = d.resolve_off(d.inputs[1].0);
        let (rb, ro) = d.resolve_off(d.inputs[2].0);
        let (rsb, rso) = d.resolve_off(d.inputs[3].0);
        let (tb, to) = if has_tau { d.resolve_off(d.inputs[4].0) } else { (d.arena, 0) };
        let (ob, oo) = d.resolve_off(d.output.0);
        let params = ScaleClipX2Params {
            q_off: qo as u64, qs_off: qso as u64, r_off: ro as u64, rs_off: rso as u64,
            tau_off: to as u64, out_off: oo as u64,
            seq: read_u32(d.attrs, 0), heads: read_u32(d.attrs, 1),
            hd_q: read_u32(d.attrs, 2), hd_r: read_u32(d.attrs, 3),
            thr_q: read_f32(d.attrs, 4), thr_r: read_f32(d.attrs, 5),
            eps_q: read_f32(d.attrs, 6), eps_r: read_f32(d.attrs, 7),
            has_tau: u32::from(has_tau), _pad: 0,
        };
        d.encoder.set_compute_pipeline_state(p);
        for (i, b) in [qb, qsb, rb, rsb, tb, ob].iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        d.encoder.set_bytes(6, std::mem::size_of::<ScaleClipX2Params>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: 2 * params.heads as u64, height: params.seq as u64, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let p = &pipes()?.scale_l2_clip_x2_icb;
        let has_tau = read_u32(d.attrs, 8) != 0;
        let (qb, qo) = icb_resolve(d, d.inputs[0].0);
        let (qsb, qso) = icb_resolve(d, d.inputs[1].0);
        let (rb, ro) = icb_resolve(d, d.inputs[2].0);
        let (rsb, rso) = icb_resolve(d, d.inputs[3].0);
        let (tb, to) = if has_tau { icb_resolve(d, d.inputs[4].0) } else { (d.arena, 0) };
        let (ob, oo) = icb_resolve(d, d.output.0);
        let params = ScaleClipX2Params {
            q_off: qo as u64, qs_off: qso as u64, r_off: ro as u64, rs_off: rso as u64,
            tau_off: to as u64, out_off: oo as u64,
            seq: read_u32(d.attrs, 0), heads: read_u32(d.attrs, 1),
            hd_q: read_u32(d.attrs, 2), hd_r: read_u32(d.attrs, 3),
            thr_q: read_f32(d.attrs, 4), thr_r: read_f32(d.attrs, 5),
            eps_q: read_f32(d.attrs, 6), eps_r: read_f32(d.attrs, 7),
            has_tau: u32::from(has_tau), _pad: 0,
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        for (i, b) in [qb, qsb, rb, rsb, tb, ob].iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        d.cmd.set_kernel_buffer(6, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: 2 * params.heads as u64, height: params.seq as u64, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

fn rewrite_scale_l2_clip_x2(g: &mut Graph) -> usize {
    let cons = build_consumers(g);
    let outs: HashSet<NodeId> = g.outputs.iter().copied().collect();
    #[derive(Clone)]
    struct ClipInfo {
        nid: NodeId,
        eff_out: NodeId,
        tau_id: Option<NodeId>,
        t: usize,
        h: usize,
        hd: usize,
        thr: f32,
        eps: f32,
        x_id: NodeId,
        s_id: NodeId,
    }
    let mut clips: Vec<ClipInfo> = Vec::new();
    for node in g.nodes() {
        let Op::Custom { name, attrs, .. } = &node.op else { continue };
        if name != NAME_L2_CLIP || node.inputs.len() != 2 || read_u32(attrs, 5) != 2 { continue; }
        let Some(dims) = static_dims(&node.shape) else { continue };
        if dims.len() != 3 { continue; }
        let (t, h, hd) = (dims[0], dims[1], dims[2]);
        if t == 0 || h == 0 || hd == 0 || !hd.is_multiple_of(4) || hd > 128 { continue; }
        let thr = read_f32(attrs, 2);
        let eps = read_f32(attrs, 3);
        let mut eff_out = node.id;
        let mut tau_id = None;
        if !outs.contains(&node.id)
            && cons[node.id.0 as usize].len() == 1
            && let cid = cons[node.id.0 as usize][0]
            && let Some((ma, mb)) = bin_pair(g, cid, BinaryOp::Mul)
            && static_dims(&g.node(cid).shape).as_deref() == Some(&[t, h, hd])
        {
            let other = if ma == node.id { mb } else if mb == node.id { ma } else { continue };
            let mut root = unwrap_expand(g, other);
            if matches!(g.node(root).op, Op::Reshape { .. }) && g.node(root).inputs.len() == 1 {
                root = g.node(root).inputs[0];
            }
            if let Some(td) = static_dims(&g.node(root).shape)
                && (td == [t, 1] || td == [t, 1, 1] || td == [t])
            {
                eff_out = cid;
                tau_id = Some(root);
            }
        }
        clips.push(ClipInfo {
            nid: node.id,
            eff_out,
            tau_id,
            t,
            h,
            hd,
            thr,
            eps,
            x_id: node.inputs[0],
            s_id: node.inputs[1],
        });
    }
    let mut hits = 0usize;
    let mut i = 0usize;
    while i + 1 < clips.len() {
        let q = clips[i].clone();
        let r = clips[i + 1].clone();
        if q.t == r.t && q.h == r.h && q.tau_id == r.tau_id
            && q.x_id.0 < r.nid.0 && q.s_id.0 < r.nid.0
            && r.x_id.0 < r.nid.0 && r.s_id.0 < r.nid.0
            && r.tau_id.is_none_or(|ti| ti.0 < r.nid.0)
            && r.x_id != q.nid && r.s_id != q.nid && r.x_id != q.eff_out && r.s_id != q.eff_out
            && ((q.eff_out == q.nid && r.eff_out == r.nid)
                || (q.tau_id.is_some() && q.eff_out != q.nid && r.eff_out != r.nid))
        {
            let total_q = q.t * q.h * q.hd;
            let total_r = r.t * r.h * r.hd;
            let mut inputs = vec![q.x_id, q.s_id, r.x_id, r.s_id];
            let has_tau = if let Some(ti) = q.tau_id {
                inputs.push(ti);
                1u32
            } else {
                0u32
            };
            let mut attrs = Vec::with_capacity(36);
            for v in [
                q.t as u32,
                q.h as u32,
                q.hd as u32,
                r.hd as u32,
                q.thr.to_bits(),
                r.thr.to_bits(),
                q.eps.to_bits(),
                r.eps.to_bits(),
                has_tau,
            ] {
                attrs.extend_from_slice(&v.to_le_bytes());
            }
            let anchor = r.nid;
            {
                let nd_a = &mut g.nodes_mut()[anchor.0 as usize];
                nd_a.op = Op::Custom { name: NAME_SCALE_L2_CLIP_X2.into(), num_inputs: inputs.len() as u32, attrs };
                nd_a.inputs = inputs;
                nd_a.shape = Shape::new(&[total_q + total_r], DType::F32);
            }
            let qn = make_narrow0(g, anchor, 0, total_q, &[total_q]);
            let qr = make_reshape(g, qn, &[q.t, q.h, q.hd]);
            let rn = make_narrow0(g, anchor, total_q, total_r, &[total_r]);
            let rr = make_reshape(g, rn, &[r.t, r.h, r.hd]);
            let excl = [anchor, qn, qr, rn, rr];
            replace_uses_outside(g, q.eff_out, qr, &excl);
            replace_uses_outside(g, r.eff_out, rr, &excl);
            hits += 1;
            i += 2;
            continue;
        }
        i += 1;
    }
    hits
}

// ── 10. KV Conv + Norm (K: sconv->l2_clip, V: sconv->rms_norm) ──────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct KvConvNormParams {
    kx_off: u64,
    kw_off: u64,
    kst_off: u64,
    kdyn_off: u64,
    vx_off: u64,
    vw_off: u64,
    vst_off: u64,
    vdyn_off: u64,
    vg_off: u64,
    vb_off: u64,
    tail_off: u64,
    out_off: u64,
    seq: u32,
    kv_dim: u32,
    kv_heads: u32,
    has_dyn: u32,
    k_scale: f32,
    k_thr: f32,
    k_eps: f32,
    v_scale: f32,
    v_eps: f32,
    v_gb_full: u32,
}

#[derive(Debug)]
struct KvConvNormKernel;

impl MetalGpuKernel for KvConvNormKernel {
    fn name(&self) -> &str { NAME_KV_CONV_NORM }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.kv_conv_norm;
        let has_dyn = read_u32(d.attrs, 3) != 0;
        let (kxb, kxo) = d.resolve_off(d.inputs[0].0);
        let (kwb, kwo) = d.resolve_off(d.inputs[1].0);
        let (ksb, kso) = d.resolve_off(d.inputs[2].0);
        let (vxb, vxo) = d.resolve_off(d.inputs[3].0);
        let (vwb, vwo) = d.resolve_off(d.inputs[4].0);
        let (vsb, vso) = d.resolve_off(d.inputs[5].0);
        let (vgb, vgo) = d.resolve_off(d.inputs[6].0);
        let (vbb, vbo) = d.resolve_off(d.inputs[7].0);
        let (tb, to) = d.resolve_off(d.inputs[8].0);
        let (kdb, kdo) = if has_dyn { d.resolve_off(d.inputs[9].0) } else { (d.arena, 0) };
        let (vdb, vdo) = if has_dyn { d.resolve_off(d.inputs[10].0) } else { (d.arena, 0) };
        let (ob, oo) = d.resolve_off(d.output.0);
        let params = KvConvNormParams {
            kx_off: kxo as u64, kw_off: kwo as u64, kst_off: kso as u64, kdyn_off: kdo as u64,
            vx_off: vxo as u64, vw_off: vwo as u64, vst_off: vso as u64, vdyn_off: vdo as u64,
            vg_off: vgo as u64, vb_off: vbo as u64, tail_off: to as u64, out_off: oo as u64,
            seq: read_u32(d.attrs, 0), kv_dim: read_u32(d.attrs, 1),
            kv_heads: read_u32(d.attrs, 2), has_dyn: u32::from(has_dyn),
            k_scale: read_f32(d.attrs, 4), k_thr: read_f32(d.attrs, 5), k_eps: read_f32(d.attrs, 6),
            v_scale: read_f32(d.attrs, 7), v_eps: read_f32(d.attrs, 8), v_gb_full: read_u32(d.attrs, 9),
        };
        d.encoder.set_compute_pipeline_state(p);
        for (i, b) in [kxb, kwb, ksb, kdb, vxb, vwb, vsb, vdb, vgb, vbb, tb, ob].iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        d.encoder.set_bytes(12, std::mem::size_of::<KvConvNormParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: 2 * params.kv_heads as u64, height: params.seq as u64, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let p = &pipes()?.kv_conv_norm_icb;
        let has_dyn = read_u32(d.attrs, 3) != 0;
        let (kxb, kxo) = icb_resolve(d, d.inputs[0].0);
        let (kwb, kwo) = icb_resolve(d, d.inputs[1].0);
        let (ksb, kso) = icb_resolve(d, d.inputs[2].0);
        let (vxb, vxo) = icb_resolve(d, d.inputs[3].0);
        let (vwb, vwo) = icb_resolve(d, d.inputs[4].0);
        let (vsb, vso) = icb_resolve(d, d.inputs[5].0);
        let (vgb, vgo) = icb_resolve(d, d.inputs[6].0);
        let (vbb, vbo) = icb_resolve(d, d.inputs[7].0);
        let (tb, to) = icb_resolve(d, d.inputs[8].0);
        let (kdb, kdo) = if has_dyn { icb_resolve(d, d.inputs[9].0) } else { (d.arena, 0) };
        let (vdb, vdo) = if has_dyn { icb_resolve(d, d.inputs[10].0) } else { (d.arena, 0) };
        let (ob, oo) = icb_resolve(d, d.output.0);
        let params = KvConvNormParams {
            kx_off: kxo as u64, kw_off: kwo as u64, kst_off: kso as u64, kdyn_off: kdo as u64,
            vx_off: vxo as u64, vw_off: vwo as u64, vst_off: vso as u64, vdyn_off: vdo as u64,
            vg_off: vgo as u64, vb_off: vbo as u64, tail_off: to as u64, out_off: oo as u64,
            seq: read_u32(d.attrs, 0), kv_dim: read_u32(d.attrs, 1),
            kv_heads: read_u32(d.attrs, 2), has_dyn: u32::from(has_dyn),
            k_scale: read_f32(d.attrs, 4), k_thr: read_f32(d.attrs, 5), k_eps: read_f32(d.attrs, 6),
            v_scale: read_f32(d.attrs, 7), v_eps: read_f32(d.attrs, 8), v_gb_full: read_u32(d.attrs, 9),
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        for (i, b) in [kxb, kwb, ksb, kdb, vxb, vwb, vsb, vdb, vgb, vbb, tb, ob].iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        d.cmd.set_kernel_buffer(12, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: 2 * params.kv_heads as u64, height: params.seq as u64, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

fn fuse_kv_conv_norm(g: &mut Graph) -> usize {
    let cons = build_consumers(g);
    let outs: HashSet<NodeId> = g.outputs.iter().copied().collect();
    #[derive(Clone)]
    struct KBranch {
        sc: NodeId,
        conv_out: NodeId,
        tails: Vec<NodeId>,
        clip: NodeId,
        t: usize,
        kv: usize,
        hd: usize,
        kv_dim: usize,
        has_dyn: u32,
        x: NodeId,
        w: NodeId,
        st: NodeId,
        dyn_id: Option<NodeId>,
        tail_idx: NodeId,
        scale: f32,
        thr: f32,
        eps: f32,
    }
    #[derive(Clone)]
    struct VBranch {
        sc: NodeId,
        conv_out: NodeId,
        tails: Vec<NodeId>,
        rms: NodeId,
        t: usize,
        kv: usize,
        hd: usize,
        has_dyn: u32,
        x: NodeId,
        w: NodeId,
        st: NodeId,
        dyn_id: Option<NodeId>,
        tail_idx: NodeId,
        scale: f32,
        eps: f32,
        gamma: NodeId,
        beta: NodeId,
        v_gb_full: u32,
    }
    let mut k_branches = Vec::new();
    let mut v_branches = Vec::new();
    for node in g.nodes() {
        if let Op::Custom { name, attrs, .. } = &node.op
            && name == NAME_L2_CLIP
            && node.inputs.len() == 1
            && read_u32(attrs, 5) == 0
            && let Some(cdims) = static_dims(&node.shape)
            && cdims.len() == 3
        {
            let (t, kv, hd) = (cdims[0], cdims[1], cdims[2]);
            let kv_dim = kv * hd;
            if t == 0 || t > 8 || kv == 0 || !hd.is_multiple_of(4) || hd > 256 { continue; }
            let rsh = g.node(node.inputs[0]);
            if !matches!(rsh.op, Op::Reshape { .. }) || rsh.inputs.len() != 1 { continue; }
            let cout_id = rsh.inputs[0];
            if outs.contains(&cout_id) || cons[cout_id.0 as usize].as_slice() != [rsh.id] { continue; }
            let cout = g.node(cout_id);
            let Op::Narrow { axis: 0, start: 0, len } = cout.op else { continue };
            if len != t || cout.inputs.len() != 1 { continue; }
            let sc_id = cout.inputs[0];
            let sc = g.node(sc_id);
            let Op::Custom { name: sname, attrs: sattrs, .. } = &sc.op else { continue };
            if sname != NAME_SCONV { continue; }
            let has_dyn = read_u32(sattrs, 3);
            let has_tail = read_u32(sattrs, 4);
            if has_tail != 1 || read_u32(sattrs, 0) != t as u32 || read_u32(sattrs, 1) != kv_dim as u32 { continue; }
            let mut tails = Vec::new();
            let mut ok = true;
            for &cid in &cons[sc_id.0 as usize] {
                if cid == cout_id { continue; }
                if let Op::Narrow { axis: 0, start, len: 3 } = g.node(cid).op && start == t {
                    tails.push(cid);
                } else {
                    ok = false; break;
                }
            }
            if !ok { continue; }
            let (dyn_id, tail_idx) = if has_dyn != 0 {
                (Some(sc.inputs[3]), sc.inputs[4])
            } else {
                (None, sc.inputs[3])
            };
            k_branches.push(KBranch {
                sc: sc_id, conv_out: cout_id, tails, clip: node.id,
                t, kv, hd, kv_dim, has_dyn,
                x: sc.inputs[0], w: sc.inputs[1], st: sc.inputs[2], dyn_id, tail_idx,
                scale: read_f32(sattrs, 5), thr: read_f32(attrs, 2), eps: read_f32(attrs, 3),
            });
        } else if let Op::RmsNorm { eps, .. } = node.op
            && node.inputs.len() == 3
            && let Some(rdims) = static_dims(&node.shape)
            && rdims.len() == 3
        {
            let (t, kv, hd) = (rdims[0], rdims[1], rdims[2]);
            let kv_dim = kv * hd;
            if t == 0 || t > 8 || kv == 0 || !hd.is_multiple_of(4) || hd > 256 { continue; }
            let rsh = g.node(node.inputs[0]);
            if !matches!(rsh.op, Op::Reshape { .. }) || rsh.inputs.len() != 1 { continue; }
            let cout_id = rsh.inputs[0];
            if outs.contains(&cout_id) || cons[cout_id.0 as usize].as_slice() != [rsh.id] { continue; }
            let cout = g.node(cout_id);
            let Op::Narrow { axis: 0, start: 0, len } = cout.op else { continue };
            if len != t || cout.inputs.len() != 1 { continue; }
            let sc_id = cout.inputs[0];
            let sc = g.node(sc_id);
            let Op::Custom { name: sname, attrs: sattrs, .. } = &sc.op else { continue };
            if sname != NAME_SCONV { continue; }
            let has_dyn = read_u32(sattrs, 3);
            let has_tail = read_u32(sattrs, 4);
            if has_tail != 1 || read_u32(sattrs, 0) != t as u32 || read_u32(sattrs, 1) != kv_dim as u32 { continue; }
            let mut tails = Vec::new();
            let mut ok = true;
            for &cid in &cons[sc_id.0 as usize] {
                if cid == cout_id { continue; }
                if let Op::Narrow { axis: 0, start, len: 3 } = g.node(cid).op && start == t {
                    tails.push(cid);
                } else {
                    ok = false; break;
                }
            }
            if !ok { continue; }
            let (dyn_id, tail_idx) = if has_dyn != 0 {
                (Some(sc.inputs[3]), sc.inputs[4])
            } else {
                (None, sc.inputs[3])
            };
            let vg_n = static_dims(&g.node(node.inputs[1]).shape).map(|d| d.iter().product::<usize>());
            let vb_n = static_dims(&g.node(node.inputs[2]).shape).map(|d| d.iter().product::<usize>());
            let v_gb_full = if vg_n == Some(kv_dim) && vb_n == Some(kv_dim) {
                1u32
            } else if vg_n == Some(hd) && vb_n == Some(hd) {
                0u32
            } else {
                continue;
            };
            v_branches.push(VBranch {
                sc: sc_id, conv_out: cout_id, tails, rms: node.id,
                t, kv, hd, has_dyn,
                x: sc.inputs[0], w: sc.inputs[1], st: sc.inputs[2], dyn_id, tail_idx,
                scale: read_f32(sattrs, 5), eps, gamma: node.inputs[1], beta: node.inputs[2], v_gb_full,
            });
        }
    }
    let mut hits = 0usize;
    let mut used_v: HashSet<NodeId> = HashSet::new();
    for k in &k_branches {
        let Some(v) = v_branches.iter().find(|v| {
            !used_v.contains(&v.sc)
                && v.sc.0 > k.sc.0
                && v.t == k.t
                && v.kv == k.kv
                && v.hd == k.hd
                && v.has_dyn == k.has_dyn
                && v.tail_idx == k.tail_idx
                && v.x.0 < k.sc.0 && v.w.0 < k.sc.0 && v.st.0 < k.sc.0
                && v.gamma.0 < k.sc.0 && v.beta.0 < k.sc.0
                && v.dyn_id.is_none_or(|d| d.0 < k.sc.0)
        }) else { continue };
        used_v.insert(v.sc);
        let mut inputs = vec![k.x, k.w, k.st, v.x, v.w, v.st, v.gamma, v.beta, k.tail_idx];
        if let (Some(kd), Some(vd)) = (k.dyn_id, v.dyn_id) {
            inputs.push(kd);
            inputs.push(vd);
        }
        let mut attrs = Vec::with_capacity(40);
        for val in [
            k.t as u32,
            k.kv_dim as u32,
            k.kv as u32,
            k.has_dyn,
            k.scale.to_bits(),
            k.thr.to_bits(),
            k.eps.to_bits(),
            v.scale.to_bits(),
            v.eps.to_bits(),
            v.v_gb_full,
        ] {
            attrs.extend_from_slice(&val.to_le_bytes());
        }
        let nodes = g.nodes_mut();
        {
            let ndk = &mut nodes[k.sc.0 as usize];
            ndk.op = Op::Custom { name: NAME_KV_CONV_NORM.into(), num_inputs: inputs.len() as u32, attrs };
            ndk.inputs = inputs;
            ndk.shape = Shape::new(&[2 * (k.t + 3), k.kv_dim], DType::F32);
        }
        {
            let nk_out = &mut nodes[k.conv_out.0 as usize];
            nk_out.op = Op::Narrow { axis: 0, start: 0, len: k.t };
            nk_out.inputs = vec![k.sc];
        }
        for &tid in &k.tails {
            let nt = &mut nodes[tid.0 as usize];
            nt.op = Op::Narrow { axis: 0, start: k.t, len: 3 };
            nt.inputs = vec![k.sc];
        }
        {
            let nk_clip = &mut nodes[k.clip.0 as usize];
            nk_clip.op = Op::Reshape { new_shape: vec![k.t as i64, k.kv as i64, k.hd as i64] };
            nk_clip.inputs = vec![k.conv_out];
        }
        {
            let nv_out = &mut nodes[v.conv_out.0 as usize];
            nv_out.op = Op::Narrow { axis: 0, start: k.t + 3, len: k.t };
            nv_out.inputs = vec![k.sc];
        }
        for &tid in &v.tails {
            let nt = &mut nodes[tid.0 as usize];
            nt.op = Op::Narrow { axis: 0, start: 2 * k.t + 3, len: 3 };
            nt.inputs = vec![k.sc];
        }
        {
            let nv_rms = &mut nodes[v.rms.0 as usize];
            nv_rms.op = Op::Reshape { new_shape: vec![k.t as i64, k.kv as i64, k.hd as i64] };
            nv_rms.inputs = vec![v.conv_out];
        }
        hits += 1;
    }
    hits
}

// ── 11. Fused Sconv + [Res] + AR-Mix ────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
struct SconvResArMixParams {
    x_off: u64,
    w_off: u64,
    st_off: u64,
    res_off: u64,
    q_off: u64,
    g_off: u64,
    b_off: u64,
    tail_off: u64,
    out_off: u64,
    s_offs: [u64; AR_MAX_SRCS],
    nw_offs: [u64; 4],
    nb_offs: [u64; 4],
    seq: u32,
    h: u32,
    m: u32,
    nq: u32,
    has_res: u32,
    has_tail: u32,
    conv_scale: f32,
    eps: f32,
    inv_scale: f32,
    norm_mask: u32,
    norm_eps: f32,
    _pad: u32,
}

#[derive(Debug)]
struct SconvResArMixKernel;

impl MetalGpuKernel for SconvResArMixKernel {
    fn name(&self) -> &str { NAME_SCONV_RES_AR_MIX }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let m = read_u32(d.attrs, 2) as usize;
        let has_res = read_u32(d.attrs, 4) != 0;
        let has_tail = read_u32(d.attrs, 5) != 0;
        let (xb, xo) = d.resolve_off(d.inputs[0].0);
        let (wb, wo) = d.resolve_off(d.inputs[1].0);
        let (sb, so) = d.resolve_off(d.inputs[2].0);
        let (qb, qo) = d.resolve_off(d.inputs[3].0);
        let (gb, go) = d.resolve_off(d.inputs[4].0);
        let (bb, bo) = d.resolve_off(d.inputs[5].0);
        let mut idx = 6usize;
        let (rb, ro) = if has_res {
            let r = d.resolve_off(d.inputs[idx].0); idx += 1; r
        } else {
            (d.arena, 0)
        };
        let (tb, to) = if has_tail {
            let r = d.resolve_off(d.inputs[idx].0); idx += 1; r
        } else {
            (d.arena, 0)
        };
        let mut s_offs = [0u64; AR_MAX_SRCS];
        let mut s_bufs = [d.arena; AR_MAX_SRCS];
        for i in 0..m {
            let (pb, po) = d.resolve_off(d.inputs[idx + i].0);
            s_bufs[i] = pb;
            s_offs[i] = po as u64;
        }
        let norm_mask = if d.attrs.len() >= 44 { read_u32(d.attrs, 9) } else { 0 };
        let norm_eps = if d.attrs.len() >= 44 { read_f32(d.attrs, 10) } else { 1e-6 };
        let mut nw_offs = [0u64; 4];
        let mut nb_offs = [0u64; 4];
        let mut nw_bufs = [d.arena; 4];
        let mut nb_bufs = [d.arena; 4];
        let mut ni = idx + m;
        for q in 0..4 {
            if (norm_mask & (1u32 << q)) != 0 {
                let (wb2, wo2) = d.resolve_off(d.inputs[ni].0);
                let (bb2, bo2) = d.resolve_off(d.inputs[ni + 1].0);
                nw_bufs[q] = wb2;
                nw_offs[q] = wo2 as u64;
                nb_bufs[q] = bb2;
                nb_offs[q] = bo2 as u64;
                ni += 2;
            }
        }
        let (ob, oo) = d.resolve_off(d.output.0);
        let params = SconvResArMixParams {
            x_off: xo as u64, w_off: wo as u64, st_off: so as u64, res_off: ro as u64,
            q_off: qo as u64, g_off: go as u64, b_off: bo as u64, tail_off: to as u64,
            out_off: oo as u64, s_offs, nw_offs, nb_offs,
            seq: read_u32(d.attrs, 0), h: read_u32(d.attrs, 1), m: m as u32,
            nq: read_u32(d.attrs, 3), has_res: u32::from(has_res), has_tail: u32::from(has_tail),
            conv_scale: read_f32(d.attrs, 6), eps: read_f32(d.attrs, 7), inv_scale: read_f32(d.attrs, 8),
            norm_mask, norm_eps, _pad: 0,
        };
        let fast576 = params.h == 2304 && params.m <= 4;
        let p = if fast576 { &ps.sconv_res_ar_mix_2304 } else { &ps.sconv_res_ar_mix };
        let tg_w = if fast576 { 576 } else { 256 };
        d.encoder.set_compute_pipeline_state(p);
        for (i, b) in [xb, wb, sb, rb, qb, gb, bb, tb].iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        for i in 0..7 {
            d.encoder.set_buffer(8 + i as u64, Some(s_bufs[i]), 0);
        }
        d.encoder.set_buffer(15, Some(ob), 0);
        for q in 0..4 {
            d.encoder.set_buffer(16 + q as u64, Some(nw_bufs[q]), 0);
            d.encoder.set_buffer(20 + q as u64, Some(nb_bufs[q]), 0);
        }
        d.encoder.set_bytes(24, std::mem::size_of::<SconvResArMixParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: (params.seq as u64) * (params.nq as u64), height: 1, depth: 1 },
            MTLSize { width: tg_w, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let m = read_u32(d.attrs, 2) as usize;
        let has_res = read_u32(d.attrs, 4) != 0;
        let has_tail = read_u32(d.attrs, 5) != 0;
        let (xb, xo) = icb_resolve(d, d.inputs[0].0);
        let (wb, wo) = icb_resolve(d, d.inputs[1].0);
        let (sb, so) = icb_resolve(d, d.inputs[2].0);
        let (qb, qo) = icb_resolve(d, d.inputs[3].0);
        let (gb, go) = icb_resolve(d, d.inputs[4].0);
        let (bb, bo) = icb_resolve(d, d.inputs[5].0);
        let mut idx = 6usize;
        let (rb, ro) = if has_res {
            let r = icb_resolve(d, d.inputs[idx].0); idx += 1; r
        } else {
            (d.arena, 0)
        };
        let (tb, to) = if has_tail {
            let r = icb_resolve(d, d.inputs[idx].0); idx += 1; r
        } else {
            (d.arena, 0)
        };
        let mut s_offs = [0u64; AR_MAX_SRCS];
        let mut s_bufs = [d.arena; AR_MAX_SRCS];
        for i in 0..m {
            let (pb, po) = icb_resolve(d, d.inputs[idx + i].0);
            s_bufs[i] = pb;
            s_offs[i] = po as u64;
        }
        let norm_mask = if d.attrs.len() >= 44 { read_u32(d.attrs, 9) } else { 0 };
        let norm_eps = if d.attrs.len() >= 44 { read_f32(d.attrs, 10) } else { 1e-6 };
        let mut nw_offs = [0u64; 4];
        let mut nb_offs = [0u64; 4];
        let mut nw_bufs = [d.arena; 4];
        let mut nb_bufs = [d.arena; 4];
        let mut ni = idx + m;
        for q in 0..4 {
            if (norm_mask & (1u32 << q)) != 0 {
                let (wb2, wo2) = icb_resolve(d, d.inputs[ni].0);
                let (bb2, bo2) = icb_resolve(d, d.inputs[ni + 1].0);
                nw_bufs[q] = wb2;
                nw_offs[q] = wo2 as u64;
                nb_bufs[q] = bb2;
                nb_offs[q] = bo2 as u64;
                ni += 2;
            }
        }
        let (ob, oo) = icb_resolve(d, d.output.0);
        let params = SconvResArMixParams {
            x_off: xo as u64, w_off: wo as u64, st_off: so as u64, res_off: ro as u64,
            q_off: qo as u64, g_off: go as u64, b_off: bo as u64, tail_off: to as u64,
            out_off: oo as u64, s_offs, nw_offs, nb_offs,
            seq: read_u32(d.attrs, 0), h: read_u32(d.attrs, 1), m: m as u32,
            nq: read_u32(d.attrs, 3), has_res: u32::from(has_res), has_tail: u32::from(has_tail),
            conv_scale: read_f32(d.attrs, 6), eps: read_f32(d.attrs, 7), inv_scale: read_f32(d.attrs, 8),
            norm_mask, norm_eps, _pad: 0,
        };
        let fast576 = params.h == 2304 && params.m <= 4;
        let p = if fast576 { &ps.sconv_res_ar_mix_2304_icb } else { &ps.sconv_res_ar_mix_icb };
        let tg_w = if fast576 { 576 } else { 256 };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        for (i, b) in [xb, wb, sb, rb, qb, gb, bb, tb].iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        for i in 0..7 {
            d.cmd.set_kernel_buffer(8 + i as u64, Some(s_bufs[i]), 0);
        }
        d.cmd.set_kernel_buffer(15, Some(ob), 0);
        for q in 0..4 {
            d.cmd.set_kernel_buffer(16 + q as u64, Some(nw_bufs[q]), 0);
            d.cmd.set_kernel_buffer(20 + q as u64, Some(nb_bufs[q]), 0);
        }
        d.cmd.set_kernel_buffer(24, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
        MTLSize { width: (params.seq as u64) * (params.nq as u64), height: 1, depth: 1 },
            MTLSize { width: tg_w, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxRowsParams {
    x_off: u64,
    out_off: u64,
    n: u32,
    rows: u32,
    stride: u32,
    _pad: u32,
}

#[derive(Debug)]
struct ArgmaxRowsKernel;

impl ArgmaxRowsKernel {
    fn use_2stage(n: u32, rows: u32) -> bool {
        n >= 1024 && (1..=32).contains(&rows)
    }
}

impl MetalGpuKernel for ArgmaxRowsKernel {
    fn name(&self) -> &str { NAME_ARGMAX_ROWS }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { false }
    fn io_pure_output_with_attrs(&self, attrs: &[u8]) -> bool {
        !Self::use_2stage(read_u32(attrs, 0), read_u32(attrs, 1))
    }
    fn icb_cmd_count(&self, attrs: &[u8]) -> u64 {
        if Self::use_2stage(read_u32(attrs, 0), read_u32(attrs, 1)) { 2 } else { 1 }
    }
    fn icb_internal_barriers(&self, attrs: &[u8]) -> u64 {
        if Self::use_2stage(read_u32(attrs, 0), read_u32(attrs, 1)) { 1 } else { 0 }
    }
    fn io_scratch_tag(&self, attrs: &[u8]) -> Option<u64> {
        if Self::use_2stage(read_u32(attrs, 0), read_u32(attrs, 1)) { Some(13) } else { None }
    }
    fn icb_resources(&self) -> Vec<&'static crate::mtl::Buffer> {
        argmax_scratch().ok().into_iter().collect()
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let (xb, xo) = d.resolve_off(d.inputs[0].0);
        let (ob, oo) = d.resolve_off(d.output.0);
        let n = read_u32(d.attrs, 0);
        let rows = read_u32(d.attrs, 1);
        let stride = if d.attrs.len() >= 12 { read_u32(d.attrs, 2) } else { n };
        let params = ArgmaxRowsParams { x_off: xo as u64, out_off: oo as u64, n, rows, stride, _pad: 0 };
        if Self::use_2stage(n, rows) {
            let scr = argmax_scratch()?;
            d.encoder.set_compute_pipeline_state(&ps.argmax_p1);
            d.encoder.set_buffer(0, Some(xb), 0);
            d.encoder.set_buffer(1, Some(scr), 0);
            d.encoder.set_bytes(2, std::mem::size_of::<ArgmaxRowsParams>() as u64, &params as *const _ as *const _);
            d.encoder.dispatch_thread_groups(
                MTLSize { width: 64, height: rows as u64, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            d.encoder.memory_barrier_buffers();
            d.encoder.set_compute_pipeline_state(&ps.argmax_p2);
            d.encoder.set_buffer(0, Some(scr), 0);
            d.encoder.set_buffer(1, Some(ob), 0);
            d.encoder.set_bytes(2, std::mem::size_of::<ArgmaxRowsParams>() as u64, &params as *const _ as *const _);
            d.encoder.dispatch_thread_groups(
                MTLSize { width: rows as u64, height: 1, depth: 1 },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
        } else {
            d.encoder.set_compute_pipeline_state(&ps.argmax_rows);
            d.encoder.set_buffer(0, Some(xb), 0);
            d.encoder.set_buffer(1, Some(ob), 0);
            d.encoder.set_bytes(2, std::mem::size_of::<ArgmaxRowsParams>() as u64, &params as *const _ as *const _);
            d.encoder.dispatch_thread_groups(
                MTLSize { width: rows as u64, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
        }
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let (xb, xo) = icb_resolve(d, d.inputs[0].0);
        let (ob, oo) = icb_resolve(d, d.output.0);
        let n = read_u32(d.attrs, 0);
        let rows = read_u32(d.attrs, 1);
        let stride = if d.attrs.len() >= 12 { read_u32(d.attrs, 2) } else { n };
        let params = ArgmaxRowsParams { x_off: xo as u64, out_off: oo as u64, n, rows, stride, _pad: 0 };
        if Self::use_2stage(n, rows) {
            let scr = argmax_scratch()?;
            write_constants(d, &params);
            d.cmd.set_compute_pipeline_state(&ps.argmax_p1_icb);
            d.cmd.set_kernel_buffer(0, Some(xb), 0);
            d.cmd.set_kernel_buffer(1, Some(scr), 0);
            d.cmd.set_kernel_buffer(2, Some(d.constants), d.cb_off as u64);
            d.cmd.concurrent_dispatch_threadgroups(
                MTLSize { width: 64, height: rows as u64, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            let (c1, cb1) = d.cmd_at(1);
            c1.set_barrier();
            write_constants_at(d, cb1, &params);
            c1.set_compute_pipeline_state(&ps.argmax_p2_icb);
            c1.set_kernel_buffer(0, Some(scr), 0);
            c1.set_kernel_buffer(1, Some(ob), 0);
            c1.set_kernel_buffer(2, Some(d.constants), cb1 as u64);
            c1.concurrent_dispatch_threadgroups(
                MTLSize { width: rows as u64, height: 1, depth: 1 },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
            d.resources.borrow_mut().push(scr);
        } else {
            write_constants(d, &params);
            d.cmd.set_compute_pipeline_state(&ps.argmax_rows_icb);
            d.cmd.set_kernel_buffer(0, Some(xb), 0);
            d.cmd.set_kernel_buffer(1, Some(ob), 0);
            d.cmd.set_kernel_buffer(2, Some(d.constants), d.cb_off as u64);
            d.cmd.concurrent_dispatch_threadgroups(
                MTLSize { width: rows as u64, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
        }
        Ok(true)
    }
}

fn fuse_ar_mix_post_wnorm(g: &mut Graph) -> usize {
    let live = live_mask(g);
    let cons = build_consumers(g);
    let outs: HashSet<NodeId> = g.outputs.iter().copied().collect();
    let mut edits: Vec<(NodeId, Vec<NodeId>, Vec<u8>, Vec<(NodeId, NodeId, Vec<i64>)>)> = Vec::new();

    for node in g.nodes() {
        let Op::Custom { name, attrs, .. } = &node.op else { continue };
        let is_sram = if name == NAME_SCONV_RES_AR_MIX {
            true
        } else if name == NAME_AR_MIX {
            false
        } else {
            continue;
        };
        let seq = read_u32(attrs, 0) as usize;
        let h = read_u32(attrs, 1) as usize;
        let nq = read_u32(attrs, 3) as usize;
        if seq == 0 || h == 0 || nq == 0 || nq > 4 {
            continue;
        }
        if is_sram && attrs.len() >= 44 {
            continue;
        }
        if !is_sram && attrs.len() >= 32 {
            continue;
        }

        let view_id = if !is_sram {
            node.id
        } else {
            let am_start = seq + 3;
            let am_len = seq * nq;
            let mut found_view = None;
            for &cid in &cons[node.id.0 as usize] {
                if let Op::Narrow { axis: 0, start, len } = g.node(cid).op
                    && start == am_start
                    && len == am_len
                    && !outs.contains(&cid)
                    && cons[cid.0 as usize].len() == 1
                {
                    let rid = cons[cid.0 as usize][0];
                    if let Op::Reshape { .. } = g.node(rid).op
                        && static_dims(&g.node(rid).shape).as_deref() == Some(&[seq, nq, h])
                    {
                        found_view = Some(rid);
                        break;
                    }
                }
            }
            let Some(v) = found_view else { continue };
            v
        };

        if outs.contains(&view_id) {
            continue;
        }

        // Check consumers of view_id: extract per-slot RmsNorm if every consumer of slot q is ONLY that RmsNorm.
        let mut slot_norm: [Option<(NodeId, NodeId, NodeId, NodeId, f32, Vec<i64>)>; 4] = [None, None, None, None];
        let mut slot_blocked = [false; 4];

        let try_rms_chain = |start_id: NodeId, q_out: usize| -> Option<(NodeId, NodeId, NodeId, NodeId, f32, Vec<i64>)> {
            let mut cur = start_id;
            if let Op::Reshape { .. } = g.node(cur).op
                && !outs.contains(&cur)
                && cons[cur.0 as usize].len() == 1
                && static_dims(&g.node(cur).shape).as_deref() == Some(&[seq, h])
            {
                cur = cons[cur.0 as usize][0];
            } else {
                // Might directly feed RmsNorm if cur is already [seq, h]
                if static_dims(&g.node(cur).shape).as_deref() != Some(&[seq, h]) {
                    return None;
                }
            }
            // Wait: if cur was Narrow -> Reshape([seq, h]), we checked Reshape has 1 consumer `rms_id`.
            // Let's inspect `cur` (must be Op::RmsNorm)
            let rn = g.node(cur);
            let Op::RmsNorm { axis, eps } = rn.op else { return None };
            if !(axis == -1 || axis == 1) || (rn.inputs.len() != 2 && rn.inputs.len() != 3) {
                return None;
            }
            let rin = rn.inputs[0];
            let nw = rn.inputs[1];
            let nb = if rn.inputs.len() == 3 { rn.inputs[2] } else { nw };
            if static_dims(&g.node(rin).shape).as_deref() != Some(&[seq, h]) {
                return None;
            }
            if static_dims(&g.node(nw).shape).as_deref() != Some(&[h]) {
                return None;
            }
            if static_dims(&g.node(nb).shape).as_deref() != Some(&[h]) {
                return None;
            }
            if nw.0 >= node.id.0 || nb.0 >= node.id.0 {
                return None;
            }
            let out_sh: Vec<i64> = static_dims(&rn.shape)?.into_iter().map(|d| d as i64).collect();
            let _ = q_out;
            Some((cur, rin, nw, nb, eps, out_sh))
        };

        for &cid in &cons[view_id.0 as usize] {
            if !live[cid.0 as usize] { continue; }
            let cn = g.node(cid);
            if let Op::Narrow { axis: 1, start: qown, len: 1 } = cn.op && qown < nq {
                if slot_blocked[qown] || slot_norm[qown].is_some() || outs.contains(&cid) || cons[cid.0 as usize].len() != 1 {
                    slot_blocked[qown] = true;
                    slot_norm[qown] = None;
                    continue;
                }
                let rid = cons[cid.0 as usize][0];
                if let Some(hit) = try_rms_chain(rid, qown) {
                    slot_norm[qown] = Some(hit);
                } else {
                    slot_blocked[qown] = true;
                }
            } else if nq == 1 && matches!(cn.op, Op::Reshape { .. }) && static_dims(&cn.shape).as_deref() == Some(&[seq, h]) {
                if slot_blocked[0] || slot_norm[0].is_some() || outs.contains(&cid) || cons[cid.0 as usize].len() != 1 {
                    slot_blocked[0] = true;
                    slot_norm[0] = None;
                    continue;
                }
                if let Some(hit) = try_rms_chain(cid, 0) {
                    slot_norm[0] = Some(hit);
                } else {
                    slot_blocked[0] = true;
                }
            } else {
                // Unknown consumer of view_id (e.g. multi-slot narrow): mark all slots blocked conservatively
                for q in 0..nq {
                    slot_blocked[q] = true;
                    slot_norm[q] = None;
                }
                break;
            }
        }

        let mut mask = 0u32;
        let mut norm_eps: Option<f32> = None;
        let mut extra_inps = Vec::new();
        let mut rms_edits = Vec::new();
        for q in 0..nq {
            if !slot_blocked[q] && let Some((rms_id, rin, nw, nb, r_eps, out_sh)) = &slot_norm[q] {
                if let Some(prev_eps) = norm_eps
                    && (prev_eps - r_eps).abs() > 1e-9
                {
                    continue;
                }
                norm_eps = Some(*r_eps);
                mask |= 1u32 << q;
                extra_inps.push(*nw);
                extra_inps.push(*nb);
                rms_edits.push((*rms_id, *rin, out_sh.clone()));
            }
        }
        if mask == 0 {
            continue;
        }
        let mut new_inputs = node.inputs.clone();
        new_inputs.extend(extra_inps);
        let mut new_attrs = attrs.clone();
        new_attrs.extend_from_slice(&mask.to_le_bytes());
        new_attrs.extend_from_slice(&norm_eps.unwrap_or(1e-6).to_bits().to_le_bytes());
        edits.push((node.id, new_inputs, new_attrs, rms_edits));
    }

    let mut folded = 0usize;
    let nodes = g.nodes_mut();
    for (op_id, new_inputs, new_attrs, rms_edits) in edits {
        if let Op::Custom { name, .. } = &nodes[op_id.0 as usize].op {
            let name = name.clone();
            nodes[op_id.0 as usize].op = Op::Custom {
                name,
                num_inputs: new_inputs.len() as u32,
                attrs: new_attrs,
            };
            nodes[op_id.0 as usize].inputs = new_inputs;
        }
        for (rms_id, rin, out_sh) in rms_edits {
            nodes[rms_id.0 as usize].op = Op::Reshape { new_shape: out_sh };
            nodes[rms_id.0 as usize].inputs = vec![rin];
            folded += 1;
        }
    }
    folded
}

fn fuse_sconv_res_ar_mix(g: &mut Graph) -> usize {
    let cons = build_consumers(g);
    let outs: HashSet<NodeId> = g.outputs.iter().copied().collect();
    struct Hit {
        am: NodeId,
        sc: NodeId,
        conv_out: NodeId,
        add_res: Option<NodeId>,
        tails: Vec<NodeId>,
        inputs: Vec<NodeId>,
        attrs: Vec<u8>,
        seq: usize,
        h: usize,
        nq: usize,
    }
    let mut hits = Vec::new();
    let mut used_sc: HashSet<NodeId> = HashSet::new();
    for node in g.nodes() {
        let Op::Custom { name, attrs: am_attrs, .. } = &node.op else { continue };
        if name != NAME_AR_MIX || node.inputs.len() < 4 { continue; }
        let seq = read_u32(am_attrs, 0) as usize;
        let h = read_u32(am_attrs, 1) as usize;
        let n = read_u32(am_attrs, 2) as usize;
        let nq = read_u32(am_attrs, 3) as usize;
        let eps = read_f32(am_attrs, 4);
        let inv_scale = read_f32(am_attrs, 5);
        if n == 0 || n > AR_MAX_SRCS || nq == 0 || nq > 4 || h == 0 || h > 3072 || !h.is_multiple_of(4) {
            continue;
        }
        if node.inputs.len() != 3 + n { continue; }
        let last_src = node.inputs[3 + n - 1];
        let (conv_out_id, res_opt, add_res_opt) = if let Some((a, b)) = bin_pair(g, last_src, BinaryOp::Add) {
            let try_side = |c_cand: NodeId, r_cand: NodeId| -> Option<(NodeId, Option<NodeId>, Option<NodeId>)> {
                if outs.contains(&c_cand) || cons[c_cand.0 as usize].as_slice() != [last_src] {
                    return None;
                }
                let cn = g.node(c_cand);
                if let Op::Narrow { axis: 0, start: 0, len } = cn.op && len == seq && cn.inputs.len() == 1 {
                    Some((c_cand, Some(r_cand), Some(last_src)))
                } else {
                    None
                }
            };
            match try_side(a, b).or_else(|| try_side(b, a)) {
                Some(v) => v,
                None => continue,
            }
        } else {
            let cn = g.node(last_src);
            if let Op::Narrow { axis: 0, start: 0, len } = cn.op && len == seq && cn.inputs.len() == 1 {
                (last_src, None, None)
            } else {
                continue;
            }
        };
        let sc_id = g.node(conv_out_id).inputs[0];
        if used_sc.contains(&sc_id) { continue; }
        let sc = g.node(sc_id);
        let Op::Custom { name: sc_name, attrs: sc_attrs, .. } = &sc.op else { continue };
        if sc_name != NAME_SCONV { continue; }
        if read_u32(sc_attrs, 0) != seq as u32 || read_u32(sc_attrs, 1) != h as u32 || read_u32(sc_attrs, 3) != 0 {
            continue;
        }
        let has_tail = read_u32(sc_attrs, 4) != 0;
        let conv_scale = read_f32(sc_attrs, 5);
        let mut tails = Vec::new();
        let mut ok_sc = true;
        for &cid in &cons[sc_id.0 as usize] {
            if cid == conv_out_id { continue; }
            if let Op::Narrow { axis: 0, start, len: 3 } = g.node(cid).op && start == seq {
                tails.push(cid);
            } else {
                ok_sc = false; break;
            }
        }
        if !ok_sc { continue; }
        let m = n - 1;
        let mut inputs = vec![sc.inputs[0], sc.inputs[1], sc.inputs[2], node.inputs[0], node.inputs[1], node.inputs[2]];
        if let Some(r_id) = res_opt {
            inputs.push(r_id);
        }
        if has_tail {
            inputs.push(sc.inputs[3]);
        }
        inputs.extend_from_slice(&node.inputs[3..3 + m]);
        if inputs.iter().any(|x| x.0 >= sc_id.0) { continue; }
        let mut attrs = Vec::with_capacity(36);
        for val in [
            seq as u32,
            h as u32,
            m as u32,
            nq as u32,
            u32::from(res_opt.is_some()),
            u32::from(has_tail),
            conv_scale.to_bits(),
            eps.to_bits(),
            inv_scale.to_bits(),
        ] {
            attrs.extend_from_slice(&val.to_le_bytes());
        }
        used_sc.insert(sc_id);
        hits.push(Hit {
            am: node.id,
            sc: sc_id,
            conv_out: conv_out_id,
            add_res: add_res_opt,
            tails,
            inputs,
            attrs,
            seq,
            h,
            nq,
        });
    }
    if hits.is_empty() { return 0; }
    let count = hits.len();
    for hit in hits {
        let tail_start = hit.seq;
        let am_start = hit.seq + 3;
        let am_len = hit.seq * hit.nq;
        if let Some(add_id) = hit.add_res {
            let nodes = g.nodes_mut();
            {
                let nd = &mut nodes[hit.sc.0 as usize];
                nd.op = Op::Custom { name: NAME_SCONV_RES_AR_MIX.into(), num_inputs: hit.inputs.len() as u32, attrs: hit.attrs };
                nd.inputs = hit.inputs;
                nd.shape = Shape::new(&[am_start + am_len, hit.h], DType::F32);
            }
            {
                let nadd = &mut nodes[add_id.0 as usize];
                nadd.op = Op::Narrow { axis: 0, start: 0, len: hit.seq };
                nadd.inputs = vec![hit.sc];
            }
            {
                let nconv = &mut nodes[hit.conv_out.0 as usize];
                nconv.op = Op::Narrow { axis: 0, start: am_start, len: am_len };
                nconv.inputs = vec![hit.sc];
                nconv.shape = Shape::new(&[am_len, hit.h], DType::F32);
            }
            for &tid in &hit.tails {
                let nt = &mut nodes[tid.0 as usize];
                nt.op = Op::Narrow { axis: 0, start: tail_start, len: 3 };
                nt.inputs = vec![hit.sc];
            }
            {
                let nam = &mut nodes[hit.am.0 as usize];
                nam.op = Op::Reshape { new_shape: vec![hit.seq as i64, hit.nq as i64, hit.h as i64] };
                nam.inputs = vec![hit.conv_out];
            }
        } else {
            {
                let nd = &mut g.nodes_mut()[hit.sc.0 as usize];
                nd.op = Op::Custom { name: NAME_SCONV_RES_AR_MIX.into(), num_inputs: hit.inputs.len() as u32, attrs: hit.attrs };
                nd.inputs = hit.inputs;
                nd.shape = Shape::new(&[am_start + am_len, hit.h], DType::F32);
            }
            let n_am = make_narrow0(g, hit.sc, am_start, am_len, &[am_len, hit.h]);
            {
                let nam = &mut g.nodes_mut()[hit.am.0 as usize];
                nam.op = Op::Reshape { new_shape: vec![hit.seq as i64, hit.nq as i64, hit.h as i64] };
                nam.inputs = vec![n_am];
            }
        }
    }
    count
}

/// Rewrite last-axis `Op::ArgMax { keep_dim: false }` on wide `[rows, n]`
/// tensors (`n >= 1024`, `1..=32` rows) into `rlx.metal.argmax_rows`.
fn rewrite_argmax_rows(g: &mut Graph) -> usize {
    let mut hits: Vec<(NodeId, NodeId, u32, u32)> = Vec::new();
    for node in g.nodes() {
        let Op::ArgMax { axis, keep_dim: false } = node.op else {
            continue;
        };
        let Some(inp) = node.inputs.first().copied() else {
            continue;
        };
        let in_node = g.node(inp);
        if in_node.shape.dtype() != DType::F32 {
            continue;
        }
        let Some(dims) = static_dims(&in_node.shape) else {
            continue;
        };
        if dims.is_empty() || axis + 1 != dims.len() {
            continue;
        }
        let n = dims[axis];
        let rows: usize = dims[..axis].iter().product::<usize>().max(1);
        if n < 1024 || !(1..=32).contains(&rows) {
            continue;
        }
        hits.push((node.id, inp, n as u32, rows as u32));
    }
    let count = hits.len();
    for (nid, inp, n, rows) in hits {
        let mut attrs = Vec::with_capacity(12);
        for v in [n, rows, n] {
            attrs.extend_from_slice(&v.to_le_bytes());
        }
        let nd = &mut g.nodes_mut()[nid.0 as usize];
        nd.op = Op::Custom {
            name: NAME_ARGMAX_ROWS.into(),
            num_inputs: 1,
            attrs,
        };
        nd.inputs = vec![inp];
    }
    count
}


// ── 12. Fused GQA Block Attention (`concat(past, blk) -> repeat_kv? -> Attention`) ─

#[repr(C)]
#[derive(Clone, Copy)]
struct GqaBlockAttnParams {
    q_off: u64,
    pk_off: u64,
    bk_off: u64,
    pv_off: u64,
    bv_off: u64,
    m_off: u64,
    out_off: u64,
    batch: u32,
    sq: u32,
    total: u32,
    past_s: u32,
    blk_s: u32,
    nh: u32,
    nkv: u32,
    hd: u32,
    mask_b_stride: u32,
    scale: f32,
    bias_mode: u32,
    bias_h_stride: u32,
    bias_q_stride: u32,
    split_k: u32,
    q_tile_sz: u32,
    n_q_tiles: u32,
}

#[derive(Debug)]
struct GqaBlockAttnKernel;

impl GqaBlockAttnKernel {
    fn split_k_params(attrs: &[u8]) -> Option<(u32, u32, u32)> {
        if rlx_ir::env::var("RLX_METAL_GQA_BLOCK_SPLITK").as_deref() == Some("0") {
            return None;
        }
        let batch = read_u32(attrs, 0);
        let sq = read_u32(attrs, 1);
        let total = read_u32(attrs, 2);
        let nh = read_u32(attrs, 5);
        let nkv = read_u32(attrs, 6);
        let hd = read_u32(attrs, 7);
        if total < 128
            || batch == 0
            || sq == 0
            || sq > 16
            || !(hd == 128 || hd == 256)
            || nkv == 0
            || !nh.is_multiple_of(nkv)
        {
            return None;
        }
        let group = nh / nkv;
        let q_tile_sz = if hd <= 128 { 8 } else { 16 };
        let n_q_tiles = (sq * group).div_ceil(q_tile_sz);
        let row_bytes = (batch as usize)
            .checked_mul(sq as usize)?
            .checked_mul(nh as usize)?
            .checked_mul(hd as usize + 2)?
            .checked_mul(4)?;
        let max_sk_scr = GQA_BLOCK_SCRATCH_BYTES / row_bytes.max(1);
        let base_tgs = (batch * nkv * n_q_tiles).max(1);
        let desired_sk = if total >= 1024 {
            16
        } else if total >= 256 {
            8
        } else {
            4
        };
        let max_sk_tgs = (256 / base_tgs).max(1);
        let max_sk_len = (total / 32).max(1);
        let split_k = desired_sk
            .min(max_sk_scr as u32)
            .min(max_sk_tgs)
            .min(max_sk_len);
        if split_k < 2 {
            return None;
        }
        let _ = gqa_block_splitk_scratch().ok()?;
        Some((split_k, q_tile_sz, n_q_tiles))
    }

    fn pack(d_attrs: &[u8], offs: &[usize; 7]) -> GqaBlockAttnParams {
        let bias_mode = if d_attrs.len() >= 52 { read_u32(d_attrs, 10) } else { 0 };
        let bias_h_stride = if d_attrs.len() >= 52 { read_u32(d_attrs, 11) } else { 0 };
        let bias_q_stride = if d_attrs.len() >= 52 { read_u32(d_attrs, 12) } else { 0 };
        let (split_k, q_tile_sz, n_q_tiles) = Self::split_k_params(d_attrs).unwrap_or((1, 1, 1));
        GqaBlockAttnParams {
            q_off: offs[0] as u64,
            pk_off: offs[1] as u64,
            bk_off: offs[2] as u64,
            pv_off: offs[3] as u64,
            bv_off: offs[4] as u64,
            m_off: offs[5] as u64,
            out_off: offs[6] as u64,
            batch: read_u32(d_attrs, 0),
            sq: read_u32(d_attrs, 1),
            total: read_u32(d_attrs, 2),
            past_s: read_u32(d_attrs, 3),
            blk_s: read_u32(d_attrs, 4),
            nh: read_u32(d_attrs, 5),
            nkv: read_u32(d_attrs, 6),
            hd: read_u32(d_attrs, 7),
            mask_b_stride: read_u32(d_attrs, 8),
            scale: read_f32(d_attrs, 9),
            bias_mode,
            bias_h_stride,
            bias_q_stride,
            split_k,
            q_tile_sz,
            n_q_tiles,
        }
    }
}

impl MetalGpuKernel for GqaBlockAttnKernel {
    fn name(&self) -> &str { NAME_GQA_BLOCK_ATTN }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { false }
    fn io_pure_output_with_attrs(&self, attrs: &[u8]) -> bool {
        Self::split_k_params(attrs).is_none()
    }
    fn icb_cmd_count(&self, attrs: &[u8]) -> u64 {
        if Self::split_k_params(attrs).is_some() { 2 } else { 1 }
    }
    fn icb_internal_barriers(&self, attrs: &[u8]) -> u64 {
        if Self::split_k_params(attrs).is_some() { 1 } else { 0 }
    }
    fn io_scratch_tag(&self, attrs: &[u8]) -> Option<u64> {
        Self::split_k_params(attrs).map(|_| 26)
    }
    fn icb_resources(&self) -> Vec<&'static crate::mtl::Buffer> {
        gqa_block_splitk_scratch().ok().into_iter().collect()
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let mut bufs = [d.arena; 7];
        let mut offs = [0usize; 7];
        for i in 0..6 {
            let (b, o) = d.resolve_off(d.inputs[i].0);
            bufs[i] = b;
            offs[i] = o;
        }
        let (ob, oo) = d.resolve_off(d.output.0);
        bufs[6] = ob;
        offs[6] = oo;
        let params = Self::pack(d.attrs, &offs);
        if params.split_k >= 2 {
            let scr = gqa_block_splitk_scratch()?;
            let split_pipe = if params.hd == 128 {
                &ps.gqa_block_attn_splitk_d128
            } else {
                &ps.gqa_block_attn_splitk
            };
            d.encoder.set_compute_pipeline_state(split_pipe);
            for (i, b) in bufs[..6].iter().enumerate() {
                d.encoder.set_buffer(i as u64, Some(*b), 0);
            }
            d.encoder.set_buffer(6, Some(scr), 0);
            d.encoder.set_bytes(
                7,
                std::mem::size_of::<GqaBlockAttnParams>() as u64,
                &params as *const _ as *const _,
            );
            d.encoder.dispatch_thread_groups(
                MTLSize {
                    width: params.split_k as u64,
                    height: (params.nkv as u64) * (params.n_q_tiles as u64),
                    depth: params.batch as u64,
                },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            d.encoder.memory_barrier_buffers();
            let n_heads_tot = (params.batch as u64) * (params.sq as u64) * (params.nh as u64);
            d.encoder.set_compute_pipeline_state(&ps.gqa_block_attn_combine);
            d.encoder.set_buffer(0, Some(scr), 0);
            d.encoder.set_buffer(1, Some(bufs[6]), 0);
            d.encoder.set_bytes(
                2,
                std::mem::size_of::<GqaBlockAttnParams>() as u64,
                &params as *const _ as *const _,
            );
            d.encoder.dispatch_thread_groups(
                MTLSize { width: n_heads_tot, height: 1, depth: 1 },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
            return Ok(());
        }
        let n_heads_tot = (params.batch as u64) * (params.sq as u64) * (params.nh as u64);
        d.encoder.set_compute_pipeline_state(&ps.gqa_block_attn);
        for (i, b) in bufs.iter().enumerate() {
            d.encoder.set_buffer(i as u64, Some(*b), 0);
        }
        d.encoder.set_bytes(7, std::mem::size_of::<GqaBlockAttnParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: n_heads_tot, height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let mut bufs = [d.arena; 7];
        let mut offs = [0usize; 7];
        for i in 0..6 {
            let (b, o) = icb_resolve(d, d.inputs[i].0);
            bufs[i] = b;
            offs[i] = o;
        }
        let (ob, oo) = icb_resolve(d, d.output.0);
        bufs[6] = ob;
        offs[6] = oo;
        let params = Self::pack(d.attrs, &offs);
        if params.split_k >= 2 {
            let scr = gqa_block_splitk_scratch()?;
            write_constants(d, &params);
            let split_pipe = if params.hd == 128 {
                &ps.gqa_block_attn_splitk_d128_icb
            } else {
                &ps.gqa_block_attn_splitk_icb
            };
            d.cmd.set_compute_pipeline_state(split_pipe);
            for (i, b) in bufs[..6].iter().enumerate() {
                d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
            }
            d.cmd.set_kernel_buffer(6, Some(scr), 0);
            d.cmd.set_kernel_buffer(7, Some(d.constants), d.cb_off as u64);
            d.cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: params.split_k as u64,
                    height: (params.nkv as u64) * (params.n_q_tiles as u64),
                    depth: params.batch as u64,
                },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            let (c1, cb1) = d.cmd_at(1);
            c1.set_barrier();
            write_constants_at(d, cb1, &params);
            let n_heads_tot = (params.batch as u64) * (params.sq as u64) * (params.nh as u64);
            c1.set_compute_pipeline_state(&ps.gqa_block_attn_combine_icb);
            c1.set_kernel_buffer(0, Some(scr), 0);
            c1.set_kernel_buffer(1, Some(bufs[6]), 0);
            c1.set_kernel_buffer(2, Some(d.constants), cb1 as u64);
            c1.concurrent_dispatch_threadgroups(
                MTLSize { width: n_heads_tot, height: 1, depth: 1 },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
            d.resources.borrow_mut().push(scr);
            return Ok(true);
        }
        let n_heads_tot = (params.batch as u64) * (params.sq as u64) * (params.nh as u64);
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(&ps.gqa_block_attn_icb);
        for (i, b) in bufs.iter().enumerate() {
            d.cmd.set_kernel_buffer(i as u64, Some(*b), 0);
        }
        d.cmd.set_kernel_buffer(7, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: n_heads_tot, height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

fn unwrap_repeat_kv(
    g: &Graph,
    rep_id: NodeId,
    batch: usize,
    total: usize,
    nh: usize,
    hd: usize,
) -> Option<(NodeId, usize)> {
    let rep_dims = static_dims(&g.node(rep_id).shape)?;
    if rep_dims != [batch, total, nh * hd] {
        return None;
    }
    let rep_n = g.node(rep_id);
    if matches!(rep_n.op, Op::Reshape { .. })
        && rep_n.inputs.len() == 1
        && let exp_n = g.node(rep_n.inputs[0])
        && matches!(exp_n.op, Op::Expand { .. })
        && exp_n.inputs.len() == 1
        && let Some(edims) = static_dims(&exp_n.shape)
        && edims.len() == 5
        && edims[0] == batch
        && edims[1] == total
        && edims[4] == hd
        && edims[2] > 0
        && edims[3] > 0
        && edims[2] * edims[3] == nh
        && let r1_n = g.node(exp_n.inputs[0])
        && matches!(r1_n.op, Op::Reshape { .. })
        && r1_n.inputs.len() == 1
        && let Some(r1dims) = static_dims(&r1_n.shape)
        && r1dims == [batch, total, edims[2], 1, hd]
    {
        let all_id = r1_n.inputs[0];
        let all_dims = static_dims(&g.node(all_id).shape)?;
        if all_dims == [batch, total, edims[2] * hd] {
            return Some((all_id, edims[2]));
        }
    }
    // `qwen4exp::attention::repeat_kv` pattern: Concat(axis=2, [Narrow(all, 2, h*hd, hd); factor for h in 0..nkv]).
    if let Op::Concat { axis: 2 } = rep_n.op
        && rep_n.inputs.len() == nh
    {
        let mut src_id: Option<NodeId> = None;
        let mut h_indices: Vec<usize> = Vec::with_capacity(nh);
        let mut ok = true;
        for &inp in &rep_n.inputs {
            let n = g.node(inp);
            let Op::Narrow { axis: 2, start, len } = n.op else {
                ok = false;
                break;
            };
            if len != hd || !start.is_multiple_of(hd) || n.inputs.len() != 1 {
                ok = false;
                break;
            }
            let base = n.inputs[0];
            match src_id {
                None => src_id = Some(base),
                Some(prev) if prev == base => {}
                Some(_) => {
                    ok = false;
                    break;
                }
            }
            h_indices.push(start / hd);
        }
        if ok && let Some(all_id) = src_id {
            if let Some(all_dims) = static_dims(&g.node(all_id).shape)
                && all_dims.len() == 3
                && all_dims[0] == batch
                && all_dims[1] == total
                && all_dims[2] >= hd
                && all_dims[2].is_multiple_of(hd)
            {
                let nkv = all_dims[2] / hd;
                if nkv > 0 && nh.is_multiple_of(nkv) && nh > nkv {
                    let factor = nh / nkv;
                    let matches_order = h_indices
                        .iter()
                        .enumerate()
                        .all(|(i, &h)| h == i / factor);
                    if matches_order {
                        return Some((all_id, nkv));
                    }
                }
            }
        }
    }
    Some((rep_id, nh))
}

fn unwrap_kv_concat(
    g: &Graph,
    all_id: NodeId,
    batch: usize,
    total: usize,
    kv_dim: usize,
) -> Option<(NodeId, NodeId, usize, usize)> {
    let n = g.node(all_id);
    let Op::Concat { axis: 1 } = n.op else { return None };
    if n.inputs.len() != 2 {
        return None;
    }
    let (past_id, blk_id) = (n.inputs[0], n.inputs[1]);
    let pd = static_dims(&g.node(past_id).shape)?;
    let bd = static_dims(&g.node(blk_id).shape)?;
    if pd.len() == 3
        && bd.len() == 3
        && pd[0] == batch
        && bd[0] == batch
        && pd[2] == kv_dim
        && bd[2] == kv_dim
        && pd[1] > 0
        && bd[1] > 0
        && pd[1] + bd[1] == total
    {
        Some((past_id, blk_id, pd[1], bd[1]))
    } else {
        None
    }
}

fn rewrite_gqa_block_attn(g: &mut Graph) -> usize {
    struct Hit {
        nid: NodeId,
        inputs: Vec<NodeId>,
        attrs: Vec<u8>,
    }
    let mut hits = Vec::new();
    for node in g.nodes() {
        let Op::Attention {
            num_heads,
            head_dim,
            v_head_dim: None,
            mask_kind,
            score_scale,
            attn_logit_softcap: None,
        } = node.op
        else {
            continue;
        };
        match mask_kind {
            rlx_ir::op::MaskKind::Custom => {}
            rlx_ir::op::MaskKind::Bias if rlx_ir::env::flag("RLX_METAL_GQA_BLOCK_BIAS") => {}
            _ => continue,
        }
        if node.inputs.len() != 4 || num_heads == 0 || head_dim == 0 || head_dim > 256 {
            continue;
        }
        let (q_id, k_rep_id, v_rep_id, mask_id) = (
            node.inputs[0],
            node.inputs[1],
            node.inputs[2],
            node.inputs[3],
        );
        let Some(q_dims) = static_dims(&g.node(q_id).shape) else { continue };
        let Some(k_dims) = static_dims(&g.node(k_rep_id).shape) else { continue };
        let Some(v_dims) = static_dims(&g.node(v_rep_id).shape) else { continue };
        let Some(o_dims) = static_dims(&node.shape) else { continue };
        if q_dims.len() != 3 || k_dims.len() != 3 || v_dims != k_dims || o_dims != q_dims {
            continue;
        }
        let (batch, sq, q_dim) = (q_dims[0], q_dims[1], q_dims[2]);
        let total = k_dims[1];
        if batch == 0 || sq == 0 || total == 0 || q_dim != num_heads * head_dim {
            continue;
        }
        let Some((k_all, nkv_k)) = unwrap_repeat_kv(g, k_rep_id, batch, total, num_heads, head_dim) else { continue };
        let Some((v_all, nkv_v)) = unwrap_repeat_kv(g, v_rep_id, batch, total, num_heads, head_dim) else { continue };
        if nkv_k != nkv_v || !num_heads.is_multiple_of(nkv_k) {
            continue;
        }
        let kv_dim = nkv_k * head_dim;
        let Some((past_k, blk_k, past_sk, blk_sk)) = unwrap_kv_concat(g, k_all, batch, total, kv_dim) else { continue };
        let Some((past_v, blk_v, past_sv, blk_sv)) = unwrap_kv_concat(g, v_all, batch, total, kv_dim) else { continue };
        if past_sk != past_sv || blk_sk != blk_sv {
            continue;
        }
        let (effective_mask_id, bias_mode, mask_b_stride, bias_h_stride, bias_q_stride) =
            if matches!(mask_kind, rlx_ir::op::MaskKind::Custom) {
                let Some(m_dims) = static_dims(&g.node(mask_id).shape) else { continue };
                let b_str = if (m_dims.as_slice() == [batch, total]
                    || m_dims.as_slice() == [batch, 1, total]
                    || m_dims.as_slice() == [batch, 1, 1, total])
                    && batch > 0
                {
                    if batch == 1 { 0 } else { total }
                } else if m_dims.as_slice() == [1, total]
                    || m_dims.as_slice() == [1, 1, total]
                    || m_dims.as_slice() == [1, 1, 1, total]
                    || m_dims.as_slice() == [total]
                {
                    0
                } else {
                    continue;
                };
                (mask_id, 0u32, b_str, 0usize, 0usize)
            } else {
                // `MaskKind::Bias`: peel optional `Op::Expand` from `[b|1, 1, sq, total]`.
                if sq > 16 {
                    continue;
                }
                let mut cur_mask = mask_id;
                if let Op::Expand { .. } = &g.node(cur_mask).op
                    && g.node(cur_mask).inputs.len() == 1
                {
                    let inner = g.node(cur_mask).inputs[0];
                    if let Some(idims) = static_dims(&g.node(inner).shape)
                        && (idims.as_slice() == [batch, 1, sq, total]
                            || idims.as_slice() == [1, 1, sq, total])
                    {
                        cur_mask = inner;
                    }
                }
                let Some(m_dims) = static_dims(&g.node(cur_mask).shape) else { continue };
                if m_dims.as_slice() == [batch, num_heads, sq, total] {
                    (
                        cur_mask,
                        1u32,
                        if batch == 1 { 0 } else { num_heads * sq * total },
                        sq * total,
                        total,
                    )
                } else if m_dims.as_slice() == [batch, 1, sq, total] {
                    (
                        cur_mask,
                        1u32,
                        if batch == 1 { 0 } else { sq * total },
                        0usize,
                        total,
                    )
                } else if m_dims.as_slice() == [1, 1, sq, total] {
                    (cur_mask, 1u32, 0usize, 0usize, total)
                } else {
                    continue;
                }
            };
        let inputs = vec![q_id, past_k, blk_k, past_v, blk_v, effective_mask_id];
        if inputs.iter().any(|id| id.0 >= node.id.0) {
            continue;
        }
        let scale = score_scale.unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
        let mut attrs = Vec::with_capacity(52);
        for v in [
            batch as u32,
            sq as u32,
            total as u32,
            past_sk as u32,
            blk_sk as u32,
            num_heads as u32,
            nkv_k as u32,
            head_dim as u32,
            mask_b_stride as u32,
            scale.to_bits(),
            bias_mode,
            bias_h_stride as u32,
            bias_q_stride as u32,
        ] {
            attrs.extend_from_slice(&v.to_le_bytes());
        }
        hits.push(Hit { nid: node.id, inputs, attrs });
    }
    let count = hits.len();
    for h in hits {
        let nd = &mut g.nodes_mut()[h.nid.0 as usize];
        nd.op = Op::Custom {
            name: NAME_GQA_BLOCK_ATTN.into(),
            num_inputs: 6,
            attrs: h.attrs,
        };
        nd.inputs = h.inputs;
    }
    count
}

fn rewrite_unwrap_attention_repeat_kv(g: &mut Graph) -> usize {
    if rlx_ir::env::var("RLX_METAL_UNWRAP_ATTN_REPEAT_KV").as_deref() == Some("0") {
        return 0;
    }
    let mut hits: Vec<(NodeId, NodeId, NodeId)> = Vec::new();
    for node in g.nodes() {
        let Op::Attention {
            num_heads,
            head_dim,
            v_head_dim: None,
            ..
        } = node.op
        else {
            continue;
        };
        if !(node.inputs.len() == 3 || node.inputs.len() == 4) || num_heads == 0 || head_dim == 0 {
            continue;
        }
        let (q_id, k_id, v_id) = (node.inputs[0], node.inputs[1], node.inputs[2]);
        let Some(q_dims) = static_dims(&g.node(q_id).shape) else { continue };
        let Some(k_dims) = static_dims(&g.node(k_id).shape) else { continue };
        let Some(v_dims) = static_dims(&g.node(v_id).shape) else { continue };
        if q_dims.len() != 3 || k_dims.len() != 3 || v_dims != k_dims {
            continue;
        }
        let batch = q_dims[0];
        let total = k_dims[1];
        if batch == 0
            || total == 0
            || k_dims[0] != batch
            || q_dims[2] != num_heads * head_dim
            || k_dims[2] != num_heads * head_dim
        {
            continue;
        }
        let Some((k_all, nkv_k)) = unwrap_repeat_kv(g, k_id, batch, total, num_heads, head_dim) else {
            continue;
        };
        let Some((v_all, nkv_v)) = unwrap_repeat_kv(g, v_id, batch, total, num_heads, head_dim) else {
            continue;
        };
        if nkv_k == nkv_v
            && nkv_k > 0
            && nkv_k < num_heads
            && num_heads.is_multiple_of(nkv_k)
            && k_all != k_id
            && v_all != v_id
            && k_all.0 < node.id.0
            && v_all.0 < node.id.0
        {
            hits.push((node.id, k_all, v_all));
        }
    }
    let count = hits.len();
    for (nid, k_all, v_all) in hits {
        let nd = &mut g.nodes_mut()[nid.0 as usize];
        nd.inputs[1] = k_all;
        nd.inputs[2] = v_all;
    }
    count
}

// ── 13. Fused Dynamic Depthwise Block Conv1d (`DFlash2` `emit_dyn_conv`) ─────

#[repr(C)]
#[derive(Clone, Copy)]
struct DynConvParams {
    x_off: u64,
    d_off: u64,
    b_off: u64,
    out_off: u64,
    b_dim: u32,
    s: u32,
    h: u32,
    k: u32,
    ng: u32,
    gsz: u32,
    side: u32,
    _pad: u32,
}

#[derive(Debug)]
struct DynConvKernel;

impl MetalGpuKernel for DynConvKernel {
    fn name(&self) -> &str { NAME_DYN_CONV }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { true }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let p = &pipes()?.dyn_conv;
        let (xb, xo) = d.resolve_off(d.inputs[0].0);
        let (db, doff) = d.resolve_off(d.inputs[1].0);
        let (bb, bo) = d.resolve_off(d.inputs[2].0);
        let (ob, oo) = d.resolve_off(d.output.0);
        let b_dim = read_u32(d.attrs, 0);
        let s = read_u32(d.attrs, 1);
        let h = read_u32(d.attrs, 2);
        let params = DynConvParams {
            x_off: xo as u64,
            d_off: doff as u64,
            b_off: bo as u64,
            out_off: oo as u64,
            b_dim,
            s,
            h,
            k: read_u32(d.attrs, 3),
            ng: read_u32(d.attrs, 4),
            gsz: read_u32(d.attrs, 5),
            side: read_u32(d.attrs, 6),
            _pad: 0,
        };
        let rows = (b_dim as u64) * (s as u64);
        d.encoder.set_compute_pipeline_state(p);
        d.encoder.set_buffer(0, Some(xb), 0);
        d.encoder.set_buffer(1, Some(db), 0);
        d.encoder.set_buffer(2, Some(bb), 0);
        d.encoder.set_buffer(3, Some(ob), 0);
        d.encoder.set_bytes(4, std::mem::size_of::<DynConvParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_threads(
            MTLSize { width: h as u64, height: rows, depth: 1 },
            MTLSize { width: (h as u64).clamp(1, 256), height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let p = &pipes()?.dyn_conv_icb;
        let (xb, xo) = icb_resolve(d, d.inputs[0].0);
        let (db, doff) = icb_resolve(d, d.inputs[1].0);
        let (bb, bo) = icb_resolve(d, d.inputs[2].0);
        let (ob, oo) = icb_resolve(d, d.output.0);
        let b_dim = read_u32(d.attrs, 0);
        let s = read_u32(d.attrs, 1);
        let h = read_u32(d.attrs, 2);
        let params = DynConvParams {
            x_off: xo as u64,
            d_off: doff as u64,
            b_off: bo as u64,
            out_off: oo as u64,
            b_dim,
            s,
            h,
            k: read_u32(d.attrs, 3),
            ng: read_u32(d.attrs, 4),
            gsz: read_u32(d.attrs, 5),
            side: read_u32(d.attrs, 6),
            _pad: 0,
        };
        let rows = (b_dim as u64) * (s as u64);
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(p);
        d.cmd.set_kernel_buffer(0, Some(xb), 0);
        d.cmd.set_kernel_buffer(1, Some(db), 0);
        d.cmd.set_kernel_buffer(2, Some(bb), 0);
        d.cmd.set_kernel_buffer(3, Some(ob), 0);
        d.cmd.set_kernel_buffer(4, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threads(
            MTLSize { width: h as u64, height: rows, depth: 1 },
            MTLSize { width: (h as u64).clamp(1, 256), height: 1, depth: 1 },
        );
        Ok(true)
    }
}

struct DynConvTerm {
    x_opt: Option<NodeId>,
    delta: NodeId,
    base: NodeId,
    b: usize,
    s: usize,
    h: usize,
    k: usize,
    ng: usize,
    gsz: usize,
    side: usize,
    tap: usize,
}

fn parse_dyn_conv_w(
    g: &Graph,
    w_id: NodeId,
    expected_dims: &[usize],
) -> Option<(NodeId, NodeId, usize, usize, usize, usize, usize)> {
    let (wa, wb) = bin_pair(g, w_id, BinaryOp::Add)?;
    let (b, s, h) = (expected_dims[0], expected_dims[1], expected_dims[2]);
    let try_pair = |dt_cand: NodeId, bt_cand: NodeId| -> Option<(NodeId, NodeId, usize, usize, usize, usize, usize)> {
        let bt_r = g.node(unwrap_expand(g, bt_cand));
        let Op::Reshape { .. } = bt_r.op else { return None };
        if bt_r.inputs.len() != 1 || static_dims(&bt_r.shape)?.as_slice() != [h] {
            return None;
        }
        let bt_s1 = g.node(bt_r.inputs[0]);
        let Op::Slice { axis: 1, start: tap, len: 1, step: 1 } = bt_s1.op else { return None };
        if bt_s1.inputs.len() != 1 { return None; }
        let bt_s0 = g.node(bt_s1.inputs[0]);
        let Op::Slice { axis: 0, start: side, len: 1, step: 1 } = bt_s0.op else { return None };
        if bt_s0.inputs.len() != 1 { return None };
        let base_id = bt_s0.inputs[0];
        let base_dims = static_dims(&g.node(base_id).shape)?;
        if base_dims.len() != 3 || base_dims[0] != 2 || base_dims[2] != h || base_dims[1] == 0 {
            return None;
        }
        let k = base_dims[1];

        let dt_r2 = g.node(dt_cand);
        let Op::Reshape { .. } = dt_r2.op else { return None };
        if dt_r2.inputs.len() != 1 || static_dims(&dt_r2.shape)?.as_slice() != [b, s, h] {
            return None;
        }
        let dt_exp = g.node(dt_r2.inputs[0]);
        let Op::Expand { .. } = dt_exp.op else { return None };
        if dt_exp.inputs.len() != 1 { return None; }
        let exp_dims = static_dims(&dt_exp.shape)?;
        if exp_dims.len() != 4 || exp_dims[0] != b || exp_dims[1] != s || exp_dims[2] == 0 || exp_dims[3] == 0 {
            return None;
        }
        let (ng, gsz) = (exp_dims[2], exp_dims[3]);
        if ng * gsz != h { return None; }
        let dt_r1 = g.node(dt_exp.inputs[0]);
        let Op::Reshape { .. } = dt_r1.op else { return None };
        if dt_r1.inputs.len() != 1 || static_dims(&dt_r1.shape)?.as_slice() != [b, s, ng, 1] {
            return None;
        }
        let dt_s3 = g.node(dt_r1.inputs[0]);
        let Op::Slice { axis: 3, start: tap2, len: 1, step: 1 } = dt_s3.op else { return None };
        if dt_s3.inputs.len() != 1 || tap2 != tap { return None; }
        let dt_s2 = g.node(dt_s3.inputs[0]);
        let Op::Slice { axis: 2, start: side2, len: 1, step: 1 } = dt_s2.op else { return None };
        if dt_s2.inputs.len() != 1 || side2 != side { return None; }
        let dt_r0 = g.node(dt_s2.inputs[0]);
        let Op::Reshape { .. } = dt_r0.op else { return None };
        if dt_r0.inputs.len() != 1 || static_dims(&dt_r0.shape)?.as_slice() != [b, s, 2, k, ng] {
            return None;
        }
        let delta_id = dt_r0.inputs[0];
        let d_dims = static_dims(&g.node(delta_id).shape)?;
        if d_dims != [b, s, 2 * k * ng] {
            return None;
        }
        Some((delta_id, base_id, k, ng, gsz, side, tap))
    };
    try_pair(wa, wb).or_else(|| try_pair(wb, wa))
}

fn parse_dyn_conv_term(g: &Graph, term_id: NodeId) -> Option<DynConvTerm> {
    let t_dims = static_dims(&g.node(term_id).shape)?;
    if t_dims.len() != 3 || t_dims[0] == 0 || t_dims[1] == 0 || t_dims[2] == 0 {
        return None;
    }
    let (b, s, h) = (t_dims[0], t_dims[1], t_dims[2]);
    let (ma, mb) = bin_pair(g, term_id, BinaryOp::Mul)?;
    let try_order = |w_id: NodeId, sh_id: NodeId| -> Option<DynConvTerm> {
        let (delta, base, k, ng, gsz, side, tap) = parse_dyn_conv_w(g, w_id, &t_dims)?;
        let sh_dims = static_dims(&g.node(sh_id).shape)?;
        if sh_dims != t_dims {
            return None;
        }
        let x_opt = if tap == 0 {
            Some(sh_id)
        } else if tap < s {
            let pad_n = g.node(sh_id);
            let Op::Pad { pads, mode: rlx_ir::op::PadMode::Constant(v) } = &pad_n.op else { return None };
            if pad_n.inputs.len() != 1 || *v != 0.0 || pads.as_slice() != [[0, 0], [tap, 0], [0, 0]] {
                return None;
            }
            let sl_n = g.node(pad_n.inputs[0]);
            let Op::Slice { axis: 1, start: 0, len, step: 1 } = sl_n.op else { return None };
            if sl_n.inputs.len() != 1 || len != s - tap {
                return None;
            }
            let x_id = sl_n.inputs[0];
            if static_dims(&g.node(x_id).shape)?.as_slice() != [b, s, h] {
                return None;
            }
            Some(x_id)
        } else {
            let z_n = g.node(sh_id);
            let Op::Constant { data } = &z_n.op else { return None };
            if data.as_chunks::<4>().0.iter().any(|c| f32::from_le_bytes(*c) != 0.0) {
                return None;
            }
            None
        };
        Some(DynConvTerm { x_opt, delta, base, b, s, h, k, ng, gsz, side, tap })
    };
    try_order(ma, mb).or_else(|| try_order(mb, ma))
}

fn rewrite_dyn_conv(g: &mut Graph) -> usize {
    let cons = build_consumers(g);
    struct Hit {
        nid: NodeId,
        inputs: Vec<NodeId>,
        attrs: Vec<u8>,
    }
    let mut hits = Vec::new();
    for node in g.nodes() {
        let mut root_term_opt = None;
        let mut prev_cur = None;
        if let Some(t0) = parse_dyn_conv_term(g, node.id) {
            if t0.k == 1 && t0.tap == 0 && let Some(x) = t0.x_opt {
                root_term_opt = Some((t0, x));
            }
        } else if let Some((aa, ab)) = bin_pair(g, node.id, BinaryOp::Add) {
            let mut found = None;
            for (prev_c, term_c) in [(aa, ab), (ab, aa)] {
                if let Some(tk) = parse_dyn_conv_term(g, term_c)
                    && tk.k >= 2
                    && tk.tap + 1 == tk.k
                {
                    let mut cur = prev_c;
                    let mut x_found = tk.x_opt;
                    let mut ok = true;
                    for expect_tap in (1..tk.k - 1).rev() {
                        if cons[cur.0 as usize].len() != 1 {
                            ok = false;
                            break;
                        }
                        let Some((pa, pb)) = bin_pair(g, cur, BinaryOp::Add) else {
                            ok = false;
                            break;
                        };
                        let mut step_hit = None;
                        for (np, nt) in [(pa, pb), (pb, pa)] {
                            if let Some(t) = parse_dyn_conv_term(g, nt)
                                && t.tap == expect_tap
                                && t.k == tk.k
                                && t.side == tk.side
                                && t.delta == tk.delta
                                && t.base == tk.base
                                && t.b == tk.b
                                && t.s == tk.s
                                && t.h == tk.h
                                && t.ng == tk.ng
                                && t.gsz == tk.gsz
                                && (t.x_opt.is_none() || x_found.is_none() || t.x_opt == x_found)
                            {
                                step_hit = Some((np, t.x_opt));
                                break;
                            }
                        }
                        let Some((np, xo)) = step_hit else {
                            ok = false;
                            break;
                        };
                        if xo.is_some() {
                            x_found = xo;
                        }
                        cur = np;
                    }
                    if ok && cons[cur.0 as usize].len() == 1
                        && let Some(t0) = parse_dyn_conv_term(g, cur)
                        && t0.tap == 0
                        && t0.k == tk.k
                        && t0.side == tk.side
                        && t0.delta == tk.delta
                        && t0.base == tk.base
                        && t0.b == tk.b
                        && t0.s == tk.s
                        && t0.h == tk.h
                        && t0.ng == tk.ng
                        && t0.gsz == tk.gsz
                        && let Some(x0) = t0.x_opt
                        && x_found.is_none_or(|xf| xf == x0)
                    {
                        found = Some((tk, x0));
                        break;
                    }
                }
            }
            if let Some(pair) = found {
                root_term_opt = Some(pair);
                prev_cur = Some(node.id);
            }
        }
        let _ = prev_cur;
        let Some((tk, x_id)) = root_term_opt else { continue };
        let inputs = vec![x_id, tk.delta, tk.base];
        if inputs.iter().any(|id| id.0 >= node.id.0) {
            continue;
        }
        let mut attrs = Vec::with_capacity(28);
        for v in [
            tk.b as u32,
            tk.s as u32,
            tk.h as u32,
            tk.k as u32,
            tk.ng as u32,
            tk.gsz as u32,
            tk.side as u32,
        ] {
            attrs.extend_from_slice(&v.to_le_bytes());
        }
        hits.push(Hit { nid: node.id, inputs, attrs });
    }
    let count = hits.len();
    for h in hits {
        let nd = &mut g.nodes_mut()[h.nid.0 as usize];
        nd.op = Op::Custom {
            name: NAME_DYN_CONV.into(),
            num_inputs: 3,
            attrs: h.attrs,
        };
        nd.inputs = h.inputs;
    }
    count
}

// ── 14. Fused BF16 Logits + Base/Bias + Softcap + ArgMax (`DSpark` Markov) ──

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16BsaParams {
    x_off: u64,
    w_off: u64,
    br_off: u64,
    wb_off: u64,
    out_off: u64,
    rank: u32,
    n: u32,
    inv_cap: f32,
    cap: f32,
    n_tg: u32,
    _pad: u32,
}

#[derive(Debug)]
struct Bf16BiasSoftcapArgmaxKernel;

impl MetalGpuKernel for Bf16BiasSoftcapArgmaxKernel {
    fn name(&self) -> &str { NAME_BF16_BIAS_SOFTCAP_ARGMAX }
    fn supports_icb(&self) -> bool { true }
    fn supports_64bit_offsets(&self) -> bool { true }
    fn io_pure_output(&self) -> bool { false }
    fn icb_cmd_count(&self, _attrs: &[u8]) -> u64 { 2 }
    fn icb_internal_barriers(&self, _attrs: &[u8]) -> u64 { 1 }
    fn io_scratch_tag(&self, _attrs: &[u8]) -> Option<u64> { Some(13) }
    fn icb_resources(&self) -> Vec<&'static crate::mtl::Buffer> {
        argmax_scratch().ok().into_iter().collect()
    }
    fn encode(&self, d: &MetalGpuDispatch) -> Result<(), String> {
        let ps = pipes()?;
        let scr = argmax_scratch()?;
        let (xb, xo) = d.resolve_off(d.inputs[0].0);
        let (wb, wo) = d.resolve_off(d.inputs[1].0);
        let (brb, bro) = d.resolve_off(d.inputs[2].0);
        let (wbb, wbo) = d.resolve_off(d.inputs[3].0);
        let (ob, oo) = d.resolve_off(d.output.0);
        let rank = read_u32(d.attrs, 0);
        let n = read_u32(d.attrs, 1);
        let inv_cap = read_f32(d.attrs, 2);
        let cap = read_f32(d.attrs, 3);
        let n_tg = n.div_ceil(8).clamp(1, 256);
        let params = Bf16BsaParams {
            x_off: xo as u64,
            w_off: wo as u64,
            br_off: bro as u64,
            wb_off: wbo as u64,
            out_off: oo as u64,
            rank,
            n,
            inv_cap,
            cap,
            n_tg,
            _pad: 0,
        };
        d.encoder.set_compute_pipeline_state(&ps.bf16_bsa_p1);
        d.encoder.set_buffer(0, Some(xb), 0);
        d.encoder.set_buffer(1, Some(wb), 0);
        d.encoder.set_buffer(2, Some(brb), 0);
        d.encoder.set_buffer(3, Some(wbb), 0);
        d.encoder.set_buffer(4, Some(scr), 0);
        d.encoder.set_bytes(5, std::mem::size_of::<Bf16BsaParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: n_tg as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        d.encoder.memory_barrier_buffers();
        d.encoder.set_compute_pipeline_state(&ps.bf16_bsa_p2);
        d.encoder.set_buffer(0, Some(scr), 0);
        d.encoder.set_buffer(1, Some(ob), 0);
        d.encoder.set_bytes(2, std::mem::size_of::<Bf16BsaParams>() as u64, &params as *const _ as *const _);
        d.encoder.dispatch_thread_groups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Ok(())
    }
    fn encode_icb(&self, d: &MetalIcbDispatch) -> Result<bool, String> {
        let ps = pipes()?;
        let scr = argmax_scratch()?;
        let (xb, xo) = icb_resolve(d, d.inputs[0].0);
        let (wb, wo) = icb_resolve(d, d.inputs[1].0);
        let (brb, bro) = icb_resolve(d, d.inputs[2].0);
        let (wbb, wbo) = icb_resolve(d, d.inputs[3].0);
        let (ob, oo) = icb_resolve(d, d.output.0);
        let rank = read_u32(d.attrs, 0);
        let n = read_u32(d.attrs, 1);
        let inv_cap = read_f32(d.attrs, 2);
        let cap = read_f32(d.attrs, 3);
        let n_tg = n.div_ceil(8).clamp(1, 256);
        let params = Bf16BsaParams {
            x_off: xo as u64,
            w_off: wo as u64,
            br_off: bro as u64,
            wb_off: wbo as u64,
            out_off: oo as u64,
            rank,
            n,
            inv_cap,
            cap,
            n_tg,
            _pad: 0,
        };
        write_constants(d, &params);
        d.cmd.set_compute_pipeline_state(&ps.bf16_bsa_p1_icb);
        d.cmd.set_kernel_buffer(0, Some(xb), 0);
        d.cmd.set_kernel_buffer(1, Some(wb), 0);
        d.cmd.set_kernel_buffer(2, Some(brb), 0);
        d.cmd.set_kernel_buffer(3, Some(wbb), 0);
        d.cmd.set_kernel_buffer(4, Some(scr), 0);
        d.cmd.set_kernel_buffer(5, Some(d.constants), d.cb_off as u64);
        d.cmd.concurrent_dispatch_threadgroups(
            MTLSize { width: n_tg as u64, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        let (c1, cb1) = d.cmd_at(1);
        c1.set_barrier();
        write_constants_at(d, cb1, &params);
        c1.set_compute_pipeline_state(&ps.bf16_bsa_p2_icb);
        c1.set_kernel_buffer(0, Some(scr), 0);
        c1.set_kernel_buffer(1, Some(ob), 0);
        c1.set_kernel_buffer(2, Some(d.constants), cb1 as u64);
        c1.concurrent_dispatch_threadgroups(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Ok(true)
    }
}

fn rewrite_bf16_bias_softcap_argmax(g: &mut Graph) -> usize {
    struct Hit {
        nid: NodeId,
        inputs: Vec<NodeId>,
        attrs: Vec<u8>,
    }
    let mut hits = Vec::new();
    for node in g.nodes() {
        let Op::ArgMax { axis: 1, keep_dim: false } = node.op else { continue };
        let Some(&scores_id) = node.inputs.first() else { continue };
        let Some((th_id, cap)) = bin_with_scalar(g, scores_id, BinaryOp::Mul, true) else { continue };
        let th_n = g.node(th_id);
        if !matches!(th_n.op, Op::Activation(Activation::Tanh)) || th_n.inputs.len() != 1 {
            continue;
        }
        let Some((raw_id, inv_cap)) = bin_with_scalar(g, th_n.inputs[0], BinaryOp::Mul, true) else { continue };
        let Some((ra, rb)) = bin_pair(g, raw_id, BinaryOp::Add) else { continue };
        let mut matched = None;
        for (mm_cand, bias_sum) in [(ra, rb), (rb, ra)] {
            let mm_n = g.node(mm_cand);
            let Op::DequantMatMul { scheme: rlx_ir::quant::QuantScheme::GgufBF16 } = mm_n.op else { continue };
            if mm_n.inputs.len() != 2 { continue };
            let Some(mmd) = static_dims(&mm_n.shape) else { continue };
            if mmd.len() != 2 || mmd[0] != 1 || mmd[1] < 1024 { continue };
            let n = mmd[1];
            let (latent_id, w2_id) = (mm_n.inputs[0], mm_n.inputs[1]);
            let Some(ld) = static_dims(&g.node(latent_id).shape) else { continue };
            if ld.len() != 2 || ld[0] != 1 || ld[1] == 0 || ld[1] > 2048 || !ld[1].is_multiple_of(4) {
                continue;
            }
            let rank = ld[1];
            let w2_s = &g.node(w2_id).shape;
            if w2_s.dtype() != DType::U8 || w2_s.num_elements() != Some(2 * rank * n) {
                continue;
            }
            let Some((ba, bb)) = bin_pair(g, bias_sum, BinaryOp::Add) else { continue };
            let ok_bias_shape = |id: NodeId| {
                static_dims(&g.node(id).shape)
                    .is_some_and(|d| d.as_slice() == [1, n] || d.as_slice() == [n])
            };
            if !ok_bias_shape(ba) || !ok_bias_shape(bb) {
                continue;
            }
            matched = Some((latent_id, w2_id, ba, bb, rank, n));
            break;
        }
        let Some((latent_id, w2_id, br_id, wb_id, rank, n)) = matched else { continue };
        let inputs = vec![latent_id, w2_id, br_id, wb_id];
        if inputs.iter().any(|id| id.0 >= node.id.0) {
            continue;
        }
        let mut attrs = Vec::with_capacity(16);
        for v in [rank as u32, n as u32, inv_cap.to_bits(), cap.to_bits()] {
            attrs.extend_from_slice(&v.to_le_bytes());
        }
        hits.push(Hit { nid: node.id, inputs, attrs });
    }
    let count = hits.len();
    for h in hits {
        let nd = &mut g.nodes_mut()[h.nid.0 as usize];
        nd.op = Op::Custom {
            name: NAME_BF16_BIAS_SOFTCAP_ARGMAX.into(),
            num_inputs: 4,
            attrs: h.attrs,
        };
        nd.inputs = h.inputs;
    }
    count
}

fn rewrite_trivial_transpose(g: &mut Graph) -> usize {
    let mut hits = Vec::new();
    for node in g.nodes() {
        let Op::Transpose { perm } = &node.op else { continue };
        if node.inputs.len() != 1 { continue; }
        let Some(dims) = static_dims(&g.node(node.inputs[0]).shape) else { continue };
        if dims.len() != perm.len() { continue; }
        let mut prev: Option<usize> = None;
        let mut trivial = true;
        for &p in perm {
            if dims[p] > 1 {
                if prev.is_some_and(|q| p < q) {
                    trivial = false;
                    break;
                }
                prev = Some(p);
            }
        }
        if trivial {
            let new_shape: Vec<i64> = perm.iter().map(|&p| dims[p] as i64).collect();
            hits.push((node.id, new_shape));
        }
    }
    let count = hits.len();
    for (nid, new_shape) in hits {
        g.nodes_mut()[nid.0 as usize].op = Op::Reshape { new_shape };
    }
    count
}

/// Apply all pure-IR structural fusions on `graph`, returning the rewritten graph
/// ready for dead-code elimination and `fused_ew`.
pub(crate) fn fuse(mut graph: Graph) -> Graph {
    ensure_registered();
    if rlx_ir::env::var("RLX_METAL_FUSE_DECODE").as_deref() == Some("0") {
        return graph;
    }
    let verbose = rlx_ir::env::var("RLX_VERBOSE")
        .is_some_and(|v| !v.is_empty() && v != "0");
    let _n_tr = rewrite_trivial_transpose(&mut graph);
    hoist_params_and_consts(&mut graph);
    let n_gqa = rewrite_rel_bias_gqa(&mut graph);
    let n_ar = rewrite_ar_mix(&mut graph);
    let n_conv = rewrite_sconv(&mut graph);
    let n_clip = rewrite_l2_clip(&mut graph);
    let n_sram = fuse_sconv_res_ar_mix(&mut graph);
    let n_post_wn = fuse_ar_mix_post_wnorm(&mut graph);
    let n_kvn = fuse_kv_conv_norm(&mut graph);
    let n_clip2 = rewrite_scale_l2_clip_x2(&mut graph);
    let n_route = rewrite_moe_route(&mut graph);
    let n_sw = rewrite_moe_swiglu(&mut graph);
    let n_w2r = rewrite_moe_w2_reduce(&mut graph);
    let (n_ga, n_gd) = rewrite_gated_control(&mut graph);
    let n_gx3 = fuse_gated_control_x3(&mut graph);
    if n_gx3 > 0 {
        topo_sort_after_inputs(&mut graph);
    }
    let n_wn = rewrite_wnorm(&mut graph);
    let n_wn3 = fuse_wnorm_x3(&mut graph);
    let n_gqa_blk = rewrite_gqa_block_attn(&mut graph);
    let n_unwrap_rk = rewrite_unwrap_attention_repeat_kv(&mut graph);
    let n_dconv = rewrite_dyn_conv(&mut graph);
    let n_bsa = rewrite_bf16_bias_softcap_argmax(&mut graph);
    let n_am = rewrite_argmax_rows(&mut graph);
    topo_sort_after_inputs(&mut graph);
    if verbose && (n_gqa == 0 || n_ar == 0 || n_conv == 0 || n_sram == 0 || n_kvn == 0 || n_clip2 == 0 || n_ga == 0 || n_wn3 < 20) {
        trace_misses(&graph, n_gqa, n_ar, n_conv, n_sram, n_kvn, n_clip2, n_ga, n_wn3);
    }
    if verbose && (n_gqa + n_ar + n_conv + n_clip + n_sram + n_kvn + n_clip2 + n_route + n_sw + n_w2r + n_ga + n_gd + n_wn + n_wn3 + n_am + n_gqa_blk + n_unwrap_rk + n_dconv + n_bsa > 0) {
        eprintln!(
            "[rlx-metal] pure_ir_match: gqa={n_gqa} ar_mix={n_ar} sconv={n_conv} l2_clip={n_clip} sram={n_sram} post_wn={n_post_wn} kvn={n_kvn} clip2={n_clip2} route={n_route} swiglu={n_sw} w2_red={n_w2r} gate_apply={n_ga} gate_down={n_gd} gate_x3={n_gx3} wnorm={n_wn} wnorm3={n_wn3} argmax={n_am} gqa_blk={n_gqa_blk} unwrap_rk={n_unwrap_rk} dyn_conv={n_dconv} bf16_bsa={n_bsa}"
        );
    }
    graph
}

// ── Metal Shading Language kernels ──────────────────────────────────────────

const MSL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float rlx_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float rlx_tg_sum(float v, threadgroup float* sg, uint tid, uint sgid, uint lane) {
    v = simd_sum(v);
    if (lane == 0u) sg[sgid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float x = (lane < 8u) ? sg[lane] : 0.0f;
        x = simd_sum(x);
        if (lane == 0u) sg[0] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sg[0];
}

struct L2ClipParams {
    ulong x_off;
    ulong s_off;
    ulong out_off;
    uint r;
    uint c;
    float thr;
    float eps;
    uint h_mod;
    uint scale_mode;
};

kernel void rlx_l2_clip(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* s_buf   [[buffer(1)]],
    device uchar*       out_buf [[buffer(2)]],
    constant L2ClipParams& p    [[buffer(3)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg[8];
    if (tg >= p.r) return;
    device const float* row = (device const float*)(x_buf + p.x_off) + (ulong)tg * p.c;
    device float* out = (device float*)(out_buf + p.out_off) + (ulong)tg * p.c;
    device const float* sc_base = (device const float*)(s_buf + p.s_off);
    const uint h = tg % max(p.h_mod, 1u);
    const float s_row = (p.scale_mode == 1u) ? sc_base[h] : 1.0f;
    device const float* s_vec = (p.scale_mode == 2u) ? (sc_base + (ulong)h * p.c) : nullptr;

    if ((p.c & 3u) == 0u && p.c <= 3072u) {
        const uint c4 = p.c >> 2u;
        device const float4* r4 = (device const float4*)row;
        float4 v0 = float4(0.0f), v1 = float4(0.0f), v2 = float4(0.0f);
        float ss = 0.0f;
        if (tid < c4) {
            v0 = r4[tid];
            if (p.scale_mode == 1u) v0 *= s_row;
            else if (p.scale_mode == 2u) v0 *= ((device const float4*)s_vec)[tid];
            ss += (v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w);
        }
        if (tid + 256u < c4) {
            v1 = r4[tid + 256u];
            if (p.scale_mode == 1u) v1 *= s_row;
            else if (p.scale_mode == 2u) v1 *= ((device const float4*)s_vec)[tid + 256u];
            ss += (v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w);
        }
        if (tid + 512u < c4) {
            v2 = r4[tid + 512u];
            if (p.scale_mode == 1u) v2 *= s_row;
            else if (p.scale_mode == 2u) v2 *= ((device const float4*)s_vec)[tid + 512u];
            ss += (v2.x * v2.x + v2.y * v2.y) + (v2.z * v2.z + v2.w * v2.w);
        }
        const float tot = rlx_tg_sum(ss, sg, tid, sgid, lane);
        const float f = min(p.thr / (sqrt(tot) + p.eps), 1.0f);
        device float4* o4 = (device float4*)out;
        if (tid < c4) o4[tid] = v0 * f;
        if (tid + 256u < c4) o4[tid + 256u] = v1 * f;
        if (tid + 512u < c4) o4[tid + 512u] = v2 * f;
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < p.c; i += 256u) {
        float v = row[i];
        if (p.scale_mode == 1u) v *= s_row;
        else if (p.scale_mode == 2u) v *= s_vec[i];
        ss += v * v;
    }
    const float tot = rlx_tg_sum(ss, sg, tid, sgid, lane);
    const float f = min(p.thr / (sqrt(tot) + p.eps), 1.0f);
    for (uint i = tid; i < p.c; i += 256u) {
        float v = row[i];
        if (p.scale_mode == 1u) v *= s_row;
        else if (p.scale_mode == 2u) v *= s_vec[i];
        out[i] = v * f;
    }
}

struct SconvParams {
    ulong x_off;
    ulong w_off;
    ulong st_off;
    ulong dyn_off;
    ulong tail_off;
    ulong out_off;
    uint seq;
    uint c;
    uint heads;
    uint has_dyn;
    uint has_tail;
    float scale;
};

inline float sconv_pad(device const float* x, device const float* state, ulong pos, uint c) {
    return (pos < 3u) ? state[pos * (ulong)c] : x[(pos - 3u) * (ulong)c];
}

kernel void rlx_sconv_causal(
    device const uchar* x_buf    [[buffer(0)]],
    device const uchar* w_buf    [[buffer(1)]],
    device const uchar* st_buf   [[buffer(2)]],
    device const uchar* dyn_buf  [[buffer(3)]],
    device const uchar* tail_buf [[buffer(4)]],
    device uchar*       out_buf  [[buffer(5)]],
    constant SconvParams& p      [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint row = gid.y;
    const uint max_rows = (p.has_tail != 0u) ? (p.seq + 3u) : p.seq;
    if (c >= p.c || row >= max_rows) return;
    device const float* x = (device const float*)(x_buf + p.x_off) + c;
    device const float* state = (device const float*)(st_buf + p.st_off) + c;
    device float* out = (device float*)(out_buf + p.out_off);

    if (row >= p.seq) {
        device const float* tail = (device const float*)(tail_buf + p.tail_off);
        const uint idx = min(uint(max(tail[row - p.seq], 0.0f)), p.seq + 2u);
        out[(ulong)row * p.c + c] = sconv_pad(x, state, idx, p.c);
        return;
    }

    device const float* w = (device const float*)(w_buf + p.w_off) + c;
    const float t0 = w[0u * (ulong)p.c];
    const float t1 = w[1u * (ulong)p.c];
    const float t2 = w[2u * (ulong)p.c];
    const float t3 = w[3u * (ulong)p.c];
    const float h0 = sconv_pad(x, state, row, p.c);
    const float h1 = sconv_pad(x, state, row + 1u, p.c);
    const float h2 = sconv_pad(x, state, row + 2u, p.c);
    const float cur = sconv_pad(x, state, row + 3u, p.c);
    float acc = cur;
    acc = acc + h0 * t0;
    acc = acc + h1 * t1;
    acc = acc + h2 * t2;
    acc = acc + cur * t3;
    if (p.has_dyn != 0u) {
        const uint hd = p.c / max(p.heads, 1u);
        device const float* d = (device const float*)(dyn_buf + p.dyn_off)
            + ((ulong)row * p.heads + (c / hd)) * 4u;
        acc = acc + cur * d[0];
        acc = acc + h2  * d[1];
        acc = acc + h1  * d[2];
        acc = acc + h0  * d[3];
    }
    out[(ulong)row * p.c + c] = acc * p.scale;
}

struct ArMixParams {
    ulong q_off;
    ulong g_off;
    ulong b_off;
    ulong out_off;
    ulong s_offs[8];
    ulong nw_offs[4];
    ulong nb_offs[4];
    uint seq;
    uint h;
    uint n;
    uint nq;
    float eps;
    float inv_scale;
    uint norm_mask;
    float norm_eps;
};

kernel void rlx_ar_mix(
    device const uchar* q_buf   [[buffer(0)]],
    device const uchar* g_buf   [[buffer(1)]],
    device const uchar* b_buf   [[buffer(2)]],
    device uchar*       out_buf [[buffer(3)]],
    device const uchar* s0_buf  [[buffer(4)]],
    device const uchar* s1_buf  [[buffer(5)]],
    device const uchar* s2_buf  [[buffer(6)]],
    device const uchar* s3_buf  [[buffer(7)]],
    device const uchar* s4_buf  [[buffer(8)]],
    device const uchar* s5_buf  [[buffer(9)]],
    device const uchar* s6_buf  [[buffer(10)]],
    device const uchar* s7_buf  [[buffer(11)]],
    device const uchar* nw0_buf [[buffer(12)]],
    device const uchar* nw1_buf [[buffer(13)]],
    device const uchar* nw2_buf [[buffer(14)]],
    device const uchar* nw3_buf [[buffer(15)]],
    device const uchar* nb0_buf [[buffer(16)]],
    device const uchar* nb1_buf [[buffer(17)]],
    device const uchar* nb2_buf [[buffer(18)]],
    device const uchar* nb3_buf [[buffer(19)]],
    constant ArMixParams& p     [[buffer(20)]],
    uint g    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_m[8][8];
    threadgroup float dinv[8];
    threadgroup float lv[8];
    threadgroup float wv[8];
    const uint r = g / max(p.nq, 1u);
    const uint qown = g - r * p.nq;
    if (r >= p.seq) return;

    device const uchar* sbufs[8] = {
        s0_buf, s1_buf, s2_buf, s3_buf, s4_buf, s5_buf, s6_buf, s7_buf
    };
    device const float* S[8];
    const ulong base = (ulong)r * p.h;
    for (uint j = 0u; j < p.n; ++j) {
        S[j] = (device const float*)(sbufs[j] + p.s_offs[j]) + base;
    }
    device const float* qi = (device const float*)(q_buf + p.q_off) + (ulong)qown * p.h;
    device const float* gv = (device const float*)(g_buf + p.g_off);
    device const float* bv = (device const float*)(b_buf + p.b_off);
    device float* out = (device float*)(out_buf + p.out_off) + (ulong)g * p.h;

    if ((p.h & 3u) == 0u && p.h <= 3072u && p.n <= 5u) {
        const uint n4 = p.h >> 2u;
        device float4* o4 = (device float4*)out;
        device const float4* g4 = (device const float4*)gv;
        device const float4* b4 = (device const float4*)bv;
        device const float4* q4 = (device const float4*)qi;
        float4 sreg[5][3];
        float ss[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
            for (uint j = 0u; j < p.n; ++j) {
                const float4 v = ((device const float4*)S[j])[c4];
                sreg[j][kc] = v;
                ss[j] += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
            }
        }
        for (uint j = 0u; j < p.n; ++j) {
            const float pr = simd_sum(ss[j]);
            if (lane == 0u) sg_m[j][sgid] = pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.n) {
            float t = sg_m[tid][0];
            for (uint s = 1u; s < 8u; ++s) t += sg_m[tid][s];
            dinv[tid] = rsqrt(t / float(p.h) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 oreg[3];
        if (p.n == 1u) {
            const float d0 = dinv[0];
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                oreg[kc] = (sreg[0][kc] * d0) * g4[c4] + b4[c4];
            }
        } else {
            float4 gv4[3];
            float4 bv4[3];
            float ldot[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                const float4 gc = g4[c4];
                const float4 bc = b4[c4];
                const float4 qc = q4[c4];
                gv4[kc] = gc;
                bv4[kc] = bc;
                for (uint j = 0u; j < p.n; ++j) {
                    const float4 zn = (sreg[j][kc] * dinv[j]) * gc + bc;
                    const float4 p4 = zn * qc;
                    ldot[j] += (p4.x + p4.y) + (p4.z + p4.w);
                }
            }
            for (uint j = 0u; j < p.n; ++j) {
                const float pr = simd_sum(ldot[j]);
                if (lane == 0u) sg_m[j][sgid] = pr;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < p.n) {
                float t = sg_m[tid][0];
                for (uint s = 1u; s < 8u; ++s) t += sg_m[tid][s];
                lv[tid] = t * p.inv_scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float mx = lv[0];
                for (uint j = 1u; j < p.n; ++j) mx = max(mx, lv[j]);
                float sm = 0.0f;
                for (uint j = 0u; j < p.n; ++j) {
                    const float e = exp(lv[j] - mx);
                    wv[j] = e;
                    sm += e;
                }
                const float inv = 1.0f / sm;
                for (uint j = 0u; j < p.n; ++j) wv[j] *= inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                const float4 gc = gv4[kc];
                const float4 bc = bv4[kc];
                float4 acc = float4(0.0f);
                for (uint j = 0u; j < p.n; ++j) {
                    const float4 zn = (sreg[j][kc] * dinv[j]) * gc + bc;
                    acc = fma(float4(wv[j]), zn, acc);
                }
                oreg[kc] = acc;
            }
        }
        if ((p.norm_mask & (1u << qown)) != 0u) {
            float ss_o = 0.0f;
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                const float4 v = oreg[kc];
                ss_o += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
            }
            const float inv_o = rsqrt(rlx_tg_sum(ss_o, sg_m[0], tid, sgid, lane) / float(p.h) + p.norm_eps);
            device const uchar* nwb[4] = { nw0_buf, nw1_buf, nw2_buf, nw3_buf };
            device const uchar* nbb[4] = { nb0_buf, nb1_buf, nb2_buf, nb3_buf };
            device const float4* nw4 = (device const float4*)(nwb[qown] + p.nw_offs[qown]);
            device const float4* nb4 = (device const float4*)(nbb[qown] + p.nb_offs[qown]);
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                o4[c4] = (oreg[kc] * inv_o) * nw4[c4] + nb4[c4];
            }
        } else {
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                o4[c4] = oreg[kc];
            }
        }
        return;
    }

    {
        float ss[8];
        for (uint j = 0u; j < p.n; ++j) ss[j] = 0.0f;
        if ((p.h & 3u) == 0u) {
            const uint n4 = p.h >> 2u;
            for (uint i = tid; i < n4; i += 256u) {
                for (uint j = 0u; j < p.n; ++j) {
                    const float4 v = ((device const float4*)S[j])[i];
                    ss[j] += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
                }
            }
        } else {
            for (uint i = tid; i < p.h; i += 256u) {
                for (uint j = 0u; j < p.n; ++j) {
                    const float v = S[j][i];
                    ss[j] += v * v;
                }
            }
        }
        for (uint j = 0u; j < p.n; ++j) {
            const float pr = simd_sum(ss[j]);
            if (lane == 0u) sg_m[j][sgid] = pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.n) {
            float t = sg_m[tid][0];
            for (uint s = 1u; s < 8u; ++s) t += sg_m[tid][s];
            dinv[tid] = rsqrt(t / float(p.h) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.n == 1u) {
        const float d0 = dinv[0];
        device const float* s0 = S[0];
        for (uint c = tid; c < p.h; c += 256u) {
            out[c] = (s0[c] * d0) * gv[c] + bv[c];
        }
        if ((p.norm_mask & (1u << qown)) != 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float ss_o = 0.0f;
            for (uint c = tid; c < p.h; c += 256u) {
                const float v = out[c];
                ss_o = fma(v, v, ss_o);
            }
            const float inv_o = rsqrt(rlx_tg_sum(ss_o, sg_m[0], tid, sgid, lane) / float(p.h) + p.norm_eps);
            device const uchar* nwb[4] = { nw0_buf, nw1_buf, nw2_buf, nw3_buf };
            device const uchar* nbb[4] = { nb0_buf, nb1_buf, nb2_buf, nb3_buf };
            device const float* nwp = (device const float*)(nwb[qown] + p.nw_offs[qown]);
            device const float* nbp = (device const float*)(nbb[qown] + p.nb_offs[qown]);
            for (uint c = tid; c < p.h; c += 256u) {
                out[c] = (out[c] * inv_o) * nwp[c] + nbp[c];
            }
        }
        return;
    }

    float local_dot[8];
    for (uint j = 0u; j < p.n; ++j) local_dot[j] = 0.0f;
    for (uint c = tid; c < p.h; c += 256u) {
        const float qv = qi[c];
        const float gc = gv[c];
        const float bc = bv[c];
        for (uint j = 0u; j < p.n; ++j) {
            const float zn = (S[j][c] * dinv[j]) * gc + bc;
            local_dot[j] = fma(zn, qv, local_dot[j]);
        }
    }
    for (uint j = 0u; j < p.n; ++j) {
        const float pr = simd_sum(local_dot[j]);
        if (lane == 0u) sg_m[j][sgid] = pr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n) {
        float t = sg_m[tid][0];
        for (uint s = 1u; s < 8u; ++s) t += sg_m[tid][s];
        lv[tid] = t * p.inv_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mx = lv[0];
        for (uint j = 1u; j < p.n; ++j) mx = max(mx, lv[j]);
        float sm = 0.0f;
        for (uint j = 0u; j < p.n; ++j) {
            const float e = exp(lv[j] - mx);
            wv[j] = e;
            sm += e;
        }
        const float inv = 1.0f / sm;
        for (uint j = 0u; j < p.n; ++j) wv[j] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((p.h & 3u) == 0u) {
        const uint n4 = p.h >> 2u;
        device float4* o4 = (device float4*)out;
        device const float4* g4 = (device const float4*)gv;
        device const float4* b4 = (device const float4*)bv;
        for (uint c4 = tid; c4 < n4; c4 += 256u) {
            float4 acc = float4(0.0f);
            const float4 gc4 = g4[c4];
            const float4 bc4 = b4[c4];
            for (uint j = 0u; j < p.n; ++j) {
                const float4 sj4 = ((device const float4*)S[j])[c4];
                const float4 zn4 = (sj4 * dinv[j]) * gc4 + bc4;
                acc = fma(float4(wv[j]), zn4, acc);
            }
            o4[c4] = acc;
        }
    } else {
        for (uint c = tid; c < p.h; c += 256u) {
            float acc = 0.0f;
            const float gc = gv[c];
            const float bc = bv[c];
            for (uint j = 0u; j < p.n; ++j) {
                const float zn = (S[j][c] * dinv[j]) * gc + bc;
                acc = fma(wv[j], zn, acc);
            }
            out[c] = acc;
        }
    }
    if ((p.norm_mask & (1u << qown)) != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ss_o = 0.0f;
        for (uint c = tid; c < p.h; c += 256u) {
            const float v = out[c];
            ss_o = fma(v, v, ss_o);
        }
        const float inv_o = rsqrt(rlx_tg_sum(ss_o, sg_m[0], tid, sgid, lane) / float(p.h) + p.norm_eps);
        device const uchar* nwb[4] = { nw0_buf, nw1_buf, nw2_buf, nw3_buf };
        device const uchar* nbb[4] = { nb0_buf, nb1_buf, nb2_buf, nb3_buf };
        device const float* nwp = (device const float*)(nwb[qown] + p.nw_offs[qown]);
        device const float* nbp = (device const float*)(nbb[qown] + p.nb_offs[qown]);
        for (uint c = tid; c < p.h; c += 256u) {
            out[c] = (out[c] * inv_o) * nwp[c] + nbp[c];
        }
    }
}

kernel void rlx_ar_mix_2304(
    device const uchar* q_buf  [[buffer(0)]],
    device const uchar* g_buf  [[buffer(1)]],
    device const uchar* b_buf  [[buffer(2)]],
    device uchar*       out_buf[[buffer(3)]],
    device const uchar* s0_buf [[buffer(4)]],
    device const uchar* s1_buf [[buffer(5)]],
    device const uchar* s2_buf [[buffer(6)]],
    device const uchar* s3_buf [[buffer(7)]],
    device const uchar* s4_buf [[buffer(8)]],
    device const uchar* s5_buf [[buffer(9)]],
    device const uchar* s6_buf [[buffer(10)]],
    device const uchar* s7_buf [[buffer(11)]],
    device const uchar* nw0_buf[[buffer(12)]],
    device const uchar* nw1_buf[[buffer(13)]],
    device const uchar* nw2_buf[[buffer(14)]],
    device const uchar* nw3_buf[[buffer(15)]],
    device const uchar* nb0_buf[[buffer(16)]],
    device const uchar* nb1_buf[[buffer(17)]],
    device const uchar* nb2_buf[[buffer(18)]],
    device const uchar* nb3_buf[[buffer(19)]],
    constant ArMixParams& p    [[buffer(20)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint NSG = 18u;
    const uint qn = max(p.nq, 1u);
    const uint row = tg / qn;
    const uint qown = tg - row * qn;
    if (row >= p.seq || qown >= qn || tid >= 576u) return;
    threadgroup float sg_m[5][NSG];
    threadgroup float dinv[5], wv[5];

    device const uchar* sbufs[5] = { s0_buf, s1_buf, s2_buf, s3_buf, s4_buf };
    const ulong roff = (ulong)row * p.h;
    const float4 v0 = float4(((device const packed_float4*)((device const float*)(sbufs[0] + p.s_offs[0]) + roff))[tid]);
    const float4 v1 = (p.n > 1u) ? float4(((device const packed_float4*)((device const float*)(sbufs[1] + p.s_offs[1]) + roff))[tid]) : float4(0.0f);
    const float4 v2 = (p.n > 2u) ? float4(((device const packed_float4*)((device const float*)(sbufs[2] + p.s_offs[2]) + roff))[tid]) : float4(0.0f);
    const float4 v3 = (p.n > 3u) ? float4(((device const packed_float4*)((device const float*)(sbufs[3] + p.s_offs[3]) + roff))[tid]) : float4(0.0f);
    const float4 v4 = (p.n > 4u) ? float4(((device const packed_float4*)((device const float*)(sbufs[4] + p.s_offs[4]) + roff))[tid]) : float4(0.0f);

    {
        const float p0 = simd_sum((v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w));
        if (lane == 0u) sg_m[0][sgid] = p0;
        if (p.n > 1u) {
            const float p1 = simd_sum((v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w));
            if (lane == 0u) sg_m[1][sgid] = p1;
        }
        if (p.n > 2u) {
            const float p2 = simd_sum((v2.x * v2.x + v2.y * v2.y) + (v2.z * v2.z + v2.w * v2.w));
            if (lane == 0u) sg_m[2][sgid] = p2;
        }
        if (p.n > 3u) {
            const float p3 = simd_sum((v3.x * v3.x + v3.y * v3.y) + (v3.z * v3.z + v3.w * v3.w));
            if (lane == 0u) sg_m[3][sgid] = p3;
        }
        if (p.n > 4u) {
            const float p4 = simd_sum((v4.x * v4.x + v4.y * v4.y) + (v4.z * v4.z + v4.w * v4.w));
            if (lane == 0u) sg_m[4][sgid] = p4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.n) {
            float t = sg_m[tid][0];
            for (uint s = 1u; s < NSG; ++s) t += sg_m[tid][s];
            dinv[tid] = rsqrt(t / float(p.h) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float4 gc = float4(((device const packed_float4*)(g_buf + p.g_off))[tid]);
    const float4 bc = float4(((device const packed_float4*)(b_buf + p.b_off))[tid]);
    device packed_float4* o4 = (device packed_float4*)((device float*)(out_buf + p.out_off) + ((ulong)row * qn + qown) * p.h);
    const float4 z0 = (v0 * dinv[0]) * gc + bc;
    float4 acc = z0;
    if (p.n > 1u) {
        const float4 z1 = (v1 * dinv[1]) * gc + bc;
        const float4 z2 = (p.n > 2u) ? ((v2 * dinv[2]) * gc + bc) : float4(0.0f);
        const float4 z3 = (p.n > 3u) ? ((v3 * dinv[3]) * gc + bc) : float4(0.0f);
        const float4 z4 = (p.n > 4u) ? ((v4 * dinv[4]) * gc + bc) : float4(0.0f);
        const float4 qc = float4(((device const packed_float4*)((device const float*)(q_buf + p.q_off) + (ulong)qown * p.h))[tid]);
        {
            const float l0 = simd_sum(fma(z0.x, qc.x, fma(z0.y, qc.y, fma(z0.z, qc.z, z0.w * qc.w))));
            if (lane == 0u) sg_m[0][sgid] = l0;
            const float l1 = simd_sum(fma(z1.x, qc.x, fma(z1.y, qc.y, fma(z1.z, qc.z, z1.w * qc.w))));
            if (lane == 0u) sg_m[1][sgid] = l1;
            if (p.n > 2u) {
                const float l2 = simd_sum(fma(z2.x, qc.x, fma(z2.y, qc.y, fma(z2.z, qc.z, z2.w * qc.w))));
                if (lane == 0u) sg_m[2][sgid] = l2;
            }
            if (p.n > 3u) {
                const float l3 = simd_sum(fma(z3.x, qc.x, fma(z3.y, qc.y, fma(z3.z, qc.z, z3.w * qc.w))));
                if (lane == 0u) sg_m[3][sgid] = l3;
            }
            if (p.n > 4u) {
                const float l4 = simd_sum(fma(z4.x, qc.x, fma(z4.y, qc.y, fma(z4.z, qc.z, z4.w * qc.w))));
                if (lane == 0u) sg_m[4][sgid] = l4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgid == 0u) {
                float lval = -INFINITY;
                if (lane < p.n) {
                    float t = sg_m[lane][0];
                    for (uint s = 1u; s < NSG; ++s) t += sg_m[lane][s];
                    lval = t * p.inv_scale;
                }
                const float mx = simd_max(lval);
                const float ev = (lane < p.n) ? exp(lval - mx) : 0.0f;
                const float inv = 1.0f / simd_sum(ev);
                if (lane < p.n) wv[lane] = ev * inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc = wv[0] * z0 + wv[1] * z1;
        if (p.n > 2u) acc = fma(float4(wv[2]), z2, acc);
        if (p.n > 3u) acc = fma(float4(wv[3]), z3, acc);
        if (p.n > 4u) acc = fma(float4(wv[4]), z4, acc);
    }
    if ((p.norm_mask & (1u << qown)) != 0u) {
        const float pr_o = simd_sum((acc.x * acc.x + acc.y * acc.y) + (acc.z * acc.z + acc.w * acc.w));
        if (lane == 0u) sg_m[0][sgid] = pr_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = sg_m[0][0];
            for (uint s = 1u; s < NSG; ++s) t += sg_m[0][s];
            dinv[0] = rsqrt(t / float(p.h) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar* nwp = (qown == 0u) ? nw0_buf : ((qown == 1u) ? nw1_buf : ((qown == 2u) ? nw2_buf : nw3_buf));
        device const uchar* nbp = (qown == 0u) ? nb0_buf : ((qown == 1u) ? nb1_buf : ((qown == 2u) ? nb2_buf : nb3_buf));
        const ulong nwo = (qown == 0u) ? p.nw_offs[0] : ((qown == 1u) ? p.nw_offs[1] : ((qown == 2u) ? p.nw_offs[2] : p.nw_offs[3]));
        const ulong nbo = (qown == 0u) ? p.nb_offs[0] : ((qown == 1u) ? p.nb_offs[1] : ((qown == 2u) ? p.nb_offs[2] : p.nb_offs[3]));
        const float4 g_o = float4(((device const packed_float4*)(nwp + nwo))[tid]);
        const float4 b_o = float4(((device const packed_float4*)(nbp + nbo))[tid]);
        acc = (acc * dinv[0]) * g_o + b_o;
    }
    o4[tid] = packed_float4(acc);
}

struct RelGqaParams {
    ulong q_off;
    ulong kn_off;
    ulong vn_off;
    ulong r_off;
    ulong proj_off;
    ulong sink_off;
    ulong gate_off;
    ulong ck_off;
    ulong cv_off;
    ulong mask_off;
    ulong rel_off;
    ulong keep_off;
    ulong out_off;
    uint seq;
    uint heads;
    uint kv;
    uint hd;
    uint dr;
    uint ext;
    uint cap;
    uint kv_row;
    uint slot_row;
    float inv;
    uint has_tab;
    uint proj_t;
    uint split_k;
    uint _pad2;
};

inline float rlx_rel_dot(
    threadgroup const float* r_smem,
    device const float* proj,
    uint dr,
    uint ext,
    uint di,
    uint lane,
    uint proj_t
) {
    float acc = 0.0f;
    if (proj_t != 0u) {
        for (uint d0 = 0u; d0 < dr; d0 += 32u) {
            const uint d = d0 + lane;
            if (d < dr) {
                acc = fma(r_smem[d], proj[(ulong)di * dr + d], acc);
            }
        }
    } else {
        for (uint d0 = 0u; d0 < dr; d0 += 32u) {
            const uint d = d0 + lane;
            if (d < dr) {
                acc = fma(r_smem[d], proj[(ulong)d * ext + di], acc);
            }
        }
    }
    return simd_sum(acc);
}

kernel void rlx_rel_bias_gqa_decode(
    device const uchar* q_buf    [[buffer(0)]],
    device const uchar* kn_buf   [[buffer(1)]],
    device const uchar* vn_buf   [[buffer(2)]],
    device const uchar* r_buf    [[buffer(3)]],
    device const uchar* proj_buf [[buffer(4)]],
    device const uchar* sink_buf [[buffer(5)]],
    device const uchar* gate_buf [[buffer(6)]],
    device const uchar* ck_buf   [[buffer(7)]],
    device const uchar* cv_buf   [[buffer(8)]],
    device const uchar* mask_buf [[buffer(9)]],
    device const uchar* rel_buf  [[buffer(10)]],
    device const uchar* keep_buf [[buffer(11)]],
    device uchar*       out_buf  [[buffer(12)]],
    constant RelGqaParams& p     [[buffer(13)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_position_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint head = tg % p.heads;
    const uint rq = tg / p.heads;
    if (head >= p.heads || rq >= p.seq) return;

    threadgroup float r_smem[64];
    threadgroup float sg_m_arr[8];
    threadgroup float sg_l_arr[8];
    threadgroup float sc[1025];
    threadgroup float4 s_tab_or_acc[257];
    threadgroup float* s_tab = (threadgroup float*)s_tab_or_acc;
    threadgroup float4 (*sg_acc_arr)[32] = (threadgroup float4 (*)[32])s_tab_or_acc;
    threadgroup uint sg_u_arr[8];

    const uint n = p.cap + p.seq;
    const uint kvh = head / max(p.heads / p.kv, 1u);
    const uint q_dim = p.heads * p.hd;
    const uint kv_dim = p.kv * p.hd;

    device const float* r_ptr = (device const float*)(r_buf + p.r_off) + ((ulong)rq * p.heads + head) * p.dr;
    if (tid < p.dr && tid < 64u) r_smem[tid] = r_ptr[tid];

    device const float* proj = (device const float*)(proj_buf + p.proj_off);
    device const float* mask_r = (device const float*)(mask_buf + p.mask_off) + (ulong)rq * n;
    uint my_last = 0u;
    const uint cap4 = p.cap >> 2u;
    device const float4* mask4 = (device const float4*)mask_r;
    for (uint k4 = tid; k4 < cap4; k4 += 256u) {
        const float4 mv = mask4[k4];
        if (mv.w > -1.0e29f) my_last = (k4 << 2u) + 4u;
        else if (mv.z > -1.0e29f) my_last = (k4 << 2u) + 3u;
        else if (mv.y > -1.0e29f) my_last = (k4 << 2u) + 2u;
        else if (mv.x > -1.0e29f) my_last = (k4 << 2u) + 1u;
    }
    for (uint k = (cap4 << 2u) + tid; k < p.cap; k += 256u) {
        if (mask_r[k] > -1.0e29f) my_last = k + 1u;
    }
    const uint sg_last = simd_max(my_last);
    if (lane == 0u) sg_u_arr[sgid] = sg_last;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint live_cap = 0u;
    for (uint s = 0u; s < 8u; ++s) live_cap = max(live_cap, sg_u_arr[s]);

    const bool use_tab = (live_cap > 384u && p.ext <= 1025u);
    if (use_tab) {
        for (uint d = tid; d < p.ext; d += 256u) {
            float acc = 0.0f;
            if (p.proj_t != 0u) {
                for (uint r = 0u; r < p.dr; ++r) {
                    acc = fma(r_smem[r], proj[(ulong)d * p.dr + r], acc);
                }
            } else {
                for (uint r = 0u; r < p.dr; ++r) {
                    acc = fma(r_smem[r], proj[(ulong)r * p.ext + d], acc);
                }
            }
            s_tab[d] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* q_ptr = (device const float*)(q_buf + p.q_off) + ((ulong)rq * p.heads + head) * p.hd;
    const uint c4 = lane * 4u;
    const bool valid_c = c4 < p.hd;
    float4 qv4 = valid_c ? ((device const float4*)q_ptr)[lane] : float4(0.0f);

    device const float* ck = (device const float*)(ck_buf + p.ck_off)
        + (ulong)(p.slot_row + kvh * p.cap) * p.kv_row;
    device const float* cv = (device const float*)(cv_buf + p.cv_off)
        + (ulong)(p.slot_row + kvh * p.cap) * p.kv_row;
    device const float* kn = (device const float*)(kn_buf + p.kn_off) + (ulong)kvh * p.hd;
    device const float* vn = (device const float*)(vn_buf + p.vn_off) + (ulong)kvh * p.hd;
    device const float* rel_r = (device const float*)(rel_buf + p.rel_off) + (ulong)rq * n;
    device const float* keep_r = (device const float*)(keep_buf + p.keep_off) + (ulong)rq * n;
    device const float* sinks = (device const float*)(sink_buf + p.sink_off);
    const float sink_val = sinks[(ulong)rq * p.heads + head];

    if (live_cap <= 1024u && p.seq == 1u && p.hd == 128u) {
        float lmax = -INFINITY;
        for (uint k = sgid; k < live_cap; k += 8u) {
            const float4 kv4 = ((device const float4*)(ck + (ulong)k * p.kv_row))[lane];
            const float dot_v = simd_sum(dot(qv4, kv4));
            const float mval = mask_r[k];
            const float kv = keep_r[k];
            float rb = 0.0f;
            if (mval > -1.0e29f && kv != 0.0f) {
                const uint di = min(uint(rel_r[k]), p.ext - 1u);
                const float bv = use_tab ? s_tab[di] : rlx_rel_dot(r_smem, proj, p.dr, p.ext, di, lane, p.proj_t);
                rb = bv * kv;
            }
            if (lane == 0u) {
                const float s = (mval > -1.0e29f) ? (dot_v * p.inv + rb + mval) : -INFINITY;
                sc[k] = s;
                lmax = max(lmax, s);
            }
        }
        if (sgid == 0u) {
            const float4 kv4 = ((device const float4*)kn)[lane];
            const float dot_v = simd_sum(dot(qv4, kv4));
            const float mval = mask_r[p.cap];
            const float kv = keep_r[p.cap];
            float rb = 0.0f;
            if (mval > -1.0e29f && kv != 0.0f) {
                const uint di = min(uint(rel_r[p.cap]), p.ext - 1u);
                const float bv = use_tab ? s_tab[di] : rlx_rel_dot(r_smem, proj, p.dr, p.ext, di, lane, p.proj_t);
                rb = bv * kv;
            }
            if (lane == 0u) {
                const float s = (mval > -1.0e29f) ? (dot_v * p.inv + rb + mval) : -INFINITY;
                sc[live_cap] = s;
                lmax = max(lmax, s);
            }
        }
        if (lane == 0u) sg_m_arr[sgid] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mu = sink_val;
        for (uint s = 0u; s < 8u; ++s) mu = max(mu, sg_m_arr[s]);
        float lsum = 0.0f;
        for (uint k = tid; k < live_cap; k += 256u) {
            const float sv = sc[k];
            float ev = (sv > -1.0e29f) ? exp(sv - mu) : 0.0f;
            if (isnan(ev)) ev = 0.0f;
            sc[k] = ev;
            lsum += ev;
        }
        if (tid == 0u) {
            const float sv = sc[live_cap];
            float ev = (sv > -1.0e29f) ? exp(sv - mu) : 0.0f;
            if (isnan(ev)) ev = 0.0f;
            sc[live_cap] = ev;
            lsum += ev;
        }
        const float l_all = rlx_tg_sum(lsum, sg_l_arr, tid, sgid, lane) + exp(sink_val - mu);
        float4 vacc = float4(0.0f);
        for (uint k = sgid; k < live_cap; k += 8u) {
            const float w = sc[k];
            if (w > 0.0f) {
                const float4 vv4 = ((device const float4*)(cv + (ulong)k * p.kv_row))[lane];
                vacc = fma(float4(w), vv4, vacc);
            }
        }
        if (sgid == 0u) {
            const float w = sc[live_cap];
            if (w > 0.0f) {
                const float4 vv4 = ((device const float4*)vn)[lane];
                vacc = fma(float4(w), vv4, vacc);
            }
        }
        sg_acc_arr[sgid][lane] = vacc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float4 acc_all = sg_acc_arr[0][lane];
            for (uint s = 1u; s < 8u; ++s) acc_all += sg_acc_arr[s][lane];
            device const float* gate_ptr = (device const float*)(gate_buf + p.gate_off)
                + (ulong)rq * q_dim + head * p.hd;
            const float4 gv4 = ((device const float4*)gate_ptr)[lane];
            const float4 sig = float4(
                rlx_sigmoid(gv4.x), rlx_sigmoid(gv4.y), rlx_sigmoid(gv4.z), rlx_sigmoid(gv4.w)
            );
            const float4 ov4 = (l_all > 0.0f) ? (acc_all / l_all) : float4(0.0f);
            device float4* op4 = (device float4*)((device float*)(out_buf + p.out_off)
                + (ulong)rq * q_dim + head * p.hd);
            op4[lane] = ov4 * sig;
        }
        return;
    }

    float sg_m = -INFINITY;
    float sg_l = 0.0f;
    float4 sg_acc = float4(0.0f);

    for (uint k = sgid; k < live_cap; k += 8u) {
        const float mval = mask_r[k];
        if (mval <= -1.0e29f) continue;
        device const float* kp = ck + (ulong)k * p.kv_row;
        const float4 kv4 = valid_c ? ((device const float4*)kp)[lane] : float4(0.0f);
        float dot_v = simd_sum(dot(qv4, kv4));
        const float kv = keep_r[k];
        float rb = 0.0f;
        if (kv != 0.0f) {
            const uint di = min(uint(rel_r[k]), p.ext - 1u);
            const float bv = use_tab ? s_tab[di] : rlx_rel_dot(r_smem, proj, p.dr, p.ext, di, lane, p.proj_t);
            rb = bv * kv;
        }
        const float score = dot_v * p.inv + rb + mval;
        const float m_new = max(sg_m, score);
        const float alpha = (sg_l > 0.0f) ? exp(sg_m - m_new) : 0.0f;
        const float ev = exp(score - m_new);
        sg_l = sg_l * alpha + ev;
        sg_m = m_new;
        device const float* vp = cv + (ulong)k * p.kv_row;
        const float4 vv4 = valid_c ? ((device const float4*)vp)[lane] : float4(0.0f);
        sg_acc = sg_acc * alpha + ev * vv4;
    }
    for (uint k = p.cap + sgid; k < n; k += 8u) {
        const float mval = mask_r[k];
        if (mval <= -1.0e29f) continue;
        device const float* kp = kn + (ulong)(k - p.cap) * kv_dim;
        const float4 kv4 = valid_c ? ((device const float4*)kp)[lane] : float4(0.0f);
        float dot_v = simd_sum(dot(qv4, kv4));
        const float kv = keep_r[k];
        float rb = 0.0f;
        if (kv != 0.0f) {
            const uint di = min(uint(rel_r[k]), p.ext - 1u);
            const float bv = use_tab ? s_tab[di] : rlx_rel_dot(r_smem, proj, p.dr, p.ext, di, lane, p.proj_t);
            rb = bv * kv;
        }
        const float score = dot_v * p.inv + rb + mval;
        const float m_new = max(sg_m, score);
        const float alpha = (sg_l > 0.0f) ? exp(sg_m - m_new) : 0.0f;
        const float ev = exp(score - m_new);
        sg_l = sg_l * alpha + ev;
        sg_m = m_new;
        device const float* vp = vn + (ulong)(k - p.cap) * kv_dim;
        const float4 vv4 = valid_c ? ((device const float4*)vp)[lane] : float4(0.0f);
        sg_acc = sg_acc * alpha + ev * vv4;
    }

    if (lane == 0u) {
        sg_m_arr[sgid] = sg_m;
        sg_l_arr[sgid] = sg_l;
    }
    sg_acc_arr[sgid][lane] = sg_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u && valid_c) {
        float m_all = sink_val;
        for (uint s = 0u; s < 8u; ++s) {
            if (sg_l_arr[s] > 0.0f) m_all = max(m_all, sg_m_arr[s]);
        }
        float l_all = exp(sink_val - m_all);
        float4 acc_all = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (sg_l_arr[s] > 0.0f) {
                const float w = exp(sg_m_arr[s] - m_all);
                l_all += sg_l_arr[s] * w;
                acc_all = fma(float4(w), sg_acc_arr[s][lane], acc_all);
            }
        }
        device const float* gate_ptr = (device const float*)(gate_buf + p.gate_off)
            + (ulong)rq * q_dim + head * p.hd;
        const float4 gv4 = ((device const float4*)gate_ptr)[lane];
        const float4 sig = float4(
            rlx_sigmoid(gv4.x), rlx_sigmoid(gv4.y), rlx_sigmoid(gv4.z), rlx_sigmoid(gv4.w)
        );
        const float4 ov4 = (l_all > 0.0f) ? (acc_all / l_all) : float4(0.0f);
        device float4* op4 = (device float4*)((device float*)(out_buf + p.out_off)
            + (ulong)rq * q_dim + head * p.hd);
        op4[lane] = ov4 * sig;
    }
}


kernel void rlx_rel_bias_gqa_splitk(
    device const uchar* q_buf    [[buffer(0)]],
    device const uchar* kn_buf   [[buffer(1)]],
    device const uchar* vn_buf   [[buffer(2)]],
    device const uchar* r_buf    [[buffer(3)]],
    device const uchar* proj_buf [[buffer(4)]],
    device const uchar* sink_buf [[buffer(5)]],
    device const uchar* gate_buf [[buffer(6)]],
    device const uchar* ck_buf   [[buffer(7)]],
    device const uchar* cv_buf   [[buffer(8)]],
    device const uchar* mask_buf [[buffer(9)]],
    device const uchar* rel_buf  [[buffer(10)]],
    device const uchar* keep_buf [[buffer(11)]],
    device uchar*       out_buf  [[buffer(12)]],
    device uchar*       scr_buf  [[buffer(13)]],
    constant RelGqaParams& p     [[buffer(14)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint sk = max(p.split_k, 1u);
    const uint split_id = tg % sk;
    const uint qh = tg / sk;
    const uint head = qh % p.heads;
    const uint rq = qh / p.heads;
    if (head >= p.heads || rq >= p.seq) return;

    threadgroup float r_smem[64];
    threadgroup float sg_m_arr[4];
    threadgroup float sg_l_arr[4];
    threadgroup float4 sg_acc_arr[4][32];
    threadgroup float s_tab[1025];
    threadgroup uint sg_u_arr[4];

    const uint n = p.cap + p.seq;
    const uint kvh = head / max(p.heads / p.kv, 1u);
    const uint kv_dim = p.kv * p.hd;
    const uint slot = ((rq * p.heads + head) * sk) + split_id;
    device float* ml_out = (device float*)(scr_buf + (ulong)slot * 528ul);
    device float4* acc_out = (device float4*)(scr_buf + (ulong)slot * 528ul + 16ul);

    device const float* mask_r = (device const float*)(mask_buf + p.mask_off) + (ulong)rq * n;
    uint my_last = 0u;
    const uint scan_start = (split_id > 0u) ? 256u : 0u;
    if ((((ulong)mask_r) & 15ul) == 0ul) {
        const uint cap4 = p.cap >> 2u;
        const uint s4 = scan_start >> 2u;
        device const float4* mask4 = (device const float4*)mask_r;
        for (uint k4 = s4 + tid; k4 < cap4; k4 += 128u) {
            const float4 mv = mask4[k4];
            if (mv.w > -1.0e29f) my_last = (k4 << 2u) + 4u;
            else if (mv.z > -1.0e29f) my_last = (k4 << 2u) + 3u;
            else if (mv.y > -1.0e29f) my_last = (k4 << 2u) + 2u;
            else if (mv.x > -1.0e29f) my_last = (k4 << 2u) + 1u;
        }
        for (uint k = max(cap4 << 2u, scan_start) + tid; k < p.cap; k += 128u) {
            if (mask_r[k] > -1.0e29f) my_last = k + 1u;
        }
    } else {
        for (uint k = scan_start + tid; k < p.cap; k += 128u) {
            if (mask_r[k] > -1.0e29f) my_last = k + 1u;
        }
    }
    const uint sg_last = simd_max(my_last);
    if (lane == 0u) sg_u_arr[sgid] = sg_last;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint live_cap = 0u;
    for (uint s = 0u; s < 4u; ++s) live_cap = max(live_cap, sg_u_arr[s]);

    if (live_cap <= 256u && split_id > 0u) {
        return;
    }

    device const float* r_ptr = (device const float*)(r_buf + p.r_off) + ((ulong)rq * p.heads + head) * p.dr;
    if (tid < p.dr && tid < 64u) r_smem[tid] = r_ptr[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* proj = (device const float*)(proj_buf + p.proj_off);
    const bool use_tab = (live_cap > 384u && p.ext <= 1025u);
    if (use_tab) {
        for (uint d = tid; d < p.ext; d += 128u) {
            float acc = 0.0f;
            if (p.proj_t != 0u) {
                for (uint r = 0u; r < p.dr; ++r) {
                    acc = fma(r_smem[r], proj[(ulong)d * p.dr + r], acc);
                }
            } else {
                for (uint r = 0u; r < p.dr; ++r) {
                    acc = fma(r_smem[r], proj[(ulong)r * p.ext + d], acc);
                }
            }
            s_tab[d] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* q_ptr = (device const float*)(q_buf + p.q_off) + ((ulong)rq * p.heads + head) * p.hd;
    const float4 qv4 = ((device const float4*)q_ptr)[lane];
    device const float* ck = (device const float*)(ck_buf + p.ck_off)
        + (ulong)(p.slot_row + kvh * p.cap) * p.kv_row;
    device const float* cv = (device const float*)(cv_buf + p.cv_off)
        + (ulong)(p.slot_row + kvh * p.cap) * p.kv_row;
    device const float* kn = (device const float*)(kn_buf + p.kn_off) + (ulong)kvh * p.hd;
    device const float* vn = (device const float*)(vn_buf + p.vn_off) + (ulong)kvh * p.hd;
    device const float* rel_r = (device const float*)(rel_buf + p.rel_off) + (ulong)rq * n;
    device const float* keep_r = (device const float*)(keep_buf + p.keep_off) + (ulong)rq * n;

    uint k_start = 0u;
    uint k_end = live_cap;
    if (live_cap > 256u) {
        const uint chunk = (live_cap + sk - 1u) / sk;
        k_start = split_id * chunk;
        k_end = min(live_cap, k_start + chunk);
    }

    float sg_m = -INFINITY;
    float sg_l = 0.0f;
    float4 sg_acc = float4(0.0f);

    for (uint kb = k_start + sgid * 4u; kb < k_end; kb += 16u) {
        float sc_tk[4];
        float tk_max = -INFINITY;
        bool any_valid = false;
        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const uint k = kb + t;
            if (k < k_end) {
                const float mval = mask_r[k];
                if (mval > -1.0e29f) {
                    const float4 kv4 = ((device const float4*)(ck + (ulong)k * p.kv_row))[lane];
                    const float dot_v = simd_sum(dot(qv4, kv4));
                    const float kv = keep_r[k];
                    float rb = 0.0f;
                    if (kv != 0.0f) {
                        const uint di = min(uint(rel_r[k]), p.ext - 1u);
                        const float bv = use_tab ? s_tab[di] : rlx_rel_dot(r_smem, proj, p.dr, p.ext, di, lane, p.proj_t);
                        rb = bv * kv;
                    }
                    const float s = dot_v * p.inv + rb + mval;
                    sc_tk[t] = s;
                    tk_max = max(tk_max, s);
                    any_valid = true;
                } else {
                    sc_tk[t] = -INFINITY;
                }
            } else {
                sc_tk[t] = -INFINITY;
            }
        }
        if (any_valid) {
            const float m_new = max(sg_m, tk_max);
            if (m_new > sg_m && sg_l > 0.0f) {
                const float alpha = exp(sg_m - m_new);
                sg_l *= alpha;
                sg_acc *= alpha;
            }
            sg_m = m_new;
            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) {
                if (sc_tk[t] > -1.0e29f) {
                    const float ev = exp(sc_tk[t] - sg_m);
                    sg_l += ev;
                    const float4 vv4 = ((device const float4*)(cv + (ulong)(kb + t) * p.kv_row))[lane];
                    sg_acc = fma(float4(ev), vv4, sg_acc);
                }
            }
        }
    }

    if (split_id == 0u) {
        for (uint k = p.cap + sgid; k < n; k += 4u) {
            const float mval = mask_r[k];
            if (mval <= -1.0e29f) continue;
            const float4 kv4 = ((device const float4*)(kn + (ulong)(k - p.cap) * kv_dim))[lane];
            const float dot_v = simd_sum(dot(qv4, kv4));
            const float kv = keep_r[k];
            float rb = 0.0f;
            if (kv != 0.0f) {
                const uint di = min(uint(rel_r[k]), p.ext - 1u);
                const float bv = use_tab ? s_tab[di] : rlx_rel_dot(r_smem, proj, p.dr, p.ext, di, lane, p.proj_t);
                rb = bv * kv;
            }
            const float score = dot_v * p.inv + rb + mval;
            const float m_new = max(sg_m, score);
            if (m_new > sg_m && sg_l > 0.0f) {
                const float alpha = exp(sg_m - m_new);
                sg_l *= alpha;
                sg_acc *= alpha;
            }
            sg_m = m_new;
            const float ev = exp(score - sg_m);
            sg_l += ev;
            const float4 vv4 = ((device const float4*)(vn + (ulong)(k - p.cap) * kv_dim))[lane];
            sg_acc = fma(float4(ev), vv4, sg_acc);
        }
    }

    if (lane == 0u) {
        sg_m_arr[sgid] = sg_m;
        sg_l_arr[sgid] = sg_l;
    }
    sg_acc_arr[sgid][lane] = sg_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        if (live_cap <= 256u) {
            const uint q_dim = p.heads * p.hd;
            device const float* sinks = (device const float*)(sink_buf + p.sink_off);
            const float sink_val = sinks[(ulong)rq * p.heads + head];
            float m_all = sink_val;
            for (uint s = 0u; s < 4u; ++s) {
                if (sg_l_arr[s] > 0.0f) m_all = max(m_all, sg_m_arr[s]);
            }
            float l_all = exp(sink_val - m_all);
            float4 acc_all = float4(0.0f);
            for (uint s = 0u; s < 4u; ++s) {
                if (sg_l_arr[s] > 0.0f) {
                    const float w = exp(sg_m_arr[s] - m_all);
                    l_all += sg_l_arr[s] * w;
                    acc_all = fma(float4(w), sg_acc_arr[s][lane], acc_all);
                }
            }
            device const float* gate_ptr = (device const float*)(gate_buf + p.gate_off)
                + (ulong)rq * q_dim + head * p.hd;
            const float4 gv4 = ((device const float4*)gate_ptr)[lane];
            const float4 sig = float4(
                rlx_sigmoid(gv4.x), rlx_sigmoid(gv4.y), rlx_sigmoid(gv4.z), rlx_sigmoid(gv4.w)
            );
            const float4 ov4 = (l_all > 0.0f) ? (acc_all / l_all) : float4(0.0f);
            device float4* op4 = (device float4*)((device float*)(out_buf + p.out_off)
                + (ulong)rq * q_dim + head * p.hd);
            op4[lane] = ov4 * sig;
            if (lane == 0u) ml_out[1] = -1.0f;
            return;
        }
        float m_part = -INFINITY;
        for (uint s = 0u; s < 4u; ++s) {
            if (sg_l_arr[s] > 0.0f) m_part = max(m_part, sg_m_arr[s]);
        }
        float l_part = 0.0f;
        float4 acc_part = float4(0.0f);
        for (uint s = 0u; s < 4u; ++s) {
            if (sg_l_arr[s] > 0.0f) {
                const float w = exp(sg_m_arr[s] - m_part);
                l_part += sg_l_arr[s] * w;
                acc_part = fma(float4(w), sg_acc_arr[s][lane], acc_part);
            }
        }
        if (lane == 0u) {
            ml_out[0] = m_part;
            ml_out[1] = l_part;
        }
        acc_out[lane] = acc_part;
    }
}

kernel void rlx_rel_bias_gqa_reduce(
    device const uchar* scr_buf  [[buffer(0)]],
    device const uchar* sink_buf [[buffer(1)]],
    device const uchar* gate_buf [[buffer(2)]],
    device uchar*       out_buf  [[buffer(3)]],
    constant RelGqaParams& p     [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint head = tg % p.heads;
    const uint rq = tg / p.heads;
    if (head >= p.heads || rq >= p.seq) return;
    const uint sk = max(p.split_k, 1u);
    const uint base_slot = (rq * p.heads + head) * sk;
    device const float* ml0 = (device const float*)(scr_buf + (ulong)base_slot * 528ul);
    if (ml0[1] < 0.0f) return;

    const uint q_dim = p.heads * p.hd;
    device const float* sinks = (device const float*)(sink_buf + p.sink_off);
    const float sink_val = sinks[(ulong)rq * p.heads + head];
    float m_all = sink_val;
    for (uint s = 0u; s < sk; ++s) {
        device const float* ml = (device const float*)(scr_buf + (ulong)(base_slot + s) * 528ul);
        if (ml[1] > 0.0f) m_all = max(m_all, ml[0]);
    }
    float l_all = exp(sink_val - m_all);
    float4 acc_all = float4(0.0f);
    for (uint s = 0u; s < sk; ++s) {
        device const float* ml = (device const float*)(scr_buf + (ulong)(base_slot + s) * 528ul);
        const float ls = ml[1];
        if (ls > 0.0f) {
            const float w = exp(ml[0] - m_all);
            l_all += ls * w;
            device const float4* ap = (device const float4*)(scr_buf + (ulong)(base_slot + s) * 528ul + 16ul);
            acc_all = fma(float4(w), ap[lane], acc_all);
        }
    }
    device const float* gate_ptr = (device const float*)(gate_buf + p.gate_off)
        + (ulong)rq * q_dim + head * p.hd;
    const float4 gv4 = ((device const float4*)gate_ptr)[lane];
    const float4 sig = float4(
        rlx_sigmoid(gv4.x), rlx_sigmoid(gv4.y), rlx_sigmoid(gv4.z), rlx_sigmoid(gv4.w)
    );
    const float4 ov4 = (l_all > 0.0f) ? (acc_all / l_all) : float4(0.0f);
    device float4* op4 = (device float4*)((device float*)(out_buf + p.out_off)
        + (ulong)rq * q_dim + head * p.hd);
    op4[lane] = ov4 * sig;
}

struct GqaTileBounds {
    uint live_min;
    uint live_cap;
    uint live_end;
    uint _pad;
    uint words[8];
};

kernel void rlx_gqa_mask_bounds(
    device const uchar*    mask_buf [[buffer(0)]],
    device GqaTileBounds*  bounds   [[buffer(1)]],
    constant RelGqaParams& p        [[buffer(2)]],
    uint tg     [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort slid [[thread_index_in_simdgroup]])
{
    const uint q_row0 = tg * 32u;
    if (q_row0 >= p.seq || tg >= 256u) return;
    const uint n = p.cap + p.seq;
    const uint tix = (uint)sgid * 32u + (uint)slid;
    device const float* mask_base = (device const float*)(mask_buf + p.mask_off);
    threadgroup uint sg_min_arr[4];
    threadgroup uint sg_cap_arr[4];
    threadgroup uint sg_end_arr[4];
    threadgroup uint tg_words[8][4];
    uint my_min = p.cap;
    uint my_cap = 0u;
    uint my_end = p.cap;
    uint my_w[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    const uint cap4 = p.cap >> 2u;
    for (uint r = 0u; r < 32u && (q_row0 + r) < p.seq; ++r) {
        device const float* mr = mask_base + (ulong)(q_row0 + r) * n;
        device const packed_float4* mr4 = (device const packed_float4*)mr;
        for (uint k4 = tix; k4 < cap4; k4 += 128u) {
            const float4 mv = float4(mr4[k4]);
            if (mv.x > -1.0e29f || mv.y > -1.0e29f || mv.z > -1.0e29f || mv.w > -1.0e29f) {
                const uint blk = k4 >> 2u;
                if (blk < 256u) {
                    my_w[blk >> 5u] |= (1u << (blk & 31u));
                }
                if (mv.x > -1.0e29f) my_min = min(my_min, (k4 << 2u));
                else if (mv.y > -1.0e29f) my_min = min(my_min, (k4 << 2u) + 1u);
                else if (mv.z > -1.0e29f) my_min = min(my_min, (k4 << 2u) + 2u);
                else my_min = min(my_min, (k4 << 2u) + 3u);
                if (mv.w > -1.0e29f) my_cap = max(my_cap, (k4 << 2u) + 4u);
                else if (mv.z > -1.0e29f) my_cap = max(my_cap, (k4 << 2u) + 3u);
                else if (mv.y > -1.0e29f) my_cap = max(my_cap, (k4 << 2u) + 2u);
                else my_cap = max(my_cap, (k4 << 2u) + 1u);
            }
        }
        for (uint k = (cap4 << 2u) + tix; k < p.cap; k += 128u) {
            if (mr[k] > -1.0e29f) {
                my_min = min(my_min, k);
                my_cap = max(my_cap, k + 1u);
                const uint blk = k >> 4u;
                if (blk < 256u) {
                    my_w[blk >> 5u] |= (1u << (blk & 31u));
                }
            }
        }
        for (uint k = p.cap + tix; k < n; k += 128u) {
            if (mr[k] > -1.0e29f) my_end = max(my_end, k + 1u);
        }
    }
    const uint s_min = simd_min(my_min);
    const uint s_cap = simd_max(my_cap);
    const uint s_end = simd_max(my_end);
    for (uint j = 0u; j < 8u; ++j) {
        const uint sw = simd_or(my_w[j]);
        if (slid == 0) tg_words[j][sgid] = sw;
    }
    if (slid == 0) {
        sg_min_arr[sgid] = s_min;
        sg_cap_arr[sgid] = s_cap;
        sg_end_arr[sgid] = s_end;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tix < 8u) {
        bounds[tg].words[tix] = tg_words[tix][0] | tg_words[tix][1] | tg_words[tix][2] | tg_words[tix][3];
    } else if (tix == 8u) {
        bounds[tg].live_min = min(min(sg_min_arr[0], sg_min_arr[1]), min(sg_min_arr[2], sg_min_arr[3]));
        bounds[tg].live_cap = max(max(sg_cap_arr[0], sg_cap_arr[1]), max(sg_cap_arr[2], sg_cap_arr[3]));
        bounds[tg].live_end = max(max(sg_end_arr[0], sg_end_arr[1]), max(sg_end_arr[2], sg_end_arr[3]));
        bounds[tg]._pad = 0u;
    }
}

kernel void rlx_rel_bias_gqa_steel(
    device const uchar* q_buf    [[buffer(0)]],
    device const uchar* kn_buf   [[buffer(1)]],
    device const uchar* vn_buf   [[buffer(2)]],
    device const uchar* r_buf    [[buffer(3)]],
    device const uchar* proj_buf [[buffer(4)]],
    device const uchar* sink_buf [[buffer(5)]],
    device const uchar* gate_buf [[buffer(6)]],
    device const uchar* ck_buf   [[buffer(7)]],
    device const uchar* cv_buf   [[buffer(8)]],
    device const uchar* mask_buf [[buffer(9)]],
    device const uchar* rel_buf  [[buffer(10)]],
    device const uchar* keep_buf [[buffer(11)]],
    device uchar*       out_buf  [[buffer(12)]],
    device const GqaTileBounds* bounds [[buffer(13)]],
    constant RelGqaParams& p     [[buffer(14)]],
    uint tg     [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort slid [[thread_index_in_simdgroup]])
{
    constexpr uint BQ = 32u;
    constexpr uint BK = 16u;
    constexpr uint BD = 128u;
    constexpr uint LDQ = BD + 8u;
    constexpr uint LDKV = BD + 8u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint nqt = (p.seq + BQ - 1u) / BQ;
    const uint q_row0 = (tg % nqt) * BQ;
    const uint head = tg / nqt;
    if (q_row0 >= p.seq || head >= p.heads || p.hd > BD) return;

    threadgroup half Q_smem[BQ * LDQ];
    threadgroup half KV_smem[BK * LDKV];
    threadgroup float R_smem[BQ * 32u];

    const uint tix = (uint)sgid * 32u + (uint)slid;
    const uint kvh = head / max(p.heads / p.kv, 1u);
    const uint q_dim = p.heads * p.hd;
    const uint kv_dim = p.kv * p.hd;
    const uint n = p.cap + p.seq;

    device const float* q_base = (device const float*)(q_buf + p.q_off);
    device const float* r_base = (device const float*)(r_buf + p.r_off);
    for (uint iter = 0u; iter < 4u; ++iter) {
        const uint r = iter * 8u + (tix >> 4u);
        const uint c = (tix & 15u) * 8u;
        const uint gr = q_row0 + r;
        if (gr < p.seq && c < p.hd) {
            device const float* qp = q_base + ((ulong)gr * p.heads + head) * p.hd + c;
            *(threadgroup half4*)(Q_smem + r * LDQ + c)      = half4(*(device const float4*)qp);
            *(threadgroup half4*)(Q_smem + r * LDQ + c + 4u) = half4(*(device const float4*)(qp + 4u));
        } else {
            *(threadgroup half4*)(Q_smem + r * LDQ + c)      = half4(0.0h);
            *(threadgroup half4*)(Q_smem + r * LDQ + c + 4u) = half4(0.0h);
        }
    }
    if (p.has_tab == 0u) {
        for (uint i = tix; i < BQ * 32u; i += 128u) {
            const uint r = i >> 5u;
            const uint d = i & 31u;
            const uint gr = q_row0 + r;
            R_smem[i] = (gr < p.seq && d < p.dr)
                ? r_base[((ulong)gr * p.heads + head) * p.dr + d]
                : 0.0f;
        }
    }

    const short qid = short(slid >> 2u);
    const short fm = (qid & 4) + ((short(slid) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(slid) & 1) << 1);
    const uint rq_local = (uint)sgid * 8u + (uint)fm;
    const uint rq = q_row0 + rq_local;
    const bool valid_q = rq < p.seq;

    device const float* proj = (device const float*)(proj_buf + p.proj_off);
    device const float* sinks = (device const float*)(sink_buf + p.sink_off);
    device const float* ck = (device const float*)(ck_buf + p.ck_off)
        + (ulong)(p.slot_row + kvh * p.cap) * p.kv_row;
    device const float* cv = (device const float*)(cv_buf + p.cv_off)
        + (ulong)(p.slot_row + kvh * p.cap) * p.kv_row;
    device const float* kn = (device const float*)(kn_buf + p.kn_off) + (ulong)kvh * p.hd;
    device const float* vn = (device const float*)(vn_buf + p.vn_off) + (ulong)kvh * p.hd;
    device const float* mask_base = (device const float*)(mask_buf + p.mask_off);
    device const float* rel_base = (device const float*)(rel_buf + p.rel_off);
    device const float* keep_base = (device const float*)(keep_buf + p.keep_off);

    const float scale_log2 = p.inv * LOG2E;
    float max_score = valid_q ? (sinks[(ulong)rq * p.heads + head] * LOG2E) : -1.0e30f;
    float sum_score = valid_q ? 1.0f : 0.0f;

    const uint n_dtiles = p.hd / 8u;
    simdgroup_float8x8 Otile[16];
    for (uint id = 0u; id < n_dtiles; ++id) {
        Otile[id] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const GqaTileBounds bnd = bounds[tg % nqt];
    const uint live_min = bnd.live_min;
    const uint live_cap = bnd.live_cap;
    const uint live_end = bnd.live_end;

    device const float* tab_row = (p.has_tab == 1u)
        ? (r_base + ((ulong)rq * p.heads + head) * p.ext)
        : (r_base + ((ulong)head * p.seq + rq) * p.ext);

    uint k0 = (live_cap == 0u) ? p.cap : (live_min & ~15u);
    while (k0 < live_end) {
        if (k0 < p.cap) {
            const uint blk = k0 >> 4u;
            if (blk < 256u && ((bnd.words[blk >> 5u] & (1u << (blk & 31u))) == 0u)) {
                uint next_blk = blk + 1u;
                const uint max_blk = min(256u, (live_cap + 15u) >> 4u);
                while (next_blk < max_blk && ((bnd.words[next_blk >> 5u] & (1u << (next_blk & 31u))) == 0u)) {
                    ++next_blk;
                }
                uint next_k0 = next_blk << 4u;
                if (next_k0 >= live_cap || next_k0 >= p.cap) next_k0 = p.cap;
                k0 = next_k0;
                continue;
            }
        }

        {
            const uint r0 = tix >> 4u;
            const uint c = (tix & 15u) * 8u;
            for (uint h = 0u; h < 2u; ++h) {
                const uint r = r0 + h * 8u;
                const uint k = k0 + r;
                if (k < n && c < p.hd) {
                    device const float* kp = (k < p.cap)
                        ? (ck + (ulong)k * p.kv_row + c)
                        : (kn + (ulong)(k - p.cap) * kv_dim + c);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c)      = half4(*(device const float4*)kp);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c + 4u) = half4(*(device const float4*)(kp + 4u));
                } else {
                    *(threadgroup half4*)(KV_smem + r * LDKV + c)      = half4(0.0h);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c + 4u) = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S[2];
        S[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        S[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dd = 0u; dd < n_dtiles; ++dd) {
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_half8x8 qf, kf0, kf1;
            simdgroup_load(qf,  Q_smem  + (uint)sgid * 8u * LDQ + dd * 8u, LDQ);
            simdgroup_load(kf0, KV_smem + 0u * LDKV + dd * 8u, LDKV, ulong2(0, 0), true);
            simdgroup_load(kf1, KV_smem + 8u * LDKV + dd * 8u, LDKV, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(S[0], qf, kf0, S[0]);
            simdgroup_multiply_accumulate(S[1], qf, kf1, S[1]);
        }

        float s_val[2][2];
        for (uint ik = 0u; ik < 2u; ++ik) {
            auto elems = S[ik].thread_elements();
            const uint k_idx0 = k0 + ik * 8u + uint(fn);
            if (valid_q && k_idx0 + 1u < n) {
                const ulong moff0 = (ulong)rq * n + k_idx0;
                const float2 mv2 = float2(*(device const packed_float2*)(mask_base + moff0));
                if (mv2.x > -1.0e29f || mv2.y > -1.0e29f) {
                    const float2 kv2 = float2(*(device const packed_float2*)(keep_base + moff0));
                    const float2 rv2 = float2(*(device const packed_float2*)(rel_base + moff0));
                    for (uint e = 0u; e < 2u; ++e) {
                        const float mval = (e == 0u) ? mv2.x : mv2.y;
                        if (mval > -1.0e29f) {
                            const float kv_keep = (e == 0u) ? kv2.x : kv2.y;
                            float bias = 0.0f;
                            if (kv_keep != 0.0f) {
                                const uint di = min(uint((e == 0u) ? rv2.x : rv2.y), p.ext - 1u);
                                if (p.has_tab != 0u) {
                                    bias = tab_row[di] * kv_keep;
                                } else {
                                    const uint rbase = rq_local * 32u;
                                    for (uint d = 0u; d < p.dr; ++d) {
                                        bias = fma(R_smem[rbase + d], proj[(ulong)d * p.ext + di], bias);
                                    }
                                    bias *= kv_keep;
                                }
                            }
                            s_val[ik][e] = elems[e] * scale_log2 + (bias + mval) * LOG2E;
                        } else {
                            s_val[ik][e] = -1.0e30f;
                        }
                    }
                } else {
                    s_val[ik][0] = -1.0e30f;
                    s_val[ik][1] = -1.0e30f;
                }
            } else {
                for (uint e = 0u; e < 2u; ++e) {
                    const uint k_idx = k_idx0 + e;
                    if (valid_q && k_idx < n) {
                        const ulong moff = (ulong)rq * n + k_idx;
                        const float mval = mask_base[moff];
                        if (mval > -1.0e29f) {
                            const float kv_keep = keep_base[moff];
                            float bias = 0.0f;
                            if (kv_keep != 0.0f) {
                                const uint di = min(uint(rel_base[moff]), p.ext - 1u);
                                if (p.has_tab != 0u) {
                                    bias = tab_row[di] * kv_keep;
                                } else {
                                    const uint rbase = rq_local * 32u;
                                    for (uint d = 0u; d < p.dr; ++d) {
                                        bias = fma(R_smem[rbase + d], proj[(ulong)d * p.ext + di], bias);
                                    }
                                    bias *= kv_keep;
                                }
                            }
                            s_val[ik][e] = elems[e] * scale_log2 + (bias + mval) * LOG2E;
                        } else {
                            s_val[ik][e] = -1.0e30f;
                        }
                    } else {
                        s_val[ik][e] = -1.0e30f;
                    }
                }
            }
        }
        float local_max = max(max(s_val[0][0], s_val[0][1]), max(s_val[1][0], s_val[1][1]));
        local_max = max(local_max, simd_shuffle_xor(local_max, 1));
        local_max = max(local_max, simd_shuffle_xor(local_max, 8));
        const float new_max = max(max_score, local_max);
        const float factor = fast::exp2(max_score - new_max);
        max_score = new_max;
        float p_val[2][2];
        for (uint ik = 0u; ik < 2u; ++ik) {
            for (uint e = 0u; e < 2u; ++e) {
                p_val[ik][e] = fast::exp2(s_val[ik][e] - new_max);
            }
        }
        float local_sum = p_val[0][0] + p_val[0][1] + p_val[1][0] + p_val[1][1];
        local_sum += simd_shuffle_xor(local_sum, 1);
        local_sum += simd_shuffle_xor(local_sum, 8);
        sum_score = sum_score * factor + local_sum;
        for (uint id = 0u; id < n_dtiles; ++id) {
            Otile[id].thread_elements()[0] *= factor;
            Otile[id].thread_elements()[1] *= factor;
        }
        simdgroup_half8x8 P[2];
        P[0].thread_elements()[0] = half(p_val[0][0]);
        P[0].thread_elements()[1] = half(p_val[0][1]);
        P[1].thread_elements()[0] = half(p_val[1][0]);
        P[1].thread_elements()[1] = half(p_val[1][1]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint r0 = tix >> 4u;
            const uint c = (tix & 15u) * 8u;
            for (uint h = 0u; h < 2u; ++h) {
                const uint r = r0 + h * 8u;
                const uint k = k0 + r;
                if (k < n && c < p.hd) {
                    device const float* vp = (k < p.cap)
                        ? (cv + (ulong)k * p.kv_row + c)
                        : (vn + (ulong)(k - p.cap) * kv_dim + c);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c)      = half4(*(device const float4*)vp);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c + 4u) = half4(*(device const float4*)(vp + 4u));
                } else {
                    *(threadgroup half4*)(KV_smem + r * LDKV + c)      = half4(0.0h);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c + 4u) = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint id = 0u; id < n_dtiles; ++id) {
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_half8x8 vf0, vf1;
            simdgroup_load(vf0, KV_smem + 0u * LDKV + id * 8u, LDKV);
            simdgroup_load(vf1, KV_smem + 8u * LDKV + id * 8u, LDKV);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(Otile[id], P[0], vf0, Otile[id]);
            simdgroup_multiply_accumulate(Otile[id], P[1], vf1, Otile[id]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint next_k0 = k0 + BK;
        if (k0 < p.cap && next_k0 >= live_cap && next_k0 < p.cap) next_k0 = p.cap;
        k0 = next_k0;
    }

    if (valid_q) {
        const float inv_l = (sum_score > 0.0f) ? (1.0f / sum_score) : 0.0f;
        device float* op = (device float*)(out_buf + p.out_off)
            + (ulong)rq * q_dim + head * p.hd + uint(fn);
        device const float* gp = (device const float*)(gate_buf + p.gate_off)
            + (ulong)rq * q_dim + head * p.hd + uint(fn);
        for (uint id = 0u; id < n_dtiles; ++id) {
            float2 o = float2(Otile[id].thread_elements()[0], Otile[id].thread_elements()[1]) * inv_l;
            const float2 g = *(device const float2*)(gp + id * 8u);
            o.x *= rlx_sigmoid(g.x);
            o.y *= rlx_sigmoid(g.y);
            *(device float2*)(op + id * 8u) = o;
        }
    }
}

kernel void rlx_rel_bias_gqa_steel_tab(
    device const uchar* q_buf    [[buffer(0)]],
    device const uchar* kn_buf   [[buffer(1)]],
    device const uchar* vn_buf   [[buffer(2)]],
    device const uchar* r_buf    [[buffer(3)]],
    device const uchar* proj_buf [[buffer(4)]],
    device const uchar* sink_buf [[buffer(5)]],
    device const uchar* gate_buf [[buffer(6)]],
    device const uchar* ck_buf   [[buffer(7)]],
    device const uchar* cv_buf   [[buffer(8)]],
    device const uchar* mask_buf [[buffer(9)]],
    device const uchar* rel_buf  [[buffer(10)]],
    device const uchar* keep_buf [[buffer(11)]],
    device uchar*       out_buf  [[buffer(12)]],
    device const GqaTileBounds* bounds [[buffer(13)]],
    constant RelGqaParams& p     [[buffer(14)]],
    uint tg     [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort slid [[thread_index_in_simdgroup]])
{
    constexpr uint BQ = 32u;
    constexpr uint BK = 16u;
    constexpr uint BD = 128u;
    constexpr uint LDQ = BD + 8u;
    constexpr uint LDKV = BD + 8u;
    constexpr float LOG2E = 1.4426950408889634f;
    (void)proj_buf;

    const uint nqt = (p.seq + BQ - 1u) / BQ;
    const uint q_row0 = (tg % nqt) * BQ;
    const uint head = tg / nqt;
    if (q_row0 >= p.seq || head >= p.heads || p.hd > BD) return;

    threadgroup half Q_smem[BQ * LDQ];
    threadgroup half KV_smem[BK * LDKV];

    const uint tix = (uint)sgid * 32u + (uint)slid;
    const uint kvh = head / max(p.heads / p.kv, 1u);
    const uint q_dim = p.heads * p.hd;
    const uint kv_dim = p.kv * p.hd;
    const uint n = p.cap + p.seq;

    device const float* q_base = (device const float*)(q_buf + p.q_off);
    device const float* r_base = (device const float*)(r_buf + p.r_off);
    for (uint iter = 0u; iter < 4u; ++iter) {
        const uint r = iter * 8u + (tix >> 4u);
        const uint c = (tix & 15u) * 8u;
        const uint gr = q_row0 + r;
        if (gr < p.seq && c < p.hd) {
            device const float* qp = q_base + ((ulong)gr * p.heads + head) * p.hd + c;
            *(threadgroup half4*)(Q_smem + r * LDQ + c)      = half4(*(device const float4*)qp);
            *(threadgroup half4*)(Q_smem + r * LDQ + c + 4u) = half4(*(device const float4*)(qp + 4u));
        } else {
            *(threadgroup half4*)(Q_smem + r * LDQ + c)      = half4(0.0h);
            *(threadgroup half4*)(Q_smem + r * LDQ + c + 4u) = half4(0.0h);
        }
    }

    const short qid = short(slid >> 2u);
    const short fm = (qid & 4) + ((short(slid) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(slid) & 1) << 1);
    const uint rq = q_row0 + (uint)sgid * 8u + (uint)fm;
    const bool valid_q = rq < p.seq;

    device const float* sinks = (device const float*)(sink_buf + p.sink_off);
    device const float* ck = (device const float*)(ck_buf + p.ck_off)
        + (ulong)(p.slot_row + kvh * p.cap) * p.kv_row;
    device const float* cv = (device const float*)(cv_buf + p.cv_off)
        + (ulong)(p.slot_row + kvh * p.cap) * p.kv_row;
    device const float* kn = (device const float*)(kn_buf + p.kn_off) + (ulong)kvh * p.hd;
    device const float* vn = (device const float*)(vn_buf + p.vn_off) + (ulong)kvh * p.hd;
    device const float* mask_base = (device const float*)(mask_buf + p.mask_off);
    device const float* rel_base = (device const float*)(rel_buf + p.rel_off);
    device const float* keep_base = (device const float*)(keep_buf + p.keep_off);

    const float scale_log2 = p.inv * LOG2E;
    float max_score = valid_q ? (sinks[(ulong)rq * p.heads + head] * LOG2E) : -1.0e30f;
    float sum_score = valid_q ? 1.0f : 0.0f;

    const uint n_dtiles = p.hd / 8u;
    simdgroup_float8x8 Otile[16];
    for (uint id = 0u; id < n_dtiles; ++id) {
        Otile[id] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const GqaTileBounds bnd = bounds[tg % nqt];
    const uint live_min = bnd.live_min;
    const uint live_cap = bnd.live_cap;
    const uint live_end = bnd.live_end;

    device const float* tab_row = (p.has_tab == 1u)
        ? (r_base + ((ulong)rq * p.heads + head) * p.ext)
        : (r_base + ((ulong)head * p.seq + rq) * p.ext);

    uint k0 = (live_cap == 0u) ? p.cap : (live_min & ~15u);
    while (k0 < live_end) {
        if (k0 < p.cap) {
            const uint blk = k0 >> 4u;
            if (blk < 256u && ((bnd.words[blk >> 5u] & (1u << (blk & 31u))) == 0u)) {
                uint next_blk = blk + 1u;
                const uint max_blk = min(256u, (live_cap + 15u) >> 4u);
                while (next_blk < max_blk && ((bnd.words[next_blk >> 5u] & (1u << (next_blk & 31u))) == 0u)) {
                    ++next_blk;
                }
                uint next_k0 = next_blk << 4u;
                if (next_k0 >= live_cap || next_k0 >= p.cap) next_k0 = p.cap;
                k0 = next_k0;
                continue;
            }
        }

        {
            const uint r0 = tix >> 4u;
            const uint c = (tix & 15u) * 8u;
            for (uint h = 0u; h < 2u; ++h) {
                const uint r = r0 + h * 8u;
                const uint k = k0 + r;
                if (k < n && c < p.hd) {
                    device const float* kp = (k < p.cap)
                        ? (ck + (ulong)k * p.kv_row + c)
                        : (kn + (ulong)(k - p.cap) * kv_dim + c);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c)      = half4(*(device const float4*)kp);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c + 4u) = half4(*(device const float4*)(kp + 4u));
                } else {
                    *(threadgroup half4*)(KV_smem + r * LDKV + c)      = half4(0.0h);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c + 4u) = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S[2];
        S[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        S[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dd = 0u; dd < n_dtiles; ++dd) {
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_half8x8 qf, kf0, kf1;
            simdgroup_load(qf,  Q_smem  + (uint)sgid * 8u * LDQ + dd * 8u, LDQ);
            simdgroup_load(kf0, KV_smem + 0u * LDKV + dd * 8u, LDKV, ulong2(0, 0), true);
            simdgroup_load(kf1, KV_smem + 8u * LDKV + dd * 8u, LDKV, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(S[0], qf, kf0, S[0]);
            simdgroup_multiply_accumulate(S[1], qf, kf1, S[1]);
        }

        float s_val[2][2];
        for (uint ik = 0u; ik < 2u; ++ik) {
            auto elems = S[ik].thread_elements();
            const uint k_idx0 = k0 + ik * 8u + uint(fn);
            if (valid_q && k_idx0 + 1u < n) {
                const ulong moff0 = (ulong)rq * n + k_idx0;
                const float2 mv2 = float2(*(device const packed_float2*)(mask_base + moff0));
                if (mv2.x > -1.0e29f || mv2.y > -1.0e29f) {
                    const float2 kv2 = float2(*(device const packed_float2*)(keep_base + moff0));
                    const float2 rv2 = float2(*(device const packed_float2*)(rel_base + moff0));
                    for (uint e = 0u; e < 2u; ++e) {
                        const float mval = (e == 0u) ? mv2.x : mv2.y;
                        if (mval > -1.0e29f) {
                            const float kv_keep = (e == 0u) ? kv2.x : kv2.y;
                            float bias = 0.0f;
                            if (kv_keep != 0.0f) {
                                const uint di = min(uint((e == 0u) ? rv2.x : rv2.y), p.ext - 1u);
                                bias = tab_row[di] * kv_keep;
                            }
                            s_val[ik][e] = elems[e] * scale_log2 + (bias + mval) * LOG2E;
                        } else {
                            s_val[ik][e] = -1.0e30f;
                        }
                    }
                } else {
                    s_val[ik][0] = -1.0e30f;
                    s_val[ik][1] = -1.0e30f;
                }
            } else {
                for (uint e = 0u; e < 2u; ++e) {
                    const uint k_idx = k_idx0 + e;
                    if (valid_q && k_idx < n) {
                        const ulong moff = (ulong)rq * n + k_idx;
                        const float mval = mask_base[moff];
                        if (mval > -1.0e29f) {
                            const float kv_keep = keep_base[moff];
                            float bias = 0.0f;
                            if (kv_keep != 0.0f) {
                                const uint di = min(uint(rel_base[moff]), p.ext - 1u);
                                bias = tab_row[di] * kv_keep;
                            }
                            s_val[ik][e] = elems[e] * scale_log2 + (bias + mval) * LOG2E;
                        } else {
                            s_val[ik][e] = -1.0e30f;
                        }
                    } else {
                        s_val[ik][e] = -1.0e30f;
                    }
                }
            }
        }
        float local_max = max(max(s_val[0][0], s_val[0][1]), max(s_val[1][0], s_val[1][1]));
        local_max = max(local_max, simd_shuffle_xor(local_max, 1));
        local_max = max(local_max, simd_shuffle_xor(local_max, 8));
        const float new_max = max(max_score, local_max);
        const float factor = fast::exp2(max_score - new_max);
        max_score = new_max;
        float p_val[2][2];
        for (uint ik = 0u; ik < 2u; ++ik) {
            for (uint e = 0u; e < 2u; ++e) {
                p_val[ik][e] = fast::exp2(s_val[ik][e] - new_max);
            }
        }
        float local_sum = p_val[0][0] + p_val[0][1] + p_val[1][0] + p_val[1][1];
        local_sum += simd_shuffle_xor(local_sum, 1);
        local_sum += simd_shuffle_xor(local_sum, 8);
        sum_score = sum_score * factor + local_sum;
        for (uint id = 0u; id < n_dtiles; ++id) {
            Otile[id].thread_elements()[0] *= factor;
            Otile[id].thread_elements()[1] *= factor;
        }
        simdgroup_half8x8 P[2];
        P[0].thread_elements()[0] = half(p_val[0][0]);
        P[0].thread_elements()[1] = half(p_val[0][1]);
        P[1].thread_elements()[0] = half(p_val[1][0]);
        P[1].thread_elements()[1] = half(p_val[1][1]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint r0 = tix >> 4u;
            const uint c = (tix & 15u) * 8u;
            for (uint h = 0u; h < 2u; ++h) {
                const uint r = r0 + h * 8u;
                const uint k = k0 + r;
                if (k < n && c < p.hd) {
                    device const float* vp = (k < p.cap)
                        ? (cv + (ulong)k * p.kv_row + c)
                        : (vn + (ulong)(k - p.cap) * kv_dim + c);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c)      = half4(*(device const float4*)vp);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c + 4u) = half4(*(device const float4*)(vp + 4u));
                } else {
                    *(threadgroup half4*)(KV_smem + r * LDKV + c)      = half4(0.0h);
                    *(threadgroup half4*)(KV_smem + r * LDKV + c + 4u) = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint id = 0u; id < n_dtiles; ++id) {
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_half8x8 vf0, vf1;
            simdgroup_load(vf0, KV_smem + 0u * LDKV + id * 8u, LDKV);
            simdgroup_load(vf1, KV_smem + 8u * LDKV + id * 8u, LDKV);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(Otile[id], P[0], vf0, Otile[id]);
            simdgroup_multiply_accumulate(Otile[id], P[1], vf1, Otile[id]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint next_k0 = k0 + BK;
        if (k0 < p.cap && next_k0 >= live_cap && next_k0 < p.cap) next_k0 = p.cap;
        k0 = next_k0;
    }

    if (valid_q) {
        const float inv_l = (sum_score > 0.0f) ? (1.0f / sum_score) : 0.0f;
        device float* op = (device float*)(out_buf + p.out_off)
            + (ulong)rq * q_dim + head * p.hd + uint(fn);
        device const float* gp = (device const float*)(gate_buf + p.gate_off)
            + (ulong)rq * q_dim + head * p.hd + uint(fn);
        for (uint id = 0u; id < n_dtiles; ++id) {
            float2 o = float2(Otile[id].thread_elements()[0], Otile[id].thread_elements()[1]) * inv_l;
            const float2 g = *(device const float2*)(gp + id * 8u);
            o.x *= rlx_sigmoid(g.x);
            o.y *= rlx_sigmoid(g.y);
            *(device float2*)(op + id * 8u) = o;
        }
    }
}

struct MoeRouteParams {
    ulong logits_off;
    ulong bias_off;
    ulong out_off;
    uint seq;
    uint e;
    uint k;
    float tiny;
    float route_scale;
};

kernel void rlx_moe_route(
    device const uchar* logits_buf [[buffer(0)]],
    device const uchar* bias_buf   [[buffer(1)]],
    device uchar*       out_buf    [[buffer(2)]],
    constant MoeRouteParams& p     [[buffer(3)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg >= p.seq) return;
    threadgroup float sc_tg[256];
    threadgroup float ch_tg[256];
    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];
    const uint nsg = (p.e + 31u) >> 5u;
    device const float* lg = (device const float*)(logits_buf + p.logits_off) + (ulong)tg * p.e;
    device const float* bs = (device const float*)(bias_buf + p.bias_off);
    if (tid < p.e) {
        const float s = rlx_sigmoid(lg[tid]);
        sc_tg[tid] = s;
        ch_tg[tid] = s + bs[tid];
    } else {
        sc_tg[tid] = 0.0f;
        ch_tg[tid] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_idx = (device float*)(out_buf + p.out_off) + (ulong)tg * p.k;
    device float* out_wts = (device float*)(out_buf + p.out_off) + (ulong)(p.seq + tg) * p.k;
    float wsum = 0.0f;
    for (uint ki = 0u; ki < p.k; ++ki) {
        const float v = ch_tg[tid];
        const float mx = simd_max(v);
        const uint win_lane = simd_min((v == mx) ? lane : 32u);
        if (lane == win_lane) {
            sg_val[sgid] = mx;
            sg_idx[sgid] = sgid * 32u + win_lane;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bmx = sg_val[0];
            uint bi = sg_idx[0];
            for (uint s_i = 1u; s_i < nsg; ++s_i) {
                if (sg_val[s_i] > bmx || (sg_val[s_i] == bmx && sg_idx[s_i] < bi)) {
                    bmx = sg_val[s_i];
                    bi = sg_idx[s_i];
                }
            }
            ch_tg[bi] = -INFINITY;
            out_idx[ki] = float(bi);
            const float w = sc_tg[bi];
            out_wts[ki] = w;
            wsum += w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        const float denom = wsum + p.tiny;
        for (uint ki = 0u; ki < p.k; ++ki) {
            out_wts[ki] = (out_wts[ki] / denom) * p.route_scale;
        }
    }
}

struct MoeRouteMmParams {
    ulong x_off;
    ulong w_off;
    ulong bias_off;
    ulong out_off;
    uint h;
    uint e;
    uint k;
    float tiny;
    float route_scale;
    uint transposed;
    uint seq;
    uint _pad2;
};

kernel void rlx_moe_route_gemv_sk4(
    device const uchar* x_buf    [[buffer(0)]],
    device const uchar* w_buf    [[buffer(1)]],
    device float*       part     [[buffer(2)]],
    constant MoeRouteMmParams& p [[buffer(3)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint e = tg.x * 2u + sgid;
    const uint sk = tg.y;
    const uint row = tg.z;
    if (e >= p.e || row >= p.seq) return;
    const uint h4 = p.h >> 2u;
    const uint per_sk = (h4 + 3u) >> 2u;
    const uint c0 = sk * per_sk;
    const uint c1 = min(h4, c0 + per_sk);
    device const packed_float4* x4 = (device const packed_float4*)(x_buf + p.x_off) + (ulong)row * h4;
    float acc = 0.0f;
    if (p.transposed == 1u) {
        device const packed_float4* w4 = (device const packed_float4*)((device const float*)(w_buf + p.w_off) + (ulong)e * p.h);
        for (uint c4 = c0 + lane; c4 < c1; c4 += 32u) {
            const float4 a = float4(x4[c4]);
            const float4 b = float4(w4[c4]);
            acc += (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
        }
    } else if (p.transposed == 2u) {
        device const ushort* wr = (device const ushort*)(w_buf + p.w_off) + (ulong)e * p.h;
        if (((p.w_off + (ulong)e * p.h * 2ul) & 7ul) == 0ul) {
            device const uint2* w2 = (device const uint2*)wr;
            for (uint c4 = c0 + lane; c4 < c1; c4 += 32u) {
                const float4 a = float4(x4[c4]);
                const uint2 u = w2[c4];
                const float4 b = float4(
                    as_type<float>(u.x << 16u),
                    as_type<float>(u.x & 0xFFFF0000u),
                    as_type<float>(u.y << 16u),
                    as_type<float>(u.y & 0xFFFF0000u)
                );
                acc += (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
            }
        } else {
            for (uint c4 = c0 + lane; c4 < c1; c4 += 32u) {
                const float4 a = float4(x4[c4]);
                const uint idx = c4 * 4u;
                const float4 b = float4(
                    as_type<float>(uint(wr[idx]) << 16u),
                    as_type<float>(uint(wr[idx + 1u]) << 16u),
                    as_type<float>(uint(wr[idx + 2u]) << 16u),
                    as_type<float>(uint(wr[idx + 3u]) << 16u)
                );
                acc += (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
            }
        }
    } else {
        device const float* w_col = (device const float*)(w_buf + p.w_off) + e;
        for (uint c4 = c0 + lane; c4 < c1; c4 += 32u) {
            const float4 a = float4(x4[c4]);
            const ulong c = (ulong)c4 * 4u;
            acc += a.x * w_col[c * p.e] + a.y * w_col[(c + 1u) * p.e] + a.z * w_col[(c + 2u) * p.e] + a.w * w_col[(c + 3u) * p.e];
        }
    }
    const float tot = simd_sum(acc);
    if (lane == 0u) part[row * 1024u + sk * 256u + e] = tot;
}

kernel void rlx_moe_route_topk_par(
    device const float* part     [[buffer(0)]],
    device const uchar* bias_buf [[buffer(1)]],
    device uchar*       out_buf  [[buffer(2)]],
    constant MoeRouteMmParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]])
{
    device const float* bias = (device const float*)(bias_buf + p.bias_off);
    float sc[8];
    float ch[8];
    for (uint c = 0u; c < 8u; ++c) {
        const uint e = c * 32u + lane;
        if (e < p.e) {
            const float lg = part[e] + part[256u + e] + part[512u + e] + part[768u + e];
            const float sv = rlx_sigmoid(lg);
            sc[c] = sv;
            ch[c] = sv + bias[e];
        } else {
            sc[c] = 0.0f;
            ch[c] = -INFINITY;
        }
    }
    device float* out_idx = (device float*)(out_buf + p.out_off);
    device float* out_wts = out_idx + p.k;
    float wbuf[16];
    float wsum = 0.0f;
    for (uint ki = 0u; ki < p.k; ++ki) {
        float bm = ch[0];
        uint bi = lane;
        for (uint c = 1u; c < 8u; ++c) {
            if (ch[c] > bm) {
                bm = ch[c];
                bi = c * 32u + lane;
            }
        }
        const float mx = simd_max(bm);
        const uint win = simd_min((bm == mx) ? bi : 0xffffffffu);
        float w_lane = 0.0f;
        if ((win & 31u) == lane) {
            const uint wc = win >> 5u;
            w_lane = sc[wc];
            ch[wc] = -INFINITY;
        }
        const float win_sc = simd_sum(w_lane);
        if (lane == 0u) {
            out_idx[ki] = float(win);
            wbuf[ki] = win_sc;
            wsum += win_sc;
        }
    }
    if (lane == 0u) {
        const float denom = wsum + p.tiny;
        for (uint ki = 0u; ki < p.k; ++ki) {
            out_wts[ki] = (wbuf[ki] / denom) * p.route_scale;
        }
    }
}

struct MoeSwigluParams {
    ulong x_off;
    ulong sc_off;
    ulong eidx_off;
    ulong out_off;
    uint rows;
    uint inter;
    float gc;
    float uc;
    uint has_scale;
    uint _pad;
};

kernel void rlx_moe_swiglu(
    device const uchar* x_buf    [[buffer(0)]],
    device const uchar* sc_buf   [[buffer(1)]],
    device const uchar* eidx_buf [[buffer(2)]],
    device uchar*       out_buf  [[buffer(3)]],
    constant MoeSwigluParams& p  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.inter || r >= p.rows) return;
    device const float* x = (device const float*)(x_buf + p.x_off);
    device float* out = (device float*)(out_buf + p.out_off);
    const ulong at = (ulong)r * 2u * p.inter + c;
    float gate = x[at];
    float up = x[at + p.inter];
    if (p.has_scale != 0u) {
        device const float* eidx = (device const float*)(eidx_buf + p.eidx_off);
        device const float* sc = (device const float*)(sc_buf + p.sc_off);
        const float s = sc[uint(eidx[r])];
        gate *= s;
        up *= s;
    }
    const float gcap = p.gc * tanh(clamp(gate / p.gc, -15.0f, 15.0f));
    const float ucap = p.uc * tanh(clamp(up / p.uc, -15.0f, 15.0f));
    out[(ulong)r * p.inter + c] = (gcap * rlx_sigmoid(gate)) * ucap;
}

struct MoeW2ReduceParams {
    ulong x_off;
    ulong wts_off;
    ulong sc_off;
    ulong eidx_off;
    ulong out_off;
    uint seq;
    uint k;
    uint h;
    uint has_scale;
};

kernel void rlx_moe_w2_reduce(
    device const uchar* x_buf    [[buffer(0)]],
    device const uchar* wts_buf  [[buffer(1)]],
    device const uchar* sc_buf   [[buffer(2)]],
    device const uchar* eidx_buf [[buffer(3)]],
    device uchar*       out_buf  [[buffer(4)]],
    constant MoeW2ReduceParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint s = gid.y;
    if (c >= p.h || s >= p.seq) return;
    device const float* x = (device const float*)(x_buf + p.x_off);
    device const float* wts = (device const float*)(wts_buf + p.wts_off);
    device float* out = (device float*)(out_buf + p.out_off);
    float acc = 0.0f;
    for (uint t = 0u; t < p.k; ++t) {
        const ulong row = (ulong)s * p.k + t;
        float v = x[row * p.h + c];
        if (p.has_scale != 0u) {
            device const float* eidx = (device const float*)(eidx_buf + p.eidx_off);
            device const float* sc = (device const float*)(sc_buf + p.sc_off);
            v *= sc[uint(eidx[row])];
        }
        acc = fma(v, wts[row], acc);
    }
    out[(ulong)s * p.h + c] = acc;
}

struct GateDownParams {
    ulong cur_off;
    ulong msg_off;
    ulong w_off;
    ulong ga_off;
    ulong ba_off;
    ulong gb_off;
    ulong bb_off;
    ulong out_off;
    uint seq;
    uint h;
    uint rank;
    float eps;
    uint split_k;
    uint _pad;
};

kernel void rlx_gate_down_transpose(
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint& rank     [[buffer(2)]],
    constant uint& k2       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= k2 || r >= rank) return;
    dst[(ulong)r * k2 + c] = src[(ulong)c * rank + r];
}

kernel void rlx_gate_down_norms(
    device const uchar* cur_buf  [[buffer(0)]],
    device const uchar* msg_buf  [[buffer(1)]],
    device float*       norms    [[buffer(2)]],
    constant GateDownParams& p   [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.seq) return;
    threadgroup float sg_h[8], sg_m[8];
    const uint h4 = p.h >> 2u;
    device const float4* hp = (device const float4*)((device const float*)(cur_buf + p.cur_off) + (ulong)row * p.h);
    device const float4* mp = (device const float4*)((device const float*)(msg_buf + p.msg_off) + (ulong)row * p.h);
    float sh = 0.0f, sm = 0.0f;
    for (uint c4 = tid; c4 < h4; c4 += 256u) {
        const float4 hv = hp[c4], mv = mp[c4];
        sh += (hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w);
        sm += (mv.x * mv.x + mv.y * mv.y) + (mv.z * mv.z + mv.w * mv.w);
    }
    const float ph = simd_sum(sh), pm = simd_sum(sm);
    if (lane == 0u) { sg_h[sgid] = ph; sg_m[sgid] = pm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = sg_h[0], tm = sg_m[0];
        for (uint s = 1u; s < 8u; ++s) { th += sg_h[s]; tm += sg_m[s]; }
        norms[row] = rsqrt(th / float(p.h) + p.eps);
        norms[p.seq + row] = rsqrt(tm / float(p.h) + p.eps);
    }
}

constant uint RGD_STEEL_T   = 64u;
constant uint RGD_STEEL_K   = 32u;
constant uint RGD_STEEL_PAD = RGD_STEEL_K + 8u;

kernel void rlx_gate_down_steel_f16(
    device const uchar* cur_buf    [[buffer(0)]],
    device const uchar* msg_buf    [[buffer(1)]],
    device const uchar* down_t_buf [[buffer(2)]],
    device const uchar* ga_buf     [[buffer(3)]],
    device const uchar* ba_buf     [[buffer(4)]],
    device const uchar* gb_buf     [[buffer(5)]],
    device const uchar* bb_buf     [[buffer(6)]],
    device const float* norms      [[buffer(7)]],
    device uchar*       out_buf    [[buffer(8)]],
    constant GateDownParams& p     [[buffer(9)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort slid [[thread_index_in_simdgroup]])
{
    threadgroup half As[RGD_STEEL_T * RGD_STEEL_PAD];
    threadgroup half Bs[RGD_STEEL_T * RGD_STEEL_PAD];

    const uint row0 = tgid.x * RGD_STEEL_T;
    const uint col0 = tgid.y * RGD_STEEL_T;
    const uint tix  = (uint)sgid * 32u + (uint)slid;
    const uint lane = tix >> 2u;
    const uint kq   = (tix & 3u) * 8u;
    const uint stride = 2u * p.h;

    const uint r_lo = row0 + lane;
    const uint r_hi = row0 + lane + 32u;
    const bool r_lo_ok = r_lo < p.seq;
    const bool r_hi_ok = r_hi < p.seq;
    const uint r_lo_c = min(r_lo, p.seq - 1u);
    const uint r_hi_c = min(r_hi, p.seq - 1u);
    const float ih_lo = norms[r_lo_c], im_lo = norms[p.seq + r_lo_c];
    const float ih_hi = norms[r_hi_c], im_hi = norms[p.seq + r_hi_c];
    device const float* h_base = (device const float*)(cur_buf + p.cur_off);
    device const float* m_base = (device const float*)(msg_buf + p.msg_off);
    device const float* hrow_lo = h_base + (ulong)r_lo_c * p.h;
    device const float* mrow_lo = m_base + (ulong)r_lo_c * p.h;
    device const float* hrow_hi = h_base + (ulong)r_hi_c * p.h;
    device const float* mrow_hi = m_base + (ulong)r_hi_c * p.h;
    device const float* ga = (device const float*)(ga_buf + p.ga_off);
    device const float* ba = (device const float*)(ba_buf + p.ba_off);
    device const float* gb = (device const float*)(gb_buf + p.gb_off);
    device const float* bb = (device const float*)(bb_buf + p.bb_off);

    const uint c_lo = col0 + lane;
    const uint c_hi = col0 + lane + 32u;
    const bool c_lo_ok = c_lo < p.rank;
    const bool c_hi_ok = c_hi < p.rank;
    device const float* down_t = (device const float*)(down_t_buf + p.w_off);
    device const float* wrow_lo = down_t + (ulong)min(c_lo, p.rank - 1u) * stride;
    device const float* wrow_hi = down_t + (ulong)min(c_hi, p.rank - 1u) * stride;

    const uint wr = (uint)sgid >> 1u;
    const uint wc = (uint)sgid & 1u;

    simdgroup_float8x8 acc[4][4];
    for (uint mi = 0u; mi < 4u; ++mi)
        for (uint ni = 0u; ni < 4u; ++ni)
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint nk = (stride + RGD_STEEL_K - 1u) / RGD_STEEL_K;
    const bool h_aligned = (p.h & 31u) == 0u;
    for (uint b = 0u; b < nk; ++b) {
        const uint k0 = b * RGD_STEEL_K;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (h_aligned && (k0 + RGD_STEEL_K <= stride)) {
            const bool in_h = k0 < p.h;
            const uint krel = in_h ? (k0 + kq) : (k0 - p.h + kq);
            const float4 g0 = *(device const float4*)((in_h ? ga : gb) + krel);
            const float4 g1 = *(device const float4*)((in_h ? ga : gb) + krel + 4u);
            const float4 b0 = *(device const float4*)((in_h ? ba : bb) + krel);
            const float4 b1 = *(device const float4*)((in_h ? ba : bb) + krel + 4u);
            if (r_lo_ok) {
                device const float* sp = in_h ? (hrow_lo + krel) : (mrow_lo + krel);
                const float sc = in_h ? ih_lo : im_lo;
                const float4 v0 = *(device const float4*)sp * (sc * g0) + b0;
                const float4 v1 = *(device const float4*)(sp + 4u) * (sc * g1) + b1;
                *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq)      = half4(v0);
                *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq + 4u) = half4(v1);
            } else {
                *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq)      = half4(0.0h);
                *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq + 4u) = half4(0.0h);
            }
            if (r_hi_ok) {
                device const float* sp = in_h ? (hrow_hi + krel) : (mrow_hi + krel);
                const float sc = in_h ? ih_hi : im_hi;
                const float4 v0 = *(device const float4*)sp * (sc * g0) + b0;
                const float4 v1 = *(device const float4*)(sp + 4u) * (sc * g1) + b1;
                *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq)      = half4(v0);
                *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq + 4u) = half4(v1);
            } else {
                *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq)      = half4(0.0h);
                *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq + 4u) = half4(0.0h);
            }
        } else {
            half al[8], ah[8];
            for (uint t = 0u; t < 8u; ++t) {
                const uint kc = k0 + kq + t;
                if (kc >= stride) {
                    al[t] = 0.0h; ah[t] = 0.0h;
                } else if (kc < p.h) {
                    const float g = ga[kc], bv = ba[kc];
                    al[t] = r_lo_ok ? half((hrow_lo[kc] * ih_lo) * g + bv) : 0.0h;
                    ah[t] = r_hi_ok ? half((hrow_hi[kc] * ih_hi) * g + bv) : 0.0h;
                } else {
                    const uint k2 = kc - p.h;
                    const float g = gb[k2], bv = bb[k2];
                    al[t] = r_lo_ok ? half((mrow_lo[k2] * im_lo) * g + bv) : 0.0h;
                    ah[t] = r_hi_ok ? half((mrow_hi[k2] * im_hi) * g + bv) : 0.0h;
                }
            }
            *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq)            = half4(al[0], al[1], al[2], al[3]);
            *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq + 4u)       = half4(al[4], al[5], al[6], al[7]);
            *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq)      = half4(ah[0], ah[1], ah[2], ah[3]);
            *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq + 4u) = half4(ah[4], ah[5], ah[6], ah[7]);
        }

        if (k0 + kq + 8u <= stride) {
            *(threadgroup half4*)(Bs + lane * RGD_STEEL_PAD + kq) =
                c_lo_ok ? half4(*(device const float4*)(wrow_lo + k0 + kq)) : half4(0.0h);
            *(threadgroup half4*)(Bs + lane * RGD_STEEL_PAD + kq + 4u) =
                c_lo_ok ? half4(*(device const float4*)(wrow_lo + k0 + kq + 4u)) : half4(0.0h);
            *(threadgroup half4*)(Bs + (lane + 32u) * RGD_STEEL_PAD + kq) =
                c_hi_ok ? half4(*(device const float4*)(wrow_hi + k0 + kq)) : half4(0.0h);
            *(threadgroup half4*)(Bs + (lane + 32u) * RGD_STEEL_PAD + kq + 4u) =
                c_hi_ok ? half4(*(device const float4*)(wrow_hi + k0 + kq + 4u)) : half4(0.0h);
        } else {
            half bl[8], bh[8];
            for (uint t = 0u; t < 8u; ++t) {
                const uint kc = k0 + kq + t;
                bl[t] = (c_lo_ok && kc < stride) ? half(wrow_lo[kc]) : 0.0h;
                bh[t] = (c_hi_ok && kc < stride) ? half(wrow_hi[kc]) : 0.0h;
            }
            *(threadgroup half4*)(Bs + lane * RGD_STEEL_PAD + kq)            = half4(bl[0], bl[1], bl[2], bl[3]);
            *(threadgroup half4*)(Bs + lane * RGD_STEEL_PAD + kq + 4u)       = half4(bl[4], bl[5], bl[6], bl[7]);
            *(threadgroup half4*)(Bs + (lane + 32u) * RGD_STEEL_PAD + kq)      = half4(bh[0], bh[1], bh[2], bh[3]);
            *(threadgroup half4*)(Bs + (lane + 32u) * RGD_STEEL_PAD + kq + 4u) = half4(bh[4], bh[5], bh[6], bh[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < RGD_STEEL_K; ks += 8u) {
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_load(a0, As + (wr * 32u + 0u)  * RGD_STEEL_PAD + ks, RGD_STEEL_PAD);
            simdgroup_load(a1, As + (wr * 32u + 8u)  * RGD_STEEL_PAD + ks, RGD_STEEL_PAD);
            simdgroup_load(a2, As + (wr * 32u + 16u) * RGD_STEEL_PAD + ks, RGD_STEEL_PAD);
            simdgroup_load(a3, As + (wr * 32u + 24u) * RGD_STEEL_PAD + ks, RGD_STEEL_PAD);
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_half8x8 w;
                simdgroup_load(w, Bs + (wc * 32u + ni * 8u) * RGD_STEEL_PAD + ks,
                               RGD_STEEL_PAD, ulong2(0, 0), true);
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(acc[0][ni], a0, w, acc[0][ni]);
                simdgroup_multiply_accumulate(acc[1][ni], a1, w, acc[1][ni]);
                simdgroup_multiply_accumulate(acc[2][ni], a2, w, acc[2][ni]);
                simdgroup_multiply_accumulate(acc[3][ni], a3, w, acc[3][ni]);
            }
        }
    }

    const short qid = short(slid >> 2u);
    const short fm = (qid & 4) + ((short(slid) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(slid) & 1) << 1);
    const uint col0_w = col0 + wc * 32u;
    device float* out = (device float*)(out_buf + p.out_off);
    for (uint mi = 0u; mi < 4u; ++mi) {
        const uint rr = row0 + wr * 32u + mi * 8u + uint(fm);
        if (rr < p.seq) {
            device float* drow = out + (ulong)rr * p.rank;
            for (uint ni = 0u; ni < 4u; ++ni) {
                const uint cc = col0_w + ni * 8u + uint(fn);
                const float2 v = float2(acc[mi][ni].thread_elements()[0],
                                        acc[mi][ni].thread_elements()[1]);
                if ((p.rank & 1u) == 0u && cc + 1u < p.rank) {
                    *(device float2*)(drow + cc) = v;
                } else if (cc < p.rank) {
                    drow[cc] = v.x;
                    if (cc + 1u < p.rank) drow[cc + 1u] = v.y;
                }
            }
        }
    }
}

kernel void rlx_gate_down_steel_f16_sk(
    device const uchar* cur_buf    [[buffer(0)]],
    device const uchar* msg_buf    [[buffer(1)]],
    device const uchar* down_t_buf [[buffer(2)]],
    device const uchar* ga_buf     [[buffer(3)]],
    device const uchar* ba_buf     [[buffer(4)]],
    device const uchar* gb_buf     [[buffer(5)]],
    device const uchar* bb_buf     [[buffer(6)]],
    device const float* norms      [[buffer(7)]],
    device float*       scr        [[buffer(8)]],
    constant GateDownParams& p     [[buffer(9)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort slid [[thread_index_in_simdgroup]])
{
    threadgroup half As[RGD_STEEL_T * RGD_STEEL_PAD];
    threadgroup half Bs[RGD_STEEL_T * RGD_STEEL_PAD];

    const uint row0 = tgid.x * RGD_STEEL_T;
    const uint s    = tgid.y;
    const uint col0 = tgid.z * RGD_STEEL_T;
    const uint tix  = (uint)sgid * 32u + (uint)slid;
    const uint lane = tix >> 2u;
    const uint kq   = (tix & 3u) * 8u;
    const uint stride = 2u * p.h;
    const uint nb_total = (stride + RGD_STEEL_K - 1u) / RGD_STEEL_K;
    const uint nb = (nb_total + p.split_k - 1u) / p.split_k;
    const uint b0 = s * nb;
    const uint b1 = min(nb_total, b0 + nb);
    if (b0 >= b1) return;

    const uint r_lo = row0 + lane;
    const uint r_hi = row0 + lane + 32u;
    const bool r_lo_ok = r_lo < p.seq;
    const bool r_hi_ok = r_hi < p.seq;
    const uint r_lo_c = min(r_lo, p.seq - 1u);
    const uint r_hi_c = min(r_hi, p.seq - 1u);
    const float ih_lo = norms[r_lo_c], im_lo = norms[p.seq + r_lo_c];
    const float ih_hi = norms[r_hi_c], im_hi = norms[p.seq + r_hi_c];
    device const float* h_base = (device const float*)(cur_buf + p.cur_off);
    device const float* m_base = (device const float*)(msg_buf + p.msg_off);
    device const float* hrow_lo = h_base + (ulong)r_lo_c * p.h;
    device const float* mrow_lo = m_base + (ulong)r_lo_c * p.h;
    device const float* hrow_hi = h_base + (ulong)r_hi_c * p.h;
    device const float* mrow_hi = m_base + (ulong)r_hi_c * p.h;
    device const float* ga = (device const float*)(ga_buf + p.ga_off);
    device const float* ba = (device const float*)(ba_buf + p.ba_off);
    device const float* gb = (device const float*)(gb_buf + p.gb_off);
    device const float* bb = (device const float*)(bb_buf + p.bb_off);

    const uint c_lo = col0 + lane;
    const uint c_hi = col0 + lane + 32u;
    const bool c_lo_ok = c_lo < p.rank;
    const bool c_hi_ok = c_hi < p.rank;
    device const float* down_t = (device const float*)(down_t_buf + p.w_off);
    device const float* wrow_lo = down_t + (ulong)min(c_lo, p.rank - 1u) * stride;
    device const float* wrow_hi = down_t + (ulong)min(c_hi, p.rank - 1u) * stride;

    const uint wr = (uint)sgid >> 1u;
    const uint wc = (uint)sgid & 1u;

    simdgroup_float8x8 acc[4][4];
    for (uint mi = 0u; mi < 4u; ++mi)
        for (uint ni = 0u; ni < 4u; ++ni)
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool h_aligned = (p.h & 31u) == 0u;
    for (uint b = b0; b < b1; ++b) {
        const uint k0 = b * RGD_STEEL_K;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (h_aligned && (k0 + RGD_STEEL_K <= stride)) {
            const bool in_h = k0 < p.h;
            const uint krel = in_h ? (k0 + kq) : (k0 - p.h + kq);
            const float4 g0 = *(device const float4*)((in_h ? ga : gb) + krel);
            const float4 g1 = *(device const float4*)((in_h ? ga : gb) + krel + 4u);
            const float4 b0v = *(device const float4*)((in_h ? ba : bb) + krel);
            const float4 b1v = *(device const float4*)((in_h ? ba : bb) + krel + 4u);
            if (r_lo_ok) {
                device const float* sp = in_h ? (hrow_lo + krel) : (mrow_lo + krel);
                const float sc = in_h ? ih_lo : im_lo;
                const float4 v0 = *(device const float4*)sp * (sc * g0) + b0v;
                const float4 v1 = *(device const float4*)(sp + 4u) * (sc * g1) + b1v;
                *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq)      = half4(v0);
                *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq + 4u) = half4(v1);
            } else {
                *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq)      = half4(0.0h);
                *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq + 4u) = half4(0.0h);
            }
            if (r_hi_ok) {
                device const float* sp = in_h ? (hrow_hi + krel) : (mrow_hi + krel);
                const float sc = in_h ? ih_hi : im_hi;
                const float4 v0 = *(device const float4*)sp * (sc * g0) + b0v;
                const float4 v1 = *(device const float4*)(sp + 4u) * (sc * g1) + b1v;
                *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq)      = half4(v0);
                *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq + 4u) = half4(v1);
            } else {
                *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq)      = half4(0.0h);
                *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq + 4u) = half4(0.0h);
            }
        } else {
            half al[8], ah[8];
            for (uint t = 0u; t < 8u; ++t) {
                const uint kc = k0 + kq + t;
                if (kc >= stride) {
                    al[t] = 0.0h; ah[t] = 0.0h;
                } else if (kc < p.h) {
                    const float g = ga[kc], bv = ba[kc];
                    al[t] = r_lo_ok ? half((hrow_lo[kc] * ih_lo) * g + bv) : 0.0h;
                    ah[t] = r_hi_ok ? half((hrow_hi[kc] * ih_hi) * g + bv) : 0.0h;
                } else {
                    const uint k2 = kc - p.h;
                    const float g = gb[k2], bv = bb[k2];
                    al[t] = r_lo_ok ? half((mrow_lo[k2] * im_lo) * g + bv) : 0.0h;
                    ah[t] = r_hi_ok ? half((mrow_hi[k2] * im_hi) * g + bv) : 0.0h;
                }
            }
            *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq)            = half4(al[0], al[1], al[2], al[3]);
            *(threadgroup half4*)(As + lane * RGD_STEEL_PAD + kq + 4u)       = half4(al[4], al[5], al[6], al[7]);
            *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq)      = half4(ah[0], ah[1], ah[2], ah[3]);
            *(threadgroup half4*)(As + (lane + 32u) * RGD_STEEL_PAD + kq + 4u) = half4(ah[4], ah[5], ah[6], ah[7]);
        }

        if (k0 + kq + 8u <= stride) {
            *(threadgroup half4*)(Bs + lane * RGD_STEEL_PAD + kq) =
                c_lo_ok ? half4(*(device const float4*)(wrow_lo + k0 + kq)) : half4(0.0h);
            *(threadgroup half4*)(Bs + lane * RGD_STEEL_PAD + kq + 4u) =
                c_lo_ok ? half4(*(device const float4*)(wrow_lo + k0 + kq + 4u)) : half4(0.0h);
            *(threadgroup half4*)(Bs + (lane + 32u) * RGD_STEEL_PAD + kq) =
                c_hi_ok ? half4(*(device const float4*)(wrow_hi + k0 + kq)) : half4(0.0h);
            *(threadgroup half4*)(Bs + (lane + 32u) * RGD_STEEL_PAD + kq + 4u) =
                c_hi_ok ? half4(*(device const float4*)(wrow_hi + k0 + kq + 4u)) : half4(0.0h);
        } else {
            half bl[8], bh[8];
            for (uint t = 0u; t < 8u; ++t) {
                const uint kc = k0 + kq + t;
                bl[t] = (c_lo_ok && kc < stride) ? half(wrow_lo[kc]) : 0.0h;
                bh[t] = (c_hi_ok && kc < stride) ? half(wrow_hi[kc]) : 0.0h;
            }
            *(threadgroup half4*)(Bs + lane * RGD_STEEL_PAD + kq)            = half4(bl[0], bl[1], bl[2], bl[3]);
            *(threadgroup half4*)(Bs + lane * RGD_STEEL_PAD + kq + 4u)       = half4(bl[4], bl[5], bl[6], bl[7]);
            *(threadgroup half4*)(Bs + (lane + 32u) * RGD_STEEL_PAD + kq)      = half4(bh[0], bh[1], bh[2], bh[3]);
            *(threadgroup half4*)(Bs + (lane + 32u) * RGD_STEEL_PAD + kq + 4u) = half4(bh[4], bh[5], bh[6], bh[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < RGD_STEEL_K; ks += 8u) {
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_load(a0, As + (wr * 32u + 0u)  * RGD_STEEL_PAD + ks, RGD_STEEL_PAD);
            simdgroup_load(a1, As + (wr * 32u + 8u)  * RGD_STEEL_PAD + ks, RGD_STEEL_PAD);
            simdgroup_load(a2, As + (wr * 32u + 16u) * RGD_STEEL_PAD + ks, RGD_STEEL_PAD);
            simdgroup_load(a3, As + (wr * 32u + 24u) * RGD_STEEL_PAD + ks, RGD_STEEL_PAD);
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_half8x8 w;
                simdgroup_load(w, Bs + (wc * 32u + ni * 8u) * RGD_STEEL_PAD + ks,
                               RGD_STEEL_PAD, ulong2(0, 0), true);
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(acc[0][ni], a0, w, acc[0][ni]);
                simdgroup_multiply_accumulate(acc[1][ni], a1, w, acc[1][ni]);
                simdgroup_multiply_accumulate(acc[2][ni], a2, w, acc[2][ni]);
                simdgroup_multiply_accumulate(acc[3][ni], a3, w, acc[3][ni]);
            }
        }
    }

    const short qid = short(slid >> 2u);
    const short fm = (qid & 4) + ((short(slid) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(slid) & 1) << 1);
    const uint col0_w = col0 + wc * 32u;
    device float* pbase = scr + 2u * p.seq + (ulong)s * p.seq * p.rank;
    for (uint mi = 0u; mi < 4u; ++mi) {
        const uint rr = row0 + wr * 32u + mi * 8u + uint(fm);
        if (rr < p.seq) {
            device float* prow = pbase + (ulong)rr * p.rank;
            for (uint ni = 0u; ni < 4u; ++ni) {
                const uint cc = col0_w + ni * 8u + uint(fn);
                const float2 v = float2(acc[mi][ni].thread_elements()[0],
                                        acc[mi][ni].thread_elements()[1]);
                if ((p.rank & 1u) == 0u && cc + 1u < p.rank) {
                    *(device float2*)(prow + cc) = v;
                } else if (cc < p.rank) {
                    prow[cc] = v.x;
                    if (cc + 1u < p.rank) prow[cc + 1u] = v.y;
                }
            }
        }
    }
}

kernel void rlx_gate_down_reduce(
    device const float* scr     [[buffer(0)]],
    device uchar*       out_buf [[buffer(1)]],
    constant GateDownParams& p  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.rank || r >= p.seq) return;
    device const float* part = scr + 2u * p.seq;
    float acc = 0.0f;
    for (uint s = 0u; s < p.split_k; ++s) {
        acc += part[((ulong)s * p.seq + r) * p.rank + c];
    }
    ((device float*)(out_buf + p.out_off))[(ulong)r * p.rank + c] = acc;
}

kernel void rlx_gate_down(
    device const uchar* cur_buf [[buffer(0)]],
    device const uchar* msg_buf [[buffer(1)]],
    device const uchar* w_buf   [[buffer(2)]],
    device const uchar* ga_buf  [[buffer(3)]],
    device const uchar* ba_buf  [[buffer(4)]],
    device const uchar* gb_buf  [[buffer(5)]],
    device const uchar* bb_buf  [[buffer(6)]],
    device uchar*       out_buf [[buffer(7)]],
    constant GateDownParams& p  [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint sk = max(p.split_k, 1u);
    const uint tg_s = tg / sk;
    const uint tg_k = tg - tg_s * sk;
    if (tg_s >= p.seq) return;
    threadgroup float sg_a[8];
    threadgroup float sg_b[8];
    threadgroup float4 part4[256];

    device const float* cur = (device const float*)(cur_buf + p.cur_off) + (ulong)tg_s * p.h;
    device const float* msg = (device const float*)(msg_buf + p.msg_off) + (ulong)tg_s * p.h;
    device const float* ga  = (device const float*)(ga_buf + p.ga_off);
    device const float* ba  = (device const float*)(ba_buf + p.ba_off);
    device const float* gb  = (device const float*)(gb_buf + p.gb_off);
    device const float* bb  = (device const float*)(bb_buf + p.bb_off);

    float sa = 0.0f, sb = 0.0f;
    const uint h4 = p.h >> 2u;
    device const float4* cur4 = (device const float4*)cur;
    device const float4* msg4 = (device const float4*)msg;
    for (uint c4 = tid; c4 < h4; c4 += 256u) {
        const float4 va = cur4[c4], vb = msg4[c4];
        sa += (va.x * va.x + va.y * va.y) + (va.z * va.z + va.w * va.w);
        sb += (vb.x * vb.x + vb.y * vb.y) + (vb.z * vb.z + vb.w * vb.w);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (lane == 0u) { sg_a[sgid] = sa; sg_b[sgid] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float ta = (lane < 8u) ? sg_a[lane] : 0.0f;
        float tb = (lane < 8u) ? sg_b[lane] : 0.0f;
        ta = simd_sum(ta); tb = simd_sum(tb);
        if (lane == 0u) {
            sg_a[0] = rsqrt(ta / float(p.h) + p.eps);
            sg_b[0] = rsqrt(tb / float(p.h) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_a = sg_a[0];
    const float inv_b = sg_b[0];

    const uint k2 = 2u * p.h;
    const uint k0 = (k2 * tg_k) / sk;
    const uint k1 = (k2 * (tg_k + 1u)) / sk;
    const uint rc4 = p.rank >> 2u;
    const uint col4 = tid % rc4;
    const uint klane = tid / rc4;
    const uint nkl = 256u / rc4;
    if (klane < nkl && col4 < rc4) {
        device const float4* w4 = (device const float4*)(w_buf + p.w_off);
        float4 acc = float4(0.0f);
        for (uint c = k0 + klane; c < k1; c += nkl) {
            const float v = (c < p.h)
                ? ((cur[c] * inv_a) * ga[c] + ba[c])
                : ((msg[c - p.h] * inv_b) * gb[c - p.h] + bb[c - p.h]);
            acc = fma(float4(v), w4[(ulong)c * rc4 + col4], acc);
        }
        part4[klane * rc4 + col4] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rc4) {
        float4 tot = part4[tid];
        for (uint s = 1u; s < nkl; ++s) tot += part4[s * rc4 + tid];
        device float4* out4 = (device float4*)((device float*)(out_buf + p.out_off) + ((ulong)tg_s * sk + tg_k) * p.rank);
        out4[tid] = tot;
    }
}

kernel void rlx_gate_down_par(
    device const uchar* cur_buf [[buffer(0)]],
    device const uchar* msg_buf [[buffer(1)]],
    device const uchar* w_buf   [[buffer(2)]],
    device const uchar* ga_buf  [[buffer(3)]],
    device const uchar* ba_buf  [[buffer(4)]],
    device const uchar* gb_buf  [[buffer(5)]],
    device const uchar* bb_buf  [[buffer(6)]],
    device uchar*       out_buf [[buffer(7)]],
    constant GateDownParams& p  [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint i = tg % p.rank;
    const uint r = tg / p.rank;
    if (i >= p.rank || r >= p.seq) return;
    threadgroup float sg[8];
    threadgroup float sg_m[2][8];
    threadgroup float inv_tg[2];

    const uint h4 = p.h >> 2u;
    device const float4* h4p = (device const float4*)((device const float*)(cur_buf + p.cur_off) + (ulong)r * p.h);
    device const float4* m4p = (device const float4*)((device const float*)(msg_buf + p.msg_off) + (ulong)r * p.h);
    device const float4* ga4 = (device const float4*)(ga_buf + p.ga_off);
    device const float4* ba4 = (device const float4*)(ba_buf + p.ba_off);
    device const float4* gb4 = (device const float4*)(gb_buf + p.gb_off);
    device const float4* bb4 = (device const float4*)(bb_buf + p.bb_off);
    device const float* w = (device const float*)(w_buf + p.w_off);
    device float* out = (device float*)(out_buf + p.out_off);

    float4 hb[3], mb[3];
    float sh = 0.0f, sm = 0.0f;
    for (uint k = 0u, c4 = tid; c4 < h4; c4 += 256u, ++k) {
        const float4 hv = h4p[c4];
        const float4 mv = m4p[c4];
        hb[k] = hv;
        mb[k] = mv;
        sh += (hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w);
        sm += (mv.x * mv.x + mv.y * mv.y) + (mv.z * mv.z + mv.w * mv.w);
    }
    const float ph = simd_sum(sh);
    const float pm = simd_sum(sm);
    if (lane == 0u) { sg_m[0][sgid] = ph; sg_m[1][sgid] = pm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = sg_m[0][0], tm = sg_m[1][0];
        for (uint s = 1u; s < 8u; ++s) { th += sg_m[0][s]; tm += sg_m[1][s]; }
        inv_tg[0] = rsqrt(th / float(p.h) + p.eps);
        inv_tg[1] = rsqrt(tm / float(p.h) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ih = inv_tg[0], im = inv_tg[1];
    float acc = 0.0f;
    for (uint k = 0u, c4 = tid; c4 < h4; c4 += 256u, ++k) {
        const uint c = c4 << 2u;
        const float4 a = (hb[k] * ih) * ga4[c4] + ba4[c4];
        const float4 b = (mb[k] * im) * gb4[c4] + bb4[c4];
        acc += a.x * w[(ulong)(c + 0u) * p.rank + i]
             + a.y * w[(ulong)(c + 1u) * p.rank + i]
             + a.z * w[(ulong)(c + 2u) * p.rank + i]
             + a.w * w[(ulong)(c + 3u) * p.rank + i];
        const uint hc = p.h + c;
        acc += b.x * w[(ulong)(hc + 0u) * p.rank + i]
             + b.y * w[(ulong)(hc + 1u) * p.rank + i]
             + b.z * w[(ulong)(hc + 2u) * p.rank + i]
             + b.w * w[(ulong)(hc + 3u) * p.rank + i];
    }
    const float tot = rlx_tg_sum(acc, sg, tid, sgid, lane);
    if (tid == 0u) out[(ulong)r * p.rank + i] = tot;
}

kernel void rlx_gate_down_rows_t(
    device const uchar* cur_buf [[buffer(0)]],
    device const uchar* msg_buf [[buffer(1)]],
    device const uchar* w_buf   [[buffer(2)]],
    device const uchar* ga_buf  [[buffer(3)]],
    device const uchar* ba_buf  [[buffer(4)]],
    device const uchar* gb_buf  [[buffer(5)]],
    device const uchar* bb_buf  [[buffer(6)]],
    device uchar*       out_buf [[buffer(7)]],
    constant GateDownParams& p  [[buffer(8)]],
    uint i    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg[8];
    threadgroup float sg_m[2][8][8];
    threadgroup float inv_h_tg[8], inv_m_tg[8];
    if (i >= p.rank || p.seq == 0u) return;
    const uint nrows = min(p.seq, 8u);
    const uint h4 = p.h >> 2u;
    device const float4* d0p = (device const float4*)(w_buf + p.w_off + (ulong)i * (2u * p.h) * 4ul);
    device const float4* d1p = d0p + h4;
    device const float4* ga4 = (device const float4*)(ga_buf + p.ga_off);
    device const float4* ba4 = (device const float4*)(ba_buf + p.ba_off);
    device const float4* gb4 = (device const float4*)(gb_buf + p.gb_off);
    device const float4* bb4 = (device const float4*)(bb_buf + p.bb_off);
    device float* out = (device float*)(out_buf + p.out_off);

    if (nrows == 1u) {
        device const float4* h4p = (device const float4*)(cur_buf + p.cur_off);
        device const float4* m4p = (device const float4*)(msg_buf + p.msg_off);
        float4 hb[3], mb[3];
        float sh = 0.0f, sm = 0.0f;
        for (uint k = 0u, c4 = tid; c4 < h4; c4 += 256u, ++k) {
            const float4 hv = h4p[c4];
            const float4 mv = m4p[c4];
            hb[k] = hv; mb[k] = mv;
            sh += (hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w);
            sm += (mv.x * mv.x + mv.y * mv.y) + (mv.z * mv.z + mv.w * mv.w);
        }
        const float ph = simd_sum(sh);
        const float pm = simd_sum(sm);
        if (lane == 0u) {
            sg_m[0][0][sgid] = ph;
            sg_m[1][0][sgid] = pm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float th = sg_m[0][0][0], tm = sg_m[1][0][0];
            for (uint s = 1u; s < 8u; ++s) { th += sg_m[0][0][s]; tm += sg_m[1][0][s]; }
            inv_h_tg[0] = rsqrt(th / float(p.h) + p.eps);
            inv_m_tg[0] = rsqrt(tm / float(p.h) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ih = inv_h_tg[0], im = inv_m_tg[0];
        float acc = 0.0f;
        for (uint k = 0u, c4 = tid; c4 < h4; c4 += 256u, ++k) {
            const float4 a = (hb[k] * ih) * ga4[c4] + ba4[c4];
            const float4 b = (mb[k] * im) * gb4[c4] + bb4[c4];
            const float4 d0 = d0p[c4];
            const float4 d1 = d1p[c4];
            acc += (a.x * d0.x + a.y * d0.y) + (a.z * d0.z + a.w * d0.w);
            acc += (b.x * d1.x + b.y * d1.y) + (b.z * d1.z + b.w * d1.w);
        }
        const float tot = rlx_tg_sum(acc, sg, tid, sgid, lane);
        if (tid == 0u) out[i] = tot;
        return;
    }

    device const float* hbase = (device const float*)(cur_buf + p.cur_off);
    device const float* mbase = (device const float*)(msg_buf + p.msg_off);
    float sh0=0,sh1=0,sh2=0,sh3=0,sh4=0,sh5=0,sh6=0,sh7=0;
    float sm0=0,sm1=0,sm2=0,sm3=0,sm4=0,sm5=0,sm6=0,sm7=0;
    for (uint c4 = tid; c4 < h4; c4 += 256u) {
#define RGD_NORM(R, SH, SM) if (R < nrows) { const float4 hv=((device const float4*)(hbase+(ulong)(R)*p.h))[c4]; const float4 mv=((device const float4*)(mbase+(ulong)(R)*p.h))[c4]; SH+=(hv.x*hv.x+hv.y*hv.y)+(hv.z*hv.z+hv.w*hv.w); SM+=(mv.x*mv.x+mv.y*mv.y)+(mv.z*mv.z+mv.w*mv.w); }
        RGD_NORM(0u, sh0, sm0); RGD_NORM(1u, sh1, sm1); RGD_NORM(2u, sh2, sm2); RGD_NORM(3u, sh3, sm3);
        RGD_NORM(4u, sh4, sm4); RGD_NORM(5u, sh5, sm5); RGD_NORM(6u, sh6, sm6); RGD_NORM(7u, sh7, sm7);
#undef RGD_NORM
    }
#define RGD_SRED(R, SH, SM) if (R < nrows) { float ph=simd_sum(SH), pm=simd_sum(SM); if(lane==0u){ sg_m[0][R][sgid]=ph; sg_m[1][R][sgid]=pm; } }
    RGD_SRED(0u, sh0, sm0); RGD_SRED(1u, sh1, sm1); RGD_SRED(2u, sh2, sm2); RGD_SRED(3u, sh3, sm3);
    RGD_SRED(4u, sh4, sm4); RGD_SRED(5u, sh5, sm5); RGD_SRED(6u, sh6, sm6); RGD_SRED(7u, sh7, sm7);
#undef RGD_SRED
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nrows) {
        float th = sg_m[0][tid][0], tm = sg_m[1][tid][0];
        for (uint s = 1u; s < 8u; ++s) { th += sg_m[0][tid][s]; tm += sg_m[1][tid][s]; }
        inv_h_tg[tid] = rsqrt(th / float(p.h) + p.eps);
        inv_m_tg[tid] = rsqrt(tm / float(p.h) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ih0 = inv_h_tg[0], ih1 = inv_h_tg[1], ih2 = inv_h_tg[2], ih3 = inv_h_tg[3];
    const float ih4 = inv_h_tg[4], ih5 = inv_h_tg[5], ih6 = inv_h_tg[6], ih7 = inv_h_tg[7];
    const float im0 = inv_m_tg[0], im1 = inv_m_tg[1], im2 = inv_m_tg[2], im3 = inv_m_tg[3];
    const float im4 = inv_m_tg[4], im5 = inv_m_tg[5], im6 = inv_m_tg[6], im7 = inv_m_tg[7];
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    for (uint c4 = tid; c4 < h4; c4 += 256u) {
        const float4 d0 = d0p[c4], d1 = d1p[c4];
        const float4 gac = ga4[c4], bac = ba4[c4], gbc = gb4[c4], bbc = bb4[c4];
#define RGD_ACC(R, IH, IM, AA) if (R < nrows) { const float4 a=(((device const float4*)(hbase+(ulong)(R)*p.h))[c4]*(IH))*gac+bac; const float4 b=(((device const float4*)(mbase+(ulong)(R)*p.h))[c4]*(IM))*gbc+bbc; AA += (a.x*d0.x+a.y*d0.y)+(a.z*d0.z+a.w*d0.w) + (b.x*d1.x+b.y*d1.y)+(b.z*d1.z+b.w*d1.w); }
        RGD_ACC(0u, ih0, im0, a0); RGD_ACC(1u, ih1, im1, a1); RGD_ACC(2u, ih2, im2, a2); RGD_ACC(3u, ih3, im3, a3);
        RGD_ACC(4u, ih4, im4, a4); RGD_ACC(5u, ih5, im5, a5); RGD_ACC(6u, ih6, im6, a6); RGD_ACC(7u, ih7, im7, a7);
#undef RGD_ACC
    }
#define RGD_OUT(R, AA) if (R < nrows) { const float tot = rlx_tg_sum(AA, sg, tid, sgid, lane); if (tid == 0u) out[(ulong)(R)*p.rank + i] = tot; }
    RGD_OUT(0u, a0); RGD_OUT(1u, a1); RGD_OUT(2u, a2); RGD_OUT(3u, a3);
    RGD_OUT(4u, a4); RGD_OUT(5u, a5); RGD_OUT(6u, a6); RGD_OUT(7u, a7);
#undef RGD_OUT
}

kernel void rlx_gate_down_rows_t_2304(
    device const uchar* cur_buf [[buffer(0)]],
    device const uchar* msg_buf [[buffer(1)]],
    device const uchar* w_buf   [[buffer(2)]],
    device const uchar* ga_buf  [[buffer(3)]],
    device const uchar* ba_buf  [[buffer(4)]],
    device const uchar* gb_buf  [[buffer(5)]],
    device const uchar* bb_buf  [[buffer(6)]],
    device uchar*       out_buf [[buffer(7)]],
    constant GateDownParams& p  [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint NSG = 18u;
    const uint i0 = tg * 2u;
    if (i0 + 1u >= p.rank || tid >= 576u) return;
    threadgroup float sg_m[2][NSG];
    threadgroup float sg_acc[2][NSG];
    threadgroup float inv_tg[2];

    const uint h4 = 576u;
    const float4 hv = float4(((device const packed_float4*)(cur_buf + p.cur_off))[tid]);
    const float4 mv = float4(((device const packed_float4*)(msg_buf + p.msg_off))[tid]);
    const float ph = simd_sum((hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w));
    const float pm = simd_sum((mv.x * mv.x + mv.y * mv.y) + (mv.z * mv.z + mv.w * mv.w));
    if (lane == 0u) {
        sg_m[0][sgid] = ph;
        sg_m[1][sgid] = pm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float sh = simd_sum((lane < NSG) ? sg_m[0][lane] : 0.0f);
        const float sm = simd_sum((lane < NSG) ? sg_m[1][lane] : 0.0f);
        if (lane == 0u) {
            inv_tg[0] = rsqrt(sh / float(p.h) + p.eps);
            inv_tg[1] = rsqrt(sm / float(p.h) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 ga = float4(((device const packed_float4*)(ga_buf + p.ga_off))[tid]);
    const float4 ba = float4(((device const packed_float4*)(ba_buf + p.ba_off))[tid]);
    const float4 gb = float4(((device const packed_float4*)(gb_buf + p.gb_off))[tid]);
    const float4 bb = float4(((device const packed_float4*)(bb_buf + p.bb_off))[tid]);
    const float4 a = (hv * inv_tg[0]) * ga + ba;
    const float4 b = (mv * inv_tg[1]) * gb + bb;

    device const packed_float4* r0_0 = (device const packed_float4*)(w_buf + p.w_off + (ulong)i0 * (2u * p.h) * 4ul);
    device const packed_float4* r0_1 = r0_0 + h4;
    device const packed_float4* r1_0 = (device const packed_float4*)(w_buf + p.w_off + (ulong)(i0 + 1u) * (2u * p.h) * 4ul);
    device const packed_float4* r1_1 = r1_0 + h4;
    const float4 d00 = float4(r0_0[tid]), d01 = float4(r0_1[tid]);
    const float4 d10 = float4(r1_0[tid]), d11 = float4(r1_1[tid]);
    const float acc0 = ((a.x * d00.x + a.y * d00.y) + (a.z * d00.z + a.w * d00.w))
                     + ((b.x * d01.x + b.y * d01.y) + (b.z * d01.z + b.w * d01.w));
    const float acc1 = ((a.x * d10.x + a.y * d10.y) + (a.z * d10.z + a.w * d10.w))
                     + ((b.x * d11.x + b.y * d11.y) + (b.z * d11.z + b.w * d11.w));
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane == 0u) {
        sg_acc[0][sgid] = s0;
        sg_acc[1][sgid] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float tot0 = simd_sum((lane < NSG) ? sg_acc[0][lane] : 0.0f);
        const float tot1 = simd_sum((lane < NSG) ? sg_acc[1][lane] : 0.0f);
        if (lane == 0u) {
            device float* out = (device float*)(out_buf + p.out_off);
            out[i0] = tot0;
            out[i0 + 1u] = tot1;
        }
    }
}

struct GateDownX3Params {
    ulong cur_offs[3];
    ulong msg_offs[3];
    ulong w_offs[3];
    ulong ga_offs[3];
    ulong ba_offs[3];
    ulong gb_offs[3];
    ulong bb_offs[3];
    ulong out_off;
    uint seq;
    uint h;
    uint rank;
    float eps;
};


kernel void rlx_gate_down_x3_par(
    device const uchar* h0_b  [[buffer(0)]],  device const uchar* m0_b  [[buffer(1)]],  device const uchar* w0_b  [[buffer(2)]],
    device const uchar* ga0_b [[buffer(3)]],  device const uchar* ba0_b [[buffer(4)]],  device const uchar* gb0_b [[buffer(5)]],  device const uchar* bb0_b [[buffer(6)]],
    device const uchar* h1_b  [[buffer(7)]],  device const uchar* m1_b  [[buffer(8)]],  device const uchar* w1_b  [[buffer(9)]],
    device const uchar* ga1_b [[buffer(10)]], device const uchar* ba1_b [[buffer(11)]], device const uchar* gb1_b [[buffer(12)]], device const uchar* bb1_b [[buffer(13)]],
    device const uchar* h2_b  [[buffer(14)]], device const uchar* m2_b  [[buffer(15)]], device const uchar* w2_b  [[buffer(16)]],
    device const uchar* ga2_b [[buffer(17)]], device const uchar* ba2_b [[buffer(18)]], device const uchar* gb2_b [[buffer(19)]], device const uchar* bb2_b [[buffer(20)]],
    device uchar* out_buf     [[buffer(21)]],
    constant GateDownX3Params& p [[buffer(22)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sgid  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint tid = tid2.x;
    const uint i = tgpig.x % p.rank;
    const uint r = tgpig.x / p.rank;
    const uint role = tgpig.y;
    if (i >= p.rank || r >= p.seq || role >= 3u) return;

    device const uchar* hb_arr[3] = { h0_b, h1_b, h2_b };
    device const uchar* mb_arr[3] = { m0_b, m1_b, m2_b };
    device const uchar* wb_arr[3] = { w0_b, w1_b, w2_b };
    device const uchar* gab_arr[3] = { ga0_b, ga1_b, ga2_b };
    device const uchar* bab_arr[3] = { ba0_b, ba1_b, ba2_b };
    device const uchar* gbb_arr[3] = { gb0_b, gb1_b, gb2_b };
    device const uchar* bbb_arr[3] = { bb0_b, bb1_b, bb2_b };

    threadgroup float sg[8];
    threadgroup float sg_m[2][8];
    threadgroup float inv_tg[2];

    const uint h4 = p.h >> 2u;
    device const float4* h4p = (device const float4*)((device const float*)(hb_arr[role] + p.cur_offs[role]) + (ulong)r * p.h);
    device const float4* m4p = (device const float4*)((device const float*)(mb_arr[role] + p.msg_offs[role]) + (ulong)r * p.h);
    device const float4* ga4 = (device const float4*)(gab_arr[role] + p.ga_offs[role]);
    device const float4* ba4 = (device const float4*)(bab_arr[role] + p.ba_offs[role]);
    device const float4* gb4 = (device const float4*)(gbb_arr[role] + p.gb_offs[role]);
    device const float4* bb4 = (device const float4*)(bbb_arr[role] + p.bb_offs[role]);
    device const float* w = (device const float*)(wb_arr[role] + p.w_offs[role]);
    device float* out = (device float*)(out_buf + p.out_off);

    float4 hb[3], mb[3];
    float sh = 0.0f, sm = 0.0f;
    for (uint k = 0u, c4 = tid; c4 < h4; c4 += 256u, ++k) {
        const float4 hv = h4p[c4];
        const float4 mv = m4p[c4];
        hb[k] = hv;
        mb[k] = mv;
        sh += (hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w);
        sm += (mv.x * mv.x + mv.y * mv.y) + (mv.z * mv.z + mv.w * mv.w);
    }
    const float ph = simd_sum(sh);
    const float pm = simd_sum(sm);
    if (lane == 0u) { sg_m[0][sgid] = ph; sg_m[1][sgid] = pm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = sg_m[0][0], tm = sg_m[1][0];
        for (uint s = 1u; s < 8u; ++s) { th += sg_m[0][s]; tm += sg_m[1][s]; }
        inv_tg[0] = rsqrt(th / float(p.h) + p.eps);
        inv_tg[1] = rsqrt(tm / float(p.h) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ih = inv_tg[0], im = inv_tg[1];
    float acc = 0.0f;
    for (uint k = 0u, c4 = tid; c4 < h4; c4 += 256u, ++k) {
        const uint c = c4 << 2u;
        const float4 a = (hb[k] * ih) * ga4[c4] + ba4[c4];
        const float4 b = (mb[k] * im) * gb4[c4] + bb4[c4];
        acc += a.x * w[(ulong)(c + 0u) * p.rank + i]
             + a.y * w[(ulong)(c + 1u) * p.rank + i]
             + a.z * w[(ulong)(c + 2u) * p.rank + i]
             + a.w * w[(ulong)(c + 3u) * p.rank + i];
        const uint hc = p.h + c;
        acc += b.x * w[(ulong)(hc + 0u) * p.rank + i]
             + b.y * w[(ulong)(hc + 1u) * p.rank + i]
             + b.z * w[(ulong)(hc + 2u) * p.rank + i]
             + b.w * w[(ulong)(hc + 3u) * p.rank + i];
    }
    const float tot = rlx_tg_sum(acc, sg, tid, sgid, lane);
    if (tid == 0u) out[(ulong)(role * p.seq + r) * p.rank + i] = tot;
}

kernel void rlx_gate_down_x3(
    device const uchar* h0_b  [[buffer(0)]],  device const uchar* m0_b  [[buffer(1)]],  device const uchar* w0_b  [[buffer(2)]],
    device const uchar* ga0_b [[buffer(3)]],  device const uchar* ba0_b [[buffer(4)]],  device const uchar* gb0_b [[buffer(5)]],  device const uchar* bb0_b [[buffer(6)]],
    device const uchar* h1_b  [[buffer(7)]],  device const uchar* m1_b  [[buffer(8)]],  device const uchar* w1_b  [[buffer(9)]],
    device const uchar* ga1_b [[buffer(10)]], device const uchar* ba1_b [[buffer(11)]], device const uchar* gb1_b [[buffer(12)]], device const uchar* bb1_b [[buffer(13)]],
    device const uchar* h2_b  [[buffer(14)]], device const uchar* m2_b  [[buffer(15)]], device const uchar* w2_b  [[buffer(16)]],
    device const uchar* ga2_b [[buffer(17)]], device const uchar* ba2_b [[buffer(18)]], device const uchar* gb2_b [[buffer(19)]], device const uchar* bb2_b [[buffer(20)]],
    device uchar* out_buf     [[buffer(21)]],
    constant GateDownX3Params& p [[buffer(22)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sgid  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint tid = tid2.x;
    const uint tg_s = tgpig.x;
    const uint role = tgpig.y;
    if (tg_s >= p.seq || role >= 3u) return;
    threadgroup float sg_a[8];
    threadgroup float sg_b[8];
    threadgroup float4 part4[256];

    device const uchar* hb = (role == 0u) ? h0_b : ((role == 1u) ? h1_b : h2_b);
    device const uchar* mb = (role == 0u) ? m0_b : ((role == 1u) ? m1_b : m2_b);
    device const uchar* wb = (role == 0u) ? w0_b : ((role == 1u) ? w1_b : w2_b);
    device const uchar* gab = (role == 0u) ? ga0_b : ((role == 1u) ? ga1_b : ga2_b);
    device const uchar* bab = (role == 0u) ? ba0_b : ((role == 1u) ? ba1_b : ba2_b);
    device const uchar* gbb = (role == 0u) ? gb0_b : ((role == 1u) ? gb1_b : gb2_b);
    device const uchar* bbb = (role == 0u) ? bb0_b : ((role == 1u) ? bb1_b : bb2_b);

    device const float* cur = (device const float*)(hb + p.cur_offs[role]) + (ulong)tg_s * p.h;
    device const float* msg = (device const float*)(mb + p.msg_offs[role]) + (ulong)tg_s * p.h;
    device const float* ga  = (device const float*)(gab + p.ga_offs[role]);
    device const float* ba  = (device const float*)(bab + p.ba_offs[role]);
    device const float* gb  = (device const float*)(gbb + p.gb_offs[role]);
    device const float* bb  = (device const float*)(bbb + p.bb_offs[role]);

    float sa = 0.0f, sb = 0.0f;
    const uint h4 = p.h >> 2u;
    device const float4* cur4 = (device const float4*)cur;
    device const float4* msg4 = (device const float4*)msg;
    for (uint c4 = tid; c4 < h4; c4 += 256u) {
        const float4 va = cur4[c4], vb = msg4[c4];
        sa += (va.x * va.x + va.y * va.y) + (va.z * va.z + va.w * va.w);
        sb += (vb.x * vb.x + vb.y * vb.y) + (vb.z * vb.z + vb.w * vb.w);
    }
    sa = simd_sum(sa); sb = simd_sum(sb);
    if (lane == 0u) { sg_a[sgid] = sa; sg_b[sgid] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float ta = simd_sum((lane < 8u) ? sg_a[lane] : 0.0f);
        float tb = simd_sum((lane < 8u) ? sg_b[lane] : 0.0f);
        if (lane == 0u) {
            sg_a[0] = rsqrt(ta / float(p.h) + p.eps);
            sg_b[0] = rsqrt(tb / float(p.h) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_a = sg_a[0], inv_b = sg_b[0];
    const uint k2 = 2u * p.h;
    const uint rc4 = p.rank >> 2u;
    const uint col4 = tid % rc4;
    const uint klane = tid / rc4;
    const uint nkl = 256u / rc4;
    if (klane < nkl && col4 < rc4) {
        device const float4* w4 = (device const float4*)(wb + p.w_offs[role]);
        float4 acc = float4(0.0f);
        for (uint c = klane; c < k2; c += nkl) {
            const float v = (c < p.h)
                ? ((cur[c] * inv_a) * ga[c] + ba[c])
                : ((msg[c - p.h] * inv_b) * gb[c - p.h] + bb[c - p.h]);
            acc = fma(float4(v), w4[(ulong)c * rc4 + col4], acc);
        }
        part4[klane * rc4 + col4] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rc4) {
        float4 tot = part4[tid];
        for (uint s = 1u; s < nkl; ++s) tot += part4[s * rc4 + tid];
        device float4* out4 = (device float4*)((device float*)(out_buf + p.out_off) + ((ulong)role * p.seq + tg_s) * p.rank);
        out4[tid] = tot;
    }
}

kernel void rlx_gate_down_x3_rows_t(
    device const uchar* h0_b  [[buffer(0)]],  device const uchar* m0_b  [[buffer(1)]],  device const uchar* w0_b  [[buffer(2)]],
    device const uchar* ga0_b [[buffer(3)]],  device const uchar* ba0_b [[buffer(4)]],  device const uchar* gb0_b [[buffer(5)]],  device const uchar* bb0_b [[buffer(6)]],
    device const uchar* h1_b  [[buffer(7)]],  device const uchar* m1_b  [[buffer(8)]],  device const uchar* w1_b  [[buffer(9)]],
    device const uchar* ga1_b [[buffer(10)]], device const uchar* ba1_b [[buffer(11)]], device const uchar* gb1_b [[buffer(12)]], device const uchar* bb1_b [[buffer(13)]],
    device const uchar* h2_b  [[buffer(14)]], device const uchar* m2_b  [[buffer(15)]], device const uchar* w2_b  [[buffer(16)]],
    device const uchar* ga2_b [[buffer(17)]], device const uchar* ba2_b [[buffer(18)]], device const uchar* gb2_b [[buffer(19)]], device const uchar* bb2_b [[buffer(20)]],
    device uchar* out_buf     [[buffer(21)]],
    constant GateDownX3Params& p [[buffer(22)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sgid  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint tid = tid2.x;
    const uint i = tgpig.x;
    const uint role = tgpig.y;
    if (i >= p.rank || role >= 3u || p.seq == 0u) return;
    threadgroup float sg[8];
    threadgroup float sg_m[2][8][8];
    threadgroup float inv_h_tg[8], inv_m_tg[8];

    device const uchar* hb = (role == 0u) ? h0_b : ((role == 1u) ? h1_b : h2_b);
    device const uchar* mb = (role == 0u) ? m0_b : ((role == 1u) ? m1_b : m2_b);
    device const uchar* wb = (role == 0u) ? w0_b : ((role == 1u) ? w1_b : w2_b);
    device const uchar* gab = (role == 0u) ? ga0_b : ((role == 1u) ? ga1_b : ga2_b);
    device const uchar* bab = (role == 0u) ? ba0_b : ((role == 1u) ? ba1_b : ba2_b);
    device const uchar* gbb = (role == 0u) ? gb0_b : ((role == 1u) ? gb1_b : gb2_b);
    device const uchar* bbb = (role == 0u) ? bb0_b : ((role == 1u) ? bb1_b : bb2_b);

    const uint nrows = min(p.seq, 8u);
    const uint h4 = p.h >> 2u;
    device const float4* d0p = (device const float4*)(wb + p.w_offs[role] + (ulong)i * (2u * p.h) * 4ul);
    device const float4* d1p = d0p + h4;
    device const float4* ga4 = (device const float4*)(gab + p.ga_offs[role]);
    device const float4* ba4 = (device const float4*)(bab + p.ba_offs[role]);
    device const float4* gb4 = (device const float4*)(gbb + p.gb_offs[role]);
    device const float4* bb4 = (device const float4*)(bbb + p.bb_offs[role]);
    device float* out = (device float*)(out_buf + p.out_off) + (ulong)role * p.seq * p.rank;

    if (nrows == 1u) {
        device const float4* h4p = (device const float4*)(hb + p.cur_offs[role]);
        device const float4* m4p = (device const float4*)(mb + p.msg_offs[role]);
        float4 hv_r[3], mv_r[3];
        float sh = 0.0f, sm = 0.0f;
        for (uint k = 0u, c4 = tid; c4 < h4; c4 += 256u, ++k) {
            const float4 hv = h4p[c4], mv = m4p[c4];
            hv_r[k] = hv; mv_r[k] = mv;
            sh += (hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w);
            sm += (mv.x * mv.x + mv.y * mv.y) + (mv.z * mv.z + mv.w * mv.w);
        }
        const float ph = simd_sum(sh), pm = simd_sum(sm);
        if (lane == 0u) { sg_m[0][0][sgid] = ph; sg_m[1][0][sgid] = pm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float th = sg_m[0][0][0], tm = sg_m[1][0][0];
            for (uint s = 1u; s < 8u; ++s) { th += sg_m[0][0][s]; tm += sg_m[1][0][s]; }
            inv_h_tg[0] = rsqrt(th / float(p.h) + p.eps);
            inv_m_tg[0] = rsqrt(tm / float(p.h) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ih = inv_h_tg[0], im = inv_m_tg[0];
        float acc = 0.0f;
        for (uint k = 0u, c4 = tid; c4 < h4; c4 += 256u, ++k) {
            const float4 a = (hv_r[k] * ih) * ga4[c4] + ba4[c4];
            const float4 b = (mv_r[k] * im) * gb4[c4] + bb4[c4];
            const float4 d0 = d0p[c4], d1 = d1p[c4];
            acc += (a.x * d0.x + a.y * d0.y) + (a.z * d0.z + a.w * d0.w);
            acc += (b.x * d1.x + b.y * d1.y) + (b.z * d1.z + b.w * d1.w);
        }
        const float tot = rlx_tg_sum(acc, sg, tid, sgid, lane);
        if (tid == 0u) out[i] = tot;
        return;
    }

    device const float* hbase = (device const float*)(hb + p.cur_offs[role]);
    device const float* mbase = (device const float*)(mb + p.msg_offs[role]);
    float sh0=0,sh1=0,sh2=0,sh3=0,sh4=0,sh5=0,sh6=0,sh7=0;
    float sm0=0,sm1=0,sm2=0,sm3=0,sm4=0,sm5=0,sm6=0,sm7=0;
    for (uint c4 = tid; c4 < h4; c4 += 256u) {
#define RGD3_NORM(R, SH, SM) if (R < nrows) { const float4 hv=((device const float4*)(hbase+(ulong)(R)*p.h))[c4]; const float4 mv=((device const float4*)(mbase+(ulong)(R)*p.h))[c4]; SH+=(hv.x*hv.x+hv.y*hv.y)+(hv.z*hv.z+hv.w*hv.w); SM+=(mv.x*mv.x+mv.y*mv.y)+(mv.z*mv.z+mv.w*mv.w); }
        RGD3_NORM(0u, sh0, sm0); RGD3_NORM(1u, sh1, sm1); RGD3_NORM(2u, sh2, sm2); RGD3_NORM(3u, sh3, sm3);
        RGD3_NORM(4u, sh4, sm4); RGD3_NORM(5u, sh5, sm5); RGD3_NORM(6u, sh6, sm6); RGD3_NORM(7u, sh7, sm7);
#undef RGD3_NORM
    }
#define RGD3_SRED(R, SH, SM) if (R < nrows) { float ph=simd_sum(SH), pm=simd_sum(SM); if(lane==0u){ sg_m[0][R][sgid]=ph; sg_m[1][R][sgid]=pm; } }
    RGD3_SRED(0u, sh0, sm0); RGD3_SRED(1u, sh1, sm1); RGD3_SRED(2u, sh2, sm2); RGD3_SRED(3u, sh3, sm3);
    RGD3_SRED(4u, sh4, sm4); RGD3_SRED(5u, sh5, sm5); RGD3_SRED(6u, sh6, sm6); RGD3_SRED(7u, sh7, sm7);
#undef RGD3_SRED
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nrows) {
        float th = sg_m[0][tid][0], tm = sg_m[1][tid][0];
        for (uint s = 1u; s < 8u; ++s) { th += sg_m[0][tid][s]; tm += sg_m[1][tid][s]; }
        inv_h_tg[tid] = rsqrt(th / float(p.h) + p.eps);
        inv_m_tg[tid] = rsqrt(tm / float(p.h) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ih0 = inv_h_tg[0], ih1 = inv_h_tg[1], ih2 = inv_h_tg[2], ih3 = inv_h_tg[3];
    const float ih4 = inv_h_tg[4], ih5 = inv_h_tg[5], ih6 = inv_h_tg[6], ih7 = inv_h_tg[7];
    const float im0 = inv_m_tg[0], im1 = inv_m_tg[1], im2 = inv_m_tg[2], im3 = inv_m_tg[3];
    const float im4 = inv_m_tg[4], im5 = inv_m_tg[5], im6 = inv_m_tg[6], im7 = inv_m_tg[7];
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    for (uint c4 = tid; c4 < h4; c4 += 256u) {
        const float4 d0 = d0p[c4], d1 = d1p[c4];
        const float4 gac = ga4[c4], bac = ba4[c4], gbc = gb4[c4], bbc = bb4[c4];
#define RGD3_ACC(R, IH, IM, AA) if (R < nrows) { const float4 a=(((device const float4*)(hbase+(ulong)(R)*p.h))[c4]*(IH))*gac+bac; const float4 b=(((device const float4*)(mbase+(ulong)(R)*p.h))[c4]*(IM))*gbc+bbc; AA += (a.x*d0.x+a.y*d0.y)+(a.z*d0.z+a.w*d0.w) + (b.x*d1.x+b.y*d1.y)+(b.z*d1.z+b.w*d1.w); }
        RGD3_ACC(0u, ih0, im0, a0); RGD3_ACC(1u, ih1, im1, a1); RGD3_ACC(2u, ih2, im2, a2); RGD3_ACC(3u, ih3, im3, a3);
        RGD3_ACC(4u, ih4, im4, a4); RGD3_ACC(5u, ih5, im5, a5); RGD3_ACC(6u, ih6, im6, a6); RGD3_ACC(7u, ih7, im7, a7);
#undef RGD3_ACC
    }
#define RGD3_OUT(R, AA) if (R < nrows) { const float tot = rlx_tg_sum(AA, sg, tid, sgid, lane); if (tid == 0u) out[(ulong)(R)*p.rank + i] = tot; }
    RGD3_OUT(0u, a0); RGD3_OUT(1u, a1); RGD3_OUT(2u, a2); RGD3_OUT(3u, a3);
    RGD3_OUT(4u, a4); RGD3_OUT(5u, a5); RGD3_OUT(6u, a6); RGD3_OUT(7u, a7);
#undef RGD3_OUT
}

kernel void rlx_gate_down_x3_rows_t_2304(
    device const uchar* h0_b  [[buffer(0)]],  device const uchar* m0_b  [[buffer(1)]],  device const uchar* w0_b  [[buffer(2)]],
    device const uchar* ga0_b [[buffer(3)]],  device const uchar* ba0_b [[buffer(4)]],  device const uchar* gb0_b [[buffer(5)]],  device const uchar* bb0_b [[buffer(6)]],
    device const uchar* h1_b  [[buffer(7)]],  device const uchar* m1_b  [[buffer(8)]],  device const uchar* w1_b  [[buffer(9)]],
    device const uchar* ga1_b [[buffer(10)]], device const uchar* ba1_b [[buffer(11)]], device const uchar* gb1_b [[buffer(12)]], device const uchar* bb1_b [[buffer(13)]],
    device const uchar* h2_b  [[buffer(14)]], device const uchar* m2_b  [[buffer(15)]], device const uchar* w2_b  [[buffer(16)]],
    device const uchar* ga2_b [[buffer(17)]], device const uchar* ba2_b [[buffer(18)]], device const uchar* gb2_b [[buffer(19)]], device const uchar* bb2_b [[buffer(20)]],
    device uchar* out_buf     [[buffer(21)]],
    constant GateDownX3Params& p [[buffer(22)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sgid  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    constexpr uint NSG = 18u;
    const uint tid = tid2.x;
    const uint i0 = tgpig.x * 2u;
    const uint role = tgpig.y;
    if (i0 + 1u >= p.rank || role >= 3u || tid >= 576u) return;
    threadgroup float sg_m[2][NSG];
    threadgroup float sg_acc[2][NSG];
    threadgroup float inv_tg[2];

    device const uchar* hb  = (role == 0u) ? h0_b  : ((role == 1u) ? h1_b  : h2_b);
    device const uchar* mb  = (role == 0u) ? m0_b  : ((role == 1u) ? m1_b  : m2_b);
    device const uchar* wb  = (role == 0u) ? w0_b  : ((role == 1u) ? w1_b  : w2_b);
    device const uchar* gab = (role == 0u) ? ga0_b : ((role == 1u) ? ga1_b : ga2_b);
    device const uchar* bab = (role == 0u) ? ba0_b : ((role == 1u) ? ba1_b : ba2_b);
    device const uchar* gbb = (role == 0u) ? gb0_b : ((role == 1u) ? gb1_b : gb2_b);
    device const uchar* bbb = (role == 0u) ? bb0_b : ((role == 1u) ? bb1_b : bb2_b);

    const uint h4 = 576u;
    const float4 hv = float4(((device const packed_float4*)(hb + p.cur_offs[role]))[tid]);
    const float4 mv = float4(((device const packed_float4*)(mb + p.msg_offs[role]))[tid]);
    const float ph = simd_sum((hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w));
    const float pm = simd_sum((mv.x * mv.x + mv.y * mv.y) + (mv.z * mv.z + mv.w * mv.w));
    if (lane == 0u) {
        sg_m[0][sgid] = ph;
        sg_m[1][sgid] = pm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float sh = simd_sum((lane < NSG) ? sg_m[0][lane] : 0.0f);
        const float sm = simd_sum((lane < NSG) ? sg_m[1][lane] : 0.0f);
        if (lane == 0u) {
            inv_tg[0] = rsqrt(sh / float(p.h) + p.eps);
            inv_tg[1] = rsqrt(sm / float(p.h) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 ga = float4(((device const packed_float4*)(gab + p.ga_offs[role]))[tid]);
    const float4 ba = float4(((device const packed_float4*)(bab + p.ba_offs[role]))[tid]);
    const float4 gb = float4(((device const packed_float4*)(gbb + p.gb_offs[role]))[tid]);
    const float4 bb = float4(((device const packed_float4*)(bbb + p.bb_offs[role]))[tid]);
    const float4 a = (hv * inv_tg[0]) * ga + ba;
    const float4 b = (mv * inv_tg[1]) * gb + bb;

    device const packed_float4* r0_0 = (device const packed_float4*)(wb + p.w_offs[role] + (ulong)i0 * (2u * p.h) * 4ul);
    device const packed_float4* r0_1 = r0_0 + h4;
    device const packed_float4* r1_0 = (device const packed_float4*)(wb + p.w_offs[role] + (ulong)(i0 + 1u) * (2u * p.h) * 4ul);
    device const packed_float4* r1_1 = r1_0 + h4;
    const float4 d00 = float4(r0_0[tid]), d01 = float4(r0_1[tid]);
    const float4 d10 = float4(r1_0[tid]), d11 = float4(r1_1[tid]);
    const float acc0 = ((a.x * d00.x + a.y * d00.y) + (a.z * d00.z + a.w * d00.w))
                     + ((b.x * d01.x + b.y * d01.y) + (b.z * d01.z + b.w * d01.w));
    const float acc1 = ((a.x * d10.x + a.y * d10.y) + (a.z * d10.z + a.w * d10.w))
                     + ((b.x * d11.x + b.y * d11.y) + (b.z * d11.z + b.w * d11.w));
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane == 0u) {
        sg_acc[0][sgid] = s0;
        sg_acc[1][sgid] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float tot0 = simd_sum((lane < NSG) ? sg_acc[0][lane] : 0.0f);
        const float tot1 = simd_sum((lane < NSG) ? sg_acc[1][lane] : 0.0f);
        if (lane == 0u) {
            device float* out = (device float*)(out_buf + p.out_off) + (ulong)role * p.seq * p.rank;
            out[i0] = tot0;
            out[i0 + 1u] = tot1;
        }
    }
}

struct GateApplyParams {
    ulong z_off;
    ulong cur_off;
    ulong msg_off;
    ulong wf_off;
    ulong wg_off;
    ulong out_off;
    uint seq;
    uint h;
    uint rank;
    uint tiles;
    uint split_k;
    uint merged_mode;
};

kernel void rlx_gate_apply_v4(
    device const uchar* z_buf   [[buffer(0)]],
    device const uchar* cur_buf [[buffer(1)]],
    device const uchar* msg_buf [[buffer(2)]],
    device const uchar* wf_buf  [[buffer(3)]],
    device const uchar* wg_buf  [[buffer(4)]],
    device uchar*       out_buf [[buffer(5)]],
    constant GateApplyParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint h4 = p.h >> 2u;
    const uint sk = max(p.split_k, 1u);
    device const float4* f4 = (device const float4*)(wf_buf + p.wf_off);
    device const float4* g4 = (device const float4*)(wg_buf + p.wg_off);
    const ulong stride4 = (p.merged_mode != 0u) ? (2ul * h4) : ulong(h4);

    if (sk == 1u && p.seq <= 8u) {
        const uint col_local = lane & 1u;
        const uint r_lane = lane >> 1u;
        const uint c4 = tgpig.x * 2u + col_local;
        if (c4 >= h4) return;
        device const float* zeta = (device const float*)(z_buf + p.z_off);
        device const float4* h4_ptr = (device const float4*)(cur_buf + p.cur_off);
        device const float4* m4_ptr = (device const float4*)(msg_buf + p.msg_off);
        device float4* o4_ptr = (device float4*)(out_buf + p.out_off);
        const uint nrows = p.seq;
        if (nrows == 1u) {
            float4 fz = float4(0.0f), gz = float4(0.0f);
            for (uint rb = 0u; rb < p.rank; rb += 16u) {
                const uint r = rb + r_lane;
                if (r < p.rank) {
                    const float zv = zeta[r];
                    const ulong roff = (ulong)r * stride4 + c4;
                    float4 fv = (p.merged_mode == 2u) ? f4[roff + h4] : f4[roff];
                    float4 gv = (p.merged_mode == 0u) ? g4[roff] : ((p.merged_mode == 1u) ? f4[roff + h4] : f4[roff]);
                    fz = fma(float4(zv), fv, fz);
                    gz = fma(float4(zv), gv, gz);
                }
            }
            fz += simd_shuffle_down(fz, 16); gz += simd_shuffle_down(gz, 16);
            fz += simd_shuffle_down(fz, 8);  gz += simd_shuffle_down(gz, 8);
            fz += simd_shuffle_down(fz, 4);  gz += simd_shuffle_down(gz, 4);
            fz += simd_shuffle_down(fz, 2);  gz += simd_shuffle_down(gz, 2);
            if (r_lane == 0u) {
                const float4 f = tanh(clamp(fz, -15.0f, 15.0f));
                const float4 g = tanh(clamp(gz, -15.0f, 15.0f));
                o4_ptr[c4] = (1.0f - f) * h4_ptr[c4] + g * m4_ptr[c4];
            }
            return;
        }
        float4 fz0=0,fz1=0,fz2=0,fz3=0,fz4=0,fz5=0,fz6=0,fz7=0;
        float4 gz0=0,gz1=0,gz2=0,gz3=0,gz4=0,gz5=0,gz6=0,gz7=0;
        for (uint rb = 0u; rb < p.rank; rb += 16u) {
            const uint k = rb + r_lane;
            if (k < p.rank) {
                const ulong roff = (ulong)k * stride4 + c4;
                const float4 fk = (p.merged_mode == 2u) ? f4[roff + h4] : f4[roff];
                const float4 gk = (p.merged_mode == 0u) ? g4[roff] : ((p.merged_mode == 1u) ? f4[roff + h4] : f4[roff]);
#define RGA_ACC(S, FZ, GZ) if (S < nrows) { const float zv = zeta[(ulong)(S)*p.rank+k]; FZ=fma(float4(zv),fk,FZ); GZ=fma(float4(zv),gk,GZ); }
                RGA_ACC(0u, fz0, gz0); RGA_ACC(1u, fz1, gz1); RGA_ACC(2u, fz2, gz2); RGA_ACC(3u, fz3, gz3);
                RGA_ACC(4u, fz4, gz4); RGA_ACC(5u, fz5, gz5); RGA_ACC(6u, fz6, gz6); RGA_ACC(7u, fz7, gz7);
#undef RGA_ACC
            }
        }
#define RGA_OUT(S, FZ, GZ) if (S < nrows) { \
        float4 f0v = FZ, g0v = GZ; \
        f0v += simd_shuffle_down(f0v, 16); g0v += simd_shuffle_down(g0v, 16); \
        f0v += simd_shuffle_down(f0v, 8);  g0v += simd_shuffle_down(g0v, 8);  \
        f0v += simd_shuffle_down(f0v, 4);  g0v += simd_shuffle_down(g0v, 4);  \
        f0v += simd_shuffle_down(f0v, 2);  g0v += simd_shuffle_down(g0v, 2);  \
        if (r_lane == 0u) { \
            const float4 f = tanh(clamp(f0v, -15.0f, 15.0f)); \
            const float4 g = tanh(clamp(g0v, -15.0f, 15.0f)); \
            const ulong idx = (ulong)(S) * h4 + c4; \
            o4_ptr[idx] = (1.0f - f) * h4_ptr[idx] + g * m4_ptr[idx]; \
        } }
        RGA_OUT(0u, fz0, gz0); RGA_OUT(1u, fz1, gz1); RGA_OUT(2u, fz2, gz2); RGA_OUT(3u, fz3, gz3);
        RGA_OUT(4u, fz4, gz4); RGA_OUT(5u, fz5, gz5); RGA_OUT(6u, fz6, gz6); RGA_OUT(7u, fz7, gz7);
#undef RGA_OUT
        return;
    }

    threadgroup float z_sum[128];
    const uint row = tgpig.y;
    const uint col_local = lane & 7u;
    const uint r_lane = lane >> 3u;
    const uint c4 = tgpig.x * 8u + col_local;
    if (row >= p.seq) return;
    device const float* zeta = (device const float*)(z_buf + p.z_off) + (ulong)row * sk * p.rank;
    for (uint r = lane; r < p.rank; r += 32u) {
        float s = zeta[r];
        for (uint k = 1u; k < sk; ++k) s += zeta[(ulong)k * p.rank + r];
        z_sum[r] = s;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float4 fz = float4(0.0f), gz = float4(0.0f);
    for (uint rb = 0u; rb < p.rank; rb += 4u) {
        const uint r = rb + r_lane;
        if (r < p.rank && c4 < h4) {
            const float zv = z_sum[r];
            const ulong roff = (ulong)r * stride4 + c4;
            float4 fv, gv;
            if (p.merged_mode == 0u) {
                fv = f4[roff]; gv = g4[roff];
            } else if (p.merged_mode == 1u) {
                fv = f4[roff]; gv = f4[roff + h4];
            } else {
                fv = f4[roff + h4]; gv = f4[roff];
            }
            fz = fma(float4(zv), fv, fz);
            gz = fma(float4(zv), gv, gz);
        }
    }
    fz += simd_shuffle_down(fz, 16); gz += simd_shuffle_down(gz, 16);
    fz += simd_shuffle_down(fz, 8);  gz += simd_shuffle_down(gz, 8);
    if (r_lane == 0u && c4 < h4) {
        const float4 f = tanh(clamp(fz, -15.0f, 15.0f));
        const float4 g = tanh(clamp(gz, -15.0f, 15.0f));
        const ulong idx = (ulong)row * h4 + c4;
        device const float4* h4_ptr = (device const float4*)(cur_buf + p.cur_off);
        device const float4* m4_ptr = (device const float4*)(msg_buf + p.msg_off);
        device float4* o4_ptr = (device float4*)(out_buf + p.out_off);
        o4_ptr[idx] = (1.0f - f) * h4_ptr[idx] + g * m4_ptr[idx];
    }
}

kernel void rlx_gate_apply_steel_f16(
    device const uchar* z_buf   [[buffer(0)]],
    device const uchar* cur_buf [[buffer(1)]],
    device const uchar* msg_buf [[buffer(2)]],
    device const uchar* wf_buf  [[buffer(3)]],
    device const uchar* wg_buf  [[buffer(4)]],
    device uchar*       out_buf [[buffer(5)]],
    constant GateApplyParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    constexpr uint LDA = BK + 8u;
    constexpr uint LDB = BN + 8u;

    const uint n0 = tgpig.x * BN;
    const uint m0 = tgpig.y * BM;
    if (n0 >= p.h || m0 >= p.seq) return;

    threadgroup half As[BM * LDA];
    threadgroup half BsF[BK * LDB];
    threadgroup half BsG[BK * LDB];

    const uint tix = (uint)sgid * 32u + (uint)lane;
    const uint wr = (uint)sgid >> 1u;
    const uint wc = (uint)sgid & 1u;

    device const float* zeta = (device const float*)(z_buf + p.z_off);
    device const float* f_ptr = (device const float*)(wf_buf + p.wf_off);
    device const float* g_ptr = (device const float*)(wg_buf + p.wg_off);
    const ulong w_stride = (p.merged_mode != 0u) ? (2ul * p.h) : ulong(p.h);

    simdgroup_float8x8 accF[2][2];
    simdgroup_float8x8 accG[2][2];
    for (uint mi = 0u; mi < 2u; ++mi) {
        for (uint ni = 0u; ni < 2u; ++ni) {
            accF[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            accG[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint ar = tix >> 2u;
    const uint ac = (tix & 3u) * 4u;
    const uint bk = tix >> 3u;
    const uint bn = (tix & 7u) * 4u;
    const uint gr = m0 + ar;
    const uint gc = n0 + bn;

    for (uint k0 = 0u; k0 < p.rank; k0 += BK) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gr < p.seq && (k0 + ac) < p.rank) {
            *(threadgroup half4*)(As + ar * LDA + ac) = half4(*(device const float4*)(zeta + (ulong)gr * p.rank + k0 + ac));
        } else {
            *(threadgroup half4*)(As + ar * LDA + ac) = half4(0.0h);
        }
        const uint gk = k0 + bk;
        if (gk < p.rank && gc < p.h) {
            const ulong roff = (ulong)gk * w_stride + gc;
            float4 fv, gv;
            if (p.merged_mode == 0u) {
                fv = *(device const float4*)(f_ptr + roff);
                gv = *(device const float4*)(g_ptr + roff);
            } else if (p.merged_mode == 1u) {
                fv = *(device const float4*)(f_ptr + roff);
                gv = *(device const float4*)(f_ptr + roff + p.h);
            } else {
                fv = *(device const float4*)(f_ptr + roff + p.h);
                gv = *(device const float4*)(f_ptr + roff);
            }
            *(threadgroup half4*)(BsF + bk * LDB + bn) = half4(fv);
            *(threadgroup half4*)(BsG + bk * LDB + bn) = half4(gv);
        } else {
            *(threadgroup half4*)(BsF + bk * LDB + bn) = half4(0.0h);
            *(threadgroup half4*)(BsG + bk * LDB + bn) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, As + (wr * 16u + 0u) * LDA + ks, LDA);
            simdgroup_load(a1, As + (wr * 16u + 8u) * LDA + ks, LDA);
            for (uint ni = 0u; ni < 2u; ++ni) {
                simdgroup_half8x8 bf, bg;
                simdgroup_load(bf, BsF + ks * LDB + wc * 16u + ni * 8u, LDB);
                simdgroup_load(bg, BsG + ks * LDB + wc * 16u + ni * 8u, LDB);
                simdgroup_multiply_accumulate(accF[0][ni], a0, bf, accF[0][ni]);
                simdgroup_multiply_accumulate(accF[1][ni], a1, bf, accF[1][ni]);
                simdgroup_multiply_accumulate(accG[0][ni], a0, bg, accG[0][ni]);
                simdgroup_multiply_accumulate(accG[1][ni], a1, bg, accG[1][ni]);
            }
        }
    }

    const short qid = short(lane >> 2u);
    const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(lane) & 1) << 1);
    device const float* cur_base = (device const float*)(cur_buf + p.cur_off);
    device const float* msg_base = (device const float*)(msg_buf + p.msg_off);
    device float* out_base = (device float*)(out_buf + p.out_off);

    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint r = m0 + wr * 16u + mi * 8u + uint(fm);
        if (r >= p.seq) continue;
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint c = n0 + wc * 16u + ni * 8u + uint(fn);
            if (c + 1u < p.h) {
                const ulong idx = (ulong)r * p.h + c;
                const float2 cur2 = float2(*(device const packed_float2*)(cur_base + idx));
                const float2 msg2 = float2(*(device const packed_float2*)(msg_base + idx));
                const float2 fv = tanh(clamp(float2(accF[mi][ni].thread_elements()[0], accF[mi][ni].thread_elements()[1]), -15.0f, 15.0f));
                const float2 gv = tanh(clamp(float2(accG[mi][ni].thread_elements()[0], accG[mi][ni].thread_elements()[1]), -15.0f, 15.0f));
                *(device packed_float2*)(out_base + idx) = packed_float2((1.0f - fv) * cur2 + gv * msg2);
            }
        }
    }
}

struct GateApplyX3Params {
    ulong z_off;
    ulong cur_offs[3];
    ulong msg_offs[3];
    ulong wf_offs[3];
    ulong wg_offs[3];
    ulong out_off;
    uint seq;
    uint h;
    uint rank;
    uint tiles;
    uint mode_mask;
    uint _pad;
};

kernel void rlx_gate_apply_x3(
    device const uchar* z_buf  [[buffer(0)]],
    device const uchar* h0_b   [[buffer(1)]],  device const uchar* m0_b  [[buffer(2)]],  device const uchar* wf0_b [[buffer(3)]],  device const uchar* wg0_b [[buffer(4)]],
    device const uchar* h1_b   [[buffer(5)]],  device const uchar* m1_b  [[buffer(6)]],  device const uchar* wf1_b [[buffer(7)]],  device const uchar* wg1_b [[buffer(8)]],
    device const uchar* h2_b   [[buffer(9)]],  device const uchar* m2_b  [[buffer(10)]], device const uchar* wf2_b [[buffer(11)]], device const uchar* wg2_b [[buffer(12)]],
    device uchar* out_buf      [[buffer(13)]],
    constant GateApplyX3Params& p [[buffer(14)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint role = tgpig.y;
    const uint h4 = p.h >> 2u;
    const uint col_local = lane & 1u;
    const uint r_lane = lane >> 1u;
    const uint c4 = tgpig.x * 2u + col_local;
    if (c4 >= h4 || role >= 3u) return;

    device const uchar* hb  = (role == 0u) ? h0_b  : ((role == 1u) ? h1_b  : h2_b);
    device const uchar* mb  = (role == 0u) ? m0_b  : ((role == 1u) ? m1_b  : m2_b);
    device const uchar* wfb = (role == 0u) ? wf0_b : ((role == 1u) ? wf1_b : wf2_b);
    device const uchar* wgb = (role == 0u) ? wg0_b : ((role == 1u) ? wg1_b : wg2_b);

    device const float* zeta = (device const float*)(z_buf + p.z_off) + (ulong)role * p.seq * p.rank;
    device const float4* h4_ptr = (device const float4*)(hb + p.cur_offs[role]);
    device const float4* m4_ptr = (device const float4*)(mb + p.msg_offs[role]);
    device const float4* f4 = (device const float4*)(wfb + p.wf_offs[role]);
    device const float4* g4 = (device const float4*)(wgb + p.wg_offs[role]);
    device float4* o4_ptr = (device float4*)((device float*)(out_buf + p.out_off) + (ulong)role * p.seq * p.h);

    const uint mode = (p.mode_mask >> (role * 2u)) & 3u;
    const ulong stride4 = (mode != 0u) ? (2ul * h4) : ulong(h4);

    if (p.seq == 1u) {
        float4 fz = float4(0.0f), gz = float4(0.0f);
        for (uint rb = 0u; rb < p.rank; rb += 16u) {
            const uint r = rb + r_lane;
            if (r < p.rank) {
                const float zv = zeta[r];
                const ulong roff = (ulong)r * stride4 + c4;
                const float4 fv = (mode == 2u) ? f4[roff + h4] : f4[roff];
                const float4 gv = (mode == 0u) ? g4[roff] : ((mode == 1u) ? f4[roff + h4] : f4[roff]);
                fz = fma(float4(zv), fv, fz);
                gz = fma(float4(zv), gv, gz);
            }
        }
        fz += simd_shuffle_down(fz, 16); gz += simd_shuffle_down(gz, 16);
        fz += simd_shuffle_down(fz, 8);  gz += simd_shuffle_down(gz, 8);
        fz += simd_shuffle_down(fz, 4);  gz += simd_shuffle_down(gz, 4);
        fz += simd_shuffle_down(fz, 2);  gz += simd_shuffle_down(gz, 2);
        if (r_lane == 0u) {
            const float4 f = tanh(clamp(fz, -15.0f, 15.0f));
            const float4 g = tanh(clamp(gz, -15.0f, 15.0f));
            o4_ptr[c4] = (1.0f - f) * h4_ptr[c4] + g * m4_ptr[c4];
        }
        return;
    }

    const uint nrows = min(p.seq, 8u);
    float4 fz0=0,fz1=0,fz2=0,fz3=0,fz4=0,fz5=0,fz6=0,fz7=0;
    float4 gz0=0,gz1=0,gz2=0,gz3=0,gz4=0,gz5=0,gz6=0,gz7=0;
    for (uint rb = 0u; rb < p.rank; rb += 16u) {
        const uint k = rb + r_lane;
        if (k < p.rank) {
            const ulong roff = (ulong)k * stride4 + c4;
            const float4 fk = (mode == 2u) ? f4[roff + h4] : f4[roff];
            const float4 gk = (mode == 0u) ? g4[roff] : ((mode == 1u) ? f4[roff + h4] : f4[roff]);
#define GA3_ACC(S, FZ, GZ) if (S < nrows) { const float zv = zeta[(ulong)(S)*p.rank+k]; FZ=fma(float4(zv),fk,FZ); GZ=fma(float4(zv),gk,GZ); }
            GA3_ACC(0u, fz0, gz0); GA3_ACC(1u, fz1, gz1); GA3_ACC(2u, fz2, gz2); GA3_ACC(3u, fz3, gz3);
            GA3_ACC(4u, fz4, gz4); GA3_ACC(5u, fz5, gz5); GA3_ACC(6u, fz6, gz6); GA3_ACC(7u, fz7, gz7);
#undef GA3_ACC
        }
    }
#define GA3_OUT(S, FZ, GZ) if (S < nrows) { \
    float4 f0v = FZ, g0v = GZ; \
    f0v += simd_shuffle_down(f0v, 16); g0v += simd_shuffle_down(g0v, 16); \
    f0v += simd_shuffle_down(f0v, 8);  g0v += simd_shuffle_down(g0v, 8);  \
    f0v += simd_shuffle_down(f0v, 4);  g0v += simd_shuffle_down(g0v, 4);  \
    f0v += simd_shuffle_down(f0v, 2);  g0v += simd_shuffle_down(g0v, 2);  \
    if (r_lane == 0u) { \
        const float4 f = tanh(clamp(f0v, -15.0f, 15.0f)); \
        const float4 g = tanh(clamp(g0v, -15.0f, 15.0f)); \
        const ulong idx = (ulong)(S) * h4 + c4; \
        o4_ptr[idx] = (1.0f - f) * h4_ptr[idx] + g * m4_ptr[idx]; \
    } }
    GA3_OUT(0u, fz0, gz0); GA3_OUT(1u, fz1, gz1); GA3_OUT(2u, fz2, gz2); GA3_OUT(3u, fz3, gz3);
    GA3_OUT(4u, fz4, gz4); GA3_OUT(5u, fz5, gz5); GA3_OUT(6u, fz6, gz6); GA3_OUT(7u, fz7, gz7);
#undef GA3_OUT
}

constant half2 kRLX_FP4_PAIR_H[256] = {
    half2(0.0h, 0.0h), half2(0.5h, 0.0h), half2(1.0h, 0.0h), half2(1.5h, 0.0h), half2(2.0h, 0.0h), half2(3.0h, 0.0h), half2(4.0h, 0.0h), half2(6.0h, 0.0h), half2(-0.0h, 0.0h), half2(-0.5h, 0.0h), half2(-1.0h, 0.0h), half2(-1.5h, 0.0h), half2(-2.0h, 0.0h), half2(-3.0h, 0.0h), half2(-4.0h, 0.0h), half2(-6.0h, 0.0h),
    half2(0.0h, 0.5h), half2(0.5h, 0.5h), half2(1.0h, 0.5h), half2(1.5h, 0.5h), half2(2.0h, 0.5h), half2(3.0h, 0.5h), half2(4.0h, 0.5h), half2(6.0h, 0.5h), half2(-0.0h, 0.5h), half2(-0.5h, 0.5h), half2(-1.0h, 0.5h), half2(-1.5h, 0.5h), half2(-2.0h, 0.5h), half2(-3.0h, 0.5h), half2(-4.0h, 0.5h), half2(-6.0h, 0.5h),
    half2(0.0h, 1.0h), half2(0.5h, 1.0h), half2(1.0h, 1.0h), half2(1.5h, 1.0h), half2(2.0h, 1.0h), half2(3.0h, 1.0h), half2(4.0h, 1.0h), half2(6.0h, 1.0h), half2(-0.0h, 1.0h), half2(-0.5h, 1.0h), half2(-1.0h, 1.0h), half2(-1.5h, 1.0h), half2(-2.0h, 1.0h), half2(-3.0h, 1.0h), half2(-4.0h, 1.0h), half2(-6.0h, 1.0h),
    half2(0.0h, 1.5h), half2(0.5h, 1.5h), half2(1.0h, 1.5h), half2(1.5h, 1.5h), half2(2.0h, 1.5h), half2(3.0h, 1.5h), half2(4.0h, 1.5h), half2(6.0h, 1.5h), half2(-0.0h, 1.5h), half2(-0.5h, 1.5h), half2(-1.0h, 1.5h), half2(-1.5h, 1.5h), half2(-2.0h, 1.5h), half2(-3.0h, 1.5h), half2(-4.0h, 1.5h), half2(-6.0h, 1.5h),
    half2(0.0h, 2.0h), half2(0.5h, 2.0h), half2(1.0h, 2.0h), half2(1.5h, 2.0h), half2(2.0h, 2.0h), half2(3.0h, 2.0h), half2(4.0h, 2.0h), half2(6.0h, 2.0h), half2(-0.0h, 2.0h), half2(-0.5h, 2.0h), half2(-1.0h, 2.0h), half2(-1.5h, 2.0h), half2(-2.0h, 2.0h), half2(-3.0h, 2.0h), half2(-4.0h, 2.0h), half2(-6.0h, 2.0h),
    half2(0.0h, 3.0h), half2(0.5h, 3.0h), half2(1.0h, 3.0h), half2(1.5h, 3.0h), half2(2.0h, 3.0h), half2(3.0h, 3.0h), half2(4.0h, 3.0h), half2(6.0h, 3.0h), half2(-0.0h, 3.0h), half2(-0.5h, 3.0h), half2(-1.0h, 3.0h), half2(-1.5h, 3.0h), half2(-2.0h, 3.0h), half2(-3.0h, 3.0h), half2(-4.0h, 3.0h), half2(-6.0h, 3.0h),
    half2(0.0h, 4.0h), half2(0.5h, 4.0h), half2(1.0h, 4.0h), half2(1.5h, 4.0h), half2(2.0h, 4.0h), half2(3.0h, 4.0h), half2(4.0h, 4.0h), half2(6.0h, 4.0h), half2(-0.0h, 4.0h), half2(-0.5h, 4.0h), half2(-1.0h, 4.0h), half2(-1.5h, 4.0h), half2(-2.0h, 4.0h), half2(-3.0h, 4.0h), half2(-4.0h, 4.0h), half2(-6.0h, 4.0h),
    half2(0.0h, 6.0h), half2(0.5h, 6.0h), half2(1.0h, 6.0h), half2(1.5h, 6.0h), half2(2.0h, 6.0h), half2(3.0h, 6.0h), half2(4.0h, 6.0h), half2(6.0h, 6.0h), half2(-0.0h, 6.0h), half2(-0.5h, 6.0h), half2(-1.0h, 6.0h), half2(-1.5h, 6.0h), half2(-2.0h, 6.0h), half2(-3.0h, 6.0h), half2(-4.0h, 6.0h), half2(-6.0h, 6.0h),
    half2(0.0h, -0.0h), half2(0.5h, -0.0h), half2(1.0h, -0.0h), half2(1.5h, -0.0h), half2(2.0h, -0.0h), half2(3.0h, -0.0h), half2(4.0h, -0.0h), half2(6.0h, -0.0h), half2(-0.0h, -0.0h), half2(-0.5h, -0.0h), half2(-1.0h, -0.0h), half2(-1.5h, -0.0h), half2(-2.0h, -0.0h), half2(-3.0h, -0.0h), half2(-4.0h, -0.0h), half2(-6.0h, -0.0h),
    half2(0.0h, -0.5h), half2(0.5h, -0.5h), half2(1.0h, -0.5h), half2(1.5h, -0.5h), half2(2.0h, -0.5h), half2(3.0h, -0.5h), half2(4.0h, -0.5h), half2(6.0h, -0.5h), half2(-0.0h, -0.5h), half2(-0.5h, -0.5h), half2(-1.0h, -0.5h), half2(-1.5h, -0.5h), half2(-2.0h, -0.5h), half2(-3.0h, -0.5h), half2(-4.0h, -0.5h), half2(-6.0h, -0.5h),
    half2(0.0h, -1.0h), half2(0.5h, -1.0h), half2(1.0h, -1.0h), half2(1.5h, -1.0h), half2(2.0h, -1.0h), half2(3.0h, -1.0h), half2(4.0h, -1.0h), half2(6.0h, -1.0h), half2(-0.0h, -1.0h), half2(-0.5h, -1.0h), half2(-1.0h, -1.0h), half2(-1.5h, -1.0h), half2(-2.0h, -1.0h), half2(-3.0h, -1.0h), half2(-4.0h, -1.0h), half2(-6.0h, -1.0h),
    half2(0.0h, -1.5h), half2(0.5h, -1.5h), half2(1.0h, -1.5h), half2(1.5h, -1.5h), half2(2.0h, -1.5h), half2(3.0h, -1.5h), half2(4.0h, -1.5h), half2(6.0h, -1.5h), half2(-0.0h, -1.5h), half2(-0.5h, -1.5h), half2(-1.0h, -1.5h), half2(-1.5h, -1.5h), half2(-2.0h, -1.5h), half2(-3.0h, -1.5h), half2(-4.0h, -1.5h), half2(-6.0h, -1.5h),
    half2(0.0h, -2.0h), half2(0.5h, -2.0h), half2(1.0h, -2.0h), half2(1.5h, -2.0h), half2(2.0h, -2.0h), half2(3.0h, -2.0h), half2(4.0h, -2.0h), half2(6.0h, -2.0h), half2(-0.0h, -2.0h), half2(-0.5h, -2.0h), half2(-1.0h, -2.0h), half2(-1.5h, -2.0h), half2(-2.0h, -2.0h), half2(-3.0h, -2.0h), half2(-4.0h, -2.0h), half2(-6.0h, -2.0h),
    half2(0.0h, -3.0h), half2(0.5h, -3.0h), half2(1.0h, -3.0h), half2(1.5h, -3.0h), half2(2.0h, -3.0h), half2(3.0h, -3.0h), half2(4.0h, -3.0h), half2(6.0h, -3.0h), half2(-0.0h, -3.0h), half2(-0.5h, -3.0h), half2(-1.0h, -3.0h), half2(-1.5h, -3.0h), half2(-2.0h, -3.0h), half2(-3.0h, -3.0h), half2(-4.0h, -3.0h), half2(-6.0h, -3.0h),
    half2(0.0h, -4.0h), half2(0.5h, -4.0h), half2(1.0h, -4.0h), half2(1.5h, -4.0h), half2(2.0h, -4.0h), half2(3.0h, -4.0h), half2(4.0h, -4.0h), half2(6.0h, -4.0h), half2(-0.0h, -4.0h), half2(-0.5h, -4.0h), half2(-1.0h, -4.0h), half2(-1.5h, -4.0h), half2(-2.0h, -4.0h), half2(-3.0h, -4.0h), half2(-4.0h, -4.0h), half2(-6.0h, -4.0h),
    half2(0.0h, -6.0h), half2(0.5h, -6.0h), half2(1.0h, -6.0h), half2(1.5h, -6.0h), half2(2.0h, -6.0h), half2(3.0h, -6.0h), half2(4.0h, -6.0h), half2(6.0h, -6.0h), half2(-0.0h, -6.0h), half2(-0.5h, -6.0h), half2(-1.0h, -6.0h), half2(-1.5h, -6.0h), half2(-2.0h, -6.0h), half2(-3.0h, -6.0h), half2(-4.0h, -6.0h), half2(-6.0h, -6.0h)
};

inline float rlx_ue4m3(uint u) {
    const uint exp = (u >> 3u) & 0xFu;
    const uint mant = u & 7u;
    return float(as_type<half>(ushort((exp == 0u) ? (mant << 7u) : (((exp + 8u) << 10u) | (mant << 7u)))));
}

inline float rlx_fp4_dot4(uint q, float2 xp0, float2 xp1, float2 xp2, float2 xp3) {
    float2 acc = fma(xp3, float2(kRLX_FP4_PAIR_H[(q >> 24u) & 0xFFu]),
                 fma(xp2, float2(kRLX_FP4_PAIR_H[(q >> 16u) & 0xFFu]),
                 fma(xp1, float2(kRLX_FP4_PAIR_H[(q >> 8u) & 0xFFu]),
                     xp0 * float2(kRLX_FP4_PAIR_H[q & 0xFFu]))));
    return acc.x + acc.y;
}

struct MoeW13DecodeParams {
    ulong x_off;
    ulong w_off;
    ulong idx_off;
    ulong sc_off;
    ulong gc_off;
    ulong uc_off;
    ulong out_off;
    ulong slab_bytes;
    uint k_dim;
    uint inter;
    uint n_experts;
    uint has_scale;
    uint topk;
    uint seq;
};

kernel void rlx_moe_w13_decode_nvfp4(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* w_buf   [[buffer(1)]],
    device const uchar* idx_buf [[buffer(2)]],
    device const uchar* sc_buf  [[buffer(3)]],
    device const uchar* gc_buf  [[buffer(4)]],
    device const uchar* uc_buf  [[buffer(5)]],
    device uchar*       out_buf [[buffer(6)]],
    constant MoeW13DecodeParams& p [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n_itiles = (p.inter + 7u) >> 3u;
    const uint row = tg / n_itiles;
    const uint itile = tg - row * n_itiles;
    const uint seq_row = row / max(p.topk, 1u);
    const uint col_base = (itile * 4u + sgid) * 2u;
    if (col_base >= p.inter) return;
    const bool has_c1 = (col_base + 1u) < p.inter;
    device const float* idx = (device const float*)(idx_buf + p.idx_off);
    device float* out = (device float*)(out_buf + p.out_off);
    const uint e = uint(idx[row]);
    if (e >= p.n_experts) {
        if (lane == 0u) {
            out[(ulong)row * p.inter + col_base] = 0.0f;
            if (has_c1) out[(ulong)row * p.inter + col_base + 1u] = 0.0f;
        }
        return;
    }
    const uint nblocks = p.k_dim / 64u;
    const ulong row_bytes = ulong(nblocks) * 36u;
    device const float* x = (device const float*)(x_buf + p.x_off) + (ulong)seq_row * p.k_dim;
    device const uchar* we = w_buf + p.w_off + ulong(e) * p.slab_bytes;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    const uint n_q = nblocks * 8u;
    for (uint q_idx = lane; q_idx < n_q; q_idx += 32u) {
        const uint s_idx = q_idx >> 1u;
        const uint ql = q_idx & 1u;
        const uint b = s_idx >> 2u;
        const uint sb = s_idx & 3u;
        const uint xb = s_idx * 16u + ql * 4u;
        const float4 a0 = float4(((device const packed_float4*)(x + xb))[0]);
        const float4 a1 = float4(((device const packed_float4*)(x + xb + 8u))[0]);
        const float2 xp0 = float2(a0.x, a1.x), xp1 = float2(a0.y, a1.y);
        const float2 xp2 = float2(a0.z, a1.z), xp3 = float2(a0.w, a1.w);
        const ulong blk_off = ulong(b) * 36u;
        {
            device const uchar* blkg = we + ulong(col_base) * row_bytes + blk_off;
            device const uchar* blku = we + ulong(col_base + p.inter) * row_bytes + blk_off;
            const float sg = rlx_ue4m3(uint(blkg[sb]));
            const float su = rlx_ue4m3(uint(blku[sb]));
            const uint qg = *(device const uint*)(blkg + 4u + sb * 8u + ql * 4u);
            const uint qu = *(device const uint*)(blku + 4u + sb * 8u + ql * 4u);
            ag0 = fma(sg, rlx_fp4_dot4(qg, xp0, xp1, xp2, xp3), ag0);
            au0 = fma(su, rlx_fp4_dot4(qu, xp0, xp1, xp2, xp3), au0);
        }
        if (has_c1) {
            device const uchar* blkg = we + ulong(col_base + 1u) * row_bytes + blk_off;
            device const uchar* blku = we + ulong(col_base + 1u + p.inter) * row_bytes + blk_off;
            const float sg = rlx_ue4m3(uint(blkg[sb]));
            const float su = rlx_ue4m3(uint(blku[sb]));
            const uint qg = *(device const uint*)(blkg + 4u + sb * 8u + ql * 4u);
            const uint qu = *(device const uint*)(blku + 4u + sb * 8u + ql * 4u);
            ag1 = fma(sg, rlx_fp4_dot4(qg, xp0, xp1, xp2, xp3), ag1);
            au1 = fma(su, rlx_fp4_dot4(qu, xp0, xp1, xp2, xp3), au1);
        }
    }
    const float sc = (p.has_scale != 0u) ? ((device const float*)(sc_buf + p.sc_off))[e] : 1.0f;
    const float gc0 = ((device const float*)(gc_buf + p.gc_off))[0];
    const float uc0 = ((device const float*)(uc_buf + p.uc_off))[0];
    {
        float g = simd_sum(ag0), u = simd_sum(au0);
        if (p.has_scale != 0u) { g *= sc; u *= sc; }
        if (lane == 0u) {
            const float gcap = gc0 * tanh(clamp(g / gc0, -15.0f, 15.0f));
            const float ucap = uc0 * tanh(clamp(u / uc0, -15.0f, 15.0f));
            out[(ulong)row * p.inter + col_base] = (gcap * rlx_sigmoid(g)) * ucap;
        }
    }
    if (has_c1) {
        float g = simd_sum(ag1), u = simd_sum(au1);
        if (p.has_scale != 0u) { g *= sc; u *= sc; }
        if (lane == 0u) {
            const float gcap = gc0 * tanh(clamp(g / gc0, -15.0f, 15.0f));
            const float ucap = uc0 * tanh(clamp(u / uc0, -15.0f, 15.0f));
            out[(ulong)row * p.inter + col_base + 1u] = (gcap * rlx_sigmoid(g)) * ucap;
        }
    }
}

inline float rlx_q8_dot8(device const uchar* blk, device const float* x_blk, uint il) {
    const float d = float(as_type<half>(ushort(uint(blk[0]) | (uint(blk[1]) << 8u))));
    device const packed_char4* qp = (device const packed_char4*)(blk + 2u + il * 8u);
    const char4 c0 = qp[0], c1 = qp[1];
    const float4 x0 = float4(((device const packed_float4*)(x_blk + il * 8u))[0]);
    const float4 x1 = float4(((device const packed_float4*)(x_blk + il * 8u + 4u))[0]);
    float s = float(c0.x) * x0.x;
    s = fma(float(c0.y), x0.y, s);
    s = fma(float(c0.z), x0.z, s);
    s = fma(float(c0.w), x0.w, s);
    s = fma(float(c1.x), x1.x, s);
    s = fma(float(c1.y), x1.y, s);
    s = fma(float(c1.z), x1.z, s);
    s = fma(float(c1.w), x1.w, s);
    return s * d;
}

kernel void rlx_moe_w13_decode_q8(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* w_buf   [[buffer(1)]],
    device const uchar* idx_buf [[buffer(2)]],
    device const uchar* sc_buf  [[buffer(3)]],
    device const uchar* gc_buf  [[buffer(4)]],
    device const uchar* uc_buf  [[buffer(5)]],
    device uchar*       out_buf [[buffer(6)]],
    constant MoeW13DecodeParams& p [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n_itiles = (p.inter + 7u) >> 3u;
    const uint row = tg / n_itiles;
    const uint itile = tg - row * n_itiles;
    const uint seq_row = row / max(p.topk, 1u);
    const uint col_base = (itile * 4u + sgid) * 2u;
    if (col_base >= p.inter) return;
    const bool has_c1 = (col_base + 1u) < p.inter;
    device const float* idx = (device const float*)(idx_buf + p.idx_off);
    device float* out = (device float*)(out_buf + p.out_off);
    const uint e = uint(idx[row]);
    if (e >= p.n_experts) {
        if (lane == 0u) {
            out[(ulong)row * p.inter + col_base] = 0.0f;
            if (has_c1) out[(ulong)row * p.inter + col_base + 1u] = 0.0f;
        }
        return;
    }
    const uint nblocks = p.k_dim / 32u;
    const ulong row_bytes = ulong(nblocks) * 34u;
    device const float* x = (device const float*)(x_buf + p.x_off) + (ulong)seq_row * p.k_dim;
    device const uchar* we = w_buf + p.w_off + ulong(e) * p.slab_bytes;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    const uint ix = lane >> 2u;
    const uint il = lane & 3u;
    for (uint b = ix; b < nblocks; b += 8u) {
        device const float* xb = x + (ulong)b * 32u;
        const ulong boff = ulong(b) * 34u;
        ag0 += rlx_q8_dot8(we + ulong(col_base) * row_bytes + boff, xb, il);
        au0 += rlx_q8_dot8(we + ulong(col_base + p.inter) * row_bytes + boff, xb, il);
        if (has_c1) {
            ag1 += rlx_q8_dot8(we + ulong(col_base + 1u) * row_bytes + boff, xb, il);
            au1 += rlx_q8_dot8(we + ulong(col_base + 1u + p.inter) * row_bytes + boff, xb, il);
        }
    }
    const float sc = (p.has_scale != 0u) ? ((device const float*)(sc_buf + p.sc_off))[e] : 1.0f;
    const float gc0 = ((device const float*)(gc_buf + p.gc_off))[0];
    const float uc0 = ((device const float*)(uc_buf + p.uc_off))[0];
    {
        float g = simd_sum(ag0), u = simd_sum(au0);
        if (p.has_scale != 0u) { g *= sc; u *= sc; }
        if (lane == 0u) {
            const float gcap = gc0 * tanh(clamp(g / gc0, -15.0f, 15.0f));
            const float ucap = uc0 * tanh(clamp(u / uc0, -15.0f, 15.0f));
            out[(ulong)row * p.inter + col_base] = (gcap * rlx_sigmoid(g)) * ucap;
        }
    }
    if (has_c1) {
        float g = simd_sum(ag1), u = simd_sum(au1);
        if (p.has_scale != 0u) { g *= sc; u *= sc; }
        if (lane == 0u) {
            const float gcap = gc0 * tanh(clamp(g / gc0, -15.0f, 15.0f));
            const float ucap = uc0 * tanh(clamp(u / uc0, -15.0f, 15.0f));
            out[(ulong)row * p.inter + col_base + 1u] = (gcap * rlx_sigmoid(g)) * ucap;
        }
    }
}

struct MoeW2DecodeParams {
    ulong x_off;
    ulong w_off;
    ulong idx_off;
    ulong wts_off;
    ulong sc_off;
    ulong out_off;
    ulong slab_bytes;
    uint k_dim;
    uint n_dim;
    uint n_experts;
    uint topk;
    uint has_scale;
    uint seq;
};

kernel void rlx_moe_w2_decode_nvfp4(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* w_buf   [[buffer(1)]],
    device const uchar* idx_buf [[buffer(2)]],
    device const uchar* wts_buf [[buffer(3)]],
    device const uchar* sc_buf  [[buffer(4)]],
    device uchar*       out_buf [[buffer(5)]],
    constant MoeW2DecodeParams& p [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_part[16][2];
    const uint n_ctiles = (p.n_dim + 1u) >> 1u;
    const uint seq_row = tg / n_ctiles;
    const uint col_base = (tg - seq_row * n_ctiles) * 2u;
    if (col_base >= p.n_dim || sgid >= p.topk || seq_row >= p.seq) return;
    device const float* idx = (device const float*)(idx_buf + p.idx_off) + (ulong)seq_row * p.topk;
    device const float* wts = (device const float*)(wts_buf + p.wts_off) + (ulong)seq_row * p.topk;
    const uint e = uint(idx[sgid]);
    const float w = wts[sgid];
    float a0 = 0.0f, a1 = 0.0f, sc = 1.0f;
    if (e < p.n_experts) {
        const uint nblocks = p.k_dim / 64u;
        const ulong row_bytes = ulong(nblocks) * 36u;
        device const float* xe = (device const float*)(x_buf + p.x_off) + (ulong)(seq_row * p.topk + sgid) * p.k_dim;
        device const uchar* we = w_buf + p.w_off + ulong(e) * p.slab_bytes;
        const uint n_q = nblocks * 8u;
        for (uint q_idx = lane; q_idx < n_q; q_idx += 32u) {
            const uint s_idx = q_idx >> 1u;
            const uint ql = q_idx & 1u;
            const uint b = s_idx >> 2u;
            const uint sb = s_idx & 3u;
            const uint xb = s_idx * 16u + ql * 4u;
            const float4 v0 = float4(((device const packed_float4*)(xe + xb))[0]);
            const float4 v1 = float4(((device const packed_float4*)(xe + xb + 8u))[0]);
            const float2 xp0 = float2(v0.x, v1.x), xp1 = float2(v0.y, v1.y);
            const float2 xp2 = float2(v0.z, v1.z), xp3 = float2(v0.w, v1.w);
            const ulong blk_off = ulong(b) * 36u;
            if (col_base < p.n_dim) {
                device const uchar* blk = we + ulong(col_base) * row_bytes + blk_off;
                const float s = rlx_ue4m3(uint(blk[sb]));
                const uint q = *(device const uint*)(blk + 4u + sb * 8u + ql * 4u);
                a0 = fma(s, rlx_fp4_dot4(q, xp0, xp1, xp2, xp3), a0);
            }
            if (col_base + 1u < p.n_dim) {
                device const uchar* blk = we + ulong(col_base + 1u) * row_bytes + blk_off;
                const float s = rlx_ue4m3(uint(blk[sb]));
                const uint q = *(device const uint*)(blk + 4u + sb * 8u + ql * 4u);
                a1 = fma(s, rlx_fp4_dot4(q, xp0, xp1, xp2, xp3), a1);
            }
        }
        if (p.has_scale != 0u) sc = ((device const float*)(sc_buf + p.sc_off))[e];
    }
    {
        float sum0 = simd_sum(a0);
        float sum1 = simd_sum(a1);
        if (p.has_scale != 0u) { sum0 *= sc; sum1 *= sc; }
        if (lane == 0u) {
            tg_part[sgid][0] = (e < p.n_experts) ? (sum0 * w) : 0.0f;
            tg_part[sgid][1] = (e < p.n_experts) ? (sum1 * w) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane < 2u && (col_base + lane) < p.n_dim) {
        float tot = tg_part[0][lane];
        for (uint t = 1u; t < p.topk; ++t) tot += tg_part[t][lane];
        ((device float*)(out_buf + p.out_off) + (ulong)seq_row * p.n_dim)[col_base + lane] = tot;
    }
}

kernel void rlx_moe_w2_decode_q8(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* w_buf   [[buffer(1)]],
    device const uchar* idx_buf [[buffer(2)]],
    device const uchar* wts_buf [[buffer(3)]],
    device const uchar* sc_buf  [[buffer(4)]],
    device uchar*       out_buf [[buffer(5)]],
    constant MoeW2DecodeParams& p [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_part[16][2];
    const uint n_ctiles = (p.n_dim + 1u) >> 1u;
    const uint seq_row = tg / n_ctiles;
    const uint col_base = (tg - seq_row * n_ctiles) * 2u;
    if (col_base >= p.n_dim || sgid >= p.topk || seq_row >= p.seq) return;
    device const float* idx = (device const float*)(idx_buf + p.idx_off) + (ulong)seq_row * p.topk;
    device const float* wts = (device const float*)(wts_buf + p.wts_off) + (ulong)seq_row * p.topk;
    const uint e = uint(idx[sgid]);
    const float w = wts[sgid];
    float a0 = 0.0f, a1 = 0.0f, sc = 1.0f;
    if (e < p.n_experts) {
        const uint nblocks = p.k_dim / 32u;
        const ulong row_bytes = ulong(nblocks) * 34u;
        device const float* xe = (device const float*)(x_buf + p.x_off) + (ulong)(seq_row * p.topk + sgid) * p.k_dim;
        device const uchar* we = w_buf + p.w_off + ulong(e) * p.slab_bytes;
        const uint ix = lane >> 2u;
        const uint il = lane & 3u;
        for (uint b = ix; b < nblocks; b += 8u) {
            device const float* xb = xe + (ulong)b * 32u;
            const ulong boff = ulong(b) * 34u;
            if (col_base < p.n_dim) {
                a0 += rlx_q8_dot8(we + ulong(col_base) * row_bytes + boff, xb, il);
            }
            if (col_base + 1u < p.n_dim) {
                a1 += rlx_q8_dot8(we + ulong(col_base + 1u) * row_bytes + boff, xb, il);
            }
        }
        if (p.has_scale != 0u) sc = ((device const float*)(sc_buf + p.sc_off))[e];
    }
    {
        float sum0 = simd_sum(a0);
        float sum1 = simd_sum(a1);
        if (p.has_scale != 0u) { sum0 *= sc; sum1 *= sc; }
        if (lane == 0u) {
            tg_part[sgid][0] = (e < p.n_experts) ? (sum0 * w) : 0.0f;
            tg_part[sgid][1] = (e < p.n_experts) ? (sum1 * w) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane < 2u && (col_base + lane) < p.n_dim) {
        float tot = tg_part[0][lane];
        for (uint t = 1u; t < p.topk; ++t) tot += tg_part[t][lane];
        ((device float*)(out_buf + p.out_off) + (ulong)seq_row * p.n_dim)[col_base + lane] = tot;
    }
}

struct WnormParams {
    ulong x_off;
    ulong g_off;
    ulong b_off;
    ulong out_off;
    uint r;
    uint c;
    float eps;
    uint has_bias;
};

kernel void rlx_wnorm(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* g_buf   [[buffer(1)]],
    device const uchar* b_buf   [[buffer(2)]],
    device uchar*       out_buf [[buffer(3)]],
    constant WnormParams& p     [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg[8];
    if (tg >= p.r) return;
    const uint c4 = p.c >> 2u;
    device const float4* r4 = (device const float4*)((device const float*)(x_buf + p.x_off) + (ulong)tg * p.c);
    device const float4* g4 = (device const float4*)(g_buf + p.g_off);
    device const float4* b4 = (device const float4*)(b_buf + p.b_off);
    device float4* o4 = (device float4*)((device float*)(out_buf + p.out_off) + (ulong)tg * p.c);
    float4 v0 = float4(0.0f), v1 = float4(0.0f), v2 = float4(0.0f);
    float ss = 0.0f;
    if (tid < c4) {
        v0 = r4[tid];
        ss += (v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w);
    }
    if (tid + 256u < c4) {
        v1 = r4[tid + 256u];
        ss += (v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w);
    }
    if (tid + 512u < c4) {
        v2 = r4[tid + 512u];
        ss += (v2.x * v2.x + v2.y * v2.y) + (v2.z * v2.z + v2.w * v2.w);
    }
    const float tot = rlx_tg_sum(ss, sg, tid, sgid, lane);
    const float inv = rsqrt(tot / float(p.c) + p.eps);
    const float4 z4 = float4(0.0f);
    if (tid < c4) o4[tid] = (v0 * inv) * g4[tid] + ((p.has_bias != 0u) ? b4[tid] : z4);
    if (tid + 256u < c4) o4[tid + 256u] = (v1 * inv) * g4[tid + 256u] + ((p.has_bias != 0u) ? b4[tid + 256u] : z4);
    if (tid + 512u < c4) o4[tid + 512u] = (v2 * inv) * g4[tid + 512u] + ((p.has_bias != 0u) ? b4[tid + 512u] : z4);
}

struct WnormX3Params {
    ulong x_offs[3];
    ulong g_offs[3];
    ulong b_offs[3];
    ulong out_off;
    uint r;
    uint c;
    float eps;
    uint has_bias_mask;
};

kernel void rlx_wnorm_x3(
    device const uchar* x0_buf  [[buffer(0)]],
    device const uchar* g0_buf  [[buffer(1)]],
    device const uchar* b0_buf  [[buffer(2)]],
    device const uchar* x1_buf  [[buffer(3)]],
    device const uchar* g1_buf  [[buffer(4)]],
    device const uchar* b1_buf  [[buffer(5)]],
    device const uchar* x2_buf  [[buffer(6)]],
    device const uchar* g2_buf  [[buffer(7)]],
    device const uchar* b2_buf  [[buffer(8)]],
    device uchar*       out_buf [[buffer(9)]],
    constant WnormX3Params& p   [[buffer(10)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint sgid   [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]])
{
    threadgroup float sg[8];
    const uint tid = tid2.x;
    const uint s_row = tgpig.x;
    const uint role = tgpig.y;
    if (s_row >= p.r || role >= 3u) return;
    device const uchar* xb = (role == 0u) ? x0_buf : ((role == 1u) ? x1_buf : x2_buf);
    device const uchar* gb = (role == 0u) ? g0_buf : ((role == 1u) ? g1_buf : g2_buf);
    device const uchar* bb = (role == 0u) ? b0_buf : ((role == 1u) ? b1_buf : b2_buf);
    const uint c4 = p.c >> 2u;
    device const float4* r4 = (device const float4*)((device const float*)(xb + p.x_offs[role]) + (ulong)s_row * p.c);
    device const float4* g4 = (device const float4*)(gb + p.g_offs[role]);
    device const float4* b4 = (device const float4*)(bb + p.b_offs[role]);
    device float4* o4 = (device float4*)((device float*)(out_buf + p.out_off) + (ulong)(role * p.r + s_row) * p.c);
    float4 v0 = float4(0.0f), v1 = float4(0.0f), v2 = float4(0.0f);
    float ss = 0.0f;
    if (tid < c4) { v0 = r4[tid]; ss += (v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w); }
    if (tid + 256u < c4) { v1 = r4[tid + 256u]; ss += (v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w); }
    if (tid + 512u < c4) { v2 = r4[tid + 512u]; ss += (v2.x * v2.x + v2.y * v2.y) + (v2.z * v2.z + v2.w * v2.w); }
    const float tot = rlx_tg_sum(ss, sg, tid, sgid, lane);
    const float inv = rsqrt(tot / float(p.c) + p.eps);
    const bool hb = ((p.has_bias_mask >> role) & 1u) != 0u;
    const float4 z4 = float4(0.0f);
    if (tid < c4) o4[tid] = (v0 * inv) * g4[tid] + (hb ? b4[tid] : z4);
    if (tid + 256u < c4) o4[tid + 256u] = (v1 * inv) * g4[tid + 256u] + (hb ? b4[tid + 256u] : z4);
    if (tid + 512u < c4) o4[tid + 512u] = (v2 * inv) * g4[tid + 512u] + (hb ? b4[tid + 512u] : z4);
}

struct ScaleClipX2Params {
    ulong q_off;
    ulong qs_off;
    ulong r_off;
    ulong rs_off;
    ulong tau_off;
    ulong out_off;
    uint seq;
    uint heads;
    uint hd_q;
    uint hd_r;
    float thr_q;
    float thr_r;
    float eps_q;
    float eps_r;
    uint has_tau;
    uint _pad;
};

kernel void rlx_scale_l2_clip_x2(
    device const uchar* q_buf   [[buffer(0)]],
    device const uchar* qs_buf  [[buffer(1)]],
    device const uchar* r_buf   [[buffer(2)]],
    device const uchar* rs_buf  [[buffer(3)]],
    device const uchar* tau_buf [[buffer(4)]],
    device uchar*       out_buf [[buffer(5)]],
    constant ScaleClipX2Params& p [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.y;
    if (row >= p.seq || tg.x >= 2u * p.heads) return;
    const bool is_rel = tg.x >= p.heads;
    const uint h = is_rel ? (tg.x - p.heads) : tg.x;
    const uint hd4 = (is_rel ? p.hd_r : p.hd_q) >> 2u;
    const ulong xbase = ((ulong)row * p.heads + h) * hd4;
    const ulong sbase = (ulong)h * hd4;
    const ulong obase = (is_rel ? (ulong)p.seq * p.heads * (p.hd_q >> 2u) : 0ul) + xbase;
    device const packed_float4* x4 = (device const packed_float4*)(is_rel ? (r_buf + p.r_off) : (q_buf + p.q_off)) + xbase;
    device const packed_float4* s4 = (device const packed_float4*)(is_rel ? (rs_buf + p.rs_off) : (qs_buf + p.qs_off)) + sbase;
    device packed_float4* o4 = (device packed_float4*)(out_buf + p.out_off) + obase;
    const float thrv = is_rel ? p.thr_r : p.thr_q;
    const float epsv = is_rel ? p.eps_r : p.eps_q;
    float4 v = float4(0.0f);
    float ss = 0.0f;
    if (lane < hd4) {
        v = float4(x4[lane]) * float4(s4[lane]);
        ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    const float tot = simd_sum(ss);
    const float f = min(thrv / (sqrt(tot) + epsv), 1.0f);
    if (lane < hd4) {
        float4 y = v * f;
        if (p.has_tau != 0u) y = y * ((device const float*)(tau_buf + p.tau_off))[row];
        o4[lane] = packed_float4(y);
    }
}

struct KvConvNormParams {
    ulong kx_off;
    ulong kw_off;
    ulong kst_off;
    ulong kdyn_off;
    ulong vx_off;
    ulong vw_off;
    ulong vst_off;
    ulong vdyn_off;
    ulong vg_off;
    ulong vb_off;
    ulong tail_off;
    ulong out_off;
    uint seq;
    uint kv_dim;
    uint kv_heads;
    uint has_dyn;
    float k_scale;
    float k_thr;
    float k_eps;
    float v_scale;
    float v_eps;
    uint v_gb_full;
};

kernel void rlx_kv_conv_norm(
    device const uchar* kx_buf   [[buffer(0)]],
    device const uchar* kw_buf   [[buffer(1)]],
    device const uchar* kst_buf  [[buffer(2)]],
    device const uchar* kdyn_buf [[buffer(3)]],
    device const uchar* vx_buf   [[buffer(4)]],
    device const uchar* vw_buf   [[buffer(5)]],
    device const uchar* vst_buf  [[buffer(6)]],
    device const uchar* vdyn_buf [[buffer(7)]],
    device const uchar* vg_buf   [[buffer(8)]],
    device const uchar* vb_buf   [[buffer(9)]],
    device const uchar* tail_buf [[buffer(10)]],
    device uchar*       out_buf  [[buffer(11)]],
    constant KvConvNormParams& p [[buffer(12)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint is_v = tg.x / p.kv_heads;
    const uint kvh = tg.x - is_v * p.kv_heads;
    const uint row = tg.y;
    if (is_v > 1u || kvh >= p.kv_heads || row >= p.seq) return;
    const uint hd = p.kv_dim / p.kv_heads;
    const uint hd4 = hd >> 2u;
    device const float* x = (device const float*)(is_v == 0u ? (kx_buf + p.kx_off) : (vx_buf + p.vx_off));
    device const float* w = (device const float*)(is_v == 0u ? (kw_buf + p.kw_off) : (vw_buf + p.vw_off));
    device const float* st = (device const float*)(is_v == 0u ? (kst_buf + p.kst_off) : (vst_buf + p.vst_off));
    device const float* dyn = (device const float*)(is_v == 0u ? (kdyn_buf + p.kdyn_off) : (vdyn_buf + p.vdyn_off));
    const float conv_sc = (is_v == 0u) ? p.k_scale : p.v_scale;
    device float* out_slice = (device float*)(out_buf + p.out_off) + (ulong)is_v * (p.seq + 3u) * p.kv_dim;
    device const float* tail = (device const float*)(tail_buf + p.tail_off);

    if (row == 0u) {
        for (uint d4 = lane; d4 < hd4; d4 += 32u) {
            const uint c0 = kvh * hd + d4 * 4u;
            for (uint s = 0u; s < 3u; ++s) {
                const uint idx = min(uint(max(tail[s], 0.0f)), p.seq + 2u);
                float4 sv = (idx < 3u)
                    ? float4(((device const packed_float4*)(st + (ulong)idx * p.kv_dim + c0))[0])
                    : float4(((device const packed_float4*)(x + (ulong)(idx - 3u) * p.kv_dim + c0))[0]);
                ((device packed_float4*)(out_slice + (ulong)(p.seq + s) * p.kv_dim + c0))[0] = packed_float4(sv);
            }
        }
    }

    float4 ybuf[2];
    float ss = 0.0f;
    for (uint k = 0u, d4 = lane; d4 < hd4; d4 += 32u, ++k) {
        const uint c0 = kvh * hd + d4 * 4u;
        const float4 t0 = float4(((device const packed_float4*)(w + 0ul * p.kv_dim + c0))[0]);
        const float4 t1 = float4(((device const packed_float4*)(w + 1ul * p.kv_dim + c0))[0]);
        const float4 t2 = float4(((device const packed_float4*)(w + 2ul * p.kv_dim + c0))[0]);
        const float4 t3 = float4(((device const packed_float4*)(w + 3ul * p.kv_dim + c0))[0]);
        const float4 h0 = (row < 3u)
            ? float4(((device const packed_float4*)(st + (ulong)row * p.kv_dim + c0))[0])
            : float4(((device const packed_float4*)(x + (ulong)(row - 3u) * p.kv_dim + c0))[0]);
        const float4 h1 = (row + 1u < 3u)
            ? float4(((device const packed_float4*)(st + (ulong)(row + 1u) * p.kv_dim + c0))[0])
            : float4(((device const packed_float4*)(x + (ulong)(row + 1u - 3u) * p.kv_dim + c0))[0]);
        const float4 h2 = (row + 2u < 3u)
            ? float4(((device const packed_float4*)(st + (ulong)(row + 2u) * p.kv_dim + c0))[0])
            : float4(((device const packed_float4*)(x + (ulong)(row + 2u - 3u) * p.kv_dim + c0))[0]);
        const float4 cur = float4(((device const packed_float4*)(x + (ulong)row * p.kv_dim + c0))[0]);
        float4 y = cur + t0 * h0 + t1 * h1 + t2 * h2 + t3 * cur;
        if (p.has_dyn != 0u) {
            const device float* d = dyn + ((ulong)row * p.kv_heads + kvh) * 4u;
            y = y + cur * d[0] + h2 * d[1] + h1 * d[2] + h0 * d[3];
        }
        float4 yb = y * conv_sc;
        ybuf[k] = yb;
        ss += (yb.x * yb.x + yb.y * yb.y) + (yb.z * yb.z + yb.w * yb.w);
    }
    const float tot = simd_sum(ss);
    const float sc = (is_v == 0u)
        ? min(p.k_thr / (sqrt(tot) + p.k_eps), 1.0f)
        : rsqrt(tot / float(hd) + p.v_eps);
    device const float* vg = (device const float*)(vg_buf + p.vg_off);
    device const float* vb = (device const float*)(vb_buf + p.vb_off);
    for (uint k = 0u, d4 = lane; d4 < hd4; d4 += 32u, ++k) {
        const uint c0 = kvh * hd + d4 * 4u;
        float4 o = ybuf[k] * sc;
        if (is_v != 0u) {
            const uint g_off = (p.v_gb_full != 0u) ? c0 : (d4 * 4u);
            const float4 g4 = float4(((device const packed_float4*)(vg + g_off))[0]);
            const float4 b4 = float4(((device const packed_float4*)(vb + g_off))[0]);
            o = o * g4 + b4;
        }
        ((device packed_float4*)(out_slice + (ulong)row * p.kv_dim + c0))[0] = packed_float4(o);
    }
}

struct SconvResArMixParams {
    ulong x_off;
    ulong w_off;
    ulong st_off;
    ulong res_off;
    ulong q_off;
    ulong g_off;
    ulong b_off;
    ulong tail_off;
    ulong out_off;
    ulong s_offs[8];
    ulong nw_offs[4];
    ulong nb_offs[4];
    uint seq;
    uint h;
    uint m;
    uint nq;
    uint has_res;
    uint has_tail;
    float conv_scale;
    float eps;
    float inv_scale;
    uint norm_mask;
    float norm_eps;
    uint _pad;
};

kernel void rlx_sconv_res_ar_mix(
    device const uchar* x_buf    [[buffer(0)]],
    device const uchar* w_buf    [[buffer(1)]],
    device const uchar* st_buf   [[buffer(2)]],
    device const uchar* res_buf  [[buffer(3)]],
    device const uchar* q_buf    [[buffer(4)]],
    device const uchar* g_buf    [[buffer(5)]],
    device const uchar* b_buf    [[buffer(6)]],
    device const uchar* tail_buf [[buffer(7)]],
    device const uchar* s0_buf   [[buffer(8)]],
    device const uchar* s1_buf   [[buffer(9)]],
    device const uchar* s2_buf   [[buffer(10)]],
    device const uchar* s3_buf   [[buffer(11)]],
    device const uchar* s4_buf   [[buffer(12)]],
    device const uchar* s5_buf   [[buffer(13)]],
    device const uchar* s6_buf   [[buffer(14)]],
    device uchar*       out_buf  [[buffer(15)]],
    device const uchar* nw0_buf  [[buffer(16)]],
    device const uchar* nw1_buf  [[buffer(17)]],
    device const uchar* nw2_buf  [[buffer(18)]],
    device const uchar* nw3_buf  [[buffer(19)]],
    device const uchar* nb0_buf  [[buffer(20)]],
    device const uchar* nb1_buf  [[buffer(21)]],
    device const uchar* nb2_buf  [[buffer(22)]],
    device const uchar* nb3_buf  [[buffer(23)]],
    constant SconvResArMixParams& p [[buffer(24)]],
    uint g    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_m[8][8];
    threadgroup float dinv[8];
    threadgroup float lv[8];
    threadgroup float wv[8];
    const uint n = p.m + 1u;
    const uint qn = max(p.nq, 1u);
    const uint r = g / qn;
    const uint qown = g - r * qn;
    if (r >= p.seq) return;

    device const uchar* sbufs[7] = { s0_buf, s1_buf, s2_buf, s3_buf, s4_buf, s5_buf, s6_buf };
    device const float* P[7];
    const ulong base = (ulong)r * p.h;
    for (uint j = 0u; j < p.m; ++j) P[j] = (device const float*)(sbufs[j] + p.s_offs[j]) + base;

    device const float* x = (device const float*)(x_buf + p.x_off);
    device const float* w = (device const float*)(w_buf + p.w_off);
    device const float* state = (device const float*)(st_buf + p.st_off);
    device const float* res = (device const float*)(res_buf + p.res_off) + base;
    device const float* qi = (device const float*)(q_buf + p.q_off) + (ulong)qown * p.h;
    device const float* gv = (device const float*)(g_buf + p.g_off);
    device const float* bv = (device const float*)(b_buf + p.b_off);
    device float* out = (device float*)(out_buf + p.out_off);

    if ((p.h & 3u) == 0u && p.h <= 3072u && n <= 5u) {
        const uint n4 = p.h >> 2u;
        device const float4* x4 = (device const float4*)x;
        device const float4* w4 = (device const float4*)w;
        device const float4* st4 = (device const float4*)state;
        device const float4* res4 = (device const float4*)res;
        device const float4* q4 = (device const float4*)qi;
        device const float4* g4 = (device const float4*)gv;
        device const float4* b4 = (device const float4*)bv;
        device float4* out4 = (device float4*)out;
        float4 sv4[3];
        float4 preg[4][3];
        float ss[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
            const float4 h0 = (r < 3u) ? st4[(ulong)r * n4 + c4] : x4[(ulong)(r - 3u) * n4 + c4];
            const float4 h1 = (r + 1u < 3u) ? st4[(ulong)(r + 1u) * n4 + c4] : x4[(ulong)(r + 1u - 3u) * n4 + c4];
            const float4 h2 = (r + 2u < 3u) ? st4[(ulong)(r + 2u) * n4 + c4] : x4[(ulong)(r + 2u - 3u) * n4 + c4];
            const float4 cur = x4[(ulong)r * n4 + c4];
            const float4 y = cur + h0 * w4[0ul * n4 + c4] + h1 * w4[1ul * n4 + c4]
                + h2 * w4[2ul * n4 + c4] + cur * w4[3ul * n4 + c4];
            const float4 sv = y * p.conv_scale + ((p.has_res != 0u) ? res4[c4] : float4(0.0f));
            sv4[kc] = sv;
            if (qown == 0u) {
                out4[(ulong)r * n4 + c4] = sv;
                if (r == 0u && p.has_tail != 0u) {
                    device const float* tail = (device const float*)(tail_buf + p.tail_off);
                    for (uint si = 0u; si < 3u; ++si) {
                        const uint idx = min(uint(max(tail[si], 0.0f)), p.seq + 2u);
                        out4[(ulong)(p.seq + si) * n4 + c4] = (idx < 3u)
                            ? st4[(ulong)idx * n4 + c4]
                            : x4[(ulong)(idx - 3u) * n4 + c4];
                    }
                }
            }
            for (uint j = 0u; j < p.m; ++j) {
                const float4 pv = ((device const float4*)P[j])[c4];
                preg[j][kc] = pv;
                ss[j] += (pv.x * pv.x + pv.y * pv.y) + (pv.z * pv.z + pv.w * pv.w);
            }
            ss[p.m] += (sv.x * sv.x + sv.y * sv.y) + (sv.z * sv.z + sv.w * sv.w);
        }
        for (uint j = 0u; j < n; ++j) {
            const float pr = simd_sum(ss[j]);
            if (lane == 0u) sg_m[j][sgid] = pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < n) {
            float t = sg_m[tid][0];
            for (uint s = 1u; s < 8u; ++s) t += sg_m[tid][s];
            dinv[tid] = rsqrt(t / float(p.h) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float4* o4 = (device float4*)(out + ((ulong)(p.seq + 3u) + (ulong)r * qn + qown) * p.h);
        float4 oreg[3];
        if (n == 1u) {
            const float d0 = dinv[0];
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                oreg[kc] = (sv4[kc] * d0) * g4[c4] + b4[c4];
            }
        } else {
            float4 gv4[3];
            float4 bv4[3];
            float ldot[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                const float4 gc = g4[c4];
                const float4 bc = b4[c4];
                const float4 qc = q4[c4];
                gv4[kc] = gc;
                bv4[kc] = bc;
                for (uint j = 0u; j < p.m; ++j) {
                    const float4 zn = (preg[j][kc] * dinv[j]) * gc + bc;
                    const float4 p4 = zn * qc;
                    ldot[j] += (p4.x + p4.y) + (p4.z + p4.w);
                }
                {
                    const float4 zn = (sv4[kc] * dinv[p.m]) * gc + bc;
                    const float4 p4 = zn * qc;
                    ldot[p.m] += (p4.x + p4.y) + (p4.z + p4.w);
                }
            }
            for (uint j = 0u; j < n; ++j) {
                const float pr = simd_sum(ldot[j]);
                if (lane == 0u) sg_m[j][sgid] = pr;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < n) {
                float t = sg_m[tid][0];
                for (uint s = 1u; s < 8u; ++s) t += sg_m[tid][s];
                lv[tid] = t * p.inv_scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float mx = lv[0];
                for (uint j = 1u; j < n; ++j) mx = max(mx, lv[j]);
                float sm = 0.0f;
                for (uint j = 0u; j < n; ++j) {
                    const float e = exp(lv[j] - mx);
                    wv[j] = e;
                    sm += e;
                }
                const float inv = 1.0f / sm;
                for (uint j = 0u; j < n; ++j) wv[j] *= inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                const float4 gc = gv4[kc];
                const float4 bc = bv4[kc];
                float4 acc = wv[p.m] * ((sv4[kc] * dinv[p.m]) * gc + bc);
                for (uint j = 0u; j < p.m; ++j) {
                    acc = fma(float4(wv[j]), (preg[j][kc] * dinv[j]) * gc + bc, acc);
                }
                oreg[kc] = acc;
            }
        }
        if ((p.norm_mask & (1u << qown)) != 0u) {
            float ss_o = 0.0f;
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                const float4 v = oreg[kc];
                ss_o += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
            }
            const float inv_o = rsqrt(rlx_tg_sum(ss_o, sg_m[0], tid, sgid, lane) / float(p.h) + p.norm_eps);
            device const uchar* nwb[4] = { nw0_buf, nw1_buf, nw2_buf, nw3_buf };
            device const uchar* nbb[4] = { nb0_buf, nb1_buf, nb2_buf, nb3_buf };
            device const float4* nw4 = (device const float4*)(nwb[qown] + p.nw_offs[qown]);
            device const float4* nb4 = (device const float4*)(nbb[qown] + p.nb_offs[qown]);
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                o4[c4] = (oreg[kc] * inv_o) * nw4[c4] + nb4[c4];
            }
        } else {
            for (uint kc = 0u, c4 = tid; c4 < n4; c4 += 256u, ++kc) {
                o4[c4] = oreg[kc];
            }
        }
        return;
    }

    float conv_buf[12];
    float ss[8];
    for (uint j = 0u; j < n; ++j) ss[j] = 0.0f;
    uint kc = 0u;
    for (uint c = tid; c < p.h; c += 256u, ++kc) {
        const float h0 = sconv_pad(x + c, state + c, r, p.h);
        const float h1 = sconv_pad(x + c, state + c, r + 1u, p.h);
        const float h2 = sconv_pad(x + c, state + c, r + 2u, p.h);
        const float cur = sconv_pad(x + c, state + c, r + 3u, p.h);
        float y = cur + h0 * w[0ul * p.h + c] + h1 * w[1ul * p.h + c] + h2 * w[2ul * p.h + c] + cur * w[3ul * p.h + c];
        float sv = y * p.conv_scale + ((p.has_res != 0u) ? res[c] : 0.0f);
        conv_buf[kc] = sv;
        if (qown == 0u) {
            out[base + c] = sv;
            if (r == 0u && p.has_tail != 0u) {
                device const float* tail = (device const float*)(tail_buf + p.tail_off);
                for (uint si = 0u; si < 3u; ++si) {
                    const uint idx = min(uint(max(tail[si], 0.0f)), p.seq + 2u);
                    out[(ulong)(p.seq + si) * p.h + c] = sconv_pad(x + c, state + c, idx, p.h);
                }
            }
        }
        for (uint j = 0u; j < p.m; ++j) {
            const float pv = P[j][c];
            ss[j] += pv * pv;
        }
        ss[p.m] += sv * sv;
    }
    for (uint j = 0u; j < n; ++j) {
        const float pr = simd_sum(ss[j]);
        if (lane == 0u) sg_m[j][sgid] = pr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n) {
        float t = sg_m[tid][0];
        for (uint s = 1u; s < 8u; ++s) t += sg_m[tid][s];
        dinv[tid] = rsqrt(t / float(p.h) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n > 1u) {
        float ldot[8];
        for (uint j = 0u; j < n; ++j) ldot[j] = 0.0f;
        kc = 0u;
        for (uint c = tid; c < p.h; c += 256u, ++kc) {
            const float qv = qi[c];
            const float gc = gv[c];
            const float bc = bv[c];
            for (uint j = 0u; j < p.m; ++j) {
                ldot[j] = fma((P[j][c] * dinv[j]) * gc + bc, qv, ldot[j]);
            }
            ldot[p.m] = fma((conv_buf[kc] * dinv[p.m]) * gc + bc, qv, ldot[p.m]);
        }
        for (uint j = 0u; j < n; ++j) {
            const float pr = simd_sum(ldot[j]);
            if (lane == 0u) sg_m[j][sgid] = pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < n) {
            float t = sg_m[tid][0];
            for (uint s = 1u; s < 8u; ++s) t += sg_m[tid][s];
            lv[tid] = t * p.inv_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mx = lv[0];
            for (uint j = 1u; j < n; ++j) mx = max(mx, lv[j]);
            float sm = 0.0f;
            for (uint j = 0u; j < n; ++j) {
                const float e = exp(lv[j] - mx);
                wv[j] = e;
                sm += e;
            }
            const float inv = 1.0f / sm;
            for (uint j = 0u; j < n; ++j) wv[j] *= inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* o = out + ((ulong)(p.seq + 3u) + (ulong)r * qn + qown) * p.h;
    kc = 0u;
    for (uint c = tid; c < p.h; c += 256u, ++kc) {
        const float gc = gv[c];
        const float bc = bv[c];
        float acc;
        if (n == 1u) {
            acc = (conv_buf[kc] * dinv[0]) * gc + bc;
        } else {
            acc = wv[p.m] * ((conv_buf[kc] * dinv[p.m]) * gc + bc);
            for (uint j = 0u; j < p.m; ++j) {
                acc = fma(wv[j], (P[j][c] * dinv[j]) * gc + bc, acc);
            }
        }
        o[c] = acc;
    }
    if ((p.norm_mask & (1u << qown)) != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ss_o = 0.0f;
        for (uint c = tid; c < p.h; c += 256u) {
            const float v = o[c];
            ss_o = fma(v, v, ss_o);
        }
        const float inv_o = rsqrt(rlx_tg_sum(ss_o, sg_m[0], tid, sgid, lane) / float(p.h) + p.norm_eps);
        device const uchar* nwb[4] = { nw0_buf, nw1_buf, nw2_buf, nw3_buf };
        device const uchar* nbb[4] = { nb0_buf, nb1_buf, nb2_buf, nb3_buf };
        device const float* nwp = (device const float*)(nwb[qown] + p.nw_offs[qown]);
        device const float* nbp = (device const float*)(nbb[qown] + p.nb_offs[qown]);
        for (uint c = tid; c < p.h; c += 256u) {
            o[c] = (o[c] * inv_o) * nwp[c] + nbp[c];
        }
    }
}

kernel void rlx_sconv_res_ar_mix_2304(
    device const uchar* x_buf    [[buffer(0)]],
    device const uchar* w_buf    [[buffer(1)]],
    device const uchar* st_buf   [[buffer(2)]],
    device const uchar* res_buf  [[buffer(3)]],
    device const uchar* q_buf    [[buffer(4)]],
    device const uchar* g_buf    [[buffer(5)]],
    device const uchar* b_buf    [[buffer(6)]],
    device const uchar* tail_buf [[buffer(7)]],
    device const uchar* s0_buf   [[buffer(8)]],
    device const uchar* s1_buf   [[buffer(9)]],
    device const uchar* s2_buf   [[buffer(10)]],
    device const uchar* s3_buf   [[buffer(11)]],
    device const uchar* s4_buf   [[buffer(12)]],
    device const uchar* s5_buf   [[buffer(13)]],
    device const uchar* s6_buf   [[buffer(14)]],
    device uchar*       out_buf  [[buffer(15)]],
    device const uchar* nw0_buf  [[buffer(16)]],
    device const uchar* nw1_buf  [[buffer(17)]],
    device const uchar* nw2_buf  [[buffer(18)]],
    device const uchar* nw3_buf  [[buffer(19)]],
    device const uchar* nb0_buf  [[buffer(20)]],
    device const uchar* nb1_buf  [[buffer(21)]],
    device const uchar* nb2_buf  [[buffer(22)]],
    device const uchar* nb3_buf  [[buffer(23)]],
    constant SconvResArMixParams& p [[buffer(24)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint NSG = 18u;
    const uint n = p.m + 1u;
    const uint qn = max(p.nq, 1u);
    const uint r = tg / qn;
    const uint qown = tg - r * qn;
    if (r >= p.seq || qown >= qn || tid >= 576u) return;

    threadgroup float sg_m[5][NSG];
    threadgroup float dinv[5], wv[5];

    const uint n4 = p.h >> 2u;
    device const packed_float4* x4   = (device const packed_float4*)(x_buf + p.x_off);
    device const packed_float4* w4   = (device const packed_float4*)(w_buf + p.w_off);
    device const packed_float4* st4  = (device const packed_float4*)(st_buf + p.st_off);
    device const packed_float4* res4 = (device const packed_float4*)((device const float*)(res_buf + p.res_off) + (ulong)r * p.h);
    device packed_float4* out4       = (device packed_float4*)(out_buf + p.out_off);

    float4 vs;
    {
        const float4 t0 = float4(w4[0ul * n4 + tid]);
        const float4 t1 = float4(w4[1ul * n4 + tid]);
        const float4 t2 = float4(w4[2ul * n4 + tid]);
        const float4 t3 = float4(w4[3ul * n4 + tid]);
        const float4 h0 = (r < 3u) ? float4(st4[(ulong)r * n4 + tid]) : float4(x4[(ulong)(r - 3u) * n4 + tid]);
        const float4 h1 = (r + 1u < 3u) ? float4(st4[(ulong)(r + 1u) * n4 + tid]) : float4(x4[(ulong)(r + 1u - 3u) * n4 + tid]);
        const float4 h2 = (r + 2u < 3u) ? float4(st4[(ulong)(r + 2u) * n4 + tid]) : float4(x4[(ulong)(r + 2u - 3u) * n4 + tid]);
        const float4 cur = float4(x4[(ulong)r * n4 + tid]);
        float4 y = cur + h0 * t0 + h1 * t1;
        y = y + h2 * t2 + cur * t3;
        vs = y * p.conv_scale + ((p.has_res != 0u) ? float4(res4[tid]) : float4(0.0f));
        if (qown == 0u) {
            out4[(ulong)r * n4 + tid] = packed_float4(vs);
            if (r == 0u && p.has_tail != 0u) {
                device const float* tail = (device const float*)(tail_buf + p.tail_off);
                for (uint si = 0u; si < 3u; ++si) {
                    const uint idx = min(uint(max(tail[si], 0.0f)), p.seq + 2u);
                    out4[(ulong)(p.seq + si) * n4 + tid] = (idx < 3u)
                        ? st4[(ulong)idx * n4 + tid]
                        : x4[(ulong)(idx - 3u) * n4 + tid];
                }
            }
        }
    }

    const ulong base = (ulong)r * p.h;
    const float4 v0 = (p.m > 0u) ? float4(((device const packed_float4*)((device const float*)(s0_buf + p.s_offs[0]) + base))[tid]) : float4(0.0f);
    const float4 v1 = (p.m > 1u) ? float4(((device const packed_float4*)((device const float*)(s1_buf + p.s_offs[1]) + base))[tid]) : float4(0.0f);
    const float4 v2 = (p.m > 2u) ? float4(((device const packed_float4*)((device const float*)(s2_buf + p.s_offs[2]) + base))[tid]) : float4(0.0f);
    const float4 v3 = (p.m > 3u) ? float4(((device const packed_float4*)((device const float*)(s3_buf + p.s_offs[3]) + base))[tid]) : float4(0.0f);

    if (p.m > 0u) { const float pr = simd_sum((v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w)); if (lane == 0u) sg_m[0][sgid] = pr; }
    if (p.m > 1u) { const float pr = simd_sum((v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w)); if (lane == 0u) sg_m[1][sgid] = pr; }
    if (p.m > 2u) { const float pr = simd_sum((v2.x * v2.x + v2.y * v2.y) + (v2.z * v2.z + v2.w * v2.w)); if (lane == 0u) sg_m[2][sgid] = pr; }
    if (p.m > 3u) { const float pr = simd_sum((v3.x * v3.x + v3.y * v3.y) + (v3.z * v3.z + v3.w * v3.w)); if (lane == 0u) sg_m[3][sgid] = pr; }
    { const float pr = simd_sum((vs.x * vs.x + vs.y * vs.y) + (vs.z * vs.z + vs.w * vs.w)); if (lane == 0u) sg_m[p.m][sgid] = pr; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n) {
        float t = sg_m[tid][0];
        for (uint s = 1u; s < NSG; ++s) t += sg_m[tid][s];
        dinv[tid] = rsqrt(t / float(p.h) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 gc = float4(((device const packed_float4*)(g_buf + p.g_off))[tid]);
    const float4 bc = float4(((device const packed_float4*)(b_buf + p.b_off))[tid]);
    device packed_float4* o4 = (device packed_float4*)((device float*)(out_buf + p.out_off) + ((ulong)(p.seq + 3u) + (ulong)r * qn + qown) * p.h);

    const float4 zc = (vs * dinv[p.m]) * gc + bc;
    float4 acc = zc;
    if (n > 1u) {
        const float4 z0 = (p.m > 0u) ? ((v0 * dinv[0]) * gc + bc) : float4(0.0f);
        const float4 z1 = (p.m > 1u) ? ((v1 * dinv[1]) * gc + bc) : float4(0.0f);
        const float4 z2 = (p.m > 2u) ? ((v2 * dinv[2]) * gc + bc) : float4(0.0f);
        const float4 z3 = (p.m > 3u) ? ((v3 * dinv[3]) * gc + bc) : float4(0.0f);
        const float4 qc = float4(((device const packed_float4*)((device const float*)(q_buf + p.q_off) + (ulong)qown * p.h))[tid]);

        if (p.m > 0u) { const float pr = simd_sum(fma(z0.x, qc.x, fma(z0.y, qc.y, fma(z0.z, qc.z, z0.w * qc.w)))); if (lane == 0u) sg_m[0][sgid] = pr; }
        if (p.m > 1u) { const float pr = simd_sum(fma(z1.x, qc.x, fma(z1.y, qc.y, fma(z1.z, qc.z, z1.w * qc.w)))); if (lane == 0u) sg_m[1][sgid] = pr; }
        if (p.m > 2u) { const float pr = simd_sum(fma(z2.x, qc.x, fma(z2.y, qc.y, fma(z2.z, qc.z, z2.w * qc.w)))); if (lane == 0u) sg_m[2][sgid] = pr; }
        if (p.m > 3u) { const float pr = simd_sum(fma(z3.x, qc.x, fma(z3.y, qc.y, fma(z3.z, qc.z, z3.w * qc.w)))); if (lane == 0u) sg_m[3][sgid] = pr; }
        { const float pr = simd_sum(fma(zc.x, qc.x, fma(zc.y, qc.y, fma(zc.z, qc.z, zc.w * qc.w)))); if (lane == 0u) sg_m[p.m][sgid] = pr; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float lval = -INFINITY;
            if (lane < n) {
                float t = sg_m[lane][0];
                for (uint s = 1u; s < NSG; ++s) t += sg_m[lane][s];
                lval = t * p.inv_scale;
            }
            const float mx = simd_max(lval);
            const float ev = (lane < n) ? exp(lval - mx) : 0.0f;
            const float inv = 1.0f / simd_sum(ev);
            if (lane < n) wv[lane] = ev * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        acc = wv[p.m] * zc;
        if (p.m > 0u) acc = fma(float4(wv[0]), z0, acc);
        if (p.m > 1u) acc = fma(float4(wv[1]), z1, acc);
        if (p.m > 2u) acc = fma(float4(wv[2]), z2, acc);
        if (p.m > 3u) acc = fma(float4(wv[3]), z3, acc);
    }
    if ((p.norm_mask & (1u << qown)) != 0u) {
        const float pr_o = simd_sum((acc.x * acc.x + acc.y * acc.y) + (acc.z * acc.z + acc.w * acc.w));
        if (lane == 0u) sg_m[0][sgid] = pr_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = sg_m[0][0];
            for (uint s = 1u; s < NSG; ++s) t += sg_m[0][s];
            dinv[0] = rsqrt(t / float(p.h) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const uchar* nwp = (qown == 0u) ? nw0_buf : ((qown == 1u) ? nw1_buf : ((qown == 2u) ? nw2_buf : nw3_buf));
        device const uchar* nbp = (qown == 0u) ? nb0_buf : ((qown == 1u) ? nb1_buf : ((qown == 2u) ? nb2_buf : nb3_buf));
        const ulong nwo = (qown == 0u) ? p.nw_offs[0] : ((qown == 1u) ? p.nw_offs[1] : ((qown == 2u) ? p.nw_offs[2] : p.nw_offs[3]));
        const ulong nbo = (qown == 0u) ? p.nb_offs[0] : ((qown == 1u) ? p.nb_offs[1] : ((qown == 2u) ? p.nb_offs[2] : p.nb_offs[3]));
        const float4 g_o = float4(((device const packed_float4*)(nwp + nwo))[tid]);
        const float4 b_o = float4(((device const packed_float4*)(nbp + nbo))[tid]);
        acc = (acc * dinv[0]) * g_o + b_o;
    }
    o4[tid] = packed_float4(acc);
}

struct ArgmaxRowsParams {
    ulong x_off;
    ulong out_off;
    uint n;
    uint rows;
    uint stride;
    uint _pad;
};

kernel void rlx_argmax_rows(
    device const uchar* x_buf   [[buffer(0)]],
    device uchar*       out_buf [[buffer(1)]],
    constant ArgmaxRowsParams& p [[buffer(2)]],
    uint r   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (r >= p.rows) return;
    threadgroup float s_val[256];
    threadgroup uint  s_idx[256];
    device const float* row = (device const float*)(x_buf + p.x_off) + (ulong)r * p.stride;
    device float* out = (device float*)(out_buf + p.out_off);
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < p.n; i += 256u) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            if (s_val[tid + off] > s_val[tid]
                || (s_val[tid + off] == s_val[tid] && s_idx[tid + off] < s_idx[tid])) {
                s_val[tid] = s_val[tid + off];
                s_idx[tid] = s_idx[tid + off];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out[r] = float(s_idx[0]);
}

kernel void rlx_argmax_p1(
    device const uchar* x_buf [[buffer(0)]],
    device uchar*       scr   [[buffer(1)]],
    constant ArgmaxRowsParams& p [[buffer(2)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint tid = tid2.x;
    const uint r = tg.y;
    if (r >= p.rows) return;
    device const float* xr = (device const float*)(x_buf + p.x_off) + (ulong)r * p.stride;
    device float* pv = (device float*)scr;
    device uint* pi = (device uint*)(pv + p.rows * 64u);
    threadgroup float sv[8];
    threadgroup uint si[8];
    const uint stride = 64u * 256u;
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = tg.x * 256u + tid; i < p.n; i += stride) {
        const float v = xr[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(bv, off);
        const uint oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sv[sgid] = bv; si[sgid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mv = sv[0];
        uint mi = si[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sv[s] > mv || (sv[s] == mv && si[s] < mi)) { mv = sv[s]; mi = si[s]; }
        }
        pv[r * 64u + tg.x] = mv;
        pi[r * 64u + tg.x] = mi;
    }
}

kernel void rlx_argmax_p2(
    device const uchar* scr     [[buffer(0)]],
    device uchar*       out_buf [[buffer(1)]],
    constant ArgmaxRowsParams& p [[buffer(2)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg >= p.rows) return;
    device const float* pv = (device const float*)scr;
    device const uint* pi = (device const uint*)(pv + p.rows * 64u);
    device float* out = (device float*)(out_buf + p.out_off);
    const uint base = tg * 64u;
    float bv = pv[base + lane], bv2 = pv[base + lane + 32u];
    uint bi = pi[base + lane], bi2 = pi[base + lane + 32u];
    if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(bv, off);
        const uint oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) out[tg] = float(bi);
}

kernel void rlx_moe_router_group(
    device uchar*       out_buf [[buffer(0)]],
    constant MoeRouteParams& p  [[buffer(1)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uchar s_picks[128];
    threadgroup ushort sg_act[8];
    threadgroup ushort sg_cnt[8];
    if (p.e == 0u || p.e > 256u || p.seq > 8u || p.k > 16u) return;
    const uint S = p.seq * p.k;
    device float* base_f = (device float*)(out_buf + p.out_off);
    if (tid < S) {
        const uint e = uint(base_f[tid]);
        s_picks[tid] = uchar(e < p.e ? e : 255u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt = 0u;
    if (tid < p.e) {
        for (uint s = 0u; s < S; ++s) {
            if (uint(s_picks[s]) == tid) cnt += 1u;
        }
    }
    const uint active = (cnt > 0u) ? 1u : 0u;
    const uint p_act_lane = simd_prefix_exclusive_sum(active);
    const uint p_cnt_lane = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) {
        sg_act[sgid] = ushort(p_act_lane + active);
        sg_cnt[sgid] = ushort(p_cnt_lane + cnt);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base_act = 0u;
    uint base_cnt = 0u;
    for (uint s = 0u; s < sgid; ++s) {
        base_act += uint(sg_act[s]);
        base_cnt += uint(sg_cnt[s]);
    }
    const uint g_idx = base_act + p_act_lane;
    uint cursor = base_cnt + p_cnt_lane;
    device uint* groups = (device uint*)(base_f + 2u * S);
    device uint* rk_list = (device uint*)(base_f + 3u * S);
    device uint* gcount = (device uint*)(base_f + 4u * S);
    if (tid + 1u == p.e) {
        gcount[0] = g_idx + active;
    }
    if (cnt > 0u) {
        groups[g_idx] = (tid & 0xFFFFu) | ((cursor & 0xFFu) << 16u) | ((cnt & 0xFFu) << 24u);
        for (uint s = 0u; s < S; ++s) {
            if (uint(s_picks[s]) == tid) {
                const uint r_tok = s / p.k;
                const uint k_idx = s % p.k;
                rk_list[cursor++] = (r_tok & 0xFFu) | ((k_idx & 0xFFu) << 8u);
            }
        }
    }
}

kernel void rlx_moe_route_topk_group_rows(
    device const float* part     [[buffer(0)]],
    device const uchar* bias_buf [[buffer(1)]],
    device uchar*       out_buf  [[buffer(2)]],
    constant MoeRouteMmParams& p [[buffer(3)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uchar s_picks[128];
    threadgroup ushort sg_act[8];
    threadgroup ushort sg_cnt[8];
    if (p.e == 0u || p.e > 256u || p.seq > 8u || p.k > 16u) return;
    device float* base_f = (device float*)(out_buf + p.out_off);
    const uint S = p.seq * p.k;
    if (sgid < p.seq) {
        const uint r = sgid;
        device const float* pr = part + (ulong)r * 1024u;
        device const float* bias = (device const float*)(bias_buf + p.bias_off);
        float sc[8];
        float ch[8];
        for (uint c = 0u; c < 8u; ++c) {
            const uint e = c * 32u + lane;
            if (e < p.e) {
                const float lg = pr[e] + pr[256u + e] + pr[512u + e] + pr[768u + e];
                const float sv = rlx_sigmoid(lg);
                sc[c] = sv;
                ch[c] = sv + bias[e];
            } else {
                sc[c] = 0.0f;
                ch[c] = -INFINITY;
            }
        }
        device float* out_idx = base_f + (ulong)r * p.k;
        device float* out_wts = base_f + (ulong)(p.seq + r) * p.k;
        float wbuf[16];
        float wsum = 0.0f;
        for (uint ki = 0u; ki < p.k; ++ki) {
            float bm = ch[0];
            uint bi = lane;
            for (uint c = 1u; c < 8u; ++c) {
                if (ch[c] > bm) { bm = ch[c]; bi = c * 32u + lane; }
            }
            const float mx = simd_max(bm);
            const uint win = simd_min((bm == mx) ? bi : 0xffffffffu);
            float w_lane = 0.0f;
            if ((win & 31u) == lane) {
                const uint wc = win >> 5u;
                w_lane = sc[wc];
                ch[wc] = -INFINITY;
            }
            const float win_sc = simd_sum(w_lane);
            if (lane == 0u) {
                out_idx[ki] = float(win);
                s_picks[r * p.k + ki] = uchar(win < p.e ? win : 255u);
                wbuf[ki] = win_sc;
                wsum += win_sc;
            }
        }
        if (lane == 0u) {
            const float denom = wsum + p.tiny;
            for (uint ki = 0u; ki < p.k; ++ki) {
                out_wts[ki] = (wbuf[ki] / denom) * p.route_scale;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt = 0u;
    if (tid < p.e) {
        for (uint s = 0u; s < S; ++s) {
            if (uint(s_picks[s]) == tid) cnt += 1u;
        }
    }
    const uint active = (cnt > 0u) ? 1u : 0u;
    const uint p_act_lane = simd_prefix_exclusive_sum(active);
    const uint p_cnt_lane = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) {
        sg_act[sgid] = ushort(p_act_lane + active);
        sg_cnt[sgid] = ushort(p_cnt_lane + cnt);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base_act = 0u;
    uint base_cnt = 0u;
    for (uint s = 0u; s < sgid; ++s) {
        base_act += uint(sg_act[s]);
        base_cnt += uint(sg_cnt[s]);
    }
    const uint g_idx = base_act + p_act_lane;
    uint cursor = base_cnt + p_cnt_lane;
    device uint* groups = (device uint*)(base_f + 2u * S);
    device uint* rk_list = (device uint*)(base_f + 3u * S);
    device uint* gcount = (device uint*)(base_f + 4u * S);
    if (tid + 1u == p.e) {
        gcount[0] = g_idx + active;
    }
    if (cnt > 0u) {
        groups[g_idx] = (tid & 0xFFFFu) | ((cursor & 0xFFu) << 16u) | ((cnt & 0xFFu) << 24u);
        for (uint s = 0u; s < S; ++s) {
            if (uint(s_picks[s]) == tid) {
                const uint r_tok = s / p.k;
                const uint k_idx = s % p.k;
                rk_list[cursor++] = (r_tok & 0xFFu) | ((k_idx & 0xFFu) << 8u);
            }
        }
    }
}

kernel void rlx_moe_w13_grouped_nvfp4(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* w_buf   [[buffer(1)]],
    device const uchar* idx_buf [[buffer(2)]],
    device const uchar* sc_buf  [[buffer(3)]],
    device const uchar* gc_buf  [[buffer(4)]],
    device const uchar* uc_buf  [[buffer(5)]],
    device uchar*       out_buf [[buffer(6)]],
    constant MoeW13DecodeParams& p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint  sgid  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint cg = tgpig.x * 4u + sgid;
    const uint g = tgpig.y;
    if (cg >= p.inter) return;
    const uint S = p.seq * p.topk;
    device const uint* base_u = (device const uint*)(idx_buf + p.idx_off);
    const uint ng = base_u[4u * S];
    if (g >= ng) return;
    const uint grp = base_u[2u * S + g];
    const uint e = grp & 0xFFFFu;
    const uint start = (grp >> 16u) & 0xFFu;
    const uint count = (grp >> 24u) & 0xFFu;
    if (count == 0u) return;

    device const uint* rk_list = base_u + 3u * S;
    device float* out = (device float*)(out_buf + p.out_off);
    if (e >= p.n_experts) {
        if (lane == 0u) {
            for (uint m = 0u; m < count; ++m) {
                const uint rk = rk_list[start + m];
                const uint slot = (rk & 0xFFu) * p.topk + ((rk >> 8u) & 0xFFu);
                out[(ulong)slot * p.inter + cg] = 0.0f;
            }
        }
        return;
    }

    const uint cu = cg + p.inter;
    const uint nblocks = p.k_dim / 64u;
    const ulong row_bytes = ulong(nblocks) * 36u;
    device const float* x_base = (device const float*)(x_buf + p.x_off);
    device const uchar* we = w_buf + p.w_off + ulong(e) * p.slab_bytes;
    const float sc = (p.has_scale != 0u) ? ((device const float*)(sc_buf + p.sc_off))[e] : 1.0f;
    const float gcv = ((device const float*)(gc_buf + p.gc_off))[0];
    const float ucv = ((device const float*)(uc_buf + p.uc_off))[0];
    const uint n_q = nblocks * 8u;

    for (uint base = 0u; base < count; base += 4u) {
        const uint mc = min(4u, count - base);
        const uint r0 = (mc > 0u) ? (rk_list[start + base + 0u] & 0xFFu) : 0u;
        const uint r1 = (mc > 1u) ? (rk_list[start + base + 1u] & 0xFFu) : 0u;
        const uint r2 = (mc > 2u) ? (rk_list[start + base + 2u] & 0xFFu) : 0u;
        const uint r3 = (mc > 3u) ? (rk_list[start + base + 3u] & 0xFFu) : 0u;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        for (uint q_idx = lane; q_idx < n_q; q_idx += 32u) {
            const uint s_idx = q_idx >> 1u;
            const uint ql = q_idx & 1u;
            const uint b = s_idx >> 2u;
            const uint sb = s_idx & 3u;
            const uint xb = s_idx * 16u + ql * 4u;
            const ulong blk_off = ulong(b) * 36u;

            device const uchar* blkg = we + ulong(cg) * row_bytes + blk_off;
            device const uchar* blku = we + ulong(cu) * row_bytes + blk_off;
            const float sg = rlx_ue4m3(uint(blkg[sb]));
            const float su = rlx_ue4m3(uint(blku[sb]));
            const uint qg = *(device const uint*)(blkg + 4u + sb * 8u + ql * 4u);
            const uint qu = *(device const uint*)(blku + 4u + sb * 8u + ql * 4u);
            const half2 wg0 = kRLX_FP4_PAIR_H[qg & 0xFFu];
            const half2 wg1 = kRLX_FP4_PAIR_H[(qg >> 8u) & 0xFFu];
            const half2 wg2 = kRLX_FP4_PAIR_H[(qg >> 16u) & 0xFFu];
            const half2 wg3 = kRLX_FP4_PAIR_H[(qg >> 24u) & 0xFFu];
            const half2 wu0 = kRLX_FP4_PAIR_H[qu & 0xFFu];
            const half2 wu1 = kRLX_FP4_PAIR_H[(qu >> 8u) & 0xFFu];
            const half2 wu2 = kRLX_FP4_PAIR_H[(qu >> 16u) & 0xFFu];
            const half2 wu3 = kRLX_FP4_PAIR_H[(qu >> 24u) & 0xFFu];

#define W13_TOK(IDX, RTOK, GG, UU) \
            if (mc > IDX) { \
                device const float* xm = x_base + (ulong)(RTOK) * p.k_dim + xb; \
                const float4 a0 = float4(((device const packed_float4*)xm)[0]); \
                const float4 a1 = float4(((device const packed_float4*)(xm + 8u))[0]); \
                const float2 xp0 = float2(a0.x, a1.x), xp1 = float2(a0.y, a1.y); \
                const float2 xp2 = float2(a0.z, a1.z), xp3 = float2(a0.w, a1.w); \
                float2 pg = fma(xp3, float2(wg3), fma(xp2, float2(wg2), fma(xp1, float2(wg1), xp0 * float2(wg0)))); \
                GG = fma(sg, pg.x + pg.y, GG); \
                float2 pu = fma(xp3, float2(wu3), fma(xp2, float2(wu2), fma(xp1, float2(wu1), xp0 * float2(wu0)))); \
                UU = fma(su, pu.x + pu.y, UU); \
            }
            W13_TOK(0u, r0, g0, u0);
            W13_TOK(1u, r1, g1, u1);
            W13_TOK(2u, r2, g2, u2);
            W13_TOK(3u, r3, g3, u3);
#undef W13_TOK
        }
#define W13_ST(IDX, GG, UU) if (mc > IDX) { \
            float sumg = simd_sum(GG), sumu = simd_sum(UU); \
            if (p.has_scale != 0u) { sumg *= sc; sumu *= sc; } \
            if (lane == 0u) { \
                const uint rk = rk_list[start + base + IDX]; \
                const uint slot = (rk & 0xFFu) * p.topk + ((rk >> 8u) & 0xFFu); \
                const float gcap = gcv * tanh(clamp(sumg / gcv, -15.0f, 15.0f)); \
                const float ucap = ucv * tanh(clamp(sumu / ucv, -15.0f, 15.0f)); \
                out[(ulong)slot * p.inter + cg] = (gcap * rlx_sigmoid(sumg)) * ucap; \
            } }
        W13_ST(0u, g0, u0); W13_ST(1u, g1, u1); W13_ST(2u, g2, u2); W13_ST(3u, g3, u3);
#undef W13_ST
    }
}

kernel void rlx_moe_w13_grouped_q8(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* w_buf   [[buffer(1)]],
    device const uchar* idx_buf [[buffer(2)]],
    device const uchar* sc_buf  [[buffer(3)]],
    device const uchar* gc_buf  [[buffer(4)]],
    device const uchar* uc_buf  [[buffer(5)]],
    device uchar*       out_buf [[buffer(6)]],
    constant MoeW13DecodeParams& p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint  sgid  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint cg = tgpig.x * 4u + sgid;
    const uint g = tgpig.y;
    if (cg >= p.inter) return;
    const uint S = p.seq * p.topk;
    device const uint* base_u = (device const uint*)(idx_buf + p.idx_off);
    const uint ng = base_u[4u * S];
    if (g >= ng) return;
    const uint grp = base_u[2u * S + g];
    const uint e = grp & 0xFFFFu;
    const uint start = (grp >> 16u) & 0xFFu;
    const uint count = (grp >> 24u) & 0xFFu;
    if (count == 0u) return;

    device const uint* rk_list = base_u + 3u * S;
    device float* out = (device float*)(out_buf + p.out_off);
    if (e >= p.n_experts) {
        if (lane == 0u) {
            for (uint m = 0u; m < count; ++m) {
                const uint rk = rk_list[start + m];
                const uint slot = (rk & 0xFFu) * p.topk + ((rk >> 8u) & 0xFFu);
                out[(ulong)slot * p.inter + cg] = 0.0f;
            }
        }
        return;
    }

    const uint cu = cg + p.inter;
    const uint nblocks = p.k_dim / 32u;
    const ulong row_bytes = ulong(nblocks) * 34u;
    device const float* x_base = (device const float*)(x_buf + p.x_off);
    device const uchar* we = w_buf + p.w_off + ulong(e) * p.slab_bytes;
    const float sc = (p.has_scale != 0u) ? ((device const float*)(sc_buf + p.sc_off))[e] : 1.0f;
    const float gcv = ((device const float*)(gc_buf + p.gc_off))[0];
    const float ucv = ((device const float*)(uc_buf + p.uc_off))[0];
    const uint ix = lane >> 2u;
    const uint il = lane & 3u;

    for (uint base = 0u; base < count; base += 4u) {
        const uint mc = min(4u, count - base);
        const uint r0 = (mc > 0u) ? (rk_list[start + base + 0u] & 0xFFu) : 0u;
        const uint r1 = (mc > 1u) ? (rk_list[start + base + 1u] & 0xFFu) : 0u;
        const uint r2 = (mc > 2u) ? (rk_list[start + base + 2u] & 0xFFu) : 0u;
        const uint r3 = (mc > 3u) ? (rk_list[start + base + 3u] & 0xFFu) : 0u;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        for (uint b = ix; b < nblocks; b += 8u) {
            const ulong boff = ulong(b) * 34u;
            device const uchar* blkg = we + ulong(cg) * row_bytes + boff;
            device const uchar* blku = we + ulong(cu) * row_bytes + boff;
            const float dg = float(as_type<half>(ushort(uint(blkg[0]) | (uint(blkg[1]) << 8u))));
            const float du = float(as_type<half>(ushort(uint(blku[0]) | (uint(blku[1]) << 8u))));
            device const packed_char4* qgp = (device const packed_char4*)(blkg + 2u + il * 8u);
            device const packed_char4* qup = (device const packed_char4*)(blku + 2u + il * 8u);
            const char4 cg0 = qgp[0], cg1 = qgp[1];
            const char4 cu0 = qup[0], cu1 = qup[1];
            const uint x_sub = b * 32u + il * 8u;

#define Q8_W13_TOK(IDX, RTOK, GG, UU) \
            if (mc > IDX) { \
                device const float* xb = x_base + (ulong)(RTOK) * p.k_dim + x_sub; \
                const float4 x0 = float4(((device const packed_float4*)xb)[0]); \
                const float4 x1 = float4(((device const packed_float4*)(xb + 4u))[0]); \
                float sg_acc = fma(float(cg0.w), x0.w, fma(float(cg0.z), x0.z, fma(float(cg0.y), x0.y, float(cg0.x) * x0.x))); \
                sg_acc = fma(float(cg1.w), x1.w, fma(float(cg1.z), x1.z, fma(float(cg1.y), x1.y, fma(float(cg1.x), x1.x, sg_acc)))); \
                GG = fma(sg_acc, dg, GG); \
                float su_acc = fma(float(cu0.w), x0.w, fma(float(cu0.z), x0.z, fma(float(cu0.y), x0.y, float(cu0.x) * x0.x))); \
                su_acc = fma(float(cu1.w), x1.w, fma(float(cu1.z), x1.z, fma(float(cu1.y), x1.y, fma(float(cu1.x), x1.x, su_acc)))); \
                UU = fma(su_acc, du, UU); \
            }
            Q8_W13_TOK(0u, r0, g0, u0);
            Q8_W13_TOK(1u, r1, g1, u1);
            Q8_W13_TOK(2u, r2, g2, u2);
            Q8_W13_TOK(3u, r3, g3, u3);
#undef Q8_W13_TOK
        }
#define Q8_W13_ST(IDX, GG, UU) if (mc > IDX) { \
            float sumg = simd_sum(GG), sumu = simd_sum(UU); \
            if (p.has_scale != 0u) { sumg *= sc; sumu *= sc; } \
            if (lane == 0u) { \
                const uint rk = rk_list[start + base + IDX]; \
                const uint slot = (rk & 0xFFu) * p.topk + ((rk >> 8u) & 0xFFu); \
                const float gcap = gcv * tanh(clamp(sumg / gcv, -15.0f, 15.0f)); \
                const float ucap = ucv * tanh(clamp(sumu / ucv, -15.0f, 15.0f)); \
                out[(ulong)slot * p.inter + cg] = (gcap * rlx_sigmoid(sumg)) * ucap; \
            } }
        Q8_W13_ST(0u, g0, u0); Q8_W13_ST(1u, g1, u1); Q8_W13_ST(2u, g2, u2); Q8_W13_ST(3u, g3, u3);
#undef Q8_W13_ST
    }
}

kernel void rlx_moe_w2_grouped_nvfp4(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* w_buf   [[buffer(1)]],
    device const uchar* idx_buf [[buffer(2)]],
    device const uchar* sc_buf  [[buffer(3)]],
    device float*       scr     [[buffer(4)]],
    constant MoeW2DecodeParams& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint  sgid  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint col_base = (tgpig.x * 4u + sgid) * 2u;
    const uint g = tgpig.y;
    if (col_base >= p.n_dim) return;
    const uint S = p.seq * p.topk;
    device const uint* base_u = (device const uint*)(idx_buf + p.idx_off);
    const uint ng = base_u[4u * S];
    if (g >= ng) return;
    const uint grp = base_u[2u * S + g];
    const uint e = grp & 0xFFFFu;
    const uint start = (grp >> 16u) & 0xFFu;
    const uint count = (grp >> 24u) & 0xFFu;
    if (count == 0u) return;

    device const uint* rk_list = base_u + 3u * S;
    if (e >= p.n_experts) {
        if (lane < 2u && (col_base + lane) < p.n_dim) {
            for (uint m = 0u; m < count; ++m) {
                const uint rk = rk_list[start + m];
                const uint slot = (rk & 0xFFu) * p.topk + ((rk >> 8u) & 0xFFu);
                scr[(ulong)slot * p.n_dim + col_base + lane] = 0.0f;
            }
        }
        return;
    }

    const bool has_c1 = (col_base + 1u) < p.n_dim;
    const uint nblocks = p.k_dim / 64u;
    const ulong row_bytes = ulong(nblocks) * 36u;
    device const float* x_base = (device const float*)(x_buf + p.x_off);
    device const uchar* we = w_buf + p.w_off + ulong(e) * p.slab_bytes;
    const float sc = (p.has_scale != 0u) ? ((device const float*)(sc_buf + p.sc_off))[e] : 1.0f;
    const uint n_q = nblocks * 8u;

    for (uint base = 0u; base < count; base += 4u) {
        const uint mc = min(4u, count - base);
#define GET_SLOT(M) ((mc > (M)) ? ((rk_list[start + base + (M)] & 0xFFu) * p.topk + ((rk_list[start + base + (M)] >> 8u) & 0xFFu)) : 0u)
        const uint s0 = GET_SLOT(0u), s1 = GET_SLOT(1u), s2 = GET_SLOT(2u), s3 = GET_SLOT(3u);
#undef GET_SLOT
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

        for (uint q_idx = lane; q_idx < n_q; q_idx += 32u) {
            const uint s_idx = q_idx >> 1u;
            const uint ql = q_idx & 1u;
            const uint b = s_idx >> 2u;
            const uint sb = s_idx & 3u;
            const uint xb = s_idx * 16u + ql * 4u;
            const ulong blk_off = ulong(b) * 36u;

            device const uchar* blk0 = we + ulong(col_base) * row_bytes + blk_off;
            const float sc0 = rlx_ue4m3(uint(blk0[sb]));
            const uint q0 = *(device const uint*)(blk0 + 4u + sb * 8u + ql * 4u);
            const half2 w00 = kRLX_FP4_PAIR_H[q0 & 0xFFu];
            const half2 w01 = kRLX_FP4_PAIR_H[(q0 >> 8u) & 0xFFu];
            const half2 w02 = kRLX_FP4_PAIR_H[(q0 >> 16u) & 0xFFu];
            const half2 w03 = kRLX_FP4_PAIR_H[(q0 >> 24u) & 0xFFu];

            float sc1 = 0.0f;
            half2 w10 = 0, w11 = 0, w12 = 0, w13 = 0;
            if (has_c1) {
                device const uchar* blk1 = we + ulong(col_base + 1u) * row_bytes + blk_off;
                sc1 = rlx_ue4m3(uint(blk1[sb]));
                const uint q1 = *(device const uint*)(blk1 + 4u + sb * 8u + ql * 4u);
                w10 = kRLX_FP4_PAIR_H[q1 & 0xFFu];
                w11 = kRLX_FP4_PAIR_H[(q1 >> 8u) & 0xFFu];
                w12 = kRLX_FP4_PAIR_H[(q1 >> 16u) & 0xFFu];
                w13 = kRLX_FP4_PAIR_H[(q1 >> 24u) & 0xFFu];
            }

#define W2_TOK(IDX, SLOT, A0, A1) \
            if (mc > IDX) { \
                device const float* xm = x_base + (ulong)(SLOT) * p.k_dim + xb; \
                const float4 v0 = float4(((device const packed_float4*)xm)[0]); \
                const float4 v1 = float4(((device const packed_float4*)(xm + 8u))[0]); \
                const float2 xp0 = float2(v0.x, v1.x), xp1 = float2(v0.y, v1.y); \
                const float2 xp2 = float2(v0.z, v1.z), xp3 = float2(v0.w, v1.w); \
                float2 p0 = fma(xp3, float2(w03), fma(xp2, float2(w02), fma(xp1, float2(w01), xp0 * float2(w00)))); \
                A0 = fma(sc0, p0.x + p0.y, A0); \
                if (has_c1) { \
                    float2 p1 = fma(xp3, float2(w13), fma(xp2, float2(w12), fma(xp1, float2(w11), xp0 * float2(w10)))); \
                    A1 = fma(sc1, p1.x + p1.y, A1); \
                } \
            }
            W2_TOK(0u, s0, a0_0, a1_0);
            W2_TOK(1u, s1, a0_1, a1_1);
            W2_TOK(2u, s2, a0_2, a1_2);
            W2_TOK(3u, s3, a0_3, a1_3);
#undef W2_TOK
        }

#define W2_STORE(IDX, SLOT, A0, A1) \
        if (mc > IDX) { \
            float sum0 = simd_sum(A0); \
            float sum1 = has_c1 ? simd_sum(A1) : 0.0f; \
            if (p.has_scale != 0u) { sum0 *= sc; sum1 *= sc; } \
            if (lane == 0u) { \
                scr[(ulong)(SLOT) * p.n_dim + col_base] = sum0; \
                if (has_c1) scr[(ulong)(SLOT) * p.n_dim + col_base + 1u] = sum1; \
            } \
        }
        W2_STORE(0u, s0, a0_0, a1_0);
        W2_STORE(1u, s1, a0_1, a1_1);
        W2_STORE(2u, s2, a0_2, a1_2);
        W2_STORE(3u, s3, a0_3, a1_3);
#undef W2_STORE
    }
}

kernel void rlx_moe_w2_grouped_q8(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* w_buf   [[buffer(1)]],
    device const uchar* idx_buf [[buffer(2)]],
    device const uchar* sc_buf  [[buffer(3)]],
    device float*       scr     [[buffer(4)]],
    constant MoeW2DecodeParams& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint  sgid  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint col_base = (tgpig.x * 4u + sgid) * 2u;
    const uint g = tgpig.y;
    if (col_base >= p.n_dim) return;
    const uint S = p.seq * p.topk;
    device const uint* base_u = (device const uint*)(idx_buf + p.idx_off);
    const uint ng = base_u[4u * S];
    if (g >= ng) return;
    const uint grp = base_u[2u * S + g];
    const uint e = grp & 0xFFFFu;
    const uint start = (grp >> 16u) & 0xFFu;
    const uint count = (grp >> 24u) & 0xFFu;
    if (count == 0u) return;

    device const uint* rk_list = base_u + 3u * S;
    if (e >= p.n_experts) {
        if (lane < 2u && (col_base + lane) < p.n_dim) {
            for (uint m = 0u; m < count; ++m) {
                const uint rk = rk_list[start + m];
                const uint slot = (rk & 0xFFu) * p.topk + ((rk >> 8u) & 0xFFu);
                scr[(ulong)slot * p.n_dim + col_base + lane] = 0.0f;
            }
        }
        return;
    }

    const bool has_c1 = (col_base + 1u) < p.n_dim;
    const uint nblocks = p.k_dim / 32u;
    const ulong row_bytes = ulong(nblocks) * 34u;
    device const float* x_base = (device const float*)(x_buf + p.x_off);
    device const uchar* we = w_buf + p.w_off + ulong(e) * p.slab_bytes;
    const float sc = (p.has_scale != 0u) ? ((device const float*)(sc_buf + p.sc_off))[e] : 1.0f;
    const uint ix = lane >> 2u;
    const uint il = lane & 3u;

    for (uint base = 0u; base < count; base += 4u) {
        const uint mc = min(4u, count - base);
#define GET_SLOT(M) ((mc > (M)) ? ((rk_list[start + base + (M)] & 0xFFu) * p.topk + ((rk_list[start + base + (M)] >> 8u) & 0xFFu)) : 0u)
        const uint s0 = GET_SLOT(0u), s1 = GET_SLOT(1u), s2 = GET_SLOT(2u), s3 = GET_SLOT(3u);
#undef GET_SLOT
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

        for (uint b = ix; b < nblocks; b += 8u) {
            const ulong boff = ulong(b) * 34u;
            device const uchar* blk0 = we + ulong(col_base) * row_bytes + boff;
            const float d0 = float(as_type<half>(ushort(uint(blk0[0]) | (uint(blk0[1]) << 8u))));
            device const packed_char4* qp0 = (device const packed_char4*)(blk0 + 2u + il * 8u);
            const char4 c0_0 = qp0[0], c0_1 = qp0[1];

            float d1 = 0.0f;
            char4 c1_0 = char4(0), c1_1 = char4(0);
            if (has_c1) {
                device const uchar* blk1 = we + ulong(col_base + 1u) * row_bytes + boff;
                d1 = float(as_type<half>(ushort(uint(blk1[0]) | (uint(blk1[1]) << 8u))));
                device const packed_char4* qp1 = (device const packed_char4*)(blk1 + 2u + il * 8u);
                c1_0 = qp1[0]; c1_1 = qp1[1];
            }
            const uint x_sub = b * 32u + il * 8u;

#define Q8_W2_TOK(IDX, SLOT, A0, A1) \
            if (mc > IDX) { \
                device const float* xb = x_base + (ulong)(SLOT) * p.k_dim + x_sub; \
                const float4 x0 = float4(((device const packed_float4*)xb)[0]); \
                const float4 x1 = float4(((device const packed_float4*)(xb + 4u))[0]); \
                float s_0 = fma(float(c0_0.w), x0.w, fma(float(c0_0.z), x0.z, fma(float(c0_0.y), x0.y, float(c0_0.x) * x0.x))); \
                s_0 = fma(float(c0_1.w), x1.w, fma(float(c0_1.z), x1.z, fma(float(c0_1.y), x1.y, fma(float(c0_1.x), x1.x, s_0)))); \
                A0 = fma(s_0, d0, A0); \
                if (has_c1) { \
                    float s_1 = fma(float(c1_0.w), x0.w, fma(float(c1_0.z), x0.z, fma(float(c1_0.y), x0.y, float(c1_0.x) * x0.x))); \
                    s_1 = fma(float(c1_1.w), x1.w, fma(float(c1_1.z), x1.z, fma(float(c1_1.y), x1.y, fma(float(c1_1.x), x1.x, s_1)))); \
                    A1 = fma(s_1, d1, A1); \
                } \
            }
            Q8_W2_TOK(0u, s0, a0_0, a1_0);
            Q8_W2_TOK(1u, s1, a0_1, a1_1);
            Q8_W2_TOK(2u, s2, a0_2, a1_2);
            Q8_W2_TOK(3u, s3, a0_3, a1_3);
#undef Q8_W2_TOK
        }

#define Q8_W2_STORE(IDX, SLOT, A0, A1) \
        if (mc > IDX) { \
            float sum0 = simd_sum(A0); \
            float sum1 = has_c1 ? simd_sum(A1) : 0.0f; \
            if (p.has_scale != 0u) { sum0 *= sc; sum1 *= sc; } \
            if (lane == 0u) { \
                scr[(ulong)(SLOT) * p.n_dim + col_base] = sum0; \
                if (has_c1) scr[(ulong)(SLOT) * p.n_dim + col_base + 1u] = sum1; \
            } \
        }
        Q8_W2_STORE(0u, s0, a0_0, a1_0);
        Q8_W2_STORE(1u, s1, a0_1, a1_1);
        Q8_W2_STORE(2u, s2, a0_2, a1_2);
        Q8_W2_STORE(3u, s3, a0_3, a1_3);
#undef Q8_W2_STORE
    }
}

kernel void rlx_moe_sum(
    device const float* scr     [[buffer(0)]],
    device const uchar* wts_buf [[buffer(1)]],
    device uchar*       out_buf [[buffer(2)]],
    constant MoeW2DecodeParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint s = gid.y;
    if (c >= p.n_dim || s >= p.seq) return;
    device const float* wts = (device const float*)(wts_buf + p.wts_off) + (ulong)s * p.topk;
    device float* out = (device float*)(out_buf + p.out_off);
    float acc = 0.0f;
    for (uint t = 0u; t < p.topk; ++t) {
        const float term = scr[((ulong)s * p.topk + t) * p.n_dim + c] * wts[t];
        acc = (t == 0u) ? term : acc + term;
    }
    out[(ulong)s * p.n_dim + c] = acc;
}


struct GqaBlockAttnParams {
    ulong q_off;
    ulong pk_off;
    ulong bk_off;
    ulong pv_off;
    ulong bv_off;
    ulong m_off;
    ulong out_off;
    uint batch;
    uint sq;
    uint total;
    uint past_s;
    uint blk_s;
    uint nh;
    uint nkv;
    uint hd;
    uint mask_b_stride;
    float scale;
    uint bias_mode;
    uint bias_h_stride;
    uint bias_q_stride;
    uint split_k;
    uint q_tile_sz;
    uint n_q_tiles;
};

kernel void rlx_gqa_block_attn(
    device const uchar* q_buf   [[buffer(0)]],
    device const uchar* pk_buf  [[buffer(1)]],
    device const uchar* bk_buf  [[buffer(2)]],
    device const uchar* pv_buf  [[buffer(3)]],
    device const uchar* bv_buf  [[buffer(4)]],
    device const uchar* m_buf   [[buffer(5)]],
    device uchar*       out_buf [[buffer(6)]],
    constant GqaBlockAttnParams& p [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint b_sq = p.batch * p.sq;
    const uint row = tg / p.nh;
    if (row >= b_sq) return;
    const uint hi = tg - row * p.nh;
    const uint b = row / p.sq;
    const uint q_row = row - b * p.sq;
    const uint group = p.nh / p.nkv;
    const uint kvh = hi / group;

    device const float* qr = (device const float*)(q_buf + p.q_off) + ((ulong)row * p.nh + hi) * p.hd;
    device const float* pk_b = (device const float*)(pk_buf + p.pk_off) + (ulong)b * p.past_s * p.nkv * p.hd;
    device const float* bk_b = (device const float*)(bk_buf + p.bk_off) + (ulong)b * p.blk_s * p.nkv * p.hd;
    device const float* pv_b = (device const float*)(pv_buf + p.pv_off) + (ulong)b * p.past_s * p.nkv * p.hd;
    device const float* bv_b = (device const float*)(bv_buf + p.bv_off) + (ulong)b * p.blk_s * p.nkv * p.hd;
    device const float* mr = (device const float*)(m_buf + p.m_off)
        + (ulong)b * p.mask_b_stride
        + ((p.bias_mode != 0u) ? ((ulong)hi * p.bias_h_stride + (ulong)q_row * p.bias_q_stride) : 0ul);
    device float* out_r = (device float*)(out_buf + p.out_off) + ((ulong)row * p.nh + hi) * p.hd;

    float q_reg[8];
    float acc[8];
    for (uint j = 0u, d = lane; d < p.hd; ++j, d += 32u) {
        q_reg[j] = qr[d];
        acc[j] = 0.0f;
    }

    float m_s = -INFINITY;
    float l_s = 0.0f;
    const uint kv_stride = p.nkv * p.hd;
    const ulong kv_h_off = (ulong)kvh * p.hd;

    for (uint k = sgid; k < p.total; k += 4u) {
        float b_val = 0.0f;
        if (p.bias_mode == 0u) {
            if (mr[k] < 0.5f) continue;
        } else {
            b_val = mr[k];
            if (b_val <= -1.0e8f) continue;
        }
        device const float* kr;
        device const float* vr;
        if (k < p.past_s) {
            const ulong off = (ulong)k * kv_stride + kv_h_off;
            kr = pk_b + off;
            vr = pv_b + off;
        } else {
            const ulong off = (ulong)(k - p.past_s) * kv_stride + kv_h_off;
            kr = bk_b + off;
            vr = bv_b + off;
        }
        float dot = 0.0f;
        for (uint j = 0u, d = lane; d < p.hd; ++j, d += 32u) {
            dot = fma(q_reg[j], kr[d], dot);
        }
        const float score = simd_sum(dot) * p.scale + b_val;
        const float m_new = max(m_s, score);
        const float alpha = (m_s == -INFINITY) ? 0.0f : exp(m_s - m_new);
        const float beta = exp(score - m_new);
        l_s = l_s * alpha + beta;
        m_s = m_new;
        for (uint j = 0u, d = lane; d < p.hd; ++j, d += 32u) {
            acc[j] = acc[j] * alpha + beta * vr[d];
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4][256];
    if (lane == 0u) {
        sg_m[sgid] = m_s;
        sg_l[sgid] = l_s;
    }
    for (uint j = 0u, d = lane; d < p.hd; ++j, d += 32u) {
        sg_acc[sgid][d] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float m_all = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        if (m_all == -INFINITY) {
            for (uint d = lane; d < p.hd; d += 32u) {
                out_r[d] = 0.0f;
            }
            return;
        }
        const float w0 = (sg_m[0] == -INFINITY) ? 0.0f : exp(sg_m[0] - m_all);
        const float w1 = (sg_m[1] == -INFINITY) ? 0.0f : exp(sg_m[1] - m_all);
        const float w2 = (sg_m[2] == -INFINITY) ? 0.0f : exp(sg_m[2] - m_all);
        const float w3 = (sg_m[3] == -INFINITY) ? 0.0f : exp(sg_m[3] - m_all);
        const float l_all = sg_l[0] * w0 + sg_l[1] * w1 + sg_l[2] * w2 + sg_l[3] * w3;
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (uint d = lane; d < p.hd; d += 32u) {
            const float v = sg_acc[0][d] * w0 + sg_acc[1][d] * w1 + sg_acc[2][d] * w2 + sg_acc[3][d] * w3;
            out_r[d] = v * inv_l;
        }
    }
}

// GQA-tiled split-K Pass 1: Grid = (split_k, nkv * n_q_tiles, batch), Threads = (256, 1, 1).
// TG shared memory = 8 * 256 * 4 * 2 = 16,384 bytes (<= 32 KiB, Apple8-safe).
kernel void rlx_gqa_block_attn_splitk(
    device const uchar* q_buf   [[buffer(0)]],
    device const uchar* pk_buf  [[buffer(1)]],
    device const uchar* bk_buf  [[buffer(2)]],
    device const uchar* pv_buf  [[buffer(3)]],
    device const uchar* bv_buf  [[buffer(4)]],
    device const uchar* m_buf   [[buffer(5)]],
    device float*       scr     [[buffer(6)]],
    constant GqaBlockAttnParams& p [[buffer(7)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup float k_sh[8u * 256u];
    threadgroup float v_sh[8u * 256u];
    threadgroup uint  tg_any;

    const uint sp = tgid.x;
    const uint kvh = tgid.y / p.n_q_tiles;
    const uint qt = tgid.y - kvh * p.n_q_tiles;
    const uint b = tgid.z;
    if (sp >= p.split_k || kvh >= p.nkv || b >= p.batch) return;

    const uint tid = tpitg.x;
    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint group = p.nh / p.nkv;
    const uint q_per_sg = (p.hd <= 128u) ? 4u : 2u;
    const uint n_elems = (p.hd <= 128u) ? 4u : 8u;
    const uint d_shift = (p.hd == 256u) ? 8u : 7u;
    const uint d_mask = p.hd - 1u;

    device const float* q_b = (device const float*)(q_buf + p.q_off) + (ulong)b * p.sq * p.nh * p.hd;
    device const float* pk_b = (device const float*)(pk_buf + p.pk_off) + (ulong)b * p.past_s * p.nkv * p.hd;
    device const float* bk_b = (device const float*)(bk_buf + p.bk_off) + (ulong)b * p.blk_s * p.nkv * p.hd;
    device const float* pv_b = (device const float*)(pv_buf + p.pv_off) + (ulong)b * p.past_s * p.nkv * p.hd;
    device const float* bv_b = (device const float*)(bv_buf + p.bv_off) + (ulong)b * p.blk_s * p.nkv * p.hd;
    device const float* m_b = (device const float*)(m_buf + p.m_off) + (ulong)b * p.mask_b_stride;

    float q_reg[4][8];
    float acc[4][8];
    float m_s[4];
    float l_s[4];
    bool  active[4];
    uint  q_row[4];
    uint  q_hi[4];
    device const float* br[4];

    for (uint qi = 0u; qi < q_per_sg; ++qi) {
        const uint lq = qt * p.q_tile_sz + sgid * q_per_sg + qi;
        active[qi] = (lq < p.sq * group);
        m_s[qi] = -INFINITY;
        l_s[qi] = 0.0f;
        if (active[qi]) {
            const uint qr_idx = lq / group;
            const uint hi = kvh * group + (lq - qr_idx * group);
            q_row[qi] = qr_idx;
            q_hi[qi] = hi;
            device const float* qp = q_b + ((ulong)qr_idx * p.nh + hi) * p.hd;
            for (uint j = 0u; j < n_elems; ++j) {
                q_reg[qi][j] = qp[lane + j * 32u];
                acc[qi][j] = 0.0f;
            }
            if (p.bias_mode != 0u) {
                br[qi] = m_b + (ulong)hi * p.bias_h_stride + (ulong)qr_idx * p.bias_q_stride;
            }
        }
    }

    const uint chunk = (p.total + p.split_k - 1u) / p.split_k;
    const uint k_start = sp * chunk;
    const uint k_end = min(p.total, k_start + chunk);
    const uint kv_stride = p.nkv * p.hd;
    const ulong kv_h_off = (ulong)kvh * p.hd;

    for (uint k_base = k_start; k_base < k_end; k_base += 8u) {
        const uint tile_len = min(8u, k_end - k_base);
        if (p.bias_mode == 0u) {
            if (tid == 0u) {
                uint any = 0u;
                for (uint bk = 0u; bk < tile_len; ++bk) {
                    if (m_b[k_base + bk] >= 0.5f) {
                        any = 1u;
                        break;
                    }
                }
                tg_any = any;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_any == 0u) continue;
        }

        const uint load_elems = tile_len * p.hd;
        for (uint idx = tid; idx < load_elems; idx += 256u) {
            const uint bk = idx >> d_shift;
            const uint d = idx & d_mask;
            const uint k = k_base + bk;
            device const float* kp;
            device const float* vp;
            if (k < p.past_s) {
                const ulong off = (ulong)k * kv_stride + kv_h_off + d;
                kp = pk_b + off;
                vp = pv_b + off;
            } else {
                const ulong off = (ulong)(k - p.past_s) * kv_stride + kv_h_off + d;
                kp = bk_b + off;
                vp = bv_b + off;
            }
            k_sh[idx] = *kp;
            v_sh[idx] = *vp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint bk = 0u; bk < tile_len; ++bk) {
            const uint k = k_base + bk;
            if (p.bias_mode == 0u && m_b[k] < 0.5f) continue;
            float kv_val[8];
            float vv_val[8];
            const uint row_base = bk * p.hd;
            for (uint j = 0u; j < n_elems; ++j) {
                const uint d = lane + j * 32u;
                kv_val[j] = k_sh[row_base + d];
                vv_val[j] = v_sh[row_base + d];
            }
            for (uint qi = 0u; qi < q_per_sg; ++qi) {
                if (!active[qi]) continue;
                float b_val = 0.0f;
                if (p.bias_mode != 0u) {
                    b_val = br[qi][k];
                    if (b_val <= -1.0e8f) continue;
                }
                float dot = 0.0f;
                for (uint j = 0u; j < n_elems; ++j) {
                    dot = fma(q_reg[qi][j], kv_val[j], dot);
                }
                const float score = simd_sum(dot) * p.scale + b_val;
                const float m_new = max(m_s[qi], score);
                const float alpha = (m_s[qi] == -INFINITY) ? 0.0f : exp(m_s[qi] - m_new);
                const float beta = exp(score - m_new);
                l_s[qi] = l_s[qi] * alpha + beta;
                m_s[qi] = m_new;
                for (uint j = 0u; j < n_elems; ++j) {
                    acc[qi][j] = acc[qi][j] * alpha + beta * vv_val[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint scr_stride = p.hd + 2u;
    for (uint qi = 0u; qi < q_per_sg; ++qi) {
        if (!active[qi]) continue;
        const ulong row_slot = ((ulong)sp * p.batch * p.sq + (ulong)b * p.sq + q_row[qi]) * p.nh + q_hi[qi];
        device float* dst = scr + row_slot * scr_stride;
        if (lane == 0u) {
            dst[0] = m_s[qi];
            dst[1] = l_s[qi];
        }
        for (uint j = 0u; j < n_elems; ++j) {
            dst[2u + lane + j * 32u] = acc[qi][j];
        }
    }
}

// Zero-spill float4 GQA-tiled split-K Pass 1 for hd=128:
// Grid = (split_k, nkv * n_q_tiles, batch), Threads = (256, 1, 1) -> 8 SGs (1 query per SG, q_tile_sz=8).
// TG shared memory = 8 * 32 * 16 * 2 = 8,192 bytes; 8 float registers/thread (zero stack spill).
kernel void rlx_gqa_block_attn_splitk_d128(
    device const uchar* q_buf   [[buffer(0)]],
    device const uchar* pk_buf  [[buffer(1)]],
    device const uchar* bk_buf  [[buffer(2)]],
    device const uchar* pv_buf  [[buffer(3)]],
    device const uchar* bv_buf  [[buffer(4)]],
    device const uchar* m_buf   [[buffer(5)]],
    device float*       scr     [[buffer(6)]],
    constant GqaBlockAttnParams& p [[buffer(7)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup float4 k_sh[8u * 32u];
    threadgroup float4 v_sh[8u * 32u];
    threadgroup uint   tg_any;

    const uint sp = tgid.x;
    const uint kvh = tgid.y / p.n_q_tiles;
    const uint qt = tgid.y - kvh * p.n_q_tiles;
    const uint b = tgid.z;
    if (sp >= p.split_k || kvh >= p.nkv || b >= p.batch) return;

    const uint tid = tpitg.x;
    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint group = p.nh / p.nkv;
    const uint lq = qt * p.q_tile_sz + sgid;
    const bool active = (lq < p.sq * group);

    device const float* q_b = (device const float*)(q_buf + p.q_off) + (ulong)b * p.sq * p.nh * 128ul;
    device const float* pk_b = (device const float*)(pk_buf + p.pk_off) + (ulong)b * p.past_s * p.nkv * 128ul;
    device const float* bk_b = (device const float*)(bk_buf + p.bk_off) + (ulong)b * p.blk_s * p.nkv * 128ul;
    device const float* pv_b = (device const float*)(pv_buf + p.pv_off) + (ulong)b * p.past_s * p.nkv * 128ul;
    device const float* bv_b = (device const float*)(bv_buf + p.bv_off) + (ulong)b * p.blk_s * p.nkv * 128ul;
    device const float* m_b = (device const float*)(m_buf + p.m_off) + (ulong)b * p.mask_b_stride;

    float4 q_reg = float4(0.0f);
    float4 acc = float4(0.0f);
    float m_s = -INFINITY;
    float l_s = 0.0f;
    uint qr_idx = 0u;
    uint q_hi = 0u;
    device const float* br = nullptr;

    if (active) {
        qr_idx = lq / group;
        q_hi = kvh * group + (lq - qr_idx * group);
        q_reg = *(device const float4*)(q_b + ((ulong)qr_idx * p.nh + q_hi) * 128ul + (ulong)lane * 4ul);
        if (p.bias_mode != 0u) {
            br = m_b + (ulong)q_hi * p.bias_h_stride + (ulong)qr_idx * p.bias_q_stride;
        }
    }

    const uint chunk = (p.total + p.split_k - 1u) / p.split_k;
    const uint k_start = sp * chunk;
    const uint k_end = min(p.total, k_start + chunk);
    const uint kv_stride = p.nkv * 128u;
    const ulong kv_h_off = (ulong)kvh * 128ul;
    const uint bk_load = tid >> 5u;
    const uint vd4 = (tid & 31u) * 4u;

    for (uint k_base = k_start; k_base < k_end; k_base += 8u) {
        const uint tile_len = min(8u, k_end - k_base);
        if (p.bias_mode == 0u) {
            if (tid == 0u) {
                uint any = 0u;
                for (uint bk = 0u; bk < tile_len; ++bk) {
                    if (m_b[k_base + bk] >= 0.5f) {
                        any = 1u;
                        break;
                    }
                }
                tg_any = any;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_any == 0u) continue;
        }

        if (bk_load < tile_len) {
            const uint k = k_base + bk_load;
            device const float* kp;
            device const float* vp;
            if (k < p.past_s) {
                const ulong off = (ulong)k * kv_stride + kv_h_off + vd4;
                kp = pk_b + off;
                vp = pv_b + off;
            } else {
                const ulong off = (ulong)(k - p.past_s) * kv_stride + kv_h_off + vd4;
                kp = bk_b + off;
                vp = bv_b + off;
            }
            k_sh[tid] = *(device const float4*)kp;
            v_sh[tid] = *(device const float4*)vp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint bk = 0u; bk < tile_len; ++bk) {
                const uint k = k_base + bk;
                float b_val = 0.0f;
                if (p.bias_mode == 0u) {
                    if (m_b[k] < 0.5f) continue;
                } else {
                    b_val = br[k];
                    if (b_val <= -1.0e8f) continue;
                }
                const float4 kv = k_sh[bk * 32u + lane];
                const float4 vv = v_sh[bk * 32u + lane];
                const float score = simd_sum(dot(q_reg, kv)) * p.scale + b_val;
                const float m_new = max(m_s, score);
                const float alpha = (m_s == -INFINITY) ? 0.0f : exp(m_s - m_new);
                const float beta = exp(score - m_new);
                l_s = l_s * alpha + beta;
                m_s = m_new;
                acc = fma(beta, vv, acc * alpha);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        const ulong row_slot = ((ulong)sp * p.batch * p.sq + (ulong)b * p.sq + qr_idx) * p.nh + q_hi;
        device float* dst = scr + row_slot * 130ul;
        if (lane == 0u) {
            dst[0] = m_s;
            dst[1] = l_s;
        }
        const uint d0 = 2u + lane * 4u;
        dst[d0] = acc.x;
        dst[d0 + 1u] = acc.y;
        dst[d0 + 2u] = acc.z;
        dst[d0 + 3u] = acc.w;
    }
}

// GQA-tiled split-K Pass 2: Grid = (batch * sq * nh, 1, 1), Threads = (32, 1, 1).
kernel void rlx_gqa_block_attn_combine(
    device const float* scr     [[buffer(0)]],
    device uchar*       out_buf [[buffer(1)]],
    constant GqaBlockAttnParams& p [[buffer(2)]],
    uint  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint total_rows = p.batch * p.sq * p.nh;
    if (tg >= total_rows) return;
    const uint scr_stride = p.hd + 2u;
    const uint row_stride = total_rows;
    device float* out_r = (device float*)(out_buf + p.out_off) + (ulong)tg * p.hd;

    float m_all = -INFINITY;
    for (uint sp = 0u; sp < p.split_k; ++sp) {
        const ulong row_slot = (ulong)sp * row_stride + tg;
        m_all = max(m_all, scr[row_slot * scr_stride]);
    }
    if (m_all == -INFINITY) {
        for (uint d = lane; d < p.hd; d += 32u) {
            out_r[d] = 0.0f;
        }
        return;
    }

    const uint n_elems = (p.hd <= 128u) ? 4u : 8u;
    float acc[8];
    for (uint j = 0u; j < n_elems; ++j) acc[j] = 0.0f;
    float l_all = 0.0f;

    for (uint sp = 0u; sp < p.split_k; ++sp) {
        const ulong row_slot = (ulong)sp * row_stride + tg;
        device const float* src = scr + row_slot * scr_stride;
        const float m_sp = src[0];
        if (m_sp == -INFINITY) continue;
        const float w = exp(m_sp - m_all);
        l_all += src[1] * w;
        for (uint j = 0u; j < n_elems; ++j) {
            acc[j] += src[2u + uint(lane) + j * 32u] * w;
        }
    }

    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    for (uint j = 0u; j < n_elems; ++j) {
        out_r[uint(lane) + j * 32u] = acc[j] * inv_l;
    }
}

struct DynConvParams {
    ulong x_off;
    ulong d_off;
    ulong b_off;
    ulong out_off;
    uint b_dim;
    uint s;
    uint h;
    uint k;
    uint ng;
    uint gsz;
    uint side;
    uint _pad;
};

kernel void rlx_dyn_conv(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* d_buf   [[buffer(1)]],
    device const uchar* b_buf   [[buffer(2)]],
    device uchar*       out_buf [[buffer(3)]],
    constant DynConvParams& p   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint ci = gid.x;
    const uint row = gid.y;
    const uint rows = p.b_dim * p.s;
    if (ci >= p.h || row >= rows) return;

    device const float* xr = (device const float*)(x_buf + p.x_off);
    device const float* dr = (device const float*)(d_buf + p.d_off);
    device const float* br = (device const float*)(b_buf + p.b_off);
    device float* out_r = (device float*)(out_buf + p.out_off);

    const uint si = row % p.s;
    const uint gi = ci / p.gsz;
    const uint taps_lim = min(p.k, si + 1u);
    const ulong d_row = ((ulong)row * 2u * p.k + p.side * p.k) * p.ng + gi;
    const ulong b_base = (ulong)(p.side * p.k) * p.h + ci;
    float sum = 0.0f;
    for (uint tap = 0u; tap < taps_lim; ++tap) {
        const float w = br[b_base + (ulong)tap * p.h] + dr[d_row + (ulong)tap * p.ng];
        sum = fma(w, xr[(ulong)(row - tap) * p.h + ci], sum);
    }
    out_r[(ulong)row * p.h + ci] = sum;
}

struct Bf16BsaParams {
    ulong x_off;
    ulong w_off;
    ulong br_off;
    ulong wb_off;
    ulong out_off;
    uint rank;
    uint n;
    float inv_cap;
    float cap;
    uint n_tg;
    uint _pad;
};

kernel void rlx_bf16_bias_softcap_argmax_p1(
    device const uchar* x_buf   [[buffer(0)]],
    device const uchar* w_buf   [[buffer(1)]],
    device const uchar* br_buf  [[buffer(2)]],
    device const uchar* wb_buf  [[buffer(3)]],
    device uchar*       scr     [[buffer(4)]],
    constant Bf16BsaParams& p   [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg >= p.n_tg) return;
    threadgroup float s_x[2048];
    device const float* x_in = (device const float*)(x_buf + p.x_off);
    for (uint k = tid; k < p.rank; k += 256u) {
        s_x[k] = x_in[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* br = (device const float*)(br_buf + p.br_off);
    device const float* wb = (device const float*)(wb_buf + p.wb_off);
    const uint rank4 = p.rank >> 2u;
    const uint row_stride = p.n_tg * 8u;
    const bool w8_aligned = (p.w_off & 7ul) == 0ul && ((p.rank & 3u) == 0u);

    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = tg * 8u + sgid; i < p.n; i += row_stride) {
        device const ushort* wr = (device const ushort*)(w_buf + p.w_off) + (ulong)i * p.rank;
        float acc = 0.0f;
        if (w8_aligned && ((ulong)wr & 7ul) == 0ul) {
            device const uint2* w2 = (device const uint2*)wr;
            for (uint c4 = lane; c4 < rank4; c4 += 32u) {
                const uint2 u = w2[c4];
                const uint c = c4 * 4u;
                const float4 xv = float4(s_x[c], s_x[c + 1u], s_x[c + 2u], s_x[c + 3u]);
                const float4 wv = float4(
                    as_type<float>(u.x << 16u),
                    as_type<float>(u.x & 0xFFFF0000u),
                    as_type<float>(u.y << 16u),
                    as_type<float>(u.y & 0xFFFF0000u)
                );
                acc += (xv.x * wv.x + xv.y * wv.y) + (xv.z * wv.z + xv.w * wv.w);
            }
        } else {
            for (uint c4 = lane; c4 < rank4; c4 += 32u) {
                const uint c = c4 * 4u;
                const float4 xv = float4(s_x[c], s_x[c + 1u], s_x[c + 2u], s_x[c + 3u]);
                const float4 wv = float4(
                    as_type<float>(uint(wr[c]) << 16u),
                    as_type<float>(uint(wr[c + 1u]) << 16u),
                    as_type<float>(uint(wr[c + 2u]) << 16u),
                    as_type<float>(uint(wr[c + 3u]) << 16u)
                );
                acc += (xv.x * wv.x + xv.y * wv.y) + (xv.z * wv.z + xv.w * wv.w);
            }
        }
        const float dot = simd_sum(acc);
        if (lane == 0u) {
            const float raw = dot + br[i] + wb[i];
            const float v = p.cap * tanh(clamp(raw * p.inv_cap, -15.0f, 15.0f));
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
    }

    threadgroup float sv[8];
    threadgroup uint si[8];
    if (lane == 0u) {
        sv[sgid] = bv;
        si[sgid] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mv = sv[0];
        uint mi = si[0];
        for (uint s_i = 1u; s_i < 8u; ++s_i) {
            if (sv[s_i] > mv || (sv[s_i] == mv && si[s_i] < mi)) {
                mv = sv[s_i];
                mi = si[s_i];
            }
        }
        device float* pv = (device float*)scr;
        device uint* pi = (device uint*)(pv + p.n_tg);
        pv[tg] = mv;
        pi[tg] = mi;
    }
}

kernel void rlx_bf16_bias_softcap_argmax_p2(
    device const uchar* scr     [[buffer(0)]],
    device uchar*       out_buf [[buffer(1)]],
    constant Bf16BsaParams& p   [[buffer(2)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    device const float* pv = (device const float*)scr;
    device const uint* pi = (device const uint*)(pv + p.n_tg);
    device float* out = (device float*)(out_buf + p.out_off);
    float bv = (tid < p.n_tg) ? pv[tid] : -INFINITY;
    uint bi = (tid < p.n_tg) ? pi[tid] : 0xffffffffu;
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(bv, off);
        const uint oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    if (lane == 0u) {
        sv[sgid] = bv;
        si[sgid] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mv = sv[0];
        uint mi = si[0];
        for (uint s_i = 1u; s_i < 8u; ++s_i) {
            if (sv[s_i] > mv || (sv[s_i] == mv && si[s_i] < mi)) {
                mv = sv[s_i];
                mi = si[s_i];
            }
        }
        out[0] = float(mi);
    }
}
"#;
