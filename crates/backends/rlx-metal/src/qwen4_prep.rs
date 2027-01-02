// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Qwen4 Metal offline preparation, Apple8 legality, pure-IR matching, and
//! ICB lowering descriptors (`Wave M2U-3`).
//!
//! Kept platform-independent (no Apple host frameworks) so pure-IR matching,
//! Apple8 threadgroup-memory (`<= 32 KiB`) invariants, ICB eligibility
//! (`supports_icb()`), and MSL source checks compile and run on any host.

use std::collections::{HashMap, HashSet};

use rlx_ir::op::{Activation, BinaryOp, ReduceOp};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Dim, Graph, Node, NodeId, Op, Shape};
use rlx_opt::pass::Pass;

/// Apple8 (M2 / M2 Ultra) per-threadgroup shared memory ceiling (32 KiB).
pub const APPLE8_MAX_TG_SMEM_BYTES: usize = 32 * 1024;
/// Apple8 hardware simdgroup width.
pub const APPLE8_SIMDGROUP_WIDTH: usize = 32;
/// Maximum sequence chunk supported by `qwen4_gdn_lazy_fused3`.
pub const QWEN4_GDN_FUSED3_MAX_SEQ: usize = 16;
/// GatedDeltaNet recurrent state size supported by `gated_delta_net_sg` / `GdnLazyFused3`.
pub const QWEN4_GDN_STATE_SIZE: usize = 128;
/// Maximum `m` rows supported by `qwen4_hc_collapse_*`.
pub const QWEN4_HC_COLLAPSE_MAX_M: usize = 16;
/// Maximum `m` rows supported by tiled prefill `qwen4_hc_collapse_prefill_*`.
pub const QWEN4_HC_COLLAPSE_PREFILL_MAX_M: usize = 4096;
/// Maximum `m` rows supported by `qwen4_hc_combine_rms_norm_mix`.
pub const QWEN4_HC_COMBINE_MAX_M: usize = 64;
/// Fixed inner width `hc * lowrank` supported by `qwen4_hc_collapse_*`.
pub const QWEN4_HC_COLLAPSE_K: usize = 256;

/// Custom op names emitted by [`lower_qwen4_pure_ir`].
pub const OP_METAL_GDN_LAZY_FUSED3: &str = "rlx.metal.qwen4_gdn_lazy_fused3";
pub const OP_METAL_GDN_LAZY_RING_FUSED3: &str = "rlx.metal.qwen4_gdn_lazy_ring_fused3";
pub const OP_METAL_GDN_GATED_RMS_NORM: &str = "rlx.metal.qwen4_gdn_gated_rms_norm";
pub const OP_METAL_HC_COLLAPSE: &str = "rlx.metal.qwen4_hc_collapse";
pub const OP_METAL_HC_COMBINE_RMS_NORM_MIX: &str = "rlx.metal.qwen4_hc_combine_rms_norm_mix";

/// Upstream custom op names emitted by `rlx-qwen4exp` in lazy-ring mode.
pub const OP_QWEN4_CARRIED_CONV1D_RING: &str = "rlx.qwen4_carried_conv1d_ring";
pub const OP_QWEN4_GDN_LAZY: &str = "rlx.qwen4_gdn_lazy";

/// Upstream custom op names emitted by `rlx-qwen4exp` in GPU-lowered QSA / Int8 KV mode.
pub const OP_QWEN4_QSA_APPEND_AND_SELECT: &str = "rlx.qwen4_qsa_append_and_select";
pub const OP_QWEN4_KV_Q8_QUANTIZE: &str = "rlx.qwen4_kv_q8_quantize";
pub const OP_QWEN4_KV_Q8_ATTEND: &str = "rlx.qwen4_kv_q8_attend";

/// Apple8-safe MSL kernels for Qwen4 GDN + HC fusion.
pub const QWEN4_KERNELS_MSL: &str = include_str!("qwen4_kernels.msl");

/// Packed argument buffer matching `struct Qwen4GdnFused3Args` in `qwen4_kernels.msl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Qwen4GdnFused3Args {
    pub x_off: u64,
    pub conv_in_off: u64,
    pub conv_w_off: u64,
    pub conv_out_off: u64,
    pub alpha_off: u64,
    pub beta_off: u64,
    pub ssm_a_off: u64,
    pub dt_bias_off: u64,
    pub pad_off: u64,
    pub state_off: u64,
    pub dst_off: u64,
    pub seq: u32,
    pub nk: u32,
    pub nv: u32,
    pub has_conv_carry: u32,
    /// `0` = none, `1` = export `next_conv` `[3, conv_dim]`, `2` = export `padded_conv` `[3 + seq, conv_dim]`.
    pub write_conv_out: u32,
    pub use_scan_carry: u32,
    pub has_pad: u32,
    pub eps: f32,
    pub save_checkpoints: u32,
    pub batch: u32,
}

/// Packed argument buffer matching `struct Qwen4GdnLazyRingFused3Args` in `qwen4_kernels.msl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Qwen4GdnLazyRingFused3Args {
    pub x_off: u64,
    pub conv_ring_off: u64,
    pub conv_w_off: u64,
    pub ctrl_off: u64,
    pub alpha_off: u64,
    pub beta_off: u64,
    pub ssm_a_off: u64,
    pub dt_bias_off: u64,
    pub pad_off: u64,
    pub state_off: u64,
    pub ring_off: u64,
    pub dst_off: u64,
    pub seq: u32,
    pub nk: u32,
    pub nv: u32,
    pub conv_ring_slots: u32,
    pub ring_slots: u32,
    pub has_pad: u32,
    pub eps: f32,
    pub batch: u32,
}

/// Packed argument buffer matching `struct Qwen4GdnGatedRmsNormArgs` in `qwen4_kernels.msl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Qwen4GdnGatedRmsNormArgs {
    pub scan_off: u64,
    pub z_off: u64,
    pub gamma_off: u64,
    pub dst_off: u64,
    pub rows: u32,
    pub n: u32,
    pub eps: f32,
    pub gate_sigmoid: u32,
}

/// Packed argument buffer matching `struct Qwen4HcCollapseArgs` in `qwen4_kernels.msl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4HcCollapseArgs {
    pub x_off: u64,
    pub w_byte_off: u64,
    pub xn_off: u64,
    pub out_off: u64,
    pub m: u32,
    pub k: u32,
    pub d: u32,
    pub hc: u32,
}

/// Packed argument buffer matching `struct Qwen4HcCombineMixArgs` in `qwen4_kernels.msl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Qwen4HcCombineMixArgs {
    pub res_off: u64,
    pub y_off: u64,
    pub inject_off: u64,
    pub gamma_off: u64,
    pub combine_out_off: u64,
    pub norm_out_off: u64,
    pub w0_byte_off: u64,
    pub w1_byte_off: u64,
    pub out0_off: u64,
    pub out1_off: u64,
    pub n0: u32,
    pub n1: u32,
    pub hc: u32,
    pub d: u32,
    pub inv_hc: f32,
    pub eps: f32,
    pub silu_scale0: f32,
    pub m: u32,
}

/// Packed argument buffer matching `struct Qwen4QsaAppendAndSelectArgs` in `qwen4_kernels.msl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Qwen4QsaAppendAndSelectArgs {
    pub idx_pooled_byte_off: u64,
    pub idx_tail_byte_off: u64,
    pub q_idx_byte_off: u64,
    pub k_raw_byte_off: u64,
    pub k_gain_byte_off: u64,
    pub cos_b_byte_off: u64,
    pub sin_b_byte_off: u64,
    pub ctrl_byte_off: u64,
    pub out_byte_off: u64,
    pub s: u32,
    pub r: u32,
    pub nh_idx: u32,
    pub hd_idx: u32,
    pub rope_half: u32,
    pub rot_half: u32,
    pub k_sel: u32,
    pub max_blocks_past: u32,
    pub b_new_max: u32,
    pub sel_stride: u32,
    pub out_pool_elem_off: u32,
    pub eps: f32,
}

/// Packed argument buffer matching `struct Qwen4KvQuantizeQ8Args` in `qwen4_kernels.msl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4KvQuantizeQ8Args {
    pub k_cur_byte_off: u64,
    pub v_cur_byte_off: u64,
    pub stage_byte_off: u64,
    pub s: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub group_size: u32,
}

/// Packed argument buffer matching `struct Qwen4KvQ8AttendArgs` in `qwen4_kernels.msl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4KvQ8AttendArgs {
    pub q_byte_off: u64,
    pub past_k_byte_off: u64,
    pub past_v_byte_off: u64,
    pub k_aux_byte_off: u64,
    pub v_aux_byte_off: u64,
    pub stage_byte_off: u64,
    pub sel_byte_off: u64,
    pub ctrl_byte_off: u64,
    pub out_byte_off: u64,
    pub heads: u32,
    pub n_kv: u32,
    pub seq_q: u32,
    pub head_dim: u32,
    pub group_size: u32,
    pub sel_stride: u32,
    pub has_qsa: u32,
    pub is_int8: u32,
    pub max_cells: u32,
    pub scale_bits: u32,
    pub batch: u32,
    pub past_cap: u32,
}

/// Select `qwen4_kv_attend_q8_split` over `qwen4_kv_attend_q8_warp` for long-context decode/verify.
#[inline]
pub const fn qwen4_kv_attend_use_split(seq_q: u32, max_cells: u32, head_dim: u32) -> bool {
    max_cells >= 256 && seq_q > 0 && seq_q <= 16 && head_dim > 0 && head_dim <= 512
}

/// Select the GQA-4 shared-KV fast path (`head_dim == 256`, `group_size == 64` for Int8,
/// and `kv_group` divisible by 4).
#[inline]
pub const fn qwen4_kv_attend_use_gqa4(
    heads: u32,
    n_kv: u32,
    head_dim: u32,
    group_size: u32,
    is_int8: u32,
) -> bool {
    head_dim == 256
        && n_kv > 0
        && heads % n_kv == 0
        && (heads / n_kv) % 4 == 0
        && (is_int8 == 0 || group_size == 64)
}

/// Metal kernel family metadata for Qwen4 GDN + HC offline validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Qwen4MetalKernelKind {
    GatedDeltaNetSg,
    GdnLazyFused3,
    GdnBatchedFused3,
    GdnLazyRingFused3,
    GdnGatedRmsNorm,
    HcCollapseQ8_0,
    HcCollapseQ8_0Mma,
    HcCollapseQ8_0MmaM16,
    HcCollapseQ6K,
    HcCombineRmsNormMixQ8_0,
    HcCombineRmsNormM8,
    HcMixQ8_0M8,
    HcMixQ8_0M8MmaSk,
    HcMixQ8_0M16MmaSk,
    HcMixQ8_0M8Reduce,
    QsaPoolBlocks,
    QsaScoreBlocks,
    QsaSelectTopk,
    KvQuantizeQ8,
    KvAttendQ8Warp,
    KvAttendQ8Split,
    KvAttendQ8WarpGqa4,
    KvAttendQ8SplitGqa4,
}

impl Qwen4MetalKernelKind {
    /// Entry-point name in `msl_source()`.
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::GatedDeltaNetSg => "gated_delta_net_sg",
            Self::GdnLazyFused3 => "qwen4_gdn_lazy_fused3",
            Self::GdnBatchedFused3 => "qwen4_gdn_batched_fused3",
            Self::GdnLazyRingFused3 => "qwen4_gdn_lazy_ring_fused3",
            Self::GdnGatedRmsNorm => "qwen4_gdn_gated_rms_norm",
            Self::HcCollapseQ8_0 => "qwen4_hc_collapse_q8_0",
            Self::HcCollapseQ8_0Mma => "qwen4_hc_collapse_q8_0_mma",
            Self::HcCollapseQ8_0MmaM16 => "qwen4_hc_collapse_q8_0_mma_m16",
            Self::HcCollapseQ6K => "qwen4_hc_collapse_q6_k",
            Self::HcCombineRmsNormMixQ8_0 => "qwen4_hc_combine_rms_norm_mix_q8_0",
            Self::HcCombineRmsNormM8 => "qwen4_hc_combine_rms_norm_m8",
            Self::HcMixQ8_0M8 => "qwen4_hc_mix_q8_0_m8",
            Self::HcMixQ8_0M8MmaSk => "qwen4_hc_mix_q8_0_m8_mma_sk",
            Self::HcMixQ8_0M16MmaSk => "qwen4_hc_mix_q8_0_m16_mma_sk",
            Self::HcMixQ8_0M8Reduce => "qwen4_hc_mix_q8_0_m8_reduce",
            Self::QsaPoolBlocks => "qwen4_qsa_pool_blocks",
            Self::QsaScoreBlocks => "qwen4_qsa_score_blocks",
            Self::QsaSelectTopk => "qwen4_qsa_select_topk",
            Self::KvQuantizeQ8 => "qwen4_kv_quantize_q8",
            Self::KvAttendQ8Warp => "qwen4_kv_attend_q8_warp",
            Self::KvAttendQ8Split => "qwen4_kv_attend_q8_split",
            Self::KvAttendQ8WarpGqa4 => "qwen4_kv_attend_q8_warp_gqa4",
            Self::KvAttendQ8SplitGqa4 => "qwen4_kv_attend_q8_split_gqa4",
        }
    }

    /// Static threadgroup shared-memory footprint in bytes.
    pub const fn tg_smem_bytes(self) -> usize {
        match self {
            Self::GatedDeltaNetSg
            | Self::GdnGatedRmsNorm
            | Self::QsaScoreBlocks
            | Self::KvAttendQ8Warp
            | Self::KvAttendQ8WarpGqa4 => 0,
            // 3 * 16 * 128 * 4 + 3 * 16 * 4 = 24,768 bytes
            Self::GdnLazyFused3 | Self::GdnLazyRingFused3 => {
                3 * QWEN4_GDN_FUSED3_MAX_SEQ * QWEN4_GDN_STATE_SIZE * 4
                    + 3 * QWEN4_GDN_FUSED3_MAX_SEQ * 4
            }
            // 3 * 128 * 4 + 3 * 4 = 1,548 bytes
            Self::GdnBatchedFused3 => 3 * QWEN4_GDN_STATE_SIZE * 4 + 3 * 4,
            // 16 * 256 * 4 = 16,384 bytes
            Self::HcCollapseQ8_0 | Self::HcCollapseQ6K => {
                QWEN4_HC_COLLAPSE_MAX_M * QWEN4_HC_COLLAPSE_K * 4
            }
            // 8*264*2 + 4*16*40*2 + 4*64*4 = 10,368 bytes
            Self::HcCollapseQ8_0Mma => 8 * 264 * 2 + 4 * 16 * 40 * 2 + 4 * 64 * 4,
            // 16*256*2 + 4*8*40*2 + 4*128*4 = 12,800 bytes
            Self::HcCollapseQ8_0MmaM16 => 16 * 256 * 2 + 4 * 8 * 40 * 2 + 4 * 128 * 4,
            // 8,192 * 2 = 16,384 bytes
            Self::HcCombineRmsNormMixQ8_0 => 4 * 2048 * 2,
            // 16 floats = 64 bytes
            Self::HcCombineRmsNormM8 => 16 * 4,
            // 4 * 16 floats = 256 bytes
            Self::HcMixQ8_0M8 => 4 * QWEN4_HC_COMBINE_MAX_M * 4,
            // 4 * 8 * 40 * 2 + 4 * 8 * 40 * 2 + 4 * 64 * 4 = 6,144 bytes
            Self::HcMixQ8_0M8MmaSk => 4 * 8 * 40 * 2 + 4 * 8 * 40 * 2 + 4 * 64 * 4,
            // 16 * 136 * 2 + 4 * 8 * 40 * 2 + 4 * 128 * 4 = 8,960 bytes
            Self::HcMixQ8_0M16MmaSk => 16 * 136 * 2 + 4 * 8 * 40 * 2 + 4 * 128 * 4,
            Self::HcMixQ8_0M8Reduce => 0,
            // 16 * 4 + 256 * 4 = 1,088 bytes
            Self::QsaPoolBlocks => 16 * 4 + 256 * 4,
            // 256 * 4 + 256 * 4 + 256 * 4 + 8 = 3,080 bytes
            Self::QsaSelectTopk => 3 * 256 * 4 + 8,
            // 2 * 4 = 8 bytes
            Self::KvQuantizeQ8 => 2 * 4,
            // (2 * 8 + 8 * 256) * 4 = 8,256 bytes
            Self::KvAttendQ8Split | Self::KvAttendQ8SplitGqa4 => (2 * 8 + 8 * 256) * 4,
        }
    }

    /// True when this kernel can be encoded directly into an Indirect Command Buffer.
    pub const fn supports_icb(self) -> bool {
        true
    }

    /// True when TG SMEM and simdgroup assumptions satisfy Apple8 (<= 32 KiB, 32-wide simdgroup).
    pub const fn is_apple8_safe(self) -> bool {
        self.tg_smem_bytes() <= APPLE8_MAX_TG_SMEM_BYTES && APPLE8_SIMDGROUP_WIDTH == 32
    }
}

/// True when `Op::GatedDeltaNet` / `Thunk::GatedDeltaNet` can run on `gated_delta_net_sg` inside ICB.
pub fn gdn_supports_icb(state_size: usize, is_f16: bool) -> bool {
    state_size == QWEN4_GDN_STATE_SIZE && !is_f16 && !rlx_ir::env::flag("RLX_METAL_GDN_SG_DISABLE")
}

/// True when `graph` contains Qwen4 GDN ops (`OP_METAL_GDN_LAZY_FUSED3` or ICB-eligible
/// `Op::GatedDeltaNet`) that run cleanly on the unified ICB/thunk schedule without MPSGraph splits.
pub fn graph_has_icb_native_gdn(graph: &Graph) -> bool {
    graph.nodes().iter().any(|node| match &node.op {
        Op::Custom { name, .. }
            if name == OP_METAL_GDN_LAZY_FUSED3 || name == OP_METAL_GDN_LAZY_RING_FUSED3 =>
        {
            true
        }
        Op::GatedDeltaNet {
            state_size,
            gate_per_channel,
            ..
        } if !*gate_per_channel => {
            let is_f16 = node
                .inputs
                .first()
                .map(|&inp| matches!(graph.shape(inp).dtype(), DType::F16))
                .unwrap_or(false);
            gdn_supports_icb(*state_size, is_f16)
        }
        _ => false,
    })
}

/// Metadata decoded from `OP_METAL_GDN_LAZY_FUSED3` attributes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GdnLazyFused3Spec {
    pub batch: usize,
    pub seq: usize,
    pub nk: usize,
    pub nv: usize,
    pub has_conv_carry: bool,
    /// `0` = none, `1` = export `next_conv` `[3, conv_dim]`, `2` = export `padded_conv` `[3 + seq, conv_dim]`.
    pub write_conv_mode: u8,
    pub use_scan_carry: bool,
    pub has_pad: bool,
    pub eps: f32,
    pub save_checkpoints: bool,
}

/// Metadata decoded from `OP_METAL_GDN_LAZY_RING_FUSED3` attributes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GdnLazyRingFused3Spec {
    pub batch: usize,
    pub seq: usize,
    pub nk: usize,
    pub nv: usize,
    pub conv_ring_slots: usize,
    pub ring_slots: usize,
    pub has_pad: bool,
    pub eps: f32,
}

impl GdnLazyRingFused3Spec {
    pub fn to_attrs(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32);
        out.extend_from_slice(&(self.seq as u32).to_le_bytes());
        out.extend_from_slice(&(self.nk as u32).to_le_bytes());
        out.extend_from_slice(&(self.nv as u32).to_le_bytes());
        out.extend_from_slice(&(self.conv_ring_slots as u32).to_le_bytes());
        out.extend_from_slice(&(self.ring_slots as u32).to_le_bytes());
        out.extend_from_slice(&u32::from(self.has_pad).to_le_bytes());
        out.extend_from_slice(&self.eps.to_le_bytes());
        out.extend_from_slice(&(self.batch.max(1) as u32).to_le_bytes());
        out
    }

    pub fn from_attrs(attrs: &[u8]) -> Option<Self> {
        if attrs.len() != 28 && attrs.len() != 32 {
            return None;
        }
        let u = |off: usize| u32::from_le_bytes(attrs[off..off + 4].try_into().unwrap());
        let f = |off: usize| f32::from_le_bytes(attrs[off..off + 4].try_into().unwrap());
        let batch = if attrs.len() == 32 {
            u(28) as usize
        } else {
            1
        };
        Some(Self {
            batch: batch.max(1),
            seq: u(0) as usize,
            nk: u(4) as usize,
            nv: u(8) as usize,
            conv_ring_slots: u(12) as usize,
            ring_slots: u(16) as usize,
            has_pad: u(20) != 0,
            eps: f(24),
        })
    }
}

impl GdnLazyFused3Spec {
    pub fn to_attrs(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(40);
        out.extend_from_slice(&(self.seq as u32).to_le_bytes());
        out.extend_from_slice(&(self.nk as u32).to_le_bytes());
        out.extend_from_slice(&(self.nv as u32).to_le_bytes());
        out.extend_from_slice(&u32::from(self.has_conv_carry).to_le_bytes());
        out.extend_from_slice(&u32::from(self.write_conv_mode).to_le_bytes());
        out.extend_from_slice(&u32::from(self.use_scan_carry).to_le_bytes());
        out.extend_from_slice(&u32::from(self.has_pad).to_le_bytes());
        out.extend_from_slice(&self.eps.to_le_bytes());
        out.extend_from_slice(&u32::from(self.save_checkpoints).to_le_bytes());
        out.extend_from_slice(&(self.batch.max(1) as u32).to_le_bytes());
        out
    }

    pub fn from_attrs(attrs: &[u8]) -> Option<Self> {
        if attrs.len() != 36 && attrs.len() != 40 {
            return None;
        }
        let u = |off: usize| u32::from_le_bytes(attrs[off..off + 4].try_into().unwrap());
        let f = |off: usize| f32::from_le_bytes(attrs[off..off + 4].try_into().unwrap());
        let batch = if attrs.len() == 40 {
            u(36) as usize
        } else {
            1
        };
        Some(Self {
            batch: batch.max(1),
            seq: u(0) as usize,
            nk: u(4) as usize,
            nv: u(8) as usize,
            has_conv_carry: u(12) != 0,
            write_conv_mode: u(16) as u8,
            use_scan_carry: u(20) != 0,
            has_pad: u(24) != 0,
            eps: f(28),
            save_checkpoints: u(32) != 0,
        })
    }
}

/// Metadata decoded from `OP_METAL_GDN_GATED_RMS_NORM` attributes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GdnGatedRmsNormSpec {
    pub rows: usize,
    pub n: usize,
    pub eps: f32,
    pub gate_sigmoid: bool,
}

impl GdnGatedRmsNormSpec {
    pub fn to_attrs(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&(self.rows as u32).to_le_bytes());
        out.extend_from_slice(&(self.n as u32).to_le_bytes());
        out.extend_from_slice(&self.eps.to_le_bytes());
        out.extend_from_slice(&u32::from(self.gate_sigmoid).to_le_bytes());
        out
    }

    pub fn from_attrs(attrs: &[u8]) -> Option<Self> {
        if attrs.len() != 16 {
            return None;
        }
        let u = |off: usize| u32::from_le_bytes(attrs[off..off + 4].try_into().unwrap());
        let f = |off: usize| f32::from_le_bytes(attrs[off..off + 4].try_into().unwrap());
        Some(Self {
            rows: u(0) as usize,
            n: u(4) as usize,
            eps: f(8),
            gate_sigmoid: u(12) != 0,
        })
    }
}

/// Metadata decoded from `OP_METAL_HC_COLLAPSE` attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HcCollapseSpec {
    pub m: usize,
    pub k: usize,
    pub d: usize,
    pub hc: usize,
    pub scheme_id: u32,
}

impl HcCollapseSpec {
    pub fn to_attrs(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(20);
        out.extend_from_slice(&(self.m as u32).to_le_bytes());
        out.extend_from_slice(&(self.k as u32).to_le_bytes());
        out.extend_from_slice(&(self.d as u32).to_le_bytes());
        out.extend_from_slice(&(self.hc as u32).to_le_bytes());
        out.extend_from_slice(&self.scheme_id.to_le_bytes());
        out
    }

    pub fn from_attrs(attrs: &[u8]) -> Option<Self> {
        if attrs.len() != 20 {
            return None;
        }
        let u = |off: usize| u32::from_le_bytes(attrs[off..off + 4].try_into().unwrap());
        Some(Self {
            m: u(0) as usize,
            k: u(4) as usize,
            d: u(8) as usize,
            hc: u(12) as usize,
            scheme_id: u(16),
        })
    }
}

/// Metadata decoded from `OP_METAL_HC_COMBINE_RMS_NORM_MIX` attributes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HcCombineRmsNormMixSpec {
    pub n0: usize,
    pub n1: usize,
    pub hc: usize,
    pub d: usize,
    pub inv_hc: f32,
    pub eps: f32,
    pub silu_scale0: f32,
    pub m: usize,
}

impl HcCombineRmsNormMixSpec {
    pub fn to_attrs(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32);
        out.extend_from_slice(&(self.n0 as u32).to_le_bytes());
        out.extend_from_slice(&(self.n1 as u32).to_le_bytes());
        out.extend_from_slice(&(self.hc as u32).to_le_bytes());
        out.extend_from_slice(&(self.d as u32).to_le_bytes());
        out.extend_from_slice(&self.inv_hc.to_le_bytes());
        out.extend_from_slice(&self.eps.to_le_bytes());
        out.extend_from_slice(&self.silu_scale0.to_le_bytes());
        out.extend_from_slice(&(self.m as u32).to_le_bytes());
        out
    }

    pub fn from_attrs(attrs: &[u8]) -> Option<Self> {
        if attrs.len() != 32 {
            return None;
        }
        let u = |off: usize| u32::from_le_bytes(attrs[off..off + 4].try_into().unwrap());
        let f = |off: usize| f32::from_le_bytes(attrs[off..off + 4].try_into().unwrap());
        Some(Self {
            n0: u(0) as usize,
            n1: u(4) as usize,
            hc: u(8) as usize,
            d: u(12) as usize,
            inv_hc: f(16),
            eps: f(20),
            silu_scale0: f(24),
            m: u(28) as usize,
        })
    }
}

/// Matched pure-IR `GdnLazyFused3` subgraph.
#[derive(Clone, Debug, PartialEq)]
pub struct GdnLazyFused3Match {
    pub gdn_node: NodeId,
    pub next_conv_node: Option<NodeId>,
    pub padded_conv_node: Option<NodeId>,
    pub x: NodeId,
    pub conv_in: Option<NodeId>,
    pub conv_w: NodeId,
    pub alpha: NodeId,
    pub beta_pre: NodeId,
    pub ssm_a: NodeId,
    pub dt_bias: NodeId,
    pub pad_mask: Option<NodeId>,
    pub scan_state: Option<NodeId>,
    pub spec: GdnLazyFused3Spec,
    pub internal_nodes: Vec<NodeId>,
}

/// Matched pure-IR `GdnLazyRingFused3` subgraph.
#[derive(Clone, Debug, PartialEq)]
pub struct GdnLazyRingFused3Match {
    pub gdn_node: NodeId,
    pub x: NodeId,
    pub conv_ring: NodeId,
    pub conv_w: NodeId,
    pub ctrl: NodeId,
    pub alpha: NodeId,
    pub beta_pre: NodeId,
    pub ssm_a: NodeId,
    pub dt_bias: NodeId,
    pub scan_state: NodeId,
    pub gdn_ring: NodeId,
    pub pad_mask: Option<NodeId>,
    pub spec: GdnLazyRingFused3Spec,
    pub internal_nodes: Vec<NodeId>,
}

/// Matched pure-IR `GdnGatedRmsNorm` subgraph.
#[derive(Clone, Debug, PartialEq)]
pub struct GdnGatedRmsNormMatch {
    pub mul_node: NodeId,
    pub scan: NodeId,
    pub z: NodeId,
    pub gamma: NodeId,
    pub spec: GdnGatedRmsNormSpec,
}

/// Matched pure-IR `HcCollapse` subgraph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HcCollapseMatch {
    pub anchor_out: NodeId,
    pub x: NodeId,
    pub w_q: NodeId,
    pub xn: NodeId,
    pub spec: HcCollapseSpec,
    pub internal_nodes: Vec<NodeId>,
}

/// Matched pure-IR `HcCombineRmsNormMix` subgraph.
#[derive(Clone, Debug, PartialEq)]
pub struct HcCombineRmsNormMixMatch {
    pub combine_out: NodeId,
    pub norm_out: NodeId,
    pub out0: Option<NodeId>,
    pub out1: Option<NodeId>,
    pub residual: NodeId,
    pub y: NodeId,
    pub inject_raw: NodeId,
    pub gamma: NodeId,
    pub w0_q: Option<NodeId>,
    pub w1_q: Option<NodeId>,
    pub spec: HcCombineRmsNormMixSpec,
    pub internal_nodes: Vec<NodeId>,
}

/// All Qwen4 pure-IR matches found in a graph.
#[derive(Clone, Debug, Default)]
pub struct Qwen4PureIrMatches {
    pub gdn_lazy_fused3: Vec<GdnLazyFused3Match>,
    pub gdn_lazy_ring_fused3: Vec<GdnLazyRingFused3Match>,
    pub gdn_gated_rms_norm: Vec<GdnGatedRmsNormMatch>,
    pub hc_collapse: Vec<HcCollapseMatch>,
    pub hc_combine_rms_norm_mix: Vec<HcCombineRmsNormMixMatch>,
}

fn static_dims(shape: &Shape) -> Option<Vec<usize>> {
    shape
        .dims()
        .iter()
        .map(|d| match d {
            Dim::Static(v) => Some(*v),
            _ => None,
        })
        .collect()
}

fn scalar_f32_constant(graph: &Graph, id: NodeId) -> Option<f32> {
    let n = graph.node(id);
    if let Op::Constant { data } = &n.op
        && data.len() == 4
        && n.shape.num_elements() == Some(1)
    {
        return Some(f32::from_le_bytes([data[0], data[1], data[2], data[3]]));
    }
    None
}

fn scalar_two_f32(graph: &Graph, id: NodeId) -> bool {
    if let Some(v) = scalar_f32_constant(graph, id) {
        return (v - 2.0).abs() <= 1e-5;
    }
    let n = graph.node(id);
    matches!(&n.op, Op::Param { name } if name.ends_with(".two"))
        && n.shape.dtype() == DType::F32
        && n.shape.num_elements() == Some(1)
}

fn scalar_inv_hc_f32(graph: &Graph, id: NodeId, hc: usize) -> Option<f32> {
    if let Some(v) = scalar_f32_constant(graph, id) {
        return Some(v);
    }
    let n = graph.node(id);
    if let Op::Param { name } = &n.op
        && name.ends_with(".inv_hc")
        && n.shape.dtype() == DType::F32
        && n.shape.num_elements() == Some(1)
    {
        return Some(1.0 / hc as f32);
    }
    None
}

fn strip_reshapes(graph: &Graph, mut id: NodeId, visited: &mut Vec<NodeId>) -> NodeId {
    while let Op::Reshape { .. } = &graph.node(id).op {
        visited.push(id);
        id = graph.node(id).inputs[0];
    }
    id
}

fn match_l2_norm_and_tile(
    graph: &Graph,
    id: NodeId,
    nk: usize,
    nv: usize,
    internal: &mut Vec<NodeId>,
) -> Option<(NodeId, f32)> {
    let factor = nv / nk;
    let mut cur = id;
    if factor > 1
        && let Op::Concat { axis: 2 } = &graph.node(cur).op
    {
        let inputs = &graph.node(cur).inputs;
        if inputs.len() != factor || !inputs.iter().all(|&x| x == inputs[0]) {
            return None;
        }
        internal.push(cur);
        cur = inputs[0];
    }
    // `l2_norm`: `Mul(RmsNorm(Reshape(x), ones, zeros, eps/n), inv_sqrt_n)`
    let n = graph.node(cur);
    let Op::Binary(BinaryOp::Mul) = &n.op else {
        return None;
    };
    let (a, b) = (n.inputs[0], n.inputs[1]);
    let rms_id = if matches!(&graph.node(a).op, Op::RmsNorm { .. }) {
        a
    } else if matches!(&graph.node(b).op, Op::RmsNorm { .. }) {
        b
    } else {
        return None;
    };
    internal.push(cur);
    let rms_node = graph.node(rms_id);
    let Op::RmsNorm { eps, .. } = &rms_node.op else {
        return None;
    };
    internal.push(rms_id);
    let x4 = rms_node.inputs[0];
    let x_unreshaped = strip_reshapes(graph, x4, internal);
    Some((x_unreshaped, *eps * QWEN4_GDN_STATE_SIZE as f32))
}

fn match_carried_conv_tap_sum(
    graph: &Graph,
    node_id: NodeId,
    seq: usize,
    internal: &mut Vec<NodeId>,
) -> Option<(NodeId, NodeId, Vec<NodeId>)> {
    // Collect `(factor_a, factor_b)` tap products for `k == 4` taps, supporting
    // both unfused `Add(..., Mul(a, b))` and `CompilePipeline`-fused `GatedResidual(acc, a, b)`.
    fn collect_taps(
        graph: &Graph,
        id: NodeId,
        taps: &mut Vec<(NodeId, NodeId)>,
        adds: &mut Vec<NodeId>,
    ) -> bool {
        if taps.len() > 8 {
            return false;
        }
        match &graph.node(id).op {
            Op::Binary(BinaryOp::Add) => {
                adds.push(id);
                let ins = &graph.node(id).inputs;
                collect_taps(graph, ins[0], taps, adds) && collect_taps(graph, ins[1], taps, adds)
            }
            Op::GatedResidual if graph.node(id).inputs.len() == 3 => {
                adds.push(id);
                let ins = &graph.node(id).inputs;
                taps.push((ins[1], ins[2]));
                collect_taps(graph, ins[0], taps, adds)
            }
            Op::Binary(BinaryOp::Mul) => {
                adds.push(id);
                let ins = &graph.node(id).inputs;
                taps.push((ins[0], ins[1]));
                true
            }
            _ => false,
        }
    }

    let mut taps = Vec::new();
    let mut adds = Vec::new();
    if !collect_taps(graph, node_id, &mut taps, &mut adds) || taps.len() != 4 {
        return None;
    }
    internal.extend(adds);

    let mut padded_id: Option<NodeId> = None;
    let mut conv_w_id: Option<NodeId> = None;
    let mut starts = [false; 4];

    for (a, b) in taps {
        let (slice_id, tap_id) = if matches!(&graph.node(a).op, Op::Narrow { axis: 1, .. }) {
            (a, b)
        } else if matches!(&graph.node(b).op, Op::Narrow { axis: 1, .. }) {
            (b, a)
        } else {
            return None;
        };
        let slice_n = graph.node(slice_id);
        let Op::Narrow {
            axis: 1,
            start,
            len,
        } = &slice_n.op
        else {
            return None;
        };
        if *len != seq || *start >= 4 {
            return None;
        }
        starts[*start] = true;
        internal.push(slice_id);
        let p = slice_n.inputs[0];
        if let Some(prev) = padded_id {
            if prev != p {
                return None;
            }
        } else {
            padded_id = Some(p);
        }

        let tap_unreshaped = strip_reshapes(graph, tap_id, internal);
        let tap_narrow = graph.node(tap_unreshaped);
        let Op::Narrow {
            axis: 1,
            start: w_start,
            len: 1,
        } = &tap_narrow.op
        else {
            return None;
        };
        if *w_start != *start {
            return None;
        }
        internal.push(tap_unreshaped);
        let w_unreshaped = strip_reshapes(graph, tap_narrow.inputs[0], internal);
        if let Some(prev_w) = conv_w_id {
            if prev_w != w_unreshaped {
                return None;
            }
        } else {
            conv_w_id = Some(w_unreshaped);
        }
    }

    if !starts.iter().all(|&s| s) {
        return None;
    }

    let padded = padded_id?;
    let conv_w = conv_w_id?;
    let Op::Concat { axis: 1 } = &graph.node(padded).op else {
        return None;
    };
    let cat_in = &graph.node(padded).inputs;
    if cat_in.len() != 2 {
        return None;
    }
    internal.push(padded);
    Some((padded, conv_w, cat_in.clone()))
}

fn match_gdn_gate_alpha(
    graph: &Graph,
    g_id: NodeId,
    internal: &mut Vec<NodeId>,
) -> Option<(NodeId, NodeId, NodeId, Option<NodeId>)> {
    let mut cur = strip_reshapes(graph, g_id, internal);
    let mut pad_mask: Option<NodeId> = None;

    // Optional pad mask `Mul(g, Reshape(keep))`
    if let Op::Binary(BinaryOp::Mul) = &graph.node(cur).op {
        let (a, b) = (graph.node(cur).inputs[0], graph.node(cur).inputs[1]);
        let (maybe_g, maybe_keep) = if matches!(&graph.node(a).op, Op::Binary(BinaryOp::Mul)) {
            (a, b)
        } else if matches!(&graph.node(b).op, Op::Binary(BinaryOp::Mul)) {
            (b, a)
        } else {
            (cur, cur)
        };
        if maybe_g != cur {
            internal.push(cur);
            pad_mask = Some(strip_reshapes(graph, maybe_keep, internal));
            cur = maybe_g;
        }
    }

    let Op::Binary(BinaryOp::Mul) = &graph.node(cur).op else {
        return None;
    };
    let (a, b) = (graph.node(cur).inputs[0], graph.node(cur).inputs[1]);
    let (sp_id, ssm_a) = if matches!(&graph.node(a).op, Op::Activation(Activation::Softplus)) {
        (a, b)
    } else if matches!(&graph.node(b).op, Op::Activation(Activation::Softplus)) {
        (b, a)
    } else {
        return None;
    };
    internal.push(cur);
    internal.push(sp_id);

    let add_id = graph.node(sp_id).inputs[0];
    let Op::Binary(BinaryOp::Add) = &graph.node(add_id).op else {
        return None;
    };
    internal.push(add_id);
    let (in0, in1) = (graph.node(add_id).inputs[0], graph.node(add_id).inputs[1]);
    // `dt_bias` is 1D `[nv]` while `alpha` is `[s, nv]`.
    let (alpha, dt_bias) = if graph.shape(in0).rank() >= graph.shape(in1).rank() {
        (in0, in1)
    } else {
        (in1, in0)
    };
    Some((alpha, ssm_a, dt_bias, pad_mask))
}

fn match_gdn_beta(
    graph: &Graph,
    b_id: NodeId,
    internal: &mut Vec<NodeId>,
) -> Option<(NodeId, Option<NodeId>)> {
    let mut cur = strip_reshapes(graph, b_id, internal);
    let mut pad_mask: Option<NodeId> = None;
    if let Op::Binary(BinaryOp::Mul) = &graph.node(cur).op {
        let (a, b) = (graph.node(cur).inputs[0], graph.node(cur).inputs[1]);
        let (sig_id, keep) = if matches!(&graph.node(a).op, Op::Activation(Activation::Sigmoid)) {
            (a, b)
        } else if matches!(&graph.node(b).op, Op::Activation(Activation::Sigmoid)) {
            (b, a)
        } else {
            return None;
        };
        internal.push(cur);
        pad_mask = Some(strip_reshapes(graph, keep, internal));
        cur = sig_id;
    }
    let Op::Activation(Activation::Sigmoid) = &graph.node(cur).op else {
        return None;
    };
    internal.push(cur);
    Some((graph.node(cur).inputs[0], pad_mask))
}

struct GdnPreConvBranch {
    alpha: NodeId,
    beta_pre: NodeId,
    ssm_a: NodeId,
    dt_bias: NodeId,
    pad_mask: Option<NodeId>,
    conv_raw: NodeId,
    eps: f32,
    nk: usize,
    conv_dim: usize,
}

fn match_gdn_pre_conv_branch(
    graph: &Graph,
    q_in: NodeId,
    k_in: NodeId,
    v_in: NodeId,
    g_in: NodeId,
    beta_in: NodeId,
    nv: usize,
    internal: &mut Vec<NodeId>,
) -> Option<GdnPreConvBranch> {
    let (alpha, ssm_a, dt_bias, pad_g) = match_gdn_gate_alpha(graph, g_in, internal)?;
    let (beta_pre, pad_b) = match_gdn_beta(graph, beta_in, internal)?;
    if pad_g != pad_b {
        return None;
    }

    // V branch: `Reshape(Narrow(Silu(conv), 2, 2*key_dim, value_dim))`
    let v_narrow_id = strip_reshapes(graph, v_in, internal);
    let Op::Narrow {
        axis: 2,
        start: v_start,
        len: v_len,
    } = &graph.node(v_narrow_id).op
    else {
        return None;
    };
    let value_dim = nv * QWEN4_GDN_STATE_SIZE;
    if *v_len != value_dim || *v_start == 0 || !v_start.is_multiple_of(2 * QWEN4_GDN_STATE_SIZE) {
        return None;
    }
    let key_dim = *v_start / 2;
    let nk = key_dim / QWEN4_GDN_STATE_SIZE;
    if nk == 0 || !nv.is_multiple_of(nk) {
        return None;
    }
    internal.push(v_narrow_id);
    let silu_v = graph.node(v_narrow_id).inputs[0];

    let (q_narrow_id, eps_q) = match_l2_norm_and_tile(graph, q_in, nk, nv, internal)?;
    let (k_narrow_id, _eps_k) = match_l2_norm_and_tile(graph, k_in, nk, nv, internal)?;

    let Op::Narrow {
        axis: 2,
        start: 0,
        len: q_len,
    } = &graph.node(q_narrow_id).op
    else {
        return None;
    };
    let Op::Narrow {
        axis: 2,
        start: k_start,
        len: k_len,
    } = &graph.node(k_narrow_id).op
    else {
        return None;
    };
    if *q_len != key_dim || *k_start != key_dim || *k_len != key_dim {
        return None;
    }
    let silu_q = graph.node(q_narrow_id).inputs[0];
    let silu_k = graph.node(k_narrow_id).inputs[0];
    if silu_q != silu_v || silu_k != silu_v {
        return None;
    }
    let Op::Activation(Activation::Silu) = &graph.node(silu_v).op else {
        return None;
    };
    internal.push(q_narrow_id);
    internal.push(k_narrow_id);
    internal.push(silu_v);

    Some(GdnPreConvBranch {
        alpha,
        beta_pre,
        ssm_a,
        dt_bias,
        pad_mask: pad_g,
        conv_raw: graph.node(silu_v).inputs[0],
        eps: eps_q,
        nk,
        conv_dim: 2 * key_dim + value_dim,
    })
}

/// Match pure-IR Qwen4 GDN chains (`Conv1d` + `SiLU` + `L2Norm` + `Prep` + `GatedDeltaNet`).
pub fn pure_ir_match_gdn_lazy_fused3(graph: &Graph) -> Vec<GdnLazyFused3Match> {
    let mut matches = Vec::new();
    let outputs_set: HashSet<NodeId> = graph.outputs.iter().copied().collect();
    for node in graph.nodes() {
        let Op::GatedDeltaNet {
            state_size,
            carry_state,
            gate_per_channel: false,
        } = &node.op
        else {
            continue;
        };
        if *state_size != QWEN4_GDN_STATE_SIZE {
            continue;
        }
        let Some(q_dims) = static_dims(graph.shape(node.inputs[0])) else {
            continue;
        };
        if q_dims.len() != 4 || q_dims[3] != QWEN4_GDN_STATE_SIZE {
            continue;
        }
        if !matches!(graph.shape(node.inputs[0]).dtype(), DType::F32) {
            continue;
        }
        let batch = q_dims[0];
        let seq = q_dims[1];
        let nv = q_dims[2];
        let single_ok = batch == 1 && (1..=QWEN4_GDN_FUSED3_MAX_SEQ).contains(&seq);
        let batched_ok = seq == 1 && (2..=QWEN4_GDN_FUSED3_MAX_SEQ).contains(&batch);
        if (!single_ok && !batched_ok) || nv == 0 {
            continue;
        }
        if !matches!(node.shape.dtype(), DType::F32) {
            continue;
        }
        let out_elems = batch * seq * nv * QWEN4_GDN_STATE_SIZE;
        let ckpt_elems = out_elems * QWEN4_GDN_STATE_SIZE;
        let save_checkpoints = if static_dims(&node.shape).as_deref()
            == Some(&[batch, seq, nv, QWEN4_GDN_STATE_SIZE])
        {
            false
        } else if batch == 1 && *carry_state && node.shape.num_elements() == Some(out_elems + ckpt_elems)
        {
            true
        } else {
            continue;
        };

        let (q_in, k_in, v_in, g_in, beta_in) = (
            node.inputs[0],
            node.inputs[1],
            node.inputs[2],
            node.inputs[3],
            node.inputs[4],
        );
        let scan_state = if *carry_state {
            Some(node.inputs[5])
        } else {
            None
        };

        let mut internal = Vec::new();
        let Some(pre) = match_gdn_pre_conv_branch(
            graph,
            q_in,
            k_in,
            v_in,
            g_in,
            beta_in,
            nv,
            &mut internal,
        ) else {
            continue;
        };
        let GdnPreConvBranch {
            alpha,
            beta_pre,
            ssm_a,
            dt_bias,
            pad_mask: pad_g,
            conv_raw,
            eps: eps_q,
            nk,
            conv_dim,
            ..
        } = pre;

        // Try carried conv1d (`k == 4`) first, then stateless `Op::Conv` (`k == 4`).
        let mut next_conv_node: Option<NodeId> = None;
        let mut padded_conv_node: Option<NodeId> = None;
        let mut write_conv_mode: u8 = 0;
        let (x_node, conv_in, conv_w) = if let Some((padded_id, conv_w, cat_in)) =
            match_carried_conv_tap_sum(graph, conv_raw, seq, &mut internal)
        {
            let conv_in = cat_in[0];
            let x_unreshaped = strip_reshapes(graph, cat_in[1], &mut internal);
            // Check if `Narrow(padded, 1, seq, 3)` exports `next_conv`.
            for u in graph.users(padded_id) {
                if let Op::Narrow {
                    axis: 1,
                    start,
                    len: 3,
                } = &graph.node(u).op
                    && *start == seq
                {
                    next_conv_node = Some(u);
                }
            }
            let padded_is_output = outputs_set.contains(&padded_id);
            let padded_all_internal_or_next = graph
                .users(padded_id)
                .iter()
                .all(|u| internal.contains(u) || next_conv_node == Some(*u));
            if !padded_all_internal_or_next {
                continue;
            }
            if padded_is_output {
                if next_conv_node.is_some() {
                    continue;
                }
                write_conv_mode = 2;
                padded_conv_node = Some(padded_id);
            } else if next_conv_node.is_some() {
                write_conv_mode = 1;
            }
            (x_unreshaped, Some(conv_in), conv_w)
        } else {
            // Stateless `Op::Conv` path (`depthwise_causal_conv1d`)
            let conv_tr_out = conv_raw;
            let Op::Transpose { perm: p_out } = &graph.node(conv_tr_out).op else {
                continue;
            };
            if p_out != &[0, 2, 1] {
                continue;
            }
            internal.push(conv_tr_out);
            let conv_id = strip_reshapes(graph, graph.node(conv_tr_out).inputs[0], &mut internal);
            let conv_n = graph.node(conv_id);
            let Op::Conv {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
            } = &conv_n.op
            else {
                continue;
            };
            if kernel_size != &[4, 1]
                || stride != &[1, 1]
                || padding != &[0, 0]
                || dilation != &[1, 1]
                || *groups != conv_dim
            {
                continue;
            }
            internal.push(conv_id);
            let w_node = strip_reshapes(graph, conv_n.inputs[1], &mut internal);
            let bcw_id = strip_reshapes(graph, conv_n.inputs[0], &mut internal);
            let Op::Transpose { perm: p_in } = &graph.node(bcw_id).op else {
                continue;
            };
            if p_in != &[0, 2, 1] {
                continue;
            }
            internal.push(bcw_id);
            let padded_id = graph.node(bcw_id).inputs[0];
            let Op::Concat { axis: 1 } = &graph.node(padded_id).op else {
                continue;
            };
            let cat_in = &graph.node(padded_id).inputs;
            if cat_in.len() != 2 {
                continue;
            }
            internal.push(padded_id);
            let x_unreshaped = strip_reshapes(graph, cat_in[1], &mut internal);
            (x_unreshaped, None, w_node)
        };

        // Ensure TG SMEM fits Apple8 ceiling.
        let smem_ok = if batch > 1 {
            Qwen4MetalKernelKind::GdnBatchedFused3.is_apple8_safe()
        } else {
            Qwen4MetalKernelKind::GdnLazyFused3.is_apple8_safe()
        };
        if !smem_ok {
            continue;
        }

        let spec = GdnLazyFused3Spec {
            batch,
            seq,
            nk,
            nv,
            has_conv_carry: conv_in.is_some(),
            write_conv_mode,
            use_scan_carry: scan_state.is_some(),
            has_pad: pad_g.is_some(),
            eps: eps_q,
            save_checkpoints,
        };
        matches.push(GdnLazyFused3Match {
            gdn_node: node.id,
            next_conv_node,
            padded_conv_node,
            x: x_node,
            conv_in,
            conv_w,
            alpha,
            beta_pre,
            ssm_a,
            dt_bias,
            pad_mask: pad_g,
            scan_state,
            spec,
            internal_nodes: internal,
        });
    }
    matches
}

/// Match pure-IR Qwen4 deferred lazy-ring GDN chains
/// (`rlx.qwen4_carried_conv1d_ring` + `SiLU` + `L2Norm` + `Prep` + `rlx.qwen4_gdn_lazy`).
pub fn pure_ir_match_gdn_lazy_ring_fused3(graph: &Graph) -> Vec<GdnLazyRingFused3Match> {
    let mut matches = Vec::new();
    let outputs_set: HashSet<NodeId> = graph.outputs.iter().copied().collect();
    for node in graph.nodes() {
        let Op::Custom { name, attrs, .. } = &node.op else {
            continue;
        };
        if name != OP_QWEN4_GDN_LAZY || node.inputs.len() != 8 || attrs.len() < 12 {
            continue;
        }
        let state_size = u32::from_le_bytes(attrs[0..4].try_into().unwrap()) as usize;
        let ring_slots = u32::from_le_bytes(attrs[8..12].try_into().unwrap()) as usize;
        if state_size != QWEN4_GDN_STATE_SIZE || ring_slots == 0 {
            continue;
        }
        let Some(q_dims) = static_dims(graph.shape(node.inputs[0])) else {
            continue;
        };
        if q_dims.len() != 4 || q_dims[0] == 0 || q_dims[3] != QWEN4_GDN_STATE_SIZE {
            continue;
        }
        if !matches!(graph.shape(node.inputs[0]).dtype(), DType::F32)
            || !matches!(node.shape.dtype(), DType::F32)
        {
            continue;
        }
        let batch = q_dims[0];
        let seq = q_dims[1];
        let nv = q_dims[2];
        if !(1..=QWEN4_GDN_FUSED3_MAX_SEQ).contains(&seq) || nv == 0 {
            continue;
        }
        if static_dims(&node.shape).as_deref() != Some(&[batch, seq, nv, QWEN4_GDN_STATE_SIZE]) {
            continue;
        }
        let (q_in, k_in, v_in, g_in, beta_in, scan_state, gdn_ring, ctrl) = (
            node.inputs[0],
            node.inputs[1],
            node.inputs[2],
            node.inputs[3],
            node.inputs[4],
            node.inputs[5],
            node.inputs[6],
            node.inputs[7],
        );

        let mut internal = Vec::new();
        let Some(pre) = match_gdn_pre_conv_branch(
            graph,
            q_in,
            k_in,
            v_in,
            g_in,
            beta_in,
            nv,
            &mut internal,
        ) else {
            continue;
        };
        let GdnPreConvBranch {
            alpha,
            beta_pre,
            ssm_a,
            dt_bias,
            pad_mask,
            conv_raw,
            eps,
            nk,
            conv_dim,
            ..
        } = pre;

        let Op::Custom {
            name: conv_name,
            attrs: conv_attrs,
            ..
        } = &graph.node(conv_raw).op
        else {
            continue;
        };
        let conv_ins = &graph.node(conv_raw).inputs;
        if conv_name != OP_QWEN4_CARRIED_CONV1D_RING
            || conv_ins.len() != 4
            || conv_attrs.len() < 24
            || outputs_set.contains(&conv_raw)
        {
            continue;
        }
        let conv_seq = u32::from_le_bytes(conv_attrs[0..4].try_into().unwrap()) as usize;
        let conv_ch = u32::from_le_bytes(conv_attrs[4..8].try_into().unwrap()) as usize;
        let conv_k = u32::from_le_bytes(conv_attrs[8..12].try_into().unwrap()) as usize;
        let conv_dil = u32::from_le_bytes(conv_attrs[12..16].try_into().unwrap()) as usize;
        let conv_flags = u32::from_le_bytes(conv_attrs[16..20].try_into().unwrap());
        let conv_ring_slots = u32::from_le_bytes(conv_attrs[20..24].try_into().unwrap()) as usize;
        if conv_seq != seq
            || conv_ch != conv_dim
            || conv_k != 4
            || conv_dil != 1
            || (conv_flags & 1) != 0
            || conv_ring_slots < 3 + seq
            || conv_ins[3] != ctrl
        {
            continue;
        }
        if !Qwen4MetalKernelKind::GdnLazyRingFused3.is_apple8_safe() {
            continue;
        }
        internal.push(conv_raw);
        let x = strip_reshapes(graph, conv_ins[0], &mut internal);
        let conv_ring = conv_ins[1];
        let conv_w = conv_ins[2];

        matches.push(GdnLazyRingFused3Match {
            gdn_node: node.id,
            x,
            conv_ring,
            conv_w,
            ctrl,
            alpha,
            beta_pre,
            ssm_a,
            dt_bias,
            scan_state,
            gdn_ring,
            pad_mask,
            spec: GdnLazyRingFused3Spec {
                batch,
                seq,
                nk,
                nv,
                conv_ring_slots,
                ring_slots,
                has_pad: pad_mask.is_some(),
                eps,
            },
            internal_nodes: internal,
        });
    }
    matches
}

fn is_zero_rms_beta(graph: &Graph, id: NodeId) -> bool {
    let n = graph.node(id);
    if matches!(&n.op, Op::Param { name } if name.ends_with(".zb")) && n.shape.dtype() == DType::F32
    {
        return true;
    }
    if let Op::Constant { data } = &n.op {
        return data.iter().all(|&b| b == 0);
    }
    false
}

/// Match pure-IR Qwen4 post-scan gated RMSNorm (`Mul(RmsNorm(scan, gamma, zb, eps), Act(Silu|Sigmoid, z))`).
pub fn pure_ir_match_gdn_gated_rms_norm(graph: &Graph) -> Vec<GdnGatedRmsNormMatch> {
    let mut matches = Vec::new();
    let outputs_set: HashSet<NodeId> = graph.outputs.iter().copied().collect();

    for node in graph.nodes() {
        let Op::Binary(BinaryOp::Mul) = &node.op else {
            continue;
        };
        if node.shape.dtype() != DType::F32 || node.inputs.len() != 2 {
            continue;
        }
        let Some(out_dims) = static_dims(&node.shape) else {
            continue;
        };
        if out_dims.last().copied() != Some(QWEN4_GDN_STATE_SIZE) {
            continue;
        }
        let Some(total) = node.shape.num_elements() else {
            continue;
        };
        if total == 0 || !total.is_multiple_of(QWEN4_GDN_STATE_SIZE) {
            continue;
        }
        let rows = total / QWEN4_GDN_STATE_SIZE;

        for &(rms_cand, act_cand) in &[
            (node.inputs[0], node.inputs[1]),
            (node.inputs[1], node.inputs[0]),
        ] {
            if outputs_set.contains(&rms_cand) || outputs_set.contains(&act_cand) {
                continue;
            }
            if graph.users(rms_cand) != [node.id] || graph.users(act_cand) != [node.id] {
                continue;
            }
            let rms_node = graph.node(rms_cand);
            let Op::RmsNorm { eps, .. } = &rms_node.op else {
                continue;
            };
            if rms_node.shape.dtype() != DType::F32
                || rms_node.inputs.len() != 3
                || rms_node.shape.num_elements() != Some(total)
                || static_dims(&rms_node.shape).and_then(|d| d.last().copied())
                    != Some(QWEN4_GDN_STATE_SIZE)
            {
                continue;
            }
            let scan = rms_node.inputs[0];
            let gamma = rms_node.inputs[1];
            let zb = rms_node.inputs[2];
            if graph.shape(scan).dtype() != DType::F32
                || graph.shape(scan).num_elements() != Some(total)
                || graph.shape(gamma).dtype() != DType::F32
                || graph.shape(gamma).num_elements() != Some(QWEN4_GDN_STATE_SIZE)
                || !is_zero_rms_beta(graph, zb)
            {
                continue;
            }

            let act_node = graph.node(act_cand);
            let gate_sigmoid = match &act_node.op {
                Op::Activation(Activation::Silu) => false,
                Op::Activation(Activation::Sigmoid) => true,
                _ => continue,
            };
            if act_node.shape.dtype() != DType::F32
                || act_node.shape.num_elements() != Some(total)
                || act_node.inputs.len() != 1
            {
                continue;
            }
            let mut unused = Vec::new();
            let z = strip_reshapes(graph, act_node.inputs[0], &mut unused);
            if graph.shape(z).dtype() != DType::F32 || graph.shape(z).num_elements() != Some(total)
            {
                continue;
            }

            matches.push(GdnGatedRmsNormMatch {
                mul_node: node.id,
                scan,
                z,
                gamma,
                spec: GdnGatedRmsNormSpec {
                    rows,
                    n: QWEN4_GDN_STATE_SIZE,
                    eps: *eps,
                    gate_sigmoid,
                },
            });
            break;
        }
    }
    matches
}

/// Match pure-IR Qwen4 HC collapse (`DequantMatMul -> Sigmoid -> Mul(xn, g) -> Reshape -> Mean`).
pub fn pure_ir_match_hc_collapse(graph: &Graph) -> Vec<HcCollapseMatch> {
    let mut matches = Vec::new();
    let outputs_set: HashSet<NodeId> = graph.outputs.iter().copied().collect();

    for node in graph.nodes() {
        // Anchor on `Reduce(Mean, axes=[2])`, optionally followed by `Reshape([1, m, d])`.
        let Op::Reduce {
            op: ReduceOp::Mean,
            axes,
            ..
        } = &node.op
        else {
            continue;
        };
        if axes != &[2] {
            continue;
        }
        let gated4_id = node.inputs[0];
        let Some(g4_dims) = static_dims(graph.shape(gated4_id)) else {
            continue;
        };
        if g4_dims.len() != 4 || g4_dims[0] != 1 {
            continue;
        }
        let (m, hc, d) = (g4_dims[1], g4_dims[2], g4_dims[3]);
        let max_m = if rlx_ir::env::flag("RLX_METAL_HC_COLLAPSE_PREFILL_DISABLE") {
            QWEN4_HC_COLLAPSE_MAX_M
        } else {
            QWEN4_HC_COLLAPSE_PREFILL_MAX_M
        };
        if !(1..=max_m).contains(&m) || hc == 0 || d == 0 {
            continue;
        }

        let Op::Reshape { .. } = &graph.node(gated4_id).op else {
            continue;
        };
        let gated_id = graph.node(gated4_id).inputs[0];
        let Op::Binary(BinaryOp::Mul) = &graph.node(gated_id).op else {
            continue;
        };
        let (ga, gb) = (
            graph.node(gated_id).inputs[0],
            graph.node(gated_id).inputs[1],
        );
        let (sig_id, xn_id) = if matches!(&graph.node(ga).op, Op::Activation(Activation::Sigmoid)) {
            (ga, gb)
        } else if matches!(&graph.node(gb).op, Op::Activation(Activation::Sigmoid)) {
            (gb, ga)
        } else {
            continue;
        };
        let gate_id = graph.node(sig_id).inputs[0];
        let Op::DequantMatMul { scheme } = &graph.node(gate_id).op else {
            continue;
        };
        if !matches!(scheme, QuantScheme::GgufQ8_0 | QuantScheme::GgufQ6K) {
            continue;
        }
        if graph.use_count(gate_id) != 1
            || graph.use_count(sig_id) != 1
            || graph.use_count(gated_id) != 1
            || graph.use_count(gated4_id) != 1
            || outputs_set.contains(&gate_id)
            || outputs_set.contains(&sig_id)
            || outputs_set.contains(&gated_id)
            || outputs_set.contains(&gated4_id)
        {
            continue;
        }
        let x_id = graph.node(gate_id).inputs[0];
        let w_q = graph.node(gate_id).inputs[1];
        let Some(x_elems) = graph.shape(x_id).num_elements() else {
            continue;
        };
        let k = x_elems / m;
        if k != QWEN4_HC_COLLAPSE_K
            || (m <= QWEN4_HC_COLLAPSE_MAX_M && m * k * 4 > APPLE8_MAX_TG_SMEM_BYTES)
        {
            continue;
        }

        // Check optional trailing `Reshape([1, m, d])`.
        let mut anchor_out = node.id;
        let users = graph.users(node.id);
        if users.len() == 1 && !outputs_set.contains(&node.id) {
            let u = users[0];
            if let Op::Reshape { .. } = &graph.node(u).op
                && static_dims(graph.shape(u)).as_deref() == Some(&[1, m, d])
            {
                anchor_out = u;
            }
        }

        let scheme_id = rlx_gpu_host::gguf_scheme_id(*scheme);
        matches.push(HcCollapseMatch {
            anchor_out,
            x: x_id,
            w_q,
            xn: xn_id,
            spec: HcCollapseSpec {
                m,
                k,
                d,
                hc,
                scheme_id,
            },
            internal_nodes: vec![gate_id, sig_id, gated_id, gated4_id, node.id],
        });
    }
    matches
}

fn match_silu_epilogue(
    graph: &Graph,
    outputs_set: &HashSet<NodeId>,
    raw: NodeId,
    hc: usize,
) -> Option<(NodeId, f32, NodeId)> {
    let users = graph.users(raw);
    if users.len() != 1 || outputs_set.contains(&raw) {
        return None;
    }
    let mul_s = users[0];
    let Op::Binary(BinaryOp::Mul) = &graph.node(mul_s).op else {
        return None;
    };
    let (ma, mb) = (graph.node(mul_s).inputs[0], graph.node(mul_s).inputs[1]);
    let sv = if ma == raw {
        scalar_inv_hc_f32(graph, mb, hc)?
    } else {
        scalar_inv_hc_f32(graph, ma, hc)?
    };
    if sv == 0.0 || graph.users(mul_s).len() != 1 || outputs_set.contains(&mul_s) {
        return None;
    }
    let silu_n = graph.users(mul_s)[0];
    if matches!(&graph.node(silu_n).op, Op::Activation(Activation::Silu)) {
        Some((silu_n, sv, mul_s))
    } else {
        None
    }
}

/// Match pure-IR Qwen4 HC combine + grouped RMSNorm + Q8_0 low-rank mix projections.
pub fn pure_ir_match_hc_combine_rms_norm_mix(graph: &Graph) -> Vec<HcCombineRmsNormMixMatch> {
    let mut matches = Vec::new();
    let outputs_set: HashSet<NodeId> = graph.outputs.iter().copied().collect();

    for node in graph.nodes() {
        let Op::RmsNorm { eps, .. } = &node.op else {
            continue;
        };
        if node.shape.dtype() != DType::F32 {
            continue;
        }
        let mut internal = Vec::new();
        internal.push(node.id);

        // Input to unit RMSNorm has trailing dims `[hc, d]` with `1 <= m <= 8, hc == 4, d == 2048`.
        let flat_id = node.inputs[0];
        let Some(flat_dims) = static_dims(graph.shape(flat_id)) else {
            continue;
        };
        if flat_dims.len() < 2
            || flat_dims[flat_dims.len() - 2] != 4
            || flat_dims[flat_dims.len() - 1] != 2048
        {
            continue;
        }
        let leading: usize = flat_dims[..flat_dims.len() - 2].iter().product();
        let prefill_combine = leading > QWEN4_HC_COMBINE_MAX_M
            && leading <= 4096
            && rlx_ir::env::var("RLX_METAL_HC_COMBINE_PREFILL_DISABLE").as_deref() != Some("1");
        if !(1..=QWEN4_HC_COMBINE_MAX_M).contains(&leading) && !prefill_combine {
            continue;
        }
        let m = leading;
        if m > 1
            && m <= QWEN4_HC_COMBINE_MAX_M
            && rlx_ir::env::flag("RLX_METAL_HC_COMBINE_M8_DISABLE")
        {
            continue;
        }

        let combine_out = strip_reshapes(graph, flat_id, &mut internal);
        let combine_node = graph.node(combine_out);
        let (residual, y_shaped, w_shaped) = match &combine_node.op {
            Op::GatedResidual if combine_node.inputs.len() == 3 => {
                let (res, in1, in2) = (
                    combine_node.inputs[0],
                    combine_node.inputs[1],
                    combine_node.inputs[2],
                );
                if graph.shape(in1).num_elements() == Some(m * 2048)
                    && graph.shape(in2).num_elements() == Some(m * 4)
                {
                    (res, in1, in2)
                } else if graph.shape(in2).num_elements() == Some(m * 2048)
                    && graph.shape(in1).num_elements() == Some(m * 4)
                {
                    (res, in2, in1)
                } else {
                    continue;
                }
            }
            Op::Binary(BinaryOp::Add) => {
                let (ca, cb) = (combine_node.inputs[0], combine_node.inputs[1]);
                let (res, placed_id) = if matches!(&graph.node(ca).op, Op::Binary(BinaryOp::Mul)) {
                    (cb, ca)
                } else if matches!(&graph.node(cb).op, Op::Binary(BinaryOp::Mul)) {
                    (ca, cb)
                } else {
                    continue;
                };
                internal.push(placed_id);
                let (pa, pb) = (
                    graph.node(placed_id).inputs[0],
                    graph.node(placed_id).inputs[1],
                );
                if graph.shape(pa).num_elements() == Some(m * 2048)
                    && graph.shape(pb).num_elements() == Some(m * 4)
                {
                    (res, pa, pb)
                } else if graph.shape(pb).num_elements() == Some(m * 2048)
                    && graph.shape(pa).num_elements() == Some(m * 4)
                {
                    (res, pb, pa)
                } else {
                    continue;
                }
            }
            _ => continue,
        };
        if graph.shape(residual).num_elements() != Some(m * 8192)
            || graph.shape(residual).dtype() != DType::F32
        {
            continue;
        }
        let y = strip_reshapes(graph, y_shaped, &mut internal);
        let inject_2sig = strip_reshapes(graph, w_shaped, &mut internal);
        if graph.shape(y).num_elements() != Some(m * 2048) || graph.shape(y).dtype() != DType::F32 {
            continue;
        }

        // `inject_2sig = Mul(Sigmoid(Mul(inject_raw, inv_hc)), 2.0)`
        let Op::Binary(BinaryOp::Mul) = &graph.node(inject_2sig).op else {
            continue;
        };
        let (ia, ib) = (
            graph.node(inject_2sig).inputs[0],
            graph.node(inject_2sig).inputs[1],
        );
        let (sig_id, two_id) = if matches!(&graph.node(ia).op, Op::Activation(Activation::Sigmoid))
        {
            (ia, ib)
        } else if matches!(&graph.node(ib).op, Op::Activation(Activation::Sigmoid)) {
            (ib, ia)
        } else {
            continue;
        };
        if !scalar_two_f32(graph, two_id) {
            continue;
        }
        internal.push(inject_2sig);
        internal.push(sig_id);

        let scaled_inj = graph.node(sig_id).inputs[0];
        let Op::Binary(BinaryOp::Mul) = &graph.node(scaled_inj).op else {
            continue;
        };
        let (sa, sb) = (
            graph.node(scaled_inj).inputs[0],
            graph.node(scaled_inj).inputs[1],
        );
        let (inject_raw, inv_hc) = if let Some(v) = scalar_inv_hc_f32(graph, sb, 4) {
            (sa, v)
        } else if let Some(v) = scalar_inv_hc_f32(graph, sa, 4) {
            (sb, v)
        } else {
            continue;
        };
        if graph.shape(inject_raw).num_elements() != Some(m * 4)
            || graph.shape(inject_raw).dtype() != DType::F32
        {
            continue;
        }
        internal.push(scaled_inj);

        // Output of unit RmsNorm -> `Mul(normed, Reshape(gamma))` -> `Reshape(norm_out, [..., 8192])`.
        let norm_users = graph.users(node.id);
        if norm_users.len() != 1 {
            continue;
        }
        let scaled_id = norm_users[0];
        let Op::Binary(BinaryOp::Mul) = &graph.node(scaled_id).op else {
            continue;
        };
        let gamma_shaped = if graph.node(scaled_id).inputs[0] == node.id {
            graph.node(scaled_id).inputs[1]
        } else {
            graph.node(scaled_id).inputs[0]
        };
        let gamma = strip_reshapes(graph, gamma_shaped, &mut internal);
        if graph.shape(gamma).num_elements() != Some(8192)
            || graph.shape(gamma).dtype() != DType::F32
        {
            continue;
        }
        internal.push(scaled_id);

        let scaled_users = graph.users(scaled_id);
        if scaled_users.len() != 1 {
            continue;
        }
        let norm_out = scaled_users[0];
        let Op::Reshape { .. } = &graph.node(norm_out).op else {
            continue;
        };
        if graph.shape(norm_out).num_elements() != Some(m * 8192)
            || graph.shape(norm_out).dtype() != DType::F32
        {
            continue;
        }

        let avail = |id: NodeId| {
            id.0 < combine_out.0
                || matches!(
                    graph.node(id).op,
                    Op::Input { .. } | Op::Param { .. } | Op::Constant { .. }
                )
        };
        if !(avail(residual) && avail(y) && avail(inject_raw) && avail(gamma)) {
            continue;
        }

        if m > QWEN4_HC_COMBINE_MAX_M {
            if !Qwen4MetalKernelKind::HcCombineRmsNormM8.is_apple8_safe() {
                continue;
            }
            matches.push(HcCombineRmsNormMixMatch {
                combine_out,
                norm_out,
                out0: None,
                out1: None,
                residual,
                y,
                inject_raw,
                gamma,
                w0_q: None,
                w1_q: None,
                spec: HcCombineRmsNormMixSpec {
                    n0: 0,
                    n1: 0,
                    hc: 4,
                    d: 2048,
                    inv_hc,
                    eps: *eps,
                    silu_scale0: 0.0,
                    m,
                },
                internal_nodes: internal,
            });
            continue;
        }

        // Collect 1 or 2 `DequantMatMul(Q8_0)` consumers of `norm_out`.
        let mut q8_projs: Vec<(NodeId, NodeId, usize)> = Vec::new();
        for u in graph.users(norm_out) {
            if let Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            } = &graph.node(u).op
                && graph.node(u).inputs[0] == norm_out
                && graph.shape(u).dtype() == DType::F32
                && let Some(n_dim) = static_dims(graph.shape(u)).and_then(|d| d.last().copied())
                && n_dim > 0
                && graph.shape(u).num_elements() == Some(m * n_dim)
            {
                q8_projs.push((u, graph.node(u).inputs[1], n_dim));
            }
        }
        if q8_projs.is_empty() || q8_projs.len() > 2 {
            continue;
        }
        let silu0 = match_silu_epilogue(graph, &outputs_set, q8_projs[0].0, 4);
        let silu1 = q8_projs
            .get(1)
            .and_then(|p| match_silu_epilogue(graph, &outputs_set, p.0, 4));
        if silu0.is_none() && silu1.is_some() {
            q8_projs.swap(0, 1);
        }
        let (out0_raw, w0_q, n0) = q8_projs[0];
        let (out1, w1_q, n1) = if q8_projs.len() == 2 {
            (Some(q8_projs[1].0), Some(q8_projs[1].1), q8_projs[1].2)
        } else {
            (None, None, 0)
        };
        if n0 + n1 > 512 {
            continue;
        }

        // Check optional `silu(out0 * silu_scale0)` epilogue (`emit_hc_mix_with`).
        let mut out0 = out0_raw;
        let mut silu_scale0 = 0.0f32;
        if let Some((silu_n, sv, mul_s)) = match_silu_epilogue(graph, &outputs_set, out0_raw, 4) {
            internal.push(out0_raw);
            internal.push(mul_s);
            out0 = silu_n;
            silu_scale0 = sv;
        }

        if !(avail(w0_q) && w1_q.is_none_or(avail)) {
            continue;
        }

        let kernel_ok = if m == 1 {
            Qwen4MetalKernelKind::HcCombineRmsNormMixQ8_0.is_apple8_safe()
        } else {
            Qwen4MetalKernelKind::HcCombineRmsNormM8.is_apple8_safe()
                && Qwen4MetalKernelKind::HcMixQ8_0M8.is_apple8_safe()
        };
        if !kernel_ok {
            continue;
        }

        matches.push(HcCombineRmsNormMixMatch {
            combine_out,
            norm_out,
            out0: Some(out0),
            out1,
            residual,
            y,
            inject_raw,
            gamma,
            w0_q: Some(w0_q),
            w1_q,
            spec: HcCombineRmsNormMixSpec {
                n0,
                n1,
                hc: 4,
                d: 2048,
                inv_hc,
                eps: *eps,
                silu_scale0,
                m,
            },
            internal_nodes: internal,
        });
    }
    matches
}

/// Discover all pure-IR Qwen4 Metal fusion matches in `graph`.
pub fn pure_ir_match(graph: &Graph) -> Qwen4PureIrMatches {
    Qwen4PureIrMatches {
        gdn_lazy_fused3: pure_ir_match_gdn_lazy_fused3(graph),
        gdn_lazy_ring_fused3: pure_ir_match_gdn_lazy_ring_fused3(graph),
        gdn_gated_rms_norm: pure_ir_match_gdn_gated_rms_norm(graph),
        hc_collapse: pure_ir_match_hc_collapse(graph),
        hc_combine_rms_norm_mix: pure_ir_match_hc_combine_rms_norm_mix(graph),
    }
}

/// Unfuse `FusedMatMulBiasAct` nodes feeding `Softplus` (or with `Softplus` epilogue)
/// when a graph contains `Op::GatedDeltaNet`, so `match_gdn_gate_alpha` sees the
/// underlying `Add(MatMul(x, w), bias) -> Softplus` chain.
fn unfuse_gdn_alpha_fmba(graph: Graph) -> Graph {
    let has_gdn = graph.nodes().iter().any(|n| {
        matches!(n.op, Op::GatedDeltaNet { .. })
            || matches!(&n.op, Op::Custom { name, .. } if name == OP_QWEN4_GDN_LAZY)
    });
    if !has_gdn {
        return graph;
    }
    let to_unfuse: HashSet<NodeId> = graph
        .nodes()
        .iter()
        .filter_map(|n| {
            let Op::FusedMatMulBiasAct { activation } = n.op else {
                return None;
            };
            if n.inputs.len() != 3 {
                return None;
            }
            match activation {
                Some(Activation::Softplus) => Some(n.id),
                None => {
                    let users = graph.users(n.id);
                    if users.len() == 1
                        && matches!(graph.node(users[0]).op, Op::Activation(Activation::Softplus))
                    {
                        Some(n.id)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        })
        .collect();
    if to_unfuse.is_empty() {
        return graph;
    }

    let mut out = Graph::new(graph.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let nodes: Vec<Node> = graph.nodes().to_vec();
    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = if to_unfuse.contains(&node.id)
            && let Op::FusedMatMulBiasAct { activation } = node.op
        {
            let mm = out.add_node(
                Op::MatMul,
                vec![new_inputs[0], new_inputs[1]],
                node.shape.clone(),
            );
            let add = out.add_node(
                Op::Binary(BinaryOp::Add),
                vec![mm, new_inputs[2]],
                node.shape.clone(),
            );
            if activation == Some(Activation::Softplus) {
                out.add_node(
                    Op::Activation(Activation::Softplus),
                    vec![add],
                    node.shape.clone(),
                )
            } else {
                add
            }
        } else {
            out.add_node(node.op.clone(), new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(graph.outputs.iter().map(|i| id_map[i]).collect());
    out
}

/// Lower matched pure-IR Qwen4 GDN and HC subgraphs into `Op::Custom` nodes backed by
/// Apple8-safe, ICB-compatible MSL kernels, followed by dead-code elimination.
pub fn lower_qwen4_pure_ir(graph: Graph) -> Graph {
    let graph = unfuse_gdn_alpha_fmba(graph);
    let found = pure_ir_match(&graph);
    let mut gate_softmax_rewrites: HashMap<NodeId, NodeId> = HashMap::new();
    if rlx_ir::env::var("RLX_METAL_FUSE_GATE_SOFTMAX").as_deref() != Some("0") {
        for node in graph.nodes() {
            if let Op::Custom { name, attrs, .. } = &node.op
                && name == crate::llada2_gate::OP_NAME
                && node.inputs.len() == 2
                && node.inputs[0] == node.inputs[1]
                && attrs.len() == 20
            {
                let n_group = u32::from_le_bytes(attrs[0..4].try_into().unwrap());
                let topk_group = u32::from_le_bytes(attrs[4..8].try_into().unwrap());
                let num_experts = u32::from_le_bytes(attrs[16..20].try_into().unwrap());
                if n_group == 1 && topk_group == 1 && (1..=256).contains(&num_experts) {
                    let prod = graph.node(node.inputs[0]);
                    if let Op::Softmax { axis } = &prod.op
                        && prod.shape.dtype() == DType::F32
                        && prod.inputs.len() == 1
                        && (*axis == -1
                            || (*axis >= 0 && (*axis as usize) + 1 == prod.shape.rank()))
                        && prod.shape.dims().last().is_some_and(
                            |d| matches!(d, rlx_ir::Dim::Static(n) if *n == num_experts as usize),
                        )
                    {
                        gate_softmax_rewrites.insert(node.id, prod.inputs[0]);
                    }
                }
            }
        }
    }
    if found.gdn_lazy_fused3.is_empty()
        && found.gdn_lazy_ring_fused3.is_empty()
        && found.gdn_gated_rms_norm.is_empty()
        && found.hc_collapse.is_empty()
        && found.hc_combine_rms_norm_mix.is_empty()
        && gate_softmax_rewrites.is_empty()
    {
        return graph;
    }

    let mut gdn_by_anchor: HashMap<NodeId, &GdnLazyFused3Match> = HashMap::new();
    for m in &found.gdn_lazy_fused3 {
        gdn_by_anchor.insert(m.gdn_node, m);
    }
    let mut gdn_ring_by_anchor: HashMap<NodeId, &GdnLazyRingFused3Match> = HashMap::new();
    for m in &found.gdn_lazy_ring_fused3 {
        gdn_ring_by_anchor.insert(m.gdn_node, m);
    }
    let mut gated_norm_by_anchor: HashMap<NodeId, &GdnGatedRmsNormMatch> = HashMap::new();
    for m in &found.gdn_gated_rms_norm {
        gated_norm_by_anchor.insert(m.mul_node, m);
    }
    let mut collapse_by_anchor: HashMap<NodeId, &HcCollapseMatch> = HashMap::new();
    for m in &found.hc_collapse {
        collapse_by_anchor.insert(m.anchor_out, m);
    }
    let mut combine_by_anchor: HashMap<NodeId, &HcCombineRmsNormMixMatch> = HashMap::new();
    let mut combine_out_redirect: HashMap<NodeId, usize> = HashMap::new();
    for (idx, m) in found.hc_combine_rms_norm_mix.iter().enumerate() {
        combine_by_anchor.insert(m.combine_out, m);
        combine_out_redirect.insert(m.norm_out, idx);
        if let Some(o0) = m.out0 {
            combine_out_redirect.insert(o0, idx);
        }
        if let Some(o1) = m.out1 {
            combine_out_redirect.insert(o1, idx);
        }
    }

    let mut out = Graph::new(graph.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let mut combine_slices: Vec<(NodeId, Option<NodeId>, Option<NodeId>)> =
        vec![(NodeId(0), None, None); found.hc_combine_rms_norm_mix.len()];

    let nodes: Vec<Node> = graph.nodes().to_vec();
    for node in &nodes {
        if matches!(
            node.op,
            Op::Input { .. } | Op::Param { .. } | Op::Constant { .. }
        ) {
            let new_id = out.add_node(node.op.clone(), Vec::new(), node.shape.clone());
            id_map.insert(node.id, new_id);
        }
    }
    for node in &nodes {
        if id_map.contains_key(&node.id) {
            continue;
        }
        if let Some(m) = gdn_by_anchor.get(&node.id) {
            let mut inputs = vec![
                id_map[&m.x],
                id_map[&m.conv_w],
                id_map[&m.alpha],
                id_map[&m.beta_pre],
                id_map[&m.ssm_a],
                id_map[&m.dt_bias],
            ];
            if let Some(ci) = m.conv_in {
                inputs.push(id_map[&ci]);
            }
            if let Some(st) = m.scan_state {
                inputs.push(id_map[&st]);
            }
            if let Some(pm) = m.pad_mask {
                inputs.push(id_map[&pm]);
            }
            let batch = m.spec.batch.max(1);
            let dst_elems = batch * m.spec.seq * m.spec.nv * QWEN4_GDN_STATE_SIZE;
            let ckpt_elems = if m.spec.save_checkpoints {
                dst_elems * QWEN4_GDN_STATE_SIZE
            } else {
                0
            };
            let gdn_out_elems = dst_elems + ckpt_elems;
            let conv_dim = 2 * m.spec.nk * QWEN4_GDN_STATE_SIZE + m.spec.nv * QWEN4_GDN_STATE_SIZE;
            let conv_out_elems = match m.spec.write_conv_mode {
                1 => batch * 3 * conv_dim,
                2 => batch * (3 + m.spec.seq) * conv_dim,
                _ => 0,
            };
            let packed = out.add_node(
                Op::Custom {
                    name: OP_METAL_GDN_LAZY_FUSED3.to_string(),
                    num_inputs: inputs.len() as u32,
                    attrs: m.spec.to_attrs(),
                },
                inputs,
                Shape::new(&[gdn_out_elems + conv_out_elems], DType::F32),
            );
            let gdn_slice = if conv_out_elems == 0 {
                packed
            } else {
                out.add_node(
                    Op::Narrow {
                        axis: 0,
                        start: 0,
                        len: gdn_out_elems,
                    },
                    vec![packed],
                    Shape::new(&[gdn_out_elems], DType::F32),
                )
            };
            let dst_node = if m.spec.save_checkpoints {
                gdn_slice
            } else {
                out.add_node(
                    Op::Reshape {
                        new_shape: vec![batch as i64, m.spec.seq as i64, m.spec.nv as i64, 128],
                    },
                    vec![gdn_slice],
                    node.shape.clone(),
                )
            };
            if conv_out_elems > 0 {
                if let Some(nc) = m.next_conv_node {
                    let conv_slice = out.add_node(
                        Op::Narrow {
                            axis: 0,
                            start: gdn_out_elems,
                            len: conv_out_elems,
                        },
                        vec![packed],
                        Shape::new(&[conv_out_elems], DType::F32),
                    );
                    let nc_shaped = out.add_node(
                        Op::Reshape {
                            new_shape: vec![batch as i64, 3, conv_dim as i64],
                        },
                        vec![conv_slice],
                        graph.shape(nc).clone(),
                    );
                    id_map.insert(nc, nc_shaped);
                } else if let Some(pc) = m.padded_conv_node {
                    let conv_slice = out.add_node(
                        Op::Narrow {
                            axis: 0,
                            start: gdn_out_elems,
                            len: conv_out_elems,
                        },
                        vec![packed],
                        Shape::new(&[conv_out_elems], DType::F32),
                    );
                    let pc_shaped = out.add_node(
                        Op::Reshape {
                            new_shape: vec![batch as i64, (3 + m.spec.seq) as i64, conv_dim as i64],
                        },
                        vec![conv_slice],
                        graph.shape(pc).clone(),
                    );
                    id_map.insert(pc, pc_shaped);
                }
            }
            id_map.insert(node.id, dst_node);
            continue;
        }

        if let Some(m) = gdn_ring_by_anchor.get(&node.id) {
            let mut inputs = vec![
                id_map[&m.x],
                id_map[&m.conv_w],
                id_map[&m.alpha],
                id_map[&m.beta_pre],
                id_map[&m.ssm_a],
                id_map[&m.dt_bias],
                id_map[&m.conv_ring],
                id_map[&m.scan_state],
                id_map[&m.gdn_ring],
                id_map[&m.ctrl],
            ];
            if let Some(pm) = m.pad_mask {
                inputs.push(id_map[&pm]);
            }
            let fused = out.add_node(
                Op::Custom {
                    name: OP_METAL_GDN_LAZY_RING_FUSED3.to_string(),
                    num_inputs: inputs.len() as u32,
                    attrs: m.spec.to_attrs(),
                },
                inputs,
                node.shape.clone(),
            );
            id_map.insert(node.id, fused);
            continue;
        }

        if let Some(m) = gated_norm_by_anchor.get(&node.id) {
            let inputs = vec![id_map[&m.scan], id_map[&m.z], id_map[&m.gamma]];
            let fused = out.add_node(
                Op::Custom {
                    name: OP_METAL_GDN_GATED_RMS_NORM.to_string(),
                    num_inputs: 3,
                    attrs: m.spec.to_attrs(),
                },
                inputs,
                node.shape.clone(),
            );
            id_map.insert(node.id, fused);
            continue;
        }

        if let Some(m) = collapse_by_anchor.get(&node.id) {
            let inputs = vec![id_map[&m.x], id_map[&m.w_q], id_map[&m.xn]];
            let collapsed = out.add_node(
                Op::Custom {
                    name: OP_METAL_HC_COLLAPSE.to_string(),
                    num_inputs: 3,
                    attrs: m.spec.to_attrs(),
                },
                inputs,
                node.shape.clone(),
            );
            id_map.insert(node.id, collapsed);
            continue;
        }

        if let Some(m) = combine_by_anchor.get(&node.id) {
            let mut inputs = vec![
                id_map[&m.residual],
                id_map[&m.y],
                id_map[&m.inject_raw],
                id_map[&m.gamma],
            ];
            if let Some(w0) = m.w0_q {
                inputs.push(id_map[&w0]);
            }
            if let Some(w1) = m.w1_q {
                inputs.push(id_map[&w1]);
            }
            let comb_elems = m.spec.m * m.spec.hc * m.spec.d;
            let out0_elems = m.spec.m * m.spec.n0;
            let out1_elems = m.spec.m * m.spec.n1;
            let total_elems = comb_elems + comb_elems + out0_elems + out1_elems;
            let packed = out.add_node(
                Op::Custom {
                    name: OP_METAL_HC_COMBINE_RMS_NORM_MIX.to_string(),
                    num_inputs: inputs.len() as u32,
                    attrs: m.spec.to_attrs(),
                },
                inputs,
                Shape::new(&[total_elems], DType::F32),
            );
            let comb_n = out.add_node(
                Op::Narrow {
                    axis: 0,
                    start: 0,
                    len: comb_elems,
                },
                vec![packed],
                Shape::new(&[comb_elems], DType::F32),
            );
            let comb_shaped = out.add_node(
                Op::Reshape {
                    new_shape: graph
                        .shape(m.combine_out)
                        .dims()
                        .iter()
                        .map(|d| d.unwrap_static() as i64)
                        .collect(),
                },
                vec![comb_n],
                graph.shape(m.combine_out).clone(),
            );
            let norm_n = out.add_node(
                Op::Narrow {
                    axis: 0,
                    start: comb_elems,
                    len: comb_elems,
                },
                vec![packed],
                Shape::new(&[comb_elems], DType::F32),
            );
            let norm_shaped = out.add_node(
                Op::Reshape {
                    new_shape: graph
                        .shape(m.norm_out)
                        .dims()
                        .iter()
                        .map(|d| d.unwrap_static() as i64)
                        .collect(),
                },
                vec![norm_n],
                graph.shape(m.norm_out).clone(),
            );
            let o0_shaped = m.out0.map(|o0| {
                let o0_n = out.add_node(
                    Op::Narrow {
                        axis: 0,
                        start: 2 * comb_elems,
                        len: out0_elems,
                    },
                    vec![packed],
                    Shape::new(&[out0_elems], DType::F32),
                );
                out.add_node(
                    Op::Reshape {
                        new_shape: graph
                            .shape(o0)
                            .dims()
                            .iter()
                            .map(|d| d.unwrap_static() as i64)
                            .collect(),
                    },
                    vec![o0_n],
                    graph.shape(o0).clone(),
                )
            });
            let o1_shaped = m.out1.map(|o1| {
                let o1_n = out.add_node(
                    Op::Narrow {
                        axis: 0,
                        start: 2 * comb_elems + out0_elems,
                        len: out1_elems,
                    },
                    vec![packed],
                    Shape::new(&[out1_elems], DType::F32),
                );
                out.add_node(
                    Op::Reshape {
                        new_shape: graph
                            .shape(o1)
                            .dims()
                            .iter()
                            .map(|d| d.unwrap_static() as i64)
                            .collect(),
                    },
                    vec![o1_n],
                    graph.shape(o1).clone(),
                )
            });
            if let Some(&idx) = combine_out_redirect.get(&m.norm_out) {
                combine_slices[idx] = (norm_shaped, o0_shaped, o1_shaped);
            }
            id_map.insert(node.id, comb_shaped);
            continue;
        }

        if let Some(&idx) = combine_out_redirect.get(&node.id) {
            let m = &found.hc_combine_rms_norm_mix[idx];
            let (norm_s, o0_s, o1_s) = combine_slices[idx];
            let mapped = if node.id == m.norm_out {
                norm_s
            } else if Some(node.id) == m.out0 {
                o0_s.expect("out0 present")
            } else {
                o1_s.expect("out1 present")
            };
            id_map.insert(node.id, mapped);
            continue;
        }

        // Preserve any already-remapped `next_conv_node` (created at `gdn_node`? No,
        // `next_conv_node` appears BEFORE `gdn_node` in topo order only if unused before `gdn_node`,
        // or if it appears before `gdn_node` and is a graph output, we keep its copy here unless
        // already inserted).
        if id_map.contains_key(&node.id) {
            continue;
        }

        if let Some(&logits_id) = gate_softmax_rewrites.get(&node.id)
            && let Op::Custom {
                name,
                num_inputs,
                attrs,
            } = &node.op
        {
            let mut new_attrs = attrs.clone();
            new_attrs.push(1u8);
            let mapped_logits = id_map[&logits_id];
            let new_id = out.add_node(
                Op::Custom {
                    name: name.clone(),
                    num_inputs: *num_inputs,
                    attrs: new_attrs,
                },
                vec![mapped_logits, mapped_logits],
                node.shape.clone(),
            );
            id_map.insert(node.id, new_id);
            continue;
        }

        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = out.add_node(node.op.clone(), new_inputs, node.shape.clone());
        id_map.insert(node.id, new_id);
    }

    // Re-bind `next_conv_node` outputs to the fused `GdnLazyFused3` slice if present.
    let mut final_outputs: Vec<NodeId> = graph.outputs.iter().map(|i| id_map[i]).collect();
    for m in &found.gdn_lazy_fused3 {
        if let Some(nc) = m.next_conv_node
            && let Some(&mapped_nc) = id_map.get(&nc)
        {
            for out_id in &mut final_outputs {
                if *out_id == id_map[&nc] {
                    *out_id = mapped_nc;
                }
            }
        }
    }
    out.set_outputs(final_outputs);
    rlx_opt::rlx_compile::dce::DeadCodeElimination.run(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segmented::{Segment, segment};

    fn scalar_const(g: &mut Graph, v: f32) -> NodeId {
        g.add_node(
            Op::Constant {
                data: v.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        )
    }

    fn build_qwen4_gdn_pure_ir_graph(seq: usize, carried: bool) -> Graph {
        let f = DType::F32;
        let nk = 2usize;
        let nv = 4usize;
        let n = 128usize;
        let key_dim = nk * n;
        let val_dim = nv * n;
        let conv_dim = 2 * key_dim + val_dim;

        let mut g = Graph::new("qwen4_gdn_pure_ir");
        let x = g.input("x", Shape::new(&[1, seq, conv_dim], f));
        let conv_w = g.param("conv_w", Shape::new(&[conv_dim, 4], f));
        let alpha = g.input("alpha", Shape::new(&[seq, nv], f));
        let beta_pre = g.input("beta", Shape::new(&[seq, nv], f));
        let ssm_a = g.param("ssm_a", Shape::new(&[nv], f));
        let dt_bias = g.param("dt_bias", Shape::new(&[nv], f));
        let scan_st = g.input("scan_state", Shape::new(&[1, nv, n, n], f));

        let biased = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![alpha, dt_bias],
            Shape::new(&[seq, nv], f),
        );
        let sp = g.add_node(
            Op::Activation(Activation::Softplus),
            vec![biased],
            Shape::new(&[seq, nv], f),
        );
        let g_mul = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![ssm_a, sp],
            Shape::new(&[seq, nv], f),
        );
        let gate_g = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nv as i64],
            },
            vec![g_mul],
            Shape::new(&[1, seq, nv], f),
        );
        let b_sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![beta_pre],
            Shape::new(&[seq, nv], f),
        );
        let beta = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nv as i64],
            },
            vec![b_sig],
            Shape::new(&[1, seq, nv], f),
        );

        let conv_raw = if carried {
            let conv_st = g.input("conv_state", Shape::new(&[1, 3, conv_dim], f));
            let padded = g.add_node(
                Op::Concat { axis: 1 },
                vec![conv_st, x],
                Shape::new(&[1, 3 + seq, conv_dim], f),
            );
            let w2 = g.add_node(
                Op::Reshape {
                    new_shape: vec![conv_dim as i64, 4],
                },
                vec![conv_w],
                Shape::new(&[conv_dim, 4], f),
            );
            let mut acc: Option<NodeId> = None;
            for j in 0..4 {
                let tap = g.add_node(
                    Op::Narrow {
                        axis: 1,
                        start: j,
                        len: 1,
                    },
                    vec![w2],
                    Shape::new(&[conv_dim, 1], f),
                );
                let tap3 = g.add_node(
                    Op::Reshape {
                        new_shape: vec![1, 1, conv_dim as i64],
                    },
                    vec![tap],
                    Shape::new(&[1, 1, conv_dim], f),
                );
                let sl = g.add_node(
                    Op::Narrow {
                        axis: 1,
                        start: j,
                        len: seq,
                    },
                    vec![padded],
                    Shape::new(&[1, seq, conv_dim], f),
                );
                let term = g.add_node(
                    Op::Binary(BinaryOp::Mul),
                    vec![sl, tap3],
                    Shape::new(&[1, seq, conv_dim], f),
                );
                acc = Some(match acc {
                    Some(prev) => g.add_node(
                        Op::Binary(BinaryOp::Add),
                        vec![prev, term],
                        Shape::new(&[1, seq, conv_dim], f),
                    ),
                    None => term,
                });
            }
            acc.unwrap()
        } else {
            let zpad = g.param("zpad", Shape::new(&[1, 3, conv_dim], f));
            let padded = g.add_node(
                Op::Concat { axis: 1 },
                vec![zpad, x],
                Shape::new(&[1, 3 + seq, conv_dim], f),
            );
            let bcw = g.add_node(
                Op::Transpose {
                    perm: vec![0, 2, 1],
                },
                vec![padded],
                Shape::new(&[1, conv_dim, 3 + seq], f),
            );
            let nchw = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, conv_dim as i64, (3 + seq) as i64, 1],
                },
                vec![bcw],
                Shape::new(&[1, conv_dim, 3 + seq, 1], f),
            );
            let w4 = g.add_node(
                Op::Reshape {
                    new_shape: vec![conv_dim as i64, 1, 4, 1],
                },
                vec![conv_w],
                Shape::new(&[conv_dim, 1, 4, 1], f),
            );
            let conv = g.add_node(
                Op::Conv {
                    kernel_size: vec![4, 1],
                    stride: vec![1, 1],
                    padding: vec![0, 0],
                    dilation: vec![1, 1],
                    groups: conv_dim,
                },
                vec![nchw, w4],
                Shape::new(&[1, conv_dim, seq, 1], f),
            );
            let bcs = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, conv_dim as i64, seq as i64],
                },
                vec![conv],
                Shape::new(&[1, conv_dim, seq], f),
            );
            g.add_node(
                Op::Transpose {
                    perm: vec![0, 2, 1],
                },
                vec![bcs],
                Shape::new(&[1, seq, conv_dim], f),
            )
        };

        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![conv_raw],
            Shape::new(&[1, seq, conv_dim], f),
        );
        let q_part = g.add_node(
            Op::Narrow {
                axis: 2,
                start: 0,
                len: key_dim,
            },
            vec![silu],
            Shape::new(&[1, seq, key_dim], f),
        );
        let k_part = g.add_node(
            Op::Narrow {
                axis: 2,
                start: key_dim,
                len: key_dim,
            },
            vec![silu],
            Shape::new(&[1, seq, key_dim], f),
        );
        let v_part = g.add_node(
            Op::Narrow {
                axis: 2,
                start: 2 * key_dim,
                len: val_dim,
            },
            vec![silu],
            Shape::new(&[1, seq, val_dim], f),
        );

        let q4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nk as i64, n as i64],
            },
            vec![q_part],
            Shape::new(&[1, seq, nk, n], f),
        );
        let k4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nk as i64, n as i64],
            },
            vec![k_part],
            Shape::new(&[1, seq, nk, n], f),
        );
        let v4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, nv as i64, n as i64],
            },
            vec![v_part],
            Shape::new(&[1, seq, nv, n], f),
        );

        let ones = g.param("ones", Shape::new(&[n], f));
        let zeros = g.param("zeros", Shape::new(&[n], f));
        let inv_sq = scalar_const(&mut g, 1.0 / (n as f32).sqrt());
        let q_rms = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6 / n as f32,
            },
            vec![q4, ones, zeros],
            Shape::new(&[1, seq, nk, n], f),
        );
        let q_l2 = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![q_rms, inv_sq],
            Shape::new(&[1, seq, nk, n], f),
        );
        let k_rms = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6 / n as f32,
            },
            vec![k4, ones, zeros],
            Shape::new(&[1, seq, nk, n], f),
        );
        let k_l2 = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![k_rms, inv_sq],
            Shape::new(&[1, seq, nk, n], f),
        );
        let q_rep = g.add_node(
            Op::Concat { axis: 2 },
            vec![q_l2, q_l2],
            Shape::new(&[1, seq, nv, n], f),
        );
        let k_rep = g.add_node(
            Op::Concat { axis: 2 },
            vec![k_l2, k_l2],
            Shape::new(&[1, seq, nv, n], f),
        );

        let y = g.add_node(
            Op::GatedDeltaNet {
                state_size: n,
                carry_state: true,
                gate_per_channel: false,
            },
            vec![q_rep, k_rep, v4, gate_g, beta, scan_st],
            Shape::new(&[1, seq, nv, n], f),
        );
        g.set_outputs(vec![y]);
        g
    }

    #[test]
    fn apple8_smem_icb_and_struct_layouts_are_valid() {
        for kind in [
            Qwen4MetalKernelKind::GatedDeltaNetSg,
            Qwen4MetalKernelKind::GdnLazyFused3,
            Qwen4MetalKernelKind::GdnBatchedFused3,
            Qwen4MetalKernelKind::GdnLazyRingFused3,
            Qwen4MetalKernelKind::HcCollapseQ8_0,
            Qwen4MetalKernelKind::HcCollapseQ8_0Mma,
            Qwen4MetalKernelKind::HcCollapseQ8_0MmaM16,
            Qwen4MetalKernelKind::HcCollapseQ6K,
            Qwen4MetalKernelKind::HcCombineRmsNormMixQ8_0,
            Qwen4MetalKernelKind::HcCombineRmsNormM8,
            Qwen4MetalKernelKind::HcMixQ8_0M8,
            Qwen4MetalKernelKind::HcMixQ8_0M8MmaSk,
            Qwen4MetalKernelKind::HcMixQ8_0M16MmaSk,
            Qwen4MetalKernelKind::HcMixQ8_0M8Reduce,
        ] {
            assert!(
                kind.supports_icb(),
                "{} must support ICB",
                kind.kernel_name()
            );
            assert!(
                kind.is_apple8_safe(),
                "{} exceeded Apple8 32 KiB TG SMEM ({} B)",
                kind.kernel_name(),
                kind.tg_smem_bytes()
            );
            assert!(kind.tg_smem_bytes() <= APPLE8_MAX_TG_SMEM_BYTES);
            assert!(
                QWEN4_KERNELS_MSL.contains(kind.kernel_name())
                    || kind == Qwen4MetalKernelKind::GatedDeltaNetSg
            );
        }

        assert!(size_of::<Qwen4GdnFused3Args>() <= 128);
        assert!(size_of::<Qwen4GdnGatedRmsNormArgs>() <= 128);
        assert!(size_of::<Qwen4HcCollapseArgs>() <= 128);
        assert!(size_of::<Qwen4HcCombineMixArgs>() <= 128);
        assert!(size_of::<Qwen4QsaAppendAndSelectArgs>() <= 256);
        assert!(size_of::<Qwen4KvQuantizeQ8Args>() <= 256);
        assert!(size_of::<Qwen4KvQ8AttendArgs>() <= 256);
        assert_eq!(align_of::<Qwen4GdnFused3Args>(), 8);
        assert_eq!(align_of::<Qwen4GdnGatedRmsNormArgs>(), 8);
        assert_eq!(align_of::<Qwen4HcCollapseArgs>(), 8);
        assert_eq!(align_of::<Qwen4HcCombineMixArgs>(), 8);
        assert_eq!(align_of::<Qwen4QsaAppendAndSelectArgs>(), 8);
        assert_eq!(align_of::<Qwen4KvQuantizeQ8Args>(), 8);
        assert_eq!(align_of::<Qwen4KvQ8AttendArgs>(), 8);

        assert!(gdn_supports_icb(128, false));
        assert!(!gdn_supports_icb(64, false));
        assert!(!gdn_supports_icb(128, true));

        // Ensure MSL contains no CUDA/HIP-only builtins.
        for forbidden in [
            "__shared__",
            "__syncthreads",
            "__shfl_xor_sync",
            "rsqrtf",
            "fmaf",
        ] {
            assert!(
                !QWEN4_KERNELS_MSL.contains(forbidden),
                "qwen4_kernels.msl must not contain CUDA/HIP builtin `{forbidden}`"
            );
        }
    }

    #[test]
    fn gdn_lazy_fused3_pure_ir_match_and_no_mps_splits() {
        for carried in [true, false] {
            let g = build_qwen4_gdn_pure_ir_graph(8, carried);
            let m = pure_ir_match_gdn_lazy_fused3(&g);
            assert_eq!(
                m.len(),
                1,
                "expected 1 GdnLazyFused3 match (carried={carried})"
            );
            assert_eq!(m[0].spec.seq, 8);
            assert_eq!(m[0].spec.nk, 2);
            assert_eq!(m[0].spec.nv, 4);
            assert_eq!(m[0].spec.has_conv_carry, carried);

            let lowered = lower_qwen4_pure_ir(g);
            assert!(lowered.nodes().iter().any(
                |n| matches!(&n.op, Op::Custom { name, .. } if name == OP_METAL_GDN_LAZY_FUSED3)
            ));
            assert!(
                !lowered
                    .nodes()
                    .iter()
                    .any(|n| matches!(&n.op, Op::GatedDeltaNet { .. }))
            );

            let segs = segment(&lowered);
            let mps_count = segs
                .iter()
                .filter(|s| matches!(s, Segment::MpsGraph(_)))
                .count();
            assert_eq!(
                mps_count, 0,
                "GdnLazyFused3 lowered graph must not trigger MPSGraph splits"
            );
        }
    }

    #[test]
    fn gdn_batched_fused3_pure_ir_match_and_no_mps_splits() {
        let f = DType::F32;
        let batch = 8usize;
        let nk = 2usize;
        let nv = 4usize;
        let n = 128usize;
        let key_dim = nk * n;
        let val_dim = nv * n;
        let conv_dim = 2 * key_dim + val_dim;

        let mut g = Graph::new("qwen4_gdn_batched_pure_ir");
        let x = g.input("x", Shape::new(&[batch, 1, conv_dim], f));
        let conv_w = g.param("conv_w", Shape::new(&[conv_dim, 4], f));
        let alpha = g.input("alpha", Shape::new(&[batch, nv], f));
        let beta_pre = g.input("beta", Shape::new(&[batch, nv], f));
        let ssm_a = g.param("ssm_a", Shape::new(&[nv], f));
        let dt_bias = g.param("dt_bias", Shape::new(&[nv], f));
        let pad_mask = g.input("pad_mask", Shape::new(&[1, batch], f));
        let conv_st = g.input("conv_state", Shape::new(&[batch, 3, conv_dim], f));
        let scan_st = g.input("scan_state", Shape::new(&[batch, nv, n, n], f));

        let keep = g.add_node(
            Op::Reshape {
                new_shape: vec![batch as i64, 1],
            },
            vec![pad_mask],
            Shape::new(&[batch, 1], f),
        );
        let biased = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![alpha, dt_bias],
            Shape::new(&[batch, nv], f),
        );
        let sp = g.add_node(
            Op::Activation(Activation::Softplus),
            vec![biased],
            Shape::new(&[batch, nv], f),
        );
        let g_mul = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![ssm_a, sp],
            Shape::new(&[batch, nv], f),
        );
        let g_pad = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![g_mul, keep],
            Shape::new(&[batch, nv], f),
        );
        let gate_g = g.add_node(
            Op::Reshape {
                new_shape: vec![batch as i64, 1, nv as i64],
            },
            vec![g_pad],
            Shape::new(&[batch, 1, nv], f),
        );
        let b_sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![beta_pre],
            Shape::new(&[batch, nv], f),
        );
        let b_pad = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![b_sig, keep],
            Shape::new(&[batch, nv], f),
        );
        let beta = g.add_node(
            Op::Reshape {
                new_shape: vec![batch as i64, 1, nv as i64],
            },
            vec![b_pad],
            Shape::new(&[batch, 1, nv], f),
        );

        let padded = g.add_node(
            Op::Concat { axis: 1 },
            vec![conv_st, x],
            Shape::new(&[batch, 4, conv_dim], f),
        );
        let w2 = g.add_node(
            Op::Reshape {
                new_shape: vec![conv_dim as i64, 4],
            },
            vec![conv_w],
            Shape::new(&[conv_dim, 4], f),
        );
        let mut acc: Option<NodeId> = None;
        for j in 0..4 {
            let tap = g.add_node(
                Op::Narrow {
                    axis: 1,
                    start: j,
                    len: 1,
                },
                vec![w2],
                Shape::new(&[conv_dim, 1], f),
            );
            let tap3 = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, 1, conv_dim as i64],
                },
                vec![tap],
                Shape::new(&[1, 1, conv_dim], f),
            );
            let sl = g.add_node(
                Op::Narrow {
                    axis: 1,
                    start: j,
                    len: 1,
                },
                vec![padded],
                Shape::new(&[batch, 1, conv_dim], f),
            );
            let term = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![sl, tap3],
                Shape::new(&[batch, 1, conv_dim], f),
            );
            acc = Some(match acc {
                Some(prev) => g.add_node(
                    Op::Binary(BinaryOp::Add),
                    vec![prev, term],
                    Shape::new(&[batch, 1, conv_dim], f),
                ),
                None => term,
            });
        }
        let conv_raw = acc.unwrap();
        let next_conv = g.add_node(
            Op::Narrow {
                axis: 1,
                start: 1,
                len: 3,
            },
            vec![padded],
            Shape::new(&[batch, 3, conv_dim], f),
        );
        let silu = g.add_node(
            Op::Activation(Activation::Silu),
            vec![conv_raw],
            Shape::new(&[batch, 1, conv_dim], f),
        );
        let q_part = g.add_node(
            Op::Narrow {
                axis: 2,
                start: 0,
                len: key_dim,
            },
            vec![silu],
            Shape::new(&[batch, 1, key_dim], f),
        );
        let k_part = g.add_node(
            Op::Narrow {
                axis: 2,
                start: key_dim,
                len: key_dim,
            },
            vec![silu],
            Shape::new(&[batch, 1, key_dim], f),
        );
        let v_part = g.add_node(
            Op::Narrow {
                axis: 2,
                start: 2 * key_dim,
                len: val_dim,
            },
            vec![silu],
            Shape::new(&[batch, 1, val_dim], f),
        );
        let q4 = g.add_node(
            Op::Reshape {
                new_shape: vec![batch as i64, 1, nk as i64, n as i64],
            },
            vec![q_part],
            Shape::new(&[batch, 1, nk, n], f),
        );
        let k4 = g.add_node(
            Op::Reshape {
                new_shape: vec![batch as i64, 1, nk as i64, n as i64],
            },
            vec![k_part],
            Shape::new(&[batch, 1, nk, n], f),
        );
        let v4 = g.add_node(
            Op::Reshape {
                new_shape: vec![batch as i64, 1, nv as i64, n as i64],
            },
            vec![v_part],
            Shape::new(&[batch, 1, nv, n], f),
        );
        let ones = g.param("ones", Shape::new(&[n], f));
        let zb = g.param("zb", Shape::new(&[n], f));
        let q_n = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6 / n as f32,
            },
            vec![q4, ones, zb],
            Shape::new(&[batch, 1, nk, n], f),
        );
        let k_n = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6 / n as f32,
            },
            vec![k4, ones, zb],
            Shape::new(&[batch, 1, nk, n], f),
        );
        let inv = scalar_const(&mut g, 1.0 / (n as f32).sqrt());
        let q_l2 = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![q_n, inv],
            Shape::new(&[batch, 1, nk, n], f),
        );
        let k_l2 = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![k_n, inv],
            Shape::new(&[batch, 1, nk, n], f),
        );
        let q_rep = g.add_node(
            Op::Concat { axis: 2 },
            vec![q_l2, q_l2],
            Shape::new(&[batch, 1, nv, n], f),
        );
        let k_rep = g.add_node(
            Op::Concat { axis: 2 },
            vec![k_l2, k_l2],
            Shape::new(&[batch, 1, nv, n], f),
        );
        let y = g.add_node(
            Op::GatedDeltaNet {
                state_size: n,
                carry_state: true,
                gate_per_channel: false,
            },
            vec![q_rep, k_rep, v4, gate_g, beta, scan_st],
            Shape::new(&[batch, 1, nv, n], f),
        );
        g.set_outputs(vec![y, next_conv]);

        let m = pure_ir_match_gdn_lazy_fused3(&g);
        assert_eq!(m.len(), 1, "expected 1 batched GdnLazyFused3 match");
        assert_eq!(m[0].spec.batch, 8);
        assert_eq!(m[0].spec.seq, 1);
        assert_eq!(m[0].spec.write_conv_mode, 1);
        assert!(m[0].spec.has_pad);
        assert!(!m[0].spec.save_checkpoints);

        let lowered = lower_qwen4_pure_ir(g);
        assert!(lowered.nodes().iter().any(
            |n| matches!(&n.op, Op::Custom { name, .. } if name == OP_METAL_GDN_LAZY_FUSED3)
        ));
        assert!(
            !lowered
                .nodes()
                .iter()
                .any(|n| matches!(&n.op, Op::GatedDeltaNet { .. }))
        );
        let segs = segment(&lowered);
        let mps_count = segs
            .iter()
            .filter(|s| matches!(s, Segment::MpsGraph(_)))
            .count();
        assert_eq!(
            mps_count, 0,
            "batched GdnLazyFused3 lowered graph must not trigger MPSGraph splits"
        );
    }

    #[test]
    fn hc_collapse_pure_ir_match_q8_and_q6k_respects_apple8_bounds() {
        let f = DType::F32;
        for (scheme, m_rows) in [
            (QuantScheme::GgufQ8_0, 1usize),
            (QuantScheme::GgufQ6K, 8usize),
            (QuantScheme::GgufQ6K, 512usize),
        ] {
            let mut g = Graph::new("hc_collapse");
            let x = g.input("lo", Shape::new(&[m_rows, 256], f));
            let w_q = g.param("w_up", Shape::new(&[1024], DType::U8));
            let xn = g.input("xn", Shape::new(&[1, m_rows, 4, 2048], f));
            let gate = g.add_node(
                Op::DequantMatMul { scheme },
                vec![x, w_q],
                Shape::new(&[m_rows, 4 * 2048], f),
            );
            let sig = g.add_node(
                Op::Activation(Activation::Sigmoid),
                vec![gate],
                Shape::new(&[m_rows, 4 * 2048], f),
            );
            let xn_flat = g.add_node(
                Op::Reshape {
                    new_shape: vec![m_rows as i64, 4 * 2048],
                },
                vec![xn],
                Shape::new(&[m_rows, 4 * 2048], f),
            );
            let gated = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![xn_flat, sig],
                Shape::new(&[m_rows, 4 * 2048], f),
            );
            let gated4 = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, m_rows as i64, 4, 2048],
                },
                vec![gated],
                Shape::new(&[1, m_rows, 4, 2048], f),
            );
            let mean = g.add_node(
                Op::Reduce {
                    op: ReduceOp::Mean,
                    axes: vec![2],
                    keep_dim: false,
                },
                vec![gated4],
                Shape::new(&[1, m_rows, 2048], f),
            );
            g.set_outputs(vec![mean]);

            let matched = pure_ir_match_hc_collapse(&g);
            assert_eq!(matched.len(), 1);
            assert_eq!(matched[0].spec.m, m_rows);
            assert_eq!(matched[0].spec.k, 256);
            assert_eq!(matched[0].spec.d, 2048);
            assert_eq!(matched[0].spec.hc, 4);

            let lowered = lower_qwen4_pure_ir(g);
            assert!(
                lowered.nodes().iter().any(
                    |n| matches!(&n.op, Op::Custom { name, .. } if name == OP_METAL_HC_COLLAPSE)
                )
            );
        }

        // m = 4097 exceeds prefill collapse bound -> rejected.
        let mut g_big = Graph::new("hc_collapse_too_big");
        let x = g_big.input("lo", Shape::new(&[4097, 256], f));
        let w_q = g_big.param("w_up", Shape::new(&[1024], DType::U8));
        let xn = g_big.input("xn", Shape::new(&[1, 4097, 4, 2048], f));
        let gate = g_big.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![x, w_q],
            Shape::new(&[4097, 8192], f),
        );
        let sig = g_big.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![gate],
            Shape::new(&[4097, 8192], f),
        );
        let xn_flat = g_big.add_node(
            Op::Reshape {
                new_shape: vec![4097, 8192],
            },
            vec![xn],
            Shape::new(&[4097, 8192], f),
        );
        let gated = g_big.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![xn_flat, sig],
            Shape::new(&[4097, 8192], f),
        );
        let gated4 = g_big.add_node(
            Op::Reshape {
                new_shape: vec![1, 4097, 4, 2048],
            },
            vec![gated],
            Shape::new(&[1, 4097, 4, 2048], f),
        );
        let mean = g_big.add_node(
            Op::Reduce {
                op: ReduceOp::Mean,
                axes: vec![2],
                keep_dim: false,
            },
            vec![gated4],
            Shape::new(&[1, 4097, 2048], f),
        );
        g_big.set_outputs(vec![mean]);
        assert!(pure_ir_match_hc_collapse(&g_big).is_empty());
    }

    #[test]
    fn hc_combine_rms_norm_mix_pure_ir_match_two_and_single_proj() {
        let f = DType::F32;
        for two_projs in [true, false] {
            let mut g = Graph::new("hc_combine_mix");
            let res = g.input("res", Shape::new(&[1, 1, 4, 2048], f));
            let y = g.input("y", Shape::new(&[1, 1, 2048], f));
            let inj_raw = g.input("inj_raw", Shape::new(&[1, 4], f));
            let gamma = g.param("gamma", Shape::new(&[8192], f));
            let ones = g.param("ones", Shape::new(&[2048], f));
            let zeros = g.param("zeros", Shape::new(&[2048], f));
            let w0 = g.param("w0", Shape::new(&[1024], DType::U8));
            let inv_hc = scalar_const(&mut g, 0.25);
            let two = scalar_const(&mut g, 2.0);

            let inj_s = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![inj_raw, inv_hc],
                Shape::new(&[1, 4], f),
            );
            let inj_sig = g.add_node(
                Op::Activation(Activation::Sigmoid),
                vec![inj_s],
                Shape::new(&[1, 4], f),
            );
            let inj = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![inj_sig, two],
                Shape::new(&[1, 4], f),
            );
            let w4 = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, 1, 4, 1],
                },
                vec![inj],
                Shape::new(&[1, 1, 4, 1], f),
            );
            let y4 = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, 1, 1, 2048],
                },
                vec![y],
                Shape::new(&[1, 1, 1, 2048], f),
            );
            let placed = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![y4, w4],
                Shape::new(&[1, 1, 4, 2048], f),
            );
            let comb = g.add_node(
                Op::Binary(BinaryOp::Add),
                vec![res, placed],
                Shape::new(&[1, 1, 4, 2048], f),
            );
            let flat = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, 4, 2048],
                },
                vec![comb],
                Shape::new(&[1, 4, 2048], f),
            );
            let normed = g.add_node(
                Op::RmsNorm {
                    axis: -1,
                    eps: 1e-6,
                },
                vec![flat, ones, zeros],
                Shape::new(&[1, 4, 2048], f),
            );
            let g2 = g.add_node(
                Op::Reshape {
                    new_shape: vec![4, 2048],
                },
                vec![gamma],
                Shape::new(&[4, 2048], f),
            );
            let scaled = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![normed, g2],
                Shape::new(&[1, 4, 2048], f),
            );
            let norm_out = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, 8192],
                },
                vec![scaled],
                Shape::new(&[1, 8192], f),
            );
            let out0_raw = g.add_node(
                Op::DequantMatMul {
                    scheme: QuantScheme::GgufQ8_0,
                },
                vec![norm_out, w0],
                Shape::new(&[1, 64], f),
            );
            let out0_s = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![out0_raw, inv_hc],
                Shape::new(&[1, 64], f),
            );
            let out0 = g.add_node(
                Op::Activation(Activation::Silu),
                vec![out0_s],
                Shape::new(&[1, 64], f),
            );
            let mut outs = vec![comb, norm_out, out0];
            if two_projs {
                let w1 = g.param("w1", Shape::new(&[512], DType::U8));
                let out1 = g.add_node(
                    Op::DequantMatMul {
                        scheme: QuantScheme::GgufQ8_0,
                    },
                    vec![norm_out, w1],
                    Shape::new(&[1, 4], f),
                );
                outs.push(out1);
            }
            g.set_outputs(outs);

            let matched = pure_ir_match_hc_combine_rms_norm_mix(&g);
            assert_eq!(matched.len(), 1);
            assert_eq!(matched[0].spec.n0, 64);
            assert_eq!(matched[0].spec.n1, if two_projs { 4 } else { 0 });
            assert!((matched[0].spec.silu_scale0 - 0.25).abs() < 1e-6);

            let lowered = lower_qwen4_pure_ir(g);
            assert!(lowered.nodes().iter().any(|n| {
                matches!(&n.op, Op::Custom { name, .. } if name == OP_METAL_HC_COMBINE_RMS_NORM_MIX)
            }));
        }
    }

    #[test]
    fn hc_combine_rms_norm_mix_pure_ir_match_m8_gated_residual() {
        let f = DType::F32;
        let m = 8usize;
        for two_projs in [true, false] {
            let mut g = Graph::new("hc_combine_mix_m8");
            let res = g.input("res", Shape::new(&[1, m, 4, 2048], f));
            let y = g.input("y", Shape::new(&[1, m, 2048], f));
            let inj_raw = g.input("inj_raw", Shape::new(&[m, 4], f));
            let gamma = g.param("gamma", Shape::new(&[8192], f));
            let ones = g.param("ones", Shape::new(&[2048], f));
            let zeros = g.param("zeros", Shape::new(&[2048], f));
            let w0 = g.param("w0", Shape::new(&[1024], DType::U8));
            let inv_hc = scalar_const(&mut g, 0.25);
            let two = scalar_const(&mut g, 2.0);

            let inj_s = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![inj_raw, inv_hc],
                Shape::new(&[m, 4], f),
            );
            let inj_sig = g.add_node(
                Op::Activation(Activation::Sigmoid),
                vec![inj_s],
                Shape::new(&[m, 4], f),
            );
            let inj = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![inj_sig, two],
                Shape::new(&[m, 4], f),
            );
            let w4 = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, m as i64, 4, 1],
                },
                vec![inj],
                Shape::new(&[1, m, 4, 1], f),
            );
            let y4 = g.add_node(
                Op::Reshape {
                    new_shape: vec![1, m as i64, 1, 2048],
                },
                vec![y],
                Shape::new(&[1, m, 1, 2048], f),
            );
            let comb = g.add_node(
                Op::GatedResidual,
                vec![res, y4, w4],
                Shape::new(&[1, m, 4, 2048], f),
            );
            let flat = g.add_node(
                Op::Reshape {
                    new_shape: vec![m as i64, 4, 2048],
                },
                vec![comb],
                Shape::new(&[m, 4, 2048], f),
            );
            let normed = g.add_node(
                Op::RmsNorm {
                    axis: -1,
                    eps: 1e-6,
                },
                vec![flat, ones, zeros],
                Shape::new(&[m, 4, 2048], f),
            );
            let g2 = g.add_node(
                Op::Reshape {
                    new_shape: vec![4, 2048],
                },
                vec![gamma],
                Shape::new(&[4, 2048], f),
            );
            let scaled = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![normed, g2],
                Shape::new(&[m, 4, 2048], f),
            );
            let norm_out = g.add_node(
                Op::Reshape {
                    new_shape: vec![m as i64, 8192],
                },
                vec![scaled],
                Shape::new(&[m, 8192], f),
            );
            let out0_raw = g.add_node(
                Op::DequantMatMul {
                    scheme: QuantScheme::GgufQ8_0,
                },
                vec![norm_out, w0],
                Shape::new(&[m, 256], f),
            );
            let out0_s = g.add_node(
                Op::Binary(BinaryOp::Mul),
                vec![out0_raw, inv_hc],
                Shape::new(&[m, 256], f),
            );
            let out0 = g.add_node(
                Op::Activation(Activation::Silu),
                vec![out0_s],
                Shape::new(&[m, 256], f),
            );
            let mut outs = vec![comb, norm_out, out0];
            if two_projs {
                let w1 = g.param("w1", Shape::new(&[512], DType::U8));
                let out1 = g.add_node(
                    Op::DequantMatMul {
                        scheme: QuantScheme::GgufQ8_0,
                    },
                    vec![norm_out, w1],
                    Shape::new(&[m, 4], f),
                );
                outs.push(out1);
            }
            g.set_outputs(outs);

            let matched = pure_ir_match_hc_combine_rms_norm_mix(&g);
            assert_eq!(matched.len(), 1);
            assert_eq!(matched[0].spec.m, m);
            assert_eq!(matched[0].spec.n0, 256);
            assert_eq!(matched[0].spec.n1, if two_projs { 4 } else { 0 });
            assert!((matched[0].spec.silu_scale0 - 0.25).abs() < 1e-6);

            let lowered = lower_qwen4_pure_ir(g);
            assert!(lowered.nodes().iter().any(|n| {
                matches!(&n.op, Op::Custom { name, .. } if name == OP_METAL_HC_COMBINE_RMS_NORM_MIX)
            }));
        }
    }

    #[test]
    fn hc_combine_rms_norm_mix_pure_ir_match_m8_param_scalars() {
        let f = DType::F32;
        let m = 8usize;
        let mut g = Graph::new("hc_combine_mix_m8_param_scalars");
        let res = g.input("res", Shape::new(&[1, m, 4, 2048], f));
        let y = g.input("y", Shape::new(&[1, m, 2048], f));
        let inj_raw = g.input("inj_raw", Shape::new(&[m, 4], f));
        let gamma = g.param("gamma", Shape::new(&[8192], f));
        let ones = g.param("ones", Shape::new(&[2048], f));
        let zeros = g.param("zeros", Shape::new(&[2048], f));
        let w0 = g.param("w0", Shape::new(&[1024], DType::U8));
        let w1 = g.param("w1", Shape::new(&[512], DType::U8));
        let attn_inv_hc = g.param("blk.0.hc_attn.inv_hc", Shape::new(&[1], f));
        let attn_two = g.param("blk.0.hc_attn.two", Shape::new(&[1], f));
        let ffn_inv_hc = g.param("blk.0.hc_ffn.inv_hc", Shape::new(&[1], f));

        let inj_s = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![inj_raw, attn_inv_hc],
            Shape::new(&[m, 4], f),
        );
        let inj_sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![inj_s],
            Shape::new(&[m, 4], f),
        );
        let inj = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![inj_sig, attn_two],
            Shape::new(&[m, 4], f),
        );
        let w4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, 4, 1],
            },
            vec![inj],
            Shape::new(&[1, m, 4, 1], f),
        );
        let y4 = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, 1, 2048],
            },
            vec![y],
            Shape::new(&[1, m, 1, 2048], f),
        );
        let placed = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![y4, w4],
            Shape::new(&[1, m, 4, 2048], f),
        );
        let comb = g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![res, placed],
            Shape::new(&[1, m, 4, 2048], f),
        );
        let flat = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, 4, 2048],
            },
            vec![comb],
            Shape::new(&[m, 4, 2048], f),
        );
        let normed = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6,
            },
            vec![flat, ones, zeros],
            Shape::new(&[m, 4, 2048], f),
        );
        let g2 = g.add_node(
            Op::Reshape {
                new_shape: vec![4, 2048],
            },
            vec![gamma],
            Shape::new(&[4, 2048], f),
        );
        let scaled = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![normed, g2],
            Shape::new(&[m, 4, 2048], f),
        );
        let norm_out = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, 8192],
            },
            vec![scaled],
            Shape::new(&[m, 8192], f),
        );
        let out0_raw = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![norm_out, w0],
            Shape::new(&[m, 256], f),
        );
        let out0_s = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![out0_raw, ffn_inv_hc],
            Shape::new(&[m, 256], f),
        );
        let out0 = g.add_node(
            Op::Activation(Activation::Silu),
            vec![out0_s],
            Shape::new(&[m, 256], f),
        );
        let out1 = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![norm_out, w1],
            Shape::new(&[m, 4], f),
        );
        g.set_outputs(vec![comb, norm_out, out0, out1]);

        let matched = pure_ir_match_hc_combine_rms_norm_mix(&g);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].spec.m, 8);
        assert_eq!(matched[0].spec.n0, 256);
        assert_eq!(matched[0].spec.n1, 4);
        assert!((matched[0].spec.inv_hc - 0.25).abs() < 1e-6);
        assert!((matched[0].spec.silu_scale0 - 0.25).abs() < 1e-6);

        let lowered = lower_qwen4_pure_ir(g);
        assert!(lowered.nodes().iter().any(|n| {
            matches!(&n.op, Op::Custom { name, .. } if name == OP_METAL_HC_COMBINE_RMS_NORM_MIX)
        }));
        assert!(
            !lowered
                .nodes()
                .iter()
                .any(|n| matches!(&n.op, Op::RmsNorm { .. } | Op::DequantMatMul { .. }))
        );
    }

    #[test]
    fn wave13b_pillar4_hc_prefill_ir_match_and_lower() {
        let f = DType::F32;
        let m = 512usize;
        let mut g = Graph::new("hc_combine_prefill_m512");
        let res = g.input("res", Shape::new(&[1, m, 4, 2048], f));
        let y = g.input("y", Shape::new(&[1, m, 2048], f));
        let inj_raw = g.input("inj_raw", Shape::new(&[m, 4], f));
        let gamma = g.param("gamma", Shape::new(&[8192], f));
        let ones = g.param("ones", Shape::new(&[2048], f));
        let zeros = g.param("zeros", Shape::new(&[2048], f));
        let w0 = g.param("w0", Shape::new(&[1024], DType::U8));
        let inv_hc = scalar_const(&mut g, 0.25);
        let two = scalar_const(&mut g, 2.0);
        let scaled = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![inj_raw, inv_hc],
            Shape::new(&[m, 4], f),
        );
        let sig = g.add_node(
            Op::Activation(Activation::Sigmoid),
            vec![scaled],
            Shape::new(&[m, 4], f),
        );
        let w = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![sig, two],
            Shape::new(&[m, 4], f),
        );
        let w_s = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, 4, 1],
            },
            vec![w],
            Shape::new(&[1, m, 4, 1], f),
        );
        let y_s = g.add_node(
            Op::Reshape {
                new_shape: vec![1, m as i64, 1, 2048],
            },
            vec![y],
            Shape::new(&[1, m, 1, 2048], f),
        );
        let comb = g.add_node(
            Op::GatedResidual,
            vec![res, y_s, w_s],
            Shape::new(&[1, m, 4, 2048], f),
        );
        let flat = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, 4, 2048],
            },
            vec![comb],
            Shape::new(&[m, 4, 2048], f),
        );
        let normed = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6,
            },
            vec![flat, ones, zeros],
            Shape::new(&[m, 4, 2048], f),
        );
        let g2 = g.add_node(
            Op::Reshape {
                new_shape: vec![4, 2048],
            },
            vec![gamma],
            Shape::new(&[4, 2048], f),
        );
        let scaled_n = g.add_node(
            Op::Binary(BinaryOp::Mul),
            vec![normed, g2],
            Shape::new(&[m, 4, 2048], f),
        );
        let norm_out = g.add_node(
            Op::Reshape {
                new_shape: vec![m as i64, 8192],
            },
            vec![scaled_n],
            Shape::new(&[m, 8192], f),
        );
        let out0 = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ8_0,
            },
            vec![norm_out, w0],
            Shape::new(&[m, 64], f),
        );
        g.set_outputs(vec![comb, norm_out, out0]);

        let matched = pure_ir_match_hc_combine_rms_norm_mix(&g);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].spec.m, 512);
        assert_eq!(matched[0].spec.n0, 0);
        assert_eq!(matched[0].spec.n1, 0);
        assert!(matched[0].out0.is_none());

        let lowered = lower_qwen4_pure_ir(g);
        assert!(lowered.nodes().iter().any(|n| {
            matches!(&n.op, Op::Custom { name, .. } if name == OP_METAL_HC_COMBINE_RMS_NORM_MIX)
        }));
        assert!(
            lowered
                .nodes()
                .iter()
                .any(|n| matches!(&n.op, Op::DequantMatMul { .. }))
        );
        assert!(
            !lowered
                .nodes()
                .iter()
                .any(|n| matches!(&n.op, Op::RmsNorm { .. }))
        );
    }
}
