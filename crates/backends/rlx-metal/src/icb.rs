// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Indirect Command Buffer support — pre-encode thunks once at compile
//! time, re-submit on every forward pass.
//!
//! **Status: working, opt-in (`RLX_USE_ICB=1`), off by default.**
//!
//! Phase C trace data (`RLX_METAL_TRACE=1`) showed the per-run cost on
//! Apple Silicon splits as encode (5–25 µs) + commit (5 µs) +
//! wait_until_completed (150–200 µs). ICB attacks `encode`; the actual
//! bottleneck is `wait`, addressed by `commit_no_wait` / `run_pipelined`
//! in `backend.rs` instead. ICB buys ~10–20 µs, which is small relative to
//! pipelining — hence opt-in rather than default.
//!
//! This was previously recorded as blocked on an Apple-platform fault in
//! `set_compute_pipeline_state`. That diagnosis was wrong. The real defect
//! was ABI drift: this file binds kernel buffers *by index*, the MSL
//! signatures in `kernels.rs` moved (several kernels went from a
//! `device float*` already offset to the data, to an arena base plus
//! explicit `ulong` byte offsets), and nothing checks the two agree. A
//! stale index leaves the kernel's `len` unbound; it reads 0, every thread
//! returns at `if (gid >= len)`, and the command buffer completes with no
//! error having written nothing.
//!
//! **So: when adding or re-binding a kernel here, read its signature in
//! `kernels.rs` first — a wrong index is not a compile error, not a crash,
//! and not even a GPU fault.** `tests/icb_parity.rs` guards the encoders it
//! covers by asserting on values and rejecting an all-zero result.
//!
//! Standard pattern: every `enc.set_pipeline + enc.set_buffer + enc.dispatch`
//! call costs ~1–5 µs of CPU-side encoding overhead. For a 12-layer BERT
//! that's 60–120 dispatches × 1–5 µs = 60–600 µs per forward of just
//! encoding work, before any GPU compute starts. Pre-encoding once and
//! re-submitting via `execute_commands_in_buffer` cuts this to a single
//! submit cost.
//!
//! ICB constraints we satisfy:
//!   - `MTLIndirectCommandType::ConcurrentDispatch` on the descriptor;
//!     `set_barrier()` per command for serial semantics.
//!   - `set_inherit_buffers(false)` + per-command `set_kernel_buffer`.
//!   - At execute time: `useResource:usage:` on the outer compute encoder
//!     for the arena and constants buffer (else the GPU faults — required
//!     when buffers don't inherit from the encoder).
//!   - `IcbKernels`: pipelines rebuilt with
//!     `set_support_indirect_command_buffers(true)`. The regular
//!     `Kernels` pipelines lack the flag and segfault when bound to an
//!     `IndirectComputeCommand`.
//!   - No `setBytes:` — kernels' inline constants (`m`, `n`, `len`,
//!     `eps`) live in one shared "constants" `MTLBuffer` (one slot per
//!     command, 64 B / cmd).
//!   - MPS calls (`MPSMatrixMultiplication.encodeToCommandBuffer`)
//!     internally allocate their own compute encoders — they cannot live
//!     in an ICB. The runtime path would keep them on the lazy compute
//!     encoder, executing ICB segments and MPS calls in interleaved order.
//!
//! Coverage caveat: `tests/icb_parity.rs` exercises `ActivationInPlace`,
//! `BinaryFull` and (by construction) the arena-base binding form. The
//! `BiasAdd`, `Copy`, `LayerNorm`, `FusedResidualLN`, `Narrow` and `Rope`
//! encoders were corrected by reading their kernel signatures, but are not
//! yet asserted against a reference — extend the test before relying on them.

use crate::mtl::{
    Buffer, ComputeCommandEncoderRef, ComputePipelineDescriptor, ComputePipelineState, Device,
    IndirectCommandBuffer, IndirectCommandBufferDescriptor, MTLIndirectCommandType,
    MTLResourceOptions, MTLSize, NSRange,
};
use objc::{msg_send, sel, sel_impl};
use std::sync::OnceLock;

use crate::thunk::Thunk;

/// ICB-compatible pipeline states. Recompiled with
/// `supportIndirectCommandBuffers=true` — the regular pipelines built by
/// `kernels()` have the flag off and segfault when bound to an
/// `IndirectComputeCommand`.
pub struct IcbKernels {
    pub bias_add: ComputePipelineState,
    pub gelu_inplace: ComputePipelineState,
    pub silu_inplace: ComputePipelineState,
    pub tanh_inplace: ComputePipelineState,
    pub fused_swiglu: ComputePipelineState,
    pub elem_add: ComputePipelineState,
    pub elem_mul: ComputePipelineState,
    pub copy_f32: ComputePipelineState,
    pub layer_norm: ComputePipelineState,
    pub fused_residual_ln: ComputePipelineState,
    pub narrow_lastax: ComputePipelineState,
    pub rope: ComputePipelineState,
    pub gated_delta_net_sg: ComputePipelineState,
    pub q8_0_mm_gate_up_swiglu_m8: ComputePipelineState,
    pub qwen4_gdn_lazy_fused3: ComputePipelineState,
    pub qwen4_gdn_batched_fused3: ComputePipelineState,
    pub qwen4_gdn_lazy_ring_fused3: ComputePipelineState,
    pub qwen4_gdn_lazy_ring_fused3_m8: ComputePipelineState,
    pub qwen4_gdn_gated_rms_norm: ComputePipelineState,
    pub qwen4_hc_collapse_q8_0: ComputePipelineState,
    pub qwen4_hc_collapse_q8_0_mma: ComputePipelineState,
    pub qwen4_hc_collapse_q8_0_mma_m16: ComputePipelineState,
    pub qwen4_hc_collapse_q6_k: ComputePipelineState,
    pub qwen4_hc_collapse_q6_k_mma: ComputePipelineState,
    pub qwen4_hc_collapse_prefill_q8_0: ComputePipelineState,
    pub qwen4_hc_collapse_prefill_q6_k: ComputePipelineState,
    pub qwen4_hc_combine_rms_norm_mix_q8_0: ComputePipelineState,
    pub qwen4_hc_combine_rms_norm_m8: ComputePipelineState,
    pub qwen4_hc_mix_q8_0_m8: ComputePipelineState,
    pub qwen4_hc_mix_q8_0_m1: ComputePipelineState,
    pub qwen4_hc_mix_q8_0_m8_mma_sk: ComputePipelineState,
    pub qwen4_hc_mix_q8_0_m16_mma_sk: ComputePipelineState,
    pub qwen4_hc_mix_q8_0_m8_reduce: ComputePipelineState,
    pub qwen4_qsa_pool_blocks: ComputePipelineState,
    pub qwen4_qsa_score_blocks: ComputePipelineState,
    pub qwen4_qsa_select_topk: ComputePipelineState,
    pub qwen4_kv_quantize_q8: ComputePipelineState,
    pub qwen4_kv_attend_q8_warp: ComputePipelineState,
    pub qwen4_kv_attend_q8_split: ComputePipelineState,
    pub qwen4_kv_attend_q8_warp_gqa4: ComputePipelineState,
    pub qwen4_kv_attend_q8_split_gqa4: ComputePipelineState,
    pub sdpa_verify_m8_partial_d256: ComputePipelineState,
    pub sdpa_verify_m8_partial_d256_h4: ComputePipelineState,
    pub sdpa_verify_m8_combine_d256: ComputePipelineState,
    pub sdpa_decode_m1_partial_hd_256: ComputePipelineState,
    pub sdpa_decode_m1_combine_256: ComputePipelineState,
    pub sdpa_prefill_hd256: ComputePipelineState,
}

unsafe impl Send for IcbKernels {}
unsafe impl Sync for IcbKernels {}

impl IcbKernels {
    fn new(dev: &Device, library: &crate::mtl::LibraryRef) -> Self {
        let trace = rlx_ir::env::flag("RLX_ICB_TRACE");
        let make = |name: &str| -> ComputePipelineState {
            let f = library.get_function(name, None).expect(name);
            let desc = ComputePipelineDescriptor::new();
            // Set the support flag *first*, then the compute function — some
            // Apple-runtime variants validate the function against descriptor
            // properties at set time.
            desc.set_support_indirect_command_buffers(true);
            desc.set_compute_function(Some(&f));
            // Sanity: confirm the flag actually stuck on the descriptor.
            let flag = desc.support_indirect_command_buffers();
            if trace {
                eprintln!("[icb-kernels] {name}: support_icb={flag}");
            }
            dev.new_compute_pipeline_state(&desc).expect(name)
        };
        Self {
            bias_add: make("bias_add"),
            gelu_inplace: make("gelu_inplace"),
            silu_inplace: make("silu_inplace"),
            tanh_inplace: make("tanh_inplace"),
            fused_swiglu: make("fused_swiglu"),
            elem_add: make("elem_add"),
            elem_mul: make("elem_mul"),
            copy_f32: make("copy_f32"),
            layer_norm: make("layer_norm"),
            fused_residual_ln: make("fused_residual_ln"),
            narrow_lastax: make("narrow_lastax"),
            rope: make("rope"),
            gated_delta_net_sg: make("gated_delta_net_sg"),
            q8_0_mm_gate_up_swiglu_m8: make("q8_0_mm_gate_up_swiglu_m8"),
            qwen4_gdn_lazy_fused3: make("qwen4_gdn_lazy_fused3"),
            qwen4_gdn_batched_fused3: make("qwen4_gdn_batched_fused3"),
            qwen4_gdn_lazy_ring_fused3: make("qwen4_gdn_lazy_ring_fused3"),
            qwen4_gdn_lazy_ring_fused3_m8: make("qwen4_gdn_lazy_ring_fused3_m8"),
            qwen4_gdn_gated_rms_norm: make("qwen4_gdn_gated_rms_norm"),
            qwen4_hc_collapse_q8_0: make("qwen4_hc_collapse_q8_0"),
            qwen4_hc_collapse_q8_0_mma: make("qwen4_hc_collapse_q8_0_mma"),
            qwen4_hc_collapse_q8_0_mma_m16: make("qwen4_hc_collapse_q8_0_mma_m16"),
            qwen4_hc_collapse_q6_k: make("qwen4_hc_collapse_q6_k"),
            qwen4_hc_collapse_q6_k_mma: make("qwen4_hc_collapse_q6_k_mma"),
            qwen4_hc_collapse_prefill_q8_0: make("qwen4_hc_collapse_prefill_q8_0"),
            qwen4_hc_collapse_prefill_q6_k: make("qwen4_hc_collapse_prefill_q6_k"),
            qwen4_hc_combine_rms_norm_mix_q8_0: make("qwen4_hc_combine_rms_norm_mix_q8_0"),
            qwen4_hc_combine_rms_norm_m8: make("qwen4_hc_combine_rms_norm_m8"),
            qwen4_hc_mix_q8_0_m8: make("qwen4_hc_mix_q8_0_m8"),
            qwen4_hc_mix_q8_0_m1: make("qwen4_hc_mix_q8_0_m1"),
            qwen4_hc_mix_q8_0_m8_mma_sk: make("qwen4_hc_mix_q8_0_m8_mma_sk"),
            qwen4_hc_mix_q8_0_m16_mma_sk: make("qwen4_hc_mix_q8_0_m16_mma_sk"),
            qwen4_hc_mix_q8_0_m8_reduce: make("qwen4_hc_mix_q8_0_m8_reduce"),
            qwen4_qsa_pool_blocks: make("qwen4_qsa_pool_blocks"),
            qwen4_qsa_score_blocks: make("qwen4_qsa_score_blocks"),
            qwen4_qsa_select_topk: make("qwen4_qsa_select_topk"),
            qwen4_kv_quantize_q8: make("qwen4_kv_quantize_q8"),
            qwen4_kv_attend_q8_warp: make("qwen4_kv_attend_q8_warp"),
            qwen4_kv_attend_q8_split: make("qwen4_kv_attend_q8_split"),
            qwen4_kv_attend_q8_warp_gqa4: make("qwen4_kv_attend_q8_warp_gqa4"),
            qwen4_kv_attend_q8_split_gqa4: make("qwen4_kv_attend_q8_split_gqa4"),
            sdpa_verify_m8_partial_d256: make("sdpa_verify_m8_partial_d256"),
            sdpa_verify_m8_partial_d256_h4: make("sdpa_verify_m8_partial_d256_h4"),
            sdpa_verify_m8_combine_d256: make("sdpa_verify_m8_combine_d256"),
            sdpa_decode_m1_partial_hd_256: make("sdpa_decode_m1_partial_hd_256"),
            sdpa_decode_m1_combine_256: make("sdpa_decode_m1_combine_256"),
            sdpa_prefill_hd256: make("sdpa_prefill_hd256"),
        }
    }
}

/// Get-or-init ICB kernels. Builds on first access from the same MSL
/// source as the regular `kernels()`.
pub fn icb_kernels() -> &'static IcbKernels {
    static K: OnceLock<IcbKernels> = OnceLock::new();
    K.get_or_init(|| {
        use crate::device::metal_device;
        let dev = metal_device().expect("Metal device required");
        let opts = crate::mtl::CompileOptions::new();
        // Use the FULLY-ASSEMBLED source (placeholders like `@@RLX_SCALAR_ACT_FNS@@`
        // substituted with the generated `rlx_gelu_scalar` / `rlx_pow_scalar` / …
        // helper bodies) — the same source the regular `kernels()` compiles. The raw
        // `RLX_KERNELS_MSL` const still has the markers, so ICB kernels referencing
        // those helpers failed to compile ("use of undeclared identifier").
        let library = dev
            .device
            .new_library_with_source(&crate::kernels::msl_source(), &opts)
            .expect("MSL compilation for ICB kernels failed");
        IcbKernels::new(&dev.device, &library)
    })
}

/// One ICB segment of pre-encoded compute commands. Built at compile time;
/// at runtime, the outer compute encoder calls `execute_commands_in_buffer`
/// over the recorded range and the GPU schedules them all in one shot.
pub struct AltNoSplitkIcb {
    pub icb: IndirectCommandBuffer,
    pub command_count: u64,
    pub constants: Buffer,
    pub mask_checks: Vec<(usize, u32, u32)>,
}

impl AltNoSplitkIcb {
    pub fn all_masks_within_256(&self, arena: &Buffer) -> bool {
        for &(mask_off, seq, cap) in &self.mask_checks {
            if !crate::pure_ir_match::mask_within_256(arena, mask_off, seq, cap) {
                return false;
            }
        }
        true
    }
}

pub struct IcbSegment {
    pub icb: IndirectCommandBuffer,
    pub command_count: u64,
    /// Backing buffer for kernels' inline constants (m, n, len, eps, ...).
    /// Kept alive for the lifetime of the segment.
    pub constants: Buffer,
    /// Optional non-split-K ICB selected at runtime when every RelBiasGqa mask
    /// has `live_cap <= 256` (avoids 24x extra reduce dispatches/barriers on short context).
    pub alt_no_splitk: Option<AltNoSplitkIcb>,
    /// Buffers the recorded commands bind that are neither the arena nor the
    /// constants, held by static storage (the coalesced `gate_down`'s scratch):
    /// residency must be declared for them too.
    pub resources: Vec<&'static Buffer>,
    /// Buffers the segment itself keeps alive: one-time transposes and
    /// worklists, shared with the op's cache.
    pub owned: Vec<std::sync::Arc<Buffer>>,
    /// External GPU input buffers bound by recorded commands (`SHARED_INPUT_TAG`);
    /// residency must be declared in `execute_on`.
    pub shared_input_buffers: Vec<Buffer>,
    /// Bit-exact BF16 shadow buffer (`BF16_SHADOW_TAG`) bound by recorded
    /// `Thunk::Sgemm { b_bf16: true }` commands; declared read-only in `execute_on`.
    pub bf16_shadow_buffer: Option<Buffer>,
    /// Weight transposes this segment builds on the device before its first
    /// execution after a bind (see [`DownTranspose`]).
    pub down_transposes: Vec<DownTranspose>,
    pub q8_repacks: Vec<Q8ColRepack>,
    pub q5k_q8a_repacks: Vec<Q8ColRepack>,
    pub q4k_q8a_repacks: Vec<Q8ColRepack>,
    pub q4k_af4h_repacks: Vec<Q4kAf4hRepack>,
    pub q5k_af5h_repacks: Vec<Q5kAf5hRepack>,
    pub head1b_builds: Vec<Q8ColRepack>,
    pub f32w_f16_repacks: Vec<F32wF16Repack>,
    /// True until [`Self::flush_down_transposes`] has run for the weights now
    /// resident. `set_param` sets it again through
    /// `MetalExecutable::invalidate_baked_weight_packs`.
    pub down_t_dirty: std::cell::Cell<bool>,
}

/// One device-side weight transpose a segment runs before its first execution.
///
/// An ICB is encoded at compile time, when the arena still holds zeros, so a
/// transposed weight cannot be read from it then (Pass-3b WS-3). The segment
/// therefore records the gate against a Private buffer and rebuilds that buffer
/// from the live arena here, once per bind — the `ink2_gate_down_transpose`
/// dispatch `RLX_METAL_CONCURRENT`-serialised per-op path caches on the host.
pub struct Q8ColRepack {
    pub src_off: usize,
    pub src_is_weight: bool,
    pub dst: std::sync::Arc<Buffer>,
    pub dst_off: u64,
    pub k_dim: u32,
    pub n_dim: u32,
}

pub struct Q4kAf4hRepack {
    pub src_off: usize,
    pub src_is_weight: bool,
    pub dst: std::sync::Arc<Buffer>,
    pub dst_off: u64,
    pub plane1_off: u64,
    pub k_dim: u32,
    pub n_dim: u32,
}

pub struct Q5kAf5hRepack {
    pub src_off: usize,
    pub src_is_weight: bool,
    pub dst: std::sync::Arc<Buffer>,
    pub dst_off: u64,
    pub plane1_off: u64,
    pub plane2_off: u64,
    pub k_dim: u32,
    pub n_dim: u32,
}

pub struct F32wF16Repack {
    pub src_off: usize,
    pub dst: std::sync::Arc<Buffer>,
    pub dst_off: u64,
    pub len: u32,
}

pub struct DownTranspose {
    /// Arena byte offset of the source (`down`, `[2·H, rank]` f32).
    pub src_off: usize,
    /// True when `src_off` indexes `weight_buffer` instead of `arena`.
    pub src_is_weight: bool,
    /// Destination, `[rank, 2·H]` f32, `StorageModePrivate`.
    pub dst: std::sync::Arc<Buffer>,
    /// Byte offset inside `dst`.
    pub dst_off: u64,
    /// Rows of the source (`2·H`), as the transpose's grid wants it.
    pub h: u32,
    /// Columns of the source.
    pub rank: u32,
}

unsafe impl Send for IcbSegment {}
unsafe impl Sync for IcbSegment {}

/// MTLResourceUsage bitflags (from `<Metal/MTLResource.h>`).
const RESOURCE_USAGE_READ: u64 = 1 << 0;
const RESOURCE_USAGE_WRITE: u64 = 1 << 1;

impl IcbSegment {
    /// Issue the segment onto a live compute encoder.
    ///
    /// Two non-obvious calls are required when `inherit_buffers=false`:
    ///   1. `use_resource:usage:` — tells the executing encoder about every
    ///      MTLBuffer the ICB will touch, so resource residency / hazard
    ///      tracking work. Without this, the GPU faults when commands try
    ///      to access the buffer.
    ///   2. The selector for `executeCommandsInBuffer:withRange:` is on
    ///      `MTLComputeCommandEncoder` but metal-rs 0.30 only exposes it on
    ///      `RenderCommandEncoder`, so we drop to objc.
    pub fn execute_on(
        &self,
        enc: &ComputeCommandEncoderRef,
        arena: &Buffer,
        weight_buffer: Option<&Buffer>,
    ) {
        let (icb_ref, cmd_count, const_ref): (
            &crate::mtl::IndirectCommandBufferRef,
            u64,
            &crate::mtl::BufferRef,
        ) = if let Some(ref alt) = self.alt_no_splitk
            && alt.all_masks_within_256(arena)
        {
            (&alt.icb, alt.command_count, &alt.constants)
        } else {
            (&self.icb, self.command_count, &self.constants)
        };
        if cmd_count == 0 {
            return;
        }
        unsafe {
            let _: () = msg_send![enc, useResource: const_ref
                usage: RESOURCE_USAGE_READ];
            if let Some(wb) = weight_buffer {
                let _: () = msg_send![enc, useResource: (wb as &crate::mtl::BufferRef)
                    usage: RESOURCE_USAGE_READ];
            }
            if let Some(sb) = &self.bf16_shadow_buffer {
                let _: () = msg_send![enc, useResource: (sb as &crate::mtl::BufferRef)
                    usage: RESOURCE_USAGE_READ];
            }
            let mut rw: Vec<*const crate::mtl::BufferRef> = Vec::with_capacity(
                1 + self.resources.len() + self.owned.len() + self.shared_input_buffers.len(),
            );
            rw.push(arena as &crate::mtl::BufferRef as *const _);
            for buf in &self.resources {
                rw.push(*buf as &crate::mtl::BufferRef as *const _);
            }
            for buf in &self.owned {
                rw.push(&**buf as &crate::mtl::BufferRef as *const _);
            }
            for buf in &self.shared_input_buffers {
                rw.push(buf as &crate::mtl::BufferRef as *const _);
            }
            let _: () = msg_send![enc,
                useResources: rw.as_ptr()
                count: rw.len()
                usage: (RESOURCE_USAGE_READ | RESOURCE_USAGE_WRITE)];
            let range = NSRange {
                location: 0,
                length: cmd_count,
            };
            let _: () = msg_send![enc,
                executeCommandsInBuffer: icb_ref
                withRange: range];
        }
    }

    /// Build this segment's transposed weights on the device, once per bind.
    ///
    /// Called on the encoder before the segment itself. Each transposed buffer
    /// is declared resident here too: these dispatches precede
    /// [`Self::execute_on`]'s own declarations, so the GPU would not otherwise
    /// be told the encoder touches them.
    pub fn flush_down_transposes(
        &self,
        enc: &ComputeCommandEncoderRef,
        arena: &Buffer,
        weight_buffer: Option<&Buffer>,
    ) {
        if !self.down_t_dirty.get()
            || (self.down_transposes.is_empty()
                && self.q8_repacks.is_empty()
                && self.q5k_q8a_repacks.is_empty()
                && self.q4k_q8a_repacks.is_empty()
                && self.q4k_af4h_repacks.is_empty()
                && self.q5k_af5h_repacks.is_empty()
                && self.head1b_builds.is_empty()
                && self.f32w_f16_repacks.is_empty())
        {
            return;
        }
        unsafe {
            use objc::{msg_send, runtime::Object, sel, sel_impl};
            let arena_ref: &crate::mtl::BufferRef = arena;
            let _: () = msg_send![enc, useResource: arena_ref
                usage: (RESOURCE_USAGE_READ | RESOURCE_USAGE_WRITE)];
            if let Some(wb) = weight_buffer {
                let wb_ref: &crate::mtl::BufferRef = wb;
                let _: () = msg_send![enc, useResource: wb_ref
                    usage: RESOURCE_USAGE_READ];
            }
            let mut seen_ptrs: Vec<*const crate::mtl::BufferRef> = Vec::new();
            for t in &self.down_transposes {
                let d: &crate::mtl::BufferRef = &t.dst;
                let dp = d as *const crate::mtl::BufferRef;
                if !seen_ptrs.contains(&dp) {
                    seen_ptrs.push(dp);
                }
            }
            for r in self
                .q8_repacks
                .iter()
                .chain(self.q5k_q8a_repacks.iter())
                .chain(self.q4k_q8a_repacks.iter())
                .chain(self.head1b_builds.iter())
            {
                let d: &crate::mtl::BufferRef = &r.dst;
                let dp = d as *const crate::mtl::BufferRef;
                if !seen_ptrs.contains(&dp) {
                    seen_ptrs.push(dp);
                }
            }
            for r in &self.q4k_af4h_repacks {
                let d: &crate::mtl::BufferRef = &r.dst;
                let dp = d as *const crate::mtl::BufferRef;
                if !seen_ptrs.contains(&dp) {
                    seen_ptrs.push(dp);
                }
            }
            for r in &self.q5k_af5h_repacks {
                let d: &crate::mtl::BufferRef = &r.dst;
                let dp = d as *const crate::mtl::BufferRef;
                if !seen_ptrs.contains(&dp) {
                    seen_ptrs.push(dp);
                }
            }
            for r in &self.f32w_f16_repacks {
                let d: &crate::mtl::BufferRef = &r.dst;
                let dp = d as *const crate::mtl::BufferRef;
                if !seen_ptrs.contains(&dp) {
                    seen_ptrs.push(dp);
                }
            }
            if !seen_ptrs.is_empty() {
                let _: () = msg_send![enc,
                    useResources: seen_ptrs.as_ptr()
                    count: seen_ptrs.len()
                    usage: (RESOURCE_USAGE_READ | RESOURCE_USAGE_WRITE)];
            }
            if !self.down_transposes.is_empty() {
                crate::pure_ir_match::encode_down_transposes(
                    enc,
                    arena,
                    weight_buffer,
                    &self.down_transposes,
                );
            }
            if !self.q8_repacks.is_empty() {
                encode_q8_col_repacks(enc, arena, weight_buffer, &self.q8_repacks);
            }
            if !self.q5k_q8a_repacks.is_empty() {
                let kk = crate::kernels::kernels();
                encode_kquant_q8a_repacks(
                    &kk.q5k_repack_q8a,
                    enc,
                    arena,
                    weight_buffer,
                    &self.q5k_q8a_repacks,
                );
            }
            if !self.q4k_q8a_repacks.is_empty() {
                let kk = crate::kernels::kernels();
                encode_kquant_q8a_repacks(
                    &kk.q4k_repack_q8a,
                    enc,
                    arena,
                    weight_buffer,
                    &self.q4k_q8a_repacks,
                );
            }
            if !self.q4k_af4h_repacks.is_empty() {
                let kk = crate::kernels::kernels();
                encode_q4k_af4h_repacks(
                    &kk.q4k_repack_af4h,
                    enc,
                    arena,
                    weight_buffer,
                    &self.q4k_af4h_repacks,
                );
            }
            if !self.q5k_af5h_repacks.is_empty() {
                let kk = crate::kernels::kernels();
                encode_q5k_af5h_repacks(
                    &kk.q5k_repack_af5h,
                    enc,
                    arena,
                    weight_buffer,
                    &self.q5k_af5h_repacks,
                );
            }
            if !self.head1b_builds.is_empty() {
                encode_head1b_builds(enc, arena, weight_buffer, &self.head1b_builds);
            }
            if !self.f32w_f16_repacks.is_empty() {
                encode_f32w_f16_repacks(enc, weight_buffer, &self.f32w_f16_repacks);
            }
            // The segment's first command reads what the transposes/repacks wrote.
            let obj = enc as *const ComputeCommandEncoderRef as *mut Object;
            let _: () = msg_send![obj, memoryBarrierWithScope: 1u64];
        }
        self.down_t_dirty.set(false);
    }
}

fn thunk_kind(t: &Thunk) -> &'static str {
    match t {
        Thunk::Nop => "Nop",
        Thunk::Cast { .. } => "Cast",
        Thunk::Sgemm { .. } => "Sgemm",
        Thunk::FusedMmBiasAct { .. } => "FusedMmBiasAct",
        Thunk::BiasAdd { .. } => "BiasAdd",
        Thunk::ActivationInPlace { .. } => "ActivationInPlace",
        Thunk::BinaryFull { .. } => "BinaryFull",
        Thunk::Copy { .. } => "Copy",
        Thunk::LayerNorm { .. } => "LayerNorm",
        Thunk::RmsNorm { .. } => "RmsNorm",
        Thunk::Softmax { .. } => "Softmax",
        Thunk::SoftmaxAdd { .. } => "SoftmaxAdd",
        Thunk::SoftmaxCrossEntropyDense { .. } => "SoftmaxCrossEntropy",
        Thunk::Reduce { .. } => "Reduce",
        Thunk::Gather { .. } => "Gather",
        Thunk::GatherAxis { .. } => "GatherAxis",
        Thunk::Narrow { .. } => "Narrow",
        Thunk::Transpose { .. } => "Transpose",
        Thunk::Concat { .. } => "Concat",
        Thunk::BinaryBroadcast { .. } => "BinaryBroadcast",
        Thunk::Attention { .. } => "Attention",
        Thunk::Rope { .. } => "Rope",
        Thunk::FusedResidualLN { .. } => "FusedResidualLN",
        Thunk::GatedDeltaNet { .. } => "GatedDeltaNet",
        Thunk::Qwen4GdnLazyFused3 { .. } => "Qwen4GdnLazyFused3",
        Thunk::Qwen4GdnLazyRingFused3 { .. } => "Qwen4GdnLazyRingFused3",
        Thunk::Qwen4GdnGatedRmsNorm { .. } => "Qwen4GdnGatedRmsNorm",
        Thunk::Qwen4HcCollapse { .. } => "Qwen4HcCollapse",
        Thunk::Qwen4HcCombineRmsNormMix { .. } => "Qwen4HcCombineRmsNormMix",
        Thunk::Qwen4QsaAppendAndSelect { .. } => "Qwen4QsaAppendAndSelect",
        Thunk::Qwen4KvQuantizeQ8 { .. } => "Qwen4KvQuantizeQ8",
        Thunk::Qwen4KvQ8Attend { .. } => "Qwen4KvQ8Attend",
        Thunk::MoeGateUpSwiGluGguf { .. } => "MoeGateUpSwiGluGguf",
        Thunk::Q8_0GateUpSwiGluM8 { .. } => "Q8_0GateUpSwiGluM8",
        Thunk::Q6kHead1bArgmax { .. } => "Q6kHead1bArgmax",
        _ => "Other",
    }
}

/// Per-thunk classification. ICB-friendly thunks compile into the
/// IndirectCommandBuffer; everything else (matmul variants, MPS, anything
/// that needs a separate encoder) is run inline by the existing path.
///
/// Currently F32 only — IcbKernels holds f32 pipelines. f16 thunks return
/// false so they take the per-op path where the dt-aware encoder picks
/// the `_h` kernel variant. Adding f16 ICB pipelines is a follow-up.
pub(crate) fn icb_concat_is_baked(t: &Thunk) -> bool {
    matches!(
        t,
        Thunk::Concat {
            weight_const: true,
            dst,
            inputs,
            ..
        } if !crate::thunk::is_weight_off(*dst)
            && !inputs.iter().any(|(o, _)| crate::thunk::is_weight_off(*o))
    ) && rlx_opt::memory::static_weight_pack_skip_enabled()
        && rlx_ir::env::flag_or("RLX_QWEN3_BAKE_WEIGHTS", true)
}

pub(crate) fn is_icb_compatible(t: &Thunk, has_weight: bool) -> bool {
    icb_cmd_count(t, has_weight).is_some()
}

/// How many indirect commands one thunk records, or `None` when it must take
/// the per-op path.
///
/// Every arm below records exactly ONE command. A thunk that needs several
/// (a mid-axis `Concat` with one dispatch per segment) must return its real
/// count here AND be handled by `build_segment`'s capacity arithmetic before
/// it is added; until then it stays per-op rather than risk overrunning the
/// ICB's command capacity or the constants buffer.
pub(crate) fn icb_cmd_count(t: &Thunk, has_weight: bool) -> Option<u64> {
    use crate::thunk::HalfFlag;
    use rlx_ir::quant::QuantScheme;
    let f32_dt = |dt: &HalfFlag| matches!(dt, HalfFlag::F32);
    // A weight-tagged operand only resolves when the executable has a weight
    // buffer; without one the per-op encoder copies it into the arena.
    let weight_ok = |off: &usize| !crate::thunk::is_weight_off(*off) || has_weight;
    // An `MTLIndirectComputeCommand` binds with a 32-bit offset: a tensor at or
    // past 4 GiB truncates. Every arm that still passes a nonzero offset to
    // `set_kernel_buffer` must refuse such an operand so the thunk falls back to
    // the per-op encoder instead of reading the wrong bytes. (The GEMV and
    // dequant arms pass `ulong` offsets in the constants slice and are exempt.)
    let off_ok = |off: &usize| {
        !crate::thunk::is_weight_off(*off)
            && !crate::thunk::is_shared_input_off(*off)
            && *off < (1usize << 32)
    };
    let shared_ok = |off: &usize| {
        !crate::thunk::is_weight_off(*off) && crate::thunk::raw_off(*off) < (1usize << 32)
    };
    let cfg = crate::runtime_config();
    match t {
        // `bias_add` is in-place; when `src != dst`, record `copy_f32` then
        // `bias_add` with a barrier between them.
        Thunk::BiasAdd {
            src, bias, dst, dt, ..
        } => (f32_dt(dt)
            && !crate::thunk::is_weight_off(*src)
            && !crate::thunk::is_weight_off(*dst)
            && weight_ok(bias)
            && off_ok(bias)
            && off_ok(dst))
        .then_some(if src == dst { 1 } else { 2 }),
        // All f32 in-place activations with an ICB pipeline (gelu/gelu_approx use
        // the arena-base ABI so they work above 4 GiB; the rest use offset-pointer ABI).
        Thunk::ActivationInPlace { data, dt, act, len } => {
            let kernels = crate::kernels::kernels();
            let has_pipe = crate::backend::encode::ops::activation_inplace_f32(kernels, *act)
                .is_some()
                || kernels.scalar_acts.contains_key(act);
            (f32_dt(dt)
                && *len > 0
                && has_pipe
                && (matches!(
                    act,
                    rlx_ir::op::Activation::Gelu | rlx_ir::op::Activation::GeluApprox
                ) || off_ok(data)))
            .then_some(1)
        }
        Thunk::FusedSwiGLU {
            src,
            dst,
            src_dt,
            dst_dt,
            total,
            ..
        } => (f32_dt(src_dt) && f32_dt(dst_dt) && *total > 0 && off_ok(src) && off_ok(dst))
            .then_some(1),
        // Add/Sub/Mul/Div pass their offsets as `ulong` constants; Max/Min
        // still bind three nonzero offsets, so they carry the 4 GiB guard.
        Thunk::BinaryFull {
            lhs,
            rhs,
            dst,
            dt,
            op,
            ..
        } => ((f32_dt(dt)
            && (!matches!(op, rlx_ir::op::BinaryOp::Max | rlx_ir::op::BinaryOp::Min)
                || (off_ok(lhs) && off_ok(rhs) && off_ok(dst))))
            && matches!(
                op,
                rlx_ir::op::BinaryOp::Add
                    | rlx_ir::op::BinaryOp::Sub
                    | rlx_ir::op::BinaryOp::Mul
                    | rlx_ir::op::BinaryOp::Div
                    | rlx_ir::op::BinaryOp::Max
                    | rlx_ir::op::BinaryOp::Min
            ))
        .then_some(1),
        // `copy_f32` takes `ulong` offsets in constants: no 4 GiB limit.
        Thunk::Copy { dt, .. } => f32_dt(dt).then_some(1),
        Thunk::Compare {
            lhs, rhs, dst, len, ..
        } => (*len > 0 && off_ok(lhs) && off_ok(rhs) && off_ok(dst)).then_some(1),
        Thunk::Where {
            cond,
            on_true,
            on_false,
            dst,
            len,
            ..
        } => (*len > 0 && off_ok(cond) && off_ok(on_true) && off_ok(on_false) && off_ok(dst))
            .then_some(1),
        // The four below bind their operand offsets directly.
        Thunk::LayerNorm {
            src, g, b, dst, dt, ..
        } => (f32_dt(dt) && off_ok(src) && off_ok(g) && off_ok(b) && off_ok(dst)).then_some(1),
        Thunk::FusedResidualLN {
            x,
            res,
            g,
            b,
            out,
            dt,
            ..
        } => (f32_dt(dt) && off_ok(x) && off_ok(res) && off_ok(g) && off_ok(b) && off_ok(out))
            .then_some(1),
        Thunk::Narrow { src, dst, dt, .. } => {
            (f32_dt(dt) && shared_ok(src) && off_ok(dst)).then_some(1)
        }
        // `rms_norm` is the arena-base form (`encode_rms_norm`): four `ulong`
        // offsets, `h` at 5, `eps` at 6, one threadgroup per row.
        Thunk::RmsNorm {
            src, g, b, dst, dt, ..
        } => (f32_dt(dt)
            && !crate::thunk::is_weight_off(*src)
            && !crate::thunk::is_weight_off(*g)
            && !crate::thunk::is_weight_off(*b)
            && !crate::thunk::is_weight_off(*dst))
        .then_some(1),
        Thunk::FusedResidualRmsNorm {
            x,
            res,
            g,
            b,
            out,
            rows,
            dt,
            sum_out,
            ..
        } => (matches!(dt, HalfFlag::F32 | HalfFlag::F16)
            && *rows > 0
            && !crate::thunk::is_weight_off(*x)
            && !crate::thunk::is_weight_off(*res)
            && !crate::thunk::is_weight_off(*g)
            && !crate::thunk::is_weight_off(*b)
            && !crate::thunk::is_weight_off(*out)
            && !crate::thunk::is_weight_off(*sum_out))
        .then_some(1),
        Thunk::GatedResidual {
            x,
            y,
            gate,
            out,
            rows,
            dt,
            ..
        } => (matches!(dt, HalfFlag::F32 | HalfFlag::F16)
            && *rows > 0
            && off_ok(x)
            && off_ok(y)
            && off_ok(gate)
            && off_ok(out))
        .then_some(1),
        Thunk::Softmax {
            src,
            data,
            rows,
            cols,
            dt,
        } => (matches!(dt, HalfFlag::F32 | HalfFlag::F16)
            && (*src == *data || f32_dt(dt))
            && *rows > 0
            && *cols > 0
            && off_ok(src)
            && off_ok(data))
        .then_some(1),
        Thunk::SplitLastAxis {
            outer,
            dt,
            segments,
            src,
            ..
        } => (f32_dt(dt)
            && *outer > 0
            && !segments.is_empty()
            && !crate::thunk::is_weight_off(*src)
            && segments.iter().all(|(dst, _, _)| {
                !crate::thunk::is_weight_off(*dst) && !crate::thunk::is_shared_input_off(*dst)
            }))
        .then_some(segments.len().div_ceil(256) as u64),
        Thunk::Transpose {
            src,
            dst,
            total,
            out_dims,
            ..
        } => (!crate::backend::encode::ops::metal_host_slices_enabled()
            && *total > 0
            && out_dims.len() <= 30
            && shared_ok(src)
            && off_ok(dst))
        .then_some(1),
        Thunk::BatchedSgemm {
            a,
            b,
            c,
            batch,
            m,
            k,
            n,
            dt,
            mat_index,
            ..
        } => {
            let force_precise = matches!(
                crate::cost::sgemm_variant_override(),
                Some(crate::cost::SgemmVariant::Naive)
            );
            if force_precise
                || rlx_ir::env::flag("RLX_METAL_BMM_MPS")
                || (mat_index.is_some() && matches!(dt, HalfFlag::F16))
                || *batch == 0
                || *m == 0
                || *k == 0
                || *n == 0
                || !(shared_ok(a) && shared_ok(b) && off_ok(c))
            {
                None
            } else if mat_index.is_some() {
                Some((*batch as usize).div_ceil(1024) as u64)
            } else {
                Some(1)
            }
        }
        Thunk::Rope {
            src,
            cos,
            sin,
            dst,
            dt,
            ..
        } => (f32_dt(dt) && off_ok(src) && off_ok(cos) && off_ok(sin) && off_ok(dst)).then_some(1),
        Thunk::GatedDeltaNet {
            batch,
            seq,
            heads,
            state_size,
            gate_per_channel,
            save_checkpoints,
            f16,
            ..
        } => {
            let prefers_c32 = crate::backend::encode::ops::gdn_prefers_chunk32(
                *batch,
                *seq,
                *heads,
                *state_size,
                *gate_per_channel,
                *save_checkpoints,
            );
            if !*f16 && prefers_c32 {
                crate::kernels::kernels().gdn_chunk_scratch().is_ok().then_some(2)
            } else if !prefers_c32 {
                crate::qwen4_prep::gdn_supports_icb(*state_size as usize, *f16).then_some(1)
            } else {
                None
            }
        }
        Thunk::Qwen4GdnLazyFused3 { args } => ((args.batch <= 1
            && (args.seq as usize) <= crate::qwen4_prep::QWEN4_GDN_FUSED3_MAX_SEQ
            && crate::qwen4_prep::Qwen4MetalKernelKind::GdnLazyFused3.is_apple8_safe())
            || (args.batch > 1
                && (args.batch as usize) <= crate::qwen4_prep::QWEN4_GDN_FUSED3_MAX_SEQ
                && args.seq == 1
                && crate::qwen4_prep::Qwen4MetalKernelKind::GdnBatchedFused3.is_apple8_safe()))
        .then_some(1),
        Thunk::Qwen4GdnLazyRingFused3 { args } => (args.batch >= 1
            && (args.seq as usize) <= crate::qwen4_prep::QWEN4_GDN_FUSED3_MAX_SEQ
            && args.conv_ring_slots > 0
            && args.ring_slots > 0
            && crate::qwen4_prep::Qwen4MetalKernelKind::GdnLazyRingFused3.is_apple8_safe())
        .then_some(1),
        Thunk::Qwen4GdnGatedRmsNorm { args } => (args.n as usize
            == crate::qwen4_prep::QWEN4_GDN_STATE_SIZE
            && args.rows > 0
            && crate::qwen4_prep::Qwen4MetalKernelKind::GdnGatedRmsNorm.is_apple8_safe())
        .then_some(1),
        Thunk::Qwen4HcCollapse {
            w_q,
            m,
            k,
            scheme_id,
            ..
        } => (weight_ok(w_q)
            && (*m as usize) <= crate::qwen4_prep::QWEN4_HC_COLLAPSE_PREFILL_MAX_M
            && (*k as usize) == crate::qwen4_prep::QWEN4_HC_COLLAPSE_K
            && matches!(*scheme_id, 2 | 20)
            && crate::qwen4_prep::Qwen4MetalKernelKind::HcCollapseQ8_0.is_apple8_safe())
        .then_some(1),
        Thunk::Qwen4HcCombineRmsNormMix { args, w0_q, w1_q } => (weight_ok(w0_q)
            && weight_ok(w1_q)
            && (1..=crate::qwen4_prep::QWEN4_HC_COMBINE_MAX_M as u32).contains(&args.m)
            && args.hc == 4
            && args.d == 2048
            && args.n0 > 0
            && args.n0 + args.n1 <= 512
            && if args.m == 1 {
                if crate::backend::encode::ops::hc_mix_m1_split() {
                    crate::qwen4_prep::Qwen4MetalKernelKind::HcCombineRmsNormM8.is_apple8_safe()
                        && crate::qwen4_prep::Qwen4MetalKernelKind::HcMixQ8_0M8.is_apple8_safe()
                } else {
                    crate::qwen4_prep::Qwen4MetalKernelKind::HcCombineRmsNormMixQ8_0.is_apple8_safe()
                }
            } else {
                crate::qwen4_prep::Qwen4MetalKernelKind::HcCombineRmsNormM8.is_apple8_safe()
                    && crate::qwen4_prep::Qwen4MetalKernelKind::HcMixQ8_0M8.is_apple8_safe()
            })
        .then_some(if args.m == 1 {
            if crate::backend::encode::ops::hc_mix_m1_split() {
                2
            } else {
                1
            }
        } else if crate::backend::encode::ops::hc_mix_m8_mma()
            && args.n0 + args.n1 > 0
            && crate::kernels::kernels().q8_split_scratch().is_ok()
        {
            3
        } else {
            2
        }),
        Thunk::Qwen4QsaAppendAndSelect { args, k_gain_off } => {
            let total_blocks = args.max_blocks_past + args.b_new_max;
            let has_pool = args.b_new_max > 0;
            let has_score = args.s > 0 && total_blocks > 0;
            let n_cmds = u64::from(has_pool) + if has_score { 2 } else { 0 };
            let need_bytes = (args.s as usize)
                .saturating_mul(total_blocks as usize)
                .saturating_mul(4);
            (n_cmds > 0
                && weight_ok(k_gain_off)
                && args.hd_idx <= 256
                && (!has_score
                    || (need_bytes <= crate::kernels::Kernels::QSA_SCORES_SCRATCH_BYTES
                        && crate::kernels::kernels().qsa_scores_scratch().is_ok()))
                && crate::qwen4_prep::Qwen4MetalKernelKind::QsaPoolBlocks.is_apple8_safe()
                && crate::qwen4_prep::Qwen4MetalKernelKind::QsaSelectTopk.is_apple8_safe())
            .then_some(n_cmds)
        }
        Thunk::Qwen4KvQuantizeQ8 { args } => (args.s > 0
            && args.n_kv > 0
            && args.group_size > 0
            && args.group_size <= 64
            && crate::qwen4_prep::Qwen4MetalKernelKind::KvQuantizeQ8.is_apple8_safe())
        .then_some(1),
        Thunk::Qwen4KvQ8Attend { args, .. } => (args.heads > 0
            && args.seq_q > 0
            && args.head_dim > 0
            && args.head_dim <= 512
            && crate::qwen4_prep::Qwen4MetalKernelKind::KvAttendQ8Split.is_apple8_safe())
        .then_some(1),
        // Raw-GPU custom ops (the whole `ink2.*` set and fused elementwise
        // regions) delegate: the kernel knows its own pipeline, binds and grid.
        Thunk::CustomGpuOp {
            kernel,
            inputs,
            output,
            attrs,
            ..
        } => {
            if !kernel.supports_icb() {
                return None;
            }
            let allow64 = kernel.supports_64bit_offsets();
            inputs
                .iter()
                .all(|(off, _, _)| weight_ok(off) && (allow64 || off_ok(off)))
                .then_some(())
                .filter(|()| allow64 || off_ok(&output.0))
                .map(|()| kernel.icb_cmd_count(attrs))
        }
        // q8_0 / nvfp4 GEMV and small-M GEMM, arena offsets + the weight
        // buffer. `m = 1` uses the GEMV (`q8_0_mv_f32_sg` / `nvfp4_mv_f32`),
        // `m = 2..=8` the `_off` simdgroup GEMM (`*_tm4` / `*_tm8`), so a
        // verify pass records these instead of breaking the segment.
        Thunk::DequantMatMulGguf {
            w_q,
            m,
            k,
            n,
            scheme,
            x_f16,
            dst_f16,
            ..
        } => {
            if *x_f16
                || *dst_f16
                || cfg.dequant_gpu_disable
                || !weight_ok(w_q)
                || crate::backend::encode::ops::dequant_prefers_prefill_mps(
                    *m as usize,
                    *k as usize,
                    *n as usize,
                    *scheme,
                    *x_f16,
                    *dst_f16,
                )
            {
                return None;
            }
            let small = (1..=8).contains(m);
            match scheme {
                // 1..=8 rows take the `_tm4`/`_tm8` shapes; 48 and up take the
                // 64×64 `q8_0_mm_f32_sg` tile the per-op encoder picks there.
                QuantScheme::GgufQ8_0
                    if k.is_multiple_of(32)
                        && !rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_DISABLE")
                        && !rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_SG_DISABLE") =>
                {
                    if q8_sk_count(*m, *k, *n, *scheme) > 1 {
                        Some(2)
                    } else {
                        (small || *m > 8).then_some(1)
                    }
                }
                // 1..=8: `nvfp4_mm_f32_tm4/tm8`; above 8: `nvfp4_mm_f32_sg`.
                QuantScheme::GgufNVFP4
                    if k.is_multiple_of(64) && !rlx_ir::env::flag("RLX_METAL_NVFP4_MM_OFF") =>
                {
                    Some(1)
                }
                QuantScheme::GgufQ4K
                    if k.is_multiple_of(256)
                        && *n < 16384
                        && crate::backend::encode::ops::q4k_af4h_enabled()
                        && (*m == 1 || (2..=8).contains(m))
                        && !rlx_ir::env::flag(if *m == 1 {
                            "RLX_METAL_Q4K_FUSED_DISABLE"
                        } else {
                            "RLX_METAL_Q4K_GEMM_DISABLE"
                        }) =>
                {
                    Some(1)
                }
                QuantScheme::GgufQ4K
                    if k.is_multiple_of(256)
                        && ((*m == 1
                            && n.is_multiple_of(8)
                            && !rlx_ir::env::flag("RLX_METAL_Q4K_FUSED_DISABLE")
                            && !rlx_ir::env::flag("RLX_METAL_Q4K_SG_DISABLE"))
                            || (((2..=8).contains(m)
                                && crate::backend::encode::ops::kquant_direct_f32())
                                || ((2..=8).contains(m)
                                    && *n < 16384
                                    && crate::backend::encode::ops::q5k_q8a_enabled()
                                    && crate::backend::encode::ops::m8_mma())
                                || ((2..=16).contains(m)
                                    && crate::backend::encode::ops::kquant_m8_mma())
                                || (*m >= 8
                                    && !rlx_ir::env::flag("RLX_METAL_KQUANT_SG_DISABLE")))
                                && !rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_DISABLE")) =>
                {
                    if kquant_sk_count(*m, *k, *n, *scheme) > 1 {
                        Some(2)
                    } else {
                        Some(1)
                    }
                }
                QuantScheme::GgufQ5K
                    if k.is_multiple_of(256)
                        && *n < 16384
                        && crate::backend::encode::ops::q5k_af5h_enabled()
                        && (*m == 1 || (2..=8).contains(m))
                        && !rlx_ir::env::flag(if *m == 1 {
                            "RLX_METAL_Q5K_FUSED_DISABLE"
                        } else {
                            "RLX_METAL_Q5K_GEMM_DISABLE"
                        }) =>
                {
                    Some(1)
                }
                QuantScheme::GgufQ5K
                    if k.is_multiple_of(256)
                        && ((*m == 1
                            && !rlx_ir::env::flag("RLX_METAL_Q5K_FUSED_DISABLE")
                            && !rlx_ir::env::flag("RLX_METAL_Q5K_SG_DISABLE"))
                            || (((2..=8).contains(m)
                                && crate::backend::encode::ops::kquant_direct_f32())
                                || ((2..=8).contains(m)
                                    && *n < 16384
                                    && crate::backend::encode::ops::q5k_q8a_enabled()
                                    && crate::backend::encode::ops::m8_mma())
                                || ((2..=16).contains(m)
                                    && crate::backend::encode::ops::kquant_m8_mma())
                                || (*m >= 8
                                    && !rlx_ir::env::flag("RLX_METAL_KQUANT_SG_DISABLE")))
                                && !rlx_ir::env::flag("RLX_METAL_Q5K_GEMM_DISABLE")) =>
                {
                    if kquant_sk_count(*m, *k, *n, *scheme) > 1 {
                        Some(2)
                    } else {
                        Some(1)
                    }
                }
                QuantScheme::GgufQ6K
                    if k.is_multiple_of(256)
                        && ((*m == 1
                            && !rlx_ir::env::flag("RLX_METAL_Q6K_FUSED_DISABLE")
                            && !rlx_ir::env::flag("RLX_METAL_Q6K_SG_DISABLE"))
                            || (((2..=8).contains(m)
                                && crate::backend::encode::ops::kquant_direct_f32())
                                || ((2..=16).contains(m)
                                    && crate::backend::encode::ops::kquant_m8_mma())
                                || (*m >= 8
                                    && !rlx_ir::env::flag("RLX_METAL_KQUANT_SG_DISABLE")))
                                && !rlx_ir::env::flag("RLX_METAL_Q6K_GEMM_DISABLE")) =>
                {
                    if kquant_sk_count(*m, *k, *n, *scheme) > 1 {
                        Some(2)
                    } else {
                        Some(1)
                    }
                }
                QuantScheme::GgufIQ4XS
                    if k.is_multiple_of(256)
                        && ((*m == 1 && !rlx_ir::env::flag("RLX_METAL_IQ4XS_FUSED_DISABLE"))
                            || (*m > 1 && !rlx_ir::env::flag("RLX_METAL_IQ4XS_GEMM_DISABLE"))) =>
                {
                    if kquant_sk_count(*m, *k, *n, *scheme) > 1 {
                        Some(2)
                    } else {
                        Some(1)
                    }
                }
                QuantScheme::GgufBF16
                    if k.is_multiple_of(8)
                        && crate::thunk::raw_off(*w_q).is_multiple_of(16)
                        && !rlx_ir::env::flag("RLX_METAL_BF16_MV_DISABLE") =>
                {
                    Some(1)
                }
                _ => None,
            }
        }
        // Routed expert GEMV. Only the two schemes whose routed kernel needs no
        // IQ codebook buffer: a LUT scheme would need a fourth MTLBuffer bound,
        // which the segment has no slot for.
        Thunk::DequantGroupedMatMulGguf {
            w_q,
            expert_idx,
            m,
            k_dim,
            n,
            num_experts,
            scheme,
            scale,
            ..
        } => {
            // The token-grouped GEMM records three commands (count, scatter,
            // gemm) and passes every operand as a `ulong` constant, so no
            // 4 GiB guard applies. Its route buffer is pushed while recording.
            if crate::backend::encode::ops::moe_small_grouped_ok(
                *scheme,
                *m as usize,
                *k_dim as usize,
                *n as usize,
                *num_experts as usize,
            ) {
                return Some(2);
            }
            if crate::backend::encode::ops::moe_grouped_gemm_ok(
                *scheme,
                *m as usize,
                *k_dim as usize,
                *n as usize,
                *num_experts as usize,
            ) && !(matches!(scheme, QuantScheme::GgufIQ4XS | QuantScheme::GgufQ4K)
                && scale.is_some())
            {
                return Some(3);
            }
            if cfg.dequant_gpu_disable
                || !weight_ok(w_q)
                || !matches!(
                    scheme,
                    QuantScheme::GgufQ8_0
                        | QuantScheme::GgufNVFP4
                        | QuantScheme::GgufQ5K
                        | QuantScheme::GgufQ4K
                        | QuantScheme::GgufIQ4XS
                )
                || !crate::backend::encode::ops::grouped_mv_routed_ok(*scheme, *k_dim as usize)
                // Only the Q8_0 and NVFP4 routed kernels have the scale binding.
                || (scale.is_some()
                    && !matches!(scheme, QuantScheme::GgufQ8_0 | QuantScheme::GgufNVFP4))
            {
                return None;
            }
            // The worklist form records its prelude plus the GEMV (two
            // commands, fenced); every other routed form is one command. The
            // prelude binds `expert_idx` with a 32-bit offset, so that operand
            // must be addressable; the GEMV itself passes `ulong` constants.
            if matches!(scheme, QuantScheme::GgufNVFP4)
                && crate::backend::encode::ops::nvfp4_routed_worklist(*m as usize)
            {
                return off_ok(expert_idx).then_some(2);
            }
            Some(1)
        }
        Thunk::MoeGateUpSwiGluGguf {
            w_gate,
            w_up,
            m,
            k_dim,
            n,
            num_experts,
            scheme,
            ..
        } => (crate::thunk::is_weight_off(*w_gate) == crate::thunk::is_weight_off(*w_up)
            && crate::backend::encode::ops::moe_small_grouped_ok(
                *scheme,
                *m as usize,
                *k_dim as usize,
                *n as usize,
                *num_experts as usize,
            ))
        .then_some(2),
        Thunk::Q8_0GateUpSwiGluM8 {
            gate_w,
            up_w,
            m,
            k_dim,
            n,
            ..
        } => (weight_ok(gate_w)
            && weight_ok(up_w)
            && crate::thunk::is_weight_off(*gate_w) == crate::thunk::is_weight_off(*up_w)
            && (1..=8).contains(m)
            && (*k_dim as usize).is_multiple_of(128)
            && *n > 0
            && (*n as usize).is_multiple_of(8)
            && crate::backend::encode::ops::m8_mma())
        .then_some(1),
        Thunk::MoeGateUpSwiGluSteelGguf {
            w_gate,
            w_up,
            m,
            k_dim,
            n,
            num_experts,
            scheme,
            ..
        } => (crate::thunk::is_weight_off(*w_gate) == crate::thunk::is_weight_off(*w_up)
            && matches!(scheme, rlx_ir::quant::QuantScheme::GgufIQ4XS)
            && crate::backend::encode::ops::moe_steel_grouped_ok(
                *scheme,
                *m as usize,
                *k_dim as usize,
                *n as usize,
                *num_experts as usize,
            ))
        .then_some(3),
        Thunk::MoeW13SwiGluGguf {
            m,
            k_dim,
            inter,
            num_experts,
            scheme,
            ..
        } => crate::backend::encode::ops::moe_steel_grouped_ok(
            *scheme,
            *m as usize,
            *k_dim as usize,
            (*inter as usize) * 2,
            *num_experts as usize,
        )
        .then_some(3),
        Thunk::MoeSteelGroupedGguf {
            m,
            k_dim,
            n,
            num_experts,
            skip_plan,
            scheme,
            ..
        } => crate::backend::encode::ops::moe_steel_grouped_ok(
            *scheme,
            *m as usize,
            *k_dim as usize,
            *n as usize,
            *num_experts as usize,
        )
        .then_some(if *skip_plan { 1 } else { 3 }),
        // One-row GEMM through the `_off` kernels: `A`/`C` are arena operands,
        // `B` (the weights) has its own buffer slot and may be weight-tagged.
        Thunk::Sgemm {
            a,
            b,
            c,
            m,
            k,
            n,
            dt,
            b_f16,
            b_bf16,
            a_f16,
            ta,
            tb,
        } => {
            let splitk = rlx_ir::env::var("RLX_METAL_GEMV_SPLITK").as_deref() != Some("0");
            // bf16 weights for 1..=8 rows: the `_rows` split-K templates (the
            // same ones the per-op path runs), through their `_off` forms. A
            // verify pass's 160 bf16 Sgemms then stay inside the segment
            // instead of splitting it.
            let f32w_f16_slab = f32w_f16_slab_eligible(
                *b, *m, *k, *n, dt, *b_f16, *b_bf16, *a_f16, *ta, *tb, has_weight,
            ) && !crate::thunk::is_weight_off(*a)
                && !crate::thunk::is_weight_off(*c);
            let eff_b_f16 = *b_f16 || f32w_f16_slab;
            let f16w_mma_rows = (eff_b_f16 ^ *b_bf16)
                && f32_dt(dt)
                && !*ta
                && !*tb
                && !*a_f16
                && (2..=16).contains(m)
                && (*k as usize).is_multiple_of(32)
                && *n >= 32
                && (eff_b_f16 || (*n as usize).is_multiple_of(32))
                && rlx_ir::env::var("RLX_METAL_F16W_MMA").as_deref() != Some("0")
                && weight_ok(b)
                && !crate::thunk::is_weight_off(*a)
                && !crate::thunk::is_weight_off(*c);
            let bf16_rows = (*b_bf16 || *b_f16)
                && !(*b_bf16 && *b_f16)
                && f32_dt(dt)
                && !*ta
                && !*tb
                && !*a_f16
                && (1..=8).contains(m)
                && (*n as usize).is_multiple_of(8)
                && weight_ok(b)
                && !crate::thunk::is_weight_off(*a)
                && !crate::thunk::is_weight_off(*c);
            // Plain f32 weights: `metal_sgemm_bufs` picks its kernel in this
            // order — small-N GEMV (any m), the 1..=4-row split-K GEMV, then the
            // tiled variants. The first and the tiled `Simd`/`SimdPadded` forms
            // have `_off` twins, so a verify pass's projections and its
            // attention-score GEMM are recordable. The 2..=4-row split-K GEMV
            // and every MPS/Simd4x4/atomic-split-K choice stay per-op.
            let plain_f32w = f32_dt(dt)
                && !*ta
                && !*tb
                && !*a_f16
                && !*b_f16
                && !*b_bf16
                && weight_ok(b)
                && !crate::thunk::is_weight_off(*a)
                && !crate::thunk::is_weight_off(*c);
            let f32w_sk = if plain_f32w {
                crate::blas::f32w_mma_sk_count(*m as usize, *k as usize, *n as usize)
            } else {
                1
            };
            let f32w_sk_cmds = if f32w_sk > 1
                && (*m as u64 * *n as u64 * f32w_sk as u64) <= 524_288
                && crate::kernels::kernels().q8_split_scratch().is_ok()
            {
                Some(2u64)
            } else {
                None
            };
            let m16_coal =
                plain_f32w && crate::blas::sgemm_m16_coal_ok(*m as usize, *k as usize, *n as usize);
            let m16_coal_cmds = if m16_coal {
                Some(
                    if crate::blas::sgemm_m16_coal_sk(*m as usize, *k as usize, *n as usize) > 1 {
                        2u64
                    } else {
                        1u64
                    },
                )
            } else {
                None
            };
            let small = crate::blas::small_n_gemv(*m as usize, *n as usize);
            let small_k =
                plain_f32w && crate::blas::small_k_sgemm(*m as usize, *k as usize, *n as usize);
            let variant = crate::cost::hw_model().pick_sgemm(*m as usize, *k as usize, *n as usize);
            let use_mps = variant == crate::cost::SgemmVariant::Mps && !(f32_dt(dt) && small);
            let rows_path = (2..=4).contains(&(*m as usize))
                && *n as usize >= 64
                && splitk
                && rlx_ir::env::var("RLX_METAL_GEMV_ROWS").as_deref() != Some("0");
            let small_any_m = plain_f32w && small;
            let steel_sgemm = rlx_ir::env::var("RLX_METAL_SGEMM_STEEL").as_deref() != Some("0")
                && plain_f32w
                && *m >= 64
                && !small
                && !rows_path
                && !rlx_ir::env::flag("RLX_METAL_SGEMM_MPS");
            let tiled_simd = plain_f32w
                && *m >= 2
                && !small
                && !rows_path
                && !use_mps
                && matches!(
                    variant,
                    crate::cost::SgemmVariant::Simd | crate::cost::SgemmVariant::SimdPadded
                );
            let f16w_mma_cmds = if f16w_mma_rows {
                Some(
                    if eff_b_f16
                        && *m <= 16
                        && crate::blas::f16w_mma_sk_count(*m as usize, *k as usize, *n as usize) > 1
                        && (*m as u64
                            * *n as u64
                            * crate::blas::f16w_mma_sk_count(*m as usize, *k as usize, *n as usize)
                                as u64)
                            <= 524_288
                        && crate::kernels::kernels().q8_split_scratch().is_ok()
                    {
                        2u64
                    } else {
                        1u64
                    },
                )
            } else {
                None
            };
            f16w_mma_cmds
                .filter(|_| f32w_f16_slab)
                .or(f32w_sk_cmds)
                .or(m16_coal_cmds)
                .or_else(|| {
                    (*m == 1 && plain_f32w && (small || small_k || (*n >= 64 && splitk)))
                        .then_some(1)
                })
                .or(f16w_mma_cmds)
                .or(bf16_rows.then_some(1))
                .or(small_any_m.then_some(1))
                .or(small_k.then_some(1))
                .or(steel_sgemm.then_some(1))
                .or(tiled_simd.then_some(1))
        }
        // `data`'s index table stays in the arena; `meta` needs 4 + rank*2 u32s.
        Thunk::GatherElements {
            data,
            out_dims,
            data_dims,
            ..
        } => (weight_ok(data)
            && off_ok(data)
            && 4 + out_dims.len() + data_dims.len() <= CONSTANTS_BYTES_PER_CMD / 4)
            .then_some(1),
        // `encode_reduce_axes` runs one of two kernels: the threadgroup
        // `reduce_axes_simd_f32` when `reduce_uses_simd` holds, else the serial
        // `reduce_axes`. Both are one dispatch with the same five binds, so both
        // are recordable; the encoder makes the same choice from the same
        // predicate.
        Thunk::Reduce {
            src, dst, op, dt, ..
        } => {
            use rlx_ir::op::ReduceOp;
            (!crate::double_single::dw_sum_reduce_enabled()
                && off_ok(src)
                && off_ok(dst)
                && f32_dt(dt)
                && matches!(
                    op,
                    ReduceOp::Sum | ReduceOp::Mean | ReduceOp::Max | ReduceOp::Min | ReduceOp::Prod
                ))
            .then_some(1)
        }
        Thunk::Q6kHead1bArgmax { x, w_q, dst, m, k, n } => {
            if !cfg.dequant_gpu_disable
                && crate::backend::encode::ops::head1b_enabled()
                && weight_ok(w_q)
                && !crate::thunk::is_weight_off(*x)
                && !crate::thunk::is_weight_off(*dst)
                && (1..=8).contains(m)
                && k.is_multiple_of(256)
                && *k <= 16384
                && *n > 0
                && crate::kernels::kernels().q8_split_scratch().is_ok()
            {
                Some(4)
            } else {
                None
            }
        }
        Thunk::TopK {
            src,
            dst,
            outer,
            axis_dim,
            k,
        } => {
            if (crate::backend::encode::ops::topk_argmax_split_ok(*outer, *axis_dim, *k) > 0
                || crate::backend::encode::ops::topk_small_k_split_ok(*outer, *axis_dim, *k) > 0)
                && !crate::thunk::is_weight_off(*src)
                && !crate::thunk::is_weight_off(*dst)
            {
                Some(2)
            } else {
                (off_ok(src) && off_ok(dst)).then_some(1)
            }
        }
        // The float4 out-of-place kernels (`gelu_approx_out4` / `silu_out4`) are
        // one command. Every other f32 activation is `copy_f32` into `dst`
        // followed by the in-place kernel on `dst` — the per-op fallback,
        // recorded as two commands with a fence between them.
        Thunk::ActivationOut {
            src,
            dst,
            len,
            act,
            dt,
        } => {
            if !f32_dt(dt) || !(off_ok(src) && off_ok(dst)) {
                return None;
            }
            let vec4 = len.is_multiple_of(4) && *len >= 4;
            if vec4
                && matches!(
                    act,
                    rlx_ir::op::Activation::GeluApprox | rlx_ir::op::Activation::Silu
                )
            {
                return Some(1);
            }
            crate::backend::encode::ops::activation_inplace_f32(crate::kernels::kernels(), *act)
                .map(|_| 2)
        }
        // Every operand is bound with a 32-bit offset by `gather_axis0`, not
        // only the table: at `pp2048` the arena is `4.25 GiB` and the index or
        // destination view can sit past `4 GiB`, where the bind truncates.
        Thunk::Gather {
            table,
            idx,
            dst,
            dt,
            idx_dt,
            ..
        } => (f32_dt(dt)
            && f32_dt(idx_dt)
            && weight_ok(table)
            && ((crate::thunk::is_weight_off(*table)
                && crate::thunk::raw_off(*table) < (1usize << 32))
                || off_ok(table))
            && off_ok(idx)
            && off_ok(dst))
        .then_some(1),
        Thunk::GatherAxis {
            table,
            idx,
            dst,
            outer,
            num_idx,
            trailing,
            ..
        } => (*outer > 0
            && *num_idx > 0
            && *trailing > 0
            && off_ok(table)
            && off_ok(idx)
            && off_ok(dst))
        .then_some(1),
        // Last-axis concat: one dispatch covers every segment while the segment
        // table fits the constants slice; a single input is a plain vector copy.
        Thunk::Concat {
            dst,
            outer,
            inputs,
            inner,
            dt,
            input_dts,
            weight_const,
            ..
        } => {
            if icb_concat_is_baked(t) {
                return Some(0);
            }
            // `ConcatSeg.src` and `dst` are arena byte offsets, so a
            // weight-tagged operand cannot be expressed here at all.
            if *weight_const
                || !f32_dt(dt)
                || !input_dts.iter().all(&f32_dt)
                || inputs.iter().any(|(o, _)| crate::thunk::is_weight_off(*o))
                || crate::thunk::is_weight_off(*dst)
            {
                return None;
            }
            if *inner == 1 {
                // 6 u32 scalars (24 B, so every `ConcatSeg.src` stays 8-byte
                // aligned) + 16 B per segment; `encode_concat` itself needs at
                // least two segments on this path.
                let segs = inputs.len();
                let max_len = inputs.iter().map(|(_, l)| *l).max().unwrap_or(0);
                (segs >= 2 && max_len > 0 && *outer > 0).then_some(1)
            } else if *outer == 1 && inputs.len() >= 2 {
                if inputs.iter().any(|(_, l)| *l == 0) {
                    return None;
                }
                Some(1)
            } else {
                // Mid-axis (`inner > 1`): one command per input, exactly what
                // `encode_concat_midaxis` issues per segment. A zero-length
                // segment is refused because the ICB range executes every
                // recorded command — a thunk may never record fewer commands
                // than this count reserved.
                if *outer == 0 || inputs.is_empty() || inputs.iter().any(|(_, l)| *l == 0) {
                    return None;
                }
                Some(inputs.len() as u64)
            }
        }
        // Shape-aware broadcast: the encoder choice comes from
        // `ops::broadcast_plan`, the same list the per-op path matches on. Every
        // arm binds three arena offsets with a 32-bit bind, so all three must be
        // below 4 GiB; the general form also carries `rank`/dims/strides in its
        // constants slice, which must fit.
        Thunk::BinaryBroadcast {
            lhs,
            rhs,
            dst,
            dt,
            rank,
            out_dims,
            lhs_strides,
            rhs_strides,
            op,
            ..
        } => {
            if !f32_dt(dt) || !(off_ok(lhs) && off_ok(rhs) && off_ok(dst)) {
                return None;
            }
            let plan = crate::backend::encode::ops::broadcast_plan(
                *rank,
                out_dims,
                lhs_strides,
                rhs_strides,
                *op,
            );
            if matches!(plan, crate::backend::encode::ops::BroadcastPlan::General)
                && 12 + 12 * *rank as usize > CONSTANTS_BYTES_PER_CMD
            {
                return None;
            }
            Some(1)
        }
        Thunk::Attention {
            q,
            k,
            v,
            mask,
            out,
            batch,
            seq,
            kv_seq,
            heads,
            kv_heads,
            head_dim,
            v_head_dim,
            mask_kind,
            dt,
            kv_f16,
            ..
        } => {
            if (crate::backend::encode::ops::sdpa_verify_m8_d256_ok(
                *dt,
                *kv_f16,
                *batch,
                *seq,
                *kv_seq,
                *heads,
                *kv_heads,
                *head_dim,
                *v_head_dim,
                *mask_kind,
                *q,
                *k,
                *v,
                *mask,
                *out,
            ) || crate::backend::encode::ops::sdpa_flash_decode_d256_icb_ok(
                *dt,
                *kv_f16,
                *batch,
                *seq,
                *kv_seq,
                *heads,
                *kv_heads,
                *head_dim,
                *v_head_dim,
                *mask_kind,
                *q,
                *k,
                *v,
                *mask,
                *out,
            )) && crate::kernels::kernels().sdpa_verify_scratch().is_ok()
            {
                Some(2)
            } else if crate::backend::encode::ops::sdpa_prefill_hd256_icb_ok(
                *dt,
                *kv_f16,
                *batch,
                *seq,
                *kv_seq,
                *heads,
                *kv_heads,
                *head_dim,
                *v_head_dim,
                *mask_kind,
                *q,
                *k,
                *v,
                *mask,
                *out,
            ) {
                Some(1)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Estimate how many bytes the constants buffer needs for `n` ICB commands.
/// 256 B per command. The widest users are `ink2.*` (a scalar bound at every one
/// of its kernel buffer indices, up to `buffer(24)` = byte 96),
/// `concat_lastax_multi` (four scalars plus a run of 16-byte `ConcatSeg`s) and
/// `q8_0_multi_mv_f32_sg`: two scalars, a `u32` count, then a 5 × 24 B
/// `Q8MultiItem` table at byte 16, i.e. 136 B in one command's slice. 128 B
/// would silently overlap the last item with the next command's scalars.
pub const CONSTANTS_BYTES_PER_CMD: usize = 256;

/// Resolve a thunk offset to the buffer it actually lives in.
///
/// Params with the weight tag live in the executable's separate weight
/// `MTLBuffer` (see `thunk::WEIGHT_BUF_TAG`); everything else is an arena
/// offset. An ICB command binds the resolved buffer and the raw offset, so a
/// weight is never mistaken for an activation.
pub fn icb_resolve_off<'a>(
    tagged: usize,
    arena: &'a Buffer,
    weight_buffer: Option<&'a Buffer>,
) -> (&'a Buffer, usize) {
    icb_resolve_off_with_shared(tagged, arena, weight_buffer, None)
}

pub fn icb_resolve_off_with_shared<'a>(
    tagged: usize,
    arena: &'a Buffer,
    weight_buffer: Option<&'a Buffer>,
    shared_input_buffer: Option<&'a Buffer>,
) -> (&'a Buffer, usize) {
    icb_resolve_off_full(tagged, arena, weight_buffer, shared_input_buffer, None)
}

pub fn icb_resolve_off_full<'a>(
    tagged: usize,
    arena: &'a Buffer,
    weight_buffer: Option<&'a Buffer>,
    shared_input_buffer: Option<&'a Buffer>,
    bf16_shadow_buffer: Option<&'a Buffer>,
) -> (&'a Buffer, usize) {
    if crate::thunk::is_weight_off(tagged) {
        (
            weight_buffer.expect("weight-tagged offset without a weight buffer"),
            crate::thunk::raw_off(tagged),
        )
    } else if crate::thunk::is_bf16_shadow_off(tagged) {
        (
            bf16_shadow_buffer.expect("bf16-shadow-tagged offset without a bf16 shadow buffer"),
            crate::thunk::raw_off(tagged),
        )
    } else if crate::thunk::is_shared_input_off(tagged) {
        (
            shared_input_buffer.expect("shared-input-tagged offset without a shared input buffer"),
            crate::thunk::raw_off(tagged),
        )
    } else {
        (arena, tagged)
    }
}

/// One ICB segment plus the index range in the original schedule it replaces.
/// `start..end` is the half-open range of thunk indices the segment covers
/// (Nops included, even though they don't generate ICB commands).
pub struct IcbRange {
    pub start: usize,
    pub end: usize,
    pub segment: IcbSegment,
}

/// Minimum number of ICB-compatible thunks in a run before we bother
/// building a segment for it. Single-op runs pay the
/// `executeCommandsInBuffer` overhead without amortizing it across enough
/// dispatches to beat the per-op `set_pipeline + set_buffer + dispatch`
/// path.
const MIN_ICB_RUN: usize = 2;

/// Split a thunk schedule into maximal runs of ICB-compatible thunks and
/// build one ICB segment per run. Returns the segments tagged with the
/// `start..end` index range in the original schedule, so the runtime can
/// interleave segment execution with per-op encoding for the gaps that
/// hold matmul / MPS / cast / etc.
pub fn compile_segments(
    thunks: &[Thunk],
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    dev: &Device,
) -> Vec<IcbRange> {
    compile_segments_with_shared(thunks, arena, weight_buffer, None, dev)
}

pub fn compile_segments_with_shared(
    thunks: &[Thunk],
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    shared_input_buffer: Option<&Buffer>,
    dev: &Device,
) -> Vec<IcbRange> {
    compile_segments_with_shared_and_shadow(
        thunks,
        arena,
        weight_buffer,
        shared_input_buffer,
        None,
        dev,
    )
}

pub fn compile_segments_with_shared_and_shadow(
    thunks: &[Thunk],
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    shared_input_buffer: Option<&Buffer>,
    bf16_shadow_buffer: Option<&Buffer>,
    dev: &Device,
) -> Vec<IcbRange> {
    let has_weight = weight_buffer.is_some();
    let trace = rlx_ir::env::flag("RLX_ICB_TRACE");
    if trace {
        let mut hist: std::collections::HashMap<&'static str, usize> = Default::default();
        for t in thunks {
            *hist.entry(thunk_kind(t)).or_default() += 1;
        }
        let mut entries: Vec<_> = hist.into_iter().collect();
        entries.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
        eprintln!("[icb] thunk histogram: {:?}", entries);
        let order: String = thunks
            .iter()
            .filter(|t| !matches!(t, Thunk::Nop))
            .map(|t| {
                if is_icb_compatible(t, has_weight) {
                    "+"
                } else {
                    "-"
                }
            })
            .collect();
        eprintln!("[icb] schedule (skipping Nops, +=ICB / -=other): {order}");
        // Which thunks split the schedule, and how often. The count alone says
        // "something is not recordable"; this names it, so a remaining guard is
        // found from the trace instead of from reading every arm's predicate.
        let mut breaks: std::collections::HashMap<&'static str, usize> = Default::default();
        let mut first: Vec<(usize, &'static str)> = Vec::new();
        for (i, t) in thunks.iter().enumerate() {
            if matches!(t, Thunk::Nop) || is_icb_compatible(t, has_weight) {
                continue;
            }
            *breaks.entry(crate::thunk::thunk_name(t)).or_default() += 1;
            if first.len() < 24 {
                first.push((i, crate::thunk::thunk_name(t)));
            }
        }
        let mut named: Vec<_> = breaks.into_iter().collect();
        named.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
        eprintln!("[icb] unrecordable thunks by kind: {named:?}");
        eprintln!("[icb] first unrecordable (index, kind): {first:?}");
        // The shapes behind the first refusals, for the kinds whose predicate
        // depends on the model's dimensions: the count says which op, this says
        // why.
        let mut detail: Vec<String> = Vec::new();
        for t in thunks {
            if detail.len() >= 8 || matches!(t, Thunk::Nop) || is_icb_compatible(t, has_weight) {
                continue;
            }
            match t {
                Thunk::Sgemm {
                    m,
                    k,
                    n,
                    b_f16,
                    b_bf16,
                    ta,
                    tb,
                    ..
                } => detail.push(format!(
                    "sgemm m={m} k={k} n={n} b_f16={b_f16} b_bf16={b_bf16} ta={ta} tb={tb} \
                     small_n={} variant={:?}",
                    crate::blas::small_n_gemv(*m as usize, *n as usize),
                    crate::cost::hw_model().pick_sgemm(*m as usize, *k as usize, *n as usize)
                )),
                Thunk::Reduce {
                    outer,
                    reduced,
                    inner,
                    op,
                    ..
                } => detail.push(format!(
                    "reduce outer={outer} reduced={reduced} inner={inner} op={op:?}"
                )),
                Thunk::ActivationOut { len, act, .. } => {
                    detail.push(format!("activation_out act={act:?} len={len}"))
                }
                Thunk::Concat {
                    outer,
                    inner,
                    inputs,
                    ..
                } => detail.push(format!(
                    "concat outer={outer} inner={inner} segs={}",
                    inputs.len()
                )),
                other => detail.push(crate::thunk::thunk_name(other).to_string()),
            }
        }
        eprintln!("[icb] refused shapes: {detail:?}");
    }
    // Inside an ICB every command is a `ConcurrentDispatch`, so ordering exists
    // only where `set_barrier()` is recorded — the barrier set is where the
    // overlap comes from. The data-flow analysis decides it by default (an
    // opaque thunk still fences both sides); `RLX_ICB_FENCE_ALL=1` restores the
    // all-fence serial semantics this path shipped with, for bisecting a
    // suspected hazard.
    let hazard = !rlx_ir::env::flag("RLX_ICB_FENCE_ALL");
    let mut out = Vec::new();
    let mut i = 0;
    while i < thunks.len() {
        // Skip past any non-ICB thunks (they'll be handled per-op).
        while i < thunks.len()
            && !is_icb_compatible(&thunks[i], has_weight)
            && !matches!(thunks[i], Thunk::Nop)
        {
            i += 1;
        }
        // Collect a maximal run of ICB-compatible thunks (Nops pass through).
        let start = i;
        // Carry each thunk absolute index: the barrier decision is made on the
        // schedule, not on the filtered run.
        let mut run: Vec<(&Thunk, usize)> = Vec::new();
        while i < thunks.len()
            && (is_icb_compatible(&thunks[i], has_weight) || matches!(thunks[i], Thunk::Nop))
        {
            if !matches!(thunks[i], Thunk::Nop) {
                run.push((&thunks[i], i));
            }
            i += 1;
        }
        let end = i;
        let barriers = hazard.then(|| crate::thunk::concurrent_barrier_set(thunks, start, end));
        if run.len() >= MIN_ICB_RUN
            && let Some(mut seg) = build_segment_with_alt(
                thunks,
                start,
                end,
                hazard,
                &run,
                arena,
                weight_buffer,
                shared_input_buffer,
                bf16_shadow_buffer,
                dev,
                barriers.as_ref(),
            )
        {
            if trace {
                eprintln!(
                    "[icb] segment thunks {}..{} ({} cmds, alt_no_splitk={})",
                    start,
                    end,
                    seg.command_count,
                    seg.alt_no_splitk.as_ref().map_or(0, |a| a.command_count)
                );
            }
            let _ = &mut seg;
            out.push(IcbRange {
                start,
                end,
                segment: seg,
            });
        }
    }
    if trace {
        eprintln!(
            "[icb] compile_segments: {} segments over {} thunks",
            out.len(),
            thunks.len()
        );
    }
    out
}

/// Strict mode: returns `Some` only if **all** non-Nop thunks are ICB-able.
/// Used by the standalone `icb_check` example; production paths use
/// `compile_segments` instead.
pub fn try_compile(
    thunks: &[Thunk],
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    dev: &Device,
) -> Option<IcbSegment> {
    let compute_thunks: Vec<&Thunk> = thunks.iter().filter(|t| !matches!(t, Thunk::Nop)).collect();
    if compute_thunks.is_empty() {
        return None;
    }
    let has_weight = weight_buffer.is_some();
    if !compute_thunks
        .iter()
        .all(|t| is_icb_compatible(t, has_weight))
    {
        return None;
    }
    // `compute_thunks` lost its schedule indices in the filter, so the strict
    // path cannot reason about waves: it fences every command (`None`).
    let indexed: Vec<(&Thunk, usize)> = compute_thunks.iter().map(|t| (*t, 0usize)).collect();
    build_segment(&indexed, arena, weight_buffer, None, dev, None)
}

/// Whether this schedule is pre-encoded into ICB segments.
///
fn max_matmul_m(thunks: &[Thunk]) -> u32 {
    thunks
        .iter()
        .filter_map(|t| match t {
            Thunk::Sgemm { m, .. } | Thunk::DequantMatMulGguf { m, .. } => Some(*m),
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

/// `RLX_USE_ICB` (`1`/`0`) is an explicit override and always wins, so every
/// existing script, test and CI job keeps the behaviour it asked for. Unset
/// means `RLX_METAL_ICB_MODE` (default `auto`): on the M4 family the direct
/// `MTLDispatchType::Serial` encoder is measured faster than a monolithic
/// concurrent ICB, so `auto` keeps ICB off there; on the M2 family it is on only
/// for schedules large enough that per-op host encoding is the bottleneck (64+
/// commands: Drafter + Verify, while skipping tiny 6/49-thunk graphs and
/// large prefill schedules that thrash AGX's ICB cache).
pub fn should_compile_icb(thunks: &[Thunk]) -> bool {
    let cmds = thunks.iter().filter(|t| !matches!(t, Thunk::Nop)).count();
    if let Some(min_c) =
        rlx_ir::env::var("RLX_METAL_ICB_MIN_CMDS").and_then(|v| v.parse::<usize>().ok())
        && cmds < min_c
    {
        return false;
    }
    let max_m = max_matmul_m(thunks);
    if thunks.len() >= 1000
        && max_m >= 128
        && rlx_ir::env::var("RLX_METAL_ICB_SKIP_PREFILL").as_deref() != Some("0")
    {
        return false;
    }
    let use_icb = (!rlx_ir::env::is_unset("RLX_USE_ICB")).then(|| rlx_ir::env::flag("RLX_USE_ICB"));
    let mode = rlx_ir::env::var("RLX_METAL_ICB_MODE");
    let family = crate::device::metal_device()
        .map(|d| crate::occupancy::AppleGpuFamily::from_name(&d.name))
        .unwrap_or(crate::occupancy::AppleGpuFamily::Unknown);
    let max_cmds = rlx_ir::env::var("RLX_METAL_ICB_MAX_CMDS")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256);
    let barriers = match mode.as_deref() {
        Some("hybrid") => crate::thunk::concurrent_barrier_set(thunks, 0, thunks.len()).len(),
        _ => 0,
    };
    icb_mode_decision(
        use_icb,
        mode.as_deref().unwrap_or("auto"),
        family,
        cmds,
        barriers,
        max_cmds,
    )
}

/// The `RLX_METAL_ICB_MODE` decision with every input passed in, so the table
/// is testable without a device or the process environment.
pub fn icb_mode_decision(
    use_icb: Option<bool>,
    mode: &str,
    family: crate::occupancy::AppleGpuFamily,
    cmds: usize,
    barriers: usize,
    max_cmds: usize,
) -> bool {
    if let Some(explicit) = use_icb {
        return explicit;
    }
    match mode {
        "on" => true,
        "off" => false,
        // A short, sparse run pays for the indirection; a long fenced one is
        // exactly the M4 case the monolithic segment loses on.
        "hybrid" => cmds > 0 && cmds <= max_cmds && barriers * 4 <= cmds,
        // `auto`
        _ => matches!(family, crate::occupancy::AppleGpuFamily::M2) && cmds >= 64,
    }
}

/// Encode a list of (already filtered) ICB-compatible thunks into one
/// ICB segment. Returns `None` if the list is empty.
///
/// `barriers` is the schedule's hazard set (absolute thunk indices that need a
/// fence), or `None` to fence every command.
fn collect_auto_splitk_gqa_masks(
    thunks: &[Thunk],
    icb_thunks: &[(&Thunk, usize)],
) -> Option<Vec<(usize, u32, u32)>> {
    let mut masks: Vec<(usize, u32, u32)> = Vec::new();
    for (t, _) in icb_thunks {
        let Thunk::CustomGpuOp {
            kernel,
            attrs,
            inputs,
            ..
        } = t
        else {
            continue;
        };
        if !crate::pure_ir_match::rel_bias_gqa_splitk_auto(kernel.name(), attrs) {
            continue;
        }
        if inputs.len() < 10 || attrs.len() < 28 {
            return None;
        }
        let mask_raw = inputs[9].0;
        if crate::thunk::is_weight_off(mask_raw) || crate::thunk::is_shared_input_off(mask_raw) {
            return None;
        }
        let seq = u32::from_le_bytes(attrs[0..4].try_into().unwrap());
        let cap = u32::from_le_bytes(attrs[24..28].try_into().unwrap());
        let key = (mask_raw, seq, cap);
        if !masks.contains(&key) {
            let bytes = (seq as usize) * ((cap as usize) + (seq as usize)) * 4;
            if crate::thunk::any_thunk_writes_range(thunks, mask_raw, bytes) {
                return None;
            }
            masks.push(key);
        }
    }
    (!masks.is_empty()).then_some(masks)
}

fn new_icb_desc() -> IndirectCommandBufferDescriptor {
    let desc = IndirectCommandBufferDescriptor::new();
    desc.set_command_types(
        MTLIndirectCommandType::ConcurrentDispatch
            | MTLIndirectCommandType::ConcurrentDispatchThreads,
    );
    desc.set_inherit_buffers(false);
    desc.set_inherit_pipeline_state(false);
    desc.set_max_kernel_buffer_bind_count(32);
    desc
}

#[allow(clippy::too_many_arguments)]
fn encode_icb_commands(
    icb: &IndirectCommandBuffer,
    constants: &Buffer,
    icb_thunks: &[(&Thunk, usize)],
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    shared_input_buffer: Option<&Buffer>,
    bf16_shadow_buffer: Option<&Buffer>,
    barriers: Option<&std::collections::HashSet<usize>>,
    down_t_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
    q8_col_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
    q5k_q8a_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
    q4k_af4h_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), (u64, u64)>,
    )>,
    q5k_af5h_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), (u64, u64, u64)>,
    )>,
    head1b_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
    f32w_f16_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
    extra: &std::cell::RefCell<Vec<&'static Buffer>>,
    owned: &std::cell::RefCell<Vec<std::sync::Arc<Buffer>>>,
    transposes: &std::cell::RefCell<Vec<DownTranspose>>,
    kk: &IcbKernels,
    trace: bool,
) -> (usize, usize) {
    let has_weight = weight_buffer.is_some();
    let mut cmd_idx = 0usize;
    let mut fenced = 0usize;
    let mut wave_uses_q8_scr = false;
    let mut last_small_moe_route: Option<(usize, u32, u32)> = None;
    let mut i = 0usize;
    while i < icb_thunks.len() {
        let (t, abs_idx) = icb_thunks[i];
        if icb_concat_is_baked(t) {
            i += 1;
            continue;
        }
        if let Some(run) = q8_multi_run(icb_thunks, i, has_weight, barriers) {
            if trace {
                eprintln!(
                    "[icb] encode cmd {cmd_idx} (q8_0 multi x{})",
                    run.items.len()
                );
            }
            if let Some((e_off, e_m, _)) = last_small_moe_route {
                let e_range = rlx_ir::arena_range::ByteRange::f32_elems(e_off, e_m as usize);
                if run.items.iter().any(|&(_, _, dst_off, n_dim)| {
                    e_range.overlaps(&rlx_ir::arena_range::ByteRange::f32_elems(
                        dst_off,
                        (run.m as usize) * (n_dim as usize),
                    ))
                }) {
                    last_small_moe_route = None;
                }
            }
            let cmd = icb.indirect_compute_command_at_index(cmd_idx as u64);
            let cb_off = cmd_idx * CONSTANTS_BYTES_PER_CMD;
            let (cmds_used, uses_scr) = encode_q8_multi_into_icb(
                cmd,
                icb,
                cmd_idx,
                extra,
                &run,
                arena,
                weight_buffer,
                constants,
                cb_off,
                q8_col_slab,
            );
            let mut fence = match barriers {
                Some(set) => set.contains(&abs_idx),
                None => true,
            };
            if uses_scr && wave_uses_q8_scr && !fence {
                fence = true;
            }
            if fence {
                cmd.set_barrier();
                fenced += 1;
                wave_uses_q8_scr = false;
            }
            if uses_scr {
                wave_uses_q8_scr = true;
                fenced += 1;
            }
            cmd_idx += cmds_used;
            i += run.items.len();
            continue;
        }
        if trace {
            eprintln!("[icb] encode cmd {cmd_idx}");
        }
        let small_moe_key = match t {
            Thunk::DequantGroupedMatMulGguf {
                expert_idx,
                m,
                k_dim,
                n,
                num_experts,
                scheme,
                ..
            } if crate::backend::encode::ops::moe_small_grouped_ok(
                *scheme,
                *m as usize,
                *k_dim as usize,
                *n as usize,
                *num_experts as usize,
            ) =>
            {
                Some((*expert_idx, *m, *num_experts))
            }
            Thunk::MoeGateUpSwiGluGguf {
                expert_idx,
                m,
                k_dim,
                n,
                num_experts,
                scheme,
                ..
            } if crate::backend::encode::ops::moe_small_grouped_ok(
                *scheme,
                *m as usize,
                *k_dim as usize,
                *n as usize,
                *num_experts as usize,
            ) =>
            {
                Some((*expert_idx, *m, *num_experts))
            }
            _ => None,
        };
        let skip_small_moe_route = small_moe_key.is_some()
            && last_small_moe_route == small_moe_key
            && rlx_ir::env::var("RLX_METAL_MOE_ROUTE_REUSE").as_deref() != Some("0");
        let cmd = icb.indirect_compute_command_at_index(cmd_idx as u64);
        let cb_off = cmd_idx * CONSTANTS_BYTES_PER_CMD;
        encode_thunk_into_icb(
            cmd,
            icb,
            cmd_idx,
            extra,
            owned,
            transposes,
            down_t_slab,
            q8_col_slab,
            q5k_q8a_slab,
            q4k_af4h_slab,
            q5k_af5h_slab,
            head1b_slab,
            f32w_f16_slab,
            t,
            arena,
            weight_buffer,
            shared_input_buffer,
            bf16_shadow_buffer,
            constants,
            cb_off,
            kk,
            skip_small_moe_route,
        );
        let q4k_af4h_hit = matches!(
            t,
            Thunk::DequantMatMulGguf {
                m,
                k,
                n,
                scheme: rlx_ir::quant::QuantScheme::GgufQ4K,
                x_f16: false,
                dst_f16: false,
                ..
            } if (*m == 1 || (2..=8).contains(m))
                && k.is_multiple_of(256)
                && *n < 16384
                && q4k_af4h_slab.is_some()
        );
        let q5k_af5h_hit = matches!(
            t,
            Thunk::DequantMatMulGguf {
                m,
                k,
                n,
                scheme: rlx_ir::quant::QuantScheme::GgufQ5K,
                x_f16: false,
                dst_f16: false,
                ..
            } if (*m == 1 || (2..=8).contains(m))
                && k.is_multiple_of(256)
                && *n < 16384
                && q5k_af5h_slab.is_some()
        );
        let uses_scr = if q4k_af4h_hit || q5k_af5h_hit {
            false
        } else {
            match t {
            Thunk::DequantMatMulGguf {
                m,
                k,
                n,
                scheme,
                x_f16,
                dst_f16,
                ..
            } => {
                !*x_f16
                    && !*dst_f16
                    && ((q8_sk_count(*m, *k, *n, *scheme) > 1
                        && !(*m == 1
                            && q8_col_slab.is_some()
                            && k.is_multiple_of(32)
                            && *n > 0
                            && q8_col_sk(*k, *n) == 1))
                        || kquant_sk_count(*m, *k, *n, *scheme) > 1)
            }
            Thunk::Sgemm {
                m,
                k,
                n,
                dt,
                b_f16,
                b_bf16,
                a_f16,
                ta,
                tb,
                ..
            } => {
                (matches!(dt, crate::thunk::HalfFlag::F32)
                    && !*ta
                    && !*tb
                    && !*a_f16
                    && !*b_f16
                    && !*b_bf16
                    && (crate::blas::f32w_mma_sk_count(*m as usize, *k as usize, *n as usize) > 1
                        || (*n >= 32
                            && crate::blas::sgemm_m16_coal_sk(*m as usize, *k as usize, *n as usize)
                                > 1)))
                    || (matches!(dt, crate::thunk::HalfFlag::F32)
                        && !*ta
                        && !*tb
                        && !*a_f16
                        && *b_f16
                        && !*b_bf16
                        && (2..=16).contains(m)
                        && (*k as usize).is_multiple_of(32)
                        && *n >= 32
                        && rlx_ir::env::var("RLX_METAL_F16W_MMA").as_deref() != Some("0")
                        && crate::blas::f16w_mma_sk_count(*m as usize, *k as usize, *n as usize)
                            > 1)
            }
            Thunk::Qwen4HcCombineRmsNormMix { args, .. } => {
                args.m > 1 && crate::backend::encode::ops::hc_mix_m8_mma() && args.n0 + args.n1 > 0
            }
            Thunk::Qwen4QsaAppendAndSelect { args, .. } => {
                args.s > 0 && (args.max_blocks_past + args.b_new_max) > 0
            }
            Thunk::TopK {
                outer, axis_dim, k, ..
            } => {
                crate::backend::encode::ops::topk_argmax_split_ok(*outer, *axis_dim, *k) > 0
                    || crate::backend::encode::ops::topk_small_k_split_ok(*outer, *axis_dim, *k) > 0
            }
            Thunk::Q6kHead1bArgmax { .. } => true,
            _ => false,
        }};
        let mut fence = match barriers {
            Some(set) => set.contains(&abs_idx),
            None => true,
        };
        if uses_scr && wave_uses_q8_scr && !fence {
            fence = true;
        }
        if fence {
            cmd.set_barrier();
            fenced += 1;
            wave_uses_q8_scr = false;
        }
        if uses_scr {
            wave_uses_q8_scr = true;
            fenced += 1;
        }
        if let Thunk::CustomGpuOp { kernel, attrs, .. } = t {
            fenced += kernel.icb_internal_barriers(attrs) as usize;
        } else if let Thunk::Qwen4QsaAppendAndSelect { args, .. } = t
            && args.b_new_max > 0
            && args.s > 0
            && (args.max_blocks_past + args.b_new_max) > 0
        {
            fenced += 1;
        }
        let cmds_used = if small_moe_key.is_some() {
            last_small_moe_route = small_moe_key;
            if skip_small_moe_route { 1 } else { 2 }
        } else {
            if matches!(
                t,
                Thunk::DequantGroupedMatMulGguf { .. }
                    | Thunk::MoeGateUpSwiGluSteelGguf { .. }
                    | Thunk::MoeW13SwiGluGguf { .. }
                    | Thunk::MoeSteelGroupedGguf { .. }
            ) {
                last_small_moe_route = None;
            } else if let Some((e_off, e_m, _)) = last_small_moe_route {
                match crate::thunk::hazard_io(t) {
                    None => last_small_moe_route = None,
                    Some((_, writes)) => {
                        let e_range =
                            rlx_ir::arena_range::ByteRange::f32_elems(e_off, e_m as usize);
                        let arena_writes: Vec<_> = writes
                            .into_iter()
                            .filter(|w| w.off < (1usize << 61))
                            .collect();
                        if crate::thunk::ranges_hazard(&[e_range], &arena_writes) {
                            last_small_moe_route = None;
                        }
                    }
                }
            }
            icb_cmd_count(t, has_weight).unwrap_or(1) as usize
        };
        cmd_idx += cmds_used;
        i += 1;
    }
    (cmd_idx, fenced)
}

fn optimize_icb(dev: &Device, icb: &IndirectCommandBuffer, count: u64) {
    if count == 0 || rlx_ir::env::var("RLX_METAL_ICB_OPTIMIZE").as_deref() == Some("0") {
        return;
    }
    let tmp_queue;
    let queue = if let Some(md) = crate::device::metal_device()
        && md.device.registry_id() == dev.registry_id()
    {
        &md.queue
    } else {
        tmp_queue = dev.new_command_queue();
        &tmp_queue
    };
    let cb = queue.new_command_buffer();
    let blit = cb.new_blit_command_encoder();
    blit.optimize_indirect_command_buffer(
        icb,
        NSRange {
            location: 0,
            length: count,
        },
    );
    blit.end_encoding();
    cb.commit();
    cb.wait_until_completed();
}

#[allow(clippy::too_many_arguments)]
fn build_segment_with_alt(
    all_thunks: &[Thunk],
    start: usize,
    end: usize,
    hazard: bool,
    icb_thunks: &[(&Thunk, usize)],
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    shared_input_buffer: Option<&Buffer>,
    bf16_shadow_buffer: Option<&Buffer>,
    dev: &Device,
    barriers: Option<&std::collections::HashSet<usize>>,
) -> Option<IcbSegment> {
    let mask_checks = collect_auto_splitk_gqa_masks(all_thunks, icb_thunks);
    let trace = rlx_ir::env::flag("RLX_ICB_TRACE");
    if icb_thunks.is_empty() {
        return None;
    }
    let has_weight = weight_buffer.is_some();
    let n: u64 = icb_thunks
        .iter()
        .map(|(t, _)| icb_cmd_count(t, has_weight).unwrap_or(0))
        .sum();
    if n == 0 {
        return None;
    }
    if trace {
        eprintln!("[icb] build_segment n={n}");
    }

    let desc = new_icb_desc();
    let icb =
        dev.new_indirect_command_buffer_with_descriptor(&desc, n, MTLResourceOptions::empty());
    let constants = dev.new_buffer(
        (n as usize * CONSTANTS_BYTES_PER_CMD) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    let kk = icb_kernels();
    let extra: std::cell::RefCell<Vec<&'static Buffer>> = std::cell::RefCell::new(Vec::new());
    let owned: std::cell::RefCell<Vec<std::sync::Arc<Buffer>>> =
        std::cell::RefCell::new(Vec::new());
    let transposes: std::cell::RefCell<Vec<DownTranspose>> = std::cell::RefCell::new(Vec::new());
    let down_t_slab = crate::pure_ir_match::build_icb_down_t_slab(icb_thunks, dev);
    if let Some((ref slab, _)) = down_t_slab {
        owned.borrow_mut().push(std::sync::Arc::clone(slab));
    }
    let q8_col_built = build_icb_q8_col_slab(icb_thunks, has_weight, dev);
    let (q8_col_slab, q8_repacks) = match q8_col_built {
        Some((slab, slots, repacks)) => {
            owned.borrow_mut().push(std::sync::Arc::clone(&slab));
            (Some((slab, slots)), repacks)
        }
        None => (None, Vec::new()),
    };
    let q5k_q8a_built = build_icb_q5k_q8a_slab(icb_thunks, has_weight, dev);
    let (q5k_q8a_slab, q5k_q8a_repacks, q4k_q8a_repacks) = match q5k_q8a_built {
        Some((slab, slots, q5k_repacks, q4k_repacks)) => {
            owned.borrow_mut().push(std::sync::Arc::clone(&slab));
            (Some((slab, slots)), q5k_repacks, q4k_repacks)
        }
        None => (None, Vec::new(), Vec::new()),
    };
    let q4k_af4h_built = build_icb_q4k_af4h_slab(icb_thunks, has_weight, dev);
    let (q4k_af4h_slab, q4k_af4h_repacks) = match q4k_af4h_built {
        Some((slab, slots, repacks)) => {
            owned.borrow_mut().push(std::sync::Arc::clone(&slab));
            (Some((slab, slots)), repacks)
        }
        None => (None, Vec::new()),
    };
    let q5k_af5h_built = build_icb_q5k_af5h_slab(icb_thunks, has_weight, dev);
    let (q5k_af5h_slab, q5k_af5h_repacks) = match q5k_af5h_built {
        Some((slab, slots, repacks)) => {
            owned.borrow_mut().push(std::sync::Arc::clone(&slab));
            (Some((slab, slots)), repacks)
        }
        None => (None, Vec::new()),
    };
    let head1b_built = build_icb_head1b_slab(icb_thunks, has_weight, dev);
    let (head1b_slab, head1b_builds) = match head1b_built {
        Some((slab, slots, builds)) => {
            owned.borrow_mut().push(std::sync::Arc::clone(&slab));
            (Some((slab, slots)), builds)
        }
        None => (None, Vec::new()),
    };
    let f32w_f16_built = build_icb_f32w_f16_slab(icb_thunks, has_weight, dev);
    let (f32w_f16_slab, f32w_f16_repacks) = match f32w_f16_built {
        Some((slab, slots, repacks)) => {
            owned.borrow_mut().push(std::sync::Arc::clone(&slab));
            (Some((slab, slots)), repacks)
        }
        None => (None, Vec::new()),
    };

    let (cmd_idx, fenced) = encode_icb_commands(
        &icb,
        &constants,
        icb_thunks,
        arena,
        weight_buffer,
        shared_input_buffer,
        bf16_shadow_buffer,
        barriers,
        down_t_slab.as_ref(),
        q8_col_slab.as_ref(),
        q5k_q8a_slab.as_ref(),
        q4k_af4h_slab.as_ref(),
        q5k_af5h_slab.as_ref(),
        head1b_slab.as_ref(),
        f32w_f16_slab.as_ref(),
        &extra,
        &owned,
        &transposes,
        kk,
        trace,
    );
    let down_transposes = transposes.into_inner();
    optimize_icb(dev, &icb, cmd_idx as u64);
    if trace {
        eprintln!(
            "[icb] build_segment done ({fenced}/{cmd_idx} barriers, {} cached transposes)",
            down_transposes.len()
        );
    }

    let alt_no_splitk = mask_checks.and_then(|checks| {
        crate::pure_ir_match::with_no_gqa_splitk(|| {
            let n_alt: u64 = icb_thunks
                .iter()
                .map(|(t, _)| icb_cmd_count(t, has_weight).unwrap_or(0))
                .sum();
            if n_alt == 0 {
                return None;
            }
            let alt_barriers =
                hazard.then(|| crate::thunk::concurrent_barrier_set(all_thunks, start, end));
            let alt_icb = dev.new_indirect_command_buffer_with_descriptor(
                &desc,
                n_alt,
                MTLResourceOptions::empty(),
            );
            let alt_constants = dev.new_buffer(
                (n_alt as usize * CONSTANTS_BYTES_PER_CMD) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let discard_transposes: std::cell::RefCell<Vec<DownTranspose>> =
                std::cell::RefCell::new(Vec::new());
            let (alt_cmds, alt_fenced) = encode_icb_commands(
                &alt_icb,
                &alt_constants,
                icb_thunks,
                arena,
                weight_buffer,
                shared_input_buffer,
                bf16_shadow_buffer,
                alt_barriers.as_ref(),
                down_t_slab.as_ref(),
                q8_col_slab.as_ref(),
                q5k_q8a_slab.as_ref(),
                q4k_af4h_slab.as_ref(),
                q5k_af5h_slab.as_ref(),
                head1b_slab.as_ref(),
                f32w_f16_slab.as_ref(),
                &extra,
                &owned,
                &discard_transposes,
                kk,
                false,
            );
            if trace {
                eprintln!("[icb] alt_no_splitk done ({alt_fenced}/{alt_cmds} barriers)");
            }
            optimize_icb(dev, &alt_icb, alt_cmds as u64);
            Some(AltNoSplitkIcb {
                icb: alt_icb,
                command_count: alt_cmds as u64,
                constants: alt_constants,
                mask_checks: checks,
            })
        })
    });

    let mut resources: Vec<&'static Buffer> = Vec::new();
    for b in extra.into_inner() {
        if !resources
            .iter()
            .any(|r| std::ptr::eq(*r as *const _, b as *const _))
        {
            resources.push(b);
        }
    }
    for (t, _) in icb_thunks {
        if let Thunk::CustomGpuOp { kernel, .. } = t {
            for b in kernel.icb_resources() {
                if !resources
                    .iter()
                    .any(|r| std::ptr::eq(*r as *const _, b as *const _))
                {
                    resources.push(b);
                }
            }
        }
    }
    let owned = owned.into_inner();
    let shared_input_buffers = shared_input_buffer.into_iter().cloned().collect();

    Some(IcbSegment {
        icb,
        command_count: cmd_idx as u64,
        constants,
        alt_no_splitk,
        resources,
        owned,
        shared_input_buffers,
        bf16_shadow_buffer: bf16_shadow_buffer.cloned(),
        down_transposes,
        q8_repacks,
        q5k_q8a_repacks,
        q4k_q8a_repacks,
        q4k_af4h_repacks,
        q5k_af5h_repacks,
        head1b_builds,
        f32w_f16_repacks,
        down_t_dirty: std::cell::Cell::new(true),
    })
}

fn build_segment(
    icb_thunks: &[(&Thunk, usize)],
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    shared_input_buffer: Option<&Buffer>,
    dev: &Device,
    barriers: Option<&std::collections::HashSet<usize>>,
) -> Option<IcbSegment> {
    build_segment_with_alt(
        &[],
        0,
        0,
        false,
        icb_thunks,
        arena,
        weight_buffer,
        shared_input_buffer,
        None,
        dev,
        barriers,
    )
}

/// A fused run of Q8_0 GEMVs / small-M matmuls sharing `(m, k_dim, weight_tagged)`.
struct Q8MultiRun {
    x: usize,
    m: u32,
    k_dim: u32,
    /// Weights live in the segment's weight buffer (else in the arena).
    weight_tagged: bool,
    /// `(x byte offset, weight byte offset, output byte offset, output columns)` per matrix.
    items: Vec<(usize, usize, usize, u32)>,
}

/// The run of consecutive `DequantMatMulGguf(GgufQ8_0)` decode/verify matmuls
/// starting at `i`, when it holds at least two.
fn q8_multi_run(
    icb_thunks: &[(&Thunk, usize)],
    i: usize,
    has_weight: bool,
    barriers: Option<&std::collections::HashSet<usize>>,
) -> Option<Q8MultiRun> {
    let max = crate::backend::encode::ops::Q8_MULTI_MAX;
    if !rlx_ir::env::flag("RLX_Q8_MULTI") {
        return None;
    }
    let (x0, m0, k0, tagged0, w0, dst0, n0) = q8_multi_item(icb_thunks[i].0, has_weight)?;
    let x_bytes = m0 as usize * k0 as usize * 4;
    let covered = barriers.is_none_or(|set| set.contains(&icb_thunks[i].1));
    let mut spans: Vec<(usize, usize)> = vec![(dst0, m0 as usize * n0 as usize * 4)];
    let mut x_spans: Vec<(usize, usize)> = vec![(x0, x_bytes)];
    let mut items: Vec<(usize, usize, usize, u32)> = vec![(x0, w0, dst0, n0)];
    for (t, abs) in icb_thunks[i + 1..].iter().take(max - 1) {
        let Some((x1, m1, k1, tagged1, w1, dst1, n1)) = q8_multi_item(t, has_weight) else {
            break;
        };
        if m1 != m0 || k1 != k0 || tagged1 != tagged0 {
            break;
        }
        let bytes = m1 as usize * n1 as usize * 4;
        if spans
            .iter()
            .any(|&(d, b)| (dst1 < d + b && d < dst1 + bytes) || (x1 < d + b && d < x1 + x_bytes))
        {
            break;
        }
        if x_spans
            .iter()
            .any(|&(xs, xb)| dst1 < xs + xb && xs < dst1 + bytes)
        {
            break;
        }
        if !covered && barriers.is_some_and(|set| set.contains(abs)) {
            break;
        }
        spans.push((dst1, bytes));
        x_spans.push((x1, x_bytes));
        items.push((x1, w1, dst1, n1));
    }
    (items.len() >= 2).then_some(Q8MultiRun {
        x: x0,
        m: m0,
        k_dim: k0,
        weight_tagged: tagged0,
        items,
    })
}

/// One thunk's `q8_0_multi_mv_f32_sg` (m=1) or `q8_0_multi_f16_m8_k4` (m=2..=8)
/// operand: `(x, m, k_dim, weight_tagged, w_off, dst, n)`.
fn q8_multi_item(
    t: &Thunk,
    has_weight: bool,
) -> Option<(usize, u32, u32, bool, usize, usize, u32)> {
    let Thunk::DequantMatMulGguf {
        x,
        w_q,
        dst,
        m,
        k,
        n,
        scheme: rlx_ir::quant::QuantScheme::GgufQ8_0,
        x_f16: false,
        dst_f16: false,
    } = t
    else {
        return None;
    };
    if crate::runtime_config().dequant_gpu_disable {
        return None;
    }
    if *m == 1 {
        if !k.is_multiple_of(32) {
            return None;
        }
    } else if (2..=8).contains(m) {
        if !crate::backend::encode::ops::m8_mma()
            || !(1..16384).contains(&(*n as usize))
            || !(*k as usize).is_multiple_of(128)
            || rlx_ir::env::var("RLX_METAL_Q8_M8_K4").as_deref() == Some("0")
        {
            return None;
        }
    } else {
        return None;
    }
    let tagged = crate::thunk::is_weight_off(*w_q);
    if tagged && !has_weight {
        return None;
    }
    Some((*x, *m, *k, tagged, crate::thunk::raw_off(*w_q), *dst, *n))
}

/// Record `q8_0_multi_mv_f32_sg` (m=1) or `q8_0_multi_f16_m8_k4` (m=2..=8).
/// Constants layout: `x_off` u64@0, `k_dim` u32@8, `count` u32@12, `items[..5]`@16 (120B), `m_dim` u32@136.
#[repr(C)]
#[derive(Clone, Copy)]
struct Q8MultiSkItem {
    w_off: u64,
    dst_off: u64,
    scr_off: u64,
    x_off: u64,
    n_dim: u32,
    sk: u32,
    tg_end: u32,
    _pad: u32,
}

const _: () = assert!(16 + 4 * std::mem::size_of::<Q8MultiSkItem>() <= 216);
const _: () = assert!(216 + std::mem::size_of::<u32>() <= CONSTANTS_BYTES_PER_CMD);
const _: () = assert!(16 + 5 * std::mem::size_of::<Q8MultiSkItem>() <= CONSTANTS_BYTES_PER_CMD);

pub(crate) fn q8_col_enabled() -> bool {
    !crate::runtime_config().dequant_gpu_disable
        && !rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_DISABLE")
        && !rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_SG_DISABLE")
        && std::env::var("RLX_Q8_COL").as_deref() != Ok("0")
}

pub(crate) fn q8_col_intra() -> bool {
    std::env::var("RLX_Q8_COL_INTRA").as_deref() != Ok("0")
}

pub(crate) fn q8_col_fp16() -> bool {
    std::env::var("RLX_Q8_COL_FP16").as_deref() == Ok("1")
}

pub(crate) fn q8_col_sk(k: u32, n: u32) -> u32 {
    if let Some(v) = std::env::var("RLX_Q8_COL_SK")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
    {
        let g = (k / 32).max(1);
        return v.clamp(1, g);
    }
    let ntiles = n.div_ceil(32).max(1);
    let g = (k / 32).max(1);
    if q8_col_intra() {
        if ntiles >= 64 || k < 1024 {
            return 1;
        }
        let target = 256u32.div_ceil(ntiles);
        let max_g = (g / 4).max(1);
        let max_scr = 1_048_576u32 / n.max(1);
        return target.min(max_g).min(max_scr).clamp(1, 32);
    }
    if ntiles >= 4320 {
        return 1;
    }
    let target = 4320u32.div_ceil(ntiles);
    let max_g = (g / 2).max(1);
    let max_scr = 1_048_576u32 / n.max(1);
    target.min(max_g).min(max_scr).clamp(1, 32)
}

fn build_icb_q8_col_slab(
    icb_thunks: &[(&Thunk, usize)],
    has_weight: bool,
    dev: &Device,
) -> Option<(
    std::sync::Arc<Buffer>,
    std::collections::HashMap<(usize, u32, u32), u64>,
    Vec<Q8ColRepack>,
)> {
    if !q8_col_enabled() {
        return None;
    }
    let mut slots: std::collections::HashMap<(usize, u32, u32), u64> =
        std::collections::HashMap::new();
    let mut repacks: Vec<Q8ColRepack> = Vec::new();
    let mut total = 0u64;
    for (t, _) in icb_thunks {
        let Thunk::DequantMatMulGguf {
            w_q,
            m,
            k,
            n,
            scheme: rlx_ir::quant::QuantScheme::GgufQ8_0,
            x_f16: false,
            dst_f16: false,
            ..
        } = t
        else {
            continue;
        };
        if *m != 1 || !k.is_multiple_of(32) || *n == 0 {
            continue;
        }
        let tagged = crate::thunk::is_weight_off(*w_q);
        if tagged && !has_weight {
            continue;
        }
        if (*w_q & crate::thunk::SHARED_INPUT_TAG) != 0 {
            continue;
        }
        let key = (*w_q, *k, *n);
        if slots.contains_key(&key) {
            continue;
        }
        let g = (*k as u64) / 32;
        let nt = (*n as u64).div_ceil(32);
        let bytes = nt * g * 1088;
        if bytes == 0 {
            continue;
        }
        let aligned = (total + 255) & !255;
        slots.insert(key, aligned);
        total = aligned + bytes;
    }
    if total == 0 {
        return None;
    }
    let buf = std::sync::Arc::new(dev.new_buffer(total, MTLResourceOptions::StorageModePrivate));
    for (&(w_q, k_dim, n_dim), &dst_off) in &slots {
        repacks.push(Q8ColRepack {
            src_off: crate::thunk::raw_off(w_q),
            src_is_weight: crate::thunk::is_weight_off(w_q),
            dst: std::sync::Arc::clone(&buf),
            dst_off,
            k_dim,
            n_dim,
        });
    }
    Some((buf, slots, repacks))
}

fn encode_q8_col_repacks(
    enc: &ComputeCommandEncoderRef,
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    jobs: &[Q8ColRepack],
) {
    let kk = crate::kernels::kernels();
    let p = &*kk.q8_0_repack_col32;
    for j in jobs {
        let src = if j.src_is_weight {
            weight_buffer.unwrap_or(arena)
        } else {
            arena
        };
        let g = j.k_dim / 32;
        let nt = j.n_dim.div_ceil(32);
        let src_off = j.src_off as u64;
        let dst_off = j.dst_off;
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(&j.dst), 0);
        enc.set_bytes(2, 8, &src_off as *const u64 as *const _);
        enc.set_bytes(3, 8, &dst_off as *const u64 as *const _);
        enc.set_bytes(4, 4, &g as *const u32 as *const _);
        enc.set_bytes(5, 4, &j.n_dim as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize {
                width: nt as u64,
                height: g as u64,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }
}

fn build_icb_q5k_q8a_slab(
    thunks: &[(&Thunk, usize)],
    has_weight: bool,
    dev: &crate::mtl::Device,
) -> Option<(
    std::sync::Arc<Buffer>,
    std::collections::HashMap<(usize, u32, u32), u64>,
    Vec<Q8ColRepack>,
    Vec<Q8ColRepack>,
)> {
    if crate::runtime_config().dequant_gpu_disable
        || !crate::backend::encode::ops::q5k_q8a_enabled()
        || !crate::backend::encode::ops::m8_mma()
    {
        return None;
    }
    let q5k_disabled = rlx_ir::env::flag("RLX_METAL_Q5K_GEMM_DISABLE");
    let q4k_disabled = rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_DISABLE");
    let mut specs: std::collections::HashMap<(usize, u32, u32), (u64, rlx_ir::quant::QuantScheme)> =
        std::collections::HashMap::new();
    let mut total: u64 = 0;
    for &(t, _) in thunks {
        let Thunk::DequantMatMulGguf {
            w_q,
            m,
            k,
            n,
            scheme,
            x_f16,
            dst_f16,
            ..
        } = t
        else {
            continue;
        };
        let scheme_ok = match scheme {
            rlx_ir::quant::QuantScheme::GgufQ5K => !q5k_disabled,
            rlx_ir::quant::QuantScheme::GgufQ4K => !q4k_disabled,
            _ => false,
        };
        if !scheme_ok
            || *x_f16
            || *dst_f16
            || !(2..=8).contains(m)
            || !k.is_multiple_of(256)
            || *n == 0
            || *n >= 16384
            || (!has_weight && crate::thunk::is_weight_off(*w_q))
            || crate::backend::encode::ops::dequant_prefers_prefill_mps(
                *m as usize,
                *k as usize,
                *n as usize,
                *scheme,
                *x_f16,
                *dst_f16,
            )
        {
            continue;
        }
        let key = (*w_q, *k, *n);
        if specs.contains_key(&key) {
            continue;
        }
        let nb32 = (*k as u64) / 32;
        let bytes = (*n as u64) * nb32 * 36;
        let aligned = (bytes + 255) & !255;
        specs.insert(key, (total, *scheme));
        total += aligned;
    }
    if specs.is_empty() || total == 0 {
        return None;
    }
    let buf = std::sync::Arc::new(dev.new_buffer(total, MTLResourceOptions::StorageModePrivate));
    let mut slots = std::collections::HashMap::with_capacity(specs.len());
    let mut q5k_repacks = Vec::new();
    let mut q4k_repacks = Vec::new();
    for (&(w_q, k_dim, n_dim), &(dst_off, scheme)) in &specs {
        slots.insert((w_q, k_dim, n_dim), dst_off);
        let job = Q8ColRepack {
            src_off: crate::thunk::raw_off(w_q),
            src_is_weight: crate::thunk::is_weight_off(w_q),
            dst: std::sync::Arc::clone(&buf),
            dst_off,
            k_dim,
            n_dim,
        };
        if matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ4K) {
            q4k_repacks.push(job);
        } else {
            q5k_repacks.push(job);
        }
    }
    Some((buf, slots, q5k_repacks, q4k_repacks))
}

fn encode_kquant_q8a_repacks(
    pipe: &crate::kernels::LazyPipeline,
    enc: &crate::mtl::ComputeCommandEncoderRef,
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    jobs: &[Q8ColRepack],
) {
    enc.set_compute_pipeline_state(pipe);
    for j in jobs {
        let src_buf: &Buffer = if j.src_is_weight {
            weight_buffer.expect("kquant_q8a_repack weight_buffer")
        } else {
            arena
        };
        let src_off = j.src_off as u64;
        let dst_off = j.dst_off;
        let nb = j.k_dim / 256;
        enc.set_buffer(0, Some(src_buf), 0);
        enc.set_buffer(1, Some(&*j.dst), 0);
        enc.set_bytes(2, 8, &src_off as *const u64 as *const _);
        enc.set_bytes(3, 8, &dst_off as *const u64 as *const _);
        enc.set_bytes(4, 4, &nb as *const u32 as *const _);
        enc.set_bytes(5, 4, &j.n_dim as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize {
                width: j.n_dim as u64,
                height: nb as u64,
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

fn build_icb_q4k_af4h_slab(
    thunks: &[(&Thunk, usize)],
    has_weight: bool,
    dev: &crate::mtl::Device,
) -> Option<(
    std::sync::Arc<Buffer>,
    std::collections::HashMap<(usize, u32, u32), (u64, u64)>,
    Vec<Q4kAf4hRepack>,
)> {
    if crate::runtime_config().dequant_gpu_disable
        || !crate::backend::encode::ops::q4k_af4h_enabled()
    {
        return None;
    }
    let m1_disabled = rlx_ir::env::flag("RLX_METAL_Q4K_FUSED_DISABLE");
    let mm_disabled = rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_DISABLE");
    let mut specs: std::collections::HashMap<(usize, u32, u32), (u64, u64)> =
        std::collections::HashMap::new();
    let mut total: u64 = 0;
    for &(t, _) in thunks {
        let Thunk::DequantMatMulGguf {
            w_q,
            m,
            k,
            n,
            scheme,
            x_f16,
            dst_f16,
            ..
        } = t
        else {
            continue;
        };
        if !matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ4K)
            || *x_f16
            || *dst_f16
            || !k.is_multiple_of(256)
            || *n == 0
            || *n >= 16384
            || (!has_weight && crate::thunk::is_weight_off(*w_q))
        {
            continue;
        }
        let m_ok = (*m == 1 && !m1_disabled) || ((2..=8).contains(m) && !mm_disabled);
        if !m_ok {
            continue;
        }
        let key = (*w_q, *k, *n);
        if specs.contains_key(&key) {
            continue;
        }
        let plane0_bytes = (*n as u64) * (*k as u64 / 2);
        let plane1_off = (plane0_bytes + 255) & !255;
        let plane1_bytes = (*n as u64) * (*k as u64 / 32) * 4;
        let slot_bytes = (plane1_off + plane1_bytes + 255) & !255;
        specs.insert(key, (total, plane1_off));
        total += slot_bytes;
    }
    if specs.is_empty() || total == 0 {
        return None;
    }
    let buf = std::sync::Arc::new(dev.new_buffer(total, MTLResourceOptions::StorageModePrivate));
    let mut slots = std::collections::HashMap::with_capacity(specs.len());
    let mut repacks = Vec::with_capacity(specs.len());
    for (&(w_q, k_dim, n_dim), &(dst_off, plane1_off)) in &specs {
        slots.insert((w_q, k_dim, n_dim), (dst_off, plane1_off));
        repacks.push(Q4kAf4hRepack {
            src_off: crate::thunk::raw_off(w_q),
            src_is_weight: crate::thunk::is_weight_off(w_q),
            dst: std::sync::Arc::clone(&buf),
            dst_off,
            plane1_off,
            k_dim,
            n_dim,
        });
    }
    Some((buf, slots, repacks))
}

fn encode_q4k_af4h_repacks(
    pipe: &crate::kernels::LazyPipeline,
    enc: &crate::mtl::ComputeCommandEncoderRef,
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    jobs: &[Q4kAf4hRepack],
) {
    enc.set_compute_pipeline_state(pipe);
    for j in jobs {
        let src_buf: &Buffer = if j.src_is_weight {
            weight_buffer.expect("q4k_af4h_repack weight_buffer")
        } else {
            arena
        };
        let src_off = j.src_off as u64;
        let dst_off = j.dst_off;
        let plane1_off = j.plane1_off;
        let nb = j.k_dim / 256;
        enc.set_buffer(0, Some(src_buf), 0);
        enc.set_buffer(1, Some(&*j.dst), 0);
        enc.set_bytes(2, 8, &src_off as *const u64 as *const _);
        enc.set_bytes(3, 8, &dst_off as *const u64 as *const _);
        enc.set_bytes(4, 8, &plane1_off as *const u64 as *const _);
        enc.set_bytes(5, 4, &nb as *const u32 as *const _);
        enc.set_bytes(6, 4, &j.n_dim as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize {
                width: j.n_dim as u64,
                height: nb as u64,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
}

fn build_icb_q5k_af5h_slab(
    thunks: &[(&Thunk, usize)],
    has_weight: bool,
    dev: &crate::mtl::Device,
) -> Option<(
    std::sync::Arc<Buffer>,
    std::collections::HashMap<(usize, u32, u32), (u64, u64, u64)>,
    Vec<Q5kAf5hRepack>,
)> {
    if crate::runtime_config().dequant_gpu_disable
        || !crate::backend::encode::ops::q5k_af5h_enabled()
    {
        return None;
    }
    let m1_disabled = rlx_ir::env::flag("RLX_METAL_Q5K_FUSED_DISABLE");
    let mm_disabled = rlx_ir::env::flag("RLX_METAL_Q5K_GEMM_DISABLE");
    let mut specs: std::collections::HashMap<(usize, u32, u32), (u64, u64, u64)> =
        std::collections::HashMap::new();
    let mut total: u64 = 0;
    for &(t, _) in thunks {
        let Thunk::DequantMatMulGguf {
            w_q,
            m,
            k,
            n,
            scheme,
            x_f16,
            dst_f16,
            ..
        } = t
        else {
            continue;
        };
        if !matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ5K)
            || *x_f16
            || *dst_f16
            || !k.is_multiple_of(256)
            || *n == 0
            || *n >= 16384
            || (!has_weight && crate::thunk::is_weight_off(*w_q))
        {
            continue;
        }
        let m_ok = (*m == 1 && !m1_disabled) || ((2..=8).contains(m) && !mm_disabled);
        if !m_ok {
            continue;
        }
        let key = (*w_q, *k, *n);
        if specs.contains_key(&key) {
            continue;
        }
        let nblocks32 = (*k as u64) / 32;
        let plane0_bytes = (*n as u64) * (*k as u64 / 2);
        let plane1_off = (plane0_bytes + 255) & !255;
        let plane1_bytes = (*n as u64) * nblocks32 * 4;
        let plane2_off = (plane1_off + plane1_bytes + 255) & !255;
        let plane2_bytes = (*n as u64) * nblocks32 * 4;
        let slot_bytes = (plane2_off + plane2_bytes + 255) & !255;
        specs.insert(key, (total, plane1_off, plane2_off));
        total += slot_bytes;
    }
    if specs.is_empty() || total == 0 {
        return None;
    }
    let buf = std::sync::Arc::new(dev.new_buffer(total, MTLResourceOptions::StorageModePrivate));
    let mut slots = std::collections::HashMap::with_capacity(specs.len());
    let mut repacks = Vec::with_capacity(specs.len());
    for (&(w_q, k_dim, n_dim), &(dst_off, plane1_off, plane2_off)) in &specs {
        slots.insert((w_q, k_dim, n_dim), (dst_off, plane1_off, plane2_off));
        repacks.push(Q5kAf5hRepack {
            src_off: crate::thunk::raw_off(w_q),
            src_is_weight: crate::thunk::is_weight_off(w_q),
            dst: std::sync::Arc::clone(&buf),
            dst_off,
            plane1_off,
            plane2_off,
            k_dim,
            n_dim,
        });
    }
    Some((buf, slots, repacks))
}

fn encode_q5k_af5h_repacks(
    pipe: &crate::kernels::LazyPipeline,
    enc: &crate::mtl::ComputeCommandEncoderRef,
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    jobs: &[Q5kAf5hRepack],
) {
    enc.set_compute_pipeline_state(pipe);
    for j in jobs {
        let src_buf: &Buffer = if j.src_is_weight {
            weight_buffer.expect("q5k_af5h_repack weight_buffer")
        } else {
            arena
        };
        let src_off = j.src_off as u64;
        let dst_off = j.dst_off;
        let plane1_off = j.plane1_off;
        let plane2_off = j.plane2_off;
        let nb = j.k_dim / 256;
        enc.set_buffer(0, Some(src_buf), 0);
        enc.set_buffer(1, Some(&*j.dst), 0);
        enc.set_bytes(2, 8, &src_off as *const u64 as *const _);
        enc.set_bytes(3, 8, &dst_off as *const u64 as *const _);
        enc.set_bytes(4, 8, &plane1_off as *const u64 as *const _);
        enc.set_bytes(5, 8, &plane2_off as *const u64 as *const _);
        enc.set_bytes(6, 4, &nb as *const u32 as *const _);
        enc.set_bytes(7, 4, &j.n_dim as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize {
                width: j.n_dim as u64,
                height: nb as u64,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn f32w_f16_slab_eligible(
    b: usize,
    m: u32,
    k: u32,
    n: u32,
    dt: &crate::thunk::HalfFlag,
    b_f16: bool,
    b_bf16: bool,
    a_f16: bool,
    ta: bool,
    tb: bool,
    has_weight: bool,
) -> bool {
    !b_f16
        && !b_bf16
        && !a_f16
        && !ta
        && !tb
        && matches!(dt, crate::thunk::HalfFlag::F32)
        && has_weight
        && crate::thunk::is_weight_off(b)
        && (2..=16).contains(&m)
        && (k as usize).is_multiple_of(32)
        && n >= 32
        && (k as u64).checked_mul(n as u64).is_some_and(|e| e <= u32::MAX as u64)
        && rlx_ir::env::var("RLX_METAL_F16W_MMA").as_deref() != Some("0")
        && rlx_ir::env::var("RLX_METAL_F32W_F16_SLAB").as_deref() == Some("1")
}

#[allow(clippy::type_complexity)]
fn build_icb_f32w_f16_slab(
    thunks: &[(&Thunk, usize)],
    has_weight: bool,
    dev: &crate::mtl::Device,
) -> Option<(
    std::sync::Arc<Buffer>,
    std::collections::HashMap<(usize, u32, u32), u64>,
    Vec<F32wF16Repack>,
)> {
    let mut specs: std::collections::HashMap<(usize, u32, u32), (u64, u32)> =
        std::collections::HashMap::new();
    let mut total: u64 = 0;
    for &(t, _) in thunks {
        let Thunk::Sgemm {
            a,
            b,
            c,
            m,
            k,
            n,
            dt,
            b_f16,
            b_bf16,
            a_f16,
            ta,
            tb,
        } = t
        else {
            continue;
        };
        if !f32w_f16_slab_eligible(
            *b, *m, *k, *n, dt, *b_f16, *b_bf16, *a_f16, *ta, *tb, has_weight,
        ) || crate::thunk::is_weight_off(*a)
            || crate::thunk::is_weight_off(*c)
        {
            continue;
        }
        let key = (*b, *k, *n);
        if specs.contains_key(&key) {
            continue;
        }
        let elems = (*k as u64) * (*n as u64);
        let bytes = elems * 2;
        let aligned = (bytes + 255) & !255;
        specs.insert(key, (total, elems as u32));
        total += aligned;
    }
    if specs.is_empty() || total == 0 {
        return None;
    }
    let buf = std::sync::Arc::new(dev.new_buffer(total, MTLResourceOptions::StorageModePrivate));
    let mut slots = std::collections::HashMap::with_capacity(specs.len());
    let mut repacks = Vec::with_capacity(specs.len());
    for (&(b, k_dim, n_dim), &(dst_off, len)) in &specs {
        slots.insert((b, k_dim, n_dim), dst_off);
        repacks.push(F32wF16Repack {
            src_off: crate::thunk::raw_off(b),
            dst: std::sync::Arc::clone(&buf),
            dst_off,
            len,
        });
    }
    Some((buf, slots, repacks))
}

fn encode_f32w_f16_repacks(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    weight_buffer: Option<&Buffer>,
    jobs: &[F32wF16Repack],
) {
    let wb = weight_buffer.expect("f32w_f16_repacks require weight_buffer");
    let kk = crate::kernels::kernels();
    enc.set_compute_pipeline_state(&kk.cast_f32_to_f16);
    for j in jobs {
        enc.set_buffer(0, Some(wb), j.src_off as u64);
        enc.set_buffer(1, Some(&*j.dst), j.dst_off);
        enc.set_bytes(2, 4, &j.len as *const u32 as *const _);
        enc.dispatch_threads(
            MTLSize {
                width: j.len as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256u64.min(j.len as u64).max(1),
                height: 1,
                depth: 1,
            },
        );
    }
}

fn build_icb_head1b_slab(
    thunks: &[(&Thunk, usize)],
    has_weight: bool,
    dev: &crate::mtl::Device,
) -> Option<(
    std::sync::Arc<Buffer>,
    std::collections::HashMap<(usize, u32, u32), u64>,
    Vec<Q8ColRepack>,
)> {
    if crate::runtime_config().dequant_gpu_disable
        || !crate::backend::encode::ops::head1b_enabled()
    {
        return None;
    }
    let mut specs: std::collections::HashMap<(usize, u32, u32), u64> =
        std::collections::HashMap::new();
    let mut total: u64 = 0;
    for &(t, _) in thunks {
        let Thunk::Q6kHead1bArgmax { w_q, m, k, n, .. } = t else {
            continue;
        };
        if !(1..=8).contains(m)
            || !k.is_multiple_of(256)
            || *k > 16384
            || *n == 0
            || (!has_weight && crate::thunk::is_weight_off(*w_q))
        {
            continue;
        }
        let key = (*w_q, *k, *n);
        if specs.contains_key(&key) {
            continue;
        }
        let nb256 = (*k as u64) / 256;
        let bytes = (*n as u64) * nb256 * 68;
        let aligned = (bytes + 255) & !255;
        specs.insert(key, total);
        total += aligned;
    }
    if specs.is_empty() || total == 0 {
        return None;
    }
    let buf = std::sync::Arc::new(dev.new_buffer(total, MTLResourceOptions::StorageModePrivate));
    let mut builds = Vec::with_capacity(specs.len());
    for (&(w_q, k_dim, n_dim), &dst_off) in &specs {
        builds.push(Q8ColRepack {
            src_off: crate::thunk::raw_off(w_q),
            src_is_weight: crate::thunk::is_weight_off(w_q),
            dst: std::sync::Arc::clone(&buf),
            dst_off,
            k_dim,
            n_dim,
        });
    }
    Some((buf, specs, builds))
}

fn encode_head1b_builds(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    jobs: &[Q8ColRepack],
) {
    let kk = crate::kernels::kernels();
    enc.set_compute_pipeline_state(&kk.q6k_build_head1b);
    for j in jobs {
        let src_buf: &Buffer = if j.src_is_weight {
            weight_buffer.expect("head1b_build weight_buffer")
        } else {
            arena
        };
        let src_off = j.src_off as u64;
        let dst_off = j.dst_off;
        let nb = j.k_dim / 256;
        enc.set_buffer(0, Some(src_buf), 0);
        enc.set_buffer(1, Some(&*j.dst), 0);
        enc.set_bytes(2, 8, &src_off as *const u64 as *const _);
        enc.set_bytes(3, 8, &dst_off as *const u64 as *const _);
        enc.set_bytes(4, 4, &nb as *const u32 as *const _);
        enc.set_bytes(5, 4, &j.n_dim as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize {
                width: j.n_dim as u64,
                height: nb as u64,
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

pub fn kquant_sk_count(m: u32, k: u32, n: u32, scheme: rlx_ir::quant::QuantScheme) -> u32 {
    use rlx_ir::quant::QuantScheme as Q;
    if crate::runtime_config().dequant_gpu_disable
        || n == 0
        || !(1..=8).contains(&m)
        || rlx_ir::env::var("RLX_METAL_KQUANT_SK").as_deref() == Some("0")
    {
        return 1;
    }
    match scheme {
        Q::GgufQ4K | Q::GgufQ5K | Q::GgufQ6K | Q::GgufIQ4XS => {
            if (m > 1 && !crate::backend::encode::ops::kquant_direct_f32()) || !k.is_multiple_of(256)
            {
                return 1;
            }
            let disabled = match scheme {
                Q::GgufQ4K => {
                    if m == 1 {
                        rlx_ir::env::flag("RLX_METAL_Q4K_FUSED_DISABLE")
                            || rlx_ir::env::flag("RLX_METAL_Q4K_SG_DISABLE")
                            || !n.is_multiple_of(8)
                    } else {
                        rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_DISABLE")
                    }
                }
                Q::GgufQ5K => {
                    if m == 1 {
                        rlx_ir::env::flag("RLX_METAL_Q5K_FUSED_DISABLE")
                            || rlx_ir::env::flag("RLX_METAL_Q5K_SG_DISABLE")
                    } else {
                        rlx_ir::env::flag("RLX_METAL_Q5K_GEMM_DISABLE")
                    }
                }
                Q::GgufQ6K => {
                    if m == 1 {
                        rlx_ir::env::flag("RLX_METAL_Q6K_FUSED_DISABLE")
                            || rlx_ir::env::flag("RLX_METAL_Q6K_SG_DISABLE")
                    } else {
                        rlx_ir::env::flag("RLX_METAL_Q6K_GEMM_DISABLE")
                    }
                }
                Q::GgufIQ4XS => {
                    if m == 1 {
                        rlx_ir::env::flag("RLX_METAL_IQ4XS_FUSED_DISABLE")
                    } else {
                        rlx_ir::env::flag("RLX_METAL_IQ4XS_GEMM_DISABLE")
                    }
                }
                _ => true,
            };
            if disabled {
                return 1;
            }
            let nb = k / 256;
            if nb < 4 {
                return 1;
            }
            if m == 1 {
                // Live M2U ceiling: Q5_K wins +30% with SK at n=512; Q4_K/Q6_K/IQ4_XS
                // beat SK at n=512 via single-launch *_mv_f32_sg (save SK for n<=256).
                let max_n = if matches!(scheme, Q::GgufQ5K) { 512 } else { 256 };
                if n > max_n {
                    return 1;
                }
                let n_grps = n.div_ceil(8);
                let max_scr = 524_288u32 / n.max(1);
                return 256u32.div_ceil(n_grps).min(nb).min(max_scr).clamp(1, 8);
            }
            let (cols_per_tg, max_n, target_tgs, max_sk) = if m <= 4 {
                (8u32, 1024u32, 128u32, 4u32)
            } else {
                (4u32, 512u32, 256u32, 2u32)
            };
            if n > max_n {
                return 1;
            }
            let n_grps = n.div_ceil(cols_per_tg);
            let max_scr = 524_288u32 / (m * n).max(1);
            target_tgs.div_ceil(n_grps).min(nb).min(max_scr).clamp(1, max_sk)
        }
        Q::GgufQ8_0 => {
            if m == 1
                || !crate::backend::encode::ops::q8_direct_f32()
                || !k.is_multiple_of(32)
                || rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_DISABLE")
                || rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_SG_DISABLE")
            {
                return 1;
            }
            let nb8 = k / 256;
            if nb8 < 4 {
                return 1;
            }
            let (cols_per_tg, max_n, target_tgs, max_sk) = if m <= 4 {
                (8u32, 1024u32, 128u32, 4u32)
            } else {
                (4u32, 512u32, 256u32, 2u32)
            };
            if n > max_n {
                return 1;
            }
            let n_grps = n.div_ceil(cols_per_tg);
            let max_scr = 524_288u32 / (m * n).max(1);
            target_tgs.div_ceil(n_grps).min(nb8).min(max_scr).clamp(1, max_sk)
        }
        _ => 1,
    }
}

pub fn q8_sk_count(m: u32, k: u32, n: u32, scheme: rlx_ir::quant::QuantScheme) -> u32 {
    if m == 1
        && matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ8_0)
        && q8_col_enabled()
        && k.is_multiple_of(32)
        && n > 0
    {
        return q8_col_sk(k, n);
    }
    if !matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ8_0)
        || crate::runtime_config().dequant_gpu_disable
        || rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_DISABLE")
        || rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_SG_DISABLE")
    {
        return 1;
    }
    if (2..=8).contains(&m)
        && crate::backend::encode::ops::q8_direct_f32()
        && k.is_multiple_of(32)
    {
        return kquant_sk_count(m, k, n, scheme);
    }
    if (2..=16).contains(&m)
        && (1..16384).contains(&n)
        && crate::backend::encode::ops::m8_mma()
        && k.is_multiple_of(128)
        && rlx_ir::env::var("RLX_METAL_Q8_M8_K4").as_deref() != Some("0")
    {
        if (1..=512).contains(&n)
            && k >= 2048
            && rlx_ir::env::var("RLX_METAL_Q8_SMALL_N_SK").as_deref() != Some("0")
        {
            let n_grps = n.div_ceil(8);
            let ng4 = (k / 128).max(1);
            let max_scr = 524_288u32 / (m * n).max(1);
            let sk = 64u32.div_ceil(n_grps).min(ng4).min(max_scr).clamp(1, 16);
            if sk > 1 {
                return sk;
            }
        }
        if k >= 1024 && rlx_ir::env::flag("RLX_Q8_SK") {
            let max_n: u32 = rlx_ir::env::var("RLX_Q8_SK_MAX_N")
                .and_then(|v| v.parse().ok())
                .unwrap_or(4096);
            if n <= max_n {
                let ng4 = (k / 128).max(1);
                let max_scr = 524_288u32 / (m * n).max(1);
                let want = if n <= 1024 { 4 } else { 2 };
                return want.min(ng4).min(max_scr).max(1);
            }
        }
        return 1;
    }
    if m > 8
        && !rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_DISABLE")
        && rlx_ir::env::var("RLX_METAL_Q8_STEEL_SK").as_deref() != Some("0")
        && crate::backend::encode::ops::steel_gemm()
        && k.is_multiple_of(32)
        && k >= 2048
        && n > 0
    {
        let tiles = m.div_ceil(64) * n.div_ceil(64);
        if tiles <= 64 {
            let max_g = ((k / 32) / 4).max(1);
            let max_scr = 1_048_576u32 / (m * n).max(1);
            return 128u32.div_ceil(tiles).min(max_g).min(max_scr).clamp(1, 8);
        }
    }
    1
}

fn encode_q8_multi_into_icb(
    cmd: &crate::mtl::IndirectComputeCommandRef,
    icb: &crate::mtl::IndirectCommandBufferRef,
    cmd_idx: usize,
    resources: &std::cell::RefCell<Vec<&'static Buffer>>,
    run: &Q8MultiRun,
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    constants_buf: &Buffer,
    cb_off: usize,
    q8_col_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
) -> (usize, bool) {
    let kk = crate::kernels::kernels();
    if run.m == 1
        && q8_col_enabled()
        && let Some((col_buf, slots)) = q8_col_slab
        && run.k_dim.is_multiple_of(32)
        && run.items.iter().all(|&(_, w_off, _, n_dim)| {
            let tagged_key = if run.weight_tagged {
                w_off | crate::thunk::WEIGHT_BUF_TAG
            } else {
                w_off
            };
            n_dim.is_multiple_of(32) && slots.contains_key(&(tagged_key, run.k_dim, n_dim))
        })
    {
        let total_n: u32 = run.items.iter().map(|x| x.3).sum();
        let sk = q8_col_sk(run.k_dim, total_n);
        let intra = q8_col_intra();
        let fp16_bt = q8_col_fp16();
        if sk > 1
            && run.items.len() <= 5
            && (total_n as u64 * sk as u64) <= 524_288
            && let Ok(scr) = kk.q8_split_scratch()
        {
            let mut sk_items: Vec<Q8MultiSkItem> = Vec::with_capacity(run.items.len());
            let mut tg_acc = 0u32;
            let mut scr_acc = 0u64;
            for &(x_off, w_off, dst_off, n_dim) in &run.items {
                let tagged_key = if run.weight_tagged {
                    w_off | crate::thunk::WEIGHT_BUF_TAG
                } else {
                    w_off
                };
                let col_off = slots[&(tagged_key, run.k_dim, n_dim)];
                let n_grps = n_dim / 32;
                tg_acc += n_grps * sk;
                sk_items.push(Q8MultiSkItem {
                    w_off: col_off,
                    dst_off: dst_off as u64,
                    scr_off: scr_acc,
                    x_off: x_off as u64,
                    n_dim,
                    sk,
                    tg_end: tg_acc,
                    _pad: 0,
                });
                scr_acc += (sk as u64) * (n_dim as u64);
            }
            let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                std::ptr::write(p.add(cb_off) as *mut u64, run.x as u64);
                std::ptr::write(p.add(cb_off + 8) as *mut u32, run.k_dim);
                std::ptr::write(p.add(cb_off + 12) as *mut u32, sk_items.len() as u32);
                std::ptr::copy_nonoverlapping(
                    sk_items.as_ptr() as *const u8,
                    p.add(cb_off + 16),
                    sk_items.len() * std::mem::size_of::<Q8MultiSkItem>(),
                );
                std::ptr::write(p.add(cb1) as *mut u32, sk_items.len() as u32);
                std::ptr::write(p.add(cb1 + 4) as *mut u32, 1u32);
            }
            cmd.set_compute_pipeline_state(if fp16_bt {
                kk.q8_0_col32_multi_mv_h16_sk.icb()
            } else {
                kk.q8_0_col32_multi_mv_f32_sk.icb()
            });
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
            cmd.set_kernel_buffer(2, Some(&**constants_buf), (cb_off + 8) as u64);
            cmd.set_kernel_buffer(3, Some(&**col_buf), 0);
            cmd.set_kernel_buffer(4, Some(&**constants_buf), (cb_off + 12) as u64);
            cmd.set_kernel_buffer(5, Some(&**constants_buf), (cb_off + 16) as u64);
            cmd.set_kernel_buffer(6, Some(scr), 0);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: tg_acc as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
            c1.set_barrier();
            c1.set_compute_pipeline_state(kk.q8_0_multi_sk_reduce.icb());
            c1.set_kernel_buffer(0, Some(&**arena), 0);
            c1.set_kernel_buffer(1, Some(scr), 0);
            c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
            c1.set_kernel_buffer(3, Some(&**constants_buf), (cb_off + 16) as u64);
            c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 4) as u64);
            let tx = 256u64.min(total_n as u64).max(1);
            c1.concurrent_dispatch_threads(
                MTLSize {
                    width: total_n as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tx,
                    height: 1,
                    depth: 1,
                },
            );
            resources.borrow_mut().push(scr);
            return (2, true);
        }
        let mut table: Vec<crate::backend::encode::ops::Q8MultiItem> =
            Vec::with_capacity(run.items.len());
        let mut tgs = 0u32;
        for &(x_off, w_off, dst_off, n_dim) in &run.items {
            let tagged_key = if run.weight_tagged {
                w_off | crate::thunk::WEIGHT_BUF_TAG
            } else {
                w_off
            };
            let col_off = slots[&(tagged_key, run.k_dim, n_dim)];
            tgs += n_dim / 32;
            table.push(crate::backend::encode::ops::Q8MultiItem {
                w_off: col_off,
                dst_off: dst_off as u64,
                x_off: x_off as u64,
                n_dim,
                tg_end: tgs,
            });
        }
        unsafe {
            let p = constants_buf.contents() as *mut u8;
            std::ptr::write(p.add(cb_off) as *mut u64, run.x as u64);
            std::ptr::write(p.add(cb_off + 8) as *mut u32, run.k_dim);
            std::ptr::write(p.add(cb_off + 12) as *mut u32, run.items.len() as u32);
            std::ptr::copy_nonoverlapping(
                table.as_ptr() as *const u8,
                p.add(cb_off + 16),
                table.len() * std::mem::size_of::<crate::backend::encode::ops::Q8MultiItem>(),
            );
        }
        cmd.set_compute_pipeline_state(if intra && fp16_bt {
            kk.q8_0_col32_multi_mv_h16_nsg4.icb()
        } else if intra {
            kk.q8_0_col32_multi_mv_f32_nsg4.icb()
        } else {
            kk.q8_0_col32_multi_mv_f32.icb()
        });
        cmd.set_kernel_buffer(0, Some(&**arena), 0);
        cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
        cmd.set_kernel_buffer(2, Some(&**constants_buf), (cb_off + 8) as u64);
        cmd.set_kernel_buffer(3, Some(&**col_buf), 0);
        cmd.set_kernel_buffer(4, Some(&**constants_buf), (cb_off + 12) as u64);
        cmd.set_kernel_buffer(5, Some(&**constants_buf), (cb_off + 16) as u64);
        cmd.concurrent_dispatch_threadgroups(
            MTLSize {
                width: tgs as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: if intra { 128 } else { 32 },
                height: 1,
                depth: 1,
            },
        );
        return (1, false);
    }
    let w_buf: &Buffer = if run.weight_tagged {
        weight_buffer.expect("weight-tagged Q8_0 run without a weight buffer")
    } else {
        arena
    };
    let sk_on = (run.m == 1 && rlx_ir::env::flag("RLX_Q8_SK") && run.k_dim >= 512)
        || ((2..=8).contains(&run.m)
            && crate::backend::encode::ops::m8_mma()
            && run.k_dim.is_multiple_of(128)
            && rlx_ir::env::var("RLX_METAL_Q8_M8_K4").as_deref() != Some("0")
            && run.items.iter().any(|&(_, _, _, n_dim)| {
                q8_sk_count(
                    run.m,
                    run.k_dim,
                    n_dim,
                    rlx_ir::quant::QuantScheme::GgufQ8_0,
                ) > 1
            }));
    if sk_on {
        let cols_per_tg = if run.m > 1 { 8u32 } else { 4u32 };
        let mut sk_items: Vec<Q8MultiSkItem> = Vec::with_capacity(run.items.len());
        let mut tg_acc = 0u32;
        let mut scr_acc = 0u64;
        let mut total_n = 0u32;
        for &(x_off, w_off, dst_off, n_dim) in &run.items {
            let sk = q8_sk_count(
                run.m,
                run.k_dim,
                n_dim,
                rlx_ir::quant::QuantScheme::GgufQ8_0,
            );
            let n_grps = n_dim.div_ceil(cols_per_tg);
            tg_acc += n_grps * sk;
            sk_items.push(Q8MultiSkItem {
                w_off: w_off as u64,
                dst_off: dst_off as u64,
                scr_off: scr_acc,
                x_off: x_off as u64,
                n_dim,
                sk,
                tg_end: tg_acc,
                _pad: 0,
            });
            scr_acc += (sk as u64) * (run.m as u64) * (n_dim as u64);
            total_n += n_dim;
        }
        // Scratch is 2 MiB = 524,288 floats; constants slice holds `x_off`(8)+`k`(4)+`count`(4)+`items` before `m_dim` at +216 (`<= 4` items = 208 B).
        if tg_acc > 0 && scr_acc <= 524_288 && sk_items.len() <= 4 {
            if let Ok(scr) = kk.q8_split_scratch() {
                let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                unsafe {
                    let p = constants_buf.contents() as *mut u8;
                    std::ptr::write(p.add(cb_off) as *mut u64, run.x as u64);
                    std::ptr::write(p.add(cb_off + 8) as *mut u32, run.k_dim);
                    std::ptr::write(p.add(cb_off + 12) as *mut u32, sk_items.len() as u32);
                    std::ptr::copy_nonoverlapping(
                        sk_items.as_ptr() as *const u8,
                        p.add(cb_off + 16),
                        sk_items.len() * std::mem::size_of::<Q8MultiSkItem>(),
                    );
                    if run.m > 1 {
                        std::ptr::write(p.add(cb_off + 216) as *mut u32, run.m);
                    }
                    std::ptr::write(p.add(cb1) as *mut u32, sk_items.len() as u32);
                    std::ptr::write(p.add(cb1 + 4) as *mut u32, run.m);
                }
                cmd.set_compute_pipeline_state(if run.m > 1 {
                    kk.q8_0_multi_f16_m8_k4_sk.icb()
                } else {
                    kk.q8_0_multi_mv_char4_sk.icb()
                });
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                cmd.set_kernel_buffer(2, Some(&**constants_buf), (cb_off + 8) as u64);
                cmd.set_kernel_buffer(3, Some(&**w_buf), 0);
                cmd.set_kernel_buffer(4, Some(&**constants_buf), (cb_off + 12) as u64);
                cmd.set_kernel_buffer(5, Some(&**constants_buf), (cb_off + 16) as u64);
                if run.m > 1 {
                    cmd.set_kernel_buffer(6, Some(&**constants_buf), (cb_off + 216) as u64);
                    cmd.set_kernel_buffer(7, Some(scr), 0);
                } else {
                    cmd.set_kernel_buffer(6, Some(scr), 0);
                }
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: tg_acc as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );

                let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                c1.set_barrier();
                c1.set_compute_pipeline_state(kk.q8_0_multi_sk_reduce.icb());
                c1.set_kernel_buffer(0, Some(&**arena), 0);
                c1.set_kernel_buffer(1, Some(scr), 0);
                c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                c1.set_kernel_buffer(3, Some(&**constants_buf), (cb_off + 16) as u64);
                c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 4) as u64);
                let tx = 256u64.min(total_n as u64).max(1);
                c1.concurrent_dispatch_threads(
                    MTLSize {
                        width: total_n as u64,
                        height: run.m as u64,
                        depth: 1,
                    },
                    MTLSize {
                        width: tx,
                        height: 1,
                        depth: 1,
                    },
                );
                resources.borrow_mut().push(scr);
                return (2, true);
            }
        }
    }

    let nr1 = rlx_ir::env::flag("RLX_Q8_NR1");
    let use_bn16 = run.m > 1
        && (run.k_dim as usize).is_multiple_of(256)
        && rlx_ir::env::var("RLX_Q8_BN16").as_deref() == Some("1");
    let cols_per_tg = if use_bn16 {
        16
    } else if run.m > 1 {
        8
    } else if nr1 {
        4
    } else {
        8
    };
    let (table, tgs) = crate::backend::encode::ops::q8_multi_pack_step_x(&run.items, cols_per_tg);
    let m_off = 16
        + crate::backend::encode::ops::Q8_MULTI_MAX
            * std::mem::size_of::<crate::backend::encode::ops::Q8MultiItem>();
    unsafe {
        let p = constants_buf.contents() as *mut u8;
        std::ptr::write(p.add(cb_off) as *mut u64, run.x as u64);
        std::ptr::write(p.add(cb_off + 8) as *mut u32, run.k_dim);
        std::ptr::write(p.add(cb_off + 12) as *mut u32, run.items.len() as u32);
        std::ptr::copy_nonoverlapping(
            table.as_ptr() as *const u8,
            p.add(cb_off + 16),
            run.items.len() * std::mem::size_of::<crate::backend::encode::ops::Q8MultiItem>(),
        );
        if run.m > 1 {
            std::ptr::write(p.add(cb_off + m_off) as *mut u32, run.m);
        }
    }
    if run.m > 1 {
        cmd.set_compute_pipeline_state(if use_bn16 {
            kk.q8_0_multi_f16_m8_k8_bn16.icb()
        } else {
            kk.q8_0_multi_f16_m8_k4.icb()
        });
        cmd.set_kernel_buffer(0, Some(&**arena), 0);
        cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
        cmd.set_kernel_buffer(2, Some(&**constants_buf), (cb_off + 8) as u64);
        cmd.set_kernel_buffer(3, Some(&**w_buf), 0);
        cmd.set_kernel_buffer(4, Some(&**constants_buf), (cb_off + 12) as u64);
        cmd.set_kernel_buffer(5, Some(&**constants_buf), (cb_off + 16) as u64);
        cmd.set_kernel_buffer(6, Some(&**constants_buf), (cb_off + m_off) as u64);
        cmd.concurrent_dispatch_threadgroups(
            MTLSize {
                width: tgs as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    } else {
        cmd.set_compute_pipeline_state(if nr1 {
            kk.q8_0_multi_mv_f32_sg_nr1.icb()
        } else {
            kk.q8_0_multi_mv_f32_sg.icb()
        });
        cmd.set_kernel_buffer(0, Some(&**arena), 0);
        cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
        cmd.set_kernel_buffer(2, Some(&**constants_buf), (cb_off + 8) as u64);
        cmd.set_kernel_buffer(3, Some(&**w_buf), 0);
        cmd.set_kernel_buffer(4, Some(&**constants_buf), (cb_off + 12) as u64);
        cmd.set_kernel_buffer(5, Some(&**constants_buf), (cb_off + 16) as u64);
        cmd.concurrent_dispatch_threadgroups(
            MTLSize {
                width: tgs as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: crate::backend::encode::ops::Q8_MULTI_THREADS,
                height: 1,
                depth: 1,
            },
        );
    }
    (1, false)
}

/// `reduce_axes_simd_f32`'s `op_kind`, matching `ops.rs::encode_reduce`.
fn reduce_op_kind(op: rlx_ir::op::ReduceOp) -> u32 {
    use rlx_ir::op::ReduceOp;
    match op {
        ReduceOp::Sum => 0,
        ReduceOp::Mean => 1,
        ReduceOp::Max => 2,
        ReduceOp::Min => 3,
        ReduceOp::Prod => 4,
    }
}

/// Encode one thunk into an `IndirectComputeCommand`. Constants that the
/// MSL kernel reads via `device const T&` come from `constants_buf`
/// (offset `cb_off`); all tensor data comes from `arena`.
fn encode_thunk_into_icb(
    cmd: &crate::mtl::IndirectComputeCommandRef,
    icb: &crate::mtl::IndirectCommandBufferRef,
    cmd_idx: usize,
    resources: &std::cell::RefCell<Vec<&'static Buffer>>,
    owned: &std::cell::RefCell<Vec<std::sync::Arc<Buffer>>>,
    transposes: &std::cell::RefCell<Vec<DownTranspose>>,
    down_t_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
    q8_col_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
    q5k_q8a_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
    q4k_af4h_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), (u64, u64)>,
    )>,
    q5k_af5h_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), (u64, u64, u64)>,
    )>,
    head1b_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
    f32w_f16_slab: Option<&(
        std::sync::Arc<Buffer>,
        std::collections::HashMap<(usize, u32, u32), u64>,
    )>,
    thunk: &Thunk,
    arena: &Buffer,
    weight_buffer: Option<&Buffer>,
    shared_input_buffer: Option<&Buffer>,
    bf16_shadow_buffer: Option<&Buffer>,
    constants_buf: &Buffer,
    cb_off: usize,
    k: &IcbKernels,
    skip_small_moe_route: bool,
) {
    use rlx_ir::op::{Activation, BinaryOp, CmpOp};

    // Helper: write a sequence of u32s into `constants_buf` starting at
    // `cb_off`, return the byte offset of slot `i`.
    let write_u32s = |vals: &[u32]| unsafe {
        let p = constants_buf.contents() as *mut u8;
        let dst = p.add(cb_off) as *mut u32;
        for (i, &v) in vals.iter().enumerate() {
            *dst.add(i) = v;
        }
    };
    let cb_arg = |slot_idx: usize| -> u64 { (cb_off + slot_idx * 4) as u64 };

    // Kernels that take the arena base plus explicit byte offsets need those
    // offsets as `ulong`, which Metal will only bind at an 8-byte-aligned
    // buffer offset. `cb_off` is a multiple of `CONSTANTS_BYTES_PER_CMD` (64),
    // so laying the u64s down first from `cb_off` keeps every slot aligned;
    // u32s go after them, addressed by explicit byte offset.
    let write_u64s = |vals: &[u64]| unsafe {
        let p = constants_buf.contents() as *mut u8;
        let dst = p.add(cb_off) as *mut u64;
        for (i, &v) in vals.iter().enumerate() {
            *dst.add(i) = v;
        }
    };
    let cb_u64 = |slot_idx: usize| -> u64 { (cb_off + slot_idx * 8) as u64 };
    // Byte-addressed writers, for encoders that mix widths in one command's
    // 64-byte slice. The caller picks offsets; `ulong` ones must stay
    // 8-aligned, and nothing may overlap a slot another `write_*` already used.
    let write_u64_at = |byte: usize, v: u64| unsafe {
        debug_assert_eq!(byte % 8, 0, "ulong constant must be 8-byte aligned");
        let p = constants_buf.contents() as *mut u8;
        *(p.add(cb_off + byte) as *mut u64) = v;
    };
    let write_u32_at = |byte: usize, v: u32| unsafe {
        let p = constants_buf.contents() as *mut u8;
        *(p.add(cb_off + byte) as *mut u32) = v;
    };
    let cb_at = |byte: usize| -> u64 { (cb_off + byte) as u64 };

    match thunk {
        Thunk::BiasAdd {
            src,
            bias,
            dst,
            m,
            n,
            ..
        } => {
            let (bias_buf, bias_off) = icb_resolve_off(*bias, arena, weight_buffer);
            if *src == *dst {
                write_u32s(&[*m, *n]);
                cmd.set_compute_pipeline_state(&k.bias_add);
                cmd.set_kernel_buffer(0, Some(&**arena), *dst as u64);
                cmd.set_kernel_buffer(1, Some(&**bias_buf), bias_off as u64);
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_arg(0));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_arg(1));
                let grid = MTLSize {
                    width: *n as u64,
                    height: *m as u64,
                    depth: 1,
                };
                let tg = MTLSize {
                    width: 16.min(*n as u64),
                    height: 16.min(*m as u64),
                    depth: 1,
                };
                cmd.concurrent_dispatch_threads(grid, tg);
            } else {
                let kernels = crate::kernels::kernels();
                let len = *m * *n;
                write_u64_at(0, *src as u64);
                write_u64_at(8, *dst as u64);
                write_u32_at(16, len);
                cmd.set_compute_pipeline_state(kernels.copy_f32.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                let c_tg = kernels
                    .copy_f32
                    .thread_execution_width()
                    .min(len as u64)
                    .max(1);
                cmd.concurrent_dispatch_threads(
                    MTLSize {
                        width: len as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: c_tg,
                        height: 1,
                        depth: 1,
                    },
                );
                let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                let o1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                unsafe {
                    let p = constants_buf.contents() as *mut u8;
                    std::ptr::write_unaligned(p.add(o1) as *mut u32, *m);
                    std::ptr::write_unaligned(p.add(o1 + 4) as *mut u32, *n);
                }
                c1.set_barrier();
                c1.set_compute_pipeline_state(&k.bias_add);
                c1.set_kernel_buffer(0, Some(&**arena), *dst as u64);
                c1.set_kernel_buffer(1, Some(&**bias_buf), bias_off as u64);
                c1.set_kernel_buffer(2, Some(&**constants_buf), o1 as u64);
                c1.set_kernel_buffer(3, Some(&**constants_buf), (o1 + 4) as u64);
                c1.concurrent_dispatch_threads(
                    MTLSize {
                        width: *n as u64,
                        height: *m as u64,
                        depth: 1,
                    },
                    MTLSize {
                        width: 16.min(*n as u64),
                        height: 16.min(*m as u64),
                        depth: 1,
                    },
                );
            }
        }
        Thunk::ActivationInPlace { data, len, act, .. } => {
            let trace = rlx_ir::env::flag("RLX_ICB_TRACE");
            if trace {
                eprintln!("  [act] write u32");
            }
            let pipeline = match act {
                Activation::Gelu => &k.gelu_inplace,
                Activation::Silu => &k.silu_inplace,
                Activation::Tanh => &k.tanh_inplace,
                other => {
                    let kernels = crate::kernels::kernels();
                    if let Some(lp) =
                        crate::backend::encode::ops::activation_inplace_f32(kernels, *other)
                            .or_else(|| kernels.scalar_acts.get(other).map(|(p, _)| p))
                    {
                        lp.icb()
                    } else {
                        return;
                    }
                }
            };
            if trace {
                eprintln!("  [act] set pipeline");
            }
            cmd.set_compute_pipeline_state(pipeline);
            // `gelu_inplace`/`gelu_approx_inplace` take the arena base plus a
            // `ulong` byte offset, with `len` at buffer(2). Every other f32
            // in-place kernel takes a `device float*` already offset to `data`,
            // with `len` at buffer(1).
            match act {
                Activation::Gelu | Activation::GeluApprox => {
                    if trace {
                        eprintln!("  [act] gelu: arena-base ABI");
                    }
                    write_u64s(&[*data as u64]);
                    write_u32_at(8, *len);
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_u64(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                }
                _ => {
                    if trace {
                        eprintln!("  [act] offset-pointer ABI");
                    }
                    write_u32s(&[*len]);
                    cmd.set_kernel_buffer(0, Some(&**arena), *data as u64);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_arg(0));
                }
            }
            if trace {
                eprintln!("  [act] dispatch");
            }
            let tg_w = pipeline.thread_execution_width().min(*len as u64).max(1);
            cmd.concurrent_dispatch_threads(
                MTLSize {
                    width: *len as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
            if trace {
                eprintln!("  [act] done");
            }
        }
        Thunk::FusedSwiGLU {
            src,
            dst,
            n_half,
            total,
            gate_first,
            ..
        } => {
            write_u32s(&[*n_half, *total, u32::from(*gate_first)]);
            cmd.set_compute_pipeline_state(&k.fused_swiglu);
            cmd.set_kernel_buffer(0, Some(&**arena), *src as u64);
            cmd.set_kernel_buffer(1, Some(&**arena), *dst as u64);
            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_arg(0));
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_arg(1));
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_arg(2));
            let tg_w = k
                .fused_swiglu
                .thread_execution_width()
                .min(*total as u64)
                .max(1);
            cmd.concurrent_dispatch_threads(
                MTLSize {
                    width: *total as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::BinaryFull {
            lhs,
            rhs,
            dst,
            len,
            op,
            ..
        } => {
            // `elem_add` / `elem_mul` take the arena *base* plus three `ulong`
            // byte offsets and `len` at buffer(4):
            //   (device const char* arena, ulong& a_off, ulong& b_off,
            //    ulong& c_off, uint& len)
            // This encoder used to bind three arena views at the operand
            // offsets with `len` at buffer(3) — the older kernel ABI. Against
            // the current kernels that leaves buffer(4) unbound, so `len` read
            // as 0, every thread hit `if (gid >= len) return`, and the ICB
            // completed cleanly having written nothing. That is what made
            // `icb_check` report all-zero output.
            // Two ABIs live under this arm, and they are not interchangeable:
            //
            //  * `elem_add` / `elem_sub` / `elem_mul` / `elem_div` take the arena
            //    *base* plus three `ulong` byte offsets, `len` at buffer(4):
            //      (device const char* arena, ulong& a_off, ulong& b_off,
            //       ulong& c_off, uint& len)
            //  * `elem_max` / `elem_min` still take three *offset pointers* and
            //    `len` at buffer(3):
            //      (device const float* a, device const float* b,
            //       device float* c, uint& len)
            //    Binding the arena-base form for them hands the kernel a
            //    constants-buffer offset as `device const float*` and puts `len`
            //    where nothing reads it — the garbage prefill scores.
            let pipelines = crate::kernels::kernels();
            let tg_w = match op {
                BinaryOp::Max | BinaryOp::Min => {
                    let pipe = if matches!(op, BinaryOp::Max) {
                        pipelines.elem_max.icb()
                    } else {
                        pipelines.elem_min.icb()
                    };
                    write_u32s(&[*len]);
                    cmd.set_compute_pipeline_state(pipe);
                    cmd.set_kernel_buffer(0, Some(&**arena), *lhs as u64);
                    cmd.set_kernel_buffer(1, Some(&**arena), *rhs as u64);
                    cmd.set_kernel_buffer(2, Some(&**arena), *dst as u64);
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_arg(0));
                    pipe.thread_execution_width()
                }
                _ => {
                    let pipeline = match op {
                        BinaryOp::Add => &k.elem_add,
                        BinaryOp::Mul => &k.elem_mul,
                        BinaryOp::Sub => pipelines.elem_sub.icb(),
                        BinaryOp::Div => pipelines.elem_div.icb(),
                        // An op with no `elem_*` kernel: the predicate below
                        // refuses it, so reaching here means the two disagree.
                        _ => panic!("rlx-metal: BinaryFull {op:?} has no ICB pipeline"),
                    };
                    write_u64s(&[*lhs as u64, *rhs as u64, *dst as u64]);
                    write_u32_at(24, *len);
                    cmd.set_compute_pipeline_state(pipeline);
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_u64(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_u64(1));
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_u64(2));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
                    pipeline.thread_execution_width()
                }
            };
            let tg_w = tg_w.min(*len as u64);
            cmd.concurrent_dispatch_threads(
                MTLSize {
                    width: *len as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Copy { src, dst, len, .. } => {
            // `copy_f32` is the arena-base form, same as `elem_add`/`elem_mul`:
            //   (device const char* arena, ulong& src_byte_off,
            //    ulong& dst_byte_off, uint& len)
            // Binding two offset arena views with `len` at buffer(2) put `len`
            // where `dst_byte_off` belongs and left buffer(3) unbound.
            write_u64s(&[*src as u64, *dst as u64]);
            write_u32_at(16, *len);
            cmd.set_compute_pipeline_state(&k.copy_f32);
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_u64(0));
            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_u64(1));
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                let tg_w = k.copy_f32.thread_execution_width().min(*len as u64);
            cmd.concurrent_dispatch_threads(
                MTLSize {
                    width: *len as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Compare {
            lhs,
            rhs,
            dst,
            len,
            op,
            lhs_scalar,
            rhs_scalar,
        } => {
            let op_kind: u32 = match op {
                CmpOp::Eq => 0,
                CmpOp::Ne => 1,
                CmpOp::Lt => 2,
                CmpOp::Le => 3,
                CmpOp::Gt => 4,
                CmpOp::Ge => 5,
            };
            let bcast = *lhs_scalar || *rhs_scalar;
            let flags: u32 = u32::from(*lhs_scalar) | (u32::from(*rhs_scalar) << 1);
            write_u32s(&[*len, op_kind, flags]);
            let pipelines = crate::kernels::kernels();
            let p = if bcast {
                pipelines.elem_compare_bcast.icb()
            } else {
                pipelines.elem_compare.icb()
            };
            cmd.set_compute_pipeline_state(p);
            cmd.set_kernel_buffer(0, Some(&**arena), *lhs as u64);
            cmd.set_kernel_buffer(1, Some(&**arena), *rhs as u64);
            cmd.set_kernel_buffer(2, Some(&**arena), *dst as u64);
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_arg(0));
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_arg(1));
            if bcast {
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_arg(2));
            }
            let tg_w = p.thread_execution_width().min(*len as u64).max(1);
            cmd.concurrent_dispatch_threads(
                MTLSize {
                    width: *len as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Where {
            cond,
            on_true,
            on_false,
            dst,
            len,
            cond_scalar,
            true_scalar,
            false_scalar,
        } => {
            let bcast = *cond_scalar || *true_scalar || *false_scalar;
            let flags: u32 = u32::from(*cond_scalar)
                | (u32::from(*true_scalar) << 1)
                | (u32::from(*false_scalar) << 2);
            write_u32s(&[*len, flags]);
            let pipelines = crate::kernels::kernels();
            let p = if bcast {
                pipelines.elem_where_bcast.icb()
            } else {
                pipelines.elem_where.icb()
            };
            cmd.set_compute_pipeline_state(p);
            cmd.set_kernel_buffer(0, Some(&**arena), *cond as u64);
            cmd.set_kernel_buffer(1, Some(&**arena), *on_true as u64);
            cmd.set_kernel_buffer(2, Some(&**arena), *on_false as u64);
            cmd.set_kernel_buffer(3, Some(&**arena), *dst as u64);
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_arg(0));
            if bcast {
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_arg(1));
            }
            let tg_w = p.thread_execution_width().min(*len as u64).max(1);
            cmd.concurrent_dispatch_threads(
                MTLSize {
                    width: *len as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::LayerNorm {
            src,
            g,
            b,
            dst,
            rows,
            h,
            eps,
            ..
        } => {
            // Layout: [h_u32, eps_f32]
            write_u32s(&[*h]);
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                let f = p.add(cb_off + 4) as *mut f32;
                *f = *eps;
            }
            cmd.set_compute_pipeline_state(&k.layer_norm);
            cmd.set_kernel_buffer(0, Some(&**arena), *src as u64);
            cmd.set_kernel_buffer(1, Some(&**arena), *g as u64);
            cmd.set_kernel_buffer(2, Some(&**arena), *b as u64);
            cmd.set_kernel_buffer(3, Some(&**arena), *dst as u64);
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_arg(0));
            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_arg(1));
            // Mirror `encode_layer_norm`: one *threadgroup* per row along X.
            // `layer_norm` reads a scalar `threadgroup_position_in_grid`, which
            // takes the x component — dispatching rows along y (as this did)
            // pins it at 0, so every row computes row 0's statistics. The
            // width must also be a power of two: the threadgroup reduction
            // halves `tsize` down to 1 and a non-power-of-two drops elements.
            let mut tg_w: u64 = 1;
            while tg_w * 2 <= *h as u64 && tg_w * 2 <= 256 {
                tg_w *= 2;
            }
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: *rows as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::FusedResidualLN {
            x,
            res,
            g,
            b,
            out,
            rows,
            h,
            eps,
            ..
        } => {
            write_u32s(&[*h]);
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                let f = p.add(cb_off + 4) as *mut f32;
                *f = *eps;
            }
            cmd.set_compute_pipeline_state(&k.fused_residual_ln);
            cmd.set_kernel_buffer(0, Some(&**arena), *x as u64);
            cmd.set_kernel_buffer(1, Some(&**arena), *res as u64);
            cmd.set_kernel_buffer(2, Some(&**arena), *g as u64);
            cmd.set_kernel_buffer(3, Some(&**arena), *b as u64);
            cmd.set_kernel_buffer(4, Some(&**arena), *out as u64);
            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_arg(0));
            cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_arg(1));
            // Same as `LayerNorm` above — rows go along x, tg width power-of-two.
            let mut tg_w: u64 = 1;
            while tg_w * 2 <= *h as u64 && tg_w * 2 <= 256 {
                tg_w *= 2;
            }
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: *rows as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        // `rms_norm` (see `encode_rms_norm`): arena base, four `ulong` byte
        // offsets at 1..4, `h` at 5, `eps` at 6, one threadgroup per row with a
        // power-of-two width so the threadgroup reduction covers every element.
        Thunk::RmsNorm {
            src,
            g,
            b,
            dst,
            rows,
            h,
            eps,
            ..
        } => {
            write_u64_at(0, *src as u64);
            write_u64_at(8, *g as u64);
            write_u64_at(16, *b as u64);
            write_u64_at(24, *dst as u64);
            write_u32_at(32, *h);
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                *(p.add(cb_off + 36) as *mut f32) = *eps;
            }
            cmd.set_compute_pipeline_state(crate::kernels::kernels().rms_norm.icb());
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(32));
            cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(36));
            let mut tg_w: u64 = 1;
            while tg_w * 2 <= *h as u64 && tg_w * 2 <= 256 {
                tg_w *= 2;
            }
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: *rows as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Narrow {
            src,
            dst,
            outer,
            src_axis,
            start,
            len,
            ..
        } => {
            let (src_buf, src_off) =
                icb_resolve_off_with_shared(*src, arena, weight_buffer, shared_input_buffer);
            let (dst_buf, dst_off) =
                icb_resolve_off_with_shared(*dst, arena, weight_buffer, shared_input_buffer);
            // Layout: [outer, src_axis, start, len]
            write_u32s(&[*outer, *src_axis, *start, *len]);
            cmd.set_compute_pipeline_state(&k.narrow_lastax);
            cmd.set_kernel_buffer(0, Some(&**src_buf), 0);
            cmd.set_kernel_buffer(1, Some(&**dst_buf), 0);
            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_arg(0));
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_arg(1));
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_arg(2));
            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_arg(3));
            // Pass full 64-bit offsets via constants so >4 GiB arenas work.
            write_u64_at(16, src_off as u64);
            write_u64_at(24, dst_off as u64);
            cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(16));
            cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(24));
            let grid = MTLSize {
                width: *len as u64,
                height: *outer as u64,
                depth: 1,
            };
            let tg = MTLSize {
                width: 16.min(*len as u64),
                height: 16.min(*outer as u64),
                depth: 1,
            };
            cmd.concurrent_dispatch_threads(grid, tg);
        }
        Thunk::Rope {
            src,
            cos,
            sin,
            dst,
            batch,
            seq,
            hidden,
            head_dim,
            n_rot,
            src_row_stride,
            cos_per_token,
            interleaved,
            cos_row_stride,
            ..
        } => {
            // Layout: [batch, seq, hidden, head_dim, src_row_stride, seq_stride,
            //          n_rot, cos_per_token, interleaved, cos_row_stride]
            write_u32s(&[
                *batch,
                *seq,
                *hidden,
                *head_dim,
                *src_row_stride,
                *seq,
                *n_rot,
                *cos_per_token as u32,
                *interleaved as u32,
                *cos_row_stride,
            ]);
            cmd.set_compute_pipeline_state(&k.rope);
            cmd.set_kernel_buffer(0, Some(&**arena), *src as u64);
            cmd.set_kernel_buffer(1, Some(&**arena), *cos as u64);
            cmd.set_kernel_buffer(2, Some(&**arena), *sin as u64);
            cmd.set_kernel_buffer(3, Some(&**arena), *dst as u64);
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_arg(0));
            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_arg(1));
            cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_arg(2));
            cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_arg(3));
            cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_arg(4));
            cmd.set_kernel_buffer(9, Some(&**constants_buf), cb_arg(5));
            cmd.set_kernel_buffer(10, Some(&**constants_buf), cb_arg(6));
            cmd.set_kernel_buffer(11, Some(&**constants_buf), cb_arg(7));
            cmd.set_kernel_buffer(12, Some(&**constants_buf), cb_arg(8));
            cmd.set_kernel_buffer(13, Some(&**constants_buf), cb_arg(9));
            let nh = *hidden / *head_dim;
            let grid = MTLSize {
                width: *head_dim as u64,
                height: nh as u64,
                depth: (*batch * *seq) as u64,
            };
            let tg = MTLSize {
                width: (*head_dim).min(16) as u64,
                height: nh.min(8) as u64,
                depth: 1,
            };
            cmd.concurrent_dispatch_threads(grid, tg);
        }
        Thunk::GatedDeltaNet {
            q,
            k: k_off,
            v,
            g,
            beta,
            state,
            dst,
            batch,
            seq,
            heads,
            state_size,
            gate_per_channel,
            carry_state,
            save_checkpoints,
            ..
        } => {
            if crate::backend::encode::ops::gdn_prefers_chunk32(
                *batch,
                *seq,
                *heads,
                *state_size,
                *gate_per_channel,
                *save_checkpoints,
            ) && let Ok(scr) = crate::kernels::kernels().gdn_chunk_scratch()
            {
                let kk = crate::kernels::kernels();
                let (args, num_chunks) = crate::backend::encode::ops::gdn_chunk32_args(
                    *q,
                    *k_off,
                    *v,
                    *g,
                    *beta,
                    *state,
                    *dst,
                    *batch,
                    *seq,
                    *heads,
                    *carry_state,
                );
                unsafe {
                    let p = constants_buf.contents() as *mut u8;
                    std::ptr::write(
                        p.add(cb_off) as *mut crate::backend::encode::ops::GdnChunk32Args,
                        args,
                    );
                }
                cmd.set_compute_pipeline_state(kk.gated_delta_net_chunk32_prep.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(scr), 0);
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_off as u64);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: num_chunks as u64,
                        height: *heads as u64,
                        depth: *batch as u64,
                    },
                    MTLSize {
                        width: 32,
                        height: 4,
                        depth: 1,
                    },
                );
                let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                c1.set_barrier();
                c1.set_compute_pipeline_state(kk.gated_delta_net_chunk32_recur.icb());
                c1.set_kernel_buffer(0, Some(&**arena), 0);
                c1.set_kernel_buffer(1, Some(scr), 0);
                c1.set_kernel_buffer(2, Some(&**constants_buf), cb_off as u64);
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: 4,
                        height: *heads as u64,
                        depth: *batch as u64,
                    },
                    MTLSize {
                        width: 32,
                        height: 4,
                        depth: 1,
                    },
                );
                resources.borrow_mut().push(scr);
                return;
            }
            let f32_idx = |byte_off: usize| -> u64 { (byte_off / 4) as u64 };
            write_u64s(&[
                f32_idx(*q),
                f32_idx(*k_off),
                f32_idx(*v),
                f32_idx(*g),
                f32_idx(*beta),
                f32_idx(*state),
                f32_idx(*dst),
            ]);
            write_u32_at(56, *batch);
            write_u32_at(60, *seq);
            write_u32_at(64, *heads);
            write_u32_at(68, *state_size);
            write_u32_at(72, u32::from(*carry_state));
            write_u32_at(
                76,
                u32::from(*gate_per_channel) | (u32::from(*save_checkpoints) << 1),
            );
            cmd.set_compute_pipeline_state(&k.gated_delta_net_sg);
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            for slot in 0..7usize {
                cmd.set_kernel_buffer(1 + slot as u64, Some(&**constants_buf), cb_u64(slot));
            }
            cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(56));
            cmd.set_kernel_buffer(9, Some(&**constants_buf), cb_at(72));
            cmd.set_kernel_buffer(10, Some(&**constants_buf), cb_at(76));
            let nsg = 4u64;
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*state_size as u64).div_ceil(32),
                    height: *heads as u64,
                    depth: *batch as u64,
                },
                MTLSize {
                    width: 32,
                    height: nsg,
                    depth: 1,
                },
            );
        }
        Thunk::Qwen4GdnLazyFused3 { args } => {
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                std::ptr::write(
                    p.add(cb_off) as *mut crate::qwen4_prep::Qwen4GdnFused3Args,
                    *args,
                );
            }
            let is_batched = args.batch > 1;
            cmd.set_compute_pipeline_state(if is_batched {
                &k.qwen4_gdn_batched_fused3
            } else {
                &k.qwen4_gdn_lazy_fused3
            });
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
            let tiles_per_head = crate::backend::encode::ops::gdn_fused3_tiles_per_head(args.seq);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: args.nv as u64 * tiles_per_head,
                    height: if is_batched { args.batch as u64 } else { 1 },
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Qwen4GdnLazyRingFused3 { args } => {
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                std::ptr::write(
                    p.add(cb_off) as *mut crate::qwen4_prep::Qwen4GdnLazyRingFused3Args,
                    *args,
                );
            }
            cmd.set_compute_pipeline_state(if args.seq <= 8 {
                &k.qwen4_gdn_lazy_ring_fused3_m8
            } else {
                &k.qwen4_gdn_lazy_ring_fused3
            });
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
            let tiles_per_head = crate::backend::encode::ops::gdn_fused3_tiles_per_head(args.seq);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: args.nv as u64 * tiles_per_head,
                    height: args.batch.max(1) as u64,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Q8_0GateUpSwiGluM8 {
            x,
            gate_w,
            up_w,
            dst,
            m,
            k_dim,
            n,
        } => {
            let (w_buf, gate_raw) = icb_resolve_off(*gate_w, arena, weight_buffer);
            let (_, up_raw) = icb_resolve_off(*up_w, arena, weight_buffer);
            let args = crate::backend::encode::ops::Q8_0GateUpSwiGluM8Args {
                x_off: *x as u64,
                gate_w_off: gate_raw as u64,
                up_w_off: up_raw as u64,
                dst_off: *dst as u64,
                m_dim: *m,
                k_dim: *k_dim,
                n_dim: *n,
                _pad: 0,
            };
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                std::ptr::write(
                    p.add(cb_off) as *mut crate::backend::encode::ops::Q8_0GateUpSwiGluM8Args,
                    args,
                );
            }
            let use_direct = crate::backend::encode::ops::q8_direct_f32()
                && *m <= 8
                && (*k_dim as usize).is_multiple_of(32);
            if use_direct {
                let kk = crate::kernels::kernels();
                cmd.set_compute_pipeline_state(if *m <= 4 {
                    kk.q8_0_gate_up_swiglu_f32_sg_tm4.icb()
                } else {
                    kk.q8_0_gate_up_swiglu_f32_sg_tm8.icb()
                });
            } else {
                cmd.set_compute_pipeline_state(&k.q8_0_mm_gate_up_swiglu_m8);
            }
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
            cmd.set_kernel_buffer(2, Some(&**w_buf), 0);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: if use_direct {
                        (*n as u64).div_ceil(4)
                    } else {
                        (*n as u64).div_ceil(8)
                    },
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Qwen4GdnGatedRmsNorm { args } => {
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                std::ptr::write(
                    p.add(cb_off) as *mut crate::qwen4_prep::Qwen4GdnGatedRmsNormArgs,
                    *args,
                );
            }
            cmd.set_compute_pipeline_state(&k.qwen4_gdn_gated_rms_norm);
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (args.rows as u64).div_ceil(4),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Qwen4HcCollapse {
            x,
            w_q,
            xn,
            out,
            m,
            k: kk,
            d,
            hc,
            scheme_id,
        } => {
            let (w_buf, w_raw) = icb_resolve_off(*w_q, arena, weight_buffer);
            let args = crate::qwen4_prep::Qwen4HcCollapseArgs {
                x_off: (*x / 4) as u64,
                w_byte_off: w_raw as u64,
                xn_off: (*xn / 4) as u64,
                out_off: (*out / 4) as u64,
                m: *m,
                k: *kk,
                d: *d,
                hc: *hc,
            };
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                std::ptr::write(
                    p.add(cb_off) as *mut crate::qwen4_prep::Qwen4HcCollapseArgs,
                    args,
                );
            }
            let prefill = *m > crate::qwen4_prep::QWEN4_HC_COLLAPSE_MAX_M as u32;
            let use_mma_q6k = !prefill
                && *scheme_id == 2
                && *hc == 4
                && (2..=8).contains(m)
                && crate::backend::encode::ops::hc_collapse_q6k_mma();
            let use_mma_q8 = !prefill
                && *scheme_id != 2
                && *hc == 4
                && *m >= 2
                && crate::backend::encode::ops::hc_collapse_mma();
            let pipe = match (*scheme_id == 2, prefill, use_mma_q6k, use_mma_q8) {
                (true, true, _, _) => &k.qwen4_hc_collapse_prefill_q6_k,
                (false, true, _, _) => &k.qwen4_hc_collapse_prefill_q8_0,
                (true, false, true, _) => &k.qwen4_hc_collapse_q6_k_mma,
                (true, false, false, _) => &k.qwen4_hc_collapse_q6_k,
                (false, false, _, true) if *m > 8 => &k.qwen4_hc_collapse_q8_0_mma_m16,
                (false, false, _, true) => &k.qwen4_hc_collapse_q8_0_mma,
                (false, false, _, false) => &k.qwen4_hc_collapse_q8_0,
            };
            cmd.set_compute_pipeline_state(pipe);
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
            cmd.set_kernel_buffer(2, Some(&**w_buf), 0);
            let (grid, tg) = if prefill {
                let (tile_n, tile_m) = if *scheme_id == 2 {
                    (32u64, 64u64)
                } else {
                    (64u64, 32u64)
                };
                (
                    MTLSize {
                        width: (*d as u64).div_ceil(tile_n),
                        height: (*m as u64).div_ceil(tile_m),
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                )
            } else {
                (
                    MTLSize {
                        width: (*d as u64).div_ceil(if use_mma_q8 && *m <= 8 { 16 } else { 8 }),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: if use_mma_q8 || use_mma_q6k { 128 } else { 256 },
                        height: 1,
                        depth: 1,
                    },
                )
            };
            cmd.concurrent_dispatch_threadgroups(grid, tg);
        }
        Thunk::Qwen4HcCombineRmsNormMix { args, w0_q, w1_q } => {
            let (w0_buf, _) = icb_resolve_off(*w0_q, arena, weight_buffer);
            let (w1_buf, _) = icb_resolve_off(*w1_q, arena, weight_buffer);
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                std::ptr::write(
                    p.add(cb_off) as *mut crate::qwen4_prep::Qwen4HcCombineMixArgs,
                    *args,
                );
            }
            let total_n = (args.n0 + args.n1) as u64;
            if args.m <= 1 && !crate::backend::encode::ops::hc_mix_m1_split() {
                cmd.set_compute_pipeline_state(&k.qwen4_hc_combine_rms_norm_mix_q8_0);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                cmd.set_kernel_buffer(2, Some(&**w0_buf), 0);
                cmd.set_kernel_buffer(3, Some(&**w1_buf), 0);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: total_n.div_ceil(4),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
            } else if args.m <= 1 {
                cmd.set_compute_pipeline_state(&k.qwen4_hc_combine_rms_norm_m8);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: args.hc as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                c1.set_barrier();
                c1.set_compute_pipeline_state(&k.qwen4_hc_mix_q8_0_m1);
                c1.set_kernel_buffer(0, Some(&**arena), 0);
                c1.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                c1.set_kernel_buffer(2, Some(&**w0_buf), 0);
                c1.set_kernel_buffer(3, Some(&**w1_buf), 0);
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: total_n,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                cmd.set_compute_pipeline_state(&k.qwen4_hc_combine_rms_norm_m8);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: args.hc as u64,
                        height: args.m as u64,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );

                let kk = crate::kernels::kernels();
                if crate::backend::encode::ops::hc_mix_m8_mma()
                    && total_n > 0
                    && (total_n * (args.m as u64) * 8) <= 524_288
                    && let Ok(scr) = kk.q8_split_scratch()
                {
                    let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                    c1.set_barrier();
                    c1.set_compute_pipeline_state(if args.m > 8 {
                        &k.qwen4_hc_mix_q8_0_m16_mma_sk
                    } else {
                        &k.qwen4_hc_mix_q8_0_m8_mma_sk
                    });
                    c1.set_kernel_buffer(0, Some(&**arena), 0);
                    c1.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                    c1.set_kernel_buffer(2, Some(&**w0_buf), 0);
                    c1.set_kernel_buffer(3, Some(&**w1_buf), 0);
                    c1.set_kernel_buffer(4, Some(scr), 0);
                    c1.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (args.n0 as u64).div_ceil(8) + (args.n1 as u64).div_ceil(8),
                            height: 8,
                            depth: if args.m > 8 {
                                (args.m as u64).div_ceil(8)
                            } else {
                                1
                            },
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    let c2 = icb.indirect_compute_command_at_index((cmd_idx + 2) as u64);
                    c2.set_barrier();
                    c2.set_compute_pipeline_state(&k.qwen4_hc_mix_q8_0_m8_reduce);
                    c2.set_kernel_buffer(0, Some(&**arena), 0);
                    c2.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                    c2.set_kernel_buffer(2, Some(scr), 0);
                    c2.concurrent_dispatch_threads(
                        MTLSize {
                            width: total_n,
                            height: args.m as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256u64.min(total_n).max(1),
                            height: 1,
                            depth: 1,
                        },
                    );
                    resources.borrow_mut().push(scr);
                } else {
                    let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                    c1.set_barrier();
                    c1.set_compute_pipeline_state(&k.qwen4_hc_mix_q8_0_m8);
                    c1.set_kernel_buffer(0, Some(&**arena), 0);
                    c1.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                    c1.set_kernel_buffer(2, Some(&**w0_buf), 0);
                    c1.set_kernel_buffer(3, Some(&**w1_buf), 0);
                    c1.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: total_n,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                }
            }
        }
        Thunk::Qwen4QsaAppendAndSelect { args, k_gain_off } => {
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                std::ptr::write(
                    p.add(cb_off) as *mut crate::qwen4_prep::Qwen4QsaAppendAndSelectArgs,
                    *args,
                );
            }
            let (k_gain_buf, _) = icb_resolve_off(*k_gain_off, arena, weight_buffer);
            let mut step = 0usize;
            if args.b_new_max > 0 {
                cmd.set_compute_pipeline_state(&k.qwen4_qsa_pool_blocks);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                cmd.set_kernel_buffer(2, Some(&**k_gain_buf), 0);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: args.b_new_max as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                step += 1;
            }
            let total_blocks = args.max_blocks_past + args.b_new_max;
            if args.s > 0 && total_blocks > 0 {
                let scr = crate::kernels::kernels()
                    .qsa_scores_scratch()
                    .expect("qsa_scores_scratch validated");
                let c_score = if step == 0 {
                    cmd
                } else {
                    let c = icb.indirect_compute_command_at_index((cmd_idx + step) as u64);
                    c.set_barrier();
                    c
                };
                c_score.set_compute_pipeline_state(&k.qwen4_qsa_score_blocks);
                c_score.set_kernel_buffer(0, Some(&**arena), 0);
                c_score.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                c_score.set_kernel_buffer(2, Some(scr), 0);
                c_score.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (total_blocks as u64).div_ceil(4),
                        height: args.s as u64,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                step += 1;
                let c_sel = icb.indirect_compute_command_at_index((cmd_idx + step) as u64);
                c_sel.set_barrier();
                c_sel.set_compute_pipeline_state(&k.qwen4_qsa_select_topk);
                c_sel.set_kernel_buffer(0, Some(&**arena), 0);
                c_sel.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                c_sel.set_kernel_buffer(2, Some(scr), 0);
                c_sel.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: args.s as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                resources.borrow_mut().push(scr);
            }
        }
        Thunk::Qwen4KvQuantizeQ8 { args } => {
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                std::ptr::write(
                    p.add(cb_off) as *mut crate::qwen4_prep::Qwen4KvQuantizeQ8Args,
                    *args,
                );
            }
            let groups = (args.head_dim / args.group_size.max(1)).max(1);
            cmd.set_compute_pipeline_state(&k.qwen4_kv_quantize_q8);
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: args.n_kv as u64,
                    height: (groups * args.s) as u64,
                    depth: 2,
                },
                MTLSize {
                    width: args.group_size as u64,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Qwen4KvQ8Attend { args, .. } => {
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                std::ptr::write(
                    p.add(cb_off) as *mut crate::qwen4_prep::Qwen4KvQ8AttendArgs,
                    *args,
                );
            }
            let total_rows = args.heads * args.seq_q;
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
                cmd.set_compute_pipeline_state(&k.qwen4_kv_attend_q8_split_gqa4);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: total_rows4 as u64,
                        height: batch_h,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
            } else if use_split {
                let tg = if args.head_dim > 256 { 128u64 } else { 256u64 };
                cmd.set_compute_pipeline_state(&k.qwen4_kv_attend_q8_split);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: total_rows as u64,
                        height: batch_h,
                        depth: 1,
                    },
                    MTLSize {
                        width: tg,
                        height: 1,
                        depth: 1,
                    },
                );
            } else if use_gqa4 {
                let total_rows4 = (args.heads / 4) * args.seq_q;
                cmd.set_compute_pipeline_state(&k.qwen4_kv_attend_q8_warp_gqa4);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (total_rows4 as u64).div_ceil(4),
                        height: batch_h,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                cmd.set_compute_pipeline_state(&k.qwen4_kv_attend_q8_warp);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (total_rows as u64).div_ceil(4),
                        height: batch_h,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
            }
        }
        // ── Inkling-2 decode set ────────────────────────────────────────────
        // Raw-GPU custom ops (the ten `ink2.*` kernels and fused elementwise
        // regions) know their own pipeline, binds and grid; the segment only
        // hands them the indirect command and a constants slice.
        Thunk::CustomGpuOp {
            kernel,
            inputs,
            output,
            attrs,
        } => {
            let ins: Vec<(usize, u32)> = inputs.iter().map(|(o, l, _)| (*o, *l)).collect();
            let d = crate::op_registry::MetalIcbDispatch {
                cmd,
                icb,
                cmd_idx,
                resources,
                owned,
                transposes,
                down_t_slab,
                arena,
                shared_input_buffer,
                weight_buffer,
                constants: constants_buf,
                cb_off,
                inputs: &ins,
                output: (output.0, output.1),
                attrs,
            };
            match kernel.encode_icb(&d) {
                Ok(true) => {}
                // `icb_cmd_count` said this op was recordable, so a refusal here
                // is a disagreement between the predicate and the encoder —
                // and an empty command would silently drop the op's output.
                Ok(false) => panic!(
                    "rlx-metal: Op::Custom('{}') refused an ICB command that \
                     icb_cmd_count accepted",
                    kernel.name()
                ),
                Err(e) => panic!(
                    "rlx-metal: Op::Custom('{}') ICB encode failed: {e}",
                    kernel.name()
                ),
            }
        }
        // One-row GGUF GEMV. `arena` is the activation arena at base 0, `wbuf`
        // the weight buffer at base 0 (or the arena when the weight is not
        // externalised); the offsets go through the constants slice.
        Thunk::DequantMatMulGguf {
            x,
            w_q,
            dst,
            m,
            k: kdim,
            n,
            scheme,
            ..
        } => {
            let kk = crate::kernels::kernels();
            let (w_buf, w_raw) = icb_resolve_off(*w_q, arena, weight_buffer);
            write_u64_at(0, *x as u64);
            write_u64_at(8, w_raw as u64);
            write_u64_at(16, *dst as u64);
            if *m > 1 {
                // Small-M GEMM: 4 = m, 5 = k, 6 = n, 7 = the weight buffer.
                write_u32_at(24, *kdim);
                write_u32_at(28, *n);
                write_u32_at(32, *m);
                let q4k_af4h_mm_ok = matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ4K)
                    && (2..=8).contains(m)
                    && *n < 16384
                    && kdim.is_multiple_of(256)
                    && !rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_DISABLE")
                    && crate::backend::encode::ops::q4k_af4h_enabled();
                if q4k_af4h_mm_ok
                    && let Some((slab_buf, slots)) = q4k_af4h_slab
                    && let Some(&(slot_off, plane1_off)) = slots.get(&(*w_q, *kdim, *n))
                {
                    write_u64_at(8, slot_off);
                    write_u64_at(40, plane1_off);
                    cmd.set_compute_pipeline_state(kk.q4k_af4h_mm_f16_m8_k4.icb());
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(40));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(32));
                    cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(24));
                    cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(28));
                    cmd.set_kernel_buffer(8, Some(&**slab_buf), 0);
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(8),
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    let slab_static: &'static Buffer =
                        unsafe { &*((&**slab_buf) as *const Buffer) };
                    resources.borrow_mut().push(slab_static);
                    return;
                }
                let q5k_af5h_mm_ok = matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ5K)
                    && (2..=8).contains(m)
                    && *n < 16384
                    && kdim.is_multiple_of(256)
                    && !rlx_ir::env::flag("RLX_METAL_Q5K_GEMM_DISABLE")
                    && crate::backend::encode::ops::q5k_af5h_enabled();
                if q5k_af5h_mm_ok
                    && let Some((slab_buf, slots)) = q5k_af5h_slab
                    && let Some(&(slot_off, plane1_off, plane2_off)) = slots.get(&(*w_q, *kdim, *n))
                {
                    write_u64_at(8, slot_off);
                    write_u64_at(40, plane1_off);
                    write_u64_at(48, plane2_off);
                    cmd.set_compute_pipeline_state(kk.q5k_af5h_mm_f16_m8_k4.icb());
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(40));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(48));
                    cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(32));
                    cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(24));
                    cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(28));
                    cmd.set_kernel_buffer(9, Some(&**slab_buf), 0);
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(8),
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    let slab_static: &'static Buffer =
                        unsafe { &*((&**slab_buf) as *const Buffer) };
                    resources.borrow_mut().push(slab_static);
                    return;
                }
                let q8a_scheme_ok = match scheme {
                    rlx_ir::quant::QuantScheme::GgufQ5K => {
                        !rlx_ir::env::flag("RLX_METAL_Q5K_GEMM_DISABLE")
                    }
                    rlx_ir::quant::QuantScheme::GgufQ4K => {
                        !rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_DISABLE")
                    }
                    _ => false,
                };
                if q8a_scheme_ok
                    && (2..=8).contains(m)
                    && *n < 16384
                    && crate::backend::encode::ops::q5k_q8a_enabled()
                    && crate::backend::encode::ops::m8_mma()
                    && let Some((slab_buf, slots)) = q5k_q8a_slab
                    && let Some(&slot_off) = slots.get(&(*w_q, *kdim, *n))
                {
                    write_u64_at(8, slot_off);
                    cmd.set_compute_pipeline_state(kk.q5k_q8a_mm_f16_m8_k4.icb());
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(32));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                    cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(28));
                    cmd.set_kernel_buffer(7, Some(&**slab_buf), 0);
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(8),
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    let slab_static: &'static Buffer =
                        unsafe { &*((&**slab_buf) as *const Buffer) };
                    resources.borrow_mut().push(slab_static);
                    return;
                }
                // `_tm4`/`_tm8` are one threadgroup per 4/8 output columns;
                // the 64×64 sg tiles (`q8_0_mm_f32_sg`, `nvfp4_mm_f32_sg`)
                // are one threadgroup per output tile, 2-D grid. Both ABI
                // forms are identical (`0` arena, `1/2/3` x/w/dst ulong
                // offsets, `4/5/6` m/k/n, `7` the weight buffer).
                use rlx_ir::quant::QuantScheme as Q;
                // The per-op encoder takes the F16 twin when the switch is on,
                // so the segment must pick it too — same ABI and grid.
                let f16 = crate::backend::encode::ops::f16_mma();
                let steel = crate::backend::encode::ops::steel_gemm();
                let m8_mma = crate::backend::encode::ops::m8_mma();
                let kq_direct = crate::backend::encode::ops::kquant_direct_f32();
                let q8_direct = crate::backend::encode::ops::q8_direct_f32();
                let direct_ok = (2..=8).contains(m)
                    && match scheme {
                        Q::GgufQ4K | Q::GgufQ5K | Q::GgufQ6K | Q::GgufIQ4XS => {
                            kq_direct && (*kdim as usize).is_multiple_of(256)
                        }
                        Q::GgufQ8_0 => q8_direct && (*kdim as usize).is_multiple_of(32),
                        _ => false,
                    };
                if direct_ok {
                    let sk = kquant_sk_count(*m, *kdim, *n, *scheme);
                    if sk > 1
                        && (*m as u64 * *n as u64 * sk as u64) <= 524_288
                        && let Ok(scr) = kk.q8_split_scratch()
                    {
                        let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                        write_u32_at(36, sk);
                        unsafe {
                            let p = constants_buf.contents() as *mut u8;
                            std::ptr::write(p.add(cb1) as *mut u64, *dst as u64);
                            std::ptr::write(p.add(cb1 + 8) as *mut u32, *m);
                            std::ptr::write(p.add(cb1 + 12) as *mut u32, *n);
                            std::ptr::write(p.add(cb1 + 16) as *mut u32, sk);
                        }
                        let pipe = match (scheme, *m <= 4) {
                            (Q::GgufQ4K, true) => kk.q4k_mm_f32_sg_tm4_sk.icb(),
                            (Q::GgufQ4K, false) => kk.q4k_mm_f32_sg_tm8_sk.icb(),
                            (Q::GgufQ5K, true) => kk.q5k_mm_f32_sg_tm4_sk.icb(),
                            (Q::GgufQ5K, false) => kk.q5k_mm_f32_sg_tm8_sk.icb(),
                            (Q::GgufQ6K, true) => kk.q6k_mm_f32_sg_tm4_sk.icb(),
                            (Q::GgufQ6K, false) => kk.q6k_mm_f32_sg_tm8_sk.icb(),
                            (Q::GgufIQ4XS, true) => kk.iq4_xs_mm_f32_sg_tm4_sk.icb(),
                            (Q::GgufIQ4XS, false) => kk.iq4_xs_mm_f32_sg_tm8_sk.icb(),
                            (Q::GgufQ8_0, true) => kk.q8_0_mm_f32_sg_nr4_tm4_sk.icb(),
                            (Q::GgufQ8_0, false) => kk.q8_0_mm_f32_sg_nr4_tm8_sk.icb(),
                            _ => unreachable!("direct_ok guard"),
                        };
                        cmd.set_compute_pipeline_state(pipe);
                        cmd.set_kernel_buffer(0, Some(&**arena), 0);
                        cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                        cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                        cmd.set_kernel_buffer(3, Some(scr), 0);
                        cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(32));
                        cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                        cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(28));
                        cmd.set_kernel_buffer(7, Some(&**w_buf), 0);
                        cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(36));
                        cmd.concurrent_dispatch_threadgroups(
                            MTLSize {
                                width: if *m <= 4 {
                                    (*n as u64).div_ceil(8)
                                } else {
                                    (*n as u64).div_ceil(4)
                                },
                                height: sk as u64,
                                depth: 1,
                            },
                            MTLSize {
                                width: 128,
                                height: 1,
                                depth: 1,
                            },
                        );
                        let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                        c1.set_barrier();
                        c1.set_compute_pipeline_state(kk.q8_0_sk_reduce.icb());
                        c1.set_kernel_buffer(0, Some(&**arena), 0);
                        c1.set_kernel_buffer(1, Some(scr), 0);
                        c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                        c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                        c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
                        c1.set_kernel_buffer(5, Some(&**constants_buf), (cb1 + 16) as u64);
                        c1.concurrent_dispatch_threads(
                            MTLSize {
                                width: *n as u64,
                                height: *m as u64,
                                depth: 1,
                            },
                            MTLSize {
                                width: 256u64.min(*n as u64).max(1),
                                height: 1,
                                depth: 1,
                            },
                        );
                        resources.borrow_mut().push(scr);
                        return;
                    }
                    let pipe = match (scheme, *m <= 4) {
                        (Q::GgufQ4K, true) => kk.q4k_mm_f32_sg_tm4.icb(),
                        (Q::GgufQ4K, false) => kk.q4k_mm_f32_sg_tm8.icb(),
                        (Q::GgufQ5K, true) => kk.q5k_mm_f32_sg_tm4.icb(),
                        (Q::GgufQ5K, false) => kk.q5k_mm_f32_sg_tm8.icb(),
                        (Q::GgufQ6K, true) => kk.q6k_mm_f32_sg_tm4.icb(),
                        (Q::GgufQ6K, false) => kk.q6k_mm_f32_sg_tm8.icb(),
                        (Q::GgufIQ4XS, true) => kk.iq4_xs_mm_f32_sg_tm4.icb(),
                        (Q::GgufIQ4XS, false) => kk.iq4_xs_mm_f32_sg_tm8.icb(),
                        (Q::GgufQ8_0, true) => kk.q8_0_mm_f32_sg_nr4_tm4.icb(),
                        (Q::GgufQ8_0, false) => kk.q8_0_mm_f32_sg_nr4_tm8.icb(),
                        _ => unreachable!("direct_ok guard"),
                    };
                    cmd.set_compute_pipeline_state(pipe);
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(32));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                    cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(28));
                    cmd.set_kernel_buffer(7, Some(&**w_buf), 0);
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: if *m <= 4 {
                                (*n as u64).div_ceil(8)
                            } else {
                                (*n as u64).div_ceil(4)
                            },
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    return;
                }
                let (pipe, grid, tg) = match scheme {
                    Q::GgufQ8_0
                        if (2..=16).contains(m)
                            && m8_mma
                            && (1..16384).contains(&(*n as usize))
                            && (*kdim as usize).is_multiple_of(128)
                            && rlx_ir::env::var("RLX_METAL_Q8_M8_K4").as_deref() != Some("0") =>
                    {
                        let sk = q8_sk_count(*m, *kdim, *n, *scheme);
                        if sk > 1 && (*m as u64 * *n as u64 * sk as u64) <= 524_288 {
                            if let Ok(scr) = kk.q8_split_scratch() {
                                let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                                write_u32_at(36, sk);
                                unsafe {
                                    let p = constants_buf.contents() as *mut u8;
                                    std::ptr::write(p.add(cb1) as *mut u64, *dst as u64);
                                    std::ptr::write(p.add(cb1 + 8) as *mut u32, *m);
                                    std::ptr::write(p.add(cb1 + 12) as *mut u32, *n);
                                    std::ptr::write(p.add(cb1 + 16) as *mut u32, sk);
                                }
                                cmd.set_compute_pipeline_state(if *m > 8 {
                                    kk.q8_0_mm_f16_m16_k4_sk.icb()
                                } else {
                                    kk.q8_0_mm_f16_m8_k4_sk.icb()
                                });
                                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                                cmd.set_kernel_buffer(3, Some(scr), 0);
                                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(32));
                                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                                cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(28));
                                cmd.set_kernel_buffer(7, Some(&**w_buf), 0);
                                cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(36));
                                cmd.concurrent_dispatch_threadgroups(
                                    MTLSize {
                                        width: (*n as u64).div_ceil(8),
                                        height: sk as u64,
                                        depth: 1,
                                    },
                                    MTLSize {
                                        width: 128,
                                        height: 1,
                                        depth: 1,
                                    },
                                );
                                let c1 =
                                    icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                                c1.set_barrier();
                                c1.set_compute_pipeline_state(kk.q8_0_sk_reduce.icb());
                                c1.set_kernel_buffer(0, Some(&**arena), 0);
                                c1.set_kernel_buffer(1, Some(scr), 0);
                                c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                                c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                                c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
                                c1.set_kernel_buffer(5, Some(&**constants_buf), (cb1 + 16) as u64);
                                c1.concurrent_dispatch_threads(
                                    MTLSize {
                                        width: *n as u64,
                                        height: *m as u64,
                                        depth: 1,
                                    },
                                    MTLSize {
                                        width: 256u64.min(*n as u64).max(1),
                                        height: 1,
                                        depth: 1,
                                    },
                                );
                                resources.borrow_mut().push(scr);
                                return;
                            }
                        }
                        if *m <= 8
                            && *n >= 2048
                            && (*kdim as usize).is_multiple_of(128)
                            && rlx_ir::env::var("RLX_Q8_BN16").as_deref() != Some("0")
                        {
                            (
                                kk.q8_0_mm_f16_m8_k8_bn16.icb(),
                                MTLSize {
                                    width: (*n as u64).div_ceil(16),
                                    height: 1,
                                    depth: 1,
                                },
                                MTLSize {
                                    width: 128,
                                    height: 1,
                                    depth: 1,
                                },
                            )
                        } else {
                            (
                                if *m > 8 {
                                    kk.q8_0_mm_f16_m16_k4.icb()
                                } else {
                                    kk.q8_0_mm_f16_m8_k4.icb()
                                },
                                MTLSize {
                                    width: (*n as u64).div_ceil(8),
                                    height: 1,
                                    depth: 1,
                                },
                                MTLSize {
                                    width: 128,
                                    height: 1,
                                    depth: 1,
                                },
                            )
                        }
                    }
                    Q::GgufQ8_0 if *m > 8 => {
                        let sk = if steel {
                            q8_sk_count(*m, *kdim, *n, *scheme)
                        } else {
                            1
                        };
                        if steel
                            && sk > 1
                            && (*m as u64 * *n as u64 * sk as u64) <= 1_048_576
                            && let Ok(scr) = kk.q8_split_scratch()
                        {
                            let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                            write_u32_at(36, sk);
                            unsafe {
                                let p = constants_buf.contents() as *mut u8;
                                std::ptr::write(p.add(cb1) as *mut u64, *dst as u64);
                                std::ptr::write(p.add(cb1 + 8) as *mut u32, *m);
                                std::ptr::write(p.add(cb1 + 12) as *mut u32, *n);
                                std::ptr::write(p.add(cb1 + 16) as *mut u32, sk);
                            }
                            cmd.set_compute_pipeline_state(kk.q8_0_mm_steel_f16_sk.icb());
                            cmd.set_kernel_buffer(0, Some(&**arena), 0);
                            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                            cmd.set_kernel_buffer(3, Some(scr), 0);
                            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(32));
                            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                            cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(28));
                            cmd.set_kernel_buffer(7, Some(&**w_buf), 0);
                            cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(36));
                            cmd.concurrent_dispatch_threadgroups(
                                MTLSize {
                                    width: (*m as u64).div_ceil(64),
                                    height: (*n as u64).div_ceil(64),
                                    depth: sk as u64,
                                },
                                MTLSize {
                                    width: 128,
                                    height: 1,
                                    depth: 1,
                                },
                            );
                            let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                            c1.set_barrier();
                            c1.set_compute_pipeline_state(kk.q8_0_sk_reduce.icb());
                            c1.set_kernel_buffer(0, Some(&**arena), 0);
                            c1.set_kernel_buffer(1, Some(scr), 0);
                            c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                            c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                            c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
                            c1.set_kernel_buffer(5, Some(&**constants_buf), (cb1 + 16) as u64);
                            c1.concurrent_dispatch_threads(
                                MTLSize {
                                    width: *n as u64,
                                    height: *m as u64,
                                    depth: 1,
                                },
                                MTLSize {
                                    width: 256u64.min(*n as u64).max(1),
                                    height: 1,
                                    depth: 1,
                                },
                            );
                            resources.borrow_mut().push(scr);
                            return;
                        }
                        (
                            if steel {
                                kk.q8_0_mm_steel_f16.icb()
                            } else if f16 {
                                kk.q8_0_mm_f16_sg.icb()
                            } else {
                                kk.q8_0_mm_f32_sg.icb()
                            },
                            MTLSize {
                                width: (*m as u64).div_ceil(64),
                                height: (*n as u64).div_ceil(64),
                                depth: 1,
                            },
                            MTLSize {
                                width: if steel { 128 } else { 256 },
                                height: 1,
                                depth: 1,
                            },
                        )
                    }
                    Q::GgufQ8_0 if *m <= 8 && m8_mma && *n >= 16384 => (
                        kk.q8_0_mm_f16_m8.icb(),
                        MTLSize {
                            width: (*n as u64).div_ceil(32),
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    ),
                    Q::GgufQ8_0 => (
                        if *m <= 4 {
                            kk.q8_0_mm_f32_sg_tm4.icb()
                        } else {
                            kk.q8_0_mm_f32_sg_tm8.icb()
                        },
                        MTLSize {
                            width: (*n as u64).div_ceil(4),
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    ),
                    Q::GgufNVFP4 if *m > 8 => (
                        if steel {
                            kk.nvfp4_mm_steel_f16.icb()
                        } else if f16 {
                            kk.nvfp4_mm_f16_sg.icb()
                        } else {
                            kk.nvfp4_mm_f32_sg.icb()
                        },
                        MTLSize {
                            width: (*m as u64).div_ceil(64),
                            height: (*n as u64).div_ceil(64),
                            depth: 1,
                        },
                        MTLSize {
                            width: if steel { 128 } else { 256 },
                            height: 1,
                            depth: 1,
                        },
                    ),
                    Q::GgufNVFP4 if *m <= 8 && m8_mma && *n >= 16384 => (
                        kk.nvfp4_mm_f16_m8.icb(),
                        MTLSize {
                            width: (*n as u64).div_ceil(32),
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    ),
                    Q::GgufQ4K | Q::GgufQ5K | Q::GgufQ6K | Q::GgufIQ4XS
                        if *m <= 16 && crate::backend::encode::ops::kquant_m8_mma() =>
                    {
                        let m16 = *m > 8;
                        let wide =
                            !m16 && *n >= crate::backend::encode::ops::kquant_m8_wide_min();
                        let pipe = match (scheme, wide, m16) {
                            (Q::GgufQ4K, true, false) => kk.q4k_mm_f16_m8.icb(),
                            (Q::GgufQ5K, true, false) => kk.q5k_mm_f16_m8.icb(),
                            (Q::GgufQ6K, true, false) => kk.q6k_mm_f16_m8.icb(),
                            (Q::GgufIQ4XS, true, false) => kk.iq4_xs_mm_f16_m8.icb(),
                            (Q::GgufQ4K, false, true) => kk.q4k_mm_f16_m16_k4.icb(),
                            (Q::GgufQ5K, false, true) => kk.q5k_mm_f16_m16_k4.icb(),
                            (Q::GgufQ6K, false, true) => kk.q6k_mm_f16_m16_k4.icb(),
                            (Q::GgufIQ4XS, false, true) => kk.iq4_xs_mm_f16_m16_k4.icb(),
                            (Q::GgufQ4K, false, false) => kk.q4k_mm_f16_m8_k4.icb(),
                            (Q::GgufQ5K, false, false) => kk.q5k_mm_f16_m8_k4.icb(),
                            (Q::GgufQ6K, false, false) => kk.q6k_mm_f16_m8_k4.icb(),
                            (Q::GgufIQ4XS, false, false) => kk.iq4_xs_mm_f16_m8_k4.icb(),
                            _ => unreachable!("kquant_m8 scheme guard"),
                        };
                        let cols = if wide { 32 } else { 8 };
                        (
                            pipe,
                            MTLSize {
                                width: (*n as u64).div_ceil(cols),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: 128,
                                height: 1,
                                depth: 1,
                            },
                        )
                    }
                    Q::GgufQ4K | Q::GgufQ5K | Q::GgufQ6K | Q::GgufIQ4XS => (
                        if steel {
                            match scheme {
                                Q::GgufQ4K => kk.q4k_mm_steel_f16.icb(),
                                Q::GgufQ5K => kk.q5k_mm_steel_f16.icb(),
                                Q::GgufQ6K => kk.q6k_mm_steel_f16.icb(),
                                _ => kk.iq4_xs_mm_steel_f16.icb(),
                            }
                        } else {
                            match scheme {
                                Q::GgufQ4K => kk.q4k_mm_f32_sg.icb(),
                                Q::GgufQ5K => kk.q5k_mm_f32_sg.icb(),
                                Q::GgufQ6K => kk.q6k_mm_f32_sg.icb(),
                                _ => kk.iq4_xs_mm_f32_sg.icb(),
                            }
                        },
                        MTLSize {
                            width: (*m as u64).div_ceil(64),
                            height: (*n as u64).div_ceil(64),
                            depth: 1,
                        },
                        MTLSize {
                            width: if steel { 128 } else { 256 },
                            height: 1,
                            depth: 1,
                        },
                    ),
                    Q::GgufBF16 => (
                        kk.bf16_mm_f32_sg.icb(),
                        MTLSize {
                            width: (*n as u64).div_ceil(4),
                            height: (*m as u64).div_ceil(8),
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    ),
                    _ => (
                        if *m <= 4 {
                            kk.nvfp4_mm_f32_tm4.icb()
                        } else {
                            kk.nvfp4_mm_f32_tm8.icb()
                        },
                        MTLSize {
                            width: (*n as u64).div_ceil(8),
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                    ),
                };
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                for (idx, off) in [(1u64, 0usize), (2, 8), (3, 16), (4, 32), (5, 24), (6, 28)] {
                    cmd.set_kernel_buffer(idx, Some(&**constants_buf), cb_at(off));
                }
                cmd.set_kernel_buffer(7, Some(&**w_buf), 0);
                cmd.concurrent_dispatch_threadgroups(grid, tg);
                return;
            }
            write_u32_at(24, *kdim);
            write_u32_at(28, *n);
            if matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ8_0)
                && q8_col_enabled()
                && let Some((col_buf, slots)) = q8_col_slab
                && let Some(&col_off) = slots.get(&(*w_q, *kdim, *n))
            {
                let sk = q8_col_sk(*kdim, *n);
                let intra = q8_col_intra();
                let fp16_bt = q8_col_fp16();
                write_u64_at(8, col_off);
                if sk > 1
                    && (*n as u64 * sk as u64) <= 1_048_576
                    && let Ok(scr) = kk.q8_split_scratch()
                {
                    let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                    write_u32_at(32, sk);
                    unsafe {
                        let p = constants_buf.contents() as *mut u8;
                        std::ptr::write(p.add(cb1) as *mut u64, *dst as u64);
                        std::ptr::write(p.add(cb1 + 8) as *mut u32, 1u32);
                        std::ptr::write(p.add(cb1 + 12) as *mut u32, *n);
                        std::ptr::write(p.add(cb1 + 16) as *mut u32, sk);
                    }
                    cmd.set_compute_pipeline_state(if fp16_bt {
                        kk.q8_0_col32_mv_h16_sk.icb()
                    } else {
                        kk.q8_0_col32_mv_f32_sk.icb()
                    });
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(3, Some(scr), 0);
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(28));
                    cmd.set_kernel_buffer(6, Some(&**col_buf), 0);
                    cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(32));
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(32),
                            height: sk as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 32,
                            height: 1,
                            depth: 1,
                        },
                    );
                    let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                    c1.set_barrier();
                    c1.set_compute_pipeline_state(kk.q8_0_sk_reduce.icb());
                    c1.set_kernel_buffer(0, Some(&**arena), 0);
                    c1.set_kernel_buffer(1, Some(scr), 0);
                    c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                    c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                    c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
                    c1.set_kernel_buffer(5, Some(&**constants_buf), (cb1 + 16) as u64);
                    c1.concurrent_dispatch_threads(
                        MTLSize {
                            width: *n as u64,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256u64.min(*n as u64).max(1),
                            height: 1,
                            depth: 1,
                        },
                    );
                    resources.borrow_mut().push(scr);
                    return;
                }
                cmd.set_compute_pipeline_state(if intra && fp16_bt {
                    kk.q8_0_col32_mv_h16_nsg4.icb()
                } else if intra {
                    kk.q8_0_col32_mv_f32_nsg4.icb()
                } else {
                    kk.q8_0_col32_mv_f32.icb()
                });
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(28));
                cmd.set_kernel_buffer(6, Some(&**col_buf), 0);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(32),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: if intra { 128 } else { 32 },
                        height: 1,
                        depth: 1,
                    },
                );
                return;
            }
            let sk = q8_sk_count(*m, *kdim, *n, *scheme);
            if sk > 1 && (*n as u64 * sk as u64) <= 524_288 {
                if let Ok(scr) = kk.q8_split_scratch() {
                    let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                    write_u32_at(32, sk);
                    unsafe {
                        let p = constants_buf.contents() as *mut u8;
                        std::ptr::write(p.add(cb1) as *mut u64, *dst as u64);
                        std::ptr::write(p.add(cb1 + 8) as *mut u32, 1u32);
                        std::ptr::write(p.add(cb1 + 12) as *mut u32, *n);
                        std::ptr::write(p.add(cb1 + 16) as *mut u32, sk);
                    }
                    cmd.set_compute_pipeline_state(kk.q8_0_mv_char4_sk.icb());
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(3, Some(scr), 0);
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(28));
                    cmd.set_kernel_buffer(6, Some(&**w_buf), 0);
                    cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(32));
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(4),
                            height: sk as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                    c1.set_barrier();
                    c1.set_compute_pipeline_state(kk.q8_0_sk_reduce.icb());
                    c1.set_kernel_buffer(0, Some(&**arena), 0);
                    c1.set_kernel_buffer(1, Some(scr), 0);
                    c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                    c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                    c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
                    c1.set_kernel_buffer(5, Some(&**constants_buf), (cb1 + 16) as u64);
                    c1.concurrent_dispatch_threads(
                        MTLSize {
                            width: *n as u64,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256u64.min(*n as u64).max(1),
                            height: 1,
                            depth: 1,
                        },
                    );
                    resources.borrow_mut().push(scr);
                    return;
                }
            }
            if matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ4K)
                && *n < 16384
                && kdim.is_multiple_of(256)
                && !rlx_ir::env::flag("RLX_METAL_Q4K_FUSED_DISABLE")
                && crate::backend::encode::ops::q4k_af4h_enabled()
                && let Some((slab_buf, slots)) = q4k_af4h_slab
                && let Some(&(slot_off, plane1_off)) = slots.get(&(*w_q, *kdim, *n))
            {
                write_u64_at(8, slot_off);
                write_u64_at(40, plane1_off);
                cmd.set_compute_pipeline_state(kk.q4k_af4h_mv_m1.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(40));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(28));
                cmd.set_kernel_buffer(7, Some(&**slab_buf), 0);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(8),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                let slab_static: &'static Buffer = unsafe { &*((&**slab_buf) as *const Buffer) };
                resources.borrow_mut().push(slab_static);
                return;
            }
            if matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ5K)
                && *n < 16384
                && kdim.is_multiple_of(256)
                && !rlx_ir::env::flag("RLX_METAL_Q5K_FUSED_DISABLE")
                && crate::backend::encode::ops::q5k_af5h_enabled()
                && let Some((slab_buf, slots)) = q5k_af5h_slab
                && let Some(&(slot_off, plane1_off, plane2_off)) = slots.get(&(*w_q, *kdim, *n))
            {
                write_u64_at(8, slot_off);
                write_u64_at(40, plane1_off);
                write_u64_at(48, plane2_off);
                cmd.set_compute_pipeline_state(kk.q5k_af5h_mv_m1.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(40));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(48));
                cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(24));
                cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(28));
                cmd.set_kernel_buffer(8, Some(&**slab_buf), 0);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(8),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                let slab_static: &'static Buffer = unsafe { &*((&**slab_buf) as *const Buffer) };
                resources.borrow_mut().push(slab_static);
                return;
            }
            if matches!(
                scheme,
                rlx_ir::quant::QuantScheme::GgufQ4K
                    | rlx_ir::quant::QuantScheme::GgufQ5K
                    | rlx_ir::quant::QuantScheme::GgufQ6K
                    | rlx_ir::quant::QuantScheme::GgufIQ4XS
            ) {
                let kq_sk = kquant_sk_count(*m, *kdim, *n, *scheme);
                if kq_sk > 1
                    && (*n as u64 * kq_sk as u64) <= 524_288
                    && let Ok(scr) = kk.q8_split_scratch()
                {
                    let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                    write_u32_at(32, 1u32);
                    write_u32_at(36, kq_sk);
                    unsafe {
                        let p = constants_buf.contents() as *mut u8;
                        std::ptr::write(p.add(cb1) as *mut u64, *dst as u64);
                        std::ptr::write(p.add(cb1 + 8) as *mut u32, 1u32);
                        std::ptr::write(p.add(cb1 + 12) as *mut u32, *n);
                        std::ptr::write(p.add(cb1 + 16) as *mut u32, kq_sk);
                    }
                    let pipe = match scheme {
                        rlx_ir::quant::QuantScheme::GgufQ4K => kk.q4k_mm_f32_sg_tm1_sk.icb(),
                        rlx_ir::quant::QuantScheme::GgufQ5K => kk.q5k_mm_f32_sg_tm1_sk.icb(),
                        rlx_ir::quant::QuantScheme::GgufQ6K => kk.q6k_mm_f32_sg_tm1_sk.icb(),
                        _ => kk.iq4_xs_mm_f32_sg_tm1_sk.icb(),
                    };
                    cmd.set_compute_pipeline_state(pipe);
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(3, Some(scr), 0);
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(32));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                    cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(28));
                    cmd.set_kernel_buffer(7, Some(&**w_buf), 0);
                    cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(36));
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(8),
                            height: kq_sk as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                    c1.set_barrier();
                    c1.set_compute_pipeline_state(kk.q8_0_sk_reduce.icb());
                    c1.set_kernel_buffer(0, Some(&**arena), 0);
                    c1.set_kernel_buffer(1, Some(scr), 0);
                    c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                    c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                    c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
                    c1.set_kernel_buffer(5, Some(&**constants_buf), (cb1 + 16) as u64);
                    c1.concurrent_dispatch_threads(
                        MTLSize {
                            width: *n as u64,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256u64.min(*n as u64).max(1),
                            height: 1,
                            depth: 1,
                        },
                    );
                    resources.borrow_mut().push(scr);
                    return;
                }
                let (pipe, cols_per_tg) = match scheme {
                    rlx_ir::quant::QuantScheme::GgufQ4K => (kk.q4k_mv_f32_sg.icb(), 8u64),
                    rlx_ir::quant::QuantScheme::GgufQ5K => (kk.q5k_mv_f32_sg.icb(), 8u64),
                    rlx_ir::quant::QuantScheme::GgufQ6K => (kk.q6k_mv_f32_sg.icb(), 4u64),
                    _ => (kk.iq4_xs_mv_f32_sg.icb(), 4u64),
                };
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(20, Some(&**w_buf), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(28));
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(cols_per_tg),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                return;
            }
            let nr1 = matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ8_0)
                && rlx_ir::env::flag("RLX_Q8_NR1");
            let (pipe, tg, cols_per_tg) = match scheme {
                rlx_ir::quant::QuantScheme::GgufQ8_0 if nr1 => (
                    kk.q8_0_mv_f32_sg_nr1.icb(),
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                    4u64,
                ),
                rlx_ir::quant::QuantScheme::GgufQ8_0 => (
                    kk.q8_0_mv_f32_sg.icb(),
                    // Q8_0_NSG · 32 = 128: 2 columns per simdgroup, 4 simdgroups.
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                    8u64,
                ),
                rlx_ir::quant::QuantScheme::GgufBF16 => (
                    kk.bf16_mv_f32_sg.icb(),
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                    4u64,
                ),
                _ => (
                    kk.nvfp4_mv_f32.icb(),
                    MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                    8u64,
                ),
            };
            cmd.set_compute_pipeline_state(pipe);
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(28));
            cmd.set_kernel_buffer(6, Some(&**w_buf), 0);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*n as u64).div_ceil(cols_per_tg),
                    height: 1,
                    depth: 1,
                },
                tg,
            );
        }
        // Routed expert GEMV (`nvfp4_mv_routed_f32`); the slab stride is the
        // byte size of one expert's `[k, n]` matrix in its quantised layout.
        Thunk::DequantGroupedMatMulGguf {
            input,
            w_q,
            expert_idx,
            dst,
            m,
            k_dim,
            n,
            num_experts,
            scheme,
            scale,
        } => {
            let kk = crate::kernels::kernels();
            let (w_buf, w_raw) = icb_resolve_off(*w_q, arena, weight_buffer);
            let (s_buf, s_off) = match scale {
                Some(off) => icb_resolve_off(*off, arena, weight_buffer),
                None => (arena, 0),
            };
            let block = scheme.gguf_block_size() as u64;
            let bytes = scheme.gguf_block_bytes() as u64;
            let slab = (*k_dim as u64 * *n as u64 / block) * bytes;
            if crate::backend::encode::ops::moe_small_grouped_ok(
                *scheme,
                *m as usize,
                *k_dim as usize,
                *n as usize,
                *num_experts as usize,
            ) {
                let route = crate::backend::encode::ops::moe_route_buffer()
                    .expect("small grouped MoE GEMM: route buffer");
                let ([_, _, _, sorted_at], _) = crate::backend::encode::ops::moe_route_layout();
                let tile_at = crate::backend::encode::ops::moe_route_tile32_at();
                let put = |c: &crate::mtl::IndirectComputeCommandRef,
                           off: usize,
                           i: u64,
                           bytes8: &[u8]| {
                    unsafe {
                        let base = constants_buf.contents() as *mut u8;
                        std::ptr::copy_nonoverlapping(
                            bytes8.as_ptr(),
                            base.add(off + i as usize * 8),
                            bytes8.len(),
                        );
                    }
                    c.set_kernel_buffer(i, Some(&**constants_buf), (off + i as usize * 8) as u64);
                };
                let u32b = |v: u32| v.to_ne_bytes();
                let u64b = |v: u64| v.to_ne_bytes();
                let (c1, o1) = if skip_small_moe_route {
                    (cmd, cb_off)
                } else {
                    let (c0, o0) = (
                        icb.indirect_compute_command_at_index(cmd_idx as u64),
                        cb_off,
                    );
                    c0.set_compute_pipeline_state(kk.moe_small_route_u32.icb());
                    c0.set_kernel_buffer(0, Some(&**arena), 0);
                    c0.set_kernel_buffer(1, Some(route), 0);
                    put(c0, o0, 2, &u64b(*expert_idx as u64));
                    put(c0, o0, 3, &u32b(*m));
                    put(c0, o0, 4, &u32b(*num_experts));
                    put(c0, o0, 5, &u32b(sorted_at));
                    put(c0, o0, 6, &u32b(tile_at));
                    c0.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    let (c1, o1) = (
                        icb.indirect_compute_command_at_index((cmd_idx + 1) as u64),
                        cb_off + CONSTANTS_BYTES_PER_CMD,
                    );
                    c1.set_barrier();
                    (c1, o1)
                };
                let coalesced = crate::backend::encode::ops::moe_small_grouped_coalesced();
                let (pipe, cols_per_tg) = match scheme {
                    rlx_ir::quant::QuantScheme::GgufNVFP4 => {
                        (kk.nvfp4_mm_grouped_m8_f16.icb(), 32u64)
                    }
                    rlx_ir::quant::QuantScheme::GgufIQ4XS => {
                        if coalesced {
                            (kk.iq4_xs_mm_grouped_m8_sg.icb(), 16u64)
                        } else {
                            (kk.iq4_xs_mm_grouped_m8_f16.icb(), 32u64)
                        }
                    }
                    rlx_ir::quant::QuantScheme::GgufQ4K => {
                        if coalesced {
                            let cols_per_tg = if *k_dim <= 512 { 32u64 } else { 16u64 };
                            (kk.q4k_mm_grouped_m8_sg.icb(), cols_per_tg)
                        } else {
                            (kk.q4k_mm_grouped_m8_f16.icb(), 32u64)
                        }
                    }
                    _ => unreachable!("small grouped MoE GEMM scheme guard"),
                };
                c1.set_compute_pipeline_state(pipe);
                c1.set_kernel_buffer(0, Some(&**arena), 0);
                put(c1, o1, 1, &u64b(*input as u64));
                put(c1, o1, 2, &u64b(w_raw as u64));
                put(c1, o1, 3, &u64b(*dst as u64));
                put(c1, o1, 4, &u32b(*m));
                put(c1, o1, 5, &u32b(*k_dim));
                put(c1, o1, 6, &u32b(*n));
                put(c1, o1, 7, &u64b(slab));
                put(c1, o1, 8, &u32b(u32::from(scale.is_some())));
                put(c1, o1, 9, &u32b(*num_experts));
                c1.set_kernel_buffer(10, Some(&**w_buf), 0);
                c1.set_kernel_buffer(11, Some(route), 0);
                c1.set_kernel_buffer(12, Some(&**s_buf), 0);
                put(c1, o1, 13, &u64b(s_off as u64));
                put(c1, o1, 14, &u32b(sorted_at));
                put(c1, o1, 15, &u32b(tile_at));
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(cols_per_tg),
                        height: crate::backend::encode::ops::moe_small_max_tiles(
                            *m as usize,
                            *num_experts as usize,
                        ),
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                resources.borrow_mut().push(route);
                return;
            }
            if crate::backend::encode::ops::moe_grouped_gemm_ok(
                *scheme,
                *m as usize,
                *k_dim as usize,
                *n as usize,
                *num_experts as usize,
            ) {
                // THREE commands (count, scatter, gemm) with a barrier on each
                // after the first, all offsets `ulong` so nothing needs a 4 GiB
                // guard. The route buffer is a process-wide static the segment
                // must declare.
                let route = crate::backend::encode::ops::moe_route_buffer()
                    .expect("grouped MoE GEMM: route buffer");
                let ([counts_at, offsets_at, cursors_at, sorted_at], _) =
                    crate::backend::encode::ops::moe_route_layout();
                let put = |c: &crate::mtl::IndirectComputeCommandRef,
                           off: usize,
                           i: u64,
                           bytes8: &[u8]| {
                    // `bytes8` is 4 (u32) or 8 (u64) bytes, written at the
                    // index's own slot and bound over the same range.
                    unsafe {
                        let base = constants_buf.contents() as *mut u8;
                        std::ptr::copy_nonoverlapping(
                            bytes8.as_ptr(),
                            base.add(off + i as usize * 8),
                            bytes8.len(),
                        );
                    }
                    c.set_kernel_buffer(i, Some(&**constants_buf), (off + i as usize * 8) as u64);
                };
                let u32b = |v: u32| v.to_ne_bytes();
                let u64b = |v: u64| v.to_ne_bytes();
                let (c0, o0) = (
                    icb.indirect_compute_command_at_index(cmd_idx as u64),
                    cb_off,
                );
                c0.set_compute_pipeline_state(kk.moe_route_count_u32.icb());
                c0.set_kernel_buffer(0, Some(&**arena), 0);
                c0.set_kernel_buffer(1, Some(route), 0);
                put(c0, o0, 2, &u64b(*expert_idx as u64));
                put(c0, o0, 3, &u32b(*m));
                put(c0, o0, 4, &u32b(*num_experts));
                put(c0, o0, 5, &u32b(counts_at));
                put(c0, o0, 6, &u32b(offsets_at));
                put(c0, o0, 7, &u32b(cursors_at));
                put(
                    c0,
                    o0,
                    8,
                    &u32b(crate::backend::encode::ops::moe_route_tile32_at()),
                );
                c0.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                let (c1, o1) = (
                    icb.indirect_compute_command_at_index((cmd_idx + 1) as u64),
                    cb_off + CONSTANTS_BYTES_PER_CMD,
                );
                c1.set_barrier();
                c1.set_compute_pipeline_state(kk.moe_route_scatter_u32.icb());
                c1.set_kernel_buffer(0, Some(&**arena), 0);
                c1.set_kernel_buffer(1, Some(route), 0);
                put(c1, o1, 2, &u64b(*expert_idx as u64));
                put(c1, o1, 3, &u32b(*m));
                put(c1, o1, 4, &u32b(*num_experts));
                put(c1, o1, 5, &u32b(offsets_at));
                put(c1, o1, 6, &u32b(cursors_at));
                put(c1, o1, 7, &u32b(sorted_at));
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*m as u64).div_ceil(256),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                let (c2, o2) = (
                    icb.indirect_compute_command_at_index((cmd_idx + 2) as u64),
                    cb_off + 2 * CONSTANTS_BYTES_PER_CMD,
                );
                c2.set_barrier();
                if crate::backend::encode::ops::moe_steel() {
                    let pipe = match scheme {
                        rlx_ir::quant::QuantScheme::GgufQ8_0 => kk.q8_0_mm_grouped_steel_f16.icb(),
                        rlx_ir::quant::QuantScheme::GgufNVFP4 => {
                            kk.nvfp4_mm_grouped_steel_f16.icb()
                        }
                        rlx_ir::quant::QuantScheme::GgufIQ4XS => {
                            kk.iq4_xs_mm_grouped_steel_f16.icb()
                        }
                        _ => kk.q4k_mm_grouped_steel_f16.icb(),
                    };
                    c2.set_compute_pipeline_state(pipe);
                    c2.set_kernel_buffer(0, Some(&**arena), 0);
                    put(c2, o2, 1, &u64b(*input as u64));
                    put(c2, o2, 2, &u64b(w_raw as u64));
                    put(c2, o2, 3, &u64b(*dst as u64));
                    put(c2, o2, 4, &u32b(*m));
                    put(c2, o2, 5, &u32b(*k_dim));
                    put(c2, o2, 6, &u32b(*n));
                    put(c2, o2, 7, &u64b(slab));
                    put(c2, o2, 8, &u32b(u32::from(scale.is_some())));
                    put(c2, o2, 9, &u32b(*num_experts));
                    c2.set_kernel_buffer(10, Some(&**w_buf), 0);
                    c2.set_kernel_buffer(11, Some(route), 0);
                    c2.set_kernel_buffer(12, Some(&**s_buf), 0);
                    put(c2, o2, 13, &u64b(s_off as u64));
                    put(
                        c2,
                        o2,
                        14,
                        &u32b(crate::backend::encode::ops::moe_route_tile32_at()),
                    );
                    put(c2, o2, 15, &u32b(offsets_at));
                    put(c2, o2, 16, &u32b(cursors_at));
                    put(c2, o2, 17, &u32b(sorted_at));
                    put(c2, o2, 18, &u32b(1));
                    put(c2, o2, 19, &u32b(0));
                    c2.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(64),
                            height: (*m as u64).div_ceil(32) + *num_experts as u64 + 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                } else if matches!(
                    scheme,
                    rlx_ir::quant::QuantScheme::GgufIQ4XS | rlx_ir::quant::QuantScheme::GgufQ4K
                ) {
                    let pipe = match scheme {
                        rlx_ir::quant::QuantScheme::GgufIQ4XS => kk.iq4_xs_mm_grouped_f32_sg.icb(),
                        _ => kk.q4k_mm_grouped_f32_sg.icb(),
                    };
                    c2.set_compute_pipeline_state(pipe);
                    c2.set_kernel_buffer(0, Some(&**arena), 0);
                    put(c2, o2, 1, &u64b(*input as u64));
                    put(c2, o2, 2, &u64b(w_raw as u64));
                    put(c2, o2, 3, &u64b(*dst as u64));
                    put(c2, o2, 4, &u32b(*m));
                    put(c2, o2, 5, &u32b(*k_dim));
                    put(c2, o2, 6, &u32b(*n));
                    put(c2, o2, 7, &u64b(slab));
                    put(c2, o2, 8, &u32b(*num_experts));
                    c2.set_kernel_buffer(9, Some(&**w_buf), 0);
                    c2.set_kernel_buffer(10, Some(route), 0);
                    put(c2, o2, 11, &u32b(counts_at));
                    put(c2, o2, 12, &u32b(offsets_at));
                    put(c2, o2, 13, &u32b(cursors_at));
                    put(c2, o2, 14, &u32b(sorted_at));
                    c2.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(64),
                            height: (*m as u64).div_ceil(64) + *num_experts as u64 + 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                } else {
                    let f16 = crate::backend::encode::ops::f16_mma();
                    let pipe = match scheme {
                        rlx_ir::quant::QuantScheme::GgufQ8_0 => {
                            if f16 {
                                kk.q8_0_mm_grouped_f16_sg.icb()
                            } else {
                                kk.q8_0_mm_grouped_f32_sg.icb()
                            }
                        }
                        _ => {
                            if f16 {
                                kk.nvfp4_mm_grouped_f16_sg.icb()
                            } else {
                                kk.nvfp4_mm_grouped_f32_sg.icb()
                            }
                        }
                    };
                    c2.set_compute_pipeline_state(pipe);
                    c2.set_kernel_buffer(0, Some(&**arena), 0);
                    put(c2, o2, 1, &u64b(*input as u64));
                    put(c2, o2, 2, &u64b(w_raw as u64));
                    put(c2, o2, 3, &u64b(*dst as u64));
                    put(c2, o2, 4, &u32b(*m));
                    put(c2, o2, 5, &u32b(*k_dim));
                    put(c2, o2, 6, &u32b(*n));
                    put(c2, o2, 7, &u64b(slab));
                    put(c2, o2, 8, &u32b(u32::from(scale.is_some())));
                    put(c2, o2, 9, &u32b(*num_experts));
                    c2.set_kernel_buffer(10, Some(&**w_buf), 0);
                    c2.set_kernel_buffer(11, Some(route), 0);
                    c2.set_kernel_buffer(12, Some(&**s_buf), 0);
                    put(c2, o2, 13, &u64b(s_off as u64));
                    put(
                        c2,
                        o2,
                        14,
                        &u32b(crate::backend::encode::ops::moe_route_tile32_at()),
                    );
                    put(c2, o2, 15, &u32b(offsets_at));
                    put(c2, o2, 16, &u32b(cursors_at));
                    put(c2, o2, 17, &u32b(sorted_at));
                    c2.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(64),
                            height: (*m as u64).div_ceil(32) + *num_experts as u64 + 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                }
                resources.borrow_mut().push(route);
                return;
            }
            write_u64_at(0, *input as u64);
            write_u64_at(8, w_raw as u64);
            write_u64_at(16, *dst as u64);
            write_u64_at(24, *expert_idx as u64);
            write_u64_at(32, slab);
            write_u32_at(40, *k_dim);
            write_u32_at(44, *n);
            write_u32_at(48, *num_experts);
            // Per-expert outer scale: `ulong` offset at 56, flag at 64 (the
            // routed kernel's buffers 10/11/12).
            write_u64_at(56, s_off as u64);
            write_u32_at(64, u32::from(scale.is_some()));
            // The routed kernels differ by scheme: Q8_0 is NR0=2 at 4
            // simdgroups (8 columns per threadgroup). NVFP4 has the plain GEMV
            // (NR0=4, 16 columns per threadgroup) and the opt-in coalesced
            // variant (NR0=2, 8 columns, row count at buffer 13).
            //
            // The BINNED verify kernel is deliberately not recorded here: a
            // segment holds one command per thunk and binning needs its prelude
            // first. That is a scheduling choice, not a numerical one — the
            // binned, coalesced and plain kernels all accumulate each
            // (row, out_col) over the same lane walk with the same eight-FMA
            // chain and the same 32-lane `simd_sum`, so the two paths are
            // bit-identical (pinned by `icb_nvfp4_routed_matches_cpu_on_both_paths`,
            // which runs binned per-op against the plain ICB command).
            let coalesced = crate::backend::encode::ops::nvfp4_routed_coalesced(*m as usize);
            let worklist = matches!(scheme, rlx_ir::quant::QuantScheme::GgufNVFP4)
                && crate::backend::encode::ops::nvfp4_routed_worklist(*m as usize);
            if worklist {
                // TWO commands: the one-threadgroup prelude into the worklist
                // table, then the GEMV that reads it (fenced, own constants
                // slice). The table is a process-wide private buffer the
                // segment must declare.
                let wl = kk.nvfp4_worklist_buffer();
                let put_u64 = |at: usize, v: u64| unsafe {
                    let base = constants_buf.contents() as *mut u8;
                    std::ptr::write_unaligned(base.add(at) as *mut u64, v);
                };
                let put_u32 = |at: usize, v: u32| unsafe {
                    let base = constants_buf.contents() as *mut u8;
                    std::ptr::write_unaligned(base.add(at) as *mut u32, v);
                };
                let c0 = icb.indirect_compute_command_at_index(cmd_idx as u64);
                let c1 = icb.indirect_compute_command_at_index(cmd_idx as u64 + 1);
                let cb1 = cb_off + crate::icb::CONSTANTS_BYTES_PER_CMD;
                c0.set_compute_pipeline_state(kk.nvfp4_build_worklist_u32.icb());
                c0.set_kernel_buffer(0, Some(&**arena), *expert_idx as u64);
                c0.set_kernel_buffer(1, Some(wl), crate::kernels::NVFP4_WORKLIST_ITEMS as u64);
                c0.set_kernel_buffer(2, Some(wl), 0);
                put_u32(cb_off + 12, *m);
                put_u32(cb_off + 16, *num_experts);
                c0.set_kernel_buffer(3, Some(&**constants_buf), (cb_off + 12) as u64);
                c0.set_kernel_buffer(4, Some(&**constants_buf), (cb_off + 16) as u64);
                c0.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );

                c1.set_barrier();
                c1.set_compute_pipeline_state(kk.nvfp4_mm_routed_f32_worklist.icb());
                c1.set_kernel_buffer(0, Some(&**arena), 0);
                put_u64(cb1, *input as u64);
                put_u64(cb1 + 8, w_raw as u64);
                put_u64(cb1 + 16, *dst as u64);
                put_u32(cb1 + 24, *k_dim);
                put_u32(cb1 + 28, *n);
                for (idx, off) in [(1u64, 0usize), (2, 8), (3, 16), (4, 24), (5, 28)] {
                    c1.set_kernel_buffer(idx, Some(&**constants_buf), (cb1 + off) as u64);
                }
                c1.set_kernel_buffer(6, Some(&**w_buf), 0);
                c1.set_kernel_buffer(7, Some(wl), crate::kernels::NVFP4_WORKLIST_ITEMS as u64);
                c1.set_kernel_buffer(8, Some(wl), 0);
                put_u64(cb1 + 32, slab);
                put_u64(cb1 + 40, s_off as u64);
                put_u32(cb1 + 48, u32::from(scale.is_some()));
                c1.set_kernel_buffer(9, Some(&**constants_buf), (cb1 + 32) as u64);
                c1.set_kernel_buffer(10, Some(&**s_buf), 0);
                c1.set_kernel_buffer(11, Some(&**constants_buf), (cb1 + 40) as u64);
                c1.set_kernel_buffer(12, Some(&**constants_buf), (cb1 + 48) as u64);
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(16),
                        height: *m as u64,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                resources.borrow_mut().push(wl);
                return;
            }
            if matches!(
                scheme,
                rlx_ir::quant::QuantScheme::GgufQ5K
                    | rlx_ir::quant::QuantScheme::GgufQ4K
                    | rlx_ir::quant::QuantScheme::GgufIQ4XS
            ) {
                let pipe = match scheme {
                    rlx_ir::quant::QuantScheme::GgufIQ4XS => kk.iq4_xs_mv_routed_f32.icb(),
                    rlx_ir::quant::QuantScheme::GgufQ4K => kk.q4k_mv_routed_f32_sg.icb(),
                    _ => kk.q5k_mv_routed_f32_sg.icb(),
                };
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(40));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(44));
                cmd.set_kernel_buffer(6, Some(&**w_buf), 0);
                cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(24));
                cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(32));
                cmd.set_kernel_buffer(9, Some(&**constants_buf), cb_at(48));
                let cols_per_tg: u64 = if matches!(scheme, rlx_ir::quant::QuantScheme::GgufIQ4XS) {
                    4
                } else {
                    8
                };
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(cols_per_tg),
                        height: *m as u64,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                return;
            }
            let (pipe, cols_per_tg, needs_rows) = match scheme {
                rlx_ir::quant::QuantScheme::GgufQ8_0 => (kk.q8_0_mv_routed_f32.icb(), 8u64, false),
                rlx_ir::quant::QuantScheme::GgufNVFP4 => {
                    if coalesced {
                        (kk.nvfp4_mm_routed_f32_coalesced.icb(), 8u64, true)
                    } else {
                        (kk.nvfp4_mv_routed_f32.icb(), 16u64, false)
                    }
                }
                other => panic!("rlx-metal: routed GEMV {other:?} has no ICB pipeline"),
            };
            if needs_rows {
                write_u32_at(68, *m);
            }
            cmd.set_compute_pipeline_state(pipe);
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(40));
            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(44));
            cmd.set_kernel_buffer(6, Some(&**w_buf), 0);
            cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(24));
            cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(32));
            cmd.set_kernel_buffer(9, Some(&**constants_buf), cb_at(48));
            cmd.set_kernel_buffer(10, Some(&**s_buf), 0);
            cmd.set_kernel_buffer(11, Some(&**constants_buf), cb_at(56));
            cmd.set_kernel_buffer(12, Some(&**constants_buf), cb_at(64));
            if needs_rows {
                cmd.set_kernel_buffer(13, Some(&**constants_buf), cb_at(68));
            }
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*n as u64).div_ceil(cols_per_tg),
                    height: *m as u64,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::MoeGateUpSwiGluGguf {
            input,
            w_gate,
            w_up,
            expert_idx,
            dst,
            m,
            k_dim,
            n,
            num_experts,
            scheme,
            scale_gate,
            scale_up,
        } => {
            let kk = crate::kernels::kernels();
            let (w_buf, w_gate_raw) = icb_resolve_off(*w_gate, arena, weight_buffer);
            let (_, w_up_raw) = icb_resolve_off(*w_up, arena, weight_buffer);
            let (sg_buf, sg_off) = match scale_gate {
                Some(off) => icb_resolve_off(*off, arena, weight_buffer),
                None => (arena, 0),
            };
            let (su_buf, su_off) = match scale_up {
                Some(off) => icb_resolve_off(*off, arena, weight_buffer),
                None => (arena, 0),
            };
            let route = crate::backend::encode::ops::moe_route_buffer()
                .expect("MoE gate+up SwiGLU: route buffer");
            let ([_, _, _, sorted_at], _) = crate::backend::encode::ops::moe_route_layout();
            let tile_at = crate::backend::encode::ops::moe_route_tile32_at();
            let (c1, o1) = if skip_small_moe_route {
                (cmd, cb_off)
            } else {
                let put = |c: &crate::mtl::IndirectComputeCommandRef,
                           off: usize,
                           i: u64,
                           bytes8: &[u8]| {
                    unsafe {
                        let base = constants_buf.contents() as *mut u8;
                        std::ptr::copy_nonoverlapping(
                            bytes8.as_ptr(),
                            base.add(off + i as usize * 8),
                            bytes8.len(),
                        );
                    }
                    c.set_kernel_buffer(i, Some(&**constants_buf), (off + i as usize * 8) as u64);
                };
                let (c0, o0) = (
                    icb.indirect_compute_command_at_index(cmd_idx as u64),
                    cb_off,
                );
                c0.set_compute_pipeline_state(kk.moe_small_route_u32.icb());
                c0.set_kernel_buffer(0, Some(&**arena), 0);
                c0.set_kernel_buffer(1, Some(route), 0);
                put(c0, o0, 2, &(*expert_idx as u64).to_ne_bytes());
                put(c0, o0, 3, &m.to_ne_bytes());
                put(c0, o0, 4, &num_experts.to_ne_bytes());
                put(c0, o0, 5, &sorted_at.to_ne_bytes());
                put(c0, o0, 6, &tile_at.to_ne_bytes());
                c0.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                let (c1, o1) = (
                    icb.indirect_compute_command_at_index((cmd_idx + 1) as u64),
                    cb_off + CONSTANTS_BYTES_PER_CMD,
                );
                c1.set_barrier();
                (c1, o1)
            };
            let block = scheme.gguf_block_size() as u64;
            let bytes = scheme.gguf_block_bytes() as u64;
            let slab_bytes = (*k_dim as u64 * *n as u64 / block) * bytes;
            let args = crate::backend::encode::ops::Iq4XsGateUpArgs {
                x_off: *input as u64,
                w_gate_off: w_gate_raw as u64,
                w_up_off: w_up_raw as u64,
                dst_off: *dst as u64,
                slab_bytes,
                scale_g_off: sg_off as u64,
                scale_u_off: su_off as u64,
                m_dim: *m,
                k_dim: *k_dim,
                n_dim: *n,
                num_experts: *num_experts,
                has_scale_g: u32::from(scale_gate.is_some()),
                has_scale_u: u32::from(scale_up.is_some()),
                sorted_at,
                tile_at,
            };
            unsafe {
                let base = constants_buf.contents() as *mut u8;
                std::ptr::write(
                    base.add(o1) as *mut crate::backend::encode::ops::Iq4XsGateUpArgs,
                    args,
                );
            }
            let use_2col = *m > 128;
            let (pipe, cols_per_tg) = if use_2col {
                (kk.iq4_xs_mm_grouped_gate_up_swiglu_m8_sg_2col.icb(), 8u64)
            } else {
                (kk.iq4_xs_mm_grouped_gate_up_swiglu_m8_sg.icb(), 4u64)
            };
            c1.set_compute_pipeline_state(pipe);
            c1.set_kernel_buffer(0, Some(&**arena), 0);
            c1.set_kernel_buffer(1, Some(&**constants_buf), o1 as u64);
            c1.set_kernel_buffer(2, Some(&**w_buf), 0);
            c1.set_kernel_buffer(3, Some(route), 0);
            c1.set_kernel_buffer(4, Some(&**sg_buf), 0);
            c1.set_kernel_buffer(5, Some(&**su_buf), 0);
            c1.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*n as u64).div_ceil(cols_per_tg),
                    height: crate::backend::encode::ops::moe_small_max_tiles(
                        *m as usize,
                        *num_experts as usize,
                    ),
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            resources.borrow_mut().push(route);
        }
        Thunk::MoeGateUpSwiGluSteelGguf {
            input,
            w_gate,
            w_up,
            expert_idx,
            dst,
            m,
            k_dim,
            n,
            num_experts,
            direct_topk,
            dst_f16,
            scheme,
        } => {
            let kk = crate::kernels::kernels();
            let (pipe, use_bm16, tile_m) =
                crate::backend::encode::ops::moe_gate_up_swiglu_steel_pipe(
                    kk,
                    *m as usize,
                    *num_experts as usize,
                );
            let (w_buf, w_gate_raw) = icb_resolve_off(*w_gate, arena, weight_buffer);
            let (_, w_up_raw) = icb_resolve_off(*w_up, arena, weight_buffer);
            let block = scheme.gguf_block_size() as u64;
            let bytes = scheme.gguf_block_bytes() as u64;
            let slab = (*k_dim as u64 * *n as u64 / block) * bytes;
            let route = crate::backend::encode::ops::moe_route_buffer()
                .expect("grouped MoE gate+up steel: route buffer");
            let ([counts_at, offsets_at, cursors_at, sorted_at], _) =
                crate::backend::encode::ops::moe_route_layout();
            let tile_at = crate::backend::encode::ops::moe_route_tile32_at();
            let put =
                |c: &crate::mtl::IndirectComputeCommandRef, off: usize, i: u64, bytes8: &[u8]| {
                    unsafe {
                        let base = constants_buf.contents() as *mut u8;
                        std::ptr::copy_nonoverlapping(
                            bytes8.as_ptr(),
                            base.add(off + i as usize * 8),
                            bytes8.len(),
                        );
                    }
                    c.set_kernel_buffer(i, Some(&**constants_buf), (off + i as usize * 8) as u64);
                };
            let u32b = |v: u32| v.to_ne_bytes();
            let u64b = |v: u64| v.to_ne_bytes();
            let count_pipe = if use_bm16 {
                kk.moe_route_count_bm16_u32.icb()
            } else {
                kk.moe_route_count_u32.icb()
            };
            let (c0, o0) = (
                icb.indirect_compute_command_at_index(cmd_idx as u64),
                cb_off,
            );
            c0.set_compute_pipeline_state(count_pipe);
            c0.set_kernel_buffer(0, Some(&**arena), 0);
            c0.set_kernel_buffer(1, Some(route), 0);
            put(c0, o0, 2, &u64b(*expert_idx as u64));
            put(c0, o0, 3, &u32b(*m));
            put(c0, o0, 4, &u32b(*num_experts));
            put(c0, o0, 5, &u32b(counts_at));
            put(c0, o0, 6, &u32b(offsets_at));
            put(c0, o0, 7, &u32b(cursors_at));
            put(c0, o0, 8, &u32b(tile_at));
            c0.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            let (c1, o1) = (
                icb.indirect_compute_command_at_index((cmd_idx + 1) as u64),
                cb_off + CONSTANTS_BYTES_PER_CMD,
            );
            c1.set_barrier();
            c1.set_compute_pipeline_state(kk.moe_route_scatter_u32.icb());
            c1.set_kernel_buffer(0, Some(&**arena), 0);
            c1.set_kernel_buffer(1, Some(route), 0);
            put(c1, o1, 2, &u64b(*expert_idx as u64));
            put(c1, o1, 3, &u32b(*m));
            put(c1, o1, 4, &u32b(*num_experts));
            put(c1, o1, 5, &u32b(offsets_at));
            put(c1, o1, 6, &u32b(cursors_at));
            put(c1, o1, 7, &u32b(sorted_at));
            c1.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*m as u64).div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            let (c2, o2) = (
                icb.indirect_compute_command_at_index((cmd_idx + 2) as u64),
                cb_off + 2 * CONSTANTS_BYTES_PER_CMD,
            );
            c2.set_barrier();
            c2.set_compute_pipeline_state(pipe.icb());
            c2.set_kernel_buffer(0, Some(&**arena), 0);
            put(c2, o2, 1, &u64b(*input as u64));
            put(c2, o2, 2, &u64b(w_gate_raw as u64));
            put(c2, o2, 3, &u64b(w_up_raw as u64));
            put(c2, o2, 4, &u64b(*dst as u64));
            put(c2, o2, 5, &u32b(*m));
            put(c2, o2, 6, &u32b(*k_dim));
            put(c2, o2, 7, &u32b(*n));
            put(c2, o2, 8, &u64b(slab));
            put(c2, o2, 9, &u32b(*num_experts));
            c2.set_kernel_buffer(10, Some(&**w_buf), 0);
            c2.set_kernel_buffer(11, Some(route), 0);
            put(c2, o2, 12, &u32b(tile_at));
            put(c2, o2, 13, &u32b(offsets_at));
            put(c2, o2, 14, &u32b(sorted_at));
            put(c2, o2, 15, &u32b(*direct_topk));
            put(c2, o2, 16, &u32b(u32::from(*dst_f16)));
            c2.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*n as u64).div_ceil(32),
                    height: (*m as u64).div_ceil(tile_m) + *num_experts as u64 + 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            resources.borrow_mut().push(route);
        }
        Thunk::MoeW13SwiGluGguf {
            input,
            w_q,
            expert_idx,
            gc,
            uc,
            dst,
            m,
            k_dim,
            inter,
            num_experts,
            direct_topk,
            scheme,
            scale,
        } => {
            let kk = crate::kernels::kernels();
            let (w_buf, w_raw) = icb_resolve_off(*w_q, arena, weight_buffer);
            let (s_buf, s_off) = match scale {
                Some(off) => icb_resolve_off(*off, arena, weight_buffer),
                None => (arena, 0),
            };
            let block = scheme.gguf_block_size() as u64;
            let bytes = scheme.gguf_block_bytes() as u64;
            let slab = (*k_dim as u64 * (*inter as u64 * 2) / block) * bytes;
            let route = crate::backend::encode::ops::moe_route_buffer()
                .expect("grouped MoE w13+SwiGLU: route buffer");
            let ([counts_at, offsets_at, cursors_at, sorted_at], _) =
                crate::backend::encode::ops::moe_route_layout();
            let put =
                |c: &crate::mtl::IndirectComputeCommandRef, off: usize, i: u64, bytes8: &[u8]| {
                    unsafe {
                        let base = constants_buf.contents() as *mut u8;
                        std::ptr::copy_nonoverlapping(
                            bytes8.as_ptr(),
                            base.add(off + i as usize * 8),
                            bytes8.len(),
                        );
                    }
                    c.set_kernel_buffer(i, Some(&**constants_buf), (off + i as usize * 8) as u64);
                };
            let u32b = |v: u32| v.to_ne_bytes();
            let u64b = |v: u64| v.to_ne_bytes();
            let (c0, o0) = (
                icb.indirect_compute_command_at_index(cmd_idx as u64),
                cb_off,
            );
            c0.set_compute_pipeline_state(kk.moe_route_count_u32.icb());
            c0.set_kernel_buffer(0, Some(&**arena), 0);
            c0.set_kernel_buffer(1, Some(route), 0);
            put(c0, o0, 2, &u64b(*expert_idx as u64));
            put(c0, o0, 3, &u32b(*m));
            put(c0, o0, 4, &u32b(*num_experts));
            put(c0, o0, 5, &u32b(counts_at));
            put(c0, o0, 6, &u32b(offsets_at));
            put(c0, o0, 7, &u32b(cursors_at));
            put(
                c0,
                o0,
                8,
                &u32b(crate::backend::encode::ops::moe_route_tile32_at()),
            );
            c0.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            let (c1, o1) = (
                icb.indirect_compute_command_at_index((cmd_idx + 1) as u64),
                cb_off + CONSTANTS_BYTES_PER_CMD,
            );
            c1.set_barrier();
            c1.set_compute_pipeline_state(kk.moe_route_scatter_u32.icb());
            c1.set_kernel_buffer(0, Some(&**arena), 0);
            c1.set_kernel_buffer(1, Some(route), 0);
            put(c1, o1, 2, &u64b(*expert_idx as u64));
            put(c1, o1, 3, &u32b(*m));
            put(c1, o1, 4, &u32b(*num_experts));
            put(c1, o1, 5, &u32b(offsets_at));
            put(c1, o1, 6, &u32b(cursors_at));
            put(c1, o1, 7, &u32b(sorted_at));
            c1.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*m as u64).div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            let (c2, o2) = (
                icb.indirect_compute_command_at_index((cmd_idx + 2) as u64),
                cb_off + 2 * CONSTANTS_BYTES_PER_CMD,
            );
            c2.set_barrier();
            let pipe = match scheme {
                rlx_ir::quant::QuantScheme::GgufQ8_0 => kk.q8_0_w13_swiglu_grouped_steel_f16.icb(),
                _ => kk.nvfp4_w13_swiglu_grouped_steel_f16.icb(),
            };
            c2.set_compute_pipeline_state(pipe);
            c2.set_kernel_buffer(0, Some(&**arena), 0);
            put(c2, o2, 1, &u64b(*input as u64));
            put(c2, o2, 2, &u64b(w_raw as u64));
            put(c2, o2, 3, &u64b(*dst as u64));
            put(c2, o2, 4, &u32b(*m));
            put(c2, o2, 5, &u32b(*k_dim));
            put(c2, o2, 6, &u32b(*inter));
            put(c2, o2, 7, &u64b(slab));
            put(c2, o2, 8, &u32b(u32::from(scale.is_some())));
            put(c2, o2, 9, &u32b(*num_experts));
            c2.set_kernel_buffer(10, Some(&**w_buf), 0);
            c2.set_kernel_buffer(11, Some(route), 0);
            c2.set_kernel_buffer(12, Some(&**s_buf), 0);
            put(c2, o2, 13, &u64b(s_off as u64));
            put(c2, o2, 14, &u32b(offsets_at));
            put(c2, o2, 15, &u32b(sorted_at));
            put(c2, o2, 16, &u32b(*direct_topk));
            put(c2, o2, 17, &u64b(*gc as u64));
            put(c2, o2, 18, &u64b(*uc as u64));
            put(
                c2,
                o2,
                19,
                &u32b(crate::backend::encode::ops::moe_route_tile32_at()),
            );
            c2.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*inter as u64).div_ceil(32),
                    height: (*m as u64).div_ceil(32) + *num_experts as u64 + 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            resources.borrow_mut().push(route);
        }
        Thunk::MoeSteelGroupedGguf {
            input,
            w_q,
            expert_idx,
            dst,
            m,
            k_dim,
            n,
            num_experts,
            direct_topk,
            x_is_f16,
            skip_plan,
            bm16,
            scheme,
            scale,
        } => {
            let kk = crate::kernels::kernels();
            let (pipe, use_bm16, tile_m, tile_n) =
                crate::backend::encode::ops::moe_steel_grouped_pipe(
                    kk,
                    *scheme,
                    *bm16,
                    *m as usize,
                    *num_experts as usize,
                );
            let (w_buf, w_raw) = icb_resolve_off(*w_q, arena, weight_buffer);
            let (s_buf, s_off) = match scale {
                Some(off) => icb_resolve_off(*off, arena, weight_buffer),
                None => (arena, 0),
            };
            let block = scheme.gguf_block_size() as u64;
            let bytes = scheme.gguf_block_bytes() as u64;
            let slab = (*k_dim as u64 * *n as u64 / block) * bytes;
            let route = crate::backend::encode::ops::moe_route_buffer()
                .expect("grouped MoE steel: route buffer");
            let ([counts_at, offsets_at, cursors_at, sorted_at], _) =
                crate::backend::encode::ops::moe_route_layout();
            let put =
                |c: &crate::mtl::IndirectComputeCommandRef, off: usize, i: u64, bytes8: &[u8]| {
                    unsafe {
                        let base = constants_buf.contents() as *mut u8;
                        std::ptr::copy_nonoverlapping(
                            bytes8.as_ptr(),
                            base.add(off + i as usize * 8),
                            bytes8.len(),
                        );
                    }
                    c.set_kernel_buffer(i, Some(&**constants_buf), (off + i as usize * 8) as u64);
                };
            let u32b = |v: u32| v.to_ne_bytes();
            let u64b = |v: u64| v.to_ne_bytes();
            let count_pipe = if use_bm16 {
                kk.moe_route_count_bm16_u32.icb()
            } else {
                kk.moe_route_count_u32.icb()
            };
            let (cg, og) = if *skip_plan {
                (cmd, cb_off)
            } else {
                let (c0, o0) = (
                    icb.indirect_compute_command_at_index(cmd_idx as u64),
                    cb_off,
                );
                c0.set_compute_pipeline_state(count_pipe);
                c0.set_kernel_buffer(0, Some(&**arena), 0);
                c0.set_kernel_buffer(1, Some(route), 0);
                put(c0, o0, 2, &u64b(*expert_idx as u64));
                put(c0, o0, 3, &u32b(*m));
                put(c0, o0, 4, &u32b(*num_experts));
                put(c0, o0, 5, &u32b(counts_at));
                put(c0, o0, 6, &u32b(offsets_at));
                put(c0, o0, 7, &u32b(cursors_at));
                put(
                    c0,
                    o0,
                    8,
                    &u32b(crate::backend::encode::ops::moe_route_tile32_at()),
                );
                c0.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                let (c1, o1) = (
                    icb.indirect_compute_command_at_index((cmd_idx + 1) as u64),
                    cb_off + CONSTANTS_BYTES_PER_CMD,
                );
                c1.set_barrier();
                c1.set_compute_pipeline_state(kk.moe_route_scatter_u32.icb());
                c1.set_kernel_buffer(0, Some(&**arena), 0);
                c1.set_kernel_buffer(1, Some(route), 0);
                put(c1, o1, 2, &u64b(*expert_idx as u64));
                put(c1, o1, 3, &u32b(*m));
                put(c1, o1, 4, &u32b(*num_experts));
                put(c1, o1, 5, &u32b(offsets_at));
                put(c1, o1, 6, &u32b(cursors_at));
                put(c1, o1, 7, &u32b(sorted_at));
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*m as u64).div_ceil(256),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                let (c2, o2) = (
                    icb.indirect_compute_command_at_index((cmd_idx + 2) as u64),
                    cb_off + 2 * CONSTANTS_BYTES_PER_CMD,
                );
                c2.set_barrier();
                (c2, o2)
            };
            cg.set_compute_pipeline_state(pipe.icb());
            cg.set_kernel_buffer(0, Some(&**arena), 0);
            put(cg, og, 1, &u64b(*input as u64));
            put(cg, og, 2, &u64b(w_raw as u64));
            put(cg, og, 3, &u64b(*dst as u64));
            put(cg, og, 4, &u32b(*m));
            put(cg, og, 5, &u32b(*k_dim));
            put(cg, og, 6, &u32b(*n));
            put(cg, og, 7, &u64b(slab));
            put(cg, og, 8, &u32b(u32::from(scale.is_some())));
            put(cg, og, 9, &u32b(*num_experts));
            cg.set_kernel_buffer(10, Some(&**w_buf), 0);
            cg.set_kernel_buffer(11, Some(route), 0);
            cg.set_kernel_buffer(12, Some(&**s_buf), 0);
            put(cg, og, 13, &u64b(s_off as u64));
            put(
                cg,
                og,
                14,
                &u32b(crate::backend::encode::ops::moe_route_tile32_at()),
            );
            put(cg, og, 15, &u32b(offsets_at));
            put(cg, og, 16, &u32b(cursors_at));
            put(cg, og, 17, &u32b(sorted_at));
            put(cg, og, 18, &u32b(*direct_topk));
            put(cg, og, 19, &u32b(u32::from(*x_is_f16)));
            cg.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*n as u64).div_ceil(tile_n),
                    height: (*m as u64).div_ceil(tile_m) + *num_experts as u64 + 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            resources.borrow_mut().push(route);
        }
        // One-row GEMM. An indirect command's `setKernelBuffer:offset:atIndex:`
        // truncates an offset at 4 GiB, and the weight buffer of a large model
        // is well past that, so this dispatches the `_off` kernels: all three
        // buffers at offset 0, the byte offsets as `ulong` constants (the same
        // contract the dequant GEMVs use).
        Thunk::Sgemm {
            a,
            b,
            c,
            m,
            k: kk_dim,
            n,
            dt,
            b_f16,
            b_bf16,
            a_f16,
            ta,
            tb,
        } => {
            let kernels = crate::kernels::kernels();
            let (a_buf, a_off) = icb_resolve_off_full(
                *a,
                arena,
                weight_buffer,
                shared_input_buffer,
                bf16_shadow_buffer,
            );
            let (b_buf, b_off) = icb_resolve_off_full(
                *b,
                arena,
                weight_buffer,
                shared_input_buffer,
                bf16_shadow_buffer,
            );
            let (c_buf, c_off) = icb_resolve_off_full(
                *c,
                arena,
                weight_buffer,
                shared_input_buffer,
                bf16_shadow_buffer,
            );
            let f32w_f16_slot = if !*b_f16
                && !*b_bf16
                && !*a_f16
                && !*ta
                && !*tb
                && matches!(dt, crate::thunk::HalfFlag::F32)
                && (2..=16).contains(m)
                && (*kk_dim as usize).is_multiple_of(32)
                && *n >= 32
                && rlx_ir::env::var("RLX_METAL_F16W_MMA").as_deref() != Some("0")
                && rlx_ir::env::var("RLX_METAL_F32W_F16_SLAB").as_deref() != Some("0")
            {
                f32w_f16_slab.and_then(|(slab_buf, slots)| {
                    slots
                        .get(&(*b, *kk_dim, *n))
                        .map(|&slot_off| (slab_buf, slot_off))
                })
            } else {
                None
            };
            let (eff_b_f16, eff_b_buf, eff_b_off, slab_static_opt): (
                bool,
                &Buffer,
                usize,
                Option<&'static Buffer>,
            ) = if let Some((slab_buf, slot_off)) = f32w_f16_slot {
                let s: &'static Buffer = unsafe { &*((&**slab_buf) as *const Buffer) };
                (true, &**slab_buf, slot_off as usize, Some(s))
            } else {
                (*b_f16, b_buf, b_off, None)
            };
            write_u64_at(0, a_off as u64);
            write_u64_at(8, eff_b_off as u64);
            write_u64_at(16, c_off as u64);
            write_u32_at(24, *kk_dim);
            write_u32_at(28, *n);
            if (eff_b_f16 || *b_bf16)
                && (2..=16).contains(m)
                && (*kk_dim as usize).is_multiple_of(32)
                && *n >= 32
                && (eff_b_f16 || (*n as usize).is_multiple_of(32))
                && rlx_ir::env::var("RLX_METAL_F16W_MMA").as_deref() != Some("0")
            {
                write_u32_at(32, *m);
                if eff_b_f16 && *m <= 16 {
                    let sk = crate::blas::f16w_mma_sk_count(*m as usize, *kk_dim as usize, *n as usize);
                    if sk > 1
                        && (*m as u64 * *n as u64 * sk as u64) <= 524_288
                        && let Ok(scr) = kernels.q8_split_scratch()
                    {
                        let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                        write_u32_at(36, sk);
                        unsafe {
                            let p = constants_buf.contents() as *mut u8;
                            std::ptr::write(p.add(cb1) as *mut u64, c_off as u64);
                            std::ptr::write(p.add(cb1 + 8) as *mut u32, *m);
                            std::ptr::write(p.add(cb1 + 12) as *mut u32, *n);
                            std::ptr::write(p.add(cb1 + 16) as *mut u32, sk);
                        }
                        let sk_pipe = if *m <= 8 {
                            kernels.sgemm_f16w_mma_m8_sk_off.icb()
                        } else {
                            kernels.sgemm_f16w_mma_m16_sk_off.icb()
                        };
                        cmd.set_compute_pipeline_state(sk_pipe);
                        cmd.set_kernel_buffer(0, Some(&**arena), 0);
                        cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                        cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                        cmd.set_kernel_buffer(3, Some(scr), 0);
                        cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(32));
                        cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                        cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(28));
                        cmd.set_kernel_buffer(7, Some(eff_b_buf), 0);
                        cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(36));
                        cmd.concurrent_dispatch_threadgroups(
                            MTLSize {
                                width: (*n as u64).div_ceil(32),
                                height: sk as u64,
                                depth: 1,
                            },
                            MTLSize {
                                width: 128,
                                height: 1,
                                depth: 1,
                            },
                        );
                        let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                        c1.set_barrier();
                        c1.set_compute_pipeline_state(kernels.q8_0_sk_reduce.icb());
                        c1.set_kernel_buffer(0, Some(&**arena), 0);
                        c1.set_kernel_buffer(1, Some(scr), 0);
                        c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                        c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                        c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
                        c1.set_kernel_buffer(5, Some(&**constants_buf), (cb1 + 16) as u64);
                        c1.concurrent_dispatch_threads(
                            MTLSize {
                                width: *n as u64,
                                height: *m as u64,
                                depth: 1,
                            },
                            MTLSize {
                                width: 256u64.min(*n as u64).max(1),
                                height: 1,
                                depth: 1,
                            },
                        );
                        resources.borrow_mut().push(scr);
                        if let Some(s) = slab_static_opt {
                            resources.borrow_mut().push(s);
                        }
                        let _ = (a_buf, c_buf);
                        return;
                    }
                }
                let pipe = match (*b_bf16, *m <= 8) {
                    (true, true) => kernels.sgemm_bf16w_mma_m8_off.icb(),
                    (true, false) => kernels.sgemm_bf16w_mma_m16_off.icb(),
                    (false, true) => kernels.sgemm_f16w_mma_m8_off.icb(),
                    (false, false) => kernels.sgemm_f16w_mma_m16_off.icb(),
                };
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                for (idx, off) in [(1u64, 0usize), (2, 8), (3, 16), (4, 32), (5, 24), (6, 28)] {
                    cmd.set_kernel_buffer(idx, Some(&**constants_buf), cb_at(off));
                }
                cmd.set_kernel_buffer(7, Some(eff_b_buf), 0);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(32),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                if let Some(s) = slab_static_opt {
                    resources.borrow_mut().push(s);
                }
                let _ = (a_buf, c_buf);
                return;
            }
            if *b_bf16 || *b_f16 {
                write_u32_at(32, *m);
                let nu = *n as usize;
                let (tile, pipe, (tx, ty)) = if *b_f16 {
                    if nu <= 2048 && nu.is_multiple_of(16) {
                        (
                            16u64,
                            kernels.gemv_f16w_splitk8_n16_rows_off.icb(),
                            (2u64, 32u64),
                        )
                    } else if nu <= 4096 && nu.is_multiple_of(32) {
                        (
                            32u64,
                            kernels.gemv_f16w_splitk8_n32_rows_off.icb(),
                            (4u64, 32u64),
                        )
                    } else if nu.is_multiple_of(64) && nu.div_ceil(256) < 64 {
                        (
                            64u64,
                            kernels.gemv_f16w_splitk8_n64_rows_off.icb(),
                            (8u64, 64u64),
                        )
                    } else {
                        (
                            256u64,
                            kernels.gemv_f16w_splitk8_rows_off.icb(),
                            (32u64, 16u64),
                        )
                    }
                } else if nu <= 2048 && nu.is_multiple_of(16) {
                    (
                        16u64,
                        kernels.gemv_bf16w_splitk8_n16_rows_off.icb(),
                        (2u64, 32u64),
                    )
                } else if nu <= 4096 && nu.is_multiple_of(32) {
                    (
                        32u64,
                        kernels.gemv_bf16w_splitk8_n32_rows_off.icb(),
                        (4u64, 32u64),
                    )
                } else if nu.is_multiple_of(64) && nu.div_ceil(256) < 64 {
                    (
                        64u64,
                        kernels.gemv_bf16w_splitk8_n64_rows_off.icb(),
                        (8u64, 64u64),
                    )
                } else {
                    (
                        256u64,
                        kernels.gemv_bf16w_splitk8_rows_off.icb(),
                        (32u64, 16u64),
                    )
                };
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                for (idx, off) in [(1u64, 0usize), (2, 8), (3, 16), (4, 32), (5, 24), (6, 28)] {
                    cmd.set_kernel_buffer(idx, Some(&**constants_buf), cb_at(off));
                }
                cmd.set_kernel_buffer(7, Some(&**b_buf), 0);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(tile),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: tx,
                        height: ty,
                        depth: 1,
                    },
                );
                let _ = (a_buf, c_buf);
                return;
            }
            if matches!(dt, crate::thunk::HalfFlag::F32)
                && !*a_f16
                && !*b_f16
                && !*b_bf16
                && !*ta
                && !*tb
            {
                let f32w_sk = crate::blas::f32w_mma_sk_count(*m as usize, *kk_dim as usize, *n as usize);
                if f32w_sk > 1
                    && (*m as u64 * *n as u64 * f32w_sk as u64) <= 524_288
                    && let Ok(scr) = kernels.q8_split_scratch()
                {
                    write_u32_at(32, *m);
                    write_u32_at(36, f32w_sk);
                    let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                    unsafe {
                        let p = constants_buf.contents() as *mut u8;
                        std::ptr::write(p.add(cb1) as *mut u64, c_off as u64);
                        std::ptr::write(p.add(cb1 + 8) as *mut u32, *m);
                        std::ptr::write(p.add(cb1 + 12) as *mut u32, *n);
                        std::ptr::write(p.add(cb1 + 16) as *mut u32, f32w_sk);
                    }
                    let sk_pipe = if *m <= 8 {
                        kernels.sgemm_f32w_mma_m8_sk_off.icb()
                    } else {
                        kernels.sgemm_f32w_mma_m16_sk_off.icb()
                    };
                    cmd.set_compute_pipeline_state(sk_pipe);
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(3, Some(scr), 0);
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(32));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                    cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(28));
                    cmd.set_kernel_buffer(7, Some(&**b_buf), 0);
                    cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(36));
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(32),
                            height: f32w_sk as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                    c1.set_barrier();
                    c1.set_compute_pipeline_state(kernels.q8_0_sk_reduce.icb());
                    c1.set_kernel_buffer(0, Some(&**arena), 0);
                    c1.set_kernel_buffer(1, Some(scr), 0);
                    c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                    c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                    c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
                    c1.set_kernel_buffer(5, Some(&**constants_buf), (cb1 + 16) as u64);
                    c1.concurrent_dispatch_threads(
                        MTLSize {
                            width: *n as u64,
                            height: *m as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256u64.min(*n as u64).max(1),
                            height: 1,
                            depth: 1,
                        },
                    );
                    resources.borrow_mut().push(scr);
                    let _ = (a_buf, c_buf);
                    return;
                }
            }
            if matches!(dt, crate::thunk::HalfFlag::F32)
                && !*a_f16
                && !*ta
                && !*tb
                && crate::blas::sgemm_m16_coal_ok(*m as usize, *kk_dim as usize, *n as usize)
            {
                write_u32_at(32, *m);
                let sk = crate::blas::sgemm_m16_coal_sk(*m as usize, *kk_dim as usize, *n as usize);
                if sk > 1
                    && (*m as u64 * *n as u64 * sk as u64) <= 524_288
                    && let Ok(scr) = kernels.q8_split_scratch()
                {
                    let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                    write_u32_at(36, sk);
                    unsafe {
                        let p = constants_buf.contents() as *mut u8;
                        std::ptr::write(p.add(cb1) as *mut u64, c_off as u64);
                        std::ptr::write(p.add(cb1 + 8) as *mut u32, *m);
                        std::ptr::write(p.add(cb1 + 12) as *mut u32, *n);
                        std::ptr::write(p.add(cb1 + 16) as *mut u32, sk);
                    }
                    cmd.set_compute_pipeline_state(kernels.sgemm_f32_m16_coal_sk_off.icb());
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(3, Some(scr), 0);
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(32));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                    cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(28));
                    cmd.set_kernel_buffer(7, Some(&**b_buf), 0);
                    cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(36));
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (*n as u64).div_ceil(32),
                            height: sk as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 32,
                            height: 8,
                            depth: 1,
                        },
                    );
                    let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                    c1.set_barrier();
                    c1.set_compute_pipeline_state(kernels.q8_0_sk_reduce.icb());
                    c1.set_kernel_buffer(0, Some(&**arena), 0);
                    c1.set_kernel_buffer(1, Some(scr), 0);
                    c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                    c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                    c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
                    c1.set_kernel_buffer(5, Some(&**constants_buf), (cb1 + 16) as u64);
                    c1.concurrent_dispatch_threads(
                        MTLSize {
                            width: *n as u64,
                            height: *m as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256u64.min(*n as u64).max(1),
                            height: 1,
                            depth: 1,
                        },
                    );
                    resources.borrow_mut().push(scr);
                    let _ = (a_buf, c_buf);
                    return;
                }
                cmd.set_compute_pipeline_state(kernels.sgemm_f32_m16_coal_off.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                for (idx, off) in [(1u64, 0usize), (2, 8), (3, 16), (4, 32), (5, 24), (6, 28)] {
                    cmd.set_kernel_buffer(idx, Some(&**constants_buf), cb_at(off));
                }
                cmd.set_kernel_buffer(7, Some(&**b_buf), 0);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(32),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 8,
                        depth: 1,
                    },
                );
                let _ = (a_buf, c_buf);
                return;
            }
            // Small-N GEMV (`gemv_small_n_f32_off`) serves EVERY m: the kernel
            // derives `row = tgid / N`. This is `metal_sgemm_bufs`'s first
            // branch, so a verify pass's short-n GEMMs stay inside the segment.
            if crate::blas::small_n_rows_sgemm(*m as usize, *n as usize) {
                write_u32_at(32, *m);
                cmd.set_compute_pipeline_state(kernels.sgemm_small_n_rows_off.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(28));
                cmd.set_kernel_buffer(6, Some(&**b_buf), 0);
                cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(32));
                let _ = (a_buf, c_buf);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: *n as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                return;
            }
            if crate::blas::small_n_gemv(*m as usize, *n as usize) {
                cmd.set_compute_pipeline_state(kernels.gemv_small_n_f32_off.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(28));
                cmd.set_kernel_buffer(6, Some(&**b_buf), 0);
                let _ = (a_buf, c_buf);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*m as u64) * (*n as u64),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                return;
            }
            if crate::blas::small_k_sgemm(*m as usize, *kk_dim as usize, *n as usize) {
                write_u32_at(32, *m);
                cmd.set_compute_pipeline_state(kernels.sgemm_small_k_off.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(28));
                cmd.set_kernel_buffer(6, Some(&**b_buf), 0);
                cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(32));
                let _ = (a_buf, c_buf);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(256),
                        height: (*m as u64).div_ceil(24),
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                return;
            }
            if *m == 1 {
                // One-row split-K GEMV (`gemv_f32_splitk_off`).
                cmd.set_compute_pipeline_state(kernels.gemv_f32_splitk_off.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(28));
                // The `_off` kernels read A and C from the arena and B from its
                // own buffer (the weight buffer when the operand is tagged), so
                // `B` is addressed by `b_off` inside `b_buf`, never by a bind
                // offset.
                cmd.set_kernel_buffer(6, Some(&**b_buf), 0);
                let _ = (a_buf, c_buf);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(32),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 32,
                        depth: 1,
                    },
                );
                return;
            }
            if rlx_ir::env::var("RLX_METAL_SGEMM_STEEL").as_deref() != Some("0")
                && *m >= 64
                && !((2..=4).contains(&(*m as usize))
                    && *n as usize >= 64
                    && rlx_ir::env::var("RLX_METAL_GEMV_SPLITK").as_deref() != Some("0")
                    && rlx_ir::env::var("RLX_METAL_GEMV_ROWS").as_deref() != Some("0"))
                && !rlx_ir::env::flag("RLX_METAL_SGEMM_MPS")
            {
                write_u32_at(32, *m);
                let use_f16 = crate::backend::encode::ops::f16_mma()
                    && crate::backend::encode::ops::steel_gemm();
                let use_16 =
                    use_f16 && ((*m as usize).div_ceil(32) * (*n as usize).div_ceil(32) < 128);
                cmd.set_compute_pipeline_state(if use_16 {
                    kernels.sgemm_steel_f16_16x16_off.icb()
                } else if use_f16 {
                    kernels.sgemm_steel_f16_off.icb()
                } else {
                    kernels.sgemm_steel_f32_off.icb()
                });
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                for (idx, off) in [(1u64, 0usize), (2, 8), (3, 16), (4, 32), (5, 24), (6, 28)] {
                    cmd.set_kernel_buffer(idx, Some(&**constants_buf), cb_at(off));
                }
                cmd.set_kernel_buffer(7, Some(&**b_buf), 0);
                let _ = (a_buf, c_buf);
                let tile = if use_16 { 16u64 } else { 32u64 };
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*n as u64).div_ceil(tile),
                        height: (*m as u64).div_ceil(tile),
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                return;
            }
            // Tiled 8x8-tile variants (`sgemm_simd` / `sgemm_simd_padded`) through
            // their `_off` twins: A/C arena offsets, B in its own buffer slot,
            // M/K/N as `u32` constants. Same tile and same store, so a tile is
            // bit-identical to the per-op kernel.
            let variant =
                crate::cost::hw_model().pick_sgemm(*m as usize, *kk_dim as usize, *n as usize);
            let pipe = if matches!(variant, crate::cost::SgemmVariant::SimdPadded) {
                kernels.sgemm_simd_padded_off.icb()
            } else {
                kernels.sgemm_simd_off.icb()
            };
            write_u32_at(32, *m);
            cmd.set_compute_pipeline_state(pipe);
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            for (idx, off) in [(1u64, 0usize), (2, 8), (3, 16), (4, 32), (5, 24), (6, 28)] {
                cmd.set_kernel_buffer(idx, Some(&**constants_buf), cb_at(off));
            }
            cmd.set_kernel_buffer(7, Some(&**b_buf), 0);
            let _ = (a_buf, c_buf);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*n as u64).div_ceil(8),
                    height: (*m as u64).div_ceil(8),
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
        // `meta` = [rank, axis, idx_i64, total, out_dims…, data_dims…].
        Thunk::GatherElements {
            data,
            idx,
            dst,
            idx_i64,
            axis,
            out_dims,
            data_dims,
        } => {
            let (d_buf, d_off) = icb_resolve_off(*data, arena, weight_buffer);
            let (i_buf, i_off) = icb_resolve_off(*idx, arena, weight_buffer);
            let (o_buf, o_off) = icb_resolve_off(*dst, arena, weight_buffer);
            let rank = out_dims.len() as u32;
            let total: u32 = out_dims.iter().product();
            let mut meta: Vec<u32> = Vec::with_capacity(4 + out_dims.len() + data_dims.len());
            meta.extend_from_slice(&[rank, *axis, u32::from(*idx_i64), total]);
            meta.extend_from_slice(out_dims);
            meta.extend_from_slice(data_dims);
            for (i, v) in meta.iter().enumerate() {
                write_u32_at(i * 4, *v);
            }
            cmd.set_compute_pipeline_state(crate::kernels::kernels().gather_elements_b32.icb());
            cmd.set_kernel_buffer(0, Some(&**d_buf), d_off as u64);
            cmd.set_kernel_buffer(1, Some(&**i_buf), i_off as u64);
            cmd.set_kernel_buffer(2, Some(&**o_buf), o_off as u64);
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(0));
            let tg = 256u64.min(total as u64).max(1);
            cmd.concurrent_dispatch_threads(
                MTLSize {
                    width: total as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Reduce {
            src,
            dst,
            outer,
            reduced,
            inner,
            op,
            ..
        } => {
            let kernels = crate::kernels::kernels();
            let simd = crate::backend::encode::ops::reduce_uses_simd(*op, *reduced, *inner, *outer);
            let pipe = if simd {
                kernels.reduce_axes_simd_f32.icb()
            } else {
                kernels.reduce_axes.icb()
            };
            write_u32s(&[*reduced, *inner, reduce_op_kind(*op)]);
            cmd.set_compute_pipeline_state(pipe);
            cmd.set_kernel_buffer(0, Some(&**arena), *src as u64);
            cmd.set_kernel_buffer(1, Some(&**arena), *dst as u64);
            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_arg(0));
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_arg(1));
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_arg(2));
            if simd {
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: *inner as u64 * *outer as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                // The serial kernel's grid, exactly as `encode_reduce_axes`
                // dispatches it: one thread per (inner, outer) output.
                cmd.concurrent_dispatch_threads(
                    MTLSize {
                        width: *inner as u64,
                        height: *outer as u64,
                        depth: 1,
                    },
                    if *outer == 1 {
                        MTLSize {
                            width: 256.min(*inner as u64).max(1),
                            height: 1,
                            depth: 1,
                        }
                    } else {
                        MTLSize {
                            width: 16.min(*inner as u64),
                            height: 16.min(*outer as u64),
                            depth: 1,
                        }
                    },
                );
            }
        }
        Thunk::Q6kHead1bArgmax {
            x,
            w_q,
            dst,
            m,
            k: kdim,
            n,
        } => {
            let kk = crate::kernels::kernels();
            let scr = kk
                .q8_split_scratch()
                .expect("Q6kHead1bArgmax requires q8_split_scratch");
            let (idx_buf, idx_slots) = head1b_slab.expect("Q6kHead1bArgmax requires head1b_slab");
            let idx_off = *idx_slots
                .get(&(*w_q, *kdim, *n))
                .expect("Q6kHead1bArgmax missing head1b_slab entry");
            let (w_buf, w_raw) = icb_resolve_off(*w_q, arena, weight_buffer);
            let n_tg = (*n).div_ceil(8).min(256);
            let n_cand = n_tg * 2;
            let nb = *kdim / 256;

            let cb0 = cb_off;
            let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
            let cb2 = cb_off + 2 * CONSTANTS_BYTES_PER_CMD;
            let cb3 = cb_off + 3 * CONSTANTS_BYTES_PER_CMD;
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                // cmd 0: head1b_fwht_x
                std::ptr::write(p.add(cb0) as *mut u64, *x as u64);
                std::ptr::write(p.add(cb0 + 8) as *mut u32, *m);
                std::ptr::write(p.add(cb0 + 12) as *mut u32, *kdim);
                // cmd 1: head1b_shortlist_m8
                std::ptr::write(p.add(cb1) as *mut u64, idx_off);
                std::ptr::write(p.add(cb1 + 8) as *mut u32, *m);
                std::ptr::write(p.add(cb1 + 12) as *mut u32, *kdim);
                std::ptr::write(p.add(cb1 + 16) as *mut u32, *n);
                std::ptr::write(p.add(cb1 + 20) as *mut u32, n_tg);
                // cmd 2: head1b_rescore_q6k
                std::ptr::write(p.add(cb2) as *mut u64, *x as u64);
                std::ptr::write(p.add(cb2 + 8) as *mut u64, w_raw as u64);
                std::ptr::write(p.add(cb2 + 16) as *mut u32, *m);
                std::ptr::write(p.add(cb2 + 20) as *mut u32, *kdim);
                std::ptr::write(p.add(cb2 + 24) as *mut u32, n_cand);
                // cmd 3: head1b_argmax_reduce
                std::ptr::write(p.add(cb3) as *mut u64, *dst as u64);
                std::ptr::write(p.add(cb3 + 8) as *mut u32, n_cand);
            }

            // cmd 0: head1b_fwht_x
            cmd.set_compute_pipeline_state(kk.head1b_fwht_x.icb());
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(scr), 0);
            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb0 as u64);
            cmd.set_kernel_buffer(3, Some(&**constants_buf), (cb0 + 8) as u64);
            cmd.set_kernel_buffer(4, Some(&**constants_buf), (cb0 + 12) as u64);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: nb as u64,
                    height: *m as u64,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );

            // cmd 1: head1b_shortlist_m8
            let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
            c1.set_barrier();
            c1.set_compute_pipeline_state(kk.head1b_shortlist_m8.icb());
            c1.set_kernel_buffer(0, Some(scr), 0);
            c1.set_kernel_buffer(1, Some(&**idx_buf), 0);
            c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
            c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
            c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
            c1.set_kernel_buffer(5, Some(&**constants_buf), (cb1 + 16) as u64);
            c1.set_kernel_buffer(6, Some(&**constants_buf), (cb1 + 20) as u64);
            c1.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: n_tg as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );

            // cmd 2: head1b_rescore_q6k
            let c2 = icb.indirect_compute_command_at_index((cmd_idx + 2) as u64);
            c2.set_barrier();
            c2.set_compute_pipeline_state(kk.head1b_rescore_q6k.icb());
            c2.set_kernel_buffer(0, Some(&**arena), 0);
            c2.set_kernel_buffer(1, Some(scr), 0);
            c2.set_kernel_buffer(2, Some(&**w_buf), 0);
            c2.set_kernel_buffer(3, Some(&**constants_buf), cb2 as u64);
            c2.set_kernel_buffer(4, Some(&**constants_buf), (cb2 + 8) as u64);
            c2.set_kernel_buffer(5, Some(&**constants_buf), (cb2 + 16) as u64);
            c2.set_kernel_buffer(6, Some(&**constants_buf), (cb2 + 20) as u64);
            c2.set_kernel_buffer(7, Some(&**constants_buf), (cb2 + 24) as u64);
            c2.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (n_cand as u64).div_ceil(4),
                    height: *m as u64,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );

            // cmd 3: head1b_argmax_reduce
            let c3 = icb.indirect_compute_command_at_index((cmd_idx + 3) as u64);
            c3.set_barrier();
            c3.set_compute_pipeline_state(kk.head1b_argmax_reduce.icb());
            c3.set_kernel_buffer(0, Some(&**arena), 0);
            c3.set_kernel_buffer(1, Some(scr), 0);
            c3.set_kernel_buffer(2, Some(&**constants_buf), cb3 as u64);
            c3.set_kernel_buffer(3, Some(&**constants_buf), (cb3 + 8) as u64);
            c3.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: *m as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );

            let idx_static: &'static Buffer = unsafe { &*((&**idx_buf) as *const Buffer) };
            let mut r = resources.borrow_mut();
            r.push(scr);
            r.push(idx_static);
        }
        Thunk::TopK {
            src,
            dst,
            outer,
            axis_dim,
            k: top_k,
        } => {
            let splits =
                crate::backend::encode::ops::topk_argmax_split_ok(*outer, *axis_dim, *top_k);
            let kk = crate::kernels::kernels();
            if splits > 0
                && let Ok(scr) = kk.q8_split_scratch()
            {
                write_u64_at(0, *src as u64);
                write_u32_at(8, *axis_dim);
                write_u32_at(12, splits);
                let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                unsafe {
                    let p = constants_buf.contents() as *mut u8;
                    std::ptr::write(p.add(cb1) as *mut u64, *dst as u64);
                    std::ptr::write(p.add(cb1 + 8) as *mut u32, splits);
                }
                cmd.set_compute_pipeline_state(kk.argmax_split_f32.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(scr), 0);
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(12));
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: splits as u64,
                        height: *outer as u64,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                c1.set_barrier();
                c1.set_compute_pipeline_state(kk.argmax_reduce_f32.icb());
                c1.set_kernel_buffer(0, Some(&**arena), 0);
                c1.set_kernel_buffer(1, Some(scr), 0);
                c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: *outer as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
                resources.borrow_mut().push(scr);
                return;
            }
            let k_splits =
                crate::backend::encode::ops::topk_small_k_split_ok(*outer, *axis_dim, *top_k);
            if k_splits > 0
                && let Ok(scr) = kk.q8_split_scratch()
            {
                write_u64_at(0, *src as u64);
                write_u32_at(8, *axis_dim);
                write_u32_at(12, k_splits);
                write_u32_at(16, *top_k);
                let cb1 = cb_off + CONSTANTS_BYTES_PER_CMD;
                unsafe {
                    let p = constants_buf.contents() as *mut u8;
                    std::ptr::write(p.add(cb1) as *mut u64, *dst as u64);
                    std::ptr::write(p.add(cb1 + 8) as *mut u32, k_splits);
                    std::ptr::write(p.add(cb1 + 12) as *mut u32, *top_k);
                }
                cmd.set_compute_pipeline_state(kk.topk_small_k_split_f32.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(scr), 0);
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(12));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(16));
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: k_splits as u64,
                        height: *outer as u64,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                c1.set_barrier();
                c1.set_compute_pipeline_state(kk.topk_small_k_reduce_f32.icb());
                c1.set_kernel_buffer(0, Some(&**arena), 0);
                c1.set_kernel_buffer(1, Some(scr), 0);
                c1.set_kernel_buffer(2, Some(&**constants_buf), cb1 as u64);
                c1.set_kernel_buffer(3, Some(&**constants_buf), (cb1 + 8) as u64);
                c1.set_kernel_buffer(4, Some(&**constants_buf), (cb1 + 12) as u64);
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: *outer as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                resources.borrow_mut().push(scr);
                return;
            }
            write_u32s(&[*axis_dim, *top_k]);
            cmd.set_compute_pipeline_state(kk.topk_lastax.icb());
            cmd.set_kernel_buffer(0, Some(&**arena), *src as u64);
            cmd.set_kernel_buffer(1, Some(&**arena), *dst as u64);
            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_arg(0));
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_arg(1));
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: *outer as u64,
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
        // `silu_out4` / `gelu_approx_out4`: arena base + two `ulong` offsets +
        // `len4`, one float4 per thread. Every other f32 activation is a
        // `copy_f32` into `dst` (command 0) then the in-place kernel on `dst`
        // (command 1, fenced), exactly the per-op fallback.
        Thunk::ActivationOut {
            src, dst, len, act, ..
        } => {
            let kernels = crate::kernels::kernels();
            let vec4 = len.is_multiple_of(4) && *len >= 4;
            let out4 = vec4 && matches!(act, Activation::GeluApprox | Activation::Silu);
            if out4 {
                let pipe = match act {
                    Activation::GeluApprox => kernels.gelu_approx_out4.icb(),
                    _ => kernels.silu_out4.icb(),
                };
                write_u64_at(0, *src as u64);
                write_u64_at(8, *dst as u64);
                write_u32_at(16, *len / 4);
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                let n4 = (*len / 4) as u64;
                let tg = pipe.thread_execution_width().min(n4).max(1);
                cmd.concurrent_dispatch_threads(
                    MTLSize {
                        width: n4,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: tg,
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                let inplace = crate::backend::encode::ops::activation_inplace_f32(kernels, *act)
                    .unwrap_or_else(|| {
                        panic!("rlx-metal: ActivationOut {act:?} has no f32 ICB in-place pipeline")
                    });
                // 1. copy src → dst.
                write_u64_at(0, *src as u64);
                write_u64_at(8, *dst as u64);
                write_u32_at(16, *len);
                cmd.set_compute_pipeline_state(kernels.copy_f32.icb());
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
                let tg = kernels
                    .copy_f32
                    .thread_execution_width()
                    .min(*len as u64)
                    .max(1);
                cmd.concurrent_dispatch_threads(
                    MTLSize {
                        width: *len as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: tg,
                        height: 1,
                        depth: 1,
                    },
                );
                // 2. the activation in place on `dst`, fenced after the copy.
                let (c1, o1) = (
                    icb.indirect_compute_command_at_index((cmd_idx + 1) as u64),
                    cb_off + CONSTANTS_BYTES_PER_CMD,
                );
                unsafe {
                    std::ptr::write_unaligned(
                        (constants_buf.contents() as *mut u8).add(o1) as *mut u32,
                        *len,
                    );
                }
                c1.set_barrier();
                c1.set_compute_pipeline_state(inplace.icb());
                c1.set_kernel_buffer(0, Some(&**arena), *dst as u64);
                c1.set_kernel_buffer(1, Some(&**constants_buf), o1 as u64);
                let tg = inplace.thread_execution_width().min(*len as u64).max(1);
                c1.concurrent_dispatch_threads(
                    MTLSize {
                        width: *len as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: tg,
                        height: 1,
                        depth: 1,
                    },
                );
            }
        }
        // `gather_axis0`: table/idx/out as plain pointers, two u32 shapes.
        Thunk::Gather {
            table,
            idx,
            dst,
            num_idx,
            trailing,
            ..
        } => {
            let (t_buf, t_off) = icb_resolve_off(*table, arena, weight_buffer);
            let (i_buf, i_off) = icb_resolve_off(*idx, arena, weight_buffer);
            let (o_buf, o_off) = icb_resolve_off(*dst, arena, weight_buffer);
            write_u32s(&[*num_idx, *trailing]);
            cmd.set_compute_pipeline_state(crate::kernels::kernels().gather_axis0.icb());
            cmd.set_kernel_buffer(0, Some(&**t_buf), t_off as u64);
            cmd.set_kernel_buffer(1, Some(&**i_buf), i_off as u64);
            cmd.set_kernel_buffer(2, Some(&**o_buf), o_off as u64);
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_arg(0));
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_arg(1));
            let grid = MTLSize {
                width: *trailing as u64,
                height: *num_idx as u64,
                depth: 1,
            };
            let tg = MTLSize {
                width: 32.min(*trailing) as u64,
                height: 8.min(*num_idx) as u64,
                depth: 1,
            };
            cmd.concurrent_dispatch_threads(grid, tg);
        }
        // `gather_axis`: table/idx/dst pointers + [outer, axis_dim, num_idx, trailing].
        Thunk::GatherAxis {
            table,
            idx,
            dst,
            outer,
            axis_dim,
            num_idx,
            trailing,
        } => {
            write_u32s(&[*outer, *axis_dim, *num_idx, *trailing]);
            let pipe = crate::kernels::kernels().gather_axis.icb();
            cmd.set_compute_pipeline_state(pipe);
            cmd.set_kernel_buffer(0, Some(&**arena), *table as u64);
            cmd.set_kernel_buffer(1, Some(&**arena), *idx as u64);
            cmd.set_kernel_buffer(2, Some(&**arena), *dst as u64);
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_arg(0));
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_arg(1));
            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_arg(2));
            cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_arg(3));
            let tg_x = 32u64.min(*trailing as u64).max(1);
            let tg_y = (32 / tg_x).clamp(1, *num_idx as u64).max(1);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: (*trailing as u64).div_ceil(tg_x),
                    height: (*num_idx as u64).div_ceil(tg_y),
                    depth: *outer as u64,
                },
                MTLSize {
                    width: tg_x,
                    height: tg_y,
                    depth: 1,
                },
            );
        }
        // Last-axis concat in one dispatch (`concat_lastax_multi`, segment table
        // in the constants slice) or, for a single mid-axis input, a vector
        // copy (`copy_f32x4`). Multi-segment mid-axis concat stays per-op.
        Thunk::Concat {
            dst,
            outer,
            dst_axis,
            inner,
            inputs,
            ..
        } => {
            let kernels = crate::kernels::kernels();
            if *inner == 1 || (*outer == 1 && inputs.len() >= 2) {
                let eff_dst_axis = *dst_axis * *inner;
                let mut segs: Vec<(u64, u32, u32)> = Vec::with_capacity(inputs.len());
                let mut col = 0u32;
                let mut max_len = 0u32;
                let mut vec4_ok =
                    (*dst as u64).is_multiple_of(16) && eff_dst_axis.is_multiple_of(4);
                for &(src, len) in inputs {
                    let slen = len * *inner;
                    if !slen.is_multiple_of(4)
                        || !(src as u64).is_multiple_of(16)
                        || !col.is_multiple_of(4)
                    {
                        vec4_ok = false;
                    }
                    segs.push((src as u64, col, slen));
                    col += slen;
                    max_len = max_len.max(slen);
                }
                let use_vec4 = vec4_ok && max_len >= 4;
                write_u64_at(0, *dst as u64);
                write_u32_at(8, *outer);
                write_u32_at(
                    12,
                    if use_vec4 {
                        eff_dst_axis / 4
                    } else {
                        eff_dst_axis
                    },
                );
                write_u32_at(16, inputs.len() as u32);
                let pipe = if use_vec4 {
                    kernels.concat_lastax_multi4.icb()
                } else {
                    kernels.concat_lastax_multi.icb()
                };
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(12));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(16));
                if 24 + segs.len() * 16 <= CONSTANTS_BYTES_PER_CMD {
                    for (i, &(src, dc, slen)) in segs.iter().enumerate() {
                        let base = 24 + i * 16;
                        write_u64_at(base, src);
                        write_u32_at(base + 8, dc);
                        write_u32_at(base + 12, slen);
                    }
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(24));
                } else {
                    let dev = crate::device::metal_device().expect("metal device for concat segs");
                    let seg_buf = std::sync::Arc::new(dev.device.new_buffer(
                        (segs.len() * 16) as u64,
                        MTLResourceOptions::StorageModeShared,
                    ));
                    unsafe {
                        let p = seg_buf.contents() as *mut u8;
                        for (i, &(src, dc, slen)) in segs.iter().enumerate() {
                            let base = i * 16;
                            std::ptr::write_unaligned(p.add(base) as *mut u64, src);
                            std::ptr::write_unaligned(p.add(base + 8) as *mut u32, dc);
                            std::ptr::write_unaligned(p.add(base + 12) as *mut u32, slen);
                        }
                    }
                    cmd.set_kernel_buffer(5, Some(&*seg_buf), 0);
                    owned.borrow_mut().push(seg_buf);
                }
                let grid_w = if use_vec4 {
                    (max_len / 4) as u64
                } else {
                    max_len as u64
                };
                cmd.concurrent_dispatch_threads(
                    MTLSize {
                        width: grid_w,
                        height: *outer as u64,
                        depth: inputs.len() as u64,
                    },
                    MTLSize {
                        width: 64.min(grid_w).max(1),
                        height: 4.min(*outer as u64).max(1),
                        depth: 1,
                    },
                );
            } else {
                // Mid-axis: one command per input, mirroring
                // `encode_concat_midaxis` — `copy_f32x4` for a single contiguous
                // row (16-byte aligned both ends), otherwise
                // `concat_midaxis_seg`. `icb_cmd_count` reserved one constants
                // slice per input, so command `j` owns slice
                // `cb_off + j * CONSTANTS_BYTES_PER_CMD`.
                let mut axis_off = 0u32;
                for (seg_i, &(src, src_axis)) in inputs.iter().enumerate() {
                    let seg_off = cb_off + seg_i * CONSTANTS_BYTES_PER_CMD;
                    let c = if seg_i == 0 {
                        cmd
                    } else {
                        icb.indirect_compute_command_at_index((cmd_idx + seg_i) as u64)
                    };
                    let total = *outer as u64 * src_axis as u64 * *inner as u64;
                    let dst_seg = *dst as u64 + axis_off as u64 * *inner as u64 * 4;
                    let bytes = total * 4;
                    if *outer == 1
                        && bytes.is_multiple_of(16)
                        && dst_seg.is_multiple_of(16)
                        && (src as u64).is_multiple_of(16)
                        && bytes / 16 <= u32::MAX as u64
                    {
                        let n4 = (bytes / 16) as u32;
                        unsafe {
                            let p = constants_buf.contents() as *mut u8;
                            std::ptr::write_unaligned(p.add(seg_off) as *mut u64, dst_seg);
                            std::ptr::write_unaligned(p.add(seg_off + 8) as *mut u64, src as u64);
                            std::ptr::write_unaligned(p.add(seg_off + 16) as *mut u32, n4);
                        }
                        c.set_compute_pipeline_state(kernels.copy_f32x4.icb());
                        c.set_kernel_buffer(0, Some(&**arena), 0);
                        c.set_kernel_buffer(1, Some(&**constants_buf), (seg_off) as u64);
                        c.set_kernel_buffer(2, Some(&**constants_buf), (seg_off + 8) as u64);
                        c.set_kernel_buffer(3, Some(&**constants_buf), (seg_off + 16) as u64);
                        let tg = kernels
                            .copy_f32x4
                            .thread_execution_width()
                            .min(n4 as u64)
                            .max(1);
                        c.concurrent_dispatch_threads(
                            MTLSize {
                                width: n4 as u64,
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: tg,
                                height: 1,
                                depth: 1,
                            },
                        );
                    } else {
                        unsafe {
                            let p = constants_buf.contents() as *mut u8;
                            std::ptr::write_unaligned(p.add(seg_off) as *mut u64, *dst as u64);
                            std::ptr::write_unaligned(p.add(seg_off + 8) as *mut u64, src as u64);
                            std::ptr::write_unaligned(p.add(seg_off + 16) as *mut u32, *outer);
                            std::ptr::write_unaligned(p.add(seg_off + 20) as *mut u32, *dst_axis);
                            std::ptr::write_unaligned(p.add(seg_off + 24) as *mut u32, src_axis);
                            std::ptr::write_unaligned(p.add(seg_off + 28) as *mut u32, *inner);
                            std::ptr::write_unaligned(p.add(seg_off + 32) as *mut u32, axis_off);
                        }
                        c.set_compute_pipeline_state(kernels.concat_midaxis_seg.icb());
                        c.set_kernel_buffer(0, Some(&**arena), 0);
                        c.set_kernel_buffer(1, Some(&**constants_buf), seg_off as u64);
                        c.set_kernel_buffer(2, Some(&**constants_buf), (seg_off + 8) as u64);
                        c.set_kernel_buffer(3, Some(&**constants_buf), (seg_off + 16) as u64);
                        c.set_kernel_buffer(4, Some(&**constants_buf), (seg_off + 20) as u64);
                        c.set_kernel_buffer(5, Some(&**constants_buf), (seg_off + 24) as u64);
                        c.set_kernel_buffer(6, Some(&**constants_buf), (seg_off + 28) as u64);
                        c.set_kernel_buffer(7, Some(&**constants_buf), (seg_off + 32) as u64);
                        let tg = 256u64.min(total).max(1);
                        c.concurrent_dispatch_threads(
                            MTLSize {
                                width: total,
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: tg,
                                height: 1,
                                depth: 1,
                            },
                        );
                    }
                    axis_off += src_axis;
                }
            }
        }
        // Shape-aware broadcast. The kernel choice comes from
        // `ops::broadcast_plan` — the same list the per-op path matches on. The
        // fast paths bind three arena views at the operand offsets (so the 4 GiB
        // bind guard in `icb_cmd_count` applies); the general form also carries
        // `rank`, the output dims and both stride tables in the constants slice.
        Thunk::BinaryBroadcast {
            lhs,
            rhs,
            dst,
            len,
            op,
            rank,
            out_dims,
            lhs_strides,
            rhs_strides,
            ..
        } => {
            use crate::backend::encode::ops::{BroadcastPlan, broadcast_plan};
            let kernels = crate::kernels::kernels();
            let op_id = op.opcode();
            let plan = broadcast_plan(*rank, out_dims, lhs_strides, rhs_strides, *op);
            // `rows × cols` fast paths (col / row / one-axis): three arena
            // views, then `rows`, `cols` (halved for the float4 form), an
            // optional `mid`, and `op` as `u32` constants.
            let two_axes = |pipe: &crate::mtl::ComputePipelineState,
                            a: usize,
                            b: usize,
                            rows: u32,
                            cols: u32,
                            mid: Option<u32>,
                            vec4: bool| {
                let (cols_n, tg) = if vec4 {
                    let c4 = cols / 4;
                    (
                        c4,
                        MTLSize {
                            width: 64.min(c4 as u64).max(1),
                            height: 4.min(rows as u64).max(1),
                            depth: 1,
                        },
                    )
                } else {
                    (
                        cols,
                        MTLSize {
                            width: 32.min(cols as u64).max(1),
                            height: 8.min(rows as u64).max(1),
                            depth: 1,
                        },
                    )
                };
                write_u32_at(0, rows);
                write_u32_at(4, cols_n);
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**arena), a as u64);
                cmd.set_kernel_buffer(1, Some(&**arena), b as u64);
                cmd.set_kernel_buffer(2, Some(&**arena), *dst as u64);
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(4));
                match mid {
                    Some(mid) => {
                        write_u32_at(8, mid);
                        write_u32_at(12, op_id);
                        cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(8));
                        cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(12));
                    }
                    None => {
                        write_u32_at(8, op_id);
                        cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(8));
                    }
                }
                cmd.concurrent_dispatch_threads(
                    MTLSize {
                        width: cols_n as u64,
                        height: rows as u64,
                        depth: 1,
                    },
                    tg,
                );
            };
            match plan {
                BroadcastPlan::Scalar { rhs_is_broadcast } => {
                    let (a, b) = if rhs_is_broadcast {
                        (*lhs, *rhs)
                    } else {
                        (*rhs, *lhs)
                    };
                    let vec4 = len.is_multiple_of(4) && *len >= 4;
                    let (pipe, n) = if vec4 {
                        (
                            kernels.binary_broadcast_rhs_scalar4.icb(),
                            (*len / 4) as u64,
                        )
                    } else {
                        (kernels.binary_broadcast_rhs_scalar_f32.icb(), *len as u64)
                    };
                    write_u64_at(0, a as u64);
                    write_u64_at(8, b as u64);
                    write_u64_at(16, *dst as u64);
                    write_u32_at(24, n as u32);
                    write_u32_at(28, op_id);
                    cmd.set_compute_pipeline_state(pipe);
                    cmd.set_kernel_buffer(0, Some(&**arena), 0);
                    for (i, at) in [(1u64, 0usize), (2, 8), (3, 16), (4, 24), (5, 28)] {
                        cmd.set_kernel_buffer(i, Some(&**constants_buf), cb_at(at));
                    }
                    let tg = pipe.thread_execution_width().min(n).max(1);
                    cmd.concurrent_dispatch_threads(
                        MTLSize {
                            width: n,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: tg,
                            height: 1,
                            depth: 1,
                        },
                    );
                }
                BroadcastPlan::Col {
                    rows,
                    cols,
                    rhs_is_broadcast,
                } => {
                    let (a, b) = if rhs_is_broadcast {
                        (*lhs, *rhs)
                    } else {
                        (*rhs, *lhs)
                    };
                    let vec4 = cols.is_multiple_of(4) && cols >= 4;
                    let pipe = if vec4 {
                        kernels.binary_broadcast_rhs_col4.icb()
                    } else {
                        kernels.binary_broadcast_rhs_col_f32.icb()
                    };
                    two_axes(pipe, a, b, rows, cols, None, vec4);
                }
                BroadcastPlan::Row {
                    rows,
                    cols,
                    rhs_is_broadcast,
                } => {
                    let (a, b) = if rhs_is_broadcast {
                        (*lhs, *rhs)
                    } else {
                        (*rhs, *lhs)
                    };
                    let vec4 = cols.is_multiple_of(4) && cols >= 4;
                    let pipe = if vec4 {
                        kernels.binary_broadcast_rhs_row4.icb()
                    } else {
                        kernels.binary_broadcast_rhs_row_f32.icb()
                    };
                    two_axes(pipe, a, b, rows, cols, None, vec4);
                }
                BroadcastPlan::OneAxis {
                    rows,
                    cols,
                    mid,
                    rhs_is_broadcast,
                } => {
                    let (a, b) = if rhs_is_broadcast {
                        (*lhs, *rhs)
                    } else {
                        (*rhs, *lhs)
                    };
                    let vec4 = cols.is_multiple_of(4) && cols >= 4;
                    let pipe = if vec4 {
                        kernels.binary_broadcast_1ax4.icb()
                    } else {
                        kernels.binary_broadcast_1ax_f32.icb()
                    };
                    two_axes(pipe, a, b, rows, cols, Some(mid), vec4);
                }
                BroadcastPlan::Rank2 {
                    dim0,
                    dim1,
                    lhs0,
                    lhs1,
                    rhs0,
                    rhs1,
                } => {
                    let vec4 = len.is_multiple_of(4)
                        && dim1.is_multiple_of(4)
                        && *len >= 4
                        && lhs1 == 1
                        && rhs1 == 1;
                    let (pipe, n) = if vec4 {
                        (kernels.binary_broadcast_rank24.icb(), (*len / 4) as u64)
                    } else {
                        (kernels.binary_broadcast_rank2_f32.icb(), *len as u64)
                    };
                    write_u32_at(0, n as u32);
                    write_u32_at(4, dim0);
                    write_u32_at(8, dim1);
                    write_u32_at(12, lhs0);
                    write_u32_at(16, lhs1);
                    write_u32_at(20, rhs0);
                    write_u32_at(24, rhs1);
                    write_u32_at(28, op_id);
                    cmd.set_compute_pipeline_state(pipe);
                    cmd.set_kernel_buffer(0, Some(&**arena), *lhs as u64);
                    cmd.set_kernel_buffer(1, Some(&**arena), *rhs as u64);
                    cmd.set_kernel_buffer(2, Some(&**arena), *dst as u64);
                    for (i, at) in [
                        (3u64, 0usize),
                        (4, 4),
                        (5, 8),
                        (6, 12),
                        (7, 16),
                        (8, 20),
                        (9, 24),
                        (10, 28),
                    ] {
                        cmd.set_kernel_buffer(i, Some(&**constants_buf), cb_at(at));
                    }
                    let tg = pipe.thread_execution_width().min(n).max(1);
                    cmd.concurrent_dispatch_threads(
                        MTLSize {
                            width: n,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: tg,
                            height: 1,
                            depth: 1,
                        },
                    );
                }
                BroadcastPlan::General => {
                    // Order-preserving: `rank`, the output dims and both stride
                    // tables, laid out from byte 8 of this command's slice.
                    let r = *rank as usize;
                    write_u32_at(0, *len);
                    write_u32_at(4, *rank);
                    let dims_at = 8usize;
                    let lhs_at = dims_at + 4 * r;
                    let rhs_at = lhs_at + 4 * r;
                    let op_at = rhs_at + 4 * r;
                    for (i, d) in out_dims.iter().enumerate() {
                        write_u32_at(dims_at + 4 * i, *d);
                    }
                    for (i, s) in lhs_strides.iter().enumerate() {
                        write_u32_at(lhs_at + 4 * i, *s);
                    }
                    for (i, s) in rhs_strides.iter().enumerate() {
                        write_u32_at(rhs_at + 4 * i, *s);
                    }
                    write_u32_at(op_at, op_id);
                    cmd.set_compute_pipeline_state(kernels.binary_broadcast_f32.icb());
                    cmd.set_kernel_buffer(0, Some(&**arena), *lhs as u64);
                    cmd.set_kernel_buffer(1, Some(&**arena), *rhs as u64);
                    cmd.set_kernel_buffer(2, Some(&**arena), *dst as u64);
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(4));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(dims_at));
                    cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(lhs_at));
                    cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(rhs_at));
                    cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(op_at));
                    let n = *len as u64;
                    let tg = kernels
                        .binary_broadcast_f32
                        .thread_execution_width()
                        .min(n)
                        .max(1);
                    cmd.concurrent_dispatch_threads(
                        MTLSize {
                            width: n,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: tg,
                            height: 1,
                            depth: 1,
                        },
                    );
                }
            }
        }
        Thunk::FusedResidualRmsNorm {
            x,
            res,
            g,
            b,
            out,
            rows,
            h,
            eps,
            dt,
            sum_out,
            ..
        } => {
            use crate::thunk::HalfFlag;
            let kernels = crate::kernels::kernels();
            let pipe = match dt {
                HalfFlag::F32 => kernels.fused_residual_rms_norm.icb(),
                HalfFlag::F16 => kernels.fused_residual_rms_norm_h.icb(),
            };
            write_u64_at(0, *x as u64);
            write_u64_at(8, *res as u64);
            write_u64_at(16, *g as u64);
            write_u64_at(24, *b as u64);
            write_u64_at(32, *out as u64);
            write_u32_at(40, *h);
            unsafe {
                let p = constants_buf.contents() as *mut u8;
                *(p.add(cb_off + 44) as *mut f32) = *eps;
            }
            write_u64_at(48, *sum_out as u64);
            cmd.set_compute_pipeline_state(pipe);
            cmd.set_kernel_buffer(0, Some(&**arena), 0);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
            cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(8));
            cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(16));
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(24));
            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(32));
            cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(40));
            cmd.set_kernel_buffer(7, Some(&**constants_buf), cb_at(44));
            if matches!(dt, HalfFlag::F32) {
                cmd.set_kernel_buffer(8, Some(&**constants_buf), cb_at(48));
            }
            let mut tg_w: u64 = 1;
            while tg_w * 2 <= *h as u64 && tg_w * 2 <= 256 {
                tg_w *= 2;
            }
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: *rows as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::GatedResidual {
            x,
            y,
            gate,
            out,
            rows,
            h,
            lead_pack,
            dt,
        } => {
            use crate::thunk::HalfFlag;
            let kernels = crate::kernels::kernels();
            let pipe = match dt {
                HalfFlag::F16 => kernels.gated_residual_h.icb(),
                HalfFlag::F32 => kernels.gated_residual.icb(),
            };
            write_u32_at(0, *h);
            for (idx, v) in lead_pack.iter().enumerate() {
                write_u32_at(4 + idx * 4, *v);
            }
            cmd.set_compute_pipeline_state(pipe);
            cmd.set_kernel_buffer(0, Some(&**arena), *x as u64);
            cmd.set_kernel_buffer(1, Some(&**arena), *y as u64);
            cmd.set_kernel_buffer(2, Some(&**arena), *gate as u64);
            cmd.set_kernel_buffer(3, Some(&**arena), *out as u64);
            cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(0));
            cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(4));
            let n = (*rows).saturating_mul(*h);
            let tg_w = pipe.thread_execution_width().min(n as u64).max(1);
            cmd.concurrent_dispatch_threads(
                MTLSize {
                    width: n as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::Softmax {
            src,
            data,
            rows,
            cols,
            dt,
        } => {
            use crate::thunk::HalfFlag;
            let kernels = crate::kernels::kernels();
            let out_of_place = *src != *data;
            let pipe = match dt {
                HalfFlag::F32 if out_of_place => kernels.softmax_lastax_out.icb(),
                HalfFlag::F32 => kernels.softmax_lastax.icb(),
                HalfFlag::F16 => kernels.softmax_lastax_h.icb(),
            };
            let mut tg_w: u64 = 1;
            while tg_w * 2 <= *cols as u64 && tg_w * 2 <= 256 {
                tg_w *= 2;
            }
            write_u32_at(0, *cols);
            cmd.set_compute_pipeline_state(pipe);
            cmd.set_kernel_buffer(0, Some(&**arena), *src as u64);
            cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_at(0));
            if out_of_place {
                cmd.set_kernel_buffer(2, Some(&**arena), *data as u64);
            }
            cmd.concurrent_dispatch_threadgroups(
                MTLSize {
                    width: *rows as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Thunk::SplitLastAxis {
            src,
            outer,
            src_axis,
            segments,
            ..
        } => {
            let (src_buf, src_off) =
                icb_resolve_off_with_shared(*src, arena, weight_buffer, shared_input_buffer);
            let kernels = crate::kernels::kernels();
            const MAX_SEGS: usize = 256;
            for (ci, segs) in segments.chunks(MAX_SEGS).enumerate() {
                let c = icb.indirect_compute_command_at_index((cmd_idx + ci) as u64);
                let c_off = cb_off + ci * CONSTANTS_BYTES_PER_CMD;
                let num_seg = segs.len() as u32;
                let max_len = segs.iter().map(|(_, _, l)| *l).max().unwrap_or(0);
                let use_vec4 = src_axis.is_multiple_of(4)
                    && segs
                        .iter()
                        .all(|(_, st, l)| st.is_multiple_of(4) && l.is_multiple_of(4) && *l >= 4);
                let src_axis_arg = if use_vec4 { *src_axis / 4 } else { *src_axis };
                let max_len_arg = if use_vec4 { max_len / 4 } else { max_len };
                let pipe = if use_vec4 {
                    kernels.split_lastax4.icb()
                } else {
                    kernels.split_lastax.icb()
                };
                unsafe {
                    let p = constants_buf.contents() as *mut u8;
                    std::ptr::write_unaligned(p.add(c_off) as *mut u32, *outer);
                    std::ptr::write_unaligned(p.add(c_off + 4) as *mut u32, src_axis_arg);
                    std::ptr::write_unaligned(p.add(c_off + 8) as *mut u32, num_seg);
                    std::ptr::write_unaligned(p.add(c_off + 16) as *mut u64, src_off as u64);
                }
                c.set_compute_pipeline_state(pipe);
                c.set_kernel_buffer(0, Some(&**src_buf), 0);
                c.set_kernel_buffer(1, Some(&**arena), 0);
                c.set_kernel_buffer(2, Some(&**constants_buf), c_off as u64);
                c.set_kernel_buffer(3, Some(&**constants_buf), (c_off + 4) as u64);
                c.set_kernel_buffer(4, Some(&**constants_buf), (c_off + 8) as u64);
                if 24 + segs.len() * 16 <= CONSTANTS_BYTES_PER_CMD {
                    unsafe {
                        let p = constants_buf.contents() as *mut u8;
                        for (j, &(dst, start, len)) in segs.iter().enumerate() {
                            let base = c_off + 24 + j * 16;
                            std::ptr::write_unaligned(p.add(base) as *mut u64, dst as u64);
                            std::ptr::write_unaligned(p.add(base + 8) as *mut u32, start);
                            std::ptr::write_unaligned(p.add(base + 12) as *mut u32, len);
                        }
                    }
                    c.set_kernel_buffer(5, Some(&**constants_buf), (c_off + 24) as u64);
                } else {
                    let dev = crate::device::metal_device().expect("metal device for split segs");
                    let seg_buf = std::sync::Arc::new(dev.device.new_buffer(
                        (segs.len() * 16) as u64,
                        MTLResourceOptions::StorageModeShared,
                    ));
                    unsafe {
                        let p = seg_buf.contents() as *mut u8;
                        for (j, &(dst, start, len)) in segs.iter().enumerate() {
                            let base = j * 16;
                            std::ptr::write_unaligned(p.add(base) as *mut u64, dst as u64);
                            std::ptr::write_unaligned(p.add(base + 8) as *mut u32, start);
                            std::ptr::write_unaligned(p.add(base + 12) as *mut u32, len);
                        }
                    }
                    c.set_kernel_buffer(5, Some(&*seg_buf), 0);
                    owned.borrow_mut().push(seg_buf);
                }
                c.set_kernel_buffer(6, Some(&**constants_buf), (c_off + 16) as u64);
                let (tg_w, tg_h) = if use_vec4 {
                    (64u64, 4u64)
                } else {
                    (32u64, 8u64)
                };
                let tg_depth = (1024u64 / (tg_w * tg_h)).min(num_seg as u64).max(1);
                c.concurrent_dispatch_threads(
                    MTLSize {
                        width: max_len_arg as u64,
                        height: *outer as u64,
                        depth: num_seg as u64,
                    },
                    MTLSize {
                        width: tg_w.min(max_len_arg as u64).max(1),
                        height: tg_h.min(*outer as u64).max(1),
                        depth: tg_depth,
                    },
                );
            }
        }
        Thunk::Transpose {
            src,
            dst,
            total,
            out_dims,
            in_strides,
            half,
        } => {
            let (src_buf, src_off) =
                icb_resolve_off_with_shared(*src, arena, weight_buffer, shared_input_buffer);
            let (dst_buf, dst_off) =
                icb_resolve_off_with_shared(*dst, arena, weight_buffer, shared_input_buffer);
            use crate::backend::encode::ops::{
                collapse_transpose_axes, detect_last2_batched_swap, detect_swap12_batched_trailing,
                transpose_contig_inner4_ok,
            };
            let kernels = crate::kernels::kernels();
            let (collapsed_d, collapsed_s) = collapse_transpose_axes(out_dims, in_strides);
            let (od, is): (&[u32], &[u32]) = (&collapsed_d, &collapsed_s);
            let is_2d_swap = od.len() == 2 && is.len() == 2 && is[0] == 1 && is[1] == od[0];
            let last2_batched = detect_last2_batched_swap(od, is);
            let write_nd_meta = |rank_v: u32, total_v: u32, extra: Option<u32>| {
                write_u32_at(0, rank_v);
                write_u32_at(4, total_v);
                if let Some(dlast) = extra {
                    write_u32_at(8, dlast);
                }
                let meta_base = 16usize;
                for (j, d) in od.iter().enumerate() {
                    write_u32_at(meta_base + j * 4, *d);
                }
                for (j, s) in is.iter().enumerate() {
                    write_u32_at(meta_base + (od.len() + j) * 4, *s);
                }
                meta_base
            };
            if *half {
                let pipe = kernels.transpose_nd_h.icb();
                let meta_base = write_nd_meta(od.len() as u32, *total, None);
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**src_buf), src_off as u64);
                cmd.set_kernel_buffer(1, Some(&**dst_buf), dst_off as u64);
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(4));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(meta_base));
                let tg_w = pipe.thread_execution_width().min(*total as u64).max(1);
                cmd.concurrent_dispatch_threads(
                    MTLSize {
                        width: *total as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: tg_w,
                        height: 1,
                        depth: 1,
                    },
                );
            } else if is_2d_swap {
                let (rows, cols) = (od[1], od[0]);
                let use_tiled = rows >= 32 && cols >= 32;
                let pipe = if use_tiled {
                    kernels.transpose_2d_tiled_f32.icb()
                } else {
                    kernels.transpose_2d_f32.icb()
                };
                write_u32_at(0, rows);
                write_u32_at(4, cols);
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**src_buf), src_off as u64);
                cmd.set_kernel_buffer(1, Some(&**dst_buf), dst_off as u64);
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(4));
                if use_tiled {
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (rows as u64).div_ceil(32),
                            height: (cols as u64).div_ceil(32),
                            depth: 1,
                        },
                        MTLSize {
                            width: 32,
                            height: 8,
                            depth: 1,
                        },
                    );
                } else {
                    let tg_w = pipe.thread_execution_width().min(cols as u64).max(1);
                    let tg_h = (256 / tg_w).min(rows as u64).max(1);
                    cmd.concurrent_dispatch_threads(
                        MTLSize {
                            width: rows as u64,
                            height: cols as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: tg_w,
                            height: tg_h,
                            depth: 1,
                        },
                    );
                }
            } else if let Some((batch, rows, cols)) = last2_batched {
                let use_tiled = rows >= 32 && cols >= 32;
                let pipe = if use_tiled {
                    kernels.transpose_last2_batched_tiled_f32.icb()
                } else {
                    kernels.transpose_last2_batched_f32.icb()
                };
                write_u32_at(0, batch);
                write_u32_at(4, rows);
                write_u32_at(8, cols);
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**src_buf), src_off as u64);
                cmd.set_kernel_buffer(1, Some(&**dst_buf), dst_off as u64);
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(4));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(8));
                if use_tiled {
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (rows as u64).div_ceil(32),
                            height: (cols as u64).div_ceil(32),
                            depth: batch as u64,
                        },
                        MTLSize {
                            width: 32,
                            height: 8,
                            depth: 1,
                        },
                    );
                } else {
                    let tg_w = pipe.thread_execution_width().min(rows as u64).max(1);
                    let tg_h = (256 / tg_w).min(cols as u64).max(1);
                    cmd.concurrent_dispatch_threads(
                        MTLSize {
                            width: rows as u64,
                            height: cols as u64,
                            depth: batch as u64,
                        },
                        MTLSize {
                            width: tg_w,
                            height: tg_h,
                            depth: 1,
                        },
                    );
                }
            } else if let Some((batch, rows, cols, trail)) = detect_swap12_batched_trailing(od, is)
            {
                let depth = (batch as u64).saturating_mul(trail as u64);
                write_u32_at(0, batch);
                write_u32_at(4, rows);
                write_u32_at(8, cols);
                write_u32_at(12, trail);
                if trail >= 4 && !rlx_ir::env::flag("RLX_METAL_TRANSPOSE_TRAIL_3D") {
                    let pipe = kernels.transpose_swap12_trail_rows_f32.icb();
                    cmd.set_compute_pipeline_state(pipe);
                    cmd.set_kernel_buffer(0, Some(&**src_buf), src_off as u64);
                    cmd.set_kernel_buffer(1, Some(&**dst_buf), dst_off as u64);
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(4));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(12));
                    let tot = (batch as u64) * (rows as u64) * (cols as u64) * (trail as u64);
                    cmd.concurrent_dispatch_threads(
                        MTLSize {
                            width: tot,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256.min(tot).max(1),
                            height: 1,
                            depth: 1,
                        },
                    );
                } else if rows >= 32 && cols >= 32 {
                    let pipe = kernels.transpose_swap12_batched_trail_tiled_f32.icb();
                    cmd.set_compute_pipeline_state(pipe);
                    cmd.set_kernel_buffer(0, Some(&**src_buf), src_off as u64);
                    cmd.set_kernel_buffer(1, Some(&**dst_buf), dst_off as u64);
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(4));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(12));
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: (rows as u64).div_ceil(32),
                            height: (cols as u64).div_ceil(32),
                            depth,
                        },
                        MTLSize {
                            width: 32,
                            height: 8,
                            depth: 1,
                        },
                    );
                } else {
                    let pipe = kernels.transpose_swap12_batched_trail_f32.icb();
                    cmd.set_compute_pipeline_state(pipe);
                    cmd.set_kernel_buffer(0, Some(&**src_buf), src_off as u64);
                    cmd.set_kernel_buffer(1, Some(&**dst_buf), dst_off as u64);
                    cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(4));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(12));
                    cmd.concurrent_dispatch_threads(
                        MTLSize {
                            width: rows as u64,
                            height: cols as u64,
                            depth,
                        },
                        MTLSize {
                            width: 16.min(rows as u64).max(1),
                            height: 16.min(cols as u64).max(1),
                            depth: 1,
                        },
                    );
                }
            } else if transpose_contig_inner4_ok(src_off, dst_off, *total, *total, od, is) {
                let dlast = *od.last().expect("transpose rank >= 1");
                let pipe = kernels.transpose_nd_contig_inner4_f32.icb();
                let meta_base = write_nd_meta(od.len() as u32, *total, Some(dlast));
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**src_buf), src_off as u64);
                cmd.set_kernel_buffer(1, Some(&**dst_buf), dst_off as u64);
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(4));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(meta_base));
                cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(8));
                let n4 = (*total / 4) as u64;
                cmd.concurrent_dispatch_threads(
                    MTLSize {
                        width: n4,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256.min(n4).max(1),
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                let pipe = kernels.transpose_nd.icb();
                let meta_base = write_nd_meta(od.len() as u32, *total, None);
                cmd.set_compute_pipeline_state(pipe);
                cmd.set_kernel_buffer(0, Some(&**src_buf), src_off as u64);
                cmd.set_kernel_buffer(1, Some(&**dst_buf), dst_off as u64);
                cmd.set_kernel_buffer(2, Some(&**constants_buf), cb_at(0));
                cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(4));
                cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(meta_base));
                let tg_w = pipe.thread_execution_width().min(*total as u64).max(1);
                cmd.concurrent_dispatch_threads(
                    MTLSize {
                        width: *total as u64,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: tg_w,
                        height: 1,
                        depth: 1,
                    },
                );
            }
        }
        Thunk::BatchedSgemm {
            a,
            b,
            c,
            batch,
            m,
            k: kk_dim,
            n,
            dt,
            a_bcast,
            b_bcast,
            mat_index,
        } => {
            let (a_buf, a_off) =
                icb_resolve_off_with_shared(*a, arena, weight_buffer, shared_input_buffer);
            let (b_buf, b_off) =
                icb_resolve_off_with_shared(*b, arena, weight_buffer, shared_input_buffer);
            let (c_buf, c_buf_off) =
                icb_resolve_off_with_shared(*c, arena, weight_buffer, shared_input_buffer);
            use crate::thunk::HalfFlag;
            let kernels = crate::kernels::kernels();
            let (mu, ku, nu, b_) = (*m as usize, *kk_dim as usize, *n as usize, *batch as usize);
            let elem = if matches!(dt, HalfFlag::F16) { 2 } else { 4 };
            if let Some(idx) = mat_index {
                let (ai, bi_) = (&idx.0, &idx.1);
                const CHUNK: usize = 1024;
                let pipe = kernels.bmm_simd_4x4_indexed.icb();
                let strides: [u32; 4] = [(mu * ku) as u32, (ku * nu) as u32, (mu * nu) as u32, 0];
                for (ci, z0) in (0..b_).step_by(CHUNK).enumerate() {
                    let len = CHUNK.min(b_ - z0);
                    let c_cmd = icb.indirect_compute_command_at_index((cmd_idx + ci) as u64);
                    let c_off = cb_off + ci * CONSTANTS_BYTES_PER_CMD;
                    unsafe {
                        let p = constants_buf.contents() as *mut u8;
                        std::ptr::write_unaligned(p.add(c_off) as *mut u32, *m);
                        std::ptr::write_unaligned(p.add(c_off + 4) as *mut u32, *kk_dim);
                        std::ptr::write_unaligned(p.add(c_off + 8) as *mut u32, *n);
                        std::ptr::write_unaligned(p.add(c_off + 12) as *mut u32, z0 as u32);
                        std::ptr::write_unaligned(p.add(c_off + 16) as *mut [u32; 4], strides);
                    }
                    c_cmd.set_compute_pipeline_state(pipe);
                    c_cmd.set_kernel_buffer(0, Some(&**a_buf), a_off as u64);
                    c_cmd.set_kernel_buffer(1, Some(&**b_buf), b_off as u64);
                    c_cmd.set_kernel_buffer(2, Some(&**c_buf), c_buf_off as u64);
                    c_cmd.set_kernel_buffer(3, Some(&**constants_buf), c_off as u64);
                    c_cmd.set_kernel_buffer(4, Some(&**constants_buf), (c_off + 4) as u64);
                    c_cmd.set_kernel_buffer(5, Some(&**constants_buf), (c_off + 8) as u64);
                    c_cmd.set_kernel_buffer(6, Some(&**constants_buf), (c_off + 16) as u64);
                    if 32 + len * 8 <= CONSTANTS_BYTES_PER_CMD {
                        unsafe {
                            let p = constants_buf.contents() as *mut u8;
                            for j in 0..len {
                                std::ptr::write_unaligned(
                                    p.add(c_off + 32 + j * 4) as *mut u32,
                                    ai[z0 + j],
                                );
                                std::ptr::write_unaligned(
                                    p.add(c_off + 32 + len * 4 + j * 4) as *mut u32,
                                    bi_[z0 + j],
                                );
                            }
                        }
                        c_cmd.set_kernel_buffer(7, Some(&**constants_buf), (c_off + 32) as u64);
                        c_cmd.set_kernel_buffer(
                            8,
                            Some(&**constants_buf),
                            (c_off + 32 + len * 4) as u64,
                        );
                    } else {
                        let dev = crate::device::metal_device().expect("metal device for bmm idx");
                        let idx_buf =
                            std::sync::Arc::new(dev.device.new_buffer(
                                (len * 8) as u64,
                                MTLResourceOptions::StorageModeShared,
                            ));
                        unsafe {
                            let p = idx_buf.contents() as *mut u8;
                            for j in 0..len {
                                std::ptr::write_unaligned(p.add(j * 4) as *mut u32, ai[z0 + j]);
                                std::ptr::write_unaligned(
                                    p.add(len * 4 + j * 4) as *mut u32,
                                    bi_[z0 + j],
                                );
                            }
                        }
                        c_cmd.set_kernel_buffer(7, Some(&*idx_buf), 0);
                        c_cmd.set_kernel_buffer(8, Some(&*idx_buf), (len * 4) as u64);
                        owned.borrow_mut().push(idx_buf);
                    }
                    c_cmd.set_kernel_buffer(9, Some(&**constants_buf), (c_off + 12) as u64);
                    c_cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: nu.div_ceil(32) as u64,
                            height: mu.div_ceil(32) as u64,
                            depth: len as u64,
                        },
                        MTLSize {
                            width: 512,
                            height: 1,
                            depth: 1,
                        },
                    );
                }
            } else {
                let a_stride = if *a_bcast { 0 } else { mu * ku * elem };
                let b_stride = if *b_bcast { 0 } else { ku * nu * elem };
                let c_stride = mu * nu * elem;
                let strides: [u32; 4] = [
                    (a_stride / elem) as u32,
                    (b_stride / elem) as u32,
                    (c_stride / elem) as u32,
                    0,
                ];
                if mu == 1 && matches!(dt, HalfFlag::F32) && nu >= 256 {
                    write_u32_at(0, *kk_dim);
                    write_u32_at(4, *n);
                    unsafe {
                        let p = constants_buf.contents() as *mut u8;
                        std::ptr::write_unaligned(p.add(cb_off + 16) as *mut [u32; 4], strides);
                    }
                    cmd.set_compute_pipeline_state(kernels.bmm_mv_wide_n_f32.icb());
                    cmd.set_kernel_buffer(0, Some(&**a_buf), a_off as u64);
                    cmd.set_kernel_buffer(1, Some(&**b_buf), b_off as u64);
                    cmd.set_kernel_buffer(2, Some(&**c_buf), c_buf_off as u64);
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(4));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(16));
                    cmd.concurrent_dispatch_threads(
                        MTLSize {
                            width: nu as u64,
                            height: b_ as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256.min(nu) as u64,
                            height: 1,
                            depth: 1,
                        },
                    );
                } else if mu == 1 && matches!(dt, HalfFlag::F32) && ku >= 128 && nu < 256 {
                    write_u32_at(0, *kk_dim);
                    write_u32_at(4, *n);
                    unsafe {
                        let p = constants_buf.contents() as *mut u8;
                        std::ptr::write_unaligned(p.add(cb_off + 16) as *mut [u32; 4], strides);
                    }
                    cmd.set_compute_pipeline_state(kernels.bmm_mv_splitk_f32.icb());
                    cmd.set_kernel_buffer(0, Some(&**a_buf), a_off as u64);
                    cmd.set_kernel_buffer(1, Some(&**b_buf), b_off as u64);
                    cmd.set_kernel_buffer(2, Some(&**c_buf), c_buf_off as u64);
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(4));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(16));
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: nu.div_ceil(32) as u64,
                            height: b_ as u64,
                            depth: 1,
                        },
                        MTLSize {
                            width: 32,
                            height: 8,
                            depth: 1,
                        },
                    );
                } else {
                    let pipe = if matches!(dt, HalfFlag::F16) {
                        kernels.bmm_simd_4x4_h.icb()
                    } else {
                        kernels.bmm_simd_4x4.icb()
                    };
                    write_u32_at(0, *m);
                    write_u32_at(4, *kk_dim);
                    write_u32_at(8, *n);
                    unsafe {
                        let p = constants_buf.contents() as *mut u8;
                        std::ptr::write_unaligned(p.add(cb_off + 16) as *mut [u32; 4], strides);
                    }
                    cmd.set_compute_pipeline_state(pipe);
                    cmd.set_kernel_buffer(0, Some(&**a_buf), a_off as u64);
                    cmd.set_kernel_buffer(1, Some(&**b_buf), b_off as u64);
                    cmd.set_kernel_buffer(2, Some(&**c_buf), c_buf_off as u64);
                    cmd.set_kernel_buffer(3, Some(&**constants_buf), cb_at(0));
                    cmd.set_kernel_buffer(4, Some(&**constants_buf), cb_at(4));
                    cmd.set_kernel_buffer(5, Some(&**constants_buf), cb_at(8));
                    cmd.set_kernel_buffer(6, Some(&**constants_buf), cb_at(16));
                    cmd.concurrent_dispatch_threadgroups(
                        MTLSize {
                            width: nu.div_ceil(32) as u64,
                            height: mu.div_ceil(32) as u64,
                            depth: b_ as u64,
                        },
                        MTLSize {
                            width: 512,
                            height: 1,
                            depth: 1,
                        },
                    );
                }
            }
        }
        Thunk::Attention {
            q,
            k: kk_off,
            v,
            mask,
            out,
            batch,
            seq,
            kv_seq,
            heads,
            kv_heads,
            head_dim,
            v_head_dim,
            mask_kind,
            window,
            dt,
            kv_f16,
            bhsd,
            score_scale,
            attn_logit_softcap,
        } => {
            if !crate::backend::encode::ops::sdpa_verify_m8_d256_ok(
                *dt,
                *kv_f16,
                *batch,
                *seq,
                *kv_seq,
                *heads,
                *kv_heads,
                *head_dim,
                *v_head_dim,
                *mask_kind,
                *q,
                *kk_off,
                *v,
                *mask,
                *out,
            ) && !crate::backend::encode::ops::sdpa_flash_decode_d256_icb_ok(
                *dt,
                *kv_f16,
                *batch,
                *seq,
                *kv_seq,
                *heads,
                *kv_heads,
                *head_dim,
                *v_head_dim,
                *mask_kind,
                *q,
                *kk_off,
                *v,
                *mask,
                *out,
            ) && crate::backend::encode::ops::sdpa_prefill_hd256_icb_ok(
                *dt,
                *kv_f16,
                *batch,
                *seq,
                *kv_seq,
                *heads,
                *kv_heads,
                *head_dim,
                *v_head_dim,
                *mask_kind,
                *q,
                *kk_off,
                *v,
                *mask,
                *out,
            ) {
                let nkv = if *kv_heads == 0 || !heads.is_multiple_of(*kv_heads) {
                    *heads
                } else {
                    *kv_heads
                };
                let vhd = if *v_head_dim == 0 {
                    *head_dim
                } else {
                    *v_head_dim
                };
                let kv_v_pack: u64 = (nkv as u64) | ((vhd as u64) << 32);
                let offs_pack: [u64; 6] = [
                    *q as u64,
                    *kk_off as u64,
                    *v as u64,
                    *mask as u64,
                    *out as u64,
                    kv_v_pack,
                ];
                let scalars_u32: [u32; 10] = [
                    *batch,
                    *seq,
                    *heads,
                    *head_dim,
                    *seq,
                    *mask_kind,
                    *kv_seq,
                    *kv_seq,
                    *bhsd,
                    *window,
                ];
                unsafe {
                    let p = constants_buf.contents() as *mut u8;
                    std::ptr::copy_nonoverlapping(
                        offs_pack.as_ptr() as *const u8,
                        p.add(cb_off),
                        48,
                    );
                    std::ptr::copy_nonoverlapping(
                        scalars_u32.as_ptr() as *const u8,
                        p.add(cb_off + 48),
                        40,
                    );
                    std::ptr::write_unaligned(p.add(cb_off + 88) as *mut f32, *score_scale);
                    std::ptr::write_unaligned(p.add(cb_off + 92) as *mut f32, *attn_logit_softcap);
                }
                cmd.set_compute_pipeline_state(&k.sdpa_prefill_hd256);
                for slot in 0..5u64 {
                    cmd.set_kernel_buffer(slot, Some(&**arena), 0);
                }
                for (i, off) in (48..=92usize).step_by(4).enumerate() {
                    cmd.set_kernel_buffer(
                        5 + i as u64,
                        Some(&**constants_buf),
                        (cb_off + off) as u64,
                    );
                }
                cmd.set_kernel_buffer(17, Some(&**constants_buf), cb_off as u64);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*batch as u64) * (*heads as u64) * (*seq as u64),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
                return;
            }
            let kk = crate::kernels::kernels();
            let scr = kk
                .sdpa_verify_scratch()
                .expect("sdpa_verify_scratch required by icb_cmd_count");
            if crate::backend::encode::ops::sdpa_verify_m8_d256_ok(
                *dt,
                *kv_f16,
                *batch,
                *seq,
                *kv_seq,
                *heads,
                *kv_heads,
                *head_dim,
                *v_head_dim,
                *mask_kind,
                *q,
                *kk_off,
                *v,
                *mask,
                *out,
            ) {
                let (args, heads_per_tg) = crate::backend::encode::ops::build_sdpa_verify_m8_args(
                    *q,
                    *kk_off,
                    *v,
                    *mask,
                    *out,
                    *batch,
                    *seq,
                    *heads,
                    *kv_heads,
                    *head_dim,
                    *seq,
                    *mask_kind,
                    *window,
                    *kv_seq,
                    *kv_seq,
                    *bhsd,
                    *score_scale,
                    *attn_logit_softcap,
                    *kv_f16,
                );
                unsafe {
                    let p = constants_buf.contents() as *mut u8;
                    std::ptr::write(
                        p.add(cb_off) as *mut crate::backend::encode::ops::SdpaVerifyM8Args,
                        args,
                    );
                }
                let (partial_pipe, partial_threads) = if heads_per_tg == 4 {
                    (&k.sdpa_verify_m8_partial_d256_h4, 256u64)
                } else {
                    (&k.sdpa_verify_m8_partial_d256, 128u64)
                };
                cmd.set_compute_pipeline_state(partial_pipe);
                cmd.set_kernel_buffer(0, Some(&**arena), 0);
                cmd.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                cmd.set_kernel_buffer(2, Some(scr), 0);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: args.n_part as u64,
                        height: (*heads / heads_per_tg) as u64,
                        depth: (*batch * (*seq).div_ceil(8)) as u64,
                    },
                    MTLSize {
                        width: partial_threads,
                        height: 1,
                        depth: 1,
                    },
                );
                let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                c1.set_barrier();
                c1.set_compute_pipeline_state(&k.sdpa_verify_m8_combine_d256);
                c1.set_kernel_buffer(0, Some(&**arena), 0);
                c1.set_kernel_buffer(1, Some(&**constants_buf), cb_off as u64);
                c1.set_kernel_buffer(2, Some(scr), 0);
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*batch as u64) * (*heads as u64) * (*seq as u64),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                let nkv = if *kv_heads == 0 || !heads.is_multiple_of(*kv_heads) {
                    *heads
                } else {
                    *kv_heads
                };
                let vhd = if *v_head_dim == 0 {
                    *head_dim
                } else {
                    *v_head_dim
                };
                let n_part = crate::backend::encode::ops::sdpa_flash_partitions_tuned(
                    *batch, *heads, *kv_seq, 128, 32, 1,
                );
                let kv_v_pack: u64 = (nkv as u64) | ((vhd as u64) << 32);
                let offs_pack: [u64; 6] = [
                    *q as u64,
                    *kk_off as u64,
                    *v as u64,
                    *mask as u64,
                    *out as u64,
                    kv_v_pack,
                ];
                let scalars_u32: [u32; 9] = [
                    *batch,
                    *heads,
                    *head_dim,
                    *seq,
                    *mask_kind,
                    *kv_seq,
                    *kv_seq,
                    *bhsd,
                    *window,
                ];
                unsafe {
                    let p = constants_buf.contents() as *mut u8;
                    std::ptr::copy_nonoverlapping(
                        offs_pack.as_ptr() as *const u8,
                        p.add(cb_off),
                        48,
                    );
                    std::ptr::copy_nonoverlapping(
                        scalars_u32.as_ptr() as *const u8,
                        p.add(cb_off + 48),
                        36,
                    );
                    std::ptr::write_unaligned(p.add(cb_off + 84) as *mut f32, *score_scale);
                    std::ptr::write_unaligned(p.add(cb_off + 88) as *mut f32, *attn_logit_softcap);
                    std::ptr::write_unaligned(p.add(cb_off + 92) as *mut u32, n_part);
                }
                cmd.set_compute_pipeline_state(&k.sdpa_decode_m1_partial_hd_256);
                for slot in 0..5u64 {
                    cmd.set_kernel_buffer(slot, Some(&**arena), 0);
                }
                for (i, off) in (48..=88usize).step_by(4).enumerate() {
                    cmd.set_kernel_buffer(
                        5 + i as u64,
                        Some(&**constants_buf),
                        (cb_off + off) as u64,
                    );
                }
                cmd.set_kernel_buffer(16, Some(&**constants_buf), cb_off as u64);
                cmd.set_kernel_buffer(17, Some(scr), 0);
                cmd.set_kernel_buffer(18, Some(&**constants_buf), (cb_off + 92) as u64);
                cmd.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*batch as u64) * (*heads as u64) * (n_part as u64),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
                let c1 = icb.indirect_compute_command_at_index((cmd_idx + 1) as u64);
                c1.set_barrier();
                c1.set_compute_pipeline_state(&k.sdpa_decode_m1_combine_256);
                c1.set_kernel_buffer(0, Some(scr), 0);
                c1.set_kernel_buffer(1, Some(&**arena), 0);
                c1.set_kernel_buffer(2, Some(&**constants_buf), (cb_off + 48) as u64);
                c1.set_kernel_buffer(3, Some(&**constants_buf), (cb_off + 52) as u64);
                c1.set_kernel_buffer(4, Some(&**constants_buf), (cb_off + 92) as u64);
                c1.set_kernel_buffer(5, Some(&**constants_buf), (cb_off + 56) as u64);
                c1.set_kernel_buffer(6, Some(&**constants_buf), (cb_off + 60) as u64);
                c1.set_kernel_buffer(7, Some(&**constants_buf), (cb_off + 76) as u64);
                c1.set_kernel_buffer(8, Some(&**constants_buf), cb_off as u64);
                c1.concurrent_dispatch_threadgroups(
                    MTLSize {
                        width: (*batch as u64) * (*heads as u64),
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
            resources.borrow_mut().push(scr);
        }
        _ => {} // Caller filtered via is_icb_compatible.
    }
}
