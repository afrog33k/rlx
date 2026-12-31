// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `RocmExecutable` — sister to `rlx-cuda::CudaExecutable`.
//!
//! Full IR walk, memory plan, Step emission, and HIP kernel dispatch
//! mirroring `rlx-cuda` with `HipBuffer` / hipBLAS / MIOpen types.

#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::sync::Arc;

use rlx_ir::{Graph, NodeId};

use std::sync::Mutex;

use crate::arena::Arena;
use crate::device::RocmContext;
use crate::hip::HipBuffer;
use crate::hipblas::HipblasContext;
use crate::hipblaslt::HipblasLtContext;
use crate::host_staging::F32HostSlot;
use crate::miopen::MiopenContext;

const MIOPEN_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
const HIPBLASLT_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

mod helpers;
mod step;

pub(crate) use helpers::*;
pub(crate) use step::*;

mod compile;
mod fill;
mod output;
mod run;
mod set;
mod stream_order;

// ── Modes ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompileMode {
    #[default]
    Jit,
    Aot,
}

/// `Stream` (default single-stream dispatch). `Graph` captures the
/// schedule into a hipGraph on first run and replays it on subsequent
/// runs — eliminates per-launch dispatch overhead. `Eager` is a
/// one-shot compile + run + drop helper. `MultiStream(n)` allocates a
/// pool of `n` streams and runs independent elementwise and shape steps on
/// them; the others run in order on the default stream (`stream_order`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecMode {
    #[default]
    Stream,
    Graph,
    Eager,
    MultiStream(usize),
}

/// Device-resident KV + conv snapshot across prefill chunks or prefill->decode handoff.
pub struct ResidentKvConvState {
    pub k_buf: HipBuffer<f32>,
    pub v_buf: HipBuffer<f32>,
    pub conv_bufs: [HipBuffer<f32>; 4],
    pub visits: usize,
    pub filled: usize,
    pub kvd: usize,
    pub h: usize,
}

// ── RocmExecutable ────────────────────────────────────────────────────

pub struct RocmExecutable {
    pub(crate) ctx: Arc<RocmContext>,
    /// hipBLAS handle bound to the same default stream as `ctx`. Used
    /// for plain matmul (no fused bias/activation); falls back to the
    /// custom kernel when libhipblas isn't available.
    pub(crate) blas: Option<Arc<Mutex<HipblasContext>>>,
    /// hipBLASLt handle for fused matmul + bias + relu/gelu. Falls
    /// back to plain sgemm + matmul_epilogue.cu when unavailable.
    pub(crate) blas_lt: Option<Arc<HipblasLtContext>>,
    /// 4 MiB scratch workspace for hipBLASLt heuristic-selected algos.
    pub(crate) blas_lt_workspace: Option<HipBuffer<u8>>,
    /// MIOpen handle for conv2d. Falls back to the custom direct-conv
    /// kernel when libMIOpen isn't available.
    pub(crate) dnn: Option<Arc<MiopenContext>>,
    /// Scratch workspace for MIOpen-selected conv algorithms (32 MiB
    /// — same shape as rlx-cuda's cuDNN workspace).
    pub(crate) dnn_workspace: Option<HipBuffer<u8>>,
    /// Run 3-D convolutions with f16 input and filter (f32 accumulation and
    /// output), converting at the f32 arena's boundary. See
    /// [`Self::set_conv_f16`].
    pub(crate) conv_f16: bool,
    /// Half scratch for [`Self::conv_f16`]: one conv's input and filter,
    /// sized for the largest at `set_conv_f16`.
    pub(crate) conv_half_scratch: Option<HipBuffer<u16>>,
    /// Byte offset in the f32 arena for GGUF dequant scratch (0 = none).
    pub(crate) dequant_scratch_off: usize,
    pub(crate) graph: Graph,
    pub(crate) arena: Arena,
    pub(crate) schedule: Vec<Step>,
    /// Schedule indices that materialise a static weight pack (`Concat` over
    /// `Param`s — the fused QKV / gate+up weights). Invariant across runs, so
    /// they are launched once and skipped after. See `compile.rs` for the two
    /// conditions that make skipping sound.
    pub(crate) static_once_steps: std::collections::HashSet<usize>,
    /// Whether those steps have run at least once, i.e. the skip is armed.
    /// Cleared by any `set_param*`, or a re-bound weight would never reach the
    /// pack and the GEMM would silently use stale weights.
    pub(crate) static_once_done: bool,
    pub(crate) input_offsets: HashMap<String, NodeId>,
    pub(crate) param_offsets: HashMap<String, NodeId>,
    pub(crate) meta_buffers: Vec<HipBuffer<u32>>,
    pub(crate) exec_mode: ExecMode,
    pub(crate) half_act_scratch: Option<HipBuffer<u16>>,
    /// Captured hipGraphExec from `ExecMode::Graph`'s first-run
    /// capture; replayed via `hipGraphLaunch` on subsequent runs.
    pub(crate) captured_graph: Option<crate::hip::HipGraphExec>,
    /// `ExecMode::Graph` runs the schedule once uncaptured before it records, so whatever a
    /// step allocates on first use (a hipBLAS workspace, a kernel's module) exists before the
    /// capture rather than inside it.
    pub(crate) capture_warm_done: bool,
    /// Stream pool for `ExecMode::MultiStream(n)`. Empty otherwise.
    /// Each entry was created via `hipStreamCreate` and gets dropped
    /// when this struct is dropped.
    pub(crate) streams: Vec<crate::hip::HipStream>,
    /// Active-extent hint (PLAN L1). Mirrors rlx-cuda — bypasses
    /// hipGraph capture (recorded at full extent) when set + every
    /// step in the safe set.
    pub(crate) active_extent: Option<(usize, usize)>,
    /// Pinned or pageable host slots for output download.
    pub(crate) output_staging: Vec<F32HostSlot>,
    /// Pinned input staging when `RLX_ROCM_PINNED_IO=1` or graph mode.
    pub(crate) input_staging: HashMap<String, F32HostSlot>,
    /// Persistent KV inputs (host mirror + device upload each run).
    gpu_handles: HashMap<String, Vec<f32>>,
    /// Raw-byte resident GPU handles (`I8`/`U8` quantized KV codes & scales).
    gpu_byte_handles: HashMap<String, Vec<u8>>,
    gpu_handle_feeds: HashMap<String, usize>,
    /// Resident-KV row feeds: `output_index` per `past_k/v` handle. `feed_kv_row`
    /// copies one row (the new token) from that output into the handle in-arena.
    kv_row_feeds: HashMap<String, usize>,
    /// Handles updated in place in the arena by `feed_kv_row` (device D2D) — they
    /// must NOT be re-uploaded from the (now-stale) host mirror in `stage_gpu_handle_inputs`.
    gpu_handle_resident: std::collections::HashSet<String>,
    /// Input handles mutated in place by device kernels (`qwen4_carried_conv1d_ring`,
    /// `qwen4_gdn_lazy`); promote to `gpu_handle_resident` after first upload.
    in_place_handles: std::collections::HashSet<String>,
    /// When set, only these output indices (+ feed outputs) are read back from device.
    pending_read_indices: Option<Vec<usize>>,
    /// Graph input names in declaration order (parallel to `input_slots`).
    input_slot_names: Vec<String>,
    /// Graph inputs in declaration order: `(arena_byte_offset, max_f32_elems)`.
    input_slots: Vec<(usize, usize)>,
    /// Host readback layout: `(byte_offset_in_host_arena, f32_elems)` per graph output.
    output_slots: Vec<(usize, usize)>,
    /// Pageable host mirror for `run_slots` / `arena_ptr` (not the GPU arena).
    host_arena: Vec<f32>,
    /// Runtime-mutable RNG policy for in-graph random ops.
    rng: std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    /// Per-MoE-layer GPU residency mask (hot experts). When set, the plain
    /// `GroupedMatmul` step computes the hot (resident) experts on-device and
    /// offloads the cold (non-resident) experts to the host via
    /// `rlx_gpu_host::run_moe_cold_experts_from_arena` — the hot-on-GPU /
    /// cold-on-CPU split. Layer index = (plain-GroupedMatmul ordinal) / 3.
    moe_resident_layers: Option<Vec<std::sync::Arc<[bool]>>>,
    /// Merged (union) residency mask, used when no per-layer table is set.
    moe_resident_merged: Option<std::sync::Arc<[bool]>>,
    /// Cached device descriptor table `[src_row, dst_row, cap, kv_heads, is_swa]` for `feed_kv_slots`.
    kv_slot_desc_cache: Option<(Vec<[u32; 5]>, HipBuffer<u32>)>,
    /// Shared compile-time-allocated scratch for `Qwen4QsaAppendAndSelect` scores.
    pub(crate) qsa_scores_scratch: Option<HipBuffer<f32>>,
}

impl RocmExecutable {
    fn row_copy_is_self_alias(same_graph: bool, in_id: NodeId, out_id: NodeId) -> bool {
        same_graph && in_id == out_id
    }

    /// Run this graph's 3-D convolutions reading f16 (half the bytes;
    /// ~1e-3 relative error, as f16 storage gives): each conv converts its
    /// input and filter into a half buffer and `conv3d_cot_h` reads them,
    /// accumulating and writing f32. Ungrouped, at most 27 taps; others stay
    /// f32. Call before the first run.
    pub fn set_conv_f16(&mut self, on: bool) {
        self.conv_f16 = on;
        self.conv_half_scratch = None;
        if !on {
            return;
        }
        let need = self
            .schedule
            .iter()
            .filter_map(|s| match s {
                Step::Conv3d {
                    n,
                    c_in,
                    c_out,
                    d,
                    h,
                    w,
                    kd,
                    kh,
                    kw,
                    groups,
                    ..
                } => Some(
                    (*n * *c_in * *d * *h * *w) as usize
                        + (*c_out * (*c_in / (*groups).max(1)) * *kd * *kh * *kw) as usize,
                ),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        if need > 0 {
            self.conv_half_scratch = HipBuffer::<u16>::alloc_zeros(&self.ctx.runtime, need).ok();
        }
    }

    /// Install a per-MoE-layer GPU residency table (hot experts). Enables the
    /// hot-on-GPU / cold-on-CPU split in the plain `GroupedMatmul` step.
    pub fn set_moe_resident_experts_per_layer(&mut self, masks: &[&[bool]]) {
        self.moe_resident_merged = None;
        self.moe_resident_layers = Some(masks.iter().map(|m| std::sync::Arc::from(*m)).collect());
    }

    /// Install a merged (union) residency mask applied to every MoE layer.
    pub fn set_moe_resident_experts(&mut self, mask: &[bool]) {
        self.moe_resident_layers = None;
        self.moe_resident_merged = Some(std::sync::Arc::from(mask));
    }

    /// Residency mask for MoE `layer` (per-layer table, else merged, else none).
    fn moe_resident_for_layer(&self, layer: usize) -> Option<std::sync::Arc<[bool]>> {
        if let Some(layers) = self.moe_resident_layers.as_ref() {
            return layers.get(layer).cloned();
        }
        self.moe_resident_merged.clone()
    }

    pub fn set_rng(&mut self, rng: rlx_ir::RngOptions) {
        // A captured hipGraph bakes the Philox seed / backend into kernel args,
        // so a policy change must drop (and destroy) the capture: the next run
        // re-captures or falls back to eager under the new policy, matching
        // eager dispatch which re-reads the policy every run.
        let changed = *self.rng.read().expect("rng lock") != rng;
        if changed {
            if let Some(g) = self.captured_graph.take() {
                // SAFETY: `g` is a live hipGraphExec captured by this
                // executable; destroy it before dropping the handle (mirrors
                // `Drop`).
                unsafe {
                    let _ = (self.ctx.runtime.hip_graph_exec_destroy)(g);
                }
            }
        }
        *self.rng.write().expect("rng lock") = rng;
    }

    pub fn rng(&self) -> rlx_ir::RngOptions {
        *self.rng.read().expect("rng lock")
    }
}

pub(crate) fn kv_commit_fits(
    visits: usize,
    seq: usize,
    keep1: usize,
    ctx: usize,
    at: usize,
    kvd: usize,
    out_cap: usize,
    in_cap: usize,
) -> bool {
    visits > 0
        && seq > 0
        && keep1 > 0
        && kvd > 0
        && at.checked_add(keep1).is_some_and(|end| end <= ctx)
        && out_cap >= visits.saturating_mul(seq).saturating_mul(kvd)
        && in_cap >= visits.saturating_mul(ctx).saturating_mul(kvd)
}

pub(crate) fn conv_rollback_fits(
    visits: usize,
    rows: usize,
    keep1: usize,
    c: usize,
    out_cap: usize,
    in_cap: usize,
) -> bool {
    visits > 0
        && rows > 0
        && c > 0
        && keep1.checked_add(3).is_some_and(|end| end <= rows)
        && out_cap >= visits.saturating_mul(rows).saturating_mul(c)
        && in_cap >= visits.saturating_mul(3).saturating_mul(c)
}

impl Drop for RocmExecutable {
    fn drop(&mut self) {
        unsafe {
            if let Some(g) = self.captured_graph.take() {
                let _ = (self.ctx.runtime.hip_graph_exec_destroy)(g);
            }
            for s in self.streams.drain(..) {
                let _ = (self.ctx.runtime.hip_stream_destroy)(s);
            }
        }
    }
}

impl RocmExecutable {
    /// One-shot eager run.
    pub fn eager(graph: Graph, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        let mut exec = Self::compile_with(graph, CompileMode::Jit, ExecMode::Eager);
        exec.run(inputs)
    }

    /// Host buffer base for reading outputs after [`Self::run_slots`].
    /// Offsets in the returned slot pairs are **byte** offsets into this buffer.
    pub fn arena_ptr(&self) -> *const u8 {
        self.host_arena.as_ptr() as *const u8
    }

    pub(crate) fn upload_slot_inputs(&mut self, inputs: &[&[f32]]) {
        let rt = &self.ctx.runtime;
        let arena_base = self.arena.buffer.ptr;
        for (i, data) in inputs.iter().enumerate() {
            let Some(&(byte_off, max_elems)) = self.input_slots.get(i) else {
                break;
            };
            let off_f32 = byte_off / 4;
            let len = data.len().min(max_elems);
            if len == 0 {
                continue;
            }
            let dst = arena_base + (off_f32 as u64) * 4;
            if let Some(name) = self.input_slot_names.get(i) {
                if let Some(host) = self.input_staging.get_mut(name.as_str()) {
                    host.copy_from_host(&data[..len]);
                    host.htod(rt, dst, len)
                        .expect("rlx-rocm: pinned slot input upload failed");
                    continue;
                }
            }
            unsafe {
                let _ = (rt.hip_memcpy_htod)(
                    dst,
                    data.as_ptr() as *const _,
                    len * std::mem::size_of::<f32>(),
                );
            }
        }
    }

    pub(crate) fn pack_host_arena(&mut self) {
        let plan = self.readback_plan();
        for &i in &plan {
            if i >= self.output_staging.len() || i >= self.output_slots.len() {
                continue;
            }
            let (byte_off, n) = self.output_slots[i];
            if n == 0 {
                continue;
            }
            let start = byte_off / 4;
            let end = start + n;
            if end <= self.host_arena.len() {
                self.output_staging[i].copy_into(&mut self.host_arena[start..end]);
            }
        }
    }

    pub(crate) fn all_safe_for_active(&self) -> bool {
        self.schedule.iter().all(|s| s.safe_for_active_extent())
    }

    pub fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        if !self.input_offsets.contains_key(name) {
            return false;
        }
        // Rebinding re-seeds the handle from host → it is no longer resident-only.
        self.gpu_handle_resident.remove(name);
        self.gpu_byte_handles.remove(name);
        self.gpu_handles.insert(name.to_string(), data.to_vec());
        true
    }

    pub fn bind_gpu_handle_bytes(&mut self, name: &str, data: &[u8]) -> bool {
        let Some(&id) = self.input_offsets.get(name) else {
            return false;
        };
        if !self.arena.has(id) || data.len() > self.arena.len_of(id) {
            return false;
        }
        self.gpu_handle_resident.remove(name);
        self.gpu_handles.remove(name);
        self.gpu_byte_handles
            .insert(name.to_string(), data.to_vec());
        true
    }

    /// Zero-initialize a graph input slot directly on the device without host staging or H2D.
    pub fn prepare_resident_gpu_handle(&mut self, name: &str) -> bool {
        let Some(&id) = self.input_offsets.get(name) else {
            return false;
        };
        if !self.arena.has(id) {
            return false;
        }
        let ptr = self.arena.buffer.ptr + self.arena.offset(id) as u64;
        let bytes = self.arena.len_of(id);
        if self.ctx.runtime.memset_zero(ptr, bytes).is_err() {
            return false;
        }
        self.gpu_handle_resident.insert(name.to_string());
        self.gpu_byte_handles.remove(name);
        self.gpu_handles.insert(name.to_string(), Vec::new());
        true
    }

    /// Register a resident-KV row feed (see [`Self::feed_kv_row`]).
    pub fn register_kv_row_feed(&mut self, handle_name: &str, output_index: usize) {
        self.kv_row_feeds
            .insert(handle_name.to_string(), output_index);
    }

    /// Device-side D2D copy of one KV row (the new token, output row `src_row`) from
    /// each registered decode output into its resident `past_k/v` handle, in the
    /// arena — no host round-trip, keeping 64-bit byte offsets so arenas >16 GiB work.
    pub fn feed_kv_row(&mut self, src_row: usize, dst_row: usize, row_elems: usize) {
        if row_elems == 0 {
            return;
        }
        let stream = self.ctx.default_stream;
        let feeds: Vec<(String, usize)> = self
            .kv_row_feeds
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        for (name, out_idx) in &feeds {
            let Some(&in_id) = self.input_offsets.get(name.as_str()) else {
                continue;
            };
            if *out_idx >= self.graph.outputs.len() {
                continue;
            }
            let out_id = self.graph.outputs[*out_idx];
            if in_id == out_id || !self.arena.has(in_id) || !self.arena.has(out_id) {
                continue;
            }
            let base_out = self.arena.offset(out_id) / 4;
            let base_in = self.arena.offset(in_id) / 4;
            let rel_src = src_row * row_elems;
            let rel_dst = dst_row * row_elems;
            let cap_in = self.arena.len_of(in_id) / 4;
            let cap_out = self.arena.len_of(out_id) / 4;
            if rel_src + row_elems > cap_out || rel_dst + row_elems > cap_in {
                continue;
            }
            let src = self.arena.buffer.ptr + ((base_out + rel_src) * 4) as u64;
            let dst = self.arena.buffer.ptr + ((base_in + rel_dst) * 4) as u64;
            let r = unsafe {
                if let Some(dtod_async) = self.ctx.runtime.hip_memcpy_dtod_async {
                    dtod_async(dst, src, row_elems * 4, stream)
                } else {
                    (self.ctx.runtime.hip_memcpy_dtod)(dst, src, row_elems * 4)
                }
            };
            if r.ok().is_err() {
                panic!("rlx-rocm: feed_kv_row: hipMemcpyDtoD of {row_elems} f32 failed: {r:?}");
            }
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name.clone(), Vec::new());
        }
        if self.ctx.runtime.hip_memcpy_dtod_async.is_none() {
            unsafe {
                let _ = (self.ctx.runtime.hip_stream_sync)(stream);
            }
        }
    }

    /// Async D2D copy of `[src_elem .. src_elem + elem_len]` from
    /// `outputs[output_index]` into `[dst_elem .. dst_elem + elem_len]` of a
    /// resident input handle `input_name`. Returns `false` if handles or
    /// bounds are invalid.
    pub fn copy_output_to_handle(
        &mut self,
        input_name: &str,
        output_index: usize,
        src_elem: usize,
        dst_elem: usize,
        elem_len: usize,
    ) -> bool {
        let Some(&in_id) = self.input_offsets.get(input_name) else {
            return false;
        };
        let Some(&out_id) = self.graph.outputs.get(output_index) else {
            return false;
        };
        if in_id == out_id || !self.arena.has(in_id) || !self.arena.has(out_id) {
            return false;
        }
        if elem_len == 0 {
            self.gpu_handle_resident.insert(input_name.to_string());
            self.gpu_handles.insert(input_name.to_string(), Vec::new());
            return true;
        }
        let cap_in = self.arena.len_of(in_id) / 4;
        let cap_out = self.arena.len_of(out_id) / 4;
        if src_elem + elem_len > cap_out || dst_elem + elem_len > cap_in {
            return false;
        }
        let src = self.arena.buffer.ptr + ((self.arena.offset(out_id) / 4 + src_elem) * 4) as u64;
        let dst = self.arena.buffer.ptr + ((self.arena.offset(in_id) / 4 + dst_elem) * 4) as u64;
        let bytes = elem_len * 4;
        let stream = self.ctx.default_stream;
        let r = unsafe {
            if let Some(dtod_async) = self.ctx.runtime.hip_memcpy_dtod_async {
                dtod_async(dst, src, bytes, stream)
            } else {
                (self.ctx.runtime.hip_memcpy_dtod)(dst, src, bytes)
            }
        };
        if r.ok().is_err() {
            return false;
        }
        if self.ctx.runtime.hip_memcpy_dtod_async.is_none() {
            unsafe {
                let _ = (self.ctx.runtime.hip_stream_sync)(stream);
            }
        }
        self.gpu_handle_resident.insert(input_name.to_string());
        self.gpu_handles.insert(input_name.to_string(), Vec::new());
        true
    }

    fn handle_pair(&self, name: &str, out_idx: usize) -> Option<(u64, u64, usize, usize)> {
        let &in_id = self.input_offsets.get(name)?;
        let out_id = *self.graph.outputs.get(out_idx)?;
        if in_id == out_id || !self.arena.has(in_id) || !self.arena.has(out_id) {
            return None;
        }
        let base = self.arena.buffer.ptr;
        let src = base + self.arena.offset(out_id) as u64;
        let dst = base + self.arena.offset(in_id) as u64;
        Some((
            src,
            dst,
            self.arena.len_of(out_id) / 4,
            self.arena.len_of(in_id) / 4,
        ))
    }

    pub fn commit_kv_batch(
        &mut self,
        names: (&str, &str),
        visits: usize,
        seq: usize,
        keep1: usize,
        ctx: usize,
        at: usize,
        kvd: usize,
    ) -> bool {
        if visits == 0 || seq == 0 || keep1 == 0 || kvd == 0 || at + keep1 > ctx {
            return false;
        }
        let (Some(&k_out), Some(&v_out)) = (
            self.kv_row_feeds.get(names.0),
            self.kv_row_feeds.get(names.1),
        ) else {
            return false;
        };
        let (Some((ks, kd, koc, kic)), Some((vs, vd, voc, vic))) = (
            self.handle_pair(names.0, k_out),
            self.handle_pair(names.1, v_out),
        ) else {
            return false;
        };
        if koc < visits * seq * kvd
            || voc < visits * seq * kvd
            || kic < visits * ctx * kvd
            || vic < visits * ctx * kvd
        {
            return false;
        }
        debug_assert!(kv_commit_fits(visits, seq, keep1, ctx, at, kvd, koc, kic));
        debug_assert!(kv_commit_fits(visits, seq, keep1, ctx, at, kvd, voc, vic));
        let stream = self.ctx.default_stream;
        let launched_ok = if crate::fused_ops_hook::is_available() {
            crate::fused_ops_hook::kv_commit_batch(
                stream,
                ks,
                vs,
                kd,
                vd,
                visits as i32,
                seq as i32,
                keep1 as i32,
                ctx as i32,
                at as i32,
                kvd as i32,
            ) == 0
        } else {
            false
        };
        if !launched_ok {
            let row_bytes = keep1 * kvd * std::mem::size_of::<f32>();
            for v in 0..visits {
                let s_off = (v * seq * kvd * 4) as u64;
                let d_off = ((v * ctx + at) * kvd * 4) as u64;
                let r1 = unsafe {
                    (self.ctx.runtime.hip_memcpy_dtod)(kd + d_off, ks + s_off, row_bytes)
                };
                let r2 = unsafe {
                    (self.ctx.runtime.hip_memcpy_dtod)(vd + d_off, vs + s_off, row_bytes)
                };
                if r1.ok().is_err() || r2.ok().is_err() {
                    return false;
                }
            }
        }
        for name in [names.0, names.1] {
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        unsafe {
            let _ = (self.ctx.runtime.hip_stream_sync)(stream);
        }
        true
    }

    pub fn export_resident_kv_conv(
        &self,
        k_is_input: bool,
        k_name_or_out: (&str, usize),
        v_name_or_out: (&str, usize),
        conv_names: [&str; 4],
        conv_out_base: usize,
        visits: usize,
        src_slots: usize,
        filled: usize,
        kvd: usize,
        h: usize,
    ) -> Option<ResidentKvConvState> {
        if visits == 0 || filled == 0 || kvd == 0 || h == 0 {
            return None;
        }
        let need_kv = visits.checked_mul(filled)?.checked_mul(kvd)?;
        let src_need = if k_is_input {
            if src_slots < filled {
                return None;
            }
            visits.checked_mul(src_slots)?.checked_mul(kvd)?
        } else {
            need_kv
        };
        let (ks, vs) = if k_is_input {
            let &ki = self.input_offsets.get(k_name_or_out.0)?;
            let &vi = self.input_offsets.get(v_name_or_out.0)?;
            if !self.arena.has(ki)
                || !self.arena.has(vi)
                || self.arena.len_of(ki) < src_need * 4
                || self.arena.len_of(vi) < src_need * 4
            {
                return None;
            }
            (
                self.arena.buffer.ptr + self.arena.offset(ki) as u64,
                self.arena.buffer.ptr + self.arena.offset(vi) as u64,
            )
        } else {
            let ko = *self.graph.outputs.get(k_name_or_out.1)?;
            let vo = *self.graph.outputs.get(v_name_or_out.1)?;
            if !self.arena.has(ko)
                || !self.arena.has(vo)
                || self.arena.len_of(ko) < src_need * 4
                || self.arena.len_of(vo) < src_need * 4
            {
                return None;
            }
            (
                self.arena.buffer.ptr + self.arena.offset(ko) as u64,
                self.arena.buffer.ptr + self.arena.offset(vo) as u64,
            )
        };
        let k_buf = HipBuffer::<f32>::alloc_uninit(&self.ctx.runtime, need_kv).ok()?;
        let v_buf = HipBuffer::<f32>::alloc_uninit(&self.ctx.runtime, need_kv).ok()?;
        let stream = self.ctx.default_stream;
        if !k_is_input || src_slots == filled {
            let bytes = need_kv * std::mem::size_of::<f32>();
            unsafe {
                (self.ctx.runtime.hip_memcpy_dtod)(k_buf.ptr, ks, bytes)
                    .ok()
                    .ok()?;
                (self.ctx.runtime.hip_memcpy_dtod)(v_buf.ptr, vs, bytes)
                    .ok()
                    .ok()?;
            }
        } else {
            let launched_ok = crate::fused_ops_hook::is_available()
                && crate::fused_ops_hook::kv_commit_batch(
                    stream,
                    ks,
                    vs,
                    k_buf.ptr,
                    v_buf.ptr,
                    visits as i32,
                    src_slots as i32,
                    filled as i32,
                    filled as i32,
                    0,
                    kvd as i32,
                ) == 0;
            if !launched_ok {
                let row_bytes = filled * kvd * std::mem::size_of::<f32>();
                for v in 0..visits {
                    let s_off = (v * src_slots * kvd * 4) as u64;
                    let d_off = (v * filled * kvd * 4) as u64;
                    unsafe {
                        (self.ctx.runtime.hip_memcpy_dtod)(
                            k_buf.ptr + d_off,
                            ks + s_off,
                            row_bytes,
                        )
                        .ok()
                        .ok()?;
                        (self.ctx.runtime.hip_memcpy_dtod)(
                            v_buf.ptr + d_off,
                            vs + s_off,
                            row_bytes,
                        )
                        .ok()
                        .ok()?;
                    }
                }
            }
        }
        let mut conv_vec: Vec<HipBuffer<f32>> = Vec::with_capacity(4);
        for s in 0..4 {
            let c = if s < 2 { kvd } else { h };
            let elems = visits * 3 * c;
            let bytes = elems * std::mem::size_of::<f32>();
            let node_id = if self.gpu_handle_resident.contains(conv_names[s]) {
                *self.input_offsets.get(conv_names[s])?
            } else {
                *self.graph.outputs.get(conv_out_base + s)?
            };
            if !self.arena.has(node_id) || self.arena.len_of(node_id) < bytes {
                return None;
            }
            let src = self.arena.buffer.ptr + self.arena.offset(node_id) as u64;
            let dst = HipBuffer::<f32>::alloc_uninit(&self.ctx.runtime, elems).ok()?;
            unsafe {
                (self.ctx.runtime.hip_memcpy_dtod)(dst.ptr, src, bytes)
                    .ok()
                    .ok()?;
            }
            conv_vec.push(dst);
        }
        unsafe {
            let _ = (self.ctx.runtime.hip_stream_sync)(stream);
        }
        let conv_bufs: [HipBuffer<f32>; 4] = conv_vec.try_into().ok()?;
        Some(ResidentKvConvState {
            k_buf,
            v_buf,
            conv_bufs,
            visits,
            filled,
            kvd,
            h,
        })
    }

    pub fn import_resident_kv_conv(
        &mut self,
        state: &ResidentKvConvState,
        k_name: &str,
        v_name: &str,
        conv_names: [&str; 4],
        dst_slots: usize,
        zero_tail: bool,
    ) -> bool {
        if dst_slots < state.filled {
            return false;
        }
        let Some(&ki) = self.input_offsets.get(k_name) else {
            return false;
        };
        let Some(&vi) = self.input_offsets.get(v_name) else {
            return false;
        };
        if !self.arena.has(ki) || !self.arena.has(vi) {
            return false;
        }
        let dst_need_bytes = state.visits * dst_slots * state.kvd * std::mem::size_of::<f32>();
        if self.arena.len_of(ki) < dst_need_bytes || self.arena.len_of(vi) < dst_need_bytes {
            return false;
        }
        let mut conv_ids = [NodeId(0); 4];
        for s in 0..4 {
            let Some(&cid) = self.input_offsets.get(conv_names[s]) else {
                return false;
            };
            let c = if s < 2 { state.kvd } else { state.h };
            let want = state.visits * 3 * c * std::mem::size_of::<f32>();
            if !self.arena.has(cid) || self.arena.len_of(cid) < want {
                return false;
            }
            conv_ids[s] = cid;
        }
        let kd = self.arena.buffer.ptr + self.arena.offset(ki) as u64;
        let vd = self.arena.buffer.ptr + self.arena.offset(vi) as u64;
        if zero_tail && dst_slots > state.filled {
            if self
                .ctx
                .runtime
                .memset_zero(kd, self.arena.len_of(ki))
                .is_err()
                || self
                    .ctx
                    .runtime
                    .memset_zero(vd, self.arena.len_of(vi))
                    .is_err()
            {
                return false;
            }
        }
        let stream = self.ctx.default_stream;
        if dst_slots == state.filled {
            let bytes = state.visits * state.filled * state.kvd * std::mem::size_of::<f32>();
            unsafe {
                if (self.ctx.runtime.hip_memcpy_dtod)(kd, state.k_buf.ptr, bytes)
                    .ok()
                    .is_err()
                    || (self.ctx.runtime.hip_memcpy_dtod)(vd, state.v_buf.ptr, bytes)
                        .ok()
                        .is_err()
                {
                    return false;
                }
            }
        } else {
            let launched_ok = crate::fused_ops_hook::is_available()
                && crate::fused_ops_hook::kv_commit_batch(
                    stream,
                    state.k_buf.ptr,
                    state.v_buf.ptr,
                    kd,
                    vd,
                    state.visits as i32,
                    state.filled as i32,
                    state.filled as i32,
                    dst_slots as i32,
                    0,
                    state.kvd as i32,
                ) == 0;
            if !launched_ok {
                let row_bytes = state.filled * state.kvd * std::mem::size_of::<f32>();
                for v in 0..state.visits {
                    let s_off = (v * state.filled * state.kvd * 4) as u64;
                    let d_off = (v * dst_slots * state.kvd * 4) as u64;
                    unsafe {
                        if (self.ctx.runtime.hip_memcpy_dtod)(
                            kd + d_off,
                            state.k_buf.ptr + s_off,
                            row_bytes,
                        )
                        .ok()
                        .is_err()
                            || (self.ctx.runtime.hip_memcpy_dtod)(
                                vd + d_off,
                                state.v_buf.ptr + s_off,
                                row_bytes,
                            )
                            .ok()
                            .is_err()
                        {
                            return false;
                        }
                    }
                }
            }
        }
        for s in 0..4 {
            let c = if s < 2 { state.kvd } else { state.h };
            let bytes = state.visits * 3 * c * std::mem::size_of::<f32>();
            let dst = self.arena.buffer.ptr + self.arena.offset(conv_ids[s]) as u64;
            unsafe {
                if (self.ctx.runtime.hip_memcpy_dtod)(dst, state.conv_bufs[s].ptr, bytes)
                    .ok()
                    .is_err()
                {
                    return false;
                }
            }
        }
        for name in [k_name, v_name]
            .into_iter()
            .chain(conv_names.iter().copied())
        {
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        unsafe {
            let _ = (self.ctx.runtime.hip_stream_sync)(stream);
        }
        true
    }

    pub fn commit_conv_batch(
        &mut self,
        feeds: &[(&str, usize, usize)],
        visits: usize,
        rows: usize,
        keep1: usize,
    ) -> bool {
        if visits == 0 || rows == 0 || keep1 + 3 > rows || !crate::fused_ops_hook::is_available() {
            return false;
        }
        let stream = self.ctx.default_stream;
        let mut used: Vec<&str> = Vec::with_capacity(feeds.len());
        for &(name, out_idx, c) in feeds {
            if c == 0 {
                return false;
            }
            let Some((src, dst, oc, ic)) = self.handle_pair(name, out_idx) else {
                return false;
            };
            if !conv_rollback_fits(visits, rows, keep1, c, oc, ic) {
                return false;
            }
            let rc = crate::fused_ops_hook::conv_rollback_batch(
                stream,
                src,
                dst,
                visits as i32,
                rows as i32,
                keep1 as i32,
                c as i32,
            );
            if rc != 0 {
                return false;
            }
            used.push(name);
        }
        for name in used {
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        unsafe {
            let _ = (self.ctx.runtime.hip_stream_sync)(stream);
        }
        true
    }

    /// Batched D2D scatter of all KV slots across `n_tokens` in one kernel launch per
    /// registered feed (`K_STATE` and `V_STATE`). Returns `false` if handles/bounds
    /// cannot be satisfied cleanly so the caller can fall back to `feed_kv_row`.
    pub fn feed_kv_slots(
        &mut self,
        slots5: &[[u32; 5]],
        pos: usize,
        n_tokens: usize,
        row_elems: usize,
    ) -> bool {
        if n_tokens == 0 || row_elems == 0 {
            return true;
        }
        if slots5.is_empty() || self.kv_row_feeds.is_empty() {
            return false;
        }
        let mut pairs: Vec<(u64, u64)> = Vec::with_capacity(self.kv_row_feeds.len());
        let mut newly_resident: Vec<String> = Vec::new();
        for (name, &out_idx) in &self.kv_row_feeds {
            let Some(&in_id) = self.input_offsets.get(name.as_str()) else {
                return false;
            };
            if out_idx >= self.graph.outputs.len() {
                return false;
            }
            let out_id = self.graph.outputs[out_idx];
            if in_id == out_id || !self.arena.has(in_id) || !self.arena.has(out_id) {
                return false;
            }
            let cap_in = self.arena.len_of(in_id) / 4;
            let cap_out = self.arena.len_of(out_id) / 4;
            for &[src_row, dst_row, cap, kv_heads, flags] in slots5 {
                if cap == 0 || kv_heads == 0 {
                    return false;
                }
                let max_srow = src_row as usize + n_tokens * kv_heads as usize;
                if max_srow * row_elems > cap_out {
                    return false;
                }
                let is_swa = (flags & 1) != 0;
                let tok_maj = (flags & 2) != 0;
                let max_p = if is_swa {
                    cap as usize - 1
                } else {
                    pos + n_tokens - 1
                };
                let max_drow = if tok_maj {
                    dst_row as usize + max_p * kv_heads as usize + (kv_heads as usize - 1)
                } else {
                    dst_row as usize + (kv_heads as usize - 1) * (cap as usize) + max_p
                };
                if (max_drow + 1) * row_elems > cap_in {
                    return false;
                }
            }
            pairs.push((
                (self.arena.offset(out_id) / 4) as u64,
                (self.arena.offset(in_id) / 4) as u64,
            ));
            if !self.gpu_handle_resident.contains(name.as_str()) {
                newly_resident.push(name.clone());
            }
        }
        let cache_hit = self
            .kv_slot_desc_cache
            .as_ref()
            .is_some_and(|(cached, _)| cached.as_slice() == slots5);
        if !cache_hit {
            let mut flat = Vec::with_capacity(slots5.len() * 5);
            for s in slots5 {
                flat.extend_from_slice(s);
            }
            let Ok(dev) = HipBuffer::<u32>::alloc_zeros(&self.ctx.runtime, flat.len()) else {
                return false;
            };
            let ok = unsafe {
                (self.ctx.runtime.hip_memcpy_htod)(
                    dev.ptr,
                    flat.as_ptr() as *const _,
                    std::mem::size_of_val(flat.as_slice()),
                )
                .ok()
                .is_ok()
            };
            if !ok {
                return false;
            }
            self.kv_slot_desc_cache = Some((slots5.to_vec(), dev));
        }
        let mut desc_ptr = self.kv_slot_desc_cache.as_ref().unwrap().1.ptr;
        let kernel = crate::kernels::copy_kv_slots_kernel(&self.ctx);
        let stream = self.ctx.default_stream;
        let mut arena_ptr = self.arena.buffer.ptr;
        let n_slots_u32 = slots5.len() as u32;
        let pos_u32 = pos as u32;
        let n_tok_u32 = n_tokens as u32;
        let row_u32 = row_elems as u32;
        for (src_base_f32, dst_base_f32) in pairs {
            crate::launch_kernel!(
                kernel,
                stream,
                (n_slots_u32, n_tok_u32, 1),
                (256, 1, 1),
                [
                    &mut arena_ptr,
                    &mut desc_ptr,
                    &n_slots_u32,
                    &src_base_f32,
                    &dst_base_f32,
                    &pos_u32,
                    &n_tok_u32,
                    &row_u32
                ]
            );
        }
        for name in newly_resident {
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name, Vec::new());
        }
        true
    }

    /// D2D copy named resident GPU handles from another `RocmExecutable` sharing the context,
    /// avoiding any D2H+H2D round-trip when switching chunk shapes.
    pub fn copy_gpu_handles_from(&mut self, src: &Self, names: &[&str]) -> bool {
        if !Arc::ptr_eq(&self.ctx, &src.ctx) || names.is_empty() {
            return false;
        }
        let mut copies: Vec<(u64, u64, usize)> = Vec::with_capacity(names.len());
        for &name in names {
            if !src.gpu_handle_resident.contains(name) {
                return false;
            }
            let Some(&src_id) = src.input_offsets.get(name) else {
                return false;
            };
            let Some(&dst_id) = self.input_offsets.get(name) else {
                return false;
            };
            if !(src.arena.has(src_id) && self.arena.has(dst_id)) {
                return false;
            }
            let src_bytes = src.arena.len_of(src_id);
            let dst_bytes = self.arena.len_of(dst_id);
            if src_bytes == 0 || src_bytes != dst_bytes {
                return false;
            }
            copies.push((
                src.arena.buffer.ptr + src.arena.offset(src_id) as u64,
                self.arena.buffer.ptr + self.arena.offset(dst_id) as u64,
                dst_bytes,
            ));
        }
        for (src_ptr, dst_ptr, bytes) in copies {
            let ok = unsafe {
                (self.ctx.runtime.hip_memcpy_dtod)(dst_ptr, src_ptr, bytes)
                    .ok()
                    .is_ok()
            };
            if !ok {
                return false;
            }
        }
        unsafe {
            let _ = (self.ctx.runtime.hip_stream_sync)(self.ctx.default_stream);
        }
        for &name in names {
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        true
    }

    /// D2D copy slices of `src`'s outputs into resident GPU input handles of `self`:
    /// each item is `(dst_input_name, dst_elem, src_out_idx, src_elem, elem_len)`.
    pub fn copy_outputs_to_handles_from(
        &mut self,
        src: &Self,
        items: &[(&str, usize, usize, usize, usize)],
    ) -> bool {
        if !Arc::ptr_eq(&self.ctx, &src.ctx) || items.is_empty() {
            return false;
        }
        let mut copies: Vec<(u64, u64, usize)> = Vec::with_capacity(items.len());
        for &(dst_name, dst_elem, src_out_idx, src_elem, elem_len) in items {
            let Some(&in_id) = self.input_offsets.get(dst_name) else {
                return false;
            };
            let Some(&out_id) = src.graph.outputs.get(src_out_idx) else {
                return false;
            };
            if !(self.arena.has(in_id) && src.arena.has(out_id)) {
                return false;
            }
            let cap_in = self.arena.len_of(in_id) / 4;
            let cap_out = src.arena.len_of(out_id) / 4;
            if src_elem + elem_len > cap_out || dst_elem + elem_len > cap_in {
                return false;
            }
            if elem_len > 0 {
                let src_ptr =
                    src.arena.buffer.ptr + ((src.arena.offset(out_id) / 4 + src_elem) * 4) as u64;
                let dst_ptr =
                    self.arena.buffer.ptr + ((self.arena.offset(in_id) / 4 + dst_elem) * 4) as u64;
                copies.push((src_ptr, dst_ptr, elem_len * 4));
            }
        }
        let stream = self.ctx.default_stream;
        if self.ctx.runtime.hip_memcpy_dtod_async.is_none() {
            unsafe {
                let _ = (self.ctx.runtime.hip_stream_sync)(stream);
            }
        }
        for (src_ptr, dst_ptr, bytes) in copies {
            let r = unsafe {
                if let Some(dtod_async) = self.ctx.runtime.hip_memcpy_dtod_async {
                    dtod_async(dst_ptr, src_ptr, bytes, stream)
                } else {
                    (self.ctx.runtime.hip_memcpy_dtod)(dst_ptr, src_ptr, bytes)
                }
            };
            if r.ok().is_err() {
                return false;
            }
        }
        if self.ctx.runtime.hip_memcpy_dtod_async.is_none() {
            unsafe {
                let _ = (self.ctx.runtime.hip_stream_sync)(stream);
            }
        }
        for &(dst_name, _, _, _, _) in items {
            self.gpu_handle_resident.insert(dst_name.to_string());
            self.gpu_handles.insert(dst_name.to_string(), Vec::new());
        }
        true
    }

    /// Read one `row_inner`-wide row from output `out_idx` of the last run (a D2H of
    /// just that row). Caller must ensure the run has synced.
    pub fn read_output_row(
        &self,
        out_idx: usize,
        row: usize,
        row_inner: usize,
    ) -> Option<Vec<f32>> {
        if row_inner == 0 || out_idx >= self.graph.outputs.len() {
            return None;
        }
        let id = self.graph.outputs[out_idx];
        if !self.arena.has(id) {
            return None;
        }
        let cap = self.arena.len_of(id) / 4;
        let rel = row * row_inner;
        if rel + row_inner > cap {
            return None;
        }
        let base = self.arena.offset(id) / 4;
        let off = base + rel;
        let src = self.arena.buffer.ptr + (off as u64) * 4;
        let mut host = vec![0f32; row_inner];
        let bytes = row_inner * 4;
        let ok = unsafe {
            (self.ctx.runtime.hip_memcpy_dtoh)(host.as_mut_ptr() as *mut _, src, bytes)
                .ok()
                .is_ok()
        };
        if ok { Some(host) } else { None }
    }

    pub fn copy_output_row_to_handle(
        &mut self,
        src: &Self,
        src_out: usize,
        src_row: usize,
        dst_name: &str,
        dst_row: usize,
        row_elems: usize,
    ) -> bool {
        if row_elems == 0 || src_out >= src.graph.outputs.len() {
            return false;
        }
        let Some(&in_id) = self.input_offsets.get(dst_name) else {
            return false;
        };
        let out_id = src.graph.outputs[src_out];
        let same_graph = std::ptr::eq(self as *const Self, src as *const Self);
        if Self::row_copy_is_self_alias(same_graph, in_id, out_id)
            || !self.arena.has(in_id)
            || !src.arena.has(out_id)
        {
            return false;
        }
        let (dst_cap, src_cap) = (self.arena.len_of(in_id) / 4, src.arena.len_of(out_id) / 4);
        if (dst_row + 1) * row_elems > dst_cap || (src_row + 1) * row_elems > src_cap {
            return false;
        }
        let dst = self.arena.buffer.ptr
            + self.arena.offset(in_id) as u64
            + (dst_row * row_elems * std::mem::size_of::<f32>()) as u64;
        let from = src.arena.buffer.ptr
            + src.arena.offset(out_id) as u64
            + (src_row * row_elems * std::mem::size_of::<f32>()) as u64;
        let ok = unsafe {
            (self.ctx.runtime.hip_memcpy_dtod)(dst, from, row_elems * std::mem::size_of::<f32>())
                .ok()
                .is_ok()
        };
        if ok {
            self.gpu_handle_resident.insert(dst_name.to_string());
        }
        ok
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_kv_q8_batch(
        &mut self,
        items: &[(usize, &str, &str, &str, &str)],
        pos: usize,
        commit: usize,
        s: usize,
        kv_w: usize,
        scale_b: usize,
    ) -> bool {
        if items.is_empty() || commit == 0 || commit > s || kv_w == 0 || scale_b == 0 {
            return false;
        }
        let q_blk = (s * kv_w).div_ceil(16) * 16;
        let s_blk = (s * scale_b).div_ceil(16) * 16;
        let stage_need = 2 * q_blk + 2 * s_blk;
        let copy_q = commit * kv_w;
        let copy_s = commit * scale_b;
        let base = self.arena.buffer.ptr;
        let mut copies: Vec<(u64, u64, usize)> = Vec::with_capacity(items.len() * 4);
        let mut touch_names: Vec<String> = Vec::with_capacity(items.len() * 4);
        for &(out_idx, kq_name, vq_name, ks_name, vs_name) in items {
            let Some(&out_id) = self.graph.outputs.get(out_idx) else {
                return false;
            };
            if !self.arena.has(out_id) || self.arena.len_of(out_id) < stage_need {
                return false;
            }
            let stage_ptr = base + self.arena.offset(out_id) as u64;
            for (name, src_off, dst_off, len) in [
                (kq_name, 0usize, pos * kv_w, copy_q),
                (vq_name, q_blk, pos * kv_w, copy_q),
                (ks_name, 2 * q_blk, pos * scale_b, copy_s),
                (vs_name, 2 * q_blk + s_blk, pos * scale_b, copy_s),
            ] {
                let Some(&in_id) = self.input_offsets.get(name) else {
                    return false;
                };
                if !self.arena.has(in_id) || dst_off + len > self.arena.len_of(in_id) {
                    return false;
                }
                let dst_ptr = base + self.arena.offset(in_id) as u64 + dst_off as u64;
                copies.push((dst_ptr, stage_ptr + src_off as u64, len));
                touch_names.push(name.to_string());
            }
        }
        let stream = self.ctx.default_stream;
        for (dst, src, len) in copies {
            let r = unsafe {
                if let Some(dtod_async) = self.ctx.runtime.hip_memcpy_dtod_async {
                    dtod_async(dst, src, len, stream)
                } else {
                    (self.ctx.runtime.hip_memcpy_dtod)(dst, src, len)
                }
            };
            if r.ok().is_err() {
                return false;
            }
        }
        if self.ctx.runtime.hip_memcpy_dtod_async.is_none() {
            unsafe {
                let _ = (self.ctx.runtime.hip_stream_sync)(stream);
            }
        }
        for name in touch_names {
            self.gpu_byte_handles.remove(&name);
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name, Vec::new());
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_qsa_batch(
        &mut self,
        items: &[(usize, usize, &str, &str)],
        pos: usize,
        commit: usize,
        s: usize,
        r: usize,
        hd_idx: usize,
        sel_stride: usize,
    ) -> bool {
        if items.is_empty() || commit == 0 || commit > s || r == 0 || hd_idx == 0 {
            return false;
        }
        let p_past = pos / r;
        let p_new = (pos + commit) / r;
        let n_blocks = p_new - p_past;
        let new_pooled_elem_off = s * sel_stride;
        let base = self.arena.buffer.ptr;
        let stream = self.ctx.default_stream;
        let mut touch_names: Vec<String> = Vec::new();
        let mut tail_ops: Vec<(u64, u64, u32)> = Vec::new();
        let mut block_copies: Vec<(u64, u64, usize)> = Vec::new();
        for &(qsa_out_idx, k_raw_out_idx, pooled_name, tail_name) in items {
            let Some(&qsa_out_id) = self.graph.outputs.get(qsa_out_idx) else {
                return false;
            };
            if !self.arena.has(qsa_out_id) {
                return false;
            }
            if n_blocks > 0 {
                let Some(&pooled_id) = self.input_offsets.get(pooled_name) else {
                    return false;
                };
                let copy_bytes = n_blocks * hd_idx * 4;
                let dst_byte = p_past * hd_idx * 4;
                let src_byte = new_pooled_elem_off * 4;
                if !self.arena.has(pooled_id)
                    || dst_byte + copy_bytes > self.arena.len_of(pooled_id)
                    || src_byte + copy_bytes > self.arena.len_of(qsa_out_id)
                {
                    return false;
                }
                block_copies.push((
                    base + self.arena.offset(pooled_id) as u64 + dst_byte as u64,
                    base + self.arena.offset(qsa_out_id) as u64 + src_byte as u64,
                    copy_bytes,
                ));
                touch_names.push(pooled_name.to_string());
            }
            if r > 1 {
                let Some(&tail_id) = self.input_offsets.get(tail_name) else {
                    return false;
                };
                let Some(&k_raw_id) = self.graph.outputs.get(k_raw_out_idx) else {
                    return false;
                };
                if !self.arena.has(tail_id)
                    || !self.arena.has(k_raw_id)
                    || self.arena.len_of(tail_id) < (r - 1) * hd_idx * 4
                    || self.arena.len_of(k_raw_id) < commit * hd_idx * 4
                {
                    return false;
                }
                tail_ops.push((
                    self.arena.offset(tail_id) as u64,
                    self.arena.offset(k_raw_id) as u64,
                    0u32,
                ));
                touch_names.push(tail_name.to_string());
            }
        }
        for (dst, src, len) in block_copies {
            let res = unsafe {
                if let Some(dtod_async) = self.ctx.runtime.hip_memcpy_dtod_async {
                    dtod_async(dst, src, len, stream)
                } else {
                    (self.ctx.runtime.hip_memcpy_dtod)(dst, src, len)
                }
            };
            if res.ok().is_err() {
                return false;
            }
        }
        if !tail_ops.is_empty() {
            let kernel = crate::kernels::qwen4_qsa_commit_tail_kernel(&self.ctx);
            let mut arena_ptr = self.arena.buffer.ptr as *mut f32;
            let pos_u32 = pos as u32;
            let commit_u32 = commit as u32;
            let r_u32 = r as u32;
            let hd_u32 = hd_idx as u32;
            for (tail_off, kraw_off, zero_elem) in tail_ops {
                crate::launch_kernel!(
                    kernel,
                    stream,
                    (1, 1, 1),
                    (256, 1, 1),
                    [
                        &mut arena_ptr,
                        &tail_off,
                        &kraw_off,
                        &zero_elem,
                        &pos_u32,
                        &commit_u32,
                        &r_u32,
                        &hd_u32
                    ]
                );
            }
        }
        if self.ctx.runtime.hip_memcpy_dtod_async.is_none() {
            unsafe {
                let _ = (self.ctx.runtime.hip_stream_sync)(stream);
            }
        }
        for name in touch_names {
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name, Vec::new());
        }
        true
    }

    pub fn has_gpu_handle(&self, name: &str) -> bool {
        self.gpu_handles.contains_key(name) || self.gpu_byte_handles.contains_key(name)
    }

    pub fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        // `feed_kv_row` wrote a resident handle in the arena only: its host
        // mirror is empty.
        if self.gpu_handle_resident.contains(name)
            && let Some(&id) = self.input_offsets.get(name)
            && self.arena.has(id)
        {
            let mut host = vec![0f32; self.graph.node(id).shape.num_elements()?];
            let src = self.arena.buffer.ptr + self.arena.offset(id) as u64;
            let bytes = std::mem::size_of_val(host.as_slice());
            let read = unsafe {
                (self.ctx.runtime.hip_memcpy_dtoh)(host.as_mut_ptr() as *mut _, src, bytes).ok()
            };
            return read.is_ok().then_some(host);
        }
        if let Some(v) = self.gpu_handles.get(name) {
            return Some(v.clone());
        }
        // In-place mutable params (e.g. GDN scan state) live in `param_offsets`.
        if let Some(&id) = self.param_offsets.get(name)
            && self.arena.has(id)
            && self.graph.node(id).shape.dtype() == rlx_ir::DType::F32
        {
            let mut host = vec![0f32; self.graph.node(id).shape.num_elements()?];
            let src = self.arena.buffer.ptr + self.arena.offset(id) as u64;
            let bytes = std::mem::size_of_val(host.as_slice());
            let read = unsafe {
                (self.ctx.runtime.hip_memcpy_dtoh)(host.as_mut_ptr() as *mut _, src, bytes).ok()
            };
            return read.is_ok().then_some(host);
        }
        None
    }

    /// Clone into an independent executable (recompiles from the stored graph).
    pub fn clone_for_cache(&self) -> Self {
        let mut exe = Self::compile_with_rng(
            self.graph.clone(),
            CompileMode::Jit,
            self.exec_mode,
            self.rng(),
        );
        exe.set_conv_f16(self.conv_f16);
        for k in self.gpu_handles.keys() {
            // What the device holds: a fed handle's host mirror is empty.
            if let Some(&id) = self.input_offsets.get(k.as_str())
                && self.arena.has(id)
                && matches!(
                    self.graph.node(id).shape.dtype(),
                    rlx_ir::DType::I8 | rlx_ir::DType::U8
                )
            {
                if self.gpu_handle_resident.contains(k) {
                    let mut bytes = vec![0u8; self.arena.len_of(id)];
                    let src = self.arena.buffer.ptr + self.arena.offset(id) as u64;
                    if unsafe {
                        (self.ctx.runtime.hip_memcpy_dtoh)(
                            bytes.as_mut_ptr() as *mut _,
                            src,
                            bytes.len(),
                        )
                    }
                    .ok()
                    .is_ok()
                    {
                        exe.bind_gpu_handle_bytes(k, &bytes);
                    }
                }
                continue;
            }
            if let Some(v) = self.read_gpu_handle(k) {
                exe.bind_gpu_handle(k, &v);
            }
        }
        for (k, bytes) in &self.gpu_byte_handles {
            exe.bind_gpu_handle_bytes(k, bytes);
        }
        for (k, &idx) in &self.gpu_handle_feeds {
            exe.set_gpu_handle_feed(k, idx);
        }
        for (k, &idx) in &self.kv_row_feeds {
            exe.register_kv_row_feed(k, idx);
        }
        exe.set_active_extent(self.active_extent);
        exe.copy_params_from(self);
        exe.moe_resident_layers = self.moe_resident_layers.clone();
        exe.moe_resident_merged = self.moe_resident_merged.clone();
        exe
    }

    /// Copy every param's slot from `src`'s arena: compiling again bakes the
    /// constants, but params were uploaded to `src` alone. Half weights are
    /// read from their f32 slots here, as on rlx-cuda.
    fn copy_params_from(&mut self, src: &Self) {
        for (name, &id) in &self.param_offsets {
            let Some(&from) = src.param_offsets.get(name) else {
                continue;
            };
            if !(self.arena.has(id) && src.arena.has(from)) {
                continue;
            }
            let bytes = self.arena.len_of(id).min(src.arena.len_of(from));
            if bytes == 0 {
                continue;
            }
            unsafe {
                (self.ctx.runtime.hip_memcpy_dtod)(
                    self.arena.buffer.ptr + self.arena.offset(id) as u64,
                    src.arena.buffer.ptr + src.arena.offset(from) as u64,
                    bytes,
                )
                .ok()
                .expect("rlx-rocm: copying a param into the clone failed");
            }
        }
        unsafe {
            let _ = (self.ctx.runtime.hip_stream_sync)(self.ctx.default_stream);
        }
    }

    pub(crate) fn readback_plan(&self) -> Vec<usize> {
        let n = self.graph.outputs.len();
        if self.pending_read_indices.is_none() && self.gpu_handle_feeds.is_empty() {
            return (0..n).collect();
        }
        let mut set = std::collections::HashSet::new();
        if let Some(want) = &self.pending_read_indices {
            set.extend(want.iter().copied());
        } else {
            return (0..n).collect();
        }
        let mut v: Vec<_> = set.into_iter().collect();
        v.sort_unstable();
        v
    }

    pub(crate) fn stage_gpu_handle_inputs(&mut self, inputs: &[(&str, &[f32])]) {
        let arena_base = self.arena.buffer.ptr;
        let mut newly_resident = Vec::new();
        for (name, data) in &self.gpu_handles {
            if inputs.iter().any(|(n, _)| n == name) {
                continue;
            }
            // Resident handles are updated in place in the arena by `feed_kv_row` / `feed_kv_slots`;
            // their host mirror is stale (empty) — do NOT re-upload over the device data.
            if self.gpu_handle_resident.contains(name) {
                continue;
            }
            if let Some(&id) = self.input_offsets.get(name.as_str())
                && self.arena.has(id)
            {
                let off_f32 = self.arena.offset(id) / 4;
                let dst = arena_base + (off_f32 as u64) * 4;
                if let Some(host) = self.input_staging.get_mut(name.as_str()) {
                    host.copy_from_host(data);
                    host.htod(&self.ctx.runtime, dst, data.len())
                        .expect("rlx-rocm: gpu handle upload failed");
                } else {
                    unsafe {
                        let _ = (self.ctx.runtime.hip_memcpy_htod)(
                            dst,
                            data.as_ptr() as *const _,
                            std::mem::size_of_val(data.as_slice()),
                        );
                    }
                }
                if self.in_place_handles.contains(name) {
                    newly_resident.push(name.clone());
                }
            }
        }
        for name in newly_resident {
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name, Vec::new());
        }
        for (name, data) in &self.gpu_byte_handles {
            if inputs.iter().any(|(n, _)| n == name) || self.gpu_handle_resident.contains(name) {
                continue;
            }
            if let Some(&id) = self.input_offsets.get(name.as_str())
                && self.arena.has(id)
            {
                let dst = arena_base + self.arena.offset(id) as u64;
                let n = data.len().min(self.arena.len_of(id));
                unsafe {
                    let _ = (self.ctx.runtime.hip_memcpy_htod)(dst, data.as_ptr() as *const _, n);
                }
            }
        }
    }

    pub(crate) fn refresh_gpu_handles_from_staging(&mut self, plan: &[usize]) {
        if self.pending_read_indices.is_some() {
            return;
        }
        for (name, &out_idx) in &self.gpu_handle_feeds {
            if self.gpu_handle_resident.contains(name) {
                continue;
            }
            if plan.contains(&out_idx) && out_idx < self.output_staging.len() {
                self.gpu_handles
                    .insert(name.clone(), self.output_staging[out_idx].to_vec());
            }
        }
    }

    pub(crate) fn propagate_gpu_handle_feeds_d2d(&mut self) {
        let mut copied = false;
        let feeds: Vec<(String, usize)> = self
            .gpu_handle_feeds
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        for (name, out_idx) in feeds {
            let Some(&in_id) = self.input_offsets.get(name.as_str()) else {
                continue;
            };
            if out_idx >= self.graph.outputs.len() {
                continue;
            }
            let out_id = self.graph.outputs[out_idx];
            if in_id == out_id || !self.arena.has(in_id) || !self.arena.has(out_id) {
                continue;
            }
            let out_bytes = self.arena.len_of(out_id);
            let copy_bytes = match self.active_extent {
                Some((actual, upper)) if upper > 0 => {
                    ((out_bytes / (upper + 1)).max(4) * actual).min(out_bytes)
                }
                _ => out_bytes,
            }
            .min(self.arena.len_of(in_id));
            if copy_bytes == 0 || self.arena.offset(out_id) == self.arena.offset(in_id) {
                continue;
            }
            let dst = self.arena.buffer.ptr + self.arena.offset(in_id) as u64;
            let src = self.arena.buffer.ptr + self.arena.offset(out_id) as u64;
            unsafe {
                let r = if let Some(dtod_async) = self.ctx.runtime.hip_memcpy_dtod_async {
                    dtod_async(dst, src, copy_bytes, self.ctx.default_stream)
                } else {
                    (self.ctx.runtime.hip_memcpy_dtod)(dst, src, copy_bytes)
                };
                r.ok()
                    .expect("rlx-rocm: propagate_gpu_handle_feeds_d2d hipMemcpyDtoD failed");
            }
            copied = true;
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name.clone(), Vec::new());
        }
        if copied && self.ctx.runtime.hip_memcpy_dtod_async.is_none() {
            unsafe {
                let _ = (self.ctx.runtime.hip_stream_sync)(self.ctx.default_stream);
            }
        }
    }

    pub(crate) fn finalize_outputs(&mut self) -> Vec<Vec<f32>> {
        self.propagate_gpu_handle_feeds_d2d();
        let plan = self.readback_plan();
        if plan.len() == self.graph.outputs.len() {
            self.fill_output_staging_all();
        } else {
            self.fill_output_staging_indices(&plan);
        }
        self.refresh_gpu_handles_from_staging(&plan);
        self.outputs_from_staging_plan(&plan)
    }

    pub(crate) fn outputs_from_staging_plan(&self, plan: &[usize]) -> Vec<Vec<f32>> {
        if self.pending_read_indices.is_none() && plan.len() == self.graph.outputs.len() {
            return self
                .output_staging
                .iter()
                .map(F32HostSlot::to_vec)
                .collect();
        }
        let want = self.pending_read_indices.as_deref().unwrap_or(plan);
        want.iter()
            .map(|&i| self.output_staging[i].to_vec())
            .collect()
    }
}

/// An f32-element index into the arena, for a step field that is `u32` (the
/// kernels take 32-bit element indices). That covers 16 GiB; a tensor past
/// it would wrap onto another one silently, so refuse instead — large-memory
/// GPUs (H200 141 GB, B200 192 GB, MI300X 192 GB) can hold arenas that big.
pub(crate) fn elem_off_u32(byte_off: usize) -> u32 {
    u32::try_from(byte_off / 4).unwrap_or_else(|_| {
        panic!(
            "{}: a tensor is {:.1} GiB into the arena, past the 16 GiB a 32-bit \
             element index reaches. Split the graph (pipeline / tensor parallel) \
             or keep the weights out of the arena.",
            env!("CARGO_PKG_NAME"),
            byte_off as f64 / (1u64 << 30) as f64
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_start_only_guard_accepts_a_tail_past_the_ceiling() {
        let start = (u32::MAX as usize + 1) * 4 - 32;
        assert_eq!(elem_off_u32(start) as usize, start / 4, "start is accepted");
        assert!(
            (start + 64) / 4 > u32::MAX as usize,
            "but the 64-byte tail leaves the 32-bit element range"
        );
    }

    #[test]
    fn step_offsets_binary() {
        let s = Step::Binary {
            n: 4,
            a_off: 0,
            b_off: 4,
            c_off: 8,
            op: 0,
        };
        let (r, w) = step_offsets(&s);
        assert_eq!(r, vec![0, 4]);
        assert_eq!(w, vec![8]);
    }

    #[test]
    fn step_offsets_matmul_with_bias() {
        let s = Step::Matmul {
            m: 4,
            k: 8,
            n: 4,
            a_off_f32: 10,
            b_off_f32: 20,
            c_off_f32: 30,
            batch: 1,
            a_batch_stride: 0,
            b_batch_stride: 0,
            c_batch_stride: 0,
            has_bias: 1,
            bias_off_f32: 40,
            act_id: 0xFFFF,
        };
        let (r, w) = step_offsets(&s);
        assert_eq!(r, vec![10, 20, 40]);
        assert_eq!(w, vec![30]);
    }

    #[test]
    fn step_offsets_matmul_no_bias() {
        let s = Step::Matmul {
            m: 4,
            k: 8,
            n: 4,
            a_off_f32: 10,
            b_off_f32: 20,
            c_off_f32: 30,
            batch: 1,
            a_batch_stride: 0,
            b_batch_stride: 0,
            c_batch_stride: 0,
            has_bias: 0,
            bias_off_f32: 0,
            act_id: 0xFFFF,
        };
        let (r, w) = step_offsets(&s);
        assert_eq!(r, vec![10, 20]);
        assert_eq!(w, vec![30]);
    }

    #[test]
    fn step_offsets_attention_causal_no_mask_arg() {
        let (mb, mh, mq, mk) = rlx_ir::mask_strides_bhsd(1, 8, 8);
        let (qb, qh, qs) = rlx_ir::strides_bhsd(1, 64, 8);
        let s = Step::Attention {
            batch: 1,
            heads: 1,
            seq_q: 8,
            seq_k: 8,
            head_dim: 64,
            q_off: 0,
            k_off: 100,
            v_off: 200,
            out_off: 300,
            mask_off: 9999,
            mask_kind: 1, // causal — mask_off ignored
            scale_bits: 0,
            softcap_bits: 0,
            window: 0,
            seq_q_stride: mq,
            seq_k_stride: mk,
            mask_batch_stride: mb,
            mask_head_stride: mh,
            q_batch_stride: qb,
            q_head_stride: qh,
            q_seq_stride: qs,
            k_batch_stride: qb,
            k_head_stride: qh,
            k_seq_stride: qs,
            v_batch_stride: qb,
            v_head_stride: qh,
            v_seq_stride: qs,
            o_batch_stride: qb,
            o_head_stride: qh,
            o_seq_stride: qs,
            kv_group_size: 1,
            k_prefix_off: 0,
            v_prefix_off: 0,
            kv_prefix_len: 0,
        };
        let (r, _) = step_offsets(&s);
        assert!(!r.contains(&9999), "causal mask must not consume mask_off");
        assert_eq!(r, vec![0, 100, 200]);
    }

    #[test]
    fn step_offsets_attention_custom_mask_pulls_mask() {
        let (mb, mh, mq, mk) = rlx_ir::mask_strides_bhsd(1, 8, 8);
        let (qb, qh, qs) = rlx_ir::strides_bhsd(1, 64, 8);
        let s = Step::Attention {
            batch: 1,
            heads: 1,
            seq_q: 8,
            seq_k: 8,
            head_dim: 64,
            q_off: 0,
            k_off: 100,
            v_off: 200,
            out_off: 300,
            mask_off: 9999,
            mask_kind: 2, // custom mask
            scale_bits: 0,
            softcap_bits: 0,
            window: 0,
            seq_q_stride: mq,
            seq_k_stride: mk,
            mask_batch_stride: mb,
            mask_head_stride: mh,
            q_batch_stride: qb,
            q_head_stride: qh,
            q_seq_stride: qs,
            k_batch_stride: qb,
            k_head_stride: qh,
            k_seq_stride: qs,
            v_batch_stride: qb,
            v_head_stride: qh,
            v_seq_stride: qs,
            o_batch_stride: qb,
            o_head_stride: qh,
            o_seq_stride: qs,
            kv_group_size: 1,
            k_prefix_off: 0,
            v_prefix_off: 0,
            kv_prefix_len: 0,
        };
        let (r, _) = step_offsets(&s);
        assert!(r.contains(&9999));
    }

    #[test]
    fn step_offsets_scatter_add_acc_marks_out_as_rmw() {
        let s = Step::ScatterAddAcc {
            out_off: 100,
            upd_off: 200,
            idx_off: 300,
            num_updates: 4,
            trailing: 1,
            out_dim: 16,
        };
        let (r, w) = step_offsets(&s);
        // out is read-modify-write: present in BOTH reads and writes
        // so multi-stream sees the prior ScatterAddZero as a producer.
        assert!(r.contains(&100));
        assert!(w.contains(&100));
    }

    #[test]
    fn fuse_elementwise_merges_binary_then_unary() {
        let schedule = vec![
            Step::Binary {
                n: 4,
                a_off: 0,
                b_off: 4,
                c_off: 8,
                op: 0,
            },
            Step::Unary {
                n: 4,
                in_off: 8,
                out_off: 12,
                op: 0,
                row_elems: 0,
                row_stride: 0,
            },
        ];
        let fused = fuse_elementwise_chains(schedule);
        assert_eq!(fused.len(), 1);
        assert!(matches!(&fused[0], Step::FusedBinaryUnary { .. }));
    }

    #[test]
    fn fuse_elementwise_skips_when_intermediate_has_two_consumers() {
        let schedule = vec![
            Step::Binary {
                n: 4,
                a_off: 0,
                b_off: 4,
                c_off: 8,
                op: 0,
            },
            Step::Unary {
                n: 4,
                in_off: 8,
                out_off: 12,
                op: 0,
                row_elems: 0,
                row_stride: 0,
            },
            Step::Binary {
                n: 4,
                a_off: 8,
                b_off: 8,
                c_off: 16,
                op: 2,
            },
        ];
        let fused = fuse_elementwise_chains(schedule);
        assert_eq!(fused.len(), 3);
    }

    #[test]
    fn a_row_copy_between_two_graphs_is_not_skipped_by_equal_node_ids() {
        let seven = NodeId(7);
        assert!(RocmExecutable::row_copy_is_self_alias(true, seven, seven));
        assert!(!RocmExecutable::row_copy_is_self_alias(false, seven, seven));
        assert!(!RocmExecutable::row_copy_is_self_alias(
            true,
            seven,
            NodeId(8)
        ));
    }

    #[test]
    fn a_kv_commit_only_fits_when_both_slots_hold_every_visit() {
        let (visits, seq, kvd, ctx) = (48usize, 9usize, 1024usize, 2048usize);
        let out_cap = visits * seq * kvd;
        let in_cap = visits * ctx * kvd;
        assert!(kv_commit_fits(
            visits, seq, 10, ctx, 0, kvd, out_cap, in_cap
        ));
        assert!(kv_commit_fits(
            visits,
            seq,
            10,
            ctx,
            ctx - 10,
            kvd,
            out_cap,
            in_cap
        ));
        assert!(!kv_commit_fits(
            visits,
            seq,
            11,
            ctx,
            ctx - 10,
            kvd,
            out_cap,
            in_cap
        ));
        assert!(!kv_commit_fits(
            visits,
            seq,
            10,
            ctx,
            0,
            kvd,
            visits * seq * kvd - 1,
            in_cap
        ));
        assert!(!kv_commit_fits(
            visits,
            seq,
            2,
            ctx,
            usize::MAX - 1,
            kvd,
            out_cap,
            in_cap
        ));
    }

    #[test]
    fn a_conv_rollback_only_fits_inside_both_slots() {
        let (visits, rows, c) = (48usize, 12usize, 2304usize);
        let out_cap = visits * rows * c;
        let in_cap = visits * 3 * c;
        assert!(conv_rollback_fits(visits, rows, 0, c, out_cap, in_cap));
        assert!(conv_rollback_fits(
            visits,
            rows,
            rows - 3,
            c,
            out_cap,
            in_cap
        ));
        assert!(!conv_rollback_fits(
            visits,
            rows,
            rows - 2,
            c,
            out_cap,
            in_cap
        ));
        assert!(!conv_rollback_fits(
            visits,
            rows,
            0,
            c,
            visits * rows * c - 1,
            in_cap
        ));
        assert!(!conv_rollback_fits(
            visits,
            rows,
            0,
            c,
            out_cap,
            visits * 3 * c - 1
        ));
    }
}
