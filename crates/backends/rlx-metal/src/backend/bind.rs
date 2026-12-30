// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `bind` — extracted from the `backend` module for navigability (see `mod.rs`).

#![allow(unused_imports)]

use crate::arena::Arena;
use crate::device::metal_device;
use crate::kernels::kernels;
use crate::thunk::{Thunk, ThunkSchedule};
use rlx_ir::{Graph, NodeId, Op};
use rlx_opt::memory;
use std::collections::HashMap;

use super::*;

impl MetalExecutable {
    pub(crate) fn bind_mps_executable_to_arena(&mut self) {
        if self.mps_plan.is_none() {
            return;
        }
        // Collect bind lists before taking `&mut` on the executable (avoids
        // overlapping borrows with `param_buffer` / arena).
        let (
            feed_offsets,
            feed_shapes,
            feed_dtypes,
            feed_is_weight,
            out_offsets,
            out_shapes,
            out_dtypes,
        ) = {
            let plan = self.mps_plan.as_ref().unwrap();
            let mut feed_offsets = Vec::new();
            let mut feed_shapes = Vec::new();
            let mut feed_dtypes = Vec::new();
            let mut feed_is_weight = Vec::new();
            for (name, _t, shape, dt) in &plan.inputs {
                let id = self.input_ids.get(name).expect("input id");
                feed_offsets.push(self.arena.byte_offset(*id));
                feed_shapes.push(shape.clone());
                feed_dtypes.push(*dt);
                feed_is_weight.push(false);
            }
            for (name, _t, shape, dt) in &plan.params {
                let id = *self.param_ids.get(name).expect("param id");
                feed_offsets.push(self.param_byte_offset(id));
                feed_shapes.push(shape.clone());
                feed_dtypes.push(*dt);
                feed_is_weight.push(self.weight_slots.contains_key(&id));
            }
            let mut out_offsets = Vec::new();
            let mut out_shapes = Vec::new();
            let mut out_dtypes = Vec::new();
            for (id, _t, shape, dt) in &plan.outputs {
                out_offsets.push(self.arena.byte_offset(*id));
                out_shapes.push(shape.clone());
                out_dtypes.push(*dt);
            }
            (
                feed_offsets,
                feed_shapes,
                feed_dtypes,
                feed_is_weight,
                out_offsets,
                out_shapes,
                out_dtypes,
            )
        };

        let arena_buf = &self.arena.buffer;
        let weight_buf = self.weight_buffer.as_ref();
        let feed_buffers: Vec<&crate::mtl::Buffer> = feed_is_weight
            .iter()
            .map(|&w| {
                if w {
                    weight_buf.expect("weight feed without buffer")
                } else {
                    arena_buf
                }
            })
            .collect();
        let out_buffers: Vec<&crate::mtl::Buffer> = out_offsets.iter().map(|_| arena_buf).collect();

        let Some(plan) = self.mps_plan.as_mut() else {
            return;
        };
        let Some(exec) = plan.executable.as_mut() else {
            return;
        };
        exec.bind_arena(
            &feed_buffers,
            &feed_offsets,
            &feed_shapes,
            &feed_dtypes,
            &out_buffers,
            &out_offsets,
            &out_shapes,
            &out_dtypes,
        );
    }

    /// Persistent input buffer for KV-cache style graphs (unified memory).
    ///
    /// Writes `data` into the arena slot once and marks the handle **resident**
    /// so subsequent `run` / `run_read_outputs` calls skip host→arena copies.
    /// [`Self::feed_kv_row`] then appends new tokens with an in-arena memcpy only.
    pub fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        self.sync_pending_copies();
        let Some(&id) = self.input_ids.get(name) else {
            return false;
        };
        if let Some(&shared_off) = self.shared_input_offsets.get(&id)
            && let Some(ref sb) = self.shared_input_buffer
        {
            let cap = self.graph.node(id).shape.num_elements().unwrap_or(0);
            if cap != data.len() {
                return false;
            }
            if cap > 0 {
                // SAFETY: `shared_off` was allocated for `cap` f32s in `sb`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        (sb.contents() as *mut u8).add(shared_off) as *mut f32,
                        cap,
                    );
                }
            }
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
            return true;
        }
        if !self.arena.has_buffer(id) {
            // Keep host mirror until the arena slot exists (rare).
            self.gpu_handle_resident.remove(name);
            self.gpu_handles.insert(name.to_string(), data.to_vec());
            return true;
        }
        let cap = *self.arena.element_counts.get(&id).unwrap_or(&0);
        if cap != data.len() {
            // Length mismatch — fall back to host mirror (bucket reinstall).
            self.gpu_handle_resident.remove(name);
            self.gpu_handles.insert(name.to_string(), data.to_vec());
            return true;
        }
        self.arena.write_from_f32(id, data);
        self.gpu_handle_resident.insert(name.to_string());
        // Empty host mirror: arena is the source of truth.
        self.gpu_handles.insert(name.to_string(), Vec::new());
        true
    }

    /// Keep input `name` resident on the device **with no host copy**, starting
    /// from zeros. The 1.500 GiB K/V handles of a verify pass are written only
    /// through device handles (`feed_kv_row`); materialising a host `Vec<f32>`
    /// for them costs a full duplicate of the arena planes and a 1.5 GiB memcpy
    /// at bind time that writes over the zeros `alloc_shared` already placed.
    /// False when the graph has no such input (the caller keeps a host mirror).
    pub fn bind_gpu_handle_zeroed(&mut self, name: &str) -> bool {
        self.sync_pending_copies();
        let Some(&id) = self.input_ids.get(name) else {
            return false;
        };
        if let Some(&shared_off) = self.shared_input_offsets.get(&id)
            && let Some(ref sb) = self.shared_input_buffer
        {
            let cap = self.graph.node(id).shape.num_elements().unwrap_or(0);
            if cap == 0 {
                return false;
            }
            let elem_bytes = self.graph.node(id).shape.dtype().size_bytes().max(1);
            unsafe {
                std::ptr::write_bytes(
                    (sb.contents() as *mut u8).add(shared_off),
                    0,
                    cap * elem_bytes,
                );
            }
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
            return true;
        }
        if !self.arena.has_buffer(id) {
            return false;
        }
        let cap = *self.arena.element_counts.get(&id).unwrap_or(&0);
        let bytes = cap * self.arena.bytes_per_elem(id).max(1);
        if cap == 0 {
            return false;
        }
        let off = self.arena.byte_offset(id);
        // SAFETY: `[off, off + bytes)` is this input's slot in the shared arena
        // buffer; `bytes` is its slot capacity in bytes.
        unsafe {
            std::ptr::write_bytes((self.arena.buffer.contents() as *mut u8).add(off), 0, bytes);
        }
        self.gpu_handle_resident.insert(name.to_string());
        // Empty host mirror: the arena is the source of truth, and `run` skips
        // the upload for a resident handle.
        self.gpu_handles.insert(name.to_string(), Vec::new());
        true
    }

    fn resolve_resident_handle_slot(&self, name: &str) -> Option<(usize, *mut u8, usize, rlx_ir::DType, usize)> {
        let &id = self.input_ids.get(name)?;
        if let Some(&shared_off) = self.shared_input_offsets.get(&id)
            && let Some(ref sb) = self.shared_input_buffer
        {
            let cap = self.graph.node(id).shape.num_elements().unwrap_or(0);
            let dt = self.graph.node(id).shape.dtype();
            let base = sb.contents() as *mut u8;
            return Some((base as usize, unsafe { base.add(shared_off) }, shared_off, dt, cap));
        }
        if self.arena.has_buffer(id) {
            let cap = *self.arena.element_counts.get(&id).unwrap_or(&0);
            let dt = self.arena.dtype(id);
            let off = self.arena.byte_offset(id);
            let base = self.arena.buffer.contents() as *mut u8;
            return Some((base as usize, unsafe { base.add(off) }, off, dt, cap));
        }
        None
    }

    fn check_disjoint_byte_ranges(ranges: &mut Vec<(usize, usize, usize)>) -> bool {
        if ranges.len() <= 1 {
            return true;
        }
        ranges.sort_unstable_by_key(|&(buf_id, start, _)| (buf_id, start));
        for pair in ranges.windows(2) {
            let (b0, _, e0) = pair[0];
            let (b1, s1, _) = pair[1];
            if b0 == b1 && e0 > s1 {
                return false;
            }
        }
        true
    }

    /// Mark input `name` resident on device without zeroing or writing its memory.
    pub fn mark_gpu_handle_resident(&mut self, name: &str) -> bool {
        self.sync_pending_copies();
        if self.resolve_resident_handle_slot(name).is_none() {
            return false;
        }
        self.gpu_handle_resident.insert(name.to_string());
        self.gpu_handles.insert(name.to_string(), Vec::new());
        true
    }

    /// Bind a prefix slice (`data.len() <= cap`) into the resident GPU handle
    /// without touching the trailing `[data.len()..cap)` region.
    pub fn bind_gpu_handle_prefix(&mut self, name: &str, data: &[f32]) -> bool {
        self.sync_pending_copies();
        let Some((_, dst_ptr, _, dt, cap)) = self.resolve_resident_handle_slot(name) else {
            return false;
        };
        if data.len() > cap || dt != rlx_ir::DType::F32 {
            // Check if arena supports other scalar dtypes for `bind_gpu_handle_prefix`:
            // shared_input_buffer slots only store F32 directly; arena supports dtype conversion.
            if let Some(&id) = self.input_ids.get(name)
                && data.len() <= cap
                && self.shared_input_offsets.get(&id).is_none()
                && self.arena.has_buffer(id)
                && !matches!(
                    dt,
                    rlx_ir::DType::C64 | rlx_ir::DType::C128 | rlx_ir::DType::F64
                )
            {
                if !data.is_empty() {
                    self.arena.write_from_f32(id, data);
                }
                self.gpu_handle_resident.insert(name.to_string());
                self.gpu_handles.insert(name.to_string(), Vec::new());
                return true;
            }
            return false;
        }
        if !data.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr as *mut f32, data.len());
            }
        }
        self.gpu_handle_resident.insert(name.to_string());
        self.gpu_handles.insert(name.to_string(), Vec::new());
        true
    }

    /// Sync once, validate disjoint slots, write prefix slices across P-cores,
    /// and mark all written and `mark_resident_only` handles resident.
    pub fn bind_gpu_handles_prefix_batch(
        &mut self,
        items: &[(&str, &[f32])],
        mark_resident_only: &[&str],
    ) -> bool {
        self.sync_pending_copies();
        #[derive(Clone, Copy)]
        struct SendMutPtr(*mut u8);
        unsafe impl Send for SendMutPtr {}
        unsafe impl Sync for SendMutPtr {}

        let mut planned: Vec<(&str, SendMutPtr, rlx_ir::DType, &[f32])> =
            Vec::with_capacity(items.len());
        let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(items.len());
        let mut total_elems = 0usize;

        for &(name, data) in items {
            let Some((buf_id, dst_ptr, byte_off, dt, cap)) =
                self.resolve_resident_handle_slot(name)
            else {
                return false;
            };
            let is_shared = self
                .input_ids
                .get(name)
                .is_some_and(|id| self.shared_input_offsets.contains_key(id));
            if is_shared && dt != rlx_ir::DType::F32 {
                return false;
            }
            if matches!(
                dt,
                rlx_ir::DType::C64 | rlx_ir::DType::C128 | rlx_ir::DType::F64
            ) {
                return false;
            }
            if data.len() > cap {
                return false;
            }
            if !data.is_empty() {
                let bytes = data.len() * dt.size_bytes().max(1);
                ranges.push((buf_id, byte_off, byte_off + bytes));
                total_elems += data.len();
            }
            planned.push((name, SendMutPtr(dst_ptr), dt, data));
        }

        if !Self::check_disjoint_byte_ranges(&mut ranges) {
            return false;
        }
        for &name in mark_resident_only {
            if self.resolve_resident_handle_slot(name).is_none() {
                return false;
            }
        }

        let n_workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(8);
        let parallelizable = planned.iter().all(|&(_, _, dt, _)| {
            matches!(
                dt,
                rlx_ir::DType::F32 | rlx_ir::DType::F16 | rlx_ir::DType::BF16
            )
        });
        if total_elems >= 65_536 && planned.len() >= 2 && n_workers > 1 && parallelizable {
            let mut sorted: Vec<(SendMutPtr, rlx_ir::DType, &[f32])> = planned
                .iter()
                .filter(|&&(_, _, _, d)| !d.is_empty())
                .map(|&(_, ptr, dt, d)| (ptr, dt, d))
                .collect();
            sorted.sort_unstable_by(|a, b| b.2.len().cmp(&a.2.len()));
            let mut buckets: Vec<(usize, Vec<(SendMutPtr, rlx_ir::DType, &[f32])>)> =
                (0..n_workers).map(|_| (0usize, Vec::new())).collect();
            for job in sorted {
                let best = buckets
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (w, _))| *w)
                    .map_or(0, |(i, _)| i);
                buckets[best].0 += job.2.len();
                buckets[best].1.push(job);
            }
            std::thread::scope(|s| {
                for (_, wjobs) in buckets {
                    if wjobs.is_empty() {
                        continue;
                    }
                    s.spawn(move || {
                        for (ptr, dt, data) in wjobs {
                            // KEEP COMMENT: ranges validated disjoint above.
                            unsafe {
                                let dst = ptr;
                                Arena::write_f32_slice_to_ptr(
                                    dst.0,
                                    dt,
                                    data.len(),
                                    data,
                                    false,
                                );
                            }
                        }
                    });
                }
            });
        } else {
            for &(_, ptr, dt, data) in &planned {
                if !data.is_empty() {
                    unsafe {
                        Arena::write_f32_slice_to_ptr(ptr.0, dt, data.len(), data, true);
                    }
                }
            }
        }

        for &(name, _, _, _) in &planned {
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        for &name in mark_resident_only {
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        true
    }

    /// Expose disjoint unified-memory `&mut [f32]` handle slices directly to
    /// `write_all` (zero intermediate buffers), then mark all written and
    /// `mark_resident_only` handles resident.
    pub fn write_gpu_handles_f32_in_place(
        &mut self,
        items: &[(&str, usize)],
        mark_resident_only: &[&str],
        write_all: &mut dyn FnMut(&mut [&mut [f32]]),
    ) -> bool {
        self.sync_pending_copies();
        let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(items.len());
        let mut slice_specs: Vec<(*mut f32, usize)> = Vec::with_capacity(items.len());

        for &(name, elem_len) in items {
            let Some((buf_id, dst_ptr, byte_off, dt, cap)) =
                self.resolve_resident_handle_slot(name)
            else {
                return false;
            };
            if dt != rlx_ir::DType::F32 || elem_len > cap {
                return false;
            }
            if elem_len > 0 {
                let bytes = elem_len * std::mem::size_of::<f32>();
                ranges.push((buf_id, byte_off, byte_off + bytes));
            }
            slice_specs.push((dst_ptr as *mut f32, elem_len));
        }
        if !Self::check_disjoint_byte_ranges(&mut ranges) {
            return false;
        }
        for &name in mark_resident_only {
            if self.resolve_resident_handle_slot(name).is_none() {
                return false;
            }
        }

        let mut slices: Vec<&mut [f32]> = slice_specs
            .into_iter()
            .map(|(ptr, len)| {
                if len == 0 {
                    &mut []
                } else {
                    // SAFETY: disjoint non-overlapping unified-memory ranges verified above.
                    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
                }
            })
            .collect();
        write_all(&mut slices);

        for &(name, _) in items {
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        for &name in mark_resident_only {
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        true
    }

    /// Expose disjoint unified-memory `&mut [u8]` handle slices directly to
    /// `write_all` (zero intermediate buffers) across any element dtype, then
    /// mark all written and `mark_resident_only` handles resident.
    pub fn write_gpu_handles_bytes_in_place(
        &mut self,
        items: &[(&str, usize)],
        mark_resident_only: &[&str],
        write_all: &mut dyn FnMut(&mut [&mut [u8]]),
    ) -> bool {
        self.sync_pending_copies();
        let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(items.len());
        let mut slice_specs: Vec<(*mut u8, usize)> = Vec::with_capacity(items.len());

        for &(name, byte_len) in items {
            let Some((buf_id, dst_ptr, byte_off, dt, cap)) =
                self.resolve_resident_handle_slot(name)
            else {
                return false;
            };
            let cap_bytes = cap.saturating_mul(dt.size_bytes());
            if byte_len > cap_bytes {
                return false;
            }
            if byte_len > 0 {
                ranges.push((buf_id, byte_off, byte_off + byte_len));
            }
            slice_specs.push((dst_ptr, byte_len));
        }
        if !Self::check_disjoint_byte_ranges(&mut ranges) {
            return false;
        }
        for &name in mark_resident_only {
            if self.resolve_resident_handle_slot(name).is_none() {
                return false;
            }
        }

        let mut slices: Vec<&mut [u8]> = slice_specs
            .into_iter()
            .map(|(ptr, len)| {
                if len == 0 {
                    &mut []
                } else {
                    // SAFETY: disjoint non-overlapping unified-memory ranges verified above.
                    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
                }
            })
            .collect();
        write_all(&mut slices);

        for &(name, _) in items {
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        for &name in mark_resident_only {
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        true
    }

    /// ZERO-COPY optimizer step for GPU-resident training. For each trainable
    /// weight — a resident arena `Input` bound via [`Self::bind_gpu_handle`] — whose
    /// gradient sits at output slot `1 + i` (backward outputs are
    /// `[loss, grad0, grad1, …]`), this forms the param `&mut [f32]` and grad
    /// `&[f32]` as ALIASES into the unified-memory arena and calls `step` in
    /// place: no host `Vec`, no D2H/H2D copy. The updated weight stays resident,
    /// so the next forward reads it with no re-upload — killing the classic
    /// GPU→host→optimizer→host→GPU roundtrip. `trainable[i] = (input_name, shape)`.
    ///
    /// Generic over the step fn so rlx-metal needn't depend on rlx-optim — pass
    /// `|name, shape, p, g| optimizer.step(name, shape, p, g)`.
    ///
    /// Soundness: param and grad are distinct graph nodes → disjoint arena
    /// regions, so the two aliasing slices never overlap.
    pub fn optimizer_step_resident<F>(&mut self, trainable: &[(String, Vec<usize>)], mut step: F)
    where
        F: FnMut(&str, &[usize], &mut [f32], &[f32]),
    {
        let slots: Vec<(usize, usize)> = self.output_slots.clone(); // [loss, grad0, …]
        let base = self.arena.buffer.contents() as *mut u8;
        for (i, (name, shape)) in trainable.iter().enumerate() {
            let Some(&pid) = self.input_ids.get(name) else {
                panic!("optimizer_step_resident: trainable `{name}` is not a graph input");
            };
            let p_off = self.arena.byte_offset(pid);
            let p_len: usize = shape.iter().product();
            let (g_off, g_len) = slots[1 + i];
            debug_assert_eq!(p_len, g_len, "grad len must match param `{name}`");
            unsafe {
                let param = std::slice::from_raw_parts_mut(base.add(p_off) as *mut f32, p_len);
                let grad = std::slice::from_raw_parts(base.add(g_off) as *const f32, g_len);
                step(name, shape, param, grad);
            }
        }
    }
}
