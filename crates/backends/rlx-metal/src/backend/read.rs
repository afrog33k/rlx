// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `read` — extracted from the `backend` module for navigability (see `mod.rs`).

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
    /// Read one graph output at IR logical length (matches CPU `read_output`).
    ///
    /// Bucket-padded arena slots may be larger than the declared output
    /// shape; embeds decode graphs write the active row at index 0.
    pub(crate) fn read_graph_output_f32(&self, out_idx: usize) -> Vec<f32> {
        let id = self.graph.outputs[out_idx];
        let logical_len = self.output_slots[out_idx].1;
        if rlx_ir::env::flag("RLX_METAL_OUTPUT_TRACE") {
            let off = self.arena.byte_offset(id);
            eprintln!(
                "[metal-out] out_idx={out_idx} id={id:?} byte_off={off:#x} logical_len={logical_len}",
            );
        }
        let full = self.arena.read_as_f32(id);
        if logical_len == 0 || full.len() <= logical_len {
            return full;
        }
        full[..logical_len].to_vec()
    }

    /// Read one row from a row-major graph output (bucketed decode K/V).
    pub fn read_graph_output_row(&self, out_idx: usize, row: usize, row_inner: usize) -> Vec<f32> {
        let id = self.graph.outputs[out_idx];
        let start = row * row_inner;
        let end = start + row_inner;
        if self.arena.dtype(id) == rlx_ir::DType::F32 {
            let slice = self.arena.slice(id);
            assert!(
                end <= slice.len(),
                "read_graph_output_row: out={out_idx} row={row} inner={row_inner} need {end} f32, have {}",
                slice.len()
            );
            slice[start..end].to_vec()
        } else {
            let full = self.arena.read_as_f32(id);
            assert!(
                end <= full.len(),
                "read_graph_output_row: out={out_idx} truncated"
            );
            full[start..end].to_vec()
        }
    }

    pub fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        self.sync_pending_copies();
        for cb in &self.pending_cmd_bufs {
            cb.wait_until_completed();
        }
        if let Some(&out_idx) = self.gpu_handle_feeds.get(name) {
            if out_idx < self.graph.outputs.len() {
                return Some(self.read_graph_output_f32(out_idx));
            }
        }
        if let Some(&id) = self.input_ids.get(name) {
            if let Some(&shared_off) = self.shared_input_offsets.get(&id)
                && let Some(ref sb) = self.shared_input_buffer
            {
                let elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
                let mut out = vec![0.0f32; elems];
                if elems > 0 {
                    // SAFETY: `shared_off` was allocated for `elems` f32s in `sb`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (sb.contents() as *const u8).add(shared_off) as *const f32,
                            out.as_mut_ptr(),
                            elems,
                        );
                    }
                }
                return Some(out);
            }
            if self.gpu_handle_resident.contains(name) && self.arena.has_buffer(id) {
                return Some(self.arena.read_as_f32(id));
            }
        }
        if let Some(v) = self.gpu_handles.get(name) {
            return Some(v.clone());
        }
        if let Some(&id) = self.param_ids.get(name) {
            if let Some(slot) = self.weight_slots.get(&id).copied() {
                return Some(self.read_weight_as_f32(slot));
            }
            if self.arena.has_buffer(id) {
                return Some(self.arena.read_as_f32(id));
            }
        }
        None
    }

    /// Borrow a unified-memory F32 GPU handle or param slice directly without
    /// copying into a fresh `Vec<f32>`.
    pub fn read_gpu_handle_f32_slice(&self, name: &str) -> Option<&[f32]> {
        self.sync_pending_copies();
        for cb in &self.pending_cmd_bufs {
            cb.wait_until_completed();
        }
        if let Some(&out_idx) = self.gpu_handle_feeds.get(name)
            && out_idx < self.graph.outputs.len()
        {
            let id = self.graph.outputs[out_idx];
            if self.arena.dtype(id) == rlx_ir::DType::F32 {
                let full = self.arena.slice(id);
                let logical_len = self.output_slots[out_idx].1;
                return Some(if logical_len == 0 || full.len() <= logical_len {
                    full
                } else {
                    &full[..logical_len]
                });
            }
            return None;
        }
        if let Some(&id) = self.input_ids.get(name) {
            if let Some(&shared_off) = self.shared_input_offsets.get(&id)
                && let Some(ref sb) = self.shared_input_buffer
            {
                let elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
                return Some(unsafe {
                    std::slice::from_raw_parts(
                        (sb.contents() as *const u8).add(shared_off) as *const f32,
                        elems,
                    )
                });
            }
            if self.gpu_handle_resident.contains(name) && self.arena.has_buffer(id) {
                if self.arena.dtype(id) == rlx_ir::DType::F32 {
                    return Some(self.arena.slice(id));
                }
                return None;
            }
        }
        if let Some(v) = self.gpu_handles.get(name) {
            return Some(v.as_slice());
        }
        if let Some(&id) = self.param_ids.get(name) {
            if let Some(slot) = self.weight_slots.get(&id).copied() {
                if slot.dtype == rlx_ir::DType::F32 {
                    let buf = self
                        .weight_buffer
                        .as_ref()
                        .expect("read_weight_as_f32 without weight_buffer");
                    return Some(unsafe {
                        std::slice::from_raw_parts(
                            (buf.contents() as *const u8).add(slot.offset) as *const f32,
                            slot.nelems,
                        )
                    });
                }
                return None;
            }
            if self.arena.has_buffer(id) && self.arena.dtype(id) == rlx_ir::DType::F32 {
                let logical_len = self
                    .graph
                    .node(id)
                    .shape
                    .num_elements()
                    .unwrap_or(usize::MAX);
                let full = self.arena.slice(id);
                return Some(&full[..full.len().min(logical_len)]);
            }
        }
        None
    }

    fn read_weight_as_f32(&self, slot: WeightParamSlot) -> Vec<f32> {
        let buf = self
            .weight_buffer
            .as_ref()
            .expect("read_weight_as_f32 without weight_buffer");
        let len = slot.nelems;
        unsafe {
            let base = (buf.contents() as *const u8).add(slot.offset);
            match slot.dtype {
                rlx_ir::DType::F32 => std::slice::from_raw_parts(base as *const f32, len).to_vec(),
                rlx_ir::DType::F16 => std::slice::from_raw_parts(base as *const half::f16, len)
                    .iter()
                    .map(|v| v.to_f32())
                    .collect(),
                rlx_ir::DType::BF16 => std::slice::from_raw_parts(base as *const half::bf16, len)
                    .iter()
                    .map(|v| v.to_f32())
                    .collect(),
                _ => std::slice::from_raw_parts(base as *const f32, len).to_vec(),
            }
        }
    }
}
