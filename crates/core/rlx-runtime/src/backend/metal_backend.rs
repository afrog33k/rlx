// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use rlx_metal::backend::MetalExecutable;

pub struct MetalBackend;

impl Backend for MetalBackend {
    fn supported_ops(&self) -> &'static [rlx_ir::OpKind] {
        rlx_metal::SUPPORTED_OPS
    }

    fn compile(&self, graph: Graph, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        use rlx_opt::pass::Pass as _;
        // Same If → primitive rewrite as the CPU pipeline; `Op::While`
        // runs as a host loop (the one-op host fallback).
        let graph = rlx_opt::LowerIf.run(graph);
        let dispatch = options.kernel_dispatch;
        let graph = rlx_opt::legalize_or_rewrite_for_backend_with_config(
            graph,
            rlx_metal::SUPPORTED_OPS,
            dispatch,
        )
        .unwrap_or_else(|errors| {
            panic!("{}", rlx_opt::format_legalize_error("metal", &errors));
        });
        let graph = apply_scan_device_preference(graph, options);
        let graph = crate::precompile::precompile_cleanup(graph, options);
        // Metal's binary kernels are stride-aware, so it deliberately skips
        // `LegalizeBroadcast` — but its attention kernel indexes a Custom mask
        // at a hard-coded `mask[b * S_k + k]`, so a `[1, S_k]` mask still has to
        // be widened. Just that one rewrite, not the whole pass.
        let graph = rlx_opt::legalize_custom_attention_mask(graph);

        // Hand the policy to MetalExecutable so the rewrite runs AFTER
        // its internal fusion passes (avoids breaking pattern matchers).
        let (graph, io_manifest) =
            cpu_low_precision::prepare_f32_exec_graph_keeping_half_matmul_weights(graph);
        Box::new(MetalExecutableWrapper {
            inner: MetalExecutable::compile_with_policy(
                graph,
                options.policy.clone(),
                Some(rlx_metal::SUPPORTED_OPS),
                options.rng,
            ),
            io_manifest,
        })
    }

    fn compile_lir(&self, lir: LirModule, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        use rlx_opt::pass::Pass as _;
        let mut graph = lir.into_graph();
        graph = rlx_opt::LowerIf.run(graph);
        let dispatch = options.kernel_dispatch;
        let mut graph = rlx_opt::legalize_or_rewrite_for_backend_with_config(
            graph,
            rlx_metal::SUPPORTED_OPS,
            dispatch,
        )
        .unwrap_or_else(|errors| {
            panic!("{}", rlx_opt::format_legalize_error("metal", &errors));
        });
        graph = apply_scan_device_preference(graph, options);
        graph = crate::precompile::precompile_cleanup(graph, options);
        // See `compile` — same one rewrite, for the same reason.
        graph = rlx_opt::legalize_custom_attention_mask(graph);
        let (graph, io_manifest) =
            cpu_low_precision::prepare_f32_exec_graph_keeping_half_matmul_weights(graph);
        Box::new(MetalExecutableWrapper {
            inner: MetalExecutable::compile_from_fused(
                graph,
                options.policy.clone(),
                Some(rlx_metal::SUPPORTED_OPS),
                options.rng,
                options.disable_mpsgraph,
            ),
            io_manifest,
        })
    }
}

struct MetalExecutableWrapper {
    inner: MetalExecutable,
    io_manifest: cpu_low_precision::IoDtypeManifest,
}

unsafe impl Send for MetalExecutableWrapper {}

impl ExecutableGraph for MetalExecutableWrapper {
    fn capabilities(&self) -> crate::ExecutableCapabilities {
        crate::ExecutableCapabilities {
            clone: true,
            gpu_handles: true,
            kv_resident: true,
            typed_io: true,
            async_pipeline: true,
            active_extent: true,
            ..crate::ExecutableCapabilities::NONE
        }
    }

    fn set_param(&mut self, name: &str, data: &[f32]) {
        self.inner.set_param(name, data);
    }

    fn set_param_range(&mut self, name: &str, byte_offset: usize, data: &[u8]) -> bool {
        self.inner.set_param_range(name, byte_offset, data)
    }

    fn finalize_params(&mut self) {
        self.inner.preload_qmatmul_weights();
    }

    fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.inner.run(inputs)
    }
    fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Vec<Vec<f32>> {
        self.inner.run_read_outputs(inputs, read_indices)
    }
    fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        self.inner.bind_gpu_handle(name, data)
    }
    fn bind_gpu_handle_zeroed(&mut self, name: &str) -> bool {
        self.inner.bind_gpu_handle_zeroed(name)
    }
    fn mark_gpu_handle_resident(&mut self, name: &str) -> bool {
        self.inner.mark_gpu_handle_resident(name)
    }
    fn bind_gpu_handle_prefix(&mut self, name: &str, data: &[f32]) -> bool {
        self.inner.bind_gpu_handle_prefix(name, data)
    }
    fn bind_gpu_handles_prefix_batch(
        &mut self,
        items: &[(&str, &[f32])],
        mark_resident_only: &[&str],
    ) -> bool {
        self.inner
            .bind_gpu_handles_prefix_batch(items, mark_resident_only)
    }
    fn write_gpu_handles_f32_in_place(
        &mut self,
        items: &[(&str, usize)],
        mark_resident_only: &[&str],
        write_all: &mut dyn FnMut(&mut [&mut [f32]]),
    ) -> bool {
        self.inner
            .write_gpu_handles_f32_in_place(items, mark_resident_only, write_all)
    }
    fn write_gpu_handles_bytes_in_place(
        &mut self,
        items: &[(&str, usize)],
        mark_resident_only: &[&str],
        write_all: &mut dyn FnMut(&mut [&mut [u8]]),
    ) -> bool {
        self.inner
            .write_gpu_handles_bytes_in_place(items, mark_resident_only, write_all)
    }
    fn prepare_resident_gpu_handle(&mut self, name: &str) -> bool {
        self.inner.prepare_resident_gpu_handle(name)
    }
    fn optimizer_step_resident(
        &mut self,
        trainable: &[(String, Vec<usize>)],
        step: &mut dyn FnMut(&str, &[usize], &mut [f32], &[f32]),
    ) -> bool {
        self.inner
            .optimizer_step_resident(trainable, |n, s, p, g| step(n, s, p, g));
        true
    }
    fn has_gpu_handle(&self, name: &str) -> bool {
        self.inner.has_gpu_handle(name)
    }
    fn export_gpu_handle(&self, name: &str) -> Option<crate::SharedGpuHandle> {
        self.inner
            .export_gpu_handle(name)
            .map(|h| crate::SharedGpuHandle(std::sync::Arc::new(h)))
    }
    fn set_gpu_handle_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        self.inner.set_gpu_handle_feed(handle_name, output_index);
        true
    }
    fn copy_output_to_handle(
        &mut self,
        input_name: &str,
        output_index: usize,
        src_elem: usize,
        dst_elem: usize,
        elem_len: usize,
    ) -> bool {
        self.inner
            .copy_output_to_handle(input_name, output_index, src_elem, dst_elem, elem_len)
    }
    fn copy_gpu_handles_from(&mut self, src: &dyn ExecutableGraph, names: &[&str]) -> bool {
        let Some(src_any) = src.executable_as_any() else {
            return false;
        };
        let Some(src_wrap) = src_any.downcast_ref::<MetalExecutableWrapper>() else {
            return false;
        };
        self.inner.copy_gpu_handles_from(&src_wrap.inner, names)
    }
    fn copy_gpu_handles_capped_from(
        &mut self,
        src: &dyn ExecutableGraph,
        items: &[(&str, usize)],
    ) -> bool {
        let Some(src_any) = src.executable_as_any() else {
            return false;
        };
        let Some(src_wrap) = src_any.downcast_ref::<MetalExecutableWrapper>() else {
            return false;
        };
        self.inner
            .copy_gpu_handles_capped_from(&src_wrap.inner, items)
    }
    fn copy_outputs_to_handles_from(
        &mut self,
        src: &dyn ExecutableGraph,
        items: &[(&str, usize, usize, usize, usize)],
    ) -> bool {
        let Some(src_any) = src.executable_as_any() else {
            return false;
        };
        let Some(src_wrap) = src_any.downcast_ref::<MetalExecutableWrapper>() else {
            return false;
        };
        self.inner
            .copy_outputs_to_handles_from(&src_wrap.inner, items)
    }
    fn commit_kv_q8_batch(
        &mut self,
        items: &[(usize, &str, &str, &str, &str)],
        pos: usize,
        commit: usize,
        s: usize,
        kv_w: usize,
        scale_b: usize,
    ) -> bool {
        self.inner
            .commit_kv_q8_batch(items, pos, commit, s, kv_w, scale_b)
    }
    fn commit_qsa_batch(
        &mut self,
        items: &[(usize, usize, &str, &str)],
        pos: usize,
        commit: usize,
        s: usize,
        r: usize,
        hd_idx: usize,
        sel_stride: usize,
    ) -> bool {
        self.inner
            .commit_qsa_batch(items, pos, commit, s, r, hd_idx, sel_stride)
    }
    fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        self.inner.read_gpu_handle(name)
    }
    fn read_gpu_handle_f32_slice(&self, name: &str) -> Option<&[f32]> {
        self.inner.read_gpu_handle_f32_slice(name)
    }
    fn register_kv_row_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        self.inner.register_kv_row_feed(handle_name, output_index);
        true
    }
    fn feed_kv_row(&mut self, src_row: usize, dst_row: usize, row_elems: usize) -> bool {
        self.inner.feed_kv_row(src_row, dst_row, row_elems);
        true
    }
    fn queue_kv_rows_strided(
        &mut self,
        visits: usize,
        pos: usize,
        ctx_stride: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.queue_kv_rows_strided(visits, pos, ctx_stride, row_elems)
    }
    fn feed_kv_rows_strided(
        &mut self,
        visits: usize,
        pos: usize,
        ctx_stride: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.feed_kv_rows_strided(visits, pos, ctx_stride, row_elems);
        true
    }
    fn feed_kv_range(
        &mut self,
        src_row: usize,
        dst_row: usize,
        rows: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.feed_kv_range(src_row, dst_row, rows, row_elems);
        true
    }
    fn queue_kv_slots(
        &mut self,
        k_name: &str,
        v_name: &str,
        jobs: &[(usize, usize, usize)],
    ) -> bool {
        self.inner.queue_kv_slots(k_name, v_name, jobs)
    }
    fn queue_kv_range(
        &mut self,
        src_row: usize,
        dst_row: usize,
        rows: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.queue_kv_range(src_row, dst_row, rows, row_elems)
    }
    fn queue_handle_slice(
        &mut self,
        handle_name: &str,
        out_idx: usize,
        dst_elem: usize,
        src_elem: usize,
        elems: usize,
    ) -> bool {
        self.inner
            .queue_handle_slice(handle_name, out_idx, dst_elem, src_elem, elems)
    }
    fn flush_copies(&mut self) -> bool {
        self.inner.flush_copies()
    }
    fn feed_handle_slice(
        &mut self,
        handle_name: &str,
        out_idx: usize,
        dst_elem: usize,
        src_elem: usize,
        elems: usize,
    ) -> bool {
        self.inner
            .feed_handle_slice(handle_name, out_idx, dst_elem, src_elem, elems)
    }
    fn output_device_ptr(&self, out_idx: usize) -> Option<u64> {
        self.inner.output_device_ptr(out_idx)
    }
    fn write_handle_slice_from_dev(
        &mut self,
        handle_name: &str,
        dst_elem: usize,
        src: u64,
        elems: usize,
    ) -> bool {
        self.inner
            .write_handle_slice_from_dev(handle_name, dst_elem, src, elems)
    }
    fn feed_kv_batch_major(
        &mut self,
        dst_row: usize,
        batch: usize,
        seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        self.inner
            .feed_kv_batch_major(dst_row, batch, seq_cap, row_elems);
        true
    }
    fn feed_kv_batch_major_src(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_row: usize,
        batch: usize,
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.feed_kv_batch_major_src(
            src_row,
            src_seq_cap,
            dst_row,
            batch,
            dst_seq_cap,
            row_elems,
        );
        true
    }
    fn feed_kv_batch_major_ragged(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_rows: &[usize],
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.feed_kv_batch_major_ragged(
            src_row,
            src_seq_cap,
            dst_rows,
            dst_seq_cap,
            row_elems,
        );
        true
    }
    fn read_output_row(&self, out_idx: usize, row: usize, row_inner: usize) -> Option<Vec<f32>> {
        Some(self.inner.read_graph_output_row(out_idx, row, row_inner))
    }
    fn run_slots(&mut self, inputs: &[&[f32]]) -> &[(usize, usize)] {
        self.inner.run_slots(inputs)
    }
    fn arena_ptr(&self) -> *const u8 {
        self.inner.arena_ptr()
    }
    fn commit_no_wait(&mut self, inputs: &[(&str, &[f32])]) {
        self.inner.commit_no_wait(inputs);
    }
    fn sync_pending(&mut self) {
        self.inner.sync_pending();
    }
    fn run_pipelined(&mut self, input_sets: &[Vec<(&str, &[f32])>]) -> Vec<Vec<Vec<f32>>> {
        self.inner.run_pipelined(input_sets)
    }
    fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        self.inner.set_active_extent(extent);
    }

    fn set_rng(&mut self, rng: rlx_ir::RngOptions) {
        self.inner.set_rng(rng);
    }

    fn rng(&self) -> rlx_ir::RngOptions {
        self.inner.rng()
    }

    /// Typed param upload — accepts F16/BF16 host bytes by widening
    /// to F32 first, then routing through `set_param` (which may
    /// re-narrow into an F16 arena slot under AutoMixedPrecision).
    /// U8/I8 packed weights and native integer/F64 params copy
    /// directly into the arena. F16 host bytes skip the widen only
    /// when the param's storage is already F16 (Zonos half-weights).
    fn set_param_typed(&mut self, name: &str, data: &[u8], dtype: rlx_ir::DType) {
        // Integer control params (duration carry, masks) live as F32 in the
        // Metal arena after `widen_integer_activations_to_f32`. Match
        // `run_typed`: encode values as floats. Raw i64 bytes would be read
        // as denormals (i64 3 → ~4e-45) and zero Kitten ConcatFromSequence.
        if matches!(
            dtype,
            rlx_ir::DType::I32 | rlx_ir::DType::I64 | rlx_ir::DType::U32 | rlx_ir::DType::Bool
        ) {
            let f32_buf = super::widen_bytes_to_f32(data, dtype);
            self.inner.set_param(name, &f32_buf);
            return;
        }
        if matches!(
            dtype,
            rlx_ir::DType::U8 | rlx_ir::DType::I8 | rlx_ir::DType::F64
        ) {
            self.inner.set_param_bytes(name, data);
            return;
        }
        if matches!(dtype, rlx_ir::DType::F16 | rlx_ir::DType::BF16)
            && self.inner.param_storage_dtype(name) == Some(dtype)
        {
            // Half weights into a slot of the same width: copy the bytes (no
            // f32 widen and re-narrow; keeps Metal Zonos under the 4 GiB cliff
            // and cuts a bf16 checkpoint's upload to a memcpy).
            self.inner.set_param_bytes(name, data);
            return;
        }
        if dtype == rlx_ir::DType::F32 {
            let s = rlx_ir::bytes::decode_le::<f32>(data);
            self.inner.set_param(name, s.as_ref());
        } else {
            let diag = data.len() > 1_000_000 && rlx_ir::env::var("RLX_METAL_PARAM_DIAG").is_some();
            let t0 = std::time::Instant::now();
            let f32_buf = super::widen_bytes_to_f32(data, dtype);
            let t_widen = t0.elapsed().as_secs_f64();
            let t0 = std::time::Instant::now();
            self.inner.set_param(name, &f32_buf);
            if diag {
                eprintln!(
                    "[param] {name} {}MB {dtype:?}: widen {:.0}ms + write {:.0}ms",
                    data.len() / 1_000_000,
                    t_widen * 1e3,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
        }
    }

    /// Typed run. Integer inputs (I64 token ids, etc.) are copied
    /// directly into the unified-memory arena; F32/F16/BF16 widen
    /// through the existing host path. Outputs use native arena bytes.
    fn run_typed(
        &mut self,
        inputs: &[(&str, &[u8], rlx_ir::DType)],
    ) -> Vec<(Vec<u8>, rlx_ir::DType)> {
        self.inner.run_typed(inputs)
    }

    fn copy_params_from(&mut self, src: &dyn ExecutableGraph) -> bool {
        let Some(src_any) = src.executable_as_any() else {
            return false;
        };
        let Some(src_wrap) = src_any.downcast_ref::<MetalExecutableWrapper>() else {
            return false;
        };
        let Some(dst_any) = self.executable_as_any_mut() else {
            return false;
        };
        let Some(dst_wrap) = dst_any.downcast_mut::<MetalExecutableWrapper>() else {
            return false;
        };
        dst_wrap.inner.copy_params_from(&src_wrap.inner)
    }

    fn param_already_set(&self, name: &str) -> bool {
        self.inner.param_already_set(name)
    }

    fn memory_stats(&self) -> Option<super::MemoryStats> {
        let s = self.inner.memory_stats();
        Some(super::MemoryStats {
            arena_bytes: s.arena_bytes,
            weight_buffer_bytes: s.weight_buffer_bytes,
            weight_params: s.weight_params,
            shared_weight_params: s.shared_weight_params,
            packed_weights: s.packed_weights,
            folded_weight_transposes: s.folded_weight_transposes,
            mpsgraph: s.mpsgraph,
            mpsgraph_hybrid: s.mpsgraph_hybrid,
        })
    }

    fn share_params_from(&mut self, src: &dyn ExecutableGraph) -> bool {
        let Some(src_any) = src.executable_as_any() else {
            return false;
        };
        let Some(src_wrap) = src_any.downcast_ref::<MetalExecutableWrapper>() else {
            return false;
        };
        let Some(dst_any) = self.executable_as_any_mut() else {
            return false;
        };
        let Some(dst_wrap) = dst_any.downcast_mut::<MetalExecutableWrapper>() else {
            return false;
        };
        dst_wrap.inner.share_weights_from(&src_wrap.inner)
    }

    fn executable_as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn executable_as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn clone_box(&self) -> Box<dyn ExecutableGraph> {
        Box::new(MetalExecutableWrapper {
            inner: self.inner.clone_for_cache(),
            io_manifest: self.io_manifest.clone(),
        })
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use crate::{Device, Session};
    use rlx_ir::{op::BinaryOp, DType, Graph, Op, Shape};

    #[test]
    fn metal_copy_outputs_to_handles_from_roundtrip() {
        if rlx_ir::env::skip_unless_device(
            "metal",
            cfg!(target_os = "macos"),
            crate::is_available(Device::Metal),
        ) {
            return;
        }
        let mut ga = Graph::new("producer");
        let x = ga.input("x", Shape::new(&[4], DType::F32));
        let a_out = ga.add_node(Op::Binary(BinaryOp::Add), vec![x, x], Shape::new(&[4], DType::F32));
        ga.set_outputs(vec![a_out]);

        let mut gb = Graph::new("consumer");
        let h = gb.input("h", Shape::new(&[6], DType::F32));
        let y = gb.input("y", Shape::new(&[6], DType::F32));
        let b_out = gb.add_node(Op::Binary(BinaryOp::Add), vec![h, y], Shape::new(&[6], DType::F32));
        gb.set_outputs(vec![b_out]);

        let mut prod = Session::new(Device::Metal).compile(ga);
        let mut cons = Session::new(Device::Metal).compile(gb);
        assert!(cons.prepare_resident_gpu_handle("h"));

        prod.run_read_outputs(&[("x", &[1.0, 2.0, 3.0, 4.0])], Some(&[]));
        assert!(cons.copy_outputs_to_handles_from(&prod, &[("h", 2, 0, 1, 3)]));
        assert_eq!(
            cons.read_gpu_handle("h"),
            Some(vec![0.0, 0.0, 4.0, 6.0, 8.0, 0.0])
        );

        let out = cons
            .run(&[("y", &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0])])
            .remove(0);
        assert_eq!(out, vec![10.0, 20.0, 34.0, 46.0, 58.0, 60.0]);
    }
}
