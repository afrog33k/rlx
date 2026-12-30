// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Separate `w_buffer` parity and two-bucket (`B=8` / `B=16`) weight-buffer
//! sharing for GGUF K-quant (`Q4_K`, `Q6_K`) and `Q8_0` kernels on Metal.

#![cfg(target_os = "macos")]

use rlx_gguf::GgmlType;
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_metal::kernels::kernels;
use rlx_metal::mtl::{Buffer, Device as MtlDevice, MTLResourceOptions, MTLSize};
use rlx_runtime::{Device, Session};
use std::sync::{Mutex, MutexGuard};

static METAL_WBUF_MUTEX: Mutex<()> = Mutex::new(());

struct EnvGuard(#[allow(dead_code)] MutexGuard<'static, ()>);

impl EnvGuard {
    fn new() -> Self {
        Self(METAL_WBUF_MUTEX.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        rlx_ir::env::unset("RLX_METAL_WEIGHT_SPLIT_MIN");
        rlx_ir::env::unset("RLX_METAL_NO_WEIGHT_SPLIT");
        rlx_ir::env::unset("RLX_METAL_SHARE_GGUF_DISABLE");
        rlx_metal::device::drain_command_queue();
        rlx_metal::mps_blas::invalidate_caches();
    }
}

enum XsKind {
    Q4K,
    Q6K,
    Q8_0,
}

/// Dispatch `*_mm_f32_xs` with either a single shared arena (`separate_wbuf = false`)
/// or an independent weight `MTLBuffer` (`separate_wbuf = true`) bound at both
/// slot 7 (`q8_0_mm_f32_xs`) and slot 20 (`q4k_mm_f32_xs`, `q6k_mm_f32_xs`).
fn run_xs_kernel(
    kind: XsKind,
    x: &[f32],
    packed: &[u8],
    m: usize,
    k: usize,
    n: usize,
    separate_wbuf: bool,
) -> Vec<f32> {
    let device = MtlDevice::system_default().expect("no Metal device");
    let cmd_q = device.new_command_queue();
    let k_pipes = kernels();
    let pipeline = match kind {
        XsKind::Q4K => &k_pipes.q4k_mm_f32_xs,
        XsKind::Q6K => &k_pipes.q6k_mm_f32_xs,
        XsKind::Q8_0 => &k_pipes.q8_0_mm_f32_xs,
    };

    let x_bytes = x.len() * 4;
    let w_bytes = packed.len();
    let out_bytes = m * n * 4;

    let (arena, w_buf, w_off, dst_off) = if separate_wbuf {
        let act_bytes = (x_bytes + out_bytes).div_ceil(256) * 256;
        let arena: Buffer =
            device.new_buffer(act_bytes as u64, MTLResourceOptions::StorageModeShared);
        let wbuf: Buffer = device.new_buffer(
            w_bytes.div_ceil(256) as u64 * 256,
            MTLResourceOptions::StorageModeShared,
        );
        unsafe {
            let p = arena.contents() as *mut u8;
            std::ptr::write_bytes(p, 0, act_bytes);
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, p, x_bytes);
            let wp = wbuf.contents() as *mut u8;
            std::ptr::copy_nonoverlapping(packed.as_ptr(), wp, w_bytes);
        }
        (arena, Some(wbuf), 0u64, x_bytes as u64)
    } else {
        let arena_bytes = (x_bytes + w_bytes + out_bytes).div_ceil(256) * 256;
        let arena: Buffer =
            device.new_buffer(arena_bytes as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            let p = arena.contents() as *mut u8;
            std::ptr::write_bytes(p, 0, arena_bytes);
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, p, x_bytes);
            std::ptr::copy_nonoverlapping(packed.as_ptr(), p.add(x_bytes), w_bytes);
        }
        (arena, None, x_bytes as u64, (x_bytes + w_bytes) as u64)
    };

    let x_u = 0u64;
    let (m_u, k_u, n_u) = (m as u32, k as u32, n as u32);
    let w_binding = w_buf.as_ref().unwrap_or(&arena);

    let cmd_buf = cmd_q.new_command_buffer();
    let enc = cmd_buf.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&arena), 0);
    enc.set_buffer(7, Some(w_binding), 0);
    enc.set_buffer(20, Some(w_binding), 0);
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &w_off as *const u64 as *const _);
    enc.set_bytes(3, 8, &dst_off as *const u64 as *const _);
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);

    const TM: u64 = 8;
    const TG: u64 = 64;
    enc.dispatch_thread_groups(
        MTLSize {
            width: (n as u64).div_ceil(TG),
            height: (m as u64).div_ceil(TM),
            depth: 1,
        },
        MTLSize {
            width: TG,
            height: 1,
            depth: 1,
        },
    );
    enc.end_encoding();
    cmd_buf.commit();
    cmd_buf.wait_until_completed();

    let mut out = vec![0f32; m * n];
    unsafe {
        std::ptr::copy_nonoverlapping(
            (arena.contents() as *const u8).add(dst_off as usize) as *const f32,
            out.as_mut_ptr(),
            m * n,
        );
    }
    out
}

#[test]
fn separate_wbuf_matches_single_arena_bit_exact_for_b8_and_b16() {
    let _g = EnvGuard::new();
    let k = 512usize;
    let n = 70usize;
    let w_row: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32) * 0.013).sin() * 0.45)
        .collect();

    for (kind, ggml, label) in [
        (XsKind::Q4K, GgmlType::Q4K, "q4k_mm_f32_xs"),
        (XsKind::Q6K, GgmlType::Q6K, "q6k_mm_f32_xs"),
        (XsKind::Q8_0, GgmlType::Q8_0, "q8_0_mm_f32_xs"),
    ] {
        let packed = rlx_gguf::quantize(&w_row, ggml).expect("quantize");
        for m in [8usize, 16usize] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.019).cos() * 0.7)
                .collect();
            let baseline = run_xs_kernel(
                match kind {
                    XsKind::Q4K => XsKind::Q4K,
                    XsKind::Q6K => XsKind::Q6K,
                    XsKind::Q8_0 => XsKind::Q8_0,
                },
                &x,
                &packed,
                m,
                k,
                n,
                false,
            );
            let split = run_xs_kernel(
                match kind {
                    XsKind::Q4K => XsKind::Q4K,
                    XsKind::Q6K => XsKind::Q6K,
                    XsKind::Q8_0 => XsKind::Q8_0,
                },
                &x,
                &packed,
                m,
                k,
                n,
                true,
            );
            assert!(
                baseline.iter().any(|v| v.abs() > 1e-3),
                "{label} m={m}: output unexpectedly near zero"
            );
            for (idx, (a, b)) in baseline.iter().zip(&split).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label} m={m} idx={idx}: single-arena={a} vs separate-wbuf={b}"
                );
            }
        }
    }
}

fn dq_bucket_graph(m: usize, k: usize, n: usize, packed_len: usize, scheme: QuantScheme) -> Graph {
    let mut g = Graph::new("dflash_kquant_bucket");
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed_len], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul { scheme },
        vec![x, w],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    g
}

#[test]
fn dflash_b8_and_b16_buckets_share_kquant_weight_buffer_with_exact_parity() {
    let _g = EnvGuard::new();
    let (k, n) = (512usize, 1024usize);
    let w_row: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32) * 0.009).sin() * 0.35)
        .collect();

    for (scheme, ggml, label) in [
        (QuantScheme::GgufQ4K, GgmlType::Q4K, "Q4_K"),
        (QuantScheme::GgufQ6K, GgmlType::Q6K, "Q6_K"),
        (QuantScheme::GgufQ8_0, GgmlType::Q8_0, "Q8_0"),
    ] {
        let packed = rlx_gguf::quantize(&w_row, ggml).expect("quantize");
        assert!(
            packed.len() >= 262_144,
            "{label} packed size {} must exceed 256 KiB test threshold",
            packed.len()
        );

        // Compile B=8 and B=16 with split enabled, share weight buffer.
        rlx_ir::env::unset("RLX_METAL_NO_WEIGHT_SPLIT");
        rlx_ir::env::unset("RLX_METAL_SHARE_GGUF_DISABLE");
        rlx_ir::env::set("RLX_METAL_WEIGHT_SPLIT_MIN", "262144");

        let mut exec_b8 =
            Session::new(Device::Metal).compile(dq_bucket_graph(8, k, n, packed.len(), scheme));
        exec_b8.set_param_typed("w", &packed, DType::U8);

        let mut exec_b16 =
            Session::new(Device::Metal).compile(dq_bucket_graph(16, k, n, packed.len(), scheme));
        assert!(
            exec_b16.share_params_from(&exec_b8),
            "{label}: B=16 bucket must share weight buffer from B=8 bucket"
        );

        // Single-arena baseline (weight split disabled) + CPU reference.
        rlx_ir::env::set("RLX_METAL_NO_WEIGHT_SPLIT", "1");
        let mut base_b8 =
            Session::new(Device::Metal).compile(dq_bucket_graph(8, k, n, packed.len(), scheme));
        base_b8.set_param_typed("w", &packed, DType::U8);
        let mut base_b16 =
            Session::new(Device::Metal).compile(dq_bucket_graph(16, k, n, packed.len(), scheme));
        base_b16.set_param_typed("w", &packed, DType::U8);

        for m in [8usize, 16usize] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.017).sin() * 0.8)
                .collect();
            let got = if m == 8 {
                exec_b8.run(&[("x", x.as_slice())]).remove(0)
            } else {
                exec_b16.run(&[("x", x.as_slice())]).remove(0)
            };
            let want_single_arena = if m == 8 {
                base_b8.run(&[("x", x.as_slice())]).remove(0)
            } else {
                base_b16.run(&[("x", x.as_slice())]).remove(0)
            };
            let mut cpu =
                Session::new(Device::Cpu).compile(dq_bucket_graph(m, k, n, packed.len(), scheme));
            cpu.set_param_typed("w", &packed, DType::U8);
            let want_cpu = cpu.run(&[("x", x.as_slice())]).remove(0);

            assert_eq!(got.len(), m * n);
            let max_vs_single = got
                .iter()
                .zip(&want_single_arena)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_vs_cpu = got
                .iter()
                .zip(&want_cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "wbuf_share {label} B={m}: max_vs_single_arena={max_vs_single:.6e} max_vs_cpu={max_vs_cpu:.6e}"
            );
            assert_eq!(
                max_vs_single, 0.0,
                "{label} B={m}: shared w_buffer diverged from single-arena baseline"
            );
            // Wave M2U-1 defaults RLX_METAL_M8_MMA=true, routing Q8_0 B<=8
            // through F16 q8_0_mm_f16_m8_k4 MMA (half-precision accum ~4e-3).
            let cpu_tol = if matches!(scheme, QuantScheme::GgufQ8_0) && m <= 8 {
                1e-2
            } else {
                1e-3
            };
            assert!(
                max_vs_cpu < cpu_tol,
                "{label} B={m}: shared w_buffer vs CPU max_abs={max_vs_cpu} (tol={cpu_tol})"
            );
        }

        // Verify RLX_METAL_SHARE_GGUF_DISABLE=1 declines sharing.
        rlx_ir::env::unset("RLX_METAL_NO_WEIGHT_SPLIT");
        rlx_ir::env::set("RLX_METAL_SHARE_GGUF_DISABLE", "1");
        let mut dis_b8 =
            Session::new(Device::Metal).compile(dq_bucket_graph(8, k, n, packed.len(), scheme));
        dis_b8.set_param_typed("w", &packed, DType::U8);
        let mut dis_b16 =
            Session::new(Device::Metal).compile(dq_bucket_graph(16, k, n, packed.len(), scheme));
        assert!(
            !dis_b16.share_params_from(&dis_b8),
            "{label}: RLX_METAL_SHARE_GGUF_DISABLE=1 must keep weights in arena"
        );
    }
}
