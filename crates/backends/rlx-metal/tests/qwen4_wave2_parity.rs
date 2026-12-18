// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Parity tests for T-3213 Wave 2 Metal kernels:
//! - `GgufQ4K` routed MoE GEMV and grouped 64x64 MoE GEMM (non-ICB and ICB)
//! - Dense `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` ICB execution with externalized `w_buffer`
//! - `sdpa_prefill_fa2_d256` with native GQA (`heads=16, kv_heads=2, hd=256`)

#![cfg(target_os = "macos")]

use rlx_ir::op::{Activation, MaskKind};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_metal::device::metal_device;
use rlx_metal::icb;
use rlx_metal::thunk::Thunk;
use rlx_runtime::{Device, Session};
use std::sync::{Mutex, MutexGuard};

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn lock_env() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn q4k_grouped_moe_routed_and_prefill_non_icb_and_icb_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let experts = 16usize;
    let k = 512usize;
    let n = 256usize;
    let w_row: Vec<f32> = (0..experts * k * n)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5)
        .collect();
    let mut packed = Vec::new();
    for e in 0..experts {
        let slab = &w_row[e * k * n..(e + 1) * k * n];
        packed.extend(rlx_gguf::quantize(slab, rlx_gguf::GgmlType::Q4K).expect("quantize q4k"));
    }

    for (m, gemm_flag, icb_flag) in [
        (8usize, "0", "0"),
        (8usize, "0", "1"),
        (64usize, "1", "0"),
        (64usize, "1", "1"),
    ] {
        let _moe = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", gemm_flag);
        let _icb = rlx_ir::env::scoped("RLX_USE_ICB", icb_flag);
        let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
        let idx: Vec<f32> = (0..m)
            .map(|r| {
                if m > 1 && r + 1 == m {
                    (experts + 3) as f32
                } else {
                    (r % experts) as f32
                }
            })
            .collect();

        // Prefix with Silu so ICB compiles a >= 2-thunk segment containing DequantGroupedMatMulGguf.
        let mut g = Graph::new("q4k_grouped_moe");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let x_act = g.add_node(
            Op::Activation(Activation::Silu),
            vec![x_in],
            Shape::new(&[m, k], DType::F32),
        );
        let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
        let e_in = g.input("e", Shape::new(&[m], DType::F32));
        let y = g.add_node(
            Op::DequantGroupedMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![x_act, w, e_in],
            Shape::new(&[m, n], DType::F32),
        );
        g.set_outputs(vec![y]);

        if icb_flag == "1" {
            let thunk = Thunk::DequantGroupedMatMulGguf {
                input: 0,
                w_q: crate::icb_weight_tag_dummy(),
                expert_idx: 2048,
                dst: 4096,
                m: m as u32,
                k_dim: k as u32,
                n: n as u32,
                num_experts: experts as u32,
                scheme: QuantScheme::GgufQ4K,
                scale: None,
            };
            let _ = thunk;
        }

        let valid_rows = m - 1;
        let mut c_metal = Session::new(Device::Metal).compile(g.clone());
        c_metal.set_param_typed("w", &packed, DType::U8);
        let metal = c_metal
            .run(&[("x", x.as_slice()), ("e", idx.as_slice())])
            .remove(0);

        let mut c_cpu = Session::new(Device::Cpu).compile(g);
        c_cpu.set_param_typed("w", &packed, DType::U8);
        let idx_cpu: Vec<f32> = idx
            .iter()
            .map(|&v| if (v as usize) >= experts { 0.0 } else { v })
            .collect();
        let cpu = c_cpu
            .run(&[("x", x.as_slice()), ("e", idx_cpu.as_slice())])
            .remove(0);

        assert_eq!(metal.len(), m * n);
        let max_abs = cpu[..valid_rows * n]
            .iter()
            .zip(&metal[..valid_rows * n])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("q4k_grouped_moe m={m} gemm={gemm_flag} icb={icb_flag}: max_abs={max_abs:.6e}");
        assert!(
            max_abs < 1e-3,
            "q4k_grouped_moe m={m} gemm={gemm_flag} icb={icb_flag} max_abs={max_abs}"
        );
        let tail_max = metal[(m - 1) * n..m * n]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        assert!(tail_max == 0.0, "out-of-range expert row non-zero: {tail_max}");
    }

    // Also assert directly that ICB compile_segments accepts Q4K routed + grouped thunks.
    let dev = metal_device().expect("Metal device");
    let arena = dev
        .device
        .new_buffer(64 * 1024, rlx_metal::mtl::MTLResourceOptions::StorageModeShared);
    for (m, gemm_flag, expect_cmds) in [(8u32, "0", 2u64), (64u32, "1", 4u64)] {
        let _moe = rlx_ir::env::scoped("RLX_METAL_MOE_GEMM", gemm_flag);
        let _small = rlx_ir::env::scoped("RLX_METAL_MOE_SMALL_M8", "0");
        let act = Thunk::ActivationInPlace {
            data: 0,
            len: m * k as u32,
            act: Activation::Silu,
            dt: rlx_metal::thunk::HalfFlag::F32,
        };
        let moe = Thunk::DequantGroupedMatMulGguf {
            input: 0,
            w_q: crate::icb_weight_tag_dummy(),
            expert_idx: 2048,
            dst: 4096,
            m,
            k_dim: k as u32,
            n: n as u32,
            num_experts: experts as u32,
            scheme: QuantScheme::GgufQ4K,
            scale: None,
        };
        let segs = icb::compile_segments(&[act, moe], &arena, Some(&arena), &dev.device);
        assert_eq!(segs.len(), 1, "Q4K MoE m={m} must compile into 1 ICB segment");
        assert_eq!(segs[0].segment.command_count, expect_cmds);
    }
}

fn icb_weight_tag_dummy() -> usize {
    1usize << 63
}

#[test]
fn kquant_dense_icb_separate_wbuf_matches_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let _icb = rlx_ir::env::scoped("RLX_USE_ICB", "1");
    let _wsplit = rlx_ir::env::scoped("RLX_METAL_WEIGHT_SPLIT_MIN", "16384");

    let k = 512usize;
    let n = 256usize;
    let w_row: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32) * 0.011).sin() * 0.45)
        .collect();

    for (scheme, ggml, label) in [
        (QuantScheme::GgufQ4K, rlx_gguf::GgmlType::Q4K, "Q4K"),
        (QuantScheme::GgufQ5K, rlx_gguf::GgmlType::Q5K, "Q5K"),
        (QuantScheme::GgufQ6K, rlx_gguf::GgmlType::Q6K, "Q6K"),
        (QuantScheme::GgufIQ4XS, rlx_gguf::GgmlType::IQ4XS, "IQ4XS"),
    ] {
        let packed = rlx_gguf::quantize(&w_row, ggml).expect("quantize");
        for m in [1usize, 64usize] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).cos()).collect();
            let mut g = Graph::new("kquant_dense_icb");
            let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
            let x_act = g.add_node(
                Op::Activation(Activation::Silu),
                vec![x_in],
                Shape::new(&[m, k], DType::F32),
            );
            let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
            let y = g.add_node(
                Op::DequantMatMul { scheme },
                vec![x_act, w],
                Shape::new(&[m, n], DType::F32),
            );
            g.set_outputs(vec![y]);

            let mut c_metal = Session::new(Device::Metal).compile(g.clone());
            c_metal.set_param_typed("w", &packed, DType::U8);
            let metal = c_metal.run(&[("x", x.as_slice())]).remove(0);

            let mut c_cpu = Session::new(Device::Cpu).compile(g);
            c_cpu.set_param_typed("w", &packed, DType::U8);
            let cpu = c_cpu.run(&[("x", x.as_slice())]).remove(0);

            let max_abs = cpu
                .iter()
                .zip(&metal)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("kquant_dense_icb {label} m={m}: max_abs={max_abs:.6e}");
            assert!(
                max_abs < 1e-3,
                "kquant_dense_icb {label} m={m} max_abs={max_abs}"
            );
        }
    }

    // Verify directly with ICB compiler that dense K-quants record into 1 segment.
    let dev = metal_device().expect("Metal device");
    let arena = dev
        .device
        .new_buffer(64 * 1024, rlx_metal::mtl::MTLResourceOptions::StorageModeShared);
    for scheme in [
        QuantScheme::GgufQ4K,
        QuantScheme::GgufQ5K,
        QuantScheme::GgufQ6K,
        QuantScheme::GgufIQ4XS,
    ] {
        for m in [1u32, 64u32] {
            let act = Thunk::ActivationInPlace {
                data: 0,
                len: m * k as u32,
                act: Activation::Silu,
                dt: rlx_metal::thunk::HalfFlag::F32,
            };
            let mm = Thunk::DequantMatMulGguf {
                x: 0,
                w_q: crate::icb_weight_tag_dummy(),
                dst: 4096,
                m,
                k: k as u32,
                n: n as u32,
                scheme,
                x_f16: false,
                dst_f16: false,
            };
            let segs = icb::compile_segments(&[act, mm], &arena, Some(&arena), &dev.device);
            assert_eq!(segs.len(), 1, "{scheme:?} m={m} must compile into ICB");
            assert_eq!(segs[0].segment.command_count, 2);
        }
    }
}

#[test]
fn sdpa_prefill_fa2_d256_gqa_causal_and_bias_match_cpu() {
    let _guard = lock_env();
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }

    let (b, heads, kv_heads, hd) = (1usize, 16usize, 2usize, 256usize);
    let (sq, sk) = (64usize, 128usize);

    let q: Vec<f32> = (0..b * sq * heads * hd)
        .map(|i| ((i as f32) * 0.013).sin() * 0.35)
        .collect();
    let k: Vec<f32> = (0..b * sk * kv_heads * hd)
        .map(|i| ((i as f32) * 0.019).cos() * 0.35)
        .collect();
    let v: Vec<f32> = (0..b * sk * kv_heads * hd)
        .map(|i| ((i as f32) * 0.023).sin() * 0.45)
        .collect();

    // 1. Causal mask with prefix offset (q_off = sk - sq = 64).
    {
        let mut g = Graph::new("sdpa_fa2_d256_gqa_causal");
        let qn = g.input("q", Shape::new(&[b, sq, heads * hd], DType::F32));
        let kn = g.input("k", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let vn = g.input("v", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let out = g.add_node(
            Op::Attention {
                num_heads: heads,
                head_dim: hd,
                v_head_dim: None,
                mask_kind: MaskKind::Causal,
                score_scale: None,
                attn_logit_softcap: None,
            },
            vec![qn, kn, vn],
            Shape::new(&[b, sq, heads * hd], DType::F32),
        );
        g.set_outputs(vec![out]);

        let metal = Session::new(Device::Metal)
            .compile(g.clone())
            .run(&[("q", &q), ("k", &k), ("v", &v)])
            .remove(0);
        let cpu = Session::new(Device::Cpu)
            .compile(g)
            .run(&[("q", &q), ("k", &k), ("v", &v)])
            .remove(0);
        let max_abs = cpu
            .iter()
            .zip(&metal)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("sdpa_prefill_fa2_d256 gqa causal max_abs={max_abs:.6e}");
        assert!(max_abs < 5e-3, "fa2_d256 gqa causal max_abs={max_abs}");
    }

    // 2. Additive Bias mask with all-masked later tiles (-1e9f) to exercise -INFINITY guard.
    {
        let mut mask = vec![-1e9f32; b * heads * sq * sk];
        for hi in 0..heads {
            for qi in 0..sq {
                for ki in 16..=(31 + qi / 2).min(sk - 1) {
                    mask[(hi * sq + qi) * sk + ki] = 0.0;
                }
            }
        }
        let mut g = Graph::new("sdpa_fa2_d256_gqa_bias");
        let qn = g.input("q", Shape::new(&[b, sq, heads * hd], DType::F32));
        let kn = g.input("k", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let vn = g.input("v", Shape::new(&[b, sk, kv_heads * hd], DType::F32));
        let mn = g.input("m", Shape::new(&[b, heads, sq, sk], DType::F32));
        let out = g.add_node(
            Op::Attention {
                num_heads: heads,
                head_dim: hd,
                v_head_dim: None,
                mask_kind: MaskKind::Bias,
                score_scale: None,
                attn_logit_softcap: None,
            },
            vec![qn, kn, vn, mn],
            Shape::new(&[b, sq, heads * hd], DType::F32),
        );
        g.set_outputs(vec![out]);

        let metal = Session::new(Device::Metal)
            .compile(g.clone())
            .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask)])
            .remove(0);
        let cpu = Session::new(Device::Cpu)
            .compile(g)
            .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &mask)])
            .remove(0);
        let max_abs = cpu
            .iter()
            .zip(&metal)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("sdpa_prefill_fa2_d256 gqa bias max_abs={max_abs:.6e}");
        assert!(max_abs < 5e-3, "fa2_d256 gqa bias max_abs={max_abs}");
    }
}
